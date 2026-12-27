# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stand-in for the ICON xArm robot env server: same protocol, no robot, no ROS.

For checking the trainer side (env, rollout, actor, placement, batch sizes) end to end
before the real arm is involved. It is NOT a simulator: the "state" just integrates the
commanded deltas, the images are either noise or frames replayed from a recorded policy
rollout, and the "operator" is a coin flip.

    python -m rlinf.envs.icon_arm.mock_server --port 8765 --success-prob 0.5 \
        --replay ~/icon_arm_data/policy_rollouts/<run>/<task>/rollout_000/rollout.npz

Point ``env.train.server.host`` at this machine and train as usual.
"""

import argparse
import time

import numpy as np
import websockets.exceptions
import websockets.sync.server
from openpi_client import image_tools, msgpack_numpy

ACTION_DIM = 7
HOME_STATE = np.array([209.8, 4.9, 29.8, 0.0, 0.0, 0.0, 800.0], dtype=np.float32)


class MockRobot:
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.frames = None
        if args.replay:
            data = np.load(args.replay, allow_pickle=True)
            top, wrist = data["camera_top"], data["camera_wrist"]
            idx = np.unique(np.linspace(0, len(top) - 1, 64).astype(int))
            self.frames = [
                (
                    image_tools.convert_to_uint8(image_tools.resize_with_pad(top[i], 224, 224)),
                    image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist[i], 224, 224)),
                )
                for i in idx
            ]
            print(f"[mock] replaying {len(self.frames)} frames from {args.replay}")
        self.active = False
        self.episodes = 0
        self.successes = 0
        self.state = HOME_STATE.copy()
        self.steps = 0
        self.success_step = None
        self.think: list[float] = []  # seconds between our response and the trainer's next step

    def _obs(self):
        if self.frames is not None:
            top, wrist = self.frames[min(self.steps // 5, len(self.frames) - 1)]
        else:
            top = self.rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
            wrist = self.rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        return {"image": top, "wrist_image": wrist, "state": self.state.copy()}

    def hello(self, _req):
        return {
            "meta": {
                "protocol": 1,
                "robot": "mock",
                "action_dim": ACTION_DIM,
                "state_dim": 7,
                "image_hw": [224, 224],
                "policy_hz": 10.0,
                "max_chunk": 10,
            }
        }

    def reset(self, req):
        a = self.args
        time.sleep(a.reset_time)
        self.episodes += 1
        self.active = True
        self.state = HOME_STATE.copy()
        self.steps = 0
        self.success_step = None
        if self.rng.random() < a.success_prob:
            self.success_step = int(self.rng.integers(a.success_min_step, a.success_max_step + 1))
        print(f"[mock] episode {self.episodes} {req.get('episode')} success_step={self.success_step}", flush=True)
        return {"obs": self._obs()}

    def step(self, req):
        if not self.active:
            raise RuntimeError("step() without an active episode")
        actions = np.array(req["actions"], dtype=np.float32).reshape(-1, ACTION_DIM)
        n_executed, verdict = 0, None
        for act in actions:
            if self.success_step is not None and self.steps >= self.success_step:
                verdict = "success"
                break
            self.state[:6] += act[:6]
            self.state[6] = np.clip(act[6], 0.0, 850.0)
            self.steps += 1
            n_executed += 1
            time.sleep(self.args.step_time)
        if verdict is None and req.get("last"):
            verdict = "timeout"
        obs = self._obs()
        if verdict is None:
            return {"obs": obs, "n_executed": n_executed, "terminated": False, "success": False, "reason": ""}
        self.active = False
        self.successes += verdict == "success"
        think = np.array(self.think or [0.0]) * 1e3
        self.think = []
        print(
            f"[mock]   -> {verdict} after {self.steps} steps ({self.successes}/{self.episodes} successes); "
            f"trainer think time per chunk: median {np.median(think):.0f} ms, max {think.max():.0f} ms",
            flush=True,
        )
        return {
            "obs": obs,
            "n_executed": n_executed,
            "terminated": True,
            "success": verdict == "success",
            "reason": verdict,
        }

    def end_episode(self, _req):
        self.active = False
        return {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--replay", default="", help="deploy rollout.npz whose camera frames to replay as observations")
    p.add_argument("--success-prob", type=float, default=0.5)
    p.add_argument("--success-min-step", type=int, default=20)
    p.add_argument("--success-max-step", type=int, default=120)
    p.add_argument("--step-time", type=float, default=0.0, help="seconds slept per executed step (real arm: 0.1)")
    p.add_argument("--reset-time", type=float, default=0.0, help="seconds slept per reset")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    robot = MockRobot(args)
    last = {"id": None, "payload": None, "t_sent": None}

    def handler(ws):
        print(f"[mock] trainer connected from {ws.remote_address}")
        try:
            for raw in ws:
                req = msgpack_numpy.unpackb(raw)
                rid = req.get("id")
                if rid is not None and rid == last["id"]:
                    ws.send(last["payload"])
                    continue
                if req.get("cmd") == "step" and last["t_sent"] is not None and robot.active:
                    robot.think.append(time.monotonic() - last["t_sent"])
                fn = getattr(robot, str(req.get("cmd")), None) if req.get("cmd") in (
                    "hello", "reset", "step", "end_episode") else None
                try:
                    if fn is None:
                        raise RuntimeError(f"unknown command {req.get('cmd')!r}")
                    resp = {"id": rid, "ok": True, **fn(req)}
                except Exception as e:  # noqa: BLE001
                    resp = {"id": rid, "ok": False, "error": repr(e)}
                last["id"], last["payload"] = rid, msgpack_numpy.packb(resp)
                ws.send(last["payload"])
                last["t_sent"] = time.monotonic()
        except websockets.exceptions.ConnectionClosed:
            pass
        print("[mock] trainer disconnected")

    with websockets.sync.server.serve(
        handler, args.host, args.port, compression=None, max_size=None, ping_interval=None
    ) as server:
        print(f"[mock] listening on ws://{args.host}:{args.port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
