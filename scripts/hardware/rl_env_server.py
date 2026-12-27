#!/usr/bin/env python3
"""Robot-side environment server for on-robot RL (VLA_RL / RLinf PPO) on the ICON xArm.

Runs on the robot PC, in the ROS venv (~/venvs/pi05_taco). The RL trainer (VLA_RL, on the
GPU server) connects over a websocket and drives the arm through `reset` / `step` /
`end_episode`; everything that touches the robot, and every safety limit, lives HERE and
cannot be changed from the trainer's side.

It is deploy_node_fast.py turned inside out: the same observation (camera_top +
camera_wrist resized to 224 with resize_with_pad, state = [xyz mm, rotvec relative to
home, raw gripper]), the same action space (7-D: xyz delta mm, world-frame rotvec delta,
absolute gripper) and the same servo-mode executor with its reach / floor clamps -- but
the action chunks arrive from the trainer instead of a policy server, and execution is
stop-and-go: the trainer sends one chunk, the arm executes it, a fresh observation goes
back. No prefetch, so each observation is the state the next chunk really starts from.

Reward is the operator. While an episode runs:

    s   success  -> episode ends, reward 1
    f   failure  -> episode ends, reward 0 (use it when the bird is out of reach etc.)

If the time limit is reached first, the server asks for the verdict before returning the
last chunk. Between episodes the arm goes home, opens the gripper, and waits for ENTER
once the scene is reset. Ctrl-C stops everything (the arm holds its last setpoint); the
physical e-stop is still the real safety.

Needs `ros2 launch icon_arm xarm.launch.py profile:=bird` and the camera launch. Do NOT
run deploy_node*.py, go_home.sh, xarm_teleop_node or spacenav_node at the same time.

Usage (arm powered, cameras up, e-stop in hand):

    source ~/venvs/pi05_taco/bin/activate
    python scripts/hardware/rl_env_server.py --port 8765 \
        --log-dir ~/icon_arm_data/rl_runs/bird_bowl_ppo

The server listens on loopback only. The trainer on the GPU server reaches it through a
reverse ssh tunnel opened from this PC (second terminal, keep it running):

    ssh -N -o PubkeyAuthentication=no -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
        -R 127.0.0.1:18765:127.0.0.1:8765 <user>@<gpu-server>

(PubkeyAuthentication=no because the server uses password login: this PC's ssh-agent holds
six keys, and offering them all first ends in "Too many authentication failures".)
The trainer connects to 127.0.0.1:18765 on its own side (env.train.server.{host,port} in VLA_RL).
If the tunnel or the trainer drops, the arm simply stops after the chunk in flight; the
trainer reconnects and continues with the same episode.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import queue
import select
import sys
import termios
import threading
import time
import tty

import numpy as np
from openpi_client import msgpack_numpy
import rclpy
from scipy.spatial.transform import Rotation
import websockets.exceptions
import websockets.sync.server
from xarm_msgs.srv import Call
from xarm_msgs.srv import GripperMove
from xarm_msgs.srv import MoveJoint
from xarm_msgs.srv import SetFloat32
from xarm_msgs.srv import SetInt16
from xarm_msgs.srv import SetInt16ById

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deploy_node_fast as dnf  # noqa: E402

PROTOCOL_VERSION = 1
ACTION_DIM = 7
# Home joints in radians: (0, -35, 0, 0, 0, 35, 0) deg. Keep in sync with go_home.sh and
# _HOME in icon_arm/hardware_profiles.py.
HOME_JOINTS = [0.0, -0.610865, 0.0, 0.0, 0.0, 0.610865, 0.0]


class RobotFault(RuntimeError):
    """The arm cannot continue this episode (controller error, safety limit, bad command)."""


# ---------------------------------------------------------------------------
# Operator keyboard
# ---------------------------------------------------------------------------


class Keyboard:
    """Single-key operator input, read on a background thread.

    The terminal is put in cbreak mode so 's' / 'f' register without ENTER while the arm is
    moving. Keys are queued; the control loop polls them between steps. Without a TTY
    (e.g. piped stdin) it falls back to whole lines, first character only.
    """

    def __init__(self):
        self._q: queue.Queue[str] = queue.Queue()
        self._fd = sys.stdin.fileno()
        self._is_tty = sys.stdin.isatty()
        self._saved = None
        self._stop = threading.Event()
        if self._is_tty:
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            atexit.register(self.restore)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def restore(self):
        self._stop.set()
        if self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None

    def _run(self):
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            if self._is_tty:
                ch = os.read(self._fd, 1).decode(errors="ignore")
            else:
                line = sys.stdin.readline()
                if line == "":
                    return
                ch = line.strip()[:1] or "\n"
            if ch:
                self._q.put(ch.lower())

    def clear(self):
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def poll(self) -> str | None:
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None


def say(msg: str = ""):
    # cbreak mode leaves output processing on, so plain prints are fine.
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# ROS node: DeployNode + what an RL episode needs on top of it
# ---------------------------------------------------------------------------


class RLNode(dnf.DeployNode):
    """DeployNode with receipt timestamps (for fresh observations) and the homing services."""

    def __init__(self, args):
        self.t_top = self.t_wrist = self.t_state = 0.0
        super().__init__(argparse.Namespace(servo=True, view_camera="", view_topic=""))
        self.rl_args = args
        self.servo_angle = self.create_client(MoveJoint, "/xarm/set_servo_angle")
        self.clean_error = self.create_client(Call, "/xarm/clean_error")
        self.clean_warn = self.create_client(Call, "/xarm/clean_warn")
        for client, name in (
            (self.servo_angle, "set_servo_angle"),
            (self.clean_error, "clean_error"),
            (self.clean_warn, "clean_warn"),
        ):
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f"waiting for {name}...")

    def _top_cb(self, msg):
        super()._top_cb(msg)
        self.t_top = time.monotonic()

    def _wrist_cb(self, msg):
        super()._wrist_cb(msg)
        self.t_wrist = time.monotonic()

    def _state_cb(self, msg):
        super()._state_cb(msg)
        self.t_state = time.monotonic()

    def spin_for(self, seconds: float):
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def checked(self, client, request, what: str):
        r = self._call(client, request)
        if r is None or int(r.ret) != 0:
            raise RobotFault(f"{what} failed (ret={None if r is None else r.ret})")
        return r

    def fresh_observation(self, settle_s: float, timeout_s: float = 2.0):
        """Observation built only from messages received after now + settle_s.

        DeployNode.get_observation returns whatever the callbacks last cached. Here the
        arm has just stopped (or just come home), so wait for the motion to settle and for
        both cameras and the robot state to report again before reading them. Receipt time
        only means "fresh" while the node is being spun, which is why every wait in this
        file spins it (see RobotEnv._wait_key) instead of sleeping. The gripper comes from
        DeployNode's 30 Hz poll, as in deploy.
        """
        self.spin_for(settle_s)
        t0 = time.monotonic()
        while rclpy.ok():
            if min(self.t_top, self.t_wrist, self.t_state) > t0 and self._gripper is not None:
                break
            if time.monotonic() - t0 > timeout_s:
                raise RobotFault(
                    "no fresh camera / robot state within "
                    f"{timeout_s:g} s (top {t0 - self.t_top:+.2f} s, wrist {t0 - self.t_wrist:+.2f} s, "
                    f"state {t0 - self.t_state:+.2f} s old) -- are the camera and xarm launches alive?"
                )
            rclpy.spin_once(self, timeout_sec=0.01)
        obs, pose, _raw = self.get_observation("")
        return (
            {
                "image": np.ascontiguousarray(obs["observation/image"]),
                "wrist_image": np.ascontiguousarray(obs["observation/wrist_image"]),
                "state": np.asarray(obs["observation/state"], dtype=np.float32),
            },
            pose,
        )

    # -- mode handling -------------------------------------------------------

    def set_arm_mode(self, mode: int):
        self.checked(self.motion_enable, SetInt16ById.Request(id=8, data=1), "motion_enable")
        self.checked(self.set_mode, SetInt16.Request(data=mode), f"set_mode {mode}")
        self.checked(self.set_state, SetInt16.Request(data=0), "set_state 0")
        deadline = time.monotonic() + 2.0
        while rclpy.ok() and time.monotonic() < deadline and self.mode != mode:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.mode != mode:
            raise RobotFault(f"controller reports mode {self.mode}, expected {mode}")

    def open_gripper(self, wait: bool):
        a = self.rl_args
        self.checked(self.gripper_enable, SetInt16.Request(data=1), "set_gripper_enable")
        self.checked(self.gripper_mode, SetInt16.Request(data=0), "set_gripper_mode")
        self.checked(self.gripper_speed, SetFloat32.Request(data=2000.0), "set_gripper_speed")
        self.checked(
            self.gripper_move, GripperMove.Request(pos=float(a.gripper_open), wait=wait), "set_gripper_position"
        )

    def go_home(self):
        """Joint-move to the home pose (position mode), then open the gripper: go_home.sh, same order.

        Home is low (tool ~30 mm above the table), so whatever is still in the gripper is put
        down there instead of being dropped from wherever the episode ended.
        """
        if self.err:
            raise RobotFault(f"controller error C{self.err}")
        a = self.rl_args
        self.set_arm_mode(0)
        self.checked(
            self.servo_angle,
            MoveJoint.Request(
                angles=[float(v) for v in HOME_JOINTS], speed=float(a.home_speed), acc=float(a.home_acc),
                mvtime=0.0, wait=True,
            ),
            "set_servo_angle (home)",
        )
        self.open_gripper(wait=True)
        self.spin_for(0.1)
        if self.err:
            raise RobotFault(f"controller error C{self.err} while homing")


# ---------------------------------------------------------------------------
# Episode logic
# ---------------------------------------------------------------------------


class RobotEnv:
    def __init__(self, args, node: RLNode, keys: Keyboard, stop: threading.Event):
        self.args = args
        self.node = node
        self.keys = keys
        self.stop = stop
        self.active = False
        self.homed = False
        self.episode_count = 0
        self.info: dict = {}  # the trainer's tag for the current episode (iteration, rollout i/N, prompt)
        self._reset_episode_state()
        self.log_path = None
        if args.log_dir:
            os.makedirs(os.path.expanduser(args.log_dir), exist_ok=True)
            self.log_path = os.path.join(os.path.expanduser(args.log_dir), "episodes.jsonl")
        self.save_dir = os.path.expanduser(args.save_dir) if args.save_dir else None
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)

    def _reset_episode_state(self):
        self.sent_pose = None  # last servo setpoint [xyz, rpy]
        self.last_rpy = None
        self.last_gripper = None
        self.steps = 0
        self.t_start = 0.0
        self.think: list[float] = []  # seconds the arm stood still waiting for each chunk (network + inference)
        self.rec: dict[str, list] = {"image": [], "wrist_image": [], "state": [], "actions": [], "n_executed": []}

    def _wait_key(self, valid: str, timeout_s: float | None = None) -> str | None:
        """Block until the operator presses one of ``valid``; None on timeout or shutdown.

        Spins the node while waiting, so camera / state callbacks never back up (a backlog
        would make stale frames look fresh) and a controller fault shows up immediately.
        """
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while not self.stop.is_set() and rclpy.ok():
            key = self.keys.poll()
            if key is not None and key in valid:
                return key
            if deadline is not None and time.monotonic() > deadline:
                return None
            self.node.spin_for(0.05)
        return None

    # -- commands ------------------------------------------------------------

    def hello(self, _req: dict) -> dict:
        a = self.args
        return {
            "meta": {
                "protocol": PROTOCOL_VERSION,
                "robot": "icon_xarm7",
                "action_dim": ACTION_DIM,
                "state_dim": 7,
                "image_hw": [224, 224],
                "policy_hz": a.policy_hz,
                "max_chunk": a.max_chunk,
            }
        }

    def _clear_fault_interactively(self):
        node = self.node
        node.spin_for(0.1)
        while node.err and not self.stop.is_set():
            say(f"\n!! ARM FAULT: controller error C{node.err}. Check what caused it (collision, reach, e-stop).")
            say("   Press 'c' to clear the error and continue, or Ctrl-C to quit.")
            if self._wait_key("c") is None:
                raise RobotFault("shutdown while waiting to clear a fault")
            node._call(node.clean_error, Call.Request())
            node._call(node.clean_warn, Call.Request())
            node.spin_for(0.5)

    def reset(self, req: dict) -> dict:
        node = self.node
        if self.active:
            say("[warn] reset() while an episode was active -- ending it as a failure")
            self._finish("reset_while_active", success=False)
        self.info = dict(req.get("episode") or {})
        self._clear_fault_interactively()
        if not self.homed:
            say("going home ...")
            node.go_home()
            self.homed = True
        self.episode_count += 1
        tag = " ".join(f"{k}={v}" for k, v in self.info.items() if k != "prompt")
        say(f"\n=== episode {self.episode_count} {tag} ===")
        if self.info.get("prompt"):
            say(f"    prompt: {self.info['prompt']!r}")
        self.keys.clear()
        say("    Reset the scene, then press ENTER (or SPACE) to start.")
        if self._wait_key("\n\r ") is None:
            raise RobotFault("shutdown while waiting for the operator")
        self._clear_fault_interactively()
        node.set_arm_mode(1)  # servo mode
        self._reset_episode_state()
        obs, _pose = node.fresh_observation(self.args.obs_settle)
        self.keys.clear()
        self.active = True
        self.homed = False
        self.t_start = time.monotonic()
        say("    RUNNING -- 's' = success, 'f' = failure")
        return {"obs": obs}

    def step(self, req: dict) -> dict:
        if not self.active:
            raise RobotFault("step() without an active episode (was the server restarted?)")
        a = self.args
        actions = np.array(req["actions"], dtype=np.float64).reshape(-1, ACTION_DIM)
        if len(actions) > a.max_chunk:
            raise RobotFault(f"chunk of {len(actions)} steps exceeds --max-chunk {a.max_chunk}")
        if not np.all(np.isfinite(actions)):
            return self._terminal_response("fault", "non-finite action from the policy", n_executed=0)

        n_executed = 0
        verdict = None
        try:
            n_executed, verdict = self._execute(actions)
        except RobotFault as e:
            return self._terminal_response("fault", str(e), n_executed=n_executed)

        if verdict is None and req.get("last"):
            say("\n    TIME LIMIT. Was it a success?  's' = success, 'f' or ENTER = failure")
            key = self._wait_key("sf\n\r", timeout_s=a.verdict_timeout if a.verdict_timeout > 0 else None)
            verdict = "success" if key == "s" else "timeout"

        try:
            obs, _pose = self.node.fresh_observation(a.obs_settle)
        except RobotFault as e:
            return self._terminal_response("fault", str(e), n_executed=n_executed)
        self._record(obs, actions, n_executed)

        if verdict is None:
            return {"obs": obs, "n_executed": n_executed, "terminated": False, "success": False, "reason": ""}
        success = verdict == "success"
        wait_ms = float(np.median(self.think)) * 1e3 if self.think else 0.0
        say(f"    -> {verdict.upper()} after {self.steps} steps ({time.monotonic() - self.t_start:.1f} s; "
            f"waited a median {wait_ms:.0f} ms per chunk for the trainer)")
        self._finish(verdict, success=success)
        return {"obs": obs, "n_executed": n_executed, "terminated": True, "success": success, "reason": verdict}

    def end_episode(self, req: dict) -> dict:
        """Episode is over on the trainer's side: go home and let go so the scene can be reset."""
        if self.active:
            self._finish(str(req.get("reason") or "ended_by_trainer"), success=bool(req.get("success", False)))
        if not self.homed:
            try:
                self.node.go_home()
                self.homed = True
                say("    at home -- you can reset the scene.")
            except RobotFault as e:
                say(f"    [warn] could not go home: {e} (will retry at the next reset)")
        return {}

    # -- internals -----------------------------------------------------------

    def _terminal_response(self, reason: str, detail: str, n_executed: int) -> dict:
        say(f"\n!! EPISODE ABORTED ({reason}): {detail}")
        self._finish(f"{reason}: {detail}", success=False)
        return {
            "obs": None,
            "n_executed": int(n_executed),
            "terminated": True,
            "success": False,
            "reason": reason,
            "detail": detail,
        }

    def _execute(self, actions: np.ndarray) -> tuple[int, str | None]:
        """Run one chunk in servo mode. Returns (steps executed, operator verdict or None)."""
        a, node = self.args, self.node
        # Stop-and-go: the arm is at rest at the pose the policy just observed (node.pose
        # is the one the last observation was built from), so each chunk integrates from
        # the measured pose -- the deltas mean exactly what they meant in the demos, and
        # nothing drifts across chunks.
        pose = node.pose.copy()
        target_xyz = pose[0:3].copy()
        rot = Rotation.from_euler("xyz", pose[3:6])
        if self.last_rpy is None:
            self.last_rpy = np.asarray(pose[3:6], dtype=float)
        if self.sent_pose is None:
            self.sent_pose = np.array(pose[0:6], dtype=float)
        lo, hi = np.array(a.workspace_min), np.array(a.workspace_max)
        n_sub = max(1, int(round(a.servo_hz / a.policy_hz)))
        servo_dt = 1.0 / a.servo_hz

        for i, act in enumerate(actions):
            key = self.keys.poll()
            if key in ("s", "f"):
                return i, ("success" if key == "s" else "fail")
            if self.stop.is_set() or not rclpy.ok():
                raise RobotFault("server shutting down")
            if node.err:
                raise RobotFault(f"controller error C{node.err} (C31 collision, C21 kinematics, C35 boundary, ...)")

            step = float(np.linalg.norm(act[0:3]))
            if step > a.max_step_mm:
                raise RobotFault(f"action step {step:.1f} mm exceeds --max-step-mm {a.max_step_mm:g}")
            rot_step = float(np.linalg.norm(act[3:6]))
            if rot_step > a.max_step_rad:
                raise RobotFault(f"rotation step {rot_step:.3f} rad exceeds --max-step-rad {a.max_step_rad:g}")

            target_xyz = target_xyz + act[0:3]
            rot = Rotation.from_rotvec(act[3:6]) * rot
            # Clamp instead of aborting: exploration noise will brush these limits, and a
            # clamped target is simply part of the environment the policy learns in.
            reach = float(np.linalg.norm(target_xyz[0:2]))
            if a.max_reach > 0 and reach > a.max_reach:
                target_xyz[0:2] *= a.max_reach / reach
            target_xyz = np.clip(target_xyz, lo, hi)
            target_xyz[2] = max(target_xyz[2], a.min_z)

            rpy = dnf.unwrap_rpy(rot.as_euler("xyz"), self.last_rpy)
            self.last_rpy = rpy
            goal = np.array([*target_xyz, *rpy], dtype=float)
            jump = float(np.linalg.norm(goal[0:3] - self.sent_pose[0:3]))
            if jump > a.max_step_mm:
                raise RobotFault(f"servo waypoint {jump:.1f} mm from the last setpoint exceeds --max-step-mm")
            next_tick = time.monotonic()
            for k in range(1, n_sub + 1):
                ret = node.servo_move(self.sent_pose + (goal - self.sent_pose) * (k / n_sub))
                if ret != 0:
                    raise RobotFault(f"set_servo_cartesian returned {ret}")
                next_tick += servo_dt
                sleep = next_tick - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_tick = time.monotonic()
            self.sent_pose = goal

            grip = float(np.clip(act[6], dnf.GRIPPER_MIN, dnf.GRIPPER_MAX))
            if self.last_gripper is None or abs(grip - self.last_gripper) > a.gripper_eps:
                node.move_gripper(grip)
                self.last_gripper = grip
            self.steps += 1

        key = self.keys.poll()
        if key in ("s", "f"):
            return len(actions), ("success" if key == "s" else "fail")
        return len(actions), None

    def _record(self, obs: dict, actions: np.ndarray, n_executed: int):
        if not self.save_dir:
            return
        self.rec["image"].append(obs["image"])
        self.rec["wrist_image"].append(obs["wrist_image"])
        self.rec["state"].append(obs["state"])
        self.rec["actions"].append(actions.astype(np.float32))
        self.rec["n_executed"].append(n_executed)

    def _finish(self, reason: str, success: bool):
        self.active = False
        entry = {
            "episode": self.episode_count,
            **{k: v for k, v in self.info.items() if k != "prompt"},
            "success": bool(success),
            "reason": reason,
            "steps": int(self.steps),
            "seconds": round(time.monotonic() - self.t_start, 2) if self.t_start else 0.0,
            "trainer_ms_median": round(float(np.median(self.think)) * 1e3, 1) if self.think else None,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        if self.save_dir and self.rec["state"]:
            path = os.path.join(self.save_dir, f"episode_{self.episode_count:05d}.npz")
            tmp = path.replace(".npz", ".part.npz")
            try:
                np.savez_compressed(
                    tmp,
                    image=np.stack(self.rec["image"]),
                    wrist_image=np.stack(self.rec["wrist_image"]),
                    state=np.stack(self.rec["state"]),
                    actions=np.stack(self.rec["actions"]) if len({x.shape for x in self.rec["actions"]}) == 1
                    else np.concatenate(self.rec["actions"]),
                    n_executed=np.array(self.rec["n_executed"]),
                    meta=json.dumps({**entry, "prompt": self.info.get("prompt", "")}),
                )
                os.replace(tmp, path)
            except Exception as e:  # noqa: BLE001
                say(f"    [warn] could not save episode: {e}")
                if os.path.exists(tmp):
                    os.remove(tmp)


# ---------------------------------------------------------------------------
# Websocket plumbing
# ---------------------------------------------------------------------------


class Server:
    """One trainer at a time; request/response, msgpack-numpy frames.

    Every request carries an ``id``. If the trainer reconnects and re-sends the request it
    never got an answer to, the cached response is returned instead of moving the arm twice.
    """

    def __init__(self, env: RobotEnv, stop: threading.Event):
        self.env = env
        self.stop = stop
        self._busy = threading.Lock()
        self._last_id = None
        self._last_response = None
        self._t_sent = None

    def handler(self, ws):
        peer = getattr(ws, "remote_address", "?")
        if not self._busy.acquire(blocking=False):
            # Either a second trainer, or our own trainer reconnecting while its previous
            # request is still running here. Close with "try again later": the client keeps
            # retrying and gets the cached response once that request has finished.
            say(f"[server] refused a connection from {peer}: a request is still in progress")
            ws.close(1013, "busy")
            return
        say(f"[server] trainer connected from {peer}")
        try:
            for raw in ws:
                req = msgpack_numpy.unpackb(raw)
                rid = req.get("id")
                if rid is not None and rid == self._last_id and self._last_response is not None:
                    ws.send(self._last_response)
                    continue
                if req.get("cmd") == "step" and self._t_sent is not None and self.env.active:
                    self.env.think.append(time.monotonic() - self._t_sent)
                payload = msgpack_numpy.packb(self._dispatch(req))
                self._last_id, self._last_response = rid, payload
                ws.send(payload)
                self._t_sent = time.monotonic()
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self._busy.release()
            say(f"[server] trainer disconnected ({peer})")

    def _dispatch(self, req: dict) -> dict:
        cmd = req.get("cmd")
        fn = {"hello": self.env.hello, "reset": self.env.reset, "step": self.env.step,
              "end_episode": self.env.end_episode}.get(cmd)
        if fn is None:
            return {"id": req.get("id"), "ok": False, "error": f"unknown command {cmd!r}"}
        try:
            return {"id": req.get("id"), "ok": True, **fn(req)}
        except RobotFault as e:
            say(f"[server] {cmd} failed: {e}")
            return {"id": req.get("id"), "ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            say(f"[server] {cmd} crashed: {e!r}")
            return {"id": req.get("id"), "ok": False, "error": repr(e)}


def check_observations(node: RLNode, args):
    """Pre-flight that never commands the arm: read observations and report what the trainer would get."""
    say(f"--check-obs: reading {args.check_obs} observations. Nothing is sent to the arm or the gripper.")
    times, obs, pose = [], None, None
    for _ in range(args.check_obs):
        t = time.monotonic()
        obs, pose = node.fresh_observation(args.obs_settle)
        times.append(time.monotonic() - t)
    ms = np.array(times) * 1e3
    say(f"  fresh observation: median {np.median(ms):.0f} ms, max {ms.max():.0f} ms "
        f"(includes --obs-settle {args.obs_settle * 1e3:.0f} ms)")
    for name in ("image", "wrist_image"):
        im = obs[name]
        say(f"  {name:12s} {im.shape} {im.dtype} mean {im.mean():.1f} min {im.min()} max {im.max()}")
    say(f"  state  [x y z mm | rotvec rel. home | gripper]: {np.round(obs['state'], 3)}")
    say(f"  raw pose [x y z mm | r p y rad]: {np.round(pose, 3)}   mode {node.mode} err {node.err} warn {node.warn}")
    if args.check_obs_save:
        import cv2

        out = os.path.expanduser(args.check_obs_save)
        os.makedirs(out, exist_ok=True)
        for name in ("image", "wrist_image"):
            cv2.imwrite(os.path.join(out, f"{name}.png"), cv2.cvtColor(obs[name], cv2.COLOR_RGB2BGR))
        say(f"  saved image.png (camera_top) and wrist_image.png (camera_wrist) to {out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1",
                   help="address to listen on. Loopback by default: whoever can reach this port can move the "
                   "arm, so the trainer comes in through an ssh tunnel (see the module docstring). Use "
                   "0.0.0.0 only on a network where the trainer can reach this port directly")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--policy-hz", type=float, default=10.0, help="rate the action steps are executed at")
    p.add_argument("--servo-hz", type=float, default=100.0, help="servo setpoint rate (xArm accepts up to ~250 Hz)")
    p.add_argument("--max-chunk", type=int, default=10, help="largest chunk the trainer may send")
    p.add_argument("--obs-settle", type=float, default=0.1,
                   help="seconds to let the arm settle before taking the observation that follows a chunk")
    p.add_argument("--max-step-mm", type=float, default=50.0, help="abort the episode if one step is larger")
    p.add_argument("--max-step-rad", type=float, default=0.5, help="abort the episode if one rotation step is larger")
    p.add_argument("--workspace-min", type=float, nargs=3, default=[50.0, -500.0, 0.0], metavar=("X", "Y", "Z"))
    p.add_argument("--workspace-max", type=float, nargs=3, default=[700.0, 500.0, 700.0], metavar=("X", "Y", "Z"))
    p.add_argument("--max-reach", type=float, default=655.0,
                   help="clamp the target's horizontal distance from the base (mm); <= 0 disables")
    p.add_argument("--min-z", type=float, default=5.0, help="clamp the target's z to at least this (mm)")
    p.add_argument("--gripper-eps", type=float, default=30.0,
                   help="only re-send the gripper when its command moves by more than this (raw units)")
    p.add_argument("--gripper-open", type=float, default=800.0, help="gripper position at reset (raw units)")
    p.add_argument("--home-speed", type=float, default=0.2, help="joint speed for homing, rad/s")
    p.add_argument("--home-acc", type=float, default=5.0)
    p.add_argument("--verdict-timeout", type=float, default=0.0,
                   help="seconds to wait for the success/failure key at the time limit before counting a "
                   "failure; 0 waits forever")
    p.add_argument("--check-obs", type=int, default=0, metavar="N",
                   help="pre-flight: read N observations, print what the trainer would receive, and exit "
                   "without commanding the arm")
    p.add_argument("--check-obs-save", default="", help="with --check-obs: directory for the last image pair (png)")
    p.add_argument("--log-dir", default="", help="append one line per episode to <log-dir>/episodes.jsonl")
    p.add_argument("--save-dir", default="",
                   help="also save every episode (224x224 observations per chunk, states, actions) as npz here")
    return p.parse_args()


def main():
    args = parse_args()
    stop = threading.Event()
    rclpy.init()
    node = RLNode(args)
    while rclpy.ok() and node.pose is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    say(f"robot state ok: pose {np.round(node.pose, 1)} mode {node.mode} err {node.err}")
    if args.check_obs > 0:
        try:
            check_observations(node, args)
        finally:
            node.destroy_node()
            rclpy.shutdown()
        return
    say("The trainer will move the arm as soon as it connects and you confirm each episode.")
    if not dnf.confirm("Arm area clear and e-stop in hand?"):
        say("aborted")
        node.destroy_node()
        rclpy.shutdown()
        return

    keys = Keyboard()
    env = RobotEnv(args, node, keys, stop)
    server = Server(env, stop)
    try:
        with websockets.sync.server.serve(
            server.handler, args.host, args.port, compression=None, max_size=None, ping_interval=None
        ) as ws_server:
            say(f"[server] listening on ws://{args.host}:{args.port} -- waiting for the trainer (Ctrl-C to quit)")
            threading.Thread(target=ws_server.serve_forever, daemon=True).start()
            while not stop.is_set() and rclpy.ok():
                time.sleep(0.2)
    except KeyboardInterrupt:
        say("\nstopped by operator")
    finally:
        stop.set()
        time.sleep(0.3)  # let an in-flight chunk notice and stop streaming setpoints
        keys.restore()
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
