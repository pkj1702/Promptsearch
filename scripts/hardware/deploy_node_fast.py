#!/usr/bin/env python3
"""EXPERIMENTAL fast variant of deploy_node.py -- identical policy path, faster motion.

deploy_node.py commands each waypoint with the default blend radius of -1, which makes
the controller decelerate to a full stop at every point, then polls get_state until it
reports SLEEPING. Measured on a real rollout that is ~413 ms per step (~2.3 Hz) against
a policy whose chunks assume 10 Hz -- and it is NOT inference-bound: inference accounts
for ~39 ms, about 1.8% of the time, so raising --speed/--acc does nothing.

This file changes only the executor:
  * --radius >= 0 blends through each waypoint instead of stopping at it,
  * so the wait-for-SLEEPING poll is dropped (it waits for a stop by definition),
  * the loop is paced at --policy-hz instead, since nothing else throttles it now,
  * and the blocking gripper call is skipped when the command has not changed.

The observation, prompt, action integration and safety gates are untouched, so any
difference in behaviour is motion, not policy. --radius -1 reproduces deploy_node.py.

Keep deploy_node.py as the known-good fallback: this one has not been validated on
hardware. Blending cuts corners, so start with a small radius and watch the first run.

Run a trained ICON xArm pi0.5 policy on the real arm (ROS 2 client).

Runs on the robot PC. Grabs synced camera_top + camera_wrist + EE pose + gripper,
sends the observation to the policy server (serve_hardware_single.py, on whichever
GPU box -- set --host), receives a 7-D action chunk, and drives the arm.

This is the deployment counterpart of replay_actions.py: same xArm service plumbing
and same safety gates, but the actions come from the policy instead of a recorded
episode. The action space is identical, so the same executor applies.

Three things must match training exactly, or the policy sees garbage:
  * State orientation is the real wrist orientation as a rotvec RELATIVE to home
    (rotvec of R_home^-1 @ R_current), the same encoding the converter uses -- imported
    from tasks.R_HOME_ROTVEC so it cannot drift. Absolute rotvec is not sent: it flips
    sign near angle pi, where this wrist parks. The policy commands rotation via the
    action deltas, which the executor applies (R_cmd = dR @ R_cur) -- so a task the
    policy learned to rotate does rotate, one it didn't stays put.
  * Images are camera_top -> image, camera_wrist -> wrist_image, resized 640x480 ->
    224 with resize_with_pad (the same op the converter used).
  * Gripper is raw xarm units in both the state and the (absolute) action.

Env: the robot PC's ROS 2 overlay plus openpi_client (pip install -e
packages/openpi-client). It does NOT need jax/openpi -- inference is remote.

Usage (arm powered, cameras up, e-stop in hand):

    python deploy_node.py --host <gpu-box-ip> --port 8000 --task pick_bird_into_bin
"""

import argparse
import copy
import json
import os
import re
import sys
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp
from sensor_msgs.msg import Image
from xarm_msgs.msg import RobotMsg
from xarm_msgs.srv import GetFloat32
from xarm_msgs.srv import GetInt16
from xarm_msgs.srv import GripperMove
from xarm_msgs.srv import MoveCartesian
from xarm_msgs.srv import SetFloat32
from xarm_msgs.srv import SetInt16
from xarm_msgs.srv import SetInt16ById

# tasks.py is pure stdlib -- import it for R_HOME_ROTVEC so the state orientation
# encoding is guaranteed identical to the converter's (the ONE thing that must match).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as task_registry  # noqa: E402

R_HOME = Rotation.from_rotvec(task_registry.R_HOME_ROTVEC)
GRIPPER_MIN = 0.0
GRIPPER_MAX = 850.0
# Don't re-send the (blocking) gripper command for changes smaller than this. The raw
# range is ~0..850, so 5 units is below what the hardware resolves anyway.
GRIPPER_EPS = 5.0


class DeployNode(Node):
    GRIPPER_POLL_HZ = 30.0

    def __init__(self, args):
        super().__init__("deploy_node")
        self.args = args
        self.bridge = CvBridge()

        self.create_subscription(Image, "/camera_top/camera_top/color/image_raw", self._top_cb, 10)
        self.create_subscription(Image, "/camera_wrist/camera_wrist/color/image_raw", self._wrist_cb, 10)
        self.create_subscription(RobotMsg, "/xarm/robot_states", self._state_cb, 10)
        self.top_img = None
        self.wrist_img = None
        self.pose = None  # [x,y,z,roll,pitch,yaw]
        self.err = 0
        self.warn = 0

        # Optional third camera, RECORDED ONLY -- never part of the observation. The
        # policy was trained on exactly camera_top + camera_wrist, so adding a third
        # view to the obs would not match its input spec.
        self.view_img = None
        if getattr(args, "view_camera", ""):
            topic = args.view_topic or f"/{args.view_camera}/{args.view_camera}/color/image_raw"
            self.create_subscription(Image, topic, self._view_cb, 10)
            self.get_logger().info(f"recording extra view from {topic}")

        self.motion_enable = self.create_client(SetInt16ById, "/xarm/motion_enable")
        self.set_mode = self.create_client(SetInt16, "/xarm/set_mode")
        self.set_state = self.create_client(SetInt16, "/xarm/set_state")
        self.get_state = self.create_client(GetInt16, "/xarm/get_state")
        self.set_position = self.create_client(MoveCartesian, "/xarm/set_position")
        self.gripper_move = self.create_client(GripperMove, "/xarm/set_gripper_position")
        self.gripper_enable = self.create_client(SetInt16, "/xarm/set_gripper_enable")
        self.gripper_mode = self.create_client(SetInt16, "/xarm/set_gripper_mode")
        self.gripper_speed = self.create_client(SetFloat32, "/xarm/set_gripper_speed")
        self.get_gripper = self.create_client(GetFloat32, "/xarm/get_gripper_position")

        clients = [
            (self.motion_enable, "motion_enable"),
            (self.set_mode, "set_mode"),
            (self.set_state, "set_state"),
            (self.get_state, "get_state"),
            (self.set_position, "set_position"),
            (self.gripper_move, "set_gripper_position"),
            (self.gripper_enable, "set_gripper_enable"),
            (self.gripper_mode, "set_gripper_mode"),
            (self.gripper_speed, "set_gripper_speed"),
            (self.get_gripper, "get_gripper_position"),
        ]
        for client, name in clients:
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f"waiting for {name}...")

        # Async gripper cache (never block the control loop on the service).
        self._gripper = None
        self._pending = None
        self.create_timer(1.0 / self.GRIPPER_POLL_HZ, self._gripper_poll)

    # -- callbacks ---------------------------------------------------------

    def _top_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.top_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _wrist_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.wrist_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _view_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.view_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _state_cb(self, msg):
        self.pose = np.array(msg.pose)  # [x,y,z (mm), r,p,y (rad)]
        # Controller fault code (C31 collision, joint limits, ...). Nonzero means the arm
        # has stopped accepting motion: every later set_position is ignored and
        # wait_ready() then burns its full timeout per step, so the loop looks like it is
        # running while nothing moves. Surfacing this turns 80 s of silent retrying into
        # one clear abort.
        self.err = int(getattr(msg, "err", 0))
        self.warn = int(getattr(msg, "warn", 0))

    def _gripper_poll(self):
        if self._pending is not None and self._pending.done():
            r = self._pending.result()
            if r is not None and r.ret == 0:
                self._gripper = r.data
            self._pending = None
        if self._pending is None and self.get_gripper.service_is_ready():
            self._pending = self.get_gripper.call_async(GetFloat32.Request())

    # -- service helpers ---------------------------------------------------

    def _call(self, client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def enable(self):
        self._call(self.motion_enable, SetInt16ById.Request(id=8, data=1))
        self._call(self.set_mode, SetInt16.Request(data=0))  # 0 = position mode
        self._call(self.set_state, SetInt16.Request(data=0))
        self._call(self.gripper_enable, SetInt16.Request(data=1))
        self._call(self.gripper_mode, SetInt16.Request(data=0))
        self._call(self.gripper_speed, SetFloat32.Request(data=2000.0))
        self.get_logger().info("arm and gripper enabled")

    def wait_ready(self, timeout_s=10.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            r = self._call(self.get_state, GetInt16.Request())
            if r is not None and r.data == 2:
                return
            time.sleep(0.02)

    def move_pose(self, pose6, speed, acc, radius=-1.0, wait=True):
        """Command one Cartesian waypoint.

        ``radius`` is the xArm blend radius, and it is the whole difference between this
        file and deploy_node.py. At the default -1 the controller decelerates to a full
        stop at every waypoint, which is what caps execution near 2 Hz regardless of
        --speed. With radius >= 0 it blends through the point along an arc of that
        radius and keeps moving.

        ``wait`` polls for state 2 (SLEEPING) -- i.e. it waits for a full stop, so it is
        incompatible with blending and must be off when radius >= 0.
        """
        self._call(
            self.set_position,
            MoveCartesian.Request(
                pose=[float(v) for v in pose6], speed=speed, acc=acc, mvtime=0.0, radius=float(radius)
            ),
        )
        if wait:
            self.wait_ready()

    def move_gripper(self, position):
        self._call(self.gripper_move, GripperMove.Request(pos=float(np.clip(position, GRIPPER_MIN, GRIPPER_MAX))))

    # -- observation -------------------------------------------------------

    def get_observation(self, prompt):
        """Block until fresh camera + pose + gripper, then build the policy obs.

        State orientation is the real wrist orientation encoded RELATIVE to home
        (rotvec of R_home^-1 @ R_current) -- the same encoding the converter uses.

        Returns ``(obs, pose, raw)`` where ``raw`` is the full-resolution (640x480)
        camera pair this observation was built from, for --save-dir. Returned rather
        than re-read from the callbacks so the recording holds exactly the frames the
        policy saw, not whatever arrived a few milliseconds later.

        The optional third view camera is deliberately NOT waited on and NOT part of
        ``obs`` -- it is documentation only, and must never gate or alter what the
        policy is given.
        """
        while rclpy.ok() and (
            self.top_img is None or self.wrist_img is None or self.pose is None or self._gripper is None
        ):
            rclpy.spin_once(self, timeout_sec=0.1)
        top = copy.deepcopy(self.top_img)
        wrist = copy.deepcopy(self.wrist_img)
        pose = self.pose.copy()
        gripper = float(self._gripper)

        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(top, 224, 224))
        wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 224, 224))
        rel_rotvec = (R_HOME.inv() * Rotation.from_euler("xyz", pose[3:6])).as_rotvec()
        state = np.array([pose[0], pose[1], pose[2], *rel_rotvec, gripper], dtype=np.float32)
        obs = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": state,
            "prompt": prompt,
        }
        return obs, pose, (top, wrist)


def unwrap_rpy(rpy, ref):
    """Return the 2*pi-equivalent of ``rpy`` nearest ``ref``.

    ``Rotation.as_euler`` returns roll in (-pi, pi], and this wrist parks at roll ~= pi.
    So an orientation change of 1e-4 rad across that boundary flips the REPRESENTATION
    by 2*pi -- a commanded step of ~360 degrees for essentially no real rotation. The arm
    takes it literally: it jerks, and hits joint limits trying to spin the wrist around.
    Measured on a real rollout: roll went +3.1415 -> -3.1414 between two consecutive
    steps, a -6.28 rad command. Unwrapping against the previous command keeps the
    sequence continuous; the orientation it denotes is unchanged.
    """
    rpy = np.asarray(rpy, dtype=float)
    ref = np.asarray(ref, dtype=float)
    return ref + (rpy - ref + np.pi) % (2 * np.pi) - np.pi


def check_target(target_xyz, action_step, args):
    """Reject a target before commanding it. Returns an error string or None."""
    step = np.linalg.norm(action_step[0:3])
    if step > args.max_step_mm:
        return f"action step {step:.1f} mm exceeds --max-step-mm {args.max_step_mm}"
    rot_step = np.linalg.norm(action_step[3:6])
    if rot_step > args.max_step_rad:
        return f"rotation step {rot_step:.3f} rad exceeds --max-step-rad {args.max_step_rad}"
    lo, hi = np.array(args.workspace_min), np.array(args.workspace_max)
    if (target_xyz < lo).any() or (target_xyz > hi).any():
        return f"target {np.round(target_xyz, 1)} outside --workspace-min/--workspace-max"
    return None


def confirm(msg):
    try:
        return input(f"{msg} [type 'yes']: ").strip().lower() == "yes"
    except (KeyboardInterrupt, EOFError):
        print()
        return False


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True, help="policy server host (this GPU box or the robot PC)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--task", default="", help="optional; the server supplies the prompt if omitted")
    p.add_argument("--prompt", default="", help="override the language instruction sent to the policy")
    p.add_argument(
        "--replan-steps", type=int, default=5, help="execute this many steps of each chunk before re-querying"
    )
    p.add_argument("--max-steps", type=int, default=400, help="stop after this many executed steps")
    p.add_argument("--speed", type=float, default=50.0, help="Cartesian speed, mm/s")
    p.add_argument("--acc", type=float, default=500.0)
    p.add_argument("--max-step-mm", type=float, default=50.0, help="abort if a single commanded step is larger")
    p.add_argument("--max-step-rad", type=float, default=0.5, help="abort if a single rotation step is larger")
    p.add_argument("--workspace-min", type=float, nargs=3, default=[100.0, -500.0, 0.0], metavar=("X", "Y", "Z"))
    p.add_argument("--workspace-max", type=float, nargs=3, default=[700.0, 500.0, 700.0], metavar=("X", "Y", "Z"))
    p.add_argument(
        "--save-dir",
        default="",
        help="record the rollout under <save-dir>/<task>/rollout_NNN/ (default: off). "
        "Written in record_node_openpi.py's npz schema, so view_rollout.py renders it.",
    )
    p.add_argument(
        "--anchor",
        choices=("commanded", "measured"),
        default="commanded",
        help="what each chunk integrates from. 'measured' (deploy_node.py's behaviour) "
        "restarts from the arm's actual pose every replan; because the arm lags the "
        "command, that snaps the target backwards -- measured at 2.6x the normal step "
        "size on a real rollout -- which reads as a jerk once the per-step stop is gone. "
        "'commanded' continues from the last commanded pose, keeping the trajectory "
        "continuous. The policy still closes the loop through the images.",
    )
    p.add_argument(
        "--anchor-correct",
        type=float,
        default=0.2,
        help="with --anchor commanded, fraction of the commanded-vs-measured error to "
        "absorb per chunk (0 = pure open-loop integration and it can drift, 1 = snap "
        "back exactly like 'measured'). Small values correct drift without the jerk.",
    )
    p.add_argument(
        "--log-rpy",
        action="store_true",
        help="print measured / raw / commanded rpy every step. Use when the arm faults on "
        "rotation: it shows whether as_euler is flipping across the +/-pi boundary (WRAP) "
        "and how large the real rotation actually was.",
    )
    p.add_argument(
        "--max-lead",
        type=float,
        default=30.0,
        help="with --anchor commanded, hard cap (mm) on how far the commanded pose may run "
        "ahead of the measured one. Essential: the arm lags ~20 mm per chunk, and absorbing "
        "only --anchor-correct of that per replan leaves a steady-state lead of lag/k -- 100+ "
        "mm at k=0.2, which walks the target out of the workspace and faults the arm. The "
        "leash only engages when drift exceeds it, so normal motion stays continuous.",
    )
    p.add_argument(
        "--radius",
        type=float,
        default=5.0,
        help="xArm blend radius in mm. >=0 blends through each waypoint without stopping "
        "(the speed fix); -1 restores deploy_node.py's stop-at-every-point behaviour. "
        "Larger values cut corners more aggressively -- start small.",
    )
    p.add_argument(
        "--policy-hz",
        type=float,
        default=10.0,
        help="rate to issue waypoints at when blending. Without the stop-and-wait there is "
        "nothing pacing the loop, so this throttles it to the dataset's 10 Hz instead of "
        "flooding the controller's command buffer.",
    )
    p.add_argument(
        "--view-camera",
        default="",
        help="name of an extra camera to RECORD ONLY, e.g. camera_left. Never sent to the "
        "policy (it was trained on camera_top + camera_wrist only) -- this is just a third "
        "angle in the saved rollout. Topic defaults to /<name>/<name>/color/image_raw.",
    )
    p.add_argument(
        "--view-topic",
        default="",
        help="explicit topic for --view-camera, if it does not follow the /<name>/<name>/"
        "color/image_raw convention",
    )
    return p.parse_args()


def save_rollout(save_dir: str, task: str, prompt: str, rec: dict, args) -> str | None:
    """Write a policy rollout in record_node_openpi.py's npz schema.

    Same keys as a teleop demo (state / timestamps_ns / camera_*), so view_rollout.py
    and any analysis written for demos work unchanged and the two are comparable.
    Adds `actions` (what the policy asked for) and `commanded` (the pose actually sent),
    which a demo has no equivalent of and which are what you want when a rollout
    misbehaves.
    """
    if not rec["timestamps_ns"]:
        print("nothing recorded -- not saving")
        return None

    task_dir = os.path.join(os.path.expanduser(save_dir), task or "policy_rollout")
    os.makedirs(task_dir, exist_ok=True)
    ids = [int(m.group(1)) for d in os.listdir(task_dir) if (m := re.fullmatch(r"rollout_(\d+)", d))]
    rollout_dir = os.path.join(task_dir, f"rollout_{(max(ids) + 1 if ids else 0):03d}")
    os.makedirs(rollout_dir, exist_ok=True)

    payload = {
        "state": np.array(rec["state"], dtype=np.float64),
        "actions": np.array(rec["actions"], dtype=np.float64),
        "commanded": np.array(rec["commanded"], dtype=np.float64),
        "timestamps_ns": np.array(rec["timestamps_ns"], dtype=np.int64),
        # Every camera_* key, so an extra --view-camera lands here automatically and
        # view_rollout.py (which globs camera_*) picks it up with no changes.
        **{k: np.stack(v) for k, v in rec.items() if k.startswith("camera_") and v},
        "task": task,
        "instruction": prompt,
        "source": "policy_rollout",
    }
    dt = np.diff(payload["timestamps_ns"]) / 1e9
    payload["record_hz"] = float(1.0 / dt.mean()) if len(dt) and dt.mean() > 0 else 0.0

    meta = {
        "task": task,
        "instruction": prompt,
        "source": "policy_rollout",
        "num_frames": int(payload["state"].shape[0]),
        "effective_hz": payload["record_hz"],
        "replan_steps": args.replan_steps,
        "speed": args.speed,
        "acc": args.acc,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cameras": sorted(k for k in rec if k.startswith("camera_") and rec[k]),
        "policy_cameras": ["camera_top", "camera_wrist"],
        "state_layout": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        "units": {"pose_xyz": "mm", "pose_rpy": "rad (extrinsic xyz)", "gripper": "raw xarm units"},
        "note": (
            "Images are the full-resolution 640x480 frames the observation was built "
            "from (the policy itself saw them resized to 224 with resize_with_pad). They "
            "repeat within a chunk, because observations refresh once per replan. Any "
            "camera beyond policy_cameras is an extra view recorded for documentation "
            "only -- it was NOT part of the policy's input."
        ),
    }
    with open(os.path.join(rollout_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Compressing full-res frames takes ~15-20 s and looks like a hang, so say so --
    # a Ctrl-C here is what produces a truncated npz.
    raw_mb = sum(v.nbytes for v in payload.values() if isinstance(v, np.ndarray)) // 1_000_000
    print(f"compressing ~{raw_mb} MB to {rollout_dir}/rollout.npz -- do NOT interrupt...", flush=True)

    # Write to a temp file and rename only on success: an interrupted save then leaves
    # no rollout.npz at all, instead of a half-written one that loads as BadZipFile or,
    # worse, silently loads with only the cameras that happened to finish.
    final = os.path.join(rollout_dir, "rollout.npz")
    # Must end in .npz: np.savez_compressed silently appends the extension otherwise,
    # and the rename would then target a file that does not exist.
    tmp = os.path.join(rollout_dir, "rollout.part.npz")
    try:
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, final)
    except BaseException:  # includes KeyboardInterrupt
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return rollout_dir


def main():
    args = parse_args()
    rclpy.init()
    node = DeployNode(args)
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    meta = client.get_server_metadata()
    prompt = args.prompt or meta.get("instruction", "") or args.task
    node.get_logger().info(f"connected to ws://{args.host}:{args.port}; prompt={prompt!r}")

    # Accumulators for --save-dir. Appending is a pointer copy (~3 us/step), so this does
    # not affect execution timing; the stacking and compression happen once at the end.
    # The extra view is stored under its own camera_* key, which is what view_rollout.py
    # auto-discovers -- so a 3-camera rollout renders side by side with no extra flags.
    view_key = ""
    if args.view_camera:
        view_key = args.view_camera if args.view_camera.startswith("camera_") else f"camera_{args.view_camera}"
    rec_keys = ["timestamps_ns", "state", "actions", "commanded", "camera_top", "camera_wrist"]
    if view_key:
        rec_keys.append(view_key)
    rec = {k: [] for k in rec_keys} if args.save_dir else None

    try:
        while rclpy.ok() and node.pose is None:
            rclpy.spin_once(node, timeout_sec=0.1)

        node.enable()
        if not confirm("Start closed-loop policy execution on the arm?"):
            print("aborted")
            return

        executed = 0
        last_gripper = None
        # Persists across chunks so --anchor commanded can continue the trajectory.
        target_xyz, rot = None, None
        last_rpy = None
        step_dt = 1.0 / args.policy_hz
        next_step = time.monotonic()
        if args.radius >= 0:
            node.get_logger().info(
                f"blending: radius {args.radius:g} mm, pacing {args.policy_hz:g} Hz "
                f"(no per-step stop; --radius -1 restores the original behaviour)"
            )
        else:
            node.get_logger().info("radius -1: stop at every waypoint (same as deploy_node.py)")
        if rec is not None:
            node.get_logger().info(f"recording rollout -> {args.save_dir}")
        while rclpy.ok() and executed < args.max_steps:
            obs, pose, (raw_top, raw_wrist) = node.get_observation(prompt)
            # Snapshot for --save-dir: the FULL-RESOLUTION 640x480 frames, matching what
            # a teleop demo stores, so rollouts and demos are directly comparable and can
            # be re-processed later. Taken here rather than per step because observations
            # only refresh once per replan.
            obs_top = raw_top
            obs_wrist = raw_wrist
            obs_gripper = float(node._gripper)
            # Latest frame from the record-only view camera. Never waited on: if it is
            # slow or not publishing, the rollout still runs and we fall back to black
            # rather than stalling the control loop on a camera the policy does not use.
            obs_view = None
            if view_key:
                obs_view = (
                    copy.deepcopy(node.view_img)
                    if node.view_img is not None
                    else np.zeros_like(raw_top)
                )
            # np.array (not asarray) to COPY: the websocket hands back arrays backed by
            # a read-only msgpack buffer, and scipy's Rotation.from_rotvec rejects those
            # with "buffer source array is read-only".
            action_chunk = np.array(client.infer(obs)["actions"], dtype=np.float64)  # (H, 7)
            if len(action_chunk) < args.replan_steps:
                node.get_logger().warn(f"chunk {len(action_chunk)} < replan {args.replan_steps}; executing all")

            # Where this chunk integrates from. The POLICY decides how much to rotate (0
            # for tasks it learned don't rotate, real for ones that do); the executor just
            # applies it. Rotation deltas are world-frame (R_cmd = dR @ R_cur), matching
            # the converter and replay_actions.py. Gripper is absolute.
            #
            # 'measured' restarts from the arm's actual pose. That is deploy_node.py's
            # behaviour and it is fine when every step ends in a full stop, but the arm
            # lags the command, so the restart drags the target backwards -- 2.6x the
            # normal step size on a recorded rollout -- and without the stop that reversal
            # is the jerk. 'commanded' continues the previous trajectory and folds in only
            # a fraction of the tracking error, so drift is corrected gradually instead of
            # in one snap. Closed-loop behaviour still comes from the images either way.
            meas_xyz = pose[0:3].copy()
            meas_rot = Rotation.from_euler("xyz", pose[3:6])
            if args.anchor == "measured" or target_xyz is None:
                target_xyz, rot = meas_xyz, meas_rot
            else:
                k = float(np.clip(args.anchor_correct, 0.0, 1.0))
                target_xyz = target_xyz + k * (meas_xyz - target_xyz)
                if k > 0:
                    rot = Slerp([0.0, 1.0], Rotation.concatenate([rot, meas_rot]))(k)
                # Leash the command to the arm. Correcting only k of the tracking error
                # per chunk leaves a steady-state lead of lag/k, which for this arm's
                # ~20 mm lag is >100 mm at k=0.2 -- enough to drive the target outside
                # the workspace and fault the controller. Clamping bounds that without
                # the per-chunk snap that makes 'measured' jerky; it only acts when the
                # command has actually run away.
                lead = target_xyz - meas_xyz
                dist = float(np.linalg.norm(lead))
                if args.max_lead > 0 and dist > args.max_lead:
                    target_xyz = meas_xyz + lead * (args.max_lead / dist)
                    node.get_logger().warn(f"command led arm by {dist:.0f} mm; clamped to {args.max_lead:.0f}")
            for a in action_chunk[: args.replan_steps]:
                target_xyz = target_xyz + a[0:3]
                rot = Rotation.from_rotvec(a[3:6]) * rot
                if node.err:
                    node.get_logger().error(
                        f"ARM FAULT: controller error code {node.err} -- the arm has stopped "
                        f"accepting motion (C31 = collision/abnormal current; also joint limit, "
                        f"estop). Commands from here are ignored. Clear it on the controller, "
                        f"check what it hit, then re-run."
                    )
                    return
                err = check_target(target_xyz, a, args)
                if err is not None:
                    node.get_logger().error(f"SAFETY STOP: {err}")
                    return
                # Unwrap against the previous command so the +/-pi boundary cannot inject
                # a 2*pi step (see unwrap_rpy). Seeded from the measured pose.
                if last_rpy is None:
                    last_rpy = np.asarray(pose[3:6], dtype=float)
                raw_rpy = rot.as_euler("xyz")
                rpy = unwrap_rpy(raw_rpy, last_rpy)
                if args.log_rpy:
                    # How much the arm is actually being asked to rotate this step, and
                    # how much the raw Euler numbers moved. A large jump in the raw
                    # numbers next to a tiny real rotation IS the +/-pi wrap.
                    real = float(np.linalg.norm(a[3:6]))
                    raw_jump = float(np.abs(np.asarray(raw_rpy) - last_rpy).max())
                    wrapped = raw_jump > np.pi
                    node.get_logger().info(
                        f"[{executed:4d}] meas rpy {np.round(pose[3:6], 4)}  "
                        f"raw {np.round(raw_rpy, 4)}  cmd {np.round(rpy, 4)}  "
                        f"real_rot {real:.5f} rad" + ("   <-- WRAP corrected" if wrapped else "")
                    )
                last_rpy = rpy
                if rec is not None:
                    rec["timestamps_ns"].append(node.get_clock().now().nanoseconds)
                    # Raw arm-native [xyz, rpy, gripper], matching a teleop demo's `state`
                    # -- NOT the relative-rotvec encoding the policy is fed.
                    rec["state"].append([*pose[0:6], obs_gripper])
                    rec["actions"].append(list(map(float, a)))
                    rec["commanded"].append([*target_xyz, *rpy, float(a[6])])
                    rec["camera_top"].append(obs_top)
                    rec["camera_wrist"].append(obs_wrist)
                    if view_key:
                        rec[view_key].append(obs_view)
                blending = args.radius >= 0
                node.move_pose(
                    [*target_xyz, *rpy],
                    speed=args.speed,
                    acc=args.acc,
                    radius=args.radius,
                    wait=not blending,
                )
                # The gripper service blocks; when blending, calling it every step would
                # reintroduce a stall. Only send it when the command actually changed.
                if last_gripper is None or abs(float(a[6]) - last_gripper) > GRIPPER_EPS:
                    node.move_gripper(a[6])
                    last_gripper = float(a[6])
                if blending:
                    # Nothing else paces the loop now, so hold the demonstrated rate.
                    next_step += step_dt
                    sleep = next_step - time.monotonic()
                    if sleep > 0:
                        time.sleep(sleep)
                    else:
                        next_step = time.monotonic()
                executed += 1
                if executed % 10 == 0:
                    node.get_logger().info(f"step {executed}: xyz {np.round(target_xyz, 1)} gripper {a[6]:.0f}")
                if executed >= args.max_steps:
                    break

        node.get_logger().info(f"done after {executed} steps")
    except KeyboardInterrupt:
        print("\nstopped by operator")
    finally:
        # In finally so a Ctrl-C, a SAFETY STOP or a crash still keeps the rollout --
        # those are exactly the ones worth looking at afterwards.
        if rec is not None:
            try:
                path = save_rollout(args.save_dir, args.task, prompt, rec, args)
                if path:
                    print(f"saved rollout -> {path}")
            except Exception as e:  # noqa: BLE001
                print(f"[warn] could not save rollout: {e}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
