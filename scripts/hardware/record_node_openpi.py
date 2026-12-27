#!/usr/bin/env python3
"""Record xArm demonstrations for pi0.5 training.

Runs on the robot PC, inside the ROS 2 collection venv (python3.10, created with
``--system-site-packages`` so Humble's rclpy / cv_bridge / xarm_msgs are visible).
It does NOT import openpi, torch or jax -- conversion happens on the GPU box.

Derived from ``icon_arm/record_node.py`` (VisionRecorderNode), with the changes
needed to produce a trainable dataset:

  * task / instruction / split are recorded with every rollout (pi0.5 is
    language-conditioned; the original recorder saved no instruction at all),
  * cameras, output path and episode count are CLI arguments rather than
    hardcoded, and rollout ids auto-increment instead of being typed in,
  * many episodes per launch, with a keep/discard prompt after each,
  * camera calibration is not loaded -- pi0.5 uses RGB only, so the stale
    ``CALIBRATION_ROOT`` / intrinsics tables are simply not a dependency.

Everything is stored in raw arm-native units (xyz in mm, rpy in radians, gripper
in its native ~-10..850 range). All representation changes -- rotvec, deltas,
resizing, 20->10 Hz -- happen in ``convert_hw_to_lerobot.py``, so the raw data
stays re-interpretable.

Usage (robot PC):

    source /opt/ros/humble/setup.bash
    source ~/xArm_ws_humble/install/setup.bash  # NOT ~/xArm_ws (py3.8 xarm_msgs)
    source ~/venvs/pi05_taco/bin/activate      # the ROS venv, not pi05_taco/.venv

    python record_node_openpi.py --task pick_bird_into_bin --num-episodes 50
"""

import argparse
import copy
import json
import os
import re
import signal
import sys
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from xarm_msgs.msg import RobotMsg
from xarm_msgs.srv import GetFloat32

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as task_registry

DEFAULT_CAMERAS = ("camera_top", "camera_wrist")
DEFAULT_OUT_ROOT = os.path.expanduser("~/icon_arm_data/raw")


class StreamStalled(RuntimeError):
    """A camera or robot_state stream went quiet mid-episode."""


class _StopRequested(Exception):
    """The operator pressed Ctrl-C while an episode was recording."""


class OpenPiRecorder(Node):
    """Records synchronized {EE pose, gripper, joint angles, RGB} at a fixed rate."""

    GRIPPER_POLL_HZ = 30.0
    GRIPPER_REQUEST_TIMEOUT_S = 2.0
    # Refuse to keep an episode where the gripper cache was empty for more than
    # this fraction of frames -- the gripper column would be a held constant.
    MAX_GRIPPER_FALLBACK_FRAC = 0.05

    def __init__(self, cameras, record_hz: float):
        super().__init__("record_node_openpi")
        self.cameras = list(cameras)
        self.record_hz = record_hz

        self.create_subscription(RobotMsg, "/xarm/robot_states", self._robot_state_cb, 10)
        self.received_robot_state = False
        self.robot_state = None

        self.get_gripper_position_client = self.create_client(GetFloat32, "/xarm/get_gripper_position")

        self.bridge = CvBridge()
        self.rgb_images = {}
        for cam in self.cameras:
            topic = f"/{cam}/{cam}/color/image_raw"
            self.create_subscription(Image, topic, self._make_rgb_cb(cam), 10)
            self.get_logger().info(f"subscribed to {topic}")

        # Async gripper-position cache: a background timer polls the service and
        # stashes the latest value, so the record loop never blocks on it.
        self._latest_gripper = None
        self._latest_gripper_ts_ns = 0
        self._pending_gripper_future = None
        self._pending_gripper_ts_ns = 0
        self.create_timer(1.0 / self.GRIPPER_POLL_HZ, self._gripper_poll_cb)

    # -- callbacks ---------------------------------------------------------

    def _robot_state_cb(self, msg):
        self.received_robot_state = True
        self.robot_state = msg

    def _make_rgb_cb(self, cam):
        def cb(msg):
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.rgb_images[cam] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return cb

    def _gripper_poll_cb(self):
        """Issue and harvest async gripper-position calls without blocking."""
        now_ns = self.get_clock().now().nanoseconds

        if self._pending_gripper_future is not None:
            if self._pending_gripper_future.done():
                result = self._pending_gripper_future.result()
                if result is not None and result.ret == 0:
                    self._latest_gripper = result.data
                    self._latest_gripper_ts_ns = now_ns
                self._pending_gripper_future = None
            elif (now_ns - self._pending_gripper_ts_ns) > self.GRIPPER_REQUEST_TIMEOUT_S * 1e9:
                # Abandon a stuck request -- driver is busy. Cache keeps last value.
                self._pending_gripper_future = None

        if self._pending_gripper_future is None and self.get_gripper_position_client.service_is_ready():
            self._pending_gripper_future = self.get_gripper_position_client.call_async(GetFloat32.Request())
            self._pending_gripper_ts_ns = now_ns

    # -- stream helpers ----------------------------------------------------

    def wait_for_streams(self, timeout_s: float = 30.0) -> None:
        """Block until every camera and the robot state have produced data.

        Called once at startup so the operator finds out about a dead camera
        before recording 50 episodes, not after.
        """
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            missing = [c for c in self.cameras if c not in self.rgb_images]
            if not missing and self.received_robot_state and self._latest_gripper is not None:
                shapes = {c: self.rgb_images[c].shape for c in self.cameras}
                self.get_logger().info(f"all streams live: {shapes}")
                return
        missing = [c for c in self.cameras if c not in self.rgb_images]
        raise RuntimeError(
            f"timed out waiting for streams after {timeout_s}s "
            f"(missing cameras: {missing or 'none'}, "
            f"robot_state: {self.received_robot_state}, gripper: {self._latest_gripper is not None})"
        )

    def flush(self) -> None:
        """Drop buffered frames so an episode starts on fresh data."""
        self.rgb_images = {}
        self.received_robot_state = False

    def _next_sample(self, stall_timeout_s: float = 5.0, should_stop=None):
        """Wait until the robot state AND every camera have a *new* frame.

        This is what keeps observation/action pairs tight, and it is the same
        staleness contract the inference node has to honor.

        Raises ``StreamStalled`` if a stream goes quiet for ``stall_timeout_s``,
        so a dead camera aborts the episode instead of hanging the session.
        """
        # timeout_sec so the C-level wait returns to Python periodically -- without
        # it a stalled camera makes Ctrl-C unresponsive until the next message lands.
        deadline = time.monotonic() + stall_timeout_s
        while (not self.received_robot_state) or (len(self.rgb_images) < len(self.cameras)):
            rclpy.spin_once(self, timeout_sec=0.1)
            if should_stop is not None and should_stop():
                raise _StopRequested
            if time.monotonic() > deadline:
                missing = [c for c in self.cameras if c not in self.rgb_images]
                raise StreamStalled(
                    f"no new data for {stall_timeout_s}s "
                    f"(missing cameras: {missing or 'none'}, robot_state: {self.received_robot_state})"
                )
        images = copy.deepcopy(self.rgb_images)
        state = self.robot_state
        self.received_robot_state = False
        self.rgb_images = {}
        return state, images

    # -- recording ---------------------------------------------------------

    def record_episode(self, max_seconds: float | None = None) -> dict:
        """Record until Ctrl-C (or ``max_seconds``). Returns raw arrays."""
        state, joint_angles, timestamps = [], [], []
        visual = {cam: [] for cam in self.cameras}
        period = 1.0 / self.record_hz
        next_deadline = time.monotonic() + period
        started = time.monotonic()

        last_gripper = None
        n_gripper_fallback = 0  # cache empty -- only before the first poll lands
        n_gripper_stale = 0  # cache older than one record period -- driver busy
        stale_age_ns = int(1e9 / self.record_hz)

        # Ctrl-C only sets a flag while recording; the loop checks it between
        # callbacks. Letting KeyboardInterrupt fire inside rclpy.spin_once can land
        # between a callback group's beginning_execution and ending_execution (the
        # window is wide while a 640x480 image is being taken), which leaves the
        # group marked busy forever: every later episode then gets no camera or
        # robot_state callbacks at all and dies with "stream stalled".
        stop_requested = False

        def _on_sigint(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        prev_sigint = signal.signal(signal.SIGINT, _on_sigint)

        self.flush()
        try:
            while True:
                if stop_requested:
                    raise _StopRequested
                robot_state, images = self._next_sample(should_stop=lambda: stop_requested)
                gripper = self._latest_gripper
                now_ns = self.get_clock().now().nanoseconds

                if gripper is None:
                    n_gripper_fallback += 1
                    # Hold the last known value so None never enters the array
                    # (it would force dtype=object and require allow_pickle).
                    gripper = last_gripper if last_gripper is not None else 0.0
                else:
                    if (now_ns - self._latest_gripper_ts_ns) > stale_age_ns:
                        n_gripper_stale += 1
                    last_gripper = gripper

                if len(robot_state.pose) != 6:
                    raise RuntimeError(f"expected 6-D pose from /xarm/robot_states, got {len(robot_state.pose)}")

                timestamps.append(now_ns)
                state.append(np.array([*robot_state.pose, gripper], dtype=np.float64))
                joint_angles.append(np.array(robot_state.angle, dtype=np.float64))
                for cam, img in images.items():
                    visual[cam].append(img[None])

                n = len(state)
                if n % int(self.record_hz) == 0:
                    self.get_logger().info(f"  {n / self.record_hz:5.1f}s  {n:5d} frames  gripper={gripper:7.1f}")

                if max_seconds is not None and (time.monotonic() - started) > max_seconds:
                    self.get_logger().info(f"reached --max-seconds ({max_seconds}s), stopping")
                    break

                sleep_time = next_deadline - time.monotonic()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    next_deadline += period
                else:
                    # Fell behind -- drop the missed slot, resync from now.
                    next_deadline = time.monotonic() + period
        except (KeyboardInterrupt, _StopRequested):
            self.get_logger().info("stopped by operator")
        except StreamStalled as e:
            self.get_logger().error(f"stream stalled: {e}")
            return {"_stalled": True}
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

        n = len(state)
        if n == 0:
            return {}

        out = {
            "state": np.array(state, dtype=np.float64),
            "joint_angles": np.array(joint_angles, dtype=np.float64),
            "timestamps_ns": np.array(timestamps, dtype=np.int64),
        }
        for cam, frames in visual.items():
            out[cam] = np.vstack(frames)

        dt = np.diff(out["timestamps_ns"]) / 1e9
        if len(dt):
            self.get_logger().info(
                f"{n} frames | period mean={dt.mean() * 1000:.1f}ms "
                f"min={dt.min() * 1000:.1f}ms max={dt.max() * 1000:.1f}ms "
                f"(effective {1.0 / dt.mean():.1f} Hz)"
            )
        if n_gripper_stale:
            self.get_logger().warn(
                f"gripper cache stale on {n_gripper_stale}/{n} frames ({100 * n_gripper_stale / n:.1f}%)"
            )
        if n_gripper_fallback:
            frac = n_gripper_fallback / n
            self.get_logger().warn(f"gripper cache EMPTY on {n_gripper_fallback}/{n} frames ({100 * frac:.1f}%)")
            if frac > self.MAX_GRIPPER_FALLBACK_FRAC:
                out["_bad_gripper"] = True

        return out


def next_traj_id(task_dir: str) -> int:
    if not os.path.isdir(task_dir):
        return 0
    ids = [int(m.group(1)) for d in os.listdir(task_dir) if (m := re.fullmatch(r"rollout_(\d+)", d))]
    return max(ids) + 1 if ids else 0


def save_episode(task_dir: str, traj_id: int, arrays: dict, task: task_registry.Task, cameras, record_hz: float) -> str:
    rollout_dir = os.path.join(task_dir, f"rollout_{traj_id:03d}")
    os.makedirs(rollout_dir, exist_ok=True)

    meta = {
        "task": task.name,
        "instruction": task.instruction,
        "split": task.split,
        "cameras": list(cameras),
        "record_hz": record_hz,
        # The unit contract. The converter asserts on this rather than assuming.
        "units": {
            "pose_xyz": "mm",
            "pose_rpy": "rad (extrinsic xyz / roll-pitch-yaw)",
            "gripper": "raw xarm units (~-10..850)",
        },
        "state_layout": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        "num_frames": int(arrays["state"].shape[0]),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "operator": os.environ.get("ICON_OPERATOR", ""),
        # Free-text label for how this batch was collected (e.g. "wide apple initial
        # position range"), so batches of the same task stay distinguishable.
        "note": os.environ.get("ICON_NOTE", ""),
    }
    with open(os.path.join(rollout_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Duplicate the identifying fields into the npz as a safety net, so a
    # rollout that gets separated from its meta.json is still interpretable.
    payload = {k: v for k, v in arrays.items() if not k.startswith("_")}
    payload.update(task=task.name, instruction=task.instruction, split=task.split, record_hz=record_hz)
    np.savez_compressed(os.path.join(rollout_dir, "rollout.npz"), **payload)
    return rollout_dir


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="task name from tasks.py")
    p.add_argument("--num-episodes", type=int, default=None, help="default: the task's num_episodes")
    p.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS), help="comma-separated camera names")
    p.add_argument("--out-root", default=os.environ.get("ICON_RAW_ROOT", DEFAULT_OUT_ROOT))
    p.add_argument("--record-hz", type=float, default=20.0)
    p.add_argument("--max-seconds", type=float, default=None, help="auto-stop an episode after this long")
    p.add_argument("--min-frames", type=int, default=20, help="reject episodes shorter than this")
    return p.parse_args()


def prompt(msg: str) -> str:
    """input() that treats Ctrl-C / EOF as 'quit' instead of a traceback."""
    try:
        return input(msg).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        return "q"


def main():
    args = parse_args()
    task = task_registry.get(args.task)
    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    target = args.num_episodes if args.num_episodes is not None else task.num_episodes

    task_dir = os.path.join(args.out_root, task.split, task.name)
    os.makedirs(task_dir, exist_ok=True)

    # Default signal handling shuts down the rclpy context at the C level on the
    # first SIGINT, before the per-episode `except KeyboardInterrupt` below ever
    # runs -- breaking every episode after the first Ctrl-C. Handle it in Python
    # only.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = OpenPiRecorder(cameras, args.record_hz)
    try:
        node.get_logger().info(f"task     : {task.name} [{task.split}]")
        node.get_logger().info(f"prompt   : {task.instruction!r}")
        node.get_logger().info(f"cameras  : {cameras}")
        node.get_logger().info(f"out dir  : {task_dir}")
        if os.environ.get("ICON_NOTE"):
            node.get_logger().info(f"note     : {os.environ['ICON_NOTE']!r}")
        node.wait_for_streams()

        traj_id = next_traj_id(task_dir)
        if traj_id:
            node.get_logger().info(f"resuming: {traj_id} episode(s) already on disk")

        kept = 0
        while kept < target:
            remaining = target - kept
            ans = prompt(f"\n[{task.name}] rollout_{traj_id:03d} ({remaining} to go) -- Enter to record, 'q' to quit: ")
            if ans == "q":
                break

            print("recording... Ctrl-C to stop")
            arrays = node.record_episode(max_seconds=args.max_seconds)

            if arrays.pop("_stalled", False):
                print("  stream stalled -- discarded. Check the camera/driver, then press Enter to retry.")
                continue

            n = int(arrays["state"].shape[0]) if arrays else 0
            if n < args.min_frames:
                print(f"  only {n} frames (< --min-frames {args.min_frames}) -- discarded")
                continue
            if arrays.pop("_bad_gripper", False):
                print("  gripper service was unavailable for most of this episode -- discarded")
                continue

            ans = prompt(f"  {n} frames ({n / args.record_hz:.1f}s). keep? [Y/n/q]: ")
            if ans == "q":
                break
            if ans.startswith("n"):
                print("  discarded")
                continue

            path = save_episode(task_dir, traj_id, arrays, task, cameras, args.record_hz)
            kept += 1
            traj_id += 1
            print(f"  saved {path}  ({kept}/{target})")

        print(f"\ndone: {kept} new episode(s) for {task.name}; {next_traj_id(task_dir)} total on disk")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
