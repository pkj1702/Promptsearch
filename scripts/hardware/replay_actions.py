#!/usr/bin/env python3
"""Replay a converted episode's actions on the arm, open loop, with no policy.

This is the gate that proves the action space round-trips. Everything else --
loss curves, offline metrics -- can look healthy while the delta convention is
wrong, and you only find out when the arm moves the wrong way. Run this on three
throwaway demos before collecting the other ~397.

What it checks: integrating the dataset's actions from the episode's first state
and commanding the result reproduces the demonstrated motion. If the rotation
delta were composed in the body frame instead of the world frame, or if Euler
wrap had leaked in, the arm visibly diverges here.

Two-stage, deliberately:

    # 1. on the GPU box -- validate the trajectory, no robot involved
    uv run scripts/hardware/inspect_dataset.py --episode 0 --export ep0.npz
    uv run scripts/hardware/replay_actions.py --episode-npz ep0.npz

    # 2. rsync ep0.npz to the robot PC, then (arm powered, e-stop in hand)
    python replay_actions.py --episode-npz ep0.npz --execute

Without ``--execute`` nothing is commanded and rclpy is never imported, so stage 1
runs anywhere. Stage 2 needs scipy in the collection venv:

    pip install scipy

Safety: the arm moves to the episode's start pose first, then follows the
integrated trajectory. Both moves are confirmed at the prompt, per-step
magnitudes are checked against ``--max-step-mm`` / ``--max-step-rad``, and the
whole trajectory is bounds-checked before anything is enabled. Keep a hand on
the e-stop regardless -- the start pose may be far from where the arm is now.
"""

import argparse
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as task_registry

# The dataset state orientation is a rotvec RELATIVE to home; recover absolute with this.
R_HOME = Rotation.from_rotvec(task_registry.R_HOME_ROTVEC)
GRIPPER_MIN = 0.0
GRIPPER_MAX = 850.0


def integrate(state0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Actions -> absolute [x, y, z, roll, pitch, yaw] waypoints, mm and rad.

    Must mirror convert_hw_to_lerobot.build_state_actions exactly: translation adds,
    rotation composes in the WORLD frame (``R_cmd = dR @ R_cur``), gripper is absolute.
    The stored state orientation is relative to home, so the absolute start is
    ``R_home @ R_rel``.
    """
    pos = state0[0:3].astype(np.float64).copy()
    rot = R_HOME * Rotation.from_rotvec(state0[3:6])

    waypoints = []
    for action in actions:
        pos = pos + action[0:3]
        rot = Rotation.from_rotvec(action[3:6]) * rot
        rpy = rot.as_euler("xyz")  # inverse of the recorder's RPY -> rotvec
        waypoints.append([*pos, *rpy, float(action[6])])
    return np.array(waypoints)


def check_trajectory(waypoints: np.ndarray, actions: np.ndarray, args) -> list[str]:
    """Everything that can be checked without touching the robot."""
    problems = []

    step_mm = np.linalg.norm(actions[:, 0:3], axis=1)
    step_rad = np.linalg.norm(actions[:, 3:6], axis=1)
    if step_mm.max() > args.max_step_mm:
        problems.append(f"max step {step_mm.max():.1f} mm exceeds --max-step-mm {args.max_step_mm}")
    if step_rad.max() > args.max_step_rad:
        problems.append(f"max rotation step {step_rad.max():.3f} rad exceeds --max-step-rad {args.max_step_rad}")

    xyz = waypoints[:, 0:3]
    lo, hi = np.array(args.workspace_min), np.array(args.workspace_max)
    out_of_bounds = ((xyz < lo) | (xyz > hi)).any(axis=1).sum()
    if out_of_bounds:
        problems.append(f"{out_of_bounds}/{len(xyz)} waypoints outside --workspace-min/--workspace-max")

    gripper = waypoints[:, 6]
    if gripper.min() < GRIPPER_MIN - 20 or gripper.max() > GRIPPER_MAX + 20:
        problems.append(f"gripper range [{gripper.min():.0f}, {gripper.max():.0f}] outside the xArm's ~0..850")

    print(f"waypoints    : {len(waypoints)}")
    print(f"step size    : max {step_mm.max():.1f} mm, {step_rad.max():.3f} rad; mean {step_mm.mean():.1f} mm")
    print(f"x range (mm) : {xyz[:, 0].min():8.1f} .. {xyz[:, 0].max():8.1f}")
    print(f"y range (mm) : {xyz[:, 1].min():8.1f} .. {xyz[:, 1].max():8.1f}")
    print(f"z range (mm) : {xyz[:, 2].min():8.1f} .. {xyz[:, 2].max():8.1f}")
    print(f"gripper      : {gripper.min():.0f} .. {gripper.max():.0f}")
    return problems


def compare_to_reference(waypoints: np.ndarray, states: np.ndarray) -> None:
    """The integrated trajectory should match the recorded states it came from."""
    n = min(len(waypoints), len(states) - 1)
    pos_err = np.linalg.norm(waypoints[:n, 0:3] - states[1 : n + 1, 0:3], axis=1)
    # states orientation is relative to home; lift to absolute to compare with waypoints.
    ref_rot = R_HOME * Rotation.from_rotvec(states[1 : n + 1, 3:6])
    cmd_rot = Rotation.from_euler("xyz", waypoints[:n, 3:6])
    rot_err = (cmd_rot * ref_rot.inv()).magnitude()
    print(f"vs recorded  : translation max {pos_err.max():.4e} mm, rotation max {rot_err.max():.4e} rad")
    if pos_err.max() > 1e-2 or rot_err.max() > 1e-4:
        print("  FAIL: integration does not reproduce the recorded trajectory -- do not run this on the arm")
        sys.exit(1)
    print("  OK: integration reproduces the recorded trajectory")


def confirm(message: str) -> bool:
    try:
        return input(f"{message} [type 'yes' to continue]: ").strip().lower() == "yes"
    except (KeyboardInterrupt, EOFError):
        print()
        return False


def execute(waypoints: np.ndarray, args) -> None:
    """Command the trajectory. Imported lazily so dry runs need no ROS."""
    import rclpy
    from rclpy.node import Node
    from xarm_msgs.msg import RobotMsg
    from xarm_msgs.srv import GetInt16
    from xarm_msgs.srv import GripperMove
    from xarm_msgs.srv import MoveCartesian
    from xarm_msgs.srv import SetFloat32
    from xarm_msgs.srv import SetInt16
    from xarm_msgs.srv import SetInt16ById

    class ReplayNode(Node):
        def __init__(self):
            super().__init__("replay_actions")
            self.motion_enable = self.create_client(SetInt16ById, "/xarm/motion_enable")
            self.set_mode = self.create_client(SetInt16, "/xarm/set_mode")
            self.set_state = self.create_client(SetInt16, "/xarm/set_state")
            self.get_state = self.create_client(GetInt16, "/xarm/get_state")
            self.set_position = self.create_client(MoveCartesian, "/xarm/set_position")
            self.gripper_move = self.create_client(GripperMove, "/xarm/set_gripper_position")
            self.gripper_enable = self.create_client(SetInt16, "/xarm/set_gripper_enable")
            self.gripper_mode = self.create_client(SetInt16, "/xarm/set_gripper_mode")
            self.gripper_speed = self.create_client(SetFloat32, "/xarm/set_gripper_speed")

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
            ]
            for client, name in clients:
                while not client.wait_for_service(timeout_sec=1.0):
                    self.get_logger().info(f"waiting for {name}...")

            self.achieved = []
            self.create_subscription(RobotMsg, "/xarm/robot_states", self._state_cb, 10)

        def _state_cb(self, msg):
            self.latest_pose = np.array(msg.pose)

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

        def wait_ready(self, timeout_s: float = 10.0):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                result = self._call(self.get_state, GetInt16.Request())
                if result is not None and result.data == 2:
                    return
                time.sleep(0.02)
            self.get_logger().warn("timed out waiting for the arm to reach the ready state")

        def move_pose(self, pose, speed, acc):
            self._call(
                self.set_position,
                MoveCartesian.Request(pose=[float(v) for v in pose], speed=speed, acc=acc, mvtime=0.0),
            )
            self.wait_ready()

        def move_gripper(self, position):
            clamped = float(np.clip(position, GRIPPER_MIN, GRIPPER_MAX))
            self._call(self.gripper_move, GripperMove.Request(pos=clamped))

        def record_achieved(self):
            self.latest_pose = None
            deadline = time.monotonic() + 1.0
            while self.latest_pose is None and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.05)
            self.achieved.append(self.latest_pose if self.latest_pose is not None else np.full(6, np.nan))

    rclpy.init()
    node = ReplayNode()
    try:
        node.enable()

        start = waypoints[0]
        print(f"\nstart pose: xyz {np.round(start[0:3], 1)} mm, rpy {np.round(start[3:6], 3)} rad")
        if not confirm("Move the arm to the episode's START pose? It may be far from the current pose."):
            print("aborted")
            return
        node.move_pose(start[0:6], speed=args.approach_speed, acc=args.acc)
        node.move_gripper(start[6])
        time.sleep(1.0)

        if not confirm(f"Replay {len(waypoints)} waypoints at {args.speed} mm/s?"):
            print("aborted")
            return

        for t, waypoint in enumerate(waypoints):
            node.move_pose(waypoint[0:6], speed=args.speed, acc=args.acc)
            node.move_gripper(waypoint[6])
            node.record_achieved()
            if t % 10 == 0:
                print(f"  {t}/{len(waypoints)}  xyz {np.round(waypoint[0:3], 1)}")

        achieved = np.array(node.achieved)
        valid = ~np.isnan(achieved).any(axis=1)
        if valid.any():
            err = np.linalg.norm(achieved[valid, 0:3] - waypoints[valid, 0:3], axis=1)
            print(f"\ntracking error vs commanded: mean {err.mean():.2f} mm, max {err.max():.2f} mm")
            print("Large error here is the controller (speed/acc/reachability), not the action space --")
            print("the action space is what the dry-run 'vs recorded' check validates.")
        print("\nreplay finished")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episode-npz", required=True, help="written by inspect_dataset.py --export")
    p.add_argument("--execute", action="store_true", help="actually command the arm (default: dry run)")
    p.add_argument("--speed", type=float, default=50.0, help="Cartesian speed, mm/s")
    p.add_argument("--approach-speed", type=float, default=30.0, help="speed for the initial move to the start pose")
    p.add_argument("--acc", type=float, default=500.0)
    p.add_argument("--max-step-mm", type=float, default=50.0, help="abort if any single step is larger")
    p.add_argument("--max-step-rad", type=float, default=0.5)
    p.add_argument("--workspace-min", type=float, nargs=3, default=[100.0, -500.0, 0.0], metavar=("X", "Y", "Z"))
    p.add_argument("--workspace-max", type=float, nargs=3, default=[700.0, 500.0, 700.0], metavar=("X", "Y", "Z"))
    return p.parse_args()


def main():
    args = parse_args()
    data = np.load(args.episode_npz, allow_pickle=False)
    actions = data["actions"]
    state0 = data["state0"]
    print(f"episode   : {data['repo_name']} #{data['episode']} @ {data['fps']} Hz")
    print(f"prompt    : {str(data['instruction'])!r}")
    print(f"actions   : {actions.shape}\n")

    waypoints = integrate(state0, actions)
    problems = check_trajectory(waypoints, actions, args)
    print()
    compare_to_reference(waypoints, data["states"])

    if problems:
        print("\nrefusing to run:")
        for problem in problems:
            print(f"  - {problem}")
        print("Adjust the limits if these are expected for your workspace, then re-run.")
        sys.exit(1)

    if not args.execute:
        print("\nDry run only. Re-run with --execute on the robot PC to command the arm.")
        return

    execute(waypoints, args)


if __name__ == "__main__":
    main()
