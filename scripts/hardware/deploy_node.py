#!/usr/bin/env python3
"""Run a trained ICON xArm pi0.5 policy on the real arm (ROS 2 client).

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
import os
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

    def _state_cb(self, msg):
        self.pose = np.array(msg.pose)  # [x,y,z (mm), r,p,y (rad)]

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

    def move_pose(self, pose6, speed, acc):
        self._call(
            self.set_position,
            MoveCartesian.Request(pose=[float(v) for v in pose6], speed=speed, acc=acc, mvtime=0.0),
        )
        self.wait_ready()

    def move_gripper(self, position):
        self._call(self.gripper_move, GripperMove.Request(pos=float(np.clip(position, GRIPPER_MIN, GRIPPER_MAX))))

    # -- observation -------------------------------------------------------

    def get_observation(self, prompt):
        """Block until fresh camera + pose + gripper, then build the policy obs.

        State orientation is the real wrist orientation encoded RELATIVE to home
        (rotvec of R_home^-1 @ R_current) -- the same encoding the converter uses.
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
        return obs, pose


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
    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = DeployNode(args)
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    meta = client.get_server_metadata()
    prompt = args.prompt or meta.get("instruction", "") or args.task
    node.get_logger().info(f"connected to ws://{args.host}:{args.port}; prompt={prompt!r}")

    try:
        while rclpy.ok() and node.pose is None:
            rclpy.spin_once(node, timeout_sec=0.1)

        node.enable()
        if not confirm("Start closed-loop policy execution on the arm?"):
            print("aborted")
            return

        executed = 0
        while rclpy.ok() and executed < args.max_steps:
            obs, pose = node.get_observation(prompt)
            # np.array (not asarray) to COPY: the websocket hands back arrays backed by
            # a read-only msgpack buffer, and scipy's Rotation.from_rotvec rejects those
            # with "buffer source array is read-only".
            action_chunk = np.array(client.infer(obs)["actions"], dtype=np.float64)  # (H, 7)
            if len(action_chunk) < args.replan_steps:
                node.get_logger().warn(f"chunk {len(action_chunk)} < replan {args.replan_steps}; executing all")

            # Integrate translation AND rotation from the CURRENT pose. The POLICY
            # decides how much to rotate (0 for tasks it learned don't rotate, real for
            # ones that do); the executor just applies it. Rotation deltas are
            # world-frame (R_cmd = dR @ R_cur), matching the converter and
            # replay_actions.py. Gripper is absolute. Re-anchoring each replan keeps it
            # closed-loop.
            target_xyz = pose[0:3].copy()
            rot = Rotation.from_euler("xyz", pose[3:6])
            for a in action_chunk[: args.replan_steps]:
                target_xyz = target_xyz + a[0:3]
                rot = Rotation.from_rotvec(a[3:6]) * rot
                err = check_target(target_xyz, a, args)
                if err is not None:
                    node.get_logger().error(f"SAFETY STOP: {err}")
                    return
                node.move_pose([*target_xyz, *rot.as_euler("xyz")], speed=args.speed, acc=args.acc)
                node.move_gripper(a[6])
                executed += 1
                if executed % 10 == 0:
                    node.get_logger().info(f"step {executed}: xyz {np.round(target_xyz, 1)} gripper {a[6]:.0f}")
                if executed >= args.max_steps:
                    break

        node.get_logger().info(f"done after {executed} steps")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
