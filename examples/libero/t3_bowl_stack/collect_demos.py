"""Scripted-expert demonstration collection for the T3 Bowl-Stacking [C] task.

Training direction: "stack white bowl on gray bowl" (white = source, gray = target).

Grasp strategy (measured from the akita bowl collision geometry, shared by both
color clones): rim pinch on the +y side of the source bowl. The bowl wall is a
thin (~2.6 mm) cone flaring from r~0.031 at the bottom to r~0.053 at the rim
top (0.052 m above the body origin). With the default gripper yaw the fingers
close along world y, so the fingers straddle the +y rim wall, close, lift, and
carry the bowl over the target bowl. Nested bowls cannot be released while the
fingers are still inside the target rim, so the source (which hangs ~10-18 deg
tilted from the one-sided pinch) is lowered until its low side rests on the
target's inner wall and then released; the cone self-centers it. Same action convention as the LIBERO human demos: OSC_POSE deltas in
[-1, 1], gripper -1 open / +1 close.

Only successful episodes (matching BDDL goal) in which the target bowl did not
move are saved, in the libero_90 HDF5 layout so
convert_single_task_hdf5_to_lerobot.py works unchanged.

Run:
    PYTHONPATH=$PWD/../../third_party/libero .venv/bin/python \
        t3_bowl_stack/collect_demos.py --num-demos 100
"""

import dataclasses
import json
import math
import pathlib
import sys

import h5py
import imageio
import numpy as np
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.absolute()))
import egl_device

# Must run before anything imports mujoco/robosuite/libero (render-only process).
egl_device.sync_egl_device_with_cuda()

import t3_objects  # noqa: F401  (registers plain_gray_bowl / plain_white_bowl)

from libero.libero.envs import OffScreenRenderEnv

# Bowl geometry in the bowl body frame (identical for both color clones).
RIM_TOP_Z = 0.052            # rim top above body origin
GRASP_DEPTH = 0.022          # how far below the rim top the grip site goes
GRASP_WALL_RADIUS = 0.045    # wall radius at that depth (cone: 0.031 -> 0.053)
GRASP_XY_OFFSET = np.array([0.0, GRASP_WALL_RADIUS])   # +y rim point
GRASP_Z_OFFSET = RIM_TOP_Z - GRASP_DEPTH
HOVER = 0.10
LIFT = 0.15
DROP_HEIGHT = 0.045          # source origin above target origin at release: bowl bottom ~0.3 cm below the
                             # target rim top, so the tilted low side already rests on the target inner wall
                             # and self-centers when released (60/60 in the sweep; 0.058 gave ~92%)
POS_SCALE = 0.05             # OSC_POSE output_max: action 1.0 == 5 cm


@dataclasses.dataclass
class Args:
    bddl: str = str(pathlib.Path(__file__).parent / "bddl" / "KITCHEN_SCENE_T3_stack_white_bowl_on_gray_bowl.bddl")
    source: str = "white_bowl_1"
    target: str = "gray_bowl_1"
    out: str = str(pathlib.Path(__file__).parent / "demos" / "T3_stack_white_bowl_on_gray_bowl_demo.hdf5")
    num_demos: int = 100
    seed_start: int = 1000
    max_steps: int = 400
    action_noise: float = 0.03  # gaussian noise on translation actions, adds diversity
    num_debug_videos: int = 3
    resolution: int = 256


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class ScriptedExpert:
    """Waypoint state machine emitting OSC_POSE delta actions."""

    def __init__(self, source: str, target: str, noise: float, rng: np.random.RandomState):
        self.source = source
        self.target = target
        self.noise = noise
        self.rng = rng
        self.phase = "hover"
        self.hold = 0
        self.grasp_ref = None  # grasp point frozen at the end of "close"
        self.retreat_xy = None

    def act(self, obs):
        src = obs[f"{self.source}_pos"]
        tgt = obs[f"{self.target}_pos"]
        eef = obs["robot0_eef_pos"]
        # Track the live bowl until it is grasped; afterwards it moves with the
        # hand, so later phases use the frozen grasp-time reference.
        if self.grasp_ref is None:
            grasp = np.array([src[0] + GRASP_XY_OFFSET[0], src[1] + GRASP_XY_OFFSET[1], src[2] + GRASP_Z_OFFSET])
        else:
            grasp = self.grasp_ref

        gripper = -1.0
        if self.phase == "hover":
            target = grasp + [0, 0, HOVER]
            if np.linalg.norm(eef - target) < 0.015:
                self.phase = "descend"
        elif self.phase == "descend":
            target = grasp
            if np.linalg.norm(eef - target) < 0.008:
                self.phase, self.hold = "close", 0
        elif self.phase == "close":
            target, gripper = grasp, 1.0
            self.hold += 1
            if self.hold >= 12:
                self.phase = "lift"
                self.grasp_ref = grasp.copy()
        elif self.phase == "lift":
            target, gripper = grasp + [0, 0, LIFT], 1.0
            if abs(eef[2] - target[2]) < 0.02:
                self.phase = "transport"
        elif self.phase == "transport":
            # Closed-loop on the carried bowl: steer so the SOURCE bowl center
            # lands over the target bowl center, robust to slip in the pinch.
            err = tgt[:2] - src[:2]
            target, gripper = np.array([eef[0] + err[0], eef[1] + err[1], grasp[2] + LIFT]), 1.0
            if np.linalg.norm(err) < 0.012:
                self.phase = "lower"
        elif self.phase == "lower":
            err = tgt[:2] - src[:2]
            z_goal = tgt[2] + DROP_HEIGHT + GRASP_Z_OFFSET
            target, gripper = np.array([eef[0] + err[0], eef[1] + err[1], z_goal]), 1.0
            if abs(eef[2] - z_goal) < 0.01 and np.linalg.norm(err) < 0.012:
                self.phase, self.hold = "release", 0
        elif self.phase == "release":
            target, gripper = eef.copy(), -1.0
            self.hold += 1
            if self.hold >= 14:
                self.phase, self.hold = "retreat", 0
                self.retreat_xy = eef[:2].copy()
        else:  # retreat
            # Straight up only: the inner finger is still inside the dropped
            # bowl, so any lateral motion here drags the bowl off the target.
            target, gripper = np.array([self.retreat_xy[0], self.retreat_xy[1], tgt[2] + 0.25]), -1.0
            self.hold += 1

        delta = np.clip((target - eef) / POS_SCALE, -1.0, 1.0)
        if self.phase == "lift":
            # Gentle acceleration so the thin rim pinch does not slip.
            delta[2] = min(delta[2], 0.5)
        if self.phase == "lower":
            delta[2] = max(delta[2], -0.5)
        if self.phase in ("hover", "transport") and self.noise > 0:
            delta = np.clip(delta + self.rng.normal(0, self.noise, 3), -1.0, 1.0)
        return np.array([*delta, 0.0, 0.0, 0.0, gripper], dtype=np.float32), self.phase


def collect_episode(env, source, target, seed, noise, max_steps):
    env.seed(seed)
    env.reset()
    init_state = env.get_sim_state().copy()
    # Let objects settle on the table before acting (mirrors the eval loop's
    # num_steps_wait); these frames are not recorded.
    for _ in range(12):
        obs, _, _, _ = env.step([0.0] * 7)
    target_start = obs[f"{target}_pos"].copy()

    expert = ScriptedExpert(source, target, noise, np.random.RandomState(seed))
    traj = {"actions": [], "agentview_rgb": [], "eye_in_hand_rgb": [], "ee_pos": [], "ee_ori": [],
            "gripper_states": [], "joint_states": [], "states": [], "phases": []}
    done = False
    for _ in range(max_steps):
        action, phase = expert.act(obs)
        traj["agentview_rgb"].append(obs["agentview_image"])
        traj["eye_in_hand_rgb"].append(obs["robot0_eye_in_hand_image"])
        traj["ee_pos"].append(obs["robot0_eef_pos"].copy())
        traj["ee_ori"].append(quat2axisangle(obs["robot0_eef_quat"].copy()))
        traj["gripper_states"].append(obs["robot0_gripper_qpos"].copy())
        traj["joint_states"].append(obs["robot0_joint_pos"].copy())
        traj["states"].append(env.get_sim_state().copy())
        traj["actions"].append(action)
        traj["phases"].append(phase)
        obs, _, done, _ = env.step(action.tolist())
        if done and phase == "retreat":
            break

    target_ok = np.linalg.norm(obs[f"{target}_pos"][:2] - target_start[:2]) < 0.03
    return done and target_ok, traj, init_state


def main(args: Args):
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_dir = out_path.parent / "debug_videos"
    video_dir.mkdir(exist_ok=True)

    env = OffScreenRenderEnv(
        bddl_file_name=args.bddl, camera_heights=args.resolution, camera_widths=args.resolution
    )
    language = env.language_instruction
    print(f"language: {language!r}")

    f = h5py.File(out_path, "w")
    grp = f.create_group("data")
    grp.attrs["bddl_file_name"] = args.bddl
    grp.attrs["problem_info"] = json.dumps(
        {"problem_name": "libero_kitchen_tabletop_manipulation",
         "domain_name": "robosuite", "language_instruction": language}
    )
    grp.attrs["macros_image_convention"] = "opengl"
    grp.attrs["tag"] = "t3-scripted-v1"

    saved, seed, attempts, total_frames = 0, args.seed_start, 0, 0
    while saved < args.num_demos:
        success, traj, init_state = collect_episode(
            env, args.source, args.target, seed, args.action_noise, args.max_steps
        )
        attempts += 1
        if success:
            demo = grp.create_group(f"demo_{saved}")
            demo.attrs["seed"] = seed
            demo.attrs["init_state"] = init_state
            demo.create_dataset("actions", data=np.stack(traj["actions"]))
            demo.create_dataset("states", data=np.stack(traj["states"]))
            obs_grp = demo.create_group("obs")
            for key in ["agentview_rgb", "eye_in_hand_rgb", "ee_pos", "ee_ori", "gripper_states", "joint_states"]:
                data = np.stack(traj[key])
                kwargs = dict(compression="gzip", compression_opts=4) if "rgb" in key else {}
                obs_grp.create_dataset(key, data=data, **kwargs)
            total_frames += len(traj["actions"])
            if saved < args.num_debug_videos:
                imageio.mimwrite(
                    video_dir / f"demo_{saved}.mp4",
                    [fr[::-1] for fr in traj["agentview_rgb"]], fps=20,
                )
            saved += 1
        last_phase = traj["phases"][-1] if traj["phases"] else "-"
        print(f"seed {seed}: {'SUCCESS' if success else 'fail'} "
              f"({len(traj['actions'])} steps, ended in {last_phase}) [{saved}/{args.num_demos}, attempts {attempts}]")
        seed += 1

    grp.attrs["num_demos"] = saved
    grp.attrs["total"] = total_frames
    f.close()
    env.close()
    print(f"saved {saved} demos ({total_frames} frames, {attempts} attempts) -> {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
