"""Scripted-expert demonstration collection for the T6 Mug-on-Plate [S] task.

Handle-side pinch expert (no wrist rotation; actions stay
[dx, dy, dz, 0, 0, 0, gripper]): the gripper descends centered over the +y
handle side, so the inner finger enters the cup mouth and the outer finger
passes outside the handle loop; closing sandwiches the +y rim wall AND the
handle's outer vertical bar together, then lifts and carries the mug to the
LEFT plate (world -y, stock LIBERO naming: the side that appears left in the
model-seen wrist image) per the paper's fixed training prompt "put mug on
left plate". A plain rim pinch at the +y rim point is impossible without
rotation: the outer finger would sweep through the handle span (y
0.038-0.063). Grasp constants measured on porcelain_mug collision geoms (see
t2_mug for the -y rim variant). OSC_POSE deltas in [-1, 1], gripper -1 open
/ +1 close.

Only successful episodes in which the book stayed standing and the right plate
stayed put are saved, in the libero_90 HDF5 demo layout so the existing
convert_single_task_hdf5_to_lerobot.py works unchanged.

Run:
    PYTHONPATH=$PWD/../../third_party/libero .venv/bin/python \
        t6_mug/collect_demos.py --num-demos 100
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
import t6_objects  # noqa: F401  (registers standing_black_book)

from libero.libero.envs import OffScreenRenderEnv

# Mug geometry in the mug body frame at scene yaw 0 (measured on
# porcelain_mug collision geoms): rim ring center (0, -0.016), radius 0.040,
# wall half-thickness 0.0024 -> +y rim wall inner face at y = 0.0216. Handle
# on the +y side; its outer vertical bar spans y 0.0557-0.0633, z
# 0.036-0.076. The grasp centers the fingers midway between the rim inner
# face and the handle outer face, so closing captures rim wall + handle bar.
RIM_INNER_Y = 0.0216
HANDLE_OUTER_Y = 0.0633
GRASP_XY_OFFSET = np.array([0.0, (RIM_INNER_Y + HANDLE_OUTER_Y) / 2])  # +y handle side
GRASP_Z_OFFSET = 0.079  # eef grip site relative to mug body origin z
HOVER = 0.10
LIFT = 0.13
POS_SCALE = 0.05  # OSC_POSE output_max: action 1.0 == 5 cm


@dataclasses.dataclass
class Args:
    bddl: str = str(pathlib.Path(__file__).parent / "bddl" / "LIVING_ROOM_SCENE_T6_put_mug_on_left_plate.bddl")
    target_plate: str = "plate_1"  # left plate (stock LIBERO naming, world -y)
    out: str = str(pathlib.Path(__file__).parent / "demos" / "T6_put_mug_on_left_plate_demo.hdf5")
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

    def __init__(self, target_plate: str, noise: float, rng: np.random.RandomState):
        self.target_plate = target_plate
        self.noise = noise
        self.rng = rng
        self.phase = "hover"
        self.hold = 0
        self.grasp_ref = None  # grasp point frozen at the end of "close"

    def act(self, obs):
        mug = obs["porcelain_mug_1_pos"]
        plate = obs[f"{self.target_plate}_pos"]
        eef = obs["robot0_eef_pos"]
        # Track the live mug until it is grasped; afterwards the mug moves with
        # the hand, so later phases must use the frozen grasp-time reference or
        # the target would chase the carried mug upward forever.
        if self.grasp_ref is None:
            grasp = np.array([mug[0] + GRASP_XY_OFFSET[0], mug[1] + GRASP_XY_OFFSET[1], mug[2] + GRASP_Z_OFFSET])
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
            # Closed-loop on the carried mug: steer so the MUG lands on the
            # plate center, robust to slip/rotation in the pinch.
            mug_err = plate[:2] - mug[:2]
            target, gripper = np.array([eef[0] + mug_err[0], eef[1] + mug_err[1], grasp[2] + LIFT]), 1.0
            if np.linalg.norm(mug_err) < 0.015:
                self.phase = "lower"
        elif self.phase == "lower":
            mug_err = plate[:2] - mug[:2]
            target, gripper = np.array([eef[0] + mug_err[0], eef[1] + mug_err[1], plate[2] + 0.095]), 1.0
            if abs(eef[2] - target[2]) < 0.012 and np.linalg.norm(mug_err) < 0.015:
                self.phase, self.hold = "release", 0
        elif self.phase == "release":
            target, gripper = eef.copy(), -1.0
            self.hold += 1
            if self.hold >= 10:
                self.phase, self.hold = "retreat", 0
        else:  # retreat
            target, gripper = np.array([plate[0], plate[1], plate[2] + 0.20]), -1.0
            self.hold += 1

        delta = np.clip((target - eef) / POS_SCALE, -1.0, 1.0)
        if self.phase == "lift":
            # Gentle acceleration so the thin rim pinch does not slip.
            delta[2] = min(delta[2], 0.5)
        if self.phase in ("hover", "transport", "retreat") and self.noise > 0:
            delta = np.clip(delta + self.rng.normal(0, self.noise, 3), -1.0, 1.0)
        return np.array([*delta, 0.0, 0.0, 0.0, gripper], dtype=np.float32), self.phase


def collect_episode(env, target_plate, seed, noise, max_steps):
    env.seed(seed)
    env.reset()
    init_state = env.get_sim_state().copy()
    # Let objects settle on the table before acting (mirrors the eval loop's
    # num_steps_wait); these frames are not recorded.
    for _ in range(12):
        obs, _, _, _ = env.step([0.0] * 7)

    distractors = ["standing_black_book_1", "plate_2"]
    distractor_start = {m: obs[f"{m}_pos"].copy() for m in distractors}

    expert = ScriptedExpert(target_plate, noise, np.random.RandomState(seed))
    traj = {"actions": [], "agentview_rgb": [], "eye_in_hand_rgb": [], "ee_pos": [], "ee_ori": [],
            "gripper_states": [], "joint_states": [], "states": []}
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
        obs, _, done, _ = env.step(action.tolist())
        if done and phase == "retreat":
            break

    # The book must not have been knocked over (xy shift or height drop).
    distractors_ok = all(
        np.linalg.norm(obs[f"{m}_pos"][:2] - distractor_start[m][:2]) < 0.03 for m in distractors
    ) and abs(obs["standing_black_book_1_pos"][2] - distractor_start["standing_black_book_1"][2]) < 0.03
    return done and distractors_ok, traj, init_state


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
        {"problem_name": "libero_living_room_tabletop_manipulation",
         "domain_name": "robosuite", "language_instruction": language}
    )
    grp.attrs["macros_image_convention"] = "opengl"
    grp.attrs["tag"] = "t6-scripted-v1"

    saved, seed, attempts, total_frames = 0, args.seed_start, 0, 0
    while saved < args.num_demos:
        success, traj, init_state = collect_episode(
            env, args.target_plate, seed, args.action_noise, args.max_steps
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
        print(f"seed {seed}: {'SUCCESS' if success else 'fail'} "
              f"({len(traj['actions'])} steps) [{saved}/{args.num_demos}, attempts {attempts}]")
        seed += 1

    grp.attrs["num_demos"] = saved
    grp.attrs["total"] = total_frames
    f.close()
    env.close()
    print(f"saved {saved} demos ({total_frames} frames, {attempts} attempts) -> {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
