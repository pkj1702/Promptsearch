"""Scripted-expert demonstration collection for the t1 orange-juice-in-basket task.

Adapted from tomato_basket/collect_demos.py for the taller carton target:
the orange juice carton is an upright box (footprint ~5.25 cm square, total
height ~14.3 cm, settled center z ~0.070). Differences from the can expert:
  - pinch height is sampled in the UPPER body (0.090..0.115 m above the floor):
    lower pinches put the palm below the carton top (~0.143) and the hand
    collides with the carton on the way down,
  - wrist yaw in [-25, +25] deg (square cross-section; a 45-deg diagonal is
    ~7.4 cm, too close to the 8 cm gripper opening),
  - carry/release heights raised for the taller object (basket wall top
    ~0.153): carry center 0.25, release center 0.24..0.27.

Per-episode diversity: wrist yaw, pinch height, hover height, release height
and gaussian free-space action noise, plus the scene itself (zoned carton
positions and +-5 cm basket jitter re-sampled every seed — seeds 1000+ are
disjoint from the eval init states, seeds 0-49).

Only successful episodes in which the milk distractor stayed put are saved,
in the libero_90 HDF5 demo layout so convert_single_task_hdf5_to_lerobot.py
works unchanged.

Run (from examples/libero):
    PYTHONPATH=$PWD/../../third_party/libero MUJOCO_GL=osmesa \
        .venv/bin/python t1_milk_oj/collect_demos.py --num-demos 100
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
import t1_objects  # noqa: F401  (fixes understated horizontal_radius values)

from libero.libero.envs import OffScreenRenderEnv

CARTON_HALF_HEIGHT = 0.070  # settled center height above the floor (measured)
CARRY_CARTON_Z = 0.25  # carton center height while crossing the basket wall (top ~0.153)
POS_SCALE = 0.05  # OSC_POSE output_max: action 1.0 == 5 cm
ROT_SCALE = 0.5  # OSC_POSE output_max: action 1.0 == 0.5 rad

DISTRACTORS = ["milk_1"]


@dataclasses.dataclass
class Args:
    bddl: str = str(
        pathlib.Path(__file__).parent / "bddl" / "T1S_put_orange_juice_in_basket.bddl"
    )
    target: str = "orange_juice_1"
    out: str = str(pathlib.Path(__file__).parent / "demos" / "T1S_put_orange_juice_in_basket_demo.hdf5")
    num_demos: int = 100
    seed_start: int = 1000
    # Hard cap on distinct seeds tried (one attempt each); collection stops at num_demos successes or max_seeds attempts,
    # whichever comes first.
    max_seeds: int = 100
    max_steps: int = 400
    action_noise: float = 0.03  # gaussian noise on translation actions, adds diversity
    num_debug_videos: int = 5
    resolution: int = 256


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def quat2mat(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class ScriptedExpert:
    """Waypoint state machine emitting OSC_POSE delta actions.

    Per-episode grasp diversity: wrist yaw, pinch height, hover height and
    release height are sampled once in __init__ from the episode rng.
    """

    def __init__(self, target: str, noise: float, rng: np.random.RandomState):
        self.target = target
        self.noise = noise
        self.rng = rng
        self.phase = "hover"
        self.hold = 0
        self.grasp_ref = None  # eef grasp point frozen at the end of "close"
        self.rot0 = None  # eef rotation at episode start (yaw reference)
        # --- sampled grasp configuration ---
        self.yaw_target = rng.uniform(-math.pi / 7.2, math.pi / 7.2)  # +-25 deg
        self.pinch_z = rng.uniform(0.090, 0.115)  # finger contact height above floor
        self.hover = rng.uniform(0.10, 0.15)  # above the pinch point (carton top clears)
        self.release_carton_z = rng.uniform(0.24, 0.27)

    def _yaw_err(self, obs):
        rot = quat2mat(obs["robot0_eef_quat"])
        rel = rot @ self.rot0.T
        return self.yaw_target - math.atan2(rel[1, 0], rel[0, 0])

    def act(self, obs):
        carton = obs[f"{self.target}_pos"]
        basket = obs["basket_1_pos"]
        eef = obs["robot0_eef_pos"]
        if self.rot0 is None:
            self.rot0 = quat2mat(obs["robot0_eef_quat"])
        # Track the live carton until it is grasped; afterwards it moves with
        # the hand, so later phases use the frozen grasp-time reference.
        if self.grasp_ref is None:
            grasp = np.array([carton[0], carton[1], carton[2] - CARTON_HALF_HEIGHT + self.pinch_z])
        else:
            grasp = self.grasp_ref

        gripper = -1.0
        daz = 0.0
        if self.phase == "hover":
            target = grasp + [0, 0, self.hover]
            yaw_err = self._yaw_err(obs)
            daz = np.clip(yaw_err / ROT_SCALE, -1.0, 1.0)
            if np.linalg.norm(eef - target) < 0.015 and abs(yaw_err) < 0.05:
                self.phase = "descend"
        elif self.phase == "descend":
            target = grasp
            daz = np.clip(self._yaw_err(obs) / ROT_SCALE, -0.3, 0.3)
            if np.linalg.norm(eef - target) < 0.007:
                self.phase, self.hold = "close", 0
        elif self.phase == "close":
            target, gripper = grasp, 1.0
            self.hold += 1
            if self.hold >= 12:
                self.phase = "lift"
                self.grasp_ref = grasp.copy()
        elif self.phase == "lift":
            lift_z = CARRY_CARTON_Z - CARTON_HALF_HEIGHT + self.pinch_z
            target, gripper = np.array([grasp[0], grasp[1], lift_z]), 1.0
            if abs(eef[2] - target[2]) < 0.02:
                self.phase = "transport"
        elif self.phase == "transport":
            # Closed-loop on the carried carton: steer so the CARTON ends over
            # the basket center, robust to slip/rotation in the pinch.
            carton_err = basket[:2] - carton[:2]
            target, gripper = np.array([eef[0] + carton_err[0], eef[1] + carton_err[1], eef[2]]), 1.0
            if np.linalg.norm(carton_err) < 0.02:
                self.phase = "lower"
        elif self.phase == "lower":
            carton_err = basket[:2] - carton[:2]
            drop_eef_z = self.release_carton_z - CARTON_HALF_HEIGHT + self.pinch_z
            target, gripper = np.array([eef[0] + carton_err[0], eef[1] + carton_err[1], drop_eef_z]), 1.0
            if abs(eef[2] - target[2]) < 0.015 and np.linalg.norm(carton_err) < 0.025:
                self.phase, self.hold = "release", 0
        elif self.phase == "release":
            target, gripper = eef.copy(), -1.0
            self.hold += 1
            if self.hold >= 10:
                self.phase, self.hold = "retreat", 0
        else:  # retreat
            target, gripper = np.array([basket[0], basket[1] - 0.18, basket[2] + 0.35]), -1.0
            self.hold += 1

        delta = np.clip((target - eef) / POS_SCALE, -1.0, 1.0)
        if self.phase == "lift":
            # Gentle acceleration so the side pinch does not slip.
            delta[2] = min(delta[2], 0.5)
        if self.phase in ("hover", "transport", "retreat") and self.noise > 0:
            delta = np.clip(delta + self.rng.normal(0, self.noise, 3), -1.0, 1.0)
        return np.array([*delta, 0.0, 0.0, daz, gripper], dtype=np.float32), self.phase


def collect_episode(env, target, seed, noise, max_steps):
    env.seed(seed)
    env.reset()
    init_state = env.get_sim_state().copy()
    # Let objects settle on the floor before acting (mirrors the eval loop's
    # num_steps_wait); these frames are not recorded.
    for _ in range(12):
        obs, _, _, _ = env.step([0.0] * 7)

    distractor_start = {m: obs[f"{m}_pos"].copy() for m in DISTRACTORS}

    expert = ScriptedExpert(target, noise, np.random.RandomState(seed))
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

    distractors_ok = all(
        np.linalg.norm(obs[f"{m}_pos"][:2] - distractor_start[m][:2]) < 0.03 for m in DISTRACTORS
    )
    return done and distractors_ok, traj, init_state, expert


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
        {"problem_name": "libero_floor_manipulation",
         "domain_name": "robosuite", "language_instruction": language}
    )
    grp.attrs["macros_image_convention"] = "opengl"
    grp.attrs["tag"] = "t1-milk-oj-scripted-v1"

    saved, seed, attempts, total_frames = 0, args.seed_start, 0, 0
    while saved < args.num_demos and (seed - args.seed_start) < args.max_seeds:
        success, traj, init_state, expert = collect_episode(
            env, args.target, seed, args.action_noise, args.max_steps
        )
        attempts += 1
        if success:
            demo = grp.create_group(f"demo_{saved}")
            demo.attrs["seed"] = seed
            demo.attrs["init_state"] = init_state
            demo.attrs["grasp_yaw"] = expert.yaw_target
            demo.attrs["grasp_pinch_z"] = expert.pinch_z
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
              f"({len(traj['actions'])} steps, yaw {math.degrees(expert.yaw_target):+.0f} deg, "
              f"pinch_z {expert.pinch_z:.3f}) [{saved}/{args.num_demos}, attempts {attempts}]")
        seed += 1

    grp.attrs["num_demos"] = saved
    grp.attrs["total"] = total_frames
    f.close()
    env.close()
    print(f"saved {saved} demos ({total_frames} frames, {attempts} attempts) -> {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
