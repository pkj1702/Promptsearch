"""Sanity-check a converted ICON xArm episode before committing to a long run.

Two checks, both of which catch the failure modes that are expensive to discover
after 400 demos have been collected:

1. **Action integration.** Re-integrates the delta actions from the first state
   and compares against the recorded state trajectory. Translation must close to
   ~0; rotation must close to ~0 under ``R_cmd = dR @ R_cur``. A large rotation
   error means the delta was composed in the wrong frame (body vs world) or that
   Euler wrap leaked in -- neither is visible in the loss curve, but both make
   the policy uncontrollable on hardware.

2. **Video render.** Writes the base and wrist views side by side so you can see
   that frames, prompt and motion actually line up.

Usage:

    uv run scripts/hardware/inspect_dataset.py --repo-name aayushis196/icon_arm --episode 0
"""

import dataclasses
import os
import pathlib
import sys

import cv2
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from scipy.spatial.transform import Rotation
import tyro

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as task_registry

# State orientation is a rotvec RELATIVE to home; lift to absolute for the check.
R_HOME = Rotation.from_rotvec(task_registry.R_HOME_ROTVEC)


@dataclasses.dataclass
class Args:
    repo_name: str = "aayushis196/icon_arm"
    episode: int = 0
    out: pathlib.Path = pathlib.Path("episode.mp4")
    fps: int = 10
    export: pathlib.Path | None = None
    """Also write a small npz (start state + actions + prompt) for replay_actions.py
    to execute on the robot PC. rsync it over; it carries no images."""


def to_hwc_uint8(image) -> np.ndarray:
    """LeRobot hands back float CHW in [0, 1]; the recorder stored uint8 HWC."""
    arr = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def episode_range(dataset: LeRobotDataset, episode: int) -> range:
    index = dataset.episode_data_index
    return range(int(index["from"][episode]), int(index["to"][episode]))


def main(args: Args) -> None:
    dataset = LeRobotDataset(args.repo_name)
    n_episodes = dataset.num_episodes
    if not 0 <= args.episode < n_episodes:
        raise SystemExit(f"episode {args.episode} out of range (dataset has {n_episodes})")

    frames = [dataset[i] for i in episode_range(dataset, args.episode)]
    states = np.stack([np.asarray(f["state"]) for f in frames])
    actions = np.stack([np.asarray(f["actions"]) for f in frames])
    task = frames[0].get("task", "<no task>")

    print(f"episode {args.episode}/{n_episodes - 1}: {len(frames)} frames @ {args.fps} Hz")
    print(f"prompt: {task!r}")

    # --- check 1: integrate the actions back into a trajectory ---------------
    # State orientation is relative to home; lift to absolute (R_home @ R_rel) so the
    # absolute-frame action deltas compose correctly.
    pos = states[0, 0:3].copy()
    rot = R_HOME * Rotation.from_rotvec(states[0, 3:6])
    pos_err, rot_err = [], []
    for t in range(len(frames) - 1):
        pos = pos + actions[t, 0:3]
        rot = Rotation.from_rotvec(actions[t, 3:6]) * rot  # world-frame: dR @ R_cur
        pos_err.append(np.linalg.norm(pos - states[t + 1, 0:3]))
        rot_err.append((rot * (R_HOME * Rotation.from_rotvec(states[t + 1, 3:6])).inv()).magnitude())

    pos_err, rot_err = np.array(pos_err), np.array(rot_err)
    print("\naction integration (should be ~0):")
    print(f"  translation  max {pos_err.max():.4e} mm   mean {pos_err.mean():.4e} mm")
    print(f"  rotation     max {rot_err.max():.4e} rad  mean {rot_err.mean():.4e} rad")
    if pos_err.max() > 1e-2 or rot_err.max() > 1e-4:
        print("  FAIL: actions do not reproduce the state trajectory -- do not train on this")
    else:
        print("  OK")

    print(
        "\ngripper: "
        f"min {states[:, 6].min():.1f}  max {states[:, 6].max():.1f}  "
        f"unique {len(np.unique(np.round(states[:, 6])))}"
    )

    if args.export is not None:
        np.savez(
            args.export,
            state0=states[0],
            states=states,
            actions=actions[:-1],  # the last frame's action has no successor to verify against
            instruction=task,
            fps=args.fps,
            repo_name=args.repo_name,
            episode=args.episode,
        )
        print(f"\nwrote {args.export} for replay_actions.py")

    # --- check 2: render ----------------------------------------------------
    base = to_hwc_uint8(frames[0]["image"])
    h, w = base.shape[:2]
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w * 2, h))
    for f in frames:
        pair = np.hstack([to_hwc_uint8(f["image"]), to_hwc_uint8(f["wrist_image"])])
        writer.write(cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"\nwrote {args.out} ({w * 2}x{h}, {len(frames)} frames)")
    print("Check: is the black padding top/bottom only, and does the wrist view move with the arm?")


if __name__ == "__main__":
    main(tyro.cli(Args))
