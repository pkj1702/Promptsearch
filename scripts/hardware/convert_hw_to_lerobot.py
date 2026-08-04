"""Convert raw xArm rollouts into a LeRobot dataset for pi0.5 training.

Runs on the GPU box, in openpi's venv. Reads the ``rollout_*/rollout.npz`` tree
written by ``record_node_openpi.py`` and writes a single LeRobot dataset holding
*both* splits. Splits are separated at train time via ``task_names_keep``
(see ``tasks.instructions_for_split``) rather than by building two datasets,
so that pretrain and finetune share one set of normalization statistics --
a TACO drift penalty comparing two policies is only meaningful if both operate
in the same normalized action space.

Representation choices, all applied here rather than at record time:

  state   (7,)  [x, y, z (mm), rotvec (rad), gripper (raw xarm units)]
  actions (7,)  [dx, dy, dz (mm), d-rotvec (rad), gripper at t+1 (absolute)]

  * Units stay arm-native. pi0.5 normalizes per dimension with quantiles
    ((x - q01) / (q99 - q01) * 2 - 1), which absorbs any uniform scale, so
    converting mm to m would change nothing downstream.
  * Rotations are stored as rotvec, not roll/pitch/yaw, and rotation deltas are
    composed as ``R[t+1] @ R[t].T`` -- subtracting Euler angles would inject a
    ~2*pi discontinuity at the wrap, and quantile norm handles that badly (a few
    outliers widen q01/q99 and squash every real action toward zero).
  * The rotation delta is in the WORLD frame: apply it as ``R_cmd = dR @ R_cur``.
    The executor must match this or rotations will be mirrored.
  * Images go through openpi's own ``resize_with_pad``, so 640x480 becomes
    224x168 centered in a 224x224 frame with black bars. Pre-resizing here makes
    the ``ResizeImages`` model transform a no-op, so training and inference
    cannot drift apart.

Usage:

    uv run scripts/hardware/convert_hw_to_lerobot.py --raw-root /data/aayushi/hardware/raw
"""

import dataclasses
import json
import pathlib
import shutil
import sys

import jax.numpy as jnp
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from scipy.spatial.transform import Rotation
import tyro

from openpi.shared import image_tools

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import tasks as task_registry

# Wrist home orientation for the relative-orientation state encoding (see tasks.py).
_R_HOME = Rotation.from_rotvec(task_registry.R_HOME_ROTVEC)

# Raw camera name -> LeRobot feature name. The feature names are what
# IconArmInputs maps onto base_0_rgb / left_wrist_0_rgb.
CAMERA_TO_FEATURE = {
    "camera_top": "image",
    "camera_wrist": "wrist_image",
}
STATE_DIM = 7
ACTION_DIM = 7
# Chunk size for the resize. Fixed so the jitted resize compiles once instead of
# once per distinct episode length.
RESIZE_CHUNK = 32


@dataclasses.dataclass
class Args:
    raw_root: pathlib.Path
    """Root of the recorder output: <raw_root>/<split>/<task>/rollout_*/rollout.npz"""
    repo_name: str = "aayushis196/icon_arm"
    """Output LeRobot dataset id, written under $HF_LEROBOT_HOME."""
    target_fps: int = 10
    """Dataset rate. 10 Hz with action_horizon=10 gives a 1.0 s action chunk,
    matching pi0.5 pretraining. Raw data is 20 Hz, so this subsamples by 2."""
    image_size: int = 224
    min_frames: int = 20
    """Skip episodes with fewer frames than this after subsampling."""
    robot_type: str = "xarm7"
    overwrite: bool = False
    """Delete an existing dataset at the output path and rebuild it. Off by default."""
    append: bool = False
    """Append to an existing dataset instead of rebuilding it: convert only tasks
    whose instruction is NOT already in the dataset, and add their episodes. Tasks
    already present (matched by instruction string) are skipped untouched -- so
    re-running after collecting new tasks does not re-convert the old ones, and
    cannot disturb their episodes. Mutually exclusive with --overwrite.

    Rotation zeroing is per-task via Task.zero_rotation in tasks.py (a dataset can
    mix fixed-wrist tasks, which are zeroed, and rotating tasks, which are not)."""
    push_to_hub: bool = False


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    """Batch ``resize_with_pad`` at a fixed batch shape to avoid recompilation."""
    out = np.empty((len(frames), size, size, 3), dtype=np.uint8)
    for i in range(0, len(frames), RESIZE_CHUNK):
        batch = frames[i : i + RESIZE_CHUNK]
        n = len(batch)
        if n < RESIZE_CHUNK:  # pad the tail so the shape stays static
            batch = np.concatenate([batch, np.repeat(batch[-1:], RESIZE_CHUNK - n, axis=0)])
        resized = np.asarray(image_tools.resize_with_pad(jnp.asarray(batch), size, size))
        out[i : i + n] = resized[:n]
    return out


def build_state_actions(raw_state: np.ndarray, *, zero_rotation: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Raw (T, 7) [xyz mm, rpy rad, gripper] -> state (T-1, 7) and actions (T-1, 7).

    The final frame is dropped: it has no successor, so no action is defined for it.
    The state rotvec is always zeroed (see below). ``zero_rotation`` additionally zeros
    the rotation-delta ACTION dims -- set it per-task (Task.zero_rotation) for fixed-wrist
    tasks whose rotation delta is jitter; leave it off for tasks that truly rotate.
    """
    xyz = raw_state[:, 0:3]
    rot = Rotation.from_euler("xyz", raw_state[:, 3:6])  # lowercase = extrinsic RPY
    gripper = raw_state[:, 6]

    # State orientation is the REAL wrist orientation as an axis-angle (rotvec), like
    # LIBERO -- but expressed RELATIVE to home (rotvec of R_home^-1 @ R_current), not
    # absolutely. This arm parks the wrist at angle ~pi, where absolute axis-angle flips
    # sign; referencing to home keeps it near 0 (max 2.09 rad here), off the flip. See
    # tasks.R_HOME_ROTVEC.
    rotvec = (_R_HOME.inv() * rot).as_rotvec()

    # Action rotation delta (world frame). Real by default so the policy learns per-task
    # whether to rotate; zero_rotation forces it to zero for a fixed-wrist task.
    d_rot = (rot[1:] * rot[:-1].inv()).as_rotvec()
    if zero_rotation:
        d_rot = np.zeros_like(d_rot)

    state = np.concatenate([xyz, rotvec, gripper[:, None]], axis=1)
    actions = np.concatenate([xyz[1:] - xyz[:-1], d_rot, gripper[1:, None]], axis=1)

    return state[:-1].astype(np.float32), actions.astype(np.float32)


def load_rollout(rollout_dir: pathlib.Path, target_fps: int, *, zero_rotation: bool = False) -> dict | None:
    """Load one rollout, subsample to ``target_fps``, and derive state/actions."""
    npz_path = rollout_dir / "rollout.npz"
    meta_path = rollout_dir / "meta.json"
    if not npz_path.is_file():
        return None

    z = np.load(npz_path)
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        instruction, record_hz = meta["instruction"], float(meta["record_hz"])
    else:  # fall back on the copies embedded in the npz
        instruction, record_hz = str(z["instruction"]), float(z["record_hz"])

    stride = record_hz / target_fps
    if abs(stride - round(stride)) > 1e-6:
        raise ValueError(f"{rollout_dir}: record_hz {record_hz} is not an integer multiple of target_fps {target_fps}")
    stride = round(stride)

    raw_state = np.asarray(z["state"], dtype=np.float64)[::stride]
    if raw_state.shape[1] != STATE_DIM:
        raise ValueError(f"{rollout_dir}: expected state (T, {STATE_DIM}), got {raw_state.shape}")

    missing = [c for c in CAMERA_TO_FEATURE if c not in z]
    if missing:
        raise ValueError(f"{rollout_dir}: missing camera arrays {missing}; found {list(z)}")

    state, actions = build_state_actions(raw_state, zero_rotation=zero_rotation)
    n = len(state)
    images = {feat: np.asarray(z[cam])[::stride][:n] for cam, feat in CAMERA_TO_FEATURE.items()}
    return {"instruction": instruction, "state": state, "actions": actions, "images": images}


def find_rollouts(raw_root: pathlib.Path) -> list[tuple[task_registry.Task, pathlib.Path]]:
    found = []
    for task in task_registry.TASKS:
        task_dir = raw_root / task.split / task.name
        if not task_dir.is_dir():
            continue
        found.extend((task, d) for d in sorted(task_dir.glob("rollout_*")) if d.is_dir())
    return found


def main(args: Args) -> None:
    if args.append and args.overwrite:
        raise SystemExit("--append and --overwrite are mutually exclusive")

    output_path = HF_LEROBOT_HOME / args.repo_name
    rollouts = find_rollouts(args.raw_root)
    if not rollouts:
        raise SystemExit(f"no rollouts found under {args.raw_root}")

    img_shape = (args.image_size, args.image_size, 3)
    features = {
        "image": {"dtype": "image", "shape": img_shape, "names": ["height", "width", "channel"]},
        "wrist_image": {"dtype": "image", "shape": img_shape, "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (STATE_DIM,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (ACTION_DIM,), "names": ["actions"]},
    }

    if args.append:
        if not output_path.exists():
            raise SystemExit(f"{output_path} does not exist -- run without --append to create it first.")
        dataset = LeRobotDataset(args.repo_name)
        present = set(dataset.meta.tasks.values())
        kept = [(t, d) for t, d in rollouts if t.instruction not in present]
        skipped_tasks = sorted({t.name for t, _ in rollouts} - {t.name for t, _ in kept})
        print(f"appending to {output_path} ({dataset.num_episodes} episodes already present)")
        if skipped_tasks:
            print(f"skipping tasks already in dataset: {skipped_tasks}")
        if not kept:
            print("every task in the raw root is already in the dataset -- nothing to append.")
            return
        rollouts = kept
    else:
        if output_path.exists():
            if not args.overwrite:
                raise SystemExit(
                    f"{output_path} already exists. Pass --overwrite to replace it, or --append to add tasks."
                )
            print(f"removing existing dataset at {output_path}")
            shutil.rmtree(output_path)
        dataset = LeRobotDataset.create(
            repo_id=args.repo_name,
            robot_type=args.robot_type,
            fps=args.target_fps,
            features=features,
            image_writer_threads=10,
            image_writer_processes=5,
        )

    print(f"converting {len(rollouts)} rollout(s) across {len({t.name for t, _ in rollouts})} task(s)")

    per_task_counts: dict[str, int] = {}
    all_actions: list[np.ndarray] = []
    skipped: list[str] = []

    for task, rollout_dir in rollouts:
        episode = load_rollout(rollout_dir, args.target_fps, zero_rotation=task.zero_rotation)
        if episode is None:
            skipped.append(f"{rollout_dir}: no rollout.npz")
            continue
        n = len(episode["state"])
        if n < args.min_frames:
            skipped.append(f"{rollout_dir}: {n} frames < min_frames {args.min_frames}")
            continue
        if episode["instruction"] != task.instruction:
            # The instruction is the split key; a mismatch means the rollout was
            # recorded before the registry was edited and would land in the wrong split.
            skipped.append(f"{rollout_dir}: instruction {episode['instruction']!r} != registry {task.instruction!r}")
            continue

        resized = {feat: resize_frames(frames, args.image_size) for feat, frames in episode["images"].items()}
        for t in range(n):
            dataset.add_frame(
                {
                    "image": resized["image"][t],
                    "wrist_image": resized["wrist_image"][t],
                    "state": episode["state"][t],
                    "actions": episode["actions"][t],
                    "task": task.instruction,
                }
            )
        dataset.save_episode()

        per_task_counts[task.name] = per_task_counts.get(task.name, 0) + 1
        all_actions.append(episode["actions"])
        print(f"  {rollout_dir.parent.name}/{rollout_dir.name}: {n} frames")

    if not all_actions:
        raise SystemExit("every rollout was skipped; nothing written")

    # Record the conventions next to the data so the serving node can assert on
    # them instead of assuming. zero_rotation is per-task now, so record the map.
    # Rewrite it each run (append included) so it reflects the full registry.
    (output_path / "icon_arm_meta.json").write_text(
        json.dumps(
            {
                "state_layout": ["x_mm", "y_mm", "z_mm", "rotvec_x", "rotvec_y", "rotvec_z", "gripper_raw"],
                "state_rotvec_frame": "relative to home (rotvec of R_home^-1 @ R_current)",
                "home_rotvec": list(task_registry.R_HOME_ROTVEC),
                "action_layout": ["dx_mm", "dy_mm", "dz_mm", "d_rotvec_x", "d_rotvec_y", "d_rotvec_z", "gripper_raw"],
                "action_is_delta": [True] * 6 + [False],
                "rotation_delta_frame": "world (R_cmd = dR @ R_cur)",
                "zero_rotation_by_task": {t.name: t.zero_rotation for t in task_registry.TASKS},
                "fps": args.target_fps,
                "image_resize": f"resize_with_pad to {args.image_size}x{args.image_size}",
                "cameras": CAMERA_TO_FEATURE,
                "pretrain_instructions": list(task_registry.instructions_for_split(task_registry.PRETRAIN)),
                "finetune_instructions": list(task_registry.instructions_for_split(task_registry.FINETUNE)),
            },
            indent=2,
        )
    )

    actions = np.concatenate(all_actions)
    verb = "appended to" if args.append else "wrote"
    print(f"\n{verb} {output_path}  (dataset now {dataset.num_episodes} episodes)")
    print(f"this run: episodes {sum(per_task_counts.values())}, frames {len(actions)}")
    for name, count in sorted(per_task_counts.items()):
        print(f"  {name:<28} {count}")
    if skipped:
        print(f"\nskipped {len(skipped)}:")
        for s in skipped:
            print(f"  {s}")

    print("\naction stats (q01 / q50 / q99), the ranges quantile norm will map to [-1, 1]:")
    labels = ["dx_mm", "dy_mm", "dz_mm", "drot_x", "drot_y", "drot_z", "gripper"]
    q01, q50, q99 = np.percentile(actions, [1, 50, 99], axis=0)
    for i, label in enumerate(labels):
        print(f"  {label:<8} {q01[i]:10.3f} {q50[i]:10.3f} {q99[i]:10.3f}")

    # A large rotation delta at 10 Hz means a wrap or a tracking glitch, not real
    # motion. Worth catching before it drags the quantiles outward.
    n_big = int((np.linalg.norm(actions[:, 3:6], axis=1) > 1.0).sum())
    if n_big:
        print(f"\nWARNING: {n_big}/{len(actions)} frames have |d-rotvec| > 1.0 rad -- inspect before training")

    if args.append:
        print(
            "\nNOTE: norm stats are now stale -- they must be recomputed over the FULL dataset "
            "(all tasks share one norm-stat space), e.g. `compute_norm_stats.py --config-name pi05_icon_arm_pretrain`."
        )

    if args.push_to_hub:
        dataset.push_to_hub(tags=["icon_arm", "xarm7"], private=True, push_videos=True, license="apache-2.0")


if __name__ == "__main__":
    main(tyro.cli(Args))
