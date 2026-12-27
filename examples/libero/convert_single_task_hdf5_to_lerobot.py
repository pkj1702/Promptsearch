"""
Convert a single-task LIBERO robosuite HDF5 demo file into a LeRobot dataset for openpi finetuning.

This mirrors `convert_libero_data_to_lerobot.py` (which consumes the OpenVLA RLDS datasets), but reads
the raw LIBERO HDF5 demos directly. The conventions match the openpi LIBERO eval loop in
`examples/libero/main.py`:
  - images are rotated 180 degrees (raw HDF5 uses opengl convention, i.e. upside-down)
  - state(8) = [ee_pos(3), ee_ori(3, axis-angle), gripper_states(2)]
  - actions(7) are stored raw (delta pose + gripper in {-1, +1}), since the eval loop executes the
    policy output directly with env.step()
  - no-op transitions are filtered (like the OpenVLA `no_noops` datasets)

Usage:
uv run examples/libero/convert_single_task_hdf5_to_lerobot.py \
    --hdf5-path examples/libero/t3_bowl_stack/demos/<name>_demo.hdf5 \
    --repo-id <owner>/<dataset name>
"""

import json
import shutil

import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from openpi_client import image_tools
import tyro

IMAGE_SIZE = 256
NOOP_THRESHOLD = 1e-4


def _filter_noop_mask(actions: np.ndarray) -> np.ndarray:
    """True for frames to keep. A frame is a no-op if the delta-pose action is ~zero and the
    gripper action does not change relative to the previous frame."""
    keep = np.ones(len(actions), dtype=bool)
    prev_gripper = None
    for i, action in enumerate(actions):
        is_noop = np.max(np.abs(action[:6])) < NOOP_THRESHOLD and (
            prev_gripper is not None and action[6] == prev_gripper
        )
        keep[i] = not is_noop
        if not is_noop:
            prev_gripper = action[6]
    return keep


def _process_image(img: np.ndarray) -> np.ndarray:
    # Raw HDF5 images are stored upside-down (opengl convention) -> rotate 180 degrees.
    img = img[::-1, ::-1]
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, IMAGE_SIZE, IMAGE_SIZE))


def main(hdf5_path: str, repo_id: str, task_prompt: str | None = None, *, overwrite: bool = True):
    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"{output_path} already exists")
        shutil.rmtree(output_path)

    f = h5py.File(hdf5_path, "r")
    if task_prompt is None:
        problem_info = json.loads(f["data"].attrs["problem_info"])
        task_prompt = problem_info["language_instruction"]
    print(f"Task prompt: {task_prompt!r}")

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="panda",
        fps=10,
        features={
            "image": {
                "dtype": "image",
                "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
    total_frames = 0
    for demo_key in demo_keys:
        demo = f["data"][demo_key]
        actions = np.asarray(demo["actions"], dtype=np.float32)
        keep = _filter_noop_mask(actions)
        obs = demo["obs"]
        state = np.concatenate(
            [np.asarray(obs["ee_pos"]), np.asarray(obs["ee_ori"]), np.asarray(obs["gripper_states"])],
            axis=-1,
        ).astype(np.float32)
        agentview = np.asarray(obs["agentview_rgb"])
        wrist = np.asarray(obs["eye_in_hand_rgb"])

        num_kept = 0
        for i in np.flatnonzero(keep):
            dataset.add_frame(
                {
                    "image": _process_image(agentview[i]),
                    "wrist_image": _process_image(wrist[i]),
                    "state": state[i],
                    "actions": actions[i],
                    "task": task_prompt,
                }
            )
            num_kept += 1
        dataset.save_episode()
        total_frames += num_kept
        print(f"{demo_key}: kept {num_kept}/{len(actions)} frames")

    print(f"Done: {len(demo_keys)} episodes, {total_frames} frames -> {output_path}")


if __name__ == "__main__":
    tyro.cli(main)
