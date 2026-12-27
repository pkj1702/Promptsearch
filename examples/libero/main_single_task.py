"""Evaluate a policy server on a single LIBERO task, with optional DeLock CPG control.

Unlike main.py (which sweeps a whole task suite), this script runs one named task and lets you
override the prompt sent to the policy (the CPG positive prompt) and pass a CPG negative prompt /
guidance scale per request. This is the eval loop for the DeLock white-mug lock-in experiment:

    # in-distribution (trained prompt, no CPG)
    python examples/libero/main_single_task.py --args.prompt "put the white mug on the plate"

    # novel prompt with CPG
    python examples/libero/main_single_task.py \
        --args.prompt "put the red mug on the plate" \
        --args.cpg-negative-prompt "put the white mug on the plate" \
        --args.cpg-guidance-scale 3.0

Run under examples/libero/.venv (see examples/libero/README.md), with a policy server started via
scripts/serve_policy.py in the main openpi venv.
"""

import collections
import dataclasses
import importlib.util
import logging
import math
import os
import pathlib
from typing import Optional, Tuple

import egl_device

egl_device.sync_egl_device_with_cuda()  # must run before libero/robosuite import mujoco

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    # Task suite and task name (the bddl file name without extension).
    task_suite_name: str = "libero_90"
    task_name: str = "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate"

    # Custom (non-benchmark) task: path to a BDDL file; overrides task_suite_name/task_name.
    # Requires custom_init_states (a .npy of sim states, e.g. from t2_mug/generate_init_states.py).
    custom_bddl: Optional[str] = None
    custom_init_states: Optional[str] = None
    # Optional path to a .py file that registers custom objects on import (e.g.
    # examples/libero/t2_mug/t2_objects.py); executed before env creation.
    custom_objects: Optional[str] = None
    max_steps: int = 400
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize in sim
    num_trials: int = 20
    # If set, repeat this one saved initial state for every trial. If None, preserve the default
    # behavior of walking through the saved states in episode order.
    init_state_index: Optional[int] = None
    # If set, run this many consecutive trials per saved initial state, covering every state in
    # order (state 0 x N, state 1 x N, ...). Overrides num_trials/init_state_index.
    trials_per_init_state: Optional[int] = None
    # Init state indices to skip entirely (not evaluated and excluded from the summary), e.g.
    # states already measured as easy in a previous run. Only used with trials_per_init_state.
    skip_init_states: Tuple[int, ...] = ()
    # If the first N episodes all fail, stop early and report the run as 0% instead of finishing
    # num_trials. With trials_per_init_state set, this applies per init state instead: a state's
    # first N rollouts decide whether to record that state early and skip its remaining rollouts,
    # while the run always continues to the next state. Set to None to always run every trial.
    early_stop_after: Optional[int] = 10
    # If, after early_stop_after episodes, the success rate is at or above this threshold, the
    # config (or, with trials_per_init_state, the current init state) is good enough: stop early
    # and record the rate as the threshold instead of running the remaining trials. Only used
    # when early_stop_after is set; None disables it.
    early_stop_success_rate: Optional[float] = 0.4

    # Prompt sent to the policy. With CPG this is the positive (novel) prompt tau+. If None, the
    # task's own language instruction is used.
    prompt: Optional[str] = None
    # If set, sent along with every request as the CPG negative (trained) prompt tau-. Requires a
    # policy server running with the CPG-enabled openpi code.
    cpg_negative_prompt: Optional[str] = None
    # CPG guidance scale w (only used when cpg_negative_prompt is set).
    cpg_guidance_scale: float = 3.0
    # If set, use this (lower) guidance scale while the gripper is commanded closed, i.e. after the
    # object has been grasped. Reverts to cpg_guidance_scale if the gripper reopens, so a failed
    # grasp goes back to full guidance. Only used when cpg_negative_prompt is set.
    cpg_guidance_scale_post_grasp: Optional[float] = None
    # If set, caps the norm of the CPG extrapolation term (w - 1) * (v_pos - v_neg) at this
    # multiple of ||v_pos|| on the server, so guidance can steer but never dominate the positive
    # prediction. Requires a policy server running the clip-enabled openpi code. Only used when
    # cpg_negative_prompt is set.
    cpg_guidance_clip: Optional[float] = None

    # State convention of the DeLock authors' demo datasets (T5): 7 joint qpos + 1 gripper finger qpos
    # instead of EEF pose + 2 gripper qpos. Images are unaffected (the author datasets
    # use the same 180-degree rotation as the openpi LIBERO convention). Set this when
    # evaluating checkpoints trained on those datasets.
    author_obs: bool = False

    video_out_path: str = "data/libero/videos_single_task"
    # If False, skip recording/writing rollout videos (video_out_path is ignored).
    save_videos: bool = True
    seed: int = 7


def eval_single_task(args: Args) -> None:
    np.random.seed(args.seed)

    if args.custom_bddl is not None:
        if args.custom_init_states is None:
            raise ValueError("--custom-init-states is required with --custom-bddl")
        if args.custom_objects is not None:
            spec = importlib.util.spec_from_file_location("custom_objects", args.custom_objects)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        task_name = pathlib.Path(args.custom_bddl).stem
        initial_states = np.load(args.custom_init_states)
        env = OffScreenRenderEnv(
            bddl_file_name=args.custom_bddl,
            camera_heights=LIBERO_ENV_RESOLUTION,
            camera_widths=LIBERO_ENV_RESOLUTION,
        )
        env.seed(args.seed)
        task_description = str(env.language_instruction)
    else:
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[args.task_suite_name]()

        task_id = None
        for i in range(task_suite.n_tasks):
            task = task_suite.get_task(i)
            if task.name == args.task_name:
                task_id = i
                break
        if task_id is None:
            raise ValueError(f"Task {args.task_name!r} not found in suite {args.task_suite_name!r}")

        task = task_suite.get_task(task_id)
        task_name = task.name
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
    prompt = args.prompt if args.prompt is not None else str(task_description)

    active_states = list(range(len(initial_states)))
    if args.trials_per_init_state is not None:
        args.init_state_index = None
        if args.skip_init_states:
            skip = set(args.skip_init_states)
            active_states = [i for i in active_states if i not in skip]
            logging.info(f"Skipping {len(skip)} init states: {sorted(skip)}")
        args.num_trials = len(active_states) * args.trials_per_init_state
        logging.info(
            f"Running {args.trials_per_init_state} consecutive trials for each of "
            f"{len(active_states)} initial states ({args.num_trials} total)"
        )
    elif args.init_state_index is not None:
        if not 0 <= args.init_state_index < len(initial_states):
            raise ValueError(
                f"--init-state-index must be in [0, {len(initial_states) - 1}], "
                f"got {args.init_state_index}"
            )
        logging.info(
            f"Repeating initial state {args.init_state_index} for all {args.num_trials} trials"
        )

    logging.info(f"Task: {task_name}")
    logging.info(f"Trained task description: {task_description}")
    logging.info(f"Prompt (tau+): {prompt!r}")
    if args.cpg_negative_prompt:
        logging.info(f"CPG negative prompt (tau-): {args.cpg_negative_prompt!r}, w={args.cpg_guidance_scale}")
        if args.cpg_guidance_scale_post_grasp is not None:
            logging.info(f"CPG post-grasp guidance scale: w={args.cpg_guidance_scale_post_grasp}")
        if args.cpg_guidance_clip is not None:
            logging.info(f"CPG guidance clip: c={args.cpg_guidance_clip}")

    if args.save_videos:
        pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    total_episodes, total_successes = 0, 0
    per_state_counts = collections.defaultdict(lambda: [0, 0])  # init_state_index -> [successes, episodes]
    # init_state_index -> rate recorded when that state was early-stopped (0.0 or the threshold).
    state_early_rate: dict = {}
    for episode_idx in tqdm.tqdm(range(args.num_trials)):
        if args.trials_per_init_state is not None:
            init_state_index = active_states[episode_idx // args.trials_per_init_state]
        elif args.init_state_index is not None:
            init_state_index = args.init_state_index
        else:
            init_state_index = episode_idx % len(initial_states)
        if init_state_index in state_early_rate:
            continue
        env.reset()
        action_plan = collections.deque()
        obs = env.set_init_state(initial_states[init_state_index])
        gripper_closed = False  # True while the last executed action commanded the gripper closed

        t = 0
        replay_images = []
        done = False
        while t < args.max_steps + args.num_steps_wait:
            try:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                # IMPORTANT: rotate 180 degrees to match train preprocessing
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                )
                if args.save_videos:
                    replay_images.append(img)

                if not action_plan:
                    if args.author_obs:
                        # Author state convention: 7 joint qpos + first gripper finger qpos.
                        state = np.concatenate(
                            (obs["robot0_joint_pos"], obs["robot0_gripper_qpos"][:1])
                        )
                    else:
                        state = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        )
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": state,
                        "prompt": prompt,
                    }
                    if args.cpg_negative_prompt:
                        guidance_scale = args.cpg_guidance_scale
                        if args.cpg_guidance_scale_post_grasp is not None and gripper_closed:
                            guidance_scale = args.cpg_guidance_scale_post_grasp
                        element["cpg_negative_prompt"] = args.cpg_negative_prompt
                        element["cpg_guidance_scale"] = guidance_scale
                        if args.cpg_guidance_clip is not None:
                            element["cpg_guidance_clip"] = args.cpg_guidance_clip

                    action_chunk = client.infer(element)["actions"]
                    assert len(action_chunk) >= args.replan_steps
                    action_plan.extend(action_chunk[: args.replan_steps])

                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())
                now_closed = float(action[-1]) > 0
                if now_closed != gripper_closed and args.cpg_guidance_scale_post_grasp is not None:
                    logging.info(f"t={t}: gripper {'closed' if now_closed else 'opened'}")
                gripper_closed = now_closed
                if done:
                    total_successes += 1
                    break
                t += 1
            except Exception as e:
                logging.error(f"Caught exception: {e}")
                break

        total_episodes += 1
        per_state_counts[init_state_index][0] += int(done)
        per_state_counts[init_state_index][1] += 1

        if args.save_videos:
            suffix = "success" if done else "failure"
            tag = prompt.replace(" ", "_")
            if args.cpg_negative_prompt:
                tag += f"_cpg_w{args.cpg_guidance_scale}"
                if args.cpg_guidance_scale_post_grasp is not None:
                    tag += f"_post{args.cpg_guidance_scale_post_grasp}"
                if args.cpg_guidance_clip is not None:
                    tag += f"_clip{args.cpg_guidance_clip}"
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / f"rollout_{tag}_ep{episode_idx}_{suffix}.mp4",
                [np.asarray(x) for x in replay_images],
                fps=10,
            )
        logging.info(
            f"Episode {episode_idx} (init state {init_state_index}): {'success' if done else 'failure'} "
            f"({total_successes}/{total_episodes} so far)"
        )
        if args.trials_per_init_state is not None:
            state_successes, state_episodes = per_state_counts[init_state_index]
            remaining = args.trials_per_init_state - state_episodes
            # Once enough successes have accumulated that the state's final rate is guaranteed to
            # reach the threshold (it gets capped there anyway), stop the state immediately.
            if args.early_stop_success_rate is not None and state_successes >= math.ceil(
                args.early_stop_success_rate * args.trials_per_init_state
            ):
                state_early_rate[init_state_index] = args.early_stop_success_rate
                logging.info(
                    f"Init state {init_state_index}: {state_successes}/{state_episodes} successes "
                    f"guarantee >= {args.early_stop_success_rate:.0%}, recording "
                    f"{args.early_stop_success_rate:.0%} and skipping its remaining "
                    f"{remaining} rollouts"
                )
            elif (
                args.early_stop_after is not None
                and state_episodes == args.early_stop_after
                and state_successes == 0
            ):
                state_early_rate[init_state_index] = 0.0
                logging.info(
                    f"Init state {init_state_index}: first {state_episodes} rollouts all "
                    f"failed, recording 0% and skipping its remaining {remaining} rollouts"
                )
        elif args.early_stop_after is not None and total_episodes == args.early_stop_after:
            if total_successes == 0:
                logging.info(
                    f"Early stop: first {args.early_stop_after} episodes all failed, recording 0% "
                    f"without running the remaining {args.num_trials - total_episodes} trials"
                )
                break
            if (
                args.early_stop_success_rate is not None
                and total_successes / total_episodes >= args.early_stop_success_rate
            ):
                logging.info(
                    f"Early stop: success rate {total_successes}/{total_episodes} >= "
                    f"{args.early_stop_success_rate:.0%} after {args.early_stop_after} episodes, "
                    f"recording {args.early_stop_success_rate:.0%} without running the remaining "
                    f"{args.num_trials - total_episodes} trials"
                )
                break

    if len(per_state_counts) > 1:
        logging.info("Per-init-state success rates:")
        for state_idx in sorted(per_state_counts):
            s, n = per_state_counts[state_idx]
            if state_idx in state_early_rate:
                logging.info(
                    f"  init state {state_idx:2d}: {s}/{n}, early stop, "
                    f"recorded {state_early_rate[state_idx] * 100:.0f}%"
                )
            else:
                logging.info(f"  init state {state_idx:2d}: {s}/{n} ({s / n * 100:.1f}%)")
    logging.info(f"Success rate: {total_successes}/{total_episodes} ({total_successes / total_episodes * 100:.1f}%)")
    if args.trials_per_init_state is not None:
        recorded_rates = [
            state_early_rate.get(i, per_state_counts[i][0] / per_state_counts[i][1])
            for i in sorted(per_state_counts)
        ]
        logging.info(
            f"Recorded success rate (mean over {len(recorded_rates)} init states, early-stopped "
            f"states capped): {sum(recorded_rates) / len(recorded_rates) * 100:.1f}%"
        )


def _get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def _quat2axisangle(quat):
    """Copied from robosuite transform_utils."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    logging.info(f"MUJOCO_EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID')}")
    tyro.cli(eval_single_task)
