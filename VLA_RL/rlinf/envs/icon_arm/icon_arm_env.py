# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ICON xArm real-robot env for on-robot PPO.

One real arm, one env. The arm, its cameras and every safety limit live in a server on
the robot PC (``scripts/hardware/rl_env_server.py`` in the pi05_taco repo); this class is
the trainer-side half and only speaks its reset / step / end_episode protocol. Nothing
here needs ROS, so the whole RLinf cluster can stay on the GPU server.

Observation (same contract as the deploy node the checkpoint was served with):
    main_images   camera_top   224x224x3 uint8 (resize_with_pad from 640x480)
    wrist_images  camera_wrist 224x224x3 uint8
    states        [x, y, z (mm), rotvec relative to home (rad), gripper (raw xarm units)]
Action: 7-D [dx, dy, dz (mm), world-frame rotvec delta, absolute gripper], one chunk of
``num_action_chunks`` steps per call, executed stop-and-go at 10 Hz.

Reward is the operator at the robot: 's' ends the episode with reward ``reward_coef``,
'f' ends it with 0; at the time limit the server asks for the verdict.

Episodes and rollout epochs. With ``auto_reset: False`` (the intended mode) one rollout
epoch is exactly one episode: ``algorithm.rollout_epoch`` episodes per PPO iteration. An
episode that ends early leaves the rest of its epoch as padding -- the arm goes home at
once, the remaining chunk steps return the last observation with ``terminations=True``
and zero reward without touching the robot, and the actor masks them out of the loss
(``compute_loss_mask``). With ``auto_reset: True`` the next episode starts inside the same
epoch instead, as in the simulated envs.
"""

import copy
import time
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch

from rlinf.envs.icon_arm.client import RobotEnvClient, RobotServerError
from rlinf.envs.utils import to_tensor
from rlinf.utils.logging import get_logger

ACTION_DIM = 7


class IconArmEnv(gym.Env):
    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        assert num_envs == 1, (
            f"IconArmEnv drives one physical arm, but {num_envs=} envs were requested "
            "(set env.*.total_num_envs: 1 and rollout.pipeline_stage_num: 1)."
        )
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = cfg.seed + seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.group_size = cfg.group_size
        self.auto_reset = cfg.auto_reset
        self.ignore_terminations = cfg.ignore_terminations
        assert not self.ignore_terminations, (
            "ignore_terminations is not supported on the real arm: the operator's "
            "success / failure key ends the episode."
        )
        self.max_episode_steps = int(cfg.max_episode_steps)
        self.reward_coef = float(cfg.get("reward_coef", 1.0))
        self.task_descriptions = [str(cfg.task_description)]
        self.episodes_per_iteration = int(cfg.get("episodes_per_iteration", 0) or 0)
        self.pde = None  # EnvWorker._pde_finish_iteration looks for this attribute
        self._is_start = True
        self._logger = get_logger()

        server_cfg = cfg.server
        self.client = RobotEnvClient(
            host=str(server_cfg.host),
            port=int(server_cfg.port),
            connect_timeout_s=float(server_cfg.get("connect_timeout_s", 1800.0)),
        )
        self.meta = self.client.call("hello")["meta"]
        assert int(self.meta["action_dim"]) == ACTION_DIM, self.meta
        self._logger.info(f"[icon_arm] robot server: {self.meta}")

        self._episode_count = 0
        self._episode_over = True  # no episode yet; reset() starts one
        self._last_obs: Optional[dict[str, Any]] = None
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._init_metrics()

    # -- attributes the env worker expects ------------------------------------

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    def update_reset_state_ids(self):
        """No reset-state table on a real arm: the operator resets the scene."""

    # -- metrics --------------------------------------------------------------

    def _init_metrics(self):
        self.success_once = np.zeros(self.num_envs, dtype=bool)
        self.fail_once = np.zeros(self.num_envs, dtype=bool)
        self.fault_once = np.zeros(self.num_envs, dtype=bool)
        self.returns = np.zeros(self.num_envs, dtype=np.float32)

    def _reset_metrics(self):
        self.success_once[:] = False
        self.fail_once[:] = False
        self.fault_once[:] = False
        self.returns[:] = 0.0
        self._elapsed_steps[:] = 0

    def _episode_info(self) -> dict[str, torch.Tensor]:
        episode_len = self._elapsed_steps.copy()
        return to_tensor(
            {
                "success_once": self.success_once.copy(),
                "return": self.returns.copy(),
                "episode_len": episode_len,
                "reward": self.returns / np.maximum(episode_len, 1),
                # operator pressed 'f' / the episode was aborted by a robot fault
                "fail_once": self.fail_once.astype(np.float32),
                "fault_once": self.fault_once.astype(np.float32),
            }
        )

    # -- observations ---------------------------------------------------------

    def _wrap_obs(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "main_images": torch.from_numpy(
                np.array(raw["image"], dtype=np.uint8)[None]
            ),
            "wrist_images": torch.from_numpy(
                np.array(raw["wrist_image"], dtype=np.uint8)[None]
            ),
            "states": torch.from_numpy(np.array(raw["state"], dtype=np.float32)[None]),
            "task_descriptions": list(self.task_descriptions),
        }

    def _copy_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        return {
            k: (v.clone() if isinstance(v, torch.Tensor) else copy.copy(v))
            for k, v in obs.items()
        }

    # -- episode control ------------------------------------------------------

    def _episode_tag(self) -> dict[str, Any]:
        tag: dict[str, Any] = {"prompt": self.task_descriptions[0]}
        if self.episodes_per_iteration > 0:
            n = self._episode_count
            tag["iteration"] = n // self.episodes_per_iteration + 1
            tag["rollout"] = (
                f"{n % self.episodes_per_iteration + 1}/{self.episodes_per_iteration}"
            )
        return tag

    def reset(self, env_idx=None, reset_state_ids=None, seed=None, options=None):
        if not self._episode_over:
            # The previous episode was cut by the end of its rollout epoch without a
            # verdict (cannot happen when max_steps_per_rollout_epoch == max_episode_steps).
            self._end_episode("cut_by_rollout_epoch", success=False)
        # reset() blocks until the operator has reset the scene. A fault while homing is
        # reported and retried: the trainer should wait for the operator, not die.
        while True:
            try:
                response = self.client.call("reset", episode=self._episode_tag())
                break
            except RobotServerError as e:
                self._logger.warning(f"[icon_arm] reset failed ({e}); retrying in 5 s")
                time.sleep(5.0)
        self._episode_count += 1
        self._is_start = False
        self._episode_over = False
        self._reset_metrics()
        self._last_obs = self._wrap_obs(response["obs"])
        return self._copy_obs(self._last_obs), {}

    def _end_episode(self, reason: str, success: bool):
        self._episode_over = True
        try:
            self.client.call("end_episode", reason=reason, success=bool(success))
        except RobotServerError as e:
            self._logger.warning(f"[icon_arm] end_episode failed: {e}")

    def chunk_step(self, chunk_actions):
        """Execute one action chunk. ``chunk_actions``: [1, chunk, 7]."""
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.detach().cpu().numpy()
        chunk = np.asarray(chunk_actions, dtype=np.float32).reshape(
            self.num_envs, -1, ACTION_DIM
        )[0]
        chunk_size = chunk.shape[0]

        rewards = np.zeros((self.num_envs, chunk_size), dtype=np.float32)
        terminations = np.zeros((self.num_envs, chunk_size), dtype=bool)
        truncations = np.zeros((self.num_envs, chunk_size), dtype=bool)

        if self._episode_over:
            # Padding after the episode ended (auto_reset False): the arm is already home.
            assert self._last_obs is not None, "chunk_step() before the first reset()"
            terminations[:] = True
            obs = self._copy_obs(self._last_obs)
            infos = {"episode": self._episode_info()}
            return self._pack(obs, rewards, terminations, truncations, infos, chunk_size)

        steps_before = int(self._elapsed_steps[0])
        is_last = steps_before + chunk_size >= self.max_episode_steps
        try:
            response = self.client.call("step", actions=chunk, last=bool(is_last))
        except RobotServerError as e:
            # e.g. the robot server was restarted mid-episode: count it as an aborted episode.
            self._logger.warning(f"[icon_arm] step failed ({e}); episode aborted")
            response = {
                "obs": None,
                "n_executed": 0,
                "terminated": True,
                "success": False,
                "reason": "fault",
            }

        n_executed = int(np.clip(int(response.get("n_executed", chunk_size)), 0, chunk_size))
        self._elapsed_steps += n_executed
        if response.get("obs") is not None:
            self._last_obs = self._wrap_obs(response["obs"])
        obs = self._copy_obs(self._last_obs)

        terminated = bool(response.get("terminated", False))
        success = bool(response.get("success", False))
        reason = str(response.get("reason", ""))
        end_idx = min(max(n_executed - 1, 0), chunk_size - 1)
        if terminated and reason == "timeout":
            # Time limit with a failure verdict: a truncation, not a terminal state.
            truncations[0, -1] = True
        elif terminated:
            terminations[0, end_idx:] = True
            if success:
                rewards[0, end_idx] = self.reward_coef
                self.success_once[:] = True
            elif reason == "fault":
                self.fault_once[:] = True
            else:
                self.fail_once[:] = True
        elif is_last:
            truncations[0, -1] = True
        self.returns += rewards.sum(axis=1)

        infos = {"episode": self._episode_info()}
        done = bool(terminations.any() or truncations.any())
        if done:
            self._logger.info(
                f"[icon_arm] episode {self._episode_count} done: "
                f"{'SUCCESS' if success else (reason or 'timeout')} "
                f"after {int(self._elapsed_steps[0])} steps"
            )
            # Send the arm home right away so the operator can reset the scene while the
            # rest of the rollout epoch is padded out.
            self._end_episode(reason or "timeout", success)
            if self.auto_reset:
                dones = np.ones(self.num_envs, dtype=bool)
                final_obs = obs
                final_info = infos
                obs, infos = self.reset()
                infos["final_observation"] = final_obs
                infos["final_info"] = final_info
                infos["_final_info"] = dones
                infos["_final_observation"] = dones
                infos["_elapsed_steps"] = dones
                # as in the simulated envs: with auto reset the done flags sit on the last step
                past_term, past_trunc = terminations.any(axis=1), truncations.any(axis=1)
                terminations[:] = False
                truncations[:] = False
                terminations[:, -1] = past_term
                truncations[:, -1] = past_trunc

        return self._pack(obs, rewards, terminations, truncations, infos, chunk_size)

    @staticmethod
    def _pack(obs, rewards, terminations, truncations, infos, chunk_size):
        # The env worker only reads the last observation / info of a chunk.
        return (
            [obs] * chunk_size,
            torch.from_numpy(rewards),
            torch.from_numpy(terminations),
            torch.from_numpy(truncations),
            [infos] * chunk_size,
        )

    def step(self, actions=None, auto_reset=True):
        raise NotImplementedError(
            "IconArmEnv executes whole chunks on the robot; use chunk_step()."
        )

    def close(self):
        self.client.close()
