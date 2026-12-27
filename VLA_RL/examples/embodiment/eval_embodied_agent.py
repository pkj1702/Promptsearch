# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluation-only entry point (no actor / optimizer): rollout + env workers, one evaluate() pass.

Loads the policy that rollout.model.model_path points to (a converted openpi checkpoint or an
RLinf run checkpoint directory `.../global_step_N`, see rlinf/models/embodiment/openpi/__init__.py),
runs algorithm.eval_rollout_epoch x env.eval.total_num_envs episodes over the ordered eval init
states and writes the aggregated metrics to <log_path>/eval_result.json.
Requires runner.only_eval: True in the config.
"""

import json
import os

import hydra
import numpy as np
import torch
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

mp.set_start_method("spawn", force=True)


def _to_python(value):
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.item() if value.size == 1 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@hydra.main(config_path="config", config_name="maniskill_ppo_openvlaoft")
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    assert cfg.runner.get("only_eval", False), "eval_embodied_agent.py requires runner.only_eval=True"
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(
        cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path
    )
    component_placement = HybridComponentPlacement(cfg, cluster)

    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=component_placement.get_strategy("rollout"),
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=component_placement.get_strategy("env"),
    )

    runner = EmbodiedRunner(cfg=cfg, actor=None, rollout=rollout_group, env=env_group)
    rollout_handle = rollout_group.init_worker()
    env_handle = env_group.init_worker()
    rollout_handle.wait()
    env_handle.wait()

    eval_metrics = runner.evaluate()
    if cfg.env.eval.video_cfg.get("save_video", False):
        # RecordVideo writes MP4s on a background thread; wait before the driver exits (else truncated files).
        n_videos = sum(int(x or 0) for x in env_group.wait_eval_videos().wait())
        print(f"EVAL_VIDEOS_WRITTEN {n_videos}", flush=True)
    eval_metrics = {k: _to_python(v) for k, v in eval_metrics.items()}
    print("EVAL_METRICS " + json.dumps(eval_metrics), flush=True)  # printed first so a later failure cannot lose them
    # openpi keeps prompt_override / cpg_enable under actor.model.openpi; gr00t keeps them at actor.model top level.
    model_cfg = cfg.actor.model
    sub_cfg = model_cfg.get("openpi", None) or {}
    result = {
        "experiment_name": cfg.runner.logger.experiment_name,
        "model_path": cfg.rollout.model.model_path,
        "task_suite_name": cfg.env.eval.task_suite_name,
        "model_type": model_cfg.get("model_type", None),
        "prompt_override": sub_cfg.get("prompt_override", None) or model_cfg.get("prompt_override", None),
        "cpg_enable": bool(sub_cfg.get("cpg_enable", False) or model_cfg.get("cpg_enable", False)),
        "num_envs": cfg.env.eval.total_num_envs,
        "eval_rollout_epoch": cfg.algorithm.eval_rollout_epoch,
        "metrics": eval_metrics,
    }
    out_path = os.path.join(cfg.runner.logger.log_path, "eval_result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    runner.metric_logger.log(
        data={f"eval/{k}": v for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        step=0,
    )
    runner.stop_logging = True
    print("EVAL_RESULT " + json.dumps(result))
    print(f"EVAL_RESULT_PATH {out_path}")


if __name__ == "__main__":
    main()
