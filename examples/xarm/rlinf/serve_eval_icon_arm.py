"""Long-lived variant of eval_embodied_agent.py for the real arm: load the policy once, then run one episode per request.

Started by examples/xarm/prompt_search_xarm.py through a search_icon_arm_*.sh launcher
(EVAL_ENTRY=serve_eval_icon_arm.py), so checkpoint, CPG and robot settings are those of a manual eval. Only the positive
prompt changes between episodes: the env re-reads it at every reset (env.eval.prompt_file).

Files in $EVAL_SERVE_DIR:
  request.json    written by the client: {"id": int, "prompt": str, "iteration": int, "rollout": "2/5"} or
                  {"id": int, "stop": true}; ids increase
  episodes.jsonl  one line per finished episode: {"id", "prompt", "success", "fault", "episode_len", "time"}
  ready           created once the policy is loaded and the robot server is connected
Exits on a stop request or when the client process ($EVAL_SERVE_CLIENT_PID) is gone.
"""

import json
import os
import pathlib
import time

import hydra
import torch.multiprocessing as mp

from rlinf.config import validate_cfg
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

mp.set_start_method("spawn", force=True)


def client_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def next_request(path: pathlib.Path, last_id: int, client_pid: int) -> dict | None:
    """Wait for a request newer than last_id; None = stop."""
    while client_alive(client_pid):
        if path.exists():
            req = json.loads(path.read_text())  # the client replaces the file atomically
            if req["id"] > last_id:
                return None if req.get("stop") else req
        time.sleep(0.1)
    print("SERVE client is gone, exiting", flush=True)
    return None


@hydra.main(config_path="config", config_name="icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5")
def main(cfg) -> None:
    serve_dir = pathlib.Path(os.environ["EVAL_SERVE_DIR"])
    client_pid = int(os.environ["EVAL_SERVE_CLIENT_PID"])
    cfg = validate_cfg(cfg)
    assert cfg.runner.get("only_eval", False), "requires runner.only_eval=True"
    assert int(cfg.algorithm.eval_rollout_epoch) == 1, "one request = one episode"
    assert cfg.env.eval.prompt_file == str(serve_dir / "request.json"), cfg.env.eval.prompt_file

    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout")
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env")
    )
    runner = EmbodiedRunner(cfg=cfg, actor=None, rollout=rollout_group, env=env_group)
    handles = [rollout_group.init_worker(), env_group.init_worker()]
    for h in handles:
        h.wait()
    (serve_dir / "ready").touch()
    print("SERVE ready", flush=True)

    last_id = 0
    while (req := next_request(serve_dir / "request.json", last_id, client_pid)) is not None:
        last_id = req["id"]
        metrics = runner.evaluate()
        assert int(metrics["num_trajectories"]) == 1, metrics
        rec = {
            "id": req["id"],
            "prompt": req["prompt"],
            "success": float(metrics["success_once"]) > 0.5,
            "fault": float(metrics["fault_once"]) > 0.5,
            "episode_len": int(float(metrics["episode_len"])),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(serve_dir / "episodes.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    runner.stop_logging = True
    print("SERVE stopped", flush=True)


if __name__ == "__main__":
    main()
