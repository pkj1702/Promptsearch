r"""Single-task smoke test for the ICON xArm pi0.5 pipeline.

A thin standalone driver -- it does NOT edit any source openpi file. It takes the
committed ``pi05_icon_arm_pretrain`` config and overrides two things in-script:

  * ``task_names_keep`` -> a single task, so you can validate the whole train loop
    on the first task collected without waiting for the full pretrain set, and
  * ``asset_id`` -> its own norm-stats slot, so single-task stats do not collide
    with the full-set ones.

The instruction is read from ``tasks.py`` (same directory) at run time, so there
is no second copy of the string to drift out of sync -- the stale copy in
config.py's ICON_ARM_PRETRAIN_INSTRUCTIONS is exactly what made
``task_names_keep`` match 0 episodes.

Note on the asset_id override: openpi *loads* norm stats from
``assets_dirs / asset_id`` but ``scripts/compute_norm_stats.py`` *writes* to
``assets_dirs / repo_id``. This script's ``norm_stats`` mode writes to the
asset_id path directly, so write and read agree.

Usage (from the repo root, so ``uv run`` picks up the project venv):

    # 1. norm stats for the single task (writes to assets/<asset-id>)
    uv run scripts/hardware/train_hardware_single.py --mode norm_stats --task pick_bird_into_bin

    # 2. train on just that task
    uv run scripts/hardware/train_hardware_single.py --mode train --task pick_bird_into_bin \
        --exp-name icon_single_bird --num-train-steps 5000

``--task`` takes a task name from tasks.py; default is the first pretrain task.
List them with:  python scripts/hardware/tasks.py --split pretrain
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys
import time

# The converted dataset lives under this HF_LEROBOT_HOME (see the README and
# convert_hw_to_lerobot.py). If it is unset, LeRobot falls back to
# ~/.cache/huggingface/lerobot, finds nothing, and then 404s trying the Hub.
# Default it here (respecting an explicit override) so the driver just works.
os.environ.setdefault("HF_LEROBOT_HOME", "/data/aayushi/hardware/lerobot")
# The dataset is local-only; never reach for the Hub to resolve its version.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import tqdm

_HERE = pathlib.Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent
sys.path.insert(0, str(_HERE))  # tasks.py
sys.path.insert(0, str(_SCRIPTS))  # compute_norm_stats.py, train.py
import compute_norm_stats as _cns  # noqa: E402
import tasks as task_registry  # noqa: E402

import openpi.shared.normalize as _normalize  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import openpi.training.weight_loaders as weight_loaders  # noqa: E402

BASE_CONFIG = "pi05_icon_arm_pretrain"


def resolve_tasks(args: argparse.Namespace) -> list[task_registry.Task]:
    """Select tasks from --split (all of a split), --tasks (comma list), or --task.

    The dataset's own filter keeps only episodes actually present, so listing a task
    that has not been collected yet is harmless -- it just matches nothing.
    """
    if args.split:
        return list(task_registry.by_split(args.split))
    if args.tasks:
        return [task_registry.get(n.strip()) for n in args.tasks.split(",") if n.strip()]
    return [task_registry.get(args.task)]


def build_config(args: argparse.Namespace) -> tuple[_config.TrainConfig, list[task_registry.Task]]:
    tasks = resolve_tasks(args)
    base = _config.get_config(BASE_CONFIG)
    keep = tuple(t.instruction for t in tasks)

    # asset_id: single task isolates its norm stats under "icon_arm_single"; multi-task
    # leaves it defaulting to the repo_id, so the stats live at the SAME path the full
    # pi05_icon_arm_pretrain config reads from and the two share one norm-stat space.
    if args.asset_id != "auto":
        assets = _config.AssetsConfig(asset_id=args.asset_id)
    elif len(tasks) == 1:
        assets = _config.AssetsConfig(asset_id="icon_arm_single")
    else:
        assets = base.data.assets  # asset_id defaults to repo_id
    data = dataclasses.replace(base.data, assets=assets, task_names_keep=keep)

    # Single flat LR, matching scripts/train_pi05_weighted_taco_ar.py: keep the
    # base cosine schedule but set both ends equal so it is constant after warmup.
    lr_schedule = dataclasses.replace(base.lr_schedule, peak_lr=args.lr, decay_lr=args.lr)

    # Pretrained weights. Default is whatever the base config uses (pi0.5 base);
    # --pretrained-path swaps in another checkpoint, e.g. the full pretrain run's
    # params, to finetune from instead of from base.
    weight_loader = base.weight_loader
    if args.pretrained_path is not None:
        weight_loader = weight_loaders.CheckpointWeightLoader(args.pretrained_path)

    # EMA smooths finetunes on small data; --ema-decay <= 0 disables it.
    ema_decay = args.ema_decay if args.ema_decay > 0 else None

    # keep_period protects checkpoints at its multiples from pruning; <= 0 falls back
    # to the base config's default. Set it to save_interval to retain every checkpoint.
    keep_period = args.keep_period if args.keep_period > 0 else base.keep_period

    config = dataclasses.replace(
        base,
        name="pi05_icon_arm_single" if len(tasks) == 1 else "pi05_icon_arm_multi",
        data=data,
        exp_name=args.exp_name,
        num_train_steps=args.num_train_steps,
        batch_size=args.batch_size,
        lr_schedule=lr_schedule,
        weight_loader=weight_loader,
        fsdp_devices=args.fsdp_devices,
        ema_decay=ema_decay,
        save_interval=args.save_interval,
        keep_period=keep_period,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=args.wandb,
    )
    return config, tasks


def run_norm_stats(config: _config.TrainConfig, max_frames: int | None) -> None:
    data_config = config.data.create(config.assets_dirs, config.model)
    data_loader, num_batches = _cns.create_torch_dataloader(
        data_config,
        config.model.action_horizon,
        config.batch_size,
        config.model,
        config.num_workers,
        max_frames,
    )

    stats = {key: _normalize.RunningStats() for key in ("state", "actions")}
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key, running in stats.items():
            running.update(np.asarray(batch[key]))
    norm_stats = {key: s.get_statistics() for key, s in stats.items()}

    # Write to the asset_id path -- the same path create_base_config loads from.
    output_path = config.assets_dirs / data_config.asset_id
    print(f"writing norm stats to: {output_path}")
    _normalize.save(output_path, norm_stats)


def _write_hparams(args: argparse.Namespace, config: _config.TrainConfig, tasks: list[task_registry.Task]) -> None:
    """Dump the full hyperparameter set to <checkpoint_dir>/hparams.json, mirroring
    scripts/train_pi05_taco.py so the checkpoint is self-documenting."""
    sched = config.lr_schedule
    hp = {
        "exp_name": config.exp_name,
        "script": pathlib.Path(__file__).name,
        "cli_args": vars(args),
        "resolved": {
            "base_config": BASE_CONFIG,
            "tasks": [t.name for t in tasks],
            "instructions": list(config.data.task_names_keep),
            "num_train_steps": config.num_train_steps,
            "batch_size": config.batch_size,
            "lr_peak": getattr(sched, "peak_lr", None),
            "lr_decay": getattr(sched, "decay_lr", None),
            "lr_warmup_steps": getattr(sched, "warmup_steps", None),
            "lr_decay_steps": getattr(sched, "decay_steps", None),
            "fsdp_devices": config.fsdp_devices,
            "seed": config.seed,
            "ema_decay": config.ema_decay,
            "repo_id": config.data.repo_id,
            # config.data is the factory; the resolved asset_id defaults to repo_id.
            "asset_id": config.data.assets.asset_id or config.data.repo_id,
            "weight_loader": type(config.weight_loader).__name__,
            "pretrained_checkpoint": getattr(config.weight_loader, "params_path", None),
            "checkpoint_dir": str(config.checkpoint_dir),
        },
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    p = pathlib.Path(config.checkpoint_dir) / "hparams.json"
    p.write_text(json.dumps(hp, indent=2, default=str))
    print(f"wrote hyperparameters -> {p}")


def run_train(args: argparse.Namespace, config: _config.TrainConfig, tasks: list[task_registry.Task]) -> None:
    """A self-contained copy of scripts/train.py's loop, reusing its jitted helpers,
    plus hparams.json and train_metrics.jsonl outputs like the taco drivers."""
    import functools

    import flax.nnx as nnx  # noqa: F401  (kept in case helpers expect it initialised)
    from flax.training import common_utils
    import jax
    import jax.numpy as jnp
    import tqdm as _tqdm
    import train as _train  # scripts/train.py -- reuse init_train_state / train_step

    import openpi.training.checkpoints as _checkpoints
    import openpi.training.data_loader as _data_loader
    import openpi.training.sharding as sharding
    import openpi.training.utils as training_utils

    _train.init_logging()

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"batch_size {config.batch_size} must be divisible by device count {jax.device_count()}")

    jax.config.update("jax_compilation_cache_dir", str(pathlib.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    # checkpoint_dir now exists -> safe to write hparams.
    _write_hparams(args, config, tasks)
    _train.init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    print(f"data loader ready:\n{training_utils.array_tree_to_info(batch)}")

    train_state, train_state_sharding = _train.init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(_train.train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    metrics_path = pathlib.Path(config.checkpoint_dir) / "train_metrics.jsonl"
    metrics_file = open(metrics_path, "a")  # noqa: SIM115 -- long-lived across the loop, closed below
    print(f"logging metrics -> {metrics_path}")

    start_step = int(train_state.step)
    pbar = _tqdm.tqdm(
        range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps, dynamic_ncols=True
    )
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked = common_utils.stack_forest(infos)
            reduced = jax.device_get(jax.tree.map(jnp.mean, stacked))
            reduced = {k: float(v) for k, v in reduced.items()}
            pbar.write(f"step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            metrics_file.write(json.dumps({"step": int(step), **reduced}) + "\n")
            metrics_file.flush()
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    metrics_file.close()
    print("waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


def parse_args() -> argparse.Namespace:
    default_task = task_registry.by_split(task_registry.PRETRAIN)[0].name
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["norm_stats", "train"], required=True)
    # Task selection: one of --task (single), --tasks (comma list), or --split (all of
    # a split). Precedence in resolve_tasks: --split > --tasks > --task.
    p.add_argument("--task", default=default_task, help=f"single task name from tasks.py (default: {default_task})")
    p.add_argument("--tasks", default=None, help="comma-separated task names to train together")
    p.add_argument("--split", choices=[task_registry.PRETRAIN, task_registry.FINETUNE], help="use all tasks of a split")
    p.add_argument(
        "--asset-id",
        default="auto",
        help="norm-stats slot under assets_dirs. 'auto' (default): 'icon_arm_single' for one task, "
        "else the repo_id so multi-task shares stats with pi05_icon_arm_pretrain.",
    )
    p.add_argument("--exp-name", default="icon_single")
    p.add_argument("--num-train-steps", type=int, default=5_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--save-interval", type=int, default=1_000, help="save a checkpoint every N steps")
    p.add_argument(
        "--keep-period",
        type=int,
        default=1_000,
        help="protect checkpoints at multiples of this from pruning (<= 0 keeps the base default of 5000); "
        "set equal to --save-interval to retain every checkpoint for eval",
    )
    p.add_argument(
        "--fsdp-devices",
        type=int,
        default=1,
        help="shard params/optimizer across this many GPUs (1 = pure data-parallel, no sharding). "
        "jax.device_count() must be divisible by it.",
    )
    p.add_argument("--lr", type=float, default=1e-5, help="flat learning rate (peak == decay)")
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.999,
        help="EMA decay for weight averaging; <= 0 disables it (base config default is off)",
    )
    p.add_argument(
        "--pretrained-path",
        default=None,
        help="checkpoint to finetune from (params dir or gs:// path); default: pi0.5 base from the config",
    )
    p.add_argument("--wandb", action="store_true", help="enable wandb logging (off by default)")
    p.add_argument("--max-frames", type=int, default=None, help="norm_stats: cap frames for a quick pass")
    # A run either starts fresh (optionally clobbering an existing dir) or resumes;
    # the two are mutually exclusive, which TrainConfig also enforces.
    ckpt = p.add_mutually_exclusive_group()
    ckpt.add_argument("--overwrite", action="store_true", help="delete and restart an existing checkpoint dir")
    ckpt.add_argument("--resume", action="store_true", help="resume training from the existing checkpoint dir")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config, tasks = build_config(args)
    data_config = config.data.create(config.assets_dirs, config.model)
    print(f"mode      : {args.mode}")
    print(f"tasks     : {[t.name for t in tasks]}")
    print(f"filter    : task_names_keep = {config.data.task_names_keep}")
    print(f"asset_id  : {data_config.asset_id}")
    print(f"repo_id   : {config.data.repo_id}\n")

    if args.mode == "norm_stats":
        run_norm_stats(config, args.max_frames)
    else:
        print(f"pretrained: {config.weight_loader.params_path}\n")
        run_train(args, config, tasks)


if __name__ == "__main__":
    main()
