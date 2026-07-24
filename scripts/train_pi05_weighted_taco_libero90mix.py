r"""Importance-weighted ("weighted") TACO finetune of pi0.5 on the LIBERO-90-mix curriculum.

Combines two sibling scripts (each stays the single source of truth for its half):

  * WEIGHTED-TACO machinery — imported from train_pi05_weighted_taco_ar.py: instead of
    anchoring the consensus penalty to a FROZEN z = θ_pre, z is a per-parameter
    diagonal-Fisher weighted convex blend of θ_pre and the LIVE finetuning weights θ_ft:

        z_j = (Ω_old,j · θ_pre,j + (β · Ω_new,j + eps) · θ_ft,j) / (Ω_old,j + β · Ω_new,j + eps)
        Ω_j = E[(∂L_BC/∂θ_j)²]        (diagonal Fisher; BC-loss grad², averaged)

    Penalty = TACO ADMM: u·(θ−z) + (ρ/2)‖θ−z‖²; dual u ← u + ρ(θ−z) every dual_period;
    z recomputed from live θ_ft each dual_period (and on every Ω_new refresh).

  * DATA curriculum — imported from train_pi05_taco_libero90mix.py:
      - pretrain mixture = LIBERO-{goal,object,spatial} minus 1 held-out task per suite
        (27 tasks of physical-intelligence/libero) + ALL of jesbu1/libero_90_lerobot
        (own lerobot root, natural-proportion ConcatDataset).
      - finetune = 3 new LIBERO-10 tasks of physical-intelligence/libero, selected by
        task STRING (--finetune-tasks; default the pot-on-stove / mugs-on-plates /
        items-into-basket triple).

Fisher data sources in weighted_taco mode:
  * Ω_old: computed ONCE at θ_pre over the PRETRAIN MIXTURE (LIBERO-27 + LIBERO-90,
    natural proportions — i.e. mostly LIBERO-90 frames), held fixed for the run.
  * Ω_new: computed on the LIVE model over the finetune tasks, refreshed every
    --wtaco.fisher-refresh steps (0 = once at start).

Modes: pretrain / bc_finetune (both penalty-inert, provided for parity) / weighted_taco.
Norm stats are SHARED with train_pi05_taco_libero90mix.py (asset_id "libero90mix" of the
pi05_libero90mix_taco config) — compute them with that script's --mode norm_stats first.

Usage:
    # Weighted-TACO finetune on one new task, from the mixture-pretrained checkpoint
    uv run scripts/train_pi05_weighted_taco_libero90mix.py --mode weighted_taco \
        --exp-name pi05_l90mix_wtaco_pot-on-stove \
        --pretrained-path /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_pretrain_bs64_lr2.5e-5_10k/9999/params \
        --finetune-tasks "turn on the stove and put the moka pot on it" \
        --num-train-steps 500 --batch-size 64 \
        --checkpoint-base-dir /data/aayushi/checkpoints \
        --wtaco.rho 0.02 --wtaco.beta 1.0 --wtaco.fisher-batches 50
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import pathlib
import platform
import sys
from typing import Any, Literal

import etils.epath as epath
import jax
import jax.numpy as jnp
import numpy as np
import tqdm_loggable.auto as tqdm
import tyro
import wandb

import openpi.training.admm as _admm
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders

sys.path.insert(0, str(pathlib.Path(__file__).parent))
# Weighted-TACO machinery (Fisher, weighted z, ADMM train/dual steps) — unchanged.
from train_pi05_weighted_taco_ar import (  # noqa: E402
    WTacoArgs,
    _group_filter,
    compute_fisher,
    dual_step,
    init_logging,
    init_train_state,
    make_fisher_step,
    make_qkv_reference,
    train_step,
    weighted_z,
)

# Partial-finetuning freeze filter (same helper the libero90mix BC/TACO script uses).
from train_pi05_taco import _group_freeze_filter  # noqa: E402

# LIBERO-90-mix data curriculum — unchanged.
from train_pi05_taco_libero90mix import (  # noqa: E402
    DEFAULT_FINETUNE_TASKS,
    PRETRAIN_HOLDOUT_TASKS,
    create_mixed_data_loader,
)


@dataclasses.dataclass(frozen=True)
class CliArgs:
    """Top-level CLI: picks the base TrainConfig, overrides a few key fields, and adds
    the mode + dataset roots + weighted-TACO hyperparameters."""

    exp_name: str
    mode: Literal["pretrain", "bc_finetune", "weighted_taco"]

    config_name: str = "pi05_libero90mix_taco"

    # Checkpoint to initialize the finetune phases from (the pretrain output's
    # `params` dir). Required for bc_finetune / weighted_taco.
    pretrained_path: str | None = None

    # LIBERO-90 dataset location: a SEPARATE lerobot root (never the LIBERO-40 cache).
    libero90_repo_id: str = "jesbu1/libero_90_lerobot"
    libero90_root: str = "/data/aayushi/libero90/lerobot"

    # Finetune task strings (must match meta/tasks.jsonl of the LIBERO-40 dataset).
    finetune_tasks: tuple[str, ...] = DEFAULT_FINETUNE_TASKS

    # Tasks held out from the pretrain mixture (1 per goal/object/spatial suite → 27).
    pretrain_holdout_tasks: tuple[str, ...] = PRETRAIN_HOLDOUT_TASKS

    # Common TrainConfig overrides (None → keep the config default).
    num_train_steps: int | None = None
    batch_size: int | None = None
    # Peak (and floor) learning rate override, same semantics as the sibling scripts.
    lr: float | None = None
    seed: int | None = None
    num_workers: int | None = None
    fsdp_devices: int | None = None
    save_interval: int | None = None
    # Retain every checkpoint with step % keep_period == 0 (orbax keeps only the
    # newest otherwise). Set alongside --save-interval, e.g. 500/500.
    keep_period: int | None = None
    log_interval: int | None = None
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = False
    checkpoint_base_dir: str | None = None

    # Partial finetuning: train ONLY this parameter group (freeze the rest).
    trainable_group: str | None = None

    # Defaults for THIS script: penalty/Fisher over ALL params (not just QKV), dual
    # update every step. Override per-run via --wtaco.subset / --wtaco.dual-period.
    wtaco: WTacoArgs = dataclasses.field(default_factory=lambda: WTacoArgs(dual_period=1, subset="all"))



# === config assembly ========================================================

def build_config(args: CliArgs) -> _config.TrainConfig:
    """Clone the base config; record the finetune task subset in the data config (for
    hparams/checkpoint self-documentation — the loader is built by this script), point
    the finetune phases' weight_loader at the pretrain checkpoint, apply overrides."""
    base = _config.get_config(args.config_name)

    updates: dict[str, Any] = {
        "exp_name": args.exp_name,
        "overwrite": args.overwrite,
        "resume": args.resume,
        "wandb_enabled": args.wandb_enabled,
    }
    if args.mode in ("bc_finetune", "weighted_taco"):
        if not args.pretrained_path:
            raise SystemExit(f"--pretrained-path is required in {args.mode} mode")
        updates["weight_loader"] = _weight_loaders.CheckpointWeightLoader(args.pretrained_path)
        updates["data"] = dataclasses.replace(base.data, task_names_keep=tuple(args.finetune_tasks))
    if args.lr is not None:
        updates["lr_schedule"] = dataclasses.replace(base.lr_schedule, peak_lr=args.lr, decay_lr=args.lr)
    if args.trainable_group:
        updates["freeze_filter"] = _group_freeze_filter(args.trainable_group)
    for field_name in ("num_train_steps", "batch_size", "seed", "num_workers", "fsdp_devices",
                       "save_interval", "keep_period", "log_interval", "checkpoint_base_dir"):
        v = getattr(args, field_name)
        if v is not None:
            updates[field_name] = v
    return dataclasses.replace(base, **updates)


def _write_hparams(args: CliArgs, config: _config.TrainConfig) -> None:
    """Dump the full hyperparameter set to <checkpoint_dir>/hparams.json."""
    import time
    sched = config.lr_schedule
    hp = {
        "exp_name": config.exp_name,
        "mode": args.mode,
        "script": pathlib.Path(__file__).name,
        "cli_args": dataclasses.asdict(args),
        "resolved": {
            "config_name": args.config_name,
            "num_train_steps": config.num_train_steps,
            "batch_size": config.batch_size,
            "lr_peak": getattr(sched, "peak_lr", None),
            "lr_decay": getattr(sched, "decay_lr", None),
            "lr_warmup_steps": getattr(sched, "warmup_steps", None),
            "lr_decay_steps": getattr(sched, "decay_steps", None),
            "fsdp_devices": config.fsdp_devices,
            "seed": config.seed,
            "ema_decay": config.ema_decay,
            "weight_loader": type(config.weight_loader).__name__,
            "checkpoint_dir": str(config.checkpoint_dir),
            "libero90_repo_id": args.libero90_repo_id,
            "libero90_root": args.libero90_root,
            "finetune_tasks": list(args.finetune_tasks),
            "wtaco": dataclasses.asdict(args.wtaco),
        },
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    p = pathlib.Path(config.checkpoint_dir) / "hparams.json"
    p.write_text(json.dumps(hp, indent=2, default=str))
    logging.info(f"Wrote hyperparameters -> {p}")


# === main ===================================================================

def main(args: CliArgs):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"Mode: {args.mode} | WTaco args: {args.wtaco}")

    config = build_config(args)
    is_w = args.mode == "weighted_taco"

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update(
        "jax_compilation_cache_dir",
        str(epath.Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", "~/.cache/jax")).expanduser()),
    )

    rng = jax.random.key(config.seed)
    train_rng, init_rng, fisher_rng = jax.random.split(rng, 3)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    mngr, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    _write_hparams(args, config)

    if config.wandb_enabled:
        wandb.init(
            name=config.exp_name,
            config={**dataclasses.asdict(config), "mode": args.mode, "wtaco": dataclasses.asdict(args.wtaco),
                    "finetune_tasks": list(args.finetune_tasks)},
            project=config.project_name,
        )
    else:
        wandb.init(mode="disabled")

    # Mode-aware loader: pretrain → LIBERO-27 + LIBERO-90 mixture; finetune modes → the
    # --finetune-tasks subset of LIBERO-40 (same construction as the sibling script).
    data_loader = create_mixed_data_loader(args, config, data_sharding)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)
    state, state_sharding = init_train_state(config, init_rng, mesh, tx)
    jax.block_until_ready(state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(state.params)}")
    if resuming:
        state = _checkpoints.restore_state(mngr, state, data_loader)

    # Penalty/Fisher subset. None is a sentinel meaning "qkv_subset's built-in QKV
    # filter" (NOT all params); any other group — including "all" — needs the explicit
    # _group_filter ("all" → nnx.Param, i.e. every trainable param).
    subset_filter = None if args.wtaco.subset == "qkv" else _group_filter(args.wtaco.subset)

    # ---- weighted-TACO setup: θ_pre, Fisher Ω_old/Ω_new, initial z, dual u ----
    # FSDP-shard θ_pre/z/u (and Ω via sharded grads) the same way as the params subset —
    # with subset=all, replicating five full-size trees per GPU OOMs. fsdp_sharding is a
    # deterministic function of leaf shape, so θ, z, u and Ω stay co-sharded.
    theta_pre_raw = make_qkv_reference(state, args.wtaco, subset_filter)
    consensus_sharding = sharding.fsdp_sharding(theta_pre_raw, mesh, log=False)
    theta_pre = jax.device_put(theta_pre_raw, consensus_sharding)

    step_fn = jax.jit(
        functools.partial(train_step, config, args.wtaco, subset_filter, state_sharding.params),
        in_shardings=(replicated_sharding, state_sharding, data_sharding,
                      consensus_sharding, consensus_sharding, replicated_sharding),
        out_shardings=(state_sharding, replicated_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    omega_old = omega_new = None
    fisher_step = make_fisher_step(config, args.wtaco, subset_filter, out_shardings=consensus_sharding) if is_w else None
    new_loader_iter = None
    if not is_w:
        # Inert defaults for non-weighted modes (see the sibling script for the sharded-alloc
        # rationale: plain copies can materialize full leaves on one device with subset=all).
        _init_zu = jax.jit(
            lambda t: (jax.tree.map(jnp.copy, t), jax.tree.map(jnp.zeros_like, t)),
            out_shardings=(consensus_sharding, consensus_sharding),
        )
        z, u = _init_zu(theta_pre)
    else:
        # Ω_old at θ_pre over the PRETRAIN MIXTURE (natural proportions ⇒ mostly LIBERO-90).
        logging.info(f"[wtaco] estimating Ω_old at θ_pre over the LIBERO-27 + LIBERO-90 mixture "
                     f"({args.wtaco.fisher_batches} batches)...")
        old_iter = iter(create_mixed_data_loader(dataclasses.replace(args, mode="pretrain"), config, data_sharding))
        omega_old = compute_fisher(fisher_step, fisher_rng, state, old_iter, args.wtaco.fisher_batches, mesh)
        del old_iter  # release the mixture loader's workers; Ω_old is fixed for the run
        logging.info("[wtaco] estimating initial Ω_new over the finetune tasks...")
        new_loader_iter = iter(create_mixed_data_loader(args, config, data_sharding))
        omega_new = compute_fisher(fisher_step, fisher_rng, state, new_loader_iter, args.wtaco.fisher_batches, mesh)
        # JIT the z recompute and dual update (eager tree_maps materialize full-size
        # replicated intermediates; under jit they fuse into one sharded output alloc).
        weighted_z_fn = jax.jit(
            functools.partial(weighted_z, beta=args.wtaco.beta, eps=args.wtaco.eps),
            in_shardings=(consensus_sharding,) * 4,
            out_shardings=consensus_sharding)
        dual_step_fn = jax.jit(
            functools.partial(dual_step, args.wtaco),
            in_shardings=(consensus_sharding,) * 3,
            out_shardings=(consensus_sharding, replicated_sharding, replicated_sharding))
        theta_ft = _admm.qkv_subset(state.params, args.wtaco.qk_only, full_qkv=True, subset_filter=subset_filter)
        z = weighted_z_fn(theta_pre, theta_ft, omega_old, omega_new)
        u = jax.jit(lambda t: jax.tree.map(jnp.zeros_like, t), out_shardings=consensus_sharding)(z)
        n_qkv = sum(int(np.prod(jnp.asarray(v).shape)) for v in jax.tree.leaves(z)) / 1e6
        logging.info(f"[wtaco] penalizing {n_qkv:.1f}M params (subset={args.wtaco.subset}); ρ={args.wtaco.rho}, "
                     f"β={args.wtaco.beta}, dual_period={args.wtaco.dual_period}, "
                     f"fisher_refresh={args.wtaco.fisher_refresh}")

    start_step = int(state.step)
    pbar = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step,
                     total=config.num_train_steps, dynamic_ncols=True)
    metrics_path = pathlib.Path(config.checkpoint_dir) / "train_metrics.jsonl"
    metrics_file = open(metrics_path, "a")  # append mode to resume from checkpoint
    logging.info(f"Logging training metrics to: {metrics_path}")

    infos: list[dict[str, Any]] = []
    drift = dual_norm = 0.0
    for step in pbar:
        with sharding.set_mesh(mesh):
            rho_scale = jnp.float32(1.0 if (is_w and step >= args.wtaco.warmup_steps) else 0.0)
            rng_step = jax.random.fold_in(train_rng, state.step)
            state, task_loss, total_loss, gnorm = step_fn(rng_step, state, batch, u, z, rho_scale)

        if is_w:
            # refresh Ω_new on the live model every fisher_refresh steps
            if args.wtaco.fisher_refresh > 0 and (step + 1) % args.wtaco.fisher_refresh == 0:
                # Free the stale Ω_new (and z, iff the dual block below rebuilds it this same
                # step) BEFORE the Fisher backward passes — see the sibling script's OOM note.
                omega_new = None
                if (step + 1) % args.wtaco.dual_period == 0:
                    z = None
                omega_new = compute_fisher(fisher_step, jax.random.fold_in(fisher_rng, step + 1),
                                           state, new_loader_iter, args.wtaco.fisher_batches, mesh)
            # recompute the weighted consensus z from live θ_ft, then dual update u
            if (step + 1) % args.wtaco.dual_period == 0:
                with sharding.set_mesh(mesh):
                    theta_ft = _admm.qkv_subset(state.params, args.wtaco.qk_only, full_qkv=True, subset_filter=subset_filter)
                    z = weighted_z_fn(theta_pre, theta_ft, omega_old, omega_new)
                    u, drift, dual_norm = dual_step_fn(theta_ft, u, z)

        info = jax.device_get({"task_loss": task_loss, "total_loss": total_loss, "grad_norm": gnorm,
                               "rho_scale": rho_scale, "drift": drift, "dual_norm": dual_norm})
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = {k: float(np.mean([d[k] for d in infos])) for k in infos[0]}
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            metrics_file.write(json.dumps({"step": int(step), **reduced}) + "\n"); metrics_file.flush()
            wandb.log(reduced, step=step)
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(mngr, state, data_loader, step)

    metrics_file.close()
    logging.info("Waiting for checkpoint manager to finish")
    mngr.wait_until_finished()


if __name__ == "__main__":
    main(tyro.cli(CliArgs))
