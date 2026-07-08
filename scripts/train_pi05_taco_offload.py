r"""Holdout pretrain → BC / TACO finetune of pi0.5 on the LIBERO 4-suite (40 tasks).

HOST-OFFLOAD VARIANT of train_pi05_taco.py for small-VRAM multi-GPU boxes (e.g. 2x
L40S 48GB). With --offload-consensus (default ON here) the consensus/penalty arrays
θ_pre, z and u are PINNED IN HOST RAM ("pinned_host" memory kind) and streamed over
PCIe into each jitted step right before use ("in-time loading"); updated u/z are
written straight back to host. Only the FSDP-sharded train state stays in VRAM, which
is what makes --taco.penalty-group all (θ_pre+z+u = 3 full-model fp32 copies ≈ 40GB)
runnable on 2x48GB cards. The training math is IDENTICAL to train_pi05_taco.py — any
--taco.consensus-period works — at the cost of PCIe streaming time per step. Needs
free host RAM ≥ the offloaded arrays (~40GB for penalty-group=all).
Typical 2x L40S invocation: XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 + --fsdp-devices 2
--batch-size 8. Dual-variable logging is also reworked to never flatten u into one
array (that would materialize a full model copy when the penalty covers all params).

The continual-learning analogue of scripts/train_smolvla_holdout_taco.py, but for
pi0.5 in openpi's JAX/nnx stack. TACO here is the *one-sided* version of the
two-bank consensus-ADMM in scripts/train_simultaneous_admm.py: a single model is
fine-tuned while a method-of-multipliers penalty pulls its QKV einsum kernels back
toward a FROZEN pretrained reference θ_pre (rather than a moving consensus z between
two banks). It reuses src/openpi/training/admm.py with `full_qkv=True`.

Three modes, selected via `--mode`:

  pretrain      – full-parameter finetune of pi0.5 base on 32-of-40 tasks (8 per
                  suite, sampled by `--split-seed`). The held-out complement is the
                  8 finetune tasks. Saves a checkpoint used to seed the finetune
                  phases (θ_pre).
  bc_finetune   – plain full finetune continued from `--pretrained-path` on the
                  holdout set (or `--finetune-task-ids` override). The clean
                  baseline TACO is measured against.
  taco_finetune – BC + one-sided consensus penalty toward θ_pre, from
                  `--pretrained-path`, on the same task set as bc_finetune.

LIBERO-40 suite ranges (task_index blocks of 10):
    long/10  = 0..9,  goal = 10..19,  object = 20..29,  spatial = 30..39
The split is deterministic given `--split-seed`; every mode re-derives the same
split, so passing the same seed keeps the phases in lockstep. Selection is done by
mapping sampled task indices → task strings and setting `data.task_names_keep`.

Usage:

    # Phase 1 — pretrain on 32-of-40 (8 per suite, seed 7)
    uv run scripts/train_pi05_taco.py --mode pretrain \
        --exp-name pi05_pretrain_32of40_seed7 \
        --split-seed 7 --num-train-steps 30000

    # Phase 2a — BC finetune on the held-out 8 (baseline)
    uv run scripts/train_pi05_taco.py --mode bc_finetune \
        --exp-name pi05_bc_holdout8_seed7 \
        --pretrained-path ./checkpoints/pi05_libero_taco/pi05_pretrain_32of40_seed7/29999/params \
        --split-seed 7 --num-train-steps 20000

    # Phase 2b — TACO finetune on the held-out 8 (anchor = θ_pre, the stage-1 ckpt)
    uv run scripts/train_pi05_taco.py --mode taco_finetune \
        --exp-name pi05_taco_holdout8_seed7 \
        --pretrained-path ./checkpoints/pi05_libero_taco/pi05_pretrain_32of40_seed7/29999/params \
        --split-seed 7 --num-train-steps 20000 \
        --taco.rho 0.02 --taco.dual-period 1

    # Phase 2c — TACO finetune anchored on pi0.5 base instead of the stage-1 ckpt
    uv run scripts/train_pi05_taco.py --mode taco_finetune \
        --exp-name pi05_taco_baseanchor_seed7 \
        --pretrained-path ./checkpoints/pi05_libero_taco/pi05_pretrain_32of40_seed7/29999/params \
        --taco.anchor-path gs://openpi-assets/checkpoints/pi05_base/params \
        --split-seed 7 --num-train-steps 20000

`bc_finetune` and `taco_finetune` differ only in `--mode` (and the optional
`--taco.*` flags), so the BC run is the clean baseline for measuring TACO's
marginal effect on forgetting vs. transfer.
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
import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import tyro
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.admm as _admm
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders

# Shared train/eval split logic (single source of truth — see module docstring).
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from libero_task_split import (  # noqa: E402
    describe_split,
    sample_pretrain_tasks,
    task_strings_for_ids,
)


@dataclasses.dataclass(frozen=True)
class TacoArgs:
    """One-sided consensus ("TACO") hyperparameters. Used only in taco_finetune mode."""

    rho: float = 0.02
    # qk_only drops the fused K+V projection, penalizing Q-family projections only.
    qk_only: bool = False
    # Parameter group the TACO penalty + consensus act on (INDEPENDENT of what is trained:
    # training is still full unless --trainable-group is also set). None = QKV (default).
    # Any group name from _group_filter, e.g. "vision", "language", "attn", "mlp", "all".
    penalty_group: str | None = None
    # Dual update u ← u + ρ(θ − z) is applied every `dual_period` steps.
    dual_period: int = 20
    # Consensus z-update cadence: z ← (QKV(θ_current) + θ_pre) / 2, a moving one-sided consensus
    # between the live params and the frozen θ_pre anchor. 0 = update EVERY step; N ≥ 1 = update
    # every N steps. The moving consensus is always active in taco mode (there is no frozen-z mode).
    consensus_period: int = 10
    # Adaptive ρ (Boyd residual balancing). 0 = off (fixed ρ). When > 0, this is the update
    # factor τ: every dual update, if ‖r‖ > μ‖s‖ → ρ←τ·ρ; if ‖s‖ > μ‖r‖ → ρ←ρ/τ, where
    # r=‖θ−z‖ (primal) and s=ρ·‖Δz‖ (dual). u is the unscaled multiplier, so it is NOT rescaled
    # when ρ changes.
    adaptive_rho: float = 0.0
    # Imbalance threshold μ for adaptive ρ (how far residuals may diverge before ρ adjusts).
    adaptive_mu: float = 10.0
    # Steps to keep the penalty inactive at the start (rho_scale=0) so the model can
    # first adapt to the new tasks before the drift penalty engages. 0 = active from step 0.
    warmup_steps: int = 0
    # Optional separate frozen reference for the penalty. If None, the reference is the
    # weights loaded at init (i.e. θ_pre = the --pretrained-path stage-1 checkpoint).
    # Set e.g. to "gs://openpi-assets/checkpoints/pi05_base/params" to anchor on the
    # original pi0.5 base instead of the stage-1 checkpoint.
    anchor_path: str | None = None


@dataclasses.dataclass(frozen=True)
class CliArgs:
    """Top-level CLI: picks a base TrainConfig, overrides a few key fields, and adds the
    mode + task-split + TACO hyperparameters."""

    exp_name: str
    mode: Literal["pretrain", "bc_finetune", "taco_finetune"]

    config_name: str = "pi05_libero_taco"

    # Checkpoint to initialize the finetune phases from (the stage-1 pretrain output's
    # `params` dir). Required for bc_finetune / taco_finetune.
    pretrained_path: str | None = None

    # Task split. The held-out finetune set is determined by --split-seed alone, so every
    # phase derives the same split from the same seed.
    tasks_per_suite: int = 8
    split_seed: int = 7
    # Override the seed-derived holdout with explicit task indices (0..39) for finetune modes.
    finetune_task_ids: tuple[int, ...] | None = None

    # Common TrainConfig overrides (None → keep the config default).
    num_train_steps: int | None = None
    batch_size: int | None = None
    # Peak (and floor) learning rate override. When set, replaces the config's
    # CosineDecaySchedule peak_lr and decay_lr with this value (warmup/decay_steps kept),
    # so the schedule warms up to `lr` then holds flat at `lr`. None → keep config default (5e-5).
    lr: float | None = None
    seed: int | None = None
    fsdp_devices: int | None = None
    save_interval: int | None = None
    log_interval: int | None = None
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = False
    checkpoint_base_dir: str | None = None

    # Partial finetuning: train ONLY this parameter group (freeze the rest). None = full
    # finetune. See _group_freeze_filter for the group -> path-filter table.
    trainable_group: str | None = None

    # Keep θ_pre/z/u pinned in host RAM and stream them into each step (in-time loading)
    # instead of keeping them resident in VRAM. This is the point of this script variant;
    # pass --no-offload-consensus to restore the original VRAM-resident behavior.
    offload_consensus: bool = True

    taco: TacoArgs = dataclasses.field(default_factory=TacoArgs)


def init_logging():
    """Match scripts/train.py logging format."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


# === task split =============================================================
# sample_pretrain_tasks / task_strings_for_ids / describe_split are imported from
# libero_task_split (the single source of truth shared with the eval driver).

def resolve_finetune_task_ids(args: CliArgs) -> list[int]:
    """Honor an explicit --finetune-task-ids list, else fall back to the seed-derived
    holdout (complement of the pretrain split). Shared by bc_finetune and taco_finetune
    so both train on the same task set for matching CLI args."""
    if args.finetune_task_ids:
        ft_ids = sorted({int(x) for x in args.finetune_task_ids})
        for t in ft_ids:
            if not (0 <= t < 40):
                raise ValueError(f"finetune_task_ids contains out-of-range task: {t}")
        logging.info(f"[{args.mode}] using user-specified finetune task_ids: {ft_ids}")
        return ft_ids
    _pretrain, ft_ids = sample_pretrain_tasks(args.tasks_per_suite, args.split_seed)
    logging.info(f"[{args.mode}] no --finetune-task-ids → using held-out "
                 f"{len(ft_ids)} tasks from split_seed={args.split_seed}")
    return ft_ids


# === train-state init (single model; mirrors scripts/train.py) ==============

def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, tx: optax.GradientTransformation
) -> tuple[training_utils.TrainState, Any]:
    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)
        params = nnx.state(model)
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=False)
    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    # Shard the loaded weights like the params inside the output state BEFORE the jitted
    # init. train_pi05_taco.py passes them replicated — a full fp32 copy per device
    # (~13.4GB), fine on 80GB A100s but a third of a 48GB card. fsdp_sharding is a
    # deterministic function of leaf shape, so these shardings match the state's param
    # shardings and the donated input buffers are reused for the output.
    params_sharding = sharding.fsdp_sharding(partial_params, mesh, log=False)
    partial_params = jax.device_put(partial_params, params_sharding)
    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=(replicated_sharding, params_sharding),
        out_shardings=state_sharding,
    )(init_rng, partial_params)
    return train_state, state_sharding


# === TACO reference (frozen θ_pre QKV subset) ===============================

def make_qkv_reference(state: training_utils.TrainState, taco_args: TacoArgs, subset_filter=None) -> Any:
    """Build the frozen reference z = subset(θ_pre) as a pure pytree of device arrays.

    Default subset = QKV einsum kernels; pass `subset_filter` to penalize a different group.
    Default: weights loaded at init (θ_pre = the stage-1 checkpoint). If `taco_args.anchor_path`
    is set, the leaves are taken from that checkpoint instead, matched by path.
    """
    z = _admm.qkv_subset(state.params, taco_args.qk_only, full_qkv=True, subset_filter=subset_filter)
    if taco_args.anchor_path is None:
        # qkv_subset returns views that ALIAS state.params buffers. step_fn donates
        # `state`, so passing an aliasing `z` into the same Execute call triggers
        # "buffer was previously donated" (f(donate(a), a)). Copy to independent buffers.
        return jax.tree.map(jnp.copy, z)

    logging.info(f"[taco] loading frozen QKV reference from anchor: {taco_args.anchor_path}")
    anchor = _model.restore_params(download.maybe_download(taco_args.anchor_path), restore_type=np.ndarray)
    flat_anchor = traverse_util.flatten_dict(anchor, sep="/")
    flat_z = traverse_util.flatten_dict(z, sep="/")
    missing = [k for k in flat_z if k not in flat_anchor]
    if missing:
        raise ValueError(f"anchor checkpoint missing {len(missing)} QKV keys, e.g. {missing[:3]}")
    flat_new = {k: jnp.asarray(flat_anchor[k], dtype=jnp.asarray(flat_z[k]).dtype) for k in flat_z}
    return traverse_util.unflatten_dict(flat_new, sep="/")


# === train step (single model; penalty gated by rho_scale) ==================

def train_step(
    config: _config.TrainConfig,
    taco_args: TacoArgs,
    subset_filter,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
    u: Any,
    z: Any,
    rho_scale: jnp.ndarray,
    rho: jnp.ndarray,
) -> tuple[training_utils.TrainState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Forward + backward + Adam update. The drift penalty u·(θ−z) + (ρ/2)‖θ−z‖² over the
    consensus subset (QKV by default, or `subset_filter`) is added to the loss, scaled by
    `rho_scale` (0 for pretrain/bc, 1 for active TACO). `rho` is a traced scalar so adaptive ρ
    can change it without retracing.
    Returns: (state, task_loss, total_loss, gnorm, linear_loss, quad_loss)"""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    obs, actions = batch

    def loss_fn(m: _model.BaseModel, rng_: at.KeyArrayLike, obs_, act_):
        task_loss = jnp.mean(m.compute_loss(rng_, obs_, act_, train=True))
        params = nnx.state(m)
        penalty = _admm.penalty(params, u, z, rho, taco_args.qk_only, full_qkv=True,
                                subset_filter=subset_filter)
        return task_loss + rho_scale * penalty, task_loss

    rng_step = jax.random.fold_in(rng, state.step)
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (total_loss, task_loss), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, rng_step, obs, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    full_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=full_params, opt_state=new_opt_state)
    gnorm = optax.global_norm(grads)
    
    # Compute penalty components
    linear_loss, quad_loss = compute_penalty_components(full_params, u, z, rho, taco_args.qk_only,
                                                        subset_filter=subset_filter)
    return new_state, task_loss, total_loss, gnorm, linear_loss, quad_loss


def dual_step(taco_args: TacoArgs, subset_filter, state: training_utils.TrainState, u: Any, z: Any, rho: jnp.ndarray):
    """Dual update u ← u + ρ(θ − z), plus diagnostics. `rho` is a traced scalar (adaptive ρ)."""
    new_u = _admm.dual_update(u, state.params, z, rho, taco_args.qk_only, full_qkv=True,
                              subset_filter=subset_filter)
    drift = _admm.residual_norm(state.params, z, taco_args.qk_only, full_qkv=True, subset_filter=subset_filter)
    return new_u, drift, _admm.dual_norm(new_u), _admm.dual_max(new_u)


def consensus_step(taco_args: TacoArgs, subset_filter, state: training_utils.TrainState, theta_pre: Any) -> Any:
    """Consensus z-update: z ← (subset(θ_current) + θ_pre) / 2 over the consensus subset (QKV by
    default, or `subset_filter`). New arrays don't alias state.params (safe for the donating step_fn)."""
    theta = _admm.qkv_subset(state.params, taco_args.qk_only, full_qkv=True, subset_filter=subset_filter)
    return jax.tree.map(lambda t, p: 0.5 * (t + p), theta, theta_pre)


def _pytree_l2_diff(a: Any, b: Any) -> float:
    """‖a − b‖₂ over matching pytrees (for the adaptive-ρ dual residual s = ρ·‖Δz‖).
    Computed leaf-wise in NUMPY: the trees may be host-offloaded (pinned_host), where
    eager jnp ops fail — see compute_dual_stats."""
    total = 0.0
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        d = np.asarray(jax.device_get(x), dtype=np.float64) - np.asarray(jax.device_get(y), dtype=np.float64)
        total += float(np.sum(d * d))
    return float(np.sqrt(total))


def compute_penalty_components(params: Any, u: Any, z: Any, rho: float, qk_only: bool,
                               subset_filter=None) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute linear and quadratic penalty components separately.
    Linear: u·(θ−z), Quadratic: (ρ/2)‖θ−z‖²"""
    theta_subset = _admm.qkv_subset(params, qk_only, full_qkv=True, subset_filter=subset_filter)
    residual = jax.tree.map(lambda t, z_: t - z_, theta_subset, z)
    # Linear: u·residual
    linear = sum(jnp.sum(u_ * r) for u_, r in zip(jax.tree.leaves(u), jax.tree.leaves(residual)))
    # Quadratic: (ρ/2)‖residual‖²
    quad = rho / 2.0 * sum(jnp.sum(r ** 2) for r in jax.tree.leaves(residual))
    return jnp.asarray(linear, dtype=jnp.float32), jnp.asarray(quad, dtype=jnp.float32)


def compute_dual_stats(u: Any) -> dict[str, float]:
    """Summary statistics of the dual variable u, one leaf at a time, in NUMPY.
    Unlike train_pi05_taco.compute_dual_stats this never concatenates u into a single
    array (with --taco.penalty-group all that flatten would materialize a full ~13GB
    model copy), and it never runs jnp ops on the leaves: eager jax ops on pinned_host
    arrays fail with INVALID_ARGUMENT ("layout for this output is not set to host
    memory"), so host-offloaded u must be reduced on the CPU via device_get."""
    n = 0
    total = 0.0
    total_sq = 0.0
    u_min = float("inf")
    u_max = float("-inf")
    for leaf in jax.tree.leaves(u):
        x = np.asarray(jax.device_get(leaf)).ravel()
        n += x.size
        total += float(x.sum(dtype=np.float64))
        total_sq += float(np.sum(np.square(x, dtype=np.float64)))
        u_min = min(u_min, float(x.min()))
        u_max = max(u_max, float(x.max()))
    mean = total / n
    var = max(total_sq / n - mean * mean, 0.0)
    return {"u_mean": mean, "u_std": var**0.5, "u_min": u_min, "u_max": u_max}


def plot_training_metrics(metrics_path: pathlib.Path, output_dir: pathlib.Path):
    """Load metrics from JSONL and generate plots."""
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("pandas or matplotlib not available; skipping metric plots")
        return
    
    if not metrics_path.exists():
        logging.warning(f"Metrics file not found: {metrics_path}")
        return
    
    # Load JSONL data
    data = []
    with open(metrics_path) as f:
        for line in f:
            data.append(json.loads(line))
    
    if not data:
        logging.warning("No metrics data to plot")
        return
    
    df = pd.DataFrame(data)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logging.info(f"Generating plots from {len(df)} logged steps...")
    
    # Plot 1: Task loss and total loss
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["step"], df["task_loss"], label="task_loss", linewidth=2)
    ax.plot(df["step"], df["total_loss"], label="total_loss", linewidth=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(output_dir / "loss_curves.png", dpi=100, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved: {output_dir / 'loss_curves.png'}")
    
    # Plot 2: Linear and Quadratic penalty components
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["step"], df["linear_loss"], label="linear_loss (u·(θ−z))", linewidth=2)
    ax.plot(df["step"], df["quad_loss"], label="quad_loss (ρ/2‖θ−z‖²)", linewidth=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Penalty")
    ax.set_title("ADMM Penalty Components")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(output_dir / "penalty_components.png", dpi=100, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved: {output_dir / 'penalty_components.png'}")
    
    # Plot 3: Dual variable statistics
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["step"], df["u_mean"], label="u_mean", linewidth=2)
    ax.fill_between(df["step"], df["u_mean"] - df["u_std"], df["u_mean"] + df["u_std"], 
                     alpha=0.3, label="u_mean ± u_std")
    ax.plot(df["step"], df["u_min"], label="u_min", linewidth=1, linestyle="--", alpha=0.7)
    ax.plot(df["step"], df["u_max"], label="u_max", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xlabel("Step")
    ax.set_ylabel("Dual Variable Value")
    ax.set_title("Dual Variable Evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(output_dir / "dual_variable.png", dpi=100, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved: {output_dir / 'dual_variable.png'}")
    
    # Plot 4: Drift and gradient norm
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["step"], df["drift"], label="drift (residual norm)", linewidth=2)
    ax.plot(df["step"], df["grad_norm"], label="grad_norm", linewidth=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title("Drift and Gradient Norm")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(output_dir / "drift_and_grad.png", dpi=100, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved: {output_dir / 'drift_and_grad.png'}")
    
    # Plot 5: All dual diagnostics
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["step"], df["dual_norm"], label="dual_norm", linewidth=2)
    ax.plot(df["step"], df["dual_max"], label="dual_max", linewidth=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title("Dual Diagnostics")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(output_dir / "dual_diagnostics.png", dpi=100, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved: {output_dir / 'dual_diagnostics.png'}")
    
    logging.info(f"All plots saved to {output_dir}")


# === config assembly ========================================================

def _group_filter(group: str):
    """Positive nnx filter selecting the params of `group` in the pi0.5 tree
    (PaliGemma.img = SigLIP vision encoder; PaliGemma.llm = dual-expert Gemma where *_1 = action
    expert; action_* / time_mlp = the flow-matching action head). 'all' = every Param."""
    R = nnx_utils.PathRegex
    llm = R(r".*llm.*")
    action_expert = R(r".*llm.*_1.*")
    action_proj = R(r".*(action_in_proj|action_out_proj|time_mlp|state_proj|action_time_mlp).*")
    table = {
        "all": nnx.Param,                                     # every trainable param (~3.35B)
        "vision": R(r".*img.*"),                              # SigLIP vision encoder (~415M)
        "language": nnx.All(llm, nnx.Not(action_expert)),     # VLM/Gemma-2B prefix expert (~2.51B)
        "action_expert": action_expert,                       # Gemma-300M action expert (~428M)
        "action_proj": action_proj,                           # flow-matching projections (~2M)
        "action_full": nnx.Any(action_expert, action_proj),   # action expert + projections
        "llm_full": llm,                                      # both experts (~2.94B)
        "attn": R(r".*llm.*attn.*"),                          # all attention einsums (q/k/v/o)
        "mlp": R(r".*llm.*mlp.*"),                            # Gemma MLP (not time_mlp)
        "qkv": R(r".*(qkv_einsum|q_einsum|kv_einsum).*"),     # same QKV subset TACO penalizes
        "norm": R(r".*norm.*"),                              # LayerNorm / adaRMS params (BitFit-ish)
    }
    if group not in table:
        raise SystemExit(f"--trainable-group '{group}' invalid; choose from {sorted(table)}")
    return table[group]


def _group_freeze_filter(group: str):
    """freeze_filter that leaves ONLY `group` trainable. trainable = All(Param, Not(freeze)),
    so freeze = Not(group). For 'all', Not(Param) freezes nothing → full finetune."""
    return nnx.Not(_group_filter(group))


def build_config(args: CliArgs, task_strings: tuple[str, ...]) -> _config.TrainConfig:
    """Clone the base config: set the task subset (task_names_keep) and, for the finetune
    phases, point the weight_loader at the stage-1 checkpoint so init params = θ_pre."""
    base = _config.get_config(args.config_name)
    data = dataclasses.replace(base.data, task_names_keep=task_strings)

    updates: dict[str, Any] = {
        "exp_name": args.exp_name,
        "data": data,
        "overwrite": args.overwrite,
        "resume": args.resume,
        "wandb_enabled": args.wandb_enabled,
    }
    if args.mode in ("bc_finetune", "taco_finetune"):
        if not args.pretrained_path:
            raise SystemExit(f"--pretrained-path is required in {args.mode} mode")
        updates["weight_loader"] = _weight_loaders.CheckpointWeightLoader(args.pretrained_path)
    if args.lr is not None:
        updates["lr_schedule"] = dataclasses.replace(base.lr_schedule, peak_lr=args.lr, decay_lr=args.lr)
    if args.trainable_group:
        updates["freeze_filter"] = _group_freeze_filter(args.trainable_group)
    for field_name in ("num_train_steps", "batch_size", "seed", "fsdp_devices",
                       "save_interval", "log_interval", "checkpoint_base_dir"):
        v = getattr(args, field_name)
        if v is not None:
            updates[field_name] = v
    return dataclasses.replace(base, **updates)


# === main ===================================================================

def _write_hparams(args: CliArgs, config: _config.TrainConfig, task_ids) -> None:
    """Dump the full hyperparameter set to <checkpoint_dir>/hparams.json (self-documenting
    checkpoint; written once at training start, independent of wandb)."""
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
            "repo_id": config.data.repo_id,
            "weight_loader": type(config.weight_loader).__name__,
            "checkpoint_dir": str(config.checkpoint_dir),
            "num_tasks_trained": len(task_ids),
            "task_ids_trained": list(task_ids),
        },
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    p = pathlib.Path(config.checkpoint_dir) / "hparams.json"
    p.write_text(json.dumps(hp, indent=2, default=str))
    logging.info(f"Wrote hyperparameters -> {p}")


def main(args: CliArgs):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"Mode: {args.mode} | TACO args: {args.taco}")

    repo_id = _config.get_config(args.config_name).data.repo_id

    if args.mode == "pretrain":
        pretrain_ids, holdout_ids = sample_pretrain_tasks(args.tasks_per_suite, args.split_seed)
        describe_split(pretrain_ids, "PRETRAIN")
        describe_split(holdout_ids, "HOLDOUT")
        task_ids = pretrain_ids
    else:
        task_ids = resolve_finetune_task_ids(args)
        describe_split(task_ids, "FINETUNE")

    task_strings = task_strings_for_ids(repo_id, task_ids)
    logging.info(f"[{args.mode}] selecting {len(task_strings)} task strings via task_names_keep")

    config = build_config(args, task_strings)
    is_taco = args.mode == "taco_finetune"

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update(
        "jax_compilation_cache_dir",
        str(epath.Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", "~/.cache/jax")).expanduser()),
    )

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    mngr, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    _write_hparams(args, config, task_ids)

    if config.wandb_enabled:
        wandb.init(
            name=config.exp_name,
            config={**dataclasses.asdict(config), "mode": args.mode, "taco": dataclasses.asdict(args.taco),
                    "task_ids": task_ids, "split_seed": args.split_seed},
            project=config.project_name,
        )
    else:
        wandb.init(mode="disabled")

    data_loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)
    state, state_sharding = init_train_state(config, init_rng, mesh, tx)
    jax.block_until_ready(state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(state.params)}")

    if resuming:
        state = _checkpoints.restore_state(mngr, state, data_loader)

    # Consensus/penalty subset: default = QKV (subset_filter=None). Set --taco.penalty-group G to
    # penalize a different group. This is INDEPENDENT of --trainable-group (what is trained):
    # with neither, training is full and the penalty hits group G.
    consensus_filter = _group_filter(args.taco.penalty_group) if (is_taco and args.taco.penalty_group) else None

    # Frozen anchor θ_pre + consensus target z (starts at θ_pre) + dual variable u.
    # For non-TACO modes these are inert (rho_scale=0). In taco mode z is updated to the midpoint
    # (subset(θ_current) + θ_pre)/2 every `consensus_period` steps (0 → every step; see below).
    # FSDP-shard the consensus arrays the SAME way as the params subset (fsdp_sharding is a
    # deterministic function of leaf shape, so θ and z stay co-sharded → no resharding in θ−z).
    # With fsdp_devices=1 this degrades to full replication (identical to the old behavior).
    theta_pre_raw = make_qkv_reference(state, args.taco, subset_filter=consensus_filter)
    consensus_sharding = sharding.fsdp_sharding(theta_pre_raw, mesh, log=False)
    # In-time loading: with offload_consensus the arrays are STORED pinned in host RAM
    # (stored_sharding) and copied to VRAM (consensus_sharding) inside the jitted step
    # right before use; without it stored == device and everything behaves as in
    # train_pi05_taco.py.
    if args.offload_consensus:
        stored_sharding = jax.tree.map(lambda s: s.with_memory_kind("pinned_host"), consensus_sharding)
        logging.info("[offload] θ_pre/z/u pinned in host RAM; streaming into each step over PCIe")
    else:
        stored_sharding = consensus_sharding
    theta_pre = jax.device_put(theta_pre_raw, stored_sharding)
    z = jax.device_put(jax.tree.map(jnp.copy, theta_pre_raw), stored_sharding)
    u = jax.device_put(jax.tree.map(jnp.zeros_like, theta_pre_raw), stored_sharding)
    # Size gate for the wandb dual histogram (needs a full flatten of u — skip when huge
    # or host-resident).
    u_num_elems = sum(leaf.size for leaf in jax.tree.leaves(u))
    # Effective consensus cadence: 0 means "every step" (period 1); N ≥ 1 means every N steps.
    consensus_every = args.taco.consensus_period if args.taco.consensus_period > 0 else 1
    # Adaptive ρ (Boyd residual balancing): ρ becomes a runtime scalar passed as a TRACED arg so
    # updates don't retrace. The moving consensus is always active, so Δz is well-defined.
    rho_val = float(args.taco.rho)
    # z snapshot at the last dual update (for the adaptive-ρ dual residual s = ρ·‖Δz‖).
    # Only needed when adaptive ρ is on; otherwise skip the full-size copy of the penalty subset.
    use_adaptive_rho = is_taco and args.taco.adaptive_rho > 0
    # z buffers are never donated or mutated, so when offloading an alias is enough —
    # avoids materializing an extra host copy of the penalty subset.
    z_at_last_dual = (z if args.offload_consensus else jax.tree.map(jnp.copy, z)) if use_adaptive_rho else None
    if is_taco:
        logging.info(
            f"[taco] penalizing {sum(int(np.prod(jnp.asarray(v).shape)) for v in jax.tree.leaves(z)) / 1e6:.1f}M "
            f"params (penalty_subset={args.taco.penalty_group or 'qkv'}, trained={args.trainable_group or 'all'}, "
            f"qk_only={args.taco.qk_only}); ρ={args.taco.rho}, "
            f"dual_period={args.taco.dual_period}, consensus_period={args.taco.consensus_period}, "
            f"adaptive_rho={'off' if args.taco.adaptive_rho <= 0 else f'τ={args.taco.adaptive_rho},μ={args.taco.adaptive_mu}'}"
        )

    # In-time loading, EAGER-transfer form: _fetch copies a host-stored pytree to VRAM
    # right before a jitted call, _store writes a jit result straight back to host —
    # the jits themselves stay pure-device, identical to train_pi05_taco.py's.
    # Do NOT pass pinned_host operands into the jits directly: XLA's host_offloader
    # pass then converts neighboring ops — including the FSDP all-gather collectives —
    # into "host compute", which is glacially slow and hangs multi-GPU runs at the
    # first step. Both wrappers are no-ops without --offload-consensus.
    def _fetch(tree):
        return jax.device_put(tree, consensus_sharding) if args.offload_consensus else tree

    def _store(tree):
        return jax.device_put(tree, stored_sharding) if args.offload_consensus else tree

    step_fn = jax.jit(
        functools.partial(train_step, config, args.taco, consensus_filter),
        in_shardings=(
            replicated_sharding,  # rng
            state_sharding,       # state
            data_sharding,        # batch
            consensus_sharding,   # u (throwaway device copy when offloading)
            consensus_sharding,   # z (throwaway device copy when offloading)
            replicated_sharding,  # rho_scale
            replicated_sharding,  # rho
        ),
        out_shardings=(state_sharding, replicated_sharding, replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding),
        # When offloading, u/z arrive as throwaway device copies — donate them too so
        # XLA can reuse their buffers instead of holding them alongside the outputs.
        donate_argnums=(1, 3, 4) if args.offload_consensus else (1,),
    )
    dual_fn = jax.jit(
        functools.partial(dual_step, args.taco, consensus_filter),
        in_shardings=(state_sharding, consensus_sharding, consensus_sharding, replicated_sharding),
        out_shardings=(consensus_sharding, replicated_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    consensus_fn = jax.jit(
        functools.partial(consensus_step, args.taco, consensus_filter),
        in_shardings=(state_sharding, consensus_sharding),
        out_shardings=consensus_sharding,
    )

    start_step = int(state.step)
    pbar = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step,
                     total=config.num_train_steps, dynamic_ncols=True)

    # Metrics logging file (saved regardless of wandb_enabled)
    metrics_path = pathlib.Path(config.checkpoint_dir) / "train_metrics.jsonl"
    metrics_file = open(metrics_path, "a")  # append mode to resume from checkpoint
    logging.info(f"Logging training metrics to: {metrics_path}")

    infos: list[dict[str, Any]] = []
    drift = dual_norm = dual_max = linear_loss = quad_loss = 0.0
    for step in pbar:
        with sharding.set_mesh(mesh):
            rho_scale = jnp.float32(1.0 if (is_taco and step >= args.taco.warmup_steps) else 0.0)
            rho = jnp.float32(rho_val)
            rng_step = jax.random.fold_in(train_rng, state.step)
            state, task_loss, total_loss, gnorm, linear_loss, quad_loss = step_fn(
                rng_step, state, batch, _fetch(u), _fetch(z), rho_scale, rho)
            # consensus z-update: z ← (subset(θ_current) + θ_pre)/2 every `consensus_every` steps
            # (consensus_period=0 → every step).
            if is_taco and (step + 1) % consensus_every == 0:
                z = _store(consensus_fn(state, _fetch(theta_pre)))
            # dual update: u ← u + ρ(θ − z) every dual_period steps (uses the current z).
            if is_taco and (step + 1) % args.taco.dual_period == 0:
                new_u, drift, dual_norm, dual_max = dual_fn(state, _fetch(u), _fetch(z), rho)
                u = _store(new_u)
                # adaptive ρ (Boyd residual balancing): r=‖θ−z‖ (=drift), s=ρ·‖Δz‖ over the dual window.
                if args.taco.adaptive_rho > 0:
                    r = float(drift)
                    s = rho_val * float(_pytree_l2_diff(z, z_at_last_dual))
                    tau, mu = args.taco.adaptive_rho, args.taco.adaptive_mu
                    if r > mu * s:
                        rho_val *= tau
                    elif s > mu * r:
                        rho_val /= tau
                    z_at_last_dual = z if args.offload_consensus else jax.tree.map(jnp.copy, z)

        info = jax.device_get({
            "task_loss": task_loss, "total_loss": total_loss, "grad_norm": gnorm,
            "rho_scale": rho_scale, "drift": drift, "dual_norm": dual_norm, "dual_max": dual_max,
            "linear_loss": float(linear_loss), "quad_loss": float(quad_loss),
        })
        info["rho"] = float(rho_val)   # current ρ (changes when adaptive_rho > 0)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = {k: float(np.mean([d[k] for d in infos])) for k in infos[0]}
            # Dual-variable stats at log time only: u changes just every dual_period
            # steps, and computing them per step would stream the whole (possibly
            # host-resident, possibly full-model-sized) dual variable every step.
            reduced.update(compute_dual_stats(u))
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            # Save metrics to file (always, regardless of wandb_enabled)
            metrics_log = {"step": int(step), **reduced}
            metrics_file.write(json.dumps(metrics_log) + "\n")
            metrics_file.flush()
            # The histogram needs a full flatten of u — only affordable for small,
            # VRAM-resident penalty subsets.
            if is_taco and not args.offload_consensus and u_num_elems <= 100_000_000:
                u_flat = jax.device_get(jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(u)]))
                wandb.log({**reduced, "dual_hist": wandb.Histogram(np.asarray(u_flat))}, step=step)
            else:
                wandb.log(reduced, step=step)
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(mngr, state, data_loader, step)

    metrics_file.close()
    logging.info("Waiting for checkpoint manager to finish")
    mngr.wait_until_finished()
    
    # Generate plots from metrics
    plot_training_metrics(metrics_path, pathlib.Path(config.checkpoint_dir))


if __name__ == "__main__":
    main(tyro.cli(CliArgs))
