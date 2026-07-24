r"""LIBERO-90-mix pretrain → BC / TACO finetune of pi0.5 on 3 new LIBERO-10 tasks.

Variant of scripts/train_pi05_taco.py with a different curriculum:

  * PRETRAIN on the union of two datasets (natural proportions — one ConcatDataset,
    uniform sampling, so each contributes ~its frame count):
      - LIBERO-{goal,object,spatial}: task_index 10..39 of physical-intelligence/libero
        (the LIBERO-10/long suite, ids 0..9, is EXCLUDED — that's where the finetune
        tasks come from).
      - LIBERO-90: all of jesbu1/libero_90_lerobot. This dataset lives in its OWN
        lerobot root (--libero90-root, default /data/aayushi/libero90/lerobot), kept
        strictly separate from the LIBERO-40 cache. It is loaded by explicit `root=`,
        so no HF_LEROBOT_HOME juggling is needed.
  * FINETUNE (bc_finetune / taco_finetune) on 3 new tasks from the LIBERO-10 suite
    (physical-intelligence/libero, selected by task STRING):
      - "turn on the stove and put the moka pot on it"            (pot-on-stove)
      - "put the white mug on the left plate and put the yellow
         and white mug on the right plate"                        (mugs-on-plates)
      - "put both the alphabet soup and the cream cheese box
         in the basket"                                           (items-into-basket)

The TACO machinery (one-sided consensus-ADMM toward a frozen θ_pre over the QKV
einsum kernels) is imported unchanged from train_pi05_taco.py; bc_finetune and
taco_finetune differ only in --mode, so BC is the clean forgetting baseline.

Because the pretrain mixture has its own state/action distribution, norm stats must
be computed over the MIXTURE before anything else (they are shared by all phases and
saved under asset_id "libero90mix" of the pi05_libero90mix_taco config):

    # Phase 0 — norm stats over the LIBERO-30 + LIBERO-90 mixture
    uv run scripts/train_pi05_taco_libero90mix.py --mode norm_stats --exp-name stats

    # Phase 1 — pretrain on LIBERO-{goal,object,spatial} + LIBERO-90
    uv run scripts/train_pi05_taco_libero90mix.py --mode pretrain \
        --exp-name pi05_l90mix_pretrain --num-train-steps 30000

    # Phase 2a — BC finetune on the 3 new LIBERO-10 tasks (baseline)
    uv run scripts/train_pi05_taco_libero90mix.py --mode bc_finetune \
        --exp-name pi05_l90mix_bc_3task \
        --pretrained-path <ckpt>/pi05_l90mix_pretrain/29999/params \
        --num-train-steps 20000

    # Phase 2b — TACO finetune on the same 3 tasks (anchor = θ_pre)
    uv run scripts/train_pi05_taco_libero90mix.py --mode taco_finetune \
        --exp-name pi05_l90mix_taco_3task \
        --pretrained-path <ckpt>/pi05_l90mix_pretrain/29999/params \
        --num-train-steps 20000 --taco.rho 0.02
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
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch
import tqdm_loggable.auto as tqdm
import tyro
import wandb

import openpi.shared.normalize as normalize
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders
import openpi.transforms as _transforms

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from compute_norm_stats import RemoveStrings  # noqa: E402
from libero_task_split import _LIBERO_SUITE_RANGES, task_strings_for_ids  # noqa: E402

# Reuse the full TACO/train-step machinery from the LIBERO-40 driver (single source
# of truth for the ADMM choreography — only the data curriculum differs here).
from train_pi05_taco import (  # noqa: E402
    TacoArgs,
    _group_filter,
    _group_freeze_filter,
    _pytree_l2_diff,
    consensus_step,
    dual_step,
    init_logging,
    init_train_state,
    make_qkv_reference,
    plot_training_metrics,
    train_step,
)

LIBERO40_REPO_ID = "physical-intelligence/libero"
# Pretrain suites from the LIBERO-40 dataset. "long" (= LIBERO-10, ids 0..9) is
# excluded: the finetune tasks below are drawn from it.
PRETRAIN_SUITES = ("goal", "object", "spatial")

# The 3 new LIBERO-10 tasks (exact task strings from physical-intelligence/libero
# meta/tasks.jsonl; the data loader filters episodes and eval matches task.language
# by STRING, never by index — see libero_task_split.py).
DEFAULT_FINETUNE_TASKS = (
    "turn on the stove and put the moka pot on it",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "put both the alphabet soup and the cream cheese box in the basket",
)

# One task held out from EACH pretrain suite (9 of 10 per suite → 27 pretrain tasks).
# These are dropped from the pretrain mixture only; they are NOT added to finetune.
# Exact strings verified against physical-intelligence/libero meta/tasks.jsonl.
PRETRAIN_HOLDOUT_TASKS = (
    "put the bowl on the plate",                                           # LIBERO-goal    (task_index 10)
    "pick up the alphabet soup and place it in the basket",                # LIBERO-object  (task_index 24)
    "pick up the black bowl from table center and place it on the plate",  # LIBERO-spatial (task_index 38)
)


@dataclasses.dataclass(frozen=True)
class CliArgs:
    """Top-level CLI: picks the base TrainConfig, overrides a few key fields, and adds
    the mode + dataset roots + TACO hyperparameters."""

    exp_name: str
    mode: Literal["norm_stats", "pretrain", "bc_finetune", "taco_finetune"]

    config_name: str = "pi05_libero90mix_taco"

    # Checkpoint to initialize the finetune phases from (the pretrain output's
    # `params` dir). Required for bc_finetune / taco_finetune.
    pretrained_path: str | None = None

    # LIBERO-90 dataset location: a SEPARATE lerobot root (never the LIBERO-40 cache).
    libero90_repo_id: str = "jesbu1/libero_90_lerobot"
    libero90_root: str = "/data/aayushi/libero90/lerobot"

    # Finetune task strings (must match meta/tasks.jsonl of the LIBERO-40 dataset).
    finetune_tasks: tuple[str, ...] = DEFAULT_FINETUNE_TASKS

    # Tasks held out from the pretrain mixture (1 per goal/object/spatial suite → 27).
    pretrain_holdout_tasks: tuple[str, ...] = PRETRAIN_HOLDOUT_TASKS

    # Cap frames for norm_stats mode (None = full pass over the mixture).
    max_frames: int | None = None

    # Common TrainConfig overrides (None → keep the config default).
    num_train_steps: int | None = None
    batch_size: int | None = None
    # Peak (and floor) learning rate override, same semantics as train_pi05_taco.py.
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

    taco: TacoArgs = dataclasses.field(default_factory=TacoArgs)


def _dual_stats_tree(u: Any) -> dict[str, float]:
    """Summary stats of the dual variable u WITHOUT concatenating its leaves.
    train_pi05_taco.compute_dual_stats flattens u into one array, which is fine for the
    QKV subset but materializes a full ~13GB model copy when --taco.penalty-group=all.
    Tree-wise reductions give the same numbers at negligible cost."""
    leaves = [leaf.reshape(-1) for leaf in jax.tree.leaves(u)]
    n = sum(leaf.size for leaf in leaves)
    mean = sum(jnp.sum(leaf) for leaf in leaves) / n
    var = sum(jnp.sum((leaf - mean) ** 2) for leaf in leaves) / n
    return {
        "u_mean": float(mean),
        "u_std": float(jnp.sqrt(var)),
        "u_min": float(min(jnp.min(leaf) for leaf in leaves)),
        "u_max": float(max(jnp.max(leaf) for leaf in leaves)),
    }


# === dataset construction ===================================================

def _make_lerobot_dataset(
    repo_id: str,
    root: str | None,
    action_horizon: int,
    data_config: _config.DataConfig,
    task_names_keep: tuple[str, ...] | None,
) -> _data_loader.Dataset:
    """One LeRobot dataset (optionally from an explicit root), episode-filtered by task
    string, with the per-dataset prompt transform applied. Mirrors
    data_loader.create_torch_dataset, plus `root=` so LIBERO-90 loads from its own
    lerobot root without touching HF_LEROBOT_HOME."""
    meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=root)
    dataset = lerobot_dataset.LeRobotDataset(
        repo_id,
        root=root,
        delta_timestamps={
            key: [t / meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if task_names_keep is not None:
        # Same Subset-by-frame-indices approach as create_torch_dataset (LeRobot v2.0's
        # episodes= arg is broken for subsetting; see the comment there).
        keep_set = set(task_names_keep)
        kept = {
            ep_idx
            for ep_idx, ep_info in meta.episodes.items()
            if any(t in keep_set for t in ep_info.get("tasks", []))
        }
        if not kept:
            raise ValueError(f"task_names_keep ({len(keep_set)} names) matched 0 episodes in {repo_id}")
        offset = 0
        frame_indices: list[int] = []
        for ep_idx in sorted(meta.episodes.keys()):
            length = meta.episodes[ep_idx]["length"]
            if ep_idx in kept:
                frame_indices.extend(range(offset, offset + length))
            offset += length
        logging.info(
            f"[{repo_id}] task_names_keep ({len(keep_set)} names) kept "
            f"{len(kept)}/{len(meta.episodes)} episodes ({len(frame_indices)}/{offset} frames)"
        )
        dataset = torch.utils.data.Subset(dataset, frame_indices)
    else:
        logging.info(f"[{repo_id}] keeping ALL {meta.total_episodes} episodes ({meta.total_frames} frames)")

    if data_config.prompt_from_task:
        # Per-dataset: each repo has its own task_index -> string table.
        dataset = _data_loader.TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(meta.tasks)])

    return dataset


def pretrain_task_strings(holdout: tuple[str, ...] = PRETRAIN_HOLDOUT_TASKS) -> tuple[str, ...]:
    """LIBERO-40 task strings for the goal/object/spatial suites (ids 10..39), MINUS the
    `holdout` tasks (1 per suite → 27 pretrain tasks). Raises if a holdout string is not
    present in those suites (guards against typos vs meta/tasks.jsonl)."""
    ids = sorted(i for s in PRETRAIN_SUITES for i in _LIBERO_SUITE_RANGES[s])
    all_strings = task_strings_for_ids(LIBERO40_REPO_ID, ids)
    holdout_set = set(holdout)
    missing = holdout_set - set(all_strings)
    if missing:
        raise ValueError(f"pretrain holdout task(s) not in goal/object/spatial suites: {sorted(missing)}")
    return tuple(s for s in all_strings if s not in holdout_set)


def build_raw_dataset(args: CliArgs, data_config: _config.DataConfig, action_horizon: int) -> _data_loader.Dataset:
    """The un-normalized dataset for the current mode: LIBERO-27 (goal/object/spatial minus
    1 held-out task each) + LIBERO-90 concat for pretrain/norm_stats, the 3 finetune tasks of
    LIBERO-40 for the finetune modes."""
    if args.mode in ("pretrain", "norm_stats"):
        keep = pretrain_task_strings(args.pretrain_holdout_tasks)
        logging.info(
            f"[pretrain] {len(keep)} goal/object/spatial tasks (held out {len(args.pretrain_holdout_tasks)}: "
            f"{list(args.pretrain_holdout_tasks)})"
        )
        ds40 = _make_lerobot_dataset(
            LIBERO40_REPO_ID, None, action_horizon, data_config, keep
        )
        ds90 = _make_lerobot_dataset(
            args.libero90_repo_id,
            f"{args.libero90_root}/{args.libero90_repo_id}",
            action_horizon,
            data_config,
            None,
        )
        logging.info(
            f"[pretrain mixture] LIBERO-27={len(ds40)} frames + LIBERO-90={len(ds90)} frames "
            f"= {len(ds40) + len(ds90)} (natural proportions)"
        )
        return torch.utils.data.ConcatDataset([ds40, ds90])

    logging.info(f"[{args.mode}] finetune tasks:")
    for t in args.finetune_tasks:
        logging.info(f"  - {t}")
    return _make_lerobot_dataset(LIBERO40_REPO_ID, None, action_horizon, data_config, args.finetune_tasks)


def create_mixed_data_loader(
    args: CliArgs, config: _config.TrainConfig, data_sharding: jax.sharding.Sharding
) -> _data_loader.DataLoader:
    """Norm-stats-applying train loader over build_raw_dataset (uniform shuffle over the
    concat = natural-proportion mixing). Same loader classes as create_data_loader, so
    checkpointing (save_state -> data_config()) works unchanged."""
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = build_raw_dataset(args, data_config, config.model.action_horizon)
    dataset = _data_loader.transform_dataset(dataset, data_config)
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size // jax.process_count(),
        sharding=data_sharding,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    return _data_loader.DataLoaderImpl(data_config, loader)


# === norm stats over the mixture ============================================

def run_norm_stats(args: CliArgs, config: _config.TrainConfig) -> None:
    """Full pass over the pretrain mixture computing state/actions RunningStats, saved to
    <assets_dirs>/<asset_id> — exactly where the config's _load_norm_stats reads them."""
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = build_raw_dataset(args, data_config, config.model.action_horizon)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
    )
    if args.max_frames is not None and args.max_frames < len(dataset):
        num_batches = args.max_frames // config.batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // config.batch_size
        shuffle = False
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}
    for batch in tqdm.tqdm(loader, total=num_batches, desc="Computing mixture norm stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: s.get_statistics() for key, s in stats.items()}
    output_path = config.assets_dirs / data_config.asset_id
    logging.info(f"Writing mixture norm stats to: {output_path}")
    normalize.save(output_path, norm_stats)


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
    if args.mode in ("bc_finetune", "taco_finetune"):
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
            "pretrain_suites": list(PRETRAIN_SUITES),
            "libero90_repo_id": args.libero90_repo_id,
            "libero90_root": args.libero90_root,
            "finetune_tasks": list(args.finetune_tasks),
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
    logging.info(f"Mode: {args.mode} | TACO args: {args.taco}")

    config = build_config(args)

    if args.mode == "norm_stats":
        run_norm_stats(args, config)
        return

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
    _write_hparams(args, config)

    if config.wandb_enabled:
        wandb.init(
            name=config.exp_name,
            config={**dataclasses.asdict(config), "mode": args.mode, "taco": dataclasses.asdict(args.taco),
                    "finetune_tasks": list(args.finetune_tasks)},
            project=config.project_name,
        )
    else:
        wandb.init(mode="disabled")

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

    # Consensus/penalty subset: default = QKV (subset_filter=None); --taco.penalty-group
    # overrides. Inert (rho_scale=0) in pretrain/bc modes — identical to train_pi05_taco.
    consensus_filter = _group_filter(args.taco.penalty_group) if (is_taco and args.taco.penalty_group) else None

    theta_pre_raw = make_qkv_reference(state, args.taco, subset_filter=consensus_filter)
    consensus_sharding = sharding.fsdp_sharding(theta_pre_raw, mesh, log=False)
    theta_pre = jax.device_put(theta_pre_raw, consensus_sharding)
    z = jax.device_put(jax.tree.map(jnp.copy, theta_pre_raw), consensus_sharding)
    u = jax.device_put(jax.tree.map(jnp.zeros_like, theta_pre_raw), consensus_sharding)
    consensus_every = args.taco.consensus_period if args.taco.consensus_period > 0 else 1
    # Skip the wandb dual-variable histogram when u is huge (penalty-group=all makes u a
    # full model copy; the flatten-to-one-array it needs would gather ~13GB every log step).
    u_num_elems = sum(leaf.size for leaf in jax.tree.leaves(u))
    rho_val = float(args.taco.rho)
    use_adaptive_rho = is_taco and args.taco.adaptive_rho > 0
    z_at_last_dual = jax.tree.map(jnp.copy, z) if use_adaptive_rho else None
    if is_taco:
        logging.info(
            f"[taco] penalizing {sum(int(np.prod(jnp.asarray(v).shape)) for v in jax.tree.leaves(z)) / 1e6:.1f}M "
            f"params (penalty_subset={args.taco.penalty_group or 'qkv'}, trained={args.trainable_group or 'all'}, "
            f"qk_only={args.taco.qk_only}); ρ={args.taco.rho}, "
            f"dual_period={args.taco.dual_period}, consensus_period={args.taco.consensus_period}, "
            f"adaptive_rho={'off' if args.taco.adaptive_rho <= 0 else f'τ={args.taco.adaptive_rho},μ={args.taco.adaptive_mu}'}"
        )

    step_fn = jax.jit(
        functools.partial(train_step, config, args.taco, consensus_filter),
        in_shardings=(
            replicated_sharding,  # rng
            state_sharding,       # state
            data_sharding,        # batch
            consensus_sharding,   # u
            consensus_sharding,   # z
            replicated_sharding,  # rho_scale
            replicated_sharding,  # rho
        ),
        out_shardings=(state_sharding, replicated_sharding, replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding),
        donate_argnums=(1,),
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
                rng_step, state, batch, u, z, rho_scale, rho
            )
            if is_taco and (step + 1) % consensus_every == 0:
                z = consensus_fn(state, theta_pre)
            if is_taco and (step + 1) % args.taco.dual_period == 0:
                u, drift, dual_norm, dual_max = dual_fn(state, u, z, rho)
                if args.taco.adaptive_rho > 0:
                    r = float(drift)
                    s = rho_val * float(_pytree_l2_diff(z, z_at_last_dual))
                    tau, mu = args.taco.adaptive_rho, args.taco.adaptive_mu
                    if r > mu * s:
                        rho_val *= tau
                    elif s > mu * r:
                        rho_val /= tau
                    z_at_last_dual = jax.tree.map(jnp.copy, z)

        info = jax.device_get({
            "task_loss": task_loss, "total_loss": total_loss, "grad_norm": gnorm,
            "rho_scale": rho_scale, "drift": drift, "dual_norm": dual_norm, "dual_max": dual_max,
            "linear_loss": float(linear_loss), "quad_loss": float(quad_loss),
        })
        info["rho"] = float(rho_val)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = {k: float(np.mean([d[k] for d in infos])) for k in infos[0]}
            # u stats at log time only: u changes just every dual_period steps, and the
            # per-step version in train_pi05_taco.py gathers the whole dual variable
            # each step, which is prohibitive when --taco.penalty-group=all.
            reduced.update(_dual_stats_tree(u))
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            metrics_file.write(json.dumps({"step": int(step), **reduced}) + "\n")
            metrics_file.flush()
            if is_taco and u_num_elems <= 100_000_000:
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

    plot_training_metrics(metrics_path, pathlib.Path(config.checkpoint_dir))


if __name__ == "__main__":
    main(tyro.cli(CliArgs))
