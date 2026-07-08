r"""LIBERO-90-mix pretrain → BC / TACO finetune of pi0.5 on 3 new LIBERO-10 tasks.

HOST-OFFLOAD VARIANT of train_pi05_taco_libero90mix.py for small-VRAM multi-GPU boxes
(e.g. 2x L40S 48GB). With --offload-consensus (default ON here) the consensus/penalty
arrays θ_pre, z and u are PINNED IN HOST RAM ("pinned_host" memory kind) and streamed
over PCIe into each jitted step right before use ("in-time loading"); updated u/z are
written straight back to host. Only the FSDP-sharded train state stays in VRAM, which
is what makes --taco.penalty-group all (θ_pre+z+u = 3 full-model fp32 copies ≈ 40GB)
runnable on 2x48GB cards. Training math is IDENTICAL — any --taco.consensus-period
works — at the cost of PCIe streaming time per step. Needs free host RAM ≥ the
offloaded arrays (~40GB for penalty-group=all). Typical 2x L40S invocation:
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 + --fsdp-devices 2 --batch-size 8.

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
    consensus_step,
    dual_step,
    init_logging,
    make_qkv_reference,
    plot_training_metrics,
    train_step,
)

# From the offload variant: init_train_state shards the loaded checkpoint weights
# across GPUs before the jitted init instead of replicating a full fp32 copy per card
# (which OOMs 48GB cards at startup); _pytree_l2_diff is the numpy version that works
# on host-offloaded (pinned_host) trees, where eager jnp ops fail.
from train_pi05_taco_offload import _pytree_l2_diff, init_train_state  # noqa: E402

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
    log_interval: int | None = None
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = False
    checkpoint_base_dir: str | None = None

    # Partial finetuning: train ONLY this parameter group (freeze the rest).
    trainable_group: str | None = None

    # Keep θ_pre/z/u pinned in host RAM and stream them into each step (in-time loading)
    # instead of keeping them resident in VRAM. This is the point of this script variant;
    # pass --no-offload-consensus to restore the original VRAM-resident behavior.
    offload_consensus: bool = True

    taco: TacoArgs = dataclasses.field(default_factory=TacoArgs)


def _dual_stats_tree(u: Any) -> dict[str, float]:
    """Summary stats of the dual variable u, one leaf at a time, in NUMPY — never
    concatenated (that would materialize a full ~13GB model copy when
    --taco.penalty-group=all) and never via jnp ops on the leaves: eager jax ops on
    pinned_host arrays (--offload-consensus) fail with INVALID_ARGUMENT, so
    host-offloaded u must be reduced on the CPU via device_get."""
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


def pretrain_task_strings() -> tuple[str, ...]:
    """LIBERO-40 task strings for the goal/object/spatial suites (ids 10..39)."""
    ids = sorted(i for s in PRETRAIN_SUITES for i in _LIBERO_SUITE_RANGES[s])
    return task_strings_for_ids(LIBERO40_REPO_ID, ids)


def build_raw_dataset(args: CliArgs, data_config: _config.DataConfig, action_horizon: int) -> _data_loader.Dataset:
    """The un-normalized dataset for the current mode: LIBERO-30 + LIBERO-90 concat for
    pretrain/norm_stats, the 3 finetune tasks of LIBERO-40 for the finetune modes."""
    if args.mode in ("pretrain", "norm_stats"):
        ds40 = _make_lerobot_dataset(
            LIBERO40_REPO_ID, None, action_horizon, data_config, pretrain_task_strings()
        )
        ds90 = _make_lerobot_dataset(
            args.libero90_repo_id,
            f"{args.libero90_root}/{args.libero90_repo_id}",
            action_horizon,
            data_config,
            None,
        )
        logging.info(
            f"[pretrain mixture] LIBERO-30={len(ds40)} frames + LIBERO-90={len(ds90)} frames "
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
                       "save_interval", "log_interval", "checkpoint_base_dir"):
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
    # In-time loading: with offload_consensus the arrays are STORED pinned in host RAM
    # (stored_sharding) and copied to VRAM (consensus_sharding) inside the jitted step
    # right before use; without it stored == device and everything behaves as in
    # train_pi05_taco_libero90mix.py.
    if args.offload_consensus:
        stored_sharding = jax.tree.map(lambda s: s.with_memory_kind("pinned_host"), consensus_sharding)
        logging.info("[offload] θ_pre/z/u pinned in host RAM; streaming into each step over PCIe")
    else:
        stored_sharding = consensus_sharding
    theta_pre = jax.device_put(theta_pre_raw, stored_sharding)
    z = jax.device_put(jax.tree.map(jnp.copy, theta_pre_raw), stored_sharding)
    u = jax.device_put(jax.tree.map(jnp.zeros_like, theta_pre_raw), stored_sharding)
    consensus_every = args.taco.consensus_period if args.taco.consensus_period > 0 else 1
    # Skip the wandb dual-variable histogram when u is huge (penalty-group=all makes u a
    # full model copy; the flatten-to-one-array it needs would gather ~13GB every log step).
    u_num_elems = sum(leaf.size for leaf in jax.tree.leaves(u))
    rho_val = float(args.taco.rho)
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
    # the jits themselves stay pure-device, identical to train_pi05_taco_libero90mix.py's.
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
                rng_step, state, batch, _fetch(u), _fetch(z), rho_scale, rho
            )
            if is_taco and (step + 1) % consensus_every == 0:
                z = _store(consensus_fn(state, _fetch(theta_pre)))
            if is_taco and (step + 1) % args.taco.dual_period == 0:
                new_u, drift, dual_norm, dual_max = dual_fn(state, _fetch(u), _fetch(z), rho)
                u = _store(new_u)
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

    plot_training_metrics(metrics_path, pathlib.Path(config.checkpoint_dir))


if __name__ == "__main__":
    main(tyro.cli(CliArgs))
