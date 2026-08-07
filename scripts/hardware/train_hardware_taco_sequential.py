r"""SEQUENTIAL continual-learning weighted-TACO finetune of pi0.5 on the ICON xArm tasks.

Hardware counterpart of scripts/train_pi05_weighted_taco_sequential.py. One invocation =
one stage. Each stage finetunes the previous stage's checkpoint on a NEW task, while an
importance-weighted TACO penalty pulls parameters important for EVERYTHING LEARNED SO FAR
back toward theta_pre (mitigating forgetting). Consensus target, per penalized param j:

    z_j = (Omega_old,j*theta_pre,j + (beta*Omega_new,j+eps)*theta_ft,j) / (Omega_old,j + beta*Omega_new,j + eps)
    Omega_j = E[(dL_BC/dtheta_j)^2]        (diagonal Fisher; BC-loss grad^2, averaged)

  * Penalty subset = --wtaco.subset (default "all" = every trainable param, ~3.35B).
    Omega/z/u/theta_pre are FSDP-co-sharded so subset=all does not OOM.
  * Omega_old ("what the model already knows") = the PRETRAIN tasks UNION --old-tasks
    (tasks learned in earlier stages), pooled into one loader; computed ONCE at theta_pre.
  * Omega_new: the LIVE model over the FINETUNE task(s), refreshed every fisher-refresh.

SEQUENTIAL USE (manual, one stage per invocation):
  stage 1: learn task A from the pretrain checkpoint. Omega_old = the 5 pretrain tasks.
      --pretrained-path <pretrain_ckpt>/params  --finetune-tasks A
  stage 2: learn task B from stage-1's checkpoint. Omega_old = 5 pretrain + A.
      --pretrained-path <stage1_ckpt>/params    --finetune-tasks B  --old-tasks A
  stage 3: learn task C from stage-2's checkpoint. Omega_old = 5 pretrain + A + B.
      --pretrained-path <stage2_ckpt>/params    --finetune-tasks C  --old-tasks A,B
  You chain --pretrained-path and accumulate --old-tasks by hand.

GUARD: --old-tasks that are already pretrain tasks dedup away; any overlap between the
Omega_old set and the finetune tasks is REJECTED (Omega_old would be estimated on the very
task being learned, defeating the importance gate).

NORM STATS: reused from --pretrained-path's baked assets (theta_pre's stats), so every
stage normalizes actions identically -- required for the drift penalty to be meaningful.
Do NOT recompute norm stats. Append each new task's episodes to the dataset first
(convert_hw_to_lerobot.py --append); all old + new tasks must be present.

Usage (stage 2 example):
    uv run scripts/hardware/train_hardware_taco_sequential.py --mode weighted_taco \
        --exp-name icon_wtaco_seq_stack \
        --pretrained-path checkpoints/pi05_icon_arm_taco/<stage1_exp>/9999/params \
        --finetune-tasks stack_the_blocks --old-tasks put_cake_on_cake_tray \
        --num-train-steps 10000 --lr 1e-5 --batch-size 18 --fsdp-devices 3 \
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
import time
from typing import Any, Literal

# The LeRobot dataset is local-only; resolve it without hitting the Hub.
os.environ.setdefault("HF_LEROBOT_HOME", "/data/aayushi/hardware/lerobot")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import tasks as task_registry

BASE_CONFIG = "pi05_icon_arm_pretrain"


@dataclasses.dataclass(frozen=True)
class WTacoArgs:
    """Weighted-TACO hyperparameters. Used only in weighted_taco mode."""

    rho: float = 0.02
    qk_only: bool = False
    # Parameter subset the weighted penalty + Fisher act on. "all" (default) = every
    # trainable param (~3.35B). Other groups via _group_filter: vision, language,
    # action_expert, action_proj, action_full, llm_full, attn, mlp, qkv, norm.
    # NOTE: large subsets make Omega + z + u + theta_pre full-size pytrees -> higher memory.
    subset: str = "all"
    dual_period: int = 1
    # beta scales the new-task importance Omega_new relative to the old-task Omega_old.
    beta: float = 1.0
    eps: float = 1e-8
    # Minibatches used to estimate each diagonal-Fisher Omega = E[grad^2].
    fisher_batches: int = 50
    # Recompute Omega_new on the live model every this many steps (0 = compute once at start).
    fisher_refresh: int = 0
    # Keep the penalty off for the first warmup_steps (let the model adapt first).
    warmup_steps: int = 0
    # Optional separate frozen theta_pre reference (default: the --pretrained-path weights).
    anchor_path: str | None = None


@dataclasses.dataclass(frozen=True)
class CliArgs:
    exp_name: str
    mode: Literal["bc_finetune", "weighted_taco"]

    config_name: str = BASE_CONFIG
    pretrained_path: str | None = None

    # Task selection by NAME (comma-separated) from tasks.py.
    #   finetune_tasks : this stage's NEW task(s) -> training data + Omega_new.
    #   pretrain_tasks : the base "old" set (default: the pretrain split).
    #   old_tasks      : tasks learned in EARLIER stages, UNIONed with pretrain_tasks to
    #                    form the Omega_old set. Empty => stage 1 (Omega_old = pretrain).
    finetune_tasks: str | None = None
    pretrain_tasks: str | None = None
    old_tasks: str | None = None

    num_train_steps: int | None = None
    batch_size: int | None = None
    lr: float | None = None
    seed: int | None = None
    fsdp_devices: int | None = None
    save_interval: int | None = None
    keep_period: int | None = None
    log_interval: int | None = None
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = False

    wtaco: WTacoArgs = dataclasses.field(default_factory=WTacoArgs)


def init_logging():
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


def resolve_task_strings(names_csv: str | None, default_split: str) -> tuple[list[str], tuple[str, ...]]:
    """Return (task names, instruction strings) from a comma list or a tasks.py split."""
    if names_csv:
        tasks = [task_registry.get(n.strip()) for n in names_csv.split(",") if n.strip()]
    else:
        tasks = list(task_registry.by_split(default_split))
    return [t.name for t in tasks], tuple(t.instruction for t in tasks)


# === train-state init (mirrors scripts/train.py) ============================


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
    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)
    return train_state, state_sharding


# === penalty subset + theta_pre reference ===================================


def _group_filter(group: str):
    """Positive nnx filter selecting the params of `group` in the pi0.5 tree (copied verbatim
    from train_pi05_weighted_taco_ar.py). PaliGemma.img = SigLIP vision encoder; PaliGemma.llm
    = dual-expert Gemma where *_1 = action expert; action_* / time_mlp = the flow-matching
    action head). 'all' = every Param."""
    R = nnx_utils.PathRegex  # noqa: N806
    llm = R(r".*llm.*")
    action_expert = R(r".*llm.*_1.*")
    action_proj = R(r".*(action_in_proj|action_out_proj|time_mlp|state_proj|action_time_mlp).*")
    table = {
        "all": nnx.Param,  # every trainable param (~3.35B)
        "vision": R(r".*img.*"),  # SigLIP vision encoder (~415M)
        "language": nnx.All(llm, nnx.Not(action_expert)),  # VLM/Gemma-2B prefix expert (~2.51B)
        "action_expert": action_expert,  # Gemma-300M action expert (~428M)
        "action_proj": action_proj,  # flow-matching projections (~2M)
        "action_full": nnx.Any(action_expert, action_proj),  # action expert + projections
        "llm_full": llm,  # both experts (~2.94B)
        "attn": R(r".*llm.*attn.*"),  # all attention einsums (q/k/v/o)
        "mlp": R(r".*llm.*mlp.*"),  # Gemma MLP (not time_mlp)
        "qkv": R(r".*(qkv_einsum|q_einsum|kv_einsum).*"),  # the QKV subset TACO penalizes
        "norm": R(r".*norm.*"),  # LayerNorm / adaRMS params (BitFit-ish)
    }
    if group not in table:
        raise SystemExit(f"--wtaco.subset '{group}' invalid; choose from {sorted(table)}")
    return table[group]


def make_qkv_reference(state: training_utils.TrainState, wargs: WTacoArgs, subset_filter=None) -> Any:
    """Frozen theta_pre subset reference (independent buffers). subset_filter=None => QKV
    kernels (back-compat); else the chosen group."""
    z = _admm.qkv_subset(state.params, wargs.qk_only, full_qkv=True, subset_filter=subset_filter)
    if wargs.anchor_path is None:
        return jax.tree.map(jnp.copy, z)
    logging.info(f"[wtaco] loading frozen theta_pre reference from anchor: {wargs.anchor_path}")
    anchor = _model.restore_params(download.maybe_download(wargs.anchor_path), restore_type=np.ndarray)
    flat_anchor = traverse_util.flatten_dict(anchor, sep="/")
    flat_z = traverse_util.flatten_dict(z, sep="/")
    missing = [k for k in flat_z if k not in flat_anchor]
    if missing:
        raise ValueError(f"anchor checkpoint missing {len(missing)} keys, e.g. {missing[:3]}")
    flat_new = {k: np.asarray(flat_anchor[k], dtype=jnp.asarray(flat_z[k]).dtype) for k in flat_z}
    return traverse_util.unflatten_dict(flat_new, sep="/")


# === diagonal Fisher Omega = E[(dL_BC/dtheta)^2] over the chosen subset ======


def make_fisher_step(config: _config.TrainConfig, wargs: WTacoArgs, subset_filter=None, out_shardings=None):
    """Jitted: squared BC-loss gradient over the chosen subset for one batch. out_shardings
    keeps the squared-grad tree FSDP-sharded -- without it XLA may emit the output replicated,
    which OOMs on the big leaves with subset=all."""

    def fisher_step(rng, state: training_utils.TrainState, batch):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        obs, actions = batch

        def loss_fn(m, rng_, obs_, act_):
            return jnp.mean(m.compute_loss(rng_, obs_, act_, train=True))

        diff_state = nnx.DiffState(0, config.trainable_filter)
        grads = nnx.grad(loss_fn, argnums=diff_state)(model, rng, obs, actions)
        g_qkv = _admm.qkv_subset(grads, wargs.qk_only, full_qkv=True, subset_filter=subset_filter)
        return jax.tree.map(lambda g: g * g, g_qkv)

    return jax.jit(fisher_step, out_shardings=out_shardings)


def compute_fisher(fisher_step, rng, state, loader_iter, n_batches: int, mesh) -> Any:
    """Average squared-grad over n_batches -> diagonal Fisher Omega (subset pure-dict)."""
    accum = None
    for i in range(n_batches):
        batch = next(loader_iter)
        with sharding.set_mesh(mesh):
            sq = fisher_step(jax.random.fold_in(rng, i), state, batch)
        accum = sq if accum is None else jax.tree.map(jnp.add, accum, sq)
    jax.block_until_ready(accum)
    return jax.tree.map(lambda a: a / float(n_batches), accum)


def weighted_z(theta_pre, theta_ft, omega_old, omega_new, beta: float, eps: float) -> Any:
    """z_j = Fisher-weighted CONVEX blend of theta_pre and theta_ft, leaf-wise over the subset.

    eps enters as a small weight ON theta_ft (numerator AND denominator), so z is always a
    convex combination: where both Fishers vanish, z -> theta_ft (the param is free, no pull).
    With eps only in the denominator, params with Omega << eps had z -> 0, i.e. the penalty
    pulled most of the network toward ZERO, which destroyed the model."""
    return jax.tree.map(
        lambda tp, tf, oo, on: (oo * tp + (beta * on + eps) * tf) / (oo + beta * on + eps),
        theta_pre,
        theta_ft,
        omega_old,
        omega_new,
    )


# === train step (identical penalty to TACO; z is the weighted blend) ========


def train_step(
    config: _config.TrainConfig,
    wargs: WTacoArgs,
    subset_filter,
    param_sharding,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
    u: Any,
    z: Any,
    rho_scale: jnp.ndarray,
) -> tuple[training_utils.TrainState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    model = nnx.merge(state.model_def, state.params)
    model.train()
    obs, actions = batch

    def loss_fn(m: _model.BaseModel, rng_: at.KeyArrayLike, obs_, act_):
        task_loss = jnp.mean(m.compute_loss(rng_, obs_, act_, train=True))
        params = nnx.state(m)
        penalty = _admm.penalty(params, u, z, wargs.rho, wargs.qk_only, full_qkv=True, subset_filter=subset_filter)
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
    # Pin the reassembled full param tree to the FSDP sharding. Without this, XLA's
    # propagation materializes it replicated (the whole ~4B-param tree per GPU) before
    # resharding to the state out_sharding.
    if param_sharding is not None:
        full_params = jax.lax.with_sharding_constraint(full_params, param_sharding)

    new_state = dataclasses.replace(state, step=state.step + 1, params=full_params, opt_state=new_opt_state)
    gnorm = optax.global_norm(grads)
    return new_state, task_loss, total_loss, gnorm


def dual_step(wargs: WTacoArgs, theta_ft: Any, u: Any, z: Any):
    """u <- u + rho (theta_ft - z) and diagnostics. Takes the pre-extracted penalty subset,
    NOT the full TrainState (passing all params through this jit made XLA materialize the tree
    replicated even though only the subset is consumed)."""
    new_u = jax.tree.map(lambda u_leaf, t_leaf, z_leaf: u_leaf + wargs.rho * (t_leaf - z_leaf), u, theta_ft, z)
    drift = jnp.sqrt(
        sum(
            jnp.sum((t_leaf - z_leaf) ** 2)
            for t_leaf, z_leaf in zip(jax.tree.leaves(theta_ft), jax.tree.leaves(z), strict=True)
        )
    )
    return new_u, drift, _admm.dual_norm(new_u)


# === config assembly ========================================================


def build_config(args: CliArgs, task_strings: tuple[str, ...]) -> _config.TrainConfig:
    base = _config.get_config(args.config_name)
    data = dataclasses.replace(base.data, task_names_keep=task_strings)

    # Load norm stats from theta_pre's OWN checkpoint assets, so the finetune normalizes
    # actions exactly as the pretrained model did -- the drift penalty compares weights
    # across the same normalized action space. pretrained_path is <step>/params, so the
    # baked assets are at <step>/assets/<asset_id>/norm_stats.json.
    if args.pretrained_path:
        ckpt_assets = pathlib.Path(args.pretrained_path).parent / "assets"
        if ckpt_assets.is_dir():
            data = dataclasses.replace(data, assets=_config.AssetsConfig(assets_dir=str(ckpt_assets)))
            logging.info(f"[config] loading norm stats from pretrained checkpoint assets: {ckpt_assets}")
        else:
            logging.warning(
                f"[config] no assets/ next to --pretrained-path ({ckpt_assets}); norm stats will load from "
                f"the config assets_dirs instead -- make sure they are theta_pre's stats."
            )

    updates: dict[str, Any] = {
        "name": "pi05_icon_arm_taco",
        "exp_name": args.exp_name,
        "data": data,
        "overwrite": args.overwrite,
        "resume": args.resume,
        "wandb_enabled": args.wandb_enabled,
    }
    if not args.pretrained_path:
        raise SystemExit(f"--pretrained-path is required in {args.mode} mode")
    updates["weight_loader"] = _weight_loaders.CheckpointWeightLoader(args.pretrained_path)
    if args.lr is not None:
        updates["lr_schedule"] = dataclasses.replace(base.lr_schedule, peak_lr=args.lr, decay_lr=args.lr)
    for field_name in (
        "num_train_steps",
        "batch_size",
        "seed",
        "fsdp_devices",
        "save_interval",
        "keep_period",
        "log_interval",
    ):
        v = getattr(args, field_name)
        if v is not None:
            updates[field_name] = v
    return dataclasses.replace(base, **updates)


def build_task_loader(base_config: _config.TrainConfig, task_strings: tuple[str, ...], data_sharding):
    """A shuffled data loader restricted to `task_strings` (for Fisher estimation)."""
    cfg = dataclasses.replace(base_config, data=dataclasses.replace(base_config.data, task_names_keep=task_strings))
    return _data_loader.create_data_loader(cfg, sharding=data_sharding, shuffle=True)


# === main ===================================================================


def _write_hparams(args: CliArgs, config: _config.TrainConfig, finetune_names, old_names) -> None:
    sched = config.lr_schedule
    hp = {
        "exp_name": config.exp_name,
        "mode": args.mode,
        "script": pathlib.Path(__file__).name,
        "cli_args": dataclasses.asdict(args),
        "resolved": {
            "config_name": args.config_name,
            "subset": args.wtaco.subset,
            "finetune_tasks": list(finetune_names),
            # Resolved Omega_old set (pretrain UNION --old-tasks); the raw CLI flags alone
            # don't determine it, so record it for checkpoint provenance.
            "omega_old_tasks": list(old_names),
            "num_omega_old_tasks": len(old_names),
            "num_train_steps": config.num_train_steps,
            "batch_size": config.batch_size,
            "lr_peak": getattr(sched, "peak_lr", None),
            "lr_decay": getattr(sched, "decay_lr", None),
            "fsdp_devices": config.fsdp_devices,
            "seed": config.seed,
            "ema_decay": config.ema_decay,
            "repo_id": config.data.repo_id,
            "pretrained_path": args.pretrained_path,
            "checkpoint_dir": str(config.checkpoint_dir),
        },
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    p = pathlib.Path(config.checkpoint_dir) / "hparams.json"
    p.write_text(json.dumps(hp, indent=2, default=str))
    logging.info(f"Wrote hyperparameters -> {p}")


def main(args: CliArgs):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"Mode: {args.mode} | WTaco args: {args.wtaco}")

    # Finetune tasks: this stage's NEW task(s) -> training data + Omega_new.
    finetune_names, task_strings = resolve_task_strings(args.finetune_tasks, task_registry.FINETUNE)
    # Omega_old set = base pretrain tasks UNION --old-tasks (tasks learned in earlier
    # stages). Everything the model is supposed to already know. Dedup, preserve order.
    base_names, _ = resolve_task_strings(args.pretrain_tasks, task_registry.PRETRAIN)
    carried_names = [n.strip() for n in args.old_tasks.split(",") if n.strip()] if args.old_tasks else []
    old_names: list[str] = list(dict.fromkeys([*base_names, *carried_names]))
    old_strings = tuple(task_registry.get(n).instruction for n in old_names)

    # Guard: Omega_old must not include a task being learned this stage, or the importance
    # gate would be estimated on the very task it is meant to let move.
    overlap = sorted(set(old_names) & set(finetune_names))
    if is_w := (args.mode == "weighted_taco"):
        if overlap:
            raise SystemExit(
                f"Omega_old set overlaps the finetune tasks on {overlap} -- Omega_old would be estimated on "
                f"the task being learned. Drop these from --old-tasks (or --pretrain-tasks)."
            )
        carried_extra = [n for n in carried_names if n not in base_names]
        logging.info(
            f"[{args.mode}] finetune tasks: {finetune_names}\n"
            f"[{args.mode}] Omega_old over {len(old_names)} tasks "
            f"= {len(base_names)} pretrain + {len(carried_extra)} carried-over ({carried_extra}): {old_names}"
        )

    config = build_config(args, task_strings)

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must divide #devices {jax.device_count()}.")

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
    _write_hparams(args, config, finetune_names, old_names)

    if config.wandb_enabled:
        wandb.init(
            name=config.exp_name,
            project=config.project_name,
            config={**dataclasses.asdict(config), "mode": args.mode, "wtaco": dataclasses.asdict(args.wtaco)},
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

    # Penalty/Fisher subset: None => QKV einsum kernels (back-compat); else the chosen group.
    subset_filter = None if args.wtaco.subset == "qkv" else _group_filter(args.wtaco.subset)

    # ---- weighted-TACO setup: theta_pre, Fisher Omega_old/Omega_new, initial z, dual u ----
    # FSDP-shard theta_pre/z/u (and Omega via sharded grads) like the params subset -- with
    # subset=all, replicating five full-size trees per GPU OOMs. fsdp_sharding is a
    # deterministic function of leaf shape, so theta, z, u and Omega stay co-sharded.
    theta_pre_raw = make_qkv_reference(state, args.wtaco, subset_filter)
    consensus_sharding = sharding.fsdp_sharding(theta_pre_raw, mesh, log=False)
    theta_pre = jax.device_put(theta_pre_raw, consensus_sharding)

    step_fn = jax.jit(
        functools.partial(train_step, config, args.wtaco, subset_filter, state_sharding.params),
        in_shardings=(
            replicated_sharding,
            state_sharding,
            data_sharding,
            consensus_sharding,
            consensus_sharding,
            replicated_sharding,
        ),
        out_shardings=(state_sharding, replicated_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    omega_old = omega_new = None
    fisher_step = (
        make_fisher_step(config, args.wtaco, subset_filter, out_shardings=consensus_sharding) if is_w else None
    )
    new_loader_iter = None
    weighted_z_fn = dual_step_fn = None
    if not is_w:
        # Inert defaults for bc_finetune. Allocate z/u already sharded (out_shardings under
        # jit) -- a plain jnp.copy/zeros_like can materialize each full leaf on one device
        # first, which OOMs with subset=all.
        _init_zu = jax.jit(
            lambda t: (jax.tree.map(jnp.copy, t), jax.tree.map(jnp.zeros_like, t)),
            out_shardings=(consensus_sharding, consensus_sharding),
        )
        z, u = _init_zu(theta_pre)
    else:
        logging.info(
            f"[wtaco] estimating Omega_old at theta_pre over {len(old_strings)} old task(s) "
            f"({args.wtaco.fisher_batches} batches, pooled loader)..."
        )
        old_iter = iter(build_task_loader(config, old_strings, data_sharding))
        omega_old = compute_fisher(fisher_step, fisher_rng, state, old_iter, args.wtaco.fisher_batches, mesh)
        logging.info("[wtaco] estimating initial Omega_new over the finetune tasks...")
        new_loader_iter = iter(build_task_loader(config, task_strings, data_sharding))
        omega_new = compute_fisher(fisher_step, fisher_rng, state, new_loader_iter, args.wtaco.fisher_batches, mesh)
        # JIT the z recompute and dual update: eagerly, the unfused tree_maps materialize
        # several full-size intermediate trees at once -- under jit they fuse into a single
        # sharded output allocation.
        weighted_z_fn = jax.jit(
            functools.partial(weighted_z, beta=args.wtaco.beta, eps=args.wtaco.eps),
            in_shardings=(consensus_sharding,) * 4,
            out_shardings=consensus_sharding,
        )
        dual_step_fn = jax.jit(
            functools.partial(dual_step, args.wtaco),
            in_shardings=(consensus_sharding,) * 3,
            out_shardings=(consensus_sharding, replicated_sharding, replicated_sharding),
        )
        theta_ft = _admm.qkv_subset(state.params, args.wtaco.qk_only, full_qkv=True, subset_filter=subset_filter)
        z = weighted_z_fn(theta_pre, theta_ft, omega_old, omega_new)
        u = jax.jit(lambda t: jax.tree.map(jnp.zeros_like, t), out_shardings=consensus_sharding)(z)
        n_p = sum(int(np.prod(jnp.asarray(v).shape)) for v in jax.tree.leaves(z)) / 1e6
        logging.info(
            f"[wtaco] penalizing {n_p:.1f}M params (subset={args.wtaco.subset}); rho={args.wtaco.rho}, "
            f"beta={args.wtaco.beta}, dual_period={args.wtaco.dual_period}, fisher_refresh={args.wtaco.fisher_refresh}"
        )

    start_step = int(state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps, dynamic_ncols=True
    )
    metrics_path = pathlib.Path(config.checkpoint_dir) / "train_metrics.jsonl"
    metrics_file = open(metrics_path, "a")  # noqa: SIM115 -- long-lived across the loop, closed below
    logging.info(f"Logging training metrics to: {metrics_path}")

    infos: list[dict[str, Any]] = []
    drift = dual_norm = 0.0
    for step in pbar:
        with sharding.set_mesh(mesh):
            rho_scale = jnp.float32(1.0 if (is_w and step >= args.wtaco.warmup_steps) else 0.0)
            rng_step = jax.random.fold_in(train_rng, state.step)
            state, task_loss, total_loss, gnorm = step_fn(rng_step, state, batch, u, z, rho_scale)

        if is_w:
            # refresh Omega_new on the live model every fisher_refresh steps
            if args.wtaco.fisher_refresh > 0 and (step + 1) % args.wtaco.fisher_refresh == 0:
                # Free the stale Omega_new (and z, iff the dual block below rebuilds it this
                # same step) BEFORE the Fisher backward: its temp arena fits at init but not
                # mid-training with every tree resident (OOM at the first refresh otherwise).
                omega_new = None
                if (step + 1) % args.wtaco.dual_period == 0:
                    z = None
                omega_new = compute_fisher(
                    fisher_step,
                    jax.random.fold_in(fisher_rng, step + 1),
                    state,
                    new_loader_iter,
                    args.wtaco.fisher_batches,
                    mesh,
                )
            # recompute the weighted consensus z from live theta_ft, then dual update u
            if (step + 1) % args.wtaco.dual_period == 0:
                with sharding.set_mesh(mesh):
                    theta_ft = _admm.qkv_subset(
                        state.params, args.wtaco.qk_only, full_qkv=True, subset_filter=subset_filter
                    )
                    z = weighted_z_fn(theta_pre, theta_ft, omega_old, omega_new)
                    u, drift, dual_norm = dual_step_fn(theta_ft, u, z)

        info = jax.device_get(
            {
                "task_loss": task_loss,
                "total_loss": total_loss,
                "grad_norm": gnorm,
                "rho_scale": rho_scale,
                "drift": drift,
                "dual_norm": dual_norm,
            }
        )
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = {k: float(np.mean([d[k] for d in infos])) for k in infos[0]}
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            metrics_file.write(json.dumps({"step": int(step), **reduced}) + "\n")
            metrics_file.flush()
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
