"""Simultaneous consensus-ADMM full-QKV fine-tuning of pi0.5.

Same choreography as scripts/train_simultaneous_admm.py, but the two banks (A, B)
are full (non-LoRA) pi0.5 models with only the QKV einsum kernels exposed as
trainable. The consensus penalty operates directly on the QKV kernels rather than
on LoRA adapters.

Data split: each bank trains on disjoint task variants spanning all four LIBERO
suites (Long, Goal, Object, Spatial). For `physical-intelligence/libero` (40
tasks total, 10 per suite), Bank A gets the first 5 tasks of each suite (20
tasks total) and Bank B gets the second 5 (20 tasks total). Mapping is by task
id range, see _LIBERO_BENCHMARK_RANGES.

Usage:
    uv run scripts/train_simultaneous_admm_fullqkv.py \\
        --args.config-name pi05_libero_simul_admm_fullqkv \\
        --args.exp-name fullqkv_admm_v1 \\
        --args.num-train-steps 30000

ADMM-specific flags (all optional):
    --args.admm.rho 0.02
    --args.admm.admm-start-loss 0.15
    --args.admm.qk-only
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import platform
from typing import Any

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
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.admm as _admm
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


# Hardcoded for this script: ADMM consensus operates on the underlying QKV einsum
# kernels (no LoRA). The corresponding TrainConfig must expose those kernels as
# trainable via its freeze_filter.
_FULL_QKV = True


@dataclasses.dataclass(frozen=True)
class ADMMArgs:
    """ADMM-specific hyperparameters."""

    rho: float = 0.02
    admm_start_loss: float = 0.15
    loss_ema_decay: float = 0.99
    # If True, consensus acts on Q only (kv_einsum is fused K+V, so excluding it
    # drops both K and V). Default False = full Q + K + V consensus.
    qk_only: bool = False
    # If True (default), bank A and B train on disjoint halves of each LIBERO suite.
    # If False, both banks train on the full 40-task dataset (only seed differs).
    split_data: bool = True


# Bucketing for `physical-intelligence/libero` (40 tasks, IDs grouped by suite).
# Bank A gets the first half of each bucket, Bank B gets the second half.
_LIBERO_BENCHMARK_RANGES: dict[str, range] = {
    "long":    range(0, 10),
    "goal":    range(10, 20),
    "object":  range(20, 30),
    "spatial": range(30, 40),
}


def _split_libero_tasks_per_benchmark(dataset_meta) -> tuple[list[str], list[str]]:
    """Return (bank_A_task_names, bank_B_task_names): first/second half of each benchmark suite."""
    a, b = [], []
    for name, ids in _LIBERO_BENCHMARK_RANGES.items():
        tasks = [dataset_meta.tasks[i] for i in ids if i in dataset_meta.tasks]
        mid = len(tasks) // 2
        a.extend(tasks[:mid])
        b.extend(tasks[mid:])
        logging.info(f"  {name}: {len(tasks)} tasks → A={len(tasks[:mid])}, B={len(tasks[mid:])}")
    return a, b


@dataclasses.dataclass(frozen=True)
class CliArgs:
    config_name: str
    exp_name: str

    num_train_steps: int | None = None
    batch_size: int | None = None
    seed: int | None = None
    fsdp_devices: int | None = None
    save_interval: int | None = None
    log_interval: int | None = None
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = True
    checkpoint_base_dir: str | None = None

    admm: ADMMArgs = dataclasses.field(default_factory=ADMMArgs)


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


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, tx: optax.GradientTransformation
) -> tuple[training_utils.TrainState, Any]:
    """Build one TrainState for a single bank. Mirrors scripts/train.py.init_train_state."""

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


def single_bank_step(
    config: _config.TrainConfig,
    qk_only: bool,
    rho: float,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
    u: Any,
    z: Any,
    rho_scale: jnp.ndarray,
) -> tuple[training_utils.TrainState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Forward + backward + Adam update for ONE bank, with the consensus penalty
    contributing gradient only to the QKV einsum kernels."""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    obs, actions = batch

    def loss_fn(m: _model.BaseModel, rng_: at.KeyArrayLike, obs_, act_):
        task_loss = jnp.mean(m.compute_loss(rng_, obs_, act_, train=True))
        params = nnx.state(m)
        penalty = _admm.penalty(params, u, z, rho, qk_only, full_qkv=_FULL_QKV)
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
    return new_state, task_loss, total_loss, gnorm


def admm_consensus_step(
    qk_only: bool,
    rho: float,
    admm_start_loss: float,
    loss_ema_decay: float,
    state_a: training_utils.TrainState,
    state_b: training_utils.TrainState,
    admm_state: _admm.ADMMState,
    loss_ema_a: jnp.ndarray,
    loss_ema_b: jnp.ndarray,
    task_loss_a: jnp.ndarray,
    task_loss_b: jnp.ndarray,
) -> tuple[
    _admm.ADMMState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
    jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
]:
    new_ema_a = loss_ema_decay * loss_ema_a + (1.0 - loss_ema_decay) * task_loss_a
    new_ema_b = loss_ema_decay * loss_ema_b + (1.0 - loss_ema_decay) * task_loss_b
    both_below = jnp.logical_and(new_ema_a < admm_start_loss, new_ema_b < admm_start_loss)
    new_rho_scale = jnp.maximum(admm_state.rho_scale, both_below.astype(jnp.float32))

    new_z = _admm.consensus_update(state_a.params, state_b.params, qk_only, full_qkv=_FULL_QKV)
    new_u_a = _admm.dual_update(admm_state.u_a, state_a.params, new_z, rho, qk_only, full_qkv=_FULL_QKV)
    new_u_b = _admm.dual_update(admm_state.u_b, state_b.params, new_z, rho, qk_only, full_qkv=_FULL_QKV)

    res_a = _admm.residual_norm(state_a.params, new_z, qk_only, full_qkv=_FULL_QKV)
    res_b = _admm.residual_norm(state_b.params, new_z, qk_only, full_qkv=_FULL_QKV)

    du_norm_a = _admm.dual_norm(new_u_a)
    du_norm_b = _admm.dual_norm(new_u_b)
    du_max_a = _admm.dual_max(new_u_a)
    du_max_b = _admm.dual_max(new_u_b)

    new_admm = _admm.ADMMState(z=new_z, u_a=new_u_a, u_b=new_u_b, rho_scale=new_rho_scale)
    return new_admm, new_ema_a, new_ema_b, res_a, res_b, du_norm_a, du_norm_b, du_max_a, du_max_b


def _make_data_loader(base: _config.TrainConfig, task_names_keep: tuple[str, ...] | None, sharding_spec, seed: int):
    data_factory = dataclasses.replace(base.data, task_names_keep=task_names_keep)
    cfg = dataclasses.replace(base, data=data_factory, seed=seed)
    return _data_loader.create_data_loader(cfg, sharding=sharding_spec, shuffle=True)


def main(config: _config.TrainConfig, admm_args: ADMMArgs):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"ADMM args (full_qkv mode): {admm_args}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng_a, init_rng_b = jax.random.split(rng, 3)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    cfg_a = dataclasses.replace(config, exp_name=f"{config.exp_name}_A")
    cfg_b = dataclasses.replace(config, exp_name=f"{config.exp_name}_B", seed=config.seed + 1)
    mngr_a, resuming_a = _checkpoints.initialize_checkpoint_dir(
        cfg_a.checkpoint_dir, keep_period=cfg_a.keep_period, overwrite=cfg_a.overwrite, resume=cfg_a.resume
    )
    mngr_b, resuming_b = _checkpoints.initialize_checkpoint_dir(
        cfg_b.checkpoint_dir, keep_period=cfg_b.keep_period, overwrite=cfg_b.overwrite, resume=cfg_b.resume
    )
    if resuming_a != resuming_b:
        raise RuntimeError("One checkpoint dir has checkpoints and the other does not; resume state mismatch.")
    resuming = resuming_a

    if config.wandb_enabled:
        wandb.init(
            name=config.exp_name,
            config={**dataclasses.asdict(config), "admm": dataclasses.asdict(admm_args), "mode": "full_qkv"},
            project=config.project_name,
        )
    else:
        wandb.init(mode="disabled")

    metrics_path = epath.Path(cfg_a.checkpoint_dir).parent / f"{config.exp_name}_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if admm_args.split_data:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
        dataset_meta = LeRobotDatasetMetadata(cfg_a.data.repo_id)
        logging.info(f"Splitting LIBERO tasks 50/50 per benchmark suite (total tasks={len(dataset_meta.tasks)}):")
        tasks_a, tasks_b = _split_libero_tasks_per_benchmark(dataset_meta)
        logging.info(f"  Bank A: {len(tasks_a)} tasks; Bank B: {len(tasks_b)} tasks")
        keep_a, keep_b = tuple(tasks_a), tuple(tasks_b)
        info_a, info_b = f"{len(tasks_a)} tasks", f"{len(tasks_b)} tasks"
    else:
        logging.info("split_data=False: both banks train on the full dataset (only seed differs).")
        keep_a, keep_b = None, None
        info_a, info_b = "all tasks", "all tasks"

    loader_a = _make_data_loader(cfg_a, keep_a, data_sharding, cfg_a.seed)
    loader_b = _make_data_loader(cfg_b, keep_b, data_sharding, cfg_b.seed)
    iter_a, iter_b = iter(loader_a), iter(loader_b)
    batch_a, batch_b = next(iter_a), next(iter_b)
    logging.info(f"Initialized data loader A ({info_a}):\n{training_utils.array_tree_to_info(batch_a)}")
    logging.info(f"Initialized data loader B ({info_b}):\n{training_utils.array_tree_to_info(batch_b)}")

    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)
    state_a, state_a_sharding = init_train_state(cfg_a, init_rng_a, mesh, tx)
    state_b, state_b_sharding = init_train_state(cfg_b, init_rng_b, mesh, tx)
    jax.block_until_ready((state_a, state_b))
    logging.info(f"Initialized train state A:\n{training_utils.array_tree_to_info(state_a.params)}")

    if resuming:
        state_a = _checkpoints.restore_state(mngr_a, state_a, loader_a)
        state_b = _checkpoints.restore_state(mngr_b, state_b, loader_b)

    admm_state = _admm.init_state(state_a.params, admm_args.qk_only, full_qkv=_FULL_QKV)
    # Sanity check: there must be at least one QKV leaf for the consensus to act on.
    n_qkv_leaves = len(jax.tree.leaves(admm_state.z))
    if n_qkv_leaves == 0:
        raise RuntimeError(
            "ADMM init found no QKV einsum params in trainable state. "
            "Check that the TrainConfig's freeze_filter exposes qkv_einsum / q_einsum / kv_einsum kernels."
        )
    logging.info(f"ADMM acting on {n_qkv_leaves} full-QKV einsum leaves (qk_only={admm_args.qk_only}).")

    ema_init = jnp.float32(max(10.0, 10.0 * admm_args.admm_start_loss))
    loss_ema_a = ema_init
    loss_ema_b = ema_init

    # rho_scale was constructed as a host scalar (device 0 only). Replicate it
    # across the full mesh so it matches everything else in the consensus step.
    admm_state = dataclasses.replace(
        admm_state, rho_scale=jax.device_put(admm_state.rho_scale, replicated_sharding)
    )

    # ADMM tensors (z, u_a, u_b) inherit FSDP sharding from the source params.
    # Capture the real sharding tree so jit's in/out_shardings match the runtime tensors.
    admm_state_sharding = jax.tree.map(
        lambda x: x.sharding if hasattr(x, "sharding") else replicated_sharding, admm_state
    )

    bank_step = jax.jit(
        functools.partial(single_bank_step, config, admm_args.qk_only, admm_args.rho),
        in_shardings=(
            replicated_sharding,
            state_a_sharding,
            data_sharding,
            admm_state_sharding.u_a,
            admm_state_sharding.z,
            replicated_sharding,
        ),
        out_shardings=(state_a_sharding, replicated_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    consensus_step = jax.jit(
        functools.partial(
            admm_consensus_step,
            admm_args.qk_only, admm_args.rho, admm_args.admm_start_loss, admm_args.loss_ema_decay,
        ),
        in_shardings=(
            state_a_sharding, state_b_sharding,
            admm_state_sharding,
            replicated_sharding, replicated_sharding,
            replicated_sharding, replicated_sharding,
        ),
        out_shardings=(admm_state_sharding,
                       replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding),
        donate_argnums=(2,),
    )

    start_step = int(state_a.step)
    pbar = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps, dynamic_ncols=True)

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            rng_a, rng_b = jax.random.split(jax.random.fold_in(train_rng, state_a.step))
            state_a, task_loss_a, total_loss_a, gnorm_a = bank_step(
                rng_a, state_a, batch_a, admm_state.u_a, admm_state.z, admm_state.rho_scale
            )
            state_b, task_loss_b, total_loss_b, gnorm_b = bank_step(
                rng_b, state_b, batch_b, admm_state.u_b, admm_state.z, admm_state.rho_scale
            )
            (admm_state, loss_ema_a, loss_ema_b, res_a, res_b,
             du_norm_a, du_norm_b, du_max_a, du_max_b) = consensus_step(
                state_a, state_b, admm_state, loss_ema_a, loss_ema_b, task_loss_a, task_loss_b
            )

        info = jax.device_get({
            "task_loss_A": task_loss_a, "task_loss_B": task_loss_b,
            "total_loss_A": total_loss_a, "total_loss_B": total_loss_b,
            "loss_ema_A": loss_ema_a, "loss_ema_B": loss_ema_b,
            "grad_norm_A": gnorm_a, "grad_norm_B": gnorm_b,
            "rho_scale": admm_state.rho_scale,
            "residual_A": res_a, "residual_B": res_b,
            "dual_norm_A": du_norm_a, "dual_norm_B": du_norm_b,
            "dual_max_A": du_max_a, "dual_max_B": du_max_b,
        })
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = {k: float(np.mean([d[k] for d in infos])) for k in infos[0]}
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced.items())
            pbar.write(f"Step {step}: {info_str}")
            u_a_flat, u_b_flat = jax.device_get((
                jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(admm_state.u_a)]),
                jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(admm_state.u_b)]),
            ))
            with metrics_path.open("a") as f:
                f.write(json.dumps({"step": step, **reduced}) + "\n")
            if config.wandb_enabled:
                wandb.log(
                    {
                        **reduced,
                        "dual_hist_A": wandb.Histogram(np.asarray(u_a_flat)),
                        "dual_hist_B": wandb.Histogram(np.asarray(u_b_flat)),
                    },
                    step=step,
                )
            infos = []
        batch_a, batch_b = next(iter_a), next(iter_b)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(mngr_a, state_a, loader_a, step)
            _checkpoints.save_state(mngr_b, state_b, loader_b, step)

    logging.info("Waiting for checkpoint managers to finish")
    mngr_a.wait_until_finished()
    mngr_b.wait_until_finished()


def _run(args: CliArgs) -> None:
    config = _config.get_config(args.config_name)
    updates: dict[str, Any] = {"exp_name": args.exp_name, "overwrite": args.overwrite, "resume": args.resume,
                               "wandb_enabled": args.wandb_enabled}
    for field_name in ("num_train_steps", "batch_size", "seed", "fsdp_devices",
                       "save_interval", "log_interval", "checkpoint_base_dir"):
        v = getattr(args, field_name)
        if v is not None:
            updates[field_name] = v
    config = dataclasses.replace(config, **updates)
    main(config, args.admm)


if __name__ == "__main__":
    tyro.cli(_run)
