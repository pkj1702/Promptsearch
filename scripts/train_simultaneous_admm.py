"""Simultaneous consensus-ADMM fine-tuning of pi0.5 with two LoRA banks.

Two LoRA banks (A, B) share a frozen PaliGemma + action-expert base and are
trained on disjoint LIBERO task subsets (spatial vs object by default). The
full LoRA set of each bank is updated by AdamW on its own task loss; a
consensus-ADMM penalty applied only to the QKV-LoRA subset pulls the two
banks toward a shared z.

Usage:
    uv run scripts/train_simultaneous_admm.py pi05_libero_simul_admm \\
        --exp-name=simul_admm_v1 \\
        --num-train-steps=30000

ADMM-specific flags (all optional):
    --rho 0.02
    --admm-start-loss 0.15
    --qk-only
    --task-filter-a LIBERO_SPATIAL
    --task-filter-b LIBERO_OBJECT
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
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


@dataclasses.dataclass(frozen=True)
class ADMMArgs:
    """ADMM-specific hyperparameters."""

    rho: float = 0.02
    admm_start_loss: float = 0.15
    loss_ema_decay: float = 0.99
    qk_only: bool = True
    # Regex over LeRobot task strings in physical-intelligence/libero.
    # Spatial = the 10 "pick up the black bowl ... place it on the plate" tasks.
    # Object  = the 10 "pick up ... and place it in the basket" tasks.
    task_filter_a: str = r"pick up the black bowl.*place it on the plate"
    task_filter_b: str = r"pick up .* and place it in the basket"


@dataclasses.dataclass(frozen=True)
class CliArgs:
    """Top-level CLI: picks a base TrainConfig by name, overrides a few key fields,
    and adds ADMM hyperparameters."""

    config_name: str
    exp_name: str

    # Common TrainConfig overrides.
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


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, tx: optax.GradientTransformation
) -> tuple[training_utils.TrainState, Any]:
    """Build one TrainState for a single LoRA bank. Mirrors scripts/train.py.init_train_state.
    The optimizer (tx) is built once outside and shared across banks so the resulting TrainStates
    have identical pytree metadata — required for reusing a single JIT'd step across both banks."""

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
    """Forward + backward + Adam update for ONE LoRA bank. Designed to be JIT'd alone
    so that XLA never holds two model graphs in memory simultaneously."""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    obs, actions = batch

    def loss_fn(m: _model.BaseModel, rng_: at.KeyArrayLike, obs_, act_):
        task_loss = jnp.mean(m.compute_loss(rng_, obs_, act_, train=True))
        params = nnx.state(m)
        penalty = _admm.penalty(params, u, z, rho, qk_only)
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
    """Update z, u_a, u_b, rho_scale, and the loss EMAs. Cheap; runs after both banks have stepped."""
    new_ema_a = loss_ema_decay * loss_ema_a + (1.0 - loss_ema_decay) * task_loss_a
    new_ema_b = loss_ema_decay * loss_ema_b + (1.0 - loss_ema_decay) * task_loss_b
    both_below = jnp.logical_and(new_ema_a < admm_start_loss, new_ema_b < admm_start_loss)
    new_rho_scale = jnp.maximum(admm_state.rho_scale, both_below.astype(jnp.float32))

    new_z = _admm.consensus_update(state_a.params, state_b.params, qk_only)
    new_u_a = _admm.dual_update(admm_state.u_a, state_a.params, new_z, rho, qk_only)
    new_u_b = _admm.dual_update(admm_state.u_b, state_b.params, new_z, rho, qk_only)

    res_a = _admm.residual_norm(state_a.params, new_z, qk_only)
    res_b = _admm.residual_norm(state_b.params, new_z, qk_only)

    du_norm_a = _admm.dual_norm(new_u_a)
    du_norm_b = _admm.dual_norm(new_u_b)
    du_max_a = _admm.dual_max(new_u_a)
    du_max_b = _admm.dual_max(new_u_b)

    new_admm = _admm.ADMMState(z=new_z, u_a=new_u_a, u_b=new_u_b, rho_scale=new_rho_scale)
    return new_admm, new_ema_a, new_ema_b, res_a, res_b, du_norm_a, du_norm_b, du_max_a, du_max_b


def _make_data_loader(base: _config.TrainConfig, task_filter: str, sharding_spec, seed: int):
    """Clone the base config with a per-bank task filter and build a data loader."""
    data_factory = dataclasses.replace(base.data, task_name_filter=task_filter)
    cfg = dataclasses.replace(base, data=data_factory, seed=seed)
    return _data_loader.create_data_loader(cfg, sharding=sharding_spec, shuffle=True)


def main(config: _config.TrainConfig, admm_args: ADMMArgs):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"ADMM args: {admm_args}")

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

    # Two checkpoint dirs: <checkpoint_base>/<name>/<exp_name>_{A,B}.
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
            config={**dataclasses.asdict(config), "admm": dataclasses.asdict(admm_args)},
            project=config.project_name,
        )
    else:
        wandb.init(mode="disabled")

    loader_a = _make_data_loader(cfg_a, admm_args.task_filter_a, data_sharding, cfg_a.seed)
    loader_b = _make_data_loader(cfg_b, admm_args.task_filter_b, data_sharding, cfg_b.seed)
    iter_a, iter_b = iter(loader_a), iter(loader_b)
    batch_a, batch_b = next(iter_a), next(iter_b)
    logging.info(f"Initialized data loader A (filter={admm_args.task_filter_a!r}):\n{training_utils.array_tree_to_info(batch_a)}")
    logging.info(f"Initialized data loader B (filter={admm_args.task_filter_b!r}):\n{training_utils.array_tree_to_info(batch_b)}")

    # Single optimizer shared across both banks so their TrainStates have identical pytree
    # metadata (otherwise JIT'd bank_step compiled on state_a is incompatible with state_b).
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)
    state_a, state_a_sharding = init_train_state(cfg_a, init_rng_a, mesh, tx)
    state_b, state_b_sharding = init_train_state(cfg_b, init_rng_b, mesh, tx)
    jax.block_until_ready((state_a, state_b))
    logging.info(f"Initialized train state A:\n{training_utils.array_tree_to_info(state_a.params)}")

    if resuming:
        state_a = _checkpoints.restore_state(mngr_a, state_a, loader_a)
        state_b = _checkpoints.restore_state(mngr_b, state_b, loader_b)

    # ADMM state: z, u_a, u_b, rho_scale — lives in device memory, replicated.
    admm_state = _admm.init_state(state_a.params, admm_args.qk_only)
    # Initialize loss EMAs above the activation threshold so ADMM only activates once
    # both task losses have genuinely fallen below admm_start_loss.
    ema_init = jnp.float32(max(10.0, 10.0 * admm_args.admm_start_loss))
    loss_ema_a = ema_init
    loss_ema_b = ema_init

    # Per-bank step is JIT'd separately so XLA only ever holds one model's compute graph
    # in memory at a time. The cheap consensus update is a third tiny JIT.
    bank_step = jax.jit(
        functools.partial(single_bank_step, config, admm_args.qk_only, admm_args.rho),
        in_shardings=(
            replicated_sharding,  # rng
            state_a_sharding,     # used for both A and B (same shape)
            data_sharding,        # batch
            replicated_sharding,  # u
            replicated_sharding,  # z
            replicated_sharding,  # rho_scale
        ),
        out_shardings=(state_a_sharding, replicated_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1,),  # donate the train state
    )

    consensus_step = jax.jit(
        functools.partial(
            admm_consensus_step,
            admm_args.qk_only, admm_args.rho, admm_args.admm_start_loss, admm_args.loss_ema_decay,
        ),
        in_shardings=(
            state_a_sharding, state_b_sharding,
            replicated_sharding, replicated_sharding, replicated_sharding,
            replicated_sharding, replicated_sharding,
        ),
        out_shardings=(replicated_sharding, replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding,
                       replicated_sharding, replicated_sharding),
        donate_argnums=(2,),  # donate admm_state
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

        # Pull info to host immediately. If we hold JAX-array references in `infos`,
        # they go stale once admm_state is donated by the next consensus_step call.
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
            # Snapshot dual variable distributions at log boundaries (one host-pull
            # per log_interval, not per step). Concatenate flattened leaves into a
            # single 1-D array so wandb renders one histogram per bank.
            u_a_flat, u_b_flat = jax.device_get((
                jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(admm_state.u_a)]),
                jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(admm_state.u_b)]),
            ))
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
