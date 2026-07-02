"""Simultaneous consensus ADMM primitives for pi0.5 LoRA fine-tuning.

ADMM operates on the QKV-LoRA subset of two independently-trained LoRA banks (A, B).
The task loss updates the full LoRA set (standard fine-tuning); the consensus penalty
contributes gradient only to the QKV-LoRA subset.

Per-step math (called after θ_A, θ_B have been updated for this step):
    z       = (θ_A_qkv + θ_B_qkv) / 2               # uniform consensus (no Fisher)
    u_X    ← u_X + ρ (θ_X_qkv − z)                   # dual update
    L_X    = task_loss_X + ρ_scale · (u_X · (θ_X_qkv − z) + (ρ/2) ‖θ_X_qkv − z‖²)

ρ_scale is a jnp scalar in {0., 1.} used as a JIT-safe activation gate.
"""

from typing import Any

import flax.nnx as nnx
import flax.struct as struct
import jax
import jax.numpy as jnp

import openpi.shared.nnx_utils as nnx_utils


# Full QKV-LoRA consensus: fused qkv_einsum + split q_einsum + split kv_einsum.
# `fullmatch` is used by PathRegex so the outer `.*` anchors are required.
_QKV_REGEX = r".*(qkv_einsum|q_einsum|kv_einsum).*lora_[ab].*"
# qk_only drops the fused K+V projection, leaving Q-family projections only.
_QK_ONLY_REGEX = r".*(qkv_einsum|q_einsum).*lora_[ab].*"

# Full-finetune (no LoRA) variants: match the underlying QKV einsum kernels directly.
# Used by scripts/train_simultaneous_admm_fullqkv.py with a non-LoRA Pi0Config whose
# trainable_filter exposes only QKV einsum params.
_QKV_FULL_REGEX = r".*(qkv_einsum|q_einsum|kv_einsum).*"
_QK_ONLY_FULL_REGEX = r".*(qkv_einsum|q_einsum).*"


def consensus_filter(qk_only: bool = False, full_qkv: bool = False) -> nnx.filterlib.Filter:
    """nnx filter selecting the QKV param subset used by the consensus penalty.

    full_qkv=False (default) targets the QKV-LoRA adapters; full_qkv=True targets
    the underlying QKV einsum kernels for full (non-LoRA) finetuning.
    """
    if full_qkv:
        regex = _QK_ONLY_FULL_REGEX if qk_only else _QKV_FULL_REGEX
    else:
        regex = _QK_ONLY_REGEX if qk_only else _QKV_REGEX
    return nnx.All(nnx.Param, nnx_utils.PathRegex(regex))


@struct.dataclass
class ADMMState:
    """Consensus state. All three trees are pure-dict pytrees of jnp arrays,
    shape-matched to the QKV-LoRA subset of one LoRA bank."""

    z: Any
    u_a: Any
    u_b: Any
    rho_scale: jnp.ndarray  # float scalar in {0., 1.} — JIT-safe activation gate


def qkv_subset(params: nnx.State, qk_only: bool, full_qkv: bool = False, subset_filter=None) -> Any:
    """Filter params down to the consensus subset and return as a pure pytree of arrays.

    Default subset = the QKV einsum kernels (via consensus_filter). Pass an explicit
    `subset_filter` (any nnx filter) to penalize a different parameter group instead."""
    filt = subset_filter if subset_filter is not None else consensus_filter(qk_only, full_qkv)
    return params.filter(filt).to_pure_dict()


def init_state(params: nnx.State, qk_only: bool, full_qkv: bool = False) -> ADMMState:
    """Initialize z, u_a, u_b as zeros and the activation gate as 0."""
    z = jax.tree.map(jnp.zeros_like, qkv_subset(params, qk_only, full_qkv))
    return ADMMState(
        z=z,
        u_a=jax.tree.map(jnp.zeros_like, z),
        u_b=jax.tree.map(jnp.zeros_like, z),
        rho_scale=jnp.float32(0.0),
    )


def penalty(
    params: nnx.State, u: Any, z: Any, rho: float, qk_only: bool, full_qkv: bool = False, subset_filter=None
) -> jnp.ndarray:
    """Augmented Lagrangian contribution: u · (θ − z) + (ρ/2) ‖θ − z‖² over the consensus subset."""
    theta = qkv_subset(params, qk_only, full_qkv, subset_filter)
    residuals = jax.tree.map(lambda t, z_leaf: t - z_leaf, theta, z)
    linear = sum(
        jnp.sum(u_leaf * r_leaf)
        for u_leaf, r_leaf in zip(jax.tree.leaves(u), jax.tree.leaves(residuals), strict=True)
    )
    quad = 0.5 * rho * sum(jnp.sum(r ** 2) for r in jax.tree.leaves(residuals))
    return linear + quad


def consensus_update(
    params_a: nnx.State, params_b: nnx.State, qk_only: bool, full_qkv: bool = False
) -> Any:
    """Uniform consensus: z = (θ_A + θ_B) / 2."""
    a = qkv_subset(params_a, qk_only, full_qkv)
    b = qkv_subset(params_b, qk_only, full_qkv)
    return jax.tree.map(lambda x, y: 0.5 * (x + y), a, b)


def dual_update(u: Any, params: nnx.State, z: Any, rho: float, qk_only: bool, full_qkv: bool = False,
                subset_filter=None) -> Any:
    """u ← u + ρ (θ − z)."""
    theta = qkv_subset(params, qk_only, full_qkv, subset_filter)
    return jax.tree.map(lambda u_leaf, t_leaf, z_leaf: u_leaf + rho * (t_leaf - z_leaf), u, theta, z)


def residual_norm(params: nnx.State, z: Any, qk_only: bool, full_qkv: bool = False, subset_filter=None) -> jnp.ndarray:
    """‖θ − z‖₂ over the consensus subset (for logging)."""
    theta = qkv_subset(params, qk_only, full_qkv, subset_filter)
    sq = sum(
        jnp.sum((t_leaf - z_leaf) ** 2)
        for t_leaf, z_leaf in zip(jax.tree.leaves(theta), jax.tree.leaves(z), strict=True)
    )
    return jnp.sqrt(sq)


def dual_norm(u: Any) -> jnp.ndarray:
    """‖u‖₂ over the QKV-LoRA subset (for logging)."""
    return jnp.sqrt(sum(jnp.sum(leaf ** 2) for leaf in jax.tree.leaves(u)))


def dual_max(u: Any) -> jnp.ndarray:
    """max |u| over the QKV-LoRA subset (for logging)."""
    return jnp.max(jnp.stack([jnp.max(jnp.abs(leaf)) for leaf in jax.tree.leaves(u)]))
