"""Check that a LoRA-merged checkpoint reproduces the LoRA model's outputs.

Loads the LoRA model (train config with *_lora variants, original params) and the merged model
(same architecture with plain variants, merged params), runs `sample_actions` with identical noise
on a fake observation batch and reports the action difference, plus the compute_loss difference.

Usage (openpi root, pick a free GPU):
    uv run scripts/verify_lora_merge.py --gpu 3 \
        --lora-checkpoint-dir checkpoints/<cfg>/<run>/<step> --merged-checkpoint-dir <...>_merged \
        --config-name <train config name>
"""

from __future__ import annotations

import os
import sys

# GPU guard: JAX preallocates on EVERY visible GPU at backend init. Pin exactly one GPU (default 3)
# and disable preallocation BEFORE jax is imported. Override with --gpu N (parsed here, pre-import).
_gpu = "3"
for _i, _a in enumerate(sys.argv):
    if _a == "--gpu" and _i + 1 < len(sys.argv):
        _gpu = sys.argv[_i + 1]
    elif _a.startswith("--gpu="):
        _gpu = _a.split("=", 1)[1]
if "," in _gpu:
    raise SystemExit("verify_lora_merge: use exactly one GPU (--gpu N)")
os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")

import dataclasses  # noqa: E402
import pathlib  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

import openpi.models.model as _model  # noqa: E402
import openpi.training.config as _config  # noqa: E402


def main(
    lora_checkpoint_dir: str,
    merged_checkpoint_dir: str,
    config_name: str,
    batch_size: int = 2,
    num_steps: int = 10,
    seed: int = 0,
    dtype: str = "bfloat16",
    gpu: str = "3",
    compute_dtype: str | None = None,
) -> None:
    """gpu: the single physical GPU to use (applied before JAX import, see module top)."""
    print("CUDA_VISIBLE_DEVICES =", os.environ["CUDA_VISIBLE_DEVICES"], "| jax devices:", jax.devices())
    train_config = _config.get_config(config_name)
    lora_model_config = train_config.model
    if compute_dtype is not None:
        # activation/compute dtype of the Gemma stacks (default bf16); float32 makes the LoRA-vs-merged
        # comparison free of bf16 rounding so it tests the merge formulas themselves
        lora_model_config = dataclasses.replace(lora_model_config, dtype=compute_dtype)
    print("compute dtype  :", lora_model_config.dtype)
    base_model_config = dataclasses.replace(
        lora_model_config,
        paligemma_variant=lora_model_config.paligemma_variant.replace("_lora", ""),
        action_expert_variant=lora_model_config.action_expert_variant.replace("_lora", ""),
    )
    print("param dtype    :", dtype)
    print("lora variants :", lora_model_config.paligemma_variant, lora_model_config.action_expert_variant)
    print("merged variants:", base_model_config.paligemma_variant, base_model_config.action_expert_variant)

    param_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    lora_params = _model.restore_params(pathlib.Path(lora_checkpoint_dir) / "params", dtype=param_dtype)
    merged_params = _model.restore_params(pathlib.Path(merged_checkpoint_dir) / "params", dtype=param_dtype)
    model_lora = lora_model_config.load(lora_params)
    model_merged = base_model_config.load(merged_params)

    rng = jax.random.key(seed)
    obs = lora_model_config.fake_obs(batch_size)
    actions = lora_model_config.fake_act(batch_size)
    noise = jax.random.normal(rng, (batch_size, lora_model_config.action_horizon, lora_model_config.action_dim))

    a_lora = np.asarray(model_lora.sample_actions(rng, obs, noise=noise, num_steps=num_steps))
    a_merged = np.asarray(model_merged.sample_actions(rng, obs, noise=noise, num_steps=num_steps))
    a_lora2 = np.asarray(model_lora.sample_actions(rng, obs, noise=jax.random.normal(jax.random.key(seed + 1), noise.shape), num_steps=num_steps))
    diff = np.abs(a_lora - a_merged)
    print(f"actions: max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e} | action scale mean|a|={np.abs(a_lora).mean():.3e}")
    print(f"reference: mean|diff| between two LoRA samples with different noise = {np.abs(a_lora - a_lora2).mean():.3e}")
    loss_lora = float(model_lora.compute_loss(rng, obs, actions).mean())
    loss_merged = float(model_merged.compute_loss(rng, obs, actions).mean())
    print(f"compute_loss: lora={loss_lora:.6f} merged={loss_merged:.6f} |diff|={abs(loss_lora - loss_merged):.3e}")
    rel = diff.mean() / (np.abs(a_lora - a_lora2).mean() + 1e-12)
    print("VERDICT:", "OK (merged == lora up to bf16 rounding)" if rel < 0.05 else "MISMATCH - check merge formulas")


if __name__ == "__main__":
    tyro.cli(main)
