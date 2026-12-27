"""Merge openpi LoRA parameters into the base weights and save a LoRA-free checkpoint.

openpi's LoRA (src/openpi/models/lora.py) stores, next to every adapted weight `w`, a pair
`lora_a` / `lora_b` (attention Einsum modules) or `<name>_lora_a` / `<name>_lora_b` (FeedForward).
The PyTorch converter (examples/convert_jax_model_to_pytorch.py) does not know about them, so a
LoRA checkpoint (e.g. the DeLock `gemma_2b_lora` + `gemma_300m_lora` runs) must be merged first:

    W' = W + s * dW

* attention `q_einsum`  ("BTD,NDH->BTNH"): per-head   dW[n] = A[n] @ B[n]
* attention `kv_einsum` ("BSD,2KDH->2BSKH") and `qkv_einsum`: per (2|3, K) slice dW = A @ B
* attention `attn_vec_einsum` ("BTNH,NHD->BTD"): openpi's generic LoRA einsum builds
  "BTNH,NHL->BTL" then "BTL,NLD->BTD", i.e. the head axis of B is *summed*, so
  dW[n] = A[n] @ sum_m B[m]   (NOT the per-head product!)
* feed-forward `gating_einsum` / `linear` (FeedForward._dot): dW = A @ B, and NO scaling factor
  (FeedForward._dot adds (x@A)@B without `scaling_value`).
* s = LoRAConfig.scaling_value = alpha / rank (alpha / sqrt(rank) with rslora) for Einsum modules.

Modules whose name ends with `_1` belong to the action expert (second Gemma config); the others to
the PaliGemma LLM. Base weights keep their stored dtype (bf16); the merge is done in float32.

Usage (openpi root):
    uv run scripts/merge_lora_checkpoint.py --checkpoint-dir checkpoints/<cfg>/<run>/<step> \
        --config-name <train config name> --output-dir checkpoints/<cfg>/<run>/<step>_merged
Verify with scripts/verify_lora_merge.py, then convert with examples/convert_jax_model_to_pytorch.py
using a LoRA-free config of the same architecture (e.g. pi05_libero).
"""

from __future__ import annotations

import os

# The merge is pure numpy, but importing openpi/orbax initialises the JAX backend (orbax calls
# jax.process_index()), and JAX then PREALLOCATES 75% of EVERY visible GPU. Force the CPU backend
# before anything JAX-related is imported so this script can never touch a GPU.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pathlib  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
import tyro  # noqa: E402
from flax import traverse_util  # noqa: E402

import openpi.models.gemma as _gemma  # noqa: E402
import openpi.models.model as _model  # noqa: E402
import openpi.training.config as _config  # noqa: E402

_ATTN_RE = re.compile(r"^(q_einsum|kv_einsum|qkv_einsum|attn_vec_einsum)(_\d+)?$")


def _scales(train_config) -> dict[str, dict[str, float]]:
    """{'': {'attn': s, 'ffn': s}, '_1': {...}} for the LLM (no suffix) and the action expert (_1)."""
    out = {}
    for suffix, variant in (("", train_config.model.paligemma_variant), ("_1", train_config.model.action_expert_variant)):
        lora_configs = _gemma.get_config(variant).lora_configs
        out[suffix] = {k: v.scaling_value for k, v in lora_configs.items()}
    return out


def merge_lora(flat: dict[tuple, np.ndarray], scales: dict[str, dict[str, float]], merged_dtype=None) -> tuple[dict, list[str]]:
    merged = dict(flat)
    log = []
    for key in list(flat):
        leaf = key[-1]
        if leaf == "lora_a":  # attention Einsum module
            mod = key[-2]
            m = _ATTN_RE.match(mod)
            if m is None:
                raise ValueError(f"Unknown LoRA Einsum module {'/'.join(key)}")
            suffix = m.group(2) or ""
            base_key, b_key = key[:-1] + ("w",), key[:-1] + ("lora_b",)
            a, b, w = flat[key], flat[b_key], flat[base_key]
            if m.group(1) == "attn_vec_einsum":
                # "BTNH,NHD->BTD": lora eqns "BTNH,NHL->BTL", "BTL,NLD->BTD" -> B summed over heads
                d_w = np.matmul(a.astype(np.float32), b.astype(np.float32).sum(axis=-3, keepdims=True))
            else:
                d_w = np.matmul(a.astype(np.float32), b.astype(np.float32))
            s = scales[suffix]["attn"]
        elif leaf.endswith("_lora_a"):  # FeedForward (gating_einsum / linear); no scaling in FeedForward._dot
            name = leaf[: -len("_lora_a")]
            mod = key[-2]
            suffix = "_1" if mod.endswith("_1") else ""
            base_key, b_key = key[:-1] + (name,), key[:-1] + (f"{name}_lora_b",)
            a, b, w = flat[key], flat[b_key], flat[base_key]
            d_w = np.matmul(a.astype(np.float32), b.astype(np.float32))
            s = 1.0
        else:
            continue
        if d_w.shape != w.shape:
            raise ValueError(f"shape mismatch for {'/'.join(base_key)}: dW {d_w.shape} vs W {w.shape}")
        merged[base_key] = (w.astype(np.float32) + s * d_w).astype(merged_dtype or w.dtype)
        del merged[key], merged[b_key]
        rel = float(np.linalg.norm(s * d_w) / (np.linalg.norm(w.astype(np.float32)) + 1e-12))
        log.append(f"{'/'.join(base_key)}: s={s:g} |s*dW|/|W|={rel:.3e} dtype={w.dtype}")
    return merged, log


def main(
    checkpoint_dir: str, config_name: str, output_dir: str, overwrite: bool = False, merged_dtype: str | None = None
) -> None:
    """merged_dtype: keep merged weights in this dtype (e.g. float32) instead of the stored one (bf16)."""
    ckpt = pathlib.Path(checkpoint_dir).resolve()
    out = pathlib.Path(output_dir).resolve()
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)
    train_config = _config.get_config(config_name)
    scales = _scales(train_config)
    print("LoRA scales:", scales)

    params = _model.restore_params(ckpt / "params", restore_type=np.ndarray)
    flat = traverse_util.flatten_dict(params)
    n_lora = sum(1 for k in flat if "lora" in k[-1])
    print(f"loaded {len(flat)} leaves, {n_lora} LoRA leaves")
    merged, log = merge_lora(flat, scales, merged_dtype=np.dtype(merged_dtype) if merged_dtype else None)
    print("\n".join(log))
    assert not any("lora" in k[-1] for k in merged), "LoRA leaves left after merge"
    print(f"merged -> {len(merged)} leaves")

    out.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(out / "params", args=ocp.args.PyTreeSave({"params": traverse_util.unflatten_dict(merged)}))
    if (ckpt / "assets").exists():
        shutil.copytree(ckpt / "assets", out / "assets")
    (out / "MERGED_FROM.txt").write_text(f"{ckpt}\nconfig={config_name}\nscales={scales}\n")
    print(f"saved LoRA-merged params to {out}")


if __name__ == "__main__":
    tyro.cli(main)
