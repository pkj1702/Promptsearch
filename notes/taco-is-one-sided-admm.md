---
name: taco-is-one-sided-admm
description: TACO penalty = the existing ADMM module run single-bank with z frozen to theta_pre
metadata: 
  node_type: memory
  type: reference
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

"TACO" (the one-sided drift penalty) is NOT new math — it reuses
`src/openpi/training/admm.py` exactly, just single-bank with `z` **frozen** to the
pretrained reference θ_pre instead of the moving two-bank consensus
`z = (θ_A + θ_B)/2`.

Penalty: `u·(θ−z) + (ρ/2)‖θ−z‖²` over the QKV subset → `_admm.penalty(params, u, z, rho, qk_only, full_qkv=True)`.
Dual update: `u ← u + ρ(θ−z)` → `_admm.dual_update(u, params, z, rho, qk_only, full_qkv=True)`.
Diagnostics: `_admm.residual_norm` (= ‖θ−θ_pre‖ drift), `dual_norm`, `dual_max`.

`full_qkv=True` targets the raw QKV einsum kernels (`qkv_einsum|q_einsum|kv_einsum`)
directly — for full (non-LoRA) finetuning where all params are trainable. `full_qkv=False`
targets QKV-LoRA adapters instead. `qk_only=True` drops the fused K+V projection.
The full_qkv=True path is already proven by `scripts/train_simultaneous_admm_fullqkv.py`.

The existing two-bank consensus driver is `scripts/train_simultaneous_admm.py` (+
`_fullqkv.py`). The one-sided TACO driver is `scripts/train_pi05_taco.py`
(see [[pi05-taco-continual-learning]]). In the TACO script `z` is captured once at
finetune init = `qkv_subset(state.params)` (the loaded θ_pre), and penalty activation
is gated by a passed-in `rho_scale` scalar (0 for pretrain/bc modes, 1 for active TACO).
