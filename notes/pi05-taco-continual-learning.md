---
name: pi05-taco-continual-learning
description: "The pi0.5 TACO continual-learning experiment — goal, the config + scripts, and phase status"
metadata: 
  node_type: memory
  type: project
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

User (robotics researcher) is running a **continual-learning** study: pretrain pi0.5 on a
subset of LIBERO tasks, then finetune on disjoint held-out tasks while a one-sided
"TACO" QKV drift penalty limits forgetting. It's the pi0.5/openpi port of their
LeRobot `scripts/train_smolvla_holdout_taco.py` (3 modes: pretrain / bc_finetune /
taco_finetune).

Built (2026-06-04): config `pi05_libero_taco` in `src/openpi/training/config.py`
(mirrors `pi05_libero_simul_admm_full`: full pi0.5, all params trainable, batch 16,
`./assets/pi05_libero_low_mem_finetune` norm-stats, `pi05_base` weight loader). Script
`scripts/train_pi05_taco.py` (single model; modes pretrain/bc_finetune/taco_finetune).
Uses [[taco-is-one-sided-admm]]; split via [[libero40-dataset-layout]] and the
[[openpi-libero-eval-flow]] split module. Default split: 8/suite, seed 7 → 32 pretrain
/ 8 holdout. TACO defaults ρ=0.02, dual_period=1.

Design choices: JAX/nnx (not PyTorch), N-per-suite seeded split, train ALL params but
penalize only QKV, TACO anchor = stage-1 ckpt (default) OR pi05_base (`--taco.anchor-path`).
Added this session: `--lr` flag (rewrites CosineDecaySchedule peak_lr=decay_lr); JAX
compile-cache honors `$JAX_COMPILATION_CACHE_DIR`. **Bug fixed**: `make_qkv_reference`
returned QKV views that ALIAS `state.params`, which `step_fn` donates → JAX
"buffer previously donated" crash on the first step; fixed with `jax.tree.map(jnp.copy, z)`.
Logging: console `Step N:` lines + always-on `train_metrics.jsonl` in the ckpt dir +
wandb (now defaults OFF) + end-of-run plots.

**Phase status (2026-06-11)** — numbers in [[pi05-libero-eval-results]]:
- Pretrain (32/40, pi05_base init, lr 1e-5, 4-GPU data-parallel, global batch 16) — ran,
  STOPPED at step 15k (kept ckpts 5k/10k/15k on /data). 15k used as θ_pre.
- bc_finetune & taco_finetune on the 8 holdout tasks (init from the 15k θ_pre) — user
  ran these; TACO ρ=0.02 ckpt at step 9999 evaluated. A `pi05_taco_task3_*` single-task
  run also exists.
All checkpoints + eval outputs live on /data, not root — see [[project-data-paths-root-disk]].
