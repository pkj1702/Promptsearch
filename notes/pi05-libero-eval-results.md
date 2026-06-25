---
name: pi05-libero-eval-results
description: "LIBERO-40 success rates measured for the pi0.5 TACO continual-learning checkpoints (20 trials/task)"
metadata:
  node_type: memory
  type: project
  originSessionId: 9f2d5a50-de57-4c1f-a4c2-4507255687a3
---

LIBERO-40 eval results, all at **20 trials/task = 800 episodes/checkpoint**, seed-7
split (8/suite → 32 pretrain + 8 holdout). Outputs under `/data/aayushi/libero_eval/<label>/`.
Part of [[pi05-taco-continual-learning]]; eval mechanics in [[openpi-libero-eval-flow]].

- **pi05_libero** (official finetuned asset, gs://openpi-assets/checkpoints/pi05_libero):
  **96.9%** (775/800). Per-suite spatial 98.5 / object 98.5 / goal 97.0 / long 93.5.
  Matches published SOTA → confirms the eval pipeline is correct. pretrain-32 and
  holdout-8 both 96.9% (Δ≈0, as expected since it saw all 40).
- **pi05_base** (zero-shot, served with the official libero norm_stats): **0.0%** (0/800).
  The continual-learning floor — base is a generalist, not LIBERO-finetuned.
- **TACO finetune on the 8 holdout** (ρ=0.02, init from pretrain-15k θ_pre, ckpt step 9999),
  evaluated on all 40: **overall 69.9%** (559/800).
  - HOLDOUT (the 8 tasks it was finetuned on): **91.9%** (147/160) — strong, in-distribution.
  - PRETRAIN (the 32 it was NOT finetuned on): **64.4%** (412/640) — forgetting.
  - Δ(pretrain−holdout) = **−27.5 pp**. Per-suite all-40: spatial 80.5 / goal 71.0 /
    object 67.5 / long 60.5.
  - NOTE: to quantify forgetting properly, compare this 64.4% on the 32 vs. the
    BC-pretrain-15k model's score on the same 32 (that eval was run but its
    pretrain/holdout breakdown was not captured here).

Summaries via `scripts/eval_summary_pi05_holdout.py <run_dir> --split-seed 7` (prints the
pretrain/holdout buckets + Δ). The first crashed TACO all-40 attempt (partial spatial 65 /
object 32) was discarded and re-run clean — those numbers are stale, ignore them.
