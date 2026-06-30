# Autoresearch run — TACO continual-learning HPO

Autonomous loop to satisfy: **pretrain-32 success ≥ 90% AND holdout-8 success ≥ 94%**
on LIBERO-40, by tuning TACO / weighted-TACO hyperparameters. Training iters fixed at 10k.

## Pieces
- `scripts/train_pi05_taco_ar.py`            — AR copy of TACO finetune (editable by the loop)
- `scripts/train_pi05_weighted_taco_ar.py`   — AR copy of weighted/EWC; `--wtaco.subset {qkv|all|vision|language|action_expert|action_proj|action_full|llm_full|attn|mlp|norm}`
- `scripts/ar_trial.sh`                       — ONE iteration: train(10k, GPU 6,7) → eval(all-40) → score
- `scripts/ar_trial.env`                      — per-iteration config the loop WRITES, then runs the bare script
- `/data/aayushi/libero_eval/ar_trials.tsv`  — append-only results ledger (the "memory")

## Objective scalar
`score = min(pretrain% − 90, holdout% − 94)`  → higher better; **success when ≥ 0**.
`ar_trial.sh` prints `SCORE=...` and `OBJECTIVE_MET=YES/NO`, and appends a TSV row.

## Fixed constraints (do not change)
- GPUs **6,7 only** (train uses both; eval uses GPU 6). Set in `ar_trial.sh`.
- Eval policy server **PORT=8006** (NOT 8000/8001 — those are reserved for manual evals).
- Steps fixed at **10000**.
- Plain TACO always uses **moving-target consensus: `consensus_period=10`, `dual_period=20`**
  (baked into `ar_trial.sh` as `METHOD_FIXED`). Do NOT sweep these or add them to `EXTRA_FLAGS`
  (tyro errors on duplicate flags).
- Training is **always full** (`--trainable-group=None`, never set). Only the penalty subset varies.

## How the loop runs one iteration (permission-friendly)
1. Write `scripts/ar_trial.env`, e.g.:
   ```
   METHOD=taco
   RHO=0.02
   LR=1e-5
   EXTRA_FLAGS="--taco.dual-period 1 --taco.warmup-steps 1000"
   TRIALS=20
   ```
   (weighted example: `METHOD=weighted_taco` ; `EXTRA_FLAGS="--wtaco.beta 1.0 --wtaco.subset attn"`)
2. `git add -A && git commit -m "experiment: <desc>"`
3. Run `./scripts/ar_trial.sh`  (no leading env vars → matches the allowlist)
4. Read `SCORE`/`OBJECTIVE_MET` + the TSV row. Improved → keep; worse/crashed → `git revert`/skip.
5. Stop when `OBJECTIVE_MET=YES` or after 20 iterations.

## Parameter-subset knob (both methods)
The penalty can act on different parameter subsets — SAME group names for both methods:
- plain TACO: `EXTRA_FLAGS="--taco.penalty-group GROUP"`
- weighted:   `EXTRA_FLAGS="--wtaco.subset GROUP"`
- `GROUP ∈ {qkv(default), all, vision, language, action_expert, action_proj, action_full, llm_full, attn, mlp, norm}`
- Training is **always full** — leave `--trainable-group=None` (do NOT set it). Only the
  PENALTY subset varies, never what is trained.

## Suggested search order
coarse `rho × lr` on **moving-consensus TACO** (cp=10, dp=20 fixed, subset=qkv) →
`warmup_steps` (helps holdout≥94) → **parameter subset** (`--taco.penalty-group`: attn, mlp,
action_full, language, …) → method axis (weighted/EWC `--wtaco.subset`, `--taco.anchor-path`) →
fine-tune best. Use `TRIALS=5` as a cheap gate, `TRIALS=20` to confirm promising configs.

## Launch in tmux (run AFTER GPUs 6,7 are free)
```bash
cd /home/nvidia/aayushi/openpi
tmux new-session -d -s autoresearch
tmux send-keys -t autoresearch 'cd /home/nvidia/aayushi/openpi && claude --permission-mode acceptEdits' Enter
# wait for claude to start, then send the goal (see AR_GOAL.txt), e.g.:
# tmux send-keys -t autoresearch "$(cat scripts/AR_GOAL.txt)" Enter
```
Reattach later with: `tmux attach -t autoresearch`. The session survives disconnect.
Note: scoped allowlist means an unlisted Bash command will PAUSE the loop waiting for
approval — broaden `.claude/settings.local.json` if you hit stalls, or use
`--dangerously-skip-permissions` for fully hands-off (safety hooks stay active either way).
