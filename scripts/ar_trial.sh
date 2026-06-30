#!/usr/bin/env bash
# ============================================================================
# Autoresearch single-trial harness for the TACO continual-learning objective.
#
# ONE iteration = train (10k steps) -> eval (all-40) -> summarize -> score.
# Autoresearch calls this as its mechanical "Verify" step. It varies the
# config (rho, lr, method, and any TACO/WTACO knob) between iterations and
# reads the appended TSV row + the printed SCORE line to decide keep/revert.
#
# OBJECTIVE (single scalar, higher better; success when >= 0):
#     score = min(pretrain% - 90, holdout% - 94)
#   i.e. pretrain-32 success >= 90 AND holdout-8 success >= 94.
#
# GPUs are PINNED to 6,7 (train uses both; eval uses one). Training iters fixed
# at 10k. All I/O on /data (see notes/project-data-paths-root-disk.md).
#
# Usage (everything is env-overridable; the agent sets these per iteration):
#   METHOD=taco RHO=0.02 LR=1e-5 \
#     EXTRA_FLAGS="--taco.dual-period 1 --taco.warmup-steps 1000" \
#     ./scripts/ar_trial.sh
#
#   METHOD=weighted_taco RHO=0.02 LR=1e-5 \
#     EXTRA_FLAGS="--wtaco.beta 1.0 --wtaco.fisher-refresh 1000" \
#     ./scripts/ar_trial.sh
#
# Exit codes: 0 = trial completed (read SCORE); nonzero = train/eval/parse failed
# (treat as crashed iteration -> revert/skip, do NOT count as a worse score).
# ============================================================================
set -uo pipefail

cd /home/nvidia/aayushi/openpi

# Per-iteration config: autoresearch writes scripts/ar_trial.env (METHOD=, RHO=, LR=,
# EXTRA_FLAGS=, TRIALS=, ...) then runs this script with NO leading env vars — so the
# Bash command stays a bare './scripts/ar_trial.sh' that a scoped allowlist can match.
[[ -f scripts/ar_trial.env ]] && source scripts/ar_trial.env

# ---- pinned ----
export CUDA_VISIBLE_DEVICES_TRAIN="6,7"   # both GPUs for data-parallel training
EVAL_GPU_PHYS="6"                         # single GPU for the policy server + eval
STEPS=10000                               # FIXED per the objective

# ---- per-trial config (agent overrides via env) ----
METHOD="${METHOD:-taco}"                  # taco | weighted_taco
RHO="${RHO:-0.02}"
LR="${LR:-1e-5}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"            # any extra --taco.* / --wtaco.* flags, verbatim
SPLIT_SEED="${SPLIT_SEED:-7}"
TRIALS="${TRIALS:-20}"                    # eval trials/task (lower = cheaper/noisier gate)
PORT="${PORT:-8006}"

# ---- thresholds (the objective) ----
PRE_TARGET="${PRE_TARGET:-90}"
HOLD_TARGET="${HOLD_TARGET:-94}"

# ---- paths ----
PRETRAINED="${PRETRAINED:-/data/aayushi/checkpoints/pi05_libero_taco/pi05_bc_pretrain_32of40_seed7_lr1e-5/15000/params}"
CKPT_BASE="${CKPT_BASE:-/data/aayushi/checkpoints/pi05_libero_taco}"
EVAL_ROOT="${OUT_ROOT:-/data/aayushi/libero_eval}"
LOGDIR="${LOGDIR:-/data/aayushi/train_logs}"
RESULTS="${RESULTS:-/data/aayushi/libero_eval/ar_trials.tsv}"

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/data/aayushi/openpi-cache}"
export TMPDIR="${TMPDIR:-/data/aayushi/tmp}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/data/aayushi/jax-cache}"
mkdir -p "$LOGDIR" "$EVAL_ROOT" "$TMPDIR"

# ---- choose train script + penalty-flag namespace by method ----
# METHOD_FIXED = flags ALWAYS applied for this method (not swept). For plain TACO the
# objective uses MOVING-TARGET consensus: consensus_period=10, dual_period=20 — fixed.
# Do NOT also put --taco.consensus-period / --taco.dual-period in EXTRA_FLAGS (tyro errors
# on duplicate flags). Override the defaults via env TACO_FIXED= if ever needed.
case "$METHOD" in
  taco)          TRAIN_SCRIPT="scripts/train_pi05_taco_ar.py";          RHO_FLAG="--taco.rho"
                 METHOD_FIXED="${TACO_FIXED:---taco.consensus-period 10 --taco.dual-period 20}" ;;
  weighted_taco) TRAIN_SCRIPT="scripts/train_pi05_weighted_taco_ar.py"; RHO_FLAG="--wtaco.rho"
                 METHOD_FIXED="${WTACO_FIXED:-}" ;;
  *) echo "FATAL: unknown METHOD=$METHOD (use taco|weighted_taco)" >&2; exit 3 ;;
esac

if [[ ! -e "$PRETRAINED" ]]; then
  echo "FATAL: pretrained path not found: $PRETRAINED" >&2; exit 3
fi

# stable, collision-resistant experiment tag from the config
CFG_HASH=$(echo "$METHOD|$RHO|$LR|$EXTRA_FLAGS|$SPLIT_SEED|$STEPS" | md5sum | cut -c1-8)
EXP="pi05_ar_${METHOD}_seed${SPLIT_SEED}_${CFG_HASH}"
TRAIN_LOG="$LOGDIR/${EXP}.log"

# results header (once)
if [[ ! -f "$RESULTS" ]]; then
  printf "ts\tmethod\trho\tlr\tsteps\textra_flags\tholdout\tpretrain\toverall\tdelta_pp\tscore\tstatus\tckpt\n" > "$RESULTS"
fi
log_row() {  # status, hold, pre, all, delta, score, ckpt
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$(date '+%F %T')" "$METHOD" "$RHO" "$LR" "$STEPS" "$EXTRA_FLAGS" \
    "${2:-}" "${3:-}" "${4:-}" "${5:-}" "${6:-}" "$1" "${7:-}" >> "$RESULTS"
}

echo "==== AR TRIAL  method=$METHOD rho=$RHO lr=$LR steps=$STEPS ===="
echo "  fixed=[$METHOD_FIXED]  extra=[$EXTRA_FLAGS]  trials=$TRIALS  exp=$EXP"
echo "  theta_pre=$PRETRAINED   results -> $RESULTS"

# ---------------- TRAIN (GPU 6,7) ----------------
echo "==== [$(date '+%F %T')] TRAIN ===="
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES_TRAIN" XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  uv run python "$TRAIN_SCRIPT" \
    --mode "$METHOD" \
    --exp-name "$EXP" \
    --pretrained-path "$PRETRAINED" \
    --split-seed "$SPLIT_SEED" --num-train-steps "$STEPS" --lr "$LR" --overwrite \
    "$RHO_FLAG" "$RHO" $METHOD_FIXED $EXTRA_FLAGS \
    > "$TRAIN_LOG" 2>&1
if [[ $? -ne 0 ]]; then
  echo "  TRAIN FAILED — see $TRAIN_LOG"; log_row "TRAIN_FAILED" "" "" "" "" "" "$EXP"; exit 1
fi

STEP=$(ls "$CKPT_BASE/$EXP" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
if [[ -z "$STEP" ]]; then
  echo "  no checkpoint produced"; log_row "NO_CKPT" "" "" "" "" "" "$EXP"; exit 1
fi
CKPT="$CKPT_BASE/$EXP/$STEP"
LABEL="${EXP}_step${STEP}_all40"
EVAL_LOG="$LOGDIR/${LABEL}_eval.log"

# ---------------- EVAL (GPU 6, all-40) ----------------
echo "==== [$(date '+%F %T')] EVAL  ckpt=$CKPT ===="
EVAL_SET=all OUT_ROOT="$EVAL_ROOT" GPU="$EVAL_GPU_PHYS" PORT="$PORT" TRIALS="$TRIALS" LABEL="$LABEL" \
  ./scripts/eval_pi05_libero40.sh pi05_libero_taco "$CKPT" > "$EVAL_LOG" 2>&1
if [[ $? -ne 0 ]]; then
  echo "  EVAL FAILED — see $EVAL_LOG"; log_row "EVAL_FAILED" "" "" "" "" "" "$CKPT"; exit 1
fi

# ---------------- SUMMARIZE + SCORE ----------------
SUMTXT="$EVAL_ROOT/$LABEL/holdout_summary.txt"
uv run python scripts/eval_summary_pi05_holdout.py "$EVAL_ROOT/$LABEL" --split-seed "$SPLIT_SEED" > "$SUMTXT" 2>/dev/null
pct() { grep -oE '[0-9]+\.[0-9]+' <<<"$1" | head -1; }   # first NN.N in a line (no % sign)
HOLD=$(pct "$(grep 'OVERALL holdout'  "$SUMTXT" 2>/dev/null)")
PRE=$(pct  "$(grep 'OVERALL pretrain' "$SUMTXT" 2>/dev/null)")
ALL=$(pct  "$(grep 'ALL PRESENT'      "$SUMTXT" 2>/dev/null)")
DELTA=$(grep 'holdout) =' "$SUMTXT" 2>/dev/null | grep -oE '[-+][0-9]+\.[0-9]+' | head -1)

if [[ -z "$HOLD" || -z "$PRE" ]]; then
  echo "  PARSE FAILED — see $SUMTXT"; log_row "PARSE_FAILED" "$HOLD" "$PRE" "$ALL" "$DELTA" "" "$CKPT"; exit 1
fi

# score = min(pretrain - PRE_TARGET, holdout - HOLD_TARGET); success when >= 0
SCORE=$(python3 -c "print(round(min($PRE-$PRE_TARGET, $HOLD-$HOLD_TARGET), 3))")
SUCCESS=$(python3 -c "print('YES' if ($PRE>=$PRE_TARGET and $HOLD>=$HOLD_TARGET) else 'NO')")
log_row "OK" "$HOLD" "$PRE" "$ALL" "$DELTA" "$SCORE" "$CKPT"

echo "============================================================"
echo "  holdout=${HOLD}%  pretrain=${PRE}%  overall=${ALL}%  delta=${DELTA}pp"
echo "  SCORE=${SCORE}   (target: pretrain>=${PRE_TARGET} AND holdout>=${HOLD_TARGET})"
echo "  OBJECTIVE_MET=${SUCCESS}"
echo "============================================================"
exit 0
