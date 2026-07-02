#!/usr/bin/env bash
# Sweep TACO finetune on a SINGLE (or small subset of) held-out task(s) over a grid of rho,
# SEQUENTIALLY (each run uses all GPUs in $GPUS), then train→eval→summarize per rho into one
# results table.
#
# Holds everything except --taco.rho fixed: same theta_pre (pretrain/15000), split seed, lr,
# step count, and the finetune task set ($FINETUNE_TASK_IDS). All I/O on /data
# (see notes/project-data-paths-root-disk.md).
#
# For each rho it:
#   1) trains  train_pi05_taco.py --mode taco_finetune --finetune-task-ids $FINETUNE_TASK_IDS --taco.rho <rho>
#   2) evals   eval_pi05_libero40.sh (EVAL_SET=all, $TRIALS trials/task) — ALL 40, to measure forgetting
#   3) summarizes eval_summary_pi05_holdout.py --holdout-task-ids $FINETUNE_TASK_IDS
#        -> pretrain% (seed-32, forgetting) / holdout% (the finetuned task[s], transfer) / Δ
#   4) appends a row to <EVAL_ROOT>/<SWEEP_TAG>_results.tsv
# A failure in one rho is logged and skipped; the sweep continues.
#
# Usage (env-overridable; FINETUNE_TASK_IDS may be ONE id or a space-separated subset):
#   FINETUNE_TASK_IDS=3 GPUS=0,1,2,3 RHOS="0.005 0.01 0.02 0.05 0.1 0.2" STEPS=10000 \
#     nohup ./scripts/sweep_taco_rho_singletask.sh > /data/aayushi/train_logs/taco_rho_task3_sweep.log 2>&1 &
#
# NOTE: batch_size (16) must be divisible by the number of GPUs in $GPUS.
# Rough time per rho ≈ train(10k steps) + all-40 eval(20 trials) — plan hours per rho.

set -uo pipefail   # deliberately NOT -e: one rho failing must not abort the whole sweep

cd /home/nvidia/aayushi/openpi

# ---- config (override via env) ----
RHOS="${RHOS:-0.005 0.01 0.02 0.05 0.1 0.2}"
GPUS="${GPUS:-0,1,2,3}"                 # training GPUs (data-parallel)
EVAL_GPU="${EVAL_GPU:-${GPUS%%,*}}"     # single GPU for eval (default: first in $GPUS)
PORT="${PORT:-8000}"
STEPS="${STEPS:-10000}"
LR="${LR:-1e-5}"
TRIALS="${TRIALS:-20}"
DUAL_PERIOD="${DUAL_PERIOD:-20}"
CONSENSUS_PERIOD="${CONSENSUS_PERIOD:-10}"   # 0 = update z every step; N = every N steps
SPLIT_SEED="${SPLIT_SEED:-7}"
FINETUNE_TASK_IDS="${FINETUNE_TASK_IDS:-3}"   # one id (e.g. 3) or a space-separated subset (e.g. "3 8")
TASK_TAG=$(echo "$FINETUNE_TASK_IDS" | tr ' ' '-')   # "3" -> 3, "3 8" -> 3-8 (safe in exp-name/filenames)
PRETRAINED="${PRETRAINED:-/data/aayushi/checkpoints/pi05_libero_taco/pi05_bc_pretrain_32of40_seed7_lr1e-5/15000/params}"
CKPT_BASE="/data/aayushi/checkpoints/pi05_libero_taco"
EVAL_ROOT="${OUT_ROOT:-/data/aayushi/libero_eval}"
LOGDIR="/data/aayushi/train_logs"
SWEEP_TAG="${SWEEP_TAG:-taco_rho_sweep_$(date +%Y%m%d_%H%M%S)}"
RESULTS="$EVAL_ROOT/${SWEEP_TAG}_results.tsv"

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/data/aayushi/openpi-cache}"
export TMPDIR="${TMPDIR:-/data/aayushi/tmp}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/data/aayushi/jax-cache}"

mkdir -p "$LOGDIR" "$EVAL_ROOT" "$TMPDIR"
if [[ ! -e "$PRETRAINED" ]]; then
  echo "FATAL: pretrained path not found: $PRETRAINED" >&2; exit 1
fi

echo "==== TACO rho sweep ===="
echo "  rhos=[$RHOS]  gpus=$GPUS  eval_gpu=$EVAL_GPU  steps=$STEPS  lr=$LR  trials=$TRIALS"
echo "  theta_pre=$PRETRAINED"
echo "  results -> $RESULTS"
printf "rho\tholdout\tpretrain\toverall\tdelta_pp\tckpt\n" > "$RESULTS"

rho_tag() { echo "$1" | sed 's/\./_/g'; }
pct() { grep -oE '[0-9]+\.[0-9]+%' <<<"$1" | head -1; }   # first NN.N% in a line

for RHO in $RHOS; do
  TAG=$(rho_tag "$RHO")
  EXP="pi05_taco_sweep_task${TASK_TAG}_seed7_lr${LR}_rho${TAG}"
  TRAIN_LOG="$LOGDIR/${EXP}.log"

  echo
  echo "==== [$(date '+%F %T')] TRAIN  rho=$RHO  exp=$EXP ===="
  CUDA_VISIBLE_DEVICES="$GPUS" XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    uv run python scripts/train_pi05_taco.py \
      --mode taco_finetune \
      --exp-name "$EXP" \
      --pretrained-path "$PRETRAINED" \
      --split-seed "$SPLIT_SEED" --finetune-task-ids $FINETUNE_TASK_IDS \
      --num-train-steps "$STEPS" --lr "$LR" \
      --taco.rho "$RHO" --taco.dual-period "$DUAL_PERIOD" --taco.consensus-period "$CONSENSUS_PERIOD" \
      > "$TRAIN_LOG" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "  TRAIN FAILED (rho=$RHO) — see $TRAIN_LOG; skipping."
    printf "%s\tTRAIN_FAILED\t\t\t\t%s\n" "$RHO" "$EXP" >> "$RESULTS"; continue
  fi

  STEP=$(ls "$CKPT_BASE/$EXP" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
  if [[ -z "$STEP" ]]; then
    echo "  no checkpoint dir for rho=$RHO; skipping eval."
    printf "%s\tNO_CKPT\t\t\t\t%s\n" "$RHO" "$EXP" >> "$RESULTS"; continue
  fi
  CKPT="$CKPT_BASE/$EXP/$STEP"
  LABEL="${EXP}_step${STEP}_all40"
  EVAL_LOG="$LOGDIR/${LABEL}_eval.log"

  echo "==== [$(date '+%F %T')] EVAL   rho=$RHO  ckpt=$CKPT ===="
  EVAL_SET=all OUT_ROOT="$EVAL_ROOT" GPU="$EVAL_GPU" PORT="$PORT" TRIALS="$TRIALS" LABEL="$LABEL" \
    ./scripts/eval_pi05_libero40.sh pi05_libero_taco "$CKPT" > "$EVAL_LOG" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "  EVAL FAILED (rho=$RHO) — see $EVAL_LOG; skipping summary."
    printf "%s\tEVAL_FAILED\t\t\t\t%s\n" "$RHO" "$CKPT" >> "$RESULTS"; continue
  fi

  SUMTXT="$EVAL_ROOT/$LABEL/holdout_summary.txt"
  uv run python scripts/eval_summary_pi05_holdout.py "$EVAL_ROOT/$LABEL" --split-seed "$SPLIT_SEED" --holdout-task-ids $FINETUNE_TASK_IDS \
    > "$SUMTXT" 2>/dev/null
  HOLD=$(pct "$(grep 'OVERALL holdout'  "$SUMTXT" 2>/dev/null)")
  PRE=$(pct  "$(grep 'OVERALL pretrain' "$SUMTXT" 2>/dev/null)")
  ALL=$(pct  "$(grep 'ALL PRESENT'      "$SUMTXT" 2>/dev/null)")
  DELTA=$(grep 'holdout) =' "$SUMTXT" 2>/dev/null | grep -oE '[-+][0-9]+\.[0-9]+' | head -1)
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$RHO" "${HOLD:-?}" "${PRE:-?}" "${ALL:-?}" "${DELTA:-?}" "$CKPT" >> "$RESULTS"
  echo "  rho=$RHO -> holdout=${HOLD:-?} pretrain=${PRE:-?} overall=${ALL:-?} delta=${DELTA:-?}pp"
done

echo
echo "==== SWEEP DONE — results table: $RESULTS ===="
column -t -s $'\t' "$RESULTS" 2>/dev/null || cat "$RESULTS"
