#!/usr/bin/env bash
# Evaluate an explicit LIST of checkpoints sequentially on ONE port (all-40, TRIALS/task),
# then summarize each into a results table.
#
# Handles both checkpoint layouts:
#   * params/ at the dir root      (e.g. the model soups from merge_checkpoints_linear.py)
#   * params/ under a step subdir  (training runs -> highest step is used)
#
# The summary auto-detects single-task runs from the name ("..._task3..." -> --holdout-task-ids 3);
# anything else (e.g. "holdout8") uses the seed split.
#
# Sequential by design: one PORT hosts one policy server at a time (avoids the port-collision
# cross-contamination where an eval connects to another run's server).
#
# cd /home/nvidia/aayushi/openpi
# chmod +x scripts/eval_checkpoint_list.sh
# GPU=7 PORT=8021 TRIALS=20 nohup ./scripts/eval_checkpoint_list.sh \
#   > /data/aayushi/train_logs/eval_list.log 2>&1 &

# Usage:
#   GPU=1 PORT=8021 TRIALS=20 ./scripts/eval_checkpoint_list.sh                # default list below
#   GPU=1 ./scripts/eval_checkpoint_list.sh /path/to/ckptA /path/to/ckptB      # explicit list


set -uo pipefail
cd /home/nvidia/aayushi/openpi

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/data/aayushi/openpi-cache}"
export TMPDIR="${TMPDIR:-/data/aayushi/tmp}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/data/aayushi/jax-cache}"

PORT="${PORT:-8021}"
TRIALS="${TRIALS:-20}"
GPU="${GPU:-7}"
SPLIT_SEED="${SPLIT_SEED:-7}"
CONFIG="${CONFIG:-pi05_libero_taco}"
EVAL_ROOT="${OUT_ROOT:-/data/aayushi/libero_eval}"
LOGDIR=/data/aayushi/train_logs
mkdir -p "$LOGDIR" "$EVAL_ROOT" "$TMPDIR"

if [[ $# -gt 0 ]]; then
  CKPTS=("$@")
else
  CKPTS=(
    
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_weighted_taco_qkv_seed7_holdout8
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_weighted_taco_all_seed7_task3
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_weighted_taco_qkv_seed7_task3
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_bc_task8_seed7_lr1e-5_v2
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_taco_all_task8_seed7
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_taco_qkv_task8_seed7_v2
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_soup_task8_a0.5
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_weighted_taco_all_seed7_task8
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_weighted_taco_qkv_seed7_task8
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_soup_holdout8_a0.9
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_soup_task3_a0.9
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_soup_task8_a0.9
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_l2all_task8_seed7_lr1e-5_lam0_02
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_l2all_task3_seed7_lr1e-5_lam0_02
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_l2all_holdout8_seed7_lr1e-5_lam0_02
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_wl2qall_task3_seed7_lr1e-5_lam0_02
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_wl2qall_task8_seed7_lr1e-5_lam0_02
    /data/aayushi/checkpoints/pi05_libero_taco/pi05_wl2qall_holdout8_seed7_lr1e-5_lam0_02
  )
fi

TAG="${TAG:-eval_list_$(date +%Y%m%d_%H%M%S)}"
RESULTS="$EVAL_ROOT/${TAG}_results.tsv"
printf "checkpoint\tstep\tholdout\tpretrain\toverall\tdelta_pp\n" > "$RESULTS"
pct() { grep -oE '[0-9]+\.[0-9]+%' <<<"$1" | head -1; }

echo "==== eval list ===="
echo "  n=${#CKPTS[@]}  gpu=$GPU  port=$PORT  trials=$TRIALS  config=$CONFIG"
echo "  results -> $RESULTS"

for CK in "${CKPTS[@]}"; do
  NAME=$(basename "$CK")
  # resolve the dir that actually contains params/: root, else the highest numeric step subdir
  if [[ -d "$CK/params" ]]; then
    SERVE_DIR="$CK"; STEP="root"
  else
    STEP=$(ls "$CK" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
    SERVE_DIR="$CK/$STEP"
  fi
  if [[ -z "${STEP:-}" || ! -d "$SERVE_DIR/params" ]]; then
    echo "  SKIP $NAME — no params/ found"
    printf "%s\t-\tNO_PARAMS\t\t\t\n" "$NAME" >> "$RESULTS"; continue
  fi
  LABEL="$NAME$([[ "$STEP" != "root" ]] && echo "_step${STEP}")_all40"

  echo
  echo "==== [$(date '+%F %T')] EVAL $NAME (step=$STEP) -> $SERVE_DIR ===="
  EVAL_SET=all OUT_ROOT="$EVAL_ROOT" GPU="$GPU" PORT="$PORT" TRIALS="$TRIALS" LABEL="$LABEL" \
    ./scripts/eval_pi05_libero40.sh "$CONFIG" "$SERVE_DIR" > "$LOGDIR/${LABEL}_eval.log" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "  EVAL FAILED ($NAME) — see $LOGDIR/${LABEL}_eval.log"
    printf "%s\t%s\tEVAL_FAILED\t\t\t\n" "$NAME" "$STEP" >> "$RESULTS"; continue
  fi

  # summary: "..._taskN..." -> that single task is the holdout bucket; else the seed split
  if [[ "$NAME" =~ task([0-9]+) ]]; then SUM_ARG=(--holdout-task-ids "${BASH_REMATCH[1]}"); else SUM_ARG=(); fi
  SUM="$EVAL_ROOT/$LABEL/holdout_summary.txt"
  uv run python scripts/eval_summary_pi05_holdout.py "$EVAL_ROOT/$LABEL" \
    --split-seed "$SPLIT_SEED" "${SUM_ARG[@]}" > "$SUM" 2>/dev/null

  HOLD=$(pct "$(grep 'OVERALL holdout'  "$SUM" 2>/dev/null)")
  PRE=$(pct  "$(grep 'OVERALL pretrain' "$SUM" 2>/dev/null)")
  ALL=$(pct  "$(grep 'ALL PRESENT'      "$SUM" 2>/dev/null)")
  DELTA=$(grep 'holdout) =' "$SUM" 2>/dev/null | grep -oE '[-+][0-9]+\.[0-9]+' | head -1)
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$NAME" "$STEP" "${HOLD:-?}" "${PRE:-?}" "${ALL:-?}" "${DELTA:-?}" >> "$RESULTS"
  echo "  $NAME -> holdout=${HOLD:-?} pretrain=${PRE:-?} overall=${ALL:-?} delta=${DELTA:-?}pp"
done

echo
echo "==== DONE — results: $RESULTS ===="
column -t -s $'\t' "$RESULTS" 2>/dev/null || cat "$RESULTS"
