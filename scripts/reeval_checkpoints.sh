#!/usr/bin/env bash
# Re-eval a set of TACO checkpoints CLEANLY (all-40, 20 trials), one eval per GPU with a UNIQUE
# port per GPU (port = BASE_PORT + gpu) so concurrent evals can't cross-connect to the wrong
# model. Overwrites the existing results_*.json. Also regenerates the holdout/pretrain summary
# (auto-detecting single-task '..._taskN_...' runs → --holdout-task-ids N).
#
# Usage:
#   GPU_POOL="0 1 2 3 4" ./scripts/reeval_checkpoints.sh           # default exp list below
#   GPU_POOL="0 1" ./scripts/reeval_checkpoints.sh  <exp1> <exp2>  # explicit exp names
set -uo pipefail
cd /home/nvidia/aayushi/openpi
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/data/aayushi/openpi-cache}"
export TMPDIR="${TMPDIR:-/data/aayushi/tmp}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/data/aayushi/jax-cache}"

CKPT_BASE=/data/aayushi/checkpoints/pi05_libero_taco
EVAL_ROOT=/data/aayushi/libero_eval
LOGDIR=/data/aayushi/train_logs
TRIALS="${TRIALS:-20}"
SPLIT_SEED="${SPLIT_SEED:-7}"
BASE_PORT="${BASE_PORT:-8020}"
read -ra POOL <<< "${GPU_POOL:-0 1 2 3 4}"
mkdir -p "$LOGDIR"

# Default: ALL ρ-sweep + param-sweep checkpoints (exps without a checkpoint yet are skipped).
if [[ $# -gt 0 ]]; then
  EXPS=("$@")
else
  EXPS=(
    pi05_taco_sweep_holdout8_seed7_lr1e-5_rho0_005_dp20_cp10
    pi05_taco_sweep_holdout8_seed7_lr1e-5_rho0_01_dp20_cp10
    pi05_taco_sweep_holdout8_seed7_lr1e-5_rho0_02_dp20_cp10
    pi05_taco_sweep_holdout8_seed7_lr1e-5_rho0_05_dp20_cp10
    pi05_taco_sweep_holdout8_seed7_lr1e-5_rho0_1_dp20_cp10
    pi05_taco_sweep_holdout8_seed7_lr1e-5_rho0_2_dp20_cp10
    pi05_taco_vision_task3_seed7_lr1e-5_rho0_1_dp20_cp10
    pi05_taco_action_full_task3_seed7_lr1e-5_rho0_1_dp20_cp10
    pi05_taco_qkv_task3_seed7_lr1e-5_rho0_1_dp20_cp10
    pi05_taco_norm_task3_seed7_lr1e-5_rho0_1_dp20_cp10
    pi05_taco_attn_task3_seed7_lr1e-5_rho0_1_dp20_cp10
  )
fi

# keep only exps that have a final checkpoint
TODO=()
for e in "${EXPS[@]}"; do
  step=$(ls "$CKPT_BASE/$e" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
  if [[ -n "$step" ]]; then TODO+=("$e:$step"); else echo "skip $e (no checkpoint)"; fi
done
echo "Re-evaling ${#TODO[@]} checkpoints on GPUs [${POOL[*]}], port=$BASE_PORT+gpu, $TRIALS trials/task"
printf '  %s\n' "${TODO[@]}"

# round-robin assign to GPUs; launch one background worker per GPU (unique port per GPU)
declare -A ASSIGN
for i in "${!TODO[@]}"; do
  g=${POOL[$((i % ${#POOL[@]}))]}
  ASSIGN[$g]+="${TODO[$i]} "
done

for g in "${POOL[@]}"; do
  list="${ASSIGN[$g]:-}"; [[ -z "$list" ]] && continue
  port=$((BASE_PORT + g))
  (
    for item in $list; do
      e="${item%%:*}"; step="${item##*:}"
      ck="$CKPT_BASE/$e/$step"; label="${e}_step${step}_all40"
      echo "[$(date '+%T') gpu$g:$port] EVAL $e/$step"
      EVAL_SET=all OUT_ROOT="$EVAL_ROOT" GPU="$g" PORT="$port" TRIALS="$TRIALS" LABEL="$label" \
        ./scripts/eval_pi05_libero40.sh pi05_libero_taco "$ck" > "$LOGDIR/reeval_${label}.log" 2>&1
      rc=$?
      if [[ $rc -eq 0 ]]; then
        # summary: single-task runs (..._taskN_...) bucket via --holdout-task-ids N; else seed split
        if [[ "$e" =~ _task([0-9-]+)_ ]]; then SUM_ARG=(--holdout-task-ids ${BASH_REMATCH[1]//-/ }); else SUM_ARG=(); fi
        uv run python scripts/eval_summary_pi05_holdout.py "$EVAL_ROOT/$label" \
          --split-seed "$SPLIT_SEED" "${SUM_ARG[@]}" > "$EVAL_ROOT/$label/holdout_summary.txt" 2>/dev/null
        ov=$(grep -oE '[0-9]+\.[0-9]+%' <<<"$(grep 'ALL PRESENT' "$EVAL_ROOT/$label/holdout_summary.txt" 2>/dev/null)" | head -1)
        echo "[$(date '+%T') gpu$g:$port] DONE $e  overall=${ov:-?}"
      else
        echo "[$(date '+%T') gpu$g:$port] FAILED $e (rc=$rc) — see $LOGDIR/reeval_${label}.log"
      fi
    done
  ) &
done
wait
echo "==== ALL RE-EVALS DONE ===="
