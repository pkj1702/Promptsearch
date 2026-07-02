#!/usr/bin/env bash
# Sweep WHICH PARAMETER GROUP gets the TACO drift penalty, SEQUENTIALLY. Training is FULL
# (all params finetuned); only the penalty + moving consensus are scoped to group G.
# Then train -> eval(all-40) -> summarize per group.
#
# Uses train_pi05_taco.py --mode taco_finetune --taco.penalty-group <G> (NOT --trainable-group,
# which would freeze the rest). Penalty (ρ/2)‖θ_G − z‖², z ← (θ_G + θ_pre)/2 every
# CONSENSUS_PERIOD, dual every DUAL_PERIOD. So: full finetune, but only G is pulled toward θ_pre.
#
# pi0.5 param groups (counts grounded in the checkpoint; see _group_filter):
#   vision (415M, SigLIP) | language (2.51B, VLM/Gemma-2B expert) | action_expert (428M,
#   Gemma-300M *_1) | action_proj (2M, flow-matching head) | action_full (430M, expert+proj) |
#   llm_full (2.94B) | attn (255M) | mlp (2.04B) | qkv (142M, TACO subset) | norm (117M, BitFit) |
#   all (3.35B, full finetune).
#
# Usage (env-overridable; FINETUNE_TASK_IDS empty = the 8 holdout tasks; or "3" / "3 8"):
#   PARAM_GROUPS="vision action_full qkv norm" RHO=0.02 GPUS=0,1,2,3 \
#     nohup ./scripts/sweep_param_groups.sh > /data/aayushi/train_logs/param_group_sweep.log 2>&1 &
# NOTE: the var is PARAM_GROUPS (not GROUPS — GROUPS is a reserved bash builtin and is ignored).
#
# NOTE: batch_size (16) must divide the number of GPUs in $GPUS.
# MEMORY: consensus state (z,u,θ_pre) is 3x the GROUP size and is always allocated regardless of
#   CONSENSUS_PERIOD. Small groups are cheap; LARGE groups (language/mlp/llm_full/all = 2-3.3B) add
#   ~24-40GB on top of training and may OOM on one GPU — shard across GPUs (train's --fsdp-devices).

set -uo pipefail
cd /home/nvidia/aayushi/openpi

PARAM_GROUPS="${PARAM_GROUPS:-vision language action_expert action_proj action_full attn mlp qkv norm all}"
GPUS="${GPUS:-0,1,2,3}"
EVAL_GPU="${EVAL_GPU:-${GPUS%%,*}}"
PORT="${PORT:-8000}"
STEPS="${STEPS:-10000}"
LR="${LR:-1e-5}"
TRIALS="${TRIALS:-20}"
SPLIT_SEED="${SPLIT_SEED:-7}"
# TACO consensus on the finetuned group: penalty (ρ/2)‖θ_G − z‖² with z ← (θ_G + θ_pre)/2.
RHO="${RHO:-0.02}"
DUAL_PERIOD="${DUAL_PERIOD:-20}"
CONSENSUS_PERIOD="${CONSENSUS_PERIOD:-10}"          # 0 = update z every step; N = every N steps
ADAPTIVE_RHO="${ADAPTIVE_RHO:-0}"                    # 0 = fixed rho; >0 = Boyd residual balancing
FINETUNE_TASK_IDS="${FINETUNE_TASK_IDS:-3}"          # empty = 8 holdout tasks; else one id or "3 8"
PRETRAINED="${PRETRAINED:-/data/aayushi/checkpoints/pi05_libero_taco/pi05_bc_pretrain_32of40_seed7_lr1e-5/15000/params}"
CKPT_BASE="/data/aayushi/checkpoints/pi05_libero_taco"
EVAL_ROOT="${OUT_ROOT:-/data/aayushi/libero_eval}"
LOGDIR="/data/aayushi/train_logs"
SWEEP_TAG="${SWEEP_TAG:-param_group_sweep_$(date +%Y%m%d_%H%M%S)}"
RESULTS="$EVAL_ROOT/${SWEEP_TAG}_results.tsv"

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/data/aayushi/openpi-cache}"
export TMPDIR="${TMPDIR:-/data/aayushi/tmp}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/data/aayushi/jax-cache}"

mkdir -p "$LOGDIR" "$EVAL_ROOT" "$TMPDIR"
[[ -e "$PRETRAINED" ]] || { echo "FATAL: pretrained path not found: $PRETRAINED" >&2; exit 1; }

# task scope: holdout-8 by default, or an explicit finetune subset
if [[ -n "$FINETUNE_TASK_IDS" ]]; then
  TASK_TAG="task$(echo "$FINETUNE_TASK_IDS" | tr ' ' '-')"
  TRAIN_TASK_ARG=(--finetune-task-ids $FINETUNE_TASK_IDS)
  SUM_TASK_ARG=(--holdout-task-ids $FINETUNE_TASK_IDS)
else
  TASK_TAG="holdout8"; TRAIN_TASK_ARG=(); SUM_TASK_ARG=()
fi

# approx trainable params (M) per group, for the table (from the validated filter counts)
declare -A PARAMS=( [vision]=414.8 [language]=2508.5 [action_expert]=427.9 [action_proj]=2.2 \
  [action_full]=430.1 [llm_full]=2936.5 [attn]=254.8 [mlp]=2038.4 [qkv]=141.6 [norm]=116.6 [all]=3353.4 )

echo "==== param-group sweep ===="
echo "  groups=[$PARAM_GROUPS]  task=$TASK_TAG  gpus=$GPUS  eval_gpu=$EVAL_GPU  steps=$STEPS  lr=$LR  trials=$TRIALS"
echo "  results -> $RESULTS"
printf "group\ttrainable_M\tholdout\tpretrain\toverall\tdelta_pp\tckpt\n" > "$RESULTS"
pct() { grep -oE '[0-9]+\.[0-9]+%' <<<"$1" | head -1; }

RTAG=$(echo "$RHO" | tr '.' '_')
for G in $PARAM_GROUPS; do
  EXP="pi05_taco_${G}_${TASK_TAG}_seed7_lr${LR}_rho${RTAG}_dp${DUAL_PERIOD}_cp${CONSENSUS_PERIOD}"
  TRAIN_LOG="$LOGDIR/${EXP}.log"
  echo
  # Re-run safety: skip if already complete (final checkpoint present); --overwrite a stale/partial dir.
  FINAL=$((STEPS - 1))
  HAVE=$(ls "$CKPT_BASE/$EXP" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
  if [[ "$HAVE" == "$FINAL" ]]; then
    echo "==== group=$G already complete (step $HAVE) — skipping train, reusing for eval ===="
  else
    OW=(); [[ -d "$CKPT_BASE/$EXP" ]] && { OW=(--overwrite); echo "  (existing dir at step '${HAVE:-none}' will be overwritten)"; }
    echo "==== [$(date '+%F %T')] TRAIN  group=$G (${PARAMS[$G]:-?}M)  exp=$EXP ===="
    CUDA_VISIBLE_DEVICES="$GPUS" XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
      uv run python scripts/train_pi05_taco.py \
        --mode taco_finetune --exp-name "$EXP" \
        --pretrained-path "$PRETRAINED" \
        --taco.penalty-group "$G" \
        --taco.rho "$RHO" --taco.dual-period "$DUAL_PERIOD" --taco.consensus-period "$CONSENSUS_PERIOD" \
        --taco.adaptive-rho "$ADAPTIVE_RHO" \
        --split-seed "$SPLIT_SEED" "${TRAIN_TASK_ARG[@]}" \
        --num-train-steps "$STEPS" --lr "$LR" "${OW[@]}" \
        > "$TRAIN_LOG" 2>&1
    if [[ $? -ne 0 ]]; then
      echo "  TRAIN FAILED (group=$G) — see $TRAIN_LOG; skipping."
      printf "%s\t%s\tTRAIN_FAILED\t\t\t\t%s\n" "$G" "${PARAMS[$G]:-?}" "$EXP" >> "$RESULTS"; continue
    fi
  fi

  STEP=$(ls "$CKPT_BASE/$EXP" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
  if [[ -z "$STEP" ]]; then
    echo "  no checkpoint for group=$G."
    printf "%s\t%s\tNO_CKPT\t\t\t\t%s\n" "$G" "${PARAMS[$G]:-?}" "$EXP" >> "$RESULTS"; continue
  fi
  CKPT="$CKPT_BASE/$EXP/$STEP"
  echo "  group=$G TRAINED -> ckpt=$CKPT"
  printf "%s\t%s\tTRAINED\t\t\t\t%s\n" "$G" "${PARAMS[$G]:-?}" "$CKPT" >> "$RESULTS"

  # --- EVAL DISABLED (training-only sweep; run eval separately afterward) ----
  # CKPT="$CKPT_BASE/$EXP/$STEP"; LABEL="${EXP}_step${STEP}_all40"; EVAL_LOG="$LOGDIR/${LABEL}_eval.log"
  #
  # echo "==== [$(date '+%F %T')] EVAL   group=$G  ckpt=$CKPT ===="
  # EVAL_SET=all OUT_ROOT="$EVAL_ROOT" GPU="$EVAL_GPU" PORT="$PORT" TRIALS="$TRIALS" LABEL="$LABEL" \
  #   ./scripts/eval_pi05_libero40.sh pi05_libero_taco "$CKPT" > "$EVAL_LOG" 2>&1
  # if [[ $? -ne 0 ]]; then
  #   echo "  EVAL FAILED (group=$G) — see $EVAL_LOG; skipping summary."
  #   printf "%s\t%s\tEVAL_FAILED\t\t\t\t%s\n" "$G" "${PARAMS[$G]:-?}" "$CKPT" >> "$RESULTS"; continue
  # fi
  #
  # SUM="$EVAL_ROOT/$LABEL/holdout_summary.txt"
  # uv run python scripts/eval_summary_pi05_holdout.py "$EVAL_ROOT/$LABEL" --split-seed "$SPLIT_SEED" "${SUM_TASK_ARG[@]}" \
  #   > "$SUM" 2>/dev/null
  # HOLD=$(pct "$(grep 'OVERALL holdout'  "$SUM" 2>/dev/null)")
  # PRE=$(pct  "$(grep 'OVERALL pretrain' "$SUM" 2>/dev/null)")
  # ALL=$(pct  "$(grep 'ALL PRESENT'      "$SUM" 2>/dev/null)")
  # DELTA=$(grep 'holdout) =' "$SUM" 2>/dev/null | grep -oE '[-+][0-9]+\.[0-9]+' | head -1)
  # printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$G" "${PARAMS[$G]:-?}" "${HOLD:-?}" "${PRE:-?}" "${ALL:-?}" "${DELTA:-?}" "$CKPT" >> "$RESULTS"
  # echo "  group=$G -> holdout=${HOLD:-?} pretrain=${PRE:-?} overall=${ALL:-?} delta=${DELTA:-?}pp"
done

echo
echo "==== SWEEP DONE — results table: $RESULTS ===="
column -t -s $'\t' "$RESULTS" 2>/dev/null || cat "$RESULTS"
