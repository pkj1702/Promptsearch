#!/usr/bin/env bash
# Evaluate an explicit LIST of libero90mix checkpoints sequentially on ONE port, then
# summarize each into a results table (pretrain-117 / finetune-3 / overall-120).
#
# LIBERO-90-mix counterpart of scripts/eval_checkpoint_list.sh. Two differences:
#   * drives scripts/eval_pi05_libero90mix.sh (120 tasks: goal/object/spatial 9 each +
#     libero_90 + the 3 finetune tasks) instead of the LIBERO-40 driver;
#   * reads the per-run summary.json that eval_pi05_libero90mix.sh already writes, so no
#     eval_summary_pi05_holdout.py / seed-split guessing is needed — the pretrain vs
#     finetune buckets are fixed by the curriculum, not by a task-id split.
#
# Handles both checkpoint layouts:
#   * params/ at the dir root      (e.g. the soups from merge_checkpoints_linear_libero90mix.py)
#   * params/ under a step subdir  (training runs -> highest step is used)
#
# Sequential by design: one PORT hosts one policy server at a time (avoids the port-collision
# cross-contamination where an eval connects to another run's server).
#
# cd /home/nvidia/aayushi/openpi
# chmod +x scripts/eval_checkpoint_list_libero90mix.sh
# GPU=7 PORT=8031 TRIALS=20 nohup ./scripts/eval_checkpoint_list_libero90mix.sh \
#   > /data/aayushi/train_logs/eval_list_l90mix.log 2>&1 &
#
# Usage:
#   GPU=1 PORT=8031 TRIALS=20 ./scripts/eval_checkpoint_list_libero90mix.sh              # default list below
#   GPU=1 ./scripts/eval_checkpoint_list_libero90mix.sh /path/to/ckptA /path/to/ckptB    # explicit list
#   EVAL_SET=finetune ./scripts/eval_checkpoint_list_libero90mix.sh                      # 3 new tasks only (fast)

set -uo pipefail
cd /home/nvidia/aayushi/openpi

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/data/aayushi/openpi-cache}"
export TMPDIR="${TMPDIR:-/data/aayushi/tmp}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/data/aayushi/jax-cache}"

PORT="${PORT:-8041}"
TRIALS="${TRIALS:-20}"
GPU="${GPU:-5}"
SEED="${SEED:-7}"
CONFIG_ENV="${CONFIG:-}"                       # non-empty iff the user set CONFIG explicitly
CONFIG="${CONFIG:-pi05_libero90mix_taco}"      # fallback when auto-detection doesn't apply
EVAL_SET="${EVAL_SET:-all}"          # all (120) | pretrain (117) | finetune (3)
EVAL_ROOT="${OUT_ROOT:-/data/aayushi/libero_eval}"
LOGDIR=/data/aayushi/train_logs
mkdir -p "$LOGDIR" "$EVAL_ROOT" "$TMPDIR"

CKPT_ROOT=/data/aayushi/checkpoints/pi05_libero90mix_taco

if [[ $# -gt 0 ]]; then
  CKPTS=("$@")
else
  CKPTS=(
    /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_wtaco_mugs_lr_1e-5_iter_20000/5000
    /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_wtaco_items-into-basket_lr_1e-5_iter_20000/5000
    /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_wtaco_pot-on-stove_lr_1e-5_iter_20000/5000
    /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_wtaco_items-into-basket_lr_1e-5_iter_20000/10000
    /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_wtaco_pot-on-stove_lr_1e-5_iter_20000/10000 
    /data/aayushi/checkpoints/pi05_libero90mix_lora/pi05_l90mix_lora_mugs_lr1e-5_10000/9999
    /data/aayushi/checkpoints/pi05_libero90mix_lora/pi05_l90mix_lora_mugs_lr1e-5_10000/5000
    /data/aayushi/checkpoints/pi05_libero90mix_lora/pi05_l90mix_lora_items-into-basket_10000/9999
    /data/aayushi/checkpoints/pi05_libero90mix_lora/pi05_l90mix_lora_items-into-basket_lr1e-5_10000/5000
    /data/aayushi/checkpoints/pi05_libero90mix_lora/pi05_l90mix_lora_pot-on-stove_lr1e-5_10000/9999
    /data/aayushi/checkpoints/pi05_libero90mix_lora/pi05_l90mix_lora_pot-on-stove_lr1e-5_10000/5000
  )
fi

TAG="${TAG:-eval_list_l90mix_$(date +%Y%m%d_%H%M%S)}"
RESULTS="$EVAL_ROOT/${TAG}_results.tsv"
printf "checkpoint\tstep\tpretrain117\tfinetune3\toverall120\n" > "$RESULTS"

echo "==== eval list (libero90mix) ===="
echo "  n=${#CKPTS[@]}  gpu=$GPU  port=$PORT  trials=$TRIALS  config=$CONFIG  eval_set=$EVAL_SET"
echo "  results -> $RESULTS"

for CK in "${CKPTS[@]}"; do
  NAME=$(basename "$CK")
  # resolve the dir that actually contains params/: root, else the highest numeric step subdir
  if [[ -d "$CK/params" ]]; then
    SERVE_DIR="$CK"; STEP="root"; EXP_DIR="$CK"
    # entry IS a step dir (numeric basename): label by "<experiment>_step<N>", otherwise
    # every "<exp>/5000" entry collapses to the same label and overwrites the others.
    if [[ "$NAME" =~ ^[0-9]+$ ]]; then
      STEP="$NAME"; EXP_DIR=$(dirname "$CK"); NAME=$(basename "$EXP_DIR")
    fi
  else
    STEP=$(ls "$CK" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
    SERVE_DIR="$CK/$STEP"; EXP_DIR="$CK"
  fi
  if [[ -z "${STEP:-}" || ! -d "$SERVE_DIR/params" ]]; then
    echo "  SKIP $NAME — no params/ found"
    printf "%s\t-\tNO_PARAMS\t\t\n" "$NAME" >> "$RESULTS"; continue
  fi
  LABEL="$NAME$([[ "$STEP" != "root" ]] && echo "_step${STEP}")_l90mix${EVAL_SET}"

  # Per-entry policy config: the dir ABOVE the experiment is the train-config name
  # (e.g. pi05_libero90mix_lora ckpts MUST be served with the LoRA config — different
  # architecture). An explicit CONFIG env var overrides this for every entry.
  CK_CONFIG="$CONFIG"
  if [[ -z "$CONFIG_ENV" ]]; then
    PARENT=$(basename "$(dirname "$EXP_DIR")")
    case "$PARENT" in
      pi05_libero90mix_*) CK_CONFIG="$PARENT" ;;
    esac
  fi

  echo
  echo "==== [$(date '+%F %T')] EVAL $NAME (step=$STEP, config=$CK_CONFIG) -> $SERVE_DIR ===="
  EVAL_SET="$EVAL_SET" OUT_ROOT="$EVAL_ROOT" GPU="$GPU" PORT="$PORT" TRIALS="$TRIALS" \
    SEED="$SEED" LABEL="$LABEL" \
    ./scripts/eval_pi05_libero90mix.sh "$CK_CONFIG" "$SERVE_DIR" > "$LOGDIR/${LABEL}_eval.log" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "  EVAL FAILED ($NAME) — see $LOGDIR/${LABEL}_eval.log"
    printf "%s\t%s\tEVAL_FAILED\t\t\n" "$NAME" "$STEP" >> "$RESULTS"; continue
  fi

  # eval_pi05_libero90mix.sh already wrote the bucketed summary — just read it.
  read -r PRE FT ALL < <(python3 - "$EVAL_ROOT/$LABEL/summary.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
def pct(d, k):
    v = (d.get(k) or {}).get("success_rate")
    return "?" if v is None else f"{100 * v:.1f}%"
d = json.loads(p.read_text()) if p.exists() else {}
print(pct(d, "pretrain117"), pct(d, "finetune3"), pct(d, "overall"))
PY
)

  printf "%s\t%s\t%s\t%s\t%s\n" "$NAME" "$STEP" "${PRE:-?}" "${FT:-?}" "${ALL:-?}" >> "$RESULTS"
  echo "  $NAME -> pretrain117=${PRE:-?} finetune3=${FT:-?} overall120=${ALL:-?}"
done

echo
echo "==== DONE — results: $RESULTS ===="
column -t -s $'\t' "$RESULTS" 2>/dev/null || cat "$RESULTS"
