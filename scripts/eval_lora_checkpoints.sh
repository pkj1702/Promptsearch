#!/usr/bin/env bash
# Evaluate every saved checkpoint of the standalone LoRA fine-tune across all
# four LIBERO suites. Mirrors eval_admm_checkpoints.sh but for the
# pi05_libero_low_mem_finetune config.
#
# Writes results to data/libero/lora_step<step>/<suite>/results_<suite>.json.
#
# Usage:
#   ./scripts/eval_lora_checkpoints.sh                # default exp_name=pi05_libero_lora_v1
#   ./scripts/eval_lora_checkpoints.sh <exp_name>
#   GPU=4 TRIALS=5 ./scripts/eval_lora_checkpoints.sh

set -euo pipefail

EXP=${1:-pi05_libero_lora_v1}
GPU=${GPU:-4}
TRIALS=${TRIALS:-5}
CKPT_BASE=/home/aayushi/nas/openpi/checkpoints/pi05_libero_low_mem_finetune/${EXP}

if [[ ! -d "$CKPT_BASE" ]]; then
    echo "Checkpoint base dir not found: $CKPT_BASE" >&2
    exit 1
fi

# Numeric step subdirs only (skip *.orbax-checkpoint-tmp-* etc).
STEPS=$(ls "$CKPT_BASE" | grep -E '^[0-9]+$' | sort -n)
echo "Evaluating LoRA exp $EXP across steps: $STEPS"

source /home/aayushi/nas/openpi/examples/libero/.venv/bin/activate
export PYTHONPATH=${PYTHONPATH:-}:/home/aayushi/nas/openpi/third_party/libero

for STEP in $STEPS; do
    OUT_BASE=/home/aayushi/nas/openpi/data/libero/lora_step${STEP}
    if [[ -f "$OUT_BASE/libero_10/results_libero_10.json" ]]; then
        echo "Skipping step $STEP (already evaluated)"
        continue
    fi
    echo "=== Step $STEP ==="
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 CUDA_VISIBLE_DEVICES=$GPU \
        uv run --project /home/aayushi/nas/openpi scripts/serve_policy.py \
        --env LIBERO \
        policy:checkpoint \
        --policy.config pi05_libero_low_mem_finetune \
        --policy.dir "$CKPT_BASE/$STEP" &
    SERVER_PID=$!
    for i in $(seq 1 60); do
        if (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null; then break; fi
        sleep 5
    done
    for SUITE in libero_spatial libero_object libero_goal libero_10; do
        CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl \
            python /home/aayushi/nas/openpi/examples/libero/main.py \
            --args.task-suite-name "$SUITE" \
            --args.num-trials-per-task "$TRIALS" \
            --args.video-out-path "$OUT_BASE/$SUITE"
    done
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 5
done
echo "Done. Results under data/libero/lora_step*/"
