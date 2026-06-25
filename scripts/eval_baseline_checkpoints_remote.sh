#!/usr/bin/env bash
# Evaluate every saved checkpoint of the full pi0.5 baseline (no consensus, no
# LoRA) across all four LIBERO suites. Mirrors eval_admm_full_checkpoints.sh
# but for the pi05_libero config.
#
# Writes results to data/libero_full/baseline_step<step>/<suite>/results_<suite>.json
# so it renders alongside the ADMM full-param runs via plot_success_curves.py with
# --root data/libero_full.
#
# Usage:
#   ./scripts/eval_baseline_checkpoints.sh                       # default exp_name=pi05_libero_baseline_full_30k
#   ./scripts/eval_baseline_checkpoints.sh <exp_name>
#   GPU=4 PORT=8000 TRIALS=5 ./scripts/eval_baseline_checkpoints.sh
#
# Sharding for parallel runs:
#   GPU=4 PORT=8002 SHARD_INDEX=0 SHARD_COUNT=3 ./scripts/eval_baseline_checkpoints.sh
#   GPU=5 PORT=8003 SHARD_INDEX=1 SHARD_COUNT=3 ./scripts/eval_baseline_checkpoints.sh
#   GPU=6 PORT=8004 SHARD_INDEX=2 SHARD_COUNT=3 ./scripts/eval_baseline_checkpoints.sh

set -euo pipefail

EXP=${1:-pi05_libero_baseline_full_30k}
GPU=${GPU:-4}
PORT=${PORT:-8000}
TRIALS=${TRIALS:-5}
STEPS_STRIDE=${STEPS_STRIDE:-1}
SHARD_INDEX=${SHARD_INDEX:-0}
SHARD_COUNT=${SHARD_COUNT:-1}
CKPT_BASE=${CKPT_BASE:-/home/nvidia/aayushi/openpi/checkpoints/pi05_libero/${EXP}}

if [[ ! -d "$CKPT_BASE" ]]; then
    echo "Checkpoint base dir not found: $CKPT_BASE" >&2
    exit 1
fi

ALL_STEPS=$(ls "$CKPT_BASE" | grep -E '^[0-9]+$' | sort -n)
STEPS=$(awk -v s="$STEPS_STRIDE" '(NR-1) % s == 0' <<< "$ALL_STEPS")
STEPS=$(awk -v c="$SHARD_COUNT" -v i="$SHARD_INDEX" '(NR-1) % c == i % c' <<< "$STEPS")
echo "Evaluating baseline $EXP on port $PORT, GPU $GPU, shard $SHARD_INDEX/$SHARD_COUNT, stride $STEPS_STRIDE"
echo "Steps: $STEPS"

source /home/nvidia/aayushi/openpi/examples/libero/.venv/bin/activate
export PYTHONPATH=${PYTHONPATH:-}:/home/nvidia/aayushi/openpi/third_party/libero

for STEP in $STEPS; do
    OUT_BASE=/home/nvidia/aayushi/openpi/data/libero_full/baseline_step${STEP}
    if [[ -f "$OUT_BASE/libero_10/results_libero_10.json" ]]; then
        echo "Skipping step $STEP (already evaluated)"
        continue
    fi
    echo "=== Step $STEP ==="
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 CUDA_VISIBLE_DEVICES=$GPU \
        uv run --project /home/nvidia/aayushi/openpi scripts/serve_policy.py \
        --port $PORT \
        --env LIBERO \
        policy:checkpoint \
        --policy.config pi05_libero \
        --policy.dir "$CKPT_BASE/$STEP" &
    SERVER_PID=$!
    for i in $(seq 1 60); do
        if (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then break; fi
        sleep 5
    done
    for SUITE in libero_spatial libero_object libero_goal libero_10; do
        CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl \
            python /home/nvidia/aayushi/openpi/examples/libero/main.py \
            --args.task-suite-name "$SUITE" \
            --args.num-trials-per-task "$TRIALS" \
            --args.port "$PORT" \
            --args.video-out-path "$OUT_BASE/$SUITE"
    done
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 5
done
echo "Done. Results under data/libero_full/baseline_step*/"
