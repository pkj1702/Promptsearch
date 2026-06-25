#!/usr/bin/env bash
# Evaluate every saved checkpoint of one full-parameter consensus-ADMM bank on
# every LIBERO suite. Writes results to
# data/libero_full/admm_<bank>_step<step>/<suite>/results_<suite>.json so they
# render alongside other ADMM runs via plot_success_curves.py with --root data/libero_full.
#
# Usage:
#   ./scripts/eval_admm_full_checkpoints.sh A fullparam_admm_qkv_v1
#   ./scripts/eval_admm_full_checkpoints.sh B fullparam_admm_qkv_v1
#
# Assumes:
#   - the policy server is NOT running yet (this script starts/stops one per ckpt)
#   - examples/libero/.venv is set up (python 3.8 client)
#   - third_party/libero is on PYTHONPATH

set -euo pipefail

BANK=${1:-A}
EXP=${2:-fullparam_admm_qkv_v1}
GPU=${GPU:-4}
PORT=${PORT:-8000}
TRIALS=${TRIALS:-5}
# Optional: keep every Nth checkpoint (1 = all, 2 = every other, etc.)
STEPS_STRIDE=${STEPS_STRIDE:-1}
# Optional: shard for parallel runs. SHARD_INDEX/SHARD_COUNT. 0/1 = no sharding.
SHARD_INDEX=${SHARD_INDEX:-0}
SHARD_COUNT=${SHARD_COUNT:-1}
CKPT_BASE=${CKPT_BASE:-/home/nvidia/aayushi/openpi/checkpoints/pi05_libero_simul_admm_full/${EXP}_${BANK}}

if [[ ! -d "$CKPT_BASE" ]]; then
    echo "Checkpoint base dir not found: $CKPT_BASE" >&2
    exit 1
fi

ALL_STEPS=$(ls "$CKPT_BASE" | grep -E '^[0-9]+$' | sort -n)
# Apply stride: keep line 1, 1+s, 1+2s, ... (every Nth checkpoint, including the first).
STEPS=$(awk -v s="$STEPS_STRIDE" '(NR-1) % s == 0' <<< "$ALL_STEPS")
# Apply shard (round-robin so different shards don't all bunch up).
STEPS=$(awk -v c="$SHARD_COUNT" -v i="$SHARD_INDEX" '(NR-1) % c == i % c' <<< "$STEPS")
echo "Evaluating bank $BANK on port $PORT, GPU $GPU, shard $SHARD_INDEX/$SHARD_COUNT, stride $STEPS_STRIDE"
echo "Steps: $STEPS"

source /home/nvidia/aayushi/openpi/examples/libero/.venv/bin/activate
export PYTHONPATH=${PYTHONPATH:-}:/home/nvidia/aayushi/openpi/third_party/libero

for STEP in $STEPS; do
    OUT_BASE=/home/nvidia/aayushi/openpi/data/libero_full/admm_${BANK}_step${STEP}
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
        --policy.config pi05_libero_simul_admm_full \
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
echo "Done. Results under data/libero_full/admm_${BANK}_step*/"
