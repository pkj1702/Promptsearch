#!/usr/bin/env bash
# Evaluate a pi0.5 checkpoint on LIBERO-40 (all 4 suites) on THIS machine.
#
# Serves the checkpoint with scripts/serve_policy.py, runs examples/libero/main.py over
# the four suites (libero_spatial / libero_object / libero_goal / libero_10), then
# aggregates the four results_<suite>.json into a single LIBERO-40 success rate.
#
# Split-aware eval (IMPORTANT): the LIBERO benchmark's within-suite task_id is a
# PERMUTATION of the LeRobot dataset's task_index, so a pretrain/holdout split can only
# be applied by matching task *language strings*. Set EVAL_SET=pretrain|holdout and this
# script derives the same split as training (scripts/libero_task_split.py, the single
# source of truth) and restricts eval to those task languages. EVAL_SET=all (default)
# evaluates all 40 tasks.
#
# Usage:
#   ./scripts/eval_pi05_libero40.sh [CONFIG] [CKPT_DIR]
#
#   # pi0.5 base (downloaded), full LIBERO-40, 10 trials/task on GPU 0:
#   GPU=0 PORT=8000 TRIALS=10 LABEL=pi05_base \
#     ./scripts/eval_pi05_libero40.sh pi05_libero ~/.cache/openpi/openpi-assets/checkpoints/pi05_base
#
#   # pi0.5 LIBERO-finetuned asset (auto-downloads), full LIBERO-40:
#   GPU=0 PORT=8001 TRIALS=10 LABEL=pi05_libero \
#     ./scripts/eval_pi05_libero40.sh pi05_libero gs://openpi-assets/checkpoints/pi05_libero
#
#   # Only the held-out 8 tasks of an 8/suite seed-7 split (for TACO finetune ckpts):
#   EVAL_SET=holdout SPLIT_SEED=7 TASKS_PER_SUITE=8 GPU=0 LABEL=taco_holdout \
#     ./scripts/eval_pi05_libero40.sh pi05_libero_taco ./checkpoints/pi05_libero_taco/<exp>/<step>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${1:-pi05_libero}"
CKPT_DIR="${2:-$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_base}"

GPU="${GPU:-0}"
PORT="${PORT:-8000}"
TRIALS="${TRIALS:-10}"
SEED="${SEED:-7}"
LABEL="${LABEL:-$(basename "$CKPT_DIR")}"
OUT_ROOT="${OUT_ROOT:-data/libero_eval}"
OUT_BASE="$OUT_ROOT/$LABEL"

EVAL_SET="${EVAL_SET:-all}"          # all | pretrain | holdout
SPLIT_SEED="${SPLIT_SEED:-7}"
TASKS_PER_SUITE="${TASKS_PER_SUITE:-8}"
REPO_ID="${REPO_ID:-physical-intelligence/libero}"

LIBERO_VENV="${LIBERO_VENV:-$REPO_ROOT/examples/libero/.venv}"
SUITES=(libero_spatial libero_object libero_goal libero_10)

mkdir -p "$OUT_BASE"
echo "=== LIBERO-40 eval ==="
echo "  config=$CONFIG  ckpt=$CKPT_DIR"
echo "  label=$LABEL  gpu=$GPU  port=$PORT  trials/task=$TRIALS  eval_set=$EVAL_SET"
echo "  out=$OUT_BASE"

# --- Optional split-aware language filter -----------------------------------
KEEP_ARG=()
if [[ "$EVAL_SET" != "all" ]]; then
    KEEP_FILE="$OUT_BASE/keep_languages.json"
    echo "Deriving $EVAL_SET task languages (seed=$SPLIT_SEED, $TASKS_PER_SUITE/suite) -> $KEEP_FILE"
    uv run python - "$EVAL_SET" "$SPLIT_SEED" "$TASKS_PER_SUITE" "$REPO_ID" "$KEEP_FILE" <<'PY'
import json
import sys

sys.path.insert(0, "scripts")
from libero_task_split import sample_pretrain_tasks, task_strings_for_ids

eval_set, seed, nps, repo_id, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
pretrain, holdout = sample_pretrain_tasks(nps, seed)
ids = pretrain if eval_set == "pretrain" else holdout
langs = list(task_strings_for_ids(repo_id, ids))
with open(out, "w") as f:
    json.dump(langs, f, indent=2)
print(f"wrote {len(langs)} task languages for eval_set={eval_set}")
PY
    KEEP_ARG=(--args.task-descriptions-file "$KEEP_FILE")
fi

# --- Launch policy server ---------------------------------------------------
echo "Starting policy server on port $PORT ..."
XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 CUDA_VISIBLE_DEVICES="$GPU" \
    uv run scripts/serve_policy.py \
    --port "$PORT" --env LIBERO \
    policy:checkpoint \
    --policy.config "$CONFIG" \
    --policy.dir "$CKPT_DIR" &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true' EXIT

echo "Waiting for server to come up (may download the checkpoint on first run) ..."
for _ in $(seq 1 120); do
    if (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then echo "server up"; break; fi
    sleep 5
done

# --- Run the four suites ----------------------------------------------------
# shellcheck disable=SC1091
source "$LIBERO_VENV/bin/activate"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT/third_party/libero"

for SUITE in "${SUITES[@]}"; do
    echo "=== suite: $SUITE ==="
    CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_GL=egl \
        python examples/libero/main.py \
        --args.task-suite-name "$SUITE" \
        --args.num-trials-per-task "$TRIALS" \
        --args.port "$PORT" \
        --args.seed "$SEED" \
        --args.video-out-path "$OUT_BASE/$SUITE" \
        "${KEEP_ARG[@]}"
done

# --- Aggregate across suites -> LIBERO-40 -----------------------------------
python - "$OUT_BASE" "${SUITES[@]}" <<'PY'
import json
import pathlib
import sys

out_base = pathlib.Path(sys.argv[1])
suites = sys.argv[2:]
tot_s = tot_e = 0
print("\n================  LIBERO-40 results  ================")
for suite in suites:
    p = out_base / suite / f"results_{suite}.json"
    if not p.exists():
        print(f"  {suite:<16} MISSING ({p})")
        continue
    r = json.loads(p.read_text())
    s, e = r["total_successes"], r["total_episodes"]
    tot_s += s
    tot_e += e
    rate = f"{s / e:.3f}" if e else "n/a"
    print(f"  {suite:<16} {s:>4}/{e:<4}  rate={rate}  ({len(r['per_task'])} tasks)")
print("-----------------------------------------------------")
overall = f"{tot_s / tot_e:.4f}" if tot_e else "n/a"
print(f"  LIBERO-40 overall {tot_s}/{tot_e}  success_rate={overall}")
print("=====================================================")
(out_base / "summary.json").write_text(
    json.dumps({"total_successes": tot_s, "total_episodes": tot_e,
                "success_rate": (tot_s / tot_e) if tot_e else None}, indent=2)
)
PY
echo "Wrote $OUT_BASE/summary.json"
