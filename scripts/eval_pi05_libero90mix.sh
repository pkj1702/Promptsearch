#!/usr/bin/env bash
# Evaluate a pi0.5 libero90mix checkpoint on the 120-task curriculum of
# scripts/train_pi05_taco_libero90mix.py:
#
#   * pretrain-117: 27 LIBERO-40 tasks (goal/object/spatial minus the 3 per-suite
#     PRETRAIN_HOLDOUT_TASKS) + all 90 LIBERO-90 tasks
#   * finetune-3:   the 3 LIBERO-10 tasks (DEFAULT_FINETUNE_TASKS)
#
# Task lists are imported from the training script itself, so the eval split can never
# silently diverge from what training used. Matching is by task LANGUAGE string, never
# by task number (the benchmark's within-suite task_id is a permutation of the dataset's
# task_index — see scripts/libero_task_split.py).
#
# Serves the checkpoint with scripts/serve_policy.py, runs examples/libero/main.py over
# the suites, then aggregates into pretrain-117 / finetune-3 / overall-120 success rates.
#
# Usage:
#   ./scripts/eval_pi05_libero90mix.sh [CONFIG] CKPT_DIR
#
#   # full 120-task eval, 10 trials/task on GPU 0:
#   GPU=0 PORT=8000 TRIALS=10 LABEL=pi05_l90mix_taco_3task \
#     ./scripts/eval_pi05_libero90mix.sh pi05_libero90mix_taco \
#     /data/aayushi/checkpoints/pi05_libero90mix_taco/pi05_l90mix_taco_3task/19999
#
#   # only the 117 pretrain tasks / only the 3 finetune tasks:
#   EVAL_SET=pretrain ./scripts/eval_pi05_libero90mix.sh ...
#   EVAL_SET=finetune ./scripts/eval_pi05_libero90mix.sh ...

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${1:-pi05_libero90mix_taco}"
CKPT_DIR="${2:?usage: eval_pi05_libero90mix.sh [CONFIG] CKPT_DIR}"

GPU="${GPU:-0}"
PORT="${PORT:-8000}"
TRIALS="${TRIALS:-10}"
SEED="${SEED:-7}"
LABEL="${LABEL:-$(basename "$(dirname "$CKPT_DIR")")_$(basename "$CKPT_DIR")}"
OUT_ROOT="${OUT_ROOT:-data/libero_eval}"
OUT_BASE="$OUT_ROOT/$LABEL"

EVAL_SET="${EVAL_SET:-all}"          # all (120) | pretrain (117) | finetune (3)

LIBERO_VENV="${LIBERO_VENV:-$REPO_ROOT/examples/libero/.venv}"

# suite -> which keep-languages file to pass (empty = evaluate the whole suite)
PRETRAIN40_SUITES=(libero_goal libero_object libero_spatial)
case "$EVAL_SET" in
    all)      SUITES=("${PRETRAIN40_SUITES[@]}" libero_90 libero_10) ;;
    pretrain) SUITES=("${PRETRAIN40_SUITES[@]}" libero_90) ;;
    finetune) SUITES=(libero_10) ;;
    *) echo "FATAL: EVAL_SET must be all|pretrain|finetune, got '$EVAL_SET'" >&2; exit 1 ;;
esac

mkdir -p "$OUT_BASE"
echo "=== LIBERO-90-mix 120-task eval ==="
echo "  config=$CONFIG  ckpt=$CKPT_DIR"
echo "  label=$LABEL  gpu=$GPU  port=$PORT  trials/task=$TRIALS  eval_set=$EVAL_SET"
echo "  suites: ${SUITES[*]}"
echo "  out=$OUT_BASE"

# --- Derive keep-language files from the TRAINING script (single source of truth) ------
# pretrain27: goal/object/spatial task strings minus PRETRAIN_HOLDOUT_TASKS (27 strings,
# filters the three LIBERO-40 suites). finetune3: DEFAULT_FINETUNE_TASKS (3 strings,
# filters libero_10). libero_90 runs unfiltered (all 90 tasks are pretrain tasks).
PRETRAIN_KEEP="$OUT_BASE/keep_pretrain27.json"
FINETUNE_KEEP="$OUT_BASE/keep_finetune3.json"
echo "Deriving task languages from train_pi05_taco_libero90mix.py ..."
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled \
    uv run python - "$PRETRAIN_KEEP" "$FINETUNE_KEEP" <<'PY'
import json
import sys

sys.path.insert(0, "scripts")
from train_pi05_taco_libero90mix import DEFAULT_FINETUNE_TASKS, pretrain_task_strings

out_pre, out_ft = sys.argv[1], sys.argv[2]
pre = list(pretrain_task_strings())
assert len(pre) == 27, f"expected 27 pretrain LIBERO-40 tasks, got {len(pre)}"
with open(out_pre, "w") as f:
    json.dump(pre, f, indent=2)
with open(out_ft, "w") as f:
    json.dump(list(DEFAULT_FINETUNE_TASKS), f, indent=2)
print(f"wrote {len(pre)} pretrain-LIBERO40 + {len(DEFAULT_FINETUNE_TASKS)} finetune task languages")
PY

# --- (a) Pre-flight: refuse to start if the port is already in use --------------------
# Otherwise the readiness probe would connect to a STALE/other server and we'd silently
# evaluate the WRONG checkpoint (cross-talk). Fail loudly and tell the user to pick a port.
if (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
    echo "FATAL: port $PORT is already in use — another server is listening there." >&2
    echo "       Pick a free port, e.g.  PORT=$((PORT + 1))  ./scripts/eval_pi05_libero90mix.sh ..." >&2
    exit 1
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
# (b) Probe the HTTP /healthz endpoint with curl instead of a bare /dev/tcp connect. A raw
# TCP open-and-close makes the websockets server log a spurious "opening handshake failed /
# line without CRLF" traceback; a well-formed GET /healthz avoids it. /healthz only answers
# once the policy has finished loading, so this is also a true readiness signal.
UP=0
for _ in $(seq 1 120); do
    # Fail fast if the server process died (e.g. bad checkpoint path) instead of falsely
    # reporting "server up" by connecting to some other listener.
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "FATAL: policy server (pid $SERVER_PID) exited before becoming ready." >&2
        echo "       Check the checkpoint path ($CKPT_DIR) and the server output above." >&2
        exit 1
    fi
    if curl -sf -o /dev/null "http://127.0.0.1:$PORT/healthz" 2>/dev/null; then echo "server up"; UP=1; break; fi
    sleep 5
done
[[ "$UP" == 1 ]] || { echo "FATAL: server did not become ready within timeout." >&2; exit 1; }

# (c) Assert the server answering on $PORT is OURS — i.e. the process listening there was
# launched with our --policy.dir. Guards against a race where another eval grabbed the port
# between the pre-flight check and our bind, which would silently evaluate the wrong ckpt.
LISTEN_PIDS=$(ss -ltnp 2>/dev/null | awk -v p=":$PORT\$" '$4 ~ p' | grep -oE 'pid=[0-9]+' | grep -oE '[0-9]+' | sort -u)
if [[ -z "$LISTEN_PIDS" ]]; then
    echo "WARNING: could not identify the process listening on $PORT (ss unavailable?); skipping checkpoint-match check." >&2
else
    MATCH=0
    for pid in $LISTEN_PIDS; do
        if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -qF -- "--policy.dir $CKPT_DIR"; then MATCH=1; break; fi
    done
    if [[ "$MATCH" != 1 ]]; then
        echo "FATAL: server on port $PORT is NOT serving $CKPT_DIR (listener pids: $LISTEN_PIDS)." >&2
        echo "       Refusing to eval the wrong checkpoint. Use a dedicated free PORT=." >&2
        exit 1
    fi
    echo "verified: server on port $PORT is serving $CKPT_DIR"
fi

# --- Run the suites ----------------------------------------------------------
# shellcheck disable=SC1091
source "$LIBERO_VENV/bin/activate"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT/third_party/libero"

for SUITE in "${SUITES[@]}"; do
    KEEP_ARG=()
    case "$SUITE" in
        libero_goal|libero_object|libero_spatial) KEEP_ARG=(--args.task-descriptions-file "$PRETRAIN_KEEP") ;;
        libero_10)                                KEEP_ARG=(--args.task-descriptions-file "$FINETUNE_KEEP") ;;
        libero_90)                                ;;  # all 90 tasks
    esac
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

# --- Aggregate: pretrain-117 / finetune-3 / overall-120 ----------------------
python - "$OUT_BASE" "${SUITES[@]}" <<'PY'
import json
import pathlib
import sys

out_base = pathlib.Path(sys.argv[1])
suites = sys.argv[2:]
# suite -> (group, expected number of tasks after filtering)
GROUPS = {
    "libero_goal": ("pretrain117", 9),
    "libero_object": ("pretrain117", 9),
    "libero_spatial": ("pretrain117", 9),
    "libero_90": ("pretrain117", 90),
    "libero_10": ("finetune3", 3),
}
totals = {"pretrain117": [0, 0], "finetune3": [0, 0]}  # group -> [successes, episodes]
print("\n================  LIBERO-90-mix 120-task results  ================")
for suite in suites:
    p = out_base / suite / f"results_{suite}.json"
    if not p.exists():
        print(f"  {suite:<16} MISSING ({p})")
        continue
    r = json.loads(p.read_text())
    s, e = r["total_successes"], r["total_episodes"]
    group, expected = GROUPS[suite]
    n_tasks = len(r["per_task"])
    warn = "" if n_tasks == expected else f"  !! expected {expected} tasks"
    totals[group][0] += s
    totals[group][1] += e
    rate = f"{s / e:.3f}" if e else "n/a"
    print(f"  {suite:<16} {s:>4}/{e:<4}  rate={rate}  ({n_tasks} tasks){warn}")
print("------------------------------------------------------------------")
summary = {}
tot_s = tot_e = 0
for group, (s, e) in totals.items():
    tot_s += s
    tot_e += e
    summary[group] = {"successes": s, "episodes": e, "success_rate": (s / e) if e else None}
    rate = f"{s / e:.4f}" if e else "n/a (not evaluated)"
    print(f"  {group:<12} {s:>4}/{e:<5} success_rate={rate}")
overall = f"{tot_s / tot_e:.4f}" if tot_e else "n/a"
print(f"  overall-120  {tot_s}/{tot_e}  success_rate={overall}")
print("==================================================================")
summary["overall"] = {"successes": tot_s, "episodes": tot_e,
                      "success_rate": (tot_s / tot_e) if tot_e else None}
(out_base / "summary.json").write_text(json.dumps(summary, indent=2))
PY
echo "Wrote $OUT_BASE/summary.json"
