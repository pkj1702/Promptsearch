#!/bin/bash
# 2026-10-24 (user request): failure-mode comparison eval of the pi0.5 T6 neg+full step-50 ckpts (searched prompt vs base prompt),
# 40 episodes each (20 envs x 2 epochs, init 55) WITH CPG + eval videos (per-episode outcomes in eval_episodes_rank0.jsonl),
# sequential on GPU 6 with the eval-only launcher. tmux t6fail40. DO NOT edit while running.
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t6_fail40
GPU=${GPU:-6}; PORT=${PORT:-6430}
EVALS=${EVALS:-"neg_full_s50 neg_base_s50"}
mkdir -p "$OUT"
log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
cleanup_ray() { ( source .venv/bin/activate && ray stop --force ) >/dev/null 2>&1; sleep 5; pkill -9 -u "$USER" -f "^ray:[:]" 2>/dev/null; sleep 3; }
[ -f "$OUT/results.tsv" ] || printf "name\tsuccess_once\tsuccess_at_end\tn\tepisode_len\tlog_dir\n" > "$OUT/results.tsv"
for name in $EVALS; do
    cfg=eval_t6_fail40_${name}
    for attempt in 0 1; do
        log "START $name (attempt $attempt) gpu=$GPU"
        before=$(date +%s)
        CUDA_VISIBLE_DEVICES=$GPU RAY_PORT=$PORT bash examples/embodiment/run_t6_eval.sh "$cfg" > "$OUT/${name}_a${attempt}.log" 2>&1
        rc=$?
        ld=$(ls -dt logs/*-${cfg} 2>/dev/null | head -1)
        if [ -f "$ld/eval_result.json" ]; then
            python3 - "$name" "$ld" >> "$OUT/results.tsv" <<'PY'
import json,sys
name,ld=sys.argv[1],sys.argv[2]; m=json.load(open(f"{ld}/eval_result.json"))["metrics"]
print(f"{name}\t{m['success_once']:.4f}\t{m['success_at_end']:.4f}\t{m['num_trajectories']}\t{m['episode_len']:.1f}\t{ld}")
PY
            log "DONE  $name rc=$rc $(( $(date +%s) - before ))s -> $(tail -1 "$OUT/results.tsv" | cut -f2-4)"
            cleanup_ray; break
        fi
        log "FAIL  $name rc=$rc (no eval_result.json in $ld); resetting Ray"
        cleanup_ray
    done
done
log "=== all evals finished ==="; cat "$OUT/results.tsv"
