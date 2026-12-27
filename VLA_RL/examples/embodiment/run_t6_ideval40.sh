#!/bin/bash
# 2026-10-14 19:20 (user request): in-distribution (left-plate, "put white mug on left plate", no CPG) evaluation,
# 40 episodes each (20 envs x 2 epochs, ordered init states 0..39), sequential on GPU 5 with the eval-only launcher.
# Order: matched step-30 comparison of the 4 training variants, then the final ckpts, then the original DeLock ckpt.
# tmux t6ideval. DO NOT edit while running.
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t6_ideval40
GPU=${GPU:-5}; PORT=${PORT:-6400}
EVALS="null_detach_s30 null_full_s30 neg_detach_s30 neg_full_s30 null_detach_s40 null_full_s40 neg_detach_s50 base"
log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
cleanup_ray() { ( source .venv/bin/activate && ray stop --force ) >/dev/null 2>&1; sleep 5; pkill -9 -u "$USER" -f "^ray:[:]" 2>/dev/null; sleep 3; }
printf "name\tsuccess_once\tsuccess_at_end\tn\tepisode_len\tlog_dir\n" > "$OUT/results.tsv"
for name in $EVALS; do
    cfg=eval_t6_leftplate40_${name}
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
