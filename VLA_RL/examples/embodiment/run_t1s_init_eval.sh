#!/bin/bash
# 2026-11-04: eval-only of the UNTRAINED T1S ckpt with the searched prompt (deterministic flow-ODE eval), 48 episodes on GPU 5. tmux t1sinit5.
set -o pipefail
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-token}   # 11-04: Ray 2.59 head auto-enables token auth (~/.ray/auth_token exists) but the eval client under RAY_ADDRESS did not -> InvalidAuthToken loop; pin both sides to token
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t1s_init_eval
GPU=${GPU:-5}; PORT=${PORT:-6451}
EVALS=${EVALS:-"cis_init_ode"}
mkdir -p "$OUT"
log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
# 2026-11-05: `ray stop --force` + pkill "^ray::" killed the concurrent T2ZW GR00T PPO run's Ray head/GCS 3x (02:53, 03:51, 04:10,
# logs/t2zw_groot_g3/run1_killed_by_t1s_eval).  Kill only THIS eval's Ray processes: every raylet/gcs_server/dashboard/worker of the
# dedicated head carries its temp dir (ray_tmp_eval_$PORT) in its cmdline; never run a user-wide `ray stop --force` while a training run is up.
cleanup_ray() { pkill -u "$USER" -f "ray_tmp_eval_${PORT}/" 2>/dev/null; sleep 5; pkill -9 -u "$USER" -f "ray_tmp_eval_${PORT}/" 2>/dev/null; sleep 3; }
[ -f "$OUT/results.tsv" ] || printf "name\tsuccess_once\tsuccess_at_end\tn\tepisode_len\tlog_dir\n" > "$OUT/results.tsv"
for name in $EVALS; do
    cfg=eval_t1s_${name}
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
