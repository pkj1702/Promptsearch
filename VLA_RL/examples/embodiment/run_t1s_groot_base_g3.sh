#!/bin/bash
# 2026-11-09 (user request "gr00t에서 t1s task로 prompt search했던 설정으로 base prompt로 돌려. RL 설정은 다른 gr00t실험과 동일하게. gpu는 3번만"):
# GR00T T1S milk-in-basket BASE-prompt CPG PPO, copy of run_t6_groot_base_g6.sh (v2 scheduler: Ray memory monitor off, save_interval 5,
# keep newest 2 ckpts, retry from latest ckpt, ckpt page-cache dropper, scoped Ray cleanup, fresh wandb run in project delock_cpg_rl).
# cfg libero_t1s_ppo_gr00t_cpg_neg_w2.5_base_g3 (ckpt t1s_orange_juice_delock_lambda0.3/checkpoint-2500_merged, w2.5 neg+full, init 21, eef,
# prompt_override null -> env language "put milk in basket", max_epochs 50), GPU 3, logs logs/t1s_groot_base_g3/{sched,t1sb_a<n>}.log.
# DO NOT edit while running (bash reads incrementally); copy instead.
# Usage: GPU=3 bash examples/embodiment/run_t1s_groot_base_g3.sh   (tmux t1sgbase3)
set -o pipefail
cd "$HOME/RLinf" || exit 1

CFG=${CFG:-libero_t1s_ppo_gr00t_cpg_neg_w2.5_base_g3}
CKPT=${CKPT:-/ICONAS/users/kyungjoon/rlinf_ckpt/t1s_groot_ppo_cpg_neg_w2.5_base_g3/checkpoints}
GPU=${GPU:-3}
OUT=${SCHED_OUT:-"$HOME/RLinf/logs/t1s_groot_base_g3"}
MIN_CKPT_KB=${MIN_CKPT_KB:-2000000}   # a checkpoint counts as complete once >= this size (kB) and stable 3 x 60 s (GR00T ckpt size TBD; pi0.5 was 19 GB)
mkdir -p "$OUT"
LAUNCHER=examples/embodiment/run_t5_groot_train.sh
MAX_RETRY=${MAX_RETRY:-2}
unset WANDB_RUN_ID WANDB_RESUME   # fresh wandb run (project delock_cpg_rl)

# Moderate Ray liveness margins against this box's load spikes (defaults: 60 s GCS reconnect, 2 min keepalive).
export RAY_gcs_rpc_server_reconnect_timeout_s=${RAY_gcs_rpc_server_reconnect_timeout_s:-600}
export RAY_gcs_server_request_timeout_seconds=${RAY_gcs_server_request_timeout_seconds:-300}
export RAY_grpc_client_keepalive_time_ms=${RAY_grpc_client_keepalive_time_ms:-300000}
export RAY_grpc_client_keepalive_timeout_ms=${RAY_grpc_client_keepalive_timeout_ms:-600000}
export RAY_health_check_timeout_ms=${RAY_health_check_timeout_ms:-300000}
export RAY_health_check_failure_threshold=${RAY_health_check_failure_threshold:-10}

# 2026-10-22 03:08 incident: Ray's memory monitor killed our workers at 95% of NODE memory (357/378 GB; other users held ~265 GB,
# ours ~85 GB) at iteration 3, before the first checkpoint (save_interval 10) -> ~1 h lost.  v2: disable the Ray memory monitor
# (the kernel OOM killer / user cgroup MemoryMax 200G remain the backstop), checkpoint every SAVE_INTERVAL iterations and keep only the
# newest KEEP_CKPT complete checkpoints on /ICONAS (older ones are pruned by the cache dropper below).
export RAY_memory_monitor_refresh_ms=0
SAVE_INTERVAL=${SAVE_INTERVAL:-5}
KEEP_CKPT=${KEEP_CKPT:-2}

log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
latest_ckpt() { ls -d "$1"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1 | sed "s|^|$1/global_step_|"; }

ray_reset() {  # 11-05 rule: kill only THIS run's Ray head (temp dir ~/RLinf/ray_tmp) + its workers; never a user-wide `ray stop --force`
    pkill -u "$USER" -f "RLinf/ray_tmp/" 2>/dev/null
    sleep 10; pkill -9 -u "$USER" -f "RLinf/ray_tmp/" 2>/dev/null; pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
}

# ---- checkpoint page-cache dropper: waits for each new global_step_N to be complete (>=18 GB, size stable 3 x 60 s), then fadvise(DONTNEED) ----
cache_dropper() {
    local done_list="$OUT/.cache_dropped"; touch "$done_list"
    while :; do
        for d in $(ls -d "$CKPT"/global_step_* 2>/dev/null); do
            grep -qx "$d" "$done_list" && continue
            local prev=-1 cur stable=0
            while :; do
                cur=$(du -sk "$d" 2>/dev/null | cut -f1)
                if [ "$cur" = "$prev" ] && [ "${cur:-0}" -ge "$MIN_CKPT_KB" ]; then stable=$((stable+1)); else stable=0; fi
                [ "$stable" -ge 3 ] && break
                prev=$cur; sleep 60
            done
            python3 - "$d" <<'PY'
import os, sys
for root, _, files in os.walk(sys.argv[1]):
    for f in files:
        p = os.path.join(root, f)
        try:
            fd = os.open(p, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass
PY
            echo "$d" >> "$done_list"
            log "cache dropped for $d ($(du -sh "$d" | cut -f1)); memory.current=$(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
            for old in $(grep -h global_step_ "$done_list" | sed 's/.*global_step_//' | sort -n | head -n -"$KEEP_CKPT" | sed "s|^|$CKPT/global_step_|"); do
                [ -d "$old" ] && { rm -rf "$old"; log "pruned old checkpoint $old (keeping newest $KEEP_CKPT complete ckpts)"; }
            done
        done
        sleep 120
    done
}
cache_dropper &
DROPPER_PID=$!
trap 'kill $DROPPER_PID 2>/dev/null' EXIT

run_train() {  # run_train <logfile> [overrides...]
    local logf=$1; shift 1
    log "START gpu=$GPU cfg=$CFG overrides='$*' log=$logf"
    CUDA_VISIBLE_DEVICES=$GPU bash "$LAUNCHER" "$CFG" "$@" > "$logf" 2>&1
    local rc=$?
    log "END   gpu=$GPU cfg=$CFG rc=$rc"
    return $rc
}

log "=== GR00T T1S CPG BASE-prompt run 'put milk in basket' (search setting l0.3/s2500/w2.5/i21, T6/T2ZW PPO recipe; GPU $GPU, cfg $CFG, to max_epochs=50) ==="
attempt=0
while :; do
    ck=$(latest_ckpt "$CKPT")
    if [ -n "$ck" ]; then run_train "$OUT/t1sb_a${attempt}.log" "runner.save_interval=$SAVE_INTERVAL" "runner.resume_dir=$ck"
    else                 run_train "$OUT/t1sb_a${attempt}.log" "runner.save_interval=$SAVE_INTERVAL"; fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP after $attempt attempts (rc=$rc)"; break; fi
    log "RETRY $attempt/$MAX_RETRY (rc=$rc): resetting Ray and restarting from latest ckpt"
    ray_reset
done
log "=== DONE rc=$rc. ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ') ==="
