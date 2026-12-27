#!/bin/bash
# 2026-11-05 (user: "t1s searched 돌려봐봐 그럼. 5번 gpu만 써서"): rerun of run_t1s_pi05_w15_cis_ue1_g6.sh after the .venv MuJoCo 3.8.1 -> 3.2.3 downgrade
# (same searched prompt / CPG / noise / ue1 / init 21; only CFG/CKPT/OUT names -> _cis_ue1_mj323_g5, GPU default 5, ray_reset scoped to this head).
# NOTE: the inner launcher run_t6_cpg_gpu3.sh still runs a user-wide `ray stop --force` before `ray start` -> do not start this while another of my Ray jobs is up.
# DO NOT edit while running (bash reads incrementally); copy instead.  Usage: GPU=5 MAX_EPOCHS=40 bash examples/embodiment/run_t1s_pi05_w15_cis_ue1_mj323_g5.sh   (tmux t1sw15cmj5)
# DO NOT edit while running (bash reads incrementally); copy instead.  Usage: MAX_EPOCHS=40 bash examples/embodiment/run_t1s_pi05_w15_base_ue1_g5.sh   (tmux t1sw15g5)
set -o pipefail
cd "$HOME/RLinf" || exit 1

CFG=libero_t1s_ppo_openpi_pi05_cpg_neg_w1.5_cis_ue1_mj323_g5
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t1s_pi05_ppo_cpg_neg_w1.5_cis_ue1_mj323_g5/checkpoints
GPU=${GPU:-"5"}
MAX_EPOCHS=${MAX_EPOCHS:-40}
OUT=${SCHED_OUT:-"$HOME/RLinf/logs/t1s_pi05_w15_cis_ue1_mj323_g5"}
mkdir -p "$OUT"
LAUNCHER=examples/embodiment/run_t6_cpg_gpu3.sh
MAX_RETRY=${MAX_RETRY:-2}
if [ -n "$WANDB_RUN_ID" ]; then export WANDB_RUN_ID WANDB_RESUME=${WANDB_RESUME:-allow}; else unset WANDB_RUN_ID WANDB_RESUME; fi   # 11-03: explicit id (self-heal resume) continues that wandb run; otherwise fresh run (project delock_cpg_rl)

# Moderate Ray liveness margins against this box's load spikes (defaults: 60 s GCS reconnect, 2 min keepalive).
export RAY_gcs_rpc_server_reconnect_timeout_s=${RAY_gcs_rpc_server_reconnect_timeout_s:-600}
export RAY_gcs_server_request_timeout_seconds=${RAY_gcs_server_request_timeout_seconds:-300}
export RAY_grpc_client_keepalive_time_ms=${RAY_grpc_client_keepalive_time_ms:-300000}
export RAY_grpc_client_keepalive_timeout_ms=${RAY_grpc_client_keepalive_timeout_ms:-600000}
export RAY_health_check_timeout_ms=${RAY_health_check_timeout_ms:-300000}
export RAY_health_check_failure_threshold=${RAY_health_check_failure_threshold:-10}
export RAY_memory_monitor_refresh_ms=0   # 10-22 incident: Ray's node-level memory monitor killed our workers at 95% node RAM

log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
latest_ckpt() { ls -d "$1"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1 | sed "s|^|$1/global_step_|"; }

ray_reset() {  # 11-05: kill only THIS run's Ray head (temp dir ~/RLinf/ray_tmp) + its workers; never a user-wide `ray stop --force` (killed a concurrent run's GCS on 11-05)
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
                if [ "$cur" = "$prev" ] && [ "${cur:-0}" -ge 18000000 ]; then stable=$((stable+1)); else stable=0; fi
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

log "=== pi0.5 T1S SEARCHED prompt (MuJoCo 3.2.3 rerun) 'move milk completely inside basket' (noex run2 best) neg+full w1.5 two-view mb16 gamma0.99 horizon400 noise0.5 update_epoch1 critic_warmup120 CPG run (GPU $GPU, cfg $CFG, to max_epochs=$MAX_EPOCHS, wandb ${WANDB_RUN_ID:-fresh}) ==="
attempt=0
while :; do
    ck=$(latest_ckpt "$CKPT")
    if [ -z "$ck" ]; then run_train "$OUT/cis_a${attempt}.log" "runner.max_epochs=$MAX_EPOCHS"
    else
        if [ "$(basename "$ck" | sed 's/global_step_//')" -ge "$MAX_EPOCHS" ]; then log "nothing to do: latest ckpt $ck >= max_epochs $MAX_EPOCHS"; rc=0; break; fi
        run_train "$OUT/cis_a${attempt}.log" "runner.resume_dir=$ck" "runner.max_epochs=$MAX_EPOCHS"
    fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP after $attempt attempts (rc=$rc)"; break; fi
    wid=$(tr '\r' '\n' < "$OUT/cis_a$((attempt-1)).log" 2>/dev/null | grep -oE "wandb.ai/[^ ]*/runs/[a-z0-9]+" | tail -1 | sed 's|.*/runs/||')
    if [ -n "$wid" ]; then export WANDB_RUN_ID=$wid WANDB_RESUME=allow; log "retry continues wandb run $wid (re-executed steps below the last logged step are dropped by wandb)"; fi   # 11-03: launcher retries used to open a fresh wandb run
    log "RETRY $attempt/$MAX_RETRY (rc=$rc): resetting Ray and restarting from latest ckpt"
    ray_reset
done
log "=== DONE rc=$rc. ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ') ==="
