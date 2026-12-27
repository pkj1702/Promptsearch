#!/bin/bash
# 2026-10-27 (user request): RESUME the T5 BASE-prompt run from global_step_20 to 30 with RAY_worker_niceness=0 (copy of run_t5_pi05_base_n05_g4.sh; MAX_EPOCHS 30, fresh wandb run for the resumed segment because the original run l5b7xmn3 already holds steps up to 27 and wandb drops lower steps).
# Copy of run_t6_negfull_resume50_g6.sh (retry from latest ckpt up to MAX_RETRY, 19 GB ckpt page-cache dropper) but a FRESH run
# (no ckpt -> start from scratch; later attempts resume) with a NEW wandb run. GPU="4" -> launcher exports
# CUDA_VISIBLE_DEVICES=4,6 and RLINF_PHYSICAL_ACCELERATORS=4,6 (2 logical GPUs: env/rollout/actor x2, 8 envs per env worker).
# DO NOT edit while running (bash reads incrementally); copy instead.  Usage: bash examples/embodiment/run_t5_pi05_base_n05_g4_r30.sh   (inside run_t5_restart_chain.sh)
# 2026-10-27 mb32 variant: actor.micro_batch_size 16 -> 32 (same global batch 256 -> same optimizer steps; halves the
# per-sample kernel-launch/CPU overhead that dominated the training phase on the contended node), NUMA-bound launcher.
set -o pipefail
cd "$HOME/RLinf" || exit 1

CFG=libero_t5_ppo_openpi_pi05_cpg_neg_w2.5_base_n05_g4
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w2.5_base_n05_g4/checkpoints
GPU=${GPU:-"4"}
MAX_EPOCHS=${MAX_EPOCHS:-30}
OUT=${SCHED_OUT:-"$HOME/RLinf/logs/t5_pi05_base_n05_g4"}
mkdir -p "$OUT"
LAUNCHER=examples/embodiment/run_t6_cpg_gpu3_numa.sh   # NUMA-bound + JAXTYPING_DISABLE launcher (10-27)
MAX_RETRY=${MAX_RETRY:-2}
unset WANDB_RUN_ID WANDB_RESUME   # fresh wandb run (project delock_cpg_rl)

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

ray_reset() {  # single head on this box is ours: stop it and any stray workers
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1
    sleep 10; pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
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

log "=== pi0.5 T5 BASE prompt 'open upper microwave' neg+full w2.5 noise0.5 CPG run (GPU $GPU, cfg $CFG, to max_epochs=$MAX_EPOCHS, RESUME from latest ckpt, fresh wandb, RAY_worker_niceness=${RAY_worker_niceness:-0}) ==="
attempt=0
while :; do
    ck=$(latest_ckpt "$CKPT")
    if [ -z "$ck" ]; then run_train "$OUT/base_r${attempt}.log" "runner.max_epochs=$MAX_EPOCHS" "actor.micro_batch_size=${MICRO_BS:-32}"
    else
        if [ "$(basename "$ck" | sed 's/global_step_//')" -ge "$MAX_EPOCHS" ]; then log "nothing to do: latest ckpt $ck >= max_epochs $MAX_EPOCHS"; rc=0; break; fi
        run_train "$OUT/base_r${attempt}.log" "runner.resume_dir=$ck" "runner.max_epochs=$MAX_EPOCHS" "actor.micro_batch_size=${MICRO_BS:-32}"
    fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP after $attempt attempts (rc=$rc)"; break; fi
    log "RETRY $attempt/$MAX_RETRY (rc=$rc): resetting Ray and restarting from latest ckpt"
    ray_reset
done
log "=== DONE rc=$rc. ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ') ==="
