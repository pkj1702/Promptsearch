#!/bin/bash
# 2026-11-02 01:0x (user: "6번이 아니라 5번만 써"): single-GPU (GPU 5) RESUME, copy of run_t3_pi05_w40_set_ue1_g6_resume.sh (GPU 6 attempt killed at 01:01 before its first iteration)
# -- same CFG (component_placement "all" -> 1 visible GPU), same CKPT dir (latest_ckpt() -> runner.resume_dir, model+optimizer+lr via dcp),
# log dir logs/t3_pi05_w40_set_ue1_g5, log set_g5_a{N}.log, wandb run ybki1h4j continued.  Launched by run_t3_set_switch_g6_chain.sh after global_step_10.
# Original header:  T3 bowl stacking SEARCHED prompt "set gray bowl onto white bowl" (prompt_override; noex w4.0 5-run best) + trained negative, CPG w=4.0 (noex 5-run search setting), noise 0.5,
# update_epoch 1, two-view ckpt, mb16, MAX_EPOCHS 40, GPUs 5+6.  config libero_t3_ppo_openpi_pi05_cpg_neg_w4.0_set_ue1_g56.yaml.
# Copy of run_t5_pi05_w175_base_ue1_g56.sh with CFG/CKPT/OUT/log names changed (same 2-GPU launcher run_t6_cpg_gpu3.sh, retry, cache dropper, fresh wandb).
# same as the 10-25 wide_n05_g46 run).  Retry from latest ckpt up to MAX_RETRY, ckpt page-cache dropper, FRESH wandb run (project delock_cpg_rl).
# DO NOT edit while running (bash reads incrementally); copy instead.  Usage: GPU=5 MAX_EPOCHS=40 bash examples/embodiment/run_t3_pi05_w40_set_ue1_g5_resume.sh   (tmux t3w40sg5)
set -o pipefail
cd "$HOME/RLinf" || exit 1

CFG=libero_t3_ppo_openpi_pi05_cpg_neg_w4.0_set_ue1_g56
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t3_pi05_ppo_cpg_neg_w4.0_set_ue1_g56/checkpoints
GPU=${GPU:-"5"}
MAX_EPOCHS=${MAX_EPOCHS:-40}
OUT=${SCHED_OUT:-"$HOME/RLinf/logs/t3_pi05_w40_set_ue1_g5"}
mkdir -p "$OUT"
LAUNCHER=examples/embodiment/run_t6_cpg_gpu3.sh
MAX_RETRY=${MAX_RETRY:-2}
# wandb: CONTINUE the original set run ybki1h4j (steps 0..9 on GPUs 5+6) instead of a fresh run; RLinf wandb.init() passes no id, so the env vars apply
# (precedent run_t6_groot_g6_resume_wb.sh).  Resume starts at global_step 10, so no step overlap with the logged 0..9.
export WANDB_RUN_ID=${WANDB_RUN_ID:-ybki1h4j} WANDB_RESUME=${WANDB_RESUME:-allow}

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

log "=== pi0.5 T3 SEARCHED prompt 'set gray bowl onto white bowl' neg+full w4.0 two-view mb16 gamma0.99 horizon400 noise0.5 update_epoch1 critic_warmup120 CPG run (GPU $GPU single-GPU RESUME from latest ckpt, cfg $CFG, to max_epochs=$MAX_EPOCHS, wandb ybki1h4j continued) ==="
attempt=0
while :; do
    ck=$(latest_ckpt "$CKPT")
    if [ -z "$ck" ]; then run_train "$OUT/set_g5_a${attempt}.log" "runner.max_epochs=$MAX_EPOCHS"
    else
        if [ "$(basename "$ck" | sed 's/global_step_//')" -ge "$MAX_EPOCHS" ]; then log "nothing to do: latest ckpt $ck >= max_epochs $MAX_EPOCHS"; rc=0; break; fi
        run_train "$OUT/set_g5_a${attempt}.log" "runner.resume_dir=$ck" "runner.max_epochs=$MAX_EPOCHS"
    fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP after $attempt attempts (rc=$rc)"; break; fi
    log "RETRY $attempt/$MAX_RETRY (rc=$rc): resetting Ray and restarting from latest ckpt"
    ray_reset
done
log "=== DONE rc=$rc. ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ') ==="
