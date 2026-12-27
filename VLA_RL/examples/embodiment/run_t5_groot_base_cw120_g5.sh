#!/bin/bash
# 2026-10-18 (user request): GR00T N1.5 T5 upper-microwave CPG PPO (negative-prompt method, w3.0) on GPU 5 only (GPU 6 taken by another user on 10-19).
# 2026-10-19 19:30: BASE-prompt variant (config *_base_g5, prompt_override null); copy of run_t5_groot_g5.sh.
# 2026-10-20: critic-warmup variant (config *_base_cw120_g5); started by the chain script t5_after_base_chain.sh.
# Copy of run_t6_base_g4.sh: config libero_t5_ppo_gr00t_cpg_neg_w3.0_base_cw120_g5, launcher run_t5_groot_train.sh (.venv-gr00t).
# (orig: Config libero_t6_ppo_openpi_pi05_cpg_neg_w2.25_base_g4 (negative = trained instruction, w=2.25, full gradient;
# identical to the neg-full run except prompt_override: null). Uses the proven single-Ray-head launcher
# run_t6_cpg_gpu3.sh; a failed run restarts from its latest checkpoint up to MAX_RETRY times after `ray stop --force`.
# A background watcher drops the page cache of each finished checkpoint (posix_fadvise DONTNEED) so the user
# cgroup (MemoryHigh 175G) is not pushed by 19 GB ckpt writes.
# DO NOT edit while running (bash reads incrementally); copy instead.  Usage: bash examples/embodiment/run_t5_groot_base_cw120_g5.sh   (tmux t5chain)
set -o pipefail
cd "$HOME/RLinf" || exit 1

CFG=${CFG:-libero_t5_ppo_gr00t_cpg_neg_w3.0_base_cw120_g5}
CKPT=${CKPT:-/ICONAS/users/kyungjoon/rlinf_ckpt/t5_groot_ppo_cpg_neg_w3.0_base_cw120_g5/checkpoints}
GPU=${GPU:-5}
OUT=${SCHED_OUT:-"$HOME/RLinf/logs/t5_groot_base_cw120_g5"}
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

log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
latest_ckpt() { ls -d "$1"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1 | sed "s|^|$1/global_step_|"; }

ray_reset() {  # single head on this box is ours: stop it and any stray workers
    ( source "$HOME/RLinf/.venv-gr00t/bin/activate" && ray stop --force ) >/dev/null 2>&1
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

log "=== GR00T T5 CPG run (GPU $GPU, cfg $CFG, to max_epochs) ==="
attempt=0
while :; do
    ck=$(latest_ckpt "$CKPT")
    if [ -n "$ck" ]; then run_train "$OUT/t5_a${attempt}.log" "runner.resume_dir=$ck"
    else                 run_train "$OUT/t5_a${attempt}.log"; fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP after $attempt attempts (rc=$rc)"; break; fi
    log "RETRY $attempt/$MAX_RETRY (rc=$rc): resetting Ray and restarting from latest ckpt"
    ray_reset
done
log "=== DONE rc=$rc. ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ') ==="
