#!/bin/bash
# 2026-10-12 06:40 SEQUENTIAL orchestrator (replaces run_t6_detach_sched.sh): detached-negative CPG PPO,
# null-prompt (w=2.75) then negative-prompt ("put white mug on left plate", w=2.25), GPU 5 only, using the
# PROVEN single-Ray-head launcher run_t6_cpg_gpu3.sh (default port, ray_tmp). The two-head parallel
# attempt (GPU 5+6, run_t6_train.sh) failed twice: Ray GCS/raylet of both heads starved, load avg 600-900,
# 3.5 h update phase, actors dying ("failed to connect to all addresses"); load fell to ~5 the moment the
# runs were killed. Each run goes to its config's runner.max_epochs (60); a failed run is restarted from
# its latest checkpoint up to MAX_RETRY times after a fresh `ray stop --force`.
# DO NOT edit while running (bash reads incrementally); copy instead.  Usage: bash examples/embodiment/run_t6_detach_seq.sh   (tmux t6det)
set -o pipefail
cd "$HOME/RLinf" || exit 1

NULL_CFG=libero_t6_ppo_openpi_pi05_cpg_null_w2.75_detach
NEG_CFG=libero_t6_ppo_openpi_pi05_cpg_neg_w2.25_detach
CKPT_ROOT=/ICONAS/users/kyungjoon/rlinf_ckpt
NULL_CKPT=$CKPT_ROOT/t6_pi05_ppo_cpg_null_w2.75_detach/checkpoints
NEG_CKPT=$CKPT_ROOT/t6_pi05_ppo_cpg_neg_w2.25_detach/checkpoints
GPU=${GPU:-5}
OUT=${SCHED_OUT:-"$HOME/RLinf/logs/t6_detach_sched"}
mkdir -p "$OUT"
LAUNCHER=examples/embodiment/run_t6_cpg_gpu3.sh
MAX_RETRY=${MAX_RETRY:-2}

# Moderate Ray liveness margins against this box's load spikes (defaults: 60 s GCS reconnect, 2 min keepalive).
export RAY_gcs_rpc_server_reconnect_timeout_s=${RAY_gcs_rpc_server_reconnect_timeout_s:-600}
export RAY_gcs_server_request_timeout_seconds=${RAY_gcs_server_request_timeout_seconds:-300}
export RAY_grpc_client_keepalive_time_ms=${RAY_grpc_client_keepalive_time_ms:-300000}
export RAY_grpc_client_keepalive_timeout_ms=${RAY_grpc_client_keepalive_timeout_ms:-600000}
export RAY_health_check_timeout_ms=${RAY_health_check_timeout_ms:-300000}
export RAY_health_check_failure_threshold=${RAY_health_check_failure_threshold:-10}

log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
latest_ckpt() { ls -d "$1"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1 | sed "s|^|$1/global_step_|"; }

run_train() {  # run_train <config> <logfile> [overrides...]
    local cfg=$1 logf=$2; shift 2
    log "START gpu=$GPU cfg=$cfg overrides='$*' log=$logf"
    CUDA_VISIBLE_DEVICES=$GPU bash "$LAUNCHER" "$cfg" "$@" > "$logf" 2>&1
    local rc=$?
    log "END   gpu=$GPU cfg=$cfg rc=$rc"
    return $rc
}

ray_reset() {  # single head on this box is ours: stop it and any stray workers
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1
    sleep 10; pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
}

run_retry() {  # run_retry <config> <ckpt_dir> <tag>
    local cfg=$1 ckdir=$2 tag=$3 attempt=0 rc ck
    while :; do
        ck=$(latest_ckpt "$ckdir")
        if [ -n "$ck" ]; then run_train "$cfg" "$OUT/${tag}_a${attempt}.log" "runner.resume_dir=$ck"
        else                 run_train "$cfg" "$OUT/${tag}_a${attempt}.log"; fi
        rc=$?
        [ "$rc" -eq 0 ] && return 0
        attempt=$((attempt+1))
        if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP cfg=$cfg after $attempt attempts (rc=$rc)"; return "$rc"; fi
        log "RETRY $attempt/$MAX_RETRY cfg=$cfg (rc=$rc): resetting Ray and restarting from latest ckpt"
        ray_reset
    done
}

log "=== null-prompt detach run (GPU $GPU, to max_epochs) ==="
run_retry "$NULL_CFG" "$NULL_CKPT" null
log "=== negative-prompt detach run (GPU $GPU, to max_epochs) ==="
ray_reset
run_retry "$NEG_CFG" "$NEG_CKPT" neg
log "=== ALL DONE. null ckpts: $(ls "$NULL_CKPT" 2>/dev/null | tr '\n' ' ') | neg ckpts: $(ls "$NEG_CKPT" 2>/dev/null | tr '\n' ' ') ==="
