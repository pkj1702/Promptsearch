#!/bin/bash
# 2026-10-13 13:30 (user request): resume the negative-prompt detach run after the server reboot (13:12,
# kernel 194->198 killed every process). Resumes from the latest checkpoint (global_step_20) on GPU 5 with the
# proven single-head launcher; retry-from-latest-ckpt up to MAX_RETRY. wandb continues the ORIGINAL run
# (xyu7fiia) via WANDB_RUN_ID/WANDB_RESUME (RLinf's wandb.init passes no id, so the env vars apply).
# Runs in tmux t6neg. DO NOT edit while running.
set -o pipefail
cd "$HOME/RLinf" || exit 1
NEG_CFG=libero_t6_ppo_openpi_pi05_cpg_neg_w2.25_detach
NEG_CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_pi05_ppo_cpg_neg_w2.25_detach/checkpoints
OUT=$HOME/RLinf/logs/t6_detach_sched
LAUNCHER=examples/embodiment/run_t6_cpg_gpu3.sh
MAX_RETRY=2
export WANDB_RUN_ID=${WANDB_RUN_ID:-xyu7fiia} WANDB_RESUME=${WANDB_RESUME:-allow}
export RAY_gcs_rpc_server_reconnect_timeout_s=600 RAY_gcs_server_request_timeout_seconds=300
export RAY_grpc_client_keepalive_time_ms=300000 RAY_grpc_client_keepalive_timeout_ms=600000
export RAY_health_check_timeout_ms=300000 RAY_health_check_failure_threshold=10
log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
latest_ckpt() { ls -d "$1"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1 | sed "s|^|$1/global_step_|"; }
run_train() { local cfg=$1 logf=$2; shift 2; log "START gpu=5 cfg=$cfg overrides='$*' log=$logf"
    CUDA_VISIBLE_DEVICES=5 bash "$LAUNCHER" "$cfg" "$@" > "$logf" 2>&1; local rc=$?; log "END   gpu=5 cfg=$cfg rc=$rc"; return $rc; }
log "=== RESUME after server reboot (13:12): neg run from $(latest_ckpt "$NEG_CKPT"), wandb run $WANDB_RUN_ID ==="
attempt=1
while :; do
    ck=$(latest_ckpt "$NEG_CKPT")
    if [ -n "$ck" ]; then run_train "$NEG_CFG" "$OUT/neg_a${attempt}.log" "runner.resume_dir=$ck"
    else                 run_train "$NEG_CFG" "$OUT/neg_a${attempt}.log"; fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt $((MAX_RETRY+1)) ]; then log "GIVE UP neg after $attempt attempts (rc=$rc)"; break; fi
    log "RETRY neg attempt $attempt (rc=$rc): resetting Ray and restarting from latest ckpt"
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
done
log "=== neg run finished (rc=$rc). neg ckpts: $(ls "$NEG_CKPT" 2>/dev/null | tr '\n' ' ') ==="
