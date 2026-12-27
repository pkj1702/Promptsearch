#!/bin/bash
# 2026-10-13 23:50 (user request): let the negative-prompt DETACH run save global_step_50, then stop it and
# start a FRESH negative-prompt FULL-gradient run (cpg_neg_grad: full, same prompt/w=2.25, GPU 5, same proven
# single-head launcher, retry-from-latest-ckpt). Runs in tmux t6negfull. DO NOT edit while running.
set -o pipefail
cd "$HOME/RLinf" || exit 1
DET_CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_pi05_ppo_cpg_neg_w2.25_detach/checkpoints
FULL_CFG=libero_t6_ppo_openpi_pi05_cpg_neg_w2.25_full
FULL_CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_pi05_ppo_cpg_neg_w2.25_full/checkpoints
OUT=$HOME/RLinf/logs/t6_detach_sched
LAUNCHER=examples/embodiment/run_t6_cpg_gpu3.sh
MAX_RETRY=2
unset WANDB_RUN_ID WANDB_RESUME   # fresh wandb run
export RAY_gcs_rpc_server_reconnect_timeout_s=600 RAY_gcs_server_request_timeout_seconds=300
export RAY_grpc_client_keepalive_time_ms=300000 RAY_grpc_client_keepalive_timeout_ms=600000
export RAY_health_check_timeout_ms=300000 RAY_health_check_failure_threshold=10
log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/sched.log"; }
latest_ckpt() { ls -d "$1"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1 | sed "s|^|$1/global_step_|"; }

# 1) wait for detach global_step_50 to exist and its size to be stable (>= 18 GB, unchanged over 3 polls of 60 s)
log "=== waiting for $DET_CKPT/global_step_50 (neg detach run keeps training meanwhile) ==="
until [ -d "$DET_CKPT/global_step_50" ]; do sleep 60; done
log "global_step_50 dir appeared; waiting for the save to finish"
prev=-1; stable=0
while :; do
    cur=$(du -sk "$DET_CKPT/global_step_50" 2>/dev/null | cut -f1)
    if [ "$cur" = "$prev" ] && [ "${cur:-0}" -ge 18000000 ]; then stable=$((stable+1)); else stable=0; fi
    [ "$stable" -ge 3 ] && break
    prev=$cur; sleep 60
done
log "global_step_50 save complete ($(du -sh "$DET_CKPT/global_step_50" | cut -f1)); stopping the neg detach run"

# 2) stop the detach resume script + run (script first so its retry logic does not restart the run)
tmux kill-session -t t6neg 2>/dev/null
pkill -u "$USER" -f "run_t6_neg_resum[e].sh"; pkill -u "$USER" -f "run_t6_cpg_gpu[3].sh"
pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 20
( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -9 -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
log "neg detach run stopped. GPU5: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 5). detach ckpts: $(ls "$DET_CKPT" | tr '\n' ' ')"

# 3) fresh full-gradient negative run with retry-from-latest-ckpt
run_train() { local cfg=$1 logf=$2; shift 2; log "START gpu=5 cfg=$cfg overrides='$*' log=$logf"
    CUDA_VISIBLE_DEVICES=5 bash "$LAUNCHER" "$cfg" "$@" > "$logf" 2>&1; local rc=$?; log "END   gpu=5 cfg=$cfg rc=$rc"; return $rc; }
attempt=0
while :; do
    ck=$(latest_ckpt "$FULL_CKPT")
    if [ -n "$ck" ]; then run_train "$FULL_CFG" "$OUT/negfull_a${attempt}.log" "runner.resume_dir=$ck"
    else                 run_train "$FULL_CFG" "$OUT/negfull_a${attempt}.log"; fi
    rc=$?; [ "$rc" -eq 0 ] && break
    attempt=$((attempt+1))
    if [ "$attempt" -gt "$MAX_RETRY" ]; then log "GIVE UP negfull after $attempt attempts (rc=$rc)"; break; fi
    log "RETRY $attempt/$MAX_RETRY negfull (rc=$rc): resetting Ray and restarting from latest ckpt"
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
done
log "=== negfull run finished (rc=$rc). negfull ckpts: $(ls "$FULL_CKPT" 2>/dev/null | tr '\n' ' ') ==="
