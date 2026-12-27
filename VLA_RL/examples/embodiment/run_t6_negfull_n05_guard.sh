#!/bin/bash
# 2026-10-24: launch the noise-0.5 neg+full run on GPUs 4+6 (run_t6_negfull_n05_g46.sh, tmux t6n05) and guard its FIRST iteration:
# the 2-GPU RLinf path (RLINF_PHYSICAL_ACCELERATORS=4,6) has not been used before, so if the first iteration has not finished within
# FIRST_ITER_TIMEOUT_MIN, or the scheduler logs a failed attempt (END rc!=0 / RETRY / GIVE UP), or tmux t6n05 disappears, everything is
# killed and the SAME config is relaunched on GPU 6 alone (SCHED_OUT=logs/t6_negfull_n05_g6).  Log: logs/t6_negfull_n05_g46/guard.log
set -o pipefail
cd "$HOME/RLinf" || exit 1
SCHED=examples/embodiment/run_t6_negfull_n05_g46.sh
OUT46=$HOME/RLinf/logs/t6_negfull_n05_g46; OUT6=$HOME/RLinf/logs/t6_negfull_n05_g6
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_pi05_ppo_cpg_neg_w2.25_full_n05_g46/checkpoints
FIRST_ITER_TIMEOUT_MIN=${FIRST_ITER_TIMEOUT_MIN:-75}
mkdir -p "$OUT46"; LOG=$OUT46/guard.log
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
kill_all(){
    tmux kill-session -t t6n05 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t6_negfull_n05_g4[6].sh" 2>/dev/null
    pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    log "killed; procs left $(nprocs); GPU4/6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,6 | tr '\n' ' ')"
}
# wait_first_iter <train log> <sched log> <timeout min>  -> 0 ok, 1 failed, 2 timeout
wait_first_iter(){
    local tl=$1 sl=$2 tmo=$3 t0=$(date +%s)
    while :; do
        tr '\r' '\n' < "$tl" 2>/dev/null | grep -q "success_once=" && return 0
        grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$sl" 2>/dev/null && return 1
        tmux has-session -t t6n05 2>/dev/null || return 1
        [ $(( $(date +%s) - t0 )) -ge $(( tmo * 60 )) ] && return 2
        sleep 60
    done
}
report(){ local tl=$1; log "first iteration: $(tr '\r' '\n' < "$tl" | grep -E 'success_once=|approx_kl=|episode_len=' | head -3 | tr -s ' ' | tr '\n' ' ') | step time: $(tr '\r' '\n' < "$tl" | grep -o 'Step Time: [0-9.]*s' | head -1) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB | GPU4/6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,6 | tr '\n' ' ')"; }

log "=== guard: launching 2-GPU run (GPU 4,6) in tmux t6n05; first-iteration timeout ${FIRST_ITER_TIMEOUT_MIN} min ==="
tmux new -d -s t6n05 "bash $SCHED"
wait_first_iter "$OUT46/n05_a0.log" "$OUT46/sched.log" "$FIRST_ITER_TIMEOUT_MIN"; rc=$?
if [ "$rc" -eq 0 ]; then report "$OUT46/n05_a0.log"; log "FIRST_ITER_OK on GPU 4,6 -> run continues in tmux t6n05 (sched log $OUT46/sched.log)"; exit 0; fi
log "2-GPU attempt did not complete its first iteration (rc=$rc: 1=failed, 2=timeout) -> FALLBACK to GPU 6 alone"
log "2-GPU log tail: $(tr '\r' '\n' < "$OUT46/n05_a0.log" 2>/dev/null | grep -vE 'NumPy C-API|^\s*$' | grep -E 'Error|error|Traceback|Generating Rollout' | tail -4 | tr '\n' ' | ')"
kill_all
if ls -d "$CKPT"/global_step_* >/dev/null 2>&1; then log "WARNING: 2-rank checkpoints exist under $CKPT (cannot be resumed with 1 GPU) -> moving aside"; mv "$CKPT" "${CKPT}_2gpu_aborted_$(date +%H%M)"; fi
mkdir -p "$OUT6"
tmux new -d -s t6n05 "GPU=6 SCHED_OUT=$OUT6 bash $SCHED"
log "relaunched on GPU 6 in tmux t6n05 (sched log $OUT6/sched.log)"
wait_first_iter "$OUT6/n05_a0.log" "$OUT6/sched.log" 90; rc=$?
if [ "$rc" -eq 0 ]; then report "$OUT6/n05_a0.log"; log "FIRST_ITER_OK on GPU 6 -> run continues in tmux t6n05"; exit 0; fi
log "ABORT: single-GPU fallback also failed its first iteration (rc=$rc); leaving tmux t6n05 as is for inspection"; exit 1
