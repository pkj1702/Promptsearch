#!/bin/bash
# 2026-10-27 (user request): (1) let the T5 BASE-prompt run (tmux t5b4, GPU 4, run_t5_pi05_base_n05_g4.sh) finish step 30 and wait
# for its global_step_30 checkpoint to be complete (scheduler cache-dropper line), then stop it (tmux, scheduler, train, Ray);
# (2) backfill its last tensorboard rows into wandb run l5b7xmn3; (3) launch the searched-prompt run WITH critic warmup
# (run_t5_pi05_wide_cw240_g4.sh, tmux t5wcw4, GPU 4) and report its first iterations.  Copy of run_t6_n05_stop40_chain.sh.
# Cancel before "global_step_30 complete" with: tmux kill-session -t t5chain30
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t5_pi05_base_n05_g4; LOG=$OUT/stop30_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w2.5_base_n05_g4/checkpoints
TB_DIR="$HOME/RLinf/logs/20261026-13:15:49-libero_t5_ppo_openpi_pi05_cpg_neg_w2.5_base_n05_g4/tensorboard"
PY=$HOME/RLinf/.venv-gr00t/bin/python
NOISE='NumPy C-API|absl|oneDNN|cpu_feature|AVX|^$|Loaded credentials|^Traceback|^  File |^    |ModuleNotFoundError|During handling|RuntimeError: module|WARNING Tried to log'
W_OUT=$HOME/RLinf/logs/t5_pi05_wide_cw240_g4
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
kill_all(){
    tmux kill-session -t t5b4 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t5_pi05_base_n05_g[4].sh" 2>/dev/null
    pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    if [ "$(nprocs)" -gt 0 ]; then sleep 20; pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5; fi
}
log "=== stop-at-30 chain armed: waiting for '$CKPT/global_step_30' cache-dropped line in $OUT/sched.log ==="
while ! grep -q "cache dropped for $CKPT/global_step_30 " "$OUT/sched.log" 2>/dev/null; do
    if ! tmux has-session -t t5b4 2>/dev/null; then log "base run's tmux t5b4 is gone before step 30 (ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ')) -> proceeding to the warmup run anyway"; break; fi
    sleep 60
done
log "stopping base run (ckpts: $(ls "$CKPT" | tr '\n' ' '))"
kill_all
log "procs left: $(nprocs) ; GPU4 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4)"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> not launching the warmup run"; exit 1; fi
log "last base-run steps: $(tr '\r' '\n' < "$OUT/base_a0.log" | grep 'success_once=' | tail -4 | grep -o 'success_once=[0-9.]*' | tr '\n' ' ')"
log "backfilling tensorboard rows into wandb run l5b7xmn3"
USE_TF=0 "$PY" examples/embodiment/wandb_backfill_from_tb.py --run-id l5b7xmn3 --tb-dir "$TB_DIR" 2>&1 | grep -vE "$NOISE" | tee -a "$LOG"
log "launching searched-prompt + critic_warmup240 run (GPU 4, to 50 iterations, fresh wandb) in tmux t5wcw4"
mkdir -p "$W_OUT"
tmux new -d -s t5wcw4 "bash examples/embodiment/run_t5_pi05_wide_cw240_g4.sh"
t0=$(date +%s)
while :; do
    tr '\r' '\n' < "$W_OUT/wcw_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$W_OUT/sched.log" 2>/dev/null && { log "warmup run attempt failed: $(tail -2 "$W_OUT/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t5wcw4 2>/dev/null || { log "warmup run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 7200 ] && { log "warmup run: no first iteration within 120 min"; break; }
    sleep 60
done
log "warmup run first iteration: $(tr '\r' '\n' < "$W_OUT/wcw_a0.log" 2>/dev/null | grep -E 'success_once=|approx_kl=|returns_mean=|actor/lr=' | head -4 | tr -s ' ' | tr '\n' ' ') | $(tr '\r' '\n' < "$W_OUT/wcw_a0.log" 2>/dev/null | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$W_OUT/wcw_a0.log" 2>/dev/null) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; warmup run continues in tmux t5wcw4 (sched log $W_OUT/sched.log) ==="
