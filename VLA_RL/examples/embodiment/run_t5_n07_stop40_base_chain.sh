#!/bin/bash
# 2026-10-30 16:5x (user: "40step까지 학습시키고 base prompt도 noise 0.7로 해봐라"): (1) let the wide noise-0.7 update_epoch-1 run (tmux t5n07g5, GPU 5,
# run_t5_pi05_wide_ue1_n07_g5.sh) finish step 40, wait for its global_step_40 checkpoint to be complete (scheduler cache-dropper line),
# then stop it (tmux, scheduler, train, Ray); (2) backfill its last tensorboard rows into wandb run ok8k4jg9; (3) launch the BASE-prompt
# update_epoch-1 run on GPU 5 (run_t5_pi05_base_ue1_n07_g5.sh, tmux t5b07g5) and report its first iteration.
# Copy of run_t5_ue1_stop40_base_chain.sh with names changed (wide n07 run, wandb ok8k4jg9; base n07 run via MAX_EPOCHS=40).  Cancel before "global_step_40 complete" with: tmux kill-session -t t5chain40n
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t5_pi05_wide_ue1_n07_g5; LOG=$OUT/stop40_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w2.5_wide_ue1_n07_g5/checkpoints
TB_DIR="/home/kyungjoon/RLinf/logs/20261030-09:42:44-libero_t5_ppo_openpi_pi05_cpg_neg_w2.5_wide_ue1_n07_g5/tensorboard"
WANDB_ID=ok8k4jg9
PY=$HOME/RLinf/.venv-gr00t/bin/python
NOISE='NumPy C-API|absl|oneDNN|cpu_feature|AVX|^$|Loaded credentials|^Traceback|^  File |^    |ModuleNotFoundError|During handling|RuntimeError: module'
B_OUT=$HOME/RLinf/logs/t5_pi05_base_ue1_n07_g5
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
kill_all(){
    tmux kill-session -t t5n07g5 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t5_pi05_wide_ue1_n07_g[5].sh" 2>/dev/null
    pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    if [ "$(nprocs)" -gt 0 ]; then sleep 20; pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5; fi
}
log "=== stop-at-40 chain armed: waiting for '$CKPT/global_step_40' cache-dropped line in $OUT/sched.log ==="
while ! grep -q "cache dropped for $CKPT/global_step_40 " "$OUT/sched.log" 2>/dev/null; do
    if ! tmux has-session -t t5n07g5 2>/dev/null; then log "wide run's tmux t5n07g5 is gone before step 40 (ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ')) -> proceeding to the base run anyway"; break; fi
    sleep 60
done
log "stopping wide ue1 run (ckpts: $(ls "$CKPT" | tr '\n' ' '))"
kill_all
log "procs left: $(nprocs) ; GPU5 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5 | tr '\n' ' ')"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> not launching the base run"; exit 1; fi
log "last wide-run steps: $(tr '\r' '\n' < "$OUT/n07_a0.log" | grep 'success_once=' | tail -3 | grep -o 'success_once=[0-9.]*' | tr '\n' ' ')"
log "backfilling tensorboard rows into wandb run $WANDB_ID"
USE_TF=0 "$PY" examples/embodiment/wandb_backfill_from_tb.py --run-id "$WANDB_ID" --tb-dir "$TB_DIR" 2>&1 | grep -vE "$NOISE" | tee -a "$LOG"
log "launching BASE-prompt update_epoch-1 run (GPU 5, to 40 iterations, fresh wandb) in tmux t5b07g5"
mkdir -p "$B_OUT"
tmux new -d -s t5b07g5 -c "$HOME/RLinf" "MAX_EPOCHS=40 bash examples/embodiment/run_t5_pi05_base_ue1_n07_g5.sh; echo SCHED_EXIT=\$?; sleep 86400"
t0=$(date +%s)
while :; do
    tr '\r' '\n' < "$B_OUT/b07_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$B_OUT/sched.log" 2>/dev/null && { log "base run attempt failed: $(tail -2 "$B_OUT/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t5b07g5 2>/dev/null || { log "base run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "base run: no first iteration within 90 min"; break; }
    sleep 60
done
log "base run first iteration: $(tr '\r' '\n' < "$B_OUT/b07_a0.log" 2>/dev/null | grep -E 'success_once=|approx_kl=' | head -2 | tr -s ' ' | tr '\n' ' ') | $(tr '\r' '\n' < "$B_OUT/b07_a0.log" 2>/dev/null | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$B_OUT/b07_a0.log" 2>/dev/null) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; base run continues in tmux t5b07g5 (sched log $B_OUT/sched.log) ==="
