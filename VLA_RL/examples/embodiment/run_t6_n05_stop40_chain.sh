#!/bin/bash
# 2026-10-25 (user request): (1) let the searched-prompt noise-0.5 run (tmux t6n05, GPUs 4+6, run_t6_negfull_n05_g46.sh) finish step 40,
# wait for its global_step_40 checkpoint to be complete (scheduler cache-dropper line), then stop it (tmux, scheduler, train, Ray);
# (2) backfill its last tensorboard rows into wandb run pgcrf10c; (3) launch the BASE-prompt noise-0.5 run on GPUs 4+6
# (run_t6_base_n05_g46.sh, tmux t6n05b) and report its first iteration.  Cancel before "global_step_40 complete" with: tmux kill-session -t t6chain40
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t6_negfull_n05_g46; LOG=$OUT/stop40_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_pi05_ppo_cpg_neg_w2.25_full_n05_g46/checkpoints
TB_DIR="$HOME/RLinf/logs/20261024-14:46:20-libero_t6_ppo_openpi_pi05_cpg_neg_w2.25_full_n05_g46/tensorboard"
PY=$HOME/RLinf/.venv-gr00t/bin/python
NOISE='NumPy C-API|absl|oneDNN|cpu_feature|AVX|^$|Loaded credentials|^Traceback|^  File |^    |ModuleNotFoundError|During handling|RuntimeError: module'
B_OUT=$HOME/RLinf/logs/t6_base_n05_g46
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
kill_all(){
    tmux kill-session -t t6n05 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t6_negfull_n05_g4[6].sh" 2>/dev/null
    pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    if [ "$(nprocs)" -gt 0 ]; then sleep 20; pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5; fi
}
log "=== stop-at-40 chain armed: waiting for '$CKPT/global_step_40' cache-dropped line in $OUT/sched.log ==="
while ! grep -q "cache dropped for $CKPT/global_step_40 " "$OUT/sched.log" 2>/dev/null; do
    if ! tmux has-session -t t6n05 2>/dev/null; then log "searched run's tmux t6n05 is gone before step 40 (ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ')) -> proceeding to the base run anyway"; break; fi
    sleep 60
done
log "stopping searched noise-0.5 run (ckpts: $(ls "$CKPT" | tr '\n' ' '))"
kill_all
log "procs left: $(nprocs) ; GPU4/6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,6 | tr '\n' ' ')"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> not launching the base run"; exit 1; fi
log "last searched-run steps: $(tr '\r' '\n' < "$OUT/n05_a0.log" | grep 'success_once=' | tail -3 | grep -o 'success_once=[0-9.]*' | tr '\n' ' ')"
log "backfilling tensorboard rows into wandb run pgcrf10c"
USE_TF=0 "$PY" examples/embodiment/wandb_backfill_from_tb.py --run-id pgcrf10c --tb-dir "$TB_DIR" 2>&1 | grep -vE "$NOISE" | tee -a "$LOG"
log "launching BASE-prompt noise-0.5 run (GPU 4,6, to 50 iterations, fresh wandb) in tmux t6n05b"
mkdir -p "$B_OUT"
tmux new -d -s t6n05b "bash examples/embodiment/run_t6_base_n05_g46.sh"
t0=$(date +%s)
while :; do
    tr '\r' '\n' < "$B_OUT/base_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$B_OUT/sched.log" 2>/dev/null && { log "base run attempt failed: $(tail -2 "$B_OUT/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t6n05b 2>/dev/null || { log "base run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "base run: no first iteration within 90 min"; break; }
    sleep 60
done
log "base run first iteration: $(tr '\r' '\n' < "$B_OUT/base_a0.log" 2>/dev/null | grep -E 'success_once=|approx_kl=' | head -2 | tr -s ' ' | tr '\n' ' ') | $(tr '\r' '\n' < "$B_OUT/base_a0.log" 2>/dev/null | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$B_OUT/base_a0.log" 2>/dev/null) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; base run continues in tmux t6n05b (sched log $B_OUT/sched.log) ==="
