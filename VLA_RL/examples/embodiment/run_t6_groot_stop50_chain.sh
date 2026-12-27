#!/bin/bash
# 2026-10-24 02:4x (user request): (1) let the running GR00T T6 CPG run (tmux t6g6, GPU 6, scheduler run_t6_groot_g6_resume_wb.sh,
# save_interval 5) train up to step 50, wait until its global_step_50 checkpoint is complete (the scheduler's cache-dropper line in
# logs/t6_groot_g6/sched.log), then stop it (tmux, train process, Ray); (2) backfill the last tensorboard rows into its wandb run
# ui9rgldr (wandb-core keeps the newest row buffered until the next step, which never comes after a stop); (3) launch the pi0.5
# T6 negative+full resume to 50 iterations on GPU 6 (run_t6_negfull_resume50_g6.sh, tmux t6negfull).  One RLinf run at a time
# (user cgroup 175G).  Cancel BEFORE "global_step_50 complete" appears in logs/t6_groot_g6/stop50_chain.log with:  tmux kill-session -t t6chain50
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t6_groot_g6; LOG=$OUT/stop50_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_groot_ppo_cpg_neg_w4.5_g2/checkpoints
TB_DIR="$HOME/RLinf/logs/20261023-17:38:52-libero_t6_ppo_gr00t_cpg_neg_w4.5_g2/tensorboard"
PY=$HOME/RLinf/.venv-gr00t/bin/python
NOISE='NumPy C-API|absl|oneDNN|cpu_feature|AVX|^$|Loaded credentials|^Traceback|^  File |^    |ModuleNotFoundError|During handling|RuntimeError: module'
PI_OUT=$HOME/RLinf/logs/t6_negfull_g6
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }

log "=== stop-at-50 chain armed: waiting for '$CKPT/global_step_50' cache-dropped line in $OUT/sched.log; cancel: tmux kill-session -t t6chain50 ==="
while ! grep -q "cache dropped for $CKPT/global_step_50 " "$OUT/sched.log" 2>/dev/null; do
    tmux has-session -t t6g6 2>/dev/null || { log "ABORT: tmux t6g6 disappeared before global_step_50 (run died?) -> nothing done"; exit 1; }
    sleep 60
done
log "global_step_50 complete ($(du -sh "$CKPT/global_step_50" | cut -f1)) -> stopping GR00T run (tmux t6g6, scheduler, train process, Ray)"
tmux kill-session -t t6g6 2>/dev/null; sleep 2
pkill -u "$USER" -f "run_t6_groot_g6_resume_w[b].sh" 2>/dev/null
pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
( source "$HOME/RLinf/.venv-gr00t/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
if [ "$(nprocs)" -gt 0 ]; then sleep 20; pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5; fi
log "procs left: $(nprocs) ; GPU6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) ; ckpts: $(ls "$CKPT" | tr '\n' ' ')"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: GR00T processes still alive -> not launching the pi0.5 run"; exit 1; fi
log "last GR00T steps: $(tr '\r' '\n' < "$OUT/t6_a0.log" | grep 'success_once=' | tail -2 | grep -o 'success_once=[0-9.]*' | tr '\n' ' ')"
log "backfilling tensorboard rows into wandb run ui9rgldr (steps >= last server row + 1)"
USE_TF=0 "$PY" examples/embodiment/wandb_backfill_from_tb.py --run-id ui9rgldr --tb-dir "$TB_DIR" 2>&1 | grep -vE "$NOISE" | tee -a "$LOG"
log "launching pi0.5 neg+full resume (GPU 6, to 50 iterations, wandb fexgbo3v) in tmux t6negfull"
mkdir -p "$PI_OUT"
tmux new -d -s t6negfull "bash examples/embodiment/run_t6_negfull_resume50_g6.sh"
for i in $(seq 1 120); do grep -q "Resuming training from checkpoint directory" "$PI_OUT/negfull_a0.log" 2>/dev/null && break; sleep 10; done
log "pi0.5 log: $(grep -m1 -o 'Resuming run .*' "$PI_OUT/negfull_a0.log" 2>/dev/null) | $(grep -m1 -o 'View run at .*' "$PI_OUT/negfull_a0.log" 2>/dev/null) | $(grep -m1 -o 'Resuming training from checkpoint directory .*' "$PI_OUT/negfull_a0.log" 2>/dev/null)"
log "=== chain done; pi0.5 run continues in tmux t6negfull (sched log $PI_OUT/sched.log) ==="
