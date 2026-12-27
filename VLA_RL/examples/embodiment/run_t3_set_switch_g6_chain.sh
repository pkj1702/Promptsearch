#!/bin/bash
# 2026-11-02 00:4x (user: "실험을 중단하고 gpu 6번만 쓰도록 바꿔서 이어서 실행할 수 있냐?"):
# (1) wait until the set run (tmux t3w40sg56, GPUs 5+6, wandb ybki1h4j) has written global_step_10 completely
#     (launcher's dropper line "cache dropped for .../global_step_10" in logs/t3_pi05_w40_set_ue1_g56/sched.log = size >=18 GB stable 3x60 s);
# (2) kill that run (tmux, launcher, train procs, Ray) -> the partial iteration 10 in progress is lost (~10 min);
# (3) verify GPUs 5/6 and procs are free; (4) launch the single-GPU resume on GPU 6 (run_t3_pi05_w40_set_ue1_g6_resume.sh, tmux t3w40sg6,
#     resume_dir=global_step_10, wandb ybki1h4j continued) and log its first iteration.
# Timeout 70 min waiting for the ckpt -> ABORT (nothing killed).   Cancel: tmux kill-session -t t3swg6    Log: logs/t3_pi05_w40_set_ue1_g56/switch_g6_chain.log
set -o pipefail
cd "$HOME/RLinf" || exit 1
O56=$HOME/RLinf/logs/t3_pi05_w40_set_ue1_g56; LOG=$O56/switch_g6_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t3_pi05_ppo_cpg_neg_w4.0_set_ue1_g56/checkpoints
O6=$HOME/RLinf/logs/t3_pi05_w40_set_ue1_g6
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
log "=== chain armed: waiting for global_step_10 of the set run (dropper line in $O56/sched.log; it9 ends ~00:55, ckpt+stability ~01:02 PST) ==="
t0=$(date +%s)
while ! grep -q "cache dropped for $CKPT/global_step_10 " "$O56/sched.log" 2>/dev/null; do
    tmux has-session -t t3w40sg56 2>/dev/null || { log "ABORT: set run tmux t3w40sg56 gone (ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' ')) -> nothing killed/launched"; exit 1; }
    grep -qE "GIVE UP|=== DONE" "$O56/sched.log" 2>/dev/null && { log "ABORT: set run ended by itself: $(tail -1 "$O56/sched.log")"; exit 1; }
    [ $(( $(date +%s) - t0 )) -ge 4200 ] && { log "ABORT: no global_step_10 within 70 min (ckpts: $(ls "$CKPT" 2>/dev/null | tr '\n' ' '))"; exit 1; }
    sleep 20
done
log "global_step_10 complete ($(du -sh "$CKPT/global_step_10" | cut -f1)); killed-run success_once it0~: $(cat "$O56"/set_a1.log | tr '\r' '\n' | grep -o 'success_once=[0-9.]*' | sed 's/success_once=//' | awk '{printf "%.1f ", $1*100}') ; last Global Step line: $(tr '\r' '\n' < "$O56/set_a1.log" | grep -o 'Global Step: *[0-9]*/40' | tail -1)"
log "stopping the 2-GPU run (tmux t3w40sg56 + launcher + train procs + Ray)"
tmux kill-session -t t3w40sg56 2>/dev/null; sleep 2
pkill -u "$USER" -f "run_t3_pi05_w40_set_ue1_g5[6].sh" 2>/dev/null
pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 15
( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -9 -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
log "procs left: $(nprocs) ; GPU5/6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6 | tr '\n' ' ') ; memory.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> g6 resume not launched"; exit 1; fi
log "launching single-GPU resume on GPU 6 (resume_dir=$CKPT/global_step_10, 40 it, wandb ybki1h4j continued) in tmux t3w40sg6"
mkdir -p "$O6"
tmux new -d -s t3w40sg6 -c "$HOME/RLinf" "GPU=6 MAX_EPOCHS=40 bash examples/embodiment/run_t3_pi05_w40_set_ue1_g6_resume.sh; echo SCHED_EXIT=\$?; sleep 86400"
t0=$(date +%s)
while :; do
    cat "$O6"/set_g6_a*.log 2>/dev/null | tr '\r' '\n' | grep -q "success_once=" && break
    grep -qE "GIVE UP" "$O6/sched.log" 2>/dev/null && { log "g6 resume gave up: $(tail -2 "$O6/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t3w40sg6 2>/dev/null || { log "g6 resume tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 6000 ] && { log "g6 resume: no first iteration within 100 min"; break; }
    sleep 60
done
log "g6 sched: $(grep -E 'START|END|RETRY' "$O6/sched.log" | cut -c1-200 | tr '\n' ' | ')"
log "g6 first iteration: $(cat "$O6"/set_g6_a*.log 2>/dev/null | tr '\r' '\n' | grep -E 'Global Step|success_once=|approx_kl=' | head -3 | tr -s ' ' | tr '\n' ' ') | $(cat "$O6"/set_g6_a*.log 2>/dev/null | tr '\r' '\n' | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$O6"/set_g6_a0.log 2>/dev/null) | GPU6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; g6 resume continues in tmux t3w40sg6 (sched log $O6/sched.log) ==="
