#!/bin/bash
# 2026-11-11 chain (user request "현재 학습을 23step까지만 학습시키고 0.03/4000, w2.0에서 base prompt로 학습돌려봐"):
# wait until the searched-prompt run (tmux t1sgl01c5, logs/t1s_groot_l01s5000_cfm_g5) has logged Global Step STOP_AT (=23), stop it
# (tmux + train process + this repo's Ray head only), then start the l0.03/s4000/w2.0 BASE-prompt run on GPU 5 (tmux t1sgl003b5).
# Checkpoints of the stopped run are left in place (deletion only on explicit user instruction).
# DO NOT edit while running; copy instead.   Usage: bash examples/embodiment/run_t1s_chain_s23_l003base.sh   (tmux t1schain23)
cd "$HOME/RLinf" || exit 1
OLD_OUT=$HOME/RLinf/logs/t1s_groot_l01s5000_cfm_g5
OLD_TMUX=t1sgl01c5
NEW_OUT=$HOME/RLinf/logs/t1s_groot_l003s4000_base_g5
NEW_TMUX=t1sgl003b5
STOP_AT=${STOP_AT:-23}
GPU=${GPU:-5}
mkdir -p "$NEW_OUT"
clog() { echo "[$(date +'%F %T')] $*" | tee -a "$NEW_OUT/chain.log"; }
# true once a success_once line follows the "Global Step: STOP_AT/" header in any attempt log of the old run
reached() { LC_ALL=C awk -v s="$STOP_AT" '$0 ~ ("Global Step: +" s "/") {f=1} f && /success_once=/ {ok=1} END{exit !ok}' "$OLD_OUT"/t1sc_a*.log 2>/dev/null; }

clog "chain start: waiting for Global Step $STOP_AT of the searched-prompt run ($OLD_OUT)"
while ! reached; do
    if ! tmux has-session -t "$OLD_TMUX" 2>/dev/null; then clog "old tmux session $OLD_TMUX is gone before step $STOP_AT; continuing with the new run"; break; fi
    sleep 30
done
clog "Global Step $STOP_AT logged: $(LC_ALL=C grep -a 'success_once=' "$OLD_OUT"/t1sc_a*.log | LC_ALL=C grep -ao 'success_once=[0-9.e-]*' | tail -n 1); waiting 90 s for wandb to flush"
sleep 90
echo "[$(date +'%F %T')] STOP by chain at Global Step $STOP_AT (user request): killing tmux $OLD_TMUX, train process and this run's Ray head" >> "$OLD_OUT/sched.log"
tmux kill-session -t "$OLD_TMUX" 2>/dev/null; sleep 3
pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; pkill -u "$USER" -f "RLinf/ray_tm[p]/" 2>/dev/null
sleep 15
pkill -9 -u "$USER" -f "RLinf/ray_tm[p]/" 2>/dev/null; pkill -9 -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null
pkill -u "$USER" -f "run_t1s_groot_l01s5000_cfm_g[5]" 2>/dev/null
n=0
while :; do
    left=$(pgrep -u "$USER" -fc "RLinf/ray_tm[p]/|train_embodied_agen[t].py")
    used=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    { [ "${left:-0}" -eq 0 ] && [ "${used:-99999}" -lt 500 ]; } && break
    n=$((n+1)); [ "$n" -ge 40 ] && { clog "WARNING: after 120 s still left=$left procs, GPU $GPU used=${used} MiB; starting anyway"; break; }
    sleep 3
done
clog "old run stopped (procs left=$left, GPU $GPU used=${used} MiB, ckpts kept: $(ls /ICONAS/users/kyungjoon/rlinf_ckpt/t1s_groot_l0.1s5000_ppo_cpg_neg_w1.5_cfm_g5/checkpoints 2>/dev/null | tr '\n' ' '))"
tmux new-session -d -s "$NEW_TMUX" "cd $HOME/RLinf && GPU=$GPU bash examples/embodiment/run_t1s_groot_l003s4000_base_g5.sh; echo \"[\$(date +'%F %T')] LAUNCHER EXITED rc=\$?\" >> $NEW_OUT/sched.log"
clog "started l0.03/s4000/w2.0 base run in tmux $NEW_TMUX (GPU $GPU)"
