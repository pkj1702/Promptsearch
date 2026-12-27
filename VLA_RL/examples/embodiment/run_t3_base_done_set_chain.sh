#!/bin/bash
# 2026-11-01 22:1x (user: "지금 학습중인 run 40 iteration 끝나면 set gray bowl onto white bowl 이걸로 학습 돌려봐라"):
# (1) wait for the T3 base-prompt w4.0 run (tmux t3w40g56, run_t3_pi05_w40_base_ue1_g56.sh, GPU 5,6, MAX_EPOCHS 40) to finish by itself
#     ("=== DONE rc=" line in logs/t3_pi05_w40_base_ue1_g56/sched.log); (2) make sure its tmux / train / Ray processes are gone
#     (checkpoints are KEPT - no delete instruction); (3) launch the searched-prompt run "set gray bowl onto white bowl" w4.0
#     (run_t3_pi05_w40_set_ue1_g56.sh, tmux t3w40sg56, 40 it, fresh wandb) and log its first iteration.
# If the base run ends with rc!=0 (GIVE UP) or processes refuse to die: the set run is NOT launched (ABORT line).
# Cancel with: tmux kill-session -t t3chainset      Log: logs/t3_pi05_w40_base_ue1_g56/done40_set_chain.log
set -o pipefail
cd "$HOME/RLinf" || exit 1
B_OUT=$HOME/RLinf/logs/t3_pi05_w40_base_ue1_g56; LOG=$B_OUT/done40_set_chain.log
B_CKPT_RUN=/ICONAS/users/kyungjoon/rlinf_ckpt/t3_pi05_ppo_cpg_neg_w4.0_base_ue1_g56
A_OUT=$HOME/RLinf/logs/t3_pi05_w40_set_ue1_g56
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
cleanup_base(){
    tmux kill-session -t t3w40g56 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t3_pi05_w40_base_ue1_g5[6].sh" 2>/dev/null
    if [ "$(nprocs)" -gt 0 ]; then
        pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
        ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
        pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    fi
}
log "=== chain armed: waiting for '=== DONE rc=' in $B_OUT/sched.log (T3 base w4.0 run to 40 it, ~22:20 PST) ==="
while ! grep -q "=== DONE rc=" "$B_OUT/sched.log" 2>/dev/null; do
    if ! tmux has-session -t t3w40g56 2>/dev/null; then
        log "ABORT: base run tmux t3w40g56 gone without a DONE line (ckpts: $(ls "$B_CKPT_RUN/checkpoints" 2>/dev/null | tr '\n' ' ')) -> set run not launched"; exit 1
    fi
    sleep 30
done
rc=$(grep -o "=== DONE rc=[0-9]*" "$B_OUT/sched.log" | tail -1 | sed 's/.*rc=//')
log "base run finished: rc=$rc ; ckpts: $(ls "$B_CKPT_RUN/checkpoints" 2>/dev/null | tr '\n' ' ') ; last success_once: $(cat "$B_OUT"/base_a*.log | tr '\r' '\n' | grep -o 'success_once=[0-9.]*' | tail -5 | tr '\n' ' ')"
if [ "$rc" != "0" ]; then log "ABORT: base run rc=$rc -> set run not launched"; exit 1; fi
sleep 20   # let the sched script's trap / dropper exit and Ray tear down on its own first
cleanup_base
log "procs left: $(nprocs) ; GPU5/6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6 | tr '\n' ' ') ; memory.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> set run not launched"; exit 1; fi
log "base ckpt dir kept: $B_CKPT_RUN ($(du -sh "$B_CKPT_RUN" 2>/dev/null | cut -f1))"
log "launching 'set gray bowl onto white bowl' w4.0 run (GPU 5,6, 40 it, fresh wandb) in tmux t3w40sg56"
mkdir -p "$A_OUT"
tmux new -d -s t3w40sg56 -c "$HOME/RLinf" "MAX_EPOCHS=40 bash examples/embodiment/run_t3_pi05_w40_set_ue1_g56.sh; echo SCHED_EXIT=\$?; sleep 86400"
t0=$(date +%s)
while :; do
    tr '\r' '\n' < "$A_OUT/set_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$A_OUT/sched.log" 2>/dev/null && { log "set run attempt failed: $(tail -2 "$A_OUT/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t3w40sg56 2>/dev/null || { log "set run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "set run: no first iteration within 90 min"; break; }
    sleep 60
done
log "set run first iteration: $(tr '\r' '\n' < "$A_OUT/set_a0.log" 2>/dev/null | grep -E 'success_once=|approx_kl=' | head -2 | tr -s ' ' | tr '\n' ' ') | $(tr '\r' '\n' < "$A_OUT/set_a0.log" 2>/dev/null | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$A_OUT/set_a0.log" 2>/dev/null) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; set run continues in tmux t3w40sg56 (sched log $A_OUT/sched.log) ==="
