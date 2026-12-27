#!/bin/bash
# 2026-11-01 00:5x (user: "40 it까지 실행하고 체크포인트는 삭제해라. 그리고 70% 성공률이 나온 프롬프트로 40it까지 실험 돌려봐"):
# (1) wait for the base-prompt w1.75 run (tmux t5w175g56, run_t5_pi05_w175_base_ue1_g56.sh, GPU 5,6, MAX_EPOCHS 40) to finish by itself
#     ("=== DONE rc=" line in logs/t5_pi05_w175_base_ue1_g56/sched.log); (2) make sure its tmux / train / Ray processes are gone;
# (3) delete its checkpoint dir /ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w1.75_base_ue1_g56 (wandb kck9jtgv + tensorboard logs kept);
# (4) launch the searched-prompt run 'open microwave above' w1.75 (run_t5_pi05_w175_above_ue1_g56.sh, tmux t5w175ag56, 40 it) and log its first iteration.
# If the base run ends with rc!=0 (GIVE UP) or processes refuse to die: nothing is deleted and the above run is NOT launched (ABORT line).
# Cancel with: tmux kill-session -t t5chainab      Log: logs/t5_pi05_w175_base_ue1_g56/done40_delete_above_chain.log
set -o pipefail
cd "$HOME/RLinf" || exit 1
B_OUT=$HOME/RLinf/logs/t5_pi05_w175_base_ue1_g56; LOG=$B_OUT/done40_delete_above_chain.log
B_CKPT_RUN=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w1.75_base_ue1_g56
A_OUT=$HOME/RLinf/logs/t5_pi05_w175_above_ue1_g56
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
cleanup_base(){
    tmux kill-session -t t5w175g56 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t5_pi05_w175_base_ue1_g5[6].sh" 2>/dev/null
    if [ "$(nprocs)" -gt 0 ]; then
        pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
        ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
        pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    fi
}
log "=== chain armed: waiting for '=== DONE rc=' in $B_OUT/sched.log (base w1.75 run to 40 it, ~04:40) ==="
while ! grep -q "=== DONE rc=" "$B_OUT/sched.log" 2>/dev/null; do
    if ! tmux has-session -t t5w175g56 2>/dev/null; then
        log "ABORT: base run tmux t5w175g56 gone without a DONE line (ckpts: $(ls "$B_CKPT_RUN/checkpoints" 2>/dev/null | tr '\n' ' ')) -> nothing deleted, above run not launched"; exit 1
    fi
    sleep 60
done
rc=$(grep -o "=== DONE rc=[0-9]*" "$B_OUT/sched.log" | tail -1 | sed 's/.*rc=//')
log "base run finished: rc=$rc ; ckpts: $(ls "$B_CKPT_RUN/checkpoints" 2>/dev/null | tr '\n' ' ') ; last success_once: $(cat "$B_OUT"/base_a*.log | tr '\r' '\n' | grep -o 'success_once=[0-9.]*' | tail -5 | tr '\n' ' ')"
if [ "$rc" != "0" ]; then log "ABORT: base run rc=$rc -> checkpoints kept, above run not launched"; exit 1; fi
cleanup_base
log "procs left: $(nprocs) ; GPU5/6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6 | tr '\n' ' ')"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> checkpoints kept, above run not launched"; exit 1; fi
sz=$(du -sh "$B_CKPT_RUN" 2>/dev/null | cut -f1)
log "deleting base run checkpoint dir $B_CKPT_RUN ($sz; $(ls "$B_CKPT_RUN/checkpoints" 2>/dev/null | tr '\n' ' '))"
rm -rf "$B_CKPT_RUN"
log "deleted: $( [ -e "$B_CKPT_RUN" ] && echo NO-still-exists || echo yes ) ; memory.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "launching 'open microwave above' w1.75 run (GPU 5,6, 40 it, fresh wandb) in tmux t5w175ag56"
mkdir -p "$A_OUT"
tmux new -d -s t5w175ag56 -c "$HOME/RLinf" "MAX_EPOCHS=40 bash examples/embodiment/run_t5_pi05_w175_above_ue1_g56.sh; echo SCHED_EXIT=\$?; sleep 86400"
t0=$(date +%s)
while :; do
    tr '\r' '\n' < "$A_OUT/above_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$A_OUT/sched.log" 2>/dev/null && { log "above run attempt failed: $(tail -2 "$A_OUT/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t5w175ag56 2>/dev/null || { log "above run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "above run: no first iteration within 90 min"; break; }
    sleep 60
done
log "above run first iteration: $(tr '\r' '\n' < "$A_OUT/above_a0.log" 2>/dev/null | grep -E 'success_once=|approx_kl=' | head -2 | tr -s ' ' | tr '\n' ' ') | $(tr '\r' '\n' < "$A_OUT/above_a0.log" 2>/dev/null | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$A_OUT/above_a0.log" 2>/dev/null) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; above run continues in tmux t5w175ag56 (sched log $A_OUT/sched.log) ==="
