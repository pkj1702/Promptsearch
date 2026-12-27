#!/bin/bash
# 2026-11-02 01:0x (re-armed for GPU 5 after "6번이 아니라 5번만 써"; original 00:5x user: "이 실험 끝나고 t3[=T1S] milk in basket도 ood task에 대해 base prompt로 학습을 pi0.5에서 돌려봐라"):
# (1) wait for the T3 searched-prompt run, resumed on GPU 5 (tmux t3w40sg5, run_t3_pi05_w40_set_ue1_g5_resume.sh), to finish by itself
#     ("=== DONE rc=" in logs/t3_pi05_w40_set_ue1_g5/sched.log); ABORT if that tmux dies;
# (2) make sure its tmux / train / Ray processes are gone (T3 set checkpoints are KEPT - no delete instruction);
# (3) check the converted T1S torch ckpt exists; (4) launch the T1S base-prompt run "put milk in basket" w1.5 on GPU 5
#     (run_t1s_pi05_w15_base_ue1_g5.sh, tmux t1sw15g5, 40 it, fresh wandb) and log its first iteration.
# Cancel with: tmux kill-session -t t1schain      Log: logs/t1s_pi05_w15_base_ue1_g5/t3set_done_t1s_chain.log
set -o pipefail
cd "$HOME/RLinf" || exit 1
G6_OUT=$HOME/RLinf/logs/t3_pi05_w40_set_ue1_g5
T3_CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t3_pi05_ppo_cpg_neg_w4.0_set_ue1_g56/checkpoints
A_OUT=$HOME/RLinf/logs/t1s_pi05_w15_base_ue1_g5; mkdir -p "$A_OUT"; LOG=$A_OUT/t3set_done_t1s_chain.log
MODEL=/home/kyungjoon/openpi/checkpoints/torch/pi05_t1s_orange_juice_shared_delock_l0.1_5000
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
log "=== chain armed: waiting for '=== DONE rc=' in $G6_OUT/sched.log (T3 set run on GPU 5, ~30 it x 15-18 min from ~01:05 -> ~09:30-10:30 PST) ==="
t0=$(date +%s)
while ! grep -q "=== DONE rc=" "$G6_OUT/sched.log" 2>/dev/null; do
    if [ -f "$G6_OUT/sched.log" ] && ! tmux has-session -t t3w40sg5 2>/dev/null; then
        log "ABORT: T3 g5 run tmux t3w40sg5 gone without a DONE line (ckpts: $(ls "$T3_CKPT" 2>/dev/null | tr '\n' ' ')) -> T1S run not launched"; exit 1
    fi
    grep -q "GIVE UP" "$G6_OUT/sched.log" 2>/dev/null && { log "ABORT: T3 g5 run gave up: $(tail -1 "$G6_OUT/sched.log" | cut -c1-160) -> T1S run not launched"; exit 1; }
    [ $(( $(date +%s) - t0 )) -ge 54000 ] && { log "ABORT: T3 g5 run not finished within 15 h"; exit 1; }
    sleep 60
done
rc=$(grep -o "=== DONE rc=[0-9]*" "$G6_OUT/sched.log" | tail -1 | sed 's/.*rc=//')
log "T3 set g5 run finished: rc=$rc ; ckpts: $(ls "$T3_CKPT" 2>/dev/null | tr '\n' ' ') ; last success_once: $(cat "$G6_OUT"/set_g5_a*.log | tr '\r' '\n' | grep -o 'success_once=[0-9.]*' | tail -5 | tr '\n' ' ')"
if [ "$rc" != "0" ]; then log "ABORT: T3 g5 run rc=$rc -> T1S run not launched"; exit 1; fi
sleep 20
tmux kill-session -t t3w40sg5 2>/dev/null; sleep 2
pkill -u "$USER" -f "run_t3_pi05_w40_set_ue1_g5_resum[e].sh" 2>/dev/null
if [ "$(nprocs)" -gt 0 ]; then
    pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
fi
log "procs left: $(nprocs) ; GPU5 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) ; memory.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB ; T3 set ckpt dir kept ($(du -sh "$(dirname "$T3_CKPT")" 2>/dev/null | cut -f1))"
if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> T1S run not launched"; exit 1; fi
[ -s "$MODEL/model.safetensors" ] && [ -f "$MODEL/physical-intelligence/libero/norm_stats.json" ] || { log "ABORT: converted T1S ckpt missing/incomplete at $MODEL -> T1S run not launched"; exit 1; }
log "launching T1S base-prompt 'put milk in basket' w1.5 run (GPU 5, 40 it, fresh wandb) in tmux t1sw15g5"
tmux new -d -s t1sw15g5 -c "$HOME/RLinf" "GPU=5 MAX_EPOCHS=40 bash examples/embodiment/run_t1s_pi05_w15_base_ue1_g5.sh; echo SCHED_EXIT=\$?; sleep 86400"
t0=$(date +%s)
while :; do
    cat "$A_OUT"/base_a*.log 2>/dev/null | tr '\r' '\n' | grep -q "success_once=" && break
    grep -qE "GIVE UP" "$A_OUT/sched.log" 2>/dev/null && { log "T1S run gave up: $(tail -2 "$A_OUT/sched.log" | tr '\n' ' ' | cut -c1-300)"; break; }
    tmux has-session -t t1sw15g5 2>/dev/null || { log "T1S run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 6000 ] && { log "T1S run: no first iteration within 100 min"; break; }
    sleep 60
done
log "T1S sched: $(grep -E 'START|END|RETRY' "$A_OUT/sched.log" | cut -c1-160 | tr '\n' '|')"
log "T1S first iteration: $(cat "$A_OUT"/base_a*.log 2>/dev/null | tr '\r' '\n' | grep -E 'success_once=|approx_kl=' | head -2 | tr -s ' ' | tr '\n' ' ') | $(cat "$A_OUT"/base_a*.log 2>/dev/null | tr '\r' '\n' | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(cat "$A_OUT"/base_a*.log 2>/dev/null | grep -m1 -o 'View run at .*') | GPU5 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) | mem.current $(( $(cat /sys/fs/cgroup/user.slice/user-1029.slice/memory.current) / 1000000000 )) GB"
log "=== chain done; T1S run continues in tmux t1sw15g5 (sched log $A_OUT/sched.log) ==="
