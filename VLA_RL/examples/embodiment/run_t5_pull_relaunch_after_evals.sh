#!/bin/bash
# 2026-10-31 02:0x: the pull run (run_t5_pi05_pull_ue1_g5.sh, GPU 5) OOM-died at 02:01 after it0 (36.8%) because two pi0.5 eval servers
# (base-prompt w2.0 / w4.0 confirm, tmux t5w20 / t5w40, ports 8405/8406) shared the 46 GB GPU.  This chain waits for both eval drivers to
# finish (they stop their own servers), verifies GPU 5 is free, relaunches the pull run from scratch (tmux t5pullg5, MAX_EPOCHS 40) and
# re-arms the it0-2 <=35% gate (run_t5_pull_gate_go_chain.sh, tmux t5gate), then reports the first iteration.  Cancel: tmux kill-session -t t5relaunch
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t5_pi05_pull_ue1_g5; LOG=$OUT/relaunch_chain.log
D2=$HOME/openpi/data/libero/t5_pi05_base_w2.0_confirm30_2026-10-31; D4=$HOME/openpi/data/libero/t5_pi05_base_w4.0_confirm40_2026-10-31
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
gpu5(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5; }
log "=== relaunch chain armed: waiting for w2.0 and w4.0 eval drivers to finish ==="
t0=$(date +%s)
while ! { grep -q "=== DONE" "$D2/driver.log" 2>/dev/null && grep -q "=== DONE" "$D4/driver.log" 2>/dev/null; }; do
    grep -qE "SERVER DIED|NEVER READY|ABORT" "$D2/driver.log" "$D4/driver.log" 2>/dev/null && { log "an eval driver failed: $(grep -hE 'SERVER DIED|NEVER READY|ABORT' $D2/driver.log $D4/driver.log | head -2 | tr '\n' ' ')"; break; }
    [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "evals not done within 90 min -> proceeding to check GPU anyway"; break; }
    sleep 30
done
log "evals: w2.0 $(tail -n 1 "$D2/summary.csv" 2>/dev/null) | w4.0 $(tail -n 1 "$D4/summary.csv" 2>/dev/null)"
pkill -u "$USER" -f "serve_polic[y].py" 2>/dev/null; sleep 10
for i in $(seq 1 20); do [ "$(gpu5)" -lt 6000 ] && [ "$(pgrep -u "$USER" -fc 'serve_polic[y]|main_single_tas[k]')" -eq 0 ] && break; sleep 15; done
log "GPU5 MiB: $(gpu5); serve_policy/main_single_task procs: $(pgrep -u "$USER" -fc 'serve_polic[y]|main_single_tas[k]')"
if [ "$(gpu5)" -ge 6000 ]; then log "ABORT: GPU 5 still busy"; exit 1; fi
if [ "$(pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::')" -gt 0 ]; then log "ABORT: RL processes still alive"; exit 1; fi
rm -rf /ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w2.5_pull_ue1_g5 2>/dev/null
tmux new -d -s t5pullg5 -c "$HOME/RLinf" "MAX_EPOCHS=40 bash examples/embodiment/run_t5_pi05_pull_ue1_g5.sh; echo SCHED_EXIT=\$?; sleep 86400"
log "relaunched pull run in tmux t5pullg5 (fresh; log $OUT/pull_a0.log)"
sleep 5
tmux new -d -s t5gate -c "$HOME/RLinf" "bash examples/embodiment/run_t5_pull_gate_go_chain.sh; sleep 86400"
log "re-armed gate chain in tmux t5gate (it0-2 mean <= 0.35 -> go run)"
t1=$(date +%s)
while :; do
    tr '\r' '\n' < "$OUT/pull_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$OUT/sched.log" 2>/dev/null && tail -n 1 "$OUT/sched.log" | grep -qE "RETRY|GIVE UP|rc=[1-9]" && { log "relaunched run failed: $(tail -1 "$OUT/sched.log")"; break; }
    [ $(( $(date +%s) - t1 )) -ge 5400 ] && { log "no first iteration within 90 min"; break; }
    sleep 60
done
log "pull run first iteration: $(tr '\r' '\n' < "$OUT/pull_a0.log" 2>/dev/null | grep -E 'success_once=' | head -1 | grep -oE '(episode_len|num_trajectories|success_once|returns_mean|approx_kl|clip_fraction|explained_variance)=[-0-9.e]+' | tr '\n' ' ') | wandb: $(grep -m1 -o 'View run at .*' "$OUT/pull_a0.log" 2>/dev/null) | GPU5 MiB $(gpu5)"
log "=== relaunch chain done ==="
