#!/bin/bash
# 2026-10-31 01:5x (user: "만약 초기 3step까지의 성공률이 35%이하면 종료하고 go open upper microwave 얘로 해봐라"):
# wait for the pull run (tmux t5pullg5, GPU 5, run_t5_pi05_pull_ue1_g5.sh) to log its first 3 iterations (it0-2 = critic-warmup, policy frozen),
# take the MEAN of their env success_once; if <= 0.35 -> stop the pull run (tmux, scheduler, train, Ray), remove its (empty/partial) ckpt dir,
# and launch the 'go open upper microwave' run (run_t5_pi05_go_ue1_g5.sh, tmux t5gog5, MAX_EPOCHS 40); otherwise leave the pull run alone.
# wandb of the pull run is left as-is (no backfill; user 10-31 "wandb 기록된건 놔두고").  Cancel with: tmux kill-session -t t5gate
# v2 (02:4x): the 02:10 re-arm aborted at once because the failure grep saw the OLD "RETRY 1/2" line (02:01 OOM) in sched.log; v2 only
# inspects sched.log lines after the LATEST run header ("=== pi0.5 T5 searched prompt" line) via sched_tail().
set -o pipefail
cd "$HOME/RLinf" || exit 1
P_OUT=$HOME/RLinf/logs/t5_pi05_pull_ue1_g5; LOG=$P_OUT/gate_go_chain.log
P_CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w2.5_pull_ue1_g5
G_OUT=$HOME/RLinf/logs/t5_pi05_go_ue1_g5
THRESH=0.35
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
sched_tail(){ tac "$P_OUT/sched.log" 2>/dev/null | sed "/=== pi0.5 T5 searched prompt/q"; }
succ_list(){ tr '\r' '\n' < "$P_OUT/pull_a0.log" 2>/dev/null | grep -oE "success_once=[0-9.]+" | grep -oE "[0-9.]+$"; }
kill_all(){
    tmux kill-session -t t5pullg5 2>/dev/null; sleep 2
    pkill -u "$USER" -f "run_t5_pi05_pull_ue1_g[5].sh" 2>/dev/null
    pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 10
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
    if [ "$(nprocs)" -gt 0 ]; then sleep 20; pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5; fi
}
log "=== gate v2 armed: waiting for 3 success_once rows in $P_OUT/pull_a0.log (threshold mean <= $THRESH -> switch to 'go open upper microwave') ==="
t0=$(date +%s)
while [ "$(succ_list | wc -l)" -lt 3 ]; do
    sched_tail | grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" && { log "ABORT: pull run attempt failed: $(tail -2 "$P_OUT/sched.log" | tr '\n' ' ')"; exit 1; }
    tmux has-session -t t5pullg5 2>/dev/null || { log "ABORT: pull run tmux t5pullg5 gone"; exit 1; }
    [ $(( $(date +%s) - t0 )) -ge 7200 ] && { log "ABORT: no 3 iterations within 120 min"; exit 1; }
    sleep 60
done
S=$(succ_list | head -3 | tr '\n' ' ')
MEAN=$(echo "$S" | awk '{printf "%.4f", ($1+$2+$3)/3}')
log "pull run it0-2 success_once: $S -> mean $MEAN (threshold $THRESH)"
if awk -v m="$MEAN" -v t="$THRESH" 'BEGIN{exit !(m<=t)}'; then
    log "mean <= $THRESH -> stopping pull run and switching to 'go open upper microwave'"
    kill_all
    log "procs left: $(nprocs) ; GPU5 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5)"
    if [ "$(nprocs)" -gt 0 ]; then log "ABORT: processes still alive -> not launching the go run"; exit 1; fi
    if [ -d "$P_CKPT" ]; then log "removing pull ckpt dir $P_CKPT ($(du -sh "$P_CKPT" 2>/dev/null | cut -f1); contents: $(ls "$P_CKPT/checkpoints" 2>/dev/null | tr '\n' ' '))"; rm -rf "$P_CKPT"; fi
    mkdir -p "$G_OUT"
    tmux new -d -s t5gog5 -c "$HOME/RLinf" "MAX_EPOCHS=40 bash examples/embodiment/run_t5_pi05_go_ue1_g5.sh; echo SCHED_EXIT=\$?; sleep 86400"
    log "launched go run in tmux t5gog5 (sched log $G_OUT/sched.log)"
    t1=$(date +%s)
    while :; do
        tr '\r' '\n' < "$G_OUT/go_a0.log" 2>/dev/null | grep -q "success_once=" && break
        grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$G_OUT/sched.log" 2>/dev/null && { log "go run attempt failed: $(tail -2 "$G_OUT/sched.log" | tr '\n' ' ')"; break; }
        tmux has-session -t t5gog5 2>/dev/null || { log "go run tmux gone"; break; }
        [ $(( $(date +%s) - t1 )) -ge 5400 ] && { log "go run: no first iteration within 90 min"; break; }
        sleep 60
    done
    log "go run first iteration: $(tr '\r' '\n' < "$G_OUT/go_a0.log" 2>/dev/null | grep -E 'success_once=' | head -1 | grep -oE '(episode_len|num_trajectories|success_once|returns_mean|approx_kl|clip_fraction|explained_variance)=[-0-9.e]+' | tr '\n' ' ') | wandb: $(grep -m1 -o 'View run at .*' "$G_OUT/go_a0.log" 2>/dev/null)"
    log "=== chain done; go run continues in tmux t5gog5 ==="
else
    log "mean > $THRESH -> pull run continues in tmux t5pullg5; nothing done"
    log "=== chain done (no switch) ==="
fi
