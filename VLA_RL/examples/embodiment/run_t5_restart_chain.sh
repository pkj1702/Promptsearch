#!/bin/bash
# 2026-10-27 (user request "그래 재시작해"): the T5 BASE-prompt run (GPU 4) was starved by another user's nice-0 jobs (Ray workers run
# at nice 15 by default; iteration 27's training phase took >3 h).  This chain: (1) resume it from global_step_20 to 30 with
# RAY_worker_niceness=0 (run_t5_pi05_base_n05_g4_r30.sh, foreground); (2) drop the ckpt-30 page cache, backfill the original
# wandb run l5b7xmn3 from its tensorboard (steps <= 27); (3) stop Ray and launch the searched-prompt + critic_warmup240 run
# (run_t5_pi05_wide_cw240_g4.sh, tmux t5wcw4, GPU 4, also nice 0) and report its first iteration.   tmux: t5chain30b
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t5_pi05_base_n05_g4; LOG=$OUT/restart_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_pi05_ppo_cpg_neg_w2.5_base_n05_g4/checkpoints
TB_DIR="$HOME/RLinf/logs/20261026-13:15:49-libero_t5_ppo_openpi_pi05_cpg_neg_w2.5_base_n05_g4/tensorboard"
PY=$HOME/RLinf/.venv-gr00t/bin/python
NOISE='NumPy C-API|absl|oneDNN|cpu_feature|AVX|^$|Loaded credentials|^Traceback|^  File |^    |ModuleNotFoundError|During handling|RuntimeError: module|WARNING Tried to log'
W_OUT=$HOME/RLinf/logs/t5_pi05_wide_cw240_g4
export RAY_worker_niceness=0
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
nprocs(){ pgrep -u "$USER" -fc 'train_embodied_agen[t]|^ray::'; }
ray_clean(){
    pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
    ( source "$HOME/RLinf/.venv/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
    pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; pkill -9 -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
    if [ "$(nprocs)" -gt 0 ]; then sleep 20; pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5; fi
}
drop_cache(){ python3 - "$1" <<'PY'
import os, sys
for root, _, files in os.walk(sys.argv[1]):
    for f in files:
        p = os.path.join(root, f)
        try:
            fd = os.open(p, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass
PY
}
log "=== restart chain: resume base run $CKPT (latest: $(ls "$CKPT" | tail -1)) -> 30 with RAY_worker_niceness=0, then warmup run ==="
ray_clean
log "procs before start: $(nprocs); GPU4 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4); load: $(cut -d' ' -f1-3 /proc/loadavg)"
MAX_EPOCHS=30 bash examples/embodiment/run_t5_pi05_base_n05_g4_r30.sh
rc=$?
log "base resume scheduler exited rc=$rc; ckpts: $(ls "$CKPT" | tr '\n' ' ')"
log "last base rows: $(tr '\r' '\n' < "$OUT/base_r0.log" 2>/dev/null | grep -o 'success_once=[0-9.]*' | tail -4 | tr '\n' ' ')"
if [ -d "$CKPT/global_step_30" ]; then drop_cache "$CKPT/global_step_30"; log "ckpt-30 page cache dropped ($(du -sh "$CKPT/global_step_30" | cut -f1))"; else log "WARNING: global_step_30 missing"; fi
log "backfilling original wandb run l5b7xmn3 from $TB_DIR"
USE_TF=0 "$PY" examples/embodiment/wandb_backfill_from_tb.py --run-id l5b7xmn3 --tb-dir "$TB_DIR" 2>&1 | grep -vE "$NOISE" | tee -a "$LOG"
ray_clean
log "procs: $(nprocs); launching searched-prompt + critic_warmup240 run (GPU 4, nice 0, fresh wandb) in tmux t5wcw4"
mkdir -p "$W_OUT"
tmux new -d -s t5wcw4 "RAY_worker_niceness=0 bash examples/embodiment/run_t5_pi05_wide_cw240_g4.sh"
t0=$(date +%s)
while :; do
    tr '\r' '\n' < "$W_OUT/wcw_a0.log" 2>/dev/null | grep -q "success_once=" && break
    grep -qE "END .* rc=[1-9]|RETRY|GIVE UP" "$W_OUT/sched.log" 2>/dev/null && { log "warmup run attempt failed: $(tail -2 "$W_OUT/sched.log" | tr '\n' ' ')"; break; }
    tmux has-session -t t5wcw4 2>/dev/null || { log "warmup run tmux gone"; break; }
    [ $(( $(date +%s) - t0 )) -ge 10800 ] && { log "warmup run: no first iteration within 180 min"; break; }
    sleep 60
done
log "warmup run first iteration: $(tr '\r' '\n' < "$W_OUT/wcw_a0.log" 2>/dev/null | grep -E 'success_once=|returns_mean=|returns_min=|actor/lr=' | head -4 | tr -s ' ' | tr '\n' ' ') | $(tr '\r' '\n' < "$W_OUT/wcw_a0.log" 2>/dev/null | grep -o 'Step Time: [0-9.]*s' | head -1) | wandb: $(grep -m1 -o 'View run at .*' "$W_OUT/wcw_a0.log" 2>/dev/null) | nice of workers: $(ps -u "$USER" -o ni=,comm= | grep 'ray::' | awk '{print $1}' | sort | uniq -c | tr '\n' ' ')"
log "=== chain done; warmup run continues in tmux t5wcw4 (sched log $W_OUT/sched.log) ==="
