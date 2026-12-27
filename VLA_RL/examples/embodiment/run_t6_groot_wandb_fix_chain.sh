#!/bin/bash
# 2026-10-23 16:05 (user: "wandb 기록도 이어서"): the 14:50 resumed run attached to wandb run ui9rgldr (client step counter 23, step 20
# dropped as expected) but its wandb-core delivers NOTHING to the server (heartbeatAt frozen at the 14:50:57 init, server line counters
# unchanged for >1 h, no error in debug-internal/core logs), while every isolated resume test from the same venv works (finished run,
# crashed run, the crashed run fz72njfw created by this very training).  ptrace is blocked (yama scope 1), so the live wandb-core
# cannot be inspected.  Cheapest recovery = restart at the next checkpoint boundary:
#   wait for global_step_25 to be complete (scheduler cache-dropper line in sched.log) -> stop tmux t6g6/train/Ray
#   -> backfill tensorboard scalars for steps >= 23 into ui9rgldr (wandb_backfill_from_tb.py)
#   -> relaunch run_t6_groot_g6_resume_wb.sh (resumes from global_step_25, same wandb run) with WANDB_CORE_DEBUG=true
#   -> poll the server heartbeat for 12 min and log whether delivery works now.
# Cancel BEFORE "stopping run" appears in logs/t6_groot_g6/wandb_fix_chain.log with:  tmux kill-session -t t6wbfix
set -o pipefail
cd "$HOME/RLinf" || exit 1
OUT=$HOME/RLinf/logs/t6_groot_g6; LOG=$OUT/wandb_fix_chain.log
CKPT=/ICONAS/users/kyungjoon/rlinf_ckpt/t6_groot_ppo_cpg_neg_w4.5_g2/checkpoints
TB_DIR="$HOME/RLinf/logs/20261023-14:50:40-libero_t6_ppo_gr00t_cpg_neg_w4.5_g2/tensorboard"
PY=$HOME/RLinf/.venv-gr00t/bin/python
NOISE='NumPy C-API|absl|oneDNN|cpu_feature|AVX|^$|Loaded credentials|^Traceback|^  File |^    |ModuleNotFoundError|During handling|RuntimeError: module'
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }
server_status(){ USE_TF=0 "$PY" - 2>/dev/null <<'PY'
import wandb
try:
    from wandb_gql import gql
except ImportError:
    from wandb.sdk.internal.internal_api import gql
api = wandb.Api()
q = gql("""query S($project: String, $entity: String, $name: String!) { model(name: $project, entityName: $entity) { bucket(name: $name) { state heartbeatAt logLineCount historyLineCount } } }""")
print(api.client.execute(q, variable_values={"project":"delock_cpg_rl","entity":"pkj1702-yonsei-university","name":"ui9rgldr"})["model"]["bucket"])
PY
}

log "=== wandb fix chain armed: waiting for global_step_25 (cache-dropped line in sched.log); cancel: tmux kill-session -t t6wbfix ==="
while ! grep -q "cache dropped for $CKPT/global_step_25 " "$OUT/sched.log" 2>/dev/null; do
    tmux has-session -t t6g6 2>/dev/null || { log "ABORT: tmux t6g6 disappeared before global_step_25 (run died?) -> nothing done"; exit 1; }
    sleep 60
done
log "global_step_25 complete -> stopping run (tmux t6g6, train process, Ray)"
tmux kill-session -t t6g6 2>/dev/null; sleep 2
pkill -u "$USER" -f "train_embodied_agen[t].py"; sleep 8
( source "$HOME/RLinf/.venv-gr00t/bin/activate" && ray stop --force ) >/dev/null 2>&1; sleep 10
pkill -9 -u "$USER" -f "^ray::"; pkill -9 -u "$USER" -f "train_embodied_agen[t].py"; sleep 5
log "procs left: $(pgrep -fc 'train_embodied_agen[t]|^ray::') ; GPU6 MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6)"
mv "$OUT/t6_a0.log" "$OUT/t6_a0_wandb_nodeliver_1450.log" 2>/dev/null
log "server before backfill: $(server_status)"
log "backfilling tensorboard scalars (steps >= last wandb step + 1) into wandb run ui9rgldr"
USE_TF=0 "$PY" examples/embodiment/wandb_backfill_from_tb.py --run-id ui9rgldr --tb-dir "$TB_DIR" 2>&1 | grep -vE "$NOISE" | tee -a "$LOG"
log "server after backfill: $(server_status)"
log "relaunching scheduler (GPU 6, resume from latest ckpt, wandb run ui9rgldr, WANDB_CORE_DEBUG=true) in tmux t6g6"
tmux new -d -s t6g6 "WANDB_CORE_DEBUG=true bash examples/embodiment/run_t6_groot_g6_resume_wb.sh"
for i in $(seq 1 90); do grep -q "View run at .*ui9rgldr" "$OUT/t6_a0.log" 2>/dev/null && break; sleep 10; done
log "wandb init in new log: $(grep -m1 'Resuming run' "$OUT/t6_a0.log" 2>/dev/null) | resume: $(grep -m1 -o 'Resuming training from checkpoint directory .*' "$OUT/t6_a0.log" 2>/dev/null)"
for i in $(seq 1 12); do sleep 60; log "server: $(server_status)"; done
log "=== chain done. If heartbeatAt above never advanced past the new init time, delivery is still dead: leave training running and backfill from tensorboard at the end (wandb_backfill_from_tb.py). ==="
