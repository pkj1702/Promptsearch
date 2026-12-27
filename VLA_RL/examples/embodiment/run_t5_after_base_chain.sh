#!/bin/bash
# 2026-10-20 (user request): after the BASE-prompt run ends (step-30 guard or natural end), on GPU 5 only:
#   (1) w-sweep eval of the oven-unit run checkpoints (10 evals x 40 episodes, init 0), then
#   (2) BASE-prompt retrain with ONLY critic_warmup_steps changed (120 = 3 iterations) via run_t5_groot_base_cw120_g5.sh.
# DO NOT edit while running (bash reads incrementally); copy instead.
# tmux t5chain; log logs/t5_groot_chain/chain.log; sweep results logs/t5_groot_chain/wsweep.tsv; marker wsweep.done
set -o pipefail
cd "$HOME/RLinf" || exit 1
GPU=${GPU:-5}
OUT="$HOME/RLinf/logs/t5_groot_chain"; mkdir -p "$OUT"
log(){ echo "[$(date +'%F %T')] $*" | tee -a "$OUT/chain.log"; }
CK=/ICONAS/users/kyungjoon/rlinf_ckpt/t5_groot_ppo_cpg_neg_w3.0_g5/checkpoints
S50=$CK/global_step_50/actor/model_state_dict/full_weights.pt
S10=$CK/global_step_10/actor/model_state_dict/full_weights.pt
EVAL_CFG=eval_t5_upper_groot_cpg_ovenunit_g6   # 20 env x 2 epochs = 40 episodes from init 0; prompt "open upper microwave oven unit"; w overridden below

log "=== chain started: waiting for the base run (tmux t5base5) to end ==="
while tmux has-session -t t5base5 2>/dev/null; do sleep 120; done
log "base run tmux gone. guard.log: $(tail -1 logs/t5_groot_base_g5/guard.log 2>/dev/null)"
pkill -u "$USER" -f "train_embodied_agen[t].py" 2>/dev/null; sleep 5
( source .venv-gr00t/bin/activate && ray stop --force ) >/dev/null 2>&1; sleep 10
pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; sleep 5
log "GPU $GPU after cleanup: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$GPU")"

# ---------- (1) w sweep ----------
TSV="$OUT/wsweep.tsv"
printf 'name\tckpt\tprompt\tw\tsuccess_once\tsuccess_at_end\tepisode_len\tn\tlog\n' > "$TSV"
run_eval(){  # run_eval <name> <ckpt .pt | none> <ovenunit|base> <w>
    local name=$1 ck=$2 pr=$3 w=$4
    local ov="actor.model.cpg_guidance_scale=$w runner.logger.experiment_name=$name"
    [ "$ck" != "none" ] && ov="$ov runner.ckpt_path=$ck"
    [ "$pr" = "base" ] && ov="$ov actor.model.prompt_override=null"
    local logf="$OUT/eval_${name}.out"
    log "EVAL START $name (prompt=$pr w=$w ckpt=$ck)"
    CUDA_VISIBLE_DEVICES=$GPU RAY_PORT=6400 bash examples/embodiment/run_t5_groot_eval.sh "$EVAL_CFG" $ov > "$logf" 2>&1
    local rc=$?
    local m; m=$(grep -o 'EVAL_METRICS {.*}' "$logf" | tail -1 | sed 's/EVAL_METRICS //')
    local so; so=$(printf '%s' "$m" | python3 -c 'import sys,json
s=sys.stdin.read().strip(); d=json.loads(s) if s else {}
print("\t".join(str(d.get(k,"NA")) for k in ("success_once","success_at_end","episode_len","num_trajectories")))' 2>/dev/null)
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$ck" "$pr" "$w" "${so:-NA	NA	NA	NA}" "$logf" >> "$TSV"
    log "EVAL END   $name rc=$rc metrics: ${m:-none}"
}
run_eval s50_ovenunit_w1 "$S50" ovenunit 1.0
run_eval s50_ovenunit_w2 "$S50" ovenunit 2.0
run_eval s50_ovenunit_w3 "$S50" ovenunit 3.0
run_eval s50_ovenunit_w4 "$S50" ovenunit 4.0
run_eval s10_ovenunit_w2 "$S10" ovenunit 2.0
run_eval s10_ovenunit_w3 "$S10" ovenunit 3.0
run_eval s10_ovenunit_w4 "$S10" ovenunit 4.0
run_eval s50_base_w1 "$S50" base 1.0
run_eval s50_base_w3 "$S50" base 3.0
run_eval orig_ovenunit_w1 none ovenunit 1.0
log "=== w sweep done ==="; column -t -s $'\t' "$TSV" | cut -c1-140 | tee -a "$OUT/chain.log"
( source .venv-gr00t/bin/activate && ray stop --force ) >/dev/null 2>&1; sleep 10
pkill -9 -u "$USER" -f "^ray::" 2>/dev/null; sleep 5
touch "$OUT/wsweep.done"

# ---------- (2) BASE prompt + critic_warmup_steps 120 ----------
log "=== starting BASE-prompt critic-warmup run (run_t5_groot_base_cw120_g5.sh, GPU $GPU) ==="
GPU=$GPU bash examples/embodiment/run_t5_groot_base_cw120_g5.sh
log "=== chain finished rc=$? ==="
