#!/bin/bash
# 2026-10-22: re-measure the GR00T T6 5-run search candidates with the RLinf eval path (orig DeLock ckpt, CPG w4.5,
# negative "put white mug on left plate", init 55, 20 env x 2 = 40 episodes each) before choosing the RL positive prompt.
# Search numbers are 10 episodes/prompt and selection-biased (T5: 45% search -> 25% here). GPU 2 only.
# 2026-10-22 01:12 v2 (user: "20회씩만"): 20 env x 1 epoch = 20 episodes per prompt (algorithm.eval_rollout_epoch=1). Output: logs/t6_groot_peval20/peval.tsv, tmux t6peval20.
# DO NOT edit while running; copy instead.
set -o pipefail
cd "$HOME/RLinf" || exit 1
GPU=${GPU:-2}
OUT="$HOME/RLinf/logs/t6_groot_peval20"; mkdir -p "$OUT"
TSV="$OUT/peval.tsv"; EVAL_CFG=eval_t6_right_groot_cpg_g2
log() { echo "[$(date +'%F %T')] $*" | tee -a "$OUT/chain.log"; }
[ -s "$TSV" ] || printf 'name\tprompt\tsuccess_once\tsuccess_at_end\tepisode_len\tn\tlog\n' > "$TSV"
run_eval(){  # run_eval <name> <prompt>
    local name=$1 pr=$2
    local logf="$OUT/eval_${name}.out"
    log "EVAL START $name prompt='$pr'"
    CUDA_VISIBLE_DEVICES=$GPU RAY_PORT=6402 bash examples/embodiment/run_t6_groot_eval.sh "$EVAL_CFG" \
        "actor.model.prompt_override=$pr" "runner.logger.experiment_name=eval_t6_right_groot_cpg_$name" "algorithm.eval_rollout_epoch=1" > "$logf" 2>&1
    local rc=$?
    local m; m=$(grep -o 'EVAL_METRICS {.*}' "$logf" | tail -1 | sed 's/EVAL_METRICS //')
    local so; so=$(printf '%s' "$m" | python3 -c 'import sys,json
s=sys.stdin.read().strip(); d=json.loads(s) if s else {}
print("\t".join(str(d.get(k,"NA")) for k in ("success_once","success_at_end","episode_len","num_trajectories")))' 2>/dev/null)
    printf '%s\t%s\t%s\t%s\n' "$name" "$pr" "${so:-NA	NA	NA	NA}" "$logf" >> "$TSV"
    log "EVAL END   $name rc=$rc metrics: ${m:-none}"
}
log "=== T6 GR00T prompt re-measure (GPU $GPU, 20 ep each) ==="
run_eval base        "put white mug on right plate"
run_eval atop        "put white mug atop right plate"
run_eval that        "put that white mug on right plate"
run_eval movethat    "move that white mug to right plate"
run_eval ontothe     "put white mug onto the right plate"
run_eval deposit     "deposit white mug onto the right hand plate"
run_eval ontomost    "put white mug onto rightmost plate"
log "=== done ==="; column -t -s $'\t' "$TSV" | cut -c1-160 | tee -a "$OUT/chain.log"
( source .venv-gr00t/bin/activate && ray stop --force ) >/dev/null 2>&1; sleep 5
pkill -9 -u "$USER" -f "^ray::" 2>/dev/null
touch "$OUT/peval.done"
