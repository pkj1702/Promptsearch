#!/bin/bash
# Real-robot (ICON xArm 7) evaluation of the GREEN BELL PEPPER checkpoint on its own training task: the checkpoint trained
# on pkj1702/put_green_bell_pepper_on_plate, prompt "put green bell pepper on plate", CPG off. Wrapper over
# eval_icon_arm_bird_bowl.sh (same path as the PPO rollouts: ssh tunnel -> scripts/hardware/rl_env_server.py on
# the robot PC, operator judges with s / f); it only finds the checkpoint + norm stats slot and adds the overrides.
#
# Usage:  CUDA_VISIBLE_DEVICES=<one gpu> bash examples/embodiment/eval_icon_arm_green_bell_pepper_plate.sh [episodes] [hydra overrides...]
#   episodes   default 10
#   CKPT=<dir>     LoRA-merged, torch-converted checkpoint directory.
#                  Default: the only directory matching $TORCH_ROOT/*pepper* (TORCH_ROOT=~/openpi/checkpoints/torch).
#   REPO_ID=<a/b>  norm stats slot. Default: read from the norm_stats.json found under CKPT.
#   DRY_RUN=1      print what would run and exit (no Ray, no robot).
N=${1:-10}
[ $# -gt 0 ] && shift

HERE="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
die() { echo "ERROR: $*" >&2; exit 1; }

# Single-GPU icon-arm config; everything checkpoint-specific in it is overridden below.
export CONFIG=${CONFIG:-icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5}
[ -f "$HERE/config/$CONFIG.yaml" ] || die "config $HERE/config/$CONFIG.yaml is missing (upload it from the robot PC's VLA_RL copy)"

TORCH_ROOT=${TORCH_ROOT:-$HOME/openpi/checkpoints/torch}
if [ -z "${CKPT:-}" ]; then
    shopt -s nullglob
    FOUND=()
    for d in "$TORCH_ROOT"/*pepper*/; do FOUND+=("${d%/}"); done
    shopt -u nullglob
    if [ ${#FOUND[@]} -eq 0 ]; then
        die "no *pepper* directory in $TORCH_ROOT. Merge the LoRA checkpoint and convert it to torch first
       (as for the bird / apple checkpoints), or pass CKPT=<converted checkpoint dir>."
    elif [ ${#FOUND[@]} -gt 1 ]; then
        printf '  %s\n' "${FOUND[@]}" >&2
        die "several bell pepper checkpoints in $TORCH_ROOT (above); choose one with CKPT=<dir>"
    fi
    CKPT=${FOUND[0]}
fi
CKPT=${CKPT%/}
[ -d "$CKPT" ] || die "checkpoint directory not found: $CKPT"
ls "$CKPT"/*.safetensors >/dev/null 2>&1 || die "no *.safetensors in $CKPT (is it the torch-converted checkpoint?)"

# Norm stats: the loader reads <CKPT>/<REPO_ID>/norm_stats.json; the converted checkpoints keep the file in
# <CKPT>/assets/<REPO_ID>/ with a symlink <CKPT>/<owner> -> assets/<owner>.
if [ -z "${REPO_ID:-}" ]; then
    SLOTS=$(find -L "$CKPT" -maxdepth 4 -name norm_stats.json 2>/dev/null \
        | sed -e "s|^$CKPT/||" -e 's|^assets/||' -e 's|/norm_stats.json$||' | sort -u)
    [ -n "$SLOTS" ] || die "no norm_stats.json under $CKPT; copy the JAX checkpoint's assets/ into it"
    [ "$(echo "$SLOTS" | wc -l)" -eq 1 ] || { echo "$SLOTS" >&2; die "several norm stats slots in $CKPT (above); choose one with REPO_ID=<slot>"; }
    REPO_ID=$SLOTS
fi
if [ ! -f "$CKPT/$REPO_ID/norm_stats.json" ]; then
    [ -f "$CKPT/assets/$REPO_ID/norm_stats.json" ] || die "norm stats not found: $CKPT/$REPO_ID/norm_stats.json"
    echo "WARNING: norm stats are only in $CKPT/assets/$REPO_ID. If loading fails, run:" >&2
    echo "           ln -s assets/${REPO_ID%%/*} $CKPT/${REPO_ID%%/*}" >&2
fi

NAME=icon_arm_green_bell_pepper_plate_eval_$(basename "$CKPT")
export LOG_DIR=${LOG_DIR:-"$(dirname "$(dirname "$HERE")")/logs/$(date +'%Y%m%d-%H:%M:%S')-$NAME"}
CMD=(bash "$HERE/eval_icon_arm_bird_bowl.sh" "$N" base
    "actor.model.model_path=$CKPT"
    "actor.model.openpi_data.repo_id=$REPO_ID"
    "env.eval.task_description=put green bell pepper on plate"
    actor.model.openpi.cpg_enable=False
    "runner.logger.experiment_name=$NAME"
    "$@")
echo "checkpoint : $CKPT"
echo "norm stats : $REPO_ID"
echo "episodes   : $N    GPU: ${GPU:-${CUDA_VISIBLE_DEVICES:-<launcher default>}}    config: $CONFIG"
echo "log dir    : $LOG_DIR"
if [ -n "${DRY_RUN:-}" ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
exec "${CMD[@]}"
