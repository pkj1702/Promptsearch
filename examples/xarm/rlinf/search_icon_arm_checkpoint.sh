#!/bin/bash
# Run one of the DeLock checkpoints on the real xArm 7, on ONE GPU. Not started directly: search_icon_arm_<task>.sh sets
# TASK, CKPT_NAME, REPO_ID and TRAINED_PROMPT and sources this file.
#
# Usage:  CUDA_VISIBLE_DEVICES=<one gpu> bash examples/embodiment/search_icon_arm_<task>.sh \
#             [episodes] [step] ["<prompt>"] [cpg_w] [hydra overrides...]
#   episodes default 10, step default 3000, prompt default: the instruction the checkpoint was trained on
#   no cpg_w (or "off"): plain policy under <prompt>
#   cpg_w, e.g. 3.0:     CPG with the trained instruction as negative prompt and that scale
#   Positional arguments end at the first key=value argument; everything from there on goes to hydra.
#   GPU_ID=<index>        used instead of CUDA_VISIBLE_DEVICES
#   TORCH_ROOT=<dir>      folder with the converted checkpoints (default ~/openpi/checkpoints/torch)
#   CKPT=<dir>            one converted checkpoint directory
#   NEGATIVE="<prompt>"   another CPG negative prompt (only used with cpg_w)
#   WANDB_MODE=online     upload to wandb (default offline)
#   DRY_RUN=1             print what would run and exit; nothing is started or stopped
# prompt_search_xarm.py starts it with EVAL_ENTRY=serve_eval_icon_arm.py.
USAGE='usage: [CUDA_VISIBLE_DEVICES=<one gpu>] search_icon_arm_<task>.sh [episodes] [step] ["<prompt>"] [cpg_w] [hydra overrides...]'
die() { echo "ERROR: $*" >&2; echo "$USAGE" >&2; exit 1; }

# Up to four positional arguments; the first key=value argument starts the hydra overrides.
POS=()
while [ $# -gt 0 ] && [ ${#POS[@]} -lt 4 ] && [[ "$1" != *=* ]]; do POS+=("$1"); shift; done
N=${POS[0]:-10}
STEP=${POS[1]:-3000}
PROMPT=${POS[2]:-$TRAINED_PROMPT}
W=${POS[3]:-off}
for a in "$@"; do [[ "$a" == *=* ]] || die "'$a' is not a hydra override (key=value); positional arguments are episodes, step, prompt, cpg_w"; done

[[ "$N" =~ ^[0-9]+$ ]] || die "episodes must be a number, got '$N'"
[[ "$STEP" =~ ^[0-9]+$ ]] || die "step must be a number, got '$STEP' (order: episodes, step, prompt, cpg_w)"
[ -n "$PROMPT" ] || die "prompt is empty"
[[ "$W" = off || "$W" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "cpg_w must be a number or 'off', got '$W'"

# One GPU: GPU_ID wins, then a single-index CUDA_VISIBLE_DEVICES, then 0.
if [ -n "${GPU_ID:-}" ]; then
    :
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPU_ID=$CUDA_VISIBLE_DEVICES
else
    GPU_ID=0
fi
[[ "$GPU_ID" =~ ^[0-9]+$ ]] || die "this eval runs on ONE GPU, got '$GPU_ID' (set CUDA_VISIBLE_DEVICES=<index> or GPU_ID=<index>)"

NEGATIVE=${NEGATIVE:-$TRAINED_PROMPT}
HERE="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO="$(dirname "$(dirname "$HERE")")"
CKPT=${CKPT:-${TORCH_ROOT:-$HOME/openpi/checkpoints/torch}/${CKPT_NAME}_${STEP}}
CKPT=${CKPT%/}
if [ ! -f "$CKPT/model.safetensors" ]; then
    echo "checkpoint not found: $CKPT"
    echo "merge the LoRA weights and convert the checkpoint to PyTorch first (see the README), or set TORCH_ROOT / CKPT"
    exit 1
fi
[ -f "$CKPT/$REPO_ID/norm_stats.json" ] || { echo "norm stats not found: $CKPT/$REPO_ID/norm_stats.json"; exit 1; }

export CONFIG=icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5   # single-GPU placement; everything task-specific is overridden below
[ -f "$HERE/config/$CONFIG.yaml" ] || { echo "config not found: $HERE/config/$CONFIG.yaml"; exit 1; }

SLUG=$(echo "$PROMPT" | tr ' ' '_' | tr -cd 'A-Za-z0-9_')
if [ "$W" = "off" ]; then
    TAG="${TASK}_${SLUG}_${STEP}_nocpg"
    CPG=(actor.model.openpi.cpg_enable=False)
else
    TAG="${TASK}_${SLUG}_${STEP}_cpg_w${W}"
    CPG=(actor.model.openpi.cpg_enable=True "actor.model.openpi.cpg_negative_prompt=${NEGATIVE}" "actor.model.openpi.cpg_guidance_scale=${W}")
fi

# All three variables: the launcher takes GPU first, and a stale RLINF_PHYSICAL_ACCELERATORS in the shell would win otherwise.
export GPU=$GPU_ID CUDA_VISIBLE_DEVICES=$GPU_ID RLINF_PHYSICAL_ACCELERATORS=$GPU_ID
export WANDB_MODE=${WANDB_MODE:-offline}
export LOG_DIR="$REPO/logs/$(date +'%Y%m%d-%H:%M:%S')-icon_arm_eval_${TAG}"

# A Ray head keeps the GPUs it was started with. Replace one that is not pinned to GPU $GPU_ID alone, unless an RLinf
# job is using it (then stop: this script never takes a head away from a running job).
RAYLET=$(pgrep -u "$USER" -x raylet | head -1)
if [ -n "$RAYLET" ]; then
    HEAD_GPUS=$(tr '\0' '\n' < /proc/$RAYLET/environ | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
    if [ "$HEAD_GPUS" != "$GPU_ID" ]; then
        if pgrep -u "$USER" -f "[e]mbodied_agent.py|[s]erve_eval_icon_arm.py" >/dev/null; then
            echo "Ray head is pinned to GPU(s) '$HEAD_GPUS' and an RLinf job is running on it; not touching it. Stop that job first."
            exit 1
        fi
        echo "Ray head is pinned to GPU(s) '$HEAD_GPUS', not $GPU_ID: stopping it (idle) so the launcher starts one on GPU $GPU_ID."
        if [ -z "${DRY_RUN:-}" ]; then
            source "$REPO/.venv/bin/activate"
            ray stop >/dev/null 2>&1
            for _ in $(seq 30); do pgrep -u "$USER" -x raylet >/dev/null || break; sleep 1; done
            pgrep -u "$USER" -x raylet >/dev/null && { echo "Ray head did not stop"; exit 1; }
        fi
    else
        echo "Ray head already pinned to GPU $GPU_ID: reusing it."
    fi
fi

CMD=(bash "$HERE/eval_icon_arm_bird_bowl.sh" "$N" base
    "actor.model.model_path=$CKPT"   # rollout.model.model_path interpolates this one
    "actor.model.openpi_data.repo_id=$REPO_ID"
    "${CPG[@]}"
    "env.eval.task_description=${PROMPT}"
    "runner.logger.experiment_name=icon_arm_eval_${TAG}" "$@")
echo "$TASK | GPU $GPU_ID | step $STEP | prompt '$PROMPT' | CPG $W$([ "$W" != off ] && echo " (negative '$NEGATIVE')") | $N episodes"
echo "LOG_DIR=$LOG_DIR"
echo "wandb: $WANDB_MODE"
if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
exec "${CMD[@]}"
