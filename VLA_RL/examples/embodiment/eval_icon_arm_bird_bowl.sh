#!/bin/bash
# Real-robot (ICON xArm 7) evaluation of the bird -> bowl policy through the same path as the PPO rollouts
# (ssh tunnel -> scripts/hardware/rl_env_server.py on the robot PC, operator judges with s / f).
# Eval mode samples WITHOUT exploration noise (deterministic flow ODE); CPG and the prompt are those of the
# training config. Stop the trainer first: the robot server serves one client at a time.
#
# Usage:  CUDA_VISIBLE_DEVICES=5,6 bash examples/embodiment/eval_icon_arm_bird_bowl.sh <episodes> [checkpoint] [hydra overrides...]
#   checkpoint: a run checkpoint dir .../checkpoints/global_step_N (or its full_weights.pt),
#               or "base" (default) for the original converted checkpoint the training started from.
#   CONFIG=<config name>  evaluate another icon-arm training config (default: the bird -> bowl one), e.g.
#               CONFIG=icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5
# Result: EVAL_METRICS line + <log dir>/eval_result.json; per-episode lines in the robot PC's episodes.jsonl.
N=${1:?usage: eval_icon_arm_bird_bowl.sh <episodes> [checkpoint|base] [hydra overrides...]}
CKPT=${2:-base}
shift; [ $# -gt 0 ] && shift

HERE="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
CKPT_OVERRIDE=""
TAG=base
if [ "$CKPT" != "base" ]; then
    [ -d "$CKPT" ] && CKPT="${CKPT%/}/actor/model_state_dict/full_weights.pt"
    [ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
    # runner.ckpt_path (weights only) on top of rollout.model.model_path, which keeps providing the norm stats
    CKPT_OVERRIDE="runner.ckpt_path=$CKPT"
    TAG=$(echo "$CKPT" | grep -o "global_step_[0-9]*" | head -1); TAG=${TAG:-ckpt}
fi
export LOG_DIR=${LOG_DIR:-"$(dirname "$(dirname "$HERE")")/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG:-icon_arm_bird_bowl}_eval_${TAG}"}
ENTRY=eval_embodied_agent.py exec bash "$HERE/run_icon_arm_bird_bowl_ppo.sh" "${CONFIG:-}" \
    runner.only_eval=True algorithm.eval_rollout_epoch=$N env.eval.episodes_per_iteration=$N \
    +env.eval.task_suite_name=icon_arm $CKPT_OVERRIDE "$@"
