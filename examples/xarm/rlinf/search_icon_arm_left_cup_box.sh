#!/bin/bash
# Checkpoint trained on "put left cup to box". Usage: see search_icon_arm_checkpoint.sh.
TASK=left_cup_box_v2
CKPT_NAME=pi05_icon_arm_left_cup_to_box_v2_delock_l0.1   # directory name without the step
REPO_ID=kyungjoon/icon_arm_left_cup_to_box_v2   # norm stats: <checkpoint>/$REPO_ID/norm_stats.json
TRAINED_PROMPT="put left cup to box"
source "$(dirname "${BASH_SOURCE[0]}")/search_icon_arm_checkpoint.sh"
