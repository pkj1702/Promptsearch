#!/bin/bash
# Checkpoint trained on "put red bird in black basket". Usage: see search_icon_arm_checkpoint.sh.
TASK=bird_basket
CKPT_NAME=pi05_icon_arm_bird_in_basket_delock_l0.1   # directory name without the step
REPO_ID=kyungjoon/icon_arm_bird_in_basket   # norm stats: <checkpoint>/$REPO_ID/norm_stats.json
TRAINED_PROMPT="put red bird in black basket"
source "$(dirname "${BASH_SOURCE[0]}")/search_icon_arm_checkpoint.sh"
