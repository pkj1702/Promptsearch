#!/bin/bash
# Checkpoint trained on "put green bell pepper on plate". Usage: see search_icon_arm_checkpoint.sh.
TASK=green_bell_pepper
CKPT_NAME=pi05_icon_arm_green_bell_pepper_on_plate_delock_l0.1   # directory name without the step
REPO_ID=kyungjoon/icon_arm_green_bell_pepper_on_plate   # norm stats: <checkpoint>/$REPO_ID/norm_stats.json
TRAINED_PROMPT="put green bell pepper on plate"
source "$(dirname "${BASH_SOURCE[0]}")/search_icon_arm_checkpoint.sh"
