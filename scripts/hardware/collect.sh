#!/usr/bin/env bash
# Collect a whole split, one task at a time. Runs on the robot PC.
#
#   ./collect.sh pretrain          # all 6 pretrain tasks
#   ./collect.sh finetune          # all 2 finetune tasks
#   ./collect.sh kyungjoon         # standalone SFT demos (put_bird_in_basket)
#   ./collect.sh pretrain push_bin_left    # just one task
#
# A batch collected under different conditions (e.g. a wider range of initial object
# positions) keeps the same task name and instruction; give it its own raw root and a
# note, which is written into every episode's meta.json:
#   ICON_RAW_ROOT=~/icon_arm_data/raw_wide_init ICON_NOTE="wide apple initial position range" \
#     ./collect.sh kyungjoon put_apple_on_plate
#
# Resumable: the recorder counts what is already on disk and only collects the
# remainder, so a Ctrl-C out of any task can be picked up by re-running this.
set -euo pipefail

SPLIT="${1:-}"
ONLY_TASK="${2:-}"
if [[ "$SPLIT" != "pretrain" && "$SPLIT" != "finetune" && "$SPLIT" != "kyungjoon" ]]; then
  echo "usage: $0 {pretrain|finetune|kyungjoon} [task_name]" >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ICON_RAW_ROOT="${ICON_RAW_ROOT:-$HOME/icon_arm_data/raw}"
CAMERAS="${ICON_CAMERAS:-camera_top,camera_wrist}"

setup_hint() {
  echo "  Open a FRESH terminal (~/.bashrc already sources ROS + the humble workspace)," >&2
  echo "  then just:  source ~/venvs/pi05_taco/bin/activate" >&2
  echo "  Re-sourcing in THIS shell will not help: ROS overlays are additive, so if" >&2
  echo "  ~/xArm_ws was ever sourced here its python3.8 xarm_msgs keeps winning." >&2
}

if ! python -c "import rclpy" 2>/dev/null; then
  echo "error: rclpy not importable. Source the ROS 2 overlay and the collection venv:" >&2
  setup_hint
  exit 1
fi

# rclpy alone is not enough: it comes from /opt/ros/humble and imports fine even when
# the WRONG workspace is sourced. xarm_msgs is the one that breaks -- ~/xArm_ws builds
# it for python3.8, so under this python3.10 venv its C typesupport fails to load.
# Check it here rather than letting it blow up after the operator has reset the scene.
if ! python -c "
from xarm_msgs.msg import RobotMsg
RobotMsg.__class__.__import_type_support__()
" 2>/dev/null; then
  echo "error: xarm_msgs is unusable from this venv (typesupport failed to load)." >&2
  echo "Almost always the wrong workspace: ~/xArm_ws builds xarm_msgs for python3.8," >&2
  echo "while this venv is python3.10. Source the humble workspace instead:" >&2
  setup_hint
  exit 1
fi

if [[ -n "$ONLY_TASK" ]]; then
  TASKS="$ONLY_TASK"
else
  TASKS="$(python "$HERE/tasks.py" --split "$SPLIT" --names-only)"
fi

echo "split      : $SPLIT"
echo "raw root   : $ICON_RAW_ROOT"
echo "cameras    : $CAMERAS"
echo "note       : ${ICON_NOTE:-(none -- set ICON_NOTE to label this batch in each meta.json)}"
echo "tasks    : $(echo "$TASKS" | tr '\n' ' ')"
echo

for task in $TASKS; do
  echo "=============================================================="
  echo " $task"
  echo "=============================================================="
  echo "Reset the scene for this task, then press Enter."
  read -r _
  python "$HERE/record_node_openpi.py" \
    --task "$task" \
    --cameras "$CAMERAS" \
    --out-root "$ICON_RAW_ROOT"
done

echo
echo "split '$SPLIT' complete. Episode counts:"
find "$ICON_RAW_ROOT/$SPLIT" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | while read -r d; do
  printf '  %-28s %s\n' "$(basename "$d")" "$(find "$d" -mindepth 1 -maxdepth 1 -type d | wc -l)"
done
