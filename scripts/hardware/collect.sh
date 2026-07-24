#!/usr/bin/env bash
# Collect a whole split, one task at a time. Runs on the robot PC.
#
#   ./collect.sh pretrain          # all 6 pretrain tasks
#   ./collect.sh finetune          # all 2 finetune tasks
#   ./collect.sh pretrain push_bin_left    # just one task
#
# Resumable: the recorder counts what is already on disk and only collects the
# remainder, so a Ctrl-C out of any task can be picked up by re-running this.
set -euo pipefail

SPLIT="${1:-}"
ONLY_TASK="${2:-}"
if [[ "$SPLIT" != "pretrain" && "$SPLIT" != "finetune" ]]; then
  echo "usage: $0 {pretrain|finetune} [task_name]" >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ICON_RAW_ROOT="${ICON_RAW_ROOT:-$HOME/icon_arm_data/raw}"
CAMERAS="${ICON_CAMERAS:-camera_top,camera_wrist}"

if ! python -c "import rclpy" 2>/dev/null; then
  echo "error: rclpy not importable. Source the ROS 2 overlay and the collection venv:" >&2
  echo "  source /opt/ros/humble/setup.bash && source ~/xArm_ws/install/setup.bash" >&2
  echo "  source ~/venvs/icon_collect/bin/activate" >&2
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
echo "tasks      : $(echo "$TASKS" | tr '\n' ' ')"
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
