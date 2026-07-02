#!/usr/bin/env bash
# Launch the autoresearch loop inside a detached tmux session.
# Survives SSH disconnect. Reattach with:  tmux attach -t autoresearch
#
# Prereqs: GPUs 6,7 free (see nvidia-smi), and .claude/ install present.
# Usage:   ./scripts/launch_autoresearch.sh
#          PERM=skip ./scripts/launch_autoresearch.sh   # fully hands-off (no pauses)
set -euo pipefail
cd /home/nvidia/aayushi/openpi

SESSION="${SESSION:-autoresearch}"
GOAL_FILE="scripts/AR_GOAL.txt"

# permission mode: default = scoped allowlist (.claude/settings.local.json) + auto-accept edits;
# PERM=skip = --dangerously-skip-permissions (never pauses; safety hooks still active).
if [[ "${PERM:-allowlist}" == "skip" ]]; then
  CLAUDE_FLAGS="--dangerously-skip-permissions"
else
  CLAUDE_FLAGS="--permission-mode acceptEdits"
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists — attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

echo "GPU 6/7 memory right now:"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed -n '7,8p'

tmux new-session -d -s "$SESSION" -c /home/nvidia/aayushi/openpi
tmux send-keys -t "$SESSION" "claude $CLAUDE_FLAGS" Enter
sleep 6                                   # let the TUI come up
tmux load-buffer "$GOAL_FILE"             # load the multi-line goal
tmux paste-buffer -p -t "$SESSION"        # -p = bracketed paste (newlines stay literal, not submits)
sleep 1
tmux send-keys -t "$SESSION" Enter        # one Enter submits the whole goal block

echo
echo "Launched autoresearch in tmux session '$SESSION' (mode: ${PERM:-allowlist})."
echo "  attach:  tmux attach -t $SESSION"
echo "  detach:  Ctrl-b then d"
echo "  watch results:  tail -f /data/aayushi/libero_eval/ar_trials.tsv"
echo "  stop:    tmux kill-session -t $SESSION"
