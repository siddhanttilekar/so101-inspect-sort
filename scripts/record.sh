#!/usr/bin/env bash
# Record teleoperated demonstrations (leader arm drives the follower) to a LeRobot dataset.
# Usage: ./scripts/record.sh <dataset_name> [num_episodes]
#   RESUME=1 ./scripts/record.sh <dataset_name> [num_episodes]   # continue an interrupted session
# The dataset keeps the exact name given (no date suffix), so it matches its schedule and an
# interrupted session can be resumed. With RESUME=1, num_episodes counts the new episodes.
set -euo pipefail
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"
NAME="${1:?dataset name, e.g. so101-inspect-sort-train_v1}"
EPISODES="${2:-5}"
# Resuming needs an explicit folder; this is also LeRobot's default location.
ROOT="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}/${HF_USER}/${NAME}"
RESUME_FLAG=()
if [[ "${RESUME:-0}" == 1 ]]; then
  RESUME_FLAG=(--resume=true)
fi

# If the schedule has rounds with several parts, there is a pause only after each round, and each
# recording lasts until the right arrow is pressed (scripts/record_guided.py).
RECORD=(lerobot-record)
EPISODE_S=25
SCHEDULE="schedules/${NAME##*-}.csv"
if [[ -f "$SCHEDULE" ]] && head -n 1 "$SCHEDULE" | grep -q ',round,'; then
  export SCHEDULE
  EPISODE_S=90
  RECORD=(python "$(dirname "$0")/record_guided.py")
fi

"${RECORD[@]}" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" \
  --display_data=true \
  --dataset.repo_id="${HF_USER}/${NAME}" --dataset.root="$ROOT" --dataset.no_stamp=true \
  --dataset.num_episodes="$EPISODES" \
  --dataset.episode_time_s="$EPISODE_S" --dataset.reset_time_s=15 \
  --dataset.single_task="$TASK" \
  --dataset.private=true \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  "${RESUME_FLAG[@]}"
