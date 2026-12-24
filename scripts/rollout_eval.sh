#!/usr/bin/env bash
# Run a policy for N evaluation trials and record both camera views of each trial.
# Log the outcome of every trial in results/<eval_name>.csv (see docs/evaluation.md).
# Usage: ./scripts/rollout_eval.sh <policy_path_or_hub_id> <eval_name> [num_trials]
set -euo pipefail
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"
POLICY="${1:?policy path or hub id}"
EVAL_NAME="${2:?evaluation name, e.g. eval_act_v1}"
TRIALS="${3:-20}"

lerobot-rollout \
  --strategy.type=episodic \
  --policy.path="$POLICY" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_RELATIVE_TARGET" \
  --robot.cameras="$ROLLOUT_CAMERAS" \
  --dataset.repo_id="${HF_USER}/${EVAL_NAME}" \
  --dataset.num_episodes="$TRIALS" --dataset.episode_time_s=30 --dataset.reset_time_s=15 \
  --dataset.single_task="$TASK" --dataset.private=true
