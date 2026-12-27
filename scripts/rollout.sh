#!/usr/bin/env bash
# Run a trained policy on the follower arm without recording.
# Keep a hand near the follower's power supply.
# Usage: ./scripts/rollout.sh <policy_path_or_hub_id> [duration_s]
set -euo pipefail
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"
POLICY="${1:?policy path or hub id}"
DURATION="${2:-30}"
policy_flags "$POLICY"
if needs_bin "$POLICY" && [[ -z "${BIN:-}" ]]; then
  echo "this policy needs the target bin: BIN=yellow|brown|foam|bowl $0 ..." >&2
  exit 1
fi
if [[ -n "${BIN:-}" ]]; then
  TASK="Pick up the part and place it in the $TASK_BIN"
fi
echo "Instruction: $TASK"

lerobot-rollout \
  --strategy.type=base \
  --policy.path="$POLICY" "${POLICY_FLAGS[@]}" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_RELATIVE_TARGET" \
  --robot.cameras="$ROLLOUT_CAMERAS" \
  --task="$TASK" --duration="$DURATION" --display_data=true
