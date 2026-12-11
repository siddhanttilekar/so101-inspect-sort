#!/usr/bin/env bash
# Check that the arms and cameras configured in config.sh are connected. Does not move the robot.
# Usage: ./scripts/check_setup.sh
set -uo pipefail
HF_USER=skip  # not needed here; avoids a network call
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"

status=0
check() {
  local name="$1" path="$2"
  if [[ -e "$path" ]]; then
    printf 'ok       %-14s %s -> %s\n' "$name" "$path" "$(readlink -f "$path")"
  else
    printf 'MISSING  %-14s %s\n' "$name" "$path"
    status=1
  fi
}

check follower "$FOLLOWER_PORT"
check leader "$LEADER_PORT"
check wrist-camera "$WRIST_CAM"
check top-camera "$TOP_CAM"

if [[ $status -ne 0 ]]; then
  echo "Some devices are missing. Re-plug them or update scripts/config.sh."
fi
exit $status
