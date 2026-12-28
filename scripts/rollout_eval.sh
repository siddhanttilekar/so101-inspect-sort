#!/usr/bin/env bash
# Run a policy for N evaluation trials and record both camera views of each trial.
# Log the outcome of every trial in results/ (see docs/evaluation.md).
# Usage: ./scripts/rollout_eval.sh <policy_path_or_hub_id> <name> [num_trials]
# The dataset is stored as rollout_<name>; LeRobot requires this prefix.
# PLAN_STEPS=30 ./scripts/rollout_eval.sh ... follows only the first 30 steps (1 s) of each plan
# before looking at the cameras again (default: the value stored with the policy).
# BIN=bowl ./scripts/rollout_eval.sh ... names the target bin in the instruction (see config.sh).
# RESET_S=120 ... makes the pause between trials longer (default 30 s); right arrow ends it early.
# TRIAL_S=60 ... gives each trial more time, for several parts in one trial (default 20 s).
# A policy trained on one instruction per bin runs with the inspector, which chooses the bin in
# every trial, unless BIN is given. INSPECTOR=<file> uses another inspector than the default.
# Keys: right arrow = end the trial or the reset pause, left arrow = repeat, Esc = stop.
set -euo pipefail
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"
POLICY="${1:?policy path or hub id}"
NAME="rollout_${2:?name, e.g. act_v1_wall}"
TRIALS="${3:-15}"
policy_flags "$POLICY"
if needs_bin "$POLICY" && [[ -z "${BIN:-}" ]]; then
  INSPECTOR="${INSPECTOR:-outputs/inspector/inspector.pt}"
  [[ -f "$INSPECTOR" ]] || { echo "$INSPECTOR not found; train it or set BIN" >&2; exit 1; }
else
  unset INSPECTOR # not for this policy, or the bin is fixed by hand
fi
if [[ -n "${BIN:-}" ]]; then
  TASK="Pick up the part and place it in the $TASK_BIN"
fi
if [[ -n "${INSPECTOR:-}" ]]; then
  TASK="Pick up the part and place it in the metal bowl" # until the inspector has answered
  INSPECTOR_LOG="$(dirname "$INSPECTOR")/$NAME.csv"
  export INSPECTOR INSPECTOR_LOG
  echo "INSPECTOR ON: it chooses the bin; answers are saved in $INSPECTOR_LOG"
fi
echo "Instruction: $TASK"
ROOT="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}/${HF_USER}/${NAME}"

if [[ -e "$ROOT" ]]; then
  echo "$ROOT exists already; choose another name so no results are mixed" >&2
  exit 1
fi

# 20 s is longer than every demonstration with one part (at most 17.6 s) but leaves little time in which the
# policy starts again on an empty table.
python "$(dirname "$0")/rollout_trials.py" \
  --strategy.type=episodic \
  --policy.path="$POLICY" "${POLICY_FLAGS[@]}" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_RELATIVE_TARGET" \
  --robot.cameras="$ROLLOUT_CAMERAS" \
  --dataset.repo_id="${HF_USER}/${NAME}" --dataset.root="$ROOT" --dataset.no_stamp=true \
  --dataset.num_episodes="$TRIALS" --dataset.episode_time_s="${TRIAL_S:-20}" --dataset.reset_time_s="${RESET_S:-30}" \
  --dataset.single_task="$TASK" --dataset.private=true
