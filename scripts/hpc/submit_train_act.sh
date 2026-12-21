#!/usr/bin/env bash
# Submit an ACT training job. Logs go to $PROJ_DATA/logs.
# Usage (from the repository root):
#   ./scripts/hpc/submit_train_act.sh <dataset_repo_id> <run_name> [steps] [batch] [time]
# Example smoke test (about 10 minutes):
#   ./scripts/hpc/submit_train_act.sh lerobot/svla_so101_pickplace smoke 2000 8 00:30:00
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source scripts/hpc/env.sh
DATASET="${1:?dataset repo id}"
RUN="${2:?run name}"
STEPS="${3:-40000}"
BATCH="${4:-8}"
TIME="${5:-06:00:00}"

sbatch --time="$TIME" --output="$PROJ_DATA/logs/%x-%j.out" \
  scripts/hpc/train_act_job.sh "$DATASET" "$RUN" "$STEPS" "$BATCH"
