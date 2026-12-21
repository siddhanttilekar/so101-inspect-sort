#!/usr/bin/env bash
# Submit an ACT training job. Logs go to $PROJ_DATA/logs.
# Usage (from the repository root):
#   ./scripts/hpc/submit_train_act.sh <dataset_repo_id> <run_name> [steps] [batch] [time]
# Example smoke test (about 10 minutes):
#   ./scripts/hpc/submit_train_act.sh lerobot/svla_so101_pickplace smoke 2000 8 00:30:00
#
# Jobs of other projects on the same account take precedence: if any of them is waiting
# in the queue, nothing is submitted (override with FORCE=1). Jobs from this script also
# run at lower priority (--nice), so they never jump ahead of other waiting jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source scripts/hpc/env.sh
DATASET="${1:?dataset repo id}"
RUN="${2:?run name}"
STEPS="${3:-40000}"
BATCH="${4:-8}"
TIME="${5:-06:00:00}"

if [[ ! -f "$(dataset_root "$DATASET")/meta/info.json" ]]; then
  echo "Dataset not prefetched. Run first: ./scripts/hpc/prefetch.sh $DATASET" >&2
  exit 1
fi

other_pending="$(squeue --me --noheader --states=PENDING --format="%i %j %R" |
  awk -v ours="$OUR_JOB_NAMES" 'BEGIN { n = split(ours, a, " "); for (i = 1; i <= n; i++) o[a[i]] = 1 }
                                !($2 in o)')"
if [[ -n "$other_pending" && "${FORCE:-0}" != 1 ]]; then
  echo "Not submitting: other jobs on this account are waiting in the queue:"
  echo "$other_pending"
  echo "Submit again once they have started, or run with FORCE=1 to submit anyway"
  echo "(this job would still queue behind them at lower priority)."
  exit 1
fi

sbatch --time="$TIME" --nice=500 --output="$PROJ_DATA/logs/%x-%j.out" \
  scripts/hpc/train_act_job.sh "$DATASET" "$RUN" "$STEPS" "$BATCH"
