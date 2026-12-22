#!/usr/bin/env bash
# Submit a training job. Logs go to $PROJ_DATA/logs.
# Usage (from the repository root):
#   ./scripts/hpc/submit.sh <act|smolvla> <dataset_repo_id> <run_name> [steps] [batch] [time]
# Smoke tests on a small public SO-101 dataset:
#   ./scripts/hpc/submit.sh act     lerobot/svla_so101_pickplace smoke_act 2000 8 00:30:00
#   ./scripts/hpc/submit.sh smolvla lerobot/svla_so101_pickplace smoke_vla 300 64 00:30:00
#
# Jobs of other projects on the same account take precedence: if any of them is waiting
# in the queue, nothing is submitted (override with FORCE=1). Jobs from this script also
# run at lower priority (--nice), so they never jump ahead of other waiting jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source scripts/hpc/env.sh
POLICY="${1:?policy: act or smolvla}"
DATASET="${2:?dataset repo id}"
RUN="${3:?run name}"

case "$POLICY" in
  act) defaults=(40000 8 06:00:00) ;;
  smolvla) defaults=(20000 64 08:00:00) ;;
  *) echo "unknown policy '$POLICY' (use act or smolvla)" >&2; exit 1 ;;
esac
STEPS="${4:-${defaults[0]}}"
BATCH="${5:-${defaults[1]}}"
TIME="${6:-${defaults[2]}}"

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
  "scripts/hpc/train_${POLICY}_job.sh" "$DATASET" "$RUN" "$STEPS" "$BATCH"
