#!/usr/bin/env bash
# Train an ACT policy on a recorded dataset (batch size 4 fits a 6 GB laptop GPU).
# Usage: ./scripts/train_act.sh <full_dataset_repo_id> [run_name] [steps]
set -euo pipefail
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"
DATASET="${1:?full dataset id, e.g. user/so101-inspect-sort_YYYYMMDD_HHMMSS}"
RUN="${2:-act_so101_inspect_sort}"
STEPS="${3:-40000}"

mkdir -p outputs/logs
lerobot-train \
  --dataset.repo_id="$DATASET" \
  --policy.type=act --policy.device=cuda \
  --output_dir="outputs/train/${RUN}" --job_name="$RUN" \
  --steps="$STEPS" --batch_size=4 --num_workers=2 --save_freq=5000 --log_freq=50 \
  --policy.repo_id="${HF_USER}/${RUN}" --policy.private=true \
  2>&1 | tee "outputs/logs/train_${RUN}.log"
