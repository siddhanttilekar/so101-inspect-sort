#!/usr/bin/env bash
# Slurm job: train ACT on one A100. Submit with submit_train_act.sh, not directly.
#SBATCH --job-name=act-train
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
set -euo pipefail

# Slurm runs a copy of this script, so find the repository from the submit directory.
cd "$SLURM_SUBMIT_DIR"
# shellcheck source=env.sh
source scripts/hpc/env.sh

DATASET="${1:?dataset repo id}"
RUN="${2:?run name}"
STEPS="${3:-40000}"
BATCH="${4:-8}"

# Datasets and weights were downloaded by prefetch.sh; do not reach for the network.
# LeRobot 0.7.1 picks the GPU through Accelerate (no --policy.device) and logs runs with
# Trackio, which is on by default; it is switched off until tracking is set up on purpose.
export HF_HUB_OFFLINE=1

echo "job $SLURM_JOB_ID on $(hostname), dataset $DATASET, run $RUN, $STEPS steps, batch $BATCH"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

"$VENV/bin/lerobot-train" \
  --dataset.repo_id="$DATASET" \
  --dataset.root="$(dataset_root "$DATASET")" \
  --dataset.video_backend="$VIDEO_BACKEND" \
  --policy.type=act --policy.push_to_hub=false \
  --output_dir="$PROJ_DATA/outputs/${RUN}_${SLURM_JOB_ID}" --job_name="$RUN" \
  --steps="$STEPS" --batch_size="$BATCH" --num_workers=8 \
  --save_freq="$(( STEPS < 5000 ? STEPS : 5000 ))" --log_freq=50 \
  --trackio.enable=false
