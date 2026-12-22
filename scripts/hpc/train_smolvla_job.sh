#!/usr/bin/env bash
# Slurm job: fine-tune the pretrained SmolVLA on one A100. Submit with submit.sh.
#SBATCH --job-name=smolvla-train
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
# shellcheck source=env.sh
source scripts/hpc/env.sh

DATASET="${1:?dataset repo id}"
RUN="${2:?run name}"
STEPS="${3:-20000}"
BATCH="${4:-64}"
ROOT="$(dataset_root "$DATASET")"

export HF_HUB_OFFLINE=1

# smolvla_base expects three cameras named camera1..camera3. Map the dataset's cameras onto
# them in sorted order and fill the remaining slots with empty images.
read -r RENAME_MAP EMPTY_CAMERAS < <("$VENV/bin/python" - "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

features = json.loads((Path(sys.argv[1]) / "meta" / "info.json").read_text())["features"]
cameras = sorted(k for k, v in features.items() if v["dtype"] in ("video", "image"))
if len(cameras) > 3:
    sys.exit(f"smolvla_base takes at most 3 cameras, dataset has {len(cameras)}")
mapping = {cam: f"observation.images.camera{i}" for i, cam in enumerate(cameras, start=1)}
print(json.dumps(mapping, separators=(",", ":")), 3 - len(cameras))
PY
)

echo "job $SLURM_JOB_ID on $(hostname), dataset $DATASET, run $RUN, $STEPS steps, batch $BATCH"
echo "cameras: $RENAME_MAP, empty cameras: $EMPTY_CAMERAS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

"$VENV/bin/lerobot-train" \
  --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
  --policy.empty_cameras="$EMPTY_CAMERAS" \
  --rename_map="$RENAME_MAP" \
  --dataset.repo_id="$DATASET" \
  --dataset.root="$ROOT" \
  --dataset.video_backend="$VIDEO_BACKEND" \
  --output_dir="$PROJ_DATA/outputs/${RUN}_${SLURM_JOB_ID}" --job_name="$RUN" \
  --steps="$STEPS" --batch_size="$BATCH" --num_workers=8 \
  --save_freq="$(( STEPS < 5000 ? STEPS : 5000 ))" --log_freq=50 \
  --trackio.enable=false
