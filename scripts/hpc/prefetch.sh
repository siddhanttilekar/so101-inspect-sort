#!/usr/bin/env bash
# Download a dataset and the pretrained backbone weights on the login node, so training
# jobs can run without internet access on the compute nodes.
# Usage (from the repository root): ./scripts/hpc/prefetch.sh <dataset_repo_id>
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
DATASET="${1:?dataset repo id, e.g. lerobot/svla_so101_pickplace}"

"$VENV/bin/python" - "$DATASET" "$VIDEO_BACKEND" <<'PY'
import sys

import torchvision

from lerobot.datasets import LeRobotDataset

repo_id, backend = sys.argv[1], sys.argv[2]
ds = LeRobotDataset(repo_id, video_backend=backend)
print(f"{repo_id}: {ds.num_episodes} episodes, {ds.num_frames} frames, cameras {ds.meta.camera_keys}")
frame = ds[0]  # decodes one frame, so a broken video setup fails here and not in the job
print("first frame decoded:", {k: tuple(v.shape) for k, v in frame.items() if "image" in k})

# ImageNet ResNet-18 weights used by ACT's vision backbone.
torchvision.models.resnet18(weights="IMAGENET1K_V1")
print("backbone weights cached")
PY
