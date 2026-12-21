#!/usr/bin/env bash
# Download a dataset and the pretrained backbone weights on the login node, so training
# jobs can run without internet access on the compute nodes.
# Usage (from the repository root): ./scripts/hpc/prefetch.sh <dataset_repo_id>
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
DATASET="${1:?dataset repo id, e.g. lerobot/svla_so101_pickplace}"
ROOT="$(dataset_root "$DATASET")"

# 1. Download into a fixed folder. Without an explicit root, LeRobot asks the Hub for the
#    dataset version on every start, which fails in offline jobs.
"$VENV/bin/python" - "$DATASET" "$ROOT" "$VIDEO_BACKEND" <<'PY'
import sys

import torchvision

from lerobot.datasets import LeRobotDataset

repo_id, root, backend = sys.argv[1:4]
ds = LeRobotDataset(repo_id, root=root, video_backend=backend)
print(f"{repo_id}: {ds.num_episodes} episodes, {ds.num_frames} frames, cameras {ds.meta.camera_keys}")
print(f"stored in {ds.root}")

# ImageNet ResNet-18 weights used by ACT's vision backbone.
torchvision.models.resnet18(weights="IMAGENET1K_V1")
print("backbone weights cached")
PY

# 2. Load it again the way a job does: offline, from the fixed folder, decoding one frame.
HF_HUB_OFFLINE=1 "$VENV/bin/python" - "$DATASET" "$ROOT" "$VIDEO_BACKEND" <<'PY'
import sys

from lerobot.datasets import LeRobotDataset

repo_id, root, backend = sys.argv[1:4]
frame = LeRobotDataset(repo_id, root=root, video_backend=backend)[0]
shapes = {k: tuple(v.shape) for k, v in frame.items() if "image" in k}
print("offline load OK, first frame decoded:", shapes)
PY
