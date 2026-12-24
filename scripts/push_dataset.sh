#!/usr/bin/env bash
# Upload a local dataset as a private dataset on the Hugging Face Hub, with the version tag
# LeRobot needs to download it again (a plain `hf upload` does not create the tag).
# Usage: ./scripts/push_dataset.sh <name>    e.g. so101-inspect-sort-train_v1_masked
set -euo pipefail
# shellcheck source=config.sh
source "$(dirname "$0")/config.sh"
NAME="${1:?dataset name without the user, e.g. so101-inspect-sort-train_v1_masked}"
ROOT="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}/${HF_USER}/${NAME}"

if [[ ! -f "$ROOT/meta/info.json" ]]; then
  echo "No dataset in $ROOT" >&2
  exit 1
fi

python - "${HF_USER}/${NAME}" "$ROOT" <<'PY'
import sys

from lerobot.datasets import LeRobotDataset

repo_id, root = sys.argv[1:3]
ds = LeRobotDataset(repo_id, root=root)
ds.push_to_hub(private=True)
print(f"uploaded {ds.num_episodes} episodes, {ds.num_frames} frames")
print(f"https://huggingface.co/datasets/{repo_id}")
PY
