#!/usr/bin/env bash
# One-time setup on the login node: create the project's Python environment with LeRobot.
# Usage (from the repository root): ./scripts/hpc/setup_env.sh
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

LEROBOT_VERSION="0.7.1"
TORCH_BACKEND="cu126"  # CUDA 12.6 wheels, same as the laptop; needs only the GPU driver

if ! command -v uv >/dev/null; then
  module load uv/0.11.4
fi

mkdir -p "$PROJ_DATA"/{hf_home,uv_cache,uv_python,torch_home,cache,outputs,logs}

if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv --python 3.12 "$VENV"
fi
# Extras: "training" adds the dataset tools (datasets, PyAV) that the base package leaves
# out; "smolvla" adds the vision-language model dependencies.
uv pip install --python "$VENV/bin/python" --torch-backend="$TORCH_BACKEND" \
  "lerobot[training,smolvla]==${LEROBOT_VERSION}"

"$VENV/bin/python" - <<'PY'
import importlib.metadata as md
import sys

import torch

print("python  ", sys.version.split()[0])
print("lerobot ", md.version("lerobot"))
print("torch   ", torch.__version__, "| CUDA build", torch.version.cuda)
print("av      ", md.version("av"))
PY
echo "Environment ready in $VENV"
