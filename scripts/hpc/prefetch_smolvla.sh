#!/usr/bin/env bash
# Download the pretrained SmolVLA policy and its vision-language backbone on the login node,
# so SmolVLA training jobs can run offline. Run once; the files stay in the project cache.
# Usage (from the repository root): ./scripts/hpc/prefetch_smolvla.sh
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

"$VENV/bin/python" - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("lerobot/smolvla_base")
# The backbone repository also holds ONNX and other exports (about 8 GB); only the
# weights, config and processor files are needed.
snapshot_download(
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
)
print("SmolVLA base policy and backbone cached")
PY
