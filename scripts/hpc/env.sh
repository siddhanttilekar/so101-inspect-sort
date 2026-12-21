# shellcheck shell=bash
# shellcheck disable=SC2034  # variables are used by the scripts that source this file
#
# Project environment for the NHR@FAU Alex cluster. Source it in every shell or job:
#   source scripts/hpc/env.sh
#
# Everything this project writes goes under $PROJ_DATA: Python, packages, caches,
# datasets, checkpoints and logs. Nothing is written to shared caches in $HOME or $WORK,
# and no global settings (~/.bashrc, account-wide HF_HOME) are changed.

if [[ -z "${WORK:-}" ]]; then
  echo "env.sh: \$WORK is not set; run this on the cluster" >&2
  return 1  # this file is sourced, never executed
fi

export PROJ_DATA="$WORK/lerobot/so101-inspect-sort"
export VENV="$PROJ_DATA/venv"

# Caches: override the account-wide defaults for this project only.
export HF_HOME="$PROJ_DATA/hf_home"          # Hugging Face Hub, LeRobot datasets
export UV_CACHE_DIR="$PROJ_DATA/uv_cache"
export UV_PYTHON_INSTALL_DIR="$PROJ_DATA/uv_python"
export UV_PYTHON_PREFERENCE=only-managed     # use uv's own Python, not system or modules
export TORCH_HOME="$PROJ_DATA/torch_home"    # pretrained backbone weights
export XDG_CACHE_HOME="$PROJ_DATA/cache"     # anything else that caches under ~/.cache
export MPLCONFIGDIR="$PROJ_DATA/cache/matplotlib"

# The cluster has no ffmpeg; PyAV ships its own, so decode dataset videos with it.
VIDEO_BACKEND=pyav

# Slurm job names used by this project (generic on purpose: squeue shows them to all users).
OUR_JOB_NAMES="act-train smolvla-train"

# Fixed local folder of a dataset, shared by prefetch.sh and the training jobs.
dataset_root() {
  echo "$PROJ_DATA/datasets/$1"
}

umask 077  # new files and folders are private to the user
