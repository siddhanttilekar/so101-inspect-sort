# shellcheck shell=bash
# shellcheck disable=SC2034  # variables are used by the scripts that source this file
#
# Machine-specific settings, sourced by the other scripts. Edit for your setup.
# Find ports with `lerobot-find-port`; list cameras with `lerobot-find-cameras opencv`.

FOLLOWER_PORT=/dev/ttyACM0
LEADER_PORT=/dev/ttyACM1
FOLLOWER_ID=my_follower
LEADER_ID=my_leader

HF_USER="${HF_USER:-$(python -c 'from huggingface_hub import whoami; print(whoami()["name"])')}"

# One instruction for every episode. It must not name the class of the part:
# the policy has to infer good vs defective from the images (checked in tests/test_config.py).
TASK="Inspect the part and place it in the matching bin"

# For policies trained on one instruction per bin (scripts/make_instruction_dataset.py):
# BIN=yellow|brown|foam|bowl in front of a rollout script names the target bin.
case "${BIN:-}" in
  "") ;;
  yellow) TASK_BIN="yellow box" ;;
  brown) TASK_BIN="brown box" ;;
  foam) TASK_BIN="white foam box" ;;
  bowl) TASK_BIN="metal bowl" ;;
  *) echo "unknown BIN '$BIN' (use yellow, brown, foam or bowl)" >&2; exit 1 ;;
esac

# Wrist camera: plain USB webcam (stable by-id path).
WRIST_CAM=/dev/v4l/by-id/usb-Generic_USB_HD_Camera_200910120001-video-index0
# Overview camera: RealSense D415 used as a plain V4L2 camera (it is on USB 2, so the
# intelrealsense driver fails). Use the RGB interface (:1.3) via by-path; the by-id
# "video-index0" link can point at the depth stream. Re-check if the USB port changes.
TOP_CAM=/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2:1.3-video-index0

CAMERAS="{ wrist: {type: opencv, index_or_path: ${WRIST_CAM}, width: 640, height: 480, fps: 30, warmup_s: 5}, top: {type: opencv, index_or_path: ${TOP_CAM}, width: 640, height: 480, fps: 15, warmup_s: 5}}"

# Area of the overview image with the leader arm and the operator's hand (x0,y0,x1,y1).
# Painted black in the training data (inspect-sort-mask-dataset) and, with the camera plugin
# in plugins/, during rollouts. Recordings stay unmasked. Re-check if the camera moves.
TOP_MASK=584,190,640,480
ROLLOUT_CAMERAS="${CAMERAS/top: \{type: opencv,/top: {type: masked_opencv, mask: [${TOP_MASK}],}"

# Limit per-step joint motion during policy runs.
MAX_RELATIVE_TARGET=10

# Extra flags for a policy: SmolVLA was trained with its own camera names (see
# scripts/hpc/train_smolvla_job.sh). PLAN_STEPS sets how many steps of each plan are followed
# before the policy looks at the cameras again (30 steps = 1 s; default: stored with the policy).
policy_flags() {
  POLICY_FLAGS=()
  if grep -q '"type": "smolvla"' "$1/config.json" 2>/dev/null; then
    POLICY_FLAGS+=('--rename_map={"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}')
  fi
  if [[ -n "${PLAN_STEPS:-}" ]]; then
    POLICY_FLAGS+=("--policy.n_action_steps=$PLAN_STEPS")
  fi
}

# True for a policy trained on one instruction per bin (scripts/make_instruction_dataset.py). The
# general TASK is unknown to it, so it needs BIN or the inspector.
needs_bin() {
  grep -q '"repo_id": ".*-instruct_' "$1/train_config.json" 2>/dev/null
}
