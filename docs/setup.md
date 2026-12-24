# Hardware and software setup

## Hardware

| Component | Details |
|---|---|
| Follower arm | SO-101, 12 V supply, `/dev/ttyACM0` |
| Leader arm | SO-101, 5 V supply, `/dev/ttyACM1` |
| Wrist camera | Generic USB HD camera, 640x480 at 30 fps |
| Overview camera | Intel RealSense D415 used as a plain RGB camera, 640x480 at 15 fps |
| Computer | Laptop, RTX 4050 (6 GB), 16 GB RAM, Ubuntu 22.04 |

Run `./scripts/check_setup.sh` before every session to confirm all four devices are present.

### Camera notes

- The D415 sits on a USB 2 port, where the `intelrealsense` camera type in LeRobot fails.
  It works as a standard V4L2 camera (`type: opencv`) on its RGB interface.
- The D415 exposes several video nodes. Its `/dev/v4l/by-id/...-video-index0` link can point
  at the depth stream, so `config.sh` uses the `/dev/v4l/by-path/...:1.3-video-index0` link
  instead. That path depends on the physical USB port: re-check it with
  `ls -l /dev/v4l/by-path/` after moving the cable.
- `warmup_s: 5` gives both cameras time to settle exposure before recording starts.
- Keep the leader arm out of both camera views, or mask it (see [task.md](task.md)). During teleoperation it moves exactly like
  the follower, so a policy can learn to use it as a cue and then fail at deployment, when
  the leader is idle.

## Software

- [LeRobot](https://github.com/huggingface/lerobot) 0.7.1 in its own virtual environment
  (Python 3.12, PyTorch with CUDA 12.6). The scripts in `scripts/` call the `lerobot-*`
  commands from that environment.
- Rollouts need the camera plugin of this repository, installed once in the LeRobot environment:
  `uv pip install --no-deps -e plugins/lerobot_camera_masked_opencv`
- This repository's own tools (dataset checks, masking, evaluation, tests) are managed separately with [uv](https://docs.astral.sh/uv/).

## Safety for policy runs

- `--robot.max_relative_target=10` limits how far each joint may move per control step.
- Keep a hand near the follower's power supply during the first runs of a new policy.
