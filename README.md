# SO-101 Inspect & Sort

[![CI](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/LeRobot-0.7.1-orange.svg)](https://github.com/huggingface/lerobot)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A low-cost SO-101 robot arm inspects 3D-printed parts and sorts them by defect. It learns the
movement from demonstrations, and it puts a part with a defect it has never seen into a separate
bin for manual review.

![Three parts sorted one after the other](docs/media/three_parts.gif)

*Three parts in one run, 3x speed. Left: overview camera, right: wrist camera. The chipped part goes to
the metal bowl, the good part to the yellow box, the part without a hole to the brown box.*

## Results

All tests were done on the real robot.

| Test | Known parts in the correct bin | Unknown defect sent to review |
|---|---:|---:|
| One part on the table | 25/25 | 5/5 |
| Three parts on the table, sorted without input in between | 24/25 | 5/5 |

I compared this system with policies that do everything in one network, in the same test with one part:

| Approach | Known parts in the correct bin | Unknown defect rejected |
|---|---:|---:|
| ACT, first version | 8/25 | not tested |
| ACT, final version | 25/25 | 0/5 |
| SmolVLA, final version | 24/25 | 0/5 |
| **Inspector + SmolVLA (this repository)** | **25/25** | **5/5** |

The end-to-end policies sort known parts well, but they do not reject a defect that was missing in
their training data. This is why inspection and movement are separate here.

All versions, failures and repeated runs are listed in [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart LR
    W[Wrist camera] --> I[Inspector]
    I -->|good| Y[yellow box]
    I -->|missing hole| B[brown box]
    I -->|missing tab| F[foam box]
    I -->|unknown| M[metal bowl]
    Y & B & F & M --> S["Instruction:<br/>'Pick up the part and<br/>place it in the ...'"]
    S --> V[SmolVLA]
    O[Both cameras] --> V
    V --> R[SO-101 arm]
```

1. The arm moves to the part. Until the part is inspected, the instruction names the review bin.
2. The inspector looks at the wrist-camera images of the approach. It compares ResNet18 features with
   those of known parts, similar to PatchCore. If the distance is too large, the part is unknown. If not, a
   linear classifier decides between good, missing hole and missing tab.
3. The answer sets the instruction, and SmolVLA places the part in that bin. After each part, or after an
   empty grip, the inspector starts again.

![The four part variants](cad/renders/variants.png)

The chipped corner was never used for training. It only appears in the tests.

## Hardware

- SO-101 follower and leader arm
- USB camera on the gripper
- Overview camera (Intel RealSense D415, used as a normal RGB camera)
- Laptop with an NVIDIA GPU (RTX 4050, 6 GB) to run the robot. The policies were trained on one A100.
- 3D-printed parts, files in [cad/](cad/README.md)

Details and camera notes: [docs/setup.md](docs/setup.md)

## Installation

You need Ubuntu, Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/siddhanttilekar/so101-inspect-sort.git
cd so101-inspect-sort

# environment for the robot and for training
uv venv --python 3.12 ../lerobot-env
source ../lerobot-env/bin/activate
uv pip install "lerobot[core_scripts,feetech,training,smolvla]==0.7.1"
uv pip install --no-deps -e plugins/lerobot_camera_masked_opencv

# environment for the tools and tests of this repository, no robot needed
uv sync
```

Then enter your ports and cameras in [scripts/config.sh](scripts/config.sh) and check them:

```bash
./scripts/check_setup.sh
```

## Usage

The robot scripts need the LeRobot environment to be active. `<user>` is your Hugging Face name.

**1. Record demonstrations.** Each episode follows one row of a schedule.

```bash
./scripts/record.sh so101-inspect-sort-train_v1 90
uv run inspect-sort-check-dataset <user>/so101-inspect-sort-train_v1 --schedule schedules/train_v1.csv
```

**2. Prepare the data.** Hide the leader arm, write one instruction per bin and cut the pauses. The
commands are in [docs/task.md](docs/task.md#recording-procedure).

**3. Train.** The policy trains on a Slurm cluster ([docs/hpc.md](docs/hpc.md)), the inspector on the laptop.

```bash
./scripts/hpc/submit.sh smolvla <user>/so101-inspect-sort-instruct_v3 smolvla_instruct_v3 35000
PYTHONPATH=src python scripts/train_inspector.py <user> outputs/inspector/inspector.pt
```

**4. Run on the robot.** Keep a hand near the power supply during the first runs.

```bash
./scripts/rollout_eval.sh <policy> my_test 15             # one part per trial
TRIAL_S=60 ./scripts/rollout_eval.sh <policy> my_test_3 10  # three parts per trial
```

## Limitations

- The policy works close to the positions it was shown, not anywhere on the table. After the last
  training it missed both parts at a position that was not in the new demonstrations.
- Only one type of unknown defect was tested, with five parts per test.
- All tests used one table, one light setting and fixed bins.

## Repository structure

```
cad/        parts: STL files, print plate, parametric source
docs/       setup, task, training, evaluation, results
plugins/    LeRobot camera plugin that hides part of the image
results/    one CSV per test, one row per part
schedules/  which part goes where, for recordings and tests
scripts/    recording, data preparation, training, robot runs
src/        Python package: inspection logic, dataset checks, evaluation
tests/      unit tests, no robot needed
```

## Development

```bash
uv run pre-commit install
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

If ROS 2 is sourced in the same terminal, run the tests with `env -u PYTHONPATH`.

## Acknowledgements

Built with [LeRobot](https://github.com/huggingface/lerobot) and the
[SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm. The policies are
[ACT](https://arxiv.org/abs/2304.13705) and [SmolVLA](https://arxiv.org/abs/2506.01844), and the inspector
follows the idea of [PatchCore](https://arxiv.org/abs/2106.08265). Training ran on the Alex cluster of
NHR@FAU.

## License

[MIT](LICENSE)
