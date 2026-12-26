# so101-inspect-sort

[![CI](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Vision-based inspection and sorting with a low-cost SO-101 robot arm and [LeRobot](https://github.com/huggingface/lerobot).
The arm looks at a part, decides whether it is good or defective, and places it in the matching bin.

**Status:** two ACT policies and SmolVLA are trained and tested on the real robot. The best one,
ACT, sorts **24 of 25** parts with known variants into the correct bin (SmolVLA: 20 of 25), but none
recognises a defect it has never seen. The modular pipeline is next.

![Same trial with both policies: a good part with its tab turned](docs/media/act_v1_vs_v2.gif)

*Same trial, both policies: a good part with its tab turned to the side (1.5x speed). Model 1 sorts it
as defective, model 2 places it in the bin for good parts.*

## Task

An inspection station at the end of a (simulated) conveyor: parts arrive one at a time in an
infeed zone, the arm inspects each one and places it in the i.O. bin or in the reject bin for
its defect type. A fourth bin takes defects the system cannot classify, for manual review.

- Four variants of a parametric 3D-printed bracket with the same footprint: good, missing hole
  and missing tab (in the training data), and a chipped corner that is **held out** to test
  how the system handles a defect it has never seen.
- Two cameras: an overview camera above the station and a wrist camera on the gripper.
- Balanced recording and shuffled evaluation schedules tie every episode to its label.

Details: [`docs/task.md`](docs/task.md).

## Approach

1. **ACT**, end to end: imitation learning from teleoperated demonstrations, trained from scratch.
2. **SmolVLA**, end to end: the pretrained vision-language-action model, fine-tuned on the same
   demonstrations.
3. **Modular**: an anomaly detector trained on images of good parts only decides, and SmolVLA
   places the part in the bin it is told.

All three run the same test trials.

## Results

All policies ran the same 25 trials on the real robot, plus five parts with an unknown defect.

| | ACT model 1 (`act_v1`) | ACT model 2 (`act_v2`) | SmolVLA (`smolvla_v1`) |
|---|---:|---:|---:|
| Demonstrations | 90 | 170 | 170 |
| Tab direction in the demonstrations | facing the wall | all directions | all directions |
| Training steps (batch size) | 100,000 (8) | 180,000 (8) | 20,000 (64) |
| **Correct bin, tab facing the wall** | 7/15 | **15/15** | 11/15 |
| **Correct bin, tab turned** | 1/10 | **9/10** | **9/10** |
| Part gripped | 14/25 | 25/25 | 20/25 |
| Part placed in a wrong bin | 2/25 | 0/25 | 0/25 |
| Unknown defect rejected | not tested | 0/5 | 0/5 |

- **Model 1 mostly failed at the grasp.** In the wrist camera, the arm stopped short of the part
  before closing the gripper, and the part slipped away.
- **Model 1 did not generalise to turned parts.** It placed two good parts in the bin for a
  missing tab. The second set of demonstrations adds the other directions.
- **The only failure of model 2** was a part that it gripped but did not release.
- **Model 2 does not detect an unknown defect.** Of five parts with the held-out chipped corner,
  three ended in the bin for good parts and none in a reject bin; the other two were carried
  towards the good bin but not released into it. An end-to-end policy has no way to report an
  unknown defect, which is the reason for the modular approach.
- **SmolVLA sorted every part it gripped correctly, but did not always start.** In four of the
  15 trials with the tab facing the wall, the arm stayed at its rest position or went back to it.
  In the demonstrations the arm rests in 35% of the frames, and a SmolVLA plan covers only 1.7 s,
  so a plan can consist of waiting only. `scripts/trim_dataset.py` removes these pauses; whether
  this solves the problem is not tested yet.
- **SmolVLA does not detect an unknown defect either.** It placed all five chipped parts in the
  bin for good parts.
- **Limits:** 25 trials per policy, five fixed start positions, one station and lighting. The two
  ACT models differ in data and in training steps, so the gain cannot be assigned to one of them.

Generated from the trial logs in [`results/`](results) (`wall`, `turned` and `chipped` are
the parts of the test):

<!-- results:start -->
| Policy | Trials | Grasp | Sorted correctly (seen) | Exact bin (seen) | Unseen defect rejected | Unseen defect to review |
|---|---:|---:|---:|---:|---:|---:|
| act_v1_turned | 10 | 5/10 (50%) | **1/10 (10%)** | 1/10 (10%) | **–** | – |
| act_v1_wall | 15 | 9/15 (60%) | **7/15 (47%)** | 7/15 (47%) | **–** | – |
| act_v2_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| act_v2_turned | 10 | 10/10 (100%) | **9/10 (90%)** | 9/10 (90%) | **–** | – |
| act_v2_wall | 15 | 15/15 (100%) | **15/15 (100%)** | 15/15 (100%) | **–** | – |
| smolvla_v1_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| smolvla_v1_turned | 10 | 9/10 (90%) | **9/10 (90%)** | 9/10 (90%) | **–** | – |
| smolvla_v1_wall | 15 | 11/15 (73%) | **11/15 (73%)** | 11/15 (73%) | **–** | – |
<!-- results:end -->

Protocol and metric definitions: [`docs/evaluation.md`](docs/evaluation.md).

## Repository layout

```
plugins/   LeRobot camera plugin that hides the operator area during rollouts
scripts/   recording, training and rollout wrappers around the lerobot-* commands
scripts/hpc/  environment setup and Slurm jobs for cluster training
src/       task definition, schedules, trial-log metrics, CAD parts
schedules/ recording and test schedules
results/   one row per robot trial
tests/     unit tests (run in CI, no robot required)
docs/      hardware setup and evaluation protocol
```

## Usage

Hardware and environment details: [`docs/setup.md`](docs/setup.md). Robot scripts run inside the LeRobot environment on the laptop; training runs on the NHR@FAU Alex cluster ([`docs/hpc.md`](docs/hpc.md)).

```bash
./scripts/check_setup.sh                            # confirm arms and cameras are connected
./scripts/record.sh so101-inspect-sort-train_v1 90  # record demonstrations (schedules/train_v1.csv)
uv run inspect-sort-check-dataset <user>/so101-inspect-sort-train_v1 --schedule schedules/train_v1.csv
uv run inspect-sort-mask-dataset <folder> <folder>_masked --box 584,190,640,480  # hide the leader arm (docs/task.md)
./scripts/train_act.sh <user>/<dataset_id> act_v1   # train ACT
./scripts/rollout_eval.sh <policy> act_v1_wall 15   # test trials, then log results/act_v1_wall.csv
uv run inspect-sort-report results/ --readme README.md
```

## Development

```bash
uv sync                      # create the dev environment
uv run pre-commit install    # run the checks below automatically on every commit
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy                  # type check (strict for src/)
uv run pytest --cov          # tests with coverage
uv run shellcheck scripts/*.sh scripts/hpc/*.sh
```

CI runs the same checks on every push and pull request. Coverage below 80% raises a warning.

If a ROS 2 environment is sourced in the same shell, run the tests with `PYTHONPATH` unset, since ROS adds its own pytest plugins.

## License

[MIT](LICENSE)
