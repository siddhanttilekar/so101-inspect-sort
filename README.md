# so101-inspect-sort

[![CI](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Vision-based inspection and sorting with a low-cost SO-101 robot arm and [LeRobot](https://github.com/huggingface/lerobot).
The arm looks at a part, decides whether it is good or defective, and places it in the matching bin.

**Status:** work in progress. The repository, scripts and evaluation tooling are in place; data collection is next.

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

All three run the same 30-trial evaluation schedule.

## Results

Evaluation protocol and metric definitions: [`docs/evaluation.md`](docs/evaluation.md).

<!-- results:start -->
_No evaluation runs yet._
<!-- results:end -->

## Repository layout

```
plugins/   LeRobot camera plugin that hides the operator area during rollouts
scripts/   recording, training and rollout wrappers around the lerobot-* commands
scripts/hpc/  environment setup and Slurm jobs for cluster training
src/       task definition, schedules, trial-log metrics, CAD parts
schedules/ recording and evaluation schedules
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
./scripts/rollout_eval.sh <policy> eval_act_v1 20   # evaluation trials, then log results/eval_act_v1.csv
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
