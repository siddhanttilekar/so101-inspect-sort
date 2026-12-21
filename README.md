# so101-inspect-sort

[![CI](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Vision-based inspection and sorting with a low-cost SO-101 robot arm and [LeRobot](https://github.com/huggingface/lerobot).
The arm looks at a part, decides whether it is good or defective, and places it in the matching bin.

**Status:** work in progress. The repository, scripts and evaluation tooling are in place; data collection is next.

## Task

- Two part classes with the same shape and size: **good** and **defective**. The defect is a visible feature, so the decision has to come from the camera images.
- Two bins at fixed positions, one per class.
- Two cameras: a wrist camera for a close view of the part and an overview camera for the workspace.
- The instruction given to the policy is the same for every episode and does not name the class ([`scripts/config.sh`](scripts/config.sh), enforced by [`tests/test_config.py`](tests/test_config.py)).

## Approach

1. **ACT baseline:** imitation learning from teleoperated demonstrations, trained on the local GPU.
2. **SmolVLA:** fine-tune a vision-language-action model with the same data and a language instruction, then compare against ACT on the same evaluation schedule.

## Results

Evaluation protocol and metric definitions: [`docs/evaluation.md`](docs/evaluation.md).

<!-- results:start -->
_No evaluation runs yet._
<!-- results:end -->

## Repository layout

```
scripts/   recording, training and rollout wrappers around the lerobot-* commands
scripts/hpc/  environment setup and Slurm jobs for cluster training
src/       trial-log parsing, metrics and the README results table generator
tests/     unit tests (run in CI, no robot required)
docs/      hardware setup and evaluation protocol
```

## Usage

Hardware and environment details: [`docs/setup.md`](docs/setup.md). Robot scripts run inside the LeRobot environment on the laptop; training runs on the NHR@FAU Alex cluster ([`docs/hpc.md`](docs/hpc.md)).

```bash
./scripts/check_setup.sh                            # confirm arms and cameras are connected
./scripts/record.sh so101-inspect-sort 50           # record teleoperated demonstrations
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
