# so101-inspect-sort

[![CI](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhanttilekar/so101-inspect-sort/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Vision-based inspection and sorting with a low-cost SO-101 robot arm and [LeRobot](https://github.com/huggingface/lerobot).
The arm looks at a part, decides whether it is good or defective, and places it in the matching bin.

**Status:** all three approaches are trained and tested on the real robot. The modular pipeline, an
inspector that tells SmolVLA where to place the part, sorts **25 of 25** parts with known variants into
the correct bin and sends **5 of 5** parts with a defect it has never seen to manual review. The best
end-to-end policy (ACT) also sorts 25 of 25 known parts, but accepts all five unknown defects as good.

![One trial per variant with the modular pipeline](docs/media/modular_trials.jpg)

*One trial per variant with the modular pipeline. Every trial starts with the instruction for the
review bin (metal bowl); when the gripper closes, the answer of the inspector sets the final instruction.*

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
3. **Modular**: an inspector decides, and SmolVLA, fine-tuned with one instruction per bin, places
   the part in the bin it is told. The inspector judges the wrist-camera pictures of the approach.
   It compares ResNet18 patch features with those of the three known variants (as in PatchCore):
   a large distance means "unknown", otherwise a linear classifier names the variant.

All three run the same test trials.

## Results

All policies ran the same 25 trials on the real robot, plus five parts with an unknown defect.

| | ACT 1 | ACT 2 | ACT 3 | SmolVLA 1 | SmolVLA 2 | Modular |
|---|---:|---:|---:|---:|---:|---:|
| Trial logs | `act_v1` | `act_v2` | `act_v3_steps30` | `smolvla_v1` | `smolvla_v2` | `modular_v1` |
| Demonstrations | 90 | 170 | 170 | 170 | 170 | 215 |
| Tab direction in the demonstrations | wall | all | all | all | all | all |
| Pauses removed from the demonstrations | no | no | yes | no | yes | yes |
| **Correct bin, tab facing the wall** | 7/15 | **15/15** | **15/15** | 11/15 | **15/15** | **15/15** |
| **Correct bin, tab turned** | 1/10 | 9/10 | **10/10** | 9/10 | 9/10 | **10/10** |
| Part gripped | 14/25 | 25/25 | 25/25 | 20/25 | 25/25 | 25/25 |
| **Unknown defect rejected** | not tested | 0/5 | 0/5 | 0/5 | 0/5 | **5/5** |

- **ACT 1 mostly failed at the grasp.** In the wrist camera, the arm stopped short of the part
  before closing the gripper, and the part slipped away.
- **ACT 1 did not generalise to turned parts.** It placed two good parts in the bin for a
  missing tab. The second set of demonstrations adds the other directions.
- **The only failure of ACT 2** on known parts was a part that it gripped but did not release.
- **Pauses in the demonstrations stopped the arm.** The arm rests in 35% of the recorded frames.
  SmolVLA 1 did not start, or went back to rest, in four of 15 trials. ACT 2 did not move at all when
  it looked at the cameras every second instead of every 3.3 s (three trials, not in the table).
  After `scripts/trim_dataset.py` had removed the pauses, both problems were gone: SmolVLA 2 gripped
  25 of 25 parts, and ACT 3 sorts 25 of 25 while looking every second.
- **The only failure of SmolVLA 2** was a good part whose tab hid half of the hole; it was sorted as
  "missing hole".
- **No end-to-end policy detects an unknown defect.** None of the 20 parts with the held-out chipped
  corner was rejected; 18 were placed in the bin for good parts and two never reached a bin.
- **The inspector solves this.** All five chipped parts were judged unknown (scores 0.82 to 0.86, limit
  0.75) and placed in the review bin. The scores of the 25 known parts were 0.56 to 0.72, and all got
  the correct variant.
- **Limits:** 25 trials with known parts and five with one type of unknown defect per approach, five
  start positions, one station and lighting. The rule for the limit of the inspector was changed once,
  after a replay of earlier recordings that included chipped parts; the 30 trials in the table were
  recorded afterwards. The approaches differ in data and training, so differences of one or two trials
  should not be read as a ranking.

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
| act_v3_steps30_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| act_v3_steps30_turned | 10 | 10/10 (100%) | **10/10 (100%)** | 10/10 (100%) | **–** | – |
| act_v3_steps30_wall | 15 | 15/15 (100%) | **15/15 (100%)** | 15/15 (100%) | **–** | – |
| modular_v1_chipped | 5 | 5/5 (100%) | **–** | – | **5/5 (100%)** | 5/5 (100%) |
| modular_v1_turned | 10 | 10/10 (100%) | **10/10 (100%)** | 10/10 (100%) | **–** | – |
| modular_v1_wall | 15 | 15/15 (100%) | **15/15 (100%)** | 15/15 (100%) | **–** | – |
| smolvla_v1_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| smolvla_v1_turned | 10 | 9/10 (90%) | **9/10 (90%)** | 9/10 (90%) | **–** | – |
| smolvla_v1_wall | 15 | 11/15 (73%) | **11/15 (73%)** | 11/15 (73%) | **–** | – |
| smolvla_v2_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| smolvla_v2_turned | 10 | 10/10 (100%) | **9/10 (90%)** | 9/10 (90%) | **–** | – |
| smolvla_v2_wall | 15 | 15/15 (100%) | **15/15 (100%)** | 15/15 (100%) | **–** | – |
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

PYTHONPATH=src python scripts/train_inspector.py <user> outputs/inspector/inspector.pt  # modular pipeline
./scripts/rollout_eval.sh <instruction_policy> modular_v1_wall 15  # the inspector chooses the bin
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
