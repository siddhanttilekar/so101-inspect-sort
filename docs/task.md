# Task: inspection and sorting station

## Problem

In small-batch production (print farms, prototype shops, spare parts on demand), parts are
often inspected by hand, and classic machine vision needs a new setup for every product and
defect type. New defect types also appear during production. This project builds a low-cost
inspection cell from an SO-101 arm and two cameras that learns a new part from a few dozen
demonstrations, and measures how it handles a defect type it has never seen.

## Station layout

```
                     [ infeed zone ]            parts arrive one at a time,
                      P4        P5               like at the end of a conveyor
                           P1
                      P2        P3
                         (robot)

 [ ok ]                         [ nok_hole ]   [ nok_tab ]       [ review ]
  i.O.                           missing hole   missing tab       unknown defect
```

- **Infeed zone:** a taped 10 x 10 cm square with five marked start positions. P1 is the
  centre; "front" (P2, P3) is the side closer to the robot base. Parts lie with the tab
  facing away from the robot, rotated by up to about 30 degrees.
- **Bins:** fixed positions, taped to the table. Good parts go to `ok` (i.O.), the two known
  defect types to their own reject bins (n.i.O.). The `review` bin takes parts that are
  defective but match no known defect type.
- **Cameras:** an overview camera above the station looking down, and a wrist camera on the
  gripper. The leader arm stays out of both views.

## Parts

Parametric 3D-printed bracket in four variants ([`cad/`](../cad/README.md)); each printed part is
numbered on its underside (not visible to the cameras).

| Variant | Part numbers | Target bin | Role |
|---|---|---|---|
| `good` | G01–G25 | `ok` | Good part |
| `missing_hole` | A01–A08 | `nok_hole` | Known defect, in training data |
| `missing_tab` | B01–B08 | `nok_tab` | Known defect, in training data |
| `chipped_corner` | C01–C08 | `review` | Held out: never in training data |

The definitions live in [`task.py`](../src/so101_inspect_sort/task.py) and are shared by the CAD
code, the schedules and the evaluation.

## Approaches compared

| Approach | Decides | Moves | Training |
|---|---|---|---|
| ACT | implicitly, end to end | ACT | From scratch on the demonstrations (ImageNet backbone) |
| SmolVLA | implicitly, end to end | SmolVLA | Fine-tuned from the pretrained `smolvla_base` |
| Modular | inspector (trained on the three known variants) | SmolVLA, told which bin | Inspector: wrist images of the demonstrations; SmolVLA: demonstrations with the bin named in the instruction |

End-to-end policies receive the same instruction in every episode, which does not name the
class (enforced by [`tests/test_config.py`](../tests/test_config.py)). They can only learn
bins that appear in demonstrations, so an unseen defect cannot reach `review` without a
separate inspection step.

## Recording procedure

Schedules in [`schedules/`](../schedules) give, for every episode, the variant, the part
number and the start position, balanced over positions. Training demonstrations are recorded in
blocks of ten per variant, repeated three times; test trials are shuffled. The row number equals LeRobot's episode index, which ties every
recorded episode to its label.

| Schedule | Episodes | Content |
|---|---:|---|
| `train_v1.csv` | 90 | 30 good, 30 missing hole, 30 missing tab, into `ok`, `nok_hole`, `nok_tab`, tab facing the wall |
| `turned_v1.csv` | 80 | 30 good and 30 missing hole with the tab left, right or towards the robot, 20 missing tab in any direction |
| `review_v1.csv` | 45 | 15 of each seen variant, placed in `review` (only for the instruction-following policy) |
| `multi_v1.csv` | 84 | 28 rounds with three parts on the table; five rounds go to `review` with known parts (only for the instruction-following policy) |
| `test_wall_v1.csv` | 15 | Test: 5 of each seen variant, tab facing the wall |
| `test_turned_v1.csv` | 10 | Test: 5 good and 5 missing hole, tab left, right or towards the robot |
| `test_chipped_v1.csv` | 5 | Test: the held-out chipped corner |
| `test_multi_v1.csv` | 30 | Test: ten rounds with three parts, five of them chipped |
| `test_single_v2.csv` | 6 | Test: one part, after the training with several parts |

Each episode:

1. **Reset:** take the previous part out of its bin (bins stay empty), place the next part
   from the schedule at its position.
2. **Demonstration:** move above the part, pause about one second so the wrist camera sees it,
   grasp the base, place the part in its target bin, return to the rest pose.

During recording, the right arrow key ends an episode early, the left arrow key discards it and
records it again, and Esc stops the session. An interrupted session continues with
`RESUME=1 ./scripts/record.sh <name> <remaining>`; the next episode keeps the next schedule row.

After every session, check the dataset against its schedule:

```bash
uv run inspect-sort-check-dataset <user>/so101-inspect-sort-train_v1 --schedule schedules/train_v1.csv \
    --task "Inspect the part and place it in the matching bin"
```

It lists every episode with its planned part and duration, names the next scheduled episode, and
flags episodes that are very short (ended by mistake) or reached the time limit (possibly cut off).

### Masking the operator's side

The leader arm and the operator's hand are visible at the right edge of the overview image.
They move with the demonstrated action and are missing during a rollout, so a policy must not
learn from them. Training uses a copy of the dataset with that rectangle (`TOP_MASK` in
[`scripts/config.sh`](../scripts/config.sh)) painted black; the recording itself stays unchanged:

```bash
D=~/.cache/huggingface/lerobot/<user>
uv run inspect-sort-mask-dataset $D/so101-inspect-sort-train_v1 $D/so101-inspect-sort-train_v1_masked \
    --box 584,190,640,480
./scripts/push_dataset.sh so101-inspect-sort-train_v1_masked
```

The rollout scripts hide the same rectangle in the live image with the camera plugin in
[`plugins/`](../plugins/lerobot_camera_masked_opencv). The follower arm crosses the area on its
way to the `nok_tab` and `review` bins; the gripper stays almost entirely visible.

### Instructions that name the bin

The modular approach needs a policy that goes to the bin it is told. `scripts/make_instruction_dataset.py`
merges the three masked datasets (215 episodes) and gives each bin its own instruction, for example
"Pick up the part and place it in the metal bowl". The instruction names the bin, never the defect:

```bash
python scripts/make_instruction_dataset.py <user> so101-inspect-sort-instruct_v1
```

The final policy also uses the rounds with three parts (299 episodes in total):

```bash
python scripts/make_instruction_dataset.py <user> so101-inspect-sort-instruct_v3_untrimmed \
    train_v1 turned_v1 review_v1 multi_v1
PYTHONPATH=src python scripts/trim_dataset.py <user> so101-inspect-sort-instruct_v3_untrimmed so101-inspect-sort-instruct_v3
```

If an episode has to be discarded after recording, the schedule row must be removed with it so
that indices stay aligned.

## Pauses in the demonstrations

The operator waits before the first motion and after the last one. In the recordings the arm rests
in 35% of the frames, and a policy copies these pauses. `scripts/trim_dataset.py` makes a copy in
which each episode starts 5 frames before the arm is commanded to move by more than 4 degrees and
ends 15 frames after the last such motion. The videos are copied unchanged.

```bash
export PYTHONPATH=src
python scripts/trim_dataset.py <user> so101-inspect-sort-train_v2_masked so101-inspect-sort-train_v3_masked
python scripts/trim_dataset.py <user> so101-inspect-sort-instruct_v1 so101-inspect-sort-instruct_v2
```

This removes 24% of the frames; 15% still show the arm at rest.
