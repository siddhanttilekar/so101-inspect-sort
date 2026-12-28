# Results

All numbers come from the real robot. The trial logs are in [`results/`](../results), the test rules in
[evaluation.md](evaluation.md).

## One part on the table

Each policy ran the same 25 trials with known parts, and five trials with a chipped part.

| | ACT 1 | ACT 2 | ACT 3 | SmolVLA 1 | SmolVLA 2 | Inspector + SmolVLA |
|---|---:|---:|---:|---:|---:|---:|
| Trial logs | `act_v1` | `act_v2` | `act_v3_steps30` | `smolvla_v1` | `smolvla_v2` | `modular_v1` |
| Demonstrations | 90 | 170 | 170 | 170 | 170 | 215 |
| Tab direction in the demonstrations | wall | all | all | all | all | all |
| Pauses cut from the demonstrations | no | no | yes | no | yes | yes |
| Correct bin, tab facing the wall | 7/15 | 15/15 | 15/15 | 11/15 | 15/15 | 15/15 |
| Correct bin, tab turned | 1/10 | 9/10 | 10/10 | 9/10 | 9/10 | 10/10 |
| Part gripped | 14/25 | 25/25 | 25/25 | 20/25 | 25/25 | 25/25 |
| Unknown defect rejected | not tested | 0/5 | 0/5 | 0/5 | 0/5 | 5/5 |

![Same trial with ACT 1 and ACT 2](media/act_v1_vs_v2.gif)

*A good part with its tab turned to the side, 1.5x speed. ACT 1 sorts it as defective, ACT 2 sorts it correctly.*

### What went wrong and what helped

- **More directions.** ACT 1 often stopped before the part and closed the gripper too early. It also sorted
  two good parts as "missing tab", because it had only seen the tab facing the wall. The second set of
  demonstrations contains all directions.
- **Pauses.** The arm stood still in 35% of the recorded frames, and the policies learned this. SmolVLA 1 did
  not start, or went back to rest, in four of 15 trials. ACT 2 did not move at all when it looked at the
  cameras every second instead of every 3.3 s (three trials, not in the table). After the pauses were cut,
  neither problem came back.
- **Remaining errors on known parts.** ACT 2 did not release one part. SmolVLA 2 sorted one good part as
  "missing hole", because the tab covered half of the hole.
- **Unknown defects.** The end-to-end policies rejected none of 20 chipped parts. 18 went to the bin for good
  parts and two never reached a bin.
- **Inspector.** It gave the five chipped parts scores from 0.82 to 0.86, above the limit of 0.75. The 25 known
  parts had scores from 0.56 to 0.72.

![One trial per variant](media/modular_trials.jpg)

*One trial per variant with the inspector. The instruction starts with the metal bowl and changes when the
gripper closes.*

## Three parts on the table

The policy trained with single parts gripped nothing in five attempts with two or three parts. I recorded 84 more
demonstrations (28 rounds with three parts) and trained it again with all 299. The inspector stayed the same.

Each test has ten rounds with three parts, all four variants and all four tab directions.

| Test | Trial logs | Known parts | Unknown defect to review | Total |
|---|---|---:|---:|---:|
| First test | `modular_v2_multi_known`, `modular_v2_multi_chipped` | 22/25 | 5/5 | 27/30 |
| Final test | `modular_v2_final` | 24/25 | 5/5 | 29/30 |

**First test.** Two good parts were turned by a finger and not gripped. One part with a missing tab went to
the review bin: the first grip was empty, and the program kept the old answer for the second grip.

**Change.** The inspector now starts again whenever the gripper has closed without a part or has released
one. The policy is the same in both tests.

**Final test.** The arm sorted each round without input. A round took 27 to 44 s, including second grips.

- One part slipped. The round was run again and was correct, but the slip counts as an error.
- Two other rounds were repeated: one because the parts were placed in the wrong direction, one for a reason
  I did not write down. The first runs were not kept.

### Check with one part

The new policy also ran six trials with one part (`modular_v2_single`). It sorted the four parts at P1, P3, P4 and
P5 correctly and missed both parts at P2, which is not among the positions in the new demonstrations.

## Limits of these tests

- There are 25 trials with known parts and five with one type of unknown defect per test. Differences of
  one or two trials do not rank the policies.
- One station, one light setting and fixed start positions.
- The rule for the limit of the inspector was changed once, after a replay of older recordings that
  included chipped parts. All trials with the inspector in the tables were recorded after that.

## All trial logs

`wall`, `turned` and `chipped` are the parts of the test with one part. `modular_v2_continuous` is a short run of
three rounds before the final test. "Seen" means variants that are in the training data.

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
| modular_v2_continuous | 9 | 9/9 (100%) | **8/8 (100%)** | 8/8 (100%) | **1/1 (100%)** | 1/1 (100%) |
| modular_v2_final | 30 | 29/30 (97%) | **24/25 (96%)** | 24/25 (96%) | **5/5 (100%)** | 5/5 (100%) |
| modular_v2_multi_chipped | 15 | 14/15 (93%) | **9/10 (90%)** | 9/10 (90%) | **5/5 (100%)** | 5/5 (100%) |
| modular_v2_multi_known | 15 | 14/15 (93%) | **14/15 (93%)** | 13/15 (87%) | **–** | – |
| modular_v2_single | 6 | 4/6 (67%) | **4/5 (80%)** | 4/5 (80%) | **0/1 (0%)** | 0/1 (0%) |
| smolvla_v1_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| smolvla_v1_turned | 10 | 9/10 (90%) | **9/10 (90%)** | 9/10 (90%) | **–** | – |
| smolvla_v1_wall | 15 | 11/15 (73%) | **11/15 (73%)** | 11/15 (73%) | **–** | – |
| smolvla_v2_chipped | 5 | 5/5 (100%) | **–** | – | **0/5 (0%)** | 0/5 (0%) |
| smolvla_v2_turned | 10 | 10/10 (100%) | **9/10 (90%)** | 9/10 (90%) | **–** | – |
| smolvla_v2_wall | 15 | 15/15 (100%) | **15/15 (100%)** | 15/15 (100%) | **–** | – |
<!-- results:end -->
