# Evaluation protocol

## Trials

- With one part on the table, every policy runs the same 30 trials, in three parts:

  | Schedule | Trials | Content |
  |---|---:|---|
  | [`test_wall_v1.csv`](../schedules/test_wall_v1.csv) | 15 | 5 good, 5 missing hole, 5 missing tab; tab facing the wall |
  | [`test_turned_v1.csv`](../schedules/test_turned_v1.csv) | 10 | 5 good, 5 missing hole; tab left, right or towards the robot |
  | [`test_chipped_v1.csv`](../schedules/test_chipped_v1.csv) | 5 | Held-out chipped corner |

- A trial starts with the arm in its rest pose and one part at the scheduled position. It lasts
  at most 20 s (the longest demonstration of the first set took 17.6 s). The first bin the part
  is released into counts, and failed trials are not repeated.
- Run trials with `./scripts/rollout_eval.sh`, which records both camera views. The outcome of
  every trial and the actual start position of the part are checked in the recording.

## Several parts on the table

- [`test_multi_v1.csv`](../schedules/test_multi_v1.csv): ten rounds with three parts each, 25 known parts and
  5 with the held-out chipped corner, tab in all four directions.
- The parts lie at one of two points in each of the columns A, B and C (A1 or A2, B1 or B2, C1 or C2) and are
  sorted in the order A, B, C. One round is one recording; the trial log has one row per part.
- In the final test the program ran without input during a round. A slip counts as an error, also if the
  round is run again. Repeated rounds are marked in the notes of the trial log.
- [`test_single_v2.csv`](../schedules/test_single_v2.csv): six trials with one part, to check that the policy
  trained with several parts still handles the earlier task.

## Outcomes

Results are logged in [`results/`](../results), one row per trial. A new schedule can be
generated together with an empty trial log:

```bash
uv run inspect-sort-schedule --good 15 --missing-hole 5 --missing-tab 5 --chipped-corner 5 \
    --seed 2 --out schedules/mixed.csv --trial-log results/act_v2_mixed.csv --policy act_v2
```

```csv
policy,trial,variant,part_id,position,grasped,placed_in,notes
act_v1,1,good,G03,P2,yes,ok,
act_v1,2,missing_hole,A01,P5,yes,ok,sorted as good
act_v1,3,chipped_corner,C04,P1,yes,nok_tab,rejected as the wrong type
act_v1,4,missing_tab,B02,P3,no,none,missed grasp
```

| Column | Values | Meaning |
|---|---|---|
| `policy` | text | Name of the policy and version under test |
| `trial` | integer | Trial number, unique within a policy |
| `variant` | `good`, `missing_hole`, `missing_tab`, `chipped_corner` | True variant of the part |
| `part_id`, `position` | text | Part number and start position (from the schedule) |
| `grasped` | `yes`, `no` | The part was lifted off the table |
| `placed_in` | `ok`, `nok_hole`, `nok_tab`, `review`, `none` | Bin the part ended up in; `none` if dropped or never placed |
| `notes` | text | Free text (optional) |

## Metrics

| Metric | Definition | What it shows |
|---|---|---|
| Grasp | grasped / trials | Manipulation reliability |
| Sorted correctly (seen) | good part in `ok` or known defect in any reject bin / trials with known variants | The good-vs-defective decision, end to end |
| Exact bin (seen) | part in its own target bin / trials with known variants | Defect-type classification on top of the decision |
| Unseen defect rejected | chipped corner in any reject bin / chipped-corner trials | Whether a new defect type is caught at all |
| Unseen defect to review | chipped corner in `review` / chipped-corner trials | Whether it is recognised as unknown rather than mislabelled |

`inspect-sort-report --confusion` adds a confusion table per policy (true variant against bin
reached), which shows where errors go, for example unseen defects sorted as good. Results are
reported as counts (for example `17/20 (85%)`), since the number of trials is small.

## Updating the results page

```bash
uv run inspect-sort-report results/ --readme docs/results.md
```

This replaces the table between the `results:start` and `results:end` markers in [results.md](results.md).
