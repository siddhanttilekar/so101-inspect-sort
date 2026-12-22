# Evaluation protocol

## Trials

- Every policy runs the same evaluation schedule ([`schedules/eval_v1.csv`](../schedules/eval_v1.csv)):
  30 trials, 15 good parts, 5 of each known defect and 5 of the held-out chipped-corner defect,
  spread over the five start positions of the infeed zone.
- A trial starts with the arm in its rest pose and one part at the scheduled position. It ends
  when the part is released or after 30 s.
- Run trials with `./scripts/rollout_eval.sh`, which also records both camera views so any
  trial can be reviewed afterwards.

## Outcomes

Generate a trial log with the schedule already filled in, then fill in `grasped` and
`placed_in` after each trial:

```bash
uv run inspect-sort-schedule --good 15 --missing-hole 5 --missing-tab 5 --chipped-corner 5 \
    --seed 2 --out schedules/eval_v1.csv --trial-log results/eval_act_v1.csv --policy act_v1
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

## Updating the README

```bash
uv run inspect-sort-report results/ --readme README.md
```

This replaces the table between the `results:start` and `results:end` markers in the README.
