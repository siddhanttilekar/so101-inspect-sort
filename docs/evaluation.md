# Evaluation protocol

## Trials

- Mark a fixed set of start positions on the table (A, B, C, ...) with tape.
- Each evaluation run has the same number of good and defective parts, spread over the
  positions in a fixed, pre-written order. Every policy is evaluated on the same schedule.
- A trial starts with the arm in its rest pose and one part at the scheduled position.
  It ends when the part is released or after 30 s.
- Run trials with `./scripts/rollout_eval.sh`, which also records both camera views so any
  trial can be reviewed afterwards.

## Outcomes

Log one row per trial in `results/<eval_name>.csv`:

```csv
policy,trial,label,position,grasped,placed_in,notes
act_v1,1,good,A,yes,good,
act_v1,2,defective,B,yes,good,wrong bin
act_v1,3,good,C,no,none,missed grasp
```

| Column | Values | Meaning |
|---|---|---|
| `policy` | text | Name of the policy and version under test |
| `trial` | integer | Trial number, unique within a policy |
| `label` | `good`, `defective` | True class of the part |
| `position` | text | Start position (optional) |
| `grasped` | `yes`, `no` | The part was lifted off the table |
| `placed_in` | `good`, `defective`, `none` | Bin the part ended up in; `none` if dropped or never placed |
| `notes` | text | Free text (optional) |

## Metrics

| Metric | Definition | What it shows |
|---|---|---|
| Grasp | grasped / trials | Manipulation reliability |
| Correct bin (of placed) | correct bin / trials where the part reached a bin | Inspection decision, separated from grasp failures |
| Success | correct bin / trials | End-to-end task success |
| Success (good), Success (defective) | success per true class | Bias, e.g. a policy that always uses the same bin scores about 50 % overall but 100 % / 0 % per class |

Results are reported as counts (for example `17/20 (85%)`), since the number of trials is small.

## Updating the README

```bash
uv run inspect-sort-report results/ --readme README.md
```

This replaces the table between the `results:start` and `results:end` markers in the README.
