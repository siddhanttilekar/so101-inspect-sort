from pathlib import Path

import pytest

from so101_inspect_sort.evaluation import (
    Label,
    Ratio,
    Trial,
    TrialLogError,
    load_trials,
    parse_row,
    summarize,
)

DATA = Path(__file__).parent / "data"


def row(**overrides: str) -> dict[str, str]:
    base = {
        "policy": "act",
        "trial": "1",
        "label": "good",
        "position": "A",
        "grasped": "yes",
        "placed_in": "good",
        "notes": "",
    }
    base.update(overrides)
    return base


def test_parse_row_success():
    t = parse_row(row())
    assert t.label is Label.GOOD
    assert t.grasped
    assert t.placed_in is Label.GOOD
    assert t.success


def test_parse_row_wrong_bin_is_not_success():
    t = parse_row(row(label="defective", placed_in="good"))
    assert t.placed
    assert not t.success


@pytest.mark.parametrize("value", ["none", "None", ""])
def test_parse_row_not_placed(value):
    t = parse_row(row(placed_in=value, grasped="yes"))
    assert t.placed_in is None
    assert not t.placed
    assert not t.success


@pytest.mark.parametrize(("value", "expected"), [("YES", True), ("1", True), ("n", False)])
def test_parse_bool_variants(value, expected):
    assert parse_row(row(grasped=value, placed_in="none")).grasped is expected


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("label", "broken", "expected one of good, defective"),
        ("label", "none", "expected one of good, defective, got"),
        ("placed_in", "floor", "expected good, defective or none"),
        ("grasped", "maybe", "expected yes/no"),
        ("trial", "x", "trial must be an integer"),
        ("policy", " ", "policy is empty"),
    ],
)
def test_parse_row_rejects_bad_values(field, value, match):
    with pytest.raises(TrialLogError, match=match):
        parse_row(row(**{field: value}))


def test_placed_without_grasp_is_inconsistent():
    with pytest.raises(TrialLogError, match="grasped is false"):
        parse_row(row(grasped="no", placed_in="good"))


def test_ratio_formatting():
    assert str(Ratio(17, 20)) == "17/20 (85%)"
    assert str(Ratio(0, 0)) == "–"
    assert Ratio(0, 0).value is None
    assert Ratio(1, 4).value == 0.25


def test_load_trials_and_summarize():
    trials = load_trials(DATA / "trials_example.csv")
    assert len(trials) == 10

    act, smolvla = summarize(trials)
    assert act.policy == "act_baseline"
    assert act.trials == 6
    assert act.grasp == Ratio(5, 6)
    assert act.sorting == Ratio(3, 4)
    assert act.success == Ratio(3, 6)
    assert act.success_good == Ratio(2, 3)
    assert act.success_defective == Ratio(1, 3)

    assert smolvla.policy == "smolvla"
    assert smolvla.success == Ratio(4, 4)


def test_load_trials_missing_column(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("policy,trial,label,grasped\nact,1,good,yes\n")
    with pytest.raises(TrialLogError, match="missing columns placed_in"):
        load_trials(f)


def test_error_reports_file_and_line(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("policy,trial,label,grasped,placed_in\nact,1,good,yes,good\nact,2,bad,yes,good\n")
    with pytest.raises(TrialLogError, match=r"bad\.csv:3"):
        load_trials(f)


def test_duplicate_trial_numbers_rejected():
    t = Trial(policy="act", trial=1, label=Label.GOOD, grasped=True, placed_in=Label.GOOD)
    with pytest.raises(TrialLogError, match="duplicate trial number 1"):
        summarize([t, t])
