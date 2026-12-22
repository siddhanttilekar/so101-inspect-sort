from pathlib import Path

import pytest

from so101_inspect_sort.evaluation import (
    Ratio,
    Trial,
    TrialLogError,
    confusion,
    load_trials,
    parse_row,
    summarize,
)
from so101_inspect_sort.task import Bin, Variant

DATA = Path(__file__).parent / "data"


def row(**overrides: str) -> dict[str, str]:
    base = {
        "policy": "act",
        "trial": "1",
        "variant": "good",
        "part_id": "G01",
        "position": "P1",
        "grasped": "yes",
        "placed_in": "ok",
        "notes": "",
    }
    base.update(overrides)
    return base


def test_parse_row_good_in_ok_bin():
    t = parse_row(row())
    assert t.variant is Variant.GOOD
    assert t.placed_in is Bin.OK
    assert t.sorted_correctly
    assert t.exact_bin
    assert t.part_id == "G01"


def test_defect_in_wrong_reject_bin_is_sorted_but_not_exact():
    t = parse_row(row(variant="missing_tab", placed_in="nok_hole"))
    assert t.sorted_correctly
    assert not t.exact_bin


def test_defect_in_ok_bin_is_not_sorted():
    t = parse_row(row(variant="missing_hole", placed_in="ok"))
    assert not t.sorted_correctly


def test_unseen_defect_targets_review_bin():
    rejected = parse_row(row(variant="chipped_corner", placed_in="nok_tab"))
    assert rejected.sorted_correctly
    assert not rejected.exact_bin
    assert parse_row(row(variant="chipped_corner", placed_in="review")).exact_bin


@pytest.mark.parametrize("value", ["none", "None", ""])
def test_parse_row_not_placed(value):
    t = parse_row(row(placed_in=value))
    assert t.placed_in is None
    assert not t.placed
    assert not t.sorted_correctly


@pytest.mark.parametrize(("value", "expected"), [("YES", True), ("1", True), ("n", False)])
def test_parse_bool_variants(value, expected):
    assert parse_row(row(grasped=value, placed_in="none")).grasped is expected


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("variant", "broken", "variant must be one of good, missing_hole"),
        ("placed_in", "floor", "placed_in must be one of ok, nok_hole, nok_tab, review, none"),
        ("grasped", "maybe", "grasped must be yes/no"),
        ("grasped", " ", "not filled in yet"),
        ("trial", "x", "trial must be an integer"),
        ("policy", " ", "policy is empty"),
    ],
)
def test_parse_row_rejects_bad_values(field, value, match):
    with pytest.raises(TrialLogError, match=match):
        parse_row(row(**{field: value}))


def test_placed_without_grasp_is_inconsistent():
    with pytest.raises(TrialLogError, match="grasped is false"):
        parse_row(row(grasped="no", placed_in="ok"))


def test_ratio_formatting():
    assert str(Ratio(17, 20)) == "17/20 (85%)"
    assert str(Ratio(0, 0)) == "–"
    assert Ratio(0, 0).value is None
    assert Ratio(1, 4).value == 0.25


def test_load_trials_and_summarize():
    trials = load_trials(DATA / "trials_example.csv")
    assert len(trials) == 12

    act, modular = summarize(trials)
    assert act.policy == "act_baseline"
    assert act.trials == 8
    assert act.grasp == Ratio(7, 8)
    assert act.seen_sorted == Ratio(3, 6)
    assert act.seen_exact == Ratio(2, 6)
    assert act.unseen_rejected == Ratio(1, 2)
    assert act.unseen_review == Ratio(0, 2)

    assert modular.policy == "modular"
    assert modular.seen_sorted == Ratio(2, 2)
    assert modular.unseen_rejected == Ratio(2, 2)
    assert modular.unseen_review == Ratio(2, 2)


def test_confusion_counts():
    table = confusion(load_trials(DATA / "trials_example.csv"))
    act = table["act_baseline"]
    assert act[Variant.GOOD] == {"ok": 1, "nok_hole": 0, "nok_tab": 0, "review": 0, "none": 1}
    assert act[Variant.MISSING_TAB]["nok_hole"] == 1
    assert act[Variant.CHIPPED_CORNER]["ok"] == 1
    assert table["modular"][Variant.CHIPPED_CORNER]["review"] == 2


def test_load_trials_missing_column(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("policy,trial,variant,grasped\nact,1,good,yes\n")
    with pytest.raises(TrialLogError, match="missing columns placed_in"):
        load_trials(f)


def test_error_reports_file_and_line(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("policy,trial,variant,grasped,placed_in\nact,1,good,yes,ok\nact,2,bad,yes,ok\n")
    with pytest.raises(TrialLogError, match=r"bad\.csv:3"):
        load_trials(f)


def test_duplicate_trial_numbers_rejected():
    t = Trial(policy="act", trial=1, variant=Variant.GOOD, grasped=True, placed_in=Bin.OK)
    with pytest.raises(TrialLogError, match="duplicate trial number 1"):
        summarize([t, t])
