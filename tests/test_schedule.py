import csv
from collections import Counter

import pytest

from so101_inspect_sort.schedule import (
    ScheduleError,
    longest_run,
    main,
    make_schedule,
)
from so101_inspect_sort.task import POSITIONS, Variant

TRAIN = {Variant.GOOD: 30, Variant.MISSING_HOLE: 30, Variant.MISSING_TAB: 30}


def test_longest_run():
    assert longest_run([]) == 0
    assert longest_run(["a", "a", "b", "a", "a", "a"]) == 3


def test_counts_and_episode_numbers():
    episodes = make_schedule(TRAIN, seed=1)
    assert [e.episode for e in episodes] == list(range(90))
    assert Counter(e.variant for e in episodes) == Counter(TRAIN)


def test_positions_balanced_per_variant():
    episodes = make_schedule(TRAIN, seed=1)
    for variant in TRAIN:
        spots = Counter(e.position for e in episodes if e.variant is variant)
        assert set(spots) == set(POSITIONS)
        assert set(spots.values()) == {6}  # 30 episodes over 5 positions


def test_parts_rotate_through_printed_parts():
    episodes = make_schedule(TRAIN, seed=1)
    holes = Counter(e.part_id for e in episodes if e.variant is Variant.MISSING_HOLE)
    assert set(holes) == {f"A{i:02d}" for i in range(1, 9)}  # 8 printed parts
    assert max(holes.values()) - min(holes.values()) <= 1


def test_no_long_runs_of_one_variant():
    episodes = make_schedule(TRAIN, seed=1, max_run=3)
    assert longest_run([e.variant for e in episodes]) <= 3


def test_deterministic_for_a_seed():
    assert make_schedule(TRAIN, seed=7) == make_schedule(TRAIN, seed=7)
    assert make_schedule(TRAIN, seed=7) != make_schedule(TRAIN, seed=8)


def test_rejects_negative_counts():
    with pytest.raises(ScheduleError, match="non-negative"):
        make_schedule({Variant.GOOD: -1})


def test_rejects_variant_without_printed_parts():
    with pytest.raises(ScheduleError, match="no printed parts"):
        make_schedule({Variant.GOOD: 2}, parts_printed={Variant.GOOD: 0})


def test_impossible_run_limit():
    with pytest.raises(ScheduleError, match="no order without runs"):
        make_schedule({Variant.GOOD: 5}, max_run=2, attempts=10)


def test_main_writes_schedule_and_trial_log(tmp_path, capsys):
    out = tmp_path / "eval.csv"
    log = tmp_path / "results" / "eval_act.csv"
    args = ["--good", "15", "--missing-hole", "5", "--missing-tab", "5", "--chipped-corner", "5"]
    args += ["--seed", "2", "--out", str(out), "--trial-log", str(log), "--policy", "act_v1"]
    assert main(args) == 0

    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 30
    assert rows[0].keys() == {"episode", "variant", "part_id", "position"}

    trials = list(csv.DictReader(log.open()))
    assert {t["policy"] for t in trials} == {"act_v1"}
    assert [t["trial"] for t in trials] == [str(i) for i in range(1, 31)]
    assert all(t["grasped"] == "" and t["placed_in"] == "" for t in trials)
    assert "30 episodes" in capsys.readouterr().out


def test_main_trial_log_needs_policy(tmp_path):
    with pytest.raises(SystemExit):
        main(["--good", "2", "--out", str(tmp_path / "s.csv"), "--trial-log", str(tmp_path / "l")])


def test_main_reports_schedule_error(tmp_path, capsys):
    assert main(["--good", "5", "--max-run", "2", "--out", str(tmp_path / "s.csv")]) == 1
    assert "no order without runs" in capsys.readouterr().err
