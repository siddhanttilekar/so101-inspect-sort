import csv
from collections import Counter
from pathlib import Path

from so101_inspect_sort.prompts import pause, screen

SCHEDULE = Path(__file__).parents[1] / "schedules" / "multi_v1.csv"
ROWS = list(csv.DictReader(SCHEDULE.open(newline="")))


def test_schedule_is_balanced() -> None:
    assert sorted(Counter(row["position"] for row in ROWS).values()) == [11, 11, 11, 12, 12, 12]
    assert Counter(row["bin"] for row in ROWS) == {
        "ok": 18,
        "nok_hole": 18,
        "nok_tab": 18,
        "review": 15,
    }
    assert len({(row["bin"], row["tab_direction"]) for row in ROWS}) == 4 * 4
    assert all(row["variant"] != "chipped_corner" for row in ROWS)
    for start in range(0, len(ROWS), 3):
        assert [row["position"][0] for row in ROWS[start : start + 3]] == ["A", "B", "C"]


def test_pause_only_after_a_round() -> None:
    assert pause(ROWS, 3) == ""
    assert pause(ROWS, 2) == "Round 1 is finished. Now place round 2, then press right."


def test_repeat_and_end() -> None:
    assert pause(ROWS, 3, repeat=True).startswith("Repeat.")
    assert pause(ROWS, len(ROWS) - 1).endswith("All rounds are finished.")


def test_screen_shows_the_whole_round_and_marks_the_part() -> None:
    lines = screen(ROWS, 4).splitlines()
    assert "ROUND 2    tabs to the wall" in lines
    assert [line.split()[0] for line in lines if "missing" in line or "good" in line] == [
        "A2",
        "->",
        "C1",
    ]
    assert "METAL BOWL" in screen(ROWS, 45)
