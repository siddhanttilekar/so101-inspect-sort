import math

import numpy as np

from so101_inspect_sort.inspection import UNKNOWN, ApproachWatcher, Evidence, decide

HOLE = np.array([0.1, 0.8, 0.1])


def closing_steps(gripper: list[float]) -> list[int]:
    watcher = ApproachWatcher()
    return [step for step, value in enumerate(gripper) if watcher.update(value)]


def test_answer_when_the_gripper_closes_on_the_part() -> None:
    assert closing_steps([1, 1, 10, 30, 35, 34, 25, 17, 11, 11]) == [7]


def test_release_over_the_bin_gives_no_second_answer() -> None:
    assert closing_steps([1, 30, 35, 11, 11, 11, 25, 12, 1]) == [3]


def test_closed_gripper_at_the_start_is_not_a_grip() -> None:
    assert closing_steps([17, 5, 1, 1, 1]) == []


def test_next_part_only_after_the_arm_is_back_at_rest_without_a_part() -> None:
    watcher = ApproachWatcher()
    assert not watcher.finished(1, -104)  # nothing gripped yet
    for value in (1, 30, 11):
        watcher.update(value)
    assert not watcher.finished(11, -104)  # still holds the part
    assert not watcher.finished(1, 20)  # placed it, but is still over the bin
    assert watcher.finished(1, -104)


def test_evidence_leaves_out_old_and_last_pictures() -> None:
    evidence = Evidence(window=60, skip=8)
    for step in (0, 50, 80, 95):
        evidence.add(step, float(step), HOLE)
    scores, probabilities = evidence.select(100)
    assert scores == [50.0, 80.0]
    assert len(probabilities) == 2


def test_known_part_gets_its_variant() -> None:
    assert decide([0.5, 0.6, 0.4], [HOLE] * 3, limit=0.7) == ("missing_hole", 0.5)


def test_unlike_all_known_parts_is_unknown() -> None:
    assert decide([0.8, 0.9, 0.4], [HOLE] * 3, limit=0.7) == (UNKNOWN, 0.8)


def test_too_few_pictures_are_unknown() -> None:
    answer, score = decide([0.1, 0.1], [HOLE] * 2, limit=0.7)
    assert answer == UNKNOWN
    assert math.isnan(score)
