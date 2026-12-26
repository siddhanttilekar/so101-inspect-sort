import numpy as np
import pytest

from so101_inspect_sort.idle import active_range


def episode(before: int, moving: int, after: int) -> np.ndarray:
    """Two joints: a pause, a motion there and back, a pause."""
    motion = 50 * np.sin(np.linspace(0, np.pi, moving + 2)[1:-1])
    lift = np.concatenate([np.zeros(before), motion, np.zeros(after)])
    return np.stack([lift, np.zeros_like(lift)], axis=1)


def test_pauses_are_cut() -> None:
    assert active_range(episode(60, 40, 50), 1.0, lead=0, tail=0) == (60, 100)


def test_lead_and_tail_are_kept() -> None:
    assert active_range(episode(60, 40, 50), 1.0, lead=5, tail=15) == (55, 115)


def test_range_stays_inside_the_episode() -> None:
    assert active_range(episode(2, 40, 3), 1.0, lead=5, tail=15) == (0, 45)


def test_small_jitter_is_not_motion() -> None:
    actions = episode(60, 40, 50)
    actions[:60, 1] += np.tile([0.0, 0.4], 30)
    assert active_range(actions, 1.0, lead=0, tail=0) == (60, 100)


def test_episode_without_motion_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not move"):
        active_range(np.zeros((30, 6)), 1.0, lead=0, tail=0)
