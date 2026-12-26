"""Find the part of a demonstration in which the arm moves.

Operators wait before the first motion and after the last one. A policy copies this: it learns to
stay at the rest position, and one whose plan is shorter than the pause may never start.
"""

import numpy as np
from numpy.typing import NDArray


def active_range(
    actions: NDArray[np.floating], threshold: float, lead: int, tail: int
) -> tuple[int, int]:
    """Return the frames to keep as (start, stop), with stop exclusive.

    The motion starts at the first action that differs by more than `threshold` from the first
    one in any joint, and ends at the last action that differs as much from the final one.
    `lead` and `tail` frames of the pauses are kept.
    """
    moved = np.abs(actions - actions[0]).max(axis=1) > threshold
    unsettled = np.abs(actions - actions[-1]).max(axis=1) > threshold
    if not moved.any():
        raise ValueError("the arm does not move in this episode")
    first = int(np.argmax(moved))
    last = len(actions) - 1 - int(np.argmax(unsettled[::-1]))
    return max(0, first - lead), min(len(actions), last + 1 + tail)
