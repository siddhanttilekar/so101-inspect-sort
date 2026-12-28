"""Decisions of the inspector: when to look at the part, and what to answer.

The wrist camera sees the part while the arm approaches it with an open gripper. The pictures of
this approach are judged one by one, and the answer is given when the gripper closes.
"""

from collections import deque
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

VARIANTS = ("good", "missing_hole", "missing_tab")
UNKNOWN = "unknown"

# Instruction for the policy for each answer; the same sentences as in the training data.
INSTRUCTIONS = {
    "good": "Pick up the part and place it in the yellow box",
    "missing_hole": "Pick up the part and place it in the brown box",
    "missing_tab": "Pick up the part and place it in the white foam box",
    UNKNOWN: "Pick up the part and place it in the metal bowl",
}

# Gripper opening in percent. It is about 1 when closed, 25 to 40 when open and 11 around a part.
OPEN = 22.0
CLOSING = 18.0
EMPTY = 5.0
# Shoulder lift in degrees. It is about -104 at rest and above -40 over the table and the bins.
REST = -90.0


class ApproachWatcher:
    """Follow the gripper: closed, open (approach), closing on the part, and closed again.

    The gripper is only fully closed after a part was placed or after a failed grip. Then the next
    approach starts, wherever the arm is: it does not always return to rest between two parts.
    """

    def __init__(self) -> None:
        self.opened = False
        self.closed = False

    def update(self, gripper: float) -> bool:
        """Return True in the step in which the gripper closes after an approach."""
        if self.closed:
            if gripper < EMPTY:
                self.opened = self.closed = False
        elif gripper > OPEN:
            self.opened = True
        elif self.opened and gripper < CLOSING:
            self.closed = True
            return True
        return False


def at_rest(gripper: float, lift: float) -> bool:
    """Whether the arm is back at rest without a part."""
    return gripper < EMPTY and lift < REST


class Evidence:
    """Judged pictures of the approach, without the last ones, in which the fingers close."""

    def __init__(self, window: int, skip: int) -> None:
        self.window = window
        self.skip = skip
        self.items: deque[tuple[int, float, NDArray[np.floating]]] = deque()

    def add(self, step: int, score: float, probabilities: NDArray[np.floating]) -> None:
        self.items.append((step, score, probabilities))

    def select(self, now: int) -> tuple[list[float], list[NDArray[np.floating]]]:
        chosen = [i for i in self.items if self.skip <= now - i[0] <= self.window]
        return [score for _, score, _ in chosen], [p for _, _, p in chosen]


def decide(
    scores: Sequence[float],
    probabilities: Sequence[NDArray[np.floating]],
    limit: float,
    minimum: int = 3,
) -> tuple[str, float]:
    """Return the variant, or UNKNOWN if the part looks unlike all known parts, and the score.

    Too few pictures also give UNKNOWN: the part then goes to the review bin.
    """
    if len(scores) < minimum:
        return UNKNOWN, float("nan")
    score = float(np.median(scores))
    if score > limit:
        return UNKNOWN, score
    return VARIANTS[int(np.mean(probabilities, axis=0).argmax())], score
