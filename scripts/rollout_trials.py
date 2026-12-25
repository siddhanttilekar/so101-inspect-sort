"""Run ``lerobot-rollout`` with two changes for evaluation trials.

LeRobot keeps a right-arrow press that arrives between two phases and applies it to the next one.
The next trial then ends with zero frames and the whole session stops with an error. Here a
right-arrow press in the first seconds of a trial or a reset pause is ignored.

LeRobot also leaves the arm where it is after the last trial until the videos are saved and
uploaded. Here the arm returns to its start position directly after every trial.
"""

import time
from typing import Any

from lerobot.rollout.strategies.episodic import EpisodicStrategy
from lerobot.scripts.lerobot_rollout import main

IGNORE_S = 2.0
RETURN_S = 2.0


class GuardedEvents(dict[str, bool]):
    """View on the key events of one phase that drops an early right-arrow press."""

    def __init__(self, events: dict[str, bool]) -> None:
        super().__init__()
        self.events = events
        self.start = time.perf_counter()

    def __getitem__(self, key: str) -> bool:
        events = self.events
        wanted = events["rerecord_episode"] or events["stop_recording"]
        early = time.perf_counter() - self.start < IGNORE_S
        if key == "exit_early" and events[key] and early and not wanted:
            events[key] = False
            print("Right arrow ignored: the phase has only just started")
        return events[key]

    def __setitem__(self, key: str, value: bool) -> None:
        self.events[key] = value


def guard(name: str) -> None:
    original = getattr(EpisodicStrategy, name)

    def wrapper(self: EpisodicStrategy, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **{**kwargs, "events": GuardedEvents(kwargs["events"])})

    setattr(EpisodicStrategy, name, wrapper)


def return_after_trial() -> None:
    original = EpisodicStrategy._policy_loop

    def wrapper(self: EpisodicStrategy, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        self.return_to_initial_position(kwargs["ctx"].hardware, duration_s=RETURN_S)

    EpisodicStrategy._policy_loop = wrapper


if __name__ == "__main__":
    guard("_policy_loop")
    guard("_reset_loop")
    return_after_trial()
    main()
