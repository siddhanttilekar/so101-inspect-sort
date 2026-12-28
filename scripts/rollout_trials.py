"""Run ``lerobot-rollout`` with two changes for evaluation trials.

LeRobot keeps a right-arrow press that arrives between two phases and applies it to the next one.
The next trial then ends with zero frames and the whole session stops with an error. Here a
right-arrow press in the first seconds of a trial or a reset pause is ignored.

LeRobot also leaves the arm where it is after the last trial until the videos are saved and
uploaded. Here the arm returns to its start position directly after every trial.

If INSPECTOR names a trained inspector (scripts/train_inspector.py), every trial starts with the
instruction for the review bin. When the gripper closes on the part, the inspector answers and the
instruction for the matching bin replaces it. The answers are added to the file INSPECTOR_LOG.
Every grip gets a new answer, so several parts can follow in one trial. When the arm is back at rest
without a part, the instruction for the review bin is set again.
"""

import csv
import os
import time
from pathlib import Path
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


def add_inspector(path: str, log: Path) -> None:
    from inspector import Inspector

    from so101_inspect_sort.inspection import INSTRUCTIONS, UNKNOWN, at_rest

    inspector = Inspector(path)
    run_trial = EpisodicStrategy._policy_loop
    process = EpisodicStrategy._process_observation_and_notify

    def trial(self: EpisodicStrategy, *args: Any, **kwargs: Any) -> None:
        inspector.reset()
        inspector.trial = kwargs["dataset"].num_episodes + 1
        self._require_engine().set_task(INSTRUCTIONS[UNKNOWN])
        run_trial(self, *args, **kwargs)

    def observe(self: EpisodicStrategy, processors: Any, obs: Any) -> Any:
        gripper = float(obs["gripper.pos"])
        if inspector.answered and at_rest(gripper, float(obs["shoulder_lift.pos"])):
            inspector.answered = False
            self._require_engine().set_task(INSTRUCTIONS[UNKNOWN])
        answer = inspector.observe(obs["wrist"], gripper)
        if answer is not None:
            variant, score = answer
            inspector.answered = True
            # The engine drops the rest of the old plan and plans again with the new instruction.
            self._require_engine().set_task(INSTRUCTIONS[variant])
            print(f"Inspector, trial {inspector.trial}: {variant}, score {score:.3f}", flush=True)
            new = not log.exists()
            with log.open("a", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                if new:
                    writer.writerow(["trial", "answer", "score", "limit"])
                writer.writerow(
                    [inspector.trial, variant, f"{score:.3f}", f"{inspector.limit:.3f}"]
                )
        return process(self, processors, obs)

    EpisodicStrategy._policy_loop = trial
    EpisodicStrategy._process_observation_and_notify = observe


if __name__ == "__main__":
    if os.environ.get("INSPECTOR"):
        add_inspector(os.environ["INSPECTOR"], Path(os.environ["INSPECTOR_LOG"]))
    guard("_policy_loop")
    guard("_reset_loop")
    return_after_trial()
    main()
