"""Run ``lerobot-record`` for rounds with several parts on the table.

Within a round, the next recording starts directly after the last one, so no movement is lost in a
pause. After a round, the arm stands still, whatever the leader arm does, until the right arrow is
pressed. The parts of the round are shown on the screen. SCHEDULE is set by record.sh.
"""

import csv
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lerobot.scripts.lerobot_record as record
from rollout_trials import GuardedEvents

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from so101_inspect_sort import prompts  # noqa: E402

MAX_JUMP = 20.0  # degrees between the arms at the end of a pause

with Path(os.environ["SCHEDULE"]).open(newline="") as f:
    ROWS = list(csv.DictReader(f))
episode = 0
original_say = record.log_say
original_loop = record.record_loop


def speak(text: str) -> None:
    logging.info(text)
    try:
        subprocess.run(["spd-say", "--cancel"], check=False, timeout=2)  # stop an older prompt
        subprocess.Popen(["spd-say", text])
    except (OSError, subprocess.TimeoutExpired) as error:
        logging.warning("No speech: %s", error)


def say(text: str, play_sounds: bool = True, blocking: bool = False) -> None:
    global episode
    if text.startswith("Recording episode "):
        episode = int(text.rsplit(" ", 1)[1])
        if episode < len(ROWS):
            print(prompts.screen(ROWS, episode), flush=True)
            bowl = " Metal bowl." if ROWS[episode]["bin"] == "review" else ""
            speak(f"Recording {ROWS[episode]['position'][0]}.{bowl}")
            return
    elif text in ("Reset the environment", "Re-record episode"):
        return  # announced in wait()
    original_say(text, play_sounds, blocking)


def arms_apart(robot: Any, teleop: Any) -> bool:
    """Whether the follower would jump to the position of the leader."""
    leader, follower = teleop.get_action(), robot.get_observation()
    return any(abs(leader[k] - follower[k]) > MAX_JUMP for k in leader if k in follower)


def wait(robot: Any, teleop: Any, events: dict[str, bool]) -> None:
    """Pause without moving the arm until the right arrow is pressed."""
    repeat = events["rerecord_episode"]
    text = prompts.pause(ROWS, episode, repeat) if episode < len(ROWS) else ""
    if not text:
        return
    following = episode + (not repeat)
    if following < len(ROWS):
        print("NEXT:" + prompts.screen(ROWS, following), flush=True)
    speak(text)
    time.sleep(1.0)  # a second press of the key does not end the pause
    events["exit_early"] = False
    while not events["stop_recording"]:
        if events["exit_early"]:
            events["exit_early"] = False
            if not arms_apart(robot, teleop):
                return
            speak("Put the black arm back to rest, then press right.")
        time.sleep(0.05)


def loop(**kwargs: Any) -> None:
    if kwargs.get("dataset") is None:
        wait(kwargs["robot"], kwargs["teleop"], kwargs["events"])
    else:
        original_loop(**{**kwargs, "events": GuardedEvents(kwargs["events"])})


if __name__ == "__main__":
    record.log_say = say
    record.record_loop = loop
    record.main()
