"""Checks on scripts/config.sh that guard task-design decisions."""

import re
from pathlib import Path

from so101_inspect_sort.inspection import INSTRUCTIONS

CONFIG = Path(__file__).parents[1] / "scripts" / "config.sh"

# Words that would tell the policy which class the part belongs to.
LABEL_WORDS = {"good", "defective", "defect", "bad", "broken", "faulty", "ok", "reject"}


def read_task() -> str:
    match = re.search(r'^TASK="([^"]*)"$', CONFIG.read_text(), flags=re.MULTILINE)
    assert match, 'scripts/config.sh must define TASK="..." on one line'
    return match.group(1)


def test_task_is_defined():
    assert read_task().strip()


def test_task_does_not_reveal_the_label():
    words = set(re.findall(r"[a-z]+", read_task().lower()))
    assert not words & LABEL_WORDS, f"instruction leaks the label: {words & LABEL_WORDS}"


def test_bin_instructions_match_the_training_data():
    scripts = CONFIG.parent
    dataset = (scripts / "make_instruction_dataset.py").read_text()
    trained = set(re.findall(r'"Pick up the part and place it in the ([^"]+)"', dataset))
    used = set(re.findall(r'TASK_BIN="([^"]+)"', CONFIG.read_text()))
    assert used == trained
    said = {s.removeprefix("Pick up the part and place it in the ") for s in INSTRUCTIONS.values()}
    assert said == trained
    assert len(used) == 4
    for name in ("rollout.sh", "rollout_eval.sh"):
        text = (scripts / name).read_text()
        assert 'TASK="Pick up the part and place it in the $TASK_BIN"' in text
