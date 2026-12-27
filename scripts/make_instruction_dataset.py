"""Build the dataset for the instruction-following policy: one sentence per bin.

Merges the sorting demonstrations with the demonstrations into the review bin and replaces the
common instruction by one that names the target bin. The variant of each episode comes from the
schedules, in the order in which the datasets are given. The source datasets are not changed.

Usage: python scripts/make_instruction_dataset.py <hf_user> <new_name> [schedule ...]
The default schedules are train_v1 turned_v1 review_v1; each needs its masked dataset. A schedule
with a "bin" column gives the target bin itself (multi_v1: several parts on the table).
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets, modify_tasks
from lerobot.utils.constants import HF_LEROBOT_HOME

INSTRUCTION = {
    "good": "Pick up the part and place it in the yellow box",
    "missing_hole": "Pick up the part and place it in the brown box",
    "missing_tab": "Pick up the part and place it in the white foam box",
    "review": "Pick up the part and place it in the metal bowl",
}
BIN = {"ok": "good", "nok_hole": "missing_hole", "nok_tab": "missing_tab", "review": "review"}
DEFAULT_SCHEDULES = ("train_v1", "turned_v1", "review_v1")


def targets(schedule: str) -> list[str]:
    """The key of the instruction for each episode."""
    with (Path("schedules") / f"{schedule}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if "bin" in rows[0]:
        return [BIN[row["bin"]] for row in rows]
    if schedule.startswith("review"):
        return ["review"] * len(rows)
    return [row["variant"] for row in rows]


def main(user: str, name: str, *schedules: str) -> None:
    target = HF_LEROBOT_HOME / user / name
    if target.exists():
        raise SystemExit(f"{target} already exists")
    datasets, bins = [], []
    for schedule in schedules or DEFAULT_SCHEDULES:
        source = f"so101-inspect-sort-{schedule}_masked"
        dataset = LeRobotDataset(f"{user}/{source}", root=HF_LEROBOT_HOME / user / source)
        episode_bins = targets(schedule)
        if dataset.num_episodes != len(episode_bins):
            raise SystemExit(f"{source}: {dataset.num_episodes} episodes, not {len(episode_bins)}")
        datasets.append(dataset)
        bins += episode_bins
    merged = merge_datasets(datasets, output_repo_id=f"{user}/{name}", output_dir=target)
    modify_tasks(merged, episode_tasks={i: INSTRUCTION[b] for i, b in enumerate(bins)})
    print(target, Counter(bins))


if __name__ == "__main__":
    main(*sys.argv[1:])
