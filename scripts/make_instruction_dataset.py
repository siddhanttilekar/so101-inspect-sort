"""Build the dataset for the instruction-following policy: one sentence per bin.

Merges the sorting demonstrations with the demonstrations into the review bin and replaces the
common instruction by one that names the target bin. The variant of each episode comes from the
schedules, in the order in which the datasets are given. The source datasets are not changed.

Usage: python scripts/make_instruction_dataset.py <hf_user> <new_name>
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
# Masked dataset, its schedule, and whether all its parts go to the review bin.
SOURCES = (
    ("so101-inspect-sort-train_v1_masked", "train_v1", False),
    ("so101-inspect-sort-turned_v1_masked", "turned_v1", False),
    ("so101-inspect-sort-review_v1_masked", "review_v1", True),
)


def variants(schedule: str) -> list[str]:
    with (Path("schedules") / f"{schedule}.csv").open(newline="") as f:
        return [row["variant"] for row in csv.DictReader(f)]


def main(user: str, name: str) -> None:
    target = HF_LEROBOT_HOME / user / name
    if target.exists():
        raise SystemExit(f"{target} already exists")
    datasets, bins = [], []
    for source, schedule, review in SOURCES:
        dataset = LeRobotDataset(f"{user}/{source}", root=HF_LEROBOT_HOME / user / source)
        rows = variants(schedule)
        if dataset.num_episodes != len(rows):
            raise SystemExit(f"{source} has {dataset.num_episodes} episodes, not {len(rows)}")
        datasets.append(dataset)
        bins += ["review"] * len(rows) if review else rows
    merged = merge_datasets(datasets, output_repo_id=f"{user}/{name}", output_dir=target)
    modify_tasks(merged, episode_tasks={i: INSTRUCTION[b] for i, b in enumerate(bins)})
    print(target, Counter(bins))


if __name__ == "__main__":
    main(*sys.argv[1:])
