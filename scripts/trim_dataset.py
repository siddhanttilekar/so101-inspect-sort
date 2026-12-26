"""Copy a dataset without the pauses before and after the motion of each demonstration.

The videos are copied unchanged: an episode only starts later and ends earlier in its video file.
The source dataset is not changed. The statistics of the images are kept, those of the
observed and commanded joint positions are computed again.

Usage: python scripts/trim_dataset.py <hf_user> <source_name> <new_name>
"""

import json
import shutil
import sys

import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.io_utils import write_stats
from lerobot.utils.constants import HF_LEROBOT_HOME

from so101_inspect_sort.idle import active_range

THRESHOLD = 4.0  # degrees (gripper: percent); above the jitter of a resting leader arm
LEAD = 5  # frames kept before the motion
TAIL = 15  # frames kept after it, so that the policy still sees the finished task
VECTORS = ("action", "observation.state")


def main(user: str, source: str, name: str) -> None:
    src, dst = HF_LEROBOT_HOME / user / source, HF_LEROBOT_HOME / user / name
    if dst.exists():
        raise SystemExit(f"{dst} already exists")
    info = json.loads((src / "meta/info.json").read_text())
    fps = info["fps"]
    frames = pd.concat(pd.read_parquet(f) for f in sorted(src.glob("data/*/*.parquet")))
    episodes = pd.concat(pd.read_parquet(f) for f in sorted(src.glob("meta/episodes/*/*.parquet")))
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    cameras = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    vectors = {key: info["features"][key] for key in VECTORS}

    kept, stats, begin = [], [], 0
    for row, (_, episode) in enumerate(frames.sort_values("index").groupby("episode_index")):
        start, stop = active_range(np.stack(episode["action"]), THRESHOLD, LEAD, TAIL)
        length = stop - start
        part = episode.iloc[start:stop].copy()
        part["frame_index"] = np.arange(length)
        part["timestamp"] = (np.arange(length) / fps).astype(np.float32)
        part["index"] = np.arange(begin, begin + length)
        kept.append(part)
        episodes.loc[row, ["length", "dataset_from_index", "dataset_to_index"]] = (
            length,
            begin,
            begin + length,
        )
        for camera in cameras:
            origin = episodes.loc[row, f"videos/{camera}/from_timestamp"]
            episodes.loc[row, f"videos/{camera}/from_timestamp"] = origin + start / fps
            episodes.loc[row, f"videos/{camera}/to_timestamp"] = origin + stop / fps
        stats.append(compute_episode_stats({k: np.stack(part[k]) for k in VECTORS}, vectors))
        begin += length
    for key in VECTORS:
        for statistic in stats[0][key]:
            # As lists: pandas would store an array with one element as a plain number.
            episodes[f"stats/{key}/{statistic}"] = [s[key][statistic].tolist() for s in stats]
    # One data and one metadata file.
    for column in ("data/chunk_index", "data/file_index"):
        episodes[column] = 0
    for column in ("meta/episodes/chunk_index", "meta/episodes/file_index"):
        episodes[column] = 0

    shutil.copytree(src / "videos", dst / "videos")
    for folder in ("data/chunk-000", "meta/episodes/chunk-000"):
        (dst / folder).mkdir(parents=True)
    shutil.copy(src / "meta/tasks.parquet", dst / "meta/tasks.parquet")
    pd.concat(kept).to_parquet(dst / "data/chunk-000/file-000.parquet", index=False)
    episodes.to_parquet(dst / "meta/episodes/chunk-000/file-000.parquet", index=False)
    total = json.loads((src / "meta/stats.json").read_text())
    total = {key: {k: np.asarray(v) for k, v in value.items()} for key, value in total.items()}
    write_stats(total | aggregate_stats(stats), dst)
    info["total_frames"] = begin
    info["splits"] = {"train": f"0:{len(episodes)}"}
    (dst / "meta/info.json").write_text(json.dumps(info, indent=4))

    dataset = LeRobotDataset(f"{user}/{name}", root=dst)
    print(f"{dst}: {dataset.num_episodes} episodes, {len(frames)} -> {dataset.num_frames} frames")


if __name__ == "__main__":
    main(*sys.argv[1:])
