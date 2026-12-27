"""Train the inspector on the wrist-camera pictures of the demonstrations.

Uses the pictures of each approach that the inspector would also see on the robot. The limit for
"unknown" comes from a 5-fold check, in which each demonstration is judged by a model that has not
seen it: the mean score of these known parts plus four standard deviations. No chipped part is used.

Usage: python scripts/train_inspector.py <hf_user> <output.pt>
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
from inspector import EVERY, SKIP, WINDOW, Features, crop_part, fit, judge
from lerobot.utils.constants import HF_LEROBOT_HOME

from so101_inspect_sort.inspection import VARIANTS, ApproachWatcher, decide

SETS = ("train_v1", "turned_v1", "review_v1")
FOLDS = 5
DEVIATIONS = 4
CAMERA = "videos/observation.images.wrist"


def read(root: Path, pattern: str) -> pd.DataFrame:
    return pd.concat(pd.read_parquet(f) for f in sorted(root.glob(pattern)))


def approach_pictures(job: tuple[Path, float, float, int]) -> list[np.ndarray]:
    """Cropped pictures of one demonstration, from WINDOW to SKIP steps before the grip."""
    video, start, fps, grip = job
    wanted = {step for step in range(0, grip, EVERY) if SKIP <= grip - step <= WINDOW}
    pictures = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(int((start + min(wanted) / fps) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            step = round((frame.time - start) * fps)
            if step > max(wanted):
                break
            if step in wanted:
                picture = crop_part(frame.to_ndarray(format="rgb24"))
                if picture is not None:
                    pictures.append(picture)
    return pictures


def jobs(root: Path) -> list[tuple[Path, float, float, int]]:
    frames = read(root, "data/*/*.parquet").sort_values("index")
    episodes = read(root, "meta/episodes/*/*.parquet").set_index("episode_index")
    found = []
    for number, episode in frames.groupby("episode_index"):
        watcher = ApproachWatcher()
        states = np.stack(episode["observation.state"])[:, 5]
        grip = next(step for step, value in enumerate(states) if watcher.update(value))
        row = episodes.loc[number]
        chunk, file = int(row[f"{CAMERA}/chunk_index"]), int(row[f"{CAMERA}/file_index"])
        video = root / CAMERA / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"
        found.append((video, float(row[f"{CAMERA}/from_timestamp"]), 30.0, grip))
    return found


def main(user: str, output: str) -> None:
    work, variants = [], []
    for name in SETS:
        found = jobs(HF_LEROBOT_HOME / user / f"so101-inspect-sort-{name}")
        with (Path("schedules") / f"{name}.csv").open(newline="") as f:
            rows = [row["variant"] for row in csv.DictReader(f)]
        if len(rows) != len(found):
            raise SystemExit(f"{name} has {len(found)} episodes, not {len(rows)}")
        work += found
        variants += [VARIANTS.index(row) for row in rows]
    with ProcessPoolExecutor(6) as pool:
        pictures = list(pool.map(approach_pictures, work, chunksize=4))
    print(f"{len(work)} demonstrations, {sum(map(len, pictures))} pictures")
    print("demonstrations with fewer than 3 pictures:", sum(len(p) < 3 for p in pictures))

    device = "cuda"
    extract = Features().to(device)
    stack = torch.from_numpy(np.concatenate([np.stack(p) for p in pictures if p]))
    features = torch.cat([extract(batch.to(device)).cpu() for batch in stack.split(64)])
    episode = np.repeat(np.arange(len(pictures)), [len(p) for p in pictures])
    labels = torch.tensor([variants[e] for e in episode])

    order = np.random.default_rng(0).permutation(len(pictures))
    fold = np.empty(len(pictures), int)
    fold[order] = np.arange(len(pictures)) % FOLDS
    scores, right = [], 0
    for k in range(FOLDS):
        held = fold[episode] == k
        model = fit(features[~held], labels[~held], device)
        score, probabilities = judge(model, features[held])
        for e in np.unique(episode[held]):
            own = episode[held] == e
            answer, value = decide(score[own], probabilities[own], float("inf"), minimum=1)
            scores.append(value)
            right += answer == VARIANTS[variants[e]]
    limit = float(np.mean(scores) + DEVIATIONS * np.std(scores))
    print(f"{FOLDS}-fold check: variant right in {right}/{len(scores)}, limit {limit:.3f}")

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    model = {key: value.cpu() for key, value in fit(features, labels, device).items()}
    torch.save({**model, "limit": torch.tensor(limit)}, output)
    print("saved", output)


if __name__ == "__main__":
    main(*sys.argv[1:])
