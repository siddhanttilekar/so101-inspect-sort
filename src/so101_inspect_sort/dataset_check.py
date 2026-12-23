"""Check a recorded LeRobot dataset against the schedule it was recorded from.

Reads only the dataset metadata (meta/info.json and meta/episodes), so it is fast and needs
no video decoding. It reports how many scheduled episodes are recorded, which one comes next
(useful before resuming a session), and flags episodes that look wrong: too short (ended by
mistake), at the time limit (the demo may be cut off), or with an unexpected instruction.

Usage:
    inspect-sort-check-dataset siddhanttilekar/so101-inspect-sort-train_v1 \\
        --schedule schedules/train_v1.csv
    inspect-sort-check-dataset /path/to/dataset --schedule schedules/train_v1.csv --task "..."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import pyarrow.parquet as pq

from so101_inspect_sort.schedule import Episode, ScheduleError, read_schedule

EXPECTED_CAMERAS = ("wrist", "top")


class Level(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    level: Level
    message: str
    episode: int | None = None


@dataclass(frozen=True)
class RecordedEpisode:
    index: int
    frames: int
    tasks: tuple[str, ...]


@dataclass(frozen=True)
class DatasetMeta:
    fps: int
    cameras: tuple[str, ...]
    episodes: tuple[RecordedEpisode, ...]


@dataclass
class CheckResult:
    recorded: int
    scheduled: int
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.level is Level.ERROR for i in self.issues)


def lerobot_home() -> Path:
    """Where LeRobot keeps local datasets, following its own environment variables."""
    if home := os.environ.get("HF_LEROBOT_HOME"):
        return Path(home)
    hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    return Path(hf_home) / "lerobot"


def resolve_root(dataset: str) -> Path:
    """Accept a dataset folder or a repo id (user/name) in the local LeRobot cache."""
    path = Path(dataset).expanduser()
    if path.is_dir():
        return path
    return lerobot_home() / dataset


def load_meta(root: Path) -> DatasetMeta:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"no LeRobot dataset at {root} (missing meta/info.json)")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    cameras = tuple(
        key.removeprefix("observation.images.")
        for key in info["features"]
        if key.startswith("observation.images.")
    )

    episodes: list[RecordedEpisode] = []
    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "length", "tasks"])
        for row in table.to_pylist():
            episodes.append(
                RecordedEpisode(int(row["episode_index"]), int(row["length"]), tuple(row["tasks"]))
            )
    episodes.sort(key=lambda e: e.index)
    return DatasetMeta(fps=int(info["fps"]), cameras=cameras, episodes=tuple(episodes))


def check(
    meta: DatasetMeta,
    schedule: Sequence[Episode],
    task: str | None = None,
    episode_time_s: float = 25.0,
    min_seconds: float = 5.0,
    cameras: Sequence[str] = EXPECTED_CAMERAS,
) -> CheckResult:
    result = CheckResult(recorded=len(meta.episodes), scheduled=len(schedule))
    issues = result.issues

    missing_cameras = sorted(set(cameras) - set(meta.cameras))
    if missing_cameras:
        issues.append(Issue(Level.ERROR, f"cameras missing from the dataset: {missing_cameras}"))

    indices = [e.index for e in meta.episodes]
    if indices != list(range(len(indices))):
        issues.append(Issue(Level.ERROR, f"episode indices are not 0..{len(indices) - 1}"))

    if len(meta.episodes) > len(schedule):
        issues.append(
            Issue(
                Level.ERROR,
                f"{len(meta.episodes)} episodes recorded but the schedule has only "
                f"{len(schedule)}; labels after episode {len(schedule) - 1} are unknown",
            )
        )

    for e in meta.episodes:
        seconds = e.frames / meta.fps
        if seconds < min_seconds:
            issues.append(
                Issue(
                    Level.WARNING,
                    f"only {seconds:.1f} s long; was it ended by mistake?",
                    e.index,
                )
            )
        elif seconds >= episode_time_s - 1.0 / meta.fps:
            issues.append(
                Issue(
                    Level.WARNING,
                    f"reached the {episode_time_s:g} s limit; check the part was placed "
                    "and the arm returned to rest",
                    e.index,
                )
            )
        if task is not None and e.tasks != (task,):
            issues.append(Issue(Level.ERROR, f"unexpected instruction {list(e.tasks)}", e.index))
    return result


def format_report(meta: DatasetMeta, schedule: Sequence[Episode], result: CheckResult) -> str:
    by_episode: dict[int, list[Issue]] = {}
    for issue in result.issues:
        if issue.episode is not None:
            by_episode.setdefault(issue.episode, []).append(issue)

    lines = [f"{'ep':>3}  {'variant':<15} {'part':<5} {'pos':<4} {'seconds':>7}  notes"]
    for e in meta.episodes:
        planned = schedule[e.index] if e.index < len(schedule) else None
        variant, part, pos = (
            (planned.variant.value, planned.part_id, planned.position)
            if planned
            else ("?", "?", "?")
        )
        notes = "; ".join(i.message for i in by_episode.get(e.index, []))
        lines.append(
            f"{e.index:>3}  {variant:<15} {part:<5} {pos:<4} {e.frames / meta.fps:>7.1f}  {notes}"
        )

    lines.append("")
    lines.append(f"recorded {result.recorded} of {result.scheduled} scheduled episodes")
    if result.recorded < result.scheduled:
        nxt = schedule[result.recorded]
        lines.append(
            f"next: episode {nxt.episode} -> {nxt.variant} {nxt.part_id} at {nxt.position} "
            f"({result.scheduled - result.recorded} remaining)"
        )
    for issue in result.issues:
        if issue.episode is None:
            lines.append(f"{issue.level}: {issue.message}")
    warnings = sum(i.level is Level.WARNING for i in result.issues)
    errors = sum(i.level is Level.ERROR for i in result.issues)
    lines.append(f"{errors} error(s), {warnings} warning(s)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="dataset folder, or repo id in the local LeRobot cache")
    parser.add_argument("--schedule", type=Path, required=True, help="schedule CSV")
    parser.add_argument("--task", help="expected instruction for every episode")
    parser.add_argument("--episode-time", type=float, default=25.0, help="recording limit (s)")
    parser.add_argument("--min-seconds", type=float, default=5.0)
    args = parser.parse_args(argv)

    try:
        meta = load_meta(resolve_root(args.dataset))
        schedule = read_schedule(args.schedule)
    except (FileNotFoundError, ScheduleError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    result = check(meta, schedule, args.task, args.episode_time, args.min_seconds)
    print(format_report(meta, schedule, result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
