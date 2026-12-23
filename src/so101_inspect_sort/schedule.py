"""Balanced, shuffled schedules for recording demonstrations and running evaluation trials.

A schedule lists, for every episode, which part variant to use, which numbered part, and
at which marked position of the infeed zone to place it. Following a schedule gives every
recorded episode a known label and keeps variants and positions balanced.

Usage:
    inspect-sort-schedule --good 30 --missing-hole 30 --missing-tab 30 --seed 1 \\
        --out schedules/train_v1.csv
    inspect-sort-schedule --good 15 --missing-hole 5 --missing-tab 5 --chipped-corner 5 \\
        --seed 2 --out schedules/eval_v1.csv --trial-log results/eval_act_v1.csv --policy act_v1
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from so101_inspect_sort.task import PART_PREFIX, PARTS_PRINTED, POSITIONS, Variant

COLUMNS = ("episode", "variant", "part_id", "position")
TRIAL_LOG_COLUMNS = ("policy", "trial", "variant", "part_id", "position", "grasped", "placed_in")


class ScheduleError(ValueError):
    """Raised when a schedule cannot be built from the given counts."""


@dataclass(frozen=True)
class Episode:
    episode: int  # 0-based, matching LeRobot's episode index
    variant: Variant
    part_id: str
    position: str


def longest_run(items: Sequence[object]) -> int:
    """Length of the longest stretch of equal consecutive items."""
    best = run = 0
    previous: object = object()
    for item in items:
        run = run + 1 if item == previous else 1
        best = max(best, run)
        previous = item
    return best


def make_schedule(
    counts: dict[Variant, int],
    seed: int = 0,
    positions: Sequence[str] = POSITIONS,
    parts_printed: dict[Variant, int] | None = None,
    max_run: int = 3,
    attempts: int = 1000,
) -> list[Episode]:
    """Build a shuffled schedule with balanced positions and rotating part numbers.

    Each variant is spread evenly over the positions, and its episodes cycle through the
    printed parts of that variant (G01, G02, ...), so no single print dominates. The
    order is shuffled so that no variant repeats more than ``max_run`` times in a row,
    which keeps the operator from settling into a rhythm. The result is deterministic
    for a given seed.
    """
    parts_printed = parts_printed or PARTS_PRINTED
    if any(n < 0 for n in counts.values()):
        raise ScheduleError("episode counts must be non-negative")
    if not positions:
        raise ScheduleError("at least one position is needed")

    rng = random.Random(seed)
    pool: list[tuple[Variant, str, str]] = []
    for variant, n in counts.items():
        available = parts_printed.get(variant, 0)
        if n and not available:
            raise ScheduleError(f"no printed parts for {variant}")
        parts = [f"{PART_PREFIX[variant]}{k % available + 1:02d}" for k in range(n)]
        # Balanced positions, shuffled separately so a part is not tied to one position.
        spots = [positions[k % len(positions)] for k in range(n)]
        rng.shuffle(spots)
        pool += [(variant, part, spot) for part, spot in zip(parts, spots, strict=True)]

    for _ in range(attempts):
        rng.shuffle(pool)
        if longest_run([variant for variant, _, _ in pool]) <= max_run:
            break
    else:
        raise ScheduleError(f"no order without runs longer than {max_run} after {attempts} tries")

    return [Episode(i, variant, part, pos) for i, (variant, part, pos) in enumerate(pool)]


def write_schedule(episodes: Sequence[Episode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for e in episodes:
            writer.writerow([e.episode, e.variant, e.part_id, e.position])


def read_schedule(path: Path) -> list[Episode]:
    """Read a schedule CSV written by write_schedule."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ScheduleError(f"{path}: missing columns {sorted(missing)}")
        episodes = [
            Episode(int(row["episode"]), Variant(row["variant"]), row["part_id"], row["position"])
            for row in reader
        ]
    if [e.episode for e in episodes] != list(range(len(episodes))):
        raise ScheduleError(f"{path}: episodes must be numbered 0, 1, 2, ... in order")
    return episodes


def write_trial_log_template(episodes: Sequence[Episode], policy: str, path: Path) -> None:
    """Trial log with the schedule filled in; grasped and placed_in are left to fill by hand."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRIAL_LOG_COLUMNS)
        for e in episodes:
            writer.writerow([policy, e.episode + 1, e.variant, e.part_id, e.position, "", ""])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for variant in Variant:
        flag = "--" + variant.value.replace("_", "-")
        parser.add_argument(flag, type=int, default=0, help=f"episodes with {variant} parts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-run", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True, help="schedule CSV to write")
    parser.add_argument("--trial-log", type=Path, help="also write a trial log template here")
    parser.add_argument("--policy", help="policy name for the trial log template")
    args = parser.parse_args(argv)

    if args.trial_log and not args.policy:
        parser.error("--trial-log needs --policy")
    counts = {v: getattr(args, v.value) for v in Variant if getattr(args, v.value)}
    try:
        episodes = make_schedule(counts, seed=args.seed, max_run=args.max_run)
    except ScheduleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    write_schedule(episodes, args.out)
    print(f"{len(episodes)} episodes -> {args.out}")
    if args.trial_log:
        write_trial_log_template(episodes, args.policy, args.trial_log)
        print(f"trial log template -> {args.trial_log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
