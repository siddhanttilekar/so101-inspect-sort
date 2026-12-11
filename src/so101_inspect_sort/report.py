"""Render evaluation results as a Markdown table and keep the README in sync.

Usage:
    inspect-sort-report results/                  # print the table
    inspect-sort-report results/ --readme README.md   # rewrite the results block in README
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from so101_inspect_sort.evaluation import Summary, TrialLogError, load_trials, summarize

START_MARKER = "<!-- results:start -->"
END_MARKER = "<!-- results:end -->"

HEADER = (
    "| Policy | Trials | Grasp | Correct bin (of placed) | Success | Success (good) "
    "| Success (defective) |\n"
    "|---|---:|---:|---:|---:|---:|---:|"
)


def results_table(summaries: Sequence[Summary]) -> str:
    if not summaries:
        return "_No evaluation runs yet._"
    rows = [
        f"| {s.policy} | {s.trials} | {s.grasp} | {s.sorting} | **{s.success}** "
        f"| {s.success_good} | {s.success_defective} |"
        for s in summaries
    ]
    return "\n".join([HEADER, *rows])


def replace_results_block(text: str, table: str) -> str:
    """Replace everything between the results markers with ``table``."""
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"README must contain {START_MARKER} followed by {END_MARKER}")
    head = text[: start + len(START_MARKER)]
    tail = text[end:]
    return f"{head}\n{table}\n{tail}"


def collect_csv_files(paths: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.csv")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="trial log CSV files or directories")
    parser.add_argument("--readme", type=Path, help="update the results block in this file")
    args = parser.parse_args(argv)

    try:
        trials = [t for f in collect_csv_files(args.paths) for t in load_trials(f)]
        table = results_table(summarize(trials))
        if args.readme:
            text = args.readme.read_text(encoding="utf-8")
            args.readme.write_text(replace_results_block(text, table), encoding="utf-8")
            print(f"Updated {args.readme}")
        else:
            print(table)
    except (TrialLogError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
