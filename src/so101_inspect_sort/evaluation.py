"""Load sorting-trial logs and compute success metrics.

Each evaluation run is logged by hand as a CSV file, one row per trial:

    policy,trial,label,position,grasped,placed_in,notes
    act_v1,1,good,A,yes,good,
    act_v1,2,defective,B,yes,good,wrong bin
    act_v1,3,good,C,no,none,missed grasp

``label`` is the true class of the part, ``placed_in`` is the bin the part ended up in
(``good``, ``defective`` or ``none`` if it was dropped or never placed).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

REQUIRED_COLUMNS = ("policy", "trial", "label", "grasped", "placed_in")

_TRUE = {"yes", "y", "true", "1"}
_FALSE = {"no", "n", "false", "0"}
_NONE = {"none", ""}


class Label(StrEnum):
    GOOD = "good"
    DEFECTIVE = "defective"


class TrialLogError(ValueError):
    """Raised when a trial log is malformed or internally inconsistent."""


@dataclass(frozen=True)
class Trial:
    policy: str
    trial: int
    label: Label
    grasped: bool
    placed_in: Label | None
    position: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.placed_in is not None and not self.grasped:
            raise TrialLogError(
                f"{self.policy} trial {self.trial}: placed_in is set but grasped is false"
            )

    @property
    def placed(self) -> bool:
        return self.placed_in is not None

    @property
    def success(self) -> bool:
        return self.placed_in == self.label


@dataclass(frozen=True)
class Ratio:
    """A count out of a total, kept as integers so small sample sizes stay visible."""

    hits: int
    total: int

    @property
    def value(self) -> float | None:
        return self.hits / self.total if self.total else None

    def __str__(self) -> str:
        if not self.total:
            return "–"
        return f"{self.hits}/{self.total} ({100 * self.hits / self.total:.0f}%)"


@dataclass(frozen=True)
class Summary:
    policy: str
    trials: int
    grasp: Ratio
    sorting: Ratio
    success: Ratio
    success_good: Ratio
    success_defective: Ratio


def _parse_bool(value: str, where: str) -> bool:
    v = value.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise TrialLogError(f"{where}: expected yes/no, got {value!r}")


def _parse_label(value: str, where: str) -> Label:
    try:
        return Label(value.strip().lower())
    except ValueError:
        allowed = ", ".join(label.value for label in Label)
        raise TrialLogError(f"{where}: expected one of {allowed}, got {value!r}") from None


def _parse_placed_in(value: str, where: str) -> Label | None:
    if value.strip().lower() in _NONE:
        return None
    try:
        return _parse_label(value, where)
    except TrialLogError:
        raise TrialLogError(f"{where}: expected good, defective or none, got {value!r}") from None


def parse_row(row: dict[str, str], where: str = "row") -> Trial:
    missing = [c for c in REQUIRED_COLUMNS if row.get(c) is None]
    if missing:
        raise TrialLogError(f"{where}: missing columns {', '.join(missing)}")
    try:
        trial = int(row["trial"])
    except ValueError:
        raise TrialLogError(f"{where}: trial must be an integer, got {row['trial']!r}") from None
    policy = row["policy"].strip()
    if not policy:
        raise TrialLogError(f"{where}: policy is empty")
    return Trial(
        policy=policy,
        trial=trial,
        label=_parse_label(row["label"], where),
        grasped=_parse_bool(row["grasped"], where),
        placed_in=_parse_placed_in(row["placed_in"], where),
        position=(row.get("position") or "").strip(),
        notes=(row.get("notes") or "").strip(),
    )


def load_trials(path: str | Path) -> list[Trial]:
    """Read one trial log CSV."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise TrialLogError(f"{path}: missing columns {', '.join(missing)}")
        # Line 1 is the header, so data rows start at line 2.
        return [parse_row(row, f"{path}:{i}") for i, row in enumerate(reader, start=2)]


def summarize(trials: Iterable[Trial]) -> list[Summary]:
    """Compute metrics per policy, in the order policies first appear."""
    by_policy: dict[str, list[Trial]] = {}
    for t in trials:
        by_policy.setdefault(t.policy, []).append(t)

    summaries = []
    for policy, ts in by_policy.items():
        seen: set[int] = set()
        for t in ts:
            if t.trial in seen:
                raise TrialLogError(f"{policy}: duplicate trial number {t.trial}")
            seen.add(t.trial)

        placed = [t for t in ts if t.placed]
        good = [t for t in ts if t.label is Label.GOOD]
        defective = [t for t in ts if t.label is Label.DEFECTIVE]
        summaries.append(
            Summary(
                policy=policy,
                trials=len(ts),
                grasp=Ratio(sum(t.grasped for t in ts), len(ts)),
                sorting=Ratio(sum(t.success for t in placed), len(placed)),
                success=Ratio(sum(t.success for t in ts), len(ts)),
                success_good=Ratio(sum(t.success for t in good), len(good)),
                success_defective=Ratio(sum(t.success for t in defective), len(defective)),
            )
        )
    return summaries
