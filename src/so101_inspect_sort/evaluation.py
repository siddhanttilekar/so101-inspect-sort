"""Load sorting-trial logs and compute success metrics.

Each evaluation run is logged as a CSV file, one row per trial (a template can be
generated from an evaluation schedule with ``inspect-sort-schedule --trial-log``):

    policy,trial,variant,part_id,position,grasped,placed_in,notes
    act_v1,1,good,G03,P2,yes,ok,
    act_v1,2,missing_hole,A01,P5,yes,ok,sorted as good
    act_v1,3,chipped_corner,C04,P1,yes,nok_tab,rejected as the wrong type
    act_v1,4,missing_tab,B02,P3,no,none,missed grasp

``variant`` is the true part variant (good, missing_hole, missing_tab, chipped_corner).
``placed_in`` is the bin the part ended up in (ok, nok_hole, nok_tab, review), or ``none``
if it was dropped or never placed.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from so101_inspect_sort.task import (
    SEEN_VARIANTS,
    TARGET_BIN,
    UNSEEN_VARIANTS,
    Bin,
    Variant,
    sorted_correctly,
)

REQUIRED_COLUMNS = ("policy", "trial", "variant", "grasped", "placed_in")

_TRUE = {"yes", "y", "true", "1"}
_FALSE = {"no", "n", "false", "0"}
_NONE = {"none", ""}


class TrialLogError(ValueError):
    """Raised when a trial log is malformed or internally inconsistent."""


@dataclass(frozen=True)
class Trial:
    policy: str
    trial: int
    variant: Variant
    grasped: bool
    placed_in: Bin | None
    part_id: str = ""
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
    def sorted_correctly(self) -> bool:
        """Good part in the i.O. bin, or defective part in any reject bin."""
        return sorted_correctly(self.variant, self.placed_in)

    @property
    def exact_bin(self) -> bool:
        """The part ended up in exactly its target bin (defect type included)."""
        return self.placed_in == TARGET_BIN[self.variant]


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


def _ratio(trials: Iterable[Trial], hit: str) -> Ratio:
    ts = list(trials)
    return Ratio(sum(bool(getattr(t, hit)) for t in ts), len(ts))


@dataclass(frozen=True)
class Summary:
    policy: str
    trials: int
    grasp: Ratio
    # Known variants (good and the two training defects).
    seen_sorted: Ratio  # good vs defective decision, end to end
    seen_exact: Ratio  # right bin including the defect type
    # The held-out defect.
    unseen_rejected: Ratio  # put in any reject bin
    unseen_review: Ratio  # put in the manual-review bin


def _parse_bool(value: str, where: str) -> bool:
    v = value.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise TrialLogError(f"{where}: grasped must be yes/no, got {value!r}")


def _parse_variant(value: str, where: str) -> Variant:
    try:
        return Variant(value.strip().lower())
    except ValueError:
        allowed = ", ".join(v.value for v in Variant)
        raise TrialLogError(f"{where}: variant must be one of {allowed}, got {value!r}") from None


def _parse_bin(value: str, where: str) -> Bin | None:
    v = value.strip().lower()
    if v in _NONE:
        return None
    try:
        return Bin(v)
    except ValueError:
        allowed = ", ".join(b.value for b in Bin) + ", none"
        raise TrialLogError(f"{where}: placed_in must be one of {allowed}, got {value!r}") from None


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
    if not row["grasped"].strip():
        raise TrialLogError(f"{where}: grasped is empty (trial not filled in yet?)")
    return Trial(
        policy=policy,
        trial=trial,
        variant=_parse_variant(row["variant"], where),
        grasped=_parse_bool(row["grasped"], where),
        placed_in=_parse_bin(row["placed_in"], where),
        part_id=(row.get("part_id") or "").strip(),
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


def _group_by_policy(trials: Iterable[Trial]) -> dict[str, list[Trial]]:
    by_policy: dict[str, list[Trial]] = {}
    for t in trials:
        by_policy.setdefault(t.policy, []).append(t)
    for policy, ts in by_policy.items():
        seen: set[int] = set()
        for t in ts:
            if t.trial in seen:
                raise TrialLogError(f"{policy}: duplicate trial number {t.trial}")
            seen.add(t.trial)
    return by_policy


def summarize(trials: Iterable[Trial]) -> list[Summary]:
    """Compute metrics per policy, in the order policies first appear."""
    summaries = []
    for policy, ts in _group_by_policy(trials).items():
        seen = [t for t in ts if t.variant in SEEN_VARIANTS]
        unseen = [t for t in ts if t.variant in UNSEEN_VARIANTS]
        summaries.append(
            Summary(
                policy=policy,
                trials=len(ts),
                grasp=_ratio(ts, "grasped"),
                seen_sorted=_ratio(seen, "sorted_correctly"),
                seen_exact=_ratio(seen, "exact_bin"),
                unseen_rejected=_ratio(unseen, "sorted_correctly"),
                unseen_review=_ratio(unseen, "exact_bin"),
            )
        )
    return summaries


def confusion(trials: Iterable[Trial]) -> dict[str, dict[Variant, dict[str, int]]]:
    """Per policy: counts of true variant (rows) against the bin reached (columns).

    The column key is the bin name, or ``none`` for parts that were never placed.
    """
    table: dict[str, dict[Variant, dict[str, int]]] = {}
    for policy, ts in _group_by_policy(trials).items():
        rows = {v: {b.value: 0 for b in Bin} | {"none": 0} for v in Variant}
        for t in ts:
            rows[t.variant][t.placed_in.value if t.placed_in else "none"] += 1
        table[policy] = rows
    return table
