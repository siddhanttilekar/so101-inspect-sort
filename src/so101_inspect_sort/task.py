"""The inspection-and-sorting task: part variants, bins, and which bin each variant belongs in.

This module is the single definition shared by the CAD parts, the recording schedule and
the evaluation, so the names cannot drift apart.

Station layout (seen from the robot): parts arrive one at a time in an infeed zone in
front of the arm. The i.O. bin (good parts) is on one side; the reject bins for the two
known defect types are on the other side. A fourth bin for manual review takes parts
with defects the system cannot classify.
"""

from __future__ import annotations

from enum import StrEnum


class Variant(StrEnum):
    GOOD = "good"
    MISSING_HOLE = "missing_hole"  # defect A, used in training
    MISSING_TAB = "missing_tab"  # defect B, used in training
    CHIPPED_CORNER = "chipped_corner"  # defect C, held out to test unseen defects


class Bin(StrEnum):
    OK = "ok"  # i.O.: good parts
    NOK_HOLE = "nok_hole"  # n.i.O.: missing hole
    NOK_TAB = "nok_tab"  # n.i.O.: missing tab
    REVIEW = "review"  # unknown defect, for manual review


# Variants that appear in the training demonstrations.
SEEN_VARIANTS = (Variant.GOOD, Variant.MISSING_HOLE, Variant.MISSING_TAB)
# Variants kept out of training to test how the system handles a new defect type.
UNSEEN_VARIANTS = (Variant.CHIPPED_CORNER,)

# The bin each variant should end up in. An unseen defect belongs in manual review:
# rejecting it is correct, but it cannot be sorted by type.
TARGET_BIN = {
    Variant.GOOD: Bin.OK,
    Variant.MISSING_HOLE: Bin.NOK_HOLE,
    Variant.MISSING_TAB: Bin.NOK_TAB,
    Variant.CHIPPED_CORNER: Bin.REVIEW,
}

REJECT_BINS = frozenset({Bin.NOK_HOLE, Bin.NOK_TAB, Bin.REVIEW})

# Part numbers are written on the underside of each printed part (not visible to the cameras).
PART_PREFIX = {
    Variant.GOOD: "G",
    Variant.MISSING_HOLE: "A",
    Variant.MISSING_TAB: "B",
    Variant.CHIPPED_CORNER: "C",
}
PARTS_PRINTED = {
    Variant.GOOD: 25,
    Variant.MISSING_HOLE: 8,
    Variant.MISSING_TAB: 8,
    Variant.CHIPPED_CORNER: 8,
}

# Start positions marked in the infeed zone. "Front" is the side closer to the robot base.
POSITIONS = ("P1", "P2", "P3", "P4", "P5")
POSITION_NAMES = {
    "P1": "centre",
    "P2": "front left",
    "P3": "front right",
    "P4": "back left",
    "P5": "back right",
}


def is_defect(variant: Variant) -> bool:
    return variant is not Variant.GOOD


def sorted_correctly(variant: Variant, placed_in: Bin | None) -> bool:
    """Good parts in the i.O. bin, defective parts in any reject bin."""
    if placed_in is None:
        return False
    return (placed_in in REJECT_BINS) == is_defect(variant)
