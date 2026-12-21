"""Arrange printed parts on a print bed.

Pure geometry with no CAD dependency, so it can be reused for any set of parts
that share a footprint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


class LayoutError(ValueError):
    """Raised when the parts do not fit on the bed."""


@dataclass(frozen=True)
class Placement:
    """Centre of one part's footprint, in mm, with the origin at the bed's front-left corner."""

    name: str
    x: float
    y: float


def grid_shape(
    bed: tuple[float, float],
    footprint: tuple[float, float],
    gap: float,
    margin: float,
) -> tuple[int, int]:
    """Number of (columns, rows) of parts that fit on the bed."""
    bed_w, bed_d = bed
    part_w, part_d = footprint
    if min(bed_w, bed_d, part_w, part_d) <= 0 or gap < 0 or margin < 0:
        raise LayoutError("bed and footprint must be positive, gap and margin non-negative")
    cols = int((bed_w - 2 * margin + gap) // (part_w + gap))
    rows = int((bed_d - 2 * margin + gap) // (part_d + gap))
    return max(cols, 0), max(rows, 0)


def interleave(counts: Sequence[tuple[str, int]]) -> list[str]:
    """Order parts round-robin by name, e.g. a, b, c, a, b, c, a, a.

    Mixing the variants across the bed means a local print failure (poor adhesion in one
    corner, for example) costs a few parts of each kind instead of all parts of one kind.
    """
    remaining = {name: n for name, n in counts}
    if any(n < 0 for n in remaining.values()):
        raise LayoutError("part counts must be non-negative")
    order: list[str] = []
    while any(remaining.values()):
        for name, _ in counts:
            if remaining[name] > 0:
                order.append(name)
                remaining[name] -= 1
    return order


def layout_grid(
    counts: Sequence[tuple[str, int]],
    footprint: tuple[float, float],
    bed: tuple[float, float],
    gap: float = 6.0,
    margin: float = 5.0,
) -> list[Placement]:
    """Place parts on a regular grid, centred on the bed, filling row by row."""
    names = interleave(counts)
    cols, rows = grid_shape(bed, footprint, gap, margin)
    if len(names) > cols * rows:
        raise LayoutError(
            f"{len(names)} parts do not fit on a {bed[0]:g} x {bed[1]:g} mm bed: "
            f"room for {cols} x {rows} = {cols * rows} with a {gap:g} mm gap"
        )
    if not names:
        return []

    used_cols = min(cols, len(names))
    used_rows = -(-len(names) // cols)  # ceiling division
    pitch_x = footprint[0] + gap
    pitch_y = footprint[1] + gap
    # Offset that centres the used part of the grid on the bed.
    x0 = (bed[0] - (used_cols * pitch_x - gap)) / 2 + footprint[0] / 2
    y0 = (bed[1] - (used_rows * pitch_y - gap)) / 2 + footprint[1] / 2
    return [
        Placement(name, x0 + (i % cols) * pitch_x, y0 + (i // cols) * pitch_y)
        for i, name in enumerate(names)
    ]
