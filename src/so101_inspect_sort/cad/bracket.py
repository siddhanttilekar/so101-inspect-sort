"""Parametric test part for the inspection task: a small bracket and its defect variants.

The part is a square base with a through hole and an upright tab on the back edge.
It prints flat on the base without supports. All defects are changes in geometry, so
every variant prints on one plate with the same slicer settings.

Coordinates in mm: x across the part, y from front to back (the tab is at +y),
z up from the print bed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import cadquery as cq


class Variant(StrEnum):
    GOOD = "good"
    MISSING_HOLE = "missing_hole"  # defect A (training)
    MISSING_TAB = "missing_tab"  # defect B (training)
    CHIPPED_CORNER = "chipped_corner"  # defect C (held out to test unseen defects)


@dataclass(frozen=True)
class BracketParams:
    base_width: float = 28.0
    base_depth: float = 28.0
    # The gripper pinches the base, never the tab (the tab is missing in one defect),
    # so the base must be tall enough to grasp from the side.
    base_height: float = 10.0
    hole_diameter: float = 8.0
    tab_length: float = 16.0
    tab_thickness: float = 5.0
    tab_height: float = 12.0
    corner_radius: float = 1.5
    chip_size: float = 10.0  # leg length of the triangular cut at the front-left corner

    @property
    def footprint(self) -> tuple[float, float]:
        return self.base_width, self.base_depth

    @property
    def hole_center_y(self) -> float:
        """Centre the hole in the part of the base in front of the tab."""
        return -self.tab_thickness / 2


def make_bracket(variant: Variant = Variant.GOOD, p: BracketParams | None = None) -> cq.Workplane:
    p = p or BracketParams()
    w, d, h = p.base_width, p.base_depth, p.base_height

    part = (
        cq.Workplane("XY")
        .box(w, d, h, centered=(True, True, False))
        .edges("|Z")
        .fillet(p.corner_radius)
    )

    if variant is not Variant.MISSING_TAB:
        tab = (
            cq.Workplane("XY")
            .box(p.tab_length, p.tab_thickness, p.tab_height, centered=(True, True, False))
            .translate((0, d / 2 - p.tab_thickness / 2, h))
        )
        part = part.union(tab)

    if variant is not Variant.MISSING_HOLE:
        hole = (
            cq.Workplane("XY")
            .circle(p.hole_diameter / 2)
            .extrude(h)
            .translate((0, p.hole_center_y, 0))
        )
        part = part.cut(hole)

    if variant is Variant.CHIPPED_CORNER:
        x0, y0, e = -w / 2, -d / 2, 1.0  # e: overshoot so the cut leaves no sliver
        chip = (
            cq.Workplane("XY")
            .polyline([(x0 - e, y0 - e), (x0 + p.chip_size, y0 - e), (x0 - e, y0 + p.chip_size)])
            .close()
            .extrude(h)
        )
        part = part.cut(chip)

    return part


def bracket_solid(variant: Variant = Variant.GOOD, p: BracketParams | None = None) -> cq.Shape:
    """The variant as a single solid, for measuring volume and bounds."""
    shape = make_bracket(variant, p).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"expected a solid, got {type(shape).__name__}")
    return shape
