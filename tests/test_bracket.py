import math

import pytest

pytest.importorskip("cadquery", reason="CAD dependency group not installed")

from so101_inspect_sort.cad.bracket import BracketParams, Variant, bracket_solid  # noqa: E402

P = BracketParams()


def volume(variant: Variant) -> float:
    return float(bracket_solid(variant).Volume())


@pytest.mark.parametrize("variant", list(Variant))
def test_variant_is_valid_solid_with_base_footprint(variant):
    solid = bracket_solid(variant)
    assert solid.isValid()
    bb = solid.BoundingBox()
    assert bb.xlen == pytest.approx(P.base_width)
    assert bb.ylen == pytest.approx(P.base_depth)
    assert bb.zmin == pytest.approx(0)  # prints flat on the bed


def test_missing_hole_adds_exactly_the_hole_volume():
    hole = math.pi * (P.hole_diameter / 2) ** 2 * P.base_height
    assert volume(Variant.MISSING_HOLE) - volume(Variant.GOOD) == pytest.approx(hole, rel=1e-3)


def test_missing_tab_removes_exactly_the_tab_volume():
    tab = P.tab_length * P.tab_thickness * P.tab_height
    assert volume(Variant.GOOD) - volume(Variant.MISSING_TAB) == pytest.approx(tab, rel=1e-3)


def test_heights():
    def height(v: Variant) -> float:
        return float(bracket_solid(v).BoundingBox().zlen)

    assert height(Variant.GOOD) == pytest.approx(P.base_height + P.tab_height)
    assert height(Variant.MISSING_TAB) == pytest.approx(P.base_height)


def test_chipped_corner_removes_material_without_touching_the_hole():
    removed = volume(Variant.GOOD) - volume(Variant.CHIPPED_CORNER)
    assert 0 < removed < (P.chip_size + 1) ** 2 / 2 * P.base_height
    # The cut is the region x + y < x0 + y0 + chip_size; the hole must stay clear of it.
    hole_x, hole_y, r = 0.0, P.hole_center_y, P.hole_diameter / 2
    line = -P.base_width / 2 - P.base_depth / 2 + P.chip_size
    assert (hole_x + hole_y - line) / math.sqrt(2) > r
