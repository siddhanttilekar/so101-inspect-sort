import itertools

import pytest

from so101_inspect_sort.cad.layout import (
    LayoutError,
    grid_shape,
    layout_grid,
    mixed_order,
)


def test_grid_shape():
    # (220 - 10 + 6) // (28 + 6) = 6 in each direction.
    assert grid_shape((220, 220), (28, 28), gap=6, margin=5) == (6, 6)
    assert grid_shape((256, 256), (28, 28), gap=6, margin=5) == (7, 7)


def test_grid_shape_part_larger_than_bed():
    assert grid_shape((20, 20), (28, 28), gap=6, margin=5) == (0, 0)


@pytest.mark.parametrize(
    ("bed", "footprint", "gap", "margin"),
    [((0, 220), (28, 28), 6, 5), ((220, 220), (28, -1), 6, 5), ((220, 220), (28, 28), -1, 5)],
)
def test_grid_shape_rejects_bad_input(bed, footprint, gap, margin):
    with pytest.raises(LayoutError):
        grid_shape(bed, footprint, gap, margin)


def test_mixed_order_keeps_counts_and_is_deterministic():
    counts = [("a", 3), ("b", 1), ("c", 2)]
    order = mixed_order(counts, cols=3)
    assert sorted(order) == ["a", "a", "a", "b", "c", "c"]
    assert mixed_order(counts, cols=3) == order


def test_mixed_order_rejects_negative_count():
    with pytest.raises(LayoutError):
        mixed_order([("a", -1)], cols=3)


def test_mixed_order_single_kind():
    assert mixed_order([("a", 3)], cols=2) == ["a", "a", "a"]


def test_layout_counts_and_bounds():
    counts = [("good", 18), ("missing_hole", 6), ("missing_tab", 6), ("chipped_corner", 6)]
    placements = layout_grid(counts, footprint=(28, 28), bed=(220, 220))
    assert len(placements) == 36
    for name, n in counts:
        assert sum(p.name == name for p in placements) == n
    for p in placements:
        assert 5 + 14 <= p.x <= 220 - 5 - 14
        assert 5 + 14 <= p.y <= 220 - 5 - 14


@pytest.mark.parametrize(
    ("bed", "counts", "lines"),
    [
        ((220, 220), [("good", 18), ("missing_hole", 6), ("missing_tab", 6), ("chipped", 6)], 6),
        ((255, 255), [("good", 25), ("missing_hole", 8), ("missing_tab", 8), ("chipped", 8)], 7),
    ],
)
def test_layout_mixes_rows_and_columns(bed, counts, lines):
    placements = layout_grid(counts, footprint=(28, 28), bed=bed)
    for attr in ("x", "y"):
        groups: dict[float, list[str]] = {}
        for p in placements:
            groups.setdefault(round(getattr(p, attr), 6), []).append(p.name)
        assert len(groups) == lines
        for names in groups.values():
            # Each defect variant appears at most twice per row or column, and no line
            # holds only one variant.
            assert len(set(names)) >= 2
            assert all(names.count(n) <= 2 for n, _ in counts if n != "good")


def test_layout_partial_grid_fills_first_cells():
    placements = layout_grid([("a", 5), ("b", 3)], footprint=(28, 28), bed=(220, 220))
    assert len({(p.x, p.y) for p in placements}) == 8
    assert len({p.y for p in placements}) == 2  # 6 in the first row, 2 in the second


def test_layout_no_overlap():
    placements = layout_grid([("a", 20)], footprint=(28, 28), bed=(220, 220), gap=6)
    for p, q in itertools.combinations(placements, 2):
        assert abs(p.x - q.x) >= 34 or abs(p.y - q.y) >= 34


def test_layout_is_centred():
    placements = layout_grid([("a", 4)], footprint=(20, 20), bed=(100, 100), gap=10, margin=0)
    xs = sorted({p.x for p in placements})
    assert xs[0] + xs[-1] == pytest.approx(100)
    ys = sorted({p.y for p in placements})
    assert ys[0] + ys[-1] == pytest.approx(100)


def test_layout_too_many_parts():
    with pytest.raises(LayoutError, match="37 parts do not fit"):
        layout_grid([("a", 37)], footprint=(28, 28), bed=(220, 220))


def test_layout_empty():
    assert layout_grid([], footprint=(28, 28), bed=(220, 220)) == []
