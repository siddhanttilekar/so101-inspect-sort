import itertools

import pytest

from so101_inspect_sort.cad.layout import (
    LayoutError,
    grid_shape,
    interleave,
    layout_grid,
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


def test_interleave_round_robin():
    assert interleave([("a", 3), ("b", 1), ("c", 2)]) == ["a", "b", "c", "a", "c", "a"]


def test_interleave_rejects_negative_count():
    with pytest.raises(LayoutError):
        interleave([("a", -1)])


def test_layout_counts_and_bounds():
    counts = [("good", 18), ("missing_hole", 6), ("missing_tab", 6), ("chipped_corner", 6)]
    placements = layout_grid(counts, footprint=(28, 28), bed=(220, 220))
    assert len(placements) == 36
    for name, n in counts:
        assert sum(p.name == name for p in placements) == n
    for p in placements:
        assert 5 + 14 <= p.x <= 220 - 5 - 14
        assert 5 + 14 <= p.y <= 220 - 5 - 14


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
