import pytest

from so101_inspect_sort.task import (
    PART_PREFIX,
    PARTS_PRINTED,
    POSITION_NAMES,
    POSITIONS,
    REJECT_BINS,
    SEEN_VARIANTS,
    TARGET_BIN,
    UNSEEN_VARIANTS,
    Bin,
    Variant,
    sorted_correctly,
)


def test_every_variant_has_a_target_bin_and_part_numbers():
    for variant in Variant:
        assert variant in TARGET_BIN
        assert variant in PART_PREFIX
        assert PARTS_PRINTED[variant] > 0


def test_seen_and_unseen_cover_all_variants_once():
    assert set(SEEN_VARIANTS) | set(UNSEEN_VARIANTS) == set(Variant)
    assert not set(SEEN_VARIANTS) & set(UNSEEN_VARIANTS)


def test_only_good_parts_target_the_ok_bin():
    for variant, target in TARGET_BIN.items():
        assert (target is Bin.OK) == (variant is Variant.GOOD)
        assert (target in REJECT_BINS) == (variant is not Variant.GOOD)


def test_positions_are_named():
    assert set(POSITIONS) == set(POSITION_NAMES)


@pytest.mark.parametrize(
    ("variant", "placed_in", "expected"),
    [
        (Variant.GOOD, Bin.OK, True),
        (Variant.GOOD, Bin.REVIEW, False),
        (Variant.MISSING_HOLE, Bin.NOK_TAB, True),
        (Variant.CHIPPED_CORNER, Bin.OK, False),
        (Variant.CHIPPED_CORNER, None, False),
    ],
)
def test_sorted_correctly(variant, placed_in, expected):
    assert sorted_correctly(variant, placed_in) is expected
