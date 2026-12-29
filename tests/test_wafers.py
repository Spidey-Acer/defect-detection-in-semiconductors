import numpy as np
import pytest

from src.wafers import CLASSES, SIDE, SPLITS, generate_split, generate_wafer


@pytest.mark.parametrize('label', CLASSES)
def test_every_class_generates(label):
    wafer = generate_wafer(label, np.random.default_rng(42))
    assert wafer.shape == (SIDE, SIDE)
    assert wafer.dtype == np.uint8
    assert set(np.unique(wafer)) == {0, 1, 2}


@pytest.mark.parametrize('label', CLASSES)
def test_same_seed_gives_same_map(label):
    first = generate_wafer(label, np.random.default_rng(23))
    second = generate_wafer(label, np.random.default_rng(23))
    np.testing.assert_array_equal(first, second)


def test_splits_are_disjoint():
    assert len({split.seed for split in SPLITS.values()}) == len(SPLITS)
    seen = set()
    for split in SPLITS.values():
        maps, labels = generate_split(split)
        np.testing.assert_array_equal(np.bincount(labels), [split.per_class] * len(CLASSES))
        pixels = {wafer.tobytes() for wafer in maps}
        assert len(pixels) == len(maps)
        assert seen.isdisjoint(pixels)
        seen.update(pixels)


def test_background_increases_faults_on_same_maps():
    from dataclasses import replace
    from src.wafers import SHIFTED_BACKGROUND

    standard = SPLITS['test']
    maps, labels = generate_split(standard)
    raised, paired = generate_split(replace(standard, background=SHIFTED_BACKGROUND))
    np.testing.assert_array_equal(labels, paired)
    np.testing.assert_array_equal(maps != 0, raised != 0)
    assert np.all(raised >= maps)
    background_only = (labels == CLASSES.index('none'))[:, None, None] & (maps != 0)
    before = (maps[background_only] == 2).mean()
    after = (raised[background_only] == 2).mean()
    assert after - before > .07
