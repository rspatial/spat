"""
Tests ported from inst/tinytest/test_cats.R

Covers: levels / categories on SpatRaster.
"""
import numpy as np
import pandas as pd
import pytest
import spat


def _vals(r):
    return r.values(mat=False)


def make_r():
    np.random.seed(0)
    r = spat.rast(nrows=10, ncols=10)
    v = np.random.choice([1, 2, 3], size=100).astype(float)
    return r.set_values(v)


def test_cats_roundtrip():
    """Categories set with setLevels() can be retrieved with cats()."""
    r = make_r()
    lv = pd.DataFrame({"id": [1, 2, 3, 4],
                       "cover": ["forest", "water", "urban", "other"]})
    r = r.set_levels(lv)
    v = r.cats()[0]
    assert list(v["id"]) == [1, 2, 3, 4]
    assert list(v["cover"]) == ["forest", "water", "urban", "other"]


def test_drop_levels():
    """dropLevels() removes categories not present in the data."""
    r = make_r()
    lv = pd.DataFrame({"id": [1, 2, 3, 4],
                       "cover": ["forest", "water", "urban", "other"]})
    r = r.set_levels(lv)
    r = r.drop_levels()
    remaining = r.cats()[0]
    # values are 1,2,3 only → 'other' (id=4) should be removed
    assert 4 not in list(remaining["id"])
    assert "other" not in list(remaining.iloc[:, 1])


def test_catalyze_nlyr():
    """catalyze() converts a factor raster to numeric layers."""
    np.random.seed(1)
    r = spat.rast(nrows=10, ncols=10)
    r = r.set_values(np.random.choice(np.arange(1, 6), size=100).astype(float))
    lv = pd.DataFrame({"ID": range(1, 6),
                       "val1": range(101, 106),
                       "val2": [v * 0.1 for v in range(1, 6)]})
    r = r.set_levels(lv)
    r_cat = r.catalyze()
    assert r_cat.nlyr == 2


def test_catalyze_layer_names():
    np.random.seed(1)
    r = spat.rast(nrows=10, ncols=10)
    r = r.set_values(np.random.choice(np.arange(1, 6), size=100).astype(float))
    lv = pd.DataFrame({"ID": range(1, 6),
                       "val1": range(101, 106),
                       "val2": [v * 0.1 for v in range(1, 6)]})
    r = r.set_levels(lv)
    r_cat = r.catalyze()
    names = list(r_cat.names)
    assert "val1" in names
    assert "val2" in names


def test_catalyze_val1_values():
    """val1 layer should equal original integer values + 100."""
    np.random.seed(1)
    r = spat.rast(nrows=10, ncols=10)
    v_orig = np.random.choice(np.arange(1, 6), size=100).astype(float)
    r = r.set_values(v_orig)
    lv = pd.DataFrame({"ID": range(1, 6),
                       "val1": range(101, 106),
                       "val2": [v * 0.1 for v in range(1, 6)]})
    r = r.set_levels(lv)
    r_cat = r.catalyze()
    # Retrieve val1 layer (layer 0)
    r_val1 = r_cat.subset([0])
    v_cat1 = _vals(r_val1)
    # Re-read the original values (may have been modified by setLevels)
    v_r = _vals(r)
    np.testing.assert_array_equal(v_cat1, v_r + 100)


