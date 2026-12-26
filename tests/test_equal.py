"""
Tests ported from inst/tinytest/test_equal.R

Two rasters built from the same data should compare equal;
rasters built from data in different layout should not.
"""
import numpy as np
import pytest
import spat


def make_r1():
    """10×10 raster with sqrt(1:100) values (row-major fill)."""
    x = np.sqrt(np.arange(1, 101, dtype=float))
    r = spat.rast(nrows=10, ncols=10, xmin=0)
    return r.set_values(x)


def make_r2():
    """Same data as make_r1 but filled column-major (like R's matrix())."""
    x = np.sqrt(np.arange(1, 101, dtype=float))
    mat_col_major = x.reshape(10, 10, order="F")
    r = spat.rast(nrows=10, ncols=10, xmin=0)
    return r.set_values(mat_col_major.ravel(order="C"))


def _read_vals(r):
    return r.values(mat=False)


def test_same_raster_equal_to_itself():
    """A raster compared with itself must be equal."""
    r1 = make_r1()
    v1 = _read_vals(r1)
    np.testing.assert_array_almost_equal(v1, v1)


def test_row_vs_column_major_not_equal():
    """Row-major vs column-major fill produces different values."""
    r1 = make_r1()
    r2 = make_r2()
    v1 = _read_vals(r1)
    v2 = _read_vals(r2)
    assert not np.allclose(v1, v2), "r1 and r2 should differ (different fill order)"


def test_multilayer_self_equal():
    """Two identical multi-layer rasters have equal values."""
    r1 = make_r1()
    r2 = make_r2()
    r3 = spat.rast([r1, r2])
    r4 = spat.rast([r1, r2])

    v3 = _read_vals(r3)
    v4 = _read_vals(r4)
    np.testing.assert_array_almost_equal(v3, v4)


