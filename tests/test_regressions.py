"""Regression tests: cell order when setting values, and file-backed reads."""
import numpy as np
import pytest

import spat
from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def elev():
    """File-backed single-layer raster."""
    return spat.rast(skip_if_missing_inst_ex("elev.tif"))


@pytest.fixture
def logo():
    """File-backed three-layer raster."""
    return spat.rast(skip_if_missing_inst_ex("logo.tif"))


# --- cell order ------------------------------------------------------------

@pytest.mark.parametrize("as_type", [np.asarray, np.ndarray.tolist])
def test_rast_matrix_keeps_rows_and_columns(as_type):
    m = np.arange(1, 7, dtype=float).reshape(2, 3)
    r = spat.rast(as_type(m))
    np.testing.assert_array_equal(r.as_matrix(wide=True), m)
    # same as R: values(rast(matrix(1:6, 2, byrow=TRUE)))
    np.testing.assert_array_equal(r.values().ravel(), [1, 2, 3, 4, 5, 6])
    assert r[0, 2][0] == 3


def test_set_values_roundtrip_multilayer(logo):
    v = logo.values()
    assert v.shape[1] == 3
    np.testing.assert_array_equal(logo.set_values(v).values(), v)


def test_set_values_accepts_as_array(logo):
    a = logo.as_array()
    np.testing.assert_array_equal(logo.set_values(a).as_array(), a)


def test_set_values_nrow_ncol_matrix():
    m = np.arange(6, dtype=float).reshape(2, 3)
    r = spat.rast(nrows=2, ncols=3).set_values(m)
    np.testing.assert_array_equal(r.as_matrix(wide=True), m)


def test_set_values_flat_is_layer_by_layer():
    r = spat.rast(nrows=2, ncols=3, nlyrs=2).set_values(np.arange(12))
    np.testing.assert_array_equal(r.values()[:, 1], np.arange(6, 12))


# --- reading from file -------------------------------------------------------

def test_coerce_from_file(elev, logo):
    v = elev.values()
    np.testing.assert_array_equal(elev.as_matrix(wide=True).ravel(), v[:, 0])
    np.testing.assert_array_equal(elev.as_data_frame(na_rm=False).to_numpy(), v)
    np.testing.assert_array_equal(
        logo.as_array().reshape(3, -1).T, logo.values())


def test_app_lapp_from_file(logo):
    expected = logo.values().sum(axis=1)
    a = logo.app(lambda z: z.sum())
    b = logo.lapp(lambda r, g, b: r + g + b)
    np.testing.assert_allclose(a.values()[:, 0], expected)
    np.testing.assert_allclose(b.values()[:, 0], expected)


def test_col_stats_from_file(logo):
    a = logo.as_array()
    np.testing.assert_allclose(logo.col_sums(), a.sum(axis=1).T)
    np.testing.assert_allclose(logo.col_means(), a.mean(axis=1).T)


def test_focal_values_from_file(elev):
    """Used to segfault."""
    f = elev.focal_values(3, 45, 1)
    assert f.shape == (elev.ncol, 9)
    np.testing.assert_array_equal(
        f[50], elev.as_matrix(wide=True)[44:47, 49:52].ravel())


def test_focal_custom_function_from_file(elev):
    """Used to segfault."""
    a = elev.focal(3, lambda z: z.mean())
    b = elev.focal(3, "mean", na_rm=False, na_policy="all")
    np.testing.assert_allclose(a.values(), b.values())


def test_missing_attributes():
    """missing text became "NA", and missing integers a large negative number"""
    import pandas as pd
    v = spat.vect(["POINT (0 0)", "POINT (1 1)", "POINT (2 2)"])
    d = v.set_values(pd.DataFrame({
        "s": ["a", None, "NA"], "i": pd.array([1, None, 3], dtype="Int64"),
        "b": pd.array([True, None, False], dtype="boolean")})).values()
    assert d["s"].isna().tolist() == [False, True, False]
    assert d["i"].isna().tolist() == [False, True, False]
    assert d["i"][2] == 3
