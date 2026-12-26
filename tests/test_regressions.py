"""Regression tests: cell order when setting values, and file-backed reads."""
import numpy as np
import pytest

import tappa as pt
from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def elev():
    """File-backed single-layer raster."""
    return pt.rast(skip_if_missing_inst_ex("elev.tif"))


@pytest.fixture
def logo():
    """File-backed three-layer raster."""
    return pt.rast(skip_if_missing_inst_ex("logo.tif"))


# --- cell order ------------------------------------------------------------

@pytest.mark.parametrize("as_type", [np.asarray, np.ndarray.tolist])
def test_rast_matrix_keeps_rows_and_columns(as_type):
    m = np.arange(1, 7, dtype=float).reshape(2, 3)
    r = pt.rast(as_type(m))
    np.testing.assert_array_equal(pt.as_matrix(r), m)
    # same as R: values(rast(matrix(1:6, 2, byrow=TRUE)))
    np.testing.assert_array_equal(pt.values(r).ravel(), [1, 2, 3, 4, 5, 6])
    assert r[0, 2][0] == 3


def test_set_values_roundtrip_multilayer(logo):
    v = pt.values(logo)
    assert v.shape[1] == 3
    np.testing.assert_array_equal(pt.values(pt.set_values(logo, v)), v)


def test_set_values_accepts_as_array(logo):
    a = pt.as_array(logo)
    np.testing.assert_array_equal(pt.as_array(pt.set_values(logo, a)), a)


def test_set_values_nrow_ncol_matrix():
    m = np.arange(6, dtype=float).reshape(2, 3)
    r = pt.set_values(pt.rast(nrows=2, ncols=3), m)
    np.testing.assert_array_equal(pt.as_matrix(r), m)


def test_set_values_flat_is_layer_by_layer():
    r = pt.set_values(pt.rast(nrows=2, ncols=3, nlyrs=2), np.arange(12))
    np.testing.assert_array_equal(pt.values(r)[:, 1], np.arange(6, 12))


# --- reading from file -------------------------------------------------------

def test_coerce_from_file(elev, logo):
    v = pt.values(elev)
    np.testing.assert_array_equal(pt.as_matrix(elev).ravel(), v[:, 0])
    np.testing.assert_array_equal(pt.as_data_frame(elev, na_rm=False).to_numpy(), v)
    np.testing.assert_array_equal(
        pt.as_array(logo).reshape(3, -1).T, pt.values(logo))


def test_app_lapp_from_file(logo):
    expected = pt.values(logo).sum(axis=1)
    a = pt.app(logo, lambda z: z.sum())
    b = pt.lapp(logo, lambda r, g, b: r + g + b)
    np.testing.assert_allclose(pt.values(a)[:, 0], expected)
    np.testing.assert_allclose(pt.values(b)[:, 0], expected)


def test_col_stats_from_file(logo):
    a = pt.as_array(logo)
    np.testing.assert_allclose(pt.col_sums(logo), a.sum(axis=1).T)
    np.testing.assert_allclose(pt.col_means(logo), a.mean(axis=1).T)


def test_focal_values_from_file(elev):
    """Used to segfault."""
    f = pt.focal_values(elev, 3, 45, 1)
    assert f.shape == (elev.ncol(), 9)
    np.testing.assert_array_equal(
        f[50], pt.as_matrix(elev)[44:47, 49:52].ravel())


def test_focal_custom_function_from_file(elev):
    """Used to segfault."""
    a = pt.focal(elev, 3, lambda z: z.mean())
    b = pt.focal(elev, 3, "mean", na_rm=False, na_policy="all")
    np.testing.assert_allclose(pt.values(a), pt.values(b))
