"""
Tests ported from inst/tinytest/test_rasterize.R
"""
import math
import numpy as np
import pytest
import spat

from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


def find_lux():
    return skip_if_missing_inst_ex("lux.shp")


def test_rasterize_cover_by_id():
    """
    Rasterize lux.shp by ID_2 with cover=TRUE.
    Cell (30, 28) (1-based row/col) should have ~1.5% coverage for the
    first polygon and ~98.5% for the fifth.
    """
    f = find_lux()
    v = spat.vect(f)
    r = spat.rast(v, ncols=75, nrows=100)
    z = v.rasterize(r, cover=True, by="ID_2")

    # R: z[30*75+28]  → 1-based cell index
    cell_idx = 30 * 75 + 28 - 1  # convert to 0-based
    nr = z.nrow
    nc = z.ncol
    nl = z.nlyr

    all_vals = z.values(mat=False)
    # Reshape to (ncell, nlyr)
    cell_vals = all_vals.reshape(nc * nr // nc, nc * nl // nl, order='F') \
        if False else all_vals  # keep flat; we need cell_idx-th position per layer

    # With nlyr layers each of ncell cells
    ncell = nr * nc
    vals = [all_vals[layer_i * ncell + cell_idx] for layer_i in range(nl)]

    expected = [0.01538462, float("nan"), float("nan"), float("nan"),
                0.9846154,  float("nan"), float("nan"), float("nan"),
                float("nan"), float("nan"), float("nan"), float("nan")]

    assert len(vals) == len(expected)
    for a, e in zip(vals, expected):
        if math.isnan(e):
            assert math.isnan(a)
        else:
            assert a == pytest.approx(e, rel=2e-5)


@pytest.mark.parametrize("fun, expected", [
    # the sum of the cells in R terra
    (None, 31438), ("sum", 67885), ("mean", 30789.72), ("min", 26530), ("max", 34210), ("count", 304),
])
def test_rasterize_polygons_fun(lux, fun, expected):
    b = lux.buffer(6000)
    r = spat.rast(lux, ncols=12, nrows=14)
    x = b.rasterize(r, "AREA", fun=fun).values()
    assert np.isfinite(x).sum() == 135
    np.testing.assert_allclose(np.nansum(x), expected, rtol=1e-6)
    x = b.rasterize(r, "AREA", fun=fun, background=0).values()
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x.sum(), expected, rtol=1e-6)


def test_rasterize_function():
    p = spat.vect(np.array([[0.5, 0.5], [0.6, 0.6], [0.7, 0.7], [1.5, 1.5]]), crs="local")
    p["v"] = [1.0, 2, 6, 9]
    r = spat.rast(nrows=2, ncols=2, xmin=0, xmax=2, ymin=0, ymax=2, crs="local")
    x = p.rasterize(r, "v", fun=np.ptp).values().ravel()
    np.testing.assert_array_equal(x, [np.nan, 0, 5, np.nan])
    x = p.rasterize(r, "v", fun=lambda z: z[0], background=-1).values().ravel()
    np.testing.assert_array_equal(x, [-1, 9, 1, -1])
    np.testing.assert_array_equal(
        p.rasterize(r, "v", fun=np.mean).values(), p.rasterize(r, "v", fun="mean").values())
    with pytest.raises(ValueError):
        p.rasterize(r, "v", fun="unknown")
    with pytest.raises(ValueError):
        p.buffer(0.1).rasterize(r, "v", fun=np.ptp)
