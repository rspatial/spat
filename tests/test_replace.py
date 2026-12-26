"""Replacing values, layers and attributes with x[i] = value"""
import numpy as np
import pytest

import spat

from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def r():
    return spat.rast(nrows=3, ncols=4, vals=np.arange(12))


def test_raster_mask(r):
    x = r.copy()
    r[r > 7] = np.nan
    np.testing.assert_array_equal(r.values().ravel(), [*range(8)] + [np.nan] * 4)
    # missing values in the mask are ignored
    r[r > 5] = 100
    np.testing.assert_array_equal(r.values().ravel(), [*range(6), 100, 100] + [np.nan] * 4)
    # the original has not changed
    assert x.values().max() == 11
    x[x > 5] = x * 10
    np.testing.assert_array_equal(x.values().ravel(), [*range(6), *range(60, 120, 10)])
    assert x.names == ["lyr.1"]


def test_raster_cells(r):
    r[0] = 100
    r[-1] = 50
    r[1, 2] = 25
    v = r.values().ravel()
    assert v[0] == 100 and v[11] == 50 and v[6] == 25 and v[5] == 5
    with pytest.raises(IndexError):
        r[12] = 1
    with pytest.raises(IndexError):
        r[3, 0] = 1
    with pytest.raises(TypeError):
        r[0:2] = 1


def test_raster_layers(r):
    r["b"] = r * 2
    assert r.names == ["lyr.1", "b"]
    r["b"] = 3
    np.testing.assert_array_equal(r.values()[:, 1], 3)
    r[[0]] = r["b"]
    assert r.names == ["lyr.1", "b"]
    np.testing.assert_array_equal(r.values(), 3)
    r[["b", "c"]] = 5
    assert r.names == ["lyr.1", "b", "c"]
    np.testing.assert_array_equal(r.values()[0], [3, 5, 5])
    with pytest.raises(IndexError):
        r[[3]] = 1


def test_vector_attributes(lux):
    n = lux.names
    lux["a"] = 1
    lux["s"] = "x"
    np.testing.assert_array_equal(lux["a"], 1)
    assert list(lux["s"]) == ["x"] * 12
    lux["AREA"] = lux["AREA"] / 2  # keeps its position
    assert lux.names == [*n, "a", "s"]
    lux["m"] = ["a", None] * 6
    assert lux.values()["m"].isna().sum() == 6
    with pytest.raises(ValueError):
        lux["AREA"] = [1, 2]
    assert "AREA" in lux.names


def test_rast_template(r):
    x = spat.rast(r, ncols=8)
    assert (x.nrow, x.ncol) == (3, 8) and x.extent == r.extent and x.crs == r.crs
    x = spat.rast(r, extent=[0, 10, 0, 10], nrows=5, ncols=5)
    assert x.res == [2, 2]
    x = spat.rast(r, xmin=0)
    assert list(x.extent) == [0, 180, -90, 90]
    assert spat.rast(r, resolution=10).ncol == 36
    with pytest.raises(ValueError):
        spat.rast(r, nrows=5, resolution=10)


def test_path(tmp_path, r):
    f = tmp_path / "test.tif"
    r.write(f)
    np.testing.assert_array_equal(spat.rast(f).values(), r.values())
    assert spat.rast([f, f]).nlyr == 2
    (r * 2).write(f, overwrite=True)
    f = tmp_path / "test.gpkg"
    r.as_polygons().write(f)
    assert spat.vect(f).nrow == 12


def test_autocor_vector(lux):
    # values from R terra
    np.testing.assert_allclose(lux.autocor("AREA"), -0.1532, atol=1e-5)
    np.testing.assert_allclose(lux.autocor("AREA", method="geary"), 0.78375, atol=1e-5)
    w = lux.adjacent("queen", pairs=False)
    for m, e in {"gi": [-0.65927, 0.48338, 0.59992], "gi*": [0.14829, 0.50938, 0.84074],
                 "locmor": [-2.23307, 0.06298, 0.56226], "mean": [185.6667, 221.8333, 224.75]}.items():
        np.testing.assert_allclose(lux.autocor("AREA", method=m)[:3], e, rtol=1e-3)
        if m != "gi*":
            np.testing.assert_array_equal(lux.autocor("AREA", w, m), lux.autocor("AREA", method=m))
