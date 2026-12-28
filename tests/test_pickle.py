"""pickle, for multiprocessing, dask, etc."""
import copy
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pytest

import spat
from path_utils import inst_ex_file


def roundtrip(x):
    return pickle.loads(pickle.dumps(x))


def _data(name):
    return inst_ex_file(name)


def same(a, b):
    assert type(a) is type(b)
    assert a.identical(b)
    for i in ("time", "units", "varnames", "longnames", "datatype", "has_window", "is_flipped",
              "in_memory", "scoff", "is_int", "is_bool", "is_factor"):
        assert getattr(a, i) == getattr(b, i), i
    np.testing.assert_equal(a.depth, b.depth)
    assert a.extent == b.extent
    assert repr(a) == repr(b)


def test_memory():
    r = spat.rast(nrows=4, ncols=5, nlyrs=3, vals=np.arange(60.0))
    r = r.set_values(np.where(r.values() == 7, np.nan, r.values()))
    r.names = ["a", "b", "é"]
    r.crs = "EPSG:32632"
    r.time = [date(2020, 1, i) for i in (1, 2, 3)]
    r.units = ["m", "km", ""]
    r.depth = [1, 2, 3]
    r = r.set_metags({"author": "me"}).set_metags({"x": "1"}, layer=1)
    p = roundtrip(r)
    same(r, p)
    assert p.metags().equals(r.metags())
    assert p.metags(layer=1).equals(r.metags(layer=1))
    assert (p + 1).identical(r + 1)


def test_empty():
    r = spat.rast(nrows=3, ncols=3, nlyrs=2)
    p = roundtrip(r)
    assert p.nlyr == 2 and not any(np.atleast_1d(p.has_values))
    assert p.compare_geom(r)


def test_levels_and_colors():
    r = spat.rast(nrows=2, ncols=2, vals=[1, 2, 2, 1])
    r = r.set_levels(pd.DataFrame({"id": [1, 2], "cover": ["forest", "water"], "n": [5, 6]}))
    p = roundtrip(r)
    same(r, p)
    assert p.cats()[0].equals(r.cats()[0])
    assert p.as_data_frame().equals(r.as_data_frame())


def test_file():
    r = spat.rast(_data("elev.tif"))
    b = pickle.dumps(r)
    # only the name of the file
    assert len(b) < 20000
    p = pickle.loads(b)
    same(r, p)
    assert p.sources == r.sources
    # but the values if these are in memory
    m = roundtrip(r.to_memory())
    assert m.in_memory == r.to_memory().in_memory
    assert m.identical(r.to_memory())
    # changed properties are kept
    r.names = ["x"]
    r.na_flag = 300
    assert roundtrip(r).names == ["x"]
    np.testing.assert_equal(roundtrip(r).values(), r.values())


def test_layers_and_mixed_sources():
    s = spat.rast(_data("logo.tif"))
    r = s[[2, 0]]
    same(r, roundtrip(r))
    x = spat.rast([r, r[[0]] * 2, s[[1]]])
    p = roundtrip(x)
    same(x, p)
    assert p.nsrc == x.nsrc


def test_window():
    r = spat.rast(_data("elev.tif"))
    w = r.set_window(spat.ext(5.9, 6.2, 49.6, 49.9))
    p = roundtrip(w)
    same(w, p)
    assert p.remove_window().identical(r)


@pytest.mark.parametrize("md", [True, False])
def test_netcdf(md):
    r = spat.rast(_data("nouragues.nc"), md=md)[[50, 3, 200]]
    same(r, roundtrip(r))


def test_netcdf_missing_values(tmp_path):
    """Both "_FillValue" and "missing_value" are used"""
    nc = pytest.importorskip("netCDF4")
    f = str(tmp_path / "na.nc")
    with nc.Dataset(f, "w") as d:
        for k, n in (("time", 2), ("y", 2), ("x", 3)):
            d.createDimension(k, n)
            d.createVariable(k, "f8", (k,))[:] = np.arange(n)
        v = d.createVariable("v", "f8", ("time", "y", "x"), fill_value=-9999.0)
        v.missing_value = -99.0
        v.set_auto_mask(False)
        v[:] = np.array([1, -9999, -99, 4, 5, 6] * 2, dtype=float).reshape(2, 2, 3)
    with pytest.warns(UserWarning, match="crs"):
        r = spat.rast(f, md=True)
    assert np.isnan(r.values()).sum() == 4
    np.testing.assert_array_equal(roundtrip(r).values(), r.values())


def test_calendar():
    r = spat.rast(nrows=2, ncols=2, nlyrs=2, vals=np.arange(8.0))
    days = ["2000-02-29", "2000-02-30"]
    assert r._ptr.setTimeText(days, "days", "360_day")
    p = roundtrip(r)
    assert p._ptr.calendar == "360_day"
    assert p.get_time("text") == days
    assert p.identical(r)


def test_relative_name(tmp_path, monkeypatch):
    spat.rast(nrows=2, ncols=2, vals=[1, 2, 3, 4]).write(str(tmp_path / "a.tif"))
    monkeypatch.chdir(tmp_path)
    b = pickle.dumps(spat.rast("a.tif"))
    os.mkdir("d")
    monkeypatch.chdir("d")
    assert pickle.loads(b).values().ravel().tolist() == [1, 2, 3, 4]


def test_vector():
    v = spat.vect(_data("lux.shp"))
    p = roundtrip(v)
    assert type(p) is spat.SpatVector
    assert p.values().equals(v.values())
    assert p.crs == v.crs and p.extent == v.extent
    np.testing.assert_array_equal(p.geom(), v.geom())
    h = spat.vect(["POLYGON ((0 0, 9 0, 9 9, 0 9, 0 0), (1 1, 2 1, 2 2, 1 1))", "POLYGON EMPTY"])
    h = h.set_values(pd.DataFrame({
        "i": pd.array([1, None], dtype="Int64").astype(object), "d": [np.nan, 2.5], "s": ["a", None],
        "b": [True, False]}))
    p = roundtrip(h)
    assert p.values().equals(h.values())
    np.testing.assert_array_equal(p.geom(), h.geom())
    assert roundtrip(spat.vect()).nrow == 0


def test_others():
    e = spat.ext(1, 2, 3, 4)
    assert roundtrip(e) == e
    r = spat.rast(nrows=2, ncols=2, vals=[1, 2, 3, 4])
    s = spat.sds([r, r * 2])
    s.names = ["a", "b"]
    p = roundtrip(s)
    assert type(p) is spat.SpatRasterDataset and p.names == ["a", "b"]
    assert p["b"].identical(s["b"])
    s = spat.sprc([r, r.shift(5)])
    p = roundtrip(s)
    assert type(p) is spat.SpatRasterCollection
    assert len(p) == 2 and p[1].identical(s[1])
    v = spat.vect(_data("lux.shp"))
    s = spat.svc({"x": v, "y": v[[0, 1]]})
    p = roundtrip(s)
    assert p.names == ["x", "y"] and p["y"].nrow == 2
    p = roundtrip(spat.vect(_data("lux.shp"), proxy=True))
    assert p.nrow == 12 and p.query().nrow == 12
    n = spat.netw(spat.vect(["LINESTRING (0 0, 1 0)", "LINESTRING (1 0, 1 1)", "LINESTRING (1 0, 2 0)"], crs="EPSG:32632"))
    p = roundtrip(n)
    assert p.net_nnodes == n.net_nnodes == 4
    assert p.shortest_path(0, 2).geom().tolist() == n.shortest_path(0, 2).geom().tolist()


def test_invalid_data():
    b = spat.ext(1, 2, 3, 4)._ptr._save({})
    from spat._terra import SpatExtent, SpatRaster
    for bad in (b"", b[:-1], b + b"x", b"\x63" + b[1:]):
        with pytest.raises(RuntimeError, match="cannot restore"):
            SpatExtent._load(bad)
    b = spat.rast(nrows=2, ncols=2, vals=[1] * 4)._ptr._save({})
    for i in range(0, len(b), 7):
        with pytest.raises(RuntimeError, match="cannot restore"):
            SpatRaster._load(b[:i])


def _total(r):
    return float(np.nansum(r.values()))


def _twice(r):
    return r * 2


def test_multiprocessing():
    f = spat.rast(_data("elev.tif"))
    m = f * 2
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as ex:
        assert list(ex.map(_total, [f, m])) == [_total(f), _total(m)]
        assert ex.submit(_twice, f).result().identical(m)


def test_copy():
    r = spat.rast(nrows=2, ncols=2, vals=[1, 2, 3, 4])
    c = copy.deepcopy({"r": r})["r"]
    c.names = ["z"]
    assert r.names != ["z"]
