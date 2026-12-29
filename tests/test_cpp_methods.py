"""Methods for which the algorithm is in the C++ code that is shared with R"""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import spat

rng = np.random.default_rng(1)


def raster(v, nr=12, nc=10):
    v = np.asarray(v, dtype=float).reshape(nr * nc, -1)
    x = spat.rast(nrows=nr, ncols=nc, nlyrs=v.shape[1], xmin=0, xmax=nc, ymin=0, ymax=nr,
                  crs="EPSG:32632")
    return x.set_values(v)


@pytest.fixture
def values():
    v = rng.normal(size=(120, 4)) + np.linspace(0, 2, 120)[:, None]
    v[rng.random(v.shape) < 0.1] = np.nan
    return v


@pytest.mark.parametrize("fun", ["cov", "cor"])
def test_layer_cor_missing_values(values, fun):
    x, d = raster(values), pd.DataFrame(values)
    key = {"cov": "covariance", "cor": "correlation"}[fun]
    a = x.layer_cor(fun, use="complete.obs")[key]
    np.testing.assert_allclose(a, getattr(d.dropna(), {"cor": "corr"}.get(fun, fun))())
    a = x.layer_cor(fun, use="pairwise.complete.obs")[key]
    np.testing.assert_allclose(a, getattr(d, {"cor": "corr"}.get(fun, fun))())
    a = x.layer_cor(fun)[key]
    assert np.isnan(a[~np.eye(4, dtype=bool)]).all()


def test_autocor_geary(values):
    v = values[:, 0].reshape(12, 10)
    w = np.array([[0, 1, 0], [2, 0, 2], [0, 1, 0.]])
    num = sw = 0
    for i in range(12):
        for j in range(10):
            for a in range(-1, 2):
                for b in range(-1, 2):
                    if 0 <= i + a < 12 and 0 <= j + b < 10:
                        d = (v[i, j] - v[i + a, j + b]) ** 2 * w[a + 1, b + 1]
                        if not np.isnan(d):
                            num += d
                            sw += w[a + 1, b + 1]
    ok = v[~np.isnan(v)]
    e = (len(ok) - 1) * num / (2 * sw * ((ok - ok.mean()) ** 2).sum())
    np.testing.assert_allclose(raster(values[:, [0]]).autocor(w, method="geary"), e)


def test_focal_pairs_and_reg(values):
    x = raster(values[:, :2])
    p = x.focal_pairs(3, "pearson", na_rm=True).values().ravel()
    r = x.focal_reg(3, na_rm=True).values()
    v = values.reshape(12, 10, 4)
    d = pd.DataFrame(v[3:6, 4:7, :2].reshape(-1, 2)).dropna()
    np.testing.assert_allclose(p[4 * 10 + 5], d.corr().iloc[0, 1])
    b = np.polyfit(d[1], d[0], 1)
    np.testing.assert_allclose(r[4 * 10 + 5], b[::-1])


def test_regress(values):
    pytest.importorskip("patsy")
    x, y = raster(np.nan_to_num(values)), raster(np.nan_to_num(values) ** 2 + 1)
    for z, u in ((np.arange(4.0), None), (x, x.values())):
        for f, k in (("y ~ x", 1), ("y ~ x + I(x ** 2)", 2)):
            r = y.regress(z, f).values()
            for i in (0, 57):
                e = np.polyfit(z if u is None else u[i], y.values()[i], k)
                np.testing.assert_allclose(r[i], e[::-1], atol=1e-8)


@pytest.mark.parametrize("fun", ["median", "sd", "std", "prod", "isNA"])
def test_zonal(values, fun):
    x, k, g = raster(values[:, :2]), rng.integers(1, 4, 120), rng.integers(1, 3, 120)
    x.names = ["a", "b"]
    f = {"sd": "std", "std": lambda i: i.std(ddof=0), "isNA": lambda i: i.isna().sum()}.get(fun, fun)
    d = pd.DataFrame(values[:, :2])
    out = x.zonal(raster(k), fun, na_rm=True).to_numpy(dtype=float)
    np.testing.assert_allclose(out[:, 1:], d.groupby(k).agg(f))
    z = spat.rast([raster(k), raster(g)])
    out = x.zonal(z, fun, na_rm=True, wide=False)["value"].to_numpy(dtype=float)
    np.testing.assert_allclose(out, d.groupby([k, g]).agg(f).to_numpy(dtype=float).T.ravel())


def test_rasterize_win_buffer():
    xy = np.column_stack([rng.uniform(0, 10, 80), rng.uniform(0, 12, 80)])
    v = spat.vect(xy, crs="EPSG:32632")
    v["z"] = np.arange(80.0)
    r = raster(np.zeros(120))
    cx, cy = np.meshgrid(np.arange(10) + 0.5, 12 - (np.arange(12) + 0.5))
    n = np.zeros(120)
    for x, y in xy:  # the distance to the edge of the cell
        dx = np.maximum(abs(x - cx.ravel()) - 0.5, 0)
        dy = np.maximum(abs(y - cy.ravel()) - 0.5, 0)
        n += np.hypot(dx, dy) <= 1.3
    x = v.rasterize_win(r, "z", "count", 1.3, "buffer")
    np.testing.assert_array_equal(x.values().ravel(), n)
    assert x.names == ["z"]


def test_time_zone():
    x = raster(np.ones((120, 2)))
    d = [datetime(2001, 1, 1, 0, 30), datetime(2001, 7, 1, 0, 30)]
    x = x.set_time(d, tz="Europe/Amsterdam")
    utc = [datetime(2000, 12, 31, 23, 30, tzinfo=timezone.utc),
           datetime(2001, 6, 30, 22, 30, tzinfo=timezone.utc)]
    assert x.get_time("raw") == [i.timestamp() for i in utc]
    assert x.get_time() == utc
    assert [i.replace(tzinfo=None) for i in x.get_time()] == d
    assert x.get_time("days") == [date(2001, 1, 1), date(2001, 7, 1)]
    assert x.get_time("text") == ["2001-01-01 00:30:00", "2001-07-01 00:30:00"]
    with pytest.raises(ValueError):
        x.get_time("minutes")
    # the object can still be used after an error
    y = x.set_time([1, 2], "months")
    with pytest.raises(RuntimeError, match="years"):
        y.get_time("years")
    assert y.get_time() == [1, 2]


@pytest.mark.parametrize("fun", ["sum", lambda i: i.sum()])
def test_tapp_time_steps(fun, tmp_path):
    x = raster(np.ones((120, 60))).set_time([date(2001, 1, 30) + timedelta(i) for i in range(60)])
    y = x.tapp("yearmonths", fun)
    assert y.names == ["ym_200101", "ym_200102", "ym_200103"]
    assert y.values()[0].tolist() == [2, 28, 30]
    np.testing.assert_allclose(y.get_time(), [2001, 2001 + 1 / 12, 2001 + 2 / 12])
    y = x.tapp("weeks", fun, filename=str(tmp_path / "w.tif"))
    assert y.names[0] == "week_05" and y.nlyr == 9
    assert x.tapp("doy", fun).names[0] == "doy_030"
    with pytest.raises(ValueError):
        x.tapp("fortnights", fun)


@pytest.mark.parametrize("fun", ["mean", np.mean, lambda i: i.mean()])
def test_merge_time(fun):
    a = raster(np.ones((120, 3))).set_time([date(2001, 1, i) for i in (1, 2, 4)])
    b = raster(np.full((120, 2), 3.0)).set_time([date(2001, 1, i) for i in (2, 3)])
    x = spat.sds([a, b]).merge_time(fun)
    assert x.time == [date(2001, 1, i) for i in (1, 2, 3, 4)]
    assert x.values()[0].tolist() == [1, 2, 3, 1]


def test_fill_time():
    x = raster(np.ones((120, 3))).set_time([200011, 200012, 200103], "yearmonths").fill_time()
    np.testing.assert_allclose(x.get_time(), 2000 + np.arange(10, 15) / 12)
    assert np.isnan(x.values()[0]).tolist() == [False, False, True, True, False]
