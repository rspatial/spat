"""
Arguments that were not implemented before. The expected values are from R,
with ids and layer numbers starting at 0.
"""
import numpy as np
import pandas as pd
import pytest

import spat
from path_utils import inst_ex_file


@pytest.fixture
def lux():
    v = spat.vect(inst_ex_file("lux.shp"))
    d = v.values()
    d["g"] = [1, 2] * 6
    return v.set_values(d)


# ── extract(layer=) ─────────────────────────────────────────────────────────

@pytest.fixture
def logo():
    return spat.rast(inst_ex_file("logo.tif"))


@pytest.fixture
def pts(logo):
    return spat.vect(np.array([[10.5, 10], [20.5, 20], [30.5, 30], [40.5, 40]]), type="points",
                   crs=logo.crs)


def test_extract_layer_points(logo, pts):
    e = logo.extract(pts, layer=[0, 2])
    assert list(e.columns) == ["ID", "value"]
    assert e["value"].tolist() == [255, 53, 255, 186]
    e = logo.extract(pts, layer="green", cells=True, xy=True)
    assert list(e.columns) == ["ID", "value", "cell", "x", "y"]
    assert e["value"].tolist() == [255, 55, 255, 159]
    assert e["cell"].tolist() == [6777, 5777, 4777, 3777]
    assert e["y"].tolist() == [9.5, 19.5, 29.5, 39.5]
    assert list(logo.extract(pts, layer=1, id=False).columns) == ["value"]
    p = pts.set_values(pd.DataFrame({"use": ["blue", "blue", "red", "red"]}))
    e = logo.extract(p, layer="use", bind=True)
    assert e["value"].tolist() == [255, 53, 255, 149]
    assert "use" in e.columns
    b = logo.extract(pts, method="bilinear")
    e = logo.extract(pts, method="bilinear", layer=[2, 1, 0, 0])
    assert e["value"].tolist() == [b.iloc[0, 3], b.iloc[1, 2], b.iloc[2, 1], b.iloc[3, 1]]


def test_extract_layer_polygons(logo, pts):
    p = pts[[0, 1, 2]].buffer(2)
    e = logo.extract(p, fun="mean", layer=[0, 2, 1])
    assert list(e.columns) == ["ID", "layer", "value"]
    assert e["layer"].tolist() == ["red", "blue", "green"]
    np.testing.assert_allclose(e["value"], [254.75, 78.08333, 252.5], rtol=1e-6)
    e = logo.extract(p, fun=lambda i: i.std(ddof=1), layer=[0, 2, 1])
    np.testing.assert_allclose(e["value"], [0.452267, 22.589049, 3.370999], rtol=1e-6)
    a, e = logo.extract(p), logo.extract(p, layer=[0, 2, 1])
    assert list(e.columns) == ["ID", "layer", "value"] and len(a) == len(e)
    i = a["ID"] == 1
    assert e["value"][i].tolist() == a["blue"][i].tolist()
    assert set(e["layer"][i]) == {"blue"}


def test_extract_layer_other(logo, pts):
    m = spat.vect(["MULTIPOINT (10.5 10, 20.5 20)", "POINT (20.5 20)"], crs=logo.crs)
    e = logo.extract(m, layer=[0, 2])
    assert e["ID"].tolist() == [0, 0, 1] and e["value"].tolist() == [255, 55, 53]
    r = spat.rast(nrows=2, ncols=2, nlyrs=2, vals=[1, 2, 1, 2, 5, 6, 7, 8], xmin=0, xmax=2, ymin=0, ymax=2)
    r = r.set_levels([pd.DataFrame({"id": [1, 2], "v": ["a", "b"]}), None])
    p = spat.vect(np.array([[0.5, 0.5], [1.5, 0.5]]), type="points", crs=r.crs)
    assert r.extract(p, layer=[0, 1], factors=True)["value"].tolist() == ["a", 8]
    for bad in (3, -1, 0.5, "x", [0, 1, 2, 0, 1], []):
        with pytest.raises(ValueError, match="layer"):
            logo.extract(pts, layer=bad)


# ── freq(zones=) ────────────────────────────────────────────────────────────

@pytest.fixture
def small():
    v = np.array([1, 1, 2, 2, np.nan, 3, 3, 2, 1, 2, 2, 3, 1, 1.4, 1.6, np.nan])
    r = spat.rast(nrows=4, ncols=4, nlyrs=2, xmin=0, xmax=4, ymin=0, ymax=4, crs="local",
                vals=np.concatenate([v, v + 1]))
    r.names = ["a", "b"]
    z = spat.rast(r, nlyrs=1, vals=np.repeat([5, 7], 8))
    return r, z


def test_freq_zones_raster(small):
    r, z = small
    f = r.freq(zones=z)
    assert list(f.columns) == ["layer", "value", "count", "zone"]
    assert f["layer"].tolist() == [0] * 6 + [1] * 6
    assert f["value"].tolist() == [1, 2, 3, 1, 2, 3, 2, 3, 4, 2, 3, 4]
    assert f["count"].tolist() == [2, 3, 2, 3, 3, 1, 2, 3, 2, 3, 3, 1]
    assert f["zone"].tolist() == [5, 5, 5, 7, 7, 7] * 2
    w = r.freq(zones=z, wide=True)
    assert w.values.tolist() == [[0, 5, 2, 3, 2, 0], [0, 7, 3, 3, 1, 0], [1, 5, 0, 2, 3, 2],
                                 [1, 7, 0, 3, 3, 1]]
    assert r.freq(zones=z, value=2)["count"].tolist() == [3, 3, 2, 3]
    # only the cells in the zone
    f = r.freq(zones=z, value=np.nan)
    assert f["count"].tolist() == [1, 1, 1, 1] and f["value"].isna().all()
    assert r.freq(zones=z, usenames=True)["layer"].tolist() == ["a"] * 6 + ["b"] * 6
    f = r.freq(zones=z, bylayer=False)
    assert list(f.columns) == ["value", "count", "zone"]
    assert f["count"].tolist() == [2, 5, 5, 2, 3, 6, 4, 1]
    # without rounding
    assert 1.4 in r.freq(zones=z, digits=None)["value"].tolist()
    # the zones add up to the total, also if there are many blocks
    e = spat.rast(inst_ex_file("elev.tif"))
    f = e.freq(zones=e.init("col") // 10, digits=-1).groupby("value")["count"].sum()
    t = e.freq(digits=-1).set_index("value")["count"]
    assert f.to_dict() == t.to_dict()


def test_freq_zones_categories(small):
    r, z = small
    f = r[[0]].round().set_levels(pd.DataFrame({"id": [1, 2, 3], "cov": ["x", "y", "w"]}))
    d = f.freq(zones=z)
    assert d["value"].tolist() == ["x", "y", "w"] * 2
    assert f.freq(zones=z, value="y")["count"].tolist() == [3, 3]
    w = f.freq(zones=z, wide=True)
    assert w[["x", "y", "w"]].values.tolist() == [[2, 3, 2], [3, 3, 1]]
    z = z.set_levels(pd.DataFrame({"id": [5, 7], "z": ["n", "s"]}))
    assert f.freq(zones=z)["zone"].tolist() == ["n"] * 3 + ["s"] * 3


def test_freq_zones_vector(small):
    r = small[0][[0]]
    v = spat.vect(["POLYGON ((0 0, 2 0, 2 4, 0 4, 0 0))", "POLYGON ((1.2 2.2, 4 2.2, 4 4, 1.2 4, 1.2 2.2))",
                 "POLYGON ((10 0, 11 0, 11 1, 10 0))"], crs="local")
    f = r.freq(zones=v)
    assert f["count"].tolist() == [5, 1, 1, 1, 3, 2]
    assert f["zone"].tolist() == [0, 0, 0, 1, 1, 1]
    assert r.freq(zones=v, value=np.nan)["count"].tolist() == [1, 0]
    assert r.freq(zones=v, wide=True).values.tolist() == [[0, 0, 5, 1, 1], [0, 1, 1, 3, 2]]
    with pytest.raises(TypeError):
        r.freq(zones=1)
    with pytest.raises(ValueError, match="do not match"):
        r.freq(zones=r.aggregate(2))
    assert r.freq(value=2)["count"].tolist() == [6]


# ── rotate(split=True) ──────────────────────────────────────────────────────

W = ["POLYGON ((170 0, 190 0, 190 10, 170 10, 170 0))", "POLYGON ((10 0, 20 0, 20 5, 10 5, 10 0))",
     "POLYGON ((200.5 0.5, 210.5 0.5, 210.5 10.5, 200.5 10.5, 200.5 0.5))"]


def test_rotate_split():
    v = spat.vect(W, crs="EPSG:4326").set_values(pd.DataFrame({"id": [1, 2, 3]}))
    x = v.rotate(180)
    assert x.values()["id"].tolist() == [1, 2, 3]
    assert x.crs == v.crs
    np.testing.assert_allclose(x.extent.vector, [-180, 180, 0, 10.5])
    assert x[0].disagg().nrow == 2
    np.testing.assert_allclose(x[2].extent.vector, [-159.5, -149.5, 0.5, 10.5])
    # not exactly the same, because edges are great circles
    np.testing.assert_allclose(x.expanse(), v.expanse(), rtol=0.01)
    x = v.rotate(180, left=False)
    np.testing.assert_allclose(x.extent.vector, [180, 540, 0, 10.5])
    # nothing to split, but data on both sides
    x = v[[1, 2]].rotate(180)
    np.testing.assert_allclose(x.extent.vector, [-159.5, 20, 0, 10.5])
    # lines and points
    x = spat.vect(["LINESTRING (170 0, 190 10)"], crs="EPSG:4326").rotate(180)
    assert x.nrow == 1
    assert sorted(x.crds().tolist()) == [[-180, 5], [-170, 10], [170, 0], [180, 5]]
    p = spat.vect(np.array([[10, 1], [180, 2], [190, 3]]), type="points", crs="EPSG:4326")
    assert p.rotate(180).crds()[:, 0].tolist() == [10, 180, -170]


# ── layer_cor("weighted.cov") ───────────────────────────────────────────────

def test_weighted_cov(small):
    r = small[0]
    w = spat.rast(r, nlyrs=1, vals=np.arange(1, 17))
    x = r.layer_cor("weighted.cov", w=w)
    assert np.isnan(x["weighted_covariance"]).all()
    for use in ("complete.obs", "pairwise.complete.obs", "masked.complete"):
        x = r.layer_cor("weighted.cov", w=w, use=use)
        if use != "masked.complete":
            np.testing.assert_allclose(x["weighted_covariance"], 0.4880427, rtol=1e-6)
            np.testing.assert_allclose(x["weighted_mean"], [[1.874783] * 2, [2.874783] * 2], rtol=1e-6)
    e = r.subst(np.nan, 0)
    x = e.layer_cor("weighted.cov", w=w)
    np.testing.assert_allclose(
        x["weighted_covariance"], np.cov(e.values().T, fweights=np.arange(1, 17)), rtol=1e-8)
    x = e.layer_cor("weighted.cov", w=w, as_sample=False)
    np.testing.assert_allclose(
        x["weighted_covariance"], np.cov(e.values().T, fweights=np.arange(1, 17), ddof=0), rtol=1e-8)
    with pytest.raises(ValueError, match="do not match"):
        r.layer_cor("weighted.cov", w=w.aggregate(2))


# ── aggregate ───────────────────────────────────────────────────────────────

def test_aggregate_layers():
    r = spat.rast(nrows=4, ncols=4, nlyrs=4, xmin=0, xmax=4, ymin=0, ymax=4, crs="local",
                vals=np.arange(1, 65))
    x = r.aggregate([2, 2, 2], lambda i: i.max() - i.min() + i[0])
    assert x.values().T.tolist() == [[22, 24, 30, 32], [54, 56, 62, 64]]
    x = r[[0, 1, 2]].aggregate([3, 3, 2], lambda i: i.sum(), na_rm=True)
    assert x.values().T.tolist() == [[252, 96, 132, 48], [342, 120, 138, 48]]
    assert x.identical(r[[0, 1, 2]].aggregate([3, 3, 2], "sum", na_rm=True))
    # more than one value
    x = r.aggregate(2, lambda i: [i.min(), i.max()])
    assert x.values()[0].tolist() == [1, 17, 33, 49, 6, 22, 38, 54]
    with pytest.raises(ValueError, match="same number"):
        r.aggregate(2, lambda i: [1] * int(i[0]))


def test_aggregate_functions():
    r = spat.rast(nrows=4, ncols=4, vals=[1, 2, 2, 2, 1, 5, 2, 3] * 2)
    assert r.aggregate(2, "which.max").values().ravel().tolist() == [3, 3, 3, 3]
    x = r.aggregate(2, "table")
    assert x.names == ["1", "2", "3", "5"]
    assert x.values()[0].tolist() == [2, 1, 0, 1]


def test_aggregate_vector(lux):
    a = lux.aggregate("NAME_1")
    d = a.values()
    assert list(d.columns) == ["NAME_1", "mean_ID_1", "mean_ID_2", "mean_AREA", "mean_POP", "mean_g",
                               "NAME_2", "agg_n"]
    assert d["agg_n"].tolist() == [5, 3, 4]
    np.testing.assert_allclose(d["mean_POP"], [18237.2, 23697.67, 109931.5], rtol=1e-6)
    a = lux.aggregate(["NAME_1", "g"])
    d = a.values()
    assert d["NAME_1"].tolist() == ["Diekirch"] * 2 + ["Grevenmacher"] * 2 + ["Luxembourg"] * 2
    assert d["g"].tolist() == [1, 2] * 3
    assert d["agg_n"].tolist() == [3, 2, 1, 2, 2, 2]
    assert d["NAME_2"].tolist()[2] == "Remich" and d["NAME_2"].isna().sum() == 5
    np.testing.assert_allclose(
        a.expanse(), [834912269, 294874434, 128991500, 398636637, 422743774, 484651981], rtol=1e-5)
    d = lux.aggregate(["g", "NAME_1"], fun="sum", count=False).values()
    assert d["sum_POP"].tolist() == [53480, 22366, 230794, 37706, 48727, 208932]
    assert "agg_n" not in d.columns
    d = lux.aggregate("g", fun=lambda i: i.max() - i.min()).values()
    assert "agg_POP" in d.columns
    assert lux.aggregate([1, "g"]).nrow == 6
    # a missing value is a group
    v = lux.values()
    v.loc[1, "NAME_1"] = None
    x = lux.set_values(v).aggregate(["NAME_1", "g"])
    assert x.values()["agg_n"].sum() == 12 and x.values()["NAME_1"].isna().sum() == 1
    for bad in ("x", 99, ["g", "x"]):
        with pytest.raises(ValueError, match="no attribute"):
            lux.aggregate(bad)


# ── text(inside=) ───────────────────────────────────────────────────────────

def test_text_inside():
    plt = pytest.importorskip("matplotlib.pyplot")
    v = spat.vect(["POLYGON ((0 0, 10 0, 10 1, 1 1, 1 9, 10 9, 10 10, 0 10, 0 0))"])
    for inside in (False, True):
        _, ax = plt.subplots()
        v.text(ax=ax, inside=inside)
        xy = spat.vect(np.array([ax.texts[0].get_position()]), type="points")
        assert bool(np.asarray(v.relate(xy, "contains")).any()) is inside
        plt.close("all")


# ── freq ────────────────────────────────────────────────────────────────────

def test_freq_categories(small):
    f = spat.rast(nrows=2, ncols=2, vals=[1, 2, 2, 2]).set_levels(
        pd.DataFrame({"id": [1, 2], "cov": ["a", "b"]}))
    d = f.freq()
    assert d["value"].tolist() == ["a", "b"] and d["count"].tolist() == [1, 3]
    assert f.freq(value="b")["count"].tolist() == [3]
    w = small[0].freq(bylayer=False, wide=True)
    assert w.columns.tolist() == [1, 2, 3, 4] and w.values.tolist() == [[5, 11, 9, 3]]


# ── extract(search_radius=), extract(fun="table") ───────────────────────────

def test_extract_search_radius():
    r = spat.rast(inst_ex_file("elev.tif"))
    p = spat.vect(np.array([[5.75, 50.18], [6, 49.9], [6.52, 50.17], [9, 50]]), type="points", crs=r.crs)
    e = r.extract(p, search_radius=5000)
    assert list(e.columns) == ["ID", "elevation", "distance", "cell"]
    assert e["elevation"].isna().tolist() == [True, False, True, True]
    assert e["elevation"][1] == 432 and e["cell"][1] == 3261 and e["distance"][1] == 0
    e = r.extract(p, search_radius=30000, xy=True)
    assert e["elevation"].notna().tolist() == [True, True, True, False]
    # the nearest cells, computed from the distance to all cells with a value
    assert e["cell"].tolist()[:3] == [875, 3261, 712]
    np.testing.assert_allclose(e["distance"][:3], [13514.99, 0, 27734.24], atol=0.01)
    # the values are those of the cells returned
    v = r.extract_xy(e[["x", "y"]].to_numpy()[:3])
    assert v["elevation"].tolist() == e["elevation"].tolist()[:3]
    with pytest.raises(ValueError, match="single layer"):
        spat.rast([r, r]).extract(p, search_radius=5000)


def test_extract_table():
    r = (spat.rast(inst_ex_file("elev.tif")) / 200).floor()
    v = spat.vect(inst_ex_file("lux.shp"))[[0, 1, 2]]
    e = r.extract(v, fun="table")
    assert list(e.columns) == ["ID", "elevation", "count"]
    assert e.values.tolist() == [[0, 1, 28], [0, 2, 533], [1, 0, 2], [1, 1, 323], [1, 2, 69],
                                 [2, 1, 279], [2, 2, 187]]
    w = r.extract(v, fun="table", wide=True)
    assert w[["count.0", "count.1", "count.2"]].values.tolist() == [[0, 28, 533], [2, 323, 69],
                                                                    [0, 279, 187]]
    x = r.extract(v, fun="table", exact=True)
    np.testing.assert_allclose(x["count"][:2], [25.08499, 528.19615], rtol=1e-6)
    b = r.extract(v, fun="table", bind=True)
    assert "NAME_2" in b.columns and b["count.1"].tolist() == [28, 323, 279]
    m = spat.rast([r, r])
    m.names = ["a", "b"]
    x = m.extract(v[[0, 1]], fun="table")
    assert list(x.columns) == ["ID", "a", "b", "count"] and x["count"].tolist() == [28, 533, 2, 323, 69]


# ── set_values(cells=, layer=) and rast(vals=) ──────────────────────────────

def test_set_values_part():
    r = spat.rast(nrows=3, ncols=3, nlyrs=2, vals=np.arange(1, 19), names=["a", "b"])
    x = r.set_values([100, 200], cells=[0, 1])
    assert x.values()[:3].tolist() == [[100, 100], [200, 200], [3, 12]]
    assert r.values()[0].tolist() == [1, 10]  # not changed
    x = r.set_values(99, cells=[0, 4], layer="b")
    assert x.values()[:, 0].tolist() == list(range(1, 10))
    assert x.values()[:, 1].tolist() == [99, 11, 12, 13, 99, 15, 16, 17, 18]
    x = r.set_values([[-1, -3], [-2, -4]], cells=[0, 1])
    assert x.values()[:2].tolist() == [[-1, -3], [-2, -4]]
    x = r.set_values([np.nan], cells=8, layer=1)
    assert np.isnan(x.values()[8, 1]) and x.values()[8, 0] == 9
    x = r.set_values(np.arange(9), layer=1)
    assert x.values()[:, 1].tolist() == list(range(9)) and x.names == ["a", "b"]
    assert spat.rast(nrows=2, ncols=2).set_values(5, cells=0).values().ravel().tolist()[0] == 5
    # other properties are kept
    f = spat.rast(nrows=2, ncols=2, vals=[1, 2, 2, 2]).set_levels(
        pd.DataFrame({"id": [1, 2], "cov": ["a", "b"]}))
    assert f.set_values(1, cells=3).is_factor == [True]
    for bad in (dict(cells=9), dict(cells=-1), dict(cells=0.5), dict(cells=0, layer=2),
                dict(cells=0, layer="z"), dict(cells=0, layer=[0, 0])):
        with pytest.raises(ValueError):
            r.set_values(1, **bad)
    with pytest.raises(ValueError, match="cannot use"):
        r.set_values([1, 2], cells=[0, 1, 2])


def test_rast_single_value():
    r = spat.rast(nrows=2, ncols=2, nlyrs=2, vals=1)
    assert r.values().tolist() == [[1, 1]] * 4


# ── centroids and rotate of a SpatVector ────────────────────────────────────

def test_centroids_arguments(lux):
    a = pd.DataFrame(lux.centroids().crds(), columns=["x", "y"])
    x = lux[[0, 1, 2]].centroids(correct=True, data_frame=True)
    np.testing.assert_allclose(
        x, [[6.009082, 50.07064], [6.127425, 49.86614], [5.886502, 49.80014]], rtol=1e-6)
    x = lux.centroids(geoms=False)
    assert x.nrow == 1
    np.testing.assert_allclose(x.crds()[0], [6.093842, 49.77488], rtol=1e-6)
    x = lux.project("EPSG:32632").centroids(lonlat=True)
    assert x.is_lonlat
    np.testing.assert_allclose(x.crds(), a, atol=0.001)
    c = spat.vect(["POLYGON ((0 0, 10 0, 10 1, 1 1, 1 9, 10 9, 10 10, 0 10, 0 0))"], crs="EPSG:32632")
    np.testing.assert_allclose(c.centroids().crds(), [[3.714286, 5]], rtol=1e-6)
    np.testing.assert_allclose(c.centroids(correct=True).crds(), [[1, 5]])
    np.testing.assert_allclose(c.centroids(correct=True, inside=True).crds(), [[0.5, 5]])
    np.testing.assert_allclose(c.centroids(inside=True).crds(), [[0.5, 5]])


def test_rotate_normalize():
    v = spat.vect(["POLYGON ((200 0, 210 0, 210 10, 200 10, 200 0))",
                 "POLYGON ((10 0, 20 0, 20 10, 10 10, 10 0))"], crs="EPSG:4326")
    v = v.set_values(pd.DataFrame({"id": [1, 2]}))
    x = v.rotate(0)
    assert x.extent.vector[:2] == [-350, -150]
    x = v.rotate(0, normalize=True)
    assert x.values()["id"].tolist() == [1, 2]
    np.testing.assert_allclose(x[0].extent.vector, [-160, -150, 0, 10])
    np.testing.assert_allclose(x[1].extent.vector, [10, 20, 0, 10])


# ── spat_sample ─────────────────────────────────────────────────────────────

def test_sample_stratified():
    np.random.seed(1)
    r = spat.rast(nrows=20, ncols=20, crs="local", xmin=0, xmax=20, ymin=0, ymax=20,
                vals=np.repeat([1, 2, 3, np.nan], 100), names="z")
    s = r.spat_sample(10, "stratified", cells=True)
    assert s["z"].value_counts().to_dict() == {1: 10, 2: 10, 3: 10}
    assert s["cell"].is_unique
    s = r.spat_sample(10, "stratified", each=False)
    assert len(s) == 10 and set(s["z"].value_counts()) == {3, 4}
    # only the cells with a weight larger than zero
    w = spat.rast(r, vals=np.tile([1, 0, np.nan, 5], 100))
    s = r.spat_sample(20, "stratified", weights=w, cells=True)
    assert s["z"].value_counts().to_dict() == {1: 20, 2: 20, 3: 20}
    assert set(s["cell"] % 4) == {0, 3}
    n = (r.spat_sample(500, "stratified", weights=w, cells=True, replace=True)["cell"] % 4 == 3).mean()
    assert 0.75 < n < 0.9  # 5/6
    s = r.spat_sample(10, "stratified", weights=w, each=False)
    assert len(s) == 10
    with pytest.warns(UserWarning, match="fewer"):
        assert len(r.spat_sample(60, "stratified", weights=w)) == 150
    with pytest.warns(UserWarning, match="fewer"):
        assert len(r.spat_sample(101, "stratified")) == 300
    with pytest.raises(ValueError, match="stratified"):
        r.spat_sample(5, weights=w)
    with pytest.raises(ValueError, match="do not match"):
        r.spat_sample(5, "stratified", weights=w.aggregate(2))
    s = w.spat_sample(100, "weights", cells=True)
    assert set(s["cell"] % 4) == {0, 3} and len(s) == 100


def test_sample_exhaustive():
    np.random.seed(1)
    x = np.full(10000, np.nan)
    x[[5, 77, 9000]] = [1, 2, 3]
    r = spat.rast(nrows=100, ncols=100, vals=x, names="z")
    s = r.spat_sample(3, na_rm=True, exhaustive=True)
    assert sorted(s["z"]) == [1, 2, 3]
    with pytest.warns(UserWarning, match="fewer"):
        assert len(r.spat_sample(4, na_rm=True, exhaustive=True)) == 3
    p = r.spat_sample(2, na_rm=True, as_points=True, cells=True)
    assert p.nrow == 2 and list(p.values().columns) == ["cell", "z"]


def test_sample_large_raster():
    """Rasters for which not all cells are considered"""

    np.random.seed(1)
    r = spat.rast(nrows=5000, ncols=5000)  # no values
    for crs, less in (("EPSG:4326", True), ("local", False)):
        r.crs = crs
        s = r.spat_sample(4000, xy=True, values=False, cells=True)
        assert len(s) == 4000 and s["cell"].is_unique
        # fewer cells near the poles
        n = (s["y"].abs() > 60).mean()
        assert abs(n - (0.134 if less else 0.333)) < 0.04


# ── text(fit=True) ──────────────────────────────────────────────────────────

def test_text_fit():
    plt = pytest.importorskip("matplotlib.pyplot")
    # a narrow part, and a wide part on the right
    v = spat.vect(["POLYGON ((0 4, 60 4, 60 0, 80 0, 80 20, 60 20, 60 5, 0 5, 0 4))",
                 "POLYGON ((0 10, 50 10, 50 20, 0 20, 0 10))"])
    pos = {}
    for fit in (False, True):
        _, ax = plt.subplots()
        ax.set_xlim(0, 80)
        ax.set_ylim(0, 20)
        v.text(["label", "b"], ax=ax, fit=fit)
        pos[fit] = [t.get_position() for t in ax.texts]
        plt.close("all")
    assert pos[True][0][0] > 60
    # this one did fit
    assert pos[True][1] == pos[False][1] == (25, 15)
