"""Methods that cannot be compared with (saved) results from R."""
import os
from datetime import date

import numpy as np
import pandas as pd
import pytest

import spat
from path_utils import inst_ex_file

ELEV, LOGO, LUX = (inst_ex_file(i) for i in ("elev.tif", "logo.tif", "lux.shp"))


def small(vals, nlyrs=1, nrows=2, ncols=2):
    return spat.rast(nrows=nrows, ncols=ncols, nlyrs=nlyrs, xmin=0, xmax=ncols, ymin=0, ymax=nrows,
                   crs="EPSG:32632", vals=vals)


# --- rast and vect -----------------------------------------------------------

def test_rast_from_raster_is_a_template():
    r = spat.rast(LOGO)
    x = spat.rast(r)
    assert not np.any(x.has_values) and x.nlyr == 3 and x.names == r.names
    x = spat.rast(r, nlyrs=1, names="a", vals=np.arange(r.ncell))
    assert (x.nlyr, x.names) == (1, ["a"])
    np.testing.assert_array_equal(x.values()[:, 0], np.arange(r.ncell))
    assert spat.rast(r, extent=spat.ext(0, 1, 0, 1)).extent == spat.ext(0, 1, 0, 1)


def test_vect_arguments():
    v = spat.vect(LUX)
    e = spat.ext(5.9, 6, 49.6, 49.7)
    assert 0 < spat.vect(LUX, extent=e).nrow < 12
    assert spat.vect(LUX, filter=v[0]).nrow < 12
    assert spat.vect(LUX, what="geoms").ncol == 0
    with pytest.raises(TypeError):
        spat.vect(LUX, no_such_argument=1)
    w = spat.vect([v[0:2], v[2:5]])
    assert w.nrow == 5 and w.names == v.names
    p = spat.vect(np.array([[0, 0], [1, 1.0]]), type="points", atts=pd.DataFrame({"a": [1, 2]}))
    assert list(p["a"]) == [1, 2]
    d = v.as_data_frame(geom="WKT")
    w = spat.vect(d, geom="geometry", crs=v.crs)
    np.testing.assert_allclose(w.expanse(), v.expanse(), rtol=1e-4)
    assert w.names == v.names


def test_proxy():
    p = spat.vect(LUX, proxy=True)
    v = spat.vect(LUX)
    assert (p.nrow, p.names, p.geomtype) == (12, v.names, "polygons")
    assert list(p.query(start=2, n=3)["ID_2"]) == list(v["ID_2"][2:5])
    x = p.query(vars=["NAME_2", "POP"], where="POP > 40000")
    assert x.names == ["NAME_2", "POP"] and (x["POP"] > 40000).all()
    assert isinstance(p.query(what="attributes"), pd.DataFrame)
    assert p.query(extent=v[0].extent).nrow < 12
    with pytest.raises(ValueError):
        p.query(vars="nope")


def test_svc():
    v = spat.vect(LUX)
    s = spat.svc({"a": v, "b": v.centroids()})
    assert (len(s), s.names) == (2, ["a", "b"])
    assert s["b"].is_points and s[1:].names == ["b"]
    assert s.extent == v.extent
    s[0] = v[0:2]
    s.add(v.as_lines())
    assert [x.nrow for x in s] == [2, 12, 12]
    assert spat.vect(s[[0, 0]]).nrow == 4
    assert "32632" in s.project("EPSG:32632").crs
    with pytest.raises(IndexError):
        s[5]


# --- models ------------------------------------------------------------------

class Classes:
    classes_ = np.array(["high", "low"])

    def predict(self, d):
        return np.where(d["red"] > 128, "high", "low")


def two_values(model, d):
    return d["red"] * model, d["blue"]


def test_predict():
    r = spat.rast(LOGO)
    p = r.predict(Classes())
    assert list(p.levels()[0].iloc[:, 1]) == ["high", "low"]
    v = r.values()[:, 0]
    np.testing.assert_array_equal(p.values()[:, 0], np.where(v > 128, 0, 1))
    # several outputs, and other processes
    for cores in (1, 2):
        q = r.predict(2, two_values, cores=cores)
        np.testing.assert_array_equal(q.values(), np.column_stack([v * 2, r.values()[:, 2]]))
    assert r.predict(2, two_values, index=[1]).nlyr == 1


def test_predict_missing_values(tmp_path):
    r = spat.rast(ELEV)
    f = str(tmp_path / "p.tif")

    def fun(m, d):
        assert not d.isna().any(axis=None)
        return d["elevation"]

    p = r.predict(None, fun, na_rm=True, filename=f)
    assert p.sources == [f]
    np.testing.assert_allclose(p.values(), r.values())
    with pytest.raises(ValueError, match="does not match"):
        r.predict(None, lambda m, d: d["elevation"][:3])


def test_predict_factors():
    r = small([0, 1, 1, 0]).set_cats(0, pd.DataFrame({"ID": [0, 1], "n": ["a", "b"]}))
    r.names = ["g"]
    seen = {}

    def fun(m, d):
        seen["x"] = d["g"]
        return (d["g"] == "b") * 1

    np.testing.assert_array_equal(r.predict(None, fun).values()[:, 0], [0, 1, 1, 0])
    assert isinstance(seen["x"].dtype, pd.CategoricalDtype)


def test_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier
    r = spat.rast(LOGO)
    d = r.spat_sample(200, "regular")
    y = np.where(d["red"] > 128, "x", "y")
    m = RandomForestClassifier(10, random_state=1).fit(d, y)
    p = r.predict(m)
    assert set(p.levels()[0].iloc[:, 1]) == {"x", "y"}
    q = r.predict(m, lambda m, d: m.predict_proba(d))
    np.testing.assert_allclose(q.sum().values(), 1)


def test_k_means():
    r = small([1, 1.1, 9, np.nan, 5, 5, 20, 20], nlyrs=2)
    v = r.k_means(2, seed=1).values()[:, 0]
    assert v[0] == v[1] != v[2] and np.isnan(v[3])
    assert set(v[:3]) == {0, 1}


# --- values ------------------------------------------------------------------

def test_active_category():
    tab = pd.DataFrame({"ID": [1, 2], "a": ["x", "y"], "b": ["p", "q"]})
    r = small([1, 2, 1, 2]).set_cats(0, tab)
    assert list(r.levels()[0].columns) == ["ID", "a"] and r.active_cat() == 1
    s = r.set_active_cat("b")
    assert list(s.levels()[0].columns) == ["ID", "b"] and s.active_cat() == 2
    d = s.extract([[0.5, 1.5]], factors=True)
    assert d.iloc[0, 1] == "p"


def test_custom_functions_use_each_layer():
    r = spat.rast(LOGO)
    np.testing.assert_allclose(r.focal(3, lambda x: x.max()).values(), r.focal(3, "max").values())
    x = r.focal(3, lambda x: [x.min(), x.max()])
    assert x.nlyr == 6
    np.testing.assert_allclose(x.values()[:, 5], r[[2]].focal(3, "max").values()[:, 0])


def test_unique():
    r = small([1, 1, 2, np.nan, 3, 3, 4, np.nan], nlyrs=2).set_names(["a", "b"])
    np.testing.assert_array_equal(r.unique(), [[1, 3], [2, 4]])
    x = r.unique(as_raster=True)
    np.testing.assert_array_equal(x.values()[:, 0], [0, 0, 1, np.nan])
    assert list(x.levels()[0]["label"]) == ["1.0_3.0", "2.0_4.0"]


def test_equal():
    r = spat.rast(ELEV)
    assert r.identical(r.copy()) and r.all_equal(r + 0)
    x = r.values().copy()
    x[3000] += 1e-3
    y = r.set_values(x)
    assert not r.identical(y) and not r.all_equal(y)
    assert not r.all_equal(r.crop(spat.ext(6, 6.2, 49.6, 49.8)))
    assert not r.set_names(["x"]).all_equal(r)


def test_add_changes_the_object():
    r = small([1, 2, 3, 4])
    r.add(r)
    r.add(r[[0]] * 2)
    assert r.nlyr == 3


def test_cells():
    r = small(range(6), nrows=2, ncols=3)
    np.testing.assert_array_equal(r.cell_from_row_col_combine([0, 1], [0, 2]), [0, 2, 3, 5])
    np.testing.assert_array_equal(r.row_col_combine([0, 2], [1]), [[0, 1], [np.nan, np.nan]])
    np.testing.assert_array_equal(r.row_from_cell([0, 5]), [0, 1])
    np.testing.assert_array_equal(r.col_from_cell([0, 5]), [0, 2])
    np.testing.assert_array_equal(r.x_from_col(), [0.5, 1.5, 2.5])
    np.testing.assert_array_equal(r.y_from_row([0]), [1.5])
    np.testing.assert_array_equal(r.y_from_cell(3), [0.5])
    assert r.size == 6


def test_split_and_levels():
    r = spat.rast(LOGO)
    assert [x.names for x in r.split(["a", "b", "a"])] == [["red", "blue"], ["green"]]
    tab = pd.DataFrame({"ID": [1, 2, 3], "x": ["a", "b", "a"]})
    x = small([1, 2, 3, 3]).set_cats(0, tab).simplify_levels()
    np.testing.assert_array_equal(x.values()[:, 0], [1, 2, 1, 1])
    assert list(x.levels()[0].iloc[:, 1]) == ["a", "b"]


def test_chunk_is_the_same_as_doing_it_at_once():
    r = spat.rast(ELEV)
    x = r.chunk(lambda i: i.focal(5, "mean", na_rm=True), n=40, buffer=2)
    np.testing.assert_allclose(x.values(), r.focal(5, "mean", na_rm=True).values())
    assert x.values().shape == (r.ncell, 1) and x.sources == [""]


def test_k_nearest_clusters_and_match():
    r = small([1, 9, 5, np.nan])
    x = r.best_match([[0], [6], [10]], labels=["a", "b", "c"])
    np.testing.assert_array_equal(x.values()[:, 0], [0, 2, 1, np.nan])
    assert list(x.levels()[0]["label"]) == ["a", "b", "c"]


def test_local_regression_with_a_constant_variable():
    # the second variable is constant; its coefficient is zero
    v = np.arange(9.0)
    r = small(np.concatenate([2 * v + 1, np.ones(9), v]), nlyrs=3, nrows=3, ncols=3)
    b = r.focal_reg(3, na_rm=True).values()
    np.testing.assert_allclose(b[4], [1, 0, 2], atol=1e-9)


def test_colors():
    r = spat.rast(LOGO)
    x = r.set_rgb([0, 1, 2])
    assert x.rgb == [0, 1, 2] and x.has_rgb
    x.rgb = None
    assert x.rgb is None and not x.has_rgb
    c = r.set_rgb().colorize("col")
    assert c.nlyr == 1 and any(c.has_colors) and len(c.coltab()[0]) <= 256
    b = c.colorize("rgb")
    assert np.abs(b.values() - r.values()).mean() < 6


# --- time and metadata -------------------------------------------------------

@pytest.mark.parametrize("value, step, expected, info", [
    (np.array(["2020-01-01", "2021-03-02"], dtype="datetime64[D]"), "", None, "days"),
    (np.array(["1950-01-01", "2021-03-02"], dtype="datetime64[D]"), "", None, "days"),
    (pd.date_range("2020-01-01", periods=2, freq="h"), "", None, "seconds"),
    ([date(2020, 1, 1), date(2021, 1, 1)], "years", [2020, 2021], "years"),
    ([2020, 2021], "years", [2020, 2021], "years"),
    ([3, 4], "months", [3, 4], "months"),
    ([202001, 202007], "yearmonths", [2020, 2020.5], "yearmonths"),
    ([5, 6], "", [5, 6], "raw"),
])
def test_set_time(value, step, expected, info):
    r = small(range(8), nlyrs=2).set_time(value, step)
    assert r.time_info["step"] == info
    if expected is None:
        assert [pd.Timestamp(i).tz_localize(None) for i in r.time] == [pd.Timestamp(i) for i in value]
    else:
        assert r.time == expected


def test_metadata(tmp_path):
    r = small(range(8), nlyrs=2)
    x = r.set_metags({"author": "me", "x": 1}).set_metags({"q": "z"}, layer=1)
    assert len(r.metags()) == 0
    assert dict(zip(x.metags()["name"], x.metags()["value"])) == {"author": "me", "x": "1"}
    assert x.metags(layer=[1]).values.tolist() == [[1, "q", "z"]]
    y = x.write(str(tmp_path / "a.tif"))
    assert "me" in list(y.metags(name="author")["value"])
    assert len(x.set_metags(None).metags()) == 0
    r.units = ["m", "s"]
    r.depth = [1, 2]
    r.depth_name, r.depth_unit = "level", "km"
    assert r.units == ["m", "s"] and list(r.depth) == [1, 2]
    assert (r.depth_name, r.depth_unit) == ("level", "km")
    r.depth = None
    assert r.depth is None
    y = spat.rast([spat.rast(ELEV), spat.rast(ELEV) * 1])
    d = y.source_info()
    assert list(d["sid"]) == [0, 1] and list(d["band"]) == [1, 0]
    y = spat.rast(ELEV)
    y.na_flag = 300
    assert y.values()[~np.isnan(y.values())].min() != 300 and not (y.values() == 300).any()


def test_write_cdf(tmp_path):
    pytest.importorskip("netCDF4")
    r = spat.rast(ELEV)
    f = str(tmp_path / "a.nc")
    x = r.write_cdf(f, "alt", "altitude", "m", atts={"author": "me"}, prec="short")
    np.testing.assert_allclose(x.values(), r.values())
    assert x.varnames == ["alt"] and x.units == ["m"] and x.longnames == ["altitude"]
    assert spat.same_crs(x, r) and x.compare_geom(r)
    with pytest.raises(FileExistsError):
        r.write_cdf(f)
    # time
    s = spat.rast([r, r * 2, r * 3])
    s.time = np.array(["2020-01-01", "2020-01-02", "2020-01-09"], dtype="datetime64[D]")
    x = s.write_cdf(f, "alt", overwrite=True, compression=5)
    assert x.time == s.time
    np.testing.assert_allclose(x.values(), s.values())
    # variables
    x = spat.sds([s, r])
    x.names, x.units = ["a", "b"], ["m", "km"]
    y = x.write_cdf(f, overwrite=True)
    assert (y.names, y.units, y.nlyr) == (["a", "b"], ["m", "km"], [3, 1])
    np.testing.assert_allclose(y["b"].values(), r.values())
    # categories
    c = small([1, 2, 1, 2]).set_cats(0, pd.DataFrame({"ID": [1, 2], "n": ["a", "b"]}))
    y = c.write_cdf(f, "k", overwrite=True, prec="byte")
    np.testing.assert_array_equal(y.values(), c.values())
    # time and depth
    q = small(range(16), nlyrs=4)
    q.time = np.array(["2020-01-01", "2020-01-02"] * 2, dtype="datetime64[D]")
    q.depth = [1, 1, 5, 5]
    y = q.write_cdf(f, "q", overwrite=True)
    np.testing.assert_array_equal(y.values(), q.values())


# --- collections -------------------------------------------------------------

def test_sds():
    a = small(range(8), nlyrs=2)
    s = spat.sds([a, a * 10])
    np.testing.assert_array_equal(s.app("sum").values(), (a * 11).values())
    np.testing.assert_array_equal(s.lapp(lambda x, y: y - x).values(), (a * 9).values())
    assert s.as_array().shape == (2, 2, 2, 2)
    t = s.sapp(lambda x: x + 1)
    np.testing.assert_array_equal(t[1].values(), (a * 10 + 1).values())
    s.time = [2001, 2002]
    assert s.time == [[2001, 2002]] * 2
    s.units, s.longnames = "m", ["x", "y"]
    assert s.units == ["m", "m"] and s.longnames == ["x", "y"]
    assert s.set_metags("a=b").metags() == {"a": "b"} and s.metags() == {}
    s.add(a)
    assert len(s) == 3


def test_impose_and_vrt(tmp_path):
    r = spat.rast(ELEV)
    parts = [r.crop(spat.ext(5.7, 6.1, 49.4, 50.2)), r.crop(spat.ext(6.1, 6.6, 49.4, 50.2))]
    x = spat.sprc(parts).impose(r)
    assert x.nlyr == 2 and x.compare_geom(r)
    files = [str(tmp_path / f"{i}.tif") for i in range(2)]
    files = [p.write(f).sources[0] for p, f in zip(parts, files)]
    v = spat.vrt(files, str(tmp_path / "x.vrt"), set_names=True)
    np.testing.assert_allclose(v.values(), r.values())
    assert v.names == ["elevation"]
    assert sorted(os.path.basename(i) for i in spat.vrt_tiles(v)) == ["0.tif", "1.tif"]
    np.testing.assert_allclose(spat.sprc(files).vrt().values(), r.values())


# --- vector data -------------------------------------------------------------

def test_sample():
    v = spat.vect(LUX)
    s = v.spat_sample(20, seed=1)
    np.testing.assert_array_equal(s.crds(), v.spat_sample(20, seed=1).crds())
    s = v.spat_sample([2] * 12)
    assert s.nrow == 24 and s.is_points
    s = v.spat_sample(5, strata="NAME_1")
    assert s.nrow == 15 and s.geomtype == "points"
    p = v.centroids()
    q = p.agitate(500)
    assert (np.diag(p.distance(q)) <= 501).all() and list(q["ID_2"]) == list(p["ID_2"])


def test_select():
    v = spat.vect(LUX)
    w = spat.vect([v, v[0:3]])
    assert w.unique().nrow == 12 and w.unique(atts=False).nrow == 12
    x = v.set_values(pd.DataFrame({"a": [1.0, np.nan] * 6, "b": ["x"] * 12}))
    assert x.na_omit("a").nrow == 6 and x.na_omit("").nrow == 6 and x.na_omit().nrow == 12
    assert len(v.empty_geoms()) == 0 and not v.is_na().any()
    assert [i.nrow for i in v.split(["NAME_1", "ID_2"])] == [1] * 12
    assert v.width().shape == (12,) and v.width(as_lines=True).is_lines


def test_nearest_ids_start_at_zero():
    p = spat.vect(np.array([[0, 0], [1, 0], [5, 0.0]]), type="points", crs="EPSG:32632")
    n = p.nearest()
    assert list(n["to_id"]) == [1, 0, 1] and list(n["distance"]) == [1, 1, 4]
    q = spat.vect(np.array([[4, 0], [0, 2.0]]), type="points", crs="EPSG:32632")
    n = p.nearest(q)
    assert list(n["to_id"]) == [1, 1, 0] and list(n["from_id"]) == [0, 1, 2]
    assert p.nearest(q, lines=True).is_lines
    v = spat.vect(LUX)
    n = v[0:3].nearest(v[8:12], centroids=False)
    d = v[0:3].distance(v[8:12])
    np.testing.assert_array_equal(n["to_id"], d.argmin(axis=1))
    np.testing.assert_allclose(n["distance"], d.min(axis=1), rtol=0.01)


def test_zonal_vector():
    v = spat.vect(LUX)
    z = v.aggregate("ID_1")
    p = v.centroids(inside=True)
    d = p.zonal(z, "sum")
    e = v.values().groupby("ID_1")["POP"].sum()
    np.testing.assert_allclose(d["POP"], e)
    x = v.zonal(z, weighted=True, as_polygons=True)
    assert x.nrow == 3 and any("POP" in i for i in x.names)


def test_zonal_two_groups():
    x = small([1, 2, 3, 4])
    z = spat.rast([small([1, 1, 2, 2]), small([1, 2, 1, 1])]).set_names(["a", "b"])
    d = x.zonal(z, "sum", wide=False)
    np.testing.assert_array_equal(d[["a", "b", "value"]], [[1, 1, 1], [1, 2, 2], [2, 1, 7]])
    assert x.zonal(z, "sum").shape == (2, 3)


def test_graticule():
    g = spat.graticule(60, 45, "ESRI:54030")
    assert g.nrow == 12 and list(g["h"]) == [False] * 7 + [True] * 5
    assert "54030" in g.crs or "Robinson" in g.crs


def test_network(tmp_path):
    xy = np.array([[0, 0], [1, 0], [2, 0], [9, 9]])
    n = spat.netw(xy, edges=[[0, 1], [1, 2]], crs="EPSG:32632", weights=[5, 7])
    assert (n.net_nnodes, n.net_nedges, n.net_directed) == (4, 2, False)
    p = n.shortest_path(0, [1, 2])
    assert list(p["distance"]) == [5, 12] and list(p["to"]) == [1, 2]
    n.net_weights = [1, 1]
    assert list(n.shortest_path(0, 2)["distance"]) == [2]
    with pytest.raises(IndexError):
        n.shortest_path(0, 4)
    f = str(tmp_path / "net")
    if "GNMFile" in list(spat.gdal_drivers()["name"]):
        m = spat.netw(spat.vect(LUX).as_lines())
        m.write_network(f)
        assert spat.netw(f).net_nedges == m.net_nedges


def test_networkx():
    nx = pytest.importorskip("networkx")
    g = nx.Graph()
    for i in range(3):
        g.add_node(f"n{i}", x=i, y=0)
    g.add_edge("n0", "n1", weight=2)
    g.add_edge("n1", "n2", weight=3)
    assert list(spat.netw(g).shortest_path(0, 2)["distance"]) == [5]


# --- options and libraries ---------------------------------------------------

def test_options(tmp_path):
    old = spat.options()
    try:
        assert os.path.isdir(old["tempdir"]) and old["memfrac"] == 0.5
        spat.options(tempdir=str(tmp_path), todisk=True)
        x = spat.rast(ELEV).aggregate(2)
        assert os.path.dirname(os.path.abspath(x.sources[0])) == os.path.abspath(str(tmp_path))
        assert len(spat.tmp_files()) == 1
        with pytest.raises(ValueError):
            spat.options(nope=1)
        with pytest.raises(ValueError):
            spat.options(tempdir="/no/such/dir")
    finally:
        spat.options(tempdir=old["tempdir"], todisk=False)
    assert spat.rast(ELEV).aggregate(2).sources == [""]


def test_libraries():
    v = spat.lib_version()
    assert set(v) == {"gdal", "proj", "geos"} and spat.lib_version("gdal") == v["gdal"]
    d = spat.gdal_drivers()
    assert d.loc[d["name"] == "GTiff", "raster"].item()
    spat.set_gdal_config("SPAT_TEST", "x")
    assert spat.get_gdal_config("SPAT_TEST") == "x"
    spat.set_gdal_config("SPAT_TEST=")
    assert spat.get_gdal_config("SPAT_TEST") == ""
    size = spat.gdal_cache()
    assert spat.gdal_cache(64) == 64
    spat.gdal_cache(size)
    spat.clear_vsi_cache()
    assert spat.free_ram() > 0 and isinstance(spat.proj_paths(), list)
    assert spat.proj_network() in (True, False)
    assert spat.same_crs("EPSG:4326", spat.vect(LUX)) and not spat.same_crs("EPSG:4326", "EPSG:32632")
    assert any("elev.tif" in i for i in spat.describe(ELEV))
    with pytest.raises(RuntimeError):
        spat.describe("no_such_file.tif")
    assert spat.vector_layers(LUX) == ["lux"]


# --- maps --------------------------------------------------------------------

def test_map_elements():
    plt = pytest.importorskip("matplotlib.pyplot")
    r = spat.rast(ELEV)
    ax = r.plot()
    lim = ax.get_xlim(), ax.get_ylim()
    spat.sbar(ax=ax)
    spat.sbar(20, "bottom", type="bar", divs=4, below="km", ax=ax)
    spat.north(ax=ax)
    spat.halo(6.1, 49.8, "text", ax=ax)
    assert (ax.get_xlim(), ax.get_ylim()) == lim
    with pytest.raises(ValueError):
        spat.sbar(xy="nowhere", ax=ax)
    plt.close("all")


def test_colors_of_vector_data():
    plt = pytest.importorskip("matplotlib.pyplot")
    from matplotlib.colors import to_hex
    v = spat.vect(LUX)
    ax = v.plot("NAME_1")
    assert len({to_hex(p.get_facecolor()) for p in ax.patches}) == 3
    with pytest.raises(ValueError):
        v.plot("no such name")
    ax = v.centroids().plot(col="red")
    assert to_hex(ax.collections[0].get_facecolor()[0]) == "#ff0000"
    plt.close("all")
