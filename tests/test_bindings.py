"""
Functions that depend on C++ methods that used to be missing or misnamed.

Reference values are from R terra unless noted otherwise. The Python API uses
0-based cell and layer numbers.
"""
import numpy as np
import pytest

import tappa as pt
from path_utils import skip_if_missing_inst_ex

nan = np.nan


@pytest.fixture
def elev():
    return pt.rast(skip_if_missing_inst_ex("elev.tif"))


@pytest.fixture
def logo():
    return pt.rast(skip_if_missing_inst_ex("logo.tif"))


@pytest.fixture
def lux():
    return pt.vect(skip_if_missing_inst_ex("lux.shp"))


def layer_sums(r):
    return np.nansum(pt.values(r), axis=0)


def small(vals, nlyrs=1):
    return pt.rast(nrows=2, ncols=3, nlyrs=nlyrs, vals=vals)


# --- operators ---------------------------------------------------------------

def test_power_and_floor_division():
    a = np.array([-7.0, -1.0, 2.0, 7.0])
    r = pt.rast(nrows=1, ncols=4, vals=a)
    for got, expected in [
        (r ** 2, a ** 2), (2 ** r, 2 ** a), (r // 3, a // 3), (20 // r, 20 // a),
        (r ** r, a ** a), (r // r, a // a),
    ]:
        np.testing.assert_allclose(pt.values(got).ravel(), expected)


def test_operators_with_array():
    r = pt.rast(nrows=1, ncols=4, vals=[-7, -1, 2, 7])
    m = np.array([[3.0]])
    np.testing.assert_allclose(pt.values(r // m).ravel(), [-3, -1, 0, 2])
    np.testing.assert_allclose(pt.values(r ** m).ravel(), [-343, -1, 8, 343])


# --- extract -----------------------------------------------------------------

def test_extract_fun(elev, lux):
    e = pt.extract(elev, lux, fun="mean", touches=True, na_rm=True)
    assert e.shape == (12, 2)
    np.testing.assert_allclose(
        e["elevation"][:3], [465.7199341, 339.6349892, 377.3288973])


def test_extract_custom_fun(elev, lux):
    e = pt.extract(elev, lux, fun=lambda z: z.max() - z.min(), touches=True, na_rm=True)
    np.testing.assert_array_equal(e["elevation"][:3], [212, 319, 261])


def test_extract_fun_weights(elev, lux):
    e = pt.extract(elev, lux, fun="mean", weights=True, na_rm=True)
    np.testing.assert_allclose(
        e["elevation"][:3], [467.3933629, 334.6551309, 377.2110599])
    with pytest.raises(ValueError):
        pt.extract(elev, lux, fun="median", weights=True)


def test_extract_fun_multilayer_bind(logo):
    p = pt.as_polygons(pt.ext(10, 30, 10, 30), crs=logo.get_crs("wkt"))
    e = pt.extract(logo, p, fun="mean", ID=False, touches=False)
    expected = pt.values(pt.crop(logo, pt.ext(10, 30, 10, 30))).mean(axis=0)
    np.testing.assert_allclose(e.to_numpy()[0], expected)


def test_extract_xy(elev):
    e = pt.extract_xy(elev, [[6.0, 49.9], [6.1, 49.8]])
    np.testing.assert_array_equal(e["elevation"], [432, 237])


# --- cells -------------------------------------------------------------------

def test_cells_extent(elev):
    k = pt.cells(elev, pt.ext(6, 6.2, 49.6, 49.8))
    assert (len(k), k.min(), k.max()) == (576, 4496, 6704)


def test_cells_polygons(elev, lux):
    k = pt.cells(elev, lux)
    assert k.shape == (4606, 2)
    np.testing.assert_array_equal(k[[0, -1]], [[0, 128], [11, 5750]])
    assert k[:, 1].sum() == 21839510
    w = pt.cells(elev, lux, weights=True)
    assert w.shape == (5364, 3)
    assert w[:, 2].sum() == pytest.approx(4610.108945)


def test_xy_and_rowcol_from_multiple_cells():
    r = pt.rast(nrows=3, ncols=4, xmin=0, xmax=4, ymin=0, ymax=3)
    np.testing.assert_array_equal(
        pt.xy_from_cell(r, [0, 1, 5]), [[0.5, 2.5], [1.5, 2.5], [1.5, 1.5]])
    np.testing.assert_array_equal(
        pt.row_col_from_cell(r, [0, 1, 5]), [[0, 0], [0, 1], [1, 1]])


# --- tapp, rapp, xapp --------------------------------------------------------

@pytest.mark.parametrize("fun", ["sum", lambda z: z.sum()])
def test_tapp(logo, fun):
    a = pt.tapp(logo, [1, 2, 1], fun)
    assert a.names == ["X1", "X2"]
    np.testing.assert_array_equal(layer_sums(a), [2917075, 1441474])


def test_tapp_time_index_needs_time(logo):
    with pytest.raises(ValueError):
        pt.tapp(logo, "years", "sum")


@pytest.mark.parametrize("fun", ["sum", lambda z: z.sum()])
def test_rapp(fun):
    r = small(np.arange(1, 25), 4)
    first = small([0, 1, 2, 3, nan, 1])
    last = small([1, 1, 1, 3, 0, 2])

    def rapp(*args, **kw):
        return pt.values(pt.rapp(r, *args, fun, **kw)).ravel()

    np.testing.assert_array_equal(rapp(first, 3), [40, 42, 36, 22, nan, 54])
    np.testing.assert_array_equal(rapp(1, last), [7, 8, 9, 48, nan, 30])
    np.testing.assert_array_equal(rapp(first, last), [8, 8, nan, 22, nan, 30])
    np.testing.assert_array_equal(
        rapp(first, last, circular=True), [8, 8, 48, 22, nan, 30])


def test_rapp_needs_a_raster(logo):
    with pytest.raises(ValueError):
        pt.rapp(logo, 0, 1, "sum")


def test_xapp(logo):
    v = pt.values(logo)
    a = pt.xapp(logo, logo, lambda x, y: [x.sum(), y.max()])
    np.testing.assert_array_equal(
        pt.values(a), np.column_stack([v.sum(axis=1), v.max(axis=1)]))


def test_app_custom_fun_writes_file(logo, tmp_path):
    f = str(tmp_path / "app.tif")
    a = pt.app(logo, lambda z: z.sum(), filename=f)
    assert pt.sources(a) == [f]
    np.testing.assert_array_equal(
        pt.values(a)[:, 0], pt.values(logo).sum(axis=1))


# --- other raster methods ----------------------------------------------------

@pytest.mark.parametrize("fun", ["mean", lambda z: z.mean()])
def test_focal3D(logo, fun):
    a = pt.focal3D(logo, [3, 3, 3], fun, na_rm=True)
    assert (a.nrow(), a.ncol(), a.nlyr()) == (77, 101, 1)
    assert layer_sums(a)[0] == pytest.approx(1451884.852)


def test_focal3D_rectangular_window(logo):
    a = pt.focal3D(logo, [1, 3, 5], "sd", na_rm=True)
    np.testing.assert_allclose(
        layer_sums(a), [222952.7681, 221431.9664, 217895.0054])


def test_aggregate_custom_fun(elev):
    a = pt.aggregate(elev, 7, lambda z: z.max() - z.min(), na_rm=True)
    assert (a.nrow(), a.ncol()) == (13, 14)
    assert layer_sums(a)[0] == 13961
    assert a.xres() == pytest.approx(7 * elev.xres())


def test_clamp_ts(logo):
    np.testing.assert_array_equal(
        layer_sums(pt.clamp_ts(logo, True, False)), [1398757, 1422174, 1499441])


def test_blocks(elev):
    b = pt.blocks(elev)
    assert b["n"] == len(b["row"]) == len(b["nrows"])
    assert b["row"][0] == 0
    assert sum(b["nrows"]) == elev.nrow()


def test_crds(elev):
    xy = pt.crds(elev)
    assert xy.shape == (4608, 2)
    np.testing.assert_allclose(xy[0], [6.004166667, 50.17916667])


def test_as_factor(logo):
    assert pt.is_factor(pt.as_factor(logo)) == [True] * 3


# --- vector ------------------------------------------------------------------

def test_raster_and_extent_relations(elev, lux):
    p = pt.as_polygons(elev, extent=True)
    np.testing.assert_allclose(pt.ext(p).vector, pt.ext(elev).vector)
    assert pt.is_related(lux, elev, "intersects").all()
    assert pt.is_related(lux, pt.ext(elev), "intersects").all()


def test_nodes(lux):
    assert pt.make_nodes(pt.as_lines(lux)).nrow() == 12
    n = len(pt.geom(lux))
    m = len(pt.geom(pt.thin_nodes(lux, 1000, make_valid_after=False)))
    k = len(pt.geom(pt.thin_nodes(lux, 1, make_valid_after=False, unit="km")))
    assert 0 < m < n
    assert m == k


def test_shared_paths(lux):
    d = pt.values(pt.shared_paths(lux))
    assert len(d) == 23
    np.testing.assert_array_equal(d.iloc[:3], [[0, 1], [0, 3], [0, 4]])
    d = pt.values(pt.shared_paths(lux[0:3], lux[3:6]))
    np.testing.assert_array_equal(
        d, [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 1]])


def test_voronoi_from_polygons(lux):
    assert pt.voronoi(lux[0:2]).nrow() > 2


def test_as_lines_na_rm(elev):
    assert pt.as_lines(elev, na_rm=True).nrow() == 4608
