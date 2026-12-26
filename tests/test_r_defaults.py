"""
Default arguments, method calls and coordinate order.

Reference values are from R terra 1.9-68, called with default arguments.
"""
import numpy as np
import pytest

import tappa as pt
from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def elev():
    return pt.rast(skip_if_missing_inst_ex("elev.tif"))


@pytest.fixture
def logo():
    return pt.rast(skip_if_missing_inst_ex("logo.tif"))


@pytest.fixture
def lux():
    return pt.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def zones(elev, lux):
    return pt.rasterize(lux, elev, "ID_1")


def summ(r):
    """number of NAs and sum of the values"""
    v = pt.values(r)
    return [np.isnan(v).sum(), np.nansum(v)]


# --- defaults ----------------------------------------------------------------

def test_extract_defaults(elev, lux):
    e = pt.extract(elev, lux)
    assert e.shape == (4606, 2)
    assert (e["ID"].min(), e["ID"].max()) == (0, 11)
    # na_rm=False: polygons that include NA cells
    m = pt.extract(elev, lux, fun="mean")["elevation"]
    a = pt.extract(elev, lux, fun="mean", na_rm=True)["elevation"]
    has_na = e.groupby("ID")["elevation"].apply(lambda z: z.isna().any())
    np.testing.assert_array_equal(np.isnan(m), has_na)
    assert not a.isna().any()
    # touches=True for lines
    ln = pt.as_lines(lux)
    assert len(pt.extract(elev, ln)) == len(pt.extract(elev, ln, touches=True))


def test_extract_ids_are_zero_based(elev, lux):
    pts = pt.centroids(lux)
    for e in (pt.extract(elev, pts), pt.extract(elev, lux, fun="mean")):
        np.testing.assert_array_equal(e["ID"], np.arange(12))
    np.testing.assert_array_equal(pt.extract(lux, pts)["id.y"], np.arange(12))


def test_focal_defaults(elev):
    a = pt.focal(elev)
    b = pt.focal(elev, 3, "sum", na_rm=False, na_policy="all")
    np.testing.assert_array_equal(pt.values(a), pt.values(b))
    assert summ(a)[0] == 4377


def test_aggregate_and_zonal_defaults(elev, zones):
    a = pt.aggregate(elev)
    b = pt.aggregate(elev, 2, "mean", na_rm=False)
    np.testing.assert_array_equal(pt.values(a), pt.values(b))
    r = pt.ifel(elev > 500, float("nan"), elev)
    assert pt.zonal(r, zones)["elevation"].isna().any()
    assert not pt.zonal(r, zones, na_rm=True)["elevation"].isna().any()


def test_thresh_default_is_otsu(elev):
    assert pt.thresh(elev, as_raster=False) == pt.thresh(
        elev, method="otsu", as_raster=False)


def test_as_data_frame_na_rm(elev, zones):
    r = pt.rast([pt.ifel(elev > 500, float("nan"), elev), elev])
    v = np.isnan(pt.values(r))
    assert len(pt.as_data_frame(r)) == (~v.all(axis=1)).sum()
    assert len(pt.as_data_frame(r, na_rm=True)) == (~v.any(axis=1)).sum()
    assert len(pt.as_data_frame(r, na_rm=False)) == elev.ncell()


def test_warp_method_for_categories(elev, zones):
    f = pt.as_factor(zones)
    t = pt.rast(pt.ext(elev), nrows=40, ncols=40, crs=elev.get_crs("wkt"))
    for x in (pt.resample(f, t), pt.project(f, "EPSG:32632")):
        v = pt.values(x)
        assert set(v[~np.isnan(v)]) == {1, 2, 3}


def test_write_selects_datatype(elev, tmp_path):
    def dtype(r, **kw):
        x = pt.write(r, str(tmp_path / "x.tif"), overwrite=True, **kw)
        return x.dataType if not callable(x.dataType) else x.dataType()

    assert dtype(elev) == ["INT2S"]
    assert dtype(elev > 300) == ["INT1U"]
    assert dtype(elev / 3) == ["FLT4S"]
    assert dtype(elev, datatype="FLT8S") == ["FLT8S"]


# --- order of coordinates ----------------------------------------------------

@pytest.fixture
def grid():
    return pt.rast(nrows=3, ncols=4, xmin=0, xmax=4, ymin=0, ymax=3, crs="local")


@pytest.fixture
def pts():
    xy = np.array([[0.5, 2.5], [1.5, 1.5], [3.5, 0.5]])
    v = pt.vect(xy, type="points", crs="local")
    v["a"] = [1.0, 2.0, 3.0]
    return v


def test_rasterize_points(grid, pts):
    nan = np.nan
    np.testing.assert_array_equal(
        pt.as_matrix(pt.rasterize(pts, grid, "a")),
        [[1, nan, nan, nan], [nan, 2, nan, nan], [nan, nan, nan, 3]])


def test_cells_points(grid, pts, elev, lux):
    np.testing.assert_array_equal(pt.cells(grid, pts), [[0, 0], [1, 5], [2, 11]])
    k = pt.cells(elev, pt.centroids(lux), method="bilinear")
    assert k.shape == (12, 9)
    np.testing.assert_allclose(k[:, 5:].sum(axis=1), 1)


def test_cells_pairs():
    r = pt.rast(nrows=2, ncols=3, vals=[1, 2, 3, 2, 1, 5])
    np.testing.assert_array_equal(
        pt.cells(r, [2, 5], pairs=True)[0], [[1, 2], [3, 2], [5, 5]])


def test_sample_extent():
    for m in ("random", "regular"):
        s = pt.spat_sample(pt.ext(0, 1, 100, 101), 9, method=m, lonlat=False)
        assert ((s[:, 0] >= 0) & (s[:, 0] <= 1)).all()
        assert ((s[:, 1] >= 100) & (s[:, 1] <= 101)).all()


def test_grid_sample_vector(grid, pts):
    v = pt.vect(np.array([[0.2, 0.2], [0.3, 0.3], [3.5, 2.5]]), type="points", crs="local")
    assert len(pt.grid_sample(v, grid)) == 2


# --- methods -----------------------------------------------------------------

@pytest.mark.parametrize("name, args, kwargs", [
    ("clamp", (200, 300), {}),
    ("terrain", (), {}),
    ("terrain", ("aspect",), {"unit": "radians"}),
    ("trim", (), {}),
    ("flip", ("horizontal",), {}),
    ("shift", (1, 2), {}),
    ("boundaries", (), {}),
    ("patches", (), {}),
    ("stretch", (), {}),
    ("focal", (), {}),
    ("aggregate", (), {}),
    ("crop", (pt.ext(6, 6.2, 49.6, 49.8),), {}),
])
def test_raster_methods(elev, name, args, kwargs):
    a = getattr(elev, name)(*args, **kwargs)
    b = getattr(pt, name)(elev, *args, **kwargs)
    np.testing.assert_array_equal(pt.values(a), pt.values(b))
    assert pt.ext(a) == pt.ext(b)


def test_more_raster_methods(elev, logo, lux):
    t = pt.rast(pt.ext(elev), nrows=10, ncols=10, crs=elev.get_crs("wkt"))
    np.testing.assert_array_equal(
        pt.values(elev.resample(t, "near")), pt.values(pt.resample(elev, t, "near")))
    assert elev.asPolygons().type() == "polygons"
    assert elev.asPoints().nrow() == elev.crds().shape[0] == 4608
    assert elev.asLines().type() == "lines"
    np.testing.assert_array_equal(elev.xyFromCell([0, 9]), pt.xy_from_cell(elev, [0, 9]))
    np.testing.assert_array_equal(elev.cellFromXY([[6, 49.9]]), pt.cell_from_xy(elev, 6, 49.9))
    np.testing.assert_array_equal(elev.values(na_rm=True), pt.values(elev, na_rm=True))
    assert elev.focalValues(3, row=45).shape == (95, 9)
    assert summ(elev.rasterize(lux)) == [3944, 4606]
    x = logo.setTime(np.array(["2020-01-01"] * 3, dtype="datetime64[D]"), "days")
    assert x.has_time()


def test_vector_methods(lux):
    assert lux.hull().nrow() == 1
    assert lux.voronoi().type() == "polygons"
    assert lux.delaunay().type() == "polygons"
    assert lux.thinNodes(1000).nrow() == 12
    assert np.asarray(lux.is_related(lux, "touches")).all()


def test_low_level_calls_still_work(elev):
    opt = pt.SpatOptions()
    np.testing.assert_array_equal(
        pt.values(elev.flip(True, opt)), pt.values(pt.flip(elev)))
    r = pt.rast(nrows=1, ncols=2)
    assert r.setValues([1.0, 2.0], opt) is True
    np.testing.assert_array_equal(pt.values(r).ravel(), [1, 2])


# --- functions that always failed --------------------------------------------

def test_stretch(elev, logo):
    np.testing.assert_allclose(summ(pt.stretch(elev)), [3942, 600070.899], rtol=1e-6)
    s = np.nansum(pt.values(pt.stretch(logo, minq=0.1, maxq=0.9)), axis=0)
    np.testing.assert_allclose(s, [1238758.12, 1260394.56, 1331826.54], rtol=1e-6)


def test_subst_and_init_single_value(zones):
    assert summ(pt.subst(zones, 1, 5)) == [3944, 16952]
    assert (pt.values(pt.init(zones, 3)) == 3).all()


def test_ext_align_raster(elev):
    e = pt.ext_align(pt.ext(5.901, 6.201, 49.601, 49.901), elev)
    np.testing.assert_allclose(e.vector, [5.9, 6.2, 49.6, 49.9])


def test_spin_and_rotate(lux):
    np.testing.assert_allclose(
        pt.ext(pt.spin(lux, 20)).vector,
        [5.68701677, 6.50106273, 49.43662, 50.18646599])
    np.testing.assert_allclose(
        pt.ext(pt.rotate(lux)).vector,
        [-354.2558598, -353.4717479, 49.4478073, 50.1816216])
    np.testing.assert_allclose(
        pt.ext(pt.rotate(lux, longitude=6, split=False)).vector,
        [-353.99981642, 5.99978209, 49.44780731, 50.18162155])
    with pytest.raises(NotImplementedError):
        pt.rotate(lux, longitude=6)


def test_global_weights(elev):
    a = pt.global_(elev, "mean", weights=elev, na_rm=True)
    b = pt.global_(elev, "sum", weights=elev, na_rm=True)
    assert a.iloc[0, 0] == pytest.approx(366.80628)
    assert b.iloc[0, 0] == pytest.approx(588773599)


def test_ifel():
    nan = np.nan
    r = pt.rast(nrows=1, ncols=4, vals=[-2, 0, 5, nan])
    a = pt.rast(nrows=1, ncols=4, vals=[1, 2, 3, 4])

    def ifel(yes, no):
        return pt.values(pt.ifel(r, yes, no)).ravel()

    np.testing.assert_array_equal(ifel(10, 20), [10, 20, 10, nan])
    np.testing.assert_array_equal(ifel(a, 20), [1, 20, 3, nan])
    np.testing.assert_array_equal(ifel(10, a), [10, 2, 10, nan])
    np.testing.assert_array_equal(ifel(a, a * 100), [1, 200, 3, nan])
    np.testing.assert_array_equal(ifel(nan, a), [nan, 2, nan, nan])
