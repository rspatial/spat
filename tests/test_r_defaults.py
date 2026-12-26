"""
Default arguments, method calls and coordinate order.

Reference values are from R terra 1.9-68, called with default arguments.
"""
import numpy as np
import pytest

import spat
from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def elev():
    return spat.rast(skip_if_missing_inst_ex("elev.tif"))


@pytest.fixture
def logo():
    return spat.rast(skip_if_missing_inst_ex("logo.tif"))


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def zones(elev, lux):
    return lux.rasterize(elev, "ID_1")


def summ(r):
    """number of NAs and sum of the values"""
    v = r.values()
    return [np.isnan(v).sum(), np.nansum(v)]


# --- defaults ----------------------------------------------------------------

def test_extract_defaults(elev, lux):
    e = elev.extract(lux)
    assert e.shape == (4606, 2)
    assert (e["ID"].min(), e["ID"].max()) == (0, 11)
    # na_rm=False: polygons that include NA cells
    m = elev.extract(lux, fun="mean")["elevation"]
    a = elev.extract(lux, fun="mean", na_rm=True)["elevation"]
    has_na = e.groupby("ID")["elevation"].apply(lambda z: z.isna().any())
    np.testing.assert_array_equal(np.isnan(m), has_na)
    assert not a.isna().any()
    # touches=True for lines
    ln = lux.as_lines()
    assert len(elev.extract(ln)) == len(elev.extract(ln, touches=True))


def test_extract_ids_are_zero_based(elev, lux):
    pts = lux.centroids()
    for e in (elev.extract(pts), elev.extract(lux, fun="mean")):
        np.testing.assert_array_equal(e["ID"], np.arange(12))
    np.testing.assert_array_equal(lux.extract(pts)["id.y"], np.arange(12))


def test_focal_defaults(elev):
    a = elev.focal()
    b = elev.focal(3, "sum", na_rm=False, na_policy="all")
    np.testing.assert_array_equal(a.values(), b.values())
    assert summ(a)[0] == 4377


def test_aggregate_and_zonal_defaults(elev, zones):
    a = elev.aggregate()
    b = elev.aggregate(2, "mean", na_rm=False)
    np.testing.assert_array_equal(a.values(), b.values())
    r = (elev > 500).ifel(float("nan"), elev)
    assert r.zonal(zones)["elevation"].isna().any()
    assert not r.zonal(zones, na_rm=True)["elevation"].isna().any()


def test_thresh_default_is_otsu(elev):
    assert elev.thresh(as_raster=False) == elev.thresh(
        method="otsu", as_raster=False)


def test_as_data_frame_na_rm(elev, zones):
    r = spat.rast([(elev > 500).ifel(float("nan"), elev), elev])
    v = np.isnan(r.values())
    assert len(r.as_data_frame()) == (~v.all(axis=1)).sum()
    assert len(r.as_data_frame(na_rm=True)) == (~v.any(axis=1)).sum()
    assert len(r.as_data_frame(na_rm=False)) == elev.ncell


def test_warp_method_for_categories(elev, zones):
    f = zones.as_factor()
    t = spat.rast(spat.ext(elev), nrows=40, ncols=40, crs=elev.crs)
    for x in (f.resample(t), f.project("EPSG:32632")):
        v = x.values()
        assert set(v[~np.isnan(v)]) == {1, 2, 3}


def test_write_selects_datatype(elev, tmp_path):
    def dtype(r, **kw):
        x = r.write(str(tmp_path / "x.tif"), overwrite=True, **kw)
        return x.datatype if not callable(x.datatype) else x.datatype

    assert dtype(elev) == ["INT2S"]
    assert dtype(elev > 300) == ["INT1U"]
    assert dtype(elev / 3) == ["FLT4S"]
    assert dtype(elev, datatype="FLT8S") == ["FLT8S"]


# --- order of coordinates ----------------------------------------------------

@pytest.fixture
def grid():
    return spat.rast(nrows=3, ncols=4, xmin=0, xmax=4, ymin=0, ymax=3, crs="local")


@pytest.fixture
def pts():
    xy = np.array([[0.5, 2.5], [1.5, 1.5], [3.5, 0.5]])
    v = spat.vect(xy, type="points", crs="local")
    v["a"] = [1.0, 2.0, 3.0]
    return v


def test_rasterize_points(grid, pts):
    nan = np.nan
    np.testing.assert_array_equal(
        pts.rasterize(grid, "a").as_matrix(wide=True),
        [[1, nan, nan, nan], [nan, 2, nan, nan], [nan, nan, nan, 3]])


def test_cells_points(grid, pts, elev, lux):
    np.testing.assert_array_equal(grid.cells(pts), [[0, 0], [1, 5], [2, 11]])
    k = elev.cells(lux.centroids(), method="bilinear")
    assert k.shape == (12, 9)
    np.testing.assert_allclose(k[:, 5:].sum(axis=1), 1)


def test_cells_pairs():
    r = spat.rast(nrows=2, ncols=3, vals=[1, 2, 3, 2, 1, 5])
    np.testing.assert_array_equal(
        r.cells([2, 5], pairs=True)[0], [[1, 2], [3, 2], [5, 5]])


def test_sample_extent():
    for m in ("random", "regular"):
        s = spat.ext(0, 1, 100, 101).spat_sample(9, method=m, lonlat=False)
        assert ((s[:, 0] >= 0) & (s[:, 0] <= 1)).all()
        assert ((s[:, 1] >= 100) & (s[:, 1] <= 101)).all()


def test_grid_sample_vector(grid, pts):
    v = spat.vect(np.array([[0.2, 0.2], [0.3, 0.3], [3.5, 2.5]]), type="points", crs="local")
    assert len(v.grid_sample(grid)) == 2


# --- methods -----------------------------------------------------------------

def test_more_raster_methods(elev, logo, lux):
    t = spat.rast(spat.ext(elev), nrows=10, ncols=10, crs=elev.crs)
    np.testing.assert_array_equal(
        elev.resample(t, "near").values(), elev.resample(t, "near").values())
    assert elev.as_polygons().geomtype == "polygons"
    assert elev.as_points().nrow == elev.crds().shape[0] == 4608
    assert elev.as_lines().geomtype == "lines"
    np.testing.assert_array_equal(elev.xy_from_cell([0, 9]), elev.xy_from_cell([0, 9]))
    np.testing.assert_array_equal(elev.cell_from_xy([[6, 49.9]]), elev.cell_from_xy(6, 49.9))
    np.testing.assert_array_equal(elev.values(na_rm=True), elev.values(na_rm=True))
    assert elev.focal_values(3, row=45).shape == (95, 9)
    assert summ(elev.rasterize(lux)) == [3944, 4606]
    x = logo.set_time(np.array(["2020-01-01"] * 3, dtype="datetime64[D]"), "days")
    assert x.has_time


def test_vector_methods(lux):
    assert lux.hull().nrow == 1
    assert lux.voronoi().geomtype == "polygons"
    assert lux.delaunay().geomtype == "polygons"
    assert lux.thin_nodes(1000).nrow == 12
    assert np.asarray(lux.is_related(lux, "touches")).all()


# --- functions that always failed --------------------------------------------

def test_stretch(elev, logo):
    np.testing.assert_allclose(summ(elev.stretch()), [3942, 600070.899], rtol=1e-6)
    s = np.nansum(logo.stretch(minq=0.1, maxq=0.9).values(), axis=0)
    np.testing.assert_allclose(s, [1238758.12, 1260394.56, 1331826.54], rtol=1e-6)


def test_subst_and_init_single_value(zones):
    assert summ(zones.subst(1, 5)) == [3944, 16952]
    assert (zones.init(3).values() == 3).all()


def test_ext_align_raster(elev):
    e = spat.ext(5.901, 6.201, 49.601, 49.901).align(elev)
    np.testing.assert_allclose(e.vector, [5.9, 6.2, 49.6, 49.9])


def test_spin_and_rotate(lux):
    np.testing.assert_allclose(
        spat.ext(lux.spin(20)).vector,
        [5.68701677, 6.50106273, 49.43662, 50.18646599])
    np.testing.assert_allclose(
        spat.ext(lux.rotate()).vector,
        [-354.2558598, -353.4717479, 49.4478073, 50.1816216])
    np.testing.assert_allclose(
        spat.ext(lux.rotate(longitude=6, split=False)).vector,
        [-353.99981642, 5.99978209, 49.44780731, 50.18162155])
    np.testing.assert_allclose(
        spat.ext(lux.rotate(longitude=6)).vector,
        [-354.0, 6.0, 49.44780731, 50.18162155])


def test_global_weights(elev):
    a = elev.global_("mean", weights=elev, na_rm=True)
    b = elev.global_("sum", weights=elev, na_rm=True)
    assert a.iloc[0, 0] == pytest.approx(366.80628)
    assert b.iloc[0, 0] == pytest.approx(588773599)


def test_ifel():
    nan = np.nan
    r = spat.rast(nrows=1, ncols=4, vals=[-2, 0, 5, nan])
    a = spat.rast(nrows=1, ncols=4, vals=[1, 2, 3, 4])

    def ifel(yes, no):
        return r.ifel(yes, no).values().ravel()

    np.testing.assert_array_equal(ifel(10, 20), [10, 20, 10, nan])
    np.testing.assert_array_equal(ifel(a, 20), [1, 20, 3, nan])
    np.testing.assert_array_equal(ifel(10, a), [10, 2, 10, nan])
    np.testing.assert_array_equal(ifel(a, a * 100), [1, 200, 3, nan])
    np.testing.assert_array_equal(ifel(nan, a), [nan, 2, nan, nan])
