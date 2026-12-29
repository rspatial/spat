"""
Tests ported from inst/tinytest/test_cleanGeom.R
"""
import numpy as np
import pytest

import spat
from path_utils import skip_if_missing_inst_ex


def sq(*e, crs="local"):
    return spat.ext(*e).as_polygons(crs=crs)


def rbind(*x):
    return spat.vect(list(x))


def area(x):
    """planar area, also for lon/lat"""
    return np.asarray(x.set_crs("local").expanse(transform=False))


def overlap(x):
    return area(x).sum() - area(x.aggregate()).sum()


def n_unique(x):
    return len(np.unique(x.crds(), axis=0))


def geos_version():
    return tuple(int(i) for i in spat.lib_version("geos").split(".")[:2])


needs_geos = pytest.mark.skipif(geos_version() < (3, 14), reason="needs GEOS 3.14")


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def enclosed():
    """a gap that is enclosed by four polygons"""
    return rbind(sq(0, 10, 0, 10), sq(10.1, 20, 0, 10), sq(0, 20, 10, 20), sq(0, 20, -10, 0))


@pytest.fixture
def overlapping():
    return rbind(sq(0, 10, 0, 10), sq(9, 30, 0, 10))


@pytest.fixture
def covered():
    """the second polygon is covered by the first"""
    v = rbind(sq(0, 10, 0, 10), sq(2, 3, 2, 3), sq(20, 21, 0, 1))
    v["id"] = [1, 2, 3]
    return v


def test_outer_crack():
    v = rbind(sq(0, 10, 0, 10), sq(10.1, 20, 0, 10)).densify(1)
    v["id"] = [1, 2]
    v["name"] = ["a", "b"]
    np.testing.assert_allclose(area(v.clean_geom(gap=0.2)), [100, 99])
    x = v.clean_geom(gap=0.2, outer=True)
    assert x.values().equals(v.values())
    assert all(x.is_valid())
    assert area(x).sum() == pytest.approx(200)
    assert overlap(x) == pytest.approx(0, abs=1e-8)


def test_gap(enclosed):
    v = enclosed
    assert area(v.clean_geom(gap=0.2)).sum() == pytest.approx(600)
    np.testing.assert_allclose(area(v.clean_geom(gap=0.05)), area(v))
    np.testing.assert_allclose(area(v.clean_geom(gap=0)), area(v))


@pytest.mark.parametrize("which, expected", [
    ("largest", [90, 210]), ("smallest", [100, 200]), ("first", [100, 200]), ("last", [90, 210])])
def test_overlap(overlapping, which, expected):
    np.testing.assert_allclose(area(overlapping.clean_geom(overlap=which)), expected)


def test_snap():
    v = rbind(sq(0, 10, 0, 10), sq(10.01, 20, 0, 10))
    assert n_unique(v.clean_geom(gap=0)) == 8
    assert n_unique(v.clean_geom(gap=0, snap=0.1)) == 6


def test_covered_polygon_is_removed(covered):
    with pytest.warns(UserWarning, match="removed"):
        x = covered.clean_geom()
    assert list(x["id"]) == [1, 3]
    np.testing.assert_allclose(area(covered.clean_geom(overlap="smallest")), [99, 1, 1])


def test_holes_and_parts_are_kept():
    v = spat.vect(["MULTIPOLYGON (((0 0, 0 10, 10 10, 10 0, 0 0), (2 2, 8 2, 8 8, 2 8, 2 2)), "
                   "((20 0, 20 5, 25 5, 25 0, 20 0)))",
                   "POLYGON ((3 3, 3 7, 7 7, 7 3, 3 3))"], crs="local")
    x = v.clean_geom(gap=0.5)
    np.testing.assert_allclose(area(x), [89, 16])
    assert x.disagg().nrow == 3
    np.testing.assert_allclose(area(x.fill_holes(inverse=True)), 36)


def test_gap_is_in_m_for_lonlat():
    v = rbind(sq(0, 1, 50, 51), sq(1.001, 2, 50, 51), sq(0, 2, 51, 52), sq(0, 2, 49, 50))
    assert area(v.clean_geom(gap=0.002)).sum() == pytest.approx(6)
    v.crs = "EPSG:32631"
    assert area(v.clean_geom(gap=0.002)).sum() == pytest.approx(6)
    v.crs = "EPSG:4326"
    assert area(v.clean_geom(gap=0.002)).sum() == pytest.approx(5.999)
    x = v.clean_geom(gap=100)
    assert area(x).sum() == pytest.approx(6)
    assert spat.same_crs(x, v)


def test_lux(lux):
    np.testing.assert_allclose(area(lux.clean_geom()), area(lux))
    before = lux.geom()
    s = lux.simplify_geom(.02, preserve_topology=1)
    assert overlap(s) > 0.001
    x = s.clean_geom(gap=3000)
    assert x.values().equals(lux.values())
    assert all(x.is_valid())
    assert overlap(x) == pytest.approx(0, abs=1e-8)
    assert x.gaps().nrow == 0
    np.testing.assert_array_equal(lux.geom(), before)


def test_self_intersection():
    b = spat.vect("POLYGON ((0 0, 10 10, 10 0, 0 10, 0 0))", crs="local").clean_geom()
    assert all(b.is_valid())
    np.testing.assert_allclose(area(b), 50)


def test_empty_and_other_input(lux):
    e = spat.vect(["POLYGON ((0 0, 0 1, 1 1, 0 0))", "POLYGON EMPTY"])
    assert e.clean_geom().nrow == 2
    assert lux[0:0].clean_geom().nrow == 0
    with pytest.raises(RuntimeError, match="not polygons"):
        lux.as_lines().clean_geom()
    for args in ({"gap": -1}, {"snap": [1, 2]}, {"gap": float("nan")}, {"overlap": "none"}, {"method": "none"}):
        with pytest.raises(ValueError, match="clean_geom"):
            lux.clean_geom(**args)
    z = spat.vect("POLYGON Z ((0 0 1, 0 1 1, 1 1 1, 0 0 1))")
    with pytest.warns(UserWarning):
        x = z.clean_geom()
    assert not x.has_z


def test_border_needs_geos(enclosed):
    with pytest.raises(RuntimeError):
        enclosed.clean_geom(overlap="border")


@pytest.mark.skipif(geos_version() >= (3, 14), reason="GEOS can do this")
def test_old_geos(enclosed):
    with pytest.raises(RuntimeError, match="GEOS"):
        enclosed.clean_geom(method="geos")


@needs_geos
def test_geos(enclosed, overlapping, covered, lux):
    v = enclosed
    assert area(v.clean_geom(gap=0.2, method="geos")).sum() == pytest.approx(600)
    np.testing.assert_allclose(area(v.clean_geom(gap=0.05, method="geos")), area(v))
    with pytest.raises(RuntimeError):
        v.clean_geom(overlap="last", method="geos")
    with pytest.warns(UserWarning, match="outer"):
        v.clean_geom(outer=True, method="geos")

    for which, expected in (("largest", [90, 210]), ("smallest", [100, 200]), ("first", [100, 200])):
        np.testing.assert_allclose(area(overlapping.clean_geom(overlap=which, method="geos")), expected)

    with pytest.warns(UserWarning, match="removed"):
        x = covered.clean_geom(method="geos")
    assert list(x["id"]) == [1, 3]

    x = lux.simplify_geom(.02, preserve_topology=1).clean_geom(gap=3000, method="geos")
    assert x.values().equals(lux.values())
    assert all(x.is_valid())
    assert overlap(x) == pytest.approx(0, abs=1e-8)
