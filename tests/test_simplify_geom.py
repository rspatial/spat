"""
Tests ported from inst/tinytest/test_simplifyGeom.R
"""
import warnings

import numpy as np
import pytest

import spat
from path_utils import skip_if_missing_inst_ex


def area(x):
    """planar area, also for lon/lat"""
    return np.asarray(x.set_crs("local").expanse(transform=False))


def overlap(x):
    return area(x).sum() - area(x.aggregate()).sum()


def nn(x):
    return len(x.geom())


def n_unique(x):
    return len(np.unique(x.crds(), axis=0))


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


def test_default(lux):
    np.testing.assert_array_equal(lux.simplify_geom(.02).geom(),
                                  lux.simplify_geom(.02, preserve_topology=3).geom())
    # no small polygons
    np.testing.assert_array_equal(lux.simplify_geom(.02).geom(),
                                  lux.simplify_geom(.02, preserve_topology=2).geom())


def test_each_geometry_separately(lux):
    s = lux.simplify_geom(.02, preserve_topology=1)
    np.testing.assert_array_equal(s.geom(), lux.simplify_geom(.02, preserve_topology=True).geom())
    assert overlap(s) > 0.001


@pytest.mark.parametrize("algorithm", ["weighted", "visvalingam", "douglas"])
@pytest.mark.parametrize("tolerance", [.005, .02, .1])
def test_shared_boundaries(lux, algorithm, tolerance):
    x = lux.simplify_geom(tolerance, algorithm=algorithm)
    assert nn(x) < nn(lux)
    assert x.values().equals(lux.values())
    assert all(x.is_valid())
    assert overlap(x) == pytest.approx(0, abs=1e-8)
    assert x.gaps().nrow == 0
    assert spat.same_crs(x, lux)


def test_fraction(lux):
    n = [nn(lux.simplify_geom(fraction=f)) for f in (0, .05, .2, .5, 1)]
    assert np.all(np.diff(n) > 0)
    assert n[4] == nn(lux)
    np.testing.assert_allclose(area(lux.simplify_geom(0)), area(lux))


def test_tolerance_is_in_the_units_of_the_crs(lux):
    a = lux.simplify_geom(.02, algorithm="douglas")
    b = lux.set_crs("local").simplify_geom(.02, algorithm="douglas")
    assert abs(nn(a) - nn(b)) < 40
    b = lux.project("EPSG:32632").simplify_geom(2226, algorithm="douglas")
    assert abs(nn(a) - nn(b)) < 10


def test_small_polygons_and_holes():
    p = spat.vect(["POLYGON ((0 0, 0 100, 100 100, 100 0, 0 0), (40 40, 60 40, 60 60, 40 60, 40 40))",
                   "POLYGON ((200 0, 200 1, 201 1, 201 0, 200 0))"], crs="local")
    p["id"] = [1, 2]
    assert area(p.simplify_geom(5))[0] == pytest.approx(9600)
    for topology, expected in ((3, [1, 2]), (2, [1]), (1, [1, 2]), (0, [1]), (True, [1, 2]), (False, [1])):
        assert list(p.simplify_geom(5, preserve_topology=topology)["id"]) == expected


def test_lines(lux):
    y = lux.as_lines()
    x = y.simplify_geom(.02)
    assert x.geomtype == "lines"
    assert x.nrow == y.nrow
    assert nn(x) < nn(y)
    assert n_unique(x) == n_unique(lux.simplify_geom(.02))


def test_z_is_kept():
    z = spat.vect("POLYGON Z ((0 0 1, 0 50 2, 0 100 3, 100 100 4, 100 0 5, 0 0 1), "
                  "(40 40 6, 60 40 7, 60 60 8, 40 60 9, 40 40 6))", crs="local")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = z.simplify_geom(1)
    assert x.has_z
    xyz = x.crds()
    assert len(xyz) == 10
    assert sorted(set(xyz[:, 2])) == [1, 3, 4, 5, 6, 7, 8, 9]
    assert set(xyz[(xyz[:, 0] == 100) & (xyz[:, 1] == 0), 2]) == {5}


def test_empty_and_other_input(lux):
    e = spat.vect(["POLYGON ((0 0, 0 1, 1 1, 0 0))", "POLYGON EMPTY"])
    assert e.simplify_geom(.01).nrow == 2
    assert lux[0:0].simplify_geom().nrow == 0
    p = lux.as_points()
    np.testing.assert_array_equal(p.simplify_geom().crds(), p.crds())


@pytest.mark.parametrize("args", [
    {"fraction": 2}, {"tolerance": -1}, {"fraction": .1, "preserve_topology": 1},
    {"preserve_topology": 4}, {"preserve_topology": None}, {"preserve_topology": [1, 2]},
    {"algorithm": "none"}])
def test_bad_arguments(lux, args):
    with pytest.raises(ValueError, match="simplify_geom"):
        lux.simplify_geom(**args)
