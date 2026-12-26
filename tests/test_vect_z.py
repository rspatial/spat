"""Z coordinate storage and round-trips (terra #824)."""

import os
import tempfile

import numpy as np

import spat


def test_has_z_false_for_xy():
    v = spat.vect(np.column_stack([np.arange(1, 4), np.arange(10, 13)]))
    assert v.has_z is False


def test_xyz_and_crds():
    v = spat.vect(np.array([[1, 10, 100], [2, 11, 200], [3, 12, 300]]), type="points")
    assert v.has_z is True
    xy = v.crds()
    assert xy.shape == (3, 3)
    np.testing.assert_array_equal(xy[:, 0], [1, 2, 3])
    np.testing.assert_array_equal(xy[:, 2], [100, 200, 300])


def test_vect_xyz_matrix():
    v = spat.vect(np.column_stack([np.arange(1.0, 4), np.arange(10.0, 13), [100, 200, 300]]))
    assert v.has_z is True
    np.testing.assert_array_equal(v.crds()[:, 2], [100, 200, 300])


def test_geom_vect_roundtrip():
    v = spat.vect(np.column_stack([np.arange(1.0, 4), np.arange(10.0, 13), [100, 200, 300]]))
    g = v.geom()
    assert g.shape[1] == 6
    v2 = spat.vect(g, type="points")
    assert v2.has_z is True
    np.testing.assert_array_equal(v2.crds()[:, 2], [100, 200, 300])


def test_write_roundtrip():

    v = spat.vect(np.column_stack([np.arange(1.0, 4), np.arange(10.0, 13), [100, 200, 300]]))
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "z.gpkg")
        assert v.write(path, overwrite=True)
        v2 = spat.vect(path)
        assert v2.has_z is True
        np.testing.assert_array_equal(v2.crds()[:, 2], [100, 200, 300])


def test_hex_includes_z():
    v = spat.vect(np.column_stack([np.arange(1.0, 4), np.arange(10.0, 13), [100, 200, 300]]))
    h = v.geom(hex=True)[0].lower()
    # ISO Point Z (type 1001) or EWKB Point+Z — longer than XY-only
    xy_only = "0101000000000000000000f03f0000000000002440"
    assert len(h) > len(xy_only)
