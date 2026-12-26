"""Tests for rast(matrix), ncol/nrow aliases, and as_points on lines."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spat._terra")

import spat


def test_rast_from_matrix():
    mi = np.arange(1, 37, dtype=float).reshape(6, 6)
    ri = spat.rast(mi)
    assert ri.nrow == 6
    assert ri.ncol == 6
    assert ri.nlyr == 1
    assert ri.xmin == 0.0
    assert ri.xmax == 6.0
    assert ri.ymin == 0.0
    assert ri.ymax == 6.0
    got = ri.values(mat=False).reshape(6, 6)
    np.testing.assert_array_equal(got, mi)


def test_rast_resolution():
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    geom = np.column_stack([
        np.ones(len(pts), dtype=int),
        np.ones(len(pts), dtype=int),
        pts[:, 0],
        pts[:, 1],
    ])
    poly = spat.vect(geom, type="polygons", crs="local")
    r = spat.rast(poly, resolution=2)
    assert r.nrow == 5
    assert r.ncol == 5
    assert r.res == [2.0, 2.0]


def test_rast_ncol_nrow_aliases():
    r = spat.rast(xmin=0.5, xmax=1.4, ymin=0.6, ymax=1.5, ncol=9, nrow=9, crs="")
    assert r.nrow == 9
    assert r.ncol == 9
    assert r.ncell == 81


def test_as_points_on_lines():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    geom = np.column_stack([
        np.ones(len(pts), dtype=int),
        np.ones(len(pts), dtype=int),
        pts[:, 0],
        pts[:, 1],
    ])
    lines = spat.vect(geom, type="lines", crs="local")
    g = lines.as_points()
    assert g.geomtype == "points"
    assert g.nrow == 3
    xy = g.geom()[:, 2:4]
    np.testing.assert_allclose(xy, pts)
