"""
Tests for spat.tessellate (parallel to R inst/tinytest/test_tessellate.R).
"""
from __future__ import annotations

import numpy as np
import pytest

import spat


def _attr(v, name):
    """Return attribute column ``name`` of SpatVector *v* as a list."""
    df = v.as_data_frame()
    if name not in df.columns:
        return []
    col = df[name]
    if hasattr(col, "iloc") and getattr(col, "ndim", 1) > 1:
        col = col.iloc[:, 0]
    return list(col)


# ── planar hex grid: exact equal-area tessellation ──────────────────────────

def test_planar_hex_equal_area_pointy():
    e = spat.ext(0, 100, 0, 100)
    h = e.tessellate(size=10)
    assert h.nrow > 0
    a = h.expanse(transform=False)
    assert (a.max() - a.min()) / a.mean() < 1e-9


def test_planar_hex_equal_area_flat_top():
    e = spat.ext(0, 100, 0, 100)
    h = e.tessellate(size=12, flat_top=True)
    assert h.nrow > 0
    a = h.expanse(transform=False)
    assert (a.max() - a.min()) / a.mean() < 1e-9


# ── global geo=True equal-area on the sphere ────────────────────────────────

def test_global_geo_equal_area_count():
    g = spat.ext(-180, 180, -85, 85).tessellate(size=500000, geo=True)
    assert g.nrow == 2320
    ag = g.expanse()
    assert (ag.max() - ag.min()) / ag.mean() < 0.02


# ── adjacent regional grids share the global anchor ─────────────────────────

def test_geo_adjacent_grids_share_anchor():
    g_eu = spat.ext(-10, 40, 30, 70).tessellate(size=200000, geo=True)
    g_af = spat.ext(10, 60, -5, 35).tessellate(size=200000, geo=True)
    cn_eu = g_eu.centroids().crds().T
    cn_af = g_af.centroids().crds().T
    cn_eu = np.column_stack([cn_eu[0], cn_eu[1]])
    cn_af = np.column_stack([cn_af[0], cn_af[1]])

    def in_overlap(cn):
        return ((cn[:, 0] >= 10.5) & (cn[:, 0] <= 39.5)
                & (cn[:, 1] >= 30.5) & (cn[:, 1] <= 34.5))

    sub_eu = cn_eu[in_overlap(cn_eu)]
    sub_af = cn_af[in_overlap(cn_af)]
    assert sub_eu.shape[0] == sub_af.shape[0]
    oe = np.lexsort((sub_eu[:, 1], sub_eu[:, 0]))
    oa = np.lexsort((sub_af[:, 1], sub_af[:, 0]))
    np.testing.assert_allclose(sub_eu[oe], sub_af[oa])


# ── antimeridian cells: equal counts per latitude row ───────────────────────

def test_antimeridian_equal_per_row():
    h180 = spat.ext(-180, 180, -80, 80).tessellate(size=500000, geo=True)
    cn = h180.centroids().crds().T
    lats = np.round(np.array(cn[1]), 4)
    _, counts = np.unique(lats, return_counts=True)
    assert np.all(counts == counts[0])


# ── input validation ────────────────────────────────────────────────────────

def test_size_validation():
    e = spat.ext(0, 100, 0, 100)
    with pytest.raises((ValueError, RuntimeError)):
        e.tessellate(size=0)
    with pytest.raises((ValueError, RuntimeError)):
        e.tessellate(size=-1)
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        e.tessellate(size=[1, 2])


def test_polyhedron_n_validation():
    with pytest.raises((ValueError, RuntimeError)):
        spat.tessellate(n=0, type="polyhedron")
    with pytest.raises((ValueError, RuntimeError)):
        spat.tessellate(size=0, type="polyh")


# ── polyhedron base case (Goldberg G(2, 0)) ─────────────────────────────────

def test_polyhedron_n2():
    g = spat.tessellate(n=2, type="polyhedrons")
    assert g.nrow == 42
    types = _attr(g, "type")
    assert sum(t == "pentagon" for t in types) == 12


# ── n = 10 -> 1002 cells ────────────────────────────────────────────────────

def test_polyhedron_n10():
    g10 = spat.tessellate(n=10, type="polyhedron")
    assert g10.nrow == 1002
    types = _attr(g10, "type")
    assert sum(t == "pentagon" for t in types) == 12
    assert sum(t == "hexagon" for t in types) == 990
    assert all(g10.is_valid())


# ── total area is invariant across resolutions ──────────────────────────────

def test_polyhedron_constant_total_area():
    ref_area = spat.tessellate(n=2, type="polyhedron").expanse().sum()
    for n in (2, 5, 10, 20):
        g = spat.tessellate(n=n, type="polyhedron")
        assert g.nrow == 10 * n * n + 2
        assert all(g.is_valid())
        a = g.expanse().sum()
        assert abs(a - ref_area) / ref_area < 1e-6


# ── two pentagons sit on the geographic poles ───────────────────────────────

def test_polyhedron_polar_pentagons():
    g = spat.tessellate(n=5, type="polyhedron")
    types = _attr(g, "type")
    pent_idx = [i for i, t in enumerate(types) if t == "pentagon"]
    pent = g.subset(pent_idx)
    ymax = []
    ymin = []
    for i in range(pent.nrow):
        e = pent.subset([i]).extent
        v = list(e.vector)
        ymin.append(v[2])
        ymax.append(v[3])
    assert any(y >= 90 - 1e-9 for y in ymax)
    assert any(y <= -90 + 1e-9 for y in ymin)


# ── size-derived n ──────────────────────────────────────────────────────────

def test_polyhedron_size_argument():
    g_size = spat.tessellate(size=2e6, type="polyhedron")
    assert g_size.nrow > 0
    types = set(_attr(g_size, "type"))
    assert types <= {"pentagon", "hexagon"}
    g_small = spat.tessellate(size=5e5, type="polyhedron")
    assert g_small.nrow > g_size.nrow


# ── extent filter selects a subset including polar edges ────────────────────

def test_polyhedron_extent_filter():
    g10 = spat.tessellate(n=10, type="polyhedron")
    g_eq = spat.ext(-30, 30, -10, 10).tessellate(n=10, type="polyhedron", geo=True)
    assert g_eq.nrow > 0
    assert g_eq.nrow < g10.nrow
