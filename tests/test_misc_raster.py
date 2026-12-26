"""
Tests ported from inst/tinytest/test_misc-raster.R

Value checks for raster spatial-context and distance helpers (see terra man/*.Rd).
Tests that depend on APIs not yet exposed in spat are marked skipped.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spat._terra")

import spat

from path_utils import skip_if_missing_inst_ex


def _first_layer(r):
    """Single-layer raster (layer 0) when *r* has multiple layers."""
    if r.nlyr > 1:
        return r.subset(0)
    return r


def _vals(r):
    return r.values(mat=False)


def _cell_value(r, cell_1based: int):
    """Extract single cell by 1-based cell index (R convention)."""
    v = _vals(r)
    return float(v[cell_1based - 1])


def test_adjacent_rook_center_1x5():
    """R cell 3 → neighbours 2 and 4 (1-based); C++ uses 0-based cell indices."""
    ra = spat.rast(nrows=1, ncols=5, xmin=0, xmax=5, ymin=0, ymax=1, crs="local")
    ra = ra.set_values(np.arange(1, 6, dtype=float))
    adj = ra.adjacent(2, "rook")
    adj_arr = np.asarray(adj, dtype=float)
    neighbors = sorted(int(x) for x in adj_arr[np.isfinite(adj_arr)])
    assert neighbors == [1, 3]


def test_adjacent_queen_center_3x3():
    """Centre cell (index 4, 0-based) of a 3×3 queen grid → 8 neighbours."""
    ra = spat.rast(nrows=3, ncols=3, xmin=0, xmax=3, ymin=0, ymax=3, crs="local")
    ra = ra.set_values(np.arange(1, 10, dtype=float))
    adj = ra.adjacent(4, "queen")
    adj_arr = np.asarray(adj, dtype=float)
    neighbors = sorted(int(x) for x in adj_arr[np.isfinite(adj_arr)])
    assert neighbors == [0, 1, 2, 3, 5, 6, 7, 8]


def test_boundaries_detects_edges():
    """Port of R: boundaries(rb, classes=TRUE) on 1x5 raster [1,1,2,2,2] → [0,1,1,0,0]."""
    rb = spat.rast(nrows=1, ncols=5, xmin=0, xmax=5, ymin=0, ymax=1, crs="local")
    rb = rb.set_values(np.array([1.0, 1.0, 2.0, 2.0, 2.0]))
    b = rb.boundaries(classes=True)
    bv = _vals(b)
    np.testing.assert_array_equal(bv, [0.0, 1.0, 1.0, 0.0, 0.0])


def test_patches_labels_connected_regions():
    """Port of R: 2x2 clump of 1s on NA background → single patch, all 4 cells == 1."""
    rp = spat.rast(nrows=4, ncols=4, xmin=0, xmax=4, ymin=0, ymax=4, crs="local")
    vals = np.full(16, float("nan"))
    # rows 1-2, cols 1-2 in 0-based → indices 5,6,9,10
    vals[5] = vals[6] = vals[9] = vals[10] = 1.0
    rp = rp.set_values(vals)
    pp = rp.patches()
    pv = _vals(pp)
    assert int(np.sum(pv[np.isfinite(pv)] == 1)) == 4


def test_cell_size_positive():
    """Port of R: cellSize > 0 and sum of cell sizes > 0 (elev.tif)."""
    f = skip_if_missing_inst_ex("elev.tif")
    r = _first_layer(spat.rast(f))
    cs = r.cell_size()
    csv = _vals(cs)
    assert np.all(csv[np.isfinite(csv)] > 0)
    assert float(np.nansum(csv)) > 0


def test_surf_area_positive():
    """Port of R: surfArea on projected (UTM) raster → all values > 0."""
    rpj = spat.rast(
        nrows=10, ncols=10,
        crs="+proj=utm +zone=32 +datum=WGS84",
        xmin=0, xmax=1000, ymin=0, ymax=1000,
    )
    rpj = rpj.set_values(np.random.uniform(size=100))
    sa = rpj.surf_area()
    sav = _vals(sa)
    assert np.all(sav[np.isfinite(sav)] > 0)


def test_cost_dist_nonneg():
    """Port of R: costDist/gridDist with target=0; source cell distance == 0."""
    rc = spat.rast(
        ncols=5, nrows=5,
        crs="+proj=utm +zone=1 +datum=WGS84",
        xmin=0, xmax=5, ymin=0, ymax=5,
    )
    rc = rc.set_values(np.ones(25))
    # cell index 12 (0-based) = cell 13 in R (1-based) → set to 0 (source)
    vals = np.ones(25)
    vals[12] = 0.0
    rc = rc.set_values(vals)
    cd = rc.cost_dist(target=0.0)
    cdv = _vals(cd)
    # source cell distance should be 0
    assert cdv[12] == pytest.approx(0.0)


def test_autocor_global_moran_bounds():
    """Global Moran's I for a raster should be in (-1, 1)."""
    f = skip_if_missing_inst_ex("elev.tif")
    r = _first_layer(spat.rast(f))
    aci = r.autocor(global_=True, method="moran")
    assert isinstance(aci, float)
    assert -1.0 <= aci <= 1.0


def test_terrain_slope_aspect_on_elev():
    """Port of R: shade(slope, asp); min >= 0 and max <= 1 (na.rm=TRUE)."""
    f = skip_if_missing_inst_ex("elev.tif")
    r = _first_layer(spat.rast(f))
    slope = r.terrain(v="slope", unit="radians")
    asp = r.terrain(v="aspect", unit="radians")
    sh = slope.shade(asp)
    v = _vals(sh)
    finite = v[np.isfinite(v)]
    assert len(finite) > 0
    assert float(finite.min()) >= 0.0
    assert float(finite.max()) <= 1.0


def test_nidp_flowdir():
    """Port of R: NIDP(terrain(r, 'flowdir')) → all values in [0, 9]."""
    f = skip_if_missing_inst_ex("elev.tif")
    r = _first_layer(spat.rast(f))
    fd = r.terrain(v="flowdir")
    nid = fd.nidp()
    v = _vals(nid)
    finite = v[np.isfinite(v)]
    assert len(finite) > 0
    assert np.all(finite >= 0)
    assert np.all(finite <= 9)
