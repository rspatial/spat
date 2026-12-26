"""
Tests for expanse() on SpatRaster (rspatial/spat#1).

Mirrors R terra::expanse for SpatRaster: area covered by non-NA cells,
with unit, transform, byValue, zones, wide and usenames arguments.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

pytest.importorskip("spat._terra")
pd = pytest.importorskip("pandas")

import spat


def make_lonlat(vals=None, nrows=18, ncols=36):
    r = spat.rast(nrows=nrows, ncols=ncols)
    if vals is None:
        vals = np.ones(nrows * ncols)
    return r.set_values(list(np.asarray(vals, dtype=float)))


# ── basic: lon/lat, all cells non-NA ─────────────────────────────────────────

def test_expanse_global_lonlat():
    r = make_lonlat()
    a = r.expanse()
    assert list(a.columns) == ["layer", "area"]
    assert len(a) == 1
    # earth surface area (geodesic) ~5.1e14 m2
    assert a["area"].iloc[0] == pytest.approx(5.1e14, rel=0.01)


def test_expanse_matches_cellsize_sum():
    r = make_lonlat()
    a = r.expanse()["area"].iloc[0]
    cs = r.cell_size(mask=False).values() if hasattr(r, "cellSize") else None
    if cs is None:
        cs = r.cell_size(mask=False).values()
    assert a == pytest.approx(float(np.nansum(cs)), rel=1e-4)


def test_expanse_na_cells_excluded():
    vals = np.ones(18 * 36)
    vals[: 9 * 36] = np.nan  # northern hemisphere all NA
    r = make_lonlat(vals)
    full = make_lonlat().expanse()["area"].iloc[0]
    half = r.expanse()["area"].iloc[0]
    assert half == pytest.approx(full / 2, rel=1e-9)


def test_expanse_units():
    r = make_lonlat()
    m = r.expanse(unit="m")["area"].iloc[0]
    km = r.expanse(unit="km")["area"].iloc[0]
    ha = r.expanse(unit="ha")["area"].iloc[0]
    assert m / km == pytest.approx(1e6)
    assert m / ha == pytest.approx(1e4)


def test_expanse_invalid_unit():
    r = make_lonlat()
    with pytest.raises(RuntimeError):
        r.expanse(unit="miles")


# ── planar CRS, transform=False: exact xres*yres accounting ─────────────────

def test_expanse_planar_exact():
    r = spat.rast(
        nrows=10, ncols=10,
        xmin=0, xmax=1000, ymin=0, ymax=1000,
        crs="EPSG:32633",
    )
    vals = np.ones(100)
    vals[:25] = np.nan
    r = r.set_values(list(vals))
    a = r.expanse(transform=False)
    assert a["area"].iloc[0] == pytest.approx(75 * 100 * 100)


# ── byValue ──────────────────────────────────────────────────────────────────

def test_expanse_by_value():
    vals = np.ones(18 * 36)
    vals[: 9 * 36] = 2.0
    r = make_lonlat(vals)
    a = r.expanse(by_value=True)
    assert list(a.columns) == ["layer", "value", "area"]
    assert sorted(a["value"].tolist()) == [1.0, 2.0]
    total = r.expanse()["area"].iloc[0]
    assert a["area"].sum() == pytest.approx(total, rel=1e-9)
    # symmetric split about the equator
    assert a["area"].iloc[0] == pytest.approx(a["area"].iloc[1], rel=1e-9)


def test_expanse_by_value_wide():
    vals = np.ones(18 * 36)
    vals[: 9 * 36] = 2.0
    r = make_lonlat(vals)
    w = r.expanse(by_value=True, wide=True)
    assert len(w) == 1
    assert 1.0 in w.columns and 2.0 in w.columns


# ── multi-layer ──────────────────────────────────────────────────────────────

def test_expanse_multilayer():
    r1 = make_lonlat()
    vals = np.ones(18 * 36)
    vals[: 9 * 36] = np.nan
    r2 = make_lonlat(vals)
    r = spat.rast([r1, r2]) if hasattr(spat, "rast") else None
    if r is None or not hasattr(r, "nlyr") or r.nlyr != 2:
        r = spat.rast([r1, r2])
    a = r.expanse()
    assert a["layer"].tolist() == [0, 1]
    assert a["area"].iloc[1] == pytest.approx(a["area"].iloc[0] / 2, rel=1e-9)


def test_expanse_usenames():
    r = make_lonlat()
    r.names = ["abc"]
    a = r.expanse(usenames=True)
    assert a["layer"].tolist() == ["abc"]


# ── zones ────────────────────────────────────────────────────────────────────

def test_expanse_zones():
    r = make_lonlat()
    zvals = np.ones(18 * 36)
    zvals[: 9 * 36] = 2.0
    z = make_lonlat(zvals)
    a = r.expanse(zones=z)
    assert list(a.columns) == ["layer", "zone", "area"]
    assert len(a) == 2
    total = r.expanse()["area"].iloc[0]
    assert a["area"].sum() == pytest.approx(total, rel=1e-9)


def test_expanse_zones_by_value():
    vals = np.ones(18 * 36)
    vals[::2] = 3.0
    r = make_lonlat(vals)
    zvals = np.ones(18 * 36)
    zvals[: 9 * 36] = 2.0
    z = make_lonlat(zvals)
    a = r.expanse(zones=z, by_value=True)
    assert list(a.columns) == ["layer", "value", "zone", "area"]
    assert len(a) == 4  # 2 values x 2 zones
    total = r.expanse()["area"].iloc[0]
    assert a["area"].sum() == pytest.approx(total, rel=1e-9)


def test_expanse_zones_wide():
    r = make_lonlat()
    zvals = np.ones(18 * 36)
    zvals[: 9 * 36] = 2.0
    z = make_lonlat(zvals)
    w = r.expanse(zones=z, wide=True)
    assert len(w) == 1
    assert 1.0 in w.columns and 2.0 in w.columns


def test_expanse_zones_geom_mismatch():
    r = make_lonlat()
    z = spat.rast(nrows=9, ncols=36)
    z = z.set_values(list(np.ones(9 * 36)))
    with pytest.raises(Exception):
        r.expanse(zones=z)


# ── method registration and vector dispatch unchanged ───────────────────────

def test_expanse_method_on_raster():
    r = make_lonlat()
    a = r.expanse()
    assert isinstance(a, pd.DataFrame)


def test_expanse_vector_still_works():
    h = spat.ext(0, 100, 0, 100).tessellate(size=10)
    a = h.expanse(transform=False)
    assert isinstance(a, np.ndarray)
    assert (a > 0).all()
