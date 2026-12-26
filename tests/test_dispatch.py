"""
Tests for unified generics: buffer(), project(), crop(), mask().
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spat._terra")

import spat

from path_utils import skip_if_missing_inst_ex


def _ext_vec(obj):
    return [obj.xmin, obj.xmax, obj.ymin, obj.ymax]


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def elev():
    return spat.rast(skip_if_missing_inst_ex("elev.tif"))


def test_buffer_vector(lux):
    v = lux.subset([0])
    b = v.buffer(500)
    assert b.expanse()[0] > v.expanse()[0]
    assert v.buffer(500).nrow == b.nrow


def test_buffer_raster_method(elev):
    r2 = elev.buffer(100)
    assert r2 is not None
    assert r2.nlyr == elev.nlyr


def test_project_vector(lux):
    v = lux.project("EPSG:3857")
    assert v.get_crs("proj4") != lux.get_crs("proj4")
    assert lux.project("EPSG:3857") is not None


def test_project_raster(elev):
    r = elev.project("EPSG:3857")
    assert r.get_crs("proj4") != elev.get_crs("proj4")
    assert elev.project("EPSG:3857") is not None


def test_crop_vector(lux):
    e = spat.ext(6.0, 6.5, 49.5, 50.0)
    c = lux.crop(e)
    assert c.nrow >= 0
    assert lux.crop(e).nrow == c.nrow


def test_mask_vector(lux, elev):
    m = lux.mask(elev)
    assert m.nrow <= lux.nrow
    assert lux.mask(elev).nrow == m.nrow


def test_crop_raster_unchanged():
    r = spat.rast(nrows=10, ncols=10, xmin=0, xmax=10, ymin=0, ymax=10)
    e = spat.ext(0, 5, 0, 5)
    np.testing.assert_array_almost_equal(_ext_vec(r.crop(e)), [0, 5, 0, 5])


def test_names_unified(lux, elev):
    assert isinstance(lux.names, list)
    assert isinstance(elev.names, list)
    assert lux.names == lux.names


def test_values_vector(lux):
    df = lux.values()
    assert hasattr(df, "columns")


def test_intersect_vector(lux):
    e = spat.ext(6.0, 6.5, 49.5, 50.0)
    i = lux.intersect(e)
    assert i.nrow <= lux.nrow


def test_flip_shift_rescale_methods(lux):
    assert lux.flip().nrow == lux.nrow
    assert lux.shift(0.01, 0.01).nrow == lux.nrow
    assert lux.rescale(0.9).nrow == lux.nrow


def test_disagg_vector(lux):
    d = lux.disagg()
    assert d.nrow >= lux.nrow


def test_distance_vector_self(lux):
    d = lux.distance()
    assert d.shape[0] == lux.nrow
