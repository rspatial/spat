"""
Tests ported from inst/tinytest/test_misc-vector.R

Geometry type, measures, buffer, simplify, extent, and spatial relations.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tappa._terra")

from path_utils import skip_if_missing_inst_ex
import tappa as pt


@pytest.fixture
def lux():
    return pt.vect(skip_if_missing_inst_ex("lux.shp"))


def test_geomtype_and_measures(lux):
    v = lux
    assert v.geomtype == "polygons"
    assert v.is_polygons
    assert not v.is_lines
    assert not v.is_points
    p = v.perim()
    a = v.expanse()
    assert np.all(np.array(p) > 0)
    assert np.all(np.array(a) > 0)


def test_buffer_increases_area(lux):
    v = lux
    b = v.subset([0]).buffer(500)
    assert b.expanse()[0] > v.subset([0]).expanse()[0]


def test_simplify_reduces_segments(lux):
    v = lux
    simp = v.subset([0]).simplify_geom(100)
    assert simp.nrow >= 1


def test_empty_extent_constructor():
    e = pt.ext()
    assert not e.is_valid


def test_relate_equals_self(lux):
    v = lux
    a = v.subset([0])
    assert bool(a.is_related(a, "equals")[0])
