"""
Tests for project() (SpatVector, SpatRaster) and projPipelines().
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spat._terra")

from path_utils import skip_if_missing_inst_ex
import spat


# ── projPipelines ────────────────────────────────────────────────────────

def test_proj_pipelines_basic():
    df = spat.proj_pipelines("EPSG:4326", "EPSG:3857")
    assert df is not None
    assert len(df) > 0
    assert "definition" in df.columns
    assert "accuracy" in df.columns
    for d in df["definition"]:
        assert d.startswith("+")


def test_proj_pipelines_with_aoi():
    df = spat.proj_pipelines("EPSG:4326", "EPSG:32632", aoi=[5, 45, 15, 55])
    assert df is not None
    assert len(df) > 0


# ── SpatVector project ────────────────────────────────────────────────────

@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


def test_project_vector_basic(lux):
    v2 = lux.project("EPSG:3857")
    assert v2.get_crs("proj4") != lux.get_crs("proj4")


def test_project_vector_allow_ballpark_false(lux):
    v2 = lux.project("EPSG:3857", trans_opts=["ALLOW_BALLPARK=NO"])
    assert v2.get_crs("proj4") != lux.get_crs("proj4")


def test_project_vector_pipeline(lux):
    pipes = spat.proj_pipelines("EPSG:4326", "EPSG:3857")
    if pipes is None or len(pipes) == 0:
        pytest.skip("no pipeline available")
    pipe = pipes["definition"].iloc[0]
    v2 = lux.project("EPSG:3857", pipeline=pipe)
    e = v2.extent
    assert not np.isnan(e.vector[0])


# ── SpatRaster project ───────────────────────────────────────────────────

@pytest.fixture
def elev():
    return spat.rast(skip_if_missing_inst_ex("elev.tif"))


def test_project_raster_basic(elev):
    r2 = elev.project("EPSG:3857")
    assert r2.get_crs("proj4") != elev.get_crs("proj4")


def test_project_raster_allow_ballpark_false(elev):
    r2 = elev.project("EPSG:3857", trans_opts=["ALLOW_BALLPARK=NO"])
    v = r2.values()
    assert not np.all(np.isnan(v))


def test_project_raster_pipeline(elev):
    from_crs = elev.crs
    pipes = spat.proj_pipelines(from_crs, "EPSG:3857")
    if pipes is None or len(pipes) == 0:
        pytest.skip("no pipeline available")
    pipe = pipes["definition"].iloc[0]
    r2 = elev.project("EPSG:3857", pipeline=pipe)
    v = r2.values()
    assert not np.all(np.isnan(v))
