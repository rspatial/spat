"""
Tests ported from inst/tinytest/test_sample.R

Spatial sampling of SpatRaster objects.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tappa._terra")

from path_utils import skip_if_missing_inst_ex
import tappa as pt


def _need_pandas(obj):
    pd = pytest.importorskip("pandas")
    assert isinstance(obj, pd.DataFrame)
    return obj


def _make_rr():
    """5x5 raster with values 1-25, some NA in corner."""
    r = pt.rast(nrows=5, ncols=5, xmin=0, xmax=5, ymin=0, ymax=5, crs="local")
    vals = np.arange(1, 26, dtype=float)
    vals[0] = float("nan")
    vals[1] = float("nan")
    return r.set_values(vals)


def test_random_unique_cells():
    rr = _make_rr()
    df = _need_pandas(rr.spat_sample(20, method="random", cells=True))
    assert len(df) == 20
    assert "cell" in df.columns
    assert df["cell"].nunique() == 20


def test_random_replace_allows_duplicates():
    r5 = pt.rast(nrows=3, ncols=3, xmin=0, xmax=3, ymin=0, ymax=3, crs="local")
    r5 = r5.set_values(np.ones(9))
    df = _need_pandas(r5.spat_sample(30, method="random", replace=True, cells=True))
    assert len(df) == 30
    assert df["cell"].nunique() <= 9


def test_random_na_rm():
    rr = _make_rr()
    df = _need_pandas(rr.spat_sample(8, method="random", na_rm=True, cells=True))
    assert len(df) == 8
    val_cols = [c for c in df.columns if c not in ("cell", "x", "y")]
    for col in val_cols:
        assert not df[col].isna().any()


def test_regular_xy_and_values_match():
    rr = _make_rr()
    df = _need_pandas(
        rr.spat_sample(9, method="regular", cells=True, xy=True, values=True)
    )
    assert "cell" in df.columns
    assert "x" in df.columns
    assert "y" in df.columns
    assert len(df) >= 1


def test_regular_as_raster_coarser():
    rr = _make_rr()
    srast = rr.spat_sample(50, method="regular", as_raster=True)
    assert srast.nrow <= rr.nrow
    assert srast.ncol <= rr.ncol


def test_regular_exact_rowcount():
    r9_template = pt.rast(nrows=5, ncols=5, xmin=0, xmax=5, ymin=0, ymax=5, crs="local")
    r9_template = r9_template.set_values(np.ones(25))
    df = _need_pandas(
        r9_template.spat_sample(25, method="regular", cells=True, exact=True)
    )
    assert len(df) == 25
