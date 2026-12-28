"""
Tests ported from inst/tinytest/test_sample.R

Spatial sampling of SpatRaster objects.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spat._terra")

from path_utils import skip_if_missing_inst_ex
import spat


def _need_pandas(obj):
    pd = pytest.importorskip("pandas")
    assert isinstance(obj, pd.DataFrame)
    return obj


def _make_rr():
    """5x5 raster with values 1-25, some NA in corner."""
    r = spat.rast(nrows=5, ncols=5, xmin=0, xmax=5, ymin=0, ymax=5, crs="local")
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
    r5 = spat.rast(nrows=3, ncols=3, xmin=0, xmax=3, ymin=0, ymax=3, crs="local")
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
    r9_template = spat.rast(nrows=5, ncols=5, xmin=0, xmax=5, ymin=0, ymax=5, crs="local")
    r9_template = r9_template.set_values(np.ones(25))
    df = _need_pandas(
        r9_template.spat_sample(25, method="regular", cells=True, exact=True)
    )
    assert len(df) == 25


@pytest.mark.parametrize("size", [1, 7, 24, 25, 350, 399, 400])
def test_regular_exact(size):
    r = spat.rast(nrows=20, ncols=20, xmin=0, xmax=1, ymin=0, ymax=1, crs="local", vals=1)
    x = r.spat_sample(size, "regular", exact=True, cells=True, xy=True)
    assert len(x) == size and x["cell"].is_unique
    if size == 25:
        assert x["x"].value_counts().tolist() == [5] * 5


def test_regular_exact_extent():
    x = spat.ext(0, 10, 0, 1).spat_sample(11, "regular", lonlat=False, exact=True)
    np.testing.assert_allclose(x[:, 0], (np.arange(11) + 0.5) * 10 / 11)


def test_seed():
    r = spat.rast(nrows=20, ncols=20, vals=np.arange(400))
    e = spat.ext(0, 1, 0, 1)
    p = spat.vect(np.random.uniform(-80, 80, (500, 2)))
    g = spat.rast(nrows=3, ncols=3)
    for f in (
        lambda: r.spat_sample(10, cells=True)["cell"],
        lambda: r.spat_sample(10, na_rm=True, cells=True)["cell"],
        lambda: r.spat_sample(10, "weights", cells=True)["cell"],
        lambda: r.spat_sample(1, "stratified", weights=r, each=False, cells=True)["cell"],
        lambda: e.spat_sample(10, lonlat=False),
        lambda: e.spat_sample(10, lonlat=True),
        lambda: p.grid_sample(g),
    ):
        np.random.seed(1)
        a, b = f(), f()
        np.random.seed(1)
        np.testing.assert_array_equal(a, f())
        assert not np.array_equal(a, b)


def test_na_rm_sparse():
    """The sample has the requested size if there are enough cells that are not NA"""
    np.random.seed(1)
    ok = np.sort(np.random.choice(2000, 100, replace=False))
    v = np.full(2000, np.nan)
    v[ok] = ok
    r = spat.rast(nrows=50, ncols=40, xmin=0, xmax=40, ymin=0, ymax=50, crs="local", vals=v, names="v")
    for size in (1, 10, 90, 100):
        x = r.spat_sample(size, na_rm=True, cells=True)
        assert len(x) == size and x["cell"].is_unique
        assert (x["cell"] == x["v"]).all()
    assert len(r.spat_sample(150, na_rm=True, replace=True)) == 150
    # cells that are NA in one of the layers are not used
    x = spat.rast([r, r.init("cell")]).spat_sample(50, na_rm=True)
    assert len(x) == 50 and not x.isna().any(axis=None)


def test_weights_probability():
    np.random.seed(1)
    v = np.r_[np.nan, 0, -1, np.arange(1, 18)]
    w = spat.rast(nrows=4, ncols=5, xmin=0, xmax=5, ymin=0, ymax=4, crs="local", vals=v)
    x = w.spat_sample(50000, "weights", replace=True, cells=True)["cell"].astype(int)
    p = np.r_[0, 0, 0, np.arange(1, 18)] / 153
    np.testing.assert_allclose(np.bincount(x, minlength=20) / 50000, p, atol=0.01)
    with pytest.warns(UserWarning, match="fewer"):
        assert len(w.spat_sample(20, "weights")) == 17


def test_stratified_replace(tmp_path):
    np.random.seed(1)
    r = spat.rast(nrows=20, ncols=20, xmin=0, xmax=1, ymin=0, ymax=1, crs="local", names="z",
                  vals=np.repeat([1, 2], [5, 395]))
    for x in (r, r.write(str(tmp_path / "z.tif"))):
        s = x.spat_sample(200, "stratified", replace=True, cells=True)
        assert s["z"].value_counts().to_dict() == {1: 200, 2: 200}
        assert s["cell"][s["z"] == 2].duplicated().any()
        with pytest.warns(UserWarning, match=r"group\(s\): 1$"):
            assert len(x.spat_sample(10, "stratified")) == 15


def test_stratified_lonlat():
    """The size of the cells is considered"""
    np.random.seed(1)
    r = spat.rast(nrows=180, ncols=360, vals=1)
    y = r.spat_sample(5000, "stratified", xy=True)["y"]
    assert abs((y.abs() > 60).mean() - 0.134) < 0.02
    # also with more layers; the first one has the groups
    x = spat.rast([r, r.init("cell")]).spat_sample(5, "stratified")
    assert x.shape == (5, 2)


def test_grid_sample():
    np.random.seed(1)
    p = np.c_[np.random.uniform(0, 6, 500), np.random.uniform(0, 5, 500)]
    r = spat.rast(nrows=5, ncols=5, xmin=0, xmax=5, ymin=0, ymax=5, crs="local")
    v = spat.vect(p, crs="local")
    i = v.grid_sample(r, 2)
    assert (np.diff(i) > 0).all()
    cells = lambda i: np.sort(r.cell_from_xy(p[i])).tolist()
    assert cells(i) == np.repeat(np.arange(25), 2).tolist()
    assert cells(v.grid_sample(r, chess="white")) == list(range(0, 25, 2))
    assert cells(v.grid_sample(r, chess="black")) == list(range(1, 25, 2))
    with pytest.raises(RuntimeError, match="chess"):
        v.grid_sample(r, chess="red")
    with pytest.raises(ValueError, match="positive"):
        v.grid_sample(r, 0)
