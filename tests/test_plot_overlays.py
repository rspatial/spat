"""
Tests for the SpatVector overlay helpers (points / lines / polys) and for
the multi-SpatRaster form of spat.rast().
"""
from __future__ import annotations

import numpy as np
import pytest
import spat

from path_utils import skip_if_missing_inst_ex

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# Stacking SpatRasters via spat.rast([r1, r2, r3])
# ---------------------------------------------------------------------------

def test_rast_stack_from_spatraster_list():
    r1 = spat.rast(nrows=4, ncols=5).set_values(np.arange(1, 21, dtype=float))
    r2 = spat.rast(nrows=4, ncols=5).set_values(np.arange(21, 41, dtype=float))
    r3 = spat.rast(nrows=4, ncols=5).set_values(np.arange(41, 61, dtype=float))

    s = spat.rast([r1, r2, r3])
    assert s.nlyr == 3
    assert s.nrow == r1.nrow
    assert s.ncol == r1.ncol

    vals = s.values()
    np.testing.assert_array_equal(vals[:, 0], np.arange(1, 21))
    np.testing.assert_array_equal(vals[:, 1], np.arange(21, 41))
    np.testing.assert_array_equal(vals[:, 2], np.arange(41, 61))


def test_rast_stack_single_element_returns_deep_copy():
    r = spat.rast(nrows=2, ncols=2).set_values(np.array([1.0, 2.0, 3.0, 4.0]))
    s = spat.rast([r])
    assert s.nlyr == 1
    np.testing.assert_array_equal(
        s.values().ravel(), r.values().ravel()
    )


# ---------------------------------------------------------------------------
# points / lines / polys
# ---------------------------------------------------------------------------

def _make_points():
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])
    return spat.vect(xy, crs="OGC:CRS84")


def _make_polygon():
    return spat.vect("POLYGON ((0 0, 4 0, 4 3, 0 3, 0 0))", crs="OGC:CRS84")


def _make_line():
    return spat.vect("LINESTRING (0 0, 1 1, 2 0.5)", crs="OGC:CRS84")


def test_points_draws_on_existing_axes():
    fig, ax = plt.subplots()
    out = _make_points().points(ax=ax, col="red", cex=2)
    assert out is ax
    # one PathCollection per scatter call
    assert any(c.__class__.__name__ == "PathCollection" for c in ax.collections)


def test_points_rejects_non_point_input():
    with pytest.raises(ValueError, match="expected 'points'"):
        _make_polygon().points()


def test_lines_handles_polygon_by_closing_ring():
    fig, ax = plt.subplots()
    _make_polygon().lines(ax=ax, col="blue", lwd=2)
    # Should produce at least one Line2D with closed coordinates
    line2ds = [ln for ln in ax.lines]
    assert len(line2ds) == 1
    xs, ys = line2ds[0].get_xdata(), line2ds[0].get_ydata()
    assert (xs[0], ys[0]) == (xs[-1], ys[-1])
    assert line2ds[0].get_color() == "blue"
    assert line2ds[0].get_linewidth() == 2


def test_lines_converts_points_to_connected_segments():
    fig, ax = plt.subplots()
    _make_points().lines(ax=ax, col="red", lwd=2)
    assert len(ax.lines) == 1
    xs, ys = ax.lines[0].get_data()
    assert len(xs) == 3
    assert len(ys) == 3


def test_polys_filled_default_outline_only():
    fig, ax = plt.subplots()
    _make_polygon().polys(ax=ax, col="yellow", border="black", lwd=3)
    patches = ax.patches
    assert len(patches) == 1
    p = patches[0]
    # Polygon vertex count: 4 vertices, matplotlib auto-closes.
    assert len(p.get_path().vertices) >= 4
    assert p.get_edgecolor()[3] == 1.0  # solid edge alpha
    assert p.get_linewidth() == 3


def test_polys_rejects_non_polygon():
    with pytest.raises(ValueError, match="expected 'polygons'"):
        _make_line().polys()


def test_overlays_compose_on_a_raster_axes():
    """`spat.plot(r)` -> `spat.points(...)` should land on the same Axes."""
    r = spat.rast(nrows=4, ncols=4, xmin=0, xmax=4, ymin=0, ymax=4).set_values(np.arange(1, 17, dtype=float))
    ax = r.plot(figsize=(3, 3))
    pts = _make_points()
    pts.points(ax=ax, col="red", cex=2)
    # Existing image artists for raster + at least one scatter on the same Axes.
    assert any(im.__class__.__name__ == "AxesImage" for im in ax.images)
    assert any(c.__class__.__name__ == "PathCollection" for c in ax.collections)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------

@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def logo():
    return spat.rast(skip_if_missing_inst_ex("logo.tif"))


def _faces(ax):
    from matplotlib.colors import to_hex
    return [to_hex(p.get_facecolor(), keep_alpha=False) for p in ax.patches]


def _labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_colors_by_geometry(lux):
    fig, ax = plt.subplots()
    lux.polys(ax=ax, col=["#ff0000", "#0000ff"], lwd=list(range(12)))
    assert _faces(ax) == ["#ff0000", "#0000ff"] * 6
    assert [p.get_linewidth() for p in ax.patches] == list(range(12))
    ax = lux.lines(ax=plt.subplots()[1], col=["red", "blue"])
    assert [i.get_color() for i in ax.lines[:3]] == ["red", "blue", "red"]
    ax = lux.centroids().points(ax=plt.subplots()[1], col=["red", "blue"], cex=list(range(1, 13)))
    assert len(ax.collections[0].get_facecolor()) == 12
    plt.close("all")


def test_plot_holes():
    v = spat.vect("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0),(2 2, 4 2, 4 4, 2 4, 2 2))", crs="local")
    ax = v.plot(col="red", axes=False, border="none", figsize=(3, 3))
    assert len(ax.patches) == 1
    fig = ax.figure
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())
    def pixel(x, y):
        i, j = ax.transData.transform((x, y))
        return img[img.shape[0] - int(j), int(i), :3].tolist()
    assert pixel(6, 6) == [255, 0, 0]
    assert pixel(3, 3) == [255, 255, 255]
    plt.close("all")


def test_plot_vector_types(lux):
    lux["x"] = [np.nan, *range(11)]
    ax = lux.plot("x", breaks=[0, 5, 8], col=["#ff0000", "#0000ff"], na_color="#00ff00")
    assert _faces(ax)[:12] == ["#00ff00"] + ["#ff0000"] * 5 + ["#0000ff"] * 4 + ["#00ff00"] * 2
    assert len(_labels(ax)) == 2
    ax = lux.plot("x", breaks=3)
    assert len(_labels(ax)) == 3
    ax = lux.plot("x", type="classes")
    assert _labels(ax) == [str(i) for i in range(11)]
    ax = lux.plot("x", type="continuous")
    assert ax.get_legend() is None and len(ax.figure.axes) == 2
    ax = lux.plot("NAME_1")
    assert _labels(ax) == ["Diekirch", "Grevenmacher", "Luxembourg"]
    ax = lux.plot("NAME_1", levels=["Luxembourg", "Diekirch"])
    assert _labels(ax) == ["Luxembourg", "Diekirch"]
    with pytest.raises(ValueError):
        lux.plot("NAME_1", type="interval")
    assert lux.plot(["AREA", "NAME_1"]).shape == (1, 2)
    plt.close("all")


def test_plot_boolean_raster():
    r = spat.rast(nrows=3, ncols=4, vals=np.arange(12))
    ax = (r > 5).plot()
    assert _labels(ax) == ["False", "True"]
    assert ax.images[0].get_array()[..., 3].min() == 1
    ax = r.plot(breaks=[2, 5, 8])  # other values are not shown
    assert (ax.images[0].get_array()[..., 3] > 0).sum() == 7
    plt.close("all")


def test_plot_rgb_layers(logo):
    logo.set_rgb([0, 1, 2])
    ax = logo.plot()
    assert len(ax.figure.axes) == 1
    assert logo.plot([0, 1, 2], nr=1, nc=3).size == 3
    assert len(plt.gcf().axes) == 6  # with a color bar for each layer
    plt.close("all")
