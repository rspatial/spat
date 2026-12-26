"""Plots (matplotlib)"""
from __future__ import annotations

import warnings
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._util import layer_numbers, sample_raster, sample_values


def _plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("plotting requires matplotlib; use pip install matplotlib") from e
    return plt


def _axes(ax: Any) -> Any:
    if ax is not None:
        return ax
    _, ax = _plt().subplots()
    return ax


def _grid(n: int, nr: Optional[int] = None, nc: Optional[int] = None) -> List[Any]:
    """*n* Axes in a grid"""
    if nc is None:
        nc = int(np.ceil(np.sqrt(n))) if nr is None else int(np.ceil(n / nr))
    if nr is None:
        nr = int(np.ceil(n / nc))
    fig, axes = _plt().subplots(nr, nc, squeeze=False, figsize=(max(4.8, 3.2 * nc), max(3.6, 2.8 * nr)),
                                layout="constrained")
    axes = list(axes.ravel())
    for a in axes[n:]:
        a.set_axis_off()
    return axes[:n]


def _aspect(x: Any) -> float:
    if not x.is_lonlat:
        return 1.0
    e = x.extent
    lat = np.clip((e.ymin + e.ymax) / 2, -85, 85)
    return float(1 / np.cos(np.radians(lat)))


# ── the distribution of the values ──────────────────────────────────────────

def _by_layer(x: Any, layer: Any, main: Any, ax: Any, maxnl: int, caller: str, draw: Any) -> Any:
    lyrs = list(range(x.nlyr)) if layer is None else layer_numbers(x, layer)
    if layer is None and len(lyrs) > maxnl:
        warnings.warn(f"[{caller}] only the first {maxnl} layers are used", stacklevel=3)
        lyrs = lyrs[:maxnl]
    if main is None:
        main = [x.names[i] for i in lyrs]
    elif isinstance(main, str):
        main = [main] * len(lyrs)
    if len(lyrs) == 1:
        axes = [_axes(ax)]
    elif ax is None:
        axes = _grid(len(lyrs))
    else:
        axes = list(np.ravel(ax))
        if len(axes) < len(lyrs):
            raise ValueError(f"[{caller}] there must be an Axes for each layer")
    for a, i, m in zip(axes, lyrs, main):
        draw(a, x[[i]])
        a.set_title(m)
    return axes[0] if len(lyrs) == 1 else np.array(axes, dtype=object)


def hist(self, layer: Any = None, maxcell: float = 1_000_000, maxnl: int = 16, main: Any = None,
         ax: Any = None, **kwargs: Any) -> Any:
    """
    Plot a histogram of the values of each layer.

    Parameters
    ----------
    layer : int, str, or list, optional
        The layers to plot (0-based numbers, or names).
    maxcell : int
        Use a regular sample of this size if there are more cells.
    maxnl : int
        The maximum number of layers, if *layer* is not used.
    main : str or list of str, optional
        The title(s).
    ax : matplotlib Axes, optional
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.hist``

    Returns
    -------
    matplotlib Axes, or an array of Axes
    """
    kwargs = {"color": "lightgray", "edgecolor": "black", **kwargs}
    if "facecolor" in kwargs or "fc" in kwargs:
        kwargs.pop("color")

    def draw(a, x):
        v = sample_values(x, maxcell, "hist", True).ravel()
        v = v[np.isfinite(v)]
        if len(v) == 0:
            raise ValueError("[hist] all values are missing")
        a.hist(v, **kwargs)
        a.set_ylabel("Frequency")

    return _by_layer(self, layer, main, ax, maxnl, "hist", draw)


def density(self, maxcells: float = 100_000, main: Any = None, ax: Any = None, **kwargs: Any) -> Any:
    """
    Plot the density of the values of each layer (a smooth histogram).

    Parameters
    ----------
    maxcells : int
        Use a regular sample of this size if there are more cells.
    main : str or list of str, optional
        The title(s).
    ax : matplotlib Axes, optional
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.plot``

    Returns
    -------
    matplotlib Axes, or an array of Axes
    """
    def draw(a, x):
        v = sample_values(x, maxcells).ravel()
        v = v[np.isfinite(v)]
        if len(v) < 2:
            raise ValueError("[density] there are not enough values")
        # Gaussian kernel; bandwidth as in R's bw.nrd0
        q = np.subtract(*np.percentile(v, [75, 25])) / 1.34
        s = min(i for i in (v.std(ddof=1), q, np.inf) if i > 0)
        bw = 0.9 * (s if np.isfinite(s) else 1) * len(v) ** -0.2
        grid = np.linspace(v.min() - 3 * bw, v.max() + 3 * bw, 512)
        step = grid[1] - grid[0]
        cnt, _ = np.histogram(v, bins=np.append(grid - step / 2, grid[-1] + step / 2))
        k = np.arange(-511, 512) * step
        kern = np.exp(-0.5 * (k / bw) ** 2) / (bw * np.sqrt(2 * np.pi))
        d = np.convolve(cnt, kern, mode="full")[511:511 + 512] / len(v)
        a.plot(grid, d, **{"color": "black", **kwargs})
        a.set_ylabel("Density")

    return _by_layer(self, None, main, ax, 16, "density", draw)


def boxplot(self, y: Any = None, maxcell: float = 100_000, ax: Any = None, **kwargs: Any) -> Any:
    """
    Make a box plot of the values of each layer; or of the values of the first
    layer for the groups in another raster.

    Parameters
    ----------
    y : SpatRaster, optional
        Raster with groups.
    maxcell : int
        Use a regular sample of this size if there are more cells.
    ax : matplotlib Axes, optional
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.boxplot``

    Returns
    -------
    matplotlib Axes
    """
    import tappa as pt
    ax = _axes(ax)
    if y is None:
        v = sample_values(self, maxcell, "boxplot", True)
        data, labs = [i[np.isfinite(i)] for i in v.T], self.names
    else:
        d = sample_values(pt.rast([self[[0]], y[[0]]]), maxcell, "boxplot", True)
        d = d[np.isfinite(d).all(axis=1)]
        u = np.unique(d[:, 1])
        data = [d[d[:, 1] == i, 0] for i in u]
        tab = y.levels()[0]
        look = {} if tab is None else dict(zip(tab.iloc[:, 0], tab.iloc[:, 1]))
        labs = [str(look.get(i, f"{i:g}")) for i in u]
        ax.set_xlabel(y.names[0])
        ax.set_ylabel(self.names[0])
    ax.boxplot(data, **kwargs)
    ax.set_xticks(range(1, len(labs) + 1), labs)
    return ax


def barplot(self, maxcell: float = 1_000_000, digits: Optional[int] = 0, breaks: Any = None,
            col: Any = None, ax: Any = None, **kwargs: Any) -> Any:
    """
    Make a bar plot of the number of cells with each value of the first layer.

    Parameters
    ----------
    maxcell : int
        Use a regular sample of this size if there are more cells.
    digits : int, optional
        Round the values to this number of digits.
    breaks : int or sequence of float, optional
        Group the values: the number of intervals, or their limits.
    col : color or list of colors, optional
    ax : matplotlib Axes, optional
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.bar``

    Returns
    -------
    matplotlib Axes
    """
    x = self[[0]]
    v = sample_values(x, maxcell, "barplot", True).ravel()
    adj = len(v) / x.ncell
    s = pd.Series(v).dropna()
    tab = x.levels()[0]
    if tab is not None:
        s = s.map(dict(zip(tab.iloc[:, 0], tab.iloc[:, 1])))
    else:
        if digits is not None:
            s = s.round(digits) + 0.0
        if breaks is not None:
            s = pd.cut(s, breaks)
    n = s.value_counts(sort=False).sort_index() / adj
    ax = _axes(ax)
    if col is None:
        col = _plt().get_cmap("hsv")(np.linspace(0, 1, len(n), endpoint=False))
    ax.bar(range(len(n)), n.to_numpy(), color=col, **kwargs)
    ax.set_xticks(range(len(n)), [f"{i:g}" if isinstance(i, float) else str(i) for i in n.index])
    return ax


def pairs(self, hist: bool = True, cor: bool = True, maxcells: float = 100_000,
          **kwargs: Any) -> Any:
    """
    Make a matrix of scatter plots of the values of the layers.

    Parameters
    ----------
    hist : bool
        Show histograms on the diagonal.
    cor : bool
        Show the correlation coefficients above the diagonal.
    maxcells : int
        Use a regular sample of this size if there are more cells.
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.scatter``

    Returns
    -------
    array of matplotlib Axes
    """
    n = self.nlyr
    if n < 2:
        raise ValueError("[pairs] the raster must have at least two layers")
    v = sample_values(self, maxcells)
    fig, axes = _plt().subplots(n, n, figsize=(2.2 * n, 2.2 * n), squeeze=False,
                                layout="constrained")
    kwargs = {"s": 2, "color": "black", **kwargs}
    for i in range(n):
        for j in range(n):
            a = axes[i, j]
            ok = np.isfinite(v[:, i]) & np.isfinite(v[:, j])
            if i == j:
                if hist:
                    a.hist(v[ok, i], color="green", edgecolor="black")
                    a.set_yticks([])
                a.set_title(self.names[i], fontsize="medium")
            elif j > i and cor:
                with np.errstate(all="ignore"):
                    r = np.corrcoef(v[ok, i], v[ok, j])[0, 1]
                a.text(0.5, 0.5, f"{r:.2f}", ha="center", va="center", transform=a.transAxes,
                       fontsize=8 + 12 * (abs(r) if np.isfinite(r) else 0))
                a.set_axis_off()
            else:
                a.scatter(v[ok, j], v[ok, i], **kwargs)
            if i < n - 1:
                a.set_xticklabels([])
            if j > 0:
                a.set_yticklabels([])
    return axes


# ── surfaces and images ─────────────────────────────────────────────────────

def _xyz(x: Any, maxcells: float):
    x = sample_raster(x[[0]], maxcells)
    return x, x.x_from_col(), x.y_from_row(), \
        np.ma.masked_invalid(x.values().reshape(x.nrow, x.ncol))


def contour(self, maxcells: float = 100_000, filled: bool = False, add: bool = False,
            labels: bool = True, ax: Any = None, **kwargs: Any) -> Any:
    """
    Plot contour lines of the first layer. See :meth:`as_contour` to get the
    lines.

    Parameters
    ----------
    maxcells : int
        Use a regular sample of this size if there are more cells.
    filled : bool
        Fill the area between the lines with a color.
    add : bool
        Add the lines to the current plot.
    labels : bool
        Label the lines.
    ax : matplotlib Axes, optional
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.contour`` (or
        ``contourf``), such as ``levels``

    Returns
    -------
    matplotlib Axes
    """
    if ax is None and add:
        ax = _plt().gca()
    new = ax is None
    ax = _axes(ax)
    x, cx, cy, z = _xyz(self, maxcells)
    if filled:
        s = ax.contourf(cx, cy, z, **kwargs)
        if new:
            ax.figure.colorbar(s, ax=ax)
    else:
        if "cmap" not in kwargs:
            kwargs.setdefault("colors", "black")
        kwargs.setdefault("linewidths", 0.8)
        s = ax.contour(cx, cy, z, **kwargs)
        if labels:
            ax.clabel(s, fontsize=8)
    if new:
        ax.set_aspect(_aspect(self))
    return ax


def persp(self, maxcells: float = 100_000, ax: Any = None, **kwargs: Any) -> Any:
    """
    Make a perspective (3D) plot of the first layer.

    Parameters
    ----------
    maxcells : int
        Use a regular sample of this size if there are more cells.
    ax : matplotlib 3D Axes, optional
    **kwargs
        Additional arguments for ``plot_surface``

    Returns
    -------
    matplotlib 3D Axes
    """
    if ax is None:
        _, ax = _plt().subplots(subplot_kw={"projection": "3d"})
    x, cx, cy, z = _xyz(self, maxcells)
    gx, gy = np.meshgrid(cx, cy)
    if not {"color", "cmap", "facecolors"} & set(kwargs):
        kwargs["cmap"] = "viridis"
    ax.plot_surface(gx, gy, z.filled(np.nan), **kwargs)
    ax.set_zlabel(x.names[0])
    return ax


def image(self, y: Union[int, str] = 0, maxcell: float = 500_000, ax: Any = None,
          **kwargs: Any) -> Any:
    """
    Show a layer as an image. This is a basic version of :meth:`plot`, without
    a legend.

    Parameters
    ----------
    y : int or str
        The layer (0-based number, or name).
    maxcell : int
        Use a regular sample of this size if there are more cells.
    ax : matplotlib Axes, optional
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.imshow``

    Returns
    -------
    matplotlib Axes
    """
    ax = _axes(ax)
    x = sample_raster(self[layer_numbers(self, y)], maxcell)
    ax.imshow(np.ma.masked_invalid(x.values().reshape(x.nrow, x.ncol)),
              **{"extent": list(self.extent), "interpolation": "nearest",
                 "aspect": _aspect(self), **kwargs})
    return ax


def panel(self, main: Any = None, nc: Optional[int] = None, nr: Optional[int] = None,
          maxnl: int = 16, maxcell: float = 500_000, range: Optional[Sequence[float]] = None,
          **kwargs: Any) -> Any:
    """
    Plot the layers with a single, shared legend.

    Parameters
    ----------
    main : list of str, optional
        The titles. By default the time or the names of the layers.
    nc, nr : int, optional
        The number of columns and rows.
    maxnl : int
        The maximum number of layers to plot.
    maxcell : int
        The maximum number of cells to use for the figure.
    range : two floats, optional
        The smallest and largest value of the legend.
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.imshow``, such as
        ``cmap``

    Returns
    -------
    array of matplotlib Axes
    """
    from matplotlib.colors import BoundaryNorm
    from matplotlib.patches import Patch
    n = max(1, min(self.nlyr, maxnl))
    x = self[list(np.arange(n))]
    if main is None:
        main = [str(t) for t in x.time] if x.has_time else x.names
    main = [main] * n if isinstance(main, str) else list(main)
    axes = _grid(n, nr, nc)
    y = sample_raster(x, maxcell / n)
    v = y.values()
    v[~np.isfinite(v)] = np.nan
    labels = None
    if any(x.is_factor):
        tab = x.combine_levels().levels()[0]
        labels = dict(zip(tab.iloc[:, 0].astype(float), tab.iloc[:, 1].astype(str)))
    u = np.unique(v[~np.isnan(v)])
    classes = labels is not None or (range is None and len(u) <= 10)
    kwargs = {"interpolation": "nearest", "aspect": _aspect(self), "extent": list(self.extent),
              **kwargs}
    cmap = _plt().get_cmap(kwargs.pop("cmap", "viridis"))
    if classes:
        ids = np.array(sorted(labels)) if labels else u
        ids = ids[np.isin(ids, u)]
        cmap = cmap.resampled(max(1, len(ids)))
        w = np.full(v.shape, np.nan)
        for i, k in enumerate(ids):
            w[v == k] = i
        v = w
        kwargs["norm"] = BoundaryNorm(np.arange(len(ids) + 1) - 0.5, max(1, len(ids)))
    else:
        kwargs["vmin"], kwargs["vmax"] = (u.min(), u.max()) if range is None else range
    for i, a in enumerate(axes):
        im = a.imshow(np.ma.masked_invalid(v[:, i].reshape(y.nrow, y.ncol)), cmap=cmap, **kwargs)
        a.set_title(main[i % len(main)], fontsize="medium")
    fig = axes[0].figure
    if classes:
        lab = [labels.get(k, f"{k:g}") if labels else f"{k:g}" for k in ids]
        fig.legend(handles=[Patch(color=cmap(i), label=k) for i, k in enumerate(lab)],
                   loc="outside right center", frameon=False)
    else:
        fig.colorbar(im, ax=axes, shrink=0.7)
    return np.array(axes, dtype=object)


def zoom(self, e: Any, maxcell: float = 100_000, layer: Union[int, str] = 0, **kwargs: Any) -> Any:
    """
    Plot a part of a raster.

    Parameters
    ----------
    e : SpatExtent, or an object that has an extent
    maxcell : int
        The maximum number of cells to use for the plot.
    layer : int or str
        The layer (0-based number, or name).
    **kwargs
        Additional arguments for :meth:`plot`

    Returns
    -------
    matplotlib Axes
    """
    import tappa as pt
    return sample_raster(self[layer_numbers(self, layer)].crop(pt.ext(e)), maxcell).plot(**kwargs)


def zoom_vector(self, e: Any, **kwargs: Any) -> Any:
    """
    Plot a part of a SpatVector.

    Parameters
    ----------
    e : SpatExtent, or an object that has an extent
    **kwargs
        Additional arguments for :meth:`plot`

    Returns
    -------
    matplotlib Axes
    """
    import tappa as pt
    e = pt.ext(e)
    ax = self.crop(e).plot(**kwargs)
    ax.set_xlim(e.xmin, e.xmax)
    ax.set_ylim(e.ymin, e.ymax)
    return ax


def animate(self, pause: float = 0.25, main: Optional[Sequence[str]] = None,
            range: Optional[Sequence[float]] = None, maxcell: float = 50_000, repeat: bool = False,
            **kwargs: Any) -> Any:
    """
    Animate the layers.

    Parameters
    ----------
    pause : float
        The time between layers, in seconds.
    main : sequence of str, optional
        The titles. The default is the names of the layers.
    range : two floats, optional
        The smallest and largest value of the legend.
    maxcell : int
        The maximum number of cells to use for the figure.
    repeat : bool
        Repeat the animation.
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.imshow``, such as
        ``cmap``

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Keep this object for as long as the animation is shown. Use its
        ``save`` method to make a file, or ``to_jshtml`` in a notebook.
    """
    from matplotlib.animation import FuncAnimation
    x = sample_raster(self, maxcell)
    v = np.ma.masked_invalid(x.values().reshape(x.nrow, x.ncol, x.nlyr))
    lim = (v.min(), v.max()) if range is None else range
    main = self.names if main is None else list(main)
    ax = _axes(None)
    im = ax.imshow(v[:, :, 0], **{"extent": list(self.extent), "aspect": _aspect(self),
                                  "interpolation": "nearest", "vmin": lim[0], "vmax": lim[1],
                                  **kwargs})
    ax.figure.colorbar(im, ax=ax, shrink=0.7)
    title = ax.set_title(main[0])

    def draw(i):
        im.set_data(v[:, :, i])
        title.set_text(main[i % len(main)])
        return im, title

    return FuncAnimation(ax.figure, draw, frames=x.nlyr, interval=pause * 1000, repeat=repeat)


def as_arrows(self, unit: str = "degrees", arrow_length: Optional[float] = None,
              clockwise: bool = False, angle_from_x_axis: float = 0, ax: Any = None,
              **kwargs: Any) -> Any:
    """
    Add arrows to a plot that show the direction in the cells.

    Parameters
    ----------
    unit : str
        The unit of the cell values: "degrees", "radians", or "flowdir" (flow
        directions computed with :meth:`terrain`).
    arrow_length : float, optional
        The length of the arrows, in the units of the coordinates. By default
        this depends on the resolution.
    clockwise : bool
        Are the angles measured clockwise?
    angle_from_x_axis : float
        The direction that has angle zero, relative to the x axis.
    ax : matplotlib Axes, optional
        The default is the current plot.
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.quiver``

    Returns
    -------
    matplotlib Axes
    """
    unit = unit.lower()
    if unit not in ("degrees", "radians", "flowdir"):
        raise ValueError("[as_arrows] unit must be 'degrees', 'radians', or 'flowdir'")
    ax = _plt().gca() if ax is None else ax
    a = self[[0]].values().ravel().astype(float)
    xy = self.xy_from_cell(np.arange(self.ncell))
    if unit == "flowdir":
        with np.errstate(divide="ignore"):
            a = np.where(a > 0, -np.log2(a) * np.pi / 4, np.nan)
    else:
        if unit == "degrees":
            a, angle_from_x_axis = np.radians(a), np.radians(angle_from_x_axis)
        a = (-a if clockwise else a) + angle_from_x_axis
    ok = np.isfinite(a)
    a, xy = a[ok], xy[ok]
    if arrow_length is None:
        size = (self.xres + self.yres) / 2 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    else:
        size = arrow_length
    ax.quiver(xy[:, 0], xy[:, 1], size * np.cos(a), size * np.sin(a),
              **{"angles": "xy", "scale_units": "xy", "scale": 1, **kwargs})
    return ax


# ── vector data ─────────────────────────────────────────────────────────────

def dots(self, field: str, size: float, seed: Optional[int] = None, ax: Any = None,
         **kwargs: Any) -> Any:
    """
    Add the dots of a dot-density map to a plot.

    Parameters
    ----------
    field : str
        The name of a numeric attribute.
    size : float
        The value that is represented by a dot.
    seed : int, optional
        Seed for the random locations.
    ax : matplotlib Axes, optional
        The default is the current plot.
    **kwargs
        Additional arguments for :meth:`points`

    Returns
    -------
    SpatVector
        The dots.
    """
    if size <= 0:
        raise ValueError("[dots] size must be positive")
    d = np.round(np.nan_to_num(np.asarray(self[field], dtype=float)) / size).astype(int)
    keep = np.flatnonzero(d > 0)
    if len(keep) == 0:
        raise ValueError("[dots] size is too large: there are no dots")
    x = self[keep.tolist()]
    s = x.spat_sample(d[keep].tolist() if len(keep) > 1 else int(d[keep][0]), seed=seed)
    s.points(ax=ax, **{"cex": 0.5, **kwargs})
    return s


def inext(self, e: Any, y: Any = None, gap: Any = 0) -> Any:
    """
    Move and rescale geometries such that they fit in an extent, to make an
    inset map.

    Parameters
    ----------
    e : SpatExtent
        The extent for the inset.
    y : SpatVector, optional
        If used, this object is moved and rescaled in the same way as *self*,
        and returned.
    gap : float or two floats
        The space between the geometries and the extent.

    Returns
    -------
    SpatVector
    """
    import tappa as pt
    g = np.resize(np.atleast_1d(gap), 2)
    e = pt.ext(e)
    x0, x1, y0, y1 = e.xmin + g[0], e.xmax - g[0], e.ymin + g[1], e.ymax - g[1]
    if x1 <= x0 or y1 <= y0:
        raise ValueError("[inext] the gap is too large")
    ex = self.extent
    fx, fy = (x1 - x0) / (ex.xmax - ex.xmin), (y1 - y0) / (ex.ymax - ex.ymin)
    z = (self if y is None else y).shift(x0 - ex.xmin, y0 - ex.ymin)
    return z.rescale(fx, fy, x0=x0, y0=y0)


def inset(self, loc: str = "topleft", scale: float = 0.2, background: Optional[str] = "white",
          perimeter: bool = True, box: Any = None, offset: float = 0.1, ax: Any = None,
          **kwargs: Any) -> Any:
    """
    Add an inset map to a plot.

    Parameters
    ----------
    loc : str
        The location: "topleft", "top", "topright", "left", "center", "right",
        "bottomleft", "bottom", or "bottomright".
    scale : float
        The size of the inset, relative to the width of the plot.
    background : str or None
        The background color.
    perimeter : bool
        Draw a line around the inset.
    box : SpatExtent, optional
        Extent to show as a red rectangle on the inset, for example the extent
        of the main map.
    offset : float
        The size of the margin in the inset, as fraction.
    ax : matplotlib Axes, optional
        The default is the current plot.
    **kwargs
        Additional arguments for :meth:`plot`

    Returns
    -------
    matplotlib Axes of the inset
    """
    import tappa as pt
    ax = _plt().gca() if ax is None else ax
    v = [i for i in ("top", "bottom") if i in loc]
    h = [i for i in ("left", "right") if i in loc]
    if loc not in ("".join(v + h), "center"):
        raise ValueError(f"[inset] unknown location {loc!r}")
    ax.figure.canvas.draw()
    bb = ax.get_window_extent()
    e = self.extent
    ratio = (e.ymax - e.ymin) * _aspect(self) / (e.xmax - e.xmin) * bb.width / bb.height
    w, t = scale, scale * ratio
    x0 = {"left": 0.0, "right": 1 - w}.get(h[0] if h else "", 0.5 - w / 2)
    y0 = {"bottom": 0.0, "top": 1 - t}.get(v[0] if v else "", 0.5 - t / 2)
    a = ax.inset_axes([x0, y0, w, t], zorder=5)
    if hasattr(self, "nlyr"):
        image(self, ax=a, **{**kwargs, "aspect": "auto"})
    else:
        self.plot(ax=a, **kwargs)
    a.set_aspect("auto")
    mx, my = (e.xmax - e.xmin) * offset / 2, (e.ymax - e.ymin) * offset / 2
    a.set_xlim(e.xmin - mx, e.xmax + mx)
    a.set_ylim(e.ymin - my, e.ymax + my)
    a.set(xticks=[], yticks=[], title="", xlabel="", ylabel="")
    if background is None:
        a.patch.set_alpha(0)
    else:
        a.set_facecolor(background)
    for s in a.spines.values():
        s.set_visible(perimeter)
    if box is not None:
        b = pt.ext(box)
        a.plot([b.xmin, b.xmax, b.xmax, b.xmin, b.xmin], [b.ymin, b.ymin, b.ymax, b.ymax, b.ymin],
               color="red", linewidth=1)
    return a


def plot_extent(self, ax: Any = None, **kwargs: Any) -> Any:
    """
    Plot the extent as a rectangle, or add it to a plot.

    Parameters
    ----------
    ax : matplotlib Axes, optional
        Axes to add the rectangle to.
    **kwargs
        Additional arguments for :meth:`tappa.SpatVector.plot`

    Returns
    -------
    matplotlib Axes
    """
    v = self.as_polygons()
    return v.plot(**kwargs) if ax is None else v.polys(ax=ax, **{"facecolor": "none", **kwargs})


# ── map elements ────────────────────────────────────────────────────────────

def _position(xy: Any, ax: Any, dx: float, dy: float):
    """Data coordinates of the lower left corner of a box with size dx, dy"""
    (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    if not isinstance(xy, str):
        return float(xy[0]), float(xy[1])
    px, py = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    ok = ["bottomleft", "bottom", "bottomright", "left", "right", "topleft", "top", "topright"]
    if xy not in ok:
        raise ValueError(f"xy must be a coordinate pair or one of: {', '.join(ok)}")
    x = x0 + px if "left" in xy else x1 - px - dx if "right" in xy else (x0 + x1 - dx) / 2
    y = y0 + py if "bottom" in xy else y1 - py - dy if "top" in xy else (y0 + y1 - dy) / 2
    return x, y


def _outline(on: bool, width: float = 3) -> dict:
    from matplotlib import patheffects as pe
    return {"path_effects": [pe.withStroke(linewidth=width, foreground="white")]} if on else {}


def halo(x: Any, y: Any, labels: Any, col: str = "black", hc: str = "white", hw: float = 0.1,
         ax: Any = None, **kwargs: Any) -> Any:
    """
    Add text with a halo (outline) to a plot.

    Parameters
    ----------
    x, y : float or sequence of float
        The coordinates.
    labels : str or sequence of str
    col, hc : str
        The color of the text and of the halo.
    hw : float
        The width of the halo, relative to the size of the text.
    ax : matplotlib Axes, optional
        The default is the current plot.
    **kwargs
        Additional arguments for ``matplotlib.axes.Axes.text``

    Returns
    -------
    matplotlib Axes
    """
    from matplotlib import patheffects as pe
    ax = _plt().gca() if ax is None else ax
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    labels = [labels] * len(x) if isinstance(labels, str) else list(labels)
    for i, j, k in zip(x, y, labels):
        t = ax.text(i, j, str(k), **{"color": col, "ha": "center", "va": "center", **kwargs})
        t.set_path_effects([pe.withStroke(linewidth=2 * hw * t.get_fontsize(), foreground=hc)])
    return ax


def sbar(d: Optional[float] = None, xy: Any = "bottomleft", type: str = "line", divs: int = 2,
         below: str = "", lonlat: Optional[bool] = None, labels: Optional[Sequence[str]] = None,
         lwd: float = 2, scaleby: float = 1, halo: bool = True, col: str = "black",
         fill: Sequence[str] = ("black", "white"), ax: Any = None, **kwargs: Any) -> Any:
    """
    Add a scale bar to a map.

    Parameters
    ----------
    d : float, optional
        The length of the bar, in the units of the map; or in km for
        longitude/latitude. By default about 1/6 of the width of the map.
    xy : str or two floats
        The location, such as "bottomleft"; or the coordinates.
    type : str
        "line" or "bar".
    divs : int
        The number of divisions of a bar: 2 or 4.
    below : str
        Text to add below the bar, such as "kilometer".
    lonlat : bool, optional
        Does the map have longitude/latitude coordinates? By default this is
        guessed from the coordinates.
    labels : sequence of str, optional
        One label; or three labels, for the start, middle and end of the bar.
    lwd : float
        The width of the line.
    scaleby : float
        Divide the numbers of the labels by this number. For example, use 1000
        to show km for a map in m.
    halo : bool
        Add a white outline.
    col : str
        The color of the text.
    fill : two colors
        The colors of the bar.
    ax : matplotlib Axes, optional
        The default is the current plot.
    **kwargs
        Additional arguments for the text

    Returns
    -------
    matplotlib Axes
    """
    from matplotlib.patches import Rectangle
    if type not in ("line", "bar"):
        raise ValueError("[sbar] type must be 'line' or 'bar'")
    ax = _plt().gca() if ax is None else ax
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    (x0, x1), (y0, y1) = sorted(xlim), sorted(ylim)
    if lonlat is None:
        lonlat = x0 > -300 and x1 < 300 and y0 > -200 and y1 < 200
    km = 111.31949 * np.cos(np.radians(np.clip((y0 + y1) / 2, -89, 89))) if lonlat else 1.0
    if d is None:
        d = (x1 - x0) / 6 * km
        if lonlat:
            d = max(1, 5 * round(d / 5))
        else:
            d = float(f"{d:.1g}")
    dd = d / km
    h = 0.012 * (y1 - y0) if type == "bar" else 0.0
    x, y = _position(xy, ax, dd, h)
    if below and isinstance(xy, str) and "bottom" in xy:
        y += 0.04 * (y1 - y0)
    if type == "line":
        ax.plot([x, x + dd], [y, y], color=fill[0], linewidth=lwd, solid_capstyle="butt",
                scalex=False, scaley=False, zorder=6, **_outline(halo, lwd + 2))
    else:
        n = 2 if divs <= 2 else 4
        for i in range(n):
            ax.add_patch(Rectangle((x + i * dd / n, y), dd / n, h, facecolor=fill[i % 2],
                                   edgecolor="black", linewidth=0.7, zorder=6))
    if labels is None:
        v = d / scaleby
        if type == "line" and divs <= 2:
            labels = ["", f"{v:g}", ""]
        else:
            labels = ["0", "" if divs <= 2 else f"{round(v / 2, 1):g}", f"{v:g}"]
    else:
        labels = [labels] if isinstance(labels, str) else [str(i) for i in labels]
        if len(labels) == 1:
            labels = ["", labels[0], ""]
    txt = {"color": col, "ha": "center", "textcoords": "offset points", "zorder": 7,
           **_outline(halo, 2.5), **kwargs}
    for i, k in enumerate(labels):
        if k:
            ax.annotate(k, (x + i * dd / 2, y + h), xytext=(0, 3), va="bottom", **txt)
    if below:
        ax.annotate(below, (x + dd / 2, y), xytext=(0, -4), va="top", **txt)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return ax


def north(xy: Any = "topright", label: str = "N", angle: float = 0, d: Optional[float] = None,
          ax: Any = None, **kwargs: Any) -> Any:
    """
    Add a north arrow to a map.

    Parameters
    ----------
    xy : str or two floats
        The location, such as "topright"; or the coordinates of the center.
    label : str
    angle : float
        The angle of the arrow (degrees, clockwise).
    d : float, optional
        The length of the arrow, in the units of the map. By default 14% of the
        height of the map.
    ax : matplotlib Axes, optional
        The default is the current plot.
    **kwargs
        Additional arguments for the arrow: "color", "linewidth", ...

    Returns
    -------
    matplotlib Axes
    """
    ax = _plt().gca() if ax is None else ax
    y0, y1 = sorted(ax.get_ylim())
    d = 0.14 * (y1 - y0) if d is None else d
    x, y = _position(xy, ax, 0, d)
    if isinstance(xy, str):
        y += d / 2
    asp = ax.get_aspect()
    asp = 1.0 if asp == "auto" else float(asp)
    dx, dy = d / 2 * np.sin(np.radians(angle)) * asp, d / 2 * np.cos(np.radians(angle))
    ax.annotate("", (x + dx, y + dy), xytext=(x - dx, y - dy), zorder=6, arrowprops={
        "arrowstyle": "->", "color": "black", "linewidth": 1.5, "shrinkA": 0, "shrinkB": 0,
        **_outline(True), **kwargs})
    if label:
        ax.text(x, y, label, ha="center", va="center", zorder=7, **_outline(True, 4))
    return ax
