"""Moving windows with several layers, and windows around points"""
from __future__ import annotations

from typing import Any, Callable, List, Union

import numpy as np
import pandas as pd

from ._util import raster, spatoptions, template, write_blocks


# ── focal_pairs and focal_reg ───────────────────────────────────────────────

def _window(w: Any, caller: str):
    """The weights of all cells, the cells to use, and their weights (or None)."""
    w = np.asarray(w, dtype=float)
    if w.ndim < 2:
        size = [int(i) for i in np.resize(w, 2)]
        if min(size) < 1:
            raise ValueError(f"[{caller}] w must be positive")
        w = np.ones(size)
    m = np.where(w == 0, np.nan, w)
    use = ~np.isnan(m.ravel())
    weights = m.ravel()[use]
    if len(weights) < 2:
        raise ValueError(f"[{caller}] the window must have at least two cells")
    return m, use, weights if (weights != 1).any() else None


def focal_pairs(
    self,
    w: Any = 3,
    fun: Union[str, Callable] = "pearson",
    *,
    na_rm: bool = False,
    fillvalue: float = float("nan"),
    filename: str = "",
    overwrite: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Compute a value for the cells in a moving window of two subsequent layers,
    such as the correlation.

    Parameters
    ----------
    w : int, two ints, or matrix
        The window: its size (rows, columns) or a matrix. Cells of the matrix
        that are zero or missing are not used. If the other numbers are not
        all 1, they are used as weights.
    fun : str or callable
        "pearson" for the correlation coefficient; or a function of two arrays
        with the values of the first and the second layer. If there are
        weights, it must also have an argument ``weights``.
    na_rm : bool
        Ignore missing values (only for "pearson").
    fillvalue : float
        The value of the cells outside of the raster.
    filename : str
    overwrite : bool
    **kwargs
        Additional arguments for *fun*.

    Returns
    -------
    SpatRaster
        With one layer less than the input (if *fun* returns a single number).
    """
    if self.nlyr < 2:
        raise ValueError("[focal_pairs] the raster must have at least two layers")
    w, use, weights = _window(w, "focal_pairs")
    if str(fun).lower() == "pearson":
        return raster(self._ptr.focalPairs(
            w.ravel(), *w.shape, "pearson", bool(na_rm), float(fillvalue),
            spatoptions(filename, overwrite)), "focal_pairs")
    if not callable(fun):
        raise ValueError("[focal_pairs] fun must be 'pearson' or a function")
    size = list(w.shape)
    if weights is not None:
        kwargs = {**kwargs, "weights": weights}
    lyrs = list(self)
    k = int(use.sum())
    nout = np.size(fun(np.arange(1.0, k + 1), np.arange(k, 0.0, -1), **kwargs))

    def values(row, nr):
        out = []
        b = lyrs[0].focal_values(size, row, nr, fillvalue)[:, use]
        for lyr in lyrs[1:]:
            a, b = b, lyr.focal_values(size, row, nr, fillvalue)[:, use]
            v = np.array([np.ravel(fun(i, j, **kwargs)) for i, j in zip(a, b)], dtype=float)
            out.append(v.reshape(len(a), -1))
        return np.hstack(out)

    out = template(self, (self.nlyr - 1) * nout)
    return write_blocks(out, values, filename, overwrite, n=int(use.sum()) + 2,
                        sources=self.sources)


def focal_reg(
    self,
    w: Any = 3,
    fun: Union[str, Callable] = "ols",
    *,
    intercept: bool = True,
    na_rm: bool = False,
    fillvalue: float = float("nan"),
    filename: str = "",
    overwrite: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Local regression: fit a model with the cells in a moving window. The first
    layer is the dependent variable, the other layers are the independent
    variables.

    Parameters
    ----------
    w : int, two ints, or matrix
        The window; see :meth:`focal_pairs`.
    fun : str or callable
        "ols" for ordinary least squares (weighted if *w* has weights); or a
        function with arguments ``x`` (matrix, cells x variables) and ``y``
        (array), and ``weights`` if there are weights. It returns the
        coefficients.
    intercept : bool
        Include an intercept (only for "ols").
    na_rm : bool
        Ignore cells with missing values (only for "ols").
    fillvalue : float
        The value of the cells outside of the raster.
    filename : str
    overwrite : bool
    **kwargs
        Additional arguments for *fun*.

    Returns
    -------
    SpatRaster with the regression coefficients
    """
    if self.nlyr < 2:
        raise ValueError("[focal_reg] the raster must have at least two layers")
    w, use, weights = _window(w, "focal_reg")
    if str(fun).lower() == "ols":
        nms = (["intercept"] if intercept else []) + self.names[1:]
        return raster(self._ptr.focalReg(
            w.ravel(), *w.shape, bool(intercept), bool(na_rm), float(fillvalue), nms,
            spatoptions(filename, overwrite)), "focal_reg")
    if not callable(fun):
        raise ValueError("[focal_reg] fun must be 'ols' or a function")
    size, k = list(w.shape), int(use.sum())
    if weights is not None:
        kwargs = {**kwargs, "weights": weights}
    rng = np.random.default_rng(0)
    nout = np.size(fun(rng.random((k, self.nlyr - 1)), rng.random(k), **kwargs))
    lyrs = list(self)

    def values(row, nr):
        v = [i.focal_values(size, row, nr, fillvalue)[:, use] for i in lyrs]
        x = np.stack(v[1:], axis=2)
        return np.array([np.ravel(fun(x[i], v[0][i], **kwargs)) for i in range(len(v[0]))])

    return write_blocks(template(self, nout), values, filename, overwrite, n=k + 2,
                        sources=self.sources)


# ── points ──────────────────────────────────────────────────────────────────

def _points(y: Any, field: Any, caller: str) -> np.ndarray:
    """Matrix with x, y, and value"""
    from ..vector import SpatVector
    if isinstance(y, SpatVector):
        if not y.is_points:
            raise ValueError(f"[{caller}] the SpatVector must have points")
        if field is None:
            raise ValueError(f"[{caller}] argument 'field' is missing")
        z = y[field] if isinstance(field, str) else np.resize(np.asarray(field, dtype=float), y.nrow)
        return np.column_stack([y.crds(), np.asarray(z, dtype=float)])
    if isinstance(y, pd.DataFrame) and field is not None:
        y = np.column_stack([y.iloc[:, :2], y[field]])
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[1] != 3:
        raise ValueError(f"[{caller}] expecting a matrix with three columns (x, y, value)")
    return y


def _radius(r: Any, caller: str) -> List[float]:
    r = [float(i) for i in np.atleast_1d(r)]
    if len(r) == 1:
        return [r[0], r[0], 0.0]
    if len(r) == 2:
        return r + [0.0]
    if len(r) == 3:
        return r[:2] + [r[2] % 360]
    raise ValueError(f"[{caller}] the radius should have one, two or three numbers")


def _rasterize_window(x, p, algo, pars, filename, overwrite, caller):
    return raster(x._ptr.rasterizeWindow(
        p[:, 0].tolist(), p[:, 1].tolist(), p[:, 2].tolist(), algo, [float(i) for i in pars],
        spatoptions(filename, overwrite)), caller)


def interp_near(
    self, y: Any, field: Any = None, radius: Any = None, *, interpolate: bool = False,
    fill: float = float("nan"), filename: str = "", overwrite: bool = False,
) -> Any:
    """
    Nearest neighbor interpolation of points.

    Parameters
    ----------
    y : SpatVector, array, or DataFrame
        Points; or a matrix with three columns: x, y, and value.
    field : str or array-like
        The name of the attribute to interpolate, or the values. Only for a
        SpatVector.
    radius : float, or sequence of two or three floats
        The radius of the circle to search; or the two radii of an ellipse, and
        its rotation (degrees).
    interpolate : bool
        Use linear interpolation between the points (with triangles) instead of
        the nearest point.
    fill : float
        Value of cells for which there are no points.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if radius is None:
        raise ValueError("[interp_near] argument 'radius' is missing")
    p = _points(y, field, "interp_near")
    if interpolate:
        algo, pars = "linear", [np.atleast_1d(radius)[0], fill]
    else:
        algo, pars = "nearest", _radius(radius, "interp_near") + [fill]
    return _rasterize_window(self, p, algo, pars, filename, overwrite, "interp_near")


def interp_idw(
    self, y: Any, field: Any = None, radius: Any = None, *, power: float = 2, smooth: float = 0,
    max_points: float = float("inf"), min_points: int = 1, near: bool = True,
    fill: float = float("nan"), filename: str = "", overwrite: bool = False,
) -> Any:
    """
    Inverse distance weighted interpolation of points.

    Parameters
    ----------
    y : SpatVector, array, or DataFrame
        Points; or a matrix with three columns: x, y, and value.
    field : str or array-like
        The name of the attribute to interpolate, or the values. Only for a
        SpatVector.
    radius : float, or sequence of two or three floats
        The radius of the circle to search. If ``near=False``, this can also be
        the two radii of an ellipse, and its rotation (degrees).
    power : float
        The power of the distance.
    smooth : float
        Smoothing parameter.
    max_points, min_points : int
        The maximum and minimum number of points to use for a cell.
    near : bool
        Use the points that are nearest, if there are more than *max_points*.
    fill : float
        Value of cells for which there are not enough points.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if radius is None:
        raise ValueError("[interp_idw] argument 'radius' is missing")
    p = _points(y, field, "interp_idw")
    if near:
        algo = "invdistpownear"
        pars = [power, smooth, np.atleast_1d(radius)[0], max_points, min_points, fill]
    else:
        algo = "invdistpow"
        pars = [power, smooth, *_radius(radius, "interp_idw"), max_points, min_points, fill]
    return _rasterize_window(self, p, algo, pars, filename, overwrite, "interp_idw")


def rasterize_win(
    self, y: Any, field: Any, fun: Union[str, Callable], pars: Any, win: str = "circle", *,
    cvars: bool = False, min_points: int = 1, fill: float = float("nan"),
    filename: str = "", overwrite: bool = False, **kwargs: Any,
) -> Any:
    """
    Summarize the values of the points that are in a window around each cell.

    Parameters
    ----------
    y : SpatRaster
        Template for the output.
    field : str, sequence of str, or array-like
        The name(s) of the attribute(s), or the values, to use.
    fun : str or callable
        "count", "sum", "mean", "median", "min", "max", "std" or another name
        that pandas understands; "distto" (the mean distance to the points) or
        "distbetween" (the mean distance between the points); or a function that
        gets a pandas.Series with the values.
    pars : float, or sequence of two or three floats
        The size of the window. For a "circle" or "buffer" the radius; for an
        "ellipse" the two radii, and its rotation (degrees); for a "rectangle"
        the height and width, and its rotation.
    win : str
        "circle", "ellipse", "rectangle" (around the center of the cell) or
        "buffer" (around the entire cell).
    cvars : bool
        Use the variables together: *fun* gets a DataFrame with a column for
        each field.
    min_points : int
        The minimum number of points for a cell to get a value.
    fill : float
        The value of the other cells.
    filename : str
    overwrite : bool
    **kwargs
        Additional arguments for *fun*.

    Returns
    -------
    SpatRaster
    """
    import spat
    if not self.is_points:
        raise ValueError("[rasterize_win] the SpatVector must have points")
    win = win.lower()
    if win not in ("circle", "ellipse", "rectangle", "buffer"):
        raise ValueError(f"[rasterize_win] unknown window {win!r}")
    if isinstance(field, str):
        z = pd.DataFrame({field: self[field]})
    elif all(isinstance(i, str) for i in np.atleast_1d(field)):
        z = pd.DataFrame({i: self[i] for i in field})
    else:
        z = pd.DataFrame({"field": np.resize(np.asarray(field), self.nrow)})
    size = _radius(pars, "rasterize_win")
    if win in ("circle", "buffer"):
        size = [size[0], size[0], 0.0]
    if fun == "count":
        fill = 0.0
    wp = size + [float(min_points), float(fill)]
    xy = np.asarray(self.crds(), dtype=float)

    if isinstance(fun, str) and fun in ("distto", "distbetween"):
        if win not in ("circle", "ellipse"):
            raise ValueError(f"[rasterize_win] {fun!r} is only available for a circle or ellipse")
        p = np.column_stack([xy, np.zeros(len(xy))])
        return _rasterize_window(y, p, fun, wp, filename, overwrite, "rasterize_win")

    cvars = cvars and z.shape[1] > 1
    lonlat_buffer = win == "buffer" and y.is_lonlat
    # the same as in pandas: "std" is the sample standard deviation
    txt = {"std": "sd"}.get(fun, fun) if isinstance(fun, str) else ""
    if (txt in ("count", "sum", "mean", "median", "min", "max", "sd", "prod", "first")
            and not (cvars or kwargs or lonlat_buffer)
            and all(z[c].dtype.kind in "biuf" for c in z) and not z.isna().any(axis=None)):
        cols = [z.iloc[:, i].to_numpy(dtype=float) for i in range(z.shape[1])]
        out = template(y, len(cols), list(z.columns))
        return raster(out._ptr.rasterizeWin(xy[:, 0], xy[:, 1], cols, win, wp, txt, True,
                                            spatoptions(filename, overwrite)), "rasterize_win")

    def summarize(cell, pnt):
        """One row for each cell in *cell*"""
        g = z.iloc[pnt].reset_index(drop=True).groupby(np.asarray(cell), sort=True)
        if isinstance(fun, str):
            return getattr(g, fun)(**kwargs)
        keys, out = [], []
        for k, d in g:
            keys.append(k)
            if cvars:
                out.append(np.ravel(fun(d, **kwargs)))
            else:
                out.append(np.concatenate([np.ravel(fun(d[c], **kwargs)) for c in d.columns]))
        return pd.DataFrame(np.array(out, dtype=float), index=keys)

    if isinstance(fun, str):
        nms, nl = list(z.columns), z.shape[1]
    else:
        t = summarize(np.zeros(min(5, len(z)), dtype=int), np.arange(min(5, len(z))))
        nl = t.shape[1]
        nms = list(z.columns) if nl == z.shape[1] and not cvars else None
    out = template(y, nl, nms)
    empty = template(y, 1)
    e, hy = y.extent, y.yres / 2
    pts = spat.vect(xy, type="points", crs=self.crs) if lonlat_buffer else None
    px, py, pid = xy[:, 0].tolist(), xy[:, 1].tolist(), np.arange(len(xy), dtype=float).tolist()

    def values(row, nr):
        ys = empty.y_from_row([row, row + nr - 1])
        rb = empty.crop(spat.ext(e.xmin, e.xmax, ys[1] - hy, ys[0] + hy))
        if lonlat_buffer:
            b = rb.init("cell").as_polygons(aggregate=False).buffer(size[0])
            pairs = np.asarray(b.relate(pts, "intersects", pairs=True)).reshape(-1, 2)
            cell, pnt = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
        else:
            f = {"rectangle": rb._ptr.winrect, "buffer": rb._ptr.winbuffer}.get(win, rb._ptr.wincircle)
            cell, pnt = f(px, py, pid, wp, spatoptions())
            cell, pnt = np.asarray(cell, dtype=int), np.asarray(pnt, dtype=int)
        v = np.full((rb.ncell, nl), float(fill))
        if len(cell):
            n = np.bincount(cell, minlength=rb.ncell)
            keep = n[cell] >= min_points
            if keep.any():
                s = summarize(cell[keep], pnt[keep])
                v[np.asarray(s.index, dtype=int)] = s.to_numpy(dtype=float)
        return v

    return write_blocks(out, values, filename, overwrite, n=12)
