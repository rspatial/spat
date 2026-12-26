"""
focal.py — focal (moving-window) statistics and focal matrices.
"""
from __future__ import annotations
from typing import Callable, List, Sequence, Union
import warnings

import numpy as np

from .._terra import SpatRaster, SpatOptions
from ._helpers import messages, spatoptions



def _opt() -> SpatOptions:
    return SpatOptions()


# ---------------------------------------------------------------------------
# focal matrix helpers
# ---------------------------------------------------------------------------

def focal_mat(
    x: Union[SpatRaster, float, Sequence[float]],
    d: Union[float, Sequence[float]],
    type: str = "circle",
    fill_na: bool = False,
) -> np.ndarray:
    """
    Make a matrix with weights for :meth:`SpatRaster.focal`. The sum of the weights is 1.

    Parameters
    ----------
    x : SpatRaster, or one or two numbers
        A raster; or its resolution.
    d : float, or two floats
        The size, in the units of the coordinates of *x*. For ``"circle"``: the
        radius. For ``"Gauss"``: sigma, and optionally the radius (the default is
        three times sigma). For ``"rectangle"``: the radius (half of the width) in
        the x and y direction.
    type : str
        ``"circle"``, ``"Gauss"`` or ``"rectangle"``.
    fill_na : bool
        For ``"circle"``: use NaN instead of zero for the cells outside of the circle?

    Returns
    -------
    numpy.ndarray
    """
    if isinstance(x, SpatRaster):
        rx, ry = (float(i) for i in x.res())
    else:
        rx, ry = np.resize(np.asarray(x, dtype=float), 2)
    d = [float(i) for i in np.atleast_1d(d)]
    kind = type.lower()
    if kind not in ("circle", "gauss", "rectangle"):
        raise ValueError("focal_mat: type must be 'circle', 'Gauss' or 'rectangle'")
    if len(d) not in (1, 2):
        raise ValueError("focal_mat: d must be one or two numbers")

    if kind == "circle":
        size = (d[0], d[0])
    elif kind == "gauss":
        size = (d[-1], d[-1]) if len(d) == 2 else (3 * d[0], 3 * d[0])
    else:
        size = (d[0], d[-1])
    # number of cells on each side of the central cell
    nx, ny = int(np.floor(size[0] / rx)), int(np.floor(size[1] / ry))
    dx, dy = np.meshgrid(np.arange(-nx, nx + 1) * rx, np.arange(-ny, ny + 1) * ry)

    if kind == "circle":
        m = (np.sqrt(dx**2 + dy**2) <= d[0]).astype(float)
    elif kind == "gauss":
        m = np.exp(-(dx**2 + dy**2) / (2 * d[0] ** 2))
    else:
        m = np.ones(dx.shape)
    m = m / m.sum()
    if fill_na and kind == "circle":
        m[m <= 0] = np.nan
    return m


# ---------------------------------------------------------------------------
# focal
# ---------------------------------------------------------------------------

_FOCAL_FUNS = {
    "sum", "mean", "median", "modal", "min", "max", "prod", "any", "all",
    "count", "sd", "std", "first",
}


def _na_policy_to_cpp(na_policy: str, na_rm: bool) -> tuple[bool, bool, bool]:
    """
    Map Python ``na_policy`` / ``na_rm`` to C++ ``focal`` (narm, naonly, naomit).
    Mirrors ``R/focal.R`` (``na.policy`` / ``na.rm``).
    """
    p = na_policy.lower()
    if p not in ("all", "only", "omit"):
        raise ValueError("na_policy must be one of 'all', 'only', 'omit'")
    naonly = p == "only"
    naomit = p == "omit"
    if naonly:
        narm = True
    else:
        narm = bool(na_rm)
    return narm, naonly, naomit


def focal(
    x: SpatRaster,
    w: Union[int, List, np.ndarray] = 3,
    fun: Union[str, Callable] = "sum",
    *,
    na_rm: bool = False,
    fillvalue: float = float("nan"),
    expand: bool = False,
    na_policy: str = "all",
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a focal (moving-window) function to *x*.

    Parameters
    ----------
    x : SpatRaster
    w : int, list, or array
        Window definition.  An integer is treated as a square window of
        that size; a 2-element list [rows, cols] defines a rectangular
        window; a 2-D array defines a weighted focal filter.
    fun : str or callable
        Aggregation function.  Built-in shortcuts: ``"sum"``, ``"mean"``,
        ``"median"``, ``"min"``, ``"max"``, ``"sd"``, ``"modal"``, …
    na_rm : bool
        Ignore NA values.
    fillvalue : float
        Value to use for cells outside the raster border.
    expand : bool
        Expand the output to accommodate window overlap.
    na_policy : str
        ``"all"`` (default; compute a value for all cells), ``"only"``
        (only for cells that are NA), or ``"omit"`` (only for cells that are
        not NA).
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if isinstance(w, (int, float)):
        wmat = [int(w), int(w)]
        wvals = [1.0] * (int(w) ** 2)
    elif isinstance(w, (list, tuple)) and all(isinstance(v, (int, float)) for v in w) and len(w) <= 2:
        r, c = (int(w[0]), int(w[1])) if len(w) == 2 else (int(w[0]), int(w[0]))
        wmat = [r, c]
        wvals = [1.0] * (r * c)
    else:
        arr = np.asarray(w, dtype=float)
        if arr.ndim != 2:
            raise ValueError("w must be a scalar, 2-element list, or 2-D array")
        wmat = [int(arr.shape[0]), int(arr.shape[1])]
        wvals = arr.ravel(order="C").tolist()

    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    if txt in _FOCAL_FUNS:
        opt = spatoptions(filename, overwrite)
        narm, naonly, naomit = _na_policy_to_cpp(na_policy, na_rm)
        xc = x.focal2(wmat, wvals, fillvalue, narm, naonly, naomit, txt, expand, opt
        )
        return messages(xc, "focal")

    if not callable(fun):
        raise ValueError(f"Unknown focal function: {fun!r}")

    if expand:
        raise ValueError("focal: expand=True is only available for built-in functions")
    policy = na_policy.lower()
    _na_policy_to_cpp(policy, na_rm)  # check
    from .app import _rast_from_cells
    from .names import _cpp_layer_names
    from .values import focal_values

    weights = np.asarray(wvals, dtype=float)
    use = ~np.isnan(weights)
    opt = _opt()
    out, nout = [], 1
    for i in range(x.nlyr()):
        lyr = x.subset([i], opt)
        v = focal_values(lyr, wmat, 0, x.nrow(), fillvalue)
        old = v[:, (wmat[0] // 2) * wmat[1] + wmat[1] // 2]
        v = v[:, use] * weights[use]
        if na_rm:
            r = [fun(row[~np.isnan(row)]) if not np.isnan(row).all() else None for row in v]
            nout = max([1] + [np.size(j) for j in r if j is not None])
            r = [np.full(nout, np.nan) if j is None else np.ravel(j) for j in r]
        else:
            r = [np.ravel(fun(row)) for row in v]
        r = np.array(r, dtype=float).reshape(len(v), -1)
        if policy != "all":
            keep = ~np.isnan(old) if policy == "only" else np.isnan(old)
            r[keep] = old[keep][:, None]
        out.append(r)
    out = np.hstack(out)
    nms = _cpp_layer_names(x) if out.shape[1] == x.nlyr() else None
    return _rast_from_cells(x, out, filename, overwrite, names=nms)


# ---------------------------------------------------------------------------
# focal3d
# ---------------------------------------------------------------------------

_FOCAL3D_FUNS = {
    "sum": lambda v: np.nansum(v, axis=1),
    "mean": lambda v: np.nanmean(v, axis=1),
    "median": lambda v: np.nanmedian(v, axis=1),
    "min": lambda v: np.nanmin(v, axis=1),
    "max": lambda v: np.nanmax(v, axis=1),
    "prod": lambda v: np.nanprod(v, axis=1),
    "sd": lambda v: np.nanstd(v, axis=1, ddof=1),
    "std": lambda v: np.nanstd(v, axis=1),
}


def focal3d(
    x: SpatRaster,
    w: Union[int, List[int]] = 3,
    fun: Union[str, Callable] = "mean",
    *,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    3-D focal function across rows, columns, and layers.

    The output has ``nlyr(x) - w[0] + 1`` layers, one for each position of the
    window for which all its layers exist.

    Parameters
    ----------
    x : SpatRaster
    w : int or list [nlyr_window, nrow_window, ncol_window]
        The number of rows and columns must be odd.  A single number is used
        for all three dimensions.
    fun : str or callable
        One of ``"sum"``, ``"mean"``, ``"median"``, ``"min"``, ``"max"``,
        ``"prod"``, ``"sd"``, ``"std"``; or a function that gets a 1-D array
        with the values in the window and returns a single number.
    na_rm : bool
        Ignore NA values.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if isinstance(w, (int, np.integer)):
        w = [w, w, w]
    if len(w) != 3:
        raise ValueError("w must have three elements [nlyr, nrow, ncol]")
    wl, wr, wc = (int(i) for i in w)
    nl = x.nlyr()
    if not 1 <= wl <= nl:
        raise ValueError("focal3d: the number of layers in w must be between 1 and nlyr(x)")
    if wr < 1 or wc < 1 or wr % 2 == 0 or wc % 2 == 0:
        raise ValueError("focal3d: w must be odd sized in rows and columns")
    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    f = _FOCAL3D_FUNS.get(txt)
    if f is None and not callable(fun):
        raise ValueError(
            f"focal3d: unknown function {fun!r}; use one of "
            f"{sorted(_FOCAL3D_FUNS)} or a function")

    from .app import _rast_from_cells
    from .values import focal_values

    def window(i):
        return focal_values(x.subset([i], _opt()), [wr, wc], 0, x.nrow())

    win = [window(i) for i in range(wl)]
    out = []
    for i in range(nl - wl + 1):
        if i > 0:
            win = win[1:] + [window(i + wl - 1)]
        v = np.concatenate(win, axis=1)
        ok = ~np.isnan(v)
        res = np.full(v.shape[0], np.nan)
        if f is not None:
            # NA if there are no values (or if any is NA and na_rm is False)
            use = ok.any(axis=1) if na_rm else ok.all(axis=1)
            if use.any():
                with warnings.catch_warnings():
                    # sd of a single value
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res[use] = f(v[use])
        else:
            for j in range(v.shape[0]):
                z = v[j][ok[j]] if na_rm else v[j]
                if z.size > 0:
                    res[j] = fun(z)
        out.append(res)
    return _rast_from_cells(x, np.column_stack(out), filename, overwrite)
