"""
High-level functions mirroring R ``terra`` generics.

Each function corresponds closely to the same-named R generic so that R
workflows translate with minimal renaming.  The underlying C++ methods are
called directly on the pybind11-bound objects; no R S4 dispatch needed.
"""

from __future__ import annotations

import numpy as np
from typing import Any, List, Optional, Sequence, Union

from ._helpers import messages, set_options, use_wopt
from .._terra import SpatExtent, SpatOptions, SpatRaster, SpatVector


def _opt(filename: str = "", **kw: Any) -> SpatOptions:
    """Create a SpatOptions, applying common keyword overrides."""
    opt = SpatOptions()
    if filename:
        opt.filenames = [filename]
    set_options(opt, kw)
    return use_wopt(opt, filename)


# ── Dimensions ───────────────────────────────────────────────────────────────

def nrow(x: Any) -> int:
    """Number of rows."""
    return x.nrow()


def ncol(x: Any) -> int:
    """Number of columns."""
    return x.ncol()


def nlyr(x: Any) -> int:
    """Number of layers."""
    return x.nlyr()


def ncell(x: Any) -> int:
    """Total number of cells (``nrow * ncol``) as a Python ``int``.

    The C++ ``SpatRaster::ncell()`` returns a ``double`` (computed as
    ``(double)nrow() * (double)ncol()``) and so silently loses precision
    once the product exceeds 2**53. For ``SpatRaster`` we therefore read
    the two ``size_t`` dimensions and multiply with Python's
    arbitrary-precision ``int`` so that very large rasters (e.g. global
    decimetre grids) report an exact, unsigned cell count.
    """
    if isinstance(x, SpatRaster):
        return int(x.nrow()) * int(x.ncol())
    if hasattr(x, "ncell"):
        return int(x.ncell())
    raise TypeError(f"ncell: unsupported type {type(x).__name__}")


def res(x: SpatRaster) -> List[float]:
    """Spatial resolution (x, y)."""
    return x.res()


def origin(x: SpatRaster) -> List[float]:
    """Cell origin (xmin % xres, ymin % yres)."""
    return x.origin


# ── Options / utilities ──────────────────────────────────────────────────────

def deepcopy(x: Any) -> Any:
    """Deep copy — like R ``deepcopy()``."""
    return x.deepcopy()


def tighten(x: SpatRaster) -> SpatRaster:
    """Collapse multiple sources — like R ``tighten()``."""
    x = x.collapse_sources()
    return messages(x, "tighten")


# ── Extent align ─────────────────────────────────────────────────────────────

def ext_align(e: SpatExtent, y: Any, snap: str = "near") -> SpatExtent:
    """
    Align a :class:`SpatExtent` to raster *y*, like R ``align(x, y)``.

    *y* can be a :class:`SpatRaster` (use ``snap``) or a ``float`` resolution.
    """
    if isinstance(y, SpatRaster):
        return y.align(e, snap.lower())
    # numeric resolution
    return e.align(float(y), "")


# ── Raster geometry ──────────────────────────────────────────────────────────

def is_rotated(x: SpatRaster) -> bool:
    """True if the raster has a rotation angle."""
    return x.is_rotated()


def is_flipped(x: SpatRaster) -> bool:
    """True if the raster is flipped (top-to-bottom)."""
    return x.is_flipped()


def flip(
    x: Union[SpatRaster, SpatVector],
    direction: str = "vertical",
    filename: str = "",
    **kw: Any,
) -> Union[SpatRaster, SpatVector]:
    """
    Flip a :class:`SpatRaster` or :class:`SpatVector` — like R ``flip()``.

    *direction*: ``"vertical"`` (default) or ``"horizontal"``.
    Raster-only argument: ``filename``.
    """
    if isinstance(x, SpatVector):
        from .geom import _flip_vect
        return _flip_vect(x, direction)
    if not isinstance(x, SpatRaster):
        raise TypeError(
            f"flip: expected SpatRaster or SpatVector, got {type(x).__name__}"
        )
    d = direction.lower()
    if d not in ("vertical", "horizontal"):
        raise ValueError("direction must be 'vertical' or 'horizontal'")
    opt = _opt(filename, **kw)
    x = x.flip(d == "vertical", opt)
    return messages(x, "flip")


def rotate(
    x: SpatRaster,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Rotate a raster with longitudes from 0 to 360 to one from -180 to 180
    degrees, or the other way around.
    """
    opt = _opt(filename, **kw)
    x = x.rotate(True, opt)
    return messages(x, "rotate")


def shift(
    x: Any,
    dx: float = 0.0,
    dy: float = 0.0,
    filename: str = "",
    **kw: Any,
) -> Any:
    """
    Shift coordinates — like R ``shift()``.

    Works for :class:`SpatRaster`, :class:`SpatExtent`, or :class:`SpatVector`.
    """
    if isinstance(x, SpatRaster):
        opt = _opt(filename, **kw)
        x = x.shift(dx, dy, opt)
        return messages(x, "shift")
    if isinstance(x, SpatExtent):
        v = x.vector
        from .extent import ext as _ext
        return _ext(v[0] + dx, v[1] + dx, v[2] + dy, v[3] + dy)
    if isinstance(x, SpatVector):
        x = x.shift(dx, dy)
        return messages(x, "shift")
    raise TypeError("shift: unsupported type")


def rescale(
    x: Any,
    fx: float = 0.5,
    fy: Optional[float] = None,
    x0: Optional[float] = None,
    y0: Optional[float] = None,
) -> Any:
    """
    Rescale — like R ``rescale()``.

    Works for :class:`SpatRaster` and :class:`SpatVector`.
    """
    if fy is None:
        fy = fx
    if isinstance(x, SpatRaster):
        e = x.extent.vector
        _x0 = x0 if x0 is not None else (e[0] + e[1]) / 2.0
        _y0 = y0 if y0 is not None else (e[2] + e[3]) / 2.0
        ex = [_x0 + fx * (e[0] - _x0), _x0 + fx * (e[1] - _x0)]
        ey = [_y0 + fy * (e[2] - _y0), _y0 + fy * (e[3] - _y0)]
        from .._terra import SpatExtent
        new_ext = SpatExtent(ex[0], ex[1], ey[0], ey[1])
        r = x.deepcopy()
        r.extent = new_ext
        return messages(r, "rescale")
    if isinstance(x, SpatVector):
        e = x.extent().vector
        _x0 = x0 if x0 is not None else (e[0] + e[1]) / 2.0
        _y0 = y0 if y0 is not None else (e[2] + e[3]) / 2.0
        x = x.rescale(fx, fy, float(_x0), float(_y0))
        return messages(x, "rescale")
    raise TypeError("rescale: unsupported type")


def trans(x: Any, filename: str = "", **kw: Any) -> Any:
    """Transpose rows/columns — like R ``trans()`` / ``t()``."""
    if isinstance(x, SpatRaster):
        opt = _opt(filename, **kw)
        x = x.transpose(opt)
        return messages(x, "trans")
    if isinstance(x, SpatVector):
        x = x.transpose()
        return messages(x, "trans")
    raise TypeError("trans: unsupported type")


def trim(
    x: SpatRaster,
    padding: int = 0,
    value: float = float("nan"),
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Trim NA margins — like R ``trim()``."""
    import math

    opt = _opt(filename, **kw)
    na = float("nan") if math.isnan(value) else float(value)
    x = x.trim(na, int(padding), opt)
    return messages(x, "trim")


def rev_raster(x: SpatRaster, filename: str = "", **kw: Any) -> SpatRaster:
    """Reverse layer order — like R ``rev()`` on a SpatRaster."""
    opt = _opt(filename, **kw)
    x = x.reverse(opt)
    return messages(x, "rev")


# ── Raster values ─────────────────────────────────────────────────────────────

def range_fill(
    x: SpatRaster,
    limit: int,
    circular: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Fill range — like R ``rangeFill()``."""
    opt = _opt(filename, **kw)
    x = x.fill_range(int(limit), circular, opt)
    return messages(x, "range_fill")


def weighted_mean(
    x: SpatRaster,
    w: Union[SpatRaster, List[float]],
    na_rm: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Weighted mean — like R ``weighted.mean()``."""
    opt = _opt(filename, **kw)
    if isinstance(w, SpatRaster):
        x = x.wmean_rast(w, na_rm, opt)
    else:
        x = x.wmean_vect(list(w), na_rm, opt)
    return messages(x, "weighted.mean")


def clamp(
    x: SpatRaster,
    lower: Union[float, SpatRaster] = float("-inf"),
    upper: Union[float, SpatRaster] = float("inf"),
    values: bool = True,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Clamp values to [lower, upper] — like R ``clamp()``."""
    opt = _opt(filename, **kw)
    empty = SpatRaster()
    rlow = isinstance(lower, SpatRaster)
    rupp = isinstance(upper, SpatRaster)
    if rlow and rupp:
        x = x.clamp_raster(lower, upper, [float("nan")], [float("nan")], values, opt)
    elif rlow:
        x = x.clamp_raster(lower, empty, [float("nan")], [float(upper)], values, opt)
    elif rupp:
        x = x.clamp_raster(empty, upper, [float(lower)], [float("nan")], values, opt)
    else:
        x = x.clamp_raster(empty, empty, [float(lower)], [float(upper)], values, opt)
    return messages(x, "clamp")


def clamp_ts(
    x: SpatRaster,
    min: bool = False,
    max: bool = True,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Clamp time series to min/max — like R ``clamp_ts()``."""
    opt = _opt(filename, **kw)
    x = x.clampTS(min, max, opt)
    return messages(x, "clamp_ts")


def classify(
    x: SpatRaster,
    rcl: Any,
    include_lowest: bool = False,
    right: Optional[bool] = True,
    others: Optional[float] = None,
    brackets: bool = True,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Reclassify values — like R ``classify()``."""
    opt = _opt(filename, **kw)

    try:
        import numpy as np  # type: ignore

        if isinstance(rcl, np.ndarray):
            if rcl.ndim == 1:
                rcl = rcl.tolist()
            else:
                rcl = rcl.tolist()
    except ImportError:
        pass

    # Promote a flat sequence of breakpoints (R's `c(b1, b2, ..., bn)`) to a
    # 2-column matrix of [from, to] intervals, mirroring R `terra::classify()`.
    if rcl and not isinstance(rcl[0], (list, tuple)):
        breaks = [float(b) for b in rcl]
        if len(breaks) < 2:
            raise ValueError("classify: need at least two breakpoints")
        rcl = [[breaks[i], breaks[i + 1], float(i)] for i in range(len(breaks) - 1)]

    rcl = [list(row) for row in rcl]
    ncols = len(rcl[0]) if rcl else 0

    if ncols == 2:
        from_v = [float(r[0]) for r in rcl]
        to_v = [float(r[1]) for r in rcl]
        use_others = others is not None
        ov = float(others) if use_others else float("nan")
        x = x.lookup_classify(from_v, to_v, use_others, ov, opt)
        return messages(x, "classify")

    right_i = 2 if right is None else (1 if right else 0)
    il = bool(include_lowest)
    use_others = others is not None
    ov = float(others) if use_others else 0.0
    # SpatRaster::reclassify(flat, nc, …) unpacks *flat* in column-major order
    # (R / Fortran), not row-major C order.
    nrows = len(rcl)
    flat = [float(rcl[r][c]) for c in range(ncols) for r in range(nrows)]
    x = x.classify(flat, ncols, right_i, il, use_others, ov, False, brackets, False, opt)
    return messages(x, "classify")


def subst(
    x: SpatRaster,
    from_val: Any,
    to_val: Any,
    others: Optional[float] = None,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Substitute values — like R ``subst()``."""

    opt = _opt(filename, **kw)
    use_others = others is not None
    ov = float(others) if use_others else float("nan")
    from_v = np.atleast_1d(np.asarray(from_val, dtype=float)).tolist()
    to_v = np.atleast_1d(np.asarray(to_val, dtype=float)).tolist()
    x = x.lookup_subst(from_v, to_v, use_others, ov, opt)
    return messages(x, "subst")


def cover(
    x: SpatRaster,
    y: Optional[SpatRaster] = None,
    values: Optional[float] = None,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Replace the cells that are NA (or *values*) with the values of *y*.

    Parameters
    ----------
    x : SpatRaster
    y : SpatRaster, optional
        If omitted, the values of the next layers of the raster are used.
    values : float, optional
        The cell value to replace (default: NA).
    filename : str
        Output filename.
    """
    opt = _opt(filename, **kw)
    na_vals = [float("nan")] if values is None else [float(values)]
    if y is None:
        x = x.cover_self(na_vals, opt)
    else:
        x = x.cover(y, na_vals, opt)
    return messages(x, "cover")


def diff_raster(x: SpatRaster, lag: int = 1, filename: str = "", **kw: Any) -> SpatRaster:
    """Layer-to-layer differences — like R ``diff()``."""
    n = x.nlyr()
    lag = int(round(lag))
    if lag < 1 or lag >= n:
        raise ValueError("diff: lag must be > 0 and < nlyr(x)")
    opt = _opt(filename, **kw)
    # y = first (n-lag) layers, x = last (n-lag) layers
    keep_y = list(range(n - lag))
    keep_x = list(range(lag, n))
    y_r = x.subset(keep_y, SpatOptions())
    x_r = x.subset(keep_x, SpatOptions())
    x_r = x_r.arith_rast(y_r, "-", False, opt)
    return messages(x_r, "diff")


def segregate(
    x: SpatRaster,
    classes: Optional[List[float]] = None,
    keep: bool = False,
    other: float = 0.0,
    round_vals: bool = False,
    digits: int = 0,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Segregate values into binary layers — like R ``segregate()``."""
    opt = _opt(filename, **kw)
    cls = classes if classes is not None else []
    x = x.separate(cls, keep, float(other), round_vals, digits, opt)
    return messages(x, "segregate")


def select_range(
    x: SpatRaster,
    y: SpatRaster,
    z: int = 1,
    repint: int = 0,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Select values from a range of layers — like R ``selectRange()``.

    Parameters
    ----------
    x : SpatRaster
    y : SpatRaster
        Cell values are the (0-based) index of the first layer to select.
    z : int
        Number of layers to select.
    repint : int
        Interval at which the selection is repeated.
    """
    opt = _opt(filename, **kw)
    y = messages(y.arith_numb([1.0], "+", False, False, SpatOptions()), "select_range")
    x = x.selRange(y, z, repint, opt)  # 1-based in C++
    return messages(x, "select_range")


def sort_raster(
    x: SpatRaster,
    decreasing: bool = False,
    order: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Sort layer values — like R ``sort()`` on SpatRaster."""
    opt = _opt(filename, **kw)
    x = x.sort(decreasing, order, opt)
    return messages(x, "sort")


# ── Raster analysis ──────────────────────────────────────────────────────────

def boundaries(
    x: SpatRaster,
    classes: bool = False,
    inner: bool = True,
    directions: int = 8,
    falseval: float = 0.0,
    ignore_na: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Edge detection — like R ``boundaries()``."""
    opt = _opt(filename, **kw)
    btype = "inner" if inner else "outer"
    x = x.boundaries(classes, ignore_na, btype, directions, falseval, opt)
    return messages(x, "boundaries")


def patches(
    x: SpatRaster,
    directions: int = 4,
    zero_as_na: bool = False,
    values: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Label connected regions — like R ``patches()`` (``values=True`` → ``patches2``)."""
    opt = _opt(filename, **kw)
    if values:
        x = x.patches2(directions, opt)
    else:
        x = x.patches(directions, zero_as_na, opt)
    return messages(x, "patches")


def cell_size(
    x: SpatRaster,
    mask: bool = False,
    unit: str = "m",
    transform: bool = True,
    rcx: int = 100,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Cell area — like R ``cellSize()``."""
    opt = _opt(filename, **kw)
    x = x.rst_area(mask, unit, transform, rcx, opt)
    return messages(x, "cell_size")


def surf_area(x: SpatRaster, filename: str = "", **kw: Any) -> SpatRaster:
    """Surface area — like R ``surfArea()``."""
    opt = _opt(filename, **kw)
    x = x.surface_area(opt)
    return messages(x, "surf_area")


def terrain(
    x: SpatRaster,
    v: Union[str, List[str]] = "slope",
    neighbors: int = 8,
    unit: str = "degrees",
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Terrain attributes — like R ``terrain()``."""
    unit = unit.lower()
    if unit not in ("degrees", "radians"):
        raise ValueError("unit must be 'degrees' or 'radians'")
    opt = _opt(filename, **kw)
    vlist = [v] if isinstance(v, str) else list(v)
    x = x.terrain(vlist, neighbors, unit == "degrees", 0, opt)
    return messages(x, "terrain")


def nidp(
    x: SpatRaster,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Number of input drainage paths — like R ``NIDP()``."""
    opt = _opt(filename, **kw)
    x = x.NIDP2(opt)
    return messages(x, "NIDP")


def shade(
    slope: SpatRaster,
    aspect: SpatRaster,
    angle: float = 45.0,
    direction: float = 0.0,
    normalize: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Hillshade — like R ``shade()``."""
    opt = _opt(filename, **kw)
    x = slope.hillshade(aspect, [angle], [direction], normalize, opt)
    return messages(x, "shade")


def sieve(
    x: SpatRaster,
    threshold: int,
    directions: int = 8,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Remove small patches — like R ``sieve()``."""
    opt = _opt(filename, **kw)
    x = x.sieve(int(threshold), directions, opt)
    return messages(x, "sieve")


def rectify(
    x: SpatRaster,
    method: str = "bilinear",
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Rectify a rotated raster — like R ``rectify()``."""
    opt = _opt(filename, **kw)
    aoi = SpatRaster()
    x = x.rectify(method, aoi, 0, True, opt)
    return messages(x, "rectify")


def stretch(
    x: SpatRaster,
    minv: float = 0.0,
    maxv: float = 255.0,
    minq: float = 0.0,
    maxq: float = 1.0,
    smin: float = float("nan"),
    smax: float = float("nan"),
    bylayer: bool = True,
    maxcell: int = 500_000,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Stretch values — like R ``stretch()``."""

    opt = _opt(filename, **kw)
    # these can be a single number or have one value for each layer
    args = [
        np.atleast_1d(np.asarray(v, dtype=float)).tolist()
        for v in (minv, maxv, minq, maxq, smin, smax)
    ]
    x = x.stretch(*args, bylayer, float(maxcell), opt)
    return messages(x, "stretch")


def scale_linear(
    x: SpatRaster,
    min: float = 0.0,
    max: float = 1.0,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Linear rescale to [min, max] — like R ``scale_linear()``."""
    opt = _opt(filename, **kw)
    x = x.scaleLinear(min, max, opt)
    return messages(x, "scale_linear")


def scale_raster(
    x: SpatRaster,
    center: Union[bool, List[float]] = True,
    scale: Union[bool, List[float]] = True,
) -> SpatRaster:
    """Center and/or scale — like R ``scale()``."""
    opt = SpatOptions()
    if isinstance(center, bool):
        docenter = center
        cv: List[float] = []
    else:
        docenter = True
        cv = [float(c) for c in center]
    if isinstance(scale, bool):
        doscale = scale
        sv: List[float] = []
    else:
        doscale = True
        sv = [float(s) for s in scale]
    x = x.scale(cv, docenter, sv, doscale, opt)
    return messages(x, "scale")


def quantile_raster(
    x: SpatRaster,
    probs: Optional[List[float]] = None,
    na_rm: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """Per-cell quantiles — like R ``quantile()`` on SpatRaster."""
    if probs is None:
        probs = [0.0, 0.25, 0.5, 0.75, 1.0]
    opt = _opt(filename, **kw)
    x = x.quantile(probs, na_rm, opt)
    return messages(x, "quantile")


def atan_2(y: SpatRaster, x: SpatRaster, filename: str = "", **kw: Any) -> SpatRaster:
    """Arctan2 — like R ``atan_2()``."""
    opt = _opt(filename, **kw)
    y = y.atan2(x, opt)
    return messages(y, "atan_2")


# ── Raster processing ────────────────────────────────────────────────────────

def crop(
    x: SpatRaster,
    y: Any,
    snap: str = "near",
    mask: bool = False,
    touches: bool = True,
    extend: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Crop to a smaller extent.

    Parameters
    ----------
    x : SpatRaster
    y : SpatExtent, SpatRaster or SpatVector
        The area to keep.
    snap : str
        ``"near"``, ``"in"`` or ``"out"``: how to align *y* to the cells.
    mask : bool
        Also set the cells that are not covered by *y* to NA (if *y* is a
        SpatVector).
    touches : bool
        If *mask* is True, keep all cells that are touched by *y*, not only
        those with their center inside a polygon.
    extend : bool
        Also expand the raster if *y* is larger.
    filename : str
        Output filename.
    """
    opt = _opt(filename, **kw)
    if mask and isinstance(y, SpatVector):
        x = x.crop_mask(y, snap, touches, extend, opt)
        return messages(x, "crop")
    if isinstance(y, SpatRaster):
        e = y.extent
    elif isinstance(y, SpatVector):
        e = y.extent()
    elif isinstance(y, SpatExtent):
        e = y
    else:
        raise TypeError("crop: y must be SpatExtent, SpatRaster, or SpatVector")
    x = x.crop(e, snap, extend, opt)
    return messages(x, "crop")


def mask(
    x: SpatRaster,
    mask: Any,
    inverse: bool = False,
    mask_values: Optional[List[float]] = None,
    update_value: float = float("nan"),
    touches: bool = True,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Set the cells that are not covered by *mask* to NA (or another value).

    Parameters
    ----------
    x : SpatRaster
    mask : SpatRaster, SpatVector or SpatExtent
    inverse : bool
        Set the cells that are covered instead.
    mask_values : list of float, optional
        If *mask* is a SpatRaster: the values that indicate which cells to set
        (default: NA).
    update_value : float
        The new value for these cells (default: NA).
    touches : bool
        If *mask* is a SpatVector, use all cells that are touched, not only
        those with their center inside a polygon.
    filename : str
        Output filename.
    """
    opt = _opt(filename, **kw)
    if isinstance(mask, SpatRaster):
        mv = mask_values if mask_values is not None else [float("nan")]
        x = x.mask_raster(mask, inverse, mv, float(update_value), opt)
    elif isinstance(mask, (SpatVector, SpatExtent)):
        if isinstance(mask, SpatExtent):
            from .vect import vect as _vect
            from .crs import crs as _crs
            mask = _vect(mask, crs=_crs(x))
        x = x.mask_vector(mask, inverse, float(update_value), touches, opt)
    else:
        raise TypeError("mask: mask must be SpatRaster, SpatVector, or SpatExtent")
    return messages(x, "mask")


def _norm_keyval_opts(opts: Optional[Sequence[str]]) -> List[str]:
    """Normalize KEY=VALUE option lists (None / empty → [])."""
    if opts is None:
        return []
    return [str(s) for s in opts if str(s)]


def _aoi_from_raster(y: SpatRaster) -> Optional[str]:
    """Build AREA_OF_INTEREST=west,south,east,north from SpatRaster *y* (lon/lat)."""
    try:
        crs_wkt = y.get_crs("wkt")
        if not crs_wkt:
            return None
        e = y.extent
        v = list(e.vector)  # xmin, xmax, ymin, ymax
        if not y.isLonLat():
            from .coerce import as_polygons
            poly = as_polygons(e, crs=crs_wkt)
            try:
                poly = poly.densify(10000.0, True, True)
            except Exception:
                pass
            poly = poly.project("OGC:CRS84", False, "", [])
            e = poly.extent()
            v = list(e.vector)
        # west, south, east, north
        return f"AREA_OF_INTEREST={v[0]},{v[2]},{v[1]},{v[3]}"
    except Exception:
        return None


def _default_warp_method(x: SpatRaster) -> str:
    """Default resampling method for project() and resample(), as in R."""
    if x.hasCategories()[0] or x.rgb:
        return "near"
    return "bilinear"


def _project_raster(
    x: SpatRaster,
    y: Union[SpatRaster, str],
    method: Optional[str] = None,
    mask: bool = False,
    align_only: bool = False,
    pipeline: str = "",
    warp_opts: Optional[List[str]] = None,
    trans_opts: Optional[List[str]] = None,
    by_util: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Reproject a raster — like R ``project()`` on SpatRaster.

    *y* is either a target :class:`SpatRaster` (geometry template) or a CRS string.

    Parameters
    ----------
    method : str, optional
        Resampling method.  The default is ``"near"`` if the first layer is
        categorical or if *x* is an RGB raster, and ``"bilinear"`` otherwise.
    pipeline : str
        A PROJ pipeline string for the transformation.
        Forces *by_util=True* automatically.
    warp_opts : list of str, optional
        GDAL warp options as ``"KEY=VALUE"`` strings (``-wo``).
    trans_opts : list of str, optional
        GDAL transformer options as ``"KEY=VALUE"`` strings (``-to``), e.g.
        ``["ALLOW_BALLPARK=NO", "AREA_OF_INTEREST=-100,30,-90,40"]``.
        When *y* is a SpatRaster and ``AREA_OF_INTEREST`` is not already set,
        the lon/lat extent of *y* is appended automatically.
    by_util : bool
        Use GDALWarp utility instead of the custom chunked warper.
    """
    if method is None:
        method = _default_warp_method(x)

    opt = _opt(filename, **kw)
    wopts = _norm_keyval_opts(warp_opts)
    topts = _norm_keyval_opts(trans_opts)

    if pipeline:
        by_util = True

    # AREA_OF_INTEREST from template y (lon/lat), unless already in trans_opts
    has_aoi = any(s.upper().startswith("AREA_OF_INTEREST") for s in topts)
    if not has_aoi and isinstance(y, SpatRaster):
        aoi = _aoi_from_raster(y)
        if aoi is not None:
            topts = list(topts) + [aoi]

    warp = x.warp_by_util if by_util else x.warp

    if isinstance(y, SpatRaster):
        x = warp(y, "", method, mask, align_only, False, pipeline, 0.0, 0.0, wopts, topts, opt)
    else:
        x = warp(SpatRaster(), str(y), method, mask, align_only, False, pipeline, 0.0, 0.0, wopts, topts, opt)
    return messages(x, "project")


def resample(
    x: SpatRaster,
    y: SpatRaster,
    method: Optional[str] = None,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Resample to match *y* — like R ``resample()``.

    The default *method* is ``"near"`` if the first layer is categorical or if
    *x* is an RGB raster, and ``"bilinear"`` otherwise.
    """
    if method is None:
        method = _default_warp_method(x)
    opt = _opt(filename, **kw)
    x = x.warp(y, "", method, False, False, True, "", 0.0, 0.0, [], [], opt)
    return messages(x, "resample")


def _intersect_rast(x: SpatRaster, y: SpatRaster) -> SpatRaster:
    """Raster–raster intersection (internal)."""
    opt = SpatOptions()
    x = x.intersect(y, opt)
    return messages(x, "intersect")


# ── Vector ───────────────────────────────────────────────────────────────────

def _project_vector(
    x: SpatVector,
    y: Union[SpatRaster, SpatVector, str],
    partial: bool = False,
    pipeline: str = "",
    trans_opts: Optional[List[str]] = None,
) -> SpatVector:
    """Reproject a vector — like R ``project()`` on SpatVector.

    Parameters
    ----------
    pipeline : str
        A PROJ pipeline string for the transformation.
    trans_opts : list of str, optional
        Transformer options as ``"KEY=VALUE"`` strings, e.g.
        ``["ALLOW_BALLPARK=NO", "DESIRED_ACCURACY=1",
        "AREA_OF_INTEREST=-100,30,-90,40"]``.
    """
    if not isinstance(y, str):
        if hasattr(y, "get_crs"):
            y = y.get_crs("wkt")
        else:
            y = str(y)
    topts = _norm_keyval_opts(trans_opts)
    x = x.project(y, partial, pipeline, topts)
    return messages(x, "project")


def _rotate_split(x: SpatVector, longitude: float, left: bool) -> SpatVector:
    """Rotate lines or polygons; split those that cross *longitude*"""
    g = x.get_geometry()
    gid, gx = np.asarray(g[0], dtype=int) - 1, np.asarray(g[2], dtype=float)
    n = x.nrow()
    xmin, xmax = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(xmin, gid, gx)
    np.maximum.at(xmax, gid, gx)
    cross = (xmin < longitude) & (xmax > longitude)
    move = np.where(cross, False, (xmax > longitude) if left else (xmin < longitude))

    def pick(i):
        return messages(x.subset_rows([int(j) for j in i]), "rotate")

    # the order of the parts, and the row numbers in x
    parts, rows = [], []
    dx = -360.0 if left else 360.0
    for i, shft in ((np.flatnonzero(~cross & ~move), False), (np.flatnonzero(move), True)):
        if len(i):
            y = pick(i)
            parts.append(shift(y, dx) if shft else y)
            rows += i.tolist()
    if cross.any():
        crs = x.get_crs("wkt")
        e = x.extent().vector
        west = SpatExtent(e[0] - 1, longitude, e[2] - 1, e[3] + 1)
        east = SpatExtent(longitude, e[1] + 1, e[2] - 1, e[3] + 1)
        for i in np.flatnonzero(cross):
            y = pick([i])
            y.set_crs("")  # avoid wrapping
            w = messages(y.crop_ext(west, False), "rotate")
            z = messages(y.crop_ext(east, False), "rotate")
            if left:
                z = shift(z, dx)
            else:
                w = shift(w, dx)
            y = messages(z.append(w, True), "rotate")
            if y.nrow() > 1:
                y = messages(y.aggregate_nofield(False), "rotate")
            y.set_crs(crs)
            parts.append(y)
            rows.append(int(i))
    out = parts[0]
    for y in parts[1:]:
        out = messages(out.append(y, True), "rotate")
    order = np.argsort(rows)
    if len(order) != out.nrow():
        raise RuntimeError("rotate: cannot split the geometries")
    out = messages(out.subset_rows([int(i) for i in order]), "rotate")
    out.set_df(x.df)
    return out


def _rotate_vect(
    x: SpatVector,
    longitude: float = 0.0,
    split: bool = True,
    left: bool = True,
    normalize: bool = False,
) -> SpatVector:
    """
    Rotate the longitude of the coordinates, for data that go from 0 to 360 or
    from -180 to 180 degrees.

    Parameters
    ----------
    x : SpatVector
    longitude : float
        The longitude around which to rotate.
    split : bool
        Split geometries (lines and polygons) that cross *longitude*. If False,
        only the nodes are moved, and these geometries become very wide.
    left : bool
        Rotate to the left (west).
    normalize : bool
        Make sure that the longitudes are between -180 and 180 after rotating.
    """
    if normalize:
        from .._wrap import wrap
        x = _rotate_vect(x, longitude, split, left)
        return wrap(x).normalize_longitude()._ptr
    if split:
        e = x.extent().vector
        if longitude < e[0] or longitude > e[1]:
            return shift(x, -360 if left else 360)
        if x.type() != "points":
            return _rotate_split(x, float(longitude), bool(left))
    x = x.rotate_longitude(longitude, left)
    return messages(x, "rotate")


# ── Scale-offset ─────────────────────────────────────────────────────────────

def scoff(x: SpatRaster) -> Any:
    """
    Return scale and offset per layer — like R ``scoff()``.

    Returns a list of ``[scale, offset]`` pairs.
    """
    so = x.getScaleOffset()
    scales = so[0]
    offsets = so[1]
    return [[s, o] for s, o in zip(scales, offsets)]


def set_scoff(
    x: SpatRaster,
    value: Optional[List[List[float]]] = None,
) -> SpatRaster:
    """
    Set scale and offset per layer — like R ``scoff(x) <- value``.

    *value* is a list of ``[scale, offset]`` pairs, one per layer.
    Use ``None`` to reset to ``[1, 0]`` for all layers.
    """
    x = x.deepcopy()
    n = x.nlyr()
    if value is None:
        x.setScaleOffset([1.0] * n, [0.0] * n)
    else:
        sc = [float(v[0]) if v[0] is not None else 1.0 for v in value]
        of = [float(v[1]) if v[1] is not None else 0.0 for v in value]
        x.setScaleOffset(sc, of)
        x.setValueType(0)
    return messages(x, "scoff<-")


# ── New local / cell-based functions ─────────────────────────────────────────

def _read_bsq(x: SpatRaster) -> "np.ndarray":
    """Read all raster values as a (nlyr, ncell) float64 array (BSQ order)."""
    x.readStart()
    try:
        raw = np.array(x.readValues(0, x.nrow(), 0, x.ncol()), dtype=float)
    finally:
        x.readStop()
    return raw.reshape(int(x.nlyr()), int(x.ncell()))


def _write_bsq(template: SpatRaster, data: "np.ndarray") -> SpatRaster:
    """Create a new raster with the same geometry as *template*, filled with
    *data* given as a (nlyr, ncell) float64 array (BSQ order).

    Each layer is written separately to avoid set_values issues with
    multi-source rasters (created via addSource).
    """
    from .values import set_values
    from .._terra import SpatOptions as _SO

    nlyr = int(data.shape[0])
    opt = _SO()

    # Get a single-layer geometry template (first layer of template)
    base = template.subset([0], opt)

    layers = []
    for i in range(nlyr):
        lyr = set_values(base, data[i].tolist())
        layers.append(lyr)

    if nlyr == 1:
        return layers[0]

    out = layers[0].deepcopy()
    for lyr in layers[1:]:
        out.addSource(lyr, True, opt)
    return out


def roll(
    x: SpatRaster,
    n: int = 3,
    fun: Union[str, Any] = "mean",
    type: str = "around",
    circular: bool = False,
    na_rm: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Rolling-window statistics across layers — like R ``roll()``.

    Parameters
    ----------
    x : SpatRaster
    n : int
        Window width (number of layers).
    fun : str or callable
        Aggregation function: ``"mean"``, ``"sum"``, ``"min"``, ``"max"``,
        ``"median"``, ``"sd"``, or any callable.
    type : str
        ``"around"`` (centred), ``"to"`` (trailing), or ``"from"`` (leading).
    circular : bool
        Wrap around at the edges.
    na_rm : bool
        Ignore NaN values.
    """

    n = int(round(abs(n)))
    nl = x.nlyr()
    if n < 1:
        raise ValueError("roll: n must be at least 1")
    t = type.lower()
    if t not in ("around", "to", "from"):
        raise ValueError(f"roll: unknown type {type!r}; use 'around', 'to', or 'from'")
    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    from .app import _CPP_FUNS
    if txt in _CPP_FUNS:
        return messages(x.roll(n, txt, t, bool(circular), bool(na_rm), _opt(filename, **kw)), "roll")
    if not callable(fun):
        raise ValueError(f"roll: unsupported fun={fun!r}")

    mat = _read_bsq(x).T  # (ncell, nlyr)
    result = np.full(mat.shape, np.nan)
    first = {"around": -(n // 2), "to": 1 - n, "from": 0}[t]
    # NA for the layers that do not exist
    pad = np.column_stack([mat, np.full(len(mat), np.nan)])
    for j in range(nl):
        idx = [j + first + k for k in range(n)]
        idx = [i % nl for i in idx] if circular else [i if 0 <= i < nl else nl for i in idx]
        for i, row in enumerate(pad[:, idx]):
            if na_rm:
                row = row[~np.isnan(row)]
            result[i, j] = float(fun(row)) if len(row) > 0 else np.nan

    out = messages(_write_bsq(x, result.T), "roll")
    if filename:
        from .write import write
        return write(out, filename, **kw)
    return out


def _otsu(values: "np.ndarray", counts: "np.ndarray") -> float:
    """Otsu's method: threshold that maximises inter-class variance."""
    n = len(values)
    w1 = np.cumsum(counts, dtype=float)
    w2 = w1[-1] + counts - w1
    cv = counts * values
    m1 = np.cumsum(cv, dtype=float)
    m2 = m1[-1] + cv - m1
    with np.errstate(invalid="ignore", divide="ignore"):
        varian = w1 * w2 * ((m2 / w2) - (m1 / w1)) ** 2
    varian = np.where(np.isfinite(varian), varian, -np.inf)
    mxi = np.where(varian == varian.max())[0]
    return float((values[mxi[0]] + values[mxi[-1]]) / 2.0)


def thresh(
    x: SpatRaster,
    method: str = "otsu",
    max_cell: int = 1_000_000,
    as_raster: bool = True,
    filename: str = "",
    **kw: Any,
) -> Any:
    """
    Threshold raster into binary 0/1 — like R ``thresh()``.

    Parameters
    ----------
    x : SpatRaster
    method : str
        ``"otsu"`` (default), ``"mean"``, or ``"median"``.
    max_cell : int
        Maximum cells sampled for ``"median"`` method.
    as_raster : bool
        Return a SpatRaster (default) or list of per-layer threshold values.
    """

    method = method.lower()
    if method not in ("mean", "median", "otsu"):
        raise ValueError(f"thresh: method must be 'mean', 'median', or 'otsu'; got {method!r}")

    nl = x.nlyr()
    mat = _read_bsq(x)  # (nlyr, ncell)
    th: List[float] = []

    for i in range(nl):
        v = mat[i]
        valid = v[~np.isnan(v)]
        if len(valid) == 0:
            th.append(float("nan"))
            continue
        if method == "mean":
            th.append(float(np.mean(valid)))
        elif method == "median":
            if len(valid) > max_cell:
                idx = np.random.choice(len(valid), max_cell, replace=False)
                valid = valid[idx]
            th.append(float(np.median(valid)))
        else:  # otsu
            rng_min, rng_max = float(np.min(valid)), float(np.max(valid))
            breaks = np.linspace(rng_min, rng_max, 257)
            # bin each value
            bin_idx = np.searchsorted(breaks, valid, side="right") - 1
            bin_idx = np.clip(bin_idx, 0, 255)
            counts = np.bincount(bin_idx, minlength=256).astype(float)
            mids = breaks[:256] + (breaks[1] - breaks[0]) / 2.0
            th.append(_otsu(mids, counts))

    if not as_raster:
        return th

    opt = _opt(filename, **kw)
    out = x.arith_numb(th, ">", False, False, opt)
    return messages(out, "thresh")


def select_highest(
    x: SpatRaster,
    n: int = 1,
    low: bool = False,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Mark the *n* highest (or lowest) cells — like R ``selectHighest()``.

    Returns a raster with 1 at the selected cells and NA elsewhere.

    Parameters
    ----------
    x : SpatRaster
        Only the first layer is used.
    n : int
        Number of cells to select.
    low : bool
        Select the *n* lowest values instead (like R ``low=TRUE``).
    """
    from .subset import _subset_rast

    if x.nlyr() > 1:
        x = _subset_rast(x, 0)

    ncell_total = x.nrow() * x.ncol()
    n = min(ncell_total, max(1, int(n)))

    v = _read_bsq(x)[0]  # (ncell,)
    valid_idx = np.where(~np.isnan(v))[0]
    valid_vals = v[valid_idx]

    if len(valid_idx) == 0:
        out = _write_bsq(x, np.full((1, ncell_total), np.nan))
        return messages(out, "select_highest")

    k = min(n, len(valid_idx))
    if low:
        order_within = np.argsort(valid_vals, kind="stable")[:k]
    else:
        order_within = np.argsort(valid_vals, kind="stable")[::-1][:k]

    selected = valid_idx[order_within]
    out_vals = np.full(ncell_total, np.nan)
    out_vals[selected] = 1.0

    out = _write_bsq(x, out_vals.reshape(1, -1))
    return messages(out, "select_highest")


def _divide_split_ns(v2d: "np.ndarray", r0: int, r1: int, c0: int, c1: int):
    """Find the NS split row for a region using cumulative value sums."""
    region = np.where(np.isnan(v2d[r0:r1, c0:c1]), 0.0, v2d[r0:r1, c0:c1])
    row_sums = region.sum(axis=1)
    cumsum = np.cumsum(row_sums)
    total = cumsum[-1] if len(cumsum) > 0 else 0.0
    if total == 0.0:
        m = (r1 - r0) // 2
    else:
        m = int(np.argmin(np.abs(cumsum - total / 2.0)))
    split = r0 + m + 1
    return (r0, split, c0, c1), (split, r1, c0, c1)


def _divide_split_we(v2d: "np.ndarray", r0: int, r1: int, c0: int, c1: int):
    """Find the WE split column for a region using cumulative value sums."""
    region = np.where(np.isnan(v2d[r0:r1, c0:c1]), 0.0, v2d[r0:r1, c0:c1])
    col_sums = region.sum(axis=0)
    cumsum = np.cumsum(col_sums)
    total = cumsum[-1] if len(cumsum) > 0 else 0.0
    if total == 0.0:
        m = (c1 - c0) // 2
    else:
        m = int(np.argmin(np.abs(cumsum - total / 2.0)))
    split = c0 + m + 1
    return (r0, r1, c0, split), (r0, r1, split, c1)


def divide(
    x: SpatRaster,
    n: int = 2,
    start: str = "ns",
    as_raster: bool = False,
    na_rm: bool = True,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Divide a raster into *n* approximately equal-value zones by alternating
    north-south and east-west splits — like R ``divide(SpatRaster)``.

    Parameters
    ----------
    x : SpatRaster
        Only the first layer is used.
    n : int
        Number of splits (not the final number of zones; each split doubles
        the number of regions, like R's loop ``for (i in 1:n)``).
    start : str
        ``"ns"`` (north-south first) or ``"ew"`` (east-west first).
    as_raster : bool
        Return a zone raster (default ``False`` mimics R's default, but
        the Python API always returns a SpatRaster for simplicity).
    na_rm : bool
        After rasterizing zones, mask cells that are NA in *x*.
    """
    from .subset import _subset_rast

    if x.nlyr() > 1:
        import warnings as _w
        _w.warn("divide: only the first layer is used")
        x = _subset_rast(x, 0)

    n = max(1, int(round(n)))
    nrow_r = x.nrow()
    ncol_r = x.ncol()

    v2d = _read_bsq(x)[0].reshape(nrow_r, ncol_r)

    regions = [(0, nrow_r, 0, ncol_r)]
    north = start.lower() == "ns"

    for _ in range(n):
        new_regions: List[Any] = []
        for reg in regions:
            r0, r1, c0, c1 = reg
            if north:
                if r1 - r0 < 2:
                    new_regions.append(reg)
                else:
                    a, b = _divide_split_ns(v2d, r0, r1, c0, c1)
                    if a[0] < a[1]:
                        new_regions.append(a)
                    if b[0] < b[1]:
                        new_regions.append(b)
                    if a[0] >= a[1] and b[0] >= b[1]:
                        new_regions.append(reg)
            else:
                if c1 - c0 < 2:
                    new_regions.append(reg)
                else:
                    a, b = _divide_split_we(v2d, r0, r1, c0, c1)
                    if a[2] < a[3]:
                        new_regions.append(a)
                    if b[2] < b[3]:
                        new_regions.append(b)
                    if a[2] >= a[3] and b[2] >= b[3]:
                        new_regions.append(reg)
        regions = new_regions
        north = not north

    zones = np.zeros((nrow_r, ncol_r), dtype=float)
    for zone_id, (r0, r1, c0, c1) in enumerate(regions, 1):
        zones[r0:r1, c0:c1] = float(zone_id)

    if na_rm:
        zones = np.where(np.isnan(v2d), np.nan, zones)

    out = _write_bsq(x, zones.reshape(1, -1))
    return messages(out, "divide")


def approximate(
    x: SpatRaster,
    method: str = "linear",
    yleft: Optional[float] = None,
    yright: Optional[float] = None,
    rule: Union[int, Sequence[int]] = 1,
    f: float = 0,
    z: Optional[Any] = None,
    na_rule: int = 1,
    filename: str = "",
    **kw: Any,
) -> SpatRaster:
    """
    Estimate missing values by interpolation across layers, like R
    ``approximate()``.

    Parameters
    ----------
    x : SpatRaster
        Multi-layer raster.
    method : str
        ``"linear"`` or ``"constant"``.
    yleft, yright : float, optional
        The value for layers before the first, or after the last, value that is
        not missing.
    rule : int, or two ints
        How to treat the layers before the first and after the last value that is
        not missing, if *yleft* and *yright* are not used: ``1`` they stay
        missing; ``2`` use the nearest value. With two numbers, these are for
        the left and the right side.
    f : float
        For ``method="constant"``: the value between two values is
        ``y0 * (1 - f) + y1 * f``.
    z : array-like, optional
        The position of each layer. The default is the time of the layers, if
        available, and the layer number otherwise.
    na_rule : int
        Used for cells with a single value that is not missing. ``1``: use that
        value for all layers. Any other number: do not change these cells.
    """
    import warnings as _w

    nl = x.nlyr()
    if nl < 2:
        _w.warn("approximate: cannot interpolate with a single layer")
        return x.deepcopy()
    if method not in ("linear", "constant"):
        raise ValueError("approximate: method must be 'linear' or 'constant'")
    if z is not None:
        pos = np.asarray(z, dtype=float)
        if len(pos) != nl:
            raise ValueError("approximate: length of z must equal nlyr(x)")
    elif x.hasTime:
        pos = np.asarray(x.time_raw, dtype=float)
    else:
        pos = np.arange(nl, dtype=float)
    order = np.argsort(pos, kind="stable")
    rules = [int(i) for i in np.resize(np.atleast_1d(rule), 2)]

    result = _read_bsq(x).T.copy()  # (ncell, nlyr)
    na = np.isnan(result)
    count = nl - na.sum(axis=1)
    if na_rule == 1:
        i = count == 1
        result[i] = np.nanmax(result[i], axis=1)[:, None] if i.any() else result[i]
    for i in np.flatnonzero((count > 1) & (count < nl)):
        o = order[~na[i][order]]
        xp, fp = pos[o], result[i][o]
        left = yleft if yleft is not None else fp[0] if rules[0] == 2 else np.nan
        right = yright if yright is not None else fp[-1] if rules[1] == 2 else np.nan
        if method == "linear":
            v = np.interp(pos, xp, fp, left=left, right=right)
        else:
            j = np.clip(np.searchsorted(xp, pos, side="right") - 1, 0, len(xp) - 1)
            k = np.minimum(j + 1, len(xp) - 1)
            v = np.where(pos == xp[j], fp[j], fp[j] * (1 - f) + fp[k] * f)
            v = np.where(pos < xp[0], left, np.where(pos > xp[-1], right, v))
        result[i] = v

    out = messages(_write_bsq(x, result.T), "approximate")
    if filename:
        from .write import write
        return write(out, filename, **kw)
    return out


def extract_range(
    x: SpatRaster,
    y: Any,
    first: Union[int, List[int]],
    last: Union[int, List[int]],
    lyr_fun: Optional[Any] = None,
    na_rm: bool = True,
) -> List[Any]:
    """
    Extract a per-feature layer range from *x* at locations *y* —
    like R ``extractRange()``.

    Parameters
    ----------
    x : SpatRaster
    y : SpatVector, array, or list of (x, y) pairs
        Sampling locations.
    first : int or list of int
        0-based index of the first layer to extract for each feature.
        A scalar applies the same start index to all features.
    last : int or list of int
        0-based index of the last layer to extract (inclusive) for each
        feature.  A scalar applies the same end index to all features.
    lyr_fun : callable, optional
        If provided, applied to each extracted row (1-D array) to reduce
        it to a scalar.
    na_rm : bool
        Passed to the underlying ``extract()`` call.

    Returns
    -------
    list of DataFrames (one per feature) when *lyr_fun* is None, or
    list of scalars when *lyr_fun* is given.
    """
    from .extract import extract as _extract

    e = _extract(x, y, na_rm=na_rm, id=False)

    n = len(e)
    # Normalise first/last to per-row lists
    if isinstance(first, int):
        first_list = [first] * n
    else:
        first_list = [int(f) for f in first]
    if isinstance(last, int):
        last_list = [last] * n
    else:
        last_list = [int(f) for f in last]

    result: List[Any] = []
    for i in range(n):
        row = e.iloc[i, first_list[i]: last_list[i] + 1]
        if lyr_fun is not None:
            vals = row.to_numpy(dtype=float)
            if na_rm:
                vals = vals[~np.isnan(vals)]
            result.append(lyr_fun(vals))
        else:
            result.append(row.to_frame().T.reset_index(drop=True))
    return result


# R-style camelCase aliases (tests and method registration)
