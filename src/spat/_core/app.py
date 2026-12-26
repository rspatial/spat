"""
app.py — apply functions across raster layers.

Covers: app, lapp, tapp, xapp, rapp, sapp.
"""
from __future__ import annotations
from typing import Callable, List, Optional, Union
import numpy as np

from .._terra import SpatRaster, SpatOptions
from ._helpers import messages, spatoptions, _read_values


_CPP_FUNS = {
    "sum", "mean", "median", "modal", "which", "which.min", "which.max",
    "min", "max", "prod", "any", "all", "none", "sd", "std", "first",
}


def _opt() -> SpatOptions:
    return SpatOptions()


def _rast_from_cells(
    x: SpatRaster,
    v: np.ndarray,
    filename: str = "",
    overwrite: bool = False,
    names: Optional[List[str]] = None,
) -> SpatRaster:
    """New raster with the geometry of *x* and values *v* (ncell, or ncell x nlyr)."""
    from .rast import rast
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        v = v.reshape(-1, 1)
    e = x.extent.vector
    out = rast(
        nrows=x.nrow(), ncols=x.ncol(), nlyrs=int(v.shape[1]),
        xmin=float(e[0]), xmax=float(e[1]),
        ymin=float(e[2]), ymax=float(e[3]),
        crs=x.get_crs("wkt"),
        names=names,
    )
    # terra stores values layer by layer
    out.setValues(v.ravel(order="F").tolist(), _opt())
    messages(out, "set_values")
    if filename:
        from .write import write
        return write(out, filename, overwrite=overwrite)
    return out


def _make_text_fun(fun: Union[str, Callable]) -> Optional[str]:
    """Try to map a callable to its C++ shortcut name."""
    if isinstance(fun, str):
        return fun if fun in _CPP_FUNS else None
    name = getattr(fun, "__name__", "")
    if name in _CPP_FUNS:
        return name
    return None


def app(
    x: SpatRaster,
    fun: Union[str, Callable],
    *,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a function to each cell across all layers of *x*.

    Built-in string functions (fastest): ``"sum"``, ``"mean"``, ``"median"``,
    ``"min"``, ``"max"``, ``"prod"``, ``"any"``, ``"all"``, ``"none"``,
    ``"sd"``, ``"std"``, ``"first"``, ``"modal"``, ``"which"``,
    ``"which.min"``, ``"which.max"``.

    For any other callable, *fun* receives a 1-D array of length nlyr and
    must return a scalar or 1-D array.

    Parameters
    ----------
    x : SpatRaster
    fun : str or callable
        Aggregation function.
    na_rm : bool
        Ignore NA values.
    filename : str
        Optional output filename.
    overwrite : bool
        Overwrite existing file.

    Returns
    -------
    SpatRaster
    """
    txt = _make_text_fun(fun)
    if txt is not None and txt in _CPP_FUNS:
        opt = spatoptions(filename, overwrite)
        xc = x.summary(txt, na_rm, opt)
        return messages(xc, "app")

    if callable(fun):
        fn = fun
    else:
        raise ValueError(f"Unknown function: {fun!r}")

    nr, nc = x.nrow(), x.ncol()
    nl = x.nlyr()
    v = _read_values(x).reshape(nr * nc, nl, order='F')
    result = np.apply_along_axis(fn, 1, v)
    return _rast_from_cells(x, result, filename, overwrite)


def lapp(
    x: SpatRaster,
    fun: Callable,
    *args,
    usenames: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a function to each cell, passing layers as separate arguments.

    The function *fun* is called as ``fun(layer1, layer2, …)`` where each
    argument is a 1-D array of length ncell (one value per cell).

    Parameters
    ----------
    x : SpatRaster
    fun : callable
        Function that accepts nlyr positional array arguments and returns
        an array of length ncell (or ncell × nout).
    *args : additional scalar arguments forwarded to *fun*.
    usenames : bool
        If True, pass layer arrays as keyword arguments named after the
        layer names.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    nr, nc = x.nrow(), x.ncol()
    nl = x.nlyr()
    from .names import _cpp_layer_names
    nms = _cpp_layer_names(x)
    v = _read_values(x).reshape(nr * nc, nl, order='F')

    if usenames:
        layer_kwargs = {nms[i]: v[:, i] for i in range(nl)}
        result = fun(*args, **layer_kwargs)
    else:
        layer_args = [v[:, i] for i in range(nl)]
        result = fun(*layer_args, *args)

    return _rast_from_cells(x, result, filename, overwrite)


def tapp(
    x: SpatRaster,
    index: Union[List, str],
    fun: Union[str, Callable],
    *,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a function to groups of layers identified by *index*.

    Parameters
    ----------
    x : SpatRaster
    index : list or str
        Group labels of length nlyr, or a time step string such as
        ``"years"``, ``"months"``, ``"days"``, ``"yearmonths"``.
    fun : str or callable
        Aggregation function.
    na_rm : bool
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    nl = x.nlyr()

    # Resolve time-based index strings
    if isinstance(index, str):
        if not x.hasTime:
            raise ValueError("tapp: x has no time stamps")
        choices = {
            "years": "years", "months": "months", "days": "days",
            "yearmonths": "yearmonths", "yearweeks": "yearweeks",
        }
        step = choices.get(index.lower(), None)
        if step is None:
            raise ValueError(f"Invalid time step: {index!r}")
        raw = list(x.time_raw)
        from datetime import datetime, timezone
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        if step == "years":
            index = [datetime.utcfromtimestamp(t).year for t in raw]
        elif step == "months":
            index = [datetime.utcfromtimestamp(t).month for t in raw]
        elif step == "days":
            index = [datetime.utcfromtimestamp(t).strftime("%Y-%m-%d") for t in raw]
        elif step == "yearmonths":
            index = [datetime.utcfromtimestamp(t).strftime("%Y%m") for t in raw]
        else:
            iso = [datetime.utcfromtimestamp(t).isocalendar() for t in raw]
            index = [f"{i[0]}{i[1]:02d}" for i in iso]

    index = list(index) if not isinstance(index, list) else index
    if len(index) < nl:
        index = (index * ((nl // len(index)) + 1))[:nl]

    # one output layer per group, in order of first appearance
    nms = [str(g) for g in dict.fromkeys(index)]

    txt = _make_text_fun(fun)
    if txt is not None and txt in _CPP_FUNS:
        # Use C++ backend
        int_index = _factor_encode(index)
        opt = spatoptions(filename, overwrite)
        xc = x.apply(int_index, txt, na_rm, nms, [], "", "UTC", opt)
        messages(xc, "tapp")
        xc.setNames(nms, True)
        return xc

    if not callable(fun):
        raise ValueError(f"Unknown function: {fun!r}")

    groups = {}
    for i, g in enumerate(index):
        groups.setdefault(g, []).append(i)

    nr, nc = x.nrow(), x.ncol()
    v_full = _read_values(x).reshape(nr * nc, nl, order='F')

    parts = []
    for g in dict.fromkeys(index):
        idx = groups[g]
        chunk = v_full[:, idx]
        r = np.apply_along_axis(fun, 1, chunk)
        if r.ndim == 1:
            r = r.reshape(-1, 1)
        parts.append(r)
    result = np.concatenate(parts, axis=1)
    if result.shape[1] != len(nms):
        n = result.shape[1] // len(nms)
        nms = [f"{g}_{i}" for g in nms for i in range(n)]
    return _rast_from_cells(x, result, filename, overwrite, nms)


def xapp(
    x: SpatRaster,
    y: SpatRaster,
    fun: Callable,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a two-argument function cell-by-cell using layers from *x* and *y*.

    *fun* is called as ``fun(x_row, y_row)`` where each argument is a 1-D
    array of length nlyr for one cell.

    Parameters
    ----------
    x : SpatRaster
    y : SpatRaster  Must be compatible with *x*.
    fun : callable
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    nr, nc = x.nrow(), x.ncol()
    nlx = x.nlyr()
    nly = y.nlyr()
    vx = _read_values(x).reshape(nr * nc, nlx, order='F')
    from .values import compare_geom
    compare_geom(x, y, crs=False)
    vy = _read_values(y).reshape(nr * nc, nly, order='F')
    result = np.array([fun(vx[i], vy[i]) for i in range(nr * nc)], dtype=float)
    return _rast_from_cells(x, result, filename, overwrite)


def rapp(
    x: SpatRaster,
    first: Union[int, SpatRaster],
    last: Union[int, SpatRaster],
    fun: Union[str, Callable],
    *,
    na_rm: bool = False,
    fill: float = float("nan"),
    clamp: bool = False,
    circular: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a function to a variable-length range of layers per cell.

    Parameters
    ----------
    x : SpatRaster
    first : int or SpatRaster
        First layer index (0-based), or a SpatRaster whose values give
        the start index for each cell.
    last : int or SpatRaster
        Last layer index (0-based), or a SpatRaster.
    fun : str or callable
    na_rm : bool
    fill : float
        Value passed to a custom *fun* for cells without a valid range of
        layers.
    clamp : bool
        Clamp indices to ``[0, nlyr - 1]``.
    circular : bool
        Treat layer sequence as circular.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    nl = x.nlyr()
    index = []
    fixed = []
    for nm, v in (("first", first), ("last", last)):
        if isinstance(v, SpatRaster):
            index.append(v.subset([0], _opt()))
            fixed.append(float("nan"))
        elif isinstance(v, (int, float, np.integer)) and v == int(v):
            if not 0 <= v < nl:
                raise ValueError(f"rapp: '{nm}' should be between 0 and {nl - 1}")
            fixed.append(float(v))
        else:
            raise TypeError(f"rapp: '{nm}' must be an integer or a SpatRaster")
    if not index:
        raise ValueError(
            "At least one of 'first' or 'last' must be a SpatRaster. "
            "Use app() for a fixed range."
        )
    from .rast import rast
    from .values import compare_geom
    index = index[0] if len(index) == 1 else rast(index)
    compare_geom(x, index, crs=False)

    txt = _make_text_fun(fun)
    if txt and txt in _CPP_FUNS:
        opt = spatoptions(filename, overwrite)
        # layer numbers are 1-based in C++
        idx = messages(index.arith_numb([1.0], "+", False, False, _opt()), "rapp")
        xc = x.rapply(idx, fixed[0] + 1, fixed[1] + 1, txt, clamp, na_rm, circular, opt)
        return messages(xc, "rapp")

    if not callable(fun):
        raise ValueError(f"Unknown function: {fun!r}")

    n = x.nrow() * x.ncol()
    vals = _read_values(x).reshape(nl, n)
    idx = _read_values(index).reshape(-1, n)
    start = np.full(n, fixed[0]) if not np.isnan(fixed[0]) else idx[0]
    end = np.full(n, fixed[1]) if not np.isnan(fixed[1]) else idx[-1]

    result = []
    for i in range(n):
        a, b = start[i], end[i]
        v = None
        if not (np.isnan(a) or np.isnan(b)):
            a, b = int(a), int(b)
            if clamp:
                a, b = max(a, 0), min(b, nl - 1)
                if circular:
                    a, b = min(a, nl - 1), max(b, 0)
            if 0 <= a < nl and 0 <= b < nl:
                if a <= b:
                    v = vals[a:b + 1, i]
                elif circular:
                    v = np.concatenate([vals[a:, i], vals[:b + 1, i]])
        if v is None:
            v = np.array([fill], dtype=float)
        elif na_rm:
            v = v[~np.isnan(v)]
        result.append(fun(v))
    return _rast_from_cells(x, np.array(result, dtype=float), filename, overwrite)


def sapp(
    x: SpatRaster,
    fun: Callable,
    *args,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Apply a single-layer function to each layer of *x* separately.

    Parameters
    ----------
    x : SpatRaster
    fun : callable
        Function that accepts a single-layer SpatRaster.
    *args : forwarded to *fun*.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster with the same number of layers as *x*.
    """
    from .rast import rast
    parts = []
    for i in range(x.nlyr()):
        lyr = x.subset([i], _opt())
        parts.append(fun(lyr, *args))
    result = rast(parts)
    return result


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _factor_encode(labels) -> List[int]:
    seen: dict = {}
    result = []
    for v in labels:
        if v not in seen:
            seen[v] = len(seen) + 1
        result.append(seen[v])
    return result
