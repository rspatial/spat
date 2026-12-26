"""Shared helpers for the Python API (parallel to terra R helpers)."""

from __future__ import annotations

import warnings
from contextvars import ContextVar
from typing import Any, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    import pandas as pd

# The options for writing files (argument "wopt") of the method that is being
# used: a dict with "filename" and "options". See _wrap.py
WOPT: ContextVar = ContextVar("wopt", default=None)

# options that affect how things are computed, not only how a file is written
_COMPUTE = {"memfrac", "memmin", "memmax", "tempdir", "progress", "steps", "threads", "parallel",
            "todisk", "verbose", "tolerance"}
_WRITE = {"datatype", "filetype", "gdal", "names", "NAflag", "scale", "offset", "metadata",
          "statistics", "overwrite"}


def _as_list(v: Any) -> list:
    if isinstance(v, (str, int, float)):
        return [v]
    return list(v)


def set_options(opt: Any, options: dict) -> Any:
    """Set options such as "datatype" or "gdal" (as in ``wopt``) in a SpatOptions"""
    import os
    bad = [k for k in options if k not in _WRITE and k not in _COMPUTE]
    if bad:
        raise TypeError(f"unknown option(s) for writing files: {', '.join(map(str, bad))}. "
                        f"Use: {', '.join(sorted(_WRITE | _COMPUTE))}")
    for k, v in options.items():
        if v is None:
            continue
        if k == "gdal":
            if isinstance(v, dict):
                v = [f"{i}={j}" for i, j in v.items()]
            opt.gdal_options = [str(i).replace(" ", "") for i in _as_list(v)]
        elif k == "names":
            opt.names = [str(i) for i in _as_list(v)]
        elif k in ("scale", "offset"):
            setattr(opt, k, [float(i) for i in _as_list(v)])
        elif k == "metadata":
            from .._methods.metadata import _parse_tags
            # in the order that is used in C++: name, value, domain
            opt.metadata = [f"{i[1]}_#_{i[2]}_#_{i[0]}" for i in _parse_tags(v, "")]
        elif k in ("memmin", "memmax"):  # GB
            setattr(opt, k, float(v) * 1024 ** 3 / 8 if v >= 0 else -1.0)
        elif k == "tempdir":
            v = os.path.abspath(os.path.expanduser(str(v)))
            if not os.path.isdir(v):
                raise ValueError(f"tempdir does not exist: {v}")
            opt.tempdir = v
        else:
            setattr(opt, k, v)
    return messages(opt, "wopt")


def _same_file(a: Any, b: Any) -> bool:
    import os
    return isinstance(a, str) and isinstance(b, str) and \
        os.path.expanduser(a.strip()) == os.path.expanduser(b.strip())


def use_wopt(opt: Any, filename: Any = "") -> Any:
    """
    Apply the "wopt" argument of the method that is being used. Options for
    writing are only used for the output file, not for intermediate results.
    """
    w = WOPT.get()
    if w is None:
        return opt
    out = bool(filename) and _same_file(filename, w["filename"])
    return set_options(opt, {k: v for k, v in w["options"].items() if out or k in _COMPUTE})


def spatoptions(filename: str = "", overwrite: bool = False) -> "Any":
    """Create a SpatOptions and apply filename / overwrite settings."""
    from .._terra import SpatOptions
    opt = SpatOptions()
    if filename:
        opt.filenames = [filename]
    if overwrite:
        opt.overwrite = True
    return use_wopt(opt, filename)


def messages(obj: Any, caller: str = "") -> Any:
    """
    Surface C++ warnings and errors stored on *obj*, like R's ``messages()``.

    Issues Python :class:`warnings.warn` for warnings and raises
    :exc:`RuntimeError` on error. Returns *obj* unchanged if there is no error.
    """
    prefix = f"[{caller}] " if caller else ""

    if hasattr(obj, "has_warning") and obj.has_warning():
        wmsg = " ".join(obj.getWarnings())
        warnings.warn(f"{prefix}{wmsg}", stacklevel=2)

    if hasattr(obj, "has_error") and obj.has_error():
        raise RuntimeError(f"{prefix}{obj.getError()}")

    return obj


def _read_values(x: Any) -> Any:
    """
    Read all cell values of a SpatRaster as a flat float array, layer by layer
    and row-major within each layer.

    File-backed rasters must be opened with ``readStart()`` before the C++
    ``readValues()`` / ``focal_values()`` can be used.
    """
    import numpy as np

    x.readStart()
    try:
        messages(x, "readStart")
        v = x.readValues(0, x.nrow(), 0, x.ncol())
    finally:
        x.readStop()
    messages(x, "readValues")
    return np.array(v, dtype=float)


def _get_spat_df(sdf: Any) -> "Optional[pd.DataFrame]":
    """
    Convert a ``SpatDataFrame`` C++ object to a pandas DataFrame.

    Duplicate column names are preserved (as in R ``as.data.frame(SpatVector)``
    with ``check.names=FALSE``), which matters for joins such as
    ``intersect()`` where both layers may share a field name.

    Returns None if pandas is not available or the SpatDataFrame is empty.
    """
    try:
        import pandas as pd
    except ImportError:
        return None

    if sdf is None:
        return None

    if hasattr(sdf, "values") and hasattr(sdf, "names"):
        cols = list(sdf.values())
        names = list(sdf.names)
        if not cols:
            return pd.DataFrame()
        # Build with integer keys first so duplicate *names* are not collapsed.
        frame = pd.DataFrame({i: cols[i] for i in range(len(cols))})
        frame.columns = names
        return frame

    if hasattr(sdf, "values"):
        raw = sdf.values()
    elif isinstance(sdf, dict):
        raw = sdf
    else:
        return None

    if not raw:
        return pd.DataFrame()

    if isinstance(raw, dict):
        return pd.DataFrame(raw)

    # Legacy list-of-columns without names metadata.
    return pd.DataFrame(raw)


def _make_spat_df(df: "pd.DataFrame") -> Any:
    """
    Convert a pandas DataFrame to a ``SpatDataFrame`` C++ object.
    """
    import ctypes
    import pandas as pd
    from .._terra import SpatDataFrame

    sdf = SpatDataFrame()
    for i, col in enumerate(df.columns):
        series = df.iloc[:, i]  # names can be duplicated
        dtype = series.dtype
        kind = dtype.kind if hasattr(dtype, "kind") else "O"

        if kind == "f":                        # float64 / float32
            vals = []
            for v in series:
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    f = float("nan")
                vals.append(f)
            sdf.add_column_double(vals, str(col))
        elif kind in ("i", "u"):               # int / uint
            # the smallest "long" is used for missing values
            na = -2 ** (8 * ctypes.sizeof(ctypes.c_long) - 1)
            vals = [na if pd.isna(v) else int(v) for v in series]
            sdf.add_column_long(vals, str(col))
        elif kind == "b":                      # bool
            vals = [2 if pd.isna(v) else int(bool(v)) for v in series]
            sdf.add_column_bool(vals, str(col))
        else:                                  # string / object / other
            na = "____NA_+"  # missing value in C++
            vals = [na if pd.api.types.is_scalar(v) and pd.isna(v) else str(v) for v in series]
            sdf.add_column_string(vals, str(col))
    return sdf


def character_crs(x: Union[str, Any], _caller: str = "") -> str:
    """
    Normalise a CRS string similarly to R's ``characterCRS`` (subset).
    """
    if x is None:
        return ""
    if isinstance(x, str):
        s = x
    else:
        # Another object with crs — use get_crs if present
        if hasattr(x, "get_crs"):
            return character_crs(x.get_crs("wkt"), _caller)
        s = str(x)

    if not s or s.lower() == "nan":
        return ""
    t = s.strip().lower()
    if t == "local":
        return (
            'LOCAL_CS["Cartesian (Meter)", LOCAL_DATUM["Local Datum",0], '
            'UNIT["Meter",1.0], AXIS["X",EAST], AXIS["Y",NORTH]]'
        )
    if t == "lonlat":
        return "+proj=longlat"
    return s
