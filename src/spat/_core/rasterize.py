"""
rasterize.py — convert vector data to raster.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional, TYPE_CHECKING, Union
import numpy as np

from .._terra import SpatRaster, SpatVector, SpatOptions
from ._helpers import messages, spatoptions
from .names import _cpp_layer_names

if TYPE_CHECKING:
    import pandas as pd


def _opt() -> SpatOptions:
    return SpatOptions()


_POINT_FUNS = {"first", "last", "pa", "sum", "mean", "count", "min", "max", "prod", "modal"}
_VECTOR_FUNS = {"", "first", "last", "sum", "mean", "count", "min", "max"}


def _named_function(fun: Callable) -> Optional[str]:
    """The name of the C++ function that does the same thing, if there is one."""
    fun = getattr(fun, "fun", fun)  # Callback
    for name, funs in {
        "sum": (sum, np.sum), "mean": (np.mean,), "min": (min, np.min, np.amin),
        "max": (max, np.max, np.amax), "count": (len, np.size), "prod": (np.prod,),
    }.items():
        if any(fun is i for i in funs):
            return name
    return None


def _rasterize_fun(fun: Optional[Union[str, Callable]], points: bool) -> Union[str, Callable]:
    """The name of a function; or, for points, a function."""
    if fun is None:
        return "last" if points else ""
    if callable(fun):
        name = _named_function(fun)
        if name is None:
            if points:
                return fun
            raise ValueError(
                "rasterize: with lines and polygons, fun must be 'first', 'last', 'min', 'max', "
                "'mean', 'count', or 'sum'")
        fun = name
    fun = str(fun).lower()
    if fun not in (_POINT_FUNS if points else _VECTOR_FUNS):
        known = ", ".join(repr(i) for i in sorted((_POINT_FUNS if points else _VECTOR_FUNS) - {""}))
        raise ValueError(f"rasterize: fun must be one of {known}; not {fun!r}")
    return fun


def _is_na_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and val == "NA":
        return True
    try:
        import pandas as pd
        if pd.isna(val):
            return True
    except ImportError:
        pass
    return False


def _point_rasterize_values(
    x: SpatVector,
    field: Union[str, float, int, None],
    fun: str,
    n: int,
) -> np.ndarray:
    """
    Build per-point values for ``rasterizePointsXY``, mirroring R
    ``rasterize_points()`` / ``rasterize(SpatVector, ...)`` for points.

    For ``fun='count'``, values are only used to honour ``na_rm`` in the C++
    core (``std::isnan``); non-NA points are counted regardless of field
    content, matching terra.
    """
    if isinstance(field, (int, float)) and not isinstance(field, bool):
        return np.full(n, float(field))

    if not (isinstance(field, str) and field != ""):
        return np.ones(n, dtype=float)

    if field not in _cpp_layer_names(x):
        raise ValueError(f"{field!r} is not a field in x")

    import pandas as pd
    from ._helpers import _get_spat_df

    df = _get_spat_df(x.df)
    if df is None or field not in df.columns:
        raise ValueError(f"{field!r} is not a field in x")

    col = df[field]
    # R ``$`` on a data.frame with duplicate names returns the first match.
    if isinstance(col, pd.DataFrame):
        col = col.iloc[:, 0]

    if fun == "count":
        vals = np.ones(len(col), dtype=float)
        for i, v in enumerate(col):
            if _is_na_scalar(v):
                vals[i] = np.nan
        return vals

    if pd.api.types.is_numeric_dtype(col):
        return col.to_numpy(dtype=float)

    if pd.api.types.is_bool_dtype(col):
        return col.to_numpy(dtype=float)

    # Character / factor columns: terra coerces to 0-based integer codes.
    codes, _ = pd.factorize(col, use_na_sentinel=True)
    vals = codes.astype(float)
    vals[codes < 0] = np.nan
    return vals


def rasterize(
    x: Union[SpatVector, np.ndarray, "pd.DataFrame"],
    y: SpatRaster,
    field: Union[str, float, int, None] = "",
    fun: Optional[Union[str, Callable]] = None,
    *,
    background: float = float("nan"),
    touches: bool = False,
    update: bool = False,
    cover: bool = False,
    by: Optional[str] = None,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Convert a SpatVector (or coordinate matrix) to a SpatRaster.

    Parameters
    ----------
    x : SpatVector, ndarray (n×2 point coords), or DataFrame
        Features to rasterize.
    y : SpatRaster
        Template raster (extent, resolution, CRS).
    field : str, float, or None
        Attribute column to use as cell values, a numeric constant, or
        ``""`` (presence = 1).
    fun : str or callable, optional
        What to do if there are multiple geometries in a cell: ``"first"``, ``"last"``
        (the default), ``"sum"``, ``"mean"``, ``"count"``, ``"min"``, or ``"max"``.
        For points it can also be ``"pa"`` (presence/absence), ``"prod"``, ``"modal"``,
        or a function that takes an array with the values of the points in a cell,
        and returns a single number.
    background : float
        Value for cells not covered by any feature.
    touches : bool
        Include cells touched by polygon boundaries.
    update : bool
        Update (fill) *y* with rasterized values rather than creating a new
        blank raster.
    cover : bool
        Return fractional cell coverage rather than feature values.
    by : str, optional
        Split *x* by the values of this column and rasterize separately
        (returns a multi-layer raster).
    na_rm : bool
        Ignore NA values when aggregating.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    import pandas as pd

    if isinstance(x, np.ndarray) or isinstance(x, pd.DataFrame):
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        x_crds = arr[:, :2]
        values_arr = np.ones(len(x_crds), dtype=float)
        return _rasterize_points_xy(x_crds, values_arr, y, fun, background, update, na_rm, filename, overwrite)

    if not isinstance(x, SpatVector):
        raise TypeError("x must be a SpatVector, ndarray, or DataFrame")

    if by is not None:
        svc = messages(x.split(by), "split")
        parts = [svc.get(i) for i in range(svc.size())]
        layers = [
            rasterize(
                p,
                y,
                field=field,
                fun=fun,
                background=background,
                touches=touches,
                update=update,
                cover=cover,
                na_rm=na_rm,
            )
            for p in parts
        ]
        if not layers:
            raise ValueError("rasterize(by=...): split produced no groups")
        opt = SpatOptions()
        out = layers[0].deepcopy()
        for lr in layers[1:]:
            out.addSource(lr.deepcopy(), True, opt)
        out = messages(out, "rast")
        split_names = _cpp_layer_names(svc)
        if split_names and len(split_names) == out.nlyr():
            from .names import _set_names_rast

            out = _set_names_rast(out, [str(n) for n in split_names])
        return out

    geom_type = x.type()

    if "points" in geom_type.lower():
        xy = np.array(x.coordinates(), dtype=float)[:2].T
        fun_str = _rasterize_fun(fun, True)
        values_arr = _point_rasterize_values(x, field, fun_str, len(xy))
        return _rasterize_points_xy(
            xy, values_arr, y, fun_str, background, update, na_rm, filename, overwrite
        )

    # Lines / polygons via C++ SpatRaster::rasterize(x, field, values, background,
    # touches, fun, weights, update, minmax, opt) — see R/rasterize.R
    values_vec: List[float] = [1.0]
    field_str = ""
    fun_str = _rasterize_fun(fun, False)

    if cover and "polygons" in geom_type.lower():
        # R: rasterize(..., "", 1, background, touches, "", TRUE, FALSE, TRUE, opt)
        fun_str = ""
    else:
        if isinstance(field, (int, float)) and not isinstance(field, bool):
            values_vec = [float(field)]
        elif isinstance(field, str) and field != "":
            if field not in _cpp_layer_names(x):
                raise ValueError(f"{field!r} is not a field in x")
            field_str = field
            if na_rm:
                from ._helpers import _get_spat_df

                df = _get_spat_df(x.df)
                col = df[field_str]
                # Only numeric columns can carry NA in a meaningful sense
                # for rasterize; for non-numeric leave the rows alone.
                try:
                    col_f = np.asarray(col, dtype=float)
                    mask = ~np.isnan(col_f)
                except (TypeError, ValueError):
                    mask = np.ones(len(col), dtype=bool)
                if not mask.all():
                    from .subset import _subset_vect

                    x = _subset_vect(x, mask.tolist())

    opt = spatoptions(filename, overwrite)
    if fun_str == "count":
        fun_str, field_str, values_vec = "sum", "", [1.0]
    elif fun_str in ("first", "last", "min", "max"):
        # the value of the last geometry is used
        order = None
        if fun_str == "first":
            order = np.arange(x.nrow())[::-1]
        elif field_str and fun_str in ("min", "max"):
            from ._helpers import _get_spat_df

            col = pd.Series(_get_spat_df(x.df)[field_str].to_numpy())
            order = col.sort_values(
                ascending=fun_str == "max", kind="stable", na_position="last").index.to_numpy()
        if order is not None:
            from .subset import _subset_vect

            x = _subset_vect(x, [int(i) for i in order])
        fun_str = ""

    def ras(fld, val, bg, fun, upd, op):
        out = y.rasterize(x, fld, val, bg, touches, fun, cover, upd, True, op)
        return messages(out, "rasterize")

    nan = float("nan")
    if fun_str in ("sum", "mean"):
        from .arith import not_na
        from .math import ifel

        # sums are zero where there are no geometries
        n = ras("", [1.0], nan, "", False, SpatOptions())
        out = ras(field_str, values_vec, nan, "sum", False, SpatOptions())
        if fun_str == "mean":
            from .arith import _rast_arith_rast

            count = ras("", [1.0], nan, "sum", False, SpatOptions())
            out = messages(_rast_arith_rast(out, count, "/"), "rasterize")
        fill = float(background)
        if update and y.hasValues:
            fill = y
            if fun_str == "sum":  # add to the existing values
                from .arith import _rast_arith_rast

                out = messages(_rast_arith_rast(out, y, "+"), "rasterize")
        out = messages(ifel(not_na(n), out, fill,
                            filename=filename, overwrite=overwrite), "rasterize")
        if field_str and out.nlyr() == 1:
            out.setNames([field_str], True)
        return out
    return ras(field_str, values_vec, float(background), fun_str, update, opt)


def _rasterize_points_xy(
    xy: np.ndarray,
    values: np.ndarray,
    template: SpatRaster,
    fun: Optional[Union[str, Callable]],
    background: float,
    update: bool,
    na_rm: bool,
    filename: str,
    overwrite: bool,
) -> SpatRaster:
    fun_str = _rasterize_fun(fun, True)
    if callable(fun_str):
        return _rasterize_points_fun(
            xy, values, template, fun_str, background, update, na_rm, filename, overwrite)
    opt = spatoptions(filename if not update else "", True if not update else overwrite)
    xc = template.rasterizePointsXY(
        xy[:, 0].tolist(), xy[:, 1].tolist(),
        fun_str, values.tolist(), na_rm, background, opt
    )
    result = messages(xc, "rasterize")
    if update:
        from .generics import cover as rast_cover
        result = rast_cover(result, template, filename=filename, overwrite=overwrite)
    return result


def _rasterize_points_fun(xy, values, template, fun, background, update, na_rm, filename, overwrite):
    """Rasterize points with a Python function"""
    import pandas as pd

    from .rast import rast

    cell = np.asarray(template.cellFromXY(xy[:, 0].tolist(), xy[:, 1].tolist(), float("nan")))
    keep = ~np.isnan(cell)
    if na_rm:
        keep &= ~np.isnan(values)
    v = np.full(int(template.ncell()), float(background))
    groups = pd.Series(values[keep]).groupby(cell[keep].astype(np.int64))
    for i, g in groups:
        v[i] = float(fun(g.to_numpy()))
    out = rast(template, nlyrs=1, vals=v)
    if update and template.hasValues:
        from .generics import cover as rast_cover
        return rast_cover(out, template, filename=filename, overwrite=overwrite)
    if filename:
        from .write import _write_raster
        return _write_raster(out, filename, overwrite=overwrite)
    return out


# ---------------------------------------------------------------------------
# rasterize_geom
# ---------------------------------------------------------------------------

def rasterize_geom(
    x: SpatVector,
    y: SpatRaster,
    fun: str = "count",
    unit: str = "m",
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Rasterize a geometric property (area, length, or count) of *x*.

    Parameters
    ----------
    x : SpatVector
    y : SpatRaster
        Template raster.
    fun : str
        ``"count"`` (default), ``"area"``, or ``"length"``.
    unit : str
        Units for area/length: ``"m"`` or ``"km"``.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    opt = spatoptions(filename, overwrite)
    xc = y.rasterizeGeom(x, unit, fun, opt)
    return messages(xc, "rasterize_geom")
