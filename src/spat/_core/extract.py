"""
extract.py — extract raster values at points, lines, or polygons.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, TYPE_CHECKING, Union

import numpy as np

from .._terra import SpatRaster, SpatVector
from ._helpers import messages, spatoptions

if TYPE_CHECKING:
    import pandas as pd


# functions that terra can compute while extracting
_EXTRACT_FUNS = {
    "sum", "mean", "median", "modal", "min", "max", "prod", "any", "all",
    "sd", "std", "first",
}


def _extract_summarize(x, y, fun, na_rm, touches, small, weights, exact, opt):
    """One row per geometry of *y* (lines or polygons), one column per layer."""
    import pandas as pd
    from .names import _cpp_layer_names

    nms = _cpp_layer_names(x)
    nl = x.nlyr()
    fun_str = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    if fun_str in _EXTRACT_FUNS:
        if (weights or exact) and fun_str not in ("mean", "sum", "min", "max"):
            raise ValueError(
                "extract: with 'weights' or 'exact', fun must be one of "
                "'mean', 'sum', 'min', 'max'")
        flat = x.extractVectorFlat(y, [fun_str], na_rm, touches, small, "",
                                   False, False, weights, exact, opt)
        messages(x, "extract")
        return pd.DataFrame(np.array(flat, dtype=float).reshape(-1, nl), columns=nms)

    if not callable(fun):
        raise ValueError(f"extract: unknown function: {fun!r}")
    if weights or exact:
        raise ValueError(
            "extract: 'weights' and 'exact' cannot be used with a custom function")
    flat = x.extractVectorFlat(y, [""], False, touches, small, "",
                               False, False, False, False, opt)
    messages(x, "extract")
    e = np.array(flat, dtype=float).reshape(-1, nl + 1)
    out = np.full((y.nrow(), nl), np.nan)
    for i in range(y.nrow()):
        v = e[e[:, 0] == i + 1, 1:]  # 1-based IDs
        for j in range(nl):
            z = v[:, j]
            if na_rm:
                z = z[~np.isnan(z)]
            if z.size > 0:
                out[i, j] = fun(z)
    return pd.DataFrame(out, columns=nms)


def _extract_radius(x, y, radius, xy, id, bind, factors) -> "pd.DataFrame":
    """Points; use the nearest cell within the radius if a value is missing"""
    import pandas as pd
    from ._helpers import _get_spat_df
    from .names import _cpp_layer_names

    if x.nlyr() > 1:
        raise ValueError("extract: search_radius can only be used with a single layer")
    p = np.asarray(y.coordinates(), dtype=float)
    e = x.extractBuffer(p[0].tolist(), p[1].tolist(), radius, spatoptions())
    messages(x, "extract")
    df = pd.DataFrame({_cpp_layer_names(x)[0]: e[0], "distance": e[1], "cell": e[2]})
    if factors and x.hasCategories()[0]:
        from .levels import levels
        lev = levels(x)[0]
        df.isetitem(0, df.iloc[:, 0].map(dict(zip(lev.iloc[:, 0], lev.iloc[:, 1]))))
    if xy:
        ok = df["cell"].notna().to_numpy()
        c = np.full((len(df), 2), np.nan)
        if ok.any():
            c[ok] = np.asarray(x.xyFromCell(df["cell"][ok].tolist()), dtype=float).T
        df["x"], df["y"] = c[:, 0], c[:, 1]
    if id:
        df.insert(0, "ID", np.asarray(y.get_geometry()[0], dtype=int) - 1)
    if bind:
        y_df = _get_spat_df(y.df)
        if y_df is not None and len(y_df) == len(df):
            df = pd.concat([y_df.reset_index(drop=True), df], axis=1)
    return df


def _extract_table(x, y, e, part, factors, id, bind, wide) -> "pd.DataFrame":
    """*e* has the geometry number, the values of each layer, and the count"""
    import pandas as pd
    from ._helpers import _get_spat_df
    from .names import _cpp_layer_names

    nl = x.nlyr()
    nms = _cpp_layer_names(x)
    e = pd.DataFrame(np.array(e, dtype=float).T, columns=["ID", *range(nl), "count"])
    e["ID"] = e["ID"].astype(int)
    if not part:
        e["count"] = e["count"].astype(int)
    if factors and any(x.hasCategories()):
        from .levels import levels
        for i, lev in enumerate(levels(x)):
            if lev is not None:
                e[i] = e[i].map(dict(zip(lev.iloc[:, 0], lev.iloc[:, 1])))
        e = e.dropna(subset=list(range(nl)))
    out = e.groupby(["ID", *range(nl)], sort=True)["count"].sum().reset_index()
    if wide and nl == 1:
        out = out.pivot(index="ID", columns=0, values="count").reindex(range(y.nrow())).fillna(0)
        if (e["count"] % 1 == 0).all():
            out = out.astype(int)
        out.columns = [f"count.{i:g}" if isinstance(i, float) else f"count.{i}" for i in out.columns]
        out = out.reset_index()
        if bind:
            y_df = _get_spat_df(y.df)
            if y_df is not None and len(y_df) == len(out):
                out = pd.concat([y_df.reset_index(drop=True), out], axis=1)
    else:
        out.columns = ["ID", *nms, "count"]
    if not id:
        out = out.drop(columns="ID")
    return out


def _layer_for_each(x, y, layer) -> "np.ndarray":
    """The (0-based) number of the layer to use for each geometry of *y*."""
    import pandas as pd
    from .names import _cpp_layer_names

    nms, n = _cpp_layer_names(x), y.nrow()
    if isinstance(layer, str) and layer not in nms and layer in list(y.names):
        from .values import _vect_values
        layer = _vect_values(y)[layer].tolist()
    if isinstance(layer, (str, int, float, np.number)):
        layer = [layer]
    layer = list(layer)
    if len(layer) == 0 or len(layer) > n:
        raise ValueError("extract: layer must have one value, or one for each geometry")
    out = []
    for i in layer:
        if isinstance(i, str):
            if i not in nms:
                raise ValueError(f"extract: there is no layer {i!r}")
            i = nms.index(i)
        elif pd.isna(i) or i != int(i) or not 0 <= i < len(nms):
            raise ValueError(f"extract: layer must be between 0 and {len(nms) - 1}")
        out.append(int(i))
    return np.resize(out, n)


def _use_layer(x, df, layer, rows, factors) -> "pd.DataFrame":
    """
    Replace the columns with the values of all layers with "layer" and "value".
    *rows* has the geometry number for each row of *df*.
    """
    import pandas as pd
    from .names import _cpp_layer_names

    nms, nl = _cpp_layer_names(x), x.nlyr()
    first = 1 if len(df.columns) and df.columns[0] == "ID" else 0
    k = layer[rows]
    v = df.iloc[:, first:first + nl].to_numpy(dtype=float)
    v = v[np.arange(len(df)), k] if len(df) else np.array([], dtype=float)
    if factors and any(x.hasCategories()):
        from .levels import levels
        lev = levels(x)
        v = pd.Series(v, dtype=object)
        for i in np.unique(k):
            if lev[i] is not None:
                look = dict(zip(lev[i].iloc[:, 0], lev[i].iloc[:, 1]))
                v[k == i] = v[k == i].map(look)
        v = v.to_numpy()
    new = pd.DataFrame({"layer": pd.Series([nms[i] for i in k], dtype=object), "value": v})
    return pd.concat([df.iloc[:, :first], new, df.iloc[:, first + nl:]], axis=1)


def _flat_extract_to_dataframe(
    flat: List[float],
    *,
    geo: str,
    nl: int,
    nc: int,
    cn: List[str],
    cells: bool,
) -> "pd.DataFrame":
    """Reshape ``extractVectorFlat`` output like R ``extract.R`` (matrix + colnames)."""
    import pandas as pd

    e = np.asarray(flat, dtype=float)
    if e.size == 0:
        return pd.DataFrame(columns=cn)

    if geo == "points":
        if nc == nl:
            # all points for the first layer, then the second layer, ...
            nrow = e.size // nc
            mat = e.reshape((nrow, nc), order="F")
        else:
            nrow = e.size // nc
            mat = e.reshape((nrow, nc), order="C")
        ids = np.arange(0, nrow, dtype=float)
        arr = np.column_stack([ids, mat])
    else:
        ncol = nc + 1
        nrow = e.size // ncol
        arr = e.reshape((nrow, ncol), order="C")
        arr[:, 0] -= 1  # 1-based in C++

    df = pd.DataFrame(arr, columns=list(cn))
    return df


def extract(
    x: Union[SpatRaster, SpatVector],
    y: Union[SpatVector, "np.ndarray", "pd.DataFrame", List],
    *,
    method: str = "simple",
    layer: Optional[Union[int, str, Sequence[Union[int, str]]]] = None,
    fun: Optional[Union[str, Callable]] = None,
    na_rm: bool = False,
    bind: bool = False,
    raw: bool = False,
    cells: bool = False,
    xy: bool = False,
    id: bool = True,
    weights: bool = False,
    exact: bool = False,
    touches: Optional[bool] = None,
    small: bool = True,
    factors: bool = False,
    search_radius: float = 0,
    wide: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> "pd.DataFrame":
    """
    Extract raster values at spatial locations.

    Parameters
    ----------
    x : SpatRaster
        Raster with values to extract.
    y : SpatVector, array, or list
        Locations.  Points, lines, or polygons.  Can also be a matrix or
        list of ``[x_coord, y_coord]`` pairs.
    method : str
        ``"simple"`` (cell-centre, default) or ``"bilinear"``
        (4-cell bilinear interpolation; points only).
    layer : int, str, or a list of these, optional
        The layer to extract values from, for each geometry: (0-based) numbers or
        names; recycled if there are fewer than geometries. It can also be the
        name of an attribute of *y* that has these. The values are in a single
        column, "value". For lines and polygons, column "layer" has the name of
        the layer that was used.
    fun : str or callable, optional
        Aggregation function for polygons/lines (ignored for points).  A
        custom function gets a 1-D array with the values of one layer for one
        geometry.  If None, all intersecting values are returned.  Use
        ``"table"`` to count the number of cells with each value (or, if there
        are more layers, with each combination of values); with *weights* or
        *exact* the counts are the sum of the fractions covered.
    na_rm : bool
        Ignore NA values when aggregating.
    bind : bool
        Append extracted values to the attribute table of *y*.
    raw : bool
        Return numeric matrix without conversion of factor levels.
    cells : bool
        Include cell numbers in the output.
    xy : bool
        Include x/y coordinates in the output.
    ID : bool
        Include (0-based) feature IDs in the output.
    weights : bool
        Include fractional cell coverage weights (polygons only).
    exact : bool
        Compute exact fractional weights (slower).
    touches : bool, optional
        Include all cells that are touched by lines or polygons, not only
        those on the line render path or whose center is inside a polygon.
        The default is True for lines and False for polygons.
    small : bool
        Include cells where the polygon is smaller than a cell.
    factors : bool
        Return factor levels as strings rather than integers.
    search_radius : float
        For points and a raster with a single layer. If the value of the cell
        of a point is missing, use the nearest cell that has a value and is
        within this distance (in m if the raster has longitude/latitude
        coordinates, otherwise in the unit of the crs). This adds the columns
        "distance" and "cell".
    wide : bool
        For ``fun="table"`` and a single layer: return one row for each
        geometry, and one column for each value.
    filename : str
    overwrite : bool

    Returns
    -------
    pandas.DataFrame
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for extract()")
    from ._helpers import _get_spat_df

    # Coerce y to SpatVector if needed
    if not isinstance(y, SpatVector):
        from .vect import vect
        y = vect(y)

    # SpatVector × SpatVector: spatial join. For each feature in *y*, return
    # the attributes of *x* whose geometry contains it (point-in-polygon, etc).
    if isinstance(x, SpatVector):
        # Use the C++ relate matrix to find which x-feature each y intersects.
        from .relate import relate as _relate
        rel = np.asarray(_relate(x, y, "intersects"), dtype=bool)
        # rel has shape (nrow_x, nrow_y); for each y find the first matching x.
        ny = y.nrow()
        x_df = _get_spat_df(x.df)
        if x_df is None:
            x_df = pd.DataFrame()
        rows = []
        for j in range(ny):
            hits = np.flatnonzero(rel[:, j])
            if hits.size == 0:
                row = {col: np.nan for col in x_df.columns}
            else:
                row = x_df.iloc[int(hits[0])].to_dict() if not x_df.empty else {}
            rows.append(row)
        out = pd.DataFrame(rows, columns=list(x_df.columns))
        if id:
            out.insert(0, "id.y", np.arange(0, ny, dtype=int))
        return out

    opt = spatoptions(filename, overwrite)

    if touches is None:
        touches = y.type() == "lines"

    geo = y.type()
    if search_radius > 0 and geo == "points":
        return _extract_radius(x, y, float(search_radius), xy, id, bind, factors)
    if isinstance(fun, str) and fun == "table" and geo != "points":
        if layer is not None:
            import warnings
            warnings.warn("extract: argument 'layer' is ignored when fun='table'", stacklevel=2)
        part = bool(weights) or bool(exact)
        e = x.extract_table(y, bool(touches), bool(small), bool(weights) and not exact, bool(exact), opt)
        messages(x, "extract")
        return _extract_table(x, y, e, part, factors, id, bind, wide or bind)
    if layer is not None:
        layer = _layer_for_each(x, y, layer)
    if fun is not None and geo != "points":
        df = _extract_summarize(x, y, fun, na_rm, touches, small, weights, exact, opt)
        if layer is not None:
            df = _use_layer(x, df, layer, np.arange(len(df)), factors)
        if id:
            df.insert(0, "ID", range(0, len(df)))
        if bind:
            y_df = _get_spat_df(y.df)
            if y_df is not None and len(y_df) == len(df):
                df = pd.concat([y_df.reset_index(drop=True), df], axis=1)
        return df

    flat = x.extractVectorFlat(y, [""], False, touches, small, method, cells, xy, weights, exact, opt)
    messages(x, "extract")

    nl = x.nlyr()
    nc = nl
    from .names import _cpp_layer_names
    names = _cpp_layer_names(x)
    cn: List[str] = ["ID"] + names
    if cells:
        cn.append("cell")
        nc += 1
    if xy:
        cn.extend(["x", "y"])
        nc += 2
    if weights:
        cn.append("weight")
        nc += 1
    elif exact:
        cn.append("fraction")
        nc += 1

    df = _flat_extract_to_dataframe(flat, geo=geo, nl=nl, nc=nc, cn=cn, cells=cells)

    if layer is not None:
        rows = df["ID"].to_numpy(dtype=int)
        if geo == "points" and len(df) != y.nrow():  # multi-points
            rows = np.asarray(y.get_geometry()[0], dtype=int) - 1
            df["ID"] = rows.astype(float)
        df = _use_layer(x, df, layer, rows, factors)
        if geo == "points":
            df = df.drop(columns=["layer"])

    if not id and "ID" in df.columns:
        df = df.drop(columns=["ID"])

    if factors and layer is None:
        cats = x.getCategories()
        for i, cat in enumerate(cats):
            lnm = names[i]
            ct_df = _get_spat_df(cat.df) if cat.df.nrow > 0 else None
            if ct_df is not None and lnm in df.columns:
                idx_col = ct_df.columns[0]
                lbl_col = ct_df.columns[max(1, cat.index)]
                mapping = dict(zip(ct_df[idx_col], ct_df[lbl_col]))
                df[lnm] = df[lnm].map(mapping)

    if bind:
        y_df = _get_spat_df(y.df)
        if y_df is not None and len(y_df) == len(df):
            df = pd.concat([y_df.reset_index(drop=True), df.reset_index(drop=True)], axis=1)

    return df


def extract_xy(
    x: SpatRaster,
    xy: Union["np.ndarray", List],
    method: str = "simple",
) -> "pd.DataFrame":
    """
    Extract raster values at x/y coordinate pairs.

    Parameters
    ----------
    x : SpatRaster
    xy : array-like, shape (n, 2)
        Coordinate pairs (x_col, y_col).
    method : str
        ``"simple"`` or ``"bilinear"``.

    Returns
    -------
    pandas.DataFrame with columns matching layer names.
    """
    from .vect import vect

    xy_arr = np.asarray(xy, dtype=float)
    if xy_arr.ndim == 1:
        xy_arr = xy_arr.reshape(1, -1)
    if xy_arr.shape[1] < 2:
        raise ValueError("xy must have at least 2 columns")

    pts = vect(xy_arr[:, :2], type="points", crs=x.get_crs("wkt"))
    return extract(x, pts, method=method)
