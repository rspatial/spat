"""
aggregate.py — spatial aggregation and disaggregation of raster and vector objects.
"""
from __future__ import annotations
from typing import Callable, List, Optional, Union
import numpy as np

from .._terra import SpatRaster, SpatVector
from ._helpers import messages, spatoptions, _read_values



# ---------------------------------------------------------------------------
# aggregate SpatRaster
# ---------------------------------------------------------------------------

_AGG_FUNS = {
    "sum", "mean", "median", "modal", "min", "max", "prod", "any", "all",
    "count", "sd", "std", "first", "none", "sdpop", "which.min", "which.max", "table",
}


def _aggregate_rast(
    x: SpatRaster,
    fact: Union[int, List[int]] = 2,
    fun: Union[str, Callable] = "mean",
    *,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Aggregate cells of a SpatRaster.

    Parameters
    ----------
    x : SpatRaster
    fact : int or list of int
        Aggregation factor.  A scalar applies to rows, columns, and layers
        (if multi-layer).  A 2-element list [row_factor, col_factor]
        aggregates rows and columns separately.  A 3-element list
        [row_factor, col_factor, layer_factor] also aggregates layers.
    fun : str or callable
        Aggregation function.  Built-in shortcuts: ``"sum"``, ``"mean"``,
        ``"median"``, ``"min"``, ``"max"``, ``"sd"``, ``"modal"``, ``"table"``
        (a layer with the number of cells for each value), … Or a function that
        gets a 1-D array with the values of a block of cells. It must return
        one or more numbers, always the same number of them. If there are more,
        the output has the first number for each layer, then the second one, etc.
    na_rm : bool
        Ignore NA values.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if isinstance(fact, int):
        fact_r, fact_c, fact_l = fact, fact, 1
    elif len(fact) == 2:
        fact_r, fact_c, fact_l = int(fact[0]), int(fact[1]), 1
    else:
        fact_r, fact_c, fact_l = int(fact[0]), int(fact[1]), int(fact[2])

    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    if txt in _AGG_FUNS:
        which = txt.startswith("which.")
        opt = spatoptions() if which else spatoptions(filename, overwrite)
        xc = x.aggregate([fact_r, fact_c, fact_l], "std" if txt == "sdpop" else txt, na_rm, opt)
        xc = messages(xc, "aggregate")
        if which:  # 1-based in C++
            xc = messages(xc.arith_numb([1.0], "-", False, False, spatoptions(filename, overwrite)), "aggregate")
        return xc

    if not callable(fun):
        raise ValueError(f"Unknown aggregation function: {fun!r}")

    nr, nc, nl = x.nrow(), x.ncol(), x.nlyr()
    vals = _read_values(x).reshape(nl, nr, nc)

    # let terra compute the output geometry (incomplete blocks are kept)
    out = x.geometry(nl, False, False, False, False).aggregate(
        [fact_r, fact_c, fact_l], "mean", na_rm, spatoptions())
    out = messages(out, "aggregate")
    new_nr, new_nc, new_nl = out.nrow(), out.ncol(), out.nlyr()

    # blocks that are partly outside of the raster have NA for these cells
    vals = np.pad(vals, ((0, new_nl * fact_l - nl), (0, new_nr * fact_r - nr),
                         (0, new_nc * fact_c - nc)), constant_values=np.nan)
    result = None
    for i in range(new_nl):
        for r in range(new_nr):
            rows = vals[i * fact_l:(i + 1) * fact_l, r * fact_r:(r + 1) * fact_r]
            for c in range(new_nc):
                block = rows[:, :, c * fact_c:(c + 1) * fact_c].ravel()
                if na_rm:
                    block = block[~np.isnan(block)]
                if block.size == 0:
                    continue
                v = np.asarray(fun(block), dtype=float).ravel()
                if result is None:
                    if v.size == 0:
                        raise ValueError("aggregate: fun does not return a value")
                    result = np.full((v.size, new_nl, new_nr, new_nc), np.nan)
                elif v.size != len(result):
                    raise ValueError("aggregate: fun must always return the same number of values")
                result[:, i, r, c] = v
    if result is None:
        result = np.full((1, new_nl, new_nr, new_nc), np.nan)
    if len(result) > 1:
        n = new_nl * len(result)
        out = messages(out.geometry(n, False, False, False, False), "aggregate")
        out.names = [f"lyr.{i + 1}" for i in range(n)]

    out.setValues(result.ravel().tolist(), spatoptions())
    out = messages(out, "aggregate")
    if filename:
        from .write import write
        return write(out, filename, overwrite=overwrite)
    return out


def disagg(
    x: SpatRaster,
    fact: Union[int, List[int]],
    method: str = "near",
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Disaggregate (increase resolution) of a SpatRaster.

    Parameters
    ----------
    x : SpatRaster
    fact : int or list of int
        Disaggregation factor.
    method : str
        ``"near"`` (nearest-neighbour, default) or ``"bilinear"``.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if isinstance(fact, int):
        fact = [fact, fact]
    elif len(fact) == 1:
        fact = [int(fact[0]), int(fact[0])]
    else:
        fact = [int(fact[0]), int(fact[1])]
    if method not in ("near", "bilinear"):
        raise ValueError("disagg: method must be 'near' or 'bilinear'")
    if method == "bilinear":
        from .generics import resample
        template = x.set_resolution(x.xres() / fact[1], x.yres() / fact[0])
        return resample(x, template, method="bilinear", filename=filename, overwrite=overwrite)
    opt = spatoptions(filename, overwrite)
    xc = x.disaggregate(fact, opt)
    return messages(xc, "disagg")


# ---------------------------------------------------------------------------
# aggregate SpatVector
# ---------------------------------------------------------------------------

_ATT_FUNS = {
    "mean": np.mean, "sum": np.sum, "min": np.min, "max": np.max, "median": np.median,
    "prod": np.prod, "sdpop": np.std, "std": np.std,
    "sd": lambda v: np.std(v, ddof=1) if len(v) > 1 else np.nan,
}


def _aggregate_attributes(d, by, group, ng, fun, count, na_rm):
    """The attributes of each group. *group* has the number of the group of each row."""
    import pandas as pd

    rows = [np.flatnonzero(group == i) for i in range(ng)]
    # by position, because names can be duplicated
    out = [d.iloc[[i[0] for i in rows], j].reset_index(drop=True) for j in by]
    if fun is None:
        numeric = []
    else:
        numeric = [j for j in range(d.shape[1]) if j not in by and d.dtypes.iloc[j].kind in "iuf"]
        if isinstance(fun, str):
            if fun not in _ATT_FUNS:
                raise ValueError(f"aggregate: fun must be a function or one of {sorted(_ATT_FUNS)}")
            prefix, f = fun, _ATT_FUNS[fun]
        else:
            prefix, f = "agg", fun
    for j in numeric:
        v = d.iloc[:, j].to_numpy(dtype=float)
        z = []
        for i in rows:
            k = v[i]
            if na_rm:
                k = k[~np.isnan(k)]
            z.append(f(k) if len(k) else np.nan)
        out.append(pd.Series(z, name=f"{prefix}_{d.columns[j]}"))
    for j in range(d.shape[1]):
        if j in by or j in numeric:
            continue
        # keep the value if it is the same for the entire group
        v = d.iloc[:, j]
        z = []
        for i in rows:
            u = v.iloc[i]
            same = u.isna().all() or (u.notna().all() and u.nunique() == 1)
            z.append(u.iloc[0] if same else None)
        out.append(pd.Series(z, name=d.columns[j], dtype=object).infer_objects())
    if count:
        out.append(pd.Series([len(i) for i in rows], name="agg_n"))
    return pd.concat(out, axis=1)


def _aggregate_vect(
    x: SpatVector,
    by: Optional[Union[str, int, List[Union[str, int]]]] = None,
    dissolve: bool = True,
    fun: Optional[Union[str, Callable]] = "mean",
    count: bool = True,
    *,
    na_rm: bool = False,
) -> SpatVector:
    """
    Combine geometries, either all of them, or by group.

    Parameters
    ----------
    x : SpatVector
    by : str, int, or list, optional
        The attribute(s) to group by: names or (0-based) column numbers. With
        more than one, there is a group for each combination of values.
    dissolve : bool
        If True, borders between the geometries of a group are removed.
    fun : str, callable, or None
        How to summarize the numeric attributes: "mean", "sum", "min", "max",
        "median", "prod", "sd", "sdpop", or a function that gets an array with
        the values of a group. The names of these get a prefix, for example
        ``mean_`` (or ``agg_`` for a function). Other attributes are kept if all
        geometries in a group have the same value, and are missing if not. With
        None the numeric attributes are treated like that too.
    count : bool
        Add ``agg_n``, the number of geometries in each group.
    na_rm : bool
        Ignore missing values when using *fun*.

    Returns
    -------
    SpatVector
        If *by* is None there are no attributes.
    """
    by = [] if by is None else [by] if isinstance(by, (str, int, np.integer)) else list(by)
    if len(by) == 0 or by == [""]:
        # The C++ side has a dedicated entry point for this case.
        out = x.aggregate_nofield(bool(dissolve))
        return messages(out, "aggregate")

    import pandas as pd
    from .values import _set_vect_values, _vect_values

    nms = list(x.names)
    idx = []
    for i in by:
        if isinstance(i, str):
            if i not in nms:
                raise ValueError(f"aggregate: there is no attribute {i!r}")
            i = nms.index(i)
        elif not 0 <= i < len(nms):
            raise ValueError(f"aggregate: there is no attribute number {i}")
        if int(i) not in idx:
            idx.append(int(i))

    d = _vect_values(x)
    keys = pd.DataFrame({k: d.iloc[:, j] for k, j in enumerate(idx)})
    group = keys.groupby(list(keys.columns), sort=True, dropna=False).ngroup().to_numpy()

    # terra can only use a single variable
    g = _set_vect_values(x, pd.DataFrame({"group": group.astype(int)}))
    out = messages(g.aggregate("group", bool(dissolve)), "aggregate")
    att = _aggregate_attributes(d, idx, group, out.nrow(), fun, count, na_rm)
    return _set_vect_values(out, att)
