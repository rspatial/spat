"""Zonal statistics"""
from __future__ import annotations

from typing import Any, Callable, List, Optional, Union

import numpy as np
import pandas as pd

from .._core._helpers import _get_spat_df
from ._util import messages, spatoptions, template, unique_names, write_blocks

_FUNS = ["max", "min", "mean", "sum", "notNA", "isNA"]
# also available in C++ for zones in a raster
_MORE_FUNS = ["median", "modal", "sd", "std", "prod"]


def _labels(z: Any, layer: int = 0) -> Optional[dict]:
    tab = z.levels()[layer]
    return None if tab is None else dict(zip(tab.iloc[:, 0], tab.iloc[:, 1]))


def _apply(fun: Union[str, Callable], v: "pd.DataFrame", by: List[str], na_rm: bool,
           nms: List[str]) -> "pd.DataFrame":
    """Aggregate with any function"""
    if isinstance(fun, str):
        f = {"sd": lambda i: i.std(ddof=1), "std": np.std, "modal": lambda i: float(
            pd.Series(i).mode(dropna=False).iloc[0]), "any": lambda i: float((i != 0).any()),
            "all": lambda i: float((i != 0).all()), "count": len, "notNA": lambda i: (~np.isnan(i)).sum(),
            "isNA": lambda i: np.isnan(i).sum(), "first": lambda i: i[0]}.get(fun)
        fun = getattr(np, fun, None) if f is None else f
        if fun is None:
            raise ValueError("[zonal] unknown function")

    def one(i):
        i = i.to_numpy(dtype=float)
        if na_rm:
            i = i[~np.isnan(i)]
        return fun(i) if len(i) else np.nan

    out = v.dropna(subset=by).groupby(by, sort=True)[nms].agg(one).reset_index()
    return out


def _zonal_raster(x, z, fun, na_rm, w, wide, as_raster, filename, overwrite):
    if as_raster and z.nlyr > 1 or z.nlyr > 2:
        combos = z.unique(as_raster=True)
        tab = combos.cats()[0].iloc[:, 2:]
        tab.columns = z.names
        out = _zonal_raster(x, combos.set_levels([None]), fun, na_rm, w, True, as_raster, filename,
                            overwrite)
        if as_raster:
            return out
        d = tab.iloc[out.iloc[:, 0].astype(int)].reset_index(drop=True)
        return pd.concat([d, out.iloc[:, 1:]], axis=1)

    group = z.nlyr == 2
    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    txt = {"nansum": "", "nanmean": ""}.get(txt, txt)
    nms = unique_names(x.names)
    if w is not None and txt != "mean":
        raise ValueError("[zonal] fun must be 'mean' when using weights")
    if (txt not in _FUNS + _MORE_FUNS) or (callable(fun) and txt not in ("max", "min", "mean", "sum")):
        v = pd.DataFrame(np.column_stack([z.values(), x.values()]))
        by = [f"z{i}" for i in range(z.nlyr)]
        v.columns = by + nms
        if w is not None:
            raise ValueError("[zonal] weights can only be used with a single layer of zones")
        out = _apply(fun, v, by, na_rm, nms)
    else:
        z1, g = z._ptr, template(x, 1)._ptr
        if group:
            if w is not None:
                raise ValueError("[zonal] weights can only be used with a single layer of zones")
            z1, g = z[[0]]._ptr, z[[1]]._ptr
        if w is not None:
            d = x._ptr.zonal_weighted(z1, w._ptr, bool(na_rm), spatoptions())
        else:
            d = x._ptr.zonal(z1, g, txt, bool(na_rm), spatoptions())
        out = _get_spat_df(messages(d, "zonal"))
        if group:
            out = out.pivot(index=["zone", "group"], columns="layer", values="value").reset_index()
            out.columns = ["z0", "z1"] + nms
        else:
            out = out.iloc[:, [0] + list(range(out.shape[1] - x.nlyr, out.shape[1]))]
            out.columns = ["z0"] + nms

    if as_raster:
        ids, vals = out.iloc[:, 0].to_numpy(dtype=float), out.iloc[:, 1:].to_numpy(dtype=float)
        vals = np.vstack([vals, np.full(vals.shape[1], np.nan)])

        def values(row, nr):
            k = z.read_values(row, nr)[:, 0]
            i = np.clip(np.searchsorted(ids, k), 0, len(ids) - 1)
            return vals[np.where(ids[i] == k, i, len(ids))]

        return write_blocks(template(x, x.nlyr, x.names), values, filename, overwrite)

    for i in range(z.nlyr):
        look = _labels(z, i)
        if look is not None:
            out[f"z{i}"] = out[f"z{i}"].map(look)
    zn = unique_names(z.names)
    if group:
        if not wide:
            out = out.melt(id_vars=["z0", "z1"], var_name="layer", value_name="value")
            out["layer"] = out["layer"].map({k: i for i, k in enumerate(nms)})
            return out.rename(columns={"z0": zn[0], "z1": zn[1]})
        d = out.pivot(index="z0", columns="z1", values=nms)
        d.columns = [str(b) if len(nms) == 1 and isinstance(b, str) else f"{a}.{b}"
                     if not isinstance(b, float) else f"{a}.{b:g}" for a, b in d.columns]
        return d.reset_index().rename(columns={"z0": zn[0]})
    if not wide:
        out = out.melt(id_vars="z0", var_name="layer", value_name="value")
        out["layer"] = out["layer"].map({k: i for i, k in enumerate(nms)})
        out = out[["layer", "z0", "value"]]
    return out.rename(columns={"z0": zn[0]})


def _zonal_poly(x, z, fun, na_rm, w, weights, exact, touches, small, as_raster, as_polygons, wide,
                filename, overwrite):
    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    opt = spatoptions()
    flags = (bool(weights), bool(exact), bool(touches), bool(small), bool(na_rm), opt)
    if txt == "table":
        if w is not None:
            raise ValueError("[zonal] cannot use w if fun='table'")
        v = x._ptr.zonal_poly_table(z._ptr, *flags)
        messages(x._ptr, "zonal")
        d = []
        for i, k in enumerate(v):
            k = np.asarray(k, dtype=float).reshape(-1, 2, order="F")
            d.append(pd.DataFrame({"zone": i, "value": k[:, 0], "count": k[:, 1]}))
        d = pd.concat(d, ignore_index=True)
        look = _labels(x)
        if look is not None:
            d["value"] = d["value"].map(look)
        if not (wide or as_polygons):
            return d
        out = d.dropna(subset=["value"]).pivot(index="zone", columns="value", values="count")
        out = out.reindex(range(z.nrow)).fillna(0.0)
        out.columns = [f"{i:g}" if isinstance(i, float) else str(i) for i in out.columns]
        out = out.reset_index()
    else:
        if callable(fun) and txt not in _FUNS:
            raise ValueError("[zonal] this function is not supported with polygons; use extract")
        if w is not None:
            if txt != "mean":
                raise ValueError("[zonal] fun must be 'mean' when using weights")
            d = x._ptr.zonal_poly_weighted(z._ptr, w._ptr, *flags)
        else:
            d = x._ptr.zonal_poly(z._ptr, txt, *flags)
        out = _get_spat_df(messages(d, "zonal"))
        if out.shape[1] == x.nlyr:
            out.columns = unique_names(x.names)
    if as_polygons:
        d = pd.concat([z.values(), out], axis=1)
        d.columns = [*z.names, *(f"{n}.z" if n in z.names else n for n in out.columns)]
        return z.set_values(d)
    if as_raster:
        z = z.set_values(pd.DataFrame({"id": range(z.nrow)}))
        zr, vals = z.rasterize(template(x, 1), "id"), out.to_numpy(dtype=float)
        vals = np.vstack([vals, np.full(vals.shape[1], np.nan)])

        def values(row, nr):
            k = zr.read_values(row, nr)[:, 0]
            return vals[np.where(np.isnan(k), len(vals) - 1, k).astype(int)]

        return write_blocks(template(x, vals.shape[1], list(out.columns)), values, filename,
                            overwrite)
    return out


def zonal(
    self, z: Any, fun: Union[str, Callable] = "mean", *, na_rm: bool = False, w: Any = None,
    weights: bool = False, exact: bool = False, touches: bool = False, small: bool = True,
    as_raster: bool = False, as_polygons: bool = False, wide: bool = True, filename: str = "",
    overwrite: bool = False,
) -> Any:
    """
    Compute zonal statistics: summarize the values for each zone.

    Parameters
    ----------
    z : SpatRaster or SpatVector
        The zones: a raster (with the same geometry), or polygons. If a raster
        has two layers, the values are grouped by both. If it has more layers,
        each unique combination of values is a zone.
    fun : str or callable
        "mean", "sum", "min", "max", "isNA" or "notNA" are fast. For a raster it
        can also be another function name such as "median" or "sd", or a
        function that gets an array with the values of a zone. For polygons it
        can also be "table", to count the cells with each value.
    na_rm : bool
        Ignore missing values.
    w : SpatRaster, optional
        Weights, for ``fun="mean"``.
    weights : bool
        Use the approximate fraction of each cell that is covered. This, and the
        next three arguments are only for polygons.
    exact : bool
        Use the exact fraction of each cell that is covered.
    touches : bool
        Use all cells that are touched by a polygon, and not only those with
        their center in it.
    small : bool
        Include a value for polygons that do not cover the center of a cell.
    as_raster : bool
        Return a SpatRaster with the value of the zone of each cell.
    as_polygons : bool
        Return a SpatVector: the polygons with the values added to the
        attributes.
    wide : bool
        Return a column for each layer (or second group), or a "long" table.
    filename : str
        Only if ``as_raster=True``.
    overwrite : bool

    Returns
    -------
    pandas.DataFrame, SpatRaster, or SpatVector
    """
    from ..vector import SpatVector
    if isinstance(z, SpatVector):
        return _zonal_poly(self, z, fun, na_rm, w, weights, exact, touches, small, as_raster,
                           as_polygons, wide, filename, overwrite)
    self.compare_geom(z, crs=False)
    return _zonal_raster(self, z, fun, na_rm, w, wide, as_raster, filename, overwrite)


def zonal_vector(
    self, z: Any, fun: Union[str, Callable] = "mean", *, na_rm: bool = False,
    weighted: bool = False, as_polygons: bool = False,
) -> Any:
    """
    Summarize the numeric attributes of the geometries by polygon.

    Parameters
    ----------
    z : SpatVector
        The zones: polygons.
    fun : str or callable
        The name of a function, or a function that gets an array with values.
    na_rm : bool
        Ignore missing values.
    weighted : bool
        For lines and polygons: compute the mean weighted by the length or area
        inside each zone.
    as_polygons : bool
        Return the polygons with the values added to the attributes.

    Returns
    -------
    pandas.DataFrame or SpatVector
        In a DataFrame, "zone" has the (0-based) number of the polygon.
    """
    if not z.is_polygons:
        raise ValueError("[zonal] z must have polygons")
    d = self.values()
    d = d[[c for c in d.columns if d[c].dtype.kind in "biuf"]].astype(float)
    nms = list(d.columns)
    if not nms:
        raise ValueError("[zonal] there are no numeric attributes")
    zone = pd.DataFrame({"zone": range(z.nrow)})
    if self.is_points:
        rel = np.asarray(self.relate(z, "intersects"), dtype=bool)
        d["zone"] = np.where(rel.any(axis=1), rel.argmax(axis=1), np.nan)
    else:
        i = z.set_values(zone).intersect(self.set_values(d))
        if i.nrow == 0:
            raise ValueError("[zonal] the objects do not overlap")
        d = i.values()[["zone"] + nms].astype(float)
        if weighted:
            size = np.asarray(i.perim() if i.is_lines else i.expanse(), dtype=float)
    if weighted and not self.is_points:
        out = []
        for k, g in d.groupby("zone"):
            s = size[g.index]
            out.append([k] + [float((g[c] * s).sum(skipna=False) / s.sum()) for c in nms])
        out = pd.DataFrame(out, columns=["zone"] + nms)
    else:
        out = _apply(fun, d, ["zone"], na_rm, nms)
    out["zone"] = out["zone"].astype(int)
    if as_polygons:
        old = z.values()
        old = pd.DataFrame(index=range(z.nrow)) if old is None else old
        new = out.set_index("zone").reindex(range(z.nrow))
        d = pd.concat([old, new], axis=1)
        d.columns = [*old.columns, *(f"{n}.z" if n in old.columns else n for n in new.columns)]
        return z.set_values(d)
    return out
