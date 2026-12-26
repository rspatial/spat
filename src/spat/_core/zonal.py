"""
zonal.py — zonal statistics.
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

from .._terra import SpatRaster, SpatOptions
from ._helpers import messages

if TYPE_CHECKING:
    import pandas as pd



def _opt() -> SpatOptions:
    return SpatOptions()


# ---------------------------------------------------------------------------
# expanse — area covered by non-NA cells (R terra::expanse for SpatRaster)
# ---------------------------------------------------------------------------

def _replace_with_label(r: SpatRaster, df: "pd.DataFrame", col: str) -> "pd.DataFrame":
    """Replace numeric codes in ``df[col]`` with the category labels of *r* (R ``replace_with_label``)."""
    from .levels import is_factor, cats, active_cat

    ff = is_factor(r)
    if not any(ff):
        return df

    cgs = cats(r)
    df = df.copy()
    nl = len(ff)
    for f in range(nl):
        if not ff[f]:
            continue
        cg = cgs[f]
        if cg is None or len(cg.columns) < 2:
            continue
        if nl == 1:
            rows = df.index
        else:
            rows = df.index[df["layer"] == f]
        if len(rows) == 0:
            continue
        act = active_cat(r, f)
        code_col = cg.columns[0]
        lab_col = cg.columns[min(act, len(cg.columns) - 1)]
        mapping = dict(zip(cg[code_col].astype(float), cg[lab_col]))
        df[col] = df[col].astype(object)
        df.loc[rows, col] = [
            mapping.get(float(v), v) for v in df.loc[rows, col]
        ]
    return df


def expanse(
    x: SpatRaster,
    unit: str = "m",
    transform: bool = True,
    by_value: bool = False,
    zones: Optional[SpatRaster] = None,
    wide: bool = False,
    usenames: bool = False,
) -> "pd.DataFrame":
    """
    Compute the area covered by the non-NA cells of a :class:`SpatRaster`.

    Mirrors R ``terra::expanse`` for ``SpatRaster``.

    Parameters
    ----------
    x : SpatRaster
    unit : str
        ``"m"`` (square metres, default), ``"km"`` or ``"ha"``.
    transform : bool
        For planar CRSs, transform to lon/lat for accurate areas.
        Ignored (always geodesic) for lon/lat rasters.
    by_value : bool
        Report the area for each unique cell value separately.
    zones : SpatRaster, optional
        Zones raster with the same geometry as *x*; areas are reported per zone.
    wide : bool
        Reshape to wide format (one column per value or zone).
    usenames : bool
        Use layer names instead of (0-based) layer numbers in ``layer``.

    Returns
    -------
    pandas.DataFrame
        Long format columns: ``layer``, ``area``; plus ``value`` if *by_value*
        and ``zone`` if *zones* is given.
    """
    import numpy as np
    import pandas as pd

    opt = _opt()

    if zones is not None:
        if not isinstance(zones, SpatRaster):
            raise TypeError("[expanse] zones must be a SpatRaster")
        from .values import compare_geom
        compare_geom(x, zones, lyrs=False, crs=False, ext=True, rowcol=True)

        raw = x.sum_area_group(zones, unit, bool(transform), bool(by_value), opt)
        messages(x, "expanse")
        chunks = [
            np.asarray(vec, dtype=float).reshape(-1, 4)
            for vec in raw if len(vec)
        ]
        arr = np.vstack(chunks) if chunks else np.empty((0, 4))
        df = pd.DataFrame(arr, columns=["layer", "value", "zone", "area"])
        df["layer"] = df["layer"].astype(int)
        if by_value:
            df = _replace_with_label(x, df, "value")
            df = _replace_with_label(zones, df, "zone")
        else:
            df = _replace_with_label(zones, df, "zone")
            df = df.drop(columns="value")
        if wide and len(df) > 0:
            if by_value:
                df = df.pivot(index=["layer", "zone"], columns="value", values="area").fillna(0)
            else:
                df = df.pivot(index="layer", columns="zone", values="area").fillna(0)
            df.columns.name = None
            df = df.reset_index()
    else:
        raw = x.sum_area(unit, bool(transform), bool(by_value), opt)
        messages(x, "expanse")
        if by_value:
            recs = []
            for lyr, vec in enumerate(raw):
                arr = np.asarray(vec, dtype=float).reshape(-1, 2)
                for v, a in arr:
                    recs.append((lyr, v, a))
            df = pd.DataFrame(recs, columns=["layer", "value", "area"])
            df["layer"] = df["layer"].astype(int)
            df = _replace_with_label(x, df, "value")
            if wide and len(df) > 0:
                df = df.pivot(index="layer", columns="value", values="area").fillna(0)
                df.columns.name = None
                df = df.reset_index()
        else:
            v = list(raw[0]) if len(raw) else []
            df = pd.DataFrame({
                "layer": np.arange(len(v)),
                "area": np.asarray(v, dtype=float),
            })

    if usenames:
        from .names import _cpp_layer_names
        nms = _cpp_layer_names(x)
        df = df.copy()
        df["layer"] = [nms[int(i)] for i in df["layer"]]
    return df
