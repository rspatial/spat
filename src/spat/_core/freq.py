"""
freq — frequency table of raster values (R ``terra::freq`` for ``SpatRaster``).
"""
from __future__ import annotations

import warnings
from typing import Any, List, Optional, TYPE_CHECKING

import numpy as np

from .._terra import SpatOptions, SpatRaster, SpatVector
from ._helpers import messages
from .levels import active_cat, cats, is_factor

if TYPE_CHECKING:
    import pandas as pd


def _freq_apply_factor_labels(x: SpatRaster, df: "pd.DataFrame") -> "pd.DataFrame":
    """Replace coded ``value`` with category labels for factor layers (R ``cats`` loop)."""
    ff = is_factor(x)
    if not any(ff):
        return df
    out = df.copy()
    out["value"] = out["value"].astype(object)
    cgs = cats(x)
    for f in range(x.nlyr()):
        if not ff[f]:
            continue
        cg = cgs[f]
        if cg is None or len(cg.columns) < 2:
            continue
        mask = out["layer"] == f
        if not mask.any():
            continue
        ac = active_cat(x, f)
        code_col = cg.columns[0]
        lab_col = cg.columns[min(ac, len(cg.columns) - 1)]
        for idx in out.loc[mask].index:
            v = out.at[idx, "value"]
            row = cg[cg[code_col] == v]
            if len(row) == 0 and isinstance(v, (int, float, np.floating)):
                fv = float(v)
                if np.isnan(fv):
                    row = cg[np.isnan(cg[code_col].astype(float))]
                else:
                    row = cg[np.isclose(cg[code_col].astype(float), fv)]
            if len(row):
                out.at[idx, "value"] = row[lab_col].iloc[0]
    return out


def _freq_cpp_to_dataframe(
    x: SpatRaster,
    raw: List[List[float]],
    *,
    bylayer: bool,
) -> "pd.DataFrame":
    """Turn C++ ``freq()`` output into a long data frame."""
    import pandas as pd

    rows: List[tuple] = []

    if bylayer:
        for lyr in range(len(raw)):
            vec = raw[lyr]
            if not vec:
                continue
            arr = np.asarray(vec, dtype=float)
            if arr.size == 0 or np.all(np.isnan(arr)):
                continue
            n = len(arr) // 2
            vals = arr[:n]
            cnts = arr[n:]
            for v, c in zip(vals, cnts):
                rows.append((lyr, float(v), float(c)))
    else:
        vec = raw[0] if raw else []
        arr = np.asarray(vec, dtype=float) if len(vec) else np.array([])
        if arr.size:
            n = len(arr) // 2
            vals = arr[:n]
            cnts = arr[n:]
            for v, c in zip(vals, cnts):
                rows.append((float(v), float(c)))

    if not rows:
        if bylayer:
            return pd.DataFrame(columns=["layer", "value", "count"])
        return pd.DataFrame(columns=["value", "count"])

    if bylayer:
        return pd.DataFrame(rows, columns=["layer", "value", "count"])
    return pd.DataFrame(rows, columns=["value", "count"])


def _count_zones(x: SpatRaster, z: SpatRaster, digits: Optional[int], value: Any,
                 bylayer: bool) -> dict:
    """{(layer, zone, value): count}, block by block"""
    out: dict = {}
    nr, nc, nl = x.nrow(), x.ncol(), x.nlyr()
    step = max(1, 2 ** 23 // (nc * nl))
    x.readStart()
    z.readStart()
    try:
        messages(x, "freq")
        messages(z, "freq")
        for row in range(0, nr, step):
            n = min(step, nr - row)
            zv = np.array(z.readValues(row, n, 0, nc), dtype=float)[:n * nc]
            v = np.array(x.readValues(row, n, 0, nc), dtype=float).reshape(nl, -1)
            messages(x, "freq")
            messages(z, "freq")
            use = ~np.isnan(zv)
            zu, zi = np.unique(zv[use], return_inverse=True)
            for lyr in range(nl):
                a = v[lyr, use]
                if digits is not None:  # as in C++, 0.5 is rounded to 1
                    f = 10.0 ** digits
                    a = np.copysign(np.floor(np.abs(a) * f + 0.5) / f, a) + 0.0
                key = lyr if bylayer else 0
                if value is None:
                    ok = ~np.isnan(a)
                    u, ui = np.unique(a[ok], return_inverse=True)
                    k, cnt = np.unique(zi[ok] * max(1, len(u)) + ui, return_counts=True)
                    for i, c in zip(k, cnt):
                        i = (key, float(zu[i // len(u)]), float(u[i % len(u)]))
                        out[i] = out.get(i, 0) + int(c)
                else:
                    same = np.isnan(a) if np.isnan(value) else a == value
                    cnt = np.bincount(zi[same], minlength=len(zu))
                    for i, c in zip(zu, cnt):
                        k = (key, float(i), value)
                        out[k] = out.get(k, 0) + int(c)
    finally:
        x.readStop()
        z.readStop()
    return out


def _freq_zones(x, zones, digits, value, bylayer, usenames, wide, touches) -> "pd.DataFrame":
    import pandas as pd
    from .names import _cpp_layer_names

    label = None
    if isinstance(value, str):
        if not any(is_factor(x)):
            raise ValueError("a character value is only meaningful for categorical rasters")
        label, value = value, None
    elif value is not None:
        value = float(value)
        if digits is not None and not np.isnan(value):
            f = 10.0 ** int(digits)
            value = float(np.copysign(np.floor(abs(value) * f + 0.5) / f, value) + 0.0)

    if isinstance(zones, SpatRaster):
        if not zones.hasValues:
            raise ValueError("freq: zones has no cell values")
        opt = SpatOptions()
        if zones.nlyr() > 1:
            zones = messages(zones.subset([0], opt), "freq")
        # use a copy, because an error message would stay with the object
        g = x.geometry(1, False, False, False, False)
        if not g.compareGeom(zones, False, False, 0.1, False, True, True, False):
            raise ValueError(f"freq: x and zones do not match: {g.getError()}")
        counts = _count_zones(x, zones, digits, value, bylayer)
    elif isinstance(zones, SpatVector):
        from .generics import crop
        from .rasterize import rasterize
        counts = {}
        e = x.extent.vector
        for i in range(zones.nrow()):
            p = zones.subset_rows([i])
            b = p.extent().vector
            if not (b[0] < e[1] and b[1] > e[0] and b[2] < e[3] and b[3] > e[2]):
                continue
            r = crop(x, p, snap="out")
            z = rasterize(p, r.geometry(1, False, False, False, False), float(i), touches=touches)
            for k, c in _count_zones(r, z, digits, value, bylayer).items():
                counts[k] = c
    else:
        raise TypeError("freq: zones must be a SpatRaster or a SpatVector")

    nan = value is not None and np.isnan(value)
    keys = sorted(counts, key=(lambda k: k[:2]) if nan else None)
    df = pd.DataFrame({
        "layer": pd.Series([k[0] for k in keys], dtype=int),
        "value": pd.Series([k[2] for k in keys], dtype=float),
        "count": pd.Series([counts[k] for k in keys], dtype=int),
        "zone": pd.Series([k[1] for k in keys], dtype=float),
    })
    if isinstance(zones, SpatVector):
        df["zone"] = df["zone"].astype(int)
    elif any(is_factor(zones)):
        from .levels import levels
        lev = levels(zones)[0]
        df["zone"] = df["zone"].map(dict(zip(lev.iloc[:, 0], lev.iloc[:, 1])))
    if any(is_factor(x)) and (bylayer or x.nlyr() == 1) and not nan and len(df) > 0:
        df["value"] = df["value"].astype(object)
        df = _freq_apply_factor_labels(x, df)
    if label is not None:
        df = df[df["value"].astype(str) == label].reset_index(drop=True)
    index = ["layer", "zone"] if bylayer else ["zone"]
    if bylayer:
        if usenames:
            nms = _cpp_layer_names(x)
            df["layer"] = [nms[i] for i in df["layer"]]
    else:
        df = df.drop(columns="layer")
    if wide and len(df) > 0:
        if nan:
            df["value"] = "NA"
        # keep the order of the layers and zones
        rows = df[index].drop_duplicates()
        df = df.pivot(index=index, columns="value", values="count").fillna(0).astype(int)
        df = df.loc[[tuple(i) if len(index) > 1 else i[0] for i in rows.to_numpy()]]
        df.columns.name = None
        df = df.reset_index()
    return df


def freq(
    x: SpatRaster,
    digits: Optional[int] = 0,
    value: Any = None,
    bylayer: bool = True,
    usenames: bool = False,
    zones: Any = None,
    wide: bool = False,
    touches: bool = False,
) -> Any:
    """
    Frequency table of cell values in a :class:`SpatRaster`.

    Mirrors R ``terra::freq`` for ``SpatRaster``.

    Parameters
    ----------
    x : SpatRaster
    digits : int or None
        ``None`` = no rounding (R ``digits=NA``).  An ``int`` (default ``0``)
        turns on rounding with that many decimal places.
    value : scalar, optional
        If set, return only the total count of this value across cells
        (per layer if ``bylayer``).  Use ``float('nan')`` to count NAs.
    bylayer : bool
        If True, include a ``layer`` column with **0-based** layer indices.
    usenames : bool
        Replace layer indices with layer names.
    zones : SpatRaster or SpatVector, optional
        Compute the frequencies for each zone. This adds column ``zone`` with
        the values of the (first layer of the) SpatRaster, or the 0-based number
        of the geometry of the SpatVector.
    wide : bool
        Reshape counts to wide format (one column per distinct value).
    touches : bool
        If *zones* is a SpatVector: use all cells that are touched by a polygon,
        not only those with their center inside it.

    Returns
    -------
    pandas.DataFrame
    """
    import pandas as pd

    if not x.hasValues:
        warnings.warn("SpatRaster x has no cell values", UserWarning, stacklevel=2)
        return pd.DataFrame(columns=["layer", "value", "count"])

    if zones is not None:
        return _freq_zones(x, zones, digits, value, bylayer, usenames, wide, touches)

    opt = SpatOptions()
    from .names import _cpp_layer_names
    nms = _cpp_layer_names(x)

    # --- count a single value -------------------------------------------------
    if value is not None:
        if isinstance(value, str):
            ff = is_factor(x)
            if not any(ff):
                raise ValueError(
                    "a character value is only meaningful for categorical rasters"
                )
            fidx = next(i for i, b in enumerate(ff) if b)
            sub = messages(x.subset([fidx], opt), "subset")
            df0 = freq(sub, digits=digits, value=None, bylayer=True, usenames=False)
            df0 = df0[df0["layer"] == 0].copy()
            out = df0[df0["value"].astype(str) == value]
            if usenames:
                out = out.copy()
                out["layer"] = nms[fidx]
            return out.reset_index(drop=True)

        use_round = digits is not None
        d = 0 if digits is None else int(digits)
        vfloat = float(value)
        cnts = x.count(vfloat, bylayer, use_round, d, opt)
        cnts = [int(c) for c in cnts]
        if np.isnan(vfloat):
            v_out = float("nan")
        elif use_round:
            v_out = float(round(vfloat, d)) if d > 0 else float(round(vfloat))
        else:
            v_out = vfloat

        if bylayer:
            df = pd.DataFrame(
                {
                    "layer": np.arange(0, x.nlyr()),
                    "value": v_out,
                    "count": cnts,
                }
            )
        else:
            df = pd.DataFrame({"value": [v_out], "count": [int(sum(cnts))]})
        if usenames and bylayer:
            df = df.copy()
            df["layer"] = [nms[int(i)] for i in df["layer"]]
        return df

    # --- full table -----------------------------------------------------------
    use_round = digits is not None
    d = 0 if digits is None else int(digits)
    raw = x.freq(bylayer, use_round, d, opt)

    df = _freq_cpp_to_dataframe(x, raw, bylayer=bylayer)

    if bylayer and len(df) > 0:
        df = _freq_apply_factor_labels(x, df)
    elif (not bylayer) and len(df) > 0 and any(is_factor(x)):
        # Pooled counts: cannot map per-layer category codes; leave numeric.
        pass

    if usenames and bylayer and len(df) > 0:
        df = df.copy()
        df["layer"] = df["layer"].astype(int).map(lambda i: nms[i])

    if wide and len(df) > 0:
        df = df.copy()
        df["count"] = df["count"].fillna(0)
        if bylayer:
            pv = df.pivot(index="layer", columns="value", values="count").fillna(0)
            pv.columns.name = None
            return pv.reset_index()
        # a single row
        return pd.DataFrame([df["count"].tolist()], columns=df["value"].tolist())

    df = df[df["count"].notna()]
    return df.reset_index(drop=True)
