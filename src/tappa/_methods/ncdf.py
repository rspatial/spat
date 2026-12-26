"""Write NetCDF files"""
from __future__ import annotations

import os
import re
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .metadata import _linear_units

_PREC = {"byte": ("u1", 255), "short": ("i2", -32768), "integer": ("i4", -2147483647),
         "float": ("f4", -1.175494e38), "double": ("f8", -1.7976931348623157e308)}


def _time_values(x: Any):
    """Time values and units, following the CF conventions if possible."""
    raw, step = np.array(x._ptr.time_raw, dtype=float), x._ptr.timestep
    if step == "seconds":
        return raw, "seconds since 1970-01-01 00:00:00"
    if step == "days":
        return raw / 86400, "days since 1970-01-01"
    if step == "months":
        return np.array(x.time, dtype=float), "months"
    if step == "yearmonths":
        p = pd.to_datetime(raw, unit="s")
        return np.array((p.year - 1970) * 12 + p.month - 1, dtype=float), "months since 1970-01-01"
    if step == "years":
        return np.array(x.time, dtype=float) - 1970, "years since 1970-01-01"
    return raw, "unknown"


def _atts(x: Any) -> Dict[str, str]:
    if isinstance(x, dict):
        return {str(k): str(v) for k, v in x.items()}
    x = [x] if isinstance(x, str) else x
    return dict(i.split("=", 1) for i in x if "=" in i)


def _write_levels(var: Any, x: Any) -> None:
    tabs = [t for t, f in zip(x.levels(), x.is_factor) if f and t is not None and len(t)]
    if not tabs:
        return
    tab = tabs[0]
    if any(len(t) != len(tab) or (t.to_numpy() != tab.to_numpy()).any() for t in tabs[1:]):
        warnings.warn("[write_cdf] the layers do not have the same categories; only those of the "
                      "first layer are used. Use split=True to store each layer separately",
                      stacklevel=4)
    if any(c is not None and c.shape[1] > 2 for c in x.cats()):
        warnings.warn("[write_cdf] only the active categories are written", stacklevel=4)
    labs = [str(i) for i in tab.iloc[:, 1]]
    tok = [re.sub(r"[^A-Za-z0-9_\-.+@]", "_", i) or "NA" for i in labs]
    seen: Dict[str, int] = {}
    for i, t in enumerate(tok):
        seen[t] = seen.get(t, 0) + 1
        if seen[t] > 1:
            tok[i] = f"{t}_{seen[t] - 1}"
    var.setncattr("flag_values", tab.iloc[:, 0].to_numpy().astype(var.dtype))
    var.setncattr("flag_meanings", " ".join(tok))
    if tok != labs:
        var.setncattr("terra_labels", "\x1f".join(labs))
    name = str(tab.columns[1])
    if name and name != "label":
        var.setncattr("terra_category", name)
    kind = tab.iloc[:, 1].dtype.kind
    if kind in "if":
        var.setncattr("terra_category_type", "integer" if kind == "i" else "numeric")


def _time_depth(x: Any):
    """Is depth the slowest dimension? Unique positions of time and depth."""
    tm, dv = np.array(x._ptr.time_raw), np.array(x.depth)
    nt, nd = len(np.unique(tm)), len(np.unique(dv))
    if nt * nd != x.nlyr:
        raise ValueError("[write_cdf] there must be a layer for each combination of time and depth")
    for depth_last in (True, False):
        shape = (nd, nt) if depth_last else (nt, nd)
        t, d = tm.reshape(shape), dv.reshape(shape)
        if not depth_last:
            t, d = t.T, d.T
        if (t == t[:1]).all() and (d == d[:, :1]).all():
            return depth_last, nt, nd
    raise ValueError("[write_cdf] the layers must be sorted by time and depth")


def _write(x, filename, overwrite, timename, atts, gridmap, prec, compression, missval, tags):
    import tappa as pt
    try:
        import netCDF4
    except ImportError as e:
        raise ImportError("write_cdf requires the 'netCDF4' package") from e

    filename = os.path.expanduser(str(filename).strip())
    if not filename:
        raise ValueError("[write_cdf] provide a filename")
    if os.path.splitext(filename)[1].lower() not in (".nc", ".cdf"):
        warnings.warn("[write_cdf] use file extension '.nc' or '.cdf'", stacklevel=3)
    if os.path.exists(filename) and not overwrite:
        raise FileExistsError(
            f"[write_cdf] file exists: {filename}. Use 'overwrite=True' to overwrite it")

    n, y = len(x), x[0]

    def rep(v):
        v = [v] if isinstance(v, str) or np.ndim(v) == 0 else list(v)
        return [v[i % len(v)] for i in range(n)]

    prec, timename = rep(prec), rep(timename)
    bad = [i for i in prec if i not in _PREC]
    if bad:
        raise ValueError(f"[write_cdf] prec must be one of: {', '.join(_PREC)}")
    miss = [_PREC[p][1] for p in prec] if missval is None else rep(missval)
    vars_ = [v if v else f"var_{i}" for i, v in enumerate(x.varnames)]
    for i, v in enumerate(vars_):
        k = 0
        while vars_[i] in vars_[:i]:
            k += 1
            vars_[i] = f"{v}_{k}"

    lonlat = y.is_lonlat or (y.crs == "" and bool(y._ptr.couldBeLonLat()))
    if lonlat:
        dims = [("longitude", "degrees_east", "X", "longitude", "longitude"),
                ("latitude", "degrees_north", "Y", "latitude", "latitude")]
    else:
        lu = _linear_units(y._ptr) if y.crs else float("nan")
        unit = {1.0: "meter", 1000.0: "km", 0.3048: "feet", 1609.344: "miles"}.get(lu, "unknown")
        dims = [("easting", unit, "X", "projection_x_coordinate", "x coordinate of projection"),
                ("northing", unit, "Y", "projection_y_coordinate", "y coordinate of projection")]

    with netCDF4.Dataset(filename, "w", format="NETCDF4") as nc:
        for (nm, unit, axis, std, long), v in zip(dims, (y.x_from_col(), y.y_from_row())):
            nc.createDimension(nm, len(v))
            d = nc.createVariable(nm, "f8", (nm,))
            d.setncatts({"units": unit, "long_name": long, "standard_name": std, "axis": axis})
            d[:] = v

        def add_dim(name, unit, values, att):
            """Add a dimension, or use one that is the same."""
            base, k = name, 0
            while name in nc.dimensions:
                if name in nc.variables and len(nc.dimensions[name]) == len(values) and \
                        np.array_equal(nc.variables[name][:], values):
                    return name
                k += 1
                name = f"{base}_{k}"
            nc.createDimension(name, len(values))
            d = nc.createVariable(name, "f8", (name,))
            d.setncatts({"units": unit, **att})
            if att.get("axis") == "T" and "since" in unit:
                d.calendar = "standard"
            d[:] = values
            return name

        opts = {} if compression is None else {"zlib": True, "complevel": int(compression)}
        for i in range(n):
            r = x[i]
            shape: List[int] = []
            extra: List[str] = []
            t_att = {"standard_name": "time", "long_name": "time", "axis": "T"}
            has_time, depth = r.has_time, r.depth
            if has_time and depth is not None:
                last, nt, nd = _time_depth(r)
                tv, tu = _time_values(r)
                tv = tv[:nt] if last else tv[::nd]
                dv = depth[::nt] if last else depth[:nd]
                dn = add_dim(r.depth_name or "depth", r.depth_unit or "unknown", dv, {"axis": "Z"})
                tn = add_dim(timename[i], tu, tv, t_att)
                extra, shape = ([dn, tn], [nd, nt]) if last else ([tn, dn], [nt, nd])
            elif has_time:
                tv, tu = _time_values(r)
                extra, shape = [add_dim(timename[i], tu, tv, t_att)], [r.nlyr]
            elif depth is not None:
                extra = [add_dim(r.depth_name or "depth", r.depth_unit or "unknown", depth,
                                 {"axis": "Z"})]
                shape = [r.nlyr]
            elif r.nlyr > 1:
                extra = [add_dim(f"Z{i + 1}", "unknown", np.arange(1.0, r.nlyr + 1), {"axis": "Z"})]
                shape = [r.nlyr]

            typ = _PREC[prec[i]][0]
            var = nc.createVariable(vars_[i], typ, (*extra, dims[1][0], dims[0][0]),
                                    fill_value=np.array(miss[i]).astype(typ), **opts)
            var.set_auto_mask(False)
            if x.units[i]:
                var.units = x.units[i]
            if x.longnames[i]:
                var.long_name = x.longnames[i]
            var.grid_mapping = "crs"
            b = r.blocks(n=8)
            for row, nr in zip(b["row"], b["nrows"]):
                v = r.read_values(int(row), int(nr))
                v = np.where(np.isnan(v), miss[i], v).T
                if typ[0] in "iu":
                    v = np.round(v)
                v = v.reshape(*shape, nr, r.ncol) if shape else v.reshape(nr, r.ncol)
                var[(..., slice(row, row + nr), slice(None))] = v.astype(typ)
            _write_levels(var, r)
            if tags:
                for _, t in r.metags().iterrows():
                    var.setncattr(t["name"], t["value"])

        g = nc.createVariable("crs", "i4", ())
        wkt = y.crs.replace("\n", "")
        if wkt:
            g.setncatts({"crs_wkt": wkt, "spatial_ref": wkt})
            prj = y.get_crs("proj4")
            if prj:
                g.proj4 = prj
        for k, v in _atts(gridmap).items():
            g.setncattr(k, v)
        e = y.extent
        g.geotransform = " ".join(repr(float(v)) for v in (e.xmin, y.xres, 0, e.ymax, 0, -y.yres))

        nc.Conventions = "CF-1.4"
        nc.created_by = f"Python packages netCDF4 and tappa (version {pt.__version__})"
        nc.created_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if tags:
            for k, v in x.metags().items():
                nc.setncattr(k, v)
        for k, v in _atts(atts).items():
            nc.setncattr(k, v)
    return pt.sds(filename) if n > 1 else pt.rast(filename)


def write_cdf_sds(
    self, filename: str, overwrite: bool = False, *, timename: str = "time",
    atts: Union[Dict[str, Any], Sequence[str]] = (),
    gridmap: Union[Dict[str, Any], Sequence[str]] = (),
    prec: Union[str, Sequence[str]] = "float", compression: Optional[int] = None,
    missval: Any = None, tags: bool = False,
) -> Any:
    """
    Write a NetCDF file, with a variable for each sub-dataset. The names, long
    names and units of the variables are the ``varnames``, ``longnames`` and
    ``units``. This requires the ``netCDF4`` package.

    Parameters
    ----------
    filename : str
    overwrite : bool
    timename : str
        The name of the "time" dimension.
    atts : dict, or list of "name=value"
        Attributes to write to the file.
    gridmap : dict, or list of "name=value"
        Attributes to add to the "crs" variable.
    prec : str or sequence of str
        The data type: "float", "double", "integer", "short", or "byte".
    compression : int, optional
        Compression level, between 1 (least) and 9 (most).
    missval : float, optional
        The number used for missing values.
    tags : bool
        Write the metadata tags to the file.

    Returns
    -------
    SpatRasterDataset, or SpatRaster if there is a single variable
    """
    return _write(self, filename, overwrite, timename, atts, gridmap, prec, compression, missval,
                  tags)


def write_cdf(
    self, filename: str, varname: Union[None, str, Sequence[str]] = None,
    longname: Union[None, str, Sequence[str]] = None, unit: Union[None, str, Sequence[str]] = None,
    split: bool = False, overwrite: bool = False, **kwargs: Any,
) -> Any:
    """
    Write a NetCDF file. This requires the ``netCDF4`` package.

    Parameters
    ----------
    filename : str
    varname : str, optional
        The name of the variable. The default is the variable name of the
        raster, or the name of the file.
    longname : str, optional
        The long name of the variable.
    unit : str, optional
        The unit of the values.
    split : bool
        Write each layer as a variable.
    overwrite : bool
    **kwargs
        Additional arguments: "timename", "atts", "gridmap", "prec",
        "compression", "missval" and "tags"; see
        :meth:`tappa.SpatRasterDataset.write_cdf`.

    Returns
    -------
    SpatRaster, or SpatRasterDataset if ``split=True``
    """
    import tappa as pt

    if split:
        s = pt.sds(list(self))
        s.varnames = self.names if varname is None else varname
        s.longnames = self.names if longname is None else longname
        s.units = self.units if unit is None else unit
        return write_cdf_sds(s, filename, overwrite, **kwargs)
    if varname is None:
        varname = self.varnames[0] or os.path.splitext(os.path.basename(filename))[0]
        longname = self.longnames[0] if longname is None and self.varnames[0] else longname
    s = pt.sds([self])
    s.varnames, s.longnames = varname, longname or ""
    s.units = self.units[0] if unit is None else unit
    return write_cdf_sds(s, filename, overwrite, **kwargs)
