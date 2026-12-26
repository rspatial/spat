"""Create SpatRasters — parallel to R ``terra::rast()``."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

from ._helpers import character_crs, messages
from .._terra import SpatExtent, SpatOptions, SpatRaster, SpatVector

def _is_matrix_like(x: Any) -> bool:
    """True if *x* is a 2-D array or nested sequence (R ``rast(matrix)``)."""
    if isinstance(x, (str, bytes, SpatRaster, SpatVector, SpatExtent)):
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    if isinstance(x, np.ndarray):
        return x.ndim == 2 and x.size > 0
    if isinstance(x, (list, tuple)) and len(x) > 0:
        try:
            arr = np.asarray(x)
            return arr.ndim == 2 and arr.size > 0
        except (ValueError, TypeError):
            return False
    return False


def _rast_from_matrix(
    x: Any,
    *,
    crs: Optional[str] = None,
    extent: Any = None,
) -> SpatRaster:
    """Build a SpatRaster from a 2-D matrix (R ``rast(matrix)``)."""
    import numpy as np

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise TypeError("rast: matrix must be a non-empty 2-dimensional array")
    nrows, ncols = int(arr.shape[0]), int(arr.shape[1])
    if extent is not None:
        if hasattr(extent, "vector"):
            e = extent.vector
        else:
            e = list(extent)
        xmin, xmax, ymin, ymax = (
            float(e[0]), float(e[1]), float(e[2]), float(e[3])
        )
    else:
        xmin, xmax, ymin, ymax = 0.0, float(ncols), 0.0, float(nrows)
    return rast(
        None,
        nrows=nrows,
        ncols=ncols,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        crs=crs,
        extent=None,
        vals=arr.ravel(order="C"),  # cell values are row-major
    )


def _rast_from_file(
    path: str,
    *,
    subds: Optional[Union[int, str]] = None,
    drivers: Optional[List[str]] = None,
    opts: Optional[List[str]] = None,
    noflip: bool = False,
    guess_crs: bool = True,
    domains: Optional[List[str]] = None,
    md: Optional[bool] = None,
    lyrs: Any = None,
    win: Any = None,
    snap: str = "near",
    raw: bool = False,
    dims: Optional[List[int]] = None,
) -> SpatRaster:
    """Single-file raster using the C++ constructor (see R ``rast(character)``)."""
    f = [path]
    if drivers is None:
        drivers = []
    if opts is None:
        opts = []
    if domains is None:
        domains = [""]

    if raw:
        opts = [*([opts] if isinstance(opts, str) else opts), "so=false"]
    drivers, opts, domains = ([i] if isinstance(i, str) else list(i) for i in (drivers, opts, domains))

    if md is None:
        md_int = 2
    else:
        md_int = int(md)

    if isinstance(subds, str):
        subds_idx = -1
        subname: List[str] = [subds]
    elif subds is None:
        subds_idx = -1
        subname = []
    else:
        subds_idx = int(subds)
        if subds_idx < 0:
            raise ValueError("rast: subds must be a name or a number >= 0")
        subname = []

    r = SpatRaster(
        f,
        [subds_idx],
        subname,
        0,
        drivers,
        opts,
        [int(i) for i in dims or []],
        noflip,
        guess_crs,
        domains,
        md_int,
    )
    messages(r, "rast")
    if lyrs is not None:
        from .subset import _subset_rast
        r = _subset_rast(r, [lyrs] if isinstance(lyrs, (int, str)) else list(lyrs))
    if win is not None:
        from .extent import ext
        from .generics import ext_align
        r = messages(r, "rast")
        r.setWindow(ext_align(ext(win), r, snap))
        messages(r, "rast")
    return r


def rast(
    x: Any = None,
    *,
    subds: Optional[Union[int, str]] = None,
    nrows: Optional[int] = None,
    ncols: Optional[int] = None,
    nlyrs: Optional[int] = None,
    xmin: Optional[float] = None,
    xmax: Optional[float] = None,
    ymin: Optional[float] = None,
    ymax: Optional[float] = None,
    crs: Optional[str] = None,
    extent: Any = None,
    resolution: Optional[Union[float, Sequence[float]]] = None,
    vals: Any = None,
    names: Optional[Union[str, Sequence[str]]] = None,
    md: Optional[bool] = None,
    lyrs: Any = None,
    win: Any = None,
    snap: str = "near",
    drivers: Optional[List[str]] = None,
    opts: Optional[List[str]] = None,
    raw: bool = False,
    noflip: bool = False,
    guess_crs: bool = True,
    domains: Optional[List[str]] = None,
    dims: Optional[List[int]] = None,
    **kwargs: Any,
) -> SpatRaster:
    """
    Create a :class:`SpatRaster`, like R ``terra::rast()``.

    **From dimensions** (no positional *x*): same defaults as R ``rast()``: a
    global lon/lat grid with 180 rows (*nrows*) and 360 columns (*ncols*); that is,
    *xmin* = -180, *xmax* = 180, *ymin* = -90, and *ymax* = 90.

    **From a file path** (``x`` is ``str``): open with GDAL.  Use *subds* to
    select a subdataset by 0-based index or name (e.g. ``subds='t2m'``).
    Set *md* to ``True`` or ``False`` to control multidimensional handling
    for NetCDF files (``None`` lets terra decide). Other arguments for files are
    *lyrs* (the layers to use: 0-based numbers, or names), *win* (an extent to
    set as window, aligned as specified with *snap*), *drivers* (the GDAL drivers
    to consider), *opts* (GDAL open options), *raw* (ignore scale and offset),
    *noflip* (do not flip a raster that seems to be upside down), *guess_crs*,
    *domains* (metadata domains to read), and *dims* (the order of the dimensions
    of multidimensional data).

    **From a list of paths** (``x`` is a list of ``str``): combine sources.

    **From a list of SpatRasters** (or a mix of paths and SpatRasters):
    stack the inputs into a single multi-source SpatRaster, mirroring
    R ``c(r1, r2, r3)``. All inputs must share the same geometry.

    **From** :class:`SpatRaster`: an empty raster with the same geometry. It
    has the same number of layers, unless *nlyrs* is used. You can also change
    the geometry with *extent* (or *xmin*, *xmax*, *ymin*, *ymax*), *nrows*, *ncols*,
    *resolution* and *crs*. Use *vals* and *names* to set the values and names. Use ``r.copy()`` to make a copy.

    **From** :class:`SpatExtent`: use extent as bounding box for a new empty raster.

    **From** :class:`SpatVector`: use ``x.extent()`` (and ``crs(x)`` if ``crs`` is
    omitted), like R ``rast(SpatVector, ...)``.

    **From a 2-D matrix** (``numpy.ndarray`` or nested sequence): like R
    ``rast(matrix)`` with extent ``0, ncol, 0, nrow`` unless *extent* is set.

    ``ncol`` / ``nrow`` are accepted as aliases for ``ncols`` / ``nrows``.
    """
    if "ncol" in kwargs:
        ncols = kwargs.pop("ncol")
    if "nrow" in kwargs:
        nrows = kwargs.pop("nrow")
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"rast: unexpected keyword argument(s): {unknown}")

    file_args = dict(subds=subds, md=md, lyrs=lyrs, win=win, snap=snap, drivers=drivers, opts=opts,
                     raw=raw, noflip=noflip, guess_crs=guess_crs, domains=domains, dims=dims)

    # --- SpatRaster: a template ---
    if isinstance(x, SpatRaster):
        nl = x.nlyr() if nlyrs is None else int(round(nlyrs))
        if nl < 1:
            raise ValueError("rast: nrows, ncols, nlyrs must be >= 1")
        r = messages(x.geometry(nl, False, True, False, False), "rast")
        if nl != x.nlyr():
            r.names = ["lyr.1"] if nl == 1 else [f"lyr.{i + 1}" for i in range(nl)]
        if extent is not None:
            from .extent import ext
            e = ext(extent).vector
        else:
            e = r.extent.vector
        e = [float(b if a is None else a) for a, b in zip((xmin, xmax, ymin, ymax), e)]
        if e[0] >= e[1] or e[2] >= e[3]:
            raise ValueError("rast: invalid extent")
        if nrows is not None or ncols is not None:
            if resolution is not None:
                raise ValueError("rast: use either nrows and ncols, or resolution")
            nrc = [int(round(b if a is None else a)) for a, b in
                   ((nrows, x.nrow()), (ncols, x.ncol()))]
            if min(nrc) < 1:
                raise ValueError("rast: nrows, ncols, nlyrs must be >= 1")
            g = messages(SpatRaster([*nrc, nl], e, r.get_crs("wkt")), "rast")
            g.names = list(r.names)
            r = g
        elif e != list(r.extent.vector):
            r.extent = SpatExtent(*e)
        if crs is not None:
            r.set_crs(character_crs(crs, "rast"))
        if resolution is not None:
            v = [resolution] * 2 if isinstance(resolution, (int, float)) else list(resolution)
            r = messages(r.set_resolution(float(v[0]), float(v[1])), "rast")
        if names is not None:
            r.names = [names] if isinstance(names, str) else [str(i) for i in names]
        if vals is not None:
            from .values import set_values
            r = set_values(r, vals)
        return r
    if nlyrs is None:
        nlyrs = 1
    nrows = 180 if nrows is None else nrows
    ncols = 360 if ncols is None else ncols
    xmin = -180.0 if xmin is None else xmin
    xmax = 180.0 if xmax is None else xmax
    ymin = -90.0 if ymin is None else ymin
    ymax = 90.0 if ymax is None else ymax

    # --- From file path(s) ---
    if isinstance(x, str):
        return _rast_from_file(x, **file_args)

    if isinstance(x, (list, tuple)) and len(x) > 0 and all(
        isinstance(s, (str, SpatRaster)) for s in x
    ):
        items = list(x)
        if len(items) == 1:
            it = items[0]
            return (_rast_from_file(it, **file_args)
                    if isinstance(it, str)
                    else messages(it.deepcopy(), "rast"))

        def _to_raster(it: Union[str, SpatRaster]) -> SpatRaster:
            if isinstance(it, str):
                return _rast_from_file(it, **file_args)
            return it.deepcopy()

        out = _to_raster(items[0])
        opt = SpatOptions()
        for i in range(1, len(items)):
            out.addSource(_to_raster(items[i]), True, opt)
        return messages(out, "rast")

    # --- From 2-D matrix (R rast(matrix)) ---
    if _is_matrix_like(x):
        r = _rast_from_matrix(x, crs=crs, extent=extent)
        if names is not None:
            r.setNames([names] if isinstance(names, str) else [str(i) for i in names], True)
        return r

    # --- SpatExtent ---
    if isinstance(x, SpatExtent):
        v = x.vector
        return rast(
            None,
            nrows=nrows,
            ncols=ncols,
            nlyrs=nlyrs,
            xmin=v[0],
            xmax=v[1],
            ymin=v[2],
            ymax=v[3],
            crs=crs,
            extent=None,
            resolution=resolution,
            vals=vals,
            names=names,
        )

    # --- SpatVector (R rast.R: extent + crs from vector) ---
    if isinstance(x, SpatVector):
        ext = x.extent()
        v = ext.vector
        vc = x.get_crs("wkt")
        crs_use = crs if crs is not None else (vc if vc else None)
        return rast(
            None,
            nrows=nrows,
            ncols=ncols,
            nlyrs=nlyrs,
            xmin=float(v[0]),
            xmax=float(v[1]),
            ymin=float(v[2]),
            ymax=float(v[3]),
            crs=crs_use,
            extent=None,
            resolution=resolution,
            vals=vals,
            names=names,
        )

    # --- new empty raster (x is None) ---
    if x is not None:
        raise TypeError(
            "rast: unsupported type for x; use None, str, list[str], SpatRaster, "
            "SpatExtent, SpatVector, or a 2-D matrix"
        )

    nrows = int(round(nrows))
    ncols = int(round(ncols))
    nlyrs = int(round(nlyrs))
    if ncols < 1 or nrows < 1 or nlyrs < 1:
        raise ValueError("rast: nrows, ncols, nlyrs must be >= 1")

    if extent is not None:
        if hasattr(extent, "vector"):
            e = extent.vector
        else:
            e = list(extent)
        xmin, xmax, ymin, ymax = float(e[0]), float(e[1]), float(e[2]), float(e[3])
    else:
        xmin, xmax, ymin, ymax = float(xmin), float(xmax), float(ymin), float(ymax)

    if xmin >= xmax or ymin >= ymax:
        raise ValueError("rast: invalid extent")

    if crs is None:
        if xmin > -360.01 and xmax < 360.01 and ymin > -90.01 and ymax < 90.01:
            crs_use = "OGC:CRS84"
        else:
            crs_use = ""
    else:
        crs_use = character_crs(crs, "rast")

    r = SpatRaster(
        [max(1, nrows), max(1, ncols), max(1, nlyrs)],
        [xmin, xmax, ymin, ymax],
        crs_use,
    )
    r = messages(r, "rast")

    if resolution is not None:
        if isinstance(resolution, (int, float)):
            rx = ry = float(resolution)
        else:
            seq = list(resolution)
            if len(seq) < 2:
                raise ValueError("rast: resolution must be one or two numbers")
            rx, ry = float(seq[0]), float(seq[1])
        r = messages(r.set_resolution(rx, ry), "rast")

    if vals is not None:
        try:
            import numpy as np  # type: ignore

            if np.ndim(vals) == 0:  # one value for all cells
                vals = np.full(int(r.size()), float(vals))
            if isinstance(vals, np.ndarray):
                flat = vals.astype("float64", copy=False).ravel(order="C")
                data = flat.tolist()
            else:
                data = list(vals)
        except ImportError:
            data = list(vals)

        opt = SpatOptions()
        r.setValues(data, opt)
        r = messages(r, "rast")

    if names is not None:
        if isinstance(names, str):
            nm = [names]
        else:
            nm = [str(s) for s in names]
        r.setNames(nm, True)

    return r
