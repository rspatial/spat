"""Create SpatVectors — parallel to R ``terra::vect()``."""

from __future__ import annotations

import os
from typing import Any, List, Optional

from ._helpers import character_crs, messages
from .._terra import SpatExtent, SpatVector

def _looks_like_wkt(s: str) -> bool:
    # Match R's first-five-character test (POINT, MULTI, LINES, POLYG, EMPTY)
    t = s.strip().upper()[:5]
    return t in ("POINT", "MULTI", "LINES", "POLYG", "EMPTY") or s.strip().startswith("{")


def _vect_xy_matrix(x: Any, crs: str) -> SpatVector:
    """
    Build points from an (n, 2) or (n, 3) matrix — same as R ``vect(matrix)``:
    ``SpatVector()`` → set CRS → ``setPointsXY`` / ``setPointsXYZ``.
    Not WKT strings (that path can differ internally from R).
    """
    import numpy as np

    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(
            "vect: coordinate matrix must have shape (n, 2) [x, y] "
            "or (n, 3) [x, y, z]"
        )
    v = SpatVector()
    if crs:
        v.set_crs(character_crs(crs, "vect"))
    if arr.shape[1] == 2:
        v.setPointsXY(arr[:, 0].tolist(), arr[:, 1].tolist())
    else:
        v.setPointsXYZ(arr[:, 0].tolist(), arr[:, 1].tolist(), arr[:, 2].tolist())
    return messages(v, "vect")


def _vect_geom_matrix(x: Any, geom_type: str, crs: str) -> SpatVector:
    """Build a SpatVector of lines or polygons from a
    ``[id, part, x, y(, hole)(, z)]`` matrix — analogue of R ``terra::vect(matrix, type=...)``.

    Holes are numbered from 1; use 0 (the default) for nodes that are not in a hole.
    Six columns are ``id, part, x, y, hole, z``.
    """
    import numpy as np

    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[1] not in (4, 5, 6):
        raise ValueError(
            "vect: lines/polygons matrix must have 4 columns (id, part, x, y), "
            "5 columns (id, part, x, y, hole), or 6 columns (…, hole, z)"
        )
    if geom_type not in ("points", "lines", "polygons"):
        raise ValueError("vect: type must be 'points', 'lines' or 'polygons'")

    ids = arr[:, 0].astype(int).tolist()
    parts = arr[:, 1].astype(int).tolist()
    xs = arr[:, 2].tolist()
    ys = arr[:, 3].tolist()
    if arr.shape[1] >= 5:
        holes = arr[:, 4].astype(int).tolist()  # hole number; 0 if not a hole
    else:
        holes = [0] * arr.shape[0]
    zs = arr[:, 5].tolist() if arr.shape[1] == 6 else []

    v = SpatVector()
    if crs:
        v.set_crs(character_crs(crs, "vect"))
    v.setGeometry(geom_type, ids, parts, xs, ys, holes, zs)
    return messages(v, "vect")


def _normalize_path(path: str) -> str:
    p = path.strip()
    if p.startswith("http") and (p.endswith(".shp") or p.endswith(".gpkg")):
        return "/vsicurl/" + p
    if p.startswith("s3://"):
        return "/vsis3/" + p[5:]
    if os.path.isfile(p):
        try:
            return os.path.abspath(p)
        except OSError:
            return p
    return p


def vect(
    x: Any = None,
    *,
    type: Optional[str] = None,
    layer: str = "",
    query: str = "",
    dialect: str = "",
    extent: Any = None,
    filter: Optional[SpatVector] = None,
    crs: str = "",
    proxy: bool = False,
    what: str = "",
    opts: Optional[List[str]] = None,
    geom: Optional[Any] = None,
    atts: Any = None,
) -> SpatVector:
    """
    Create a :class:`SpatVector`, like R ``terra::vect()``.

    * ``vect()`` — empty vector.
    * ``vect(str)`` — WKT literal or path to a vector file (via GDAL).
    * ``vect(SpatExtent)`` — rectangle as polygon (use **crs**).
    * ``list[str]`` — multiple WKT geometries.
    * A coordinate matrix *(n, 2)* — same as R ``vect(matrix)`` via ``setPointsXY``.
    * A coordinate matrix *(n, 3)* ``[x, y, z]`` — points with Z via ``setPointsXYZ``.
    * A geometry matrix *(n, 4)* with columns ``[id, part, x, y]`` (or
      *(n, 5)* with a trailing ``hole`` flag, or *(n, 6)* with ``hole, z``)
      plus ``type='lines'`` or ``type='polygons'`` — same as R
      ``vect(matrix, type=...)``.

    * A list of :class:`SpatVector`, or a SpatVectorCollection — combine the
      geometries.
    * A DataFrame with *geom*: the names of the columns with the x and y
      coordinates, or the name of a column with WKT geometries.

    Parameters
    ----------
    x : see above
    type : str, optional
        "points", "lines" or "polygons", for a matrix.
    layer : str
        The name of the layer to read from a file.
    query : str
        SQL query to read a part of a file.
    dialect : str
        The SQL dialect: "OGRSQL", "SQLite", or "" for the default.
    extent : SpatExtent, optional
        Only read geometries that intersect with this extent.
    filter : SpatVector, optional
        Only read geometries that intersect with these geometries.
    crs : str
        The coordinate reference system.
    proxy : bool
        Do not read the geometries of a file, but return a SpatVectorProxy.
    what : str
        "geoms" to only read the geometries of a file, or "attributes" to only
        read the attributes.
    opts : list of str, optional
        GDAL open options.
    geom : str or two str, optional
        For a DataFrame, see above.
    atts : pandas.DataFrame, optional
        The attributes, for a matrix.
    """
    if atts is not None:
        from ._helpers import _make_spat_df
        import pandas as pd
        v = vect(x, type=type, crs=crs, geom=geom)
        atts = pd.DataFrame(atts)
        if len(atts) != v.nrow():
            raise ValueError("vect: the number of rows of atts does not match the number of geometries")
        v.set_df(_make_spat_df(atts))
        return messages(v, "vect")

    if hasattr(x, "push_back"):  # SpatVectorCollection
        x = [x.get(i) for i in range(x.size())]
    if isinstance(x, (list, tuple)) and x and all(isinstance(i, SpatVector) for i in x):
        v = x[0].deepcopy()
        for i in x[1:]:
            v = messages(v.append(i, True), "vect")
        if crs:
            v.set_crs(character_crs(crs, "vect"))
        return v

    if x is None:
        v = SpatVector()
        return messages(v, "vect")

    if isinstance(x, SpatExtent):
        crs_use = character_crs(crs, "vect") if crs else ""
        v = SpatVector(x, crs_use)
        return messages(v, "vect")

    if isinstance(x, str):
        s = x.strip()
        if _looks_like_wkt(s):
            v = SpatVector([s.replace("\n", "")])
            if crs:
                v.set_crs(character_crs(crs, "vect"))
            return messages(v, "vect")

        path = _normalize_path(s)
        v = SpatVector()
        if what not in ("", "geoms", "attributes"):
            raise ValueError("vect: what must be 'geoms' or 'attributes'")
        if proxy and (what == "attributes" or filter is not None):
            raise ValueError("vect: you cannot use 'filter' or what='attributes' if proxy=True")
        e: List[float] = []
        if extent is not None:
            from .extent import ext
            e = list(ext(extent).vector)
        filt = SpatVector() if filter is None else filter
        opts = [opts] if isinstance(opts, str) else list(opts or [])
        ok = v.read(path, layer, query, e, filt, bool(proxy), what, dialect, opts)
        if not ok:
            messages(v, "vect")
        if crs:
            v.set_crs(character_crs(crs, "vect"))
        messages(v, "vect")
        if proxy:
            from .._terra import SpatVectorProxy
            p = SpatVectorProxy()
            p.v = v
            return p
        return v

    if isinstance(x, (list, tuple)) and all(isinstance(i, str) for i in x):
        v = SpatVector([s.replace("\n", "") for s in x])
        if crs:
            v.set_crs(character_crs(crs, "vect"))
        return messages(v, "vect")

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore

    try:
        import pandas as pd  # type: ignore
    except ImportError:
        pd = None  # type: ignore

    if pd is not None and isinstance(x, pd.DataFrame):
        if geom is None:
            raise ValueError(
                "vect: DataFrame input requires geom=(xcol, ycol), or the name of a WKT column"
            )
        if isinstance(geom, str):
            from ._helpers import _make_spat_df
            v = vect([str(i) for i in x[geom]], crs=crs)
            d = x.drop(columns=[geom])
            if d.shape[1] > 0:
                v.set_df(_make_spat_df(d))
            return messages(v, "vect")
        if not (isinstance(geom, (list, tuple)) and len(geom) == 2):
            raise ValueError(
                "vect: geom must be a 2-tuple of column names (x, y)"
            )
        xcol, ycol = geom
        xy = x[[xcol, ycol]].to_numpy(dtype=float)
        v = _vect_xy_matrix(xy, crs)
        attrs = x.drop(columns=[xcol, ycol])
        if attrs.shape[1] > 0:
            from ._helpers import _make_spat_df
            v.set_df(_make_spat_df(attrs))
        return v

    if np is not None and isinstance(x, np.ndarray):
        if x.ndim == 2 and x.shape[1] in (2, 3):
            if type is not None and type not in ("points", None):
                raise ValueError(
                    f"vect: type={type!r} requires 4+ columns [id, part, x, y, ...]"
                )
            return _vect_xy_matrix(x, crs)
        if x.ndim == 2 and x.shape[1] in (4, 5, 6):
            gt = (type or "points").lower()
            if gt in ("points", "lines", "polygons"):
                return _vect_geom_matrix(x, gt, crs)
        raise TypeError(
            "vect: ndarray must be (n, 2)/(n, 3) for points, or (n, 4)/(n, 5)/(n, 6) "
            "with type='points'/'lines'/'polygons'"
        )

    if (
        isinstance(x, (list, tuple))
        and x
        and isinstance(x[0], (list, tuple))
        and len(x[0]) == 2
    ):
        return _vect_xy_matrix(x, crs)

    raise TypeError(
        "vect: use None, str (path or WKT), list[str] (WKT), SpatExtent, "
        "or a coordinate matrix (n, 2)"
    )
