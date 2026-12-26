"""Functions about files, options, and the GDAL, GEOS and PROJ libraries"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .. import _terra
from .._wrap import SpatObject
from ._util import messages, spatoptions


# ── files ───────────────────────────────────────────────────────────────────

def _path(x: str) -> str:
    x = os.path.expanduser(str(x).strip())
    return os.path.abspath(x) if os.path.exists(x) else x


def describe(
    filename: str, sds: bool = False, meta: bool = False, options: Sequence[str] = (),
    open_opt: Sequence[str] = (),
) -> Any:
    """
    Describe a file with spatial data, using GDAL ("gdalinfo").

    Parameters
    ----------
    filename : str
    sds : bool
        Describe the sub-datasets.
    meta : bool
        Only get the metadata.
    options : sequence of str
        Options for "gdalinfo", such as "json" or "stats".
    open_opt : sequence of str
        GDAL open options.

    Returns
    -------
    list of str
        The description; or a pandas.DataFrame if ``sds=True``.
    """
    f = _path(filename)
    if meta:
        return list(_terra.get_metadata_sds(f) if sds else _terra.get_metadata(f))
    if sds:
        v = [list(i) for i in _terra.sdinfo(f)]
        if len(v) < 6 or (len(v[0]) == 1 and not v[1]):
            raise RuntimeError(f"[describe] {v[0][0] if v and v[0] else 'no sub-datasets'}")
        d = pd.DataFrame({k: i for k, i in zip(["name", "var", "desc", "nrow", "ncol", "nlyr"], v)})
        for k in ("nrow", "ncol", "nlyr"):
            d[k] = pd.to_numeric(d[k], errors="coerce")
        return d
    opts = [options] if isinstance(options, str) else list(options)
    opts = [f"-{i.lstrip('-')}" for i in opts if i]
    oo = [open_opt] if isinstance(open_opt, str) else [i for i in open_opt if i]
    g = _terra.gdalinfo(f, opts, oo)
    if not g:
        raise RuntimeError(f"[describe] GDAL cannot open: {filename}" +
                           ("" if os.path.exists(f) else " (the file does not exist)"))
    return g.rstrip("\n").split("\n")


def vector_layers(filename: str, delete: Union[str, Sequence[str]] = ()) -> List[str]:
    """
    List, or delete, the layers in a file with vector data.

    Parameters
    ----------
    filename : str
    delete : str or sequence of str
        The names of layers to delete from the file.

    Returns
    -------
    list of str
        The names of the layers.
    """
    v = _terra.SpatVector()
    f = _path(filename)
    delete = [delete] if isinstance(delete, str) else [str(i).strip() for i in delete]
    delete = [i for i in delete if i]
    if delete:
        v.delete_layers(f, delete, False)
        messages(v, "vector_layers")
    out = list(v.layer_names(f))
    messages(v, "vector_layers")
    return out


def vrt(
    x: Sequence[str], filename: str = "", options: Sequence[str] = (), overwrite: bool = False,
    set_names: bool = False, return_filename: bool = False,
) -> Any:
    """
    Combine raster files (tiles) with a virtual raster (VRT) file.

    Parameters
    ----------
    x : sequence of str
        File names.
    filename : str
        The name of the VRT file. By default this is a temporary file.
    options : sequence of str
        Options for "gdalbuildvrt", such as ``["-separate"]``.
    overwrite : bool
    set_names : bool
        Use the layer names of the first file (or of all files if they are
        separate layers).
    return_filename : bool
        Return the name of the VRT file instead of a SpatRaster.

    Returns
    -------
    SpatRaster or str
    """
    import tappa as pt
    x = [_path(i) for i in ([x] if isinstance(x, str) else x)]
    opt = spatoptions(filename, overwrite)
    r = _terra.SpatRaster()
    options = [options] if isinstance(options, str) else list(options)
    f = r.make_vrt(x, options, opt)
    messages(r, "vrt")
    messages(opt, "vrt")
    if set_names:
        nms = ([n for i in x for n in pt.rast(i).names] if "-separate" in options
               else pt.rast(x[0]).names)
        with open(f, encoding="utf-8") as h:
            lines = h.read().split("\n")
        at = [i for i, k in enumerate(lines) if "band=" in k]
        if len(at) == len(nms):
            for i, n in zip(at, nms):
                n = n.replace("&", "&amp;").replace("<", "&lt;")
                lines[i] += f" <Description>{n}</Description>"
            with open(f, "w", encoding="utf-8") as h:
                h.write("\n".join(lines))
    return f if return_filename else pt.rast(f)


def vrt_tiles(x: Any) -> List[str]:
    """
    The names of the files used by a virtual raster (VRT) file.

    Parameters
    ----------
    x : str, list of str, or SpatRaster

    Returns
    -------
    list of str
    """
    files = [x] if isinstance(x, str) else (x.sources if hasattr(x, "sources") else list(x))
    files = [i for i in files if i.lower().endswith(".vrt")]
    if not files:
        raise ValueError('[vrt_tiles] there are no files with extension ".vrt"')
    out = []
    for f in files:
        with open(f, encoding="utf-8") as h:
            txt = h.read()
        for att, name in re.findall(r"<SourceFilename([^>]*)>([^<]*)<", txt):
            if 'relativeToVRT="1"' in att:
                name = os.path.join(os.path.dirname(f), name)
            out.append(name)
    return out


# ── options ─────────────────────────────────────────────────────────────────

_OPTIONS = ["memfrac", "memmin", "memmax", "tempdir", "datatype", "filetype", "todisk", "progress",
            "verbose", "tolerance", "parallel", "threads", "statistics"]
_DEFAULTS = {"datatype": "def_datatype", "filetype": "def_filetype", "verbose": "def_verbose"}


def options(**kwargs: Any) -> Dict[str, Any]:
    """
    Get or set the default options. These are used for as long as the Python
    session lasts.

    Parameters
    ----------
    memfrac : float
        The fraction of the available memory that may be used (0 to 0.9).
    memmin, memmax : float
        The amount of memory (GB) that is always, or at most, used.
    tempdir : str
        The directory for temporary files.
    datatype : str
        The default data type for writing files ("FLT4S").
    filetype : str
        The default file type for writing files ("GTiff").
    todisk : bool
        Write all results to (temporary) files.
    progress : int
        Show a progress bar if there are more than this number of blocks.
    verbose : bool
        Print information about files that are opened, and more.
    tolerance : float
        The difference between geometries that is ignored (fraction of the
        resolution).
    parallel : bool
        Use multiple threads.
    threads : int
        The maximum number of threads.
    statistics : int
        Compute statistics when writing files.

    Returns
    -------
    dict with the current options

    Examples
    --------
    >>> pt.options(memfrac=0.3, tempdir="d:/temp")
    """
    opt = _terra.default_options()
    gb = 1024 ** 3 / 8
    bad = [k for k in kwargs if k not in _OPTIONS]
    if bad:
        raise ValueError(f"[options] unknown option: {', '.join(bad)}. Use: {', '.join(_OPTIONS)}")
    for k, v in kwargs.items():
        if k == "tempdir":
            v = os.path.abspath(os.path.expanduser(str(v)))
            if not os.path.isdir(v):
                raise ValueError(f"[options] the directory does not exist: {v}")
        elif k in ("memmin", "memmax"):
            v = float(v) * gb if v is not None and v >= 0 else -1.0
        elif k == "memfrac" and not 0 <= v <= 0.9:
            raise ValueError("[options] memfrac must be between 0 and 0.9")
        setattr(opt, _DEFAULTS.get(k, k), v)
        messages(opt, "options")
    out = {k: getattr(opt, _DEFAULTS.get(k, k)) for k in _OPTIONS}
    out["memmin"], out["memmax"] = out["memmin"] / gb, max(-1.0, out["memmax"] / gb)
    return out


def tmp_files(remove: bool = False) -> List[str]:
    """
    List the temporary files that were created. These are removed when the
    Python session ends, unless another directory was set with
    :func:`tappa.options`.

    Parameters
    ----------
    remove : bool
        Delete the files. Do this only if they are no longer used.

    Returns
    -------
    list of str
    """
    d = _terra.default_options().tempdir
    out = []
    if d and os.path.isdir(d):
        out = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith("spat")]
    if remove:
        for f in out:
            os.remove(f)
    return out


def free_ram() -> float:
    """The amount of memory (RAM) that is available, in kB."""
    v = _terra.SpatRaster().mem_needs(spatoptions())
    return float(v[1]) / 128


# ── coordinate reference systems ────────────────────────────────────────────

def _wkt(x: Any) -> str:
    return x.crs if isinstance(x, SpatObject) else ("" if x is None else str(x))


def same_crs(x: Any, y: Any) -> bool:
    """
    Are two coordinate reference systems the same?

    Parameters
    ----------
    x, y : str or a spatial object

    Returns
    -------
    bool
    """
    x, y = _wkt(x), _wkt(y)
    if x == "" or y == "":
        return x == y
    return bool(_terra.same_srs(x, y))


# ── libraries ───────────────────────────────────────────────────────────────

def lib_version(lib: str = "all") -> Union[str, Dict[str, str]]:
    """
    The version of the libraries used.

    Parameters
    ----------
    lib : str
        "gdal", "proj", "geos", or "all".

    Returns
    -------
    str, or a dict for "all"
    """
    v = {"gdal": _terra.gdal_version(), "proj": _terra.proj_version(),
         "geos": _terra.geos_version()}
    if lib.lower() == "all":
        return v
    if lib.lower() not in v:
        raise ValueError("[lib_version] lib must be 'gdal', 'proj', 'geos', or 'all'")
    return v[lib.lower()]


def gdal_drivers() -> "pd.DataFrame":
    """
    The file formats that can be used.

    Returns
    -------
    pandas.DataFrame
        With columns "name", "raster", "vector", "can" (read, or read/write),
        "vsi" (can it be used with virtual file systems), and "long_name".
    """
    v = _terra.gdal_drivers()
    can = ["read", "read/write", "read/write"]
    d = pd.DataFrame({
        "name": v[0], "raster": [i == "1" for i in v[1]], "vector": [i == "1" for i in v[2]],
        "can": [can[int(i)] for i in v[3]], "vsi": [i == "1" for i in v[4]], "long_name": v[5]})
    return d.sort_values("name").reset_index(drop=True)


def get_gdal_config(option: str) -> str:
    """The value of a GDAL configuration option ("" if it is not set)."""
    return _terra.gdal_getconfig(str(option))


def set_gdal_config(option: str, value: Optional[str] = "") -> None:
    """
    Set a GDAL configuration option.

    Parameters
    ----------
    option : str
        The name, or "name=value".
    value : str
        Use "" to unset the option.
    """
    if "=" in option:
        option, value = option.split("=", 1)
    _terra.gdal_setconfig(option.strip(), "" if value is None else str(value).strip())


def gdal_cache(size: Optional[float] = None) -> float:
    """
    Get or set the size of the GDAL cache.

    Parameters
    ----------
    size : float, optional
        The size in MB.

    Returns
    -------
    float
        The size in MB.
    """
    if size is not None:
        if size <= 0:
            raise ValueError("[gdal_cache] size must be positive")
        _terra.gdal_set_cache(float(size))
    return float(_terra.gdal_get_cache())


def clear_vsi_cache() -> None:
    """Clear the cache for remote files, to be able to see changes in these files."""
    _terra.clear_vsi_cache()


def proj_network(enable: Optional[bool] = None, url: str = "") -> bool:
    """
    Get or set whether PROJ may download grids for coordinate transformations.

    Parameters
    ----------
    enable : bool, optional
    url : str
        The url of the server with the grids. By default "https://cdn.proj.org".

    Returns
    -------
    bool
        Is the network enabled?
    """
    if enable is not None:
        _terra.proj_network(int(bool(enable)), url)
    return _terra.proj_network(-1, "") == "1"


def proj_paths(paths: Union[None, str, Sequence[str]] = None, with_proj: bool = True) -> List[str]:
    """
    Get or set the directories in which PROJ looks for its files.

    Parameters
    ----------
    paths : str or sequence of str, optional
    with_proj : bool
        Set the paths for the PROJ library (``True``) or for GDAL (``False``).

    Returns
    -------
    list of str
    """
    if paths is not None:
        _terra.set_proj_paths([paths] if isinstance(paths, str) else list(paths), bool(with_proj))
    return list(_terra.get_proj_paths())


# ── graticule ───────────────────────────────────────────────────────────────

def graticule(lon: Any = 30, lat: Any = 30, crs: str = "") -> Any:
    """
    Make a graticule: lines of longitude (meridians) and latitude (parallels).

    Parameters
    ----------
    lon, lat : float or sequence of float
        The interval between the lines, or the longitudes and latitudes.
    crs : str
        The coordinate reference system of the output. The default is
        longitude/latitude.

    Returns
    -------
    SpatVector
        Lines with the attributes "h" (is it a parallel?), "lon" and "lat".
    """
    import tappa as pt

    def values(x, limit):
        if np.ndim(x) == 0:
            return np.arange(-limit, limit + 1e-9, float(x))
        return np.sort(np.asarray(x, dtype=float))

    lon, lat = values(lon, 180), values(lat, 90)
    # one node for each degree
    y = np.linspace(lat[0], lat[-1], max(2, int(np.ceil(lat[-1] - lat[0])) + 1))
    x = np.linspace(lon[0], lon[-1], max(2, int(np.ceil(lon[-1] - lon[0])) + 1))
    geom, n = [], 0
    for v in lon:
        n += 1
        geom.append(np.column_stack([np.full(len(y), n), np.ones(len(y)), np.full(len(y), v), y]))
    for v in lat:
        n += 1
        geom.append(np.column_stack([np.full(len(x), n), np.ones(len(x)), x, np.full(len(x), v)]))
    out = pt.vect(np.vstack(geom), type="lines", crs="+proj=longlat")
    out = out.set_values(pd.DataFrame({
        "h": [False] * len(lon) + [True] * len(lat),
        "lon": np.concatenate([lon, np.full(len(lat), np.nan)]),
        "lat": np.concatenate([np.full(len(lon), np.nan), lat])}))
    return out.project(crs) if crs else out


