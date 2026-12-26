"""
write.py — write raster and vector data to files.
"""
from __future__ import annotations

import numpy as np
import os
from typing import Any, List, Optional, Union

from .._terra import SpatRaster, SpatVector, SpatOptions
from ._helpers import messages, set_options, spatoptions



def _opt() -> SpatOptions:
    return SpatOptions()


# ---------------------------------------------------------------------------
# SpatRaster write
# ---------------------------------------------------------------------------

def write(
    x: Union[SpatRaster, SpatVector],
    filename: str,
    **kwargs: Any,
):
    """
    Write a :class:`SpatRaster` or :class:`SpatVector` to a file.
    """
    if isinstance(x, SpatRaster):
        return _write_raster(x, filename, **kwargs)
    if isinstance(x, SpatVector):
        return _write_vector(x, filename, **kwargs)
    raise TypeError(
        f"write: expected SpatRaster or SpatVector, got {type(x).__name__}"
    )


def _write_raster(
    x: SpatRaster,
    filename: str,
    overwrite: bool = False,
    filetype: Optional[str] = None,
    datatype: Optional[str] = None,
    gdal: Optional[List[str]] = None,
    **kwargs,
) -> SpatRaster:
    """
    Write a SpatRaster to a file.

    Parameters
    ----------
    x : SpatRaster
    filename : str
        Output path.  The format is inferred from the extension
        (e.g. ``".tif"`` → GeoTIFF, ``".nc"`` → NetCDF).
    overwrite : bool
        If False (default), raise an error if *filename* already exists.
    filetype : str, optional
        GDAL driver name (e.g. ``"GTiff"``).  Auto-detected if None.
    datatype : str, optional
        Output data type: ``"FLT4S"`` (float32), ``"FLT8S"``
        (float64), ``"INT2S"`` (int16), ``"INT4S"`` (int32), ``"INT1U"``
        (uint8), etc.  By default terra selects it: ``"FLT4S"``, or an
        integer type for categorical, integer or boolean values.
    gdal : list of str, optional
        GDAL creation options (e.g. ``["COMPRESS=DEFLATE"]``).
    **kwargs
        Other options, such as *names* and *NAflag*. See *wopt*.

    Returns
    -------
    SpatRaster  (re-opened from the written file)
    """
    filename = os.path.expanduser(filename.strip())
    if not filename:
        raise ValueError("provide a filename")
    opt = spatoptions(filename, overwrite)
    if datatype:
        opt.datatype = datatype
    if filetype:
        opt.filetype = filetype
    if gdal:
        set_options(opt, {"gdal": gdal})
    set_options(opt, kwargs)
    xc = x.writeRaster(opt)
    messages(xc, "write")
    from .rast import rast
    return rast(filename)


def update(
    x: SpatRaster,
    *,
    names: bool = False,
    crs: bool = False,
    extent: bool = False,
    cells: Optional[List[Union[int, float]]] = None,
    values: Optional[List[Union[int, float]]] = None,
    layer: Optional[Union[int, List[int]]] = None,
) -> SpatRaster:
    """
    Update metadata or cell values of a file-backed SpatRaster on disk.

    This modifies the file directly without reading the entire raster into
    memory.  For in-memory rasters a warning is issued and no action is taken.

    Parameters
    ----------
    x : SpatRaster
        Must have a file source (not in-memory).
    names : bool
        Update band names in the file to match *x*.
    crs : bool
        Update the coordinate reference system in the file to match *x*.
    extent : bool
        Update the geotransform / extent in the file to match *x*.
    cells : list of int, optional
        Cell numbers to update (0-based).  Must be used together with
        *values*.
    values : list of float, optional
        New values for the specified *cells*.  A single value is recycled,
        one value per cell is applied to all target layers, or
        ``len(cells) * len(layer)`` values can be given in layer-major order.
    layer : int or list of int, optional
        Layer(s) to update when writing cell values (0-based).  All layers
        are updated if this is ``None`` (the default).

    Returns
    -------
    SpatRaster  (*x*, returned invisibly)
    """

    opt = _opt()

    if cells is not None or values is not None:
        if cells is None or values is None:
            raise ValueError("provide both 'cells' and 'values'")

        cells_arr = np.asarray(cells, dtype=float)
        vals_arr = np.asarray(values, dtype=float).ravel()

        if layer is None:
            layers_list = []  # all layers
        else:
            layers_list = [int(i) for i in np.atleast_1d(layer)]
            if not layers_list or min(layers_list) < 0 or max(layers_list) >= x.nlyr():
                raise IndexError(f"update: layer must be between 0 and {x.nlyr() - 1}")

        cells_cpp = np.atleast_1d(cells_arr).tolist()
        vals_cpp = vals_arr.tolist()
        layers_cpp = [int(l) for l in layers_list]

        x.update_values(cells_cpp, vals_cpp, layers_cpp, opt)
        messages(x, "update")

    if names or crs or extent:
        x.update_meta(names, crs, extent, opt)
        messages(x, "update")

    return x


def read_values(
    x: SpatRaster,
    row: int = 0,
    nrows: Optional[int] = None,
    col: int = 0,
    ncols: Optional[int] = None,
) -> "np.ndarray":
    """
    Read the values of a block of cells.

    Parameters
    ----------
    x : SpatRaster
    row, col : int
        First row and column to read (0-based).
    nrows, ncols : int, optional
        Number of rows and columns. By default until the last row or column.

    Returns
    -------
    numpy.ndarray with one row for each cell and one column for each layer

    See Also
    --------
    blocks, values
    """

    nrows = x.nrow() - row if nrows is None else int(nrows)
    ncols = x.ncol() - col if ncols is None else int(ncols)
    if row < 0 or nrows < 1 or row + nrows > x.nrow():
        raise IndexError(f"read_values: rows must be between 0 and {x.nrow() - 1}")
    if col < 0 or ncols < 1 or col + ncols > x.ncol():
        raise IndexError(f"read_values: columns must be between 0 and {x.ncol() - 1}")
    x.readStart()
    try:
        messages(x, "read_values")
        v = x.readValues(int(row), nrows, int(col), ncols)
    finally:
        x.readStop()
    messages(x, "read_values")
    return np.array(v, dtype=float).reshape(nrows * ncols, x.nlyr(), order="F")


def write_start(
    x: SpatRaster,
    filename: str,
    overwrite: bool = False,
    n: int = 4,
    sources: Optional[List[str]] = None,
) -> dict:
    """
    Open a file for block-wise writing.

    Parameters
    ----------
    x : SpatRaster
    filename : str
    overwrite : bool
    n : int
        Number of block copies to buffer in memory.
    sources : list of str, optional

    Returns
    -------
    dict with keys ``"n"``, ``"row"``, ``"nrows"``.
    """
    filename = os.path.expanduser(filename.strip())
    opt = spatoptions(filename, overwrite)
    opt.ncopies = n
    if sources is None:
        sources = []
    ok = x.writeStart(opt, list(set(sources)))
    messages(x, "write_start")
    b = x.getBlockSizeWrite()
    return b


def write_values(
    x: SpatRaster,
    v: Any,
    start: int,
    nrows: int,
) -> bool:
    """
    Write a block of values to a file opened with ``write_start``.

    Parameters
    ----------
    x : SpatRaster
    v : array-like
        A matrix with one row for each cell and one column for each layer, as
        returned by ``read_values``; or the values layer by layer.
    start : int
        First row (0-based).
    nrows : int
        Number of rows in this block.

    Returns
    -------
    bool
    """

    v = np.asarray(v, dtype=float).ravel(order="F")
    ok = x.writeValues(v.tolist(), start, nrows)
    messages(x, "write_values")
    return bool(ok)


def write_stop(x: SpatRaster) -> SpatRaster:
    """
    Finalise a block-wise write and close the file.

    Parameters
    ----------
    x : SpatRaster

    Returns
    -------
    SpatRaster  (re-opened from the written file)
    """
    x.writeStop()
    messages(x, "write_stop")
    src = list(x.filenames())
    if src and src[0]:
        from .rast import rast
        return rast(src[0])
    return x


def blocks(x: SpatRaster, n: int = 4) -> dict:
    """
    Return the block structure for writing *x*.

    Parameters
    ----------
    x : SpatRaster
    n : int
        Number of copies to buffer.

    Returns
    -------
    dict with keys ``"n"``, ``"row"`` (0-based), ``"nrows"``.
    """
    opt = spatoptions()
    opt.ncopies = n
    b = x.getBlockSize(opt)
    return b


# ---------------------------------------------------------------------------
# SpatVector write
# ---------------------------------------------------------------------------

_EXT_TO_FILETYPE = {
    "shp": "ESRI Shapefile",
    "shz": "ESRI Shapefile",
    "gpkg": "GPKG",
    "gdb": "OpenFileGDB",
    "gml": "GML",
    "json": "GeoJSON",
    "geojson": "GeoJSON",
    "cdf": "netCDF",
    "svg": "SVG",
    "kml": "KML",
    "vct": "Idrisi",
    "tab": "MapInfo File",
    "gpx": "GPX",
}


def _guess_filetype(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lstrip(".").lower()
    ft = _EXT_TO_FILETYPE.get(ext)
    if ft is None:
        raise ValueError(f"cannot guess filetype from filename {filename!r}")
    return ft


def _write_vector(
    x: SpatVector,
    filename: str,
    filetype: Optional[str] = None,
    layer: Optional[str] = None,
    insert: bool = False,
    overwrite: bool = False,
    options: Union[str, List[str]] = "ENCODING=UTF-8",
) -> bool:
    """
    Write a SpatVector to a file.

    Parameters
    ----------
    x : SpatVector
    filename : str
        Output path.
    filetype : str, optional
        OGR driver name.  Auto-detected from extension if None.
    layer : str, optional
        Layer name inside the file.  Defaults to the base filename.
    insert : bool
        Append to an existing file instead of replacing.
    overwrite : bool
        Overwrite an existing layer.
    options : str
        OGR creation options string.

    Returns
    -------
    bool
    """
    filename = os.path.expanduser(filename.strip())
    if not filename:
        raise ValueError("provide a filename")
    if filetype is None:
        filetype = _guess_filetype(filename)
    if layer is None:
        layer = os.path.splitext(os.path.basename(filename))[0].strip()

    # Truncate field names for Shapefiles (max 10 chars)
    if filetype == "ESRI Shapefile":
        from .names import _cpp_layer_names, _cpp_set_vect_names
        nms = _cpp_layer_names(x)
        truncated = [n[:10] for n in nms]
        if truncated != nms:
            xc = x.deepcopy()
            _cpp_set_vect_names(xc, truncated)
            x = xc

    if isinstance(options, str):
        opts_seq: List[str] = [options] if options else []
    else:
        opts_seq = [str(o) for o in options]

    ok = x.write(filename, layer, filetype, insert, overwrite, opts_seq)
    messages(x, "write")
    return bool(ok)
