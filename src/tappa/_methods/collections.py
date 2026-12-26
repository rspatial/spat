"""Methods of SpatRasterDataset and SpatRasterCollection"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._core._helpers import messages, spatoptions
from .._wrap import wrap
from .metadata import _parse_tags


def _names(x: Any) -> List[str]:
    return [n if n else str(i) for i, n in enumerate(x.names)]


def _rebuild(x: Any, rasters: Sequence[Any]) -> Any:
    """The same type of object, with other rasters"""
    import tappa as pt
    if type(x).__name__ == "SpatRasterCollection":
        out = pt.sprc(list(rasters))
        out.names = x.names
        return out
    out = pt.sds(list(rasters))
    for att in ("names", "long_names", "units"):
        v = list(getattr(x._ptr._ptr, att))
        if len(v) == len(out):
            setattr(out._ptr._ptr, att, v)
    return out


# ── properties of a SpatRasterDataset (these get the _core object) ──────────

def _setter(att: str) -> Callable:
    def f(x, value):
        v = [value] if isinstance(value, str) else [str(i) for i in value]
        if len(v) == 1:
            v = v * len(x)
        if len(v) != len(x):
            raise ValueError("the number of values must be one, or the number of sub-datasets")
        setattr(x._ptr, att, v)
    return f


# ── both ────────────────────────────────────────────────────────────────────

def extract(self, y: Any, **kwargs: Any) -> List["pd.DataFrame"]:
    """
    Extract values for each raster.

    Parameters
    ----------
    y : SpatVector or array
        Locations
    **kwargs
        Additional arguments for :meth:`tappa.SpatRaster.extract`

    Returns
    -------
    list of pandas.DataFrame
    """
    return [x.extract(y, **kwargs) for x in self]


def metags(self, name: Optional[str] = None) -> Dict[str, str]:
    """
    Get the metadata tags. For the tags of one of the rasters, use
    ``s[i].metags()``.

    Parameters
    ----------
    name : str, optional
        Get only the tag with this name.

    Returns
    -------
    dict
    """
    v = list(self._ptr._ptr.getTags())
    out = dict(zip(v[1], v[2])) if len(v) > 2 else {}
    return out if name is None else {k: i for k, i in out.items() if k == name}


def set_metags(self, value: Any) -> Any:
    """
    Return a copy with metadata tags added.

    Parameters
    ----------
    value : dict, str, list of str, or None
        For example ``{"author": "me"}`` or ``"author=me"``. A tag with an empty
        value is removed. Use ``None`` to remove all tags.

    Returns
    -------
    The same type of object
    """
    out = self.copy()
    old = metags(self)
    if value is None:
        value = {k: "" for k in old}
    else:
        value = {**old, **{n: v for _, n, v in _parse_tags(value, "")}}
    for k, v in value.items():
        out._ptr._ptr.addTag(k, v, "")
    return out


def to_memory(self) -> Any:
    """Return a copy with all values in memory."""
    return _rebuild(self, [x.to_memory() for x in self])


def plot(self, max_n: int = 16, nr: Optional[int] = None, nc: Optional[int] = None,
         main: Optional[Sequence[str]] = None, **kwargs: Any) -> Any:
    """
    Plot the first layer of each raster.

    Parameters
    ----------
    max_n : int
        The maximum number of rasters to plot.
    nr, nc : int, optional
        The number of rows and columns of the figure.
    main : sequence of str, optional
        The titles.
    **kwargs
        Additional arguments for :meth:`tappa.SpatRaster.plot`

    Returns
    -------
    matplotlib Axes, or an array of Axes
    """
    from .maps import _grid
    n = min(len(self), max_n)
    axes = _grid(n, nr, nc)
    main = _names(self) if main is None else main
    for i, ax in enumerate(axes):
        self[i][[0]].plot(ax=ax, main=main[i], **kwargs)
    return axes[0] if n == 1 else np.array(axes, dtype=object)


# ── SpatRasterDataset ───────────────────────────────────────────────────────

def add(self, y: Any, name: str = "") -> None:
    """
    Add a SpatRaster. This changes the object.

    Parameters
    ----------
    y : SpatRaster
    name : str
    """
    self._ptr._ptr.add(y._ptr, name, "", "", False)
    messages(self._ptr._ptr, "add")


def _check_nlyr(x: Any, recycle: bool, caller: str) -> int:
    n = sorted(set(x.nlyr))
    if len(n) > 1 and not (recycle and all(n[-1] % i == 0 for i in n)):
        raise ValueError(f"[{caller}] the sub-datasets do not have the same number of layers")
    return n[-1] if n else 0


def app(self, fun: Union[str, Callable], na_rm: bool = False, filename: str = "",
        overwrite: bool = False) -> Any:
    """
    Apply a function to the values of the sub-datasets, layer by layer: to the
    first layer of all sub-datasets, to the second layer, etc.

    Parameters
    ----------
    fun : str or callable
        See :meth:`tappa.SpatRaster.app`
    na_rm : bool
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    import tappa as pt
    nl = _check_nlyr(self, True, "app")
    x = list(self)
    out = [pt.rast([y[[i % y.nlyr]] for y in x]).app(fun, na_rm=na_rm) for i in range(nl)]
    k = out[0].nlyr
    out = pt.rast(out)
    if k == 1:
        big = next(y for y in x if y.nlyr == nl)
        out.names = big.names
        if big.has_time:
            out._ptr.setTime(list(big._ptr.time_raw), big._ptr.timestep, big._ptr.timezone)
    return out.write(filename, overwrite=overwrite) if filename else out


def lapp(self, fun: Callable, *, usenames: bool = False, recycle: bool = False,
         filename: str = "", overwrite: bool = False) -> Any:
    """
    Apply a function that has the sub-datasets as arguments.

    Parameters
    ----------
    fun : callable
        A vectorized function with one argument for each sub-dataset. Each is a
        matrix with one row for each cell, and one column for each layer.
    usenames : bool
        Use the names of the sub-datasets as the names of the arguments.
    recycle : bool
        Allow for sub-datasets with a different number of layers.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    from ._util import template, write_blocks
    nl = _check_nlyr(self, recycle, "lapp")
    x = list(self)

    def call(row, nr):
        v = [y.read_values(row, nr) for y in x]
        v = [np.tile(i, (1, nl // i.shape[1])) for i in v]
        out = fun(**dict(zip(self.names, v))) if usenames else fun(*v)
        return np.asarray(out, dtype=float).reshape(nr * x[0].ncol, -1)

    k = call(0, 1).shape[1]
    return write_blocks(template(x[0], k, x[0].names if k == x[0].nlyr else None), call,
                        filename, overwrite, n=2 * sum(self.nlyr))


def sapp(self, fun: Callable, *args: Any, **kwargs: Any) -> Any:
    """
    Apply a function to each sub-dataset.

    Parameters
    ----------
    fun : callable
        Function that gets a SpatRaster and returns a SpatRaster.
    *args, **kwargs
        Additional arguments for *fun*.

    Returns
    -------
    SpatRasterDataset
    """
    return _rebuild(self, [fun(x, *args, **kwargs) for x in self])


def tighten(self) -> Any:
    """
    Combine data sources where possible; see :meth:`tappa.SpatRaster.tighten`.

    Returns
    -------
    SpatRasterDataset
    """
    return _rebuild(self, [x.tighten() for x in self])


def as_array(self) -> np.ndarray:
    """
    The values as an array with four dimensions: sub-datasets, layers, rows, and
    columns.

    Returns
    -------
    numpy.ndarray
    """
    _check_nlyr(self, False, "as_array")
    return np.stack([x.as_array() for x in self], axis=0)


def read_values(self, row: int = 0, nrows: Optional[int] = None, col: int = 0,
                ncols: Optional[int] = None) -> List[np.ndarray]:
    """
    Read the values of a block of cells for each sub-dataset. See
    :meth:`tappa.SpatRaster.read_values`.

    Returns
    -------
    list of numpy.ndarray
    """
    return [x.read_values(row, nrows, col, ncols) for x in self]


def merge_time(self, fun: Union[str, Callable] = "mean", filename: str = "",
               overwrite: bool = False) -> Any:
    """
    Combine sub-datasets with different time steps into a single time series.
    The layers are sorted by time. If there is more than one layer for a time
    step, *fun* is used to combine their values.

    Parameters
    ----------
    fun : str or callable
        See :meth:`tappa.SpatRaster.app`
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    import tappa as pt
    rs = list(self)
    tms = []
    for x in rs:
        if not x.has_time or any(t is None for t in x.time):
            raise ValueError("[merge_time] there are missing time values")
        tm = list(x._ptr.time_raw)
        if len(set(tm)) < len(tm):
            raise ValueError("[merge_time] there are duplicate time values")
        if tm != sorted(tm):
            warnings.warn("[merge_time] sorting layers", stacklevel=2)
        tms.append(tm)
    if len({x._ptr.timestep for x in rs}) > 1:
        warnings.warn("[merge_time] the sub-datasets have different time steps", stacklevel=2)
    out, times = [], sorted(set(t for tm in tms for t in tm))
    for t in times:
        y = [x[[tm.index(t)]] for x, tm in zip(rs, tms) if t in tm]
        if len(y) == 1:
            out.append(y[0])
        else:
            z = pt.rast(y).app(fun)
            z.names = y[0].names
            out.append(z)
    out = pt.rast(out)
    out._ptr.setTime([int(i) for i in times], rs[0]._ptr.timestep, rs[0]._ptr.timezone)
    messages(out._ptr, "merge_time")
    return out.write(filename, overwrite=overwrite) if filename else out


# ── SpatRasterCollection ────────────────────────────────────────────────────

def _sprc_crs(x: Any) -> str:
    return x[0].get_crs("wkt") if len(x) else ""


def impose(self, y: Any, filename: str = "", overwrite: bool = False) -> Any:
    """
    Warp the rasters to the geometry of another raster, and combine them as
    the layers of a single raster.

    Parameters
    ----------
    y : SpatRaster
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    return wrap(messages(self._ptr._ptr.morph(y._ptr, spatoptions(filename, overwrite)), "impose"))


def vrt(self, filename: str = "", options: Sequence[str] = (), overwrite: bool = False,
        return_filename: bool = False) -> Any:
    """
    Combine the rasters (tiles) with a virtual raster (VRT) file. The rasters
    must be files.

    Parameters
    ----------
    filename : str
        The name of the VRT file. By default this is a temporary file.
    options : sequence of str
        Options for "gdalbuildvrt".
    overwrite : bool
    return_filename : bool
        Return the name of the VRT file instead of a SpatRaster.

    Returns
    -------
    SpatRaster or str
    """
    import tappa as pt
    x = self._ptr._ptr
    opt = spatoptions(filename, overwrite)
    f = x.make_vrt([options] if isinstance(options, str) else list(options), False, opt)
    messages(x, "vrt")
    messages(opt, "vrt")
    return f if return_filename else pt.rast(f)
