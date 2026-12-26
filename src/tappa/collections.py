"""Collections of rasters or vectors, and files with vector data"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._core import sds as _sds, sprc as _sprc
from ._core._helpers import messages
from ._methods import collections as _methods, ncdf as _ncdf, vector as _vector
from ._terra import (
    SpatVector as _CppVector,
    SpatVectorCollection as _CppVectorCollection,
    SpatVectorProxy as _CppVectorProxy,
)
from ._wrap import SpatObject, method, plain, prop, public, unwrap, wrap


class _Collection(SpatObject):
    """What a SpatRasterDataset and a SpatRasterCollection have in common."""

    __slots__ = ()

    def __len__(self) -> int:
        return len(self._ptr)

    def __iter__(self):
        for x in self._ptr:
            yield wrap(x)

    def __getitem__(self, key: Any) -> Any:
        return wrap(self._ptr[key])

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return repr(self._ptr)

    def copy(self):
        """Return a (deep) copy."""
        return self[0:len(self)]


    extract = plain(_methods.extract)
    metags = plain(_methods.metags)
    set_metags = plain(_methods.set_metags)
    to_memory = plain(_methods.to_memory)
    plot = plain(_methods.plot)


def _set_names(x, value):
    x.names = value


@public(_sds.SpatRasterDataset)
class SpatRasterDataset(_Collection):
    """
    A collection of SpatRasters (sub-datasets) with the same geometry, like the
    variables in a NetCDF file. Use :func:`tappa.sds` to create one.

    ``s[0]`` and ``s["name"]`` return a SpatRaster; ``s[0:2]`` a SpatRasterDataset.
    """

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._ptr = _sds.sds(*(unwrap(a) for a in args), **kwargs)

    names = prop(lambda x: x.names, _set_names, doc="The names of the sub-datasets.")
    varnames = prop(lambda x: x.names, _methods._setter("names"), doc="The same as names.")
    longnames = prop(lambda x: list(x._ptr.long_names), _methods._setter("long_names"),
                     doc="The long names of the sub-datasets.")
    units = prop(lambda x: list(x._ptr.units), _methods._setter("units"),
                 doc="The unit of the values of each sub-dataset.")
    nrow = prop(lambda x: x.nrow(), doc="Number of rows.")
    ncol = prop(lambda x: x.ncol(), doc="Number of columns.")
    nlyr = prop(lambda x: x.nlyr(), doc="The number of layers of each sub-dataset.")
    res = prop(lambda x: x.res(), doc="Spatial resolution: ``[x, y]``")
    extent = prop(lambda x: x.extent, doc="The spatial extent (SpatExtent).")
    crs = prop(lambda x: x.crs(), doc="The coordinate reference system (WKT).")
    sources = prop(lambda x: x.filenames(), doc="The data sources (file names).")

    def __setitem__(self, i: int, value: Any) -> None:
        self._ptr[i] = unwrap(value)

    subset = method(_sds.SpatRasterDataset.subset)
    crop = method(_sds.SpatRasterDataset.crop)
    @property
    def time(self) -> list:
        """The time of the layers of each sub-dataset."""
        return [x.time for x in self]

    @time.setter
    def time(self, value: Any) -> None:
        value = list(value)
        nested = len(value) == len(self) and all(np.ndim(v) > 0 for v in value)
        for i in range(len(self)):
            self[i] = self[i].set_time(value[i] if nested else value)

    @property
    def time_info(self) -> list:
        """Information about the time of each sub-dataset."""
        return [x.time_info for x in self]

    add = plain(_methods.add)
    app = plain(_methods.app)
    lapp = plain(_methods.lapp)
    sapp = plain(_methods.sapp)
    tighten = plain(_methods.tighten)
    merge_time = plain(_methods.merge_time)
    as_array = plain(_methods.as_array)
    read_values = plain(_methods.read_values)
    write_cdf = plain(_ncdf.write_cdf_sds)
    collapse = method(_sds.SpatRasterDataset.collapse)
    summary = method(_sds.SpatRasterDataset.summary)


@public(_sprc.SpatRasterCollection)
class SpatRasterCollection(_Collection):
    """
    A collection of SpatRasters that can have a different extent, resolution and
    coordinate reference system. Use :func:`tappa.sprc` to create one.

    ``s[0]`` and ``s["name"]`` return a SpatRaster; ``s[0:2]`` a SpatRasterCollection.
    """

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._ptr = _sprc.sprc(*(unwrap(a) for a in args), **kwargs)

    names = prop(lambda x: x.names, _set_names, doc="The names of the rasters.")
    dims = prop(lambda x: x.dims(), doc="The dimensions of the rasters.")
    extent = prop(lambda x: x.extent, doc="The extent that includes all rasters (SpatExtent).")

    merge = method(_sprc.SpatRasterCollection.merge)
    mosaic = method(_sprc.SpatRasterCollection.mosaic)
    crop = method(_sprc.SpatRasterCollection.crop)
    impose = plain(_methods.impose)
    vrt = plain(_methods.vrt)

    @property
    def crs(self) -> str:
        """The coordinate reference system (WKT) of the first raster."""
        return self[0].crs if len(self) else ""

    @property
    def sources(self) -> list:
        """The data sources (file names) of each raster."""
        return [x.sources for x in self]
    add = method(_sprc.SpatRasterCollection.add)
    erase = method(_sprc.SpatRasterCollection.erase)


@public(_CppVectorCollection)
class SpatVectorCollection(SpatObject):
    """
    A collection of SpatVectors. Use :func:`tappa.svc` to create one.

    ``s[0]`` and ``s["name"]`` return a SpatVector; ``s[0:2]`` a SpatVectorCollection.
    Use ``pt.vect(s)`` to combine the geometries in a single SpatVector.
    """

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._ptr = svc(*args, **kwargs)._ptr

    def _set(self, value):
        value = [str(i) for i in value]
        if len(value) != len(self):
            raise ValueError("there must be one name for each SpatVector")
        self._ptr.setNames(value, False)

    def _get(self):
        n = list(self._ptr.names)
        return n + [""] * (len(self) - len(n))

    names = property(_get, _set, doc="The names of the SpatVectors.")

    @property
    def extent(self) -> Any:
        """The extent that includes all geometries (SpatExtent)."""
        import tappa as pt
        e = np.array([x.extent.vector for x in self])
        return pt.ext(e[:, 0].min(), e[:, 1].max(), e[:, 2].min(), e[:, 3].max())

    @property
    def crs(self) -> str:
        """The coordinate reference system (WKT) of the first SpatVector."""
        return self[0].crs if len(self) else ""

    def __len__(self) -> int:
        return int(self._ptr.size())

    def __bool__(self) -> bool:
        return True

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, key: Any) -> Any:
        n = len(self)
        if isinstance(key, str):
            if key not in self.names:
                raise KeyError(f"there is no SpatVector {key!r}")
            key = self.names.index(key)
        if isinstance(key, slice):
            key = list(range(*key.indices(n)))
        one = not isinstance(key, (list, tuple, np.ndarray))
        idx = [int(key)] if one else [int(i) for i in key]
        if any(not -n <= i < n for i in idx):
            raise IndexError(f"index out of range for a collection of length {n}")
        idx = [i % n for i in idx]
        if one:
            return wrap(messages(self._ptr.get(idx[0]), "svc"))
        # not self._ptr.subset; that returns all
        out = svc([self[i] for i in idx])
        out.names = [self.names[i] for i in idx]
        return out

    def __setitem__(self, i: int, value: Any) -> None:
        n = len(self)
        i = i + n if i < 0 else i
        if i == n:
            self._ptr.push_back(value._ptr)
        elif 0 <= i < n:
            self._ptr.replace(value._ptr, i)
        else:
            raise IndexError(f"index out of range for a collection of length {n}")

    def add(self, y: Any) -> None:
        """
        Add a SpatVector. This changes the object.

        Parameters
        ----------
        y : SpatVector
        """
        self._ptr.push_back(y._ptr)

    def project(self, y: Any, **kwargs: Any) -> "SpatVectorCollection":
        """
        Change the coordinate reference system of each SpatVector. See
        :meth:`tappa.SpatVector.project`.

        Returns
        -------
        SpatVectorCollection
        """
        out = svc([x.project(y, **kwargs) for x in self])
        out.names = self.names
        return out

    def plot(self, col: Any = None, ax: Any = None, main: str = "", **kwargs: Any) -> Any:
        """
        Plot all SpatVectors on one map.

        Parameters
        ----------
        col : sequence of str, optional
            A color for each SpatVector.
        ax : matplotlib Axes, optional
        main : str
            The title.
        **kwargs
            Additional arguments for :meth:`tappa.SpatVector.plot`

        Returns
        -------
        matplotlib Axes
        """
        col = [None if col is None else col[i % len(col)] for i in range(len(self))]
        for x, k in zip(self, col):
            ax = x.plot(col=k, ax=ax, main=main, **kwargs)
        e = self.extent
        dx, dy = 0.04 * (e.xmax - e.xmin), 0.04 * (e.ymax - e.ymin)
        ax.set_xlim(e.xmin - dx, e.xmax + dx)
        ax.set_ylim(e.ymin - dy, e.ymax + dy)
        return ax

    def __repr__(self) -> str:
        out = [f"SpatVectorCollection with {len(self)} SpatVector(s)"]
        for i, x in enumerate(self):
            nm = f" ({self.names[i]!r})" if self.names[i] else ""
            out.append(f"  [{i}]{nm}: {x.geomtype}, {x.nrow} geometries, {x.ncol} attributes")
        return "\n".join(out)


def svc(x: Any = None, *args: Any, layer: str = "", query: str = "", dialect: str = "",
        extent: Any = None, filter: Any = None) -> SpatVectorCollection:
    """
    Create a :class:`SpatVectorCollection`.

    Parameters
    ----------
    x : SpatVector, list of SpatVector, or str
        SpatVectors, or the name of a file. A file can have different types of
        geometries: there is one SpatVector for each type.
    *args : SpatVector
        More SpatVectors
    layer, query, dialect, extent, filter
        To read a part of a file; see :func:`tappa.vect`.

    Returns
    -------
    SpatVectorCollection
    """
    import tappa as pt
    if isinstance(x, str):
        from ._core.vect import _normalize_path
        e = [] if extent is None else list(pt.ext(extent))
        f = _CppVector() if filter is None else filter._ptr
        ptr = _CppVectorCollection(_normalize_path(x), layer, query, dialect, e, f)
        return wrap(messages(ptr, "svc"))
    names = None
    if isinstance(x, dict):
        names, x = list(x), list(x.values())
    elif x is None:
        x = []
    x = (list(x) if isinstance(x, (list, tuple, SpatVectorCollection)) else [x]) + list(args)
    ptr = _CppVectorCollection()
    for i in x:
        if type(i).__name__ != "SpatVector":
            raise TypeError(f"[svc] cannot add an object of type {type(i).__name__}")
        ptr.push_back(i._ptr)
    out = wrap(messages(ptr, "svc"))
    if names is not None:
        out.names = names
    return out


@public(_CppVectorProxy)
class SpatVectorProxy(SpatObject):
    """
    A file with vector data that has not been read. Use ``pt.vect(filename,
    proxy=True)`` to create one, and the method ``query`` to read a part of the
    file.
    """

    __slots__ = ()

    nrow = prop(lambda x: int(x.v.geom_count), doc="Number of geometries.")
    ncol = prop(lambda x: int(x.v.ncol()), doc="Number of attributes.")
    geomtype = prop(lambda x: x.v.type(), doc='"points", "lines" or "polygons"')
    names = prop(lambda x: list(x.v.names), doc="The names of the attributes.")
    extent = prop(lambda x: x.v.extent().deepcopy(), doc="The spatial extent (SpatExtent).")
    crs = prop(lambda x: x.v.get_crs("wkt"), doc="The coordinate reference system (WKT).")
    sources = prop(lambda x: _vector._sources(x.v), doc="The file name (and the name of the layer).")
    query = plain(_vector.query)

    def __len__(self) -> int:
        return self.nrow

    def __bool__(self) -> bool:
        return True
