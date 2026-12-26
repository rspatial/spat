"""SpatRasterDataset and SpatRasterCollection"""
from __future__ import annotations

from typing import Any

from ._core import sds as _sds, sprc as _sprc
from ._wrap import SpatObject, method, prop, public, unwrap, wrap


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
    make_vrt = method(_sprc.SpatRasterCollection.make_vrt)
    add = method(_sprc.SpatRasterCollection.add)
    erase = method(_sprc.SpatRasterCollection.erase)
