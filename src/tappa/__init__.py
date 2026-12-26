"""
tappa — spatial data analysis with raster and vector data.

tappa is the Python version of the R package terra, and uses the same C++ code.

Create objects with these functions:

* :func:`rast` — a :class:`SpatRaster` (raster data)
* :func:`vect` — a :class:`SpatVector` (points, lines or polygons)
* :func:`ext` — a :class:`SpatExtent`
* :func:`sds` — a :class:`SpatRasterDataset` (rasters with the same geometry)
* :func:`sprc` — a :class:`SpatRasterCollection` (rasters with any geometry)

Everything else is a method or a property of these objects::

    import tappa as pt

    r = pt.rast("elev.tif")
    v = pt.vect("lux.shp")
    r.nrow, r.names, r.crs                  # properties
    x = r.crop(v).mask(v).aggregate(2)      # methods return a new object
    x.write("result.tif")

Conventions
-----------
* Names are in snake_case. The name in R terra, with dots and capitals replaced
  by underscores: ``spatSample`` is ``spat_sample``, ``as.polygons`` is
  ``as_polygons``.
* Indices (of cells, rows, columns, layers, geometries) start at 0.
* Default arguments are the same as in R terra.
"""

from ._core.crs import proj_pipelines as _proj_pipelines
from ._core.distance import distance_points as _distance_points, distance_xy as _distance_xy
from ._core.extent import ext as _ext
from ._core.focal import focal_mat as _focal_mat
from ._core.rast import rast as _rast
from ._core.sds import sds as _sds
from ._core.sprc import sprc as _sprc
from ._core.tessellate import tessellate as _tessellate
from ._core.vect import vect as _vect
from ._wrap import function as _function
from .collections import SpatRasterCollection, SpatRasterDataset
from .extent import SpatExtent
from .raster import SpatRaster
from .vector import SpatVector

rast = _function(_rast)
vect = _function(_vect)
ext = _function(_ext)
sds = _function(_sds)
sprc = _function(_sprc)

# functions that do not have a spatial object as input
focal_mat = _function(_focal_mat)
distance_xy = _function(_distance_xy)
distance_points = _function(_distance_points)
proj_pipelines = _function(_proj_pipelines)
tessellate = _function(_tessellate)  # of the globe; also a method

__version__ = "0.2.0"

__all__ = [
    "rast", "vect", "ext", "sds", "sprc",
    "SpatRaster", "SpatVector", "SpatExtent",
    "SpatRasterDataset", "SpatRasterCollection",
    "focal_mat", "distance_xy", "distance_points", "proj_pipelines",
    "tessellate",
]
