"""
spat — spatial data analysis with raster and vector data.

spat is the Python version of the R package terra, and uses the same C++ code.

Create objects with these functions:

* :func:`rast` — a :class:`SpatRaster` (raster data)
* :func:`vect` — a :class:`SpatVector` (points, lines or polygons)
* :func:`ext` — a :class:`SpatExtent`
* :func:`sds` — a :class:`SpatRasterDataset` (rasters with the same geometry)
* :func:`sprc` — a :class:`SpatRasterCollection` (rasters with any geometry)
* :func:`svc` — a :class:`SpatVectorCollection`
* :func:`netw` — a :class:`SpatNetwork`

Everything else is a method or a property of these objects::

    import spat

    r = spat.rast("elev.tif")
    v = spat.vect("lux.shp")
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
from ._methods import library as _library, maps as _maps
from ._methods.model import PrincipalComponents
from .collections import (
    SpatRasterCollection, SpatRasterDataset, SpatVectorCollection, SpatVectorProxy, svc,
)
from .extent import SpatExtent
from .network import SpatNetwork, netw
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

graticule = _function(_library.graticule)
same_crs = _library.same_crs

# files
describe = _library.describe
vector_layers = _library.vector_layers
vrt = _library.vrt
vrt_tiles = _library.vrt_tiles

# add to a map
north = _maps.north
sbar = _maps.sbar
halo = _maps.halo

# options and libraries
options = _library.options
tmp_files = _library.tmp_files
free_ram = _library.free_ram
lib_version = _library.lib_version
gdal_drivers = _library.gdal_drivers
gdal_cache = _library.gdal_cache
get_gdal_config = _library.get_gdal_config
set_gdal_config = _library.set_gdal_config
clear_vsi_cache = _library.clear_vsi_cache
proj_network = _library.proj_network
proj_paths = _library.proj_paths

__version__ = "0.3.0"

__all__ = [
    "rast", "vect", "ext", "sds", "sprc", "svc", "netw",
    "SpatRaster", "SpatVector", "SpatExtent",
    "SpatRasterDataset", "SpatRasterCollection",
    "SpatVectorCollection", "SpatVectorProxy", "SpatNetwork", "PrincipalComponents",
    "focal_mat", "distance_xy", "distance_points", "proj_pipelines",
    "tessellate", "graticule", "same_crs",
    "describe", "vector_layers", "vrt", "vrt_tiles",
    "north", "sbar", "halo",
    "options", "tmp_files", "free_ram", "lib_version", "gdal_drivers", "gdal_cache",
    "get_gdal_config", "set_gdal_config", "clear_vsi_cache", "proj_network", "proj_paths",
]


def _bundled_data() -> None:
    """Wheels include the PROJ and GDAL data files that match their libraries"""
    from pathlib import Path

    from . import _terra

    share = Path(__file__).parent / "share"
    if (share / "proj" / "proj.db").exists():
        for with_proj in (True, False):
            _terra.set_proj_paths([str(share / "proj")], with_proj)
    if (share / "gdal").is_dir():
        _terra.gdal_setconfig("GDAL_DATA", str(share / "gdal"))


def _temporary_directory() -> None:
    """Temporary files are removed when the session ends"""
    import shutil
    import tempfile
    from multiprocessing.util import Finalize  # also works for child processes

    from . import _terra

    d = tempfile.mkdtemp(prefix="spat_")
    _terra.default_options().tempdir = d
    Finalize(None, shutil.rmtree, args=(d,), kwargs={"ignore_errors": True}, exitpriority=0)


_bundled_data()
_temporary_directory()
