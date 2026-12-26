# API reference

Objects are created with a function in the {mod}`spat` module. Everything else
is a method or a property of these objects. This reference is generated from
the docstrings in the source code.

## Creating objects

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   spat.rast
   spat.vect
   spat.ext
   spat.sds
   spat.sprc
   spat.svc
   spat.netw
   spat.graticule
   spat.tessellate
```

## Classes

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   spat.SpatRaster
   spat.SpatVector
   spat.SpatExtent
   spat.SpatRasterDataset
   spat.SpatRasterCollection
   spat.SpatVectorCollection
   spat.SpatVectorProxy
   spat.SpatNetwork
   spat.PrincipalComponents
```

## Files

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   spat.describe
   spat.vector_layers
   spat.vrt
   spat.vrt_tiles
```

## Map elements

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   spat.north
   spat.sbar
   spat.halo
```

## Coordinates and windows

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   spat.distance_xy
   spat.distance_points
   spat.proj_pipelines
   spat.same_crs
   spat.focal_mat
```

## Options and libraries

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   spat.options
   spat.tmp_files
   spat.free_ram
   spat.lib_version
   spat.gdal_drivers
   spat.gdal_cache
   spat.get_gdal_config
   spat.set_gdal_config
   spat.clear_vsi_cache
   spat.proj_network
   spat.proj_paths
```
