# API reference

Objects are created with a function in the {mod}`tappa` module. Everything else
is a method or a property of these objects. This reference is generated from
the docstrings in the source code.

## Creating objects

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   tappa.rast
   tappa.vect
   tappa.ext
   tappa.sds
   tappa.sprc
   tappa.svc
   tappa.netw
   tappa.graticule
   tappa.tessellate
```

## Classes

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   tappa.SpatRaster
   tappa.SpatVector
   tappa.SpatExtent
   tappa.SpatRasterDataset
   tappa.SpatRasterCollection
   tappa.SpatVectorCollection
   tappa.SpatVectorProxy
   tappa.SpatNetwork
   tappa.PrincipalComponents
```

## Files

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   tappa.describe
   tappa.vector_layers
   tappa.vrt
   tappa.vrt_tiles
```

## Map elements

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   tappa.north
   tappa.sbar
   tappa.halo
```

## Coordinates and windows

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   tappa.distance_xy
   tappa.distance_points
   tappa.proj_pipelines
   tappa.same_crs
   tappa.focal_mat
```

## Options and libraries

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   tappa.options
   tappa.tmp_files
   tappa.free_ram
   tappa.lib_version
   tappa.gdal_drivers
   tappa.gdal_cache
   tappa.get_gdal_config
   tappa.set_gdal_config
   tappa.clear_vsi_cache
   tappa.proj_network
   tappa.proj_paths
```
