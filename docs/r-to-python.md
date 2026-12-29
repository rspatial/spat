# From R terra to spat

If you know R `terra`, you know most of spat. The names, arguments and default
values are the same, with a few systematic differences.

## Rules

- **Methods, not functions.** `crop(r, e)` becomes `r.crop(e)`. Only functions
  that create an object (`rast`, `vect`, `ext`, `sds`, `sprc`, `svc`, `netw`) and
  functions that do not have an object to work on are in the `spat` module.
- **snake_case.** Dots and capitals become underscores: `spatSample` is
  `spat_sample`, `as.polygons` is `as_polygons`, and the argument `na.rm` is
  `na_rm`. Class names (`SpatRaster`) are the same as in R.
- **Properties.** Simple attributes do not have parentheses: `r.nrow`,
  `r.names`, `r.crs`, `r.extent`.
- **Counting starts at 0.** That is the case for all rows, columns, cells,
  layers and geometries: the first layer is `r[[0]]`, and the first cell is 0.
- **NA** is `numpy.nan`.

## Changing an object

Methods return a new object and do not change the object that they are called
on. Assigning to a property changes the object itself.

| R | Python | |
|---|---|---|
| `names(r) <- c("a", "b")` | `r.names = ["a", "b"]` | changes `r` |
| `x <- setNames(r, c("a", "b"))` | `x = r.set_names(["a", "b"])` | `r` is not changed |
| `crs(r) <- "EPSG:4326"` | `r.crs = "EPSG:4326"` | changes `r` |
| `v$name <- 1:10` | `v["name"] = range(10)` | changes `v` |

In R, `set.names` and similar methods change the object in place. In spat
`set_names` does not.

These properties can be assigned to:

- `SpatRaster`: `crs`, `depth`, `depth_name`, `depth_unit`, `extent`, `longnames`, `na_flag`, `names`, `rgb`, `scoff`, `time`, `units`, `varnames`, `window`
- `SpatVector`: `crs`, `names`
- `SpatRasterDataset`: `longnames`, `names`, `time`, `units`, `varnames`
- `SpatRasterCollection`: `names`

## Operators

| R | Python |
|---|---|
| `r[[1]]`, `r[["name"]]` | `r[[0]]`, `r["name"]` |
| `v[1:2, ]` | `v[0:2]` |
| `v$name` | `v["name"]` |
| `!r`, `r & s`, `r \| s` | `~r`, `r & s`, `r \| s` |
| `r^2`, `r %/% 2`, `r %% 2` | `r**2`, `r // 2`, `r % 2` |
| `ifel(r > 5, r, NA)` | `(r > 5).ifel(r, np.nan)` |
| `nlyr(r)`, `nrow(v)` | `len(r)`, `len(v)` |

Use parentheses with `&` and `|`: `(r > 1) & (r < 5)`.

## Names that are different

`spat` is the module (`import spat`), `r` is a `SpatRaster`, `v` a
`SpatVector`, `e` a `SpatExtent`, `n` a `SpatNetwork`, and `s` a collection:
`SpatRasterDataset`, `SpatRasterCollection`, or `SpatVectorCollection`.

| R | Python |
|---|---|
| `activeCat` | `r.active_cat()` |
| `addCats` | `r.add_cats()` |
| `all.equal` | `r.all_equal()` |
| `allNA` | `r.all_na()` |
| `anyNA` | `r.any_na()` |
| `as.array` | `r.as_array()`, `s.as_array()` |
| `as.arrows` | `r.as_arrows()` |
| `as.bool` | `r.as_bool()` |
| `as.contour` | `r.as_contour()` |
| `as.data.frame` | `r.as_data_frame()`, `v.as_data_frame()` |
| `as.factor` | `r.as_factor()` |
| `as.int` | `r.as_int()` |
| `as.lines` | `r.as_lines()`, `v.as_lines()`, `e.as_lines()` |
| `as.logical` | `r.as_bool()` |
| `as.matrix` | `r.as_matrix()`, `e.as_matrix()` |
| `as.points` | `r.as_points()`, `v.as_points()`, `e.as_points()` |
| `as.polygons` | `r.as_polygons()`, `v.as_polygons()`, `e.as_polygons()` |
| `bestMatch` | `r.best_match()` |
| `categories` | `r.set_cats()` |
| `cellFromRowCol` | `r.cell_from_row_col()` |
| `cellFromRowColCombine` | `r.cell_from_row_col_combine()` |
| `cellFromXY` | `r.cell_from_xy()` |
| `cellSize` | `r.cell_size()` |
| `cleanGeom` | `v.clean_geom()` |
| `clearVSIcache` | `spat.clear_vsi_cache()` |
| `colFromCell` | `r.col_from_cell()` |
| `colFromX` | `r.col_from_x()` |
| `colMeans` | `r.col_means()` |
| `colSums` | `r.col_sums()` |
| `combineGeoms` | `v.combine_geoms()` |
| `combineLevels` | `r.combine_levels()` |
| `compareGeom` | `r.compare_geom()` |
| `convHull` | `v.hull()` |
| `costDist` | `r.cost_dist()` |
| `countNA` | `r.count_na()` |
| `crs` | `r.crs`, `v.crs`, `s.crs`, `n.crs` |
| `datatype` | `r.datatype`, `v.datatype` |
| `deepcopy` | `r.copy()`, `v.copy()`, `e.copy()`, `s.copy()`, `n.copy()` |
| `depth` | `r.depth` |
| `depthName` | `r.depth_name` |
| `depthUnit` | `r.depth_unit` |
| `describe` | `spat.describe()`, `r.describe()` |
| `distValues` | `r.dist_values()` |
| `droplevels` | `r.drop_levels()` |
| `emptyGeoms` | `v.empty_geoms()` |
| `ext` | `r.extent`, `v.extent`, `s.extent`, `n.extent` |
| `extractAlong` | `r.extract_along()` |
| `extractRange` | `r.extract_range()` |
| `fileBlocksize` | `r.file_blocksize` |
| `fillHoles` | `r.fill_holes()`, `v.fill_holes()` |
| `fillTime` | `r.fill_time()` |
| `flowAccumulation` | `r.flow_accumulation()` |
| `flowDir` | `r.flow_dir()` |
| `focal3D` | `r.focal3d()` |
| `focalMat` | `spat.focal_mat()` |
| `focalPairs` | `r.focal_pairs()` |
| `focalReg` | `r.focal_reg()` |
| `focalValues` | `r.focal_values()` |
| `forceCCW` | `v.force_ccw()` |
| `free_RAM` | `spat.free_ram()` |
| `gdalCache` | `spat.gdal_cache()` |
| `geomtype` | `v.geomtype` |
| `getGDALconfig` | `spat.get_gdal_config()` |
| `getTileExtents` | `r.get_tile_extents()` |
| `global` | `r.global_()` |
| `graticule` | `spat.graticule()` |
| `gridDist` | `r.grid_dist()` |
| `gridDistance` | `r.grid_dist()` |
| `halo` | `spat.halo()` |
| `has.colors` | `r.has_colors` |
| `has.geoloc` | `r.has_geoloc` |
| `has.RGB` | `r.has_rgb` |
| `has.time` | `r.has_time` |
| `has.z` | `v.has_z` |
| `hasMinMax` | `r.has_minmax` |
| `hasValues` | `r.has_values` |
| `inMemory` | `r.in_memory` |
| `interpIDW` | `r.interp_idw()` |
| `interpNear` | `r.interp_near()` |
| `is.bool` | `r.is_bool` |
| `is.empty` | `v.is_empty`, `e.is_empty` |
| `is.factor` | `r.is_factor` |
| `is.flipped` | `r.is_flipped` |
| `is.int` | `r.is_int` |
| `is.lines` | `v.is_lines` |
| `is.lonlat` | `r.is_lonlat`, `v.is_lonlat` |
| `is.num` | `r.is_num` |
| `is.points` | `v.is_points` |
| `is.polygons` | `v.is_polygons` |
| `is.related` | `r.is_related()`, `v.is_related()`, `e.is_related()` |
| `is.rotated` | `r.is_rotated` |
| `is.valid` | `v.is_valid()`, `e.is_valid` |
| `isFALSE` | `r.is_false()` |
| `isTRUE` | `r.is_true()` |
| `layerCor` | `r.layer_cor()` |
| `libVersion` | `spat.lib_version()` |
| `linearUnits` | `r.linear_units`, `v.linear_units` |
| `longnames` | `r.longnames`, `s.longnames` |
| `makeNodes` | `v.make_nodes()` |
| `makeTiles` | `r.make_tiles()` |
| `makeValid` | `v.make_valid()` |
| `mergeLines` | `v.merge_lines()` |
| `mergeTime` | `s.merge_time()` |
| `na.omit` | `v.na_omit()` |
| `NAflag` | `r.na_flag` |
| `names` | `r.names`, `v.names`, `s.names` |
| `ncell` | `r.ncell` |
| `ncol` | `r.ncol`, `v.ncol`, `s.ncol` |
| `net_directed` | `n.net_directed` |
| `net_nedges` | `n.net_nedges` |
| `net_nnodes` | `n.net_nnodes` |
| `net_weights` | `n.net_weights` |
| `netw` | `spat.netw()` |
| `NIDP` | `r.nidp()` |
| `nlyr` | `r.nlyr`, `s.nlyr` |
| `noNA` | `r.no_na()` |
| `normalize.longitude` | `v.normalize_longitude()` |
| `north` | `spat.north()` |
| `not.na` | `r.not_na()` |
| `nrow` | `r.nrow`, `v.nrow`, `s.nrow` |
| `nsrc` | `r.nsrc` |
| `origin` | `r.origin` |
| `plotRGB` | `r.plot_rgb()` |
| `proj_pipelines` | `spat.proj_pipelines()` |
| `projNetwork` | `spat.proj_network()` |
| `projPaths` | `spat.proj_paths()` |
| `rangeFill` | `r.range_fill()` |
| `rast` | `spat.rast()` |
| `rasterizeGeom` | `v.rasterize_geom()` |
| `rasterizeWin` | `v.rasterize_win()` |
| `readValues` | `r.read_values()`, `s.read_values()` |
| `removeDupNodes` | `v.remove_dup_nodes()` |
| `res` | `r.res`, `s.res` |
| `RGB` | `r.rgb` |
| `rowColCombine` | `r.row_col_combine()` |
| `rowColFromCell` | `r.row_col_from_cell()` |
| `rowFromCell` | `r.row_from_cell()` |
| `rowFromY` | `r.row_from_y()` |
| `rowMeans` | `r.row_means()` |
| `rowSums` | `r.row_sums()` |
| `same.crs` | `spat.same_crs()` |
| `sbar` | `spat.sbar()` |
| `scoff` | `r.scoff` |
| `sds` | `spat.sds()` |
| `selectHighest` | `r.select_highest()` |
| `selectRange` | `r.select_range()` |
| `selectSize` | `v.select_size()` |
| `set.cats` | `r.set_cats()` |
| `set.crs` | `r.set_crs()`, `v.set_crs()` |
| `set.names` | `r.set_names()`, `v.set_names()` |
| `set.RGB` | `r.set_rgb()` |
| `set.values` | `r.set_values()`, `v.set_values()` |
| `set.window` | `r.set_window()` |
| `setGDALconfig` | `spat.set_gdal_config()` |
| `setMinMax` | `r.set_minmax()` |
| `setValues` | `r.set_values()`, `v.set_values()` |
| `sharedPaths` | `v.shared_paths()` |
| `shortestPath` | `n.shortest_path()` |
| `simplifyGeom` | `v.simplify_geom()` |
| `simplifyLevels` | `r.simplify_levels()` |
| `size` | `r.size` |
| `snapTo` | `v.snap_to()` |
| `sources` | `r.sources`, `v.sources`, `s.sources` |
| `spatSample` | `r.spat_sample()`, `v.spat_sample()`, `e.spat_sample()` |
| `sprc` | `spat.sprc()` |
| `surfArea` | `r.surf_area()` |
| `svc` | `spat.svc()` |
| `t` | `r.trans()`, `v.trans()` |
| `terraOptions` | `spat.options()` |
| `tessellate` | `spat.tessellate()`, `r.tessellate()`, `v.tessellate()`, `e.tessellate()` |
| `thinNodes` | `v.thin_nodes()` |
| `time` | `r.time`, `s.time` |
| `timeInfo` | `r.time_info`, `s.time_info` |
| `tmpFiles` | `spat.tmp_files()` |
| `toMemory` | `r.to_memory()`, `s.to_memory()` |
| `units` | `r.units`, `s.units` |
| `varnames` | `r.varnames`, `s.varnames` |
| `vect` | `spat.vect()` |
| `vector_layers` | `spat.vector_layers()` |
| `vrt` | `spat.vrt()`, `s.vrt()` |
| `vrt_tiles` | `spat.vrt_tiles()` |
| `weighted.mean` | `r.weighted_mean()` |
| `where.max` | `r.where_max()` |
| `where.min` | `r.where_min()` |
| `which.lyr` | `r.which_lyr()` |
| `which.max` | `r.which_max()` |
| `which.min` | `r.which_min()` |
| `window` | `r.window` |
| `writeCDF` | `r.write_cdf()`, `s.write_cdf()` |
| `writeNetwork` | `n.write_network()` |
| `writeRaster` | `r.write()` |
| `writeStart` | `r.write_start()` |
| `writeStop` | `r.write_stop()` |
| `writeValues` | `r.write_values()` |
| `writeVector` | `v.write()` |
| `xFromCell` | `r.x_from_cell()` |
| `xFromCol` | `r.x_from_col()` |
| `xmax` | `r.xmax`, `v.xmax`, `e.xmax` |
| `xmin` | `r.xmin`, `v.xmin`, `e.xmin` |
| `xres` | `r.xres` |
| `xyFromCell` | `r.xy_from_cell()` |
| `yFromCell` | `r.y_from_cell()` |
| `yFromRow` | `r.y_from_row()` |
| `ymax` | `r.ymax`, `v.ymax`, `e.ymax` |
| `ymin` | `r.ymin`, `v.ymin`, `e.ymin` |
| `yres` | `r.yres` |

A few arguments and methods end with an underscore, because the name has a
meaning in Python: `r.global_()`, and the arguments `from_` and `lambda_`.

## Names that are the same

These are methods with the same name as in R:

`add`, `adjacent`, `aggregate`, `agitate`, `align`, `animate`, `app`, `approximate`, `atan2`, `autocor`, `barplot`, `blocks`, `boundaries`, `boxplot`, `buffer`, `cartogram`, `catalyze`, `cats`, `cells`, `centroids`, `chunk`, `clamp`, `clamp_ts`, `classify`, `clearance`, `colorize`, `coltab`, `compare`, `concats`, `contour`, `cover`, `crds`, `crop`, `crosstab`, `delaunay`, `densify`, `density`, `diff`, `direction`, `disagg`, `distance`, `divide`, `dots`, `elongate`, `erase`, `expanse`, `extend`, `extract`, `flip`, `focal`, `freq`, `furdist`, `gaps`, `geoloc`, `geom`, `hist`, `hull`, `identical`, `ifel`, `image`, `impose`, `inext`, `init`, `inset`, `interpolate`, `intersect`, `k_means`, `lapp`, `levels`, `lines`, `mask`, `match`, `mean`, `median`, `mem_info`, `merge`, `meta`, `metags`, `minmax`, `modal`, `mosaic`, `nany`, `nearby`, `nearest`, `net_edges`, `net_nodes`, `nseg`, `pairs`, `panel`, `patches`, `perim`, `persp`, `pitfiller`, `pitfinder`, `plot`, `points`, `polys`, `prcomp`, `predict`, `princomp`, `project`, `quantile`, `query`, `rapp`, `rasterize`, `rectify`, `regress`, `relate`, `resample`, `rescale`, `rev`, `roll`, `rotate`, `round`, `sapp`, `scale`, `scale_linear`, `segregate`, `shade`, `shift`, `sieve`, `snap`, `sort`, `spin`, `split`, `stdev`, `stretch`, `subset`, `subst`, `summary`, `symdif`, `tapp`, `terrain`, `text`, `thin`, `thresh`, `tighten`, `tile_apply`, `trans`, `trim`, `union`, `unique`, `update`, `values`, `viewshed`, `voronoi`, `watershed`, `width`, `xapp`, `zonal`, `zoom`.

## Replacing values

| R | Python |
|---|---|
| `r[r > 10] <- NA` | `r[r > 10] = float("nan")` |
| `r[5] <- 1`; `r[2, 3] <- 1` | `r[4] = 1`; `r[1, 2] = 1` |
| `r[c(1, 3)] <- 1` | `r = r.set_values(1, cells=[0, 2])` |
| `r$name <- x`; `r[["name"]] <- x` | `r["name"] = x` |
| `r[[1]] <- x` | `r[[0]] = x` |
| `v$name <- x` | `v["name"] = x` |
| `autocor(v$name, w)` | `v.autocor("name", w)` |

## Models

`r.predict(model)` uses `model.predict(data)`, as in scikit-learn, where `data` is
a DataFrame with a column for each layer. For other models, use an argument `fun`:

```python
r.predict(m, lambda m, d: m.predict_proba(d), na_rm=True)
```

`regress` uses all variables by default. Using a formula requires the `patsy`
package. `write_cdf` requires `netCDF4`.

## Writing files

All methods that have argument `filename` also have `wopt`, with the options for
writing the file. It is a `dict` instead of a `list`.

```python
r.crop(v, filename="a.tif", overwrite=True,
       wopt={"datatype": "INT2S", "gdal": ["COMPRESS=DEFLATE"], "names": "elev"})
```

With `write` these can also be used directly: `r.write("a.tif", datatype="INT2S")`.

## Save and share objects

All objects can be used with `pickle`, and therefore with `multiprocessing`,
`dask`, and similar tools. This replaces `wrap`, `serialize` and `saveRDS`.

```python
import pickle
b = pickle.dumps(r)
r = pickle.loads(b)
```

As with `serialize` in R, the cell values are only included if they are in
memory. If they are in a file, the pickle has the (absolute) name of the file.
Use `r.to_memory()` first if the file may not be available later; for example,
if it is a temporary file. Use `r.write()` and `v.write()` for long-term storage.

## Not available

| R | Instead |
|---|---|
| `plet` | save the data, and use a package such as `folium` |
| `click`, `draw`, `sel` | - |
| `map.pal` | the matplotlib color maps |
| `add_legend`, `add_grid`, `add_box`, ... | the methods of the matplotlib `Axes` that `plot` returns |
| `focalCpp` | - |
| `head`, `tail` | `v[0:6].values()` |
| `cbind` | `v["name"] = values`, `v.merge(d)` |
| `ar_info` | `spat.describe()` |
