# From R terra to tappa

If you know R `terra`, you know most of tappa. The names, arguments and default
values are the same, with a few systematic differences.

## Rules

- **Methods, not functions.** `crop(r, e)` becomes `r.crop(e)`. Only functions
  that create an object (`rast`, `vect`, `ext`, `sds`, `sprc`) and a few helpers
  are in the `tappa` module.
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

In R, `set.names` and similar methods change the object in place. In tappa
`set_names` does not.

These properties can be assigned to:

- `SpatRaster`: `crs`, `extent`, `longnames`, `names`, `scoff`, `time`, `varnames`, `window`
- `SpatVector`: `crs`, `names`
- `SpatExtent`: 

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

`pt` is the module (`import tappa as pt`), `r` is a `SpatRaster`, `v` a
`SpatVector`, `e` a `SpatExtent`, and `s` a `SpatRasterDataset` or
`SpatRasterCollection`.

| R | Python |
|---|---|
| `activeCat` | `r.active_cat()` |
| `addCats` | `r.add_cats()` |
| `allNA` | `r.all_na()` |
| `anyNA` | `r.any_na()` |
| `as.array` | `r.as_array()` |
| `as.bool` | `r.as_bool()` |
| `as.data.frame` | `r.as_data_frame()`, `v.as_data_frame()` |
| `as.factor` | `r.as_factor()` |
| `as.int` | `r.as_int()` |
| `as.lines` | `r.as_lines()`, `v.as_lines()`, `e.as_lines()` |
| `as.logical` | `r.as_bool()` |
| `as.matrix` | `r.as_matrix()`, `e.as_matrix()` |
| `as.points` | `r.as_points()`, `v.as_points()`, `e.as_points()` |
| `as.polygons` | `r.as_polygons()`, `v.as_polygons()`, `e.as_polygons()` |
| `cellFromRowCol` | `r.cell_from_row_col()` |
| `cellFromXY` | `r.cell_from_xy()` |
| `cellSize` | `r.cell_size()` |
| `colFromCell` | `r.row_col_from_cell()` |
| `colFromX` | `r.col_from_x()` |
| `colMeans` | `r.col_means()` |
| `colSums` | `r.col_sums()` |
| `compareGeom` | `r.compare_geom()` |
| `convHull` | `v.hull()` |
| `costDist` | `r.cost_dist()` |
| `countNA` | `r.count_na()` |
| `crs` | `r.crs`, `v.crs`, `s.crs` |
| `datatype` | `r.datatype` |
| `deepcopy` | `r.copy()`, `v.copy()`, `e.copy()`, `s.copy()` |
| `droplevels` | `r.drop_levels()` |
| `ext` | `r.extent`, `v.extent`, `s.extent` |
| `extractRange` | `r.extract_range()` |
| `fillHoles` | `v.fill_holes()` |
| `flowAccumulation` | `r.flow_accumulation()` |
| `focal3D` | `r.focal3d()` |
| `focalMat` | `pt.focal_mat()` |
| `focalValues` | `r.focal_values()` |
| `forceCCW` | `v.force_ccw()` |
| `geomtype` | `v.geomtype` |
| `getTileExtents` | `r.get_tile_extents()` |
| `global` | `r.global_()` |
| `gridDist` | `r.grid_dist()` |
| `gridDistance` | `r.grid_dist()` |
| `has.colors` | `r.has_colors` |
| `has.time` | `r.has_time` |
| `has.z` | `v.has_z` |
| `hasMinMax` | `r.has_minmax` |
| `hasValues` | `r.has_values` |
| `inMemory` | `r.in_memory` |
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
| `longnames` | `r.longnames` |
| `makeNodes` | `v.make_nodes()` |
| `makeTiles` | `r.make_tiles()` |
| `makeValid` | `v.make_valid()` |
| `makeVRT` | `s.make_vrt()` |
| `mergeLines` | `v.merge_lines()` |
| `names` | `r.names`, `v.names`, `s.names` |
| `ncell` | `r.ncell` |
| `ncol` | `r.ncol`, `v.ncol`, `s.ncol` |
| `NIDP` | `r.nidp()` |
| `nlyr` | `r.nlyr`, `s.nlyr` |
| `noNA` | `r.no_na()` |
| `not.na` | `r.not_na()` |
| `nrow` | `r.nrow`, `v.nrow`, `s.nrow` |
| `nsrc` | `r.nsrc` |
| `origin` | `r.origin` |
| `plotRGB` | `r.plot_rgb()` |
| `rangeFill` | `r.range_fill()` |
| `rasterizeGeom` | `v.rasterize_geom()` |
| `readValues` | `r.read_values()` |
| `removeDupNodes` | `v.remove_dup_nodes()` |
| `res` | `r.res`, `s.res` |
| `rowColFromCell` | `r.row_col_from_cell()` |
| `rowFromCell` | `r.row_col_from_cell()` |
| `rowFromY` | `r.row_from_y()` |
| `rowMeans` | `r.row_means()` |
| `rowSums` | `r.row_sums()` |
| `scoff` | `r.scoff` |
| `selectHighest` | `r.select_highest()` |
| `selectRange` | `r.select_range()` |
| `set.cats` | `r.set_cats()` |
| `set.crs` | `r.set_crs()`, `v.set_crs()` |
| `set.names` | `r.set_names()`, `v.set_names()` |
| `set.values` | `r.set_values()`, `v.set_values()` |
| `set.window` | `r.set_window()` |
| `setMinMax` | `r.set_minmax()` |
| `setValues` | `r.set_values()`, `v.set_values()` |
| `sharedPaths` | `v.shared_paths()` |
| `simplifyGeom` | `v.simplify_geom()` |
| `sources` | `r.sources`, `s.sources` |
| `spatSample` | `r.spat_sample()`, `e.spat_sample()` |
| `surfArea` | `r.surf_area()` |
| `t` | `r.trans()`, `v.trans()` |
| `thinNodes` | `v.thin_nodes()` |
| `time` | `r.time` |
| `timeInfo` | `r.time_info` |
| `varnames` | `r.varnames` |
| `weighted.mean` | `r.weighted_mean()` |
| `where.max` | `r.where_max()` |
| `where.min` | `r.where_min()` |
| `which.lyr` | `r.which_lyr()` |
| `which.max` | `r.which_max()` |
| `which.min` | `r.which_min()` |
| `window` | `r.window` |
| `writeRaster` | `r.write()` |
| `writeStart` | `r.write_start()` |
| `writeStop` | `r.write_stop()` |
| `writeValues` | `r.write_values()` |
| `writeVector` | `v.write()` |
| `xFromCell` | `r.xy_from_cell()` |
| `xmax` | `r.xmax`, `v.xmax`, `e.xmax` |
| `xmin` | `r.xmin`, `v.xmin`, `e.xmin` |
| `xres` | `r.xres` |
| `xyFromCell` | `r.xy_from_cell()` |
| `yFromCell` | `r.xy_from_cell()` |
| `ymax` | `r.ymax`, `v.ymax`, `e.ymax` |
| `ymin` | `r.ymin`, `v.ymin`, `e.ymin` |
| `yres` | `r.yres` |

## Names that are the same

These are methods with the same name as in R:

`add`, `adjacent`, `aggregate`, `align`, `app`, `approximate`, `atan2`, `autocor`, `blocks`, `boundaries`, `buffer`, `catalyze`, `cats`, `cells`, `centroids`, `clamp`, `clamp_ts`, `classify`, `clearance`, `coltab`, `compare`, `concats`, `cover`, `crds`, `crop`, `crosstab`, `delaunay`, `diff`, `disagg`, `distance`, `divide`, `elongate`, `erase`, `expanse`, `extend`, `extract`, `flip`, `focal`, `freq`, `gaps`, `geom`, `hull`, `ifel`, `init`, `intersect`, `lapp`, `levels`, `lines`, `mask`, `match`, `mean`, `median`, `merge`, `minmax`, `modal`, `mosaic`, `nearby`, `nseg`, `patches`, `perim`, `pitfinder`, `plot`, `points`, `polys`, `proj_pipelines`, `project`, `quantile`, `rapp`, `rast`, `rasterize`, `rectify`, `relate`, `resample`, `rescale`, `rev`, `roll`, `rotate`, `round`, `sapp`, `scale`, `scale_linear`, `sds`, `segregate`, `shade`, `shift`, `sieve`, `snap`, `sort`, `spin`, `sprc`, `stdev`, `stretch`, `subset`, `subst`, `summary`, `symdif`, `tapp`, `terrain`, `tessellate`, `text`, `thin`, `thresh`, `tighten`, `tile_apply`, `trans`, `trim`, `union`, `update`, `values`, `vect`, `voronoi`, `width`, `xapp`, `zonal`.
