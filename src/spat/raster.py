"""SpatRaster"""
from __future__ import annotations

from typing import Any


from ._core import (
    aggregate as _aggregate,
    app as _app,
    arith as _arith,
    cells as _cells,
    coerce as _coerce,
    crosstab as _crosstab,
    crs as _crs,
    distance as _distance,
    extract as _extract,
    flow_accumulation as _flow_accumulation,
    focal as _focal,
    freq as _freq,
    generics as _generics,
    init as _init,
    levels as _levels,
    math as _math,
    merge as _merge,
    names as _names,
    pitfinder as _pitfinder,
    plot as _plot,
    rasterize as _rasterize,
    relate as _relate,
    sample as _sample,
    spatvec as _spatvec,
    stats as _stats,
    subset as _subset,
    tessellate as _tessellate,
    tile_apply as _tile_apply,
    time as _time,
    values as _values,
    window as _window,
    write as _write,
    zonal as _zonal,
)
from ._core.rast import rast as _rast
from ._terra import SpatRaster as _CppRaster
from ._methods import (
    local as _local,
    maps as _maps,
    metadata as _metadata,
    model as _model,
    ncdf as _ncdf,
    raster as _raster,
    zonal as _zonal_methods,
)
from ._wrap import SpatObject, method, plain, prop, public, unwrap, wrap


def _operator(oper: str, reverse: bool = False):
    def op(self, other):
        return wrap(_arith._rast_binop(self._ptr, unwrap(other), oper, reverse))
    return op


def _logical(oper: str):
    def op(self, other):
        return wrap(_arith._rast_logic_op(self._ptr, unwrap(other), oper))
    return op


def _set_crs(x, value):
    """
    Return a copy with another coordinate reference system. This does not
    transform the coordinates; use ``project`` for that.
    """
    return _crs.crs(x.deepcopy(), value if value is not None else "")


def _set_extent(x, value):
    from ._core.extent import ext
    x.extent = ext(value)


def _get_window(x):
    return x.extent if any(x.hasWindow()) else None


@public(_CppRaster)
class SpatRaster(SpatObject):
    """
    Raster data: a grid with one or more layers. Use :func:`spat.rast` to
    create a SpatRaster or to open a file.

    * ``r[[0]]``, ``r[["name"]]``, ``r[[0, 2]]`` select layers.
    * ``r[cell]`` and ``r[row, col]`` return the values of a cell.
    * Arithmetic, comparison and logical operators work cell by cell.

    All indices start at 0. Methods return a new object. Assigning to a property,
    such as ``r.names = ["a"]`` or ``r.crs = "EPSG:4326"``, changes the object.
    """

    __slots__ = ()

    def __init__(self, x: Any = None, **kwargs: Any) -> None:
        kwargs = {k: unwrap(v) for k, v in kwargs.items()}
        self._ptr = _rast(unwrap(x), **kwargs)

    # ── geometry ────────────────────────────────────────────────────────────

    nrow = prop(_generics.nrow)
    ncol = prop(_generics.ncol)
    nlyr = prop(_generics.nlyr)
    ncell = prop(_generics.ncell)
    nsrc = prop(lambda x: int(x.nsrc()), doc="Number of data sources.")
    res = prop(lambda x: list(x.res()), doc="Spatial resolution: ``[x, y]``")
    xres = prop(lambda x: x.xres(), doc="Resolution of the columns.")
    yres = prop(lambda x: x.yres(), doc="Resolution of the rows.")
    origin = prop(lambda x: list(x.origin), doc="The coordinates of the point of origin.")
    extent = prop(lambda x: x.extent.deepcopy(), _set_extent, doc="The spatial extent (SpatExtent).")
    xmin = prop(lambda x: x.extent.vector[0], doc="Smallest x coordinate.")
    xmax = prop(lambda x: x.extent.vector[1], doc="Largest x coordinate.")
    ymin = prop(lambda x: x.extent.vector[2], doc="Smallest y coordinate.")
    ymax = prop(lambda x: x.extent.vector[3], doc="Largest y coordinate.")
    crs = prop(lambda x: x.get_crs("wkt"), _set_crs, doc="The coordinate reference system (WKT).")
    set_crs = method(_set_crs)
    get_crs = method(_crs.get_crs)
    is_lonlat = prop(lambda x: bool(x.isLonLat()), doc="Is the CRS longitude/latitude?")
    is_rotated = prop(_generics.is_rotated)
    is_flipped = prop(_generics.is_flipped)
    compare_geom = method(_values.compare_geom)
    all_equal = plain(_raster.all_equal)
    identical = plain(_raster.identical)
    size = prop(lambda x: int(x.size()), doc="The number of values: cells times layers.")
    linear_units = prop(_metadata._linear_units, doc=(
        "The size of the unit of the coordinate reference system in m; for example 1000 if the "
        "coordinates are in km. It is 0 for longitude/latitude, and NaN if it is not known."))

    # ── names and other metadata ────────────────────────────────────────────

    names = prop(_names.names, _names._set_names_inplace, doc="The names of the layers.")
    set_names = method(_names._set_names_rast)
    varnames = prop(_names.varnames, _names.set_varnames)
    set_varnames = method(_names.set_varnames)
    longnames = prop(_names.longnames, _names.set_longnames)
    set_longnames = method(_names.set_longnames)

    sources = prop(_values.sources)
    has_values = prop(_values.has_values)
    in_memory = prop(_values.in_memory)
    datatype = prop(lambda x: list(x.dataType), doc="The data type of each data source, such as ``INT2S``.")
    is_bool = prop(_arith.is_bool_rast)
    is_int = prop(_arith.is_int_rast)
    is_num = prop(_arith.is_num_rast)
    is_factor = prop(_levels.is_factor)
    scoff = prop(_generics.scoff, _generics.set_scoff)
    set_scoff = method(_generics.set_scoff)

    time = prop(_time.get_time, _time.set_time, doc="The time of each layer.")
    get_time = method(_time.get_time)
    set_time = method(_time.set_time)
    has_time = prop(_time.has_time)
    time_info = prop(_time.time_info)

    window = prop(_get_window, _window.set_window, doc="The active window (SpatExtent), or None.")
    has_window = prop(lambda x: any(x.hasWindow()), doc="Is there an active window?")
    set_window = method(_window.set_window)
    remove_window = method(_window.remove_window)

    has_minmax = prop(_values.has_min_max)
    minmax = method(_values.min_max)
    set_minmax = method(_values.set_min_max)

    units = prop(_metadata._get_units, _metadata._set_units, doc="The unit of the values of each layer.")
    depth = prop(_metadata._get_depth, _metadata._set_depth,
                 doc="The depth (or elevation) of each layer; or None.")
    depth_name = prop(lambda x: x.getDepthName(), _metadata._set_depth_name,
                      doc="The name of the depth dimension.")
    depth_unit = prop(lambda x: x.getDepthUnit(), _metadata._set_depth_unit,
                      doc="The unit of depth.")
    fill_time = plain(_raster.fill_time)

    meta = plain(_metadata.meta)
    metags = plain(_metadata.metags)
    set_metags = plain(_metadata.set_metags)
    describe = plain(_metadata.describe)
    source_info = plain(_metadata.source_info)
    file_blocksize = prop(_metadata._file_blocksize, doc=(
        "The number of rows and columns of the blocks in the file of each layer."))
    has_geoloc = prop(_metadata._has_geoloc, doc="Do the data sources have geolocation arrays?")
    geoloc = plain(_metadata.geoloc)
    na_flag = prop(_raster._get_na_flag, _raster._set_na_flag, doc=(
        "The number that represents a missing value in the file of each data source. Set this if "
        "the file does not have this information (correctly)."))

    # ── values ──────────────────────────────────────────────────────────────

    values = method(_values.values)
    set_values = method(_values.set_values)
    focal_values = method(_values.focal_values)
    init = method(_init.init)
    as_array = method(_coerce.as_array)
    as_matrix = method(_coerce.as_matrix)
    as_data_frame = method(_coerce.as_data_frame)
    subset = method(_subset._subset_rast)
    add = plain(_raster.add)
    split = plain(_raster.split)
    to_memory = plain(_raster.to_memory)
    unique = plain(_raster.unique)

    def __getitem__(self, key: Any) -> Any:
        return wrap(_subset._spatraster_getitem(self._ptr, key))

    def __setitem__(self, key: Any, value: Any) -> None:
        self._ptr = _subset._spatraster_setitem(self._ptr, unwrap(key), unwrap(value))

    def __len__(self) -> int:
        return self.nlyr

    def __iter__(self):
        """Iterate over the layers."""
        for i in range(self.nlyr):
            yield self[[i]]

    def __bool__(self) -> bool:
        raise ValueError("The truth value of a SpatRaster is ambiguous.")

    # ── change the geometry ─────────────────────────────────────────────────

    crop = method(_generics.crop)
    extend = method(_window.extend)
    trim = method(_generics.trim)
    aggregate = method(_aggregate._aggregate_rast)
    disagg = method(_aggregate.disagg)
    resample = method(_generics.resample)
    project = method(_generics._project_raster)
    rectify = method(_generics.rectify)
    rescale = method(_generics.rescale)
    shift = method(_generics.shift)
    flip = method(_generics.flip)
    rotate = method(_generics.rotate)
    trans = method(_generics.trans)
    rev = method(_generics.rev_raster)
    merge = method(_merge.merge)
    mosaic = method(_merge.mosaic)
    intersect = method(_generics._intersect_rast)
    tighten = method(_generics.tighten)

    # ── change values ───────────────────────────────────────────────────────

    mask = method(_generics.mask)
    cover = method(_generics.cover)
    classify = method(_generics.classify)
    subst = method(_generics.subst)
    clamp = method(_generics.clamp)
    clamp_ts = method(_generics.clamp_ts)
    ifel = method(_math.ifel)
    segregate = method(_generics.segregate)
    stretch = method(_generics.stretch)
    scale = method(_generics.scale_raster)
    scale_linear = method(_generics.scale_linear)
    range_fill = method(_generics.range_fill)
    approximate = method(_generics.approximate)
    select_range = method(_generics.select_range)
    select_highest = method(_generics.select_highest)
    sort = method(_generics.sort_raster)
    thresh = method(_generics.thresh)
    divide = method(_generics.divide)
    is_in = method(_stats.is_in)
    match = method(_stats.match_rast)
    fill_holes = plain(_raster.fill_holes)

    # ── math and summaries across layers ────────────────────────────────────

    math = method(_math.math)
    log = method(_math.log)
    sqrt = method(_math.sqrt)
    abs = method(_math.abs_)
    ceiling = method(_math.ceiling)
    floor = method(_math.floor)
    round = method(_math.round_)
    cumsum = method(_math.cumsum)
    cumprod = method(_math.cumprod)
    cummax = method(_math.cummax)
    cummin = method(_math.cummin)
    atan2 = method(_generics.atan_2)
    diff = method(_generics.diff_raster)
    roll = method(_generics.roll)

    sum = method(_arith.rast_sum)
    mean = method(_arith.rast_mean)
    min = method(_arith.rast_min)
    max = method(_arith.rast_max)
    median = method(_arith.rast_median)
    modal = method(_arith.rast_modal)
    stdev = method(_arith.stdev_rast)
    quantile = method(_generics.quantile_raster)
    weighted_mean = method(_generics.weighted_mean)
    nany = plain(_raster.nany)
    which_max = method(_arith.which_max)
    which_min = method(_arith.which_min)
    which_lyr = method(_arith.which_lyr)
    compare = method(_arith.compare_rast)
    logic = method(_arith.logic_rast_fn)

    # ── missing values and types ────────────────────────────────────────────

    is_na = method(_arith.is_na)
    not_na = method(_arith.not_na)
    is_nan = method(_arith.is_nan)
    is_finite = method(_arith.is_finite)
    is_infinite = method(_arith.is_infinite)
    is_true = method(_arith.is_true)
    is_false = method(_arith.is_false)
    any_na = method(_arith.any_na)
    all_na = method(_arith.all_na)
    no_na = method(_arith.no_na)
    count_na = method(_arith.count_na)
    as_int = method(_arith.as_int_rast)
    as_bool = method(_arith.as_bool_rast)
    as_factor = method(_levels.as_factor)

    # ── apply functions ─────────────────────────────────────────────────────

    app = method(_app.app)
    lapp = method(_app.lapp)
    tapp = method(_app.tapp)
    xapp = method(_app.xapp)
    rapp = method(_app.rapp)
    sapp = method(_app.sapp, callback=["fun"])
    tile_apply = method(_tile_apply.tile_apply, callback=["fun"])
    get_tile_extents = method(_tile_apply.get_tile_extents)
    make_tiles = method(_tile_apply.make_tiles)

    chunk = plain(_raster.chunk)
    mem_info = plain(_raster.mem_info)

    # ── models ──────────────────────────────────────────────────────────────

    predict = plain(_model.predict)
    interpolate = plain(_model.interpolate)
    regress = plain(_model.regress)
    k_means = plain(_model.k_means)
    princomp = plain(_model.princomp)
    prcomp = plain(_model.prcomp)
    interp_near = plain(_local.interp_near)
    interp_idw = plain(_local.interp_idw)

    # ── neighborhoods, terrain and distance ─────────────────────────────────

    focal = method(_focal.focal)
    focal3d = method(_focal.focal3d)
    focal_pairs = plain(_local.focal_pairs)
    focal_reg = plain(_local.focal_reg)
    boundaries = method(_generics.boundaries)
    patches = method(_generics.patches)
    sieve = method(_generics.sieve)
    terrain = method(_generics.terrain)
    shade = method(_generics.shade)
    flow_accumulation = method(_flow_accumulation.flow_accumulation)
    pitfinder = method(_pitfinder.pitfinder)
    pitfiller = plain(_raster.pitfiller)
    flow_dir = plain(_raster.flow_dir)
    watershed = plain(_raster.watershed)
    viewshed = plain(_raster.viewshed)
    nidp = method(_generics.nidp)
    surf_area = method(_generics.surf_area)
    cell_size = method(_generics.cell_size)
    buffer = method(_distance._buffer_rast)
    distance = method(_distance._distance_rast)
    cost_dist = method(_distance.cost_dist)
    grid_dist = method(_distance.grid_dist)
    direction = plain(_raster.direction)
    best_match = plain(_raster.best_match)
    dist_values = plain(_raster.dist_values)

    # ── summarize to a table or number ──────────────────────────────────────

    global_ = method(_arith.global_)
    zonal = plain(_zonal_methods.zonal)
    freq = method(_freq.freq)
    crosstab = method(_crosstab.crosstab)
    expanse = method(_zonal.expanse)
    layer_cor = method(_stats.layer_cor)
    autocor = method(_stats.autocor)
    where_max = method(_arith.where_max)
    where_min = method(_arith.where_min)
    row_sums = method(_stats.row_sums)
    col_sums = method(_stats.col_sums)
    row_means = method(_stats.row_means)
    col_means = method(_stats.col_means)

    # ── extract and sample ──────────────────────────────────────────────────

    extract = method(_extract.extract)
    extract_xy = method(_extract.extract_xy)
    extract_range = method(_generics.extract_range)
    extract_along = plain(_raster.extract_along)
    spat_sample = method(_sample.spat_sample)

    # ── cells and coordinates ───────────────────────────────────────────────

    cells = method(_cells.cells)
    crds = method(_spatvec.crds)
    adjacent = method(_cells.adjacent_cells)
    row_from_y = method(_cells.row_from_y)
    col_from_x = method(_cells.col_from_x)
    cell_from_xy = method(_cells.cell_from_xy)
    cell_from_row_col = method(_cells.cell_from_row_col)
    xy_from_cell = method(_cells.xy_from_cell)
    row_col_from_cell = method(_cells.row_col_from_cell)
    x_from_col = plain(_raster.x_from_col)
    y_from_row = plain(_raster.y_from_row)
    x_from_cell = plain(_raster.x_from_cell)
    y_from_cell = plain(_raster.y_from_cell)
    row_from_cell = plain(_raster.row_from_cell)
    col_from_cell = plain(_raster.col_from_cell)
    cell_from_row_col_combine = plain(_raster.cell_from_row_col_combine)
    row_col_combine = plain(_raster.row_col_combine)

    # ── categories and colors ───────────────────────────────────────────────

    levels = method(_levels.levels)
    set_levels = method(_levels.set_levels)
    cats = method(_levels.cats)
    set_cats = method(_levels.categories)
    add_cats = method(_levels.add_cats)
    active_cat = method(_levels.active_cat)
    set_active_cat = method(_levels.set_active_cat)
    drop_levels = method(_levels.drop_levels)
    concats = method(_levels.concats)
    catalyze = method(_levels.catalyze)
    simplify_levels = plain(_raster.simplify_levels)
    combine_levels = plain(_raster.combine_levels)
    has_colors = prop(_levels.has_colors)
    coltab = method(_levels.coltab)
    set_coltab = method(_levels.set_coltab)
    rgb = prop(_raster._get_rgb, _raster._set_rgb, doc=(
        "The (0-based) numbers of the layers with the red, green, blue (and alpha) channels of an "
        "image; or None."))
    has_rgb = prop(lambda x: x.rgbtype == "rgb", doc="Are there layers with RGB channels?")
    set_rgb = plain(_raster.set_rgb)
    colorize = plain(_raster.colorize)

    # ── vector data ─────────────────────────────────────────────────────────

    def rasterize(self, x: Any, *args: Any, **kwargs: Any) -> "SpatRaster":
        """
        Rasterize vector data *x* to the geometry of this raster. The same as
        ``x.rasterize(self, ...)``; see :meth:`spat.SpatVector.rasterize`.
        """
        args = tuple(unwrap(a) for a in args)
        kwargs = {k: unwrap(v) for k, v in kwargs.items()}
        return wrap(_rasterize.rasterize(unwrap(x), self._ptr, *args, **kwargs))

    is_related = method(_relate.is_related)
    relate = method(_relate.relate)
    centroids = plain(_raster.centroids)
    as_contour = plain(_raster.as_contour)
    as_polygons = method(_coerce.as_polygons)
    as_lines = method(_coerce.as_lines)
    as_points = method(_coerce.as_points)
    tessellate = method(_tessellate.tessellate)

    # ── read and write ──────────────────────────────────────────────────────

    write = method(_write._write_raster)
    write_cdf = plain(_ncdf.write_cdf)
    update = method(_write.update)
    read_values = method(_write.read_values)
    blocks = method(_write.blocks)
    write_start = method(_write.write_start)
    write_values = method(_write.write_values)
    write_stop = method(_write.write_stop)

    # ── plot ────────────────────────────────────────────────────────────────

    plot = method(_plot.plot)
    plot_rgb = method(_plot.plot_rgb)
    panel = plain(_maps.panel)
    image = plain(_maps.image)
    contour = plain(_maps.contour)
    persp = plain(_maps.persp)
    hist = plain(_maps.hist)
    density = plain(_maps.density)
    boxplot = plain(_maps.boxplot)
    barplot = plain(_maps.barplot)
    pairs = plain(_maps.pairs)
    zoom = plain(_maps.zoom)
    animate = plain(_maps.animate)
    inset = plain(_maps.inset)
    as_arrows = plain(_maps.as_arrows)

    # ── operators ───────────────────────────────────────────────────────────

    __add__ = _operator("+")
    __radd__ = _operator("+", True)
    __sub__ = _operator("-")
    __rsub__ = _operator("-", True)
    __mul__ = _operator("*")
    __rmul__ = _operator("*", True)
    __truediv__ = _operator("/")
    __rtruediv__ = _operator("/", True)
    __floordiv__ = _operator("%/%")
    __rfloordiv__ = _operator("%/%", True)
    __mod__ = _operator("%")
    __rmod__ = _operator("%", True)
    __pow__ = _operator("^")
    __rpow__ = _operator("^", True)
    __eq__ = _operator("==")
    __ne__ = _operator("!=")
    __lt__ = _operator("<")
    __le__ = _operator("<=")
    __gt__ = _operator(">")
    __ge__ = _operator(">=")
    __hash__ = object.__hash__
    __and__ = _logical("&")
    __rand__ = _logical("&")
    __or__ = _logical("|")
    __ror__ = _logical("|")

    def __neg__(self) -> "SpatRaster":
        return 0 - self

    def __pos__(self) -> "SpatRaster":
        return self

    def __invert__(self) -> "SpatRaster":
        return self == 0

    def __abs__(self) -> "SpatRaster":
        return self.abs()

    def __round__(self, digits: int = 0) -> "SpatRaster":
        return self.round(digits or 0)
