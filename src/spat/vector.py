"""SpatVector"""
from __future__ import annotations

from typing import Any

from ._core import (
    aggregate as _aggregate,
    arith as _arith,
    coerce as _coerce,
    crs as _crs,
    distance as _distance,
    extract as _extract,
    generics as _generics,
    geom as _geom,
    math as _math,
    merge as _merge,
    names as _names,
    plot as _plot,
    rasterize as _rasterize,
    relate as _relate,
    sample as _sample,
    spatvec as _spatvec,
    stats as _stats,
    subset as _subset,
    tessellate as _tessellate,
    values as _values,
    write as _write,
)
from ._core.vect import vect as _vect
from ._terra import SpatVector as _CppVector
from ._methods import (
    local as _local,
    maps as _maps,
    metadata as _metadata,
    vector as _vector,
    zonal as _zonal_methods,
)
from ._wrap import SpatObject, method, plain, prop, public, unwrap, wrap


def _operator(oper: str):
    def op(self, other):
        if not isinstance(other, SpatVector):
            return NotImplemented
        return wrap(_arith._vect_binop(self._ptr, other._ptr, oper))
    return op


def _set_crs(x, value):
    """
    Return a copy with another coordinate reference system. This does not
    transform the coordinates; use ``project`` for that.
    """
    return _crs.crs(x.deepcopy(), value if value is not None else "")


@public(_CppVector)
class SpatVector(SpatObject):
    """
    Vector data: points, lines or polygons with attributes. Use
    :func:`spat.vect` to create a SpatVector or to read a file.

    * ``v["name"]`` returns the values of an attribute (a numpy array);
      ``v["name"] = values`` adds or replaces it.
    * ``v[0]``, ``v[0:3]``, ``v[[0, 2]]`` and ``v[mask]`` select geometries.
    * ``v + w``, ``v * w`` and ``v - w`` are the union, intersection and difference.

    All indices start at 0. Methods return a new object. Assigning to a property
    or attribute, such as ``v.crs = "EPSG:4326"``, changes the object.
    """

    __slots__ = ()

    def __init__(self, x: Any = None, **kwargs: Any) -> None:
        kwargs = {k: unwrap(v) for k, v in kwargs.items()}
        self._ptr = _vect(unwrap(x), **kwargs)

    # ── properties ──────────────────────────────────────────────────────────

    nrow = prop(lambda x: int(x.nrow()), doc="Number of geometries.")
    ncol = prop(lambda x: int(x.ncol()), doc="Number of attributes.")
    geomtype = prop(lambda x: x.type(), doc='"points", "lines" or "polygons"')
    is_points = prop(_spatvec.is_points)
    is_lines = prop(_spatvec.is_lines)
    is_polygons = prop(_spatvec.is_polygons)
    is_empty = prop(_geom.is_empty)
    has_z = prop(_spatvec.has_z)
    extent = prop(lambda x: x.extent().deepcopy(), doc="The spatial extent (SpatExtent).")
    xmin = prop(lambda x: x.extent().vector[0], doc="Smallest x coordinate.")
    xmax = prop(lambda x: x.extent().vector[1], doc="Largest x coordinate.")
    ymin = prop(lambda x: x.extent().vector[2], doc="Smallest y coordinate.")
    ymax = prop(lambda x: x.extent().vector[3], doc="Largest y coordinate.")
    crs = prop(lambda x: x.get_crs("wkt"), _set_crs, doc="The coordinate reference system (WKT).")
    set_crs = method(_set_crs)
    get_crs = method(_crs.get_crs)
    is_lonlat = prop(lambda x: bool(x.isLonLat()), doc="Is the CRS longitude/latitude?")
    linear_units = prop(_metadata._linear_units, doc=(
        "The size of the unit of the coordinate reference system in m; for example 1000 if the "
        "coordinates are in km. It is 0 for longitude/latitude, and NaN if it is not known."))
    sources = prop(_vector._sources, doc='The file name (and the name of the layer); "" if there is none.')
    datatype = prop(lambda x: list(x.df.get_datatypes()), doc="The data type of the attributes.")
    autocor = method(_stats._autocor_vect)
    names = prop(_names.names, _names._cpp_set_vect_names, doc="The names of the attributes.")
    set_names = method(_names._set_names_vect)

    # ── attributes and geometries ───────────────────────────────────────────

    values = method(_values._vect_values)
    set_values = method(_values._set_vect_values)
    as_data_frame = method(_spatvec.vect_as_df)
    geom = method(_spatvec.geom)
    crds = method(_spatvec.crds)
    subset = method(_subset._subset_vect)
    merge = method(_merge._merge_vect)
    unique = plain(_vector.unique)
    sort = plain(_vector.sort)
    split = plain(_vector.split)
    select_size = plain(_vector.select_size)
    na_omit = plain(_vector.na_omit)
    is_na = plain(_vector.is_na)
    empty_geoms = plain(_vector.empty_geoms)

    def __getitem__(self, key: Any) -> Any:
        return wrap(_subset._spatvector_getitem(self._ptr, key))

    def __setitem__(self, key: str, value: Any) -> None:
        _subset._spatvector_setitem(self._ptr, key, value)

    def __len__(self) -> int:
        return self.nrow

    def __iter__(self):
        """Iterate over the geometries."""
        for i in range(self.nrow):
            yield self[i]

    def __bool__(self) -> bool:
        return True

    # ── geometry ────────────────────────────────────────────────────────────

    is_valid = method(_geom.is_valid)
    make_valid = method(_geom.make_valid)
    project = method(_generics._project_vector)
    crop = method(_geom._crop_vect)
    mask = method(_geom._mask_vect)
    buffer = method(_geom._buffer_vect)
    union = method(_geom.union)
    intersect = method(_geom._intersect_vect)
    erase = method(_geom.erase)
    symdif = method(_geom.symdif)
    cover = method(_geom._cover_vect)
    aggregate = method(_aggregate._aggregate_vect)
    disagg = method(_geom._disagg_vect)
    centroids = method(_geom.centroids)
    hull = method(_geom.hull)
    min_circle = plain(_vector.min_circle)
    min_rect = plain(_vector.min_rect)
    combine_geoms = plain(_vector.combine_geoms)
    cartogram = plain(_vector.cartogram)
    normalize_longitude = plain(_vector.normalize_longitude)
    agitate = plain(_vector.agitate)
    voronoi = method(_geom.voronoi)
    delaunay = method(_geom.delaunay)
    flip = method(_generics.flip)
    rotate = method(_generics._rotate_vect)
    spin = method(_geom.spin)
    shift = method(_generics.shift)
    rescale = method(_generics.rescale)
    trans = method(_generics.trans)
    round = method(_math.round_)
    elongate = method(_geom.elongate)
    merge_lines = method(_geom.merge_lines)
    make_nodes = method(_geom.make_nodes)
    remove_dup_nodes = method(_geom.remove_dup_nodes)
    simplify_geom = method(_geom.simplify_geom)
    clean_geom = method(_geom.clean_geom)
    densify = plain(_vector.densify)
    thin_nodes = method(_geom.thin_nodes)
    thin = method(_geom.thin)
    shared_paths = method(_geom.shared_paths)
    snap = method(_geom.snap)
    snap_to = plain(_vector.snap_to)
    gaps = method(_geom.gaps)
    fill_holes = method(_spatvec.fill_holes)
    force_ccw = method(_geom.force_ccw)
    as_points = method(_coerce.as_points)
    as_lines = method(_coerce.as_lines)
    as_polygons = method(_coerce.as_polygons)
    tessellate = method(_tessellate.tessellate)

    # ── measure and compare ─────────────────────────────────────────────────

    expanse = method(_spatvec._expanse_vect)
    perim = method(_spatvec.perim)
    nseg = method(_spatvec.nseg)
    width = method(_geom.width)
    clearance = method(_geom.clearance)
    distance = method(_distance._distance_vector)
    nearest = plain(_vector.nearest)
    furdist = plain(_vector.furdist)
    nearby = method(_relate.nearby)
    adjacent = method(_relate.adjacent)
    relate = method(_relate.relate)
    relate_self = method(_relate.relate_self)
    is_related = method(_relate.is_related)

    # ── extract, sample and rasterize ───────────────────────────────────────

    zonal = plain(_zonal_methods.zonal_vector)
    extract = method(_extract.extract)
    spat_sample = plain(_vector.spat_sample)
    grid_sample = method(_sample.grid_sample)
    rasterize = method(_rasterize.rasterize)
    rasterize_geom = method(_rasterize.rasterize_geom)
    rasterize_win = plain(_local.rasterize_win)

    # ── write and plot ──────────────────────────────────────────────────────

    write = method(_write._write_vector)
    plot = method(_plot.plot)
    points = method(_plot.points)
    lines = method(_plot.lines)
    polys = method(_plot.polys)
    text = method(_plot.text)
    dots = plain(_maps.dots)
    zoom = plain(_maps.zoom_vector)
    inset = plain(_maps.inset)
    inext = plain(_maps.inext)

    # ── operators ───────────────────────────────────────────────────────────

    __add__ = _operator("+")
    __mul__ = _operator("*")
    __sub__ = _operator("-")
