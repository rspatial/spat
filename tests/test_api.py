"""
The public interface: a few functions to create objects; everything else is a
method or a property of these objects.
"""
import copy
import inspect
import re

import numpy as np
import pandas as pd
import pytest

import tappa as pt
from path_utils import skip_if_missing_inst_ex

CLASSES = [
    pt.SpatRaster, pt.SpatVector, pt.SpatExtent,
    pt.SpatRasterDataset, pt.SpatRasterCollection,
]


def public(cls):
    return [n for n in dir(cls) if not n.startswith("_")]


# --- names -------------------------------------------------------------------

def test_names_are_snake_case():
    bad = []
    for cls in CLASSES:
        for n in public(cls):
            a = getattr(cls, n)
            if n != n.lower():
                bad.append(n)
            if callable(a):
                bad += [f"{n}({p})" for p in inspect.signature(a).parameters if p != p.lower()]
    for n in pt.__all__:
        a = getattr(pt, n)
        if inspect.isfunction(a):
            bad += [n] if n != n.lower() else []
            bad += [f"{n}({p})" for p in inspect.signature(a).parameters if p != p.lower()]
    assert not bad


def test_module_only_has_constructors_and_helpers():
    fun = {n for n in pt.__all__ if inspect.isfunction(getattr(pt, n))}
    assert fun == {
        "rast", "vect", "ext", "sds", "sprc", "tessellate",
        "focal_mat", "distance_xy", "distance_points", "proj_pipelines",
    }


def test_everything_is_documented():
    missing = [
        f"{cls.__name__}.{n}" for cls in CLASSES for n in public(cls)
        if not (getattr(cls, n).__doc__ or "").strip()
    ]
    assert not missing


def test_signatures():
    s = inspect.signature(pt.SpatRaster.crop)
    assert list(s.parameters)[:3] == ["self", "y", "snap"]
    assert pt.SpatRaster.sum.__name__ == "sum"
    assert "x : SpatRaster" not in pt.SpatRaster.focal.__doc__


# --- all methods can be called -----------------------------------------------

@pytest.fixture(scope="module")
def data(tmp_path_factory):
    class D:
        pass

    d = D()
    d.elev = pt.rast(skip_if_missing_inst_ex("elev.tif"))
    d.logo = pt.rast(skip_if_missing_inst_ex("logo.tif"))
    d.lux = pt.vect(skip_if_missing_inst_ex("lux.shp"))
    d.lines = d.lux.as_lines()
    d.pts = d.lux.centroids()
    d.zones = d.lux.rasterize(d.elev, "ID_1")
    d.cat = d.zones.set_levels(pd.DataFrame({"ID": [1, 2, 3], "name": list("abc")}))
    d.e = pt.ext(5.9, 6.2, 49.6, 49.9)
    d.small = pt.rast(nrows=4, ncols=5, nlyrs=3, xmin=0, xmax=5, ymin=0, ymax=4,
                      crs="local", vals=np.arange(60.0))
    d.fdir = d.elev.terrain("flowdir")
    d.sds = pt.sds([d.small, d.small * 2])
    d.sprc = pt.sprc([d.elev.crop(d.e), d.elev])
    d.dir = tmp_path_factory.mktemp("api")
    d.file = lambda name: str(d.dir / name)
    return d


RASTER = {
    "abs": lambda d: d.small.abs(),
    "active_cat": lambda d: d.cat.active_cat(),
    "add_cats": lambda d: d.cat.add_cats(pd.DataFrame({"code": [7, 8, 9]})),
    "adjacent": lambda d: d.small.adjacent([0, 7], "queen", pairs=True),
    "aggregate": lambda d: d.elev.aggregate(),
    "all_na": lambda d: d.small.all_na(),
    "any_na": lambda d: d.small.any_na(),
    "app": lambda d: d.small.app("sum"),
    "approximate": lambda d: d.small.approximate(),
    "as_array": lambda d: d.small.as_array(),
    "as_bool": lambda d: d.small.as_bool(),
    "as_data_frame": lambda d: d.small.as_data_frame(xy=True, cells=True),
    "as_factor": lambda d: d.zones.as_factor(),
    "as_int": lambda d: (d.small / 2).as_int(),
    "as_lines": lambda d: d.small.as_lines(),
    "as_matrix": lambda d: d.small.as_matrix(),
    "as_points": lambda d: d.elev.as_points(),
    "as_polygons": lambda d: d.zones.as_polygons(),
    "atan2": lambda d: d.small.atan2(d.small),
    "autocor": lambda d: d.elev.autocor(),
    "blocks": lambda d: d.elev.blocks(),
    "boundaries": lambda d: d.zones.boundaries(classes=True),
    "buffer": lambda d: d.zones.buffer(2000),
    "catalyze": lambda d: d.cat.catalyze(),
    "cats": lambda d: d.cat.cats(),
    "ceiling": lambda d: d.small.ceiling(),
    "cell_from_row_col": lambda d: d.small.cell_from_row_col(1, 1),
    "cell_from_xy": lambda d: d.small.cell_from_xy(0.5, 0.5),
    "cell_size": lambda d: d.elev.cell_size(),
    "cells": lambda d: d.elev.cells(d.lux),
    "clamp": lambda d: d.elev.clamp(200, 300),
    "clamp_ts": lambda d: d.small.clamp_ts(),
    "classify": lambda d: d.small.classify([[0, 10, 1], [10, 60, 2]]),
    "col_from_x": lambda d: d.small.col_from_x(0.5),
    "col_means": lambda d: d.small.col_means(),
    "col_sums": lambda d: d.small.col_sums(),
    "coltab": lambda d: d.zones.coltab(),
    "compare": lambda d: d.small.compare(3, ">"),
    "compare_geom": lambda d: d.elev.compare_geom(d.zones),
    "concats": lambda d: d.cat.concats(d.cat),
    "copy": lambda d: d.small.copy(),
    "cost_dist": lambda d: d.small[[0]].cost_dist(0),
    "count_na": lambda d: d.small.count_na(),
    "cover": lambda d: d.elev.cover(d.elev),
    "crds": lambda d: d.small.crds(),
    "crop": lambda d: d.elev.crop(d.lux[0], mask=True),
    "crosstab": lambda d: pt.rast([d.zones, d.zones]).crosstab(),
    "cummax": lambda d: d.small.cummax(),
    "cummin": lambda d: d.small.cummin(),
    "cumprod": lambda d: d.small.cumprod(),
    "cumsum": lambda d: d.small.cumsum(),
    "diff": lambda d: d.small.diff(),
    "disagg": lambda d: d.small.disagg(2, "bilinear"),
    "distance": lambda d: d.elev.aggregate(5).distance(d.pts),
    "divide": lambda d: d.elev.divide(),
    "drop_levels": lambda d: d.cat.drop_levels(),
    "expanse": lambda d: d.elev.expanse(),
    "extend": lambda d: d.small.extend(2),
    "extract": lambda d: d.elev.extract(d.lux, fun="mean", na_rm=True),
    "extract_range": lambda d: d.small.extract_range([[0.5, 0.5]], 0, 1),
    "extract_xy": lambda d: d.elev.extract_xy([[6, 49.9]]),
    "flip": lambda d: d.small.flip(),
    "floor": lambda d: d.small.floor(),
    "flow_accumulation": lambda d: d.fdir.flow_accumulation(),
    "focal": lambda d: d.elev.focal(3, "mean"),
    "focal3d": lambda d: d.small.focal3d(),
    "focal_values": lambda d: d.elev.focal_values(row=45),
    "freq": lambda d: d.zones.freq(),
    "get_crs": lambda d: d.elev.get_crs("proj4"),
    "get_tile_extents": lambda d: d.elev.get_tile_extents([45, 45]),
    "get_time": lambda d: d.small.get_time(),
    "global_": lambda d: d.small.global_(["mean", "sd"]),
    "grid_dist": lambda d: d.small[[0]].grid_dist(0),
    "ifel": lambda d: (d.elev > 300).ifel(d.elev, 0),
    "init": lambda d: d.small.init("cell"),
    "intersect": lambda d: d.elev.intersect(d.zones),
    "is_false": lambda d: d.small.is_false(),
    "is_finite": lambda d: d.small.is_finite(),
    "is_in": lambda d: d.small.is_in([1, 2]),
    "is_infinite": lambda d: d.small.is_infinite(),
    "is_na": lambda d: d.small.is_na(),
    "is_nan": lambda d: d.small.is_nan(),
    "is_related": lambda d: d.elev.is_related(d.lux, "intersects"),
    "is_true": lambda d: d.small.is_true(),
    "lapp": lambda d: d.small.lapp(lambda a, b, c: a + b * c),
    "layer_cor": lambda d: d.logo.layer_cor(),
    "levels": lambda d: d.cat.levels(),
    "log": lambda d: d.elev.log(10),
    "logic": lambda d: d.small.logic("is.na"),
    "make_tiles": lambda d: d.elev.make_tiles([45, 45], filename=d.file("t_.tif")),
    "mask": lambda d: d.elev.mask(d.lux[0], inverse=True),
    "match": lambda d: d.small.match([3, 4]),
    "math": lambda d: d.small.math("sqrt"),
    "max": lambda d: d.small.max(),
    "mean": lambda d: d.small.mean(),
    "median": lambda d: d.small.median(),
    "merge": lambda d: d.elev.crop(d.e).merge(d.elev),
    "min": lambda d: d.small.min(),
    "minmax": lambda d: d.small.minmax(),
    "modal": lambda d: d.small.modal(),
    "mosaic": lambda d: d.elev.crop(d.e).mosaic(d.elev),
    "nidp": lambda d: d.fdir.nidp(),
    "no_na": lambda d: d.small.no_na(),
    "not_na": lambda d: d.small.not_na(),
    "patches": lambda d: d.zones.patches(),
    "pitfinder": lambda d: d.fdir.pitfinder(),
    "plot": lambda d: d.elev.plot(),
    "plot_rgb": lambda d: d.logo.plot_rgb(),
    "project": lambda d: d.elev.project("EPSG:32632"),
    "quantile": lambda d: d.small.quantile(),
    "range_fill": lambda d: pt.rast([d.small[[0]] * 0 + 1, d.small[[0]] * 0 + 2]).range_fill(4),
    "rapp": lambda d: d.small.rapp(d.small[[0]] * 0, 1, "sum"),
    "rasterize": lambda d: d.elev.rasterize(d.lux, field="POP"),
    "read_values": lambda d: d.elev.read_values(10, 5),
    "rectify": None,  # needs a rotated raster
    "remove_window": lambda d: d.elev.set_window(d.e).remove_window(),
    "resample": lambda d: d.elev.resample(d.elev.aggregate(3)),
    "rescale": lambda d: d.small.rescale(),
    "rev": lambda d: d.small.rev(),
    "roll": lambda d: d.small.roll(2),
    "rotate": lambda d: pt.rast(xmin=0, xmax=360, vals=np.arange(64800.0)).rotate(),
    "round": lambda d: d.small.round(1),
    "row_col_from_cell": lambda d: d.small.row_col_from_cell([1, 2]),
    "row_from_y": lambda d: d.small.row_from_y(0.5),
    "row_means": lambda d: d.small.row_means(),
    "row_sums": lambda d: d.small.row_sums(),
    "sapp": lambda d: d.small.sapp(lambda x: x.sum() * 2),
    "scale": lambda d: d.small.scale(),
    "scale_linear": lambda d: d.small.scale_linear(),
    "segregate": lambda d: d.zones.segregate(),
    "select_highest": lambda d: d.elev.select_highest(5),
    "select_range": lambda d: d.small.select_range(d.small[[0]] * 0),
    "set_active_cat": lambda d: d.cat.set_active_cat("name"),
    "set_cats": lambda d: d.zones.set_cats(0, pd.DataFrame({"ID": [1, 2], "n": ["a", "b"]})),
    "set_coltab": lambda d: d.zones.set_coltab(["red", "green", "blue"]),
    "set_crs": lambda d: d.small.set_crs("EPSG:32632"),
    "set_levels": lambda d: d.zones.set_levels(pd.DataFrame({"ID": [1, 2], "n": ["a", "b"]})),
    "set_longnames": lambda d: d.small.set_longnames(["a"]),
    "set_minmax": lambda d: d.small.set_minmax(),
    "set_names": lambda d: d.small.set_names(list("abc")),
    "set_scoff": lambda d: d.elev.set_scoff([[10, 5]]),
    "set_time": lambda d: d.small.set_time(
        np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[D]"), "days"),
    "set_values": lambda d: d.small.set_values(1),
    "set_varnames": lambda d: d.small.set_varnames(["a"]),
    "set_window": lambda d: d.elev.set_window(d.e),
    "shade": lambda d: d.elev.terrain("slope", unit="radians").shade(
        d.elev.terrain("aspect", unit="radians")),
    "shift": lambda d: d.small.shift(1, 2),
    "sieve": lambda d: d.zones.sieve(4),
    "sort": lambda d: d.small.sort(decreasing=True),
    "spat_sample": lambda d: d.elev.spat_sample(5, as_points=True),
    "sqrt": lambda d: d.small.sqrt(),
    "stdev": lambda d: d.small.stdev(),
    "stretch": lambda d: d.elev.stretch(),
    "subset": lambda d: d.small.subset([0, 2]),
    "subst": lambda d: d.small.subst(1, 2),
    "sum": lambda d: d.small.sum(10, d.small),
    "surf_area": lambda d: d.elev.project("EPSG:32632").surf_area(),
    "tapp": lambda d: d.small.tapp([0, 0, 1], "sum"),
    "terrain": lambda d: d.elev.terrain(["slope", "aspect"]),
    "tessellate": lambda d: d.elev.tessellate(20000),
    "thresh": lambda d: d.elev.thresh(),
    "tighten": lambda d: d.small.tighten(),
    "tile_apply": lambda d: d.elev.tile_apply(lambda x: x * 2, tiles=[45, 45]),
    "trans": lambda d: d.small.trans(),
    "trim": lambda d: d.elev.trim(),
    "update": lambda d: d.elev.write(d.file("u.tif")).update(cells=[0], values=[1]),
    "values": lambda d: d.small.values(),
    "weighted_mean": lambda d: d.small.weighted_mean([1, 2, 3]),
    "where_max": lambda d: d.small.where_max(),
    "where_min": lambda d: d.small.where_min(),
    "which_lyr": lambda d: (d.small > 30).which_lyr(),
    "which_max": lambda d: d.small.which_max(),
    "which_min": lambda d: d.small.which_min(),
    "write": lambda d: d.elev.write(d.file("w.tif")),
    "write_start": None,  # see test_read_and_write_blocks
    "write_stop": None,
    "write_values": None,
    "xapp": lambda d: d.small.xapp(d.small, lambda a, b: a.sum() + b.max()),
    "xy_from_cell": lambda d: d.small.xy_from_cell([1, 2]),
    "zonal": lambda d: d.elev.zonal(d.zones),
}

VECTOR = {
    "adjacent": lambda d: d.lux.adjacent(),
    "aggregate": lambda d: d.lux.aggregate("ID_1"),
    "as_data_frame": lambda d: d.lux.as_data_frame(geom="WKT"),
    "as_lines": lambda d: d.lux.as_lines(),
    "as_points": lambda d: d.lux.as_points(),
    "as_polygons": lambda d: d.lines.as_polygons(),
    "buffer": lambda d: d.pts.buffer(1000),
    "centroids": lambda d: d.lux.centroids(inside=True),
    "clearance": lambda d: d.lux.clearance(),
    "copy": lambda d: d.lux.copy(),
    "cover": lambda d: d.lux[0:3].cover(d.lux[2:4]),
    "crds": lambda d: d.lux.crds(),
    "crop": lambda d: d.lux.crop(d.e),
    "delaunay": lambda d: d.pts.delaunay(),
    "disagg": lambda d: d.lux.disagg(),
    "distance": lambda d: d.pts.distance(d.pts[0:2]),
    "elongate": lambda d: d.lines.elongate(1000),
    "erase": lambda d: d.lux.erase(d.lux[0]),
    "expanse": lambda d: d.lux.expanse("km"),
    "extract": lambda d: d.lux.extract(d.pts),
    "fill_holes": lambda d: d.lux.fill_holes(),
    "flip": lambda d: d.lux.flip(),
    "force_ccw": lambda d: d.lux.force_ccw(),
    "gaps": lambda d: d.lux.gaps(),
    "geom": lambda d: d.lux.geom(),
    "get_crs": lambda d: d.lux.get_crs(),
    "grid_sample": lambda d: d.pts.grid_sample(d.elev),
    "hull": lambda d: d.lux.hull("rectangle"),
    "intersect": lambda d: d.lux.intersect(d.e),
    "is_related": lambda d: d.lux.is_related(d.pts, "contains"),
    "is_valid": lambda d: d.lux.is_valid(),
    "lines": lambda d: d.lux.lines(),
    "make_nodes": lambda d: d.lines.make_nodes(),
    "make_valid": lambda d: d.lux.make_valid(),
    "mask": lambda d: d.lux.mask(d.lux[0]),
    "merge": lambda d: d.lux.merge(pd.DataFrame({"ID_2": [1, 2], "x": [3, 4]})),
    "merge_lines": lambda d: d.lines.merge_lines(),
    "nearby": lambda d: d.lux.nearby(),
    "nseg": lambda d: d.lux.nseg(),
    "perim": lambda d: d.lux.perim(),
    "plot": lambda d: d.lux.plot("NAME_1"),
    "points": lambda d: d.pts.points(),
    "polys": lambda d: d.lux.polys(),
    "project": lambda d: d.lux.project("EPSG:32632"),
    "rasterize": lambda d: d.pts.rasterize(d.elev, "POP"),
    "rasterize_geom": lambda d: d.lines.rasterize_geom(d.elev, "length"),
    "relate": lambda d: d.lux.relate(d.pts, "contains", pairs=True),
    "relate_self": lambda d: d.lux.relate_self("touches"),
    "remove_dup_nodes": lambda d: d.lux.remove_dup_nodes(),
    "rescale": lambda d: d.lux.rescale(),
    "rotate": lambda d: d.lux.rotate(),
    "round": lambda d: d.lux.round(3),
    "set_crs": lambda d: d.lux.set_crs("EPSG:4326"),
    "set_names": lambda d: d.lux.set_names(list("abcdef")),
    "set_values": lambda d: d.lux.set_values(pd.DataFrame({"a": range(12)})),
    "shared_paths": lambda d: d.lux.shared_paths(),
    "shift": lambda d: d.lux.shift(1, 1),
    "simplify_geom": lambda d: d.lux.simplify_geom(0.01),
    "snap": lambda d: d.lux.snap(tolerance=0.001),
    "spin": lambda d: d.lux.spin(20),
    "subset": lambda d: d.lux.subset([0, 1], cols=["NAME_1"]),
    "symdif": lambda d: d.lux[0:3].symdif(d.lux[2:4]),
    "tessellate": lambda d: d.lux.tessellate(20000),
    "text": lambda d: d.lux.text("NAME_2"),
    "thin": lambda d: d.pts.thin(20000),
    "thin_nodes": lambda d: d.lux.thin_nodes(1000),
    "trans": lambda d: d.lux.trans(),
    "union": lambda d: d.lux[0:2].union(d.lux[1:3]),
    "values": lambda d: d.lux.values(),
    "voronoi": lambda d: d.pts.voronoi(),
    "width": lambda d: d.lux.width(),
    "write": lambda d: d.lux.write(d.file("v.gpkg")),
}

EXTENT = {
    "align": lambda d: d.e.align(d.elev),
    "as_lines": lambda d: d.e.as_lines(),
    "as_matrix": lambda d: d.e.as_matrix(),
    "as_points": lambda d: d.e.as_points(),
    "as_polygons": lambda d: d.e.as_polygons(),
    "ceiling": lambda d: d.e.ceiling(),
    "copy": lambda d: d.e.copy(),
    "extend": lambda d: d.e.extend(1),
    "floor": lambda d: d.e.floor(),
    "intersect": lambda d: d.e.intersect(d.elev.extent),
    "is_related": lambda d: d.e.is_related(d.lux, "intersects"),
    "round": lambda d: d.e.round(1),
    "shift": lambda d: d.e.shift(1, 1),
    "spat_sample": lambda d: d.e.spat_sample(5, lonlat=False),
    "tessellate": lambda d: d.e.tessellate(10000),
    "union": lambda d: d.e.union(d.elev.extent),
}

DATASET = {
    "collapse": lambda d: d.sds.collapse(),
    "copy": lambda d: d.sds.copy(),
    "crop": lambda d: d.sds.crop(pt.ext(0, 2, 0, 2)),
    "subset": lambda d: d.sds.subset([0]),
    "summary": lambda d: d.sds.summary("sum"),
}

COLLECTION = {
    "add": lambda d: d.sprc.copy().add(d.elev),
    "copy": lambda d: d.sprc.copy(),
    "crop": lambda d: d.sprc.crop(d.e),
    "erase": lambda d: d.sprc.copy().erase(0),
    "make_vrt": None,  # used by tile_apply
    "merge": lambda d: d.sprc.merge(),
    "mosaic": lambda d: d.sprc.mosaic(),
}

ALL = dict(zip(CLASSES, [RASTER, VECTOR, EXTENT, DATASET, COLLECTION]))


def test_table_has_all_methods():
    for cls, table in ALL.items():
        methods = {n for n in public(cls) if callable(getattr(cls, n))}
        assert methods == set(table), cls.__name__


@pytest.mark.parametrize("cls, name", [
    pytest.param(c, n, id=f"{c.__name__}.{n}")
    for c, table in ALL.items() for n, f in table.items() if f is not None
])
def test_method(data, cls, name):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    out = ALL[cls][name](data)
    plt.close("all")
    for x in out if isinstance(out, (list, tuple)) else [out]:
        # all C++ objects are in a public class
        assert not type(x).__module__.startswith("tappa._")
        if isinstance(x, pt.SpatRaster):
            x.values()
            repr(x)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_properties(data, cls):
    x = dict(zip(CLASSES, [data.elev, data.lux, data.e, data.sds, data.sprc]))[cls]
    for n in public(cls):
        if isinstance(getattr(cls, n), property):
            assert not callable(getattr(x, n)), n


# --- behavior of the classes -------------------------------------------------

def small(vals=(1, 2, 3, 4), **kw):
    return pt.rast(nrows=2, ncols=2, xmin=0, xmax=2, ymin=0, ymax=2, crs="local", vals=vals, **kw)


def test_setters_change_the_object_and_methods_do_not():
    r = small()
    s = r.set_names(["b"])
    assert (r.names, s.names) == (["lyr.1"], ["b"])
    r.names = ["a"]
    assert r.names == ["a"]
    s = r.set_crs("EPSG:32632")
    assert "32632" in s.crs and "32632" not in r.crs
    r.crs = "EPSG:32632"
    assert r.crs == s.crs
    r.extent = pt.ext(0, 20, 0, 20)
    assert r.res == [10, 10]
    r.window = pt.ext(0, 10, 0, 10)
    assert r.has_window and r.ncell == 1
    r.window = None
    assert r.ncell == 4 and r.window is None
    r.time = np.array(["2020-01-01"], dtype="datetime64[D]")
    assert r.has_time
    with pytest.raises(ValueError):
        r.names = ["a", "b"]
    with pytest.raises(AttributeError):
        r.nrow = 3
    with pytest.raises(AttributeError):
        r.no_such_attribute = 1


def test_changing_an_extent_does_not_change_the_raster():
    r = small()
    e = r.extent
    e2 = e + 1
    assert r.extent == e and e2 != e


def test_copies_are_independent():
    r = small()
    for s in (r.copy(), copy.copy(r), copy.deepcopy(r), pt.rast(r)):
        s.names = ["other"]
        assert r.names == ["lyr.1"]


def test_iteration():
    r = small(vals=range(8), nlyrs=2)
    assert len(r) == 2
    assert [x.values().sum() for x in r] == [6, 22]
    v = pt.vect(np.array([[0, 0], [1, 1]]), type="points")
    assert [x.nrow for x in v] == [1, 1]
    xmin, xmax, ymin, ymax = r.extent
    assert (xmin, xmax, ymin, ymax) == (0, 2, 0, 2)


def test_truth_value_of_raster_is_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        bool(small() == 1)


def test_lists_and_callbacks_have_public_objects():
    r = small()
    assert pt.rast([r, r]).nlyr == 2
    seen = []

    def f(x):
        seen.append(type(x))
        return x * 2

    a = pt.rast([r, r]).sapp(f)
    b = r.tile_apply(f, tiles=[1, 2])
    assert set(seen) == {pt.SpatRaster}
    np.testing.assert_array_equal(a.values()[:, 0], [2, 4, 6, 8])
    np.testing.assert_array_equal(b.values()[:, 0], [2, 4, 6, 8])


# --- operators ---------------------------------------------------------------

OPS = ["+", "-", "*", "/", "//", "%", "**", "==", "!=", "<", "<=", ">", ">="]


@pytest.mark.parametrize("op", OPS)
def test_operators_with_arrays(op):
    v = np.array([[1.0, 7], [2, 8], [3, 9], [4, 10]])  # cells x layers
    r = small(vals=v.ravel(order="F"), nlyrs=2)

    def f(a, b):
        return eval(f"a {op} b")

    m = np.array([[2.0, 3], [1, 5]])  # rows are recycled
    mm = np.vstack([m, m])
    one = np.array([2.0, 3])  # one value for each layer
    for y, yy in [(2, 2), (one, one), (m, mm)]:
        np.testing.assert_allclose(f(r, y).values(), f(v, yy))
        np.testing.assert_allclose(f(y, r).values(), f(yy, v))
    np.testing.assert_allclose(f(r, r + 1).values(), f(v, v + 1))


def test_other_operators():
    r = small(vals=[-1, 0, 1, 2])
    np.testing.assert_array_equal((-r).values().ravel(), [1, 0, -1, -2])
    np.testing.assert_array_equal(abs(r).values().ravel(), [1, 0, 1, 2])
    np.testing.assert_array_equal(((r > 0) & (r < 2)).values().ravel(), [0, 0, 1, 0])
    np.testing.assert_array_equal(((r < 0) | (r > 1)).values().ravel(), [1, 0, 0, 1])
    np.testing.assert_array_equal((~(r > 0)).values().ravel(), [1, 1, 0, 0])
    np.testing.assert_array_equal(round(r / 4, 1).values().ravel(), [-0.3, 0, 0.3, 0.5])


# --- blocks ------------------------------------------------------------------

def test_read_and_write_blocks(tmp_path):
    r = pt.rast(skip_if_missing_inst_ex("logo.tif"))
    f = str(tmp_path / "blocks.tif")
    out = r * 1
    out = pt.rast(nrows=r.nrow, ncols=r.ncol, nlyrs=3, extent=r.extent, crs=r.crs)
    b = out.write_start(f)
    for row, n in zip(b["row"], b["nrows"]):
        out.write_values(r.read_values(row, n) * 2, row, n)
    x = out.write_stop()
    np.testing.assert_array_equal(x.values(), r.values() * 2)


def test_read_values_block():
    r = small(vals=range(8), nlyrs=2)
    np.testing.assert_array_equal(r.read_values(1, 1, 0, 2), [[2, 6], [3, 7]])
    with pytest.raises(IndexError):
        r.read_values(1, 2)


def test_merge_table():
    v = pt.vect(skip_if_missing_inst_ex("lux.shp"))
    d = pd.DataFrame({"ID_2": [2, 1], "x": [20, 10]})
    m = v.merge(d)
    assert m.nrow == 2
    np.testing.assert_array_equal(m["x"], [10, 20])
    i = [list(v["ID_2"]).index(k) for k in m["ID_2"]]
    np.testing.assert_allclose(m.expanse(), v.expanse()[i])


def test_layer_by_name():
    r = small(vals=range(8), nlyrs=2).set_names(["a", "b"])
    np.testing.assert_array_equal(r["b"].values(), r[[1]].values())
    assert r["b"].names == r[["b"]].names == ["b"]
    with pytest.raises((KeyError, ValueError, IndexError)):
        r["c"]
