"""
methods.py — register high-level Python functions as methods on the C++ types.

After :func:`registerMethods` is called (done once at import time by
``terra/__init__.py``), the Python-level functions from ``generics.py``,
``values.py``, ``cells.py``, etc. are accessible directly on objects:

    r.crop(e)           # instead of terra.crop(r, e)
    r.mask(mask_r)      # instead of terra.mask(r, mask_r)
    r.values()          # instead of terra.values(r)
    r.aggregate(2)      # instead of terra.aggregate(r, 2)
    v.buffer(1000)      # instead of terra.buffer(v, 1000)
    e.intersect(e2)     # SpatExtent.intersect is already C++; this is the Python alias

Only the **Python-level** wrappers are registered here.  The raw C++ methods
(e.g. ``r.classify(...)``) remain accessible but may require different argument
conventions — the registered wrappers follow the R-like Python API.
"""
from __future__ import annotations

import functools

from ._terra import SpatRaster, SpatVector, SpatExtent, SpatOptions


def _high_or_low(fn, raw):
    """
    Method that calls the Python function *fn*, or the C++ method *raw* with
    the same name if one of the arguments is a ``SpatOptions``. The Python
    functions never take that; low-level calls always do.
    """
    @functools.wraps(fn)
    def method(self, *args, **kwargs):
        if any(isinstance(a, SpatOptions) for a in args):
            return raw(self, *args, **kwargs)
        return fn(self, *args, **kwargs)
    return method


def registerMethods() -> None:
    """
    Attach high-level Python functions as methods on SpatRaster, SpatVector,
    and SpatExtent.

    Called once at import time by ``terra/__init__.py``.
    """

    # ── delayed imports to avoid circular deps ────────────────────────────────
    # We import inside the function so this module can be imported at any time
    # without triggering circular import issues.

    # ── SpatRaster methods ────────────────────────────────────────────────────

    from .dispatch import buffer, project, intersect
    from .generics import (
        crop, mask, resample,
        classify, subst, clamp, clampTS, cover, diffRaster,
        boundaries, patches, cellSize, surfArea, terrain,
        sieve, stretch, scaleLinear, scaleRaster,
        trim, flip, rotate, shift, rescale, revRaster, sortRaster,
        disagg, segregate, selectRange, rangeFill, weightedMean,
        quantileRaster, atan_2,
    )
    from .values import (
        values, set_values, focalValues,
        has_values, in_memory, sources,
        has_min_max, minMax, setMinMax, compareGeom,
    )
    from .cells import (
        cells, cellFromXY, cellFromRowCol,
        xyFromCell, rowColFromCell,
        rowFromY, colFromX,
    )
    from .aggregate import aggregate
    from .focal import focal, focal3D, focalMat
    from .zonal import zonal
    from .flowAccumulation import flowAccumulation
    from .pitfinder import pitfinder
    from .extract import extract
    from .app import app, lapp, tapp, sapp
    from .math import (
        math as rast_math, log, sqrt,
        abs_ as rast_abs, ceiling, floor, round_,
        cumsum, cumprod, cummax, cummin,
        ifel,
    )
    from .distance import distance, costDist, gridDist
    from .rasterize import rasterize
    from .sample import spatSample
    from .window import has_window, setWindow, removeWindow, extend
    from .init import init
    from .arith import (
        is_na, not_na, any_na, all_na, no_na, count_na,
        is_nan, is_finite, is_infinite,
        whichMax, whichMin, whichLyr,
        whereMax, whereMin,
        rast_sum, rast_mean, rast_min, rast_max,
        rast_median, rast_modal, stdevRast,
        compareRast,
    )
    from .levels import (
        is_factor, asFactor,
        levels, setLevels,
        cats, setCats, dropLevels, catalyze,
        has_colors, coltab, setColtab,
    )
    from .names import (
        varnames, setVarnames, longnames, setLongnames,
    )
    from .time import has_time, timeInfo, getTime, setTime
    from .write import write, update
    from .stats import row_sums, col_sums, row_means, col_means, autocor, layerCor
    from .merge import merge, mosaic
    from .coerce import asPolygons, asLines, asPoints, asArray, asMatrix, asDataFrame
    from .plot import plot, plot_rgb
    from .spatvec import crds, expanse
    from .tileApply import tileApply, getTileExtents, makeTiles

    _rast_methods = {
        # extent (R-style; backed by SpatExtent.vector = xmin, xmax, ymin, ymax)
        "xmin":           lambda self: float(self.extent.vector[0]),
        "xmax":           lambda self: float(self.extent.vector[1]),
        "ymin":           lambda self: float(self.extent.vector[2]),
        "ymax":           lambda self: float(self.extent.vector[3]),
        # geometry / metadata
        "crop": crop,
        "mask": mask,
        "buffer": buffer,
        "resample": resample,
        "project": project,
        "trim": trim,
        "flip": flip,
        "rotate": rotate,
        "shift": shift,
        "rev": revRaster,
        "aggregate": aggregate,
        "disagg": disagg,
        # values
        "values": values,
        "setValues": set_values,
        "focalValues": focalValues,
        "has_values": has_values,
        "in_memory": in_memory,
        "minMax": minMax,
        # classification / recoding
        "classify": classify,
        "subst": subst,
        "clamp": clamp,
        "ifel": ifel,
        # raster analysis
        "boundaries": boundaries,
        "patches": patches,
        "terrain": terrain,
        "flowAccumulation": flowAccumulation,
        "pitfinder": pitfinder,
        "focal": focal,
        "focal3D": focal3D,
        "zonal": zonal,
        "expanse": expanse,
        "app": app,
        "lapp": lapp,
        "tapp": tapp,
        "sapp": sapp,
        "extract": extract,
        "rasterize":      lambda self, v, **kw: rasterize(v, self, **kw),
        # cells / coordinates
        "cells": cells,
        "xyFromCell": xyFromCell,
        "cellFromXY": cellFromXY,
        # math
        "log":            lambda self, base=None: log(self) if base is None else log(self, base),
        "sqrt": sqrt,
        "abs": rast_abs,
        "ceiling": ceiling,
        "floor": floor,
        "round": round_,
        "cumsum": cumsum,
        "stretch": stretch,
        # NA
        "is_na": is_na,
        "not_na": not_na,
        "count_na": count_na,
        # summaries (global)
        "sum":            lambda self, na_rm=False: rast_sum(self, na_rm=na_rm),
        "mean":           lambda self, na_rm=False: rast_mean(self, na_rm=na_rm),
        "min":            lambda self, na_rm=False: rast_min(self, na_rm=na_rm),
        "max":            lambda self, na_rm=False: rast_max(self, na_rm=na_rm),
        "sd":             lambda self, na_rm=False: stdevRast(self, na_rm=na_rm),
        # levels / categories
        "levels": levels,
        "setLevels": setLevels,
        "cats": cats,
        "is_factor": is_factor,
        "asFactor": asFactor,
        "catalyze": catalyze,
        # time
        "has_time": has_time,
        "getTime": getTime,
        "setTime": setTime,
        # write / update
        "write": write,
        "update": update,
        # stats
        "autocor": autocor,
        "layerCor": layerCor,
        "rowSums": row_sums,
        "colSums": col_sums,
        # merge
        "merge": merge,
        "mosaic": mosaic,
        # sampling
        "sample": spatSample,
        # window
        "window": has_window,
        "setWindow": setWindow,
        "removeWindow": removeWindow,
        "extend": extend,
        # coerce
        "asLines": asLines,
        "crds": crds,
        "asPolygons": asPolygons,
        "asPoints": asPoints,
        "asArray": asArray,
        "asMatrix": asMatrix,
        "asDataFrame": asDataFrame,
        # plot
        "plot": plot,
        "plotRGB": plot_rgb,
        # tiles
        "tileApply": tileApply,
        "getTileExtents": getTileExtents,
        "makeTiles": makeTiles,
    }

    # Methods to always register: Python wrappers that supersede the C++ method
    # with the same name. The Python code uses a reference to the C++ method that
    # was captured before it was replaced (otherwise there would be recursion).
    # Other C++ methods that take a SpatOptions remain available for calls that
    # use one; see _high_or_low.
    _rast_force = {
        "crop", "mask", "buffer", "project", "names", "classify", "values",
        "aggregate", "focal", "zonal", "extract", "app", "lapp", "tapp", "sapp",
        "merge", "mosaic", "write", "plot",
        "levels", "cats", "is_factor",
        "is_na", "not_na", "sum", "mean", "min", "max",
        "xyFromCell", "cellFromXY", "setTime",
    }
    for name, fn in _rast_methods.items():
        if name in _rast_force or not hasattr(SpatRaster, name):
            setattr(SpatRaster, name, fn)
        elif "SpatOptions" in (getattr(SpatRaster, name).__doc__ or ""):
            setattr(SpatRaster, name, _high_or_low(fn, getattr(SpatRaster, name)))

    # ── SpatVector methods ────────────────────────────────────────────────────

    from .generics import (
        shift, rotate, rescale, trans, flip, disagg,
    )
    from .geom import (
        is_valid, make_valid,
        union, erase, symdif,
        spin,
        hull, delaunay, voronoi,
        simplify_geom, thin_nodes, thin, gaps,
        is_empty,
    )
    from .distance import distance
    from .aggregate import aggregate
    from .spatvec import (
        geomtype, is_lines, is_polygons, is_points, has_z,
        geom, crds,
        expanse, perim, nseg,
        fillHoles, vectAsDF, geomAsWkt,
    )
    from .relate import is_related, relate, relate_self
    from .rasterize import rasterize as rasterize_fn
    from .extract import extract as extract_fn
    from .merge import merge
    from .write import write
    _vect_methods = {
        "project": project,
        "crop": crop,
        "mask": mask,
        "buffer": buffer,
        "hull": hull,
        "voronoi": voronoi,
        "delaunay": delaunay,
        "simplify": simplify_geom,
        "thinNodes": thin_nodes,
        "thin": thin,
        "is_valid": is_valid,
        "makeValid": make_valid,
        "is_empty": is_empty,
        "union": union,
        "intersect": intersect,
        "erase": erase,
        "disagg": disagg,
        "flip": flip,
        "rotate": rotate,
        "shift": shift,
        "rescale": rescale,
        "aggregate": aggregate,
        "spin": spin,
        "gaps": gaps,
        "expanse": expanse,
        "perim": perim,
        "geomtype": geomtype,
        "has_z": has_z,
        "crds": crds,
        "geom": geom,
        "as_df": vectAsDF,
        "as_wkt": geomAsWkt,
        "relate": relate,
        "is_related": is_related,
        "distance": distance,
        "rasterize": rasterize_fn,
        "extract":        lambda self, r, **kw: extract_fn(r, self, **kw),
        "merge": merge,
        "write": write,
    }

    _vect_force = {
        "crop", "mask", "buffer", "simplify", "project",
        "union", "intersect", "erase", "merge", "write",
        "rasterize", "extract", "distance",
        "hull", "voronoi", "delaunay", "thinNodes", "is_related",
        "flip", "rotate", "shift", "rescale", "disagg", "aggregate",
    }
    for name, fn in _vect_methods.items():
        if name in _vect_force or not hasattr(SpatVector, name):
            setattr(SpatVector, name, fn)

    # ── SpatExtent methods ────────────────────────────────────────────────────

    from .extent import ext

    _ext_methods = {
        "crop":    lambda self, y, **kw: crop(y, self, **kw),
    }

    for name, fn in _ext_methods.items():
        if not hasattr(SpatExtent, name):
            setattr(SpatExtent, name, fn)

    # ── names property (getter/setter) ────────────────────────────────────────
    # Keep C++ names accessible as ``r.names`` (list) and ``r.names = [...]``
    # without shadowing internal C++ calls via a no-arg method.

    from .names import _cpp_layer_names, _set_names_inplace, _cpp_set_vect_names

    class _SpatRasterNamesProperty:
        def __get__(self, obj, objtype=None):
            if obj is None:
                return self
            return _cpp_layer_names(obj)

        def __set__(self, obj, value):
            _set_names_inplace(obj, [str(v) for v in value])

    class _SpatVectorNamesProperty:
        def __get__(self, obj, objtype=None):
            if obj is None:
                return self
            return _cpp_layer_names(obj)

        def __set__(self, obj, value):
            _cpp_set_vect_names(obj, [str(v) for v in value])

    SpatRaster.names = _SpatRasterNamesProperty()  # type: ignore[assignment]
    SpatVector.names = _SpatVectorNamesProperty()  # type: ignore[assignment]


register_methods = registerMethods
