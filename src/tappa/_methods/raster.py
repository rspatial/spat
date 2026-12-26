"""Methods of SpatRaster"""
from __future__ import annotations

import os
import shutil
import tempfile
import warnings
from typing import Any, Callable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._wrap import wrap
from ._util import (
    layer_numbers, messages, raster, sample_raster, spatoptions, template, write_blocks,
)


# ── compare, combine and split ──────────────────────────────────────────────

def _same_geom(x: Any, y: Any) -> bool:
    return x.nlyr == y.nlyr and bool(x._ptr.compareGeom(
        y._ptr, False, True, 0.1, False, True, True, False))


def all_equal(self, y: Any, maxcell: float = 100_000, tolerance: float = 1.5e-8) -> bool:
    """
    Are two rasters (nearly) the same? This compares the geometry, names, and
    the values.

    Parameters
    ----------
    y : SpatRaster
    maxcell : int
        Compare the values of a regular sample of this size if there are more
        cells. Use 0 to not compare the values.
    tolerance : float
        The largest mean relative difference that is ignored.

    Returns
    -------
    bool
    """
    if type(y) is not type(self):
        return False
    if not _same_geom(self, y) or self.names != y.names or self.crs != y.crs:
        return False
    hv = bool(np.all(self.has_values)), bool(np.all(y.has_values))
    if hv[0] != hv[1]:
        return False
    if maxcell <= 0 or not hv[0]:
        return True
    if self.ncell > maxcell:
        warnings.warn(f"[all_equal] using a sample of {int(maxcell)} cells", stacklevel=2)
    a, b = sample_raster(self, maxcell).values(), sample_raster(y, maxcell).values()
    if a.shape != b.shape or (np.isnan(a) != np.isnan(b)).any():
        return False
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    differ = a != b
    if not differ.any():
        return True
    d, size = np.abs(a[differ] - b[differ]).mean(), np.abs(a[differ]).mean()
    return bool((d / size if np.isfinite(size) and size > tolerance else d) < tolerance)


def identical(self, y: Any) -> bool:
    """
    Are two rasters exactly the same? This compares the geometry, names, and
    all cell values.

    Parameters
    ----------
    y : SpatRaster

    Returns
    -------
    bool
    """
    if not all_equal(self, y, maxcell=0):
        return False
    if not np.all(self.has_values):
        return True
    b = self.blocks(n=8)
    return all(np.array_equal(self.read_values(int(i), int(n)), y.read_values(int(i), int(n)),
                              equal_nan=True) for i, n in zip(b["row"], b["nrows"]))


def add(self, y: Any) -> None:
    """
    Add the layers of another raster. This changes the object, unlike
    ``pt.rast([r, y])`` that returns a new raster.

    Parameters
    ----------
    y : SpatRaster
    """
    y = y.copy() if y._ptr is self._ptr else y
    self._ptr.addSource(y._ptr, False, spatoptions())
    messages(self._ptr, "add")


def split(self, f: Sequence[Any]) -> List[Any]:
    """
    Split a raster into a list of rasters.

    Parameters
    ----------
    f : sequence
        The group of each layer.

    Returns
    -------
    list of SpatRaster
        One for each group, in order of appearance.
    """
    f = list(f)
    if len(f) != self.nlyr:
        raise ValueError("[split] f must have one value for each layer")
    if pd.isna(f).any():
        raise ValueError("[split] f cannot have missing values")
    return [self[[i for i, g in enumerate(f) if g == u]] for u in dict.fromkeys(f)]


def to_memory(self) -> Any:
    """Return a copy with all values in memory."""
    x = self._ptr.deepcopy()
    x.readAll()
    return raster(x, "to_memory")


def unique(
    self,
    *,
    incomparables: bool = False,
    digits: Optional[int] = None,
    na_rm: bool = True,
    as_raster: bool = False,
) -> Any:
    """
    The unique values, or unique combinations of values if there is more than
    one layer. Labels are returned for categorical layers.

    Parameters
    ----------
    incomparables : bool
        If ``True``, get the unique values of each layer, instead of the unique
        combinations.
    digits : int, optional
        Round the values to this number of digits first.
    na_rm : bool
        Do not include missing values. For combinations: only leave out the
        combination with all missing values.
    as_raster : bool
        Return a categorical raster in which each unique combination has a
        number.

    Returns
    -------
    pandas.DataFrame, a list of arrays if ``incomparables=True``, or a SpatRaster
    """
    if as_raster:
        if self.nlyr == 1:
            return self
        incomparables = False
    lev, isf = self.levels(), self.is_factor

    def label(v, i):
        if isf[i] and lev[i] is not None:
            tab = lev[i]
            v = pd.Series(v).map(dict(zip(tab.iloc[:, 0], tab.iloc[:, 1]))).to_numpy()
        return v

    u = self._ptr.unique(incomparables, float("nan") if digits is None else digits,
                         bool(na_rm), spatoptions())
    messages(self._ptr, "unique")
    if incomparables:
        return [label(np.asarray(v, dtype=float), i) for i, v in enumerate(u)]
    u = np.column_stack([np.asarray(v, dtype=float) for v in u]) if len(u) else np.empty((0, self.nlyr))
    if na_rm or as_raster:
        u = u[~np.isnan(u).all(axis=1)]
    d = pd.DataFrame({i: label(u[:, i], i) for i in range(self.nlyr)})
    d.columns = self.names
    if not as_raster:
        return d

    key = {tuple(np.where(np.isnan(r), np.inf, r)): i for i, r in enumerate(u)}

    def fun(row, nr):
        v = self.read_values(row, nr)
        if digits is not None:
            v = np.round(v, digits)
        w, inv = np.unique(np.where(np.isnan(v), np.inf, v), axis=0, return_inverse=True)
        return np.array([key.get(tuple(i), np.nan) for i in w], dtype=float)[np.ravel(inv)]

    out = write_blocks(template(self, 1), fun)
    tab = d.copy()
    tab.insert(0, "label", ["_".join(str(j) for j in i) for i in d.itertuples(index=False)])
    tab.insert(0, "ID", range(len(d)))
    return out.set_cats(0, tab)


# ── missing values, centers, categories ─────────────────────────────────────

def nany(self, na_rm: bool = False) -> Any:
    """
    Is none of the layers true? The opposite of "any".

    Parameters
    ----------
    na_rm : bool
        Ignore missing values.

    Returns
    -------
    SpatRaster
    """
    return self.app("none", na_rm=na_rm)


def _get_na_flag(x: Any) -> List[float]:
    return list(x.getNAflag())


def _set_na_flag(x: Any, value: Any) -> Any:
    y = x.deepcopy()
    v = [float("nan") if i is None else float(i) for i in np.atleast_1d(value)]
    if not y.setNAflag(v):
        messages(y, "na_flag")
        raise ValueError("cannot set this value")
    return messages(y, "na_flag")


def centroids(
    self, weighted: bool = False, na_rm: bool = True, lonlat: bool = False,
    data_frame: bool = False,
) -> Any:
    """
    The centroid of the cells that are not missing, for each layer.

    Parameters
    ----------
    weighted : bool
        Use the cell values as weights.
    na_rm : bool
        If ``False``, return the center of the extent.
    lonlat : bool
        Return longitude/latitude coordinates.
    data_frame : bool
        Return a DataFrame instead of a SpatVector.

    Returns
    -------
    SpatVector or pandas.DataFrame
    """
    import tappa as pt
    if not na_rm:
        if weighted:
            raise ValueError("[centroids] you cannot combine weighted=True with na_rm=False")
        e = self.extent
        xy = [[(e.xmin + e.xmax) / 2, (e.ymin + e.ymax) / 2]] * self.nlyr
    else:
        xy = []
        for x in self:
            xy.append(list(x._ptr.centroid(bool(weighted), spatoptions()))[:2])
            messages(x._ptr, "centroids")
    v = pt.vect(np.asarray(xy, dtype=float), type="points", crs=self.crs)
    if lonlat:
        if self.crs == "":
            warnings.warn("[centroids] the crs is not known; centroids are not transformed",
                          stacklevel=2)
        elif not self.is_lonlat:
            v = v.project("EPSG:4326")
    if data_frame:
        return pd.DataFrame(v.crds(), columns=["x", "y"])
    return v


def simplify_levels(self, filename: str = "", overwrite: bool = False) -> Any:
    """
    Combine categories that have the same label. The cells get the first value
    (ID) that has the label.

    Returns
    -------
    SpatRaster
    """
    import tappa as pt
    out = []
    for x in self:
        tab = x.levels()[0]
        if tab is not None:
            ids, labs = tab.iloc[:, 0], tab.iloc[:, 1]
            first = dict(zip(labs[::-1], ids[::-1]))
            rcl = [[i, first[k]] for i, k in zip(ids, labs) if first[k] != i]
            if rcl:
                nms = x.names
                x = x.classify(rcl).set_levels(tab[~labs.duplicated()].reset_index(drop=True))
                x.names = nms
        out.append(x)
    out = pt.rast(out)
    return out.write(filename, overwrite=overwrite) if filename else out


def combine_levels(self) -> Any:
    """
    Combine the categories of all layers, such that each layer has the same
    table with categories.

    Returns
    -------
    SpatRaster
    """
    if self.nlyr == 1:
        return self
    tabs = [i for i in self.levels() if i is not None]
    if not tabs:
        return self
    for i in tabs:
        i.columns = tabs[0].columns
    d = pd.concat(tabs, ignore_index=True).drop_duplicates()
    if d.iloc[:, 0].duplicated().any():
        raise ValueError("[combine_levels] the categories are in conflict")
    d = d.sort_values(d.columns[0]).reset_index(drop=True)
    out = self
    for i in range(self.nlyr):
        out = out.set_cats(i, d)
    out.names = self.names
    return out


# ── cells ───────────────────────────────────────────────────────────────────

def _index(x: Any, n: int) -> List[int]:
    return list(range(n)) if x is None else [int(i) for i in np.atleast_1d(x)]


def x_from_col(self, col: Any = None) -> np.ndarray:
    """
    The x coordinates of columns.

    Parameters
    ----------
    col : int or array-like, optional
        Column numbers (0-based). The default is all columns.

    Returns
    -------
    numpy.ndarray
    """
    return np.array(self._ptr.xFromCol(_index(col, self.ncol)), dtype=float)


def y_from_row(self, row: Any = None) -> np.ndarray:
    """
    The y coordinates of rows.

    Parameters
    ----------
    row : int or array-like, optional
        Row numbers (0-based). The default is all rows.

    Returns
    -------
    numpy.ndarray
    """
    return np.array(self._ptr.yFromRow(_index(row, self.nrow)), dtype=float)


def x_from_cell(self, cell: Any) -> np.ndarray:
    """The x coordinates of cells (0-based cell numbers)."""
    return np.asarray(self.xy_from_cell(cell))[:, 0]


def y_from_cell(self, cell: Any) -> np.ndarray:
    """The y coordinates of cells (0-based cell numbers)."""
    return np.asarray(self.xy_from_cell(cell))[:, 1]


def row_from_cell(self, cell: Any) -> np.ndarray:
    """The row numbers of cells (all 0-based)."""
    return np.asarray(self.row_col_from_cell(cell))[:, 0]


def col_from_cell(self, cell: Any) -> np.ndarray:
    """The column numbers of cells (all 0-based)."""
    return np.asarray(self.row_col_from_cell(cell))[:, 1]


def _combine(x, row, col):
    row, col = np.atleast_1d(row), np.atleast_1d(col)
    return np.repeat(row, len(col)), np.tile(col, len(row))


def cell_from_row_col_combine(self, row: Any, col: Any) -> np.ndarray:
    """
    The cell numbers for all combinations of the rows and columns.

    Parameters
    ----------
    row, col : int or array-like
        Row and column numbers (0-based).

    Returns
    -------
    numpy.ndarray
        Cell numbers (0-based), row by row.
    """
    return self.cell_from_row_col(*_combine(self, row, col))


def row_col_combine(self, row: Any, col: Any) -> np.ndarray:
    """
    All combinations of the rows and columns.

    Parameters
    ----------
    row, col : int or array-like
        Row and column numbers (0-based).

    Returns
    -------
    numpy.ndarray
        Matrix with two columns: row and column. Numbers that are outside of
        the raster are missing.
    """
    out = np.column_stack(_combine(self, row, col)).astype(float)
    bad = (out[:, 0] < 0) | (out[:, 0] >= self.nrow) | (out[:, 1] < 0) | (out[:, 1] >= self.ncol)
    out[bad] = np.nan
    return out


# ── distance and similarity ─────────────────────────────────────────────────

def direction(
    self, from_: bool = False, degrees: bool = False, method: str = "cosine",
    filename: str = "", overwrite: bool = False,
) -> Any:
    """
    For cells that are missing: the direction to the nearest cell that is not
    missing.

    Parameters
    ----------
    from_ : bool
        Get the direction from (instead of to) the nearest cell.
    degrees : bool
        Return degrees instead of radians.
    method : str
        For longitude/latitude data: "cosine", "haversine" or "geo".
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    nan = float("nan")
    return raster(self._ptr.rastDirection(bool(from_), bool(degrees), nan, nan, method,
                                          spatoptions(filename, overwrite)), "direction")


def _match_values(x: Any, y: Any, fun: Any, caller: str):
    """The values in *y* (matrix), with columns in the order of the layers."""
    from ..vector import SpatVector
    if not isinstance(y, (pd.DataFrame, SpatVector)):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if y.shape[1] != x.nlyr:
            raise ValueError(f"[{caller}] y must have one column for each layer")
        return y
    if isinstance(y, SpatVector):
        d = x.extract(y, fun=fun, na_rm=True, id=False) if fun else x.extract(y, id=False)
        return d.to_numpy(dtype=float)
    if set(y.columns) != set(x.names):
        raise ValueError(f"[{caller}] the names of the raster and y must match")
    return y[x.names].to_numpy(dtype=float)


def _dist_fun(fun: Any, caller: str) -> Callable:
    if callable(fun):
        return fun
    f = str(fun).lower()
    if f == "abs":
        return lambda x, y: np.abs(x[:, None, :] - y[None, :, :]).mean(axis=2)
    if f == "squared":
        return lambda x, y: ((x[:, None, :] - y[None, :, :]) ** 2).mean(axis=2)
    raise ValueError(f"[{caller}] fun must be 'squared', 'abs', or a function")


def _pairwise(x: np.ndarray, y: np.ndarray, fun: Callable, reduce: Callable) -> np.ndarray:
    out = np.empty(len(x))
    size = max(1, int(1e7 // max(1, y.size)))
    for i in range(0, len(x), size):
        out[i:i + size] = reduce(fun(x[i:i + size], y))
    return out


def best_match(
    self, y: Any, labels: Optional[Sequence[str]] = None,
    fun: Union[str, Callable] = "squared", filename: str = "", overwrite: bool = False,
) -> Any:
    """
    Classify each cell as the most similar of a set of reference values.

    Parameters
    ----------
    y : pandas.DataFrame, array, or SpatVector
        The reference values: one row for each class, and one column for each
        layer. For a SpatVector the mean of the cell values is extracted for
        each geometry.
    labels : sequence of str, optional
        Labels for the classes.
    fun : str or callable
        The dissimilarity: "squared" (mean squared difference), "abs" (mean
        absolute difference), or a function. The function gets the values of
        *n* cells (n x layers) and the *m* references (m x layers) and returns
        an n x m matrix.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster with the (0-based) row number of the best match in *y*
    """
    ref = _match_values(self, y, "mean", "best_match")
    f = _dist_fun(fun, "best_match")

    def best(d):
        bad = np.isnan(d)
        out = np.where(bad, np.inf, d).argmin(axis=1).astype(float)
        out[bad.all(axis=1)] = np.nan
        return out

    out = write_blocks(template(self, 1), lambda row, nr: _pairwise(
        self.read_values(row, nr), ref, f, best), filename, overwrite, sources=self.sources)
    if labels is not None:
        out = out.set_cats(0, pd.DataFrame({"ID": range(len(ref)), "label": list(labels)}))
    return out


def dist_values(
    self, y: Any, fun: Union[str, Callable] = "squared", *, center: bool = False,
    scale: bool = False, weights: Optional[Sequence[float]] = None,
    filename: str = "", overwrite: bool = False,
) -> Any:
    """
    The average difference between the values of each cell and a set of
    reference values.

    Parameters
    ----------
    y : pandas.DataFrame, array, or SpatVector
        The reference values, with one column for each layer. For a SpatVector
        the cell values are extracted.
    fun : str or callable
        "squared", "abs", or a function; see :meth:`best_match`.
    center, scale : bool
        Center or scale the values of the raster first. Only if *y* is a
        SpatVector.
    weights : sequence of float, optional
        The weight of each layer.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    from ..vector import SpatVector
    x = self
    if (center or scale) and isinstance(y, SpatVector):
        x = x.scale(center, scale)
    ref = _match_values(x, y, None, "dist_values")
    w = None
    if weights is not None:
        w = np.abs(np.asarray(weights, dtype=float))
        if len(w) != self.nlyr or not (w > 0).any():
            raise ValueError("[dist_values] weights must have one number for each layer")
        w = w / w.max()
    f = _dist_fun(fun, "dist_values")

    def values(row, nr):
        v = x.read_values(row, nr)
        return _pairwise(v if w is None else v * w, ref, f, lambda d: d.mean(axis=1))

    return write_blocks(template(self, 1), values, filename, overwrite, sources=self.sources)


# ── terrain ─────────────────────────────────────────────────────────────────

def viewshed(
    self, loc: Any, observer: float = 1.80, target: float = 0, curvcoef: float = 6 / 7,
    output: str = "yes/no", filename: str = "", overwrite: bool = False,
) -> Any:
    """
    The area that can be seen from a location. The raster has elevation data.

    Parameters
    ----------
    loc : sequence of two floats, or int
        The x and y coordinate of the observer; or a (0-based) cell number.
    observer : float
        Height of the eyes of the observer above the elevation.
    target : float
        Height of the target above the elevation.
    curvcoef : float
        Coefficient for the effect of the curvature of the earth and refraction.
    output : str
        "yes/no" (is it visible), "sea" (the height above sea level that would
        be visible) or "land" (the height above the elevation).
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    ops = ["yes/no", "sea", "land"]
    if output.lower() not in ops:
        raise ValueError(f"[viewshed] output must be one of {ops}")
    loc = np.ravel(loc)
    if len(loc) == 1:
        loc = np.ravel(self.xy_from_cell(loc))
    pars = [float(loc[0]), float(loc[1]), float(observer), float(target)]
    return raster(self._ptr.view(pars, [1.0, 0.0, 2.0, 3.0], curvcoef, 2, 0.0,
                                 ops.index(output.lower()) + 1,
                                 spatoptions(filename, overwrite)), "viewshed")


def _deviation(x: str) -> int:
    if x.lower() not in ("ltd", "lad"):
        raise ValueError("deviation_type must be 'ltd' or 'lad'")
    return int(x.lower() == "lad")


def flow_dir(
    self, lambda_: float = 0.5, deviation_type: str = "ltd", max_iters: int = 1_000_000,
    filename: str = "", overwrite: bool = False,
) -> Any:
    """
    Flow direction computed with a D8 algorithm that uses the least deviation
    along the flow path (D8-LTD or D8-LAD; Orlandini et al., 2003). The raster
    has elevation data. See :meth:`terrain` for the standard D8 method.

    Parameters
    ----------
    lambda_ : float
        Weight of the deviation in upstream cells, between 0 and 1.
    deviation_type : str
        "ltd" (least transverse deviation) or "lad" (least angular deviation).
    max_iters : int
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    lad = _deviation(deviation_type)
    out = raster(self._ptr.d8ltd(float(lambda_), lad, int(max_iters),
                                 spatoptions(filename, overwrite)), "flow_dir")
    out.names = [f"flowdir_{deviation_type.lower()}_l={lambda_:g}"]
    return out


def watershed(self, pourpoint: Any, filename: str = "", overwrite: bool = False) -> Any:
    """
    The area that drains to a point. The raster has flow directions, computed
    with ``terrain("flowdir")``.

    Parameters
    ----------
    pourpoint : sequence of two floats
        The x and y coordinate of the point.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    cell = np.ravel(self.cell_from_xy(np.reshape(np.asarray(pourpoint, dtype=float), (-1, 2))))
    if len(cell) != 1 or np.isnan(cell[0]):
        raise ValueError("[watershed] the pourpoint is not on the raster")
    return raster(self._ptr.watershed2(int(cell[0]), spatoptions(filename, overwrite)), "watershed")


def pitfiller(
    self, pit: Any, flowdir: Any = None, niter: int = 10, lambda_: float = 0,
    deviation_type: str = "lad", max_iters: int = 1_000_000, u: float = 1, d: float = 300,
    beta: float = 0.9, theta_exp: float = 0.5, filename: str = "", overwrite: bool = False,
) -> Any:
    """
    Fill the pits in elevation data, by solving an equation of landscape
    evolution.

    Parameters
    ----------
    pit : SpatRaster
        The pits, computed with :meth:`pitfinder`.
    flowdir : SpatRaster, optional
        Flow direction. By default this is computed with :meth:`flow_dir`.
    niter : int
        Number of iterations.
    lambda_, deviation_type, max_iters
        See :meth:`flow_dir`.
    u, d, beta, theta_exp : float
        Parameters of the equation: uplift, diffusivity, erodibility, and the
        exponent of the drained area.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    import tappa as pt
    lad = _deviation(deviation_type)
    if flowdir is None:
        flowdir = flow_dir(self, lambda_, deviation_type, max_iters)
    elif isinstance(flowdir, str):
        flowdir = pt.rast(flowdir)
    flowdir = flowdir.mask(pit > 0, mask_values=[1])
    return raster(self._ptr.pitfillerm(
        pit._ptr, flowdir._ptr, int(niter), float(lambda_), lad, int(max_iters), float(u),
        float(d), float(beta), float(theta_exp), spatoptions(filename, overwrite)), "pitfiller")


# ── holes ───────────────────────────────────────────────────────────────────

def fill_holes(self, nearest: bool = False) -> Any:
    """
    Fill holes: areas with missing values that are surrounded by cells with the
    same value.

    Parameters
    ----------
    nearest : bool
        Also fill holes that are surrounded by cells with different values, with
        the value of the nearest cell.

    Returns
    -------
    SpatRaster
    """
    import tappa as pt

    def fill(x):
        r = x
        p = x.as_polygons()
        name = p.names[0]
        h = p.fill_holes(inverse=True)
        if h.nrow > 0:
            r = h.rasterize(r, h.names[0], update=True)
        if nearest:
            a = p.fill_holes().aggregate().fill_holes(inverse=True)
            if a.nrow > 0:
                cells = np.unique(np.asarray(x.cells(a))[:, 1])
                cells = cells[~np.isnan(cells)]
                pts = pt.vect(self.xy_from_cell(cells), type="points", crs=x.crs)
                to = pts.nearest(p, centroids=False)["to_id"].astype(int)
                v = r.values().copy()
                v[cells.astype(int), 0] = np.asarray(p[name], dtype=float)[to]
                r = r.set_values(v)
        r.names = x.names
        return r

    return pt.rast([fill(x) for x in self])


# ── chunks ──────────────────────────────────────────────────────────────────

def chunk(
    self, fun: Callable, *args: Any, n: Any = None, buffer: int = 0,
    filename: str = "", overwrite: bool = False, **kwargs: Any,
) -> Any:
    """
    Run a function for parts (chunks) of a raster, and merge the results. This
    can be useful for functions that need all values in memory.

    Parameters
    ----------
    fun : callable
        Function that gets a SpatRaster and returns a SpatRaster.
    *args, **kwargs
        Additional arguments for *fun*.
    n : int or two ints, optional
        The number of rows and columns of the chunks. By default this depends
        on the memory that is available.
    buffer : int or two ints
        The number of rows and columns to add to each side of a chunk. These
        are removed from the result.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    import tappa as pt
    if n is None:
        m = mem_info(self, 6)
        k = max(2, round(m["needed"] / max(m["available"], 1e-9)))
        n = max(1, round(max(self.nrow, self.ncol, self.nlyr) / k))
    g = np.asarray(self.get_tile_extents(n, extend=False, buffer=buffer), dtype=float)
    by, bx = (np.resize(np.atleast_1d(buffer), 2) * [self.yres, self.xres]).tolist()
    e = self.extent
    tmp = tempfile.mkdtemp(prefix="tappa_")
    try:
        parts = []
        for i, (xmin, xmax, ymin, ymax) in enumerate(g):
            r = fun(self.set_window(pt.ext(xmin, xmax, ymin, ymax)), *args, **kwargs)
            f = os.path.join(tmp, f"tmp{i}.tif")
            if bx or by:
                # do not remove cells at the edge of the raster
                x = r.extent
                core = pt.ext(
                    x.xmin + (0 if x.xmin <= e.xmin + self.xres / 2 else bx),
                    x.xmax - (0 if x.xmax >= e.xmax - self.xres / 2 else bx),
                    x.ymin + (0 if x.ymin <= e.ymin + self.yres / 2 else by),
                    x.ymax - (0 if x.ymax >= e.ymax - self.yres / 2 else by))
                r = r.crop(core)
            parts.append(r.write(f, overwrite=True))
        out = pt.sprc(parts).merge(filename=filename, overwrite=overwrite)
        if not out.in_memory and any(str(s).startswith(tmp) for s in out.sources):
            out = out.to_memory()
        return out
    finally:
        parts = None
        shutil.rmtree(tmp, ignore_errors=True)


def mem_info(self, n: int = 1) -> dict:
    """
    Estimate the memory needed to process this raster.

    Parameters
    ----------
    n : int
        The number of copies of the raster that are needed.

    Returns
    -------
    dict
        ``needed`` and ``available`` (GB); ``memfrac``, the fraction of the
        memory that can be used; ``chunk_rows``, the number of rows to process
        at the same time; and ``fits_mem``.
    """
    opt = spatoptions()
    opt.ncopies = max(0, int(n))
    v = list(self._ptr.mem_needs(opt))
    gb = 1024 ** 3 / 8
    return {"needed": v[0] / gb, "available": v[1] / gb, "memfrac": v[2],
            "chunk_rows": int(v[3]), "fits_mem": bool(round(v[4]))}


# ── extract along lines ─────────────────────────────────────────────────────

def extract_along(
    self, y: Any, *, id: bool = True, cells: bool = False, xy: bool = False,
    online: bool = False, bilinear: bool = True,
) -> "pd.DataFrame":
    """
    Extract values along lines, in the order of the nodes of each line.

    Parameters
    ----------
    y : SpatVector
        Lines.
    id : bool
        Include the (0-based) number of the line.
    cells : bool
        Include the (0-based) cell numbers.
    xy : bool
        Include the coordinates of the cells.
    online : bool
        If ``xy=True``, get the coordinates and values of the points on the line
        that are nearest to the cell centers.
    bilinear : bool
        Use bilinear interpolation if ``online=True``.

    Returns
    -------
    pandas.DataFrame
    """
    import tappa as pt
    if not y.is_lines:
        raise ValueError("[extract_along] y must be lines")
    empty = template(self, 1)
    g = y.geom()
    e, margin = self.extent, 2 * max(self.res)
    ids, cell = [], []
    for i in range(y.nrow):
        gi = g[g[:, 0] == g[:, 0].min() + i]
        for part in pd.unique(gi[:, 1]):
            p = gi[gi[:, 1] == part][:, 2:4]
            for a, b in zip(p[:-1], p[1:]):
                (x0, x1), (y0, y1) = sorted([a[0], b[0]]), sorted([a[1], b[1]])
                if x0 > e.xmax or x1 < e.xmin or y0 > e.ymax or y1 < e.ymin:
                    continue
                seg = pt.vect(np.array([[1, 1, *a], [1, 1, *b]]), type="lines", crs=self.crs)
                rc = empty.crop(pt.ext(x0 - margin, x1 + margin, y0 - margin, y1 + margin))
                cxy = np.asarray(seg.rasterize(rc, touches=True).crds(), dtype=float)
                if len(cxy) == 0:
                    continue
                row = np.asarray(self.row_from_y(cxy[:, 1]), dtype=float)
                col = np.asarray(self.col_from_x(cxy[:, 0]), dtype=float)
                o = np.lexsort((col if a[0] < b[0] else -col, -row if a[1] < b[1] else row))
                k = np.asarray(self.cell_from_row_col(row[o].astype(int), col[o].astype(int)))
                cell.append(k)
                ids.append(np.full(len(k), i))
    if not cell:
        out = pd.DataFrame({"ID": [], "cell": [], **({"x": [], "y": []} if xy else {}),
                            **{n: [] for n in self.names}})
    else:
        ids, k = np.concatenate(ids), np.concatenate(cell).astype(int)
        out = pd.DataFrame({"ID": ids, "cell": k})
        c = np.asarray(self.xy_from_cell(k), dtype=float)
        method = "simple"
        if xy:
            if online:
                pts = pt.vect(c, type="points", crs="local")
                c = np.asarray(pts.nearest(y.set_crs("local")).crds(), dtype=float)
                method = "bilinear" if bilinear else "simple"
            out["x"], out["y"] = c[:, 0], c[:, 1]
        v = self.extract(pt.vect(c, type="points", crs=self.crs), method=method, id=False)
        out = pd.concat([out, v.reset_index(drop=True)], axis=1)
    drop = [n for n, keep in (("ID", id), ("cell", cells)) if not keep]
    return out.drop(columns=drop)


# ── contour lines ───────────────────────────────────────────────────────────

def as_contour(self, levels: Any = None, maxcells: float = 100_000) -> Any:
    """
    Contour lines. This requires the ``matplotlib`` package.

    Parameters
    ----------
    levels : int or sequence of float, optional
        The (approximate) number of levels, or the levels.
    maxcells : int
        Use a regular sample if there are more cells.

    Returns
    -------
    SpatVector
        Lines, with the attribute "level".
    """
    import tappa as pt
    from matplotlib.ticker import MaxNLocator
    import contourpy

    x = sample_raster(self[[0]], maxcells)
    z = np.ma.masked_invalid(x.values().reshape(x.nrow, x.ncol))
    if levels is None or np.ndim(levels) == 0:
        n = 10 if levels is None else int(levels)
        levels = MaxNLocator(n).tick_values(float(z.min()), float(z.max()))
    gen = contourpy.contour_generator(x_from_col(x), y_from_row(x), z)
    geom, level = [], []
    for lev in levels:
        lines = [i for i in gen.lines(float(lev)) if len(i) > 1]
        for part, line in enumerate(lines):
            k = len(line)
            geom.append(np.column_stack([np.full(k, len(level) + 1), np.full(k, part + 1), line]))
        if lines:
            level.append(float(lev))
    if not geom:
        raise ValueError("[as_contour] there are no contour lines for these levels")
    v = pt.vect(np.vstack(geom), type="lines", crs=self.crs)
    v["level"] = np.array(level)
    return v


# ── time ────────────────────────────────────────────────────────────────────

def fill_time(self, filename: str = "", overwrite: bool = False) -> Any:
    """
    Add empty layers for missing time steps, such that the difference in time
    between layers is constant.

    Returns
    -------
    SpatRaster
    """
    import tappa as pt
    if not self.has_time or any(t is None for t in self.time):
        raise ValueError("[fill_time] there are missing time values")
    tm = np.array(self._ptr.time_raw, dtype=float)
    if len(np.unique(tm)) < len(tm):
        raise ValueError("[fill_time] there are duplicate time values")
    step, zone = self._ptr.timestep, self._ptr.timezone
    order = np.argsort(tm)
    x, tm = self, tm[order]
    if (np.diff(order) < 0).any():
        warnings.warn("[fill_time] sorting layers", stacklevel=2)
        x = self[order.tolist()]
    if len(tm) > 1:
        # steps of a month or year do not have a constant number of seconds
        if step in ("months", "yearmonths", "years"):
            month = pd.to_datetime(tm, unit="s").to_period("M")
            v = np.array([p.year * 12 + p.month - 1 for p in month])
            new = np.arange(v[0], v[-1] + 1, np.diff(v).min())
            full = np.array([pd.Timestamp(int(i // 12), int(i % 12) + 1, 15, 12).timestamp()
                             for i in new])
        else:
            v = tm
            new = full = np.arange(tm[0], tm[-1] + 1e-6, np.diff(tm).min())
        pos = {k: i for i, k in enumerate(v)}
        idx = [pos.get(k, len(tm)) for k in new]
        if len(tm) in idx:
            nms = x.names
            empty = template(x, 1).init(float("nan"))
            x = pt.rast([x, empty])[idx]
            x.names = [nms[i] if i < len(nms) else "" for i in idx]
        x = x.copy()
        x._ptr.setTime([int(i) for i in full], step, zone)
        messages(x._ptr, "fill_time")
    return x.write(filename, overwrite=overwrite) if filename else x


# ── color ───────────────────────────────────────────────────────────────────

def _get_rgb(x: Any) -> Optional[List[int]]:
    return [int(i) for i in x.getRGB()] if x.rgb else None


def _set_rgb(x: Any, value: Any, type: str = "rgb") -> Any:
    y = x.deepcopy()
    if value is None:
        y.removeRGB()
        return messages(y, "set_rgb")
    idx = layer_numbers(wrap(y), value)
    if len(idx) not in (3, 4):
        raise ValueError("[set_rgb] value must have length 3 or 4")
    y.setRGB(idx[0], idx[1], idx[2], idx[3] if len(idx) == 4 else -99, type)
    return messages(y, "set_rgb")


def set_rgb(self, value: Any = (0, 1, 2), type: str = "rgb") -> Any:
    """
    Return a copy for which the layers are the red, green, blue (and alpha)
    channels of an image.

    Parameters
    ----------
    value : sequence of int or str
        Three or four (0-based) layer numbers, or layer names. Use ``None`` to
        remove the channels.
    type : str
        The color space: "rgb", "hsv", "hsi" or "hsl".

    Returns
    -------
    SpatRaster
    """
    return wrap(_set_rgb(self._ptr, value, type))


def _median_cut(v: np.ndarray, n: int = 256) -> np.ndarray:
    """Assign each color (row) to one of at most *n* groups of similar colors."""
    groups = [np.arange(len(v))]
    spread = [np.ptp(v, axis=0).max() if len(v) else 0]
    while len(groups) < n:
        i = int(np.argmax(spread))
        if spread[i] <= 0:
            break
        g = groups[i]
        p = int(np.argmax(np.ptp(v[g], axis=0)))
        high = v[g, p] >= np.median(v[g, p])
        if high.all():
            high = v[g, p] > v[g, p].min()
        for j, part in ((i, g[high]), (len(groups), g[~high])):
            if j == i:
                groups[i], spread[i] = part, np.ptp(v[part], axis=0).max()
            else:
                groups.append(part)
                spread.append(np.ptp(v[part], axis=0).max())
    out = np.empty(len(v), dtype=int)
    for i, g in enumerate(groups):
        out[g] = i
    return out


def colorize(
    self, to: str = "hsv", *, alpha: bool = False, stretch: Optional[str] = None,
    grays: bool = False, na_zero: bool = False, filename: str = "", overwrite: bool = False,
) -> Any:
    """
    Change the color space.

    Parameters
    ----------
    to : str
        "hsv", "hsl" or "hsi" (from RGB); "rgb" (from one of these, or from a
        single layer with a color table); or "col" (a single layer with a color
        table with at most 256 colors).
    alpha : bool
        Include the alpha channel when going from a color table to RGB.
    stretch : str, optional
        "lin" or "hist". Stretch the values before making a color table.
    grays : bool
        Make a color table with shades of gray.
    na_zero : bool
        Treat missing values as zero when making a color table.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    to = to.lower()
    opt = spatoptions(filename, overwrite)
    if to in ("hsi", "hsl", "hsv"):
        return raster(self._ptr.rgb2hsx(to, opt), "colorize")
    if to == "rgb":
        if self.nlyr > 1:
            return raster(self._ptr.hsx2rgb(opt), "colorize")
        tab = self.coltab()[0]
        if tab is None:
            raise ValueError("[colorize] the raster does not have a color table")
        tab = np.asarray(pd.DataFrame(tab).iloc[:, :5], dtype=float)
        k = 4 if alpha else 3
        look = {i[0]: i[1:k + 1] for i in tab}
        nan = np.full(k, np.nan)

        def fun(row, nr):
            u, inv = np.unique(self.read_values(row, nr)[:, 0], return_inverse=True)
            return np.array([look.get(i, nan) for i in u])[np.ravel(inv)]

        out = template(self, k, ["red", "green", "blue", "alpha"][:k])
        out = write_blocks(out, fun, filename, overwrite, sources=self.sources)
        return set_rgb(out, list(range(k)))
    if to != "col":
        raise ValueError("[colorize] 'to' should be 'rgb', 'col', 'hsi', 'hsl', or 'hsv'")

    idx = self.rgb
    if idx is None:
        raise ValueError("[colorize] the raster does not have RGB channels; see set_rgb")
    x = self[idx]
    if stretch == "lin":
        x = x.stretch(minq=0.02, maxq=0.98)
    elif stretch is not None:
        from .._core.plot import _stretch_band
        v = x.values()
        x = x.set_values(np.column_stack([
            np.ravel(_stretch_band(v[:, i], "hist")) for i in range(v.shape[1])]))
    if na_zero:
        x = x.classify([[float("nan"), 0]])
    if grays:
        return raster(x._ptr.rgb2col(0, 1, 2, opt), "colorize")
    v = x.values()
    if v.shape[1] == 4:
        v[:, 3] = v[:, 3] * 255
    ok = ~np.isnan(v).any(axis=1)
    colors, inv = np.unique(v[ok], axis=0, return_inverse=True)
    g = _median_cut(colors)[np.ravel(inv)]
    med = pd.DataFrame(v[ok]).groupby(g).median()
    out = np.full(len(v), np.nan)
    out[ok] = g
    r = template(self, 1).set_values(out)
    tab = med.round().astype(int)
    tab.columns = ["red", "green", "blue", "alpha"][:tab.shape[1]]
    tab.insert(0, "value", med.index)
    if tab.shape[1] == 4:
        tab["alpha"] = 255
    r = r.set_coltab(tab.reset_index(drop=True))
    if filename:
        r = r.write(filename, overwrite=overwrite)
        if not any(r.has_colors):
            r = r.set_coltab(tab.reset_index(drop=True))
    return r


