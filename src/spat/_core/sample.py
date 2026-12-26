"""
sample.py — spatial sampling of SpatRaster and SpatExtent.
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING, Union
import math
import numpy as np

from .._terra import SpatRaster, SpatVector, SpatExtent, SpatOptions
from ._helpers import messages

if TYPE_CHECKING:
    import pandas as pd


def _opt() -> SpatOptions:
    return SpatOptions()


def _read_all_values(x: SpatRaster) -> np.ndarray:
    """Return (ncell, nlyr) float array, row-major order."""
    nr, nc, nl = x.nrow(), x.ncol(), x.nlyr()
    x.readStart()
    try:
        raw = x.readValues(0, nr, 0, nc)
    finally:
        x.readStop()
    arr = np.array(raw, dtype=float)
    # readValues returns values layer-by-layer (BSQ): lyr0[all cells], lyr1[all cells], …
    # reshape to (nlyr, ncell) then transpose to (ncell, nlyr)
    if nl > 1:
        arr = arr.reshape(nl, nr * nc).T
    else:
        arr = arr.reshape(nr * nc, 1)
    return arr


def _regular_nr_nc(x: SpatRaster, size: int) -> tuple[int, int]:
    """Compute (nr_sub, nc_sub) for a regular subgrid of ~size cells."""
    nr_r, nc_r = x.nrow(), x.ncol()
    nc_total = nr_r * nc_r
    if size >= nc_total:
        return nr_r, nc_r
    f = math.sqrt(size / nc_total)
    nr_sub = max(1, int(math.ceil(nr_r * f)))
    nc_sub = max(1, int(math.ceil(nc_r * f)))
    return nr_sub, nc_sub


def _regular_cells_0based(x: SpatRaster, nr_sub: int, nc_sub: int) -> np.ndarray:
    """0-based cell indices on a regular (nr_sub × nc_sub) subgrid of *x*."""
    nr_r, nc_r = x.nrow(), x.ncol()
    row_step = nr_r / nr_sub
    col_step = nc_r / nc_sub
    rows = np.array([int((i + 0.5) * row_step) for i in range(nr_sub)], dtype=int)
    cols = np.array([int((j + 0.5) * col_step) for j in range(nc_sub)], dtype=int)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return (rr.ravel() * nc_r + cc.ravel()).astype(int)


def _build_df(
    x: SpatRaster,
    cell_idx: np.ndarray,
    val_arr: np.ndarray,
    want_cells: bool,
    want_xy: bool,
    want_values: bool,
) -> "pd.DataFrame":
    """Build a pandas DataFrame from 0-based *cell_idx* and extracted *val_arr*."""
    import pandas as pd

    d: dict = {}
    if want_cells:
        d["cell"] = cell_idx.astype(float)
    if want_xy:
        cell_floats = cell_idx.astype(float).tolist()
        xy_raw = x.xyFromCell(cell_floats)
        d["x"] = np.array(xy_raw[0], dtype=float)
        d["y"] = np.array(xy_raw[1], dtype=float)
    if want_values:
        from .names import _cpp_layer_names
        lyr_names = _cpp_layer_names(x) if hasattr(x, "names") else []
        nl = val_arr.shape[1] if val_arr.ndim == 2 else 1
        if not lyr_names or len(lyr_names) != nl:
            lyr_names = [f"lyr{i + 1}" for i in range(nl)]
        for i, nm in enumerate(lyr_names):
            d[nm] = val_arr[:, i] if val_arr.ndim == 2 else val_arr
    return pd.DataFrame(d)


def _rng() -> "np.random.Generator":
    """A random number generator that depends on ``numpy.random.seed``"""
    return np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))


def _cell_values(x: SpatRaster, cells: np.ndarray) -> np.ndarray:
    """The values of (0-based) cells; one column for each layer"""
    if len(cells) == 0:
        return np.empty((0, x.nlyr()))
    v = x.extractCell(np.asarray(cells, dtype=float).tolist(), _opt())
    messages(x, "spat_sample")
    return np.array(v, dtype=float).reshape(x.nlyr(), -1).T


def _row_weights(x: SpatRaster) -> Optional[np.ndarray]:
    """
    The relative area of the cells in each row if the coordinates are
    longitude/latitude; None otherwise.
    """
    lonlat = x.isLonLat() if x.get_crs("wkt") else x.couldBeLonLat()
    if not lonlat:
        return None
    y = np.asarray(x.yFromRow(list(range(x.nrow()))), dtype=float)
    return np.abs(np.cos(np.pi * y / 180))


def _choose(rng, cells: np.ndarray, size: int, replace: bool, w: Optional[np.ndarray]) -> np.ndarray:
    """Sample from *cells*, with weights *w*"""
    if w is not None:
        ok = w > 0
        cells, w = cells[ok], w[ok]
        w = w / w.sum() if len(w) else w
    if len(cells) == 0:
        return cells
    if not replace:
        size = min(size, len(cells))
    return rng.choice(cells, size=size, replace=replace, p=w)


def _random_cells(x: SpatRaster, size: int, replace: bool, na_rm: bool, exhaustive: bool,
                  exp: float) -> np.ndarray:
    rng = _rng()
    nr, nc = x.nrow(), x.ncol()
    n = nr * nc
    w = _row_weights(x)
    small = 2 ** 24

    if na_rm and (exhaustive or n * x.nlyr() <= small):
        # all cells that are not NA
        ok = []
        step = max(1, small // (nc * x.nlyr()))
        x.readStart()
        try:
            messages(x, "spat_sample")
            for row in range(0, nr, step):
                k = min(step, nr - row)
                v = np.array(x.readValues(row, k, 0, nc), dtype=float).reshape(x.nlyr(), -1)
                ok.append(np.flatnonzero(~np.isnan(v).any(axis=0)) + row * nc)
        finally:
            x.readStop()
        ok = np.concatenate(ok)
        return _choose(rng, ok, size, replace, None if w is None else w[ok // nc])

    if not replace and size >= n:
        cells = np.arange(n)
        return cells[~np.isnan(_cell_values(x, cells)).any(axis=1)] if na_rm else cells
    if not na_rm and n <= small:
        return _choose(rng, np.arange(n), size, replace, None if w is None else np.repeat(w, nc))

    # large rasters: do not consider all cells
    out = np.empty(0, dtype=np.int64)
    m = int(size * (max(1, exp) if na_rm else 1.5)) + 1
    for _ in range(10):
        if w is None:
            k = rng.integers(0, n, m)
        else:
            k = rng.choice(nr, m, p=w / w.sum()) * nc + rng.integers(0, nc, m)
        if na_rm:
            k = k[~np.isnan(_cell_values(x, k)).any(axis=1)]
        out = np.concatenate([out, k])
        if not replace:
            out = out[np.sort(np.unique(out, return_index=True)[1])]
        if len(out) >= size:
            break
    return out[:size]


def _group_sizes(rng, size: int, n: int, each: bool) -> np.ndarray:
    if each:
        return np.full(n, size)
    out = np.full(n, size // n)
    out[rng.choice(n, size - out.sum(), replace=False)] += 1
    return out


def _stratified_cells(x: SpatRaster, size: int, replace: bool, each: bool,
                      weights: Optional[SpatRaster]) -> tuple:
    """The cells, and whether there are fewer than requested for any of the groups"""
    rng = _rng()
    if weights is None:
        v = x.sampleStratifiedCells(float(size), bool(each), bool(replace),
                                    int(rng.integers(1, 2 ** 31 - 1)), _opt())
        messages(x, "spat_sample")
        cells = np.array(v[0], dtype=float).astype(np.int64)
        groups = len(np.unique(np.array(v[1], dtype=float)))
        return cells, len(cells) < (size * groups if each else size)
    if not isinstance(weights, SpatRaster):
        raise TypeError("spat_sample: weights must be a SpatRaster")
    g = x.geometry(1, False, False, False, False)
    if not g.compareGeom(weights, False, False, 0.1, False, True, True, False):
        raise ValueError(f"spat_sample: x and weights do not match: {g.getError()}")
    v, w = _read_all_values(x)[:, 0], _read_all_values(weights)[:, 0]
    ok = np.flatnonzero(~np.isnan(v) & (w > 0))
    u = np.unique(v[ok])
    out, few = [], False
    if len(u):
        for i, n in zip(u, _group_sizes(rng, size, len(u), each)):
            k = ok[v[ok] == i]
            out.append(_choose(rng, k, n, replace, w[k]))
            few = few or len(out[-1]) < n
    return (np.concatenate(out) if out else np.empty(0, dtype=np.int64)), few


def spat_sample(
    x: Union[SpatRaster, SpatExtent],
    size: int,
    method: str = "random",
    *,
    replace: bool = False,
    na_rm: bool = False,
    as_raster: bool = False,
    as_points: bool = False,
    values: bool = True,
    cells: bool = False,
    xy: bool = False,
    lonlat: Optional[bool] = None,
    exact: bool = False,
    warn: bool = True,
    weights: Optional[SpatRaster] = None,
    exp: float = 5,
    exhaustive: bool = False,
    each: bool = True,
) -> Union["pd.DataFrame", SpatVector, SpatRaster, np.ndarray]:
    """
    Draw a spatial sample from a SpatRaster or SpatExtent.

    Use ``numpy.random.seed`` to get a sample that can be reproduced.

    Parameters
    ----------
    x : SpatRaster or SpatExtent
    size : int
        Number of samples. For ``method="stratified"`` this is the number for
        each group, unless *each* is False.
    method : str
        ``"random"`` (default); ``"regular"``; ``"stratified"``: the values of
        the first layer are the groups to sample from; or ``"weights"``: the
        values of the first layer are the probability weights. For random
        samples from longitude/latitude data, the difference in the size of the
        cells is considered.
    replace : bool
        Sample with replacement.
    na_rm : bool
        Exclude NA cells.
    as_raster : bool
        Return sampled cells as a SpatRaster mask.
    as_points : bool
        Return sampled cells as a SpatVector of points.
    values : bool
        Include cell values in the output.
    cells : bool
        Include cell numbers.
    xy : bool
        Include x/y coordinates.
    lonlat : bool, optional
        For a SpatExtent: are the coordinates longitude/latitude?
    exact : bool
        For regular sampling: trim to exactly *size* cells when the subgrid
        overshoots.
    warn : bool
        Warn when fewer samples than requested are available.
    weights : SpatRaster, optional
        Probability weights for ``method="stratified"``. Cells with a missing
        value, or a value that is not larger than zero, are not used.
    exp : float
        If *na_rm* is True: a larger sample (*size* times *exp*) is taken from
        large rasters, from which the cells that are NA are removed.
    exhaustive : bool
        If *na_rm* is True: first find all cells that are not NA. This is slower
        for large rasters, but it is useful if most cells are NA.
    each : bool
        For ``method="stratified"``: if False, *size* is the total sample size;
        it is divided by the number of groups.

    Returns
    -------
    pandas.DataFrame, SpatVector, SpatRaster, or numpy.ndarray
    """
    size = max(1, int(round(size)))

    if isinstance(x, SpatExtent):
        return _sample_extent(x, size, method, lonlat, as_points, exact)

    method = method.lower()
    if method not in ("random", "regular", "stratified", "weights"):
        raise ValueError("method must be 'random', 'regular', 'stratified', or 'weights'; "
                         f"got {method!r}")
    if weights is not None and method != "stratified":
        raise ValueError("spat_sample: weights can only be used with method='stratified'")

    if as_raster:
        if method == "random":
            seed = int(np.random.randint(1, 2 ** 31 - 1))
            return messages(x.sampleRandomRaster(float(size), replace, seed), "spat_sample")
        if method == "regular":
            return messages(x.sampleRegularRaster(float(size), False), "spat_sample")
        raise ValueError("spat_sample: use method='random' or 'regular' if as_raster=True")

    few = False
    if method == "random":
        cell_idx = _random_cells(x, size, replace, na_rm, exhaustive, exp)
        few = len(cell_idx) < size
    elif method == "regular":
        nr_sub, nc_sub = _regular_nr_nc(x, size)
        cell_idx = _regular_cells_0based(x, nr_sub, nc_sub)
        if exact and len(cell_idx) > size:
            cell_idx = cell_idx[:size]
    elif method == "stratified":
        cell_idx, few = _stratified_cells(x, size, replace, each, weights)
    else:
        w = _read_all_values(x)[:, 0]
        ok = np.flatnonzero(w > 0)
        cell_idx = _choose(_rng(), ok, size, replace, w[ok])
        few = len(cell_idx) < size

    val_arr = _cell_values(x, cell_idx) if values or (na_rm and method != "random") else None
    if na_rm and method != "random":
        ok = ~np.isnan(val_arr).any(axis=1)
        cell_idx, val_arr = cell_idx[ok], val_arr[ok]
    if few and warn:
        import warnings
        warnings.warn("spat_sample: fewer cells are available than requested"
                      + (" for one or more groups" if method == "stratified" else ""), stacklevel=2)

    if as_points:
        out = _cells_to_points(x, cell_idx)
        if (values or cells or xy) and len(cell_idx):
            from .values import _set_vect_values
            out = _set_vect_values(out, _build_df(x, cell_idx, val_arr, cells, xy, values))
        return out
    return _build_df(x, cell_idx, val_arr, cells, xy, values)


def _cells_to_points(x: SpatRaster, cell_idx: np.ndarray) -> SpatVector:
    """Convert 0-based cell indices to a SpatVector of points."""
    cell_floats = cell_idx.astype(float).tolist()
    xy_raw = x.xyFromCell(cell_floats)
    coords = np.column_stack([
        np.array(xy_raw[0], dtype=float),
        np.array(xy_raw[1], dtype=float),
    ])
    from .vect import vect
    return vect(coords, type="points", crs=x.get_crs("wkt"))


def _sample_extent(
    x: SpatExtent,
    size: int,
    method: str,
    lonlat: Optional[bool],
    as_points: bool,
    exact: bool,
) -> Union[np.ndarray, SpatVector]:
    method = method.lower()
    if method not in ("random", "regular"):
        raise ValueError("method for SpatExtent must be 'random' or 'regular'")
    if lonlat is None:
        raise ValueError("lonlat must be specified when sampling from a SpatExtent")
    if method == "random":
        s = x.sampleRandom(size, lonlat, 0)
    else:
        s = x.sampleRegular(size, lonlat)
    arr = np.array(s, dtype=float).reshape(2, -1).T
    if as_points:
        from .vect import vect
        return vect(arr, type="points")
    return arr


# ---------------------------------------------------------------------------
# grid_sample — spatial thinning on a grid
# ---------------------------------------------------------------------------

def grid_sample(
    xy: Union[np.ndarray, SpatVector],
    r: SpatRaster,
    n: int = 1,
    chess: str = "",
) -> np.ndarray:
    """
    Thin point locations to at most *n* per raster cell.

    Parameters
    ----------
    xy : ndarray (n, 2) or SpatVector of points
        Input coordinates.
    r : SpatRaster
        Reference raster defining the grid.
    n : int
        Maximum number of points per cell.
    chess : str
        ``""`` (all cells), ``"white"`` or ``"black"`` (checkerboard
        sub-selection).

    Returns
    -------
    numpy.ndarray of indices (0-based) into *xy*.
    """
    if isinstance(xy, SpatVector):
        crds = np.array(xy.coordinates(), dtype=float)[:2].T
    else:
        crds = np.asarray(xy, dtype=float)
        if crds.ndim == 1:
            crds = crds.reshape(1, -1)

    cell = r.cellFromXY(crds[:, 0].tolist(), crds[:, 1].tolist(), float("nan"))
    cell = np.array(cell, dtype=float)
    valid = ~np.isnan(cell)
    cell = cell.astype(int)

    if chess.lower() in ("white", "black"):
        nc = r.ncol()
        row_idx = cell // nc
        col_idx = cell % nc
        parity = (row_idx + col_idx) % 2
        keep_parity = 0 if chess.lower() == "white" else 1
        valid &= (parity == keep_parity)

    selected = []
    from collections import defaultdict
    cell_pts: dict = defaultdict(list)
    for i, (c, v) in enumerate(zip(cell, valid)):
        if v:
            cell_pts[c].append(i)

    rng = np.random.default_rng()
    for c, idxs in cell_pts.items():
        if len(idxs) <= n:
            selected.extend(idxs)
        else:
            chosen = rng.choice(idxs, n, replace=False)
            selected.extend(chosen.tolist())

    return np.array(sorted(selected), dtype=int)
