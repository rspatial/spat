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


def _seed() -> int:
    """A seed for the C++ random number generator that depends on ``numpy.random.seed``"""
    return int(np.random.randint(1, 2 ** 31 - 1))


def _cell_values(x: SpatRaster, cells: np.ndarray) -> np.ndarray:
    """The values of (0-based) cells; one column for each layer"""
    if len(cells) == 0:
        return np.empty((0, x.nlyr()))
    v = x.extractCell(np.asarray(cells, dtype=float).tolist(), _opt())
    messages(x, "spat_sample")
    return np.array(v, dtype=float).reshape(x.nlyr(), -1).T


def _weights(w: Optional[SpatRaster]) -> SpatRaster:
    return SpatRaster() if w is None else w


def _is_lonlat(x: SpatRaster) -> bool:
    return x.isLonLat() if x.get_crs("wkt") else x.couldBeLonLat()


def _regular_cells(x: SpatRaster, size: int, exact: bool) -> np.ndarray:
    if exact and size < x.nrow() * x.ncol():
        # as many points as requested, and not more than one for each cell
        xy = x.extent.sampleRegularExact(size, x.nrow(), x.ncol())
        cells = x.cellFromXY(xy[0], xy[1], float("nan"))
    else:
        cells = x.sampleRowCol(*_regular_nr_nc(x, size))
    return np.array(cells, dtype=float).astype(np.int64)


def _random_cells(x: SpatRaster, size: int, replace: bool, na_rm: bool,
                  weights: Optional[SpatRaster] = None) -> np.ndarray:
    lonlat = weights is None and _is_lonlat(x)
    cells = x.sampleCells(size, replace, na_rm, lonlat, _weights(weights), [], _seed(), _opt())
    messages(x, "spat_sample")
    return np.array(cells, dtype=float).astype(np.int64)


def _stratified_cells(x: SpatRaster, size: int, replace: bool, each: bool,
                      weights: Optional[SpatRaster]) -> tuple:
    """The cells, and the groups for which there are fewer than requested"""
    if weights is not None:
        if not isinstance(weights, SpatRaster):
            raise TypeError("spat_sample: weights must be a SpatRaster")
        g = x.geometry(1, False, False, False, False)
        if not g.compareGeom(weights, False, False, 0.1, False, True, True, False):
            raise ValueError(f"spat_sample: x and weights do not match: {g.getError()}")
    if x.nlyr() > 1:
        x = messages(x.subset([0], _opt()), "spat_sample")
    cells, _, few = x.sampleStratified(size, each, replace, _is_lonlat(x), _weights(weights),
                                       [], _seed(), _opt()) or ([], [], [])
    messages(x, "spat_sample")
    return np.array(cells, dtype=float).astype(np.int64), few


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
        For ``method="regular"``: get exactly *size* samples, perhaps at the
        expense of some regularity (the number of samples may differ by one
        between rows). Otherwise you get about *size* samples. Ignored for a
        SpatExtent if *lonlat* is True.
    warn : bool
        Warn when fewer samples than requested are available.
    weights : SpatRaster, optional
        Probability weights for ``method="stratified"``. Cells with a missing
        value, or a value that is not larger than zero, are not used.
    exp : float
        Ignored. It is no longer needed to get a sample of the requested size.
    exhaustive : bool
        Ignored. If *na_rm* is True, all cells that are not NA are considered if
        that is needed to get a sample of the requested size.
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
            return messages(x.sampleRandomRaster(float(size), replace, _seed()), "spat_sample")
        if method == "regular":
            return messages(x.sampleRegularRaster(float(size), False), "spat_sample")
        raise ValueError("spat_sample: use method='random' or 'regular' if as_raster=True")

    few = []
    if method == "random":
        cell_idx = _random_cells(x, size, replace, na_rm)
    elif method == "regular":
        cell_idx = _regular_cells(x, size, exact)
    elif method == "stratified":
        cell_idx, few = _stratified_cells(x, size, replace, each, weights)
    else:
        if not x.hasValues:
            raise ValueError("spat_sample: x has no values")
        cell_idx = _random_cells(x, size, replace, False, x)
    if warn and (few or (method in ("random", "weights") and len(cell_idx) < size)):
        import warnings
        warnings.warn("spat_sample: fewer cells are available than requested"
                      + (f" for group(s): {', '.join(f'{i:g}' for i in few)}" if few else ""),
                      stacklevel=2)

    val_arr = _cell_values(x, cell_idx) if values or (na_rm and method != "random") else None
    if na_rm and method != "random":
        ok = ~np.isnan(val_arr).any(axis=1)
        cell_idx, val_arr = cell_idx[ok], val_arr[ok]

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
        s = x.sampleRandom(size, lonlat, _seed())
    elif exact and not lonlat:
        s = x.sampleRegularExact(size, math.inf, math.inf)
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

    Use ``numpy.random.seed`` to get a sample that can be reproduced.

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

    n = int(round(n))
    if n < 1:
        raise ValueError("grid_sample: n must be a positive integer")
    selected = r.samplePointsByCell(crds[:, 0].tolist(), crds[:, 1].tolist(), n,
                                    chess.strip().lower(), _seed())
    messages(r, "grid_sample")
    return np.sort(np.array(selected, dtype=float)).astype(int)
