"""
subset.py — select layers and cells of a SpatRaster, and geometries and
attributes of a SpatVector. All indices are 0-based.
"""
from __future__ import annotations
import math
from typing import List, Optional, Sequence, Union
import numpy as np

from .._terra import SpatRaster, SpatVector, SpatOptions
from ._helpers import messages, spatoptions
from .names import _cpp_layer_names


def _opt() -> SpatOptions:
    return SpatOptions()


def _is_scalar_int_index(x) -> bool:
    """True for a single integer index (not bool)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, np.integer)):
        return True
    return False


def _normalize_indices_0based(
    subset: Sequence,
    n: int,
    *,
    what: str = "index",
) -> List[int]:
    """
    Convert int / list of int to 0-based indices in ``[0, n)``.
    Negative ints count from the end (``-1`` is last). Bool list selects by position.
    """
    if len(subset) == 0:
        return []

    if isinstance(subset[0], (bool, np.bool_)):
        if len(subset) != n:
            raise ValueError(f"boolean mask length must be {n}, got {len(subset)}")
        return [idx for idx, v in enumerate(subset) if v]

    out: List[int] = []
    for v in subset:
        if v is None:
            continue
        j = int(v)
        if j < 0:
            j = n + j
        if j < 0 or j >= n:
            raise IndexError(f"{what} {v!r} out of range for length {n}")
        out.append(j)
    return out


def _subset_rast(
    x: SpatRaster,
    subset: Union[int, List, str, List[str]],
    *,
    negate: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Select a subset of layers from *x*.

    Equivalent to **``x[[subset]]``** (double brackets with a list key).
    Layer indices are **0-based** (``0 .. nlyr-1``); ``-1`` is the last layer.

    Parameters
    ----------
    x : SpatRaster
    subset : int, list of int, str, or list of str
        Layer indices (0-based) or layer names to select.
    negate : bool
        If True, drop the selected layers instead.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    nl = x.nlyr()
    nms = _cpp_layer_names(x)

    if isinstance(subset, str):
        subset = [subset]
    if isinstance(subset, (list, tuple)) and len(subset) > 0 and isinstance(subset[0], str):
        indices: List[int] = []
        for name in subset:
            if name not in nms:
                raise ValueError(f"invalid layer name {name!r}")
            indices.append(nms.index(name))
        subset = indices

    if not isinstance(subset, (list, tuple, np.ndarray)):
        subset = [subset]

    pos = _normalize_indices_0based(list(subset), nl, what="layer")
    if negate:
        pos = [i for i in range(nl) if i not in set(pos)]

    if not pos:
        raise ValueError("subset results in no layers")

    opt = spatoptions(filename, overwrite)
    xc = x.subset(pos, opt)
    return messages(xc, "subset")


# ---------------------------------------------------------------------------
# SpatVector subset (by rows and columns)
# ---------------------------------------------------------------------------

def _subset_vect(
    x: SpatVector,
    subset: Optional[Union[List[bool], List[int], np.ndarray]] = None,
    select: Optional[Union[str, List[str]]] = None,
    *,
    rows: Optional[Union[List[bool], List[int], np.ndarray]] = None,
    cols: Optional[Union[str, List[str]]] = None,
) -> SpatVector:
    """
    Select features and/or columns from a SpatVector.

    Row indices are **0-based** (``0 .. nrow-1``); ``-1`` is the last row.

    Parameters
    ----------
    x : SpatVector
    subset : list of bool or int, optional
        Row indices (0-based) or boolean mask selecting features.
        ``rows`` is accepted as an alias.
    select : str or list of str, optional
        Column names to keep. ``cols`` is accepted as an alias.

    Returns
    -------
    SpatVector
    """
    if rows is not None:
        if subset is not None:
            raise TypeError("subset_vect: pass either 'subset' or 'rows', not both")
        subset = rows
    if cols is not None:
        if select is not None:
            raise TypeError("subset_vect: pass either 'select' or 'cols', not both")
        select = cols

    if subset is None:
        row_idx = list(range(x.nrow()))
    else:
        if hasattr(subset, "tolist"):
            subset = subset.tolist()
        if len(subset) > 0 and isinstance(subset[0], (bool, np.bool_)):
            row_idx = [i for i, v in enumerate(subset) if v]
        else:
            row_idx = _normalize_indices_0based(list(subset), x.nrow(), what="row")

    xc = x.subset_rows(row_idx)

    if select is not None:
        if isinstance(select, str):
            select = [select]
        all_cols = _cpp_layer_names(xc)
        keep_idx = []
        for col in select:
            if col not in all_cols:
                raise ValueError(f"column {col!r} not found")
            keep_idx.append(all_cols.index(col))
        xc = xc.subset_cols(keep_idx)

    return messages(xc, "subset_vect")


def _extract_cell_values(r: SpatRaster, cell_0based: float) -> np.ndarray:
    """Values at one cell (0-based index), one float per layer."""
    opt = SpatOptions()
    layers = r.extractCell([float(cell_0based)], opt)
    return np.array([row[0] for row in layers], dtype=float)


def _spatraster_getitem(self, key):
    """
    ``r[[layers...]]`` — *key* is ``list`` or 1-D array → layers (see ``subset``).

    ``r["name"]`` — the layer with that name.

    ``r[cell]`` — *key* is ``int`` → linear cell (**0-based**). ``r[row, col]`` — two ints.

    ``r[(i,)]`` is treated like ``r[i]``.
    """
    # --- Layer selection: r[[0]], r[[0,2]], r[["a"]]; key is list ---
    if isinstance(key, list):
        return _subset_rast(self, key)

    # r["a"] is the same as r[["a"]], as in R
    if isinstance(key, str):
        return _subset_rast(self, [key])

    # 1-D array: layer indices or mask
    if isinstance(key, np.ndarray):
        if key.ndim != 1:
            raise TypeError(
                "SpatRaster[[...]] expects a 1-D list or array of layer indices or names"
            )
        return _subset_rast(self, key.tolist())

    if isinstance(key, slice) or key is Ellipsis:
        raise TypeError(
            "SpatRaster does not support slicing here; use r[[i]] for a layer, "
            "or r[i] / r[i, j] for cell values"
        )

    # --- (row, col) or (i,) ---
    if isinstance(key, tuple):
        if len(key) == 1:
            return _spatraster_getitem(self, key[0])
        if len(key) == 2 and all(_is_scalar_int_index(x) for x in key):
            r, c = int(key[0]), int(key[1])
            nr, nc = self.nrow(), self.ncol()
            if r < 0:
                r = nr + r
            if c < 0:
                c = nc + c
            if r < 0 or r >= nr or c < 0 or c >= nc:
                raise IndexError("row or column out of range")
            cell0 = self.cellFromRowCol([r], [c])[0]
            if math.isnan(cell0):
                raise IndexError("row or column out of range")
            return _extract_cell_values(self, cell0)
        raise TypeError(
            "SpatRaster indexing: use r[[layer]] for layers; "
            "r[cell] or r[row, col] for cell values (0-based)"
        )

    # --- Linear cell index (0-based) ---
    if _is_scalar_int_index(key):
        c = int(key)
        n = self.ncell()
        if c < 0:
            c = n + c
        if c < 0 or c >= n:
            raise IndexError("cell index out of range")
        return _extract_cell_values(self, float(c))

    raise TypeError(
        f"SpatRaster cannot index with {type(key).__name__!r}; "
        "use r[[...]] for layers, r[i] or r[i, j] for cells"
    )


def _spatraster_setitem(self, key, value):
    """
    Change values or layers; the opposite of ``_spatraster_getitem``. Returns a
    new C++ object.

    * ``r[x] = value`` where *x* is a SpatRaster: change the cells for which *x* is
      not zero (``False``) and not missing. *value* is a number or a SpatRaster.
    * ``r[cell] = value`` and ``r[row, col] = value`` change a single cell.
    * ``r["name"] = value`` and ``r[[layers]] = value`` replace layers; or add a
      layer if there is no layer with that name.
    """
    from .math import ifel
    from .arith import is_na
    from .rast import rast
    from .values import set_values

    if isinstance(key, SpatRaster):
        out = messages(ifel(ifel(is_na(key), 0, key), value, self), "[<-")
        if out.nlyr() == self.nlyr():
            out.setNames(_cpp_layer_names(self), False)
        return out

    if isinstance(key, tuple) and len(key) == 1:
        key = key[0]

    if isinstance(key, (str, list, np.ndarray)):
        keys = [key] if isinstance(key, str) else list(key)
        if len(keys) and all(isinstance(k, (bool, np.bool_)) for k in keys):
            if len(keys) != self.nlyr():
                raise ValueError("the number of logical values does not match the number of layers")
            keys = [i for i, k in enumerate(keys) if k]
        if not keys:
            return self.deepcopy()
        if not isinstance(value, SpatRaster):
            value = set_values(rast(self, nlyrs=len(keys)), value)
        elif value.nlyr() not in (1, len(keys)):
            raise ValueError(f"expected 1 or {len(keys)} layers, not {value.nlyr()}")
        out = self.deepcopy()
        opt = SpatOptions()
        for i, k in enumerate(keys):
            y = _subset_rast(value, [i if value.nlyr() > 1 else 0])
            names = _cpp_layer_names(out)
            if isinstance(k, str):
                y.setNames([k], False)
                n = names.index(k) if k in names else out.nlyr()
            else:
                n = int(k) + (self.nlyr() if k < 0 else 0)
                if n < 0 or n >= self.nlyr():
                    raise IndexError("layer index out of range")
                y.setNames([names[n]], False)
            if n == out.nlyr():
                out.addSource(y, True, opt)
                messages(out, "[[<-")
            else:
                out = messages(out.replace(y, n, opt), "[[<-")
        return out

    nr, nc = self.nrow(), self.ncol()
    if _is_scalar_int_index(key):
        cell = int(key) + (nr * nc if key < 0 else 0)
        if cell < 0 or cell >= nr * nc:
            raise IndexError("cell index out of range")
    elif isinstance(key, tuple) and len(key) == 2 and all(_is_scalar_int_index(k) for k in key):
        r, c = int(key[0]), int(key[1])
        r, c = r + (nr if r < 0 else 0), c + (nc if c < 0 else 0)
        if r < 0 or r >= nr or c < 0 or c >= nc:
            raise IndexError("row or column out of range")
        cell = r * nc + c
    else:
        raise TypeError(
            f"SpatRaster cannot assign with {type(key).__name__!r}; use r[x] with a raster x, "
            "r[i] or r[i, j] for a cell, r[[...]] for layers, or set_values(cells=)"
        )
    value = np.asarray(value, dtype=float)
    return set_values(self, value.reshape(1, -1) if value.ndim else value, cells=[cell])


def _spatvector_setitem(self, key, value):
    """``v["col"] = values`` adds or replaces an attribute column.

    A single value is used for all geometries. Otherwise there must be a value for
    each geometry.
    """
    import pandas as pd

    from ._helpers import _get_spat_df, _make_spat_df

    if not isinstance(key, str):
        raise TypeError("SpatVector column assignment expects a string column name")
    n = self.nrow()
    if np.ndim(value) == 0:
        value = [value] * n
    if not isinstance(value, (pd.Series, pd.Categorical, pd.api.extensions.ExtensionArray)):
        value = np.asarray(value)
        # e.g. an array with one column
        value = value.ravel() if value.size == max(value.shape) else value
    if np.ndim(value) != 1 or len(value) != n:
        raise ValueError(f"expected 1 or {n} values, not {np.size(value)}")
    value = pd.Series(value).reset_index(drop=True)

    df = _get_spat_df(self.df)
    if df is None or df.shape[1] == 0:
        df = pd.DataFrame(index=range(n))
    names = list(df.columns)
    columns = [df.iloc[:, i] for i in range(len(names))]
    if key in names:
        columns[names.index(key)] = value
    else:
        names.append(key)
        columns.append(value)
    df = pd.DataFrame(dict(enumerate(columns)))
    df.columns = names
    self.set_df(_make_spat_df(df))
    messages(self, "[<-")


def _spatvector_getitem(self, key):
    """Pythonic SpatVector indexing.

    * ``v["col"]`` — return the column values as a numpy array (R ``v$col``).
    * ``v[mask]`` (bool array, length ``nrow``) — subset features.
    * ``v[i]``  (int / numpy int) — return feature(s) at index *i*.
    * ``v[slice]`` — subset features by Python slice (0-based).
    * ``v[list[int]]`` — subset features by 0-based indices.
    """
    from ._helpers import _get_spat_df

    if isinstance(key, str):
        df = _get_spat_df(self.df)
        if df is None or key not in df.columns:
            raise KeyError(f"column {key!r} not found")
        return df[key].to_numpy()

    if isinstance(key, slice):
        idx = list(range(*key.indices(self.nrow())))
        return _subset_vect(self, idx)

    if isinstance(key, (bool, np.bool_)):
        raise TypeError("SpatVector indexing with a single bool is not supported")

    if isinstance(key, (int, np.integer)):
        return _subset_vect(self, [int(key)])

    arr = np.asarray(key)
    if arr.dtype == bool:
        if arr.size != self.nrow():
            raise ValueError(
                f"boolean mask length ({arr.size}) does not match nrow ({self.nrow()})"
            )
        return _subset_vect(self, arr.tolist())
    if arr.dtype.kind in ("i", "u"):
        return _subset_vect(self, arr.tolist())

    raise TypeError(f"unsupported SpatVector index type: {type(key).__name__}")
