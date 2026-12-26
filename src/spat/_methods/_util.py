"""Helpers"""
from __future__ import annotations

import warnings
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

from .._core._helpers import messages, spatoptions
from .._wrap import wrap


def raster(ptr: Any, caller: str) -> Any:
    """Check for errors and wrap."""
    return wrap(messages(ptr, caller))


def template(x: Any, nlyrs: int = 1, names: Optional[Sequence[str]] = None) -> Any:
    """An empty raster with the geometry of *x*."""
    out = wrap(x._ptr.geometry(int(nlyrs), False, False, False, False))
    if names is not None and len(names) == nlyrs:
        out.names = unique_names(names)
    elif nlyrs != x.nlyr:
        out.names = ["lyr1"] if nlyrs == 1 else [f"lyr{i + 1}" for i in range(nlyrs)]
    return out


def unique_names(x: Sequence[Any]) -> List[str]:
    """Make names unique by adding a number."""
    x = [str(i) for i in x]
    seen = set(i for i in x if x.count(i) == 1)
    out = []
    for i in x:
        if x.count(i) > 1:
            j, k = i, 0
            while j in seen:
                k += 1
                j = f"{i}.{k}"
            i = j
            seen.add(i)
        out.append(i)
    return out


def layer_numbers(x: Any, layer: Any) -> List[int]:
    """0-based layer numbers from numbers or names."""
    if isinstance(layer, (str, int, np.integer)):
        layer = [layer]
    nms, out = list(x.names), []
    for i in layer:
        if isinstance(i, str):
            if i not in nms:
                raise ValueError(f"there is no layer {i!r}")
            i = nms.index(i)
        i = int(i)
        if not -len(nms) <= i < len(nms):
            raise IndexError(f"layer {i} does not exist")
        out.append(i % len(nms))
    return out


def write_blocks(
    out: Any, fun: Callable[[int, int], Any], filename: str = "",
    overwrite: bool = False, n: int = 4, sources: Sequence[str] = (),
) -> Any:
    """
    Fill *out* block by block. *fun(row, nrows)* returns the values for these
    rows: one row for each cell and one column for each layer.
    """
    b = out.write_start(filename, overwrite=overwrite, n=n, sources=[s for s in sources if s])
    try:
        for row, nr in zip(b["row"], b["nrows"]):
            v = np.asarray(fun(int(row), int(nr)), dtype=float).reshape(nr * out.ncol, -1)
            if v.shape[1] != out.nlyr:
                raise ValueError(
                    f"expected {out.nlyr} values for each cell, but got {v.shape[1]}")
            out.write_values(v, int(row), int(nr))
    except BaseException:
        out._ptr.writeStop()
        raise
    return out.write_stop()


def least_squares(x: np.ndarray, y: np.ndarray, dropped: float = 0.0) -> np.ndarray:
    """
    Least squares. Variables that are a linear combination of the previous
    ones are not used; their coefficient is *dropped*. As in R.
    """
    use, q = [], np.empty((len(x), 0))
    for j in range(x.shape[1]):
        v = x[:, j]
        r = v - q @ (q.T @ v)
        r = r - q @ (q.T @ r)
        size = np.linalg.norm(r)
        if size > 1e-7 * np.linalg.norm(v):
            use.append(j)
            q = np.column_stack([q, r / size])
    out = np.full(x.shape[1], dropped)
    if use:
        out[use] = np.linalg.solve(q.T @ x[:, use], q.T @ y)
    return out


def sample_values(x: Any, maxcell: float, caller: str = "", warn: bool = False) -> np.ndarray:
    """The values of (a regular sample of) the cells; one column for each layer."""
    if x.ncell <= maxcell:
        return x.values()
    if warn:
        warnings.warn(f"[{caller}] using a sample of about {int(maxcell)} cells", stacklevel=3)
    return x.spat_sample(int(maxcell), "regular", as_raster=True).values()


def sample_raster(x: Any, maxcell: float) -> Any:
    """A regular sample as SpatRaster, if there are more than *maxcell* cells."""
    if x.ncell <= maxcell:
        return x
    return x.spat_sample(int(maxcell), "regular", as_raster=True)


__all__ = ["messages", "spatoptions", "wrap"]
