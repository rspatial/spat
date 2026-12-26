"""
aggregate.py — spatial aggregation and disaggregation of raster and vector objects.
"""
from __future__ import annotations
from typing import Any, Callable, List, Optional, Union
import numpy as np

from ._terra import SpatRaster, SpatVector
from ._helpers import messages, spatoptions, _read_values

_cpp_rast_aggregate = SpatRaster.aggregate  # captured before monkey-patching
_cpp_vect_aggregate = SpatVector.aggregate  # captured before monkey-patching


# ---------------------------------------------------------------------------
# aggregate SpatRaster
# ---------------------------------------------------------------------------

_AGG_FUNS = {
    "sum", "mean", "median", "modal", "min", "max", "prod", "any", "all",
    "count", "sd", "std", "first",
}


def _aggregate_rast(
    x: SpatRaster,
    fact: Union[int, List[int]] = 2,
    fun: Union[str, Callable] = "mean",
    *,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Aggregate cells of a SpatRaster.

    Parameters
    ----------
    x : SpatRaster
    fact : int or list of int
        Aggregation factor.  A scalar applies to rows, columns, and layers
        (if multi-layer).  A 2-element list [row_factor, col_factor]
        aggregates rows and columns separately.  A 3-element list
        [row_factor, col_factor, layer_factor] also aggregates layers.
    fun : str or callable
        Aggregation function.  Built-in shortcuts: ``"sum"``, ``"mean"``,
        ``"median"``, ``"min"``, ``"max"``, ``"sd"``, ``"modal"``, …
    na_rm : bool
        Ignore NA values.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if isinstance(fact, int):
        fact_r, fact_c, fact_l = fact, fact, 1
    elif len(fact) == 2:
        fact_r, fact_c, fact_l = int(fact[0]), int(fact[1]), 1
    else:
        fact_r, fact_c, fact_l = int(fact[0]), int(fact[1]), int(fact[2])

    txt = fun if isinstance(fun, str) else getattr(fun, "__name__", "")
    if txt in _AGG_FUNS:
        opt = spatoptions(filename, overwrite)
        xc = _cpp_rast_aggregate(x, [fact_r, fact_c, fact_l], txt, na_rm, opt)
        return messages(xc, "aggregate")

    if not callable(fun):
        raise ValueError(f"Unknown aggregation function: {fun!r}")

    # Fallback: manual aggregation. fun gets the values of one block and layer.
    if fact_l > 1:
        raise NotImplementedError(
            "aggregate: layers can only be aggregated with a built-in function")
    nr, nc = x.nrow(), x.ncol()
    nl = x.nlyr()
    vals = _read_values(x).reshape(nl, nr, nc)

    # let terra compute the output geometry (incomplete blocks are kept)
    out = _cpp_rast_aggregate(
        x.geometry(nl, False, False, False, False),
        [fact_r, fact_c, 1], "mean", na_rm, spatoptions())
    out = messages(out, "aggregate")
    new_nr, new_nc = out.nrow(), out.ncol()

    result = np.full((nl, new_nr, new_nc), float("nan"))
    for i in range(nl):
        for r in range(new_nr):
            rows = vals[i, r * fact_r:(r + 1) * fact_r]
            for c in range(new_nc):
                block = rows[:, c * fact_c:(c + 1) * fact_c].ravel()
                if na_rm:
                    block = block[~np.isnan(block)]
                if block.size > 0:
                    result[i, r, c] = fun(block)

    out.setValues(result.ravel().tolist(), spatoptions())
    out = messages(out, "aggregate")
    if filename:
        from .write import write
        return write(out, filename, overwrite=overwrite)
    return out


def disagg(
    x: SpatRaster,
    fact: Union[int, List[int]],
    method: str = "near",
    filename: str = "",
    overwrite: bool = False,
) -> SpatRaster:
    """
    Disaggregate (increase resolution) of a SpatRaster.

    Parameters
    ----------
    x : SpatRaster
    fact : int or list of int
        Disaggregation factor.
    method : str
        ``"near"`` (nearest-neighbour, default) or ``"bilinear"``.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster
    """
    if isinstance(fact, int):
        fact = [fact, fact]
    elif len(fact) == 1:
        fact = [int(fact[0]), int(fact[0])]
    else:
        fact = [int(fact[0]), int(fact[1])]
    if method not in ("near", "bilinear"):
        raise ValueError("disagg: method must be 'near' or 'bilinear'")
    if method != "near":
        # The current C++ binding only exposes nearest-neighbour disaggregation;
        # warn rather than silently downgrade.
        import warnings
        warnings.warn(
            "disagg: only method='near' is wired through; ignoring method=" + repr(method),
            stacklevel=2,
        )
    opt = spatoptions(filename, overwrite)
    xc = x.disaggregate(fact, opt)
    return messages(xc, "disagg")


# ---------------------------------------------------------------------------
# aggregate SpatVector
# ---------------------------------------------------------------------------

def aggregate(
    x: Union[SpatRaster, SpatVector],
    *args: Any,
    **kwargs: Any,
) -> Union[SpatRaster, SpatVector]:
    """
    Aggregate a :class:`SpatRaster` or :class:`SpatVector` — like R ``aggregate()``.

    For rasters: ``aggregate(x, fact=2, fun='mean', …)``.
    For vectors: ``aggregate(x, by=None, dissolve=True)``.
    """
    if isinstance(x, SpatRaster):
        return _aggregate_rast(x, *args, **kwargs)
    if isinstance(x, SpatVector):
        return _aggregate_vect(x, *args, **kwargs)
    raise TypeError(
        f"aggregate: expected SpatRaster or SpatVector, got {type(x).__name__}"
    )


def _aggregate_vect(
    x: SpatVector,
    by: Optional[Union[str, List[str]]] = None,
    dissolve: bool = True,
) -> SpatVector:
    """
    Aggregate (dissolve) features of a SpatVector.

    Parameters
    ----------
    x : SpatVector
    by : str or list of str, optional
        Attribute column(s) to group by.
    dissolve : bool
        If True, merge geometries for each group.

    Returns
    -------
    SpatVector
    """
    if by is None:
        by_str = ""
    elif isinstance(by, str):
        by_str = by
    else:
        by_list = list(by)
        if len(by_list) == 0:
            by_str = ""
        elif len(by_list) == 1:
            by_str = str(by_list[0])
        else:
            raise NotImplementedError(
                "aggregate_vect: aggregating by multiple columns is not yet "
                "supported (the C++ binding takes a single column name)"
            )

    if not by_str:
        # No grouping column: dissolve every feature into one (R: aggregate(v)).
        # The C++ side has a dedicated entry point for this case.
        out = x.aggregate_nofield(bool(dissolve))
        return messages(out, "aggregate_vect")

    xc = _cpp_vect_aggregate(x, by_str, bool(dissolve))
    return messages(xc, "aggregate_vect")
