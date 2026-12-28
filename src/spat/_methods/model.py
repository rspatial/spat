"""Models: predict, interpolate, regress, k_means, princomp, prcomp"""
from __future__ import annotations

import re
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any, Callable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._core._helpers import spatoptions
from ._util import least_squares, raster, sample_values, template, write_blocks


# ── predict and interpolate ─────────────────────────────────────────────────

def _default_predict(model: Any, data: "pd.DataFrame", **kwargs: Any) -> Any:
    if hasattr(model, "predict"):
        return model.predict(data, **kwargs)
    if callable(model):
        return model(data, **kwargs)
    raise TypeError("the model does not have a 'predict' method; use argument 'fun'")


def _frame(x: Any, row: int, nrows: int, ncols: Optional[int] = None) -> "pd.DataFrame":
    """Block of values, with the labels for categorical layers."""
    d = pd.DataFrame(x.read_values(row, nrows, 0, ncols), columns=x.names)
    lev = x.levels()
    for i, is_f in enumerate(x.is_factor):
        if is_f and lev[i] is not None:
            tab = lev[i]
            labels = pd.unique(tab.iloc[:, 1])
            v = d.iloc[:, i].map(dict(zip(tab.iloc[:, 0], tab.iloc[:, 1])))
            d[d.columns[i]] = pd.Categorical(v, categories=labels)
    return d


class _Runner:
    """Run the model for a block of values, and turn the result into a matrix."""

    def __init__(self, model, fun, const, na_rm, index, cores, kwargs) -> None:
        self.model, self.fun, self.na_rm, self.kwargs = model, fun, na_rm, kwargs
        self.index = [index] if isinstance(index, (int, str, np.integer)) else index
        if const is not None and not isinstance(const, pd.DataFrame):
            const = pd.DataFrame({k: np.atleast_1d(v) for k, v in dict(const).items()})
        self.const = const
        self.executor, self.own, self.ncores = None, False, 1
        if isinstance(cores, Executor):
            self.executor = cores
            self.ncores = getattr(cores, "_max_workers", 2)
        elif cores > 1:
            self.executor, self.own = ProcessPoolExecutor(int(cores)), True
            self.ncores = int(cores)
        self.names: Optional[List[str]] = None
        self.nl: Optional[int] = None
        # for predictions that are not numbers: the labels of each output
        self.labels: dict = {}

    def close(self) -> None:
        if self.own:
            self.executor.shutdown()

    def _call(self, d: "pd.DataFrame") -> "pd.DataFrame":
        if self.executor is not None and len(d) > self.ncores:
            size = int(np.ceil(len(d) / self.ncores))
            parts = [d.iloc[i:i + size] for i in range(0, len(d), size)]
            jobs = [self.executor.submit(self.fun, self.model, p, **self.kwargs) for p in parts]
            return pd.concat([self._as_frame(j.result(), len(p)) for j, p in zip(jobs, parts)],
                             ignore_index=True)
        return self._as_frame(self.fun(self.model, d, **self.kwargs), len(d))

    def _as_frame(self, r: Any, n: int) -> "pd.DataFrame":
        if isinstance(r, pd.DataFrame):
            r = r.reset_index(drop=True)
        elif isinstance(r, pd.Series):
            r = r.reset_index(drop=True).to_frame()
            r.columns = ["lyr1"]
        elif isinstance(r, dict):
            r = pd.DataFrame(r)
        elif isinstance(r, tuple):  # such as (mean, standard deviation)
            r = pd.DataFrame({f"lyr{i + 1}": np.asarray(v).ravel() for i, v in enumerate(r)})
        else:
            a = np.asarray(r)
            if a.ndim == 0 or a.size % max(n, 1):
                a = a.reshape(-1, 1)
            else:
                a = a.reshape(n, -1)
            r = pd.DataFrame(a, columns=[f"lyr{i + 1}" for i in range(a.shape[1])])
        if len(r) != n:
            raise ValueError(
                "the number of values returned by 'fun' (the model prediction function) does "
                "not match the input." + ("" if self.na_rm else " Try na_rm=True?"))
        return r

    def _numbers(self, r: "pd.DataFrame", offset: int) -> np.ndarray:
        out = np.empty(r.shape)
        for i in range(r.shape[1]):
            v = r.iloc[:, i]
            if isinstance(v.dtype, pd.CategoricalDtype):
                lab = self.labels.setdefault(offset + i, list(v.cat.categories))
            elif v.dtype.kind in "biuf":
                out[:, i] = v
                continue
            else:
                w = pd.to_numeric(v, errors="coerce")
                if (w.notna() | v.isna()).all():
                    out[:, i] = w
                    continue
                known = getattr(self.model, "classes_", None)
                lab = self.labels.setdefault(
                    offset + i, [] if known is None else [str(k) for k in known])
                v = v.astype(object).where(v.isna(), v.astype(str))
            for u in pd.unique(v.dropna()):
                if u not in lab:
                    lab.append(u)
            out[:, i] = v.astype(object).map({k: j for j, k in enumerate(lab)}).astype(float)
        return out

    def _one(self, d: "pd.DataFrame", offset: int) -> np.ndarray:
        n = len(d)
        ok = d.notna().all(axis=1).to_numpy() if self.na_rm else np.ones(n, dtype=bool)
        if not ok.any():
            if self.nl is None:
                return np.full((n, 1), np.nan)
            return np.full((n, self.nl), np.nan)
        r = self._call(d if ok.all() else d.loc[ok].reset_index(drop=True))
        if self.index is not None:
            r = r.iloc[:, [list(r.columns).index(i) if isinstance(i, str) else int(i)
                           for i in self.index]]
        if self.names is None:
            self.names = [str(i) for i in r.columns]
            self.nl = r.shape[1]
        v = self._numbers(r, offset)
        if ok.all():
            return v
        out = np.full((n, v.shape[1]), np.nan)
        out[ok] = v
        return out

    def __call__(self, d: "pd.DataFrame") -> np.ndarray:
        if self.const is None:
            return self._one(d, 0)
        out = []
        for i in range(len(self.const)):
            e = d.copy()
            for k in self.const.columns:
                e[k] = self.const[k].iloc[i]
            out.append(self._one(e, 0))
        return np.hstack(out)

    def layer_names(self) -> List[str]:
        if self.const is None or len(self.const) == 1:
            return list(self.names)
        return [f"{n}." + "_".join(f"{k}{self.const[k].iloc[i]}" for k in self.const.columns)
                for i in range(len(self.const)) for n in self.names]

    def set_levels(self, out: Any) -> Any:
        nconst = 1 if self.const is None else len(self.const)
        for j in range(nconst):
            for i, lab in self.labels.items():
                tab = pd.DataFrame({"ID": range(len(lab)), "class": [str(k) for k in lab]})
                out = out.set_cats(i + j * self.nl, tab)
        return out


def _run(x, run, frame, test, filename, overwrite, n):
    try:
        run(test)
        nms = run.layer_names()
        out = template(x, len(nms), nms)
        out = write_blocks(out, lambda row, nr: run(frame(row, nr)), filename, overwrite,
                           n=n, sources=x.sources)
        return run.set_levels(out)
    finally:
        run.close()


def _check_names(nms: Sequence[str], caller: str) -> None:
    dup = sorted({i for i in nms if list(nms).count(i) > 1})
    if dup:
        raise ValueError(f"[{caller}] duplicate names: {', '.join(dup)}")


def predict(
    self,
    model: Any,
    fun: Optional[Callable] = None,
    *,
    const: Any = None,
    na_rm: bool = False,
    index: Union[None, int, str, Sequence[Union[int, str]]] = None,
    cores: Union[int, Executor] = 1,
    filename: str = "",
    overwrite: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Make a raster with the predictions of a model. The layers of the raster are
    the predictor variables: their names must match the names used to fit the
    model.

    Parameters
    ----------
    model : object
        A fitted model.
    fun : callable, optional
        The prediction function. It is called as ``fun(model, data, **kwargs)``,
        where *data* is a pandas.DataFrame with a column for each layer. It
        returns an array or DataFrame with one row for each row in *data*. By
        default ``model.predict(data, **kwargs)`` is used, which works for
        scikit-learn, statsmodels, and other models.
    const : dict or pandas.DataFrame, optional
        Predictor variables that are constant (and not in the raster). With a
        DataFrame that has several rows, there is a prediction for each row.
    na_rm : bool
        Do not use cells with a missing value in one of the layers. The
        prediction for these cells is missing. Many models need this.
    index : int, str, or list, optional
        Select columns of the output of *fun* (0-based numbers, or names).
    cores : int or concurrent.futures.Executor
        Use this number of processes. In that case the model, *fun* and the
        other arguments must be picklable.
    filename : str
    overwrite : bool
    **kwargs
        Additional arguments for *fun*.

    Returns
    -------
    SpatRaster
        Predicted classes that are not numbers become categories.

    Examples
    --------
    >>> m = RandomForestRegressor().fit(d[r.names], d["y"])
    >>> p = r.predict(m, na_rm=True)
    >>> r.predict(m, lambda m, d: m.predict_proba(d), na_rm=True)
    """
    _check_names(self.names, "predict")
    run = _Runner(model, fun or _default_predict, const, na_rm, index, cores, kwargs)
    # find some cells with values to learn what the model returns
    row, nr = self.nrow // 2, min(20, self.nrow - self.nrow // 2)
    test = _frame(self, row, nr)
    if na_rm and test.isna().any(axis=1).all():
        k = min(20, self.nrow)
        for row in range(0, self.nrow, k):
            test = _frame(self, row, min(k, self.nrow - row))
            if not test.isna().any(axis=1).all():
                break
    if na_rm:
        test = test.dropna().reset_index(drop=True) if test.notna().all(axis=1).any() else test
        if test.isna().any(axis=1).all():
            raise ValueError("[predict] there are no cells without missing values")
    return _run(self, run, lambda row, nr: _frame(self, row, nr), test.iloc[:500],
                filename, overwrite, n=max(self.nlyr, 1) * 4)


def interpolate(
    self,
    model: Any,
    fun: Optional[Callable] = None,
    *,
    xy_names: Sequence[str] = ("x", "y"),
    const: Any = None,
    index: Union[None, int, str, Sequence[Union[int, str]]] = None,
    cores: Union[int, Executor] = 1,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Predict with a model that has the coordinates of the cells as predictor
    variables, such as an interpolation model. If the raster has values, these
    are also available to the model.

    Parameters
    ----------
    model : object
        A fitted model.
    fun : callable, optional
        The prediction function; see :meth:`predict`.
    xy_names : sequence of str
        The names of the coordinates used by the model.
    const, index, cores, na_rm, filename, overwrite, **kwargs
        See :meth:`predict`.

    Returns
    -------
    SpatRaster

    Examples
    --------
    >>> gp = GaussianProcessRegressor().fit(d[["x", "y"]], d["z"])
    >>> r.interpolate(gp)
    """
    hv = bool(np.all(self.has_values))
    xy_names = list(xy_names)
    _check_names(xy_names + (self.names if hv else []), "interpolate")

    def frame(row, nr):
        cells = np.arange(row * self.ncol, (row + nr) * self.ncol)
        d = pd.DataFrame(self.xy_from_cell(cells), columns=xy_names)
        if hv:
            d = pd.concat([d, _frame(self, row, nr)], axis=1)
        return d

    run = _Runner(model, fun or _default_predict, const, na_rm and hv, index, cores, kwargs)
    for row in [self.nrow // 2] + list(range(self.nrow)):
        test = frame(row, 1)
        if not (na_rm and hv) or test.notna().all(axis=1).any():
            break
    if na_rm and hv:
        test = test.dropna().reset_index(drop=True)
    return _run(self, run, frame, test.iloc[:500], filename, overwrite, n=(self.nlyr + 2) * 4)


# ── regression ──────────────────────────────────────────────────────────────

def _design(x: Any, formula: Optional[str]):
    """The model matrix and the names of its columns."""
    if formula is None:
        return np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)]), \
            ["(Intercept)"] + [str(i) for i in x.columns]
    try:
        import patsy
    except ImportError as e:
        raise ImportError("regress: using a formula requires the 'patsy' package") from e
    rhs = str(formula).split("~")[-1]
    mm = patsy.dmatrix(rhs, x, NA_action="raise")
    nms = ["(Intercept)" if i == "Intercept" else i for i in mm.design_info.column_names]
    return np.asarray(mm), nms


def _powers(names: Sequence[str]) -> Optional[List[int]]:
    """The powers of x, if the only terms are x, I(x ** 2), etc."""
    out = []
    for i in names:
        m = re.fullmatch(r"I\(x \*\* ([1-9])\)", i)
        if m is None and i not in ("(Intercept)", "x"):
            return None
        out.append(int(m.group(1)) if m else int(i == "x"))
    return out


def regress(
    self,
    x: Any,
    formula: Optional[str] = None,
    *,
    na_rm: bool = False,
    filename: str = "",
    overwrite: bool = False,
) -> Any:
    """
    Fit a linear regression model for each cell. The values of the layers are
    the dependent variable.

    Parameters
    ----------
    x : array-like, pandas.DataFrame, or SpatRaster
        The independent variable: one number for each layer; a DataFrame with
        a row for each layer (several variables); or a SpatRaster with the same
        number of layers.
    formula : str, optional
        For example ``"y ~ x + I(x**2)"``. The default is a model with an
        intercept and all variables in *x*. Using this requires the ``patsy``
        package. The name of an array or raster is ``x``.
    na_rm : bool
        Ignore missing values. If ``False``, the coefficients are missing for
        cells with a missing value.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster with the regression coefficients
    """
    from ..raster import SpatRaster

    if isinstance(x, SpatRaster):
        if x.nlyr != self.nlyr:
            raise ValueError("[regress] the two rasters must have the same number of layers")
        self.compare_geom(x)
        _, nms = _design(pd.DataFrame({"x": np.arange(1.0, self.nlyr + 1)}), formula)
        powers = _powers(nms)
        if powers is not None:
            opt = spatoptions(filename, overwrite)
            return raster(self._ptr.regress_raster(x._ptr, powers, bool(na_rm), nms, opt), "regress")

        def fun(row, nr):
            y, z = self.read_values(row, nr), x.read_values(row, nr)
            ok = ~(np.isnan(y) | np.isnan(z))
            out = np.full((len(y), len(nms)), np.nan)
            use = (ok.sum(axis=1) >= len(nms)) if na_rm else ok.all(axis=1)
            for i in np.flatnonzero(use):
                mm, _ = _design(pd.DataFrame({"x": z[i, ok[i]]}), formula)
                out[i] = least_squares(mm, y[i, ok[i]])
            return out
    else:
        if not isinstance(x, pd.DataFrame):
            x = pd.DataFrame({"x": np.asarray(x, dtype=float).ravel()})
        if len(x) != self.nlyr:
            raise ValueError("[regress] x must have one value (row) for each layer")
        if x.isna().any(axis=None):
            raise ValueError("[regress] x cannot have missing values")
        mm, nms = _design(x, formula)
        opt = spatoptions(filename, overwrite)
        return raster(self._ptr.regress(mm.ravel(order="F"), bool(na_rm), mm.shape[1], nms, opt),
                      "regress")

    out = template(self, len(nms), nms)
    return write_blocks(out, fun, filename, overwrite, n=max(1, self.nlyr) * 4, sources=self.sources)


# ── clusters ────────────────────────────────────────────────────────────────

def _nearest_center(v: np.ndarray, centers: np.ndarray) -> np.ndarray:
    out = np.empty(len(v), dtype=int)
    size = max(1, int(1e7 // max(1, centers.size)))
    for i in range(0, len(v), size):
        d = ((v[i:i + size, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        out[i:i + size] = d.argmin(axis=1)
    return out


def _kmeans(v: np.ndarray, centers: Any, iter_max: int, nstart: int, seed: Any) -> np.ndarray:
    """Return the cluster centers"""
    if np.ndim(centers) > 0:
        start = np.asarray(centers, dtype=float)
        if start.ndim != 2 or start.shape[1] != v.shape[1]:
            raise ValueError("[k_means] centers must have one column for each layer")
        starts = [start]
    else:
        u = np.unique(v, axis=0)
        k = int(centers)
        if not 1 <= k <= len(u):
            raise ValueError("[k_means] there are more centers than distinct data points")
        rng = np.random.default_rng(seed)
        starts = [u[rng.choice(len(u), k, replace=False)] for _ in range(max(1, nstart))]
    best = None
    for c in starts:
        c = c.copy()
        old = None
        for _ in range(max(1, iter_max)):
            g = _nearest_center(v, c)
            if old is not None and (g == old).all():
                break
            old = g
            n = np.bincount(g, minlength=len(c))
            for j in range(v.shape[1]):
                s = np.bincount(g, weights=v[:, j], minlength=len(c))
                c[n > 0, j] = s[n > 0] / n[n > 0]
        ss = ((v - c[_nearest_center(v, c)]) ** 2).sum()
        if best is None or ss < best[0]:
            best = (ss, c)
    return best[1]


def k_means(
    self,
    centers: Any = 3,
    *,
    iter_max: int = 10,
    nstart: int = 1,
    seed: Any = None,
    maxcell: float = 1_000_000,
    filename: str = "",
    overwrite: bool = False,
) -> Any:
    """
    Compute k-means clusters. The values of the layers of each cell are the
    data. Cells with a missing value are not used.

    Parameters
    ----------
    centers : int or array
        The number of clusters, or a matrix with initial cluster centers (one
        row for each cluster, one column for each layer).
    iter_max : int
        The maximum number of iterations.
    nstart : int
        The number of random sets of initial centers to try, if *centers* is a
        number. The best result is returned.
    seed : int, optional
        Seed for the random initial centers.
    maxcell : int
        If the raster has more cells, the cluster centers are computed with a
        regular sample of this size.
    filename : str
    overwrite : bool

    Returns
    -------
    SpatRaster with the cluster of each cell. The first cluster is 0.
    """
    v = sample_values(self, maxcell)
    v = v[~np.isnan(v).any(axis=1)]
    if len(v) == 0:
        raise ValueError("[k_means] there are no cells without missing values")
    c = _kmeans(v, centers, iter_max, nstart, seed)

    def fun(row, nr):
        d = self.read_values(row, nr)
        ok = ~np.isnan(d).any(axis=1)
        out = np.full(len(d), np.nan)
        out[ok] = _nearest_center(d[ok], c)
        return out

    return write_blocks(template(self, 1), fun, filename, overwrite,
                        n=self.nlyr * 4, sources=self.sources)


# ── principal components ────────────────────────────────────────────────────

class PrincipalComponents:
    """
    Principal components, computed with ``r.princomp()`` or ``r.prcomp()``. Use
    ``r.predict(pc)`` to create a raster with the component scores.

    Attributes
    ----------
    loadings : pandas.DataFrame
        One row for each layer, and one column for each component.
    sdev : pandas.Series
        The standard deviation of the components.
    center, scale : pandas.Series
        The values subtracted from the variables, and by which they are divided.
    """

    def __init__(self, loadings, sdev, center, scale, prefix: str) -> None:
        nms = list(center.index)
        comp = [f"{prefix}{i + 1}" for i in range(loadings.shape[1])]
        self.loadings = pd.DataFrame(loadings, index=nms, columns=comp)
        self.sdev = pd.Series(sdev, index=comp)
        self.center = center
        self.scale = scale

    def predict(self, data: "pd.DataFrame") -> "pd.DataFrame":
        """The component scores for *data*, a DataFrame with the same variables."""
        v = data[list(self.center.index)].to_numpy(dtype=float)
        v = (v - self.center.to_numpy()) / self.scale.to_numpy()
        return pd.DataFrame(v @ self.loadings.to_numpy(), columns=self.loadings.columns)

    def __repr__(self) -> str:
        p = self.sdev ** 2 / (self.sdev ** 2).sum()
        tab = pd.DataFrame({"sdev": self.sdev, "proportion": p, "cumulative": p.cumsum()})
        return f"PrincipalComponents\n{tab}\n\nloadings\n{self.loadings}"


PrincipalComponents.__module__ = "spat"


def princomp(
    self,
    cor: bool = False,
    fix_sign: bool = True,
    use: str = "pairwise.complete.obs",
    maxcell: float = float("inf"),
) -> PrincipalComponents:
    """
    Principal components of the layers, computed with the covariance (or
    correlation) matrix. All cells are used, without loading all values into
    memory.

    Parameters
    ----------
    cor : bool
        Use the correlation matrix instead of the covariance matrix.
    fix_sign : bool
        Make the first loading of each component positive.
    use : str
        How to treat missing values; see :meth:`layer_cor`.
    maxcell : int
        Use a regular sample of (about) this size if there are more cells.

    Returns
    -------
    PrincipalComponents
        Use :meth:`predict` to create a raster with the components.
    """
    if self.nlyr < 2:
        raise ValueError("[princomp] the raster must have more than one layer")
    lc = self.layer_cor("cov", use=use, as_sample=False, maxcell=maxcell)
    cv = np.asarray(lc["covariance"], dtype=float)
    if np.isnan(cv).any():
        raise ValueError("[princomp] the covariance matrix has missing values")
    center = np.diag(np.asarray(lc["mean"], dtype=float))
    scale = np.ones(len(cv))
    if cor:
        scale = np.sqrt(np.diag(cv))
        cv = cv / np.outer(scale, scale)
    ev, vec = np.linalg.eigh(cv)
    ev, vec = np.clip(ev[::-1], 0, None), vec[:, ::-1]
    if fix_sign:
        vec = vec * np.where(vec[0] < 0, -1, 1)
    return PrincipalComponents(vec, np.sqrt(ev), pd.Series(center, index=self.names),
                               pd.Series(scale, index=self.names), "Comp.")


def prcomp(
    self,
    center: bool = True,
    scale: bool = False,
    rank: Optional[int] = None,
    maxcell: float = float("inf"),
) -> PrincipalComponents:
    """
    Principal components of the layers, computed with a singular value
    decomposition of the cell values.

    Parameters
    ----------
    center : bool
        Subtract the mean of each layer.
    scale : bool
        Divide by the standard deviation of each layer.
    rank : int, optional
        The maximum number of components.
    maxcell : int
        Use a regular sample of (about) this size if there are more cells.

    Returns
    -------
    PrincipalComponents
        Use :meth:`predict` to create a raster with the components.
    """
    v = sample_values(self, maxcell)
    v = v[~np.isnan(v).any(axis=1)]
    ctr = v.mean(axis=0) if center else np.zeros(v.shape[1])
    v = v - ctr
    scl = np.sqrt((v ** 2).sum(axis=0) / (len(v) - 1)) if scale else np.ones(v.shape[1])
    if (scl == 0).any():
        raise ValueError("[prcomp] cannot rescale a constant layer")
    _, s, vt = np.linalg.svd(v / scl, full_matrices=False)
    k = len(s) if rank is None else min(int(rank), len(s))
    return PrincipalComponents(vt[:k].T, s[:k] / np.sqrt(len(v) - 1),
                               pd.Series(ctr, index=self.names),
                               pd.Series(scl, index=self.names), "PC")
