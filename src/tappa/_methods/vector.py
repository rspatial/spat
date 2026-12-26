"""Methods of SpatVector"""
from __future__ import annotations

import os
import warnings
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._wrap import wrap
from ._util import messages, spatoptions


def _vector(ptr: Any, caller: str) -> Any:
    return wrap(messages(ptr, caller))


def rbind(x: Sequence[Any]) -> Any:
    """Combine a list of SpatVectors"""
    x = list(x)
    out = x[0]._ptr.deepcopy()
    for i in x[1:]:
        out = out.append(i._ptr, True)
    return _vector(out, "vect")


def _set(x: Any, d: Any = None) -> Any:
    """A copy with other attributes (a DataFrame), or without attributes."""
    if d is not None and d.shape[1] > 0:
        return x.set_values(d.reset_index(drop=True))
    y = x._ptr.deepcopy()
    y.remove_df()
    return wrap(y)


def _values(x: Any) -> "pd.DataFrame":
    d = x.values()
    return pd.DataFrame(index=range(x.nrow)) if d is None or d.shape[1] == 0 else d


# ── metadata ────────────────────────────────────────────────────────────────

def _layer_is_file(source: str, layer: str) -> bool:
    return layer == os.path.splitext(os.path.basename(source))[0]


def _sources(x: Any) -> str:
    if not x.source:
        return ""
    return x.source if _layer_is_file(x.source, x.layer) else f"{x.source}::{x.layer}"


# ── change geometries ───────────────────────────────────────────────────────

def densify(self, interval: float, equalize: bool = True, flat: bool = False) -> Any:
    """
    Add nodes to lines or polygons.

    Parameters
    ----------
    interval : float
        The largest distance between nodes, in m if the coordinate reference
        system is longitude/latitude, else in its units.
    equalize : bool
        Make the distance between the nodes of a segment the same. This can
        make it shorter than *interval*.
    flat : bool
        Ignore the curvature of the earth for longitude/latitude data. The unit
        is then degrees.

    Returns
    -------
    SpatVector
    """
    return _vector(self._ptr.densify(float(interval), bool(equalize), bool(flat)), "densify")


def normalize_longitude(self) -> Any:
    """
    Change longitudes outside of (-180, 180) such that they are within this
    range. Geometries that cross the date line are split into parts.

    Returns
    -------
    SpatVector
    """
    if self.nrow == 0:
        return self.copy()
    d = _values(self)
    name = "_id_"
    x = _set(self, pd.DataFrame({name: range(self.nrow)}))
    out = _vector(x._ptr.normalize_longitude(), "normalize_longitude")
    if out.nrow > self.nrow:
        out = out.aggregate(name, dissolve=False)
    order = np.asarray(out[name], dtype=int)
    return _set(out, d.iloc[order])


def snap_to(self, y: Any, paired: bool = True) -> Any:
    """
    Move points to the nearest location on other geometries.

    Parameters
    ----------
    y : SpatVector
    paired : bool
        If ``True`` and there are as many geometries in *y* as there are
        points, snap each point to the geometry with the same number.
        Otherwise, use the nearest geometry.

    Returns
    -------
    SpatVector
    """
    return _vector(self._ptr.snap_to(y._ptr, bool(paired), spatoptions()), "snap_to")


def min_circle(self, by: str = "") -> Any:
    """
    The smallest circle that contains the geometries.

    Parameters
    ----------
    by : str
        Name of an attribute, to get a circle for each group.

    Returns
    -------
    SpatVector
    """
    return self.hull("circle", by)


def min_rect(self, by: str = "") -> Any:
    """
    The smallest (rotated) rectangle that contains the geometries.

    Parameters
    ----------
    by : str
        Name of an attribute, to get a rectangle for each group.

    Returns
    -------
    SpatVector
    """
    return self.hull("rectangle", by)


def agitate(self, maxdist: float) -> Any:
    """
    Move points to a random location nearby.

    Parameters
    ----------
    maxdist : float
        The largest distance, in m or in the units of the coordinate reference
        system.

    Returns
    -------
    SpatVector
    """
    import tappa as pt
    if not self.is_points:
        raise ValueError("[agitate] this is only possible for points")
    if maxdist < 0:
        raise ValueError("[agitate] maxdist must be positive")
    if maxdist == 0 or self.nrow == 0:
        return self.copy()
    b = pt.vect(self.crds(), type="points", crs=self.crs).buffer(maxdist)
    s = spat_sample(b, [1] * b.nrow)
    return _set(pt.vect(s.crds(), type="points", crs=self.crs), _values(self))


def cartogram(self, var: str, type: str = "nc", inside: bool = False, exp: float = 1) -> Any:
    """
    Make a cartogram: the size of polygons is changed such that the area
    represents a variable.

    Parameters
    ----------
    var : str
        The name of the attribute (positive numbers).
    type : str
        "nc" for a non-contiguous cartogram, or "circles".
    inside : bool
        Use centroids that are inside the polygons.
    exp : float
        Expansion factor for the size of the polygons or circles.

    Returns
    -------
    SpatVector
    """
    import tappa as pt
    if not self.is_polygons:
        raise ValueError("[cartogram] this is only possible for polygons")
    if type not in ("nc", "circles"):
        raise ValueError("[cartogram] type must be 'nc' or 'circles'")
    v = pd.to_numeric(pd.Series(self[var]), errors="coerce").to_numpy(dtype=float)
    keep = np.flatnonzero(v > 0)
    if len(keep) == 0:
        return pt.vect("POLYGON EMPTY")
    x, v = self[keep.tolist()], v[keep]
    f = v / v.max()
    exp = np.sqrt(exp if exp > 0 else 1)
    ctr = x.centroids(inside=inside)
    if type == "circles":
        w = np.max(ctr.buffer(np.asarray(x.width(), dtype=float).tolist()).width())
        return ctr.buffer((exp * np.sqrt(f / np.pi) * w / 4).tolist())
    xy = np.asarray(ctr.crds())
    s = np.sqrt(np.asarray(x.expanse()))
    f = s[f.argmax()] / s * np.sqrt(f) * exp
    return rbind([x[i].rescale(f[i], x0=xy[i, 0], y0=xy[i, 1]) for i in range(x.nrow)])


# ── select geometries ───────────────────────────────────────────────────────

def unique(self, geom: bool = True, atts: bool = True) -> Any:
    """
    Remove duplicates.

    Parameters
    ----------
    geom : bool
        Compare the geometries.
    atts : bool
        Compare the attributes.

    Returns
    -------
    SpatVector
    """
    d = _values(self).copy()
    if not atts:
        d = pd.DataFrame(index=range(self.nrow))
        if not geom:
            warnings.warn("[unique] geom and atts are both False", stacklevel=2)
            return self.copy()
    d.columns = range(d.shape[1])
    if geom:
        d["geom"] = list(self._ptr.hex())
    if d.shape[1] == 0:
        return self[0]
    return self[np.flatnonzero(~d.duplicated().to_numpy()).tolist()]


def na_omit(self, field: Any = None, geom: bool = False) -> Any:
    """
    Remove geometries with missing values.

    Parameters
    ----------
    field : str or list of str, optional
        The attributes to consider. Use "" for all attributes.
    geom : bool
        Remove geometries with missing coordinates.

    Returns
    -------
    SpatVector
    """
    keep = np.ones(self.nrow, dtype=bool)
    if geom:
        keep &= ~is_na(self)
    if field is not None:
        d = _values(self)
        field = [field] if isinstance(field, str) else list(field)
        if "" not in field:
            d = d[field]
        keep &= ~d.isna().any(axis=1).to_numpy()
    return self[np.flatnonzero(keep).tolist()]


def is_na(self) -> np.ndarray:
    """For each geometry: is it empty, or does it have missing coordinates?"""
    out = np.array(self._ptr.naGeoms(), dtype=bool)
    out[empty_geoms(self)] = True
    return out


def empty_geoms(self) -> np.ndarray:
    """The (0-based) numbers of the geometries that are empty."""
    return np.array(self._ptr.nullGeoms(), dtype=int)


def sort(self, v: Union[str, Sequence[str]], decreasing: bool = False) -> Any:
    """
    Sort the geometries by one or more attributes.

    Parameters
    ----------
    v : str or list of str
        The name(s) of the attribute(s).
    decreasing : bool

    Returns
    -------
    SpatVector
    """
    v = [v] if isinstance(v, str) else list(v)
    d = _values(self).reset_index(drop=True)
    return self[d.sort_values(v, ascending=not decreasing, kind="stable").index.tolist()]


def select_size(
    self, n: Optional[int] = None, largest: bool = True, threshold: Optional[float] = None,
    dissolve: bool = False, singleparts: bool = True,
) -> Any:
    """
    Select geometries by size: the area of polygons, or the length of lines.

    Parameters
    ----------
    n : int, optional
        The number of geometries to keep.
    largest : bool
        Keep the largest (``True``) or the smallest geometries.
    threshold : float, optional
        Keep geometries that are at least (or at most if ``largest=False``)
        this size, in m2 or m.
    dissolve : bool
        Aggregate the geometries first.
    singleparts : bool
        Separate multi-part geometries first.

    Returns
    -------
    SpatVector
    """
    if not (self.is_polygons or self.is_lines):
        raise ValueError("[select_size] this is only possible for polygons or lines")
    x = self
    if dissolve:
        x = x.aggregate()
    if singleparts:
        x = x.disagg()
    size = np.asarray(x.expanse() if x.is_polygons else x.perim(), dtype=float)
    keep = np.arange(len(size))
    if threshold is not None:
        keep = np.flatnonzero(size >= threshold if largest else size <= threshold)
    if n is not None:
        order = keep[np.argsort(size[keep], kind="stable")]
        keep = (order[::-1] if largest else order)[:int(n)]
    return x[keep.tolist()]


def spat_sample(
    self, size: Any, method: str = "random", strata: Any = None, seed: Optional[int] = None,
) -> Any:
    """
    Take a sample of points in polygons or on lines.

    Parameters
    ----------
    size : int or sequence of int
        The number of points; or the number of points for each geometry (or for
        each stratum if *strata* is used).
    method : str
        "random" or "regular".
    strata : str or sequence, optional
        The name of an attribute, or a value for each geometry, with groups to
        take a sample from.
    seed : int, optional
        Seed for the random numbers.

    Returns
    -------
    SpatVector
        Points, with the attributes of the geometry in which they are located.

    See Also
    --------
    grid_sample
    """
    method = method.lower()
    if method not in ("random", "regular"):
        raise ValueError("[spat_sample] method must be 'random' or 'regular'")
    if not (self.is_polygons or self.is_lines):
        raise ValueError("[spat_sample] this is only possible for polygons or lines; "
                         "for points, select them with an index, or see grid_sample")
    rng = np.random.default_rng(seed)
    s = [int(round(i)) for i in np.atleast_1d(size)]
    if min(s) < 0 or max(s) < 1:
        raise ValueError("[spat_sample] size must be positive")
    if strata is not None:
        g = pd.Series(self[strata] if isinstance(strata, str) else list(strata))
        if len(g) != self.nrow:
            raise ValueError("[spat_sample] strata must have one value for each geometry")
        u = pd.unique(g.dropna())
        if len(s) not in (1, len(u)):
            raise ValueError("[spat_sample] size must have length 1 or the number of strata")
        return rbind([
            spat_sample(self[np.flatnonzero(g == k).tolist()], n, method,
                        seed=int(rng.integers(2 ** 31))) for k, n in zip(u, np.resize(s, len(u)))])
    r = int(rng.integers(2 ** 31))
    if len(s) == 1:
        out = self._ptr.sample(s[0], method, r)
    else:
        if len(s) != self.nrow:
            raise ValueError("[spat_sample] size must have one number for each geometry")
        out = self._ptr.sampleGeom(s, method, r)
    messages(self._ptr, "spat_sample")
    return _vector(out, "spat_sample")


# ── nearest and furthest ────────────────────────────────────────────────────

def nearest(
    self, y: Any = None, pairs: bool = False, centroids: bool = True, lines: bool = False,
    method: str = "geo",
) -> Any:
    """
    Find the nearest geometry (or location) for each geometry.

    Parameters
    ----------
    y : SpatVector, optional
        By default the nearest other geometry of the object itself is found.
    pairs : bool
        Compare each geometry with the geometry with the same number in *y*.
    centroids : bool
        Use the centroids of polygons.
    lines : bool
        Return lines between the locations instead of points.
    method : str
        For longitude/latitude data: "geo", "haversine" or "cosine".

    Returns
    -------
    SpatVector
        The nearest points (or lines), with attributes "from_id", "from_x",
        "from_y", "to_id", "to_x", "to_y", and "distance". The ids are the
        0-based numbers of the geometries.
    """
    import tappa as pt
    if method not in ("geo", "haversine", "cosine"):
        raise ValueError("[nearest] method must be 'geo', 'haversine', or 'cosine'")
    x = self.centroids() if self.is_polygons and centroids else self
    nms = ["from_id", "from_x", "from_y", "to_id", "to_x", "to_y", "distance"]

    def make(d):
        a, b = d[["from_x", "from_y"]].to_numpy(), d[["to_x", "to_y"]].to_numpy()
        if lines:
            i = np.arange(1, len(d) + 1)
            g = np.vstack([np.column_stack([i, i * 0 + 1, a]), np.column_stack([i, i * 0 + 1, b])])
            out = pt.vect(g[np.argsort(g[:, 0], kind="stable")].astype(float), type="lines", crs=self.crs)
        else:
            out = pt.vect(b.astype(float), type="points", crs=self.crs)
        return out.set_values(d)

    if y is not None and y.is_polygons and centroids:
        y = y.centroids()
    if x.is_lonlat and not (x.is_points and (y is None or y.is_points)):
        return make(_nearest_nodes(x, y, pairs, method))

    if y is None:
        z = _vector(x._ptr.near_within(method), "nearest")
        if z.is_points:
            d = z.values()
            to = (d["to_id"] if "to_id" in d else d.iloc[:, 0]).to_numpy(dtype=int)
            xy = np.asarray(x.crds())
            return make(pd.DataFrame({
                "from_id": range(len(to)), "from_x": xy[:, 0], "from_y": xy[:, 1], "to_id": to,
                "to_x": xy[to, 0], "to_y": xy[to, 1],
                "distance": d["distance"].to_numpy(dtype=float)}))
    else:
        z = _vector(x._ptr.near_between(y._ptr, bool(pairs), method), "nearest")
        if z.is_points:
            d = z.values()
            d.columns = nms
            return make(d.astype({"from_id": int, "to_id": int}))

    # lines between the nearest locations
    g = pd.DataFrame(z.geom()[:, [0, 2, 3]], columns=["id", "x", "y"]).groupby("id", sort=False)
    a, b = g.first().to_numpy(), g.last().to_numpy()
    dist = np.asarray(z.perim(), dtype=float)
    if pairs and y is not None:
        to = np.arange(len(b))
    else:
        dm = np.asarray(pt.vect(b, type="points", crs=self.crs).distance(
            _set(x if y is None else y)), dtype=float).reshape(len(b), -1)
        if y is None:
            np.fill_diagonal(dm, np.inf)
        to = dm.argmin(axis=1)
    return make(pd.DataFrame(np.column_stack([
        np.arange(len(a)), a, to, b, dist]), columns=nms).astype({"from_id": int, "to_id": int}))


def _nearest_nodes(x: Any, y: Any, pairs: bool, method: str) -> "pd.DataFrame":
    """
    Nearest locations for lines and polygons with longitude/latitude
    coordinates. Uses nodes that are at most 1 km apart.
    """
    import tappa as pt

    def nodes(v):
        g = (v if v.is_points else densify(v, 1000)).geom()
        return g[:, 0].astype(int) - int(g[:, 0].min()), \
            pt.vect(g[:, 2:4].astype(float), type="points", crs=v.crs)

    ix, px = nodes(x)
    iy, py = (ix, px) if y is None else nodes(y)
    z = x if y is None else y
    touch = np.asarray(_set(x).relate(_set(z), "intersects"), dtype=bool)
    if y is None:
        np.fill_diagonal(touch, False)
    out = []
    for i in range(x.nrow):
        use = np.ones(z.nrow, dtype=bool)
        if y is None:
            use[i] = False
        elif pairs:
            use[:] = False
            use[i] = True
        both = np.flatnonzero(touch[i] & use)
        if len(both):
            j = int(both[0])
            c = _set(x[i]).crds() if x.is_points else _set(z[j]).crds() if z.is_points else None
            if c is None:
                k = _set(x[i]).as_lines().intersect(_set(z[j])) if x.is_polygons else \
                    _set(x[i]).intersect(_set(z[j]))
                # one polygon can be inside the other
                c = k.crds() if k.nrow else _set(z[j]).crds()
            out.append([i, *c[0][:2], j, *c[0][:2], 0.0])
            continue
        sel = np.flatnonzero(use[iy])
        d = px[np.flatnonzero(ix == i).tolist()].nearest(py[sel.tolist()], method=method).values()
        d = d.iloc[int(d["distance"].to_numpy().argmin())]
        out.append([i, d["from_x"], d["from_y"], iy[sel[int(d["to_id"])]], d["to_x"], d["to_y"],
                    d["distance"]])
    out = pd.DataFrame(out, columns=[
        "from_id", "from_x", "from_y", "to_id", "to_x", "to_y", "distance"])
    return out.astype({"from_id": int, "to_id": int})


def furdist(self, y: Any, pairwise: bool = False, unit: str = "m") -> Any:
    """
    The largest distance between the geometries of two objects.

    Parameters
    ----------
    y : SpatVector
    pairwise : bool
        Compare each geometry with the geometry with the same number in *y*.
    unit : str
        "m" or "km".

    Returns
    -------
    numpy.ndarray
        If ``pairwise=True``; otherwise a pandas.DataFrame with (0-based)
        "from" and "to", and "distance".
    """
    out = self._ptr.furthest_distance(y._ptr, bool(pairwise), unit, spatoptions())
    messages(self._ptr, "furdist")
    if pairwise:
        return np.array(out[0], dtype=float)
    return pd.DataFrame({"from": np.array(out[0], dtype=int), "to": np.array(out[1], dtype=int),
                         "distance": np.array(out[2], dtype=float)})


# ── split and combine ───────────────────────────────────────────────────────

def split(self, f: Any, min_node_dist: float = 10_000) -> Any:
    """
    Split into groups; or split the geometries of polygons or lines with other
    geometries.

    Parameters
    ----------
    f : str, list of str, sequence, or SpatVector
        The name(s) of the attribute(s) that define the groups, or a value for
        each geometry. Or a SpatVector with lines or polygons to split
        geometries with.
    min_node_dist : float
        The distance between nodes that are added to longitude/latitude data
        before splitting, in m. Only if *f* is a SpatVector.

    Returns
    -------
    list of SpatVector
        If *f* defines groups; or a SpatVector if *f* is a SpatVector.
    """
    if not isinstance(f, type(self)):
        d = _values(self)
        if isinstance(f, str):
            f = [f]
        if len(f) and all(isinstance(i, str) and i in d.columns for i in f):
            g = d[list(f)].astype(str).agg(".".join, axis=1) if len(f) > 1 else d[f[0]]
        else:
            g = pd.Series(list(f))
            if len(g) != self.nrow:
                raise ValueError("[split] f must have one value for each geometry")
        g = g.reset_index(drop=True)
        return [self[g.index[g.isna() if pd.isna(u) else g == u].tolist()] for u in pd.unique(g)]

    if self.is_points or f.is_points:
        raise ValueError("[split] both objects must have lines or polygons")
    x = self
    f = _set(f)
    if f.is_polygons:
        f = f.as_lines()
    if x.is_lonlat:
        if min_node_dist <= 100:
            raise ValueError("[split] min_node_dist must be larger than 100")
        x, f = densify(x, min_node_dist), densify(f, min_node_dist)
    if not np.asarray(x.relate(f, "intersects")).any():
        warnings.warn("[split] the geometries do not intersect", stacklevel=2)
        return x
    if x.is_polygons:
        e = _set(_set(f).intersect(_set(x))).elongate(0.00001)
        k = rbind([_set(x.as_lines()), e]).aggregate()
        return x.intersect(_set(k.make_nodes().as_polygons()))
    d = _values(x)
    y = _set(x, pd.DataFrame({"ID1": range(x.nrow)})).disagg()
    y = y.erase(f).disagg()
    return _set(y, d.iloc[np.asarray(y["ID1"], dtype=int)])


def combine_geoms(
    self, y: Any, *, overlap: bool = True, boundary: bool = True, distance: bool = True,
    append: bool = True, minover: float = 0.1, maxdist: float = float("inf"),
    dissolve: bool = True, erase: bool = True,
) -> Any:
    """
    Combine polygons with the polygons of another object that they overlap
    with, share a boundary with, or that are nearest.

    Parameters
    ----------
    y : SpatVector
        The polygons to add.
    overlap : bool
        Combine geometries that overlap the most.
    boundary : bool
        Combine geometries that share the longest boundary. This is done after
        considering overlap.
    distance : bool
        Combine geometries that are nearest. This is done last.
    append : bool
        Append the remaining geometries.
    minover : float
        The minimum fraction of the area of a geometry in *y* that must overlap.
    maxdist : float
        The largest distance to combine geometries.
    dissolve : bool
        Dissolve the boundaries between the geometries that are combined.
    erase : bool
        Remove the areas of *y* that overlap with *self* first.

    Returns
    -------
    SpatVector
    """
    x = self
    if not (x.is_polygons and y.is_polygons):
        raise ValueError("[combine_geoms] both objects must have polygons")
    if x.nrow == 0:
        return rbind([x, y]) if append else x
    if y.nrow == 0:
        return x
    if x.crs == "" or y.crs == "":
        raise ValueError("[combine_geoms] both objects must have a crs")
    if x.crs != y.crs:
        raise ValueError("[combine_geoms] the crs of the objects is not the same")
    dx, dy = _values(x), _values(y)
    x = _set(x, pd.DataFrame({"idx": range(x.nrow)}))
    y = _set(y, pd.DataFrame({"idy": range(y.nrow)})).erase()

    def ids(v, name):
        return np.asarray(v[name], dtype=int)

    def drop(v, i):
        return v[sorted(set(range(v.nrow)) - set(i))] if len(set(i)) < v.nrow else None

    def combine(add, idx, dissolve):
        add = _set(add, pd.DataFrame({"idx": idx}))
        z = rbind([x, add]).aggregate("idx", dissolve=dissolve)
        return _set(z, pd.DataFrame({"idx": ids(z, "idx")}))

    if overlap:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xy = y.intersect(x)
        if xy.nrow > 0:
            a = pd.DataFrame({"idx": ids(xy, "idx"), "idy": ids(xy, "idy"),
                              "area": xy.expanse()})
            a = a.sort_values(["idy", "area"], ascending=[True, False]).drop_duplicates("idy")
            pos = {k: i for i, k in enumerate(ids(y, "idy"))}
            total = np.asarray(y.expanse())[[pos[k] for k in a["idy"]]]
            a = a[a["area"].to_numpy() / total >= minover]
            if len(a) > 0:
                src = y.erase(x) if erase else y
                have = {k: i for i, k in enumerate(ids(src, "idy"))} if src.nrow else {}
                sel = [(have[k], j) for k, j in zip(a["idy"], a["idx"]) if k in have]
                if sel:
                    x = combine(src[[i for i, _ in sel]], [j for _, j in sel], dissolve)
                y = drop(y, [pos[k] for k in a["idy"]])

    if boundary and y is not None:
        ye = y.erase(x)
        p = ye.shared_paths(x) if ye.nrow else None
        if p is not None and p.nrow > 0:
            q = pd.DataFrame({"id1": ids(p, "id1"), "id2": ids(p, "id2"), "s": p.perim()})
            q = q.sort_values(["id1", "s"], ascending=[True, False]).drop_duplicates("id1")
            idy = ids(ye, "idy")[q["id1"].to_numpy()]
            pos = {k: i for i, k in enumerate(ids(y, "idy"))}
            rows = [pos[k] for k in idy]
            src = ye[q["id1"].tolist()] if erase else y[rows]
            x = combine(src, ids(x, "idx")[q["id2"].to_numpy()], dissolve)
            y = drop(y, rows)

    if distance and y is not None and maxdist > 0:
        n = nearest(y, x).values()
        n = n[n["distance"] <= maxdist]
        if len(n) > 0:
            i = n["from_id"].astype(int).tolist()
            x = combine(y[i], ids(x, "idx")[n["to_id"].to_numpy(dtype=int)], False)
            y = drop(y, i)

    out = _set(x, dx.iloc[ids(x, "idx")])
    if append and y is not None:
        rest = dy.iloc[ids(y, "idy")].reset_index(drop=True)
        rest_v = y
        if erase:
            rest_v = _set(y, pd.DataFrame({"i": range(y.nrow)})).erase(x)
            if rest_v.nrow == 0:
                return out
            rest = rest.iloc[ids(rest_v, "i")]
        out = rbind([out, _set(rest_v, rest)])
    return out


# ── files with many geometries ──────────────────────────────────────────────


def query(
    self, start: int = 0, n: Optional[int] = None, vars: Optional[Sequence[str]] = None,
    where: Optional[str] = None, extent: Any = None, filter: Any = None,
    sql: Optional[str] = None, dialect: str = "", what: str = "",
) -> Any:
    """
    Read a part of the file.

    Parameters
    ----------
    start : int
        The (0-based) number of the first geometry.
    n : int, optional
        The number of geometries.
    vars : sequence of str, optional
        The names of the attributes.
    where : str, optional
        Expression to select geometries, such as ``"POP > 1000"``.
    extent : SpatExtent, optional
        Only read geometries that intersect with this extent.
    filter : SpatVector, optional
        Only read geometries that intersect with these geometries.
    sql : str, optional
        An SQL statement. In that case *start*, *n*, *vars* and *where* are
        not used.
    dialect : str
        The SQL dialect: "OGRSQL", "SQLite", or "" for the default.
    what : str
        "geoms" to only read the geometries, or "attributes" to only get the
        attributes (a DataFrame).

    Returns
    -------
    SpatVector or pandas.DataFrame
    """
    import tappa as pt
    v = self._ptr.v
    e = list(v.read_extent)
    if len(e) == 4:
        e = pt.ext(*e)
        extent = e if extent is None else e.intersect(pt.ext(extent))
        if extent is None:
            raise ValueError("[query] the extents do not overlap")
    cols = "*"
    if vars is not None:
        vars = list(dict.fromkeys([vars] if isinstance(vars, str) else vars))
        bad = [i for i in vars if i not in self.names]
        if bad:
            raise ValueError(f"[query] not a variable name: {', '.join(bad)}")
        if len(vars) < len(self.names):
            cols = ", ".join(f'"{i}"' for i in vars)
    if sql is None:
        nr = self.nrow
        n = nr if n is None else min(int(n), nr - start)
        sql = f'SELECT {cols} FROM "{v.layer}"'
        if where is not None:
            sql += f" WHERE {where}"
        if start > 0 or n < nr:
            sql += f" LIMIT {n} OFFSET {start}" if start > 0 else f" LIMIT {n}"
    if v.read_query:
        raise ValueError("[query] a query was used to create this object; "
                         "use that query to make a selection")
    out = pt.vect(v.source, query=sql, extent=extent, filter=filter, what=what, dialect=dialect)
    return out.values() if what == "attributes" else out


