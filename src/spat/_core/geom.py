"""
Vector geometry operations.

Functions operate directly on :class:`SpatVector` objects and cover set
operations (union, intersect, erase, cover, symmetric difference), geometry
modification (buffer, hull, simplify, clean, snap, flip, rotate, …), topology
utilities, and predicates.
"""

from __future__ import annotations

import math
import warnings
from numbers import Real
from typing import Any, List, Optional, Union

import numpy as np

from ._helpers import messages
from .._terra import SpatExtent, SpatOptions, SpatRaster, SpatVector

def _opt() -> SpatOptions:
    return SpatOptions()


# ── Validity ─────────────────────────────────────────────────────────────────

def is_valid(
    x: SpatVector,
    with_messages: bool = False,
) -> Any:
    """
    Check the validity of polygon geometries.

    Args:
        x: SpatVector of polygons (or any geometry type; non-polygon
            geometries are always considered valid).
        with_messages: If True, return a list of ``(valid, reason)`` tuples
            with one entry per geometry, where ``reason`` is a string
            describing the invalidity (empty string for valid geometries).
            If False (default), return a list of booleans.

    Returns:
        List of bool, or list of (bool, str) tuples when
        ``with_messages=True``.
    """
    if with_messages:
        raw = x.geos_isvalid_msg()
        out = []
        for i in range(0, len(raw), 2):
            valid = (raw[i] == "\x01")
            out.append((valid, raw[i + 1]))
        return out
    return x.geos_isvalid()


def make_valid(x: SpatVector, buffer: bool = False) -> SpatVector:
    """
    Attempt to fix invalid polygon geometries.

    Args:
        x: SpatVector of polygons.
        buffer: If True, a zero-width buffer is used to create valid polygons.
            Use with caution: this method may result in data loss, for example
            only a single part of a self-intersecting polygon may be
            preserved.

    Returns:
        SpatVector with valid geometries.
    """
    if buffer and x.type() == "polygons":
        from .crs import crs as _crs
        xc = _crs(x)
        x.set_crs("local")
        x = x.buffer([0.0], 10, "round", "round", float("nan"), False)
        x.set_crs(xc)
        return messages(x, "makeValid")
    x = x.makeValid()
    return messages(x, "makeValid")


# ── Set operations ───────────────────────────────────────────────────────────

def union(
    x: SpatVector,
    y: Optional[SpatVector] = None,
) -> SpatVector:
    """
    Compute the union of vector geometries.

    When ``y`` is provided, the two SpatVectors are combined and overlapping
    polygons between (not within) objects are intersected. For lines and
    points the datasets are simply combined (equivalent to ``rbind``).
    Attributes are joined.

    When ``y`` is omitted, overlapping polygons within ``x`` are
    intersected (self-union). Original attributes are lost; new attributes
    record how many and which input polygons overlapped.

    Args:
        x: SpatVector.
        y: SpatVector to union with ``x``. If not provided, a self-union is
            performed.

    Returns:
        SpatVector.
    """
    if y is None:
        x = x.union_self()
    else:
        if x.type() != "polygons":
            x = x.append(y)
        else:
            x = x.union(y)
    return messages(x, "union")


def _intersect_vect(x: SpatVector, y: Union[SpatVector, SpatExtent]) -> SpatVector:
    """
    Intersect a SpatVector with another SpatVector or a SpatExtent.

    When ``y`` is a SpatExtent, the operation is equivalent to
    ``crop`` with the extent.

    Intersecting points with points uses the extent of ``y``.  Intersecting
    points and lines is not supported; create a polygon buffer from the lines
    first and use that with ``intersect_vect``.

    Args:
        x: SpatVector.
        y: SpatVector or SpatExtent to intersect with.

    Returns:
        SpatVector containing only the overlapping parts of ``x`` and ``y``,
        with combined attributes.
    """
    if isinstance(y, SpatExtent):
        return _crop_vect(x, y)
    x = x.intersect(y, True)
    return messages(x, "intersect")


def erase(
    x: SpatVector,
    y: Optional[Union[SpatVector, SpatExtent]] = None,
    sequential: bool = True,
) -> SpatVector:
    """
    Erase parts of a SpatVector.

    Three forms are supported:

    * **Self-erase** (``y=None``): erase the overlapping areas within ``x``
      itself. If ``sequential=True`` (default), each polygon is erased
      against the preceding ones in order. If ``sequential=False``, all
      overlapping areas are removed and only the areas covered by a single
      geometry are kept.
    * **Erase with SpatVector**: erase the areas of ``y`` from ``x``.
    * **Erase with SpatExtent**: erase the rectangular region from ``x``.

    Args:
        x: SpatVector.
        y: SpatVector, SpatExtent, or None (self-erase).
        sequential: Only used for self-erase. If True, polygons are erased
            sequentially. If False, all overlapping areas are erased at once.

    Returns:
        SpatVector.
    """
    if y is None:
        x = x.erase_self(sequential)
    elif isinstance(y, SpatExtent):
        from .vect import vect as _vect
        yv = _vect(y)
        x = x.erase(yv)
    else:
        x = x.erase_agg(y)
    return messages(x, "erase")


def symdif(x: SpatVector, y: SpatVector) -> SpatVector:
    """
    Compute the symmetrical difference of two polygon SpatVectors.

    The result contains the areas that are in ``x`` or ``y`` but not in both.

    Args:
        x: SpatVector of polygons.
        y: SpatVector of polygons.

    Returns:
        SpatVector.
    """
    x = x.symdif(y)
    return messages(x, "symdif")


def _cover_vect(
    x: SpatVector,
    y: SpatVector,
    identity: bool = False,
    expand: bool = True,
) -> SpatVector:
    """
    Replace parts of ``x`` that overlap with ``y``.

    Areas of ``x`` that overlap with ``y`` are replaced by ``y``, or, if
    ``identity=True``, intersected with ``y``.

    Args:
        x: SpatVector.
        y: SpatVector used to cover or intersect overlapping areas of ``x``.
        identity: If True, overlapping areas are intersected rather than
            simply replaced.
        expand: If True (default), parts of ``y`` that are outside ``x`` are
            included in the result.

    Returns:
        SpatVector.
    """
    x = x.cover(y, identity, expand)
    return messages(x, "cover")


# ── Crop / mask ───────────────────────────────────────────────────────────────

def _crop_vect(
    x: SpatVector,
    y: Union[SpatVector, SpatExtent, Any],
    use_ext: bool = False,
) -> SpatVector:
    """
    Cut out a geographic subset of a SpatVector.

    When cropping a SpatVector with another SpatVector, the minimum convex
    hull of ``y`` is used unless ``use_ext=True``. Unlike ``intersect_vect``,
    the attributes of ``y`` are not transferred to the result.

    You can crop a SpatVector with a rectangle (SpatExtent or any object with
    an extent).

    Args:
        x: SpatVector.
        y: SpatVector, SpatExtent, or any object that has an extent.
        use_ext: If True, use the bounding extent of ``y`` rather than ``y``
            itself as the crop region.

    Returns:
        SpatVector cropped to the region defined by ``y``.
    """
    if isinstance(y, SpatVector) and not use_ext:
        x = x.crop_vct(y)
    else:
        if not isinstance(y, SpatExtent):
            try:
                y = y.extent() if callable(y.extent) else y.extent
            except AttributeError:
                from .extent import ext as _ext
                y = _ext(y)
        if x.type() == "points":
            from .vect import vect as _vect
            yv = _vect(y)
            x = x.crop_vct(yv)
        else:
            x = x.crop_ext(y, True)
    return messages(x, "crop")


def _mask_vect(
    x: SpatVector,
    mask: Union[SpatVector, SpatExtent, "SpatRaster"],
    inverse: bool = False,
) -> SpatVector:
    """
    Select geometries of ``x`` that intersect (or do not intersect) with ``mask``.

    Args:
        x: SpatVector.
        mask: SpatVector or SpatExtent defining the mask region.
        inverse: If True, select geometries that do *not* intersect with
            ``mask``.

    Returns:
        SpatVector with a subset of the geometries of ``x``.
    """
    if isinstance(mask, SpatExtent):
        from .vect import vect as _vect
        from .crs import crs as _crs
        mask = _vect(mask, crs=_crs(x))
    elif isinstance(mask, SpatRaster):
        from .vect import vect as _vect
        from .crs import crs as _crs
        mask = _vect(mask.extent, crs=_crs(x))
    x = x.mask(mask, inverse)
    return messages(x, "mask")


# ── Geometry modifications ────────────────────────────────────────────────────

def _buffer_vect(
    x: SpatVector,
    width: Union[float, List[float]],
    quadsegs: int = 10,
    capstyle: str = "round",
    joinstyle: str = "round",
    mitrelimit: float = float("nan"),
    singlesided: bool = False,
) -> SpatVector:
    """
    Calculate a buffer around vector geometries.

    The unit of ``width`` is metres when the CRS is longitude/latitude, and
    in the linear unit of the coordinate reference system otherwise (typically
    also metres).

    Args:
        x: SpatVector.
        width: Buffer width. A single value is applied to all geometries; a
            list of values applies a different width to each geometry.
        quadsegs: Number of line segments used to approximate a quarter circle
            (higher values produce smoother circles). Positive integer.
        capstyle: End cap style for lines. One of ``"round"``, ``"square"``,
            or ``"flat"``. Ignored for longitude/latitude CRS.
        joinstyle: Join style. One of ``"round"``, ``"mitre"``, or
            ``"bevel"``. Ignored for longitude/latitude CRS.
        mitrelimit: Upper bound on mitre joins, to prevent them from
            extending very far at acute angles. Ignored for
            longitude/latitude CRS.
        singlesided: If True, construct a buffer on only one side of each
            input line. Ignored for longitude/latitude CRS.

    Returns:
        SpatVector with buffered geometries.
    """
    if isinstance(width, (int, float)):
        w = [float(width)] * x.nrow()
    else:
        w = [float(v) for v in width]
    x = x.buffer(w, quadsegs, capstyle.lower(), joinstyle.lower(),
                         mitrelimit, singlesided)
    return messages(x, "buffer")


def _disagg_vect(x: SpatVector, segments: bool = False) -> SpatVector:
    """
    Separate multi-part geometries into single-part geometries.

    For lines or polygons, setting ``segments=True`` further breaks each
    geometry into its individual line segments.

    Args:
        x: SpatVector.
        segments: If True, (poly-)lines and polygons are disaggregated into
            individual line segments.

    Returns:
        SpatVector with single-part geometries.
    """
    x = x.disaggregate(segments)
    return messages(x, "disagg")


def _flip_vect(x: SpatVector, direction: str = "vertical") -> SpatVector:
    """
    Flip vector geometries along a vertical or horizontal axis.

    Args:
        x: SpatVector.
        direction: ``"vertical"`` to flip by rows (invert the y-axis) or
            ``"horizontal"`` to flip by columns (invert the x-axis).

    Returns:
        SpatVector.
    """
    d = direction.lower()
    if d not in ("vertical", "horizontal"):
        raise ValueError("direction must be 'vertical' or 'horizontal'")
    x = x.flip(d == "vertical")
    return messages(x, "flip")


def spin(
    x: SpatVector,
    angle: float,
    x0: Optional[float] = None,
    y0: Optional[float] = None,
) -> SpatVector:
    """
    Rotate a SpatVector around a pivot point.

    Args:
        x: SpatVector.
        angle: Rotation angle in degrees (counter-clockwise positive).
        x0: X coordinate of the pivot point. Defaults to the centre of the
            bounding extent.
        y0: Y coordinate of the pivot point. Defaults to the centre of the
            bounding extent.

    Returns:
        SpatVector.
    """
    e = x.extent().vector
    _x0 = x0 if x0 is not None else (e[0] + e[1]) / 2.0
    _y0 = y0 if y0 is not None else (e[2] + e[3]) / 2.0
    x = x.rotate(float(angle), [float(_x0)], [float(_y0)])
    return messages(x, "spin")


def hull(
    x: SpatVector,
    type: str = "convex",
    by: str = "",
    param: float = 1.0,
    allow_holes: bool = True,
    tight: bool = True,
) -> SpatVector:
    """
    Compute a hull around SpatVector geometries.

    Args:
        x: SpatVector.
        type: Hull type. One of:

            * ``"convex"``         — convex hull (default)
            * ``"rectangle"``      — minimum bounding rotated rectangle
            * ``"circle"``         — minimum bounding circle
            * ``"concave_ratio"``  — concave hull specified by edge-length ratio
            * ``"concave_length"`` — concave hull specified by maximum edge length

        by: Name of an attribute variable in ``x`` to compute a separate hull
            for each group of geometries.
        param: Concaveness parameter for ``"concave_*"`` types. For
            ``"concave_ratio"``, a value between 0 and 1 (1 = convex hull,
            0 = maximum concaveness). For ``"concave_length"``, the maximum
            edge length (larger = more convex).
        allow_holes: If True, the output polygons may contain holes. Only
            used for ``"concave_*"`` types.
        tight: If True, the hull closely follows the outer boundaries of the
            input polygons. Only used for ``"concave_length"`` with polygon
            input.

    Returns:
        SpatVector of polygons.
    """
    valid = {"convex", "rectangle", "circle", "concave_ratio", "concave_length"}
    t = type.lower()
    if t not in valid:
        raise ValueError(f"hull: type must be one of {valid}")
    x = x.hull(t, by, float(param), allow_holes, tight)
    return messages(x, "hull")


def delaunay(
    x: SpatVector,
    tolerance: float = 0.0,
    as_lines: bool = False,
    constrained: bool = False,
) -> SpatVector:
    """
    Compute Delaunay triangles for point, line, or polygon nodes.

    Args:
        x: SpatVector.
        tolerance: Snapping tolerance (≥ 0). A value of 0 disables snapping.
        as_lines: If True, return triangles as lines without the outer
            boundary.
        constrained: If True, compute a constrained Delaunay triangulation.

    Returns:
        SpatVector of polygons (or lines when ``as_lines=True``).
    """
    x = x.delaunay(tolerance, as_lines, constrained)
    return messages(x, "delaunay")


def voronoi(
    x: SpatVector,
    bnd: Optional[Any] = None,
    tolerance: float = 0.0,
    as_lines: bool = False,
) -> SpatVector:
    """
    Compute the Voronoi diagram for points or the nodes of geometries.

    Args:
        x: SpatVector. Only point coordinates are used; if ``x`` contains
            lines or polygons their nodes are used.
        bnd: SpatVector or SpatExtent defining the outer boundary of the
            diagram. If None (default), the boundary is derived from ``x``.
        tolerance: Snapping tolerance (≥ 0). A value of 0 disables snapping.
        as_lines: If True, return Voronoi edges as lines without the outer
            boundary polygon.

    Returns:
        SpatVector of polygons (or lines when ``as_lines=True``).
    """
    if x.nrow() == 0:
        raise ValueError("voronoi: input has no geometries")
    if x.type() != "points":
        x = x.asPoints(False, True)
    if bnd is None:
        bnd_v = SpatVector()
    elif isinstance(bnd, SpatExtent):
        from .vect import vect as _vect
        bnd_v = _vect(bnd)
    elif isinstance(bnd, SpatVector):
        bnd_v = bnd
    else:
        from .extent import ext as _ext
        from .vect import vect as _vect
        bnd_v = _vect(_ext(bnd))
    x = x.voronoi(bnd_v, tolerance, as_lines)
    return messages(x, "voronoi")


def elongate(x: SpatVector, length: float = 1.0, flat: bool = False) -> SpatVector:
    """
    Extend lines by a given length at each end.

    Args:
        x: SpatVector of lines.
        length: Amount to elongate each end of each line. The unit is metres
            when the CRS is longitude/latitude; otherwise the same as the
            linear unit of the CRS (typically also metres).
        flat: If True, the earth's curvature is ignored for longitude/latitude
            data, and the unit is degrees rather than metres.

    Returns:
        SpatVector with elongated lines.
    """
    x = x.elongate(float(length), flat)
    return messages(x, "elongate")


def merge_lines(x: SpatVector) -> SpatVector:
    """
    Merge line segments that share endpoints into longer lines.

    Can also be used to convert closed line rings into polygons.

    Args:
        x: SpatVector of lines.

    Returns:
        SpatVector with merged lines.
    """
    x = x.line_merge()
    return messages(x, "merge_lines")


def make_nodes(x: SpatVector) -> SpatVector:
    """
    Create nodes (split lines) at every intersection.

    Args:
        x: SpatVector of lines or polygons.

    Returns:
        SpatVector with added nodes at all line intersections.
    """
    x = x.make_nodes()
    return messages(x, "make_nodes")


def remove_dup_nodes(x: SpatVector, digits: int = -1) -> SpatVector:
    """
    Remove duplicate nodes and optionally round coordinates.

    Args:
        x: SpatVector of lines or polygons.
        digits: Number of decimal digits used in rounding. If negative
            (default), no rounding is applied.

    Returns:
        SpatVector with duplicate nodes removed.
    """
    x = x.remove_duplicate_nodes(digits)
    return messages(x, "remove_dup_nodes")


def _is_number(d: Any) -> bool:
    return isinstance(d, Real) and not isinstance(d, (bool, np.bool_)) and math.isfinite(d)


def simplify_geom(
    x: SpatVector,
    tolerance: float = 0.1,
    preserve_topology: Union[int, bool] = 3,
    make_valid_after: bool = True,
    algorithm: str = "weighted",
    fraction: Optional[float] = None,
) -> SpatVector:
    """
    Reduce the number of nodes used to represent geometries.

    By default, boundaries that are shared by geometries are simplified only
    once, so that neighboring polygons still fit together. With
    ``preserve_topology`` 0 or 1, each geometry is simplified separately. That
    can create gaps and overlaps between neighbors.

    A boundary is only shared if it has the same nodes in both polygons. If
    that is not the case, use ``clean_geom`` first.

    Args:
        x: SpatVector of lines or polygons. Points are returned unchanged.
        tolerance: Minimum distance between remaining nodes, in the units of
            the CRS (degrees for longitude/latitude). How it is used depends
            on ``algorithm`` if ``preserve_topology`` is 2 or 3.
        preserve_topology: One of:

            * ``0`` (or False) — topology is not preserved. Small polygons
              can disappear
            * ``1`` (or True) — the topology of each geometry is preserved,
              but there can be new gaps and overlaps between geometries
            * ``2`` — the topology between geometries is also preserved.
              Small polygons can disappear, and that can leave a gap
            * ``3`` — as 2, but polygons do not disappear (default). Small
              parts of a multi-part polygon still can

        make_valid_after: If True, ``make_valid`` is run on the result
            to ensure that all output polygons are valid.
        algorithm: Only used if ``preserve_topology`` is 2 or 3. One of:

            * ``"visvalingam"`` — Visvalingam-Whyatt. Repeatedly removes the
              node that forms the triangle with the smallest area with its two
              neighbors. ``tolerance`` is compared with 0.65 times the square
              root of that area
            * ``"weighted"`` — as "visvalingam", but sharp corners are removed
              sooner, which makes smoother boundaries (default)
            * ``"douglas"`` — Douglas-Peucker. ``tolerance`` is the maximum
              distance between the original and the simplified boundary. This
              is also what is used if ``preserve_topology`` is 0 or 1

        fraction: The fraction of the nodes to keep (between 0 and 1), as an
            alternative to ``tolerance``. Only for ``preserve_topology`` 2 or
            3. The end points of shared boundaries are always kept, and are
            not considered in the fraction.

    Returns:
        SpatVector with simplified geometries.
    """
    if not (isinstance(preserve_topology, (Real, np.bool_)) and preserve_topology in (0, 1, 2, 3)):
        raise ValueError("simplify_geom: preserve_topology must be 0, 1, 2, or 3")
    if x.type() == "points":
        return x
    if preserve_topology >= 2:
        valid = ("weighted", "visvalingam", "douglas")
        algorithm = str(algorithm).lower()
        if algorithm not in valid:
            raise ValueError(f"simplify_geom: algorithm must be one of {valid}")
        if fraction is None:
            if not (_is_number(tolerance) and tolerance >= 0):
                raise ValueError("simplify_geom: tolerance must be a single number that is not negative")
            fraction = -1
        else:
            if not (_is_number(fraction) and 0 <= fraction <= 1):
                raise ValueError("simplify_geom: fraction must be None or a single number between 0 and 1")
            tolerance = 0
        x = x.simplify_shared(float(tolerance), float(fraction), algorithm, bool(preserve_topology == 3))
        x = messages(x, "simplify_geom")
        # not if it is not needed, to not change shared boundaries
        if make_valid_after and not all(is_valid(x)):
            x = make_valid(x)
        return x
    if fraction is not None:
        raise ValueError("simplify_geom: fraction can only be used if preserve_topology is 2 or 3")
    x = x.simplify(tolerance, bool(preserve_topology == 1))
    x = messages(x, "simplify_geom")
    if make_valid_after:
        x = make_valid(x)
    return x


def clean_geom(
    x: SpatVector,
    snap: Optional[float] = None,
    gap: Optional[float] = None,
    overlap: str = "largest",
    outer: bool = False,
    method: str = "mapshaper",
) -> SpatVector:
    """
    Remove overlaps and small gaps between polygons.

    For polygons that should fit together, such as administrative areas or
    parcels, but that have boundaries that do not match exactly. Nodes that
    are nearly the same are snapped together, areas covered by more than one
    polygon are given to one of them, and narrow gaps between polygons are
    filled. In the result, neighboring polygons have the same nodes along
    their shared boundary.

    Overlaps are always removed; do not use this method for polygons that are
    supposed to overlap, such as species ranges. Holes in a single polygon are
    also filled if they are narrower than ``gap``. Invalid polygons are first
    made valid. There is a warning if a geometry is removed because nothing is
    left of it. z coordinates are not kept.

    Args:
        x: SpatVector of polygons.
        snap: Nodes that are within this distance of each other are snapped
            together. In the units of the CRS (degrees for
            longitude/latitude). If None, only differences that are due to the
            limited precision of the numbers are removed. That is also what
            happens with zero, except that there is no snapping at all with
            ``method="geos"``.
        gap: Gaps that are narrower than this are filled. In m if the CRS is
            longitude/latitude, and in the units of the CRS otherwise. If
            None, the width is estimated from the length of the line segments.
            Use zero to keep all gaps.
        overlap: Which polygon gets an area that is covered by more than one
            polygon? ``"largest"`` or ``"smallest"`` (by the area of the
            entire geometry), ``"first"`` or ``"last"`` (by the order in
            ``x``), or ``"border"`` (the longest shared boundary). "last" is
            only available with ``method="mapshaper"``, and "border" only with
            ``method="geos"``.
        outer: If True, narrow cracks that are open to the outside of the
            polygons are also closed. This only works for cracks with several
            nodes along both sides; you can add nodes with ``densify``.
            Ignored if ``method="geos"``.
        method: ``"mapshaper"`` or ``"geos"``. "geos" needs GEOS 3.14 or
            higher, see ``spat.lib_version``. The two methods measure the
            width of a gap in a different way, so they may not fill the same
            gaps.

    Returns:
        SpatVector of polygons.
    """
    def get_dist(d: Any, name: str) -> float:
        if d is None:
            return -1.0
        if not (_is_number(d) and d >= 0):
            raise ValueError(f"clean_geom: {name} must be None or a single number that is not negative")
        return float(d)

    methods = ("mapshaper", "geos")
    method = str(method).lower()
    if method not in methods:
        raise ValueError(f"clean_geom: method must be one of {methods}")
    overlaps = ("largest", "smallest", "first", "last", "border")
    overlap = str(overlap).lower()
    if overlap not in overlaps:
        raise ValueError(f"clean_geom: overlap must be one of {overlaps}")
    snap = get_dist(snap, "snap")
    gap = get_dist(gap, "gap")
    if outer and method == "geos":
        warnings.warn("[clean_geom] outer is ignored with method='geos'", stacklevel=3)
    x = x.clean(snap, gap, overlap, bool(outer), method)
    return messages(x, "clean_geom")


def thin_nodes(
    x: SpatVector,
    threshold: float = 1e-6,
    make_valid_after: bool = True,
    unit: str = "m",
) -> SpatVector:
    """
    Thin geometries by removing nodes that are closer than a threshold.

    Args:
        x: SpatVector of lines or polygons.
        threshold: Minimum distance between nodes. Nodes closer than this
            value are removed.
        make_valid_after: If True, ``make_valid`` is run on the result
            to ensure validity.
        unit: Unit of *threshold* for lon/lat data; ``"m"`` or ``"km"``.

    Returns:
        SpatVector with thinned geometries.
    """
    if unit not in ("m", "km"):
        raise ValueError("thin_nodes: unit must be 'm' or 'km'")
    x = x.thin_nodes(float(threshold), unit)
    x = messages(x, "thin_nodes")
    if make_valid_after:
        x = make_valid(x)
    return x


def thin(
    x: SpatVector,
    d: float,
    unit: str = "m",
) -> SpatVector:
    """
    Subset geometries so that all remaining geometries are at least *d* apart.

    Greedy spatial thinning: the first geometry is always kept, and subsequent
    geometries are only kept if they are at least *d* away from every
    previously kept geometry.

    Args:
        x: SpatVector (points, lines, or polygons).
        d: Minimum distance between geometries (in the unit specified by
            *unit*).
        unit: ``"m"`` (meter, default) or ``"km"`` (kilometer).

    Returns:
        SpatVector with the thinned subset of geometries (with attributes).
    """
    opt = SpatOptions()
    x = x.thin_geoms(d, unit, opt)
    return messages(x, "thin")


def shared_paths(
    x: SpatVector,
    y: Optional[SpatVector] = None,
) -> SpatVector:
    """
    Find the shared paths between line or polygon geometries.

    Args:
        x: SpatVector of lines or polygons.
        y: Second SpatVector to compare against. If None (default), shared
            paths are found among the geometries within ``x`` itself.

    Returns:
        SpatVector of lines with attributes ``id1`` and ``id2``, the 0-based
        indices of the input geometries that share each path.
    """
    if y is None:
        x = x.shared_paths(True)
    else:
        x = x.shared_paths2(y, True)
    x = messages(x, "shared_paths")
    if x.nrow() > 1:
        # consistent order, as in R
        from ._helpers import _get_spat_df
        d = _get_spat_df(x.df)
        order = d.sort_values(["id1", "id2"], kind="stable").index
        x = messages(x.subset_rows([int(i) for i in order]), "shared_paths")
    if x.nrow() > 0:
        from ._helpers import _get_spat_df
        from .values import _set_vect_values
        d = _get_spat_df(x.df)
        d[["id1", "id2"]] -= 1  # 1-based in C++
        x = _set_vect_values(x, d)
    return x


def snap(
    x: SpatVector,
    y: Optional[SpatVector] = None,
    tolerance: float = 0.0,
) -> SpatVector:
    """
    Snap the vertices of ``x`` to those of ``y`` (or to each other) within
    a distance tolerance.

    This makes nearby boundaries of geometries identical, resolving
    near-coincident edges.

    Args:
        x: SpatVector of lines or polygons.
        y: Target SpatVector to snap towards. If None (default), ``x`` is
            snapped to its own geometries.
        tolerance: Snapping tolerance — the maximum distance between vertices
            that will be snapped together.

    Returns:
        SpatVector with snapped vertices.
    """
    if y is None:
        x = x.snap(tolerance)
    else:
        x = x.snapto(y, tolerance)
    return messages(x, "snap")


def gaps(x: SpatVector) -> SpatVector:
    """
    Find the gaps (holes) between polygons.

    Args:
        x: SpatVector of polygons.

    Returns:
        SpatVector of polygons representing the gaps between the input
        polygons.
    """
    x = x.gaps()
    return messages(x, "gaps")


def width(x: SpatVector, as_lines: bool = False) -> Any:
    """
    Compute the minimum diameter of each geometry.

    The minimum diameter is the width of the smallest band (strip defined by
    two parallel lines) that fully contains the geometry. This can be thought
    of as the smallest hole that the geometry can pass through with a single
    rotation.

    Args:
        x: SpatVector of lines or polygons.
        as_lines: If True, return the lines that define the minimum diameter
            as a SpatVector. If False (default), return numeric widths.

    Returns:
        Numeric values (one per geometry), or SpatVector of lines when
        ``as_lines=True``.
    """
    x = x.width()
    x = messages(x, "width")
    if as_lines:
        return x
    from .spatvec import perim
    return perim(x)


def clearance(x: SpatVector, as_lines: bool = False) -> Any:
    """
    Compute the minimum clearance of each geometry.

    The minimum clearance is the smallest amount by which a vertex could be
    moved to produce an invalid polygon, a non-simple linestring, or a
    multipoint with repeated points. If the minimum clearance cannot be
    defined (e.g. for a single point), NA is returned.

    Args:
        x: SpatVector of lines or polygons.
        as_lines: If True, return the lines that define the clearance as a
            SpatVector. If False (default), return numeric clearance values.

    Returns:
        Numeric values (one per geometry), or SpatVector of lines when
        ``as_lines=True``.
    """
    x = x.clearance()
    x = messages(x, "clearance")
    if as_lines:
        return x
    from .spatvec import perim
    return perim(x)


def force_ccw(x: SpatVector) -> SpatVector:
    """
    Force the outer rings of polygons to follow counter-clockwise winding order.

    Args:
        x: SpatVector of polygons.

    Returns:
        SpatVector with counter-clockwise polygon rings.
    """
    x = x.deepcopy()
    x.make_CCW()
    return messages(x, "force_ccw")


# ── Centroids ─────────────────────────────────────────────────────────────────

def centroids(
    x: SpatVector,
    inside: bool = False,
    correct: bool = False,
    geoms: bool = True,
    lonlat: bool = False,
    data_frame: bool = False,
) -> Any:
    """
    Geometric centroids of features (R ``terra::centroids``).

    Args:
        x: SpatVector (any geometry type).
        inside: If True, return a location that is guaranteed to be on the
            geometry (inside polygons). If False (default), return the
            centroid, which can be outside of a polygon.
        correct: Only change the location of centroids that are not on the
            geometry. They are moved to the nearest location on it; or, if
            *inside* is True, to a location inside the polygon.
        geoms: If False, return a single centroid for all geometries combined.
        lonlat: Return longitude/latitude coordinates.
        data_frame: Return a DataFrame with the coordinates.

    Returns:
        SpatVector of points, one per input feature, carrying the same
        attributes; or a pandas.DataFrame.
    """
    if not geoms:
        x = messages(x.aggregate_nofield(False), "centroids")
    if correct:
        out = x.corrected_centroid(True, bool(inside))
    elif inside:
        out = x.point_on_surface(True)
    else:
        out = x.centroid(True)
    out = messages(out, "centroids")
    if lonlat:
        crs = out.get_crs("wkt")
        if not crs:
            import warnings
            warnings.warn("[centroids] the crs is not known; centroids are not transformed",
                          stacklevel=2)
        elif not out.isLonLat():
            from .generics import _project_vector
            out = _project_vector(out, "EPSG:4326")
    if data_frame:
        import pandas as pd
        xy = out.coordinates()
        return pd.DataFrame({"x": xy[0], "y": xy[1]})
    return out


# ── Predicates ────────────────────────────────────────────────────────────────

def is_empty(x: SpatVector) -> bool:
    """
    Test whether a SpatVector contains no geometries.

    Args:
        x: SpatVector.

    Returns:
        True if ``x`` has no geometries, False otherwise.
    """
    return x.nrow() == 0
