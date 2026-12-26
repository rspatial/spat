"""SpatExtent"""
from __future__ import annotations

from typing import Any

from ._core import (
    arith as _arith,
    coerce as _coerce,
    generics as _generics,
    math as _math,
    relate as _relate,
    sample as _sample,
    tessellate as _tessellate,
    window as _window,
)
from ._core.extent import ext as _ext, intersect_ext
from ._terra import SpatExtent as _CppExtent
from ._methods import maps as _maps
from ._wrap import SpatObject, method, plain, prop, public, unwrap, wrap


def _binop(fn):
    def op(self, other):
        return wrap(fn(self._ptr, unwrap(other)))
    return op


def _compare(oper: str):
    def op(self, other):
        if not isinstance(other, SpatExtent):
            return NotImplemented
        return _arith._ext_compare(self._ptr, other._ptr, oper)
    return op


@public(_CppExtent)
class SpatExtent(SpatObject):
    """
    A bounding box: ``xmin, xmax, ymin, ymax``. Use :func:`tappa.ext` to create one.

    Operators: ``e + 1`` and ``e - 1`` expand and shrink the extent, ``e * 2`` and
    ``e / 2`` scale it from its center, and ``e % 1`` aligns it to a resolution.
    With another extent ``+`` is the union and ``*`` is the intersection.
    """

    __slots__ = ()

    def __init__(self, *args: Any, xy: bool = False) -> None:
        self._ptr = _ext(*(unwrap(a) for a in args), xy=xy)

    vector = prop(lambda x: list(x.vector), doc="``[xmin, xmax, ymin, ymax]``")
    xmin = prop(lambda x: x.vector[0], doc="Smallest x coordinate.")
    xmax = prop(lambda x: x.vector[1], doc="Largest x coordinate.")
    ymin = prop(lambda x: x.vector[2], doc="Smallest y coordinate.")
    ymax = prop(lambda x: x.vector[3], doc="Largest y coordinate.")
    is_valid = prop(lambda x: bool(x.valid), doc="Is this a valid extent?")
    is_empty = prop(lambda x: not x.valid_notempty, doc="Is the extent invalid, or without an area?")

    def __iter__(self):
        return iter(self.vector)

    def __len__(self) -> int:
        return 4

    def __getitem__(self, i):
        return self.vector[i]

    def __bool__(self) -> bool:
        return True

    align = method(_generics.ext_align)
    extend = method(_window.extend)
    shift = method(_generics.shift)
    round = method(_math.round_ext)
    floor = method(_math.floor_ext)
    ceiling = method(_math.ceiling_ext)
    intersect = method(intersect_ext)

    def union(self, y: "SpatExtent") -> "SpatExtent":
        """Return the extent that includes both extents."""
        return self + y

    def project(self, from_: str, to: str) -> "SpatExtent":
        """
        The extent in another coordinate reference system.

        Parameters
        ----------
        from_, to : str
            The coordinate reference system of the extent, and that of the output.

        Returns
        -------
        SpatExtent
        """
        import tappa as pt
        return pt.vect(self, crs=from_).densify(10000).project(to).extent

    as_polygons = method(_coerce.as_polygons)
    as_lines = method(_coerce.as_lines)
    as_points = method(_coerce.as_points)
    as_matrix = method(_coerce.as_matrix)
    is_related = method(_relate.is_related)
    relate = method(_relate.relate)
    plot = plain(_maps.plot_extent)
    spat_sample = method(_sample.spat_sample)
    tessellate = method(_tessellate.tessellate)

    __add__ = _binop(_arith._ext_add)
    __radd__ = _binop(_arith._ext_add)
    __sub__ = _binop(_arith._ext_sub)
    __mul__ = _binop(_arith._ext_mul)
    __rmul__ = _binop(_arith._ext_mul)
    __truediv__ = _binop(_arith._ext_div)
    __mod__ = _binop(_arith._ext_mod)
    __eq__ = _compare("==")
    __ne__ = _compare("!=")
    __lt__ = _compare("<")
    __le__ = _compare("<=")
    __gt__ = _compare(">")
    __ge__ = _compare(">=")
    __hash__ = None  # type: ignore[assignment]
