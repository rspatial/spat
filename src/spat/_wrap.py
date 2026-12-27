"""
The link between the public classes and the implementation.

A public object (``SpatRaster``, ``SpatVector``, ...) holds a C++ object in
``._ptr``. The functions in ``spat._core`` take and return C++ objects. The
helpers in this module turn such a function into a method, a property, or a
public function:

* arguments that are public objects are replaced by their C++ object
  (also inside lists, tuples and dicts);
* C++ objects in the result are wrapped in the matching public class.
"""
from __future__ import annotations

import functools
import inspect
import os
import re
import textwrap
from typing import Any, Callable, Dict, Iterable, List, Optional, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# C++ class (or _core class) -> public class
_PUBLIC: Dict[type, type] = {}


class SpatObject:
    """Base class for objects that hold a C++ object in ``_ptr``."""

    __slots__ = ("_ptr", "__weakref__")

    # do not let numpy handle ``array + x``; it should use x.__radd__
    __array_ufunc__ = None

    _ptr: Any

    @classmethod
    def _from_ptr(cls, ptr: Any) -> "SpatObject":
        out = cls.__new__(cls)
        out._ptr = ptr
        return out

    def copy(self):
        """Return a (deep) copy."""
        return self._from_ptr(self._ptr.deepcopy())

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy()

    def __reduce__(self):
        """
        Support for pickle. The cell values of a raster are included if they are
        in memory. If they are in a file, only the (absolute) file name is
        included; use ``r.to_memory()`` first if the file may not be available
        where the object is used.
        """
        ptr = getattr(self._ptr, "_ptr", self._ptr)
        return _restore, (type(self), type(ptr).__name__, ptr._save(_absolute(ptr)))

    def __repr__(self) -> str:
        return self._ptr.show().rstrip("\n")


def _filenames(ptr: Any) -> List[str]:
    for name in ("source", "filenames"):
        f = getattr(ptr, name, None)
        if f is not None:
            f = f() if callable(f) else f
            return [f] if isinstance(f, str) else list(f)
    if hasattr(ptr, "v"):  # SpatVectorProxy
        return _filenames(ptr.v)
    if hasattr(ptr, "x"):  # SpatRasterCollection
        return [f for r in ptr.x for f in r.filenames()]
    return []


def _absolute(ptr: Any) -> Dict[str, str]:
    """
    Absolute names for files with a relative name; another process can have
    another working directory.
    """
    out = {}
    for f in set(_filenames(ptr)):
        # the file name can be a part of the name: NETCDF:"file.nc":variable
        m = re.search('"([^"]+)"', f)
        path = m.group(1) if m else f
        if path and not os.path.isabs(path) and os.path.exists(path):
            out[f] = f.replace(path, os.path.abspath(path), 1)
    return out


def _restore(cls: type, name: str, data: bytes) -> "SpatObject":
    """Create an object from the data in a pickle."""
    from . import _terra
    ptr = getattr(_terra, name)._load(data)
    if type(ptr) not in _PUBLIC:
        # the class in _core that holds this C++ object
        ptr = next(k for k, v in _PUBLIC.items() if issubclass(cls, v))(ptr)
    return cls._from_ptr(ptr)


def public(raw: type) -> Callable[[type], type]:
    """Class decorator: this is the public class for *raw* objects."""
    def register(cls: type) -> type:
        _PUBLIC[raw] = cls
        _finish(cls)
        return cls
    return register


def unwrap(x: Any) -> Any:
    """Replace public objects by the C++ object that they hold; and paths by strings."""
    if isinstance(x, SpatObject):
        return x._ptr
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    if type(x) in (list, tuple) and any(
        isinstance(i, (SpatObject, list, tuple, os.PathLike)) for i in x
    ):
        return type(x)(unwrap(i) for i in x)
    if type(x) is dict and any(isinstance(i, SpatObject) for i in x.values()):
        return {k: unwrap(v) for k, v in x.items()}
    return x


def _paths(args: tuple, kwargs: dict) -> tuple:
    """Replace paths by strings"""
    def path(x):
        return os.fspath(x) if isinstance(x, os.PathLike) else x
    return tuple(path(a) for a in args), {k: path(v) for k, v in kwargs.items()}


def wrap(x: Any) -> Any:
    """Put C++ objects in their public class."""
    cls = _PUBLIC.get(type(x))
    if cls is not None:
        return cls._from_ptr(x)
    if type(x) in (list, tuple) and any(type(i) in _PUBLIC for i in x):
        return type(x)(wrap(i) for i in x)
    return x


class Callback:
    """
    A user function that gets and returns public objects, for use by code that
    calls it with C++ objects. (A class, such that it can be pickled.)
    """

    def __init__(self, fun: Callable) -> None:
        self.fun = fun
        self.__name__ = getattr(fun, "__name__", "")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return unwrap(self.fun(*(wrap(a) for a in args), **kwargs))


def _args(args, kwargs, callback: Iterable[str], names) -> tuple:
    args = [unwrap(a) for a in args]
    kwargs = {k: unwrap(v) for k, v in kwargs.items()}
    for cb in callback:
        if callable(kwargs.get(cb)):
            kwargs[cb] = Callback(kwargs[cb])
        elif cb in names:
            i = names.index(cb)
            if i < len(args) and callable(args[i]):
                args[i] = Callback(args[i])
    return args, kwargs


# functions with argument "filename" that do not write a raster file
_NO_WOPT = {"extract", "describe", "vector_layers", "vrt", "_write_vector", "write_vector",
            "write_cdf", "write_cdf_sds"}

_WOPT_DOC = (
    "Options for writing *filename*, for example "
    "``{\"datatype\": \"INT2S\", \"gdal\": [\"COMPRESS=DEFLATE\"]}``. You can set "
    "\"datatype\", \"filetype\", \"gdal\" (creation options), \"names\" (of the layers), "
    "\"NAflag\", \"scale\", \"offset\", \"metadata\" and \"statistics\"; and also the options for "
    "computing in :func:`spat.options`, such as \"memfrac\".")


def _has_wopt(fn: Callable) -> bool:
    return fn.__name__ not in _NO_WOPT and "filename" in inspect.signature(fn).parameters


def _add_wopt(m: Callable, fn: Callable) -> Callable:
    """Add argument *wopt* (options for writing files) to a method, if it has *filename*"""
    if not _has_wopt(fn):
        return m
    from ._core._helpers import WOPT, _same_file, set_options
    from ._terra import SpatOptions
    sig = inspect.signature(fn)
    default = sig.parameters["filename"].default
    default = default if isinstance(default, str) else ""

    @functools.wraps(m)
    def w(self, *args, wopt=None, **kwargs):
        if wopt is not None and not isinstance(wopt, dict):
            raise TypeError("wopt must be a dict")
        args, kwargs = _paths(args, kwargs)
        if not wopt and len(args) + len(kwargs) == 0:
            return m(self)
        pars = sig.bind_partial(self, *args, **kwargs).arguments
        filename = pars.get("filename", default) or ""
        if not wopt and not filename:
            return m(self, *args, **kwargs)
        outer = WOPT.get()
        if not wopt and outer is not None and _same_file(filename, outer["filename"]):
            # called by another method, for the same file
            return m(self, *args, **kwargs)
        wopt = wopt or {}
        set_options(SpatOptions(), wopt)  # check them
        exists = bool(filename) and os.path.exists(filename)
        token = WOPT.set({"filename": filename, "options": wopt})
        try:
            out = m(self, *args, **kwargs)
            if filename and hasattr(out, "nlyr") and hasattr(out, "write"):
                # some methods, such as "shift", do not write the file
                if not any(_same_file(i, filename) for i in out.sources) and \
                        (exists or not os.path.exists(filename)):
                    overwrite = pars.get("overwrite", pars.get("kw", {}).get("overwrite", False))
                    out = out.write(filename, overwrite=bool(overwrite or wopt.get("overwrite")))
        finally:
            WOPT.reset(token)
        names = wopt.get("names")
        if names is not None and hasattr(out, "nlyr") and hasattr(out, "names"):
            names = [names] if isinstance(names, str) else [str(i) for i in names]
            if list(out.names) != names:
                out = out.copy() if out is self else out
                out.names = names
                if filename:
                    out.update(names=True)
        return out

    w._wopt = True  # type: ignore[attr-defined]
    w.__doc__ = _wopt_doc(m.__doc__)
    return w


def _wopt_doc(doc: Optional[str]) -> Optional[str]:
    """Describe *wopt* at the end of the list of parameters."""
    if not doc:
        return doc
    doc = inspect.cleandoc(doc)
    text = textwrap.fill(_WOPT_DOC, 76, break_long_words=False, break_on_hyphens=False)
    m = re.search(r"^Parameters\n-+$", doc, flags=re.M)
    if m is not None:
        new = "wopt : dict, optional\n" + textwrap.indent(text, "    ")
        end = re.search(r"\n\n(?=[A-Z]\w+\n-+\n)", doc[m.start():])
        i = len(doc) if end is None else m.start() + end.start()
        return doc[:i].rstrip() + "\n" + new + "\n" + doc[i:]
    m = re.search(r"^Args:$", doc, flags=re.M)
    if m is not None:
        new = textwrap.indent("wopt: " + text.replace("\n", "\n    "), "    ")
        start = m.end()
        end = re.search(r"\n\n(?=\S)", doc[start:])
        i = len(doc) if end is None else start + end.start()
        return doc[:i].rstrip() + "\n" + new + "\n" + doc[i:]
    return doc.rstrip() + "\n\nParameters\n----------\nwopt : dict, optional\n" + \
        textwrap.indent(text, "    ")


def method(fn: F, *, callback: Iterable[str] = ()) -> F:
    """
    Make a method from a _core function that has the object as first argument.
    *callback* has the names of arguments with user functions that should get
    public objects.
    """
    names = list(inspect.signature(fn).parameters)[1:]

    @functools.wraps(fn)
    def m(self, *args, **kwargs):
        args, kwargs = _args(args, kwargs, callback, names)
        out = fn(self._ptr, *args, **kwargs)
        if out is self._ptr:
            return self
        return wrap(out)

    m.__doc__ = _method_doc(fn)
    m = _add_wopt(m, fn)
    m._core = fn  # type: ignore[attr-defined]
    return m  # type: ignore[return-value]


def plain(fn: F) -> F:
    """
    Make a method from a function in ``spat._methods``. These use public
    objects, so that there is nothing to replace.
    """
    @functools.wraps(fn)
    def m(self, *args, **kwargs):
        args, kwargs = _paths(args, kwargs)
        return fn(self, *args, **kwargs)

    m = _add_wopt(m, fn)
    m._core = fn  # type: ignore[attr-defined]
    return m  # type: ignore[return-value]


def function(fn: F, name: Optional[str] = None) -> F:
    """Make a public function from a _core function."""
    names = list(inspect.signature(fn).parameters)

    @functools.wraps(fn)
    def f(*args, **kwargs):
        args, kwargs = _args(args, kwargs, (), names)
        return wrap(fn(*args, **kwargs))

    f.__module__ = "spat"
    f.__name__ = f.__qualname__ = name or fn.__name__
    return f  # type: ignore[return-value]


def prop(get: Callable, set: Optional[Callable] = None, doc: Optional[str] = None) -> property:
    """
    Make a property from a _core function (or another function of the C++
    object). *set(ptr, value)* changes the C++ object, or returns a new one.
    """
    def getter(self):
        return wrap(get(self._ptr))

    def setter(self, value):
        out = set(self._ptr, unwrap(value))
        if type(out) is type(self._ptr):
            self._ptr = out

    return property(getter, setter if set is not None else None, doc=doc or _method_doc(get))


def _method_doc(fn: Callable) -> Optional[str]:
    """The docstring of *fn* without the description of the first argument."""
    doc = inspect.getdoc(fn)
    if not doc:
        return doc
    first = next(iter(inspect.signature(fn).parameters), None) if callable(fn) else None
    if first is None:
        return doc
    first = re.escape(first)
    # numpy style
    doc = re.sub(rf"^{first} :.*\n(?:(?:    .*)?\n(?=    |\n    ))*(?:    .*(?:\n|$))*", "", doc, count=1, flags=re.M)
    # google style
    doc = re.sub(rf"^    {first}:.*(?:\n|$)(?:        .*(?:\n|$))*", "", doc, count=1, flags=re.M)
    # sections that are now empty
    doc = re.sub(r"^Parameters\n-+\n(?=\s*(?:\n|\Z))", "", doc, flags=re.M)
    doc = re.sub(r"^Args:\n(?=\s*(?:\n|\Z))", "", doc, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", doc).strip()


def _finish(cls: type) -> None:
    """Give methods made with :func:`method` their own name and signature."""
    for name, m in list(vars(cls).items()):
        fn = getattr(m, "_core", None)
        if fn is None:
            continue
        m.__name__ = name
        m.__qualname__ = f"{cls.__name__}.{name}"
        m.__module__ = cls.__module__
        pars = list(inspect.signature(fn).parameters.values())
        pars[0] = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
        # a positional-only first argument requires no other changes
        pars[0] = pars[0].replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
        if getattr(m, "_wopt", False):
            i = len(pars) - (pars[-1].kind == inspect.Parameter.VAR_KEYWORD)
            pars.insert(i, inspect.Parameter(
                "wopt", inspect.Parameter.KEYWORD_ONLY, default=None, annotation="Optional[dict]"))
        m.__signature__ = inspect.Signature(
            pars, return_annotation=inspect.signature(fn).return_annotation)
