"""Metadata of rasters: tags, units, depth, geolocation, files"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .. import _terra
from .._wrap import wrap
from ._util import layer_numbers, messages


# ── properties (these get a C++ object) ─────────────────────────────────────

def _get_units(x: Any) -> List[str]:
    return list(x.getUnit())


def _set_units(x: Any, value: Any) -> Any:
    y = x.deepcopy()
    if value is None:
        value = ""
    v = [value] if isinstance(value, str) else ["" if i is None else str(i) for i in value]
    if len(v) == 1:
        v = v * y.nlyr()
    if not y.setUnit(v):
        raise ValueError("units: the number of values must be one, or the number of layers")
    return messages(y, "units")


def _get_depth(x: Any) -> Optional[np.ndarray]:
    return np.array(x.getDepth(), dtype=float) if x.hasDepth else None


def _set_depth(x: Any, value: Any) -> Any:
    y = x.deepcopy()
    v = [] if value is None else [float(i) for i in np.atleast_1d(value)]
    if np.isnan(v).any():
        raise ValueError("depth: missing values are not allowed")
    if not y.setDepth(v):
        raise ValueError("depth: there must be one value for each layer")
    return messages(y, "depth")


def _set_depth_name(x: Any, value: str) -> Any:
    y = x.deepcopy()
    y.setDepthName(str(value))
    return messages(y, "depth_name")


def _set_depth_unit(x: Any, value: str) -> Any:
    y = x.deepcopy()
    y.setDepthUnit(str(value))
    return messages(y, "depth_unit")


def _linear_units(x: Any) -> float:
    return float(_terra.linear_units(x.get_crs("wkt")))


# ── tags ────────────────────────────────────────────────────────────────────

def meta(self, layers: bool = False) -> List["pd.DataFrame"]:
    """
    Get the metadata stored in the files.

    Parameters
    ----------
    layers : bool
        Get the metadata of each layer (``True``) or of each data source.

    Returns
    -------
    list of pandas.DataFrame, with columns "name" and "value"
    """
    out = []
    for i in self._ptr.getMetadata(bool(layers)):
        out.append(pd.DataFrame([(list(j.split("=", 1)) + [""])[:2] for j in i],
                                columns=["name", "value"]))
    return out


def metags(self, layer: Union[None, int, str, Sequence] = None, name: Optional[str] = None
           ) -> "pd.DataFrame":
    """
    Get the metadata tags of the raster, or of its layers.

    Parameters
    ----------
    layer : int, str, or list, optional
        Get the tags of these layers (0-based numbers, or names).
    name : str, optional
        Get only the tag with this name.

    Returns
    -------
    pandas.DataFrame
        With columns "name", "value" and "domain"; or "layer", "name" and
        "value" if *layer* is used.
    """
    if layer is not None:
        v = np.array(self._ptr.getLyrTags(layer_numbers(self, layer)), dtype=object).reshape(-1, 3)
        out = pd.DataFrame(v, columns=["layer", "name", "value"])
        out["layer"] = out["layer"].astype(int)
    else:
        v = list(self._ptr.getTags())
        if len(v) < 3:
            v = [[], [], []]
        out = pd.DataFrame({"name": v[1], "value": v[2], "domain": v[0]})
    if name is not None:
        out = out[out["name"] == name].reset_index(drop=True)
    return out


def _parse_tags(value: Any, domain: str) -> List[List[str]]:
    """list of (domain, name, value)"""
    if isinstance(value, pd.DataFrame):
        d = value["domain"] if "domain" in value.columns else [domain] * len(value)
        return [[str(i), str(j), str(k)] for i, j, k in zip(d, value["name"], value["value"])]
    if isinstance(value, dict):
        return [[domain, str(k), "" if v is None else str(v)] for k, v in value.items()]
    out = []
    for i in [value] if isinstance(value, str) else value:
        nm, _, v = str(i).partition("=")
        dm, sep, nm2 = nm.partition(":")
        out.append([dm, nm2, v] if sep else [domain, nm, v])
    return out


def set_metags(self, value: Any, layer: Union[None, int, str, Sequence] = None, domain: str = ""
               ) -> Any:
    """
    Return a copy with metadata tags added. Tags are saved when the raster is
    written to a file with a format that supports this, such as GTiff.

    Parameters
    ----------
    value : dict, str, list of str, pandas.DataFrame, or None
        The names and values of the tags, for example ``{"author": "me"}`` or
        ``"author=me"``. A tag with an empty value is removed. Use ``None`` to
        remove all tags.
    layer : int, str, or list, optional
        Set the tags of these layers, instead of those of the raster.
    domain : str
        The domain of the tags.

    Returns
    -------
    SpatRaster
    """
    if value is None:
        value = metags(self, layer)
        value["value"] = ""
        if layer is not None:
            x = self
            for i, d in value.groupby("layer"):
                x = set_metags(x, d, layer=int(i))
            return x
    x = self._ptr.deepcopy()
    tags = _parse_tags(value, domain)
    if tags:
        if layer is None:
            for d, n, v in tags:
                x.addTag(n, v, d)
        else:
            for i in layer_numbers(self, layer):
                x.addLyrTags([i] * len(tags), [t[1] for t in tags], [t[2] for t in tags])
    return wrap(messages(x, "set_metags"))


# ── files ───────────────────────────────────────────────────────────────────

def _file_blocksize(x: Any) -> np.ndarray:
    return np.array(x.getFileBlocksize(), dtype=int).reshape(-1, 2, order="F")


def _has_geoloc(x: Any) -> List[bool]:
    return [bool(i) for i in x.has_geoloc()]


def geoloc(self) -> "pd.DataFrame":
    """
    Information about geolocation arrays and ground control points for each
    data source. See :meth:`rectify` to use these.

    Returns
    -------
    pandas.DataFrame
    """
    x = self._ptr
    return pd.DataFrame({
        "geolocation": list(x.has_geoloc()), "gcps": list(x.has_gcps()),
        "srs": list(x.geoloc_srs()), "x": list(x.geoloc_x()), "y": list(x.geoloc_y())})


def source_info(self) -> "pd.DataFrame":
    """
    The data source and band number of each layer.

    Returns
    -------
    pandas.DataFrame
        With columns "sid" (the 0-based number of the source), "source",
        "band" (counting from 1, as in the file; 0 if the values are in
        memory), and "nlyr" (the number of layers of the source).
    """
    n = [int(i) for i in self._ptr.nlyrBySource()]
    sid = np.repeat(np.arange(len(n)), n)
    src = self.sources
    mem = [src[i] == "" for i in sid]
    band = [0 if m else int(b) + 1 for m, b in zip(mem, self._ptr.getBands())]
    return pd.DataFrame({"sid": sid, "source": [src[i] for i in sid], "band": band,
                         "nlyr": [n[i] for i in sid]})


def describe(self, source: int = 0) -> Optional[List[str]]:
    """
    Describe the file of a data source with GDAL ("gdalinfo").

    Parameters
    ----------
    source : int
        The (0-based) number of the data source.

    Returns
    -------
    list of str, or None if the values are in memory
    """
    from . import library
    src = self.sources
    if not 0 <= source < len(src):
        raise IndexError(f"[describe] source must be between 0 and {len(src) - 1}")
    return library.describe(src[source]) if src[source] else None
