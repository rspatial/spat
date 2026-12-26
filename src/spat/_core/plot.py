"""
Plotting for SpatRaster objects.

Provides ``plot`` (single or multi-layer raster) and ``plot_rgb``
(composite colour image) using **matplotlib** as the rendering backend.

Quick start::

    import terra as spat
    import matplotlib.pyplot as plt

    r = spat.rast("elevation.tif")
    r.plot()
    plt.show()
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .._terra import SpatOptions, SpatRaster, SpatVector

# ── Default palette ──────────────────────────────────────────────────────────

def _default_palette(n: int = 100) -> List[str]:
    """
    Return the default spat colour ramp.

    Mirrors R ``terra``'s ``.default.pal()`` — ``map.pal("viridis", 100)`` —
    so plots match what users see in the R package out of the box.
    Viridis is also colour-blind friendly and prints well in greyscale,
    and (importantly here) does not start at white, so the lowest interval
    of an interval plot is clearly visible against a white page.

    Args:
        n: Number of colours.

    Returns:
        List of hex colour strings.
    """
    import matplotlib as mpl
    import matplotlib.colors as mc
    cmap = mpl.colormaps["viridis"].resampled(n)
    return [mc.to_hex(cmap(i)) for i in range(n)]


# ── Value extraction ──────────────────────────────────────────────────────────

def _get_layer_array(r: SpatRaster, lyr: int) -> np.ndarray:
    """
    Read one layer (0-based index) as a 2-D float64 array (rows × cols).

    NA / Inf values become ``np.nan``.
    """
    opt = SpatOptions()
    flat = r.getValues(lyr, opt)
    arr = np.array(flat, dtype=np.float64).reshape(r.nrow(), r.ncol())
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _downsample_array(arr: np.ndarray, max_cells: int) -> np.ndarray:
    """
    Thin a 2-D array by a uniform stride so that ncell ≤ max_cells.

    Args:
        arr: 2-D numpy array (nrow × ncol).
        max_cells: Target maximum number of cells.

    Returns:
        Thinned array.
    """
    nr, nc = arr.shape
    total = nr * nc
    if total <= max_cells:
        return arr
    factor = math.ceil(math.sqrt(total / max_cells))
    return arr[::factor, ::factor]


# ── Colour helpers ────────────────────────────────────────────────────────────

def _auto_digits(value_range: float) -> int:
    """Return appropriate decimal digit count for a legend given *value_range*."""
    if value_range == 0 or not math.isfinite(value_range):
        return 0
    return max(0, -math.floor(math.log10(value_range / 10)))


# ── Continuous pipeline ───────────────────────────────────────────────────────

def _continuous_image(
    arr: np.ndarray,
    palette: List[str],
    range_vals: Optional[Tuple[Optional[float], Optional[float]]] = None,
    fill_range: bool = False,
) -> Tuple[np.ndarray, Tuple[float, float], int]:
    """
    Map a continuous 2-D array to an RGBA image using *palette*.

    Args:
        arr: 2-D float array (rows × cols), NaN for no-data.
        palette: Ordered list of hex colour strings.
        range_vals: ``(vmin, vmax)`` clipping range.  ``None`` elements are
            filled from the data.
        fill_range: If True, clamp out-of-range values to the range endpoints
            rather than masking them.

    Returns:
        ``(rgba_image, (vmin, vmax), n_digits)`` where *rgba_image* has shape
        ``(rows, cols, 4)``.
    """
    import matplotlib.colors as mc

    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        rgba = np.zeros((*arr.shape, 4), dtype=np.float64)
        return rgba, (np.nan, np.nan), 0

    # Resolve data range
    data_min, data_max = float(np.nanmin(valid)), float(np.nanmax(valid))
    vmin: float = data_min
    vmax: float = data_max

    if range_vals is not None:
        lo, hi = range_vals
        if fill_range:
            if lo is not None and np.isfinite(lo):
                arr = np.where(arr < lo, lo, arr)
                vmin = lo
            else:
                vmin = data_min
            if hi is not None and np.isfinite(hi):
                arr = np.where(arr > hi, hi, arr)
                vmax = hi
            else:
                vmax = data_max
        else:
            vmin = lo if (lo is not None and np.isfinite(lo)) else data_min
            vmax = hi if (hi is not None and np.isfinite(hi)) else data_max

    n = len(palette)
    cmap = mc.ListedColormap(palette)

    if vmin == vmax:
        # Only one unique value — use the middle colour
        norm = mc.Normalize(vmin=vmin - 0.5, vmax=vmax + 0.5)
    else:
        norm = mc.Normalize(vmin=vmin, vmax=vmax)

    rgba = cmap(norm(np.ma.masked_invalid(arr)))
    # Restore transparency where data is NaN
    nan_mask = ~np.isfinite(arr)
    rgba[nan_mask, 3] = 0.0

    digits = _auto_digits(vmax - vmin)
    return rgba, (vmin, vmax), digits


# ── Classes pipeline ──────────────────────────────────────────────────────────

def _classes_image(
    arr: np.ndarray,
    palette: List[str],
    levels: Optional[List[float]] = None,
) -> Tuple[np.ndarray, List[float], List[str]]:
    """
    Map discrete class values in *arr* to colours from *palette*.

    Args:
        arr: 2-D float array.  Values not listed in *levels* become
            transparent.
        palette: List of hex colour strings.
        levels: Ordered list of numeric values to map.  If None, the unique
            non-NaN values in *arr* are used.

    Returns:
        ``(rgba_image, levels, hex_fill_colours)``
    """
    import matplotlib.colors as mc

    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        rgba = np.zeros((*arr.shape, 4), dtype=np.float64)
        return rgba, [], []

    if levels is None:
        levels = sorted(set(float(v) for v in valid))

    n_lvl = len(levels)
    n_col = len(palette)
    if n_lvl == 1:
        cols = [palette[-1]]
    elif n_lvl <= n_col:
        idx = np.round(np.linspace(0, n_col - 1, n_lvl)).astype(int)
        cols = [palette[i] for i in idx]
    else:
        cols = [palette[i % n_col] for i in range(n_lvl)]

    level_to_col = {lv: mc.to_rgba(c) for lv, c in zip(levels, cols)}

    rgba = np.zeros((*arr.shape, 4), dtype=np.float64)
    for lv, color in level_to_col.items():
        mask = arr == lv
        rgba[mask] = color

    return rgba, levels, cols


# ── Factor pipeline ───────────────────────────────────────────────────────────

def _cats_to_dict(cats_obj: Any) -> Tuple[List[float], List[str]]:
    """
    Extract ``(ids, labels)`` from a SpatCategories object.

    Returns a list of numeric IDs and a parallel list of label strings.
    SpatCategories.index is the 0-based column index of the active label
    column in df (see SpatRaster::getLabels in terra). The id is column 0;
    for a typical [id, label] table the label sits at index 1.
    """
    from ._helpers import _get_spat_df

    df = _get_spat_df(cats_obj.df)
    if df is None or df.empty or df.shape[1] < 2:
        return [], []
    try:
        ids = [float(v) for v in df.iloc[:, 0]]
        label_col = int(getattr(cats_obj, "index", 1))
        if label_col <= 0 or label_col >= df.shape[1]:
            label_col = min(1, df.shape[1] - 1)
        labels = [str(v) for v in df.iloc[:, label_col]]
    except Exception:
        return [], []
    return ids, labels


def _coltab_to_hex(coltab_obj: Any) -> Tuple[List[float], List[str]]:
    """
    Convert a SpatDataFrame colour table to ``(ids, hex_colours)``.

    The SpatDataFrame has columns: id, R, G, B, A (values 0–255).
    """
    from ._helpers import _get_spat_df

    df = _get_spat_df(coltab_obj)
    if df is None or df.empty or df.shape[1] < 5:
        return [], []
    try:
        ids = [float(v) for v in df.iloc[:, 0]]
        r = np.asarray(df.iloc[:, 1], dtype=np.uint8)
        g = np.asarray(df.iloc[:, 2], dtype=np.uint8)
        b = np.asarray(df.iloc[:, 3], dtype=np.uint8)
        a = np.asarray(df.iloc[:, 4], dtype=np.uint8)
        hexcols = [
            "#{:02x}{:02x}{:02x}{:02x}".format(ri, gi, bi, ai)
            for ri, gi, bi, ai in zip(r, g, b, a)
        ]
    except Exception:
        return [], []
    return ids, hexcols


def _factor_image(
    arr: np.ndarray,
    cats_obj: Any,
    coltab_obj: Optional[Any],
    palette: List[str],
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Map a factor-coded raster to RGBA colours, using the category table.

    Args:
        arr: 2-D integer-valued float array.
        cats_obj: SpatCategories for this layer.
        coltab_obj: Optional colour-table SpatDataFrame for this layer.
        palette: Fallback colour palette.

    Returns:
        ``(rgba_image, legend_labels, hex_fill_colours)``
    """
    import matplotlib.colors as mc

    ids, labels = _cats_to_dict(cats_obj)
    if not ids:
        return np.zeros((*arr.shape, 4)), [], []

    if coltab_obj is not None:
        ct_ids, ct_hex = _coltab_to_hex(coltab_obj)
        id_to_color = {ct_ids[i]: ct_hex[i] for i in range(len(ct_ids))}
    else:
        n_lvl = len(ids)
        n_col = len(palette)
        if n_lvl <= n_col:
            idxs = np.round(np.linspace(0, n_col - 1, n_lvl)).astype(int)
            selected = [palette[i] for i in idxs]
        else:
            selected = [palette[i % n_col] for i in range(n_lvl)]
        id_to_color = {ids[i]: selected[i] for i in range(len(ids))}

    fill_cols = [id_to_color.get(iid, "#ffffff00") for iid in ids]

    rgba = np.zeros((*arr.shape, 4), dtype=np.float64)
    for iid, color in id_to_color.items():
        mask = arr == float(iid)
        rgba[mask] = mc.to_rgba(color)

    return rgba, labels, fill_cols


# ── Interval pipeline ─────────────────────────────────────────────────────────

def _interval_image(
    arr: np.ndarray,
    breaks: Union[np.ndarray, List[float]],
    palette: List[str],
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Map values to colours according to user-defined break intervals.

    Each colour in *palette* is assigned to the half-open interval
    ``[breaks[i], breaks[i+1])``, matching R's ``cut(..., right=FALSE)``.

    Args:
        arr: 2-D float array.
        breaks: Monotonically increasing break points.  ``len(breaks)`` must
            equal ``len(palette) + 1``.
        palette: One colour per interval.

    Returns:
        ``(rgba_image, interval_labels, hex_fill_colours)``
    """
    import matplotlib.colors as mc

    breaks = np.asarray(breaks, dtype=np.float64)
    n_bins = len(breaks) - 1
    # Resample the (typically 255-entry) palette across n_bins so each
    # interval gets a distinct colour spanning the full ramp. R's
    # ``terra::plot(type="interval")`` does the same — slicing the first
    # *n_bins* colours collapses to one corner of the ramp (e.g. all light
    # grey for the default ``terrain_r``).
    if len(palette) >= n_bins:
        idx = np.linspace(0, len(palette) - 1, n_bins).round().astype(int)
        cols = [palette[int(i)] for i in idx]
    else:
        cols = list(palette) + [palette[-1]] * (n_bins - len(palette))

    # cells with a value outside of the breaks are not drawn; the last interval
    # includes its upper limit
    bin_idx = np.digitize(arr, breaks[:-1]) - 1
    bin_idx[arr > breaks[-1]] = -1

    rgba = np.zeros((*arr.shape, 4), dtype=np.float64)
    for i, c in enumerate(cols):
        mask = (bin_idx == i) & np.isfinite(arr)
        rgba[mask] = mc.to_rgba(c)

    labels = [f"{breaks[i]:.4g} – {breaks[i+1]:.4g}" for i in range(n_bins)]
    return rgba, labels, cols


# ── Colortable pipeline ───────────────────────────────────────────────────────

def _colortable_image(arr: np.ndarray, coltab_obj: Any) -> np.ndarray:
    """
    Map integer cell values to RGBA colours using an embedded colour table.

    Args:
        arr: 2-D integer-valued float array.
        coltab_obj: SpatDataFrame colour table (id, R, G, B, A columns,
            values 0–255).

    Returns:
        RGBA image array (rows × cols × 4).
    """
    import matplotlib.colors as mc

    ct_ids, ct_hex = _coltab_to_hex(coltab_obj)
    if not ct_ids:
        return np.zeros((*arr.shape, 4))

    id_to_color = {float(iid): mc.to_rgba(c) for iid, c in zip(ct_ids, ct_hex)}
    rgba = np.zeros((*arr.shape, 4), dtype=np.float64)
    for iid, color in id_to_color.items():
        mask = arr == iid
        rgba[mask] = color
    return rgba


# ── RGB pipeline ──────────────────────────────────────────────────────────────

def _stretch_band(band: np.ndarray, method: Optional[str]) -> np.ndarray:
    """
    Stretch band values to the [0, 1] range.

    Args:
        band: 2-D float array.
        method: ``"lin"`` for linear 2%–98% percentile stretch, ``"hist"``
            for histogram equalisation, or ``None`` for simple min-max.

    Returns:
        Array with values in [0, 1].
    """
    valid = band[np.isfinite(band)]
    if valid.size == 0:
        return np.zeros_like(band)
    if method in ("lin", "linear"):
        lo, hi = np.percentile(valid, [2, 98])
    else:
        lo, hi = float(np.nanmin(valid)), float(np.nanmax(valid))
    if lo == hi:
        return np.zeros_like(band)
    out = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    out[~np.isfinite(band)] = 0.0
    return out


def _rgb_image(
    r: SpatRaster,
    rgb_bands: Sequence[int],
    scale: float = 255.0,
    stretch: Optional[str] = None,
    na_color: str = "white",
) -> np.ndarray:
    """
    Compose an RGBA image from three (or four) raster bands.

    Args:
        r: SpatRaster with at least three layers.
        rgb_bands: 0-based layer indices for Red, Green, Blue (and optionally
            Alpha).
        scale: Maximum value used for normalisation (typically 255 for 8-bit
            data, or 65535 for 16-bit data).
        stretch: Optional contrast stretch.  ``"lin"`` applies a linear
            2%–98% percentile stretch; ``"hist"`` applies histogram
            equalisation.
        na_color: Hex or named colour used for cells where any band is NA.

    Returns:
        RGBA array (rows × cols × 4) with values in [0, 1].
    """
    import matplotlib.colors as mc

    bands = []
    for b in rgb_bands[:3]:
        arr = _get_layer_array(r, b)
        if stretch:
            arr = _stretch_band(arr, stretch)
        else:
            arr = np.clip(arr / scale, 0.0, 1.0)
            arr[~np.isfinite(arr)] = 0.0
        bands.append(arr)

    nr, nc = bands[0].shape
    rgba = np.ones((nr, nc, 4), dtype=np.float64)
    rgba[:, :, 0] = bands[0]
    rgba[:, :, 1] = bands[1]
    rgba[:, :, 2] = bands[2]

    if len(rgb_bands) >= 4:
        alpha_arr = _get_layer_array(r, rgb_bands[3])
        rgba[:, :, 3] = np.clip(alpha_arr / scale, 0.0, 1.0)
        rgba[:, :, 3][~np.isfinite(alpha_arr)] = 0.0

    # Mask cells where any band was NA
    na_mask = np.zeros((nr, nc), dtype=bool)
    for b in rgb_bands[:3]:
        arr = _get_layer_array(r, b)
        na_mask |= ~np.isfinite(arr)
    na_rgba = mc.to_rgba(na_color)
    rgba[na_mask] = na_rgba

    return rgba


# ── Legend helpers ────────────────────────────────────────────────────────────

def _add_continuous_legend(
    ax: Any,
    cmap: Any,
    norm: Any,
    n_ticks: int = 5,
    digits: int = 2,
    title: str = "",
) -> None:
    """Add a colourbar (continuous legend) to *ax*."""
    import matplotlib.cm as cm

    fig = ax.get_figure()
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(title)
    ticks = np.linspace(norm.vmin, norm.vmax, n_ticks)
    cb.set_ticks(ticks)
    fmt = f"{{:.{digits}f}}"
    cb.set_ticklabels([fmt.format(t) for t in ticks])


def _add_class_legend(
    ax: Any,
    labels: List[str],
    colors: List[str],
    title: str = "",
    reverse: bool = False,
) -> None:
    """Add a categorical legend (patches) to *ax*."""
    import matplotlib.patches as mpatches

    if reverse:
        labels = labels[::-1]
        colors = colors[::-1]
    patches = [
        mpatches.Patch(facecolor=c, label=l)
        for c, l in zip(colors, labels)
    ]
    ax.legend(
        handles=patches,
        title=title,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
        frameon=True,
    )


# ── Axes / title helpers ──────────────────────────────────────────────────────

def _aspect_for_extent(
    ext: Sequence[float], lonlat: bool
) -> float:
    """Return the y/x display aspect to use for a spatial plot.

    Mirrors ``plot``'s rule:

    * lon/lat data → ``1 / cos(mean_latitude)`` so 1 deg of latitude renders
      the same length as 1 deg of longitude at the centre of the extent.
    * projected (planar) data → ``1`` (equal scaling on both axes).
    """
    if not lonlat:
        return 1.0
    _, _, ymin, ymax = ext[:4]
    mean_lat = 0.5 * (float(ymin) + float(ymax))
    # Clamp to avoid divide-by-zero / extreme stretching at the poles.
    mean_lat = max(min(mean_lat, 89.9), -89.9)
    return 1.0 / math.cos(math.radians(mean_lat))


def _setup_axes(
    ax: Any,
    ext: Sequence[float],
    axes: bool,
    lonlat: bool,
) -> float:
    """Configure axis ticks/labels and aspect ratio for a spatial plot.

    Returns the numeric y/x aspect that was applied so that callers can pass
    it on to ``imshow`` (which otherwise overrides ``ax.set_aspect``).
    """
    xmin, xmax, ymin, ymax = ext
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    asp = _aspect_for_extent(ext, lonlat)
    ax.set_aspect(asp)
    if not axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")
    else:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.tick_params(labelsize=8)
    return asp


def _get_nrnc(nr: Optional[int], nc: Optional[int], nl: int) -> Tuple[int, int]:
    """Determine the subplot grid dimensions for *nl* layers."""
    if nc is not None and nr is not None:
        return int(nr), int(nc)
    if nc is not None:
        return math.ceil(nl / int(nc)), int(nc)
    if nr is not None:
        return int(nr), math.ceil(nl / int(nr))
    nc_auto = math.ceil(math.sqrt(nl))
    nr_auto = math.ceil(nl / nc_auto)
    return int(nr_auto), int(nc_auto)


# ── Infer plot type ───────────────────────────────────────────────────────────

def _infer_type(r: SpatRaster, lyr: int) -> str:
    """
    Decide the plot type for layer *lyr* (0-based), mirroring R's auto-detection.

    Returns one of ``"continuous"``, ``"factor"``, ``"colortable"``,
    or ``"depends"``.
    """
    vt = r.valueType(False)
    has_cats = r.hasCategories()
    has_col = r.hasColors()
    if has_cats[lyr] and has_col[lyr]:
        return "factor"
    if has_col[lyr]:
        return "colortable"
    if has_cats[lyr]:
        return "factor"
    if vt[lyr] == 3:   # boolean
        return "factor"
    return "depends"


# ── Single-layer plot ─────────────────────────────────────────────────────────

def _plot_one_layer(
    r: SpatRaster,
    lyr: int,
    ax: Any,
    palette: List[str],
    type: str,
    zlim: Optional[Tuple[Optional[float], Optional[float]]],
    clamp: bool,
    breaks: Optional[Union[Sequence[float], np.ndarray]],
    levels: Optional[List[Any]],
    legend: bool,
    na_color: Optional[str],
    axes: bool,
    title: str,
    max_cell: int,
    alpha: float,
    smooth: bool,
) -> None:
    """
    Render a single raster layer into *ax*.

    This is the workhorse called by ``plot`` for each panel.
    """
    import matplotlib.colors as mc

    ext_v = r.extent.vector                   # (xmin, xmax, ymin, ymax)
    lonlat = r.isLonLat()

    arr = _get_layer_array(r, lyr)
    arr = _downsample_array(arr, max_cell)

    interp = "bilinear" if smooth else "nearest"

    # ── detect type ──────────────────────────────────────────────────────────
    if type == "depends":
        valid_u = np.unique(arr[np.isfinite(arr)])
        if len(valid_u) < 9:
            type = "classes"
        else:
            type = "continuous"

    # ── colour pipeline ──────────────────────────────────────────────────────
    # Resolve default breaks for ``type="interval"`` so an empty ``breaks=``
    # doesn't fall through both branches and produce an empty plot. R
    # ``terra::plot`` similarly auto-derives breaks for ``type="interval"``.
    if type == "interval" and (breaks is None or np.ndim(breaks) == 0):
        valid = arr[np.isfinite(arr)]
        n_bins = 5 if breaks is None else max(1, int(breaks))
        breaks = None
        if valid.size > 0:
            lo, hi = float(np.nanmin(valid)), float(np.nanmax(valid))
            breaks = (
                np.linspace(lo, hi, n_bins + 1)
                if hi > lo
                else np.array([lo - 0.5, lo + 0.5])
            )

    if type in ("continuous", "interval") and breaks is not None:
        breaks_arr = np.asarray(breaks, dtype=np.float64)
        rgba, labels, fill_cols = _interval_image(arr, breaks_arr, palette)
        asp = _setup_axes(ax, ext_v, axes, lonlat)
        ax.imshow(rgba, extent=ext_v, origin="upper",
                  interpolation=interp, aspect=asp, alpha=alpha)
        if legend:
            _add_class_legend(ax, labels, fill_cols, title=title)

    elif type == "continuous":
        rgba, (vmin, vmax), digits = _continuous_image(
            arr, palette, range_vals=zlim, fill_range=clamp
        )
        asp = _setup_axes(ax, ext_v, axes, lonlat)
        n = len(palette)
        cmap = mc.ListedColormap(palette)
        norm = mc.Normalize(
            vmin=vmin if np.isfinite(vmin) else 0,
            vmax=vmax if np.isfinite(vmax) else 1,
        )
        if not np.isnan(vmin) and not np.isnan(vmax):
            ax.imshow(rgba, extent=ext_v, origin="upper",
                      interpolation=interp, aspect=asp, alpha=alpha)
            if legend:
                _add_continuous_legend(ax, cmap, norm, digits=digits, title=title)
        else:
            ax.imshow(rgba, extent=ext_v, origin="upper",
                      interpolation=interp, aspect=asp)

    elif type == "classes":
        lv = [float(v) for v in levels] if levels is not None else None
        rgba, lv_used, fill_cols = _classes_image(arr, palette, levels=lv)
        asp = _setup_axes(ax, ext_v, axes, lonlat)
        ax.imshow(rgba, extent=ext_v, origin="upper",
                  interpolation=interp, aspect=asp, alpha=alpha)
        if legend:
            str_labels = [f"{v:.10g}" for v in lv_used]
            _add_class_legend(ax, str_labels, fill_cols, title=title)

    elif type == "factor":
        cats_list = r.getCategories()
        cats_obj = cats_list[lyr] if cats_list else None
        coltabs = r.getColors()
        coltab_obj = coltabs[lyr] if coltabs and r.hasColors()[lyr] else None
        if cats_obj is not None and _cats_to_dict(cats_obj)[0]:
            rgba, leg_labels, fill_cols = _factor_image(
                arr, cats_obj, coltab_obj, palette
            )
        else:
            rgba, lv_used, fill_cols = _classes_image(arr, palette)
            if r.valueType(False)[lyr] == 3:
                leg_labels = [str(bool(v)) for v in lv_used]
            else:
                leg_labels = [f"{v:.10g}" for v in lv_used]
        asp = _setup_axes(ax, ext_v, axes, lonlat)
        ax.imshow(rgba, extent=ext_v, origin="upper",
                  interpolation=interp, aspect=asp, alpha=alpha)
        if legend:
            _add_class_legend(ax, leg_labels, fill_cols, title=title)

    elif type == "colortable":
        coltabs = r.getColors()
        coltab_obj = coltabs[lyr] if coltabs else None
        if coltab_obj is not None:
            rgba = _colortable_image(arr, coltab_obj)
        else:
            rgba, _, _ = _classes_image(arr, palette)
        asp = _setup_axes(ax, ext_v, axes, lonlat)
        ax.imshow(rgba, extent=ext_v, origin="upper",
                  interpolation=interp, aspect=asp, alpha=alpha)

    elif type == "rgb":
        rgb_idxs = r.getRGB()
        if not rgb_idxs:
            rgb_idxs = [0, 1, 2]
        rgba = _rgb_image(r, rgb_idxs, stretch=None,
                          na_color=na_color or "white")
        asp = _setup_axes(ax, ext_v, axes, lonlat)
        ax.imshow(rgba, extent=ext_v, origin="upper",
                  interpolation=interp, aspect=asp)

    # ── NA colour overlay ────────────────────────────────────────────────────
    if na_color is not None and type not in ("rgb", "colortable"):
        _add_na_overlay(ax, arr, na_color, ext_v, interp, alpha, asp=ax.get_aspect())

    # ── title ────────────────────────────────────────────────────────────────
    if title:
        ax.set_title(title, fontsize=9)


def _add_na_overlay(
    ax: Any,
    arr: np.ndarray,
    na_color: str,
    ext: Sequence[float],
    interp: str,
    alpha: float,
    asp: Any = "auto",
) -> None:
    """Draw a solid overlay colour for NA cells.

    Inherits the axes aspect via *asp* so we don't undo the ratio set by
    ``_setup_axes`` (matplotlib's ``imshow`` would otherwise clobber it).
    """
    import matplotlib.colors as mc
    import numpy as np

    na_rgba = mc.to_rgba(na_color)
    overlay = np.zeros((*arr.shape, 4), dtype=np.float64)
    mask = ~np.isfinite(arr)
    overlay[mask] = na_rgba
    ax.imshow(overlay, extent=ext, origin="upper",
              interpolation=interp, aspect=asp)


# ── Public API ────────────────────────────────────────────────────────────────

def plot(
    r: Union[SpatRaster, SpatVector],
    y: Union[int, List[int], str, List[str], None] = None,
    *,
    col: Optional[Union[List[str], str]] = None,
    type: Optional[str] = None,
    legend: bool = True,
    axes: bool = True,
    zlim: Optional[Tuple[Optional[float], Optional[float]]] = None,
    clamp: bool = False,
    levels: Optional[List[Any]] = None,
    breaks: Optional[Sequence[float]] = None,
    na_color: Optional[str] = "white",
    alpha: float = 1.0,
    smooth: bool = False,
    maxcell: int = 500_000,
    nc: Optional[int] = None,
    nr: Optional[int] = None,
    maxnl: int = 16,
    main: Optional[Union[str, List[str]]] = None,
    ax: Optional[Any] = None,
    figsize: Optional[Tuple[float, float]] = None,
    **kwargs: Any,
) -> Any:
    """
    Plot a SpatRaster or SpatVector.

    For :class:`SpatRaster` this draws one or more layers (possibly as a grid
    of subplots when multiple layers are selected). For :class:`SpatVector`
    a single panel is drawn with the appropriate geometry painter (points,
    lines, or filled polygons) and an aspect ratio chosen from the CRS, so
    callers don't need to assemble the figure themselves.

    Args:
        r: SpatRaster or SpatVector to plot.
        y: The layers, or the attributes (of a SpatVector), to plot.  Can be:

            * ``None`` — plot all layers (up to ``maxnl``); or a single image if the
              raster has RGB layers (see ``set_rgb``). For a SpatVector: only draw the
              geometries.
            * ``int`` — 0-based layer index (Python convention; ``-1`` is last).
            * ``list[int]`` — multiple 0-based layer indices.
            * ``str`` or ``list[str]`` — layer name(s).

        col: Colour palette as a list of hex strings, or a matplotlib
            colormap name (e.g. ``"viridis"``).  Defaults to the terra
            terrain palette.
        type: Plot type.  One of ``"continuous"``, ``"classes"``,
            ``"factor"``, ``"interval"``, ``"colortable"``, ``"rgb"``.
            If None, the type is inferred from the data. For a SpatVector it can be
            ``"continuous"``, ``"classes"`` or ``"interval"``.
        legend: If True (default), draw a legend or colourbar.
        axes: If True (default), draw coordinate axis ticks and labels.
        zlim: ``(vmin, vmax)`` display range for continuous data.  ``None``
            elements are derived from the data.
        clamp: If True, values outside *zlim* are clamped to the range
            endpoints rather than shown as NA.
        levels: The values to use as classes, in the order of the legend.
        breaks: Cut-point values for interval classification; or the number of
            intervals.  When supplied, *type* is automatically set to
            ``"interval"``. Values outside of the breaks are shown as NA.
        na_color: Colour for NA cells.  Use ``None`` to make them
            transparent.
        alpha: Overall opacity for the raster image (0–1).
        smooth: If True, apply bilinear interpolation when rendering
            (relevant only for display, not the data).
        maxcell: Maximum number of cells to render.  The raster is thinned
            by a uniform stride when ``ncell(r) > maxcell``.
        nc: Number of subplot columns (multi-layer only).
        nr: Number of subplot rows (multi-layer only).
        maxnl: Maximum number of layers to plot when ``y=None`` (default 16).
        main: Title string or list of strings (one per layer).
        ax: Existing matplotlib ``Axes`` to plot into (single-layer only).
        figsize: Figure size ``(width, height)`` in inches.
        **kwargs: Additional keyword arguments forwarded to
            ``matplotlib.pyplot.subplots``.

    Returns:
        * Single-layer: the ``matplotlib.axes.Axes`` used.
        * Multi-layer: 2-D ``numpy.ndarray`` of ``Axes``.
    """
    import matplotlib.pyplot as plt
    import builtins

    if isinstance(r, SpatVector):
        return _plot_spatvector(
            r,
            y=y,
            col=col,
            type=type,
            zlim=zlim,
            clamp=clamp,
            levels=levels,
            breaks=breaks,
            na_color=na_color,
            legend=legend,
            axes=axes,
            alpha=alpha,
            nc=nc,
            nr=nr,
            main=main,
            ax=ax,
            figsize=figsize,
            **kwargs,
        )

    if not r.hasValues:
        warnings.warn("plot: SpatRaster has no cell values", stacklevel=2)

    nl_total = r.nlyr()
    from .names import _cpp_layer_names
    lyr_names = _cpp_layer_names(r)

    # ── a single image for RGB layers ─────────────────────────────────────────
    if y is None and (
        type == "rgb" or (type is None and col is None and breaks is None and r.getRGB())
    ):
        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=figsize or (6, 5), **kwargs)
        _plot_one_layer(
            r, 0, ax, [], "rgb",
            zlim=zlim, clamp=clamp, breaks=None, levels=None, legend=False,
            na_color=na_color, axes=axes,
            title=(main[0] if isinstance(main, (list, tuple)) else main) or "",
            max_cell=maxcell, alpha=alpha, smooth=smooth,
        )
        return ax

    # ── resolve layer selection (0-based) ────────────────────────────────────
    if y is None:
        n_plot = min(nl_total, maxnl)
        lyrs_0based = list(builtins.range(n_plot))
    elif isinstance(y, str):
        lyrs_0based = [lyr_names.index(y)]
    elif isinstance(y, (list, tuple)) and y and isinstance(y[0], str):
        lyrs_0based = [lyr_names.index(n) for n in y]
    elif isinstance(y, (list, tuple)):
        lyrs_0based = [int(v) for v in y]
    else:
        lyrs_0based = [int(y)]

    def _norm_lyr(i: int) -> int:
        j = int(i)
        if j < 0:
            j = nl_total + j
        if j < 0 or j >= nl_total:
            raise IndexError(f"layer index {i!r} out of range for nlyr={nl_total}")
        return j

    lyrs_0based = [_norm_lyr(i) for i in lyrs_0based]

    # ── colour palette ────────────────────────────────────────────────────────
    if col is None:
        palette = _default_palette(255)
    elif isinstance(col, str):
        import matplotlib as mpl
        import matplotlib.colors as mc
        cmap_obj = mpl.colormaps[col].resampled(255)
        palette = [mc.to_hex(cmap_obj(i)) for i in builtins.range(255)]
    else:
        palette = list(col)

    # ── breaks imply interval type ────────────────────────────────────────────
    effective_type = type
    if breaks is not None and type is None:
        effective_type = "interval"

    # ── determine per-layer types ─────────────────────────────────────────────
    def _layer_type(lyr0: int) -> str:
        if effective_type is not None:
            return effective_type
        return _infer_type(r, lyr0)

    # ── single layer ──────────────────────────────────────────────────────────
    if len(lyrs_0based) == 1:
        lyr0 = lyrs_0based[0]
        ltype = _layer_type(lyr0)
        title_str = (main[0] if isinstance(main, (list, tuple)) else main) or lyr_names[lyr0]

        if ax is None:
            fig, ax_ = plt.subplots(1, 1, figsize=figsize or (6, 5), **kwargs)
        else:
            ax_ = ax

        _plot_one_layer(
            r, lyr0, ax_, palette, ltype,
            zlim=zlim, clamp=clamp, breaks=breaks,
            levels=levels, legend=legend, na_color=na_color,
            axes=axes, title=title_str,
            max_cell=maxcell, alpha=alpha, smooth=smooth,
        )
        return ax_

    # ── multi-layer ───────────────────────────────────────────────────────────
    n_plot = len(lyrs_0based)
    nrows, ncols = _get_nrnc(nr, nc, n_plot)

    if main is None:
        titles = [lyr_names[i] for i in lyrs_0based]
    elif isinstance(main, str):
        titles = [main] * n_plot
    else:
        titles = list(main) + [""] * max(0, n_plot - len(main))

    fig, axes_arr = plt.subplots(
        nrows, ncols,
        figsize=figsize or (4 * ncols, 3.5 * nrows),
        **kwargs,
    )

    axes_flat = np.array(axes_arr).flatten()

    for i, lyr0 in enumerate(lyrs_0based):
        ax_i = axes_flat[i]
        ltype = _layer_type(lyr0)
        _plot_one_layer(
            r, lyr0, ax_i, palette, ltype,
            zlim=zlim, clamp=clamp, breaks=breaks,
            levels=levels, legend=legend, na_color=na_color,
            axes=axes, title=titles[i],
            max_cell=maxcell // n_plot, alpha=alpha, smooth=smooth,
        )

    # Hide unused subplots
    for j in builtins.range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    return np.array(axes_arr)


def plot_rgb(
    r: SpatRaster,
    red: int = 0,
    green: int = 1,
    blue: int = 2,
    alpha_band: Optional[int] = None,
    scale: float = 255.0,
    stretch: Optional[str] = None,
    smooth: bool = True,
    na_color: str = "white",
    axes: bool = False,
    ax: Optional[Any] = None,
    figsize: Optional[Tuple[float, float]] = None,
    **kwargs: Any,
) -> Any:
    """
    Plot a composite colour (RGB or RGBA) image from a multi-layer SpatRaster.

    Args:
        r: SpatRaster with at least three layers.
        red: 0-based layer index for the red channel.
        green: 0-based layer index for the green channel.
        blue: 0-based layer index for the blue channel.
        alpha_band: Optional 0-based layer index for the alpha (transparency)
            channel.
        scale: Maximum value for normalisation.  Use 255 for 8-bit data,
            65535 for 16-bit data, or 1 if bands are already in [0, 1].
        stretch: Contrast stretch method.  ``"lin"`` applies a linear
            2%–98% percentile stretch; ``None`` uses simple min-max
            normalisation to *scale*.
        smooth: If True (default), apply bilinear interpolation when
            rendering.
        na_color: Colour used for cells where any band is NA.
        axes: If True, draw coordinate axis ticks and labels.
        ax: Existing matplotlib ``Axes`` to plot into.
        figsize: Figure size ``(width, height)`` in inches.
        **kwargs: Additional keyword arguments forwarded to
            ``matplotlib.pyplot.subplots``.

    Returns:
        The ``matplotlib.axes.Axes`` used for the plot.
    """
    import matplotlib.pyplot as plt

    rgb_bands = [red, green, blue]
    if alpha_band is not None:
        rgb_bands.append(alpha_band)

    rgba = _rgb_image(r, rgb_bands, scale=scale, stretch=stretch, na_color=na_color)

    if ax is None:
        fig, ax_ = plt.subplots(1, 1, figsize=figsize or (6, 5), **kwargs)
    else:
        ax_ = ax

    ext_v = r.extent.vector
    lonlat = r.isLonLat()
    interp = "bilinear" if smooth else "nearest"

    asp = _setup_axes(ax_, ext_v, axes, lonlat)
    ax_.imshow(rgba, extent=ext_v, origin="upper",
               interpolation=interp, aspect=asp)
    return ax_


# ── SpatVector overlay helpers (R: points / lines / polys) ───────────────────

# Map R graphics aliases to matplotlib kwarg names. Only used when the matplotlib
# name has not already been supplied in **kw.
_R_TO_MPL_COMMON: Dict[str, str] = {
    "lwd": "linewidth",
    "lty": "linestyle",
    "alpha": "alpha",
}
_R_TO_MPL_POINT: Dict[str, str] = {
    "pch": "marker",
    "cex": "_cex",   # special-cased: pyplot.scatter wants ``s`` (area in pt^2)
    "col": "color",
    "bg": "facecolor",
    "fg": "edgecolor",
}
_R_TO_MPL_LINE: Dict[str, str] = {
    "col": "color",
}
_R_TO_MPL_POLY: Dict[str, str] = {
    "col": "facecolor",
    "border": "edgecolor",
    "fill": "facecolor",
}

# Most common R ``pch`` numeric codes mapped to matplotlib markers.
_PCH_TO_MARKER: Dict[Any, str] = {
    0: "s", 1: "o", 2: "^", 3: "+", 4: "x", 5: "D",
    6: "v", 7: "s", 8: "*", 15: "s", 16: "o", 17: "^",
    18: "D", 19: "o", 20: ".", 21: "o", 22: "s", 23: "D",
    24: "^", 25: "v",
}


def _resolve_overlay_axes(ax: Any) -> Any:
    """Return the Axes onto which an overlay (``points``/``lines``/``polys``)
    should draw.

    Always additive — these helpers never create new figures. If the user
    passes an explicit *ax* it is used as-is. Otherwise we draw onto the
    currently active Axes (``plt.gca()``); to plot a vector from scratch
    use ``plot`` instead.
    """
    import matplotlib.pyplot as plt
    if ax is not None:
        return ax
    return plt.gca()


def _reject_layout_kwargs(fname: str, kwargs: Dict[str, Any]) -> None:
    """Catch legacy ``add=``/``figsize=`` calls and redirect to ``plot``."""
    bad = [k for k in ("add", "figsize") if k in kwargs]
    if bad:
        raise TypeError(
            f"{fname}() does not accept {', '.join(repr(b) for b in bad)} — "
            "these helpers are pure overlays. Use v.plot(...) to draw a "
            "SpatVector from scratch (it sizes the figure and chooses the "
            "aspect ratio for you), then add overlays with "
            f"spat.{fname}(..., ax=...)."
        )


def _vector_extent(v: SpatVector) -> Optional[Sequence[float]]:
    """Return ``(xmin, xmax, ymin, ymax)`` for a SpatVector, or ``None``.

    Tolerates either method or property access patterns, since ``extent``
    is a method on :class:`SpatVector` (in contrast with the property on
    :class:`SpatRaster`).
    """
    try:
        e = v.extent() if callable(getattr(v, "extent", None)) else v.extent
        ev = e.vector if hasattr(e, "vector") else e
    except Exception:
        return None
    if ev is None or len(ev) < 4:
        return None
    return ev


def _translate_kwargs(
    kw: Dict[str, Any],
    mapping: Dict[str, str],
    *,
    is_point: bool = False,
) -> Dict[str, Any]:
    """Translate R graphics kwargs (``col``, ``lwd``, ...) into matplotlib names."""
    out: Dict[str, Any] = {}
    for k, v in kw.items():
        if k in mapping and mapping[k] not in out:
            out[mapping[k]] = v
        elif k in _R_TO_MPL_COMMON and _R_TO_MPL_COMMON[k] not in out:
            out[_R_TO_MPL_COMMON[k]] = v
        else:
            out[k] = v
    if is_point:
        # cex (relative size) -> matplotlib scatter ``s`` (point-area).
        # Default base size ~36 pt^2, matching ``pch=20``.
        cex = out.pop("_cex", out.pop("cex", None))
        if cex is not None:
            base = out.pop("s", 36)
            s = np.asarray(cex, dtype=float) * float(base)
            out["s"] = s if s.ndim else float(s)
        # Translate numeric pch codes.
        marker = out.get("marker")
        if isinstance(marker, (int, float)):
            out["marker"] = _PCH_TO_MARKER.get(int(marker), "o")
    return out


def _iter_rings(v: SpatVector):
    """
    Yield (geom_id, part_id, hole_id, xs, ys) for each part of *v*. The holes of a
    polygon are separate parts, with hole_id > 0. geom_id is 1-based.
    """
    raw = [np.asarray(i) for i in v.get_geometry()]
    # Columns are [geom, part, x, y, hole][:n_cols] (see spatvec.geom()).
    if len(raw) < 4 or raw[2].size == 0:
        return
    keys = [raw[0], raw[1]]
    keys.append(raw[4] if len(raw) > 4 else np.zeros(raw[0].size))
    keys = np.column_stack(keys)
    diff = np.any(keys[1:] != keys[:-1], axis=1)
    starts = np.concatenate([[0], np.flatnonzero(diff) + 1])
    ends = np.concatenate([starts[1:], [keys.shape[0]]])
    for s, e in zip(starts, ends):
        yield (*(int(i) for i in keys[s]), raw[2][s:e], raw[3][s:e])


def _polygon_paths(v: SpatVector):
    """Yield (geom_id, matplotlib Path) for each polygon geometry, with its holes."""
    from itertools import groupby
    from matplotlib.path import Path

    for gid, rings in groupby(_iter_rings(v), key=lambda i: i[0]):
        verts, codes = [], []
        for _, _, hole, xs, ys in rings:
            if xs.size < 3 or not np.isfinite(xs).all():
                continue
            xy = np.column_stack([xs, ys])
            if (xy[0] != xy[-1]).any():
                xy = np.vstack([xy, xy[:1]])
            # The direction of a hole must be the opposite of that of the polygon
            x0, y0 = (xy - xy[0]).T
            clockwise = np.sum(x0[:-1] * y0[1:] - x0[1:] * y0[:-1]) < 0
            if clockwise != (hole > 0):
                xy = xy[::-1]
            code = np.full(len(xy), Path.LINETO)
            code[0], code[-1] = Path.MOVETO, Path.CLOSEPOLY
            verts.append(xy)
            codes.append(code)
        if verts:
            yield gid, Path(np.vstack(verts), np.concatenate(codes))


# arguments that can have a value for each geometry
_BY_GEOM = ("color", "facecolor", "edgecolor", "linewidth", "linestyle", "alpha", "hatch")


def _by_geom(kw: Dict[str, Any], n: int):
    """
    A function that returns the arguments for geometry *i* (0-based), using the ones in
    *kw* that have a value for each geometry (these are recycled if necessary).
    """
    many = {}
    one = {}
    for k, v in kw.items():
        is_rgb = isinstance(v, tuple) and len(v) in (3, 4) and all(
            isinstance(i, (int, float, np.number)) for i in v)
        is_dash = k == "linestyle" and isinstance(v, tuple)
        if k in _BY_GEOM and hasattr(v, "__len__") and not isinstance(v, str) and not (
            is_rgb and "color" in k or is_dash
        ):
            if len(v) == 0:
                raise ValueError(f"{k} is empty")
            many[k] = list(v)
        else:
            one[k] = v
    return lambda i: {**one, **{k: v[i % len(v)] for k, v in many.items()}}


def _draw_polygons(ax: Any, v: SpatVector, kw: Dict[str, Any]) -> None:
    """Add the polygons to *ax*. *kw* are matplotlib arguments."""
    from matplotlib.patches import PathPatch

    label = kw.pop("label", None)
    style = _by_geom(kw, v.nrow())
    for gid, path in _polygon_paths(v):
        ax.add_patch(PathPatch(path, label=label, **style(gid - 1)))
        label = None


def _draw_lines(ax: Any, v: SpatVector, kw: Dict[str, Any]) -> None:
    """Add lines, or the boundaries of polygons, to *ax*"""
    label = kw.pop("label", None)
    style = _by_geom(kw, v.nrow())
    close = v.type() == "polygons"
    for gid, _, _, xs, ys in _iter_rings(v):
        if close and (xs[0] != xs[-1] or ys[0] != ys[-1]):
            xs, ys = np.append(xs, xs[0]), np.append(ys, ys[0])
        ax.plot(xs, ys, label=label, **style(gid - 1))
        label = None


def _draw_points(ax: Any, v: SpatVector, kw: Dict[str, Any]) -> None:
    raw = [np.asarray(i, dtype=float) for i in v.get_geometry()]
    if len(raw) < 4 or raw[2].size == 0:
        return
    # one value for each point, that can be a part of a multi-point
    i = raw[0].astype(int) - 1
    for k in ("color", "facecolor", "edgecolor", "linewidth", "s", "alpha"):
        x = kw.get(k)
        if isinstance(x, (list, np.ndarray)) or (isinstance(x, tuple) and len(x) == v.nrow()
                                                 and all(isinstance(j, str) for j in x)):
            if len(x) == 0:
                raise ValueError(f"{k} is empty")
            kw[k] = [x[j % len(x)] for j in i]
    ax.scatter(raw[2], raw[3], **kw)


def _setup_vector_axes(
    ax: Any, v: SpatVector, axes: bool
) -> None:
    """Apply extent, aspect, and tick setup for a from-scratch SpatVector plot."""
    ev = _vector_extent(v)
    if ev is None:
        return
    xmin, xmax, ymin, ymax = ev
    # Pad by 4% of each side so geometries don't touch the axis frame.
    pad_x = 0.04 * (xmax - xmin) if xmax > xmin else 1.0
    pad_y = 0.04 * (ymax - ymin) if ymax > ymin else 1.0
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    try:
        lonlat = bool(v.isLonLat())
    except Exception:
        lonlat = False
    ax.set_aspect(_aspect_for_extent(ev, lonlat))
    if not axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")
    else:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.tick_params(labelsize=8)


def _attribute_colors(
    values: Any,
    palette: Optional[Union[List[str], str]],
    type: Optional[str] = None,
    breaks: Any = None,
    levels: Optional[Sequence[Any]] = None,
    zlim: Any = None,
    clamp: bool = False,
    na_color: Optional[str] = None,
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """
    A color for each feature, and the legend.

    Numeric attributes are binned into (at most) 10 equal-interval classes by
    default. Other attributes get one color for each unique value (sorted).
    """
    import matplotlib as mpl
    import matplotlib.colors as mc
    import pandas as pd

    if type is None and breaks is not None:
        type = "interval"
    if type not in (None, "continuous", "classes", "interval"):
        raise ValueError("plot: type must be 'continuous', 'classes' or 'interval'")

    if palette is None:
        pal = _default_palette(255)
    elif isinstance(palette, str) and palette in mpl.colormaps:
        pal = [mc.to_hex(mpl.colormaps[palette].resampled(255)(i)) for i in range(255)]
    elif isinstance(palette, str):
        pal = [palette]
    else:
        pal = list(palette)

    def pick(n: int) -> List[str]:
        if n > len(pal):
            return [pal[i % len(pal)] for i in range(n)]
        return [pal[i] for i in np.round(np.linspace(0, len(pal) - 1, n)).astype(int)]

    na = "none" if na_color is None else na_color
    values = pd.Series(values).reset_index(drop=True)
    missing = values.isna().to_numpy()
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    if type is None:
        type = "interval" if numeric else "classes"
    elif type != "classes" and not numeric:
        raise ValueError(f"plot: type={type!r} is only possible for numeric attributes")
    if missing.all():
        return [na] * len(values), None

    if type == "classes":
        if levels is None:
            levels = values[~missing].unique().tolist()
            try:
                levels = sorted(levels)
            except TypeError:
                levels = sorted(levels, key=str)
        else:
            levels = list(levels)
        cols = pick(len(levels))
        lookup = dict(zip(levels, cols))
        face = [na if m else lookup.get(v, na) for v, m in zip(values, missing)]
        labels = [f"{i:.10g}" if isinstance(i, float) else str(i) for i in levels]
        return face, {"labels": labels, "colors": cols}

    x = values.to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(x)
    if not ok.any():
        return [na] * len(values), None
    lo, hi = float(x[ok].min()), float(x[ok].max())

    if type == "continuous":
        if zlim is not None:
            lo, hi = (b if a is None else float(a) for a, b in zip(zlim, (lo, hi)))
            if clamp:
                x = np.clip(x, lo, hi)
            else:
                ok &= (x >= lo) & (x <= hi)
        norm = mc.Normalize(lo, hi) if hi > lo else mc.Normalize(lo - 0.5, hi + 0.5)
        cmap = mc.ListedColormap(pal)
        face = [mc.to_hex(cmap(norm(v))) if i else na for v, i in zip(x, ok)]
        return face, {"cmap": cmap, "norm": norm, "digits": _auto_digits(hi - lo)}

    if breaks is None or np.ndim(breaks) == 0:
        n = min(10, max(1, len(np.unique(x[ok])))) if breaks is None else max(1, int(breaks))
        breaks = np.linspace(lo, hi, n + 1)
    else:
        breaks = np.sort(np.asarray(breaks, dtype=float))
        if breaks.size < 2:
            raise ValueError("plot: breaks must have at least two values")
    n = len(breaks) - 1
    # [a, b); but the last interval includes its upper limit
    i = np.minimum(np.digitize(x, breaks) - 1, n)
    i[x == breaks[-1]] = n - 1
    ok &= (i >= 0) & (i < n)
    cols = pick(n)
    labels = [f"{breaks[j]:.4g} – {breaks[j + 1]:.4g}" for j in range(n)]
    return [cols[j] if k else na for j, k in zip(i, ok)], {"labels": labels, "colors": cols}


def _plot_spatvector(
    v: SpatVector,
    *,
    y: Union[int, str, Sequence[Union[int, str]], None],
    col: Optional[Union[List[str], str]],
    legend: bool,
    axes: bool,
    alpha: float,
    main: Optional[Union[str, List[str]]],
    ax: Optional[Any],
    figsize: Optional[Tuple[float, float]],
    type: Optional[str] = None,
    zlim: Any = None,
    clamp: bool = False,
    levels: Optional[Sequence[Any]] = None,
    breaks: Any = None,
    na_color: Optional[str] = None,
    nc: Optional[int] = None,
    nr: Optional[int] = None,
    **kwargs: Any,
) -> Any:
    """Draw a :class:`SpatVector` from scratch (R ``terra::plot.SpatVector``).

    Geometry-aware: points → scatter, lines → polylines, polygons → filled
    polygons. When *y* identifies an attribute column the features are
    coloured by that attribute. Caller-supplied style kwargs (``edgecolor``,
    ``linewidth``, ``border``, ``lwd``, ``lty``, ``s``, ``cex``, ``pch`` ...) are
    applied to the painter; per-feature fills come from *y* / *col*.
    """
    import matplotlib.pyplot as plt

    if isinstance(y, (list, tuple, np.ndarray)):
        y = list(y)
        if len(y) != 1:
            nrows, ncols = _get_nrnc(nr, nc, len(y))
            fig, out = plt.subplots(
                nrows, ncols, figsize=figsize or (4 * ncols, 3.5 * nrows), squeeze=False)
            titles = list(main) if isinstance(main, (list, tuple)) else [main] * len(y)
            for i, ax_ in enumerate(out.flat):
                if i >= len(y):
                    ax_.set_visible(False)
                    continue
                _plot_spatvector(
                    v, y=y[i], col=col, legend=legend, axes=axes, alpha=alpha,
                    main=titles[i] if i < len(titles) and titles[i] else str(y[i]), ax=ax_,
                    figsize=None, type=type, zlim=zlim, clamp=clamp, levels=levels,
                    breaks=breaks, na_color=na_color, **kwargs)
            fig.tight_layout()
            return out
        y = y[0]

    gtype = v.type()
    if gtype not in ("points", "lines", "polygons"):
        raise ValueError(f"plot: unsupported SpatVector type {gtype!r}")

    colors, leg, name = None, None, ""
    if y is not None:
        from .values import _vect_values

        df = _vect_values(v)
        cols = [] if df is None else list(df.columns)
        if isinstance(y, str):
            name = y if y in cols else None
        else:
            name = cols[int(y)] if -len(cols) <= int(y) < len(cols) else None
        if name is None:
            raise ValueError(f"plot: there is no attribute {y!r}")
        values = df.iloc[:, cols.index(name)]
        colors, leg = _attribute_colors(
            values, col, type, breaks, levels, zlim, clamp, na_color)
    elif col is not None:
        colors = col

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=figsize or (6, 5))

    if gtype == "points":
        kw = _translate_kwargs(dict(kwargs), _R_TO_MPL_POINT, is_point=True)
        kw.setdefault("alpha", alpha)
        kw.setdefault("s", 20)
        if y is not None:
            kw.pop("color", None)
        kw.setdefault("color", "black" if colors is None else colors)
        _draw_points(ax, v, kw)
    elif gtype == "lines":
        kw = _translate_kwargs(dict(kwargs), _R_TO_MPL_LINE)
        kw.setdefault("alpha", alpha)
        kw.setdefault("linewidth", 1)
        if colors is not None:
            kw["color"] = colors
        kw.setdefault("color", "black")
        _draw_lines(ax, v, kw)
    else:
        # An explicit ``facecolor`` always wins.
        kw = _translate_kwargs(dict(kwargs), _R_TO_MPL_POLY)
        kw.setdefault("edgecolor", "black")
        kw.setdefault("linewidth", 0.5)
        kw.setdefault("alpha", alpha)
        kw.setdefault("facecolor", "lightgrey" if colors is None else colors)
        _draw_polygons(ax, v, kw)

    _setup_vector_axes(ax, v, axes)

    title = (main[0] if isinstance(main, (list, tuple)) else main) or ""
    if legend and leg is not None:
        if "labels" in leg:
            _add_class_legend(ax, leg["labels"], leg["colors"], title=title or name)
        else:
            _add_continuous_legend(
                ax, leg["cmap"], leg["norm"], digits=leg["digits"], title=title or name)
    elif title:
        ax.set_title(title, fontsize=9)
    return ax


def points(
    x: SpatVector,
    *,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """
    Add a points :class:`SpatVector` to an existing plot (R ``points``).

    This is a pure overlay: the points are drawn onto *ax* (or the current
    Axes when *ax* is omitted). To plot a SpatVector from scratch — with
    proper extent, aspect ratio, and optional fill colours — use
    ``plot``.

    R-style keyword aliases are honoured:

    * ``col`` → ``color``
    * ``cex`` → scaled into Matplotlib's scatter ``s`` (point area)
    * ``pch`` → ``marker`` (numeric pch codes are translated; strings pass through)
    * ``lwd`` → ``linewidth``

    Any other ``**kwargs`` are forwarded as-is to
    :func:`matplotlib.axes.Axes.scatter` so e.g. ``label=...``, ``zorder=...``
    work normally.
    """
    _reject_layout_kwargs("points", kwargs)
    if x.type() != "points":
        raise ValueError(
            f"points: SpatVector is of type {x.type()!r}, expected 'points'"
        )
    ax_ = _resolve_overlay_axes(ax)
    _draw_points(ax_, x, _translate_kwargs(dict(kwargs), _R_TO_MPL_POINT, is_point=True))
    # ``scatter`` already updates the axes data limits, so autoscale_view()
    # extends the view to include the new points when the axes is fresh
    # (no-op when the user has explicitly fixed xlim / ylim, e.g. after
    # ``r.plot(ax=ax)``).
    ax_.autoscale_view()
    return ax_


def lines(
    x: SpatVector,
    *,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """
    Add a lines or polygons :class:`SpatVector` to an existing plot as line
    segments (R ``lines``).

    Pure overlay (no figure / aspect setup); use ``plot`` to render a
    SpatVector from scratch. Point geometries are converted to lines in
    feature order (like R ``lines(SpatVector)`` → ``as.lines``). For polygon
    inputs each ring is drawn as a closed polyline (no fill); use
    ``polys`` if you want filled polygons.

    R-style keyword aliases:

    * ``col`` → ``color``
    * ``lwd`` → ``linewidth``
    * ``lty`` → ``linestyle``

    These can also be a list with a value for each geometry.

    Other ``**kwargs`` are forwarded to :meth:`matplotlib.axes.Axes.plot`.
    """
    _reject_layout_kwargs("lines", kwargs)
    gtype = x.type()
    if gtype == "points":
        from .coerce import as_lines
        x = as_lines(x)
        gtype = x.type()
    if gtype not in ("lines", "polygons"):
        raise ValueError(
            f"lines: SpatVector is of type {gtype!r}, expected 'lines' or 'polygons'"
        )
    ax_ = _resolve_overlay_axes(ax)
    _draw_lines(ax_, x, _translate_kwargs(dict(kwargs), _R_TO_MPL_LINE))
    ax_.autoscale_view()
    return ax_


def polys(
    x: SpatVector,
    *,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """
    Add a polygons :class:`SpatVector` to an existing plot (R ``polys``).

    Pure overlay onto *ax* (or the current Axes); use ``plot`` to draw
    polygons from scratch.

    R-style keyword aliases:

    * ``col``    → ``facecolor``
    * ``border`` → ``edgecolor``
    * ``lwd``    → ``linewidth``
    * ``lty``    → ``linestyle``
    * ``alpha``  → ``alpha``

    These can also be a list with a value for each polygon.

    Pass ``facecolor='none'`` (or ``col='none'``) for outlines only. Other
    ``**kwargs`` are forwarded to :class:`matplotlib.patches.PathPatch`.
    """
    _reject_layout_kwargs("polys", kwargs)
    if x.type() != "polygons":
        raise ValueError(
            f"polys: SpatVector is of type {x.type()!r}, expected 'polygons'"
        )
    ax_ = _resolve_overlay_axes(ax)
    plot_kw = _translate_kwargs(dict(kwargs), _R_TO_MPL_POLY)
    plot_kw.setdefault("facecolor", "none")
    plot_kw.setdefault("edgecolor", "black")
    _draw_polygons(ax_, x, plot_kw)
    # ``Axes.add_patch`` does not always extend ``dataLim`` for polygons,
    # so push the extent in explicitly and then ``autoscale_view()`` so a
    # blank axes ends up showing the polygons. (No-op when the caller has
    # already set explicit xlim / ylim, e.g. after ``r.plot(ax=ax)``.)
    e = _vector_extent(x)
    if e is not None and x.nrow() > 0:
        ax_.update_datalim([(e[0], e[2]), (e[1], e[3])])
        ax_.autoscale_view()
    return ax_


# R ``text()`` aliases. ``cex`` is special-cased: matplotlib's ``ax.text``
# wants ``fontsize`` (in points), so we multiply the rcParams default.
_R_TO_MPL_TEXT: Dict[str, str] = {
    "col": "color",
    "cex": "_cex",
    "family": "family",
    "srt": "rotation",
    "adj": "_adj",
}


def _resolve_text_labels(
    x: SpatVector,
    labels: Union[str, int, Sequence[Any], None],
) -> List[str]:
    """Resolve the *labels* argument of ``text`` to a list of strings,
    one per feature, mirroring R ``terra::text``."""
    n = int(x.nrow())
    if labels is None:
        return [str(i) for i in range(n)]
    if isinstance(labels, (str, int)):
        try:
            from .values import _vect_values
            df = _vect_values(x)
        except Exception:
            df = None
        cols = list(df.columns) if df is not None and hasattr(df, "columns") else []
        col_name: Optional[str] = None
        if isinstance(labels, str):
            if labels in cols:
                col_name = labels
        else:  # int → column index
            if cols and 0 <= int(labels) < len(cols):
                col_name = cols[int(labels)]
        if col_name is not None:
            return [str(v) for v in df[col_name].tolist()]
        # Fall through: treat scalar as a literal label repeated n times.
        return [str(labels)] * n
    return [str(v) for v in labels]


def _fit_labels(x: SpatVector, artists: List[Any], ax: Any, border: float) -> None:
    """Move labels that do not fit inside their polygon"""
    from .._wrap import wrap
    import spat

    ax.figure.canvas.draw()  # the size of the text depends on the size of the map
    to_data = ax.transData.inverted()
    pad = 2 * border * ax.figure.dpi / 72
    x = wrap(x).copy()
    x.crs = "local"  # use planar geometry
    for i, a in enumerate(artists):
        e = a.get_window_extent()
        (x0, y0), (x1, y1) = to_data.transform([(e.x0 - pad, e.y0 - pad), (e.x1 + pad, e.y1 + pad)])
        box = spat.ext(min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)).as_polygons(crs="local")
        p = x[[i]]
        if not _contains(p, box):
            a.set_position(_widest_location(p, a.get_position()))


def _contains(a: Any, b: Any) -> bool:
    return bool(np.asarray(a.relate(b, "contains")).any())


def _widest_location(p: Any, start: Any) -> Any:
    """
    A central location in the widest part of a polygon: the centroid of what is
    left after shrinking the polygon until its convex hull fits inside it.
    """
    import spat

    def xy(v):
        return tuple(float(i) for i in v.crds()[0][:2])

    def area(v):
        return np.asarray(v.expanse(transform=False), dtype=float)

    outer = p.fill_holes()
    if _contains(outer, p.hull("convex")):
        c = p.centroids()
        if _contains(p, c):
            return xy(c)
    low, high = 0.0, float(np.sqrt(area(p)[0] / np.pi))
    tol = 0.05 * high
    found = last = None
    for _ in range(8):
        if high - low <= tol:
            break
        mid = (low + high) / 2
        b = p.buffer(-mid)
        if b.nrow == 0 or not np.nansum(area(b)) > 0:
            high = mid
            continue
        b = b.disagg()
        last = b[[int(np.argmax(area(b)))]]
        if _contains(outer, last.hull("convex")):
            found, high = last, mid
        else:
            low = mid
    inner = found if found is not None else last
    out = start
    if inner is not None:
        for inside in (False, True):
            c = inner.centroids(inside=inside)
            if _contains(p, c):
                out = xy(c)
                break
    if not _contains(p, spat.vect(np.array([out], dtype=float), type="points", crs="local")):
        out = xy(p.centroids(inside=True))
    return out


def text(
    x: SpatVector,
    labels: Union[str, int, Sequence[Any], None] = None,
    *,
    ax: Any = None,
    halo: bool = False,
    hc: str = "white",
    hw: float = 0.1,
    inside: bool = False,
    fit: bool = False,
    jitter: float = 0,
    **kwargs: Any,
) -> Any:
    """Add labels to features of a :class:`SpatVector` (R ``terra::text``).

    Pure overlay: labels are drawn at feature centroids onto *ax* (or the
    current Axes). Use ``plot`` to draw the geometry first.

    Args:
        x: SpatVector (any geometry type). Labels are placed at centroids.
        labels: What to label features with. May be:

            * ``None`` — feature index (0-based).
            * column name (``str``) or column index (``int``) — values from
              that attribute column.
            * sequence — used as-is (must have ``nrow(x)`` entries).

        ax: Existing matplotlib ``Axes``. Defaults to the current Axes.
        halo: If True, draw a contrasting outline around each label.
        hc: Halo (outline) colour.
        hw: Halo (outline) line width in points.
        inside: Use a location that is inside the polygon (or on the line),
            also if the centroid is not.
        fit: For polygons: if a label does not fit inside the polygon at its
            initial location, move it to the widest part of the polygon.
        jitter: Random offset factor applied to each centroid (fraction of
            the data range), useful when many labels overlap. ``0`` (default)
            disables.
        **kwargs: Forwarded to :func:`matplotlib.axes.Axes.text`. R-style
            aliases are honoured: ``col``→``color``, ``cex``→``fontsize``
            (relative to the default), ``srt``→``rotation``, ``family``,
            ``adj``→``ha`` / ``va``.
    """
    _reject_layout_kwargs("text", kwargs)
    ax_ = _resolve_overlay_axes(ax)

    # Centroids of every feature.
    cv = x.point_on_surface(False) if inside else x.centroid(False)
    raw = list(cv.get_geometry())
    if not raw or len(raw) < 4 or len(raw[2]) == 0:
        return ax_
    cx = np.asarray(raw[2], dtype=float)
    cy = np.asarray(raw[3], dtype=float)

    if jitter and jitter > 0:
        rng = np.random.default_rng()
        rx = (cx.max() - cx.min()) * float(jitter)
        ry = (cy.max() - cy.min()) * float(jitter)
        cx = cx + rng.uniform(-rx, rx, size=cx.shape)
        cy = cy + rng.uniform(-ry, ry, size=cy.shape)

    label_strs = _resolve_text_labels(x, labels)
    if len(label_strs) != cx.size:
        # ``centroid`` collapses multi-part features into a single point per
        # feature, so the lengths should match. If they don't (e.g. caller
        # passed a too-short labels sequence) recycle.
        label_strs = [label_strs[i % len(label_strs)] for i in range(cx.size)]

    # Translate R kwargs.
    plot_kw = _translate_kwargs(dict(kwargs), _R_TO_MPL_TEXT)
    cex = plot_kw.pop("_cex", None)
    if cex is not None:
        import matplotlib as _mpl
        base = float(plot_kw.pop("fontsize", _mpl.rcParams["font.size"]))
        plot_kw["fontsize"] = float(cex) * base
    adj = plot_kw.pop("_adj", None)
    if adj is not None:
        # R ``adj`` is (horiz, vert) in [0..1]; matplotlib uses ha/va keywords.
        if isinstance(adj, (list, tuple)) and len(adj) >= 2:
            ha_map = {0: "left", 0.5: "center", 1: "right"}
            va_map = {0: "bottom", 0.5: "center", 1: "top"}
            plot_kw.setdefault("ha", ha_map.get(adj[0], "center"))
            plot_kw.setdefault("va", va_map.get(adj[1], "center"))
    plot_kw.setdefault("ha", "center")
    plot_kw.setdefault("va", "center")

    # Optional halo via matplotlib path effects.
    path_effects = None
    if halo and hw and hw > 0:
        from matplotlib import patheffects as _pe
        path_effects = [
            _pe.Stroke(linewidth=float(hw) * 2, foreground=hc),
            _pe.Normal(),
        ]

    artists = []
    for i, lab in enumerate(label_strs):
        artist = ax_.text(float(cx[i]), float(cy[i]), lab, **plot_kw)
        if path_effects is not None:
            artist.set_path_effects(path_effects)
        artists.append(artist)

    if fit and x.type() == "polygons" and len(artists) == x.nrow():
        _fit_labels(x, artists, ax_, float(hw) if path_effects is not None else 0.0)

    return ax_
