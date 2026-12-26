"""
time.py — time metadata for SpatRaster layers.
"""
from __future__ import annotations
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional, Union

from .._terra import SpatRaster


# ---------------------------------------------------------------------------
# has_time / time_info
# ---------------------------------------------------------------------------



def has_time(x: SpatRaster) -> bool:
    """Return True if *x* has time metadata."""
    return bool(x.hasTime)


def time_info(x: SpatRaster) -> dict:
    """
    Return a dict describing the time metadata of *x*.

    Returns
    -------
    dict with keys ``"has_time"``, ``"step"``, and ``"zone"``.
    """
    has = bool(x.hasTime)
    if has:
        step = str(x.timestep) if hasattr(x, "timestep") else ""
        zone = str(x.timezone) if hasattr(x, "timezone") else "UTC"
        if step != "seconds":
            zone = ""
    else:
        step, zone = "", ""
    return {"has_time": has, "step": step, "zone": zone}


# ---------------------------------------------------------------------------
# get time
# ---------------------------------------------------------------------------

def get_time(
    x: SpatRaster,
    format: str = "",
) -> Union[List[datetime], List[date], List[float], List[int]]:
    """
    Return the time values associated with each layer.

    This mirrors R's ``time(x)``. ``SpatRaster.time()`` calls this with the
    same arguments; use ``time_raw`` for internal seconds since 1970-01-01
    (``SpatTime_t``) values.

    Parameters
    ----------
    x : SpatRaster
    format : str
        How to format the output:

        - ``""`` — use the stored time step (default).
        - ``"seconds"`` — return datetime objects.
        - ``"days"`` — return date objects.
        - ``"months"`` — return month integers (1–12).
        - ``"years"`` — return year integers.
        - ``"yearmonths"`` — return year + (month-1)/12 floats.
        - ``"raw"`` — return raw numeric seconds-since-epoch.

    Returns
    -------
    list
    """
    if not x.hasTime:
        return [None] * x.nlyr()

    raw = list(x.time_raw)
    tstep = str(x.timestep) if hasattr(x, "timestep") else "seconds"
    tz_str = str(x.timezone) if hasattr(x, "timezone") else "UTC"
    if not tz_str:
        tz_str = "UTC"

    if format == "" or format is None:
        format = tstep
    if format == "raw":
        return list(raw)

    # Convert raw seconds → datetime objects
    def _to_dt(v):
        try:
            # not fromtimestamp: that fails for dates before 1970 on Windows
            return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=float(v))
        except (OSError, OverflowError, ValueError):
            return None

    dts = [_to_dt(v) for v in raw]

    if format == "seconds":
        return dts
    elif format == "days":
        return [d.date() if d is not None else None for d in dts]
    elif format == "months":
        return [d.month if d is not None else None for d in dts]
    elif format == "years":
        return [d.year if d is not None else None for d in dts]
    elif format == "yearmonths":
        return [
            d.year + (d.month - 1) / 12.0 if d is not None else None
            for d in dts
        ]
    else:
        return dts


# ---------------------------------------------------------------------------
# set time
# ---------------------------------------------------------------------------

def set_time(
    x: SpatRaster,
    value: Optional[Union[List, None]],
    tstep: str = "",
    tz: str = "UTC",
) -> SpatRaster:
    """
    Set time metadata on a copy of *x*.

    Parameters
    ----------
    x : SpatRaster
    value : sequence of datetime, date, numpy.datetime64, or numbers; or None
        Time values for each layer. ``None`` removes the time. Numbers are used
        "raw", unless *tstep* is "seconds" or "days" (since 1970-01-01),
        "months" (1 to 12), "years", or "yearmonths" (such as 202403).
    tstep : str
        Time step: ``"seconds"``, ``"days"``, ``"months"``, ``"years"``,
        ``"yearmonths"``, or ``""`` (auto).
    tz : str
        Timezone string (e.g. ``"UTC"``).

    Returns
    -------
    SpatRaster
    """
    xc = x.deepcopy() if hasattr(x, 'deepcopy') else x

    if value is None:
        xc.setTime([], "remove", "")
        return xc

    import numpy as np
    import pandas as pd

    steps = ("", "seconds", "days", "months", "years", "yearmonths", "raw")
    if tstep not in steps:
        raise ValueError(f"tstep must be one of: {', '.join(steps[1:])}")
    value = list(value)
    if len(value) != xc.nlyr():
        raise ValueError("len(value) must equal nlyr(x)")
    if any(isinstance(v, str) for v in value):
        raise TypeError("time values cannot be strings; use dates, datetimes, or numbers")
    missing = [bool(pd.isna(v)) for v in value]
    if all(missing):
        xc.setTime([], "remove", "")
        return xc
    if any(missing):
        raise ValueError("time values cannot be missing (unless they are all missing)")

    def middle(year, month):
        """the middle of a month, as in R"""
        return datetime(int(year), int(month), 15, 12, tzinfo=timezone.utc)

    if all(isinstance(v, (int, float, np.number)) and not isinstance(v, np.timedelta64)
           for v in value):
        v = [float(i) for i in value]
        step = tstep or "raw"
        if step == "years":
            dts = [middle(i, 6) for i in v]
        elif step in ("months", "yearmonths"):
            ym = [divmod(int(i), 100) for i in v] if step == "yearmonths" else \
                [(1970, int(i)) for i in v]
            if any(not 1 <= m <= 12 for _, m in ym):
                raise ValueError("months should be between 1 and 12")
            dts = [middle(y, m) for y, m in ym]
        else:
            dts = None
            seconds = [i * 86400 for i in v] if step == "days" else v
    else:
        only_date = True
        dts = []
        for v in value:
            if isinstance(v, np.datetime64):
                unit = np.datetime_data(v.dtype)[0]
                only_date = only_date and unit in ("D", "W", "M", "Y")
                v = pd.Timestamp(v).to_pydatetime()
            elif isinstance(v, datetime):  # and pandas.Timestamp
                only_date = False
            elif isinstance(v, date):
                v = datetime(v.year, v.month, v.day)
            else:
                raise TypeError(f"cannot use a {type(v).__name__} as time")
            dts.append(v if v.tzinfo is not None else v.replace(tzinfo=timezone.utc))
        step = tstep or ("days" if only_date else "seconds")
        if step == "years":
            dts = [middle(v.year, 6) for v in dts]
        elif step == "months":
            dts = [middle(1970, v.month) for v in dts]
        elif step == "yearmonths":
            dts = [middle(v.year, v.month) for v in dts]
        elif step == "days":
            dts = [datetime(v.year, v.month, v.day, tzinfo=timezone.utc) for v in dts]
    if dts is not None:
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        seconds = [(v - epoch).total_seconds() for v in dts]
    if not xc.setTime([int(round(i)) for i in seconds], step, tz):
        raise RuntimeError("could not set time metadata")
    return xc
