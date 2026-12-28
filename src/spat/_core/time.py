"""
time.py — time metadata for SpatRaster layers.
"""
from __future__ import annotations
from datetime import date, datetime, timedelta, timezone, tzinfo
from math import floor, isnan
from typing import List, Optional, Union

from .._terra import SpatRaster
from ._helpers import messages

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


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

def _zone(name: str) -> tzinfo:
    """A time zone; UTC if the name is not known"""
    if name in ("", "UTC", "GMT"):
        return timezone.utc
    from zoneinfo import ZoneInfo
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        return timezone.utc


def _utc(seconds: float, zone: tzinfo = timezone.utc) -> datetime:
    # not fromtimestamp: that fails for dates before 1970 on Windows
    return (_EPOCH + timedelta(seconds=float(seconds))).astimezone(zone)


def time_offset(x: SpatRaster) -> List[float]:
    """
    The seconds between local time and UTC, for each layer; or an empty list
    for UTC. The time zone data are not available in C++.
    """
    zone = _zone(str(x.timezone))
    if zone is timezone.utc or x.timestep != "seconds":
        return []
    out = []
    for v in x.time_raw:
        try:
            out.append(_utc(v, zone).utcoffset().total_seconds())
        except (OverflowError, ValueError):
            out.append(0.0)
    return out


def get_time(
    x: SpatRaster,
    format: str = "",
) -> Union[List[datetime], List[date], List[float], List[int], List[str]]:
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
        - ``"text"`` — return strings, with the dates of the calendar that is
          used by the data (such as "360_day").

    Returns
    -------
    list
    """
    if not x.hasTime:
        return [None] * x.nlyr()

    step = str(x.timestep) or "raw"
    format = format or step
    if format not in ("seconds", "days", "months", "years", "yearmonths", "raw", "text"):
        raise ValueError(f"[get_time] not a valid time format: {format!r}")
    if format == "raw":
        return list(x.time_raw)
    if format == "seconds" and step == "days":  # the start of the day
        return [None if d is None else datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
                for d in get_time(x, "days")]
    # use a copy, because an error message would stay with the object
    x = x.geometry(x.nlyr(), False, True, False, False)
    offset = time_offset(x)
    if format == "text":
        txt = x.timeText(step, offset)
        messages(x, "get_time")
        return [i or None for i in txt]
    v = x.timeValues(format, offset)
    messages(x, "get_time")

    def convert(i):
        if isnan(i):
            return None
        try:
            if format == "seconds":
                return _utc(i, zone)
            if format == "days":
                return date(1970, 1, 1) + timedelta(days=i)
        except OverflowError:  # not between the years 1 and 9999
            return None
        return i if format == "yearmonths" else int(i)

    zone = _zone(str(x.timezone))
    return [convert(i) for i in v]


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
        Timezone string (e.g. ``"UTC"``). Datetimes that do not have a time zone
        are local times in this zone.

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

    offset: List[float] = []
    if all(isinstance(v, (int, float, np.number)) and not isinstance(v, np.timedelta64)
           for v in value):
        v = [float(i) for i in value]
        kind = tstep if tstep in ("seconds", "days") else "number"
        if tstep in ("months", "years", "yearmonths"):
            v = [float(floor(i)) for i in v]
        if tstep in ("months", "yearmonths") and any(not 1 <= i % 100 <= 12 for i in v):
            raise ValueError("months should be between 1 and 12")
    else:
        only_date = True
        zone = _zone(tz)
        v = []
        for i in value:
            if isinstance(i, np.datetime64):
                unit = np.datetime_data(i.dtype)[0]
                only_date = only_date and unit in ("D", "W", "M", "Y")
                i = pd.Timestamp(i).to_pydatetime()
            elif isinstance(i, datetime):  # and pandas.Timestamp
                only_date = False
            elif isinstance(i, date):
                i = datetime(i.year, i.month, i.day)
            else:
                raise TypeError(f"cannot use a {type(i).__name__} as time")
            v.append(i)
        step = tstep or ("days" if only_date else "seconds")
        if only_date or step == "days":
            kind = "days"
            v = [float((i.date() - _EPOCH.date()).days) for i in v]
            if step == "seconds":  # the start of the day
                kind, v = "seconds", [i * 86400 for i in v]
        else:
            kind = "seconds"
            v = [i if i.tzinfo is not None else i.replace(tzinfo=zone) for i in v]
            offset = [i.utcoffset().total_seconds() for i in v]
            v = [(i - _EPOCH).total_seconds() for i in v]
        tstep = step
    if kind == "seconds" or tstep in ("", "raw"):
        v = [float(round(i)) for i in v]
    xc.setTimeValues(v, kind, tstep, tz, "", offset)
    return messages(xc, "set_time")
