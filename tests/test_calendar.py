"""Time and calendars: the bindings that depend on SpatRaster::setTime and ::apply"""
from datetime import date

import numpy as np
import pytest

import spat


@pytest.fixture
def r():
    x = spat.rast(nrows=2, ncols=2, nlyrs=3)
    return x.set_values(np.tile([1.0, 2.0, 6.0], (4, 1)))


def test_set_time_without_calendar(r):
    d = [date(2020, 1, 31), date(2020, 2, 29), date(2020, 3, 1)]
    r.time = d
    assert list(r.time) == d
    assert r._ptr.calendar == ""


def test_tapp_builtin_function(r):
    x = r.tapp([0, 0, 1], "mean")
    assert np.allclose(x.values(), np.tile([1.5, 6.0], (4, 1)))


def test_other_calendar(r):
    p = r._ptr.deepcopy()
    parts = [2001, 1, 30, 0, 0, 0, 2001, 2, 30, 0, 0, 0, 2001, 3, 1, 0, 0, 0]
    tm = p.dates_to_time(parts, "360_day")
    assert p.setTime(tm, "days", "UTC", "360_day")
    assert p.calendar == "360_day"
    got = np.array(p.getTimeParts()).reshape(-1, 7)
    assert got[:, :3].tolist() == [[2001, 1, 30], [2001, 2, 30], [2001, 3, 1]]
    assert got[:, 6].tolist() == [30, 60, 61]
    # time() has dates of the standard calendar; February 30 does not exist
    x = type(r)(p)
    assert list(x.time) == [date(2001, 1, 30), date(2001, 2, 28), date(2001, 3, 1)]


def test_tapp_calendar_function(r):
    """The same dates with a built-in and with a Python function"""
    p = r._ptr.deepcopy()
    assert p.setTimeText(["2000-02-29", "2000-02-30", "2000-02-30"], "days", "360_day")
    x = type(r)(p)
    a, b = x.tapp("days", "sum"), x.tapp("days", lambda i: i.sum())
    assert a.names == b.names == ["d_2000-02-29", "d_2000-02-30"]
    assert a.get_time("text") == b.get_time("text") == ["2000-02-29", "2000-02-30"]
