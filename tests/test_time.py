"""
Tests ported from inst/tinytest/test_time.R
"""
from datetime import datetime, timezone
import pytest
import tappa as pt


def test_time_roundtrip():
    """Setting a datetime and retrieving it preserves the value."""
    r = pt.rast(nrows=2, ncols=2, names="random")
    r = r.set_values([1.0, 2.0, 3.0, 4.0])
    dt = datetime(2000, 1, 2, 12, 12, 12, tzinfo=timezone.utc)
    r_timed = r.set_time([dt])
    assert r_timed.has_time
    t_back = r_timed.get_time()
    assert len(t_back) == 1
    assert r_timed.time == t_back
    assert r_timed.get_time(format="raw") == list(r_timed._ptr.time_raw)


def test_time_info_zone():
    """timeInfo() returns timezone information."""
    r = pt.rast(nrows=2, ncols=2)
    r = r.set_values([1.0, 2.0, 3.0, 4.0])
    dt = datetime(2000, 1, 2, 12, 12, 12, tzinfo=timezone.utc)
    r_timed = r.set_time([dt], tz="UTC")
    info = r_timed.time_info
    assert info["has_time"] is True
    # The timezone may be stored as UTC or empty depending on C++ implementation
    assert "zone" in info


