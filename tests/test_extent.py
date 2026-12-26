"""
Tests ported from inst/tinytest/test_extent.R
"""
import spat


def test_intersect_disjoint_extents_is_none():
    """Intersection of disjoint extents returns None."""
    a = spat.ext(0, 10, 0, 10)
    b = spat.ext(100, 101, 100, 101)
    result = a.intersect(b)
    assert result is None


