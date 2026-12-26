"""
Tests ported from inst/tinytest/test_global.R
"""
import numpy as np
import pytest
import spat

from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def elev():
    """elev.tif with the first 50 rows set to NA"""
    r = spat.rast(skip_if_missing_inst_ex("elev.tif"))
    v = r.values()
    v[: 50 * r.ncol] = np.nan
    return r.set_values(v)


@pytest.mark.parametrize("fun,expected", [
    ("sum",   717627.0),
    ("mean",  304.33715),
    ("min",   141.0),
    ("max",   432.0),
    ("sd",    48.40079),
])
def test_global_statistic(elev, fun, expected):
    g = elev.global_(fun, na_rm=True)
    assert g.shape == (1, 1)
    assert g.iloc[0, 0] == pytest.approx(expected, rel=1e-6)
    assert np.isnan(elev.global_(fun).iloc[0, 0])


def test_global_multiple(elev):
    g = spat.rast([elev, elev * 2]).global_(["min", "max"], na_rm=True)
    np.testing.assert_array_equal(g, [[141, 432], [282, 864]])
