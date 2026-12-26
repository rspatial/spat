"""
Tests ported from inst/tinytest/test_weighted-mean.R
"""
import math
import numpy as np
import pytest
import spat


def _vals(r):
    return r.values(mat=False)


def test_weighted_mean_matches_numpy():
    """
    terra::weighted.mean(xt, wt, na.rm=TRUE) should equal
    numpy's manual weighted mean with na_rm.
    """
    # Build single-layer rasters with uniform values
    x = spat.rast(nrows=10, ncols=10, xmin=0, xmax=10)
    x = x.set_values(1.0)
    y = spat.rast(nrows=10, ncols=10, xmin=0, xmax=10)
    y = y.set_values(2.0)
    z = spat.rast(nrows=10, ncols=10, xmin=0, xmax=10)
    z = z.set_values(3.0)

    # weights raster: layers with values 1, 2, 3
    wt = spat.rast([x, y, z])

    # data raster: layers 1, 2, NA-at-cell-1
    vals = _vals(z).copy()
    vals[0] = float("nan")
    xt = spat.rast([x, y, z.set_values(vals)])

    wm = xt.weighted_mean(wt, na_rm=True)
    terra_wm = float(np.nanmin(_vals(wm)))

    # stats::weighted.mean(x=c(1,2,NA), w=1:3, na.rm=TRUE) = (1*1 + 2*2)/(1+2) = 5/3
    stats_wm = (1 * 1 + 2 * 2) / (1 + 2)

    assert terra_wm == pytest.approx(stats_wm, rel=1e-5)


