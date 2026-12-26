"""
Tests ported from inst/tinytest/test_crosstab.R
"""
import numpy as np
import pytest
import tappa as pt


class TestCrosstab:
    def setup_method(self):
        np.random.seed(2)
        r = pt.rast(nrows=10, ncols=10)
        v = np.random.choice(np.arange(1, 6), size=100)
        r = r.set_values(v.astype(float))
        np.random.seed(3)
        s = pt.rast(nrows=10, ncols=10)
        s = s.set_values(np.random.choice(np.arange(1, 4), size=100).astype(float))
        rs = pt.rast([r, s])
        self.r = r
        self.s = s
        self.rs = rs

    def test_crosstab_sum_equals_ncell(self):
        ct = self.rs.crosstab()
        assert sum(ct.values.ravel()) == 100

    def test_crosstab_long_ncol(self):
        ct_long = self.rs.crosstab(long=True)
        import pandas as pd

        assert isinstance(ct_long, pd.DataFrame)
        assert ct_long.shape[1] == 3

    def test_crosstab_long_sum(self):
        ct_long = self.rs.crosstab(long=True)
        assert ct_long.iloc[:, 2].sum() == 100


