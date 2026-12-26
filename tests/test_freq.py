"""
Tests ported from inst/tinytest/test_freq.R
"""
from collections import Counter

import numpy as np
import tappa as pt


class TestFreq:
    def setup_method(self):
        np.random.seed(2)
        r = pt.rast(nrows=10, ncols=10)
        vals = np.random.choice(np.arange(1, 6), size=100)
        self.r = r.set_values(vals.astype(float))
        self.vals = vals

    def test_freq_returns_dataframe(self):
        import pandas as pd

        f = self.r.freq()
        assert isinstance(f, pd.DataFrame)

    def test_freq_columns(self):
        f = self.r.freq()
        assert list(f.columns) == ["layer", "value", "count"]

    def test_freq_counts_match(self):
        f = self.r.freq()
        tbl = Counter(self.vals.tolist())
        f_sorted = f.sort_values("value").reset_index(drop=True)
        expected_vals = sorted(tbl.keys())
        expected_counts = [tbl[v] for v in expected_vals]
        np.testing.assert_array_equal(f_sorted["value"].astype(int).tolist(), expected_vals)
        np.testing.assert_array_equal(f_sorted["count"].tolist(), expected_counts)

    def test_freq_value_filter(self):
        tbl = Counter(self.vals.tolist())
        f = self.r.freq(value=5)
        assert f["count"].iloc[0] == tbl[5]


