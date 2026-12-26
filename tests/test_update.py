"""
Tests for spat.update — on-disk metadata and cell-value updates.

Covers:
  - update cell values (single layer, multi-layer, specific layer, broadcast)
  - update metadata (names, crs, extent)
  - in-memory raster warning
"""
import math
import warnings

import numpy as np
import pytest
import spat

pytest.importorskip("spat._terra")


class TestUpdateValues:

    def test_single_layer(self, tmp_path):
        """Update specific cells in a single-layer raster."""
        r = spat.rast(nrows=10, ncols=10)
        r = r.set_values(list(range(1, 101)))
        f = str(tmp_path / "r1.tif")
        x = r.write(f)

        x.update(cells=[0, 49, 99], values=[999, 888, 777])
        y = spat.rast(f)
        v = y.values()
        assert v[0, 0] == 999
        assert v[49, 0] == 888
        assert v[99, 0] == 777
        assert v[1, 0] == 2  # unchanged

    def test_all_layers_broadcast(self, tmp_path):
        """Same values broadcast to all layers."""
        r = spat.rast(nrows=5, ncols=5, nlyrs=3)
        r = r.set_values(np.arange(1, 76, dtype=float).tolist())
        f = str(tmp_path / "r2.tif")
        x = r.write(f, datatype="FLT4S")

        x.update(cells=[0, 12], values=[-5, -10])
        y = spat.rast(f)
        v = y.values()
        assert np.all(v[0, :] == -5)
        assert np.all(v[12, :] == -10)
        assert v[1, 0] == 2  # unchanged

    def test_specific_layer(self, tmp_path):
        """Update only layer 2 of a 3-layer raster."""
        r = spat.rast(nrows=5, ncols=5, nlyrs=3)
        r = r.set_values(np.arange(1, 76, dtype=float).tolist())
        f = str(tmp_path / "r3.tif")
        x = r.write(f, datatype="FLT4S")

        x.update(cells=[0, 24], values=[0, 0], layer=1)
        y = spat.rast(f)
        v = y.values()
        assert list(v[0, :])  == [1, 0, 51]
        assert list(v[24, :]) == [25, 0, 75]

    def test_per_layer_values(self, tmp_path):
        """Provide cs*nlyrs values in layer-major order."""
        r = spat.rast(nrows=5, ncols=5, nlyrs=2)
        r = r.set_values(np.arange(1, 51, dtype=float).tolist())
        f = str(tmp_path / "r4.tif")
        x = r.write(f, datatype="FLT4S")

        x.update(cells=[0, 1], values=[100, 200, 300, 400])
        y = spat.rast(f)
        v = y.values()
        assert list(v[0, :]) == [100, 300]
        assert list(v[1, :]) == [200, 400]

    def test_single_value_broadcast(self, tmp_path):
        """A single value is recycled to all cells and layers."""
        r = spat.rast(nrows=5, ncols=5)
        r = r.set_values(np.arange(1, 26, dtype=float).tolist())
        f = str(tmp_path / "r5.tif")
        x = r.write(f, datatype="FLT4S")

        x.update(cells=[0, 1, 2, 3, 4], values=[0])
        y = spat.rast(f)
        v = y.values()
        assert np.all(v[:5, 0] == 0)
        assert v[5, 0] == 6  # unchanged

    def test_nan_to_nodata(self, tmp_path):
        """NaN values are written as NoData."""
        r = spat.rast(nrows=5, ncols=5)
        r = r.set_values(np.arange(1, 26, dtype=float).tolist())
        f = str(tmp_path / "r6.tif")
        x = r.write(f, datatype="FLT4S")

        x.update(cells=[0, 12], values=[float("nan"), float("nan")])
        y = spat.rast(f)
        v = y.values()
        assert math.isnan(v[0, 0])
        assert math.isnan(v[12, 0])


class TestUpdateMeta:

    def test_update_names(self, tmp_path):
        """Band names persist after update(names=True)."""
        r = spat.rast(nrows=5, ncols=5, nlyrs=2)
        r = r.set_values(np.arange(1, 51, dtype=float).tolist())
        f = str(tmp_path / "meta1.tif")
        x = r.write(f, datatype="FLT4S")

        x.names = ["A", "B"]
        x.update(names=True)
        y = spat.rast(f)
        assert list(y.names) == ["A", "B"]

    def test_update_crs(self, tmp_path):
        """CRS persists after update(crs=True)."""
        r = spat.rast(nrows=5, ncols=5)
        r = r.set_values(list(range(1, 26)))
        f = str(tmp_path / "meta2.tif")
        x = r.write(f)

        x.crs = "+proj=utm +zone=1"
        x.update(crs=True)
        y = spat.rast(f)
        assert "UTM zone 1N" in y.crs

    def test_update_extent(self, tmp_path):
        """Extent persists after update(extent=True)."""
        r = spat.rast(nrows=5, ncols=5, xmin=0, xmax=5, ymin=0, ymax=5)
        r = r.set_values(list(range(1, 26)))
        f = str(tmp_path / "meta3.tif")
        x = r.write(f)

        x.extent = spat.ext(-1, 6, -1, 6)
        x.update(extent=True)
        y = spat.rast(f)
        assert y.extent.vector[0] == pytest.approx(-1.0)


class TestUpdateInMemory:

    def test_in_memory_values_warns(self):
        """update() on in-memory raster issues a warning."""
        r = spat.rast(nrows=5, ncols=5)
        r = r.set_values(list(range(1, 26)))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r.update(cells=[0], values=[99])
            assert any("in-memory" in str(warning.message) for warning in w)

    def test_in_memory_meta_warns(self):
        """update(names=True) on in-memory raster issues a warning."""
        r = spat.rast(nrows=5, ncols=5)
        r = r.set_values(list(range(1, 26)))
        r.names = ["test"]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r.update(names=True)
            assert any("in-memory" in str(warning.message) for warning in w)
