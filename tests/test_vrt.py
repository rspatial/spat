"""
Tests ported from inst/tinytest/test_vrt.R

Covers VRT creation via sprc.vrt().
"""
import pytest

pytest.importorskip("tappa._terra")

import tappa as pt


# https://github.com/rspatial/terra/issues/1410
class TestVrt:

    def test_vrt_separate(self, tmp_path):
        """VRT with -separate combines two single-layer rasters into 2 layers."""
        r = pt.rast(ncols=100, nrows=100)
        r = r.set_values([float(i + 1) for i in range(int(r.ncell))])
        r2 = r * 2

        f1 = str(tmp_path / "r1.tif")
        f2 = str(tmp_path / "r2.tif")
        r.write(f1)
        r2.write(f2)

        vrt_file = str(tmp_path / "test.vrt")
        rc = pt.sprc([f1, f2])
        vrt_path = rc.vrt(options=["-separate"], filename=vrt_file, overwrite=True, return_filename=True)
        x = pt.rast(vrt_path)

        assert x.nlyr == 2
