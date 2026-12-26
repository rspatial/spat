"""All indices (cells, rows, columns, layers, geometries, ...) start at 0."""
import numpy as np
import pytest

import tappa as pt
from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def lux():
    return pt.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def grid():
    return pt.rast(nrows=2, ncols=3, vals=[5, 6, 7, 8, 9, 10])


def vals(r):
    return pt.values(r).ravel()


def test_init(grid):
    np.testing.assert_array_equal(vals(pt.init(grid, "cell")), np.arange(6))
    np.testing.assert_array_equal(vals(pt.init(grid, "row")), [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(vals(pt.init(grid, "col")), [0, 1, 2, 0, 1, 2])


def test_cells_agree(grid):
    k = pt.cells(grid)
    np.testing.assert_array_equal(k, vals(pt.init(grid, "cell")))
    np.testing.assert_array_equal(pt.as_data_frame(grid, cells=True)["cell"], k)
    np.testing.assert_array_equal([grid[int(i)][0] for i in k], vals(grid))


def test_match(grid):
    m = vals(pt.match_rast(grid, [7, 5]))
    np.testing.assert_array_equal(m, [1, np.nan, 0, np.nan, np.nan, np.nan])


def test_select_range(grid):
    s = pt.rast([grid, grid * 10, grid * 100])
    i = pt.rast(nrows=2, ncols=3, vals=[0, 1, 2, 0, 3, np.nan])
    np.testing.assert_array_equal(
        vals(pt.selectRange(s, i)), [5, 60, 700, 8, np.nan, np.nan])


def test_update(grid, tmp_path):
    f = str(tmp_path / "x.tif")

    def new():
        return pt.write(pt.rast([grid, grid * 10]), f, overwrite=True)

    pt.update(new(), cells=[0, 5], values=[-1, -2], layer=0)
    np.testing.assert_array_equal(
        pt.values(pt.rast(f)).T, [[-1, 6, 7, 8, 9, -2], [50, 60, 70, 80, 90, 100]])
    pt.update(new(), cells=1, values=0, layer=[1])
    np.testing.assert_array_equal(
        pt.values(pt.rast(f)).T, [[5, 6, 7, 8, 9, 10], [50, 0, 70, 80, 90, 100]])
    # all layers
    pt.update(new(), cells=2, values=0)
    np.testing.assert_array_equal(pt.rast(f)[2], [0, 0])
    with pytest.raises(IndexError):
        pt.update(new(), cells=2, values=0, layer=2)


def test_geom(lux):
    g = pt.geom(lux)
    np.testing.assert_array_equal(np.unique(g[:, 0]), np.arange(12))
    assert g[:, 1].min() == 0
    v = pt.vect(g, type="polygons", crs=lux.get_crs("wkt"))
    np.testing.assert_allclose(pt.expanse(v), pt.expanse(lux))
    d = pt.geom(lux, as_df=True)
    assert list(d.columns) == ["geom", "part", "x", "y", "hole"]


def test_geom_multiple_holes():
    """The holes of a polygon used to be combined into a single ring."""
    def sq(a, b, s, hole):
        xy = [(a, b), (a + s, b), (a + s, b + s), (a, b + s), (a, b)]
        return [(0, 0, x, y, hole) for x, y in xy]

    m = np.array(sq(0, 0, 10, 0) + sq(1, 1, 2, 1) + sq(5, 5, 2, 2), dtype=float)
    v = pt.vect(m, type="polygons", crs="local")
    assert all(pt.is_valid(v))
    np.testing.assert_array_equal(np.unique(pt.geom(v)[:, 4]), [0, 1, 2])


def test_subdatasets():
    f = skip_if_missing_inst_ex("nouragues.nc")
    nms = pt.sds(f).names
    assert pt.sds(f, ids=[0]).names == nms[:1]
    assert pt.sds(f, ids=[0, 2]).names == [nms[0], nms[2]]
    for i in (0, 1):
        assert pt.rast(f, subds=i).names[0].startswith(nms[i])
    with pytest.raises(ValueError):
        pt.rast(f, subds=-1)


def test_text_labels(lux):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    for labels, expected in [
        (None, [str(i) for i in range(12)]),
        ("NAME_2", list(lux["NAME_2"])),
    ]:
        fig, ax = plt.subplots()
        pt.text(lux, labels, ax=ax)
        assert [t.get_text() for t in ax.texts] == expected
        plt.close(fig)
