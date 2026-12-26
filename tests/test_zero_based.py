"""All indices (cells, rows, columns, layers, geometries, ...) start at 0."""
import numpy as np
import pytest

import spat
from path_utils import skip_if_missing_inst_ex


@pytest.fixture
def lux():
    return spat.vect(skip_if_missing_inst_ex("lux.shp"))


@pytest.fixture
def grid():
    return spat.rast(nrows=2, ncols=3, vals=[5, 6, 7, 8, 9, 10])


def vals(r):
    return r.values().ravel()


def test_init(grid):
    np.testing.assert_array_equal(vals(grid.init("cell")), np.arange(6))
    np.testing.assert_array_equal(vals(grid.init("row")), [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(vals(grid.init("col")), [0, 1, 2, 0, 1, 2])


def test_cells_agree(grid):
    k = grid.cells()
    np.testing.assert_array_equal(k, vals(grid.init("cell")))
    np.testing.assert_array_equal(grid.as_data_frame(cells=True)["cell"], k)
    np.testing.assert_array_equal([grid[int(i)][0] for i in k], vals(grid))


def test_match(grid):
    m = vals(grid.match([7, 5]))
    np.testing.assert_array_equal(m, [1, np.nan, 0, np.nan, np.nan, np.nan])


def test_select_range(grid):
    s = spat.rast([grid, grid * 10, grid * 100])
    i = spat.rast(nrows=2, ncols=3, vals=[0, 1, 2, 0, 3, np.nan])
    np.testing.assert_array_equal(
        vals(s.select_range(i)), [5, 60, 700, 8, np.nan, np.nan])


def test_update(grid, tmp_path):
    f = str(tmp_path / "x.tif")

    def new():
        return spat.rast([grid, grid * 10]).write(f, overwrite=True)

    new().update(cells=[0, 5], values=[-1, -2], layer=0)
    np.testing.assert_array_equal(
        spat.rast(f).values().T, [[-1, 6, 7, 8, 9, -2], [50, 60, 70, 80, 90, 100]])
    new().update(cells=1, values=0, layer=[1])
    np.testing.assert_array_equal(
        spat.rast(f).values().T, [[5, 6, 7, 8, 9, 10], [50, 0, 70, 80, 90, 100]])
    # all layers
    new().update(cells=2, values=0)
    np.testing.assert_array_equal(spat.rast(f)[2], [0, 0])
    with pytest.raises(IndexError):
        new().update(cells=2, values=0, layer=2)


def test_geom(lux):
    g = lux.geom()
    np.testing.assert_array_equal(np.unique(g[:, 0]), np.arange(12))
    assert g[:, 1].min() == 0
    v = spat.vect(g, type="polygons", crs=lux.crs)
    np.testing.assert_allclose(v.expanse(), lux.expanse())
    d = lux.geom(as_df=True)
    assert list(d.columns) == ["geom", "part", "x", "y", "hole"]


def test_geom_multiple_holes():
    """The holes of a polygon used to be combined into a single ring."""
    def sq(a, b, s, hole):
        xy = [(a, b), (a + s, b), (a + s, b + s), (a, b + s), (a, b)]
        return [(0, 0, x, y, hole) for x, y in xy]

    m = np.array(sq(0, 0, 10, 0) + sq(1, 1, 2, 1) + sq(5, 5, 2, 2), dtype=float)
    v = spat.vect(m, type="polygons", crs="local")
    assert all(v.is_valid())
    np.testing.assert_array_equal(np.unique(v.geom()[:, 4]), [0, 1, 2])


def test_subdatasets():
    f = skip_if_missing_inst_ex("nouragues.nc")
    nms = spat.sds(f).names
    assert spat.sds(f, ids=[0]).names == nms[:1]
    assert spat.sds(f, ids=[0, 2]).names == [nms[0], nms[2]]
    for i in (0, 1):
        assert spat.rast(f, subds=i).names[0].startswith(nms[i])
    with pytest.raises(ValueError):
        spat.rast(f, subds=-1)


def test_text_labels(lux):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    for labels, expected in [
        (None, [str(i) for i in range(12)]),
        ("NAME_2", list(lux["NAME_2"])),
    ]:
        fig, ax = plt.subplots()
        lux.text(labels, ax=ax)
        assert [t.get_text() for t in ax.texts] == expected
        plt.close(fig)
