"""
Argument "wopt" (options for writing files), and "filename", of all methods
that can write a raster file.
"""
import datetime
import warnings

import numpy as np
import pandas as pd
import pytest

import spat
from path_utils import inst_ex_file

e = spat.rast(inst_ex_file("elev.tif")).aggregate(3)
rgb = spat.rast(inst_ex_file("logo.tif")).aggregate(4)
v = spat.vect(inst_ex_file("lux.shp"))
p = v.centroids().set_values(pd.DataFrame({"a": range(12)}))
z = (e / 200).floor()
u = e.project("EPSG:32632")
fdir = u.terrain("flowdir")
classes = pd.DataFrame(rgb.values()[[1, 99]], columns=rgb.names)
days = [datetime.date(2020, 1, i) for i in (1, 2, 4)]

# k has the arguments "filename" and "wopt"
CASES = {
    "aggregate": lambda k: e.aggregate(2, **k),
    "app": lambda k: rgb.app("sum", **k),
    "approximate": lambda k: rgb.approximate(**k),
    "as_bool": lambda k: e.as_bool(**k),
    "as_int": lambda k: e.as_int(**k),
    "atan2": lambda k: e.atan2(e, **k),
    "autocor": lambda k: e.autocor(**{**k, "global_":False}),
    "boundaries": lambda k: e.boundaries(**k),
    "buffer": lambda k: (e>500).buffer(1000, **k),
    "cell_size": lambda k: e.cell_size(**k),
    "chunk": lambda k: e.chunk(lambda i:i*2, n=20, **k),
    "clamp": lambda k: e.clamp(200, 400, **k),
    "classify": lambda k: e.classify([[0, 300, 1], [300, 900, 2]], **k),
    "compare": lambda k: e.compare(300, ">", **k),
    "cost_dist": lambda k: (u/100).cost_dist(**k),
    "cover": lambda k: e.cover(e*2, **k),
    "crop": lambda k: e.crop(v[0], **k),
    "diff": lambda k: rgb.diff(**k),
    "direction": lambda k: e.direction(**k),
    "disagg": lambda k: e.disagg(2, **k),
    "disagg_b": lambda k: e.disagg(2, "bilinear", **k),
    "distance": lambda k: e.distance(p, **k),
    "extend": lambda k: e.extend(2, **k),
    "flip": lambda k: e.flip(**k),
    "flow_accumulation": lambda k: fdir.flow_accumulation(**k),
    "flow_dir": lambda k: u.flow_dir(**k),
    "focal": lambda k: e.focal(3, "mean", **k),
    "focal_c": lambda k: e.focal(3, lambda i:np.median(i), **k),
    "focal3d": lambda k: rgb.focal3d(3, "mean", **k),
    "focal_pairs": lambda k: rgb.focal_pairs(3, "pearson", **k),
    "focal_reg": lambda k: rgb[[0, 1]].focal_reg(3, **k),
    "grid_dist": lambda k: e.grid_dist(**k),
    "ifel": lambda k: (e>300).ifel(1, 2, **k),
    "init": lambda k: e.init("x", **k),
    "k_means": lambda k: rgb.k_means(3, **k),
    "lapp": lambda k: rgb.lapp(lambda a, b, c:a+b+c, **k),
    "log": lambda k: e.log(**k),
    "logic": lambda k: e.logic("isNA", **k),
    "mask": lambda k: e.mask(v[0], **k),
    "math": lambda k: e.math("sqrt", **k),
    "max": lambda k: rgb.max(**k),
    "mean": lambda k: rgb.mean(**k),
    "median": lambda k: rgb.median(**k),
    "merge": lambda k: e.merge(e.shift(1), **k),
    "min": lambda k: rgb.min(**k),
    "modal": lambda k: rgb.modal(**k),
    "mosaic": lambda k: e.mosaic(e.shift(.1), **k),
    "patches": lambda k: e.patches(**k),
    "pitfinder": lambda k: fdir.pitfinder(**k),
    "nidp": lambda k: fdir.nidp(**k),
    "predict": lambda k: e.predict(lambda d: d.iloc[:, 0].to_numpy(), **k),
    "project": lambda k: e.project("EPSG:32632", **k),
    "quantile": lambda k: rgb.quantile(**k),
    "rapp": lambda k: rgb.rapp(rgb[[0]].init(0), 1, "sum", **k),
    "regress": lambda k: rgb.regress([1, 2, 3], **k),
    "resample": lambda k: e.resample(e.aggregate(2), **k),
    "rev": lambda k: rgb.rev(**k),
    "roll": lambda k: spat.rast([rgb, rgb]).roll(3, **k),
    "roll_c": lambda k: spat.rast([rgb, rgb]).roll(3, lambda i:i.max(), **k),
    "rotate": lambda k: e.rotate(**k),
    "sapp": lambda k: rgb.sapp(lambda i:i*2, **k),
    "scale_linear": lambda k: e.scale_linear(**k),
    "segregate": lambda k: z.segregate(**k),
    "select_highest": lambda k: e.select_highest(5, **k),
    "select_range": lambda k: rgb.select_range(z.resample(rgb[[0]]).init(0), **k),
    "shade": lambda k: e.shade(e, **k),
    "shift": lambda k: e.shift(1, **k),
    "sieve": lambda k: z.sieve(3, **k),
    "sort": lambda k: rgb.sort(**k),
    "stdev": lambda k: rgb.stdev(**k),
    "stretch": lambda k: e.stretch(**k),
    "subset": lambda k: rgb.subset([0], **k),
    "subst": lambda k: z.subst(1, 9, **k),
    "sum": lambda k: rgb.sum(**k),
    "surf_area": lambda k: u.surf_area(**k),
    "tapp": lambda k: rgb.tapp([0, 0, 1], "mean", **k),
    "tapp_c": lambda k: rgb.tapp([0, 0, 1], lambda i:i.max(), **k),
    "terrain": lambda k: e.terrain("slope", **k),
    "thresh": lambda k: e.thresh(**k),
    "tile_apply": lambda k: e.tile_apply(lambda i:i*2, tiles=[10, 10], **k),
    "trans": lambda k: e.trans(**k),
    "trim": lambda k: e.trim(**k),
    "viewshed": lambda k: u.viewshed(u.crds()[300], **k),
    "watershed": lambda k: fdir.watershed(fdir.crds()[300], **k),
    "weighted_mean": lambda k: rgb.weighted_mean([1, 2, 3], **k),
    "write": lambda k: e.write(**k),
    "xapp_c": lambda k: rgb.xapp(rgb*2, lambda a, b:a.sum()+b.sum(), **k),
    "zonal": lambda k: e.zonal(z, "mean", as_raster=True, **k),
    "app_c": lambda k: rgb.app(lambda i:i.sum(), **k),
    "agg_c": lambda k: e.aggregate(2, lambda i:i.max(), **k),
    "agg_w": lambda k: e.aggregate(2, "which.max", **k),
    "range_fill": lambda k: rgb[[0, 1]].range_fill(4, **k),
    "clamp_ts": lambda k: rgb.clamp_ts(**k),
    "divide": lambda k: e.divide(2, **k),
    "fill_time": lambda k: rgb.set_time(days).fill_time(**k),
    "interpolate": lambda k: e.interpolate(lambda d:d.iloc[:, 0].to_numpy(), **k),
    "interp_idw": lambda k: e.interp_idw(p, "a", radius=.2, **k),
    "interp_near": lambda k: e.interp_near(p, "a", radius=.2, **k),
    "pitfiller": lambda k: u.pitfiller(fdir.pitfinder(), **k),
    "colorize": lambda k: rgb.set_rgb([0, 1, 2]).colorize("hsv", **k),
    "dist_values": lambda k: rgb.dist_values(classes, **k),
    "best_match": lambda k: rgb.best_match(classes, **k),
    "V.rasterize": lambda k: v.rasterize(e, "ID_1", **k),
    "V.rasterize_geom": lambda k: v.rasterize_geom(e, **k),
    "V.rasterize_win": lambda k: p.rasterize_win(e, "a", "mean", .2, **k),
    "S.app": lambda k: spat.sds([rgb, rgb*2]).app("mean", **k),
    "S.lapp": lambda k: spat.sds([rgb, rgb*2]).lapp(lambda a, b:a+b, **k),
    "C.merge": lambda k: spat.sprc([e, e.shift(1)]).merge(**k),
    "C.mosaic": lambda k: spat.sprc([e, e.shift(.1)]).mosaic(**k),
    "C.impose": lambda k: spat.sprc([e, e.shift(1)]).impose(e.extend(200), **k),
}


def info(f):
    d = spat.describe(f)
    return d if isinstance(d, str) else "\n".join(d)


@pytest.mark.parametrize("name", CASES)
def test_wopt(name, tmp_path):
    fun = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = str(tmp_path / "a.tif")
        fun({"filename": f, "wopt": {"datatype": "FLT8S", "gdal": ["COMPRESS=DEFLATE"]}})
        r = spat.rast(f)
        assert r.datatype == ["FLT8S"]
        assert "COMPRESSION=DEFLATE" in info(f)
        # not only the object, but also the file has these names
        f = str(tmp_path / "b.tif")
        nms = [f"q{i}" for i in range(r.nlyr)]
        x = fun({"filename": f, "wopt": {"names": nms}})
        assert x.names == nms
        assert spat.rast(f).names == nms
        if name != "write":
            assert fun({"wopt": {"names": nms}}).names == nms


def test_all_methods():
    """All methods with "filename" have "wopt" """
    have = {i.split(".")[-1].split("_c")[0] for i in CASES} | set(CASES)
    # these need special data, or are tested below
    have |= {"write_start", "rectify", "simplify_levels", "make_tiles", "xapp"}
    for n in dir(spat.SpatRaster):
        if getattr(getattr(spat.SpatRaster, n), "_wopt", False):
            assert n in have


def test_options(tmp_path):
    f = str(tmp_path / "a.tif")
    x = e.crop(v[[0]], filename=f, wopt={
        "datatype": "INT2S", "NAflag": -99, "gdal": {"COMPRESS": "NONE", "TILED": "YES"},
        "metadata": {"author": "me"}, "memfrac": 0.4})
    assert x.datatype == ["INT2S"]
    d = info(f)
    assert "COMPRESSION" not in d and "NoData Value=-99" in d
    t = spat.rast(f).metags()
    assert t["value"][t["name"] == "author"].tolist() == ["me"]
    # the same options can be used without wopt
    x = e.crop(v[[0]], filename=f, overwrite=True, datatype="INT2U", gdal="COMPRESS=LZW")
    assert x.datatype == ["INT2U"]
    x = e.write(f, overwrite=True, wopt={"datatype": "FLT8S"}, names="b")
    assert x.datatype == ["FLT8S"] and x.names == ["b"]
    # wopt is not remembered
    assert e.crop(v[[0]], filename=f, overwrite=True).datatype == ["FLT4S"]
    ff = e.make_tiles([10, 10], filename=str(tmp_path / "t_.tif"), wopt={"datatype": "INT2S"})
    assert spat.rast(ff[0]).datatype == ["INT2S"]


def test_intermediate_results(tmp_path):
    """The datatype is for the file, not for the computations"""
    a = e.focal(3, "mean", na_rm=True) / 1000
    x = a.app(lambda i: i.sum() * 1000, filename=str(tmp_path / "a.tif"), wopt={"datatype": "INT2S"})
    np.testing.assert_allclose(x.values(), a.values() * 1000, atol=1)


def test_errors(tmp_path):
    f = str(tmp_path / "a.tif")
    with pytest.raises(TypeError, match="unknown option"):
        e.crop(v[[0]], filename=f, wopt={"dtype": "INT2S"})
    with pytest.raises(TypeError, match="unknown option"):
        e.write(f, dtype="INT2S")
    with pytest.raises(TypeError, match="dict"):
        e.crop(v[[0]], filename=f, wopt="INT2S")
    e.shift(1, filename=f)
    with pytest.raises(RuntimeError, match="exists"):
        e.shift(1, filename=f)
    assert e.shift(1, filename=f, overwrite=True).sources == [f]
