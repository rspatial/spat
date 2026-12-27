"""
Compare results with R terra. The reference values were computed with
``data/r_reference.R``. Numbers of cells, rows, geometries, etc. are 1-based in
R, so 1 is added to the results where needed.
"""
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spat
from path_utils import inst_ex_file

REF = {}
for line in (Path(__file__).parent / "data" / "r_reference.txt").read_text().splitlines():
    name, sep, values = line.partition(" : ")
    if sep:
        REF[name] = np.array([np.nan if i == "NA" else float(i) for i in values.split()])


def stats(x):
    """mean, sd, and number of cells that are not missing, for each layer"""
    v = x.values()
    return np.concatenate([np.nanmean(v, 0), np.nanstd(v, 0, ddof=1), (~np.isnan(v)).sum(0)])


def F(d):
    """All values, column by column"""
    return np.asarray(d, dtype=float).T.ravel()


def one(d, c=0):
    """Add one to the columns with ids"""
    d = np.asarray(d, dtype=float).copy()
    d[:, c] += 1
    return F(d)


def ids(d):
    return F(d.assign(from_id=d["from_id"] + 1, to_id=d["to_id"] + 1))


def D(d, c=0):
    """Dimensions and column sums, with one added to the columns with ids"""
    s = d.sum().to_numpy(dtype=float).copy()
    for i in [] if c is None else np.atleast_1d(c):
        s[i] += len(d)
    return np.r_[d.shape, s]


def days(x):
    return [(i - date(1970, 1, 1)).days for i in x.time]


class Linear:
    def __init__(self, d, y):
        self.names = list(d.columns)
        self.b = np.linalg.lstsq(np.column_stack([np.ones(len(d)), d]), y, rcond=None)[0]

    def predict(self, d):
        return self.b[0] + d[self.names].to_numpy() @ self.b[1:]


def data():
    r, l = spat.rast(inst_ex_file("elev.tif")), spat.rast(inst_ex_file("logo.tif"))
    v = spat.vect(inst_ex_file("lux.shp"))
    p = v.centroids()
    p["z"] = np.asarray(p["POP"]) / 1000
    return r, l, v, p


def line(*xy):
    return spat.vect(np.array([[1, 1, *i] for i in xy], dtype=float), type="lines", crs="EPSG:4326")


def new_methods():
    r, l, v, p = data()
    x = spat.rast([r, r.terrain("slope")])
    x.names = ["a", "b"]
    m = Linear(x.extract(p, id=False), p["z"])
    m2 = Linear(pd.DataFrame(p.crds(), columns=["x", "y"]), p["z"])
    pc, pcc, prc = l.princomp(), l.princomp(cor=True), l.prcomp(scale=True)
    e0 = spat.rast(r)
    q = spat.rast(nrows=15, ncols=16, extent=r.extent, crs=r.crs)
    u = r.project("EPSG:32632")
    tf = r.terrain("flowdir")
    pit = tf.pitfinder()
    bm = l.extract(spat.vect(np.array([[10, 10], [50, 30], [70, 60.0]]), crs=l.crs), id=False)
    z = v.rasterize(r, "ID_1")
    h = ((z == 2) & (((z.init("cell") + 1) % 7) == 0)).ifel(np.nan, z)
    # not through the corners of cells; whether these are touched depends on the GDAL version
    ln = line((5.803, 49.607), (6.297, 50.004), (6.106, 49.511))
    ll = line((5.8, 49.6), (6.4, 50))
    n = spat.netw(v.as_lines())

    def time(x, *k):
        x.time = [date(2020, 1, 1) + timedelta(i) for i in k]
        return x

    s, s2 = time(l.copy(), 0, 1, 4), time(l * 2, 1, 4, 5)

    def along(online):
        d = r.extract_along(ln, cells=True, xy=True, online=online)
        return np.r_[D(d, [0, 1]), [] if online else d["cell"][:5]]

    return {
        "princomp": lambda: np.r_[pc.sdev, abs(pc.loadings.iloc[:, 0]), pc.center],
        "princomp_r": lambda: stats(abs(l.predict(pc))),
        "princomp_cor": lambda: np.r_[pcc.sdev, pcc.scale],
        "princomp_cor_r": lambda: stats(abs(l.predict(pcc))),
        "prcomp": lambda: np.r_[prc.sdev, abs(prc.loadings.iloc[:, 0]), prc.scale],
        "predict": lambda: stats(x.predict(m)),
        "predict_const": lambda: stats(x[['a']].predict(m, const={'b':[1, 2]})),
        "interpolate": lambda: stats(spat.rast(r).interpolate(m2)),
        "regress_num": lambda: stats(l.regress([1, 2, 3])),
        "regress_quad": lambda: stats(l.regress([1, 2, 3], 'y~x+I(x**2)')),
        "regress_df": lambda: stats(spat.rast([l, l*2]).regress(pd.DataFrame({'q':range(1, 7), 'w':[3, 1, 4, 1, 5, 9]}))),
        "regress_rast": lambda: stats(l.regress(l*2+l[[1, 2, 0]]*np.array([1, 5, 2]))),
        "focal_pairs": lambda: stats(l.focal_pairs(3, na_rm=True)),
        "focal_pairs2": lambda: stats(l.focal_pairs()),
        "focal_reg_noi": lambda: stats(l.focal_reg(3, intercept=False)),
        "near": lambda: stats(e0.interp_near(p, 'z', .2)),
        "near_lin": lambda: stats(e0.interp_near(p, 'z', .2, interpolate=True)),
        "idw": lambda: stats(e0.interp_idw(p, 'z', .3, power=1, smooth=1, max_points=3)),
        "idw_f": lambda: stats(e0.interp_idw(p, 'z', [.3, .2, 30], near=False)),
        "win_mean": lambda: stats(p.rasterize_win(q, 'z', 'mean', .2)),
        "win_rect": lambda: stats(p.rasterize_win(q, 'z', 'sum', [.3, .2], 'rectangle')),
        "win_ell": lambda: stats(p.rasterize_win(q, 'z', 'max', [.3, .1, 45], 'ellipse', min_points=2)),
        "win_cnt": lambda: stats(p.rasterize_win(q, 'z', 'count', .2)),
        "win_buf": lambda: stats(p.rasterize_win(q, 'z', 'mean', 10000, 'buffer')),
        "win_fun": lambda: stats(p.rasterize_win(q, 'z', lambda i:[i.min(), i.max()], .2)),
        "viewshed": lambda: stats(u.viewshed([295000, 5520000])),
        "viewshed_land": lambda: stats(u.viewshed([295000, 5520000], output='land')),
        "direction": lambda: stats(r.direction()),
        "direction_f": lambda: stats(r.direction(True, True)),
        "flowdir": lambda: stats(r.flow_dir()),
        "watershed": lambda: stats(tf.watershed([6.2, 49.8])),
        "pitfiller": lambda: stats(r.pitfiller(pit, tf, niter=2)),
        "pitfiller2": lambda: stats(r.pitfiller(pit, niter=2)),
        "unique1": lambda: np.r_[r.unique().shape, r.unique().sum()],
        "unique3": lambda: np.r_[l.unique().shape, l.unique().sum()],
        "unique_inc": lambda: [len(i) for i in l.unique(incomparables=True)],
        "unique_r": lambda: stats((l/100).round().unique(as_raster=True)),
        "lev": lambda: [len((l/100).round().unique(as_raster=True).cats()[0])],
        "centroids": lambda: F(l.centroids(data_frame=True)),
        "centroids_w": lambda: F(l.centroids(weighted=True, data_frame=True)),
        "best_match": lambda: stats(l.best_match(bm)+1),
        "best_abs": lambda: stats(l.best_match(bm, fun='abs')+1),
        "dist_values": lambda: stats(l.dist_values(bm)),
        "dist_w": lambda: stats(l.dist_values(bm, weights=[1, 2, 3])),
        "fill_holes": lambda: stats(h.fill_holes()),
        "hsv": lambda: stats(l.colorize('hsv')),
        "hsl": lambda: stats(l.colorize('hsl')),
        "hsv2rgb": lambda: stats(l.colorize('hsv').colorize('rgb')),
        "size": lambda: [l.size],
        "blocksize": lambda: r.file_blocksize,
        "along": lambda: along(False),
        "along_on": lambda: along(True),
        "densify": lambda: [len(v.densify(1000).geom())],
        "densify_f": lambda: [len(v.densify(.01, flat=True).geom())],
        "minCircle": lambda: v.min_circle().expanse(),
        "minRect": lambda: v.min_rect().expanse(),
        "nearest_w": lambda: np.r_[p.nearest()['to_id']+1, p.nearest()['distance']],
        "nearest_b": lambda: ids(p[0:4].nearest(v[4:8]).values()),
        "furdist": lambda: (v[0:3].furdist(v[3:5])+[1, 1, 0]).to_numpy().T.ravel(),
        "furdist_p": lambda: v[0:3].furdist(v[3:6], pairwise=True),
        "snapTo": lambda: p[0:3].snap_to(v[3:6]).crds().T,
        "snapTo_np": lambda: p[0:3].snap_to(v[3:6], False).crds().T,
        "select_size": lambda: np.r_[v.select_size(3)['ID_2'], v.select_size(3, False)['ID_2'], v.select_size(threshold=2.5e8)['ID_2']],
        "sort": lambda: np.r_[v.sort('POP')['ID_2'], v.sort('POP', True)['ID_2'], v.sort(['NAME_1', 'AREA'])['ID_2']],
        "carto": lambda: v.cartogram('POP').expanse()/1e6,
        "carto_c": lambda: v.cartogram('POP', 'circles').expanse()/1e6,
        "split": lambda: [i.nrow for i in v.split('ID_1')],
        "split_v": lambda: [v.split(ll).nrow, sum(v.split(ll).expanse())/1e6],
        "split_l": lambda: [v.as_lines().split(ll).nrow, sum(v.as_lines().split(ll).perim())/1000],
        "combine": lambda: (lambda c:np.r_[c.nrow, np.sort(c.expanse())/1e6])(v[0:6].combine_geoms(v[4:12])),
        "combine2": lambda: (lambda c:np.r_[c.nrow, c.expanse()/1e6])(v[[0, 4]].combine_geoms(v[[1, 2, 3, 7, 8, 9, 10, 11]], append=False)),
        "nl": lambda: v.shift(175, 0).normalize_longitude().extent.vector,
        "nl2": lambda: (lambda w:np.r_[w.nrow, w.extent.vector])(v.shift(173.9, 0).normalize_longitude()),
        "extproj": lambda: r.extent.project('EPSG:4326', 'EPSG:32632').vector,
        "netw": lambda: [n.net_nnodes, n.net_nedges, n.net_weights.sum()/1000],
        "path": lambda: n.shortest_path(0, 4)['distance'],
        "linearUnits": lambda: [r.linear_units, v.project('EPSG:32632').linear_units],
        "samecrs": lambda: [spat.same_crs(r, 'EPSG:4326'), spat.same_crs(r, 'EPSG:32632')],
        "fillTime": lambda: np.r_[s.fill_time().nlyr, days(s.fill_time())],
        "mergeTime": lambda: (lambda t: np.r_[t.nlyr, days(t), np.nanmean(t.values(), 0)])(
            spat.sds([s, s2]).merge_time()),
    }


def other_methods():
    r, l, v, p = data()
    x = spat.rast([r, r.terrain("slope"), r * 2 + 1])
    x.names = list("abc")
    z = v.rasterize(r, "ID_1")
    o = l[[0]].init(1)
    return {
        "ex_pt": lambda: F(x.extract(p, id=False)),
        "ex_bil": lambda: F(x.extract(p, id=False, method='bilinear')),
        "ex_cells": lambda: one(x.extract(p, cells=True, xy=True), [0, 4]),
        "ex_poly": lambda: one(x.extract(v, fun='mean', na_rm=True)),
        "ex_all": lambda: D(x.extract(v)),
        "ex_w": lambda: D(x.extract(v, weights=True)),
        "ex_e": lambda: D(x.extract(v, exact=True, cells=True), [0, 4]),
        "ex_l": lambda: D(x.extract(v.as_lines(), xy=True)),
        "zonal": lambda: F(x.zonal(z, 'mean', na_rm=True)),
        "zonal_v": lambda: F(x.zonal(v, 'mean', na_rm=True)),
        "zonal_med": lambda: F(x.zonal(z, lambda i:np.nanmedian(i))),
        "zonal_r": lambda: stats(x.zonal(z, 'mean', na_rm=True, as_raster=True)),
        "zonal_w": lambda: F(x.zonal(z, 'mean', w=r, na_rm=True)),
        "freq": lambda: one(spat.rast([z, z+1]).freq()),
        "crosstab": lambda: F(spat.rast([z, (r/200).round()]).crosstab()),
        "rowSums": lambda: F(x.row_sums(na_rm=True)[39:42]),
        "colMeans": lambda: F(x.col_means(na_rm=True)[39:42]),
        "vals": lambda: F(x.values()[[999, 1999, 2999]]),
        "asmat": lambda: x.as_matrix()[2999],
        "arr": lambda: F(l.as_array()[:, 9, 19:22].T),
        "df": lambda: D(x.as_data_frame(), None),
        "dfxy": lambda: D(x.as_data_frame(xy=True, cells=True), 0)[2:],
        "pts": lambda: D(x.as_points().values(), None),
        "polys": lambda: D(x.aggregate(10).as_polygons().values(), None),
        "app_f": lambda: stats(l.app(lambda i:[i.sum(), i.max()])),
        "tapp": lambda: stats(l.tapp([0, 0, 1], 'sum')),
        "tapp_f": lambda: stats(l.tapp([0, 0, 1], lambda i:(i**2).sum())),
        "lapp": lambda: stats(l.lapp(lambda a, b, c:a-b+c**2)),
        "agg": lambda: stats(l.aggregate(3, 'mean')),
        "agg_f": lambda: stats(l.aggregate(3, lambda i:i.min()+i.max())),
        "disagg": lambda: stats(l.disagg(2, 'bilinear')),
        "focal": lambda: stats(l.focal(3, 'mean')),
        "focal_f": lambda: stats(l.focal(3, lambda i:i.min()+i.max())),
        "quant": lambda: stats(l.quantile([.2, .7])),
        "diffl": lambda: stats(l.diff()),
        "approx": lambda: stats((l==255).ifel(np.nan, l).approximate()),
        "scale": lambda: stats(l.scale()),
        "stretch": lambda: stats(l.stretch()),
        "scalelin": lambda: stats(l.scale_linear()),
        "weighted": lambda: stats(l.weighted_mean([1, 2, 5])),
        "clts": lambda: stats(l.clamp_ts(True, True)),
        "sel": lambda: stats(l.select_range(o-1, 2)),
        "rapp": lambda: stats(l.rapp(o-1, 1, 'sum')),
        "segreg": lambda: stats(z.segregate()),
        "trans": lambda: stats(l.trans()),
        "rev": lambda: stats(l.rev()),
        "rot": lambda: stats(l.flip()),
        "cum": lambda: stats(l.cumsum()),
        "which": lambda: stats(l.which_max()+1),
        "sort": lambda: stats(l.sort()),
        "subst": lambda: stats(l.subst(255, 0)),
        "class": lambda: stats(l.classify([[0, 100, 1]])),
        "cov": lambda: stats((l==255).ifel(np.nan, l).cover(l*0-1)),
        "xapp": lambda: stats(l.xapp(l*2, lambda a, b:(a*b).sum())),
        "lcor": lambda: np.ravel(l.layer_cor()['correlation']),
        "autocor": lambda: np.ravel(l.autocor()),
        "autocor_g": lambda: r.autocor(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0.]]), 'moran'),
        "minmax": lambda: F(np.array([l.minmax()['min'], l.minmax()['max']])),
        "where": lambda: one(l[[1]].where_max().iloc[:3], [0, 1]),
        "width": lambda: v.width(),
        "clear": lambda: v.clearance(),
        "expanse": lambda: one(x.expanse()),
        "expz": lambda: one(r.expanse(zones=z)),
        "dist": lambda: F(p[0:3].distance(p[3:6])),
        "distself": lambda: F(p[0:3].distance()),
        "distr": lambda: stats(r.aggregate(5).distance(p)),
        "cellsv": lambda: F(r.cells(v[0])[:5]),
        "adj": lambda: F(r.adjacent([99, 199], 'queen')),
        "near": lambda: F(p.nearby(k=2)),
        "rel": lambda: F(v.relate(p, 'contains')),
        "glob_w": lambda: np.ravel(l.global_('mean', weights=l[[0]].init('row')+1)),
        "fv": lambda: F(l[[1]].focal_values(3, 4, 1)[:3]),
        "rasterize_f": lambda: stats(p.rasterize(r.aggregate(10), 'POP', 'sum')),
        "ras_cover": lambda: stats(v.rasterize(r, cover=True)),
        "ras_by": lambda: stats(v.rasterize(r, 'POP', by='ID_1')),
    }


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    CASES = {**new_methods(), **other_methods()}


def test_all_reference_values_are_used():
    assert set(CASES) == set(REF)


# The GDAL viewshed algorithm changed after version 3.8: one more cell is visible (93 instead of 92)
RTOL = {"viewshed": 0.025}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.filterwarnings("ignore")
def test_same_as_r(name):
    if name in ("regress_quad",):
        pytest.importorskip("patsy")
    x = np.asarray(CASES[name](), dtype=float).ravel()
    np.testing.assert_allclose(x, REF[name], rtol=RTOL.get(name, 2e-5), atol=1e-6)
