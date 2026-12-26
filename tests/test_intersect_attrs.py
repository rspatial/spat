"""Tests for attribute handling in vector intersect (terra parity)."""
import numpy as np
import pytest
import spat


def test_intersect_keeps_duplicate_column_names():
    pts = spat.vect(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        crs="+proj=longlat +datum=WGS84",
    )
    df = pts.as_data_frame().copy()
    df["COUNTRY"] = ["LEFT", "LEFT"]
    pts = pts.set_values(df)

    pol = spat.vect(
        "POLYGON((-1 -1, 2 -1, 2 2, -1 2, -1 -1))",
        crs="+proj=longlat +datum=WGS84",
    )
    pdf = pol.as_data_frame().copy()
    pdf["COUNTRY"] = ["RIGHT"]
    pol = pol.set_values(pdf)

    out = pts.intersect(pol)
    # terra::intersect also calls make_unique_names() in the C++ core.
    cols = list(out.as_data_frame().columns)
    assert cols == ["COUNTRY_1", "COUNTRY_2"]

    # R tutorial: names(vv)[1] <- "ptCountry"
    renamed = cols.copy()
    renamed[0] = "ptCountry"
    frame = out.as_data_frame()
    frame.columns = renamed
    assert list(frame.columns) == ["ptCountry", "COUNTRY_2"]


def test_rasterize_count_with_string_field():
    pts = spat.vect(
        np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]),
        crs="+proj=longlat +datum=WGS84",
    )
    df = pts.as_data_frame().copy()
    df["SPECIES"] = ["sp_a", "sp_b", None]
    pts = pts.set_values(df)

    template = spat.rast(xmin=0, xmax=1, ymin=0, ymax=1, ncols=1, nrows=1,
                    crs="+proj=longlat +datum=WGS84")
    out = pts.rasterize(template, field="SPECIES", fun="count")
    val = float(out.values(mat=False)[0])
    assert val == 3.0

    out_na = pts.rasterize(template, field="SPECIES", fun="count", na_rm=True)
    val_na = float(out_na.values(mat=False)[0])
    assert val_na == 2.0
