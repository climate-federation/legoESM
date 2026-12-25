import pathlib
import sys

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import soil_moisture_cci as sm  # noqa: E402

CELLS = np.array([200 * 1440 + 400, 360 * 1440, 360 * 1440 + 720, 0])  # 40N 100E; 0N 0E; 0N 180E (the product's date line); north pole
DAY = pd.Timestamp("2010-07-10")


def write(raw, day, x, flag, stamp=None, units="m3 m-3", dims=("time", "lat", "lon")):
    p = pathlib.Path(raw) / f"{day:%Y}"
    p.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(p / sm.NAME.format(day), "w") as d:
        for n, v in (("time", [0]), ("lat", sm.LAT), ("lon", sm.LON)):
            d.createDimension(n, len(v))
            d.createVariable(n, "f8", (n,))[:] = v
        d["time"].units, d["time"].calendar = f"days since {(stamp or day):%Y-%m-%d}", "standard"
        v = d.createVariable("sm", "f4", ("time", "lat", "lon"), fill_value=-9999.0)
        v.units, v.valid_range = units, np.array([0, 1], "f4")
        v[:] = np.ma.masked_invalid(x)[None]
        d.createVariable("flag", "i2", dims, fill_value=-9999)[:] = flag if len(dims) == 2 else flag[None]


def field():
    return (np.arange(720)[:, None] + np.arange(1440) / 1440) / 1000, np.zeros((720, 1440), np.int16)


def test_mean_of_the_four_product_cells():
    x, _ = field()
    idx, w = sm.weights(CELLS)
    v, cover = sm.to_cells(x.ravel(), idx, w)
    s = np.sin(np.deg2rad([40.125, 40, 39.875]))
    north = (s[0] - s[1]) / (s[0] - s[2])
    col = (np.array([1119.5, 719.5]) / 1440)  # 100E lies between columns 1119 and 1120, 0E between 719 and 720
    np.testing.assert_allclose(v[:2], [(199 * north + 200 * (1 - north) + col[0]) / 1000, (359.5 + col[1]) / 1000], rtol=1e-6)
    np.testing.assert_allclose(v[2], (359.5 + (1439 + 0) / 2 / 1440) / 1000, rtol=1e-6)  # 180E: last and first column
    np.testing.assert_allclose(cover, 1, atol=1e-6)


def test_poleward_half_counts_as_half():
    idx, w = sm.weights(np.array([200 * 1440, 520 * 1440, 0]))  # 40N, 40S, the pole (touches two product cells)
    for rows, keep in (((199,), [True, False, False]), ((200,), [True, False, False]), ((519,), [False, True, False]), ((520,), [False, True, False]), ((0,), [False, False, True])):
        y = np.full((720, 1440), np.nan)
        y[list(rows)] = 0.2
        if rows == (0,):
            y[0, 720:] = np.nan  # one of the pole's two
        v, cover = sm.to_cells(y.ravel(), idx, w)
        assert np.isfinite(v).tolist() == keep and np.allclose(v[keep], 0.2) and np.allclose(cover[keep], 0.5, atol=2e-3)


def test_half_of_the_cell_must_be_valid():
    x, _ = field()
    idx, w = sm.weights(CELLS[1:2])
    for rows, cols, ok in (([359], [719], True), ([359, 360], [719], True), ([359, 360], [719, 720], False)):
        y = x.copy()
        y[np.ix_(rows, cols)] = np.nan
        v, cover = sm.to_cells(y.ravel(), idx, w)
        assert np.isfinite(v[0]) == ok and cover[0] == pytest.approx(1 - len(rows) * len(cols) / 4, abs=1e-6)
        if ok:
            left = [y[r, c] for r in (359, 360) for c in (719, 720) if np.isfinite(y[r, c])]
            assert v[0] == pytest.approx(np.mean(left))  # at the equator the four weigh the same
    y = np.full_like(x, np.nan)
    y[359, 719] = 0.2
    assert np.isnan(sm.to_cells(y.ravel(), idx, w)[0][0])  # a quarter is not enough


def test_build_and_check(tmp_path, monkeypatch):
    x, flag = field()
    x[:, :300] = np.nan
    flag[359:361, 719:721] = 64  # barren ground: the value at 0N 0E is not used
    days = pd.date_range(DAY, periods=2)
    write(tmp_path / "raw", days[0], x, flag)
    write(tmp_path / "raw", days[1], x + 0.1, flag * 0)
    xr.Dataset(coords={"lat": ("cell", 90 - 0.25 * (CELLS // 1440)), "lon": ("cell", 0.25 * (CELLS % 1440)), "cell_index": ("cell", CELLS)},
               attrs={"grid_shape": [721, 1440]}).to_zarr(
        tmp_path / "cells.zarr", consolidated=False)
    for k, v in {"CELLS": str(tmp_path / "cells.zarr"), "PERIOD": (str(days[0].date()), str(days[1].date()))}.items():
        monkeypatch.setattr(sm, k, v)
    monkeypatch.setattr(sm.read_day, "__defaults__", (str(tmp_path / "raw"),))
    store = tmp_path / "targets/sm.zarr"
    sm.main(["init", "--store", str(store)])
    with pytest.raises(RuntimeError, match="2 days not written"):
        sm.check(store)
    sm.main(["year", "--year", "2010", "--store", str(store)])
    g = zarr.open_group(store, mode="r")
    assert np.isfinite(g["sm"][:]).tolist() == [[True, False, True, True], [True, True, True, True]]
    assert g["cover"][:].tolist() == [[100, 0, 50, 100], [100, 100, 50, 100]]
    np.testing.assert_allclose(g["sm"][1, 1], 0.1 + (359.5 + 719.5 / 1440) / 1000, rtol=1e-5)
    sm.check(store, n_days=2, n_cells=40)
    g = zarr.open_group(store, mode="r+")
    for name, wrong in (("sm", np.nan), ("sm", g["sm"][1, 1] + 1e-5), ("cover", 98)):
        right = g[name][1, 1]
        g[name][1, 1] = wrong
        with pytest.raises(RuntimeError, match="by hand"):
            sm.check(store, n_days=2, n_cells=40)
        g[name][1, 1] = right
    with pytest.raises(ValueError, match="outside"):
        sm.run_year(store, 2011)
    order = g["cell_index"][:]
    g["cell_index"][:] = order[::-1]  # the same cells in another order
    for f in (sm.check, lambda x: sm.run_year(x, 2010)):
        with pytest.raises(ValueError, match="does not match"):
            f(store)
    g["cell_index"][:] = order
    write(tmp_path / "raw", days[1], x * np.nan, flag)  # a rewrite that dies leaves the day unwritten
    with pytest.raises(ValueError, match="no valid value"):
        sm.run_year(store, 2010)
    assert g["day_status"][:].tolist() == [1, 0]


def test_wrong_files_raise(tmp_path):
    x, flag = field()
    for kw, y, match in (({"stamp": DAY + pd.Timedelta(days=1)}, x, "time stamp"), ({"units": "%"}, x, "units"), ({"dims": ("lat", "lon")}, x, "units"), ({}, x + 0.5, "outside 0 .. 1"),
                         ({}, x - 0.1, "outside 0 .. 1"), ({}, x * np.nan, "no valid value")):
        write(tmp_path, DAY, y, flag, **kw)
        with pytest.raises(ValueError, match=match):
            sm.read_day(DAY, tmp_path)
