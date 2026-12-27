"""Unit tests for scripts/data/landbench/water_storage_grace.py on made-up mascons of 3 x 3 degrees."""
import pathlib
import sys

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import water_storage_grace as ws  # noqa: E402

MASCON = (np.arange(360) // 6 * 120)[:, None] + np.arange(720) // 6 + 1
A, B = 40 * 120 + 34 + 1, 40 * 120 + 1  # 30 .. 33 N, 102 .. 105 E; and 0 .. 3 E, on the edge of the map
ROWS, COLS = (90 - np.arange(29, 34.01, 0.25)) * 4, np.r_[np.arange(101, 106.01, 0.25), np.arange(-1, 4.01, 0.25) % 360] * 4
CELL = np.sort((ROWS[:, None] * 1440 + COLS).astype(int).ravel())
LAT, LON = 90 - 0.25 * (CELL // 1440), 0.25 * (CELL % 1440)
FIRST = pd.DatetimeIndex(["2014-12-02", "2015-01-01", "2023-12-01", "2023-12-20"])
LAST = pd.DatetimeIndex(["2014-12-31", "2015-01-18", "2023-12-31", "2024-01-20"])


def write(path, x, land, units="cm"):
    with netCDF4.Dataset(path, "w") as d:
        for n, v in (("time", None), ("lat", ws.LAT), ("lon", ws.LON), ("bounds", None)):
            d.createDimension(n, len(FIRST) if n == "time" else 2 if v is None else len(v))
            if v is not None:
                d.createVariable(n, "f8", (n,))[:] = v
        days = lambda t: (t - pd.Timestamp("2002-01-01")) / pd.Timedelta(days=1)  # noqa: E731
        t = d.createVariable("time", "f8", ("time",))
        t.units, t[:] = "days since 2002-01-01T00:00:00Z", (days(FIRST) + days(LAST) + 1) / 2
        d.createVariable("time_bounds", "f8", ("time", "bounds"))[:] = np.stack([days(FIRST), days(LAST) + 0.999999], 1)
        for n, v in (("lwe_thickness", x), ("uncertainty", 0 * x + 2)):
            a = d.createVariable(n, "f8", ("time", "lat", "lon"))
            a.units, a[:] = units, v
        d.createVariable("mascon_ID", "f8", ("lat", "lon"))[:] = MASCON
        d.createVariable("land_mask", "f8", ("lat", "lon"))[:] = land


def test_weights():
    land, f = np.ones(MASCON.shape, bool), np.where(LON == 103, 0.5, 1.0)
    d = ws.members(MASCON, land, CELL, f)
    a = d[d.mascon == A].set_index("land_cell").weight
    assert len(a) == 13 * 13 and a.sum() == pytest.approx(1 - 0.5 / 12)      # a column of half land
    s = np.sin(np.deg2rad([30, 30.125, 30.375, 33]))
    at = {(la, lo): a[np.flatnonzero((LAT == la) & (LON == lo))[0]] for la, lo in ((30, 102), (30, 102.25), (30.25, 102.25), (30.25, 103))}
    assert at[30, 102] == pytest.approx((s[1] - s[0]) / (s[3] - s[0]) / 24)   # a quarter of this cell lies in the mascon
    assert at[30, 102.25] == pytest.approx((s[1] - s[0]) / (s[3] - s[0]) / 12)
    assert at[30.25, 102.25] == pytest.approx((s[2] - s[1]) / (s[3] - s[0]) / 12) and at[30.25, 103] == pytest.approx(at[30.25, 102.25] / 2)
    assert d[d.mascon == B].weight.sum() == pytest.approx(1)                  # cells centred on 0 E lie half in the west
    land[(MASCON == A) & (ws.LON < 103)] = False                              # sea pixels of the product
    d = ws.members(MASCON, land, CELL, f)
    a = d[d.mascon == A].set_index("land_cell").weight
    assert a.sum() == pytest.approx(2 / 3 - 0.25 / 12) and LON[a.index].min() == 103


def test_value_of_a_mascon():
    x, land = np.zeros((2, 360, 720)), np.ones(MASCON.shape, bool)
    i, j = np.nonzero(MASCON == A)  # 36 pixels: 6 and 10 of land with two values, between them 20 of sea
    land[i[6:26], j[6:26]] = False

    def values(t, first, sea, rest):
        x[t, i, j] = np.r_[[first] * 6, [sea] * 20, rest]
        return ws.pick(x, MASCON, land, [A, B], [True, t == 1 and known])[:, 0].tolist()
    known = True
    values(0, -1, 50, [7] * 10)
    assert values(1, -2, 50, [14] * 10) == [7, 14]
    values(0, 5, 50, [5] * 10)                         # alike in the first solution, told apart by the second
    assert values(1, -2, 50, [14] * 10) == [5, 14]
    known = False                                      # the second is a test year: it must not decide
    values(0, 5, 50, [5] * 10)
    assert values(1, -2, 50, [14] * 10) == [5, -2]


@pytest.fixture
def files(tmp_path, monkeypatch):
    x = np.arange(4.0)[:, None, None] * 10 + MASCON / 1000
    land = np.isin(MASCON, [A, B])
    write(tmp_path / "g.nc", x, land)
    xr.Dataset(coords={"lat": ("cell", LAT), "lon": ("cell", LON), "cell_index": ("cell", CELL)}, attrs={"grid_shape": [721, 1440]}).to_zarr(
        tmp_path / "raw/era5_land_hourly.zarr", consolidated=False)
    xr.Dataset({"land_fraction": ("cell", np.ones(len(CELL), "f4"))}, coords={"cell_index": ("cell", CELL)}).to_zarr(tmp_path / "targets/land_fraction.zarr", consolidated=False)
    lat, lon = np.linspace(-90, 90, 192), np.arange(288) * 1.25
    xr.Dataset({"f_glacier": (("year", "lat", "lon"), np.broadcast_to(np.where(lon < 1, 100.0, 0.0), (1, 192, 288)), {"units": "percent"})}, coords={"lat": lat, "lon": lon}).to_netcdf(tmp_path / "s.nc")
    for k, v in (("ROOT", tmp_path), ("RAW", tmp_path / "g.nc"), ("SURFACE", tmp_path / "s.nc")):
        monkeypatch.setattr(ws, k, str(v))
    return tmp_path, x, land


def test_build_and_check(files, capsys):
    d, x, land = files
    out = d / "w.zarr"
    ws.main(["build", "--store", str(out)])
    g = xr.open_zarr(out, consolidated=False).load()
    assert g.cell_index.values.tolist() == [B, A] and g.sizes["time"] == 3    # the last solution ends in 2024
    np.testing.assert_allclose(g.tws, 10 * (np.arange(3)[:, None] * 10 + np.array([B, A]) / 1000), rtol=1e-6)
    assert (g.uncertainty == 20).all() and g.tws.attrs["units"] == "mm"
    assert (g.period_start.values == FIRST[:3]).all() and (g.period_end.values == LAST[:3] + pd.Timedelta(days=1)).all()
    np.testing.assert_allclose(g.weight.sum("part"), 1)
    np.testing.assert_allclose(g.area, 720 / 120 * (np.sin(np.deg2rad(33)) - 0.5))
    assert g.glacier.values[1] == 0 and g.glacier.values[0] == pytest.approx((0.125 + 0.5) / 3)   # 0, 0.25 and 0.5 E are nearest to 0 E
    ws.main(["check", "--store", str(out)])
    assert "values of all 2 agree" in capsys.readouterr().out
    z = zarr.open_group(out, mode="r+")
    assert np.isnan(z["tws"].fill_value) and np.isnan(z["uncertainty"].fill_value)  # an anomaly of 0 is a value
    g.isel(time=slice(0, 2)).to_zarr(d / "short.zarr", consolidated=False)
    with pytest.raises(RuntimeError, match="time: not the solutions"):
        ws.check(d / "short.zarr")
    for v in ("tws", "uncertainty"):
        z[v][1, 1] += 1
        with pytest.raises(RuntimeError, match=f"mascon {A}: {v} is not"):
            ws.check(out)
        z[v][1, 1] -= 1
    ws.check(out)
    z["weight"][0, 0] += 1e-4
    with pytest.raises(RuntimeError, match=f"mascon {B}: weights differ"):
        ws.check(out, n=2)
    with pytest.raises(FileExistsError):
        ws.main(["build", "--store", str(out)])


def test_glaciers_across_the_edge_of_the_map(files, monkeypatch):
    cell = np.array([200 * 1440 + 1439, 200 * 1440 + 1435])  # 359.75 E is nearest to 0 E, 358.75 E to itself
    d = pd.DataFrame({"mascon": [1, 2, 2], "land_cell": [0, 0, 1], "weight": [0.5, 0.1, 0.3]})
    assert ws.glacier_share(d, cell).round(6).tolist() == [1, 0.25]
    with xr.open_dataset(ws.SURFACE) as s:
        s.load()
    s.where(s.lon != 0).to_netcdf(files[0] / "hole.nc")
    monkeypatch.setattr(ws, "SURFACE", str(files[0] / "hole.nc"))
    with pytest.raises(ValueError, match="no glacier fraction"):
        ws.glacier_share(d, cell)


def test_refused_files(files):
    d, x, land = files
    write(d / "mm.nc", x, land, units="mm")
    with pytest.raises(ValueError, match="grid or units"):
        ws.read(d / "mm.nc")
    x[1, 5, 5] = np.nan
    write(d / "gap.nc", x, land)
    with pytest.raises(ValueError, match="missing values"):
        ws.read(d / "gap.nc")
