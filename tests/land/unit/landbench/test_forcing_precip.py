import pathlib
import sys

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import forcing_precip as fp  # noqa: E402

CELLS = np.array([200 * 1440 + 400, 300 * 1440 + 1000, 360 * 1440])  # 40N 100E, 15N 250E, 0N 0E (seam)
DAYS = pd.date_range("2020-12-29", "2021-01-02")
MM = {"2020-12-29": 3.0, "2020-12-30": 9.0}  # MSWEP, globally uniform


def era5_store(path, times, units, fill_at=None):
    """units: (hour, cell) rain in 0.005 mm, packed like the real store."""
    xr.Dataset(coords={"time": times, "lat": ("cell", 90 - 0.25 * (CELLS // 1440)), "lon": ("cell", 0.25 * (CELLS % 1440)),
                       "cell_index": ("cell", CELLS)}).to_zarr(path, mode="w", consolidated=False)
    codes = (np.asarray(units) - 32760).astype(np.int16)
    if fill_at is not None:
        codes[fill_at] = -32768
    zarr.open_group(path).create_array("total_precipitation", data=codes, dimension_names=("time", "cell"), attributes={
        "scale_factor": 5e-6, "add_offset": 0.1638, "_FillValue": -32768})


@pytest.fixture
def world(tmp_path, monkeypatch):
    t = pd.date_range(DAYS[0], periods=24 * len(DAYS), freq="h")
    u = np.zeros((len(t), 3), int)
    u[24 * np.arange(1, 5), 0] = 400    # cell 0: 2 mm labelled 00 UTC = last hour of the PREVIOUS day
    u[24 * np.arange(5) + 6, 1] = 200   # cell 1: 1 mm in 05-06 and 3 mm in 06-07 UTC
    u[24 * np.arange(5) + 7, 1] = 600
    u[:, 2] = 0                         # cell 2: ERA5 never rains
    era5_store(tmp_path / "era5.zarr", t, u)
    era5_store(tmp_path / "tail.zarr", t[-1:] + pd.Timedelta(hours=1), [[400, 0, 0]])
    lat, lon = np.arange(89.5, -90, -1.0), np.arange(-179.5, 180)
    for day, mm in MM.items():
        d = pd.Timestamp(day)
        (tmp_path / f"mswep/{d:%Y}").mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(tmp_path / f"mswep/{d:%Y/%Y_%m_%d}.nc", "w") as f:
            for n, v in (("time", [0]), ("lat", lat), ("lon", lon)):
                f.createDimension(n, len(v))
                f.createVariable(n, "f8", (n,))[:] = v
            f["time"].units, f["time"].calendar = f"days since {day}", "standard"
            v = f.createVariable("precipitation", "f4", ("time", "lat", "lon"))
            v.units, v[:] = "mm s-1", mm / 86400
    for k, v in {"ERA5": str(tmp_path / "era5.zarr"), "TAIL": str(tmp_path / "tail.zarr"), "MSWEP": str(tmp_path / "mswep"),
                 "PERIOD": (str(DAYS[0].date()), str(DAYS[-1].date()))}.items():
        monkeypatch.setattr(fp, k, v)
    return tmp_path


def build(store):
    fp.init(store)
    fp.run_mswep(store, 2020)
    fp.run_ratio(store)
    fp.run_clim(store, 2020)
    fp.run_clim(store, 2021)
    return zarr.open_group(store, mode="r")


def test_end_labels_belong_to_the_previous_hour(world):
    u = fp.era5_units(DAYS)
    assert u.shape == (5, 24, 3)
    assert (u[:, 23, 0] == 400).all() and u[:, :23, 0].sum() == 0  # incl. the last day, from the tail store
    assert (u[:, 5, 1] == 200).all() and (u[:, 6, 1] == 600).all()
    assert np.array_equal(fp.era5_units(DAYS[1:3], np.array([2, 0])), u[1:3][:, :, [2, 0]])


def test_store_totals_and_sources(world):
    g = build(world / "p.zarr")
    p = g["precip"][:] * fp.SCALE_MM
    np.testing.assert_allclose(p[:2], [[3.0] * 3, [9.0] * 3], atol=0.01)
    r = np.array([12 / 4, 12 / 8, 1.0])  # December: MSWEP 3 + 9 mm over ERA5 2 x 2, 2 x 4, 0 mm
    np.testing.assert_allclose(g["ratio"][11], r, rtol=1e-6)
    np.testing.assert_allclose(p[2], [2 * r[0], 4 * r[1], 0], atol=0.01)   # 2020-12-31
    np.testing.assert_allclose(p[3:], [[2.0, 4.0, 0.0]] * 2, atol=0.01)    # January: no MSWEP day here -> ERA5 rain is absent, 1
    assert g["source"][:].tolist() == [1, 1, 2, 2, 2] and (g["day_status"][:] == 1).all()
    assert g["ratio"].attrs["n_no_era5_rain_but_mswep"] == 1


def test_hourly_closes_on_the_day_total(world):
    build(world / "p.zarr")
    t, h = fp.load_hourly("2020-12-29", "2021-01-02", store=world / "p.zarr")
    assert t[0] == DAYS[0] and len(t) == 120
    np.testing.assert_allclose(h.reshape(5, 24, 3).sum(1), zarr.open_group(world / "p.zarr")["precip"][:] * fp.SCALE_MM, rtol=1e-6)
    assert h[23, 0] == pytest.approx(3.0, abs=0.01) and h[:23, 0].sum() == 0
    np.testing.assert_allclose(h[[5, 6], 1], [0.75, 2.25], atol=0.01)
    np.testing.assert_allclose(h[:24, 2], 3 / 24, atol=0.001)  # ERA5 dry: uniform


def test_uniform_threshold_is_inclusive():
    u = np.zeros((1, 24, 2), int)
    u[0, 0] = [fp.UNIFORM_BELOW_UNITS, fp.UNIFORM_BELOW_UNITS + 1]
    h = fp.hourly_precip([[24.0, 24.0]], u)[0]
    np.testing.assert_allclose(h[:, 0], 1.0)
    assert h[0, 1] == 24.0 and h[1:, 1].sum() == 0


def test_bad_inputs_raise(world):
    with pytest.raises(ValueError, match="day total outside"):
        fp.pack([np.nan])
    with pytest.raises(ValueError, match="day total outside"):
        fp.pack([1400.0])
    fp.init(world / "q.zarr")
    with pytest.raises(FileNotFoundError):  # a year without its sums never yields a ratio
        fp.run_ratio(world / "q.zarr")
    with pytest.raises(ValueError, match="not written"):
        fp.load_hourly("2020-12-29", "2020-12-30", store=world / "q.zarr")
    with pytest.raises(ValueError, match="of the 24 hours"):
        fp.era5_units(pd.DatetimeIndex(["2021-01-03"]))
    t = pd.date_range(DAYS[0], periods=48, freq="h")
    era5_store(world / "era5.zarr", t, np.zeros((48, 3), int), fill_at=(5, 1))
    with pytest.raises(ValueError, match="missing rain"):
        fp.era5_units(DAYS[:1])


def test_mswep_day_rejects_a_wrong_file(world):
    w = dict(zip(("idx", "w", "lat", "lon"), fp.mswep_weights(CELLS, fp.MSWEP)))
    np.testing.assert_allclose(w["w"].sum(1), 1, rtol=1e-6)
    d = pd.Timestamp("2020-12-30")
    p = world / "mswep/2020/2020_12_30.nc"
    with netCDF4.Dataset(p, "a") as f:
        f["precipitation"][0, 0, 0] = np.nan  # north pole corner, not under a land cell
    np.testing.assert_allclose(fp.mswep_day(d, w, fp.MSWEP), 9.0, rtol=1e-5)
    with netCDF4.Dataset(p, "a") as f:
        f["precipitation"][0, :, :] = np.nan
    with pytest.raises(ValueError, match="missing or negative"):
        fp.mswep_day(d, w, fp.MSWEP)
    with netCDF4.Dataset(p, "a") as f:
        f["time"].units = "days since 2020-12-29"
    with pytest.raises(ValueError, match="time stamp"):
        fp.mswep_day(d, w, fp.MSWEP)
