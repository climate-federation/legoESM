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
# MSWEP 1 deg rain [mm] = day factor x (1 + 10 x row + column / 100): every source cell differs. The cells sit on 1 deg cell
# corners, so each averages 2 rows (sin-latitude weights) x 2 columns: rows 49|50 & cols 279|280, rows 74|75 & cols 69|70
# (15N 250E = 110W), rows 89|90 & cols 179|180 (0N 0E: ERA5 longitude seam).
MM = {"2020-12-29": 0.01, "2020-12-30": 0.03}  # ratios 3.0 and 3.7 at cells 0 and 1: below the cap
_S = np.sin(np.deg2rad([[40.125, 40, 39.875], [15.125, 15, 14.875], [0.125, 0, -0.125]]))
_NORTH = (_S[:, 0] - _S[:, 1]) / (_S[:, 0] - _S[:, 2])
FIELD = 1 + 10 * (np.array([50, 75, 90]) - _NORTH) + np.array([279.5, 69.5, 179.5]) / 100


def era5_store(path, times, units, fill_at=None, fill=-32768):
    """units: (hour, cell) rain in 0.005 mm, packed like the real store."""
    xr.Dataset(coords={"time": times, "lat": ("cell", 90 - 0.25 * (CELLS // 1440)), "lon": ("cell", 0.25 * (CELLS % 1440)),
                       "cell_index": ("cell", CELLS)}).to_zarr(path, mode="w", consolidated=False)
    codes = (np.asarray(units) - 32760).astype(np.int16)
    if fill_at is not None:
        codes[fill_at] = -32768
    zarr.open_group(path).create_array("total_precipitation", data=codes, dimension_names=("time", "cell"), fill_value=fill, attributes={
        "scale_factor": 5e-6, "add_offset": 0.1638, "_FillValue": -32768})


@pytest.fixture
def world(tmp_path, monkeypatch):
    t = pd.date_range(DAYS[0], periods=24 * len(DAYS), freq="h")
    u = np.zeros((len(t), 3), int)
    u[24 * np.arange(1, 5), 0] = [200, 1000, 400, 500]  # cell 0: labelled 00 UTC = last hour of the PREVIOUS day
    u[24 * np.arange(5) + 6, 1] = 200   # cell 1: 1 mm in 05-06 and 3 mm in 06-07 UTC
    u[24 * np.arange(5) + 7, 1] = 600
    u[:, 2] = 0                         # cell 2: ERA5 never rains
    era5_store(tmp_path / "era5.zarr", t, u)
    era5_store(tmp_path / "tail.zarr", t[-1:] + pd.Timedelta(hours=1), [[600, 0, 0]])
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
            v.units = "mm s-1"
            v[:] = mm * (1 + 10 * np.arange(180)[:, None] + np.arange(360) / 100) / 86400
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
    assert u[:, 23, 0].tolist() == [200, 1000, 400, 500, 600] and u[:, :23, 0].sum() == 0  # last day: tail store
    assert (u[:, 5, 1] == 200).all() and (u[:, 6, 1] == 600).all()
    assert np.array_equal(fp.era5_units(DAYS[1:3], np.array([2, 0])), u[1:3][:, :, [2, 0]])


def test_store_totals_and_sources(world):
    g = build(world / "p.zarr")
    p = g["precip"][:]
    np.testing.assert_allclose(p[:2], [0.01 * FIELD, 0.03 * FIELD], rtol=1e-5)
    r = np.array([0.04 * FIELD[0] / 6, 0.04 * FIELD[1] / 8, 1.0])  # December ERA5 sums 1 + 5, 4 + 4 and 0 mm
    np.testing.assert_allclose(g["ratio"][11], r, rtol=1e-5)
    np.testing.assert_allclose(p[2], [2 * r[0], 4 * r[1], 0], rtol=1e-5)           # 2020-12-31
    np.testing.assert_allclose(p[3:], [[2.5, 4, 0], [3, 4, 0]], rtol=1e-6)         # no January MSWEP day here: ratio 1
    assert g["source"][:].tolist() == [1, 1, 2, 2, 2] and (g["day_status"][:] == 1).all()
    assert g["ratio"].attrs["n_no_era5_rain_but_mswep"] == 1


def test_ratio_pools_years_and_is_capped(world, monkeypatch):
    store = world / "p.zarr"
    fp.init(store)
    monkeypatch.setattr(fp, "PERIOD", ("2019-01-01", "2021-01-02"))
    for y, q, e in ((2019, [10, 60, 0], [1, 1, 0]), (2020, [10, 60, 0], [9, 1, 0])):
        np.savez(fp.parts_dir(store) / f"{y}.npz", mswep=np.tile(q, (12, 1)), era5=np.tile(e, (12, 1)))
        pd.DataFrame(columns=fp.REPLACED).to_csv(fp.parts_dir(store) / f"{y}.replaced.csv", index=False)
    np.testing.assert_allclose(fp.run_ratio(store), [[2, 60, 1]] * 12)  # mean of the yearly ratios would be 5.6 at cell 0
    fp.run_clim(store, 2020)  # 2020-12-31: ERA5 2, 4, 0 mm
    np.testing.assert_allclose(zarr.open_group(store)["precip"][2], [4, 4 * fp.RATIO_CAP, 0], rtol=1e-6)
    assert fp.RATIO_CAP == 5


def test_lost_ratio_chunk_is_not_zero_rain(world):
    store = world / "p.zarr"
    fp.init(store)
    fp.run_mswep(store, 2020)
    fp.run_ratio(store)
    for c in (store / "ratio/c").rglob("*"):
        if c.is_file():
            c.unlink()
    with pytest.raises(ValueError, match="missing or negative day totals"):
        fp.run_clim(store, 2020)


def test_finished_steps_refuse_to_run_twice(world):
    store = world / "p.zarr"
    build(store)
    listed = fp.replaced_csv(store).read_text()
    (fp.parts_dir(store) / "2020.replaced.csv").write_text("day,cell,mswep_mm,era5_mm\n2020-12-29,0,1,1\n")
    for f in (lambda: fp.init(store), lambda: fp.run_mswep(store, 2020), lambda: fp.run_ratio(store)):
        with pytest.raises(FileExistsError):
            f()
    assert fp.replaced_csv(store).read_text() == listed and len(fp.replaced_list(store).day.dt.year) == 0


def test_hourly_closes_on_the_day_total(world):
    build(world / "p.zarr")
    t, h = fp.load_hourly("2020-12-29", "2021-01-02", store=world / "p.zarr")
    assert t[0] == DAYS[0] and len(t) == 120
    np.testing.assert_allclose(h.reshape(5, 24, 3).sum(1), zarr.open_group(world / "p.zarr")["precip"][:], rtol=1e-6)
    np.testing.assert_allclose(h[23, 0], 0.01 * FIELD[0], rtol=1e-5)
    assert h[:23, 0].sum() == 0
    np.testing.assert_allclose(h[[5, 6], 1], [0.0025 * FIELD[1], 0.0075 * FIELD[1]], rtol=1e-5)
    np.testing.assert_allclose(h[:24, 2], 0.01 * FIELD[2] / 24, rtol=1e-5)  # ERA5 dry: uniform
    np.testing.assert_array_equal(fp.load_hourly("2020-12-29", "2021-01-02", 1, world / "p.zarr")[1], h[:, [1]])


def test_uniform_threshold_is_inclusive():
    u = np.zeros((1, 24, 2), int)
    u[0, 0] = [10, 11]  # 0.050 and 0.055 mm
    h = fp.hourly_precip([[24.0, 24.0]], u)[0]
    np.testing.assert_allclose(h[:, 0], 1.0)
    assert h[0, 1] == 24.0 and h[1:, 1].sum() == 0


def test_bad_inputs_raise(world):
    fp.init(world / "q.zarr")
    with pytest.raises(FileNotFoundError):  # a year without its sums never yields a ratio
        fp.run_ratio(world / "q.zarr")
    with pytest.raises(ValueError, match="not written"):
        fp.load_hourly("2020-12-29", "2020-12-30", store=world / "q.zarr")
    zarr.open_group(world / "q.zarr")["day_status"][:] = 1  # status without data, as after a lost chunk
    with pytest.raises(ValueError, match="missing day totals"):
        fp.load_hourly("2020-12-29", "2020-12-30", store=world / "q.zarr")
    with pytest.raises(ValueError, match="exactly once"):
        fp.era5_units(pd.DatetimeIndex(["2021-01-03"]))
    era5_store(world / "tail.zarr", pd.DatetimeIndex(["2021-01-02T23:00"]), [[1, 1, 1]])  # tail repeats the last hour
    with pytest.raises(ValueError, match="exactly once"):
        fp.era5_units(DAYS[-1:])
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
    np.testing.assert_allclose(fp.mswep_day(d, w, fp.MSWEP), 0.03 * FIELD, rtol=1e-5)
    for bad in (np.nan, np.inf):  # an infinite spike must not pass for a false extreme
        with netCDF4.Dataset(p, "a") as f:
            f["precipitation"][0, :, :] = bad
        with pytest.raises(ValueError, match="missing or negative"):
            fp.mswep_day(d, w, fp.MSWEP)
    with netCDF4.Dataset(p, "a") as f:
        f["time"].units = "days since 2020-12-29"
    with pytest.raises(ValueError, match="time stamp"):
        fp.mswep_day(d, w, fp.MSWEP)


def test_lost_era5_chunk_is_not_rain(world):
    t = pd.date_range(DAYS[0], periods=48, freq="h")
    for fill, match in ((-32768, "missing rain"), (0, "lost chunk")):
        era5_store(world / "era5.zarr", t, np.zeros((48, 3), int), fill=fill)
        for c in (world / "era5.zarr/total_precipitation/c").rglob("*"):
            if c.is_file():
                c.unlink()
        with pytest.raises(ValueError, match=match):
            fp.era5_units(DAYS[:1])


def test_false_rain_marks_spikes_and_their_ring():
    cells = np.array([100 * 1440 + c for c in (1437, 1438, 1439, 0, 1, 3, 700, 701, 900, 901)])  # 0 follows 1439 across the seam
    e = np.full((4, 10), 2.0)  # ERA5: the day before, two days, the day after
    q = np.tile([51.0, 60, 601, 300, 49, 500, 599, 599, 601, 60], (2, 1))
    e[3, 8:] = 60.2  # day 1: ERA5 has 60.2 mm on the following day
    m = fp.false_rain(q, e, cells)
    assert m[0].tolist() == [True] * 4 + [False] * 4 + [True] * 2  # 49 mm breaks the chain to 500; 599 alone is no spike
    assert m[1].tolist() == [True] * 4 + [False] * 6  # 601 mm is less than 10 x 60.2
    corner = np.array([100 * 1440 + 5, 101 * 1440 + 6, 102 * 1440 + 8])  # a diagonal neighbour belongs to the ring, a gap ends it
    assert fp.false_rain(np.array([[700.0, 90, 90]]), np.ones((3, 3)), corner).tolist() == [[True, True, False]]
    spiral = np.array([100 * 1440 + 1439, 101 * 1440, *(102 * 1440 + np.arange(1, 1439)), 103 * 1440 + 1439, 104 * 1440])
    assert fp.false_rain(np.r_[700.0, np.full(1441, 90.0)][None], np.ones((3, 1442)), spiral).all()  # more than one turn
    assert not fp.false_rain(np.full((2, 10), 787.0), np.full((4, 10), 78.7), cells).any()


def test_false_rain_is_replaced_listed_and_kept_out_of_the_ratio(world):
    with netCDF4.Dataset(world / "mswep/2020/2020_12_30.nc", "a") as f:
        f["precipitation"][:] = f["precipitation"][:] * 100  # 1500 .. 2700 mm on the second day
    g = build(world / "p.zarr")
    np.testing.assert_allclose(g["precip"][:2], [0.01 * FIELD, [5, 4, 0]], rtol=1e-5)  # ERA5's own day totals
    r = np.array([0.01 * FIELD[0], 0.01 * FIELD[1] / 4, 1])  # only the first day is left: ERA5 1, 4 and 0 mm
    np.testing.assert_allclose(g["ratio"][11], r, rtol=1e-5)
    x = fp.replaced_list(world / "p.zarr")
    np.testing.assert_allclose(np.load(fp.parts_dir(world / "p.zarr") / "2020.npz")["raw_max"], [0.01 * FIELD.max(), 3 * FIELD.max()], rtol=1e-5)
    assert (x.day == "2020-12-30").all() and x.cell.tolist() == [0, 1, 2] and g.attrs["n_mswep_cell_days_replaced_by_era5"] == 3
    np.testing.assert_allclose(x[["mswep_mm", "era5_mm"]], np.stack([3 * FIELD, [5, 4, 0]], 1), rtol=1e-5)
    np.testing.assert_allclose(x[["lat", "lon"]], np.stack([90 - 0.25 * (CELLS // 1440), 0.25 * (CELLS % 1440)], 1))
