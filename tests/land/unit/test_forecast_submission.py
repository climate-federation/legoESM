"""The forecast project's files: a year made of two runs, days against months, units, and what is refused."""
import numpy as np
import pytest
import xarray as xr
import yaml

from legoesm.grids.latlon import create_latlon_grid
from legoesm.land.output_tapes import load_output_config
from legoesm.land.surface_params import CLM5_PFT_NAMES
from scripts.data import forecast_submission as F
from scripts.data import trendy_submission as T
from scripts.run import run_lmip_biophys as driver

GRID = create_latlon_grid(4)
LAT, LON = np.rad2deg(np.asarray(GRID.lat2d)[:, 0]), np.rad2deg(np.asarray(GRID.lon2d)[0])
LAND = np.where(LAT[:, None] < -60, 0.0, 0.5) * np.ones((4, 8))
FLUX = {"c_gpp": 8.64, "c_r_auto": 4.0, "c_unmet_npp_deficit": 0.5, "c_r_het": 2.0, "c_fire": 0.3, "f_luc": 0.2, "NBP": 2.64, "T_sfc": 290.0, "lhflx": 80.0, "shflx": 30.0}
TAPED = {t["name"]: t["vars"] for t in yaml.safe_load((F.REPO / "config/output/elnino_forecast_runs.yaml").read_text())["tapes"]}
MONTH_OF_DAY = np.repeat(np.arange(12), F.MONTH_DAYS)


def write(folder, year, months, first_year=None, **changes):
    """What the driver writes for ``months`` (slice) of ``year``: ``LAI`` is the day of the year, all else is constant."""
    folder.mkdir(exist_ok=True)
    days = np.flatnonzero(np.isin(MONTH_OF_DAY, np.arange(12)[months]))
    offset = 365.0 * (year - (first_year or year))
    lai = days + 0.5
    of_month = np.array([lai[MONTH_OF_DAY[days] == m].mean() for m in np.arange(12)[months]])
    for tape, middle, length, leaf in (("daily", days + 0.5, np.ones(days.size), lai), ("monthly", of_month, F.MONTH_DAYS[months], of_month)):
        full = lambda v: (("time", "lat", "lon"), np.where(LAND > 0, np.broadcast_to(np.reshape(v, (-1, 1, 1)), (middle.size, 4, 8)), np.nan))
        data = {k: (*full(leaf if k == "LAI" else changes.get(k, FLUX.get(k, 3.0))), {"units": driver._VAR_META[k]["units"]}) for k in TAPED[tape]}
        xr.Dataset({**data, "n_steps": ("time", length * 24.0), "land_fraction": (("lat", "lon"), LAND)},
                   coords={"time": middle + offset, "lat": LAT, "lon": LON}, attrs={"dt": 3600.0, "year_label": str(year)}).to_netcdf(folder / f"lmip_biophys.{tape}.{year}.nc")


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """S2 of 2025 and of January to November 2026, and one forecast from December 2026 to June 2027."""
    monkeypatch.setattr(T, "cover_of_runs", lambda config, lat: lambda year: np.full((17, 4, 8), year / 17000))
    xr.Dataset({"burned_area": (("year", "month", "lat", "lon"), np.arange(2025, 2028)[:, None, None, None] * 1e-5 + np.arange(12)[:, None, None] * 1e-3 * np.ones((3, 12, 4, 8)))},
               coords={"year": np.arange(2025, 2028), "lat": LAT, "lon": LON}).to_netcdf(tmp_path / "burned.nc")
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({"surfdata": {"path": "-", "cover_year": 2010}, "forcing": {"burned_area_file": str(tmp_path / "burned.nc")}}))
    write(tmp_path / "S2", 2025, slice(0, 12))
    write(tmp_path / "S2", 2026, slice(0, 11), first_year=2021)
    write(tmp_path / "S2_m07", 2026, slice(11, 12))
    write(tmp_path / "S2_m07", 2027, slice(0, 6), first_year=2026)
    return tmp_path


def convert(root, folders, years, name, last_month=12):
    F.main(["--config", str(root / "run.yaml"), "--folders", *(str(root / f) for f in folders), "--years", *map(str, years), "--last-month", str(last_month), "--name", name, "--out", str(root / "out")])
    return lambda v: xr.open_dataset(root / "out" / f"legoESM_{name}_{v}.nc", decode_times=False)


def test_the_output_block_holds_what_the_files_need_and_the_driver_takes_it():
    assert {k for _, weights in F.MONTHLY.values() for k in weights} <= set(TAPED["monthly"])
    assert {k for name in F.DAILY for k in F.MONTHLY[name][1]} <= set(TAPED["daily"])
    tapes = load_output_config(F.REPO / "config/output/elnino_forecast_runs.yaml")
    assert [t.freq for t in tapes] == ["monthly", "daily", "annual"] and {v for t in tapes for v in t.vars} <= set(driver._VAR_META)


def test_a_forecast_joins_the_shared_months_and_its_own(runs):
    read = convert(runs, ("S2", "S2_m07"), (2026, 2027), "S2_m07", 6)
    kg_per_s, start = 1e-3 / 86400, 66 * 365
    for name, value in {"gpp": 1e-7, "ra": 3.5 * kg_per_s, "rh": 2 * kg_per_s, "fFire": 0.3 * kg_per_s, "nbp": 2.64 * kg_per_s, "evapotrans": 3 / 86400,
                        "skinT": 290.0, "hfls": 80.0, "hfss": 30.0}.items():
        for file, n in ((name, 18), (f"{name}_daily", 365 + 181)):
            with read(file) as ds:
                assert ds[name].dims == ("time", "latitude", "longitude") and ds.sizes["time"] == n and ds.attrs["simulation"] == "S2_m07"
                np.testing.assert_allclose(ds[name].values[:, 1:], value, rtol=1e-6, err_msg=file)
                assert np.isnan(ds[name].values[:, 0]).all()                                                          # no land south of 60 S
    with read("lai_daily") as ds:                                                                                     # days in their order across the seam and the year
        np.testing.assert_allclose(ds.lai.values[:, 2, 0], np.r_[np.arange(365), np.arange(181)] + 0.5)
        np.testing.assert_allclose(ds.time.values, start + np.arange(546) + 0.5)
        assert ds.time.units == "days since 1960-01-01 00:00:00" and "area of land" in ds.attrs["area"]
    with read("lai") as ds:
        np.testing.assert_allclose(ds.time.values[[0, 11, 12, 17]], start + np.array([15.5, 349.5, 380.5, 365 + 166]))
        np.testing.assert_allclose(ds.lai.values[[0, 11, 12, 17], 2, 0], [15.5, 349.5, 15.5, 166])
    with read("burntArea") as ds:                                                                                     # per cent of the cell, in the months of the run
        assert ds.burntArea.units == "%" and "in proportion" in ds.burntArea.comment and "whole cell" in ds.attrs["area"]
        np.testing.assert_allclose(ds.burntArea.values[:, 2, 0], 50 * np.r_[2026e-5 + np.arange(12) * 1e-3, 2027e-5 + np.arange(6) * 1e-3], rtol=1e-6)
    with read("landCoverFrac") as ds:                                                                                 # the plants of 2010 in every year
        np.testing.assert_allclose(ds.landCoverFrac.values[:, :, 2, 0], 50 * 2010 / 17000, rtol=1e-6)
        assert ds.sizes["time"] == 2 and tuple(ds.pft.values) == tuple(CLM5_PFT_NAMES)


@pytest.mark.parametrize("folders, years, last_month, message", [
    (("S2",), (2025, 2027), 6, "2026 has the months"),                                    # S2 ends in November
    (("S2", "S2_m07"), (2026, 2027), 7, "2027 has the months"),                           # the forecast stopped a month early
    (("S2_m07",), (2026, 2026), 12, "do not follow each other from January 1 on"),        # the shared months are missing
    (("S2",), (2024, 2025), 12, "no monthly means of 2024")])
def test_a_run_with_a_gap_is_refused(runs, folders, years, last_month, message):
    with pytest.raises(ValueError, match=message):
        convert(runs, folders, years, "S2", last_month)


@pytest.mark.parametrize("changes, message", [
    ({"c_fire": 0.4}, "differs from nbp"),
    ({"T_sfc": np.nan}, "no value at 24 places")])
def test_files_that_do_not_add_up_are_refused(runs, changes, message):
    write(runs / "S2", 2025, slice(0, 12), **changes)
    with pytest.raises(ValueError, match=message):
        convert(runs, ("S2",), (2025, 2025), "S2")


def test_days_of_another_run_are_refused(runs):
    (runs / "S2" / "lmip_biophys.monthly.2025.nc").rename(runs / "monthly.nc")
    write(runs / "S2", 2025, slice(0, 12), lhflx=81.0)
    (runs / "monthly.nc").replace(runs / "S2" / "lmip_biophys.monthly.2025.nc")
    with pytest.raises(ValueError, match="the days of hfls do not have the mean of their month"):
        convert(runs, ("S2",), (2025, 2025), "S2")


@pytest.mark.parametrize("file, change", [
    ("S2_m07/lmip_biophys.monthly.2026.nc", lambda ds: ds.assign_attrs(year_label="2027")),
    ("S2_m07/lmip_biophys.monthly.2026.nc", lambda ds: ds.assign(land_fraction=(("lat", "lon"), ds.land_fraction.values[::-1]))),
    ("S2_m07/lmip_biophys.daily.2027.nc", lambda ds: ds.assign_coords(lon=ds.lon + 45.0))])          # the only part of a later year
def test_a_file_of_another_year_or_other_places_is_refused(runs, file, change):
    with xr.open_dataset(runs / file, decode_times=False) as ds:
        good = ds.load()
    change(good).to_netcdf(runs / file)
    with pytest.raises(ValueError, match="or other places than the first file"):
        convert(runs, ("S2", "S2_m07"), (2026, 2027), "S2_m07", 6)
