"""The runs in the protocol's files: units, signs, who lends whom its first years, and what is refused."""
import csv

import numpy as np
import pytest
import xarray as xr
import yaml

from legoesm import constants
from legoesm.grids.latlon import create_latlon_grid
from legoesm.land.surface_params import CLM5_PFT_NAMES
from scripts.data import trendy_submission as M
from scripts.run import run_lmip_biophys as driver
from scripts.run import trendy_runs as T

GRID = create_latlon_grid(4)
LAT, LON = np.rad2deg(np.asarray(GRID.lat2d)[:, 0]), np.rad2deg(np.asarray(GRID.lon2d)[0])
LAND = np.where(LAT[:, None] < -60, 0.0, 0.5) * np.ones((4, 8))
DAYS, MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]), np.arange(1, 13)
FLUX = {"c_gpp": 8.64, "c_r_auto": 4.0, "c_unmet_npp_deficit": 0.5, "c_r_het": 2.0, "c_fire": 0.3, "f_luc": 0.2, "NBP": 2.64}
TAPED = {v for tape in yaml.safe_load(T.TAPES.read_text())["tapes"] if tape["name"] == "monthly" for v in tape["vars"]}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """S2 and S1 over four years, S1 on its own from the third; the pools of S1 are 100 times larger."""
    for k, v in dict(FIRST_YEAR=1919, FIRST_OWN_YEAR=1921, LAST_YEAR=1922).items():
        monkeypatch.setattr(T, k, v)
    monkeypatch.setattr(M, "cover_of_runs", lambda config, lat: lambda year: np.full((17, 4, 8), year / 17000))
    xr.Dataset({"burned_area": (("year", "month", "lat", "lon"), np.arange(1700, 1923)[:, None, None, None] * np.full((1, 12, 4, 8), 1e-5))},
               coords={"year": np.arange(1700, 1923), "lat": LAT, "lon": LON}).to_netcdf(tmp_path / "burned.nc")
    (tmp_path / "spinup.yaml").write_text(yaml.safe_dump({"surfdata": {"path": "-"}, "forcing": {"burned_area_file": str(tmp_path / "burned.nc")}}))

    def write(run, year, scale=1.0, **changes):
        folder = tmp_path / run
        folder.mkdir(exist_ok=True)
        full = lambda v: (("time", "lat", "lon"), np.where(LAND > 0, np.broadcast_to(np.reshape(v, (-1, 1, 1)), (12, 4, 8)), np.nan))
        data = {k: (*full(FLUX.get(k, scale * MONTH if k == "C_fol" else scale if k.startswith("C_") else 3.0)), {"units": driver._VAR_META[k]["units"]}) for k in TAPED}
        data |= {k: (*full(v), data[k][2]) for k, v in changes.items()}
        xr.Dataset({**data, "n_steps": ("time", DAYS * 24.0), "land_fraction": (("lat", "lon"), LAND)}, coords={"lat": LAT, "lon": LON},
                   attrs={"year_label": str(year), "dt": 3600.0}).to_netcdf(folder / f"lmip_biophys.monthly.{year}.nc")
        nbp = np.sum(np.broadcast_to(changes.get("NBP", FLUX["NBP"]), 12) * DAYS) * (LAND * np.asarray(GRID.area)).sum() / 1e15
        with (folder / "years.csv").open("a", newline="") as f:
            w = csv.DictWriter(f, ("year", "NBP"))
            if f.tell() == 0:
                w.writeheader()
            w.writerow({"year": year, "NBP": nbp})

    for year in range(1919, 1923):
        write("S2", year)
    for year in (1921, 1922):
        write("S1", year, scale=100.0)
    return tmp_path, write


def test_every_variable_can_be_made_from_the_output_of_the_runs():
    made = {**M.MONTHLY, **M.ANNUAL}
    assert {k for _, weights in made.values() for k in weights} | {k for v in M.POOLS.values() for k in v[2]} <= TAPED


def test_units_signs_and_borrowed_years(runs):
    root, _ = runs
    M.main(["--root", str(root), "--run", "S1", "--out", str(root / "out")])
    read = lambda name: xr.open_dataset(root / "out" / f"legoESM_S1_{name}.nc", decode_times=False)
    kg_per_s = 1e-3 / 86400
    expected = {"gpp": 1e-7, "ra": 3.5 * kg_per_s, "npp": 5.14 * kg_per_s, "rh": 2 * kg_per_s, "fFire": 0.3 * kg_per_s, "fLuc": 0.2 * kg_per_s,
                "nbp": 2.64 * kg_per_s, "evapotrans": 3 / 86400, "mrro": 3.0, "tas": 3.0, "fVegLitter": 9 * kg_per_s, "fLitterSoil": 6 * kg_per_s}
    for name, value in expected.items():
        with read(name) as ds:
            assert ds[name].dims == ("time", "latitude", "longitude") and ds.sizes["time"] == 48
            np.testing.assert_allclose(ds[name].values[:, 1:], value, rtol=1e-6, err_msg=name)
            assert np.isnan(ds[name].values[:, 0]).all() and ds[name].encoding["_FillValue"] == -99999                # no land south of 60 S
    with read("cVeg") as ds:                                                                                          # 1919 and 1920 are those of S2
        np.testing.assert_allclose(ds.cVeg.values[:, 2, 0], np.repeat([1e-3, 1e-1], 24), rtol=1e-6)
        assert ds.cVeg.units == "kg m-2" and ds.time.units == "days since 1700-01-01 00:00:00"
        np.testing.assert_allclose(ds.time.values[[0, 1, -1]], [219 * 365 + 15.5, 219 * 365 + 45, 223 * 365 - 15.5])
    with read("cLeaf") as ds:                                                                                         # the mean of the days of a year
        np.testing.assert_allclose(ds.cLeaf.values[:, 2, 0], np.array([1e-3, 1e-3, 1e-1, 1e-1]) * (DAYS * MONTH).sum() / 365, rtol=1e-6)
    with read("cSoilPools") as ds:
        assert ds.cSoilPools.shape == (4, 3, 4, 8) and list(ds.pool.values) == ["active", "slow", "passive"]
    with read("fVegSoil") as ds:
        assert float(np.abs(ds.fVegSoil).max()) == 0
    with read("cLitter") as ds:
        assert "share one pool" in ds.cLitter.comment
    with read("rhPools") as ds:
        assert ds.rhPools.shape == (48, 3, 4, 8)
    with read("oceanCoverFrac") as ds:
        np.testing.assert_allclose(ds.oceanCoverFrac.values[0], 1 - LAND)
        assert "whole cell" in ds.attrs["area"] and "no land south of 60 S" in ds.oceanCoverFrac.comment
    with read("landCoverFrac") as ds:                                                                                 # S1 keeps the plants of 1700
        np.testing.assert_allclose(ds.landCoverFrac.values, np.where(LAND > 0, 1700 / 17000 * LAND, np.nan) * np.ones((4, 17, 1, 1)), rtol=1e-6)
        assert tuple(ds.pft.values) == tuple(CLM5_PFT_NAMES)
    with read("burntArea") as ds:                                                                                     # and burns the area of the year
        np.testing.assert_allclose(ds.burntArea.values[::12, 2, 0], np.arange(1919, 1923) * 1e-5 * 0.5, rtol=1e-6)
    table = np.genfromtxt(root / "out" / "legoESM_S1_zonalNBP.txt", delimiter=",", names=True)
    row = np.asarray(GRID.area).sum(1) * 0.5 * 2.64 * 365 / 1e15                                                      # latitudes -67.5, -22.5, 22.5, 67.5
    np.testing.assert_allclose([table[k][0] for k in ("Year", "Global", "North", "Tropics", "South")], [1919, row[1:].sum(), row[3], row[1] + row[2], 0], atol=2e-6)
    np.testing.assert_allclose(4 * np.pi * constants.R_earth ** 2, np.asarray(GRID.area).sum(), rtol=1e-3)


def test_s0_burns_the_area_of_1700(runs):
    root, write = runs
    for year in range(1919, 1923):
        write("S0", year)
    M.convert(root, "S0", root / "out")
    with xr.open_dataset(root / "out" / "legoESM_S0_burntArea.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds.burntArea.values[:, 2, 0], 1700e-5 * 0.5, rtol=1e-6)


@pytest.mark.parametrize("changes, message", [
    ({"c_fire": 0.4}, "differs from nbp"),                                                # a flux that nbp does not hold
    ({"c_gpp": np.where(MONTH == 7, np.nan, 8.64)}, "gpp: no value at 24 places"),
    ({"T_air": np.where(MONTH == 7, np.nan, 280.0)}, "tas: no value at 24 places"),
    ({"NBP": 2.64 + 0.5 * np.eye(12)[3], "c_gpp": 8.64 + 0.5 * np.eye(12)[3]}, "sums to")])     # not the year that was checked
def test_files_that_do_not_add_up_are_refused(runs, changes, message):
    root, write = runs
    checked = (root / "S2" / "years.csv").read_text()
    write("S2", 1920, **changes)
    (root / "S2" / "years.csv").write_text(checked)
    with pytest.raises(ValueError, match=message):
        M.convert(root, "S2", root / "out")


def test_a_place_without_plant_cover_is_refused(runs, monkeypatch):
    root, _ = runs
    monkeypatch.setattr(M, "cover_of_runs", lambda config, lat: lambda year: np.where(np.arange(8) == 3, np.nan, np.full((17, 4, 8), 0.1)))
    with pytest.raises(ValueError, match="landCoverFrac: no value at 3 places"):
        M.convert(root, "S2", root / "out")


def test_an_unfinished_run_is_refused(runs):
    root, _ = runs
    table = root / "S1" / "years.csv"
    table.write_text("\n".join(table.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="S1: 1 years are not finished and checked, the first is 1922"):
        M.convert(root, "S1", root / "out")
