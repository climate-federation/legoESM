"""The TRENDY runs S0-S6: what follows the calendar in each, how their pieces chain, and the table of finished years."""
import copy
import csv
import hashlib
import json
import shutil
from argparse import Namespace

import numpy as np
import pytest
import yaml

from legoesm import constants
from legoesm.land.lmip_config import validate_config
from scripts.run import run_lmip_biophys as driver
from scripts.run import trendy_runs as T
from scripts.validate.land_carbon_flux_closure import POOLS, PRODUCTS

YEARS = (1701, 1900, 1920, 1921, 2025)
HELD, RECYCLED, REAL = (1700,) * 5, (1901, 1920, 1920, 1901, 1905), (1901, 1920, 1920, 1921, 2025)
# Year of the CO2, the weather, the plant cover and the burned area in each of YEARS.
PROTOCOL = {"S0": (HELD, RECYCLED, HELD, HELD), "S1": (YEARS, RECYCLED, HELD, YEARS), "S2": (YEARS, REAL, HELD, YEARS),
            "S3": (YEARS, REAL, YEARS, YEARS), "S4": (HELD, RECYCLED, YEARS, YEARS), "S5": (YEARS, RECYCLED, YEARS, YEARS),
            "S6": (HELD, REAL, YEARS, YEARS)}
BASE, TAPES = (yaml.safe_load(p.read_text()) for p in (T.REPO / "config/lmip/gcb2026_trendy_spinup.yaml", T.TAPES))


@pytest.mark.parametrize("run", PROTOCOL)
def test_each_run_follows_the_calendar_as_the_protocol_says(run):
    first = 1921 if run in T.BRANCHES_FROM else 1701
    config = validate_config(T.configuration(run, first, 2025, "state.npz", BASE, TAPES))
    args = driver.args_from_config(config, Namespace(output_dir="", restart_from=""))
    for i, year in enumerate(YEARS):
        if year >= first:
            co2 = 1700 if (args.co2_fixed_ppm, args.co2_file) == (277.58, "") else year
            assert (co2, driver.weather_year_of(args, year), driver.cover_year_of(args, year), args.burned_area_year or year) == tuple(k[i] for k in PROTOCOL[run]), year
    assert args.n_steps * args.dt == (2026 - first) * 365 * 86400 and args.restart_from == "state.npz"
    assert config.physics == validate_config(copy.deepcopy(BASE)).physics and config.raw["land_use_change"]["scheme"] == "clearing" and config.raw["land_use_change"]["harvest_file"] and args.burned_area_file
    assert {v for tape in TAPES["tapes"] for v in tape["vars"]} <= set(driver._VAR_META)
    with pytest.raises(ValueError, match="has no years"):
        T.configuration(run, first - 1, 2025, "state.npz", BASE, TAPES)


def test_runs_that_differ_only_in_climate_are_one_until_1920():
    for run, parent in T.BRANCHES_FROM.items():
        assert [k[:3] for k in PROTOCOL[run]] == [k[:3] for k in PROTOCOL[parent]] and PROTOCOL[run] != PROTOCOL[parent]


def _spun_up(folder, **other):
    """Last state of a spin-up that used a fitted parameter file, with its configuration beside it."""
    fit = folder / "fit.nc"
    fit.write_text("fitted")
    state = dict(carbon_C_wood=np.arange(3.0), t_end_s=np.float64(5 * 365 * 86400), cover_year=1700)
    meta = {"year": 1916, "year_final": 1921, "doy_final": 0, "hour_final": 0, "forcing": "CRU-JRA",
            "carbon_parameters": f"{fit} md5 {hashlib.md5(b'fitted').hexdigest()}", **other}
    np.savez(folder / "restart_1921_d000h00.npz", metadata_json=json.dumps(meta), **state)
    (folder / "config.yaml").write_text(yaml.safe_dump({**BASE, "physics": {**BASE["physics"], "carbon_parameters": str(fit)}}))
    return folder / "restart_1921_d000h00.npz", state, fit


def test_pieces_continue_from_the_last_state(tmp_path):
    root, (spun_up, state, fit) = tmp_path / "runs", _spun_up(tmp_path)
    T.main(["start", "--root", str(root), "--state", str(spun_up)])
    assert sorted(p.name for p in root.iterdir()) == ["S0", "S2", "S3", "S4", "spinup.yaml"]
    with np.load(root / "S3" / "restart_1701_d000h00.npz") as z:
        dated = json.loads(str(z["metadata_json"]))
        assert (dated["year"], dated["year_final"], dated["forcing"], float(z["t_end_s"])) == (1701, 1701, "CRU-JRA", 0.0)
        np.testing.assert_array_equal(z["carbon_C_wood"], state["carbon_C_wood"])

    def piece(run, *finished):
        for year in finished:
            shutil.copy(root / "S0" / "restart_1701_d000h00.npz", root / run / f"restart_{year}_d000h00.npz")
        path = T.next_piece(root, run, 10)
        config = path and yaml.safe_load(path.read_text())
        assert config is None or config["physics"]["carbon_parameters"] == str(fit)          # the spin-up's own values, not the defaults
        return config and (config["forcing"]["year_start"], config["forcing"]["year_end"], config["restart"]["from"].split("/")[-2:])

    assert piece("S3") == (1701, 1710, ["S3", "restart_1701_d000h00.npz"])
    (root / "S3" / "restart_1712_d000h00.part.npz").touch()                       # a job was killed while it wrote this one
    assert piece("S3", 1710, 1711) == (1711, 1720, ["S3", "restart_1711_d000h00.npz"])
    with pytest.raises(ValueError, match="state of S3 in 1921"):
        piece("S5")
    assert piece("S3", 1921)[0] == 1921
    assert piece("S5") == (1921, 1930, ["S5", "restart_1921_d000h00.npz"]) and (root / "S5" / "restart_1921_d000h00.npz").exists()
    assert piece("S3", 2020)[:2] == (2020, 2025)
    assert piece("S3", 2026) is None
    with pytest.raises(FileExistsError):                                          # never over the states of runs under way
        T.start(root, spun_up)
    fit.write_text("fitted again")
    with pytest.raises(ValueError, match="was made with the carbon parameters"):
        piece("S5")
    with pytest.raises(ValueError, match="last state of a spin-up"):
        T.start(tmp_path / "other", _spun_up(tmp_path, year_final=1916)[0])


def test_a_leap_takes_out_the_plants_of_the_years_left_out(tmp_path, monkeypatch):
    from legoesm.land.carbon.config import CarbonState
    folder = tmp_path / "S3"
    folder.mkdir()
    pools = {k: np.array([100.0, 200.0, 300.0]) * (i + 1) for i, k in enumerate(CarbonState._fields)}
    meta = {"year": 1701, "year_final": 1703, "doy_final": 0, "hour_final": 0, "carbon_parameters": "default"}
    np.savez(folder / "restart_1703_d000h00.npz", metadata_json=json.dumps(meta), cover_year=1702, t_end_s=np.float64(7.0), theta=np.arange(3.0),
             **{f"carbon_{k}": v for k, v in pools.items()}, **{f"product_{k}": np.ones(3) for k in ("C_year", "C_decade", "C_century")})
    # Rainforest: all of it stays; half becomes crop; forest and grass, of which only grass goes.
    before, now = np.zeros((3, 17)), np.zeros((3, 17))
    before[:, 4], now[:, 4], now[1, 15] = [1.0, 1.0, 0.5], [1.0, 0.5, 0.5], 0.5
    before[2, 14], now[2, 14], now[2, 15] = 0.5, 0.25, 0.25
    T.leap(tmp_path, "S3", 1720, {1702: before, 1720: now}.__getitem__)
    assert sorted(p.name for p in folder.iterdir()) == ["left_restart_1703_d000h00.npz", "restart_1720_d000h00.npz"]
    with np.load(folder / "restart_1720_d000h00.npz") as z:
        for name, left in (("C_wood", [1.0, 0.5, 1.0]), ("C_fol", [1.0, 0.5, 0.75]), ("C_root", [1.0, 0.5, 0.75]), ("C_lit", 1.0), ("C_som_slow", 1.0)):
            np.testing.assert_allclose(z[f"carbon_{name}"], np.multiply(left, pools[name]), err_msg=name)
        assert all(not z[f"product_{k}"].any() for k in ("C_year", "C_decade", "C_century")) and int(z["cover_year"]) == 1720
        dated = json.loads(str(z["metadata_json"]))
        assert (dated["year"], dated["year_final"], dated["leapt_from"], dated["carbon_parameters"]) == (1720, 1720, 1703, "default")
        np.testing.assert_array_equal(z["theta"], np.arange(3.0))
        assert float(z["t_end_s"]) == 0.0
    (tmp_path / "spinup.yaml").write_text(yaml.safe_dump(BASE))
    config = yaml.safe_load(T.next_piece(tmp_path, "S3", 2).read_text())
    assert (config["forcing"]["year_start"], config["forcing"]["year_end"]) == (1720, 1721)
    with pytest.raises(ValueError, match="cannot leap"):
        T.leap(tmp_path, "S3", 1720, None)
    # Two years later: they are checked before their last state leaves the list.
    for year in (1721, 1722):
        shutil.copy(folder / "restart_1720_d000h00.npz", folder / f"restart_{year}_d000h00.npz")
    asked = []
    monkeypatch.setattr(T, "check", lambda *a: asked.append(a) or {1720})
    with pytest.raises(ValueError, match="1721 is not finished"):
        T.leap(tmp_path, "S3", 1740, {1720: now, 1740: now}.__getitem__)
    monkeypatch.setattr(T, "check", lambda *a: {1720, 1721})
    T.leap(tmp_path, "S3", 1740, {1720: now, 1740: now}.__getitem__)
    assert asked == [(tmp_path, "S3")] and sorted(T.states(folder)) == [1720, 1721, 1740]


def test_finished_years_enter_the_table_and_a_leak_stops_the_run(tmp_path, capsys):
    import xarray as xr
    from legoesm.grids.latlon import create_latlon_grid
    grid = create_latlon_grid(4)
    lat, lon = np.rad2deg(np.asarray(grid.lat2d)[:, 0]), np.rad2deg(np.asarray(grid.lon2d)[0])
    flux = {"c_gpp": 6.0, "c_r_auto": 3.0, "c_unmet_npp_deficit": 0.5, "c_r_het": 1.0, "c_fire": 0.25, "f_luc": 0.25, "NBP": 2.0,
            "wood_harvest": 0.2, "wood_not_found": 0.01, "crop_harvest": 0.3}
    (tmp_path / "S3").mkdir()

    def finish(year, leak=0.0, fallback=0.01):
        """Two gC/m2 a day into the wood of every column, half of which is land."""
        full = lambda v: (("time", "lat", "lon"), np.full((1, 4, 8), v))
        xr.Dataset({**{k: full(v) for k, v in flux.items()}, **{k: full(1000.0) for k in ("C_veg", "C_lit", "C_soil", "C_product")},
                    "step_held": full(0.0), "step_fallback": full(fallback), "reverted_carbon": full(0.0), "n_steps": ("time", [8760.0]), "land_fraction": (("lat", "lon"), np.full((4, 8), 0.5))},
                   coords={"lat": lat, "lon": lon}, attrs={"tape_freq": "annual", "tape_average": "mean", "year_label": str(year), "dt": 3600.0,
                                                           "burned_area": "ba.nc", "land_use_change": "clearing"}).to_netcdf(tmp_path / "S3" / f"lmip_biophys.annual.{year}.nc")
        for y in (year, year + 1):
            np.savez(tmp_path / "S3" / f"restart_{y}_d000h00.npz", metadata_json=json.dumps({"year": 1701}), t_end_s=(y - 1701) * 365 * 86400.0,
                     cover_year=y, **{f"product_{p}": np.ones(32) for p in PRODUCTS},
                     **{f"carbon_{p}": np.full(32, 730.0 * (y - 1701) + leak * (y > year) if p == "C_wood" else 1.0) for p in POOLS})

    rows = lambda: list(csv.DictReader((tmp_path / "S3" / "years.csv").open()))
    finish(1701)
    (tmp_path / "S3" / "config_1701.yaml").write_text("forcing: {year_end: 1702}")
    with pytest.raises(ValueError, match="to reach the end of 1702, but the last finished year is 1701"):       # its last state was not written
        T.check(tmp_path, "S3", finished=True)
    (tmp_path / "S3" / "years.csv").unlink()
    T.main(["check", "--root", str(tmp_path), "--run", "S3"])
    finish(1702)
    assert T.check(tmp_path, "S3", finished=True) == {1701, 1702} == {int(r["year"]) for r in rows()} and len(rows()) == 2
    ground = 0.5 * 4 * np.pi * constants.R_earth ** 2
    np.testing.assert_allclose([float(rows()[1][k]) for k in ("NBP", "c_gpp", "C_veg")], [2 * 365 * ground / 1e15, 6 * 365 * ground / 1e15, 1000 * ground / 1e15], rtol=1e-3)
    finish(1703, leak=0.01)
    with pytest.raises(ValueError, match="S3 1703: the carbon of a column does not close"):
        T.check(tmp_path, "S3")
    finish(1703, fallback=0.06)                                                   # the carbon closes, but the pools stood still for 22 days
    with pytest.raises(ValueError, match="S3 1703: a column kept its carbon for 6.0 % of the year"):
        T.check(tmp_path, "S3")
    assert len(rows()) == 2 and "1 years closed" in capsys.readouterr().out
