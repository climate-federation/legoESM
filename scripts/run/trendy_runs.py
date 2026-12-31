#!/usr/bin/env python
"""The TRENDY runs S0-S6 of the land driver (``run_lmip_biophys.py``), piece by piece (docs/land/gcb2026_trendy_runs.md).

All runs start on January 1, 1701, from the state of the spin-up, whose configuration is their base: CO2,
plant cover, harvest and burned area of 1700, weather of 1901-1920.  In each run some of these follow the calendar
(land use is plant cover and harvest):

    S0 nothing    S1 CO2             S2 CO2, climate       S3 CO2, climate, land use
    S4 land use   S5 CO2, land use   S6 climate, land use

Climate: the weather of the year itself from 1901 on; before that, and in runs without it, the weather of
1901-1920 again and again.  The burned area follows the calendar in S1-S6, because it is an observed input.
Up to 1920 the weather is the same either way, so two runs that differ only in climate are one until then:
S1, S5 and S6 start in 1921 from the states of S2, S3 and S4.

    trendy_runs.py start --root RUNS --state <last restart of the spin-up>     # first states, and the configuration beside that restart
    trendy_runs.py next --root RUNS --run S3 --years 10                        # writes and prints the next configuration
    trendy_runs.py check --root RUNS --run S3 [--finished]                     # carbon of every finished year -> years.csv
    trendy_runs.py leap --root RUNS --run S3 --to 1720                         # leaves out the years up to 1720

The last is not for the protocol but for ``fit_slow_carbon.py``, which needs the fluxes of single years.
The first year after a leap adjusts to the plants, CO2 and weather of its time: take the second.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FOLLOWS = {"S0": (), "S1": ("co2",), "S2": ("co2", "climate"), "S3": ("co2", "climate", "land_use"),
           "S4": ("land_use",), "S5": ("co2", "land_use"), "S6": ("climate", "land_use")}
BRANCHES_FROM = {"S1": "S2", "S5": "S3", "S6": "S4"}          # in FIRST_OWN_YEAR
FIRST_YEAR, FIRST_OWN_YEAR, LAST_YEAR = 1701, 1921, 2025
CO2_FILE = "/work/bb1596/b381103/diffESM/data/gcb2026/forcing/CO2field/global_co2_ann_1700_2025.txt"
TAPES = REPO / "config/output/gcb2026_trendy_runs.yaml"
SUMS = {"NBP": 1, "c_gpp": 1, "c_r_auto": 1, "c_unmet_npp_deficit": 1, "c_r_het": 1, "c_fire": 1, "f_luc": 1,        # gC/m2/day
        "wood_harvest": 1, "wood_not_found": 1, "crop_harvest": 1,
        "C_veg": 0, "C_lit": 0, "C_soil": 0, "C_product": 0}                                                         # gC/m2
# Hours in which a column kept its carbon because the step failed or was not solved: they close, but nothing grew.
STILL, STILL_CAP = ("step_held", "step_fallback", "reverted_carbon"), 0.05              # share of a year; 0.013 at most in 2007-2015


def configuration(run, first, last, restart, base, tapes):
    """The driver's configuration for the model years ``first`` to ``last`` of ``run``."""
    follows = FOLLOWS[run]
    if not (FIRST_OWN_YEAR if run in BRANCHES_FROM else FIRST_YEAR) <= first <= last <= LAST_YEAR:
        raise ValueError(f"{run} has no years {first}-{last}")
    config = copy.deepcopy(base)
    config["description"] = f"TRENDY {run}, {first}-{last}: {', '.join(follows) or 'nothing'} follows the calendar"
    config["forcing"].update(year_start=first, year_end=last, recycled_weather=[1901, 1920],
                             recycled_until=1900 if "climate" in follows else None)
    if "co2" in follows:
        config["forcing"].update(co2_file=CO2_FILE, co2_fixed_ppm=None)
    if run != "S0":
        config["forcing"]["burned_area_year"] = None
    if "land_use" in follows:
        config["surfdata"]["cover_year"] = None
    config["time"].update(n_steps=round((last - first + 1) * 365 * 86400 / config["time"]["dt"]), start_doy=0.0)
    config["restart"] = {"from": str(restart), "carbon_ic": ""}
    config["output"] = tapes
    return config


def states(folder):
    """{year: restart of January 1} of a run."""
    return {int(p.name[8:12]): p for p in sorted(Path(folder).glob("restart_????_d000h00.npz"))}


def start(root, state, config=None):
    """First states: the spin-up's last one, dated January 1, 1701.  All runs keep the spin-up's configuration (``root/spinup.yaml``)."""
    config = Path(config or Path(state).parent / "config.yaml")
    same_parameters(state, yaml.safe_load(config.read_text()))
    with np.load(state, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    was = json.loads(str(data["metadata_json"]))
    if [was.get(k) for k in ("year_final", "doy_final", "hour_final")] != [FIRST_OWN_YEAR, 0, 0] or "cover_year" not in data:
        raise ValueError(f"{state}: not the last state of a spin-up over 1901-1920 with land use (land_use_change.scheme: clearing)")
    data["metadata_json"] = json.dumps({**was, "year": FIRST_YEAR, "year_final": FIRST_YEAR, "start_doy": 0.0, "spun_up_state": str(state)})
    data["t_end_s"] = np.zeros_like(data["t_end_s"])
    for run in FOLLOWS:
        if run not in BRANCHES_FROM:
            folder = Path(root) / run
            folder.mkdir(parents=True)
            np.savez_compressed(folder / f"restart_{FIRST_YEAR}_d000h00.npz", **data)
    shutil.copy(config, Path(root) / "spinup.yaml")


def same_parameters(state, config):
    """Raises unless ``config`` has the carbon parameters, file and content, that ``state`` was made with."""
    path = config["physics"].get("carbon_parameters")
    now = f"{path} md5 {hashlib.md5(Path(path).read_bytes()).hexdigest()}" if path else "default"
    with np.load(state, allow_pickle=False) as z:
        used = json.loads(str(z["metadata_json"])).get("carbon_parameters")
    if used != now:
        raise ValueError(f"{state} was made with the carbon parameters {used}, not {now}")


def next_piece(root, run, n_years):
    """Path of the configuration that continues ``run`` from its last state, or None at the end of the run."""
    folder = Path(root) / run
    if run in BRANCHES_FROM and not states(folder):
        parent = states(folder.parent / BRANCHES_FROM[run]).get(FIRST_OWN_YEAR)
        if parent is None:
            raise ValueError(f"{run} starts from the state of {BRANCHES_FROM[run]} in {FIRST_OWN_YEAR}, which does not exist yet")
        folder.mkdir(exist_ok=True)
        shutil.copy(parent, folder)
    first, restart = max(states(folder).items())
    if first > LAST_YEAR:
        return None
    base = yaml.safe_load((Path(root) / "spinup.yaml").read_text())
    same_parameters(restart, base)
    path = folder / f"config_{first}.yaml"
    path.write_text(yaml.safe_dump(configuration(
        run, first, min(first + n_years - 1, LAST_YEAR), restart, base, yaml.safe_load(TAPES.read_text())), sort_keys=False))
    return path


def leap(root, run, year, cover):
    """The last state of ``run`` becomes its state of January 1 of a later ``year``.

    The plants cleared in between are taken out and forgotten: as litter and products of many years at
    once they would spoil the fluxes that follow.  What people would have harvested in between stays.
    Such a run gives fluxes of single years, not a budget; the carbon of its finished years is checked
    here, because their last state leaves the list.

    cover : function year -> plant cover of every place ``(ncol, 17)``.
    """
    from legoesm.land.carbon.config import CarbonState
    from legoesm.land.land_use_change import LandProducts, clear_plants
    folder = Path(root) / run
    last, path = max(states(folder).items())
    if not last < year <= LAST_YEAR:
        raise ValueError(f"{run} is at {last}: cannot leap to {year}")
    if len(states(folder)) > 1 and last - 1 not in check(root, run):
        raise ValueError(f"{run}: the year {last - 1} is not finished")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    carbon = CarbonState(**{k: data[f"carbon_{k}"] for k in CarbonState._fields})
    nothing = LandProducts(*(np.zeros_like(carbon.C_wood) for _ in LandProducts._fields))
    left, _ = clear_plants(carbon, nothing, cover(int(data["cover_year"])), cover(year))
    data |= {f"carbon_{k}": np.asarray(v) for k, v in left._replace(C_lit=carbon.C_lit)._asdict().items()}
    data |= {f"product_{k}": v for k, v in nothing._asdict().items()}
    data |= {"cover_year": np.int64(year), "t_end_s": np.zeros_like(data["t_end_s"]), "metadata_json": json.dumps(
        {**json.loads(str(data["metadata_json"])), "year": year, "year_final": year, "leapt_from": last})}
    np.savez_compressed(folder / f"restart_{year}_d000h00.npz", **data)
    path.rename(folder / f"left_{path.name}")


def plant_cover(root, run):
    """Function year -> plant cover that ``run`` has in that year."""
    from legoesm.land.boundary_data.builders import cover_fracs
    from legoesm.land.lmip_config import validate_config
    from scripts.run import run_lmip_biophys as driver
    base = yaml.safe_load((Path(root) / "spinup.yaml").read_text())
    config = validate_config(configuration(run, FIRST_OWN_YEAR, FIRST_OWN_YEAR, "", base, yaml.safe_load(TAPES.read_text())))
    args = driver.args_from_config(config, argparse.Namespace(output_dir="", restart_from=""))
    gsd = driver.build_land_model(args, driver.make_grid(args.grid_type, args.resolution, args.lon_start))[2]
    return lambda year: np.asarray(cover_fracs(gsd, driver.cover_year_of(args, year)))


def rows(folder):
    """The finished years of a run, as :func:`check` wrote them."""
    table = Path(folder) / "years.csv"
    return list(csv.DictReader(table.open())) if table.exists() else []


def check(root, run, finished=False):
    """Adds the finished years of ``run`` to its table ``years.csv`` (PgC a year, PgC).

    Raises where the carbon of a column does not close or stood still for too long, and with
    ``finished`` also if the last piece did not reach its end.
    """
    import xarray as xr
    from scripts.data.spinup_slow_pool_reset import cell_area_m2
    from scripts.validate.land_carbon_flux_closure import DAYS, DEFAULT_TOL, check_year
    folder, at = Path(root) / run, states(Path(root) / run)
    table, done = folder / "years.csv", {int(r["year"]) for r in rows(folder)}
    for year in sorted(set(at) - done):
        tape = folder / f"lmip_biophys.annual.{year}.nc"
        if year + 1 not in at:
            break
        _, relative, _ = check_year(tape, at[year], at[year + 1])
        with xr.open_dataset(tape, decode_times=False) as ds:
            area = cell_area_m2(ds.lat.values, ds.lon.values) * ds.land_fraction.values
            row = {"year": year, "largest_error": float(relative.max()), "longest_still": float(sum(np.nan_to_num(ds[k].values[0]) for k in STILL).max()),
                   **{k: float(np.nansum(ds[k].values[0] * area)) / 1e15 * (DAYS if flux else 1) for k, flux in SUMS.items()}}
        if not row["largest_error"] <= DEFAULT_TOL:
            raise ValueError(f"{run} {year}: the carbon of a column does not close, relative error {row['largest_error']:.3g}")
        if not row["longest_still"] <= STILL_CAP:
            raise ValueError(f"{run} {year}: a column kept its carbon for {100 * row['longest_still']:.1f} % of the year")
        with table.open("a", newline="") as f:
            w = csv.DictWriter(f, row)
            if not done:
                w.writeheader()
            w.writerow(row)
        done.add(year)
    if finished:
        end = yaml.safe_load(max(folder.glob("config_????.yaml")).read_text())["forcing"]["year_end"]
        if end not in done:
            raise ValueError(f"{run}: the last piece was to reach the end of {end}, but the last finished year is {max(done, default=None)}")
    return done


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("start", "next", "check", "leap"))
    p.add_argument("--root", required=True)
    p.add_argument("--state")
    p.add_argument("--config", help="configuration of the spin-up (default: config.yaml beside the state)")
    p.add_argument("--run", choices=FOLLOWS)
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--to", type=int, help="year to leap to")
    p.add_argument("--finished", action="store_true")
    a = p.parse_args(argv)
    if a.what == "start":
        start(a.root, a.state, a.config)
    elif a.what == "next":
        print(next_piece(a.root, a.run, a.years) or "")
    elif a.what == "leap":
        leap(a.root, a.run, a.to, plant_cover(a.root, a.run))
    else:
        print(f"{a.run}: {len(check(a.root, a.run, a.finished))} years closed")


if __name__ == "__main__":
    main()
