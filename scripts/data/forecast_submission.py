#!/usr/bin/env python
"""Runs for the El Nino forecast project (https://xxmengdu.github.io/elnino-carbon-outlook/) in the files of its protocol
of 6 December 2026: ``<MODEL>_<NAME>_<variable>.nc`` with the mean of every month, and for ten variables ``..._daily.nc``.

    forecast_submission.py --config RUN.yaml --folders S2 --years 1960 2025 --name S2 --out FILES
    forecast_submission.py --config RUN.yaml --folders S2 S2_m07 --years 2026 2027 --last-month 6 --name S2_m07 --out FILES

``--folders``: what the driver wrote with ``config/output/elnino_forecast_runs.yaml``.  Together they hold every month once:
S2 goes on to the end of November 2026, which all forecasts share, and S2_m07 has the months of one forecast.
``--config``: the settings of one of these runs, for its burned area and its plants.  hfls is the latent and hfss the sensible heat flux, as in CMIP; the protocol's table has them the
other way round.

Not available: values per plant type (all plants of a cell share one set of carbon pools), soil water by layer, rivers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.data import trendy_submission as T

MONTHLY = {k: T.MONTHLY[k] for k in ("cVeg", "cLitter", "cSoil", "cProduct", "gpp", "ra", "rh", "fFire", "fLuc", "nbp", "lai",
                                     "evapotrans", "tran", "mrro", "mrso")} | T.ANNUAL | {
    "skinT": ("Skin Temperature", {"T_sfc": 1}),
    "hfls": ("Surface Upward Latent Heat Flux", {"lhflx": 1}),
    "hfss": ("Surface Upward Sensible Heat Flux", {"shflx": 1})}
DAILY = ("gpp", "ra", "rh", "fFire", "nbp", "lai", "evapotrans", "skinT", "hfls", "hfss")
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
BURNT = "Spread evenly over the land of the cell: every plant type burns in proportion to its share in landCoverFrac. The monthly area is that of the input."


def files_of(folders, tape, year):
    """The files of ``year`` in the ``folders``, in their order."""
    found = [p for p in (Path(f) / f"lmip_biophys.{tape}.{year}.nc" for f in folders) if p.exists()]
    if not found:
        raise ValueError(f"no {tape} means of {year} in {folders}")
    return found


def read_year(folders, tape, year, names, places=None):
    """``{name: (values, unit)}`` and the days of every slot, joined from the ``folders`` that hold a part of ``year``.

    ``places`` (lat, lon, land fraction) is what every file must have; default: what the first one has."""
    import xarray as xr
    parts, days, middles = [], [], []
    for path in files_of(folders, tape, year):
        with xr.open_dataset(path, decode_times=False) as ds:
            here = [ds[k].values for k in ("lat", "lon", "land_fraction")]
            places = places or here
            if ds.attrs["year_label"] != str(year) or not all(map(np.array_equal, here, places)):
                raise ValueError(f"{path} holds the year {ds.attrs['year_label']}, or other places than the first file")
            parts.append({name: T.read_sum(ds, MONTHLY[name][1]) for name in names})
            days.append(ds.n_steps.values * ds.attrs["dt"] / 86400.0)
            middles.append(ds.time.values % 365.0)
    days = np.concatenate(days)
    if not np.allclose(np.concatenate(middles), np.cumsum(days) - days / 2):
        raise ValueError(f"the {tape} means of {year} in {folders} do not follow each other from January 1 on")
    return {name: (np.concatenate([p[name][0] for p in parts]), parts[0][name][1]) for name in names}, days


def convert(config, folders, first, last, name, out, model="legoESM", last_month=12):
    """Writes all files, from January ``first`` to ``last_month`` of ``last``; raises unless every month and place is there, the fluxes add up to ``nbp`` and the days to the months."""
    import xarray as xr
    from legoesm.land.forcing.burned_area import load_burned_area
    from legoesm.land.surface_params import CLM5_PFT_NAMES
    config = yaml.safe_load(Path(config).read_text())
    with xr.open_dataset(files_of(folders, "monthly", first)[0], decode_times=False) as ds:
        places = lat, lon, land = ds.lat.values, ds.lon.values, ds.land_fraction.values
    cover, plants_of = T.cover_of_runs(config, lat), config["surfdata"].get("cover_year")
    modelled = land > config.get("land_frac_min", 0.0)                       # the driver's own rule
    Path(out).mkdir(parents=True, exist_ok=True)
    files = T.VariableFiles(out, model, name, lat, lon, np.ones_like(modelled), "El Nino forecast project, 6 December 2026", 1960)
    files.write("oceanCoverFrac", "Fractional Ocean Cover", "1", (1.0 - land)[None], [(first - 1960) * 365.0], comment="1 also where the run leaves land out: Antarctica.")
    files.modelled = modelled
    for year in range(first, last + 1):
        start = (year - 1960) * 365.0
        month, days = read_year(folders, "monthly", year, MONTHLY, places)
        if not np.array_equal(days, MONTH_DAYS[:last_month if year == last else 12]):
            raise ValueError(f"{year} has the months {days.tolist()} [days] in {folders}")
        off = month["nbp"][0] - sum(sign * month[k][0] for k, sign in T.BALANCE.items())
        if not np.nanmax(np.abs(off)) <= 1e-5 * np.nanmax(np.abs(month["gpp"][0])):
            raise ValueError(f"{year}: gpp - ra - rh - fFire - fLuc differs from nbp by {np.nanmax(np.abs(off)):.3g} kg m-2 s-1")
        day, one = read_year(folders, "daily", year, DAILY, places)
        if not np.array_equal(one, np.ones(int(days.sum()))):
            raise ValueError(f"{year} has {len(one)} days in {folders}, its months have {days.sum():.0f}")
        ends = np.cumsum(MONTH_DAYS[:len(days)])
        for k, (values, unit) in month.items():
            files.write(k, MONTHLY[k][0], unit, values, start + ends - days / 2)
        for k, (values, unit) in day.items():
            of_months = np.stack([v.mean(0) for v in np.split(values, ends[:-1])])
            if not np.nanmax(np.abs(of_months - month[k][0])) <= 1e-5 * np.nanmax(np.abs(month[k][0])):
                raise ValueError(f"{year}: the days of {k} do not have the mean of their month")
            files.write(f"{k}_daily", MONTHLY[k][0], unit, values, start + np.arange(len(one)) + 0.5, variable=k)
        burned = load_burned_area(config["forcing"]["burned_area_file"], [year], *(v.ravel() for v in np.meshgrid(lat, lon, indexing="ij"))).reshape(12, *land.shape)[:len(days)]
        files.write("burntArea", "Burnt Area Fraction", "%", 100.0 * burned * land, start + ends - days / 2, comment=BURNT)
        files.write("landCoverFrac", "Fractional Land Cover of PFT", "%", 100.0 * cover(plants_of or year)[None] * land, [start + 182.5], ("pft", CLM5_PFT_NAMES))
    files.close()
    return sorted(files.open)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--folders", nargs="+", required=True)
    p.add_argument("--years", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"))
    p.add_argument("--last-month", type=int, choices=range(1, 13), default=12, metavar="MONTH", help="of the last year")
    p.add_argument("--name", required=True, help="of the simulation, with its member: S2 or S2_m07")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="legoESM")
    a = p.parse_args(argv)
    print(f"{a.name}: {len(convert(a.config, a.folders, *a.years, a.name, a.out, a.model, a.last_month))} files")


if __name__ == "__main__":
    main()
