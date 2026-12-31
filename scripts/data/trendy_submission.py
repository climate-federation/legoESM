#!/usr/bin/env python
"""The TRENDY runs (``scripts/run/trendy_runs.py``) in the files of the protocol: ``<MODEL>_<RUN>_<variable>.nc``.

Names, units and dimensions: trendy_listofvariables_GCP2026.xlsx (https://zenodo.org/records/23561904).  Means of
every month (pools of single organs and soil pools: of every year), 1701-2025, per area of LAND; ``oceanCoverFrac``
is the rest of the cell.  Positive ``nbp`` = the land gains carbon; the other fluxes are positive in the direction of
their name.  Years before 1921 of S1, S5 and S6 are those of S2, S3 and S4.  Also ``<MODEL>_<RUN>_zonalNBP.txt``, the
yearly uptake (PgC) of the globe and north of 30 N, between, and south of 30 S.

Not available: nitrogen and values per plant type (all plants of a cell share one set of carbon pools), root
respiration, fire by pool, dead wood (what dies is split at once: respired or into the soil), daily leaf area.

    trendy_submission.py --root RUNS --run S3 --out SUBMISSION [--model legoESM]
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

from scripts.run import trendy_runs as T

MISSING = -99999.0
UNITS = {"gC m-2 day-1": ("kg m-2 s-1", 1e-3 / 86400), "gC m-2": ("kg m-2", 1e-3), "mm day-1": ("kg m-2 s-1", 1 / 86400)}
# protocol's name: (long name, {output variable of the driver: weight in the sum})
MONTHLY = {
    "tas": ("Near-Surface Air Temperature", {"T_air": 1}),
    "pr": ("Precipitation", {"precip": 1}),
    "rsds": ("Surface Downwelling Shortwave Radiation", {"sw_down": 1}),
    "mrso": ("Total Soil Moisture Content", {"soil_water": 1}),
    "mrros": ("Surface Runoff", {"runoff_surface": 1}),
    "mrro": ("Total Runoff", {"runoff": 1}),
    "evapotrans": ("Total Evapo-Transpiration", {"ET": 1}),
    "tran": ("Transpiration", {"transp": 1}),
    "evspsblveg": ("Evaporation from Canopy", {"canopy_evap": 1}),
    "evspsblsoi": ("Water Evaporation from Soil", {"soil_evap": 1}),
    "lai": ("Leaf Area Index", {"LAI": 1}),
    "cVeg": ("Carbon in Vegetation", {"C_veg": 1}),
    "cLitter": ("Carbon in Litter", {"C_lit": 1}),
    "cSoil": ("Carbon in Soil", {"C_soil": 1}),
    "cProduct": ("Carbon in Products of Land Use Change", {"C_product": 1}),
    "gpp": ("Gross Primary Production", {"c_gpp": 1}),
    # Respiration that the plants could not pay for was not emitted.
    "ra": ("Autotrophic (Plant) Respiration", {"c_r_auto": 1, "c_unmet_npp_deficit": -1}),
    "npp": ("Net Primary Production", {"c_gpp": 1, "c_r_auto": -1, "c_unmet_npp_deficit": 1}),
    "rh": ("Heterotrophic Respiration", {"c_r_het": 1}),
    "fFire": ("CO2 Emission from Fire", {"c_fire": 1}),
    "fLuc": ("CO2 Flux to Atmosphere from Land Use Change", {"f_luc": 1}),
    "nbp": ("Net Biospheric Production", {"NBP": 1}),
    "fVegLitter": ("Total Carbon Flux from Vegetation to Litter", {"leaf_litter": 1, "root_litter": 1, "wood_litter": 1}),
    "fLeafLitter": ("Carbon Flux from Leaves to Litter", {"leaf_litter": 1}),
    "fWoodLitter": ("Carbon Flux from Wood to Litter", {"wood_litter": 1}),
    "fRootLitter": ("Carbon Flux from Roots to Litter", {"root_litter": 1}),
    "fLitterSoil": ("Total Carbon Flux from Litter to Soil", {"lit_to_som": 1, "wood_to_som": 1}),
    "fVegSoil": ("Total Carbon Flux from Vegetation Directly to Soil", {"wood_to_som": 0}),          # none: all of it counts as litter
}
ANNUAL = {"cLeaf": ("Carbon in Leaves", {"C_fol": 1}), "cWood": ("Carbon in Wood", {"C_wood": 1}), "cRoot": ("Carbon in Roots", {"C_root": 1})}
POOLS = {"cSoilPools": ("Carbon in individual soil pools", ("active", "slow", "passive"), ("C_som_active", "C_som_slow", "C_som_passive"), "annual"),
         "rhPools": ("Carbon Flux from individual soil pools", ("litter", "soil", "dead wood"), ("r_het_lit", "r_het_som", "r_het_cwd"), "monthly")}
_ONE_POOL = "Leaf and root litter share one pool, which is all in cLitter: cSoil holds no litter from below the ground."
_CLEARED = "Without the plants cleared on 1 January, whose carbon goes to the litter and the products at once."
NOTES = {"cLitter": _ONE_POOL, "cSoil": _ONE_POOL, "oceanCoverFrac": "1 in Antarctica, too: the weather data have no land south of 60 S, and the runs leave it out.",
         **dict.fromkeys(("fVegLitter", "fLeafLitter", "fWoodLitter", "fRootLitter"), _CLEARED)}
OF_THE_CELL = ("oceanCoverFrac", "burntArea", "landCoverFrac")
BALANCE = {"gpp": 1, "ra": -1, "rh": -1, "fFire": -1, "fLuc": -1}


def read_sum(ds, weights):
    """Weighted sum of variables of one tape in the protocol's unit, and that unit."""
    units = {ds[k].attrs["units"] for k in weights}
    if len(units) != 1:
        raise ValueError(f"{list(weights)} have the units {units}")
    unit, factor = UNITS.get(units.pop(), (ds[next(iter(weights))].attrs["units"], 1.0))
    return sum(w * ds[k].values.astype(np.float64) for k, w in weights.items()) * factor, unit


class VariableFiles:
    """One open NetCDF file per variable, written year by year, with a value at every place of ``modelled``; times in days since January 1 of ``since``."""

    def __init__(self, out, model, run, lat, lon, modelled, protocol="TRENDY GCB2026", since=1700):
        self.stem, self.lat, self.lon, self.modelled, self.since, self.open = f"{out}/{model}_{run}_", lat, lon, modelled, since, {}
        self.attrs = {"model": model, "simulation": run, "protocol": protocol, "area": "per area of land, see oceanCoverFrac"}

    def write(self, name, long_name, unit, values, times, extra=None, variable=None, comment=None):
        """Appends ``values`` (time, [extra,] lat, lon) to the file ``name``, where they are called ``variable`` (default: the same); raises if a modelled place has none."""
        import netCDF4
        variable, comment = variable or name, comment or NOTES.get(name)
        gaps = self.modelled & ~np.isfinite(values).all(axis=tuple(range(values.ndim - 2)))
        if gaps.any():
            raise ValueError(f"{self.stem}{name}: no value at {gaps.sum()} places around day {times[0]:.0f}")
        if name not in self.open:
            f = self.open[name] = netCDF4.Dataset(f"{self.stem}{name}.nc", "w")
            f.setncatts({**self.attrs, **({"area": "per area of the whole cell"} if name in OF_THE_CELL else {})})
            for dim, size in (("time", None), ("latitude", len(self.lat)), ("longitude", len(self.lon))):
                f.createDimension(dim, size)
            f.createVariable("time", "f8", "time").setncatts({"units": f"days since {self.since}-01-01 00:00:00", "calendar": "noleap", "axis": "T"})
            for dim, v, unit_ in (("latitude", self.lat, "degrees_north"), ("longitude", self.lon, "degrees_east")):
                f.createVariable(dim, "f8", dim).units = unit_
                f[dim][:] = v
            if extra:
                f.createDimension(extra[0], len(extra[1]))
                f.createVariable(extra[0], str, extra[0])[:] = np.array(extra[1], dtype=object)
            v = f.createVariable(variable, "f4", ("time", *((extra[0],) if extra else ()), "latitude", "longitude"), zlib=True, complevel=4, fill_value=MISSING)
            v.setncatts({"long_name": long_name, "units": unit, "missing_value": np.float32(MISSING), **({"comment": comment} if comment else {})})
        f, n = self.open[name], len(self.open[name]["time"])
        f["time"][n:n + len(times)] = times
        f[variable][n:n + len(times)] = np.where(self.modelled, values, MISSING)

    def close(self):
        for f in self.open.values():
            f.close()


def cover_of_runs(config, lat):
    """``year -> (type, lat, lon)`` shares of the land under every plant type, on the grid of the runs."""
    from legoesm.land.boundary_data import cover_fracs
    from legoesm.land.global_surface_data import get_surfdata_preset, load_global_surface_data
    from scripts.run.run_lmip_biophys import make_grid
    grid = make_grid("latlon", len(lat), config.get("grid", {}).get("lon_start", 0.0))
    data = load_global_surface_data(get_surfdata_preset("legoesm_surfdata")._replace(surf_path=config["surfdata"]["path"]), grid)
    return lambda year: np.asarray(cover_fracs(data, year)).reshape(len(lat), -1, data.pft_frac.shape[-1]).transpose(2, 0, 1)


def convert(root, run, out, model="legoESM"):
    """Writes all files of ``run``; raises unless every year closed, all months and places are there and the fluxes add up to ``nbp``."""
    import xarray as xr
    from legoesm.land.forcing.burned_area import load_burned_area
    from legoesm.land.surface_params import CLM5_PFT_NAMES
    from scripts.data.spinup_slow_pool_reset import cell_area_m2
    root, follows = Path(root), T.FOLLOWS[run]
    config = yaml.safe_load((root / "spinup.yaml").read_text())
    parent = T.BRANCHES_FROM.get(run)
    folder = lambda year: root / (parent if parent and year < T.FIRST_OWN_YEAR else run)
    years = range(T.FIRST_YEAR, T.LAST_YEAR + 1)
    table = {name: {int(r["year"]): float(r["NBP"]) for r in T.rows(root / name)} for name in {folder(y).name for y in years}}
    if missing := [y for y in years if y not in table[folder(y).name]]:
        raise ValueError(f"{run}: {len(missing)} years are not finished and checked, the first is {missing[0]}")
    Path(out).mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(folder(years[0]) / f"lmip_biophys.monthly.{years[0]}.nc", decode_times=False) as ds:
        lat, lon, land = ds.lat.values, ds.lon.values, ds.land_fraction.values
    modelled = land > config.get("land_frac_min", 0.0)                       # the driver's own rule
    area, cover = cell_area_m2(lat, lon) * land, cover_of_runs(config, lat)
    places = [v.ravel() for v in np.meshgrid(lat, lon, indexing="ij")]
    files, bands = VariableFiles(out, model, run, lat, lon, modelled), {"North": lat > 30, "Tropics": np.abs(lat) <= 30, "South": lat < -30}
    month_end = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    files.modelled = np.ones_like(modelled)
    files.write("oceanCoverFrac", "Fractional Ocean Cover", "1", (1.0 - land)[None], [(years[0] - 1700) * 365.0])
    files.modelled = modelled
    lines = ["Year,Global,North,Tropics,South"]
    for year in years:
        at = folder(year)
        start = (year - 1700) * 365.0
        middle, half = start + (month_end + np.r_[0, month_end[:-1]]) / 2, [start + 182.5]
        with xr.open_dataset(at / f"lmip_biophys.monthly.{year}.nc", decode_times=False) as ds:
            if ds.attrs["year_label"] != str(year) or ds.sizes["time"] != 12 or not np.array_equal(ds.n_steps * ds.attrs["dt"], np.diff(np.r_[0, month_end]) * 86400.0):
                raise ValueError(f"{at}: the monthly file of {year} does not hold the twelve months of that year")
            month = {name: (*read_sum(ds, w), long_name) for name, (long_name, w) in MONTHLY.items()}
            month |= {name: (np.stack([read_sum(ds, {k: 1})[0] for k in keys], 1), read_sum(ds, {keys[0]: 1})[1], long_name)
                      for name, (long_name, _, keys, freq) in POOLS.items() if freq == "monthly"}
            yearly = {name: (*read_sum(ds, w), long_name) for name, (long_name, w) in ANNUAL.items()}
            yearly |= {name: (np.stack([read_sum(ds, {k: 1})[0] for k in keys], 1), read_sum(ds, {keys[0]: 1})[1], long_name)
                       for name, (long_name, _, keys, freq) in POOLS.items() if freq == "annual"}
        off = month["nbp"][0] - sum(s * month[k][0] for k, s in BALANCE.items())
        if not np.nanmax(np.abs(off)) <= 1e-5 * np.nanmax(np.abs(month["gpp"][0])):
            raise ValueError(f"{at} {year}: gpp - ra - rh - fFire - fLuc differs from nbp by {np.nanmax(np.abs(off)):.3g} kg m-2 s-1")
        weight = np.diff(np.r_[0, month_end])[:, None, None]
        for name, (values, unit, long_name) in month.items():
            files.write(name, long_name, unit, values, middle, ("pool", POOLS[name][1]) if name in POOLS else None)
        for name, (values, unit, long_name) in yearly.items():
            w = weight[:, None] if values.ndim == 4 else weight
            files.write(name, long_name, unit, (values * w).sum(0, keepdims=True) / 365, half, ("pool", POOLS[name][1]) if name in POOLS else None)
        burned = load_burned_area(config["forcing"]["burned_area_file"], [year if run != "S0" else 1700], *places)
        files.write("burntArea", "Burnt Area Fraction", "1", burned.reshape(12, *land.shape) * land, middle)
        files.write("landCoverFrac", "Fractional Land Cover of PFT", "1", cover(year if "land_use" in follows else 1700)[None] * land, half, ("pft", CLM5_PFT_NAMES))
        uptake = np.nansum(month["nbp"][0] * weight * 86400, 0) * area / 1e12                    # PgC a year
        if not np.isclose(uptake.sum(), table[at.name][year], rtol=1e-4, atol=1e-4):
            raise ValueError(f"{at} {year}: nbp of the months sums to {uptake.sum():.5f} PgC, the checked year to {table[at.name][year]:.5f}")
        lines.append(",".join([str(year)] + [f"{v:.6f}" for v in (uptake.sum(), *(uptake[b].sum() for b in bands.values()))]))
    files.close()
    Path(f"{files.stem}zonalNBP.txt").write_text("\n".join(lines) + "\n")
    return sorted(files.open)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "run", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--model", default="legoESM")
    a = p.parse_args(argv)
    print(f"{a.run}: {len(convert(a.root, a.run, a.out, a.model))} variables")


if __name__ == "__main__":
    main()
