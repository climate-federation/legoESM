#!/usr/bin/env python
"""Independent per-column carbon closure of an offline land run, from PROCESS fluxes.

The driver's NBP is the column pool difference itself, so ``dC - NBP`` closes by
construction and cannot catch a leak.  This check instead integrates the step's
carbon process fluxes (``c_gpp``, ``c_r_auto``, ``c_r_het``, ``c_fire``,
``c_unmet_npp_deficit`` tapes, re-derived each step from the start-of-step pools)
and compares them with the change in the eight carbon pools between two restarts:

    dC_total = sum_t (GPP - (R_auto - unmet) - R_het - fire - land use) * dt

``land use`` (``f_luc``) is what the products of cleared plants release, and C_total then holds
those products too (``land_use_change.scheme: clearing``; clearing itself only moves carbon).
``unmet`` is the maintenance respiration no pool could supply, which the carbon
step removes from the CO2 it charges (``carbon_cycle.step_carbon`` NEE).  A tape
without ``c_fire`` is one of a run without fire.  The
tape must hold the means of one year, and the restarts must be of January 1 of
that year and of the next.

Usage::

    python scripts/validate/land_carbon_flux_closure.py \\
        --tape seg1901/lmip_biophys.annual.1902.nc \\
        --restart-start seg1901/restart_1902_d000h00.npz \\
        --restart-end seg1901/restart_1903_d000h00.npz
"""

from __future__ import annotations

import argparse
import json

import numpy as np

POOLS = ("C_lab", "C_fol", "C_root", "C_wood", "C_lit", "C_som_active",
         "C_som_slow", "C_som_passive")
PRODUCTS = ("C_year", "C_decade", "C_century")
FLUXES = ("c_gpp", "c_r_auto", "c_r_het", "c_unmet_npp_deficit")
DEFAULT_TOL = 1e-6
DAYS = 365.0                                       # the driver's calendar has no leap years


def flux_budget(gpp, r_auto, r_het, unmet, days, fire=0., land_use=0.):
    """Integrated column carbon change implied by the process fluxes [gC m-2]
    from window-MEAN rates [gC m-2 day-1] over ``days``."""
    return (np.asarray(gpp) - (np.asarray(r_auto) - np.asarray(unmet))
            - np.asarray(r_het) - np.asarray(fire) - np.asarray(land_use)) * days


def closure(d_pools, budget, gpp_total):
    """Per-column residual and its size relative to the column's GPP total.
    Every land column must be finite: a NaN is a failure, never skipped."""
    resid = np.asarray(d_pools, dtype=np.float64) - np.asarray(budget, dtype=np.float64)
    if not np.all(np.isfinite(resid)):
        raise ValueError(f"{int((~np.isfinite(resid)).sum())} column(s) with a non-finite "
                         "carbon budget")
    scale = np.maximum(np.abs(np.asarray(gpp_total, dtype=np.float64)), 1.0)
    return resid, np.abs(resid) / scale


def check_year(tape, restart_start, restart_end, *, dated_start=True):
    """(residual, relative residual, land mask) of one year: change of the pools against the tape's fluxes.

    Raises ValueError unless the tape holds the means of one whole year and the restarts are of its
    January 1 and the next one.  ``dated_start=False`` leaves the date of the first restart open: a
    spin-up cycle continues from another calendar year.
    """
    import xarray as xr

    with xr.open_dataset(tape, decode_times=False) as ds:
        kind = tuple(ds.attrs.get(k) for k in ("tape_freq", "tape_average"))
        year = str(ds.attrs.get("year_label"))
        if (kind != ("annual", "mean") or not year.isdigit() or "n_steps" not in ds
                or (ds["n_steps"].values * ds.attrs["dt"]).tolist() != [DAYS * 86400.0]):
            raise ValueError(f"{tape}: needs the means of one whole year")
        f = {k: np.asarray(ds[k].values, dtype=np.float64).reshape(-1) for k in FLUXES}
        land = np.asarray(ds.land_fraction.values).reshape(-1) > 0
        if ds.attrs.get("burned_area") and "c_fire" not in ds:
            raise ValueError("the run had fire, but its tape has no c_fire")
        if ds.attrs.get("land_use_change") == "clearing" and "f_luc" not in ds:
            raise ValueError("the run had land-use change, but its tape has no f_luc")
        fire, land_use = (np.asarray(ds[k].values, dtype=np.float64).reshape(-1) if k in ds else np.zeros(land.size)
                          for k in ("c_fire", "f_luc"))
    with np.load(restart_start) as a, np.load(restart_end) as b:
        for path, z in ((restart_start, a), (restart_end, b)):
            if "carbon_C_wood" not in z:
                raise ValueError(f"{path}: no carbon pools")
        # t_end_s counts from January 1 of the first year of the run that wrote the file
        dates = [json.loads(str(z["metadata_json"]))["year"] + float(z["t_end_s"]) / 86400.0 / DAYS for z in (a, b)]
        if dates != [int(year) if dated_start else dates[0], int(year) + 1]:
            raise ValueError(f"restarts of {dates} (in years) do not bound the tape's year {year}")
        d = sum(np.asarray(b[f"carbon_{p}"], float) - np.asarray(a[f"carbon_{p}"], float) for p in POOLS)
        for z, sign in ((a, -1), (b, 1)):
            if "cover_year" in z:
                d = d + sign * sum(np.asarray(z[f"product_{p}"], float) for p in PRODUCTS)
    budget = flux_budget(f["c_gpp"], f["c_r_auto"], f["c_r_het"], f["c_unmet_npp_deficit"], DAYS, fire, land_use)
    return *closure(d[land], budget[land], f["c_gpp"][land] * DAYS), land


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tape", required=True, help="yearly file of an annual-mean tape")
    ap.add_argument("--restart-start", required=True)
    ap.add_argument("--restart-end", required=True)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL,
                    help="max |residual| / max(|GPP total|, 1 gC m-2) per column")
    args = ap.parse_args(argv)

    try:
        resid, rel, land = check_year(args.tape, args.restart_start, args.restart_end)
    except ValueError as refused:
        raise SystemExit(str(refused)) from None
    worst = int(np.argmax(rel))
    print(f"land columns {land.sum()} | max |dC - flux budget| {np.abs(resid).max():.3e} gC m-2 "
          f"| max relative {rel.max():.3e} (column {worst}) | tol {args.tol:g}")
    ok = bool(rel.max() <= args.tol)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
