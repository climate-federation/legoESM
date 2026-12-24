#!/usr/bin/env python3
"""#2109: split the clear-sky OLR error into epoch / reference / sampling terms.

The issue scores model ``rlutcs`` (clear-sky call in EVERY column, one year,
1979/1980) against the CERES-EBAF cloud-free-scene clear-sky climatology
(``toa_lw_clr_c``, 2000s).  That one number mixes four things.  This probe
writes the error as an exact sum, every term on the model's own grid
(``regional_bias.bin_to_model``) and reduced with ``regional_bias.region_mean``:

    model - CERES_c  =  (model - ERA5[run days])          M  like-for-like
                      + (ERA5[run days] - ERA5[run month]) W  window
                      + (ERA5[run month] - ERA5[clim])     E  epoch
                      + (ERA5[clim]     - CERES_t[clim])   B  ERA5 vs obs
                      + (CERES_t[clim]  - CERES_c[clim])   S  scene sampling

ERA5 ``rlutcs`` is param 209 (ttrc), the TOTAL-REGION clear-sky flux of the
ERA5 radiation scheme, i.e. computed in every column like the model's.  CERES
``clr_t`` is the EBAF total-region clear-sky flux, the matching observation.
``clim`` = every year of the same calendar month that CERES covers
(2000-03..2025-12), identical years for ERA5 and CERES.  ``run month`` = the
model file's own year and month (from its ``days since`` time axis).
``run days`` = ERA5 averaged over the days the run actually simulated inside
that month (a 30-day restart run fills a CMOR month only partly; the CMOR
time bounds still span the whole month).  It is built outside this probe from
the ERA5 DAILY ttrc and passed per run with ``--era5-window RUN=FILE`` (same
variable/units/grid as the staged monthly file); ``--era5-fullmonth
RUN=FILE`` is the same daily product over the WHOLE month, which must equal
the staged monthly file (unit/sign check of the daily product).

M is "model minus a reanalysis whose temperature, humidity and skin
temperature were constrained to that year's observations"; it still contains
any ERA5-radiation vs model-radiation difference (B shows how big ERA5's own
error is against CERES in the 2000s).  The ERA5 file is conservatively
remapped to a 1-degree grid whose cell CENTRES sit on integer longitudes;
binning by centre puts each 1-degree cell 0.5 degree off its true 5-degree
bin.  Global and zonal-band means are exact; land/ocean splits are not.

Also prints the run's surface temperature minus ERA5 skin temperature of the
same month (``ts``), which the T/q replay of 26 Oct did not perturb.  Not
converted to a flux.

Usage: python -I rlutcs_epoch_reference.py RUN [RUN ...] --out terms.npz \
       --era5-window RUN=FILE ... --era5-fullmonth RUN=FILE ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regional_bias as rb  # noqa: E402

CERES_RAW = "/pool/data/ICDC/atmosphere/ceres_ebaf/DATA/CERES_EBAF_Ed4.2.1_Subset_200003-202512.nc"
ERA5_RLUTCS = f"{rb.ERA5_BB}/rlutcs/rlutcs_mon_ERA5_197901-202512.nc"
ERA5_TS = f"{rb.ERA5_BB}/ts/ts_mon_ERA5_197901-202512.nc"
_MDAYS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
REGIONS = [("global", (-90, 90, 0, 360), None),
           ("tropics 20S-20N", (-20, 20, 0, 360), None),
           ("20-50N", (20, 50, 0, 360), None),
           ("20-50S", (-50, -20, 0, 360), None),
           ("polar |lat|>=60", (None, None, None, None), None),
           ("ocean", (-90, 90, 0, 360), "ocean"),
           ("land", (-90, 90, 0, 360), "land")]
TERMS = ("A", "M", "W", "E", "B", "S")
# Global |daily-built month - monthly file| allowed before the daily product is
# refused (W/m2).
UNIT_CHECK_TOL = 0.05


def run_year_month(d):
    """(year, month) of a one-month CMOR file from its noleap time axis."""
    units = d["time"].attrs["units"]
    if d["time"].attrs.get("calendar") != "noleap" or not units.startswith("days since "):
        raise SystemExit(f"FATAL: unexpected time axis {units!r} / {d['time'].attrs.get('calendar')}")
    y0 = int(units.split()[2][:4])
    if units.split()[2][4:10] != "-01-01":
        raise SystemExit(f"FATAL: time origin not 1 January: {units!r}")
    if d.time.size != 1:
        raise SystemExit(f"FATAL: expected one month, got {d.time.size}")
    t = float(d["time"][0])
    year = y0 + int(t // 365)
    month = int(np.searchsorted(_MDAYS, t % 365, side="right"))
    return year, month


def decompose(model, ceres_c, ceres_t, era5_clim, era5_month, era5_days):
    """The six fields of the module docstring; A == M + W + E + B + S exactly."""
    return {"A": model - ceres_c, "M": model - era5_days, "W": era5_days - era5_month,
            "E": era5_month - era5_clim, "B": era5_clim - ceres_t, "S": ceres_t - ceres_c}


def _one_per_year(da, month, years, label):
    """``da`` restricted to ``month`` of ``years``, refusing a missing or duplicated year."""
    sel = da.sel(time=da["time.month"] == month)
    got = sel["time.year"].values
    for y in years:
        if int((got == y).sum()) != 1:
            raise SystemExit(f"FATAL: {label} has {int((got == y).sum())} records for {y}-{month:02d}")
    out = sel.sel(time=np.isin(got, years))
    _finite(f"{label} {month:02d}/{years[0]}-{years[-1]}", out.values)   # before any time mean
    return out


def simulated_days(run, year, month):
    """(first, last) day-of-month the run simulated inside ``year``-``month``.

    Read from the run's own command line (``--restart-from .../start_day_NNNN.npz``
    and ``--days``; day 0 = 1979-01-01, noleap), never assumed."""
    import json
    import re
    argv = json.load(open(f"{rb.ROOT}/{run}/run_manifest.json"))["run"]["argv"]
    start = 0
    if "--restart-from" in argv:
        m = re.search(r"start_day_(\d+)\.npz$", argv[argv.index("--restart-from") + 1])
        if m is None:
            raise SystemExit(f"FATAL: {run}: cannot read the restart day from its argv")
        start = int(m.group(1))
    if "--days" not in argv:
        raise SystemExit(f"FATAL: {run}: no --days in its argv")
    end = start + int(float(argv[argv.index("--days") + 1]))       # exclusive
    m0 = (year - 1979) * 365 + int(_MDAYS[month - 1])
    m1 = (year - 1979) * 365 + int(_MDAYS[month])
    lo, hi = max(start, m0), min(end, m1)
    if hi <= lo:
        raise SystemExit(f"FATAL: {run} simulated no day of {year}-{month:02d}")
    return lo - m0 + 1, hi - m0


def _era5_daily_mean(path, year, month, first, last, label):
    """The one record of a daily-built ERA5 mean, refusing any other period."""
    d = xr.open_dataset(path)
    if d.time.size != 1 or "time_bnds" not in d:
        raise SystemExit(f"FATAL: {label} {path}: need one record with time_bnds")
    b = d["time_bnds"].values[0].astype("datetime64[D]").astype(object)
    if (b[0].year, b[0].month, b[0].day, b[1].year, b[1].month, b[1].day) != (
            year, month, first, year, month, last):
        raise SystemExit(f"FATAL: {label} {path} spans {b[0]}..{b[1]}, "
                         f"expected {year}-{month:02d}-{first:02d}..{last:02d}")
    return d["rlutcs"].isel(time=0)


def _finite(name, a):
    if not np.isfinite(a).all():
        raise SystemExit(f"FATAL: {name} has {int((~np.isfinite(a)).sum())} non-finite cells")
    return a


def _binned(da, mlat, mlon, label):
    arr = _finite(label, np.asarray(da, dtype=np.float64))
    return rb.bin_to_model(arr, np.asarray(da.lat, np.float64),
                           np.asarray(da.lon, np.float64) % 360.0, mlat, mlon, label=label)


def score(run, ceres, era5, era5_ts, window_nc, fullmonth_nc):
    md = rb._load_model(run, "rlutcs")
    if md is None:
        raise SystemExit(f"FATAL: {run} has no CMOR rlutcs")
    year, month = run_year_month(md)
    mlat = np.asarray(md.lat, np.float64)
    mlon = np.asarray(md.lon, np.float64) % 360.0
    model = _finite("model rlutcs", np.asarray(md["rlutcs"], np.float64)[0])
    land = rb._land_mask(run, mlat, mlon)
    if land is None:
        raise SystemExit(f"FATAL: {run} published no sftlf")
    years = np.unique(ceres["time.year"][ceres["time.month"] == month].values)
    c = _binned(_one_per_year(ceres["toa_lw_clr_c_mon"], month, years, "CERES clr_c").mean("time"),
                mlat, mlon, "CERES clr_c")
    t = _binned(_one_per_year(ceres["toa_lw_clr_t_mon"], month, years, "CERES clr_t").mean("time"),
                mlat, mlon, "CERES clr_t")
    ec = _binned(_one_per_year(era5["rlutcs"], month, years, "ERA5").mean("time"),
                 mlat, mlon, "ERA5 clim")
    em = _binned(_one_per_year(era5["rlutcs"], month, [year], "ERA5").isel(time=0),
                 mlat, mlon, f"ERA5 {year}")
    first, last = simulated_days(run, year, month)
    ed = _binned(_era5_daily_mean(window_nc, year, month, first, last, "ERA5 window"),
                 mlat, mlon, "ERA5 window")
    nd = int(_MDAYS[month] - _MDAYS[month - 1])
    ef = _binned(_era5_daily_mean(fullmonth_nc, year, month, 1, nd, "ERA5 daily month"),
                 mlat, mlon, "ERA5 daily month")
    unit_check = rb.region_mean(ef - em, mlat, mlon, REGIONS[0][1])
    if abs(unit_check) > UNIT_CHECK_TOL:
        raise SystemExit(f"FATAL: daily-built full month differs from the monthly file by "
                         f"{unit_check:+.3f} W/m2 (global): daily product units/sign wrong")
    terms = {k: _finite(k, v) for k, v in decompose(model, c, t, ec, em, ed).items()}
    resid = np.abs(terms["A"] - sum(terms[k] for k in TERMS[1:])).max()
    if not resid <= 1e-9:
        raise SystemExit(f"FATAL: decomposition does not close ({resid:.2e})")
    dts = None
    mts = rb._load_model(run, "ts")
    if mts is not None:
        if run_year_month(mts) != (year, month) or not (
                np.array_equal(np.asarray(mts.lat), np.asarray(md.lat))
                and np.array_equal(np.asarray(mts.lon), np.asarray(md.lon))):
            raise SystemExit(f"FATAL: {run} ts file is not the rlutcs file's month/grid")
        ets = _binned(_one_per_year(era5_ts["ts"], month, [year], "ERA5 ts").isel(time=0),
                      mlat, mlon, "ERA5 ts")
        dts = _finite("ts", np.asarray(mts["ts"], np.float64)[0]) - ets
    rows = []
    for name, box, mk in REGIONS:
        valid = None if mk is None else (land if mk == "land" else ~land)
        r = {k: rb.region_mean(terms[k], mlat, mlon, box, valid=valid) for k in TERMS}
        r["model"] = rb.region_mean(model, mlat, mlon, box, valid=valid)
        r["dts"] = np.nan if dts is None else rb.region_mean(dts, mlat, mlon, box, valid=valid)
        rows.append((name, r))
    zonal = {k: v.mean(axis=1) for k, v in terms.items()}
    return {"year": year, "month": month, "years": years, "rows": rows, "lat": mlat,
            "zonal": zonal, "resid": resid, "unit_check": unit_check,
            "days": (first, last)}


def selftest():
    """Synthetic fields with known offsets recover each term exactly."""
    rng = np.random.default_rng(0)
    base = 250.0 + 30.0 * rng.random((36, 72))
    out = decompose(base + 1.0, base - 2.0, base, base - 4.0, base - 8.0, base - 7.0)
    want = {"A": 3.0, "M": 8.0, "W": 1.0, "E": -4.0, "B": -4.0, "S": 2.0}
    for k, v in want.items():
        assert np.allclose(out[k], v, atol=1e-12), k
    print("SELFTEST decompose: offsets recovered, A = M + W + E + B + S")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="run names under LEGOESM_AMIP_RUNS")
    ap.add_argument("--out", required=True, help="npz with zonal-mean terms per run")
    ap.add_argument("--era5-window", action="append", required=True, metavar="RUN=FILE")
    ap.add_argument("--era5-fullmonth", action="append", required=True, metavar="RUN=FILE")
    a = ap.parse_args(argv)
    win = dict(x.split("=", 1) for x in a.era5_window)
    full = dict(x.split("=", 1) for x in a.era5_fullmonth)
    if set(win) != set(a.runs) or set(full) != set(a.runs):
        raise SystemExit("FATAL: --era5-window and --era5-fullmonth must name every run, once")
    selftest()
    ceres = xr.open_dataset(CERES_RAW)
    era5 = xr.open_dataset(ERA5_RLUTCS)
    era5_ts = xr.open_dataset(ERA5_TS)
    save = {}
    for run in a.runs:
        s = score(run, ceres, era5, era5_ts, win[run], full[run])
        print(f"\n=== {run}: model {s['year']}-{s['month']:02d} vs CERES/ERA5 clim of month "
              f"{s['month']} over {s['years'][0]}-{s['years'][-1]} ({s['years'].size} years); "
              f"closure max {s['resid']:.1e} W/m2; daily-built month - monthly file "
              f"{s['unit_check']:+.3f} W/m2 (global); simulated days {s['days'][0]}-{s['days'][1]}")
        print(f"{'region':18s} {'model':>7s} {'A m-Cc':>8s} {'M m-E5d':>8s} {'W window':>8s} {'E epoch':>8s} "
              f"{'B E5-Ct':>8s} {'S Ct-Cc':>8s} {'ts-skt K':>8s}")
        for name, r in s["rows"]:
            print(f"{name:18s} {r['model']:7.2f} " + " ".join(f"{r[k]:+8.2f}" for k in TERMS)
                  + f" {r['dts']:+8.2f}")
        tag = f"{run}"
        save[f"{tag}__lat"] = s["lat"]
        save[f"{tag}__ym"] = np.array([s["year"], s["month"], s["years"][0], s["years"][-1],
                                       s["years"].size])
        for k in TERMS:
            save[f"{tag}__{k}"] = s["zonal"][k]
        save[f"{tag}__global"] = np.array([s["rows"][0][1][k] for k in TERMS])
    np.savez(a.out, runs=np.array(a.runs), **save)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
