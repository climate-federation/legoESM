#!/usr/bin/env python3
"""legoESM AMIP bias against the CMIP6 AMIP multi-model ensemble.

Same observations, regridding, target grid, area weighting, TOA-albedo
definition and validity mask as ``bias_maps.py`` -- every one of those is
imported from there (and from ``regional_bias.py``), never re-derived.  What
this script adds is the ensemble:

* window   -- the (year, month) pairs the legoESM run actually published, read
              from its CMOR time axis.  Each CMIP6 model is averaged over the
              IDENTICAL months.  A window outside the CMIP6 AMIP period is a
              hard error; a model lacking any window month is left out and
              listed, never substituted.
* members  -- one per model: the lowest-f ``r1i1p1f*`` member, latest version
              directory.  Recorded in the CSV.
* spread   -- z = (legoESM bias) / (inter-model standard deviation of the
              CMIP6 biases), per cell, all against the same reference on the
              same grid.  |z| > 2: legoESM's bias exceeds twice the inter-model
              spread (not a min-max range test).

Every statistic is taken over ONE per-variable cell set: the cells where
legoESM, the reference and every included model all carry a value.  Only the
TOA albedo is ever masked (rsdt > threshold), so for every other variable this
is the whole globe.

Usage:
    cmip6_ensemble_bias.py --run logq30_base --out /path/figs
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import os
import pathlib
import re
import sys
import warnings

import numpy as np

from legoesm import constants

_DIR = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bm", _DIR / "bias_maps.py")
bm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bm)
rb = bm.rb

CMIP6_AMIP = os.environ.get("CMIP6_AMIP_ROOT", "/pool/data/CMIP6/data/CMIP")
AMIP_FIRST, AMIP_LAST = (1979, 1), (2014, 12)   # CMIP6 amip protocol period
VARS = ["albedo", "rsut", "rlut", "clt", "tas", "prw", "evspsbl", "pr"]
# CMOR units each CMIP6 file must carry -- the legoESM side and the reference
# are compared in these units by bias_maps, so a model in any other unit would
# be a silent unit error, not a bias.
_UNITS = {"rsut": "W m-2", "rsdt": "W m-2", "rlut": "W m-2", "clt": "%",
          "tas": "K", "prw": "kg m-2", "evspsbl": "kg m-2 s-1",
          "pr": "kg m-2 s-1", "psl": "Pa", "ua": "m s-1", "zg": "m",
          "rsutcs": "W m-2", "rlutcs": "W m-2", "hfls": "W m-2",
          "hfss": "W m-2", "rsds": "W m-2", "rsus": "W m-2", "rlds": "W m-2",
          "rlus": "W m-2", "tauu": "Pa", "clwvi": "kg m-2", "clivi": "kg m-2",
          "ta": "K", "va": "m s-1", "hus": "1", "hur": "%"}
# Published CMIP6 fields whose stored values contradict their own metadata.
# User decision 2026-10-15: CORRECT these, and only these -- the key is exact
# (model, variable, member, version directory), so a re-published version or
# another member is NOT corrected and will show up as an outlier again.
# Evidence: Jan-2001 native-grid reads (cos-lat mean, min, max) on Levante.
CORRECTIONS = {
    ("FGOALS-f3-L", "clt", "r1i1p1f1", "v20190422"): (
        100.0, "fraction 0-1 labelled '%'",
        "raw min 0.067 max 0.999 mean 0.636"),
    ("GFDL-AM4", "clt", "r1i1p1f1", "v20180807"): (
        100.0, "fraction 0-1 labelled '%'",
        "raw min 0.050 max 1.027 mean 0.665"),
    ("CIESM", "clt", "r1i1p1f1", "v20200417"): (
        100.0, "fraction 0-1 labelled '%'",
        "raw min 0.025 max 1.000 mean 0.692"),
    ("CAMS-CSM1-0", "evspsbl", "r1i1p1f1", "v20190708"): (
        -1.0, "sign reversed (surface-downward stored as upward evaporation)",
        "raw min -14.8 max 0.37 mean -2.68 mm/day"),
    ("CIESM", "pr", "r1i1p1f1", "v20200417"): (
        constants.rho_water,
        "m s-1 (water depth rate) labelled kg m-2 s-1; factor = water density",
        "raw max 0.043 mean 0.0030 mm/day"),
}

Z_LIM = 3.0
# z is undefined where the models agree to within nothing: polar-night rsut
# (every model 0), desert pr/evspsbl.  Cells whose inter-model spread is below
# this fraction of the variable's median spread (median over the valid cells)
# are greyed out and left out of the |z| > 2 fraction.  User-approved
# 2026-10-15.
SPREAD_FLOOR_FRAC = 0.1
_MONTH = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# ---------------------------------------------------------------- window ----
def run_window(run, var="rsut"):
    """(year, month) pairs the legoESM run published, from its CMOR time axis.

    ``bias_maps`` (via ``rb._load_model``) reads only the LAST CMOR file of a
    run, so the legoESM field covers that one file.  A run split over several
    files would make the window and the field disagree with the run's true
    coverage; refuse it rather than compare a truncated window.
    """
    import cftime
    d = rb._load_model(run, var)          # fatal if var is on both gn and gr
    pre = f"{rb.ROOT}/{run}/cmor/Amon/{var}_Amon_legoESM-1-0_amip_r1i1p1f1_"
    n = sum(len(glob.glob(f"{pre}{g}.nc")) + len(glob.glob(f"{pre}{g}_*.nc"))
            for g in ("gn", "gr"))
    if n > 1:
        raise SystemExit(f"FATAL: {run} has {n} CMOR {var} files; bias_maps "
                         "reads only the last one -- extend it before use")
    if d is None:
        raise SystemExit(f"{run}: no CMOR {var} -- cannot read the run window")
    t = d["time"]
    dates = cftime.num2date(np.asarray(t), t.attrs["units"],
                            t.attrs.get("calendar", "standard"))
    return sorted({(x.year, x.month) for x in dates})


def _tag(run):
    """Run name as a flat output-file tag: "a/b" -> "a__b"."""
    return run.replace("/", "__")


def check_window(window):
    """Raise unless every window month lies inside the CMIP6 AMIP period."""
    bad = [ym for ym in window if not AMIP_FIRST <= ym <= AMIP_LAST]
    if bad:
        raise SystemExit(f"FATAL: run window months {bad} lie outside the CMIP6 "
                         f"AMIP period {AMIP_FIRST}-{AMIP_LAST}; no fallback")


def window_label(window):
    if len(window) == 1:
        y, m = window[0]
        return f"{_MONTH[m - 1]} {y} single month"
    (y0, m0), (y1, m1) = window[0], window[-1]
    return (f"{_MONTH[m0 - 1][:3]} {y0} - {_MONTH[m1 - 1][:3]} {y1} "
            f"({len(window)} months)")


# ----------------------------------------------------------- CMIP6 files ----
def _f_index(member):
    return int(re.fullmatch(r"r1i1p1f(\d+)", member).group(1))


def correction(model, var, member, version):
    """(factor, reason) from ``CORRECTIONS`` on an EXACT key, else (1.0, None)."""
    hit = CORRECTIONS.get((model, var, member, version))
    if hit is None and any(k[:3] == (model, var, member) for k in CORRECTIONS):
        print(f"  WARNING: {model} {var} {member} {version} is not the version "
              "the CORRECTIONS table was verified on -- NOT corrected")
    return (1.0, None) if hit is None else (hit[0], hit[1])


def list_models(root=CMIP6_AMIP):
    """{model: (institute, member)} with the lowest-f r1i1p1f* member."""
    out, seen = {}, set()
    for d in sorted(glob.glob(f"{root}/*/*/amip")):
        inst, model = d.split("/")[-3:-1]
        mems = [m for m in os.listdir(d) if re.fullmatch(r"r1i1p1f\d+", m)]
        if model in seen:
            raise SystemExit(f"FATAL: {model} published by two institutes")
        seen.add(model)
        if mems:
            out[model] = (inst, min(mems, key=_f_index))
        else:
            print(f"  excluded (all variables): {model} has no r1i1p1f* member")
    return out


def model_files(root, inst, model, member, var, table="Amon"):
    """(grid, version, files) for one variable of one CMOR table (``Amon``,
    ``day``); None if not published."""
    base = f"{root}/{inst}/{model}/amip/{member}/{table}/{var}"
    grids = sorted(os.listdir(base)) if os.path.isdir(base) else []
    if not grids:
        return None
    if len(grids) > 1:
        raise SystemExit(f"FATAL: {model} {var} has grids {grids}; "
                         "choosing one is a decision, not a default")
    vers = sorted(os.listdir(f"{base}/{grids[0]}"))
    # The standard CMIP6 filename only: GISS-E2-1-G also ships every file a
    # second time as "<var>_Amon_amip_<model>_...", so a bare *.nc glob reads
    # each month twice.
    files = sorted(glob.glob(f"{base}/{grids[0]}/{vers[-1]}/"
                             f"{var}_{table}_{model}_amip_{member}_{grids[0]}_*.nc"))
    return grids[0], vers[-1], files


def _overlaps(path, window):
    """Does a CMOR filename's YYYYMM-YYYYMM range touch the window?"""
    m = re.search(r"_(\d{6})-(\d{6})\.nc$", path)
    if m is None:
        return True
    a, b = int(m.group(1)), int(m.group(2))
    return any(a <= y * 100 + mo <= b for y, mo in window)


def _select_levels(ds, v, plevs):
    """``v`` restricted to the pressure levels ``plevs`` [Pa], in that order;
    each must be in the file to within 1 Pa (no interpolation)."""
    if set(v.dims) != {"time", "plev", "lat", "lon"}:
        raise LookupError(f"not a (time, plev, lat, lon) field (dims {v.dims})")
    pf = np.asarray(ds["plev"], float)
    idx = []
    for p in plevs:
        k = np.flatnonzero(np.abs(pf - p) < 1.0)
        if k.size != 1:
            raise LookupError(f"plev {p:g} Pa not in the file")
        idx.append(int(k[0]))
    return v.isel(plev=idx).transpose("time", "plev", "lat", "lon")


def _read_steps(files, var, key_of, want, plevs=None):
    """{key: field} for every time step whose ``key_of(time)`` is in ``want``.

    Shared by the monthly window reader and the daily-year reader: unit check,
    level selection, (time, lat, lon) check, identical lat/lon across files,
    duplicate time steps refused.  Fields are float64 on the native grid,
    ``(lat, lon)`` or ``(plev, lat, lon)``.
    """
    import xarray as xr
    got, lat, lon, cal = {}, None, None, None
    for path in files:              # no dask here: read only the wanted slices
        with xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(
                use_cftime=True)) as ds:
            v = ds[var]
            units = v.attrs.get("units")
            if units != _UNITS[var]:
                raise LookupError(f"units {units!r}, expected {_UNITS[var]!r}")
            if plevs is not None:
                v = _select_levels(ds, v, plevs)
            elif set(v.dims) != {"time", "lat", "lon"}:
                raise LookupError(f"not a (time, lat, lon) field (dims {v.dims})")
            else:
                v = v.transpose("time", "lat", "lon")
            keys = [key_of(t) for t in v["time"].values]
            pick = [i for i, k in enumerate(keys) if k in want]
            if not pick:
                continue
            a = np.asarray(v.isel(time=pick), dtype=np.float64)
            for i, row in zip(pick, a):
                if keys[i] in got:
                    raise LookupError(f"time step {keys[i]} duplicated")
                got[keys[i]] = row
            la = np.asarray(ds["lat"], dtype=np.float64)
            lo = np.asarray(ds["lon"], dtype=np.float64) % 360.0
            if lat is not None and not (np.array_equal(la, lat)
                                        and np.array_equal(lo, lon)):
                raise LookupError("lat/lon differ between files")
            lat, lon = la, lo
            cal = v["time"].values[0].calendar
    return got, lat, lon, cal


def read_window(files, var, window, plevs=None):
    """One CMIP6 variable at each window month, native grid.

    Returns ``(fields[n_window, (n_plev,) lat, lon], lat, lon)`` in window
    order; raises ``LookupError`` with the reason when the model cannot be
    used (missing or duplicated month, wrong unit, grid that is not a 1-D
    lat/lon product, a level not in the file).
    """
    if not files:
        raise LookupError("no CMOR-named file in the version directory")
    files = [f for f in files if _overlaps(f, window)]
    if not files:
        raise LookupError("no file covers the window")
    got, lat, lon, _ = _read_steps(files, var, lambda t: (t.year, t.month),
                                   set(window), plevs)
    if sorted(got) != sorted(window):
        raise LookupError(f"window months missing or duplicated: got "
                          f"{sorted(got)}, need {sorted(window)}")
    return np.stack([got[k] for k in window]), lat, lon


def window_mean(files, var, window, plev=None):
    """Mean over the window months of one CMIP6 variable on its native grid.

    Returns ``(field[lat, lon], lat, lon)``; raises ``LookupError`` with the
    reason when the model cannot be used (missing month, wrong unit, grid that
    is not a 1-D lat/lon product).  ``plev`` [Pa] selects one pressure level of
    a (time, plev, lat, lon) field; the file must carry that level exactly.
    """
    f, lat, lon = read_window(files, var, window,
                              None if plev is None else [plev])
    return (f if plev is None else f[:, 0]).mean(axis=0), lat, lon


def _overlaps_years(path, years):
    """Does a daily CMOR filename's YYYYMMDD-YYYYMMDD range touch the years?"""
    m = re.search(r"_(\d{8})-(\d{8})\.nc$", path)
    if m is None:
        return True
    a, b = int(m.group(1)[:4]), int(m.group(2)[:4])
    return any(a <= y <= b for y in years)


def days_in_year(year, calendar):
    """Number of days of ``year`` in a CF calendar (365_day, 360_day, ...)."""
    import cftime
    return (cftime.datetime(year + 1, 1, 1, calendar=calendar)
            - cftime.datetime(year, 1, 1, calendar=calendar)).days


def read_year_days(files, var, years, plev=None):
    """Every daily step of the calendar ``years`` in the model's OWN calendar.

    The model's year is used whole (360, 365 or 366 days): band-pass and
    wave statistics need its continuous daily sequence, and a model calendar
    cannot be mapped day by day onto another.  Returns ``(fields[n_day, lat,
    lon], dates[(y, m, d)], lat, lon, calendar)``; a missing or duplicated day
    is a ``LookupError`` (the model is excluded, never patched).
    """
    if not files:
        raise LookupError("no CMOR-named file in the version directory")
    files = [f for f in files if _overlaps_years(f, years)]
    if not files:
        raise LookupError("no file covers the window years")
    got, lat, lon, cal = _read_steps(
        files, var, lambda t: (t.year, t.month, t.day), _AnyDayOf(years),
        None if plev is None else [plev])
    if not got:
        raise LookupError(f"no daily step in {list(years)}")
    need = sum(days_in_year(y, cal) for y in years)
    if len(got) != need:
        raise LookupError(f"{len(got)} daily steps in {list(years)}, the "
                          f"{cal} calendar has {need}")
    dates = sorted(got)
    a = np.stack([got[k] for k in dates])
    return (a if plev is None else a[:, 0]), dates, lat, lon, cal


class _AnyDayOf:
    """Membership test 'time step falls in one of the years' for _read_steps."""
    def __init__(self, years):
        self.years = set(years)

    def __contains__(self, key):
        return key[0] in self.years


def model_field(var, files_by_var, window, mlat, mlon, factors=None):
    """One CMIP6 model's window-mean field on the legoESM grid.

    Uses the SAME reduction as the reference (``rb.bin_to_model``) and, for the
    albedo, the SAME order as ``bias_maps._ref_clim``: bin rsut and rsdt, then
    form the ratio with ``bias_maps._toa_albedo``.  ``factors`` maps a CMOR
    variable to its ``CORRECTIONS`` factor, applied on the native grid.
    """
    def binned(v):
        f, lat, lon = window_mean(files_by_var[v], v, window)
        f = f * (factors or {}).get(v, 1.0)
        return rb.bin_to_model(f, lat, lon, mlat, mlon, label=v)
    if var == "albedo":
        return bm._toa_albedo(binned("rsut"), binned("rsdt"))[0]
    return binned(var)


# ------------------------------------------- multi-model page: per-model cache ----
# What the "legoESM vs CMIP6 multi-model" page reads from every CMIP6 model,
# computed ONCE per window (the run's (year, month) pairs) on the legoESM CMOR
# grid and stored one file per model, so every run of the same window reuses it.
MMM_MON2D = ["rsdt", "rsut", "rlut", "rsutcs", "rlutcs", "clt", "tas", "prw",
             "pr", "evspsbl", "psl", "hfls", "hfss", "rsds", "rsus", "rlds",
             "rlus", "tauu", "clwvi", "clivi"]
MMM_MON3D = ["ta", "ua", "va", "hus", "hur", "zg"]
# single pressure levels [Pa] of a 3-D variable also kept as full maps
MMM_LEVEL_MAPS = {"ua": (85000.0, 25000.0, 20000.0), "zg": (50000.0,), "ta": (85000.0, 20000.0),
                  "hus": (85000.0,)}
# daily: variable -> pressure level [Pa] (None = 2-D); what the suite's daily
# figures read (tropical OLR Hovmoller, storm tracks at the run's zg level)
MMM_DAILY = {"rlut": None, "zg": 85000.0}
# left out of the FIXED-set definition (user rule: only these two, and only
# because they shrink the set markedly); still plotted with their own N
MMM_FIXED_EXEMPT = ("clwvi", "clivi")
MMM_HOV_LAT = 15.0          # suite sec_hovmoller: 15S-15N band


def level_key(var, plev):
    return f"lev_{var}{int(round(plev / 100.0))}"


def mmm_keys():
    """Every cache key, monthly keys first; the fixed set needs all MONTHLY
    keys except those of MMM_FIXED_EXEMPT."""
    mon = ([f"mon_{v}" for v in MMM_MON2D] + [f"zm_{v}" for v in MMM_MON3D] + ["zm_vT"]
           + [level_key(v, p) for v, ps in MMM_LEVEL_MAPS.items() for p in ps])
    day = [f"day_{v}" for v in MMM_DAILY]
    return mon, day


def covers(rlat, rlon, mlat, mlon):
    """True when every target lat band and lon band receives at least one
    native grid point (the bin_to_model cell assignment).  A native grid
    coarser than the target leaves empty bands; such a model is excluded, as
    bin_to_model refuses to fill them."""
    dlat, dlon = float(mlat[1] - mlat[0]), float(mlon[1] - mlon[0])
    iy = ((np.asarray(rlat) - (mlat[0] - dlat / 2)) // dlat).astype(int)
    ix = ((np.asarray(rlon) - (mlon[0] - dlon / 2)) % 360.0 // dlon).astype(int)
    iy = iy[(iy >= 0) & (iy < mlat.size)]
    return (np.unique(iy).size == mlat.size
            and np.unique(np.clip(ix, 0, mlon.size - 1)).size == mlon.size)


def lat_bin_zonal(zm, src_lat, mlat):
    """(..., n_src_lat) zonal means -> (..., n_model_lat): cos-lat weighted
    mean of the source latitudes inside each model latitude band
    [lat - dlat/2, lat + dlat/2).  NaN propagates (a band with one NaN source
    latitude is NaN); a band with no source latitude is NaN.  src_lat must be
    ascending.  Used for the ERA5 sections in the validation suite too."""
    zm = np.asarray(zm, float)
    src_lat = np.asarray(src_lat, float)
    dl = float(mlat[1] - mlat[0])
    out = np.full(zm.shape[:-1] + (mlat.size,), np.nan)
    for i, la in enumerate(mlat):
        sel = (src_lat >= la - dl / 2) & (src_lat < la + dl / 2)
        if not sel.any():
            continue
        w = np.cos(np.deg2rad(src_lat[sel]))
        out[..., i] = (zm[..., sel] * w).sum(-1) / w.sum()
    return out


def stationary_eddy_flux(v, t):
    """Zonal mean of v*T* over longitude (last axis), * = deviation from the zonal mean over the longitudes
    where BOTH are finite (below-ground points left out); NaN where none is.  Applied to monthly means it is
    the stationary-eddy part only: transient eddies need daily or sub-daily v and T."""
    v, t = np.asarray(v, float), np.asarray(t, float)
    ok = np.isfinite(v) & np.isfinite(t)
    n = ok.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vm = np.where(ok, v, 0.0).sum(-1) / n
        tm = np.where(ok, t, 0.0).sum(-1) / n
        out = np.where(ok, (v - vm[..., None]) * (t - tm[..., None]), 0.0).sum(-1) / n
    return np.where(n > 0, out, np.nan)


def _ascending(f, lat):
    lat = np.asarray(lat, float)
    return (f[..., ::-1, :], lat[::-1]) if lat[0] > lat[-1] else (f, lat)


def _bin_or_exclude(f, lat, lon, mlat, mlon, label, allow_gaps=False):
    """rb.bin_to_model, with its FATAL refusals turned into an exclusion of
    this one model (LookupError) instead of a stop of the whole build."""
    try:
        return rb.bin_to_model(f, lat, lon, mlat, mlon, label=label,
                               allow_gaps=allow_gaps)
    except SystemExit as exc:
        raise LookupError(str(exc)) from None


def _plausible(a, label):
    """Refuse a field carrying an undecoded fill value (|x| >= 1e15)."""
    if np.nanmax(np.abs(a)) >= 1e15:
        raise LookupError(f"{label}: values >= 1e15 (undecoded fill value)")


def _why(exc):
    """Exclusion reason: the message of a LookupError, else type + message."""
    return str(exc) if isinstance(exc, LookupError) else f"{type(exc).__name__}: {exc}"


def cache_model(model, inst, member, window, mlat, mlon, plevs,
                root=CMIP6_AMIP):
    """Every page field of one CMIP6 model on the legoESM grid.

    Returns ``(arrays, status)``: ``arrays`` maps cache keys to float32 arrays,
    ``status`` maps every key to ``"ok"`` or the exclusion reason, plus
    ``grid_version`` and ``correction`` notes.  Keys:
      mon_<v>      (n_window, lat, lon) monthly maps, CORRECTIONS applied
      zm_<v>       (n_window, n_plev, lat) zonal means on ``plevs``
                   (longitudes below the model's ground are NaN in CMIP6 output
                   and left out of its zonal mean; NaN when all are)
      lev_<v><hPa> (n_window, lat, lon) single-level maps
      day_rlut     (n_day, lon) 15S-15N cos-lat mean, interpolated to mlon
                   (suite sec_hovmoller's treatment of ERA5)
      day_zg       (n_day, lat, lon) binned daily height at MMM_DAILY level
                   (a cell is NaN unless every native sample in it has data)
    """
    arrays, status, notes, keep3d = {}, {}, {}, {}
    years = sorted({y for y, _ in window})

    def files(v, table="Amon"):
        try:
            got = model_files(root, inst, model, member, v, table)
        except SystemExit as exc:          # e.g. two grids published: not ours to choose
            raise LookupError(str(exc)) from None
        if got is None:
            raise LookupError(f"no {table} {v} published")
        notes[f"{table}:{v}"] = f"{got[0]}/{got[1]}"
        return got

    def native(v, plevs_=None):
        g, ver, fs = files(v)
        a, lat, lon = read_window(fs, v, window, plevs_)
        fac, why = correction(model, v, member, ver)
        if why is not None:
            a = a * fac
            notes[f"correction:{v}"] = f"x {fac:g}: {why}"
        _plausible(a, v)
        a, lat = _ascending(a, lat)
        if not covers(lat, lon, mlat, mlon):
            raise LookupError(f"native grid {lat.size}x{lon.size} coarser than "
                              f"the {mlat.size}x{mlon.size} comparison grid")
        return a, lat, lon

    for v in MMM_MON2D:
        try:
            a, lat, lon = native(v)
            arrays[f"mon_{v}"] = np.stack([_bin_or_exclude(x, lat, lon, mlat, mlon, f"{model} {v}")
                                           for x in a]).astype(np.float32)
            status[f"mon_{v}"] = "ok"
        except (LookupError, OSError, ValueError, KeyError, SystemExit) as exc:
            status[f"mon_{v}"] = _why(exc)
    for v in MMM_MON3D:
        lev = MMM_LEVEL_MAPS.get(v, ())
        keys = [f"zm_{v}"] + [level_key(v, p) for p in lev]
        try:
            a, lat, lon = native(v, list(plevs))            # (n, plev, lat, lon)
            with warnings.catch_warnings():         # all-NaN rows -> NaN, by design
                warnings.simplefilter("ignore", RuntimeWarning)
                zm = np.nanmean(a, axis=-1)                # (n, plev, src_lat)
            arrays[f"zm_{v}"] = lat_bin_zonal(zm, lat, mlat).astype(np.float32)
            status[f"zm_{v}"] = "ok"
            if v in ("ta", "va"):
                keep3d[v] = (a, lat, lon)
            for p, k in zip(lev, keys[1:]):
                j = int(np.flatnonzero(np.abs(np.asarray(plevs) - p) < 1.0)[0])
                try:
                    # a cell is NaN unless every native point in it has a value (850 hPa lies below
                    # some models' ground there); the comparison then keeps only cells all carry
                    arrays[k] = np.stack([_bin_or_exclude(x, lat, lon, mlat, mlon, f"{model} {k}", allow_gaps=True)
                                          for x in a[:, j]]).astype(np.float32)
                    status[k] = "ok"
                except LookupError as exc:
                    status[k] = str(exc)
        except (LookupError, OSError, ValueError, KeyError, SystemExit) as exc:
            for k in keys:
                status[k] = _why(exc)
    # stationary-eddy heat flux [v*T*] of the monthly means (zonal deviations of the monthly fields)
    if "ta" in keep3d and "va" in keep3d:
        (t3, lat_t, lon_t), (v3, lat_v, lon_v) = keep3d["ta"], keep3d["va"]
        if t3.shape == v3.shape and np.array_equal(lat_t, lat_v) and np.array_equal(lon_t, lon_v):
            arrays["zm_vT"] = lat_bin_zonal(stationary_eddy_flux(v3, t3), lat_t, mlat).astype(np.float32)
            status["zm_vT"] = "ok"
        else:
            status["zm_vT"] = "ta and va on different grids"
    else:
        status["zm_vT"] = "needs zm_ta and zm_va"
    keep3d.clear()
    for v, p in MMM_DAILY.items():
        k = f"day_{v}"
        try:
            g, ver, fs = files(v, "day")
            a, dates, lat, lon, cal = read_year_days(fs, v, years, p)
            _plausible(a, k)
            a, lat = _ascending(a, lat)
            if not covers(lat, lon, mlat, mlon):
                raise LookupError(f"native grid {lat.size}x{lon.size} coarser than "
                                  f"the {mlat.size}x{mlon.size} comparison grid")
            if v == "rlut":
                sel = np.abs(lat) <= MMM_HOV_LAT
                w = np.cos(np.deg2rad(lat[sel]))
                h = np.tensordot(a[:, sel, :], w / w.sum(), axes=([1], [0]))
                if not np.isfinite(h).all():
                    raise LookupError("non-finite daily OLR in 15S-15N")
                o = np.argsort(lon)
                arrays[k] = np.stack([np.interp(mlon, lon[o], x[o], period=360.0)
                                      for x in h]).astype(np.float32)
            else:
                arrays[k] = np.stack([_bin_or_exclude(x, lat, lon, mlat, mlon, f"{model} {k}",
                                                      allow_gaps=True) for x in a]).astype(np.float32)
            arrays[f"{k}_dates"] = np.asarray(dates, dtype=np.int32)
            notes[f"{k}_calendar"] = cal
            status[k] = "ok"
        except (LookupError, OSError, ValueError, KeyError, SystemExit) as exc:
            status[k] = _why(exc)
    return arrays, {"status": status, "notes": notes, "member": member,
                    "institute": inst}


def _cache_job(args):
    model, inst, member, window, mlat, mlon, plevs, root, out = args
    import json
    import time
    t0 = time.time()
    arrays, meta = cache_model(model, inst, member, window, mlat, mlon, plevs, root)
    np.savez(out / f"{model}.npz", **arrays)
    meta["seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(out / f"{model}.json", "w"), indent=1)
    return model, meta


def fixed_set(status_by_model):
    """Models whose every MONTHLY key is "ok", except MMM_FIXED_EXEMPT keys."""
    mon, _ = mmm_keys()
    # zm_vT is derived from ta and va (it needs both on ONE grid, which staggered-grid models do not publish),
    # so it is not a published variable and does not define the set
    need = [k for k in mon if k != "zm_vT" and not any(k == f"mon_{v}" for v in MMM_FIXED_EXEMPT)]
    return sorted(m for m, st in status_by_model.items()
                  if all(st.get(k) == "ok" for k in need))


def build_cache(run, out, root=CMIP6_AMIP, workers=8, only=None):
    """Write <out>/<model>.npz + .json for every model and <out>/inventory.json.

    The window, grid and pressure levels are the run's (``run_window``,
    its tas grid, its ta levels); every run with the same window reuses the
    files.  ``only`` limits the build to some models (a partial inventory is
    then written; the fixed set is only defined on a full build).
    """
    import json
    from multiprocessing import Pool
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    window = run_window(run)
    check_window(window)
    d = rb._load_model(run, "tas")
    mlat, mlon = np.asarray(d.lat, float), np.asarray(d.lon, float) % 360.0
    plevs = np.asarray(rb._load_model(run, "ta")["plev"], float)
    models = list_models(root)
    unusable = sorted({d.split("/")[-2] for d in glob.glob(f"{root}/*/*/amip")}
                      - set(models))
    todo = [m for m in models if only is None or m in only]
    jobs = [(m, *models[m], window, mlat, mlon, plevs, root, out) for m in todo]
    print(f"cache {len(jobs)} models, window {window_label(window)}, grid "
          f"{mlat.size}x{mlon.size}, {plevs.size} levels, {workers} workers",
          flush=True)
    res = {}
    with Pool(workers) as p:
        for m, meta in p.imap_unordered(_cache_job, jobs):
            bad = sorted(k for k, s in meta["status"].items() if s != "ok")
            print(f"  {m:<20} {meta['seconds']:7.1f}s  not usable: {bad}", flush=True)
            res[m] = meta
    inv = {"window": window, "label": window_label(window), "run": str(run),
           "lat": mlat.tolist(), "lon": mlon.tolist(), "plev": plevs.tolist(),
           "keys": mmm_keys(), "fixed_exempt": list(MMM_FIXED_EXEMPT),
           "complete": only is None, "no_r1_member": unusable,
           "models": {m: res[m] for m in sorted(res)}}
    if only is None:
        inv["fixed_set"] = fixed_set({m: r["status"] for m, r in res.items()})
        print(f"fixed set: {len(inv['fixed_set'])} models", flush=True)
    json.dump(inv, open(out / "inventory.json", "w"), indent=1)
    return inv


# ------------------------------------------------------------ statistics ----
def area_mean(f, lat, valid):
    """cos-lat mean over ``valid`` (``rb.region_mean`` GLOBAL, renormalised).

    The GLOBAL box never reads longitude, so only its length matters here.
    """
    return rb.region_mean(f, lat, np.arange(f.shape[1]), rb.REGIONS["GLOBAL"],
                          valid=valid)


def pattern_corr(a, b, lat, valid):
    """cos-lat weighted centred pattern correlation over ``valid``."""
    da = a - area_mean(a, lat, valid)
    db = b - area_mean(b, lat, valid)
    return area_mean(da * db, lat, valid) / np.sqrt(
        area_mean(da ** 2, lat, valid) * area_mean(db ** 2, lat, valid))


def area_rms(d, lat, valid):
    return float(np.sqrt(area_mean(d ** 2, lat, valid)))


def ensemble_stats(lego, ref, models):
    """Bias fields and the per-cell z score.

    ``lego`` and ``ref`` are (lat, lon); ``models`` is (n, lat, lon).  The
    returned ``valid`` mask is where ALL inputs are finite; every field is NaN
    outside it.  ``spread`` is the sample (ddof=1) standard deviation across
    models of their biases.  ``z`` is additionally NaN where ``z_ok`` is False:
    spread zero, or below ``SPREAD_FLOOR_FRAC`` x its median over the valid
    cells.
    """
    models = np.asarray(models, dtype=np.float64)
    valid = (np.isfinite(lego) & np.isfinite(ref)
             & np.isfinite(models).all(axis=0))
    nan = np.where(valid, 1.0, np.nan)
    b_lego = (lego - ref) * nan
    b_mod = (models - ref[None]) * nan[None]
    spread = np.std(b_mod, axis=0, ddof=1)
    z_ok = (valid & (spread > 0.0)
            & (spread >= SPREAD_FLOOR_FRAC * np.median(spread[valid])))
    return {"valid": valid, "b_lego": b_lego, "b_mod": b_mod,
            "b_mmm": b_mod.mean(axis=0), "spread": spread,
            "z": np.divide(b_lego, spread, out=np.full_like(spread, np.nan),
                           where=z_ok), "z_ok": z_ok}


# ------------------------------------------------------------------ main ----
def collect(run, variables, root=CMIP6_AMIP):
    window = run_window(run)
    check_window(window)
    print(f"{run}: window {window_label(window)} {window}")
    models = list_models(root)
    rows, excluded, meta = [], [], {}
    for var in variables:
        for v in (["rsut", "rsdt"] if var == "albedo" else [var]):
            if run_window(run, v) != window:
                raise SystemExit(f"FATAL: legoESM {v} covers "
                                 f"{run_window(run, v)}, not {window}")
        got = bm._model_clim(run, var)
        if got is None:
            raise SystemExit(f"{run}: no model output for {var}")
        lego, mlat, mlon, months = got
        # bias_maps picks the reference months with a 365-day modulo that
        # ignores the time origin; it must agree with the decoded window.
        if list(months) != [m for _, m in window]:
            raise SystemExit(f"FATAL: {var} reference months {months} != "
                             f"window {window}")
        src, label, *_ = bm.SPEC[var]
        ref = bm._ref_clim(var, months, mlat, mlon, src)
        if ref is None:
            raise SystemExit(f"{var}: no {label} reference")
        scale = bm._DISPLAY_SCALE.get(var, 1.0)
        need = ["rsut", "rsdt"] if var == "albedo" else [var]
        names, fields, raw = [], [], {}
        for model, (inst, member) in models.items():
            fb, info, factors, fixes = {}, [], {}, []
            for v in need:
                got_f = model_files(root, inst, model, member, v)
                if got_f is None:
                    break
                fb[v] = got_f[2]
                info.append(f"{v}:{got_f[0]}/{got_f[1]}")
                fac, why = correction(model, v, member, got_f[1])
                if why is not None:
                    factors[v] = fac
                    fixes.append(f"{v} x {fac:g}: {why}")
            if len(fb) < len(need):
                excluded.append((var, model, member, f"no Amon {v}"))
                continue
            try:
                f = model_field(var, fb, window, mlat, mlon, factors)
                if factors:
                    raw[model] = model_field(var, fb, window, mlat, mlon) * scale
            except LookupError as exc:
                excluded.append((var, model, member, str(exc)))
                continue
            names.append(model)
            fields.append(f * scale)
            meta[(var, model)] = (member, " ".join(info), "; ".join(fixes))
        if len(names) < 2:
            raise SystemExit(f"{var}: {len(names)} CMIP6 models -- no spread")
        st = ensemble_stats(np.asarray(lego, float) * scale,
                            np.asarray(ref, float) * scale, np.stack(fields))
        check_corrections(var, names, fields, raw, st["valid"], mlat,
                          np.asarray(ref, float) * scale)
        rows.append((var, label, mlat, mlon, names, st,
                     np.asarray(lego, float) * scale,
                     np.asarray(ref, float) * scale))
        print(f"  {var}: N={len(names)}  valid on "
              f"{st['valid'].mean():.0%} of cells")
    return window, rows, excluded, meta


def check_corrections(var, names, fields, raw, valid, lat, ref):
    """Before/after global mean and pattern correlation vs the median of the
    OTHER models, for every corrected field.  Printed, not gated: whether a
    factor landed plausibly is read off these lines."""
    for model, before in raw.items():
        k = names.index(model)
        med = np.median(np.stack([f for j, f in enumerate(fields) if j != k]),
                        axis=0)
        after = fields[k]
        print(f"    corrected {var:<8} {model:<12} global mean "
              f"{area_mean(before, lat, valid):.4g} -> "
              f"{area_mean(after, lat, valid):.4g}  (median of others "
              f"{area_mean(med, lat, valid):.4g}, obs "
              f"{area_mean(ref, lat, valid):.4g});  pattern corr with that "
              f"median {pattern_corr(before, med, lat, valid):+.3f} -> "
              f"{pattern_corr(after, med, lat, valid):+.3f}, with obs "
              f"{pattern_corr(after, ref, lat, valid):+.3f}")


def instrument_check(rows):
    """legoESM bias exactly as bias_maps titles it (legoESM ∩ obs mask)."""
    print("  instrument check (bias_maps formulas, legoESM ∩ obs mask):")
    for var, _label, lat, lon, _n, _st, lego, ref in rows:
        f, r = bm._common_mask(lego, ref)
        d = f - r
        print(f"    {var:<8} global {bm._gm(d, lat, lon):+.3g}  "
              f"RMS(unweighted) {np.sqrt(np.nanmean(d ** 2)):.3g}  "
              f"RMS(area) {area_rms(d, lat, np.isfinite(d)):.3g}")


def write_csv(rows, meta, excluded, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variable", "model", "member", "grid_version", "correction",
                    "status", "global_mean_bias", "rms_bias_area_weighted"])
        for var, _l, lat, _lon, names, st, *_ in rows:
            v = st["valid"]
            w.writerow([var, "legoESM", "", "", "", "included",
                        f"{area_mean(st['b_lego'], lat, v):.6g}",
                        f"{area_rms(st['b_lego'], lat, v):.6g}"])
            for k, name in enumerate(names):
                b = np.nan_to_num(st["b_mod"][k])
                w.writerow([var, name, *meta[(var, name)], "included",
                            f"{area_mean(b, lat, v):.6g}",
                            f"{area_rms(b, lat, v):.6g}"])
        for var, model, member, why in excluded:
            w.writerow([var, model, member, "", "", f"excluded: {why}", "",
                        ""])
    print(f"  wrote {path}")


def _save(fig, out):
    fig.savefig(out, dpi=130)
    from PIL import Image
    im = Image.open(out).convert("RGB")
    im.thumbnail((1400, 1400 * im.height // im.width))
    im.save(out.with_suffix(".jpg"), quality=70)
    print(f"  wrote {out} (+ .jpg)")


def figure_a(run, window, rows, out_dir):
    import cartopy.crs as ccrs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 3.0 * len(rows)),
                             subplot_kw={"projection":
                                         ccrs.Robinson(central_longitude=180)},
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, (var, label, lat, lon, names, st, *_x) in enumerate(rows):
        units, blim = bm.SPEC[var][4], bm.SPEC[var][3]
        v = st["valid"]
        name = "TOA albedo" if var == "albedo" else var
        n = len(names)
        for j, (key, who) in enumerate([("b_lego", "legoESM"),
                                        ("b_mmm", f"CMIP6 MMM (N={n})")]):
            d = st[key]
            m = bm._panel(axes[i, j], lon, lat, st[key],
                          f"{name} {who} - {label}\nmean "
                          f"{area_mean(d, lat, v):+.3g} {units}  RMS "
                          f"{area_rms(d, lat, v):.3g}", "RdBu_r", -blim, blim,
                          units)
        fig.colorbar(m, ax=axes[i, :2], shrink=0.85, pad=0.01)
        z = st["z"]
        zk = st["z_ok"]
        fz = area_mean((np.abs(np.nan_to_num(z)) > 2).astype(float), lat, zk)
        fmask = 1.0 - area_mean(zk.astype(float), lat, v)
        from matplotlib.colors import ListedColormap
        bm._panel(axes[i, 2], lon, lat, np.where(v & ~zk, 1.0, np.nan), "",
                  ListedColormap(["0.65"]), 0.0, 1.0, "-")
        m3 = bm._panel(axes[i, 2], lon, lat, z,
                       f"{name} legoESM bias / CMIP6 spread (N={n})\n"
                       f"|z|>2 on {fz:.0%} of unmasked area; grey = spread "
                       f"< {SPREAD_FLOOR_FRAC:g} x median ({fmask:.1%})",
                       "RdBu_r", -Z_LIM, Z_LIM, "-")
        fig.colorbar(m3, ax=axes[i, 2], shrink=0.85, pad=0.01)
    fig.suptitle(f"PROVISIONAL  {run} vs CMIP6 AMIP r1 members: "
                 f"{window_label(window)} model fields vs the ESMValTool "
                 f"reference CLIMATOLOGIES of the same calendar months "
                 f"(area-weighted mean and RMS)", fontsize=11)
    out = pathlib.Path(out_dir) / f"cmip6_bias_maps_{_tag(run)}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    _save(fig, out)
    plt.close(fig)


def rank_of(lego_rms, model_rms):
    """1-based rank of legoESM among N+1 (1 = smallest RMS)."""
    return 1 + int(np.sum(np.asarray(model_rms) < lego_rms))


def figure_b(run, window, rows, out_dir, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 4
    nrow = -(-len(rows) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 6.5 * nrow),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    ranks = {}
    for ax, (var, label, lat, _lon, names, st, *_x) in zip(axes, rows):
        v = st["valid"]
        rms = [area_rms(b, lat, v) for b in st["b_mod"]]
        lr = area_rms(st["b_lego"], lat, v)
        tag = [n + ("*" if meta[(var, n)][2] else "") for n in names]
        allv = sorted(zip(rms + [lr], tag + ["legoESM"]))
        k = rank_of(lr, rms)
        ranks[var] = (k, len(names) + 1)
        y = np.arange(len(allv))
        ax.barh(y, [a for a, _ in allv],
                color=["C3" if n == "legoESM" else "0.6" for _, n in allv])
        ax.set_yticks(y, [n for _, n in allv], fontsize=6)
        ax.invert_yaxis()
        name = "TOA albedo" if var == "albedo" else var
        ax.set_title(f"{name} vs {label}  [{bm.SPEC[var][4]}]\nlegoESM rank "
                     f"{k} of {len(names) + 1}", fontsize=9)
        ax.set_xlabel("area-weighted RMS bias", fontsize=8)
    for ax in axes[len(rows):]:
        ax.set_visible(False)
    fixed = sorted({f"{n} {v}" for (v, n), m in meta.items() if m[2]})
    if fixed:
        fig.supxlabel("* published field corrected for a unit/sign error in "
                      "the CMIP6 file (see CSV): " + ", ".join(fixed),
                      fontsize=8)
    fig.suptitle(f"PROVISIONAL  {run} vs CMIP6 AMIP r1 members: global "
                 f"area-weighted RMS bias, {window_label(window)} vs reference "
                 f"climatologies of the same calendar months", fontsize=11)
    out = pathlib.Path(out_dir) / f"cmip6_rms_rank_{_tag(run)}.png"
    _save(fig, out)
    plt.close(fig)
    return ranks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-cache", dest="build_cache", action="store_true",
                    help="write the multi-model page cache (one file per CMIP6 "
                         "model, the run's window and grid) to --out and stop")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None,
                    help="comma-separated models (cache build only; partial)")
    args = ap.parse_args(argv)
    if args.build_cache:
        build_cache(args.run, args.out, workers=args.workers,
                    only=None if args.only is None else args.only.split(","))
        return 0
    window, rows, excluded, meta = collect(args.run, VARS)
    instrument_check(rows)
    print("  spread percentiles (min, 1, 50) and z summary:")
    for var, _l, lat, _lo, names, st, *_ in rows:
        s = st["spread"][st["valid"]]
        print(f"    {var:<8} N={len(names):2d}  sd {s.min():.3g} "
              f"{np.percentile(s, 1):.3g} {np.median(s):.3g}")
    print("  excluded:")
    for e in excluded:
        print(f"    {e[0]:<8} {e[1]:<22} {e[2]:<10} {e[3]}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, meta, excluded, out / f"cmip6_rms_{_tag(args.run)}.csv")
    figure_a(args.run, window, rows, out)
    ranks = figure_b(args.run, window, rows, out, meta)
    for var, _l, lat, _lo, _n, st, *_ in rows:
        v, zk = st["valid"], st["z_ok"]
        print(f"    z {var:<8} masked {1 - area_mean(zk.astype(float), lat, v):.1%}"
              f" of valid area; |z|>2 on "
              f"{area_mean((np.abs(np.nan_to_num(st['z'])) > 2).astype(float), lat, zk):.1%}"
              " of unmasked area")
    for var, (k, n) in ranks.items():
        print(f"    rank {var:<8} {k} of {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
