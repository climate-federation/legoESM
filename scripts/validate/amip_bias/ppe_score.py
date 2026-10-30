#!/usr/bin/env python3
"""Per-member score row for the perturbed-parameter ensemble (PPE).

One JSON row per member: every metric, every ``regional_bias.REGIONS`` region,
the member's value, the observation value(s), the bias, the named CONTROL's
value and member minus control.  The campaign reads member - control; the
biases are context.

Two sources of the 2-D CMOR means, both reduced by ``regional_bias``'s own
loaders and region weights (area weights always):

* monthly (default): the run's ``cmor/Amon`` files, exactly as
  ``regional_bias.py`` scores them (same variables, same obs, same months).
* ``--window START END``: the mean over model days START+1 .. END from the
  CMOR interval accumulator sidecars (``cmor_accum_day_<day>.npz``, written by
  ``Diagnostics.save_cmor_accumulators``: per-variable running SUM and sample
  COUNT of the open calendar month).  Window mean = (S_end - S_start) /
  (n_end - n_start).  A run that finished cleanly RETIRES its terminal sidecar
  and writes the open month as a partial-month Amon file instead (mean over
  the month's first day .. END); then S_end = file * n_end with
  n_end = n_start + cadence * (END - START), the per-variable cadence MEASURED
  from two sidecars of a named run (``--cadence-from RUN A B``), never assumed.
  The observation side is the climatology of the window's calendar month.
  A few-day mean against a monthly climatology is WEATHER-NOISE LIMITED; the
  row says so, and the member-minus-control difference over the SAME window is
  the campaign quantity.

Pressure-level metrics (``PLEV_METRICS``: ta at 850 and 700 hPa, hus at
850 hPa) are slices of the run's CMOR plev19 ``ta``/``hus`` (Amon file, or the
accumulator sidecars' 3-D sums, whose level axis is ``np.sort(CMIP6_PLEV19)``
-- ascending pressure, the driver's own convention, measured reversed w.r.t.
the Amon file's plev axis), windowed exactly like the 2-D fields, against the
ERA5 monthly climatology at the same level (``profile_rh_split``'s loader;
ERA5 hus converted to a mixing ratio, which is what the model's CMOR hus
holds).  A (level, cell) is dropped where the level lies below the surface on
EITHER side: model surface pressure (minimum over the run's months, or the
window mean for a window) and the ERA5 surface-pressure climatology --
``profile_rh_split``'s below-ground rule.  Each such row records its sampling.

Model-state cloud metrics come from the FINAL checkpoint (an instant, not a
mean) on the MPAS mesh (lat/lon/area/land from ``--mesh``):
liquid and ice water path, low-cloud fraction (max layer cloud fraction with
full-level pressure in 700..950 hPa), the band's dp-weighted mean cloud
fraction, the band's mass-weighted in-cloud liquid water (layers with
q_c > 1e-6 kg/kg) and the column's mass-weighted in-cloud droplet number
[cm-3] over the same cloudy layers (N_c per kg times moist air density).

Observation targets per metric are listed in ``ALT_OBS`` / ``CKPT_OBS``.  The
bias against a gappy dataset is taken over the cells that dataset covers
(model sampled on the same 5-degree cells), and ``model`` is the full-region
value.

Code version: every run's commit is read from its ``run_manifest.json``
(``["legoESM"]["commit"]``) and mapped to a PHYSICS VERSION through
``PHYSICS_EQUIVALENT`` (commits declared physics-identical, with the
evidence; any other commit is its own version).  ``--ctl`` takes one or more
candidate controls; candidates that have not finished (no ``results.txt``,
which the driver writes at completion -- a staged control dir carries a
copied manifest) are skipped, and the member is paired with the finished
candidate of its own physics version AND run mode (``run_mode``: the
manifest's process count, ``np1`` single-process/packed vs ``np4`` 4-rank);
none or several -> refused.  ``--any-run-mode`` drops the run-mode condition
(for a deliberate single-process-vs-MPI comparison).  The row records both
commits, physics versions and run modes.

Usage:
  ppe_score.py RUN [--ctl CTL [CTL ...]] [--window START END]
               [--cadence-from RUN A B] [--mesh NPZ] [--out FILE]
RUN / CTL are paths relative to $LEGOESM_AMIP_RUNS (regional_bias.ROOT).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import pathlib
import sys

import numpy as np

from legoesm import constants

_DIR = pathlib.Path(__file__).resolve().parent


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rb = _load("regional_bias")
wd = _load("window_diff")
cl = _load("cloud_layers")
prh = _load("profile_rh_split")
wd.ROOT = pathlib.Path(rb.ROOT)   # one run tree for every reused reader

# pressure-level metrics: name -> (CMOR 3-D variable, level [Pa])
PLEV_METRICS = {"ta850": ("ta", 85000.0), "ta700": ("ta", 70000.0),
                "hus850": ("hus", 85000.0)}
ERA5_LABEL = "reanalysis_ERA5"    # same key the ERA5-scored 2-D rows carry

# --- low-cloud band and cloudy-layer threshold (task specification) ---
P_BAND_TOP_PA = 70000.0
P_BAND_BOTTOM_PA = 95000.0
Q_C_CLOUDY = 1.0e-6               # kg/kg: a layer counts as liquid cloud
PER_M3_TO_PER_CM3 = 1.0e-6

ESACCI = "/work/bd1179/b309141/climateeval_input/observation_ESACCI-CLOUD/mon"
OBS4MIPS = "/work/bb1596/b309178/diffESM/obs/obs4MIPs"
DEFAULT_MESH = "/work/bb1596/b309178/diffESM/amip_runs/ppe/mesh6_latlonarea_land.npz"

# name: (src dir, glob under src, variable in file, check)
# check "fraction": values must lie in [0, 1] (GOCCP files say units "%" but
# hold fractions -- measured, max 1.0 over all 55 months).
# otherwise: the units attribute must equal the check string.
OBS = {
    "ESACCI_clt": (ESACCI, "clt/*.nc", "clt", "%"),
    "ESACCI_lwp": (ESACCI, "lwp/*.nc", "lwp", "kg m-2"),
    "ESACCI_clivi": (ESACCI, "clivi/*.nc", "clivi", "kg m-2"),
    "CALIPSO-GOCCP_cllcalipso": (f"{OBS4MIPS}/CALIPSO-GOCCP",
                                 "cllcalipso_*.nc", "cllcalipso", "fraction"),
    # MAC-LWP v1 (GES DISC MACLWP_mean): CLOUD-only liquid water path (no
    # rain), ocean only, g/m^2, one file per year whose time axis is a month
    # INDEX 0-11 ("months since YYYY-01-01") -> read by ``_month_index_clim``.
    # Negative values are valid and are kept in the averages (file comment).
    "MAC-LWP_lwp": (f"{OBS4MIPS}/MAC-LWP", "maclwp_cloudlwpave_*_v1.nc4",
                    "cloudlwp", "g/m^2"),
}
# datasets whose time axis is a 0-11 month index, with the factor to kg m-2
MONTH_INDEX_OBS = {"MAC-LWP_lwp": 1.0e-3}
# CMOR-mean metric -> extra obs (on top of regional_bias._SOURCE)
ALT_OBS = {"clt": ("ESACCI_clt",), "lwp": ("ESACCI_lwp",),
           "clivi": ("ESACCI_clivi",)}
# checkpoint metric -> obs
CKPT_OBS = {"ckpt_lwp": ("ESACCI_lwp", "MAC-LWP_lwp"),
            "ckpt_iwp": ("ESACCI_clivi",),
            "ckpt_low_cf": ("CALIPSO-GOCCP_cllcalipso",)}
CKPT_UNITS = {"ckpt_lwp": "kg m-2", "ckpt_iwp": "kg m-2", "ckpt_low_cf": "1",
              "ckpt_cf_950_700": "1", "ckpt_qc_incloud_950_700": "kg kg-1",
              "ckpt_nd_incloud": "cm-3"}

CAVEATS = {
    "window": ("A few-day mean compared with a multi-year monthly climatology "
               "is weather-noise limited; use member_minus_ctl over the same "
               "window, not the bias, to rank parameters."),
    "checkpoint": ("ckpt_* metrics are one instant (the final checkpoint), "
                   "not a time mean."),
    "goccp": ("CALIPSO-GOCCP low cloud is a lidar-simulator cover for "
              "680-1000 hPa (file plev_bnds); ckpt_low_cf is the model's max "
              "layer cloud fraction for 700-950 hPa. Not like-for-like."),
    "maclwp": ("MAC-LWP is cloud-only liquid water path (no rain) over "
               "ice-free ocean; ckpt_lwp is the model's cloud-liquid column "
               "(q_c, no rain), sampled on the same fully covered 5-degree "
               "boxes, so the pair is liquid-vs-liquid, ocean-only."),
    "epoch": ("Observations are climatologies (>=1979, each dataset's own "
              "record) of the run's calendar month(s), not the run's year."),
}


# ---------------------------------------------------------------- CMOR means
def _sidecar_level_index(p_pa):
    """Index of level ``p_pa`` on the accumulator's 3-D axis, which is
    ``np.sort(CMIP6_PLEV19)`` (the driver slices ``fields_3d[:, :, k]`` with
    that sorted axis)."""
    from legoesm.io.cmor_output import CMIP6_PLEV19
    axis = np.sort(np.asarray(CMIP6_PLEV19, dtype=np.float64))
    hit = np.flatnonzero(np.isclose(axis, p_pa))
    if hit.size != 1:
        raise SystemExit(f"FATAL: {p_pa} Pa is not a plev19 level")
    return int(hit[0])


def amon_level(arr3d, plev, p_pa, label):
    """(plev, lat, lon) Amon array -> the (lat, lon) slice at ``p_pa``,
    matched on the file's OWN plev axis."""
    hit = np.flatnonzero(np.isclose(np.asarray(plev, dtype=np.float64), p_pa))
    if hit.size != 1:
        raise SystemExit(f"FATAL: {label}: level {p_pa} Pa not on plev axis")
    return np.asarray(arr3d[hit[0]], dtype=np.float64)


def _select_month(md, month, label):
    """``md`` restricted to its single record of calendar ``month`` (None =
    keep every record).  Zero or several records -> FATAL."""
    if month is None or md is None:
        return md
    idx = [i for i, m in enumerate(rb._month_labels(md)) if m == month]
    if len(idx) != 1:
        raise SystemExit(f"FATAL: {label}: {len(idx)} records of month {month}")
    return md.isel(time=idx)


def _plev_monthly(run, month=None):
    """{metric: time-mean level field} and the model surface pressure for the
    below-ground mask (minimum over the months, as profile_rh_split)."""
    out = {}
    for name, (var, p_pa) in PLEV_METRICS.items():
        md = _select_month(rb._load_model(run, var), month, f"{run}/{var}")
        if md is None:
            continue
        mean = np.asarray(md[var], dtype=np.float64).mean(axis=0)
        out[name] = amon_level(mean, md["plev"], p_pa, f"{run}/{var}")
    ps = _select_month(rb._load_model(run, "ps"), month, f"{run}/ps")
    ps_min = None if ps is None else np.asarray(ps["ps"], dtype=np.float64).min(axis=0)
    return out, ps_min


def latlon_centres(nlat, nlon):
    """Cell-centre axes of the CMOR lat-lon grid, valid for sidecars stamped
    ``labelled_cell_centres`` (rows S->N, lon from 0)."""
    dlat, dlon = 180.0 / nlat, 360.0 / nlon
    return (-90.0 + dlat * (np.arange(nlat) + 0.5),
            dlon * (np.arange(nlon) + 0.5))


def monthly_fields(run, month=None):
    """{var: time-mean field} from the run's monthly CMOR files, the calendar
    months they cover, and the grid -- the reduction ``regional_bias.main``
    applies.  ``month``: use only that calendar month's record."""
    out, months, lat, lon = {}, None, None, None
    for var in rb.SCORED_VARS:
        md = rb._load_model(run, var)
        if md is None and var == "lwp":
            tot, ice = rb._load_model(run, "clwvi"), rb._load_model(run, "clivi")
            if tot is None or ice is None:
                continue
            md = tot.assign(lwp=tot["clwvi"] - ice["clivi"])
        md = _select_month(md, month, f"{run}/{var}")
        if md is None:
            continue
        m = rb._month_labels(md)
        if months is not None and m != months:
            raise SystemExit(f"FATAL: {run}/{var} covers months {m}, other "
                             f"variables {months}")
        months = m
        lat, lon = np.asarray(md.lat), np.asarray(md.lon)
        out[var] = np.asarray(md[var], dtype=np.float64).mean(axis=0)
    if not out:
        raise SystemExit(f"FATAL: {run} has no monthly CMOR output")
    lev, ps_min = _plev_monthly(run, month)
    out.update(mask_below_ground(lev, ps_min))
    return out, months, lat, lon


def mask_below_ground(lev, ps_model):
    """NaN where the metric's level lies below the MODEL surface (the ERA5
    side is masked in ``plev_obs``).  No surface pressure -> refuse."""
    if lev and ps_model is None:
        raise SystemExit("FATAL: pressure-level metrics need the run's ps")
    return {n: np.where(PLEV_METRICS[n][1] > ps_model, np.nan, f)
            for n, f in lev.items()}


def _sidecar(run, day):
    p = pathlib.Path(rb.ROOT) / run / f"cmor_accum_day_{day:04d}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    stamp = str(z["meta.lat_sampling"]) if "meta.lat_sampling" in z.files else None
    if stamp != "labelled_cell_centres":
        raise SystemExit(f"FATAL: {p} lat sampling stamp {stamp!r}; rows are "
                         "not the labelled cell centres")
    sums, month = wd.sidecar_sums(p)
    man = json.loads(str(z["monthly.__manifest__"]))
    for _y, _m, var, count, key in man.get("data_3d", []):
        if (_y, _m) != month:
            continue
        arr = np.asarray(z[f"monthly.{key}"], dtype=np.float64)
        for name, (base, p_pa) in PLEV_METRICS.items():
            if base != var:
                continue
            if arr.ndim != 3 or arr.shape[:2] != next(iter(sums.values()))[0].shape:
                raise SystemExit(f"FATAL: {p}: 3-D {var} shape {arr.shape}")
            sums[name] = (arr[:, :, _sidecar_level_index(p_pa)], int(count))
    return sums, month


def measure_cadence(run, day_a, day_b):
    """{var: samples per day} between two sidecars of ``run`` in one month."""
    a, b = _sidecar(run, day_a), _sidecar(run, day_b)
    if a is None or b is None:
        raise SystemExit(f"FATAL: cadence run {run} lacks sidecar day "
                         f"{day_a} or {day_b}")
    if a[1] != b[1]:
        raise SystemExit(f"FATAL: cadence sidecars of {run} are in different "
                         f"months {a[1]} vs {b[1]}")
    return {v: (b[0][v][1] - a[0][v][1]) / (day_b - day_a)
            for v in b[0] if v in a[0]}


def _partial(run, var, month):
    """``window_diff.partial_month`` for a 2-D variable or a level metric."""
    if var in PLEV_METRICS:
        base, p_pa = PLEV_METRICS[var]
        arr, lat, lon = wd.partial_month(run, base, *month)
        import xarray as xr
        f = sorted(glob.glob(f"{rb.ROOT}/{run}/cmor/Amon/{base}_Amon_*_g[nr]_*.nc"))
        plev = np.asarray(xr.open_dataset(f[-1], decode_times=False)["plev"])
        return amon_level(arr, plev, p_pa, f"{run}/{base}"), lat, lon
    return wd.partial_month(run, var, *month)


def window_fields(run, start, end, cadence=None, ref_run=None):
    """{var: mean over days start+1..end} from the sidecars (and the partial-
    month Amon file when the terminal sidecar was retired).

    Orientation guard on the partial-file path: with ``ref_run`` (the control)
    different from ``run``, the run's partial-month file is correlated with the
    CONTROL's file of the same day (a perturbed member's day-5 and day-10
    fields may legitimately decorrelate; a grid or orientation error gives
    ~0 or negative).  Without one (the control itself) the start sidecar's
    mean is correlated with the file, which checks the sidecar's orientation;
    members restart from the control's pinned sidecar."""
    if end <= start:
        raise SystemExit(f"FATAL: empty window {start}..{end}")
    s0 = _sidecar(run, start) if start > 0 else ({}, None)
    if s0 is None:
        raise SystemExit(f"FATAL: {run} has no cmor_accum_day_{start:04d}.npz")
    s1 = _sidecar(run, end)
    month = s1[1] if s1 is not None else s0[1]
    if month is None:
        raise SystemExit(f"FATAL: {run}: window 0..{end} needs "
                         f"cmor_accum_day_{end:04d}.npz")
    if s0[1] is not None and s0[1] != month:
        raise SystemExit(f"FATAL: {run}: sidecars {start} and {end} are in "
                         f"different months {s0[1]} vs {month}")
    spanned = {wd.bucket_key(d) for d in range(start + 1, end + 1)}
    if spanned != {month}:
        raise SystemExit(f"FATAL: {run}: days {start + 1}..{end} span "
                         f"{sorted(spanned)}, sidecar month is {month}")
    sums0 = s0[0]
    out, lat, lon = {}, None, None
    if s1 is not None:
        source = (f"sidecars day {start} and {end}" if start > 0
                  else f"sidecar day {end}")
        for var, (s_end, n_end) in s1[0].items():
            if var not in _WINDOW_VARS:
                continue
            s_st, n_st = sums0.get(var, (0.0, 0))
            if start > 0 and var not in sums0:
                raise SystemExit(f"FATAL: {run}/{var} absent from start sidecar")
            if n_end - n_st <= 0:
                raise SystemExit(f"FATAL: {run}/{var}: no samples in window")
            out[var] = (s_end - s_st) / (n_end - n_st)
        lat, lon = latlon_centres(*next(iter(out.values())).shape)
    else:
        source = (f"partial-month Amon (day {end}) minus sidecar day {start}"
                  if start > 0 else f"partial-month Amon (day {end})")
        if start > 0 and cadence is None:
            raise SystemExit(f"FATAL: {run}: terminal sidecar day {end} was "
                             "retired; pass --cadence-from RUN A B")
        names = set(sums0) if start > 0 else {
            os.path.basename(f).split("_")[0] for f in glob.glob(
                f"{rb.ROOT}/{run}/cmor/Amon/*_Amon_*_g[nr]_*.nc")}
        if start == 0:
            names |= set(PLEV_METRICS) | {"ps"}
        for var in sorted(names & _WINDOW_VARS):
            if not wd.publishes(run, PLEV_METRICS.get(var, (var,))[0]):
                continue
            mean_file, lat, lon = _partial(run, var, month)
            if start == 0:
                out[var] = mean_file
                continue
            s_st, n_st = sums0[var]
            if ref_run is not None and ref_run != run:
                ref_file = _partial(ref_run, var, month)[0]
                r = np.corrcoef(ref_file.ravel(), mean_file.ravel())[0, 1]
                what = f"member/control ({ref_run}) same-day file"
            else:
                r = np.corrcoef((s_st / n_st).ravel(), mean_file.ravel())[0, 1]
                what = "sidecar/file"
            if not r > wd.MIN_SPATIAL_CORR:
                raise SystemExit(f"FATAL: {run}/{var}: {what} spatial "
                                 f"correlation {r:.3f}; grid or orientation "
                                 "mismatch")
            if var not in cadence:
                raise SystemExit(f"FATAL: no measured cadence for {var}")
            n_new = cadence[var] * (end - start)
            out[var] = (mean_file * (n_st + n_new) - s_st) / n_new
    if "clwvi" in out and "clivi" in out:
        out["lwp"] = out["clwvi"] - out["clivi"]
    fx = sorted(glob.glob(f"{rb.ROOT}/{run}/cmor/fx/sftlf_fx_*.nc"))
    if fx:
        import xarray as xr
        d = xr.open_dataset(fx[-1])
        if not (np.allclose(d.lat, lat) and np.allclose(np.asarray(d.lon) % 360, lon)):
            raise SystemExit(f"FATAL: {run}: sidecar grid differs from fx grid")
    lev = {v: out[v] for v in PLEV_METRICS if v in out}
    if lev:
        out.update(mask_below_ground(lev, out.get("ps")))
    out = {v: np.asarray(f, dtype=np.float64) for v, f in out.items()
           if v in rb.SCORED_VARS or v in PLEV_METRICS}
    return out, [month[1]], lat, lon, source


_WINDOW_VARS = set(rb.SCORED_VARS) | {"clwvi", "ps"} | set(PLEV_METRICS)


# --------------------------------------------------------------- observations
_OBS_CACHE = {}


def obs_field(name, months, lat, lon):
    """An extra observation dataset's climatology binned to the CMOR grid
    (gaps allowed, NaN where not fully covered), or a string saying why it is
    absent.  Files present but variable/unit wrong -> FATAL."""
    key = (name, tuple(months), lat.size, lon.size)
    if key in _OBS_CACHE:
        return _OBS_CACHE[key]
    src, pattern, var, check = OBS[name]
    files = sorted(glob.glob(f"{src}/{pattern}"))
    if not files:
        res = f"absent: no files {src}/{pattern}"
        print(f"  WARNING: {name} {res}")
        _OBS_CACHE[key] = res
        return res
    import xarray as xr
    d = xr.open_dataset(files[0], decode_times=False)
    if var not in d:
        raise SystemExit(f"FATAL: {files[0]} has no variable {var!r} "
                         f"(has {list(d.data_vars)})")
    units = d[var].attrs.get("units")
    if check != "fraction" and units != check:
        raise SystemExit(f"FATAL: {files[0]}:{var} units {units!r}, expected "
                         f"{check!r}")
    if name in MONTH_INDEX_OBS:
        res = _month_index_clim(files, var, months, lat, lon,
                                MONTH_INDEX_OBS[name])
    else:
        res = rb._ref_clim(var, months, lat, lon, src=src, allow_gaps=True,
                           pattern=pattern)
    if res is None:
        raise SystemExit(f"FATAL: {name}: no data >= {rb.REF_MIN_YEAR} for "
                         f"months {months}")
    if check == "fraction" and np.nanmax(res) > 1.0 + 1e-6:
        raise SystemExit(f"FATAL: {name} values exceed 1; not a fraction")
    _OBS_CACHE[key] = res
    return res


def _month_index_clim(files, var, months, lat, lon, to_kg_m2):
    """Climatology of ``months`` from yearly files whose time axis is a month
    index (0 = January), mean over every year present (per cell, over the
    years that carry data), scaled to kg m-2 and binned to the CMOR grid with
    gaps (a cell is NaN unless every native cell in it has data)."""
    import xarray as xr
    acc = []
    for f in files:
        d = xr.open_dataset(f, decode_times=False)
        if var not in d:
            raise SystemExit(f"FATAL: {f} has no variable {var!r}")
        idx = np.asarray(d["time"]).astype(int)
        if sorted(idx) != list(range(12)):
            raise SystemExit(f"FATAL: {f}: time is not a 0-11 month index")
        for m in months:
            acc.append(np.asarray(d[var].isel(time=int(np.flatnonzero(idx == m - 1)[0])),
                                  dtype=np.float64))
        rlat = np.asarray(d["lat"], dtype=np.float64)
        rlon = np.asarray(d["lon"], dtype=np.float64) % 360.0
    stack = np.stack(acc)
    n = np.isfinite(stack).sum(0)
    clim = np.where(n > 0, np.nansum(stack, 0) / np.maximum(n, 1), np.nan)
    return rb.bin_to_model(clim * to_kg_m2, rlat, rlon, lat, lon,
                           label=var, allow_gaps=True)


def plev_obs(name, months, lat, lon):
    """ERA5 climatology of ``months`` at the metric's level on the CMOR grid
    (``profile_rh_split._era5_on_model``), NaN where the level is below the
    ERA5 climatological surface; hus as a mixing ratio."""
    key = ("plev", name, tuple(months), lat.size, lon.size)
    if key not in _OBS_CACHE:
        var, p_pa = PLEV_METRICS[name]
        f = prh._era5_on_model(var, months, np.array([p_pa]), lat, lon)[0]
        if var == "hus":
            f = prh._to_mixing_ratio(f)
        ps_e = np.min([rb.bin_to_model(*prh._era5_surface_pressure([m]), lat,
                                       lon, label="ERA5 ps")
                       for m in sorted(set(months))], axis=0)
        _OBS_CACHE[key] = np.where(p_pa > ps_e, np.nan, f)
    return _OBS_CACHE[key]


def _default_obs(var, months, lat, lon):
    key = ("default", var, rb.CLEARSKY_REF, tuple(months), lat.size, lon.size)
    if key not in _OBS_CACHE:
        _OBS_CACHE[key] = rb._ref_clim(var, months, lat, lon)
    return _OBS_CACHE[key]


def _rmean(field, lat, lon, box, valid):
    try:
        return rb.region_mean(field, lat, lon, box, valid=valid)
    except SystemExit:          # region has no valid cells
        return None


# ------------------------------------------------------------ CMOR metrics
def cmor_metrics(fields, months, lat, lon, land, sampling=None):
    """{f"{var}@{region}": {model, obs{src: v}, bias{src: v}}}; ``land`` is
    the run's sftlf mask on the CMOR grid (``regional_bias._land_mask``).
    Cells where the model field is NaN (below ground at a pressure level)
    are dropped from the weights on both sides."""
    rows = {}
    for var, mv in fields.items():
        refs = {}
        if var in PLEV_METRICS:
            refs[ERA5_LABEL] = plev_obs(var, months, lat, lon)
        else:
            ob = _default_obs(var, months, lat, lon)
            if ob is not None:
                refs[os.path.basename(os.path.dirname(rb._SOURCE[var]))] = ob
        for name in ALT_OBS.get(var, ()):
            refs[name] = obs_field(name, months, lat, lon)
        fin = np.isfinite(mv)
        mv = np.where(fin, mv, 0.0)
        for region, box in rb.REGIONS.items():
            valid = rb._region_valid(region, land)
            valid = fin if valid is None else (valid & fin)
            row = {"model": _rmean(mv, lat, lon, box, valid), "obs": {}, "bias": {}}
            if var in PLEV_METRICS:
                row["sampling"] = (f"{sampling}; level {PLEV_METRICS[var][1]:g} "
                                   "Pa; cells below ground on either side "
                                   "dropped")
            for src, ob in refs.items():
                if isinstance(ob, str):
                    row["obs"][src] = ob
                    continue
                cov = np.isfinite(ob) & valid
                o = _rmean(np.nan_to_num(ob), lat, lon, box, cov)
                m = _rmean(mv, lat, lon, box, cov)
                row["obs"][src] = o
                row["bias"][src] = None if o is None else m - o
            if var in rb.CLEARSKY_VARS:
                row["clearsky_ref"] = rb.clearsky_label()
            rows[f"{var}@{region}"] = row
    return rows


# ------------------------------------------------------- checkpoint metrics
def load_mesh(path):
    z = np.load(path)
    return {k: np.asarray(z[k]) for k in ("lat", "lon", "area", "land")}


def checkpoint_columns(path, ncell):
    """Per-cell cloud quantities from one checkpoint, in global mesh order.
    Pooled (mass-weighted) quantities are returned as (numerator,
    denominator) so a region pools them with area weights."""
    from legoesm.atmosphere.physics._shared import compute_rho

    z = np.load(path)
    order = cl.cell_order(z, ncell)

    def col(name):
        if name not in z.files:
            raise SystemExit(f"FATAL: {path} lacks {name}")
        return np.asarray(z[name], dtype=np.float64)[order]

    vg = np.asarray(z["meta_vgrid"], dtype=np.float64)   # (2, nlev+1) A, B
    ps = col("p_s")
    p_half = vg[0][None, :] * constants.p_ref + vg[1][None, :] * ps[:, None]
    dp = np.diff(p_half, axis=1)
    if not np.all(dp > 0):
        raise SystemExit(f"FATAL: {path}: non-monotone vertical grid")
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    t_air, q_v, q_c, q_i = col("T"), col("trc_q_v"), col("trc_q_c"), col("trc_q_i")
    n_c, cf = col("trc_N_c"), col("physstate_cloud_fraction")
    mass = dp / constants.g                                   # kg m-2 per layer
    band = (p_full >= P_BAND_TOP_PA) & (p_full <= P_BAND_BOTTOM_PA)
    has_band = band.any(axis=1)
    cloudy = q_c > Q_C_CLOUDY
    rho = np.asarray(compute_rho(t_air, p_full, q_v))
    nd = n_c * rho * PER_M3_TO_PER_CM3
    # A run without a prognostic droplet number carries N_c = 0 (the optics
    # fall back to a specified value).  Zero is a plausible-looking number,
    # so the metric is made undefined (NaN) instead of reported as 0 cm-3.
    if cloudy.any() and not np.any(n_c[cloudy] > 0.0):
        nd = np.full_like(nd, np.nan)
    bm = np.where(band, mass, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {
            "ckpt_lwp": (q_c * mass).sum(1),
            "ckpt_iwp": (q_i * mass).sum(1),
            "ckpt_low_cf": np.where(has_band, np.where(band, cf, -np.inf).max(1), np.nan),
            "ckpt_cf_950_700": np.where(has_band, (cf * bm).sum(1) / bm.sum(1), np.nan),
        }
    cm = np.where(cloudy, mass, 0.0)
    out["ckpt_nd_incloud"] = ((nd * cm).sum(1), cm.sum(1))
    cbm = np.where(cloudy & band, mass, 0.0)
    out["ckpt_qc_incloud_950_700"] = ((q_c * cbm).sum(1), cbm.sum(1))
    t_low = t_air[:, -1]
    return out, t_low


def _mesh_cell_index(mlat, mlon, lat, lon):
    """(iy, ix) of the CMOR grid cell holding each mesh cell (same binning as
    ``regional_bias.bin_to_model``)."""
    dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    iy = np.clip(((mlat - (lat[0] - dlat / 2)) // dlat).astype(int), 0, lat.size - 1)
    ix = np.clip(((mlon - (lon[0] - dlon / 2)) % 360.0 // dlon).astype(int), 0, lon.size - 1)
    return iy, ix


def _mesh_mean(val, area, mask):
    """Area mean of a per-cell value (or pooled (num, den) pair) over mask,
    ignoring cells where it is undefined; None when nothing is left."""
    if isinstance(val, tuple):
        num, den = val
        d = (area * den)[mask].sum()
        x = (area * num)[mask].sum()
        return None if (d <= 0 or not np.isfinite(x)) else float(x / d)
    ok = mask & np.isfinite(val)
    w = area[ok].sum()
    return None if w <= 0 else float((area[ok] * val[ok]).sum() / w)


def bin_mesh_to_grid(val, mlat, mlon, area, lat, lon):
    """Area-weighted BIN average of a per-cell mesh value onto the CMOR grid:
    each mesh cell goes, whole, to the grid cell holding its centre (the
    ``_mesh_cell_index`` binning), weighted by its own area.  Cells where
    ``val`` is not finite carry no weight; a grid cell that receives no finite
    mesh cell is NaN (never 0).  Centre binning, not polygon overlap."""
    iy, ix = _mesh_cell_index(mlat, mlon % 360.0, lat, lon)
    flat = iy * lon.size + ix
    ok = np.isfinite(val)
    n = lat.size * lon.size
    num = np.bincount(flat[ok], weights=(area * val)[ok], minlength=n)
    den = np.bincount(flat[ok], weights=area[ok], minlength=n)
    out = np.divide(num, den, out=np.full(n, np.nan), where=den > 0)
    return out.reshape(lat.size, lon.size)


def mesh_columns(path, mesh):
    """``checkpoint_columns`` after the mesh/checkpoint geometry check."""
    cols, t_low = checkpoint_columns(path, mesh["lat"].size)
    r = np.corrcoef(np.abs(mesh["lat"]), t_low)[0, 1]
    if r > -0.5:     # same geometry sanity as cloud_layers.py
        raise SystemExit(f"FATAL: mesh/checkpoint mismatch, corr(|lat|, "
                         f"T_lowest) = {r:+.2f}")
    return cols


def checkpoint_metrics(path, mesh, months, lat, lon, land):
    cols = mesh_columns(path, mesh)
    iy, ix = _mesh_cell_index(mesh["lat"], mesh["lon"] % 360.0, lat, lon)
    rows = {}
    for metric, val in cols.items():
        refs = {n: obs_field(n, months, lat, lon) for n in CKPT_OBS.get(metric, ())}
        for region, box in rb.REGIONS.items():
            m = cl.region_mask(mesh["lat"], mesh["lon"] % 360.0, box)
            if region in rb.LAND_ONLY:
                m = m & mesh["land"].astype(bool)
            row = {"model": _mesh_mean(val, mesh["area"], m), "obs": {}, "bias": {}}
            valid = None
            if region in rb.LAND_ONLY:
                valid = rb._region_valid(region, land)
            for src, ob in refs.items():
                if isinstance(ob, str):
                    row["obs"][src] = ob
                    continue
                cov = np.isfinite(ob) if valid is None else (np.isfinite(ob) & valid)
                o = _rmean(np.nan_to_num(ob), lat, lon, box, cov)
                mm = _mesh_mean(val, mesh["area"], m & cov[iy, ix])
                row["obs"][src] = o
                row["bias"][src] = None if (o is None or mm is None) else mm - o
            rows[f"{metric}@{region}"] = row
    return rows


# ---------------------------------------------------------------- driver
def score_run(run, window=None, cadence=None, mesh=None, ref_run=None,
              month=None, ckpt_day=None):
    """All metrics of one run: {"meta": ..., "metrics": {key: row}}.
    ``month``: score only that calendar month's monthly record;
    ``ckpt_day``: take the checkpoint metrics from that day (default: the
    final checkpoint)."""
    if window is None:
        fields, months, lat, lon = monthly_fields(run, month)
        source = ("monthly CMOR Amon" if month is None
                  else f"monthly CMOR Amon, month {month} record")
        cks = sorted(glob.glob(f"{rb.ROOT}/{run}/checkpoint_day_*.npz"))
        ck = cks[-1] if cks else None
        if ckpt_day is not None:
            ck = f"{rb.ROOT}/{run}/checkpoint_day_{ckpt_day:04d}.npz"
            if not os.path.exists(ck):
                raise SystemExit(f"FATAL: {ck} missing")
    else:
        fields, months, lat, lon, source = window_fields(run, *window, cadence,
                                                       ref_run=ref_run)
        ck = f"{rb.ROOT}/{run}/checkpoint_day_{window[1]:04d}.npz"
        if not os.path.exists(ck):
            ck = None
    land = rb._land_mask(run, lat, lon)
    metrics = cmor_metrics(fields, months, lat, lon, land, sampling=(
        source if window is None else
        f"{source}: mean over model days {window[0] + 1}..{window[1]}"))
    if mesh is not None:
        if ck is None:
            raise SystemExit(f"FATAL: {run}: no final checkpoint")
        metrics.update(checkpoint_metrics(ck, mesh, months, lat, lon, land))
    meta = {"run": run, "months": months, "cmor_source": source,
            "clearsky_ref": rb.clearsky_label(),
            "window_days": list(window) if window else None,
            "checkpoint": ck}
    return {"meta": meta, "metrics": metrics}


# Commits declared to be ONE physics version, each group with its evidence.
# The version's name is the group's first commit.  Declared here only.
PHYSICS_EQUIVALENT = (
    (("688110518eb8ca29cffe821bf7f2396b795a6cf9",
      "b5dd7db87976b235d0e50930e37cc2cdbaccb0cc"),
     "resolved production configs byte-identical; only --params "
     "reachability rows added (coordinator 2026-10-29; git: b5dd7db879 is "
     "the single commit after 688110518e, 8 files, --params plumbing)"),
    (("1e0e28bf1928a599aafaba236bbf9b5e96f92446",
      "fe0032b7d926e3e9f53647b2f64fbb553a9337f9"),
     "forward-bitwise identical: turbulence outputs 0 differing elements on "
     "642 columns; only reverse-mode AD changed (coordinator 2026-10-29; git: "
     "fe0032b7d9 is the single commit after 1e0e28bf19, CLUBB flux-limiter "
     "adjoint fix)"),
)


def physics_version(commit):
    """The physics version a commit belongs to (``PHYSICS_EQUIVALENT``)."""
    for group, _evidence in PHYSICS_EQUIVALENT:
        if commit in group:
            return group[0]
    return commit


def run_finished(run):
    """The driver writes ``results.txt`` when a run completes; a staged
    directory (copied checkpoints and manifest) has none."""
    return (pathlib.Path(rb.ROOT) / run / "results.txt").exists()


def run_commit(run):
    """The code commit a run was made with: ``run_manifest.json``
    ``["legoESM"]["commit"]``.  Missing manifest or key -> FATAL."""
    p = pathlib.Path(rb.ROOT) / run / "run_manifest.json"
    if not p.exists():
        raise SystemExit(f"FATAL: {p} missing; cannot tell the run's commit")
    c = json.loads(p.read_text()).get("legoESM", {}).get("commit")
    if not c:
        raise SystemExit(f"FATAL: {p} has no legoESM.commit")
    return c


def run_mode(run):
    """``np<N>`` from the manifest's ``reproducibility.n_processes``."""
    p = pathlib.Path(rb.ROOT) / run / "run_manifest.json"
    n = json.loads(p.read_text()).get("reproducibility", {}).get("n_processes")
    if n is None:
        raise SystemExit(f"FATAL: {p} has no reproducibility.n_processes")
    return f"np{int(n)}"


def pick_control(run, candidates, match_run_mode=True):
    """The FINISHED candidate control of ``run``'s physics version (and run
    mode, unless ``match_run_mode`` is False); FATAL when none (or more than
    one) matches.  Unfinished candidates are skipped (their manifest may be a
    stale copy)."""
    mine = physics_version(run_commit(run))
    mode = run_mode(run) if match_run_mode else None
    done = [c for c in candidates if run_finished(c)]
    for c in candidates:
        if c not in done:
            print(f"  skipped control candidate {c}: not finished "
                  "(no results.txt)", file=sys.stderr)
    hits = [c for c in done if physics_version(run_commit(c)) == mine
            and (mode is None or run_mode(c) == mode)]
    if len(hits) != 1:
        raise SystemExit(f"FATAL: {run} (physics version {mine}, run mode "
                         f"{mode or 'any'}) has "
                         f"{len(hits)} matching finished controls among "
                         f"{list(candidates)}")
    return hits[0]


def score_member(run, ctl=None, window=None, cadence=None, mesh=None,
                 match_run_mode=True, month=None, ckpt_day=None):
    """``ctl``: one control or a list of candidates (paired by physics
    version and, unless ``match_run_mode`` is False, run mode)."""
    commit = run_commit(run)
    if ctl is not None:
        ctl = pick_control(run, [ctl] if isinstance(ctl, str) else list(ctl),
                           match_run_mode)
    row = score_run(run, window, cadence, mesh, ref_run=ctl, month=month,
                    ckpt_day=ckpt_day)
    caveats = [CAVEATS["checkpoint"], CAVEATS["goccp"], CAVEATS["maclwp"],
               CAVEATS["epoch"]]
    if window is not None:
        caveats.insert(0, CAVEATS["window"])
    out = {"member": os.path.basename(run.rstrip("/")), "run": run,
           "ctl": ctl, "commit": commit,
           "ctl_commit": None if ctl is None else run_commit(ctl),
           "physics_version": physics_version(commit),
           "ctl_physics_version": (None if ctl is None
                                   else physics_version(run_commit(ctl))),
           "run_mode": run_mode(run),
           "ctl_run_mode": None if ctl is None else run_mode(ctl),
           "caveats": caveats, "meta": row["meta"],
           "units": {"ckpt": CKPT_UNITS, "cmor": "CMOR units of each variable",
                     "ta850": "K", "ta700": "K",
                     "hus850": "kg kg-1 (mixing ratio, both sides)"}}
    if ctl is not None:
        c = score_run(ctl, window, cadence, mesh, month=month,
                      ckpt_day=ckpt_day)
        if c["meta"]["months"] != row["meta"]["months"]:
            raise SystemExit("FATAL: member and control cover different months")
        out["ctl_meta"] = c["meta"]
        for k, r in row["metrics"].items():
            cv = c["metrics"].get(k, {}).get("model")
            r["ctl"] = cv
            r["member_minus_ctl"] = (None if cv is None or r["model"] is None
                                     else r["model"] - cv)
    out["metrics"] = row["metrics"]
    return out


def mean_rows(rows):
    """Equal-weight mean of several score rows of ONE member against ONE
    control (e.g. three calendar months): every numeric model / ctl /
    member_minus_ctl / obs / bias value averaged; a value missing or None in
    any row is None.  Rows of different members, controls, versions or run
    modes are refused."""
    same = ("member", "ctl", "physics_version", "ctl_physics_version",
            "run_mode", "ctl_run_mode")
    for k in same:
        if len({json.dumps(r.get(k)) for r in rows}) != 1:
            raise SystemExit(f"FATAL: rows differ in {k}")

    def avg(vals):
        return (None if any(not isinstance(v, (int, float)) for v in vals)
                else float(np.mean(vals)))

    out = {k: rows[0].get(k) for k in same + ("run", "commit", "ctl_commit",
                                             "caveats", "units")}
    out["meta"] = {"mean_of": [r.get("meta") for r in rows]}
    keys = set(rows[0]["metrics"])
    for r in rows[1:]:
        keys &= set(r["metrics"])
    metrics = {}
    for k in sorted(keys):
        rs = [r["metrics"][k] for r in rows]
        m = {f: avg([x.get(f) for x in rs])
             for f in ("model", "ctl", "member_minus_ctl")}
        for f in ("obs", "bias"):
            srcs = set(rs[0].get(f) or {})
            m[f] = {s: avg([(x.get(f) or {}).get(s) for x in rs]) for s in srcs}
        metrics[k] = m
    out["metrics"] = metrics
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--mean-of", nargs="+", default=None, metavar="ROW",
                    help="write the equal-weight mean of these score rows")
    ap.add_argument("--ctl", nargs="+", default=None,
                    help="control run(s); paired with RUN by manifest commit")
    ap.add_argument("--window", nargs=2, type=int, metavar=("START", "END"))
    ap.add_argument("--cadence-from", nargs=3, metavar=("RUN", "A", "B"))
    ap.add_argument("--mesh", default=DEFAULT_MESH)
    ap.add_argument("--month", type=int, default=None,
                    help="score only this calendar month's monthly record")
    ap.add_argument("--checkpoint-day", type=int, default=None,
                    help="checkpoint metrics from this day (default: last)")
    ap.add_argument("--any-run-mode", action="store_true",
                    help="pair with a control of any run mode")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="skip the checkpoint cloud metrics")
    ap.add_argument("--out", default=None)
    rb.add_clearsky_argument(ap)
    a = ap.parse_args(argv)
    if a.mean_of:
        res = mean_rows([json.loads(pathlib.Path(f).read_text())
                         for f in a.mean_of])
        txt = json.dumps(res, indent=1)
        if a.out:
            pathlib.Path(a.out).write_text(txt)
        else:
            print(txt)
        return
    if a.run is None:
        ap.error("RUN is required unless --mean-of is given")
    rb.set_clearsky_reference(a.clearsky_reference)
    cad = None
    if a.cadence_from:
        cad = measure_cadence(a.cadence_from[0], int(a.cadence_from[1]),
                              int(a.cadence_from[2]))
    mesh = None if a.no_checkpoint else load_mesh(a.mesh)
    res = score_member(a.run, a.ctl, tuple(a.window) if a.window else None,
                       cad, mesh, match_run_mode=not a.any_run_mode,
                       month=a.month, ckpt_day=a.checkpoint_day)
    txt = json.dumps(res, indent=1)
    if a.out:
        pathlib.Path(a.out).write_text(txt)
    else:
        print(txt)
    for c in res["caveats"]:
        print(f"CAVEAT: {c}", file=sys.stderr)


if __name__ == "__main__":
    main()
