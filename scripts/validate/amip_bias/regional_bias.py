#!/usr/bin/env python3
"""Regional bias decomposition vs CERES-EBAF + ERA5: right answer, right reason.

Splits the model-minus-CERES rsut / rlut (and rsutcs / CRE when the run
publishes clear-sky) into the regions where the known AMIP failure modes
live, so a global-mean fix that trades one region against another is VISIBLE
instead of silently compensating:

  ITCZ 10S-10N | trades 10-30 (each hemi) | Sc decks (Peru/Namibia/California
  boxes) | SH storm track 30-60S (Southern Ocean bias, Trenberth & Fasullo
  2010) | NH midlat 30-60N | poles 60-90 | five desert boxes (Sahara, Arabia,
  Kalahari, interior Australia, Gobi/Taklamakan), LAND cells only (the run's
  own sftlf > 50 %), for the land surface temperature bias (tas vs ERA5).

Method: model CMOR Amon months (calendar labels) vs the CERES-EBAF monthly
CLIMATOLOGY of the same calendar months (2000-2025 mean), CERES regridded to
the model's 5-deg lat-lon by area-weighted block averaging (coarsen 5x5 --
exact for 1-deg -> 5-deg). Epoch mismatch (run year 1923 vs CERES 2000s) is
the SAME approximation the global scorecard already makes; stated, not
hidden.

Clear-sky reference (``--clearsky-reference``, user decision 2026-10-29):
``total`` (default) scores rsutcs / rlutcs -- and so the CRE built from them
-- against CERES-EBAF's clear-sky TOTAL-REGION fluxes (toa_*_clr_t_mon,
derived by scripts/data/build_ceres_clearsky_total.py); ``cloudfree`` against
the pool's obs4MIPs files (toa_*_clr_c_mon, clear-sky for the cloud-free
areas only).

Usage: regional_bias.py [--clearsky-reference {total,cloudfree}] <run> ...
       regional_bias.py --ctl <ctl> <arm> [<arm> ...]   arm - ctl (regional)
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import xarray as xr

ROOT = os.environ.get(
    "LEGOESM_AMIP_RUNS", "/work/bd1083/b309178/diffESM/legoesm_pg/amip_runs")
CERES = "/work/bd1179/b309141/climateeval_input/observation_CERES-EBAF/mon"
ERA5 = "/work/bd1179/b309141/climateeval_input/reanalysis_ERA5/mon"
# Precipitation is scored against GPCP, not ERA5: ERA5's precipitation is a
# model product with its own tropical bias, and GPCP is the reference the
# sibling bias_maps.py already declares for pr.  Using two references for one
# variable across two tools in the same directory is how a "bias" becomes a
# comparison between two models.
GPCP = "/work/bd1179/b309141/climateeval_input/observation_GPCP/mon"
# Reference climatology period.  ERA5 monthly starts 1979-01; CERES-EBAF
# 2000-03.  Each reference is averaged over ITS OWN full record restricted to
# >=1979, and the model is compared to the SAME CALENDAR MONTHS it simulated.
REF_MIN_YEAR = 1979

# TOA fluxes: CERES only (ERA5 has no rsut/rlut here).  Cloud state: ERA5.
# Surface energy terms, staged under bb1596 from the Levante ERA5 pool (the shared
# input tree above is read-only and has none): monthly 1979-2025 at 1 deg,
# W m-2, hfss/hfls sign-flipped to CMOR positive-upward, ts = ERA5 skt [K].
ERA5_BB = "/work/bb1596/b309178/diffESM/obs/reanalysis_ERA5/mon"
_SOURCE = {"rsut": CERES, "rlut": CERES, "rsutcs": CERES, "rlutcs": CERES,
           "clt": ERA5, "lwp": ERA5, "clivi": ERA5, "prw": ERA5, "pr": GPCP,
           "tas": ERA5, "evspsbl": ERA5,
           "rsds": ERA5_BB, "rsus": ERA5_BB, "rlds": ERA5_BB, "rlus": ERA5_BB,
           "hfss": ERA5_BB, "hfls": ERA5_BB, "ts": ERA5_BB, "snw": ERA5_BB}

# Clear-sky TOA reference.  The pool's obs4MIPs rsutcs/rlutcs are EBAF's
# clear-sky for the CLOUD-FREE areas of each region (toa_*_clr_c_mon); the
# model's clear-sky removes clouds from every column, which EBAF's clear-sky
# TOTAL-REGION (toa_*_clr_t_mon) estimates.  Selected by CLEARSKY_REF (set
# from --clearsky-reference); _ref_clim routes the two variables here when no
# explicit ``src`` is given.  "total" files missing -> FATAL, never a fallback.
CERES_CLR_TOTAL = "/work/bb1596/b309178/diffESM/obs/CERES-EBAF-raw/derived"
CLEARSKY_VARS = ("rsutcs", "rlutcs")
CLEARSKY_REFS = {"total": (CERES_CLR_TOTAL, "total-region"),
                 "cloudfree": (CERES, "cloud-free")}
CLEARSKY_REF = "total"


def clearsky_label(ref=None):
    """The string every output carries, e.g. "clear-sky ref: total-region"."""
    return f"clear-sky ref: {CLEARSKY_REFS[ref or CLEARSKY_REF][1]}"


def set_clearsky_reference(ref):
    global CLEARSKY_REF
    if ref not in CLEARSKY_REFS:
        raise ValueError(f"unknown clear-sky reference {ref!r}; "
                         f"choose from {sorted(CLEARSKY_REFS)}")
    CLEARSKY_REF = ref


def add_clearsky_argument(ap):
    """The one --clearsky-reference switch, shared by every scoring CLI."""
    ap.add_argument("--clearsky-reference", choices=sorted(CLEARSKY_REFS),
                    default="total",
                    help="rsutcs/rlutcs (and CRE) reference: CERES-EBAF "
                         "clear-sky total-region (toa_*_clr_t_mon, default) "
                         "or the obs4MIPs cloud-free files (toa_*_clr_c_mon)")

# Display scale: the water fluxes are stored in kg m-2 s-1 on BOTH sides, so
# the difference is ~1e-5 and prints as 0.00 at two decimals.  Scale to mm/day
# for the table only -- the arithmetic stays in the stored unit.  Header
# carries the unit so a reader cannot mistake the column.
_DISPLAY = {"pr": (86400.0, "pr[mm/d]"), "evspsbl": (86400.0, "evap[mm/d]")}

REGIONS = {           # (lat_lo, lat_hi, lon_lo, lon_hi) lon in [0,360)
    "ITCZ 10S-10N":     (-10, 10, 0, 360),
    "trades 10-30N":    (10, 30, 0, 360),
    "trades 10-30S":    (-30, -10, 0, 360),
    "Sc Peru":          (-30, -10, 260, 290),
    "Sc Namibia":       (-25, -5, 350, 375),   # 10W-15E wraps: use 350-360+0-15
    "Sc California":    (15, 35, 220, 250),
    "SO stormtrack":    (-60, -30, 0, 360),
    "NH midlat":        (30, 60, 0, 360),
    "poles 60-90":      (None, None, 0, 360),  # handled specially (both caps)
    "Arctic 60-90N":    (60, 90, 0, 360),
    "Antarctic 60-90S": (-90, -60, 0, 360),
    # Desert boxes: land cells only (LAND_ONLY below), where the January
    # short_main run was 3-7 K too cold at 2 m (2026-10-21 probe).
    "Sahara 18-30N":    (18, 30, 345, 395),    # 15W-35E wraps
    "Arabia 18-30N":    (18, 30, 38, 56),
    "Kalahari":         (-28, -20, 15, 25),
    "Australia int":    (-30, -20, 118, 140),
    "Gobi/Taklamakan":  (38, 46, 80, 110),
    "GLOBAL":           (-90, 90, 0, 360),
}
# Regions averaged over LAND cells only (the run's fx sftlf > LAND_PCT): the
# desert boxes include coastal ocean, which would dilute a land bias.
LAND_ONLY = {"Sahara 18-30N", "Arabia 18-30N", "Kalahari", "Australia int",
             "Gobi/Taklamakan"}
LAND_PCT = 50.0
# The model-minus-obs variables, in table order (shared with ppe_score.py so
# the two instruments score the same list).
SCORED_VARS = ("rsut", "rlut", "rsutcs", "rlutcs",
               "clt", "lwp", "clivi", "prw", "pr", "evspsbl", "tas",
               "rsds", "rsus", "rlds", "rlus", "hfss", "hfls", "ts")


def _load_model(run, var):
    """The run's monthly CMOR file for ``var`` from whichever monthly table
    holds it (Amon; LImon for snw; SImon for siconc), newest file."""
    fs = []
    for tbl in ("Amon", "LImon", "SImon"):
        fs += sorted(glob.glob(
            f"{ROOT}/{run}/cmor/{tbl}/{var}_{tbl}_legoESM-1-0_amip_r1i1p1f1_g[nr]*.nc"))
    if not fs:
        return None
    try:
        d = xr.open_dataset(fs[-1], decode_times=False)
    except OSError:
        return None
    return to_scoring_grid(d, f"{run}/{var}")


# Every scorer (REGIONS boxes, the obs binning, the PPE mesh binning, the map
# grid checks) is written for the 5-degree CMOR grid (36 x 72, cell centres
# from -87.5 / 2.5).  A run that wrote a finer CMOR grid (--cmip-resolution-deg
# 2.5, 1.25, 0.625 ...) is brought onto it by the area-weighted bin average
# ``bin_to_model`` (a 5-degree cell is NaN unless every fine cell in it has a
# value); any other FINER grid is refused.  Coarser grids pass unchanged, as
# before this check existed.  The binned dataset says so in its
# ``scoring_regrid`` attribute.
SCORING_NLAT, SCORING_NLON = 36, 72


def scoring_axes():
    """Cell centres of the 5-degree scoring grid (rows S->N, lon from 0)."""
    return (-90.0 + 5.0 * (np.arange(SCORING_NLAT) + 0.5),
            5.0 * (np.arange(SCORING_NLON) + 0.5))


def to_scoring_grid(d, label="dataset"):
    """``d`` on the 5-degree scoring grid: unchanged when already on it,
    area-weighted bin average when its grid is an integer refinement of it,
    unchanged when coarser, FATAL for any other finer grid.  Variables with a lat or lon dimension that is not their
    trailing (lat, lon) pair (cell bounds) are dropped."""
    lat, lon = np.asarray(d["lat"], float), np.asarray(d["lon"], float) % 360.0
    mlat, mlon = scoring_axes()
    if lat.size == SCORING_NLAT and lon.size == SCORING_NLON:
        if not (np.allclose(lat, mlat) and np.allclose(lon, mlon)):
            raise SystemExit(f"FATAL: {label}: 36x72 grid is not the 5-degree "
                             "scoring grid (cell centres -87.5 / 2.5)")
        return d
    if lat.size <= SCORING_NLAT and lon.size <= SCORING_NLON:
        return d      # coarser grid: scored as before (no refinement to bin)
    fy, fx = lat.size // SCORING_NLAT, lon.size // SCORING_NLON
    ok = (fy > 1 and fx > 1 and lat.size == fy * SCORING_NLAT
          and lon.size == fx * SCORING_NLON
          and np.allclose(lat, -90.0 + (5.0 / fy) * (np.arange(lat.size) + 0.5))
          and np.allclose(np.sort(lon), (5.0 / fx) * (np.arange(lon.size) + 0.5)))
    if not ok:
        raise SystemExit(f"FATAL: {label}: CMOR grid {lat.size}x{lon.size} is "
                         "neither the 5-degree scoring grid nor an integer "
                         "refinement of it -- refusing to score it")
    out = {}
    for name, v in d.data_vars.items():
        if v.dims[-2:] != ("lat", "lon"):
            if "lat" in v.dims or "lon" in v.dims:
                continue
            out[name] = v
            continue
        a = np.asarray(v, dtype=np.float64)
        lead = a.shape[:-2]
        flat = a.reshape((-1,) + a.shape[-2:])
        b = np.stack([bin_to_model(x, lat, lon, mlat, mlon, label=label,
                                   allow_gaps=True) for x in flat])
        out[name] = xr.DataArray(b.reshape(lead + b.shape[-2:]), dims=v.dims,
                                 attrs=v.attrs)
    coords = {k: c for k, c in d.coords.items() if k not in ("lat", "lon")
              and "lat" not in c.dims and "lon" not in c.dims}
    coords.update(lat=mlat, lon=mlon)
    res = xr.Dataset(out, coords=coords, attrs=dict(d.attrs))
    res.attrs["scoring_regrid"] = (f"area-weighted bin {180.0 / lat.size:g} deg "
                                   "-> 5 deg")
    return res


def _land_mask(run, lat, lon):
    """Boolean (lat, lon) mask of LAND cells (fx sftlf > LAND_PCT) on the run's
    own CMOR grid, or None when the run published no sftlf.  Refuses a mask
    whose grid differs from the field it will be applied to."""
    fs = sorted(glob.glob(f"{ROOT}/{run}/cmor/fx/sftlf_fx_*.nc"))
    if not fs:
        return None
    d = to_scoring_grid(xr.open_dataset(fs[-1]), f"{run}/sftlf")
    if not (np.allclose(np.asarray(d.lat), lat)
            and np.allclose(np.asarray(d.lon), lon)):
        raise SystemExit(f"FATAL: {run} sftlf grid differs from its Amon grid")
    return np.asarray(d["sftlf"]) > LAND_PCT


def _region_valid(name, land):
    """The ``valid`` mask for a region: land cells for LAND_ONLY regions
    (refusing to score them without a mask), None otherwise."""
    if name not in LAND_ONLY:
        return None
    if land is None:
        raise SystemExit(f"FATAL: region {name!r} is land-only but the run "
                         "published no fx sftlf")
    return land


def _month_labels(d):
    """Calendar month numbers from the file's OWN time units.

    The run's start year is read from the ``days since YYYY-01-01`` attribute,
    never assumed: wave-1/floor arms run 1923 while the 1979-epoch reference
    run does not, and a hardcoded epoch would silently mis-label every month.
    """
    days = np.asarray(d["time"])
    out = []
    for t in days:
        doy = t % 365.0
        m = int(np.searchsorted(np.cumsum(
            [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]), doy, side="right"))
        out.append(m + 1)
    return out


def bin_to_model(arr, rlat, rlon, mlat, mlon, label="reference",
                 allow_gaps=False):
    """Area-weighted BIN average of a (lat, lon) field onto the model grid.

    ``np.bincount`` over cos-lat weights, not ``coarsen``: CERES is 180x360 and
    ERA5 native6 is 721x1440, and only the former is an integer multiple of the
    model 36x72.  Binning is exact for both and stays conservative on the
    pole-inclusive ERA5 latitude axis.  Public so the 3-D profile probe uses
    THIS reduction rather than a second copy that could drift from it.

    A reference that does not cover every model cell is FATAL by default: a
    partially covered field averaged with ``nanmean`` produced a confidently
    wrong number once already.  ``allow_gaps=True`` is the explicit opt-in for
    a caller that will handle the holes itself, and it is STRICTER than the
    default about what counts as covered: a model cell is NaN unless EVERY
    native reference cell binned into it carried data.  An empty-cell test
    alone would pass a cell at the retrieval terminator that received one
    valid sample out of twenty-five, and that half-sampled cell would then sit
    inside a band the caller calls "fully covered".  The caller is responsible
    for restricting the comparison to the surviving domain and SAYING which
    domain it used.  Only the roughness band in ``scorecard.py`` opts in.
    """
    dlat = float(mlat[1] - mlat[0])
    dlon = float(mlon[1] - mlon[0])
    iy = np.clip(((rlat - (mlat[0] - dlat / 2)) // dlat).astype(int),
                 0, mlat.size - 1)
    ix = np.clip(((rlon - (mlon[0] - dlon / 2)) % 360.0 // dlon).astype(int),
                 0, mlon.size - 1)
    w1 = np.cos(np.deg2rad(rlat))
    w2 = np.broadcast_to(w1[:, None], arr.shape)
    flat = iy[:, None] * mlon.size + ix[None, :]
    n = mlat.size * mlon.size
    good = np.isfinite(arr)
    num = np.bincount(flat[good], weights=(arr * w2)[good], minlength=n)
    den = np.bincount(flat[good], weights=w2[good], minlength=n)
    if allow_gaps:
        # PARTIAL counts as missing, not just empty, and the test cannot be
        # gated on some OTHER cell being empty: a cell straddling the
        # retrieval terminator can be the only defective one on the grid.
        # den_all is the weight the cell would carry were every native sample
        # valid; a cell no native sample reaches at all has den_all == 0.
        den_all = np.bincount(flat.ravel(), weights=w2.ravel(), minlength=n)
        incomplete = (den < den_all * (1.0 - 1e-9)) | (den_all <= 0)
        if not incomplete.any():
            return (num / den).reshape(mlat.size, mlon.size)
        out = np.divide(num, den, out=np.full_like(num, np.nan),
                        where=~incomplete)
        return out.reshape(mlat.size, mlon.size)
    if (den <= 0).any():
        raise SystemExit(f"FATAL: {label} left {int((den <= 0).sum())} model "
                         "cells with no reference data -- never nanmean past this")
    return (num / den).reshape(mlat.size, mlon.size)


def _ref_clim(var, months, mlat, mlon, src=None, allow_gaps=False,
              pattern=None):
    """Reference monthly climatology BINNED onto the model grid, >=REF_MIN_YEAR.

    ``src`` overrides the default dataset directory for ``var`` (``_SOURCE``),
    so a caller can score the SAME variable against a different observational
    dataset -- e.g. ESACCI-CLOUD rather than ERA5 for ``clt`` -- without a
    second copy of this loader.  ``pattern`` (a glob under ``src``) replaces
    the default ``<var>/*.nc`` layout, for datasets stored flat (obs4MIPs).
    """
    routed = var in CLEARSKY_VARS and src is None
    if routed:
        src = CLEARSKY_REFS[CLEARSKY_REF][0]
    src = _SOURCE.get(var) if src is None else src
    if src is None:
        return None
    fs = sorted(glob.glob(f"{src}/{pattern or var + '/*.nc'}"))
    if not fs and routed and CLEARSKY_REF == "total":
        raise SystemExit(
            f"FATAL: {clearsky_label()} selected but no {var} files under "
            f"{src}/{var}/ -- build them with "
            "scripts/data/build_ceres_clearsky_total.py, or pass "
            "--clearsky-reference cloudfree explicitly")
    if not fs:
        return None
    # combine_by_coords over eagerly opened files, not open_mfdataset: the
    # latter needs dask, which the run environment does not ship.
    d = xr.combine_by_coords([xr.open_dataset(f) for f in fs],
                             combine_attrs="drop") \
        if len(fs) > 1 else xr.open_dataset(fs[0])
    if var not in d:
        return None
    v = d[var].sel(time=slice(f"{REF_MIN_YEAR}-01-01", None))
    if v.time.size == 0:
        return None
    # HONOUR valid_min / valid_max BEFORE averaging.  GPCP stores its
    # missing-data flag as 9.97e36 with no _FillValue attribute, so xarray
    # leaves it in place and it passes every isfinite check -- a plausible
    # number of the right dtype is more dangerous than a NaN, and averaged in
    # it produced a zonal-mean precipitation of 4e34 mm/day.
    lo, hi = v.attrs.get("valid_min"), v.attrs.get("valid_max")
    if lo is not None or hi is not None:
        v = v.where((v >= (lo if lo is not None else -np.inf))
                    & (v <= (hi if hi is not None else np.inf)))
    clim = v.groupby("time.month").mean("time").sel(month=months).mean("month")
    clim = clim.load()

    rlat = np.asarray(clim["lat"], dtype=np.float64)
    rlon = np.asarray(clim["lon"], dtype=np.float64) % 360.0
    arr = np.asarray(clim, dtype=np.float64)
    if arr.shape != (rlat.size, rlon.size):          # (lon, lat) ordering
        arr = arr.T
    assert arr.shape == (rlat.size, rlon.size), f"{var}: unexpected ref shape"

    return bin_to_model(arr, rlat, rlon, mlat, mlon, label=var,
                        allow_gaps=allow_gaps)


def region_mean(field, lat, lon, box, valid=None):
    """cos-lat area mean of ``field`` over ``box``.

    ``valid`` is an optional boolean mask of cells to KEEP.  Cells outside it
    are dropped from the weights, which is not the same as ``np.nanmean``: the
    weight normalisation is recomputed, and an EMPTY region raises instead of
    returning a silent NaN.  Used by the profile probe to exclude pressure
    levels that lie below the terrain, where CMOR publishes a clamped copy of
    the lowest model level rather than a measurement.
    """
    la0, la1, lo0, lo1 = box
    latg, long_ = np.meshgrid(lat, lon, indexing="ij")
    w = np.cos(np.deg2rad(latg))
    if la0 is None:                                        # both polar caps
        m = np.abs(latg) >= 60.0
    else:
        m = (latg >= la0) & (latg <= la1)
        if lo1 > 360:                                      # wrapping box
            m &= (long_ >= lo0) | (long_ <= lo1 - 360)
        elif (lo0, lo1) != (0, 360):
            m &= (long_ >= lo0) & (long_ <= lo1)
    if valid is not None:
        m = m & valid
    wm = np.where(m, w, 0.0)
    total = wm.sum()
    if total <= 0:
        raise SystemExit("FATAL: region has no valid cells -- refusing to "
                         "return a mean of nothing")
    return float((np.where(m, field, 0.0) * wm).sum() / total)


def _region_mean(field, lat, lon, box, valid=None):
    return region_mean(field, lat, lon, box, valid=valid)


def main(runs, ctl=None):
    ctl_fields = {}
    if ctl is not None:
        for var in ("rsut", "rlut", "rsutcs", "rsdt", "clt", "prw", "hfls",
                    "pr", "evspsbl"):
            md = _load_model(ctl, var)
            if md is not None:
                ctl_fields[var] = (np.asarray(md[var]).mean(axis=0),
                                   np.asarray(md.lat), np.asarray(md.lon))
    for run in runs:
        if ctl is not None:
            print(f"\n=== {run} - {ctl} (regional deltas) ===")
            rows = {}
            land = None
            for var, (cv, lat, lon) in ctl_fields.items():
                md = _load_model(run, var)
                if md is None:
                    continue
                if land is None:
                    land = _land_mask(run, lat, lon)
                mv = np.asarray(md[var]).mean(axis=0)
                rows[var] = {name: _region_mean(mv - cv, lat, lon, box,
                                                _region_valid(name, land))
                             for name, box in REGIONS.items()}
            # TOA imbalance = rsdt - rsut - rlut, the quantity an energy-budget
            # knob is judged on.  Reported NEXT TO its components, never alone:
            # a change that improves the imbalance by making the shortwave and
            # longwave errors cancel is not a fix, and only the components show
            # that.
            if {"rsut", "rlut"} <= set(rows):
                rows["dTOA"] = {
                    r: rows.get("rsdt", {}).get(r, 0.0)
                       - rows["rsut"][r] - rows["rlut"][r]
                    for r in REGIONS}
            hdr = list(rows.keys())
            print(f"{'region':<16}" + "".join(f"{h:>10}" for h in hdr))
            for r in REGIONS:
                print(f"{r:<16}" + "".join(f"{rows[h][r]:10.2f}" for h in hdr))
            print("dTOA = d_rsdt - d_rsut - d_rlut (positive = the arm gains "
                  "energy relative to the control).")
            continue
        print(f"\n=== {run} (model - CERES-EBAF climatology, matched months; "
              f"{clearsky_label()}) ===")
        rows = {}
        land = None
        for var in SCORED_VARS:
            md = _load_model(run, var)
            if md is None and var == "lwp":
                # The runs publish clwvi (TOTAL condensed water path) and
                # clivi, not lwp.  Liquid is their difference, and the row was
                # silently absent from every scorecard until now -- which is
                # how a precipitation-efficiency question went unanswerable.
                tot, ice = _load_model(run, "clwvi"), _load_model(run, "clivi")
                if tot is None or ice is None:
                    continue
                md = tot.assign(lwp=tot["clwvi"] - ice["clivi"])
            if md is None:
                continue
            months = _month_labels(md)
            lat, lon = np.asarray(md.lat), np.asarray(md.lon)
            ob = _ref_clim(var, months, lat, lon)
            if ob is None:
                continue
            if land is None:
                land = _land_mask(run, lat, lon)
            mv = np.asarray(md[var]).mean(axis=0)
            ov = ob
            rows[var] = {name: _region_mean(mv - ov, lat, lon, box,
                                            _region_valid(name, land))
                         for name, box in REGIONS.items()}
        if not rows:
            print("  no scorable variables")
            continue
        hdr = list(rows.keys())
        if "rsut" in rows and "rsutcs" in rows:
            rows["CRE_sw_bias"] = {r: rows["rsut"][r] - rows["rsutcs"][r]
                                   for r in REGIONS}
            hdr.append("CRE_sw_bias")
        if "rlut" in rows and "rlutcs" in rows:
            rows["CRE_lw_bias"] = {r: rows["rlutcs"][r] - rows["rlut"][r]
                                   for r in REGIONS}
            hdr.append("CRE_lw_bias")
        print(f"{'region':<16}"
              + "".join(f"{_DISPLAY.get(h, (1.0, h))[1]:>13}" for h in hdr))
        for r in REGIONS:
            print(f"{r:<16}" + "".join(
                f"{rows[h][r] * _DISPLAY.get(h, (1.0, h))[0]:13.2f}"
                for h in hdr))
        print(f"rsutcs, rlutcs and both CRE columns: {clearsky_label()}.  "
              "CRE_sw_bias = bias of (rsut - rsutcs); CRE_lw_bias = bias of "
              "(rlutcs - rlut).")


def cli(argv=None):
    ap = argparse.ArgumentParser(usage=__doc__.rsplit("Usage: ", 1)[1])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ctl", default=None)
    add_clearsky_argument(ap)
    a = ap.parse_args(argv)
    set_clearsky_reference(a.clearsky_reference)
    main(a.runs, ctl=a.ctl)


if __name__ == "__main__":
    cli()
