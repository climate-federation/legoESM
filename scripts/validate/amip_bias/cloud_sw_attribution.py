#!/usr/bin/env python3
"""Regional shortwave cloud-effect error split into COVER and BRIGHTNESS (#2202).

Per region and calendar month, with ``f`` the total cloud cover (fraction) and
``CRE = rsut - rsutcs`` the shortwave reflected by cloud [W m-2; the sign the
regional scorer's ``CRE_sw_bias`` and #2202 use, so a NEGATIVE error = too
little reflection], the model-minus-observed error splits EXACTLY into

    dCRE = (f_m - f_o) * CRE_o / f_o   +   f_m * (CRE_m / f_m - CRE_o / f_o)
              COVER term                       BRIGHTNESS term

COVER is the error the cover difference alone buys at the observed effect per
unit cover; BRIGHTNESS is the error of the effect per unit cover (in-cloud
water, droplet size, vertical placement, and the clear-sky albedo the cloud
masks), times the model's own cover.  Region means are taken first (cos-lat,
``regional_bias.region_mean``), then the split; the two terms sum to dCRE to
round-off by construction, and the probe asserts it.  This OBS gauge and
the symmetric one (both terms at the model/obs mean) differ by the
interaction ``df * de``; both are reported, so a gauge choice cannot pose as
a mechanism.  Over the deserts the brightness term also carries the
clear-sky albedo the cloud masks; the clear-sky error is reported alongside.

CRE comes from CERES-EBAF; cover from ERA5 (the regional scorer's default) AND
ESACCI-CLOUD, because the cover term is only as good as its cover reference.
Alongside: liquid water path (model ``clwvi - clivi``) vs ERA5, ESACCI and,
ocean cells only, MAC-LWP; ice path vs ERA5 / ESACCI; and region-mean profiles
of layer cloud fraction and RH vs ERA5 1979 (the run's own year), levels below
the model's surface pressure dropped on both sides.

Epochs, stated: CERES 2000-2025, ESACCI 1982-2016, MAC-LWP 1988-2016 and ERA5
1979-2026 calendar-month climatologies against a 1979 model month; ERA5
profiles are 1979 monthly means.  ERA5 cloud fields are a reanalysis model's,
not observations.  Model cover is not passed through a satellite simulator.

Usage: cloud_sw_attribution.py <run> [<run> ...] --out <json>
       (runs resolved under $LEGOESM_AMIP_RUNS, as in regional_bias.py)
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import pathlib
import re
import subprocess

import numpy as np
import xarray as xr

_DIR = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rb", _DIR / "regional_bias.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

ESACCI = "/work/bd1179/b309141/climateeval_input/observation_ESACCI-CLOUD/mon"
MACLWP = "/work/bb1596/b309178/diffESM/obs/obs4MIPs/MAC-LWP"
ERA5_1979 = "/work/bb1596/b309178/diffESM/obs/era5_1979"
REGIONS = ("Sc Peru", "Sc Namibia", "Sc California",
           "Sahara 18-30N", "Arabia 18-30N")
MONTHS = (1, 7)


def split(cre_m, cre_o, f_m, f_o):
    """Exact cover / brightness split of ``cre_m - cre_o`` (region means).

    Two exact gauges, both returned because they differ by the interaction
    term ``df * de`` (e = CRE / f, reflection per unit cover):
    OBS gauge  -- cover at the observed e, brightness at the model cover;
    SYM gauge  -- both at the mean of model and observed (Shapley split).
    Returns (cover_obs, bright_obs, cover_sym, bright_sym)."""
    e_m, e_o = cre_m / f_m, cre_o / f_o
    cover, bright = (f_m - f_o) * e_o, f_m * (e_m - e_o)
    cover_s = (f_m - f_o) * 0.5 * (e_m + e_o)
    bright_s = 0.5 * (f_m + f_o) * (e_m - e_o)
    total = cre_m - cre_o
    for c, b in ((cover, bright), (cover_s, bright_s)):
        assert abs(c + b - total) <= 1e-9 * max(1.0, abs(total))
    return cover, bright, cover_s, bright_s


def _has_cells(lat, lon, box, valid):
    """True when ``valid`` keeps at least one cell of ``box`` (the empty-region
    refusal of ``regional_bias.region_mean`` is the test, so the box rule is
    not copied)."""
    try:
        rb.region_mean(np.ones((lat.size, lon.size)), lat, lon, box, valid)
    except SystemExit:
        return False
    return True


def _model_month(run, var, month):
    d = rb._load_model(run, var)
    if d is None:
        raise SystemExit(f"FATAL: {run} publishes no {var}")
    units = str(d["time"].attrs.get("units", ""))
    if re.fullmatch(r"days since \d{4}-01-01( 00:00(:00)?)?", units) is None:
        raise SystemExit(f"FATAL: {run} {var} time units {units!r}: month "
                         "labels need 'days since YYYY-01-01'")
    cal = str(d["time"].attrs.get("calendar", ""))
    if cal not in ("noleap", "365_day"):
        raise SystemExit(f"FATAL: {run} {var} calendar {cal!r}: month labels "
                         "assume a 365-day calendar")
    t = np.asarray(d["time"])
    if not ((t >= 0.0) & (t < 365.0)).all():
        raise SystemExit(f"FATAL: {run} {var} spans more than the year in its "
                         "time units; the probe scores one year")
    labels = rb._month_labels(d)
    if labels.count(month) != 1:
        raise SystemExit(f"FATAL: {run} {var} has {labels.count(month)} "
                         f"months labelled {month}")
    return d, np.asarray(d[var].isel(time=labels.index(month)), np.float64)


def _ref(var, month, lat, lon, src=None):
    # allow_gaps everywhere: a model cell is NaN unless every native sample
    # (after the strict time mean) is valid, and a NaN inside a scored region
    # is fatal in analyse -- so no hole is averaged away in time OR space.
    out = rb._ref_clim(var, [month], lat, lon, src=src, allow_gaps=True,
                       strict_time=True)
    if out is None:
        raise SystemExit(f"FATAL: no reference for {var} (src={src})")
    return out


def year_clim(acc):
    """Per-cell mean over years of a stack of yearly fields.

    MAC-LWP's holes move from year to year (a plain mean over 29 years leaves
    ~0 finite cells), so a cell's climatology is the mean over the years that
    have data there, and NaN unless at least half the years do."""
    acc = np.asarray(acc, np.float64)
    n_ok = np.isfinite(acc).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(acc, axis=0) / n_ok
    return np.where(n_ok >= 0.5 * acc.shape[0], mean, np.nan)


def _maclwp(month, lat, lon):
    """MAC-LWP cloud LWP climatology [kg m-2] for ``month``; NaN off-ocean."""
    acc = []
    for f in sorted(glob.glob(f"{MACLWP}/maclwp_cloudlwpave_*_v1.nc4")):
        d = xr.open_dataset(f, decode_times=False)
        fld = np.asarray(d["cloudlwp"].isel(time=month - 1), np.float64)
        # A year whose month is ENTIRELY missing (Jan 1988: the record starts
        # later) is skipped; any partial hole stays NaN in the mean below.
        if np.isfinite(fld).any():
            acc.append(fld)
        rlat, rlon = np.asarray(d.lat, np.float64), np.asarray(d.lon) % 360.0
    if not acc:
        raise SystemExit("FATAL: no MAC-LWP files")
    clim = year_clim(acc) / 1000.0           # g m-2 -> kg m-2; negatives kept
    return rb.bin_to_model(clim, rlat, rlon, lat, lon, label="MAC-LWP",
                           allow_gaps=True)


def _era5_profile(var, name, month, plev, lat, lon):
    d = xr.open_dataset(f"{ERA5_1979}/{name}_mon_1979.nc")
    v = d[var].isel(time=month - 1)
    rlat = np.asarray(d.lat, np.float64)
    rlon = np.asarray(d.lon, np.float64) % 360.0
    out = []
    for p in plev:
        sel = v.sel(plev=p, method="nearest")
        if abs(float(sel.plev) - p) > 1.0:
            raise SystemExit(f"FATAL: ERA5 {var} has no {p} Pa level")
        out.append(rb.bin_to_model(np.asarray(sel, np.float64), rlat, rlon,
                                   lat, lon, label=f"ERA5 {var}",
                                   allow_gaps=True))
    return np.array(out)


def analyse(run, month):
    d, rsut = _model_month(run, "rsut", month)
    lat, lon = np.asarray(d.lat, np.float64), np.asarray(d.lon) % 360.0
    units = str(d["time"].attrs["units"])

    def load(var):
        # Every field must sit on rsut's grid, time axis and (3-D) cl's levels.
        dv, x = _model_month(run, var, month)
        if not (np.array_equal(np.asarray(dv.lat), np.asarray(d.lat))
                and np.array_equal(np.asarray(dv.lon), np.asarray(d.lon))
                and np.array_equal(np.asarray(dv.time), np.asarray(d.time))
                and str(dv["time"].attrs.get("units")) == units):
            raise SystemExit(f"FATAL: {run} {var} grid/time differs from rsut")
        return dv, x

    _, rsutcs = load("rsutcs")
    _, clt = load("clt")
    _, clwvi = load("clwvi")
    _, clivi = load("clivi")
    dc, cl = load("cl")
    dh, hur = load("hur")
    _, ps = load("ps")
    plev = np.asarray(dc.plev, np.float64)
    if not np.array_equal(plev, np.asarray(dh.plev, np.float64)):
        raise SystemExit(f"FATAL: {run} cl and hur levels differ")
    land = rb._land_mask(run, lat, lon)

    obs = {
        "rsut": _ref("rsut", month, lat, lon),
        "rsutcs": _ref("rsutcs", month, lat, lon),
        "clt_era5": _ref("clt", month, lat, lon),
        "clt_esacci": _ref("clt", month, lat, lon, src=ESACCI),
        "lwp_era5": _ref("lwp", month, lat, lon),
        "lwp_esacci": _ref("lwp", month, lat, lon, src=ESACCI),
        "clivi_era5": _ref("clivi", month, lat, lon),
        "clivi_esacci": _ref("clivi", month, lat, lon, src=ESACCI),
        "lwp_mac": _maclwp(month, lat, lon),
    }
    cc_e = _era5_profile("CC", "cc", month, plev[plev >= 10000], lat, lon)
    rh_e = _era5_profile("R", "hur", month, plev[plev >= 10000], lat, lon)
    keep = plev >= 10000

    res = {}
    for reg in REGIONS:
        box = rb.REGIONS[reg]
        valid = rb._region_valid(reg, land)

        print(f"[{run} month {month}] {reg}", flush=True)
        for key, fld in obs.items():                  # name any in-region hole
            if key != "lwp_mac" and not np.isfinite(
                    rb.region_mean(fld, lat, lon, box, valid)):
                raise SystemExit(f"FATAL: {reg} month {month}: reference "
                                 f"{key} has a gap inside the region")

        def m(x, v=valid):
            # Water-path references are binned with allow_gaps (polar-night
            # holes); a hole INSIDE a scored region is fatal, never averaged.
            out = rb.region_mean(x, lat, lon, box, v)
            if not np.isfinite(out):
                raise SystemExit(f"FATAL: {reg}: reference gap inside region")
            return out

        cre_m, cre_o = m(rsut - rsutcs), m(obs["rsut"] - obs["rsutcs"])
        row = {"cre_m": cre_m, "cre_o": cre_o, "d_cre": cre_m - cre_o,
               "d_rsutcs": m(rsutcs - obs["rsutcs"]),
               "f_m": m(clt) / 100.0}
        for ref in ("era5", "esacci"):
            f_o = m(obs[f"clt_{ref}"]) / 100.0
            row[f"f_{ref}"] = f_o
            (row[f"cover_{ref}"], row[f"bright_{ref}"], row[f"cover_sym_{ref}"],
             row[f"bright_sym_{ref}"]) = split(cre_m, cre_o, row["f_m"], f_o)
        row["lwp_m"] = m(clwvi - clivi)
        row["lwp_era5"], row["lwp_esacci"] = m(obs["lwp_era5"]), m(obs["lwp_esacci"])
        row["iwp_m"] = m(clivi)
        row["iwp_era5"], row["iwp_esacci"] = m(obs["clivi_era5"]), m(obs["clivi_esacci"])
        # MAC-LWP: ocean cells fully covered by MAC only (Sc boxes); same
        # cells for the model number it is compared with.
        ocean = np.isfinite(obs["lwp_mac"]) & ~land
        if reg.startswith("Sc"):
            row["lwp_mac"] = m(obs["lwp_mac"], ocean)
            row["lwp_m_ocean"] = m(clwvi - clivi, ocean)
        # Profiles: drop levels below the model surface on both sides.
        prof = {"plev_hPa": (plev[keep] / 100.0).tolist()}
        for key, mod, ref in (("cl", cl[keep], cc_e * 100.0),
                              ("hur", hur[keep], rh_e)):
            pm, po = [], []
            for k, p in enumerate(plev[keep]):
                above = ps > p if valid is None else (ps > p) & valid
                if not _has_cells(lat, lon, box, above):  # below ground
                    pm.append(None)
                    po.append(None)
                    continue
                pm.append(m(mod[k], above))   # any other failure is fatal
                po.append(m(ref[k], above))
            prof[f"{key}_m"], prof[f"{key}_era5"] = pm, po
        row["profile"] = prof
        res[reg] = row
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        sha = subprocess.run(["git", "-C", str(_DIR), "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        sha = ""
    out = {"root": rb.ROOT, "runs": a.runs, "months": list(MONTHS),
           "probe_git_sha": sha, "time_units": {}, "data": {},
           "policies": {
               "cover_refs": "ERA5 and ESACCI side by side, no primary",
               "gauges": "obs and symmetric, both reported",
               "ref_time_gaps": "all-missing months dropped; cell NaN unless >= half the years have data",
               "ref_space_gaps": "all refs allow_gaps; NaN in region fatal",
               "ref_dirs": {"CERES": rb.CERES, "ERA5": rb.ERA5,
                            "ESACCI": ESACCI, "MAC-LWP": MACLWP,
                            "ERA5_1979_profiles": ERA5_1979},
               "mac": "mean over years with data, NaN if < half the years"}}
    for run in a.runs:
        for mon in MONTHS:
            r = analyse(run, mon)
            out["data"][f"{run}|{mon}"] = r
            out["time_units"][run] = str(
                rb._load_model(run, "rsut")["time"].attrs["units"])
            print(f"\n=== {run} month {mon}: SW CRE model - CERES [W m-2] ===")
            print(f"{'region':<15}{'dCRE':>7}{'dclr':>7}{'f_m':>6}{'f_E5':>6}"
                  f"{'f_CCI':>6}{'cov_E5':>8}{'bri_E5':>8}{'cov_CCI':>8}"
                  f"{'bri_CCI':>8}{'LWP_m':>7}{'E5':>6}{'CCI':>6}"
                  f"{'LWPocn':>7}{'MAC':>6}"
                  f"{'IWP_m':>7}{'E5':>6}{'CCI':>6}")
            for reg, w in r.items():
                mac = w.get("lwp_mac", np.nan) * 1e3
                mocn = w.get("lwp_m_ocean", np.nan) * 1e3
                print(f"{reg:<15}{w['d_cre']:7.1f}{w['d_rsutcs']:7.1f}"
                      f"{w['f_m']:6.2f}{w['f_era5']:6.2f}{w['f_esacci']:6.2f}"
                      f"{w['cover_era5']:8.1f}{w['bright_era5']:8.1f}"
                      f"{w['cover_esacci']:8.1f}{w['bright_esacci']:8.1f}"
                      f"{w['lwp_m']*1e3:7.0f}{w['lwp_era5']*1e3:6.0f}"
                      f"{w['lwp_esacci']*1e3:6.0f}{mocn:7.0f}{mac:6.0f}"
                      f"{w['iwp_m']*1e3:7.0f}{w['iwp_era5']*1e3:6.0f}"
                      f"{w['iwp_esacci']*1e3:6.0f}")
    print("\nwater paths in g m-2; cov/bri = cover / brightness terms, "
          "summing to dCRE.")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
