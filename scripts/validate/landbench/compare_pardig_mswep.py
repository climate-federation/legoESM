"""PARDIG-LR vs MSWEP daily precipitation, land only, at 0.25 deg (LandBench forcing check).

Decides whether the ERA5 precipitation bias-correction reference may move from MSWEP to PARDIG:
mechanical check |relative bias of annual total| <= TOL in every class (no verdict beyond that).

Protocol: every STEP-th day from START to END (same days for both products), both products
conservatively regridded 0.1 -> 0.25 deg onto the ERA5-Land grid (reusing
legoesm.grids.regridding), land = finite ERA5-Land t2m.  Daily totals are 00-24 UTC:
  PARDIG: sum over the 96 instantaneous 15-min rates [m/h] at 00:00..23:45 * 0.25 h * 1000 -> mm
  MSWEP : daily file (mm/s, label = date) * 86400 -> mm   (00-24 UTC is MSWEP's documented
          convention; checked only indirectly by the day-lag control)
Controls run and are printed BEFORE results; a failed control aborts without a results table.
NaN / missing frames are fatal. Run via scripts/cluster/landbench/compare_pardig_mswep.sbatch.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
import threading

os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as np

PARDIG_URL = "https://storage.googleapis.com/pardig_1/LR/zarr/1999_to_2023/predictions.zarr"
MSWEP_GLOB = "/burg-archive/glab/projects/ET_proj/MSWEP/{y}/{d}.nc"
ERA5LAND_GLOB = "/burg-archive/glab/users/rg3390/data/ERA5/era5land_annual_cycle/era5land_daily_*.nc"
SSO_FILE = "/burg-archive/glab/users/pg2328/data/era5_sso/era5_sso_raw_0p25.nc"
CACHE_VERSION = "v1"
STEP_H = 0.25                 # PARDIG time step [h]
STEPS_PER_DAY = 96
DAYS_PER_YEAR = 365.25        # annual total = mean sampled daily total * this (same for both products)
OROG_M = 1500.0
CLASSES = ("gauge_dense", "mountains", "high_lat", "tropics", "rest")


# ---------------------------------------------------------------- pure helpers
def rate_to_mm(rate_m_per_h, step_h=STEP_H):
    """Sum of rates [m/h] over the leading axis * step_h * 1000 -> mm (partial day allowed)."""
    r = np.asarray(rate_m_per_h, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("non-finite PARDIG rate (missing frame)")
    return r.sum(axis=0) * step_h * 1000.0


def daily_total_mm(rate_m_per_h):
    if np.shape(rate_m_per_h)[0] != STEPS_PER_DAY:
        raise ValueError(f"need {STEPS_PER_DAY} steps, got {np.shape(rate_m_per_h)[0]}")
    return rate_to_mm(rate_m_per_h)


def sample_days(start, end, step):
    d0 = datetime.date.fromisoformat(start); d1 = datetime.date.fromisoformat(end)
    n = (d1 - d0).days // step + 1
    return [(d0 + datetime.timedelta(days=step * i)).isoformat() for i in range(n)]


def days_hash(days):
    return hashlib.sha256("\n".join(days).encode()).hexdigest()


def class_masks(lat, lon, orog_m, land):
    """Boolean (nlat, nlon) masks per class, land only. lon in [-180, 180]."""
    la = np.asarray(lat)[:, None] * np.ones((1, len(lon))); lo = np.ones((len(lat), 1)) * np.asarray(lon)[None, :]
    conus = (la >= 24) & (la <= 50) & (lo >= -125) & (lo <= -66)
    europe = (la >= 35) & (la <= 72) & (lo >= -11) & (lo <= 40)
    c = {"gauge_dense": conus | europe, "mountains": np.asarray(orog_m) > OROG_M,
         "high_lat": la > 55, "tropics": np.abs(la) < 23}
    c["rest"] = ~(c["gauge_dense"] | c["mountains"] | c["high_lat"] | c["tropics"])
    return {k: v & land for k, v in c.items()}


def class_stats(ref, test, mask, lat):
    """ref/test: (days, nlat, nlon) daily totals [mm]. cos(lat)-weighted class means."""
    n = int(mask.sum())
    if n == 0:
        raise ValueError("empty class")
    a = ref[:, mask]; b = test[:, mask]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite daily total in class")
    w = np.cos(np.deg2rad(np.asarray(lat)))[:, None] * np.ones((1, mask.shape[1]))
    w = w[mask]; w = w / w.sum()
    sa = a @ w; sb = b @ w                       # area-mean daily series (days,)
    ref_yr = float(sa.mean() * DAYS_PER_YEAR); test_yr = float(sb.mean() * DAYS_PER_YEAR)
    r = float(np.corrcoef(sa, sb)[0, 1]) if sa.size > 1 else float("nan")
    return {"n_cells": n, "ref_mm_yr": ref_yr, "test_mm_yr": test_yr,
            "rel_bias": (test_yr - ref_yr) / ref_yr, "r": r}


def failing_classes(stats, tol):
    return [k for k, s in stats.items() if not abs(s["rel_bias"]) <= tol]


def _edges(c):
    c = np.asarray(c, float); mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])


def sphere_mean(field, lat):
    """True-area (sin-lat edge) global mean of a (nlat, nlon) field; independent of the regridder."""
    e = np.clip(_edges(lat), -90, 90); w = np.abs(np.diff(np.sin(np.deg2rad(e))))
    return float((field.mean(axis=1) * w).sum() / w.sum())


def make_regridder(src_lat, src_lon, tgt_lat, tgt_lon):
    from legoesm.grids.regridding import conservative_latlon_regrid_weights, regrid_scalar
    import jax.numpy as jnp
    w = conservative_latlon_regrid_weights(src_lat, src_lon, tgt_lat, tgt_lon)
    return lambda f: np.asarray(regrid_scalar(jnp.asarray(np.asarray(f, np.float64)), w))


# ---------------------------------------------------------------- data access
_tl = threading.local()


def _pardig():
    if not hasattr(_tl, "ds"):
        import xarray as xr
        _tl.ds = xr.open_zarr(PARDIG_URL, consolidated=True, chunks=None)
    return _tl.ds


def pardig_raw_day(day):
    """Daily total [mm] on the native 0.1 deg grid (float64), 00-24 UTC of `day`."""
    ds = _pardig(); t0 = np.datetime64(day)
    i = int(np.searchsorted(ds.time.values, t0))
    if ds.time.values[i] != t0 or ds.time.values[i + STEPS_PER_DAY - 1] != t0 + np.timedelta64(24 * 60 - 15, "m"):
        raise ValueError(f"PARDIG time axis does not hold a full 96-step day at {day}")
    if ds.precipitation.attrs.get("units") != "m h**-1":
        raise ValueError(f"unexpected PARDIG units {ds.precipitation.attrs.get('units')}")
    tot = 0.0
    for k in range(0, STEPS_PER_DAY, 4):           # one chunk (one global hour) at a time
        tot = tot + rate_to_mm(ds.precipitation.isel(time=slice(i + k, i + k + 4)).values)
    return tot


def mswep_raw_day(day):
    import xarray as xr
    y = day[:4]; f = MSWEP_GLOB.format(y=y, d=day.replace("-", "_"))
    with xr.open_dataset(f) as d:
        if d.precipitation.attrs.get("units") != "mm s-1" or str(d.time.values[0])[:10] != day:
            raise ValueError(f"unexpected MSWEP units/time in {f}")
        p = d.precipitation.isel(time=0).values.astype(np.float64) * 86400.0
        lat = d.lat.values
    if not np.isfinite(p).all():
        raise ValueError(f"non-finite MSWEP {f}")
    return p, lat


def _cached(cache, name, day, fn):
    path = os.path.join(cache, name, f"{day}.npy")
    if os.path.exists(path):
        return np.load(path)
    out = np.asarray(fn(), np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"non-finite {name} {day}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.{threading.get_ident()}.npy"
    np.save(tmp, out); os.replace(tmp, path)
    return out


def load_days(days, cache, threads, rg_p, rg_m):
    ca = os.path.join(cache, CACHE_VERSION)
    P = np.empty((len(days), 720, 1440), np.float32); M = np.empty_like(P)

    def one(i):
        P[i] = _cached(ca, "pardig_daily_0p25", days[i], lambda: rg_p(pardig_raw_day(days[i])))
        M[i] = _cached(ca, "mswep_daily_0p25", days[i], lambda: rg_m(mswep_raw_day(days[i])[0]))
        return i
    with cf.ThreadPoolExecutor(threads) as ex:
        for n, _ in enumerate(ex.map(one, range(len(days)))):
            if n % 100 == 0:
                print(f"loaded {n + 1}/{len(days)}", flush=True)
    return P, M


# ---------------------------------------------------------------- main
def _git_sha():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/burg/glab/projects/LandBench/pardig_check")
    ap.add_argument("--start", default="2001-01-01"); ap.add_argument("--end", default="2020-12-31")
    ap.add_argument("--step", type=int, default=5); ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    import xarray as xr
    from legoesm import constants
    os.makedirs(a.out_dir, exist_ok=True)

    # target grid + land mask (ERA5-Land, finite t2m); orography from ERA5 z / g
    f0 = sorted(glob.glob(ERA5LAND_GLOB))[0]
    with xr.open_dataset(f0) as d:
        tlat = d.lat.values.astype(np.float64); tlon = d.lon.values.astype(np.float64)
        land = np.isfinite(d.t2m.isel(doy=0).values)
        land_chk = np.isfinite(d.t2m.isel(doy=182).values)
    if not (land == land_chk).all() or land.sum() == 0:
        raise SystemExit("land mask not constant across doy")
    with xr.open_dataset(SSO_FILE) as d:
        z = d.z.values.astype(np.float64); slat = d.latitude.values.astype(np.float64); slon = d.longitude.values.astype(np.float64)
    orog = make_regridder(slat, slon, tlat, tlon)(z) / constants.g
    masks = class_masks(tlat, tlon, orog, land)

    days = sample_days(a.start, a.end, a.step)
    # source grids (lat/lon from one file / zarr coordinate arrays)
    _, mlat = mswep_raw_day(days[0])
    with xr.open_dataset(MSWEP_GLOB.format(y=days[0][:4], d=days[0].replace("-", "_"))) as d:
        mlon = d.lon.values.astype(np.float64)
    ds = _pardig(); plat = ds.latitude.values; plon = ds.longitude.values
    rg_p = make_regridder(plat, plon, tlat, tlon); rg_m = make_regridder(mlat, mlon, tlat, tlon)

    cache = os.path.join(a.out_dir, "cache")
    P, M = load_days(days, cache, a.threads, rg_p, rg_m)

    # ---- controls
    ctrl = {}; ok = True
    selfs = {k: class_stats(M, M, masks[k], tlat) for k in CLASSES}
    ctrl["self_max_abs_bias"] = max(abs(s["rel_bias"]) for s in selfs.values())
    ctrl["self_min_r"] = min(s["r"] for s in selfs.values())
    ok &= ctrl["self_max_abs_bias"] == 0.0 and ctrl["self_min_r"] > 1 - 1e-12
    wl = np.cos(np.deg2rad(tlat))[:, None] * np.ones((1, tlon.size)); wl = np.where(land, wl, 0.0); wl /= wl.sum()
    ctrl["global_land_mswep_mm_yr"] = float((M.mean(0) * wl).sum() * DAYS_PER_YEAR)
    ctrl["global_land_pardig_mm_yr"] = float((P.mean(0) * wl).sum() * DAYS_PER_YEAR)
    ok &= all(400.0 < ctrl[k] < 1400.0 for k in ("global_land_mswep_mm_yr", "global_land_pardig_mm_yr"))
    # regrid conservation, first day: source true-area mean vs target true-area mean (full sphere)
    pm, _ = mswep_raw_day(days[0]); pp = pardig_raw_day(days[0])
    ctrl["conservation_rel_err_mswep"] = abs(sphere_mean(rg_m(pm), tlat) / sphere_mean(pm, mlat) - 1)
    ctrl["conservation_rel_err_pardig"] = abs(sphere_mean(rg_p(pp), tlat) / sphere_mean(pp, plat) - 1)
    ok &= max(ctrl["conservation_rel_err_mswep"], ctrl["conservation_rel_err_pardig"]) < 1e-6
    # day-window lag: land spatial r of MSWEP(d) vs PARDIG(d+k); expect max at k=0
    ld = sample_days("2005-01-01", "2005-01-24", 1); ca = os.path.join(cache, CACHE_VERSION)
    Pl = np.stack([_cached(ca, "pardig_daily_0p25", x, lambda x=x: rg_p(pardig_raw_day(x))) for x in ld])
    Ml = np.stack([_cached(ca, "mswep_daily_0p25", x, lambda x=x: rg_m(mswep_raw_day(x)[0])) for x in ld])
    lag = {}
    for k in (-1, 0, 1):
        lag[k] = float(np.mean([np.corrcoef(Ml[d][land], Pl[d + k][land])[0, 1] for d in range(1, len(ld) - 1)]))
    ctrl["lag_land_spatial_r"] = lag
    ok &= max(lag, key=lag.get) == 0
    ctrl["passed"] = bool(ok)
    print("=== CONTROLS ===")
    print(json.dumps(ctrl, indent=1))
    # by-eye points: 3 days of largest MSWEP total (wet) / of largest MSWEP total (desert)
    for name, (la, lo) in {"wet_tropical Manaus": (-3.1, -60.0), "desert Sahara": (25.0, 15.0)}.items():
        i = int(np.abs(tlat - la).argmin()); j = int(np.abs(tlon - lo).argmin())
        assert land[i, j], f"{name} cell not land"
        top = np.argsort(-M[:, i, j])[:3]
        print(f"{name} cell lat {tlat[i]:.3f} lon {tlon[j]:.3f}: day  MSWEP_mm  PARDIG_mm")
        for t in top:
            print(f"   {days[t]}  {M[t, i, j]:8.3f}  {P[t, i, j]:8.3f}")
    if not ok:
        print("CONTROLS FAILED: no results reported"); return 1

    # ---- results
    stats = {k: class_stats(M, P, masks[k], tlat) for k in CLASSES}
    print("=== RESULTS (ref = MSWEP, test = PARDIG-LR; annual = mean sampled daily * %.2f) ===" % DAYS_PER_YEAR)
    print(f"{'class':12s} {'n_cells':>8s} {'MSWEP mm/yr':>12s} {'PARDIG mm/yr':>13s} {'rel_bias':>9s} {'r(daily)':>9s}")
    for k, s in stats.items():
        print(f"{k:12s} {s['n_cells']:8d} {s['ref_mm_yr']:12.1f} {s['test_mm_yr']:13.1f} {s['rel_bias']:+9.3f} {s['r']:9.3f}")
    bad = failing_classes(stats, a.tol)
    print("THRESHOLD MET" if not bad else f"THRESHOLD NOT MET (|rel bias| > {a.tol}): {', '.join(bad)}")

    # ---- map
    Mm = M.mean(0, dtype=np.float64) * DAYS_PER_YEAR; Pm = P.mean(0, dtype=np.float64) * DAYS_PER_YEAR
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = np.where(land & (Mm > 0), (Pm - Mm) / Mm, np.nan)
    attrs = {"git_sha": _git_sha(), "argv": " ".join(sys.argv), "days_sha256": days_hash(days), "n_days": len(days),
             "pardig_url": PARDIG_URL, "mswep_glob": MSWEP_GLOB, "land_mask_file": f0, "orography_file": SSO_FILE,
             "daily_convention": "00-24 UTC", "annual_factor": DAYS_PER_YEAR, "tol": a.tol}
    out = xr.Dataset({"rel_bias": (("lat", "lon"), rb), "mswep_mm_yr": (("lat", "lon"), np.where(land, Mm, np.nan)),
                      "pardig_mm_yr": (("lat", "lon"), np.where(land, Pm, np.nan))},
                     coords={"lat": tlat, "lon": tlon}, attrs=attrs)
    nc = os.path.join(a.out_dir, "rel_bias_0p25.nc"); out.to_netcdf(nc)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 5.5))
    im = ax.pcolormesh(tlon, tlat, rb, cmap="RdBu", vmin=-0.5, vmax=0.5, shading="auto")
    fig.colorbar(im, label="(PARDIG - MSWEP) / MSWEP, annual total"); ax.set_title(f"{len(days)} days, {a.start}..{a.end} step {a.step}")
    png = os.path.join(a.out_dir, "rel_bias_0p25.png"); fig.savefig(png, dpi=120, bbox_inches="tight")
    with open(os.path.join(a.out_dir, "results.json"), "w") as f:
        json.dump({"attrs": attrs, "controls": ctrl, "stats": stats, "failing": bad}, f, indent=1)
    print("wrote", nc, png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
