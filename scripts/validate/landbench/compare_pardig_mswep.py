"""PARDIG-LR vs MSWEP daily precipitation, land only, at 0.25 deg (LandBench forcing check).

Decides whether the ERA5 precipitation bias-correction reference may move from MSWEP to PARDIG:
mechanical check |relative bias of annual total| <= TOL in every class (no verdict beyond that).

Protocol: every STEP-th day from START to END (same days for both products), both products
conservatively regridded 0.1 -> 0.25 deg onto the ERA5-Land grid (reusing
legoesm.grids.regridding), land = finite ERA5-Land t2m.  Daily totals are 00-24 UTC:
  PARDIG: variable attrs say "Precipitation rate at the valid time", step_type "instant", units m/h
          (the product PDF documents only file structure, nothing on semantics).  So daily mm =
          sum of the 96 instantaneous rates stamped 00:00..23:45 (checked consecutive) * 0.25 h * 1000.
  MSWEP : daily file (mm/s, label = date, no time bounds in the file) * 86400 -> mm; 00-24 UTC is
          MSWEP's documented convention, not verifiable from the files (day-lag control only).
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
CACHE_VERSION = "v2"   # full cache dir = v2_<grid-identity hash>; see grid_key
STEP_H = 0.25                 # PARDIG time step [h]
STEPS_PER_DAY = 96
DAYS_PER_YEAR = 365.25        # annual total = mean sampled daily total * this (same for both products)
OROG_M = 1500.0
CLASSES = ("gauge_dense", "mountains", "high_lat", "tropics", "rest")
SCAND_OROG_M = 800.0           # Scandinavian-mountains sub-region threshold (lower than OROG_M, as requested)
# Point-membership controls (lat, lon[-180,180), expected): abort on failure
POINTS = {"Kansas": (38.5, -98.0), "Portugal": (39.5, -8.0), "Tibet": (32.0, 90.0),
          "Amazon": (-3.0, -60.0), "N_Pacific_ocean": (30.0, -140.0)}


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


def check_consecutive(times, step=np.timedelta64(15, "m"), n=STEPS_PER_DAY):
    """All n timestamps must be consecutive `step` apart (not just first/last)."""
    t = np.asarray(times)
    if t.shape != (n,) or not (np.diff(t) == step).all():
        raise ValueError("PARDIG timestamps are not %d consecutive %s steps" % (n, step))


def grid_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.round(np.asarray(a, np.float64), 6).tobytes())
    return h.hexdigest()


def nearest_cell(lat, lon, la, lo):
    return int(np.abs(np.asarray(lat) - la).argmin()), int(np.abs(np.asarray(lon) - lo).argmin())


def point_checks(tlat, tlon, masks, orog, land):
    """Spatial-orientation controls. Returns list of failure strings (empty = pass)."""
    bad = []
    if not (np.min(tlon) >= -180.0 and np.max(tlon) < 180.0 + 1e-9):
        bad.append("target lon not in [-180,180)")
    c = {k: nearest_cell(tlat, tlon, *v) for k, v in POINTS.items()}
    for k in ("Kansas", "Portugal"):
        if not masks["gauge_dense"][c[k]]:
            bad.append(f"{k} not in gauge_dense")
    if not orog[c["Tibet"]] > 4000.0:
        bad.append(f"Tibet orog {orog[c['Tibet']]:.0f} m <= 4000")
    if not (orog[c["Amazon"]] < 300.0 and masks["tropics"][c["Amazon"]]):
        bad.append(f"Amazon orog {orog[c['Amazon']]:.0f} m / tropics fail")
    if land[c["N_Pacific_ocean"]]:
        bad.append("N Pacific point is land")
    for k in ("Kansas", "Portugal", "Tibet", "Amazon"):
        if not land[c[k]]:
            bad.append(f"{k} not land")
    return bad


def zero_fraction(a, mask):
    """Fraction of (day, cell) values exactly 0 over mask."""
    return float((a[:, mask] == 0).mean())


def ice_masks(tlat, tlon, land):
    la = np.asarray(tlat)[:, None] * np.ones((1, len(tlon))); lo = np.ones((len(tlat), 1)) * np.asarray(tlon)[None, :]
    ant = land & (la < -60)
    grl = land & (la >= 59) & (la <= 84) & (lo >= -73) & (lo <= -11)
    return ant | grl


def subregion_masks(tlat, tlon, orog, land):
    la = np.asarray(tlat)[:, None] * np.ones((1, len(tlon))); lo = np.ones((len(tlat), 1)) * np.asarray(tlon)[None, :]
    box = lambda a, b, c, d: (la >= a) & (la <= b) & (lo >= c) & (lo <= d)
    return {"alps": box(43, 48, 5, 17) & (orog > OROG_M) & land,
            "rockies": box(35, 55, -125, -103) & (orog > OROG_M) & land,
            "scandinavia": box(58, 70, 5, 20) & (orog > SCAND_OROG_M) & land}


def ice_shares(Mm, Pm, mask, ice, lat):
    """Per class: area share of ice, MSWEP volume share of ice, share of signed deficit due to ice.
    Mm/Pm: (nlat, nlon) annual totals [mm/yr]."""
    w = np.cos(np.deg2rad(np.asarray(lat)))[:, None] * np.ones((1, mask.shape[1]))
    i = mask & ice
    dtot = (w * (Pm - Mm))[mask].sum()
    return {"area_share": float(w[i].sum() / w[mask].sum()),
            "mswep_volume_share": float((w * Mm)[i].sum() / (w * Mm)[mask].sum()),
            "deficit_share": float((w * (Pm - Mm))[i].sum() / dtot) if dtot != 0 else float("nan")}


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
    if i + STEPS_PER_DAY > ds.time.size or ds.time.values[i] != t0:
        raise ValueError(f"PARDIG time axis does not start a day at {day}")
    check_consecutive(ds.time.values[i:i + STEPS_PER_DAY])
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
        lat = d.lat.values.astype(np.float64); lon = d.lon.values.astype(np.float64)
    if not np.isfinite(p).all():
        raise ValueError(f"non-finite MSWEP {f}")
    return p, lat, lon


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


def mswep_regridded(day, rg, ref_lat, ref_lon):
    p, la, lo = mswep_raw_day(day)
    if not (np.array_equal(la, ref_lat) and np.array_equal(lo, ref_lon)):
        raise ValueError(f"MSWEP grid differs from reference at {day}")
    return rg(p)


def load_days(days, cache, threads, rg_p, rg_m, ref_lat, ref_lon):
    ca = cache
    P = np.empty((len(days), 720, 1440), np.float32); M = np.empty_like(P)

    def one(i):
        P[i] = _cached(ca, "pardig_daily_0p25", days[i], lambda: rg_p(pardig_raw_day(days[i])))
        M[i] = _cached(ca, "mswep_daily_0p25", days[i], lambda: mswep_regridded(days[i], rg_m, ref_lat, ref_lon))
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
    ctrl = {}; ok = True

    # target grid + land mask (ERA5-Land, finite t2m); orography from ERA5 z / g (selected by NAME)
    f0 = sorted(glob.glob(ERA5LAND_GLOB))[0]
    with xr.open_dataset(f0) as d:
        t2 = d.t2m.transpose("doy", "lat", "lon")
        tlat = d.lat.values.astype(np.float64); tlon = d.lon.values.astype(np.float64)
        land = np.isfinite(t2.isel(doy=0).values); land_chk = np.isfinite(t2.isel(doy=182).values)
    if not (land == land_chk).all() or land.sum() == 0:
        raise SystemExit("land mask not constant across doy")
    with xr.open_dataset(SSO_FILE) as d:
        zv = d["z"]
        if set(zv.dims) != {"latitude", "longitude"} or zv.attrs.get("units") != "m**2 s**-2":
            raise SystemExit(f"SSO z is not 2-D geopotential: dims {zv.dims} units {zv.attrs.get('units')}")
        zv = zv.transpose("latitude", "longitude")
        z = zv.values.astype(np.float64); slat = d.latitude.values.astype(np.float64); slon = d.longitude.values.astype(np.float64)
    ctrl["sso_z_dims"] = ["latitude", "longitude"]; ctrl["sso_z_min_max_m2s2"] = [float(z.min()), float(z.max())]
    ctrl["sso_z_over_g_min_max_m"] = [float(z.min() / constants.g), float(z.max() / constants.g)]
    ctrl["target_lon_range"] = [float(tlon.min()), float(tlon.max())]
    orog = make_regridder(slat, slon, tlat, tlon)(z) / constants.g
    masks = class_masks(tlat, tlon, orog, land)
    pc = point_checks(tlat, tlon, masks, orog, land)
    ctrl["point_membership_failures"] = pc
    ok &= not pc
    for k, (la, lo) in POINTS.items():
        i, j = nearest_cell(tlat, tlon, la, lo)
        ctrl.setdefault("points", {})[k] = {"cell_lat": float(tlat[i]), "cell_lon": float(tlon[j]), "orog_m": float(orog[i, j]), "land": bool(land[i, j])}
    if pc:
        print("=== CONTROLS ==="); print(json.dumps(ctrl, indent=1)); print("CONTROLS FAILED: no results reported"); return 1

    days = sample_days(a.start, a.end, a.step)
    # source grids; MSWEP must be identical in >= 10 sampled files (and is checked on every day read)
    pick = days[::max(1, len(days) // 12)]
    mg = [mswep_raw_day(x)[1:] for x in pick]
    mlat, mlon = mg[0]
    if len(pick) < 10 or not all(np.array_equal(g[0], mlat) and np.array_equal(g[1], mlon) for g in mg):
        raise SystemExit("MSWEP grid not identical across sampled files")
    ds = _pardig(); plat = ds.latitude.values; plon = ds.longitude.values
    gk = grid_hash(tlat, tlon, mlat, mlon, plat, plon)
    ctrl["grid_hashes"] = {"target": grid_hash(tlat, tlon), "mswep": grid_hash(mlat, mlon), "pardig": grid_hash(plat, plon),
                           "sso": grid_hash(slat, slon), "mswep_files_checked": len(pick), "cache_key": gk[:16]}
    ctrl["pardig_attrs"] = {k: str(v) for k, v in ds.precipitation.attrs.items()}
    ctrl["pardig_time_attrs"] = {k: str(v) for k, v in ds.time.attrs.items()}
    rg_p = make_regridder(plat, plon, tlat, tlon); rg_m = make_regridder(mlat, mlon, tlat, tlon)

    # orientation control on the real grids: smooth asymmetric analytic field through every regridder
    def fa(la, lo):
        return 50 * np.sin(np.deg2rad(la))[:, None] + 30 * np.cos(np.deg2rad(lo))[None, :] * np.cos(np.deg2rad(la))[:, None]
    ctrl["orientation_max_err"] = {n: float(np.abs(rg(fa(sl, so)) - fa(tlat, tlon)).max())
                                   for n, rg, sl, so in (("pardig", rg_p, plat, plon), ("mswep", rg_m, mlat, mlon), ("sso", make_regridder(slat, slon, tlat, tlon), slat, slon))}
    ok &= max(ctrl["orientation_max_err"].values()) < 0.05

    cache = os.path.join(a.out_dir, "cache", f"{CACHE_VERSION}_{gk[:16]}")
    P, M = load_days(days, cache, a.threads, rg_p, rg_m, mlat, mlon)

    # ---- controls
    selfs = {k: class_stats(M, M, masks[k], tlat) for k in CLASSES}
    ctrl["self_max_abs_bias"] = max(abs(s["rel_bias"]) for s in selfs.values())
    ctrl["self_min_r"] = min(s["r"] for s in selfs.values())
    ok &= ctrl["self_max_abs_bias"] == 0.0 and ctrl["self_min_r"] > 1 - 1e-12
    wl = np.cos(np.deg2rad(tlat))[:, None] * np.ones((1, tlon.size)); wl = np.where(land, wl, 0.0); wl /= wl.sum()
    ctrl["global_land_mswep_mm_yr"] = float((M.mean(0) * wl).sum() * DAYS_PER_YEAR)
    ctrl["global_land_pardig_mm_yr"] = float((P.mean(0) * wl).sum() * DAYS_PER_YEAR)
    ok &= all(400.0 < ctrl[k] < 1400.0 for k in ("global_land_mswep_mm_yr", "global_land_pardig_mm_yr"))
    pm = mswep_raw_day(days[0])[0]; pp = pardig_raw_day(days[0])
    ctrl["conservation_rel_err_mswep"] = abs(sphere_mean(rg_m(pm), tlat) / sphere_mean(pm, mlat) - 1)
    ctrl["conservation_rel_err_pardig"] = abs(sphere_mean(rg_p(pp), tlat) / sphere_mean(pp, plat) - 1)
    ok &= max(ctrl["conservation_rel_err_mswep"], ctrl["conservation_rel_err_pardig"]) < 1e-6
    ld = sample_days("2005-01-01", "2005-01-24", 1); ca = cache
    Pl = np.stack([_cached(ca, "pardig_daily_0p25", x, lambda x=x: rg_p(pardig_raw_day(x))) for x in ld])
    Ml = np.stack([_cached(ca, "mswep_daily_0p25", x, lambda x=x: mswep_regridded(x, rg_m, mlat, mlon)) for x in ld])
    lag = {}
    for k in (-1, 0, 1):
        lag[k] = float(np.mean([np.corrcoef(Ml[d][land], Pl[d + k][land])[0, 1] for d in range(1, len(ld) - 1)]))
    ctrl["lag_land_spatial_r"] = lag
    ok &= max(lag, key=lag.get) == 0
    ctrl["passed"] = bool(ok)
    print("=== CONTROLS ==="); print(json.dumps(ctrl, indent=1))
    for name, (la, lo) in {"wet_tropical Manaus": (-3.1, -60.0), "desert Sahara": (25.0, 15.0)}.items():
        i, j = nearest_cell(tlat, tlon, la, lo)
        assert land[i, j], f"{name} cell not land"
        top = np.argsort(-M[:, i, j])[:3]
        print(f"{name} cell lat {tlat[i]:.3f} lon {tlon[j]:.3f}: day  MSWEP_mm  PARDIG_mm")
        for t in top:
            print(f"   {days[t]}  {M[t, i, j]:8.3f}  {P[t, i, j]:8.3f}")
    if not ok:
        print("CONTROLS FAILED: no results reported"); return 1

    # ---- results
    ice = ice_masks(tlat, tlon, land)
    def table(title, mk):
        st = {k: class_stats(M, P, mk(k), tlat) for k in CLASSES}
        print(title)
        print(f"{'class':12s} {'n_cells':>8s} {'MSWEP mm/yr':>12s} {'PARDIG mm/yr':>13s} {'rel_bias':>9s} {'r(daily)':>9s}")
        for k, s in st.items():
            print(f"{k:12s} {s['n_cells']:8d} {s['ref_mm_yr']:12.1f} {s['test_mm_yr']:13.1f} {s['rel_bias']:+9.3f} {s['r']:9.3f}")
        return st
    stats = table("=== RESULTS (ref = MSWEP, test = PARDIG-LR; annual = mean sampled daily * %.2f) ===" % DAYS_PER_YEAR, lambda k: masks[k])
    bad = failing_classes(stats, a.tol)
    print("THRESHOLD MET" if not bad else f"THRESHOLD NOT MET (|rel bias| > {a.tol}): {', '.join(bad)}")
    stats_ni = table("=== SENSITIVITY ONLY: ice-free (Antarctica lat<-60 and Greenland 59-84N,73W-11W land removed) ===", lambda k: masks[k] & ~ice)
    bad_ni = failing_classes(stats_ni, a.tol)
    print("(sensitivity, not the decision line) ice-free classes with |rel bias| > %.2f: %s" % (a.tol, ", ".join(bad_ni) or "none"))
    Mm = M.mean(0, dtype=np.float64) * DAYS_PER_YEAR; Pm = P.mean(0, dtype=np.float64) * DAYS_PER_YEAR
    shares = {k: ice_shares(Mm, Pm, masks[k], ice, tlat) for k in CLASSES}
    print("=== ice-sheet attribution per class ===")
    print(f"{'class':12s} {'area share':>11s} {'MSWEP vol share':>16s} {'deficit share':>14s}")
    for k, s in shares.items():
        print(f"{k:12s} {s['area_share']:11.3f} {s['mswep_volume_share']:16.3f} {s['deficit_share']:14.3f}")
    subs = subregion_masks(tlat, tlon, orog, land)
    sub_st = {k: class_stats(M, P, v, tlat) for k, v in subs.items()}
    print("=== INFO ONLY: mountain sub-regions (orog > %.0f m; scandinavia > %.0f m) ===" % (OROG_M, SCAND_OROG_M))
    for k, s in sub_st.items():
        print(f"{k:12s} {s['n_cells']:8d} {s['ref_mm_yr']:12.1f} {s['test_mm_yr']:13.1f} {s['rel_bias']:+9.3f} {s['r']:9.3f}")
    # zero-fill audit
    pol = land & (np.abs(tlat)[:, None] > 67)
    zf = {k: {"pardig_zero": zero_fraction(P, m_), "mswep_zero": zero_fraction(M, m_)} for k, m_ in {**masks, "poleward_67": pol}.items()}
    print("=== zero-fill audit: fraction of sampled cell-days exactly 0 ===")
    for k, v in zf.items():
        print(f"{k:12s} PARDIG {v['pardig_zero']:.4f}  MSWEP {v['mswep_zero']:.4f}")
    ctrl["pardig_min_daily_mm"] = float(P.min())

    # ---- map
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = np.where(land & (Mm > 0), (Pm - Mm) / Mm, np.nan)
    attrs = {"git_sha": _git_sha(), "argv": " ".join(sys.argv), "days_sha256": days_hash(days), "n_days": len(days),
             "pardig_url": PARDIG_URL, "mswep_glob": MSWEP_GLOB, "land_mask_file": f0, "orography_file": SSO_FILE,
             "daily_convention": "00-24 UTC", "annual_factor": DAYS_PER_YEAR, "tol": a.tol, "grid_cache_key": gk}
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
        json.dump({"attrs": attrs, "controls": ctrl, "stats": stats, "failing": bad, "stats_ice_free": stats_ni,
                   "ice_shares": shares, "subregions": sub_st, "zero_fill": zf}, f, indent=1)
    print("wrote", nc, png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
