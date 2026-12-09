#!/usr/bin/env python3
"""Vertical and stratospheric AMIP diagnostics for one legoESM run.

    amip_stratosphere_suite.py --run RUN_DIR --out OUT_DIR [--sections lid,strat,utls,tracers]

lid      lid_and_sponge_report.json + lid_sponge_diagnostics.png: model top, layer
         thickness, sponge levels, zonal wind / temperature / eddy fluxes up to the lid.
strat    stratosphere_overview.png (T, u, residual circulation vs ERA5, DJF/JJA),
         strat_winds.png (QBO check, zero-wind line at 60S and 60N, 5-day 10 hPa u at 60N/60S),
         polar_cap_bias.png, heatflux_scatter.png (Eyring et al. 2006, Figs. 1-3), and
         sections_eddy_cloud.png (latitude-pressure v'T', u'v', cloud fraction / liquid / ice vs ERA5 1979).
utls     utls_diagnostics.png (400-30 hPa T, u, N^2 biases, WMO tropopause),
         cold_point.png (10S-10N cold point and 100 hPa H2O annual cycle).
tracers  ghg_tracer_diagnostics.png (H2O cross-sections and Eyring Fig. 6 profiles),
         tape_recorder.png, ghg_prescribed.png, ozone.png.
composition  zonal_composition.png: annual zonal-mean latitude-pressure sections,
         surface to model top, of T, H2O, O3, CO2, CH4 and N2O as the model has them,
         against ERA5 1979 where a 3-D reference exists.
utq      ut_moisture_split.png: upper-tropospheric water-vapour excess by latitude band,
         split exactly into a temperature part (saturation over ice at the model's
         vs ERA5's temperature) and a relative-humidity part.
bdc      bdc_psi_star.png, bdc_wstar_70hPa.png, bdc_massflux_monthly.png: Brewer-Dobson circulation
         (TEM residual streamfunction, w* at 70 hPa with turnaround latitudes, monthly tropical upward
         mass flux at 70 and 100 hPa) against ERA5 1979 computed the same way; numbers in
         strat_summary.json under "bdc".

Eddy statistics of the model come from the 5-day checkpoints (full 3-D state):
zonal deviations within 2.5-degree latitude bands of the Voronoi cells, after
log-pressure interpolation of each column to the target pressures.  ERA5 eddy
statistics use daily 1979 fields at 2.5 deg; 1980-1999 daily fields feed the
heat-flux scatter.  ERA5 stratospheric humidity is a reanalysis product, not
HALOE/MLS/SWOOSH (not available here): it is labelled as such.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import pathlib
import re

import numpy as np

from legoesm import constants

_DIR = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("amip_validation_suite", _DIR / "amip_validation_suite.py")
avs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(avs)

ERA5_STRAT = "/work/bb1596/b309178/diffESM/obs/era5_1979/strat"
# multi-year ERA5 reference: one era5_strat_<year>.npz per year (era5_year_record), mean and year-to-year
# spread formed on reading (era5_multiyear); built by agu_strat_1127/step2/build_era5_years.sbatch
ERA5_MY_CACHE = "/work/bb1596/b309178/diffESM/amip_runs/agu_strat_1127/step2/cache"
ERA5_MY_YEARS = tuple(range(1979, 1989))
MY = "__era5my"          # summary-key suffix: MY + "_mean" (vs / of the multi-year mean), MY + "_sd" (year-to-year sd)
INPUT4MIPS = "/pool/data/ICON/grids/public/mpim/independent/greenhouse_gases"
SECTIONS = ["lid", "strat", "utls", "tracers", "composition", "utq", "eddycloud", "bdc"]
# 1 DU = a 0.01 mm layer of pure ozone at standard temperature and pressure
DU_MOL_M2 = 1.0e-5 * constants.p_atm_std / (constants.R_universal * constants.T_freeze)
PPMV_PER_KGKG_H2O = constants.M_dry / constants.M_h2o * 1e6
PPMV_PER_KGKG_O3 = constants.M_dry / constants.M_o3 * 1e6
LOGP_SCALE_HEIGHT_M = 7000.0   # log-pressure height z* = H ln(p0/p), a plotting convention
# bdc: turnaround latitudes are searched within this latitude of the equator
BDC_TURNAROUND_SEARCH_DEG = 60.0


# ------------------------------------------------------------ vertical grid ----
def vertical_grid(manifest):
    """Interfaces, mid levels and sponge levels of the run's hybrid coordinate at p_s = p_atm_std."""
    from legoesm.grids.vertical import make_cam6_l32_levels
    rc = manifest["config"]["resolved_config"]
    coord = rc["grid"]["vertical_coord"]
    if coord != "cam_l32":
        raise SystemExit(f"vertical coordinate {coord!r}: only cam_l32 is implemented here")
    vg = make_cam6_l32_levels()
    A, B = np.asarray(vg.A_half), np.asarray(vg.B_half)
    p0 = float(vg.p_ref)
    pi = A * p0 + B * constants.p_atm_std
    pm = 0.5 * (pi[1:] + pi[:-1])
    dyc = rc["dycore"]
    n_sp = int(dyc.get("mpas_sponge_del2_top_layers", 0))
    return dict(A=A, B=B, p0=p0, p_int=pi, p_mid=pm, n_sponge=n_sp,
                sponge_factor=float(dyc.get("mpas_sponge_del2_top_factor", 1.0)),
                p_sponge_bottom=float(pi[n_sp]) if n_sp > 0 else None,
                p_top_int=float(pi[0]), p_top_mid=float(pm[0]))


def logp_height(p):
    return LOGP_SCALE_HEIGHT_M * np.log(constants.p_atm_std / np.asarray(p))


def vaxis(ax, VG, pmax=100000.0, pmin=None):
    """Log-pressure axis from pmax up to the model top; sponge levels shaded."""
    pmin = VG["p_top_mid"] if pmin is None else max(pmin, VG["p_top_mid"])
    ax.set_yscale("log")
    ax.set_ylim(pmax / 100.0, pmin / 100.0)
    if VG["p_sponge_bottom"] is not None and VG["p_sponge_bottom"] > pmin:
        ax.axhspan(VG["p_top_int"] / 100.0, VG["p_sponge_bottom"] / 100.0, color="0.6", alpha=0.25, lw=0)
    ax.set_ylabel("hPa")


# ------------------------------------------------------------- statistics ----
def interp_columns(field, p_mid, targets):
    """Log-p linear interpolation of (ncol, nlev) columns to target pressures; NaN outside the column."""
    lp = np.log(p_mid)
    if lp[0, 0] > lp[0, -1]:
        lp, field = lp[:, ::-1], field[:, ::-1]
    out = np.full((field.shape[0], len(targets)), np.nan)
    rows = np.arange(field.shape[0])
    for j, pt in enumerate(np.log(targets)):
        k = (lp < pt).sum(axis=1)
        ok = (k > 0) & (k < lp.shape[1])
        k = np.clip(k, 1, lp.shape[1] - 1)
        w = (pt - lp[rows, k - 1]) / (lp[rows, k] - lp[rows, k - 1])
        v = field[rows, k - 1] + w * (field[rows, k] - field[rows, k - 1])
        out[:, j] = np.where(ok, v, np.nan)
    return out


def band_stats(lat_cell, area, fields, lat_edges, pairs):
    """Area-weighted band means [x] and zonal-deviation covariances [x'y'] per latitude band.

    fields: name -> (ncol, nlev). pairs: (a, b) names whose eddy covariance is wanted.
    Returns name -> (nlev, nband) and 'a*b' -> (nlev, nband).
    """
    band = np.digitize(lat_cell, lat_edges) - 1
    nb = len(lat_edges) - 1
    out = {}
    w = np.zeros(nb)
    np.add.at(w, band, area)
    for k, f in fields.items():
        s = np.zeros((nb, f.shape[1]))
        ok = np.isfinite(f)
        np.add.at(s, band, np.where(ok, f, 0.0) * area[:, None])
        n = np.zeros((nb, f.shape[1]))
        np.add.at(n, band, ok * area[:, None])
        out[k] = (s / np.where(n > 0, n, np.nan)).T
    for a, b in pairs:
        fa, fb = fields[a], fields[b]
        ma, mb = out[a].T[band], out[b].T[band]
        prod = (fa - ma) * (fb - mb)
        s = np.zeros((nb, fa.shape[1]))
        ok = np.isfinite(prod)
        np.add.at(s, band, np.where(ok, prod, 0.0) * area[:, None])
        n = np.zeros((nb, fa.shape[1]))
        np.add.at(n, band, ok * area[:, None])
        out[f"{a}*{b}"] = (s / np.where(n > 0, n, np.nan)).T
    return out


def residual_circulation(vbar, vT, Tbar, p, lat, return_dthdp=False):
    """TEM residual meridional velocity v* and residual streamfunction (pressure coordinates).

    v* = [v] - d/dp([v'theta'] / d[theta]/dp); psi* = 2 pi a cos(lat)/g * int_top^p v* dp.
    Arrays are (plev, lat) with p in Pa (any order).  Returns (v*, psi* [kg/s], w* [m/s]).
    d theta/dp = (theta/p) d ln(theta)/d ln(p) (exact for power-law theta; a plain d theta/dp difference is
    off by 6 % at 70 hPa and 24 % at 10 hPa on the CMOR levels), and psi* is the integral of a cubic spline
    of v* p in ln p: on the 18 CMOR levels these recover a synthetic residual circulation's 70 and 100 hPa
    mass flux within 2 % (the earlier plain differences and p-trapezoid erred by up to 28 %).
    """
    o = np.argsort(p)
    ps_, v_, vt_, t_ = p[o], vbar[o], vT[o], Tbar[o]
    exner = (constants.p_ref / ps_[:, None]) ** constants.kappa
    th = t_ * exner
    vth = vt_ * exner
    dthdp = th / ps_[:, None] * np.gradient(np.log(th), np.log(ps_), axis=0)
    psi_e = vth / dthdp
    vstar = v_ - np.gradient(psi_e, ps_, axis=0)
    psi = avs.streamfunction(vstar, lat, ps_, logp_spline=True)
    # w* = -(H/p) omega*,  omega* = -g/(2 pi a^2 cos(lat)) dpsi*/dlat
    cl = np.cos(np.deg2rad(lat))[None, :]
    dpsi = np.gradient(psi, np.deg2rad(lat), axis=1)
    omega = -constants.g / (2 * np.pi * constants.R_earth ** 2 * cl) * dpsi
    wstar = -LOGP_SCALE_HEIGHT_M / ps_[:, None] * omega
    back = np.empty_like(o)
    back[o] = np.arange(o.size)
    if return_dthdp:
        return vstar[back], psi[back], wstar[back], dthdp[back]
    return vstar[back], psi[back], wstar[back]


def turnaround_latitudes(w, lat, search_deg=BDC_TURNAROUND_SEARCH_DEG):
    """(south, north) turnaround latitudes of w*: the pair of sign changes within +-search_deg, south one
    from downward to upward and north one from upward to downward, that encloses the largest net upward
    mass flux (i.e. the latitudes of the psi* minimum and maximum).  An equatorial dip of w*, even below
    zero, therefore stays inside the upwelling region instead of cutting it in half.  Linear interpolation
    between grid points; (NaN, NaN) if w* has a non-finite value or no such pair exists.  lat ascending."""
    w, lat = np.asarray(w, float), np.asarray(lat, float)
    if not np.isfinite(w).all():
        return np.nan, np.nan
    up, down = [], []
    for k in range(lat.size - 1):
        if abs(lat[k]) > search_deg or abs(lat[k + 1]) > search_deg:
            continue
        a, b = w[k], w[k + 1]
        if (a <= 0 < b) or (a > 0 >= b):
            x = lat[k] + (lat[k + 1] - lat[k]) * a / (a - b)
            (up if b > 0 else down).append(float(x))
    best, pair = 0.0, (np.nan, np.nan)
    for s in up:
        for n in down:
            if n > s:
                f = upward_mass_flux(w, lat, 1.0, s, n)
                if f > best:
                    best, pair = f, (s, n)
    return pair


def upward_mass_flux(w, lat, p, south, north):
    """Net upward mass flux [kg/s] through pressure p: integral of rho0 w* over the sphere between the turnaround
    latitudes, rho0 = p / (g H) with the same H as w* (so rho0 w* = -omega*/g and H cancels).  The integrand
    is zero at the turnaround latitudes by construction; trapezoid in latitude.  NaN if a turnaround is NaN."""
    if not (np.isfinite(south) and np.isfinite(north)):
        return np.nan
    lat = np.asarray(lat, float)
    inside = (lat > south) & (lat < north)
    x = np.deg2rad(np.concatenate([[south], lat[inside], [north]]))
    f = np.concatenate([[0.0], np.asarray(w, float)[inside], [0.0]]) * p / (constants.g * LOGP_SCALE_HEIGHT_M)
    return float(np.trapezoid(f * 2 * np.pi * constants.R_earth ** 2 * np.cos(x), x))


def wmo_tropopause(T, p):
    """WMO lapse-rate tropopause pressure [Pa] of one profile (Reichler et al. 2003 interpolation).

    The lowest level above 500 hPa where the lapse rate falls to 2 K/km and its
    mean over the next 2 km stays at or below 2 K/km.  NaN if none is found.
    """
    o = np.argsort(-np.asarray(p))           # surface first
    p, T = np.asarray(p, float)[o], np.asarray(T, float)[o]
    ok = np.isfinite(T)
    p, T = p[ok], T[ok]
    if p.size < 4:
        return np.nan
    pk = p ** constants.kappa
    # lapse rate on half levels in p^kappa (Reichler): G = -dT/dz = (g kappa / R) * dT/d(p^k) * p^k / T
    gam = (constants.g * constants.kappa / constants.R_d) * np.diff(T) / np.diff(pk) * \
          (0.5 * (pk[1:] + pk[:-1])) / (0.5 * (T[1:] + T[:-1])) * 1e3   # K/km
    ph = (0.5 * (pk[1:] + pk[:-1])) ** (1.0 / constants.kappa)
    z = -constants.R_d / constants.g * np.concatenate([[0.0], np.cumsum(0.5 * (T[1:] + T[:-1]) * np.diff(np.log(p)))])
    zh = 0.5 * (z[1:] + z[:-1])
    for j in range(1, gam.size):
        if ph[j] > 50000.0 or not (gam[j - 1] > 2.0 >= gam[j]):
            continue
        f = (2.0 - gam[j - 1]) / (gam[j] - gam[j - 1])
        pt = (ph[j - 1] ** constants.kappa + f * (ph[j] ** constants.kappa - ph[j - 1] ** constants.kappa)) ** (1 / constants.kappa)
        zt = zh[j - 1] + f * (zh[j] - zh[j - 1])
        above = (zh > zt) & (zh <= zt + 2000.0)
        if above.any() and gam[above].mean() <= 2.0:
            return float(pt)
    return np.nan


def cold_point(T, p):
    """Minimum temperature and its pressure, parabolic refinement in log p."""
    o = np.argsort(p)
    p, T = np.asarray(p, float)[o], np.asarray(T, float)[o]
    ok = np.isfinite(T)
    p, T = p[ok], T[ok]
    k = int(np.argmin(T))
    if k == 0 or k == T.size - 1:
        return float(T[k]), float(p[k])
    x = np.log(p[k - 1:k + 2])
    c = np.polyfit(x, T[k - 1:k + 2], 2)
    if c[0] <= 0:
        return float(T[k]), float(p[k])
    xm = -c[1] / (2 * c[0])
    return float(np.polyval(c, xm)), float(np.exp(xm))


def annual_harmonic(series, axis=0):
    """Amplitude and phase (month of maximum, 0-based, continuous) of the first harmonic of 12 monthly values."""
    X = np.fft.rfft(series, axis=axis)
    c1 = np.take(X, 1, axis=axis)
    amp = 2 * np.abs(c1) / series.shape[axis]
    phase = (-np.angle(c1) / (2 * np.pi) * 12.0) % 12.0
    return amp, phase


def ozone_column_du(vmr, p):
    """Total column [DU] from volume mixing ratio [mol/mol] on pressure levels [Pa] (axis -2 or 0 = level)."""
    o = np.argsort(p)
    pp = np.asarray(p, float)[o]
    v = np.take(vmr, o, axis=0)
    col = np.trapezoid(v, pp, axis=0) / (constants.g * constants.M_dry)    # mol/m2
    return col / DU_MOL_M2


# ---------------------------------------------------------------- loaders ----
# keys the cache must carry; a cache written before the cloud fields / wind snapshots were added is rebuilt
CACHE_KEYS = ("T", "u", "v", "q", "cl", "qc", "qi", "v*T", "u*v", "Tml", "uml", "pml", "count", "targets", "snap_day", "snap_u", "snap_vT", "nfin")


def snapshot_month(day):
    """0-based month of a checkpoint day: 12 equal months of 365/12 days (the checkpoint convention)."""
    return min(int(day // (365.0 / 12.0)), 11)


def cache_ok(files, cached_targets, targets):
    """A checkpoint-zonal cache is reusable if it was built for these target levels and carries every key."""
    return np.array_equal(cached_targets, targets) and all(k in files for k in CACHE_KEYS)


def checkpoint_zonal(R, targets, VG, out, spinup_days):
    """Monthly zonal means and eddy covariances from the 5-day checkpoints, cached in OUT.

    Also the band-mean cloud fraction (physics state 'cloud_fraction'), cloud liquid and ice
    mixing ratios (q_c, q_i) on the target pressures, and every snapshot's zonal-mean u
    ('snap_u', (nsnap, plev, lat)) and eddy heat flux [v'T'] ('snap_vT', same shape) with its day ('snap_day'), and 'nfin' (12, plev, lat): the fraction
    of the month's snapshots with data (T finite) in the band, so a level below ground in some
    snapshots can be masked (nfin < 1) instead of averaged in as zero."""
    cache = out / "checkpoint_zonal.npz"
    if cache.exists():
        z = np.load(cache)
        if cache_ok(z.files, z["targets"], targets):
            return {k: z[k] for k in z.files}
    from legoesm.grids.voronoi import create_voronoi_mesh, reconstruct_cell_velocity
    cks = sorted(glob.glob(str(R.dir / "checkpoint_day_*.npz")))
    cks = [c for c in cks if int(re.search(r"day_(\d+)", c).group(1)) > spinup_days]
    if not cks:
        raise FileNotFoundError("no checkpoints after spin-up")
    z0 = np.load(cks[0])
    nc = z0["T"].shape[0]
    level = int(round(np.log((nc - 2) / 10) / np.log(4)))
    mesh = create_voronoi_mesh(level)
    area = np.asarray(mesh.areaCell)
    assert area.size == nc
    latc = np.degrees(np.asarray(mesh.latCell))
    dl = R.lat[1] - R.lat[0]
    edges = np.concatenate([R.lat - dl / 2, [R.lat[-1] + dl / 2]])
    acc = {}
    cnt = np.zeros(12)
    snap_day, snap_u, snap_vT = [], [], []
    for f in cks:
        z = np.load(f)
        day = float(z["day"])
        mon = snapshot_month(day)
        ps = z["p_s"]
        pm = VG["A"][None, :] * VG["p0"] + VG["B"][None, :] * ps[:, None]
        pm = 0.5 * (pm[:, 1:] + pm[:, :-1])
        ue, vn = (np.asarray(x) for x in reconstruct_cell_velocity(z["u"], mesh))
        if ue.shape[0] != nc:
            ue, vn = ue.T, vn.T
        T = z["T"] if z["T"].shape[0] == nc else z["T"].T
        q = z["trc_q_v"] if z["trc_q_v"].shape[0] == nc else z["trc_q_v"].T
        cl, qc, qi = (z[k] if z[k].shape[0] == nc else z[k].T for k in ("physstate_cloud_fraction", "trc_q_c", "trc_q_i"))
        F = {"T": interp_columns(T, pm, targets), "u": interp_columns(ue, pm, targets),
             "v": interp_columns(vn, pm, targets), "q": interp_columns(q, pm, targets),
             "cl": interp_columns(cl, pm, targets), "qc": interp_columns(qc, pm, targets),
             "qi": interp_columns(qi, pm, targets)}
        bs = band_stats(latc, area, F, edges, [("v", "T"), ("u", "v")])
        snap_day.append(day)
        snap_u.append(bs["u"])
        snap_vT.append(bs["v*T"])
        bs["nfin"] = np.isfinite(bs["T"]).astype(float)
        # model-level band means (nominal pressure) for the lid plots
        ml = band_stats(latc, area, {"Tml": T, "uml": ue, "pml": pm}, edges, [])
        bs.update(ml)
        for k, v in bs.items():
            acc.setdefault(k, np.zeros((12,) + v.shape))
            acc[k][mon] += np.nan_to_num(v)
        cnt[mon] += 1
    res = {k: v / np.maximum(cnt, 1)[:, None, None] for k, v in acc.items()}
    res["count"] = cnt
    res["targets"] = targets
    res["snap_day"] = np.array(snap_day)
    res["snap_u"] = np.array(snap_u)
    res["snap_vT"] = np.array(snap_vT)
    np.savez(cache, **res)
    return res


def time_year_month(ds):
    """(year, month) arrays of a dataset's time axis, decoded or cdo's absolute 'day as %Y%m%d.%f'."""
    t = ds["time"]
    if np.issubdtype(t.dtype, np.datetime64) or hasattr(t.values.flat[0], "year"):
        return t.dt.year.values, t.dt.month.values
    units = t.attrs.get("units", "")
    if "%Y%m%d" not in units:
        raise ValueError(f"cannot decode time units {units!r}")
    v = np.asarray(t, float)
    return (v // 10000).astype(int), (v // 100 % 100).astype(int)


# --strict-ref Y0-Y1: the ERA5 1979 reference of every figure becomes the Y0-Y1 mean (avs.ERA5_REMAP for the
# monthly files; the daily statistics below averaged over the years, each year from STRICT_DAILY_ROOT).  None = off.
STRICT_DAILY_ROOT = None       # format string with {year}, e.g. ".../era5_my_1127/{year}"


def era5_daily_zonal(targets, root=ERA5_STRAT, year=1979):
    """Monthly ERA5 zonal means and eddy covariances of one year on target pressures from daily 2.5-deg fields.
    Under --strict-ref the 1979 request returns the mean over the reference years of the per-year statistics
    (eddy covariances formed in each year, then averaged; daily u with 29 Feb dropped)."""
    if avs.ERA5_REMAP is not None and STRICT_DAILY_ROOT is not None and year == 1979:
        y0, y1 = avs.year_span(avs.ERA5_REMAP[1]) if "-" in avs.ERA5_REMAP[1] else (int(avs.ERA5_REMAP[1]),) * 2
        recs = [_era5_daily_one(targets, STRICT_DAILY_ROOT.format(year=y), y) for y in range(y0, y1 + 1)]
        if any(r is None for r in recs):
            return None
        for r in recs:
            if r["u_daily"].shape[0] == 366:
                r["u_daily"] = np.delete(r["u_daily"], FEB29, axis=0)
        out = {k: np.mean([r[k] for r in recs], 0) for k in MY_DAILY}
        out["lat"], out["n_5day"] = recs[0]["lat"], recs[0]["n_5day"]
        return out
    return _era5_daily_one(targets, root, year)


def _era5_daily_one(targets, root, year):
    import xarray as xr
    fs = {k: pathlib.Path(root) / f"d{c}_{year}.nc" for k, c in (("T", 130), ("u", 131), ("v", 132))}
    if not all(f.exists() for f in fs.values()):
        avs.warn(f"ERA5 daily u/v/T {year} missing under {root}")
        return None
    D = {k: xr.open_dataset(f) for k, f in fs.items()}
    out = {}
    for k in ("T", "u", "v"):
        v = avs.dvar(D[k], {"T": "t", "u": "u", "v": "v"}[k])
        lev = [c for c in v.dims if c not in ("time", "lat", "lon")][0]
        pe = np.asarray(D[k][lev], float) * (100.0 if float(D[k][lev].max()) < 2000 else 1.0)
        idx = [int(np.flatnonzero(np.abs(pe - t) < 1.0)[0]) for t in targets]
        a = np.asarray(v.isel({lev: idx}), float)                       # (time, lev, lat, lon)
        lat = np.asarray(D[k].lat, float)
        if lat[0] > lat[-1]:
            a, lat = a[..., ::-1, :], lat[::-1]
        out[k] = a
        out["lat"] = lat
        out["month"] = time_year_month(D[k])[1]
    zm = {k: out[k].mean(-1) for k in ("T", "u", "v")}
    vT = ((out["v"] - zm["v"][..., None]) * (out["T"] - zm["T"][..., None])).mean(-1)
    uv = ((out["u"] - zm["u"][..., None]) * (out["v"] - zm["v"][..., None])).mean(-1)
    mon = out["month"]
    res = {k: np.stack([x[mon == m].mean(0) for m in range(1, 13)]) for k, x in
           (("T", zm["T"]), ("u", zm["u"]), ("v", zm["v"]), ("v*T", vT), ("u*v", uv))}
    res["lat"] = out["lat"]
    # 5-daily subsample (the model's checkpoint cadence) for the sampling-error check
    sub = np.arange(4, mon.size, 5)
    res["v*T_5day"] = np.stack([vT[sub][mon[sub] == m].mean(0) for m in range(1, 13)])
    res["u*v_5day"] = np.stack([uv[sub][mon[sub] == m].mean(0) for m in range(1, 13)])
    res["n_5day"] = np.array([int((mon[sub] == m).sum()) for m in range(1, 13)])
    res["u_daily"] = zm["u"]                  # (day, plev, lat) daily zonal-mean u, day index 0 = 1 Jan
    return res


def era5_cold_point(path):
    """(12, 2) monthly cold point (T [K], p [Pa]) of the 10S-10N cos-lat mean ERA5 profile in a monthly ta file
    (its own 1-deg latitudes and 37 levels); None if the file is absent."""
    import xarray as xr
    r, n = avs.remap_era5(pathlib.Path(path).parent, pathlib.Path(path).name)
    path = pathlib.Path(r) / n
    if not pathlib.Path(path).exists():
        return None
    d = xr.open_dataset(path)
    tv = avs.dvar(d, "t")
    lev = [c for c in tv.dims if c not in ("time", "lat", "lon")][0]
    pe = np.asarray(d[lev], float) * (100.0 if float(d[lev].max()) < 2000 else 1.0)
    el = np.asarray(d.lat, float)
    we = np.cos(np.deg2rad(el[np.abs(el) <= 10]))
    prof = (np.asarray(tv.mean("lon"), float)[:, :, np.abs(el) <= 10] * we).sum(-1) / we.sum()
    return np.array([cold_point(prof[m], pe) for m in range(12)])


# ------------------------------------------------------ multi-year ERA5 ----
MY_MONTHLY = (("T", "ta", "t", 1.0), ("u", "ua", "u", 1.0), ("q", "hus", "q", 1.0), ("o3", "o3", "o3", PPMV_PER_KGKG_O3))
MY_DAILY = ("T", "u", "v", "v*T", "u*v", "v*T_5day", "u*v_5day", "u_daily")
FEB29 = 59           # 0-based day index of 29 Feb in a leap year; dropped so every year has 365 days


def era5_year_record(year, root, root_strat, lat, plev, targets):
    """One ERA5 year as the suite reads ERA5 1979, by the same readers: monthly zonal means of T, u, q
    (specific humidity, kg/kg) and O3 (ppmv) on (plev, lat) via avs.era5_zonal_on_plev, the 10S-10N cold point
    via era5_cold_point, and the daily eddy statistics on targets via era5_daily_zonal (keys 'd:<name>';
    29 Feb dropped from 'd:u_daily').  root: ta/ua/hus monthly files; root_strat: o3 monthly and daily files.
    A missing file raises."""
    import types
    L = types.SimpleNamespace(lat=np.asarray(lat, float))
    rec = {"year": np.array(year), "lat": L.lat, "plev": np.asarray(plev, float), "targets": np.asarray(targets, float)}
    for k, fn, ev, sc in MY_MONTHLY:
        r = root_strat if k == "o3" else root
        a = avs.era5_zonal_on_plev(L, r, f"{fn}_mon_{year}.nc", ev, sc, rec["plev"])
        if a is None:
            raise FileNotFoundError(f"{r}/{fn}_mon_{year}.nc")
        rec[k] = a
    rec["cold_point"] = era5_cold_point(pathlib.Path(root) / f"ta_mon_{year}.nc")
    E = era5_daily_zonal(rec["targets"], root_strat, year=year)
    if E is None:
        raise FileNotFoundError(f"{root_strat}/d13[012]_{year}.nc")
    if not np.allclose(E["lat"], L.lat):
        raise ValueError(f"ERA5 daily latitudes of {year} differ from the model grid")
    if E["u_daily"].shape[0] == 366:
        E["u_daily"] = np.delete(E["u_daily"], FEB29, axis=0)
    if E["u_daily"].shape[0] != 365:
        raise ValueError(f"{year}: {E['u_daily'].shape[0]} days")
    for k in MY_DAILY:
        rec[f"d:{k}"] = E[k]
    return rec


def write_year_record(rec, cache_dir):
    p = pathlib.Path(cache_dir) / f"era5_strat_{int(rec['year'])}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **rec)
    return p


def era5_multiyear(cache_dir, years, lat, plev, targets):
    """Multi-year ERA5 reference from the per-year cache: {'years', 'per_year': {k: (nyear, ...)},
    'mean': {k}, 'sd': {k}} with sd the year-to-year sample standard deviation (ddof=1; NaN for one year).
    None (with a warning) if any year is missing; a record on other latitudes / levels raises."""
    recs = []
    for y in years:
        p = pathlib.Path(cache_dir) / f"era5_strat_{y}.npz"
        if not p.exists():
            avs.warn(f"multi-year ERA5 reference incomplete: {p} missing")
            return None
        z = np.load(p)
        for k, want in (("lat", lat), ("plev", plev), ("targets", targets)):
            if not np.array_equal(z[k], np.asarray(want, float)):
                raise ValueError(f"{p}: {k} differs from this run's")
        recs.append({k: z[k] for k in z.files})
    keys = [k for k in recs[0] if k not in ("year", "lat", "plev", "targets")]
    per = {k: np.stack([r[k] for r in recs]) for k in keys}
    return {"years": [int(r["year"]) for r in recs], "per_year": per,
            "mean": {k: v.mean(0) for k, v in per.items()},
            "sd": {k: (v.std(0, ddof=1) if v.shape[0] > 1 else np.full(v.shape[1:], np.nan)) for k, v in per.items()}}


def M_plev(R):
    """The pressure levels the multi-year cache is built on: the run's CMOR ta levels."""
    return R.plevs("ta")


def my_label(M):
    return f"ERA5 {M['years'][0]}-{M['years'][-1]} mean"


def my_scalar(S, key, model, era5_1979, per_year):
    """Summary keys for one headline: key = model - ERA5 1979 (or the ERA5 1979 value, model None) is kept as is;
    key+MY_mean = model - multi-year mean (or the mean), key+MY_sd = year-to-year sd, key+'__era5_1979_z' =
    (ERA5 1979 - mean) / sd.  per_year: the headline computed for each year the same way as for 1979."""
    v = np.asarray([np.nan if x is None else x for x in per_year], float)
    mu, sd = float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float("nan")
    S[key + MY + "_mean"] = mu if model is None else float(model - mu)
    S[key + MY + "_sd"] = sd
    S[key + MY + "_n"] = int(np.isfinite(v).sum())
    if era5_1979 is not None:
        S[key + "__era5_1979_z"] = float((era5_1979 - mu) / sd) if sd > 0 else float("nan")


_MYC = {}


def get_my(args, R, VG):
    """The multi-year ERA5 reference for this run's levels (None if switched off or incomplete), read once."""
    if str(args.era5_my).lower() == "none":
        return None
    y0, y1 = (int(x) for x in args.era5_my_years.split("-"))
    key = (str(args.era5_my), y0, y1, str(R.dir))
    if key not in _MYC:
        plev = R.plevs("ta")
        if not np.array_equal(R.plevs("hus"), plev):
            raise ValueError("ta and hus CMOR levels differ: the multi-year cache holds one level set")
        _MYC[key] = era5_multiyear(args.era5_my, range(y0, y1 + 1), R.lat, plev, plev[plev >= VG["p_top_mid"]])
    return _MYC[key]


def sd_years(a):
    """Year-to-year sample sd over axis 0 (ddof=1; NaN for a single year)."""
    a = np.asarray(a, float)
    return a.std(0, ddof=1) if a.shape[0] > 1 else np.full(a.shape[1:], np.nan)


def my_season(M, k, s):
    """(mean, sd) over the years of the season-mean of per-year field k (each (12, ...))."""
    a = np.stack([avs.season(x, s) for x in M["per_year"][k]])
    return a.mean(0), sd_years(a)


def my_note(M):
    return (f"multi-year reference {my_label(M)} ({len(M['years'])} years); +-1 sd = year-to-year sample sd; "
            "dots: legoESM within +-1 sd of the multi-year mean")


def stipple_within_sd(ax, lat, p_hpa, d, sd):
    """Dots where |d| <= sd: the model lies inside the ERA5 year-to-year +-1 sd range there."""
    ins = (np.abs(d) <= sd).astype(float)
    if ins.any():
        ax.contourf(lat, p_hpa, ins, levels=[0.5, 1.5], hatches=[".."], colors="none")


def ghg_series(manifest):
    """GHG mole fractions the run's radiation receives through 1979, and the CMIP6 input4MIPs global means."""
    from legoesm.forcing.external import GHGConfig, get_ghg_at_time
    g = manifest["config"]["resolved_physics"]["ghg"]
    kw = {k: v for k, v in g.items() if not k.startswith("__") and k in GHGConfig._fields}
    cfg = GHGConfig(**kw)
    days = np.arange(0.0, 365.0, 30.0)
    model = [get_ghg_at_time(cfg, float(d)) for d in days]
    keys = sorted(model[0].keys())
    res = {"config": {k: (v if not isinstance(v, float) else float(v)) for k, v in kw.items()},
           "model_1979": {k: [float(np.asarray(m[k])) for m in model] for k in keys}}
    import xarray as xr
    names = {"co2": "carbon_dioxide", "ch4": "methane", "n2o": "nitrous_oxide", "cfc11": "cfc11", "cfc12": "cfc12"}
    ref = {}
    for k, n in names.items():
        fs = glob.glob(f"{INPUT4MIPS}/mole_fraction_of_{n}_in_air_input4MIPs_GHGConcentrations_CMIP_*.nc")
        if not fs:
            continue
        d = xr.open_dataset(fs[0], decode_times=False)
        v = [x for x in d.data_vars if "mole_fraction" in x or x.lower() == n][0]
        a = d[v]
        if "sector" in a.dims:
            a = a.isel(sector=0)
        t = d["time"]
        units = t.attrs.get("units", "")
        yr = np.asarray(t, float)
        if "days since 0-1-1" in units or "days since 0000" in units:
            yr = yr / 365.2425          # mean Gregorian year: /365 drifts 1.3 years by 1979 (leap days)
        sel = (yr >= 1979) & (yr < 1980)
        ref[k] = {"value_1979": float(np.asarray(a)[sel].mean()), "units": a.attrs.get("units", "")}
    res["input4mips_1979_global_mean"] = ref
    return res


# ---------------------------------------------------------------- sections ----
def sec_lid(R, args, out, S, VG):
    plt = avs._plt()
    man = R.manifest()
    rc = man["config"]["resolved_config"]
    pm, pi = VG["p_mid"], VG["p_int"]
    zi = logp_height(pi)
    dz = -np.diff(zi)                     # interfaces run top to bottom
    dlnp = np.diff(np.log(pi))

    def band(lo, hi):
        s = (pm >= lo) & (pm < hi)
        return {"n_levels": int(s.sum()), "dz_km_mean": float(dz[s].mean() / 1e3) if s.any() else None,
                "dz_km_range": [float(dz[s].min() / 1e3), float(dz[s].max() / 1e3)] if s.any() else None,
                "dlnp_mean": float(dlnp[s].mean()) if s.any() else None}

    gwd = rc.get("gravity_wave_drag")
    plev = R.plevs("ta")
    above = [float(x) for x in plev if x < VG["p_top_mid"]]
    rep = {
        "vertical_coordinate": rc["grid"]["vertical_coord"], "n_levels": int(pm.size),
        "p_top_interface_hPa": VG["p_top_int"] / 100.0, "p_top_mid_level_hPa": VG["p_top_mid"] / 100.0,
        "z_top_interface_km_logp_H7km": float(zi[0] / 1e3),
        "levels": {"troposphere_p_gt_300hPa": band(30000.0, 2e5), "UTLS_300_70hPa": band(7000.0, 30000.0),
                   "stratosphere_p_lt_70hPa": band(0.0, 7000.0)},
        "sponge": {
            "rayleigh_friction": bool(rc.get("sponge_enabled")),
            "rayleigh_note": "sponge_enabled False: no Rayleigh friction on momentum",
            "top_layer_del2": {"layers": VG["n_sponge"], "factor": VG["sponge_factor"],
                               "acts_between_hPa": [VG["p_top_int"] / 100.0, (VG["p_sponge_bottom"] or 0) / 100.0],
                               "applied_to": "horizontal momentum (vector Laplacian) only; requires the base del2 coefficient > 0"},
            "dycore_a_h_scale": rc["dycore"].get("a_h_scale"),
            "gravity_wave_drag_scheme": gwd,
            "non_orographic_gravity_waves": False if gwd == "mcfarlane" else None,
        },
        "cmor_monthly_plev_above_model_top_hPa": [x / 100.0 for x in above],
        "assessment": [],
    }
    if VG["p_top_int"] >= 100.0:
        rep["assessment"].append(
            f"Lid at {VG['p_top_int'] / 100:.2f} hPa (between 1 and 10 hPa): a low top. Upward-propagating planetary "
            "and gravity waves are absorbed only by the 2-layer del2 sponge; reflection and a too-weak downward "
            "control of the polar vortex are possible and are checked in the figures.")
    if above:
        rep["assessment"].append(f"CMOR monthly levels {rep['cmor_monthly_plev_above_model_top_hPa']} hPa lie above the top "
                                 "model level and are extrapolated: they are excluded from every plot.")
    if gwd == "mcfarlane":
        rep["assessment"].append("Only orographic gravity-wave drag (McFarlane): nothing forces a QBO, and the "
                                 "summer/winter mesospheric drag that closes the stratospheric jets is missing.")
    try:
        rep["greenhouse_gases"] = ghg_series(man)
    except Exception as e:   # reported, never silent
        rep["greenhouse_gases"] = {"error": f"{type(e).__name__}: {e}"}
    rep["tracers"] = {
        "H2O": "prognostic (advected q_v; CLUBB/microphysics sources and sinks)",
        "O3": f"prescribed 3-D monthly zonal-mean from {rc.get('ozone_file')}, not advected, no chemistry",
        "CO2, CH4, N2O, CFC-11, CFC-12": "prescribed well-mixed global annual values (ghg source annual_file), not advected",
        "prognostic_chemistry": False,
    }
    json.dump(rep, open(out / "lid_and_sponge_report.json", "w"), indent=1, default=float)
    S["lid"] = {k: rep[k] for k in ("p_top_interface_hPa", "p_top_mid_level_hPa", "levels")}
    S["lid_assessment"] = rep["assessment"]
    # figure
    targets = np.array([p for p in plev if p >= VG["p_top_mid"]])
    C = checkpoint_zonal(R, targets, VG, out, args.spinup_days)
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    ax = axs[0, 0]
    ax.plot(dz / 1e3, pm / 100.0, "o-")
    for name, (lo, hi) in (("troposphere", (30000, 1.1e5)), ("UTLS", (7000, 30000)), ("stratosphere", (0, 7000))):
        ax.axhspan(max(lo, VG["p_top_mid"]) / 100.0, hi / 100.0, alpha=0.06)
        ax.text(0.98, np.sqrt(max(lo, VG["p_top_mid"]) * min(hi, 1e5)) / 100.0, name, ha="right", transform=ax.get_yaxis_transform(), fontsize=8)
    vaxis(ax, VG)
    ax.set_xlabel("layer thickness [km], log-pressure height H = 7 km")
    ax.set_title(f"Layer thickness, {pm.size} levels; top interface {VG['p_top_int'] / 100:.2f} hPa")
    lat = R.lat
    pml = np.nanmean(C["pml"], axis=(0, 2))           # nominal model-level pressure
    for key, un in (("uml", "m/s"), ("Tml", "K")):
        avs.record("sections", "lid_sponge_diagnostics", key, un, lat, {s: avs.season(C[key], s) for s in ("DJF", "JJA")}, p=pml,
                   note="model levels at their nominal (band- and year-mean) pressure; no reference")
    for j, (key, title, cmap, lev) in enumerate((("uml", "zonal-mean u [m/s], model levels", "RdBu_r", np.linspace(-60, 60, 25)),
                                                   ("Tml", "zonal-mean T [K], model levels", "RdYlBu_r", np.arange(180, 305, 5)))):
        for i, s in enumerate(("DJF", "JJA")):
            ax = axs[i, 1 + j]
            f = avs.season(C[key], s)
            pc = ax.contourf(lat, pml / 100.0, f, levels=lev, cmap=cmap, extend="both")
            vaxis(ax, VG, pmin=VG["p_top_mid"] * 0.99)
            ax.set_title(f"{s} {title}")
            fig.colorbar(pc, ax=ax)
    ax = axs[1, 0]
    for s, ls in (("DJF", "-"), ("JJA", "--")):
        vt = avs.season(C["v*T"], s)
        for la, col in ((60, "C0"), (-60, "C3")):
            i = int(np.argmin(np.abs(lat - la)))
            ax.plot(vt[:, i], targets / 100.0, ls, color=col, label=f"{s} {la:+d}")
    ax.axvline(0, color="k", lw=0.5)
    vaxis(ax, VG)
    ax.set_xlabel("eddy heat flux [v'T'] [K m/s]")
    ax.set_title("Eddy heat flux at 60N / 60S up to the lid (sponge shaded)")
    ax.legend(fontsize=8)
    fig.suptitle(f"{R.name}: model lid and sponge (grey band = top-layer del2 sponge, x{VG['sponge_factor']:.0f})")
    fig.subplots_adjust(hspace=0.3)
    S.setdefault("figures", []).append(avs.save(fig, out, "lid_sponge_diagnostics.png"))
    # reflection check numbers: wind and heat flux in the sponge vs one layer below
    ksp = targets < (VG["p_sponge_bottom"] or 0)
    if ksp.any():
        S["lid_u_max_in_sponge_DJF_NH"] = float(np.nanmax(avs.season(C["u"], "DJF")[ksp][:, lat > 40]))
        S["lid_u_max_in_sponge_JJA_SH"] = float(np.nanmax(avs.season(C["u"], "JJA")[ksp][:, lat < -40]))


def sec_strat(R, args, out, S, VG):
    plt = avs._plt()
    plev = R.plevs("ta")
    targets = np.array([p for p in plev if p >= VG["p_top_mid"]])
    C = checkpoint_zonal(R, targets, VG, out, args.spinup_days)
    E = era5_daily_zonal(targets, args.era5_strat)
    M = get_my(args, R, VG)
    lat = R.lat
    keep = plev >= VG["p_top_mid"]
    Tm = np.nanmean(R.mon("ta")[:, keep], -1)
    um = np.nanmean(R.mon("ua")[:, keep], -1)
    vm = np.nanmean(R.mon("va")[:, keep], -1)
    Te = avs.era5_zonal_on_plev(R, args.era5_1979, "ta_mon_1979.nc", "t", 1.0, plev[keep])
    ue = avs.era5_zonal_on_plev(R, args.era5_1979, "ua_mon_1979.nc", "u", 1.0, plev[keep])
    # below-ground mask (one for model and every ERA5 reference) on the plotted T and u; the TEM and the
    # heat-flux scatter use the unmasked fields (psi* is plotted from 300 hPa up, the scatter at 50 hPa)
    G = avs.ground_mask(R, plev[keep], args.era5_1979)
    Tg, ug, Teg, ueg = (avs.masked(x, G) for x in (Tm, um, Te, ue))
    PY = {} if M is None else {k: avs.masked(M["per_year"][k][:, :, keep], G) for k in ("T", "u")}   # (ny, 12, plev, lat)
    if M is not None:
        S["era5_multiyear_reference"] = {"label": my_label(M), "years": M["years"], "cache": str(args.era5_my),
                                         "sd": "year-to-year sample standard deviation (ddof=1)",
                                         "key_suffixes": {MY + "_mean": "model minus the multi-year mean (or, on an ERA5 key, the mean)",
                                                          MY + "_sd": "year-to-year sd of the ERA5 value", MY + "_n": "years used",
                                                          "__era5_1979_z": "(ERA5 1979 - multi-year mean) / sd"}}
    else:
        avs.warn("no multi-year ERA5 reference: stratospheric figures show ERA5 1979 only")
    for nm, m, o, un in (("T", Tg, Teg, "K"), ("u", ug, ueg, "m/s")):
        avs.record("sections", "stratosphere_overview", nm, un, lat, {s: avs.season(m, s) for s in ("DJF", "JJA")},
                   None if o is None else {s: avs.season(o, s) for s in ("DJF", "JJA")}, "ERA5 1979", p=plev[keep],
                   note=avs.BELOW_GROUND_NOTE, extra={"below_ground_mask": G.astype(int).tolist()})
        if M is not None:
            ms = {s: my_season({"per_year": PY}, nm, s) for s in ("DJF", "JJA")}
            avs.record("sections", "stratosphere_overview", nm + MY, un, lat, {s: avs.season(m, s) for s in ("DJF", "JJA")},
                       {s: ms[s][0] for s in ms}, my_label(M), p=plev[keep], ref_sd={s: ms[s][1] for s in ms},
                       note=avs.BELOW_GROUND_NOTE, extra={"below_ground_mask": G.astype(int).tolist()})
    psi_m, psi_e = {}, {}
    # rows: T DJF, T JJA, u DJF, u JJA (legoESM / ERA5 1979 / bias vs 1979 / bias vs multi-year mean), then
    # psi* DJF, JJA (legoESM / ERA5 1979 / w* profile / ERA5 multi-year mean psi*)
    fig, axs = plt.subplots(6, 4, figsize=(22, 27))
    for i, s in enumerate(("DJF", "JJA")):
        for j, (nm, m, o, name, key) in enumerate((("T", Tg, Teg, "T [K]", "strat_overview_T"), ("u", ug, ueg, "u [m/s]", "strat_overview_u"))):
            fsc = avs.FS.get(key)
            pcd = pcb = None
            dd = [] if o is None else [avs.season(m, s) - avs.season(o, s)]
            for jc, (f, t) in enumerate(((m, "legoESM"), (o, "ERA5 1979"))):
                ax = axs[2 * j + i, jc]
                if f is None:
                    ax.set_axis_off()
                    continue
                pcd = ax.contourf(lat, plev[keep] / 100.0, avs.season(f, s), levels=avs.FS.data_levels(key, 24), cmap=fsc.cmap, extend="both")
                vaxis(ax, VG)
                ax.set_title(f"{s} {t} {name}")
            ax = axs[2 * j + i, 2]
            if o is not None:
                pcb = ax.contourf(lat, plev[keep] / 100.0, avs.season(m, s) - avs.season(o, s), levels=avs.FS.bias_levels(key), cmap=fsc.bcmap, extend="both")
                vaxis(ax, VG)
                ax.set_title(f"{s} legoESM - ERA5 1979 {name}")
            else:
                ax.set_axis_off()
            ax = axs[2 * j + i, 3]
            if M is not None:
                mu, sd = my_season({"per_year": PY}, nm, s)
                d = avs.season(m, s) - mu
                dd.append(d)
                pcb = ax.contourf(lat, plev[keep] / 100.0, d, levels=avs.FS.bias_levels(key), cmap=fsc.bcmap, extend="both")
                stipple_within_sd(ax, lat, plev[keep] / 100.0, d, sd)
                vaxis(ax, VG)
                ax.set_title(f"{s} legoESM - {my_label(M)} {name}\n(dots: within +-1 year-to-year sd)", fontsize=10)
            else:
                ax.set_axis_off()
            avs.FS.record(key, [avs.season(x, s) for x in (m, o) if x is not None], dd)
            avs.FS.bars(fig, [(pcd, axs[2 * j + i, :2], name), (pcb, axs[2 * j + i, 2:], name)])
        # residual circulation
        vs, psi, ws = residual_circulation(avs.season(vm, s), avs.season(C["v*T"], s), avs.season(Tm, s), plev[keep], lat)
        S[f"bdc_wstar_tropics_70hPa_{s}_mm_s"] = float(np.nanmean(ws[np.argmin(np.abs(plev[keep] - 7000.0)), np.abs(lat) < 20]) * 1e3)
        psi_m[s] = psi / 1e9
        for jj, (P, lab) in enumerate(((psi, "legoESM"),)):
            ax = axs[4 + i, 0]
            pc = ax.contourf(lat, plev[keep] / 100.0, psi / 1e9, levels=avs.FS.data_levels("strat_psi_star"), cmap=avs.FS.get("strat_psi_star").cmap, extend="both")
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} residual streamfunction psi* [1e9 kg/s], legoESM")
            fig.colorbar(pc, ax=ax)
        ax = axs[4 + i, 1]
        if E is not None:
            ve = avs.season(np.stack([E["v"][k] for k in range(12)]), s)
            vse, psie, wse = residual_circulation(ve, avs.season(E["v*T"], s), avs.season(E["T"], s), targets, E["lat"])
            S[f"bdc_wstar_tropics_70hPa_{s}_mm_s_era5"] = float(np.nanmean(wse[np.argmin(np.abs(targets - 7000.0)), np.abs(E["lat"]) < 20]) * 1e3)
            psi_e[s] = psie / 1e9
            pc = ax.contourf(E["lat"], targets / 100.0, psie / 1e9, levels=avs.FS.data_levels("strat_psi_star"), cmap=avs.FS.get("strat_psi_star").cmap, extend="both")
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} residual streamfunction psi*, ERA5 1979")
            fig.colorbar(pc, ax=ax)
        else:
            ax.set_axis_off()
        if M is not None:      # the same TEM on each ERA5 year's daily statistics
            Y = [residual_circulation(avs.season(M["per_year"]["d:v"][y], s), avs.season(M["per_year"]["d:v*T"][y], s),
                                      avs.season(M["per_year"]["d:T"][y], s), targets, lat) for y in range(len(M["years"]))]
            k70 = np.argmin(np.abs(targets - 7000.0))
            my_scalar(S, f"bdc_wstar_tropics_70hPa_{s}_mm_s_era5", None, S.get(f"bdc_wstar_tropics_70hPa_{s}_mm_s_era5"),
                      [float(np.nanmean(y[2][k70, np.abs(lat) < 20]) * 1e3) for y in Y])
            ax = axs[4 + i, 3]
            pc = ax.contourf(lat, targets / 100.0, np.mean([y[1] for y in Y], 0) / 1e9, levels=avs.FS.data_levels("strat_psi_star"), cmap=avs.FS.get("strat_psi_star").cmap, extend="both")
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} residual streamfunction psi*, {my_label(M)}")
            fig.colorbar(pc, ax=ax)
        else:
            axs[4 + i, 3].set_axis_off()
        ax = axs[4 + i, 2]
        ax.plot(ws[:, np.abs(lat) < 20].mean(1) * 1e3, plev[keep] / 100.0, label="legoESM")
        if E is not None:
            ax.plot(wse[:, np.abs(E["lat"]) < 20].mean(1) * 1e3, targets / 100.0, "k", label="ERA5 1979")
        if M is not None:
            wy = np.array([y[2][:, np.abs(lat) < 20].mean(1) * 1e3 for y in Y])
            ax.plot(wy.mean(0), targets / 100.0, "g--", label=f"{my_label(M)} +-1 sd")
            ax.fill_betweenx(targets / 100.0, wy.mean(0) - sd_years(wy), wy.mean(0) + sd_years(wy), color="g", alpha=0.2, lw=0)
        ax.axvline(0, color="0.5", lw=0.5)
        vaxis(ax, VG, pmax=20000.0)
        ax.set_xlabel("tropical (20S-20N) w* [mm/s]")
        ax.set_title(f"{s} Brewer-Dobson upwelling")
        ax.legend()
    avs.record("sections", "stratosphere_overview", "psi_star", "1e9 kg/s", lat, psi_m, psi_e or None, "ERA5 1979 (daily, TEM)",
               p=plev[keep], ref_lat=None if E is None else E["lat"], ref_p=targets,
               note="plotted from 300 hPa up; model eddy flux from 5-day checkpoints, ERA5 from daily fields")
    fig.suptitle(f"{R.name}: stratosphere overview (sponge shaded; residual circulation from TEM with eddy fluxes from 5-day checkpoints)\n"
                 f"T and u: {avs.BELOW_GROUND_NOTE}" + ("" if M is None else f"\n{my_note(M)}"), y=0.998)
    fig.subplots_adjust(hspace=0.35, top=0.96)
    S.setdefault("figures", []).append(avs.save(fig, out, "stratosphere_overview.png"))

    # stratospheric winds (strat_winds.png): QBO check (row 0), zero-wind line at 60S (row 1, Eyring Fig. 2)
    # and 60N (row 2), and 5-day 10 hPa zonal-mean u at 60N / 60S against ERA5 daily (row 3)
    figw, axw = plt.subplots(4, 2, figsize=(13, 19))
    tr = np.abs(lat) <= 5
    sel = (plev[keep] <= 10000.0) & (plev[keep] >= 1000.0)
    for ax, (u, t) in zip(axw[0], ((um, "legoESM"), (ue, "ERA5 1979"))):
        if u is None:
            ax.set_axis_off()
            continue
        q = u[:, sel][:, :, tr].mean(-1).T
        pc = ax.contourf(np.arange(1, 13), plev[keep][sel] / 100.0, q, levels=np.linspace(-30, 30, 25), cmap="RdBu_r", extend="both")
        ax.contour(np.arange(1, 13), plev[keep][sel] / 100.0, q, levels=[0], colors="k")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_title(f"{t}: u 5S-5N [m/s] (QBO check)")
        ax.set_xlabel("month of 1979")
        ax.set_ylabel("hPa")
        figw.colorbar(pc, ax=ax)
    qm = um[:, sel][:, :, tr].mean(-1)
    S["qbo_u_5S5N_10_100hPa_min_max"] = [float(qm.min()), float(qm.max())]
    S["qbo_verdict"] = ("one simulated year cannot show a QBO period; with no non-orographic gravity-wave drag "
                        "no QBO forcing exists. Persistent easterlies or westerlies across all 12 months indicate its absence.")

    # Eyring Fig 1: polar cap temperature bias, winter and spring
    if Te is not None:
        # top row: the polar-cap profiles themselves (legoESM, ERA5 1979, multi-year mean +-1 sd); bottom row:
        # legoESM minus ERA5 1979 and minus the multi-year mean, with the ERA5 year-to-year +-1 sd around zero.
        # A level where any latitude of the cap is below ground is masked.
        fig, axs2 = plt.subplots(2, 4, figsize=(18, 10.5), sharey=True)
        for ax, ax0, (hem, s, lab) in zip(axs2[1], axs2[0], ((1, "DJF", "60-90N winter (DJF)"), (1, "MAM", "60-90N spring (MAM)"),
                                                             (-1, "JJA", "60-90S winter (JJA)"), (-1, "SON", "60-90S spring (SON)"))):
            mo = {"DJF": [1, 2, 12], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}[s]
            cap = (lat * hem) >= 60
            w = np.cos(np.deg2rad(lat[cap]))
            capm = lambda F: (F[[m - 1 for m in mo]].mean(0)[:, cap] * w).sum(1) / w.sum()
            bm, bo = capm(Tg), capm(Teg)
            ax0.plot(bm, plev[keep] / 100.0, "o-", label="legoESM")
            ax0.plot(bo, plev[keep] / 100.0, "ks-", ms=3, label="ERA5 1979")
            ax.plot(bm - bo, plev[keep] / 100.0, "o-", label="legoESM - ERA5 1979")
            k50 = int(np.argmin(np.abs(plev[keep] - 5000.0)))
            hs = 'N' if hem > 0 else 'S'
            S[f"polar_cap_T_bias_50hPa_{hs}_{s}"] = float(bm[k50] - bo[k50])
            if M is not None:
                by = np.array([capm(x) for x in PY["T"]])
                mu, sd = by.mean(0), sd_years(by)
                ax0.plot(mu, plev[keep] / 100.0, "g--", label=f"{my_label(M)} +-1 sd")
                ax0.fill_betweenx(plev[keep] / 100.0, mu - sd, mu + sd, color="g", alpha=0.2, lw=0)
                ax.plot(bm - mu, plev[keep] / 100.0, "g^-", ms=4, label=f"legoESM - {my_label(M)}")
                ax.fill_betweenx(plev[keep] / 100.0, -sd, sd, color="g", alpha=0.2, lw=0, label="ERA5 year-to-year +-1 sd")
                my_scalar(S, f"polar_cap_T_bias_50hPa_{hs}_{s}", float(bm[k50]), float(bo[k50]), by[:, k50])
            vaxis(ax0, VG)
            ax0.set_title(f"{lab}: T [K]")
            ax0.legend(fontsize=8)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_xlim(-25, 25)
            vaxis(ax, VG)
            ax.set_title(lab)
            ax.set_xlabel("legoESM - ERA5 [K]")
            ax.legend(fontsize=7)
        fig.suptitle(f"{R.name}: polar-cap temperature, legoESM and ERA5 (top) and their difference (bottom; Eyring et al. 2006, Fig. 1); sponge shaded\n"
                     f"references: ERA5 1979" + ("" if M is None else f" and {my_label(M)} with +-1 year-to-year sd (green)") +
                     "; levels with any below-ground latitude in the cap are masked")
        S["figures"].append(avs.save(fig, out, "polar_cap_bias.png"))

    for row, (hs, c), order, names in ((1, ("S", -60), [6, 7, 8, 9, 10, 11, 0, 1], ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb"]),
                                         (2, ("N", 60), [9, 10, 11, 0, 1, 2, 3, 4], ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"])):
        i60 = np.abs(lat - c) <= 2.5
        for ax, (u, t) in zip(axw[row], ((um, "legoESM"), (ue, "ERA5 1979"))):
            if u is None:
                ax.set_axis_off()
                continue
            z = u[:, :, i60].mean(-1).T                                   # (plev, month)
            pc = ax.contourf(np.arange(len(order)), plev[keep] / 100.0, z[:, order], levels=np.linspace(-40, 80, 25), cmap="RdBu_r", extend="both")
            ax.contour(np.arange(len(order)), plev[keep] / 100.0, z[:, order], levels=[0], colors="k", linewidths=2)
            ttl = f"{t}: u at 60{hs} [m/s], zero line bold (Eyring Fig. 2)"
            if M is not None and t != "legoESM":
                zy = PY["u"][..., i60].mean(-1)                           # (ny, 12, plev)
                ax.contour(np.arange(len(order)), plev[keep] / 100.0, zy.mean(0).T[:, order], levels=[0], colors="g", linewidths=2, linestyles="--")
                ttl += f"\ngreen dashed: zero line of {my_label(M)}"
            ax.set_xticks(np.arange(len(order)))
            ax.set_xticklabels(names)
            vaxis(ax, VG, pmax=20000.0)
            ax.set_title(ttl, fontsize=10)
            figw.colorbar(pc, ax=ax)
            for pl in (1000.0, 2000.0, 5000.0):
                k = int(np.argmin(np.abs(plev[keep] - pl)))
                key = f"zero_wind_60{hs}_{int(pl / 100)}hPa_month_{'model' if t == 'legoESM' else 'era5'}"
                S[key] = zero_crossing_month(z[k, order], order)
                if M is not None and t != "legoESM":
                    my_scalar(S, key, None, S[key], [zero_crossing_month(zy[y, :, k][order], order) for y in range(zy.shape[0])])
        if hs == "S":      # zonal-mean u at 60S, 10 and 50 hPa, winter and spring
            for pl in (1000.0, 5000.0):
                k = int(np.argmin(np.abs(plev[keep] - pl)))
                for s, mos in (("JJA", [5, 6, 7]), ("SON", [8, 9, 10])):        # 0-based months
                    key = f"u_60S_{int(pl / 100)}hPa_{s}"
                    S[key + "_model"] = float(um[mos].mean(0)[k, i60].mean())
                    if ue is not None:
                        S[key + "_era5"] = float(ue[mos].mean(0)[k, i60].mean())
                        if M is not None:
                            my_scalar(S, key + "_era5", None, S[key + "_era5"], [float(x[mos].mean(0)[k, i60].mean()) for x in PY["u"]])
    # 10 hPa zonal-mean u at 60N / 60S: each 5-day checkpoint against ERA5 daily means
    k10 = int(np.argmin(np.abs(targets - 1000.0)))
    assert abs(targets[k10] - 1000.0) < 1.0, targets[k10]
    in_sp = VG["p_sponge_bottom"] is not None and 1000.0 <= VG["p_sponge_bottom"]
    sp_txt = (f"10 hPa lies {'inside' if in_sp else 'below'} the model's top sponge "
              f"(sponge {VG['p_top_int'] / 100:.1f}-{(VG['p_sponge_bottom'] or 0) / 100:.1f} hPa)")
    for ax, (hs, c) in zip(axw[3], (("N", 60), ("S", -60))):
        i60 = np.abs(lat - c) <= 2.5
        um_t = C["snap_u"][:, k10][:, i60].mean(-1)
        ax.plot(C["snap_day"], um_t, "o-", ms=3, label="legoESM, 5-day checkpoints")
        if E is not None:
            ie = np.abs(E["lat"] - c) <= 2.5
            ut = E["u_daily"][:, k10][:, ie].mean(-1)
            ax.plot(np.arange(ut.size) + 0.5, ut, "k-", lw=0.8, label="ERA5 1979 daily mean")
        if M is not None:
            uy = M["per_year"]["d:u_daily"][:, :, k10][..., i60].mean(-1)          # (ny, 365)
            dd = np.arange(uy.shape[1]) + 0.5
            ax.fill_between(dd, uy.mean(0) - sd_years(uy), uy.mean(0) + sd_years(uy), color="g", alpha=0.25, lw=0,
                            label=f"{my_label(M)} +-1 sd (29 Feb dropped)")
            ax.plot(dd, uy.mean(0), "g-", lw=0.8)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel("day of 1979")
        ax.set_ylabel("m/s")
        ax.set_title(f"zonal-mean u at 10 hPa, 60{hs}", fontsize=10)
        ax.legend(fontsize=8)
    figw.suptitle(f"{R.name}: stratospheric winds, one year (one winter per hemisphere); monthly means except the bottom row.\n{sp_txt}"
                  + ("" if M is None else f"\nmulti-year reference {my_label(M)} in green (QBO row: ERA5 1979 only, the QBO phase averages out)"), y=0.995)
    figw.subplots_adjust(hspace=0.35, top=0.94)
    S["figures"].append(avs.save(figw, out, "strat_winds.png"))

    # Eyring Fig 3: 100 hPa heat flux vs 50 hPa polar cap temperature
    sec_heatflux(R, args, out, S, C, targets, Tm, plev[keep])
    # tropospheric eddy fluxes and clouds from the same checkpoint cache
    eddy_cloud_sections(R, args, out, S, C, E, targets, VG)


def zero_crossing_month(series, order):
    """Fractional month index (1 = Jan, 13+ wraps) where westerlies first turn easterly after July; None if never."""
    for j in range(1, len(series)):
        if series[j - 1] > 0 >= series[j]:
            f = series[j - 1] / (series[j - 1] - series[j])
            m = order[j - 1] + f + 1.0
            return float(m if m >= 7 else m + 12)
    return None


def sec_heatflux(R, args, out, S, C, targets, Tm, plev):
    import xarray as xr
    plt = avs._plt()
    lat = R.lat
    k100 = int(np.argmin(np.abs(targets - 10000.0)))
    k50 = int(np.argmin(np.abs(plev - 5000.0)))

    def capmean(f, lo, hi):
        s = (lat >= lo) & (lat <= hi)
        w = np.cos(np.deg2rad(lat[s]))
        return float((f[..., s] * w).sum(-1) / w.sum())

    model = {"NH": (np.mean([capmean(C["v*T"][m, k100], 40, 80) for m in (0, 1)]),
                    np.mean([capmean(Tm[m, k50], 60, 90) for m in (1, 2)])),
             "SH": (np.mean([capmean(C["v*T"][m, k100], -80, -40) for m in (6, 7)]),
                    np.mean([capmean(Tm[m, k50], -90, -60) for m in (7, 8)]))}
    S["heatflux_model"] = {h: {"vT_100hPa": a, "T_50hPa": b} for h, (a, b) in model.items()}
    era = {"NH": [], "SH": []}
    p1 = pathlib.Path(args.era5_strat) / "h132_100hPa_winters_1979-1999.nc"
    p2 = pathlib.Path(args.era5_strat) / "h130_100hPa_winters_1979-1999.nc"
    p3 = pathlib.Path(args.era5_strat) / "t50_mon_1979-1999.nc"
    if p1.exists() and p2.exists() and p3.exists():
        V, T, T50 = xr.open_dataset(p1), xr.open_dataset(p2), xr.open_dataset(p3)
        v = np.asarray(avs.dvar(V, "v"), float).squeeze()
        t = np.asarray(avs.dvar(T, "t"), float).squeeze()
        la = np.asarray(V.lat, float)
        vT = ((v - v.mean(-1, keepdims=True)) * (t - t.mean(-1, keepdims=True))).mean(-1)   # (time, lat)
        yrs, mos = time_year_month(V)
        t50 = np.asarray(avs.dvar(T50, "t"), float).squeeze().mean(-1)
        la50 = np.asarray(T50.lat, float)
        y50, m50 = time_year_month(T50)

        def cap(f, la_, lo, hi):
            s = (la_ >= lo) & (la_ <= hi)
            w = np.cos(np.deg2rad(la_[s]))
            return (f[..., s] * w).sum(-1) / w.sum()

        for y in range(1979, 2000):
            sn = (yrs == y) & np.isin(mos, [1, 2])
            ss = (yrs == y) & np.isin(mos, [7, 8])
            era["NH"].append((float(cap(vT[sn], la, 40, 80).mean()), float(cap(t50[(y50 == y) & np.isin(m50, [2, 3])], la50, 60, 90).mean())))
            era["SH"].append((float(cap(vT[ss], la, -80, -40).mean()), float(cap(t50[(y50 == y) & np.isin(m50, [8, 9])], la50, -90, -60).mean())))
        S["heatflux_era5_1979"] = {h: {"vT_100hPa": era[h][0][0], "T_50hPa": era[h][0][1]} for h in era}
    else:
        avs.warn("ERA5 1979-1999 winter heat-flux files missing: scatter shows legoESM only")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, h, lab in ((axs[0], "NH", "NH: v'T' 100 hPa 40-80N (Jan-Feb) vs T 50 hPa 60-90N (Feb-Mar)"),
                       (axs[1], "SH", "SH: v'T' 100 hPa 40-80S (Jul-Aug) vs T 50 hPa 60-90S (Aug-Sep)")):
        if era[h]:
            x, y = np.array(era[h]).T
            ax.plot(x, y, "ko", ms=4, label="ERA5 1979-1999")
            c = np.polyfit(x, y, 1)
            xx = np.linspace(min(x.min(), model[h][0]), max(x.max(), model[h][0]), 10)
            ax.plot(xx, np.polyval(c, xx), "k--", lw=0.8, label=f"ERA5 fit, slope {c[0]:.2f} K per K m/s")
            ax.plot(x[0], y[0], "ks", mfc="none", ms=10, label="ERA5 1979")
            S[f"heatflux_era5_slope_{h}"] = float(c[0])
        ax.plot(*model[h], "r*", ms=16, label="legoESM 1979 (5-day sampling)")
        ax.set_xlabel("eddy heat flux [K m/s]")
        ax.set_ylabel("polar cap T [K]")
        ax.set_title(lab, fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle(f"{R.name}: wave forcing vs polar temperature (Eyring et al. 2006, Fig. 3)")
    S["figures"].append(avs.save(fig, out, "heatflux_scatter.png"))


CLOUD_KIND_TEXT = {
    "total": "total cloud fraction recomputed offline from the 5-day checkpoints with the model's cloud scheme (liquid + ice + deep convective; snow excluded)",
    "liquid_only": "liquid (CLUBB) cloud fraction only (NOT the total cloud fraction; ice cloud excluded; not comparable to ERA5 above the boundary layer)"}


def total_cloud_fraction(out, C):
    """(12, plev, lat) total cloud fraction from OUT/cloudfrac_total_zonal.npz (offline recomputation), masked
    where any snapshot of the month was below ground; None if the file is absent.  Refuses a file whose
    levels, latitudes or month counts differ from the checkpoint cache."""
    p = pathlib.Path(out) / "cloudfrac_total_zonal.npz"
    if not p.exists():
        return None
    z = np.load(p)
    t = z["cl_total"]
    if not (np.array_equal(z["targets"], C["targets"]) and t.shape == C["cl"].shape and np.array_equal(z["count"], C["count"])):
        raise ValueError(f"{p}: levels / shape / month counts differ from checkpoint_zonal.npz")
    return np.where((z["nfin"] < 1.0) | (C["nfin"] < 1.0), np.nan, t)


def eddy_cloud_sections(R, args, out, S, C, E, targets, VG):
    """sections_eddy_cloud.png: latitude x pressure [v'T'] and [u'v'] (DJF, JJA) and cloud fraction,
    cloud liquid and cloud ice (annual): legoESM, ERA5 1979 and their difference.

    Model: checkpoint cache (zonal deviations within 2.5-degree bands at each 5-day snapshot,
    so transient plus stationary eddies).  ERA5: every 5th daily mean of 1979 (the same
    sampling cadence), and the monthly-mean cloud fields cc / clwc / ciwc on pressure levels.
    A month in which a level was below ground in any snapshot is masked, not averaged as zero."""
    from matplotlib.ticker import MaxNLocator
    plt = avs._plt()
    lat = R.lat
    if C["count"].min() < 1:
        raise RuntimeError(f"a month has no checkpoint: counts {C['count']}")
    # model: a month with a level below ground in any snapshot; both: the zonal below-ground mask (avs.ground_mask)
    G = avs.ground_mask(R, targets, args.era5_1979)
    miss = (C["nfin"] < 1.0) | G[None]
    TF = total_cloud_fraction(out, C)
    cl_kind = "total" if TF is not None else "liquid_only"

    def masked(x):
        return np.where(miss, np.nan, x)

    rows = []
    for key, ekey, name, units in (("v*T", "v*T_5day", "v'T'", "K m/s"), ("u*v", "u*v_5day", "u'v'", "m2 s-2")):
        for s in ("DJF", "JJA"):
            rows.append((key, s, name, units, avs.season(masked(C[key]), s), None if E is None else avs.season(avs.masked(E[ekey], G), s), "sym"))
    # NOTE the model's checkpointed 'cloud_fraction' is the CLUBB (PDF, liquid) cloud fraction published by the
    # turbulence scheme, not the total cloud fraction radiation uses (no ice / cirrus cloud): it is labelled so
    for key, fn, ev, name, units, sc in (("cl", "cc_mon_1979.nc", "cc", "cloud fraction", "%", 100.0),
                                         ("qc", "clwc_mon_1979.nc", "clwc", "cloud liquid water", "mg/kg", 1e6),
                                         ("qi", "ciwc_mon_1979.nc", "ciwc", "cloud ice water", "mg/kg", 1e6)):
        o = avs.masked(avs.era5_zonal_on_plev(R, args.era5_1979, fn, ev, sc, targets), G)
        mf = masked(TF) if (key == "cl" and TF is not None) else masked(C[key])
        rows.append((key, "ANN", name, units, avs.season(mf * sc, "ANN"), None if o is None else avs.season(o, "ANN"), "pos"))
    fig, axs = plt.subplots(len(rows), 3, figsize=(17, 3.9 * len(rows)))
    FK = {"v*T": "eddy_vT", "u*v": "eddy_uv", "cl": "eddy_cl", "qc": "eddy_qc", "qi": "eddy_qi"}
    for key in FK:      # one fixed colour scale per quantity (both seasons), figure_scales; fluxes measured below 100 hPa
        sel = [x for x in rows if x[0] == key]
        tro = (targets >= 10000.0) if key in ("v*T", "u*v") else slice(None)
        avs.FS.record(FK[key], [x[k][tro] for x in sel for k in (4, 5) if x[k] is not None], [(x[4] - x[5])[tro] for x in sel if x[5] is not None])
    for r, (key, s, name, units, m, o, kind) in enumerate(rows):
        fsc = avs.FS.get(FK[key])
        lev = avs.FS.data_levels(FK[key])
        cmap = fsc.cmap
        pcd = pcb = None
        for c, (f, t) in enumerate(((m, "legoESM"), (o, "ERA5 1979"))):
            ax = axs[r, c]
            if f is None:
                ax.text(0.5, 0.5, "ERA5 1979 field not available", ha="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            pcd = ax.contourf(lat, targets / 100.0, f, levels=lev, cmap=cmap, extend="both")
            vaxis(ax, VG, pmin=None if kind == "sym" else 10000.0)
            mnote = "" if not (key == "cl" and c == 0) else (
                "\nmodel: liquid (CLUBB) cloud fraction only - not comparable to ERA5 total\ncloud fraction above the boundary layer"
                if TF is None else "\nmodel: total cloud fraction recomputed offline from 5-day checkpoints\nwith the model's cloud scheme; snow excluded (contours: liquid-only, %)")
            if key == "cl" and c == 0 and TF is not None:   # the old liquid-only field as thin contours
                cs = ax.contour(lat, targets / 100.0, avs.season(masked(C["cl"]) * 100.0, "ANN"), levels=[5, 10, 20, 30], colors="k", linewidths=0.6)
                ax.clabel(cs, fontsize=6, fmt="%d")
            ax.set_title(f"{s} {t}: {name} [{units}]{mnote}", fontsize=9)
        ax = axs[r, 2]
        if o is None:
            ax.set_axis_off()
        else:
            pcb = ax.contourf(lat, targets / 100.0, m - o, levels=avs.FS.bias_levels(FK[key], 16), cmap=fsc.bcmap, extend="both")
            vaxis(ax, VG, pmin=None if kind == "sym" else 10000.0)
            ax.set_title(f"{s} legoESM - ERA5 1979: {name} [{units}]" + (("\n(liquid-only model fraction minus ERA5 total)" if TF is None else "\n(model total, offline, minus ERA5 total)") if key == "cl" else ""), fontsize=9)
        avs.FS.bars(fig, [(pcd, axs[r, :2], units), (pcb, axs[r, 2:3], units)])
    for a in axs[-1]:
        a.set_xlabel("latitude")
    for key, nm in (("v*T", "vT"), ("u*v", "uv"), ("cl", "cl"), ("qc", "clw"), ("qi", "cli")):
        sel = [x for x in rows if x[0] == key]
        avs.record("sections", "sections_eddy_cloud", nm, sel[0][3], lat, {x[1]: x[4] for x in sel},
                   None if any(x[5] is None for x in sel) else {x[1]: x[5] for x in sel},
                   "ERA5 1979, every 5th daily mean" if key in ("v*T", "u*v") else "ERA5 1979 monthly means", p=targets,
                   extra={"cloud_fraction_kind": cl_kind,
                          "cloud_fraction_definition": CLOUD_KIND_TEXT[cl_kind]} if key == "cl" else None)
    n5 = "" if E is None else f", ERA5 every 5th daily mean ({np.mean(E['n_5day']):.1f} per month)"
    fig.suptitle(f"{R.name}: eddy fluxes and clouds, 1979, latitude x pressure.\n"
                 f"Eddy fluxes: zonal deviations at each snapshot = transient + stationary eddies; legoESM from instantaneous "
                 f"5-day checkpoints ({np.mean(C['count']):.1f} per month){n5}.\n"
                 f"Clouds: legoESM {CLOUD_KIND_TEXT[cl_kind]}, and grid-mean cloud liquid / ice (layer values interpolated in log p to pressure levels, 5-day snapshots) "
                 "against ERA5 cc / clwc / ciwc monthly means.\nModel and reanalysis cloud definitions differ (ERA5 cloud water excludes rain and snow); "
                 "masked where a level lies below ground in any model snapshot, and on both sides where " + avs.BELOW_GROUND_NOTE.split(": ", 1)[1]
                 + ". ERA5 1979 only (tropospheric).", y=0.997, fontsize=10)
    fig.subplots_adjust(hspace=0.4, top=0.94)
    S.setdefault("figures", []).append(avs.save(fig, out, "sections_eddy_cloud.png"))


def sec_eddycloud(R, args, out, S, VG):
    """Only sections_eddy_cloud.png (it is also drawn by 'strat'); for re-rendering it alone."""
    plev = R.plevs("ta")
    targets = np.array([p for p in plev if p >= VG["p_top_mid"]])
    C = checkpoint_zonal(R, targets, VG, out, args.spinup_days)
    eddy_cloud_sections(R, args, out, S, C, era5_daily_zonal(targets, args.era5_strat), targets, VG)


def sec_utls(R, args, out, S, VG):
    plt = avs._plt()
    plev = R.plevs("ta")
    lat = R.lat
    sel = (plev <= 40000.0) & (plev >= 3000.0)
    T = np.nanmean(R.mon("ta"), -1)
    u = np.nanmean(R.mon("ua"), -1)
    Te = avs.era5_zonal_on_plev(R, args.era5_1979, "ta_mon_1979.nc", "t", 1.0, plev)
    ue = avs.era5_zonal_on_plev(R, args.era5_1979, "ua_mon_1979.nc", "u", 1.0, plev)

    def n2(Tz):
        th = Tz * (constants.p_ref / plev[None, :, None]) ** constants.kappa
        dth = np.gradient(th, plev, axis=1)
        return -(constants.g ** 2 * plev[None, :, None]) / (constants.R_d * Tz * th) * dth

    N2m = n2(T)
    N2e = None if Te is None else n2(Te)
    M = get_my(args, R, VG)
    # below-ground mask on the plotted fields (none of 400-30 hPa is masked on this grid; applied for uniformity);
    # the tropopause is found per column from the unmasked profiles
    G = avs.ground_mask(R, plev, args.era5_1979)
    Tg, ug, Teg, ueg, N2mg, N2eg = (avs.masked(x, G) for x in (T, u, Te, ue, N2m, N2e))
    PY = {} if M is None else {"T": avs.masked(M["per_year"]["T"], G), "u": avs.masked(M["per_year"]["u"], G),
                               "N2": avs.masked(np.stack([n2(x) for x in M["per_year"]["T"]]), G)}
    for nm, m, o, un, sc in (("T", Tg, Teg, "K", 1.0), ("u", ug, ueg, "m/s", 1.0), ("N2", N2mg, N2eg, "1e-4 s-2", 1e4)):
        avs.record("sections", "utls_diagnostics", nm, un, lat, {s: avs.season(m, s)[sel] * sc for s in ("DJF", "JJA")},
                   None if o is None else {s: avs.season(o, s)[sel] * sc for s in ("DJF", "JJA")}, "ERA5 1979", p=plev[sel])
        if M is not None:
            ms = {s: my_season({"per_year": PY}, nm, s) for s in ("DJF", "JJA")}
            avs.record("sections", "utls_diagnostics", nm + MY, un, lat, {s: avs.season(m, s)[sel] * sc for s in ("DJF", "JJA")},
                       {s: ms[s][0][sel] * sc for s in ms}, my_label(M), p=plev[sel], ref_sd={s: ms[s][1][sel] * sc for s in ms})
    # WMO tropopause per column of the seasonal-mean maps, then zonal mean
    Tmap = R.mon("ta")
    tp = {}
    for s in ("DJF", "JJA", "ANN"):
        ts = avs.season(Tmap, s)
        tp[s] = np.array([[wmo_tropopause(ts[:, i, j], plev) for j in range(ts.shape[2])] for i in range(ts.shape[1])])
    tpe = {}
    if Te is not None:
        for s in ("DJF", "JJA", "ANN"):
            ts = avs.season(Te, s)
            tpe[s] = np.array([wmo_tropopause(ts[:, i], plev) for i in range(ts.shape[1])])
    tpy = {}
    if M is not None:      # the same WMO search on each ERA5 year's zonal-mean seasonal profiles
        for s in ("DJF", "JJA", "ANN"):
            tpy[s] = np.array([[wmo_tropopause(avs.season(x, s)[:, i], plev) for i in range(lat.size)] for x in M["per_year"]["T"]])
    # rows: T, u, N² for DJF then JJA; columns legoESM / ERA5 1979 (one shared colour scale) / bias vs 1979 /
    # bias vs the multi-year mean (dots: within +-1 year-to-year sd)
    from matplotlib.ticker import MaxNLocator
    fig, axs = plt.subplots(6, 4, figsize=(22, 26))
    for i, s in enumerate(("DJF", "JJA")):
        for j, (nm, m, o, name, fkey) in enumerate((("T", Tg, Teg, "T [K]", "utls_T"), ("u", ug, ueg, "u [m/s]", "utls_u"),
                                                    ("N2", N2mg * 1e4, None if N2eg is None else N2eg * 1e4, "N² [1e-4 s-2]", "utls_N2"))):
            f = avs.season(m, s)
            fo = None if o is None else avs.season(o, s)
            fsc, lev = avs.FS.get(fkey), avs.FS.data_levels(fkey)
            cmap, dlev = fsc.bcmap, avs.FS.bias_levels(fkey)
            dd = [] if fo is None else [(f - fo)[sel]]
            pcd = pcb = None
            for jc, (ff, t, tpl) in enumerate(((f, "legoESM", np.nanmean(tp[s], 1)), (fo, "ERA5 1979", tpe.get(s)))):
                ax = axs[3 * i + j, jc]
                if ff is None:
                    ax.set_axis_off()
                    continue
                pc = pcd = ax.contourf(lat, plev[sel] / 100.0, ff[sel], levels=lev, cmap=fsc.cmap, extend="both")
                if tpl is not None:
                    ax.plot(lat, tpl / 100.0, "w-", lw=2, label="WMO tropopause")
                ax.set_yscale("log")
                ax.set_ylim(400, 30)
                ax.set_title(f"{s} {t} {name}")
            ax = axs[3 * i + j, 2]
            if o is not None:
                pcb = ax.contourf(lat, plev[sel] / 100.0, (f - avs.season(o, s))[sel], levels=dlev, cmap=cmap, extend="both")
                ax.plot(lat, np.nanmean(tp[s], 1) / 100.0, "k-", lw=1.5, label="legoESM")
                if tpe:
                    ax.plot(lat, tpe[s] / 100.0, "k--", lw=1.5, label="ERA5 1979")
                ax.set_yscale("log")
                ax.set_ylim(400, 30)
                ax.set_title(f"{s} legoESM - ERA5 1979 {name}\ntropopause solid model, dashed ERA5 1979", fontsize=9)
            else:
                ax.set_axis_off()
            ax = axs[3 * i + j, 3]
            if M is not None:
                sc = 1e4 if nm == "N2" else 1.0
                mu, sd = my_season({"per_year": PY}, nm, s)
                d = f - mu * sc
                dd.append(d[sel])
                pcb = ax.contourf(lat, plev[sel] / 100.0, d[sel], levels=dlev, cmap=cmap, extend="both")
                stipple_within_sd(ax, lat, plev[sel] / 100.0, d[sel], sd[sel] * sc)
                ax.plot(lat, np.nanmean(tp[s], 1) / 100.0, "k-", lw=1.5)
                ax.plot(lat, np.nanmean(tpy[s], 0) / 100.0, "g--", lw=1.5)
                ax.set_yscale("log")
                ax.set_ylim(400, 30)
                ax.set_title(f"{s} legoESM - {my_label(M)} {name}\ngreen dashed: multi-year tropopause; dots: within +-1 sd", fontsize=9)
            else:
                ax.set_axis_off()
            avs.FS.record(fkey, [x[sel] for x in (f, fo) if x is not None], dd)
            avs.FS.bars(fig, [(pcd, axs[3 * i + j, :2], None), (pcb, axs[3 * i + j, 2:], None)])
    for a in axs[:, 0]:
        a.set_ylabel("hPa")
    fig.suptitle(f"{R.name}: upper troposphere / lower stratosphere (400-30 hPa)" + ("" if M is None else f"\n{my_note(M)}"), y=0.995)
    fig.subplots_adjust(hspace=0.4, top=0.95)
    S.setdefault("figures", []).append(avs.save(fig, out, "utls_diagnostics.png"))
    trop = np.abs(lat) <= 20
    S["tropopause_hPa_tropics_ANN_model"] = float(np.nanmean(tp["ANN"][trop]) / 100.0)
    if tpe:
        S["tropopause_hPa_tropics_ANN_era5"] = float(np.nanmean(tpe["ANN"][trop]) / 100.0)
        ext = np.abs(lat) >= 40
        S["tropopause_hPa_extratropics_ANN_model"] = float(np.nanmean(tp["ANN"][ext]) / 100.0)
        S["tropopause_hPa_extratropics_ANN_era5"] = float(np.nanmean(tpe["ANN"][ext]) / 100.0)
        if M is not None:
            for nm, sl in (("tropics", trop), ("extratropics", ext)):
                key = f"tropopause_hPa_{nm}_ANN_era5"
                my_scalar(S, key, None, S[key], [float(np.nanmean(x[sl]) / 100.0) for x in tpy["ANN"]])
    # cold point and 100 hPa water vapour annual cycle, 10S-10N
    targets = np.array([p for p in plev if p >= VG["p_top_mid"]])
    C = checkpoint_zonal(R, targets, VG, out, args.spinup_days)
    eq = np.abs(lat) <= 10
    w = np.cos(np.deg2rad(lat[eq]))
    cpm = []
    for m in range(12):
        prof = (C["Tml"][m][:, eq] * w).sum(1) / w.sum()
        pp = (C["pml"][m][:, eq] * w).sum(1) / w.sum()
        cpm.append(cold_point(prof, pp))
    cpm = np.array(cpm)
    hus = np.nanmean(R.mon("hus"), -1)
    k100 = int(np.argmin(np.abs(plev - 10000.0)))
    h100 = (hus[:, k100][:, eq] * w).sum(1) / w.sum() * PPMV_PER_KGKG_H2O
    S["cold_point_T_annual_model"] = float(cpm[:, 0].mean())
    S["cold_point_p_hPa_annual_model"] = float(cpm[:, 1].mean() / 100.0)
    S["h2o_100hPa_ppmv_annual_model"] = float(h100.mean())
    h100e = None
    cpe = era5_cold_point(pathlib.Path(args.era5_1979) / "ta_mon_1979.nc")
    if cpe is not None:
        S["cold_point_T_annual_era5"] = float(cpe[:, 0].mean())
        S["cold_point_p_hPa_annual_era5"] = float(cpe[:, 1].mean() / 100.0)
    he = avs.era5_zonal_on_plev(R, args.era5_1979, "hus_mon_1979.nc", "q", 1.0, plev)
    if he is not None:
        h100e = (he[:, k100][:, eq] * w).sum(1) / w.sum() * PPMV_PER_KGKG_H2O
        S["h2o_100hPa_ppmv_annual_era5"] = float(h100e.mean())
    if M is not None:
        cpy = M["per_year"]["cold_point"]                                         # (ny, 12, 2)
        h100y = (M["per_year"]["q"][:, :, k100][..., eq] * w).sum(-1) / w.sum() * PPMV_PER_KGKG_H2O   # (ny, 12)
        for key, v in (("cold_point_T_annual_era5", cpy[..., 0].mean(1)), ("cold_point_p_hPa_annual_era5", cpy[..., 1].mean(1) / 100.0),
                       ("h2o_100hPa_ppmv_annual_era5", h100y.mean(1))):
            my_scalar(S, key, None, S.get(key), v)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    mo = np.arange(1, 13)
    axs[0].plot(mo, cpm[:, 0], "o-", label="legoESM (model levels)")
    axs[1].plot(mo, cpm[:, 1] / 100.0, "o-", label="legoESM")
    axs[2].plot(mo, h100, "o-", label="legoESM")
    if cpe is not None:
        axs[0].plot(mo, cpe[:, 0], "ks-", label="ERA5 1979 (37 levels)")
        axs[1].plot(mo, cpe[:, 1] / 100.0, "ks-", label="ERA5 1979")
    if h100e is not None:
        axs[2].plot(mo, h100e, "ks-", label="ERA5 1979 (reanalysis humidity)")
    if M is not None:
        for ax, y in ((axs[0], cpy[..., 0]), (axs[1], cpy[..., 1] / 100.0), (axs[2], h100y)):
            ax.fill_between(mo, y.mean(0) - sd_years(y), y.mean(0) + sd_years(y), color="g", alpha=0.25, lw=0)
            ax.plot(mo, y.mean(0), "g--", label=f"{my_label(M)} +-1 sd")
    axs[0].set_title("Cold-point temperature 10S-10N [K]")
    axs[1].set_title("Cold-point pressure [hPa]")
    axs[1].invert_yaxis()
    axs[2].set_title("H2O at 100 hPa, 10S-10N [ppmv]")
    for a in axs:
        a.set_xlabel("month of 1979")
        a.legend(fontsize=8)
    fig.suptitle(f"{R.name}: tropical cold point and lower-stratospheric entry humidity (Eyring et al. 2006, Fig. 7)\n"
                 f"references: ERA5 1979" + ("" if M is None else f", {my_label(M)} +-1 year-to-year sd (green)") + f". {avs.ERA5_H2O_NOTE}", fontsize=10)
    fig.subplots_adjust(top=0.82)
    S["figures"].append(avs.save(fig, out, "cold_point.png"))


def sec_tracers(R, args, out, S, VG):
    import xarray as xr
    plt = avs._plt()
    plev = R.plevs("hus")
    lat = R.lat
    keep = (plev >= VG["p_top_mid"]) & (plev <= 30000.0)
    P = plev[keep]
    q = np.nanmean(R.mon("hus")[:, keep], -1) * PPMV_PER_KGKG_H2O
    qe = avs.era5_zonal_on_plev(R, args.era5_1979, "hus_mon_1979.nc", "q", 1.0, P)
    qe = None if qe is None else qe * PPMV_PER_KGKG_H2O
    avs.record("sections", "ghg_tracer_diagnostics", "h2o", "ppmv", lat, {s: avs.season(q, s) for s in ("DJF", "JJA")},
               None if qe is None else {s: avs.season(qe, s) for s in ("DJF", "JJA")}, "ERA5 1979 (reanalysis humidity)", p=P,
               note=avs.ERA5_H2O_NOTE)
    M = get_my(args, R, VG)
    qy = None if M is None else M["per_year"]["q"][:, :, np.isin(M_plev(R), P)] * PPMV_PER_KGKG_H2O    # (ny, 12, P, lat)
    if M is not None:
        ms = {s: my_season({"per_year": {"q": qy}}, "q", s) for s in ("DJF", "JJA")}
        avs.record("sections", "ghg_tracer_diagnostics", "h2o" + MY, "ppmv", lat, {s: avs.season(q, s) for s in ("DJF", "JJA")},
                   {s: ms[s][0] for s in ms}, my_label(M) + " (reanalysis humidity)", p=P, ref_sd={s: ms[s][1] for s in ms},
                   note=avs.ERA5_H2O_NOTE)
    # rows 0-1: DJF / JJA as legoESM, ERA5 1979, bias vs 1979, bias vs the multi-year mean; row 2: Eyring Fig 6
    # profiles; row 3: 50 hPa transect
    fig, axs = plt.subplots(4, 4, figsize=(22, 19))
    fsc = avs.FS.get("strat_h2o")
    for i, s in enumerate(("DJF", "JJA")):
        avs.FS.record("strat_h2o", [avs.season(x, s) for x in (q, qe) if x is not None],
                      ([] if qe is None else [avs.season(q, s) - avs.season(qe, s)]) + ([] if M is None else [avs.season(q, s) - ms[s][0]]))
        for jc, (f, t) in enumerate(((q, "legoESM"), (qe, "ERA5 1979"))):
            ax = axs[i, jc]
            if f is None:
                ax.set_axis_off()
                continue
            pc = ax.contourf(lat, P / 100.0, avs.season(f, s), levels=avs.FS.data_levels("strat_h2o", 24), cmap=fsc.cmap, extend="max")
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} H2O {t} [ppmv]")
            fig.colorbar(pc, ax=ax)
        ax = axs[i, 2]
        if qe is not None:
            pc = ax.contourf(lat, P / 100.0, avs.season(q, s) - avs.season(qe, s), levels=avs.FS.bias_levels("strat_h2o", 16), cmap=fsc.bcmap, extend="both")
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} H2O legoESM - ERA5 1979 [ppmv]")
            fig.colorbar(pc, ax=ax)
        else:
            ax.set_axis_off()
        ax = axs[i, 3]
        if M is not None:
            mu, sd = ms[s]
            d = avs.season(q, s) - mu
            pc = ax.contourf(lat, P / 100.0, d, levels=avs.FS.bias_levels("strat_h2o", 16), cmap=fsc.bcmap, extend="both")
            stipple_within_sd(ax, lat, P / 100.0, d, sd)
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} H2O legoESM - {my_label(M)} [ppmv]\n(dots: within +-1 year-to-year sd)", fontsize=10)
            fig.colorbar(pc, ax=ax)
        else:
            ax.set_axis_off()
    # Eyring Fig 6 profiles and 50 hPa transects
    for j, (la, m, lab) in enumerate(((80, 3, "80N March"), (0, 3, "0 March"), (-80, 10, "80S October"))):
        ax = axs[2, j]
        i = int(np.argmin(np.abs(lat - la)))
        ax.plot(q[m - 1][:, i], P / 100.0, "o-", label="legoESM")
        if qe is not None:
            ax.plot(qe[m - 1][:, i], P / 100.0, "ks-", label="ERA5 1979")
        if M is not None:
            y = qy[:, m - 1, :, i]
            ax.fill_betweenx(P / 100.0, y.mean(0) - sd_years(y), y.mean(0) + sd_years(y), color="g", alpha=0.25, lw=0)
            ax.plot(y.mean(0), P / 100.0, "g--", label=f"{my_label(M)} +-1 sd")
        vaxis(ax, VG, pmax=30000.0)
        ax.set_xlabel("H2O [ppmv]")
        ax.set_title(f"H2O profile {lab}")
        ax.legend(fontsize=8)
        S[f"h2o_50hPa_{lab.replace(' ', '_')}_model"] = float(q[m - 1][np.argmin(np.abs(P - 5000.0)), i])
    k50 = int(np.argmin(np.abs(P - 5000.0)))
    ax = axs[3, 0]
    for m, ls in ((3, "-"), (10, "--")):
        ax.plot(lat, q[m - 1][k50], ls, color="C0", label=f"legoESM month {m}")
        if qe is not None:
            ax.plot(lat, qe[m - 1][k50], ls, color="k", label=f"ERA5 1979 month {m}")
        if M is not None:
            ax.plot(lat, qy[:, m - 1, k50].mean(0), ls, color="g", label=f"{my_label(M)} month {m}")
    ax.set_title("H2O at 50 hPa, March (solid) and October (dashed) [ppmv]")
    ax.legend(fontsize=8)
    ax.set_xlabel("latitude")
    for a in axs[2, 3], axs[3, 1], axs[3, 2], axs[3, 3]:
        a.set_axis_off()
    fig.suptitle(f"{R.name}: stratospheric water vapour (Eyring et al. 2006, Fig. 6)\n{avs.ERA5_H2O_NOTE}"
                 + ("" if M is None else f"\n{my_note(M)}"), fontsize=11)
    fig.subplots_adjust(hspace=0.35)
    S.setdefault("figures", []).append(avs.save(fig, out, "ghg_tracer_diagnostics.png"))
    # tape recorder
    eq = np.abs(lat) <= 10
    w = np.cos(np.deg2rad(lat[eq]))
    tsel = (P <= 10000.0) & (P >= 1000.0)
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8))
    res = {}
    for col, (Q, lab) in enumerate(((q, "legoESM"), (qe, "ERA5 1979"))):
        ax = axs[col]
        if Q is None:
            ax.set_axis_off()
            continue
        tr = (Q[:, tsel][:, :, eq] * w).sum(-1) / w.sum()          # (12, plev)
        # a one-year run still spinning up its stratospheric water drifts; report and remove the linear trend
        mo = np.arange(12.0)
        slope = np.polyfit(mo, tr, 1)[0]                           # ppmv per month, per level
        S[f"strat_h2o_drift_ppmv_per_year_10S10N_{'model' if col == 0 else 'era5'}"] = {
            f"{int(p / 100)}hPa": float(12 * sl) for p, sl in zip(P[tsel], slope)}
        tr = tr - np.outer(mo - mo.mean(), slope)
        an = tr - tr.mean(0)
        pc = ax.contourf(np.arange(1, 13), P[tsel] / 100.0, an.T, levels=np.linspace(-1.5, 1.5, 13), cmap="BrBG", extend="both")
        vaxis(ax, VG, pmax=10000.0, pmin=1000.0)
        ax.set_title(f"{lab}: H2O anomaly 10S-10N, linear trend removed [ppmv]")
        ax.set_xlabel("month of 1979")
        fig.colorbar(pc, ax=ax)
        amp, ph = annual_harmonic(tr, axis=0)
        kmax = int(np.argmax(amp))
        zrel = (logp_height(P[tsel]) - logp_height(P[tsel][kmax])) / 1e3
        lag = (ph - ph[kmax] + 6.0) % 12.0 - 6.0
        res[lab] = (zrel, amp / amp[kmax], lag)
        o = np.argsort(zrel)
        S[f"tape_amp_ratio_at_plus6km_{'model' if col == 0 else 'era5'}"] = float(np.interp(6.0, zrel[o], (amp / amp[kmax])[o]))
    for lab, (zrel, amp, lag) in res.items():
        axs[2].plot(amp, zrel, "o-" if lab == "legoESM" else "ks-", label=lab)
        axs[3].plot(lag, zrel, "o-" if lab == "legoESM" else "ks-", label=lab)
    axs[2].set_xlabel("normalised amplitude")
    axs[3].set_xlabel("phase lag [months]")
    for a in axs[2:]:
        a.set_ylabel("km above level of maximum amplitude")
        a.legend(fontsize=8)
    axs[2].set_title("Tape recorder: amplitude decay (Eyring Fig. 9a)")
    axs[3].set_title("Tape recorder: phase lag (Eyring Fig. 9b)")
    fig.suptitle(f"{R.name}: water-vapour tape recorder (one year; annual harmonic of 12 monthly means); ERA5 1979 only\n{avs.ERA5_H2O_NOTE}", fontsize=10)
    fig.subplots_adjust(top=0.84)
    S["figures"].append(avs.save(fig, out, "tape_recorder.png"))
    # prescribed GHGs
    rep = json.load(open(out / "lid_and_sponge_report.json")) if (out / "lid_and_sponge_report.json").exists() else {}
    g = rep.get("greenhouse_gases", {})
    if "model_1979" in g:
        fig, ax = plt.subplots(figsize=(9, 4))
        rows = []
        for k, v in g["model_1979"].items():
            ref = g.get("input4mips_1979_global_mean", {}).get(k.split("_")[0].lower())
            mval = float(np.mean(v))
            rows.append((k, mval, None if ref is None else ref["value_1979"], None if ref is None else ref["units"]))
        S["ghg_prescribed_1979"] = [{"gas": a, "model": b, "input4mips": c, "input4mips_units": d} for a, b, c, d in rows]
        ax.axis("off")
        tab = ax.table(cellText=[[a, f"{b:.4g}", "n/a" if c is None else f"{c:.4g}", d or ""] for a, b, c, d in rows],
                       colLabels=["gas (radiation input)", "legoESM 1979 mean", "CMIP6 input4MIPs 1979 global mean", "units"], loc="center")
        tab.scale(1, 1.6)
        ax.set_title("Prescribed well-mixed greenhouse gases: what the radiation receives against the CMIP6 table")
        S["figures"].append(avs.save(fig, out, "ghg_prescribed.png"))
    # ozone: what the radiation receives (the prescribed file) against ERA5
    rc = R.manifest()["config"]["resolved_config"]
    o3f = rc.get("ozone_file")
    if o3f and pathlib.Path(o3f).exists():
        d = xr.open_dataset(o3f, decode_times=False)
        v = avs.dvar(d, "vmro3") if any(k.lower() == "vmro3" for k in d.data_vars) else d[[k for k in d.data_vars if "o3" in k.lower()][0]]
        a = v.isel(time=slice(0, 12))
        if "lon" in a.dims:
            a = a.mean("lon")
        po = np.asarray(d["plev"], float) * (100.0 if float(d["plev"].max()) < 2000 else 1.0)
        ao = np.asarray(a, float)                                    # (12, plev, lat)
        lo = np.asarray(d.lat, float)
        col = ozone_column_du(np.moveaxis(ao, 1, 0), po)             # (12, lat)
        e3 = avs.era5_zonal_on_plev(R, args.era5_strat, "o3_mon_1979.nc", "o3", PPMV_PER_KGKG_O3, P[P <= 30000.0])
        pt = pathlib.Path(*avs.remap_era5(args.era5_strat, "tco3_mon_1979.nc"))
        tco = None
        if pt.exists():
            dt = xr.open_dataset(pt)
            tv = np.asarray(avs.dvar(dt, "tco3"), float).squeeze()
            # kg/m2 -> DU
            tco = tv / (constants.M_o3 * DU_MOL_M2)
            tco_lat = np.asarray(dt.lat, float)
        fig, axs = plt.subplots(2, 3, figsize=(17, 9))
        pp = (po >= VG["p_top_mid"])
        avs.record("sections", "ozone", "o3_prescribed", "ppmv", lo, {s: avs.season(ao, s)[pp] * 1e6 for s in ("DJF", "JJA")}, p=po[pp],
                   note="prescribed input on the ozone file's own grid; no reference panel in this section")
        for i, s in enumerate(("DJF", "JJA")):
            ax = axs[0, i]
            f = avs.season(ao, s)[pp] * 1e6
            pc = ax.contourf(lo, po[pp] / 100.0, f, levels=np.arange(0, 11, 0.5), cmap="viridis", extend="max")
            vaxis(ax, VG, pmax=30000.0)
            ax.set_title(f"{s} ozone the radiation receives [ppmv]")
            fig.colorbar(pc, ax=ax)
        ax = axs[0, 2]
        for la, m, c in ((80, 3, "C0"), (0, 3, "C1"), (-80, 10, "C3")):
            i = int(np.argmin(np.abs(lo - la)))
            ax.plot(ao[m - 1][pp, i] * 1e6, po[pp] / 100.0, "-", color=c, label=f"prescribed {la:+d} month {m}")
            if e3 is not None:
                ie = int(np.argmin(np.abs(lat - la)))
                ax.plot(e3[m - 1][:, ie], P[P <= 30000.0] / 100.0, "--", color=c, label=f"ERA5 {la:+d} month {m}")
        vaxis(ax, VG, pmax=30000.0)
        ax.set_xlabel("O3 [ppmv]")
        ax.set_title("Ozone profiles (Eyring Fig. 13): 80N Mar, 0 Mar, 80S Oct")
        ax.legend(fontsize=7)
        ax = axs[1, 0]
        pc = ax.contourf(np.arange(1, 13), lo, col.T, levels=np.arange(150, 475, 25), cmap="viridis", extend="both")
        ax.set_title("Total column ozone of the prescribed field [DU]")
        ax.set_xlabel("month of 1979")
        fig.colorbar(pc, ax=ax)
        ax = axs[1, 1]
        if tco is not None:
            zt = tco.mean(-1)
            if tco_lat[0] > tco_lat[-1]:
                zt, tco_lat = zt[:, ::-1], tco_lat[::-1]
            pc = ax.contourf(np.arange(1, 13), tco_lat, zt.T, levels=np.arange(150, 475, 25), cmap="viridis", extend="both")
            ax.set_title("ERA5 1979 total column ozone [DU]")
            fig.colorbar(pc, ax=ax)
            S["tco3_global_annual_era5"] = float(np.average(zt.mean(0), weights=np.cos(np.deg2rad(tco_lat))))
        else:
            ax.set_axis_off()
        S["tco3_global_annual_prescribed"] = float(np.average(col.mean(0), weights=np.cos(np.deg2rad(lo))))
        # ozone hole area (< 220 DU) Sep-Oct, from the zonal-mean prescribed field and from ERA5 maps
        ax = axs[1, 2]
        a_earth = 4 * np.pi * constants.R_earth ** 2

        def hole_area(du, la_):
            frac = np.sin(np.deg2rad(np.clip(la_ + 0.5 * np.gradient(la_), -90, 90))) - np.sin(np.deg2rad(np.clip(la_ - 0.5 * np.gradient(la_), -90, 90)))
            return float(((du < 220.0) * (la_ < -40) * frac / 2).sum() * a_earth / 1e12)

        oha_p = [hole_area(col[m], lo) for m in (8, 9)]
        S["ozone_hole_area_SepOct_max_Mkm2_prescribed"] = max(oha_p)
        if tco is not None:
            frac2 = np.cos(np.deg2rad(tco_lat))[:, None] * np.ones(tco.shape[-1])
            frac2 = frac2 / frac2.sum()
            oha_e = [float(((tco[m] < 220.0) * (tco_lat[:, None] < -40) * frac2).sum() * a_earth / 1e12) for m in (8, 9)]
            S["ozone_hole_area_SepOct_max_Mkm2_era5"] = max(oha_e)
        sp = (lo <= -60)
        ax.plot(np.arange(1, 13), np.array([np.average(col[m][sp], weights=np.cos(np.deg2rad(lo[sp]))) for m in range(12)]), "o-", label="prescribed, 60-90S")
        if tco is not None:
            se = tco_lat <= -60
            ax.plot(np.arange(1, 13), np.array([np.average(tco[m].mean(-1)[se], weights=np.cos(np.deg2rad(tco_lat[se]))) for m in range(12)]), "ks-", label="ERA5, 60-90S")
        ax.axhline(220, color="r", lw=0.6)
        ax.set_title(f"Antarctic column ozone; hole area Sep-Oct max: prescribed {max(oha_p):.1f}, ERA5 {S.get('ozone_hole_area_SepOct_max_Mkm2_era5', float('nan')):.1f} million km²")
        ax.set_xlabel("month of 1979")
        ax.legend(fontsize=8)
        # no run name in the title: the figure depends only on the prescribed file and ERA5, so it is byte-identical
        # across runs that share the ozone file and the page stores it once
        fig.suptitle(f"Ozone the radiation receives ({pathlib.Path(o3f).name}, prescribed, no chemistry) against ERA5 1979")
        fig.subplots_adjust(hspace=0.3)
        S["figures"].append(avs.save(fig, out, "ozone.png"))
    else:
        avs.warn(f"ozone file {o3f} not found")



def regrid_lat_logp(field, lat_src, p_src, lat_dst, p_dst):
    """(plev, lat) field -> (p_dst, lat_dst): linear in latitude, linear in log pressure; NaN outside."""
    o = np.argsort(p_src)
    f = np.asarray(field, float)[o]
    lp = np.log(np.asarray(p_src, float)[o])
    a = np.array([np.interp(lat_dst, lat_src, row, left=np.nan, right=np.nan) for row in f])
    return np.array([np.interp(np.log(p_dst), lp, a[:, i], left=np.nan, right=np.nan) for i in range(a.shape[1])]).T


def sec_composition(R, args, out, S, VG):
    import xarray as xr
    plt = avs._plt()
    lat = R.lat
    P = R.plevs("ta")
    P = P[P >= VG["p_top_mid"]]
    ann = lambda x: np.nanmean(x, 0)
    rows = []
    t = ann(np.nanmean(R.mon("ta")[:, np.isin(R.plevs("ta"), P)], -1))
    te = avs.era5_zonal_on_plev(R, args.era5_1979, "ta_mon_1979.nc", "t", 1.0, P)
    rows.append(("T [K]", t, None if te is None else ann(te), "K", "abs"))
    ph = R.plevs("hus")
    Ph = ph[ph >= VG["p_top_mid"]]
    q = ann(np.nanmean(R.mon("hus")[:, np.isin(ph, Ph)], -1)) * PPMV_PER_KGKG_H2O
    qe = avs.era5_zonal_on_plev(R, args.era5_1979, "hus_mon_1979.nc", "q", PPMV_PER_KGKG_H2O, Ph)
    q = regrid_lat_logp(q, lat, Ph, lat, P) if Ph.size != P.size or np.any(Ph != P) else q
    qe = None if qe is None else (regrid_lat_logp(ann(qe), lat, Ph, lat, P) if Ph.size != P.size or np.any(Ph != P) else ann(qe))
    rows.append(("H2O [ppmv]", q, qe, "%", "rel"))
    o3 = None
    rc = R.manifest()["config"]["resolved_config"]
    o3f = rc.get("ozone_file")
    if o3f and pathlib.Path(o3f).exists():
        d = xr.open_dataset(o3f, decode_times=False)
        v = avs.dvar(d, "vmro3") if any(k.lower() == "vmro3" for k in d.data_vars) else d[[k for k in d.data_vars if "o3" in k.lower()][0]]
        a = v.isel(time=slice(0, 12))
        if "lon" in a.dims:
            a = a.mean("lon")
        po = np.asarray(d["plev"], float) * (100.0 if float(d["plev"].max()) < 2000 else 1.0)
        lo = np.asarray(d.lat, float)
        ao = np.asarray(a, float).mean(0) * 1e6
        if lo[0] > lo[-1]:
            lo, ao = lo[::-1], ao[:, ::-1]
        o3 = regrid_lat_logp(ao, lo, po, lat, P)
    else:
        avs.warn(f"ozone file {o3f} not found")
    oe = avs.era5_zonal_on_plev(R, args.era5_strat, "o3_mon_1979.nc", "o3", PPMV_PER_KGKG_O3, P)
    rows.append(("O3 [ppmv]", o3, None if oe is None else ann(oe), "%", "rel"))
    # below-ground mask, the same on the model, ERA5 1979 and the multi-year mean; multi-year annual fields per year
    G = avs.ground_mask(R, P, args.era5_1979)
    rows = [(lab, avs.masked(m, G), avs.masked(e, G), unit, kind) for lab, m, e, unit, kind in rows]
    M = get_my(args, R, VG)
    MYR = {}
    if M is not None:
        ip = np.isin(M_plev(R), P)
        for lab, k, sc in (("T [K]", "T", 1.0), ("H2O [ppmv]", "q", PPMV_PER_KGKG_H2O), ("O3 [ppmv]", "o3", 1.0)):
            MYR[lab] = avs.masked(M["per_year"][k][:, :, ip].mean(1) * sc, G)            # (ny, P, lat) annual means
    rep = json.load(open(out / "lid_and_sponge_report.json")) if (out / "lid_and_sponge_report.json").exists() else {}
    g = rep.get("greenhouse_gases", {})
    ref = g.get("input4mips_1979_global_mean", {})
    for key, lab, rk in (("co2_ppmv", "CO2 [ppmv]", "co2"), ("ch4_ppbv", "CH4 [ppbv]", "ch4"), ("n2o_ppbv", "N2O [ppbv]", "n2o")):
        val = float(np.mean(g["model_1979"][key])) if key in g.get("model_1979", {}) else np.nan
        rr = ref.get(rk)
        rows.append((lab, np.full((P.size, lat.size), val), None, rr, "ghg"))
    fig, axs = plt.subplots(len(rows), 4, figsize=(22, 4.2 * len(rows)))
    S["composition"] = {}
    for r, (lab, m, e, unit, kind) in enumerate(rows):
        a0, a1, a2, a3 = axs[r]
        if lab not in MYR or m is None:
            a3.set_axis_off()
        if m is None:
            for a in (a0, a1, a2):
                a.set_axis_off()
            continue
        if kind == "ghg":
            val = float(np.nanmean(m))
            a0.contourf(lat, P / 100.0, m, levels=[val - 1e-9, val + 1e-9], colors=["#9ecae1"])
            vaxis(a0, VG)
            a0.set_title(f"{lab} legoESM, annual: {val:.4g} everywhere (one global number)")
            a1.set_axis_off()
            txt = (f"No 3-D observation on disk.\nCMIP6 input4MIPs 1979 global mean: {unit['value_1979']:.4g} {lab.split('[')[1].rstrip(']')}"
                   if unit else "No 3-D observation on disk.")
            a1.text(0.5, 0.5, txt, ha="center", va="center", fontsize=11, transform=a1.transAxes)
            a2.set_axis_off()
            S["composition"][lab] = {"model_uniform_value": val, "vertical_structure": "none (single global value)"}
            continue
        fkey = "composition_" + lab.split(" ")[0]
        fsc = avs.FS.get(fkey)
        if kind == "rel":
            norm = matplotlib_lognorm(fsc.lo, fsc.hi)
            pc = a0.contourf(lat, P / 100.0, m, levels=avs.FS.log_levels(fkey), norm=norm, cmap=fsc.cmap, extend="both")
        else:
            pc = a0.contourf(lat, P / 100.0, m, levels=avs.FS.data_levels(fkey, 16), cmap=fsc.cmap, extend="both")
        vaxis(a0, VG)
        a0.set_title(f"{lab} legoESM" + (" (prescribed input)" if lab.startswith("O3") else "") + ", annual 1979")
        cb = fig.colorbar(pc, ax=a0)
        if kind == "rel":
            nice_log_ticks(cb, pc.levels[0], pc.levels[-1])
        if e is None or not np.isfinite(e).any():
            a1.set_axis_off(); a2.set_axis_off()
            a1.text(0.5, 0.5, "ERA5 1979 field not available", ha="center", va="center", transform=a1.transAxes)
            continue
        pc = a1.contourf(lat, P / 100.0, e, levels=pc.levels, norm=(matplotlib_lognorm(pc.levels[0], pc.levels[-1]) if kind == "rel" else None), cmap=fsc.cmap, extend="both")
        vaxis(a1, VG)
        a1.set_title(f"{lab} ERA5 1979" + (" (reanalysis humidity)" if lab.startswith("H2O") else ""))
        cb = fig.colorbar(pc, ax=a1)
        if kind == "rel":
            nice_log_ticks(cb, pc.levels[0], pc.levels[-1])
        w = np.cos(np.deg2rad(lat))[None, :] * np.ones_like(m)
        ok = np.isfinite(m) & np.isfinite(e)
        if kind == "rel":
            dd = 100.0 * (m - e) / e
            ttl = f"{lab.split(' ')[0]} legoESM / ERA5 - 1 [%]"
        else:
            dd = m - e
            ttl = f"{lab.split(' ')[0]} legoESM - ERA5 [K]"
        lv = avs.FS.bias_levels(fkey, 24 if kind == "rel" else 16)
        pc = a2.contourf(lat, P / 100.0, dd, levels=lv, cmap=fsc.bcmap, extend="both")
        vaxis(a2, VG)
        a2.set_title(ttl.replace("ERA5", "ERA5 1979"))
        fig.colorbar(pc, ax=a2)
        dmy = None
        if lab in MYR:
            mu, sd = MYR[lab].mean(0), sd_years(MYR[lab])
            dmy = 100.0 * (m - mu) / mu if kind == "rel" else m - mu
            pc = a3.contourf(lat, P / 100.0, dmy, levels=lv, cmap=fsc.bcmap, extend="both")
            stipple_within_sd(a3, lat, P / 100.0, m - mu, sd)
            vaxis(a3, VG)
            a3.set_title(ttl.replace("ERA5", my_label(M)) + "\n(dots: within +-1 year-to-year sd)", fontsize=10)
            fig.colorbar(pc, ax=a3)
        avs.FS.record(fkey, [m, e], [dd] + ([] if dmy is None else [dmy]))
        avs.record("sections", "zonal_composition", lab.split(" ")[0], lab.split("[")[1].rstrip("]"), lat, {"ANN": m}, {"ANN": e},
                   "ERA5 1979", p=P, note=("O3 model panel = prescribed input; " if lab.startswith("O3") else "") + avs.BELOW_GROUND_NOTE
                   + ("; " + avs.ERA5_H2O_NOTE if lab.startswith("H2O") else ""), extra={"below_ground_mask": G.astype(int).tolist()})
        S["composition"][lab] = {"area_weighted_mean_difference": float((dd * w)[ok].sum() / w[ok].sum()), "units": unit,
                                 "levels_hPa": [float(x) for x in P / 100.0],
                                 "masked_below_ground_points": int(G.sum())}
        if dmy is not None:
            okm = ok & np.isfinite(dmy)
            S["composition"][lab]["area_weighted_mean_difference" + MY + "_mean"] = float((dmy * w)[okm].sum() / w[okm].sum())
            avs.record("sections", "zonal_composition", lab.split(" ")[0] + MY, lab.split("[")[1].rstrip("]"), lat, {"ANN": m},
                       {"ANN": MYR[lab].mean(0)}, my_label(M), p=P, ref_sd={"ANN": sd_years(MYR[lab])},
                       note=("O3 model panel = prescribed input; " if lab.startswith("O3") else "") + avs.BELOW_GROUND_NOTE
                       + ("; " + avs.ERA5_H2O_NOTE if lab.startswith("H2O") else ""))
    for a in axs[-1]:
        a.set_xlabel("latitude")
    fig.suptitle(f"{R.name}: annual zonal-mean composition, surface to model top (grey: sponge layers)\n{avs.BELOW_GROUND_NOTE}\n"
                 f"H2O: {avs.ERA5_H2O_NOTE}" + ("" if M is None else f"\n{my_note(M)}"), y=0.995)
    fig.subplots_adjust(hspace=0.45, top=0.93)
    S.setdefault("figures", []).append(avs.save(fig, out, "zonal_composition.png"))


def nice_log_ticks(cb, lo, hi):
    """Colourbar ticks at 1, 2, 5 x 10^n inside [lo, hi], plain number labels."""
    t = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1) for m in (1, 2, 5)]
    t = [x for x in t if lo <= x <= hi]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{x:g}" for x in t])
    cb.minorticks_off()


def matplotlib_lognorm(vmin, vmax):
    from matplotlib.colors import LogNorm
    return LogNorm(vmin=vmin, vmax=vmax)



def moisture_split(q_m, q_e, t_m, t_e, p):
    """ln(q_m/q_e) = ln(qs(T_m)/qs(T_e)) + ln(RH_m/RH_e), RH = q/qs over ice; exact identity.

    Returns (total, temperature part, relative-humidity part) in percent of ln-ratio * 100."""
    from legoesm.thermo import saturation_mixing_ratio_ice
    pp = np.broadcast_to(np.asarray(p, float).reshape((-1,) + (1,) * (np.ndim(q_m) - 1)), np.shape(q_m))
    qs_m = np.asarray(saturation_mixing_ratio_ice(np.asarray(t_m, float), pp))
    qs_e = np.asarray(saturation_mixing_ratio_ice(np.asarray(t_e, float), pp))
    tot = 100.0 * np.log(np.asarray(q_m, float) / np.asarray(q_e, float))
    tpart = 100.0 * np.log(qs_m / qs_e)
    return tot, tpart, tot - tpart


def sec_utq(R, args, out, S, VG):
    plt = avs._plt()
    lat = R.lat
    P = np.array([p for p in R.plevs("hus") if 7000.0 <= p <= 50000.0])
    ih = np.isin(R.plevs("hus"), P)
    it = np.isin(R.plevs("ta"), P)
    q = np.nanmean(R.mon("hus")[:, ih], -1)                     # (12, plev, lat) mixing ratio
    t = np.nanmean(R.mon("ta")[:, it], -1)
    qe = avs.era5_zonal_on_plev(R, args.era5_1979, "hus_mon_1979.nc", "q", 1.0, P)
    te = avs.era5_zonal_on_plev(R, args.era5_1979, "ta_mon_1979.nc", "t", 1.0, P)
    if qe is None or te is None:
        raise RuntimeError("ERA5 1979 hus/ta needed for the moisture split")
    qe = qe / (1.0 - qe)                                         # ERA5 specific humidity -> mixing ratio (model q_v is a mixing ratio)
    q, t, qe, te = (np.nanmean(x, 0) for x in (q, t, qe, te))   # annual means (plev, lat)
    bands = (("10S-10N", -10, 10), ("10-30N", 10, 30), ("10-30S", -30, -10), ("30-60N", 30, 60), ("30-60S", -60, -30))
    tot, tp, rp = moisture_split(q, qe, t, te, P)
    res = {}
    # top row: the band-mean humidity profiles themselves (legoESM, ERA5 1979); bottom row: the split of their log ratio
    fig, axs2 = plt.subplots(2, len(bands), figsize=(4.2 * len(bands), 10), sharey=True)
    axs = axs2[1]
    for ax, ax0, (name, lo, hi) in zip(axs, axs2[0], bands):
        sel = (lat >= lo) & (lat <= hi)
        w = np.cos(np.deg2rad(lat[sel]))
        bm = lambda x: (x[:, sel] * w).sum(-1) / w.sum()
        a, b, c, dT = bm(tot), bm(tp), bm(rp), bm(t - te)
        ax0.plot(bm(q) * PPMV_PER_KGKG_H2O, P / 100.0, "-o", label="legoESM")
        ax0.plot(bm(qe) * PPMV_PER_KGKG_H2O, P / 100.0, "k-s", ms=3, label="ERA5 1979")
        ax0.set_xscale("log")
        ax0.set_yscale("log"); ax0.set_ylim(P.max() / 100.0, P.min() / 100.0)
        ax0.set_title(f"{name}: H2O [ppmv]")
        ax.plot(a, P / 100.0, "k-o", label="total ln(q/q_ERA5)")
        ax.plot(b, P / 100.0, "r-s", label="temperature part")
        ax.plot(c, P / 100.0, "b-^", label="relative-humidity part")
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_yscale("log"); ax.set_ylim(P.max() / 100.0, P.min() / 100.0)
        ax.set_title(name); ax.set_xlabel("percent (100 x ln ratio)")
        res[name] = {f"{int(pk / 100)}hPa": {"total_pct": float(x), "T_part_pct": float(y), "RH_part_pct": float(z), "dT_K": float(d)}
                     for pk, x, y, z, d in zip(P, a, b, c, dT)}
    axs[0].set_ylabel("hPa"); axs[0].legend(fontsize=8)
    axs2[0, 0].set_ylabel("hPa"); axs2[0, 0].legend(fontsize=8)
    fig.suptitle(f"{R.name}: upper-tropospheric water-vapour excess vs ERA5 1979, annual, split into temperature and relative-humidity parts (saturation over ice)\n"
                 f"ERA5 1979 only. 100-70 hPa: {avs.ERA5_H2O_NOTE}", fontsize=10)
    S["ut_moisture_split_note"] = avs.ERA5_H2O_NOTE
    S["ut_moisture_split"] = res
    S.setdefault("figures", []).append(avs.save(fig, out, "ut_moisture_split.png"))


# ------------------------------------------------------------------- bdc ----
# periods: months of 1979 (the run has one calendar year, so Jan, Feb, Dec are not contiguous)
BDC_PERIODS = {"ANN": ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "annual 1979"),
               "JanFebDec": ([1, 2, 12], "Jan, Feb, Dec 1979"),
               "JunJulAug": ([6, 7, 8], "Jun-Aug 1979"),
               "SepOctNov": ([9, 10, 11], "Sep-Nov 1979")}
BDC_PLOT_PERIODS = ("ANN", "JanFebDec", "JunJulAug")
BDC_FLUX_LEVELS_PA = (7000.0, 10000.0)
BDC_MIN_SNAPSHOTS = 5            # a month with fewer model snapshots is drawn hollow and flagged
BDC_DTHDP_MIN_K_PER_PA = 5.0e-5   # 0.005 K/hPa: half the smallest -d theta/dp of any monthly zonal mean, 1000-5 hPa, in ERA5 1979 (0.0153) and the baseline run (0.0114); a tripwire, masks nothing in those
BDC_REF_RANGE_70HPA = (6.0e9, 8.0e9)   # published annual tropical upward mass flux at 70 hPa, kg/s
BDC_EDDY_NOTE = "model eddy flux from 73 instantaneous snapshots, every 5 days; ERA5 eddy flux from daily means"


def bdc_monthly(v12, vT12, T12, p, lat):
    """TEM per month: psi*, w*, d theta/dp, each (12, plev, lat), from monthly [v], [v'T'], [T]."""
    res = [residual_circulation(v12[m], vT12[m], T12[m], p, lat, return_dthdp=True) for m in range(12)]
    return tuple(np.stack([r[i] for r in res]) for i in (1, 2, 3))


def bdc_mask(dthdp, p, thr):
    """True where the eddy term is not trusted: -d theta/dp < thr there OR at any level above it in the
    column (psi* is integrated from the top down, so an untrusted level spoils every level below it)."""
    o = np.argsort(p)
    bad = (-dthdp < thr) | ~np.isfinite(dthdp)
    cum = np.maximum.accumulate(np.take(bad, o, axis=-2), axis=-2)
    out = np.empty_like(cum)
    out[..., o, :] = cum
    return out


def capmean(f, lat, lo, hi):
    """cos(lat)-weighted mean over lo <= lat <= hi of the last axis; NaN propagates."""
    s = (lat >= lo) & (lat <= hi)
    w = np.cos(np.deg2rad(lat[s]))
    return (f[..., s] * w).sum(-1) / w.sum()


def bdc_headlines(psi, w, p, lat):
    """Headline numbers from monthly psi*, w* (12, plev, lat; NaN = masked).  Mass flux per month with each
    month's own turnaround latitudes; period numbers from the period-mean fields, except the mass flux,
    which is the mean of the period's monthly fluxes."""
    H = {}
    k = {pl: int(np.flatnonzero(np.abs(p - pl) < 1.0)[0]) for pl in BDC_FLUX_LEVELS_PA + (5000.0,)}
    for pl in BDC_FLUX_LEVELS_PA:
        mf, ts, tn = [], [], []
        for m in range(12):
            s, n = turnaround_latitudes(w[m, k[pl]], lat)
            mf.append(upward_mass_flux(w[m, k[pl]], lat, pl, s, n))
            ts.append(s)
            tn.append(n)
        tag = f"{int(pl / 100)}hPa"
        H[f"massflux_{tag}_monthly_kg_s"] = mf
        H[f"turnaround_{tag}_monthly_S_deg"] = ts
        H[f"turnaround_{tag}_monthly_N_deg"] = tn
    strat = (p >= 1000.0) & (p <= 10000.0)
    for P, (months, _) in BDC_PERIODS.items():
        i = [m - 1 for m in months]
        wp, pp = w[i].mean(0), psi[i].mean(0)
        for pl in BDC_FLUX_LEVELS_PA:
            tag = f"{int(pl / 100)}hPa"
            H[f"massflux_{tag}_{P}_kg_s"] = float(np.mean([H[f"massflux_{tag}_monthly_kg_s"][j] for j in i]))
            s, n = turnaround_latitudes(wp[k[pl]], lat)
            H[f"turnaround_{tag}_{P}_S_deg"], H[f"turnaround_{tag}_{P}_N_deg"] = s, n
            H[f"wstar_{tag}_20S20N_{P}_mm_s"] = float(capmean(wp[k[pl]], lat, -20, 20) * 1e3)
        for pl in (5000.0, 7000.0):
            tag = f"{int(pl / 100)}hPa"
            H[f"wstar_{tag}_60N90N_{P}_mm_s"] = float(capmean(wp[k[pl]], lat, 60, 90) * 1e3)
            H[f"wstar_{tag}_60S90S_{P}_mm_s"] = float(capmean(wp[k[pl]], lat, -90, -60) * 1e3)
        H[f"psi_max_NH_10_100hPa_{P}_kg_s"] = float(pp[strat][:, lat > 0].max())
        H[f"psi_min_SH_10_100hPa_{P}_kg_s"] = float(pp[strat][:, lat < 0].min())
    return H


def bdc_diff(a, b):
    """a - b for every headline key (lists elementwise)."""
    return {k: (np.subtract(a[k], b[k]).tolist() if isinstance(a[k], list) else a[k] - b[k]) for k in a}


def sec_bdc(R, args, out, S, VG):
    """Brewer-Dobson circulation: TEM residual streamfunction psi*, w* at 70 hPa and the tropical upward mass
    flux (70, 100 hPa) for each month of 1979, legoESM against ERA5 1979 computed the same way: the same TEM
    function (continuity form: psi* integrated from the top level, w* from d psi*/d lat), the same 2.5-deg
    latitudes and CMOR pressure levels, the same months.  [v] and [T]: model CMOR monthly means, ERA5 monthly
    means of daily fields; [v'T']: model from the 5-day checkpoints, ERA5 from daily fields (and a 5-day
    subsample, 'era5_5day').  Masked (NaN): levels above the sponge bottom in the figures; every point where
    -d theta/dp < BDC_DTHDP_MIN_K_PER_PA at or above it in its column."""
    plt = avs._plt()
    from matplotlib.colors import BoundaryNorm
    plev = R.plevs("ta")
    keep = plev >= VG["p_top_mid"]
    targets = plev[keep]
    lat = R.lat
    C = checkpoint_zonal(R, targets, VG, out, args.spinup_days)
    E = era5_daily_zonal(targets, args.era5_strat)
    if E is None:
        raise FileNotFoundError("ERA5 daily 1979 u/v/T needed for the bdc reference")
    if not np.allclose(E["lat"], lat):
        raise ValueError("ERA5 and model latitudes differ: the bdc comparison needs one latitude grid")
    Tm = np.nanmean(R.mon("ta")[:, keep], -1)
    vm = np.nanmean(R.mon("va")[:, keep], -1)
    thr = BDC_DTHDP_MIN_K_PER_PA
    F = {}
    for name, (v12, vT12, T12) in (("model", (vm, C["v*T"], Tm)),
                                   ("era5_daily", (E["v"], E["v*T"], E["T"])),
                                   ("era5_5day", (E["v"], E["v*T_5day"], E["T"]))):
        psi, w, dthdp = bdc_monthly(v12, vT12, T12, targets, lat)
        m = bdc_mask(dthdp, targets, thr)
        F[name] = (np.where(m, np.nan, psi), np.where(m, np.nan, w), m)
    H = {n: bdc_headlines(F[n][0], F[n][1], targets, lat) for n in F}
    cnt = np.asarray(C["count"], int)
    top_ok = targets >= (VG["p_sponge_bottom"] or 0.0)
    B = {"model": H["model"], "era5_daily": H["era5_daily"], "era5_5day": H["era5_5day"],
         "model_minus_era5_daily": bdc_diff(H["model"], H["era5_daily"]),
         "model_snapshots_per_month": cnt.tolist(),
         "months_with_few_snapshots": [int(m + 1) for m in np.flatnonzero(cnt < BDC_MIN_SNAPSHOTS)],
         "masked_points_at_or_above_100hPa": {n: int(F[n][2][:, targets <= 10000.0].sum()) for n in F},
         "masked_points_total": {n: int(F[n][2].sum()) for n in F},
         "dthdp_min_K_per_Pa": thr, "sponge_bottom_hPa": (VG["p_sponge_bottom"] or 0.0) / 100.0,
         "notes": (f"{BDC_EDDY_NOTE}. Continuity form both sides: psi* = 2 pi a cos(lat)/g * integral of v* dp from "
                   f"{targets.min() / 100:.0f} hPa (psi* = 0 there), w* = -(H/p) omega*, omega* from d psi*/d lat. "
                   f"Mass flux: net rho0 w* integrated between the turnaround latitudes (the pair of w* sign changes "
                   f"within {BDC_TURNAROUND_SEARCH_DEG:.0f} deg enclosing the largest net upward flux = psi* min and max); "
                   f"annual = mean of the 12 monthly fluxes. "
                   f"Months: model snapshots binned in 12 equal 365/12-day months, ERA5 calendar months.")}
    S["bdc"] = B
    S["bdc_massflux_70hPa_ANN_1e9kg_s"] = H["model"]["massflux_70hPa_ANN_kg_s"] / 1e9
    S["bdc_massflux_70hPa_ANN_1e9kg_s_era5"] = H["era5_daily"]["massflux_70hPa_ANN_kg_s"] / 1e9
    S["bdc_massflux_100hPa_ANN_1e9kg_s"] = H["model"]["massflux_100hPa_ANN_kg_s"] / 1e9
    S["bdc_massflux_100hPa_ANN_1e9kg_s_era5"] = H["era5_daily"]["massflux_100hPa_ANN_kg_s"] / 1e9
    # multi-year ERA5: the same TEM, mask and headlines on each year's daily statistics
    M = get_my(args, R, VG)
    FY, HY = [], []
    if M is not None:
        py = M["per_year"]
        for y in range(len(M["years"])):
            psi, w, dthdp = bdc_monthly(py["d:v"][y], py["d:v*T"][y], py["d:T"][y], targets, lat)
            m = bdc_mask(dthdp, targets, thr)
            FY.append((np.where(m, np.nan, psi), np.where(m, np.nan, w)))
            HY.append(bdc_headlines(FY[-1][0], FY[-1][1], targets, lat))
        B["era5_multiyear"] = {"label": my_label(M), "years": M["years"],
                               "mean": {k: np.mean([h[k] for h in HY], 0).tolist() if isinstance(HY[0][k], list) else float(np.mean([h[k] for h in HY])) for k in HY[0]},
                               "sd": {k: sd_years([h[k] for h in HY]).tolist() if isinstance(HY[0][k], list) else float(sd_years([h[k] for h in HY])) for k in HY[0]},
                               "masked_points_total_per_year": [int(np.isnan(f[0]).sum()) for f in FY]}
        for pl in (70, 100):
            key = f"bdc_massflux_{pl}hPa_ANN_1e9kg_s_era5"
            my_scalar(S, key, None, S[key], [h[f"massflux_{pl}hPa_ANN_kg_s"] / 1e9 for h in HY])

    mask_txt = (f"masked: above {B['sponge_bottom_hPa']:.1f} hPa (sponge; levels plotted from {targets[top_ok].min() / 100:.0f} hPa down) and where -d theta/dp < "
                f"{thr * 100:.2g} K/hPa at or above the point")
    sel = (targets <= 30000.0) & top_ok
    pp = targets[sel] / 100.0
    per = {P: [m - 1 for m in BDC_PERIODS[P][0]] for P in BDC_PLOT_PERIODS}
    psi_p = {n: {P: F[n][0][per[P]].mean(0) for P in per} for n in F}
    w_p = {n: {P: F[n][1][per[P]].mean(0) for P in per} for n in F}
    psi_y = {P: np.array([f[0][per[P]].mean(0) for f in FY]) for P in per} if FY else {}     # (ny, plev, lat)
    w_y = {P: np.array([f[1][per[P]].mean(0) for f in FY]) for P in per} if FY else {}

    # 1. residual streamfunction, latitude x log-pressure
    lev = np.array([-12, -9, -6, -4, -3, -2, -1.5, -1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1, 1.5, 2, 3, 4, 6, 9, 12])
    dlev = np.array([-3, -2, -1.5, -1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1, 1.5, 2, 3])
    cmap, bcmap = plt.get_cmap(avs.FS.get("bdc_psi_star").cmap), plt.get_cmap(avs.FS.get("bdc_psi_star").bcmap)
    fig, axs = plt.subplots(3, 4, figsize=(22, 14), constrained_layout=True)
    for i, P in enumerate(BDC_PLOT_PERIODS):
        panels = [(psi_p["model"][P], "legoESM", lev, cmap), (psi_p["era5_daily"][P], "ERA5 1979", lev, cmap),
                  (psi_p["model"][P] - psi_p["era5_daily"][P], "legoESM - ERA5 1979", dlev, bcmap)]
        if FY:
            panels.append((psi_p["model"][P] - psi_y[P].mean(0), f"legoESM - {my_label(M)}\n(dots: within +-1 year-to-year sd)", dlev, bcmap))
        else:
            axs[i, 3].set_axis_off()
        avs.FS.record("bdc_psi_star", [x[0][sel] / 1e9 for x in panels[:2]], [x[0][sel] / 1e9 for x in panels[2:]])
        for j, (f, t, lv, cm) in enumerate(panels):
            ax = axs[i, j]
            pc = ax.contourf(lat, pp, f[sel] / 1e9, levels=lv, cmap=cm, norm=BoundaryNorm(lv, cm.N), extend="both")
            if j == 3:
                stipple_within_sd(ax, lat, pp, f[sel], sd_years(psi_y[P])[sel])
            ax.contour(lat, pp, f[sel] / 1e9, levels=[0], colors="k", linewidths=0.6)
            ax.set_yscale("log")
            ax.set_ylim(300, pp.min())
            yt = [y for y in (300, 200, 100, 70, 50, 30, 20, 10) if y >= pp.min()]
            ax.set_yticks(yt)
            ax.set_yticklabels([str(y) for y in yt])
            ax.set_ylabel("hPa")
            ax.set_xticks(np.arange(-90, 91, 30))
            ax.set_title(f"{BDC_PERIODS[P][1]}: {t}", fontsize=11)
            if i == 2:
                ax.set_xlabel("latitude")
            fig.colorbar(pc, ax=ax, label="psi* [1e9 kg/s]" if j < 2 else "difference [1e9 kg/s]")
    fig.suptitle(f"{R.name}: TEM residual streamfunction psi* (positive: northward flow above that point)\n"
                 f"{BDC_EDDY_NOTE}; {mask_txt}" + ("" if not FY else f"\n{my_note(M)}; multi-year ERA5 from daily fields, same TEM and mask"), fontsize=11)
    S.setdefault("figures", []).append(avs.save(fig, out, "bdc_psi_star.png"))
    avs.record("sections", "bdc_psi_star", "psi_star", "1e9 kg/s", lat, {P: psi_p["model"][P] / 1e9 for P in per},
               {P: psi_p["era5_daily"][P] / 1e9 for P in per}, "ERA5 1979 (daily, TEM, same levels and method)",
               p=targets, note=f"{BDC_EDDY_NOTE}; {mask_txt}; period keys: " +
               ", ".join(f"{P} = {BDC_PERIODS[P][1]}" for P in per))
    if FY:
        avs.record("sections", "bdc_psi_star", "psi_star" + MY, "1e9 kg/s", lat, {P: psi_p["model"][P] / 1e9 for P in per},
                   {P: psi_y[P].mean(0) / 1e9 for P in per}, my_label(M) + " (daily, TEM, same levels and method)", p=targets,
                   ref_sd={P: sd_years(psi_y[P]) / 1e9 for P in per}, note=f"{BDC_EDDY_NOTE}; {mask_txt}")

    # 2. w* at 70 hPa against latitude with turnaround latitudes
    k70 = int(np.flatnonzero(np.abs(targets - 7000.0) < 1.0)[0])
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5), sharex=True, constrained_layout=True)
    for j, P in enumerate(BDC_PLOT_PERIODS):
        ax = axs[0, j]
        for n, sty, lab in (("model", "C0-", "legoESM"), ("era5_daily", "k-", "ERA5 1979")):
            ax.plot(lat, w_p[n][P][k70] * 1e3, sty, label=lab)
            for side in ("S", "N"):
                x = H[n][f"turnaround_70hPa_{P}_{side}_deg"]
                if np.isfinite(x):
                    ax.axvline(x, color=sty[:-1], ls=":", lw=1.2)
        if FY:
            wy = w_y[P][:, k70] * 1e3
            ax.fill_between(lat, wy.mean(0) - sd_years(wy), wy.mean(0) + sd_years(wy), color="g", alpha=0.25, lw=0)
            ax.plot(lat, wy.mean(0), "g--", label=f"{my_label(M)} +-1 sd")
        ax.axhline(0, color="0.5", lw=0.6)
        tm = (H["model"][f"turnaround_70hPa_{P}_S_deg"], H["model"][f"turnaround_70hPa_{P}_N_deg"])
        te = (H["era5_daily"][f"turnaround_70hPa_{P}_S_deg"], H["era5_daily"][f"turnaround_70hPa_{P}_N_deg"])
        ax.set_title(f"{BDC_PERIODS[P][1]}: w* at 70 hPa\nturnaround (dotted) legoESM {tm[0]:.1f}, {tm[1]:.1f}; "
                     f"ERA5 {te[0]:.1f}, {te[1]:.1f} deg", fontsize=10)
        ax.set_ylabel("w* [mm/s]")
        ax.legend(fontsize=9)
        ax = axs[1, j]
        ax.plot(lat, (w_p["model"][P][k70] - w_p["era5_daily"][P][k70]) * 1e3, "C3-", label="legoESM - ERA5 1979")
        if FY:
            ax.plot(lat, w_p["model"][P][k70] * 1e3 - wy.mean(0), "g-", label=f"legoESM - {my_label(M)}")
            ax.fill_between(lat, -sd_years(wy), sd_years(wy), color="g", alpha=0.25, lw=0, label="ERA5 year-to-year +-1 sd")
            ax.legend(fontsize=8)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"{BDC_PERIODS[P][1]}: legoESM - ERA5", fontsize=10)
        ax.set_ylabel("w* difference [mm/s]")
        ax.set_xlabel("latitude")
        ax.set_xticks(np.arange(-90, 91, 30))
    fig.suptitle(f"{R.name}: TEM residual vertical velocity w* at 70 hPa\n{BDC_EDDY_NOTE}"
                 + ("" if not FY else f"\nreferences: ERA5 1979 and {my_label(M)} +-1 year-to-year sd (green)"), fontsize=11)
    S["figures"].append(avs.save(fig, out, "bdc_wstar_70hPa.png"))
    if FY:
        avs.record("lines", "bdc_wstar_70hPa", "wstar_70hPa" + MY, "mm/s", lat, {P: w_p["model"][P][k70] * 1e3 for P in per},
                   {P: w_y[P][:, k70].mean(0) * 1e3 for P in per}, my_label(M) + " (daily, TEM, same levels and method)",
                   ref_sd={P: sd_years(w_y[P][:, k70]) * 1e3 for P in per}, note=BDC_EDDY_NOTE)
    avs.record("lines", "bdc_wstar_70hPa", "wstar_70hPa", "mm/s", lat, {P: w_p["model"][P][k70] * 1e3 for P in per},
               {P: w_p["era5_daily"][P][k70] * 1e3 for P in per}, "ERA5 1979 (daily, TEM, same levels and method)",
               note=BDC_EDDY_NOTE, extra={"turnaround_deg": {n: {P: [H[n][f"turnaround_70hPa_{P}_S_deg"],
                                                                     H[n][f"turnaround_70hPa_{P}_N_deg"]] for P in per}
                                                             for n in ("model", "era5_daily")}})

    # 3. tropical upward mass flux, 12 months, 70 and 100 hPa
    mo = np.arange(1, 13)
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    few = cnt < BDC_MIN_SNAPSHOTS
    for ax, pl in zip(axs, BDC_FLUX_LEVELS_PA):
        tag = f"{int(pl / 100)}hPa"
        if pl == 7000.0:
            ax.axhspan(BDC_REF_RANGE_70HPA[0] / 1e9, BDC_REF_RANGE_70HPA[1] / 1e9, color="0.85", lw=0,
                       label="published annual range at 70 hPa (6-8e9 kg/s)")
        y = np.array(H["model"][f"massflux_{tag}_monthly_kg_s"]) / 1e9
        ax.plot(mo, y, "C0-", label=f"legoESM (annual {H['model'][f'massflux_{tag}_ANN_kg_s'] / 1e9:.2f})")
        ax.plot(mo[~few], y[~few], "C0o")
        if few.any():
            ax.plot(mo[few], y[few], "o", mfc="none", mec="C0", ms=9, label=f"legoESM, < {BDC_MIN_SNAPSHOTS} snapshots in month")
        ye = np.array(H["era5_daily"][f"massflux_{tag}_monthly_kg_s"]) / 1e9
        ax.plot(mo, ye, "ks-", ms=4, label=f"ERA5 1979, daily (annual {H['era5_daily'][f'massflux_{tag}_ANN_kg_s'] / 1e9:.2f})")
        if HY:
            yy = np.array([h[f"massflux_{tag}_monthly_kg_s"] for h in HY]) / 1e9
            ax.fill_between(mo, yy.mean(0) - sd_years(yy), yy.mean(0) + sd_years(yy), color="g", alpha=0.25, lw=0)
            ax.plot(mo, yy.mean(0), "g^--", ms=4, label=f"{my_label(M)} +-1 sd (annual {np.mean([h[f'massflux_{tag}_ANN_kg_s'] for h in HY]) / 1e9:.2f})")
        y5 = np.array(H["era5_5day"][f"massflux_{tag}_monthly_kg_s"]) / 1e9
        ax.plot(mo, y5, "k--", lw=0.8, label=f"ERA5 1979, eddy flux every 5th day (annual {H['era5_5day'][f'massflux_{tag}_ANN_kg_s'] / 1e9:.2f})")
        ax.set_xticks(mo)
        ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.set_xlabel("month of 1979")
        ax.set_ylabel("upward mass flux [1e9 kg/s]")
        ax.set_ylim(bottom=0)
        ax.set_title(f"tropical upward mass flux at {int(pl / 100)} hPa (between the turnaround latitudes)", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{R.name}: Brewer-Dobson tropical upwelling, monthly 1979\n{BDC_EDDY_NOTE}; "
                 f"model snapshots per month {cnt.min()}-{cnt.max()}"
                 + ("" if not HY else f"\nreferences: ERA5 1979 and {my_label(M)} +-1 year-to-year sd (green)"), fontsize=11)
    S["figures"].append(avs.save(fig, out, "bdc_massflux_monthly.png"))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--era5-1979", dest="era5_1979", default=avs.ERA5_1979)
    ap.add_argument("--era5-strat", dest="era5_strat", default=ERA5_STRAT)
    ap.add_argument("--spinup-days", dest="spinup_days", type=int, default=0)
    ap.add_argument("--era5-my", dest="era5_my", default=ERA5_MY_CACHE, help="per-year ERA5 cache; 'none' = 1979 only")
    ap.add_argument("--era5-my-years", dest="era5_my_years", default=f"{ERA5_MY_YEARS[0]}-{ERA5_MY_YEARS[-1]}")
    ap.add_argument("--strict-ref", dest="strict_ref", default=None,
                    help="YYYY or YYYY-YYYY: ERA5 of those years replaces ERA5 1979 as the main reference of every figure "
                         "(monthly files --era5-years/<tag>/<v>_mon_<tag>.nc, daily files --strict-daily-root); default off")
    ap.add_argument("--era5-years", dest="era5_years", default=avs.ERA5_YEARS)
    ap.add_argument("--strict-daily-root", dest="strict_daily_root", default="/scratch/b/b309178/era5_my_1127/{year}")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    secs = [s.strip() for s in args.sections.split(",") if s.strip()]
    bad = [s for s in secs if s not in SECTIONS]
    if bad:
        raise SystemExit(f"unknown section(s) {bad}; choose from {SECTIONS}")
    out = pathlib.Path(args.out)
    (out / "png").mkdir(parents=True, exist_ok=True)
    global STRICT_DAILY_ROOT
    if args.strict_ref:
        avs.set_strict(argparse.Namespace(strict_ref=True, ref_year=args.strict_ref, era5_years=args.era5_years))
        STRICT_DAILY_ROOT = args.strict_daily_root
    else:
        avs.ERA5_REMAP, STRICT_DAILY_ROOT = None, None
    R = avs.Run(args.run)
    VG = vertical_grid(R.manifest())
    S = {"run": str(R.dir)}
    if (out / "strat_summary.json").exists():
        old = json.load(open(out / "strat_summary.json"))
        if old.get("run") == S["run"]:
            S = old
            S.pop("failed_sections", None)
    for s in secs:
        print(f"== {s}", flush=True)
        try:
            globals()[f"sec_{s}"](R, args, out, S, VG)
        except Exception as e:          # one failed section must not lose the rest; recorded in the summary
            avs.warn(f"section {s} failed: {type(e).__name__}: {e}")
            S.setdefault("failed_sections", {})[s] = f"{type(e).__name__}: {e}"
        S["figures"] = sorted(set(S.get("figures", [])))
        json.dump(S, open(out / "strat_summary.json", "w"), indent=1, default=float)
    avs.write_arrays(out, R.name)
    print(json.dumps({k: v for k, v in S.items() if k != "figures"}, indent=1, default=float))


if __name__ == "__main__":
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
