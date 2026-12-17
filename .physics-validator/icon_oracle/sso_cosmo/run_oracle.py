"""ICON 2026.10 sub-grid orography (mo_sso_cosmo) compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_sso_oracle.sbatch).

  fixtures LIB OUT_DIR   run every fixture, bank inputs before and outputs after each call
                         (OUT_DIR/<name>.npz + meta.json)
  compare DIR_A DIR_B    bitwise comparison of every banked output of two runs

Fixtures (vote D9): deterministic synthetic columns on ICON-like height levels (half-level
heights top * ((ke - i)/ke)**expo, geopotential above ground = grav * z, pfis = 0),
hydrostatic pressure from a tropopause / stratosphere temperature profile, and per-column
SSO fields and winds chosen to reach each branch of sso / sso_setup / gw_stress /
gw_profil (lo_sso off, blocking, wave breaking, critical levels, calm low-level wind,
no envelope crossing, low-level breaking, the 20/3600 top-level cap, the minsso_gwd ramp,
latitude-enhanced drag, surface-friction factor, anisotropy floor), plus band-landing
columns (vote E4) whose switch argument a NumPy replica of the hard level search places
inside each one-sided RULE 5 band.  gcov lists what no fixture reaches (UNCOVERED).  Verdict lines start with RESULT.  Bitwise = identical bytes."""
import argparse
import ctypes as C
import json
import math
import sys
from pathlib import Path

import numpy as np

_D, _I = C.c_double, C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
PRM = ("gkdrag", "gkdrag_enh", "gkwake", "grcrit", "grcrit_enh", "gfrcrit", "minsso_m",
       "minsso_gwd_m", "blockred")
ICON_DEFAULT = dict(gkdrag=0.075, gkdrag_enh=0.075, gkwake=1.5, grcrit=0.25, grcrit_enh=0.25,
                    gfrcrit=0.4, minsso_m=10.0, minsso_gwd_m=0.0, blockred=100.0)
IN = ("p_full", "p_half", "geo_full", "T", "u", "v", "geo_sfc", "std", "gamma", "theta",
      "sigma", "lat_mask", "sfcfric_fac")
OUT = ("dudt", "dvdt", "taux_sfc", "tauy_sfc", "pvdis")
# ICON 2026.10 mo_physical_constants as the compiled oracle returns them (vote GG1): the bank's
# meta constants must equal these, and so must the oracle build's
ICON_CONSTANTS = {"g": 9.80665, "R_d": 287.04, "c_pd": 1004.64}  # const-ok: pinned ICON oracle constants, not model physics

# every latitude a fixture column uses: the oracle masks them in the sweep archive, and the
# comparators check each column's banked mask against it (vote EE1)
FIXTURE_LATS_DEG = (-60.0, -50.0, -40.0, -20.0, -12.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.5, 35.0,
                    40.0, 45.0, 47.0, 55.0, 62.0, 70.0)
LAT_SWEEP_DEG = (-90.0, -45.0, -30.0, -29.999, -15.0, 0.0, 1e-9, 15.0, 30.0, 30.001, 45.0,
                 59.999, 60.0, 75.0) + FIXTURE_LATS_DEG


def _f(a):
    return np.array(a, dtype=np.float64, order="F", copy=True)


class Oracle:
    def __init__(self, lib):
        self.lib = C.CDLL(str(lib))
        self.lib.oracle_constants.argtypes = [_PD]
        self.lib.oracle_lat_mask.argtypes = [_I, _PD, _PD]
        self.lib.oracle_sso.argtypes = ([_I, _I, _PD, _D] + [_PD] * 13 + [_PI] + [_PD] * 5)

    def constants(self):
        c = _f(np.zeros(3))
        self.lib.oracle_constants(c)
        return dict(zip(("g", "R_d", "c_pd"), c.tolist()))

    def lat_mask(self, lat_rad):
        lat = _f(lat_rad)
        out = _f(np.full(lat.shape, np.nan))
        self.lib.oracle_lat_mask(lat.size, lat, out)
        return out

    def sso(self, a, prm, dt):
        ncol, ke = a["T"].shape
        ins = {k: _f(a[k]) for k in IN}
        before = {k: v.copy() for k, v in ins.items()}
        gam = ins["gamma"]
        mk = np.full(ncol, -1, dtype=np.int32, order="F")
        out = {k: _f(np.full((ncol, ke) if k in ("dudt", "dvdt") else (ncol,), np.nan)) for k in OUT}
        p = _f([prm[k] for k in PRM])
        self.lib.oracle_sso(ncol, ke, p, dt, ins["p_full"], ins["p_half"], ins["geo_full"],
                            ins["T"], ins["u"], ins["v"], ins["geo_sfc"], ins["std"], gam,
                            ins["theta"], ins["sigma"], ins["lat_mask"], ins["sfcfric_fac"], mk,
                            *(out[k] for k in OUT))
        changed = [k for k in ins if k != "gamma" and ins[k].tobytes() != before[k].tobytes()]
        if changed:
            raise RuntimeError(f"INTENT(IN) arrays modified by the oracle: {changed}")
        out["k_envelope"] = mk
        out["gamma_after"] = gam
        return before, out


# --------------------------------------------------------------------------- fixtures
def _grid(ke, top_m, expo):
    i = np.arange(ke + 1, dtype=np.float64)
    zh = top_m * ((ke - i) / ke) ** expo
    return zh, 0.5 * (zh[:-1] + zh[1:])


def _temp(z, ts, lapse_sfc=0.0065, sfc_depth=0.0):
    """Tropopause at 11 km, isothermal to 20 km, stratospheric warming, mesospheric cooling;
    optional super/sub-adiabatic surface layer (lapse_sfc over sfc_depth)."""
    tt = ts - 0.0065 * 11000.0
    t = np.where(z < 11000.0, ts - 0.0065 * z, tt)
    t = np.where(z > 20000.0, tt + 0.001 * (np.minimum(z, 32000.0) - 20000.0)
                 + 0.0028 * np.clip(z - 32000.0, 0.0, 15000.0)
                 - 0.0028 * np.clip(z - 51000.0, 0.0, None), t)
    if sfc_depth > 0.0:
        t = t + np.where(z < sfc_depth, (lapse_sfc - 0.0065) * (sfc_depth - z), 0.0)
    return t


def _column(zh, zf, g, rd, ts, wind, sfc=(0.0065, 0.0), ps=1.0e5):
    ke = zf.size
    t = _temp(zf, ts, *sfc)
    ph = np.empty(ke + 1)
    ph[ke] = ps
    for i in range(ke - 1, -1, -1):
        ph[i] = ph[i + 1] * math.exp(-g * (zh[i] - zh[i + 1]) / (rd * t[i]))
    pf = np.exp(0.5 * (np.log(ph[:-1]) + np.log(ph[1:])))
    u, v = wind(zf)
    return dict(p_full=pf, p_half=ph, geo_full=g * zf, T=t, u=u, v=v)


def _jet(u0, du, v0=0.0, dv=0.0):
    return lambda z: (u0 + du * np.minimum(z, 12000.0) - 0.5 * du * np.clip(z - 12000.0, 0.0, 20000.0),
                      v0 + dv * np.minimum(z, 12000.0) + 0.0 * z)


def _calm(ulow, v0, z1=1500.0):
    return lambda z: (np.where(z < z1, ulow, ulow + 0.004 * (z - z1)), v0 + 0.0 * z)


# (name, wind, ts, sfc layer, std, gamma, theta, sigma, lat_deg, sfcfric)
_COLS_A = [
    ("flat", _jet(10.0, 1e-3), 288.0, (0.0065, 0.0), 5.0, 0.5, 0.2, 0.005, 45.0, 1.0),
    ("low_std", _jet(8.0, 1e-3, 3.0), 290.0, (0.0065, 0.0), 40.0, 0.6, 0.4, 0.01, 10.0, 1.0),
    ("westerly", _jet(12.0, 1.5e-3, -2.0, 2e-4), 285.0, (0.0065, 0.0), 250.0, 0.3, -1.0, 0.03, 47.0, 1.0),
    ("deep_block", _jet(2.0, 2e-4, -1.0), 280.0, (0.0035, 600.0), 700.0, 0.9, 1.3, 0.06, 30.5, 1.0),
    ("reversal", lambda z: (12.0 - 0.0015 * z, 0.5 + 0.0 * z), 287.5, (0.0065, 0.0), 400.0, 0.5, 0.7, 0.04, -20.0, 1.0),
    ("calm_pos", _calm(0.03, 2.0), 286.0, (0.0065, 0.0), 300.0, 0.4, 0.1, 0.03, 20.0, 1.0),
    ("calm_neg", _calm(-0.05, -3.0), 286.0, (0.0065, 0.0), 300.0, 0.7, -0.5, 0.03, -40.0, 1.0),
    ("shear_unstable", _jet(5.0, 4e-3, 1.0, 1e-3), 300.0, (0.012, 400.0), 150.0, 0.2, 0.9, 0.02, 5.0, 1.0),
    ("strong_wind", lambda z: (40.0 + 0.0 * z, 5.0 + 0.0 * z), 290.0, (0.0095, 3000.0), 500.0, 0.5, 0.0, 0.05, 55.0, 1.0),
    ("inversion_calm", _jet(2.0, 5e-4, 1.0), 270.0, (-0.006, 800.0), 600.0, 0.8, -1.2, 0.08, 62.0, 1.0),
    ("fric_half", _jet(12.0, 1.5e-3, -2.0, 2e-4), 285.0, (0.0065, 0.0), 250.0, 0.3, -1.0, 0.03, 47.0, 0.5),
    ("tiny_ramp", _jet(6.0, 1e-3), 288.0, (0.0065, 0.0), 10.5, 0.5, 0.3, 1e-5, 0.0, 1.0),
    ("gamma0", _jet(-7.0, -1e-3, 4.0), 289.0, (0.0065, 0.0), 350.0, 0.0, 2.0, 0.04, -60.0, 1.0),
    ("northerly", lambda z: (0.5 + 0.0 * z, -15.0 - 1e-3 * np.minimum(z, 12000.0)), 283.0, (0.0065, 0.0), 450.0, 0.6, 1.5, 0.05, 35.0, 2.0),
]
_COLS_B = [
    ("gwd_off", _jet(10.0, 1e-3), 288.0, (0.0065, 0.0), 20.0, 0.5, 0.2, 0.02, 45.0, 1.0),
    ("ramp", _jet(10.0, 1e-3, 2.0), 288.0, (0.0065, 0.0), 35.0, 0.5, 0.2, 0.02, 15.0, 1.0),
    ("enh_full", _jet(15.0, 2e-3, -3.0), 285.0, (0.0065, 0.0), 300.0, 0.4, -0.3, 0.04, 15.0, 1.0),
    ("enh_part", _jet(15.0, 2e-3, -3.0), 285.0, (0.0065, 0.0), 300.0, 0.4, -0.3, 0.04, 40.0, 0.8),
    ("enh_south", _jet(-9.0, 1e-3, 3.0), 287.5, (0.0065, 0.0), 500.0, 0.7, 0.8, 0.05, -12.0, 1.0),
    ("enh_none", _jet(15.0, 2e-3, -3.0), 285.0, (0.0065, 0.0), 300.0, 0.4, -0.3, 0.04, 70.0, 1.0),
    ("reversal_b", lambda z: (8.0 - 0.001 * z, -1.0 + 0.0 * z), 287.5, (0.0065, 0.0), 800.0, 0.5, 0.7, 0.07, -50.0, 1.0),
]
_BAND = 1.005   # mid-band target of the one-sided 1% bands (vote E4)


def _hard_levels(c, std, g, rd, cpd):
    """NumPy replica of sso_setup's static level search and of the per-level Froude
    integrand at unit wind (|U| = 1), used only to place band-landing fixture columns."""
    pf, ph, fi, t = c["p_full"], c["p_half"], c["geo_full"], c["T"]
    ke = t.size
    J = np.arange(1, ke + 1)
    hgt = fi / g

    def search(zh):
        lo1 = hgt > zh
        tog = (lo1 != np.append(lo1[1:], False)) & (J >= ke // 3)
        return int(J[tog].min()) if tog.any() else ke

    kknu, kknu2 = min(search(4.0 * std), ke), search(3.0 * std)
    mknub, mknul = min(search(2.0 * std), ke), search(std)
    mknul = ke if mknub == ke else mknul
    mknub = mknub - 1 if mknub == mknul else mknub
    tsum, dT, zdp = t[1:] + t[:-1], t[1:] - t[:-1], pf[1:] - pf[:-1]
    prho = 2.0 * ph[1:-1] * (1.0 / rd) / tsum                 # half levels 2..ke
    pstab = np.maximum(2.0 * (g * g / cpd) / tsum * (1.0 - cpd * prho * dT / zdp), 1e-12)
    nq = np.sqrt(pstab) / prho
    dph = ph[1:] - ph[:-1]
    term = np.full(ke + 1, np.nan)                            # indexed by Fortran j3
    for j in range(2, ke):
        term[j] = dph[j - 1] / g * ((nq[j - 1] + nq[j - 2]) / 2.0)
    return dict(ke=ke, kknu=kknu, kknu2=kknu2, mknub=mknub, mknul=mknul,
                start=max(min(ke - 2, kknu), kknu2), term=term)


def _kkenvh(lv, U, gfr):
    s = 0.0
    for j in range(lv["start"], lv["ke"]):
        s += lv["term"][j] / U
        if s > gfr:
            return j
    return lv["ke"]


def _uniform(U):
    return lambda z: (U + 0.0 * z, 0.0 * z)


def _band_columns(zh, zf, g, rd, cpd, gfr):
    """Columns whose switch argument sits mid-band (vote E4); each returns
    (name, column dict, std, gamma, theta, sigma, lat_deg, sfcfric)."""
    out = []
    ts, sig = 288.0, 0.03
    # envelope top: Froude integral at level start+2 = 1.005 Gfrcrit (crossing_rel_width)
    std = 300.0
    c = _column(zh, zf, g, rd, ts, _uniform(1.0))
    lv = _hard_levels(c, std, g, rd, cpd)
    j = lv["start"] + 2
    U = np.nansum(lv["term"][lv["start"]:j + 1]) / (_BAND * gfr)
    out.append(("env_band", _column(zh, zf, g, rd, ts, _uniform(U)), std, 0.5, 0.3, sig, 45.0, 1.0))
    # breaking top: integral above kkenvh = 1.005 * 1.5 at a level above 4 stdh
    found = None
    for std in (150.0, 200.0, 300.0, 400.0):
        lv = _hard_levels(c, std, g, rd, cpd)
        for U0 in np.geomspace(0.3, 20.0, 60):
            e = _kkenvh(lv, U0, gfr)
            tot = 0.0
            for jc in range(min(e - 1, lv["ke"] - 1), 1, -1):
                tot += lv["term"][jc]
                if tot / U0 > 1.5:
                    break
            else:
                continue
            U = tot / (_BAND * 1.5)
            nxt = tot - lv["term"][jc]
            # wave stress on (envelope top below 3 stdh) and >= 2 levels strictly between
            # kkcrith and kkenvh, so a one-level shift of kkcrith moves the linear profile
            if (jc < lv["kknu"] and jc <= e - 3 and e > lv["kknu2"] and _kkenvh(lv, U, gfr) == e
                    and nxt / U < 1.5 and U > 0.2):
                found = (std, U)
                break
        if found:
            break
    if found is None:
        raise RuntimeError("no breaking-top band column found")
    out.append(("crith_band", _column(zh, zf, g, rd, ts, _uniform(found[1])), found[0], 0.5, -0.4,
                sig, 20.0, 1.0))
    # calm window edges (speed_width_m_s; v != 0 so ATAN(v/ZU) feels ZU) and total
    # low-level wind < 0.1 m/s (critical level inside the 1-2 stdh layer)
    def calm(u0, v0):
        return lambda z: (u0 + 0.0 * z, v0 + 0.0 * z)
    out.append(("window_neg", _column(zh, zf, g, rd, ts, calm(-0.095, 0.05)), 300.0, 0.5, 0.3, sig, 45.0, 1.0))
    # |(u, v)| = 0.097 < Gvsec: also the speed-floor arm of MAX(SQRT(ulow**2 + vlow**2), Gvsec)
    out.append(("window_pos", _column(zh, zf, g, rd, ts, calm(0.095, 0.02)), 300.0, 0.6, -0.8, sig, 10.0, 1.0))
    # shear floor MAX(|dzvpf|, Gvsec) of the Richardson number inside the floor_rel_width
    # band: the wind grows by 1.005 Gvsec per level (westerly, theta = 0: projected = u)
    ke = zf.size

    def floor_wind(z):
        return (16.0 + 1.005 * 0.1 * (ke - 1 - np.arange(ke)), 0.0 * z)
    out.append(("floor_band", _column(zh, zf, g, rd, ts, floor_wind), 300.0, 0.5, 0.0, sig, 45.0, 1.0))
    # critical-level indicator: theta = 0, westerly (d1/dmod = 1, projected wind = u);
    # u falls at 6e-3 1/s (Ri > Rcrit, no full breaking) from 10 m/s at 3 stdh to 0.095 m/s,
    # then two levels at 0.095 m/s -> projected half-level wind 0.095 m/s above 2 stdh
    std = 300.0
    z0 = 3.0 * std
    z1 = z0 + (10.0 - 0.095) / 6e-3

    def crit_wind(z):     # calm layer z1 .. z1 + 800 m, wind returns above it
        down = np.where(z < z0, 10.0, np.maximum(10.0 - 6e-3 * (z - z0), 0.095))
        return (np.where(z < z1 + 800.0, down, np.minimum(0.095 + 6e-3 * (z - z1 - 800.0), 20.0)),
                0.0 * z)
    out.append(("crit_band", _column(zh, zf, g, rd, ts, crit_wind), std, 0.5, 0.0, sig, 45.0, 1.0))
    if np.count_nonzero(crit_wind(zf)[0] == 0.095) < 2 or z1 > 11000.0:
        raise RuntimeError("crit_band: fewer than two calm levels below the tropopause")
    # Phillips ratio: gamma 0.502, theta = pi/2, westerly -> MAX(0, 2 - 1/ratio) = 0.008
    out.append(("ratio_band", _column(zh, zf, g, rd, ts, _uniform(3.0)), 400.0, 0.502, math.pi / 2,
                sig, 45.0, 1.0))
    # envelope top at 2.985 stdh -> MAX(0, 3 stdh - zblock) = 0.005 * 3 stdh
    jz = int(np.argmin(np.abs(zf - 600.0))) + 1             # Fortran level near 600 m
    std = zf[jz - 1] / 2.985
    lv = _hard_levels(c, std, g, rd, cpd)
    if lv["start"] != jz - 1:
        raise RuntimeError(f"zeff band: envelope loop starts at {lv['start']}, not {jz - 1}")
    U = (lv["term"][jz - 1] + 0.5 * lv["term"][jz]) / gfr
    out.append(("zeff_band", _column(zh, zf, g, rd, ts, _uniform(U)), std, 0.5, 0.3, sig, 45.0, 1.0))
    # default-width tendency cap (vote KK1): the strong_wind inputs with sigma set so the hard
    # top-level |dudt| = 0.995 cap (mid-band of [0.99 cap, cap)); top-level tendencies are
    # linear in sigma (0.5543294 cap at sigma 0.05, hard port, jobs 11797765 / 11797779)
    out.append(("cap_band", _column(zh, zf, g, rd, 290.0, calm(40.0, 5.0), (0.0095, 3000.0)),
                500.0, 0.5, 0.0, 0.0897481, 55.0, 1.0))
    return out


BAND_COLUMNS = ("env_band", "crith_band", "window_neg", "window_pos", "floor_band",
                "crit_band", "ratio_band", "zeff_band", "cap_band")


def check_fixture(name, z, columns):
    """Raise unless fixture ``name`` holds the generator's columns and level count (BB1)."""
    f = next(f for f in FIXTURES if f[0] == name)
    want = list(BAND_COLUMNS) if f[4] == "bands" else [c[0] for c in f[4]]
    ncol, ke = len(want), f[1]
    two_d = {"in_p_full", "in_geo_full", "in_T", "in_u", "in_v", "out_dudt", "out_dvdt"}
    bad = [k for k, v in z.items() if k.startswith(("in_", "out_")) and v.shape != (
        (ncol, ke + 1) if k == "in_p_half" else (ncol, ke) if k in two_d else (ncol,))]
    if list(columns) != want or bad:
        raise ValueError(f"fixture {name}: columns/shapes differ from the generator {bad}")


class _SweepMask:
    """Offline stand-in oracle: masks looked up in the banked oracle sweep (exact latitude)."""

    def __init__(self, lat):
        self.lat = lat

    def lat_mask(self, lat_rad):
        i = [np.flatnonzero(self.lat["in_lat"] == x) for x in np.ravel(lat_rad)]
        if any(j.size == 0 for j in i):
            raise ValueError("fixture latitude missing from the oracle sweep")
        return np.array([self.lat["out_mask"][j[0]] for j in i])


def check_inputs(name, z, meta, lat):
    """Raise unless the banked inputs of fixture ``name`` are the generator's (vote CC1):
    every in_*, the latitude mask from the banked oracle sweep ``lat`` (EE1), rtol 1e-12 (any
    row swap is O(1); last-ulp numpy SIMD differences across CPUs are not); and its
    parameters and timestep exactly (DD1)."""
    a, prm, dt = next((a, p, t) for n, a, p, t, _ in fixtures(meta["constants"], _SweepMask(lat))
                      if n == name)
    if meta["constants"] != ICON_CONSTANTS:
        raise ValueError(f"bank constants {meta['constants']} != pinned ICON {ICON_CONSTANTS}")
    if meta[name]["params"] != prm or meta[name]["dt"] != dt:
        raise ValueError(f"fixture {name}: parameters/dt are not the generator's")
    bad = [k for k in a if not (                 # masks are oracle copies: bitwise (FF1)
        same(z[f"in_{k}"], a[k]) if k == "lat_mask" else np.allclose(
            z[f"in_{k}"], a[k], rtol=1e-12, atol=0.0))]
    if bad:
        raise ValueError(f"fixture {name}: banked inputs are not the generator's {bad}")


def check_lat_mask(z):
    """Raise unless the latitude archive holds the full LAT_SWEEP_DEG sweep (AA1, BB2)."""
    want = np.radians(np.array(LAT_SWEEP_DEG))
    if not same(z["in_lat"], want) or z["out_mask"].shape != want.shape:
        raise ValueError("lat_mask.npz does not hold the full LAT_SWEEP_DEG sweep")


FIXTURES = [
    # name, ke, top [m], expo, columns, parameter overrides, dt [s]
    ("l90_default", 90, 75000.0, 1.8, _COLS_A, {}, 1200.0),
    ("l60_enhanced", 60, 30000.0, 1.5, _COLS_B,
     dict(gkdrag_enh=0.15, grcrit_enh=0.5, minsso_gwd_m=30.0), 360.0),
    ("l90_strong", 90, 75000.0, 1.8, _COLS_A,
     dict(gkdrag=0.75, gkdrag_enh=0.75, gkwake=3.0, gfrcrit=0.8, blockred=2.0), 1200.0),
    ("l90_bands", 90, 75000.0, 1.8, "bands", {}, 1200.0),
]


def fixtures(consts, oracle):
    g, rd, cpd = consts["g"], consts["R_d"], consts["c_pd"]
    for name, ke, top, expo, cols, over, dt in FIXTURES:
        zh, zf = _grid(ke, top, expo)
        prm = dict(ICON_DEFAULT, **over)
        if cols == "bands":
            built = _band_columns(zh, zf, g, rd, cpd, prm["gfrcrit"])
        else:
            built = [(cn, _column(zh, zf, g, rd, ts, wind, sfc), std, gam, th, sig, lat, fric)
                     for cn, wind, ts, sfc, std, gam, th, sig, lat, fric in cols]
        rows = []
        for cname, c, std, gam, th, sig, lat, fric in built:
            c.update(geo_sfc=0.0, std=std, gamma=gam, theta=th, sigma=sig,
                     lat_mask=float(oracle.lat_mask(np.radians([lat]))[0]),   # oracle's mask (vote M2)
                     sfcfric_fac=fric)
            rows.append(c)
        a = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in IN}
        assert cols != "bands" or tuple(b[0] for b in built) == BAND_COLUMNS
        assert all(b[6] in FIXTURE_LATS_DEG for b in built)
        yield name, a, prm, dt, [b[0] for b in built]


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    consts = o.constants()
    if consts != ICON_CONSTANTS:
        raise SystemExit(f"oracle constants {consts} != pinned ICON {ICON_CONSTANTS}")
    meta, bad = {"constants": consts}, []
    lat = np.radians(np.array(LAT_SWEEP_DEG))
    np.savez_compressed(out_dir / "lat_mask.npz", in_lat=lat, out_mask=o.lat_mask(lat))
    for name, a, prm, dt, cnames in fixtures(consts, o):
        before, out = o.sso(a, prm, dt)
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta[name] = dict(params=prm, dt=dt, columns=cnames)
        if not all(np.isfinite(out[k]).all() for k in OUT):
            bad.append(name)
        capped = int((np.abs(out["dudt"][:, :3]) == 20.0 / 3600.0).sum())
        print(f"  {name}: k_envelope {out['k_envelope'].tolist()}; top-level cells at the cap {capped};"
              f" max|dudt| {np.abs(out['dudt']).max():.3e}")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"RESULT fixtures {out_dir}: {len(meta) - 1} calls banked; non-finite outputs in: {bad or 'none'}")
    return 1 if bad else 0


def cmd_compare(a, b):
    bad, n = 0, 0
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    want = sorted([f"{f[0]}.npz" for f in FIXTURES] + ["lat_mask.npz"])
    if na != want or nb != want:                          # vote L2: the full expected set
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER from {want}")
        return 1
    if json.loads((a / "meta.json").read_text()) != json.loads((b / "meta.json").read_text()):
        print(f"RESULT compare {a.name} vs {b.name}: meta.json (constants/params) differ")  # X2
        return 1
    meta = json.loads((a / "meta.json").read_text())
    for fa in sorted(a.glob("*.npz")):
        za, zb = np.load(fa), np.load(b / fa.name)
        try:
            for z in (za, zb):                                   # BB1, BB2: full sets
                if fa.stem == "lat_mask":
                    check_lat_mask(z)
                else:
                    check_fixture(fa.stem, dict(z), meta[fa.stem]["columns"])
                    check_inputs(fa.stem, z, meta, np.load(fa.parent / "lat_mask.npz"))
        except ValueError as e:
            print(f"RESULT compare {a.name} vs {b.name}: {e}")
            return 1
        ka = ["out_mask"] if fa.stem == "lat_mask" else sorted(
            [f"out_{k}" for k in OUT] + ["out_k_envelope", "out_gamma_after"])     # vote M1
        for z in (za, zb):
            if sorted(x for x in z.files if x.startswith("out_")) != ka:
                print(f"RESULT compare {a.name} vs {b.name}: {fa.stem} output keys != {ka}")
                return 1
        ia = ["in_lat"] if fa.stem == "lat_mask" else sorted(f"in_{k}" for k in IN)  # X2, Y2
        if any(sorted(x for x in z.files if x.startswith("in_")) != ia for z in (za, zb)) or \
                not all(same(za[k], zb[k]) for k in ia):
            print(f"RESULT compare {a.name} vs {b.name}: {fa.stem} inputs differ")
            return 1
        for k in ka:
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"  {fa.stem} {k}: NOT bitwise")
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} output arrays bitwise equal")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    return cmd_compare(Path(a.a), Path(a.b))


if __name__ == "__main__":
    sys.exit(main())
