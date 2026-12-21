"""Synthetic column fixtures for the ICON COSMO turbulence oracle (vote V4 a).

ICON ships no standalone driver for turbtran/turbdiff/vertdiff, so the inputs are
physically plausible synthetic columns (not ICON driver output), one regime per column:

  0 sea, stable (warm air over cold water)      4 land, stable night, light wind
  1 sea, tropical convective (trop masks = 1)   5 land, windy near-neutral, 1200 m terrain
  2 sea, stratocumulus (qc > 0 below inversion) 6 sea ice (l_sice), cold
  3 land, convective day, 300 m terrain         7 column 0 over a lake (l_lake)
  8 column 4 as a glacier (z0 5e-4 m, 263 K)    9 column 0 with a 40 m lowest layer
Columns 7-9 (vote F4) reach turbtran's lake, glacier and 10 m surface-layer arms.

40 layers, flat-referenced heights z = H (k/ke)^2 above the column's surface (lowest layer
~19 m; column 9: z = H (k/ke)^P_DEEP, lowest layer 40 m), top H = 30 km.  Pressure is
integrated hydrostatically from ps with the virtual
temperature, rho = p / (R_d T_v), exner = (p / p_ref)^kappa.  The constants are the
repo's (legoesm.constants); fixtures only need to be plausible, the oracle and the port
receive identical arrays.
"""
import numpy as np

from legoesm import constants as C
from legoesm.thermo import saturation_mixing_ratio

KE = 40
H_TOP = 30000.0
NCOL = 10
DT = 180.0            # NWP fast-physics step of an R2B6 run (vote V4: fixture value)
MEAN_CHARLEN = 40.0e3  # l_hori of an R2B6 grid
HTOP_MOIST = 22500.0   # mo_nonhydrostatic_nml.f90:205 htop_moist_proc default
RVD_M_O = C.R_v / C.R_d - 1.0

#            sea_st  sea_trop sea_sc land_cv land_st land_wd ice    lake  glacier deep
REGIME = [0, 1, 2, 3, 4, 5, 6, 0, 4, 0]                         # profile shape of each column
FR_LAND = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
L_SICE = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
L_LAKE = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
Z_SFC = [0.0, 0.0, 0.0, 300.0, 150.0, 1200.0, 0.0, 0.0, 150.0, 0.0]
T_SFC_AIR = [288.0, 299.0, 290.0, 298.0, 281.0, 284.0, 258.0, 288.0, 263.0, 288.0]  # air T at sfc
DT_G = [-3.0, 3.0, 1.0, 8.0, -6.0, 0.0, -3.0, -3.0, -6.0, -3.0]                   # t_g - air T
WIND = [8.0, 6.0, 7.0, 3.0, 1.5, 15.0, 5.0, 8.0, 1.5, 8.0]
RH_LOW = [0.85, 0.80, 0.95, 0.45, 0.80, 0.60, 0.90, 0.85, 0.80, 0.85]
QVS_FRAC = [1.0, 1.0, 1.0, 0.6, 0.9, 0.7, 1.0, 1.0, 0.9, 1.0]     # qv_s / q_sat(t_g)
Z0_LAND = [0.0, 0.0, 0.0, 0.3, 0.1, 0.5, 0.0, 0.0, 5.0e-4, 0.0]
SSO_STDH_RAW = [0.0, 0.0, 0.0, 100.0, 30.0, 400.0, 0.0, 0.0, 30.0, 0.0]  # sso_stdh_raw [m]
PAT_LEN = 100.0      # mo_turbdiff_config.f90:212 tdc%pat_len default
SAI = [1.0, 1.0, 1.0, 3.0, 2.0, 4.0, 1.0, 1.0, 2.0, 1.0]
TROP = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
PS = [101500.0, 101000.0, 101800.0, 97800.0, 99800.0, 87500.0, 100500.0, 101500.0, 99800.0,
      101500.0]
DZ1_DEEP = 40.0                                       # [m] lowest layer of column 9
P_DEEP = np.log(H_TOP / DZ1_DEEP) / np.log(KE)        # H (1/ke)^P_DEEP = DZ1_DEEP


def _profile(c, zf):
    """air temperature and relative humidity at full-level heights above ground zf"""
    t0, c = T_SFC_AIR[c], REGIME[c]
    t = t0 - 6.5e-3 * np.minimum(zf, 11000.0)
    if c in (0, 4, 6):                       # surface inversion, 300 m deep
        t = t - 4.0 * np.clip(1.0 - zf / 300.0, 0.0, 1.0)
    if c == 2:                               # stratocumulus: inversion at 1000 m
        t = np.where(zf > 1000.0, t + 6.0, t)
    rh = RH_LOW[c] * np.exp(-zf / 4000.0) + 0.05
    if c == 2:
        rh = np.where((zf > 700.0) & (zf < 1000.0), 1.0, rh)
    return t, np.clip(rh, 0.0, 1.0)


def build():
    ke, ke1, n = KE, KE + 1, NCOL
    eta = (np.arange(ke1)[::-1] / ke) ** 2               # 1 at top interface ... 0 at surface
    hhl = np.zeros((n, ke1))
    a = {k: np.zeros((n, ke)) for k in ("u", "v", "t", "qv", "qc", "prs", "rhoh", "epr", "dp0",
                                        "ut_sso", "vt_sso")}
    s = {k: np.zeros(n) for k in ("t_g", "qv_s", "ps", "gz0", "sai", "fr_land", "l_pat",
                                  "l_hori", "rlamh_fac", "urb_isa", "z0_waves", "trop_mask",
                                  "innertrop_mask", "tkred_sfc", "tkred_sfc_h")}
    rng = np.random.default_rng(20261216)
    for c in range(n):
        hhl[c] = Z_SFC[c] + H_TOP * (eta if c != 9 else eta ** (P_DEEP / 2.0))
        zf = 0.5 * (hhl[c, :-1] + hhl[c, 1:]) - Z_SFC[c]
        t, rh = _profile(c, zf)
        # hydrostatic pressure, bottom-up, with a dry first guess for the moisture
        p_half = np.zeros(ke1)
        p_half[-1] = PS[c]
        qv = np.zeros(ke)
        for k in range(ke - 1, -1, -1):
            dz = hhl[c, k] - hhl[c, k + 1]
            pf = p_half[k + 1]
            for _ in range(3):
                qv[k] = rh[k] * float(saturation_mixing_ratio(t[k], pf))
                tv = t[k] * (1.0 + RVD_M_O * qv[k])
                p_half[k] = p_half[k + 1] * np.exp(-C.g * dz / (C.R_d * tv))
                pf = np.sqrt(p_half[k] * p_half[k + 1])
        prs = np.sqrt(p_half[:-1] * p_half[1:])
        tv = t * (1.0 + RVD_M_O * qv)
        a["t"][c], a["qv"][c], a["prs"][c] = t, qv, prs
        a["rhoh"][c] = prs / (C.R_d * tv)
        a["epr"][c] = (prs / C.p_ref) ** C.kappa
        a["dp0"][c] = p_half[1:] - p_half[:-1]
        if REGIME[c] == 2:
            a["qc"][c] = np.where((zf > 700.0) & (zf < 1000.0), 3.0e-4, 0.0)
        prof = np.log1p(zf / 0.1) / np.log1p(1000.0 / 0.1)
        a["u"][c] = WIND[c] * np.minimum(prof, 1.0) * (1.0 + zf / 20000.0)
        a["v"][c] = 0.3 * a["u"][c] * (zf < 2000.0)
        s["ps"][c], s["fr_land"][c], s["sai"][c] = PS[c], FR_LAND[c], SAI[c]
        s["t_g"][c] = T_SFC_AIR[c] + DT_G[c]
        s["qv_s"][c] = QVS_FRAC[c] * float(saturation_mixing_ratio(s["t_g"][c], PS[c]))
        s["gz0"][c] = C.g * (Z0_LAND[c] if FR_LAND[c] > 0.5 else 1.0e-4)
        if FR_LAND[c] > 0.5:  # mo_nwp_phy_init.f90:1573-1585, imode_pat_len=2
            pat = 300.0 * np.exp(1.5 * np.log(max(1.0e-2, (SSO_STDH_RAW[c] - 150.0) / 300.0)))  # :455
            lp = min(PAT_LEN, pat)
            s["l_pat"][c] = (MEAN_CHARLEN * lp) / (MEAN_CHARLEN + lp)
        s["l_hori"][c] = MEAN_CHARLEN
        s["rlamh_fac"][c] = 1.0
        s["trop_mask"][c] = s["innertrop_mask"][c] = TROP[c]
        s["tkred_sfc"][c] = s["tkred_sfc_h"][c] = 1.0
        if FR_LAND[c] > 0.5:
            near = zf < 1500.0
            a["ut_sso"][c] = np.where(near, -2.0e-4 * a["u"][c] / max(WIND[c], 1.0), 0.0)
            a["vt_sso"][c] = np.where(near, -2.0e-4 * a["v"][c] / max(WIND[c], 1.0), 0.0)
    h = {"hhl": hhl,
         "w": 0.02 * rng.standard_normal((n, ke1)),
         "hdef2": (1.0e-5 * (1.0 + rng.random((n, ke1)))) ** 2,
         "hdiv": 1.0e-6 * rng.standard_normal((n, ke1)),
         "dwdx": 1.0e-5 * rng.standard_normal((n, ke1)),
         "dwdy": 1.0e-5 * rng.standard_normal((n, ke1)),
         "tket_conv": np.zeros((n, ke1))}
    h["w"][:, -1] = 0.0
    zh = hhl - hhl[:, -1:]
    h["tket_conv"][1] = np.where(zh[1] < 2000.0, 1.0e-4, 0.0)
    lake = np.array(L_LAKE, dtype=np.int32)
    sice = np.array(L_SICE, dtype=np.int32)
    return {**a, **s, **h, "l_lake": lake, "l_sice": sice}


def k1500m(hhl_ref):
    """mo_nwp_phy_init.f90:780-793: first (1-based) half level with vct_a >= 1500 m whose
    next level is below 1500 m, scanning top-down from nlev; vct_a = flat reference heights."""
    ke = hhl_ref.size - 1
    k = 1
    for jk in range(ke, 0, -1):
        if hhl_ref[jk - 1] >= 1500.0 and hhl_ref[jk] < 1500.0:
            k = jk
    return k


def kstart_moist(hhl_ref):
    """mo_nonhydrostatic_config.f90:121-128 (1-based)."""
    ke = hhl_ref.size - 1
    for jk in range(1, ke + 1):
        if 0.5 * (hhl_ref[jk - 1] + hhl_ref[jk]) < HTOP_MOIST:
            return jk
    return 1


def vct_a():
    return H_TOP * (np.arange(KE + 1)[::-1] / KE) ** 2
