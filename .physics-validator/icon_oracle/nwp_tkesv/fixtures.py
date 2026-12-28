"""Synthetic column fixtures of the TKESV oracle (votes A4-A6, RULES.md).

ICON ships no standalone driver for the scheme.  The atmosphere is the ten regime columns x
40 levels of ../turbdiff/fixtures.py (sea, tropics, stratocumulus, convective and stable
land, glacier, ice, lake, ...) plus fourteen variations of them (``SPECIAL``); surface
fluxes are bulk formulas of the same column.  They only have to be plausible: the oracle and
the port receive identical arrays.  ICON sign convention: surface fluxes positive downward.
Column and level numbers in the code are 0-based; level 0 is the model top.
"""
import importlib.util
from pathlib import Path

import numpy as np

from legoesm import constants as C
from legoesm.thermo import saturation_mixing_ratio

_spec = importlib.util.spec_from_file_location(
    "turbdiff_fixtures", Path(__file__).resolve().parent.parent / "turbdiff" / "fixtures.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

KE, NCOL, SEED = base.KE, 24, 20261224
KSTART_MOIST = base.kstart_moist(base.vct_a())   # 1-based, 22.5 km as ICON's default htop_moist_proc
DT = 60.0                                        # [s] dtime of ICON's one TKESV run script
SMALL = 1.0e-25                                  # mo_data_tkesv.f90 csmall_ts
TK_DEFAULT = (0.75, 0.75, 0.75, 4.0)             # tkhmin, tkmmin, tkhmin_strat, tkmmin_strat
NSTEPS, BANK_STEPS = 30, (1, 2, 30)

ATM_FULL = "rho epr u v t qv qc dp0 ut_sso vt_sso".split()
ATM_SFC = "ps gz0 t_g qv_s l_hori trop_mask innertrop_mask l_pat tkred_sfc tkred_sfc_h".split()
MOMENTS = "tke tt qq qt".split()


def _rng(i):
    return np.random.default_rng([SEED, i])


def special(a, zf):
    """columns 10-23: (base column, what is changed)"""
    r = _rng(0)
    src = [1, 0, 5, 2, 1, 3, 5, 8, 3, 6, 1, 0, 9, 3]
    out = {k: np.concatenate([v, v[src]]) for k, v in a.items()}
    z = np.concatenate([zf, zf[src]])
    t, u, v, qv, qc, epr = (out[k] for k in ("t", "u", "v", "qv", "qc", "epr"))
    c = 10                                   # free convection: calm, superadiabatic below 1 km
    u[c] = v[c] = 0.0
    t[c] = np.where(z[c] < 1000.0, t[c, -1] + 3.0 - 12.0e-3 * z[c], t[c])
    c = 11                                   # dry-neutral well-mixed layer with shear
    low = z[c] < 2000.0
    t[c] = np.where(low, 290.0 * epr[c], t[c])
    qv[c] = np.where(low, 5.0e-3, qv[c])
    c = 12                                   # strong, turning shear
    u[c] = 40.0 * np.sin(z[c] / 1500.0)
    v[c] = 25.0 * np.cos(z[c] / 900.0)
    c = 13                                   # 12 K inversion with a dry free atmosphere
    t[c] = np.where(z[c] > 1000.0, t[c] + 12.0, t[c])
    qv[c] = np.where(z[c] > 1000.0, 0.1 * qv[c], qv[c])
    c = 14                                   # edge of the tropics masks, reduced surface factors
    out["trop_mask"][c], out["innertrop_mask"][c] = 0.5, 0.3
    out["tkred_sfc"][c], out["tkred_sfc_h"][c] = 0.3, 0.5
    c = 15                                   # strong horizontal deformation on a 2.5 km grid
    out["l_hori"][c] = 2500.0
    out["hdef2"][c] = (1.0e-3 * (0.2 + r.random(KE + 1))) ** 2
    out["hdiv"][c] = 4.0e-4 * r.standard_normal(KE + 1)
    c = 16                                   # SSO / GWD tendency that accelerates the wind
    out["ut_sso"][c], out["vt_sso"][c] = 3.0e-5 * u[c], 3.0e-5 * v[c]
    c = 17                                   # glacier with a 25 K / 100 m inversion
    t[c] = t[c] - 25.0 * np.exp(-z[c] / 100.0)
    c = 18                                   # deep saturated, cloudy, conditionally unstable layer
    cl = (z[c] > 800.0) & (z[c] < 6000.0)
    qv[c] = np.where(cl, np.array([float(saturation_mixing_ratio(tt, pp)) for tt, pp in zip(t[c], out["prs"][c])]),
                     qv[c])
    qc[c] = np.where(cl, 1.0e-3, 0.0)
    t[c] = np.where(z[c] < 6000.0, t[c] - 1.0e-3 * z[c], t[c])
    c = 19                                   # cold and almost dry
    t[c], qv[c] = np.minimum(t[c], 225.0), 1.0e-8
    c = 20                                   # tropical column with an upper jet
    u[c] = u[c] + 60.0 * np.exp(-(((z[c] - 14000.0) / 2500.0) ** 2))
    out["innertrop_mask"][c] = 0.0
    out["gz0"][21], out["l_pat"][21] = 0.01, 50.0      # exact tie of the test gz0 < 0.01
    out["gz0"][22] = 0.0
    c = 23                                   # jagged: stable and unstable layers alternate
    t[c] = t[c] + 1.0 * r.standard_normal(KE)
    u[c], v[c] = u[c] + 2.0 * r.standard_normal(KE), v[c] + 2.0 * r.standard_normal(KE)
    qv[c] = qv[c] * r.uniform(0.5, 1.3, KE)
    return out


def surface(a):
    """bulk surface fluxes (positive downward), transfer velocity, tile-variance fluxes, TKE at ke+1"""
    z1 = 0.5 * (a["hhl"][:, -2] - a["hhl"][:, -1])
    wind = np.maximum(np.hypot(a["u"][:, -1], a["v"][:, -1]), 0.1)
    cd = (0.4 / np.log(z1 / np.maximum(a["gz0"] / C.g_icon, 1.0e-5))) ** 2
    tvm, rho, land = cd * wind, a["rho"][:, -1], a["fr_land"]
    s = {"tvm": tvm, "umfl_s": rho * tvm * a["u"][:, -1], "vmfl_s": rho * tvm * a["v"][:, -1],
         "shfl_s": -rho * C.c_pd * (tvm + 1.0e-3) * (a["t_g"] - a["t"][:, -1] - 9.8e-3 * z1),
         "qvfl_s": -rho * (tvm + 1.0e-3) * (a["qv_s"] - a["qv"][:, -1])}
    dt, dq = 0.05 + 0.6 * land, 1.0e-5 + 3.0e-4 * land            # tile contrasts
    s["lbc_tt"], s["lbc_tq"] = dt * s["shfl_s"], 0.5 * dt * s["qvfl_s"]
    s["lbc_qt"], s["lbc_qq"] = 0.5 * rho * dq * s["shfl_s"], rho * dq * s["qvfl_s"]
    return s, np.maximum(3.3 * cd * wind ** 2, 1.0e-4)


def grid(hhl):
    """ICON's inv_ddqz_z_half (levels 1 and ke+1 are not read by the scheme) and inv_ddqz_z_full"""
    half = np.empty_like(hhl)
    half[:, 1:-1] = 2.0 / (hhl[:, :-2] - hhl[:, 2:])
    half[:, 0], half[:, -1] = 2.0 / (hhl[:, 0] - hhl[:, 1]), 2.0 / (hhl[:, -2] - hhl[:, -1])
    return half, 1.0 / (hhl[:, :-1] - hhl[:, 1:])


def atmosphere():
    b = base.build()
    zf = 0.5 * (b["hhl"][:, :-1] + b["hhl"][:, 1:]) - b["hhl"][:, -1:]
    a = special({k: b[k] for k in ("hhl", "prs", "epr", "u", "v", "t", "qv", "qc", "dp0", "ut_sso", "vt_sso",
                                   "hdef2", "hdiv", "fr_land", *ATM_SFC)}, zf)
    rvd = C.R_v / C.R_d_icon - 1.0
    a["rho"] = a["prs"] / (C.R_d_icon * a["t"] * (1.0 + rvd * a["qv"] - a["qc"]))
    s, tke_sfc = surface(a)
    a.update(s)
    a["rdz_half"], a["rdz_full"] = grid(a["hhl"])
    a["tke"] = np.zeros_like(a["hhl"])
    a["tke"][:, -1] = tke_sfc                 # the only TKE level init_turb_tkesv reads
    return a


def sweep(a):
    """the 24 columns with random second moments, including unrealisable covariances"""
    r, s = _rng(1), (NCOL, KE + 1)
    a = dict(a)
    tke, tt, qq = 10.0 ** r.uniform(-4.6, 1.5, s), 10.0 ** r.uniform(-6.0, 1.0, s), 10.0 ** r.uniform(-14.0, -6.0, s)
    cor = r.uniform(-1.2, 1.2, s)
    for c in (5, 17, 18, 20):                 # variances balanced in theta_v and anticorrelated: Pt < 0
        qq[c] = tt[c] / 180.0 ** 2 * 10.0 ** r.uniform(-0.2, 0.2, KE + 1)
        cor[c] = r.uniform(-1.2, -0.9, KE + 1)
    tt[7] = qq[7] = 0.0
    tt[8] = 10.0 ** r.uniform(3.0, 6.0, KE + 1)          # above ttvarmax after the step
    tke[9] = 10.0 ** r.uniform(3.0, 7.0, KE + 1)         # above tkemax after the step
    qq[19], qq[12] = 10.0 ** r.uniform(-16.0, -6.0, KE + 1), 10.0 ** r.uniform(-8.0, -4.0, KE + 1)
    qt = cor * np.sqrt(tt * qq)
    tke[:, -1] = np.maximum(a["tke"][:, -1], 1.0e-4) * r.uniform(0.2, 5.0, NCOL)
    a.update(tke=tke, tt=tt, qq=qq, qt=qt)
    return a


def edge(a):
    """twelve columns, one exact special value each (vote A6)"""
    src = [0, 3, 1, 5, 0, 18, 5, 4, 2, 19, 3, 0]
    a = {k: v[src].copy() for k, v in sweep(a).items()}
    n = len(src)
    a["tke"][0] = a["tt"][0] = a["qq"][0] = a["qt"][0] = 0.0               # 0: no turbulence at all
    for k in ("qv", "qc", "qq", "qt", "qv_s", "qvfl_s", "lbc_tq", "lbc_qt", "lbc_qq"):
        a[k][1] = 0.0                                                      # 1: dry
    for k in ("u", "v", "hdef2", "hdiv", "umfl_s", "vmfl_s", "tvm", "ut_sso", "vt_sso"):
        a[k][2] = 0.0                                                      # 2: calm, no deformation, no drag
    a["epr"][3], a["t"][3], a["qv"][3], a["qc"][3] = 1.0, 300.0, 5.0e-3, 0.0
    a["rho"][3], a["dp0"][3] = 1.15, 1000.0                                # 3: N^2 = 0, so Ri = 0 exactly
    a["tke"][4] = 1.0e60                                                   # 4: tau < small
    a["qc"][5] = np.where(np.arange(KE) + 1 < KSTART_MOIST, 0.0, SMALL)     # 5: interpolated qc == small
    a["tt"][6], a["qq"][6], a["qt"][6] = 0.0, 0.0, -1.0e-6                 # 6: covariance without variances
    a["tke"][7] = 5.0e-5                                                   # 7: tke == tkemin
    for k in ("shfl_s", "qvfl_s", "lbc_tt", "lbc_tq", "lbc_qt", "lbc_qq"):
        a[k][8] = 0.0                                                      # 8: no scalar surface flux
    a["hdef2"][9] = 0.0                                                    # 9: divergence without deformation
    a["hdiv"][9] = np.abs(a["hdiv"][9]) + 1.0e-6
    a["gz0"][10], a["l_pat"][10] = 0.01, 50.0                              # 10: gz0 == 0.01
    a["tt"][11], a["qq"][11], a["qt"][11] = SMALL, SMALL, 0.0              # 11: variances == small
    assert n == len(a["ps"])
    return a


RI_LIST = [-1.0e4, -101.0, -99.0, -30.0, -10.0, -3.0, -1.0, -0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.15, 0.2, 0.25,
           0.3, 0.5, 0.7, 0.9, 0.94, 0.96, 3.0, 100.0]


def ri_profiles(a):
    """init_turb_tkesv over dry columns of constant shear (below 3 km, constant wind above) and
    stratification, one nominal Richardson number per column; columns 1 and 12 carry a 0.5 s-1 shear, column 2 a 90 K jump (upper clips)"""
    a = {k: v.copy() for k, v in a.items()}
    for k in ("hhl", "epr", "gz0"):
        a[k][:] = a[k][1]
    z = 0.5 * (a["hhl"][:, :-1] + a["hhl"][:, 1:]) - a["hhl"][:, -1:]
    a["rdz_half"], a["rdz_full"] = grid(a["hhl"])
    ri = np.array(RI_LIST)[:, None]
    n2 = np.where(ri < 0.0, -5.0e-5, 5.0e-5) * (ri != 0.0)
    s = np.sqrt(np.where(ri != 0.0, n2 / np.where(ri == 0.0, 1.0, ri), 1.0e-4))
    s[[1, 12]], n2[[1, 12]] = 0.5, np.array([[-101.0], [0.1]]) * 0.25
    th = 300.0 * np.exp(np.clip(n2 / C.g_icon, -1.0e-5, 1.0e-5) * z)
    th[12] = 300.0 + 0.7 * np.minimum(z[12], 100.0)
    th[2] = np.where(np.arange(KE) < 30, 390.0, 300.0)
    a["t"], a["u"], a["v"] = th * a["epr"], s * np.minimum(z, 3000.0), 0.0 * z
    a["u"][2] = 60.0 * (np.arange(KE) < 30)
    a["qv"], a["qc"] = 0.0 * z, 0.0 * z
    return a


def aligned(a, dqsdt):
    """init_turb_tkesv over 24 columns with one jump each, in which humidity changes along the
    saturation curve (dq = Exner * dqs/dT * dtheta at that half level): the variance of the
    saturation deficit is a difference of equal numbers, so the clips :3333 and :3334 see
    round-off of either sign.  dqsdt(T, p): ICON's own derivative, from the compiled library."""
    a = {k: v.copy() for k, v in a.items()}
    for k in ("hhl", "gz0"):
        a[k][:] = a[k][1]
    a["rdz_half"], a["rdz_full"] = grid(a["hhl"])
    j = 30                                                      # first full level below the jump
    z, up = a["hhl"], np.arange(KE) < j
    w = (z[:, j] - z[:, j + 1]) / (z[:, j - 1] - z[:, j + 1])      # weight of the level above (:hwght)
    t0, dth = np.linspace(255.0, 303.0, NCOL), np.linspace(0.4, 6.0, NCOL)
    p = dqsdt(t0 + dth * w, np.full(NCOL, C.p0ref_icon))
    a["epr"], a["qc"], a["v"] = np.ones((NCOL, KE)), np.zeros((NCOL, KE)), np.zeros((NCOL, KE))
    a["t"], a["qv"] = t0[:, None] + dth[:, None] * up, 1.0e-3 + (p * dth)[:, None] * up
    a["u"] = np.full((NCOL, 1), 8.0) * up
    return a


# ---- step options: every case on the sweep changes one thing against ``STEP``
STEP = dict(kstart_moist=KSTART_MOIST, ltmpcor=1, omit=0, dt=DT, tk=TK_DEFAULT, satpres=1, over={})
SWEEP_VARIANTS = {
    "sweep_kstart1": dict(kstart_moist=1),
    "sweep_noltmpcor": dict(ltmpcor=0),
    "sweep_omit1": dict(omit=1),
    "sweep_omit2": dict(omit=2),
    "sweep_nostrat": dict(tk=(0.75, 0.75, 0.0, 0.0)),
    "sweep_global_tk": dict(tk=(0.6, 0.75, 1.0, 1.5)),
    "sweep_satpres2": dict(satpres=2),
    "sweep_dt360": dict(dt=360.0),
    "sweep_hdiv0": dict(over={"hdiv": 0.0}),
    # order of the products :1876-1895 (numbers for which another order rounds differently at many heights); the second
    # over smooth land, inside the edge of the tropics masks
    "sweep_tkred": dict(over={"tkred_sfc": 0.43, "tkred_sfc_h": 0.71}),
    "sweep_smooth": dict(over={"tkred_sfc": 0.43, "tkred_sfc_h": 0.71, "gz0": 5.0e-3, "l_pat": 50.0,
                               "trop_mask": 0.45, "innertrop_mask": 0.85}),
}
INIT_VARIANTS = {"init_omit1": dict(omit=1), "init_omit2": dict(omit=2), "init_satpres2": dict(satpres=2)}


# ---- direct calls of the small routines
def kernels():
    r = _rng(2)
    k = {}
    temp, pres = np.meshgrid(np.linspace(180.0, 330.0, 301), [1.0e3, 2.0e4, 6.0e4, 1.013e5], indexing="ij")
    k["thermo"] = {"temp": temp.ravel(), "pres": pres.ravel()}
    s = (48, 26)
    bvf = np.where(r.random(s) < 0.5, 1.0, -1.0) * 10.0 ** r.uniform(-9.0, -2.0, s)
    bvf[0] = 0.0
    s2 = 10.0 ** r.uniform(-9.0, -1.0, s)
    s2[1] = 0.0
    length = 10.0 ** r.uniform(-1.0, 2.3, s)
    pt = 10.0 ** r.uniform(-12.0, 1.0, s)
    tke = 10.0 ** r.uniform(-5.0, 2.0, s)
    tke[2] = 0.0
    k["stabfun"] = {"c_eps_v": np.where(bvf < 0.0, 2.75 ** -1.5, 3.33 ** -1.5), "tke": tke, "length": length,
                    "s2": s2, "bvf": bvf, "pt": pt}
    rc = 2.0 ** -10                          # exact ties: q1 = svar / rcld is exact for a power of two
    ties = [0.0, -0.0, -2.0, -1.6, 1.6]
    sv, rcld = [], []
    for q in ties:
        for x in (np.nextafter(q * rc, -1.0), q * rc, np.nextafter(q * rc, 1.0)):
            sv.append(x), rcld.append(rc)
    for x in (0.0, -0.0, 1.0e-4, -1.0e-4, 1.0e-26):        # rcld <= small: the 0/1 scheme
        for w in (0.0, SMALL, np.nextafter(SMALL, 1.0)):
            sv.append(x), rcld.append(w)
    n = 640 - len(sv)
    w = 10.0 ** r.uniform(-9.0, -2.0, n)
    sv, rcld = np.r_[sv, w * r.uniform(-6.0, 4.0, n)], np.r_[rcld, w]
    sv[-20:] = -rcld[-20:] * r.uniform(50.0, 80.0, 20)       # exp(q1 - 1) around small
    qt = np.where(r.random(640) < 0.2, 10.0 ** r.uniform(-9.0, -5.0, 640), 10.0 ** r.uniform(-3.0, -1.7, 640))
    qt[:len(ties) * 3 + 15] = 1.0e-2
    k["cloud"] = {"svar": sv.reshape(32, 20), "rcld": rcld.reshape(32, 20), "q_t": qt.reshape(32, 20)}
    n, ke = 16, 24
    dz = np.sort(r.uniform(10.0, 900.0, (n, ke)), axis=1)[:, ::-1]
    hhl = np.concatenate([np.cumsum(dz[:, ::-1], axis=1)[:, ::-1], np.zeros((n, 1))], axis=1)
    rho = 1.2 * np.exp(-hhl / 8000.0)
    solve = {"hhl": hhl, "coef": 10.0 ** r.uniform(-5.0, 3.0, (n, ke + 1)), "field": r.normal(0.0, 10.0, (n, ke)),
             "source": r.normal(0.0, 1.0e-2, (n, ke)), "lin_term": -10.0 ** r.uniform(-5.0, 0.0, (n, ke)),
             "rho_fl": np.sqrt(rho[:, :-1] * rho[:, 1:]), "rho_hl": rho, "low_bc": r.normal(0.0, 1.0, n),
             "upp_bc": r.normal(0.0, 10.0, n), "tvm": 10.0 ** r.uniform(-4.0, -1.0, n)}
    k["solve"] = solve
    x, y = r.uniform(-3.0, 3.0, 400) * 10.0 ** r.uniform(-4.0, 3.0, 400), 10.0 ** r.uniform(-5.0, 4.0, 400)
    x[:2], y[:2] = 0.0, [0.0, 1.0]
    k["stab2_5"] = {"x": x, "y": y}
    return k


# (name, grid, low: 1 Dirichlet / 2 Neumann, kst): the four combinations turb_tkesv uses
SOLVES = [("tke", 1, 1, 1), ("variance", 1, 2, 1), ("scalar", 2, 2, 1), ("qc", 2, 2, 5), ("wind", 2, 1, 1)]
