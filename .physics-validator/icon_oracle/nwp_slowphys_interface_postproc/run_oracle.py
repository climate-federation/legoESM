"""ICON 2026.10 slow-physics interface post-processing: compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_slowphys_oracle.sbatch; RULES.md in this directory).

  fixtures LIB OUT_DIR   run every fixture, bank inputs before and outputs after each call
                         (OUT_DIR/<name>.npz + meta.json)
  compare DIR_A DIR_B    bitwise comparison of every array of two runs, and of their meta.json
                         (exit 0 = equal, 4 = a difference was found; any other status is a crash)
  census DIR             how often each arm of every IF / MIN / MAX / SIGN is taken on the banked
                         inputs (numpy re-evaluation of the switch ARGUMENTS: a census of the
                         fixtures, NOT an oracle; gcov cannot see branchless MIN / MAX at -O0).
                         The operand order of a compiled MIN / MAX shows only on a (+0, -0) pair
                         or a NaN; the census counts the signed-zero pairs the fixtures plant.

Five oracle entries (oracle_wrapper.f90; a sixth returns the constants), each ICON's own lines:
  conv_pre   mo_nwp_conv_interface.f90:284-347   inputs of cumastrn
  conv_post  mo_nwp_conv_interface.f90:654-814   post-processing of cumastrn's output
  sso        mo_nwp_gw_interface.f90:117-129, :180-205   SSO limit profile, x 0.125, cap
  gwd        mo_nwp_gw_interface.f90:255-277     non-orographic GWD x 0.125, cap 0.05
  cldcov     mo_nwp_cldcov_interface.f90:229-240, :434-447 -> nwp_cldcov_sanity_check (:512-571)

Fixtures (votes Q8, Q10, Q11).  "Realistic" inputs are outputs of the compiled ICON schemes
already banked in this repository (tiedtke_bechtold, sso_cosmo, gwd_wms, cloud_cover); what
those banks lack is built here and banked as input: rho = p / (rd T), k850 by the rule of
mo_nwp_phy_init.f90:1368-1387, t_2m = T(lowest level) + seeded offset in [-3, 3] K, seeded w
and radiation / turbulence tendencies.  "Synthetic" columns are seeded draws with designed
cells on both sides of every switch and on exact ties.  Synthetic stress, not climate.
"Band" fixtures (vote C13): columns inside the smoothing bands of the JAX port's default.
Pure outputs are prefilled with NaN: a NaN left in a banked output marks a cell ICON's lines do
not write (vote Q7); the expected set of such cells is asserted.  No NaN inputs except in
array slots ICON must not read (rain/snow flux above the surface level).
Arrays [column, level], level 0 = model top.  Verdict lines start with RESULT.  Bitwise =
identical bytes."""
import argparse
import ctypes as C
import json
import sys
from pathlib import Path

import numpy as np

BANKS = Path(__file__).resolve().parents[1]
TB, SSO, GWD, CLD = (BANKS / d / "banked/fixtures" for d in ("tiedtke_bechtold", "sso_cosmo", "gwd_wms", "cloud_cover"))
_I = C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
CONSTANTS = ("grav", "alf", "alv", "als", "cvd", "cpd", "tmelt", "rd", "zcldlim", "lfocvd", "lvocvd", "lsocvd",
             "cpdocvd", "ticeini")
QV, QC, QI, QR, QS = range(5)        # tracer slots (stubs.f90: iqv..iqs = 1..5)
H850 = 1457.235199                   # [m] mo_nwp_phy_init.f90:1355 h850_standard (fixture input k850)
SSO_GRIDS = {"l90_default": (90, 75000.0, 1.8), "l90_strong": (90, 75000.0, 1.8),
             "l60_enhanced": (60, 30000.0, 1.5)}   # sso_cosmo/run_oracle.py fixture grids (ke, top [m], exponent)
SSO_FACTORS = (1.0, 8.0)             # raw banked tendency x factor (8: the 0.05 cap binds below 20 km)
TB_SETS = ("N40_L32", "N40_L137", "N40_STRESS")
N_SITES = 43                         # census sites; any other count fails the job (an empty census cannot pass)
CLD_SETS = {"koe_base": ("cc_tot", "qv_tot", "qc_tot", "qi_tot", 1), "koe_base_k5": ("cc_tot", "qv_tot", "qc_tot", "qi_tot", 5),
            "cosmo_base": ("zclc", "zwv", "zclwc", "zciwc", 3), "simple_gridscale": ("cc_tot", "qv_tot", "qc_tot", "qi_tot", 1)}


def _f(a):
    return np.array(a, dtype=np.float64, order="F", copy=True)


def _i(a):
    return np.array(a, dtype=np.int32, order="F", copy=True)


def _nan(*shape):
    return _f(np.full(shape, np.nan))


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


class Oracle:
    def __init__(self, lib):
        L = self.lib = C.CDLL(str(lib))
        L.oracle_constants.argtypes = [_PD]
        L.oracle_conv_pre.argtypes = [_I] * 4 + [_PD] * 18
        L.oracle_conv_post.argtypes = [_I] * 7 + [_PD] * 6 + [_PI] * 4 + [_PD] * 15
        L.oracle_sso_post.argtypes = [_I] * 4 + [_PD] * 4
        L.oracle_gwd_post.argtypes = [_I] * 2 + [_PD] * 2
        L.oracle_cldcov.argtypes = [_I] * 3 + [_PD] * 3

    def constants(self):
        c = _nan(len(CONSTANTS))
        self.lib.oracle_constants(c)
        return dict(zip(CONSTANTS, c.tolist()))

    @staticmethod
    def _run(fn, ints, ins, order, inout, outs):
        """ins: INTENT(IN) arrays; inout: state arrays (banked before and after); outs: pure outputs
        (NaN prefilled).  order = the C argument names after the integers."""
        ins = {k: (_i(v) if np.asarray(v).dtype.kind == "i" else _f(v)) for k, v in ins.items()}
        before = {k: v.copy() for k, v in ins.items()}
        state = {k: _f(v) for k, v in inout.items()}
        before.update({k: v.copy() for k, v in state.items()})
        out = {k: _nan(*s) for k, s in outs.items()}
        pool = {**ins, **state, **out}
        fn(*ints, *(pool[k] for k in order))
        changed = [k for k in ins if not same(ins[k], before[k])]
        if changed:
            raise RuntimeError(f"INTENT(IN) arrays modified by the oracle: {changed}")
        return before, {**state, **out}

    def conv_pre(self, a, kstart, inwp_turb):
        n, L = a["rho"].shape
        order = ("w", "rho", "tracer", "ddt_tracer_adv", "ddt_tracer_turb", "ddt_temp_radsw", "ddt_temp_radlw",
                 "ddt_temp_turb", "ddt_temp_dyn", "qhfl_s", "shfl_s", "z_omega_p", "z_dtdqv", "z_dtdt", "z_dtdt_sv",
                 "z_plitot", "z_qhfl", "z_shfl")
        outs = {k: (n, L) for k in order[11:16]}
        outs.update(z_qhfl=(n, L + 1), z_shfl=(n, L + 1))
        return self._run(self.lib.oracle_conv_pre, (n, L, kstart, inwp_turb), {k: a[k] for k in order[:11]}, order, {}, outs)

    def conv_post(self, a, kstart, inwp_gscp, ldetrain, l_lpi, l_lfd):
        n, L = a["temp"].shape
        ins = ("z_dtdt", "z_dtdt_sv", "temp", "rho", "u", "v", "mtop_con", "k850", "k950", "ktype", "t_2m",
               "rain_con_rate_3d", "snow_con_rate_3d", "z_ddspeed", "lpi_con", "mlpi_con", "lfd_con")
        state = ("ddt_temp_pconv", "ddt_tracer_pconv", "lpi_con_max", "mlpi_con_max", "lfd_con_max")
        outs = ("rain_con_rate", "snow_con_rate", "con_gust")
        return self._run(self.lib.oracle_conv_post, (n, L, kstart, inwp_gscp, int(ldetrain), int(l_lpi), int(l_lfd)),
                         {k: a[k] for k in ins}, ins + state + outs, {k: a[k] for k in state}, {k: (n,) for k in outs})

    def sso(self, vct_a, nshift, du, dv):
        n, L = du.shape
        if len(vct_a) < nshift + L + 1:
            raise SystemExit(f"vct_a has {len(vct_a)} half levels, ICON reads {nshift + L + 1}")
        return self._run(self.lib.oracle_sso_post, (n, L, nshift, len(vct_a)), {"vct_a": vct_a},
                         ("vct_a", "ddt_u_sso", "ddt_v_sso", "ssolim"), {"ddt_u_sso": du, "ddt_v_sso": dv}, {"ssolim": (L,)})

    def gwd(self, du, dv):
        n, L = du.shape
        return self._run(self.lib.oracle_gwd_post, (n, L), {}, ("ddt_u_gwd", "ddt_v_gwd"),
                         {"ddt_u_gwd": du, "ddt_v_gwd": dv}, {})

    def cldcov(self, tracer, clc, tot_cld, kstart):
        n, L = clc.shape
        return self._run(self.lib.oracle_cldcov, (n, L, kstart), {"tracer": tracer}, ("tracer", "clc", "tot_cld"),
                         {"clc": clc, "tot_cld": tot_cld}, {})


# --------------------------------------------------------------------------- fixture inputs
def _k850(hag):
    """1-based k850 by mo_nwp_phy_init.f90:1368-1387 (lowest index whose height above ground is
    below h850_standard; floor 2 at :1387)."""
    n, L = hag.shape
    k = np.full(n, L)
    for c in range(n):
        for jk in range(L, 0, -1):
            if hag[c, jk - 1] < H850:
                k[c] = jk
            else:
                break
    return np.maximum(k, 2).astype(np.int32)


def _slots(n, L, rng, scale, **named):
    """[n, L, 5] tracer-slot array: named slots given, the others seeded."""
    a = rng.normal(0.0, scale, (n, L, 5))
    for k, v in named.items():
        a[:, :, {"qv": QV, "qc": QC, "qi": QI, "qr": QR, "qs": QS}[k]] = v
    return a


def tb_conv_pre(c, name, seed):
    z = np.load(TB / f"{name}.npz")
    rng = np.random.default_rng(seed)
    T, p = z["in_pten"], z["in_pap"]
    n, L = T.shape
    return dict(
        w=rng.normal(0.0, 0.3, (n, L + 1)), rho=p / (c["rd"] * T),
        tracer=_slots(n, L, rng, 1e-4, qc=z["in_plen"], qi=z["in_pien"]),
        ddt_tracer_adv=_slots(n, L, rng, 1e-8, qv=z["in_ptenqa"]), ddt_tracer_turb=_slots(n, L, rng, 2e-8),
        ddt_temp_radsw=rng.uniform(0.0, 3e-5, (n, L)), ddt_temp_radlw=rng.uniform(-4e-5, 0.0, (n, L)),
        ddt_temp_turb=rng.normal(0.0, 2e-5, (n, L)), ddt_temp_dyn=z["in_ptenta"],
        qhfl_s=z["in_qhfl_s"], shfl_s=z["in_shfl_s"]), int(z["in_ktdia"])


def synth_conv_pre(seed, n=24, L=20):
    """Wide magnitudes so the order of the four-term temperature sum is observable; +-0 cells."""
    rng = np.random.default_rng(seed)
    big = 10.0 ** rng.uniform(-9, -3, (n, L))
    a = dict(
        w=rng.normal(0.0, 1.0, (n, L + 1)), rho=rng.uniform(0.05, 1.3, (n, L)),
        tracer=_slots(n, L, rng, 1e-4, qc=10.0 ** rng.uniform(-9, -3, (n, L)), qi=10.0 ** rng.uniform(-10, -4, (n, L))),
        ddt_tracer_adv=_slots(n, L, rng, 1e-7), ddt_tracer_turb=_slots(n, L, rng, 1e-7),
        ddt_temp_radsw=big, ddt_temp_radlw=-big * (1.0 + rng.normal(0.0, 1e-9, (n, L))),
        ddt_temp_turb=rng.normal(0.0, 1e-12, (n, L)), ddt_temp_dyn=rng.normal(0.0, 1e-4, (n, L)),
        qhfl_s=-rng.uniform(0.0, 2e-4, n), shfl_s=rng.normal(-20.0, 60.0, n))
    a["w"][0] = 0.0
    a["w"][1] = -0.0
    for k in ("ddt_temp_radsw", "ddt_temp_radlw", "ddt_temp_turb", "ddt_temp_dyn"):
        a[k][2] = 0.0
    a["tracer"][3, :, QC], a["tracer"][3, :, QI] = 0.0, -0.0
    return a


def tb_conv_post(c, name, seed):
    z = np.load(TB / f"{name}.npz")
    rng = np.random.default_rng(seed)
    T, p = z["in_pten"], z["in_pap"]
    n, L = T.shape
    flux = lambda k: np.concatenate([np.full((n, L), np.nan), z[k][:, -1:]], axis=1)
    tend = np.stack([z[f"out_ptenrho{s}"] for s in "qlirs"], axis=2)
    return dict(
        z_dtdt=z["out_ptent"], z_dtdt_sv=z["in_ptent"], temp=T, rho=p / (c["rd"] * T), u=z["in_puen"], v=z["in_pven"],
        mtop_con=z["out_kctop"], k850=_k850(z["in_pgeo"] / c["grav"]), k950=z["in_k950"], ktype=z["out_ktype"],
        t_2m=T[:, -1] + rng.uniform(-3.0, 3.0, n), rain_con_rate_3d=flux("out_pmflxr"),
        snow_con_rate_3d=flux("out_pmflxs"), z_ddspeed=z["out_pvddraf"], lpi_con=z["out_lpi"], mlpi_con=z["out_mlpi"],
        lfd_con=z["out_lfd"], ddt_temp_pconv=rng.normal(0.0, 1e-3, (n, L)), ddt_tracer_pconv=tend,
        lpi_con_max=rng.uniform(0.0, 5.0, n), mlpi_con_max=rng.uniform(0.0, 5.0, n),
        lfd_con_max=rng.uniform(0.0, 5.0, n)), int(z["in_ktdia"])


CONVFAC_OFFSETS = ((-2.0, 3.0), (0.0, 3.0), (0.5, -1.0), (0.5, 0.0), (0.5, 0.5), (0.5, 2.0), (2.0, 2.0),
                   (0.125, 0.25), (4.0, 0.25), (1.0, 1.0))   # (T(k950) - tmelt, t_2m - (tmelt + 1.5)) [K]
TTOP_OFFSETS = (0.0, -6.0, -0.5, 3.0, -2.0, -4.0, -1.0, 0.25)   # T(mtop_con) - ticeini [K]
DDSPEED = (0.0, 0.7, 2.0, 30.0, 1.0, 2.5, float(np.nextafter(2.0, 0.0)), 14.5)   # [m/s]
KTYPE = (1, 1, 2, 0, 1, 3)


def synth_conv_post(c, seed, kstart, n=24, L=20):
    rng = np.random.default_rng(seed)
    tice, tmelt = c["ticeini"], c["tmelt"]
    col = np.arange(n)
    T = rng.uniform(240.0, 275.0, (n, L))
    mtop = rng.integers(max(kstart, 4), L - 5, n).astype(np.int32)     # 1-based, in [4, L-6]
    k950 = rng.integers(L - 2, L + 1, n).astype(np.int32)              # L-2 .. L
    k850 = rng.integers(L - 6, L - 2, n).astype(np.int32)              # L-6 .. L-3
    k850[0] = k950[0] = 2                # floor of mo_nwp_phy_init.f90:1385-1387: both read levels 1, 2
    T[col, mtop - 1] = tice + np.resize(TTOP_OFFSETS, n)
    T[1, L - 4] = tice                                   # tie: T > ticeini is false
    T[2, L - 4] = np.nextafter(tice, np.inf)
    T[3, L - 4] = tice + 4.0                             # 0.25 (T - ticeini) = 1: tie of MIN(1, .)
    T[4, L - 4] = tice + 2.0
    d1, d2 = np.resize(CONVFAC_OFFSETS, (n, 2)).T
    T[col, k950 - 1] = tmelt + d1
    ti = np.where(rng.random((n, L)) < 0.6, 10.0 ** rng.uniform(-9, -6, (n, L)), -10.0 ** rng.uniform(-10, -7, (n, L)))
    ti[rng.random((n, L)) < 0.1] = 0.0
    ti[5] = -0.0
    ti[1:5, L - 4] = 1.0e-7                              # the tie cells above carry a positive ice tendency
    sv = rng.normal(0.0, 5e-5, (n, L))
    dt = sv + rng.normal(0.0, 2e-4, (n, L))
    dt[6] = sv[6]                                        # no convective heating: difference exactly 0
    u, v = rng.normal(0.0, 8.0, (n, L)), rng.normal(0.0, 8.0, (n, L))
    for a in (u, v):                                     # stronger / weaker wind at the 850 hPa pair
        f = np.where(col % 2 == 0, 2.0, 0.3)
        a[col, k850 - 1] *= f
        a[col, k850 - 2] *= f
    rain, snow = rng.uniform(0.0, 2e-4, n), rng.uniform(0.0, 1e-4, n)
    rain[::5], snow[::4] = 0.0, 0.0
    sfc = lambda x: np.concatenate([np.full((n, L), np.nan), x[:, None]], axis=1)
    lpi, mlpi, lfd = (rng.uniform(0.0, 5.0, n) for _ in range(3))
    lpimax, mlpimax, lfdmax = (rng.uniform(0.0, 5.0, n) for _ in range(3))
    lpimax[6], mlpimax[7], lfdmax[8] = lpi[6], mlpi[7], lfd[8]          # ties of the running maxima
    lpimax[9], lpi[9] = -0.0, 0.0        # zeros of opposite sign: the only finite pairs on which the
    mlpimax[10], mlpi[10] = 0.0, -0.0    # operand order of the compiled MAX shows (vote R10)
    lfdmax[11], lfd[11] = -0.0, 0.0
    return dict(
        z_dtdt=dt, z_dtdt_sv=sv, temp=T, rho=rng.uniform(0.2, 1.25, (n, L)), u=u, v=v, mtop_con=mtop, k850=k850,
        k950=k950, ktype=np.resize(KTYPE, n).astype(np.int32), t_2m=(tmelt + 1.5) + d2,
        rain_con_rate_3d=sfc(rain), snow_con_rate_3d=sfc(snow), z_ddspeed=np.resize(DDSPEED, n), lpi_con=lpi,
        mlpi_con=mlpi, lfd_con=lfd, ddt_temp_pconv=rng.normal(0.0, 1e-3, (n, L)),
        ddt_tracer_pconv=_slots(n, L, rng, 1e-7, qc=rng.uniform(-1e-8, 5e-7, (n, L)), qi=ti,
                                qr=rng.uniform(0.0, 1e-7, (n, L)), qs=rng.uniform(0.0, 1e-7, (n, L))),
        lpi_con_max=lpimax, mlpi_con_max=mlpimax, lfd_con_max=lfdmax)


def sso_grid(name):
    ke, top, expo = SSO_GRIDS[name]
    return top * ((ke - np.arange(ke + 1, dtype=np.float64)) / ke) ** expo


def _cap_cells(du, dv, cap, lev):
    """Designed columns 0..7 on the levels `lev` (where the limit is `cap`): +-0, +-cap, neighbours."""
    for a, s in ((du, 1.0), (dv, -1.0)):
        a[0], a[1] = 0.0, -0.0
        a[2, lev], a[3, lev] = s * cap, -s * cap
        a[4, lev], a[5, lev] = s * np.nextafter(cap, 1.0), s * np.nextafter(cap, 0.0)
        a[6, lev], a[7, lev] = 10.0 * cap, -1.0e-3 * cap


SYNTH_ZH = (60000.0, 52000.0, 45000.0, 40000.0, 36000.0, 33000.0, 30000.0, 27000.0, 24000.0, 22000.0, 20500.0,
            19500.0, 18000.0, 15000.0, 12000.0, 9000.0, 6000.0, 3500.0, 1500.0, 500.0, 0.0)   # level 10: zf = 20000
SYNTH_PARENT = (75000.0, 70000.0, 65000.0)        # nshift_total = 3 parent levels above the nest
LOW_ZH = (18000.0, 15000.0, 12000.0, 9000.0, 6000.0, 3500.0, 1500.0, 500.0, 0.0)              # all zf <= 20 km


def synth_tend(seed, n, L, sigma):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, (n, L)), rng.normal(0.0, sigma, (n, L))


def synth_low(seed, n=12, L=8):
    """Top-level cells: 0.4 x 0.125 = 0.05 (tie), 0.5 -> capped, 0.2 -> kept; cap cells below."""
    du, dv = synth_tend(seed, n, L, 0.05)
    _cap_cells(du, dv, 0.05, slice(1, None))
    for a in (du, dv):
        a[2:6, 0] = (0.4, -0.4, 0.5, 0.2)
    return du, dv


def synth_cldcov(c, seed, n=24, L=20):
    rng = np.random.default_rng(seed)
    zl = c["zcldlim"]
    qv = 10.0 ** rng.uniform(-6, -2, (n, L))
    qc = np.where(rng.random((n, L)) < 0.5, 10.0 ** rng.uniform(-9, -3.5, (n, L)), 0.0)
    qi = np.where(rng.random((n, L)) < 0.5, 10.0 ** rng.uniform(-9, -3.5, (n, L)), 0.0)
    qct, qit = qc * rng.uniform(0.5, 3.0, (n, L)), qi * rng.uniform(0.5, 3.0, (n, L))
    cc = rng.uniform(0.0, 1.0, (n, L))
    e = qc[0] + qi[0] + 1.2 * qv[0]
    qct[0], qit[0] = 0.6 * e, 0.4 * e                    # limiter, both phases
    qct[1], qit[1] = qc[1] + qi[1] + qv[1], 0.0          # limiter, liquid only (zf_ice = 0)
    qct[2], qit[2] = 0.0, qc[2] + qi[2] + qv[2]          # limiter, ice only (zf_ice = 1)
    qv[3], qc[3], qi[3], qct[3], qit[3] = 1e-9, 0.0, 0.0, 3e-9, 2e-9      # limiter below zcldlim: qc clip binds
    qv[4], qc[4], qi[4], qct[4], qit[4] = 1e-10, -1e-9, 0.0, 2e-8, 3e-8   # negative total water: both clips bind
    qv[5], qc[5], qi[5], qct[5], qit[5] = 0.0, 0.0, -1e-12, 0.0, 5e-8     # negative ice: qi clip, qc tie at 0
    qct[6], qit[6] = 3e-9, 4e-9                          # epsilon cloud
    qct[7], qit[7] = zl, 0.0                             # tie: sum = zcldlim is kept
    qct[8], qit[8] = np.nextafter(zl, 0.0), 0.0
    k = 0                                                # tie qv_tot = 0.1 qv: qv - (qv - 0.1 qv) == 0.1 qv
    while k < L:
        x = 10.0 ** rng.uniform(-6, -2)
        t = x - 0.1 * x
        if x - t == 0.1 * x:
            qv[9, k], qv[10, k] = x, x
            qct[9, k], qct[10, k] = t, np.nextafter(t, 1.0)
            k += 1
    qc[9:11], qi[9:11], qit[9:11] = 0.0, 0.0, 0.0
    qct[11], qit[11] = 0.0, 0.0                          # clear sky with a stale cover
    qv[12], qc[12], qi[12], qct[12], qit[12] = 1e-9, 0.0, 0.0, zl, 0.0   # limiter with sum = zcldlim (tie of the MAX)
    # vote R10: MAX(0, -0.0) at :555 (qc_tot = -0.0, zf_ice = 1), cloud kept (0.9 qv >= zcldlim) so :561 leaves the sign
    qv[13], qc[13], qi[13], qct[13], qit[13] = 1e-6, 0.0, 0.0, -0.0, 2e-6
    tracer = _slots(n, L, rng, 1e-5, qv=qv, qc=qc, qi=qi)
    return tracer, cc, np.stack([rng.uniform(0.0, 1e-2, (n, L)), qct, qit], axis=2)


BAND = (0.25, 0.5, 0.75)              # position inside a one-sided smoothing band
TIE = (-0.005, 0.0, 0.005)           # relative offset around a MIN / MAX tie (band +-0.01)


def band_conv_post(c, L=8):
    """Columns INSIDE the smoothing bands of the JAX port's default (votes C2-C4, C8, C11, C13), one switch
    site per group of three columns, no other switch inside its band.  Groups: 0 tendency gate
    (band 1e-12 kg m-3 s-1), 1 MIN(1, .) and 2 MAX(0, .) of wfac, 3 T(mtop_con), 4 T(k950), 5 t_2m, 6 MIN(1, .)
    of convfac, 7 wind-speed difference, 8 MIN(1, 0.5 z_ddspeed), 9 the three running maxima together (separate
    inputs and outputs).  Column 30 (calm) and 31 (neutral) are in no band.  ICON's test T > ticeini has no band
    either: the port keeps it exact (vote C3).  Outside groups 7 and 8 the winds at 850 and 950 hPa are equal, so the
    gust's MAX(0, .) sits on its threshold, where both forms give 0."""
    n, tice, tmelt = 32, c["ticeini"], c["tmelt"]
    T, u = np.full((n, L), 250.0), np.full((n, L), 5.0)
    T[:, 1], T[:, L - 1] = 270.0, 270.0                  # mtop_con = 2 warm, k950 = nlev below freezing
    t2, dd, ti, new = np.full(n, 270.0), np.full(n, 30.0), np.zeros((n, L)), np.full(n, 1.0)
    for i, (f, d) in enumerate(zip(BAND, TIE)):
        g = lambda k: 3 * k + i
        ti[g(0), 3], T[g(0), 3] = f * 1e-12, tice + 1.0
        ti[[g(1), g(2), g(3)], 3] = 1e-7
        T[g(1), 3], T[g(2), 3], T[g(3), 3] = tice + 4.0 * (1.0 + d), tice + 0.04 * f, tice + 2.0
        T[g(3), 1] = tice - 0.1 * f
        T[g(4), L - 1], t2[g(4)] = tmelt + 0.1 * f, tmelt + 3.5
        T[g(5), L - 1], t2[g(5)] = tmelt + 2.0, (tmelt + 1.5) + 0.1 * f
        T[g(6), L - 1], t2[g(6)] = tmelt + 1.0, (tmelt + 1.5) + (1.0 + d)
        u[g(7), :6], u[g(7), 6:] = 10.0 + 0.2 * f, 10.0
        u[g(8), :6], u[g(8), 6:], dd[g(8)] = 15.0, 5.0, 2.0 * (1.0 + d)
        new[g(9)] = 5.0 * (1.0 + 0.02 * f)
    u[30] = 0.0
    sfc = lambda x: np.concatenate([np.full((n, L), np.nan), np.full((n, 1), x)], axis=1)
    lev = lambda k: np.full(n, k, np.int32)
    stored = np.full(n, 5.0)
    return dict(
        z_dtdt=np.full((n, L), 1e-4), z_dtdt_sv=np.full((n, L), 1e-5), temp=T, rho=np.full((n, L), 0.7), u=u,
        v=np.zeros((n, L)), mtop_con=lev(2), k850=lev(L - 2), k950=lev(L), ktype=lev(1), t_2m=t2,
        rain_con_rate_3d=sfc(1e-4), snow_con_rate_3d=sfc(5e-5), z_ddspeed=dd, lpi_con=new, mlpi_con=new, lfd_con=new,
        ddt_temp_pconv=np.zeros((n, L)), ddt_tracer_pconv=np.stack(
            [np.full((n, L), 1e-9), np.full((n, L), 1e-8), ti, np.full((n, L), 1e-9), np.full((n, L), 1e-9)], axis=2),
        lpi_con_max=stored, mlpi_con_max=stored, lfd_con_max=stored)


def _band_cld(qv, qc, qi, s, fi):
    """Diagnosed condensate ``s`` with ice fraction ``fi``; cover 0.5."""
    tracer = np.zeros(s.shape + (5,))
    tracer[..., QV], tracer[..., QC], tracer[..., QI] = qv, qc, qi
    return tracer, np.full(s.shape, 0.5), np.stack([np.zeros(s.shape), s * (1.0 - fi), s * fi], axis=2)


def band_cldcov():
    """Vapour limiter (columns 0-2: qv_tot = 0.1 qv (1 + TIE)) and the clips (columns 3-5: only 0.5, 1, 1.5 % of the
    diagnosed condensate is available); ice fraction 0.4, 0, 1 (votes C5, C6, C13), so column 3 has both clips in their
    band, 4 only the liquid one, 5 only the ice one.  Levels = positions in the band."""
    fi = np.array([0.4, 0.0, 1.0] * 2)[:, None]
    lim = np.arange(6)[:, None] < 3
    qv, qc, qi = np.where(lim, 1e-3, 1e-6), np.where(lim, 1e-4, 0.0), np.where(lim, 5e-5, 0.0)
    s = np.where(lim, qv + qc + qi - 0.1 * qv * (1.0 + np.array(TIE)), 0.9e-6 / np.array([0.005, 0.01, 0.015]))
    return _band_cld(qv, qc, qi, s, fi)


def band_cldcov_eps(c):
    """Removal of thin clouds (columns 0-2: condensate zcldlim - BAND x 1e-9) and MAX(zcldlim, .) in the limiter with
    the cloud kept (column 3) (votes C7, C13).  Small values, so that their gaps are not hidden by large ones."""
    zl, fi = c["zcldlim"], np.array([0.4, 0.0, 1.0, 0.4])[:, None]
    eps = np.arange(4)[:, None] < 3
    s = np.where(eps, zl - 1e-9 * np.array(BAND), zl * (1.0 + 0.01 * np.array(BAND)))
    qv = np.where(eps, 1e-6, zl)
    qc = np.where(eps, s * (1.0 - fi), s - 0.9 * zl - 0.002 * zl)
    return _band_cld(qv, qc, np.where(eps, s * fi, 0.0), s, fi)


def bank_cldcov(name):
    file, (kc, kv, kl, ki, kstart) = name.replace("_k5", ""), CLD_SETS[name]
    z = np.load(CLD / f"{file}.npz")
    n, L = z["in_qv"].shape
    rng = np.random.default_rng(11)
    tracer = _slots(n, L, rng, 1e-5, qv=z["in_qv"], qc=z["in_qc"], qi=z["in_qi"])
    return tracer, z[f"out_{kc}"], np.stack([z[f"out_{kv}"], z[f"out_{kl}"], z[f"out_{ki}"]], axis=2), kstart


# --------------------------------------------------------------------------- run + bank
def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    c = o.constants()
    meta, problems = {"constants": c}, []

    def bank(name, entry, res, **info):
        before, out = res
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta[name] = dict(entry=entry, **info)
        return before, out

    def expect_nan(name, out, masks):
        for k, v in out.items():
            want = masks.get(k, np.zeros(v.shape, bool))
            if not np.array_equal(np.isnan(v), want) or np.isinf(v).any():
                problems.append(f"{name}:{k} non-finite cells differ from the expected unwritten set")

    def keep(name, what, cond):
        if not cond:
            problems.append(f"{name}: {what}")

    # conv_pre
    for name, (a, kstart), turb in (("conv_pre_tb_l32", tb_conv_pre(c, "N40_L32", 1), 1),
                                    ("conv_pre_tb_l137_turb0", tb_conv_pre(c, "N40_L137", 2), 0),
                                    ("conv_pre_synth", (synth_conv_pre(3), 1), 1)):
        n, L = a["rho"].shape
        _, out = bank(name, "conv_pre", o.conv_pre(a, kstart, turb), kstart_moist=kstart, inwp_turb=turb)
        above = np.zeros((n, L), bool)
        above[:, :kstart - 1] = True
        flux = np.ones((n, L + 1), bool)
        flux[:, -1] = False
        expect_nan(name, out, dict(z_dtdt_sv=above, z_qhfl=flux, z_shfl=flux))

    # conv_post
    cases = [(f"conv_post_tb_{s.split('_')[1].lower()}", tb_conv_post(c, s, 20 + i), dict(gscp=1, det=0, lpi=i == 2, lfd=i == 2))
             for i, s in enumerate(TB_SETS)]
    cases += [("conv_post_synth", (synth_conv_post(c, 30, 4), 4), dict(gscp=1, det=0, lpi=1, lfd=1)),
              ("conv_post_synth_sbm", (synth_conv_post(c, 31, 1), 1), dict(gscp=8, det=0, lpi=0, lfd=0)),
              ("conv_post_synth_sbm_detrain", (synth_conv_post(c, 32, 1), 1), dict(gscp=8, det=1, lpi=1, lfd=0)),
              ("conv_post_band", (band_conv_post(c), 1), dict(gscp=1, det=0, lpi=1, lfd=1))]
    for name, (a, kstart), s in cases:
        hit = ((a["ddt_tracer_pconv"][:, kstart - 1:, QI] > 0.0) & (a["temp"][:, kstart - 1:] > c["ticeini"])).any(axis=1)
        L = a["temp"].shape[1]
        # ICON reads temp(mtop_con) in a re-partitioning column, temp(k950) in every column and levels
        # k, k - 1 of k850 / k950 where ktype == 1; an index outside the arrays is undefined behaviour and
        # never reaches the compiled code.  The fixtures keep ICON's own floor k >= 2
        # (mo_nwp_phy_init.f90:1385-1387) in every column, which is stricter than what the reads need
        if not np.all((a["mtop_con"][hit] >= 1) & (a["mtop_con"][hit] <= L)):
            raise SystemExit(f"{name}: mtop_con outside 1..nlev in a column that re-partitions ice")
        if not all(2 <= int(a[k].min()) and int(a[k].max()) <= L for k in ("k850", "k950")):
            raise SystemExit(f"{name}: k850 / k950 outside 2..nlev")
        before, out = bank(name, "conv_post", o.conv_post(a, kstart, s["gscp"], s["det"], s["lpi"], s["lfd"]),
                           kstart_moist=kstart, inwp_gscp=s["gscp"], ldetrain_conv_prec=bool(s["det"]),
                           lcompute_lpi=bool(s["lpi"]), lcompute_lfd=bool(s["lfd"]))
        expect_nan(name, out, {})
        t0, t1 = before["ddt_tracer_pconv"], out["ddt_tracer_pconv"]
        keep(name, "state above kstart_moist written", same(before["ddt_temp_pconv"][:, :kstart - 1],
                                                           out["ddt_temp_pconv"][:, :kstart - 1])
             and same(t0[:, :kstart - 1], t1[:, :kstart - 1]))
        if s["gscp"] != 8:
            keep(name, "qv / qr / qs tendency written outside the SBM branch",
                 all(same(t0[:, :, q], t1[:, :, q]) for q in (QV, QR, QS)))
        elif not s["det"]:
            keep(name, "qr / qs tendency written without ldetrain_conv_prec", all(same(t0[:, :, q], t1[:, :, q]) for q in (QR, QS)))
        for flag, keys in ((s["lpi"], ("lpi_con_max", "mlpi_con_max")), (s["lfd"], ("lfd_con_max",))):
            if not flag:
                keep(name, f"{keys} written with the flag off", all(same(before[k], out[k]) for k in keys))

    # sso
    for sname in SSO_GRIDS:
        z = np.load(SSO / f"{sname}.npz")
        zh = sso_grid(sname)
        keep(sname, "vct_a does not reproduce the bank's full-level heights",
             np.allclose(0.5 * (zh[:-1] + zh[1:]) * c["grav"], z["in_geo_full"][0], rtol=1e-12, atol=1e-6))
        for fac in SSO_FACTORS:
            bank(f"sso_{sname}_x{fac:g}", "sso", o.sso(zh, 0, fac * z["out_dudt"], fac * z["out_dvdt"]),
                 nshift_total=0, factor=fac, source=f"sso_cosmo/banked/fixtures/{sname}.npz")
    du, dv = synth_tend(40, 12, 20, 0.03)
    _cap_cells(du, dv, 0.05, slice(10, None))
    bank("sso_synth_nest", "sso", o.sso(np.array(SYNTH_PARENT + SYNTH_ZH), 3, du, dv), nshift_total=3)
    bank("sso_synth_low", "sso", o.sso(np.array(LOW_ZH), 0, *synth_low(41)), nshift_total=0)

    # gwd: the span on the gwd_wms bank's raw tendencies must reproduce that bank's post-processed ones
    n_eq = n_arr = 0
    for f in sorted(GWD.glob("*.npz")):
        z = np.load(f)
        _, out = bank(f"gwd_{f.stem}", "gwd", o.gwd(z["out_tenu"], z["out_tenv"]), source=f"gwd_wms/banked/fixtures/{f.name}")
        for k, ref in (("ddt_u_gwd", "out_tenu_post"), ("ddt_v_gwd", "out_tenv_post")):
            n_arr += 1
            n_eq += same(out[k], _f(z[ref]))
    print(f"RESULT gwd span vs gwd_wms bank (out_tenu_post / out_tenv_post): {n_eq}/{n_arr} arrays bitwise equal")
    if n_eq != n_arr or n_arr == 0:
        problems.append("gwd span differs from the gwd_wms bank")
    bank("gwd_synth", "gwd", o.gwd(*synth_low(42)))

    # cldcov
    for name in CLD_SETS:
        tracer, cc, tot, kstart = bank_cldcov(name)
        bank(f"cldcov_{name}", "cldcov", o.cldcov(tracer, cc, tot, kstart), kstart_moist=kstart,
             source=f"cloud_cover/banked/fixtures/{name.replace('_k5', '')}.npz")
    tracer, cc, tot = synth_cldcov(c, 50)
    bank("cldcov_synth", "cldcov", o.cldcov(tracer, cc, tot, 4), kstart_moist=4)
    bank("cldcov_band", "cldcov", o.cldcov(*band_cldcov(), 1), kstart_moist=1)
    bank("cldcov_band_eps", "cldcov", o.cldcov(*band_cldcov_eps(c), 1), kstart_moist=1)
    for name, m in meta.items():
        if m.get("entry") == "sso":      # ssolim is a local array of ICON's routine: no NaN prefill guards it
            lim = np.load(out_dir / f"{name}.npz")["out_ssolim"]
            keep(name, "ssolim is not in (0, 0.05] and non-decreasing downward",
                 bool(np.all((lim > 0.0) & (lim <= 0.05)) and np.all(np.diff(lim) >= 0.0)))
        if m.get("entry") in ("sso", "gwd", "cldcov"):
            expect_nan(name, {k[4:]: v for k, v in np.load(out_dir / f"{name}.npz").items() if k.startswith("out_")}, {})

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    size = sum(f.stat().st_size for f in out_dir.glob("*"))
    print(f"RESULT fixtures {out_dir}: {len(meta) - 1} calls banked, {size / 1e6:.2f} MB; problems: {problems or 'none'}")
    return 1 if problems else 0


def cmd_compare(a, b):
    bad = n = 0
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {a} vs {b}: FILE SETS DIFFER or empty: NOT bitwise")
        return 4
    n += 1
    if (a / "meta.json").read_bytes() != (b / "meta.json").read_bytes():
        bad += 1
        print("  meta.json (constants, switches, sources): NOT bitwise")
    for name in na:
        za, zb = np.load(a / name), np.load(b / name)
        if sorted(za.files) != sorted(zb.files):
            n += 1                       # counted as one item, so "equal/total" stays a true statistic
            bad += 1
            print(f"  {name}: array names differ: NOT bitwise")
            continue
        for k in sorted(za.files):
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"  {name} {k}: NOT bitwise")
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} items (arrays of {len(na)} files + meta.json) "
          f"{'BITWISE equal' if bad == 0 else 'NOT bitwise'}")
    return 0 if bad == 0 else 4


# --------------------------------------------------------------------------- census (not an oracle)
def _arms(x, y=None):
    """Counts of (x < y, x == y, x > y); y = 0 by default."""
    y = 0.0 if y is None else y
    return [int(np.sum(x < y)), int(np.sum(x == y)), int(np.sum(x > y))]


def cmd_census(d):
    meta = json.loads((d / "meta.json").read_text())
    c = meta.pop("constants")
    tice, tmelt, zl = c["ticeini"], c["tmelt"], c["zcldlim"]
    S = {}

    def add(site, counts):
        S[site] = [a + b for a, b in zip(S.get(site, [0] * len(counts)), counts)]

    for name, m in meta.items():
        z = np.load(d / f"{name}.npz")
        g = lambda k: z[f"in_{k}"]
        ks = m.get("kstart_moist", 1) - 1
        if m["entry"] == "conv_pre":
            add("conv_pre :284 inwp_turb [0, other]", [m["inwp_turb"] == 0, m["inwp_turb"] != 0])
            add("conv_pre :311 levels above kstart_moist [none, some]", [ks == 0, ks > 0])
        elif m["entry"] == "conv_post":
            T, ti = g("temp")[:, ks:], g("ddt_tracer_pconv")[:, ks:, QI]
            col = np.arange(T.shape[0])
            on = (ti > 0.0) & (T > tice)
            add("conv_post :679 ice tendency [< 0, == 0, > 0]", _arms(ti))
            add("conv_post :679 T - ticeini where tendency > 0 [< 0, == 0, > 0]", _arms(T[ti > 0.0], tice))
            a = 0.25 * (T - tice)
            ttop = g("temp")[col, np.clip(g("mtop_con"), 1, T.shape[1] + ks) - 1][:, None] - tice + 0.0 * T
            add("conv_post :680 MIN(1, 0.25 (T - ticeini)) [x < 1, tie, x > 1]", _arms(a[on], 1.0))
            add("conv_post :681 MIN(0, T(mtop_con) - ticeini) [x < 0, tie, x > 0]", _arms(ttop[on]))
            add("conv_post :680 MAX(0, sum) [sum < 0, tie, sum > 0]", _arms((np.minimum(1.0, a) + 0.25 * np.minimum(0.0, ttop))[on]))
            add("conv_post :721 inwp_gscp == 8 [no, yes + ldetrain F, yes + ldetrain T]",
                [m["inwp_gscp"] != 8, m["inwp_gscp"] == 8 and not m["ldetrain_conv_prec"], m["inwp_gscp"] == 8 and m["ldetrain_conv_prec"]])
            f1, f2 = g("temp")[col, g("k950") - 1] - tmelt, g("t_2m") - (tmelt + 1.5)
            add("conv_post :764 MAX(0, T(k950) - tmelt) [x < 0, tie, x > 0]", _arms(f1))
            add("conv_post :765 MAX(0, t_2m - (tmelt + 1.5)) [x < 0, tie, x > 0]", _arms(f2))
            add("conv_post :764 MIN(1, product) [x < 1, tie, x > 1]", _arms(np.maximum(0.0, f1) * np.maximum(0.0, f2), 1.0))
            pen = g("ktype") == 1
            add("conv_post :776 ktype == 1 [no, yes]", [int(np.sum(~pen)), int(np.sum(pen))])
            mid = lambda a, k: 0.5 * (g(a)[col, k - 1] + g(a)[col, k - 2])
            sp = lambda k: np.sqrt(mid("u", k) * mid("u", k) + mid("v", k) * mid("v", k))   # mo_util_phys.f90:152
            add("nwp_con_gust MAX(0, |V850| - |V950|) where ktype == 1 [x < 0, tie, x > 0]", _arms((sp(g("k850")) - sp(g("k950")))[pen]))
            add("conv_post :787 MIN(1, 0.5 z_ddspeed) where ktype == 1 [x < 1, tie, x > 1]", _arms(0.5 * g("z_ddspeed")[pen], 1.0))
            for flag, keys in (("lcompute_lpi", ("lpi_con", "mlpi_con")), ("lcompute_lfd", ("lfd_con",))):
                add(f"conv_post {flag} [off, on]", [not m[flag], bool(m[flag])])
                for k in keys:
                    if m[flag]:
                        add(f"conv_post MAX({k}_max, {k}) [new < max, tie, new > max]", _arms(g(k), g(f"{k}_max")))
                        add(f"conv_post MAX({k}_max, {k}) zeros of opposite sign [cells]",
                            [int(np.sum((g(k) == 0) & (g(f"{k}_max") == 0) & (np.signbit(g(k)) != np.signbit(g(f"{k}_max")))))])
        elif m["entry"] == "sso":
            lim = z["out_ssolim"]
            vct, ns = g("vct_a"), m["nshift_total"]
            zf = 0.5 * (vct[ns:ns + lim.size] + vct[ns + 1:ns + lim.size + 1])
            add("sso :123 zf <= 20000 [zf < 2e4, tie, zf > 2e4]", _arms(zf, 20000.0))
            add("sso nshift_total [0, > 0]", [ns == 0, ns > 0])
            for k in ("ddt_u_sso", "ddt_v_sso"):
                x = g(k).copy()
                add(f"sso :186 {k} top-level 0.125 |x| against ssolim(1) [below, tie, above]", _arms(np.abs(0.125 * x[:, 0]), lim[0]))
                x[:, 0] *= 0.125
                add(f"sso :200 {k} MIN(ssolim, ABS(x)) [|x| < lim, tie, |x| > lim]", _arms(np.abs(x), lim[None, :]))
                add(f"sso :200 {k} SIGN argument [x < 0, -0, +0, x > 0]",
                    [int(np.sum(x < 0)), int(np.sum((x == 0) & np.signbit(x))), int(np.sum((x == 0) & ~np.signbit(x))), int(np.sum(x > 0))])
        elif m["entry"] == "gwd":
            for k in ("ddt_u_gwd", "ddt_v_gwd"):
                x = g(k).copy()
                x[:, 0] *= 0.125
                add(f"gwd :272 {k} MIN(0.05, ABS(x)) [|x| < 0.05, tie, |x| > 0.05]", _arms(np.abs(x), 0.05))
                add(f"gwd :272 {k} SIGN argument [x < 0, -0, +0, x > 0]",
                    [int(np.sum(x < 0)), int(np.sum((x == 0) & np.signbit(x))), int(np.sum((x == 0) & ~np.signbit(x))), int(np.sum(x > 0))])
        elif m["entry"] == "cldcov":
            add("cldcov :231 levels above kstart_moist [none, some]", [ks == 0, ks > 0])
            qv, qc, qi = (g("tracer")[:, ks:, q] for q in (QV, QC, QI))
            qct, qit = g("tot_cld")[:, ks:, 1].copy(), g("tot_cld")[:, ks:, 2].copy()
            qvt = qv + qc + qi - qct - qit
            lim = qvt < 0.1 * qv
            add("cldcov :553 qv_tot - 0.1 qv [< 0 (limiter), tie, > 0]", _arms(qvt, 0.1 * qv))
            add("cldcov :554 MAX(zcldlim, qc_tot + qi_tot) in the limiter [sum < zcldlim, tie, sum > zcldlim]", _arms((qct + qit)[lim], zl))
            zf = qit / np.maximum(zl, qct + qit)
            add("cldcov :554 zf_ice in the limiter [0, inside (0, 1), 1]", [int(np.sum(zf[lim] == 0)), int(np.sum((zf[lim] > 0) & (zf[lim] < 1))), int(np.sum(zf[lim] == 1))])
            nc, ni = qct + (qvt - 0.1 * qv) * (1.0 - zf), qit + (qvt - 0.1 * qv) * zf
            add("cldcov :555 MAX(0, qc_tot + ...) [x < 0 (clip), tie, x > 0]", _arms(nc[lim]))
            add("cldcov :556 MAX(0, qi_tot + ...) [x < 0 (clip), tie, x > 0]", _arms(ni[lim]))
            minus0 = lim & (nc == 0) & np.signbit(nc)
            qct, qit = np.where(lim, np.maximum(0.0, nc), qct), np.where(lim, np.maximum(0.0, ni), qit)
            add("cldcov :555 MAX(0, -0.0) with the cloud kept at :561 [cells]", [int(np.sum(minus0 & (qct + qit >= zl)))])
            add("cldcov :561 qc_tot + qi_tot - zcldlim [< 0 (removed), tie, > 0]", _arms(qct + qit, zl))
            add("cldcov :561 removed after the limiter [cells]", [int(np.sum(lim & (qct + qit < zl)))])
    zero = []
    for site, counts in S.items():
        print(f"  census {site}: {[int(x) for x in counts]}")
        zero += [site for x in counts if int(x) == 0]
    print(f"RESULT census {d.name}: {len(S)} sites (expected {N_SITES}); sites with an arm never taken: {sorted(set(zero)) or 'none'}")
    return 1 if zero or len(S) != N_SITES else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    s = sp.add_parser("census"); s.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    if a.cmd == "compare":
        return cmd_compare(Path(a.a), Path(a.b))
    return cmd_census(Path(a.dir))


if __name__ == "__main__":
    sys.exit(main())
