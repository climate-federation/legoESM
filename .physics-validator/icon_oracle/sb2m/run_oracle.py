"""Compiled ICON 2-moment (Seifert-Beheng) oracle: ctypes binding, fixtures, banking.

    python run_oracle.py fixtures LIB OUTDIR [--iicephase 1|0]
    python run_oracle.py compare DIR_A DIR_B          # bitwise, every OUT array of every npz

Every oracle call works on fresh Fortran-ordered COPIES: INTENT(IN) arrays are banked
before the call, OUT/INOUT after (ForTress protocol, CLAUDE.md RULE 6).  One process =
one two_moment_mcrph_init (module state is initialised once, as in ICON).
Fixtures: synthetic warm, ice-free whole-call columns (mcrph_dt*, stage 1, votes V4/V6 in
port/RULES.md), per-process S2-S4 fixtures, and the whole call with ice on the 16 mixed-phase
columns (mcrph_ice_dt*, ldass_lhn off; mcrph_ice_lhn_dt*, on; S5 votes V73-V76).  Every verdict
line starts with RESULT.
"""
import argparse
import ctypes as C
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.thermo import saturation_mixing_ratio, saturation_mixing_ratio_ice

COEF_NAMES = ["rain_alfa", "rain_beta", "rain_gama", "rain_cmu0", "rain_cmu1", "rain_cmu2",
              "rain_cmu3", "rain_cmu4", "rain_cmu5", "rain_gfak", "cloud_k_au", "cloud_k_sc",
              "ccn_ncn0", "ccn_lsigs", "ccn_r2", "ccn_etas", "ccn_wcb_min", "ccn_z0", "ccn_z1e",
              "rain_a_f", "rain_b_f", "rain_nu", "rain_mu", "rain_x_min", "rain_x_max",
              "cloud_x_min"]
INOUT_2D = ["qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
            "ninact", "tk"]
PREC = ["prec_r", "prec_i", "prec_s", "prec_g", "prec_h"]
PROC_NAMES = {1: "autoconversionSB", 2: "accretionSB", 3: "rain_selfcollectionSB",
              4: "rain_evaporation", 5: "ccn_activation_sk_4d", 6: "set_default_n",
              7: "sedi_vel_rain"}
PROC_IN = ["rho", "rhocorr", "rhocld", "pres", "tk", "w", "hhl"]
PROC_INOUT = ["qv", "qc", "qnc", "qr", "qnr", "vn", "vq"]
# ---- stage S3 (ice processes, oracle_proc3) ----
PROC3_NAMES = {11: "ice_nucleation_homhet", 12: "cloud_freeze", 13: "vapor_dep_relaxation",
               14: "ice_melting", 15: "snow_melting", 16: "graupel_melting",
               17: "hail_melting_simple", 18: "evaporation_snow", 19: "evaporation_graupel",
               20: "evaporation_hail"}
PROC3_INOUT = ["qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
               "ninact", "dep_rate_ice", "dep_rate_snow"]
# ---- stage S4 (collection, riming, conversion, rain freezing; oracle_proc3 ids 21-36, vote V65) ----
PROC4_NAMES = {21: "ice_selfcollection", 22: "snow_selfcollection", 23: "ppc_ice_snow",
               24: "graupel_selfcollection", 25: "ppc_ice_graupel", 26: "ppc_snow_graupel",
               27: "graupel_hail_conv_wet_gamlook", 28: "ppc_ice_hail", 29: "ppc_snow_hail",
               30: "ice_riming", 31: "snow_riming", 32: "particle_cloud_riming_hail",
               33: "particle_rain_riming_hail", 34: "particle_cloud_riming_graupel",
               35: "particle_rain_riming_graupel", 36: "rain_freeze_gamlook"}
DEP_RATE_PATTERN = (0.0, 1.0, 1e-12, -1e-9)    # S4 dep_rate_ice/snow inputs by level % 4 (V64)
ICON_C1ES, ICON_C3IES, ICON_C4IES = 610.78, 21.875, 7.66   # exact-ice-saturation cells only
# ---- stage S2 name lists (same order as oracle_wrapper.f90 oracle_s2_*) ----
S2_SPECIES = ["cloud", "rain", "ice", "snow", "graupel", "hail"]
S2_PARTICLE = ["nu", "mu", "x_max", "x_min", "a_geo", "b_geo", "a_vel", "b_vel", "a_ven", "b_ven",
               "cap", "vsedi_max", "vsedi_min", "ecoll_c", "d_crit_c", "q_crit_c", "s_vel",
               "lwf_cnorm1", "lwf_cnorm2", "lwf_cnorm3", "lwf_cmelt1", "lwf_cmelt2"]
S2_PCOEFFS = ["a_f", "b_f", "c_i", "c_z", "coeff_alfa_n", "coeff_alfa_q", "coeff_lambda", "alfa",
              "beta", "gama", "cmu0", "cmu1", "cmu2", "cmu3", "cmu4", "k_au", "k_sc", "sc_coll_n",
              "sc_delta_n", "sc_theta_n", "sc_delta_q", "sc_theta_q"]
S2_COLL1 = ["delta_n_aa", "delta_n_ab", "delta_n_bb", "delta_q_aa", "delta_q_ab", "delta_q_bb",
            "theta_n_aa", "theta_n_ab", "theta_n_bb", "theta_q_aa", "theta_q_ab", "theta_q_bb"]
S2_COLL2 = ["delta_n_aa", "delta_n_ab", "delta_n_bb", "delta_q_aa", "delta_q_ab", "delta_q_ba",
            "delta_q_bb", "theta_n_aa", "theta_n_ab", "theta_n_bb", "theta_q_aa", "theta_q_ab",
            "theta_q_ba", "theta_q_bb"]
S2_PAIRS = [("scr", 1), ("srr", 2), ("irr", 2), ("icr", 1), ("hrr", 1), ("grr", 1), ("hcr", 1),
            ("gcr", 1), ("sic", 1), ("hic", 1), ("gic", 1), ("hsc", 1), ("gsc", 1)]
S2_COEF_NAMES = (
    [f"{sp}_{f}" for sp in S2_SPECIES for f in S2_PARTICLE]
    + [f"{sp}_coeffs_{f}" for sp in S2_SPECIES for f in S2_PCOEFFS]
    + [f"{pr}_{f}" for pr, t in S2_PAIRS for f in (S2_COLL1 if t == 1 else S2_COLL2)]
    + [f"ccn_{f}" for f in ("ncn0", "nmin", "lsigs", "r2", "etas", "wcb_min", "z0", "z1e")]
    + ["rain_gfak", "rain_nm1", "rain_nm2", "rain_nm3", "rain_g1", "rain_g2", "graupel_nm1",
       "graupel_nm2", "graupel_g1", "graupel_g2"]
    + [f"cfg_{f}" for f in ("alpha_spacefilling", "in_fact", "melt_g_tune_fac", "melt_h_tune_fac",
                            "d_conv_ii", "d_rainfrz_ig", "d_rainfrz_gh", "ecoll_gg", "ecoll_gg_wet",
                            "tcoll_gg_wet", "tmax_gr_rime", "d_shed_gh", "wgt_d_coll_limgrprod",
                            "wgt_rho_coll_limgrprod")])
S2_INT_NAMES = ["ice_typ", "nuc_i_typ", "nuc_c_typ", "auto_typ", "rain_coeffs_cmu5",
                "rain_ltable1_n", "rain_ltable1_nhr", "rain_ltable2_n", "rain_ltable2_nhr",
                "rain_ltable3_n", "rain_ltable3_nhr", "graupel_ltable1_n", "graupel_ltable1_nhr",
                "graupel_ltable2_n", "graupel_ltable2_nhr", "estick_ice_iflag", "estick_snow_iflag",
                "estick_parti_iflag"]
S2_GAMTABS = ["rain_ltable1", "rain_ltable2", "rain_ltable3", "graupel_ltable1", "graupel_ltable2"]
S2_ESTICKS = ["ice", "snow", "parti"]
NLOOKUP, NLOOKUPHR_DUMMY, N_ESTICK = 2000, 10, 801     # mo_2mom_mcrph_util.f90:87-91, :2031
RHO0, RHO_VEL, RHO_VEL_C = 1.225, 0.4, 0.2     # mo_2mom_mcrph_driver.f90:96-98
R_D_ICON = 287.04                              # ICON rd (fixture density only)
G_FIX = 9.80665                                # fixture hydrostatic profile only  # const-ok: fixture

_D, _I = C.c_double, C.c_int
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")


class Oracle:
    def __init__(self, lib, iicephase=1):
        self.lib = C.CDLL(str(lib))
        self.lib.oracle_init.restype, self.lib.oracle_init.argtypes = _I, [_I]
        self.lib.oracle_coefficients.argtypes = [_P]
        self.lib.oracle_sk_table.argtypes = [_P] * 6
        self.lib.oracle_mcrph.argtypes = [_I, _I, _D] + [_P] * (5 + 15 + 5 + 1)
        self.lib.oracle_set_lhn.argtypes = [_I]
        self.lib.oracle_proc.argtypes = [_I, _I, _I, _D] + [_P] * 14
        self.lib.oracle_proc3.argtypes = [_I, _I, _I, _D] + [_P] * (len(PROC_IN) + len(PROC3_INOUT))
        self.lib.oracle_s2_coefficients.argtypes = [_I, _P]
        self.lib.oracle_s2_ints.argtypes = [np.ctypeslib.ndpointer(dtype=np.int32)]
        self.lib.oracle_s2_gamtab.argtypes = [_I, _I, _I] + [_P] * 5
        self.lib.oracle_s2_estick.argtypes = [_I, _I] + [_P] * 3
        self.lib.oracle_dmin_sizes.argtypes = [np.ctypeslib.ndpointer(dtype=np.int32)]
        self.lib.oracle_dmin.argtypes = [_I] * 4 + [_P] * 6
        self.path = Path(lib)
        if self.lib.oracle_init(int(iicephase)) != 0:
            raise RuntimeError("oracle_init failed")

    def coefficients(self):
        c = np.zeros(len(COEF_NAMES), order="F")
        self.lib.oracle_coefficients(c)
        return dict(zip(COEF_NAMES, c))

    def sk_table(self):
        out = dict(ltable=np.zeros((3, 5, 129, 11), order="F"), x1=np.zeros(3), x2=np.zeros(5),
                   x3=np.zeros(129), x4=np.zeros(11), odx=np.zeros(4))
        self.lib.oracle_sk_table(*[out[k] for k in ("ltable", "x1", "x2", "x3", "x4", "odx")])
        return out

    def s2_coefficients(self):
        c = np.zeros(len(S2_COEF_NAMES), order="F")
        self.lib.oracle_s2_coefficients(len(S2_COEF_NAMES), c)
        return {k: np.float64(v) for k, v in zip(S2_COEF_NAMES, c)}

    def s2_ints(self):
        iv = np.zeros(len(S2_INT_NAMES), dtype=np.int32)
        self.lib.oracle_s2_ints(iv)
        return {k: np.int64(v) for k, v in zip(S2_INT_NAMES, iv)}

    def s2_gamtab(self):
        out = {}
        for i, t in enumerate(S2_GAMTABS, 1):
            sc, x, igf = np.zeros(5), np.zeros(NLOOKUP), np.zeros(NLOOKUP)
            xhr, igfhr = np.zeros(NLOOKUPHR_DUMMY), np.zeros(NLOOKUPHR_DUMMY)
            self.lib.oracle_s2_gamtab(i, NLOOKUP, NLOOKUPHR_DUMMY, sc, x, xhr, igf, igfhr)
            out.update({f"{t}_{k}": v for k, v in zip(("a", "dx", "dxhr", "odx", "odxhr"), sc)})
            out.update({f"{t}_x": x, f"{t}_xhr": xhr, f"{t}_igf": igf, f"{t}_igfhr": igfhr})
        return out

    def s2_estick(self):
        out = {}
        for i, t in enumerate(S2_ESTICKS, 1):
            sc, x1, lt = np.zeros(2), np.zeros(N_ESTICK), np.zeros(N_ESTICK)
            self.lib.oracle_s2_estick(i, N_ESTICK, sc, x1, lt)
            out.update({f"{t}_dx1": sc[0], f"{t}_odx1": sc[1], f"{t}_x1": x1, f"{t}_ltable": lt})
        return out

    def s2_dmin(self):
        """ltabdminwgg (graupel wet-growth D_min table) as init built it from the cwd file."""
        nn = np.zeros(4, dtype=np.int32)
        self.lib.oracle_dmin_sizes(nn)
        n = [int(v) for v in nn]
        sc, xs = np.zeros(8), [np.zeros(k) for k in n]
        lt = np.zeros(n, order="F")
        self.lib.oracle_dmin(*n, sc, *xs, lt)
        out = {f"{k}{i}": sc[j] for j, (k, i) in enumerate(
            [("dx", i) for i in range(1, 5)] + [("odx", i) for i in range(1, 5)])}
        out.update({f"x{i + 1}": x for i, x in enumerate(xs)})
        out.update(n=np.asarray(n, np.int64), ltable=np.ascontiguousarray(lt))
        return out

    def s2_phillips(self):
        """afrac_dust/soot/orga are PRIVATE (local symbols): read the compiled storage at
        (address of an exported .data symbol) - (its nm value) + (afrac nm value) (vote V30)."""
        syms = {}
        for line in subprocess.run(["nm", "-S", str(self.path)], capture_output=True, text=True,
                                   check=True).stdout.splitlines():
            p = line.split()
            if len(p) == 4:
                syms[p[3]] = (int(p[0], 16), int(p[1], 16), p[2])
        anchor = "__mo_2mom_mcrph_main_MOD_ice_coeffs"
        if syms[anchor][2] != "D":
            raise RuntimeError(f"anchor {anchor} not an exported data symbol: {syms[anchor]}")
        base = C.addressof(C.c_char.in_dll(self.lib, anchor)) - syms[anchor][0]
        out = {}
        for k in ("dust", "soot", "orga"):
            val, size, typ = syms[f"__mo_2mom_mcrph_processes_MOD_afrac_{k}"]
            if typ not in "dD" or size != 101 * 101 * 4:
                raise RuntimeError(f"afrac_{k}: unexpected symbol {typ} size {size}")
            buf = (C.c_float * (101 * 101)).from_address(base + val)
            out[f"afrac_{k}"] = np.frombuffer(buf, dtype=np.float32).reshape((101, 101), order="F").copy()
        return out

    def mcrph(self, a, dt):
        a = {k: np.array(v, dtype=np.float64, order="F", copy=True) for k, v in a.items()}
        ncol, nlev = a["tk"].shape
        for k in PREC:
            a[k] = np.zeros(ncol, order="F")
        a["qrsflux"] = np.zeros((ncol, nlev), order="F")
        self.lib.oracle_mcrph(ncol, nlev, dt, *[a[k] for k in ["dz", "hhl", "rho", "pres", "w"]],
                              *[a[k] for k in INOUT_2D], *[a[k] for k in PREC], a["qrsflux"])
        return a

    def proc3(self, pid, a, dt):
        a = {k: np.array(v, dtype=np.float64, order="F", copy=True) for k, v in a.items()}
        ncol, nlev = a["tk"].shape
        self.lib.oracle_proc3(pid, ncol, nlev, dt, *[a[k] for k in PROC_IN],
                              *[a[k] for k in PROC3_INOUT])
        return a

    def proc(self, pid, a, dt):
        a = {k: np.array(v, dtype=np.float64, order="F", copy=True) for k, v in a.items()}
        ncol, nlev = a["tk"].shape
        self.lib.oracle_proc(pid, ncol, nlev, dt, *[a[k] for k in PROC_IN],
                             *[a[k] for k in PROC_INOUT])
        return a


def _column(nlev, ztop, t_sfc, lapse, p_sfc=100000.0):
    """Half-level heights (top->bottom, ICON order), full-level T, p for a warm column."""
    hhl = np.linspace(ztop, 0.0, nlev + 1)
    zf = 0.5 * (hhl[:-1] + hhl[1:])
    tk = t_sfc - lapse * zf
    pres = p_sfc * np.exp(-G_FIX * zf / (R_D_ICON * 0.5 * (tk + t_sfc)))
    return hhl, tk, pres


def fixture_cases(nlev=30):
    """Synthetic warm ice-free columns (vote V6 + GLM's two extra columns 7, 8; column 10 from
    GLM review round 2: autoconversion tau cap, activation N_c clamp in an inactive cell, ninact;
    column 11 from codex review round 1: activation edge branches; column 12 from codex round 2:
    negative rain clipped at entry)."""
    rng = np.random.default_rng(20261216)
    cols = []
    for c in range(13):
        ztop = 5000.0 if c == 9 else 3500.0
        t_sfc, lapse = (310.0, 0.006) if c == 9 else (300.0, 0.0065)
        hhl, tk, pres = _column(nlev, ztop, t_sfc, lapse)
        qsat = np.asarray(saturation_mixing_ratio(tk, pres))   # fixture humidity only
        d = dict(hhl=hhl, tk=tk, pres=pres, qv=0.7 * qsat, w=np.zeros(nlev + 1))
        for k in ["qc", "qnc", "qr", "qnr"]:
            d[k] = np.zeros(nlev)
        lev = np.arange(nlev)
        if c == 1:   # rain shaft over a subsaturated lower half: evaporation
            d["qr"] = np.where(lev < 12, 5e-4 * (1 + rng.random(nlev)), 0.0)
            d["qnr"] = np.where(lev < 12, 2e3 * (1 + rng.random(nlev)), 0.0)
            d["qv"] = np.where(lev < 12, 1.01 * qsat, 0.55 * qsat)
        elif c == 2:  # cloud, no rain, w>0 in cloud: activation + autoconversion
            cl = (lev > 8) & (lev < 20)
            d["qc"] = np.where(cl, 4e-4 + 6e-4 * rng.random(nlev), 0.0)
            d["qnc"] = np.where(cl, 5e7 * (1 + rng.random(nlev)), 0.0)
            d["qv"] = np.where(cl, qsat, d["qv"])
            d["w"][9:21] = 1.5
        elif c == 3:  # cloud + rain overlap, w <= 0: accretion
            cl = (lev > 5) & (lev < 22)
            d["qc"] = np.where(cl, 3e-4 * (1 + rng.random(nlev)), 0.0)
            d["qnc"] = np.where(cl, 1e8 * (1 + rng.random(nlev)), 0.0)
            d["qr"] = np.where(lev > 3, 2e-4 * (1 + rng.random(nlev)), 0.0)
            d["qnr"] = np.where(lev > 3, 1e3 * (1 + rng.random(nlev)), 0.0)
            d["qv"] = np.where(cl, qsat, d["qv"])
            d["w"][:] = -0.5
        elif c == 4:  # large drops (D > 0.3 mm): breakup
            d["qr"] = np.where(lev > 2, 2e-3 * (1 + rng.random(nlev)), 0.0)
            d["qnr"] = np.where(lev > 2, 30.0 * (1 + rng.random(nlev)), 0.0)
        elif c == 5:  # water in the top level (ICON's implicit loop starts at kts+1)
            d["qc"][:3] = 2e-4
            d["qnc"][:3] = 1e8
            d["qr"][:3] = 3e-4
            d["qnr"][:3] = 2e3
            d["w"][:4] = 1.0
        elif c == 6:  # amounts near the 1e-9 / 1e-12 thresholds
            d["qc"] = np.where(lev % 3 == 0, 1e-9, np.where(lev % 3 == 1, 1.0000001e-9, 9.9e-13))
            d["qnc"] = np.full(nlev, 1e5)
            d["qr"] = np.where(lev % 2 == 0, 1e-12, 1.01e-9)
            d["qnr"] = np.full(nlev, 1.0)
        elif c == 7:  # q > 0 with n = 0: set_default_n branch
            d["qc"] = np.where(lev > 10, 2e-4, 0.0)
            d["qr"] = np.where(lev > 10, 1e-4, 0.0)
            d["qv"] = np.where(lev > 10, qsat, d["qv"])
        elif c == 8:  # tiny cloud with strong updraft: activation-only droplet number
            d["qc"] = np.where((lev > 10) & (lev < 20), 1e-15, 0.0)
            d["qv"] = np.where((lev > 10) & (lev < 20), 1.001 * qsat, d["qv"])
            d["w"][:] = 3.0
        elif c == 9:  # deep cloud, qc increasing with height, w>0 (in-cloud nucleation; z > z0)
            d["qc"] = np.where(lev < 25, 1e-4 + 2e-5 * (25 - lev), 0.0)
            d["qnc"] = np.where(lev < 25, 2e7, 0.0)
            d["qr"] = np.where(lev > 15, 1e-4, 0.0)
            d["qnr"] = np.where(lev > 15, 500.0, 0.0)
            d["qv"] = np.where(lev < 25, qsat, d["qv"])
            d["w"][1:26] = 0.8 + 0.1 * rng.random(25)
        elif c == 10:  # rain-dominated cloud (tau > 0.9), N_c above Ncn0, w < 0 (no activation)
            cl = (lev > 8) & (lev < 24)
            d["qc"] = np.where(cl, 1e-6, 0.0)
            d["qnc"] = np.where(cl, 5e8, 0.0)
            d["qr"] = np.where(cl, 5e-4, 0.0)
            d["qnr"] = np.where(cl, 2e3, 0.0)
            d["qv"] = np.where(cl, qsat, d["qv"])
            d["w"][:] = -0.2
        elif c == 11:  # activation edge branches (codex review): sub-floor updraft, updraft above
            # the table, vapour-limited nucleation, bottom-level exemption (qc grows downward)
            d["qnc"] = np.where(lev > 1, 1e6, 0.0)
            d["qc"] = np.where((lev > 1) & (lev < 25), 2e-4 + 1e-6 * (24 - lev), 0.0)  # qc/rho grows upward
            d["qc"][25:] = 1e-4 * (lev[25:] - 24)
            d["w"][3:10] = 0.05
            d["w"][10:18] = 7.0
            d["w"][18:25] = 1.0
            d["w"][26:] = 1.0
            d["qv"] = np.where((lev >= 17) & (lev < 24), 1e-9, qsat)
        elif c == 12:  # negative rain (entry clip) at the top level and at an active level
            d["qr"] = np.where(lev > 5, 3e-4, 0.0)
            d["qnr"] = np.where(lev > 5, 1e3, 0.0)
            d["qr"][0] = -1e-7
            d["qr"][14] = -2e-7
        cols.append(d)
    # qsat comes back float32 (no x64 here): keep those values, store float64
    a = {k: np.stack([c[k] for c in cols]).astype(np.float64) for k in cols[0]}
    tv = a["tk"] * (1.0 + (constants.R_v / R_D_ICON - 1.0) * a["qv"])
    a["rho"] = a["pres"] / (R_D_ICON * tv)
    a["dz"] = a["hhl"][:, :-1] - a["hhl"][:, 1:]
    for k in ["qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh", "ninact"]:
        a[k] = np.zeros_like(a["tk"])
    a["ninact"][10] = 1e4            # activated-IN number relaxed where qi == 0
    return a


def ice_fixture_cases(nlev=20, s4=False):
    """Synthetic mixed-phase columns for the stage-S3 ice processes (vote V55), ICON-native
    specific units, level 0 at the top.  Every column seeds the arms named in its comment.
    ``s4``: append the four stage-S4 columns 12-15 (vote V63; S3 files keep columns 0-11)."""
    tmelt = constants.T_freeze
    lev = np.arange(nlev)
    cols, sat_cells = [], []

    def col(t_top, t_bot, p_top, p_bot, z_top):
        tk = np.linspace(t_top, t_bot, nlev)
        pres = np.linspace(p_top, p_bot, nlev)
        d = dict(tk=tk, pres=pres, hhl=np.linspace(z_top, z_top - 4000.0, nlev + 1),
                 w=np.zeros(nlev + 1))
        for k in ["qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
                  "ninact"]:
            d[k] = np.zeros(nlev)
        return d

    qsi = lambda d: np.asarray(saturation_mixing_ratio_ice(d["tk"], d["pres"]), np.float64)  # noqa: E731
    qsw = lambda d: np.asarray(saturation_mixing_ratio(d["tk"], d["pres"]), np.float64)      # noqa: E731
    # 0 cirrus, strong updraft, no ice: Phillips deposition (xt and xs caps), KHL06 event
    d = col(205.0, 232.0, 20000.0, 30000.0, 12000.0)
    d["qv"] = 1.7 * qsi(d)
    d["w"][:] = np.linspace(2.0, 5.0, nlev + 1)
    cols.append(d)
    # 1 cirrus with pre-existing ice (w <= w_pre arm), some above ni_hom_max, weak updraft
    d = col(205.0, 232.0, 20000.0, 30000.0, 12000.0)
    d["qv"] = 1.7 * qsi(d)
    d["qi"][:] = 1e-5
    d["qni"][:] = np.where(lev % 4 == 3, 2e7, np.where(lev % 2 == 0, 1e5, 1e6))
    d["w"][:] = np.linspace(0.02, 0.5, nlev + 1)
    cols.append(d)
    # 2 mixed phase with cloud water: Phillips immersion arm, ice-supersaturated deposition
    d = col(250.0, 268.0, 50000.0, 70000.0, 7000.0)
    d["qv"] = qsw(d)
    d["qc"][:], d["qnc"][:] = 2e-4, 1e8
    d["qi"][:], d["qni"][:] = 1e-6, 1e4
    d["qs"][:], d["qns"][:] = 1e-5, 1e3
    cols.append(d)
    # 3 no cloud, ssi 1.001 .. 1.75: Phillips deposition arm (xs < 1 floor, xs cap)
    d = col(250.0, 268.0, 50000.0, 70000.0, 7000.0)
    d["qv"] = np.linspace(1.001, 1.75, nlev) * qsi(d)
    cols.append(d)
    # 4 n_inact above ni_het_max (Phillips skip) on top; exact ice saturation below
    d = col(240.0, 266.0, 40000.0, 70000.0, 8000.0)
    d["qv"] = 1.2 * qsi(d)
    d["ninact"][:10] = 3e5
    d["qi"][10:], d["qni"][10:] = 1e-6, 1e4
    d["qs"][10:], d["qns"][10:] = 1e-5, 1e3
    sat_cells += [(4, k) for k in range(10, nlev)]
    cols.append(d)
    # 5 cloud freezing -58 .. -28 C: instant (< -50 C) and rate arms, caps, ice clamps
    d = col(215.0, 245.0, 25000.0, 45000.0, 10000.0)
    d["qv"] = qsi(d)
    d["qc"][:] = np.where(lev % 3 == 0, 1e-9, 1e-4)
    d["qnc"][:] = np.where(lev % 4 == 1, 1e3, 1e8)
    d["qi"][:] = np.where(lev % 2 == 0, 1e-12, 1e-4)
    d["qni"][:] = np.where(lev % 2 == 0, 1e5, 1.0)
    cols.append(d)
    # 6 ice-subsaturated, all four ice species: sublimation, MAX(dep, -q), number floor 0
    d = col(230.0, 270.0, 30000.0, 70000.0, 9000.0)
    d["qv"] = 0.6 * qsi(d)
    d["qi"][:] = np.where(lev % 3 == 0, 1e-9, 1e-6)
    d["qni"][:] = np.where(lev % 3 == 0, 1e9, np.where(lev % 3 == 1, 0.01, 1e4))
    d["qs"][:], d["qns"][:] = 1e-5, np.where(lev % 2 == 0, 1e3, 1e-4)
    d["qg"][:], d["qng"][:] = 1e-4, 1e2
    d["qh"][:], d["qnh"][:] = 1e-3, 10.0
    cols.append(d)
    # 7 melting 273.5 .. 290 K: ice -> cloud (small) / rain (large), snow (instant > 10 K), graupel, hail
    d = col(273.5, 290.0, 60000.0, 95000.0, 4000.0)
    d["qv"] = 0.95 * qsw(d)
    d["qi"][:] = np.where(lev < 10, 1e-7, 1e-5)
    d["qni"][:] = np.where(lev < 10, 1e4, 1e2)
    d["qs"][:], d["qns"][:] = 1e-4, 1e4
    d["qg"][:], d["qng"][:] = 1e-3, 1e3
    d["qh"][:], d["qnh"][:] = 2e-3, 10.0
    d["qc"][:], d["qnc"][:] = 1e-5, 1e7
    d["qr"][:], d["qnr"][:] = 1e-4, 1e3
    cols.append(d)
    # 8 dry air just above tmelt: negative melting rates (MAX(0, .) floors)
    d = col(273.16, 276.0, 60000.0, 70000.0, 4000.0)
    d["qv"] = 0.2 * qsw(d)
    d["qs"][:], d["qns"][:] = 1e-5, 1e3
    d["qg"][:], d["qng"][:] = 1e-4, 1e2
    d["qh"][:], d["qnh"][:] = 1e-3, 10.0
    cols.append(d)
    # 9 evaporation of melting snow/graupel/hail: sub/supersaturated, q cap, n cap
    d = col(274.0, 295.0, 60000.0, 100000.0, 4000.0)
    d["qv"] = np.where(lev % 2 == 0, 0.5, 1.02) * qsw(d)
    small = lev % 4 == 0
    for q, n, qq, nn in (("qs", "qns", 1e-5, 1e3), ("qg", "qng", 1e-4, 1e2), ("qh", "qnh", 1e-3, 10.0)):
        d[q][:] = np.where(small, 1e-12, qq)
        d[n][:] = np.where(lev % 4 == 2, 1e-6, nn)
    cols.append(d)
    # 10 deep column 200 .. 290 K, everything seeded
    d = col(200.0, 290.0, 15000.0, 100000.0, 13000.0)
    d["qv"] = 0.9 * qsw(d)
    for q, n, qq, nn in (("qc", "qnc", 1e-4, 1e8), ("qr", "qnr", 1e-4, 1e3), ("qi", "qni", 1e-6, 1e5),
                         ("qs", "qns", 1e-5, 1e3), ("qg", "qng", 1e-4, 1e2), ("qh", "qnh", 1e-3, 10.0)):
        d[q][:], d[n][:] = qq, nn
    d["w"][:] = 1.0
    cols.append(d)
    # 11 edges: T == tmelt, T_nuc, the homogeneous 235 K bound, 180 K; q = 0 with n > 0, n = 0
    d = col(260.0, 260.0, 50000.0, 50000.0, 6000.0)
    d["tk"][:] = [tmelt, tmelt, tmelt, tmelt, 268.15, 268.15, 235.0, 235.0, 180.0, 180.0,
                  250.0, 250.0, 280.0, 280.0, 230.0, 230.0, 260.0, 260.0, 275.0, 275.0]
    d["qv"] = 1.3 * qsi(d)
    for q, n in (("qc", "qnc"), ("qi", "qni"), ("qs", "qns"), ("qg", "qng"), ("qh", "qnh")):
        d[q][:] = np.where(lev % 2 == 0, 1e-5, 0.0)
        d[n][:] = np.where(lev % 4 < 2, 1e4, 0.0)
    d["w"][:] = 3.0
    cols.append(d)
    if s4:
        # 12 riming-rich mixed phase 262..272 K (Hallett-Mossop 265-270 K, Tmax_gr_rime 270.16 K):
        # cloud + rain + all four ice species; small ice (no conversion) on odd levels
        d = col(262.0, 272.0, 55000.0, 75000.0, 5000.0)
        d["qv"] = qsw(d)
        d["qc"][:], d["qnc"][:] = 3e-4, 1e8
        d["qr"][:], d["qnr"][:] = 5e-4, 2e3
        d["qi"][:], d["qni"][:] = np.where(lev % 2 == 0, 5e-5, 2e-6), 5e3
        d["qs"][:], d["qns"][:] = 2e-4, 1e4
        d["qg"][:], d["qng"][:] = 1e-3, 1e3
        d["qh"][:], d["qnh"][:] = 2e-3, 50.0
        cols.append(d)
        # 13 graupel wet growth -25..-0.5 C: q_c + q_r above 1e-3 kg/m3 except every 5th level,
        # large and small graupel
        d = col(248.15, 272.65, 50000.0, 90000.0, 5000.0)
        d["qv"] = qsw(d)
        d["qc"][:], d["qnc"][:] = np.where(lev % 5 == 4, 1e-4, 2e-3), 2e8
        d["qr"][:], d["qnr"][:] = np.where(lev % 5 == 4, 0.0, 3e-3), 5e3
        d["qg"][:], d["qng"][:] = 5e-3, np.where(lev % 2 == 0, 1e2, 1e4)
        d["qi"][:], d["qni"][:] = 1e-5, 1e4
        d["qs"][:], d["qns"][:] = 1e-4, 1e4
        d["qh"][:], d["qnh"][:] = 1e-3, 10.0
        cols.append(d)
        # 14 rain freezing 225..272 K: rain below q_crit_fr (even levels) / large drops / small drops
        d = col(225.0, 272.0, 30000.0, 80000.0, 9000.0)
        d["qv"] = 0.9 * qsw(d)
        d["qr"][:] = np.where(lev % 2 == 0, 5e-7, np.where(lev % 4 == 1, 1e-3, 2e-4))
        d["qnr"][:] = np.where(lev % 4 == 1, 100.0, 5e4)
        cols.append(d)
        # 15 riming above freezing 273.5..281 K: enhanced melting, ice-rain riming T >= T_3 arm
        d = col(273.5, 281.0, 70000.0, 95000.0, 3000.0)
        d["qv"] = 0.98 * qsw(d)
        d["qc"][:], d["qnc"][:] = 3e-4, 1e8
        d["qr"][:], d["qnr"][:] = 1e-3, 3e3
        d["qi"][:], d["qni"][:] = 3e-5, 3e3
        d["qs"][:], d["qns"][:] = 3e-4, 1e4
        d["qg"][:], d["qng"][:] = 2e-3, 500.0
        d["qh"][:], d["qnh"][:] = 3e-3, 30.0
        cols.append(d)
    a = {k: np.stack([c[k] for c in cols]).astype(np.float64) for k in cols[0]}
    tv = a["tk"] * (1.0 + (constants.R_v / R_D_ICON - 1.0) * a["qv"])
    a["rho"] = a["pres"] / (R_D_ICON * tv)
    a["dz"] = a["hhl"][:, :-1] - a["hhl"][:, 1:]
    return a, sat_cells


def proc3_inputs(a, sat_cells):
    """Density-unit inputs of oracle_proc3; ``sat_cells`` get q_v exactly at ICON's ice
    saturation (vapor_dep_relaxation's |qvsidiff| <= eps arm), computed as ICON does."""
    p = proc_inputs(a)
    del p["vn"], p["vq"]
    for k in ["qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh", "ninact"]:
        p[k] = a["rho"] * a[k]
    p["dep_rate_ice"] = np.zeros_like(a["rho"])
    p["dep_rate_snow"] = np.zeros_like(a["rho"])
    for i, k in sat_cells:
        t = float(a["tk"][i, k])
        e_si = ICON_C1ES * math.exp(ICON_C3IES * (t - constants.T_freeze) / (t - ICON_C4IES))  # satcurve-ok: ICON sat_pres_ice, oracle fixture
        p["qv"][i, k] = e_si / (constants.R_v * t)
    return p


def proc_inputs(a):
    """Density-unit inputs of the process routines (prepare_twomoment conversion)."""
    rho = a["rho"]
    hlp = np.log(np.maximum(rho, 1e-6) / RHO0)
    p = dict(rho=rho, rhocorr=np.exp(-RHO_VEL * hlp), rhocld=np.exp(-RHO_VEL_C * hlp),
             pres=a["pres"], tk=a["tk"], w=a["w"], hhl=a["hhl"])
    for k in ["qv", "qc", "qnc", "qr", "qnr"]:
        p[k] = rho * a[k]
    # set_default_n / meanmass need n > 0 where q > 0 for the other processes
    p["vn"] = np.zeros_like(rho)
    p["vq"] = np.zeros_like(rho)
    return p


def cmd_fixtures(args):
    o = Oracle(args.lib, args.iicephase)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.cold:   # positive control for the iicephase switch: seeded ice below freezing
        base = fixture_cases()
        base["tk"] = base["tk"] - 40.0
        base["qi"][:, 10:20] = 1e-5
        base["qni"][:, 10:20] = 1e5
        res = o.mcrph(base, 30.0)
        np.savez(out / "mcrph_cold.npz", dt=30.0, **{f"in_{k}": v for k, v in base.items()},
                 **{f"out_{k}": res[k] for k in INOUT_2D + PREC + ["qrsflux"]})
        print(f"RESULT cold control banked in {out} (iicephase={args.iicephase})")
        return
    np.savez(out / "coefficients.npz", **{k: np.float64(v) for k, v in o.coefficients().items()})
    np.savez(out / "sk_table.npz", **o.sk_table())
    np.savez(out / "s2_coefficients.npz", **o.s2_coefficients())
    np.savez(out / "s2_ints.npz", **o.s2_ints())
    np.savez(out / "s2_gamtab.npz", **o.s2_gamtab())
    np.savez(out / "s2_estick.npz", **o.s2_estick())
    np.savez(out / "s2_phillips.npz", **o.s2_phillips())
    np.savez(out / "s2_dmin.npz", **o.s2_dmin())
    base = fixture_cases()
    n = 0
    for dt in (30.0, 60.0):
        res = o.mcrph(base, dt)
        np.savez(out / f"mcrph_dt{int(dt)}.npz", dt=dt,
                 **{f"in_{k}": v for k, v in base.items()},
                 **{f"out_{k}": res[k] for k in INOUT_2D + PREC + ["qrsflux"]})
        n += 1
    pin = proc_inputs(base)
    for pid, name in PROC_NAMES.items():
        r = o.proc(pid, pin, 30.0)
        np.savez(out / f"proc_{pid}_{name}.npz", dt=30.0, **{f"in_{k}": v for k, v in pin.items()},
                 **{f"out_{k}": r[k] for k in PROC_INOUT})
        n += 1
    ice, sat_cells = ice_fixture_cases()
    pin3 = proc3_inputs(ice, sat_cells)
    for pid, name in PROC3_NAMES.items():
        r = o.proc3(pid, pin3, 30.0)
        np.savez(out / f"proc_{pid}_{name}.npz", dt=30.0, **{f"in_{k}": v for k, v in pin3.items()},
                 **{f"out_{k}": r[k] for k in PROC3_INOUT})
        n += 1
    ice4, sat4 = ice_fixture_cases(s4=True)
    pin4 = proc3_inputs(ice4, sat4)
    pat = np.asarray(DEP_RATE_PATTERN)[np.arange(pin4["tk"].shape[1]) % len(DEP_RATE_PATTERN)]
    pin4["dep_rate_ice"] = np.broadcast_to(pat, pin4["tk"].shape).copy()
    pin4["dep_rate_snow"] = pin4["dep_rate_ice"].copy()
    for pid, name in PROC4_NAMES.items():
        r = o.proc3(pid, pin4, 30.0)
        np.savez(out / f"proc_{pid}_{name}.npz", dt=30.0, **{f"in_{k}": v for k, v in pin4.items()},
                 **{f"out_{k}": r[k] for k in PROC3_INOUT})
        n += 1
    # stage S5: whole call with ice on the 16 mixed-phase columns (vote V76), default
    # ldass_lhn = .FALSE. (qrsflux untouched), then the LHN arm (votes V73/V74) last
    for lhn in (0, 1):
        o.lib.oracle_set_lhn(lhn)
        for dt in (30.0, 60.0):
            res = o.mcrph(ice4, dt)
            np.savez(out / f"mcrph_ice{'_lhn' if lhn else ''}_dt{int(dt)}.npz", dt=dt,
                     **{f"in_{k}": v for k, v in ice4.items()},
                     **{f"out_{k}": res[k] for k in INOUT_2D + PREC + ["qrsflux"]})
            n += 1
    o.lib.oracle_set_lhn(0)
    print(f"RESULT fixtures banked: {n} npz in {out} (iicephase={args.iicephase})")


def cmd_compare(args):
    A, B = Path(args.a), Path(args.b)
    tot = bad = 0
    keep = lambda p: not (args.skip and p.name.startswith(args.skip))   # noqa: E731  (vote V75)
    na = sorted(p.name for p in A.glob("*.npz") if keep(p))
    nb = sorted(p.name for p in B.glob("*.npz") if keep(p))
    if not na or na != nb:
        print(f"RESULT compare {A.name} vs {B.name}: FILE SETS DIFFER or empty ({len(na)} vs {len(nb)})")
        return 4
    for name in na:
        fa = A / name
        za, zb = np.load(fa), np.load(B / name)
        if not za.files or sorted(za.files) != sorted(zb.files):
            print(f"  differs: {name} key sets")
            bad += 1
            continue
        for k in za.files:      # inputs and dt too: both sides must have run the same state
            tot += 1
            x, y = np.asarray(za[k]), np.asarray(zb[k])
            if x.dtype != y.dtype or x.dtype not in (np.float64, np.float32, np.int64):
                bad += 1
                print(f"  differs: {name}:{k} dtype {x.dtype}/{y.dtype}")
                continue
            u = np.uint32 if x.dtype == np.float32 else np.uint64     # bit patterns
            if x.shape != y.shape or not np.array_equal(x.view(u), y.view(u)):
                bad += 1
                msg = (f"max|d|={np.max(np.abs(x - y)):.3e} n={int(np.sum(x != y))}"
                       if x.shape == y.shape else "shape")
                print(f"  differs: {fa.name}:{k} {msg}")
    print(f"RESULT compare {A.name} vs {B.name}: {tot - bad}/{tot} arrays bitwise equal")
    return 0 if bad == 0 else 4


def cmd_switch_live(args):
    """Positive control: same inputs, finite outputs, and the switch moves tk or q_v."""
    za, zb = np.load(Path(args.a) / args.file), np.load(Path(args.b) / args.file)
    same_in = sorted(za.files) == sorted(zb.files) and all(
        za[k].dtype == np.float64 and np.array_equal(za[k].view(np.int64), zb[k].view(np.int64))
        for k in za.files if k.startswith("in_") or k == "dt")
    finite = all(np.isfinite(z[k]).all() for z in (za, zb) for k in z.files)
    moved = {k: int((za[k] != zb[k]).sum()) for k in ("out_tk", "out_qv")}
    ok = same_in and finite and sum(moved.values()) > 0
    print(f"RESULT switch live {args.file}: inputs identical {same_in}, finite {finite}, changed {moved} -> {ok}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fixtures")
    f.add_argument("lib")
    f.add_argument("outdir")
    f.add_argument("--iicephase", type=int, default=1)
    f.add_argument("--cold", action="store_true")
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--skip", default="", help="file-name prefix left out of the comparison")
    v = sp.add_parser("switch_live")
    v.add_argument("a")
    v.add_argument("b")
    v.add_argument("--file", default="mcrph_cold.npz")
    args = ap.parse_args()
    if args.cmd == "switch_live":
        return cmd_switch_live(args)
    if args.cmd == "fixtures":
        cmd_fixtures(args)
        return 0
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
