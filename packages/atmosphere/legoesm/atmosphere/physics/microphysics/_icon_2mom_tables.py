"""ICON two-moment (Seifert-Beheng) microphysics -- stage S2: host-side setup and tables.

Port of what ``mo_2mom_mcrph_driver.f90::two_moment_mcrph_init(igscp=4)`` computes once
with ``cfg_2mom_default`` (ICON release-2026.10), host-side in float64 at import, in
Fortran operation order (``.physics-validator/icon_oracle/sb2m/port/RULES.md``):

* the six particle types after ``init_2mom_scheme`` (``cloud_nue1mue1``, ``rainSBB``,
  ``ice_cosmo5``, ``snowSBB``, ``graupelhail_cosmo5``, ``hail_cosmo5``; the default
  configuration overrides none of their fields),
* the run-time ``particle_coeffs`` of every species (``setup_particle_coeffs``,
  ``init_2mom_sedi_vel``, ice/snow/graupel self-collection, cloud autoconversion, the
  rain mu-D_m block), the 13 collection-coefficient sets, the CCN coefficients,
  ``rain_nm*`` / ``rain_g*`` / ``graupel_nm*`` / ``graupel_g*``, ``rain_gfak`` and the REAL
  ``cfg_params`` fields the processes read (vote V32),
* the lower incomplete-gamma lookup tables ``rain_ltable1..3`` / ``graupel_ltable1..2``
  (``incgfct_lower_lookupcreate``, ``mo_2mom_mcrph_util.f90:333``),
* the sticking-efficiency tables (``init_estick_ltab_equi``; ``iice_stick = 10``,
  ``isnow_stick = 5``, ``iparti_stick = 5``),
* the Phillips et al. (2010) activated-fraction tables ``afrac_dust/soot/orga``
  (REAL(sp), parsed from ICON's ``phillips_nucleation_2010.incf``, copied verbatim into
  ``data/``; entries no DATA statement covers stay 0 as in Fortran static storage).

Not ported (``port/RULES.md`` UNCOVERED): the shedding coefficients and their 24 tables
(``itype_shedding_gh = 0``, vote V29), ``setup_diag_coeffs`` (read by no 2-moment process,
vote V31), the hail wet-growth D_min table (read by shedding only, V46).
The graupel wet-growth D_min table (``DMIN_WG_GRAUPEL``) is built from ICON's release
``dmin_wetgrowth_graupelhail_cosmo5.nc`` (verbatim copy in ``data/``, votes V42-V45).

Bitwise against the compiled ICON (gfortran 8.5 -O0, no -fdefault-real-8) on glibc:
``GAMMA`` = libm ``tgamma`` via ctypes (vote V24); ``EXP`` / ``LOG`` / real ``**`` are
Python's ``math.exp`` / ``math.log`` / float ``**``, which call libm ``exp`` / ``log`` /
``pow``; default-REAL literals are rounded to binary32 exactly as the compiler does (S1).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from legoesm import constants

_LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
_LIBM.tgamma.restype, _LIBM.tgamma.argtypes = ctypes.c_double, [ctypes.c_double]


def _gamma(x: float) -> float:
    """Fortran ``GAMMA`` (gfortran -> libm ``tgamma``)."""
    return _LIBM.tgamma(x)


def _f32(lit: str) -> float:
    """A Fortran default-REAL literal: the decimal string rounded once to binary32
    (round-half-even, as gfortran/MPFR), returned widened to float64 (rule S1)."""
    exact = Fraction(lit)
    c = np.float32(float(exact))            # may be double-rounded: check the neighbours
    cands = (np.nextafter(c, np.float32(-np.inf)), c, np.nextafter(c, np.float32(np.inf)))
    best = min(cands, key=lambda v: (abs(Fraction(float(v)) - exact),
                                      int(np.array(v).view(np.uint32)) & 1))
    return float(best)


def _powi(x: float, n: int) -> float:
    """Real ``**`` integer variable: gfortran ``__builtin_powi`` -> libgcc ``__powidf2``
    (square-and-multiply, r = 1 first), rule S10."""
    r, b = 1.0, abs(n)
    while True:
        if b & 1:
            r *= x
        b //= 2
        if b == 0:
            break
        x *= x
    return 1.0 / r if n < 0 else r


def _fmin(a: float, b: float) -> float:
    """gfortran -O0 ``MIN(a, b)`` (graupel rule R2)."""
    return b if (b < a or math.isnan(a)) else a


# --- ICON constants (mo_physical_constants / iconmath / mo_2mom_mcrph_setup) ---
_MISSING = -sys.float_info.max          # mo_2mom_mcrph_main: missing = -HUGE(1.0_wp)
_PI = math.pi                           # iconmath pi (3.14159265358979323846..._wp)
_PI8 = _PI / 8.0                        # pi8 = pi/8.0_wp (PARAMETER)
_T3 = constants.T_freeze                # tmelt
_NU_L = 1.50e-5                         # con_m
_N_SC, _N_F = 0.710, 0.333              # N_sc, n_f
_NSC_NF_SQRT_NUL = (_N_SC ** _N_F, math.sqrt(_NU_L))   # folded PARAMETER expressions (S4)
_M_F = _f32("0.500")                    # vent_coeff_b m_f (default-REAL literal)
_KC_AUTOCON = 9.44e9                    # setup_cloud_autoconversion_sb
_AU_TWENTIETH = 1.0 / 20.0              # (1.0_wp / 20.0_wp)

# --- particle types (mo_2mom_mcrph_main.f90:159-406), field order of TYPE particle ---
PARTICLE_FIELDS = ("nu", "mu", "x_max", "x_min", "a_geo", "b_geo", "a_vel", "b_vel", "a_ven",
                   "b_ven", "cap", "vsedi_max", "vsedi_min", "ecoll_c", "d_crit_c", "q_crit_c",
                   "s_vel", "lwf_cnorm1", "lwf_cnorm2", "lwf_cnorm3", "lwf_cmelt1", "lwf_cmelt2")
_M = _MISSING
# each literal as in the source: "..." = default REAL (float32), float = double (d0 / _wp)
_PARTICLE_SRC = {
    "cloud": ("1.000000", "1.000000", 2.60e-10, 4.20e-15, 1.24e-01, "0.333333", 3.75e+05,
              "0.666667", "0.780000", "0.308000", "2.00", "1.0", "0.0", _M, _M, _M, _M,
              _M, _M, _M, _M, _M),
    "rain": ("1.000000", "0.333333", 6.50e-05, 2.60e-10, 1.24e-01, "0.333333", "114.0137",
             "0.234370", "0.780000", "0.308000", "2.000000", 2.000e+1, "0.1", _M, _M, _M, _M,
             _M, _M, _M, _M, _M),
    "ice": ("0.000000", "0.333333", 1.00e-05, 1.00e-12, "0.835000", "0.390000", 2.77e+01,
            "0.215790", "0.780000", "0.308000", "3.0", "3.0", "0.0", "0.80", 150.0e-6, 1.000e-5,
            "0.25", _M, _M, _M, _M, _M),
    "snow": ("0.000000", "0.500000", 2.00e-05, 1.00e-10, "5.130000", "0.500000", "400.0000",
             "0.350000", "0.780000", "0.308000", "3.00", "3.0", "0.1", "0.80", 150.0e-6,
             1.000e-5, "0.25", _M, _M, _M, _M, _M),
    "graupel": ("1.000000", "0.333333", 5.30e-04, 4.19e-09, 1.42e-01, "0.314000", "100.0",
                "0.34", "0.780000", "0.308000", "2.00", "80.0", "0.10", "1.0", 100.0e-6,
                1.000e-6, "0.0", _M, _M, _M, _M, _M),
    "hail": ("1.000000", "0.333333", 5.00e-03, 2.60e-9, "0.1366", "0.333333", "39.3",
             "0.166667", "0.780000", "0.308000", "2.00", "30.0", "0.1", "1.0", 100.0e-6,
             1.000e-6, "0.0", _M, _M, _M, _M, _M),
}
PARTICLES = {sp: dict(zip(PARTICLE_FIELDS, (_f32(v) if isinstance(v, str) else v for v in vals)))
             for sp, vals in _PARTICLE_SRC.items()}
_HAIL_VIVEK = dict(x_max=5.40e-4, a_geo=1.28e-1)  # main.f90:256,258 (double literals)
_VIVEK_LWF = dict(zip(PARTICLE_FIELDS[-5:], map(_f32, ("0.5", "4.0", "0.5", "7.246261", "0.666666"))))

# t_cfg_2mom: unset default, and the strict lower gate of a namelist override
CFG_UNSET, CFG_SET_ABOVE = -999.99, -900.0

# init_2mom_scheme, main.f90:772–803. The other particle fields are fixed.
_SHAPE_FIELDS = ("nu", "mu", "a_geo", "b_geo", "a_vel", "b_vel")
_PARTICLE_OVERRIDES = {
    "rain": {"nu": "nu_r"},
    "ice": dict(zip(_SHAPE_FIELDS, ("nu_i", "mu_i", "ageo_i", "bgeo_i", "avel_i", "bvel_i")),
                cap="cap_ice"),
    "snow": dict(zip(_SHAPE_FIELDS, ("nu_s", "mu_s", "ageo_s", "bgeo_s", "avel_s", "bvel_s")),
                 cap="cap_snow", vsedi_max="vsedi_max_s"),
    "graupel": dict(zip(_SHAPE_FIELDS, ("nu_g", "mu_g", "ageo_g", "bgeo_g", "avel_g", "bvel_g"))),
    "hail": dict(zip(_SHAPE_FIELDS, ("nu_h", "mu_h", "ageo_h", "bgeo_h", "avel_h", "bvel_h")),
                 x_max="xmax_h"),
}


def init_2mom_types_base(inwp_gscp):
    """Select particle constructors using the first domain's inwp_gscp."""
    particles = {sp: p.copy() for sp, p in PARTICLES.items()}
    if inwp_gscp == 7:
        particles["graupel"].update(_VIVEK_LWF)
        particles["hail"].update(_VIVEK_LWF, **_HAIL_VIVEK)
    return particles


def init_2mom_scheme(inwp_gscp, cfg):
    """Apply the twomom_mcrph_nml particle overrides to the base set."""
    particles = init_2mom_types_base(inwp_gscp)
    for sp, fields in _PARTICLE_OVERRIDES.items():
        for field, name in fields.items():
            value = float(cfg.get(name, CFG_UNSET))
            if value > CFG_SET_ABOVE:
                particles[sp][field] = value
    return particles

# rainSBBcoeffs (alfa, beta default REAL; the rest double) and cfg_2mom_default rain_cmu*
_RAIN_SBB = dict(alfa=_f32("9.292000"), beta=_f32("9.623000"), gama=6.222e+2, cmu2=1.000e+3,
                 cmu4=1.0, cmu5=2)
_CFG = dict(rain_cmu0=6.0, rain_cmu1=30.0, rain_cmu3=1.1e-3, rain_cmu4=1.0, ccn_wcb_min=0.1,
            alpha_spacefilling=0.01, in_fact=1.0, melt_g_tune_fac=1.0, melt_h_tune_fac=1.0,
            d_conv_ii=75.0e-6, d_rainfrz_ig=0.50e-3, d_rainfrz_gh=1.25e-3, ecoll_gg=0.10,
            ecoll_gg_wet=0.40, tcoll_gg_wet=270.16, tmax_gr_rime=270.16, d_shed_gh=9e-3,
            wgt_d_coll_limgrprod=0.5, wgt_rho_coll_limgrprod=0.5,
            iice_stick=10, isnow_stick=5, iparti_stick=5)
_CFG_REAL_READ = ("alpha_spacefilling", "in_fact", "melt_g_tune_fac", "melt_h_tune_fac",
                  "d_conv_ii", "d_rainfrz_ig", "d_rainfrz_gh", "ecoll_gg", "ecoll_gg_wet",
                  "tcoll_gg_wet", "tmax_gr_rime", "d_shed_gh", "wgt_d_coll_limgrprod",
                  "wgt_rho_coll_limgrprod")
# set_ccn_cloud_type, ccn_type 7 (intermediate)
_CCN = dict(ncn0=250.0e6, nmin=35.0e6, lsigs=0.4, r2=0.03, etas=0.8,
            wcb_min=_CFG["ccn_wcb_min"], z0=4000.0, z1e=2000.0)
CLOUD_TYPE = 2600 + 10 * 7 + 3          # cloud_type_default_gscp4 + 10*ccn_type + iwarmrain

PCOEFF_FIELDS = ("a_f", "b_f", "c_i", "c_z", "coeff_alfa_n", "coeff_alfa_q", "coeff_lambda",
                 "alfa", "beta", "gama", "cmu0", "cmu1", "cmu2", "cmu3", "cmu4", "k_au", "k_sc",
                 "sc_coll_n", "sc_delta_n", "sc_theta_n", "sc_delta_q", "sc_theta_q")
COLL1_FIELDS = ("delta_n_aa", "delta_n_ab", "delta_n_bb", "delta_q_aa", "delta_q_ab",
                "delta_q_bb", "theta_n_aa", "theta_n_ab", "theta_n_bb", "theta_q_aa",
                "theta_q_ab", "theta_q_bb")
COLL2_FIELDS = ("delta_n_aa", "delta_n_ab", "delta_n_bb", "delta_q_aa", "delta_q_ab",
                "delta_q_ba", "delta_q_bb", "theta_n_aa", "theta_n_ab", "theta_n_bb",
                "theta_q_aa", "theta_q_ab", "theta_q_ba", "theta_q_bb")
# (name, a, b, type): init_2mom_scheme_once call order, mo_2mom_mcrph_main.f90:1040-1336
COLL_PAIRS = (("scr", "snow", "cloud", 1), ("srr", "snow", "rain", 2), ("irr", "ice", "rain", 2),
              ("icr", "ice", "cloud", 1), ("hrr", "hail", "rain", 1),
              ("grr", "graupel", "rain", 1), ("hcr", "hail", "cloud", 1),
              ("gcr", "graupel", "cloud", 1), ("sic", "snow", "ice", 1),
              ("hic", "hail", "ice", 1), ("gic", "graupel", "ice", 1),
              ("hsc", "hail", "snow", 1), ("gsc", "graupel", "snow", 1))


# --- mo_2mom_mcrph_setup.f90 functions, Fortran operation order ---
def _g12(p):
    return _gamma((p["nu"] + 1.0) / p["mu"]), _gamma((p["nu"] + 2.0) / p["mu"])


def _vent_coeff_a(p, n):
    g1, g2 = _g12(p)
    return (p["a_ven"] * _gamma((p["nu"] + n + p["b_geo"]) / p["mu"]) / g1
            * (g1 / g2) ** (p["b_geo"] + n - 1.0))


def _vent_coeff_b(p, n):
    g1, g2 = _g12(p)
    e = (_M_F + 1.0) * p["b_geo"] + _M_F * p["b_vel"]
    return (p["b_ven"] * _gamma((p["nu"] + n + (_M_F + 1.0) * p["b_geo"] + _M_F * p["b_vel"])
                                / p["mu"])
            / g1 * (g1 / g2) ** (e + n - 1.0))


def _moment_gamma(p, n):
    g1, g2 = _g12(p)
    return _gamma((n + p["nu"] + 1.0) / p["mu"]) / g1 * _powi(g1 / g2, n)


def _coll_delta(p, n):
    g1, g2 = _g12(p)
    return (_gamma((2.0 * p["b_geo"] + p["nu"] + 1.0 + n) / p["mu"])
            / _gamma((p["nu"] + 1.0 + n) / p["mu"])
            * g1 ** (2.0 * p["b_geo"]) / g2 ** (2.0 * p["b_geo"]))


def _coll_delta_12(p1, p2, n):
    a1, b1 = _g12(p1)
    a2, b2 = _g12(p2)
    return (2.0 * _gamma((p1["b_geo"] + p1["nu"] + 1.0) / p1["mu"]) / a1
            * a1 ** p1["b_geo"] / b1 ** p1["b_geo"]
            * _gamma((p2["b_geo"] + p2["nu"] + 1.0 + n) / p2["mu"])
            / _gamma((p2["nu"] + 1.0 + n) / p2["mu"])
            * a2 ** p2["b_geo"] / b2 ** p2["b_geo"])


def _coll_theta(p, n):
    g1, g2 = _g12(p)
    return (_gamma((2.0 * p["b_vel"] + 2.0 * p["b_geo"] + p["nu"] + 1.0 + n) / p["mu"])
            / _gamma((2.0 * p["b_geo"] + p["nu"] + 1.0 + n) / p["mu"])
            * g1 ** (2.0 * p["b_vel"]) / g2 ** (2.0 * p["b_vel"]))


def _coll_theta_12(p1, p2, n):
    a1, b1 = _g12(p1)
    a2, b2 = _g12(p2)
    return (2.0 * _gamma((p1["b_vel"] + 2.0 * p1["b_geo"] + p1["nu"] + 1.0) / p1["mu"])
            / _gamma((2.0 * p1["b_geo"] + p1["nu"] + 1.0) / p1["mu"])
            * a1 ** p1["b_vel"] / b1 ** p1["b_vel"]
            * _gamma((p2["b_vel"] + 2.0 * p2["b_geo"] + p2["nu"] + 1.0 + n) / p2["mu"])
            / _gamma((2.0 * p2["b_geo"] + p2["nu"] + 1.0 + n) / p2["mu"])
            * a2 ** p2["b_vel"] / b2 ** p2["b_vel"])


def _collection(pa, pb, typ):
    """setup_particle_collection_type1 / type2 (coll_*_11 = f(pa), coll_*_22 = f(pb))."""
    d = dict(delta_n_aa=_coll_delta(pa, 0), delta_n_ab=_coll_delta_12(pa, pb, 0),
             delta_n_bb=_coll_delta(pb, 0),
             delta_q_aa=_coll_delta(pa, 0 if typ == 1 else 1),
             delta_q_ab=_coll_delta_12(pa, pb, 1), delta_q_bb=_coll_delta(pb, 1),
             theta_n_aa=_coll_theta(pa, 0), theta_n_ab=_coll_theta_12(pa, pb, 0),
             theta_n_bb=_coll_theta(pb, 0),
             theta_q_aa=_coll_theta(pa, 0 if typ == 1 else 1),
             theta_q_ab=_coll_theta_12(pa, pb, 1), theta_q_bb=_coll_theta(pb, 1))
    if typ == 2:
        d.update(delta_q_ba=_coll_delta_12(pb, pa, 1), theta_q_ba=_coll_theta_12(pb, pa, 1))
    return {k: d[k] for k in (COLL1_FIELDS if typ == 1 else COLL2_FIELDS)}


def _particle_coeffs(particles=PARTICLES, cfg=_CFG):
    """init_2mom_scheme_once: every species' particle_coeffs, in call order."""
    pc = {sp: dict.fromkeys(PCOEFF_FIELDS, _MISSING) for sp in particles}
    pc["rain"]["cmu5"] = _RAIN_SBB["cmu5"]

    def setup(sp):                      # setup_particle_coeffs
        p = particles[sp]
        pc[sp].update(c_i=1.0 / p["cap"], a_f=_vent_coeff_a(p, 1),
                      b_f=_vent_coeff_b(p, 1) * _NSC_NF_SQRT_NUL[0] / _NSC_NF_SQRT_NUL[1],
                      c_z=_moment_gamma(p, 2))

    setup("rain")
    pc["rain"].update(alfa=_RAIN_SBB["alfa"], beta=_RAIN_SBB["beta"], gama=_RAIN_SBB["gama"],
                      cmu2=_RAIN_SBB["cmu2"], cmu0=cfg["rain_cmu0"], cmu1=cfg["rain_cmu1"],
                      cmu3=cfg["rain_cmu3"], cmu4=cfg["rain_cmu4"])
    for sp in ("ice", "snow", "graupel", "hail"):     # init_2mom_sedi_vel (INTENT(OUT))
        p = particles[sp]
        g1, g2 = _g12(p)
        pc[sp].update(
            coeff_alfa_n=p["a_vel"] * _gamma((p["nu"] + p["b_vel"] + 1.0) / p["mu"]) / g1,
            coeff_alfa_q=p["a_vel"] * _gamma((p["nu"] + p["b_vel"] + 2.0) / p["mu"]) / g2,
            coeff_lambda=g1 / g2)
    for sp in ("ice", "graupel", "hail", "snow"):
        setup(sp)
    g = particles["graupel"]                          # setup_graupel_selfcollection
    delta_n = 2.0 * _coll_delta(g, 0) + _coll_delta_12(g, g, 0)
    theta_n = (2.0 * _coll_theta(g, 0) - _coll_theta_12(g, g, 0)) ** 0.5
    pc["graupel"]["sc_coll_n"] = _PI8 * delta_n * theta_n
    s = particles["snow"]                             # setup_snow_selfcollection
    pc["snow"].update(sc_delta_n=2.0 * _coll_delta(s, 0) + _coll_delta_12(s, s, 0),
                      sc_theta_n=2.0 * _coll_theta(s, 0) - _coll_theta_12(s, s, 0))
    i = particles["ice"]                              # setup_ice_selfcollection
    pc["ice"].update(
        sc_delta_n=_coll_delta(i, 0) + _coll_delta_12(i, i, 0) + _coll_delta(i, 0),
        sc_delta_q=_coll_delta(i, 0) + _coll_delta_12(i, i, 1) + _coll_delta(i, 1),
        sc_theta_n=_coll_theta(i, 0) - _coll_theta_12(i, i, 0) + _coll_theta(i, 0),
        sc_theta_q=_coll_theta(i, 0) - _coll_theta_12(i, i, 1) + _coll_theta(i, 1))
    setup("cloud")
    c = particles["cloud"]                            # setup_cloud_autoconversion_sb, mu == 1
    if c["mu"] != 1.0:
        raise ValueError("cloud mu /= 1: the Seifert (2002) k_au branch is not ported")
    nu = c["nu"]
    pc["cloud"].update(
        k_au=_KC_AUTOCON / c["x_max"] * _AU_TWENTIETH * (nu + 2.0) * (nu + 4.0) / ((nu + 1.0) * (nu + 1.0)),
        k_sc=_KC_AUTOCON * (nu + 2.0) / (nu + 1.0))
    return pc


def lwf_hail_coefficients():
    """Kernel fields changed by the gscp=7 hail_vivek geometry (main.f90:252)."""
    particles = init_2mom_types_base(7)
    hail = particles["hail"]
    pc = _particle_coeffs(particles)["hail"]
    return dict(
        hail_x_max=hail["x_max"], hail_a_geo=hail["a_geo"],
        hail_a_f=pc["a_f"], hail_b_f=pc["b_f"], hail_af_aven=pc["a_f"] / hail["a_ven"],
        **{f"{name}_{key}": value for name, a, b, typ in COLL_PAIRS if "hail" in (a, b)
           for key, value in _collection(particles[a], particles[b], typ).items()},
    )


# --- incomplete-gamma lookup tables (mo_2mom_mcrph_util.f90:137-419) ---
NLOOKUP, NLOOKUPHR_DUMMY = 2000, 10
_IGF_MAXITER, _IGF_EPS, _IGF_FPMIN = 100, 3.0e-7, 1.0e-30
_IGF_C = (36.629433904824623e0, -0.119475603955226e0, 0.339332937820052e0, 1.156369000458310e0)
_NINT_HR_FRAC = np.float32(_f32("0.01"))            # NINT(0.01*(n-1)): default-REAL product


def _gamma_help_ser(a, x):
    gln = math.log(_gamma(a))
    if x <= 0.0:
        if x < 0.0:
            raise ValueError("gamma_help_ser: x < 0")
        return 0.0, gln
    ap, s = a, 1.0 / a
    de = s
    for _ in range(_IGF_MAXITER):
        ap = ap + 1.0
        de = de * x / ap
        s = s + de
        if abs(de) < abs(s) * _IGF_EPS:
            break
    if abs(de) >= abs(s) * _IGF_EPS:
        raise ValueError("gamma_help_ser: a too large, maxiter too small")
    return s * math.exp(-x + a * math.log(x) - gln), gln


def _gamma_help_cf(a, x):
    gln = math.log(_gamma(a))
    b = x + 1.0 - a
    c = 1.0 / _IGF_FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, _IGF_MAXITER + 1):
        an = -(i * (i - a))
        b = b + 2.0
        d = an * d + b
        if abs(d) < _IGF_FPMIN:
            d = _IGF_FPMIN
        c = b + an / c
        if abs(c) < _IGF_FPMIN:
            c = _IGF_FPMIN
        d = 1.0 / d
        de = d * c
        h = h * de
        if abs(de - 1.0) < _IGF_EPS:
            break
    if abs(de - 1.0) >= _IGF_EPS:
        raise ValueError("gamma_help_cf: a too large, maxiter too small")
    return math.exp(-x + a * math.log(x) - gln) * h, gln


def _incgfct_lower(a, x):
    """gamma_p * EXP(gln) (incgfct_lower)."""
    if x < 0.0 or a <= 0.0:
        raise ValueError("gamma_p: bad arguments")
    if x < a + 1.0:
        gam, gln = _gamma_help_ser(a, x)
    else:
        gcf, gln = _gamma_help_cf(a, x)
        gam = 1.0 - gcf
    return math.exp(gln) * gam


def _nint(v) -> int:
    """Fortran NINT: nearest, ties away from zero (ForTress trap)."""
    f = Fraction(float(v))
    r = math.floor(abs(f) + Fraction(1, 2))
    return r if f >= 0 else -r


# Shared by the ICON wet-growth setup and radar reflectivity ports.
fortran_real = _f32
fortran_nint = _nint
fortran_gamma, moment_gamma = _gamma, _moment_gamma


def incgfct_lower_lookupcreate(a: float, nl: int = NLOOKUP, nlhr: int = NLOOKUPHR_DUMMY) -> dict:
    """One gamlookuptable: a, dx, dxhr, odx, odxhr, x(nl), xhr(nlhr), igf(nl), igfhr(nlhr)."""
    c1, c2, c3, c4 = _IGF_C
    x = np.zeros(nl)
    igf = np.zeros(nl)
    x[nl - 2] = c1 * (1.0 - math.exp(c2 * a ** c3)) + c4 * a    # x(n-1)
    dx = float(x[nl - 2]) / (nl - 2.0)
    odx = 1.0 / dx
    for i in range(1, nl):
        x[i - 1] = (i - 1) * dx
        igf[i - 1] = _incgfct_lower(a, float(x[i - 1]))
    x[nl - 1] = (nl - 1) * dx
    igf[nl - 1] = _gamma(a)
    ihr = _nint(_NINT_HR_FRAC * np.float32(nl - 1))
    dxhr = float(x[ihr - 1]) / (nlhr - 1.0)
    odxhr = 1.0 / dxhr
    xhr = np.array([(i - 1) * dxhr for i in range(1, nlhr + 1)])
    igfhr = np.array([_incgfct_lower(a, float(v)) for v in xhr])
    return dict(a=a, dx=dx, dxhr=dxhr, odx=odx, odxhr=odxhr, x=x, xhr=xhr, igf=igf, igfhr=igfhr)


# --- sticking efficiencies (mo_2mom_mcrph_util.f90:1890-2069) ---
N_ESTICK = 801
_ESTICK_TMIN, _ESTICK_TMAX = -70.0, 10.0
_E10 = (0.035, 0.7, 0.2)                              # istick 10: MIN(10**(0.035 T_c - 0.7), 0.2)
# istick 5 (Connolly et al. 2012): (T_c lower bound, slope, offset, e_i at that bound) pieces
_E5_HI, _E5_LO = 0.14, 0.04
_E5 = ((-10.0, 0.01, 10.0, 0.24), (-15.0, 0.08, 15.0, 0.64), (-20.0, -0.10, 20.0, 0.14),
       (-40.0, -0.005, 40.0, 0.04))


def _e_stick(t_a: float, istick: int) -> float:
    t_c = t_a - _T3
    if istick == 10:
        return _fmin(10.0 ** (_E10[0] * t_c - _E10[1]), _E10[2])
    if istick == 5:
        if t_c >= 0.0:
            return _E5_HI
        for lo, slope, shift, off in _E5:
            if t_c >= lo:
                return -(slope * (t_c + shift)) + off   # -0.01_wp*(T_c+10_wp)+0.24_wp
        return _E5_LO
    from ._icon_2mom_util_ext import e_stick

    return e_stick(t_a, istick, sw=None)


def init_estick_ltab_equi(istick: int) -> dict:
    dx1 = (_ESTICK_TMAX - _ESTICK_TMIN) / (N_ESTICK - 1.0)
    x1 = np.array([_ESTICK_TMIN + (i - 1) * dx1 + _T3 for i in range(1, N_ESTICK + 1)])
    return dict(dx1=dx1, odx1=1.0 / dx1, x1=x1,
                ltable=np.array([_e_stick(float(t), istick) for t in x1]))


# --- Phillips et al. (2010) tables (phillips_nucleation_2010.incf, verbatim copy) ---
PHILLIPS_INCF = Path(__file__).resolve().parent / "data" / "phillips_nucleation_2010.incf"
PHILLIPS_INCF_SHA256 = "c382a54704cc3b768c7657bf5efc5baaf00eb1e7084c1f530bcf369e55c6f5be"
_DATA_RE = re.compile(r"^DATA afrac_(dust|soot|orga)\(\s*(\d+):\s*(\d+),\s*(\d+)\)\s*/(.*)/\s*$")
_N_AFRAC = 101                                        # REAL(sp) (0:100, 0:100)


def phillips_tables(path: Path = PHILLIPS_INCF) -> dict[str, np.ndarray]:
    """afrac_dust/soot/orga as float32 (101, 101), index [i, j] = Fortran (i, j); entries no
    DATA statement sets stay 0 (static storage)."""
    out = {k: np.zeros((_N_AFRAC, _N_AFRAC), np.float32) for k in ("dust", "soot", "orga")}
    lines = path.read_text().splitlines()
    n_data = 0
    for ln in lines:
        if not ln.startswith("DATA"):
            continue
        m = _DATA_RE.match(ln)
        if m is None:
            raise ValueError(f"unparsed DATA statement: {ln!r}")
        name, i0, i1, j = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        vals = [np.float32(_f32(v.strip())) for v in m.group(5).split(",")]
        if len(vals) != i1 - i0 + 1:
            raise ValueError(f"DATA count mismatch: {ln!r}")
        out[name][i0:i1 + 1, j] = vals
        n_data += 1
    if n_data != sum(ln.startswith("DATA") for ln in lines) or n_data == 0:
        raise ValueError("Phillips DATA statements not all parsed")
    return {f"afrac_{k}": v for k, v in out.items()}


# --- graupel wet-growth D_min table (mo_2mom_mcrph_util.f90:1028-1442), vote V42-V46 ---
# ICON's default (luse_dmin_wetgrowth_table = .true.) reads dmin_wetgrowth_lookup.nc from the run
# dir, which ICON's run setup links to data/dmin_wetgrowth_graupelhail_cosmo5.nc (copied verbatim
# into data/); init_dmin_wg_gr_ltab_equi(..., ndT = 61, ...) (driver.f90:1337) resamples it.
DMIN_NC = Path(__file__).resolve().parent / "data" / "dmin_wetgrowth_graupelhail_cosmo5.nc"
DMIN_NC_SHA256 = "94aaa4bdf9af8588badc881f9078b53cd61416a22861ff8a31dd0f52ec2afc32"
_DMIN_NDT = 61
DMIN_ATTR_TOL = 1e-3                    # read_dmin_wetgrowth_table: ABS(nc_x - parti%x) > 1e-3_wp
_DMIN_FILL_TOL = 1e-6                    # WHERE (ABS(dmin - fillval) < 1e-6_wp)
_DMIN_FILL = _f32("999.99")              # ... dmin = 999.99 (default-REAL literal, S1)
_DMIN_HPA, _DMIN_G, _DMIN_MM = 100.0, 0.001, 0.001   # hPa -> Pa, g/m3 -> kg/m3, mm -> m


class DminGeometryMismatch(ValueError):
    """NetCDF lookup belongs to a different particle geometry."""


def dmin_wetgrowth_table(path: Path = DMIN_NC, ndt: int = _DMIN_NDT, *, particle=None) -> dict:
    """Read ICON's NetCDF lookup for the given particle: grids x1 (p),
    x2 (T, equidistant, ndt), x3 (q_w), x4 (q_i), dx*/odx*, ltable[i, j, k, l] = Fortran
    ltable(i+1, j+1, k+1, l+1), host float64 in Fortran operation order."""
    from netCDF4 import Dataset

    with Dataset(path, "r") as f:
        # nf90_get_var reads the stored values. ICON applies its own fill and unit rules.
        f.set_auto_maskandscale(False)
        gp = PARTICLES["graupel"] if particle is None else particle
        if particle is not None:
            # Required by the driver reader. A different name only prints in ICON.
            f.getncattr("hydrometeorType")
        for att in ("a_geo", "b_geo", "a_vel", "b_vel"):
            if abs(float(f.getncattr(att)) - gp[att]) > DMIN_ATTR_TOL:
                raise DminGeometryMismatch(f"{path}: {att} differs from the particle geometry")
        v = f.variables
        x1, tvec, x3, x4 = (np.asarray(v[k][:], dtype=np.float64) for k in ("p", "T", "qw", "qi"))
        # file dims (nqi, nqw, ntemp, npres), C order = Fortran (npres, ntemp, nqw, nqi)
        variable = v["Dmin_wetgrowth_table"]
        dmin = np.asarray(variable[:], dtype=np.float64).transpose(3, 2, 1, 0)
        fill = float(variable.getncattr("_FillValue"))
    dmin = np.where(np.abs(dmin - fill) < _DMIN_FILL_TOL, _DMIN_FILL, dmin)
    x1 = x1 * _DMIN_HPA
    tvec = tvec + _T3
    x3 = x3 * _DMIN_G
    x4 = x4 * _DMIN_G
    dmin = dmin * _DMIN_MM
    return resample_dmin_wetgrowth(x1, tvec, x3, x4, dmin, ndt)


def resample_dmin_wetgrowth(x1, tvec, x3, x4, dmin, ndt: int = _DMIN_NDT) -> dict:
    """Apply ICON's equidistant-temperature resampling to an SI wet-growth table."""
    min_t, max_t, nt = float(tvec[0]), float(tvec[-1]), tvec.size
    dx1 = float(x1[1] - x1[0])
    dx2 = (max_t - min_t) / (ndt - 1.0)
    dx3 = float(x3[1] - x3[0])
    dx4 = float(x4[1] - x4[0])
    x2 = np.array([min_t + (j - 1) * dx2 for j in range(1, ndt + 1)])
    lt = np.empty((x1.size, ndt, x3.size, x4.size))
    for j in range(ndt):
        ju = 0                                   # ju = 1 unless an interval brackets x2(j)
        for ii in range(nt - 1):
            if tvec[ii] <= x2[j] <= tvec[ii + 1]:
                ju = ii
                break
        jo = ju + 1
        lt[:, j, :, :] = (dmin[:, ju, :, :] + (dmin[:, jo, :, :] - dmin[:, ju, :, :])
                          / (tvec[jo] - tvec[ju]) * (x2[j] - tvec[ju]))
    return dict(n=np.array([x1.size, ndt, x3.size, x4.size], np.int64), x1=x1, x2=x2, x3=x3, x4=x4,
                dx1=dx1, dx2=dx2, dx3=dx3, dx4=dx4, odx1=1.0 / dx1, odx2=1.0 / dx2,
                odx3=1.0 / dx3, odx4=1.0 / dx4, ltable=lt)


def _scheme_tables(particles, cfg, ccn, cloud_type, *, pc):
    """The S2 coefficient and lookup groups shared by both host entry points."""
    nm = {f"{sp}_nm{i}": (particles[sp]["nu"] + i) / particles[sp]["mu"]
          for sp, count in (("rain", 3), ("graupel", 2)) for i in range(1, count + 1)}
    gammas = {f"{k[:-4]}_ltable{k[-1]}": incgfct_lower_lookupcreate(v) for k, v in nm.items()}
    sticking = {sp: init_estick_ltab_equi(cfg[key]) for sp, key in
                (("ice", "iice_stick"), ("snow", "isnow_stick"), ("parti", "iparti_stick"))}
    coeffs = {
        **{f"{sp}_{f}": p[f] for sp, p in particles.items() for f in PARTICLE_FIELDS},
        **{f"{sp}_coeffs_{f}": pc[sp][f] for sp in particles for f in PCOEFF_FIELDS},
        **{f"{name}_{f}": v for name, a, b, t in COLL_PAIRS
           for f, v in _collection(particles[a], particles[b], t).items()},
        **{f"ccn_{k}": v for k, v in ccn.items()},
        "rain_gfak": 1.0,  # mu_Dm_rain_typ = 1 (PARAMETER)
        **{k: nm[k] for k in ("rain_nm1", "rain_nm2", "rain_nm3")},
        "rain_g1": float(gammas["rain_ltable1"]["igf"][-1]),
        "rain_g2": float(gammas["rain_ltable2"]["igf"][-1]),
        **{k: nm[k] for k in ("graupel_nm1", "graupel_nm2")},
        "graupel_g1": float(gammas["graupel_ltable1"]["igf"][-1]),
        "graupel_g2": float(gammas["graupel_ltable2"]["igf"][-1]),
        **{f"cfg_{k}": cfg[k] for k in _CFG_REAL_READ},
    }
    ints = {
        "ice_typ": cloud_type // 1000, "nuc_i_typ": (cloud_type // 100) % 10,
        "nuc_c_typ": (cloud_type // 10) % 10, "auto_typ": cloud_type % 10,
        "rain_coeffs_cmu5": pc["rain"]["cmu5"],
        **{f"{t}_{k}": n for t in gammas for k, n in (("n", NLOOKUP), ("nhr", NLOOKUPHR_DUMMY))},
        "estick_ice_iflag": cfg["iice_stick"], "estick_snow_iflag": cfg["isnow_stick"],
        "estick_parti_iflag": cfg["iparti_stick"],
    }
    return coeffs, ints, gammas, sticking


# --- assembled at import ---
_PC = _particle_coeffs()
COEFFICIENTS, INTS, GAMMA_TABLES, ESTICK_TABLES = _scheme_tables(PARTICLES, _CFG, _CCN, CLOUD_TYPE, pc=_PC)
PHILLIPS = phillips_tables()
DMIN_WG_GRAUPEL = dmin_wetgrowth_table()
