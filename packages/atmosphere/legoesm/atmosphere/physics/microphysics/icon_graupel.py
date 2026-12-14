"""ICON NWP one-moment graupel microphysics -- hard-form ForTress port.

Oracle: ICON ``release-2026.10-public`` (commit 7de853356c)
``src/physics_granules/microphys_1mom/gscp_graupel.f90`` (``graupel``, as
called through ``microphysics_1mom_schemes.f90::graupel_run``), its
coefficients ``gscp_data.f90::gscp_set_coefficients`` (``igscp = 2`` only),
the saturation-pressure coefficients ``mo_granules_phys.f90::
init_satpres_coeffs`` and the latent heats of ``mo_thdyn_functions.f90``.
Compiled oracle, fixtures and the translation-rule table:
``.physics-validator/icon_oracle/graupel_1mom/`` (``port/RULES.md``).

This is the HARD form: every IF of the Fortran is a ``jnp.where`` on the same
condition, every MIN/MAX keeps gfortran 8's operand order and NaN rule, every
expression keeps the Fortran evaluation order.  It is jit-able, ``vmap``-ped
over columns and ``lax.scan``-ned over levels (top to bottom, the order the
Fortran k-loop runs; sedimentation couples level k to k-1 through the carried
fluxes and fall speeds, and reads the not-yet-updated k+1 input).  No
smoothing yet: the differentiable form (CLAUDE.md RULE 5) is a later stage, so
``differentiable`` is False in the contract.

Bitwise status (x64; measured on the banked fixtures, see ``port/RULES.md``):

* with glibc ``exp`` injected through the ``_exp`` hook and
  ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``
  the port is compared bitwise with the oracle (test
  ``test_icon_graupel_oracle_bitwise``);
* KNOWN DIFFERENCE on the default path: XLA's CPU ``exp`` is not glibc's (1
  ulp on ~14 % of arguments), XLA contracts ``a*b+c`` into FMA unless the ISA
  is capped, and XLA's algebraic simplifier reassociates nested quotients
  (``A/(B/C) -> (A*C)/B``, e.g. ``zqrk/zdtdh``), so the default path differs
  from the oracle at round-off level (amplified by the scheme's thresholds);
  the measured per-fixture gap is banked in ``port/default_path_gap.json``;
* KNOWN DIFFERENCE on every XLA CPU path: XLA executes with flush-to-zero and
  denormals-are-zero (no flag disables it; ``port/xla_denormal_probe.py``), so
  subnormal inputs and intermediates become 0 where the oracle keeps them.
  The 13 synthetic fixtures contain no subnormals and are bitwise; the real
  ICON input (``icon_input_graupel_2``) differs only in cells holding
  subnormal mixing ratios (absolute differences below 1e-300 in the state,
  see ``port/RULES.md`` R16).

Conventions of the port (votes in ``port/RULES.md``):

* arrays are ``[ncol, nlev]`` with level 0 = model top (ICON's ``k = 1``);
  ``iv_start``/``k_start`` are 0-based, ``iv_end`` exclusive (Python slices);
* the call mirrors ``graupel_run``: every INOUT/OUT array is an input and the
  updated set is returned; cells outside the computed range (and the
  ``ddt_tend_*`` arrays when not diagnosed) come back unchanged;
* ``idbg`` (log messages only) is not ported;
* coefficients are host-side Python floats (:func:`icon_graupel_coefficients`)
  passed to the kernel as a traced pytree; non-exact constants must stay
  traced, because XLA rewrites ``x / literal`` into ``x * (1/literal)``.

References: Doms et al. (2011), COSMO documentation part II; Seifert and
Beheng (2001); Field et al. (2005); Forbes and Ahlgrimm (2014).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON NWP one-moment graupel scheme (gscp_graupel, release-2026.10): "
        "nucleation, autoconversion/accretion (SB2001), riming, aggregation, "
        "deposition/sublimation, melting, freezing, rain evaporation and "
        "implicit sedimentation of rain, snow, graupel and cloud ice."
    ),
    "inputs": {
        "dz": "m", "t": "K", "p": "Pa", "rho": "kg/m^3",
        "qv/qc/qi/qr/qs/qg": "kg/kg (specific)", "qnc/qnc3d": "1/kg",
        "zninc": "1/m^3", "zdt": "s",
    },
    "outputs": {
        "t": "K", "qv/qc/qi/qr/qs/qg": "kg/kg (updated state)",
        "prr_gsp/prs_gsp/pri_gsp/prg_gsp": "kg/m^2/s (surface, + down)",
        "qrsflux": "kg/m^2/s", "ddt_tend_t": "K/s", "ddt_tend_q*": "1/s",
    },
    "sign_convention": (
        "Level 0 = model top, last level = surface. Latent heating "
        "dT = dt/c * (Lv*(dqc+dqr) + Ls*(dqi+dqs+dqg)) with c = cv or cp "
        "(l_cv): condensation/deposition warm. Precipitation fluxes positive "
        "downward. The final MAX(0, .) clips on every species are the "
        "oracle's and are not compensated, so water is not exactly conserved."
    ),
    "conserves": ["none"],
    "differentiable": False,
    "reference": (
        "ICON release-2026.10-public 7de853356c gscp_graupel.f90, "
        "gscp_data.f90; Doms et al. (2011) COSMO docs part II"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_graupel.py -- bitwise vs "
        "the compiled oracle (gfortran -O0) on the 13 banked synthetic fixture "
        "variants with glibc exp injected and the XLA ISA capped at SSE4_2."
    ),
}

__param_spec__ = {
    "IconGraupelConfig": {
        "scheme_key": "atm.micro.IconGraupelConfig",
        "excluded": {
            "tune_zceff_min": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_v0snow": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_zcsg": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_zvz0i": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_mu_rain": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_icesedi_exp": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_rain_n0_factor": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_granules_phys.f90, mo_physical_constants.f90,
# mo_thdyn_functions.f90).  rv, cpd and tmelt are identical to legoesm.constants;
# rd, alv and als differ from legoesm's values, so ICON's are kept here. ---
_RV = constants.R_v                 # ICON rv
_CPD = constants.c_pd               # ICON cpd
_TMELT = constants.T_freeze         # ICON tmelt
_ICON_RD = 287.04                   # ICON rd
_ICON_ALV = 2.5008e6                # ICON alv
_ICON_ALS = 2.8345e6                # ICON als
_ICON_RCPL = 3.1733                 # rcpl = cp_d/cp_l - 1 (clw = (rcpl+1)*cpd)
_ICON_CP_V = 1850.0                 # mo_thdyn_functions cp_v
_ICON_CI = 2108.0                   # mo_thdyn_functions ci
_ICON_PI = 3.14159265358979323846264338327950288   # iconmath mo_math_constants pi
_C1ES = 610.78                      # init_satpres_coeffs c1es
# (c3les, c3ies, c4les, c4ies) per itype_satpres (1 = DWD/COSMO, 2 = IFS)
_SATPRES = {1: (17.269, 21.875, 35.86, 7.66), 2: (17.502, 22.587, 32.19, -0.7)}

# --- gscp_data.f90 PARAMETERs used by graupel / gscp_set_coefficients ---
_ZKCAU, _ZKCAC, _ZCNUE, _ZXSTAR = 9.44e9, 5.25, 2.0, 2.6e-10
_ZKPHI1, _ZKPHI2, _ZKPHI3 = 600.0, 0.68, 5.0e-5
_ZHW, _ZECS, _ZAMS_GR, _ZBMS, _ZV1S, _ZAMI = 2.270603, 0.9, 0.069, 2.0, 0.5, 130.0
_ZN0S0, _ZN0S2 = 8.0e5, -0.107
_ZN0S1 = 13.5 * 5.65e5              # folded PARAMETER zn0s1
_ZCICRI, _ZCRCRI = 1.72, 1.24e-3
_ZCRFRZ1, _ZCRFRZ2 = 9.95e-5, 0.66
_ZRHO0, _ZRHOW, _ZDV, _ZLHEAT, _ZETA = 1.225, 1.0e3, 2.22e-5, 2.40e-2, 1.75e-5
_ZCIAU = 1.0e-3
_ZTHET, _ZTHN, _ZTRFRZ, _ZTMIX = 248.15, 236.15, 271.15, 250.15
_ZNIMAX_THOM, _ZMI0, _ZMIMAX, _ZMSMIN, _ZBVI = 250.0e3, 1.0e-12, 1.0e-9, 3.0e-9, 0.16
_V_SEDI_RAIN_MIN, _V_SEDI_SNOW_MIN, _V_SEDI_GRAUPEL_MIN = 0.7, 0.1, 0.4
_ZQMIN, _ZEPS = 1.0e-15, 1.0e-15
_DIST_CLDTOP_REF, _REDUCE_DEP_REF = 500.0, 0.1
_ZCEFF_FAC, _TMIN_ICEAUTOCONV = 3.5e-3, 188.15
_X7O8, _X13O8, _X27O16, _X1O2, _X3O4, _X7O4 = 7.0 / 8.0, 13.0 / 8.0, 27.0 / 16.0, 0.5, 0.75, 7.0 / 4.0
_MMA = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285,
        0.312550, 0.000204, 0.003199, 0.000000, -0.015952)
_MMB = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141,
        0.060366, 0.000079, 0.000594, 0.000000, -0.003577)
# --- gscp_set_coefficients literals ---
_GSC_ZCONST_DEN, _GSC_CCSDEP, _GSC_CCDVTP, _GSC_CCDVTP_EXP, _GSC_P0 = 20.0, 0.26, 2.22e-5, -1.94, 101325.0
_GSC_ZN0R, _GSC_ZN0R_EXP, _GSC_ZN0R_BASE, _GSC_VT_R = 8.0e6, 3.2, 0.01, 130.0
_GSC_BEV_MU, _GSC_BEV_DEN, _GSC_GAMMA_VZ_OFF, _GSC_V0SNOW_GR = 5.5, 8.0, 4.5, 20.0
_GSC_CCSDEP_GAM_OFF = 5.0           # ccsdep: GAMMA((zv1s+5)/2)
_GSC_LOG_BASE = 10.0                # graupel zlog_10 = LOG(10.0)
# --- gscp_graupel.f90 local PARAMETERs and literals ---
_ZCRIM_G, _ZRIMEXP_G, _ZCAGG_G, _ZASMEL = 4.43, 0.94878, 2.46, 2.95e3
_ZEXPSEDG, _ZVZ0G, _ZTCRIT = 0.217, 12.24, 3339.5
_COOPER_A, _COOPER_B = 5.0, 0.304             # fxna_cooper (Cooper 1986)
_ZCSDEP0, _ZCIDEP0, _ZCSLAM0 = 3.367e-2, 1.3e-5, 1.0e10
_N0S_TC_MAX, _N0S_TC_MIN, _N0S_NNR, _N0S_FAC = 0.0, -40.0, 3.0, 13.50
_N0S_LO_FAC, _N0S_HI_FAC, _N0S_MAX, _N0S_MIN = 0.5, 1.0e2, 1.0e9, 1.0e6
_DVTP_EXP, _QV_NUC_MIN, _QC_SB_MIN, _TAU_MAX, _TAU_MIN = 1.94, 8.0e-6, 1.0e-6, 0.9, 1.0e-30
_QR_FRZ_FAC, _T_HETNUC, _CSLAM_MAX, _STICK_EXP, _DEP_EXP = 0.1, 267.15, 1.0e15, 0.09, 0.33
_SDAU_FAC, _SDAU_EXP, _QS_DEP_MIN, _SNOW_LN_EXP, _GRAUPEL_LN_EXP = 1.5, 0.66, 1.0e-7, 0.8, 0.6
_SGDEP_A, _SGDEP_B, _SGDEP_C, _SGDEP_D = 0.398561, 0.00152398, 2554.99, 2.6531e-7
_SSMELT_A, _SSMELT_B, _SGMELT_A, _SGMELT_B = 79.6863, 0.612654e-3, 12.31698, 7.39441e-05
_SSDEPW_A, _SSDEPW_B, _SGDEPW_A, _SGDEPW_B = 31282.3, 0.241897, 0.153907, 7.86703e-07
_SSDEPE_A, _SSDEPE_B, _SGDEPE_A, _SGDEPE_B = 0.28003, 0.146293e-6, 0.0418521, 4.7524e-8
_EVAP_A, _EVAP_B, _EVAP_C, _N0FAC_Q = 0.61, 0.0163, 1.111e-4, 3.0e2

# glibc libm: gfortran calls it for the runtime EXP/LOG/GAMMA/** of
# gscp_set_coefficients; its compile-time (MPFR) folds coincide with glibc for
# the arguments used (measured, port/RULES.md R12).
_LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
for _f in ("exp", "log", "pow", "tgamma"):
    getattr(_LIBM, _f).restype = ctypes.c_double
    getattr(_LIBM, _f).argtypes = [ctypes.c_double] * (2 if _f == "pow" else 1)


class IconGraupelConfig(NamedTuple):
    """ICON tuning-namelist inputs of ``microphysics_1mom_init`` (igscp = 2).
    Defaults = ICON 2026.10 namelist defaults (mo_nwp_tuning_nml.f90,
    mo_nwp_phy_nml.f90)."""
    tune_zceff_min: float = 0.01       # minimum ice sticking efficiency [1]
    tune_v0snow: float = -1.0          # snow fall-speed factor; <= 0 -> graupel default
    tune_zcsg: float = 0.5             # cloud-graupel riming efficiency [1]
    tune_zvz0i: float = 1.25           # cloud-ice fall-speed factor [m/s]
    tune_mu_rain: float = 0.0          # rain DSD shape parameter [1]
    tune_icesedi_exp: float = 0.30     # density-correction exponent, ice sedimentation [1]
    tune_rain_n0_factor: float = 1.0   # rain N0 factor [1]
    lvariable_rain_n0: bool = False    # qr-dependent rain N0
    itype_satpres: int = 1             # 1 = DWD/COSMO, 2 = IFS Tetens coefficients


class IconGraupelFields(NamedTuple):
    """The arrays of ``graupel_run`` ([ncol, nlev], level 0 = top; ``qnc`` and
    the ``pr*_gsp`` are [ncol]).  INTENT(IN): dz, p, rho, qnc3d."""
    dz: jax.Array
    t: jax.Array
    p: jax.Array
    rho: jax.Array
    qv: jax.Array
    qc: jax.Array
    qi: jax.Array
    qr: jax.Array
    qs: jax.Array
    qg: jax.Array
    qnc: jax.Array
    qnc3d: jax.Array
    zninc: jax.Array
    prr_gsp: jax.Array
    prs_gsp: jax.Array
    pri_gsp: jax.Array
    prg_gsp: jax.Array
    qrsflux: jax.Array
    ddt_tend_t: jax.Array
    ddt_tend_qv: jax.Array
    ddt_tend_qc: jax.Array
    ddt_tend_qi: jax.Array
    ddt_tend_qr: jax.Array
    ddt_tend_qs: jax.Array


def icon_graupel_coefficients(config: IconGraupelConfig) -> dict[str, float]:
    """``init_satpres_coeffs`` + ``gscp_set_coefficients(igscp=2)`` + the
    per-call constants of ``graupel`` that depend only on them, as Python
    floats in the Fortran operation order (runtime EXP/GAMMA/** via glibc)."""
    if config.itype_satpres not in _SATPRES:
        raise ValueError(f"Unknown itype_satpres {config.itype_satpres!r} for the ICON graupel "
                         "scheme: ICON allows 1 (DWD) or 2 (IFS)")
    exp, log, pw, gam = _LIBM.exp, _LIBM.log, _LIBM.pow, _LIBM.tgamma
    c3les, c3ies, c4les, c4ies = _SATPRES[config.itype_satpres]
    mu = float(config.tune_mu_rain)
    v0snow = _GSC_V0SNOW_GR if config.tune_v0snow <= 0.0 else float(config.tune_v0snow)
    zams = _ZAMS_GR
    ccsvxp = -(_ZV1S / (_ZBMS + 1.0) + 1.0)
    ccsvel = zams * v0snow * gam(_ZBMS + _ZV1S + 1.0) * pw(zams * gam(_ZBMS + 1.0), ccsvxp)
    ccslxp = 1.0 / (_ZBMS + 1.0)
    zn0r = _GSC_ZN0R * exp(_GSC_ZN0R_EXP * mu) * pw(_GSC_ZN0R_BASE, -mu)
    if not config.lvariable_rain_n0:
        zn0r = zn0r * config.tune_rain_n0_factor
    zar = _ICON_PI * _ZRHOW / 6.0 * zn0r * gam(mu + 4.0)
    zcevxp = (mu + 2.0) / (mu + 4.0)
    zbevxp = (2.0 * mu + _GSC_BEV_MU) / (2.0 * mu + _GSC_BEV_DEN) - zcevxp
    zvzxp = 0.5 / (mu + 4.0)
    zcnue1 = _ZCNUE + 1.0
    cvd = _CPD - _ICON_RD
    clw = (_ICON_RCPL + 1.0) * _CPD
    c = dict(
        ccsrim=0.25 * _ICON_PI * _ZECS * v0snow * gam(_ZV1S + 3.0),
        ccsagg=0.25 * _ICON_PI * v0snow * gam(_ZV1S + 3.0),
        ccsdep=_GSC_CCSDEP * gam((_ZV1S + _GSC_CCSDEP_GAM_OFF) / 2.0) * math.sqrt(1.0 / _ZETA),
        ccsvel=ccsvel, ccsvxp=ccsvxp + 1.0, ccslam=zams * gam(_ZBMS + 1.0),
        ccslxp=ccslxp, ccswxp=_ZV1S * ccslxp, ccsaxp=-(_ZV1S + 3.0), ccsdxp=-(_ZV1S + 1.0) / 2.0,
        ccshi1=_ICON_ALS * _ICON_ALS / (_ZLHEAT * _RV),
        ccdvtp=_GSC_CCDVTP * pw(_TMELT, _GSC_CCDVTP_EXP) * _GSC_P0,
        ccidep=4.0 * pw(_ZAMI, -(1.0 / 3.0)),
        zconst=_ZKCAU / (_GSC_ZCONST_DEN * _ZXSTAR) * (_ZCNUE + 2.0) * (_ZCNUE + 4.0) / (zcnue1 * zcnue1),
        zcev0=2.0 * _ICON_PI * _ZDV / _ZHW * zn0r * pw(zar, -zcevxp) * gam(mu + 2.0),
        zbev0=(_GSC_CCSDEP * math.sqrt(_ZRHO0 * _GSC_VT_R / _ZETA) * pw(zar, -zbevxp)
               * gam((2.0 * mu + _GSC_BEV_MU) / 2.0) / gam(mu + 2.0)),
        zcevxp=zcevxp, zbevxp=zbevxp, zvzxp=zvzxp,
        zvz0r0=_GSC_VT_R * gam(mu + _GSC_GAMMA_VZ_OFF) / gam(mu + 4.0) * pw(zar, -zvzxp),
        zn0r=zn0r, zar=zar, zceff_min=float(config.tune_zceff_min), v0snow=v0snow,
        zcsg=float(config.tune_zcsg), zvz0i=float(config.tune_zvz0i),
        icesedi_exp=float(config.tune_icesedi_exp), rain_n0_factor=float(config.tune_rain_n0_factor),
        mu_rain=mu, ageo_snow=zams,
        c1es=_C1ES, c3les=c3les, c3ies=c3ies, c4les=c4les, c4ies=c4ies,
    )
    ln05 = log(0.5)
    c.update(
        zbsdep=c["ccsdep"] * math.sqrt(v0snow),
        ccswxp_ln1o2=exp(c["ccswxp"] * ln05), zvzxp_ln1o2=exp(zvzxp * ln05),
        zbvi_ln1o2=exp(_ZBVI * ln05), zexpsedg_ln1o2=exp(_ZEXPSEDG * ln05),
        znimax=_ZNIMAX_THOM, znimix=_COOPER_A * exp(_COOPER_B * (_TMELT - _ZTMIX)),
        zpvsw0=_C1ES * exp(c3les * (_TMELT - _TMELT) / (_TMELT - c4les)),
        zlog_10=log(_GSC_LOG_BASE), cvdr=1.0 / cvd, cpdr=1.0 / _CPD,
        cpv_m_cl=_ICON_CP_V - clw, cpv_m_ci=_ICON_CP_V - _ICON_CI,
    )
    c.update(_fixed_constants())
    return c


def _fixed_constants() -> dict[str, float]:
    """Scheme constants the kernel reads (passed traced; see module docstring)."""
    f = dict(
        t0=_TMELT, r_v=_RV, alv=_ICON_ALV, als=_ICON_ALS, zqmin=_ZQMIN, zeps=_ZEPS,
        zrho0=_ZRHO0, x1o2=_X1O2, x7o8=_X7O8, x7o4=_X7O4, x27o16=_X27O16, x13o8=_X13O8,
        x3o4=_X3O4, zams=_ZAMS_GR, zn0s0=_ZN0S0, zn0s1=_ZN0S1, zn0s2=_ZN0S2, zbvi=_ZBVI,
        zvz0g=_ZVZ0G, zexpsedg=_ZEXPSEDG, zcrim_g=_ZCRIM_G, zrimexp_g=_ZRIMEXP_G,
        zcagg_g=_ZCAGG_G, zasmel=_ZASMEL, ztcrit=_ZTCRIT, zthet=_ZTHET, zthn=_ZTHN,
        ztrfrz=_ZTRFRZ, zmi0=_ZMI0, zmimax=_ZMIMAX, zmsmin=_ZMSMIN, zkphi1=_ZKPHI1,
        zkphi2=_ZKPHI2, zkphi3=_ZKPHI3, zkcac=_ZKCAC, zcrfrz1=_ZCRFRZ1, zcrfrz2=_ZCRFRZ2,
        zciau=_ZCIAU, zcicri=_ZCICRI, zcrcri=_ZCRCRI, zceff_fac=_ZCEFF_FAC,
        tmin_iceautoconv=_TMIN_ICEAUTOCONV, dist_cldtop_ref=_DIST_CLDTOP_REF,
        reduce_dep_ref=_REDUCE_DEP_REF, v_sedi_rain_min=_V_SEDI_RAIN_MIN,
        v_sedi_snow_min=_V_SEDI_SNOW_MIN, v_sedi_graupel_min=_V_SEDI_GRAUPEL_MIN,
        cooper_a=_COOPER_A, cooper_b=_COOPER_B, zcsdep0=_ZCSDEP0, zcidep0=_ZCIDEP0,
        zcslam0=_ZCSLAM0, n0s_tc_max=_N0S_TC_MAX, n0s_tc_min=_N0S_TC_MIN, n0s_nnr=_N0S_NNR,
        n0s_fac=_N0S_FAC, n0s_lo_fac=_N0S_LO_FAC, n0s_hi_fac=_N0S_HI_FAC, n0s_max=_N0S_MAX,
        n0s_min=_N0S_MIN, dvtp_exp=_DVTP_EXP, qv_nuc_min=_QV_NUC_MIN, qc_sb_min=_QC_SB_MIN,
        tau_max=_TAU_MAX, tau_min=_TAU_MIN, qr_frz_fac=_QR_FRZ_FAC, t_hetnuc=_T_HETNUC,
        cslam_max=_CSLAM_MAX, stick_exp=_STICK_EXP, dep_exp=_DEP_EXP, sdau_fac=_SDAU_FAC,
        sdau_exp=_SDAU_EXP, qs_dep_min=_QS_DEP_MIN, snow_ln_exp=_SNOW_LN_EXP,
        graupel_ln_exp=_GRAUPEL_LN_EXP, sgdep_a=_SGDEP_A, sgdep_b=_SGDEP_B, sgdep_c=_SGDEP_C,
        sgdep_d=_SGDEP_D, ssmelt_a=_SSMELT_A, ssmelt_b=_SSMELT_B, sgmelt_a=_SGMELT_A,
        sgmelt_b=_SGMELT_B, ssdepw_a=_SSDEPW_A, ssdepw_b=_SSDEPW_B, sgdepw_a=_SGDEPW_A,
        sgdepw_b=_SGDEPW_B, ssdepe_a=_SSDEPE_A, ssdepe_b=_SSDEPE_B, sgdepe_a=_SGDEPE_A,
        sgdepe_b=_SGDEPE_B, evap_a=_EVAP_A, evap_b=_EVAP_B, evap_c=_EVAP_C, n0fac_q=_N0FAC_Q,
    )
    f.update({f"mma{i + 1}": v for i, v in enumerate(_MMA)})
    f.update({f"mmb{i + 1}": v for i, v in enumerate(_MMB)})
    return f


# --- elementwise primitives (port/RULES.md R1-R5) ---
_exp = jnp.exp   # hook: the oracle test swaps in glibc exp (XLA's exp is not glibc's)
_log = jnp.log


def _fmax(a, *rest):
    """gfortran 8 MAX(a, b, ...): m = a; for each b: IF (b > m .OR. isnan(m)) m = b."""
    m = a
    for b in rest:
        m = jnp.where((b > m) | jnp.isnan(m), b, m)
    return m


def _fmin(a, *rest):
    """gfortran 8 MIN(a, b, ...): m = a; for each b: IF (b < m .OR. isnan(m)) m = b."""
    m = a
    for b in rest:
        m = jnp.where((b < m) | jnp.isnan(m), b, m)
    return m


def _powi3(x):
    """x**3 at -O0 = libgcc __powidf2(x, 3) = x * (x*x)."""
    return x * (x * x)


def _powi4(x):
    """x**4 at -O0 = libgcc __powidf2(x, 4) = (x*x) * (x*x)."""
    x2 = x * x
    return x2 * x2


def _poly_n0s(m, ztc, nnr):
    """gscp_graupel.f90:769-775 Field et al. (2005) moment polynomial, Fortran order."""
    return (m[0] + m[1] * ztc + m[2] * nnr + m[3] * ztc * nnr + m[4] * (ztc * ztc)
            + m[5] * (nnr * nnr) + m[6] * (ztc * ztc) * nnr + m[7] * ztc * (nnr * nnr)
            + m[8] * _powi3(ztc) + m[9] * _powi3(nnr))


def _level(c, opts, carry, x):
    """One ICON k-iteration (gscp_graupel.f90:676-1455) for one column."""
    t0, zqmin, zdt, zdtr = c["t0"], c["zqmin"], c["zdt"], c["zdtr"]
    w = jnp.where
    first, last = x["first"], x["last"]
    qrg, qsg, qgg, qvg, qcg, qig = x["qr"], x["qs"], x["qg"], x["qv"], x["qc"], x["qi"]
    tg, ppg, rhog = x["t"], x["p"], x["rho"]
    zero = jnp.zeros_like(tg)

    # latent heats (:632-639) and rain N0 (:641-648)
    if opts["lvariable_lh"]:
        zlhv = c["alv"] + c["cpv_m_cl"] * (tg - t0) - c["r_v"] * tg
        zlhs = c["als"] + c["cpv_m_ci"] * (tg - t0) - c["r_v"] * tg
    else:
        zlhv, zlhs = c["alv"], c["als"]
    if opts["lvariable_rain_n0"]:
        q3 = c["n0fac_q"] * qrg
        log_n0fac = _log(_fmin(1.0, _fmax(c["rain_n0_factor"], q3 * q3)))
        zcev = c["zcev0"] * _exp(log_n0fac * (1.0 - c["zcevxp"]))
        zbev = c["zbev0"] * _exp(-log_n0fac * c["zbevxp"])
        zvz0r = c["zvz0r0"] * _exp(-log_n0fac * c["zvzxp"])
    else:
        zcev, zbev, zvz0r = c["zcev0"], c["zbev0"], c["zvz0r0"]

    # 2.1 (:698-734)
    z1orhog = 1.0 / rhog
    hlp = _log(c["zrho0"] * z1orhog)
    zrho1o2 = _exp(hlp * c["x1o2"])
    zrhofac_qi = _exp(hlp * c["icesedi_exp"])
    zqrk, zqsk, zqgk, zqik = qrg * rhog, qsg * rhog, qgg * rhog, qig * rhog
    llqr, llqs, llqg, llqi = zqrk > zqmin, zqsk > zqmin, zqgk > zqmin, zqik > zqmin
    zdtdh = 0.5 * zdt / x["dz"]
    zzar = zqrk / zdtdh + carry["zprvr"] + carry["zpkr"]
    zzas = zqsk / zdtdh + carry["zprvs"] + carry["zpks"]
    zzag = zqgk / zdtdh + carry["zprvg"] + carry["zpkg"]
    zzai = zqik / zdtdh + carry["zprvi"] + carry["zpki"]

    # qs_prepare, isnow_n0temp = 2 (:753-802); llqs here is the pre-sedimentation flag
    ztc = _fmax(_fmin(tg - t0, c["n0s_tc_max"]), c["n0s_tc_min"])
    nnr = c["n0s_nnr"]
    alf = _exp(_poly_n0s([c[f"mma{i}"] for i in range(1, 11)], ztc, nnr) * c["zlog_10"])
    bet = _poly_n0s([c[f"mmb{i}"] for i in range(1, 11)], ztc, nnr)
    m2s = qsg * rhog / c["zams"]
    m3s = alf * _exp(bet * _log(m2s))
    hlp = c["zn0s1"] * _exp(c["zn0s2"] * ztc)
    zn0s = c["n0s_fac"] * m2s * _powi3(m2s / m3s)
    zn0s = _fmax(zn0s, c["n0s_lo_fac"] * hlp)
    zn0s = _fmin(zn0s, c["n0s_hi_fac"] * hlp)
    zn0s = _fmin(zn0s, c["n0s_max"])
    zn0s = _fmax(zn0s, c["n0s_min"])
    zn0s = w(llqs, zn0s, c["zn0s0"])
    zcrim = w(llqs, c["ccsrim"] * zn0s, zero)
    zcagg = w(llqs, c["ccsagg"] * zn0s, zero)
    zbsdep = w(llqs, c["zbsdep"], zero)
    zvz0s = w(llqs, c["ccsvel"] * _exp(c["ccsvxp"] * _log(zn0s)), zero)
    zlnqsk = zvz0s * _exp(c["ccswxp"] * _log(zqsk)) * zrho1o2
    zlnqsk = w(last, _fmax(zlnqsk, c["v_sedi_snow_min"]), zlnqsk)
    zpks = w(llqs, zqsk * zlnqsk, zero)
    zvzs = w(llqs & (carry["zvzs"] == 0.0), zlnqsk * c["ccswxp_ln1o2"], carry["zvzs"])

    # qr_sedi, qg_sedi, qi_sedi (:810-851)
    zlnqrk = zvz0r * _exp(c["zvzxp"] * _log(zqrk)) * zrho1o2
    zlnqrk = w(last, _fmax(zlnqrk, c["v_sedi_rain_min"]), zlnqrk)
    zpkr = w(llqr, zqrk * zlnqrk, zero)
    zvzr = w(llqr & (carry["zvzr"] == 0.0), zlnqrk * c["zvzxp_ln1o2"], carry["zvzr"])
    zlnqgk = c["zvz0g"] * _exp(c["zexpsedg"] * _log(zqgk)) * zrho1o2
    zlnqgk = w(last, _fmax(zlnqgk, c["v_sedi_graupel_min"]), zlnqgk)
    zpkg = w(llqg, zqgk * zlnqgk, zero)
    zvzg = w(llqg & (carry["zvzg"] == 0.0), zlnqgk * c["zexpsedg_ln1o2"], carry["zvzg"])
    zlnqik = c["zvz0i"] * _exp(c["zbvi"] * _log(zqik)) * zrhofac_qi
    zpki = w(llqi, zqik * zlnqik, zero)
    zvzi = w(llqi & (carry["zvzi"] == 0.0), zlnqik * c["zbvi_ln1o2"], carry["zvzi"])
    zvzr = w(last, _fmax(zvzr, c["v_sedi_rain_min"]), zvzr)
    zvzs = w(last, _fmax(zvzs, c["v_sedi_snow_min"]), zvzs)
    zvzg = w(last, _fmax(zvzg, c["v_sedi_graupel_min"]), zvzg)

    # 2.3 (:857-925)
    zpkr = _fmin(zpkr, zzar)
    zpks = _fmin(zpks, zzas)
    zpkg = _fmin(zpkg, _fmax(0.0, zzag))
    zpki = _fmin(zpki, zzai)
    zzar = zdtdh * (zzar - zpkr)
    zzas = zdtdh * (zzas - zpks)
    zzag = zdtdh * (zzag - zpkg)
    zzai = zdtdh * (zzai - zpki)
    zimr = 1.0 / (1.0 + zvzr * zdtdh)
    zims = 1.0 / (1.0 + zvzs * zdtdh)
    zimg = 1.0 / (1.0 + zvzg * zdtdh)
    zimi = 1.0 / (1.0 + zvzi * zdtdh)
    zqrk, zqsk, zqgk, zqik = zzar * zimr, zzas * zims, zzag * zimg, zzai * zimi
    zqvsi = (c["c1es"] * _exp(c["c3ies"] * (tg - t0) / (tg - c["c4ies"]))) / (rhog * c["r_v"] * tg)
    llqr, llqs, llqg = zqrk > zqmin, zqsk > zqmin, zqgk > zqmin
    llqc, llqi = qcg > zqmin, qig > zqmin
    icg = (qig + qcg) > zqmin

    # 2.4-2.6 (:931-971)
    lnqrk = _log(zqrk)
    zsrmax = w(llqr, zzar / rhog * zdtr, zero)
    zeln7o8qrk = w(llqr & icg, _exp(c["x7o8"] * lnqrk), zero)
    zeln7o4qrk = w(llqr & (tg < c["ztrfrz"]), _exp(c["x7o4"] * lnqrk), zero)
    zeln13o8qrk = w(llqr & llqi, _exp(c["x13o8"] * lnqrk), zero)
    lnqsk = _log(zqsk)
    zssmax = w(llqs, zzas / rhog * zdtr, zero)
    zeln3o4qsk = w(llqs & icg, _exp(c["x3o4"] * lnqsk), zero)
    zeln8qsk = w(llqs, _exp(c["snow_ln_exp"] * lnqsk), zero)
    lnqgk = _log(zqgk)
    zsgmax = w(llqg, zzag / rhog * zdtr, zero)
    zelnrimexp_g = w(llqg & icg, _exp(c["zrimexp_g"] * lnqgk), zero)
    zeln6qgk = w(llqg, _exp(c["graupel_ln_exp"] * lnqgk), zero)

    # 2.7 (:977-988)
    l27 = (qig > zqmin) | (zqsk > zqmin)
    zdvtp = c["ccdvtp"] * _exp(c["dvtp_exp"] * _log(tg)) / ppg
    zhi = c["ccshi1"] * zdvtp * rhog * zqvsi / (tg * tg)
    hlp = zdvtp / (1.0 + zhi)
    zcidep = w(l27, c["ccidep"] * hlp, c["zcidep0"])
    cslam = _fmin(_exp(c["ccslxp"] * _log(c["ccslam"] * zn0s / zqsk)), c["cslam_max"])
    zcslam = w(l27 & llqs, cslam, c["zcslam0"])
    zcsdep = w(l27 & llqs, 4.0 * zn0s * hlp, c["zcsdep0"])

    # 2.8 deposition nucleation (:994-1004)
    l28 = (tg < c["zthet"]) & (qvg > c["qv_nuc_min"]) & (qig <= 0.0) & (qvg > zqvsi)
    snuc_val = c["zmi0"] * z1orhog * _fmin(x["zninc"], c["znimax"]) * zdtr
    snuc = w(l28, snuc_val, zero)

    # Section 3: cloud water (:1011-1124)
    warm3 = llqc & (tg > c["zthn"])
    sb = warm3 & (qcg > c["qc_sb_min"])
    ztau = _fmax(_fmin(1.0 - qcg / (qcg + qrg), c["tau_max"]), c["tau_min"])
    hlp = _exp(c["zkphi2"] * _log(ztau))
    zphi = c["zkphi1"] * hlp * _powi3(1.0 - hlp)
    qnc3dg = x["qnc3d"] if opts["use3dcdnc"] else x["qnc"]
    omt = 1.0 - ztau
    scau = c["zconst"] * qcg * qcg * qcg * qcg / (qnc3dg * qnc3dg) * (1.0 + zphi / (omt * omt))
    scac = c["zkcac"] * qcg * qrg * _powi4(ztau / (ztau + c["zkphi3"]))
    scau, scac = w(sb, scau, zero), w(sb, scac, zero)
    srfrz_ic = c["zcrfrz1"] * (_exp(c["zcrfrz2"] * (c["ztrfrz"] - tg)) - 1.0) * zeln7o4qrk
    srfrz = w(warm3 & llqr & (tg < c["ztrfrz"]) & (qrg > c["qr_frz_fac"] * qcg), srfrz_ic, zero)
    exp_axp = _exp(c["ccsaxp"] * _log(zcslam))
    srim = w(warm3 & llqs, zcrim * qcg * exp_axp, zero)
    srim2 = w(warm3, c["zcrim_g"] * qcg * zelnrimexp_g, zero)
    shed = warm3 & (tg >= t0)
    sshed = w(shed, srim + srim2, zero)
    srim, srim2 = w(shed, zero, srim), w(shed, zero, srim2)
    sconsg = w(warm3 & ~shed & (qcg >= c["qc0"]), c["zcsg"] * qcg * zeln3o4qsk, zero)
    zscmax = qcg * zdtr
    zscsum = scau + scac + srim + srim2 + sshed
    zcorr = zscmax / _fmax(zscmax, zscsum)
    scau, scac = w(warm3, zcorr * scau, scau), w(warm3, zcorr * scac, scac)
    srim, srim2 = w(warm3, zcorr * srim, srim), w(warm3, zcorr * srim2, srim2)
    sshed = w(warm3, zcorr * sshed, sshed)
    sconsg = w(warm3, _fmin(sconsg, srim + zssmax), sconsg)
    hom3 = llqc & ~(tg > c["zthn"])
    scfrz = w(hom3, zscmax, zero)
    srfrz = w(hom3, zsrmax, srfrz)
    snuc = w(llqc & (tg <= c["t_hetnuc"]) & ~llqi, snuc_val, snuc)
    l_red = llqc & ~first & ~last
    znin = _fmin(c["cooper_a"] * _exp(c["cooper_b"] * (t0 - tg)), c["znimax"])
    fnuc = _fmin(znin / c["znimix"], 1.0)
    qcgk_1 = carry["qi_up"] + carry["qs_up"] + carry["qg_up"]
    top = (carry["qv_up"] + carry["qc_up"] < carry["zqvsw_up"]) & (qcgk_1 < zqmin)
    dist = w(top, zero, carry["dist_cldtop"] + x["dz"])
    dist = w(l_red, dist, carry["dist_cldtop"])
    reduce_dep = _fmin(fnuc + (1.0 - fnuc) * (c["reduce_dep_ref"] + dist / c["dist_cldtop_ref"]), 1.0)
    reduce_dep = w(l_red, reduce_dep, 1.0)

    # Section 4 cold case (:1131-1224)
    l4 = (qig > zqmin) | (zqsk > zqmin) | (zqgk > zqmin)
    cold = l4 & (tg <= t0)
    ci = cold & llqi
    zqvsidiff = qvg - zqvsi
    zsvmax = zqvsidiff * zdtr
    znin = _fmin(x["zninc"], c["znimax"])
    zeff = _fmin(_exp(c["stick_exp"] * (tg - t0)), 1.0)
    zeff = _fmax(zeff, c["zceff_min"], c["zceff_fac"] * (tg - c["tmin_iceautoconv"]))
    sagg = w(ci, zeff * qig * zcagg * exp_axp, zero)
    sagg2 = w(ci, zeff * qig * c["zcagg_g"] * zelnrimexp_g, zero)
    siau = w(ci, zeff * c["zciau"] * _fmax(qig - c["qi0"], 0.0), zero)
    zmi = _fmax(c["zmi0"], _fmin(rhog * qig / znin, c["zmimax"]))
    znid = rhog * qig / zmi
    sidep_c = zcidep * znid * _exp(c["dep_exp"] * _log(zmi)) * zqvsidiff
    zsimax = w(ci, zzai * z1orhog * zdtr, zero)
    dep_pos, dep_neg = sidep_c > 0.0, sidep_c < 0.0
    zsvidep = w(ci & dep_pos, _fmin(sidep_c * reduce_dep, zsvmax), zero)
    zsvisub = w(ci & ~dep_pos & dep_neg, -_fmax(_fmax(sidep_c, zsvmax), -zsimax), zero)
    zztau = c["sdau_fac"] * (_exp(c["sdau_exp"] * _log(c["zmsmin"] / zmi)) - 1.0)
    sdau = w(ci, zsvidep / zztau, zero)
    sicri = w(ci, c["zcicri"] * qig * zeln7o8qrk, zero)
    srcri = w(ci & (qsg > c["qs_dep_min"]), c["zcrcri"] * (qig / zmi) * zeln13o8qrk, zero)
    zxfac = 1.0 + zbsdep * _exp(c["ccsdxp"] * _log(zcslam))
    yl = zcslam + c["zeps"]
    ssdep_c = zcsdep * zxfac * zqvsidiff / (yl * yl)
    ssdep_c = w(ssdep_c > 0.0, ssdep_c * reduce_dep, ssdep_c)
    ssdep_c = w(ssdep_c > 0.0, _fmin(ssdep_c, zsvmax - zsvidep), ssdep_c)
    ssdep_c = w(qsg <= c["qs_dep_min"], _fmin(ssdep_c, 0.0), ssdep_c)
    sgdep_c = ((c["sgdep_a"] - c["sgdep_b"] * tg + c["sgdep_c"] / ppg + c["sgdep_d"] * ppg)
               * zqvsidiff * zeln6qgk)
    zsisum = siau + sagg + sagg2 + sicri + zsvisub
    zcorr = w(zsimax > 0.0, zsimax / _fmax(zsimax, zsisum), 0.0)
    sidep = w(cold, zsvidep - zcorr * zsvisub, zero)
    siau, sagg = w(cold, zcorr * siau, siau), w(cold, zcorr * sagg, sagg)
    sagg2, sicri = w(cold, zcorr * sagg2, sagg2), w(cold, zcorr * sicri, sicri)
    neg = zqvsidiff < 0.0
    ssdep_c = w(neg, _fmax(ssdep_c, -zssmax), ssdep_c)
    sgdep_c = w(neg, _fmax(sgdep_c, -zsgmax), sgdep_c)
    # Section 5 warm case (:1225-1285)
    warm = l4 & ~(tg <= t0)
    simelt = w(warm, zzai * z1orhog * zdtr, zero)
    zqvsw0diff = qvg - c["zpvsw0"] / (rhog * c["r_v"] * t0)
    melt = warm & (tg > (t0 - c["ztcrit"] * zqvsw0diff))
    zx1 = (tg - t0) + c["zasmel"] * zqvsw0diff
    ssmelt = _fmin((c["ssmelt_a"] / ppg + c["ssmelt_b"]) * zx1 * zeln8qsk, zssmax)
    sgmelt = _fmin((c["sgmelt_a"] / ppg + c["sgmelt_b"]) * zx1 * zeln6qgk, zsgmax)
    ssdep_w = (c["ssdepw_a"] / ppg + c["ssdepw_b"]) * zqvsw0diff * zeln8qsk
    sgdep_w = (c["sgdepw_a"] - ppg * c["sgdepw_b"]) * zqvsw0diff * zeln6qgk
    evm = zqvsw0diff < 0.0
    ssdep_m = _fmax(-zssmax, ssdep_w)
    sgdep_m = _fmax(-zsgmax, sgdep_w)
    ssmelt_m = _fmax(ssmelt + ssdep_m, 0.0)
    sgmelt_m = _fmax(sgmelt + sgdep_m, 0.0)
    zqvsw = (c["c1es"] * _exp(c["c3les"] * (tg - t0) / (tg - c["c4les"]))) / (rhog * c["r_v"] * tg)
    zqvsidiff_w = qvg - zqvsw
    ssdep_e = _fmax(-zssmax, (c["ssdepe_a"] - ppg * c["ssdepe_b"]) * zqvsidiff_w * zeln8qsk)
    sgdep_e = _fmax(-zsgmax, (c["sgdepe_a"] - ppg * c["sgdepe_b"]) * zqvsidiff_w * zeln6qgk)
    ssmelt = w(melt, w(evm, ssmelt_m, ssmelt), zero)
    sgmelt = w(melt, w(evm, sgmelt_m, sgmelt), zero)
    sconr = w(melt & ~evm, ssdep_w + sgdep_w, zero)
    ssdep = w(cold, ssdep_c, w(melt, w(evm, ssdep_m, zero), w(warm, ssdep_e, zero)))
    sgdep = w(cold, sgdep_c, w(melt, w(evm, sgdep_m, zero), w(warm, sgdep_e, zero)))

    # Section 6: rain evaporation (:1293-1320)
    l6 = llqr & (qvg + qcg <= zqvsw)
    zx1 = 1.0 + zbev * _exp(c["zbevxp"] * lnqrk)
    temp_c = tg - t0
    maxevap = ((c["evap_a"] - c["evap_b"] * temp_c + c["evap_c"] * (temp_c * temp_c))
               * (zqvsw - qvg) / zdt)
    sev = w(l6, _fmin(zcev * zx1 * (zqvsw - qvg) * _exp(c["zcevxp"] * lnqrk), maxevap), zero)
    srfrz = w(l6 & (tg > c["zthn"]) & (tg < c["ztrfrz"]), srfrz_ic, srfrz)
    srfrz = w(l6 & ~(tg > c["zthn"]), zsrmax, srfrz)

    # Section 7 (:1327-1376)
    zsrsum = sev + srfrz + srcri
    zcorr = w(zsrsum > 0.0, zsrmax / _fmax(zsrmax, zsrsum), 1.0)
    sev, srfrz, srcri = zcorr * sev, zcorr * srfrz, zcorr * srcri
    sub = ssdep <= 0.0
    zsssum = w(sub, ssmelt + sconsg - ssdep, ssmelt + sconsg)
    zcorr = w(zsssum > 0.0, zssmax / _fmax(zssmax, zsssum), 1.0)
    ssmelt, sconsg = zcorr * ssmelt, zcorr * sconsg
    ssdep = w(sub, zcorr * ssdep, ssdep)
    zqvt = sev - sidep - ssdep - sgdep - snuc - sconr
    zqct = simelt - scau - scfrz - scac - sshed - srim - srim2
    zqit = snuc + scfrz - simelt - sicri + sidep - sdau - sagg - sagg2 - siau
    zqrt = scau + sshed + scac + ssmelt + sgmelt - sev - srcri - srfrz + sconr
    zqst = siau + sdau - ssmelt + srim + ssdep + sagg - sconsg
    zqgt = sagg2 - sgmelt + sicri + srcri + sgdep + srfrz + srim2 + sconsg
    ztt = c["z_heat_cap_r"] * (zlhv * (zqct + zqrt) + zlhs * (zqit + zqst + zqgt))
    qig = _fmax(0.0, (zzai * z1orhog + zqit * zdt) * zimi)
    qrg = _fmax(0.0, (zzar * z1orhog + zqrt * zdt) * zimr)
    qsg = _fmax(0.0, (zzas * z1orhog + zqst * zdt) * zims)
    qgg = _fmax(0.0, (zzag * z1orhog + zqgt * zdt) * zimg)

    # Section 10 (:1383-1455)
    def flux(q, v):
        f = q * rhog * v
        return w(f <= zqmin, zero, f)

    def vfall(qsum, v0, xp, fac):
        return w(qsum <= zqmin, zero, v0 * _exp(xp * _log(qsum * 0.5 * rhog)) * fac)

    zprvr, zprvs = flux(qrg, zvzr), flux(qsg, zvzs)
    zprvg, zprvi = flux(qgg, zvzg), flux(qig, zvzi)
    nzvzr = vfall(qrg + x["qr_dn"], zvz0r, c["zvzxp"], zrho1o2)
    nzvzs = vfall(qsg + x["qs_dn"], zvz0s, c["ccswxp"], zrho1o2)
    nzvzg = vfall(qgg + x["qg_dn"], c["zvz0g"], c["zexpsedg"], zrho1o2)
    nzvzi = vfall(qig + x["qi_dn"], c["zvz0i"], c["zbvi"], zrhofac_qi)
    prr = 0.5 * (qrg * rhog * zvzr + zpkr)
    prs = 0.5 * (rhog * qsg * zvzs + zpks)
    pri = 0.5 * (rhog * qig * zvzi + zpki)
    prg = 0.5 * (qgg * rhog * zvzg + zpkg)
    if opts["ldass_lhn"]:
        qrsflux = 0.5 * (zprvr + zprvs + zprvg + zprvi + zpkr + zpks + zpkg + zpki)
        qrsflux = w(last, prr + prs + prg, qrsflux)
    else:
        qrsflux = x["qrsflux"]
    out = dict(qr=_fmax(0.0, qrg), qs=_fmax(0.0, qsg), qi=_fmax(0.0, qig), qg=_fmax(0.0, qgg),
               t=tg + ztt * zdt, qv=_fmax(0.0, qvg + zqvt * zdt), qc=_fmax(0.0, qcg + zqct * zdt),
               qrsflux=qrsflux, prr=prr, prs=prs, pri=pri, prg=prg)
    new = dict(zpkr=zpkr, zpks=zpks, zpkg=zpkg, zpki=zpki,
               zprvr=w(last, carry["zprvr"], zprvr), zprvs=w(last, carry["zprvs"], zprvs),
               zprvg=w(last, carry["zprvg"], zprvg), zprvi=w(last, carry["zprvi"], zprvi),
               zvzr=w(last, zvzr, nzvzr), zvzs=w(last, zvzs, nzvzs),
               zvzg=w(last, zvzg, nzvzg), zvzi=w(last, zvzi, nzvzi),
               dist_cldtop=dist, zqvsw_up=zqvsw,
               qv_up=out["qv"], qc_up=out["qc"], qi_up=out["qi"], qs_up=out["qs"], qg_up=out["qg"])
    return new, out


_CARRY = ("zpkr", "zpks", "zpkg", "zpki", "zprvr", "zprvs", "zprvg", "zprvi", "zvzr", "zvzs",
          "zvzg", "zvzi", "dist_cldtop", "zqvsw_up", "qv_up", "qc_up", "qi_up", "qs_up", "qg_up")


def _column(c, opts, col):
    """Levels k_start..nlev-1 of one column, top to bottom (the Fortran k-loop)."""
    nk = col["t"].shape[0]
    nxt = {f"{q}_dn": jnp.concatenate([col[q][1:], col[q][-1:]]) for q in ("qr", "qs", "qg", "qi")}
    idx = jnp.arange(nk)
    xs = dict(col, **nxt, first=idx == 0, last=idx == nk - 1)
    carry = {k: jnp.zeros((), col["t"].dtype) for k in _CARRY}
    _, out = jax.lax.scan(lambda cr, x: _level(c, opts, cr, x), carry, xs)
    return out


def icon_graupel(fields: IconGraupelFields, coefs: dict, *, zdt, qi0, qc0, iv_start: int,
                 iv_end: int, k_start: int, use3dcdnc: bool, l_cv: bool, ldass_lhn: bool,
                 ldiag_ttend: bool, ldiag_qtend: bool, ithermo_water: int,
                 lvariable_rain_n0: bool) -> IconGraupelFields:
    """One ``graupel_run`` call; returns the fields with every INOUT/OUT array
    updated.  Pass ``coefs`` (from :func:`icon_graupel_coefficients`) and the
    scalars as jit ARGUMENTS, not closure constants (see module docstring);
    ``lvariable_rain_n0`` is the static flag of the config the coefficients
    were built from."""
    f = fields
    ncol, nlev = f.t.shape
    if not (0 <= iv_start < iv_end <= ncol and 0 <= k_start < nlev):
        raise ValueError(f"icon_graupel: bounds iv [{iv_start}, {iv_end}) k [{k_start}, {nlev}) "
                         f"outside the [{ncol}, {nlev}] arrays")
    c = {k: jnp.asarray(v, dtype=f.t.dtype) for k, v in coefs.items()}
    c.update(zdt=jnp.asarray(zdt, f.t.dtype), qi0=jnp.asarray(qi0, f.t.dtype),
             qc0=jnp.asarray(qc0, f.t.dtype))
    c["zdtr"] = 1.0 / c["zdt"]
    c["z_heat_cap_r"] = c["cvdr"] if l_cv else c["cpdr"]
    opts = dict(lvariable_lh=ithermo_water != 0, lvariable_rain_n0=bool(lvariable_rain_n0),
                use3dcdnc=bool(use3dcdnc), ldass_lhn=bool(ldass_lhn))
    cs, ks = slice(iv_start, iv_end), slice(k_start, None)
    col = {k: getattr(f, k)[cs, ks] for k in ("t", "p", "rho", "dz", "qv", "qc", "qi", "qr",
                                              "qs", "qg", "zninc", "qnc3d", "qrsflux")}
    col["qnc"] = jnp.broadcast_to(f.qnc[cs, None], col["t"].shape)
    out = jax.vmap(lambda cl: _column(c, opts, cl))(col)
    upd = {k: getattr(f, k).at[cs, ks].set(out[k]) for k in ("t", "qv", "qc", "qi", "qr", "qs", "qg")}
    upd["qrsflux"] = f.qrsflux.at[cs, ks].set(out["qrsflux"]) if ldass_lhn else f.qrsflux
    for k, g in (("prr", "prr_gsp"), ("prs", "prs_gsp"), ("pri", "pri_gsp"), ("prg", "prg_gsp")):
        upd[g] = getattr(f, g).at[cs].set(out[k][:, -1])
    zdtr = c["zdtr"]
    if ldiag_ttend:
        upd["ddt_tend_t"] = f.ddt_tend_t.at[cs, ks].set((upd["t"][cs, ks] - f.t[cs, ks]) * zdtr)
    if ldiag_qtend:
        for q in ("qv", "qc", "qi", "qr", "qs"):
            qin = getattr(f, q)[cs, ks]
            upd[f"ddt_tend_{q}"] = getattr(f, f"ddt_tend_{q}").at[cs, ks].set(
                _fmax(-qin * zdtr, (upd[q][cs, ks] - qin) * zdtr))
    return f._replace(**upd)
