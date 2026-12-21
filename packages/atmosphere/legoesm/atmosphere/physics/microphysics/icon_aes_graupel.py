"""ICON AES "muphys" one-moment graupel microphysics -- ForTress port.

Oracle: ICON ``release-2026.10-public`` (commit 7de853356c)
``src/atm_phy_aes/mo_cloud_mig/mo_aes_graupel.f90`` (``graupel_run`` and its
process functions), the thermodynamic functions of ``mo_aes_thermo.f90`` it
uses (``qsat_rho``, ``qsat_ice_rho``, ``internal_energy``,
``T_from_internal_energy``) and the call sequence of ``mo_cloud_mig.f90``.
Compiled oracle, fixtures and the rule table:
``.physics-validator/icon_oracle/aes_muphys/`` (``port/RULES.md``).

``graupel_run`` in three phases, as the Fortran: (1) per cell, the activity
test and each species' first level holding mass (``kmin``) on the INPUT state;
(2) per active cell, independent of every other cell, the process rates
``sx2x``, the per-species sink limiter, the update ``MAX(0, q + dq dt)`` and the
latent heating at constant volume; (3) per column, top to bottom (a
``lax.scan`` over levels), the implicit sedimentation of rain, ice, snow and
graupel with the internal-energy budget of the falling mass.

With ``widths = ICON_AES_GRAUPEL_HARD_LIMIT`` this is the hard form: every IF
is a ``where`` on the same condition, every MIN/MAX keeps gfortran 8's operand
order and NaN rule (:mod:`icon_switches`), every expression the Fortran
evaluation order, and every real power ``**`` / EXP / LOG goes through the
``_pow`` / ``_exp`` / ``_log`` hooks (gfortran calls glibc's for all of them,
also for integer-valued real exponents such as ``**2.0_wp``; checked on its
-O0 assembly, ``port/RULES.md``), which the oracle test swaps for glibc's.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5): the five width fields and the
switch primitives of the NWP graupel port (:mod:`icon_switches`), reused with
the same field classes and defaults:

* ``presence_width``: ``q > qmin`` style tests (qmin 1e-15, qmin_ac 1e-6,
  qs_crit / qs_lim 1e-7, ``rho q > qmin``), the activity test and the
  sedimentation ``k >= kmin`` gates (a cumulative OR of the levels' presence);
* ``temperature_width_K``: T thresholds (tmelt, tfrz_hom/het1/het2/rain, the
  melting thresholds) and the [-40, 0] C clamp of the snow number;
* ``limiter_rel_width``: MIN/MAX between quantities (clamps of the fall-speed
  and kernel arguments, number and mass bounds, rate caps) and, in the
  differentiable mode, the sink limiter ``stot / MAX(stot, tot)``;
* ``positive_part_rel_width``: ``MAX(0, x)``, the sign split of the exchange
  rates (``-MIN(x, 0)`` / ``MAX(x, 0)``);
* ``comparison_rel_width``: ``qv > qsat_ice``, ``dvsw + qc <= 0``,
  ``qr > 0.1 qc``, sign tests of exchange rates.

Structural difference of the differentiable mode (any width non-zero; votes
V17-V19): every row of the sink limiter is scaled by ``stot / MAX(stot, tot)``
(the hard form scales only IF ``tot > stot``), the sink is the row sum for every
species, and the updated mixing ratios and the scheme's tendencies are not
clipped at 0 (the limiter keeps them >= 0 to round-off).  Water then closes per
cell and per column to round-off at the default, as in the hard form.

KNOWN DIFFERENCE (smooth default vs ICON): measured per fixture column and
stored with the tests (``tests/atmosphere/microphysics/unit/
icon_aes_graupel_smooth_gaps.json``, job 11781917).  On ICON's real input, all
widths at default, one 30 s step: T within 1.1e-3 K, qv 2.9e-8 kg/kg, rain up to
11 % of its maximum (1.7e-6 kg/kg), ice and graupel 3 %; synthetic threshold
fixtures up to 0.64 of the array maximum.  ``ICON_AES_GRAUPEL_HARD_LIMIT``
(all five widths 0) recovers ICON bitwise on the banked fixtures when run with the
oracle compare's libm hooks and XLA CPU flags (``port/compare_port.py --libm``),
except cells where both sides are subnormal (XLA CPU flushes them to zero).
Details: ``port/RULES.md``.

Conventions: arrays ``[ncol, nlev]``, level 0 = model top (ICON ``k = 1``);
``iv_start`` / ``k_start`` 0-based, ``iv_end`` exclusive; cells outside the
range come back unchanged; ``pflx`` is written only where ICON writes it (the
levels at and below the first level holding any precipitating species), the
input value is kept elsewhere (the Fortran leaves its INTENT(OUT) buffer
untouched there).  ``qnc`` is read at ``iv_start`` only, as the Fortran
(``qnc(ivstart)``).

References: Seifert and Beheng (2001); Doms et al. (2011) COSMO docs part II;
ICON AES muphys (MPI-M), mo_aes_graupel.f90.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import smooth_max_c1, smooth_min_c1, validate_smoothing_width
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, Switches, and_, fmax, fmin, if_, min_tie_first, nonzero, not_, or_,
    qsat_rho, switch_widths)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState, MicrophysicsOutput

__physics_contract__ = {
    "summary": (
        "ICON AES muphys one-moment graupel scheme (mo_aes_graupel graupel_run, "
        "release-2026.10): autoconversion/accretion (SB2001), freezing, riming, "
        "aggregation, deposition/sublimation, nucleation, melting, rain "
        "evaporation, implicit sedimentation of rain, ice, snow and graupel "
        "with an internal-energy budget; the scheme call wraps it in the "
        "repo saturation adjustment, as cloud_mig wraps it in ICON's."
    ),
    "inputs": {
        "dz": "m", "t": "K", "p": "Pa", "rho": "kg/m^3",
        "qv/qc/qi/qr/qs/qg": "kg/kg (specific)", "qnc": "1/m^3", "dt": "s", "cia": "1",
    },
    "outputs": {
        "t": "K", "qv/qc/qi/qr/qs/qg": "kg/kg (updated state)",
        "prr_gsp/pri_gsp/prs_gsp/prg_gsp": "kg/m^2/s (surface, + down)",
        "pflx": "kg/m^2/s", "pre_gsp": "W/m^2",
    },
    "sign_convention": (
        "Level 0 = model top, last level = surface. Latent heating at constant "
        "volume: dT = dt/cv * ((dqc+dqr)(lvc-(clw-cvv)T) + (dqi+dqs+dqg)(lsc-(ci-cvv)T)): "
        "condensation/deposition warm. Fluxes positive downward. The final "
        "MAX(0, .) clips of each species are the oracle's (not compensated)."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_aes_graupel.f90, mo_aes_thermo.f90, mo_cloud_mig.f90",
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_aes_graupel.py -- bitwise vs "
        "the compiled oracle (gfortran -O0) on the banked fixtures at the hard limit "
        "(glibc exp/log/pow hooks, XLA ISA capped at SSE4_2, algsimp off), RULE 5 "
        "stored gaps, check_grads, water closure of the scheme call."
    ),
}

__param_spec__ = {
    "IconAesGraupelConfig": {
        "scheme_key": "atm.micro.IconAesGraupelConfig",
        "excluded": {
            "cia": "ICON namelist (cloud_mig_nml cia, ice-amount control); tiers/bounds pending, as the NWP port's tune_* fields (vote 2026-12-14 D5)",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22); units of the tested quantity: kg/kg (mixing ratios), kg/m^3 (q*rho)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "gsam_satadj_excess_sharpness": "numerics: smooth-switch sharpness (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
            "gsam_satadj_qc_floor_sharpness": "numerics: smooth-switch sharpness (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
            "gsam_satadj_p_min_width_pa": "numerics: smooth-switch width (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_granules_phys.f90, mo_physical_constants.f90).
# rv, cpd and tmelt equal legoesm.constants; rd, alv, als, cpv and clw are ICON's own. ---
_TMELT = constants.T_freeze
_RV = constants.R_v
_CPD = constants.c_pd
_ICON_RD = 287.04
_ICON_ALV = 2.5008e6
_ICON_ALS = 2.8345e6
_ICON_CPV = 1869.46            # mo_physical_constants cpv (the AES modules use it, not cp_v = 1850)
_ICON_RCPL = 3.1733            # clw = (rcpl + 1) cpd
_ICON_CI = 2108.0              # mo_aes_thermo / mo_aes_graupel ci
_ICON_CVV = _ICON_CPV - _RV    # mo_physical_constants.f90:117
_ICON_VTMPC1 = _RV / _ICON_RD - 1.0  # mo_physical_constants.f90:135
_ICON_CLW = (_ICON_RCPL + 1.0) * _CPD  # mo_physical_constants.f90:145
_ICON_RD_O_CPD = _ICON_RD / _CPD  # mo_physical_constants.f90:151
# --- mo_aes_thermo.f90 saturation-pressure PARAMETERs (bitwise ICON oracle curve) ---
_C1ES, _C3LES, _C3IES, _C4LES, _C4IES = 610.78, 17.269, 21.875, 35.86, 7.66  # satcurve-ok: ICON
_ICON_LVC = _ICON_ALV - (_ICON_CPV - _ICON_CLW) * _TMELT  # mo_aes_thermo.f90:49
_C2ES = _C1ES * _ICON_RD / _RV  # mo_aes_thermo.f90:52
_C5LES = _C3LES * (_TMELT - _C4LES)  # mo_aes_thermo.f90:57
_C5IES = _C3IES * (_TMELT - _C4IES)  # mo_aes_thermo.f90:58
_ICON_RDV = _ICON_RD / _RV  # mo_aes_thermo.f90:274
_ICON_O_M_RDV = 1.0 - _ICON_RDV  # mo_aes_thermo.f90:275
# --- mo_aes_graupel.f90 module PARAMETERs ---
_RHO_00, _QMIN, _AMS, _BMS, _V0S, _V1S, _M0_ICE, _TX = 1.225, 1.0e-15, 0.069, 2.0, 25.0, 0.5, 1.0e-12, 3339.5
_TFRZ_HET1_D, _TFRZ_HET2_D, _TFRZ_HOM_D, _TFRZ_RAIN_D = 6.0, 25.0, 37.0, 2.0
# vm
_VM_A_I, _VM_A_S0, _VM_A_G = (0.80, 0.160), 57.80, (12.24, 0.217)
_VM_A_R = (-5.91051e-01, -5.37440e+00, -1.00459e+00, -6.44895e-02, -1.40361e-03)
_RHO_MX, _RHO_MN = 6.97604e-03, 3.26216e-08
# snow_number / snow_lambda
_SN_TMIN_D, _SN_RHO_S_MN = 40.0, 2.0e-7
_SN_XA, _SN_XB = (-1.65e+0, 5.45e-2, 3.27e-4), (1.42e+0, 1.19e-2, 9.60e-5)
_SN_N0S0, _SN_N0S1_A, _SN_N0S1_B, _SN_N0S2, _SN_N0S3 = 8.00e+5, 13.5, 5.65e+05, -0.107, 13.5
_SN_N0S4_F, _SN_N0S5, _SN_N0S6_F, _SN_N0S7, _SL_LMD_0 = 0.5, 1.e6, 1.e2, 1.e9, 1.0e+10
_SN_ALF_BASE = 10.0             # alf = 10**(...)
# ice_number / ice_mass / ice_sticking / deposition_factor
_IN_A, _IN_B, _IN_NIMAX, _IM_MI_MAX = 5.000, 0.304, 250.e+3, 1.0e-09
_IS_A, _IS_B, _IS_EFF_MIN, _IS_EFF_FAC, _IS_TCRIT_D = 0.09, 1.00, 0.075, 3.5e-3, 85.0
_DF_KAPPA, _DF_B, _DF_C0, _DF_P0 = 2.40e-2, 1.94, 2.22e-5, 101325.0
# cloud_to_rain
_CR_QMIN_AC, _CR_TAU_MAX, _CR_TAU_MIN, _CR_A, _CR_B, _CR_C = 1.00e-06, 0.90, 1.00e-30, 6.00e+02, 0.68, 5.00e-05
_CR_X3, _CR_X2, _CR_X1 = 2.00, 2.60e-10, 9.44e+09
_CR_AU_DEN = 20.0              # au_kernel = x1 / (20 x2) ...
_CR_A_AC = (-2.155543e+00, -1.148491e+00, -1.882563e-02, 2.941391e-03, 5.575598e-05)
# cloud_to_snow / cloud_to_graupel
_CS_ECS, _CS_GAM = 0.9, 2.61
_CG_A_RIM, _CG_B_RIM = 4.43, 0.94878
# rain_to_vapor
_RV_C, _RV_A_EV = (0.61, -0.0163, 1.111e-4), (-5.532194e+00, 2.432848e-01, -4.145391e-02, -1.798439e-03, -1.405764e-05)
# rain_to_graupel
_RG_A1, _RG_B1, _RG_C2, _RG_C3, _RG_C4, _RG_A2, _RG_B2, _RG_QS_CRIT = 9.95e-5, 7.0 / 4.0, 0.66, 1.0, 0.1, 1.24E-3, 13.0 / 8.0, 1.e-7
# deposition_auto_conversion / ice_to_snow / ice_to_graupel
_DA_M0_S, _DA_B, _DA_XCRIT = 3.0E-9, 2.0 / 3.0, 1.0
_IS2_QI0, _IS2_C_IAU = 0.0, 1.0E-3
_IG_A, _IG_B, _IG_C_AGG, _IG_B_AGG = 1.72, 7.0 / 8.0, 2.46, 0.94878
# snow_to_rain / snow_to_graupel / graupel_to_rain (a = tx - 389.5)
_SR_C1, _SR_C2, _SR_B = 79.6863, 0.612654E-3, 4.0 / 5.0
_SG_A, _SG_B = 0.5, 3.0 / 4.0
_GR_C1, _GR_C2, _GR_B, _MELT_A_OFF = 12.31698, 7.39441e-05, 3.0 / 5.0, 389.5
# vapor_x_ice
_VI_AMI, _VI_B = 130.0, -0.67
# vapor_x_snow
_VS_NU, _VS_A0, _VS_GAM, _VS_EPS, _VS_QS_LIM, _VS_CNX, _VS_B = 1.75e-5, 1.0, 0.4182, 1.e-15, 1.e-7, 4.0, 0.8
_VS_C1, _VS_C2, _VS_C3, _VS_C4 = 31282.3, 0.241897, 0.28003, -0.146293E-6
# vapor_x_graupel
_VG_A = (0.398561, -0.00152398, 2554.99, 2.6531E-7, 0.153907, -7.86703e-07, 0.0418521, -4.7524E-8)
_VG_B = 0.6
# mo_cloud_mig.f90:21 cloud droplet number cloud_mig passes as qnc
_AES_CLOUD_NUM = 50.00e+06

# glibc libm for the compile-time folds of real powers / SQRT in PARAMETERs (gfortran folds
# them with MPFR, correctly rounded; checked bitwise by the oracle test).
_LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
_LIBM.pow.restype, _LIBM.pow.argtypes = ctypes.c_double, [ctypes.c_double, ctypes.c_double]


class IconAesGraupelConfig(NamedTuple):
    """ICON AES muphys graupel (``cloud_mig``) settings."""
    cia: float = 1.0                       # ice-amount control (cloud_mig_config default) [1]
    # RULE 5 widths: the NWP graupel port's fields and defaults (icon_switches; port/RULES.md).
    # 0 = ICON's hard form (ICON_AES_GRAUPEL_HARD_LIMIT).
    presence_width: float = 1.0e-9         # q > floor tests: C1 step over floor .. floor + this [kg/kg, kg/m^3]
    temperature_width_K: float = 0.1       # T thresholds: C1 step over this many K [K]
    limiter_rel_width: float = 0.01        # MIN/MAX limiters: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(0, x) clips: C1 band width*scale
    comparison_rel_width: float = 0.01     # a > b / sign tests: C1 step over width*(|a|+|b|)
    # The repo saturation adjustment before and after graupel (user 2026-12-15), the
    # IconGraupelConfig / MorrisonConfig fields and defaults.
    gsam_satadj_excess_sharpness: float = 1.0e4   # saturation step, on (q_t - q_s)/q_sat [-]
    gsam_satadj_qc_floor_sharpness: float = 1.0e4  # positivity, on T1 - T_l [1/K]
    gsam_satadj_p_min_width_pa: float = 100.0     # on/off, p >= 5000 Pa gate width [Pa]


class AesGraupelFields(NamedTuple):
    """The arrays of ``graupel_run`` ([ncol, nlev], level 0 = top; ``qnc`` and the
    ``pr*_gsp`` [ncol]).  INTENT(IN): dz, p, rho, qnc."""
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
    prr_gsp: jax.Array
    pri_gsp: jax.Array
    prs_gsp: jax.Array
    prg_gsp: jax.Array
    pflx: jax.Array
    pre_gsp: jax.Array


ICON_AES_GRAUPEL_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS}


def icon_aes_graupel_widths(config: IconAesGraupelConfig) -> dict[str, float]:
    """The RULE 5 widths of ``config``; :data:`ICON_AES_GRAUPEL_HARD_LIMIT` = ICON."""
    return switch_widths(config, "IconAesGraupelConfig")


def icon_aes_graupel_constants() -> dict[str, float]:
    """The scheme's PARAMETERs as Python floats in the Fortran folding order
    (passed to the kernel as a traced pytree: XLA rewrites ``x / literal``)."""
    pw = _LIBM.pow
    tmelt, rd, rv, cpd = _TMELT, _ICON_RD, _RV, _CPD
    cvd = cpd - rd
    cvv = _ICON_CVV
    clw = _ICON_CLW
    ci = _ICON_CI
    v0s, v1s = _V0S, _V1S
    c = dict(
        tmelt=tmelt, rd=rd, rv=rv, cvd=cvd, cvv=cvv, clw=clw, ci=ci,
        lvc=_ICON_LVC, lsc=_ICON_ALS - (_ICON_CPV - ci) * tmelt,
        cvv_m_cvd=cvv - cvd, clw_m_cvv=clw - cvv, ci_m_cvv=ci - cvv,
        c1es=_C1ES, c3les=_C3LES, c3ies=_C3IES, c4les=_C4LES, c4ies=_C4IES,
        rho_00=_RHO_00, qmin=_QMIN, ams=_AMS, bms=_BMS, m0_ice=_M0_ICE, tx=_TX,
        tfrz_het1=tmelt - _TFRZ_HET1_D, tfrz_het2=tmelt - _TFRZ_HET2_D,
        tfrz_hom=tmelt - _TFRZ_HOM_D, tfrz_rain=tmelt - _TFRZ_RAIN_D,
        # vm
        vm_b_i=1.0 / 3.0, vm_b_s=-1.0 / 6.0, vm_a_i1=_VM_A_I[0], vm_a_i2=_VM_A_I[1],
        vm_a_s1=2.0 * _VM_A_S0, vm_a_s2=1.0 / 6.0, vm_a_g1=_VM_A_G[0], vm_a_g2=_VM_A_G[1],
        rho_mx=_RHO_MX, rho_mn=_RHO_MN,
        # snow_number / snow_lambda
        sn_tmin=tmelt - _SN_TMIN_D, sn_tmax=tmelt, sn_rho_s_mn=_SN_RHO_S_MN,
        sn_n0s0=_SN_N0S0, sn_n0s2=_SN_N0S2, sn_n0s3=_SN_N0S3, sn_n0s5=_SN_N0S5, sn_n0s7=_SN_N0S7,
        sl_exp=1.0 / (_BMS + 1.0), sl_lmd_0=_SL_LMD_0, sn_alf_base=_SN_ALF_BASE,
        # ice_number / ice_mass / ice_sticking / deposition_factor
        in_a=_IN_A, in_b=_IN_B, in_nimax=_IN_NIMAX, im_mi_max=_IM_MI_MAX,
        is_a=_IS_A, is_b=_IS_B, is_eff_min=_IS_EFF_MIN, is_eff_fac=_IS_EFF_FAC,
        is_tcrit=tmelt - _IS_TCRIT_D,
        df_b1=_DF_B - 1.0, df_a=_ICON_ALS * _ICON_ALS / (_DF_KAPPA * rv),
        df_cx_rd=(_DF_C0 * pw(tmelt, -_DF_B) * _DF_P0) / rd,
        # cloud_to_rain
        cr_qmin_ac=_CR_QMIN_AC, cr_tau_max=_CR_TAU_MAX, cr_tau_min=_CR_TAU_MIN, cr_a=_CR_A,
        cr_b=_CR_B, cr_c=_CR_C,
        cr_au_kernel=(_CR_X1 / (_CR_AU_DEN * _CR_X2) * (_CR_X3 + 2.0) * (_CR_X3 + 4.0)
                      / pw(_CR_X3 + 1.0, 2.0)),
        # cloud_to_snow / cloud_to_graupel
        cs_b_rim=-(v1s + 3.0), cs_c_rim=_CS_GAM * _CS_ECS * v0s * 3.0,
        cg_a_rim=_CG_A_RIM, cg_b_rim=_CG_B_RIM,
        # rain_to_vapor / rain_to_graupel
        rg_a1=_RG_A1, rg_b1=_RG_B1, rg_c2=_RG_C2, rg_c3=_RG_C3, rg_c4=_RG_C4, rg_a2=_RG_A2,
        rg_b2=_RG_B2, rg_qs_crit=_RG_QS_CRIT,
        # deposition_auto_conversion / ice_to_snow / ice_to_graupel
        da_m0_s=_DA_M0_S, da_b=_DA_B, da_xcrit=_DA_XCRIT,
        is2_qi0=_IS2_QI0, is2_c_iau=_IS2_C_IAU, is2_c_agg=_CS_GAM * v0s, is2_b_agg=-(v1s + 3.0),
        ig_a=_IG_A, ig_b=_IG_B, ig_c_agg=_IG_C_AGG, ig_b_agg=_IG_B_AGG,
        # melting
        sr_c1=_SR_C1, sr_c2=_SR_C2, sr_b=_SR_B, melt_a=_TX - _MELT_A_OFF,
        sg_a=_SG_A, sg_b=_SG_B, gr_c1=_GR_C1, gr_c2=_GR_C2, gr_b=_GR_B,
        # vapor_x_ice / vapor_x_snow
        vi_a=4.0 * pw(_VI_AMI, -1.0 / 3.0), vi_b=_VI_B,
        vs_a0=_VS_A0, vs_a1=_VS_GAM * math.sqrt(v0s / _VS_NU), vs_a2=-(v1s + 1.0) / 2.0,
        vs_eps=_VS_EPS, vs_qs_lim=_VS_QS_LIM, vs_cnx=_VS_CNX, vs_b=_VS_B,
        vs_c1=_VS_C1, vs_c2=_VS_C2, vs_c3=_VS_C3, vs_c4=_VS_C4, vg_b=_VG_B,
    )
    n0s1 = _SN_N0S1_A * _SN_N0S1_B
    c.update(sn_n0s4=_SN_N0S4_F * n0s1, sn_n0s6=_SN_N0S6_F * n0s1)
    c.update({f"sn_xa{i + 1}": v for i, v in enumerate(_SN_XA)})
    c.update({f"sn_xb{i + 1}": v for i, v in enumerate(_SN_XB)})
    c.update({f"vm_a_r{i + 1}": v for i, v in enumerate(_VM_A_R)})
    c.update({f"cr_a_ac{i + 1}": v for i, v in enumerate(_CR_A_AC)})
    c.update({f"rv_c{i + 1}": v for i, v in enumerate(_RV_C)})
    c.update({f"rv_a_ev{i + 1}": v for i, v in enumerate(_RV_A_EV)})
    c.update({f"vg_a{i + 1}": v for i, v in enumerate(_VG_A)})
    return c


# --- elementwise primitives: hooks the oracle test swaps for glibc (port/RULES.md) ---
_exp = jnp.exp
_log = jnp.log
_pow = jnp.power


def _poly5(a, x):
    """a1 + x*(a2 + x*(a3 + x*(a4 + x*a5))), Fortran order."""
    return a[0] + x * (a[1] + x * (a[2] + x * (a[3] + x * a[4])))


# --- mo_aes_thermo.f90 ---
def icon_aes_potential_temperature(tk, pres):
    """Potential temperature [K] at pressure [Pa] (mo_aes_thermo.f90:226)."""
    return tk * _exp(_ICON_RD_O_CPD * _log(constants.p0ref_icon / pres))


def icon_aes_dewpoint_temperature(tk, qv, pres, config: IconAesGraupelConfig = IconAesGraupelConfig()):
    """Dewpoint [K] from temperature [K], specific humidity and pressure [Pa].

    KNOWN DIFFERENCE (mo_aes_thermo.f90:241): ``temperature_width_K`` blends
    the ice and liquid coefficients above melting. ``limiter_rel_width``
    smooths the minimum with ambient temperature and can lower a dewpoint
    inside the band. The dewpoint remains capped at ambient temperature.
    At the default widths the maximum isolated phase and minimum gaps are
    2.219 K and 0.479 K on the synthetic grid, and 0 K and 0.685 K on the real
    ICON input. Per-point and per-column gaps are stored with the helper tests.
    Set both widths to 0 for ICON's strict phase test and hard minimum.
    """
    sw = Switches(icon_aes_graupel_widths(config))
    liquid = sw.tgt(tk > _TMELT, tk - _TMELT)
    c3 = if_(liquid, _C3LES, _C3IES)
    c4 = if_(liquid, _C4LES, _C4IES)
    zfrac = _log(pres * qv / (_C2ES * (1.0 + _ICON_VTMPC1 * qv))) / c3
    td = (_TMELT - zfrac * c4) / (1.0 - zfrac)
    if config.limiter_rel_width == 0:
        return fmin(tk, td)
    # Use the graupel limiter's relative band in coordinates where its width is static.
    scale = jnp.abs(tk) + jnp.abs(td)
    gap = (tk - td) / jnp.where(scale == 0.0, 1.0, scale)
    width = config.limiter_rel_width
    capped = td + scale * smooth_min_c1(gap, 0.0, width)
    return jnp.where(gap <= -0.5 * width, tk, capped)


def icon_aes_specific_humidity(pvapor, ptotal):
    """Specific humidity from vapor and total pressure [Pa] (mo_aes_thermo.f90:268)."""
    return _ICON_RDV * pvapor / (ptotal - _ICON_O_M_RDV * pvapor)


def icon_aes_dqsatdT(qs, tk):
    """Liquid saturation specific humidity derivative [1/K] (mo_aes_thermo.f90:345)."""
    return _C5LES * (1.0 + _ICON_VTMPC1 * qs) * qs / _pow(tk - _C4LES, 2.0)


def icon_aes_dqsatdT_ice(qs, tk):
    """Ice saturation specific humidity derivative [1/K] (mo_aes_thermo.f90:357)."""
    return _C5IES * (1.0 + _ICON_VTMPC1 * qs) * qs / _pow(tk - _C4IES, 2.0)


def icon_aes_vaporization_energy(tk):
    """Internal energy of vaporization [J/kg] (mo_aes_thermo.f90:369)."""
    return _ICON_LVC + (_ICON_CVV - _ICON_CLW) * tk


def icon_aes_sublimation_energy(tk):
    """Internal energy of sublimation [J/kg] (mo_aes_thermo.f90:381)."""
    return _ICON_ALS + (_ICON_CPV - _ICON_CI) * (tk - _TMELT) - _RV * tk


def _qsat_rho(c, tk, rho):
    """qsat_rho = sat_pres_water(T) / (rho rv T)."""
    return qsat_rho(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], c["rv"], tk, rho)


def _qsat_ice_rho(c, tk, rho):
    return qsat_rho(_exp, c["c1es"], c["c3ies"], c["c4ies"], c["tmelt"], c["rv"], tk, rho)


def _internal_energy(c, tk, qv, qliq, qice, rho, dz):
    qtot = qliq + qice + qv
    cv = c["cvd"] * (1.0 - qtot) + c["cvv"] * qv + c["clw"] * qliq + c["ci"] * qice
    return rho * dz * (cv * tk - qliq * c["lvc"] - qice * c["lsc"])


def _t_from_internal_energy(c, u, qv, qliq, qice, rho, dz):
    qtot = qliq + qice + qv
    cv = (c["cvd"] * (1.0 - qtot) + c["cvv"] * qv + c["clw"] * qliq + c["ci"] * qice) * rho * dz
    return (u + rho * dz * (qliq * c["lvc"] + qice * c["lsc"])) / cv


# --- mo_aes_graupel.f90 process functions (RULE 5 switches through ``sw``) ---
def _pres(sw, c, q, floor=None):
    floor = c["qmin"] if floor is None else floor
    return sw.pres(q > floor, q, floor)


def _absent(sw, c, q, floor=None):
    """``q <= floor`` (hard, literal) / 1 - presence (smooth)."""
    floor = c["qmin"] if floor is None else floor
    if sw.w["presence_width"] == 0:
        return q <= floor
    return not_(_pres(sw, c, q, floor))


def _neg_part(sw, hard, x, scale):
    """``MIN(x, 0)`` / ``MIN(0, x)`` whose hard form is ``hard``: -pos(-x)."""
    return -sw.pos(-hard, -x, scale)


def _clamp_rho(sw, c, x):
    """MIN(rho_mx, MAX(rho_mn, x))."""
    return sw.min(c["rho_mx"], sw.max(c["rho_mn"], x))


def _snow_number(sw, c, t, rho_s):
    pres = _pres(sw, c, rho_s)
    wt = sw.w["temperature_width_K"]
    if wt == 0:
        tc = fmax(fmin(t, c["sn_tmax"]), c["sn_tmin"]) - c["tmelt"]
    else:
        tc = smooth_max_c1(smooth_min_c1(t, c["sn_tmax"], wt), c["sn_tmin"], wt) - c["tmelt"]
    alf = _pow(c["sn_alf_base"], c["sn_xa1"] + tc * (c["sn_xa2"] + tc * c["sn_xa3"]))
    bet = c["sn_xb1"] + tc * (c["sn_xb2"] + tc * c["sn_xb3"])
    n0s = c["sn_n0s3"] * _pow(sw.max(rho_s, c["sn_rho_s_mn"]) / c["ams"], 4.0 - 3.0 * bet) / (alf * alf * alf)
    y = _exp(c["sn_n0s2"] * tc)
    n0smn = sw.max(c["sn_n0s4"] * y, c["sn_n0s5"])
    n0smx = sw.min(c["sn_n0s6"] * y, c["sn_n0s7"])
    return if_(pres, sw.min(n0smx, sw.max(n0smn, n0s)), c["sn_n0s0"] + 0.0 * t)


def _snow_lambda(sw, c, rho_s, ns):
    pres = _pres(sw, c, rho_s)
    lam = _pow(2.0 * c["ams"] * ns / sw.safe(rho_s, pres), c["sl_exp"])
    return if_(pres, lam, c["sl_lmd_0"] + 0.0 * rho_s)


def _vm(sw, c, iqx, rho_x, rho, t):
    x = _clamp_rho(sw, c, rho_x)
    if iqx == "r":
        x = _log(x)
        return c["vm_a_r1"] + x * (c["vm_a_r2"] + x * (c["vm_a_r3"] + x * (c["vm_a_r4"] + x * c["vm_a_r5"]))) \
            * jnp.sqrt(c["rho_00"] / rho)
    if iqx == "i":
        return c["vm_a_i1"] * _pow(x, c["vm_a_i2"]) * _pow(c["rho_00"] / rho, c["vm_b_i"])
    if iqx == "s":
        return (c["vm_a_s1"] * _pow(x, c["vm_a_s2"]) * jnp.sqrt(c["rho_00"] / rho)
                * _pow(_snow_number(sw, c, t, x), c["vm_b_s"]))
    return c["vm_a_g1"] * _pow(x, c["vm_a_g2"]) * jnp.sqrt(c["rho_00"] / rho)


def _precip(sw, c, iqx, zeta, t, flx, vt, q, q_kp1, rho):
    rho_x = q * rho
    flx_eff = rho_x / zeta + 2.0 * flx
    flx_partial = min_tie_first(sw, rho_x * _vm(sw, c, iqx, rho_x, rho, t), flx_eff)
    q_new = zeta * (flx_eff - flx_partial) / ((1.0 + zeta * vt) * rho)
    flx_new = (q_new * rho * vt + flx_partial) * 0.5
    rho_x = (q_new + q_kp1) * 0.5 * rho
    return q_new, flx_new, _vm(sw, c, iqx, rho_x, rho, t)


def _ice_number(sw, c, t, rho):
    return sw.min(c["in_nimax"], c["in_a"] * _exp(c["in_b"] * (c["tmelt"] - t))) / rho


def _ice_mass(sw, c, qi, ni):
    return sw.max(c["m0_ice"], sw.min(qi / ni, c["im_mi_max"]))


def _ice_sticking(sw, c, t, cia):
    m = sw.max(sw.min(_exp(c["is_a"] * (t - c["tmelt"])), c["is_b"]), c["is_eff_min"])
    return sw.max(m, c["is_eff_fac"] * (t - c["is_tcrit"])) * cia


def _deposition_factor(c, t, qvsi):
    x = c["df_cx_rd"] * _pow(t, c["df_b1"])
    return x / (1.0 + c["df_a"] * x * qvsi / (t * t))


def _cloud_to_rain(sw, c, t, rho, qc, qr, nc):
    gate = and_(_pres(sw, c, qc, c["cr_qmin_ac"]), sw.tgt(t > c["tfrz_hom"], t - c["tfrz_hom"]))
    x = _log(_clamp_rho(sw, c, rho * qr))
    ac_kernel = _poly5([c[f"cr_a_ac{i}"] for i in range(1, 6)], x)
    tau = sw.max(c["cr_tau_min"], sw.min(1.0 - qc / sw.safe(qc + qr, gate), c["cr_tau_max"]))
    phi = _pow(tau, c["cr_b"])
    phi = c["cr_a"] * phi * _pow(1.0 - phi, 3.0)
    xau = c["cr_au_kernel"] * _pow(qc * qc / nc, 2.0) * (1.0 + phi / _pow(1.0 - tau, 2.0))
    xac = ac_kernel * qc * qr * _pow(tau / (tau + c["cr_c"]), 4.0)
    return if_(gate, xau + xac, 0.0 * t)


def _cloud_x_ice(sw, c, t, qc, qi, dt):
    c1 = and_(_pres(sw, c, qc), sw.tgt(t < c["tfrz_hom"], c["tfrz_hom"] - t))
    c2 = and_(_pres(sw, c, qi), sw.tgt(t > c["tmelt"], t - c["tmelt"]))
    return if_(c2, -(qi / dt), if_(c1, qc / dt, 0.0 * t))


def _cloud_to_snow(sw, c, t, qc, qs, ns, lam):
    gate = and_(_pres(sw, c, qc), _pres(sw, c, qs), sw.tgt(t > c["tfrz_hom"], t - c["tfrz_hom"]))
    return if_(gate, (c["cs_c_rim"] * ns) * qc * _pow(lam, c["cs_b_rim"]), 0.0 * t)


def _cloud_to_graupel(sw, c, t, rho, qc, qg):
    gate = and_(_pres(sw, c, qc), _pres(sw, c, qg), sw.tgt(t > c["tfrz_hom"], t - c["tfrz_hom"]))
    return if_(gate, c["cg_a_rim"] * qc * _pow(sw.safe(qg * rho, gate), c["cg_b_rim"]), 0.0 * t)


def _subsat(sw, dvsw, qc, qv, qsw):
    """``dvsw + qc <= 0`` (hard, literal); smooth band inside the sub-saturated side
    (``-(dvsw + qc) > 0``), where the evaporation formula holds (NWP l6 form)."""
    return sw.gt("comparison_rel_width", dvsw + qc <= 0.0, -(dvsw + qc), jnp.abs(qv + qc) + jnp.abs(qsw))


def _rain_to_vapor(sw, c, t, rho, qc, qr, dvsw, qv, qsw, dt):
    sub = _subsat(sw, dvsw, qc, qv, qsw)
    gate = and_(_pres(sw, c, qr), sub)
    tc = t - c["tmelt"]
    evap_max = (c["rv_c1"] + tc * (c["rv_c2"] + c["rv_c3"] * tc)) * (-dvsw) / dt
    x = _log(_clamp_rho(sw, c, qr * rho))
    evap = -(_exp(_poly5([c[f"rv_a_ev{i}"] for i in range(1, 6)], x)) * dvsw)
    return if_(gate, sw.min(evap, evap_max), 0.0 * t)


def _rain_to_graupel(sw, c, t, rho, qc, qr, qi, qs, mi, dvsw, qv, qsw, dt):
    pr = _pres(sw, c, qr)
    frz = and_(pr, sw.tgt(t < c["tfrz_rain"], c["tfrz_rain"] - t))
    het = sw.tgt(t > c["tfrz_hom"], t - c["tfrz_hom"])
    sub = _subsat(sw, dvsw, qc, qv, qsw)
    big = sw.cgt(qr > c["rg_c4"] * qc, qr, c["rg_c4"] * qc)
    imm = (_exp(c["rg_c2"] * (c["tfrz_rain"] - t)) - c["rg_c3"]) * (c["rg_a1"] * _pow(sw.safe(qr * rho, pr), c["rg_b1"]))
    v = if_(frz, if_(het, if_(or_(sub, big), imm, 0.0 * t), qr / dt), 0.0 * t)
    ri = and_(_pres(sw, c, qi), pr, _pres(sw, c, qs, c["rg_qs_crit"]))
    return if_(ri, v + c["rg_a2"] * (qi / mi) * _pow(sw.safe(rho * qr, pr), c["rg_b2"]), v)


def _deposition_auto_conversion(sw, c, qi, m_ice, ice_dep, scale):
    tau_inv = c["da_b"] / (_pow(c["da_m0_s"] / m_ice, c["da_b"]) - c["da_xcrit"])
    dep = sw.pos(fmax(0.0, ice_dep), ice_dep, scale)
    return if_(_pres(sw, c, qi), dep * tau_inv, 0.0 * qi)


def _ice_to_snow(sw, c, qi, ns, lam, stick):
    d = qi - c["is2_qi0"]
    au = sw.pos(fmax(0.0, d), d, jnp.abs(qi) + abs(c["is2_qi0"]))
    v = stick * (c["is2_c_iau"] * au + qi * (c["is2_c_agg"] * ns) * _pow(lam, c["is2_b_agg"]))
    return if_(_pres(sw, c, qi), v, 0.0 * qi)


def _ice_to_graupel(sw, c, rho, qr, qg, qi, stick):
    pg, pr = _pres(sw, c, qg), _pres(sw, c, qr)
    v = if_(pg, stick * qi * c["ig_c_agg"] * _pow(sw.safe(rho * qg, pg), c["ig_b_agg"]), 0.0 * qi)
    v = if_(pr, v + c["ig_a"] * qi * _pow(sw.safe(rho * qr, pr), c["ig_b"]), v)
    return if_(_pres(sw, c, qi), v, 0.0 * qi)


def _melt_gate(sw, c, t, dvsw0):
    """t > MAX(tmelt, tmelt - tx dvsw0) = (t > tmelt) AND (t > tmelt - tx dvsw0)."""
    if sw.w["temperature_width_K"] == 0:
        return t > fmax(c["tmelt"], c["tmelt"] - c["tx"] * dvsw0)
    return and_(sw.tgt(None, t - c["tmelt"]), sw.tgt(None, t - (c["tmelt"] - c["tx"] * dvsw0)))


def _snow_to_rain(sw, c, t, p, rho, dvsw0, qs):
    gate = and_(_melt_gate(sw, c, t, dvsw0), _pres(sw, c, qs))
    v = ((c["sr_c1"] / p + c["sr_c2"]) * (t - c["tmelt"] + c["melt_a"] * dvsw0)
         * _pow(sw.safe(qs * rho, gate), c["sr_b"]))
    return if_(gate, v, 0.0 * t)


def _snow_to_graupel(sw, c, t, rho, qc, qs):
    gate = and_(_pres(sw, c, qc), _pres(sw, c, qs), sw.tgt(t > c["tfrz_hom"], t - c["tfrz_hom"]))
    return if_(gate, c["sg_a"] * qc * _pow(sw.safe(qs * rho, gate), c["sg_b"]), 0.0 * t)


def _graupel_to_rain(sw, c, t, p, rho, dvsw0, qg):
    gate = and_(_melt_gate(sw, c, t, dvsw0), _pres(sw, c, qg))
    v = ((c["gr_c1"] / p + c["gr_c2"]) * (t - c["tmelt"] + c["melt_a"] * dvsw0)
         * _pow(sw.safe(qg * rho, gate), c["gr_b"]))
    return if_(gate, v, 0.0 * t)


def _ice_deposition_nucleation(sw, c, t, qc, qi, ni, dvsi, qv, qvsi, dt):
    het2 = and_(sw.tgt(t < c["tfrz_het2"], c["tfrz_het2"] - t),
                sw.gt("comparison_rel_width", dvsi > 0.0, dvsi, jnp.abs(qv) + jnp.abs(qvsi)))
    het1 = and_(sw.tle(t <= c["tfrz_het1"], t - c["tfrz_het1"]), _pres(sw, c, qc))
    gate = and_(_absent(sw, c, qi), or_(het2, het1))
    pos = sw.pos(fmax(0.0, dvsi), dvsi, jnp.abs(qv) + jnp.abs(qvsi))
    return if_(gate, sw.min(c["m0_ice"] * ni, pos) / dt, 0.0 * t)


def _vapor_x_ice(sw, c, qi, mi, eta, dvsi, qv, qvsi, rho, dt):
    pref = (c["vi_a"] * eta) * rho * qi * _pow(mi, c["vi_b"])
    v = pref * dvsi
    if sw.w["comparison_rel_width"] == 0:
        v = if_(v > 0.0, sw.min(v, dvsi / dt), sw.max(sw.max(v, dvsi / dt), -(qi / dt)))
    else:   # each branch only on its own side (NWP dep_pos / dep_neg): both vanish at dvsi = 0
        scale = jnp.abs(qv) + jnp.abs(qvsi)
        up = sw.gt("comparison_rel_width", None, dvsi, scale)
        down = sw.gt("comparison_rel_width", None, -dvsi, scale)
        v = if_(up, sw.min(v, dvsi / dt), 0.0 * v) + if_(down, sw.max(sw.max(v, dvsi / dt), -(qi / dt)), 0.0 * v)
    return if_(_pres(sw, c, qi), v, 0.0 * qi), jnp.abs(pref) * (jnp.abs(qv) + jnp.abs(qvsi))


def _vapor_x_snow(sw, c, t, p, rho, qs, ns, lam, eta, ice_dep, dvsw, dvsi, dvsw0, qv, qvsi, qsw0, qsw, dt):
    pref = (c["vs_cnx"] * ns * eta / rho) * (c["vs_a0"] + c["vs_a1"] * _pow(lam, c["vs_a2"]))
    cold = pref * dvsi / (lam * lam + c["vs_eps"])
    sat_scale = pref * (jnp.abs(qv) + jnp.abs(qvsi)) / (lam * lam + c["vs_eps"])
    up = sw.gt("comparison_rel_width", cold > 0.0, dvsi, jnp.abs(qv) + jnp.abs(qvsi))
    cold = if_(up, sw.min(cold, dvsi / dt - ice_dep), cold)
    cold = if_(_absent(sw, c, qs, c["vs_qs_lim"]), _neg_part(sw, fmin(cold, 0.0), cold, sat_scale), cold)
    qsr = _pow(sw.safe(qs * rho, _pres(sw, c, qs)), c["vs_b"])
    neg0 = _neg_part(sw, fmin(0.0, dvsw0), dvsw0, jnp.abs(qv) + jnp.abs(qsw0))
    melt = (c["vs_c1"] / p + c["vs_c2"]) * neg0 * qsr
    evap = (c["vs_c3"] + c["vs_c4"] * p) * dvsw * qsr
    mw = sw.tgt(t > (c["tmelt"] - c["tx"] * dvsw0), t - (c["tmelt"] - c["tx"] * dvsw0))
    warm = if_(mw, melt, evap)
    cw = sw.tgt(t < c["tmelt"], c["tmelt"] - t)
    v = sw.max(if_(cw, cold, warm), -(qs / dt))
    scale = if_(cw, sat_scale, if_(mw, jnp.abs(c["vs_c1"] / p + c["vs_c2"]) * qsr * (jnp.abs(qv) + jnp.abs(qsw0)),
                                   jnp.abs(c["vs_c3"] + c["vs_c4"] * p) * qsr * (jnp.abs(qv) + jnp.abs(qsw))))
    return if_(_pres(sw, c, qs), v, 0.0 * t), scale


def _vapor_x_graupel(sw, c, t, p, rho, qg, dvsw, dvsi, dvsw0, qv, qvsi, qsw0, qsw, dt):
    a = [c[f"vg_a{i}"] for i in range(1, 9)]
    qgr = _pow(sw.safe(qg * rho, _pres(sw, c, qg)), c["vg_b"])
    cold = (a[0] + a[1] * t + a[2] / p + a[3] * p) * dvsi * qgr
    neg0 = _neg_part(sw, fmin(0.0, dvsw0), dvsw0, jnp.abs(qv) + jnp.abs(qsw0))
    melt = (a[4] + a[5] * p) * neg0 * qgr
    evap = (a[6] + a[7] * p) * dvsw * qgr
    mw = sw.tgt(t > (c["tmelt"] - c["tx"] * dvsw0), t - (c["tmelt"] - c["tx"] * dvsw0))
    cw = sw.tgt(t < c["tmelt"], c["tmelt"] - t)
    v = sw.max(if_(cw, cold, if_(mw, melt, evap)), -(qg / dt))
    scale = qgr * if_(cw, jnp.abs(a[0] + a[1] * t + a[2] / p + a[3] * p) * (jnp.abs(qv) + jnp.abs(qvsi)),
                      if_(mw, jnp.abs(a[4] + a[5] * p) * (jnp.abs(qv) + jnp.abs(qsw0)),
                          jnp.abs(a[6] + a[7] * p) * (jnp.abs(qv) + jnp.abs(qsw))))
    return if_(_pres(sw, c, qg), v, 0.0 * t), scale


def _any_present(sw, c, *qs):
    """``MAX(q1, q2, ...) > qmin`` (hard, literal) / OR of the presences (smooth)."""
    if sw.w["presence_width"] == 0:
        return fmax(*qs) > c["qmin"]
    out = _pres(sw, c, qs[0])
    for q in qs[1:]:
        out = or_(out, _pres(sw, c, q))
    return out


def _split(sw, x, scale):
    """``(-MIN(x, 0), MAX(x, 0))`` of an exchange rate (graupel_run's sign split)."""
    return sw.pos(-fmin(x, 0.0), -x, scale), sw.pos(fmax(x, 0.0), x, scale)


# sx2x index order of mo_aes_graupel: lqr=1, lqi=2, lqs=3, lqg=4, lqc=5, lqv=6
_IDX = ("r", "i", "s", "g", "c", "v")
_QX_IND = ("v", "c", "r", "s", "i", "g")      # qx_ind: the limiter / update loop order
_QP_IND = ("r", "i", "s", "g")                # qp_ind: the precipitating species


def _fsum(vals):
    """gfortran SUM: 0.0 + a1 + a2 + ... in index order."""
    out = 0.0
    for v in vals:
        out = out + v
    return out


def _cell(sw, c, dt, cia, nc, x):
    """graupel_run's per-cell block (mo_aes_graupel.f90:233-330): rates, limiter, update."""
    t, p, rho = x["t"], x["p"], x["rho"]
    q = {k: x[f"q{k}"] for k in ("v", "c", "i", "r", "s", "g")}
    qv, qc, qi, qr, qs, qg = q["v"], q["c"], q["i"], q["r"], q["s"], q["g"]
    zero = jnp.zeros_like(t)
    sig = _any_present(sw, c, qs, qi, qg)
    qsw = _qsat_rho(c, t, rho)
    dvsw = qv - qsw
    qvsi = _qsat_ice_rho(c, t, rho)
    dvsi = qv - qvsi
    n_snow = _snow_number(sw, c, t, rho * qs)
    l_snow = _snow_lambda(sw, c, rho * qs, n_snow)
    s = {}
    s["c", "r"] = _cloud_to_rain(sw, c, t, rho, qc, qr, nc)
    s["r", "v"] = _rain_to_vapor(sw, c, t, rho, qc, qr, dvsw, qv, qsw, dt)
    cxi = _cloud_x_ice(sw, c, t, qc, qi, dt)
    s["i", "c"], s["c", "i"] = _split(sw, cxi, (qc + qi) / dt)
    s["c", "s"] = _cloud_to_snow(sw, c, t, qc, qs, n_snow, l_snow)
    s["c", "g"] = _cloud_to_graupel(sw, c, t, rho, qc, qg)
    # IF (t < tmelt): cold branch (:255-276); ELSE (:277-283)
    cold = sw.tgt(t < c["tmelt"], c["tmelt"] - t)
    n_ice = _ice_number(sw, c, t, rho)
    m_ice = _ice_mass(sw, c, qi, n_ice)
    x_ice = _ice_sticking(sw, c, t, cia)
    eta_c = _deposition_factor(c, t, qvsi)
    vxi, vxi_scale = _vapor_x_ice(sw, c, qi, m_ice, eta_c, dvsi, qv, qvsi, rho, dt)
    iv_c, vi_c = _split(sw, vxi, vxi_scale)
    ice_dep_c = sw.min(vi_c, dvsi / dt)
    is_c = (_deposition_auto_conversion(sw, c, qi, m_ice, ice_dep_c, jnp.abs(vi_c) + jnp.abs(dvsi / dt))
            + _ice_to_snow(sw, c, qi, n_snow, l_snow, x_ice))
    ig_c = _ice_to_graupel(sw, c, rho, qr, qg, qi, x_ice)
    sg_c = _snow_to_graupel(sw, c, t, rho, qc, qs)
    rg_c = _rain_to_graupel(sw, c, t, rho, qc, qr, qi, qs, m_ice, dvsw, qv, qsw, dt)
    nuc = _ice_deposition_nucleation(sw, c, t, qc, qi, n_ice, dvsi, qv, qvsi, dt)
    cs_sig = and_(cold, sig)
    s["v", "i"] = if_(cold, if_(sig, vi_c, zero) + nuc, zero)
    s["i", "v"] = if_(cs_sig, iv_c, zero)
    s["i", "s"] = if_(cs_sig, is_c, zero)
    s["i", "g"] = if_(cs_sig, ig_c, zero)
    s["s", "g"] = if_(cs_sig, sg_c, zero)
    s["r", "g"] = if_(cs_sig, rg_c, zero)
    eta = if_(cs_sig, eta_c, zero)
    ice_dep = if_(cs_sig, ice_dep_c, zero)
    s["c", "r"] = if_(cold, s["c", "r"], s["c", "r"] + s["c", "s"] + s["c", "g"])
    s["c", "s"] = if_(cold, s["c", "s"], zero)
    s["c", "g"] = if_(cold, s["c", "g"], zero)
    # IF (is_sig_present) (:284-295)
    qsw0 = _qsat_rho(c, c["tmelt"], rho)
    dvsw0 = qv - qsw0
    vxs, vxs_scale = _vapor_x_snow(sw, c, t, p, rho, qs, n_snow, l_snow, eta, ice_dep, dvsw, dvsi,
                                   dvsw0, qv, qvsi, qsw0, qsw, dt)
    sv, vs = _split(sw, vxs, vxs_scale)
    vxg, vxg_scale = _vapor_x_graupel(sw, c, t, p, rho, qg, dvsw, dvsi, dvsw0, qv, qvsi, qsw0, qsw, dt)
    gv, vg = _split(sw, vxg, vxg_scale)
    s["s", "v"], s["v", "s"] = if_(sig, sv, zero), if_(sig, vs, zero)
    s["g", "v"], s["v", "g"] = if_(sig, gv, zero), if_(sig, vg, zero)
    s["s", "r"] = if_(sig, _snow_to_rain(sw, c, t, p, rho, dvsw0, qs), zero)
    s["g", "r"] = if_(sig, _graupel_to_rain(sw, c, t, p, rho, dvsw0, qg), zero)
    # sink limiter (:296-307), in qx_ind order (rows are independent)
    row = {a: [s.get((a, b), zero) for b in _IDX] for a in _IDX}
    sink = {}
    for a in _QX_IND:
        tot = _fsum(row[a])
        stot = q[a] / dt
        if sw.diff:
            # Every row is limited by stot / smooth MAX(stot, tot) <= stot / tot, so a donor never
            # gives more than it holds, and the sink is the row sum for every species (the rows
            # already carry the sig weight).  The hard form limits only IF tot > stot, and its
            # i/s/g rows are exactly 0 when sig is false.  A blended limiter, a sig-gated sink and
            # a clip of the overdrawn donor created water (review round 1, votes V17, V18).
            den = sw.max(stot, tot)
            ok = (den > 0.0) & nonzero(_pres(sw, c, q[a]))
            f = jnp.where(ok, stot / jnp.where(ok, den, 1.0), 1.0)
            row[a] = [e * f for e in row[a]]
            sink[a] = _fsum(row[a])
            continue
        on = True if a in ("c", "v", "r") else sig
        lim = and_(on, tot > stot, _pres(sw, c, q[a]))
        scaled = [e * stot / tot for e in row[a]]
        row[a] = [if_(lim, e1, e0) for e1, e0 in zip(scaled, row[a])]
        sink[a] = if_(on, _fsum(row[a]), zero)
    # update (:308-330); differentiable mode: no MAX(0, q), the limiter keeps q >= 0 to
    # round-off and the smooth clip removed water (vote V19)
    out, dq = {}, {}
    for b in _QX_IND:
        dq[b] = _fsum([row[a][_IDX.index(b)] for a in _IDX]) - sink[b]
        new = q[b] + dq[b] * dt
        out[b] = new if sw.diff else fmax(0.0, new)
    qice = out["s"] + out["i"] + out["g"]
    qliq = out["c"] + out["r"]
    qtot = out["v"] + qice + qliq
    cv = c["cvd"] + c["cvv_m_cvd"] * qtot + c["clw_m_cvv"] * qliq + c["ci_m_cvv"] * qice
    t_new = t + dt * ((dq["c"] + dq["r"]) * (c["lvc"] - c["clw_m_cvv"] * t)
                      + (dq["i"] + dq["s"] + dq["g"]) * (c["lsc"] - c["ci_m_cvv"] * t)) / cv
    return t_new, out


def _active(sw, c, t, rho, qv, qc, qr, qs, qi, qg):
    """Phase 1 test (:205-214) on the input state."""
    qsi = _qsat_ice_rho(c, t, rho)
    nuc = and_(sw.tgt(t < c["tfrz_het2"], c["tfrz_het2"] - t), sw.cgt(qv > qsi, qv, qsi))
    return or_(_any_present(sw, c, qc, qr, qs, qi, qg), nuc)


def icon_aes_graupel(fields: AesGraupelFields, consts: dict, *, dt, cia, iv_start: int, iv_end: int,
                     k_start: int, widths: dict) -> AesGraupelFields:
    """``mo_aes_graupel.f90::graupel_run`` (hard form at :data:`ICON_AES_GRAUPEL_HARD_LIMIT`).

    ``consts`` = :func:`icon_aes_graupel_constants`; ``dt``, ``cia`` may be traced;
    ``iv_start``/``iv_end``/``k_start`` (static) 0-based, ``iv_end`` exclusive; ``widths``
    (static) the RULE 5 widths.  Returns every array updated as the Fortran leaves it."""
    if set(widths) != set(SWITCH_WIDTH_FIELDS):
        raise ValueError(f"icon_aes_graupel: widths must name exactly {SWITCH_WIDTH_FIELDS}, got {sorted(widths)}")
    for k, v in widths.items():
        validate_smoothing_width(f"icon_aes_graupel widths[{k!r}]", v)
    sw = Switches(widths)
    f = fields
    ncol, nlev = f.t.shape
    if not (0 <= iv_start <= ncol and 0 <= iv_end <= ncol and 0 <= k_start <= nlev):
        raise ValueError(f"icon_aes_graupel: bounds iv [{iv_start}, {iv_end}) k [{k_start}, {nlev}) "
                         f"outside [{ncol}, {nlev}]")
    dts = {jnp.asarray(a).dtype for a in f if a is not None}
    if len(dts) != 1:
        raise ValueError(f"icon_aes_graupel: mixed dtypes {sorted(map(str, dts))}; cast the inputs to one dtype")
    if iv_start >= iv_end or k_start >= nlev:
        return f
    c = consts
    cols = jnp.arange(ncol)
    colm = (cols >= iv_start) & (cols < iv_end)
    levm = jnp.arange(nlev) >= k_start
    cell = colm[:, None] & levm[None, :]
    nc = f.qnc[iv_start]
    q_in = dict(v=f.qv, c=f.qc, i=f.qi, r=f.qr, s=f.qs, g=f.qg)

    # phase 1 + 2: active cells, independent
    act = and_(cell, _active(sw, c, f.t, f.rho, f.qv, f.qc, f.qr, f.qs, f.qi, f.qg))
    x = dict(t=f.t, p=f.p, rho=f.rho, **{f"q{k}": v for k, v in q_in.items()})
    t2, q2n = _cell(sw, c, dt, cia, nc, x)
    t2 = if_(act, t2, f.t)
    q2 = {k: if_(act, q2n[k], q_in[k]) for k in q_in}

    # kmin: first level (from k_start down) holding each precipitating species, input state
    def cum_or(w):
        w = and_(levm[None, :], w)
        if w.dtype == jnp.bool_:
            return jnp.cumsum(w, axis=1) > 0
        return 1.0 - jnp.cumprod(1.0 - w, axis=1)
    seen = {k: cum_or(_pres(sw, c, q_in[k])) for k in _QP_IND}
    seen_any = cum_or(_any_present(sw, c, *[q_in[k] for k in _QP_IND])) if sw.w["presence_width"] == 0 \
        else 1.0 - (1.0 - seen["r"]) * (1.0 - seen["i"]) * (1.0 - seen["s"]) * (1.0 - seen["g"])

    # phase 3: sedimentation, top to bottom
    kp1 = jnp.minimum(jnp.arange(nlev) + 1, nlev - 1)
    tr = lambda a: jnp.swapaxes(a, 0, 1)   # noqa: E731  [nlev, ncol] for the scan
    xs = dict(k=jnp.arange(nlev), t=tr(t2), t_kp1=tr(t2[:, kp1]), qv=tr(q2["v"]), qc=tr(q2["c"]),
              rho=tr(f.rho), dz=tr(f.dz), pflx=tr(f.pflx), g=tr(seen_any),
              **{f"q{k}": tr(q2[k]) for k in _QP_IND}, **{f"q{k}_kp1": tr(q2[k][:, kp1]) for k in _QP_IND},
              **{f"seen{k}": tr(seen[k]) for k in _QP_IND})
    zc = jnp.zeros((ncol,), t2.dtype)
    pr0 = {"r": f.prr_gsp, "i": f.pri_gsp, "s": f.prs_gsp, "g": f.prg_gsp}
    carry0 = dict(eflx=zc, pre=jnp.where(colm, 0.0, f.pre_gsp).astype(t2.dtype),
                  **{f"p{k}": jnp.where(colm, 0.0, pr0[k]).astype(t2.dtype) for k in _QP_IND},
                  **{f"vt{k}": zc for k in _QP_IND})

    def level(carry, xk):
        k, g, t, rho, dz = xk["k"], xk["g"], xk["t"], xk["rho"], xk["dz"]
        run = and_(colm & (k >= k_start), g)
        qs_ = {s_: xk[f"q{s_}"] for s_ in _QP_IND}
        qliq = xk["qc"] + qs_["r"]
        qice = qs_["s"] + qs_["i"] + qs_["g"]
        e_int = _internal_energy(c, t, xk["qv"], qliq, qice, rho, dz) + carry["eflx"]
        zeta = dt / (2.0 * dz)
        new = dict(carry)
        qn = {}
        for s_ in _QP_IND:
            on = and_(run, xk[f"seen{s_}"])
            q1, p1, v1 = _precip(sw, c, s_, zeta, t, carry[f"p{s_}"], carry[f"vt{s_}"], qs_[s_],
                                 xk[f"q{s_}_kp1"], rho)
            qn[s_] = if_(on, q1, qs_[s_])
            new[f"p{s_}"] = if_(on, p1, carry[f"p{s_}"])
            new[f"vt{s_}"] = if_(on, v1, carry[f"vt{s_}"])
        pflx = new["ps"] + new["pi"] + new["pg"]
        eflx = dt * (new["pr"] * (c["clw"] * t - c["cvd"] * xk["t_kp1"] - c["lvc"])
                     + pflx * (c["ci"] * t - c["cvd"] * xk["t_kp1"] - c["lsc"]))
        pflx = pflx + new["pr"]
        qliq = xk["qc"] + qn["r"]
        qice = qn["s"] + qn["i"] + qn["g"]
        t_new = _t_from_internal_energy(c, e_int - eflx, xk["qv"], qliq, qice, rho, dz)
        new["eflx"] = if_(run, eflx, carry["eflx"])
        new["pre"] = if_(and_(run, k == nlev - 1), eflx / dt, carry["pre"])
        y = dict(t=if_(run, t_new, t), pflx=if_(run, pflx, xk["pflx"]), **{f"q{s_}": qn[s_] for s_ in _QP_IND})
        return new, y

    carry, ys = jax.lax.scan(level, carry0, xs)
    return f._replace(
        t=tr(ys["t"]), qv=q2["v"], qc=q2["c"], qi=tr(ys["qi"]), qr=tr(ys["qr"]), qs=tr(ys["qs"]),
        qg=tr(ys["qg"]), pflx=tr(ys["pflx"]), prr_gsp=carry["pr"], pri_gsp=carry["pi"],
        prs_gsp=carry["ps"], prg_gsp=carry["pg"], pre_gsp=carry["pre"])


def icon_aes_graupel_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt: float,
    config: IconAesGraupelConfig = IconAesGraupelConfig(),
) -> MicrophysicsOutput:
    """The ``microphysics="icon_aes_graupel"`` backend: ICON's ``cloud_mig``
    (mo_cloud_mig.f90:108-235) -- saturation adjustment -> ``graupel_run`` ->
    saturation adjustment -> tendencies.

    Both adjustments are the repo's :func:`_warm_rain.saturation_adjustment_gsam`
    (user decision 2026-12-15: ICON's AES ``saturation_adjustment`` is not ported),
    with ``config.gsam_satadj_*``; graupel runs with ``config.cia``, ``qnc`` =
    ``cloud_num`` (50e6, mo_cloud_mig.f90:21), all columns and levels, and
    :func:`icon_aes_graupel_widths` of ``config``.  Tendencies as cloud_mig:
    ``(new - old) * (1/dt)``, the species' ``MAX(., -q/dt)`` (at the default widths
    the positive part of the new state, band ``|q| + |new - q|``).  Precipitation =
    rain + ice + snow + graupel surface rates (AES ``pr = rsfl + ssfl``),
    ``precip_frozen`` = ice + snow + graupel; graupel's ``pre_gsp`` (energy flux of
    the precipitation, AES ``ufcs``) is not returned (no slot in MicrophysicsOutput).
    ``hydrometeors.N_*`` and ``p_half`` are not read.  ``dz``, ``p_full``, ``rho`` are
    cast to ``T.dtype``.

    KNOWN DIFFERENCE vs ICON's cloud_mig (measured in ``port/RULES.md``): ICON's
    adjustment holds the density and the internal energy fixed (``cvd``, ``qsat_rho``,
    rain and ice in the heat capacity), the repo's the pressure and ``c_pd`` (with a
    ``p < 5000 Pa`` gate ICON does not have); graupel itself heats at constant volume
    (ICON's), so the call mixes cp and cv heating.
    """
    del p_half
    dz, p_full, rho = (jnp.asarray(x, T.dtype) for x in (dz, p_full, rho))
    widths = icon_aes_graupel_widths(config)
    sw = Switches(widths)
    sat = dict(excess_sharpness=config.gsam_satadj_excess_sharpness,
               qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
               p_min_width_pa=config.gsam_satadj_p_min_width_pa)
    t1, qv1, qc1 = saturation_adjustment_gsam(T, q_v, hydrometeors.q_c, p_full, **sat)
    ncol = T.shape[0]
    z1 = jnp.zeros((ncol,), T.dtype)
    fields = AesGraupelFields(
        dz=dz, t=t1, p=p_full, rho=rho, qv=qv1, qc=qc1, qi=hydrometeors.q_i, qr=hydrometeors.q_r,
        qs=hydrometeors.q_s, qg=hydrometeors.q_g, qnc=jnp.full((ncol,), _AES_CLOUD_NUM, T.dtype),
        prr_gsp=z1, pri_gsp=z1, prs_gsp=z1, prg_gsp=z1, pflx=jnp.zeros_like(T), pre_gsp=z1)
    g = icon_aes_graupel(fields, icon_aes_graupel_constants(), dt=dt, cia=config.cia, iv_start=0,
                         iv_end=ncol, k_start=0, widths=widths)
    t2, qv2, qc2 = saturation_adjustment_gsam(g.t, g.qv, g.qc, p_full, **sat)
    zdtr = 1.0 / dt
    old = dict(v=q_v, c=hydrometeors.q_c, i=hydrometeors.q_i, r=hydrometeors.q_r, s=hydrometeors.q_s,
               g=hydrometeors.q_g)
    new = dict(v=qv2, c=qc2, i=g.qi, r=g.qr, s=g.qs, g=g.qg)
    tend = {}
    for k in old:
        if sw.diff:   # no MAX(-q/dt) clip: graupel keeps q >= 0 to round-off (vote V19)
            tend[k] = (new[k] - old[k]) * zdtr
        else:
            tend[k] = fmax((new[k] - old[k]) * zdtr, -old[k] * zdtr)
    frozen = g.pri_gsp + g.prs_gsp + g.prg_gsp
    z2 = jnp.zeros_like(T)
    return MicrophysicsOutput(
        dT_dt=(t2 - T) * zdtr, dq_v_dt=tend["v"], dq_c_dt=tend["c"], dq_r_dt=tend["r"],
        dq_i_dt=tend["i"], dq_s_dt=tend["s"], dq_g_dt=tend["g"], dN_c_dt=z2, dN_r_dt=z2, dN_i_dt=z2,
        precipitation=g.prr_gsp + frozen, precip_frozen=frozen,
    )
