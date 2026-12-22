"""ICON two-moment (Seifert-Beheng) microphysics: the whole ``two_moment_mcrph`` call.

Port of ICON release-2026.10 ``mo_2mom_mcrph_driver.f90::two_moment_mcrph`` as the NWP
``inwp_gscp = 4`` call runs it (``mo_nwp_gscp_interface.f90:568``: ``l_cv = .TRUE.``,
``ithermo_water = 0``, no prognostic CCN / IN / liquid-on-ice, no TKE), with the
default configuration ``cfg_2mom_default`` (``i2mom_solver = 1`` semi-implicit
sedimentation of rain, ice, snow, graupel and hail with per-level ``clouds_twomoment``;
``cloud_type = 2673``: Segal-Khain CCN activation ``ccn_activation_sk_4d`` with
``ccn_type = 7``, Phillips (2010) + KHL06 ice nucleation, SB2001 warm rain;
``iicephase = 1``: cloud freezing, vapour deposition, ice/snow/graupel/hail collection,
graupel -> hail wet-growth conversion, riming with Hallett-Mossop splinters and enhanced
melting, rain freezing, melting and evaporation of melting ice; no shedding,
``itype_shedding_gh = 0``).  :func:`icon_2mom` is the kernel; the init-time state
(particle types, coefficients, lookup tables) is ``_icon_2mom_tables`` (stage S2).
The ``seifert_beheng.py`` ICON variant carries the optional hail, graupel and
snow moments and activated-IN number, as documented in the stage S7 evidence.

Units are ICON-native (vote V8): specific contents [kg/kg] and specific numbers [1/kg]
in and out, densities inside (``prepare_twomoment`` / ``post_twomoment``).  Arrays are
``(ncol, nlev)`` with level 0 at the TOP (ICON order); ``hhl`` and ``w`` are on half
levels ``(ncol, nlev + 1)``.

Hard form: matches the compiled ICON bitwise in x64 under the oracle recipe (glibc
``exp`` / ``log`` / ``pow`` / ``tanh`` hooks, XLA ISA capped at SSE4_2, algsimp off;
``port/RULES.md``), every process, the sedimentation and the whole call, with
``widths=ICON_2MOM_HARD_LIMIT``.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, stage S6, votes V80-V93 in ``port/RULES.md``):
``icon_2mom_widths(Icon2momConfig())``, the five width fields and values of the ICON graupel
ports (``icon_switches``; width 0 = the literal hard expression):

* ``presence_width`` (1e-9, absolute, units of the tested quantity): q > floor tests on the
  density-unit contents (q_crit, nuc_eps, q_crit_c, q_crit_r, q_crit_ii, q_crit_fr, wg_qw_min,
  0), number floors (n < defn_eps, n > 0; V82), rate tests (rime rates > 0, j_het >= j_min,
  |qv - qsat_i| > eps, sum tau < eps, D_trenn > 0; V84), the prepare / exit number zeroing and
  the ninact relaxation (q_i == 0), the single-term MAX(x, 0) / MIN(x, 0) (V83) incl. the
  driver's entry clip of negative q_r, q_i, q_s, q_g, q_h (V87);
* ``temperature_width_K`` (0.1 K): every T threshold (T_0, T_nuc, T_nuc_min, T_hom, -30 / -50 C,
  T_f, tmax_gr_rime, tcoll_gg_wet, snow instant melting, the D_min table's outer arms, V86) and
  the Hallett-Mossop factor clamps (C1 clamp of T, as the graupel snow-N0 clamp);
* ``limiter_rel_width`` (0.01): every MIN/MAX between two quantities (mean-mass clamps, size
  limits, sinks limited by the reservoir, fall-speed bounds); the sedimentation MIN keeps its
  first operand at the 0 == 0 tie (V89);
* ``positive_part_rel_width`` (0.01): multi-term MAX(0, a - b) clips, scale |a| + |b|
  (activation and nucleation numbers, rain terminal velocity, melting rates and numbers,
  deposition number floors, j_het); implicit_time's MAX(0, .) via ``clip_q`` (exact whenever
  both terms are >= 0, V89);
* ``comparison_rel_width`` (0.01): a > b between traced quantities (e_d vs e_sat for every
  supersaturation sign test, diameters vs critical diameters, dep_rate >= rime rates, ni / ninact
  vs their caps, ssi vs scr, w > w_pre, w > 0 with scale |w| + wcb_min, x_i > x_c,max).

Kept exact (state-independent, or C0 by vote): grid-geometry selections (bottom level, CCN
height profile), table lookups (FLOOR index + piecewise-linear interpolation, location clamps,
the upper incomplete gamma's MAX(., 0) floor: C0, V85), the mue6 switch of rain evaporation (C1
by construction, V88), and the clouds_twomoment_implicit / exit clips (cannot bind at any width,
V87).  Smooth gates are one-sided (weight > 0 only where ICON's condition holds, except the
``q < floor`` complements, whose ramp lies on the present side). Complementary arms keep
weights that sum to the parent's. Differentiable mode also replaces log / division /
sqrt arguments where their weight is exactly 0 (forward-identical: KHL ssi -> 2, w -> 1;
qv - qsat_i, sum tau, D_trenn, the large-rain arm of rain_freeze -> 1).

KNOWN DIFFERENCES (smooth default vs ICON)
------------------------------------------
The stage S6 evidence in ``.physics-validator/icon_oracle/sb2m/port/RULES.md`` and
``tests/atmosphere/microphysics/unit/icon_2mom_smooth_gaps.json`` records the gaps
over four fixture sets. For each output and column, the metric is
``max|soft-hard| / fixture max|hard|``. Each per-width maximum uses one width
at its default and the other four at zero. Setting the named field to zero
restores that class's hard expressions. Setting all five to zero
(``ICON_2MOM_HARD_LIMIT``) recovers the bitwise ICON result under the oracle recipe.

* ``presence_width`` has a maximum gap of 0.462. The absolute 1e-9 band for
  ``_entry_clip`` and ``_pos0`` changes values in ``0 < q < width`` that ICON's
  hard positive part preserves. At the default the entry clip is a water sink
  for positive trace condensate, bounded by ``4/27 * presence_width`` per
  species per call. The removed amount ``x * (1 - t)**2``, with ``t = x / w``
  and ``w = presence_width``, peaks at ``x = w/3``. Closure uses ``W`` after
  the entry clip. The band is wider than the 1e-15 cloud values implicated in
  the 30 s warm fixture's gap.
* ``temperature_width_K`` has a maximum gap of 4.81. In the mixed-phase
  30 s fixture, a level within 0.1 K of a threshold retains ice that ICON
  converts to snow.
* ``limiter_rel_width`` has a maximum gap of 4.99e-3.
* ``positive_part_rel_width`` has a maximum gap of 2.71e-6.
* ``comparison_rel_width`` has a maximum gap of 0.462. The CCN activation
  growth test in the warm fixtures compares two values at the 1e-15
  ``qc`` floor that differ by 1 ULP. ICON's hard comparison activates CCN,
  while the smooth comparison gives the activation nearly zero weight.

With all widths at their defaults, the maximum gap is 4.81.
With ``luse_mu_Dm_rain``, ICON switches to fixed shape at the cloud threshold.
The port blends the shapes immediately below it over ``presence_width``.
Isolating that gate gives peak normalized output gaps of 8.62e-10 on the
natural bank and 5.97e-3 on the targeted bank, including both solvers' rain
speed routines. Set ``presence_width=0`` for the hard gate. See the rem-a
smooth gaps bank for combined-width gaps, including inherited rain switches.
``test_column_water_closure`` verifies closure within ``1e-12 * W`` at the
default and hard limit, where ``W`` is the initial column water after entry
clipping. The batched path requires all five widths to be nonzero and all
constants to be scalar. Mixed hard and smooth widths use the unbatched path.

References: Seifert & Beheng (2001, Atmos. Res.; 2006, Meteorol. Atmos. Phys.);
Seifert (2008, J. Atmos. Sci.); Segal & Khain (2006, JGR); Phillips et al. (2008, 2010,
J. Atmos. Sci.); Kaercher, Hendricks & Lohmann (2006, JGR).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
# The setup helpers in turn use this module's replaceable libm primitives.
from . import _icon_2mom_setup_ext as _setup_ext
from legoesm.atmosphere.physics.microphysics._icon_2mom_nuc_alt import (
    ccn_activation_hdcp2, ice_nucleation_het_hdcp2,
)
import legoesm.atmosphere.physics.microphysics._icon_2mom_warm_alt as _warm_alt
from legoesm.atmosphere.physics.microphysics._icon_2mom_sedi_explicit import sedimentation_explicit
import legoesm.atmosphere.physics.microphysics._icon_2mom_tables as _t2  # sibling S2 tables
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, Switches, and_, clip_q, fmax, fmin, if_, min_tie_first, nonzero, not_, or_,
    switch_widths)
from legoesm.core.smooth import positive_part_rel, smooth_max_c1, smooth_min_c1

__physics_contract__ = {
    "summary": (
        "ICON 2-moment Seifert-Beheng microphysics, whole two_moment_mcrph call (NWP "
        "inwp_gscp=4 default config): Segal-Khain CCN activation, default numbers, Phillips "
        "(2010) + KHL06 ice nucleation, cloud freezing, vapour deposition, ice/snow/graupel/hail "
        "collection, wet-growth graupel->hail conversion, riming (Hallett-Mossop, enhanced "
        "melting), rain freezing, melting, evaporation of melting ice, SB2001 warm rain, "
        "Seifert (2008) rain evaporation, size limits, semi-implicit sedimentation of all five "
        "precipitating species with per-level microphysics, latent heating at constant volume."
    ),
    "inputs": {"tk": "K", "qv": "kg/kg", "qc": "kg/kg", "qnc": "1/kg", "qr": "kg/kg",
               "qnr": "1/kg", "qi": "kg/kg", "qni": "1/kg", "qs": "kg/kg", "qns": "1/kg",
               "qg": "kg/kg", "qng": "1/kg", "qh": "kg/kg", "qnh": "1/kg", "ninact": "1/kg",
               "rho": "kg/m^3", "pres": "Pa", "dz": "m", "hhl": "m",
               "w": "m/s", "tke": "m^2/s^2", "turb_len": "m", "dt": "s", "qrsflux": "kg/m^2/s"},
    "outputs": {"tk": "K", "qv": "kg/kg", "qc": "kg/kg", "qnc": "1/kg", "qr": "kg/kg",
               "qnr": "1/kg", "qi": "kg/kg", "qni": "1/kg", "qs": "kg/kg", "qns": "1/kg",
               "qg": "kg/kg", "qng": "1/kg", "qh": "kg/kg", "qnh": "1/kg", "ninact": "1/kg",
               "prec_r": "kg/m^2/s", "prec_i": "kg/m^2/s",
                "prec_s": "kg/m^2/s", "prec_g": "kg/m^2/s", "prec_h": "kg/m^2/s",
                "qrsflux": "kg/m^2/s", "rain_flux_now": "kg/m^2/s", "ice_flux_now": "kg/m^2/s",
                "snow_flux_now": "kg/m^2/s", "graupel_flux_now": "kg/m^2/s",
                "hail_flux_now": "kg/m^2/s"},
    "sign_convention": (
        "level 0 = model top, z up; prec_x >= 0 is the mass flux of species x out of the "
        "lowest level. dT = -L_s/c_vd dq_v + (L_v - L_s)/c_vd dq_liq, q_liq = q_c + q_r (ICON "
        "lconstant_lh, l_cv). Column water sum(rho dz (q_v + q_c + q_r + q_i + q_s + q_g + q_h)), "
        "taken after the entry clip of negative q_r/q_i/q_s/q_g/q_h (which, as in ICON, adds "
        "water), changes by -0.5 dt sum_x (x_flux_now + prec_x)."
    ),
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "ICON release-2026.10 mo_2mom_mcrph_*.f90 (Seifert & Beheng 2006)",
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_2mom.py -- warm and mixed-phase columns "
        "against the compiled ICON oracle (banked fixtures), bitwise in x64; column water closure. "
        "tests/atmosphere/microphysics/unit/test_icon_2mom_smooth.py -- per-column smooth-default "
        "gaps and V96 gradient tests."
    ),
}


__param_spec__ = {
    "Icon2momConfig": {
        "scheme_key": "atm.micro.Icon2momConfig",
        "excluded": {
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (as IconGraupelConfig, vote V80); units of the tested quantity: kg/m^3, 1/m^3, kg/m^2/s, kg/kg",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote V80)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote V80)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote V80)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote V80)",
        },
        "params": {},
    },
}


class Icon2momConfig(NamedTuple):
    """RULE 5 smoothing widths of :func:`icon_2mom` (votes V80/V81: the five fields and
    defaults of ``IconGraupelConfig``, shared switch library ``icon_switches``).  0 = ICON's
    hard form (:data:`ICON_2MOM_HARD_LIMIT`, the oracle-match setting)."""
    presence_width: float = 1.0e-9         # q > floor tests: C1 step over floor .. floor + this [tested quantity's units]
    temperature_width_K: float = 0.1       # T thresholds: C1 step over this many K [K]
    limiter_rel_width: float = 0.01        # MIN/MAX limiters: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(0, x) clips: C1 band width*(sum |terms| of x)
    comparison_rel_width: float = 0.01     # a > b / sign tests: C1 step over width*(|a|+|b|)


ICON_2MOM_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS}
_HARD = Switches(ICON_2MOM_HARD_LIMIT)


def icon_2mom_widths(config: Icon2momConfig = Icon2momConfig()) -> dict[str, float]:
    """The RULE 5 widths of ``config`` (static kernel argument); the default is the smooth
    (differentiable) setting, :data:`ICON_2MOM_HARD_LIMIT` the oracle's hard form."""
    return switch_widths(config, "Icon2momConfig")


def _pos0(sw, hard, x):
    """Single-term ``MAX(x, 0)`` (vote V83): C1 positive part over the ABSOLUTE band
    ``0 < x < presence_width`` (x's units); ``hard`` at presence_width 0."""
    w = sw.w["presence_width"]
    return hard if w == 0 else positive_part_rel(x, 1.0, w)


def _neg0(sw, x):
    """Single-term ``MIN(x, 0)`` = ``-MAX(-x, 0)`` (vote V83)."""
    w = sw.w["presence_width"]
    return _fmin(x, 0.0) if w == 0 else -positive_part_rel(-x, 1.0, w)


def _lt(sw, hard, q, floor):
    """Weight of ``q < floor`` / ``q <= floor`` (presence class): 1 - the presence weight."""
    return sw.le("presence_width", hard, q - floor, 1.0)


def _f32(x: float) -> float:
    """A Fortran default-REAL literal as an ICON build (no -fdefault-real-8) stores it."""
    return float(np.float32(x))


# --- ICON constants (mo_granules_phys.f90 / mo_physical_constants.f90 / iconmath).
# rv, cpd, tmelt are identical to legoesm.constants; rd, alv, als differ. ---
_ICON_PI = 3.14159265358979323846264338327950288
_ICON_RD = 287.04
_ICON_CPD = constants.c_pd
_ICON_ALV = 2.5008e6
_ICON_ALS = 2.8345e6
_ICON_CON0_H = 2.40e-2            # K_t, heat conductivity of air
_ICON_RHOH2O = 1000.0
_ICON_C1ES = 610.78  # satcurve-ok: ICON-bitwise oracle fidelity (sb2m RULES.md S9)
_ICON_C3LES, _ICON_C4LES = 17.269, 35.86
_RV = constants.R_v
_TMELT = constants.T_freeze
_ICON_RCVD = 1.0 / (_ICON_CPD - _ICON_RD)

# particle types, particle_coeffs, CCN coefficients: the S2 init state (_icon_2mom_tables,
# bitwise vs the oracle); stage 1's literal copies were removed at S5
_CO = _t2.COEFFICIENTS
_SEDI_SPECIES = ("ice", "snow", "graupel", "hail")    # sedi_vel_sphere (rain: sedi_vel_rain)

# --- process PARAMETERs (mo_2mom_mcrph_processes.f90) ---
_Q_CRIT = 1.0e-9
_AU_K1, _AU_K2, _AU_EPS, _AU_TAU_MAX = 6.00e2, 0.68, 1.00e-25, 0.9      # autoconversionSB
_AC_KR, _AC_K1 = 5.78, 5.00e-4                                         # accretionSB
_SC_DBR, _SC_KRR, _SC_KBR, _SC_DMIN, _SC_BRMAX = 1.10e-3, 4.33, 1.00e3, 0.30e-3, 1.05
_EV_DBR = 1.1e-3                                          # rain_evaporation
_EV_DV_A, _EV_DV_B = 8.7602e-5, 1.81                      # diffusivity(T, p)
_EV_GFAK = (0.1357940435e1, 0.3033273220e0, -0.1299313363e-1, 0.4002257774e-3,
            0.4856703981e-5)                              # Chebyshev Gamma(mu+5/2)/Gamma(mu+2)
_EV_MUE6 = (4.0e3, 6.0, 1.0e3, 30.0, 0.2)                 # Eq. (20)/(23) of Seifert (2008)
_DEFN_EPS, _SET_QNC_DMEAN, _SET_QNR_N0, _SET_QNR_MIN = 1e-3, 10e-6, 8000.0e3, 1e-20
_NC_HARD_MAX = 5000e6                                     # clouds_twomoment size limit
# Segal & Khain activation (set_ccn_cloud_type ccn_type 7; cfg ccn_wcb_min)
_CCN = dict(ncn0=250.0e6, lsigs=0.4, r2=0.03, etas=0.8, wcb_min=0.1, z0=4000.0, z1e=2000.0)
_NUC_EPS = 1e-20
# --- driver PARAMETERs (mo_2mom_mcrph_driver.f90 / mo_2mom_prepare.f90) ---
_RHO0, _RHO_VEL, _RHO_VEL_C, _RHO_MIN = 1.225, 0.4, 0.2, 1e-6
_PREP_Q_ZERO = _f32(1.0e-12)     # prepare_twomoment: default-REAL literal 1.0e-12
_POST_QC_ZERO = 1.0e-12          # driver: 1.0e-12_wp
_TAU_INACT = 600.0

# --- stage S3 (ice processes): ICON constants (mo_granules_phys / mo_physical_constants) ---
_ICON_GRAV = 9.80665              # mo_granules_phys grav (legoesm.constants.g differs)
_ICON_AVO, _ICON_AK = 6.02214179e23, 1.3806504e-23        # Avogadro, Boltzmann
_ICON_RHOICE, _ICON_DV0 = 916.7, 2.22e-5
_ICON_ALF = _ICON_ALS - _ICON_ALV                         # PARAMETER alf = als - alv
_ICON_C3IES, _ICON_C4IES = 21.875, 7.66                   # init_satpres_coeffs(1)
_E_3 = 6.10780000e2  # processes e_3; satcurve-ok: ICON-bitwise oracle fidelity (sb2m RULES.md)
# --- mo_2mom_mcrph_processes.f90 PARAMETERs / module variables read by S3 ---
_T_NUC, _T_NUC_MIN = 268.15, 180.0                        # T_nuc; Phillips lower bound
_NI_HET_MAX, _NI_HOM_MAX = 100.0e3, 5000.0e3              # REAL(wp) module variables
_NA_DUST, _NA_SOOT, _NA_ORGA = 160.e4, 30.e6, 0.e0        # set on every call for nuc_typ 6
_PH_TTMAX, _PH_SSMAX, _PH_TTSTEP, _PH_SSSTEP = 30, 60, 2, 1
_PH_T0, _PH_SS100 = _t2._f32("274."), _t2._f32("100.")   # default-REAL literals (S1)
_PH_IMM_COL = 99                                          # afrac_*(tt, 99): water saturation
# KHL06 homogeneous nucleation (ice_nucleation_homhet PARAMETERs)
_KHL_R0, _KHL_ALPHA_D, _KHL_MW, _KHL_MA = 0.25e-6, 0.5, 18.01528e-3, 28.96e-3
_KHL_MA_W = _KHL_MW / _ICON_AVO                           # ma_w = M_w / N_avo
_KHL_SVOL = _KHL_MA_W / _ICON_RHOICE                      # svol = ma_w / rho_ice
_KHL_VTH_NUM = 8.0 * _ICON_AK                             # 8.0_wp*k_b, leading constant subtree of vth (S20)
_KHL_SCR_A, _KHL_SCR_B = _t2._f32("2.349"), 1.0 / 259.00  # scr = 2.349 - T*(1/259)
_KHL_T_HOM = 235.0
_KHL_CTAU = (0.004, 2.0, 304.4)                           # ctau = T(0.004 T - 2) + 304.4
_KHL_KAPPA_9 = 9.0
# cloud_freeze (Jeffrey and Austin 1997 / Cotton and Field 2001)
_FRZ_TC_HOM, _FRZ_TC_INST = -30.0, -50.0
_FRZ_POLY = (-243.4, 14.75, 0.307, 0.00287, 0.0000102)
_FRZ_JFAC = 1.0e6 / _ICON_RHOH2O                          # 1.0e6_wp/rho_w (folded)
# melting / evaporation
_MELT_FH_SNOW = _t2._f32("1.05")                          # snow_melting: default-REAL 1.05
_MELT_FH_GH = 1.05                                        # graupel/hail: 1.05_wp
_MELT_SNOW_INST = 10.0
_DEP_EPS, _DEP_N_FAC = 1.0e-20, 0.5                       # vapor_dep_relaxation
_ICE_SPECIES = ("ice", "snow", "graupel", "hail")
_PHILLIPS_DUST, _PHILLIPS_SOOT, _PHILLIPS_ORGA = (_t2.PHILLIPS[f"afrac_{a}"]
                                                  for a in ("dust", "soot", "orga"))  # REAL(sp)
# --- stage S4 (collection, riming, graupel->hail conversion, rain freezing) ---
_ICON_PI_4 = 0.785398163397448309615660845819875721       # mo_math_constants pi_4
_ICON_PI_8 = _ICON_PI / 8.0                                # processes pi8 = pi/8.0_wp (PARAMETER)
_ICON_CLW = (3.1733 + 1.0) * _ICON_CPD                     # clw = (rcpl + 1._wp) * cpd
_COL_Q_CRIT_II, _COL_D_CRIT_II = 1.000e-6, 5.0e-6          # ice_selfcollection
_RIM_Q_CRIT_R, _RIM_D_CRIT_R, _RIM_Q_CRIT_C = 1.000e-5, 100.0e-6, 1.000e-6
_RIM_D_CRIT_C, _RIM_D_COLL_C, _RIM_ECOLL_MIN = 10.00e-6, 40.00e-6, 0.01
_CONV_D_SG, _CONV_D_IG, _CONV_X = 200.0e-6, 200.0e-6, 0.100e-9
_HM_C_MULT, _HM_T_MIN, _HM_T_MAX, _HM_T_OPT = 3.5e8, 265.0, 270.0, 268.0   # Hallett-Mossop
_FRZ_Q_CRIT, _FRZ_T_F = 1.000e-6, 233.0                    # q_crit_fr, T_f
_FRZ_A_HET, _FRZ_B_HET = 6.5e-1, 2.0e+2                    # Barklie and Gokhale
_FRZ_EPS, _FRZ_J_MIN = 1e-15, 1.0e-20                      # rain_freeze_gamlook clipping / j_het
_WG_QW_MIN, _WG_D_FAC = 1e-3, 10.0                         # graupel_hail_conv_wet_gamlook
_DMIN_COLD = 999.99                                        # dmin_wg_gr_ltab_equi: 999.99e0_wp
_S4_COLL_PAIRS = ("sic", "gic", "gsc", "hic", "hsc", "icr", "scr", "hcr", "gcr", "hrr", "grr",
                  "irr", "srr")
_PAIR_FIELDS = tuple(f"{coef}_{arm}_{term}" for coef in ("delta", "theta")
                     for arm in ("n", "q") for term in ("aa", "ab", "bb"))
# --- stage S5: set_default_n for the ice species (mo_2mom_mcrph_util.f90 set_qn*) ---
_QNI_DIV = _t2._f32("1e-10")                               # set_qni: qi / 1e-10 (default REAL)
_QNS = (800.0e3, 0.038, 2.0)                               # set_qns N0s, ams, bms
_QNG = (4000.0e3, 169.6, 3.1)                              # set_qng N0g, amg, bmg
_QNH = (750.0, 1.0e6)                                      # set_default_n: set_qnh_expPSD_N0const(q, 750, 1e6)
_GAMMA_TABLES = ("rain_ltable1", "rain_ltable2", "rain_ltable3", "graupel_ltable1",
                 "graupel_ltable2")

# get_otab ltable(r2, lsigs, ncn = 2..9, wcb = 2..5) [1e6 m^-3], source order:
# for r2 in 1..3, for wcb in 2..5, for lsigs in 1..5: 8 values (ncn = 50e6 .. 6400e6).
_SK_OTAB = (
    42.2, 70.2, 112.2, 173.1, 263.7, 397.5, 397.5, 397.5,
    35.5, 60.1, 100.0, 163.9, 264.5, 418.4, 418.4, 418.4,
    32.6, 56.3, 96.7, 163.9, 272.0, 438.5, 438.5, 438.5,
    30.9, 54.4, 94.6, 162.4, 271.9, 433.5, 433.5, 433.5,
    29.4, 51.9, 89.9, 150.6, 236.5, 364.4, 364.4, 364.4,
    45.3, 91.5, 158.7, 264.4, 423.1, 672.5, 397.5, 397.5,
    38.5, 77.1, 133.0, 224.9, 376.5, 615.7, 418.4, 418.4,
    35.0, 70.0, 122.5, 212.0, 362.1, 605.3, 438.5, 438.5,
    32.4, 65.8, 116.4, 204.0, 350.6, 584.4, 433.5, 433.5,
    31.2, 62.3, 110.1, 191.3, 320.6, 501.3, 364.4, 364.4,
    50.3, 100.5, 201.1, 373.1, 664.7, 1132.8, 1876.8, 2973.7,
    44.1, 88.1, 176.2, 314.0, 546.9, 941.4, 1579.2, 2542.2,
    39.7, 79.5, 158.9, 283.4, 498.9, 865.9, 1462.6, 2355.8,
    37.0, 74.0, 148.0, 264.6, 468.3, 813.3, 1371.3, 2137.2,
    34.7, 69.4, 138.8, 246.9, 432.9, 737.8, 1176.7, 1733.0,
    51.5, 103.1, 206.1, 412.2, 788.1, 1453.1, 2585.1, 4382.5,
    46.6, 93.2, 186.3, 372.6, 657.2, 1202.8, 2098.0, 3556.9,
    70.0, 70.0, 168.8, 337.6, 606.7, 1078.5, 1889.0, 3206.9,
    42.2, 84.4, 166.4, 312.7, 562.2, 1000.3, 1741.1, 2910.1,
    36.5, 72.9, 145.8, 291.6, 521.0, 961.1, 1551.1, 2444.6,
    50.0, 95.8, 176.2, 321.6, 562.3, 835.5, 835.5, 835.5,
    44.7, 81.4, 144.5, 251.5, 422.7, 677.8, 677.8, 677.8,
    40.2, 72.8, 129.3, 225.9, 379.9, 606.5, 606.5, 606.5,
    37.2, 67.1, 119.5, 206.7, 340.5, 549.4, 549.4, 549.4,
    33.6, 59.0, 99.4, 150.3, 251.8, 466.0, 466.0, 466.0,
    50.7, 101.4, 197.6, 357.2, 686.6, 1186.4, 1892.2, 1892.2,
    46.6, 93.3, 172.2, 312.1, 550.7, 931.6, 1476.6, 1476.6,
    42.2, 84.4, 154.0, 276.3, 485.6, 811.2, 1271.7, 1271.7,
    39.0, 77.9, 141.2, 251.8, 436.7, 708.7, 1117.7, 1117.7,
    35.0, 70.1, 123.9, 210.2, 329.9, 511.9, 933.4, 933.4,
    51.5, 103.0, 205.9, 406.3, 796.4, 1524.0, 2781.4, 4609.3,
    49.6, 99.1, 198.2, 375.5, 698.3, 1264.1, 2202.8, 3503.6,
    45.8, 91.6, 183.2, 339.5, 618.9, 1105.2, 1881.8, 2930.9,
    42.3, 84.7, 169.3, 310.3, 559.5, 981.7, 1611.6, 2455.6,
    38.2, 76.4, 152.8, 237.3, 473.3, 773.1, 1167.9, 1935.0,
    51.9, 103.8, 207.6, 415.1, 819.6, 1616.4, 3148.2, 5787.9,
    50.7, 101.5, 203.0, 405.9, 777.0, 1463.8, 2682.6, 4683.0,
    47.4, 94.9, 189.7, 379.4, 708.7, 1301.3, 2334.3, 3951.8,
    44.0, 88.1, 176.2, 352.3, 647.8, 1173.0, 2049.7, 3315.6,
    39.7, 79.4, 158.8, 317.6, 569.5, 988.5, 1615.6, 2430.3,
    50.6, 100.3, 196.5, 374.7, 677.3, 1138.9, 1138.9, 1138.9,
    48.4, 91.9, 170.6, 306.9, 529.2, 862.4, 862.4, 862.4,
    44.4, 82.5, 150.3, 266.4, 448.0, 740.7, 740.7, 740.7,
    40.9, 75.0, 134.7, 231.9, 382.1, 657.6, 657.6, 657.6,
    34.7, 59.3, 93.5, 156.8, 301.9, 603.8, 603.8, 603.8,
    50.9, 101.7, 201.8, 398.8, 773.7, 1420.8, 2411.8, 2411.8,
    49.4, 98.9, 189.7, 356.2, 649.5, 1117.9, 1805.2, 1805.2,
    45.6, 91.8, 171.5, 314.9, 559.0, 932.8, 1501.6, 1501.6,
    42.4, 84.7, 155.8, 280.5, 481.9, 779.0, 1321.9, 1321.9,
    36.1, 72.1, 124.4, 198.4, 319.1, 603.8, 1207.6, 1207.6,
    51.4, 102.8, 205.7, 406.9, 807.6, 1597.5, 3072.2, 5393.9,
    50.8, 101.8, 203.6, 396.0, 760.4, 1422.1, 2517.4, 4062.8,
    48.2, 96.4, 193.8, 367.3, 684.0, 1238.3, 2087.3, 3287.1,
    45.2, 90.4, 180.8, 335.7, 611.2, 1066.3, 1713.4, 2780.3,   # satcurve-ok: Segal-Khain table entry
    38.9, 77.8, 155.5, 273.7, 455.2, 702.2, 1230.7, 2453.7,
    53.1, 106.2, 212.3, 414.6, 818.3, 1622.2, 3216.8, 6243.9,
    51.6, 103.2, 206.3, 412.5, 805.3, 1557.4, 2940.4, 5210.1,
    49.6, 99.2, 198.4, 396.7, 755.5, 1414.5, 2565.3, 4288.1,
    46.5, 93.0, 186.0, 371.9, 692.9, 1262.0, 2188.3, 3461.2,
    39.9, 79.9, 159.7, 319.4, 561.7, 953.9, 1493.9, 2464.7,
)
_SK_OX = ((0.02, 0.03, 0.04), (0.1, 0.2, 0.3, 0.4, 0.5),
          (0.0, 50.e6, 100.e6, 200.e6, 400.e6, 800.e6, 1600.e6, 3200.e6, 6400.e6),
          (0.0, 0.5, 1.0, 2.5, 5.0))
_SK_N = (3, 5, 129, 11)          # equidistant table size (ccn_activation_sk_4d)


def _segal_khain_table():
    """``get_otab`` + ``equi_table`` (mo_2mom_mcrph_util.f90:1531-1834), host-side float64
    in Fortran operation order.  Returns (ltable (3,5,129,11), (x1..x4), (odx1..odx4))."""
    ox = [np.array(g) for g in _SK_OX]
    ot = np.zeros((3, 5, 9, 5))
    # source order (r2, wcb, lsigs, ncn) -> (r2, lsigs, ncn, wcb)
    # source literals are ``42.2e6_wp`` -- parse "42.2e6", not 42.2 * 1e6 (not exact)
    vals = np.array([float(f"{v!r}e6") for v in _SK_OTAB])
    ot[:, :, 1:, 1:] = vals.reshape(3, 4, 5, 8).transpose(0, 2, 3, 1)
    grids, odx = [], []
    for og, nn in zip(ox, _SK_N):
        dx = (og[-1] - og[0]) / (nn - 1.0)
        odx.append(1.0 / dx)
        grids.append(np.array([og[0] + (i - 1) * dx for i in range(1, nn + 1)]))
    idx = []
    for og, g in zip(ox, grids):
        iv = []
        for x in g:
            j = 0
            for ii in range(len(og) - 1):
                if og[ii] <= x <= og[ii + 1]:
                    j = ii
                    break
            iv.append(j)
        idx.append(iv)
    lt = np.zeros(_SK_N)
    for l in range(_SK_N[3]):
        lu = idx[3][l]
        o4 = 1.0 / (ox[3][lu + 1] - ox[3][lu])
        for k in range(_SK_N[2]):
            ku = idx[2][k]
            o3 = 1.0 / (ox[2][ku + 1] - ox[2][ku])
            for j in range(_SK_N[1]):
                ju = idx[1][j]
                o2 = 1.0 / (ox[1][ju + 1] - ox[1][ju])
                for i in range(_SK_N[0]):
                    iu = idx[0][i]
                    o1 = 1.0 / (ox[0][iu + 1] - ox[0][iu])
                    h1 = ot[iu:iu + 2, ju:ju + 2, ku:ku + 2, lu:lu + 2]
                    h2 = h1[0] + (h1[1] - h1[0]) * o1 * (grids[0][i] - ox[0][iu])
                    h3 = h2[0] + (h2[1] - h2[0]) * o2 * (grids[1][j] - ox[1][ju])
                    h4 = h3[0] + (h3[1] - h3[0]) * o3 * (grids[2][k] - ox[2][ku])
                    lt[i, j, k, l] = h4[0] + (h4[1] - h4[0]) * o4 * (grids[3][l] - ox[3][lu])
    return lt, tuple(grids), tuple(odx)


def _sk_fixed_axes(table, r2, lsigs):
    """Indices and offsets of the two constant aerosol axes (r2, lsigs): Fortran
    ``MIN(MAX(x, x(1)), x(n))``, ``MIN(FLOOR((loc - x(1))*odx) + 1, n - 1)``, ``loc - x(iu)``."""
    _, grids, odx = table
    ij, dl = [], []
    for val, g, o in ((r2, grids[0], odx[0]), (lsigs, grids[1], odx[1])):
        loc = min(max(val, g[0]), g[-1])
        i = min(int(math.floor((loc - g[0]) * o)), len(g) - 2)
        ij.append(i)
        dl.append(loc - g[i])
    return tuple(ij), tuple(dl)


_SK_TABLE = _segal_khain_table()
_SK_IJ, _SK_DL = _sk_fixed_axes(_SK_TABLE, _CO["ccn_r2"], _CO["ccn_lsigs"])
_SK_CCN_TYPES = (6, 7, 8, 9)


def _sk_ccn_setup(c, ccn_type):
    """Resolve the diagnostic aerosol and the static Segal–Khain table slice."""
    _, _, coeffs = _setup_ext.set_ccn_cloud_type(ccn_type=ccn_type, wcb_min=c["ccn_wcb_min"])
    indices, (dr2, dls) = _sk_fixed_axes(_SK_TABLE, coeffs["r2"], coeffs["lsigs"])
    return c | {f"ccn_{k}": coeffs[k] for k in ("ncn0", "etas", "wcb_min", "z0", "z1e")} | {
        "sk_dr2": dr2, "sk_dls": dls,
    }, indices


def icon_2mom_coefficients() -> dict[str, float]:
    """Run-time coefficients of the default configuration (``two_moment_mcrph_init``),
    host-side float64 in Fortran operation order (the oracle exposes the same names)."""
    co = _CO
    return dict(
        rain_alfa=co["rain_coeffs_alfa"], rain_beta=co["rain_coeffs_beta"],
        rain_gama=co["rain_coeffs_gama"], rain_gfak=co["rain_gfak"],
        cloud_k_au=co["cloud_coeffs_k_au"], cloud_k_sc=co["cloud_coeffs_k_sc"],
        **{f"ccn_{k}": co[f"ccn_{k}"] for k in ("ncn0", "lsigs", "r2", "etas", "wcb_min", "z0", "z1e")},
        rain_nu=co["rain_nu"], rain_mu=co["rain_mu"], rain_x_min=co["rain_x_min"],
        rain_x_max=co["rain_x_max"], cloud_x_min=co["cloud_x_min"],
    )


def _s3_constants() -> dict[str, float]:
    """Stage-S3 (ice process) constants: S2 coefficients (``_icon_2mom_tables``, bitwise vs the
    oracle) and the ICON PARAMETERs; folded PARAMETER expressions host-side float64 in source
    order (rule S4)."""
    co = _t2.COEFFICIENTS
    pi, als, grav, cp = _ICON_PI, _ICON_ALS, _ICON_GRAV, _ICON_CPD
    sp = {}
    for s in _ICE_SPECIES:
        for f in ("x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel"):
            sp[f"{s}_{f}"] = co[f"{s}_{f}"]
        for f in ("a_f", "b_f", "c_i"):
            sp[f"{s}_{f}"] = co[f"{s}_coeffs_{f}"]
        sp[f"{s}_af_aven"] = co[f"{s}_coeffs_a_f"] / co[f"{s}_a_ven"]   # run-time division
    return dict(
        **sp, c3ies=_ICON_C3IES, c4ies=_ICON_C4IES, rd=_ICON_RD, four_pi=4.0 * pi,
        als2=als * als, alv=_ICON_ALV, dv0=_ICON_DV0, cloud_c_z=co["cloud_coeffs_c_z"],
        in_fact=co["cfg_in_fact"], melt_g_tune=co["cfg_melt_g_tune_fac"],
        melt_h_tune=co["cfg_melt_h_tune_fac"],
        # ice_nucleation_het_philips (nuc_typ 6)
        t_nuc=_T_NUC, t_nuc_min=_T_NUC_MIN, ni_het_max=_NI_HET_MAX, ni_hom_max=_NI_HOM_MAX,
        na_dust=_NA_DUST, na_soot=_NA_SOOT, na_orga=_NA_ORGA, ph_t0=_PH_T0, ph_ss100=_PH_SS100,
        ph_ttstep=float(_PH_TTSTEP), ph_ssstep=float(_PH_SSSTEP),
        ph_ttcap=float(_PH_TTMAX - 1), ph_sscap=float(_PH_SSMAX - 1),
        # ice_nucleation_homhet (KHL06)
        scr_a=_KHL_SCR_A, scr_b=_KHL_SCR_B, t_hom=_KHL_T_HOM, khl_r0=_KHL_R0,
        ri_den=4.0 / 3.0 * pi * _ICON_RHOICE, vth_num=_KHL_VTH_NUM, vth_den=pi * _KHL_MA_W,
        alpha_d=_KHL_ALPHA_D, k_b=_ICON_AK, a1_num=als * grav, a1_den=cp * _RV, grav=grav, cpd=cp,
        a3_num=als * als * _KHL_MW * _KHL_MA_W, m_a=_KHL_MA, svol=_KHL_SVOL,
        rik_fac=(4.0 * pi) / _KHL_SVOL, cool_fac=grav / cp, ctau_a=_KHL_CTAU[0],
        ctau_b=_KHL_CTAU[1], ctau_c=_KHL_CTAU[2], kappa_9=_KHL_KAPPA_9, pi=pi,
        # cloud_freeze
        frz_tc_hom=_FRZ_TC_HOM, frz_tc_inst=_FRZ_TC_INST, frz_jfac=_FRZ_JFAC,
        frz_p0=_FRZ_POLY[0], frz_p1=_FRZ_POLY[1], frz_p2=_FRZ_POLY[2], frz_p3=_FRZ_POLY[3],
        frz_p4=_FRZ_POLY[4], log_10=math.log(10.0),
        # melting, evaporation of melting ice, deposition
        melt_fac=(2.0 * pi) / _ICON_ALF, e3_t3=_E_3 / _TMELT, fh_snow=_MELT_FH_SNOW,
        fh_gh=_MELT_FH_GH, snow_inst=_MELT_SNOW_INST, con0_h=_ICON_CON0_H,
        ev_ga=_ICON_ALV * _ICON_ALV / (_ICON_CON0_H * _RV * (_TMELT * _TMELT)),
        ev_gb=_RV * _TMELT, dep_eps=_DEP_EPS, dep_n_fac=_DEP_N_FAC,
    )


def _s4_constants() -> dict[str, float]:
    """Stage-S4 constants: S2 coefficients and tables (``_icon_2mom_tables``), the processes
    PARAMETERs, PARAMETER expressions folded host-side in source order (rule S4) and run-time
    constant expressions host-side with the same libm ``pow`` / division (rule S22, vote V71)."""
    co, t2 = _t2.COEFFICIENTS, _t2
    out = {}
    for s in ("cloud", "rain"):
        for f in ("x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel"):
            out[f"{s}_{f}"] = co[f"{s}_{f}"]
    const0 = 1.0 / (_RIM_D_COLL_C - _RIM_D_CRIT_C)                # 1.0/(D_coll_c - D_crit_c)
    for s in _ICE_SPECIES:
        sv = co[f"{s}_s_vel"]
        out.update({f"{s}_ecoll_c": co[f"{s}_ecoll_c"], f"{s}_d_crit_c": co[f"{s}_d_crit_c"],
                    f"{s}_q_crit_c": co[f"{s}_q_crit_c"], f"{s}_svel2": sv * sv,
                    f"{s}_2svel2": 2.0 * (sv * sv), f"{s}_rime_c1": const0 * co[f"{s}_ecoll_c"]})
    for f in ("sc_delta_n", "sc_delta_q", "sc_theta_n", "sc_theta_q"):
        out[f"ice_{f}"] = co[f"ice_coeffs_{f}"]
    out["snow_sc_delta_n"], out["snow_sc_theta_n"] = co["snow_coeffs_sc_delta_n"], co["snow_coeffs_sc_theta_n"]
    out["graupel_sc_coll_n"] = co["graupel_coeffs_sc_coll_n"]
    for pr in _S4_COLL_PAIRS:
        out.update({k: v for k, v in co.items() if k.startswith(f"{pr}_")})
    for t in _GAMMA_TABLES:
        out[f"{t}_odx"] = t2.GAMMA_TABLES[t]["odx"]
    for t, d in t2.ESTICK_TABLES.items():
        out.update({f"est_{t}_lo": float(d["x1"][0]), f"est_{t}_hi": float(d["x1"][-1]),
                    f"est_{t}_odx": d["odx1"]})
    dm = t2.DMIN_WG_GRAUPEL
    for i in range(1, 5):
        x = dm[f"x{i}"]
        out.update({f"dmin_x{i}_lo": float(x[0]), f"dmin_x{i}_hi": float(x[-1]),
                    f"dmin_odx{i}": dm[f"odx{i}"]})
    rag, rbg, rmu = co["rain_a_geo"], co["rain_b_geo"], co["rain_mu"]
    return dict(
        **out, pi4=_ICON_PI_4, pi8=_ICON_PI_8, pi6_rhoice=_ICON_PI / 6.0 * _ICON_RHOICE,
        q_crit_ii=_COL_Q_CRIT_II, d_crit_ii=_COL_D_CRIT_II, q_crit_r=_RIM_Q_CRIT_R,
        d_crit_r=_RIM_D_CRIT_R, q_crit_c=_RIM_Q_CRIT_C, d_crit_c=_RIM_D_CRIT_C,
        ecoll_min=_RIM_ECOLL_MIN, d_conv_sg=_CONV_D_SG, d_conv_ig=_CONV_D_IG, x_conv=_CONV_X,
        c_mult=_HM_C_MULT, t_mult_min=_HM_T_MIN, t_mult_max=_HM_T_MAX,
        hm_c2=1.0 / (_HM_T_OPT - _HM_T_MIN), hm_c3=1.0 / (_HM_T_OPT - _HM_T_MAX),
        melt_c4=_ICON_CLW / _ICON_ALF, t_freeze=_TMELT, q_crit_fr=_FRZ_Q_CRIT, t_f=_FRZ_T_F,
        a_het=_FRZ_A_HET, b_het=_FRZ_B_HET, rho_w=_ICON_RHOH2O, fr_eps=_FRZ_EPS,
        j_het_min=_FRZ_J_MIN, wg_qw_min=_WG_QW_MIN, wg_d_fac=_WG_D_FAC, dmin_cold=_DMIN_COLD,
        ecoll_gg=co["cfg_ecoll_gg"], ecoll_gg_wet=co["cfg_ecoll_gg_wet"],
        tcoll_gg_wet=co["cfg_tcoll_gg_wet"], tmax_gr_rime=co["cfg_tmax_gr_rime"],
        conv_c5=co["cfg_alpha_spacefilling"] * _ICON_RHOH2O / _ICON_RHOICE,
        x_conv_ii=(co["cfg_d_conv_ii"] / co["snow_a_geo"]) ** (1.0 / co["snow_b_geo"]),
        rain_mu=rmu, rain_neg_mu=-rmu, rain_c_z=co["rain_coeffs_c_z"],
        rain_g12=co["rain_g1"] / co["rain_g2"], rain_g1=co["rain_g1"],
        rain_nm1=co["rain_nm1"], rain_nm2=co["rain_nm2"], rain_nm3=co["rain_nm3"],
        xmax_ice=((co["cfg_d_rainfrz_ig"] / rag) ** (1.0 / rbg)) ** rmu,
        xmax_gr=((co["cfg_d_rainfrz_gh"] / rag) ** (1.0 / rbg)) ** rmu,
        graupel_mu=co["graupel_mu"], graupel_inv_b_geo=1.0 / co["graupel_b_geo"],
        graupel_g1=co["graupel_g1"], graupel_g2=co["graupel_g2"],
        graupel_nm1=co["graupel_nm1"], graupel_nm2=co["graupel_nm2"],
    )


def _s5_constants() -> dict[str, float]:
    """Stage-S5 constants: sedimentation coefficients of ice / snow / graupel / hail (S2) and the
    set_default_n PARAMETERs of mo_2mom_mcrph_util.f90 (set_qni / set_qns / set_qng /
    set_qnh_expPSD_N0const), constant subtrees folded host-side in source order (rules S4, S27)."""
    co, out = _CO, {}
    for sp in _SEDI_SPECIES:
        out.update({f"{sp}_vsedi_min": co[f"{sp}_vsedi_min"], f"{sp}_vsedi_max": co[f"{sp}_vsedi_max"],
                    f"{sp}_coeff_lambda": co[f"{sp}_coeffs_coeff_lambda"],
                    f"{sp}_alfa_n": co[f"{sp}_coeffs_coeff_alfa_n"],
                    f"{sp}_alfa_q": co[f"{sp}_coeffs_coeff_alfa_q"]})
    (n0s, ams, bms), (n0g, amg, bmg), (rho_h, n0h) = _QNS, _QNG, _QNH
    return dict(
        **out, qni_div=_QNI_DIV,
        qns_n0=n0s, qns_den=ams * n0s * _t2._gamma(bms + 1.0), qns_exp=1.0 / (1.0 + bms),
        qng_n0=n0g, qng_den=amg * n0g * _t2._gamma(bmg + 1.0), qng_exp=1.0 / (1.0 + bmg),
        qnh_n0=n0h, qnh_den=_ICON_PI * rho_h * n0h,
    )


def icon_2mom_constants(*, lprogmelt=False) -> dict:
    """Every scheme constant the kernel reads.  Passed as a (traced) jit argument in the
    bitwise test: XLA folds ``x / literal`` to ``x * (1/literal)`` (graupel rule R6)."""
    co, p = icon_2mom_coefficients(), _CO
    _, grids, odx = _SK_TABLE
    out = dict(**_s3_constants(), **_s4_constants(), **_s5_constants(), **_warm_alt.warm_alt_constants(),
        cloud_nu=p["cloud_nu"],
        q_crit=_Q_CRIT, au_k1=_AU_K1, au_k2=_AU_K2, au_eps=_AU_EPS, au_tau_max=_AU_TAU_MAX,
        k_au=co["cloud_k_au"], k_sc=co["cloud_k_sc"], x_s_i=1.0 / p["cloud_x_max"],
        ac_kr=_AC_KR, ac_k1=_AC_K1,
        sc_dbr=_SC_DBR, sc_krr=_SC_KRR, sc_kbr=_SC_KBR, sc_dmin=_SC_DMIN, sc_brmax=_SC_BRMAX,
        rv=_RV, c1es=_ICON_C1ES, c3les=_ICON_C3LES, c4les=_ICON_C4LES, tmelt=_TMELT,
        dv_a=_EV_DV_A, dv_b=_EV_DV_B, two_pi=2.0 * _ICON_PI, alv2=_ICON_ALV * _ICON_ALV,
        kt_rv=_ICON_CON0_H * _RV, nu_l=_t2._NU_L, pi6_rhow=(_ICON_PI / 6.0) * _ICON_RHOH2O,
        third=1.0 / 3.0, mue=(p["rain_nu"] + 1.0) / p["rain_b_geo"] - 1.0,
        **{key: p[f"rain_coeffs_{key}"] for key in ("cmu0", "cmu1", "cmu2", "cmu3", "cmu4")},
        rain_a_ven=p["rain_a_ven"], rain_b_ven_nsc=p["rain_b_ven"] * _t2._NSC_NF_SQRT_NUL[0],
        g0=_EV_GFAK[0], g1=_EV_GFAK[1], g2=_EV_GFAK[2], g3=_EV_GFAK[3], g4=_EV_GFAK[4],
        alfa=co["rain_alfa"], beta=co["rain_beta"], gama=co["rain_gama"], rain_gfak=co["rain_gfak"],
        ev_dbr=_EV_DBR, m6a=_EV_MUE6[0], m6b=_EV_MUE6[1], m6c=_EV_MUE6[2], m6d=_EV_MUE6[3],
        m6e=_EV_MUE6[4], sedi_third=_f32(-1.0 / 3.0), vsedi_min=p["rain_vsedi_min"],
        c_x_min=p["cloud_x_min"], c_x_max=p["cloud_x_max"],
        r_x_min=p["rain_x_min"], r_x_max=p["rain_x_max"], r_a_geo=p["rain_a_geo"],
        r_b_geo=p["rain_b_geo"], mm_eps=1e-20, defn_eps=_DEFN_EPS,
        qnc_den=_ICON_PI * _ICON_RHOH2O * math.exp(math.log(_SET_QNC_DMEAN) * 3.0),
        qnr_den=_ICON_PI * _ICON_RHOH2O * _SET_QNR_N0 * math.gamma(4.0), qnr_n0=_SET_QNR_N0,
        qnr_min=_SET_QNR_MIN, six=6.0, quarter=0.25, nc_hard_max=_NC_HARD_MAX,
        ccn_ncn0=co["ccn_ncn0"], ccn_etas=co["ccn_etas"], ccn_wcb_min=co["ccn_wcb_min"],
        ccn_z0=co["ccn_z0"], ccn_z1e=co["ccn_z1e"], nuc_eps=_NUC_EPS,
        sk_o1=odx[0], sk_o2=odx[1], sk_o3=odx[2], sk_o4=odx[3], sk_dr2=_SK_DL[0],
        sk_dls=_SK_DL[1], sk_x3_lo=grids[2][0], sk_x3_hi=grids[2][-1], sk_x4_lo=grids[3][0],
        sk_x4_hi=grids[3][-1],
        rho0=_RHO0, rho_vel=_RHO_VEL, rho_vel_c=_RHO_VEL_C, rho_min=_RHO_MIN,
        prep_q_zero=_PREP_Q_ZERO, post_qc_zero=_POST_QC_ZERO, inv_tau_inact=1.0 / _TAU_INACT,
        convice=_ICON_RCVD * _ICON_ALS, convliq=_ICON_RCVD * (_ICON_ALV - _ICON_ALS),
    )
    if lprogmelt:
        from . import _icon_2mom_lwf

        out.update(_icon_2mom_lwf.lwf_constants())
    return out


# --- elementwise primitives (port/RULES.md); the bitwise test swaps in glibc ---
_exp = jnp.exp
_log = jnp.log
_pow = jnp.power
_tanh = jnp.tanh


def _fmax(a, b):
    """gfortran -O0 MAX(a, b): m = a; if (b > m .or. isnan(m)) m = b."""
    return jnp.where((b > a) | jnp.isnan(a), b, a)


def _fmin(a, b):
    """gfortran -O0 MIN(a, b): m = a; if (b < m .or. isnan(m)) m = b."""
    return jnp.where((b < a) | jnp.isnan(a), b, a)


def _meanmass(c, q, n, x_min, x_max, sw=_HARD):
    """particle_meanmass: MIN(MAX(q/(n+eps), x_min), x_max) (limiter class)."""
    return sw.min(sw.max(q / (n + c["mm_eps"]), x_min), x_max)


def _batch_coefficients(c, prefixes, fields):
    """Give the shared kernel one coefficient per species or pair, in state precision."""
    return {
        f"batch_{field}": jnp.stack([jnp.asarray(c[f"{prefix}_{field}"], jnp.float64)
                                     for prefix in prefixes])
        for field in fields
    }


def _can_batch_species(c, sw):
    # Keep the original evaluation for mixed hard/smooth switches and column overrides.
    # LWF fit vectors are consumed only by the separate LWF kernels.
    return all(sw.w.values()) and all(getattr(value, "ndim", 0) == 0
                                      for key, value in c.items() if not key.startswith("lwf_"))


def _rain_diameter(c, x):
    """particle_diameter(rain): a_geo * EXP(b_geo*LOG(x))."""
    return c["r_a_geo"] * _exp(c["r_b_geo"] * _log(x))


def _diameter(c, sp, x):
    """particle_diameter: a_geo * EXP(b_geo*LOG(x))."""
    return c[f"{sp}_a_geo"] * _exp(c[f"{sp}_b_geo"] * _log(x))


def _velocity(c, sp, x):
    """particle_velocity: a_vel * EXP(b_vel*LOG(x))."""
    return c[f"{sp}_a_vel"] * _exp(c[f"{sp}_b_vel"] * _log(x))


def _e_ws(c, tk):
    """sat_pres_water (ipsat 1): c1es * EXP(c3les*(T - tmelt)/(T - c4les))."""
    return c["c1es"] * _exp(c["c3les"] * (tk - c["tmelt"]) / (tk - c["c4les"]))


def _e_es(c, tk):
    """sat_pres_ice (ipsat 1): c1es * EXP(c3ies*(T - tmelt)/(T - c4ies))."""
    return c["c1es"] * _exp(c["c3ies"] * (tk - c["tmelt"]) / (tk - c["c4ies"]))


def _diffusivity(c, tk, pres):
    """processes diffusivity: 8.7602e-5 * EXP(1.81*LOG(T)) / p."""
    return c["dv_a"] * _exp(c["dv_b"] * _log(tk)) / pres


def _branch(name, mask):
    """Sub-branch coverage hook: a no-op; ``compare_port.py`` swaps in a recorder for an
    eager coverage run (vote V59).  Never changes a value."""


def _ccn_activation(c, lev, qv, qc, nc, sw=_HARD, *, sk_ij=_SK_IJ):
    """ccn_activation_sk_4d at one level (no prognostic CCN), density units.  The bottom-level
    test and the height profile (grid geometry) stay exact; w > 0 is a comparison against
    wcb_min (vote V84); the table location clamp and index stay hard (C0, vote V85).
    KNOWN DIFFERENCE. With the existing smoothing widths the RV37 fixture peaks
    in fixture-scaled per-column gap are 0.768420, 0.923957 and 0.947448 for
    types 6, 8 and 9. The zero-width diagnostic path is bitwise with ICON.
    """
    nc = sw.min(nc, c["ccn_ncn0"])
    qa, qb = qc / lev["rho"], lev["qc_kp1"] / lev["rho_kp1"]
    grow = or_(lev["is_bottom"], sw.cgt(qa > qb, qa, qb))
    w_lo = lev["w_lo"]
    act = and_(sw.pres(qc > c["nuc_eps"], qc, c["nuc_eps"]), grow,
               sw.gt("comparison_rel_width", w_lo > 0.0, w_lo, jnp.abs(w_lo) + c["ccn_wcb_min"]))
    wcb = sw.max(if_(act, w_lo, 0.0), c["ccn_wcb_min"])
    zf = 0.5 * (lev["zh_hi"] + lev["zh_lo"])
    ncn = jnp.where(zf > c["ccn_z0"],
                    c["ccn_ncn0"] * _fmin(_exp((c["ccn_z0"] - zf) / c["ccn_z1e"]), 1.0),
                    c["ccn_ncn0"])
    lt, (_, _, x3, x4), _ = _SK_TABLE
    iu, ju = sk_ij
    ncn_loc = _fmin(_fmax(ncn, c["sk_x3_lo"]), c["sk_x3_hi"])
    ku = jnp.minimum(jnp.floor((ncn_loc - c["sk_x3_lo"]) * c["sk_o3"]).astype(jnp.int32),
                     len(x3) - 2)
    wcb_loc = _fmin(_fmax(wcb, c["sk_x4_lo"]), c["sk_x4_hi"])
    lu = jnp.minimum(jnp.floor((wcb_loc - c["sk_x4_lo"]) * c["sk_o4"]).astype(jnp.int32),
                     len(x4) - 2)
    tsub = jnp.asarray(lt[iu:iu + 2, ju:ju + 2])                      # (2, 2, 129, 11)
    off = jnp.arange(2)
    h1 = tsub[:, :, ku[:, None, None] + off[:, None], lu[:, None, None] + off[None, :]]
    h2 = h1[0] + (h1[1] - h1[0]) * c["sk_o1"] * c["sk_dr2"]           # (2, ncol, 2, 2)
    h3 = h2[0] + (h2[1] - h2[0]) * c["sk_o2"] * c["sk_dls"]           # (ncol, 2, 2)
    d3 = (ncn_loc - jnp.asarray(x3)[ku])[:, None]
    h4 = h3[:, 0, :] + (h3[:, 1, :] - h3[:, 0, :]) * c["sk_o3"] * d3  # (ncol, 2)
    nccn = h4[:, 0] + (h4[:, 1] - h4[:, 0]) * c["sk_o4"] * (wcb_loc - jnp.asarray(x4)[lu])
    nccn = sw.min(nccn, c["ccn_ncn0"])
    xn = c["ccn_etas"] * nccn - nc
    nuc_n = sw.pos(_fmax(xn, 0.0), xn, jnp.abs(c["ccn_etas"] * nccn) + jnp.abs(nc))
    nuc_q = sw.min(nuc_n * c["c_x_min"], qv)
    nuc_n = nuc_q / c["c_x_min"]
    return (if_(act, qv - nuc_q, qv), if_(act, qc + nuc_q, qc), if_(act, nc + nuc_n, nc))


def _set_default_n(c, qc, nc, qr, nr, sw=_HARD):
    """set_default_n for cloud (no prognostic CCN) and rain, density units (number floors:
    presence class, vote V82)."""
    fire_c = and_(sw.pres(qc > 0.0, qc, 0.0), _lt(sw, nc < c["defn_eps"], nc, c["defn_eps"]))
    nc = if_(fire_c, qc * c["six"] / c["qnc_den"], nc)
    ok = sw.pres(qr >= c["qnr_min"], qr, c["qnr_min"])
    qnr = if_(ok, c["qnr_n0"] * _exp(_log(jnp.where(nonzero(ok), qr, 1.0) * c["six"]
                                          / c["qnr_den"]) * c["quarter"]), 0.0)   # no log(0) in masked cells
    nr = if_(and_(sw.pres(qr > 0.0, qr, 0.0), _lt(sw, nr < c["defn_eps"], nr, c["defn_eps"])), qnr, nr)
    return nc, nr


def _autoconversion_sb(c, dt, rhocld, qc, nc, qr, nr, sw=_HARD, *, tke_pair=None, turb_len=None):
    """autoconversionSB with optional Onishi enhancement."""
    x_c = _meanmass(c, qc, nc, c["c_x_min"], c["c_x_max"], sw)
    au = c["k_au"] * (qc * qc) * (x_c * x_c) * dt * rhocld
    tau = sw.min(sw.max(1.0 - qc / (qc + qr + c["au_eps"]), c["au_eps"]), c["au_tau_max"])
    tk2 = _pow(tau, c["au_k2"])
    om = 1.0 - tk2
    phi = c["au_k1"] * tk2 * (om * (om * om))
    au = au * (1.0 + phi / ((1.0 - tau) * (1.0 - tau)))
    if tke_pair is not None:
        au = au * _warm_alt.onishi_autoconversion(c, x_c, tke_pair, turb_len, sw)
    au = sw.min(qc, au)
    au = _pos0(sw, _fmax(au, 0.0), au)
    sc = c["k_sc"] * (qc * qc) * dt * rhocld
    on = sw.pres(qc > c["q_crit"], qc, c["q_crit"])
    return (if_(on, qc - au, qc), if_(on, nc - sw.min(nc, sc), nc),
            if_(on, qr + au, qr), if_(on, nr + au * c["x_s_i"], nr))


def _accretion_sb(c, dt, qc, nc, qr, sw=_HARD, *, nr=None, tke_pair=None, turb_len=None):
    """accretionSB with optional Onishi enhancement."""
    tau = sw.min(sw.max(1.0 - qc / (qc + qr + c["au_eps"]), c["au_eps"]), 1.0)
    r = tau / (tau + c["ac_k1"])
    r2 = r * r
    ac = c["ac_kr"] * qc * qr * (r2 * r2) * dt
    if tke_pair is not None:
        ac = ac * _warm_alt.onishi_accretion(c, qr, nr, tke_pair, turb_len, sw)
    ac = sw.min(qc, ac)
    x_c = _meanmass(c, qc, nc, c["c_x_min"], c["c_x_max"], sw)
    on = and_(sw.pres(qc > 0.0, qc, 0.0), sw.pres(qr > 0.0, qr, 0.0))
    return (if_(on, qc - ac, qc), if_(on, nc - sw.min(nc, ac / x_c), nc), if_(on, qr + ac, qr))


def _rain_selfcollection_sb(c, dt, rhocorr, qr, nr, sw=_HARD, *, tke_pair=None, turb_len=None):
    """rain_selfcollectionSB: SB2001 self-collection + Seifert (2008) breakup."""
    d_r = _rain_diameter(c, _meanmass(c, qr, nr, c["r_x_min"], c["r_x_max"], sw))
    sc = c["sc_krr"] * nr * qr * rhocorr * dt
    if tke_pair is not None:
        sc = sc * _warm_alt.onishi_accretion(c, qr, nr, tke_pair, turb_len, sw)
    br = if_(sw.cgt(d_r > c["sc_dmin"], d_r, c["sc_dmin"]),
             sw.min(c["sc_kbr"] * (d_r - c["sc_dbr"]) + 1.0, c["sc_brmax"]) * sc, 0.0)
    return if_(sw.pres(qr > 0.0, qr, 0.0), nr - sw.min(nr, sc - br), nr)


def _rain_evaporation(c, dt, rhocorr, tk, pres, qv, qc, qr, nr, sw=_HARD, *, luse_mu_Dm_rain=False):
    """rain_evaporation (Seifert 2008), rain_gfak = 1. The mue6
    D_m <= D_br switch stays hard: both arms are 1 with zero slope there (C1, vote V88)."""
    e_d = qv * c["rv"] * tk
    e_sw = _e_ws(c, tk)
    s_sw = e_d / e_sw - 1.0
    d_vtp = _diffusivity(c, tk, pres)
    g_d = c["two_pi"] / (c["alv2"] / (c["kt_rv"] * (tk * tk)) + c["rv"] * tk / (d_vtp * e_sw))
    x_r = _meanmass(c, qr, nr, c["r_x_min"], c["r_x_max"], sw)
    d_m = _rain_diameter(c, x_r)
    mue = _setup_ext.rain_mue_dm_relation(c, d_m, sw) if luse_mu_Dm_rain else c["mue"]
    lam = _exp(c["third"] * _log(c["pi6_rhow"] * (mue + 3.0) * (mue + 2.0) * (mue + 1.0) / x_r))
    gfak = c["g0"] + mue * (c["g1"] + mue * (c["g2"] + mue * (c["g3"] - mue * c["g4"])))
    bex = c["beta"] * _exp(-(c["gama"] * d_m))
    vm = sw.pos(_fmax(c["alfa"] - bex, 0.0), c["alfa"] - bex, jnp.abs(c["alfa"]) + jnp.abs(bex))
    f_v = c["rain_a_ven"] + c["rain_b_ven_nsc"] * gfak * jnp.sqrt(vm / c["nu_l"] * rhocorr / lam)
    dd = d_m - c["ev_dbr"]
    a1 = c["m6a"] * dd
    a2 = c["m6c"] * dd
    mue6 = jnp.where(d_m <= c["ev_dbr"], c["m6b"] * _tanh(a1 * a1) + 1.0,
                     c["m6d"] * _tanh(a2 * a2) + 1.0)
    gamma_eva = c["rain_gfak"] * (c["ev_dbr"] / d_m) * _exp(-(c["m6e"] * mue6))
    eva_q = g_d * nr * (mue + 1.0) / lam * f_v * s_sw * dt
    eva_n = gamma_eva * eva_q / x_r
    eva_q = sw.min(_pos0(sw, _fmax(-eva_q, 0.0), -eva_q), qr)
    eva_n = sw.min(_pos0(sw, _fmax(-eva_n, 0.0), -eva_n), nr)
    on = and_(sw.cgt(s_sw < 0.0, e_sw, e_d), sw.pres(qr > 0.0, qr, 0.0),
              _lt(sw, qc < c["q_crit"], qc, c["q_crit"]))
    return if_(on, qv + eva_q, qv), if_(on, qr - eva_q, qr), if_(on, nr - eva_n, nr)


def _rain_sedi_shape(c, d_m, qc, sw):
    fit = _setup_ext.rain_mue_dm_relation(c, d_m, sw)
    if qc is None:
        return fit
    clear = sw.pres(qc < c["q_crit"], c["q_crit"], qc)
    return if_(clear, fit, c["mue"])


def _sedi_vel_rain(c, qr, nr, rhocorr, sw=_HARD, *, explicit=False, luse_mu_Dm_rain=False, qc=None):
    """Driver mean mass and rain fall speeds, including the optional ICON cloud gate."""
    d_m = _rain_diameter(c, _meanmass(c, qr, nr, c["r_x_min"], c["r_x_max"], sw))
    mue = _rain_sedi_shape(c, d_m, qc, sw) if luse_mu_Dm_rain else c["mue"]
    third = -c["third"] if explicit else c["sedi_third"]
    d_p = d_m * _exp(third * _log((mue + 3.0) * (mue + 2.0) * (mue + 1.0)))
    lg = _log(1.0 + c["gama"] * d_p)
    vn = sw.max(c["alfa"] - c["beta"] * _exp(-((mue + 1.0) * lg)), c["vsedi_min"])
    vq = sw.max(c["alfa"] - c["beta"] * _exp(-((mue + 4.0) * lg)), c["vsedi_min"])
    on = sw.pres(qr > c["q_crit"], qr, c["q_crit"])
    return if_(on, vn * rhocorr, 0.0), if_(on, vq * rhocorr, 0.0)


def _implicit_core(q, vsed_new, vsed_now, flux_new, flux_now, rdzdt, name="rain", sw=_HARD):
    """mo_2mom_mcrph_driver.f90 implicit_core.  MIN keeps its first operand at the 0 == 0 tie
    (vote V89); the single-term MAX(., 0) is the presence-band positive part (V83)."""
    vsed_new = 0.5 * (vsed_now + vsed_new)
    flux_sum = flux_new + flux_now
    _branch(f"sedi.{name}_flux_cap", vsed_now * q > flux_sum)
    m = min_tie_first(sw, vsed_now * q, flux_sum)
    flux_now = _pos0(sw, _fmax(m, 0.0), m)
    q_sum = q + rdzdt * (flux_sum - flux_now)
    q_impl = 1.0 / (1.0 + vsed_new * rdzdt)
    q_star = q_impl * q_sum
    return q_star, q_sum - q_star, q_impl, vsed_new, flux_now


def _implicit_time(q, q_sum, q_impl, vsed_new, vsed_now, name="rain", sw=_HARD):
    """mo_2mom_mcrph_driver.f90 implicit_time: (q, flux_new, vsed_new).  MAX(0, .) =
    ``clip_q`` with scale q_impl (|q_sum| + |q|): exact whenever both terms are >= 0 (V89)."""
    x = q_impl * (q_sum + q)
    _branch(f"sedi.{name}_neg_clip", x < 0.0)
    q = clip_q(sw, _fmax(0.0, x), x, q_impl * (jnp.abs(q_sum) + jnp.abs(q)))
    return q, q * vsed_new, vsed_now


def _set_default_n_ice(c, qi, ni, qs, ns, qg, ng, qh, nh, sw=_HARD):
    """set_default_n for ice (set_qni), snow (set_qns), graupel (set_qng) and hail
    (set_qnh_expPSD_N0const(q, 750, 1e6)), density units; masked log arguments as in
    :func:`_set_default_n`.  Returns (ni, ns, ng, nh)."""
    def pdf(q, n0, den, ex):          # N0 * EXP(LOG(q/den)*ex) if q >= 1e-20 else 0
        ok = sw.pres(q >= c["qnr_min"], q, c["qnr_min"])
        return if_(ok, n0 * _exp(_log(jnp.where(nonzero(ok), q, 1.0) / den) * ex), 0.0)
    fire = lambda q, n: and_(sw.pres(q > 0.0, q, 0.0), _lt(sw, n < c["defn_eps"], n, c["defn_eps"]))  # noqa: E731
    for sp, q, n in (("ice", qi, ni), ("snow", qs, ns), ("graupel", qg, ng), ("hail", qh, nh)):
        _branch(f"set_default_n.{sp}", nonzero(fire(q, n)))
    ni = if_(fire(qi, ni), qi / c["qni_div"], ni)
    ns = if_(fire(qs, ns), pdf(qs, c["qns_n0"], c["qns_den"], c["qns_exp"]), ns)
    ng = if_(fire(qg, ng), pdf(qg, c["qng_n0"], c["qng_den"], c["qng_exp"]), ng)
    nh = if_(fire(qh, nh), pdf(qh, c["qnh_n0"], c["qnh_den"], c["quarter"]), nh)
    return ni, ns, ng, nh


def _number_limits(c, sp, q, n, sw=_HARD):
    """clouds_twomoment / prepare_twomoment size limits: MIN(n, q/x_min), MAX(n, q/x_max)."""
    return sw.max(sw.min(n, q / c[f"{sp}_x_min"]), q / c[f"{sp}_x_max"])


def _limit_numbers_batched(c, state, sw):
    """Apply both number limits to all precipitating species in one array call."""
    species, q_keys, n_keys = zip(*_SPECIES_QN)
    q = jnp.stack([state[k] for k in q_keys])
    n = jnp.stack([state[k] for k in n_keys])
    batch = _batch_coefficients(c, species, ("x_min", "x_max"))
    shape = (len(species),) + (1,) * (q.ndim - 1)
    limits = _number_limits({k: v.reshape(shape) for k, v in batch.items()}, "batch", q, n, sw)
    state.update(zip(n_keys, limits))


def _clouds_twomoment_level(c, dt, lev, s, sw=_HARD, *, auto_typ=3, nuc_c_typ=7, nuc_typ=6,
                           turb_len=None, luse_mu_Dm_rain=False, lprogmelt=False, lwf_raw_icon=False,
                           sk_ij=_SK_IJ):
    """clouds_twomoment (mo_2mom_mcrph_main.f90:477-757) on one level, ``iicephase = 1``,
    Segal-Khain and SB2001 by default, NWP inwp_gscp = 4 (simple graupel / hail
    melting), in the source's call order.  ``s``: density-unit species dict (qv, qc, qnc, qr,
    qnr, qi, qni, qs, qns, qg, qng, qh, qnh, ninact); returns the updated dict (rule S25)."""
    s = dict(s)
    batch_species = _can_batch_species(c, sw)
    tk, pres, rc, rl = lev["tk"], lev["pres"], lev["rhocorr"], lev["rhocld"]
    zero = jnp.zeros_like(tk)                                    # dep_rate_ice/snow = 0
    if nuc_c_typ in _SK_CCN_TYPES:
        s["qv"], s["qc"], s["qnc"] = _ccn_activation(
            c, lev, s["qv"], s["qc"], s["qnc"], sw, sk_ij=sk_ij)
    else:
        s["qv"], s["qc"], s["qnc"] = ccn_activation_hdcp2(
            c, pres, lev["w_hi"], s["qv"], s["qc"], s["qnc"], sw)
    s["qnc"], s["qnr"] = _set_default_n(c, s["qc"], s["qnc"], s["qr"], s["qnr"], sw)
    s["qni"], s["qns"], s["qng"], s["qnh"] = _set_default_n_ice(
        c, s["qi"], s["qni"], s["qs"], s["qns"], s["qg"], s["qng"], s["qh"], s["qnh"], sw)
    s["qnc"] = sw.min(sw.max(s["qnc"], s["qc"] / c["c_x_max"]), s["qc"] / c["c_x_min"])
    # --- ice block (iicephase = 1), main.f90:567-681 ---
    s["qv"], s["qi"], s["qni"], s["ninact"] = _ice_nucleation_homhet(
        c, tk, pres, lev["w_hi"], s["qv"], s["qc"], s["qi"], s["qni"], s["ninact"], sw, nuc_typ=nuc_typ)
    s["qc"], s["qnc"], s["qi"], s["qni"] = _cloud_freeze(c, dt, tk, s["qc"], s["qnc"], s["qi"], s["qni"], sw)
    s["qni"] = _ice_number_clamp(c, s["qi"], s["qni"], sw)
    (s["qv"], s["qi"], s["qni"], s["qs"], s["qns"], s["qg"], s["qng"], s["qh"], s["qnh"], dri,
     drs) = _vapor_dep_relaxation(c, dt, tk, pres, rc, s["qv"], s["qi"], s["qni"], s["qs"],
                                  s["qns"], s["qg"], s["qng"], s["qh"], s["qnh"], zero, zero, sw)
    s["qi"], s["qni"], s["qs"], s["qns"] = _ice_selfcollection(c, dt, tk, rc, s["qi"], s["qni"],
                                                               s["qs"], s["qns"], sw)
    s["qns"] = _snow_selfcollection(c, dt, tk, rc, s["qs"], s["qns"], sw)

    def ppc(cs, ps, pair, qa, na, qp):
        s[qa], s[na], s[qp] = _particle_particle_collection(c, cs, ps, pair, dt, tk, rc, s[qa],
                                                             s[na], s[qp], s["qn" + qp[1]], sw)

    def ppc_ice_snow(ps, pairs, qp):
        # Ice changes the collector mass seen by the subsequent snow collection.
        q_keys, n_keys = ("qi", "qs"), ("qni", "qns")
        batch = _batch_coefficients(c, ("ice", "snow"), (
            "x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel", "svel2"))
        pair_batch = _batch_coefficients(c, pairs, _PAIR_FIELDS)
        n_p = s["qn" + qp[1]]

        def collect(q_p, inputs):
            q, n, coefficients, pair = inputs
            q, n, q_p = _particle_particle_collection(
                c | coefficients | pair, "batch", ps, "batch", dt, tk, rc, q, n, q_p, n_p, sw)
            return q_p, (q, n)

        s[qp], (q_new, n_new) = jax.lax.scan(
            collect, s[qp], (jnp.stack([s[k] for k in q_keys]), jnp.stack([s[k] for k in n_keys]),
                             batch, pair_batch))
        s.update(zip(q_keys, q_new))
        s.update(zip(n_keys, n_new))

    ppc("ice", "snow", "sic", "qi", "qni", "qs")
    s["qng"] = _graupel_selfcollection(c, dt, tk, rc, s["qg"], s["qng"], sw)
    if batch_species:
        ppc_ice_snow("graupel", ("gic", "gsc"), "qg")
    else:
        ppc("ice", "graupel", "gic", "qi", "qni", "qg")
        ppc("snow", "graupel", "gsc", "qs", "qns", "qg")
    s["qg"], s["qng"], s["qh"], s["qnh"] = _graupel_hail_conv_wet(
        c, tk, pres, s["qc"], s["qr"], s["qi"], s["qs"], s["qg"], s["qng"], s["qh"], s["qnh"], sw)
    if batch_species:
        ppc_ice_snow("hail", ("hic", "hsc"), "qh")
    else:
        ppc("ice", "hail", "hic", "qi", "qni", "qh")
        ppc("snow", "hail", "hsc", "qs", "qns", "qh")
    rim = ("qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng")
    for sp, dr in (("ice", dri), ("snow", drs)):
        out = _ice_snow_riming(c, sp, dt, tk, rl, rc, dr, *(s[k] for k in rim), sw=sw)
        s.update(zip(rim, out))
    if batch_species:
        species = ("hail", "graupel")
        q_keys, n_keys = ("qh", "qg"), ("qnh", "qng")
        shared = ("qc", "qnc", "qr", "qnr", "qi", "qni")
        batch = _batch_coefficients(c, species, (
            "x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel",
            "q_crit_c", "d_crit_c", "ecoll_c", "rime_c1"))
        cloud_batch = _batch_coefficients(c, ("hcr", "gcr"), _PAIR_FIELDS)
        rain_fields = tuple(f for f in _PAIR_FIELDS if f not in ("delta_q_aa", "theta_q_aa"))
        rain_batch = _batch_coefficients(c, ("hrr", "grr"), rain_fields)

        def rime(carry, inputs):
            qp, np_, coeffs, cloud, rain = inputs
            cb = c | coeffs
            qp, np_, qc, nc, qr, nr, qi, ni = _particle_cloud_riming(
                cb | cloud, "batch", "batch", dt, tk, rl, rc, qp, np_, *carry, sw=sw)
            qp, np_, qr, nr, qi, ni = _particle_rain_riming(
                cb | rain, "batch", "batch", dt, tk, rc, qp, np_, qr, nr, qi, ni, sw=sw)
            return (qc, nc, qr, nr, qi, ni), (qp, np_)

        # Carry the collectors' shared reservoirs in the original hail-then-graupel order.
        carry, (q_new, n_new) = jax.lax.scan(
            rime, tuple(s[k] for k in shared),
            (jnp.stack([s[k] for k in q_keys]), jnp.stack([s[k] for k in n_keys]),
             batch, cloud_batch, rain_batch))
        s.update(zip(shared, carry))
        s.update(zip(q_keys, q_new))
        s.update(zip(n_keys, n_new))
    else:
        for sp, q, n in (("hail", "qh", "qnh"), ("graupel", "qg", "qng")):
            ck = (q, n, "qc", "qnc", "qr", "qnr", "qi", "qni")
            s.update(zip(ck, _particle_cloud_riming(c, sp, sp[0] + "cr", dt, tk, rl, rc, *(s[k] for k in ck), sw=sw)))
            rk = (q, n, "qr", "qnr", "qi", "qni")
            s.update(zip(rk, _particle_rain_riming(c, sp, sp[0] + "rr", dt, tk, rc, *(s[k] for k in rk), sw=sw)))
    fk = ("qr", "qnr", "qi", "qni", "qg", "qng", "qh", "qnh")
    s.update(zip(fk, _rain_freeze(c, dt, tk, *(s[k] for k in fk), sw=sw)))
    mk = ("qi", "qni", "qc", "qnc", "qr", "qnr")
    s.update(zip(mk, _ice_melting(c, tk, *(s[k] for k in mk), sw=sw)))
    s["qs"], s["qns"], s["qr"], s["qnr"] = _snow_melting(
        c, dt, tk, s["qv"], rc, s["qs"], s["qns"], s["qr"], s["qnr"], sw)
    if lprogmelt:
        from . import _icon_2mom_lwf as lwf

        gta = lwf.prepare_melting_lwf(c, tk, pres, lev["rho"], s["qv"], sw)
        for sp, q, n, ql in lwf.LWF_SPECIES:
            if not lwf_raw_icon:
                s[ql] = lwf.liquid_subset(s[q], s[ql], sw)
            keys = (q, n, ql, "qr", "qnr")
            s.update(zip(keys, lwf.particle_melting_lwf(
                c, sp, dt, *(s[k] for k in keys), gta, sw, raw_icon=lwf_raw_icon)))
    else:
        for fn, q, n in ((_graupel_melting, "qg", "qng"), (_hail_melting_simple, "qh", "qnh")):
            s[q], s[n], s["qr"], s["qnr"] = fn(c, dt, tk, s["qv"], rc, s[q], s[n], s["qr"], s["qnr"], sw)
    if batch_species:
        q_keys, n_keys = ("qs", "qg", "qh"), ("qns", "qng", "qnh")
        batch = _batch_coefficients(c, ("snow", "graupel", "hail"), (
            "x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel", "a_f", "b_f", "c_i"))

        def evaporate(qv, inputs):
            q, n, coeffs = inputs
            qv, q, n = _evaporation(c | coeffs, "batch", dt, tk, qv, rc, q, n, sw)
            return qv, (q, n)

        # Each species reads the vapor updated by its predecessor.
        s["qv"], (q_new, n_new) = jax.lax.scan(
            evaporate, s["qv"], (jnp.stack([s[k] for k in q_keys]),
                                 jnp.stack([s[k] for k in n_keys]), batch))
        s.update(zip(q_keys, q_new))
        s.update(zip(n_keys, n_new))
    else:
        for sp, q, n in (("snow", "qs", "qns"), ("graupel", "qg", "qng"), ("hail", "qh", "qnh")):
            s["qv"], s[q], s[n] = _evaporation(c, sp, dt, tk, s["qv"], rc, s[q], s[n], sw)
    # --- warm rain, rain evaporation ---
    tke = (lev["tke_hi"], lev["tke_lo"]) if turb_len is not None else None
    if auto_typ == 3:
        s["qc"], s["qnc"], s["qr"], s["qnr"] = _autoconversion_sb(
            c, dt, rl, s["qc"], s["qnc"], s["qr"], s["qnr"], sw, tke_pair=tke, turb_len=turb_len)
        s["qc"], s["qnc"], s["qr"] = _accretion_sb(
            c, dt, s["qc"], s["qnc"], s["qr"], sw, nr=s["qnr"], tke_pair=tke, turb_len=turb_len)
    elif auto_typ != 0:
        s["qc"], s["qnc"], s["qr"], s["qnr"] = _warm_alt.autoconversion(
            c, dt, rl, s["qc"], s["qnc"], s["qr"], s["qnr"], sw, auto_typ, tke, turb_len)
        s["qc"], s["qnc"], s["qr"] = _warm_alt.accretion(
            c, dt, s["qc"], s["qnc"], s["qr"], s["qnr"], sw, auto_typ, tke, turb_len)
    if auto_typ != 0:
        s["qnr"] = _rain_selfcollection_sb(
            c, dt, rc, s["qr"], s["qnr"], sw, tke_pair=tke, turb_len=turb_len)
    s["qv"], s["qr"], s["qnr"] = _rain_evaporation(c, dt, rc, tk, pres, s["qv"], s["qc"], s["qr"],
                                                   s["qnr"], sw, luse_mu_Dm_rain=luse_mu_Dm_rain)
    # --- size limits for all hydrometeors ---
    s["qnc"] = sw.min(sw.max(sw.min(s["qnc"], s["qc"] / c["c_x_min"]), s["qc"] / c["c_x_max"]),
                       c["nc_hard_max"])
    if batch_species:
        _limit_numbers_batched(c, s, sw)
    else:
        for sp, q, n in _SPECIES_QN:
            s[n] = _number_limits(c, sp, s[q], s[n], sw)
    if lprogmelt and not lwf_raw_icon:
        for _, q, _, ql in lwf.LWF_SPECIES:
            s[ql] = lwf.liquid_subset(s[q], s[ql], sw)
    return s


# ---------------------------------------------------------------------------------------------
# Stage S3: ice processes of clouds_twomoment (mo_2mom_mcrph_processes.f90), density units,
# (ncol, nlev) or per-level arrays, Fortran operation order.  Called by
# :func:`_clouds_twomoment_level` (stage S5).  Rules S17-S21 in port/RULES.md.
# ---------------------------------------------------------------------------------------------
def _ice_nucleation_het_philips(c, tk, qv, qc, qi, ni, n_inact, sw=_HARD):
    """ice_nucleation_het_philips (iphillips 2010, nuc_typ 6, use_prog_in = .FALSE.).
    ``xt, xs, ssr`` are default REAL (float32) locals; every mixed-kind operation promotes to
    float64 exactly where gfortran does (rule S17), the REAL(sp) tables stay float32 (S18)."""
    f32, f64 = jnp.float32, jnp.float64
    k32 = lambda k: jnp.asarray(c[k]).astype(f32)               # noqa: E731  exact (f32 values)
    e_si = _e_es(c, tk)
    ssi = qv * c["rv"] * tk / e_si
    # gate: temperature window, supersaturation over ice (e_d vs e_si), IN cap (votes V82/V84);
    # the table location caps and INT/AINT indices stay hard (C0 lookup, vote V85)
    act = and_(sw.tgt(tk < c["t_nuc"], c["t_nuc"] - tk), sw.tgt(tk > c["t_nuc_min"], tk - c["t_nuc_min"]),
               sw.cgt(ssi > 1.0, qv * c["rv"] * tk, e_si),
               sw.cgt(n_inact < c["ni_het_max"] * c["in_fact"], c["ni_het_max"] * c["in_fact"], n_inact))
    hact = nonzero(act)
    xt = (k32("ph_t0") - tk.astype(f32)) / k32("ph_ttstep")
    xt = _fmin(xt, k32("ph_ttcap"))
    tt = jnp.where(hact, xt, 0.0).astype(jnp.int32)               # INT: truncation; masked index 0
    axt = jnp.trunc(xt)
    a = (axt.astype(f64) + 1.0) - xt.astype(f64)                  # (AINT(xt) + 1.0_wp - xt)
    b = xt - axt                                                  # (xt - AINT(xt)): REAL(4)
    xs = (k32("ph_ss100") * (ssi - 1.0).astype(f32)) / k32("ph_ssstep")
    xs = _fmin(xs, k32("ph_sscap"))
    ss = jnp.maximum(1, jnp.where(hact, xs, 0.0).astype(jnp.int32))  # MAX(1, INT(xs)), integer
    ssr = _fmax(jnp.ones_like(xs), jnp.trunc(xs))                 # MAX(1.0, AINT(xs)): REAL(4)
    cc = (ssr.astype(f64) + 1.0) - xs.astype(f64)                 # (ssr + 1.0_wp - xs)
    d = xs - ssr                                                  # (xs - ssr): REAL(4)
    imm = sw.pres(qc > c["nuc_eps"], qc, c["nuc_eps"])
    himm = nonzero(imm)
    _branch("philips.active", hact)
    _branch("philips.immersion", hact & himm)
    _branch("philips.deposition", hact & ~himm)
    _branch("philips.xt_cap", hact & (xt == k32("ph_ttcap")))
    _branch("philips.xs_cap", hact & ~himm & (xs == k32("ph_sscap")))
    _branch("philips.xs_below_1", hact & ~himm & (xs < 1.0))
    infrac = []
    for tab in (_PHILLIPS_DUST, _PHILLIPS_SOOT, _PHILLIPS_ORGA):
        t_i = jnp.asarray(tab)
        im = a * t_i[tt, _PH_IMM_COL].astype(f64) + (b * t_i[tt + 1, _PH_IMM_COL]).astype(f64)
        de = (a * cc * t_i[tt, ss].astype(f64) + b.astype(f64) * cc * t_i[tt + 1, ss].astype(f64)
              + a * d.astype(f64) * t_i[tt, ss + 1].astype(f64)
              + (b * d * t_i[tt + 1, ss + 1]).astype(f64))
        infrac.append(if_(imm, im, de))
    ndiag = c["na_dust"] * infrac[0] + c["na_soot"] * infrac[1] + c["na_orga"] * infrac[2]
    _branch("philips.ndiag_cap", hact & (ndiag > c["ni_het_max"]))
    ndiag = sw.min(ndiag, c["ni_het_max"])
    xn = ndiag * c["in_fact"] - n_inact
    nuc_n = sw.pos(_fmax(xn, 0.0), xn, jnp.abs(ndiag * c["in_fact"]) + jnp.abs(n_inact))
    nuc_q = sw.min(nuc_n * c["ice_x_min"], qv)
    _branch("philips.vapour_limited", hact & (nuc_n * c["ice_x_min"] > qv))
    nuc_n = nuc_q / c["ice_x_min"]
    return (if_(act, qv - nuc_q, qv), if_(act, qi + nuc_q, qi), if_(act, ni + nuc_n, ni),
            if_(act, n_inact + nuc_n, n_inact))


def _ice_nucleation_homhet(c, tk, pres, w, qv, qc, qi, ni, n_inact, sw=_HARD, *, nuc_typ=6):
    """ice_nucleation_homhet: Phillips (2010) heterogeneous, then KHL06 homogeneous nucleation
    (nuc_typ 6: use_homnuc).  ``w`` = atmo%w(i,k), the half level above the cell.
    Differentiable mode: where the candidate / event weight is exactly 0, ssi and w are
    replaced by 2 and 1 (forward-identical; keeps sqrt / division gradients finite).
    Returns (qv, qi, ni, n_inact)."""
    if nuc_typ == 6:
        qv, qi, ni, n_inact = _ice_nucleation_het_philips(c, tk, qv, qc, qi, ni, n_inact, sw)
    else:
        qv, qi, ni, n_inact, _ = ice_nucleation_het_hdcp2(c, tk, qv, qc, qi, ni, n_inact, sw, nuc_typ)
    e_si = _e_es(c, tk)
    ssi = qv * c["rv"] * tk / e_si
    scr = c["scr_a"] - tk * c["scr_b"]
    cand = and_(sw.cgt(ssi > scr, ssi, scr), sw.tgt(tk < c["t_hom"], c["t_hom"] - tk),
                sw.cgt(ni < c["ni_hom_max"], c["ni_hom_max"], ni))
    if sw.diff:
        ssi = jnp.where(nonzero(cand), ssi, 2.0)
    x_i = _meanmass(c, qi, ni, c["ice_x_min"], c["ice_x_max"], sw)
    r_i = _exp(c["third"] * _log(x_i / c["ri_den"]))
    v_th = jnp.sqrt(c["vth_num"] * tk / c["vth_den"])
    flux = c["alpha_d"] * v_th / 4.0
    n_sat = e_si / (c["k_b"] * tk)
    a1 = c["a1_num"] / (c["a1_den"] * (tk * tk)) - c["grav"] / (c["rd"] * tk)
    a2 = 1.0 / n_sat
    a3 = c["a3_num"] / (c["cpd"] * pres * tk * c["m_a"])
    b1 = flux * c["svol"] * n_sat * (ssi - 1.0)
    b2 = flux / _diffusivity(c, tk, pres)
    ri_dot = b1 / (1.0 + b2 * r_i)
    r_ik = c["rik_fac"] * ni * (r_i * r_i) * ri_dot
    w_pre = (a2 + a3 * ssi) / (a1 * ssi) * r_ik
    w_pre = _pos0(sw, _fmax(w_pre, 0.0), w_pre)
    event = and_(cand, sw.cgt(w > w_pre, w, w_pre))
    if sw.diff:
        w = jnp.where(nonzero(event), w, 1.0)
    cool = c["cool_fac"] * w
    ctau = tk * (c["ctau_a"] * tk - c["ctau_b"]) + c["ctau_c"]
    tau = 1.0 / (ctau * cool)
    delta = b2 * c["khl_r0"]
    phi = a1 * ssi / (a2 + a3 * ssi) * (w - w_pre)
    opd = 1.0 + delta
    kappa = 2.0 * b1 * b2 * tau / (opd * opd)
    sqrtkap = jnp.sqrt(kappa)
    ren = 3.0 * sqrtkap / (2.0 + jnp.sqrt(1.0 + c["kappa_9"] * kappa / c["pi"]))
    r_imfc = c["four_pi"] * b1 / (b2 * b2) / c["svol"]
    r_im = r_imfc / opd * (delta * delta - 1.0 + (1.0 + 0.5 * kappa * (opd * opd)) * ren / sqrtkap)
    ni_hom = phi / r_im
    ri_0 = 1.0 + 0.5 * sqrtkap * ren
    ri_hom = (ri_0 * opd - 1.0) / b2
    mi_hom = c["ri_den"] * ni_hom * (ri_hom * (ri_hom * ri_hom))
    hc, he = nonzero(cand), nonzero(event)
    _branch("homhet.candidate", hc)
    _branch("homhet.event", he)
    _branch("homhet.quenched_w_le_wpre", hc & ~he)
    _branch("homhet.wpre_clamped_0", hc & ~(w_pre > 0.0))
    _branch("homhet.mi_hom_floor", he & (mi_hom < c["ice_x_min"]))
    _branch("homhet.ni_hom_cap", he & (ni_hom > c["ni_hom_max"]))
    mi_hom = sw.max(mi_hom, c["ice_x_min"])
    nuc_n = sw.min(ni_hom, c["ni_hom_max"])
    nuc_n = _pos0(sw, _fmax(nuc_n, 0.0), nuc_n)
    nuc_q = sw.min(nuc_n * mi_hom, qv)
    _branch("homhet.vapour_limited", he & (nuc_n * mi_hom > qv))
    return (if_(event, qv - nuc_q, qv), if_(event, qi + nuc_q, qi), if_(event, ni + nuc_n, ni),
            n_inact)


def _cloud_freeze(c, dt, tk, qc, nc, qi, ni, sw=_HARD):
    """cloud_freeze, homogeneous freezing of cloud droplets (nuc_c_typ /= 0).  The source's
    ``T_c > -30`` arm sits inside ``T_c < -30`` and is unreachable: not emitted (rule S19).
    Returns (qc, nc, qi, ni)."""
    t_c = tk - c["tmelt"]
    on = and_(sw.tgt(tk < c["tmelt"], c["tmelt"] - tk), sw.pres(qc > 0.0, qc, 0.0),
              sw.tgt(t_c < c["frz_tc_hom"], c["frz_tc_hom"] - t_c))
    inst = sw.tgt(t_c < c["frz_tc_inst"], c["frz_tc_inst"] - t_c)
    hon, hin = nonzero(on), nonzero(inst)
    x_c = _meanmass(c, qc, nc, c["c_x_min"], c["c_x_max"], sw)
    poly = (c["frz_p0"] - c["frz_p1"] * t_c - c["frz_p2"] * (t_c * t_c)
            - c["frz_p3"] * (t_c * (t_c * t_c)) - c["frz_p4"] * ((t_c * t_c) * (t_c * t_c)))
    j_hom = c["frz_jfac"] * _exp(poly * c["log_10"])
    fr_n = j_hom * qc * dt
    fr_q = j_hom * qc * x_c * dt * c["cloud_c_z"]
    _branch("cloud_freeze.instant", hon & hin)
    _branch("cloud_freeze.rate", hon & ~hin)
    _branch("cloud_freeze.rate_q_cap", hon & ~hin & (fr_q > qc))
    _branch("cloud_freeze.rate_n_cap", hon & ~hin & (fr_n > nc))
    fr_q = if_(inst, qc, sw.min(fr_q, qc))
    fr_n = if_(inst, nc, sw.min(fr_n, nc))
    qc1, nc1 = qc - fr_q, nc - fr_n
    _branch("cloud_freeze.n_from_mass", hon & (fr_q / c["c_x_max"] > fr_n))
    fr_n = sw.max(fr_n, fr_q / c["c_x_max"])
    return if_(on, qc1, qc), if_(on, nc1, nc), if_(on, qi + fr_q, qi), if_(on, ni + fr_n, ni)


def _ice_number_clamp(c, qi, ni, sw=_HARD):
    """clouds_twomoment after cloud_freeze (main.f90:569-577)."""
    _branch("ice_clamp.min", ni > qi / c["ice_x_min"])
    ni = sw.min(ni, qi / c["ice_x_min"])
    _branch("ice_clamp.max", ni < qi / c["ice_x_max"])
    return sw.max(ni, qi / c["ice_x_max"])


def _vapor_deposition_generic(c, sp, dt, rhocorr, g_i, s_si, q, n, sw=_HARD, *, return_mass=False):
    """vapor_deposition_generic: dep_q = 0 where q == 0 (presence class).

    Smooth relaxation also requests the mean mass for its number sink.
    """
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d = _diameter(c, sp, x)
    v = _velocity(c, sp, x) * rhocorr
    f_v = c[f"{sp}_a_f"] + c[f"{sp}_b_f"] * jnp.sqrt(d * v)
    _branch(f"vapor_dep.{sp}_fv_floor", (q != 0.0) & (c[f"{sp}_af_aven"] > f_v))
    f_v = sw.max(f_v, c[f"{sp}_af_aven"])
    rate = g_i * n * c[f"{sp}_c_i"] * d * f_v * s_si * dt
    if sw.diff and return_mass:
        return if_(sw.pres(q != 0.0, q, 0.0), rate, 0.0), x
    return jnp.where(q == 0.0, 0.0, rate) if not sw.diff else if_(sw.pres(q != 0.0, q, 0.0), rate, 0.0)


def _vapor_dep_relaxation(c, dt, tk, pres, rhocorr, qv, qi, ni, qs, ns, qg, ng, qh, nh,
                          dep_rate_ice, dep_rate_snow, sw=_HARD):
    """vapor_dep_relaxation (Morrison et al. relaxation, reduce_sublimation).  Gates: T < T_0
    (temperature), |qv - qsat_i| > eps and sum(tau) < eps (presence, in their units). ICON tests
    qv < qsat_i before applying the reservoir cap. Differentiable mode applies the cap at every
    comparison weight (V98) and replaces qvsidiff / xi_i divisors by 1 where their weight is
    exactly 0. MIN(dep, 0) uses the single-term form (V83). Returns
    (qv, qi, ni, qs, ns, qg, ng, qh, nh, dep_rate_ice, dep_rate_snow)."""
    cold = sw.tgt(tk < c["tmelt"], c["tmelt"] - tk)
    e_d = qv * c["rv"] * tk
    e_si = _e_es(c, tk)
    s_si = if_(cold, e_d / e_si - 1.0, 0.0)
    d_vtp = _diffusivity(c, tk, pres)
    g_i = if_(cold, c["four_pi"] / (c["als2"] / (c["kt_rv"] * (tk * tk))
                                    + c["rv"] * tk / (d_vtp * e_si)), 0.0)
    qs4, ns4 = (qi, qs, qg, qh), (ni, ns, ng, nh)
    reuse_mass = all(sw.w.values())
    if reuse_mass:
        # The deposition rate and its number sink use the same mean masses.
        dep, xs = zip(*(
            _vapor_deposition_generic(c, sp, dt, rhocorr, g_i, s_si, q, n, sw, return_mass=True)
            for sp, q, n in zip(_ICE_SPECIES, qs4, ns4)
        ))
    else:
        dep = [_vapor_deposition_generic(c, sp, dt, rhocorr, g_i, s_si, q, n, sw)
               for sp, q, n in zip(_ICE_SPECIES, qs4, ns4)]
    zdt = 1.0 / dt
    qsat_i = _e_es(c, tk) / (c["rv"] * tk)
    qvsidiff = qv - qsat_i
    aq = jnp.abs(qvsidiff)
    on = and_(cold, sw.pres(aq > c["dep_eps"], aq, c["dep_eps"]))
    qvd = sw.safe(qvsidiff, on)
    tau = [zdt / qvd * dq for dq in dep]
    xi_i = tau[0] + tau[1] + tau[2] + tau[3]
    small = _lt(sw, xi_i < c["dep_eps"], xi_i, c["dep_eps"])
    xid = sw.safe(xi_i, not_(small))
    xfac = if_(small, 0.0, qvsidiff / xid * (1.0 - _exp(-(dt * xid))))
    dep = [xfac * t for t in tau]
    sub = sw.cgt(qvsidiff < 0.0, qsat_i, qv)
    hon, hsub = nonzero(on), nonzero(sub)
    _branch("vapor_dep.active", hon)
    _branch("vapor_dep.saturated_skip", nonzero(cold) & ~hon)
    _branch("vapor_dep.xi_below_eps", hon & (xi_i < c["dep_eps"]))
    _branch("vapor_dep.sublimation", hon & hsub)
    for sp, dq, q in zip(_ICE_SPECIES, dep, qs4):
        _branch(f"vapor_dep.{sp}_limiter", hon & hsub & (-q > dq))
    if sw.diff:
        dep = [sw.max(dq, -q) for dq, q in zip(dep, qs4)]
    else:
        dep = [if_(sub, sw.max(dq, -q), dq) for dq, q in zip(dep, qs4)]
    dep_sum = dep[0] + dep[2] + dep[1] + dep[3]                  # ice + graupel + snow + hail
    if not reuse_mass:
        xs = [_meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
              for sp, q, n in zip(_ICE_SPECIES, qs4, ns4)]
    q_new = [q + dq for q, dq in zip(qs4, dep)]
    sink = [c["dep_n_fac"] * (_neg0(sw, dq) / x) for dq, x in zip(dep, xs)]
    n_pre = [n + sk for n, sk in zip(ns4, sink)]
    for sp, n_p in zip(_ICE_SPECIES, n_pre):
        _branch(f"vapor_dep.{sp}_n_floor", hon & (n_p < 0.0))
    n_new = [sw.pos(_fmax(n_p, 0.0), n_p, jnp.abs(n) + jnp.abs(sk))
             for n_p, n, sk in zip(n_pre, ns4, sink)]
    sel = lambda new, old: if_(on, new, old)                    # noqa: E731
    return (sel(qv - dep_sum, qv), sel(q_new[0], qi), sel(n_new[0], ni), sel(q_new[1], qs),
            sel(n_new[1], ns), sel(q_new[2], qg), sel(n_new[2], ng), sel(q_new[3], qh),
            sel(n_new[3], nh), sel(dep_rate_ice + dep[0], dep_rate_ice),
            sel(dep_rate_snow + dep[1], dep_rate_snow))


def _ice_melting(c, tk, qi, ni, qc, nc, qr, nr, sw=_HARD):
    """ice_melting: complete melting above tmelt, into cloud or rain by mean mass.
    Returns (qi, ni, qc, nc, qr, nr)."""
    on = and_(sw.tgt(tk > c["tmelt"], tk - c["tmelt"]), sw.pres(qi > 0.0, qi, 0.0))
    x_i = _meanmass(c, qi, ni, c["ice_x_min"], c["ice_x_max"], sw)
    to_rain = sw.cgt(x_i > c["c_x_max"], x_i, c["c_x_max"])
    _branch("ice_melting.to_rain", nonzero(on) & nonzero(to_rain))
    _branch("ice_melting.to_cloud", nonzero(on) & nonzero(not_(to_rain)))
    r, cl = and_(on, to_rain), and_(on, not_(to_rain))
    return (if_(on, 0.0, qi), if_(on, 0.0, ni), if_(cl, qc + qi, qc), if_(cl, nc + ni, nc),
            if_(r, qr + qi, qr), if_(r, nr + ni, nr))


def _melt_rates(c, sp, dt, tk, qv, rhocorr, q, n, fh, sw=_HARD):
    """Shared head of snow_melting / graupel_melting / hail_melting_simple: (x, melt_h * fh_q
    + melt_v * fv_q in source order, |melt_h * fh_q| + |melt_v * fv_q| = the positive-part
    scale of the melting rate)."""
    e_a = qv * c["rv"] * tk
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d = _diameter(c, sp, x)
    v = _velocity(c, sp, x) * rhocorr
    fv_q = c[f"{sp}_a_f"] + c[f"{sp}_b_f"] * jnp.sqrt(v * d)
    fh_q = fh * fv_q
    melt = c["melt_fac"] * d * n * dt
    melt_h = melt * c["con0_h"] * (tk - c["tmelt"])
    melt_v = melt * c["dv0"] * c["alv"] / c["rv"] * (e_a / tk - c["e3_t3"])
    a, b = melt_h * fh_q, melt_v * fv_q
    return x, a + b, jnp.abs(a) + jnp.abs(b)


def _melt_n_pos(sw, melt_q, q, x, n):
    """MAX((melt_q - q)/x + n, 0): positive part, scale (|melt_q| + |q|)/x + |n|."""
    xn = (melt_q - q) / x + n
    return sw.pos(_fmax(xn, 0.0), xn, (jnp.abs(melt_q) + jnp.abs(q)) / x + jnp.abs(n))


def _snow_melting(c, dt, tk, qv, rhocorr, qs, ns, qr, nr, sw=_HARD):
    """snow_melting.  Returns (qs, ns, qr, nr)."""
    on = and_(sw.tgt(tk > c["tmelt"], tk - c["tmelt"]), sw.pres(qs > 0.0, qs, 0.0))
    hon = nonzero(on)
    x_s, melt_q, msc = _melt_rates(c, "snow", dt, tk, qv, rhocorr, qs, ns, c["fh_snow"], sw)
    melt_n = sw.min(_melt_n_pos(sw, melt_q, qs, x_s, ns), ns)
    _branch("snow_melting.active", hon)
    _branch("snow_melting.q_cap", hon & (melt_q > qs))
    _branch("snow_melting.negative", hon & (melt_q < 0.0))
    melt_q = sw.min(qs, sw.pos(_fmax(melt_q, 0.0), melt_q, msc))
    melt_n = sw.min(ns, _pos0(sw, _fmax(melt_n, 0.0), melt_n))
    dtk = tk - c["tmelt"]
    inst = sw.tgt(dtk > c["snow_inst"], dtk - c["snow_inst"])
    _branch("snow_melting.instant", hon & nonzero(inst))
    melt_q = if_(inst, qs, melt_q)
    melt_n = if_(inst, ns, melt_n)
    qs1, ns1 = qs - melt_q, ns - melt_n
    _branch("snow_melting.n_floor", hon & (qs1 / c["snow_x_max"] > ns1))
    ns1 = sw.max(ns1, qs1 / c["snow_x_max"])
    return if_(on, qs1, qs), if_(on, ns1, ns), if_(on, qr + melt_q, qr), if_(on, nr + melt_n, nr)


def _melting_simple(c, sp, tune, dt, tk, qv, rhocorr, q, n, qr, nr, sw=_HARD):
    """graupel_melting / hail_melting_simple (identical up to species and tuning factor).
    Returns (q, n, qr, nr)."""
    on = and_(sw.tgt(tk > c["tmelt"], tk - c["tmelt"]), sw.pres(q > 0.0, q, 0.0))
    hon = nonzero(on)
    x, mq, msc = _melt_rates(c, sp, dt, tk, qv, rhocorr, q, n, c["fh_gh"], sw)
    melt_q = c[tune] * mq
    melt_n = sw.min(_melt_n_pos(sw, melt_q, q, x, n), n)
    _branch(f"{sp}_melting.active", hon)
    _branch(f"{sp}_melting.q_cap", hon & (melt_q > q))
    _branch(f"{sp}_melting.negative", hon & (melt_q < 0.0))
    melt_q = sw.min(q, melt_q)
    melt_q = sw.pos(_fmax(0.0, melt_q), melt_q, c[tune] * msc)
    melt_n = sw.min(n, melt_n)
    melt_n = _pos0(sw, _fmax(0.0, melt_n), melt_n)
    return if_(on, q - melt_q, q), if_(on, n - melt_n, n), if_(on, qr + melt_q, qr), if_(on, nr + melt_n, nr)


def _graupel_melting(c, dt, tk, qv, rhocorr, qg, ng, qr, nr, sw=_HARD):
    """graupel_melting.  Returns (qg, ng, qr, nr)."""
    return _melting_simple(c, "graupel", "melt_g_tune", dt, tk, qv, rhocorr, qg, ng, qr, nr, sw)


def _hail_melting_simple(c, dt, tk, qv, rhocorr, qh, nh, qr, nr, sw=_HARD):
    """hail_melting_simple (inwp_gscp /= 7).  Returns (qh, nh, qr, nr)."""
    return _melting_simple(c, "hail", "melt_h_tune", dt, tk, qv, rhocorr, qh, nh, qr, nr, sw)


def _evaporation(c, sp, dt, tk, qv, rhocorr, q, n, sw=_HARD):
    """evaporation of melting snow / graupel / hail (reduce_melting).  Returns (qv, q, n)."""
    on = and_(sw.pres(q > 0.0, q, 0.0), sw.tgt(tk > c["tmelt"], tk - c["tmelt"]))
    hon = nonzero(on)
    e_d = qv * c["rv"] * tk
    e_sw = _e_ws(c, tk)
    s_sw = e_d / e_sw - 1.0
    g_d = c["four_pi"] / (c["ev_ga"] + c["ev_gb"] / (c["dv0"] * e_sw))
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d = _diameter(c, sp, x)
    v = _velocity(c, sp, x) * rhocorr
    f_v = c[f"{sp}_a_f"] + c[f"{sp}_b_f"] * jnp.sqrt(v * d)
    eva_q = g_d * n * c[f"{sp}_c_i"] * d * f_v * s_sw * dt
    eva_q = _pos0(sw, _fmax(-eva_q, 0.0), -eva_q)
    eva_n = sw.min(eva_q / x, n)
    _branch(f"evaporation.{sp}_active", hon)
    _branch(f"evaporation.{sp}_evaporating", hon & (eva_q > 0.0))
    _branch(f"evaporation.{sp}_n_cap", hon & (eva_q / x > n))
    _branch(f"evaporation.{sp}_q_cap", hon & (eva_q > q))
    eva_q = sw.min(eva_q, q)
    return if_(on, qv + eva_q, qv), if_(on, q - eva_q, q), if_(on, n - eva_n, n)


# ---------------------------------------------------------------------------------------------
# Stage S4: collection, riming, graupel -> hail conversion, rain freezing
# (mo_2mom_mcrph_processes.f90, clouds_twomoment order main.f90:600-655), density units,
# Fortran operation order.  Called by :func:`_clouds_twomoment_level` (S5).  Rules S22-S25.
# ---------------------------------------------------------------------------------------------
def _table_index(xt, lo, odx, n):
    """S8: 0-based MIN(FLOOR((xt - x(1))*odx) + 1, n-1) - 1."""
    return jnp.minimum(jnp.floor((xt - lo) * odx).astype(jnp.int32), n - 2)


def _estick(c, tab, tk):
    """estick_ltab_equi on ltab_estick_<tab> (ice / snow / parti)."""
    t = _t2.ESTICK_TABLES[tab]
    x1, lt = jnp.asarray(t["x1"]), jnp.asarray(t["ltable"])
    t_loc = _fmin(_fmax(tk, c[f"est_{tab}_lo"]), c[f"est_{tab}_hi"])
    iu = _table_index(t_loc, c[f"est_{tab}_lo"], c[f"est_{tab}_odx"], x1.shape[0])
    return lt[iu] + (lt[iu + 1] - lt[iu]) * c[f"est_{tab}_odx"] * (t_loc - x1[iu])


def _incgfct_lookup(c, tab, x, upper):
    """incgfct_lower_lookup / incgfct_upper_lookup (the upper form subtracts from igf(n) and
    floors at 0)."""
    t = _t2.GAMMA_TABLES[tab]
    xx, igf = jnp.asarray(t["x"]), jnp.asarray(t["igf"])
    n = xx.shape[0]
    xt = _fmax(_fmin(x, xx[n - 1]), 0.0)
    iu = jnp.minimum(jnp.floor(xt * c[f"{tab}_odx"]).astype(jnp.int32), n - 2)
    d = (igf[iu + 1] - igf[iu]) * c[f"{tab}_odx"] * (xt - xx[iu])
    if upper:
        return _fmax(igf[n - 1] - igf[iu] - d, 0.0)
    return igf[iu] + d


def _dmin_wg(c, p, tk, qw, qi, sw=_HARD):
    """dmin_wg_gr_ltab_equi on the graupel table: 0 for T >= x2(n2), 999.99 below x2(1), else
    tetra-linear interpolation in the source's explicit expansion order.  The two outer
    temperature arms are temperature-class blends (vote V86); the location clamps and indices
    stay hard (C0 lookup, V85)."""
    dm = _t2.DMIN_WG_GRAUPEL
    lt = jnp.asarray(dm["ltable"])
    idx, frac = [], []
    for i, v in enumerate((p, tk, qw, qi), 1):
        x = jnp.asarray(dm[f"x{i}"])
        loc = _fmin(_fmax(v, c[f"dmin_x{i}_lo"]), c[f"dmin_x{i}_hi"])
        iu = _table_index(loc, c[f"dmin_x{i}_lo"], c[f"dmin_odx{i}"], x.shape[0])
        idx.append(iu)
        frac.append((c[f"dmin_odx{i}"], loc - x[iu]))
    iu, ju, ku, lu = idx
    h = {(a, b, cc, d): lt[iu + a, ju + b, ku + cc, lu + d]
         for a in (0, 1) for b in (0, 1) for cc in (0, 1) for d in (0, 1)}
    o1, d1 = frac[0]
    h2 = {(b, cc, d): h[0, b, cc, d] + (h[1, b, cc, d] - h[0, b, cc, d]) * o1 * d1
          for b in (0, 1) for cc in (0, 1) for d in (0, 1)}
    o2, d2 = frac[1]
    h3 = {(cc, d): h2[0, cc, d] + (h2[1, cc, d] - h2[0, cc, d]) * o2 * d2
          for cc in (0, 1) for d in (0, 1)}
    o3, d3 = frac[2]
    h4 = {d: h3[0, d] + (h3[1, d] - h3[0, d]) * o3 * d3 for d in (0, 1)}
    o4, d4 = frac[3]
    val = h4[0] + (h4[1] - h4[0]) * o4 * d4
    return if_(sw.tgt(tk >= c["dmin_x2_hi"], tk - c["dmin_x2_hi"]), 0.0,
               if_(sw.tgt(tk < c["dmin_x2_lo"], c["dmin_x2_lo"] - tk), c["dmin_cold"], val))


def _sel(on, new, old):
    return if_(on, new, old)


def _ice_selfcollection(c, dt, tk, rhocorr, qi, ni, qs, ns, sw=_HARD):
    """ice_selfcollection (ice -> snow).  ``v_i`` uses x_i**b_vel (pow), not
    particle_velocity.  Returns (qi, ni, qs, ns)."""
    x_i = _meanmass(c, qi, ni, c["ice_x_min"], c["ice_x_max"], sw)
    d_i = _diameter(c, "ice", x_i)
    on = and_(sw.pres(ni > 0.0, ni, 0.0), sw.pres(qi > c["q_crit_ii"], qi, c["q_crit_ii"]),
              sw.cgt(d_i > c["d_crit_ii"], d_i, c["d_crit_ii"]))
    hon = nonzero(on)
    e_coll = _estick(c, "ice", tk)
    v_i = c["ice_a_vel"] * _pow(x_i, c["ice_b_vel"]) * rhocorr
    self_n = (c["pi4"] * e_coll * c["ice_sc_delta_n"] * ni * ni * d_i * d_i
              * jnp.sqrt(c["ice_sc_theta_n"] * v_i * v_i + c["ice_2svel2"]) * dt)
    self_q = (c["pi4"] * e_coll * c["ice_sc_delta_q"] * ni * qi * d_i * d_i
              * jnp.sqrt(c["ice_sc_theta_q"] * v_i * v_i + c["ice_2svel2"]) * dt)
    _branch("ice_selfcoll.active", hon)
    _branch("ice_selfcoll.q_cap", hon & (self_q > qi))
    self_q = sw.min(self_q, qi)
    _branch("ice_selfcoll.n_xconv_cap", hon & (self_q / c["x_conv_ii"] < self_n))
    self_n = sw.min(sw.min(self_n, self_q / c["x_conv_ii"]), ni)
    return (_sel(on, qi - self_q, qi), _sel(on, ni - self_n, ni), _sel(on, qs + self_q, qs),
            _sel(on, ns + self_n / 2.0, ns))


def _snow_selfcollection(c, dt, tk, rhocorr, qs, ns, sw=_HARD):
    """snow_selfcollection.  Returns ns."""
    on = sw.pres(qs > c["q_crit"], qs, c["q_crit"])
    e_coll = _estick(c, "snow", tk)
    x_s = _meanmass(c, qs, ns, c["snow_x_min"], c["snow_x_max"], sw)
    d_s = _diameter(c, "snow", x_s)
    v_s = _velocity(c, "snow", x_s) * rhocorr
    self_n = (c["pi8"] * e_coll * ns * ns * c["snow_sc_delta_n"] * d_s * d_s
              * jnp.sqrt(c["snow_sc_theta_n"] * v_s * v_s + c["snow_2svel2"]) * dt)
    _branch("snow_selfcoll.active", nonzero(on))
    _branch("snow_selfcoll.n_cap", nonzero(on) & (self_n > ns))
    return _sel(on, ns - sw.min(self_n, ns), ns)


def _particle_particle_collection(c, cs, ps, pair, dt, tk, rhocorr, q_i, n_i, q_p, n_p, sw=_HARD):
    """particle_particle_collection: species ``cs`` (q_i, n_i) collected by ``ps`` (q_p, n_p)
    with collection_coeffs ``pair``.  Returns (q_i, n_i, q_p)."""
    on = and_(sw.pres(q_i > c["q_crit"], q_i, c["q_crit"]), sw.pres(q_p > c["q_crit"], q_p, c["q_crit"]))
    e_coll = _estick(c, "parti", tk)
    x_p = _meanmass(c, q_p, n_p, c[f"{ps}_x_min"], c[f"{ps}_x_max"], sw)
    d_p = _diameter(c, ps, x_p)
    v_p = _velocity(c, ps, x_p) * rhocorr
    x_i = _meanmass(c, q_i, n_i, c[f"{cs}_x_min"], c[f"{cs}_x_max"], sw)
    d_i = _diameter(c, cs, x_i)
    v_i = _velocity(c, cs, x_i) * rhocorr
    k = lambda f: c[f"{pair}_{f}"]                              # noqa: E731
    coll_n = (c["pi4"] * n_p * n_i * e_coll * dt
              * (k("delta_n_aa") * (d_p * d_p) + k("delta_n_ab") * d_p * d_i + k("delta_n_bb") * (d_i * d_i))
              * jnp.sqrt(k("theta_n_aa") * (v_p * v_p) - k("theta_n_ab") * v_p * v_i
                         + k("theta_n_bb") * (v_i * v_i) + c[f"{cs}_svel2"]))
    coll_q = (c["pi4"] * n_p * q_i * e_coll * dt
              * (k("delta_q_aa") * (d_p * d_p) + k("delta_q_ab") * d_p * d_i + k("delta_q_bb") * (d_i * d_i))
              * jnp.sqrt(k("theta_q_aa") * (v_p * v_p) - k("theta_q_ab") * v_p * v_i
                         + k("theta_q_bb") * (v_i * v_i) + c[f"{cs}_svel2"]))
    _branch(f"ppc_{pair}.active", nonzero(on))
    _branch(f"ppc_{pair}.q_cap", nonzero(on) & (coll_q > q_i))
    coll_n = sw.min(n_i, coll_n)
    coll_q = sw.min(q_i, coll_q)
    return _sel(on, q_i - coll_q, q_i), _sel(on, n_i - coll_n, n_i), _sel(on, q_p + coll_q, q_p)


def _graupel_selfcollection(c, dt, tk, rhocorr, qg, ng, sw=_HARD):
    """graupel_selfcollection.  Returns ng."""
    on = sw.pres(qg > c["q_crit"], qg, c["q_crit"])
    x_g = _meanmass(c, qg, ng, c["graupel_x_min"], c["graupel_x_max"], sw)
    d_g = _diameter(c, "graupel", x_g)
    v_g = _velocity(c, "graupel", x_g) * rhocorr
    self_n = c["graupel_sc_coll_n"] * (ng * ng) * (d_g * d_g) * v_g * dt
    wet = sw.tgt(tk > c["tcoll_gg_wet"], tk - c["tcoll_gg_wet"])
    self_n = self_n * if_(wet, c["ecoll_gg_wet"], c["ecoll_gg"])
    _branch("graupel_selfcoll.wet", nonzero(on) & nonzero(wet))
    _branch("graupel_selfcoll.dry", nonzero(on) & nonzero(not_(wet)))
    return _sel(on, ng - sw.min(self_n, ng), ng)


def _graupel_hail_conv_wet(c, tk, pres, qc, qr, qi, qs, qg, ng, qh, nh, sw=_HARD):
    """graupel_hail_conv_wet_gamlook (luse_dmin_wetgrowth_table = .true.): the part of the
    graupel spectrum above the wet-growth diameter becomes hail (upper incomplete gamma
    lookups on graupel_ltable1/2).  d_trenn > 0: presence class in m (V83/V84); differentiable
    mode: d_trenn replaced by 1 where the gate weight is exactly 0 (no log(0)).
    Returns (qg, ng, qh, nh)."""
    x_g = _meanmass(c, qg, ng, c["graupel_x_min"], c["graupel_x_max"], sw)
    d_g = _diameter(c, "graupel", x_g)
    n_g = qg / x_g
    qw_a = qr + qc
    cand = and_(sw.tgt(tk < c["tmelt"], c["tmelt"] - tk),
                sw.pres(qg > c["graupel_q_crit_c"], qg, c["graupel_q_crit_c"]),
                sw.pres(qw_a > c["wg_qw_min"], qw_a, c["wg_qw_min"]))
    qi_a = qi + qs
    d_trenn = _dmin_wg(c, pres, tk, qw_a, qi_a, sw)
    on = and_(cand, sw.pres(d_trenn > 0.0, d_trenn, 0.0),
              sw.cgt(d_trenn < c["wg_d_fac"] * d_g, c["wg_d_fac"] * d_g, d_trenn))
    hc, hon = nonzero(cand), nonzero(on)
    d_trenn = sw.safe(d_trenn, on)
    mu = c["graupel_mu"]
    xmin = _exp(_log(d_trenn / c["graupel_a_geo"]) * c["graupel_inv_b_geo"])
    lam = _exp(_log(c["graupel_g2"] / (c["graupel_g1"] * x_g)) * mu)
    xmin = _exp(_log(xmin) * mu)
    l_nm1 = _exp(_log(lam) * c["graupel_nm1"])
    n_0 = mu * n_g * l_nm1 / c["graupel_g1"]
    conv_n = n_0 / (mu * l_nm1) * _incgfct_lookup(c, "graupel_ltable1", lam * xmin, True)
    conv_q = (n_0 / (mu * _exp(_log(lam) * c["graupel_nm2"]))
              * _incgfct_lookup(c, "graupel_ltable2", lam * xmin, True))
    _branch("wetgrowth.candidate", hc)
    _branch("wetgrowth.dmin_cold_999", hc & (tk < c["dmin_x2_lo"]))
    _branch("wetgrowth.convert", hon)
    _branch("wetgrowth.n_cap", hon & (conv_n > n_g))
    _branch("wetgrowth.q_cap", hon & (conv_q > qg))
    conv_n = sw.min(conv_n, n_g)
    conv_q = sw.min(conv_q, qg)
    return (_sel(on, qg - conv_q, qg), _sel(on, n_g - conv_n, ng), _sel(on, qh + conv_q, qh),
            _sel(on, nh + conv_n, nh))


def _hm_factors(c, tk, order_t_first, sw=_HARD):
    """Hallett-Mossop mult_1 * mult_2 factors, clipped to [0, 1]; the source writes
    (T - T_min)*const in the ice/snow/rain riming and const*(T - T_min) in particle_cloud_riming.
    The clips are temperature clamps (T into [T_min, T_opt] and [T_opt, T_max]): with
    temperature_width_K > 0 a C1 clamp of T over that band (as the graupel snow-N0 clamp)."""
    wt = sw.w["temperature_width_K"]
    if wt:
        t1 = smooth_max_c1(smooth_min_c1(tk, c["t_mult_min"] + 1.0 / c["hm_c2"], wt), c["t_mult_min"], wt)
        t2 = smooth_max_c1(smooth_min_c1(tk, c["t_mult_max"], wt), c["t_mult_max"] + 1.0 / c["hm_c3"], wt)
        return (t1 - c["t_mult_min"]) * c["hm_c2"], (t2 - c["t_mult_max"]) * c["hm_c3"]
    if order_t_first:
        m1, m2 = (tk - c["t_mult_min"]) * c["hm_c2"], (tk - c["t_mult_max"]) * c["hm_c3"]
    else:
        m1, m2 = c["hm_c2"] * (tk - c["t_mult_min"]), c["hm_c3"] * (tk - c["t_mult_max"])
    return _fmax(0.0, _fmin(m1, 1.0)), _fmax(0.0, _fmin(m2, 1.0))


def _cloud_riming_gate(c, sw, sp, q_c, q_p, d_p, d_c):
    """(q_c > q_crit_c) & (q_p > q_crit_c(sp)) & (d_p > D_crit_c(sp)) & (d_c > D_crit_c)."""
    return and_(sw.pres(q_c > c["q_crit_c"], q_c, c["q_crit_c"]),
                sw.pres(q_p > c[f"{sp}_q_crit_c"], q_p, c[f"{sp}_q_crit_c"]),
                sw.cgt(d_p > c[f"{sp}_d_crit_c"], d_p, c[f"{sp}_d_crit_c"]),
                sw.cgt(d_c > c["d_crit_c"], d_c, c["d_crit_c"]))


def _riming_cloud_core(c, sp, pair, dt, rhocld, rhocorr, q_p, n_p, q_c, n_c, sw=_HARD):
    """riming_cloud_core.  Returns (rime_rate_qb, rime_rate_nb)."""
    x_p = _meanmass(c, q_p, n_p, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d_p = _diameter(c, sp, x_p)
    x_c = _meanmass(c, q_c, n_c, c["cloud_x_min"], c["cloud_x_max"], sw)
    d_c = _diameter(c, "cloud", x_c)
    on = _cloud_riming_gate(c, sw, sp, q_c, q_p, d_p, d_c)
    v_c = _velocity(c, "cloud", x_c) * rhocld
    v_p = _velocity(c, sp, x_p) * rhocorr
    e_coll = sw.min(c[f"{sp}_ecoll_c"], sw.max(c[f"{sp}_rime_c1"] * (d_c - c["d_crit_c"]), c["ecoll_min"]))
    k = lambda f: c[f"{pair}_{f}"]                              # noqa: E731
    rime_n = (c["pi4"] * e_coll * n_p * n_c * dt
              * (k("delta_n_aa") * (d_p * d_p) + k("delta_n_ab") * d_p * d_c + k("delta_n_bb") * (d_c * d_c))
              * jnp.sqrt(k("theta_n_aa") * (v_p * v_p) - k("theta_n_ab") * v_p * v_c
                         + k("theta_n_bb") * (v_c * v_c) + c[f"{sp}_svel2"]))
    rime_q = (c["pi4"] * e_coll * n_p * q_c * dt
              * (k("delta_q_aa") * (d_p * d_p) + k("delta_q_ab") * d_p * d_c + k("delta_q_bb") * (d_c * d_c))
              * jnp.sqrt(k("theta_q_aa") * (v_p * v_p) - k("theta_q_ab") * v_p * v_c
                         + k("theta_q_bb") * (v_c * v_c) + c[f"{sp}_svel2"]))
    _branch(f"{sp}_riming.cloud_core", nonzero(on))
    return if_(on, rime_q, 0.0), if_(on, rime_n, 0.0)


def _riming_rain_core(c, sp, pair, dt, rhocorr, q_a, n_a, q_r, n_r, sw=_HARD):
    """riming_rain_core (rain_riming_coeffs ``pair``; the source's d_a*d_a / v_a*v_a products
    and its delta/theta index mix kept verbatim).  Returns (rime_rate_qa, rime_rate_qb,
    rime_rate_nb)."""
    x_a = _meanmass(c, q_a, n_a, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d_a = _diameter(c, sp, x_a)
    on = and_(sw.pres(q_r > c["q_crit"], q_r, c["q_crit"]), sw.pres(q_a > c["q_crit_r"], q_a, c["q_crit_r"]),
              sw.cgt(d_a > c["d_crit_r"], d_a, c["d_crit_r"]))
    x_r = _meanmass(c, q_r, n_r, c["rain_x_min"], c["rain_x_max"], sw)
    d_r = _diameter(c, "rain", x_r)
    v_r = _velocity(c, "rain", x_r) * rhocorr
    v_a = _velocity(c, sp, x_a) * rhocorr
    k = lambda f: c[f"{pair}_{f}"]                              # noqa: E731
    sv = c[f"{sp}_svel2"]
    rime_n = (c["pi4"] * n_a * n_r * dt
              * (k("delta_n_aa") * d_a * d_a + k("delta_n_ab") * d_a * d_r + k("delta_n_bb") * d_r * d_r)
              * jnp.sqrt(k("theta_n_aa") * v_a * v_a - k("theta_n_ab") * v_a * v_r
                         + k("theta_n_bb") * v_r * v_r + sv))
    rime_qr = (c["pi4"] * n_a * q_r * dt
               * (k("delta_n_aa") * d_a * d_a + k("delta_q_ab") * d_a * d_r + k("delta_q_bb") * d_r * d_r)
               * jnp.sqrt(k("theta_n_aa") * v_a * v_a - k("theta_q_ab") * v_a * v_r
                          + k("theta_q_bb") * v_r * v_r + sv))
    rime_qi = (c["pi4"] * n_r * q_a * dt
               * (k("delta_q_aa") * d_a * d_a + k("delta_q_ba") * d_a * d_r + k("delta_n_bb") * d_r * d_r)
               * jnp.sqrt(k("theta_q_aa") * v_a * v_a - k("theta_q_ba") * v_a * v_r
                          + k("theta_n_bb") * v_r * v_r + sv))
    _branch(f"{sp}_riming.rain_core", nonzero(on))
    z = lambda v: if_(on, v, 0.0)                               # noqa: E731
    return z(rime_qi), z(rime_qr), z(rime_n)


def _ice_snow_riming(c, sp, dt, tk, rhocld, rhocorr, dep_rate, qc, nc, qr, nr, qi, ni, qs, ns,
                     qg, ng, sw=_HARD):
    """ice_riming (``sp`` = "ice") / snow_riming (``sp`` = "snow"), llim_gr_prod_rain_riming =
    .FALSE. (grconvflag = .TRUE.).  The two sources differ in where the Hallett-Mossop splinters
    go and in operand orders; both kept verbatim.  Rate > 0 tests: presence class; dep_rate >=
    rime_qc + rime_qr: comparison (vote V84); smooth gates keep complementary arms summing to the
    parent weight (water conserved).  Returns (qc, nc, qr, nr, qi, ni, qs, ns, qg,
    ng)."""
    is_ice = sp == "ice"
    cpair, rpair = ("icr", "irr") if is_ice else ("scr", "srr")
    q_p0, n_p0 = (qi, ni) if is_ice else (qs, ns)
    rqc, rnc = _riming_cloud_core(c, sp, cpair, dt, rhocld, rhocorr, q_p0, n_p0, qc, nc, sw)
    rqa, rqr, rnr = _riming_rain_core(c, sp, rpair, dt, rhocorr, q_p0, n_p0, qr, nr, sw)
    cold = sw.tgt(tk < c["tmelt"], c["tmelt"] - tk)
    m1, m2 = _hm_factors(c, tk, True, sw)
    pos = lambda r: sw.pres(r > 0.0, r, 0.0)                    # noqa: E731
    s = dict(qc=qc, nc=nc, qr=qr, nr=nr, qi=qi, ni=ni, qs=qs, ns=ns, qg=qg, ng=ng)
    qp, np_ = ("qi", "ni") if is_ice else ("qs", "ns")

    def upd(on, **kw):
        for k, v in kw.items():
            s[k] = if_(on, v, s[k])

    def splinters(on, rime):
        """Hallett-Mossop: ice riming adds mult_n only (cloud), snow moves mult_q to ice."""
        mult_n = c["c_mult"] * m1 * m2 * rime
        if is_ice:
            upd(and_(on, cold), ni=s["ni"] + mult_n)
            return jnp.zeros_like(rime)
        mult_q = sw.min(rime, mult_n * c["ice_x_min"])
        mult_n = mult_q / c["ice_x_min"]
        upd(and_(on, cold), ni=s["ni"] + mult_n, qi=s["qi"] + mult_q, qs=s["qs"] - mult_q)
        return if_(cold, mult_q, 0.0)

    br1 = and_(pos(dep_rate), sw.cgt(dep_rate >= rqc + rqr, dep_rate, rqc + rqr))
    _branch(f"{sp}_riming.dep_dominated", nonzero(br1) & ((rqc > 0.0) | (rqr > 0.0)))
    # branch 1: depositional growth dominates, rimed mass stays in the species
    on = and_(br1, pos(rqc))
    rq, rn = sw.min(s["qc"], rqc), sw.min(s["nc"], rnc)
    upd(on, **{qp: s[qp] + rq}, qc=s["qc"] - rq, nc=s["nc"] - rn)
    splinters(on, rq)
    on = and_(br1, pos(rqr))
    rq, rn = sw.min(s["qr"], rqr), sw.min(s["nr"], rnr)
    upd(on, **{qp: s[qp] + rq}, qr=s["qr"] - rq, nr=s["nr"] - rn)
    splinters(on, rq)
    # branch 2: riming dominates, conversion to graupel
    br2 = not_(br1)
    x_p = _meanmass(c, q_p0, n_p0, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d_p = _diameter(c, sp, x_p)
    on = and_(br2, pos(rqc))
    rq, rn = sw.min(s["qc"], rqc), sw.min(s["nc"], rnc)
    upd(on, **{qp: s[qp] + rq}, qc=s["qc"] - rq, nc=s["nc"] - rn)
    mult_q = splinters(on, rq)
    d_conv = c["d_conv_ig" if is_ice else "d_conv_sg"]
    conv = and_(on, sw.cgt(d_p > d_conv, d_p, d_conv),
                sw.tgt(tk < c["tmax_gr_rime"], c["tmax_gr_rime"] - tk))
    q_now = s[qp]
    if sw.diff:
        denominator = c["conv_c5"] * (c["pi6_rhoice"] * (d_p * (d_p * d_p)) / x_p - 1.0)
        conv_q = (rq - mult_q) / sw.safe(denominator, conv)
    else:
        conv_q = (rq - mult_q) / (c["conv_c5"] * (c["pi6_rhoice"] * (d_p * (d_p * d_p)) / x_p - 1.0))
    conv_q = sw.min(q_now, conv_q)
    x_p2 = _meanmass(c, q_now, n_p0, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    conv_n = sw.min(s[np_], conv_q / sw.max(x_p2, c["x_conv"]))
    conv_q, conv_n = if_(conv, conv_q, 0.0), if_(conv, conv_n, 0.0)
    _branch(f"{sp}_riming.cloud_rimed", nonzero(on))
    _branch(f"{sp}_riming.to_graupel", nonzero(conv))
    upd(on, **{qp: s[qp] - conv_q, np_: s[np_] - conv_n}, qg=s["qg"] + conv_q, ng=s["ng"] + conv_n)
    on = and_(br2, pos(rqa))
    x_r = _meanmass(c, s["qr"], s["nr"], c["rain_x_min"], c["rain_x_max"], sw)
    if is_ice:
        rime_n = sw.min(sw.min(s["nr"], s["ni"]), rnr)
        rime_qr = sw.min(s["qr"], rqr)
        rime_qp = sw.min(s["qi"], rqa)
    else:
        rime_qr = sw.min(s["qr"], rqr)
        rime_qp = sw.min(s["qs"], rqa)
        rime_n = sw.min(s["ns"], sw.min(s["nr"], rnr))
    upd(on, **{np_: s[np_] - rime_n}, nr=s["nr"] - rime_n, **{qp: s[qp] - rime_qp},
        qr=s["qr"] - rime_qr)
    mult_n = c["c_mult"] * m1 * m2 * rime_qr
    mult_q = sw.min(rime_qr, mult_n * c["ice_x_min"])
    if not is_ice:
        mult_n = mult_q / c["ice_x_min"]
    mult_n, mult_q = if_(cold, mult_n, 0.0), if_(cold, mult_q, 0.0)
    warm = sw.tgt(tk >= c["tmelt"], tk - c["tmelt"])
    _branch(f"{sp}_riming.rain_rimed", nonzero(on))
    _branch(f"{sp}_riming.rain_warm_back", nonzero(on) & nonzero(warm))
    upd(and_(on, warm), **{np_: s[np_] + rime_n}, nr=s["nr"] + rime_qr / x_r,
        **{qp: s[qp] + rime_qp}, qr=s["qr"] + rime_qr)
    cw = and_(on, not_(warm))
    upd(cw, ni=s["ni"] + mult_n, qi=s["qi"] + mult_q)
    tg = sw.tgt(tk < c["tmax_gr_rime"], c["tmax_gr_rime"] - tk)
    to_g = and_(cw, tg)
    stays = and_(cw, not_(tg))           # = cw & ~to_g (hard); weights sum to cw (smooth)
    _branch(f"{sp}_riming.rain_to_graupel", nonzero(to_g))
    _branch(f"{sp}_riming.rain_stays", nonzero(stays))
    a, b = (rime_qp, rime_qr) if is_ice else (rime_qr, rime_qp)   # source addition order
    upd(to_g, ng=s["ng"] + rime_n, qg=s["qg"] + a + b - mult_q)
    upd(stays, **{np_: s[np_] + rime_n, qp: s[qp] + a + b - mult_q})
    return tuple(s[k] for k in ("qc", "nc", "qr", "nr", "qi", "ni", "qs", "ns", "qg", "ng"))


def _riming_tail(c, sp, coll, on, tk, x_p, rime_q, q_p, n_p, qr, nr, qi, ni, sw=_HARD):
    """Hallett-Mossop splinters and enhanced melting after particle_cloud/rain_riming, on the
    post-riming values.  The cloud version writes const*(T - T_min) and recomputes mult_n from
    the capped mult_q; the rain version writes (T - T_min)*const and keeps the uncapped mult_n.
    Returns (q_p, n_p, qr, nr, qi, ni), unmasked by ``on`` (the caller selects)."""
    is_cloud = coll == "cloud"
    m1, m2 = _hm_factors(c, tk, not is_cloud, sw)
    mult_n = c["c_mult"] * m1 * m2 * rime_q
    mult_q = sw.min(rime_q, mult_n * c["ice_x_min"])
    if is_cloud:
        mult_n = mult_q / c["ice_x_min"]
    cold = sw.tgt(tk < c["tmelt"], c["tmelt"] - tk)
    ni, qi, q_p = _sel(cold, ni + mult_n, ni), _sel(cold, qi + mult_q, qi), _sel(cold, q_p - mult_q, q_p)
    hot = sw.tgt(tk > c["tmelt"], tk - c["tmelt"])
    melt_q = c["melt_c4"] * (tk - c["tmelt"]) * rime_q
    melt_n = melt_q / x_p
    melt_q = sw.min(q_p, melt_q)
    melt_n = sw.min(n_p, melt_n)
    _branch(f"{sp}_{coll}_riming.active", nonzero(on))
    _branch(f"{sp}_{coll}_riming.splinters", nonzero(on) & nonzero(cold) & (m1 * m2 > 0.0))
    _branch(f"{sp}_{coll}_riming.enhanced_melting", nonzero(on) & nonzero(hot))
    return (_sel(hot, q_p - melt_q, q_p), _sel(hot, n_p - melt_n, n_p), _sel(hot, qr + melt_q, qr),
            _sel(hot, nr + melt_n, nr), qi, ni)


def _particle_cloud_riming(c, sp, pair, dt, tk, rhocld, rhocorr, q_p, n_p, qc, nc, qr, nr, qi, ni,
                           sw=_HARD):
    """particle_cloud_riming (graupel / hail with cloud droplets), Hallett-Mossop splinters and
    enhanced melting; the optional shedding arguments are present but itype_shedding_gh = 0
    matches no CASE: no shedding (rule S24).  Returns (q_p, n_p, qc, nc, qr, nr, qi, ni)."""
    x_p = _meanmass(c, q_p, n_p, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d_p = _diameter(c, sp, x_p)
    x_c = _meanmass(c, qc, nc, c["cloud_x_min"], c["cloud_x_max"], sw)
    d_c = _diameter(c, "cloud", x_c)
    on = _cloud_riming_gate(c, sw, sp, qc, q_p, d_p, d_c)
    v_p = _velocity(c, sp, x_p) * rhocorr
    v_c = _velocity(c, "cloud", x_c) * rhocld
    e_coll = sw.min(c[f"{sp}_ecoll_c"], sw.max(c[f"{sp}_rime_c1"] * (d_c - c["d_crit_c"]), c["ecoll_min"]))
    k = lambda f: c[f"{pair}_{f}"]                              # noqa: E731
    rime_n = (c["pi4"] * e_coll * n_p * nc * dt
              * (k("delta_n_aa") * (d_p * d_p) + k("delta_n_ab") * d_p * d_c + k("delta_n_bb") * (d_c * d_c))
              * jnp.sqrt(k("theta_n_aa") * (v_p * v_p) - k("theta_n_ab") * v_p * v_c + k("theta_n_bb") * (v_c * v_c)))
    rime_q = (c["pi4"] * e_coll * n_p * qc * dt
              * (k("delta_q_aa") * (d_p * d_p) + k("delta_q_ab") * d_p * d_c + k("delta_q_bb") * (d_c * d_c))
              * jnp.sqrt(k("theta_q_aa") * (v_p * v_p) - k("theta_q_ab") * v_p * v_c + k("theta_q_bb") * (v_c * v_c)))
    rime_q = sw.min(qc, rime_q)
    rime_n = sw.min(nc, rime_n)
    t = _riming_tail(c, sp, "cloud", on, tk, x_p, rime_q, q_p + rime_q, n_p, qr, nr, qi, ni, sw)
    new = (t[0], t[1], qc - rime_q, nc - rime_n) + t[2:]
    return tuple(_sel(on, a, b) for a, b in zip(new, (q_p, n_p, qc, nc, qr, nr, qi, ni)))


def _particle_rain_riming(c, sp, pair, dt, tk, rhocorr, q_p, n_p, qr, nr, qi, ni, sw=_HARD):
    """particle_rain_riming (graupel / hail with rain; the source's delta_n_aa / theta_n_aa in
    rime_q kept verbatim; no shedding, S24).  Returns (q_p, n_p, qr, nr, qi, ni)."""
    on = and_(sw.pres(qr > c["q_crit"], qr, c["q_crit"]), sw.pres(q_p > c["q_crit"], q_p, c["q_crit"]))
    x_p = _meanmass(c, q_p, n_p, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    d_p = _diameter(c, sp, x_p)
    v_p = _velocity(c, sp, x_p) * rhocorr
    x_r = _meanmass(c, qr, nr, c["rain_x_min"], c["rain_x_max"], sw)
    d_r = _diameter(c, "rain", x_r)
    v_r = _velocity(c, "rain", x_r) * rhocorr
    k = lambda f: c[f"{pair}_{f}"]                              # noqa: E731
    rime_n = (c["pi4"] * n_p * nr * dt
              * (k("delta_n_aa") * (d_p * d_p) + k("delta_n_ab") * d_p * d_r + k("delta_n_bb") * (d_r * d_r))
              * jnp.sqrt(k("theta_n_aa") * (v_p * v_p) - k("theta_n_ab") * v_p * v_r + k("theta_n_bb") * (v_r * v_r)))
    rime_q = (c["pi4"] * n_p * qr * dt
              * (k("delta_n_aa") * (d_p * d_p) + k("delta_q_ab") * d_p * d_r + k("delta_q_bb") * (d_r * d_r))
              * jnp.sqrt(k("theta_n_aa") * (v_p * v_p) - k("theta_q_ab") * v_p * v_r + k("theta_q_bb") * (v_r * v_r)))
    rime_q = sw.min(qr, rime_q)
    rime_n = sw.min(nr, rime_n)
    new = _riming_tail(c, sp, "rain", on, tk, x_p, rime_q, q_p + rime_q, n_p, qr - rime_q,
                       nr - rime_n, qi, ni, sw)
    return tuple(_sel(on, a, b) for a, b in zip(new, (q_p, n_p, qr, nr, qi, ni)))


def _rain_freeze(c, dt, tk, qr, nr, qi, ni, qg, ng, qh, nh, sw=_HARD):
    """rain_freeze_gamlook: below T_f (or for rain <= q_crit_fr below T_f) everything freezes,
    else Barklie-Gokhale heterogeneous freezing; the frozen spectrum is split at xmax_ice /
    xmax_gr into ice / graupel / hail (lower incomplete gamma lookups), then the source's
    clipping of small negatives (graupel N tested on |q_g|, as written).  Gates: temperature
    class (T < T_0, T < T_f), presence class (q_r <= q_crit_fr, j_het >= j_min, v < 0,
    |t| < eps); differentiable mode: q_r replaced by 1 in the large-rain arm where its weight is
    exactly 0 (no 0/0).  Returns (qr, nr, qi, ni, qg, ng, qh, nh)."""
    on = sw.tgt(tk < c["t_freeze"], c["t_freeze"] - tk)
    small = _lt(sw, qr <= c["q_crit_fr"], qr, c["q_crit_fr"])
    cold = sw.tgt(tk < c["t_f"], c["t_f"] - tk)
    mu = c["rain_mu"]
    qb = sw.safe(qr, not_(small))                                # large-rain arm
    x_r = _meanmass(c, qb, nr, c["rain_x_min"], c["rain_x_max"], sw)
    n_r2 = qb / x_r
    lam = _exp(_log(c["rain_g12"] * x_r) * c["rain_neg_mu"])
    l1 = _exp(c["rain_nm1"] * _log(lam))
    l2 = _exp(c["rain_nm2"] * _log(lam))
    l3 = _exp(c["rain_nm3"] * _log(lam))
    n_0 = mu * n_r2 * l1 / c["rain_g1"]
    lo = lambda tab, x: _incgfct_lookup(c, tab, x, False)       # noqa: E731
    xi, xg = lam * c["xmax_ice"], lam * c["xmax_gr"]
    # T < T_f, rain above q_crit_fr: the whole spectrum freezes
    a_n_i = n_0 / (mu * l1) * lo("rain_ltable1", xi)
    a_q_i = n_0 / (mu * l2) * lo("rain_ltable2", xi)
    a_n_g = n_0 / (mu * l1) * lo("rain_ltable1", xg)
    a_q_g = n_0 / (mu * l2) * lo("rain_ltable2", xg)
    # T >= T_f: heterogeneous freezing
    ej = _exp(c["a_het"] * (c["tmelt"] - tk))
    xj = c["b_het"] * (ej - 1.0)
    j_het = sw.pos(_fmax(xj, 0.0), xj, jnp.abs(c["b_het"]) * (jnp.abs(ej) + 1.0)) / c["rho_w"] * dt
    jon = sw.pres(j_het >= c["j_het_min"], j_het, c["j_het_min"])
    h_n = j_het * qb
    h_q = j_het * qb * x_r * c["rain_c_z"]
    h_n_i = j_het * n_0 / (mu * l2) * lo("rain_ltable2", xi)
    h_q_i = j_het * n_0 / (mu * l3) * lo("rain_ltable3", xi)
    h_n_g = j_het * n_0 / (mu * l2) * lo("rain_ltable2", xg)
    h_q_g = j_het * n_0 / (mu * l3) * lo("rain_ltable3", xg)
    fr_n, fr_q = if_(cold, n_r2, h_n), if_(cold, qb, h_q)
    fn_i, fq_i = if_(cold, a_n_i, h_n_i), if_(cold, a_q_i, h_q_i)
    fn_g, fq_g = if_(cold, a_n_g, h_n_g), if_(cold, a_q_g, h_q_g)
    fn_h, fq_h = fr_n - fn_g, fr_q - fq_g
    fn_g, fq_g = fn_g - fn_i, fq_g - fq_i
    t_n, t_q = n_r2 / sw.max(fr_n, n_r2), qb / sw.max(fr_q, qb)
    live = or_(cold, jon)                                        # j_het < 1e-20: all zero
    z = lambda v: if_(live, v, 0.0)                              # noqa: E731
    fr_n, fr_q, fn_i, fq_i, fn_g, fq_g, fn_h, fq_h, t_n, t_q = map(
        z, (fr_n, fr_q, fn_i, fq_i, fn_g, fq_g, fn_h, fq_h, t_n, t_q))
    hon, hsm, hco, hli, hjo = (nonzero(on), nonzero(small), nonzero(cold), nonzero(live), nonzero(jon))
    nsm, nco, njo = nonzero(not_(small)), nonzero(not_(cold)), nonzero(not_(jon))
    _branch("rain_freeze.scale_q", hon & nsm & hli & (fr_q > qr))
    _branch("rain_freeze.scale_n", hon & nsm & hli & (fr_n > n_r2))
    big = (fr_n * t_n, fr_q * t_q, fn_i * t_n, fn_g * t_n, fn_h * t_n, fq_i * t_q, fq_g * t_q,
           fq_h * t_q)
    # rain <= q_crit_fr: all into ice below T_f, nothing above
    sm = (if_(cold, nr, 0.0), if_(cold, qr, 0.0), if_(cold, nr, 0.0),
          jnp.zeros_like(qr), jnp.zeros_like(qr), if_(cold, qr, 0.0), jnp.zeros_like(qr),
          jnp.zeros_like(qr))
    fr_n, fr_q, fn_i, fn_g, fn_h, fq_i, fq_g, fq_h = (if_(small, a, b) for a, b in zip(sm, big))
    n_r = if_(small, nr, n_r2)
    _branch("rain_freeze.small_instant", hon & hsm & hco)
    _branch("rain_freeze.small_none", hon & hsm & nco)
    _branch("rain_freeze.cold_all", hon & nsm & hco)
    _branch("rain_freeze.heterogeneous", hon & nsm & nco & hjo)
    _branch("rain_freeze.het_below_jmin", hon & nsm & nco & njo)
    qr1, nr1 = qr - fr_q, n_r - fr_n
    qi1, ni1 = qi + fq_i, ni + fn_i
    qg1, ng1 = qg + fq_g, ng + fn_g
    qh1, nh1 = qh + fq_h, nh + fn_h

    def clip(v, t):     # IF (v < 0 .AND. ABS(t) < eps) v = 0: presence class on -v and |t|
        neg = sw.pres(v < 0.0, -v, 0.0)
        at = jnp.abs(t)
        return if_(and_(neg, _lt(sw, at < c["fr_eps"], at, c["fr_eps"])), 0.0, v)
    for name, v in (("qr", qr1), ("nr", nr1), ("qg", qg1), ("qh", qh1), ("nh", nh1)):
        _branch(f"rain_freeze.clip_{name}", hon & (v < 0.0) & (jnp.abs(v) < c["fr_eps"]))
    qr1 = clip(qr1, qr1)
    nr1 = clip(nr1, nr1)
    qg1 = clip(qg1, qg1)
    ng1 = clip(ng1, qg1)
    qh1 = clip(qh1, qh1)
    nh1 = clip(nh1, nh1)
    return tuple(_sel(on, a, b) for a, b in zip((qr1, nr1, qi1, ni1, qg1, ng1, qh1, nh1),
                                                 (qr, nr, qi, ni, qg, ng, qh, nh)))


# ---------------------------------------------------------------------------------------------
# Stage S5: sedimentation of all species and the whole two_moment_mcrph call (i2mom_solver = 1)
# ---------------------------------------------------------------------------------------------
_SPECIES_QN = (("rain", "qr", "qnr"), ("ice", "qi", "qni"), ("snow", "qs", "qns"),
               ("graupel", "qg", "qng"), ("hail", "qh", "qnh"))
_STATE_KEYS = ("tk", "qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh",
               "qnh", "ninact", "rho", "pres", "dz", "hhl", "w")
_SPECIES_KEYS = ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
                 "ninact")
_UNSUPPORTED_KEYS = ("nccn", "ninpot", "qgl", "qhl")
_PREC = dict(rain="prec_r", ice="prec_i", snow="prec_s", graupel="prec_g", hail="prec_h")


def _sedi_vel_sphere(c, sp, q, n, rhocorr, sw=_HARD):
    """Driver particle_meanmass + sedi_vel_sphere (ice, snow, graupel, hail).  Returns (vn, vq)."""
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"], sw)
    lam = _exp(c[f"{sp}_b_vel"] * _log(c[f"{sp}_coeff_lambda"] * x))
    v_n = c[f"{sp}_alfa_n"] * lam
    v_q = c[f"{sp}_alfa_q"] * lam
    on = sw.pres(q > c["q_crit"], q, c["q_crit"])
    hon = nonzero(on)
    _branch(f"sedi.{sp}_active", hon)
    _branch(f"sedi.{sp}_vmin", hon & ((v_n < c[f"{sp}_vsedi_min"]) | (v_q < c[f"{sp}_vsedi_min"])))
    _branch(f"sedi.{sp}_vmax", hon & ((v_n > c[f"{sp}_vsedi_max"]) | (v_q > c[f"{sp}_vsedi_max"])))
    v_n = sw.max(v_n, c[f"{sp}_vsedi_min"])
    v_q = sw.max(v_q, c[f"{sp}_vsedi_min"])
    v_n = sw.min(v_n, c[f"{sp}_vsedi_max"])
    v_q = sw.min(v_q, c[f"{sp}_vsedi_max"])
    return if_(on, v_n * rhocorr, 0.0), if_(on, v_q * rhocorr, 0.0)


def _entry_clip(sw, q):
    """Driver entry clip ``IF (q < 0) q = 0`` of q_r, q_i, q_s, q_g, q_h (adds water, as ICON):
    single-term positive part over the absolute presence band, which also removes some positive
    trace condensate at the default (votes V83/V87/V103)."""
    return _pos0(sw, jnp.where(q < 0.0, 0.0, q), q)


def icon_2mom(state: dict, c: dict, dt, ldass_lhn: bool = False, widths: dict | None = None, *,
              auto_typ: int = 3, nuc_c_typ: int = 7, nuc_typ: int = 6, i2mom_solver: int = 1,
              lturb_enhc: bool = False, tke=None, turb_len=None,
              lprogmelt: bool = False, luse_mu_Dm_rain: bool = False,
              lwf_raw_icon: bool = False) -> dict:
    """``two_moment_mcrph`` (ICON release-2026.10, NWP inwp_gscp = 4 default call).

    ``state``: ``tk, qv, qc, qnc, qr, qnr, qi, qni, qs, qns, qg, qng, qh, qnh, ninact, rho, pres,
    dz`` (ncol, nlev) and ``hhl, w`` (ncol, nlev+1), ICON-native units (specific contents
    [kg/kg], specific numbers [1/kg]), level 0 = ICON's ``ks`` (NWP passes ``kstart_moist``):
    pass the column from ``ks`` down.  Optional ``qrsflux`` (ncol, nlev): ICON's INOUT latent-heat
    nudging flux, returned unchanged unless ``ldass_lhn`` (static, ICON namelist default
    ``.FALSE.``; zeros when not given).  Level 0 gets the entry/exit clips, density conversions
    and number limits with the semi-implicit solver. The explicit solver includes level 0
    in both microphysics and sedimentation. ``c`` = :func:`icon_2mom_constants`.
    ``widths`` (static): the RULE 5 smoothing
    widths, default ``icon_2mom_widths(Icon2momConfig())`` (smooth, differentiable);
    :data:`ICON_2MOM_HARD_LIMIT` is ICON's hard form, bitwise with the oracle (module docstring:
    KNOWN DIFFERENCE).

    Static selectors are ``auto_typ`` (warm-rain evaporation only = 0, KB/KK/SB/AS = 1/2/3/4),
    ``nuc_c_typ`` (diagnostic HDCP2 = 1–5, Segal–Khain = 6–9), ``nuc_typ``
    (HDCP2 = 1–5, Phillips = 6), ``i2mom_solver`` (explicit = 0, semi-implicit = 1),
    and ``lturb_enhc``. Onishi enhancement requires
    explicit float64 half-level ``tke`` (m²/s², same shape as ``w``) and a
    positive float64 scalar ``turb_len`` (m). It applies to SB and AS conversion
    and accretion, and to shared rain self-collection. Pass the selectors as
    static arguments when wrapping this function in JIT. ``luse_mu_Dm_rain`` controls
    the diameter-dependent rain shape used for evaporation and sedimentation by
    either solver. ``lprogmelt=True`` takes and returns ``qgl`` and ``qhl``
    [kg/kg], the liquid parts of total particle masses ``qg`` and ``qh``.
    Corrected LWF surface flux slots report the interval-mean total mass
    flux. ``lwf_raw_icon=True`` selects ICON's hard melting and flux accounting
    for oracle comparisons, including its nonconservative liquid contributions.

    Returns the updated state, ``qrsflux`` and bottom fluxes [kg/m^2/s].
    The non-LWF implicit call returns its F_new endpoint in ``prec_r, prec_i,
    prec_s, prec_g, prec_h`` and its F_now endpoint in the species-specific
    ``*_flux_now`` slots. Its column water budget uses the mean of the two
    endpoints and starts after the entry clip. The explicit and corrected
    LWF calls return the interval mean in both surface flux slots.
    The clip adds water for negative inputs as in ICON. At the default it attenuates
    positive trace condensate by at most ``4/27 * presence_width`` per species per call.
    Corrected LWF retains that positive trace in its original species, outside the
    microphysics and sedimentation updates, so the budget starts before the entry clip.
    The removed amount ``x * (1 - t)**2``, with ``t = x / w`` and ``w = presence_width``,
    peaks at ``x = w/3``. Raises ``ValueError`` for any relative smoothing width above 1,
    a missing state key, unsupported prognostic CCN / IN keys, liquid-on-ice keys
    when that option is disabled, inputs that are not float64 or not shaped (ncol, nlev) / (ncol, nlev+1), and a ``dt``
    that is not a float64 scalar. Like ICON, it does not check finiteness, positivity of
    rho/pres/dz/dt, or that ``c`` holds the default values (vote V23).
    """
    for name, value, allowed in (("auto_typ", auto_typ, (0, 1, 2, 3, 4)),
                                 ("nuc_c_typ", nuc_c_typ, (1, 2, 3, 4, 5, *_SK_CCN_TYPES)),
                                 ("nuc_typ", nuc_typ, (1, 2, 3, 4, 5, 6)),
                                 ("i2mom_solver", i2mom_solver, (0, 1))):
        if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                or value not in allowed):
            raise ValueError(f"icon_2mom: unsupported microphysics selector {name}={value!r}; expected one of {allowed}")
    for name, value in (("lprogmelt", lprogmelt), ("lwf_raw_icon", lwf_raw_icon)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"icon_2mom: {name} must be a static boolean")
    if lwf_raw_icon and not lprogmelt:
        raise ValueError("icon_2mom: lwf_raw_icon requires lprogmelt")
    if lwf_raw_icon:
        if widths is not None and any(widths.values()):
            raise ValueError("icon_2mom: lwf_raw_icon requires zero smoothing widths")
        if widths is None:
            widths = ICON_2MOM_HARD_LIMIT
    if not isinstance(luse_mu_Dm_rain, (bool, np.bool_)):
        raise ValueError("icon_2mom: luse_mu_Dm_rain must be a static boolean")
    if not isinstance(lturb_enhc, (bool, np.bool_)):
        raise ValueError("icon_2mom: lturb_enhc must be a static boolean")
    if lturb_enhc and (tke is None or turb_len is None):
        raise ValueError("icon_2mom: lturb_enhc requires explicit tke and turb_len")
    widths = icon_2mom_widths() if widths is None else dict(widths)
    if set(widths) != set(SWITCH_WIDTH_FIELDS):
        raise ValueError(f"icon_2mom: widths must name exactly {SWITCH_WIDTH_FIELDS}, got {sorted(widths)}")
    sw = Switches(switch_widths(Icon2momConfig(**widths), "icon_2mom widths"))
    for field in ("limiter_rel_width", "positive_part_rel_width", "comparison_rel_width"):
        if sw.w[field] > 1:
            raise ValueError(f"icon_2mom: {field} must be <= 1, got {sw.w[field]}")
    liquid_keys = ()
    sed_moments = tuple((sp, k) for sp, q, n in _SPECIES_QN for k in (q, n))
    if lprogmelt:
        from . import _icon_2mom_lwf as lwf

        liquid_keys = lwf.LIQUID_KEYS
        sed_moments += tuple((sp, ql) for sp, _, _, ql in lwf.LWF_SPECIES)
        if "lwf_hail_x_max" not in c:
            c = c | lwf.lwf_constants()
        c = lwf.use_lwf_hail(c)
    species_keys = _SPECIES_KEYS + liquid_keys
    extra = sorted(set(state) & (set(_UNSUPPORTED_KEYS) - set(liquid_keys)))
    if extra:
        raise ValueError(f"icon_2mom: {extra} change ICON's execution path (prognostic "
                         "CCN / IN / liquid-on-ice) and are not ported")
    missing = [k for k in _STATE_KEYS + liquid_keys if k not in state]
    if missing:
        raise ValueError(f"icon_2mom: missing state keys {missing}")
    s = {k: jnp.asarray(v) for k, v in state.items()}
    dt = jnp.asarray(dt)
    if s["tk"].ndim != 2 or dt.ndim != 0 or dt.dtype != jnp.float64:
        raise ValueError(f"icon_2mom: tk must be (ncol, nlev) and dt a float64 scalar, got "
                         f"{s['tk'].shape} and {dt.dtype} {dt.shape}")
    full, half = s["tk"].shape, (s["tk"].shape[0], s["tk"].shape[1] + 1)
    for k, v in s.items():
        want = half if k in ("hhl", "w") else full
        if v.shape != want or v.dtype != jnp.float64:
            raise ValueError(f"icon_2mom: {k} must be float64 {want}, got {v.dtype} {v.shape}")
    if lturb_enhc:
        if not isinstance(turb_len, jax.core.Tracer):
            length = np.asarray(turb_len)
            if length.shape == () and (not np.isfinite(length) or length <= 0.0):
                raise ValueError("icon_2mom: turb_len must be finite and positive")
        tke, turb_len = jnp.asarray(tke), jnp.asarray(turb_len)
        if tke.shape != half or tke.dtype != jnp.float64 or turb_len.shape != () or turb_len.dtype != jnp.float64:
            raise ValueError(f"icon_2mom: tke must be float64 {half} and turb_len a float64 scalar")
    tk, rho, dz, hhl, w = s["tk"], s["rho"], s["dz"], s["hhl"], s["w"]
    ncol, nlev = tk.shape
    batch_species = _can_batch_species(c, sw)
    retained_trace = {}
    for k in ("qr", "qi", "qs", "qg", "qh"):                      # driver entry clipping
        original = s[k]
        s[k] = _entry_clip(sw, original)
        if lprogmelt and not lwf_raw_icon:
            # Keep positive condensate attenuated by the inherited entry ramp
            # in the same species. Negative inputs retain ICON's cleanup.
            retained_trace[k] = jnp.where(original < 0.0, 0.0, original - s[k])
    rho_r = 1.0 / rho
    hlp = _log(sw.max(rho, c["rho_min"]) / c["rho0"])
    rhocorr = _exp(-c["rho_vel"] * hlp)
    rhocld = _exp(-c["rho_vel_c"] * hlp)
    # prepare_twomoment: densities, number limits, zero numbers for q <= 1e-12 (default REAL)
    for k in liquid_keys:
        s[k] = _entry_clip(sw, s[k])
    d = {k: rho * s[k] for k in species_keys}
    if lprogmelt and not lwf_raw_icon:
        for _, q, _, ql in lwf.LWF_SPECIES:
            d[ql] = lwf.liquid_subset(d[q], d[ql], sw)
    if batch_species:
        _limit_numbers_batched(c, d, sw)
    else:
        for sp, q, n in _SPECIES_QN:
            d[n] = _number_limits(c, sp, d[q], d[n], sw)
    for q, n in (("qc", "qnc"),) + tuple((q, n) for _, q, n in _SPECIES_QN):
        d[n] = if_(_lt(sw, d[q] <= c["prep_q_zero"], d[q], c["prep_q_zero"]), 0.0, d[n])
    # clouds_twomoment_implicit clipping (density arrays): cannot bind (q >= 0 after the entry
    # clip, n >= 0 after the number limits) at any width -- kept hard (vote V87)
    for _, q, n in _SPECIES_QN:
        d[q] = jnp.where(d[q] < 0.0, 0.0, d[q])
    for _, q, n in _SPECIES_QN:
        d[n] = jnp.where(d[n] < 0.0, 0.0, d[n])
    rdzdt = 0.5 * (1.0 / dz) * dt
    first = i2mom_solver  # explicit starts at kts, implicit starts at kts+1
    ks = jnp.arange(first, nlev)
    kp1 = jnp.minimum(ks + 1, nlev - 1)
    T = lambda a: a.T   # noqa: E731  (levels leading for lax.scan)
    lev_in = dict(
        tk=T(tk[:, first:]), pres=T(s["pres"][:, first:]), rho=T(rho[:, first:]), rho_r=T(rho_r[:, first:]),
        rhocorr=T(rhocorr[:, first:]), rhocld=T(rhocld[:, first:]), rdzdt=T(rdzdt[:, first:]),
        qc_kp1=T(d["qc"][:, kp1]), rho_kp1=T(rho[:, kp1]), w_lo=T(w[:, first + 1:nlev + 1]),
        w_hi=T(w[:, first:nlev]), zh_hi=T(hhl[:, first:nlev]), zh_lo=T(hhl[:, first + 1:nlev + 1]),
        is_bottom=jnp.broadcast_to((ks == nlev - 1)[:, None], (nlev - first, ncol)),
        **{k: T(d[k][:, first:]) for k in species_keys})
    if lturb_enhc:
        lev_in.update(tke_hi=T(tke[:, first:nlev]), tke_lo=T(tke[:, first + 1:nlev + 1]))

    sk_ij = _SK_IJ
    if nuc_c_typ in _SK_CCN_TYPES:
        c, sk_ij = _sk_ccn_setup(c, nuc_c_typ)

    def processes(lev, st):
        return _clouds_twomoment_level(c, dt, lev, st, sw, auto_typ=auto_typ, nuc_c_typ=nuc_c_typ,
                                       nuc_typ=nuc_typ, turb_len=turb_len if lturb_enhc else None,
                                       luse_mu_Dm_rain=luse_mu_Dm_rain, lprogmelt=lprogmelt,
                                       lwf_raw_icon=lwf_raw_icon, sk_ij=sk_ij)
    z = jnp.zeros(ncol, tk.dtype)
    vmin = dict(rain=c["vsedi_min"], **{sp: c[f"{sp}_vsedi_min"] for sp in _SEDI_SPECIES})
    carry0 = {f"{k}_{f}": (z + vmin[sp] if f == "vnew" else z)
              for sp, k in sed_moments for f in ("fnew", "fnow", "vnew")}
    sphere_species = _SPECIES_QN[1:3] if lprogmelt else _SPECIES_QN[1:]
    if batch_species:
        fields = ("x_min", "x_max", "b_vel", "coeff_lambda", "alfa_n", "alfa_q", "vsedi_min", "vsedi_max")
        batch = _batch_coefficients(c, tuple(sp for sp, _, _ in sphere_species), fields)
        sedi_c = c | {key: val[:, None] for key, val in batch.items()}

    def step(cr, lev):
        cr = dict(cr)
        st = {k: lev[k] for k in species_keys}
        vn_r, vq_r = _sedi_vel_rain(c, st["qr"], st["qnr"], lev["rhocorr"], sw,
                                    luse_mu_Dm_rain=luse_mu_Dm_rain, qc=st["qc"])
        vel = {"qnr": vn_r, "qr": vq_r}
        if batch_species:
            q4 = jnp.stack([st[q] for _, q, _ in sphere_species])
            n4 = jnp.stack([st[n] for _, _, n in sphere_species])
            vn, vq = _sedi_vel_sphere(sedi_c, "batch", q4, n4, lev["rhocorr"], sw)
            for (_, q, n), v_n, v_q in zip(sphere_species, vn, vq):
                vel[n], vel[q] = v_n, v_q
        else:
            for sp, q, n in sphere_species:
                vel[n], vel[q] = _sedi_vel_sphere(c, sp, st[q], st[n], lev["rhocorr"], sw)
        if lprogmelt:
            for sp, q, n, ql in lwf.LWF_SPECIES:
                vel[n], vel[q], vel[ql] = lwf.sedi_vel_lwf(c, sp, st[q], st[n], st[ql], lev["rhocorr"], sw)
        impl = {}
        for sp, k in sed_moments:
            st[k], qsum, qimpl, cr[f"{k}_vnew"], cr[f"{k}_fnow"] = _implicit_core(
                st[k], cr[f"{k}_vnew"], vel[k], cr[f"{k}_fnew"], cr[f"{k}_fnow"],
                lev["rdzdt"], name=f"{sp}.{k}", sw=sw)
            impl[k] = (qsum, qimpl)
        qv_old, ql_old = st["qv"], st["qc"] + st["qr"]
        if lprogmelt:
            if not lwf_raw_icon:
                for _, q, _, ql in lwf.LWF_SPECIES:
                    st[ql] = lwf.liquid_subset(st[q], st[ql], sw)
            ql_old = st["qr"] + st["qc"] + st["qgl"] + st["qhl"]
        st = processes(lev, st)
        ql_new = st["qr"] + st["qc"]
        if lprogmelt:
            ql_new = ql_new + st["qgl"] + st["qhl"]
        tk1 = (lev["tk"] - c["convice"] * lev["rho_r"] * (st["qv"] - qv_old)
               + c["convliq"] * lev["rho_r"] * (ql_new - ql_old))
        for sp, k in sed_moments:
            st[k], cr[f"{k}_fnew"], cr[f"{k}_vnew"] = _implicit_time(
                st[k], *impl[k], cr[f"{k}_vnew"], vel[k], name=f"{sp}.{k}", sw=sw)
        flux = (((cr["qr_fnew"] + cr["qi_fnew"]) + cr["qs_fnew"]) + cr["qg_fnew"]) + cr["qh_fnew"]
        if lprogmelt:
            if lwf_raw_icon:
                flux = flux + cr["qgl_fnew"] + cr["qhl_fnew"]
            else:
                for _, q, _, ql in lwf.LWF_SPECIES:
                    st[ql] = lwf.liquid_subset(st[q], st[ql], sw)
                flux = sum(0.5 * (cr[f"{q}_fnew"] + cr[f"{q}_fnow"]) for _, q, _ in _SPECIES_QN)
        return cr, dict(st, tk=tk1, qrsflux=flux)

    if i2mom_solver == 1:
        carry, lv = jax.lax.scan(step, carry0, lev_in)
        density_out = {k: jnp.concatenate([d[k][:, :1], lv[k].T], axis=1) for k in species_keys}
        tk_out = jnp.concatenate([tk[:, :1], lv["tk"].T], axis=1)
        prec = {sp: carry[f"{q}_fnew"] for sp, q, _ in _SPECIES_QN}
        flux_now = {sp: carry[f"{q}_fnow"] for sp, q, _ in _SPECIES_QN}
        if lprogmelt:
            if lwf_raw_icon:
                raw_bottom = (((prec["rain"] + prec["ice"]) + prec["snow"]) + prec["graupel"]) + prec["hail"]
                for sp, _, _, ql in lwf.LWF_SPECIES:
                    prec[sp] = _fmax(prec[sp] + carry[f"{ql}_fnew"], 0.0)
            else:
                prec = {sp: 0.5 * (prec[sp] + flux_now[sp]) for sp in prec}
                flux_now = prec
        if ldass_lhn:
            lhn_flux = jnp.concatenate([jnp.zeros_like(tk[:, :1]), lv["qrsflux"].T], axis=1)
            if lprogmelt and lwf_raw_icon:
                # driver.f90:936–943 overwrites the bottom LHN slot using total flux only.
                lhn_flux = lhn_flux.at[:, -1].set(raw_bottom)
    else:
        _, lv = jax.lax.scan(lambda _, lev: (None, processes(lev, {k: lev[k] for k in species_keys})),
                             None, lev_in)
        density_out = {k: lv[k].T for k in species_keys}
        vap_change = density_out["qv"] - d["qv"]
        liq_old = d["qc"] + d["qr"]
        liq_new = density_out["qr"] + density_out["qc"]
        lwf_transport = None
        if lprogmelt:
            liq_old = liq_old + d["qgl"] + d["qhl"]
            liq_new = liq_new + density_out["qgl"] + density_out["qhl"]
            lwf_transport = lambda sp, q, n, ql: lwf.sedi_icon_sphere_lwf(  # noqa: E731
                c, sp, q, n, ql, rhocorr, 1.0 / dz, dt, sw, raw_icon=lwf_raw_icon)
        liq_change = liq_new - liq_old
        tk_out = tk + (-c["convice"] * rho_r * vap_change + c["convliq"] * rho_r * liq_change)
        density_out, prec, lhn_flux = sedimentation_explicit(
            density_out, c, 1.0 / dz, dt, sw, _SPECIES_QN,
            lambda q, n: _sedi_vel_rain(c, q, n, rhocorr, sw, explicit=True,
                                        luse_mu_Dm_rain=luse_mu_Dm_rain, qc=density_out["qc"]),
            lambda sp, q, n: _sedi_vel_sphere(c, sp, q, n, rhocorr, sw), ldass_lhn,
            lwf_transport=lwf_transport)
        flux_now = prec

    # Recover specific units and retain the driver's roundoff cleanup. Both
    # transport limiters leave nonnegative moments in exact arithmetic.
    out = {k: rho_r * density_out[k] for k in species_keys}
    out["tk"] = tk_out
    for _, q, n in _SPECIES_QN:
        out[q] = jnp.where(out[q] < 0.0, 0.0, out[q])
    for _, q, n in _SPECIES_QN:
        out[n] = jnp.where(out[n] < 0.0, 0.0, out[n])
    for k, trace in retained_trace.items():
        out[k] = out[k] + trace
    for k in liquid_keys:
        out[k] = jnp.where(out[k] < 0.0, 0.0, out[k])
    out["ninact"] = if_(_lt(sw, out["qi"] == 0.0, out["qi"], 0.0),
                        out["ninact"] - out["ninact"] * c["inv_tau_inact"] * dt, out["ninact"])
    out["qnc"] = if_(_lt(sw, out["qc"] < c["post_qc_zero"], out["qc"], c["post_qc_zero"]), 0.0, out["qnc"])
    for sp, _, _ in _SPECIES_QN:
        out[_PREC[sp]] = prec[sp]
        out[f"{sp}_flux_now"] = flux_now[sp]
    if ldass_lhn:
        out["qrsflux"] = lhn_flux
    else:
        out["qrsflux"] = s.get("qrsflux", jnp.zeros_like(tk))
    return out
