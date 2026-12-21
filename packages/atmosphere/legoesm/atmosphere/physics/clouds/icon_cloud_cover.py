"""ICON NWP diagnostic cloud cover: cldcov_koe, cover_cosmo, cloud_cover_simple.

ORACLE.  ICON release-2026.10-public (7de853356c):

* ``physics_granules/cldcov_koe/mo_cldcov_koe.f90::cldcov_koe`` (``inwp_cldcover = 1``,
  ICON's NWP default) with ``cldcov_koe_init`` and ``mo_cldcov_koe_public`` (granule
  glue: :func:`icon_koe_config_update` and :class:`IconCloudCoverConfig`);
* ``atm_phy_schemes/mo_cover_cosmo.f90::cover_cosmo`` (``inwp_cldcover = 3``) on the
  one branch ICON calls (``mo_nwp_cldcov_interface``: ``icldm_rad = 3``,
  ``lprog_qi = .TRUE.``, ``p0 = 0`` so ``pp`` is the full pressure; vote V2);
* ``atm_phy_schemes/mo_cloud_cover.f90::cloud_cover_simple`` (``inwp_cldcover`` 0, 5).

Saturation: ``mo_granules_phys`` ``fgew`` / ``fgee`` / ``fgqs`` / ``dqsdt`` after
``init_satpres_coeffs(itype_satpres)`` and cover_cosmo's statement function ``fgqv``
(votes V5, W1), in ICON's constants (rd 287.04, alv 2.5008e6, grav 9.80665), kept
in-module like the ICON graupel ports: the repo curves differ from ICON's and the
oracle comparison is bitwise.

Bitwise translation (``.physics-validator/icon_oracle/cloud_cover/port/RULES.md``): every IF
is a ``where`` on the same condition; MIN/MAX keep gfortran 8's operand order and NaN
rule (:mod:`legoesm.atmosphere.physics.microphysics.icon_switches`); every expression
keeps the Fortran evaluation order; EXP / LOG / real ``**`` go through the ``_exp`` /
``_log`` / ``_pow`` hooks the oracle test swaps for glibc's; integer ``**2`` is ``x*x``
and ``**3`` is ``x*(x*x)`` (gfortran -O0); every constant that divides is read from
the traced ``consts`` pytree (XLA folds ``x/literal`` into ``x*(1/literal)``; vote W2).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  The five width fields of the ICON
microphysics ports with their defaults (vote V6):

* ``presence_width`` (1e-9, absolute in the tested quantity): ``qc + qi > zcldlim``,
  ``qi_mod > zcldlim``, ``qi > 1e-7``, ``qc > 0``, ``zclics > 0``, ``zclwcs <= 1e-10``,
  ``qni > eps``, ``qc < eps``;
* ``temperature_width_K`` (0.1 K): the anvil test ``zdtbot > 0 .AND. zdttop <= 0`` and
  the stability test ``zdthdz < 0``;
* ``limiter_rel_width`` (0.01): MIN/MAX between non-zero quantities (box widths,
  caps at 1, the restrictions for radiation);
* ``positive_part_rel_width`` (0.01): ``MAX(0, x)``, band relative to a stated scale
  per site (1 for fractions and [0, 1] ramps, the saturation mixing ratio for water);
* ``comparison_rel_width`` (0.01): ``a > b`` between state quantities (``qv + qc -
  deltaq > qsat``, ``qv + qi - deltaq > qisat``, ``peis > 0.75 eis``, the inversion
  window, ``cloud_num < cdnc``, ``sigma > 0.95``) and sign tests of fractions
  (``cc > 0``, ``cc < 1``, ``cc > 0.5``; scale 1).

Not smoothed (state-independent selections, vote V9): the integer inputs ``ktype``,
``kcinv``, ``kcbot``, ``kctop``, the logical inputs ``ldcum`` / ``llandmask``, static
config switches.  The traced exponent of ``(|zaux|/(par1 deltaq))**(2 - sc_exp)`` takes
its base through ``Switches.safe`` in the differentiable mode (forward unchanged, V10).

Absence tests (``q < floor``, ``q <= floor``) are 1 minus the presence band, exactly 1
at ``q <= floor``; inclusive comparisons ``a <= b`` keep the hard value at the tie
(``pgeo/g <= zsc_top`` ties exactly at the inversion level; votes X1, X2).

KNOWN DIFFERENCE (smooth default vs ICON): measured per fixture column and stored with
the tests (``tests/atmosphere/clouds/unit/icon_cloud_cover_smooth_gaps.json``, job
11791254; gap = max |soft - hard| / max |hard| over the fixture array).  Largest per
field on the synthetic fixtures, which put cells inside every band: presence 0.56 (a
cell with qi 0.46e-9 above zcldlim: cover 0.44 instead of 1), temperature 0.19 (surface
theta jump inside 0.1 K), positive part 0.026, comparison 0.019, limiter 4.6e-3.  Not
measured on real ICON input.  :data:`ICON_CLOUD_COVER_HARD_LIMIT` (all five widths 0) recovers ICON
bitwise on the banked fixtures with the oracle compare's libm hooks and XLA flags.
In the differentiable mode ``cc_tot`` is also passed through a smooth ``min(., 1)``
(the smooth max overshoots 1 by up to ``limiter_rel_width/4``; vote Y1).  The strict
absence test ``qc < zeps`` is 1 at an exact tie ``qc == zeps`` in the smooth mode (hard: 0).
Not a switch, so not smoothed: with the stratocumulus enhancement active (non-default
``tune_sc_eis``) the exponent ``2 - sc_exp`` of the signed power drops below 1, and ICON's
own ``|zaux|**(2 - sc_exp)`` has an infinite slope at ``zaux = 0``; the port returns a zero
derivative at that single point (``Switches.safe``).  At ICON's defaults ``sc_exp = 0``.
No invariant is claimed: the routines are diagnostic (``qc_sgs`` and the temperature
tendency of the sub-grid condensation are outputs, not applied here).

Conventions: arrays ``[ncol, nlev]``, level 0 = model top (ICON ``k = 1``); ``rcld`` is
``[ncol, nlev+1]`` (half levels); ``iv_start`` / ``k_start`` 0-based, ``iv_end``
exclusive (vote W4); integer level indices (``kcinv``, ``kcbot``, ``kctop``) are ICON's
1-based values.  INTENT(INOUT) outputs come back unchanged outside the computed range
(vote V12), except ``clc_con`` of :func:`icon_cover_cosmo`, which ICON zeroes whole (W6).
Every input cell, also outside the computed range, must be finite and physical (the
whole block is evaluated and masked at the end; zero-filled padding gives NaN adjoints,
vote Y3).  ``qc_sgs`` / ``ttend_clcov`` stay in the working precision: ICON stores them
as ``REAL(vp)``, single only in its mixed-precision build; parity is with the default
double build (vote Y4).

References: ICON NWP documentation, "Cloud Cover KOE scheme"; Doms et al. (2011) COSMO
documentation part II; ICON 2026.10 sources above.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho
from legoesm.atmosphere.physics.turbulence.icon_turb import icon_turb_reference_indices
from legoesm.core.smooth import positive_part_rel, step_rel, validate_smoothing_width
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, Switches, and_, fmax, fmin, if_, not_, or_, switch_widths)

__physics_contract__ = {
    "summary": (
        "ICON NWP diagnostic cloud cover (release-2026.10): cldcov_koe (box-PDF liquid/ice "
        "cover from the turbulent saturation-deficit spread, convective detrainment cover, "
        "stratocumulus and shallow-cumulus modifications), cover_cosmo (COSMO RH-based "
        "cover, icldm_rad=3) and cloud_cover_simple (off / grid scale)."
    ),
    "inputs": {
        "tt/t": "K", "pp": "Pa (full pressure)", "pgeo": "m2/s2 (geopotential above ground)",
        "deltaz": "m", "rho": "kg/m^3", "rcld": "kg/kg (std of saturation deficit, half levels)",
        "qv/qc/qi/qs": "kg/kg (specific)", "qni": "1/kg", "cloud_num": "1/m^3",
        "pmfude_rate/rhoc_tend": "kg/m^3/s", "plu": "kg/kg", "tfac": "1", "peis": "K",
    },
    "outputs": {
        "cc_tot/zclc": "1 (cloud cover)", "qc_tot/qi_tot": "kg/kg (diagnostic grid-mean condensate)",
        "qc_sgs": "kg/kg", "ttend_clcov": "K/s", "qx_conv": "kg/kg",
    },
    "sign_convention": (
        "Level 0 = model top. Positive ttend_clcov is warming by sub-grid condensation "
        "(lsgs_cond). The coupled host applies it to atmospheric temperature."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_cldcov_koe.f90, mo_cover_cosmo.f90, "
        "mo_cloud_cover.f90, mo_granules_phys.f90"
    ),
    "idealized_test": (
        "tests/atmosphere/clouds/unit/test_icon_cloud_cover.py: bitwise vs the compiled "
        "oracle (gfortran -O0) on the banked fixtures at the hard limit (glibc exp/log/pow "
        "hooks, XLA ISA SSE4_2, algsimp off); RULE 5 stored gaps; check_grads."
    ),
}

__param_spec__ = {
    "IconCloudCoverConfig": {
        "scheme_key": "atm.clouds.IconCloudCoverConfig",
        "excluded": {
            "tune_box_liq": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_box_liq_asy": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_thicklayfac": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_sgsclifac": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "allow_overcast": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_sc_eis": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_sc_invmin": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_sc_invmax": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_box_ice": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_cu_alfa": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_cu_cdnc": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_tau_shallow": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_tau_mid": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_tau_deep": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "tune_box_liq_sfc_fac": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the ICON graupel ports' tune_* fields",
            "box_liq_sv": "ICON ensemble-perturbation reference value (= unperturbed tune_box_liq), not a tunable",
            "thicklayfac_sv": "ICON ensemble-perturbation reference value, not a tunable",
            "box_liq_asy_sv": "ICON ensemble-perturbation reference value, not a tunable",
            "zcldlim": "ICON PARAMETER (mo_atm_phy_nwp_config) cloud presence threshold, not a tunable",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote V6, ICON microphysics ports' field)",
            "ice_presence_rel_width": "X2 smoothing fraction of the ice threshold in the coupled KOE path",
            "tiedtke_type_rel_width": "O4/R3 smoothing fraction of WRF and IFS KOE type thresholds",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote V6)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote V6)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote V6)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote V6)",
        },
        "params": {},
    },
}

# --- ICON constants (mo_granules_phys); rd, alv and grav differ from legoesm's, so ICON's are kept ---
_RV = constants.R_v                 # ICON rv
_CPD = constants.c_pd               # ICON cpd
_TMELT = constants.T_freeze         # ICON tmelt
_ICON_RD = 287.04                   # ICON rd
_ICON_ALV = 2.5008e6                # ICON alv
_ICON_GRAV = 9.80665                # ICON grav (mo_granules_phys)
_ICON_CVD = _CPD - _ICON_RD         # PARAMETER cvd = cpd - rd
_ICON_RDV = _ICON_RD / _RV          # PARAMETER rdv
_ICON_SQRT3 = 1.7320508075688772935274463415058723   # iconmath mo_math_constants sqrt3
_ICON_UC1, _ICON_UCL = 0.8, 1.0     # mo_physical_constants uc1, ucl
_C1ES = 610.78   # satcurve-ok: ICON init_satpres_coeffs c1es; bitwise vs ICON's own curve (vote V5)
# (c3les, c3ies, c4les, c4ies) per itype_satpres (1 = DWD/COSMO, ICON default; 2 = IFS)
_SATPRES = {1: (17.269, 21.875, 35.86, 7.66), 2: (17.502, 22.587, 32.19, -0.7)}

# --- cldcov_koe PARAMETERs and literals ---
_KOE_TFAC_SPAN_K = 38.0              # mo_cufunctions.f90:258-264
_KOE_ICE_PRESENCE_REL_WIDTH = 0.01   # X2: fraction of the mixing-ratio threshold
_KOE_CDNC_DEFAULT_M3 = 150.0e6       # W23: ICON default cloud droplet number
_KOE_CC_CU_MODE, _KOE_CC_CU_MIN = 0.50, 0.10
_KOE_TAUDECAY_NONE = 1500.0         # taudecay(0) (no convection; avoids division by 0)
_KOE_ZEPS = float(np.finfo(np.float64).eps)   # EPSILON(1.0_wp)
_KOE_T_M50, _KOE_P_M50 = 223.15, 20000.0      # zqisat_m50: -50 C, 200 hPa
_KOE_T_M25, _KOE_P_M25 = 248.15, 70000.0      # zqisat_m25: -25 C, 700 hPa

# --- cover_cosmo PARAMETERs ---
_COSMO_ZEPCLC, _COSMO_ZEPH2O, _COSMO_ZCLWCM = 1.0e-8, 1.0e-9, 1.0e-9

# --- cldcov_koe literals (mo_cldcov_koe.f90, ICON 2026.10) ---
_KOE_DT40 = 40.0                     # zqisat at tmelt - 40 K
_KOE_SC_H300, _KOE_SC_H500 = 300.0, 500.0             # stratocumulus exp_lim (500 - zsc_top)/300 [m]
_KOE_D15 = 15.0
_KOE_P850, _KOE_P300 = 850e2, 300e2  # ice-cloud za pressure ramp [Pa]
_KOE_CDNC50 = 50e6                   # shallow-cumulus CDNC ramp offset [m-3]
_KOE_TFMAX0, _KOE_DQ1_0 = 0.6, 0.8   # tfmax, dq1 base values
_KOE_EPS_A100, _KOE_EPS_B400, _KOE_EPS_C2500 = 100.0, 400.0, 2500.0  # EPS-perturbation couplings
_KOE_AGL_PER_M = 1.0e-3              # zagl_lim height factor [1/m]
_KOE_EIS_FRAC = 0.75                 # stratocumulus EIS threshold fraction
_KOE_DZ150 = 150.0                   # thick-layer correction offset [m]
_KOE_RCLD_CAP = 0.1                  # zrcld <= 0.1 qlsat
_KOE_SC_TFAC, _KOE_SC_DT = 0.1, 15.0  # stratocumulus limit 0.1 (T + 15 - tmelt)
_KOE_FAC_AUX_CC = 2.5
_KOE_RHCRIT_ICE = 0.75               # rhcrit_sgsice ramp
_KOE_SNOW_FRAC = 0.1                 # l_addsnow: 0.1 (qi + qs)
_KOE_ICE_BOX40 = 40.0
_KOE_ICE_QFAC = 0.05                 # itype_icecloud_diag 1: qi_turb / (0.05 qisat(-50 C))
_KOE_SATDEF_MAX, _KOE_SATDEF_FAC = 0.9, 125.0
_KOE_QCC_CAP = 0.075
_KOE_QCONV_QV = 0.1                  # convective condensate <= 0.1 qv
# --- cover_cosmo literals (mo_cover_cosmo.f90) ---
_COSMO_QI_LO, _COSMO_QI_HI = 1.0e-7, 8.0e-6   # thin-cirrus log ramp
_COSMO_CLC_CON_MIN = 0.05
_COSMO_CONV_FAC_NUM, _COSMO_CONV_FAC_DEN = 0.7, 10000.0   # convective cover 0.7/10000 (:219)
_COSMO_DT_ICE1, _COSMO_DT_ICE2 = 5.0, 25.0     # ice fraction ramp below tmelt [K]
_COSMO_INV_P0 = 1.0e-5               # Exner reference 1/(1e5 Pa)
_COSMO_SIG95 = 0.95
_COSMO_CLWS_FAC, _COSMO_CLWK_MIN = 0.005, 0.0002


class IconCloudCoverConfig(NamedTuple):
    """ICON cloud cover settings; defaults = ICON 2026.10 namelist defaults
    (mo_nwp_phy_nml, mo_nwp_tuning_nml, mo_atm_phy_nwp_config)."""
    # --- cldcov_koe switches (static) ---
    lsgs_cond: bool = True              # sub-grid condensation: ttend_clcov from the carried qc_sgs
    l_addsnow: bool = True              # snow in qi_mod (icpl_rad_reff = 0, the default)
    icpl_turb_clc: int = 1              # 1: strong rcld dependency, 2: weak
    itype_icecloud_diag: int = 1        # 1: one-moment ice clouds, 2: with ice number
    loutput_strato: bool = False        # lcalculate_fsd default .FALSE.
    loutput_qnx: bool = False
    itype_satpres: int = 1              # init_satpres_coeffs (1 = DWD, 2 = IFS)
    # --- cldcov_koe tuning ---
    tune_box_liq: float = 0.05
    tune_box_liq_asy: float = 3.0
    tune_thicklayfac: float = 0.005     # [1/m]
    tune_sgsclifac: float = 0.0
    allow_overcast: float = 1.0
    tune_sc_eis: float = 1000.0         # [K]
    tune_sc_invmin: float = 200.0       # [m]
    tune_sc_invmax: float = 1500.0      # [m]
    tune_box_ice: float = 0.05
    tune_cu_alfa: float = 0.0
    tune_cu_cdnc: float = 150.0e6       # [1/m^3]
    tune_tau_shallow: float = 1500.0    # [s]
    tune_tau_mid: float = 1500.0        # [s]
    tune_tau_deep: float = 1500.0       # [s]
    tune_box_liq_sfc_fac: float = 1.0
    box_liq_sv: float = 0.05            # ensemble-perturbation reference values
    thicklayfac_sv: float = 0.005
    box_liq_asy_sv: float = 3.0
    zcldlim: float = 1.0e-8             # [kg/kg]
    # --- RULE 5 widths (icon_switches; 0 = ICON's hard form) ---
    presence_width: float = 1.0e-9
    temperature_width_K: float = 0.1
    limiter_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    comparison_rel_width: float = 0.01
    ice_presence_rel_width: float = _KOE_ICE_PRESENCE_REL_WIDTH
    tiedtke_type_rel_width: float = 0.01


ICON_CLOUD_COVER_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS}

# cldcov_koe_init(first_init=.FALSE.): the fields an ensemble-perturbation re-init copies
KOE_REINIT_FIELDS = ("tune_box_liq", "tune_box_liq_asy", "tune_thicklayfac")
_CONFIG_REALS = ("tune_box_liq", "tune_box_liq_asy", "tune_thicklayfac", "tune_sgsclifac",
                 "allow_overcast", "tune_sc_eis", "tune_sc_invmin", "tune_sc_invmax", "tune_box_ice",
                 "tune_cu_alfa", "tune_cu_cdnc", "tune_box_liq_sfc_fac", "box_liq_sv",
                 "thicklayfac_sv", "box_liq_asy_sv", "zcldlim")


def icon_cloud_cover_widths(config: IconCloudCoverConfig) -> dict[str, float]:
    """The RULE 5 widths of ``config``; :data:`ICON_CLOUD_COVER_HARD_LIMIT` = ICON."""
    return switch_widths(config, "IconCloudCoverConfig")


def icon_koe_config_update(intern: IconCloudCoverConfig, new: IconCloudCoverConfig,
                           first_init: bool) -> IconCloudCoverConfig:
    """``cldcov_koe_init`` / ``cldcov_koe_public_init``: a first init takes ``new``
    whole; a re-init (ensemble perturbations) copies only tune_box_liq,
    tune_box_liq_asy and tune_thicklayfac into ``intern`` (vote W5)."""
    if first_init:
        return new
    return intern._replace(**{k: getattr(new, k) for k in KOE_REINIT_FIELDS})


def _validate_static(cfg: IconCloudCoverConfig) -> None:
    if cfg.icpl_turb_clc not in (1, 2):
        raise ValueError(f"IconCloudCoverConfig.icpl_turb_clc must be 1 or 2, got {cfg.icpl_turb_clc!r}")
    if cfg.itype_icecloud_diag not in (1, 2):
        raise ValueError(
            f"IconCloudCoverConfig.itype_icecloud_diag must be 1 or 2, got {cfg.itype_icecloud_diag!r}")
    if cfg.itype_satpres not in _SATPRES:
        raise ValueError(f"IconCloudCoverConfig.itype_satpres must be 1 or 2, got {cfg.itype_satpres!r}")
    if cfg.tune_cu_alfa > 0.0 and cfg.tune_cu_cdnc <= _KOE_CDNC50:
        # ICON divides by (tune_cu_cdnc - 50e6): zero or a sign-flipped ramp (vote Z1)
        raise ValueError(f"IconCloudCoverConfig.tune_cu_cdnc must exceed {_KOE_CDNC50:g} when "
                         f"tune_cu_alfa > 0, got {cfg.tune_cu_cdnc!r}")


def validate_icon_koe_config(config: IconCloudCoverConfig) -> None:
    """Validate the static KOE configuration, including its coupled widths."""
    if not isinstance(config, IconCloudCoverConfig):
        raise ValueError("icon_koe must be an IconCloudCoverConfig")
    _validate_static(config)
    icon_cloud_cover_widths(config)
    validate_smoothing_width("KOE ice_presence_rel_width", config.ice_presence_rel_width)
    validate_smoothing_width("KOE tiedtke_type_rel_width", config.tiedtke_type_rel_width)


def icon_cloud_cover_constants(cfg: IconCloudCoverConfig) -> dict:
    """Every real constant and config value the kernels read, as Python floats in
    ICON's folding order; pass it TRACED (a jit argument) so XLA cannot fold a
    division by a literal (vote W2).  The ``init_satpres_coeffs`` products are
    runtime operations in ICON, computed here in the same order."""
    _validate_static(cfg)
    c3les, c3ies, c4les, c4ies = _SATPRES[cfg.itype_satpres]
    c = dict(
        grav=_ICON_GRAV, grav_i=1.0 / _ICON_GRAV, rv=_RV, rdv=_ICON_RDV, one_m_rdv=1.0 - _ICON_RDV,
        o_m_rdv=1.0 - _ICON_RD / _RV, tmelt=_TMELT, tm40=_TMELT - _KOE_DT40, lvocv=_ICON_ALV / _ICON_CVD,
        c1es=_C1ES, c3les=c3les, c3ies=c3ies, c4les=c4les, c4ies=c4ies,
        c5les=c3les * (_TMELT - c4les),
        rdocp=_ICON_RD / _CPD, lhv_cpdr=_ICON_ALV * (1.0 / _CPD),
        uc1=_ICON_UC1, ucl=_ICON_UCL, uc2=_ICON_SQRT3,
        log_1em7=math.log(_COSMO_QI_LO), log_8em6_m_log_1em7=math.log(_COSMO_QI_HI) - math.log(_COSMO_QI_LO),
        conv_fac=_COSMO_CONV_FAC_NUM / _COSMO_CONV_FAC_DEN, d300=_KOE_SC_H300, d15=_KOE_D15,
        d55000=_KOE_P850 - _KOE_P300,
        d_cdnc50=float(cfg.tune_cu_cdnc) - _KOE_CDNC50,
        t_m50=_KOE_T_M50, p_m50=_KOE_P_M50, t_m25=_KOE_T_M25, p_m25=_KOE_P_M25,
        taudecay=(_KOE_TAUDECAY_NONE, float(cfg.tune_tau_deep), float(cfg.tune_tau_shallow),
                  float(cfg.tune_tau_mid)),
    )
    c.update({k: float(getattr(cfg, k)) for k in _CONFIG_REALS})
    return c


_exp = jnp.exp   # hooks: the oracle test swaps in glibc exp / log / pow (XLA's are not glibc's)
_log = jnp.log
_pow = jnp.power


def _powi3(x):
    return x * (x * x)   # gfortran -O0 x**3 (libgcc __powidf2)


def _fgew(c, t):
    return c["c1es"] * _exp(c["c3les"] * (t - c["tmelt"]) / (t - c["c4les"]))


def _fgee(c, t):
    return c["c1es"] * _exp(c["c3ies"] * (t - c["tmelt"]) / (t - c["c4ies"]))


def _fgqs(c, zzps, zzpv, zzpa):
    return c["rdv"] * zzps / (zzpa - c["one_m_rdv"] * zzpv)


def _fgqv(c, zzpv, zzpa):
    """cover_cosmo statement function ``fgqv = rdv*zzpv/(zzpa - o_m_rdv*zzpv)``."""
    return c["rdv"] * zzpv / (zzpa - c["o_m_rdv"] * zzpv)


def _dqsdt(c, t, zqs):
    d = t - c["c4les"]
    return c["c5les"] * (1.0 - zqs) * zqs / (d * d)


def _region(shape, iv_start, iv_end, k_start):
    ncol, nlev = shape
    col = (jnp.arange(ncol) >= iv_start) & (jnp.arange(ncol) < iv_end)
    return col[:, None] & (jnp.arange(nlev) >= k_start)[None, :]


def _pos(sw, x, scale):
    """``MAX(0, x)`` (operand order: 0 first)."""
    return sw.pos(fmax(jnp.zeros_like(x), x), x, scale)


def _pos_first(sw, x, scale):
    """``MAX(x, 0)`` (operand order: x first)."""
    return sw.pos(fmax(x, jnp.zeros_like(x)), x, scale)


def _cap1(sw, x):
    """``MIN(1, x)``."""
    return sw.min(jnp.ones_like(x), x)


def _cap1_first(sw, x):
    """``MIN(x, 1)``."""
    return sw.min(x, jnp.ones_like(x))


def _frac_gt(sw, hard, x):
    """Sign test ``x > 0`` of a fraction-valued ``x`` (band 0 .. width, scale 1)."""
    return sw.gt("comparison_rel_width", hard, x, 1.0)


def _safe_pow(sw, base, expo):
    """``base**expo`` (glibc pow), ``base >= 0``; differentiable mode: 0 at base 0
    without the ``log(0)`` of d/dexpo (vote V10)."""
    ok = base > 0.0
    v = _pow(sw.safe(base, ok), expo)
    return jnp.where(ok, v, 0.0 * v) if sw.diff else v


class KoeFields(NamedTuple):
    """``cldcov_koe`` arrays ([ncol, nlev] unless noted; level 0 = top).
    INTENT(IN): tt, pp, pgeo, deltaz, rho, rcld [ncol, nlev+1], cloud_num [ncol],
    ktype [ncol] int, fac_ccqc [ncol], pmfude_rate, plu, peis [ncol], rhoc_tend,
    kcinv [ncol] int (1-based), tfac, qv, qc, qi, qs, qni.
    INTENT(INOUT): qc_sgs, ttend_clcov, cc_tot, qc_tot, qi_tot, qx_conv,
    lstratocumulus [ncol] bool."""
    tt: jax.Array
    pp: jax.Array
    pgeo: jax.Array
    deltaz: jax.Array
    rho: jax.Array
    rcld: jax.Array
    cloud_num: jax.Array
    ktype: jax.Array
    fac_ccqc: jax.Array
    pmfude_rate: jax.Array
    plu: jax.Array
    peis: jax.Array
    rhoc_tend: jax.Array
    kcinv: jax.Array
    tfac: jax.Array
    qv: jax.Array
    qc: jax.Array
    qi: jax.Array
    qs: jax.Array
    qni: jax.Array
    qc_sgs: jax.Array
    ttend_clcov: jax.Array
    cc_tot: jax.Array
    qc_tot: jax.Array
    qi_tot: jax.Array
    qx_conv: jax.Array
    lstratocumulus: jax.Array


class KoeCloudProfiles(NamedTuple):
    """Column profiles passed from KOE to radiation optics."""
    cc_tot: jax.Array
    qc_tot: jax.Array
    qi_tot: jax.Array

    @classmethod
    def from_carry(cls, carry):
        return cls(carry[:, 1, :], carry[:, 2, :], carry[:, 3, :])


class KoeOutput(NamedTuple):
    qc_sgs: jax.Array
    ttend_clcov: jax.Array
    cc_tot: jax.Array
    qc_tot: jax.Array
    qi_tot: jax.Array
    qx_conv: jax.Array
    lstratocumulus: jax.Array     # bool (hard) or weight in [0, 1] (differentiable mode)

    @property
    def optics(self) -> KoeCloudProfiles:
        return KoeCloudProfiles(self.cc_tot, self.qc_tot, self.qi_tot)

    def pack_carry(self, dtype):
        return jnp.stack((self.qc_sgs, *self.optics), axis=1).astype(dtype)


def icon_cldcov_koe(f: KoeFields, consts, cfg: IconCloudCoverConfig, *, linit: bool, dtime,
                    iv_start: int = 0, iv_end: int | None = None, k_start: int = 0,
                    widths: dict | None = None,
                    ice_presence_rel_width: float | None = None) -> KoeOutput:
    """``mo_cldcov_koe::cldcov_koe``.  ``consts``: :func:`icon_cloud_cover_constants`
    of ``cfg`` (traced); ``cfg`` supplies the static switches; ``widths`` defaults to
    ``cfg``'s; ``dtime`` [s] the calling interval (pass traced for bitwise)."""
    _validate_static(cfg)
    c = consts
    if widths is None:
        widths = icon_cloud_cover_widths(cfg)
    else:
        for name, width in widths.items():
            validate_smoothing_width(f"ICON KOE {name}", width)
    sw = Switches(widths)
    ncol, nlev = f.tt.shape
    iv_end = ncol if iv_end is None else iv_end
    tt, pp, pgeo, rho, qv, qc, qi = f.tt, f.pp, f.pgeo, f.rho, f.qv, f.qc, f.qi
    zero = jnp.zeros_like(tt)

    zqisat_m50 = _fgqs(c, _fgee(c, c["t_m50"]), 0.0 * c["t_m50"], c["p_m50"])
    zqisat_m25 = _fgqs(c, _fgee(c, c["t_m25"]), 0.0 * c["t_m25"], c["p_m25"])
    rcld_asyfac = 0.0 if cfg.icpl_turb_clc == 1 else 2.0
    tfmax = _KOE_TFMAX0 + _KOE_EPS_A100 * (c["tune_thicklayfac"] - c["thicklayfac_sv"])
    dq1 = _KOE_DQ1_0 + _KOE_EPS_A100 * (c["tune_box_liq"] - c["box_liq_sv"]) * (c["tune_box_liq_asy"] - c["box_liq_asy_sv"])
    dq2 = 1.0 + _KOE_EPS_B400 * (c["tune_thicklayfac"] - c["thicklayfac_sv"]) * (c["tune_box_liq_asy"] - c["box_liq_asy_sv"])
    dq3 = 0.25 + _KOE_EPS_C2500 * (c["tune_box_liq"] - c["box_liq_sv"]) * (c["tune_thicklayfac"] - c["thicklayfac_sv"])

    vap_pres = qv * rho * c["rv"] * tt
    zqlsat = _fgqs(c, _fgew(c, tt), vap_pres, pp)
    zqisat = _fgqs(c, _fgee(c, tt), vap_pres, pp)
    zdqlsat_dT = _dqsdt(c, tt, zqlsat)
    zagl_lim = c["tune_box_liq_sfc_fac"] * c["box_liq_sv"] * (0.5 + _KOE_AGL_PER_M * pgeo * c["grav_i"])

    # stratocumulus / shallow-cumulus column diagnostics (kcinv 1-based; vote V9)
    kc0 = jnp.clip(f.kcinv - 1, 0, nlev - 1)
    pgeo_inv = jnp.take_along_axis(pgeo, kc0[:, None], axis=1)[:, 0]
    zsc_top = jnp.where(f.kcinv < nlev, pgeo_inv * c["grav_i"], 0.0 * pgeo_inv)
    peis = f.peis
    eis75 = _KOE_EIS_FRAC * c["tune_sc_eis"] + 0.0 * peis
    invmin = c["tune_sc_invmin"] + 0.0 * peis
    invmax = c["tune_sc_invmax"] + 0.0 * peis
    stratocumulus = and_(sw.cgt(peis > eis75, peis, eis75), sw.cgt(zsc_top > invmin, zsc_top, invmin),
                         sw.cgt(zsc_top < invmax, invmax, zsc_top))
    exp_lim = 1.0 + sw.min(0.5 + 0.0 * zsc_top, _pos(sw, (_KOE_SC_H500 - zsc_top) / c["d300"], 1.0))
    shallow_on = cfg.tune_cu_alfa > 0.0          # config value, not state
    if shallow_on:
        kt = f.ktype
        half = 0.5 + 0.0 * peis
        regime = or_((kt == 2) | (kt == 3), and_(sw.cgt(peis < 0.5, half, peis), kt == 0))
        cdnc = c["tune_cu_cdnc"] + 0.0 * f.cloud_num
        shallowcumulus = and_(sw.cgt(f.cloud_num < c["tune_cu_cdnc"], cdnc, f.cloud_num),
                              not_(stratocumulus), regime)
        ratio = (c["tune_cu_cdnc"] - f.cloud_num) / c["d_cdnc50"]
        zaux_sc = if_(shallowcumulus, _pos_first(sw, _cap1_first(sw, ratio), 1.0), jnp.zeros_like(ratio))
    else:
        zaux_sc = jnp.zeros((ncol,), tt.dtype)

    # stratiform liquid cloud
    thicklay_fac = sw.min(tfmax + zero, _pos(sw, c["tune_thicklayfac"] * (f.deltaz - _KOE_DZ150), 1.0))
    zdeltaq = sw.min(c["tune_box_liq"] * (1.0 + 0.5 * thicklay_fac), zagl_lim) * zqlsat
    zrcld = sw.min(_KOE_RCLD_CAP * zqlsat, 0.5 * (f.rcld[:, :-1] + f.rcld[:, 1:]))
    if cfg.icpl_turb_clc == 1:
        deltaq = sw.max(dq1 * zdeltaq, (4.0 * dq2 + thicklay_fac) * zrcld)
    else:
        deltaq = dq1 * zdeltaq + (dq2 + dq3 * thicklay_fac) * zrcld
    deltaq = sw.min(deltaq, 2.0 * zdeltaq)

    zh = pgeo * c["grav_i"]
    top = zsc_top[:, None] + zero
    sc_in = and_(stratocumulus[:, None], sw.le("comparison_rel_width", zh <= top, zh - top, jnp.abs(zh) + jnp.abs(top)),
                 sw.cgt(zh > c["tune_sc_invmin"], zh, c["tune_sc_invmin"] + zero))
    sc_lim = sw.min(sw.min(exp_lim[:, None] + zero,
                           3.0 / c["tune_sc_eis"] * (peis[:, None] - _KOE_EIS_FRAC * c["tune_sc_eis"])),
                    _KOE_SC_TFAC * (tt + _KOE_SC_DT - c["tmelt"]))
    sc_exp = if_(sc_in, _pos(sw, sc_lim, 1.0), zero)

    qtot = qv + qc
    sat_liq = sw.cgt(qtot - deltaq > zqlsat, qtot - deltaq, zqlsat)
    fac_sfc = (_pos(sw, zqlsat - (qv + deltaq), zqlsat) / deltaq
               * _pos(sw, (c["tune_box_liq"] - zagl_lim) / zagl_lim, 1.0))
    fac_sfc = _cap1(sw, fac_sfc)
    box_liq_asy = (c["tune_box_liq_asy"] * (1.0 + 0.5 * thicklay_fac + rcld_asyfac * zrcld / zqlsat)
                   * (1.0 - fac_sfc) + 2.0 * fac_sfc)
    par1 = box_liq_asy + 1.0
    par1 = par1 * c["allow_overcast"]
    zaux = qtot + box_liq_asy * deltaq - zqlsat
    cc_l = _cap1(sw, jnp.copysign(_safe_pow(sw, jnp.abs(zaux) / (par1 * deltaq), 2.0 - sc_exp), zaux))
    fac_aux = 1.0 + f.fac_ccqc[:, None] * (c["lvocv"] * zdqlsat_dT + thicklay_fac) * _cap1(sw, _KOE_FAC_AUX_CC * (1.0 - cc_l))
    if shallow_on:
        za = (c["tune_cu_alfa"] * (c["tune_cu_cdnc"] - f.cloud_num) / c["tune_cu_cdnc"])[:, None] + zero
        za = if_(_frac_gt(sw, cc_l > _KOE_CC_CU_MODE, cc_l - _KOE_CC_CU_MODE), 3.0 * za, za)
        mod = _pos_first(sw, _cap1_first(sw, cc_l + za * (cc_l - _KOE_CC_CU_MODE)), 1.0)
        cc_l = if_(and_(shallowcumulus[:, None], _frac_gt(sw, cc_l < 1.0, 1.0 - cc_l)), mod, cc_l)
    qc_unsat = if_(_frac_gt(sw, cc_l > 0.0, cc_l), deltaq * (cc_l * cc_l) / fac_aux, zero)
    cc_turb_liq = if_(sat_liq, 1.0 + zero, cc_l)
    qc_turb = if_(sat_liq, qtot - zqlsat, qc_unsat)

    qsgs_new = _pos(sw, qc_turb - qc, zqlsat)
    if linit or not cfg.lsgs_cond:
        ttend = zero
    else:
        ttend = c["lvocv"] / dtime * (qsgs_new - f.qc_sgs)

    # ice cloud
    rhcrit_sgsice = 1.0 - 0.25 * c["tune_sgsclifac"] * _pos(sw, _KOE_RHCRIT_ICE - zqisat / zqlsat, 1.0)
    fac_aux_i = 1.0 - _cap1(sw, _pos(sw, tt - c["tm40"], c["d15"]) / c["d15"])
    if cfg.itype_icecloud_diag == 2:
        box_ice = c["tune_box_ice"] * sw.max(sw.min(jnp.sqrt(0.5 / rho), 2.0 + zero), 1.0 + zero)
    else:
        box_ice = c["tune_box_ice"] + zero
    qi_mod = sw.max(qi, _KOE_SNOW_FRAC * (qi + f.qs)) if cfg.l_addsnow else qi
    qi_mod = qi_mod + fac_aux_i * _cap1(sw, c["tune_sgsclifac"] * zrcld / (box_ice * zqisat)) * \
        _pos(sw, qv - rhcrit_sgsice * zqisat, zqisat)
    ice_present = (sw.pres(qi_mod > c["zcldlim"], qi_mod, c["zcldlim"])
                   if ice_presence_rel_width is None else
                   koe_ice_presence(qi_mod, c["zcldlim"], ice_presence_rel_width))
    deltaq_i = box_ice * sw.min(zqisat_m25 + zero, zqisat)
    qisat_grid = sw.max(qv, zqisat)
    sat_ice = sw.cgt(qv + qi_mod - deltaq_i > qisat_grid, qv + qi_mod - deltaq_i, qisat_grid)
    zaux_i = sw.min(_KOE_ICE_BOX40 * box_ice * (qi_mod + _pos(sw, qv - zqisat, zqisat)),
                    qv + qi_mod + deltaq_i - qisat_grid)
    cc_i = zaux_i / (2.0 * deltaq_i)
    qi_unsat = if_(_frac_gt(sw, cc_i > 0.0, cc_i),
                   sw.max(sw.min(qi_mod, zqisat * cc_i), zaux_i * zaux_i / (4.0 * deltaq_i)), zero)
    cc_turb_ice = if_(ice_present, if_(sat_ice, 1.0 + zero, cc_i), zero)
    qi_turb = if_(ice_present, if_(sat_ice, qi_mod, qi_unsat), zero)

    if cfg.itype_icecloud_diag == 2:
        eps = _KOE_ZEPS
        thin = and_(sw.pres(f.qni > eps, f.qni, eps),
                    _frac_gt(sw, cc_turb_ice > eps, cc_turb_ice - eps),
                    sw.le("presence_width", qc < eps, qc - eps, 1.0))   # absence = 1 - presence band
        rad = rho * f.qni * _powi3(f.deltaz)
        zt = jnp.sqrt(sw.safe(rad, rad > 0.0))   # finite adjoint at qni = 0 (weight 0 there)
        cc_a = sw.min(cc_turb_ice, rho * qi_turb * zt)
        za = 1.0 - 0.5 * _pos_first(sw, _cap1_first(sw, (_KOE_P850 - pp) / c["d55000"]), 1.0)
        ok = cc_a > 0.0
        cc_b = _cap1_first(sw, _exp(_log(sw.safe(cc_a / za, ok)) / za))
        if sw.diff:
            cc_b = jnp.where(ok, cc_b, zero)
        cc_turb_ice = if_(thin, cc_b, cc_turb_ice)
    else:
        cc_turb_ice = sw.min(cc_turb_ice, qi_turb / (_KOE_ICE_QFAC * zqisat_m50))

    cc_turb = sw.max(cc_turb_liq, cc_turb_ice)
    cc_turb = _cap1_first(sw, _pos(sw, cc_turb, 1.0))
    qc_turb = _pos(sw, qc_turb, zqlsat)
    qi_turb = _pos(sw, qi_turb, zqisat)

    # convective cloud
    tfac = f.tfac
    tau = jnp.stack([jnp.asarray(t) for t in c["taudecay"]])[f.ktype][:, None]
    satdef_fac = 1.0 - sw.min(_KOE_SATDEF_MAX + zero, _KOE_SATDEF_FAC * (tfac * (zqlsat - qv) + (1.0 - tfac) * (zqisat - qv)))
    du = f.pmfude_rate / rho
    cc_conv = du / (du + 1.0 / (tau * satdef_fac))
    cc_conv = (1.0 - zaux_sc[:, None]) * cc_conv + zaux_sc[:, None] * _KOE_CC_CU_MIN
    plu_kp1 = jnp.concatenate([f.plu[:, 1:], f.plu[:, -1:]], axis=1)   # jkp1 = MIN(jk+1, klev)
    qc_conv = cc_conv * plu_kp1 * tfac
    qi_conv = cc_conv * plu_kp1 * (1.0 - tfac)
    qcc_cap = _KOE_QCC_CAP * c["tune_box_liq"] * zqlsat
    qcc = _pos(sw, sw.min(qcc_cap, (f.rhoc_tend / rho) * tau * (1.0 - 4.0 * (1.0 - qv / zqlsat))), qcc_cap)
    sq_arg = qcc / (c["tune_box_liq"] * zqlsat)
    sq_ok = sq_arg > 0.0
    sq = jnp.sqrt(sw.safe(sq_arg, sq_ok))
    if sw.diff:
        sq = jnp.where(sq_ok, sq, zero)
    cc_conv = sw.max(cc_conv, sq)
    qc_conv = sw.max(qcc, qc_conv)
    cc_conv = _cap1_first(sw, _pos(sw, cc_conv, 1.0))
    qc_conv = sw.min(_pos(sw, qc_conv, zqlsat), _KOE_QCONV_QV * qv)
    qi_conv = sw.min(_pos(sw, qi_conv, zqisat), _KOE_QCONV_QV * qv)

    reg = _region((ncol, nlev), iv_start, iv_end, k_start)
    colr = (jnp.arange(ncol) >= iv_start) & (jnp.arange(ncol) < iv_end)

    def put(new, old):
        return jnp.where(reg, new, old)

    out_qx = put(qi_conv + qc_conv, f.qx_conv) if cfg.loutput_qnx else f.qx_conv
    if cfg.loutput_strato:
        old = f.lstratocumulus
        if stratocumulus.dtype != jnp.bool_:
            old = old.astype(stratocumulus.dtype)
        out_strat = jnp.where(colr, stratocumulus, old)
    else:
        out_strat = f.lstratocumulus
    cc_tot = sw.max(cc_turb, cc_conv)
    if sw.diff:
        # the smooth max overshoots 1 by up to limiter_rel_width/4 where both are ~1; the
        # smooth min with 1 stays <= 1 (vote Y1); hard mode keeps ICON's expression
        cc_tot = sw.min(cc_tot, jnp.ones_like(cc_tot))
    return KoeOutput(
        qc_sgs=put(qsgs_new, f.qc_sgs), ttend_clcov=put(ttend, f.ttend_clcov),
        cc_tot=put(cc_tot, f.cc_tot), qc_tot=put(sw.max(qc_turb, qc_conv), f.qc_tot),
        qi_tot=put(sw.max(qi_turb, qi_conv), f.qi_tot), qx_conv=out_qx, lstratocumulus=out_strat)


def koe_ice_presence(q_ice, threshold, width=_KOE_ICE_PRESENCE_REL_WIDTH):
    """X2's one-sided C1 ramp starts at the ICON ice threshold."""
    validate_smoothing_width("KOE ice presence", width)
    return (q_ice > threshold if width == 0.0
            else step_rel(q_ice - threshold, threshold, width))


def koe_liquid_fraction(temperature, width=IconCloudCoverConfig().temperature_width_K):
    """W24's quadratic phase partition with 0.1 K C1 endpoint bands."""
    validate_smoothing_width("KOE liquid fraction", width)
    above_ice = temperature - (constants.T_freeze - _KOE_TFAC_SPAN_K)
    if width == 0.0:
        fraction = jnp.clip(above_ice / _KOE_TFAC_SPAN_K, 0., 1.)
    else:
        lower = positive_part_rel(above_ice, 1., width)
        upper = positive_part_rel(_KOE_TFAC_SPAN_K - lower, 1., width)
        fraction = 1. - upper / _KOE_TFAC_SPAN_K
    return fraction ** 2


class KoeConvection(NamedTuple):
    """Transient W20/W21 plume inputs, in KOE type order if weighted."""
    ktype: jax.Array | None
    class_weights: jax.Array | None
    pmfude_rate: jax.Array
    plu: jax.Array


def koe_type_weights(active, ktype, deep_weight, mid_weight):
    """Route a diagnosed plume in ICON type order (none, deep, shallow, mid).

    The unused part of a midlevel trigger belongs to the no-convection
    response. A midlevel plume has no companion surface-based plume.

    KNOWN DIFFERENCE (F1): The convection scheme supplies its own hard
    active-plume mask (ldcum). Only the KOE type response is blended.
    """
    active = jnp.asarray(active, dtype=bool)
    mid = active & (ktype == 3)
    surface = active & ~mid
    mid_weight = jnp.where(mid, mid_weight, 0.)
    return jnp.stack((1. - surface - mid_weight,
                      surface * deep_weight, surface * (1. - deep_weight),
                      mid_weight))


def run_icon_koe(state, coord, sdss, qc_sgs, dt, *, convection=None,
                 config=IconCloudCoverConfig()):
    """W20–W26 bridge from current atmospheric fields to KOE cloud optics.

    KNOWN DIFFERENCES
    - Smooth Bechtold blends KOE outputs with the host's deep/shallow/midlevel
      weights and CAPE gate. Its detrainment and liquid are from the host plume.
    - Faithful Bechtold uses IFS detrainment and updraft liquid. Tiedtke uses
      the WRF equivalents. For active plumes, the adapters blend KOE type
      responses in their threshold bands and route unused midlevel weight
      to no convection. The hard plume diagnostics are still available.
    - Other schemes have no mapped plume and take ICON's no-convection inputs.
    - Liquid detrainment uses the host liquid source multiplied by air density.
    - The host has no ICON inversion/EIS diagnosis. Inversion and EIS use
      ICON's disabled values, and fac_ccqc is unity. Droplet number comes from
      the lowest level or ICON's prescribed 150e6 m^-3. Ice number is the host
      tracer or zero.
    - The W24/X2 endpoint tests measure tfac differences of -7.57445e-7 and
      +6.57137e-4 at 0.05 K inside the cold and warm ends, respectively.
      The ice-presence weight differs by -0.5 halfway across its relative
      band. Zero widths recover the hard forms.
    - The host applies ttend_clcov as slow-physics heating, as in ICON
      mo_nh_interface_nwp.f90:2576–2577. It retains the tendency for budgets.
      The column heating corresponds to the latent-energy change in qc_sgs.
    - With L3 radiation cadence, an independent radiation solve samples the
      KOE profiles in the incoming carry. The profiles are zero until the
      first KOE diagnosis. Every-step fused radiation uses the new diagnosis.
    """
    tracers = {name: getattr(field, "data", field)
               for name, field in (state.tracers or {}).items()}
    return run_icon_koe_columns(
        state.T.data, state.p_s.data, tracers, coord, sdss, qc_sgs, dt,
        convection=convection, config=config)


def run_icon_koe_columns(temperature, pressure, tracers, coord, sdss, qc_sgs, dt,
                         *, convection=None, config=IconCloudCoverConfig()):
    """Diagnose KOE from the post-convection/turbulence atmospheric columns."""
    nlev = temperature.shape[-1]
    tt = temperature.reshape(-1, nlev)
    ncol = tt.shape[0]
    zeros = jnp.zeros_like(tt)
    ones = jnp.ones_like(tt[:, 0])

    def tracer(name, default):
        field = (tracers or {}).get(name)
        return default if field is None else jnp.asarray(field).reshape(tt.shape)

    qv = tracer("q_v", None)
    qc = tracer("q_c", None)
    if qv is None or qc is None:
        raise ValueError("ICON KOE requires host q_v and q_c")
    pp = coord.pressure_at_full(pressure).reshape(tt.shape)
    ph = coord.pressure_at_half(pressure).reshape(ncol, nlev + 1)
    zf, zh = compute_heights_from_sigma(tt, ph, q_v=qv)
    rho = compute_rho(tt, pp, q_v=qv)
    if hasattr(coord, "column_z_half"):
        zf, zh = coord.column_z_full, coord.column_z_half
        rho, _ = coord.column_rho_dz
    nc = tracer("N_c", None)
    cloud_num = (_KOE_CDNC_DEFAULT_M3 * ones if nc is None
                 else rho[:, -1] * nc[:, -1])
    if sdss.shape != (ncol, nlev + 1):
        raise ValueError("ICON KOE requires half-level SDSS from ICON turbulence")
    if getattr(qc_sgs, "shape", None) != tt.shape:
        raise ValueError("ICON KOE requires one qc_sgs profile per column")
    ktype = jnp.zeros(ncol, dtype=jnp.int32)
    rate = plume = rhoc_tend = zeros
    weights = None
    if convection is not None:
        mapping, liquid_source = convection
        rate, plume = mapping.pmfude_rate, mapping.plu
        rhoc_tend = rho * liquid_source
        weights = mapping.class_weights
        if mapping.ktype is not None:
            ktype = mapping.ktype
    fields = KoeFields(
        tt=tt, pp=pp, pgeo=constants.g * (zf - zh[:, -1:]), deltaz=-jnp.diff(zh),
        rho=rho, rcld=sdss, cloud_num=cloud_num, ktype=ktype,
        fac_ccqc=ones, pmfude_rate=rate, plu=plume, peis=jnp.zeros_like(ones),
        rhoc_tend=rhoc_tend, kcinv=jnp.full_like(ktype, nlev),
        tfac=koe_liquid_fraction(tt, config.temperature_width_K), qv=qv, qc=qc,
        qi=tracer("q_i", zeros), qs=tracer("q_s", zeros), qni=tracer("N_i", zeros),
        qc_sgs=qc_sgs, ttend_clcov=zeros, cc_tot=zeros, qc_tot=zeros, qi_tot=zeros,
        qx_conv=zeros, lstratocumulus=jnp.zeros(ncol, dtype=bool),
    )
    _, kstart = icon_turb_reference_indices(coord)
    consts = icon_cloud_cover_constants(config)

    def evaluate(types):
        active = types[:, None] != 0
        return icon_cldcov_koe(
            fields._replace(ktype=types, pmfude_rate=jnp.where(active, rate, zeros),
                            plu=jnp.where(active, plume, zeros),
                            rhoc_tend=jnp.where(active, rhoc_tend, zeros)),
            consts, config, linit=False, dtime=dt,
            k_start=kstart - 1, ice_presence_rel_width=config.ice_presence_rel_width)

    if weights is None:
        return evaluate(ktype)
    # Evaluate all KOE class responses in one batched kernel. The type changes
    # the nonlinear decay and (when configured) shallow-cumulus response.
    classes = jnp.broadcast_to(jnp.arange(weights.shape[0])[:, None], weights.shape)
    # Zero-weight classes use no-convection inputs so an unused plume cannot
    # contaminate the blend through 0 * NaN.
    outputs = jax.vmap(evaluate)(jnp.where(weights != 0., classes, 0))
    return jax.tree.map(
        lambda x: jnp.sum(x * weights.reshape(weights.shape + (1,) * (x.ndim - 2)), axis=0),
        outputs,
    )


class CosmoFields(NamedTuple):
    """``cover_cosmo`` arrays (branch icldm_rad = 3, lprog_qi, p0 = 0).  INTENT(IN):
    t, pp (full pressure), pgeo, qv, qc, qi [ncol, nlev]; ps, t_g [ncol];
    llandmask, ldcum [ncol] bool; kcbot, kctop [ncol] int (1-based).
    INTENT(INOUT): clc_sgs, zwv, zclc, zclwc, zciwc (clc_con is zeroed whole)."""
    t: jax.Array
    pp: jax.Array
    pgeo: jax.Array
    qv: jax.Array
    qc: jax.Array
    qi: jax.Array
    ps: jax.Array
    t_g: jax.Array
    llandmask: jax.Array
    ldcum: jax.Array
    kcbot: jax.Array
    kctop: jax.Array
    clc_sgs: jax.Array
    zwv: jax.Array
    zclc: jax.Array
    zclwc: jax.Array
    zciwc: jax.Array


class CosmoOutput(NamedTuple):
    clc_sgs: jax.Array
    clc_con: jax.Array
    zwv: jax.Array
    zclc: jax.Array
    zclwc: jax.Array
    zciwc: jax.Array


def icon_cover_cosmo(f: CosmoFields, consts, cfg: IconCloudCoverConfig, *, iv_start: int = 0,
                     iv_end: int | None = None, k_start: int = 0,
                     widths: dict | None = None) -> CosmoOutput:
    """``mo_cover_cosmo::cover_cosmo`` as ICON calls it (icldm_rad = 3, lprog_qi =
    .TRUE., p0 = 0; vote V2).  kctop/kcbot neighbours are clipped into the column
    (Fortran reads out of bounds at kctop = 1 or ke; vote W3)."""
    _validate_static(cfg)
    c = consts
    sw = Switches(icon_cloud_cover_widths(cfg) if widths is None else widths)
    t, pp, qv, qc, qi = f.t, f.pp, f.qv, f.qc, f.qi
    ncol, nlev = t.shape
    iv_end = ncol if iv_end is None else iv_end
    zero = jnp.zeros_like(t)
    one = 1.0 + zero
    reg = _region((ncol, nlev), iv_start, iv_end, k_start)
    k = jnp.arange(nlev)[None, :] + 1             # Fortran level index

    # Section 3.0: convective cloud cover (Ritter)
    kt0 = jnp.clip(f.kctop - 1, 0, nlev - 1)
    kb0 = jnp.clip(f.kcbot - 1, 0, nlev - 1)
    g_top = jnp.take_along_axis(f.pgeo, kt0[:, None], axis=1)
    g_bot = jnp.take_along_axis(f.pgeo, kb0[:, None], axis=1)
    in_conv = (f.ldcum & (f.kctop > 0))[:, None] & (k <= f.kcbot[:, None]) & (k >= f.kctop[:, None]) & reg
    cc0 = c["conv_fac"] * (g_top - g_bot) / c["grav"] + zero
    t_up = jnp.concatenate([t[:, :1], t[:, :-1]], axis=1)      # t(k-1)
    t_dn = jnp.concatenate([t[:, 1:], t[:, -1:]], axis=1)      # t(k+1)
    zdtbot = t_dn - t
    zdttop = t - t_up
    anvil = and_(k == f.kctop[:, None], sw.tgt(zdtbot > 0.0, zdtbot), sw.tle(zdttop <= 0.0, zdttop))
    cc1 = if_(anvil, 2.0 * cc0, cc0)
    cc1 = sw.min(one, sw.max(_COSMO_CLC_CON_MIN + zero, cc1))
    clc_con = jnp.where(in_conv, cc1, zero)

    # Section 3.1: saturation specific humidities
    zph = 0.0 + pp
    zse = _fgqv(c, _fgee(c, t), zph)
    zsw = _fgqv(c, _fgew(c, t), zph)

    # Section 3.2, icldm_rad = 3 with lprog_qi
    zt_ice1 = c["tmelt"] - _COSMO_DT_ICE1
    zt_ice2 = c["tmelt"] - _COSMO_DT_ICE2
    zsigma = zph / f.ps[:, None]
    zqdw = qv + qc
    zf_ice = 1.0 - _cap1(sw, _pos(sw, (t - zt_ice2) / (zt_ice1 - zt_ice2), 1.0))
    zqdw = zqdw + qi
    zsex = zsw * (1.0 - zf_ice) + zse * zf_ice

    zpio = _pow(_COSMO_INV_P0 * zph, c["rdocp"])
    zpiu_s = _pow(_COSMO_INV_P0 * f.ps, c["rdocp"])[:, None] + zero
    zdthdz_sfc = t / zpio - f.t_g[:, None] / zpiu_s
    zpiu_k = jnp.concatenate([zpio[:, 1:], zpio[:, -1:]], axis=1)
    zpim = 0.5 * (zpio + zpiu_k)
    qv_dn = jnp.concatenate([qv[:, 1:], qv[:, -1:]], axis=1)
    zdthdz_k = t / zpio - t_dn / zpiu_k + (c["lhv_cpdr"] / zpim) * (qv - qv_dn)
    sig95 = sw.cgt(zsigma > _COSMO_SIG95, zsigma, _COSMO_SIG95 + zero)
    # ICON sets zdthdz = 0 where sigma <= 0.95, but only tests it under sigma > 0.95:
    # the unweighted jump keeps the temperature band on the jump itself
    zdthdz = jnp.where(k == nlev, zdthdz_sfc, zdthdz_k)

    zuc = _COSMO_SIG95 - c["uc1"] * zsigma * (1.0 - zsigma) * (1.0 + c["uc2"] * (zsigma - 0.5))
    zcs = _pos(sw, _cap1(sw, (zqdw / zsex - zuc) / (c["ucl"] - zuc)), 1.0)
    zcs = zcs * zcs
    zcs = if_(and_(sig95, sw.tgt(zdthdz < 0.0, -zdthdz)), zero, zcs)
    qc_pres = sw.pres(qc > 0.0, qc, 0.0)
    zcs = if_(and_(qc_pres, f.llandmask[:, None] & (k < nlev)), one, zcs)
    qi_pres = sw.pres(qi > 1.0e-7, qi, 1.0e-7)
    clc_sgs = if_(qi_pres, one, zcs)

    zclws = _COSMO_CLWS_FAC * zsex
    zclwcs = zclws * (1.0 - zf_ice)
    zclics = zclws * zf_ice
    zclwcs = if_(qc_pres, sw.max(zclwcs, 0.5 * qc), zclwcs)
    zclics = if_(qi_pres, sw.max(zclics, 0.5 * qi), zclics)
    zclwk = sw.max(2.0 * zclws, _COSMO_CLWK_MIN + zero)
    zclwck = zclwk * (1.0 - zf_ice)
    zclick = zclwk * zf_ice
    thin = and_(sw.le("presence_width", zclwcs <= 1.0e-10, zclwcs - 1.0e-10, 1.0),   # absence = 1 - presence
                sw.pres(zclics > 0.0, zclics, 0.0))
    lratio = (_log(sw.safe(zclics, zclics > 0.0)) - c["log_1em7"]) / c["log_8em6_m_log_1em7"]
    clc_sgs = if_(thin, clc_sgs * _cap1(sw, _pos(sw, lratio, 1.0)), clc_sgs)
    zclwc = zclwck * clc_con + zclwcs * clc_sgs * (1.0 - clc_con)
    zciwc = zclick * clc_con + zclics * clc_sgs * (1.0 - clc_con)
    zclc = clc_sgs + clc_con * (1.0 - clc_sgs)

    # restrictions for radiative calculations
    zwv = sw.min(sw.max(_COSMO_ZEPH2O + zero, qv), zsw)
    zclc = sw.max(_COSMO_ZEPCLC + zero, sw.min(1.0 - _COSMO_ZEPCLC + zero, zclc))
    zclwc = sw.max(_COSMO_ZCLWCM + zero, zclwc)
    zciwc = sw.max(_COSMO_ZCLWCM + zero, zciwc)

    def put(new, old):
        return jnp.where(reg, new, old)

    return CosmoOutput(clc_sgs=put(clc_sgs, f.clc_sgs), clc_con=clc_con, zwv=put(zwv, f.zwv),
                       zclc=put(zclc, f.zclc), zclwc=put(zclwc, f.zclwc), zciwc=put(zciwc, f.zciwc))


class SimpleOutput(NamedTuple):
    cc_tot: jax.Array
    qc_tot: jax.Array
    qi_tot: jax.Array


def icon_cloud_cover_simple(inwp_cldcover: int, qc, qi, cc_tot, qc_tot, qi_tot, consts,
                            cfg: IconCloudCoverConfig, *, iv_start: int = 0,
                            iv_end: int | None = None, k_start: int = 0,
                            widths: dict | None = None) -> SimpleOutput:
    """``mo_cloud_cover::cloud_cover_simple``: case 0 (off) zeroes cover and
    condensate; case 5 (grid scale) is cover 1 where ``qc + qi > zcldlim``.
    ``qv_tot`` is not written by ICON and therefore not an argument."""
    if inwp_cldcover not in (0, 5):
        raise ValueError(f"cloud_cover_simple handles inwp_cldcover 0 or 5, got {inwp_cldcover!r}")
    sw = Switches(icon_cloud_cover_widths(cfg) if widths is None else widths)
    ncol, nlev = qc.shape
    iv_end = ncol if iv_end is None else iv_end
    reg = _region((ncol, nlev), iv_start, iv_end, k_start)
    zero = jnp.zeros_like(qc)
    if inwp_cldcover == 0:
        cc, ql, qf = zero, zero, zero
    else:
        s = qc + qi
        cc = if_(sw.pres(s > consts["zcldlim"], s, consts["zcldlim"]), 1.0 + zero, zero)
        ql, qf = qc, qi
    return SimpleOutput(jnp.where(reg, cc, cc_tot), jnp.where(reg, ql, qc_tot), jnp.where(reg, qf, qi_tot))
