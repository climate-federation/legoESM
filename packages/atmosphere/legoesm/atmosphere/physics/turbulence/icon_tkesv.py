"""ICON TKESV turbulence closure (``inwp_turb = 7``; Mironov and Machulskaya): port of ICON
release-2026.10-public 7de853356c ``mo_turb_tkesv.f90`` / ``mo_data_tkesv.f90`` under the ForTress
translation rules T1-T14 and votes
``.physics-validator/icon_oracle/nwp_tkesv/RULES.md``.

:func:`turb_tkesv` advances turbulence kinetic energy (TKE, ``tke`` [m2 s-2], not ``sqrt(2 TKE)``) and
the (co)variances of liquid-water potential temperature and total water (``tt``, ``qq``, ``qt``) on
half levels, and returns the tendencies of u, v, T, qv, qc by implicit vertical diffusion with a
non-gradient buoyancy flux.  Fluxes are algebraic (:func:`stabfun_tkesv_light`), the buoyancy terms use
a statistical cloud scheme (:func:`sgscld_b95`).  :func:`init_turb_tkesv` gives the initial TKE,
(co)variances and diffusivities from an equilibrium closure.

HARD LIMIT.  With all four width fields 0 (:data:`ICON_TKESV_HARD_LIMIT`) this is ICON's arithmetic in ICON's
order, bitwise with the compiled Fortran on the banked fixtures (``port/compare_port.py``: glibc exp / log / pow
through the ``_exp``, ``_log``, ``_pow`` hooks, XLA capped at SSE4_2 without algsimp).  Nothing in the model calls
the module.

SMOOTH DEFAULT (RULE 5).  The 68 tests, MAX and MIN on the model state that can act (table in RULES.md; the guards
that cannot are listed below, "Kept exact") have a C1 form that is exact outside a narrow band: 1 % of the size of
the compared quantities (``limiter_rel_width``, ``positive_part_rel_width``, ``comparison_rel_width``), 1e-9 kg/kg
for "water is present" (``presence_width``).
Square roots of exactly 0 (TKE, deformation, stress) get derivative 0; with zero surface TKE the length of the stress vector
keeps its cusp at zero stress.

KNOWN DIFFERENCES from ICON at the default (largest |smooth - hard| in a column over the column's largest |hard|;
all of them, per call, output and column, in ``tests/atmosphere/icon_tkesv_smooth_gaps.json``).  In the three
banked time steps (24 columns each) at least 11 columns have diffusivities within 1e-12 and at most 7 differ by
more than 1 %; the large ones are layers whose stratification is inside the band:

* Sign of the stratification.  ICON jumps there by 2 (diffusivity of scalars), 0.4 (of momentum) and 1.33
  (dissipation).  In a near-neutral layer ``tkvm`` differs by up to 0.705, ``tkvh`` by 0.50; in a nearly steady column
  ``u_tens`` by 5.8 times and ``tke_tens`` by 79 times the column's largest value; ``comparison_rel_width``.
* Variance of virtual potential temperature near 0: ICON switches the non-gradient flux off at a threshold, here it
  fades (``tt_new`` 0.042); ``comparison_rel_width``.
* Grid-scale condensation starts smoothly within 1 % of saturation (``qc_tens`` 0.25); ``positive_part_rel_width``.
* Standard deviation ``rcld`` where the terms of the variance cancel to within 1 %: 0.06 in the time steps, 1.0 where
  they cancel to round-off; ``positive_part_rel_width``.
* Initial TKE at Richardson numbers 0.93-0.95 (0.46) and -100 to -102 (the free-convection formula is 5 times the
  closure's value there); ``comparison_rel_width``.
* A trace of cloud water, below 1e-9 kg/kg, counts in part (up to 0.41 in ``qv_tens`` for qc = 1e-25 everywhere).
* Overcast layers: cover 0.9975 instead of 1 (``MIN(1, .)`` at its tie); ``limiter_rel_width``.
* Roughness just below ``gz0 = 0.01`` m2 s-2: the two forms of the minimum diffusivities are blended (``tke_tens`` 10 times
  the largest value of a nearly steady column); ``comparison_rel_width``.
* TKE source of the subgrid orography: fades out below 1 % of the root of the sum of squares of its terms, the
  dissipation and the shear production at S2 = 1e-6 s-2 (``tke_tens`` 0.010); ``positive_part_rel_width``.

Invariants.  Kept: diffusivities of :func:`turb_tkesv` above their minima (the initialisation has none), cover in
[0, 1], qv and qc >= 0, condensation conserves qv + qc.  Weakened: ``MAX(qv, 0)`` and ``MAX(qc, 0)`` remove up to 4/27
of the band (1 % of the root of the sum of squares of old value, source and result) from a value inside it.  In the
banked time steps the column water of the default differs from ICON's by at most 3.4e-5 kg/m2 per step; ICON's own
column budget is off by up to 9.4e-3 kg/m2 there (its non-gradient flux divergence is not weighted with density, :1982).

Kept exact, because they cannot act on states the scheme produces, or at TKE = 0 only (vote G9): ``MAX(Exner, 1e-25)``,
``MAX(SQRT(tke), 1e-25)`` (TKE = 0), ``tau < 1e-25`` (needs TKE above 1e46), ``MAX(Gm2 c**2, 1e-25)``, the second
``MAX(tke, tkemin)`` of the initialisation, ``MAX(S2, 1e-25)`` of a Richardson number of which only the sign is used,
and only by the hard form, ``MIN(cover, 1)`` of a mean of covers, ``MAX(discr, 0)`` of a positive
definite form, the 0/1 cloud scheme for sigma <= 1e-25.  Height ramps, masks, ``l_pat`` and level selections do not
depend on the state.

Ported path: the compile-time switches ICON ships (``mo_data_tkesv.f90:90-159``): simplified stability
functions, Blackadar length scale with stability limit, the Bechtold cloud scheme, qv and qc diffused
separately, minimum diffusivities for troposphere and stratosphere, TKE sources by horizontal shear and
subgrid orography, time-filtered (co)variances.  The arms these switches exclude are not ported.

* ICON's implicitness factors are compile-time 1; the factors and the terms ``(1 - impl)*(...)``, zero
  for finite operands, are left out.
* The 0/1 cloud cover of :1174 is left out: ``ss >= 1e-25`` makes its test ``SQRT(ss) <= 1e-25``
  impossible.
* ICON's optional inputs are required here (ICON stops without them) and its optional diagnostics are
  always returned.

Arrays are ``(ncol, level)``, level 0 = model top; full levels ``ke``, half levels ``ke + 1`` (last =
surface).  Surface fluxes and the ``lbc_*`` tile (co)variance fluxes are positive downward, as in ICON.
Outputs ICON does not write at the surface half level (``tkvm``, ``tkvh``, ``edr``, ``*_flux``) have
shape ``(ncol, ke)``; ``tket_hshr`` holds half levels 2..ke, shape ``(ncol, ke - 1)``.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_specific_humidity
from legoesm.atmosphere.physics.microphysics.icon_graupel import (
    IconGraupelConfig,
    icon_graupel_coefficients,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    and_,
    as_weight,
    clip_q,
    if_,
    min_tie_first,
    nonzero,
    not_,
    tetens_vapor_pressure,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10 as fmax
from legoesm.atmosphere.physics.microphysics.icon_switches import fmin_gf10 as fmin
from legoesm.core.smooth import smooth_min_c1, sqrt_rel, stable_div, validate_smoothing_width
from legoesm.timestepping.tridiagonal import thomas_solve

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON TKESV turbulence closure (inwp_turb = 7, Mironov and Machulskaya): prognostic TKE and scalar "
        "(co)variances, algebraic fluxes with a non-gradient buoyancy part, statistical subgrid clouds, implicit "
        "vertical diffusion of u, v, T, qv, qc.  RULE 5 smooth default; ICON's hard form at ICON_TKESV_HARD_LIMIT."
    ),
    "inputs": {
        "hhl": "m", "rdz_half/rdz_full": "1/m", "ps": "Pa", "rho": "kg/m^3", "epr": "1 (Exner)", "dp0": "Pa",
        "u/v": "m/s", "t/t_g": "K", "qv/qc/qv_s": "kg/kg", "tke": "m^2/s^2 (TKE itself, not sqrt(2 TKE))",
        "tt": "K^2", "qq": "(kg/kg)^2", "qt": "K kg/kg", "shfl_s": "W/m^2", "qvfl_s": "kg/m^2/s",
        "umfl_s/vmfl_s": "N/m^2",
        "lbc_tt/lbc_tq/lbc_qt/lbc_qq": "K W/m^2, K kg/m^2/s, kg/m^3 W/m^2, kg/m^3 kg/m^2/s", "tvm": "m/s",
        "gz0": "m^2/s^2", "hdef2/hdiv": "1/s^2, 1/s", "l_hori/l_pat": "m", "ut_sso/vt_sso": "m/s^2", "dt": "s",
        "trop_mask/innertrop_mask/tkred_sfc/tkred_sfc_h": "1",
    },
    "outputs": {
        "tkvm/tkvh": "m^2/s", "rcld": "kg/kg", "u_tens/v_tens": "m/s^2", "t_tens": "K/s", "qv_tens/qc_tens": "1/s",
        "tke_tens": "m^2/s^3", "tke_new": "m^2/s^2", "tt_new": "K^2", "qq_new": "(kg/kg)^2", "qt_new": "K kg/kg",
        "edr/tket_hshr/tet_flux/vap_flux/liq_flux": "m^2/s^3",
    },
    "sign_convention": (
        "Levels top-down, heights and gradients positive upward, turbulent fluxes positive upward inside the scheme; "
        "surface fluxes and lbc_* positive downward as ICON passes them, so a positive shfl_s cools the column."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Mironov and Machulskaya (2017), COSMO Tech. Rep. 30, doi 10.5676/DWD_pub/nwv/cosmo-tr_30; "
        "ICON release-2026.10-public 7de853356c mo_turb_tkesv.f90, mo_data_tkesv.f90"
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_tkesv_oracle.py: bitwise with the compiled ICON at the hard limit; "
        "tests/atmosphere/test_icon_tkesv_smooth.py: resting neutral air keeps its mean state and loses TKE; without "
        "scalar variances the column budgets of water, heat and momentum equal the surface fluxes."
    ),
}

__param_spec__ = {
    "IconTkesvConfig": {
        "scheme_key": "atm.turb.IconTkesvConfig",
        "excluded": {
            "ctkelog": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "ctkessl": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "ctkedif": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cttdif": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "crtau": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "ftimesmth_var": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cpurio": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cpus1": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cpubu": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "calpha5": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cptrio": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cpts1": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cpts2": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "cptbu": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "ckappa": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "clbuo": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "linfty": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "clc_diag": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "q_crit": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "q_crit_exp": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "a_hshr": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "a_mom": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "d_heat": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "d_mom": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "tkhmin": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "tkmmin": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "tkhmin_strat": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "tkmmin_strat": "ICON default; tiers and bounds are decided at wiring (vote G14)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_physical_constants.f90) ---
_GRAV = constants.g_icon
_RD = constants.R_d_icon
_CPD = constants.c_pd
_TMELT = constants.T_freeze
_P0REF = constants.p0ref_icon
_VTMPC1 = constants.R_v / _RD - 1.0         # vtmpc1 = rvd_m_o
_RVD = _VTMPC1 + 1.0                        # Rvd
_RD_O_CPD = _RD / _CPD
_CPD_O_RD = 1.0 / _RD_O_CPD
_ALVDCP = constants.L_v_icon / _CPD

# --- numerical limits (mo_data_tkesv.f90:347-360, 430) ---
_K_ST = 2                                   # first half level with turbulence (1-based)
_NITER_TKE2 = 3                             # iterations for the equilibrium TKE
_SMALL = 1.0e-25
_TKEMIN = 5.0e-5                            # [m2 s-2]
_TKEMAX = 3.0e3                             # [m2 s-2]
_TTVARMAX = 3.0e3                           # [K2]
_TAU_RI_REF = 3.0e2                         # [s]
# --- limits of the initialisation (mo_turb_tkesv.f90:2793-2798) ---
_TKEMAX_INI = 1.0e2                         # [m2 s-2]
_TTVARMAX_INI = 1.0e2                       # [K2]
_TAUMAX_INI = 1.0e3                         # [s]
_RIMAX_INI, _RIMIN_INI = 0.95, -1.0e2
_GM2LRG_INI = 1.0e10

# --- literals of turb_tkesv: minimum diffusivities (:1874-1895) ---
_XRI_S2_MIN, _XRI_N2_MIN = 1.0e-6, 1.0e-5   # [s-2]
_GZ0_SMOOTH = 0.01                          # [m2 s-2] smoother land uses the first height factor
_KMIN_SMOOTH_FAC = 4.0e-3                   # [m-1]
_KMIN_OFS, _KMIN_FAC = 0.25, 7.5e-3         # [-], [m-1]
_KMIN_XRI_MAX, _KMIN_XRI_MIN = 2.5, 0.01
_STRAT_FAC = 2.0e-4                         # [m-1]
_STRAT_BASE, _STRAT_TROP, _STRAT_INNERTROP = 12500.0, 22500.0, 27500.0      # [m]
_STRAT_X4_FAC, _STRAT_SQRT_MIN = 1.5, 0.25
_ONE_THIRD, _TWO_THIRDS, _FOUR_THIRDS = 1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0
# --- stability-function factors of turb_tkesv (:1915, :1999) ---
_SCLR_UNSTABLE_FAC, _MOM_STABLE_FAC = 2.0, 0.4
# --- TKE source by horizontal shear (:2088-2091) ---
_HSHR_HGT_FAC = 0.5e-3                      # [m-1]
_HSHR_XRI_MAX, _HSHR_XRI_MIN, _HSHR_TKE_FAC = 5.0, 0.01, 0.2
_THIRD_SP = float(np.float32(_ONE_THIRD))   # exponent (1./3.) without a kind (:794, T1)

_exp = jnp.exp   # hooks: the oracle comparison swaps in glibc's functions
_log = jnp.log
_pow = jnp.power


class IconTkesvConfig(NamedTuple):
    """Closure constants (``mo_data_tkesv.f90`` name without ``_ts``) and the run-time variables ICON's
    turbdiff namelist sets; the defaults are ICON's."""

    # --- TKE and (co)variance equations ---
    ctkelog: float = 3.33           # TKE / u*^2 in the logarithmic layer
    ctkessl: float = 2.75           # the same, stable stratification
    ctkedif: float = 0.20           # TKE diffusion
    cttdif: float = 0.10            # (co)variance diffusion
    crtau: float = 2.0 / 9.0        # dissipation time-scale ratio, scalar variance / TKE
    ftimesmth_var: float = 0.90     # time filter: weight of the new TKE and (co)variances
    # --- pressure scrambling: Reynolds stress, scalar flux ---
    cpurio: float = 1.8
    cpus1: float = 4.0 / 5.0
    cpubu: float = 3.0 / 10.0
    calpha5: float = -1.0 / 10.0
    cptrio: float = 5.0
    cpts1: float = 3.0 / 5.0
    cpts2: float = 1.0
    cptbu: float = 1.0 / 3.0
    # --- length scale ---
    ckappa: float = constants.kappa_von_karman
    clbuo: float = 1.0              # buoyancy length scale
    linfty: float = 200.0           # [m] asymptotic length scale
    # --- cloud scheme ---
    clc_diag: float = 0.5           # cloud cover at grid-scale saturation
    q_crit: float = 1.6             # critical normalised saturation deficit
    q_crit_exp: float = -2.0        # below it the exponential tail alone
    # --- horizontal shear (mo_turb_tkesv.f90:791-793, 2083; Mellor-Yamada constants) ---
    a_hshr: float = 2.0
    a_mom: float = 0.92
    d_heat: float = 10.1
    d_mom: float = 16.6
    # --- minimum diffusivities (mo_turbdiff_config.f90:126-129) ---
    tkhmin: float = 0.75            # [m2 s-1] scalars
    tkmmin: float = 0.75            # [m2 s-1] momentum
    tkhmin_strat: float = 0.75      # [m2 s-1] stratosphere, scalars
    tkmmin_strat: float = 4.0       # [m2 s-1] stratosphere, momentum
    # --- saturation coefficients: 1 = DWD (ICON default), 2 = IFS ---
    itype_satpres: int = 1
    # --- RULE 5 smoothing widths; 0 = ICON's hard switch ---
    limiter_rel_width: float = 0.01        # MIN / MAX of two operands: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(x, 0): C1 band width*(size of the terms of x)
    comparison_rel_width: float = 0.01     # tests on the state: C1 step over width*(size of the terms)
    presence_width: float = 1.0e-9         # [kg/kg] cloud water present: C1 step over 1e-25 .. 1e-25 + this


WIDTH_FIELDS = ("limiter_rel_width", "positive_part_rel_width", "comparison_rel_width", "presence_width")
ICON_TKESV_HARD_LIMIT = {k: 0.0 for k in WIDTH_FIELDS}
_CMP = "comparison_rel_width"


def switches(cfg):
    """The RULE 5 switches of ``cfg`` (static widths, validated)."""
    w = {k: getattr(cfg, k) for k in WIDTH_FIELDS}
    for k, v in w.items():
        validate_smoothing_width(f"IconTkesvConfig.{k}", v)
    return Switches(w)


def _size(sw, *terms):
    """What a result is judged against: the root of the sum of squares.  A sum of magnitudes has a kink where one term goes
    through 0, and the kink reaches the result if that happens inside the band.  Scaled by the largest term, whose
    derivative cancels, because the square of a small number is 0 in float32."""
    top = 0.0
    for x in terms:
        top = jnp.maximum(top, jnp.abs(jax.lax.stop_gradient(x)))
    unit = jnp.where(top > 0.0, top, 1.0)
    return unit * sw.sqrt(sum((x / unit) * (x / unit) for x in terms))


def _max(sw, a, b, *more):
    """``MAX(a, b)`` with the limiter width; hard form = gfortran 10.2's (T4).  The band closes where both operands are 0,
    unless a further quantity ``more`` counts in its size."""
    w = sw.w["limiter_rel_width"]
    if w == 0:
        return fmax(a, b)
    return -smooth_min_c1(-a, -b, w * _size(sw, a, b, *more)) if more else sw.max(a, b)


def _min(sw, a, b):
    """``MIN(a, b)`` likewise; where both are 0 the smooth form is ``a``: no cloud water appears in dry air to which vapour
    is added."""
    return fmin(a, b) if sw.w["limiter_rel_width"] == 0 else min_tie_first(sw, a, b)


def _floored(sw, x, scale):
    """``MAX(x, 1e-25)`` of a variance or TKE whose square root is taken too.  Smooth form: 0 for ``x <= 0``,
    ``sqrt_rel(x)**2`` up to ``width * scale``, ``x`` above, so that ``x`` and ``sqrt(x)`` are both C1."""
    w = sw.w["positive_part_rel_width"]
    if w != 0:
        root = sqrt_rel(x, scale, w)
        x = jnp.where(x >= w * scale, x, root * root)
    return _max(sw, _SMALL, x)


class Closure(NamedTuple):
    """Constants derived from :class:`IconTkesvConfig`; ICON names in RULES.md / ``CONSTS`` of
    ``compare_port.py``."""

    c_eps: object
    c_eps_ssl: object
    q_max: object
    ctt: object
    c_u: object
    ct1: object
    ct2: object
    ft: object
    fu: object
    c1: object
    c2: object
    d: object
    h1: object
    c1_lt: object
    c2_lt: object
    cu_lt: object
    cb_lt: object
    cs1_lt: object
    cs2_lt: object
    cl4s2n2_lt: object
    c_tke: object
    c_m: object
    b_m: object
    d_2: object
    d_4: object
    d_5: object
    c1es: object
    c3les: object
    c4les: object
    c5les: object


def closure(cfg):
    """The derived PARAMETERs of ``mo_data_tkesv.f90:213-443`` and ``mo_turb_tkesv.f90:791-799`` in ICON's
    evaluation order, and the saturation coefficients of ``init_satpres_coeffs``."""
    cpurio, ctt = cfg.cpurio, cfg.cptrio
    cpus2 = -6.0 * cfg.calpha5
    cpus3 = _TWO_THIRDS * (2.0 + 7.0 * cfg.calpha5)     # coeff-ok: algebra, mo_data_tkesv.f90:254
    c1_lt = (1.0 - cfg.cpubu) / (cpurio * ctt)
    c2_lt = 2.0 / (3.0 * ctt)
    cu_lt = (_FOUR_THIRDS - cfg.cpus1) / (2.0 * cpurio * ctt)
    cs1_lt = (1.0 - cfg.cpts1) / (2.0 * ctt) + (1.0 - cfg.cpts2) / (2.0 * ctt)
    cs2_lt = (1.0 - cfg.cpts1) / (2.0 * ctt) - (1.0 - cfg.cpts2) / (2.0 * ctt)
    cl4s2n2_lt = (2.0 * ((7.0 * c1_lt / 3.0) + c2_lt) * (cu_lt * ctt + cs1_lt * cs2_lt)     # coeff-ok: algebra
                  + 4.0 * (cu_lt * cs2_lt + c1_lt * c2_lt * ctt * cs1_lt - (4.0 * c1_lt / 3.0) * cu_lt * ctt))
    c_tke = cfg.d_mom ** _THIRD_SP
    c_m = 1.0 - 1.0 / (cfg.a_mom * c_tke) - 6.0 * cfg.a_mom / cfg.d_mom
    d_4 = 6.0 * cfg.a_mom
    sat = icon_graupel_coefficients(IconGraupelConfig(itype_satpres=cfg.itype_satpres))   # raises on an unknown set
    return Closure(
        c_eps=cfg.ctkelog ** -1.5, c_eps_ssl=cfg.ctkessl ** -1.5,
        q_max=cfg.q_crit * (1.0 / cfg.clc_diag - 1.0), ctt=ctt,
        c_u=(_FOUR_THIRDS - cfg.cpus1) / cpurio,
        ct1=(1.0 / ctt) * (1.0 - (cfg.cpts1 + cfg.cpts2) / 2.0),
        ct2=(1.0 / ctt) * (-cfg.cpts1 + cfg.cpts2) / 2.0,
        ft=(1.0 / ctt) * (1.0 - cfg.cptbu), fu=(1.0 / cpurio) * (1.0 - cfg.cpubu),
        c1=(1.0 / cpurio) * (1.0 - (cpus2 + cpus3) / 2.0), c2=(1.0 / cpurio) * (-cpus2 + cpus3) / 2.0,
        d=-2.0 / (3.0 * cpurio) * (1.0 - cpus2), h1=(1.0 / cpurio) * (1.0 - (3.0 / 4.0) * cfg.cpus1),
        c1_lt=c1_lt, c2_lt=c2_lt, cu_lt=cu_lt, cb_lt=(1.0 - cfg.cptbu) / ctt, cs1_lt=cs1_lt, cs2_lt=cs2_lt,
        cl4s2n2_lt=cl4s2n2_lt, c_tke=c_tke, c_m=c_m, b_m=1.0 - c_m, d_2=1.0 / cfg.a_mom, d_4=d_4,
        d_5=3.0 * (cfg.d_heat + d_4),
        c1es=sat["c1es"], c3les=sat["c3les"], c4les=sat["c4les"], c5les=sat["c3les"] * (_TMELT - sat["c4les"]))


def _pressure(exner):
    """Pressure [Pa] from the Exner function."""
    return _P0REF * _exp(_CPD_O_RD * _log(fmax(exner, _SMALL)))


def saturation(cl, temp, pres):
    """Saturation specific humidity over water and its temperature derivative [K-1]
    (``mo_thdyn_functions.f90`` sat_pres_water, spec_humi, dqsatdT)."""
    q_s = icon_aes_specific_humidity(tetens_vapor_pressure(_exp, cl.c1es, cl.c3les, cl.c4les, _TMELT, temp), pres)
    d = temp - cl.c4les
    return q_s, cl.c5les * (1.0 + _VTMPC1 * q_s) * q_s / (d * d)


def _half(x, w):
    """Full levels 1..ke -> half levels 2..ke; ``w`` is the weight of the level above."""
    return x[:, 1:] + (x[:, :-1] - x[:, 1:]) * w


def _with_top(x):
    """Half levels 2..ke -> 1..ke, level 1 a copy of level 2."""
    return jnp.concatenate([x[:, :1], x], axis=1)


class _Column(NamedTuple):
    """Quantities both routines derive from the mean state; ``w`` to ``qsat`` on half levels 2..ke."""

    q_t: object       # full levels
    th: object
    t_l: object
    th_l: object
    w: object
    beta: object      # -g / theta
    grad_u: object    # d/dz, upward positive
    grad_v: object
    grad_th_l: object
    grad_q_t: object
    s2: object
    p_th: object      # Exner * dq_sat/dT
    q_th: object      # 1 + L_v/c_p * dq_sat/dT
    qsat: object


def _column(cl, hhl, rdz_half, epr, u, v, t, qv, qc):
    w = (hhl[:, 1:-1] - hhl[:, 2:]) / (hhl[:, :-2] - hhl[:, 2:])
    q_t = qv + qc
    th = t / epr
    t_l = t - _ALVDCP * qc
    th_l = t_l / epr
    rdz = rdz_half[:, 1:-1]
    grad_u, grad_v, grad_th_l, grad_q_t = ((x[:, :-1] - x[:, 1:]) * rdz for x in (u, v, th_l, q_t))
    epr_h = _half(epr, w)
    qsat, dqsdt = saturation(cl, _half(t_l, w), _pressure(epr_h))
    return _Column(q_t=q_t, th=th, t_l=t_l, th_l=th_l, w=w, beta=-_GRAV / _half(th, w), grad_u=grad_u, grad_v=grad_v,
                   grad_th_l=grad_th_l, grad_q_t=grad_q_t, s2=grad_u * grad_u + grad_v * grad_v,
                   p_th=epr_h * dqsdt, q_th=1.0 + _ALVDCP * dqsdt, qsat=qsat)


def _deficit_variance(p_th, q_th, tt, qq, qt):
    """Variance of the saturation deficit [(kg/kg)2] from the scalar (co)variances (:984), and the size of its terms."""
    return ((qq + p_th * p_th * tt - 2.0 * p_th * qt) / (q_th * q_th),
            (jnp.abs(qq) + p_th * p_th * jnp.abs(tt) + 2.0 * jnp.abs(p_th * qt)) / (q_th * q_th))


def _buoyancy_weights(col, q_t, th, temp, q_l, cover):
    """Weights of theta_l and q_t in the virtual potential temperature (:1137, :1178); arguments on half levels."""
    a_th = (th / temp) * _ALVDCP * (1.0 + (_RVD - 1.0) * q_t - _RVD * q_l) - _RVD * th
    dry_part = 1.0 + (_RVD - 1.0) * q_t - _RVD * q_l - cover * a_th * col.p_th / col.q_th
    wet_part = (_RVD - 1.0) * th + cover * a_th / col.q_th
    return dry_part, wet_part


def _stratification(sw, cl, col, dry_part, wet_part):
    """Minus the squared buoyancy frequency [s-2] (:1196), the size its sign is judged against, and the dissipation
    constant, which depends on that sign (:1226)."""
    heat, water = col.grad_th_l * dry_part, col.grad_q_t * wet_part
    bvf = col.beta * (heat + water)
    size = _size(sw, col.beta * heat, col.beta * water, _XRI_S2_MIN + col.s2)
    return bvf, size, if_(sw.gt(_CMP, -bvf > 0.0, -bvf, size), cl.c_eps_ssl, cl.c_eps)


def _theta_v_variance(sw, tt, qq, qt, dry_part, wet_part):
    """Covariances of theta_l and q_t with the virtual potential temperature and the variance ``pt`` of the latter
    (:1424-1457).  Where ``pt < 1e-25`` ICON sets it to 1e-25 and shrinks both covariances with it, to practically
    nothing.  The smooth form blends all three towards such a triple as ``pt`` falls from ``width * (size of its
    terms)`` to 1e-25; both forms keep ``pt = th_l_th_v * dry_part + q_t_th_v * wet_part``."""
    th_l_th_v = tt * dry_part + qt * wet_part
    q_t_th_v = qt * dry_part + qq * wet_part
    pt = th_l_th_v * dry_part + q_t_th_v * wet_part
    if sw.w[_CMP] != 0:
        keep = sw.gt(_CMP, None, pt - _SMALL, _size(sw, tt * dry_part * dry_part, 2.0 * qt * dry_part * wet_part,
                                                    qq * wet_part * wet_part))
        least = _SMALL / (dry_part * dry_part + wet_part * wet_part)
        return if_(keep, th_l_th_v, least * dry_part), if_(keep, q_t_th_v, least * wet_part), if_(keep, pt, _SMALL)
    low = pt < _SMALL
    pt = jnp.where(low, _SMALL, pt)
    split = jnp.abs(th_l_th_v) > _SMALL
    th_l_safe = jnp.where(split, th_l_th_v, 1.0)
    th_l_low = pt / (dry_part + wet_part * q_t_th_v / th_l_safe)
    return (jnp.where(low, jnp.where(split, th_l_low, 0.0), th_l_th_v),
            jnp.where(low, jnp.where(split, q_t_th_v * th_l_low / th_l_safe, pt / wet_part), q_t_th_v), pt)


def _cleared(sw, cld, q_l, q_t):
    """ICON sets cover and liquid water to 0 where either is below 1e-25 (:5244).  That happens in the exponential tail,
    which vanishes smoothly by itself, and in dry air: the smooth form fades both out with the total water."""
    if sw.w["presence_width"] != 0:
        moist = sw.pres(None, q_t, _SMALL)
        return moist * cld, moist * q_l
    clear = (cld < _SMALL) | (q_l < _SMALL)
    return jnp.where(clear, 0.0, cld), jnp.where(clear, 0.0, q_l)


def sgscld_b95(cfg, cl, svar, rcld, q_t):
    """Statistical cloud scheme (Bechtold et al. 1995): cover and liquid water [kg/kg] from the saturation
    deficit ``svar`` and its standard deviation ``rcld``."""
    sw = switches(cfg)
    q_crit, q_max, q_exp = cfg.q_crit, cl.q_max, cfg.q_crit_exp
    no_sigma = rcld <= _SMALL
    cld_01 = jnp.abs((jnp.copysign(1.0, svar) + 1.0) * 0.5)
    sigma = jnp.where(no_sigma, 1.0, rcld)
    q1 = svar / sigma
    cld_gauss = cfg.clc_diag * (1.0 + q1 / q_crit)
    cld_gauss = _min(sw, 1.0, sw.pos(fmax(0.0, cld_gauss), cld_gauss, cfg.clc_diag * (1.0 + jnp.abs(q1) / q_crit)))
    parabola = sigma * (q1 + q_crit) * (q1 + q_max) / (2.0 * (q_crit + q_max))
    # the pieces join continuously in q1; the smooth form blends neighbours just above each join
    pos, mix = sw.gt(_CMP, q1 > 0.0, q1, jnp.abs(q1) + q_crit), sw.cgt(q1 > q_exp, q1, q_exp)
    cld_exp = _exp(jnp.where(nonzero(not_(pos)), q1, 0.0) - 1.0)     # finite where it is not used
    q_l_exp = cld_exp * sigma
    q_l_gauss = if_(sw.cgt(q1 > -q_crit, q1, -q_crit), parabola, 0.0)
    cld_mix = (-q1 * cld_exp + (q1 - q_exp) * cld_gauss) / (-q_exp)
    q_l_mix = (-q1 * q_l_exp + (q1 - q_exp) * q_l_gauss) / (-q_exp)
    cld = if_(pos, cld_gauss, if_(mix, cld_mix, cld_exp))
    q_l = if_(pos, if_(sw.cgt(q1 >= q_max, q1, q_max), svar, parabola), if_(mix, q_l_mix, q_l_exp))
    cld = jnp.where(no_sigma, cld_01, cld)
    q_l = _min(sw, jnp.where(no_sigma, cld_01 * svar, q_l), q_t)
    return _cleared(sw, cld, q_l, q_t)


def stabfun_tkesv_light(cfg, cl, c_eps_var, tke, length, s2, bvf, pt):
    """Equilibrium TKE ``tke2`` and the stability functions of momentum, scalars and the non-gradient scalar
    flux.  ``bvf`` is minus the squared buoyancy frequency, ``pt`` the scaled virtual temperature variance."""
    sw = switches(cfg)
    ctt, c1, c2, cu, cb, cs1, cs2 = cl.ctt, cl.c1_lt, cl.c2_lt, cl.cu_lt, cl.cb_lt, cl.cs1_lt, cl.cs2_lt
    l2s2 = length * length * s2
    l2n2 = -(length * length) * bvf
    eps2 = c_eps_var * c_eps_var
    n2tau2 = s2tau2 = 0.0
    for _ in range(_NITER_TKE2):
        discr = ((cu * ctt - cs1 * cs2) * (cu * ctt - cs1 * cs2) * l2s2 * l2s2
                 + (_ONE_THIRD * c1 + c2) * (_ONE_THIRD * c1 + c2) * l2n2 * l2n2 - cl.cl4s2n2_lt * l2s2 * l2n2
                 + 4.0 * cb * eps2 * pt * (1.0 + c1 * n2tau2 + (c1 * ctt * cs1) * s2tau2))
        tke2 = (0.5 / eps2) * ((cu * ctt + cs1 * cs2) * l2s2 - ((7.0 / 3.0) * c1 + c2) * l2n2     # coeff-ok: algebra
                               + sw.sqrt(fmax(0.0, discr)))
        tke2 = _max(sw, _TKEMIN, tke2)
        s2tau2, n2tau2 = l2s2 / (eps2 * tke2), l2n2 / (eps2 * tke2)
    tkemax = _max(sw, tke, tke2)
    tkerat = sw.sqrt(_min(sw, 1.0, tke / tke2))
    s2tau2 = l2s2 / (eps2 * tkemax)
    n2tau2 = l2n2 / (eps2 * tkemax)
    t2tau2 = pt / (eps2 * tkemax * tkemax)
    shear = cs1 * cs2 * s2tau2
    strat = 1.0 + c1 * n2tau2
    denom = strat * (1.0 + (4.0 * c1 / 3.0) * n2tau2) - shear
    stab_mom = (cu * ctt * (1.0 + c1 * (_FOUR_THIRDS - (c2 * cs1 / cu)) * n2tau2 - shear
                            + (cb * c1 * cs1 / cu) * t2tau2) / denom)
    stab_sclr_ng = cb / (1.0 - shear)
    stab_sclr = (c2 * strat + (cu * cs2) * s2tau2
                 + stab_sclr_ng * (c1 * shear + (4.0 * c1 / 3.0) * strat) * t2tau2) / denom
    return tke2, tkerat * stab_mom, tkerat * stab_sclr, tkerat * stab_sclr_ng


def coef_tridiag(kst, dt, hhl, coef, field, source, lin_term, rho_fl, rho_hl, low_bc, upp_bc, *, grid, low_bc_type,
                 tvm=None):
    """Matrix of the implicit step ``-a y(m-1) + c y(m) - b y(m+1) = f`` on levels ``kst + 1 .. ke`` (1-based).

    ``grid``: 1 = ``field`` on half levels, 2 = on full levels.  Above the first solved level the value is
    ``upp_bc``.  At the bottom ``low_bc_type`` 'Neumann' prescribes the upward flux ``low_bc``, 'Dirichlet' the
    value ``low_bc`` at the next half level (grid 1) or with the transfer velocity ``tvm`` (grid 2).
    ``hhl``, ``rho_hl`` hold half levels 1..ke+1, ``rho_fl`` full levels 1..ke, ``coef`` half levels 1..ke;
    ``field``, ``source``, ``lin_term`` only the solved levels."""
    ke = hhl.shape[1] - 1
    source, lin_term = (jnp.broadcast_to(x, field.shape) for x in (source, lin_term))
    h_up, h, h_dn = hhl[:, kst - 1:ke - 1], hhl[:, kst:ke], hhl[:, kst + 1:]
    if grid == 1:
        dz_2, dz_back, dz_for = (h_up - h_dn) * 0.5, h_up - h, h - h_dn
        rho = rho_hl[:, kst:ke]
        dr_pp, dr_qq = rho_fl[:, kst - 1:ke - 1] / rho, rho_fl[:, kst:] / rho
        k_up, k_dn = coef[:, kst - 1:ke - 1], coef[:, kst:ke]
    elif grid == 2:
        dz_2, dz_back = h - h_dn, (h_up - h_dn) * 0.5
        dz_for = (h - jnp.concatenate([h_dn[:, 1:], h_dn[:, -1:]], axis=1)) * 0.5
        rho = rho_fl[:, kst:]
        dr_pp, dr_qq = rho_hl[:, kst:ke] / rho, rho_hl[:, kst + 1:] / rho
        k_up = coef[:, kst:ke]
        k_dn = jnp.concatenate([k_up[:, 1:], jnp.zeros_like(k_up[:, :1])], axis=1)    # ke+1: unset in ICON, unused
    else:
        raise ValueError(f"coef_tridiag: grid must be 1 or 2, got {grid!r}")
    pp = dr_pp * (dt / (dz_back * dz_2)) * k_up
    qq = dr_qq * (dt / (dz_for * dz_2)) * k_dn
    c = 1.0 + (pp + qq - lin_term * dt)
    f = field + source * dt
    f = f.at[:, 0].set(f[:, 0] + upp_bc * pp[:, 0])
    if low_bc_type == "Neumann":
        c = c.at[:, -1].set(1.0 + (pp[:, -1] - lin_term[:, -1] * dt))
        f = f.at[:, -1].set(f[:, -1] + dr_qq[:, -1] * low_bc * dt / dz_2[:, -1])
    elif low_bc_type != "Dirichlet":
        raise ValueError(f"coef_tridiag: low_bc_type must be 'Neumann' or 'Dirichlet', got {low_bc_type!r}")
    elif grid == 1:
        f = f.at[:, -1].set(f[:, -1] + low_bc * qq[:, -1])
    else:
        c = c.at[:, -1].set(1.0 - dt * lin_term[:, -1] + pp[:, -1] + dr_qq[:, -1] * dt * tvm / dz_2[:, -1])
        f = f.at[:, -1].set(f[:, -1] + dr_qq[:, -1] * dt * tvm * low_bc / dz_2[:, -1])
    return pp.at[:, 0].set(0.0), qq.at[:, -1].set(0.0), c, f


def tridiag(a, b, c, f):
    """Solve ``-a y(m-1) + c y(m) - b y(m+1) = f`` in ICON's operation order."""
    return thomas_solve(-a, c, -b, f, operation_order="icon_tkesv")


def pstab2_5(cl, x, y):
    """Numerator of the level-2.5 scalar stability function (used by the initialisation)."""
    return -2.0 * (cl.fu * x + 2.0 * cl.c2 * y * cl.c1 * cl.ctt - cl.ct2 * y * cl.ctt * cl.h1 - cl.ctt
                   + cl.ctt * cl.c2 * cl.d * y)


def qstab2_5(cl, x, y):
    """Denominator of the level-2.5 scalar stability function."""
    ctt, ct1, ct2, ft, fu, c1, c2, d = cl.ctt, cl.ct1, cl.ct2, cl.ft, cl.fu, cl.c1, cl.c2, cl.d
    return (-7.0 * ctt * fu * x     # coeff-ok: algebra
            - 3.0 * ft * x * ctt * ctt + 3.0 * ctt * ctt - 3.0 * ct2 * y * ct1 * ctt * ctt
            - 3.0 * c2 * ctt * ctt * c1 * y - 3.0 * c2 * ctt * ctt * d * y + 3.0 * fu * x * x * ft * ctt
            + 4.0 * fu * fu * x * x - 4.0 * c1 * ct2 * y * fu * x * ctt + 2.0 * c2 * ct2 * y * fu * x * ctt
            + 3.0 * c2 * ctt * ctt * c1 * y * ft * x + 3.0 * c2 * ctt * ctt * c1 * y * ct2 * y * ct1
            + 4.0 * c2 * ctt * c1 * y * fu * x + 3.0 * c2 * ctt * ctt * d * y * ft * x
            + 3.0 * c2 * ctt * ctt * d * y * y * ct2 * ct1 + 4.0 * c2 * ctt * d * y * fu * x
            - 3.0 * c2 * y * c1 * ctt * ctt + 3.0 * c2 * y * c1 * ctt * ctt * ft * x
            + 3.0 * c2 * y * y * c1 * ctt * ctt * ct2 * ct1 + 4.0 * c2 * y * c1 * ctt * fu * x)


def minimum_diffusivities(cfg, hhl, gz0, l_pat, tkred_sfc, tkred_sfc_h, trop_mask, innertrop_mask, xri):
    """Lower limits of the diffusivities of momentum and scalars on half levels 2..ke (:1868-1911).  Same logic as
    ``icon_turb_diffusion.tkv_minimum`` in another operation order and without its molecular floor (T13)."""
    sw = switches(cfg)
    z, dz = hhl[:, 1:-1], hhl[:, 1:-1] - hhl[:, -1:]
    red_m, red_h = tkred_sfc[:, None], (tkred_sfc_h * tkred_sfc)[:, None]
    smooth = and_(sw.cgt(gz0 < _GZ0_SMOOTH, _GZ0_SMOOTH, gz0), l_pat > 0.0)[:, None]
    ramp = _KMIN_OFS + _KMIN_FAC * dz
    fakt = if_(smooth, _min(sw, 1.0, red_m * _KMIN_SMOOTH_FAC * dz), _min(sw, 1.0, red_m * ramp))
    fakt2 = if_(smooth, _min(sw, 1.0, red_h * _KMIN_SMOOTH_FAC * dz), _min(sw, 1.0, red_h * ramp))
    val1 = cfg.tkmmin * _min(sw, _KMIN_XRI_MAX, _max(sw, _KMIN_XRI_MIN, fakt * xri))
    val2 = cfg.tkhmin * _min(sw, _KMIN_XRI_MAX, _max(sw, _KMIN_XRI_MIN, fakt2 * xri))
    if cfg.tkhmin_strat > 0.0 or cfg.tkmmin_strat > 0.0:
        fakt = fmin(1.0, _STRAT_FAC * fmax(0.0, z - _STRAT_BASE))
        x4 = 1.0 - _ONE_THIRD * trop_mask[:, None] * fmin(1.0, _STRAT_FAC * fmax(0.0, _STRAT_TROP - z))
        x4i = 1.0 - _TWO_THIRDS * innertrop_mask[:, None] * fmin(1.0, _STRAT_FAC * fmax(0.0, _STRAT_INNERTROP - z))
        fakt = fakt * _min(sw, x4 * _STRAT_X4_FAC, _max(sw, _STRAT_SQRT_MIN, jnp.sqrt(xri)))
        val1 = _max(sw, val1, cfg.tkmmin_strat * fmin(x4, x4i) * fakt)
        val2 = _max(sw, val2, cfg.tkhmin_strat * x4 * fakt)
    return val1, val2


class TkesvOutput(NamedTuple):
    """Results of :func:`turb_tkesv` (shapes in the module docstring)."""

    tkvm: object        # [m2 s-1] diffusivity of momentum
    tkvh: object        # [m2 s-1] diffusivity of scalars
    rcld: object        # [kg/kg] standard deviation of total water minus saturation (:1083)
    u_tens: object      # [m s-2]
    v_tens: object
    t_tens: object      # [K s-1]
    qv_tens: object     # [s-1]
    qc_tens: object
    tke_tens: object    # [m2 s-3]
    tke_new: object     # [m2 s-2]
    tt_new: object      # [K2]
    qq_new: object      # [-]
    qt_new: object      # [K]
    edr: object         # [m2 s-3] eddy dissipation rate
    tket_hshr: object   # [m2 s-3] TKE source by horizontal shear
    tet_flux: object    # [m2 s-3] TKE source by buoyancy, limited from below
    vap_flux: object    # [m2 s-3] TKE source by vertical shear
    liq_flux: object    # [m2 s-3] divergence of the TKE diffusion flux


def turb_tkesv(cfg, *, kstart_moist, ltmpcor, dt, hhl, rdz_half, rdz_full, ps, rho, epr, gz0, t_g, qv_s, shfl_s, qvfl_s,
               umfl_s, vmfl_s, lbc_tt, lbc_tq, lbc_qt, lbc_qq, u, v, t, qv, qc, tke, tt, qq, qt, tvm, hdef2, hdiv,
               l_hori, dp0, trop_mask, innertrop_mask, l_pat, tkred_sfc, tkred_sfc_h, ut_sso, vt_sso):
    """One time step ``dt`` [s] of the scheme (:343-2694); argument names, units and signs are ICON's.

    ``kstart_moist`` (static): first level, 1-based from the top, with cloud water.  ``ltmpcor`` (static): heat the
    air by the dissipation of TKE.  ``epr`` is the Exner function, ``tvm`` [m s-1] the transfer velocity of
    momentum."""
    ke = t.shape[1]
    k_cld = max(kstart_moist, _K_ST)
    if k_cld >= ke:
        raise ValueError(f"turb_tkesv: kstart_moist = {kstart_moist} must be below ke = {ke} (ICON's qc solve "
                         "then reads an element it never set)")
    cl, sw = closure(cfg), switches(cfg)
    akt, l_inf = cfg.ckappa, cfg.linfty
    col = _column(cl, hhl, rdz_half, epr, u, v, t, qv, qc)
    w, beta, s2 = col.w, col.beta, col.s2
    zero = jnp.zeros_like(t[:, :1])
    dz = hhl[:, 1:-1] - hhl[:, -1:]                              # height of half levels 2..ke
    moist = jnp.arange(_K_ST, ke + 2) >= k_cld                   # half levels 2..ke+1

    # --- surface values and the saturation deficit (:904-1013) ---
    p_full = _pressure(epr)
    q_s, dqsdt = saturation(cl, col.t_l, p_full)
    svar = (col.q_t - q_s) / (1.0 + _ALVDCP * dqsdt)
    exner_s = _exp(_RD_O_CPD * _log(ps / _P0REF))
    rho_s = ps / (_RD * (t_g * (1.0 + _VTMPC1 * qv_s)))
    dqsdt_s = saturation(cl, t_g, ps)[1]
    p_th, q_th = (jnp.concatenate([x, y[:, None]], axis=1) for x, y in (
        (col.p_th, exner_s * dqsdt_s), (col.q_th, 1.0 + _ALVDCP * dqsdt_s)))
    rho_hl = jnp.concatenate([rho[:, :1], _half(rho, w), rho_s[:, None]], axis=1)
    ss = _floored(sw, *_deficit_variance(p_th, q_th, tt[:, 1:], qq[:, 1:], qt[:, 1:]))
    rcld = jnp.concatenate([zero, jnp.where(moist, jnp.sqrt(ss) * q_th, 0.0)], axis=1)

    # --- subgrid clouds and the squared buoyancy frequency (:1027-1228); cloud-free above k_cld ---
    cld, q_l = (jnp.concatenate([zero, jnp.where(moist[:-1], x, 0.0)], axis=1) for x in sgscld_b95(
        cfg, cl, svar[:, 1:], jnp.sqrt(0.5 * (ss[:, :-1] + ss[:, 1:])), col.q_t[:, 1:]))
    temp_sgs = col.t_l + _ALVDCP * q_l
    q_t_h = _half(col.q_t, w)
    q1 = (q_t_h - col.qsat) / col.q_th / jnp.sqrt(ss[:, :-1])
    f_ng = if_(sw.cgt(q1 > cfg.q_crit_exp, q1, cfg.q_crit_exp),
               1.0 + (1.0 - cfg.q_crit_exp) * q1 / cfg.q_crit_exp, 2.0 - q1)
    f_ng = if_(sw.gt(_CMP, q1 < 0.0, -q1, jnp.abs(q1) + cfg.q_crit), f_ng, 1.0)     # non-Gaussian buoyancy flux
    cover = _min(sw, 1.0, f_ng * _half(cld, w))
    dry_part, wet_part = _buoyancy_weights(col, q_t_h, _half(temp_sgs / epr, w), _half(temp_sgs, w), _half(q_l, w),
                                           cover)
    bvf, bvf_size, c_eps_var = _stratification(sw, cl, col, dry_part, wet_part)     # bvf = -N^2

    # --- length and time scales (:1276-1399) ---
    z_akt = akt * dz + akt * gz0[:, None] / _GRAV
    tke_h = tke[:, 1:-1]
    sqrt_tke = sw.sqrt(tke_h)
    buo_freq = sw.sqrt_pos(jnp.sqrt(fmax(0.0, -bvf)), -bvf, bvf_size)
    # stable_div: the denominator is 1e-23 m2 s-1 at TKE = 0 in neutral air
    scale = stable_div(l_inf * z_akt, fmax(_SMALL, sqrt_tke) * (l_inf + z_akt) + l_inf * z_akt * buo_freq / cfg.clbuo)
    length = scale * sqrt_tke
    tau = scale / c_eps_var
    tau = jnp.where(tau < _SMALL, _TAU_RI_REF, tau)
    tau_e = tau * tke_h
    tau_e_s = gz0 * sw.sqrt(tke[:, -1]) / (_GRAV * c_eps_var[:, -1])

    # --- covariances with virtual potential temperature, stability functions (:1422-1860) ---
    th_l_th_v, q_t_th_v, pt = _theta_v_variance(sw, tt[:, 1:-1], qq[:, 1:-1], qt[:, 1:-1], dry_part, wet_part)
    pt = length * length * beta * beta * pt
    _, stab_mom, stab_sclr, stab_sclr_ng = stabfun_tkesv_light(cfg, cl, c_eps_var, tke_h, length, s2, bvf, pt)
    ri = -bvf / fmax(s2, _SMALL)                                 # Richardson number; only its sign is used
    stab_sclr = if_(sw.gt(_CMP, ri < 0.0, bvf, bvf_size), _SCLR_UNSTABLE_FAC * stab_sclr, stab_sclr)
    stab_mom = if_(sw.gt(_CMP, ri > 0.0, -bvf, bvf_size), _MOM_STABLE_FAC * stab_mom, stab_mom)

    # --- diffusivities and turbulent fluxes, upward positive (:1868-2026) ---
    xri = _exp(_TWO_THIRDS * _log(_max(sw, _XRI_S2_MIN, s2) / _max(sw, _XRI_N2_MIN, -bvf)))
    val1, val2 = minimum_diffusivities(cfg, hhl, gz0, l_pat, tkred_sfc, tkred_sfc_h, trop_mask, innertrop_mask, xri)
    buo_factor = -stab_sclr_ng * tau * beta
    diff_sclr = _max(sw, tau_e * stab_sclr, val2)
    w_th_l = -diff_sclr * col.grad_th_l + buo_factor * th_l_th_v
    w_q_t = -diff_sclr * col.grad_q_t + buo_factor * q_t_th_v
    w_th_v = w_th_l * dry_part + w_q_t * wet_part
    tkvm = _max(sw, val1, tau_e * stab_mom)
    u_w, v_w = -tkvm * col.grad_u, -tkvm * col.grad_v
    qc_h = _half(qc, w)
    cloudy = as_weight(sw.pres(~(qc_h < _SMALL), qc_h, _SMALL), qc_h.dtype)
    buo_t = buo_factor * th_l_th_v                               # non-gradient fluxes; zero at the surface
    buo_qv = buo_factor * (q_t_th_v * (col.q_th - cloudy) + cloudy * col.p_th * th_l_th_v) / col.q_th
    buo_qc = cloudy * buo_factor * (q_t_th_v - col.p_th * th_l_th_v) / col.q_th
    div_t, div_qv, div_qc = ((x - jnp.concatenate([x[:, 1:], zero], axis=1)) / (hhl[:, 1:-1] - hhl[:, 2:])
                             for x in (buo_t, buo_qv, buo_qc))
    tau_e_mid = 0.5 * (tau_e + jnp.concatenate([tau_e[:, 1:], tau_e_s[:, None]], axis=1))
    diff_tke, diff_sv = _with_top(cfg.ctkedif * tau_e_mid), _with_top(cfg.cttdif * tau_e_mid)

    # --- TKE sources: shear and buoyancy, subgrid orography, horizontal shear (:2051-2102) ---
    shear_prod = -u_w * col.grad_u - v_w * col.grad_v
    buoy_prod = -beta * w_th_v
    source = shear_prod - beta * w_th_v
    work_u, work_v = ut_sso * u, vt_sso * v
    work = work_u + work_v
    dp_up, dp_dn = dp0[:, :-1], dp0[:, 1:]
    drag = (-work[:, 1:] * dp_up + -work[:, :-1] * dp_dn) / (dp_up + dp_dn)
    # judged against its four terms, the dissipation and the production by the smallest shear, which keep the band open where
    # the drag vanishes with its terms
    source = source + sw.pos(fmax(drag, 0.0), drag, _size(
        sw, *(x / (dp_up + dp_dn) for y in (work_u, work_v) for x in (y[:, 1:] * dp_up, y[:, :-1] * dp_dn)), tke_h / tau,
        _XRI_S2_MIN * tkvm))
    sm_0 = (cl.b_m - cl.d_4 / cfg.d_mom) / cl.d_2
    fakt = 1.0 / ((2.0 * sm_0) * (2.0 * sm_0))
    lay = cfg.a_hshr * akt * 0.5 * l_hori[:, None]
    x4i = fmin(1.0, _HSHR_HGT_FAC * dz)
    x4 = 3.0 * (x4i * x4i) - 2.0 * (x4i * x4i * x4i)
    hor_scale = (lay * _min(sw, _HSHR_XRI_MAX, _max(sw, _HSHR_XRI_MIN, x4 * xri))
                 / _max(sw, 1.0, _HSHR_TKE_FAC * tke_h))
    wert = fakt * hdiv[:, 1:-1]
    shv = hor_scale * (sw.sqrt(wert * wert + hdef2[:, 1:-1]) - wert)
    tket_hshr = shv * shv * shv / hor_scale
    source = source + tket_hshr + hdef2[:, 1:-1] * tkvm

    # --- TKE and (co)variance equations (:2105-2387) ---
    low_tke = _max(sw, tke[:, -1],
                   _pow(c_eps_var[:, -1], -_TWO_THIRDS) * sw.sqrt(umfl_s * umfl_s + vmfl_s * vmfl_s) / rho_s)
    y = tridiag(*coef_tridiag(1, dt, hhl, diff_tke, tke_h, source, -1.0 / tau, rho, rho_hl, low_tke, _TKEMIN,
                              grid=1, low_bc_type="Dirichlet"))
    tke_new = _floored(sw, y, _size(sw, tke_h, dt * source))
    tau_e_new = length * jnp.sqrt(tke_new) / c_eps_var
    tkvm = _with_top(_max(sw, val1, tau_e_new * stab_mom))
    tkvh = _with_top(_max(sw, val2, tau_e_new * stab_sclr))

    def variance(field, src, low_bc, upp_bc):
        return tridiag(*coef_tridiag(1, dt, hhl, diff_sv, field[:, 1:-1], src, -1.0 / (cfg.crtau * tau), rho, rho_hl,
                                     low_bc, upp_bc, grid=1, low_bc_type="Neumann"))

    tt_src, qq_src = -2.0 * w_th_l * col.grad_th_l, -2.0 * w_q_t * col.grad_q_t
    tt_new = variance(tt, tt_src, -lbc_tt / (_CPD * rho_s), _SMALL)
    qt_new = variance(qt, -w_th_l * col.grad_q_t - w_q_t * col.grad_th_l,
                      -lbc_tq / rho_s - lbc_qt / (_CPD * rho_s * rho_s), 0.0)
    qq_new = variance(qq, qq_src, -lbc_qq / (rho_s * rho_s), _SMALL)

    # --- mean fields (:2187-2459) ---
    def scalar(kst, field, src, low_bc, upp_bc):
        return tridiag(*coef_tridiag(kst, dt, hhl, tkvh, field[:, kst:], src, 0.0, rho, rho_hl, low_bc, upp_bc,
                                     grid=2, low_bc_type="Neumann"))

    def wind(field):
        return tridiag(*coef_tridiag(1, dt, hhl, tkvm, field[:, 1:], 0.0, 0.0, rho, rho_hl, 0.0, field[:, 0],
                                     grid=2, low_bc_type="Dirichlet", tvm=tvm))

    kc = k_cld - 1                                               # first cloudy full level, 0-based
    th_l_new = scalar(1, col.th_l, -div_t, -shfl_s / (_CPD * rho_s * exner_s), col.th_l[:, 0])
    qv_new = scalar(1, qv, -div_qv, -qvfl_s / rho_s, col.q_t[:, 0])
    qc_new = scalar(kc, qc, -div_qc[:, kc - 1:], 0.0, qc[:, kc - 1])
    u_new, v_new = wind(u), wind(v)

    # --- limits, dissipation heating, condensation (:2476-2586) ---
    # size of a positive part of a solve: old value and one time step of its source
    tt_new = _min(sw, _TTVARMAX, _floored(sw, tt_new, _size(sw, tt[:, 1:-1], dt * tt_src)))
    qq_new = _floored(sw, qq_new, _size(sw, qq[:, 1:-1], dt * qq_src))
    tke_s = tke[:, -1:]
    if ltmpcor:
        heat = (tke_new[:, :-1] + tke_new[:, 1:]) * dt / ((tau[:, :-1] + tau[:, 1:]) * _CPD)
        heat_s = 0.5 * (tke_new[:, -1:] + tke_s) * dt / (tau[:, -1:] * _CPD)
        heat = jnp.concatenate([heat, heat_s], axis=1)
    tke_new = _min(sw, _TKEMAX, _max(sw, tke_new, _TKEMIN))
    qv_new = clip_q(sw, fmax(0.0, qv_new), qv_new, _size(sw, qv[:, 1:], dt * div_qv, qv_new))
    q_t_new = qv_new[:, kc - 1:] + clip_q(sw, fmax(qc_new, 0.0), qc_new,
                                          _size(sw, qc[:, kc:], dt * div_qc[:, kc - 1:], qc_new))
    t_l_new = th_l_new[:, kc - 1:] * epr[:, kc:]
    q_s, dqsdt = saturation(cl, t_l_new, p_full[:, kc:])
    excess, size = ((q_t_new + x) / (1.0 + _ALVDCP * dqsdt) for x in (-q_s, q_s))
    qc_new = _min(sw, sw.pos(fmax(0.0, excess), excess, size), q_t_new)
    qv_new = jnp.concatenate([qv_new[:, :kc - 1], q_t_new - qc_new], axis=1)
    qc_all = jnp.concatenate([qc[:, 1:kc], qc_new], axis=1)      # full levels 2..ke
    t_new = th_l_new * epr[:, 1:] + _ALVDCP * qc_all
    if ltmpcor:
        t_new = t_new + heat

    def tendency(new, old):                                      # zero at the top level
        return jnp.concatenate([zero, (new - old[:, 1:]) / dt], axis=1)

    # --- diagnostics (:2622-2635) ---
    tet_flux = _max(sw, buoy_prod, shear_prod * (1.0 / (1.0 + (cfg.d_mom - cl.d_4) / cl.d_5) - 1.0),
                    _XRI_S2_MIN * tkvm[:, 1:])                    # both are 0 in calm neutral air
    up, dn = _with_top(tke_new[:, :-1]), jnp.concatenate([tke_new[:, 1:], tke_new[:, -1:]], axis=1)
    rdz_up = _with_top(rdz_full[:, 1:-1])
    k_dn = jnp.concatenate([diff_tke[:, 2:], diff_tke[:, -1:]], axis=1)
    liq_flux = ((diff_tke[:, 1:] * (up - tke_new) * rdz_up - k_dn * (tke_new - dn) * rdz_full[:, 1:])
                * rdz_half[:, 1:-1])

    def filtered(new, old, surface):                             # time filter (:2677-2688)
        new = jnp.concatenate([_with_top(new), surface], axis=1)
        return cfg.ftimesmth_var * new + (1.0 - cfg.ftimesmth_var) * old

    edr = _with_top(tke_new / tau)
    tke_new = filtered(tke_new, tke, tke_s)
    return TkesvOutput(
        tkvm=tkvm, tkvh=tkvh, rcld=rcld, u_tens=tendency(u_new, u), v_tens=tendency(v_new, v),
        t_tens=tendency(t_new, t), qv_tens=tendency(qv_new, qv),
        qc_tens=tendency(qc_all, qc),
        tke_tens=(tke_new - tke) / dt, tke_new=tke_new, tt_new=filtered(tt_new, tt, tt_new[:, -1:]),
        qq_new=filtered(qq_new, qq, qq_new[:, -1:]), qt_new=filtered(qt_new, qt, qt_new[:, -1:]), edr=edr,
        tket_hshr=tket_hshr, tet_flux=_with_top(tet_flux), vap_flux=_with_top(shear_prod), liq_flux=_with_top(liq_flux))


class TkesvInit(NamedTuple):
    """Results of :func:`init_turb_tkesv`; units as :class:`TkesvOutput`."""

    tke: object
    tt: object
    qt: object
    qq: object
    rcld: object
    tkvm: object
    tkvh: object


def init_turb_tkesv(cfg, *, gz0, hhl, rdz_half, epr, u, v, t, qv, qc, tke_sfc):
    """Initial TKE, (co)variances and diffusivities from the equilibrium level-2.5 closure (:2716-3406).
    ``tke_sfc`` [m2 s-2] is the TKE at the surface half level, which ICON's caller sets."""
    cl, sw = closure(cfg), switches(cfg)
    ctt, ct1, ct2, ft, fu, c1, c2, d, h1 = cl.ctt, cl.ct1, cl.ct2, cl.ft, cl.fu, cl.c1, cl.c2, cl.d, cl.h1
    col = _column(cl, hhl, rdz_half, epr, u, v, t, qv, qc)
    w, s2 = col.w, col.s2
    cover = fmin(1.0, _half(as_weight(sw.pres(qc > _SMALL, qc, _SMALL), qc.dtype), w))
    dry_part, wet_part = _buoyancy_weights(col, _half(col.q_t, w), _half(col.th, w), _half(t, w), _half(qc, w), cover)
    bvf, _, c_eps_var = _stratification(sw, cl, col, dry_part, wet_part)
    z_akt = cfg.ckappa * (hhl[:, 1:-1] - hhl[:, -1:]) + cfg.ckappa * gz0[:, None] / _GRAV
    length = z_akt * cfg.linfty / (z_akt + cfg.linfty)

    # --- TKE from the Richardson number (:3114-3154): free convection, equilibrium closure, no turbulence ---
    s2_pos = _max(sw, s2, _SMALL)
    ri = -bvf / s2_pos
    free = sw.gt(_CMP, ri < _RIMIN_INI, bvf + _RIMIN_INI * s2_pos, jnp.abs(bvf) - _RIMIN_INI * s2_pos)
    equil = sw.gt(_CMP, ~(ri > _RIMAX_INI), bvf + _RIMAX_INI * s2_pos, jnp.abs(bvf) + _RIMAX_INI * s2_pos)
    used = nonzero(equil) & nonzero(not_(free))                  # the closure has a pole at Ri = 0.955
    # s2_pos = 1e-25 in calm air: the derivative of a plain quotient squares it, which is 0 in float32
    ri = stable_div(jnp.where(used, -bvf, 0.0), jnp.where(used, s2_pos, 1.0))
    a1, k1, k2 = 2.0 * h1 * ctt * ctt, 2.0 * ctt, 3.0 * ctt * ctt
    gh2 = ((-7.0 * fu - 3.0 * ft * ctt - 2.0     # coeff-ok: algebra
            + jnp.sqrt((fu + 2.0) * (fu + 2.0) + 3.0 * ft * ctt * (2.0 * fu + 3.0 * ft * ctt + 4.0)))
           / (2.0 * fu * (4.0 * fu + 3.0 * ft * ctt + 2.0)))
    b1 = (-2.0 * h1 * ctt * ctt * ct1 * ct2
          + 2.0 * _TWO_THIRDS * ctt * fu * ri * (2.0 * h1 + c2 - 2.0 * c1 - 1.5 * ct1))     # coeff-ok: algebra
    b4 = 2.0 * h1 * ctt * ctt * ft * ri
    l1 = 2.0 * (fu * ri + ct2 * h1 * ctt - c2 * ctt * (2.0 * c1 + d))
    l2 = ctt * (7.0 * fu * ri     # coeff-ok: algebra
                + 3.0 * ft * ctt * ri - 3.0 * ct1 * ct2 * ctt - 3.0 * c2 * ctt * (2.0 * c1 + d))
    m2 = (3.0 * fu * ft * ctt * ri * ri + 4.0 * fu * fu * ri * ri - 2.0 * ct2 * fu * ctt * ri * (c2 - 2.0 * c1)
          - c2 * ctt * (2.0 * c1 + d) * (3.0 * ft * ctt * ri - 3.0 * ct1 * ct2 * ctt + 4.0 * fu * ri))
    den = m2 + l1 * ri - b1 - b4
    num, root = a1 - l2 - k1 * ri, jnp.sqrt((l2 + k1 * ri - a1) * (l2 + k1 * ri - a1) - 4.0 * k2 * den)
    if sw.diff:      # ICON's root without its 0/0 at Ri = 0.00925, near which float32 loses digits
        above = num > 0.0
        gm2 = jnp.where(above, 2.0 * k2 / jnp.where(above, num + root, 1.0), (num - root) / jnp.where(above, 1.0, 2.0 * den))
    else:
        gm2 = (num - root) / (2.0 * den)
    tke, tke_large = (length * length * s2 / fmax(x * c_eps_var * c_eps_var, _SMALL) for x in (gm2, _GM2LRG_INI))
    tke = if_(free, length * length * (-bvf) / (gh2 * c_eps_var * c_eps_var), if_(equil, tke, tke_large))
    tke = _max(sw, _TKEMIN, tke)

    # --- diffusivities and (co)variances in production-dissipation balance (:3176-3235) ---
    tau = length / (fmax(jnp.sqrt(tke), _SMALL) * c_eps_var)
    tau = _min(sw, _TAUMAX_INI, jnp.where(tau < _SMALL, _TAU_RI_REF, tau))
    tau_e = length * jnp.sqrt(tke) / c_eps_var
    n2tau2, s2tau2 = tau * tau * bvf, tau * tau * s2
    diff_sclr = tau_e * (pstab2_5(cl, n2tau2, s2tau2) / qstab2_5(cl, n2tau2, s2tau2))
    w_th_l, w_q_t = -diff_sclr * col.grad_th_l, -diff_sclr * col.grad_q_t
    lin_term = -1.0 / (cfg.crtau * tau)
    tt = -(-2.0 * w_th_l * col.grad_th_l) / lin_term
    qq = -(-2.0 * w_q_t * col.grad_q_t) / lin_term
    qt = -(-w_th_l * col.grad_q_t - w_q_t * col.grad_th_l) / lin_term
    tke = _min(sw, _TKEMAX_INI, fmax(tke, _TKEMIN))
    tt = _min(sw, _TTVARMAX_INI, _max(sw, tt, _SMALL))
    qq = _max(sw, _SMALL, qq)

    def smoothed(x, surface):                                    # 1-2-1 filter of half levels 2..ke (:3277-3319)
        x = jnp.concatenate([_with_top(x), surface], axis=1)
        return jnp.concatenate([x[:, :1], 0.25 * x[:, :-2] + 0.5 * x[:, 1:-1] + 0.25 * x[:, 2:], x[:, -1:]], axis=1)

    tke = smoothed(tke, tke_sfc[:, None])
    tt, qt, qq = (smoothed(x, x[:, -1:]) for x in (tt, qt, qq))
    var, var_size = _deficit_variance(col.p_th, col.q_th, tt[:, 1:-1], qq[:, 1:-1], qt[:, 1:-1])
    rcld = _max(sw, _SMALL, sw.sqrt_pos(jnp.sqrt(fmax(0.0, var)), var, var_size))
    rcld = jnp.concatenate([jnp.full_like(rcld[:, :1], _SMALL), rcld, rcld[:, -1:]], axis=1)
    return TkesvInit(tke=tke, tt=tt, qt=qt, qq=qq, rcld=rcld, tkvm=_with_top(cl.c_u * tau_e), tkvh=_with_top(diff_sclr))
