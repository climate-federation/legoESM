"""ICON 2026.10 mean sea level pressure (``src/atm_phy_nwp/mo_nh_diagnose_pmsl.f90``).

Three column kernels that reduce the surface pressure to sea level, one per ICON routine:

* :func:`icon_pmsl_gme` -- ``diagnose_pmsl_gme`` (:69), ICON's default ``itype_pres_msl = 1``:
  Trenberth, Berry and Buja (1993) from the lowest full level, 6.5 K/km;
* :func:`icon_pmsl_ifs` -- ``diagnose_pmsl_ifs`` (:199), ``itype_pres_msl`` 3 (IFS ``ppmer``),
  4 (IFS_CORR) and 5 (DWD): from a temperature interpolated to a start height above ground;
* :func:`icon_pmsl_sai` -- ``diagnose_pmsl`` (:332), ``itype_pres_msl = 2``: three analytical
  hydrostatic integrations through ``zpbl1`` and ``zpbl2`` above the lowest full level.

Heights are positive upward.  Level index 0 is the model top and level indices are 0-based
(ICON: 1-based).  ICON's caller smooths the result horizontally afterwards
(``mo_pp_tasks.f90:1210``); that grid operator is not part of these kernels.  The level indices
and weights are inputs (ICON: ``prepare_extrap``, ``prepare_extrap_ifspp``).

KNOWN DIFFERENCES from ICON at the default widths (RULE 5; ``config._replace(**ICON_PMSL_HARD_LIMIT)``
is ICON bit for bit).  Outside the bands the default is ICON too.  Largest gaps on the banked columns
(tests/atmosphere/icon_pmsl_smooth_gaps.json; surface pressure near 950 hPa):

* ``temperature_width_K`` = 0.1: each temperature limit (255, 290.5, 255.65, 290.65, 298.15 K) is a C1
  ramp over the 0.1 K beyond it.  GME 0.51 Pa under 800 m of terrain and 4.3 Pa under 4627 m; IFS
  methods 4 and 5 0.51 Pa at 800 m and 7.4 Pa at 6500 m; SAI 1.2 Pa at 2000 m.  Inside a band the
  sea-level temperature can exceed 290.5 K by up to 0.026 K and the 298.15 K cap by up to 0.015 K.
* Method 3 only: where the surface is colder than 255 K and the terrain is above about 5500 m, ICON's
  sea-level temperature JUMPS when the cap starts to act.  The ramp replaces the jump (2.2 kPa under
  6500 m of terrain), so inside the band the gap is a large part of it: 1.7 kPa at 0.3 of the width.
* The GME test |T_msl - T_sfc| < 1e-6 K, which makes the column isothermal, is dropped when
  ``temperature_width_K`` > 0 (the quotient it guards is smooth): 8.5e-6 Pa.
* ``limiter_rel_width`` = 0.01: the SAI lapse-rate clamps -8 and -5 K/km are C1 MAX / MIN: 0.12 Pa.
* ``comparison_rel_width`` = 0.01: the choice between the constant-gradient and the mean-temperature
  formula at 1e-4 K/m blends the two exponents: 1.0e-3 Pa.

Not smoothed, because they depend on heights only: the GME terrain test, the IFS smallest height
difference and terrain sign, every SAI test on the extrapolation distance.

Oracle, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_pmsl/RULES.md``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, and_, fmax_gf10, fmin_gf10, if_
from legoesm.core.smooth import max_rel, min_rel, positive_part_rel, validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": "ICON mean sea level pressure: GME, IFS (3, 4, 5) and stepwise analytical reductions",
    "inputs": {
        "pres": "Pa (lowest full level)", "pres_sfc": "Pa", "temp": "K", "tempv": "K (virtual)",
        "z_sfc": "m (surface height above sea level)", "z": "m (lowest full level above sea level)",
        "kextrap": "1 (0-based level index)", "wfac_extrap": "1", "zextrap": "m above ground",
        "kpbl1": "1 (0-based level index)", "wfacpbl1": "1",
        "kpbl2": "1 (0-based level index)", "wfacpbl2": "1",
    },
    "outputs": {"pmsl": "Pa"},
    "sign_convention": (
        "heights positive upward; pmsl > pres_sfc for terrain above sea level; "
        "dtdz_standardatm = -6.5e-3 K/m is dT/dz, the GME lapse rate +6.5e-3 K/m is -dT/dz"
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public mo_nh_diagnose_pmsl.f90; Trenberth, Berry and Buja (1993), "
        "Vertical Interpolation and Truncation of Model-coordinate Data"
    ),
    "idealized_test": (
        "terrain at sea level returns the surface pressure (method 3: within 2e-8 of it, as in ICON); "
        "a constant-lapse column is the analytic reduction"
    ),
}

# --- temperature limits of the GME and IFS methods [K] (mo_nh_diagnose_pmsl.f90:29-30) ---
_T_LOW = 255.0
_T_HIGH = 290.5
# --- GME (:90, :158-159) ---
_GME_LAPSE = 6.5e-3          # zlapse [K/m]
_GME_DT_MIN = 1.0e-6         # below this |T_msl - T_sfc| [K] the column is isothermal
_GME_Z_MIN = 1.0e-4          # [m]
_THIRD = 1.0 / 3.0
# --- IFS (:300): smallest height difference the gradient is formed with [m] ---
_IFS_Z_MIN = 1.0e-4
# --- log formula / mean-temperature formula (:242, :375) [K/m] ---
_DTDZ_THRESH = 1.0e-4
# --- SAI limits (:410-411, :442-447) ---
_SAI_DTDZ_MIN = -8.0e-3      # [K/m]
_SAI_DTDZ_MAX = -5.0e-3      # [K/m]
_SAI_T_LOW = 255.65          # [K]
_SAI_T_HIGH = 290.65         # [K]
_SAI_T_CAP = 298.15          # [K]
_SAI_T_FLOOR = 248.15        # [K]
# --- itype_pres_msl of the IFS family (mo_impl_constants.f90:524-527) ---
ICON_PMSL_IFS = 3
ICON_PMSL_IFS_CORR = 4
ICON_PMSL_DWD = 5

_G = constants.g_icon
_RD = constants.R_d_icon
_DTDZ_STD = constants.dtdz_standardatm_icon
_ZRG = 1.0 / _G

_exp = jnp.exp   # hooks: the oracle comparison swaps in glibc exp / log
_log = jnp.log


class IconPmslConfig(NamedTuple):
    """Static settings: the heights are read by :func:`icon_pmsl_sai` only, the widths by all."""
    # --- stepwise integration (mo_initicon_nml.f90:276-277, mo_pp_tasks.f90:1088-1089) ---
    zpbl1_m: float = 500.0
    zpbl2_m: float = 1000.0
    z_target_m: float = 0.0
    extrapol_dist_m: float = -500.0
    # --- RULE 5 smoothing widths, 0 = ICON's hard switch ---
    temperature_width_K: float = 0.1      # temperature limits: C1 step over this many K
    limiter_rel_width: float = 0.01       # SAI lapse-rate clamps: C1 band width*(|a|+|b|)
    comparison_rel_width: float = 0.01    # |gradient| > 1e-4 K/m: C1 step over width*(|a|+|b|)


PMSL_WIDTH_FIELDS = ("temperature_width_K", "limiter_rel_width", "comparison_rel_width")
ICON_PMSL_HARD_LIMIT = dict.fromkeys(PMSL_WIDTH_FIELDS, 0.0)   # cfg._replace(**this): ICON, bitwise

__param_spec__ = {
    "IconPmslConfig": {
        "scheme_key": "atm.diag.IconPmslConfig",
        "excluded": {
            "zpbl1_m": "diagnostic convention: ICON namelist height, not a closure",
            "zpbl2_m": "diagnostic convention: ICON namelist height, not a closure",
            "z_target_m": "diagnostic convention: 0 m is sea level",
            "extrapol_dist_m": "diagnostic convention: fixed in ICON's caller",
            "temperature_width_K": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
        },
        "params": {},
    },
}


def _validate(cfg: IconPmslConfig) -> None:
    """ICON has no check: with equal heights or a zero reach it can divide by zero (vote B7)."""
    if not (cfg.zpbl1_m > 0.0 and cfg.zpbl2_m > cfg.zpbl1_m and cfg.extrapol_dist_m < 0.0):
        raise ValueError(f"need 0 < zpbl1_m < zpbl2_m and extrapol_dist_m < 0, got {cfg}")


def _switches(cfg: IconPmslConfig) -> Switches:
    widths = {k: getattr(cfg, k) for k in PMSL_WIDTH_FIELDS}
    for k, v in widths.items():
        validate_smoothing_width(f"IconPmslConfig.{k}", v)
    return Switches(widths)


def _interpolate(field, k, weight):
    """``w f(k) + (1 - w) f(k+1)`` on the trailing level axis, ``k`` 0-based."""
    k = jnp.asarray(k)[..., None]
    upper, lower = (jnp.take_along_axis(field, k + i, axis=-1)[..., 0] for i in (0, 1))
    return weight * upper + (1.0 - weight) * lower


def _integrate(sw, pres, t_from, t_to, dtdz, dz):
    """Hydrostatic pressure after the height step ``dz`` from ``t_from`` to ``t_to``:
    constant gradient ``dtdz`` where it exceeds 1e-4 K/m, else the mean temperature."""
    apart = jnp.abs(dtdz) > _DTDZ_THRESH
    steep = sw.cgt(apart, jnp.abs(dtdz), _DTDZ_THRESH)
    by_gradient = -_G / (_RD * jnp.where(apart, dtdz, 1.0)) * _log(t_to / t_from)
    by_mean = -(_G * dz) / (_RD * 0.5 * (t_from + t_to))
    return pres * _exp(if_(steep, by_gradient, by_mean))


def icon_pmsl_gme(pres, pres_sfc, temp, z_sfc, config: IconPmslConfig = IconPmslConfig()):
    """GME method.  ``pres`` and ``temp`` are the lowest full level; all inputs broadcast."""
    sw = _switches(config)
    geop_sfc = z_sfc * _G
    t_sfc = (1.0 + _GME_LAPSE * _RD * _ZRG * (pres_sfc / pres - 1.0)) * temp
    t_sfc = if_(sw.tgt(t_sfc < _T_LOW, _T_LOW - t_sfc), 0.5 * (_T_LOW + t_sfc), t_sfc)
    t_msl = t_sfc + _GME_LAPSE * _ZRG * geop_sfc
    over = sw.tgt(t_msl > _T_HIGH, t_msl - _T_HIGH)
    warm = sw.tgt(t_sfc > _T_HIGH, t_sfc - _T_HIGH)
    halved = 0.5 * (_T_HIGH + t_sfc)
    t_msl = if_(over, if_(warm, halved, _T_HIGH), t_msl)
    t_sfc = if_(and_(over, warm), halved, t_sfc)
    dt = t_msl - t_sfc
    elevated = jnp.abs(_ZRG * geop_sfc) > _GME_Z_MIN
    alpha = jnp.where(elevated, _RD * dt / jnp.where(elevated, geop_sfc, 1.0), _RD * _GME_LAPSE * _ZRG)
    if config.temperature_width_K == 0.0:          # smooth form: the quotient needs no test (vote C3)
        alpha = jnp.where(jnp.abs(dt) < _GME_DT_MIN, 0.0, alpha)
    x = geop_sfc / (_RD * t_sfc)
    y = x * alpha
    return pres_sfc * _exp(x * (1.0 - y * (0.5 - _THIRD * y)))


def icon_pmsl_ifs(pres_sfc, temp, z_sfc, kextrap, wfac_extrap, zextrap, method: int,
                  config: IconPmslConfig = IconPmslConfig()):
    """IFS family.  ``temp`` is ``(..., nlev)``; ``kextrap`` is the 0-based level just above the
    height ``zextrap`` above ground, ``wfac_extrap`` its weight.  ``method`` is ICON's
    ``itype_pres_msl``: 3, 4 or 5 (4 and 5 are the same kernel with other coefficients)."""
    if method not in (ICON_PMSL_IFS, ICON_PMSL_IFS_CORR, ICON_PMSL_DWD):
        raise ValueError(f"icon_pmsl_ifs: method must be 3 (IFS), 4 (IFS_CORR) or 5 (DWD), got {method!r}")
    sw = _switches(config)
    t_raw = _interpolate(temp, kextrap, wfac_extrap) - _DTDZ_STD * zextrap
    t_sfc = if_(sw.tgt(t_raw < _T_LOW, _T_LOW - t_raw), 0.5 * (t_raw + _T_LOW),
                if_(sw.tgt(~(t_raw < _T_HIGH), t_raw - _T_HIGH), 0.5 * (t_raw + _T_HIGH), t_raw))
    t_msl = t_sfc - _DTDZ_STD * z_sfc
    # method 3 takes the unlimited temperature where no cap acts (:294-296)
    uncapped = t_raw - _DTDZ_STD * z_sfc if method == ICON_PMSL_IFS else t_msl
    # t_msl > t_sfc is terrain above sea level (static): t_msl = t_sfc + 6.5e-3 z_sfc (vote C5)
    t_msl = if_(sw.tgt(t_sfc >= _T_HIGH, t_sfc - _T_HIGH), jnp.where(t_msl > t_sfc, t_sfc, uncapped),
                if_(sw.tgt(t_msl > _T_HIGH, t_msl - _T_HIGH), _T_HIGH, uncapped))
    dtdz = (t_sfc - t_msl) / jnp.copysign(fmax_gf10(jnp.abs(z_sfc), _IFS_Z_MIN), z_sfc)
    return _integrate(sw, pres_sfc, t_sfc, t_msl, dtdz, -z_sfc)


def icon_pmsl_sai(pres, tempv, z, kpbl1, wfacpbl1, kpbl2, wfacpbl2, config: IconPmslConfig = IconPmslConfig()):
    """Stepwise analytical integration.  ``pres`` and ``z`` are the lowest full level, ``tempv``
    is ``(..., nlev)``; ``kpbl1/2`` are the 0-based levels just above ``zpbl1/2`` over ``z``."""
    _validate(config)
    sw, t_width, clamp_width = _switches(config), config.temperature_width_K, config.limiter_rel_width
    zpbl1, reach = config.zpbl1_m, config.extrapol_dist_m
    t_low = tempv[..., -1]
    t_1 = _interpolate(tempv, kpbl1, wfacpbl1)
    t_2 = _interpolate(tempv, kpbl2, wfacpbl2)
    grad = (t_2 - t_1) / (config.zpbl2_m - zpbl1)
    if clamp_width == 0.0:
        grad = fmin_gf10(_SAI_DTDZ_MAX, fmax_gf10(_SAI_DTDZ_MIN, grad))
    else:
        grad = min_rel(_SAI_DTDZ_MAX, max_rel(_SAI_DTDZ_MIN, grad, clamp_width), clamp_width)
    zdiff = config.z_target_m - z                  # negative above the target height
    dist = jnp.abs(zdiff)

    # surface inversion, faded out between zpbl1 and 3 zpbl1 of extrapolation distance
    inversion = t_1 - grad * zpbl1 - t_low
    inversion = jnp.where(dist > 3.0 * zpbl1, 0.0, jnp.where(
        dist > zpbl1, inversion * (1.0 - (dist - zpbl1) / (2.0 * zpbl1)), inversion))

    # temperature zpbl1 above the target: own gradient up to ``reach``, standard atmosphere beyond
    near = zdiff > reach
    t_far = t_1 + reach * grad + (zdiff - reach) * _DTDZ_STD
    capped = 0.5 * (t_far + _SAI_T_HIGH)
    capped = (fmin_gf10(_SAI_T_CAP, capped) if t_width == 0.0
              else capped - positive_part_rel(capped - _SAI_T_CAP, 1.0, t_width))
    capped = fmax_gf10(_SAI_T_FLOOR, capped)       # never acts: capped > 290.65 K where its arm has weight
    t_far = if_(sw.tgt(t_far < _SAI_T_LOW, _SAI_T_LOW - t_far), 0.5 * (t_far + _SAI_T_LOW),
                if_(sw.tgt(t_far > _SAI_T_HIGH, t_far - _SAI_T_HIGH), capped, t_far))
    t_out1 = jnp.where(near, t_1 + zdiff * grad, t_far)
    grad_out = jnp.where(near, grad, (t_far - t_1) / jnp.where(near, 1.0, zdiff))
    t_out = t_out1 - grad_out * zpbl1 - inversion

    p = _integrate(sw, pres, t_low, t_1, (t_1 - t_low) / zpbl1, zpbl1)
    p = _integrate(sw, p, t_1, t_out1, grad_out, zdiff)
    return _integrate(sw, p, t_out1, t_out, (t_out1 - t_out) / zpbl1, -zpbl1)
