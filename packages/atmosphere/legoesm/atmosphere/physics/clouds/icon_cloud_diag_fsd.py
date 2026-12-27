"""ICON NWP statistical cloud diagnosis and cloud-condensate variability (FSD).

ORACLE.  ICON release-2026.10-public (7de853356c), two independent kernels:

* ``atm_phy_schemes/mo_cloud_diag.f90::cloud_diag`` -> :func:`icon_cloud_diag`:
  stratiform cloud cover and grid-mean liquid water per cell, from a Gaussian
  distribution of the saturation deficit whose standard deviation ``rcld`` comes from
  the turbulence scheme (``itype_wcld = 2``, what ICON passes for ``inwp_cldcover = 4``)
  or from relative humidity (``itype_wcld = 1``, no ICON caller);
* ``atm_phy_schemes/mo_fsd.f90::calculate_fsd_mod`` -> :func:`icon_fsd`: fractional
  standard deviation of in-cloud condensate for the radiation scheme
  (``lcalculate_fsd``, default off in ICON).

Saturation: ``mo_thdyn_functions`` ``sat_pres_water`` / ``spec_humi`` are the repo's
:func:`tetens_vapor_pressure` / :func:`icon_aes_specific_humidity` (same arithmetic) with
the ``init_satpres_coeffs`` sets of :func:`icon_cloud_cover_constants`; ``dqsatdT`` is
here because the AES twin is fixed to coefficient set 1 and squares with ``pow``.

HARD FORM = the Fortran arithmetic in its order (rules N1-N11, F1-F9 of
``.physics-validator/icon_oracle/nwp_cloud_diag_fsd/RULES.md``): MIN/MAX with gfortran
10.2's operand order per call site, integer powers as products, EXP and real ``**``
through the ``_exp`` / ``_pow`` hooks the oracle test swaps for glibc's, every constant
that divides read from the traced ``consts``.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  A branch on traced state is a C1 form whose width
is a config field (:mod:`legoesm.atmosphere.physics.microphysics.icon_switches`).  Three kinds stay
exact: ``MAX(0, ratio)`` and a bool ``stratocumulus`` flag (reasons below), and the ``where`` around
the two condensate divisors, which only replaces quotients that are then multiplied by 0.
:data:`ICON_CLOUD_DIAG_HARD_LIMIT` / :data:`ICON_FSD_HARD_LIMIT` (all widths 0) recover
ICON bitwise on the banked calls, with the oracle compare's libm hooks and XLA flags; with
JAX's own ``exp`` / ``power`` within 5e-14 of each array's largest value (measured on CPU).

KNOWN DIFFERENCES (default vs ICON).  Sizes are the largest relative gap per column on the
synthetic banked calls, stored with the tests (``icon_cloud_diag_fsd_smooth_gaps.json``;
gap = max |soft - hard| / max |hard| of the array); not measured on real ICON input.

* ``cloud_diag`` without sub-grid spread: ICON switches cover from 0 to 1 at saturation where
  ``rcld <= 0``; the default gives every cell a spread of at least ``comparison_rel_width``
  (1 %) of the saturation humidity, so cover ramps over ``|qt - qs| < 0.016 |qs|`` at the default
  tuning (``-0.01 q_crit`` to ``0.01 q_crit (1/clc_diag - 1)`` in units of ``|qs|``; the 1 % limiter
  bands below round both ends, for instance cover 0.9975 at the upper one).  Gap up to 0.75 (a cell
  one ulp below saturation); it also widens cells whose ``rcld`` is positive but smaller than that.
* The other comparisons are one-sided steps over 1 % bands: RH-branch liquid water at
  ``dq = 0`` (ICON jumps by a factor ``1 + clc_diag``; gap 0.016), the ends of the partial liquid-water
  formula, ``cc_tot > 0.95`` and ``> 0.001`` in the FSD (gap 0.15).
* Condensate thresholds of the FSD (``> zcldlim``): a step over ``presence_width`` =
  1e-9 kg/kg above 1e-8.  Gap up to 0.85, only in cells inside that band.
* Detrainment ratio ``(qx_conv/qsum)**0.4``: ICON's slope is infinite at zero detrainment; below
  a ratio of 0.01 the default is a parabola with a finite slope at 0.  Gap up to 0.041.
* MIN / MAX limits are C1 over 1 % bands.  Gap up to 2.5e-3.
* Also exact at the default: ``MAX(0, ratio)`` of the detrainment ratio, because no non-negative input
  selects its 0; and a bool ``stratocumulus`` flag, an input (a weight in [0, 1] blends linearly).
* A floor of 1e-31 kg/kg (float32; 1e-292 in double) keeps the divisors of ``cloud_diag`` from
  underflowing.  It moves the cover by more than 0.01 below about 90 K in float32 (42 K in double) and
  by more than 0.1 below about 89 K (42 K), highest of 1000 and 1 hPa; colder values mean nothing.
  They and their derivatives stay finite down to the pole of ICON's saturation formula, 35.86 K
  (32.19 K for ``itype_satpres = 2``) in ``t - (L/c_p) qc``.  Below the pole the vapour pressure
  overflows (everywhere in float32, within about 6 K in double) and both forms give non-finite results.

ICON itself returns negative liquid water in the RH branch just above saturation (cover below
``zclc1``) and, for ``clc_diag > 0.5``, in the Gaussian branch; the port does the same.  At
``clc_diag <= 0.5`` the smooth Gaussian form is non-negative like ICON's (tested).

Conventions: arrays ``[ncol, nlev]``, level 0 = model top.  ICON's block index ranges are
not arguments: every cell passed in is computed.  :func:`icon_fsd` keeps ``k_start``
(0-based), which changes the column sum and the final clip.  Inputs must be finite and
condensates non-negative.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig, icon_cloud_cover_constants
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_specific_humidity
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, Switches, fmax_gf10, fmin_gf10, if_, is_bool, tetens_vapor_pressure)
from legoesm.core.smooth import stable_div, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON NWP (release-2026.10) statistical cloud diagnosis cloud_diag (Gaussian saturation "
        "deficit or relative humidity) and the Ahlgrimm-Forbes fractional standard deviation of "
        "cloud condensate calculate_fsd_mod."
    ),
    "inputs": {
        "t": "K", "pp/p0/ps": "Pa", "rcld": "kg/kg (std of saturation deficit)",
        "qv/qc/qi/qv_tot/qc_tot/qi_tot/qx_conv": "kg/kg (specific)", "deltaz": "m",
        "cc_tot": "1 (cloud cover)", "stratocumulus": "bool or weight in [0, 1]",
    },
    "outputs": {"clc": "1 (cloud cover)", "clwc": "kg/kg (grid-mean liquid water)", "fsd": "1 (std / mean)"},
    "sign_convention": "Level 0 = model top. Diagnostics only: no tendency or flux is returned.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_cloud_diag.f90, mo_fsd.f90; "
        "Ahlgrimm and Forbes 2016 (10.1002/qj.2783), 2017 (10.1002/qj.3178)"
    ),
    "idealized_test": (
        "tests/atmosphere/clouds/unit/test_icon_cloud_diag_fsd.py: bitwise vs the compiled oracle "
        "(gfortran 10.2 -O0) on the banked fixtures at the hard limit; "
        "test_icon_cloud_diag_fsd_smooth.py: RULE 5 stored gaps and check_grads per switch."
    ),
}

__param_spec__ = {
    "IconCloudDiagConfig": {
        "scheme_key": "atm.clouds.IconCloudDiagConfig",
        "excluded": {
            "clc_diag": "ICON namelist tuning; tiers/bounds pending until a driver reaches this module",
            "q_crit": "ICON namelist tuning; tiers/bounds pending until a driver reaches this module",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
    "IconFsdConfig": {
        "scheme_key": "atm.clouds.IconFsdConfig",
        "excluded": {
            "fsd_background": "ICON namelist tuning; tiers/bounds pending until a driver reaches this module",
            "fsd_gridlen": "ICON namelist tuning; tiers/bounds pending until a driver reaches this module",
            "zcldlim": "ICON PARAMETER (mo_atm_phy_nwp_config) cloud presence threshold, not a tunable",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

# --- cloud_diag PARAMETERs (mo_cloud_diag.f90:130-132) ---
_ZSIG_MAX = 1.0e-3                   # max. standard deviation of the saturation deficit [kg/kg]
_ZCLWFAK = 0.005                     # in-cloud water as a fraction of saturation humidity
_ZUC = 0.95                          # critical relative humidity constant

# --- calculate_fsd_mod PARAMETERs and literals (mo_fsd.f90) ---
_ZR12 = 1.3                          # 1D-to-2D variability enhancement (Hill et al. 2015)
_ZU1, _ZU2, _ZU3, _ZU4 = 0.446585, 0.308061, 0.395736, -0.744527   # background ice FSD
_G_PER_KG, _KM_PER_M = 1000.0, 0.001
_QTOT_MAX_GKG, _QTOT_MIN_GKG = 30.0, 0.00001        # total-water clamps [g/kg]
_PHI1 = (0.2, 0.01, 0.0027, 0.00008)                # a1 polynomial in total water (:190)
_PHI2_OFF, _PHI3_FAC, _PHI3_EXP = 0.2, 0.123, 0.55
_CC_LIQ_MIN = 0.1                    # lower cut of cloud cover in the liquid FSD
_AUTO_POW, _AUTO_POW2 = 1.5, -0.17   # Boutle et al. enhancement factor (:198)
_THIRD = 1.0 / 3.0
_FRAC_OVERCAST = 0.17                # liquid FSD factor without cloud edges
_CC_OVERCAST, _CC_CLEAR = 0.95, 0.001
_DZ_MIN_KM, _DZ_MAX_KM = 0.001, 0.5
_DZ_REF_KM, _QTOT_REF_GKG = 0.24, 10.0
_DZ_POW, _QTOT_POW = 0.11, 0.03
_ICE_FAC = 1.5                       # partial cover (:229) and detrainment (:227, :231)
_DETR_POW = 0.4                      # detrainment-ratio exponent (:152)
_FSD_MIN, _FSD_MAX = 0.1, 3.575      # ecRad look-up-table range (:256)

_exp = jnp.exp   # hooks: the oracle test swaps in glibc exp / pow (XLA's are not glibc's)
_pow = jnp.power


class IconCloudDiagConfig(NamedTuple):
    """``cloud_diag`` settings; defaults = what ICON's interface passes
    (mo_nwp_cldcov_interface.f90:393, mo_turbdiff_config.f90:244-245)."""
    itype_wcld: int = 2                 # 1: relative humidity, 2: Gaussian saturation deficit
    itype_satpres: int = 1              # init_satpres_coeffs (1 = DWD, 2 = IFS)
    clc_diag: float = 0.5               # cloud cover at saturation [1]
    q_crit: float = 1.6                 # critical normalised super-saturation [1]
    # --- RULE 5 widths (icon_switches family; 0 = ICON's hard form) ---
    limiter_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    comparison_rel_width: float = 0.01


class IconFsdConfig(NamedTuple):
    """``calculate_fsd_mod`` settings; defaults = ICON's (mo_radiation_nml.f90:319-320,
    mo_atm_phy_nwp_config.f90:256; ice FSD on = deep convection scheme active)."""
    lcalculate_ice_fsd: bool = True
    fsd_background: float = 1.0         # [1]
    fsd_gridlen: float = 80.0           # assumed grid spacing [km]
    zcldlim: float = 1.0e-8             # cloud condensate threshold [kg/kg]
    # --- RULE 5 widths (icon_switches family; 0 = ICON's hard form) ---
    presence_width: float = 1.0e-9      # [kg/kg]
    limiter_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    comparison_rel_width: float = 0.01


ICON_CLOUD_DIAG_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS if k in IconCloudDiagConfig._fields}
ICON_FSD_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS if k in IconFsdConfig._fields}


class CloudDiagOutput(NamedTuple):
    clc: jax.Array                      # stratiform cloud cover [1]
    clwc: jax.Array                     # grid-mean cloud liquid water [kg/kg]


def _switches(cfg) -> Switches:
    """The RULE 5 widths of ``cfg``, validated."""
    w = {k: getattr(cfg, k) for k in SWITCH_WIDTH_FIELDS if k in cfg._fields}
    for k, v in w.items():
        validate_smoothing_width(f"{type(cfg).__name__}.{k}", v)
    return Switches(w)


def _min(sw, a, b):
    """MIN; ``a`` is the operand gfortran 10.2 returns when the test holds (RULES.md N11)."""
    return fmin_gf10(a, b) if sw.w["limiter_rel_width"] == 0 else sw.min(a, b)


def _max(sw, a, b):
    """MAX; operand order as :func:`_min`."""
    return fmax_gf10(a, b) if sw.w["limiter_rel_width"] == 0 else sw.max(a, b)


def _pos(sw, x):
    """``MAX(0, x)`` of a cover-like ``x`` (scale 1)."""
    return sw.pos(fmax_gf10(0.0, x), x, 1.0)


def _validate_cloud_diag(cfg: IconCloudDiagConfig) -> None:
    if cfg.itype_wcld not in (1, 2):
        raise ValueError(f"IconCloudDiagConfig.itype_wcld must be 1 or 2, got {cfg.itype_wcld!r}")
    # ICON divides by clc_diag and q_crit (Gaussian branch) and by 1 - clc_diag (RH branch, where it must
    # not be 1 in float32 either); above 1 the Gaussian branch returns negative liquid water below saturation
    if not 0.0 < cfg.clc_diag <= 1.0 or (cfg.itype_wcld == 1 and np.float32(cfg.clc_diag) == 1.0):
        raise ValueError(f"IconCloudDiagConfig.clc_diag must be in (0, 1] (below 1 for itype_wcld 1), "
                         f"got {cfg.clc_diag!r}")
    if not cfg.q_crit > 0.0:
        raise ValueError(f"IconCloudDiagConfig.q_crit must be positive, got {cfg.q_crit!r}")


def icon_cloud_diag_constants(cfg: IconCloudDiagConfig) -> dict:
    """The constants :func:`icon_cloud_diag` reads; pass them TRACED (a jit argument) so
    XLA cannot fold a division by a literal.  An unknown ``itype_satpres`` raises."""
    _validate_cloud_diag(cfg)
    c = icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=cfg.itype_satpres))
    return dict({k: c[k] for k in ("c1es", "c3les", "c4les", "c5les", "tmelt", "uc1", "ucl", "uc2")},
                alvdcp=constants.L_v_icon / constants.c_pd,
                vtmpc1=constants.R_v / constants.R_d_icon - 1.0,
                clc_diag=float(cfg.clc_diag), q_crit=float(cfg.q_crit))


def icon_fsd_constants(cfg: IconFsdConfig) -> dict:
    """The constants :func:`icon_fsd` reads; traced, as :func:`icon_cloud_diag_constants`."""
    if not cfg.fsd_gridlen > 0.0:
        raise ValueError(f"IconFsdConfig.fsd_gridlen must be positive, got {cfg.fsd_gridlen!r}")
    if not cfg.zcldlim >= 0.0:                      # below 0 a cell without condensate gives 0/0
        raise ValueError(f"IconFsdConfig.zcldlim must not be negative, got {cfg.zcldlim!r}")
    return dict(fsd_background=float(cfg.fsd_background), fsd_gridlen=float(cfg.fsd_gridlen),
                zcldlim=float(cfg.zcldlim), dz_ref=_DZ_REF_KM, qtot_ref=_QTOT_REF_GKG)


def _dqsatdT(c, qs, t):
    """``mo_thdyn_functions::dqsatdT`` [1/K] (:218)."""
    d = t - c["c4les"]
    return c["c5les"] * (1.0 + c["vtmpc1"] * qs) * qs / (d * d)


def icon_cloud_diag(t, qv, qc, pp, p0, rcld, ps, consts, cfg: IconCloudDiagConfig) -> CloudDiagOutput:
    """``mo_cloud_diag::cloud_diag``.

    ``t`` [K], ``qv`` / ``qc`` [kg/kg], ``pp + p0`` = full pressure [Pa] (ICON passes
    ``p0 = 0``), ``rcld`` [kg/kg] standard deviation of the saturation deficit (the first
    ``nlev`` levels are read, as ICON does with its half-level array), ``ps`` [ncol] [Pa]
    (RH branch only).  ``consts``: :func:`icon_cloud_diag_constants` of ``cfg``, traced."""
    _validate_cloud_diag(cfg)
    sw = _switches(cfg)
    c = consts
    clc_diag, q_crit = c["clc_diag"], c["q_crit"]
    qt = qc + qv
    pres = p0 + pp
    tl = t - c["alvdcp"] * qc
    qs = icon_aes_specific_humidity(
        tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], tl), pres)
    dq = qt - qs
    # default form only: added to divisors; qs underflows in float32 below 80 K, and XLA turns (a / b) / qs
    # into a / (b * qs), hence the margin 1 / eps above the smallest normal number
    floor = jnp.finfo(qs.dtype).tiny / jnp.finfo(qs.dtype).eps
    gam = 1.0 / (1.0 + c["alvdcp"] * _dqsatdT(c, qs, tl))

    if cfg.itype_wcld == 1:
        zsigma = pres / ps[:, None]
        uc = _ZUC - c["uc1"] * zsigma * (1.0 - zsigma) * (1.0 + c["uc2"] * (zsigma - 0.5))
        rh = stable_div(qt, qs + floor if sw.diff else qs)
        x = _pos(sw, _min(sw, 1.0, clc_diag * ((rh - uc) / (c["ucl"] - uc))))
        clc = x * x
        ql = qs * _ZCLWFAK
        r = (1.0 - uc) / (c["ucl"] - uc)
        zclc1 = clc_diag * (r * r)
        ql = if_(sw.cgt(dq > 0.0, qt, qs), ql + (gam * dq - ql) * (clc - zclc1) / (1.0 - zclc1), ql)
        return CloudDiagOutput(clc, clc * ql)

    zq_max = q_crit * (1.0 / clc_diag - 1.0)
    sig = _min(sw, _ZSIG_MAX, rcld[:, :t.shape[1]])
    grid_scale = sig <= 0.0
    if cfg.comparison_rel_width > 0:
        # minimum spread instead of ICON's grid-scale arm, the limit of this arm for sig -> 0; abs: qs is
        # negative where the vapour pressure exceeds p / o_m_rdv (270 K at 80 Pa; ICON does not call it there)
        sig = _max(sw, sig, cfg.comparison_rel_width * jnp.abs(qs) + floor)
    else:
        sig = jnp.where(grid_scale, 1.0, sig)      # these cells take the grid-scale arm below
    q = stable_div(dq, sig)                        # x / y; its derivative never forms sig**-2
    clc = _min(sw, 1.0, _pos(sw, clc_diag * (1.0 + q / q_crit)))
    partial = gam * sig * (q + q_crit) * (q + zq_max) / (2.0 * (q_crit + zq_max))
    # band scales without |q|: its cusp at q = 0 lies inside the upper band when zq_max is near 0
    above = sw.le("comparison_rel_width", q >= zq_max, zq_max - q, q_crit + zq_max)
    ql = if_(sw.gt("comparison_rel_width", ~(q <= -q_crit), q + q_crit, 2.0 * q_crit),
             if_(above, gam * dq, partial), 0.0)
    if cfg.comparison_rel_width > 0:
        return CloudDiagOutput(clc, ql)
    clc_g = jnp.abs((jnp.copysign(1.0, dq) + 1.0) * 0.5)
    return CloudDiagOutput(if_(grid_scale, clc_g, clc), if_(grid_scale, clc_g * gam * dq, ql))


def _column_sum(qc, qi):
    """``qsum_col``: top down, ``(s + qc) + qi`` per level (mo_fsd.f90:136)."""
    return jax.lax.scan(lambda s, x: (s + x[0] + x[1], None), jnp.zeros(qc.shape[0], qc.dtype), (qc.T, qi.T))[0]


def _detrainment_power(sw, r):
    """``r**0.4`` (:152), ``r >= 0``.  Its slope is infinite at ``r = 0`` (no detrainment), so
    at a non-zero ``positive_part_rel_width`` ``w`` it is ``w**0.4 (1.6 t - 0.6 t**2)``,
    ``t = r/w``, below ``w``: value and slope match at ``w``, the slope at 0 is finite."""
    w = sw.w["positive_part_rel_width"]
    if w == 0:
        return _pow(r, _DETR_POW)
    t = r / w
    bridge = w ** _DETR_POW * t * ((2.0 - _DETR_POW) - (1.0 - _DETR_POW) * t)
    return jnp.where(r < w, bridge, _pow(jnp.where(r < w, w, r), _DETR_POW))


def icon_fsd(deltaz, qv, qi, cc_tot, qv_tot, qc_tot, qi_tot, qx_conv, stratocumulus, consts,
             cfg: IconFsdConfig, *, k_start: int = 0):
    """``mo_fsd::calculate_fsd_mod``: fractional standard deviation of in-cloud condensate [1].

    ``deltaz`` [m]; prognostic ``qv`` / ``qi``, diagnosed ``qv_tot`` / ``qc_tot`` / ``qi_tot``
    and convective condensate ``qx_conv`` [kg/kg]; ``cc_tot`` [1]; ``stratocumulus`` [ncol] bool, or
    a weight in [0, 1] (what ``icon_cldcov_koe`` returns at its smooth default); like any other
    argument, a float64 weight makes a float32 result float64.
    Levels above ``k_start`` (0-based) return the unclipped background; that is every level if
    ``k_start`` is not below ``nlev``, as the Fortran's empty loops do."""
    if k_start < 0:
        raise ValueError(f"icon_fsd: k_start is a 0-based level index, got {k_start!r}")
    sw = _switches(cfg)
    c = consts
    bg, gridlen, zcldlim = c["fsd_background"], c["fsd_gridlen"], c["zcldlim"]
    qcond = qi_tot + qc_tot
    cloudy = sw.pres(qcond > zcldlim, qcond, zcldlim)
    qcond_ok = jnp.where(qcond > zcldlim, qcond, 1.0)      # every quotient that is used has qcond > zcldlim
    overcast = sw.cgt(cc_tot > _CC_OVERCAST, cc_tot, _CC_OVERCAST)

    # liquid (Ahlgrimm and Forbes 2016)
    zqtot = _min(sw, _QTOT_MAX_GKG, (qv_tot + qc_tot + qi_tot) * _G_PER_KG)
    zliqf = if_(sw.pres(qc_tot > zcldlim, qc_tot, zcldlim), qc_tot / qcond_ok, 0.0)
    a0, a1, a2, a3 = _PHI1
    zphip1 = a0 + a1 * zqtot + a2 * (zqtot * zqtot) - a3 * (zqtot * (zqtot * zqtot))
    zphip2 = zphip1 - _PHI2_OFF
    zphip3 = _PHI3_FAC * _exp(-zphip1 * _PHI3_EXP)
    zanew = _max(sw, _CC_LIQ_MIN, cc_tot)
    zphic = _pow(gridlen * zanew, _THIRD) * _pow(
        _pow(zphip3 * gridlen * zanew, _AUTO_POW) + 3.0 * zphip3, _AUTO_POW2)
    zedgefree = _FRAC_OVERCAST * zphic
    zfracsdc = if_(overcast, zedgefree, (zphip1 - zphip2 * zanew) * zphic)
    strato = stratocumulus[:, None]
    # a weight enters linearly, so its derivative holds at 0 and 1 too
    zfracsdc = (jnp.where(strato, zedgefree, zfracsdc) if is_bool(strato)
                else (1.0 - strato) * zfracsdc + strato * zedgefree)
    fsd = zliqf * (_ZR12 * zfracsdc)               # zliqf = 0 where ICON leaves zlfsd at the background

    # ice (Ahlgrimm and Forbes 2017)
    if cfg.lcalculate_ice_fsd:
        qsum = _column_sum(qc_tot[:, k_start:], qi_tot[:, k_start:])[:, None]
        ratio = _detrainment_power(sw, qx_conv / jnp.where(qsum > zcldlim, qsum, 1.0))
        # MAX(0, .) stays exact: no non-negative input selects its 0 (RULES.md, UNCOVERED 2)
        zratfsd = if_(cloudy, fmax_gf10(0.0, _min(sw, ratio, 1.0)), 0.0)
        zicef = if_(sw.pres(qi_tot > zcldlim, qi_tot, zcldlim), qi_tot / qcond_ok, 0.0)
        zifsdback = _ZU1 * _pow(gridlen, _THIRD) * _pow(_pow(_ZU2 * gridlen, _ZU3) + 1.0, _ZU4)
        zqice = _max(sw, _QTOT_MIN_GKG, _min(sw, (qv + qi) * _G_PER_KG, _QTOT_MAX_GKG))
        zdelz = _max(sw, _DZ_MIN_KM, _min(sw, deltaz * _KM_PER_M, _DZ_MAX_KM))
        zphi = _pow(zdelz / c["dz_ref"], _DZ_POW) * _pow(zqice / c["qtot_ref"], _QTOT_POW)
        zifsd = zifsdback * zphi
        zifsd = if_(overcast, _ZR12 * (zifsd + zratfsd * _ICE_FAC),
                    if_(sw.cgt(cc_tot > _CC_CLEAR, cc_tot, _CC_CLEAR),
                        _ZR12 * (zifsd * _ICE_FAC + zratfsd * _ICE_FAC), bg))
        fsd = zicef * zifsd + fsd

    fsd = if_(cloudy, fsd, bg)
    fsd = _min(sw, _FSD_MAX, _max(sw, fsd, _FSD_MIN))
    return jnp.where(jnp.arange(fsd.shape[1]) >= k_start, fsd, bg)
