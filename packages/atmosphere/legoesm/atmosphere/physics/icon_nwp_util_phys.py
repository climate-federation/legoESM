"""ICON NWP physics utilities (``src/atm_phy_nwp/mo_util_phys.f90``), standalone kernels.

Port of ICON release-2026.10-public (7de853356c).  One function per ICON routine:

* 10 m wind gusts: :func:`nwp_dyn_gust` (COSMO ``near_surface`` form with sub-grid orography
  enhancement), :func:`calc_ustar`, :func:`nwp_con_gust` (Bechtold and Bidlot 2009);
* surface shortwave: :func:`swdir_s`;
* relative humidity in percent: :func:`rel_hum` (WMO, over water), :func:`rel_hum_ifs`
  (mixed phase between ``t3 - 23`` and ``t3``);
* :func:`tracer_add_phytend`: convective tracer tendencies added to ``rho q``, negative
  masses clipped, the clipped water taken from vapour, then from convective rain, then snow,
  and what nobody could pay returned as an explicit water residual;
* :func:`inversion_height_index`: level of the lowest inversion and of the entrainment-zone
  base (Van Weverberg et al. 2021), and its differentiable form
  :func:`inversion_level_weights`.

Nothing here is wired into a model.  ICON's water clip is not a host fixer and must not be
inserted into one.  Not ported: ``virtual_temp`` and ``vap_pres`` (use
``legoesm.thermo.density_temperature`` / ``vapor_pressure_from_specific_humidity``), the two
block loops ``compute_field_rel_hum_*``, and the call of ``apply_ls_forc_nudge_qv``
(single-column large-scale forcing, another ICON file).

Conventions.  Arrays are ``[ncol, nlev]`` or ``[ncol, nlev, ntracer]``, level 0 = model top.
Tracer positions are 0-based (ICON's minus 1); LEVEL indices of the inversion search
(``jktop``, ``jkbot`` and both results) are ICON's 1-based values, as their consumer
``clouds/icon_cloud_cover.py`` (``kcinv``) takes them.  ICON's column range is blocking and is
left to the caller.  ``itune_gust_diag`` outside 1..4 raises (ICON runs on: 0 acts as 1).

Hard form (:data:`ICON_NWP_UTIL_PHYS_HARD_LIMIT`, all widths 0) = the compiled ICON bitwise on
the banked fixtures, with glibc ``exp`` / ``log`` hooks and the XLA flags of
``.physics-validator/icon_oracle/nwp_util_phys/port/compare_port.py``.  Fortran evaluation order
is kept; every MAX / MIN has gfortran 10.2's operand order, read per call site from the
disassembly (RULES.md U5).  ICON's single-precision values are kept where ICON has them: the
lapse-rate limit of the inversion search (U1) and the 1e-10 of ``set_qni`` (U2).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5), the five widths of the ICON ports:

* ``positive_part_rel_width`` (0.01): every ``MAX(0, x)`` of the gust formulas, as the C1 positive part with a
  band relative to the terms of ``x``; the ``MAX(0, x)`` / ``MIN(0, x)`` pairs of the tracer update, as a C1
  minimum and its remainder (:func:`_split`): what is added to a nearly exhausted tracer is paid by vapour,
  rain and snow like ICON's own clipped water;
* ``limiter_rel_width`` (0.01): ``MIN(2, .)``, ``MIN(1, .)`` and ``MAX(tcm, 5e-4)`` of the gusts, the 100 % cap;
* ``temperature_width_K`` (0.1 K): the slope kink of the IFS saturation pressure at ``t3``;
* ``presence_width`` (1e-9 in the tracer's unit): the last clip of transport noise, ``q >= 1e-20`` in ``set_qnr/s``;
* ``comparison_rel_width`` (0.01): the five comparisons of the inversion search (weights only).

KNOWN DIFFERENCES (smooth default against ICON), measured per column on the banked fixtures and stored in
``tests/atmosphere/icon_nwp_util_phys_smooth_gaps.json`` (switch by switch in RULES.md).  Largest values:

* gusts 0.24 m/s (dynamic), 0.07 m/s (convective), friction velocity 3.6e-4 m/s;
* ``rel_hum_ifs`` 9e-6 % at ``t3``, 0.20 % at the cap;
* water tracers 2.7e-5 kg/kg, corrected rain and snow 1.6e-5 kg/m^2/s (3.8e-4 for a time step of 1 s), where a clipped
  balance is within 0.5 % of zero, by the norm of its terms; numbers up to 9.1e2 per kg (``set_qnr`` below 1e-9 kg/m^3);
* water created beyond ICON's own: 1.8e-7 kg/m^2/s (9.8e-3 for a time step of 1 s, ICON itself up to 7.2e-2 there);
* inversion weights: up to 1 where a gradient exceeds ICON's limit or its neighbour, or a height its limit, by next to
  nothing (at equality both forms say no).

Water budget.  ICON's clip creates water once vapour, rain and snow are exhausted, and its last clip creates what it
raises to zero.  Both are kept and RETURNED (``water_residual``): water after = water before + tendencies + residual,
to round-off, in every column at every width.  The default adds to ICON's residual only where nobody is left to pay:
at most 0.125 % of the norms of the terms of every clip on the way (each tracer, vapour, rain, snow), never less than
ICON; its last clip removes up to 1.5e-10 kg/kg from values below 1e-9.  No C1 form neither
creates nor loses water there: with ``W`` the water left along a path that exhausts the last payer, "non-negative" and
"closed for ``W >= 0``" force slope 1 above and slope <= 0 below ``W = 0``; a one-sided form would lose water instead
(vote D1).  No tracer or rate becomes negative.  The clip moves water between species without latent heat (ICON).
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig, icon_cloud_cover_constants
from legoesm.atmosphere.physics.microphysics._icon_2mom import icon_2mom_constants
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, Switches, and_, as_weight, clip_q, fmax_gf10, fmin_gf10, if_, nonzero, switch_widths,
    tetens_vapor_pressure)
from legoesm.core.profile_metrics import safe_sqrt_nan
from legoesm.core.smooth import positive_part_rel, smooth_min_c1, stable_div

__physics_contract__ = {
    "summary": (
        "ICON NWP physics utilities (release-2026.10 mo_util_phys.f90): 10 m gust formulas, relative "
        "humidity, direct surface shortwave, convective tracer-tendency update with clipping and "
        "the lowest-inversion level."
    ),
    "inputs": {
        "u*/v*": "m/s", "tcm": "1", "fr_oce/mtnmask": "1", "albedo": "1", "swdifd_s/sobs": "W/m^2",
        "temp/te": "K", "qv/qc": "kg/kg (specific)", "p_ex/exner": "1", "z/zsurf": "m above sea level",
        "tracer": "kg/kg (mass) or 1/kg (number)", "ddt_tracer_pconv": "kg/m^3/s (partial density)",
        "rho": "kg/m^3", "ddqz_z_full": "m", "pdtime": "s", "rain_con_rate/snow_con_rate": "kg/m^2/s",
    },
    "outputs": {
        "gust/ustar": "m/s", "rel_hum": "percent", "swdir_s": "W/m^2", "tracer": "kg/kg or 1/kg",
        "rain_con_rate_corr/snow_con_rate_corr": "kg/m^2/s", "rain_con/snow_con/prec_con/prec_con_d": "kg/m^2",
        "water_residual": "kg/m^2/s", "k_inversion/k_ent_zone": "1-based level index",
        "w_inversion/w_ent_zone": "1 (weights)",
    },
    "sign_convention": (
        "Level 0 = model top. Tracer tendencies positive = source of the tracer. Convective rain and "
        "snow rates and both shortwave fluxes positive downward. Clipped mass is negative: it is added "
        "to vapour, then to the rain rate, then to the snow rate, so each of them can only decrease. "
        "water_residual positive = water created by the clips."
    ),
    # tracer_add_phytend creates water when rain and snow cannot pay (as ICON); it returns the amount
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_nwp/mo_util_phys.f90",
    "idealized_test": (
        "tests/atmosphere/test_icon_nwp_util_phys.py: bitwise vs the compiled oracle (gfortran 10.2 -O0) "
        "on the banked fixtures at the hard limit; tests/atmosphere/test_icon_nwp_util_phys_smooth.py: "
        "RULE 5 stored gaps; check_grads; water closure."
    ),
}

__param_spec__ = {
    "IconNwpUtilPhysConfig": {
        "scheme_key": "atm.icon.IconNwpUtilPhysConfig",
        "excluded": {
            "tune_gust_factor": "ICON namelist tuning; tiers/bounds pending, as the other ICON ports",
            "tune_gustsso_lim": "ICON namelist tuning; tiers/bounds pending, as the other ICON ports",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

# --- ICON constants (mo_granules_phys / mo_physical_constants) ---
_CPD_O_RD = constants.c_pd / constants.R_d_icon      # cpd/rd
_P0REF = constants.p0ref_icon                        # [Pa]
_ALVDCP = constants.L_v_icon / constants.c_pd        # alvdcp [K]
_T3 = constants.T_triple_ifs                         # t3 = 273.16 K
# --- nwp_dyn_gust, calc_ustar, nwp_con_gust ---
_GUST_OFFSET = 10.0                                  # [m/s]
_GUST_OFFSET_LOW, _GUST_OFFSET_OCEAN = 6.0, 6.0      # [m/s]
_GUST_NONLIN_SLOPE, _GUST_NONLIN_MAX = 0.2, 2.0      # [s/m], [1]
_TCM_MIN = 5.0e-4                                    # floor of the momentum transfer coefficient [1]
_CON_GUST_ALPHA = 0.6                                # convective mixing parameter [1]
# --- rel_hum, rel_hum_ifs ---
_PERCENT = 100.0
_T_COLD = _T3 - 23.0                                 # branch limit t3-23._wp, one ulp above _T_I (U4)
_T_I = 250.16                                        # PARAMETER t_i of the blend [K]
# --- inversion_height_index ---
_LAPSE_LIM = float(np.float32(constants.g_icon / constants.c_pd * 2.0))   # REAL (single) lapse_lim [K/m] (U1)
_ZMIN_INV, _ZMAX_INV = 100.0, 3000.0                 # search range above the surface [m]
# --- tracer_add_phytend ---
_N_BINS = 132                                        # iqb_last, mass bins of the spectral-bin scheme

_exp, _log = jnp.exp, jnp.log                        # hooks: the oracle comparison swaps in glibc's


class IconNwpUtilPhysConfig(NamedTuple):
    """Settings of the kernels; defaults are ICON's namelist defaults (mo_nwp_tuning_nml.f90:560-562)."""
    # --- 10 m gusts ---
    itune_gust_diag: int = 1          # 1 SSO envelope top, 2 MERIT/REMA orography, 3 ICON-D2, 4 10-min mean wind
    tune_gust_factor: float = 8.0     # [1]
    tune_gustsso_lim: float = 100.0   # basic gust speed where the SSO enhancement starts to fade [m/s]
    # --- humidity ---
    itype_satpres: int = 1            # ICON itype_satpres_coeffs: 1 DWD, 2 IFS
    # --- RULE 5 widths (0 = ICON's hard form) ---
    presence_width: float = 1.0e-9
    temperature_width_K: float = 0.1
    limiter_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    comparison_rel_width: float = 0.01


ICON_NWP_UTIL_PHYS_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS}


def _switches(cfg):
    return Switches(switch_widths(cfg, "IconNwpUtilPhysConfig"))


def _max(sw, a, b):
    """MAX compiled as ``(a > b) ? a : b``; C1 at a non-zero ``limiter_rel_width``."""
    return fmax_gf10(a, b) if sw.w["limiter_rel_width"] == 0 else sw.max(a, b)


def _min(sw, a, b):
    return fmin_gf10(a, b) if sw.w["limiter_rel_width"] == 0 else sw.min(a, b)


def _split(sw, hard_pos, hard_neg, x, *terms):
    """``(MAX(0, x), MIN(0, x))`` of the balance ``x`` of ``terms``; ``pos + neg = x`` at every width, so what
    is clipped reaches its payer.  Smooth: both move away from ``x`` or 0 by ``(W/2 - |x|)**2 / (2 W)`` inside
    ``|x| < W/2``, the C1 minimum :func:`smooth_min_c1` written so that rounding keeps ``neg <= MIN(0, x)`` and
    ``pos >= MAX(0, x)``: nothing turns negative and rain and snow never gain (votes B1, T1).  ``W`` = width * the
    Euclidean norm of the terms, differentiable where a single term is 0 (a sum of magnitudes is not).  All
    terms 0: no band, ``pos = x`` with ICON's derivative 1, as :func:`clip_q`: an isolated kink, kept so that an
    absent species stays exactly absent (vote S2).  A NaN in ``x`` stays in ``pos``, unbooked."""
    w = sw.w["positive_part_rel_width"]
    if w == 0:
        return hard_pos, hard_neg
    # largest term taken out: its square cannot underflow in float32; a constant for AD, the norm does not depend on it
    big = jax.lax.stop_gradient(functools.reduce(jnp.maximum, map(jnp.abs, terms)))
    unit = [t / jnp.where(big > 0.0, big, 1.0) for t in terms]
    band = w * big * safe_sqrt_nan(sum(u * u for u in unit))
    low = x < 0.0
    h = 0.5 * band - jnp.where(low, -x, x)
    live = h > 0.0
    h = jnp.where(live, h, 0.0)
    neg = jnp.where(low, x, 0.0) - 0.5 * h * stable_div(h, jnp.where(live, band, 1.0))
    return x - neg, neg


# ---------------------------------------------------------------- 10 m gusts, surface shortwave
def _speed(u, v):
    return safe_sqrt_nan(u * u + v * v)


def calc_ustar(cfg: IconNwpUtilPhysConfig, tcm, u1, v1):
    """Friction velocity ``SQRT(MAX(tcm, 5e-4) (u1**2 + v1**2))`` [m/s]."""
    return safe_sqrt_nan(_max(_switches(cfg), tcm, _TCM_MIN) * (u1 * u1 + v1 * v1))


def nwp_dyn_gust(cfg: IconNwpUtilPhysConfig, u_10m, v_10m, tcm, u1, v1, u_env, v_env, fr_oce, mtnmask):
    """Dynamic 10 m gust [m/s]: 10 m wind + factor * u*, plus the SSO enhancement.

    Winds [m/s] at 10 m, on the lowest level (``u1``, ``v1``) and at the top of the SSO envelope
    layer; ``tcm`` momentum transfer coefficient, ``fr_oce`` ocean fraction, ``mtnmask`` [0, 1]."""
    if cfg.itune_gust_diag not in (1, 2, 3, 4):
        raise ValueError(f"IconNwpUtilPhysConfig.itune_gust_diag must be 1, 2, 3 or 4, got {cfg.itune_gust_diag!r}")
    return _dyn_gust(cfg, u_10m, v_10m, tcm, u1, v1, u_env, v_env, fr_oce, mtnmask)


def _dyn_gust(cfg, u_10m, v_10m, tcm, u1, v1, u_env, v_env, fr_oce, mtnmask):
    """:func:`nwp_dyn_gust` without the selector check (the oracle also banks 0 and 5)."""
    sw, itune = _switches(cfg), cfg.itune_gust_diag
    s_env, s_1 = _speed(u_env, v_env), _speed(u1, v1)
    x = s_env - s_1
    uadd_sso = clip_q(sw, fmax_gf10(x, 0.0), x, s_env + s_1)
    if itune == 4:
        offset = _GUST_OFFSET_LOW + _GUST_OFFSET_OCEAN * fr_oce
    elif itune == 3:
        offset = _GUST_OFFSET + _GUST_OFFSET_OCEAN * fr_oce
    elif itune == 2:
        x = _GUST_OFFSET_LOW - uadd_sso
        offset = clip_q(sw, fmax_gf10(x, 0.0), x, _GUST_OFFSET_LOW + uadd_sso)
    else:
        offset = _GUST_OFFSET
    oce_shift = fr_oce if itune >= 3 else 0.0
    ff10m = _speed(u_10m, v_10m)
    ustar = calc_ustar(cfg, tcm, u1, v1)
    x = _min(sw, _GUST_NONLIN_MAX, _GUST_NONLIN_SLOPE * (ff10m - offset))
    gust_nonlin = clip_q(sw, fmax_gf10(0.0, x), x, _GUST_NONLIN_SLOPE * (ff10m + offset))
    base_gust = ff10m + (cfg.tune_gust_factor - oce_shift + gust_nonlin) * ustar
    rel = base_gust / cfg.tune_gustsso_lim
    x = _min(sw, 1.0, 2.0 - rel)
    mtn_lim = clip_q(sw, fmax_gf10(0.0, x), x, 2.0 + rel)
    return base_gust + mtnmask * mtn_lim * (uadd_sso + (2.0 + gust_nonlin) * ustar)


def nwp_con_gust(cfg: IconNwpUtilPhysConfig, u_850, u_950, v_850, v_950):
    """Convective gust [m/s]: ``0.6 MAX(0, |V850| - |V950|)``."""
    s_850, s_950 = _speed(u_850, v_850), _speed(u_950, v_950)
    x = s_850 - s_950
    return _CON_GUST_ALPHA * clip_q(_switches(cfg), fmax_gf10(0.0, x), x, s_850 + s_950)


def swdir_s(albedo, swdifd_s, sobs):
    """Direct downward shortwave at the surface [W/m^2] from the net flux ``sobs`` and the diffuse
    downward flux (both positive downward).  ``albedo < 1`` (ICON has no guard)."""
    return (1.0 + albedo / (1.0 - albedo)) * sobs - swdifd_s


# ---------------------------------------------------------------- relative humidity
def _satpres(cfg):
    """ICON's Tetens coefficients, ``rdv`` and ``o_m_rdv`` for ``itype_satpres`` (raises on others)."""
    return icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=cfg.itype_satpres))


def _percent_of(c, e_s, qv, p_ex):
    pres = _P0REF * _exp(_CPD_O_RD * _log(p_ex))
    return _PERCENT * (pres * qv / (c["rdv"] + c["o_m_rdv"] * qv)) / e_s


def rel_hum(cfg: IconNwpUtilPhysConfig, temp, qv, p_ex):
    """Relative humidity over water [%] (WMO) from temperature [K], specific humidity and Exner pressure."""
    c = _satpres(cfg)
    return _percent_of(c, tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], temp), qv, p_ex)


def rel_hum_ifs(cfg: IconNwpUtilPhysConfig, temp, qv, p_ex, *, clip: bool = False):
    """Relative humidity [%] with the IFS saturation pressure: water above ``t3``, ice below
    ``t3 - 23``, a quadratic blend between.  ``clip`` = ICON's ``opt_lclip`` (cap at 100 %).

    Smooth default: only the slope kink at ``t3`` is a switch; the weight is a C1 ``MIN(T, t3)``.
    The cold end needs none (the squared weight joins ice with zero slope, vote B4)."""
    c, w = _satpres(cfg), cfg.temperature_width_K
    sw = _switches(cfg)
    water = tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], temp)
    ice = tetens_vapor_pressure(_exp, c["c1es"], c["c3ies"], c["c4ies"], c["tmelt"], temp)
    s = (smooth_min_c1(temp, _T3, w) - _T_I) / (_T3 - _T_I)
    e_s = jnp.where(temp > _T3 + 0.5 * w, water, jnp.where(temp < _T_COLD, ice, ice + (water - ice) * (s * s)))
    rh = _percent_of(c, e_s, qv, p_ex)
    return _min(sw, _PERCENT, rh) if clip else rh


# ---------------------------------------------------------------- tracer_add_phytend
class IconPhytendSetup(NamedTuple):
    """Static switches and tracer positions of :func:`tracer_add_phytend`.  Names are ICON's;
    positions are 0-based (ICON's minus 1) and inclusive, ``None`` = tracer absent."""
    inwp_gscp: int                    # microphysics, -1 (external) .. 9; only 3 and 8 matter here
    inwp_convection: int              # 0 = no convection
    ldetrain_conv_prec: bool          # rain and snow are detrained too
    l2moment: bool
    lcalc_acc_avg: bool               # accumulate convective precipitation
    iqm_max: int                      # last mass tracer
    iqv: int = 0
    iqc: int = 1
    iqi: int = 2
    iqr: int = 3
    iqs: int = 4
    iqni: int | None = None           # first number tracer
    ininact: int | None = None        # last clipped number tracer
    iqnc: int | None = None
    iqnr: int | None = None
    iqns: int | None = None
    iqbin: tuple[int, ...] = ()       # mass bins of the spectral-bin scheme (inwp_gscp 8)
    lart: bool = False
    lart_conv: bool = False
    nconv_tracer: int = 0             # ART tracers with a convective tendency


class IconConvPrecip(NamedTuple):
    """Convective precipitation fields [ncol] that :func:`tracer_add_phytend` updates."""
    rain_con_rate_corr: jax.Array     # [kg/m^2/s] rate left after paying for clipped water
    snow_con_rate_corr: jax.Array
    rain_con: jax.Array               # [kg/m^2] accumulated
    snow_con: jax.Array
    prec_con: jax.Array
    prec_con_d: jax.Array


def set_qn(cfg: IconNwpUtilPhysConfig, species: str, q):
    """Number density [1/m^3] of a mass density increment ``q`` [kg/m^3]: ICON's ``set_qnc`` /
    ``set_qni`` (fixed mean size) and ``set_qnr`` / ``set_qns`` (exponential size distribution with
    fixed intercept, 0 below 1e-20)."""
    c = icon_2mom_constants()
    if species == "qnc":
        return q * c["six"] / c["qnc_den"]
    if species == "qni":
        return q / c["qni_div"]
    if species not in ("qnr", "qns"):
        raise ValueError(f"set_qn species must be qnc, qni, qnr or qns, got {species!r}")
    ok = _switches(cfg).pres(q >= c["qnr_min"], q, c["qnr_min"])
    q = jnp.where(nonzero(ok), q, 1.0)          # no LOG(0) in masked cells
    if species == "qnr":
        n = c["qnr_n0"] * _exp(_log(q * c["six"] / c["qnr_den"]) * c["quarter"])
    else:
        n = c["qns_n0"] * _exp(_log(q / c["qns_den"]) * c["qns_exp"])
    return if_(ok, n, 0.0)


def _validate_setup(s: IconPhytendSetup):
    if s.inwp_gscp not in range(-1, 10):                      # ICON's range, mo_nwp_phy_nml.f90:478
        raise ValueError(f"IconPhytendSetup.inwp_gscp must be -1..9, got {s.inwp_gscp!r}")
    need = [k for k in ("iqni", "ininact") if s.l2moment or s.inwp_gscp == 3]
    need += [k for k in ("iqnc", "iqnr", "iqns") if s.l2moment]
    missing = [k for k in need if getattr(s, k) is None]
    if missing:
        raise ValueError(f"IconPhytendSetup: inwp_gscp {s.inwp_gscp}, l2moment {s.l2moment} needs {missing}")
    if s.inwp_gscp == 8 and not len(set(s.iqbin)) == len(s.iqbin) == _N_BINS:
        raise ValueError(f"IconPhytendSetup: inwp_gscp 8 needs {_N_BINS} different bin positions, got {s.iqbin!r}")


def tracer_add_phytend(cfg: IconNwpUtilPhysConfig, setup: IconPhytendSetup, tracer, ddt_tracer_pconv, rho,
                       ddqz_z_full, pdtime, rain_con_rate, snow_con_rate, precip: IconConvPrecip, *, k_start: int = 0,
                       zxiconv=None, conv_tracer=None, conv_tracer_tend=None):
    """Add the convective tracer tendencies and clip negative tracers; returns
    ``(tracer, precip, conv_tracer, water_residual)``.

    ``tracer`` [ncol, nlev, ntracer] mass fractions (kg/kg) and numbers (1/kg);
    ``ddt_tracer_pconv`` [ncol, nlev, >=5] tendencies of the partial densities [kg/m^3/s] at the
    same positions, positive = source; ``rho`` [kg/m^3], ``ddqz_z_full`` layer thickness [m],
    ``pdtime`` [s], convective rain and snow rates [kg/m^2/s] (positive downward).  ``zxiconv``
    [kg] mean crystal mass (``inwp_gscp`` 3).  ART tracers ``conv_tracer`` [ncol, nlev, n].
    Levels above ``k_start`` (0-based ``kstart_moist``) keep their input, except for ART tracers.

    Water budget: ``dz/dt rho q`` summed over levels and mass tracers (``0 .. iqm_max``) plus the
    corrected rain and snow = the same before + ``dz tend`` + ``water_residual`` [ncol, kg/m^2/s],
    the water created (> 0) where rain and snow could not pay and by the last clip of the other
    mass tracers (< 0 where its smooth form removes water).  ICON does not report it (vote D1).
    Not in it: numbers, ART tracers, and the spectral bins (99 are size distributions of the same water, 33 CCN)."""
    s, sw = setup, _switches(cfg)
    _validate_setup(s)
    hard = sw.w["positive_part_rel_width"] == 0
    conv = ()
    if s.inwp_convection != 0:
        conv = (s.iqv, s.iqc, s.iqi) + ((s.iqr, s.iqs) if s.ldetrain_conv_prec else ())
    q = lambda i: tracer[:, k_start:, i]  # noqa: E731
    r, dz = rho[:, k_start:], ddqz_z_full[:, k_start:]
    dm = {i: pdtime * ddt_tracer_pconv[:, k_start:, i] for i in conv}

    new, clipped, residual = {}, 0.0, jnp.zeros_like(rain_con_rate)
    for i in conv:                                            # ICON's order: qv, qc, qi, qr, qs
        m = r * q(i)
        x = m + dm[i]
        pos, neg = _split(sw, fmax_gf10(0.0, x), fmin_gf10(x, 0.0), x, m, dm[i])
        clipped = clipped + neg
        new[i] = pos if i == s.iqv else pos / r
    if conv:
        x = new[s.iqv] + clipped                              # vapour pays for the clipped mass
        # vapour's ORIGINAL terms: pos + neg = x again, whose own size would give the band of a hard clip
        pos, deficit = _split(sw, None, fmin_gf10(0.0, x), x, r * q(s.iqv), dm[s.iqv], clipped)
        new[s.iqv] = fmax_gf10(x / r, 0.0) if hard else pos / r
        # what vapour cannot pay, summed from the top down as ICON's loop does [kg/m^2/s], <= 0
        rate, _ = jax.lax.scan(lambda a, b: (a + b, None), jnp.zeros_like(rain_con_rate),
                               (dz / pdtime * deficit).T)
        x = rain_con_rate + rate
        rain, rate = _split(sw, fmax_gf10(0.0, x), fmin_gf10(0.0, x), x, rain_con_rate, rate)
        x = snow_con_rate + rate
        snow, rest = _split(sw, fmax_gf10(0.0, x), fmin_gf10(0.0, x), x, snow_con_rate, rate)
        residual = -rest
        precip = precip._replace(rain_con_rate_corr=rain, snow_con_rate_corr=snow)

    if s.l2moment:
        for i, n, sp in ((s.iqc, s.iqnc, "qnc"), (s.iqi, s.iqni, "qni"), (s.iqr, s.iqnr, "qnr"),
                         (s.iqs, s.iqns, "qns")):
            if i in conv:
                new[n] = q(n) + set_qn(cfg, sp, dm[i]) / r
    elif s.inwp_gscp == 3 and conv:
        if zxiconv is None:
            raise ValueError("tracer_add_phytend: inwp_gscp 3 with convection needs zxiconv")
        new[s.iqni] = q(s.iqni) + dm[s.iqi] / (zxiconv * r)

    n = s.nconv_tracer if s.lart and s.lart_conv else 0
    if n > 0:                                                 # all levels, also above k_start
        if conv_tracer is None or conv_tracer_tend is None:
            raise ValueError("tracer_add_phytend: ART tracers need conv_tracer and conv_tracer_tend")
        c, dc = conv_tracer[:, :, :n], pdtime * conv_tracer_tend[:, :, :n] / rho[:, :, None]
        x = c + dc
        conv_tracer = conv_tracer.at[:, :, :n].set(clip_q(sw, fmax_gf10(x, 0.0), x, jnp.abs(c) + jnp.abs(dc)))

    for i, v in new.items():
        tracer = tracer.at[:, k_start:, i].set(v)
    # transport noise in every other mass tracer, in the numbers and in the bins
    idx = set(range(max(conv, default=-1) + 1, s.iqm_max + 1))
    if s.l2moment or s.inwp_gscp == 3:
        idx |= set(range(s.iqni, s.ininact + 1))
    if s.inwp_gscp == 8:
        idx |= set(s.iqbin)
    if idx:
        idx = np.array(sorted(idx))
        x = tracer[:, k_start:, idx]
        w = sw.w["presence_width"]                            # absolute band in the tracer's own unit (vote B2)
        y = fmax_gf10(0.0, x) if w == 0 else positive_part_rel(x, 1.0, w)
        tracer = tracer.at[:, k_start:, idx].set(y)
        residual = residual + jnp.sum(dz / pdtime * r * jnp.sum((y - x)[:, :, idx <= s.iqm_max], axis=2), axis=1)

    if s.lcalc_acc_avg:                                       # ICON accumulates the UNcorrected rates
        rain_con = precip.rain_con + pdtime * rain_con_rate
        snow_con = precip.snow_con + pdtime * snow_con_rate
        precip = precip._replace(rain_con=rain_con, snow_con=snow_con, prec_con=rain_con + snow_con,
                                 prec_con_d=precip.prec_con_d + pdtime * (rain_con_rate + snow_con_rate))
    return tracer, precip, conv_tracer, residual


# ---------------------------------------------------------------- inversion height
def inversion_level_weights(cfg: IconNwpUtilPhysConfig, z, zsurf, qc, te, exner, *, jktop: int = 1,
                            jkbot: int | None = None, inversion_only: bool = False, exact_heights: bool = False):
    """Differentiable :func:`inversion_height_index`: weights ``(w_inversion, w_ent_zone)``
    [ncol, nlev], each summing to 1 over the levels, ``sum(w * field)`` = the field at the
    inversion.  Weight on level ``jkbot`` = "none found" (ICON's sentinel index).

    The bottom-up search as a chain of C1 steps (``comparison_rel_width``): a level is a candidate
    if the gradient of liquid potential temperature above it exceeds ``2 g/cpd`` and its lower
    neighbour is more than 100 m above the surface; the first candidate stronger than both
    neighbouring layers is the inversion; levels searched before it that are no candidates move
    the entrainment-zone base up; the search ends 3000 m above the surface.  At width 0 the
    weights are one-hot at ICON's indices.

    ``inversion_only``: ``w_ent_zone`` counts only searches that end at an inversion.  It then sums to
    the weight that there is one, and level ``jkbot`` holds the base that never moved.
    ``exact_heights``: the two limits of the height (fixed fields in ICON) are tests, not steps."""
    nlev = z.shape[1]
    jkbot = nlev if jkbot is None else jkbot
    if not 1 <= jktop <= jkbot - 3 <= nlev - 3:
        raise ValueError(f"need 1 <= jktop <= jkbot - 3 and jkbot <= nlev, got {jktop}, {jkbot}, {nlev}")
    sw = _switches(cfg)
    theta_l = (te - _ALVDCP * qc) / exner
    grad = (theta_l[:, :-1] - theta_l[:, 1:]) / (z[:, :-1] - z[:, 1:])       # layer k: levels k and k+1
    lev = slice(jktop, jkbot - 3)                                            # 0-based levels of ICON's jk loop
    below = slice(jktop + 1, jkbot - 2)
    d1, d2, d3 = grad[:, below], grad[:, lev], grad[:, jktop - 1:jkbot - 4]
    zs = zsurf[:, None]

    def higher(zz, lim):
        if exact_heights:
            return zz > lim + zs
        return sw.gt("comparison_rel_width", zz > lim + zs, zz - (lim + zs), jnp.abs(zz - zs) + lim)
    w = lambda x: as_weight(x, z.dtype)  # noqa: E731
    cand = w(and_(sw.cgt(d2 > _LAPSE_LIM, d2, _LAPSE_LIM), higher(z[:, below], _ZMIN_INV)))
    peak = w(and_(sw.cgt(d2 > d3, d2, d3), sw.cgt(d2 > d1, d2, d1)))
    stop = w(higher(z[:, lev], _ZMAX_INV))

    one = jnp.ones_like(zsurf)
    ended = 0.0 if inversion_only else 1.0                                   # a search that found nothing

    def upward(active, x):               # search still running when it reaches this level
        c, p, e = x
        return active * (1.0 - c * p) * (1.0 - e), active
    _, active = jax.lax.scan(upward, one, (cand.T, peak.T, stop.T), reverse=True)

    def downward(keep, x):               # keep: from the level above on, the base moves no more
        c, p, e = x
        rest = ended * e + (1.0 - e) * keep
        return c * (p + (1.0 - p) * rest), rest
    never, rest = jax.lax.scan(downward, ended * one, (cand.T, peak.T, stop.T))
    found = active.T * cand * peak
    zero = jnp.zeros_like(z)
    w_inv = zero.at[:, below].set(found).at[:, jkbot - 1].set(1.0 - jnp.sum(found, axis=1))
    w_ent = zero.at[:, lev].set(active.T * (1.0 - cand) * rest.T).at[:, jkbot - 1].set(never)
    return w_inv, w_ent


def inversion_height_index(z, zsurf, qc, te, exner, *, jktop: int = 1, jkbot: int | None = None):
    """ICON's integer results ``(k_inversion, k_ent_zone)`` [ncol], 1-based level indices,
    ``jkbot`` where no inversion was found.  Integers carry no gradient: use
    :func:`inversion_level_weights` where one is needed.  Heights above sea level [m], ``te`` [K],
    ``qc`` [kg/kg], Exner pressure [1]."""
    hard = IconNwpUtilPhysConfig(**ICON_NWP_UTIL_PHYS_HARD_LIMIT)
    w = inversion_level_weights(hard, z, zsurf, qc, te, exner, jktop=jktop, jkbot=jkbot)
    return tuple(jnp.argmax(x, axis=1).astype(jnp.int32) + 1 for x in w)
