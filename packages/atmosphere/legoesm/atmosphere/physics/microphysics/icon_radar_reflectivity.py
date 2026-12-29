"""ICON NWP radar reflectivity of the one-moment and two-moment microphysics.

ORACLE.  ICON release-2026.10-public (7de853356c) ``src/atm_phy_nwp/mo_opt_nwp_reflectivity.f90``,
compiled with gfortran 10.2 ``-O0 -ffp-contract=off``; harness, banked fixtures, translation rules
and votes: ``.physics-validator/icon_oracle/nwp_radar_reflectivity/`` (RULES.md).

WHAT.  The equivalent radar reflectivity factor Z [mm^6/m^3] of every grid cell, in linear units
(dBZ is 10 log10 Z): Rayleigh scattering, no attenuation, Debye approximation for ice-air
mixtures.  Z is the sixth moment of the drop size distribution, (6 / (pi rho_w))^2 times the second
mass moment; ice, snow, graupel and hail count with the factor (rho_w/rho_ice)^2 K_ice/K_w = 0.225
below ``t_melt`` and as water (factor 1) from ``t_melt`` upwards.  A diagnostic: nothing feeds back
on the model state, and nothing calls this module yet.

* :func:`icon_compute_field_dbz_1mom` (``compute_field_dbz_1mom``): cloud, rain, ice, snow for
  ICON's inwp_gscp 1 and 3, graupel in addition for 2;
* :func:`icon_compute_field_dbz_2mom` (``compute_field_dbz_2mom``): cloud, rain, ice, snow, graupel,
  hail (inwp_gscp 4 to 8);
* :func:`icon_dbz_1mom_constants`, :func:`icon_dbz_2mom_constants`: what ICON computes at its first
  call and keeps in SAVE variables, plus the scalar arguments, as Python floats.  Pass the dict
  TRACED (a jit argument), so that XLA cannot fold a division by a literal.

HARD FORM.  With ``config`` = ``IconRadarReflectivityConfig(**ICON_RADAR_REFLECTIVITY_HARD_LIMIT)``
(all widths 0) every IF on the state is a ``where`` and MIN / MAX keep the operand order gfortran
emitted.  With x64, ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and
glibc's exp / log / tanh it is bitwise the compiled ICON on every banked number
(``port/compare_port.py``, 20646 cells); with XLA's own functions the largest relative difference is
1.5e-14.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, votes C1 to C17), three widths:

* ``presence_width`` (1e-9 kg/m^3): each term is multiplied by a C1 step of its mass ``q rho``, 0 at
  ``q_crit`` and 1 from ``q_crit + presence_width`` on; the same step of the cloud water blends the
  two rain shapes of the two-moment routine;
* ``temperature_width_K`` (0.1 K): the ice factor goes from 0.225 to 1 over the 0.1 K below
  ``t_melt``; the snow N0 clamps of ``T - t_melt`` at 0 and -40 K are C1 within 0.05 K of them;
* ``limiter_rel_width`` (0.01): the droplet-number floor, the crystal-number cap, the limits of the
  snow N0 and both limits of the six mean masses, C1 within about 1 %.

KNOWN DIFFERENCE, default against ICON's hard form.  Every fixture cell with a difference is stored in
``tests/atmosphere/icon_radar_reflectivity_smooth_gaps.json``; ``port/smooth_gaps.py --sweep`` scans the
switches at ICON's default constants, at the drop sizes and temperatures the fixtures do not hold
(numbers and jobs: RULES.md, switch table):

* ``q_crit <= q rho < q_crit + 1e-9`` kg/m^3: the term is multiplied by a weight below 1, 0 at ``q_crit``;
* cloud water in that band: the shape factor of two-moment rain lies between ICON's two.  At ICON's
  default constants the scan found 0.44 times ICON's Z of rain (-3.6 dB, mean drop diameter 5.0 mm) to 2.97 times
  (+4.7 dB, 1.1 mm); the fixtures range from 56 % below ICON (-3.6 dB) to 40 % above (+1.5 dB);
* inside the 0.1 K band below ``t_melt``: the ice factor of ice, snow, graupel and hail is larger than
  ICON's, up to 4.44 times (+6.5 dB) just below ``t_melt``; at the lower edge of the band it equals ICON's;
* within the bands of the limits: up to 0.251 % of the term, above or below ICON, in the fixtures and in the
  scan; for snow at ``t_melt``, where the temperature clamp and a limit of N0 act together, the scan found
  0.30 % below.

Several of these can act on one term in the same cell: with a limit as well, ice, snow, graupel and hail reach
4.45 times ICON's value just below ``t_melt``, in the fixtures and in the scan.

In all other cells of the fixtures the difference is exactly 0, and the default is 0 where ICON is
0.  Nothing is conserved by a diagnostic, so no budget changes.

NOT SMOOTH, outside ICON's values: a namelist with a rain shape mu = -1 (``rain_cmu4``) makes ICON's
mu-D factor infinite in rain outside cloud; the default is then NaN where the cloud water lies in
the 1e-9 kg/m^3 band, where ICON uses its other shape (vote C16).

Two kinks stay hard because they do not reach Z (vote C4): ``MAX(q, 0)`` lies below the threshold,
and near ``n = 0`` the mean mass is at its upper limit whatever ``n`` is, for every ``q_crit`` above
3e-20 times that limit (1.5e-22 kg/m^3 for hail).  The mu-D relation of the rain is C1 as ICON wrote
it (vote C5).  The last limit of the snow N0, ``MAX(N0, 8e5)``, can never bind with ICON's constants.
Not in ICON: at the default the quotient of the mean mass also stops at 4 times its upper limit, a
hard maximum that does not reach Z either (vote D1; needed in float32).

float32: the reverse derivative of one-moment cloud ice by temperature overflows where ice is
present above 385 K (5e-2 kg/kg; 397 K at 1e-3), measured in job 11935555; float64 is finite to 599 K.
The forward derivative by a mass can overflow at the limits of the mean mass, but not while ``q_crit``
is above 1e-18 kg/m^3 (ICON: 1e-8), whatever the width, for ``rho`` below 70 kg/m^3 (job 11937622,
vote D2).

As in ICON:

* ``q_graupel`` is ignored for inwp_gscp 1 and 3; the liquid on graupel and hail counts only when
  both are given;
* the rain arm of the two-moment routine tests ``q_c > q_crit``, every other threshold is ``>=``;
* one-moment cloud ice has no lower limit of the crystal number (below one crystal per m^3 from
  5.3 K above ``t_melt``), so its Z grows without bound in warm air.

Not ported: the messages; ICON's block, column and level ranges (every cell is computed, slice the
arrays instead); the arms a PARAMETER switches off (``isnow_n0temp`` 1 and the constant snow N0,
``lsuper_coolw = .FALSE.``).

Conventions: arrays ``[..., nlev]``, per-column droplet number ``[...]``; the routines work cell by
cell, so the level order does not matter.  An OPTIONAL Fortran argument that is absent is ``None``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.microphysics._icon_2mom_setup_ext import rain_mue_dm_relation
from legoesm.atmosphere.physics.microphysics._icon_2mom_tables import fortran_gamma, moment_gamma
from legoesm.atmosphere.physics.microphysics.icon_effective_radius import icon_snow_n0
from legoesm.atmosphere.physics.microphysics.icon_graupel import icon_1mom_coefficients
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS,
    Switches,
    and_,
    fmax_gf10,
    fmin_gf10,
    if_,
    not_,
)
from legoesm.core.smooth import max_rel, min_rel, stable_div, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON NWP (release-2026.10 mo_opt_nwp_reflectivity) equivalent radar reflectivity factor of "
        "the one-moment and two-moment microphysics: Rayleigh approximation, no attenuation, Debye "
        "approximation for ice-air mixtures, instantaneous melting at t_melt."
    ),
    "inputs": {
        "t": "K", "rho": "kg/m^3", "q_*": "kg/kg", "ql_graupel/ql_hail": "kg/kg",
        "n_cloud_s/n_cloud/n_*": "1/kg",
    },
    "outputs": {"z_radar": "mm^6/m^3 (linear; dBZ = 10 log10 Z)"},
    "sign_convention": "Diagnostic, cell by cell: no flux, no tendency, no prognostic state is changed.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_opt_nwp_reflectivity.f90; Field et al. (2005) snow "
        "intercept; Cooper (1986) ice number; Seifert (2008) rain mu-D relation"
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_radar_reflectivity_oracle.py: bitwise vs the compiled oracle "
        "(gfortran 10.2 -O0, ICON's literal kinds) at the hard limit (glibc exp/log/tanh hooks, XLA ISA "
        "SSE4_2, algsimp off); Marshall-Palmer rain; melting-point factor.  "
        "test_icon_radar_reflectivity_smooth.py: RULE 5 stored gaps; check_grads."
    ),
}

__param_spec__ = {
    "IconRadarReflectivityConfig": {
        "scheme_key": "atm.microphysics.IconRadarReflectivityConfig",
        "params": {},
        "excluded": {
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
        },
    },
}

_CONVFAC = 1.0e18                       # m^6/m^3 -> mm^6/m^3
_Q_CRIT_RADAR = 1.0e-8                  # threshold of ICON's only caller [kg/m^3]
# --- compute_field_dbz_1mom: cloud droplets ---
_N_CLOUD_MIN = 1.0e7                    # smallest droplet number used [1/kg]
_D_C_FIX = 2.0e-5                       # mean-mass diameter without a droplet number [m]
_CLOUD_MU = 1.0                         # second shape parameter of the droplet mass distribution
# --- cloud ice: crystal number, Cooper (1986) ---
_COOPER_A, _COOPER_B = 5.0, 0.304       # [1/m^3], [1/K]
# --- rain: N0 = a exp(b mu) base^(-mu); GAMMA arguments of the 6th and 3rd diameter moments ---
_RAIN_N0_A, _RAIN_N0_B, _RAIN_N0_BASE = 8.0e6, 3.2, 0.01
_RAIN_M6, _RAIN_M3 = 7.0, 4.0
# --- graupel: m = amg D^bmg and N0 ---
_AMG, _BMG, _NOG = 169.6, 3.1, 4.0e6
# --- snow N0: this routine's limits; the rest of the formula is icon_snow_n0's ---
_N0S_LO, _N0S_HI, _N0S_MAX, _N0S_MIN = 0.5, 1.0e2, 1.0e9, 8.0e5
_N0S_T_RANGE_K = 40.0                   # distance of the clamps of T - t_melt, 0 and -40 [K]
# --- compute_field_dbz_2mom ---
_EPS2 = 1.0e-20                         # added to the number in the mean mass [1/m^3]
_SPECIES = ("cloud", "rain", "ice", "snow", "graupel", "hail")

_exp, _log = jnp.exp, jnp.log           # hooks: the oracle comparison swaps in glibc's


class IconRadarReflectivityConfig(NamedTuple):
    """RULE 5 widths; 0 = ICON's hard switch (:data:`ICON_RADAR_REFLECTIVITY_HARD_LIMIT`)."""
    presence_width: float = 1.0e-9      # q rho against q_crit: C1 step over q_crit .. q_crit + this [kg/m^3]
    temperature_width_K: float = 0.1    # T < t_melt: C1 step over this many K below t_melt; snow N0 clamps of T [K]
    limiter_rel_width: float = 0.01     # MIN / MAX of two quantities: C1 band width*(|a|+|b|)


ICON_RADAR_REFLECTIVITY_HARD_LIMIT = dict.fromkeys(IconRadarReflectivityConfig._fields, 0.0)


def icon_radar_reflectivity_widths(
        config: IconRadarReflectivityConfig = IconRadarReflectivityConfig()) -> dict[str, float]:
    """The widths of ``config`` (static), validated."""
    widths = config._asdict()
    for k, v in widths.items():
        validate_smoothing_width(f"IconRadarReflectivityConfig.{k}", v)
    # limiter: above 2 the C1 minimum of two positive numbers can be negative; temperature: above 40 K the
    # bands of the two snow clamps (0 and -40 K) overlap and the clamped value leaves them (vote C15)
    for k, limit in (("limiter_rel_width", 1.0), ("temperature_width_K", _N0S_T_RANGE_K)):
        if widths[k] > limit:
            raise ValueError(f"IconRadarReflectivityConfig.{k} must be <= {limit}, got {widths[k]!r}")
    return widths


def _switches(config):
    return Switches(dict.fromkeys(SWITCH_WIDTH_FIELDS, 0.0) | icon_radar_reflectivity_widths(config))


def _max(sw, a, b):
    """``MAX(a, b)``: gfortran 10.2's operand order at width 0, else the C1 maximum."""
    w = sw.w["limiter_rel_width"]
    return fmax_gf10(a, b) if w == 0 else max_rel(a, b, w)


def _min(sw, a, b):
    w = sw.w["limiter_rel_width"]
    return fmin_gf10(a, b) if w == 0 else min_rel(a, b, w)


def _ice_factor(sw, c, t):
    """``MERGE(z_fac_ice_dry, 1, T < T_melt)``; the smooth step lies below ``t_melt``."""
    return if_(sw.tgt(t < c["t_melt"], c["t_melt"] - t), c["z_fac_ice_dry"], 1.0)


def _shared_constants(rho_w, rho_ice, k_w, k_ice, t_melt, q_crit_radar):
    """Scalars of both routines, in Fortran operation order."""
    m, r = 6.0 / (math.pi * rho_w), rho_w / rho_ice
    return dict(mom_fac=m * m, z_fac_ice_dry=r * r * k_ice / k_w, t_melt=t_melt,
                q_crit=q_crit_radar)


def icon_dbz_1mom_constants(config, *, igscp: int, rho_w: float = constants.rho_water,
                            rho_ice: float = constants.rho_ice_icon,
                            k_w: float = constants.K_w_icon, k_ice: float = constants.K_ice_icon,
                            t_melt: float = constants.T_freeze,
                            q_crit_radar: float = _Q_CRIT_RADAR) -> dict:
    """Constants of :func:`icon_compute_field_dbz_1mom` for ICON's inwp_gscp ``igscp`` (1, 2, 3).

    ``config`` is the run's one-moment configuration (``IconCloudiceConfig``,
    ``IconGraupelConfig``, ``IconCloudice2momConfig``), the source of ``mu_rain``.  The defaults
    are what ICON's only caller passes.  The kernel adds graupel when the dict holds its constants
    (``igscp = 2``)."""
    if igscp not in (1, 2, 3):
        raise ValueError(f"inwp_gscp = {igscp!r} not implemented for DBZ calculation!")
    g = icon_1mom_coefficients(config, igscp=igscp)     # get_params_for_dbz_calculation
    c = _shared_constants(rho_w, rho_ice, k_w, k_ice, t_melt, q_crit_radar)
    mom_fac, mu, gam = c["mom_fac"], g["mu_rain"], fortran_gamma
    nor = _RAIN_N0_A * math.exp(_RAIN_N0_B * mu) * _RAIN_N0_BASE ** (-mu)
    p_r = (_RAIN_M6 + mu) / (_RAIN_M3 + mu)
    ams, bms = g["zams_gr"] if igscp == 2 else g["zams_ci"], g["zbms"]
    p_s = (2.0 * bms + 1.0) / (bms + 1.0)
    c.update(
        n_cloud_min=_N_CLOUD_MIN,
        x_c_fix=math.pi * rho_w / 6.0 * (_D_C_FIX * (_D_C_FIX * _D_C_FIX)),
        z_fac_c=moment_gamma(dict(nu=g["zcnue"], mu=_CLOUD_MU), 2) * mom_fac,
        znimax=g["znimax"], cooper_a=_COOPER_A, cooper_b=_COOPER_B,
        p_r=p_r,
        z_r=(nor * gam(_RAIN_M6 + mu)
             * (math.pi * rho_w * nor * gam(_RAIN_M3 + mu) / 6.0) ** (-p_r)),
        p_s=p_s,
        z_s=mom_fac * (ams * ams) * gam(2.0 * bms + 1.0) * (ams * gam(bms + 1.0)) ** (-p_s),
        snow=dict(
            t0=t_melt, tc_max=g["n0s_tc_max"], tc_min=g["n0s_tc_min"], nnr=g["n0s_nnr"],
            mma=[g[f"mma{i}"] for i in range(1, 11)], mmb=[g[f"mmb{i}"] for i in range(1, 11)],
            zlog_10=g["zlog_10"], ageo_snow=ams, zn0s1=g["zn0s1"], zn0s2=g["zn0s2"],
            n0s_fac=g["n0s_fac"], n0s_lo=_N0S_LO, n0s_hi=_N0S_HI, n0s_max=_N0S_MAX,
            n0s_min=_N0S_MIN),
    )
    if igscp == 2:
        p_g = (2.0 * _BMG + 1.0) / (_BMG + 1.0)
        c.update(p_g=p_g, z_g=(mom_fac * (_AMG * _AMG) * _NOG * gam(2.0 * _BMG + 1.0)
                               * (_AMG * _NOG * gam(_BMG + 1.0)) ** (-p_g)))
    return c


def icon_compute_field_dbz_1mom(c, *, t, rho, q_cloud, q_rain, q_ice, q_snow, q_graupel=None,
                                igscpaer: int | None = None, n_cloud_s=None, n_cloud=None,
                                config: IconRadarReflectivityConfig = IconRadarReflectivityConfig()):
    """Z [mm^6/m^3] of ICON's one-moment schemes; ``c`` from :func:`icon_dbz_1mom_constants`.

    ``t`` [K], ``rho`` [kg/m^3], ``q_*`` [kg/kg] are ``[..., nlev]``.  Droplet number [1/kg]: the
    3-D ``n_cloud`` for ``igscpaer`` (ICON's icpl_aero_gscp) 2, else the surface value ``n_cloud_s``
    ``[...]``; when the selected one is absent, a constant droplet mass (diameter 20 um).
    ``config`` (static) holds the smoothing widths."""
    if "z_g" in c and q_graupel is None:
        raise ValueError("optional argument q_graupel needed for inwp_gscp = 2 but is not present!")
    sw, q_crit = _switches(config), c["q_crit"]
    melt = _ice_factor(sw, c, t)
    rho_c, rho_r, rho_i, rho_s = q_cloud * rho, q_rain * rho, q_ice * rho, q_snow * rho
    # cloud droplets: gamma distribution of the mass
    if igscpaer == 2:
        number = n_cloud
    else:
        number = None if n_cloud_s is None else n_cloud_s[..., None]
    x_c = c["x_c_fix"] if number is None else q_cloud / _max(sw, number, c["n_cloud_min"])
    on = sw.pres(rho_c >= q_crit, rho_c, q_crit)
    z = if_(on, c["z_fac_c"] * rho_c * x_c * _CONVFAC, 0.0)
    # rain: gamma distribution of the diameter
    on = sw.pres(rho_r >= q_crit, rho_r, q_crit)
    z_rain = c["z_r"] * _exp(c["p_r"] * _log(sw.safe(rho_r, on)))
    z = if_(on, z + z_rain * _CONVFAC, z)
    # cloud ice: all crystals have the same mass
    n_i = _min(sw, c["znimax"], c["cooper_a"] * _exp(c["cooper_b"] * (c["t_melt"] - t)))
    on = sw.pres(rho_i >= q_crit, rho_i, q_crit)
    z_ice = melt * c["mom_fac"] * rho_i * stable_div(rho_i, sw.safe(n_i, on))
    z = if_(on, z + z_ice * _CONVFAC, z)
    # snow: exponential distribution, N0 of Field et al. (2005)
    on = sw.pres(rho_s >= q_crit, rho_s, q_crit)
    zn0s = icon_snow_n0(sw, c["snow"], t, rho, q_snow, on)
    hlp = c["z_s"] * _exp((1.0 - c["p_s"]) * _log(zn0s))
    z_snow = hlp * _exp(c["p_s"] * _log(sw.safe(rho_s, on))) * melt
    z = if_(on, z + z_snow * _CONVFAC, z)
    if "z_g" in c:                      # graupel: exponential distribution with a constant N0
        rho_g = q_graupel * rho
        on = sw.pres(rho_g >= q_crit, rho_g, q_crit)
        z_grau = c["z_g"] * _exp(c["p_g"] * _log(sw.safe(rho_g, on))) * melt
        z = if_(on, z + z_grau * _CONVFAC, z)
    return z


def icon_dbz_2mom_constants(coefficients, *, rho_w: float = constants.rho_water,
                            rho_ice: float = constants.rho_ice_icon,
                            k_w: float = constants.K_w_icon, k_ice: float = constants.K_ice_icon,
                            t_melt: float = constants.T_freeze,
                            q_crit_radar: float = _Q_CRIT_RADAR) -> dict:
    """Constants of :func:`icon_compute_field_dbz_2mom`.

    ``coefficients`` is the flat dict of the two-moment setup: ``_icon_2mom_tables.COEFFICIENTS``
    (ICON's defaults, inwp_gscp 4) or ``two_moment_mcrph_init(...)["coefficients"]`` of the run; its
    ``<species>_coeffs_c_z`` is ICON's ``moment_gamma(<species>, 2)``.  The other defaults are what
    ICON's only caller passes."""
    c = _shared_constants(rho_w, rho_ice, k_w, k_ice, t_melt, q_crit_radar)
    for sp in _SPECIES:
        c.update({f"{sp}_x_min": coefficients[f"{sp}_x_min"],
                  f"{sp}_x_max": coefficients[f"{sp}_x_max"],
                  f"{sp}_z_fac": coefficients[f"{sp}_coeffs_c_z"] * c["mom_fac"]})
    c.update({k: coefficients[k] for k in ("rain_a_geo", "rain_b_geo")})
    c.update({k: coefficients[f"rain_coeffs_{k}"]
              for k in ("cmu0", "cmu1", "cmu2", "cmu3", "cmu4")})
    return c


def icon_compute_field_dbz_2mom(c, *, t, rho, q_cloud, q_rain, q_ice, q_snow, q_graupel, q_hail,
                                n_cloud, n_rain, n_ice, n_snow, n_graupel, n_hail,
                                luse_mu_dm_rain: bool, ql_graupel=None, ql_hail=None,
                                config: IconRadarReflectivityConfig = IconRadarReflectivityConfig()):
    """Z [mm^6/m^3] of ICON's two-moment scheme; ``c`` from :func:`icon_dbz_2mom_constants`.

    ``t`` [K], ``rho`` [kg/m^3], ``q_*`` [kg/kg] and ``n_*`` [1/kg] are ``[..., nlev]``; ``ql_*``
    [kg/kg] is the liquid water on graupel and hail (inwp_gscp 7).  ``luse_mu_dm_rain``: outside
    cloud water the rain shape follows the mu-D relation of Seifert (2008).  ``config`` (static)
    holds the smoothing widths."""
    sw, q_crit = _switches(config), c["q_crit"]
    if ql_graupel is not None and ql_hail is not None:
        q_graupel, q_hail = q_graupel + ql_graupel, q_hail + ql_hail
    q, x, on = {}, {}, {}
    for sp, mass, number in zip(_SPECIES,
                                (q_cloud, q_rain, q_ice, q_snow, q_graupel, q_hail),
                                (n_cloud, n_rain, n_ice, n_snow, n_graupel, n_hail)):
        # the two MAX(., 0) stay hard: their kinks do not reach Z (module docstring)
        q[sp] = fmax_gf10(mass, 0.0) * rho
        den, x_max = fmax_gf10(number, 0.0) * rho + _EPS2, c[f"{sp}_x_max"]
        if sw.diff:
            # Quotient at most 4 x_max, where the limits give exactly x_max at every legal width: this
            # maximum never reaches Z.  Without it the forward derivative of the quotient by a tiny number
            # can overflow in float32 (vote D1).
            den = jnp.maximum(den, q[sp] / (4.0 * x_max))
        x[sp] = _min(sw, _max(sw, stable_div(q[sp], den), c[f"{sp}_x_min"]), x_max)
        on[sp] = sw.pres(q[sp] >= q_crit, q[sp], q_crit)

    def term(sp):                       # one species, 0 below the threshold
        return c[f"{sp}_z_fac"] * q[sp] * if_(on[sp], x[sp], 0.0)

    z = term("cloud")
    z_fac_r = c["rain_z_fac"]
    if luse_mu_dm_rain:
        d_r = c["rain_a_geo"] * _exp(c["rain_b_geo"] * _log(x["rain"]))
        mu = rain_mue_dm_relation(c, d_r, None)
        # M6 M0 / M3^2 of a gamma distribution of the diameter with shape mu
        num = c["mom_fac"] * (mu + 6.0) * (mu + 5.0) * (mu + 4.0)  # coeff-ok: moment ratio
        in_cloud = sw.pres(q["cloud"] > q_crit, q["cloud"], q_crit)
        # infinite for a tuned shape mu = -1: masked where its weight is 0
        den = sw.safe((mu + 3.0) * (mu + 2.0) * (mu + 1.0), and_(on["rain"], not_(in_cloud)))
        z_fac_r = if_(in_cloud, z_fac_r, num / den)
    z = if_(on["rain"], z + z_fac_r * q["rain"] * x["rain"], z)
    melt = _ice_factor(sw, c, t)
    for sp in _SPECIES[2:]:
        z = z + term(sp) * melt
    return z * _CONVFAC
