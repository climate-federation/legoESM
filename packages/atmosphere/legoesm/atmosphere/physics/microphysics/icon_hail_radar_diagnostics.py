"""ICON NWP output diagnostics of hydrometeors, hail and radar reflectivity.

ORACLE.  ICON release-2026.10-public (7de853356c) ``src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90``, compiled with
gfortran 10.2 ``-O0 -ffp-contract=off``; harness, banked fixtures, translation rules (H1 to H19) and votes:
``.physics-validator/icon_oracle/nwp_opt_diag_hail_radar/`` (RULES.md).

WHAT.  Diagnostics for output: nothing feeds back on the model state, and nothing calls this module yet.  One function per
ICON routine, named ``icon_`` + ICON's name:

* water: ``compute_field_twater`` (:1843, with ``calc_qsum``) column water, ``compute_field_q_sedim`` (:1955) precipitating
  mass, ``compute_field_tcond_max`` (:2234) largest column condensate, whole column and colder than -10 degC;
* radar: ``compute_field_dbz3d_lin`` (:4088) chooses and calls ``icon_radar_reflectivity``; ``compute_field_dbzcmax`` (:4815)
  column maximum, ``compute_field_dbz850`` (:4879) value at a given level, ``compute_field_dbzlmx`` (:4949) maximum in a layer
  above ground, ``compute_field_echotop`` (:5022) and ``compute_field_echotopinm`` (:5132) pressure and height of the echo top;
* hail: ``compute_hail_statistics`` (:5498) of the five embryos of hailcast, ``compute_field_dmean_2mom`` (:6392) mean
  diameter of a two-moment species, ``compute_field_dmhail_2mom_surf`` (:6517) of hail on the lowest level,
  ``compute_field_demaxhail_2mom_surf`` (:6593) estimated largest diameter, ``compute_field_kef_2mom_surf`` (:6700) kinetic energy
  flux of hail.

Arrays are ``[..., nlev]``, half levels ``[..., nlev + 1]``, level 0 = model top; heights and ``w`` are positive upwards,
reflectivity is linear [mm^6/m^3], echo-top thresholds are in dBZ.  ``kstart_moist`` (static) is the highest level with
moisture, 0-based (ICON's ``kstart_moist`` minus 1).  A condensate the run does not have is ``None``.

HARD FORM.  ``config = IconHailRadarConfig(**ICON_HAIL_RADAR_HARD_LIMIT)`` (all widths 0): every IF on the state is a ``where``.
With x64, ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc's exp / log it is bitwise the compiled
ICON on every banked number (``port/compare_port.py``); with XLA's own functions and flags the largest relative difference is
1.4e-14 for the reflectivity and 4e-16 for the rest, except for an echo exactly at a threshold (below) and for the spread of five
equal embryos: for five of 7.3 ICON has 0 and the port under jit 1e-15 (1.4e-16 of the largest embryo).
:func:`icon_compute_field_dbz3d_lin` has no switch of its own: its ``config`` is that of ``icon_radar_reflectivity``, whose default is
smooth too; ICON's hard form is ``IconRadarReflectivityConfig(**ICON_RADAR_REFLECTIVITY_HARD_LIMIT)``.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, vote E).  A test ``x >= limit`` is a weight that is exactly 1 on ICON's side, the tie
included, and falls to 0 over a band on the other side, as a C1 step.  Outside the bands the default is ICON's number.

KNOWN DIFFERENCES from ICON at the default widths.  Largest gap of each switch in the banked calls and, inside the bands, at the
synthetic points of ``port/smooth_gaps.py``; every gap is stored in ``tests/atmosphere/icon_hail_radar_smooth_gaps.json``.

* ``comparison_rel_width`` (0.01), thresholds.  A level whose reflectivity is up to 2 % (0.09 dB) below an echo-top threshold is an echo
  top in part, with its own height: the result is the mean over the partly reached levels, and with a valid stored value if no level
  reaches the threshold fully.  So a thin echo high above a storm, or above the stored value, moves the echo top by up to the distance
  between the two: 204 hPa and 1.9 km in the banked ties, 161 m in the random columns; a quarter of a band below the threshold 193 hPa
  and 2.9 km of 229 hPa and 3.5 km above a storm, 337 hPa and 4.6 km of 400 hPa and 5.5 km above a stored value.  An echo just above
  the threshold: 0.17 hPa, 2.2 m; the level above the first one searched just below it: 0.17 hPa, 2.7 m.
  The largest hail diameter is ICON's number times three such weights (hail rate, number, energy flux), 0 to 3.7 cm where ICON has 0.
  ``Z^0.66666`` has an infinite slope at Z = 0; below 1 % of the threshold it is a C1 bridge from 0: 0.28 hPa, 4.4 m.
* ``limiter_rel_width`` (0.01), MAX and MIN.  A new value takes over from the stored one while it exceeds it by 0 to 2 %.  The result never
  decreases, never passes the true maximum and lacks at most 0.53 % of it, however often it is applied: 0.010 of 2 kg/m^2 of
  condensate, 2.3 hPa and 32 m of echo top, 0.5 % of a column maximum or of the largest embryo.  Limits of the mean particle mass: 0.08 %
  of a hail diameter, 0.13 % of the energy flux.  ICON's mean mass jumps from its largest to its smallest value where a particle
  number falls below -1e-20 with a positive mass (the other way with a negative mass); the default spreads this over the negative
  numbers down to -0.01 q / x_max, where it differs by up to the whole range (hail: 0.2 mm to 2.3 cm).  No number >= 0 is affected.
* ``temperature_width_K`` (0.1 K), -10 degC.  A layer up to 0.1 K warmer counts in part for the cold condensate: up to its whole mass,
  1.0 kg/m^2 in the random columns, 13.5 kg/m^2 in the thick layers of the bank's threshold test.
* ``downdraught_width_m_s`` (0.1 m/s), MIN(w, 0) in the impact speed of the hail: at most 0.003 m/s, 0.08 % of the energy flux.

NOT SMOOTH.  Whether an echo top is missing: a missing stored value is a flag and never mixed with a height or pressure, so the result
jumps from missing to a value where the first level comes within the band of the threshold.  The wind speed and the standard deviation of the
embryos keep ICON's value and their corner at 0, with the derivative 0 there.  A relative band is empty where both numbers are 0: the
larger of a stored 0 and a new value has the slope 1 from 0 on and 0 for a negative new value (a slightly negative mass, or an echo top
below sea level after one at exactly 0 m), and a hail threshold set to 0 is a hard test, which only negative values fail.  At the first
level searched, if it and the level above are both exactly at the threshold, the interpolation is 0/0 as in ICON: the result stays
between the two levels.  A mean mass of no particles with no mass (q and n near 0) depends on their ratio.  Bounds on heights are
exact: heights are fixed fields.

As in ICON:

* the kinetic energy flux multiplies by the mass of hail per kg of air, not per m^3, so it lacks the density its unit
  W/m^2 needs;
* the search for an echo top starts at ``kstart_moist``, at the earliest one level below the model top; the level above the
  first one searched is not tested: if the echo reaches the threshold on both, the result is that level above;
* the droplet numbers ``cloud_num`` and ``acdnc`` are per m^3 (``mo_nwp_phy_types.f90:92-94``) but the reflectivity takes them
  for numbers per kg: the mean droplet mass, and with it the reflectivity of the cloud water, lacks a factor rho.  Pass
  them per m^3 to get ICON's result;
* an echo exactly at a threshold can fall in either arm of the interpolation, which differ by up to one layer: the threshold
  is transformed with ``pow``, the reflectivity with ``exp`` and ``log``, and the last bit decides;
* the -10 degC of the condensate is the single-precision 263.15 (263.1499938964844 K).

Not as in ICON, outside its range of use: a NaN in a column passes to the maxima (ICON's running MAX can drop it) and, at the
default widths, through the thresholds (for ICON a NaN is below them); without a level to search, max(``kstart_moist``, 1) >= nlev,
the echo tops stop with an error (ICON returns the stored values).

Not ported: the EMVORADO arms of ``compute_field_dbz3d_lin``; the block and column loops.  The five diameters of hailcast
(``compute_field_dhail``) are an input here; ``icon_hailcast.py`` computes them.  ICON leaves the reflectivity above
``kstart_moist`` undefined, here it is 0.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics._icon_2mom_setup_ext import (
    particle_diameter,
    particle_meanmass,
    setup_diag_coeffs,
)
from legoesm.atmosphere.physics.microphysics.icon_graupel import icon_1mom_coefficients
from legoesm.atmosphere.physics.microphysics.icon_radar_reflectivity import (
    IconRadarReflectivityConfig,
    icon_compute_field_dbz_1mom,
    icon_compute_field_dbz_2mom,
    icon_dbz_1mom_constants,
    icon_dbz_2mom_constants,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS,
    Switches,
    and_,
    fmax_gf10,
    fmin_gf10,
    if_,
    is_bool,
    nonzero,
    not_,
)
from legoesm.core.profile_metrics import safe_sqrt_nan
from legoesm.core.smooth import max_c1, positive_part_c1, stable_div, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON NWP (release-2026.10 mo_opt_nwp_diagnostics) output diagnostics of hydrometeors, hail and radar reflectivity: "
        "column water and condensate, column and layer maxima of the reflectivity, echo tops, mean and largest hail diameter, "
        "kinetic energy flux of hail."
    ),
    "inputs": {
        "rho": "kg/m^3", "dz/z_mc/z_ifc": "m", "temp/t": "K", "pres": "Pa", "q*": "kg/kg", "n*": "1/kg", "cloud_num/acdnc": "1/m^3",
        "u/v/w": "m/s", "dbz3d_lin": "mm^6/m^3 (linear)", "dbzthresh": "dBZ", "hail_gsp_rate": "kg/m^2/s", "kef_hail_s": "W/m^2",
        "tcond_max/tcond10_max": "kg/m^2 (stored)", "echotop_p": "Pa (stored)", "echotop_z": "m (stored)", "dhail": "any length unit",
    },
    "outputs": {
        "twater/tcond_max/tcond10_max": "kg/m^2", "q_sedim": "kg/kg", "dbz3d_lin/dbz_cmax/dbz_850/dbzlmx": "mm^6/m^3 (linear)",
        "echotop_p": "Pa", "echotop_z": "m above sea level", "dmean/dmhail/demaxhail": "m", "hail statistics": "unit of dhail",
        "kef": "W/m^2 per unit of rho (ICON omits the density)",
    },
    "sign_convention": (
        "Heights and w positive upwards, level 0 = model top; the energy flux is positive downwards, onto the surface.  "
        "Diagnostics: no tendency, no prognostic state is changed."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_opt_nwp_diagnostics.f90; Seifert and Beheng (2006) particle distributions",
    "idealized_test": (
        "tests/atmosphere/test_icon_hail_radar_diagnostics_oracle.py: bitwise vs the compiled oracle at the hard limit (gfortran 10.2 -O0, "
        "glibc exp/log hooks, XLA ISA SSE4_2, algsimp off); echo top between two levels; the energy flux as the integral over the "
        "mass distribution.  test_icon_hail_radar_diagnostics_smooth.py: RULE 5 stored gaps; check_grads."
    ),
}

__param_spec__ = {
    "IconHailRadarConfig": {
        "scheme_key": "atm.diag.IconHailRadarConfig",
        "params": {},
        "excluded": {
            "tune_fac": "ICON namelist setting of an output diagnostic; nothing calls the module yet (vote E11)",
            "prhthresh": "ICON namelist setting of an output diagnostic; nothing calls the module yet (vote E11)",
            "kefthresh": "ICON namelist setting of an output diagnostic; nothing calls the module yet (vote E11)",
            "qnhthresh": "ICON namelist setting of an output diagnostic; nothing calls the module yet (vote E11)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote E11)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote E11)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote E11)",
            "downdraught_width_m_s": "RULE 5 smoothing width (numerics), not trainable (vote E11)",
        },
    },
}

# --- compute_field_tcond_max ---
_T_COLD = float(np.float32(263.15))     # [K] ICON's literal has no kind: single precision (:2260)
# --- compute_field_dbz3d_lin: values of icpl_aero_gscp with a droplet number from the aerosol, per one-moment scheme ---
_AEROSOL_SWITCHES = {1: (1, 2, 3), 2: (1, 2), 3: (1, 2, 3)}
_AEROSOL_3D = 2                         # icpl_aero_gscp with the three-dimensional droplet number
_TWO_MOMENT = (4, 5, 6, 7, 8)
_LIQUID_ON_ICE = 7                      # the scheme with prognostic liquid on graupel and hail
# --- echo tops: Z^(2/3), about a rain rate, is interpolated ---
_DBZ_BASE, _DBZ_FACTOR = 10.0, 0.1
_RATE_EXPONENT = 0.66666
_ECHO_EPS = 1.0e8                       # times TINY: keeps LOG(Z) finite [mm^6/m^3]
_MISSING = -999.0                       # initial value of the stored echo tops (mo_nwp_phy_state.f90:6110, 6135)
# --- compute_field_kef_2mom_surf (PARAMETERs :6722-6723; levels counted from the end of the array) ---
_TUNE_V_H = 0.2                         # share of the horizontal wind in the impact speed
_TUNE_V_V = 0.2                         # share of a downdraught in the impact speed
_K_WIND = -3                            # u and v: full level nlev - 2
_K_W = -6                               # w: half level nlev - 4 of nlev + 1

_exp, _log = jnp.exp, jnp.log           # hooks: the oracle comparison swaps in glibc's


class IconHailRadarConfig(NamedTuple):
    """What ICON's namelist sets for the hail diagnostics (defaults: ``mo_nwp_tuning_nml.f90:623-627``)."""
    tune_fac: float = 1.6               # largest over mean-mass hail diameter [1]
    prhthresh: float = 5.0e-4           # no largest diameter below this hail rate [kg/m^2/s]
    kefthresh: float = 1.5e-1           # ... below this kinetic energy flux [W/m^2]
    qnhthresh: float = 1.5e-2           # ... below this number density [1/m^3]
    lwindeffect: bool = False           # wind and downdraught add to the impact speed
    # --- RULE 5 smoothing widths, 0 = ICON's hard switch ---
    comparison_rel_width: float = 0.01  # echo and hail thresholds: C1 step over width*(|a|+|b|) below the threshold
    limiter_rel_width: float = 0.01     # MAX, MIN, limits of the mean particle mass: C1 band width*(|a|+|b|)
    temperature_width_K: float = 0.1    # T <= -10 degC: C1 step over this many K above it
    downdraught_width_m_s: float = 0.1  # MIN(w, 0) of the impact speed: C1 over this many m/s


ICON_HAIL_RADAR_WIDTH_FIELDS = ("comparison_rel_width", "limiter_rel_width", "temperature_width_K", "downdraught_width_m_s")
ICON_HAIL_RADAR_HARD_LIMIT = dict.fromkeys(ICON_HAIL_RADAR_WIDTH_FIELDS, 0.0)     # config._replace(**this): ICON


def _switches(config) -> Switches:
    widths = {k: getattr(config, k) for k in ICON_HAIL_RADAR_WIDTH_FIELDS}
    for k, v in widths.items():
        validate_smoothing_width(f"IconHailRadarConfig.{k}", v)
        # above 1 a level without echo would count as partly at the threshold, and a stored 0 would not take a new value
        if k.endswith("_rel_width") and v > 1.0:
            raise ValueError(f"IconHailRadarConfig.{k} must be <= 1, got {v!r}")
    return Switches(dict.fromkeys(SWITCH_WIDTH_FIELDS, 0.0) | widths)


def _visible(weight, x):
    """The step of a NaN is 0: in the smooth form a NaN ``x`` makes its weight NaN instead."""
    return weight if is_bool(weight) else jnp.where(jnp.isnan(x), x, weight)


def _at_least(sw, x, limit):
    """The test ``x >= limit``: a bool, or the weight that is 1 from ``limit`` on and 0 below the band."""
    return _visible(sw.le("comparison_rel_width", x >= limit, limit - x, limit + jnp.abs(x)), x)


def _larger(sw, stored, new):
    """MAX of a stored value and a new one, call after call or level after level.  The C1 form never decreases and never passes
    the true maximum (as ``icon_slowphys_interface``); between two zeros it is the new one, as in ICON; a NaN stays visible."""
    if sw.w["limiter_rel_width"] == 0:
        return fmax_gf10(stored, new)
    scale = jnp.abs(new) + jnp.abs(stored)
    rises = sw.gt("limiter_rel_width", new > stored, new - stored, scale)
    return jnp.where((scale == 0.0) | jnp.isnan(new), new, if_(rises, new, stored))


def _maximum(sw, x, start):
    """MAX over the last axis, from ``start``."""
    if sw.w["limiter_rel_width"] == 0:
        return jnp.max(x, axis=-1, initial=start)
    return _fold(lambda top, level: _larger(sw, top, level), jnp.full_like(x[..., 0], start), x)


# ------------------------------------------------------------------------------------------ levels
def _fold(f, start, x):
    """``f(result so far, x(k))`` over the last axis from index 0, as ICON's loops."""
    return jax.lax.scan(lambda total, level: (f(total, level), None), start, jnp.moveaxis(x, -1, 0))[0]


def _ordered_sum(x):
    """Sum in the order of the levels (``jnp.sum`` may add in another one)."""
    return _fold(jnp.add, jnp.zeros_like(x[..., 0]), x)


def _from_level(x, k):
    """``x`` from level ``k`` down, 0 above."""
    return jnp.where(jnp.arange(x.shape[-1]) >= k, x, 0.0)


def _at(x, k):
    return jnp.take_along_axis(x, k[..., None], axis=-1)[..., 0]


def _add(first, *others):
    """Left to right, without the condensates the run does not have."""
    for x in others:
        if x is not None:
            first = first + x
    return first


# ------------------------------------------------------------------------------------------ water
def icon_compute_field_twater(*, rho, dz, qv, condensates, kstart: int = 0, kstart_moist: int = 0):
    """Column water [kg/m^2]: vapour from level ``kstart`` down, all ``condensates`` from the lower of ``kstart`` and
    ``kstart_moist`` down.

    ``rho`` [kg/m^3], ``dz`` [m], ``qv`` and the sequence ``condensates`` [kg/kg], the latter in ICON's tracer order (the
    order of the sum)."""
    q = _from_level(_add(0.0, *condensates), max(kstart_moist, kstart)) + qv
    return _ordered_sum((rho * q * dz)[..., kstart:])


def icon_compute_field_q_sedim(*, qr, qs=None, qg=None, qh=None, kstart_moist: int = 0):
    """Rain, snow, graupel and hail together [kg/kg]."""
    return _from_level(_add(qr, qs, qg, qh), kstart_moist)


def icon_compute_field_tcond_max(*, rho, dz, temp, qc, qr, qi=None, qs=None, qg=None, qh=None, tcond_max=None,
                                 tcond10_max=None, kstart_moist: int = 0, config: IconHailRadarConfig = IconHailRadarConfig()):
    """The larger of the stored maximum and the present column condensate [kg/m^2]: ``(tcond_max, tcond10_max)``, the
    second one from the levels colder than -10 degC only.  A stored maximum that is ``None`` is not computed."""
    if tcond_max is None and tcond10_max is None:
        raise ValueError("compute_field_tcond_max: at least one of tcond_max and tcond10_max must be given")
    sw, layer = _switches(config), (rho * _add(qc + qr, qi, qs, qg, qh) * dz)[..., kstart_moist:]
    if tcond_max is not None:
        tcond_max = _larger(sw, tcond_max, _ordered_sum(layer))
    if tcond10_max is not None:
        temp = temp[..., kstart_moist:]
        cold = _visible(sw.tle(temp <= _T_COLD, temp - _T_COLD), temp)
        tcond10_max = _larger(sw, tcond10_max, _ordered_sum(if_(cold, layer, 0.0)))
    return tcond_max, tcond10_max


# ------------------------------------------------------------------------------------------ radar reflectivity
def icon_dbz3d_lin_constants(inwp_gscp: int, setup) -> dict:
    """Constants of :func:`icon_compute_field_dbz3d_lin`.

    ``setup``: for ``inwp_gscp`` 1, 2, 3 the run's one-moment configuration, for 4 to 8 the coefficients of the run's
    two-moment setup (see :func:`icon_dbz_1mom_constants`, :func:`icon_dbz_2mom_constants`)."""
    if inwp_gscp in _AEROSOL_SWITCHES:
        number = icon_1mom_coefficients(setup, igscp=inwp_gscp)["cloud_num"]     # get_cloud_number
        return {**icon_dbz_1mom_constants(setup, igscp=inwp_gscp), "cloud_num": number}
    if inwp_gscp in _TWO_MOMENT:
        return icon_dbz_2mom_constants(setup)
    raise ValueError(f"dbz3d-computation not available for this microphysics scheme: inwp_gscp = {inwp_gscp!r}, not 1 to 8")


def _needed(inwp_gscp, **arrays):
    missing = [name for name, x in arrays.items() if x is None]
    if missing:
        raise ValueError(f"compute_field_dbz3d_lin: inwp_gscp = {inwp_gscp} needs {', '.join(missing)}")
    return arrays


def icon_compute_field_dbz3d_lin(c, *, inwp_gscp: int, t, rho, icpl_aero_gscp: int = 0, cloud_num=None, acdnc=None,
                                 ql_graupel=None, ql_hail=None, kstart_moist: int = 0,
                                 config: IconRadarReflectivityConfig = IconRadarReflectivityConfig(), **fields):
    """Radar reflectivity [mm^6/m^3] of ICON's microphysics scheme ``inwp_gscp``; ``c`` from :func:`icon_dbz3d_lin_constants`.

    ``fields``: the other arguments of :func:`icon_compute_field_dbz_1mom` (schemes 1, 2, 3: ``q_cloud``, ``q_rain``, ``q_ice``,
    ``q_snow``, for 2 also ``q_graupel``) or :func:`icon_compute_field_dbz_2mom` (4 to 8: masses and numbers of the six species
    and ``luse_mu_dm_rain``; ``ql_graupel`` and ``ql_hail`` count for scheme 7 only).  One-moment droplet number: ICON's
    constant, or with aerosol coupling the surface value ``cloud_num`` ``[...]`` or, for ``icpl_aero_gscp`` = 2, ``acdnc``,
    both per m^3 (module docstring).  ``config``: the smoothing widths of the reflectivity, not 0 by default."""
    if inwp_gscp in _AEROSOL_SWITCHES:
        number = jnp.full(t.shape[:-1], c["cloud_num"], t.dtype)
        if icpl_aero_gscp in _AEROSOL_SWITCHES[inwp_gscp]:
            number = _needed(inwp_gscp, cloud_num=cloud_num)["cloud_num"]
        if icpl_aero_gscp == _AEROSOL_3D:
            _needed(inwp_gscp, acdnc=acdnc)
        z = icon_compute_field_dbz_1mom(c, t=t, rho=rho, igscpaer=icpl_aero_gscp, n_cloud_s=number, n_cloud=acdnc,
                                        config=config, **fields)
    elif inwp_gscp in _TWO_MOMENT:
        if inwp_gscp == _LIQUID_ON_ICE:
            fields.update(_needed(inwp_gscp, ql_graupel=ql_graupel, ql_hail=ql_hail))
        z = icon_compute_field_dbz_2mom(c, t=t, rho=rho, config=config, **fields)
    else:
        raise ValueError(f"dbz3d-computation not available for this microphysics scheme: inwp_gscp = {inwp_gscp!r}, not 1 to 8")
    return _from_level(z, kstart_moist)


def icon_compute_field_dbzcmax(dbz3d_lin, kstart_moist: int = 0, config: IconHailRadarConfig = IconHailRadarConfig()):
    """Column maximum of the reflectivity [mm^6/m^3]."""
    return _maximum(_switches(config), dbz3d_lin[..., kstart_moist:], -jnp.finfo(dbz3d_lin.dtype).max)


def icon_compute_field_dbz850(dbz3d_lin, k850):
    """Reflectivity on the level ``k850`` ``[...]`` (0-based) of each column, ICON's level of 850 hPa: an input here as in ICON, which
    finds it once at the start (``mo_nwp_phy_init.f90:1333-1387``) and always sets a level of the model."""
    return _at(dbz3d_lin, k850)


def icon_compute_field_dbzlmx(dbz3d_lin, z_mc, z_ifc, z_agl_low: float, z_agl_up: float, kstart_moist: int = 0,
                              config: IconHailRadarConfig = IconHailRadarConfig()):
    """Largest reflectivity on the full levels between ``z_agl_low`` and ``z_agl_up`` [m above ground, inclusive]; 0 without
    such a level.  ``z_mc``, ``z_ifc``: heights of full and half levels above sea level [m]."""
    z_agl = z_mc - z_ifc[..., -1:]
    inside = (z_agl_low <= z_agl) & (z_agl <= z_agl_up)
    # skipped as in ICON: with a 0 instead, the levels outside would take the derivative of a layer without echo
    layer = jnp.where(inside, dbz3d_lin, -jnp.finfo(dbz3d_lin.dtype).max)[..., kstart_moist:]
    return _maximum(_switches(config), layer, 0.0)


def _echo_rate(z, threshold, width):
    """``Z^0.66666``.  Its slope is infinite at 0: the smooth form has a C1 bridge below ``width * threshold``."""
    power, eps = _RATE_EXPONENT, _ECHO_EPS * float(jnp.finfo(z.dtype).tiny)
    if width == 0:
        return _exp(power * _log(z + eps))
    b = width * threshold
    above, t = z >= b, jnp.clip(z / b, 0.0, 1.0)
    return jnp.where(above, _exp(power * _log(jnp.where(above, z, b))), b**power * t * t * (3.0 - power + (power - 2.0) * t))


def _first(reached):
    """The first level from the top that is ``reached``: how far there is one, and the function that takes a field there.  With
    weights the field is the mean over the partly reached levels, each with the weight that no level above it is reached."""
    if is_bool(reached):
        k = jnp.argmax(reached, axis=-1)
        return jnp.any(reached, axis=-1), lambda x: _at(x, k)
    not_yet = jnp.cumprod(1.0 - reached, axis=-1)
    share = reached * jnp.concatenate([jnp.ones_like(reached[..., :1]), not_yet[..., :-1]], axis=-1)
    total = jnp.sum(share, axis=-1)
    share = stable_div(share, jnp.where(total > 0.0, total, 1.0)[..., None])
    return total, lambda x: jnp.sum(share * x, axis=-1)


def _echo_top(sw, dbz3d_lin, x, dbzthresh, kstart_moist, to=lambda x: x, back=lambda x: x):
    """How far each threshold is reached (bool, or a weight 0 to 1), and ``x`` at the echo top: both ``[..., threshold]``.

    The highest level that reaches the threshold is found (``low``), then ``to(x)`` is interpolated linearly in
    Z^0.66666 between it and the level above (``high``); if that one reaches the threshold too, it is the echo top.  Smooth
    form: a level just below the threshold counts in part, with its own ``x``."""
    width, eps = sw.w["comparison_rel_width"], _ECHO_EPS * float(jnp.finfo(dbz3d_lin.dtype).tiny)
    first = max(kstart_moist, 1)
    x_low, x_high = x[..., first:], x[..., first - 1:-1]
    found, top = [], []
    for dbz in dbzthresh:
        threshold = _DBZ_BASE ** (_DBZ_FACTOR * dbz)
        rate = (threshold + eps) ** _RATE_EXPONENT
        reached, echo = _at_least(sw, dbz3d_lin, threshold), _echo_rate(dbz3d_lin, threshold, width)
        low, high = echo[..., first:], echo[..., first - 1:-1]
        if width == 0:
            between = divide = (low - high > eps) & (low >= rate) & (high < rate)
        else:
            between, divide = not_(reached[..., first - 1:-1]), high < rate
            low = max_c1(low, rate, 1.0 / (width * rate))
        # where it is not used, the interpolation returns x_low: extrapolated from two strong echoes, exp would overflow
        inner = to(x_low) + (to(x_high) - to(x_low)) / jnp.where(divide, high - low, 1.0) * jnp.where(divide, rate - low, 0.0)
        reach, take = _first(reached[..., first:])
        found.append(reach)
        top.append(take(if_(between, back(inner), x_high)))
    return jnp.stack(found, axis=-1), jnp.stack(top, axis=-1)


def _check_thresholds(stored, dbzthresh):
    if stored.shape[-1] != len(dbzthresh):
        raise ValueError(f"{stored.shape[-1]} stored echo tops for {len(dbzthresh)} thresholds")


def _update(found, stored, missing, top, best):
    """``best`` of stored and new where the threshold is reached.  A missing stored value is a flag: it is replaced by ``top``
    and never mixed with it."""
    return jnp.where(missing & nonzero(found), top, if_(found, best, stored))


def icon_compute_field_echotop(dbz3d_lin, pres, echotop_p, dbzthresh: tuple[float, ...], kstart_moist: int = 0,
                               config: IconHailRadarConfig = IconHailRadarConfig()):
    """Lowest pressure of the echo top so far [Pa], ``[..., threshold]``: the smaller of the stored ``echotop_p`` and the present
    one, which replaces a negative (missing) stored value.  Columns that do not reach a threshold keep the stored value.

    ``dbzthresh``: static thresholds [dBZ]; ``pres`` [Pa] is interpolated in its logarithm."""
    _check_thresholds(echotop_p, dbzthresh)
    sw = _switches(config)
    found, top = _echo_top(sw, dbz3d_lin, pres, dbzthresh, kstart_moist, _log, _exp)
    return _update(found, echotop_p, echotop_p < 0.0, top, -_larger(sw, -echotop_p, -top))


def icon_compute_field_echotopinm(dbz3d_lin, z_mc, echotop_z, dbzthresh: tuple[float, ...], kstart_moist: int = 0,
                                  config: IconHailRadarConfig = IconHailRadarConfig()):
    """Largest height of the echo top so far [m above sea level], ``[..., threshold]``: the larger of the stored ``echotop_z`` and the
    present one.  A missing stored value is -999 (ICON's initial value) or less."""
    _check_thresholds(echotop_z, dbzthresh)
    sw = _switches(config)
    found, top = _echo_top(sw, dbz3d_lin, z_mc, dbzthresh, kstart_moist)
    return _update(found, echotop_z, echotop_z <= _MISSING, top, _larger(sw, echotop_z, top))


# ------------------------------------------------------------------------------------------ hail
def icon_compute_hail_statistics(dhail, config: IconHailRadarConfig = IconHailRadarConfig()):
    """Largest, mean and sample standard deviation over the embryos ``dhail`` ``[..., embryo]`` of hailcast, in its unit."""
    sw, n = _switches(config), dhail.shape[-1]
    mean = _ordered_sum(dhail) / n
    deviation = dhail - mean[..., None]
    return (_maximum(sw, dhail, -jnp.finfo(dhail.dtype).max), mean,
            safe_sqrt_nan(_ordered_sum(deviation * deviation) / (n - 1)))


def _mean_diameter(particle, q, n, config):
    return particle_diameter(particle, particle_meanmass(particle, q, n, _switches(config)))


def icon_compute_field_dmean_2mom(particle, q, n, kstart_moist: int = 0, config: IconHailRadarConfig = IconHailRadarConfig()):
    """Diameter of the particle of mean mass [m] of one species of the two-moment scheme.

    ``particle``: its entry in ``_icon_2mom_tables.init_2mom_scheme(inwp_gscp, cfg)``; ``q`` [kg/kg], ``n`` [1/kg].  The mean
    mass q / (n + 1e-20) is limited to the range of the species, so a level without particles gets its smallest diameter, not
    0; 0 only above ``kstart_moist``."""
    return _from_level(_mean_diameter(particle, q, n, config), kstart_moist)


def icon_compute_field_dmhail_2mom_surf(hail, q_hail, n_hail, config: IconHailRadarConfig = IconHailRadarConfig()):
    """:func:`icon_compute_field_dmean_2mom` of hail on the lowest level."""
    return _mean_diameter(hail, q_hail[..., -1], n_hail[..., -1], config)


def icon_compute_field_demaxhail_2mom_surf(hail, *, q_hail, n_hail, rho, hail_gsp_rate, kef_hail_s,
                                           config: IconHailRadarConfig = IconHailRadarConfig()):
    """Estimated largest hail diameter at the surface [m]: ``tune_fac`` times the mean one where the hail rate ``hail_gsp_rate``
    [kg/m^2/s], the number density on the lowest level and the energy flux ``kef_hail_s`` [W/m^2] reach their thresholds, else 0."""
    sw = _switches(config)
    enough = and_(_at_least(sw, hail_gsp_rate, config.prhthresh), _at_least(sw, rho[..., -1] * n_hail[..., -1], config.qnhthresh),
                  _at_least(sw, kef_hail_s, config.kefthresh))
    return if_(enough, icon_compute_field_dmhail_2mom_surf(hail, q_hail, n_hail, config) * config.tune_fac, 0.0)


def icon_compute_field_kef_2mom_surf(hail, *, q_hail, n_hail, u=None, v=None, w=None,
                                     config: IconHailRadarConfig = IconHailRadarConfig()):
    """Kinetic energy flux of hail on a surface across its path, on the lowest level: 1/2 the integral of x (v_T + A)^3 N(x) dx over
    the particle mass x, as moments of the mass distribution.

    With ``config.lwindeffect`` the impact speed has the part A = 0.2 |v_h| - 0.2 min(w, 0) [m/s] from ``u``, ``v`` (full
    levels) and ``w`` (half levels) some levels above the ground; without it A = 0 and the winds are not used."""
    sw, moments, q = _switches(config), setup_diag_coeffs(hail), q_hail[..., -1]
    log_x = _log(particle_meanmass(hail, q, n_hail[..., -1], sw))
    b = hail["b_vel"]
    kef = moments["coeff_v3_kef_hail"] * q * _exp(3.0 * b * log_x)
    if config.lwindeffect:
        u, v, w, width = u[..., _K_WIND], v[..., _K_WIND], w[..., _K_W], config.downdraught_width_m_s
        # MIN(w, 0); hard: with the operands as gfortran emits them (banked/minmax_sites.txt)
        down = fmin_gf10(0.0, w) if width == 0 else -positive_part_c1(-w, 1.0 / width)
        a = _TUNE_V_H * safe_sqrt_nan(u * u + v * v) - _TUNE_V_V * down
        kef = (kef + a * moments["coeff_v2_kef_hail"] * q * _exp(2.0 * b * log_x)
               + a * a * moments["coeff_v1_kef_hail"] * q * _exp(b * log_x)
               + a * (a * a) * 0.5 * q)
    return kef
