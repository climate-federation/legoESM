"""ICON NWP solar zenith angle: ``pre_radiation_nwp_steps`` and ``pre_radiation_nwp``.

ORACLE.  ICON release-2026.10-public (7de853356c), ``src/atm_phy_schemes/mo_radiation.f90``
``pre_radiation_nwp_steps`` (:106-459) and ``pre_radiation_nwp`` (:461-762), compiled with
gfortran 10.2 ``-O0 -ffp-contract=off`` (``.physics-validator/icon_oracle/nwp_radheat_zenith``).
Line numbers below are in that file.

WHAT IT DOES.  :func:`icon_cos_zenith_interval` gives the radiation solver one cosine of
the solar zenith angle per column for the whole radiation interval: the root mean square
over the heating sub-steps at which the sun is up (``izenith`` 3, 4), or an idealised
value (``izenith`` 0, 1, 2, 5, 6), and the solar constant at the time of year.
:func:`icon_cos_zenith_heat` gives the instantaneous cosine at one heating step and,
for ``islope_rad`` 1 / 3, the cosine on the sloping surface and the horizon shading mask.
Declination, equation of time and Earth-Sun distance are ICON's Fourier series in the
day of year (:344-358 = :642-658).

This is ICON's arithmetic and evaluation order, bitwise equal to
the compiled routines on the banked call sequences (``RULES.md`` there) when ``sin`` /
``cos`` / ``asin`` / ``atan2`` are glibc's and XLA runs with ``--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp``; with XLA's own functions the last bits differ.

DO NOT WIRE THIS MODULE INTO A MODEL.  It is a SECOND solar geometry next to
``radiation/solar.py``, kept as a standalone kernel to compare with ICON.  A model run has one
orbit, shared by every solar-geometry consumer (``driver/orbit.py``); a lane that uses
``icon_radheat`` must take its zenith angle and insolation from that orbit.

SAVE STATE.  Both routines keep the day of the last series evaluation and the solar
constant computed then (the interval routine also the declination and the equation of
time), so the solar constant changes once per day.  The port carries that state
explicitly (:class:`IconZenithStepsCarry`, :class:`IconZenithHeatCarry`); the series is
evaluated at every call and selected with ``where``, which gives ICON's values and keeps
the calendar inputs traceable.

NO SMOOTHED SWITCH.  The selections (sun-up test ``> -1e-5``, floors 1e-3 and 0.05, slope
cosine below 1e-3 set to 0, horizon shading 0 / 1) depend on latitude, longitude, slope and
the calendar, never on the model state, so they stay exact (RULE 5, vote S4): smoothing them
would change the prescribed insolation.  Every derivative is finite.  At the poles ICON's
``SQRT(1 - sin(lat)**2)`` is the root of an exact zero with an infinite derivative; there
the derivative of the root is set to 0 (``safe_sqrt``, same value).

NOT PORTED.  The date arithmetic (experiment start + ``INT(1000 t)`` ms through libmtime):
the caller's calendar supplies ``(year, day_of_year, hour)``, the first two integers, at the times
given by :func:`icon_zenith_substep_times`.  More than one block and OpenACC lines do not apply.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10
from legoesm.core.profile_metrics import safe_sqrt

__physics_contract__ = {
    "summary": (
        "ICON NWP solar zenith angle (release-2026.10): cosine of the zenith angle averaged over the "
        "radiation interval or at one heating step, solar constant at the time of year, slope cosine "
        "and horizon shading mask. Prescribed forcing: a function of position and calendar only."
    ),
    "inputs": {
        "lat/lon/slope_angle/slope_azimuth": "rad", "horizon/zenithang": "deg", "tsi_radt": "W/m^2",
        "year/day_of_year": "1", "hour": "h (UTC)",
    },
    "outputs": {"cos_zenith/cos_zenith_slope/shading_mask": "1", "zsct": "W/m^2"},
    "sign_convention": (
        "cos_zenith > 0 = sun above the horizon; the heating-step value is negative at night, the "
        "interval mean returns cosmu0_dark there. shading_mask 0 = shaded, 1 = not. lon positive east."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c src/atm_phy_schemes/mo_radiation.f90 "
        "pre_radiation_nwp_steps (:106-459), pre_radiation_nwp (:461-762)"
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_radheat_zenith_oracle.py: bitwise vs the compiled oracle; "
        "tests/atmosphere/test_icon_radheat_zenith_smooth.py: finite derivatives everywhere, check_grads, "
        "equinox noon cos(zenith) = cos(latitude), pole on 21 June = sin(23.44 deg)."
    ),
}

_sin = jnp.sin   # hooks: the oracle comparison swaps in glibc sin / cos / asin / atan2
_cos = jnp.cos
_asin = jnp.arcsin
_atan2 = jnp.arctan2

# --- mo_math_constants (the same doubles as ICON's; checked against the banked const_*) ---
_PI = math.pi
_RPI = 1.0 / math.pi
_RAD2DEG = 180.0 / math.pi
_HALF_CIRCLE_DEG = 180.0
_FULL_CIRCLE_DEG = 360.0
_HOURS_PER_DAY = 24.0
_INV_HOURS_PER_DAY = 1.0 / 24.0           # (1._wp/24._wp) of :633
_NOON_HOUR = 12.0
# --- Fourier series in the day of year (mo_radiation.f90:344-358 = :642-658) ---
_YEAR_REF = 1949
_YEAR_OFFSET = 0.681                      # [d]
_YEAR_DRIFT = 0.2422                      # [d/yr]
_YEAR_DAYS = 365.2422                     # [d]
# c0 + c1 cos(t) + c2 sin(t) + c3 cos(2t) + c4 sin(2t) (+ c5 cos(3t) + c6 sin(3t)), summed in this order
_EQUATION_OF_TIME = (0.000075, 0.001868, -0.032077, -0.014615, -0.040849)                 # zdtzgl [rad]
_DECLINATION = (0.006918, -0.399912, 0.070257, -0.006758, 0.000907, -0.002697, 0.001480)  # zdek [rad]
_DISTANCE_FACTOR = (1.000110, 0.034221, 0.001280, 0.000719, 0.000077)                     # zsocof [-]
# --- thresholds (mo_radiation.f90:272-273, :382-383, :404, :694) ---
_SUN_UP_MIN = -1.0e-5                     # a sub-step counts when cos(zenith) > -1e-5
_COS_ZENITH_SUM_MIN = 1.0e-3              # floor of cos(zenith) inside the mean square
_COS_ZENITH_MEAN_MIN = 0.05               # floor of the interval mean (izenith 4)
_COS_SLOPE_MIN = 1.0e-3                   # below it the slope cosine is set to 0

_IZENITH = (0, 1, 2, 3, 4, 5, 6)
_ISLOPE_RAD = (0, 1, 2, 3)


class IconZenithStepsCarry(NamedTuple):
    """SAVE variables of ``pre_radiation_nwp_steps`` (:133-135, :150)."""

    day_of_year: jnp.ndarray   # itaja_zsct_previous (0 before the first evaluation)
    zsct: jnp.ndarray          # zsct_save [W/m2]
    eq_time: jnp.ndarray       # zdtzgl [rad]
    sin_dec: jnp.ndarray       # zdeksin
    cos_dec: jnp.ndarray       # zdekcos


class IconZenithHeatCarry(NamedTuple):
    """SAVE variables of ``pre_radiation_nwp`` (:507-508)."""

    day_of_year: jnp.ndarray   # itaja_zsct_previous
    zsct: jnp.ndarray          # zsct_save [W/m2]


class IconZenithHeatOutput(NamedTuple):
    """``None`` = ICON leaves the field unwritten for these settings."""

    cos_zenith: jnp.ndarray                 # [..] zsmu0
    zsct: jnp.ndarray | None                # [] solar constant at the time of year [W/m2]
    cos_zenith_slope: jnp.ndarray | None    # [..] cosmu0_slp
    shading_mask: jnp.ndarray | None        # [..] 0 = shaded by the horizon, 1 = not
    carry: IconZenithHeatCarry


def icon_zenith_steps_carry(dtype=float) -> IconZenithStepsCarry:
    """State before the first call: day 0; ICON's never-assigned reals are NaN here."""
    nan = jnp.asarray(jnp.nan, dtype)
    return IconZenithStepsCarry(jnp.asarray(0, jnp.int32), nan, nan, nan, nan)


def icon_zenith_heat_carry(dtype=float) -> IconZenithHeatCarry:
    return IconZenithHeatCarry(jnp.asarray(0, jnp.int32), jnp.asarray(jnp.nan, dtype))


def icon_zenith_substeps(inc_rad: float, inc_heat: float) -> int:
    """``NINT(p_inc_rad / p_inc_radheat)`` (:241, :322): nearest integer, ties away from zero."""
    r = float(inc_rad) / float(inc_heat)
    n = math.trunc(r)
    return n + (abs(r - n) >= 0.5) * (1 if r > 0 else -1)


def icon_zenith_substep_times(sim_time, inc_heat, nsteps: int):
    """Times [s] at which the zenith angle is evaluated: ``p_sim_time + (j - 0.5) p_inc_radheat``,
    j = 1..nsteps (:245, :326; :608 is ``nsteps = 1`` with the fast-physics step)."""
    return [sim_time + (float(j) - 0.5) * inc_heat for j in range(1, nsteps + 1)]


def icon_scm_center(lat_deg, lon_deg):
    """Single-column mode: the one site ``(lat_scm, lon_scm)`` in radians (:181-182, :539-540)."""
    return lat_deg * _PI / _HALF_CIRCLE_DEG, lon_deg * _PI / _HALF_CIRCLE_DEG


def _series(coef, ztho):
    out = coef[0]
    for n in range(1, len(coef) // 2 + 1):
        arg = ztho if n == 1 else float(n) * ztho
        out = out + coef[2 * n - 1] * _cos(arg) + coef[2 * n] * _sin(arg)
    return out


def orbit_angle(year, day_of_year, dtype):
    """``ztho`` [rad], the angle of the series: day of year corrected for the leap cycle
    (:344-345; ``(jj-1949)/4`` is an INTEGER division, truncated toward zero)."""
    jj = jnp.asarray(year - _YEAR_REF, dtype)
    ztwo = _YEAR_OFFSET + _YEAR_DRIFT * jj - jnp.trunc(jj / 4.0)
    return 2.0 * _PI * (jnp.asarray(day_of_year, dtype) - 1.0 + ztwo) / _YEAR_DAYS


def _need(routine, izenith, **args):
    missing = [k for k, v in args.items() if v is None]
    if missing:
        raise ValueError(f"{routine}: izenith={izenith} needs {missing}")


def _check_izenith(routine, izenith):
    if izenith not in _IZENITH:
        raise ValueError(f"{routine}: izenith must be one of {_IZENITH}, got {izenith!r}")


def _sun_up_mean_square(acc, n, z):
    """One sub-step of the mean square over the sub-steps with the sun up (:272-275, :382-385)."""
    up = z > _SUN_UP_MIN
    c = fmax_gf10(_COS_ZENITH_SUM_MIN, z)
    return jnp.where(up, acc + c * c, acc), n + up.astype(jnp.int32)


def icon_cos_zenith_interval(lat, lon, *, izenith, cosmu0_dark, tsi_radt, with_zsct, carry,
                             tsi_recalculated=None, cos_zenith_fixed=None, zenithang=None, year=None,
                             day_of_year=None, hour=None):
    """ICON ``pre_radiation_nwp_steps``, hard form: ``(zsmu0 [..], zsct or None, carry)``.

    lat, lon: cell centres [rad].  ``izenith`` (static, mo_radiation_config): 0 sun in the
    zenith; 1 / 2 perpetual equinox without diurnal cycle; 3 equinox with diurnal cycle;
    4 seasonal orbit with diurnal cycle; 5 radiative-convective equilibrium
    (``zenithang`` [deg]); 6 prescribed ``cos_zenith_fixed``.  ``cosmu0_dark``: value of
    the columns where the sun is never up; ``tsi_radt``: total solar irradiance [W/m2];
    ``with_zsct`` (static): ICON's ``PRESENT(zsct)``; ``tsi_recalculated`` (static):
    ICON's ``isolrad == 2``.  For izenith 3 / 4, ``hour`` (and ``year``, ``day_of_year``
    for 4) hold one value per sub-step, shape [nsteps] (see
    :func:`icon_zenith_substep_times`).
    """
    _check_izenith("icon_cos_zenith_interval", izenith)
    dt = lat.dtype
    zsct = tsi_radt
    if izenith == 0:                                                          # :190-200
        zsmu0, zsct = jnp.ones_like(lat), tsi_radt / 4.0
    elif izenith == 1:                                                        # :201-214
        zsmu0, zsct = _cos(lat), tsi_radt * _RPI
    elif izenith == 2:                                                        # :216-229
        zsmu0 = _cos(lat) * _RPI
    elif izenith == 5:                                                        # :423-437
        _need("icon_cos_zenith_interval", izenith, zenithang=zenithang)
        zsmu0 = jnp.broadcast_to(_cos(jnp.asarray(zenithang * _PI / _HALF_CIRCLE_DEG, dt)), lat.shape)
    elif izenith == 6:                                                        # :439-448
        _need("icon_cos_zenith_interval", izenith, cos_zenith_fixed=cos_zenith_fixed)
        zsmu0 = jnp.broadcast_to(jnp.asarray(cos_zenith_fixed, dt), lat.shape)
    else:
        acc, n = jnp.zeros_like(lat), jnp.zeros(lat.shape, jnp.int32)
        if izenith == 3:                                                      # :230-305
            _need("icon_cos_zenith_interval", izenith, hour=hour)
            for j in range(len(hour)):
                z = -(_cos(lat) * _cos(lon + hour[j] / _HOURS_PER_DAY * 2.0 * _PI))
                acc, n = _sun_up_mean_square(acc, n, z)
            mean = jnp.sqrt(acc / jnp.maximum(n, 1).astype(dt))
        else:                                                                 # :309-419
            _need("icon_cos_zenith_interval", izenith, hour=hour, year=year, day_of_year=day_of_year,
                  tsi_recalculated=tsi_recalculated)
            prev, zsct_save, eq_time, sin_dec, cos_dec = carry
            sinphi = _sin(lat)
            cosphi = safe_sqrt(1.0 - sinphi * sinphi)
            zsct_h, n_zsct = jnp.zeros((), dt), jnp.zeros((), jnp.int32)
            for j in range(len(hour)):
                day = jnp.asarray(day_of_year[j], prev.dtype)                 # the carry keeps its dtype
                new_day = (day != prev) | tsi_recalculated                    # :341
                prev = jnp.where(new_day, day, prev)
                ztho = orbit_angle(year[j], day_of_year[j], dt)
                zdek = _series(_DECLINATION, ztho)
                eq_time = jnp.where(new_day, _series(_EQUATION_OF_TIME, ztho), eq_time)
                sin_dec = jnp.where(new_day, _sin(zdek), sin_dec)
                cos_dec = jnp.where(new_day, _cos(zdek), cos_dec)
                if with_zsct:                                                 # :356-361
                    new = _series(_DISTANCE_FACTOR, ztho) * tsi_radt
                    zsct_save = jnp.where(new_day, new, zsct_save)
                    zsct_h = jnp.where(new_day, zsct_h + new, zsct_h)
                    n_zsct = n_zsct + new_day.astype(jnp.int32)
                zeit0 = _PI * (hour[j] - _NOON_HOUR) / _NOON_HOUR + eq_time
                z = sin_dec * sinphi + cos_dec * cosphi * _cos(zeit0 + lon)
                acc, n = _sun_up_mean_square(acc, n, z)
            # the mean is limited to 0.05 "to avoid numerical trouble along the day-night boundary" (:402-404)
            mean = fmax_gf10(jnp.sqrt(acc / jnp.maximum(n, 1).astype(dt)), _COS_ZENITH_MEAN_MIN)
            zsct = jnp.where(n_zsct > 0, zsct_h / jnp.maximum(n_zsct, 1).astype(dt), zsct_save)   # :413-417
            carry = IconZenithStepsCarry(prev, zsct_save, eq_time, sin_dec, cos_dec)
        zsmu0 = jnp.where(n > 0, mean, cosmu0_dark)
    return zsmu0, (jnp.asarray(zsct, dt) if with_zsct else None), carry


def horizon_shading_mask(cos_zenith, sun_y, sun_x, horizon):
    """Mask of the direct beam (:703-715): 0 where the horizon angle below the sun [deg],
    interpolated linearly between the ``nhori`` sectors of ``horizon`` [.., nhori], is
    above the solar elevation; else 1.  ``sun_y``, ``sun_x``: the ATAN2 arguments of the
    solar azimuth."""
    nhori = horizon.shape[-1]
    zihor = float(int(_FULL_CIRCLE_DEG / nhori))                              # :667
    theta_sun = _asin(cos_zenith)
    phi_sun = _atan2(sun_y, sun_x)
    phi_sun = jnp.where(phi_sun < 0.0, phi_sun + 2.0 * _PI, phi_sun)
    deg = _RAD2DEG * phi_sun
    ii = jnp.minimum(nhori - 1, (deg / zihor).astype(jnp.int32))
    k = (ii + 1) % nhori

    def sector(i):
        return jnp.take_along_axis(horizon, i[..., None], axis=-1)[..., 0]
    zha_sun = (sector(k) * (deg - zihor * ii.astype(deg.dtype))
               + sector(ii) * (zihor * (ii + 1).astype(deg.dtype) - deg)) / zihor
    return jnp.where(zha_sun > _RAD2DEG * theta_sun, 0.0, 1.0).astype(deg.dtype)


def icon_cos_zenith_heat(lat, lon, *, izenith, islope_rad, tsi_radt, with_zsct, carry, tsi_recalculated=None,
                         cos_zenith_fixed=None, zenithang=None, year=None, day_of_year=None, hour=None,
                         slope_angle=None, slope_azimuth=None, horizon=None) -> IconZenithHeatOutput:
    """ICON ``pre_radiation_nwp``, hard form, at ONE time (scalars ``year``,
    ``day_of_year``, ``hour``; izenith 3 needs ``hour``, 4 all three).

    ``islope_rad`` (static): 0 none; 1 slope cosine from ``slope_angle`` / ``slope_azimuth``
    [rad]; 3 also the shading mask from ``horizon`` [.., nhori] (deg); 2 was removed from
    ICON and leaves both slope outputs unwritten.  Other arguments as
    :func:`icon_cos_zenith_interval`.
    """
    _check_izenith("icon_cos_zenith_heat", izenith)
    if islope_rad not in _ISLOPE_RAD:
        raise ValueError(f"icon_cos_zenith_heat: islope_rad must be one of {_ISLOPE_RAD}, got {islope_rad!r}")
    dt = lat.dtype
    zsct, slope, shading = tsi_radt, None, None
    if izenith == 0:                                                          # :552-564
        zsmu0, zsct = jnp.ones_like(lat), tsi_radt / 4.0
    elif izenith == 1:                                                        # :565-577
        zsmu0, zsct = _cos(lat), tsi_radt / _PI
    elif izenith == 2:                                                        # :579-591
        zsmu0 = _cos(lat) * _RPI
    elif izenith == 6:                                                        # :593-604
        _need("icon_cos_zenith_heat", izenith, cos_zenith_fixed=cos_zenith_fixed)
        zsmu0 = jnp.broadcast_to(jnp.asarray(cos_zenith_fixed, dt), lat.shape)
    elif izenith == 3:                                                        # :624-637
        _need("icon_cos_zenith_heat", izenith, hour=hour)
        zsmu0 = -(_cos(lat) * _cos(lon + hour * _INV_HOURS_PER_DAY * 2.0 * _PI))
    elif izenith == 5:                                                        # :722-738
        _need("icon_cos_zenith_heat", izenith, zenithang=zenithang)
        zsmu0 = jnp.broadcast_to(_cos(jnp.asarray(zenithang * _PI / _HALF_CIRCLE_DEG, dt)), lat.shape)
    else:                                                                     # :640-720
        _need("icon_cos_zenith_heat", izenith, hour=hour, year=year, day_of_year=day_of_year,
              tsi_recalculated=tsi_recalculated)
        ztho = orbit_angle(year, day_of_year, dt)
        zdek = _series(_DECLINATION, ztho)
        zeit0 = _PI * (hour - _NOON_HOUR) / _NOON_HOUR + _series(_EQUATION_OF_TIME, ztho)
        sin_dec, cos_dec = _sin(zdek), _cos(zdek)
        if with_zsct:                                                         # :653-662
            prev, zsct_save = carry
            day = jnp.asarray(day_of_year, prev.dtype)                        # the carry keeps its dtype
            new_day = (day != prev) | tsi_recalculated
            zsct = jnp.where(new_day, _series(_DISTANCE_FACTOR, ztho) * tsi_radt, zsct_save)
            carry = IconZenithHeatCarry(jnp.where(new_day, day, prev), zsct)
        sinphi = _sin(lat)
        cosphi = safe_sqrt(1.0 - sinphi * sinphi)
        zeitrad = zeit0 + lon
        czra = _cos(zeitrad)
        zsmu0 = sin_dec * sinphi + cos_dec * cosphi * czra
        if islope_rad in (1, 3):                                              # :683-696
            _need("icon_cos_zenith_heat", izenith, slope_angle=slope_angle, slope_azimuth=slope_azimuth)
            szra = _sin(zeitrad)
            csang, ssang = _cos(slope_angle), _sin(slope_angle)
            csazi, ssazi = _cos(slope_azimuth), _sin(slope_azimuth)
            slope = (sin_dec * (sinphi * csang + cosphi * csazi * ssang)
                     + cos_dec * (cosphi * czra * csang - sinphi * czra * csazi * ssang - szra * ssazi * ssang))
            slope = jnp.where(slope < _COS_SLOPE_MIN, 0.0, slope)
        if islope_rad == 3:                                                   # :700-717
            _need("icon_cos_zenith_heat", izenith, horizon=horizon)
            shading = horizon_shading_mask(zsmu0, -(cos_dec * _sin(zeitrad)),
                                           cosphi * sin_dec - sinphi * cos_dec * czra, horizon)
    if islope_rad <= 1:                                                       # :750-751
        shading = jnp.ones_like(lat)
    if islope_rad == 0:
        slope = jnp.zeros_like(lat)
    return IconZenithHeatOutput(zsmu0, jnp.asarray(zsct, dt) if with_zsct else None, slope, shading, carry)
