"""Differentiable form of the WRF Thompson steps (``mp_physics=28`` and 8).

WRF reads its tables with whole-number indices and starts several processes at a
threshold, so the derivative of ice, cloud water and rain with respect to the dust number
``nifa``, the CCN number ``nwfa`` and the updraught ``w`` misses every jump.  This module
holds the smooth forms (default) and :data:`THOMPSON_HARD`, with which the step is WRF's
own.  ``mp_physics=8`` (no aerosols) uses the same forms; its fixed droplet and nuclei
numbers read the one entry WRF reads (:func:`fixed_numbers`).

Rules the forms follow
----------------------
* Only process RATES and the weight of a process are smoothed.  Each rate is one number
  that leaves one budget and enters another, and it is limited by what is available after
  the smoothing: mass, enthalpy and the number exchanged between droplets, aerosols and
  crystals close, and nothing becomes negative.
* A table is interpolated in the logarithm of its entries, linearly in the logarithms of
  its coordinates.  Where few drops freeze the entries are powers of content, number and
  ``E = exp(x) - 1``, so there the interpolation is exact and its slope has no steps.
* The freezing tables depend on temperature and dust only through
  ``x = -T_C - 3 + log10(N_IN)`` (WRF's ``k - T_adjust``).  The nodes are WRF's own entries
  at whole ``x`` = 1..48; between them the entries follow ``ln E(x)``.
* WRF ROUNDS temperature and droplet number to the nearest entry: the entry sits in the
  middle, no mean shift.  It TRUNCATES contents, intercepts, crystal numbers and ``N_IN``
  to the digit below, which makes them too small by a factor 1 to 2.  The smooth form
  moves all of them by one constant, 0.128 in ``ln`` (12 % less): the shift with which a
  decade of contents, spread evenly in its logarithm, keeps the MEAN content that WRF
  reads.  Slopes are not touched.  It also gives WRF's totals.  Frozen in one step, smooth
  / WRF, over all levels of the fixture sets ``points`` and ``points_guess``: cloud water
  1.00 and 1.01, droplets 1.02 and 1.06, rain water 1.01 and 0.97, rain drops 1.01 and 1.00
  (no shift: 1.08 to 1.17).  By temperature, 200 000 random levels drawn like them: cloud
  water and droplets 1.00 to 1.03 down to -25 C, up to 1.09 and 1.05 below -30 C; rain
  water 0.88 to 0.90 above -15 C, 0.94 at -20 C, 0.98 to 1.00 colder; rain drops 0.92 to
  1.03.
* Truncated uniform bins (diameters) are shifted by half a bin.
* Tests become C2 steps, minima, maxima and positive parts of the aerosol numbers C1.  All
  are exact outside their band and hard at width 0.
* The water budget closes (``close_water_budget``), level by level and in the column, where
  WRF's does not:

  - rain that collides with snow or cloud ice is ONE process with one extent: what the rain
    loses is what snow and graupel gain, and a limit scales the drop numbers with the
    masses.  WRF limits and scales the three masses one by one and makes water, up to
    2.8 kg/m^2 in one 60 s step of a deep column (7.7 % of its condensate);
  - falling water moves between levels that hold ``rho dz`` of dry air at the START of the
    step.  WRF divides the fluxes by the density after the heating of the step: up to
    0.14 kg/m^2 in one 300 s step;
  - settling takes at most the cloud water of a level out of it.  WRF has no such limit
    where w < 0.1 m/s: a 1 m level can lose several times its cloud water in 300 s.  What
    settles on the ground counts as rain with ``cloud_sed_to_rain=True`` (as the model
    calls the step); WRF does not count it;
  - traces below 1e-12 kg/kg of a species, which WRF deletes, evaporate.
* Rain meeting graupel reads its tables at the entry of its own spectrum
  (``own_graupel_entry``), not four rows further on as WRF does by a wrong index (module
  docstring of :mod:`.thompson_wrf`).  With WRF's index the last entry is kept where WRF
  reads past the end of the tables.

KNOWN DIFFERENCE to WRF at the default widths
---------------------------------------------
Stored for every column of the oracle fixture in
``tests/atmosphere/microphysics/oracle_fixtures/thompson_wrf_aerosol_smooth_gaps.json``
(``scripts/validate/oracle/thompson/make_smooth_gaps.py``).  In plain numbers, against the
compiled Fortran:

* One step of 60 or 300 s, 35 columns together: ice number +0.8 %, cloud water +-0.1 %,
  surface precipitation +0.8 % and -0.2 % (closed water budget and right rain-graupel
  entry).  Largest in one column: ice number +14 % (Arctic cloud at 249 K with 1e8 dust per
  kg), cloud water +18 % (0.0111 for 0.0095 kg/m^2 in a thin frontal cloud), precipitation
  +13 % (graupel falling through a melting layer; +3 % with WRF's table entry).
* 60 steps of 20 s, 8 columns: ice number +0.2 % together, +1.8 % at most; cloud water
  +5 %, +12 % at most (-0.4 % and 1 % with WRF's table entry); precipitation within 0.5 %
  in five columns, +8 % in a cold Arctic one (0.0135 for 0.0125 kg/m^2) and -10 % in the
  deep convective one (28.2 for 31.4 kg/m^2).  That last difference is the water WRF
  makes: with its own limits and table entry the column rains 31.4 kg/m^2.
* ``mp_physics=8``, one step (``thompson_wrf_smooth_gaps.json``), ten columns together at 300
  and 60 s: ice number +2.4 %, cloud water +0.5 % and +0.3 %, precipitation +3.0 % and 0.
  Largest in one column: 3.3 times WRF's ice number in a front with a deep layer at 24 % ice
  supersaturation (WRF nucleates from 25 % on, the smooth step from 22.5 %), precipitation
  +13 % (graupel falling through a melting layer; +3 % with WRF's table entry) and -1.7 %
  (drizzle).  Single levels with snow and with ice: equal to four digits.
* A cloud at the edge of vanishing (99 to 100 % evaporated or frozen out within the step)
  keeps 40 to 50 % less water than WRF: its last 5 % go smoothly.
* WRF activates droplets as soon as anything condenses, the smooth form fully from 1e-5 of
  the saturation vapour per step (ascent of about 0.5 mm/s with steps of 60 s).  A
  saturated cloud without ascent or cooling, 20 minutes: cloud water +1.3 %, droplets -3 %
  with steps of 20 s, -1.7 % and -25 % with steps of 40 s.

What WRF's own scheme gives a seeding study
-------------------------------------------
These are properties of the original, not of the smoothing, and are not widened here:

* Dust counts as at least 0.5 particles per cm^3 (at standard density; 3.9e5 per kg).  Below
  that more dust does nothing.  WRF's default profile lies above it (5e5 per kg aloft).
* New crystals form on dust at water supersaturation below 253.15 K or at 25 % ice
  supersaturation.  In a warmer cloud dust acts only through the freezing tables, and a
  frozen amount below 1e-12 kg/m^3 is dropped.  In a cloud at -15 to -19 C a change of the
  dust from 1e4 to 1e8 per kg changes the ice number of one 60 s step by 1.2e-6 of it in
  WRF, and by 5e-4 here, where the cloud top is just inside the band of the 253.15 K test.

Derivatives
-----------
The derivatives of ice number, cloud water and precipitation after 60 steps with respect
to dust, CCN and updraught equal finite differences to better than 1e-4 in the Arctic
fixture columns.  When the dust of a plume at the cloud top is varied over four decades
they follow WRF's own response to +-20 % dust with a median miss of 8 % (ice number, cloud
water) and 13 % (precipitation); the derivatives of WRF's hard form miss it by 37 %, 18 %
and have the wrong sign for the precipitation.

Switches on the paths of nwfa, nifa, nc and w (module_mp_thompson.F, v4.8.0)
----------------------------------------------------------------------------
Smooth here (line, variable, size of WRF's jump):

==========  =======================================  ===============================
2588        idx_IN, digit of the ice nuclei           freezing x 1.05 to x 1.35
2256        idx_tc, whole degree                      freezing x 2.7
2271, 2278  idx_c (digit), idx_n (7 % bins)           frozen cloud x 1.2 to x 4; 7 %
2319, 2332  idx_r, idx_r1 (digits)                    frozen rain x 1.2 to x 3.4;
                                                      x 1.1 to x 1.7
2595, 2607  rain, cloud > 1e-6 kg/m3                  freezing on or off
2290, 2304  idx_i, idx_i1 (digits)                    cloud ice turned into snow
2620        ice supersaturation 25 % / water          all dust nuclei of the step
            saturation and T < -20 C                  (0.6 to 500 per litre)
2635        Koop: T < 238 K, 40 %, < 999 per litre    up to 1000 per litre
2171, 3002  nu_c = NINT(1e9/nc) + 2 (also 1832,       droplet size 0.6 % to 7 %, rain
            3658 and the final update)                formation 6 % to all of it
2201, 2407  INT(mvd_c), size bins of t_Efrw, t_Efsw   efficiency, up to 0.95 of 1
3414        clap > eps: droplet activation            all CCN active at w
3423        ssatw < -1e-6: droplets are lost          the smallest droplets
3445, 3459  idx_d, idx_c, idx_n of tnc_wev            up to 12 % of the droplets
3411        complete evaporation of the cloud         1 % of mass, all droplets
3657        w < 0.1 m/s: droplets settle              the settling flux
5222        k: nearest 10 K of the CCN table          active fraction, up to 0.1
5197, 5210  number and updraught at the table's end   8 % and 3 % of one cell
==========  =======================================  ===============================

Kinks smoothed here (no jump): the bounds of nwfa and nifa (1805, 1806, 3211, 3979, 3981),
dust below 0.5 per cm3 (5505), the crystal cap of Koop (5541), nu_c <= 15,
``max(xnc - xni, 0)`` (2628) and ``max(xnc - nc, 0)`` (3420).

Left hard on these paths, because they move at most a trace or only bend a slope: the
trace floors R1, R2, nc >= 2 and nc <= Nt_c_max; the limits of a rate by the available
water, vapour or number; the mean droplet size kept in 1 to 100 um (1835, 3005); the kinks
of the CCN table at its nodes, where the slope changes by up to a factor 2 (w = 0.01,
0.0316, 0.1, ... m/s); the start of inertial impaction in Eff_aero (4998); which collectors
sweep aerosols (2197, 2443, 2460: rates below 1e-3 of the number per step).

Left hard in both schemes (none of them tests an aerosol number): T < T_0 (2554), T < HGFR
(2601, 2613, 3957), T > T_0 (3948), the collection tables of rain with snow and graupel
(idx_s, idx_g, idx_t, idx_r, idx_r1; 2257-2376), when all or no cloud ice turns to snow
(2676), xDs > D0s (2404), riming efficiency (2423), autoconversion above 1e-5 kg/m3 (2180),
Hallett-Mossop (2739), rimed snow to graupel (2758), the rain evaporation short cut (3537),
the number of sedimentation sub-steps and the top sedimenting level (3637-3776),
precipitation counted above 1e-9 kg/m3 (3817-3936).  In deep convection these make the
derivative with respect to nwfa a local one: it need not describe a change of 20 %.
"""
from __future__ import annotations

import functools
import itertools
import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import thompson_wrf_aerosol as WA
from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
from legoesm.core.smooth import (
    min_rel,
    positive_part_rel,
    ramp_above_ln,
    smooth_max_c1,
    smooth_min_c1,
    smoothstep_quintic,
    validate_smoothing_width,
)

__physics_contract__ = {
    "summary": (
        "Smooth forms of the table look-ups and thresholds of the aerosol-aware WRF v4.8.0 "
        "Thompson step: freezing of drops on dust, nucleation, droplet activation and "
        "evaporation, droplet shape, collision efficiencies."
    ),
    "inputs": {
        "rc": "kg/m^3", "rr": "kg/m^3", "nc": "1/m^3", "n0_exp": "1/m^4", "tempc": "degC",
        "xni": "1/m^3", "dc2": "m^2",
    },
    "outputs": {
        "freeze_cloud": "kg/m^3 and 1/m^3 per step", "freeze_rain": "kg/m^3 and 1/m^3 per step",
        "evaporated_droplets": "1/m^3 per step", "weights": "1",
    },
    "sign_convention": "Every output is an amount, a number or a weight >= 0.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Thompson & Eidhammer (2014), J. Atmos. Sci. 71, 3636-3658; "
        "WRF v4.8.0 phys/module_mp_thompson.F"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_thompson_wrf_smooth.py: the hard limit "
        "equals the compiled WRF scheme, the default gap is stored per column, the "
        "derivatives equal finite differences."
    ),
}


class ThompsonSmoothing(NamedTuple):
    """Widths of the smooth forms (static; 0 or ``False`` = WRF's own switch).

    A width is the full band of its step: the smooth form equals WRF outside it.
    """

    #: Interpolate the tables and use a continuous droplet shape; ``False``: WRF's
    #: whole-number indices [-].
    table_interpolation: bool = True
    #: Close the water budget where WRF leaves it open (rain colliding with snow and cloud
    #: ice, falling water); ``False``: WRF's own limits and densities [-].
    close_water_budget: bool = True
    #: Read the rain-graupel collision tables at the level's own rain spectrum; ``False``:
    #: WRF v4.8.0's index, four intercept rows further on (issue 3218) [-].
    own_graupel_entry: bool = True
    #: Ice supersaturation tests at 0.25 (dust) and 0.40 (solution drops) [-].
    ice_supersaturation_width: float = 0.05
    #: Water supersaturation test of the dust nuclei, centred on 0 [-].
    water_supersaturation_width: float = 0.005
    #: Temperature tests at 253.15 K (dust) and 238 K (solution drops) [K].
    temperature_width_K: float = 1.0
    #: Bounds and positive parts of the aerosol, droplet and crystal numbers and of the
    #: updraught in the CCN table, relative to the bound [-].
    number_rel_width: float = 0.1
    #: Cloud and rain content above which the freezing tables act, in ln(content) [-].
    content_ln_width: float = 0.5
    #: Condensed water of the step over saturation vapour at which activation is complete [-].
    activation_onset_width: float = 1.0e-5
    #: Water subsaturation at which the loss of the smallest droplets is complete [-].
    evaporation_onset_width: float = 1.0e-4
    #: Share of the cloud water left below which the last droplets evaporate [-].
    evaporation_end_width: float = 0.05
    #: Updraught test at 0.1 m/s below which droplets settle [m/s].
    settling_updraught_width_ms: float = 0.02


#: WRF v4.8.0's own switches and look-ups.
THOMPSON_HARD = ThompsonSmoothing(False, False, False,
                                  *(0.0 for _ in ThompsonSmoothing._fields[3:]))

__param_spec__ = {
    "ThompsonSmoothing": {
        "scheme_key": "thompson_smoothing",
        "excluded": {
            "ice_supersaturation_width": "smoothing width [1] of a WRF test, not physics",
            "water_supersaturation_width": "smoothing width [1] of a WRF test, not physics",
            "temperature_width_K": "smoothing width [K] of a WRF test, not physics",
            "number_rel_width": "smoothing width [1] of WRF bounds, not physics",
            "content_ln_width": "smoothing width [1, in ln] of a WRF test, not physics",
            "activation_onset_width": "smoothing width [1] of a WRF test, not physics",
            "evaporation_onset_width": "smoothing width [1] of a WRF test, not physics",
            "evaporation_end_width": "smoothing width [1] of a WRF test, not physics",
            "settling_updraught_width_ms": "smoothing width [m/s] of a WRF test, not physics",
        },
        "params": {},
    },
}
#: Largest legal widths: above them a band reaches the next test or a zero of its variable.
_WIDTH_MAX = {
    "ice_supersaturation_width": 0.3, "water_supersaturation_width": 0.1,
    "temperature_width_K": 10.0, "number_rel_width": 1.0, "content_ln_width": 2.0,
    "activation_onset_width": 0.1, "evaporation_onset_width": 0.01,
    "evaporation_end_width": 0.5, "settling_updraught_width_ms": 0.2,
}

# --- numerics of the interpolation ---------------------------------------------
_LN10 = math.log(10.0)
_LN_FLOOR = 1.0e-30                  # added to the table entries before ln [kg/m^3, 1/m^3]
_DIGITS = 9.0                         # nodes per decade: 1, 2, ..., 9
_LN_DIGITS = np.log(np.arange(1, _DIGITS + 2))
#: ln of the mean of v over the mean of v truncated to its first digit, v log-uniform.
_DECADE_SHIFT = math.log(_DIGITS / np.sum(np.arange(1, _DIGITS + 1) * np.diff(_LN_DIGITS)))
_X_LO, _X_HI = 1, 48                 # whole-degree nodes of the freezing tables
_X_MIN = 1.0e-6                      # E(x) held below (WRF: no freezing at x <= 0)
_LOG10_IN_MAX, _T_ADJ = 6.0, 3.0     # Nt_IN(55) = 1e6; T_adjust = 3 - log10 N_IN
_M_IN_1E3, _M_IN_1E6 = 28, 55        # ice-nuclei indices with T_adjust = 0 and -3


def validate_thompson_smoothing(sm: ThompsonSmoothing) -> None:
    """Refuse a switch that is not a bool and widths that are not static numbers in range."""
    for name in ("table_interpolation", "close_water_budget", "own_graupel_entry"):
        if not isinstance(getattr(sm, name), bool):
            raise ValueError(f"ThompsonSmoothing.{name} must be True or False, "
                             f"got {getattr(sm, name)!r}")
    for name, top in _WIDTH_MAX.items():
        width = getattr(sm, name)
        validate_smoothing_width(f"ThompsonSmoothing.{name}", width)
        if width > top:
            raise ValueError(f"ThompsonSmoothing.{name} must be at most {top}; got {width}")


# --- weights: a WRF test is a boolean at width 0, else a weight in [0, 1] --------
def step(test, x, width):
    """WRF's ``test`` (``x > 0`` up to ties) as a C2 step over ``|x| < width/2``."""
    return test if width == 0 else smoothstep_quintic(0.5 + x / width)


def both(a, b):
    """``a and b`` of two tests or weights."""
    if a.dtype == bool and b.dtype == bool:
        return a & b
    return a * b


def either(a, b):
    """``a or b`` of two tests or weights."""
    if a.dtype == bool and b.dtype == bool:
        return a | b
    return a + b - a * b


def neither(a):
    """``not a`` of a test or weight."""
    return ~a if a.dtype == bool else 1.0 - a


def some(a):
    """Where a test holds or a weight is not 0."""
    return a if a.dtype == bool else a > 0.0


def weigh(weight, rate, other=None):
    """``rate`` where the test holds, its share under a weight, exactly 0 elsewhere.

    ``other`` is the rate of WRF's ``ELSE`` branch.  It carries its own weight and is 0
    where the test holds.
    """
    if weight.dtype == bool:
        return jnp.where(weight, rate, 0.0 if other is None else other)
    share_ = jnp.where(weight > 0.0, weight * rate, 0.0)
    return share_ if other is None else share_ + other


def pick(weight, a, b):
    """``a`` where the test holds, else ``b``; the mixture under a weight."""
    if weight.dtype == bool:
        return jnp.where(weight, a, b)
    return jnp.where(weight >= 1.0, a, b + weight * (a - b))


def onset(test, x, width):
    """WRF's ``test`` (``x`` above a trace) as a C2 step that starts at ``x = 0`` and is
    complete at ``x = width``: a process begins together with what drives it."""
    return test if width == 0 else smoothstep_quintic(x / width)


def bounded(x, lo, hi, width):
    """``MAX(lo, MIN(hi, x))`` of a carried number.

    The band lies OUTSIDE the bounds: unchanged inside them, held at
    ``lo (1 - width/2)`` below ``lo (1 - width)`` and at ``hi (1 + width/2)`` above.  A
    number that rests on WRF's bound keeps its value step after step and has slope 1.
    """
    if width == 0:
        return jnp.maximum(lo, x if hi is None else jnp.minimum(hi, x))
    if hi is not None:
        x = smooth_min_c1(x, hi * (1.0 + 0.5 * width), hi * width)
    return smooth_max_c1(x, lo * (1.0 - 0.5 * width), lo * width)


def share(loss, available):
    """The part of ``loss`` (0 to 1) for which ``available`` >= 0 is enough."""
    over = loss > available
    return jnp.where(over, available / jnp.where(over, loss, 1.0), 1.0)


def shortfall(target, have, width):
    """``MAX(target - have, 0)``, how much is missing to ``target``."""
    if width == 0:
        return 0.5 * (target - have + jnp.abs(target - have))
    return positive_part_rel(target - have, target, width)


# --- droplet shape ---------------------------------------------------------------
class DropShape(NamedTuple):
    """Gamma shape ``nu_c`` with WRF's constants of it: ``cce2`` = nu + 4 and
    ``ccg1..ccg5``, ``ocg1``, ``ocg2``.  They enter the scheme only as the ratios
    ccg2 ocg1, ccg4 ocg1, ccg1 ocg2, ccg3 ocg2, ccg5 ocg2."""

    nu: object
    cce2: object
    ccg1: object
    ccg2: object
    ccg3: object
    ccg4: object
    ccg5: object
    ocg1: object
    ocg2: object


def _gamma_ratio(x, n):
    """``Gamma(x + n) / Gamma(x)`` for a whole ``n``."""
    return math.prod((x + i for i in range(1, n)), start=x)


def drop_shape(nc, nu_ref, nu_max, width):
    """Shape with the continuous ``nu = min(nu_max, nu_ref/nc + 2)``: WRF rounds it to
    a whole number.  The ratios of gamma functions are polynomials of ``nu``, so the
    values at whole ``nu`` are WRF's (``ocg1 = ocg2 = 1`` here)."""
    nu = min_rel(nu_ref / nc + 2.0, nu_max, width)
    mass = _gamma_ratio(nu + 1.0, 3)
    return DropShape(nu, nu + 4.0, 1.0 / mass, mass, _gamma_ratio(nu + 4.0, 3),
                     _gamma_ratio(nu + 1.0, 2), _gamma_ratio(nu + 4.0, 2), 1.0, 1.0)


# --- table look-ups ----------------------------------------------------------------
def _arrays(*xs):
    dtype = jnp.result_type(*xs)
    return tuple(jnp.asarray(x, dtype) for x in xs)


@functools.lru_cache(maxsize=1)
def _freezing_logs():
    """ln of WRF's freezing entries at x = 1..48: rain (ntb_r, ntb_r1, 48, 4: mass to
    ice, number to ice, mass to graupel, number to graupel), cloud (ntb_c, nbc, 48, 2)."""
    cold = W.freeze_h2o(_M_IN_1E6)                      # x = 4..48
    tabs = [np.concatenate([a, b[..., _X_LO - 1 - (_X_HI - W.N_TC):]], axis=-1)
            for a, b in zip(W.freeze_h2o(_M_IN_1E3), cold)]
    return (np.log(np.stack(tabs[:4], axis=-1) + _LN_FLOOR),
            np.log(np.stack(tabs[4:], axis=-1) + _LN_FLOOR))


def _corners(ln_tab, axes, dtype):
    """exp of the multilinear interpolation of ``ln_tab``; ``axes`` holds the lower
    node and the weight of the upper one for each leading dimension."""
    flat = jnp.asarray(ln_tab.reshape(-1, ln_tab.shape[-1]), dtype)
    out = 0.0
    for corner in itertools.product((0, 1), repeat=len(axes)):
        idx, weight = 0, 1.0
        for (lo, t), n, up in zip(axes, ln_tab.shape, corner):
            idx = idx * n + lo + up
            weight = weight * (t if up else 1.0 - t)
        out = out + weight[..., None] * flat[idx]
    return jnp.exp(out)


def _decade_axis(v, first, n):
    """Position of ``v`` among the ``n`` nodes 1, 2, ..., 9 x 10^k from 10^``first``,
    after taking off the mean truncation; held at both ends."""
    ln = jnp.log(v) - _DECADE_SHIFT
    decade = jnp.floor(ln / _LN10)
    digit = jnp.clip(jnp.floor(jnp.exp(ln - decade * _LN10)), 1.0, _DIGITS)
    lo = jnp.clip(digit - 1.0 + _DIGITS * (decade - first), 0.0, n - 2.0).astype(jnp.int32)
    k, m = np.divmod(np.arange(n), int(_DIGITS))
    nodes = jnp.asarray(_LN10 * (first + k) + _LN_DIGITS[m], v.dtype)
    return lo, jnp.clip((ln - nodes[lo]) / (nodes[lo + 1] - nodes[lo]), 0.0, 1.0)


def _number_axis(nc):
    """Position in the droplet-number bins (WRF: NINT of the same coordinate)."""
    c = W.init_constants()
    q = jnp.clip(W.NBC * jnp.log(nc / c["t_Nc"][0]) / c["nic1"], 0.0, W.NBC - 1.0)
    lo = jnp.minimum(jnp.floor(q), W.NBC - 2.0)
    return lo.astype(jnp.int32), q - lo


@functools.lru_cache(maxsize=1)
def fixed_numbers():
    """Droplets and ice nuclei [1/m^3] of mp_physics=8 for the freezing look-ups.

    WRF's prescribed ``Nt_c`` and 1000 nuclei always read the same entry, so no rounding
    averages out: these are the numbers at which the axes below hit that entry."""
    c = W.init_constants()
    first, span = c["t_Nc"][0], c["nic1"] / W.NBC
    return (float(first * math.exp(round(math.log(W.NT_C / first) / span) * span)),
            1.0e3 * math.exp(_DECADE_SHIFT))


def _freeze_axis(tempc, xni):
    """Position in x = -T_C - T_adjust(N_IN); below x = 1 the entries fall with E(x)."""
    log_in = jnp.clip((jnp.log(xni) - _DECADE_SHIFT) / _LN10, 0.0, _LOG10_IN_MAX)
    x = jnp.clip(-tempc, 1.0, float(W.N_TC)) - (_T_ADJ - log_in)
    lo = jnp.clip(jnp.floor(x), _X_LO, _X_HI - 1).astype(jnp.int32) - _X_LO
    nodes = jnp.asarray(np.log(np.expm1(np.arange(_X_LO, _X_HI + 1, dtype=np.float64))), x.dtype)
    ln_e = jnp.log(jnp.expm1(jnp.maximum(x, _X_MIN)))
    return lo, (ln_e - nodes[lo]) / (nodes[lo + 1] - nodes[lo])


def freeze_cloud(rc, nc, tempc, xni):
    """Cloud water [kg/m^3] and droplets [1/m^3] that freeze in a step (Bigg 1953):
    ``tpi_qcfz``, ``tni_qcfz``."""
    rc, nc, tempc, xni = _arrays(rc, nc, tempc, xni)
    out = _corners(_freezing_logs()[1], (_decade_axis(rc, -6, W.NTB_C), _number_axis(nc),
                                         _freeze_axis(tempc, xni)), rc.dtype)
    return out[..., 0], out[..., 1]


def freeze_rain(rr, n0_exp, tempc, xni):
    """Rain that freezes in a step: ``tpi_qrfz``, ``tni_qrfz`` (mass and number to cloud
    ice), ``tpg_qrfz``, ``tnr_qrfz`` (to graupel)."""
    rr, n0_exp, tempc, xni = _arrays(rr, n0_exp, tempc, xni)
    out = _corners(_freezing_logs()[0], (_decade_axis(rr, -6, W.NTB_R),
                                         _decade_axis(n0_exp, 6, W.NTB_R1),
                                         _freeze_axis(tempc, xni)), rr.dtype)
    return tuple(out[..., i] for i in range(4))


@functools.lru_cache(maxsize=1)
def _ice_to_snow_logs():
    """ln of the share of vapour that stays cloud ice, of the mass and of the number of
    crystals larger than D0s, on the last axis: ``tpi_ide``, ``tps_iaus``, ``tni_iaus``."""
    tps, tni, tpi = W.qi_aut_qs()
    return np.log(np.stack([tpi, tps, tni], axis=-1) + _LN_FLOOR)


def ice_to_snow(ri, ni):
    """Share of the vapour growth that stays cloud ice, cloud ice [kg/m^3] and crystals
    [1/m^3] that turn into snow in a step."""
    ri, ni = _arrays(ri, ni)
    out = _corners(_ice_to_snow_logs(), (_decade_axis(ri, -10, W.NTB_I),
                                         _decade_axis(ni, 0, W.NTB_I1)), ri.dtype)
    return jnp.minimum(out[..., 0], 1.0), out[..., 1], out[..., 2]


@functools.lru_cache(maxsize=1)
def _evaporation_logs():
    """ln of ``tnc_wev`` with a trailing axis of one field."""
    return np.log(WA.drop_evap_number_table() + _LN_FLOOR)[..., None]


def evaporated_droplets(dc2, rc, nc):
    """Droplets [1/m^3] smaller than ``Dc_star = sqrt(dc2)`` [m]; 0 at ``dc2 = 0``.

    WRF's entry i counts the bins up to i + 1/2 um and is read for i <= D < i + 1: it is
    the value at i + 1/2.  Below the first entry the count keeps its power of D.
    """
    dc2, rc, nc = _arrays(dc2, rc, nc)
    on = dc2 > 0.0
    d = 1.0e6 * jnp.sqrt(jnp.where(on, dc2, 1.0e-12))     # coeff-ok: m -> um; 1 um where unused
    lo = jnp.clip(jnp.floor(d - 0.5), 1.0, W.NBC - 1.0).astype(jnp.int32) - 1
    nodes = jnp.asarray(np.log(np.arange(1, W.NBC + 1) + 0.5), d.dtype)
    t = jnp.minimum((jnp.log(d) - nodes[lo]) / (nodes[lo + 1] - nodes[lo]), 1.0)
    out = _corners(_evaporation_logs(), ((lo, t), _decade_axis(rc, -6, W.NTB_C),
                                         _number_axis(nc)), d.dtype)[..., 0]
    return jnp.where(on, out, 0.0)


def efficiency(tab, q, mvd_c):
    """Collision efficiency between the size bins; ``q`` is WRF's collector coordinate
    before truncation (0 at the first bin), ``mvd_c`` the droplet diameter [m]."""
    out = 0.0
    axes = []
    for pos, n in ((q - 0.5, tab.shape[0]), (1.0e6 * mvd_c - 1.5, tab.shape[1])):  # coeff-ok: um
        pos = jnp.clip(pos, 0.0, n - 1.0)
        lo = jnp.minimum(jnp.floor(pos), n - 2.0)
        axes.append((lo.astype(jnp.int32), pos - lo))
    (i, a), (j, b) = axes
    for di, wi in ((0, 1.0 - a), (1, a)):
        for dj, wj in ((0, 1.0 - b), (1, b)):
            out = out + wi * wj * tab[i + di, j + dj]
    return out


def table_threshold(v, floor, ln_width):
    """Weight of ``v > floor`` for the freezing tables: 0 at and below ``floor``, 1 from
    ``floor exp(ln_width)``."""
    return v > floor if ln_width == 0 else ramp_above_ln(v, floor, ln_width)
