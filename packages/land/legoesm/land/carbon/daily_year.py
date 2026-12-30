"""The carbon pools of a year in two steps a day, driven by the photosynthesis of an hourly run.

The carbon pools act on the hourly land model through their leaf area, and the model on the pools through
photosynthesis and temperature.  A year of all places through the hourly model with its gradient takes a graphics
card most of an hour, the pools alone take a few processor cores a second.  So plant parameters can be fitted here
first, with the photosynthesis of the hourly model written as

    GPP = potential(day, place) * l / (1 + crowding(month, place) * l) * capacity^0.65 * slope^0.08,   l = 1 - exp(-0.5 LAI)

(LAI of the plant-covered part, capacity and slope: ``leaf_capacity_scale`` and ``stomatal_slope_scale``).  The
potential comes from the daily means of an hourly run, whatever its parameters
(:func:`potential_photosynthesis`).  The crowding is what leaves take from each other besides light: in dry places
they share the water, there it is positive; in dense canopies, which use light better than this law, it is negative.
It comes from two hourly runs that differ only in the leaf area they are given (:func:`leaf_crowding`).  An hourly
run with the fitted parameters shows what is left out and gives the next potential.

Each day has a step in the light, with the photosynthesis of the day, and one in the dark without any: the hourly
model calls the carbon step in every hour, so a night's respiration is paid from the labile pool there and here.
It respires at the temperature of the ground, so both steps need that of their own hours: the ground is warm while
the sun shines.  Leaves feed on their own photosynthesis, so small errors grow from year to year: with the mean
temperature of the air instead the leaf area was 25 % too large after four years, with a day's mean of the ground's
15 %, with monthly photosynthesis 12 %.

Evaporation and water storage of a month are those of the hourly run that gave the potential, moved by what hourly
runs did that differ in one thing only: more leaves, or another stomatal slope (:func:`water_runs`,
:func:`water_of_year`).

SIGN CONVENTION: as :func:`legoesm.land.carbon.carbon_cycle.step_carbon`, whose steps these are; the budget
of every step closes there, and the returned CO2 flux is positive upward.

KNOWN DIFFERENCES from the hourly model: with the parameters that gave the potential .3 % of the variance of the
leaf area in the fourth free year at 111 places of the 2 degree grid, .1 % for photosynthesis.  With others the
potential changes, by 5 to 20 % where the leaf area falls by half: hence the next hourly run.  Evaporation and storage:
of the squared difference between two free hourly runs with the parameters of two fits (all places, 2001 to 2006) the
response explains .5 and .3, where GRACE is used .2; what it misses is .15 % of the variance of evaporation at flux towers
and .9 % of GRACE's.  Leaf capacity (evaporation goes with its power .12) and the memory of storage from one year to the
next are left out.  The two are estimates for a comparison with observations: they need not close a water budget
together, and the model's own water is not touched.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.land.carbon.carbon_cycle import step_carbon
from legoesm.land.carbon.fire import burning_at
from legoesm.land.observation_operators import DAYS_IN_MONTH, SECONDS_PER_DAY

__physics_contract__ = {
    "summary": "One year of the DALEC990 pools in a light and a dark step a day with photosynthesis scaled from an hourly run.",
    "inputs": {"pools": "CarbonState [gC/m2]", "potential": "photosynthesis per share of light absorbed, of leaves that stand alone [gC/m2/day], (365, place)",
               "crowding": "what leaves take from each other besides light [1], (12, place)",
               "light": "share of the day with the sun up [1], (365, place)",
               "temperature": "of the ground in the light and in the dark [K], (365, 2, place)", "precipitation": "[kg/m2/s], (365, place)"},
    "outputs": {"leaf_carbon": "monthly mean [gC/m2]", "gpp": "monthly mean [gC/m2/day]", "end": "CarbonState [gC/m2]", "co2": "net flux of the year [kgCO2/m2]"},
    "sign_convention": "gpp positive into the plants, co2 positive to the atmosphere",
    "conserves": "carbon: end - start = -co2, in carbon",
    "differentiable": True,
    "reference": "response of photosynthesis measured in hourly runs of this land model with the leaf area held, 74 places, 2001",
    "idealized_test": "tests/land/unit/test_daily_year.py",
}

# --- response of a year's photosynthesis in the hourly model with leaf area held (74 places spread over the land, 2001) ---
_EXTINCTION = 0.5                 # of light in the leaves, per LAI [1]: with .8 of the leaves photosynthesis x .892, by this law x .895
_CAPACITY_POWER = 0.65            # for capacity x 1.2; .6 in the tropics, .8 in boreal forests, .55 to .80 at 80 % of the places
_SLOPE_POWER = 0.08               # for slope x 1.2; -.01 to .14 at 80 % of the places
# --- numerics ---
_SHORTEST_PART = 1e-6             # of a day, so that the light of a polar night and the dark of a polar day last no time but divide nothing by zero
_BARE = 1e-3                      # LAI below which a run says nothing about the potential
_IDLE = 0.05                      # photosynthesis [gC/m2/day] below which a month says nothing about the crowding
_LEAST_GAIN = 0.1                 # of what more leaves would gain by light alone: at least this is taken to be left, so that the crowding stays finite
_LEAST_CROWDING = -0.5            # -1 would divide by nothing under a closed canopy
_LEAST_GAP = 0.02                 # share of the light that two runs' leaves must differ by to tell how water answers them


def _light(lai):
    return -jnp.expm1(-_EXTINCTION * lai)


def _use_of_light(lai, capacity_scale, slope_scale, crowding):
    return _light(lai) / (1.0 + crowding * _light(lai)) * capacity_scale ** _CAPACITY_POWER * slope_scale ** _SLOPE_POWER


def potential_photosynthesis(gpp, lai, capacity_scale, slope_scale, crowding):
    """The potential of the module text [gC/m2/day] for the table's leaves, from what an hourly run had; 0 where it had no leaves."""
    leafy = lai > _BARE
    return jnp.where(leafy, gpp / _use_of_light(jnp.where(leafy, lai, 1.0), capacity_scale, slope_scale, crowding), 0.0)


def leaf_crowding(gpp, lai, gpp_dense, lai_dense):
    """The crowding of the module text [1] from the means of the same months of two hourly runs that differ only in the leaf area they are given.

    Photosynthesis [gC/m2/day], leaf area of the plant-covered part.  From
    ``gpp_dense / gpp = (l_dense / l) * (1 + crowding * l) / (1 + crowding * l_dense)``; 0 in months that say nothing.
    """
    thin, dense = _light(lai), _light(lai_dense)
    tells = (gpp > _IDLE) & (dense > thin) & (lai > _BARE)
    thin, dense, gpp = (jnp.where(tells, a, b) for a, b in ((thin, 0.25), (dense, 0.5), (gpp, 1.0)))
    kept = jnp.maximum(gpp_dense / gpp * thin / dense, (thin + _LEAST_GAIN * (dense - thin)) / dense)
    return jnp.where(tells, jnp.maximum((1.0 - kept) / (kept * dense - thin), _LEAST_CROWDING), 0.0)


class WaterRuns(NamedTuple):
    """Evaporation [mm/day] and water storage [mm] of a year in hourly runs, (month, place); made by :func:`water_runs`."""
    light: jax.Array                  # share of the light that the leaves absorb in the run that gave the potential,
    slope: jax.Array                  # its stomatal_slope_scale, (place,),
    evaporation: jax.Array            # its evaporation
    storage: jax.Array                # and its water storage
    gap: jax.Array                    # what more leaves change: share of the light,
    evaporation_leaves: jax.Array     # evaporation
    storage_leaves: jax.Array         # and storage
    evaporation_stomata: jax.Array    # what the stomata change per unit of ln(slope): evaporation
    storage_stomata: jax.Array        # and storage


def water_runs(run, once, dense, wide):
    """From monthly (evaporation, storage, leaf area of the plant-covered part, stomatal slope scale) of four hourly runs of one year:
    the one that gave the potential, and three of which ``dense`` differs from ``once`` in more leaves only and ``wide`` in the slope only."""
    stomata = jnp.log(wide[3] / once[3])
    return WaterRuns(_light(run[2]), run[3], run[0], run[1], _light(dense[2]) - _light(once[2]), dense[0] - once[0], dense[1] - once[1],
                     (wide[0] - once[0]) / stomata, (wide[1] - once[1]) / stomata)


def water_of_year(runs, lai, slope_scale):
    """Monthly (evaporation [mm/day], water storage [mm]) of a year with this leaf area (monthly means, plant-covered part) and stomatal slope::

        evaporation = E + r dE_leaves + ln(slope / slope_run) dE_stomata,      r = (l - l_run) / gap

    with the light share ``l`` of the module text.  Storage likewise, but it adds up what evaporation took: there ``r`` is
    the mean of the year, weighted by the size of ``dE_leaves``.
    """
    tells = runs.gap > _LEAST_GAP
    more = jnp.where(tells, (_light(lai) - runs.light) / jnp.where(tells, runs.gap, 1.0), 0.0)
    weight = jnp.where(tells, jnp.abs(runs.evaporation_leaves), 0.0)
    total = weight.sum(0)
    more_of_year = (weight * more).sum(0) / jnp.where(total > 0, total, 1.0)
    stomata = jnp.log(slope_scale / runs.slope)
    return (runs.evaporation + more * runs.evaporation_leaves + stomata * runs.evaporation_stomata,
            runs.storage + more_of_year * runs.storage_leaves + stomata * runs.storage_stomata)


def daily_year(pools, config, potential, crowding, light, temperature, precipitation, lat, burned_area=None):
    """(monthly leaf carbon [gC/m2], monthly photosynthesis [gC/m2/day], net CO2 of the year [kgCO2/m2]), end pools.

    ``burned_area`` (12, place) is given exactly when ``config.fire`` is.
    """
    n = lat.shape[0]
    days = sum(DAYS_IN_MONTH)
    month = jnp.repeat(jnp.arange(12), jnp.asarray(DAYS_IN_MONTH), total_repeat_length=days)
    none = jnp.zeros(n)

    @jax.checkpoint
    def day(pools, xs):
        doy, m, full, sunlit, (warm, cool), rain = xs
        gpp = full * _use_of_light(pools.C_fol / config.LCMA, config.leaf_capacity_scale, config.stomatal_slope_scale, crowding[m])
        sunlit = jnp.clip(sunlit, _SHORTEST_PART, 1.0 - _SHORTEST_PART)
        co2 = none
        for part, rate, warmth in ((sunlit, gpp / sunlit, warm), (1.0 - sunlit, none, cool)):
            dt = part * SECONDS_PER_DAY
            pools, flux = step_carbon(
                pools, none, warmth, none, none, lat, doy, rain, config, dt, gpp_override=rate / SECONDS_PER_DAY,
                burning=None if burned_area is None else burning_at(burned_area, doy, dt))
            co2 = co2 + flux * dt
        return pools, (pools.C_fol, gpp, co2)

    end, (leaf_carbon, gpp, co2) = jax.lax.scan(day, pools, (jnp.arange(days, dtype=lat.dtype), month, potential, light, temperature, precipitation))
    monthly = lambda daily: jnp.zeros((12, n)).at[month].add(daily) / jnp.asarray(DAYS_IN_MONTH)[:, None]  # noqa: E731
    return (monthly(leaf_carbon), monthly(gpp), co2.sum(0)), end
