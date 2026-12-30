"""The carbon pools of a year in two steps a day, driven by the photosynthesis of an hourly run.

The carbon pools act on the hourly land model through their leaf area, and the model on the pools through
photosynthesis and temperature.  A year of all places through the hourly model with its gradient takes a graphics
card most of an hour, the pools alone take a few processor cores a second.  So plant parameters can be fitted here
first, with the photosynthesis of the hourly model written as

    GPP = potential(day, place) * (1 - exp(-0.5 LAI)) * capacity^0.65 * slope^0.08

(LAI of the plant-covered part, capacity and slope: ``leaf_capacity_scale`` and ``stomatal_slope_scale``).  The
potential comes from the daily means of an hourly run, whatever its parameters
(:func:`potential_photosynthesis`).  An hourly run with the fitted parameters shows what is left out, a wetter soil
under fewer leaves or another canopy temperature, and gives the next potential.

Each day has a step in the light, with the photosynthesis of the day, and one in the dark without any: the hourly
model calls the carbon step in every hour, so a night's respiration is paid from the labile pool there and here.
It respires at the temperature of the ground, so both steps need that of their own hours: the ground is warm while
the sun shines.  Leaves feed on their own photosynthesis, so small errors grow from year to year: with the mean
temperature of the air instead the leaf area was 25 % too large after four years, with a day's mean of the ground's
15 %, with monthly photosynthesis 12 %.

SIGN CONVENTION: as :func:`legoesm.land.carbon.carbon_cycle.step_carbon`, whose steps these are; the budget
of every step closes there, and the returned CO2 flux is positive upward.

KNOWN DIFFERENCES from the hourly model: with the parameters that gave the potential .3 % of the variance of the
leaf area in the fourth free year at 111 places of the 2 degree grid, .1 % for photosynthesis.  With others the
potential changes, by 5 to 20 % where the leaf area falls by half: hence the next hourly run.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.land.carbon.carbon_cycle import step_carbon
from legoesm.land.carbon.fire import burning_at
from legoesm.land.observation_operators import DAYS_IN_MONTH, SECONDS_PER_DAY

__physics_contract__ = {
    "summary": "One year of the DALEC990 pools in a light and a dark step a day with photosynthesis scaled from an hourly run.",
    "inputs": {"pools": "CarbonState [gC/m2]", "potential": "photosynthesis under a closed canopy [gC/m2/day], (365, place)",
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


def _use_of_light(lai, capacity_scale, slope_scale):
    return -jnp.expm1(-_EXTINCTION * lai) * capacity_scale ** _CAPACITY_POWER * slope_scale ** _SLOPE_POWER


def potential_photosynthesis(gpp, lai, capacity_scale, slope_scale):
    """What photosynthesis [gC/m2/day] would be under a closed canopy with the table's leaves, from what an hourly run had; 0 where it had no leaves."""
    leafy = lai > _BARE
    return jnp.where(leafy, gpp / _use_of_light(jnp.where(leafy, lai, 1.0), capacity_scale, slope_scale), 0.0)


def daily_year(pools, config, potential, light, temperature, precipitation, lat, burned_area=None):
    """(monthly leaf carbon [gC/m2], monthly photosynthesis [gC/m2/day], net CO2 of the year [kgCO2/m2]), end pools.

    ``burned_area`` (12, place) is given exactly when ``config.fire`` is.
    """
    n = lat.shape[0]
    days = sum(DAYS_IN_MONTH)
    month = jnp.repeat(jnp.arange(12), jnp.asarray(DAYS_IN_MONTH), total_repeat_length=days)
    none = jnp.zeros(n)

    @jax.checkpoint
    def day(pools, xs):
        doy, full, sunlit, (warm, cool), rain = xs
        gpp = full * _use_of_light(pools.C_fol / config.LCMA, config.leaf_capacity_scale, config.stomatal_slope_scale)
        sunlit = jnp.clip(sunlit, _SHORTEST_PART, 1.0 - _SHORTEST_PART)
        co2 = none
        for part, rate, warmth in ((sunlit, gpp / sunlit, warm), (1.0 - sunlit, none, cool)):
            dt = part * SECONDS_PER_DAY
            pools, flux = step_carbon(
                pools, none, warmth, none, none, lat, doy, rain, config, dt, gpp_override=rate / SECONDS_PER_DAY,
                burning=None if burned_area is None else burning_at(burned_area, doy, dt))
            co2 = co2 + flux * dt
        return pools, (pools.C_fol, gpp, co2)

    end, (leaf_carbon, gpp, co2) = jax.lax.scan(day, pools, (jnp.arange(days, dtype=lat.dtype), potential, light, temperature, precipitation))
    monthly = lambda daily: jnp.zeros((12, n)).at[month].add(daily) / jnp.asarray(DAYS_IN_MONTH)[:, None]  # noqa: E731
    return (monthly(leaf_carbon), monthly(gpp), co2.sum(0)), end
