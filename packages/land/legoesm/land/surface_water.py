"""Water on the ground as in CLM5: runoff from a saturated area, infiltration held back by
frozen ground, and a store that covers a part of the cell only.

CTSM release-clm5.0: SoilHydrologyMod (SurfaceRunoff, Infiltration; origflag 0, h2osfcflag 1),
CanopyHydrologyMod (FracH2OSfc), SoilHydrologyInitTimeConstMod and initVerticalMod (threshold
and roughness of the ground).  All depths [m of water], all fluxes [m/s], positive as named.

KNOWN DIFFERENCES.  The switches are smooth over a relative band (``smoothing``; 0 = CLM5's
hard minima).  The saturated area is given, by month: CLM5 finds it from its water table,
which the 3 m of the default soil do not hold (:mod:`~legoesm.land.water_table` does).  Its store has a temperature of its own;
ours stands at freezing and freezes by the heat the top soil layer draws and, with
``snow_ground_heat = "own"``, by what its own surface loses to the air
(``soil_thermal.solve_snow_soil_thermal``); it evaporates at the ground's mean rate.  Under a
full snow cover the water keeps 1 % of the cell; CLM5 takes that from its snow cover, ours from
the snow's surface only.  CLM5 drops outflows below 1e-8 mm/s and moves stores below 1e-8 mm
into the soil.
"""

import math

import jax
import jax.numpy as jnp

from legoesm.core.smooth import min_rel

__physics_contract__ = {
    "scheme": "surface water (CLM5)",
    "units": {"water": "m", "inflow": "m/s", "evaporation": "m/s", "capacity": "m/s"},
    "signs": {"inflow": "positive_down", "evaporation": "positive_up",
              "infiltration": "positive_down", "runoff": "out_of_column"},
    "conserves": ["water"],
    "differentiable": True,
    "reference": "Lawrence et al. (2019) CLM5 technical note 2.7; Swenson et al. (2012)",
    "idealized_test": "tests/land/unit/test_surface_water.py",
}

# --- roughness of the ground (initVerticalMod: topo_slope, slopemax, slopebeta) ---
_LEAST_SLOPE_DEG, _WIDEST_M, _SLOPE_POWER = 0.2, 0.4, 3.0
# --- connected puddles (clm_varcon: pc, mu; SoilHydrologyMod: k_wet) ---
_CONNECTED, _CONNECTIVITY = 0.4, 0.13889
_OUTFLOW_PER_S = 1.0e-4
_LEAST_BESIDE_SNOW = 0.01
_LIMITING_DEPTH_M = 0.12         # CLM5's first three layers
_NEWTON_STEPS = 10


def _depth_over_width(x):
    """Mean depth of water that reaches ``x`` widths above the mean of normally distributed
    ground, in widths."""
    return x * jax.scipy.stats.norm.cdf(x) + jax.scipy.stats.norm.pdf(x)


# x at which _CONNECTED of the ground is covered, and the water that takes, in widths
_X_CONNECTED = -0.2533471031357997
_STORED = _CONNECTED * _X_CONNECTED + math.exp(-_X_CONNECTED**2 / 2) / math.sqrt(2 * math.pi)


def ground_roughness(slope_deg):
    """Width [m] of the heights within a cell (CLM5 micro_sigma) from its mean slope [deg]."""
    return (jnp.maximum(slope_deg, _LEAST_SLOPE_DEG)
            + _WIDEST_M ** (-1.0 / _SLOPE_POWER)) ** -_SLOPE_POWER


def covered_fraction(water, slope_deg):
    """Part of the cell under ``water`` when nothing else covers it: CLM5's Newton steps from
    the mean height, which end at 4e-5 for an empty store."""
    depth = water / ground_roughness(slope_deg)
    x = jnp.zeros_like(depth)
    for _ in range(_NEWTON_STEPS):
        x = x - (_depth_over_width(x) - depth) / jax.scipy.stats.norm.cdf(x)
    return jax.scipy.stats.norm.cdf(x)


def beside_snow(fraction, f_snow, smoothing):
    """``fraction`` held to the ground that is free of snow, at least 1 % of the cell."""
    return min_rel(fraction, jnp.maximum(1.0 - f_snow, _LEAST_BESIDE_SNOW), smoothing)


def infiltration_capacity(K_sat, log_impedance, z_interface, f_sat, smoothing):
    """CLM5 qinmax [m/s]: the least conductive layer that reaches into the top 12 cm, ice
    included (``log_impedance``, ln of its factor), over the ground that is not saturated."""
    K = jnp.where(z_interface[:-1] < _LIMITING_DEPTH_M,
                  jnp.broadcast_to(K_sat, log_impedance.shape) * jnp.exp(log_impedance),
                  1.0)                                          # deeper: no limit
    least = K[:, 0]
    for k in range(1, K.shape[1]):
        least = min_rel(least, K[:, k], smoothing)
    return (1.0 - f_sat) * least


def surface_water_step(water, inflow, evaporation, capacity, f_sat, slope_deg, f_snow, dt,
                       smoothing):
    """One step of the store.

    ``inflow`` >= 0: rain and meltwater that reach the ground; ``evaporation``: of the ground
    without snow (negative: dew), taken from the store over the part it covers;
    ``capacity``: :func:`infiltration_capacity`; ``f_snow``: snow cover.
    Returns ``(water, infiltration, runoff)``:
    inflow - evaporation = infiltration + runoff + d(water)/dt, exactly.
    """
    free = covered_fraction(water, slope_deg)
    f = beside_snow(free, f_snow, smoothing)
    evap_store = evaporation * f / jnp.maximum(1.0 - f_snow, f)
    over = f_sat * inflow
    to_soil = (1.0 - f) * (inflow - over) - (evaporation - evap_store)
    taken = min_rel(to_soil, (1.0 - f) * capacity, smoothing)
    above = water - _STORED * ground_roughness(slope_deg)
    runs = (above > 0.0) & (free > _CONNECTED)   # both, as CLM5: they may differ in the last digit
    linked = jnp.where(runs, free - _CONNECTED, 1.0) ** _CONNECTIVITY
    outflow = jnp.where(runs, above, 0.0) * jnp.minimum(
        _OUTFLOW_PER_S * jnp.sin(jnp.deg2rad(jnp.maximum(slope_deg, _LEAST_SLOPE_DEG))) * linked,
        1.0 / dt)
    filled = water + dt * (f * (inflow - over) - evap_store + (to_soil - taken) - outflow)
    lack = jnp.minimum(filled, 0.0)              # evaporation the store could not give: the soil's
    filled = filled - lack
    drained = min_rel(f * capacity, filled / dt, smoothing)
    return filled - dt * drained, taken + lack / dt + drained, over + outflow
