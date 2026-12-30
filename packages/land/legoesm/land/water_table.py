"""Water table above bedrock and the drainage it feeds, as in CLM5.

CTSM release-clm5.0, SoilHydrologyMod: ThetaBasedWaterTable (the table lies where the soil, seen
from bedrock upwards, first is less than 90 % full) and LateralFlowPowerLaw (the saturated soil
drains sideways, in proportion to its thickness and the slope).  Below lies rock: no water passes.
CLM5's perched table never drains in its CAM6 set-up and is left out.

KNOWN DIFFERENCES.  The switches are smooth over a relative band (``smoothing``; 0 = CLM5's hard
ones).  CLM5 takes the water out after one step's solve, here it is drawn from the same state
within the next step's solve.  At most half of the liquid a layer can give leaves it in a step (a
bound for hard-frozen soil), so drainage never dries a layer out; CLM5 lets it go negative and
borrows from the layers below.
"""

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.smooth import max_rel, min_rel, positive_part_c1, smoothstep_cubic
from legoesm.land.soil_grid import CLM5_SOIL_LAYERS
from legoesm.land.soil_hydraulics import least_liquid

__physics_contract__ = {
    "scheme": "water table and lateral drainage (CLM5)",
    "units": {"liquid": "m3/m3", "ice_volume": "m3/m3", "slope_deg": "degree", "drainage": "1/s"},
    "signs": {"drainage": "out_of_layer"},
    "conserves": ["water"],
    "differentiable": True,
    "reference": "Lawrence et al. (2019) CLM5 technical note 2.7.5",
    "idealized_test": "tests/land/unit/test_water_table.py",
}

_FULL = 0.9                      # filled share of the pores that counts as saturated (sat_lev)
_BASEFLOW_PER_S = 1.0e-6         # [m/s] per m of saturated soil and unit slope (baseflow_scalar)
_LEAST_SLOPE_DEG = 0.2           # initVerticalMod
_LEAST_YIELD = 0.02
_MOST_AT_ONCE = 0.5              # numerics: share of the liquid a layer can give that may leave in a step
_LEAST_SOIL_M = 0.4              # zmin_bedrock
_ROCK_WET = 1.0e-6               # [m3/m3] numerics: round-off of a start file's dry rock


def bedrock_layers(depth_m, z_interface):
    """(ncol, n_layers) True for rock, as CLM5 counts: the layer that holds the depth to bedrock
    ``depth_m`` [m] is the last with soil, at most the 20th.  Where that would lie above the layer
    at 0.4 m the file means no bedrock (0 on ice sheets) and all 20 hold soil."""
    lower = jnp.asarray(z_interface)[1:]
    upper = jnp.asarray(z_interface)[:-1]
    least = jnp.max(jnp.where(upper < _LEAST_SOIL_M, upper, 0.0))
    depth = jnp.asarray(depth_m)[:, None]
    return ((depth > least) & (upper >= depth)) | (jnp.arange(lower.size) >= CLM5_SOIL_LAYERS)


def refuse_water_in_rock(theta, bedrock, floor, dz, land, path):
    """Raise for a start file whose soil water lies in layers that are rock in this run: it could
    neither move nor be used, and to drop it would lose water."""
    wet = np.where(np.asarray(bedrock) & np.asarray(land)[:, None], np.asarray(theta) - np.asarray(floor), 0.0)
    if (wet > _ROCK_WET).any():
        raise ValueError(
            f"land IC {path}: water in the bedrock of {int((wet > _ROCK_WET).any(1).sum())} land columns, at most "
            f"{float((np.maximum(wet, 0.0) * np.asarray(dz)).sum(1).max()) * constants.rho_water:.3g} kg/m2.  "
            "Rebuild the file for this run's depth to bedrock.")


def water_table_depth(filled, bedrock, grid, smoothing):
    """Depth of the water table [m], (ncol,): between the middles of two layers where the filled
    share of the pores (water and ice) passes 90 %; the bottom of the first layer if all is full, bedrock if the
    lowest layer of soil is not."""
    half = 0.5 * smoothing * (1.0 - _FULL)
    full = (smoothstep_cubic(0.5 + 0.5 * (filled - _FULL) / half) if smoothing else
            jnp.where(filled > _FULL, 1.0, 0.0))
    full = jnp.where(bedrock, 1.0, full)
    all_from = jnp.cumprod(full[:, ::-1], axis=1)[:, ::-1]              # this layer and all below full
    first = jnp.concatenate([all_from[:, 1:], jnp.ones_like(full[:, :1])], 1) - all_from
    sharp = 1.0 / half if smoothing else jnp.inf
    over = positive_part_c1(filled[:, 1:] - _FULL, sharp)
    under = positive_part_c1(_FULL - filled[:, :-1], sharp)
    between = over + under
    share = jnp.where(between > 0.0, over / jnp.where(between > 0.0, between, 1.0), 0.0)
    table = grid.z_node[1:] - grid.dz_interface * share
    bottom = jnp.sum(jnp.where(bedrock, 0.0, grid.dz), 1)
    lowest = bedrock[:, 1:] & ~bedrock[:, :-1]
    table = jnp.where(lowest, bottom[:, None], table).at[:, 0].set(grid.z_interface[1])
    return jnp.sum(first[:, :-1] * table, 1) + all_from[:, 0] * grid.z_interface[1]


def lateral_drainage(liquid, ice_volume, bedrock, hydraulics, grid, slope_deg, ice_exponent, dt, smoothing, drawn=0.0):
    """``(drainage, table)``: water that leaves each layer sideways [1/s] (volume per volume of
    soil) and the depth of the water table [m].  ``drawn`` [1/s]: what roots take in the same step,
    which goes first."""
    pores = hydraulics.theta_sat
    table = water_table_depth((liquid + ice_volume) / pores, bedrock, grid, smoothing)
    upper, lower, dz = grid.z_interface[:-1], grid.z_interface[1:], grid.dz
    deep = table[:, None]
    # ice of the layers from the one above the table down to CLM5's last, rock among them
    n = CLM5_SOIL_LAYERS
    into = (lower[1:n] - deep) / dz[1:n]
    counted = jnp.concatenate([
        smoothstep_cubic(0.5 + into / smoothing) if smoothing else jnp.where(into >= 0.0, 1.0, 0.0),
        jnp.ones_like(deep)], 1) * dz[:n]
    ice = jnp.where(bedrock, 0.0, min_rel(ice_volume / pores, 1.0, smoothing))[:, :n]
    held = 10.0 ** (-ice_exponent * jnp.sum(counted * ice, 1) / jnp.sum(counted, 1))
    bottom = jnp.sum(jnp.where(bedrock, 0.0, dz), 1)
    flow = _BASEFLOW_PER_S * held * jnp.tan(jnp.deg2rad(jnp.maximum(slope_deg, _LEAST_SLOPE_DEG))) * (bottom - table)
    # taken from the table downwards, from each layer what its specific yield lets go
    wet = min_rel(positive_part_c1((lower - deep) / dz, 1.0 / smoothing if smoothing else jnp.inf), 1.0, smoothing)
    suction = jnp.maximum(deep, upper) / -hydraulics.psi_sat
    gives = max_rel(pores * (1.0 - (1.0 + suction) ** (-1.0 / hydraulics.b_ch)), _LEAST_YIELD, smoothing)
    room = jnp.where(bedrock, 0.0, min_rel(
        gives * wet, _MOST_AT_ONCE * jnp.maximum(
            liquid - least_liquid(hydraulics) - jnp.maximum(drawn, 0.0) * dt, 0.0), smoothing)) * dz
    taken = min_rel((flow * dt)[:, None], jnp.cumsum(room, 1), smoothing)
    return jnp.diff(taken, axis=1, prepend=0.0) / (dz * dt), table
