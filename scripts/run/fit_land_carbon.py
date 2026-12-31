"""Fit the land model's plant parameters to satellites and flux towers by gradient descent.

A small network maps static predictors of a place (position, plant type, climate) to its plant
parameters and to its live carbon pools on the first day. One update runs several years side by
side for ALL training places, takes the gradient of the misfit through every hour, and moves the
network by one Adam step. No observation drives the model, so the fitted model can also look ahead.

An hourly update takes a graphics card two hours, too long for the some hundred that tell the plant
types apart. So the network is fitted in daily steps first (``steps: daily``, seconds per update on a
few processor cores): the carbon pools alone, with photosynthesis, evaporation and water storage of an
hourly run, scaled as leaves and stomata change them (``legoesm.land.carbon.daily_year``). An hourly
run with the result shows how good that was and drives the next daily fit. Hourly updates can begin from
the daily fit's network (``start_network``).

Observed, as monthly means (``COMPARED``): leaf area, live biomass, fluorescence, photosynthesis and
evaporation at flux towers, and changes of water storage. Each counts as a share of its variance,
times the weight that the configuration gives it; those it does not name are only scored. Fluorescence
is TROPOMI's own, measured since May 2018. A network stands between it and the model: photosynthesis
times the yield that the network knows from the month's weather and the plants, learned once at flux
towers (``fit_fluorescence_network.py``), is what TROPOMI should have seen. A tower stands for its whole
2-degree cell, unless the land around it is irrigated; a fifth of them never enter, nor does any that shares
a cell with one of these. Water storage is used only where the model has the water that GRACE weighs and
plants control it (``storage_places``), and as change within a year.

Wood takes decades to follow its growth, so not the wood pool but the growth of a year is compared
with the observed biomass: with the wood that this growth, less what the year's fires and people take
(harvest: LUH3, mean of the training years), would hold at the model's default lifetime of wood, 27 years
(tropical plots: median 50 for stems alone, Galbraith et al. 2013, Plant Ecol. Divers. 6, 139;
shorter with branches and coarse roots). Growth has to be right here, because it shares its carbon
with leaves and roots; the lifetime is refined later (``fit_slow_carbon.py``) with the same map, which
fixes what harvest leaves of the growth times the lifetime, not each. What supports this split: per
area of trees the target asks for 508 gC/m2/yr, harvest not counted, at ten Amazonian plots that measure
432 (260 to 580; stems, branches and coarse roots, Aragao et al. 2009, Biogeosciences 6, 2759, Table 3),
while the default parameters grow 1,113. Compare the fitted growth with such plots before the lifetime
is refined. The wood pools start at the observed biomass, so that they respire what they should. Leaves
and fine roots, some 5 to 10 % of the observed biomass, count as wood.

In daily steps an update is the free run through all training years with its gradient. In the hourly
fit gradients do not cross a year boundary, because more years in a row do not fit on a card: there
``series`` years run side by side, and each hands its end state on, so that the next update continues
with the following year on states that the fit's own parameters made. The score is the free-running
2001-2023 run of the hourly model (``--evaluate``), never the training misfit.

The batch is this large because the land step costs nearly the same for 4,096 as for 16,384 places
(0.47 against 0.54 s per model hour with its gradient on an A100, measured 2026-12-25).

Physics and budgets are those of the LMIP driver's land step, with the fires of the year; nothing is
added or clipped here.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_lmip_biophys import U_MIN, args_from_config, build_land_model, grid_latlon_rad, make_grid

from legoesm import constants, thermo
from legoesm.core import coupling_fields
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.nonlinear import ROOT
from legoesm.grids import regridding
from legoesm.land import observation_operators as observations
from legoesm.land.observation_operators import DRIVER_PLANT_COVER, MOST_IRRIGATED, SECONDS_PER_DAY
from legoesm.land.boundary_data import (
    apply_canopy_updater, cover_fracs, dominant_pft_index, glacier_mask, precompute_canopy_updater, slice_canopy_updater,
)
from legoesm.land.canopy.plant_hydraulics import LEAF_AREA_PER_CARBON, LEAF_LIFE_YEARS
from legoesm.land.carbon.config import CarbonConfig, PER_COLUMN_FIELDS, __param_spec__
from legoesm.land.carbon.daily_year import WaterRuns, daily_year, leaf_crowding, potential_photosynthesis, water_of_year, water_runs
from legoesm.land.carbon.fire import burning_at, clm5_fire_params
from legoesm.land.carbon.global_init import with_fitted_parameters
from legoesm.land.forcing import cru_jra, load_annual_co2, load_burned_area, load_dead_trees, solar, stage_forcing
from legoesm.land.forcing.wood_harvest import load_wood_harvest
from legoesm.land.land_use_change import yearly_harvest
from legoesm.land.lmip_config import load_config
from legoesm.land.multilayer_land import init_multilayer_land_state, step_multilayer_land_with_diagnostics
from legoesm.land.restart import load_land_restart, merge_land_restart_into_template
from legoesm.land.soil_grid import make_soil_grid
from legoesm.land.soil_hydraulics import psi_from_theta
from legoesm.land.surface_params import CLM5_PFT_NAMES
from legoesm.ml.physics.model import apply_dense_mlp, init_dense_mlp
from legoesm.ml.training import load_checkpoint, save_checkpoint
from legoesm.parallel.column_shard import create_column_mesh, on_each_device, replicate, shard_columns_axis
from legoesm.training.inert_params import assert_no_inert

DAYS_PER_YEAR = 365                      # the forcing calendar has no leap days
WEATHER_CODE = (cru_jra, solar, regridding, coupling_fields, thermo, constants)   # modules that shape the stored weather

# Parameters the observations respond to. Litter and soil-carbon rates have no feedback on them:
# they stay at their defaults until a soil-carbon observation is assimilated. The turnover of wood is fitted
# to the biomass by the second stage (fit_slow_carbon.py). Here the observations feel wood only by the respiration it
# costs: free, its turnover and its first pool leave plants without the wood that they have.
PARAMETERS = ('half_share_lai', 'f_root', 'reserve_share', 'leaf_lifespan', 'tor_root', 'LCMA',
              'Bday', 'Fday', 'clab_release_period', 'leaf_fall_period', 'leaf_capacity_scale', 'stomatal_slope_scale')
INITIAL_POOLS = ('C_fol', 'C_lab', 'C_root')
SHED_EVERY_YEAR = 1.1                    # leaf life [yr] of plants that drop their leaves every year: the leaf fall of DALEC990 needs more than 1

# A place-year that fails or breaks one of the first three is left out of the update and logged;
# more than FAILED_SHARE of them, or too many unsolved hours overall, stops the fit.
UNSOLVED_CAP = .05                       # share of hours whose canopy solve did not converge
UNDONE_CAP = 5e-3                        # share of hours the land step took back
STEEPNESS_CAP = 30.                      # slope per unit of the network's output, for every year that the gradient runs through, see steepness(); sound ones at the defaults: up to 4.2
FAILED_SHARE = 1e-3
UNSOLVED_MEAN_CAP = 1e-3


def broken(shares):
    """Place-years that rest on too many hours the model could not solve."""
    return (shares['failed'] > 0) | (shares['unsolved'] > UNSOLVED_CAP) | (shares['undone'] > UNDONE_CAP)


# --- network: static predictors of a place -> its parameters ---------------------------------

def static_predictors(lat, lon, pft, n_pft):
    """Intercept, position on the sphere (radians in) and one-hot dominant plant type."""
    return jnp.concatenate((jnp.ones((len(lat), 1)), jnp.sin(lat)[:, None], jnp.cos(lat)[:, None],
                            jnp.sin(lon)[:, None], jnp.cos(lon)[:, None], jax.nn.one_hot(pft, n_pft)), axis=1)


def climate_numbers(warmth, rain):
    """(column, 6): mean, lowest and highest monthly temperature, mean and lowest monthly rain (as logarithms), and the share of
    months above 5 deg C.  Air temperature [K] and rain [mm/day]: (year, month, column)."""
    season, wet = warmth.mean(0), rain.mean(0)
    return np.stack([season.mean(0), season.min(0), season.max(0), np.log(wet.mean(0) + LEAST_RAIN), np.log(wet.min(0) + LEAST_RAIN),
                     (warmth > constants.T_freeze + LEAST_WARMTH).mean((0, 1))], axis=1)


def climate_predictors(warmth, rain, vegetated):
    """:func:`climate_numbers`, standardised over the ``vegetated`` columns."""
    x = climate_numbers(warmth, rain)
    return (x - x[vegetated].mean(0)) / x[vegetated].std(0)


def init_network(n_input, width, *, key):
    return init_dense_mlp(n_input, len(PARAMETERS) + len(INITIAL_POOLS), width, 3, key=key)


def leaves(lai, cover):
    """Leaf area of the plant-covered part, from that of the land; 0 where a main plant type covers nothing."""
    return lai * (cover > 0.) / np.where(cover > 0., cover, 1.)


def leaf_area_of_types(lai, pft, area, n_pft):
    """Mean observed leaf area (year, month, place) at the places of every main plant type, by area; of all places for a type without any."""
    seen = np.isfinite(lai)
    place = np.where(seen, lai, 0.).sum((0, 1)) / np.maximum(seen.sum((0, 1)), 1)
    weight = area * seen.any((0, 1)) * (pft == np.arange(n_pft)[:, None])
    none = weight.sum(1) == 0
    weight[none] = weight.sum(0)
    return weight @ place / weight.sum(1)


def plant_defaults(pft, leaf_area):
    """Where the fit starts at places with these main plant types, and what its prior holds it to: the defaults of CarbonConfig,
    CLM5's table for the leaves, and as much growth for leaves and reserve as the fixed shares give at the ``leaf_area`` of the type
    (:func:`leaf_area_of_types`, of the training places).

    What a leaf area costs in a year is its carbon over its life, and the satellites see little more than this ratio: from one
    default for all plants the fit gave conifers needles of a quarter of their weight and shed them every year.
    """
    default = CarbonConfig()
    fixed = default.f_fol + (1. - default.f_fol) * default.f_lab
    half, (lo, hi) = leaf_area[pft] * fixed / (1. - fixed), __param_spec__['CarbonConfig']['params']['half_share_lai']['bounds']
    if not np.all((lo < half) & (half < hi)):
        raise ValueError(f'a leaf area of {leaf_area} for the plant types starts half_share_lai outside its range')
    return {name: getattr(default, name) for name in PARAMETERS} | dict(
        half_share_lai=half,
        leaf_lifespan=np.maximum(LEAF_LIFE_YEARS, SHED_EVERY_YEAR)[pft], LCMA=1. / np.asarray(LEAF_AREA_PER_CARBON)[pft])


def place_values(network, reference, predictors, default):
    """Per-place parameters inside their declared bounds, and log-factors on the initial pools.

    ``reference`` is the untrained network: subtracting its output starts every place at its
    ``default`` (:func:`plant_defaults`) while all layers still receive a gradient at the first update.
    """
    def run(net):
        return jax.vmap(lambda x: apply_dense_mlp(*net, x, activation=jax.nn.relu))(predictors)
    delta = run(network) - run(reference)
    spec, parameters = __param_spec__['CarbonConfig']['params'], {}
    for i, name in enumerate(PARAMETERS):
        lo, hi = spec[name]['bounds']
        share = (default[name] - lo) / (hi - lo)
        parameters[name] = lo + (hi - lo) * jax.nn.sigmoid(jnp.log(share) - jnp.log1p(-share) + delta[:, i])
    return dict(parameters=parameters,
                initial={n: delta[:, len(PARAMETERS) + i] for i, n in enumerate(INITIAL_POOLS)})


# Expected spread around the default; 1 for all others. The table values of the leaf traits are well observed.
PRIOR_WIDTH = {'leaf_capacity_scale': .35, 'stomatal_slope_scale': .25, 'leaf_lifespan': .35, 'LCMA': .35}


def steepness(slopes, values, is_first, misfit):
    """Largest slope of each place-year per unit of the network's output (see :func:`place_values`),
    over its own misfit or the mean one if that is larger: a well fitted place has little misfit left.
    ``misfit`` is NaN where a place-year is left out already."""
    spec, each = __param_spec__['CarbonConfig']['params'], [np.where(is_first, a, 0.) for a in slopes['initial'].values()]
    for name, slope in slopes['parameters'].items():
        (lo, hi), v = spec[name]['bounds'], values['parameters'][name]
        each.append(slope * (v - lo) * (hi - v) / (hi - lo))
    return np.abs(np.stack(each)).max(0) / np.maximum(misfit, np.nanmean(misfit))


def prior(values, default):
    """Squared distance from the defaults: log-ratio, logit for fractions, circular for dates."""
    total = jnp.asarray(0.)
    for name, value in values['parameters'].items():
        base = default[name]
        if name in ('f_root', 'reserve_share'):
            d = jnp.log(value / (1 - value)) - jnp.log(base / (1 - base))
        elif name in ('Bday', 'Fday'):
            d = 2 * jnp.sin(jnp.pi * (value - base) / DAYS_PER_YEAR)
        else:
            d = jnp.log(value / base)
        total += jnp.mean((d / PRIOR_WIDTH.get(name, 1.)) ** 2)
    for name, d in values['initial'].items():
        total += jnp.mean((d / PRIOR_WIDTH.get(name, 1.)) ** 2)
    return total


def spread(values, is_first, series):
    """Repeat per-place values for every series; only the first year starts from fitted pools."""
    return dict(parameters={k: jnp.tile(v, series) for k, v in values['parameters'].items()},
                initial={k: jnp.where(is_first, jnp.tile(v, series), 0.) for k, v in values['initial'].items()})


# --- one year of the land model --------------------------------------------------------------

def wood_at_rest(before, after, tor_wood, days, harvest):
    """Wood [gC/m2] of a place that always grew as in these ``days``, lost wood at the default rate and ``harvest`` [gC/m2/day] to people.

    The growth is that of :math:`dW/dt = growth - k W`, without harvest, as the year ran; it is net of its fires and of the respiration that wood paid.
    """
    rate = lambda tor: -jnp.log1p(-tor)                  # the land step takes 1 - (1 - tor)^days
    k = rate(tor_wood)
    growth = k * (after - before * jnp.exp(-k * days)) / -jnp.expm1(-k * days)
    return (growth - harvest) / rate(CarbonConfig().tor_wood)


# The way back runs every hour again from the stored start of its day, with the canopy solutions of the
# way there. A year of them (six per hour, 57 GB for 21,000 place-years) does not fit on the card beside
# the weather: only the first ``kept_blocks`` days keep theirs, each other day is solved a second time.
keep_solutions = functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.save_only_these_names(ROOT))


class Batch(NamedTuple):
    """Everything a year needs besides parameters and start; place-years are the columns."""
    forcing: Any                         # AtmToSurface, (hours, place-years)
    frozen_fraction: Any
    canopy: Any                          # inputs of the per-step canopy properties
    model: Any
    lat: jax.Array
    dt: float
    month: jax.Array                     # month of every step
    steps_in_month: jax.Array
    chunk: int                           # steps per rematerialised block (a day)
    kept_blocks: int                     # so many first blocks keep their canopy solutions on the card
    harvest: jax.Array                   # wood that people take, for wood_at_rest [gC/m2/day]
    burned_area: jax.Array               # share of the land that burns, (month of the year, place-years)


def bad_places(tree, n):
    """(n,) bool: any non-finite number among a place's entries."""
    bad = jnp.zeros(n, bool)
    for a in jax.tree.leaves(tree):
        if jnp.issubdtype(a.dtype, jnp.inexact):
            bad |= jnp.any(~jnp.isfinite(a.reshape(n, -1)), axis=1)
    return bad


class DailyBatch(NamedTuple):
    """What a year in daily steps needs; place-years are the columns."""
    potential: jax.Array                 # photosynthesis that the hourly run allows, see daily_year [gC/m2/day], (day, place-years)
    light: jax.Array                     # share of the day with the sun up
    temperature: jax.Array               # of the ground in the light and in the dark [K], (day, 2, place-years)
    precipitation: jax.Array             # [kg/m2/s]
    water: WaterRuns                     # evaporation and water storage in hourly runs, (month, place-years)
    crowding: jax.Array                  # what leaves take from each other besides light, (month, place-years)
    carbon: Any                          # CarbonConfig
    lat: jax.Array
    cover: jax.Array                     # share of the column with plants
    harvest: jax.Array                   # as in Batch
    burned_area: jax.Array


def with_first_pools(carbon, values):
    return carbon._replace(**{n: getattr(carbon, n) * jnp.exp(v) for n, v in values['initial'].items()})


def forward_days(values, batch, start):
    """:func:`forward_year` for the carbon pools alone, with the water of hourly runs, and no hour that could stay unsolved."""
    config, carbon, n = batch.carbon._replace(**values['parameters']), with_first_pools(start[1], values), len(batch.lat)
    (leaf, gpp, _), end = daily_year(carbon, config, batch.potential, batch.crowding, batch.light, batch.temperature, batch.precipitation, batch.lat, batch.burned_area)
    evaporation, storage = water_of_year(batch.water, leaf / config.LCMA, config.stomatal_slope_scale)
    monthly = dict(LAI=observations.lai_grid_mean(leaf, config.LCMA, batch.cover), GPP=gpp, ET=evaporation, TWS=storage,
                   biomass=wood_at_rest(carbon.C_wood, end.C_wood, config.tor_wood, DAYS_PER_YEAR, batch.harvest)[None])
    never = jnp.zeros(n)
    return monthly, dict(failed=bad_places((leaf.T, gpp.T, evaporation.T, storage.T, end), n) + never, unsolved=never, undone=never), (None, end)


def forward_year(values, batch, start):
    """Monthly means of what is observed, the year's :func:`wood_at_rest`, per-place shares of failed hours, and the end state.

    Evaporation is the land step's own water flux, as in the driver.

    An unsolved hour books no carbon uptake, exactly as the land step does.
    """
    if isinstance(batch, DailyBatch):
        return forward_days(values, batch, start)
    model = batch.model._replace(carbon=batch.model.carbon._replace(**values['parameters']))
    state, carbon = start[0], with_first_pools(start[1], values)
    n, wood_before, dz = len(batch.lat), carbon.C_wood, make_soil_grid(model.soil_grid).dz

    @keep_solutions
    def step(carry, xs):
        state, carbon, monthly, hours = carry
        forcing, k, month = xs
        doy = k * batch.dt / SECONDS_PER_DAY
        canopy, _ = apply_canopy_updater(batch.canopy, state.theta_soil[:, 0], doy, None)
        new, response, carbon_new, surface = step_multilayer_land_with_diagnostics(
            state, forcing, model, U_MIN, batch.dt, lat=batch.lat, land_params=canopy, doy=doy,
            carbon_state=carbon, soil_frozen_fraction=batch.frozen_fraction, burning=burning_at(batch.burned_area, doy, batch.dt))
        undone = surface.fallback_rejected
        unsolved = surface.fallback | undone
        # The canopy solver's memory is NaN by design where it never converged.
        failed = (surface.held & ~undone) | bad_places((new._replace(canopy_x=None), response, carbon_new, surface.gpp), n)
        now = dict(LAI=observations.lai_grid_mean(carbon_new.C_fol, model.carbon.LCMA, 1 - canopy.FNonVeg),
                   GPP=jnp.where(unsolved | surface.held, 0., surface.gpp) * SECONDS_PER_DAY,
                   ET=observations.et_mm_day(response.surface_mass_flux),
                   TWS=observations.total_water_storage(new, dz))
        monthly = {name: monthly[name].at[month].add(v) for name, v in now.items()}
        hours = {name: hours[name] + v for name, v in dict(failed=failed, unsolved=unsolved, undone=undone).items()}
        return (new, carbon_new, monthly, hours), None

    def block(carry, xs):
        return jax.lax.scan(step, carry, xs)

    steps = len(batch.month)
    xs = jax.tree.map(lambda a: a.reshape((-1, batch.chunk) + a.shape[1:]), (batch.forcing, jnp.arange(steps), batch.month))
    zero = {k: jnp.zeros((12, n)) for k in ('LAI', 'GPP', 'ET', 'TWS')}, {k: jnp.zeros(n) for k in ('failed', 'unsolved', 'undone')}
    carry = state, carbon, *zero
    for remember, part in ((keep_solutions, slice(batch.kept_blocks)), (jax.checkpoint, slice(batch.kept_blocks, None))):
        blocks = jax.tree.map(lambda a: a[part], xs)
        if len(blocks[1]):
            carry, _ = jax.lax.scan(remember(block), carry, blocks)
    state, carbon, monthly, hours = carry
    monthly = {k: v / batch.steps_in_month[:, None] for k, v in monthly.items()}
    monthly['biomass'] = wood_at_rest(wood_before, carbon.C_wood, model.carbon.tor_wood,
                                      (steps - hours['unsolved']) * batch.dt / SECONDS_PER_DAY, batch.harvest)[None]     # unsolved hours leave the pools alone
    return monthly, {k: v / steps for k, v in hours.items()}, (state, carbon)


# Observed stream (of ``load_driver_month``) -> what the model has for it.  The configuration says which ones the
# fit uses, with what weight; the others are only scored.
COMPARED = {'LAI': 'LAI', 'biomass': 'biomass', 'TROPOMI': 'GPP', 'gpp_fluxnet': 'GPP', 'et_fluxnet': 'ET', 'GRACE': 'TWS', 'ET': 'ET'}
TOWERS = ('gpp_fluxnet', 'et_fluxnet')
STORAGE_TREND = 10.                      # [mm/year]
STORAGE_MONTHS = 6                       # of a year that must be seen, on average and in the year itself
MOST_OPEN_WATER = 5.                     # [% of the column]
MOST_RAIN = 1500.                        # [mm/year]
MOST_ICE = .01                           # share of glaciers in the column or in one next to it
LEAST_WARMTH = 5.                        # mean temperature of the year, and of a month that counts as warm [deg C]
LEAST_RAIN = .05                         # [mm/day], so that a month without any has a logarithm
SAME_LEAVES = .01                        # leaf area that two hourly runs which were given the same may differ by (5e-4 found: it is set once a day)
MOST_NEEDLES = .3                        # share of evergreen conifers in the column above which leaf area counts only
NEEDLE_WARMTH = 10.                      # in months warmer than this [deg C]
BOTH_SENSORS = (2002, 7)                 # first month with MODIS on two satellites; leaf area counts from then on (load_observed)


def departures(storage, seen):
    """(..., month, place) minus the mean over the months seen: satellites weigh changes of water, not its amount."""
    mean = jnp.sum(jnp.where(seen, storage, 0.), axis=-2, keepdims=True) / jnp.maximum(jnp.sum(seen, axis=-2, keepdims=True), 1)
    return storage - mean


def predicted(name, monthly, seen, light):
    """What the model has for an observed stream, (..., month, place); ``light``: fluorescence per photosynthesis, 0 where TROPOMI saw nothing."""
    value = monthly[COMPARED[name]]
    return departures(value, seen) if name == 'GRACE' else value * light if name == 'TROPOMI' else value


def misfit(values, batch, start, observed, weight, light):
    """Weighted squared error of every observed stream. Place-years are independent, so each keeps its own gradient."""
    monthly, shares, end = forward_year(values, batch, start)
    def error(name):
        seen = jnp.isfinite(observed[name])
        return weight[name] * jnp.sum(jnp.where(seen, predicted(name, monthly, seen, light) - jnp.where(seen, observed[name], 0.), 0.) ** 2, axis=0)
    each = {name: error(name) for name in observed}
    return sum(jnp.sum(e) for e in each.values()), (each, monthly, shares, end)


def misfit_in_a_row(values, rows, start):
    """:func:`misfit` summed over years in a row, each from the end of the one before: (total, (misfit of every stream, shares of failed
    hours, both (year, column), and the end states)).  ``rows``: the inputs of :func:`misfit` for every year.

    A gradient through one year alone does not see that leaves of several years carry its changes on: with it the fit gave conifers
    needles that are shed every year, and let plants of dry and cold places die out.
    """
    parts = []
    for batch, observed, weight, light in rows:
        total, (each, _, shares, start) = misfit(values, batch, start, observed, weight, light)
        parts.append((total, each, shares, start))
        values = {**values, 'initial': jax.tree.map(jnp.zeros_like, values['initial'])}        # the fitted pools are those of the first year
    total, each, shares, ends = zip(*parts, strict=True)
    return sum(total), (*(jax.tree.map(lambda *a: jnp.stack(a), *x) for x in (each, shares)), ends)


run_year = eqx.filter_jit(forward_year)
misfit_gradient = eqx.filter_jit(eqx.filter_value_and_grad(misfit_in_a_row, has_aux=True))


def shared_out(values, rows, start):
    """(:func:`misfit_gradient`, ``rows``) for a fit in daily steps with its places shared out over the devices of this machine; the total is left out.

    Places are independent: every device takes its own and runs the days by itself.  As many devices take part as divide the places.
    How a processor node gets a device for every core: config/lmip/gcb2026_leaf_area_fit_daily.yaml.
    """
    n = len(values['parameters'][PARAMETERS[0]])
    mesh = create_column_mesh(max(k for k in range(1, len(jax.local_devices()) + 1) if n % k == 0))
    if mesh.size == 1:
        return misfit_gradient, rows
    axes = lambda tree: jax.tree.map(lambda a: a.ndim - 1 if a.shape[-1:] == (n,) else -1, tree)
    arrays, others = eqx.partition((values, rows, start), eqx.is_array)
    def own(*arrays):
        (_, aux), slopes = misfit_gradient(*eqx.combine(arrays, others))
        return (None, aux), slopes
    run = on_each_device(own, mesh, axes(arrays), axes(jax.eval_shape(own, *arrays)))
    laid_out = jax.tree.map(lambda a, axis: replicate(a, mesh) if axis < 0 else shard_columns_axis(a, mesh, axis), arrays[1], axes(arrays[1]))
    return lambda *args: run(*eqx.filter(args, eqx.is_array)), eqx.combine(laid_out, others[1])


# --- data ------------------------------------------------------------------------------------

def select_places(tree, index, n):
    """Column arrays (first axis = place) cut or repeated by index; everything else shared."""
    return jax.tree.map(lambda a: a[index] if getattr(a, 'ndim', 0) and a.shape[0] == n else a, tree)


def driver_months(cfg, ex):
    """Reader of the satellite file, ``'2001-07'`` -> its streams on the model grid, and the columns that no held-out tower touches."""
    import xarray as xr
    with xr.open_dataset(cfg['driver_file']) as ds:
        lat, lon = np.asarray(ds.lat), np.asarray(ds.lon)
        water, rain, warmth = (np.asarray(ds[n]).reshape(-1) for n in ('WATER', 'MAP', 'MAT'))       # percent of a whole native cell, mm/yr, deg C
        cover = np.stack([np.asarray(ds[n]).reshape(-1) for n in DRIVER_PLANT_COVER])
    eligible = observations.native_land_fraction(water, np.all(np.isfinite(cover), axis=0))
    weights = observations.spatial_weights(lat, lon, np.unique(np.rad2deg(ex.lat)), np.unique(np.rad2deg(ex.lon)))
    mean = lambda v, where: np.asarray(observations.aggregate_observations(v, weights, where, min_coverage=0.).value)
    whole = np.ones(water.size)
    irrigated = observations.irrigated_share(cfg, lat, lon)
    storage = storage_places(mean(water + cover[DRIVER_PLANT_COVER.index('WET')], whole), mean(irrigated, whole),
                             mean(rain, eligible), mean(warmth, eligible), np.asarray(ex.gsd.f_glacier)[0], len(np.unique(ex.lat)))
    read = lambda month: observations.load_driver_month(
        cfg['driver_file'], month, weights, eligible, model_land_fraction=np.asarray(ex.gsd.f_land)[0],
        groundwater_ok=storage, glacier_columns=glacier_mask(ex.gsd), native_training=irrigated <= MOST_IRRIGATED,
        fluorescence=(cfg['fluorescence_file'], ex.fluorescence_network))[0]
    return read, np.asarray(observations.uncontaminated_training_cells(weights, ex.held_towers))


def storage_places(open_water, irrigated, rain, warmth, glacier, rows):
    """Columns where GRACE weighs water that the model has and that plants control, by facts that do not depend on the model.

    The model keeps water in soil, snow, on leaves and in ponds.  It has no lakes, rivers, floodplains, glaciers or deep
    aquifers, and nobody irrigates in it.  So a column needs little open water, wetland and irrigated land [%], at most
    MOST_ICE of glaciers in it and in each column next to it, as GRACE sees some 300 km around, and less rain than
    MOST_RAIN [mm/yr]: where it is wetter, much of a season's water waits in rivers, floodplains and aquifers (rivers and
    floodplains alone make a quarter of the changes in the Amazon basin: Getirana et al. 2017, doi:10.1002/2017GL074684).
    Where a year is colder than LEAST_WARMTH, most of a season's change is snow: the model holds too much of it and melts it
    too early, which no plant can put right.
    """
    from scipy.ndimage import maximum_filter
    ice = maximum_filter(np.asarray(glacier).reshape(rows, -1), size=3, mode=('nearest', 'wrap')).reshape(-1)
    return (open_water <= MOST_OPEN_WATER) & (irrigated <= MOST_IRRIGATED) & (rain <= MOST_RAIN) & (warmth >= LEAST_WARMTH) & (ice <= MOST_ICE)


def leaves_seen(warmth, cover):
    """(calendar month, column): whether the satellite's leaf area counts.

    Snow hides leaves, so months below freezing do not.  Over evergreen conifers MODIS falls from 3.0 in July to .5 in winter
    and is already low in spring and autumn, while the needles, which live for years, hardly change (Heiskanen et al. 2012,
    doi:10.1016/j.rse.2012.08.001): there only months above NEEDLE_WARMTH count.  With every month the fit sheds all needles
    every year.  ``warmth``: mean temperature [K] of the calendar months; ``cover``: (column, plant type), shares.
    """
    needles = cover[:, [n.startswith('needleleaf_evergreen') for n in CLM5_PFT_NAMES]].sum(1)
    return warmth > constants.T_freeze + np.where(needles > MOST_NEEDLES, NEEDLE_WARMTH, 0.)


def storage_targets(storage, trained):
    """(year, 12, place) water storage [mm] as departures from the mean of each year.

    Pumped aquifers, oil fields and shrinking lakes are losses from year to year that the model does not have: the linear
    trend of the ``trained`` years is removed, and a place with a trend above STORAGE_TREND is not used at all.
    """
    flat = storage.reshape(-1, storage.shape[-1])
    t = np.arange(len(flat))[:, None] / 12.
    seen = np.isfinite(flat) & np.repeat(trained, 12)[:, None]
    months = np.maximum(seen.sum(0), 1)
    centre = np.where(seen, t, 0.).sum(0) / months
    slope = np.where(seen, (t - centre) * np.nan_to_num(flat), 0.).sum(0) / np.maximum(np.where(seen, (t - centre) ** 2, 0.).sum(0), 1e-9)
    kept = (np.abs(slope) <= STORAGE_TREND) & (months >= STORAGE_MONTHS * trained.sum())
    left = np.where(kept, flat - slope * t, np.nan).reshape(storage.shape)
    count = np.isfinite(left).sum(1, keepdims=True)
    return np.where(count >= STORAGE_MONTHS, left - np.nansum(left, axis=1, keepdims=True) / np.maximum(count, 1), np.nan)


def load_observed(cfg, ex, years, places):
    """{stream: (year, month or 1, place)}, whether a place's towers may be used, because no held-out one touches it, and the
    fluorescence per photosynthesis (year, month, place), 0 where TROPOMI saw nothing.

    Biomass is the mean of the training years, NaN where one is missing.  Leaf area before BOTH_SENSORS does not count: until May
    2002 it is 9 to 16 % less than in the same months of 2003 to 2019, and by August it is at their level, while the leaf area
    of Copernicus in the same file stays level.  So the record steps, not the plants, most likely with the second satellite: the
    file does not name its product, NASA's from both satellites (MCD15) begins on 4 July 2002.
    """
    read, towers_ok = driver_months(cfg, ex)
    months = [read(f'{y}-{m:02d}') for y in years for m in range(1, 13)]
    field = lambda name: np.stack([np.asarray(r[name].value)[places] for r in months]).reshape(len(years), 12, -1)
    observed, trained = {name: field(name) for name in COMPARED}, np.asarray(years) < cfg['held_out_from']
    both = np.array([[(y, m) >= BOTH_SENSORS for m in range(1, 13)] for y in years])[..., None]
    observed['LAI'] = np.where(both & leaves_seen(ex.weather_months()[0].mean(0), np.nan_to_num(np.asarray(cover_fracs(ex.gsd))))[:, places], observed['LAI'], np.nan)
    observed['biomass'] = np.tile(np.mean(observed['biomass'][trained, 6], axis=0), (len(years), 1, 1))
    observed['GRACE'] = storage_targets(observed['GRACE'], trained)
    return observed, towers_ok[places], np.nan_to_num(field('yield'))


def start_from_biomass(start, biomass, woody):
    """January state whose wood is the observed biomass, where there is one and trees or shrubs grow."""
    state, carbon = start
    return state, carbon._replace(C_wood=np.where(np.isfinite(biomass) & (np.asarray(woody) > 0), biomass, carbon.C_wood))


def stream_weight(name, observed, area, series):
    """(year, place): makes the squared error of a stream, averaged over ``series`` years, a share of its variance.

    Every month seen counts by the area of its column, but where there are towers all columns count the same.
    """
    each = place_weight(name, area)
    seen = np.isfinite(observed) * each
    mean = np.nansum(observed * seen) / seen.sum()
    variance = np.nansum((observed - mean) ** 2 * seen) / seen.sum()
    return np.tile(each * len(observed) / (seen.sum() * variance * series), (len(observed), 1))


def place_weight(name, area):
    return np.ones(len(area)) if name in TOWERS else area


class Experiment:
    """The LMIP land set-up, its forcing and its January-1 states, on the host."""

    def __init__(self, cfg):
        from legoesm.core.precision import PrecisionPolicy, set_policy
        set_policy(PrecisionPolicy.fp64())
        self.cfg, lmip = cfg, load_config(cfg['lmip_config'])
        self.args = args_from_config(lmip, argparse.Namespace(output_dir='', restart_from=''))
        grid = make_grid(self.args.grid_type, self.args.resolution, self.args.lon_start)
        self.lat, self.lon = grid_latlon_rad(grid)
        self.n = len(self.lat)
        self.model, _, self.gsd, glacier, roots = build_land_model(self.args, grid)
        if not self.model.surface_scheme.use_prognostic_lai:
            raise ValueError('the fit needs leaf area from the leaf-carbon pool (use_prognostic_lai)')
        if self.model.carbon.leaf_allocation != 'by_leaf_area':
            raise ValueError('the fit needs a share of the leaves that follows their area (physics.leaf_allocation: by_leaf_area)')
        if any(getattr(self.model.carbon, p) != getattr(CarbonConfig(), p) for p in PARAMETERS):
            raise ValueError('the network starts from the default carbon parameters; the set-up has others')
        self.canopy = precompute_canopy_updater(self.gsd, glacier_alb=glacier, pft_root_params=roots,
                                                plant_mixture=self.model.surface_scheme.plant_mixture,
                                                vcmax25_scale=self.model.surface_scheme.vcmax25_scale_per_pft)
        if self.canopy.pft_years is not None:
            raise ValueError('one batch mixes years, so the land cover must not change with the year')
        self.pft, self.n_pft = dominant_pft_index(self.gsd), self.gsd.pft_frac.shape[-1]
        self.land = np.asarray(self.gsd.f_land)[0] > lmip.land_frac_min
        self.woody = np.broadcast_to(np.asarray(self.model.carbon.woody, float), (self.n,))
        self.vegetated = self.land & (np.asarray(self.canopy.lut_isveg)[self.pft] > 0)
        self.area = np.where(self.land, np.asarray(self.gsd.cell_area) * np.asarray(self.gsd.f_land)[0], 0.)
        self.cover = 1. - np.asarray(apply_canopy_updater(self.canopy, jnp.zeros(self.n), 0., None)[0].FNonVeg)
        with np.load(cfg['fluorescence_network']) as learned:
            self.fluorescence_network = dict(learned)
        self.held_towers = self.fluorescence_network['held_cells']
        years, where = range(cfg['first_year'], cfg['last_year'] + 1), (np.rad2deg(np.asarray(self.lat)), np.rad2deg(np.asarray(self.lon)))
        self.co2 = load_annual_co2(self.args.co2_file, years)
        self.harvest = wood_taken(cfg, self)
        self.burned_area = dict(zip(years, load_burned_area(self.args.burned_area_file, years, *where), strict=True))
        self.model = self.model._replace(carbon=self.model.carbon._replace(
            fire=clm5_fire_params(np.nan_to_num(np.asarray(cover_fracs(self.gsd))), load_dead_trees(self.args.burned_area_file, *where))))
        self.times = np.arange(round(DAYS_PER_YEAR * SECONDS_PER_DAY / self.args.dt)) * self.args.dt
        days = np.cumsum(observations.DAYS_IN_MONTH) * SECONDS_PER_DAY
        self.month = np.searchsorted(days, self.times, side='right')

    def forcing(self, year, places):
        """Hourly weather of ``year`` at ``places``; ``forcing_cache`` keeps it for every vegetated place."""
        kept_places = np.flatnonzero(self.vegetated)
        if not np.isin(places, kept_places).all():
            raise ValueError('weather is kept for vegetated places only')
        how = dict(data_dir=self.args.forcing_dir, source=self.args.forcing_source, cache_dir=self.args.forcing_cache_dir,
                   prefix=self.args.prefix, suffix=self.args.suffix, k_neighbors=self.args.k_neighbors, co2_ppmv=self.co2[year])
        key = hashlib.sha256(b''.join(np.asarray(a).tobytes() for a in (kept_places, self.lat, self.lon, self.times))
                             + json.dumps(how, sort_keys=True, default=str).encode()
                             + forcing_stamp(self.args.forcing_dir) + b''.join(Path(m.__file__).read_bytes() for m in WEATHER_CODE))
        kept = Path(self.cfg['forcing_cache']) / f'{year}_{key.hexdigest()[:16]}.npz'
        if not kept.exists():
            full = stage_forcing(self.lat, self.lon, self.times, year=year, allow_synthetic=False, **how)
            kept.parent.mkdir(parents=True, exist_ok=True)
            part = kept.with_suffix(f'.{os.getpid()}.npz')
            np.savez(part, **{k: np.asarray(v)[:, kept_places] for k, v in full._asdict().items() if v is not None})
            part.replace(kept)
        column = np.searchsorted(kept_places, places)
        with np.load(kept) as f:
            return AtmToSurface(**{k: f[k][:, column] for k in f.files})

    def run_means(self, tape, year, *names, folder=None):
        """((month or day, column) of every name, the run's settings) of the run that wrote the January-1 states, or of the one in ``folder``."""
        import xarray as xr
        path = run_file(folder or self.cfg['restart_dir'], tape, year)
        with xr.open_dataset(path, decode_times=False) as run:
            lat, lon = np.meshgrid(run.lat, run.lon, indexing='ij')
            whole = (len(run.time) == {'monthly': 12, 'daily': DAYS_PER_YEAR}[tape] and np.all(np.diff(run.time) > 0)
                     and float(run.n_steps.sum()) * run.attrs['dt'] == DAYS_PER_YEAR * SECONDS_PER_DAY)
            if (run.attrs['year_label'], run.attrs['tape_average']) != (str(year), 'mean') or not whole or not (
                    np.allclose(lat.ravel(), np.rad2deg(self.lat)) and np.allclose(lon.ravel(), np.rad2deg(self.lon))):
                raise ValueError(f'{path}: not the means of all of {year} on the grid of the fit')
            return [np.asarray(run[k].transpose('time', 'lat', 'lon'), float).reshape(-1, self.n) for k in names], run.attrs

    def weather_months(self):
        """Air temperature [K] and precipitation [mm/day] of the years of the fit, (year, month, column)."""
        warmth, rain = zip(*(self.run_means('monthly', y, 'T_air', 'precip')[0] for y in range(self.cfg['first_year'], self.cfg['held_out_from'])))
        return np.stack(warmth), np.stack(rain) * SECONDS_PER_DAY

    def climate(self):
        return climate_predictors(*self.weather_months(), self.vegetated)

    def january(self, year, places):
        """((state, carbon), permafrost fraction) of the start file of ``year``."""
        path = Path(self.cfg['restart_dir']) / f'restart_{year}_d000h00.npz'
        state, meta = load_land_restart(path, expected_land_mode='multilayer', expected_ncol=self.n,
                                        expected_soil_grid=self.model.soil_grid, require_soil_dz=True)
        if [meta['metadata'].get(k) for k in ('year_final', 'doy_final', 'hour_final')] != [year, 0, 0]:
            raise ValueError(f'{path}: not a January-1 state of {year}')
        if meta.get('carbon_state') is None:
            raise ValueError(f'{path}: no carbon pools')
        state = merge_land_restart_into_template(state, init_multilayer_land_state(self.n, self.model, T_init=288.0), self.model)
        state = state._replace(psi_soil=psi_from_theta(state.theta_soil, self.model.hydraulics))
        if not self.args.growth_temperature:
            state = state._replace(TgC=None)
        elif state.TgC is None:              # as in run_lmip_biophys; forgotten within a season
            state = state._replace(TgC=state.T_soil[:, 0] - constants.T_freeze)
        return jax.tree.map(np.asarray, select_places(((state, meta['carbon_state']), meta.get('soil_frozen_fraction')), places, self.n))

    def batch(self, years, forcings, places, frozen_fraction):
        """Lay the ``years`` with their weather side by side: place-years = [year 1 places, year 2 places, ...]."""
        index = np.tile(places, len(years))
        return Batch(jax.tree.map(lambda *a: np.concatenate(a, axis=1), *forcings),
                     None if frozen_fraction is None else jnp.tile(frozen_fraction, (len(forcings),) + (1,) * (frozen_fraction.ndim - 1)),
                     slice_canopy_updater(self.canopy, index), select_places(self.model, index, self.n), self.lat[index],
                     self.args.dt, jnp.asarray(self.month), jnp.asarray(np.bincount(self.month, minlength=12)),
                     self.cfg['remat_chunk_steps'], self.cfg['kept_blocks'], self.harvest[index],
                     np.concatenate([self.burned_area[y][:, places] for y in years], axis=1))


class DailyExperiment(Experiment):
    """The same for years in daily steps: carbon pools, and the photosynthesis of the hourly run that wrote the January-1 states."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.crowding = self.leaf_crowding()

    def leaf_crowding(self):
        """(month, column), from the runs of ``leaf_area_runs``: photosynthesis and leaf area of the calendar months, mean of the training years."""
        means = []
        for year in range(self.cfg['first_year'], self.cfg['held_out_from']):
            (thin, one), (dense, other) = (self.run_means('monthly', year, 'GPP', 'LAI', 'T_air', 'precip', folder=folder) for folder in self.cfg['leaf_area_runs'])
            one, other = ({**s, 'carbon_parameters': s['carbon_parameters'].rpartition(' md5 ')[2]} for s in (one, other))      # their file may lie elsewhere
            if one != other or not np.array_equal(thin[2:], dense[2:], equal_nan=True):
                raise ValueError(f'leaf_area_runs: the two runs must have the same weather, settings and carbon parameters in {year}')
            means.append(thin[:2] + dense[:2])
        gpp, lai, gpp_dense, lai_dense = means = np.mean(means, axis=0)
        if not (np.isfinite(means[..., self.vegetated]).all() and np.all((lai_dense > lai)[:, self.vegetated & (self.cover > 0.)])):
            raise ValueError('leaf_area_runs: photosynthesis and leaf area of every place are needed, first of the run with fewer leaves')
        return np.asarray(leaf_crowding(gpp, leaves(lai, self.cover), gpp_dense, leaves(lai_dense, self.cover)))

    def parameters_of(self, source, year):
        """The carbon configuration of the hourly run with the settings ``source``; the fit reads only its leaf traits, so the leaves may have had either rule."""
        file, _, stamp = source['carbon_parameters'].rpartition(' md5 ')
        used = CarbonConfig(leaf_allocation=source.get('leaf_allocation', 'fixed'))      # older runs do not name it: their leaves had a fixed share
        if file:
            used, now = with_fitted_parameters(used, file, np.rad2deg(np.asarray(self.lat)), np.rad2deg(np.asarray(self.lon)))
            if now != stamp:
                raise ValueError(f'{file} is not the one that the run of {year} used')
        return used

    def water(self, year, places):
        """Evaporation and water storage of ``year`` in the run that gives the potential, and what more leaves (``leaf_area_runs``)
        and another stomatal slope (``stomata_run``) did to them."""
        runs, weather, settings, others, foliage = [], [], [], [], []
        for folder in (None, *self.cfg['leaf_area_runs'], self.cfg['stomata_run']):
            (evaporation, storage, lai, *air), source = self.run_means('monthly', year, 'ET', 'water_storage', 'LAI', 'T_air', 'precip', folder=folder)
            used = self.parameters_of(source, year)
            slope = np.broadcast_to(used.stomatal_slope_scale, self.n)
            runs.append((evaporation[:, places], storage[:, places], leaves(lai, self.cover)[:, places], slope[places]))
            weather.append(air)
            settings.append({k: v for k, v in source.items() if k != 'carbon_parameters'})
            others.append(air + [getattr(used, k) for k in PER_COLUMN_FIELDS if k != 'stomatal_slope_scale'])
            foliage.append(lai[:, places])
        run, once, dense, wide = runs
        if not all(np.allclose(a, b, rtol=1e-5, atol=0., equal_nan=True) for a, b in zip(weather[0], weather[1], strict=True)):
            raise ValueError(f'restart_dir: its run had other weather in {year} than those of leaf_area_runs')
        if (settings[3] != settings[1] or not all(np.array_equal(a, b, equal_nan=True) for a, b in zip(others[3], others[1], strict=True))
                or not np.allclose(foliage[3], foliage[1], rtol=0., atol=SAME_LEAVES) or not np.all(wide[3] > once[3])):
            raise ValueError(f'stomata_run: it must differ from the first of leaf_area_runs in a larger stomatal slope alone in {year}')
        if not all(np.isfinite(a).all() for r in runs for a in r):
            raise ValueError(f'evaporation, water storage and leaf area of every place in {year} are needed from each hourly run')
        return jax.tree.map(np.asarray, water_runs(run, once, dense, wide))

    def forcing(self, year, places):
        """Of every day: potential photosynthesis, share of light, temperature of the ground in the light and in the dark, precipitation; and :meth:`water`."""
        (gpp, lai, light, warmth, in_light, rain), source = self.run_means(
            'daily', year, 'GPP', 'LAI', 'sunlit', 'respiration_warmth', 'respiration_warmth_sunlit', 'precip')
        used = self.parameters_of(source, year)
        crowding = np.repeat(self.crowding, observations.DAYS_IN_MONTH, axis=0)
        potential = potential_photosynthesis(gpp, leaves(lai, self.cover), used.leaf_capacity_scale, used.stomatal_slope_scale, crowding)
        light, warmth, in_light = (a[:, places] for a in (light, warmth, in_light))
        part = lambda total, share: np.where(share > 0., total / np.where(share > 0., share, 1.), warmth)
        kelvin = lambda factor: self.model.carbon.T_ref_ra + np.log(factor) / self.model.carbon.Q10_exp
        ground = np.stack([kelvin(part(in_light, light)), kelvin(part(warmth - in_light, 1. - light))], axis=1)
        return np.asarray(potential)[:, places], light, ground, rain[:, places], self.water(year, places)

    def january(self, year, places):
        ((_, carbon), _) = super().january(year, places)
        return (None, carbon), None

    def batch(self, years, forcings, places, frozen_fraction):
        index = np.tile(places, len(years))
        return DailyBatch(*jax.tree.map(lambda *a: np.concatenate(a, axis=-1), *forcings), self.crowding[:, index], select_places(self.model.carbon, index, self.n),
                          self.lat[index], self.cover[index], self.harvest[index], np.concatenate([self.burned_area[y][:, places] for y in years], axis=1))


STEPS = {'hourly': Experiment, 'daily': DailyExperiment}


def start_years(cfg):
    """Years whose January-1 state the fit reads: all that a series can begin with, in daily steps the first."""
    return range(cfg['first_year'], cfg['held_out_from'] if cfg['steps'] == 'hourly' else cfg['first_year'] + 1)


def run_file(folder, tape, year):
    return Path(folder) / f'lmip_biophys.{tape}.{year}.nc'


def wood_taken(cfg, ex):
    """Wood [gC/m2/day] that people take where trees or shrubs grow, coarse roots included: the mean of the training years."""
    wood = load_wood_harvest(cfg['harvest_file'], range(cfg['first_year'], cfg['held_out_from']),
                             np.rad2deg(np.asarray(ex.lat)), np.rad2deg(np.asarray(ex.lon)), np.asarray(ex.gsd.f_land)[0])
    taken = yearly_harvest(**{k: v.mean(0) for k, v in wood.items()}, cover=cover_fracs(ex.gsd)).wood.sum(-1)
    return np.where(ex.woody > 0, taken, 0.) / DAYS_PER_YEAR


def forcing_stamp(folder):
    """Names, sizes and time stamps of every forcing file."""
    files = sorted(p for p in Path(folder).rglob('*') if p.is_file())
    return ''.join(f'{f} {f.stat().st_size} {f.stat().st_mtime_ns}\n' for f in files).encode()


def training_places(cfg, ex):
    """Vegetated land minus the held-out share of every plant type."""
    held = observations.fluxnet_holdout(ex.pft, ex.land, fraction=cfg['held_out_places'], seed=cfg['seed'])
    return np.flatnonzero(ex.vegetated & ~held)


def places_of_fold(cfg, pft):
    """(place,) bool: the training places that do not train with ``fold: [k, parts]``, the ``k``-th of equal random parts of every plant type; none for an empty list."""
    if not cfg['fold']:
        return np.zeros(len(pft), bool)
    k, parts = cfg['fold']
    rng, part = np.random.default_rng(cfg['seed']), np.empty(len(pft), int)
    for kind in np.unique(pft):
        here = rng.permutation(np.flatnonzero(pft == kind))
        part[here] = np.arange(len(here)) % parts
    return part == k


def require_same_plants(fitted, ex):
    """Raises where this processor sees other vegetated places or main plant types than the one that made the ``fitted`` file.

    Rounding decides: an ocean cell with a land share of 7e-20 on a processor has none on a graphics card.
    One cell more changes the draw of all held-out places, so places the fit has used would count as held out.
    """
    if not (np.array_equal(fitted['place'], np.flatnonzero(ex.vegetated)) and np.array_equal(fitted['main_type'], ex.pft[ex.vegetated])):
        raise ValueError('other vegetated places or plant types than in the fit: run this on the kind of processor that made it')


def identity(cfg):
    """Hash of configuration, code and inputs: contents, but size and time stamp for the forcing files."""
    lmip = load_config(cfg['lmip_config'])
    files = [cfg['lmip_config'], cfg['driver_file'], cfg['land_use_states'], cfg['land_use_management'], cfg['harvest_file'],
             cfg['fluorescence_file'], cfg['fluorescence_network'], lmip.surfdata['path'], lmip.forcing['co2_file'], lmip.forcing['burned_area_file'], __file__,
             build_land_model.__code__.co_filename,
             *([cfg['start_network']] if cfg['start_network'] else []),
             *(Path(cfg['restart_dir']) / f'restart_{y}_d000h00.npz' for y in start_years(cfg)),
             *(run_file(folder, tape, y) for y in range(cfg['first_year'], cfg['held_out_from'])
               for folder, tape in ((cfg['restart_dir'], 'monthly'), *([(cfg['restart_dir'], 'daily'), *((r, 'monthly') for r in (*cfg['leaf_area_runs'], cfg['stomata_run']))] if cfg['steps'] == 'daily' else []))),
             *sorted(Path('packages').rglob('*.py')), *sorted(Path('src').rglob('*.py'))]
    total = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for f in map(Path, files):
        with f.open('rb') as h:
            total.update(hashlib.file_digest(h, 'sha256').digest())
    total.update(forcing_stamp(lmip.forcing['data_dir']))
    return np.frombuffer(total.digest(), np.uint8)


# --- fit -------------------------------------------------------------------------------------

def series_years(update, series, n_years):
    """Year index of every series at one update: evenly spaced, each moving on by one year."""
    return [(update + j * n_years // series) % n_years for j in range(series)]


def hand_on(starts, years, end, bad):
    """The end of a year is the next year's start; a place-year that was left out keeps the old one."""
    n = bad.shape[1]
    for j, y in enumerate(years):
        if y + 1 < len(starts):
            cut = jax.tree.map(lambda a: np.asarray(a[j * n:(j + 1) * n]), end)
            keep = lambda old, new: np.where(bad[j].reshape((-1,) + (1,) * (new.ndim - 1)), old, new)
            starts[y + 1] = jax.tree.map(keep, starts[y + 1], cut)


def predictors(ex, climate, places, pft):
    """All that the network knows about ``places`` if ``pft`` are their main plant types."""
    return jnp.concatenate((static_predictors(ex.lat[places], ex.lon[places], jnp.asarray(pft), ex.n_pft), climate[places]), axis=1)


def save_parameters(path, ex, climate, network, reference, leaf_area, update, stamp):
    """Fitted values for every vegetated place, held-out ones included; pools as log-factors.

    ``by_type_*`` (land place, plant type), places in ``by_type_place``: the values under every main
    plant type, for the years in which land use gives a place another one.
    """
    places, land = np.flatnonzero(ex.vegetated), np.flatnonzero(ex.land)
    def fitted(places, pft):
        return place_values(network, reference, predictors(ex, climate, places, pft), plant_defaults(pft, leaf_area))
    values = fitted(places, ex.pft[places])
    by_type = [fitted(land, np.full(len(land), k))['parameters'] for k in range(ex.n_pft)]
    part = path.with_suffix('.part.npz')
    np.savez(part, update=update, identity=stamp, place=places, main_type=ex.pft[places], lat=np.rad2deg(ex.lat[places]), lon=np.rad2deg(ex.lon[places]),
             **{k: np.asarray(v) for k, v in values['parameters'].items()},
             by_type_place=land, **{f'by_type_{k}': np.stack([np.asarray(v[k]) for v in by_type], axis=1) for k in PARAMETERS},
             **{f'initial_{k}': np.asarray(v) for k, v in values['initial'].items()})
    part.replace(path)


def mean_parameters(path, files):
    """Writes the mean of fits that began with other networks, place by place, for the first pools of their logarithms: what a run takes."""
    fits, same = [dict(np.load(f)) for f in files], ('place', 'main_type', 'lat', 'lon', 'by_type_place', 'update')
    if not all(set(fit) == set(fits[0]) and all(np.array_equal(fit[k], fits[0][k]) for k in same) for fit in fits):
        raise ValueError(f'{[str(f) for f in files]}: a mean needs the same parameters, places, plant types and number of updates')
    stamp = np.frombuffer(hashlib.sha256(b''.join(fit['identity'].tobytes() for fit in fits)).digest(), np.uint8)
    np.savez(path, **{k: fits[0][k] if k in same else np.mean([fit[k] for fit in fits], axis=0) for k in fits[0] if k != 'identity'}, identity=stamp)


def train(cfg, out, stop_at=np.inf):
    out.mkdir(parents=True, exist_ok=True)
    ex, stamp = STEPS[cfg['steps']](cfg), identity(cfg)
    years = range(cfg['first_year'], cfg['held_out_from'])
    places = training_places(cfg, ex)
    n, series = len(places), cfg['series']
    # (years in a row, series): year indices of one update.
    layout = lambda update: np.arange(len(years))[:, None] if cfg['steps'] == 'daily' else np.array([series_years(update, series, len(years))])
    observed, towers_ok, light = load_observed(cfg, ex, years, places)
    wood = observed['biomass'][0, 0]                                      # what trees start with, whether biomass trains or not
    fold = places_of_fold(cfg, ex.pft[places])
    trains = lambda a: np.where(fold, np.nan, a)
    leaf_area = leaf_area_of_types(leaves(trains(observed['LAI']), ex.cover[places]), ex.pft[places], ex.area[places] * (ex.cover[places] > 0.), ex.n_pft)
    observed = {name: np.where(towers_ok, observed[name], np.nan) if name in TOWERS else observed[name] for name in cfg['streams']}
    weight = {name: w * stream_weight(name, trains(observed[name]), ex.area[places], layout(0).size) for name, w in cfg['streams'].items()}

    january = [ex.january(y, places) for y in start_years(cfg)]
    starts, frozen_fraction = [start_from_biomass(start, wood, ex.woody[places]) for start, _ in january], january[0][1]
    forcing = [ex.forcing(y, places) for y in years]
    climate = ex.climate()
    known, default = predictors(ex, climate, places, ex.pft[places]), plant_defaults(ex.pft[places], leaf_area)
    trained, their_default = known[~fold], plant_defaults(ex.pft[places[~fold]], leaf_area)
    network = reference = init_network(known.shape[1], cfg['network_width'], key=jax.random.PRNGKey(cfg['seed'] + cfg['network']))
    # What a network has been trained with, and what its outputs are and are counted from: kept in its file.
    seen = np.r_[years[0], years[-1], np.isin(np.arange(ex.n), places[~fold]), np.frombuffer(' '.join(PARAMETERS + INITIAL_POOLS).encode(), np.uint8).astype(int), leaf_area]
    if cfg['start_network']:
        network, reference, before = load_checkpoint((reference, reference, seen), Path(cfg['start_network']))
        if not np.allclose(before, seen, rtol=1e-9, atol=0.):
            raise ValueError(f"{cfg['start_network']} was trained for other parameters, with another leaf area, in other years or at other places: some would count as held out here")
    adam = optax.chain(optax.clip_by_global_norm(cfg['clip_norm']),
                       optax.adam(optax.cosine_decay_schedule(cfg['learning_rate'], cfg['updates']), b1=cfg['adam_b1']))
    opt, first = adam.init(eqx.filter(network, eqx.is_array)), 0
    last, log = out / 'latest.eqx', out / 'updates.jsonl'
    if last.exists():
        network, opt, starts, first, saved = load_checkpoint((network, opt, starts, np.asarray(0), stamp), last)
        if not np.array_equal(saved, stamp):
            raise ValueError(f'{last} belongs to another configuration, code or input')
        first = int(first)
    if log.exists():                       # drop a line written without its checkpoint
        log.write_text(''.join(line + '\n' for line in log.read_text().splitlines()[:first]))
    slowest, rows, gradient_of = 0., None, misfit_gradient
    for update in range(first, cfg['updates']):
        begin = time.time()
        if begin + 1.1 * slowest > stop_at:
            print(f'stopping before update {update}: not enough time left', flush=True)
            return
        ys = layout(update)
        is_first = np.repeat(ys[0] == 0, n)
        values, chain = eqx.filter_vjp(lambda net: spread(place_values(net, reference, known, default), is_first, series), network)
        at_start = jax.tree.map(lambda *a: np.concatenate(a), *(starts[y] for y in ys[0]))
        def row(one):
            beside = lambda a: np.concatenate([a[y] for y in one], axis=-1)
            return (ex.batch([years[y] for y in one], [forcing[y] for y in one], places, frozen_fraction), *jax.tree.map(beside, (observed, weight, light)))
        if rows is None or cfg['steps'] == 'hourly':           # in daily steps the same years every time: they stay on the device
            rows = None                                        # frees the device of the last ones first
            rows = jax.tree.map(lambda a: jnp.asarray(a) if isinstance(a, np.ndarray) else a, [row(one) for one in ys])
            if cfg['steps'] == 'daily':
                gradient_of, rows = shared_out(values, rows, at_start)
        (_, (each, shares, ends)), g = gradient_of(values, rows, at_start)
        g, each, shares, ends = jax.tree.map(np.asarray, (g, each, shares, ends))
        bad, total = broken(shares).any(0), sum(each.values()).sum(0)
        bad |= ~np.all(np.isfinite(np.stack(jax.tree.leaves((total, g)))), axis=0)
        outside = np.tile(fold, series)                        # their misfit is told, but does not train
        steep = steepness(g, values, is_first, np.where(bad | outside, np.nan, total))
        bad |= steep > STEEPNESS_CAP * len(ys)                 # a finite slope can explode as well
        left_out = [(years[y], int(places[k % n])) for k in np.flatnonzero(bad) for y in ys[:, k // n]]
        well = ~bad & ~outside
        unsolved = float(shares['unsolved'][:, well].mean()) if well.any() else 1.
        if bad[~outside].mean() > FAILED_SHARE or unsolved > UNSOLVED_MEAN_CAP:
            raise FloatingPointError(f'update {update}: {len(left_out)} place-years left out, first {left_out[:20]}; unsolved share {unsolved:.1e}')
        misfit_of_fold = {name: float(np.where(bad, np.nan, e)[:, outside].sum()) for name, e in each.items()}      # NaN: a place failed
        g, each = jax.tree.map(lambda a: np.where(bad, 0., a), (g, each))
        g, each = jax.tree.map(lambda a: np.where(outside, 0., a), (g, each))
        p, slope = eqx.filter_value_and_grad(lambda net: prior(place_values(net, reference, trained, their_default), their_default))(network)
        gradient = jax.tree.map(lambda a, b: a + cfg['prior_weight'] * b, chain(g)[0], slope)
        assert_no_inert({**g['parameters'], **({k: v[is_first] for k, v in g['initial'].items()} if is_first.any() else {}),
                         **{jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_leaves_with_path(gradient)}})
        step, opt = adam.update(gradient, opt, network)
        network = eqx.apply_updates(network, step)
        for one, end in zip(ys, ends, strict=True):
            hand_on(starts, one, end, bad.reshape(series, n))
        by_stream = {name: float(e.sum()) for name, e in each.items()}
        by_year = sum(each.values()).reshape(*ys.shape, n).sum(2) * ys.size
        line = dict(update=update, misfit=sum(by_stream.values()), misfit_by_stream=by_stream, misfit_of_fold=misfit_of_fold,
                    misfit_by_year={years[y]: float(v) for y, v in zip(ys.ravel(), by_year.ravel(), strict=True)},
                    prior=float(p), gradient_norm=float(optax.global_norm(gradient)), unsolved=unsolved,
                    undone=float(shares['undone'].mean()), steepness=float(steep[well].max()), left_out=left_out, seconds=time.time() - begin)
        with log.open('a') as f:
            f.write(json.dumps(line) + '\n')
        # The checkpoint comes last: a kill before it repeats this update and rewrites the same files.
        save_parameters(out / 'parameters.npz', ex, climate, network, reference, leaf_area, update + 1, stamp)
        save_checkpoint((network, reference, seen), out / 'network.eqx')
        save_checkpoint((network, opt, starts, np.asarray(update + 1), stamp), last)
        print(json.dumps(line), flush=True)
        slowest = max(slowest, time.time() - begin)
    print('FIT COMPLETE', flush=True)


# --- score -----------------------------------------------------------------------------------

def score(predicted, observed, weight):
    """Weighted RMSE, bias and correlation over every observed month; a missing prediction is an error."""
    seen = np.isfinite(observed)
    if not np.isfinite(predicted[seen]).all():
        raise FloatingPointError('prediction missing at an observed place')
    w = np.broadcast_to(weight, observed.shape)[seen]
    p, o, w = predicted[seen], observed[seen], w / w.sum()
    pm, om = np.sum(w * p), np.sum(w * o)
    return dict(n=int(seen.sum()), rmse=float(np.sqrt(np.sum(w * (p - o) ** 2))), bias=float(pm - om),
                r=float(np.sum(w * (p - pm) * (o - om)) / np.sqrt(np.sum(w * (p - pm) ** 2) * np.sum(w * (o - om) ** 2))))


def exposure(shares):
    """How far a set of place-years rests on unsolved hours; ``valid`` applies the limits of the fit itself."""
    share, unsolved = float(broken(shares).mean()), float(shares['unsolved'].mean())
    return dict(broken_place_years=share, unsolved=unsolved, undone=float(shares['undone'].mean()),
                valid=share <= FAILED_SHARE and unsolved <= UNSOLVED_MEAN_CAP)


def evaluate(cfg, out, stop_at=np.inf):
    """One free run over all years with the default parameters (those of a run without the fit's file, not where the fit starts) and
    the fitted ones side by side, scored against every stream of ``COMPARED``, used by the fit or not. A tower sees far less than
    a model cell: compare the two arms, not the level. It is hourly, after a daily fit as well."""
    ex, fitted = Experiment(cfg), np.load(out / 'parameters.npz')
    require_same_plants(fitted, ex)
    years, places = range(cfg['first_year'], cfg['last_year'] + 1), fitted['place']
    n = len(places)
    pair = lambda default, new: jnp.concatenate((jnp.full(n, default), jnp.asarray(new)))
    values = dict(parameters={k: pair(getattr(CarbonConfig(), k), fitted[k]) for k in PARAMETERS},
                  initial={k: pair(0., fitted[f'initial_{k}']) for k in INITIAL_POOLS})
    observed, towers_ok, light = load_observed(cfg, ex, years, places)
    start, frozen_fraction = ex.january(years[0], places)
    start = start_from_biomass(start, observed['biomass'][0, 0], ex.woody[places])
    start = jax.tree.map(lambda a: np.concatenate((a, a)), start)
    result = {k: np.full((len(years), 1 if k == 'biomass' else 12, 2 * n), np.nan) for k in set(COMPARED.values())}
    shares = {k: np.full((len(years), 2 * n), np.nan) for k in ('failed', 'unsolved', 'undone')}
    first, last = 0, out / 'free_run.eqx'
    stamp = np.frombuffer(hashlib.sha256(identity(cfg).tobytes() + (out / 'parameters.npz').read_bytes()).digest(), np.uint8)
    if last.exists():
        start, result, shares, first, saved = load_checkpoint((start, result, shares, np.asarray(0), stamp), last)
        if not np.array_equal(saved, stamp):
            raise ValueError(f'{last} belongs to other fitted parameters, code or input')
    slowest = 0.
    for k in range(int(first), len(years)):
        begin = time.time()
        if begin + 1.1 * slowest > stop_at:
            print(f'stopping before {years[k]}: not enough time left', flush=True)
            return
        now = values if k == 0 else {**values, 'initial': {p: jnp.zeros(2 * n) for p in INITIAL_POOLS}}
        monthly, share, start = run_year(now, ex.batch([years[k]] * 2, [ex.forcing(years[k], places)] * 2, places, frozen_fraction), start)
        start = jax.tree.map(np.asarray, start)
        for whole, part in ((result, monthly), (shares, share)):
            for name, v in part.items():
                whole[name][k] = v
        save_checkpoint((start, result, shares, np.asarray(k + 1), stamp), last)
        print(f"{years[k]}: failed {int((shares['failed'][k] > 0).sum())} places, {time.time() - begin:.0f} s", flush=True)
        slowest = max(slowest, time.time() - begin)
    result, shares = ({k: v.reshape(v.shape[:-1] + (2, n)) for k, v in a.items()} for a in (result, shares))
    training = training_places(cfg, ex)
    trained, held_year = np.isin(places, training[~places_of_fold(cfg, ex.pft[training])]), np.asarray(years) >= cfg['held_out_from']
    scores = {f'{arm}, {place} places, {when} years{"" if name == "LAI" else ", " + name}':
              score(predicted(name, {k: v[t][:, :, i][..., p] for k, v in result.items()}, seen, light[t][..., p]), target, place_weight(name, ex.area[places])[p])
              | exposure({k: v[t][:, i][:, p] for k, v in shares.items()})
              for name in COMPARED
              for i, arm in enumerate(('default', 'fitted'))
              # Towers at the held-out places have taught the network of the fluorescence: they are neither.
              for used, kept_out in [(trained & towers_ok, ~towers_ok) if name in TOWERS else (trained, ~trained)]
              for place, p in (('training', used), ('held-out', kept_out))
              for when, t in (('training', ~held_year), ('held-out', held_year))
              for target in [observed[name][t][..., p]] for seen in [np.isfinite(target)] if seen.any()}
    scores['provenance'] = dict(fit=fitted['identity'].tobytes().hex(), evaluation=identity(cfg).tobytes().hex(), update=int(fitted['update']))
    np.savez(out / 'free_run.npz', years=years, place=places, trained=trained, towers_ok=towers_ok, area=ex.area[places],
             **{f'observed_{k}': v for k, v in observed.items()}, fluorescence_yield=light, **result, **shares)
    (out / 'scores.json').write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores, indent=1), flush=True)


KEYS = {'steps', 'network_width', 'start_network', 'lmip_config', 'restart_dir', 'leaf_area_runs', 'stomata_run', 'driver_file', 'land_use_states', 'land_use_management', 'harvest_file', 'fluorescence_file', 'fluorescence_network', 'streams', 'first_year', 'held_out_from', 'last_year', 'held_out_places', 'seed', 'network', 'fold',
        'series', 'updates', 'learning_rate', 'adam_b1', 'clip_norm', 'prior_weight', 'remat_chunk_steps', 'kept_blocks', 'forcing_cache'}


def load_fit_config(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f'{path}: missing {sorted(KEYS - set(cfg))}, unknown {sorted(set(cfg) - KEYS)}')
    if not cfg['streams'] or not set(cfg['streams']) <= set(COMPARED):
        raise ValueError(f'streams must be among {sorted(COMPARED)}')
    if cfg['steps'] not in STEPS:
        raise ValueError(f'steps must be one of {sorted(STEPS)}')
    if not 1 <= cfg['series'] <= cfg['held_out_from'] - cfg['first_year']:
        raise ValueError('series must be between 1 and the number of training years')
    if cfg['steps'] == 'daily' and cfg['series'] != 1:
        raise ValueError('daily steps run through all training years in a row: one series')
    if not cfg['first_year'] < cfg['held_out_from'] <= cfg['last_year']:
        raise ValueError('need first_year < held_out_from <= last_year')
    if cfg['fold'] and not 0 <= cfg['fold'][0] < cfg['fold'][1]:
        raise ValueError('fold must be empty or [k, parts] with k from 0 to parts - 1')
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='folder of the fit; an unfinished one is continued')
    p.add_argument('--evaluate', action='store_true', help='score a free run with the fitted parameters')
    p.add_argument('--stop-at', type=float, default=np.inf, help='unix time after which nothing new is started')
    p.add_argument('--mean-of', type=Path, nargs='+', metavar='FILE', help='only write the mean of these parameters.npz to the folder --out')
    p.add_argument('--prepare', type=int, metavar='YEAR', help='only store the weather of one year for the fit and its score')
    a = p.parse_args(argv)
    if a.mean_of:
        a.out.mkdir(parents=True, exist_ok=True)
        mean_parameters(a.out / 'parameters.npz', a.mean_of)
        return
    if a.prepare is not None:
        ex = Experiment(load_fit_config(a.config))
        ex.forcing(a.prepare, np.flatnonzero(ex.vegetated))
        return
    (evaluate if a.evaluate else train)(load_fit_config(a.config), a.out, a.stop_at)


if __name__ == '__main__':
    main()
