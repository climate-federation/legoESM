#!/usr/bin/env python
"""Learn the network between photosynthesis and the fluorescence that TROPOMI measures, once, at flux towers.

``fit_land_carbon.py`` multiplies the model's photosynthesis by the yield of this network and compares the product with
TROPOMI's fluorescence.  ECMWF, too, puts a learned operator between its land model and this satellite (Garrigues et al. 2026,
doi:10.1002/qj.70111).  Theirs tells fluorescence from leaf area, light, temperature and soil, so it corrects leaf area; this one
starts from photosynthesis, so the satellite's word reaches photosynthesis itself.

The yield, fluorescence per photosynthesis, is ``observation_operators.fluorescence_yield``: HIDDEN units see the month's sunlight, its
share of that above the air (clouds: TROPOMI looks through gaps), temperature and vapour deficit; the plants' cover adds a linear
term.  As a factor it keeps the response whole.  A network free to tell fluorescence from photosynthesis and weather came out
flat, because a tower sees 100 ha and the satellite more, and a regression takes such scatter for a weak response.

Measured with towers left out in turn (66 cells, ten groups), learned from May 2018 to 2019 and read in 2020-2023: the network explains
73 % of the towers' monthly fluorescence and, turned round, 73 % of their photosynthesis.  One yield for all does as well (75 and
73 %) but leaves the levels of the towers a tenth further apart (0.31 against 0.28 in the logarithm).  Weaker expected sizes of the
weights than PLANT_SPREAD and WEIGHT_SPREAD change little, stronger ones lose up to 6 %.  Is TROPOMI worth it?  Networks that tell
the photosynthesis of the same towers from weather, plants and leaf area explain 67 %, with the reconstruction LCSPP beside them
70 %, with TROPOMI 73 %.

Towers where more than MOST_IRRIGATED % of the 0.25-degree cell is irrigated teach nothing: in California's Central Valley their
fields are green in the dry summer and bare in the wet winter, the land around them the other way round.

A fifth of the other towers of every plant type is kept out of this and of the fit, with whatever shares a model
column with them, and so are all years from ``held_out_from`` on.

    fit_fluorescence_network.py --config config/lmip/gcb2026_leaf_area_fit.yaml      # writes its ``fluorescence_network``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from legoesm.land import observation_operators as observations
from legoesm.land.observation_operators import DRIVER_PLANT_COVER, FLUORESCENCE_WEATHER, FLUORESCENCE_WEIGHTS

HELD_SEED, HELD_SHARE = 20261222, .2
HIDDEN, STARTS = 8, 6                                         # units of a network; networks from other starts, whose mean counts
PLANT_SPREAD, WEIGHT_SPREAD, TOWER_SPREAD = .2, .2, .4        # expected size of the weights, in the logarithm of the yield
MIN_TOWER_SOUNDINGS = 20                                      # of a month
MODEL_COLUMNS = np.arange(-89., 90., 2.), np.arange(0., 360., 2.)      # centres [deg]


def tower_records(cfg):
    """Every month with photosynthesis and fluorescence at a tower, and what the split needs to know of all 0.25-degree cells."""
    import xarray as xr
    rows = []
    with xr.open_dataset(cfg['driver_file']) as ds, xr.open_dataset(cfg['fluorescence_file']) as satellite:
        lat, lon = np.asarray(ds.lat), np.asarray(ds.lon)
        cover = np.stack([np.asarray(ds[n].values, float).ravel() for n in DRIVER_PLANT_COVER])
        land = np.isfinite(cover).all(0) & (observations.irrigated_share(cfg, lat, lon) <= observations.MOST_IRRIGATED)
        tower = np.zeros(land.size, bool)
        nearest = lambda grid, v: np.abs(grid[:, None] - v.values).argmin(0)
        at = nearest(lat, satellite.tower_lat) * lon.size + nearest(lon, satellite.tower_lon)
        flown = np.asarray(satellite.time.values, 'datetime64[M]')
        for i, month in enumerate(np.asarray(ds.time.values, 'datetime64[M]')):
            year = int(str(month)[:4])
            if not cfg['first_year'] <= year <= cfg['last_year']:
                continue
            read = lambda name: np.asarray(ds[name].isel(time=i).values, float).ravel()
            gpp, evaporation = (observations.tower_flux(read, name) for name in ('gpp_fluxnet', 'et_fluxnet'))
            tower |= land & (np.isfinite(gpp) | np.isfinite(evaporation))
            if month not in flown:
                continue
            now = satellite.isel(time=int(np.flatnonzero(flown == month)[0]))
            number = np.bincount(at, now.tower_soundings, land.size)
            total = np.bincount(at, now.tower_soundings * np.nan_to_num(now.tower_fluorescence), land.size)
            cell = np.flatnonzero(land & np.isfinite(gpp) & (number >= MIN_TOWER_SOUNDINGS))
            weather = observations.fluorescence_weather(*(read(n)[cell] for n in FLUORESCENCE_WEATHER), lat[cell // lon.size], month)
            row = dict(photosynthesis=gpp[cell], fluorescence=total[cell] / number[cell], weather=weather, cell=cell, year=np.full(len(cell), year))
            rows.append({k: v[np.isfinite(weather).all(-1)] for k, v in row.items()})
    cells = dict(kind=np.where(land, np.argmax(np.nan_to_num(cover), axis=0), -1), tower=tower, cover=cover, lat=lat, lon=lon)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, cells


def split(records, cells, held_out_from, columns):
    """Masks of the records, and the held cells. A training tower shares no model column with a held one."""
    weights = observations.spatial_weights(cells['lat'], cells['lon'], *columns)
    held = observations.fluxnet_holdout(cells['kind'], cells['tower'], fraction=HELD_SHARE, seed=HELD_SEED)
    clean = np.zeros(held.size, bool)
    within = np.asarray(weights.weights) * np.asarray(observations.uncontaminated_training_cells(weights, held))[:, None] > 0      # each column lists cells next to it too
    clean[np.asarray(weights.src_indices)[within]] = True
    old, at = records['year'] < held_out_from, records['cell']
    usable = (~held & clean)[at]
    return dict(train=old & usable, held_towers=old & held[at], held_years=~old & usable), held


def learn(records, cover):
    """The arrays of ``observation_operators.fluorescence_yield``: the most probable weights, from STARTS starts.

    A month counts as in a Poisson regression, ``photosynthesis * yield - fluorescence * log(yield)``.  That is lowest where the sums of
    both agree, so scatter on either side does not flatten the relation.  Every tower has a factor of its own, for the stand
    that differs from the land around it; the network does not keep it, and in the end agrees with all towers in the sum.
    """
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from scipy.optimize import minimize
    amount, seen, at = np.maximum(records['photosynthesis'], 0.), records['fluorescence'], records['cell']      # below zero nothing would be lowest
    centre, spread = records['weather'].mean(0), records['weather'].std(0)
    x, share = (records['weather'] - centre) / spread, np.nan_to_num(cover[:, at]).T / 100
    towers, tower = np.unique(at, return_inverse=True)
    level = seen.sum() / amount.sum()
    noise = 2 * np.mean((seen - level * amount) ** 2) / seen.mean()          # twice, as the months of a tower resemble each other
    width = dict(plants=PLANT_SPREAD, inner=WEIGHT_SPREAD, shift=WEIGHT_SPREAD, outer=WEIGHT_SPREAD, tower=TOWER_SPREAD)

    def start(seed):
        draw = lambda k, *shape: np.random.default_rng([seed, k]).normal(0., .3, shape)
        return dict(constant=np.log(level), plants=np.zeros(len(cover)), tower=np.zeros(len(towers)),
                    inner=draw(0, x.shape[1], HIDDEN), shift=draw(1, HIDDEN), outer=draw(2, HIDDEN))

    unravel = ravel_pytree(start(0))[1]

    def loss(flat):
        w = unravel(flat)
        log_yield = w['constant'] + share @ w['plants'] + jnp.tanh(x @ w['inner'] + w['shift']) @ w['outer'] + w['tower'][tower]
        return jnp.sum(amount * jnp.exp(log_yield) - seen * log_yield) / noise + sum(jnp.sum((w[k] / v) ** 2) / 2 for k, v in width.items())

    slope = jax.jit(jax.value_and_grad(loss))
    found = [unravel(minimize(lambda v: [np.asarray(a, float) for a in slope(v)], ravel_pytree(start(seed))[0], jac=True, method='L-BFGS-B',
                              options=dict(maxiter=5000, maxfun=10000, maxcor=30, ftol=1e-11)).x) for seed in range(STARTS)]
    network = dict(centre=centre, spread=spread, **{k: np.stack([np.asarray(w[k]) for w in found]) for k in FLUORESCENCE_WEIGHTS})
    told = np.sum(amount * observations.fluorescence_yield(network, records['weather'], cover[:, at]))
    network['constant'] += np.log(seen.sum() / told)                          # the factors of the towers had a mean of their own
    return network


def score(network, records, cells):
    """How well photosynthesis times yield tells the fluorescence near the towers, and fluorescence over yield their photosynthesis;
    observed over told on average: 1 where the level is right."""
    light, kinds = observations.fluorescence_yield(network, records['weather'], cells['cover'][:, records['cell']]), cells['kind'][records['cell']]
    known, seen = records['photosynthesis'], records['fluorescence']
    explained = lambda told, true: float(1 - np.mean((told - true) ** 2) / true.var())
    level = lambda m: float(seen[m].sum() / (known * light)[m].sum())
    return dict(n=len(seen), towers=len(np.unique(records['cell'])), r2_fluorescence=explained(known * light, seen), r2_photosynthesis=explained(seen / light, known),
                rmse_photosynthesis=float(np.sqrt(np.mean((seen / light - known) ** 2))), level=level(slice(None)),
                level_by_plants={DRIVER_PLANT_COVER[k]: level(kinds == k) for k in np.unique(kinds)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', type=Path, required=True, help='configuration of the fit: satellite files, years, and where the network goes')
    a = p.parse_args(argv)
    import jax
    import yaml
    jax.config.update('jax_enable_x64', True)
    cfg = yaml.safe_load(a.config.read_text())
    out = Path(cfg['fluorescence_network'])
    if out.exists():
        raise FileExistsError(out)
    records, cells = tower_records(cfg)
    masks, held = split(records, cells, cfg['held_out_from'], MODEL_COLUMNS)
    part = {name: {k: v[m] for k, v in records.items()} for name, m in masks.items()}
    network = learn(part['train'], cells['cover'])
    scores = {name: score(network, r, cells) for name, r in part.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **network, held_cells=held, scores=json.dumps(scores))
    print(json.dumps(scores, indent=1), flush=True)


if __name__ == '__main__':
    main()
