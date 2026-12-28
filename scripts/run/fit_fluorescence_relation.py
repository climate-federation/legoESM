#!/usr/bin/env python
"""Learn the monthly fluorescence of a land cell from its photosynthesis, weather and plants, once, at flux towers.

``fit_land_carbon.py`` compares observed fluorescence (LCSPP, Fang et al. 2025) with this relation
applied to the model's photosynthesis.  It is a small network that never falls with photosynthesis,
trained on the 0.25-degree cells that hold flux towers: photosynthesis, weather and fluorescence
observed in the same cell and month.  In the fit it is frozen.

Leaf area is not an input.  With it the relation explains more (86 instead of 81 % of the variance at
towers kept out) but answers to photosynthesis only 0.4 times as much, so that a model with half too much
would hardly be told; the fit has its own stream for leaf area.

Plants enter through one factor on photosynthesis each, held near 1 by a prior; ten free inputs for the
plant cover only made the network remember its towers.  A tower stands for the main plant type of its
cell, a model column for the mixture of its plants.  With towers left out in five groups, the factors
raise the explained variance from 81 to 83 %, and the photosynthesis that fits a plant type best lies
between 0.65 and 1.2 times the observed one instead of 0.45 and 1.5 (shrubs, two towers, aside).
Fluorescence does not vanish with photosynthesis: it is 0.03 where towers see none, a quarter of the
mean, and a relation through zero fits worse (78 to 80 %).

A fifth of the towers of every plant type is kept out of this and of the fit, and so are all years from
``held_out_from`` on.  Another fifth of the rest decides when the training stops.

    fit_fluorescence_relation.py --config config/lmip/gcb2026_leaf_area_fit.yaml      # writes its ``fluorescence_relation``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from legoesm.land import observation_operators as observations
from legoesm.land.observation_operators import DRIVER_PLANT_COVER, FluorescenceRelation, fluorescence
from legoesm.ml.physics.model import init_dense_mlp

HELD_SEED, CHECK_SEED = 20261222, 20261223
HELD_SHARE = CHECK_SHARE = .2
WIDTH, LAYERS, UPDATES, LEARNING_RATE = 16, 2, 5000, .01
MODEL_COLUMNS = np.arange(-89., 90., 2.), np.arange(0., 360., 2.)      # centres [deg]
PLANT_WIDTH = .7                       # expected spread of the logarithm of a plant type's factor
NOISE = .16                            # share of the variance that stays unexplained; one independent value per tower cell


def train(records, check, n_cells, seed=0):
    """Adam on all records at once, stopped where the error at the ``check`` records is smallest."""
    gpp, weather, y = records['photosynthesis'], records['weather'], records['fluorescence']
    layers, head = init_dense_mlp(1 + weather.shape[1], 1, WIDTH, LAYERS, key=jax.random.PRNGKey(seed))
    root = lambda w: jnp.sqrt(jnp.abs(w))                                       # squares start at the usual size
    first = ((layers[0].weight.at[:, 0].set(root(layers[0].weight[:, 0])), *(root(l.weight) for l in (*layers[1:], head))),
             tuple(l.bias for l in (*layers, head)), jnp.zeros(len(DRIVER_PLANT_COVER)))
    x = np.column_stack((gpp, weather))
    relation = lambda free: FluorescenceRelation(*free, *map(jnp.asarray, (
        x.mean(0), x.std(0), y.mean(), y.std(), weather.min(0), weather.max(0))))

    def error(free, r):
        return jnp.mean((fluorescence(relation(free), r['photosynthesis'], r['weather'], r['cover']) - r['fluorescence']) ** 2) / y.var()

    loss = lambda free: error(free, records) + NOISE / n_cells * jnp.sum((free[2] / PLANT_WIDTH) ** 2)
    adam = optax.adam(optax.cosine_decay_schedule(LEARNING_RATE, UPDATES))

    def update(carry, _):
        now, state, best, least = carry
        step, state = adam.update(jax.grad(loss)(now), state)
        now = optax.apply_updates(now, step)
        e = error(now, check)
        return (now, state, jax.tree.map(lambda a, b: jnp.where(e < least, a, b), now, best), jnp.minimum(e, least)), e

    (_, _, best, _), curve = jax.jit(lambda: jax.lax.scan(update, (first, adam.init(first), first, jnp.inf), None, UPDATES))()
    return relation(best), np.asarray(curve)


def tower_records(path, first_year, last_year):
    """Every month with tower photosynthesis in every 0.25-degree cell, all plants of the cell counted as its main type;
    and what the split needs to know of all cells."""
    import xarray as xr
    rows = []
    with xr.open_dataset(path) as ds:
        cover = np.stack([np.asarray(ds[n].values, float).ravel() for n in DRIVER_PLANT_COVER], axis=-1)
        land = np.isfinite(cover).all(-1)
        kind = np.where(land, np.argmax(np.nan_to_num(cover), axis=-1), -1)
        tower = np.zeros(land.size, bool)
        for i, year in enumerate(np.asarray(ds.time.values, 'datetime64[Y]').astype(int) + 1970):
            if not first_year <= year <= last_year:
                continue
            read = lambda name: np.asarray(ds[name].isel(time=i).values, float).ravel()
            gpp, evaporation = (observations.tower_flux(read, name) for name in ('gpp_fluxnet', 'et_fluxnet'))
            tower |= land & (np.isfinite(gpp) | np.isfinite(evaporation))
            weather, sif = np.stack(observations.fluorescence_weather(read), axis=-1), read('LCSPP')
            cell = np.flatnonzero(land & np.isfinite(gpp + sif + weather.sum(-1)))
            rows.append(dict(photosynthesis=gpp[cell], weather=weather[cell], cover=np.eye(cover.shape[1])[kind[cell]], fluorescence=sif[cell],
                             cell=cell, year=np.full(len(cell), year)))
        cells = dict(kind=kind, tower=tower, lat=np.asarray(ds.lat), lon=np.asarray(ds.lon))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, cells


def split(records, cells, held_out_from, columns):
    """Masks of the records, and the held cells. A training tower shares no model column with a held one."""
    weights = observations.spatial_weights(cells['lat'], cells['lon'], *columns)
    held = observations.fluxnet_holdout(cells['kind'], cells['tower'], fraction=HELD_SHARE, seed=HELD_SEED)
    clean = np.zeros(held.size, bool)
    clean[np.asarray(weights.src_indices)[np.asarray(observations.uncontaminated_training_cells(weights, held))]] = True
    usable = cells['tower'] & ~held & clean
    check = observations.fluxnet_holdout(cells['kind'], usable, fraction=CHECK_SHARE, seed=CHECK_SEED)
    old, at = records['year'] < held_out_from, records['cell']
    return dict(train=old & (usable & ~check)[at], check=old & check[at], held_towers=old & held[at], held_years=~old & usable[at]), held


def score(relation, r, kind):
    """Error, and the factor on photosynthesis with which the relation fits best: 1 where it tells the level right."""
    run = jax.jit(lambda f: fluorescence(relation, f * r['photosynthesis'], r['weather'], r['cover']))
    factors = np.round(np.arange(.2, 2.51, .05), 2)
    square = (np.stack([np.asarray(run(f)) for f in factors]) - r['fluorescence']) ** 2
    one, kinds = square[np.argmin(np.abs(factors - 1))], kind[r['cell']]
    of = lambda m: float(factors[square[:, m].mean(1).argmin()])
    return dict(n=len(one), towers=len(np.unique(r['cell'])), rmse=float(np.sqrt(one.mean())), r2=float(1 - one.mean() / r['fluorescence'].var()),
                best_factor=of(np.ones(len(one), bool)),
                best_factor_by_plants={DRIVER_PLANT_COVER[k]: of(kinds == k) for k in np.unique(kinds)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', type=Path, required=True, help='configuration of the fit: satellite file, years, and where the relation goes')
    a = p.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(a.config.read_text())
    out = Path(cfg['fluorescence_relation'])
    if out.exists():
        raise FileExistsError(out)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    records, cells = tower_records(cfg['driver_file'], cfg['first_year'], cfg['last_year'])
    masks, held = split(records, cells, cfg['held_out_from'], MODEL_COLUMNS)
    part = {name: {k: v[m] for k, v in records.items()} for name, m in masks.items()}
    relation, curve = train(part['train'], part['check'], len(np.unique(part['train']['cell'])))
    scores = {name: score(relation, r, cells['kind']) for name, r in part.items()}
    scores['plants'] = dict(zip(DRIVER_PLANT_COVER, np.exp(np.asarray(relation.plants)).round(3).tolist()))
    scores['stopped_at'] = int(curve.argmin())
    out.parent.mkdir(parents=True, exist_ok=True)
    observations.save_relation(out, relation, held_cells=held, scores=json.dumps(scores))
    print(json.dumps(scores, indent=1), flush=True)


if __name__ == '__main__':
    main()
