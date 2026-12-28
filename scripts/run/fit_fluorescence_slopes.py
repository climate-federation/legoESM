#!/usr/bin/env python
"""Learn how much photosynthesis the fluorescence of a cell stands for: one slope per plant type, once, at flux towers.

``fit_land_carbon.py`` compares the model's photosynthesis with observed fluorescence (LCSPP, Fang et al.
2025) times this slope.  A straight line through zero is all that the towers support.  With towers left out
in turn it explains 72 % of their monthly photosynthesis, as much as a small network, with or without light,
temperature and vapour deficit; and bare ground shows no fluorescence.

The slope is a ratio of sums, which errors on either side leave alone.  Learned the other way round, from the
towers' photosynthesis to fluorescence, the relation came out flat, with twice the observed fluorescence where
little grows and too little in the wet tropics: most likely because a tower sees a stand and the satellite the
25 km around it, and a regression takes such scatter for a weak response.

A plant type with few towers leans on the slope of all.  Towers left out are told best where four count half:
single towers lie 20 to 70 % off their type, the types 24 % off each other.

A fifth of the towers of every plant type is kept out of this and of the fit, with whatever shares a model
column with them, and so are all years from ``held_out_from`` on.

    fit_fluorescence_slopes.py --config config/lmip/gcb2026_leaf_area_fit.yaml      # writes its ``fluorescence_slopes``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from legoesm.land import observation_operators as observations
from legoesm.land.observation_operators import DRIVER_PLANT_COVER

HELD_SEED, HELD_SHARE = 20261222, .2
HALF_TRUSTED = 4                       # towers with which a plant type's own slope counts as much as that of all
MODEL_COLUMNS = np.arange(-89., 90., 2.), np.arange(0., 360., 2.)      # centres [deg]


def slopes(records, kind):
    """[gC/m2/day per unit of LCSPP] of each of ``DRIVER_PLANT_COVER``; ``kind`` is the main plant type of every cell."""
    ratio = lambda m: np.log(records['photosynthesis'][m].sum() / records['fluorescence'][m].sum())
    kinds, everywhere = kind[records['cell']], ratio(slice(None))
    learned = np.full(len(DRIVER_PLANT_COVER), everywhere)
    for k in np.unique(kinds):
        towers = len(np.unique(records['cell'][kinds == k]))
        learned[k] += towers / (towers + HALF_TRUSTED) * (ratio(kinds == k) - everywhere)
    return np.exp(learned)


def tower_records(path, first_year, last_year):
    """Every month with tower photosynthesis in every 0.25-degree cell, and what the split needs to know of all cells."""
    import xarray as xr
    rows = []
    with xr.open_dataset(path) as ds:
        cover = np.stack([np.asarray(ds[n].values, float).ravel() for n in DRIVER_PLANT_COVER], axis=-1)
        land = np.isfinite(cover).all(-1)
        tower = np.zeros(land.size, bool)
        for i, year in enumerate(np.asarray(ds.time.values, 'datetime64[Y]').astype(int) + 1970):
            if not first_year <= year <= last_year:
                continue
            read = lambda name: np.asarray(ds[name].isel(time=i).values, float).ravel()
            gpp, evaporation = (observations.tower_flux(read, name) for name in ('gpp_fluxnet', 'et_fluxnet'))
            tower |= land & (np.isfinite(gpp) | np.isfinite(evaporation))
            seen = read('LCSPP')
            cell = np.flatnonzero(land & np.isfinite(gpp + seen))
            rows.append(dict(photosynthesis=gpp[cell], fluorescence=seen[cell], cell=cell, year=np.full(len(cell), year)))
        cells = dict(kind=np.where(land, np.argmax(np.nan_to_num(cover), axis=-1), -1), tower=tower, lat=np.asarray(ds.lat), lon=np.asarray(ds.lon))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, cells


def split(records, cells, held_out_from, columns):
    """Masks of the records, and the held cells. A training tower shares no model column with a held one."""
    weights = observations.spatial_weights(cells['lat'], cells['lon'], *columns)
    held = observations.fluxnet_holdout(cells['kind'], cells['tower'], fraction=HELD_SHARE, seed=HELD_SEED)
    clean = np.zeros(held.size, bool)
    clean[np.asarray(weights.src_indices)[np.asarray(observations.uncontaminated_training_cells(weights, held))]] = True
    old, at = records['year'] < held_out_from, records['cell']
    usable = (~held & clean)[at]
    return dict(train=old & usable, held_towers=old & held[at], held_years=~old & usable), held


def score(learned, records, kind):
    """How well fluorescence times slope tells the towers' photosynthesis, and observed over told on average: 1 where the level is right."""
    seen, kinds = records['photosynthesis'], kind[records['cell']]
    told = learned[kinds] * records['fluorescence']
    level = lambda m: float(seen[m].sum() / told[m].sum())
    return dict(n=len(seen), towers=len(np.unique(records['cell'])), rmse=float(np.sqrt(np.mean((told - seen) ** 2))),
                r2=float(1 - np.mean((told - seen) ** 2) / seen.var()), level=level(slice(None)),
                level_by_plants={DRIVER_PLANT_COVER[k]: level(kinds == k) for k in np.unique(kinds)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', type=Path, required=True, help='configuration of the fit: satellite file, years, and where the slopes go')
    a = p.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(a.config.read_text())
    out = Path(cfg['fluorescence_slopes'])
    if out.exists():
        raise FileExistsError(out)
    records, cells = tower_records(cfg['driver_file'], cfg['first_year'], cfg['last_year'])
    masks, held = split(records, cells, cfg['held_out_from'], MODEL_COLUMNS)
    part = {name: {k: v[m] for k, v in records.items()} for name, m in masks.items()}
    learned = slopes(part['train'], cells['kind'])
    scores = dict(slopes=dict(zip(DRIVER_PLANT_COVER, learned.round(2).tolist())), **{name: score(learned, r, cells['kind']) for name, r in part.items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, slopes=learned, held_cells=held, scores=json.dumps(scores))
    print(json.dumps(scores, indent=1), flush=True)


if __name__ == '__main__':
    main()
