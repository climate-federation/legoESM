#!/usr/bin/env python
"""The fitted plant parameters on another grid than that of the fit: its networks answer for the new places.

``fit_land_carbon.py`` trains networks that turn position, main plant type and climate of a place into its parameters,
``fit_slow_carbon.py`` one that turns position and the first main plant type since 1700 into the turnover of wood and
soil.  A run on a finer grid gets their answers for its own places, not copies of the coarse cells.  The climate is
standardised as in the fit and held to the range of the fit's places, because the networks have seen nothing beyond.

    fitted_parameters_on_grid.py --fits FIT/network_0 ... FIT/network_4 --second SECOND --run-config RUN.yaml \\
        --plants-since-1700 surfdata_1700_2010.nc --weather weather.npz --out parameters.npz

``--weather``: ``T_air`` [K] and ``precip`` [mm/day], each (year, month, column of the new grid), of the years of the fit.
Nothing is written unless every network gives back the whole file that its fit has stored for the old places.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_land_carbon as leaf
import fit_slow_carbon as slow
from run_lmip_biophys import args_from_config, build_land_model, grid_latlon_rad, make_grid

from legoesm.land.boundary_data import dominant_pft_index
from legoesm.land.global_surface_data import get_surfdata_preset, load_global_surface_data
from legoesm.land.lmip_config import load_config
from legoesm.ml.training import load_checkpoint


class Places(NamedTuple):
    """What the fit's functions read of a grid."""
    lat: Any                           # [rad]
    lon: Any
    pft: np.ndarray                    # main plant type
    n_pft: int
    land: np.ndarray
    vegetated: np.ndarray


class Fit(NamedTuple):
    network: Any
    reference: Any                     # the untrained network
    leaf_area: np.ndarray              # of every plant type, from which the fit started
    update: int
    stamp: np.ndarray


def places_of(args, grid, gsd, is_plant):
    """The :class:`Places` of a run: the land of its map, none south of ``land_lat_min``."""
    lat, lon = grid_latlon_rad(grid)
    pft = dominant_pft_index(gsd)
    land = (np.asarray(gsd.f_land)[0] > args.land_frac_min) & (np.rad2deg(np.asarray(lat)) >= args.land_lat_min)
    return Places(lat, lon, pft, gsd.pft_frac.shape[-1], land, land & (np.asarray(is_plant)[pft] > 0))


def standardised(numbers, of_fit):
    """Climate (place, number) on the scale of the fit's vegetated places ``of_fit``, held to their range; NaN where it is not finite."""
    held = np.where(np.isfinite(numbers), np.clip(numbers, of_fit.min(0), of_fit.max(0)), np.nan)
    return (held - of_fit.mean(0)) / of_fit.std(0)


def stored_fit(folder, ex, climate):
    """The network of a fit's folder; raises unless it writes the file of parameters stored beside it once more."""
    cfg, names = leaf.load_fit_config(folder / 'config.yaml'), ' '.join(leaf.PARAMETERS + leaf.INITIAL_POOLS)
    template = leaf.init_network(leaf.predictors(ex, climate, np.arange(1), ex.pft[:1]).shape[1], cfg['network_width'], key=jax.random.PRNGKey(0))
    network, reference, seen = load_checkpoint((template, template, np.zeros(2 + ex.n + len(names) + ex.n_pft)), folder / 'network.eqx')
    stamp = np.frombuffer(hashlib.sha256((folder / 'network.eqx').read_bytes()).digest(), np.uint8)
    with np.load(folder / 'parameters.npz') as stored, tempfile.TemporaryDirectory() as work:
        fit = Fit(network, reference, np.asarray(seen[-ex.n_pft:]), int(stored['update']), stamp)
        leaf.save_parameters(Path(work) / 'again.npz', ex, climate, *fit)
        with np.load(Path(work) / 'again.npz') as again:
            for name in stored.files:
                if name != 'identity' and not (again[name].shape == stored[name].shape and np.allclose(again[name], stored[name], rtol=1e-6, atol=0.)):
                    raise ValueError(f'{folder}: the network does not give the stored {name}; plants, climate or code have changed')
    return fit


def stored_turnover(folder, ex):
    """The (network, untrained network) of the second stage's folder, checked in the same way."""
    with np.load(folder / 'stocks.npz') as z:
        land, first, stored = z['land'], z['first_type'], [z[f'{n}_factor'] for n in ('wood', 'soil', 'litter')]
    known = leaf.static_predictors(ex.lat[land], ex.lon[land], jnp.asarray(first), ex.n_pft)
    template = slow.init_network(known.shape[1], 0)
    networks = load_checkpoint((template, template), folder / 'network.eqx')
    if not all(np.allclose(a, b, rtol=1e-6, atol=0.) for a, b in zip(slow.factors(*networks, known, ex.n_pft), stored, strict=True)):
        raise ValueError(f'{folder}: the network does not give the stored factors')
    return networks


def write(out, places, climate, fits, turnover=None, first=None):
    """``parameters.npz`` of the mean of the ``fits`` at ``places``; with ``turnover`` and the ``first`` plants since 1700, of both stages."""
    if not np.isfinite(climate[places.land]).all():
        raise ValueError('land without a climate')
    parts = [out.with_suffix(f'.{i}.npz') for i in range(len(fits))]
    for part, fit in zip(parts, fits, strict=True):
        leaf.save_parameters(part, places, climate, fit.network, fit.reference, fit.leaf_area, fit.update, fit.stamp)
    mean = out.with_suffix('.mean.npz')
    leaf.mean_parameters(mean, parts)
    if turnover is not None:
        land = np.flatnonzero(places.land)
        entries = slow.first_stage(mean, land)
        known = leaf.static_predictors(places.lat[land], places.lon[land], jnp.asarray(first[land]), places.n_pft)
        slow.write_parameters(mean, entries, places.pft[entries['place']], land, *slow.factors(*turnover, known, places.n_pft))
    mean.replace(out)
    for part in parts:
        part.unlink()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--fits', type=Path, nargs='+', required=True, help='folders of the first stage, one per network')
    p.add_argument('--second', type=Path, help='folder of the second stage')
    p.add_argument('--run-config', type=Path, required=True, help='a run on the new grid, with its plant cover')
    p.add_argument('--plants-since-1700', type=Path, help='surface data with the plants of 1700 and of every year since (needed with --second)')
    p.add_argument('--weather', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if (a.second is None) != (a.plants_since_1700 is None):
        p.error('--second and --plants-since-1700 belong together')
    ex = leaf.Experiment(leaf.load_fit_config(a.fits[0] / 'config.yaml'))
    of_fit, own = leaf.climate_numbers(*ex.weather_months())[ex.vegetated], ex.climate()
    fits = [stored_fit(f, ex, own) for f in a.fits]
    turnover = None if a.second is None else stored_turnover(a.second, ex)

    args = args_from_config(load_config(a.run_config), argparse.Namespace(output_dir='', restart_from=''))
    grid = make_grid(args.grid_type, args.resolution, args.lon_start)
    places = places_of(args, grid, build_land_model(args, grid)[2], ex.canopy.lut_isveg)
    first = None
    if a.second is not None:
        history = load_global_surface_data(get_surfdata_preset('legoesm_surfdata')._replace(surf_path=str(a.plants_since_1700)), grid)
        if int(history.years[0]) != slow.SPINUP_YEAR:
            raise ValueError(f'{a.plants_since_1700}: begins in {int(history.years[0])}')
        first = slow.first_plants(np.asarray(history.pft_frac).argmax(-1))
    with np.load(a.weather) as z:
        numbers = leaf.climate_numbers(z['T_air'], z['precip'])
    outside = ((numbers < of_fit.min(0)) | (numbers > of_fit.max(0)))[places.vegetated].any(1)
    print(f'{places.vegetated.sum()} places with plants, {outside.sum()} of them with a climate outside the range of the fit')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, places, standardised(numbers, of_fit), fits, turnover, first)


if __name__ == '__main__':
    main()
