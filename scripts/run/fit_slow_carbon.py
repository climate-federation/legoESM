#!/usr/bin/env python
"""Fit the turnover of wood and soil carbon to maps of live biomass and soil carbon, without running the hourly model.

Second stage after ``fit_land_carbon.py`` (leaf carbon).  Runs of the hourly model with the parameters of the
first stage have written what wood and soil gained and lost in single years (tape ``annual``);
:mod:`legoesm.land.carbon.slow_pools` takes the pools from 1700 to today with other turnover rates.  A small
network as in the first stage turns position and plant type into three factors: on the turnover of wood, on that of
slow and passive soil carbon, and on the share of litter that becomes soil carbon.  The soil's stock cannot tell the
last two apart; the prior spreads the change over both, and the slowest turnover alone does not reach the stocks
observed under grass and crops.

The factors belong to the place, not to what grows there: the network gets the main plant type of 1700 (of the first
year with plants, where that is bare ground), and its answer holds for every later one.  With factors by plant type,
land that became a field gained soil carbon although less litter came: the stocks seen under today's crops were
explained by crops whose soil keeps carbon for long.

Observed: live biomass of woody plants (Xu et al. 2021, mean of the years outside the held-out ones) and the carbon
of the mineral soil down to 1 m (HWSD v2), both with equal weight.  The model's side of the first is its wood and,
of the other living pools, the share that trees and shrubs have in the plant cover.  Its soil pools have no depth;
peat and permafrost soils are left out, because the model does not describe them.

    fit_slow_carbon.py --config config/lmip/gcb2026_leaf_area_fit.yaml --run-config S3.yaml --fitted FIT/parameters.npz \\
        --start SPINUP/lmip_biophys.annual.*.nc --years S3/lmip_biophys.annual.????.nc --soil soil_carbon_targets_2deg_v2.npz --out FOLDER
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

REPO = Path(__file__).resolve().parents[2]
for folder in (REPO, REPO / 'scripts/run'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from legoesm.land.carbon.config import CarbonConfig, CarbonState, __param_spec__
from legoesm.land.carbon.slow_pools import TAPE, SlowFlows, slow_flows, slow_history
from legoesm.ml.physics.model import apply_dense_mlp, init_dense_mlp

SPINUP_YEAR = 1700
# Relative error of a stock, and the stock [gC/m2] that is uncertain anywhere.  Soil: as in the target builder.
ERRORS = {'biomass': (.3, 500.), 'soil': (.5, 1000.)}
PRIOR_WIDTH = 2.                       # e-folds
UPDATES, LEARNING_RATE, PRIOR_WEIGHT = 1500, 5e-3, .01


class History(NamedTuple):
    """What the hourly runs, the land-use map and the first stage give, for ``place`` in rows of land."""
    flows: SlowFlows                   # (known year, place)
    position: np.ndarray               # (year,) between the known years
    wood_left: np.ndarray              # (year, place) after the clearing of the New Year
    harvest: np.ndarray                # (1 + year, place) wood that people take [gC/m2/yr], from the year of the equilibrium on
    kind: np.ndarray                   # (year, place) main plant type, 0 = bare ground
    other_live: np.ndarray             # (place,) leaves, reserve and roots of trees and shrubs, mean of the observed years [gC/m2]
    observed_years: np.ndarray         # (year,) weights of the mean that the maps show


def first_plants(kind):
    """(place,) main plant type of the first year that has one, from ``kind`` (year, place); 0 where none ever does."""
    return np.take_along_axis(kind, (kind > 0).argmax(0)[None], axis=0)[0]


def refuse_plants_in_one_of_the_first_two_years(kind):
    """:func:`slow_history` gives the first year the factors of the second, and bare ground has none."""
    if np.any((kind[0] > 0) != (kind[1] > 0)):
        raise ValueError('places with plants in only one of the first two years')


def bounded(base, low, high, delta):
    """``base`` moved by ``delta`` on the logit scale of its bounds."""
    share = (base - low) / (high - low)
    return low + (high - low) * jax.nn.sigmoid(jnp.log(share) - jnp.log1p(-share) + delta)


def wood_factor_bounds():
    """Factors that keep the turnover of wood inside its declared bounds."""
    low, high = __param_spec__['CarbonConfig']['params']['tor_wood']['bounds']
    return low / CarbonConfig().tor_wood, high / CarbonConfig().tor_wood


def soil_factor_bounds():
    """Factors that keep both soil rates inside their declared bounds."""
    spec, default = __param_spec__['CarbonConfig']['params'], CarbonConfig()
    low, high = zip(*(np.array(spec[n]['bounds']) / getattr(default, n) for n in ('tor_som_slow', 'tor_som_passive')))
    return max(low), min(high)


def litter_factor_bounds():
    """Factors on the share of litter that becomes soil carbon, for litter that lasts as long as by default.

    The two loss rates add up to the default's; the hourly step's exponential form moves loss and share by less than 0.5 %.
    """
    spec, default = __param_spec__['CarbonConfig']['params'], CarbonConfig()
    loss = default.decomp_rate + default.tor_litter
    low = max(spec['decomp_rate']['bounds'][0], loss - spec['tor_litter']['bounds'][1])
    high = min(spec['decomp_rate']['bounds'][1], loss - spec['tor_litter']['bounds'][0])
    return low / default.decomp_rate, high / default.decomp_rate


def init_network(n_input, seed):
    return init_dense_mlp(n_input, 3, 32, 3, key=jax.random.PRNGKey(seed))


def factors(network, reference, predictors, n_type):
    """(wood, soil, litter) factors, each (place, type), the same for all plants of a place; 1 for the untrained network and on bare ground (type 0)."""
    def run(net):
        return jax.vmap(lambda x: apply_dense_mlp(*net, x, activation=jax.nn.relu))(predictors)
    delta = (run(network) - run(reference))[:, None]
    each = [bounded(1., *b, delta[..., i]) for i, b in enumerate((wood_factor_bounds(), soil_factor_bounds(), litter_factor_bounds()))]
    return tuple(jnp.where(jnp.arange(n_type) > 0, f, 1.) for f in each)


def stocks(wood, soil, litter, history, config):
    """Biomass of woody plants and soil carbon [gC/m2] of the observed years."""
    by_year = lambda table: jnp.take_along_axis(table.T, history.kind, axis=0)
    pools = slow_history(history.flows, history.position, history.wood_left, history.harvest, by_year(wood), by_year(soil), by_year(litter), config)
    mean = lambda pool: history.observed_years @ pool
    return {'biomass': mean(pools.wood) + history.other_live, 'soil': mean(pools.active + pools.slow + pools.passive)}


def residuals(model, observed):
    """Log differences over the log error; 0 where nothing was observed."""
    out = {}
    for name, (error, floor) in ERRORS.items():
        seen = jnp.isfinite(observed[name])
        o = jnp.where(seen, observed[name], 0.)
        out[name] = jnp.where(seen, jnp.log((model[name] + floor) / (o + floor)) / error, 0.)
    return out


def train(history, predictors, observed, area, config, *, seed, n_type, updates=UPDATES):
    """(:func:`factors`, misfit of every update, (network, untrained network)).  ``predictors``: (place, predictor).  ``observed`` is NaN at places that must not be used."""
    network = reference = init_network(predictors.shape[-1], seed)
    weight = {n: np.isfinite(o) * area / (np.isfinite(o) * area).sum() for n, o in observed.items()}

    @eqx.filter_jit
    def update(network, opt):
        def loss(net):
            now = factors(net, reference, predictors, n_type)
            r = residuals(stocks(*now, history, config), observed)
            data = sum(jnp.sum(weight[n] * r[n] ** 2) for n in r)
            return data + PRIOR_WEIGHT * sum(jnp.mean((jnp.log(f) / PRIOR_WIDTH) ** 2) for f in now), data
        (_, data), gradient = eqx.filter_value_and_grad(loss, has_aux=True)(network)
        step, opt = adam.update(gradient, opt, network)
        return eqx.apply_updates(network, step), opt, data
    adam = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(LEARNING_RATE, updates)))
    opt, log = adam.init(eqx.filter(network, eqx.is_array)), []
    for _ in range(updates):
        network, opt, data = update(network, opt)
        log.append(float(data))
        if not np.isfinite(log[-1]):
            raise FloatingPointError(f'update {len(log)}: misfit {log[-1]}')
    return factors(network, reference, predictors, n_type), log, (network, reference)


def score(model, observed, area, places):
    """Per stream: totals [PgC] over the observed places, and spread and bias of the log difference."""
    out = {}
    for name in ERRORS:
        o, m = observed[name][places], np.asarray(model[name])[places]
        seen = np.isfinite(o)
        w = area[places][seen]
        d = np.log((m[seen] + ERRORS[name][1]) / (o[seen] + ERRORS[name][1]))
        bias = np.sum(w * d) / w.sum()
        out[name] = dict(places=int(seen.sum()), model_PgC=float(np.sum(w * m[seen]) / 1e15), observed_PgC=float(np.sum(w * o[seen]) / 1e15),
                         log_bias=float(bias), log_rmse=float(np.sqrt(np.sum(w * d ** 2) / w.sum())))
    return out


def land_fraction(path):
    """Land share of every column of the run that wrote ``path``."""
    import netCDF4
    with netCDF4.Dataset(path) as d:
        return np.ma.filled(d['land_fraction'][:], 0.).reshape(-1)


def read_tapes(paths, names, places):
    """{name: (file, place)} of yearly means; 0 where the model has no land (small islands that only the plant map knows)."""
    import netCDF4
    out = {n: [] for n in names}
    for p in paths:
        with netCDF4.Dataset(p) as d:
            sea = np.ma.filled(d['land_fraction'][:], np.nan).reshape(-1)[places] == 0.
            for n in names:
                v = np.ma.filled(d[n][:].astype(float), np.nan)
                if v.shape[0] != 1:
                    raise ValueError(f'{p}: expected the output of one year')
                out[n].append(np.where(sea, 0., v[0].reshape(-1)[places]))
    out = {n: np.stack(v) for n, v in out.items()}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('missing values on land in the yearly output')
    return out


def first_stage(path, land):
    """The first stage's file, fitted at the places ``land``, whose runs had the default rates that this stage replaces."""
    fitted = dict(np.load(path))
    if not np.array_equal(fitted['by_type_place'], land):
        raise ValueError(f'{path}: fitted at other places')
    if again := {'tor_wood', 'tor_som_slow', 'tor_som_passive', 'decomp_rate', 'tor_litter'} & set(fitted):
        raise ValueError(f'{path}: its runs had other rates than the default ones: {sorted(again)}')
    return fitted


def write_parameters(path, entries, place_type, land, wood, soil, litter):
    """The :func:`first_stage`'s file with the new turnover rates added."""
    default = CarbonConfig()
    row, to_soil = np.searchsorted(land, entries['place']), default.decomp_rate * litter
    for name, table in (('tor_wood', default.tor_wood * wood), ('tor_som_slow', default.tor_som_slow * soil),
                        ('tor_som_passive', default.tor_som_passive * soil), ('decomp_rate', to_soil),
                        ('tor_litter', default.decomp_rate + default.tor_litter - to_soil)):
        entries = entries | {f'by_type_{name}': np.asarray(table), name: np.asarray(table)[row, place_type]}
    np.savez(path, **entries)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', type=Path, required=True, help='configuration of the first stage: satellite file, held-out years and places')
    p.add_argument('--run-config', type=Path, required=True, help='configuration of a run with the yearly plant cover (S3)')
    p.add_argument('--fitted', type=Path, required=True, help='parameters.npz of the first stage, as the runs used it')
    p.add_argument('--start', type=Path, nargs='+', required=True, help='annual output of the last spin-up cycle; its mean stands for 1700')
    p.add_argument('--years', type=Path, nargs='+', required=True, help='annual output of single years after 1700, file names with the year')
    p.add_argument('--soil', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if (a.out / 'parameters.npz').exists():
        raise FileExistsError(a.out / 'parameters.npz')
    import fit_land_carbon as leaf
    from run_lmip_biophys import args_from_config, build_land_model, grid_latlon_rad, make_grid

    from legoesm.land import observation_operators as observations
    from legoesm.land.boundary_data.builders import cover_fracs
    from legoesm.land.forcing.wood_harvest import load_wood_harvest
    from legoesm.land.land_use_change import LandProducts, clear_plants, yearly_harvest
    from legoesm.land.lmip_config import load_config
    from legoesm.land.surface_params import woody_share

    cfg = leaf.load_fit_config(a.config)
    ex = leaf.Experiment(cfg)
    land = np.flatnonzero(ex.land)
    args = args_from_config(load_config(a.run_config), argparse.Namespace(output_dir='', restart_from=''))
    if args.cover_year is not None or Path(args.carbon_parameters or '').resolve() != a.fitted.resolve():
        raise ValueError(f'{a.run_config}: needs yearly plant cover and the parameters of {a.fitted}')
    grid = make_grid(args.grid_type, args.resolution, args.lon_start)
    _, _, gsd, *_ = build_land_model(args, grid)

    known = [int(f.name.split('.')[-2]) for f in a.years]
    seen_years = range(cfg['first_year'], cfg['held_out_from'])
    if known != sorted(set(known)) or known[0] <= SPINUP_YEAR or not set(seen_years) <= set(known):
        raise ValueError(f'--years: need every year {seen_years[0]}-{seen_years[-1]} and earlier ones, in order')
    names = (*TAPE, 'C_veg')
    first, later = read_tapes(a.start, names, land), read_tapes(a.years, names, land)
    tape = {n: np.concatenate((first[n].mean(0, keepdims=True), later[n])) for n in names}
    years = np.arange(SPINUP_YEAR + 1, known[-1] + 1)
    nothing, one = LandProducts(*(jnp.zeros(len(land)),) * 3), CarbonState(*(jnp.ones(len(land)),) * len(CarbonState._fields))
    wood = None
    if harvest_file := (args._cfg_luc or {}).get('harvest_file'):
        wood = load_wood_harvest(harvest_file, [SPINUP_YEAR, *years], *(np.rad2deg(np.asarray(x)) for x in grid_latlon_rad(grid)), land_fraction(a.start[0]))
    def taken(i, cover):
        return np.zeros(len(land)) if wood is None else np.asarray(yearly_harvest(**{k: v[i, land] for k, v in wood.items()}, cover=cover).wood.sum(-1))
    left, woody, before = [], [], np.asarray(cover_fracs(gsd, SPINUP_YEAR))[land]
    kind, harvest = [before.argmax(-1)], [taken(0, before)]
    for i, y in enumerate(years, 1):
        now = np.asarray(cover_fracs(gsd, int(y)))[land]
        kind.append(now.argmax(-1))
        left.append(np.asarray(clear_plants(one, nothing, before, now)[0].C_wood))
        harvest.append(taken(i, now))
        woody.append(woody_share(now))
        before = now
    observed_years = np.isin(years, seen_years) / len(seen_years)
    of_trees = np.stack(woody)[observed_years > 0] * (tape['C_veg'] - tape['C_wood'])[np.isin([SPINUP_YEAR, *known], seen_years)]
    fitted = first_stage(a.fitted, land)
    leaf.require_same_plants(fitted, ex)
    history = History(slow_flows(tape), np.interp(years, [SPINUP_YEAR, *known], np.arange(len(known) + 1.)), np.stack(left), np.stack(harvest), np.stack(kind[1:]),
                      of_trees.mean(0), observed_years)

    month = leaf.driver_months(cfg, ex)[0]
    biomass = np.mean([np.asarray(month(f'{y}-07')['biomass'].value)[land] for y in seen_years], axis=0)     # NaN where a year is missing
    soil = observations.load_soil_targets(a.soil)['hwsd_mineral'][0].reshape(-1)[land] * observations.GRAMS_PER_KG
    plants = ex.vegetated[land]
    observed = {'biomass': np.where(plants, biomass, np.nan), 'soil': np.where(plants, soil, np.nan)}
    held = observations.fluxnet_holdout(ex.pft, ex.land, fraction=cfg['held_out_places'], seed=cfg['seed'])[land]
    area = ex.area[land]
    kind = np.stack(kind)
    refuse_plants_in_one_of_the_first_two_years(kind)
    first = first_plants(kind)
    predictors = leaf.static_predictors(ex.lat[land], ex.lon[land], jnp.asarray(first), ex.n_pft)
    config = ex.model.carbon
    fit, log, networks = train(history, predictors, {n: np.where(held, np.nan, o) for n, o in observed.items()}, area, config, seed=cfg['seed'], n_type=ex.n_pft)

    result = {'misfit': [log[0], log[-1]]}
    model = {}
    for name, f in (('before', [jnp.ones_like(f) for f in fit]), ('after', fit)):
        model[name] = {k: np.asarray(v) for k, v in stocks(*f, history, config).items()}
        result[name] = {which: score(model[name], observed, area, places) for which, places in (('fitted places', ~held), ('held-out places', held))}
    a.out.mkdir(parents=True, exist_ok=True)
    write_parameters(a.out / 'parameters.npz', fitted, ex.pft[fitted['place']], land, *fit)
    leaf.save_checkpoint(networks, a.out / 'network.eqx')
    np.savez(a.out / 'stocks.npz', land=land, first_type=first, held=held, area=area, misfit=log, **{f'{n}_factor': f for n, f in zip(('wood', 'soil', 'litter'), fit)},
             **{f'observed_{k}': v for k, v in observed.items()}, **{f'{w}_{k}': v for w, m in model.items() for k, v in m.items()})
    (a.out / 'result.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
