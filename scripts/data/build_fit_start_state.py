"""Year starts of the leaf-area fit: leaf carbon brought down to the satellite's yearly mean.

The spin-up canopy used a prescribed map, so C_fol/LCMA starts about three times too
leafy. Leaf and labile carbon are scaled by the same factor and every gram removed goes
to litter: land carbon is unchanged, and the extra litter respiration is an artefact to
exclude from any later flux score. Places that are too bare are left alone, because
raising them would create carbon (design vote 2026-12-26: Claude + GLM; codex owed).

Every year starts with the carbon pools of one early year of the source run (``--carbon-of``) and
its own soil water, soil temperature and snow. The source run has the unfitted parameters, with
which some plants dwindle: Siberian larch loses a fifth of its leaves every year, and a dead place
gives the fit no gradient. Real changes of wood and soil carbon since that year are left out.

``--all-plants-grew-wood`` corrects a source run in which grass and crops grew wood too: the
wood keeps the share of the trees and shrubs, and the roots, which get what no longer goes to
wood, are raised to about the balance of that larger supply with what they shed and respire (at
the temperature of the deepest soil layer, close to the yearly mean).  This is a correction of
the start state, not a flux; its size is printed.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))

MIN_LAI = .01  # m2/m2; keeps the fit's multiplicative start correction able to act


def yearly_target(observed, prescribed):
    """Mean of 12 months; months the satellite misses take the prescribed map."""
    return np.mean(np.where(np.isfinite(observed), observed, prescribed), axis=0)


def on_model_columns(values, lat, lon, model_lat, model_lon):
    """(12, lat, lon) map as (12, column); refuses a map on any other grid or order."""
    here = np.stack([a.ravel() for a in np.meshgrid(lat, lon, indexing='ij')])
    there = np.stack([np.ravel(model_lat), np.ravel(model_lon)])
    if here.shape != there.shape or np.abs((here - there + 180.) % 360. - 180.).max() > 1e-3:
        raise ValueError('prescribed leaf area is not on the model columns')
    return np.reshape(values, (12, -1))


def match_leaf_carbon(c_fol, c_lab, c_lit, lcma, target_lai):
    """Scale leaf + labile carbon down to target_lai; the excess enters litter."""
    lai = c_fol / lcma
    goal = np.maximum(np.where(np.isfinite(target_lai), target_lai, lai), MIN_LAI)
    ratio = np.where(lai > goal, goal / np.maximum(lai, MIN_LAI), 1.)
    fol, lab = c_fol * ratio, c_lab * ratio
    return fol, lab, c_lit + (c_fol - fol) + (c_lab - lab)


def only_trees_grow_wood(c_wood, c_root, woody, T, carbon):
    """Wood and roots had only the share ``woody`` of the plants grown wood, at the same photosynthesis."""
    respired = carbon.r_maint_root * np.exp(carbon.Q10_exp * (T - carbon.T_ref_ra)) / carbon.tor_root    # per gram shed
    return c_wood * woody, c_root * (1. + (1. - woody) * (1. - carbon.f_root) / carbon.f_root / (1. + respired))


def main():
    import netCDF4
    import fit_land_carbon as T
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--prescribed', required=True, help='monthly file holding the prescribed LAI map')
    p.add_argument('--source', required=True, help='folder of default-run Jan-1 restarts')
    p.add_argument('--out', required=True, help='folder for the matched restarts')
    p.add_argument('--years', type=int, nargs='+', required=True)
    p.add_argument('--carbon-of', type=int, required=True, metavar='YEAR', help='January 1 whose carbon pools all years start with')
    p.add_argument('--all-plants-grew-wood', action='store_true', help='the source run dates from before the woody share')
    a = p.parse_args()
    cfg = T.load_fit_config(a.config)
    ex = T.Experiment(cfg)
    with netCDF4.Dataset(a.prescribed) as d:
        prescribed = on_model_columns(np.ma.filled(d['LAI'][:], np.nan), d['lat'][:], d['lon'][:],
                                      np.degrees(ex.lat), np.degrees(ex.lon))
    observed = dict(zip(a.years, T.load_observed(cfg, ex, a.years, np.arange(ex.n))[0]['LAI']))
    out, lcma = Path(a.out), float(ex.model.carbon.LCMA)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(Path(a.source) / f'restart_{a.carbon_of}_d000h00.npz', allow_pickle=False) as d:
        pools = {k: d[k] for k in d.files if k.startswith('carbon_')}
    for year in a.years:
        name = f'restart_{year}_d000h00.npz'
        if (out / name).exists() or (out / name).is_symlink():
            raise FileExistsError(f'{out / name}: remove it first; a link here would overwrite the original run')
        target = yearly_target(observed[year], prescribed)
        with np.load(Path(a.source) / name, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files} | pools
        old = {n: data[f'carbon_{n}'] for n in ('C_fol', 'C_lab', 'C_lit')}
        for n, new in zip(old, match_leaf_carbon(*old.values(), lcma, target)):
            data[f'carbon_{n}'] = np.where(ex.land, new, old[n]).astype(old[n].dtype)
        residual = np.abs(sum(data[f'carbon_{n}'] - old[n] for n in old))[ex.land].max()
        total = sum(old.values())[ex.land].max()
        if not residual <= 16 * np.finfo(old['C_lit'].dtype).eps * total:
            raise ValueError(f'{year}: carbon not conserved, {residual} gC/m2')
        if a.all_plants_grew_wood:
            carbon = ex.model.carbon
            before = [data['carbon_C_wood'], data['carbon_C_root']]
            after = only_trees_grow_wood(*before, np.asarray(carbon.woody), data['T_soil'][:, -1], carbon)
            pgc = lambda x: float(np.nansum(x * ex.area) / 1e15)
            print(f'{year}: wood {pgc(before[0]):.0f} -> {pgc(after[0]):.0f}, roots {pgc(before[1]):.0f} -> {pgc(after[1]):.0f} PgC')
            for n, was, new in zip(('C_wood', 'C_root'), before, after):
                data[f'carbon_{n}'] = np.where(ex.land, new, was).astype(was.dtype)
        np.savez(out / name, **data)
        mean = lambda x: float(np.nansum(x * ex.area) / ex.area.sum())
        moved = float(((data['carbon_C_lit'] - old['C_lit']) * ex.area).sum() / 1e15)
        print(f"{year}: leaf area {mean(old['C_fol'] / lcma):.2f} -> {mean(data['carbon_C_fol'] / lcma):.2f}, "
              f"target {mean(target):.2f} m2/m2; {moved:.2f} PgC to litter; residual {residual:.1e} gC/m2")


if __name__ == '__main__':
    main()
