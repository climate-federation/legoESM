"""Offline #2977 pressure-filter census; positive work adds dry total energy.

The filter's air carries its enthalpy, kinetic and potential energy along, so its
work must vanish (``energy_W_m2``); ``uncarried_W_m2`` is what moving the air alone
would add (0.17 W/m^2 on the #2977 production state, before 2026-12-27).
Uses #2832's JVP energy work and per-species mass closure.
An existing production checkpoint supplies the state, not synthetic noise.
No physics, new energy sink, or climate-drift inference is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationModel, mpas_model_tendencies,
)
from legoesm.core.conservation import WATER_MASS_SPECIES, dycore_column_energy
from legoesm.core.field import Field
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.core.state import HydrostaticState
from legoesm.driver.component_factory import create_atmosphere_dycore
from legoesm.driver.run_config_yaml import load_yaml_config
from legoesm.grids.factory import create_grid
from legoesm.grids.vertical import make_cam6_l32_levels


def pressure_filter_budget(state, mesh, coord, cfg, scales=(0.0, 0.5, 1.0)):
    """Area-mean signed rates from isolated pressure-filter tendencies.

    This is the #2832 census functional: dry cp*T + native TRiSK KE + terrain
    potential energy, not KE alone. No boundary flux on the spherical mesh.
    """
    ps, T, u = state.p_s.data, state.T.data, state.u.data
    weights = jnp.asarray(mesh.areaCell) / jnp.sum(mesh.areaCell)
    dp = coord.layer_thickness_dp(ps)
    dB = jax.jvp(coord.layer_thickness_dp, (ps,), (jnp.ones_like(ps),))[1]
    ke = kinetic_energy_cell_3d(u, mesh)

    def energy(wind, temp, pressure):
        return jnp.sum(weights * dycore_column_energy(
            temp, kinetic_energy_cell_3d(wind, mesh),
            coord.layer_thickness_dp(pressure), state.phis.data, pressure))

    base = mpas_model_tendencies(state, mesh, coord, cfg._replace(nu_del4_ps=0.0))
    rows = []
    for scale in scales:
        tend = mpas_model_tendencies(state, mesh, coord,
                                    cfg._replace(nu_del4_ps=scale * cfg.nu_del4_ps))
        dps = tend.dp_s_dt.data - base.dp_s_dt.data
        du = tend.du_dt.data - base.du_dt.data
        dT = tend.dT_dt.data - base.dT_dt.data
        ddp = dB * dps[:, None]
        work = jax.jvp(energy, (u, T, ps), (du, dT, dps))[1]
        rate = jnp.sum((constants.c_pd * T + ke) * ddp, axis=-1) + state.phis.data * dps
        uncarried = jnp.sum(weights * rate) / constants.g
        # The three parts of ``uncarried``: enthalpy, kinetic, terrain potential.
        parts = [jnp.sum(weights * x) / constants.g for x in (
            jnp.sum(constants.c_pd * T * ddp, axis=-1), jnp.sum(ke * ddp, axis=-1),
            state.phis.data * dps)]
        air = jnp.sum(weights * dps) / constants.g
        gross_air = jnp.sum(weights * jnp.abs(dps)) / constants.g
        water = 0.0
        gross_water = 0.0
        uncompensated = 0.0
        for name in WATER_MASS_SPECIES:
            if name not in (state.tracers or {}):
                continue
            q = state.tracers[name].data
            dq = tend.tracer_tendencies[name].data - base.tracer_tendencies[name].data
            water += jnp.sum(weights[:, None] * (dp * dq + q * ddp)) / constants.g
            gross_water += jnp.sum(weights[:, None] * jnp.abs(q * ddp)) / constants.g
            uncompensated += jnp.sum(weights[:, None] * q * ddp) / constants.g
        values = dict(scale=scale, energy_W_m2=float(work), uncarried_W_m2=float(uncarried),
                      gross_energy_W_m2=float(jnp.sum(weights * jnp.abs(rate)) / constants.g),
                      enthalpy_W_m2=float(parts[0]), kinetic_W_m2=float(parts[1]),
                      terrain_W_m2=float(parts[2]),
                      air_kg_m2_s=float(air), water_kg_m2_s=float(water),
                      dry_air_kg_m2_s=float(air - water), gross_air_kg_m2_s=float(gross_air),
                      gross_water_kg_m2_s=float(gross_water),
                      uncompensated_water_kg_m2_s=float(uncompensated))
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError('Non-finite pressure-filter budget')
        rows.append(values)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    if not jax.config.x64_enabled:
        raise RuntimeError('Run with JAX_ENABLE_X64=1 for the fp64 budget census')
    set_policy(PrecisionPolicy.fp64())
    from scripts.run import run_amip
    parser = run_amip.build_arg_parser()
    parser.set_defaults(**load_yaml_config(args.config, parser))
    cfg = run_amip.build_config_from_args(parser.parse_args([]))
    assert cfg.grid.resolution == 6 and cfg.grid.vertical_coord == 'cam_l32'
    mesh = create_grid('mpas', cfg.grid.resolution)
    coord = make_cam6_l32_levels()
    model = create_atmosphere_dycore(cfg, mesh, coord)
    production_cfg = model.config
    # Deliberately disable inventory fixers for the requested raw work census.
    model.config = model.config._replace(fix_mass=False, energy_fixer=False,
                                         anchor_mass_to_initial=False)
    assert model.config.vertical_form == 'as83'
    checkpoint = Path(args.checkpoint)
    with np.load(checkpoint, allow_pickle=False) as data:
        checkpoint_dtypes = {name: str(data[name].dtype)
                             for name in ('u', 'T', 'p_s', 'phis')}
        arrays = {name: jnp.asarray(data[name], dtype=jnp.float64)
                  for name in ('u', 'T', 'p_s', 'phis')}
        tracers = {str(name): Field(jnp.asarray(data[f'trc_{name}'], dtype=jnp.float64),
                                   name=str(name), dims=('nCells', 'nlev'))
                   for name in data['tracer_names']}
        day = float(data['day'])
        assert arrays['u'].shape == (mesh.nEdges, coord.n_levels)
        assert arrays['T'].shape == (mesh.nCells, coord.n_levels)
        assert arrays['p_s'].shape == arrays['phis'].shape == (mesh.nCells,)
        np.testing.assert_allclose(data['meta_vgrid'],
                                   np.stack([coord.A_half, coord.B_half]),
                                   atol=5e-7, rtol=0.0)  # existing restart storage guard
    state = HydrostaticState(
        u=Field(arrays['u'], name='u', dims=('nEdges', 'nlev')),
        T=Field(arrays['T'], name='T', dims=('nCells', 'nlev')),
        p_s=Field(arrays['p_s'], name='p_s', dims=('nCells',)),
        phis=Field(arrays['phis'], name='phis', dims=('nCells',)), tracers=tracers)
    print('STATE', {name: (x.shape, str(x.dtype)) for name, x in arrays.items()}, flush=True)
    rows = pressure_filter_budget(state, mesh, coord, model.config)
    for row in rows:
        assert abs(row['energy_W_m2']) <= 1e-12 * row['gross_energy_W_m2']
        if row['scale']:
            assert row['gross_air_kg_m2_s'] > 0
            assert abs(row['air_kg_m2_s']) <= 1e-12 * row['gross_air_kg_m2_s']
            assert abs(row['water_kg_m2_s']) <= 1e-12 * row['gross_water_kg_m2_s']
            assert abs(row['dry_air_kg_m2_s']) <= 1e-12 * (
                row['gross_air_kg_m2_s'] + row['gross_water_kg_m2_s'])
            assert abs(row['uncompensated_water_kg_m2_s']) > 1e-12 * row['gross_water_kg_m2_s']
        else:
            assert row['energy_W_m2'] == row['water_kg_m2_s'] == row['air_kg_m2_s'] == 0
    np.testing.assert_allclose(rows[1]['uncarried_W_m2'], 0.5 * rows[2]['uncarried_W_m2'],
                               rtol=1e-12, atol=1e-15)
    weights = jnp.asarray(mesh.areaCell) / jnp.sum(mesh.areaCell)

    def inventory(s):
        pressure = s.p_s.data
        layer = coord.layer_thickness_dp(pressure)
        water = sum(jnp.sum(weights[:, None] * s.tracers[k].data * layer) / constants.g
                    for k in WATER_MASS_SPECIES if k in s.tracers)
        air = jnp.sum(weights * pressure) / constants.g
        energy = jnp.sum(weights * dycore_column_energy(
            s.T.data, kinetic_energy_cell_3d(s.u.data, mesh), layer, s.phis.data, pressure))
        # Frozen moist part (vapour +L_v, ice -L_f): the positivity stage after
        # the fixer trades it against c_p*T when vapour refills condensate.
        # Same constant reference L as core.conservation's positivity stage.
        latent = sum(coef * jnp.sum(weights[:, None] * s.tracers[k].data * layer) / constants.g
                     for k, coef in (('q_v', constants.L_v), ('q_i', -constants.L_f),  # latent-ok: reference energy definition
                                     ('q_s', -constants.L_f), ('q_g', -constants.L_f))  # latent-ok: reference energy definition
                     if k in s.tracers)
        return np.asarray([air - water, water, energy, latent])

    initial = inventory(state)

    def paired_step(dt, energy_fixer):
        """Changes over one step for pressure scales 0 and 1, and the states."""
        outs = [MPASPrimitiveEquationModel(mesh, coord, model.config._replace(
            energy_fixer=energy_fixer, nu_del4_ps=scale * production_cfg.nu_del4_ps)).step(state, dt)
            for scale in (0.0, 1.0)]
        changes = [inventory(out) - initial for out in outs]
        assert np.all(np.isfinite(changes))
        return changes, outs

    dt = cfg.dycore.dt
    changes, outs = paired_step(dt, False)
    delta = changes[1] - changes[0]
    fixed, fixed_outs = paired_step(dt, True)
    # The uniform heating actually applied [K, +warming]: on minus off.
    applied = [np.asarray(on.T.data - off.T.data) for on, off in zip(fixed_outs, outs)]
    fixer_dT = [float(x.mean()) for x in applied]
    assert max(float(np.ptp(x)) for x in applied) < 1e-11  # uniform to T roundoff
    fixer_census = {
        name: dict(scale0_step_J_m2=float(c[0][2]), scale1_step_J_m2=float(c[1][2]),
                   scale1_minus_scale0_J_m2=float(c[1][2] - c[0][2]),
                   scale1_step_latent_J_m2=float(c[1][3]),
                   scale1_step_dry_plus_latent_J_m2=float(c[1][2] + c[1][3]))
        for name, c in (('off', changes), ('on', fixed))}
    fixer_census['dT_K'] = dict(scale0=fixer_dT[0], scale1=fixer_dT[1],
                                scale1_minus_scale0=fixer_dT[1] - fixer_dT[0])
    # The paired rate must approach the instantaneous work as dt shrinks.
    dt_rates = {dt: float(delta[2]) / dt}
    for factor in (2, 4, 8):
        c, _ = paired_step(dt / factor, False)
        dt_rates[dt / factor] = float(c[1][2] - c[0][2]) * factor / dt
    result = dict(sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  checkpoint_day=day, checkpoint_dtypes=checkpoint_dtypes,
                  deck=args.config, nCells=mesh.nCells, nlev=coord.n_levels,
                  mesh_geometry_sha256=hashlib.sha256(np.asarray(mesh.areaCell).tobytes() +
                                                     np.asarray(mesh.cellsOnEdge).tobytes()).hexdigest(),
                  dtype=str(state.T.data.dtype),
                  JAX_PLATFORMS=os.environ.get('JAX_PLATFORMS'),
                  JAX_ENABLE_X64=os.environ.get('JAX_ENABLE_X64'),
                  source_diff_sha256=hashlib.sha256(subprocess.check_output(
                      ['git', 'diff', 'HEAD', '--', 'packages', 'src', 'scripts', 'config'])).hexdigest(),
                  resolved_config=production_cfg._asdict(),
                  fixer_overrides=dict(fix_mass=False, energy_fixer=False, anchor_mass_to_initial=False),
                  dt_s=dt, rows=rows, energy_fixer_step=fixer_census,
                  fixer_off_paired_rate_W_m2_by_dt_s=dt_rates,
                  step_scale1_minus_scale0=dict(dry_air_kg_m2=float(delta[0]),
                      water_kg_m2=float(delta[1]), energy_J_m2=float(delta[2])))
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
