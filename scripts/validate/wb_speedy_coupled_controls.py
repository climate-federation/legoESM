"""Actual CAM6/SPEEDY controls, isolated processes to avoid LLVM code limits.

This is the heavy manual science lane, not an ordinary CI unit test.
The native feasibility failure remains a failure; AD and FD run separately.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.gaussian import sh_analysis, sh_synthesis


def assert_tree_close(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)


def run_control(mode, out, sigma_record=None):
    """The unchanged v9 physics factory, on a small grid, with source ledger.

    Only the test's PhysicsState is extended with diagnostics; no source is
    read back by physics or dynamics. All original physics fields pass through.
    """
    from collections import namedtuple
    from pathlib import Path
    from types import SimpleNamespace
    import yaml
    from legoesm import constants
    from legoesm.core.conservation import WATER_MASS_SPECIES
    from legoesm.core.field import Field
    from legoesm.core.tracers import make_full_moisture_registry
    from legoesm.training.scale_build import build_mode_components

    set_policy(PrecisionPolicy.fp64())
    yml = yaml.safe_load(Path('config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml').read_text())
    yml['spectral'] = dict(yml['spectral'], n_max=3, dycore='speedy',
                           speedy_time_filter=0.06)
    yml['classical'] = dict(yml['classical'], rrtmgp_compute_fp32=False)
    cfg = SimpleNamespace(mode='physics', training_core='spectral', smoke=False,
                          multi_step_hours=(6, 12))
    if sigma_record is None:
        _, grid, sigma, params, make_seg, _, dt = build_mode_components(cfg, yml)
    else:
        # Test-only selection of the actual production storage geometry;
        # all physics/parameters/grid construction remain under fp64 policy.
        from unittest.mock import patch
        from legoesm.grids import vertical
        stored = vertical.create_sigma_coordinate(int(yml['nlev']), dtype=jnp.float32)
        expected = json.loads(sigma_record.read_text())['sigma_arrays']
        for name in ('sigma_half', 'sigma_full', 'dsigma'):
            np.testing.assert_array_equal(np.asarray(getattr(stored, name)),
                np.asarray(expected[name]['values'], dtype=expected[name]['dtype']))
        with patch.object(vertical, 'create_sigma_coordinate', return_value=stored):
            _, grid, sigma, params, make_seg, _, dt = build_mode_components(cfg, yml)
    seg = make_seg(params)
    base, radiation = seg._physics_fn, seg._rad_fn
    scfg = sp.SpeedyDycoreConfig(rgas=constants.R_d, akap=constants.kappa, grav=constants.g)
    ops = sp.speedy_operators(grid, sigma, scfg)
    shape = (grid.n_lat, grid.n_lon, sigma.n_levels)
    state = sp.speedy_rest_state(grid, sigma, cfg=scfg)
    state = state._replace(tracers={
        info.name: Field(jnp.broadcast_to(0.005 * sigma.sigma_full**3, shape)
                         if info.name == 'q_v' else jnp.zeros(shape),
                         name=info.name, dims=('lat', 'lon', 'level'), units=info.units)
        for info in make_full_moisture_registry(snow_number=True).tracers})
    core0 = base.init_phys_state(grid.n_lat*grid.n_lon, sigma.n_levels)
    cls = type(core0)
    Ledger = namedtuple('Ledger', (*cls._fields, 'budget_sources', 'budget_calls',
                                  'budget_energy_source'))
    empty = {k: jnp.zeros((), jnp.float64) for k in state.tracers}
    warm = int(getattr(radiation, '_wants_phys_state_ro', False))

    def wrap(ps):
        return Ledger(*ps, empty, jnp.zeros((), jnp.int32), jnp.zeros((), jnp.float64))

    def unwrap(ps):
        return cls(*ps[:len(cls._fields)])

    def physics(st, g, s):
        return base(st, g, s)

    def energy_power(st, tend):
        # Directional derivative of the EXISTING dry-energy diagnostic under
        # the actual physics source, including its column air-mass source.
        _, air_source, _ = sp.speedy_physics_air_sources(tend, st, grid, ops)
        ps_lag = jnp.exp(sh_synthesis(grid, st.lnps_hat.data))
        dlnps = sh_analysis(grid, jnp.sum(air_source, -1)/(
            ps_lag*jnp.sum(ops.dhs)))
        tangent = jax.tree.map(jnp.zeros_like, st)._replace(
            vor_hat=st.vor_hat.replace(data=tend.vor_hat.data),
            div_hat=st.div_hat.replace(data=tend.div_hat.data),
            T_hat=st.T_hat.replace(data=tend.T_hat.data),
            lnps_hat=st.lnps_hat.replace(data=dlnps))
        return jax.jvp(lambda x: sp.speedy_total_energy(x, grid, sigma, scfg),
                       (st,), (tangent,))[1]

    def entry(st, g, s, ps, **forcing):
        tend, new = base.with_phys_state(st, g, s, unwrap(ps), **forcing)
        # Independent ledger of the declared dq/dt, not a read-back of the
        # helper that advances the model's inventories.
        ps_lag = jnp.exp(sh_synthesis(g, st.lnps_hat.data))[..., None]
        sources = {k: ps_lag*s.dsigma*getattr(v, 'data', v)
                   for k, v in tend.tracers.items()}
        explicit = sh_synthesis(g, tend.lnps_hat.data)
        # CAM6's explicit pressure source must remain absent for this ledger;
        # any future addition must be budgeted, never silently dropped.
        explicit_norm = jnp.max(jnp.abs(explicit))
        valid = ps.budget_calls >= warm
        src = {k: ps.budget_sources[k] + jnp.where(
            valid, dt*jnp.sum(sources[k]*g.grid_area[..., None])/scfg.grav, 0.)
               + jnp.where(explicit_norm == 0., 0., jnp.nan)
               for k in empty}
        energy = ps.budget_energy_source + jnp.where(
            valid, dt*energy_power(st, tend), 0.)
        return tend, Ledger(*new, src, ps.budget_calls+1, energy)

    physics.with_phys_state = entry
    physics._wants_forcing = getattr(base, '_wants_forcing', False)
    physics.init_phys_state = lambda nc, nl: wrap(base.init_phys_state(nc, nl))
    if hasattr(base, 'seed_phys_state'):
        physics.seed_phys_state = lambda st, g, s: wrap(base.seed_phys_state(st, g, s))

    def rad(st, g, s, **kw):
        if kw.get('phys_state') is not None:
            kw['phys_state'] = unwrap(kw['phys_state'])
        return radiation(st, g, s, **kw)

    rad._wants_phys_state_ro = bool(warm)
    seg._physics_fn, seg._rad_fn = physics, rad
    ncol = grid.n_lat*grid.n_lon
    forcing = dict(T_sfc=jnp.full(ncol, 288.), sic=jnp.zeros(ncol),
                   land_frac=jnp.zeros((grid.n_lat, grid.n_lon)),
                   day_of_year=jnp.array(1.), seconds_of_day=jnp.array(0.))

    def run(st):
        return seg._roll(st, 1, forcing, return_phys_state=True, return_rad_tendency=True)

    meta = dict(date_utc=datetime.now(timezone.utc).isoformat(),
                job=os.environ.get('SLURM_JOB_ID'), mode=mode,
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                grid=[grid.n_lat, grid.n_lon, sigma.n_levels], dt=dt,
                jax=jax.__version__, precision='fp64; radiation fp64',
                backend=jax.default_backend(),
                sigma_storage=str(sigma.dsigma.dtype),
                sigma_record_sha256=(hashlib.sha256(sigma_record.read_bytes()).hexdigest()
                                     if sigma_record is not None else None),
                model_sha=subprocess.check_output(
                    ['git', '-C', str(Path(sp.__file__).parent), 'rev-parse', 'HEAD'],
                    text=True).strip(),
                speedy_source_sha256=hashlib.sha256(Path(sp.__file__).read_bytes()).hexdigest())
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_leaves_with_path((params, state, forcing)):
        data = np.asarray(leaf)
        if data.dtype == object:
            raise TypeError('object leaf cannot fingerprint a coupled control')
        digest.update(jax.tree_util.keystr(path).encode())
        digest.update(str((data.shape, data.dtype)).encode())
        digest.update(data.tobytes())
    meta['input_sha256'] = digest.hexdigest()

    def loss(eps):
        st = state._replace(T_hat=state.T_hat.replace(
            data=state.T_hat.data.at[3].add(eps)))
        return jnp.sum(jnp.abs(run(st)[0].curr.div_hat.data)**2)

    eps, h = 0.1, 1e-3
    if mode in ('ad', 'fd'):
        record = dict(meta, eps=eps, h=h)
        if mode == 'ad':
            value = float(jax.jit(jax.grad(loss))(eps))
            assert np.isfinite(value) and value != 0.
            record['ad'] = value
        else:
            forward = jax.jit(loss)
            plus, minus = float(forward(eps+h)), float(forward(eps-h))
            assert np.isfinite([plus, minus]).all()
            record.update(plus=plus, minus=minus, finite_difference=(plus-minus)/(2*h))
        out.write_text(json.dumps(record, indent=2))
        print('CAM6_SPLIT_CONTROL_COMPLETE', json.dumps(record), flush=True)
        return

    final, ps, cached_rad = run(state)

    def mass(st):
        return {k: jnp.sum(w*grid.grid_area[..., None])/scfg.grav for k, w in
                sp.speedy_tracer_mass(st, grid, sigma.dsigma).items()}

    w0, w1 = mass(state), mass(final.curr)
    air0 = sp.speedy_global_mass(state, grid, scfg)*jnp.sum(ops.dhs)
    air1 = sp.speedy_global_mass(final.curr, grid, scfg)*jnp.sum(ops.dhs)
    water0 = sum(w0[k] for k in WATER_MASS_SPECIES)
    water1 = sum(w1[k] for k in WATER_MASS_SPECIES)
    dry_residual = float(((air1-water1)-(air0-water0))/air0)
    vapor_source = ps.budget_sources['q_v']
    reservoir = jnp.sum(final.reservoir['q_v']*grid.grid_area)/scfg.grav
    vapor_residual = float((w1['q_v']+reservoir-w0['q_v']-vapor_source)/w0['q_v'])
    energy0 = sp.speedy_total_energy(state, grid, sigma, scfg)
    energy1 = sp.speedy_total_energy(final.curr, grid, sigma, scfg)
    energy_source = ps.budget_energy_source + dt*energy_power(state, cached_rad)
    energy_residual = energy1-energy0-energy_source
    tracer_budgets = {}
    for key in w0:
        sink = jnp.sum(final.reservoir[key]*grid.grid_area)/scfg.grav
        source = ps.budget_sources[key]
        residual = w1[key]+sink-w0[key]-source
        # No floor: exactly inactive species require exactly zero residual.
        # For active/newly generated species, scale by their own inventory
        # and exchanged source, rather than hiding them under vapor's mass.
        scale = max(abs(float(x)) for x in (w0[key], w1[key], source, sink))
        relative = float(residual)/scale if scale else (0. if float(residual) == 0. else float('inf'))
        tracer_budgets[key] = dict(initial=float(w0[key]), final=float(w1[key]),
            surface_reservoir=float(sink), source=float(source), residual=float(residual),
            relative_residual=relative, scale=scale, roundoff_pass=abs(relative) < 1e-13)
    record = dict(meta, tracer_budgets=tracer_budgets,
                  all_tracer_roundoff_pass=all(v['roundoff_pass'] for v in tracer_budgets.values()),
                  dry_mass_residual_relative=dry_residual,
                  vapor_mass_residual_relative=vapor_residual,
                  vapor_physics_source_kg=float(vapor_source),
                  tracer_substeps_needed=float(final.tracer_substeps_needed),
                  tracer_sink_deficit_Pa=float(final.tracer_sink_deficit),
                  minimum_tracer_inventory={k: float(jnp.min(w)) for k, w in final.w_curr.items()},
                  tracer_units={info.name: info.units for info in
                                make_full_moisture_registry(snow_number=True).tracers},
                  dry_proxy_energy_source_J=float(energy_source),
                  dry_proxy_energy_residual_J=float(energy_residual),
                  dry_proxy_energy_residual_relative=float(energy_residual/energy0),
                  scope='v9 CAM6 factory, T3/L32, fp64, one 1800 s startup; synthetic moist IC')
    print('WB_SPEEDY_REAL_CAM6_BUDGET', json.dumps(record), flush=True)
    out.write_text(json.dumps(record, indent=2))
    assert record['all_tracer_roundoff_pass']
    assert abs(dry_residual) < 1e-13
    assert abs(vapor_residual) < 1e-13
    assert float(vapor_source) != 0
    with pytest.raises(AssertionError):
        assert abs(float((w1['q_v']+reservoir-w0['q_v'])/w0['q_v'])) < 1e-13
    if mode == 'parity':
        compiled = jax.jit(run)(state)
        assert_tree_close((final, ps, cached_rad), compiled)
        record['eager_jit_parity'] = 'PASS'
        out.write_text(json.dumps(record, indent=2))
        print('CAM6_EAGER_JIT_PARITY_PASS', flush=True)
    # Keep the native strict feasibility assertion. Its observed positive
    # extremely small positive deficit is a HOLD, not an excuse to add a tolerance or floor.
    assert final.tracer_sink_deficit == 0.
    assert final.tracer_substeps_needed <= scfg.tracer_substeps


def compare_controls(ad, fd):
    for key in ('probe_sha256', 'input_sha256', 'model_sha', 'speedy_source_sha256', 'grid', 'dt', 'jax', 'precision',
                'backend', 'eps', 'h'):
        if key not in ad or key not in fd or ad[key] != fd[key]:
            raise ValueError(f'AD/FD input or protocol mismatch: {key}')
    a, f = ad['ad'], fd['finite_difference']
    if not np.isfinite([a, f]).all() or a == 0. or f == 0.:
        raise ValueError('AD/FD requires finite nonzero derivatives')
    np.testing.assert_allclose(a, f, rtol=1e-5, atol=0.)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(0.*a, f, rtol=1e-5, atol=0.)
    return dict(ad=a, finite_difference=f, ad_fd_relative_error=abs((a-f)/f),
                ad_fd_status='PASS', input_sha256=ad['input_sha256'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('budget', 'parity', 'ad', 'fd', 'compare'), required=True)
    p.add_argument('--sigma-record', type=Path, help='paired production setup JSON; budget-only geometry check')
    p.add_argument('--ad', type=Path)
    p.add_argument('--fd', type=Path)
    p.add_argument('--budget', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.mode == 'compare':
        record = json.loads(a.budget.read_text())
        if a.ad.is_file() and a.fd.is_file():
            record.update(compare_controls(json.loads(a.ad.read_text()), json.loads(a.fd.read_text())))
        else:
            record['ad_fd_status'] = 'UNMEASURED: missing completed derivative process'
        a.out.write_text(json.dumps(record, indent=2))
        print('CAM6_SPLIT_COMPARISON', json.dumps(record), flush=True)
    else:
        if a.sigma_record is not None and a.mode != 'budget':
            raise ValueError('production geometry check is budget-only; derivative protocol remains fixed')
        run_control(a.mode, a.out, a.sigma_record)


if __name__ == '__main__':
    main()
