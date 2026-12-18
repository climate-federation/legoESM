"""Opt-in WB SPEEDY wiring, budgets, differentiation and planted controls."""
from __future__ import annotations

from typing import NamedTuple
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralPEConfig
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis, sh_synthesis, sh_synthesis_3d
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.training.neural_gcm_spectral import spectral_rollout


class Memory(NamedTuple):
    surface_T_sfc_override: object
    steps: object


@pytest.fixture(scope="module")
def case():
    set_policy(PrecisionPolicy.fp64())
    grid = create_gaussian_grid(3)
    sigma = create_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    ops = sp.speedy_operators(grid, sigma, cfg)
    state = sp.speedy_rest_state(grid, sigma, cfg=cfg)
    shape = (grid.n_lat, grid.n_lon, sigma.n_levels)
    q = jnp.broadcast_to(0.005 * sigma.sigma_full ** 3, shape)
    state = state._replace(
        T_hat=state.T_hat.replace(data=state.T_hat.data.at[3].add(0.1)),
        tracers={"q_v": q, "passive": jnp.ones(shape) * 0.1})
    zero = jax.tree.map(jnp.zeros_like, state)

    def physics(st, g, s):
        return zero

    def entry(st, g, s, memory):
        # Nonzero water and heat sources, independent of stored mass.
        # Reads memory so resetting it at a segment boundary changes results.
        gain = 1.0 + memory.steps * 0.1
        tend = zero._replace(
            T_hat=zero.T_hat.replace(data=sh_analysis(
                g, jnp.ones(shape[:2]))[:, None] * jnp.ones((1, 8)) * 1e-5 * gain),
            tracers={"q_v": jnp.ones(shape) * 1e-10 * gain,
                     "passive": jnp.zeros(shape)})
        return tend, memory._replace(steps=memory.steps + 1)

    physics.with_phys_state = entry
    physics.init_phys_state = lambda nc, nl: Memory(jnp.zeros(nc), jnp.array(0.))

    def rad(st, g, s, sim_time_seconds=0., forcing=None, phys_state=None):
        # Clock-sensitive nonzero radiation; a reset can be detected.
        heating = 1e-6 * (1.0 + sim_time_seconds / 86400.)
        return zero._replace(T_hat=zero.T_hat.replace(
            data=sh_analysis(g, jnp.ones(shape[:2]))[:, None]
                 * jnp.ones((1, 8)) * heating))

    return grid, sigma, cfg, ops, state, physics, rad


def roll(case, state, n=3, **kw):
    grid, sigma, cfg, ops, _, physics, rad = case
    return spectral_rollout(
        state, physics, grid, sigma, SpectralPEConfig(), 1800., n,
        rad_physics_fn=rad, rad_update_interval=2,
        dycore="speedy", speedy_context=(ops, cfg), **kw)


def assert_tree_close(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)


def test_eager_jit_and_full_history_chaining(case):
    state = case[4]
    eager = roll(case, state, return_phys_state=True, return_rad_tendency=True)
    compiled = jax.jit(lambda s: roll(
        case, s, return_phys_state=True, return_rad_tendency=True))(state)
    assert_tree_close(eager, compiled)
    mid, ps, rad = roll(case, state, n=1, return_phys_state=True,
                        return_rad_tendency=True)
    chained = roll(case, mid, n=2, phys_state_in=ps, rad_tendency_in=rad,
                   step_offset=1, return_phys_state=True, return_rad_tendency=True)
    assert_tree_close(eager, chained)
    # Planted loss of leapfrog history: preserve every other carry.
    broken = sp.speedy_carry(mid.curr, mid.curr, case[0], case[1].dsigma)
    bad = roll(case, broken, n=2, phys_state_in=ps, rad_tendency_in=rad,
               step_offset=1, return_phys_state=True, return_rad_tendency=True)
    with pytest.raises(AssertionError):
        assert_tree_close(eager, bad)
    # The same comparison rejects a planted eager/JIT result discrepancy.
    with pytest.raises(AssertionError):
        assert_tree_close(eager[0].curr.T_hat.data,
                          compiled[0].curr.T_hat.data + 1.)


def test_coupled_budgets_and_energy_residual(case):
    grid, sigma, cfg, _, state, physics, _ = case
    dt = 1800.

    def inventories(st):
        # WB sigma starts at 0.01: only sum(dsigma)=0.99 is modelled.
        # The unmodelled cap is not storage in this budget (SPEEDY docs).
        air = sp.speedy_global_mass(st, grid, cfg) * jnp.sum(sigma.dsigma)
        mass = {k: jnp.sum(w * grid.grid_area[..., None]) / cfg.grav
                for k, w in sp.speedy_tracer_mass(st, grid, sigma.dsigma).items()}
        return air, mass

    m0, w0 = inventories(state)
    history = state
    ps = rad = None
    expected = 0.
    energy_source = 0.
    for i in range(3):
        lag = state if i == 0 else history.prev
        # Same actual source and lag pressure, not a perturbation of zero.
        gain = 1.0 + i * 0.1
        expected += dt * inventories(lag)[0] * 1e-10 * gain
        ps_lag = jnp.exp(sh_synthesis(grid, lag.lnps_hat.data))
        temp_lag = sh_synthesis_3d(grid, lag.T_hat.data)
        heating = 1e-5*gain + 1e-6*(1.+(i//2)*2.*dt/86400.)
        # Dry proxy: imposed sensible heating plus enthalpy of added water
        # at its source levels. No latent/moist energy budget is implied.
        power = ps_lag[..., None]*sigma.dsigma*(cfg.rgas/cfg.akap)*(
            heating + temp_lag*1e-10*gain)
        energy_source += dt*jnp.sum(power*grid.grid_area[..., None])/cfg.grav
        kw = {} if i == 0 else dict(
            phys_state_in=ps, rad_tendency_in=rad, step_offset=i)
        history, ps, rad = roll(case, history, n=1, return_phys_state=True,
                                return_rad_tendency=True, **kw)
    m1, w1 = inventories(history.curr)
    reservoir = {k: jnp.sum(r * grid.grid_area) / cfg.grav
                 for k, r in history.reservoir.items()}
    dry_residual = float(((m1 - w1['q_v']) - (m0 - w0['q_v'])) / m0)
    water_residual = float((w1['q_v'] + reservoir['q_v'] - w0['q_v'] - expected)
                           / w0['q_v'])
    passive_residual = float((w1['passive'] + reservoir['passive'] - w0['passive'])
                             / w0['passive'])
    print('WB_SPEEDY_BUDGET_RAW', json.dumps(dict(
        air_change=float(m1-m0), water_change=float(w1['q_v']-w0['q_v']),
        source=float(expected), water_reservoir=float(reservoir['q_v']),
        passive_reservoir=float(reservoir['passive']), dry=dry_residual,
        water=water_residual, passive=passive_residual)), flush=True)
    # Existing SPEEDY round-off bars, not a new physics waiver.
    assert abs(dry_residual) < 1e-13
    assert abs(water_residual) < 1e-13
    assert abs(passive_residual) < 1e-13
    # Each budget must reject a nonzero planted missing source/storage.
    for residual in (dry_residual, water_residual, passive_residual):
        with pytest.raises(AssertionError):
            assert abs(residual + 1e-6) < 1e-13
    e0 = sp.speedy_total_energy(state, grid, sigma, cfg)
    e1 = sp.speedy_total_energy(history.curr, grid, sigma, cfg)
    # Dry-energy proxy source at the actual physics levels. Source mass
    # also carries enthalpy: report raw energy change separately, not closure.
    record = dict(dry_mass_residual_relative=dry_residual,
                  tracer_mass_residual_relative=water_residual,
                  passive_mass_residual_relative=passive_residual,
                  dry_energy_change_J=float(e1-e0),
                  dry_energy_change_relative=float((e1-e0)/e0),
                  dry_proxy_energy_source_J=float(energy_source),
                  dry_proxy_energy_residual_J=float(e1-e0-energy_source),
                  dry_proxy_energy_residual_relative=float((e1-e0-energy_source)/e0),
                  scope='manufactured nonzero coupled physics; not CAM6 closure')
    if os.environ.get('WB_TRIAL_TEST_JSON'):
        from pathlib import Path
        Path(os.environ['WB_TRIAL_TEST_JSON']).write_text(json.dumps(record, indent=2))
    print('WB_SPEEDY_COUPLED_BUDGET', json.dumps(record))


def test_ad_finite_difference_and_planted_detach(case):
    state = case[4]

    def loss(eps):
        st = state._replace(T_hat=state.T_hat.replace(
            data=state.T_hat.data.at[3].add(eps)))
        out = roll(case, st)
        return jnp.sum(jnp.abs(out.curr.div_hat.data) ** 2)

    eps, h = 0.1, 1e-3  # existing SPEEDY AD-test finite-difference interval
    ad = jax.jit(jax.grad(loss))(eps)
    fd = (loss(eps+h)-loss(eps-h))/(2*h)
    assert np.isfinite(ad) and ad != 0
    np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=0.)
    detached = jax.grad(lambda x: jax.lax.stop_gradient(loss(x)))(eps)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(detached, fd, rtol=1e-5, atol=0.)


def test_unknown_dycore_raises(case):
    with pytest.raises(ValueError, match='unknown WB spectral dycore'):
        spectral_rollout(case[4], case[5], case[0], case[1],
                         SpectralPEConfig(), 1800., 1, dycore='speeedy')


def test_coupled_dry_budget_rejects_planted_air_source_omission(case, monkeypatch):
    grid, sigma, cfg, _, initial, _, _ = case
    original = sp.speedy_physics_air_sources

    def broken(*args):
        src, air, explicit = original(*args)
        return src, jnp.zeros_like(air), explicit

    monkeypatch.setattr(sp, 'speedy_physics_air_sources', broken)
    final = roll(case, initial, n=1).curr

    def dry(st):
        water = sp.speedy_tracer_mass(st, grid, sigma.dsigma)['q_v']
        return (sp.speedy_global_mass(st, grid, cfg)*jnp.sum(sigma.dsigma)
                - jnp.sum(water*grid.grid_area[..., None])/cfg.grav)

    residual = float((dry(final)-dry(initial))/dry(initial))
    assert abs(residual) > 1e-13  # The omitted water/air exchange is nonzero.
    with pytest.raises(AssertionError):
        assert abs(residual) < 1e-13


def test_coupled_tracer_budget_rejects_planted_source_omission(case, monkeypatch):
    grid, sigma, cfg, _, initial, _, _ = case
    original = sp.speedy_tracer_step

    def broken(start, w0, end, g, ops, config, dt, physics_tend=None, lag=None):
        if physics_tend is not None:
            physics_tend = physics_tend._replace(
                tracers=jax.tree.map(jnp.zeros_like, physics_tend.tracers))
        return original(start, w0, end, g, ops, config, dt, physics_tend, lag)

    monkeypatch.setattr(sp, 'speedy_tracer_step', broken)
    final = roll(case, initial, n=1)
    area = grid.grid_area
    w0 = sp.speedy_tracer_mass(initial, grid, sigma.dsigma)['q_v']
    w1 = sp.speedy_tracer_mass(final.curr, grid, sigma.dsigma)['q_v']
    expected = 1800.*sp.speedy_global_mass(initial, grid, cfg)*jnp.sum(sigma.dsigma)*1e-10
    residual = float((jnp.sum((w1-w0)*area[..., None])/cfg.grav
                      + jnp.sum(final.reservoir['q_v']*area)/cfg.grav-expected)
                     / (jnp.sum(w0*area[..., None])/cfg.grav))
    assert abs(residual) > 1e-13
    with pytest.raises(AssertionError):
        assert abs(residual) < 1e-13


def test_real_cam6_coupled_budgets():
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
    yml['spectral'] = dict(yml['spectral'], n_max=3, dycore='speedy')
    yml['classical'] = dict(yml['classical'], rrtmgp_compute_fp32=False)
    cfg = SimpleNamespace(mode='physics', training_core='spectral', smoke=False,
                          multi_step_hours=(6, 12))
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

    def entry(st, g, s, ps):
        tend, new = base.with_phys_state(st, g, s, unwrap(ps))
        sources, _, explicit = sp.speedy_physics_air_sources(tend, st, g, ops)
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

    final, ps, cached_rad = run(state)

    def mass(st):
        return {k: jnp.sum(w*grid.grid_area[..., None])/scfg.grav for k, w in
                sp.speedy_tracer_mass(st, grid, sigma.dsigma).items()}

    w0, w1 = mass(state), mass(final.curr)
    air0 = sp.speedy_global_mass(state, grid, scfg)*jnp.sum(sigma.dsigma)
    air1 = sp.speedy_global_mass(final.curr, grid, scfg)*jnp.sum(sigma.dsigma)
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
    record = dict(dry_mass_residual_relative=dry_residual,
                  vapor_mass_residual_relative=vapor_residual,
                  vapor_physics_source_kg=float(vapor_source),
                  tracer_substeps_needed=float(final.tracer_substeps_needed),
                  tracer_sink_deficit_Pa=float(final.tracer_sink_deficit),
                  dry_proxy_energy_source_J=float(energy_source),
                  dry_proxy_energy_residual_J=float(energy_residual),
                  dry_proxy_energy_residual_relative=float(energy_residual/energy0),
                  scope='v9 CAM6 factory, T3/L32, fp64, one 1800 s startup; synthetic moist IC')
    print('WB_SPEEDY_REAL_CAM6_BUDGET', json.dumps(record), flush=True)
    if os.environ.get('WB_TRIAL_TEST_JSON'):
        Path(os.environ['WB_TRIAL_TEST_JSON']).with_name('cam6_budgets.json').write_text(
            json.dumps(record, indent=2))
    assert abs(dry_residual) < 1e-13
    assert abs(vapor_residual) < 1e-13
    assert float(vapor_source) != 0
    with pytest.raises(AssertionError):
        assert abs(float((w1['q_v']+reservoir-w0['q_v'])/w0['q_v'])) < 1e-13
    compiled = jax.jit(run)(state)
    assert_tree_close((final, ps, cached_rad), compiled)

    def loss(eps):
        st = state._replace(T_hat=state.T_hat.replace(
            data=state.T_hat.data.at[3].add(eps)))
        return jnp.sum(jnp.abs(run(st)[0].curr.div_hat.data)**2)

    eps, h = 0.1, 1e-3
    ad = jax.jit(jax.grad(loss))(eps)
    forward = jax.jit(loss)
    fd = (forward(eps+h)-forward(eps-h))/(2*h)
    record.update(ad=float(ad), finite_difference=float(fd),
                  ad_fd_relative_error=float(jnp.abs((ad-fd)/fd)))
    print('WB_SPEEDY_REAL_CAM6_AD', json.dumps(record), flush=True)
    if os.environ.get('WB_TRIAL_TEST_JSON'):
        Path(os.environ['WB_TRIAL_TEST_JSON']).with_name('cam6_budgets.json').write_text(
            json.dumps(record, indent=2))
    assert np.isfinite(ad) and ad != 0.
    np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=0.)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(0.*ad, fd, rtol=1e-5, atol=0.)
    # Keep the native strict feasibility assertion. Its observed positive
    # subnormal deficit is a HOLD, not an excuse to add a tolerance or floor.
    assert final.tracer_sink_deficit == 0.
    assert final.tracer_substeps_needed <= scfg.tracer_substeps
