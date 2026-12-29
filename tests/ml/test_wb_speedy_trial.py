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
    cfg = sp.SpeedyDycoreConfig(rob=0.06, wil=1.0, tref_surface=300.0,
                                tref_sigma_floor=1.0)   # deck v11_speedy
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
        lag = state if i == 0 else history.curr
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


def network_roll(case, state, n, scale=1.0, seconds=0.0, **kw):
    """The column network's path: one stateless tendency per step, read with the
    forcing's clock; heats and moistens, more so later in the day."""
    grid, sigma, cfg, ops, first, _, _ = case
    zero = jax.tree.map(jnp.zeros_like, first)
    ones = jnp.ones_like(first.tracers["q_v"])

    def network(st, g, s, forcing=None):
        rate = scale * (1.0 + forcing["seconds_of_day"] / 86400.0)
        return zero._replace(
            T_hat=zero.T_hat.replace(data=1e-6 * rate * st.T_hat.data),
            tracers={"q_v": 1e-10 * rate * ones})

    forcing = dict(T_sfc=jnp.full(grid.n_lat * grid.n_lon, 300.0),
                   sic=jnp.zeros(grid.n_lat * grid.n_lon),
                   day_of_year=jnp.array(80.0), seconds_of_day=jnp.array(3600.0))
    return spectral_rollout(
        state, network, grid, sigma, SpectralPEConfig(), 1800., n,
        forcing_base=forcing, sim_time_offset_seconds=seconds, dycore="speedy",
        speedy_context=(ops, cfg), **kw)


def test_stateless_network_goes_on_from_a_handed_on_carry(case):
    state = case[4]
    whole = network_roll(case, state, 3)
    mid = network_roll(case, state, 1)
    assert_tree_close(whole, network_roll(case, mid, 2, seconds=1800.0))
    for wrong in (network_roll(case, mid, 2),                       # clock restarted
                  network_roll(case, mid.curr, 2, seconds=1800.0)):    # leapfrog restarted
        with pytest.raises(AssertionError):
            assert_tree_close(whole, wrong)
    with pytest.raises(ValueError, match="split radiation, or a stateless"):
        spectral_rollout(state, lambda st, g, s: st, case[0], case[1],
                         SpectralPEConfig(), 1800., 1, rad_physics_fn=case[6],
                         dycore="speedy", speedy_context=(case[3], case[2]))


def test_stateless_network_water_and_dry_air_close(case):
    grid, sigma, cfg, _, state, _, _ = case

    def inventories(st):
        water = {k: jnp.sum(w * grid.grid_area[..., None]) / cfg.grav
                 for k, w in sp.speedy_tracer_mass(st, grid, sigma.dsigma).items()}
        return sp.speedy_global_mass(st, grid, cfg) * jnp.sum(sigma.dsigma), water

    (m0, w0), history, source = inventories(state), state, 0.0
    for i in range(3):
        level = history if i == 0 else history.curr
        source += 1800. * inventories(level)[0] * 1e-10 * (
            1.0 + (3600. + 1800. * i) / 86400.)
        history = network_roll(case, history, 1, seconds=1800. * i)
    m1, w1 = inventories(history.curr)
    out = {k: jnp.sum(r * grid.grid_area) / cfg.grav
           for k, r in history.reservoir.items()}
    assert abs(float((w1["q_v"] + out["q_v"] - w0["q_v"] - source) / w0["q_v"])) < 1e-13
    assert float(source / w0["q_v"]) > 1e-9      # the budget has a source to lose
    assert abs(float((w1["passive"] + out["passive"] - w0["passive"])
                     / w0["passive"])) < 1e-13
    assert abs(float(((m1 - w1["q_v"]) - (m0 - w0["q_v"])) / m0)) < 1e-13


def test_stateless_network_cannot_take_more_water_than_there_is(case):
    """A network that asks the lowest layer for twice its vapour: the rest of
    the column pays, no cell goes negative and no water appears."""
    grid, sigma, cfg, ops, state, _, _ = case
    zero = jax.tree.map(jnp.zeros_like, state)

    def network(st, g, s):
        q = st.tracers["q_v"]
        return zero._replace(tracers={
            "q_v": jnp.zeros_like(q).at[..., -1].set(-2.0 * q[..., -1] / 1800.)})

    raw = sp.speedy_startup(state, grid, sigma, ops, cfg, 1800.,
                            physics_tend=network(state, grid, sigma))
    assert float(raw.tracer_sink_deficit) > 0.0       # the solver would refuse it
    out = spectral_rollout(state, network, grid, sigma, SpectralPEConfig(), 1800.,
                           1, dycore="speedy", speedy_context=(ops, cfg))
    assert float(out.tracer_sink_deficit) <= 0.0
    assert min(float(jnp.min(w)) for w in out.w_curr.values()) >= 0.0

    def total(w):
        return float(jnp.sum(w * grid.grid_area[..., None]))
    w0 = sp.speedy_tracer_mass(state, grid, sigma.dsigma)["q_v"]
    left = float(jnp.sum(out.reservoir["q_v"] * grid.grid_area))
    asked = 2.0 * total(w0[..., -1:])
    assert abs(total(out.w_curr["q_v"]) + left - total(w0) + asked) < 1e-12 * total(w0)


def test_stateless_network_gradient(case):
    def loss(scale, **kw):
        out = network_roll(case, case[4], 3, scale=scale, **kw)
        return jnp.sum(jnp.abs(out.curr.div_hat.data) ** 2) * 1e12

    ad = jax.jit(jax.grad(loss))(1.0)
    h = 1e-3
    assert np.isfinite(ad) and ad != 0
    np.testing.assert_allclose(ad, (loss(1.0 + h) - loss(1.0 - h)) / (2 * h), rtol=1e-5)
    last = jax.jit(jax.grad(lambda x: loss(x, adjoint_steps=1)))(1.0)
    assert np.isfinite(last) and abs(last / ad - 1.0) > 1e-3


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
