"""Paired scheduling-only canopy and land budget gates, in x64."""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land.canopy import solver as canopy_solver
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.canopy.solver import (
    CanopyForcingBundle, canopy_forward, condensate_latent_heat, solve_canopy_closure_diag)
from legoesm.land.soil_grid import make_soil_grid

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason='requires x64')


@pytest.fixture(autouse=True)
def fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    before = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(before)


def _fixture_module(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recorded_canopy_parity_and_gradient():
    fixture = _fixture_module('test_canopy_bare_leaf_nan')
    x = jnp.stack([fixture._COLD] * 5)
    bundle = jax.tree.map(lambda a: jnp.stack([a] * 5), fixture._B)
    cfg = CanopyConfig(max_iters=50)
    compact = cfg._replace(compact_batch_size=2, compact_initial_passes=3)
    old = lambda b: jax.vmap(lambda xx, bb: solve_canopy_closure_diag(xx, bb, cfg))(x, b)
    new = lambda b: solve_canopy_closure_diag(x, b, compact, batched=True)
    for i, (a, b) in enumerate(zip(jax.jit(new)(bundle), jax.jit(old)(bundle), strict=True)):
        if i in (1, 2, 6):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
    # Actual canopy IFT: compare forcing derivatives and a nonzero planted error.
    def temperature(fn, ta):
        return fn(bundle._replace(Ta=ta))[0][:, 4].sum()
    a = jax.grad(lambda ta: temperature(new, ta))(bundle.Ta)
    b = jax.grad(lambda ta: temperature(old, ta))(bundle.Ta)
    assert np.any(np.asarray(b) != 0.)
    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-8)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(a + 1., b, rtol=2e-5, atol=2e-8)


@pytest.mark.parametrize('max_iters', [1, 50])
def test_whole_step_storage_flux_and_budget_parity(monkeypatch, max_iters):
    fixture = _fixture_module('test_canopy_implicit_ground_flux')
    old_cfg = fixture._cfg
    old = fixture._step(monkeypatch, True, max_iters=max_iters)
    def config(*args, **kwargs):
        cfg = old_cfg(*args, **kwargs)
        return cfg._replace(surface_scheme=cfg.surface_scheme._replace(
            compact_batch_size=2, compact_initial_passes=0))
    # Remove the old spy before wrapping the same soil function again.
    monkeypatch.undo()
    monkeypatch.setattr(fixture, '_cfg', config)
    new = fixture._step(monkeypatch, True, max_iters=max_iters)
    for a, b in zip(jax.tree.leaves(new[:6]), jax.tree.leaves(old[:6]), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True)
    cfg = old_cfg(True, max_iters)
    dz = jnp.asarray(make_soil_grid(cfg.soil_grid).dz)
    residuals = []
    for st, after, response, surface, applied, *_ in (old, new):
        energy = surface.Rn_ext - response.shflx - response.lhflx - applied - surface.residual_ext
        np.testing.assert_allclose(energy, 0., rtol=0., atol=1e-9)
        storage = lambda state: constants.rho_water * (
            jnp.sum(dz * state.theta_soil, axis=-1) + state.surface_water)
        exchange = -1800. * (response.surface_mass_flux + after.runoff_surface + after.runoff_subsurface)
        water = storage(after) - storage(st) - exchange
        # Existing Richards solver gate; not advertised as round-off closure.
        np.testing.assert_allclose(water, 0., rtol=0., atol=1e-3)
        residuals.append((energy, water))
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(energy + 1., 0., rtol=0., atol=1e-9)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(water + 1., 0., rtol=0., atol=1e-3)
    # Scheduling must preserve conserved totals to round-off, even where the
    # existing soil scheme has a finite iterative closure residual.
    for a, b in zip(residuals[1], residuals[0], strict=True):
        np.testing.assert_allclose(a, b, rtol=0., atol=1e-9)


def test_config_rejects_conflicting_or_invalid_schedules():
    for kwargs in (dict(compact_batch_size=-1), dict(compact_initial_passes=-1),
                   dict(compact_batch_size=2, solve_group=2), dict(retry_steps=40),
                   dict(compact_batch_size=2, retry_steps=-1)):
        with pytest.raises(ValueError):
            CanopyConfig(**kwargs).validate()


def _stalled():
    """Leaf solves of the CAM6-like deck (land alone, July 1979) that the root solver
    leaves unsolved after 60 iterations, and one it solves (the last)."""
    d = json.loads(Path(__file__).with_name("oracle_fixtures").joinpath(
        "canopy_stalled_solves.json").read_text())
    cfg = CanopyConfig(**d["config"], max_iters=10, compact_batch_size=2, compact_initial_passes=5)
    return cfg, jnp.asarray(d["x0"]), CanopyForcingBundle(**{k: jnp.asarray(v) for k, v in d["bundle"].items()})


def _fluxes(x, bundle, cfg):
    return jax.vmap(lambda a, b: canopy_forward(
        a, b, cfg.LE_module, cfg.stomatal_model, cfg.le_cap_mode, cfg.use_ta_for_photosynthesis,
        cfg.rh_cap_smoothing_width, cfg.zeta_cap_smoothing_width, cfg.most_n_iters,
        cfg.wet_supply_smoothing_width))(x, bundle)


def test_second_attempt_solves_the_stalled_leaves():
    cfg, x0, bundle = _stalled()
    solve = lambda c, b=bundle: jax.jit(
        lambda bb: solve_canopy_closure_diag(x0, bb, c, batched=True))(b)
    first, long = solve(cfg), solve(cfg._replace(max_iters=60))
    for out in (first, long):
        np.testing.assert_array_equal(np.asarray(out[2])[:-1], False)
        assert bool(out[2][-1])
    retry = cfg._replace(retry_steps=40)
    second = solve(retry)
    assert np.all(second[2])
    # The solved one is untouched, bit by bit.
    np.testing.assert_array_equal(second[0][-1], first[0][-1])
    # A root of the same equations, found without the walk too: from a start next to it.
    near = jax.vmap(lambda x, b: solve_canopy_closure_diag(x, b, cfg))(
        second[0] + jnp.array([.01, .01, 0., 0., .01, 0.]), bundle)
    assert np.all(near[2])
    np.testing.assert_allclose(near[0], second[0], rtol=1e-5, atol=1e-4)
    # The canopy air holds no heat: what leaves, ground and the air above exchange adds up.
    # The stalled state misses it by tens of W/m2, which the caller books as sensible heat.
    def gap(x):
        f = _fluxes(x, bundle, cfg)
        return np.asarray(
            f["H_Sun"] + f["H_Sh"] + f["H_Soil"] + condensate_latent_heat(bundle) * f["condensation"]
            - bundle.rhoa * bundle.Cp * (x[:, 4] - bundle.Ta) / f["rah_above"])
    assert np.all(np.abs(gap(second[0])) < 1e-2)
    assert np.max(np.abs(gap(long[0]))) > 10.

    # The derivative is the root's own: against differences of the whole solve.
    def heat(d):
        b = bundle._replace(Ta=bundle.Ta + d)
        x = solve(retry, b)[0]
        return _fluxes(x, b, cfg)["H_Soil"]
    ad = jax.grad(lambda d: heat(d).sum())(jnp.zeros(x0.shape[0]))
    h = 1e-3
    fd = (heat(h) - heat(-h)) / (2. * h)
    assert np.all(np.isfinite(ad)) and np.all(np.asarray(ad) != 0.)
    np.testing.assert_allclose(ad, fd, rtol=1e-2)


def test_the_walk_judges_its_last_step():
    cfg, x0, bundle = _stalled()
    root = solve_canopy_closure_diag(x0, bundle, cfg._replace(retry_steps=40), batched=True)[0]
    warm = jnp.array([0, 1, 4])
    start = root.at[:, warm].add(0.1)
    end = jax.vmap(lambda x, b: canopy_solver._clm5_steps(x, b, cfg._replace(retry_steps=1)))(start, bundle)
    # The one step is the last one: its state is returned where it is the better one.
    left = np.abs(np.asarray(end - root)[:, warm]).max(axis=1)
    assert np.all(left < 0.05), left


def test_second_attempt_keeps_the_land_budgets(monkeypatch):
    fixture = _fixture_module('test_canopy_implicit_ground_flux')
    old_cfg = fixture._cfg
    tried = []
    walk = canopy_solver._clm5_steps
    monkeypatch.setattr(canopy_solver, '_clm5_steps', lambda *a, **k: tried.append(1) or walk(*a, **k))

    def config(*args, **kwargs):
        cfg = old_cfg(*args, **kwargs)
        return cfg._replace(surface_scheme=cfg.surface_scheme._replace(
            compact_batch_size=2, compact_initial_passes=0, retry_steps=40))
    monkeypatch.setattr(fixture, '_cfg', config)
    st, after, response, surface, applied, *_ = fixture._step(monkeypatch, True, max_iters=1)
    assert tried
    energy = surface.Rn_ext - response.shflx - response.lhflx - applied - surface.residual_ext
    np.testing.assert_allclose(energy, 0., rtol=0., atol=1e-9)
