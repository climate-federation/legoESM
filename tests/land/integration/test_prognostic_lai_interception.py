"""Leaf area from the leaf-carbon pool: interception capacity, drip, closure of water
and carbon, the gradient over 48 hours, and exact continuation from a restart file."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.land.canopy.interception import InterceptionConfig
from legoesm.land.carbon import init_carbon_state
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, step_multilayer_land_with_diagnostics,
)
from legoesm.land.soil_grid import make_soil_grid
from tests.land.integration.test_canopy_carbon_coupling import (
    _make_forcing, _canopy_params, _make_canopy_carbon_cfg,
)


@pytest.fixture(autouse=True)
def fp64_policy():
    assert jax.config.x64_enabled, 'run with JAX_ENABLE_X64=1'
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _case():
    cfg = _make_canopy_carbon_cfg()._replace(interception=InterceptionConfig())
    # Allow more iterations; the solver certifies roots with its own residual
    # contract (its legacy tol field is ignored by the current implicit solver).
    cfg = cfg._replace(surface_scheme=cfg.surface_scheme._replace(max_iters=50, tol=1e-8))
    state = init_multilayer_land_state(1, cfg, T_init=290.0, TgC_init=20.0)
    carbon = init_carbon_state((1,), cfg.carbon)
    params = _canopy_params(1)._replace(litter_LAI=jnp.array([3.0]))
    return cfg, state, carbon, params


def _step(state, carbon, cfg, params, forcing):
    return step_multilayer_land_with_diagnostics(
        state, forcing, cfg, 1.0, 3600.0, lat=jnp.zeros(1),
        carbon_state=carbon, doy=180.0, land_params=params)


def _water(state, cfg):
    dz = make_soil_grid(cfg.soil_grid).dz
    return (constants.rho_water * (jnp.sum(state.theta_soil * dz, axis=-1)
                                  + state.surface_water) + state.W_canopy + state.snow_depth)


@pytest.mark.parametrize('quantity,expected', [('water', 0.1), ('throughfall', 0.2)])
def test_lai_drop_capacity_and_explicit_drip(monkeypatch, quantity, expected):
    """0.3 -> 0.1 kg/m2 capacity: exactly 0.2 kg/m2 is explicit drip."""
    import legoesm.land.multilayer_land as ml
    cfg, state, carbon, params = _case()
    state = state._replace(W_canopy=jnp.array([0.3]))
    carbon = carbon._replace(C_fol=jnp.array([cfg.carbon.LCMA]))
    seen = {}
    original = ml.intercept_rain

    def record(*args):
        out = original(*args)
        seen['pai'], seen['water'], seen['throughfall'] = args[2], *out
        return out

    monkeypatch.setattr(ml, 'intercept_rain', record)
    def advance():
        result = _step(state, carbon, cfg, params, _make_forcing(1, 700.0, 0.8))
        # Return spy values through the JIT boundary rather than reading tracers.
        return result, seen

    (new, _, _, so), measured = jax.jit(advance)()
    assert not np.any(so.held)
    assert np.all(so.converged)
    actual = measured[quantity] * (3600 if quantity == 'throughfall' else 1)
    np.testing.assert_allclose(actual, [expected], rtol=0, atol=1e-12)
    assert np.all(new.W_canopy <= 0.1)


@pytest.mark.parametrize('rain', [0.0, 1e-7])
def test_lai_drop_water_and_carbon_closure(rain):
    cfg, state, carbon, params = _case()
    state = state._replace(W_canopy=jnp.array([0.3]))
    carbon = carbon._replace(C_fol=jnp.array([cfg.carbon.LCMA]))
    forcing = _make_forcing(1, 700.0, 0.8)._replace(
        precip_total=jnp.array([rain]), has_precipitation=True)
    new, response, cnew, so = jax.jit(lambda: _step(state, carbon, cfg, params, forcing))()
    assert not np.any(so.held)
    assert np.all(so.converged)
    residual = ((forcing.precip_total - response.surface_mass_flux
                 - response.freshwater_flux) * 3600 - (_water(new, cfg) - _water(state, cfg)))
    assert residual.dtype == jnp.float64
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1e-12)
    # Same closure as test_total_carbon_conservation_machine_precision;
    # subtract individual pools before summing to avoid large-stock cancellation.
    dc = sum(a - b for a, b in zip(cnew, carbon))
    assert np.any(dc != 0), 'carbon exchange must be active'
    carbon_residual = dc + response.co2_flux / ((44.0 / 12.0) * 1e-3) * 3600
    assert carbon_residual.dtype == jnp.float64
    np.testing.assert_allclose(carbon_residual, 0.0, rtol=0, atol=1e-9)


def test_48_hour_latent_heat_gradient_and_interception_path(monkeypatch):
    """d(accumulated latent heat)/d(leaf carbon) over a rainy and a dry stretch against central differences,
    and the share of it that runs through the wetted leaf fraction."""
    import legoesm.land.multilayer_land as ml
    cfg, state, carbon, params = _case()
    state = state._replace(W_canopy=jnp.array([0.0002]))
    forcing = _make_forcing(1, 700.0, 0.8)._replace(has_precipitation=True)
    seen = {}
    original = ml.interception_wetted_fraction

    def record(*args):
        out = original(*args)
        fixed = jax.lax.stop_gradient(out)
        seen['wet'] = fixed + seen['weight'] * (out - fixed)        # weight 0: same value, no derivative
        return seen['wet']

    monkeypatch.setattr(ml, 'interception_wetted_fraction', record)

    def hour(carry, k, weight):
        seen['weight'] = weight
        rain = jnp.where(k % 12 == 0, 1e-7, 0.0)
        state_new, response, carbon_new, so = _step(
            *carry, cfg, params, forcing._replace(precip_total=jnp.full((1,), rain)))
        return ((state_new, carbon_new), response.lhflx[0] * 3600, seen['wet'][0]), (rain, so.held[0], so.converged[0])

    def adjoint(carry, k, weight, sensitivity):
        return jax.vjp(lambda c: hour(c, k, weight)[0], carry)[1](sensitivity)[0]

    # The adjoint of one hour is compiled once and applied 48 times.  Its code is so large that the
    # CPU compiler needs 40 minutes with its usual optimisations, 16 without.
    hour_jit, adjoint_jit = (jax.jit(f, compiler_options={
        'xla_backend_optimization_level': 0, 'xla_llvm_disable_expensive_passes': True}) for f in (hour, adjoint))

    def forward(leaf_carbon):
        start = state, carbon._replace(C_fol=jnp.full((1,), leaf_carbon))
        carries, tape = [jax.tree.map(lambda v: jnp.array(v, v.dtype), start)], []     # no weak types: one compilation
        for k in range(48):
            (carry, *flux), flags = hour_jit(carries[-1], k, 1.0)
            carries.append(carry)
            tape.append((*flux, *flags))
        return carries, [np.array(v) for v in zip(*tape)]

    def slope(carries, weight, heat, wet):
        """Derivative of heat * (sum of latent heat) + wet * (wetted fraction of the first hour)."""
        back = jax.tree.map(jnp.zeros_like, carries[-1])
        for k in reversed(range(48)):
            back = adjoint_jit(carries[k], k, weight, (back, heat, wet if k == 0 else 0.0))
        return float(back[1].C_fol[0])

    x = float(carbon.C_fol[0])
    carries, (heat, wet, rain, held, converged) = forward(x)
    assert np.isfinite(heat).all() and converged.all() and not held.any()
    rainy = (rain > 0) & (wet > 0)
    assert rainy.any() and (wet[rainy] < cfg.interception.maximum_leaf_wetted_fraction).all()
    assert np.any((rain[1:] == 0) & (wet[:-1] > 0) & (wet[1:] < wet[:-1])), 'canopy must dry down'
    full = slope(carries, 1.0, 1.0, 0.0)
    assert np.isfinite(full) and full != 0
    for relative_step in (1e-4, 1e-5):
        h = x * relative_step
        difference = (forward(x + h)[1][0].sum() - forward(x - h)[1][0].sum()) / (2 * h)
        assert abs(full / difference - 1) <= 0.01
    # The canopy water of the first hour is a fixed start value: this derivative cannot come from
    # the later canopy -> water-store feedback and is zero without the live leaf area.
    first_hour = slope(carries, 1.0, 0.0, 1.0)
    assert np.isfinite(first_hour) and first_hour != 0, 'interception gradient must be non-zero'
    without_wet = slope(carries, 0.0, 1.0, 0.0)
    assert np.isfinite(without_wet) and without_wet != full


@pytest.mark.parametrize('enabled', [False, True])
def test_prognostic_lai_keeps_prescribed_litter(enabled):
    """Absent structural litter LAI equals explicit prescribed LAI, bit for bit.

    False guards the unchanged prescribed path; True fails on litter reversion.
    """
    cfg, state, carbon, params = _case()
    assert np.all(np.asarray(carbon.C_fol / cfg.carbon.LCMA) != np.asarray(params.LAI))
    cfg = cfg._replace(surface_scheme=cfg.surface_scheme._replace(use_prognostic_lai=enabled))
    forcing = _make_forcing(1, 700.0, 0.8)
    advance = jax.jit(lambda p: _step(state, carbon, cfg, p, forcing))
    explicit = advance(params)
    implicit = advance(params._replace(litter_LAI=None))
    assert np.all(explicit[3].converged) and np.all(implicit[3].converged)
    for a, b in zip(jax.tree.leaves(explicit), jax.tree.leaves(implicit)):
        np.testing.assert_array_equal(a, b)


def test_a_stopped_and_continued_run_equals_the_uninterrupted_one(tmp_path):
    """Three hours, a restart file, three more hours: every field bit for bit, with a column whose
    canopy solve has converged and one whose warm start is still empty (NaN)."""
    from legoesm.land.restart import load_land_restart, merge_land_restart_into_template, save_land_restart
    cfg = _case()[0]
    params = _canopy_params(2)._replace(litter_LAI=jnp.full(2, 3.0))
    fresh = init_multilayer_land_state(2, cfg, T_init=290.0, TgC_init=20.0)
    advance = jax.jit(lambda s, c, sun: step_multilayer_land_with_diagnostics(
        s, _make_forcing(2, sun, 0.8)._replace(has_precipitation=True, precip_total=jnp.full(2, 1e-5)),
        cfg, 1.0, 3600.0, lat=jnp.zeros(2), carbon_state=c, doy=180.0, land_params=params))

    def three_hours(state, carbon):
        for sun in (300.0, 500.0, 700.0):
            state, _, carbon, _ = advance(state, carbon, sun)
        return state, carbon

    middle, carbon = three_hours(fresh, init_carbon_state((2,), cfg.carbon))
    assert np.isfinite(np.asarray(middle.canopy_x)).all()
    middle = middle._replace(canopy_x=middle.canopy_x.at[1].set(jnp.nan))
    save_land_restart(tmp_path / 'r.npz', middle, land_mode='multilayer', t_end_s=10800.0,
                      n_steps_completed=3, carbon_state=carbon)
    loaded, meta = load_land_restart(tmp_path / 'r.npz', expected_land_mode='multilayer', expected_ncol=2)
    continued = three_hours(merge_land_restart_into_template(loaded, fresh), meta['carbon_state'])
    unbroken = three_hours(middle, carbon)
    for a, b in zip(jax.tree.leaves(continued), jax.tree.leaves(unbroken), strict=True):
        np.testing.assert_array_equal(a, b)
    cold = three_hours(middle._replace(canopy_x=jnp.full_like(middle.canopy_x, jnp.nan)), carbon)
    assert any(np.any(np.asarray(a) != np.asarray(b)) for a, b in
               zip(jax.tree.leaves(cold[0]._replace(canopy_x=None)), jax.tree.leaves(unbroken[0]._replace(canopy_x=None))))
