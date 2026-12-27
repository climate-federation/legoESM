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
    """Accumulated latent heat, two central differences, active unsaturated path."""
    import legoesm.land.multilayer_land as ml
    cfg, state, carbon, params = _case()
    state = state._replace(W_canopy=jnp.array([0.0002]))
    forcing = _make_forcing(1, 700.0, 0.8)._replace(has_precipitation=True)
    seen = {}
    original = ml.interception_wetted_fraction

    def record(*args):
        out = original(*args)
        seen['fwet'] = out
        return out

    monkeypatch.setattr(ml, 'interception_wetted_fraction', record)

    def hour(carry, k):
        s, c = carry
        rain = jnp.where(k % 12 == 0, 1e-7, 0.0)
        f = forcing._replace(precip_total=jnp.full((1,), rain))
        sn, response, cn, so = _step(s, c, cfg, params, f)
        return (sn, cn), (response.lhflx[0] * 3600, seen['fwet'][0],
                          rain, so.held[0], so.converged[0])

    advance = jax.jit(hour)

    def trajectory(cfol):
        c0 = carbon._replace(C_fol=jnp.full((1,), cfol))
        carry = state, c0
        tape = []
        # Reuse the existing multi-day coupled-carbon test's cached-step loop.
        # AD retains all 48 calls and state dependencies; this is full BPTT.
        for k in range(48):
            carry, out = advance(carry, jnp.asarray(k))
            tape.append(out)
        le, fw, rain, held, converged = jax.tree.map(lambda *xs: jnp.stack(xs), *tape)
        return jnp.sum(le), (fw, rain, held, converged)

    x = float(carbon.C_fol[0])
    evaluate = trajectory
    value, (fw, rain, held, converged) = evaluate(x)
    assert np.isfinite(value)
    assert not np.any(held)
    assert np.all(converged)
    assert np.any(np.asarray(rain) > 0) and np.any(np.asarray(rain) == 0)
    wet = (np.asarray(rain) > 0) & (np.asarray(fw) > 0)
    assert np.any(wet)
    assert np.all(np.asarray(fw)[wet] < cfg.interception.maximum_leaf_wetted_fraction)
    assert np.any((np.asarray(rain)[1:] == 0) & (np.asarray(fw)[:-1] > 0)
                  & (np.asarray(fw)[1:] < np.asarray(fw)[:-1])), 'canopy must dry down'
    print('48-hour forward: finite, converged, rainy/dry, wet/unsaturated and dry-down checks passed', flush=True)
    ad = jax.grad(lambda c: trajectory(c)[0])(x)
    assert np.isfinite(ad) and ad != 0
    # A separate derivative of the actual full-step wetted-fraction tape
    # distinguishes this repair from the already-working canopy-LAI path.
    # First-hour water is a fixed initial condition: its derivative cannot
    # borrow the already-working canopy -> later water-store feedback.
    path_grad = jax.grad(lambda c: trajectory(c)[1][0][0])(x)
    assert np.isfinite(path_grad) and path_grad != 0, 'interception-gradient must be non-zero'
    for relative_step in (1e-4, 1e-5):
        h = x * relative_step
        fd = (evaluate(x + h)[0] - evaluate(x - h)[0]) / (2 * h)
        assert np.isfinite(fd) and fd != 0
        ratio = float(ad / fd)
        print(f'AD/FD relative_step={relative_step:g}: {ratio:.12g}; interception_grad={path_grad:.12g}', flush=True)
        assert abs(ratio - 1) <= 0.01

    def detached(*args):
        out = jax.lax.stop_gradient(original(*args))
        seen['fwet'] = out
        return out

    monkeypatch.setattr(ml, 'interception_wetted_fraction', detached)
    # A new function identity forces tracing of the ablated wet path.
    advance = jax.jit(lambda carry, k: hour(carry, k))
    # Same forward trajectory; remove only the wet-fraction derivative to
    # measure its contribution on repaired source. Only hour 0 above is the
    # fail-on-revert control: later W_canopy feedback exists on both sources.
    without_wet_ad = jax.grad(lambda c: trajectory(c)[0])(x)
    contribution = ad - without_wet_ad
    print(f'wet-path contribution to accumulated-LE gradient: {contribution:.12g}', flush=True)
    assert np.isfinite(contribution) and contribution != 0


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
