"""The MPAS NH all-field sponge, a slow tendency of the explicit RK stages,
refuses a rate * dt that they amplify (#3033); the default w-only sponge, applied
once after the step, decays at any rate * dt."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh
from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
    dcmip25_tc1_init_mpas,
)


@pytest.fixture(scope="module")
def case():
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(2)
    state, hc, tm, base = dcmip25_tc1_init_mpas(
        mesh, n_levels=8,
        params={"mountain_height": 2000.0, "mountain_halfwidth": 2000.0e3})

    def model(**cfg):
        return nh.MPASCompressibleEulerModel(
            mesh, hc, tm, nh.MPASCompressibleEulerConfig(
                **{"sponge_w_only": False, **cfg}), base_state=base)
    return model, state


def _rk_factor(x, stages):
    return 1 - x + x**2 / 2 - x**3 / 6 + (x**4 / 48 if stages == 4 else 0.0)


@pytest.mark.parametrize("integrator,stages,unstable", [
    ("ssp_rk3", 3, 2.52), ("ws_rk3", 3, 2.52), ("ssp_rk34", 4, 5.16),
    ("SSP34", 4, 5.16), ("rk34", 4, 5.16)])
def test_limit_is_the_integrators_stability_limit(integrator, stages, unstable):
    x = np.linspace(1e-3, nh._sponge_rate_dt_max(integrator), 2000)
    assert np.all(np.abs(_rk_factor(x, stages)) < 1.0)
    assert abs(_rk_factor(unstable, stages)) > 1.0


@pytest.mark.parametrize("integrator,stages,damped,grown", [
    ("ssp_rk3", 3, 2.4, 2.6), ("ws_rk3", 3, 2.4, 2.6), ("ssp_rk34", 4, 5.0, 5.3)])
def test_real_step_follows_the_stability_polynomial(
        case, monkeypatch, integrator, stages, damped, grown):
    """Wind on the top level after one 1 s step, over the same step without
    sponge: the RK polynomial on both sides of the limit, so the sponge acts in
    every stage and the limit is the step's own."""
    model, state = case
    kw = dict(outer_integrator=integrator, energy_fixer=False)
    unit = model(sponge_coeff=1.0, **kw)._sponge_rate_max
    free = np.asarray(model(sponge_coeff=0.0, **kw).step(state, 1.0).u.data)
    top = np.argmax(np.asarray(model().height_coord.z_full))
    fast = np.abs(free[:, top]) > 0.5 * np.abs(free[:, top]).max()
    monkeypatch.setattr(nh, "_sponge_rate_dt_max", lambda _: np.inf)

    def factor(x):
        u = np.asarray(model(sponge_coeff=x / unit, **kw).step(state, 1.0).u.data)
        return float(np.median(u[fast, top] / free[fast, top]))
    expected = [_rk_factor(x, stages) for x in (damped, grown)]
    assert abs(expected[0]) < 1.0 < abs(expected[1])
    np.testing.assert_allclose([factor(damped), factor(grown)], expected, atol=0.02)


def test_four_stage_step_accepts_what_three_stages_refuse(case):
    model, state = case
    rate = model()._sponge_rate_max
    dt = 3.0 / rate
    with pytest.raises(ValueError, match="amplify the wind"):
        model().step(state, dt)
    m = model(outer_integrator="ssp_rk34", sponge_coeff=3.0)
    m.step(state, 3.0 / m._sponge_rate_max)
    with pytest.raises(ValueError, match="amplify the wind"):
        m.step(state, 5.2 / m._sponge_rate_max)


def test_step_refuses_only_an_amplifying_sponge(case):
    model, state = case
    rate = model()._sponge_rate_max
    assert 0.0 < rate <= 0.05
    dt = 1.001 * nh._SPONGE_RATE_DT_MAX / rate
    with pytest.raises(ValueError, match="amplify the wind"):
        model().step(state, dt)
    model(sponge_coeff=0.049).step(state, dt)
    model(sponge_coeff=0.0).step(state, dt)


def test_refusal_reaches_a_concrete_dt_inside_an_outer_jit(case):
    model, state = case
    m = model(sponge_coeff=1.0)
    with pytest.raises(ValueError, match="amplify the wind"):
        jax.jit(lambda s: m.step(s, 60.0))(state)
    # A traced dt has no value to check.
    jax.eval_shape(lambda s, dt: m.step(s, dt), state, jnp.asarray(60.0))


def test_w_only_sponge_decays_at_any_rate(case):
    """The default sponge at 40 times the explicit limit: accepted, and the
    top interface loses its vertical wind instead of amplifying it."""
    model, state = case
    kw = dict(sponge_w_only=True, energy_fixer=False)
    assert nh.MPASCompressibleEulerConfig().sponge_w_only is True
    free, damped = (np.asarray(model(sponge_coeff=c, **kw).step(state, 1.0).w.data)
                    for c in (0.0, 100.0))
    rate = np.asarray(nh.sponge_profile(
        model().height_coord.z_half, model().height_coord.H, 10000.0, 100.0))
    k = np.argmax(np.abs(free).max(axis=0) * (rate > 0.0))
    assert rate[k] > nh._SPONGE_RATE_DT_MAX and np.abs(free[:, k]).max() > 0.0
    np.testing.assert_allclose(damped, free * np.exp(-rate), rtol=1e-12, atol=1e-15)
