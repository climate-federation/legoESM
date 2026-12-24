"""The MPAS NH explicit sponge refuses a rate * dt that RK3 amplifies (#3033)."""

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
            mesh, hc, tm, nh.MPASCompressibleEulerConfig(**cfg), base_state=base)
    return model, state


def test_limit_is_the_rk3_stability_limit():
    def growth(x):
        return abs(1 - x + x**2 / 2 - x**3 / 6)
    assert growth(nh._SPONGE_RATE_DT_MAX) < 1.0 < growth(2.52)


@pytest.mark.parametrize("integrator,below,above", [
    
    ("ssp_rk3", -0.824, -1.149), ("ws_rk3", -0.824, -1.149), ("ssp_rk34", None, None)])
def test_real_step_damps_below_the_limit(case, monkeypatch, integrator, below, above):
    """Wind on the top level after one 1 s step, over the same step without
    sponge: the RK polynomial at rate * dt = 2.4 (damped) and 2.6 (RK3: grown),
    so the sponge acts in every stage and the limit is the step's own."""
    model, state = case
    kw = dict(outer_integrator=integrator, energy_fixer=False)
    unit = model(sponge_coeff=1.0, **kw)._sponge_rate_max
    free = np.asarray(model(sponge_coeff=0.0, **kw).step(state, 1.0).u.data)
    top = np.argmax(np.asarray(model().height_coord.z_full))
    fast = np.abs(free[:, top]) > 0.5 * np.abs(free[:, top]).max()
    monkeypatch.setattr(nh, "_SPONGE_RATE_DT_MAX", np.inf)

    def factor(x):
        u = np.asarray(model(sponge_coeff=x / unit, **kw).step(state, 1.0).u.data)
        return float(np.median(u[fast, top] / free[fast, top]))
    if below is not None:
        np.testing.assert_allclose([factor(2.4), factor(2.6)], [below, above], atol=0.01)
    else:
        assert abs(factor(2.5)) < 1.0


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
