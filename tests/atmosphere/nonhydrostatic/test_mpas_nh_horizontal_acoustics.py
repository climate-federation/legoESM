"""MPAS NH core: horizontal sound-wave terms live in the acoustic loop.

With the horizontal pressure force and mass divergence held fixed over each
RK stage the core amplified noise in a resting atmosphere and our mountain gap case
blew up.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
    MPASCompressibleEulerConfig, MPASCompressibleEulerModel,
    mpas_acoustic_substeps)
from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import legoesm_tc2_init_mpas
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.timestepping.split_explicit import SplitExplicitConfig


def _tc2a(level, n_levels, cfg=None, **params):
    state, hc, tm, mesh, base = legoesm_tc2_init_mpas(
        create_voronoi_mesh(level), n_levels=n_levels, subcase="a", params=params)
    cfg = {"n_acoustic_substeps": 24, "fix_mass": False, "sponge_coeff": 0.0,
           # test the scheme, not the returns of energy and momentum
           "conserve_energy": False, "energy_fixer": False,
           "conserve_momentum": False,
           **(cfg or {})}
    # The init's wind is float32 (mesh precision); test in fp64.
    state = state._replace(u=state.u.replace(data=state.u.data.astype(jnp.float64)))
    return (MPASCompressibleEulerModel(mesh, hc, tm, MPASCompressibleEulerConfig(**cfg),
                                       base_state=base), state)


def test_resting_atmosphere_does_not_amplify_noise():
    """1 mm/s noise, no damping, no mountain, 11 km cells, 6 s step, 10 min."""
    model, state = _tc2a(3, 40, u0=0.0, chain_h0=0.0, small_earth_factor=80.0)
    noise = 1e-3 * np.random.default_rng(0).standard_normal(state.u.data.shape)
    state = state._replace(u=state.u.replace(data=jnp.asarray(noise)))
    rms = lambda s: float(jnp.sqrt(jnp.mean(s.u.data ** 2)))  # noqa: E731
    r0 = rms(state)
    for _ in range(100):
        state = model.step(state, 6.0)
    assert 0.0 < rms(state) / r0 < 1.0


def test_dry_mass_closes_over_mountain_without_fixer():
    model, state = _tc2a(3, 20)
    m0 = model.compute_dry_mass(state)
    u0 = state.u.data
    for _ in range(30):
        state = model.step(state, 6.0)
    assert float(jnp.max(jnp.abs(state.u.data - u0))) > 0.1   # flow evolved
    assert abs(float(model.compute_dry_mass(state) / m0) - 1.0) < 1e-13


@pytest.mark.parametrize("integrator", ["ws_rk3", "ssp_rk3"])
def test_step_gradient_through_horizontal_acoustics(integrator):
    model, state = _tc2a(2, 6, cfg={"n_acoustic_substeps": 6,
                                    "outer_integrator": integrator})
    key = jax.random.PRNGKey(0)
    w_u = jax.random.normal(key, state.u.data.shape)

    def loss(u, rho_p):
        out = model._step_jit(
            state._replace(u=state.u.replace(data=u),
                           rho_prime=state.rho_prime.replace(data=rho_p)),
            6.0, None, None)
        return jnp.sum(w_u * out.u.data) + 1e3 * jnp.sum(out.rho_prime.data ** 2)

    args = (state.u.data, state.rho_prime.data + 1e-4)
    assert all(float(jnp.max(jnp.abs(g))) > 0.0
               for g in jax.grad(loss, argnums=(0, 1))(*args))
    check_grads(loss, args, order=1, modes=("rev",), eps=1e-5)


def test_fp32_loop_stays_fp32_with_fp64_water():
    model, state = _tc2a(2, 6)
    to32 = lambda tree: jax.tree.map(  # noqa: E731
        lambda x: x.astype(jnp.float32)
        if getattr(x, "dtype", None) == jnp.float64 else x, tree)
    q = jnp.full((*state.rho_prime.data.shape, 1), 1e-3, jnp.float64)
    state = to32(state)._replace(tracers=state.tracers.replace(data=q))
    out = jax.eval_shape(lambda s: mpas_acoustic_substeps(
        s, None, 1.0, 2, SplitExplicitConfig(), to32(model._hc_dyn),
        to32(model.terrain_metric), model.config, to32(model.mesh),
        model._theta_coefs, terrain=True), state)
    for f in ("u", "w", "theta_prime", "rho_prime"):
        assert getattr(out, f).data.dtype == jnp.float32, f
