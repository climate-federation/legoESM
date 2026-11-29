"""MARBL coupled to the ocean step is differentiable end to end.

Reverse-mode gradients of window-mean surface chlorophyll with respect to MARBL parameters, taken
through ocean physics, flux-form advection, implicit vertical mixing and the MARBL column step
(``experiments/bgc_marbl/coupled.py``), must match centred finite differences.  Also pins what the composition relies on: a uniform
tracer stays uniform under the transport, rematerialising the window does not change the gradient,
and the default parameter vector reproduces the default MarblConfig.

Run with JAX_ENABLE_X64=1.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
for p in (ROOT, os.path.join(ROOT, "experiments", "bgc_marbl")):
    if p not in sys.path:
        sys.path.insert(0, p)

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

DT = 1800.0


@pytest.fixture(scope="module")
def setup():
    import coupled as C
    model, grid, z, state, sf = C.small_ocean("8x16", nlev=6, H_max=2000.0, dt=DT, spinup_steps=3)
    cp = C.Coupled(model, grid, z, state, dt=DT, every=2, batch_size=128)
    c0 = C.stack(C.seed_tracers(state, z))
    return C, cp, state, sf, c0


def test_uniform_tracer_stays_uniform(setup):
    C, cp, state, sf, c0 = setup
    h_old = cp.tr.thickness(state)
    new = cp.model.step(state, DT, surface_forcing=sf)
    c = jnp.ones((2,) + state.T.data.shape) * jnp.asarray([1.0, 7.0])[:, None, None, None]
    out = cp.tr.step(c, h_old, new, DT)
    assert float(jnp.max(jnp.abs(jnp.where(cp.tr.active_3d, out - c, 0.0)))) < 1e-10


@pytest.mark.slow
def test_reverse_mode_matches_finite_differences(setup):
    C, cp, state, sf, c0 = setup
    par = C.parameter_set(["m_PCref", "m_z_umax", "f_qsw_par", "Q_10"])
    f = jax.jit(lambda th: cp.objective(par, th, state, c0, sf, 3, "chl"))
    v, g = jax.jit(jax.value_and_grad(lambda th: cp.objective(par, th, state, c0, sf, 3, "chl")))(par.theta0)
    assert np.isfinite(float(v)) and float(v) > 0.0
    g = np.asarray(g)
    assert np.all(np.abs(g) > 0.0), "every chosen parameter must move surface chlorophyll"
    for i in range(len(par.names)):
        h = 1e-4 * float(par.theta0[i])
        e = jnp.zeros(len(par.names)).at[i].set(h)
        fd = (float(f(par.theta0 + e)) - float(f(par.theta0 - e))) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-5), par.names[i]


@pytest.mark.slow
def test_rematerialised_window_gives_the_same_gradient(setup):
    C, cp, state, sf, c0 = setup
    par = C.parameter_set(["m_PCref", "Q_10"])
    plain = C.Coupled(cp.model, cp.grid, cp.z_coord, state, dt=DT, every=2, batch_size=128, remat=False)
    g1 = jax.jit(jax.grad(lambda th: cp.objective(par, th, state, c0, sf, 2, "chl")))(par.theta0)
    g2 = jax.jit(jax.grad(lambda th: plain.objective(par, th, state, c0, sf, 2, "chl")))(par.theta0)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), rtol=1e-10)


def test_default_parameters_reproduce_the_default_config(setup):
    C, cp, state, sf, c0 = setup
    par = C.parameter_set()
    cfg = C.build_cfg(cp.cfg0, par, par.theta0)
    for name in cp.cfg0._fields:
        a, b = getattr(cp.cfg0, name), getattr(cfg, name)
        if isinstance(a, (int, float, tuple)) and not isinstance(a, bool):
            np.testing.assert_allclose(np.asarray(b, float), np.asarray(a, float), rtol=0, atol=0, err_msg=name)
