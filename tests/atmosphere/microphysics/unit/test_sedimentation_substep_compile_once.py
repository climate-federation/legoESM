"""Repeated eager sub-stepped sedimentation calls compile nothing new.

Called eagerly, the sub-step loop closures were new objects at every call, so
each Morrison call compiled six fresh loop executables that were never freed;
a few hundred calls in one process ran out of LLVM section memory ("Unable to
allocate section memory") or stalled in compilation.  The loop now goes through
one cached jit; these tests pin that, and that its values equal the eager loop.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import output as O  # noqa: E402

DT = 300.0
N_MAX = 20


def _column(seed, n=4, nlev=10):
    r = np.random.default_rng(seed)
    return (jnp.asarray(1.0e-3 * r.random((n, nlev))),
            jnp.asarray(1.0 + 0.1 * r.random((n, nlev))),
            jnp.asarray(2.0 + 8.0 * r.random((n, nlev))),
            jnp.asarray(50.0 + 100.0 * r.random((n, nlev))))


def _call(seed):
    q, rho, v_t, dz = _column(seed)
    return O.sedimentation_tendency(q, rho, v_t, dz, dt=DT, return_surface_flux=True,
                                    n_substeps_max=N_MAX, return_substeps=True)


class _Compiles(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.names = []

    def emit(self, record):
        if "Finished XLA compilation" in record.getMessage():
            self.names.append(record.getMessage())


def test_repeated_eager_calls_compile_nothing_new():
    jax.block_until_ready(_call(0))
    h, lg = _Compiles(), logging.getLogger("jax")
    level = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    try:
        with jax.log_compiles(True):
            for seed in (1, 2, 3):
                jax.block_until_ready(_call(seed))
    finally:
        lg.removeHandler(h)
        lg.setLevel(level)
    assert h.names == []


def test_cached_substep_matches_the_eager_loop():
    q, rho, v_t, dz = _column(4)
    args = (q, rho, v_t, dz, DT, True, 0.1 * q / DT, N_MAX, None, True, True)
    jitted = O._sedimentation_substepped(*args)
    eager = O._sedimentation_substepped.__wrapped__(*args)
    assert int(jnp.max(eager[2])) > 1  # the sub-step loop actually runs
    for a, b in zip(jitted, eager):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=0.0)


def test_cached_substep_gradient_matches_the_eager_loop():
    q, rho, v_t, dz = _column(5)

    def loss(f, q):
        tend, sfc, _ = f(q, rho, v_t, dz, DT, True, None, N_MAX, None, True, True)
        return jnp.sum(tend ** 2) + jnp.sum(sfc)

    g_jit = jax.grad(lambda x: loss(O._sedimentation_substepped, x))(q)
    g_eager = jax.grad(lambda x: loss(O._sedimentation_substepped.__wrapped__, x))(q)
    assert np.all(np.isfinite(np.asarray(g_jit))) and float(jnp.max(jnp.abs(g_jit))) > 0.0
    np.testing.assert_allclose(np.asarray(g_jit), np.asarray(g_eager), rtol=1e-12, atol=0.0)


def test_compile_logger_detects_uncached_loop():
    h, lg = _Compiles(), logging.getLogger("jax")
    level = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    q, rho, v_t, dz = _column(7)
    try:
        with jax.log_compiles(True):
            jax.block_until_ready(O._sedimentation_substepped.__wrapped__(
                q, rho, v_t, dz, DT, True, None, N_MAX, None, True, True))
    finally:
        lg.removeHandler(h)
        lg.setLevel(level)
    assert h.names, "positive control: uncached loop must log at least one compile"
