"""``_shared.loop_remat`` (sub-step loop body remat): forward bitwise, the
gradient unchanged, and the reverse-pass record shrinks, on the MG2
sedimentation loop.  Real-column bit-identity of the full production physics:
scripts/validate/amip_bias/loop_remat_forward_bitwise.py."""
from __future__ import annotations

import io
import re
from contextlib import redirect_stdout

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import output as O  # noqa: E402


def _cols(seed=0, ncol=6, nlev=12):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.uniform(0, 2e-3, (ncol, nlev)))
    rho = jnp.asarray(np.linspace(0.3, 1.2, nlev)[None, :].repeat(ncol, 0))
    vt = jnp.asarray(rng.uniform(1.0, 9.0, (ncol, nlev)))
    dz = jnp.asarray(np.linspace(900.0, 60.0, nlev)[None, :].repeat(ncol, 0))
    return q, rho, vt, dz


def _sed(q, rho, vt, dz):
    t, s = O.sedimentation_tendency(q, rho, vt, dz, dt=600.0,
                                    return_surface_flux=True, n_substeps_max=64)
    return jnp.sum(t ** 2) + jnp.sum(s)


def _bytes_saved(f, *args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        jax.ad_checkpoint.print_saved_residuals(f, *args)
    tot = 0
    for ln in buf.getvalue().splitlines():
        m = re.match(r"\s*f64\[([\d,]*)\]", ln)
        if m:
            tot += 8 * int(np.prod([int(x) for x in m.group(1).split(",") if x] or [1]))
    return tot


def test_sedimentation_remat_forward_bitwise_and_same_gradient(monkeypatch):
    args = _cols()
    t_on = jax.jit(lambda *a: O.sedimentation_tendency(
        *a, dt=600.0, return_surface_flux=True, n_substeps_max=64))(*args)
    g_on = jax.jit(jax.grad(_sed))(*args)
    b_on = _bytes_saved(lambda q: _sed(q, *args[1:]), args[0])
    monkeypatch.setattr(O, "loop_remat", lambda fn: fn)
    t_off = jax.jit(lambda *a: O.sedimentation_tendency(
        *a, dt=600.0, return_surface_flux=True, n_substeps_max=64))(*args)
    g_off = jax.jit(jax.grad(_sed))(*args)
    b_off = _bytes_saved(lambda q: _sed(q, *args[1:]), args[0])
    for x, y in zip(t_on, t_off):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_allclose(np.asarray(g_on), np.asarray(g_off), rtol=1e-13,
                               atol=1e-300)
    assert float(jnp.max(jnp.abs(g_on))) > 0.0
    assert b_on < b_off / 2, (b_on, b_off)
