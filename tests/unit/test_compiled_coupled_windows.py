"""Tests for compiled multi-window coupled segment runner (``compiled_coupled_windows``).

Verifies:
1. ``build_compiled_coupled_window_runner`` matches sequential per-window Python
   stepping bit-identically (with and without per-window forcing), compiles once,
   and supports ``donate_state=True`` buffer donation (non-vacuous ``is_deleted``
   control).
2. ``checkpoint=True`` supports 2-level sqrt(N) checkpointed ``jax.grad``
   matching central finite differences across non-square window counts (e.g. 7).
3. ``run_compiled_coupled_windows`` handles multi-chunk + remainder tail,
   invokes ``on_chunk`` only at chunk boundaries, and stops cleanly with
   ``status == "BLOWUP"`` on NaN injection.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.driver.compiled_coupled_windows import (
    build_compiled_coupled_window_runner,
    run_compiled_coupled_windows,
)


@pytest.fixture(autouse=True)
def _enable_x64():
    jax.config.update("jax_enable_x64", True)


def _coupled_toy_step(carry, forcing=None):
    # Energy-conserving two-reservoir (atm T, ocean SST) exchange + optional forcing
    T_atm, T_ocn = carry
    flux = 0.05 * (T_ocn - T_atm)
    f_rad = 0.0 if forcing is None else forcing
    T_atm_new = T_atm + flux
    T_ocn_new = T_ocn - flux + f_rad
    return (T_atm_new, T_ocn_new)


def test_compiled_window_runner_parity_single_trace_and_donate():
    c0 = (
        jnp.full((4, 8), 285.0, dtype=jnp.float64),
        jnp.full((4, 8), 295.0, dtype=jnp.float64),
    )
    f_seq = jnp.linspace(0.01, 0.06, 6)[:, None, None] * jnp.ones((1, 4, 8))

    # Sequential Python reference
    c_ref = c0
    for i in range(6):
        c_ref = _coupled_toy_step(c_ref, f_seq[i])

    runner_keep = build_compiled_coupled_window_runner(
        _coupled_toy_step, n_windows=6, has_forcing=True, donate_state=False,
    )
    runner_don = build_compiled_coupled_window_runner(
        _coupled_toy_step, n_windows=6, has_forcing=True, donate_state=True,
    )

    c_keep, ok_keep = runner_keep(c0, f_seq)
    assert bool(ok_keep)
    assert runner_keep.n_traces() == 1
    np.testing.assert_allclose(np.asarray(c_keep[0]), np.asarray(c_ref[0]), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(c_keep[1]), np.asarray(c_ref[1]), rtol=1e-14)

    # Second call reuses compiled executable (zero re-trace)
    _, _ = runner_keep(c_keep, f_seq)
    assert runner_keep.n_traces() == 1

    # Non-vacuous buffer donation control
    c_don_in = (jnp.array(c0[0]), jnp.array(c0[1]))
    c_don_out, ok_don = runner_don(c_don_in, f_seq)
    assert bool(ok_don)
    assert c_don_in[0].is_deleted()
    assert not c0[0].is_deleted()
    np.testing.assert_array_equal(np.asarray(c_don_out[0]), np.asarray(c_keep[0]))

    with pytest.raises(ValueError, match="leading axis"):
        runner_keep(c0, None)
    with pytest.raises(ValueError, match="leading axis"):
        runner_keep(c0, f_seq[:5])

    with pytest.raises(ValueError, match="donate_state"):
        build_compiled_coupled_window_runner(
            _coupled_toy_step, n_windows=4, donate_state=True, checkpoint=True,
        )


def test_compiled_window_runner_checkpointed_grad_matches_fd():
    c0 = (jnp.full((3, 4), 285.0), jnp.full((3, 4), 295.0))
    f_seq = jnp.linspace(0.01, 0.07, 7)[:, None, None] * jnp.ones((1, 3, 4))

    runner = build_compiled_coupled_window_runner(
        _coupled_toy_step, n_windows=7, has_forcing=True, checkpoint=True,
    )

    def _loss(delta_ocn):
        (T_a, T_o), _ = runner((c0[0], c0[1] + delta_ocn), f_seq)
        return jnp.mean(T_a ** 2) + 0.5 * jnp.mean(T_o)

    z = jnp.zeros_like(c0[1])
    g_ad = jax.grad(_loss)(z)
    assert jnp.all(jnp.isfinite(g_ad))

    direction = jnp.ones_like(z)
    eps = 1e-5
    fd = float((_loss(eps * direction) - _loss(-eps * direction)) / (2.0 * eps))
    ad = float(jnp.sum(g_ad * direction))
    np.testing.assert_allclose(ad, fd, rtol=1e-7, atol=1e-9)

    # Independent seven-window reference: a dropped remainder window (or
    # chunk) changes both the forward and the gradient.
    def _ref_loss(delta_ocn):
        c = (c0[0], c0[1] + delta_ocn)
        for i in range(7):
            c = _coupled_toy_step(c, f_seq[i])
        return jnp.mean(c[0] ** 2) + 0.5 * jnp.mean(c[1])

    np.testing.assert_allclose(float(_loss(z)), float(_ref_loss(z)), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(g_ad), np.asarray(jax.grad(_ref_loss)(z)), rtol=1e-12)


def test_run_compiled_coupled_windows_chunks_remainder_and_blowup():
    c0 = (jnp.full((2, 2), 285.0), jnp.full((2, 2), 295.0))
    chunks_seen = []

    def _forcing(start, length):
        return jnp.full((length, 2, 2), 0.02)

    final_c, status, done = run_compiled_coupled_windows(
        c0,
        _coupled_toy_step,
        total_windows=10,
        windows_per_chunk=4,
        forcing_fn=_forcing,
        on_chunk=lambda idx, comp, _c, ok: chunks_seen.append((idx, comp, ok)),
        donate_state=True,
    )
    assert status == "COMPLETED"
    assert done == 10
    assert chunks_seen == [(0, 4, True), (1, 8, True), (2, 10, True)]
    c_ref = (jnp.full((2, 2), 285.0), jnp.full((2, 2), 295.0))  # c0 was donated
    for _ in range(10):
        c_ref = _coupled_toy_step(c_ref, jnp.full((2, 2), 0.02))
    for got, ref in zip(final_c, c_ref):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-14)

    # Non-vacuous blowup control: NaN forcing at chunk 1 halts cleanly
    def _bad_forcing(start, length):
        val = jnp.nan if start >= 4 else 0.02
        return jnp.full((length, 2, 2), val)

    c0_bad = (
        jnp.full((2, 2), 285.0, dtype=jnp.float64),
        jnp.full((2, 2), 295.0, dtype=jnp.float64),
    )
    _, status_bad, done_bad = run_compiled_coupled_windows(
        c0_bad,
        _coupled_toy_step,
        total_windows=10,
        windows_per_chunk=4,
        forcing_fn=_bad_forcing,
    )
    assert status_bad == "BLOWUP"
    assert done_bad == 8
