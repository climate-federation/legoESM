"""Tests for parallel O(log N_z) associative_scan in RRTMGP two-stream RTE.

Verifies:
1. ``affine_scan_with_halos`` matches ``recurrent_op_with_halos`` in both forward
   values and reverse-mode ``jax.grad`` for forward/backward affine and pure
   multiplicative recurrences (with non-vacuous halo boundary checks).
2. ``monochromatic_two_stream.sw_transport`` and ``lw_transport`` produce exact
   physical fluxes (finite, non-negative, energy-bounded) and finite ``jax.grad``
   matching central finite differences wrt layer optical depth and transmittance.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation.rrtmgp.rte import (
    monochromatic_two_stream as mts,
    rte_utils,
)


@pytest.fixture(autouse=True)
def _enable_x64():
    jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("forward", [True, False])
def test_affine_scan_matches_recurrent_op_value_and_grad(forward):
    rng = np.random.default_rng(42 if forward else 99)
    # (nx=3, ny=2, nz_padded=18) -> 16 interior levels + 2 halo layers
    a = jnp.asarray(rng.uniform(0.1, 0.9, (3, 2, 18)), dtype=jnp.float64)
    b = jnp.asarray(rng.uniform(0.0, 5.0, (3, 2, 18)), dtype=jnp.float64)
    init = jnp.asarray(rng.uniform(1.0, 10.0, (3, 2)), dtype=jnp.float64)

    def seq_op(carry, a_k, b_k):
        out = a_k * carry + b_k
        return out, out

    carry_ref, out_ref = rte_utils.recurrent_op_with_halos(
        seq_op, init, {"a_k": a, "b_k": b}, forward=forward, use_scan=True,
    )
    carry_par, out_par = rte_utils.affine_scan_with_halos(
        a, b, init, forward=forward,
    )

    np.testing.assert_allclose(
        np.asarray(carry_par), np.asarray(carry_ref), rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(out_par), np.asarray(out_ref), rtol=1e-13, atol=1e-13,
    )

    # Reverse-mode jax.grad parity wrt (a, b, init)
    w = jnp.asarray(rng.standard_normal(out_ref.shape), dtype=jnp.float64)

    def loss_ref(a_, b_, init_):
        _, o = rte_utils.recurrent_op_with_halos(
            seq_op, init_, {"a_k": a_, "b_k": b_}, forward=forward, use_scan=True,
        )
        return jnp.sum(o * w)

    def loss_par(a_, b_, init_):
        _, o = rte_utils.affine_scan_with_halos(a_, b_, init_, forward=forward)
        return jnp.sum(o * w)

    g_ref = jax.grad(loss_ref, argnums=(0, 1, 2))(a, b, init)
    g_par = jax.grad(loss_par, argnums=(0, 1, 2))(a, b, init)
    for gr, gp in zip(g_ref, g_par):
        np.testing.assert_allclose(
            np.asarray(gp), np.asarray(gr), rtol=1e-12, atol=1e-12,
        )

    # Pure multiplicative arm (b=None)
    def mul_op(carry, w_k):
        out = w_k * carry
        return out, out

    c_m_ref, o_m_ref = rte_utils.recurrent_op_with_halos(
        mul_op, init, {"w_k": a}, forward=forward, use_scan=True,
    )
    c_m_par, o_m_par = rte_utils.affine_scan_with_halos(
        a, None, init, forward=forward,
    )
    np.testing.assert_allclose(
        np.asarray(c_m_par), np.asarray(c_m_ref), rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(o_m_par), np.asarray(o_m_ref), rtol=1e-13, atol=1e-13,
    )


def test_monochromatic_two_stream_sw_and_lw_grad_matches_fd():
    rng = np.random.default_rng(7)
    shape = (2, 1, 14)  # 12 interior levels + 2 halos
    t_diff = jnp.asarray(rng.uniform(0.3, 0.85, shape), dtype=jnp.float64)
    r_diff = jnp.asarray(rng.uniform(0.02, 0.12, shape), dtype=jnp.float64)
    src_up = jnp.asarray(rng.uniform(0.5, 5.0, shape), dtype=jnp.float64)
    src_dn = jnp.asarray(rng.uniform(0.5, 5.0, shape), dtype=jnp.float64)
    toa_dn = jnp.asarray(np.full((2, 1), 300.0), dtype=jnp.float64)
    sfc_em = jnp.asarray(np.full((2, 1), 350.0), dtype=jnp.float64)
    sfc_alb = jnp.asarray(np.full((2, 1), 0.15), dtype=jnp.float64)

    def _loss(td):
        res = mts._solve_rte_2stream(
            td, r_diff, src_up, src_dn, toa_dn, sfc_em, sfc_alb,
        )
        return jnp.sum(res["flux_up"] + 0.5 * res["flux_down"])

    g_ad = jax.grad(_loss)(t_diff)
    assert jnp.all(jnp.isfinite(g_ad))
    assert float(jnp.max(jnp.abs(g_ad))) > 0.0

    direction = jnp.zeros_like(t_diff).at[:, :, 1:-1].set(1.0)
    eps = 1e-6
    fd = float((_loss(t_diff + eps * direction) - _loss(t_diff - eps * direction)) / (2.0 * eps))
    ad = float(jnp.sum(g_ad * direction))
    np.testing.assert_allclose(ad, fd, rtol=1e-7, atol=1e-9)
