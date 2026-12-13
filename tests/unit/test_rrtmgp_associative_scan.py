"""Tests for parallel O(log N_z) associative_scan in RRTMGP two-stream RTE.

Verifies:
1. ``affine_scan_with_halos`` matches ``recurrent_op_with_halos`` in both forward
   values and reverse-mode ``jax.grad`` for forward/backward affine and pure
   multiplicative recurrences (with non-vacuous halo boundary checks).
2. ``_solve_rte_2stream`` and the ``sw_cell_source`` direct beam match an
   independent copy of the previous sequential (``lax.scan``) formulation to
   fp64 round-off, including strongly reflecting columns.
3. ``_solve_rte_2stream`` has a finite ``jax.grad`` wrt diffuse transmittance
   that matches a central finite difference.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics._shared import safe_divide
from legoesm.atmosphere.physics.radiation.rrtmgp.rte import (
    monochromatic_two_stream as mts,
    rte_utils,
)


@pytest.fixture(autouse=True)
def _enable_x64():
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _beta(denom):
    return safe_divide(
        jnp.ones_like(denom), denom, eps=mts._EPSILON, fill=1.0 / mts._EPSILON,
    )


def _solve_sequential_reference(t_diff, r_diff, src_up, src_down, toa, sfc_em, sfc_refl):
    """The pre-associative-scan solver (three lax.scan recurrences), verbatim."""
    def albedo_op(albedo_below, r_diff, t_diff):
        out = r_diff + t_diff**2 * _beta(1 - r_diff * albedo_below) * albedo_below
        return out, out

    _, albedo = rte_utils.recurrent_op_with_halos(
        albedo_op, sfc_refl, {"r_diff": r_diff, "t_diff": t_diff},
        forward=True, use_scan=True)

    def emission_op(e_below, src_up, src_down, t_diff, r_diff, albedo):
        out = src_up + t_diff * _beta(1 - r_diff * albedo) * (e_below + src_down * albedo)
        return out, out

    _, emission_up = rte_utils.recurrent_op_with_halos(
        emission_op, sfc_em,
        {"src_up": src_up, "src_down": src_down, "t_diff": t_diff,
         "r_diff": r_diff, "albedo": mts._shift_up(albedo)},
        forward=True, use_scan=True)

    def flux_down_op(f_above, emiss_up, src_down, t_diff, r_diff, albedo):
        out = (t_diff * f_above + r_diff * emiss_up + src_down) * _beta(1 - r_diff * albedo)
        return out, out

    _, flux_down = rte_utils.recurrent_op_with_halos(
        flux_down_op, toa,
        {"emiss_up": mts._shift_up(emission_up), "src_down": src_down,
         "t_diff": t_diff, "r_diff": r_diff, "albedo": mts._shift_up(albedo)},
        forward=False, use_scan=True)
    flux_up = flux_down * mts._shift_up(albedo) + mts._shift_up(emission_up)
    return flux_up, flux_down


def _random_columns(r_lo, r_hi, sfc_alb, dtype):
    rng = np.random.default_rng(11)
    shape = (4, 3, 52)  # 50 interior levels + 2 halos
    r_diff = rng.uniform(r_lo, r_hi, shape)
    t_diff = rng.uniform(0.0, 1.0, shape) * (1.0 - r_diff)
    args = (t_diff, r_diff, rng.uniform(0.0, 5.0, shape), rng.uniform(0.0, 5.0, shape),
            rng.uniform(0.0, 400.0, shape[:2]), rng.uniform(0.0, 400.0, shape[:2]),
            np.full(shape[:2], sfc_alb))
    return tuple(jnp.asarray(x, dtype=dtype) for x in args)


# last case: 1 - r_diff * albedo reaches the 1e-6 clamp of the adding
# denominator; beta hits its 1e6 cap and amplifies the reordering round-off (measured max
# relative 8.5e-11), so that case is held to 1e-9 (vote: author A, codex A, GLM C)
@pytest.mark.parametrize("r_lo, r_hi, sfc_alb, rtol",
                         [(0.0, 0.12, 0.15, 1e-12), (0.0, 0.6, 0.95, 1e-12),
                          (1 - 1e-6, 1 - 1e-7, 1 - 1e-7, 1e-9)])
def test_solver_matches_sequential_reference(r_lo, r_hi, sfc_alb, rtol):
    args = _random_columns(r_lo, r_hi, sfc_alb, jnp.float64)
    up_ref, dn_ref = _solve_sequential_reference(*args)
    res = mts._solve_rte_2stream(*args)
    np.testing.assert_allclose(np.asarray(res["flux_up"]), np.asarray(up_ref), rtol=rtol, atol=1e-10)
    np.testing.assert_allclose(np.asarray(res["flux_down"]), np.asarray(dn_ref), rtol=rtol, atol=1e-10)


def test_solver_matches_sequential_reference_fp32():
    """Production radiation runs fp32: tree-order rounding stays at fp32 round-off."""
    args = _random_columns(0.0, 0.6, 0.95, jnp.float32)
    up_ref, dn_ref = _solve_sequential_reference(*args)
    res = mts._solve_rte_2stream(*args)
    assert res["flux_up"].dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(res["flux_up"]), np.asarray(up_ref), rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(np.asarray(res["flux_down"]), np.asarray(dn_ref), rtol=1e-5, atol=1e-3)


def test_sw_direct_beam_matches_sequential_reference():
    rng = np.random.default_rng(5)
    shape = (4, 3, 52)
    tau = jnp.asarray(rng.uniform(0.0, 0.3, shape))
    toa = jnp.asarray(rng.uniform(100.0, 1360.0, shape[:2]))
    zenith = 0.7
    out = mts.sw_cell_source(
        jnp.zeros(shape), jnp.zeros(shape), tau, toa, jnp.full(shape[:2], 0.2), zenith)

    def op(carry, w):
        return w * carry, w * carry

    _, ref = rte_utils.recurrent_op_with_halos(
        op, toa * jnp.cos(zenith), {"w": jnp.exp(-tau / jnp.cos(zenith))},
        forward=False, use_scan=True)
    np.testing.assert_allclose(np.asarray(out["flux_down_dir"]), np.asarray(ref), rtol=1e-12, atol=1e-10)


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
