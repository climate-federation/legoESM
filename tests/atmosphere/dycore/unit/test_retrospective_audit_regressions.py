"""Regression tests for retrospective Claude audit findings across merged dycore PRs.

Requires ``JAX_ENABLE_X64=1`` (the repository test suite default).

Covers:
1. MPAS FCT `_fct_in_out_sums_voronoi` fp32 subnormal flux (`~2e-39`, `unit <= 2^-128`):
   flooring `unit` at `finfo(dtype).tiny` avoids `1/unit == inf` -> `0 * inf = NaN`
   in primal AND forward/reverse AD (JVP + VJP) on subnormal-preserving backends (GPU),
   with explicit `pytest.skip` on FTZ backends plus a separate normal-magnitude parity test.
2. `ssp_rk54_step_scan` with fp32 arrays, mixed Python float/complex leaves, and
   empty pytrees under x64 matches inline `ssp_rk54_step` and keeps real leaves real.
3. `semi_implicit.precompute_si_matrices` on a stiff T42/L16/dt=3600s fp32-grid
   fixture stays float64 under x64 and satisfies `||A @ A_inv - I|| < 1e-13`.
4. `vertical._smooth_median_0_delta` custom_jvp passes 2nd-order `jax.test_util.check_grads`
   (forward + reverse mode, order=2).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import tracer_transport_mpas as ttm
from legoesm.core.flux_limiters import fct_in_out_sums
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.vertical import _smooth_median_0_delta, create_sigma_coordinate
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.timestepping.semi_implicit import precompute_si_matrices
from legoesm.timestepping.ssp_rk54 import ssp_rk54_step, ssp_rk54_step_scan


def test_mpas_fct_voronoi_fp32_subnormal_no_nan():
    """fp32 subnormal fluxes (~2e-39) stay finite in primal, JVP, and VJP on GPU."""
    backend_keeps_subnormals = (
        float(jax.jit(lambda x: x * jnp.float32(0.5))(jnp.float32(1.1754944e-38))) > 0.0
    )
    if not backend_keeps_subnormals:
        pytest.skip("backend flushes fp32 subnormals to zero (FTZ); subnormal regime runs on GPU")

    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    n_edges = int(mesh.nEdges)
    rng = np.random.default_rng(11)

    eoc = mesh.edgesOnCell
    eoc_s = jnp.maximum(eoc, 0)
    w = (jnp.where(eoc >= 0, mesh.edgeSignOnCell, 0).astype(jnp.float32)
         * mesh.dvEdge[eoc_s].astype(jnp.float32)
         / mesh.areaCell[None, :].astype(jnp.float32))
    w_scale = float(np.median(np.abs(np.asarray(w)[np.asarray(eoc) >= 0])))
    anti_raw = (rng.uniform(0.5, 1.5, (n_edges, 4, 2)) * (2.0e-39 / w_scale)).astype(np.float32)
    anti_raw[::2] = np.float32(0.0)
    anti = jnp.asarray(anti_raw, dtype=jnp.float32)

    outs = jnp.stack([w[k][:, None, None] * anti[eoc_s[k]] for k in range(eoc.shape[0])], axis=0)
    top = jnp.max(jnp.abs(outs), axis=0)
    assert bool(jnp.any((top > 0.0) & (top < jnp.float32(5.9e-39)))), (
        "test must exercise subnormal fp32 outflows where unfloored 1.0 / unit overflows to inf"
    )
    # Planted control: unfloored 1.0 / unit on this exact fixture produces NaN in 0 * inf
    unfloored_unit = jnp.where(top > 0.0, jnp.ldexp(jnp.ones_like(top), jnp.frexp(top)[1] - 1), jnp.float32(1.0))
    bad_scaled = outs * (jnp.float32(1.0) / unfloored_unit)[None, ...]
    assert bool(jnp.any(~jnp.isfinite(bad_scaled))), (
        "planted unfloored reciprocal control must trigger non-finite values on this fixture"
    )

    width = 1e-3
    ref_in, ref_out = fct_in_out_sums(outs, width)
    tangent = jnp.ones_like(anti)
    subnormal_atol = float(4.0 * np.nextafter(np.float32(0.0), np.float32(1.0)))
    for use_scan in (False, True):
        fn = lambda a, _s=use_scan: ttm._fct_in_out_sums_voronoi(  # noqa: E731
            a, mesh, jnp.float32, width, use_scan=_s,
        )
        got_in, got_out = jax.jit(fn)(anti)
        assert bool(jnp.all(jnp.isfinite(got_in))) and bool(jnp.all(jnp.isfinite(got_out))), (
            f"NaN/Inf in primal _fct_in_out_sums_voronoi (use_scan={use_scan})"
        )
        np.testing.assert_allclose(np.asarray(got_in), np.asarray(ref_in), rtol=1e-5, atol=subnormal_atol)
        np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=subnormal_atol)
        # Forward-mode AD (JVP) and reverse-mode AD (VJP) must both stay finite
        _, (din, dout) = jax.jit(lambda p, t: jax.jvp(fn, (p,), (t,)))(anti, tangent)
        assert bool(jnp.all(jnp.isfinite(din))) and bool(jnp.all(jnp.isfinite(dout))), (
            f"NaN/Inf in JVP _fct_in_out_sums_voronoi (use_scan={use_scan})"
        )
        g_anti = jax.jit(jax.grad(lambda a: jnp.sum(fn(a)[0]) + jnp.sum(fn(a)[1])))(anti)
        assert bool(jnp.all(jnp.isfinite(g_anti))), (
            f"NaN/Inf in VJP _fct_in_out_sums_voronoi (use_scan={use_scan})"
        )


def test_mpas_fct_voronoi_normal_magnitude_parity():
    """Exact parity of _fct_in_out_sums_voronoi vs fct_in_out_sums in fp32 and fp64."""
    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    n_edges = int(mesh.nEdges)
    rng = np.random.default_rng(12)
    eoc = mesh.edgesOnCell
    eoc_s = jnp.maximum(eoc, 0)
    for dt in (jnp.float32, jnp.float64):
        anti_n = jnp.asarray(rng.standard_normal((n_edges, 4, 2)), dtype=dt)
        outs_n = jnp.stack([
            (jnp.where(eoc >= 0, mesh.edgeSignOnCell, 0).astype(dt)
             * mesh.dvEdge[eoc_s].astype(dt)
             / mesh.areaCell[None, :].astype(dt))[k][:, None, None] * anti_n[eoc_s[k]]
            for k in range(eoc.shape[0])
        ], axis=0)
        rn_in, rn_out = fct_in_out_sums(outs_n, 1e-3)
        in_scale = float(jnp.max(jnp.abs(rn_in)))
        out_scale = float(jnp.max(jnp.abs(rn_out)))
        assert in_scale > 0.0 and out_scale > 0.0
        for use_scan in (False, True):
            gn_in, gn_out = ttm._fct_in_out_sums_voronoi(
                anti_n, mesh, dt, 1e-3, use_scan=use_scan,
            )
            tol = 1e-6 if dt == jnp.float32 else 1e-13
            np.testing.assert_allclose(np.asarray(gn_in), np.asarray(rn_in), rtol=tol, atol=tol * in_scale)
            np.testing.assert_allclose(np.asarray(gn_out), np.asarray(rn_out), rtol=tol, atol=tol * out_scale)


def test_ssp_rk54_scan_fp32_mixed_python_and_empty():
    """ssp_rk54_step_scan handles fp32, mixed Python float/complex, and empty pytrees under x64."""
    def rhs(s):
        return jax.tree.map(lambda x: -0.25 * x, s)

    st_f32 = {"u": jnp.asarray([1.0, 2.0, -3.0], dtype=jnp.float32)}
    got_f32 = jax.jit(lambda s: ssp_rk54_step_scan(s, rhs, 0.1))(st_f32)
    ref_f32 = jax.jit(lambda s: ssp_rk54_step(s, rhs, 0.1))(st_f32)
    assert got_f32["u"].dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got_f32["u"]), np.asarray(ref_f32["u"]), rtol=1e-6, atol=1e-6)

    # Mixed Python float + complex leaves: real leaf must stay real (not promoted to complex!)
    def rhs_mixed(s):
        # jnp.arctan2 requires real inputs — would raise TypeError if x were promoted to complex
        return {"x": -0.1 * jnp.arctan2(s["x"], 1.0), "z": -0.25 * s["z"]}

    st_mix = {"x": 1.5, "z": 1.0 + 2.0j}
    got_mix = ssp_rk54_step_scan(st_mix, rhs_mixed, 0.1)
    ref_mix = ssp_rk54_step(st_mix, rhs_mixed, 0.1)
    assert jnp.issubdtype(got_mix["x"].dtype, jnp.floating)
    assert jnp.issubdtype(got_mix["z"].dtype, jnp.complexfloating)
    np.testing.assert_allclose(np.asarray(got_mix["x"]), np.asarray(ref_mix["x"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got_mix["z"]), np.asarray(ref_mix["z"]), rtol=1e-12, atol=1e-12)

    # Empty pytree returns unchanged
    assert ssp_rk54_step_scan({}, rhs, 0.1) == {}


def test_semi_implicit_fp32_grid_keeps_fp64_inverse():
    """On an fp32 grid under x64, precompute_si_matrices builds & inverts in fp64 (cond ~ 67)."""
    grid42 = create_gaussian_grid(42, run_dtype=jnp.float32)
    sig16 = create_sigma_coordinate(16)
    si_data = precompute_si_matrices(grid42, sig16, dt=3600.0, T_ref=300.0, alpha=1.0)
    assert si_data.si_matrices.dtype == jnp.float64
    assert si_data.si_matrices_inv.dtype == jnp.float64
    eye = jnp.broadcast_to(jnp.eye(16, dtype=jnp.float64), si_data.si_matrices.shape)
    resid = jnp.max(jnp.abs(si_data.si_matrices @ si_data.si_matrices_inv - eye))
    assert float(resid) < 1e-13, f"SI inverse residual too large: {float(resid):.3e}"


def test_smooth_median_0_delta_second_order_ad():
    """Verify 1st and 2nd order AD (forward + reverse) of _smooth_median_0_delta custom_jvp."""
    c = jnp.asarray([-0.8, -0.1, 0.0, 0.15, 0.7, 1.4], dtype=jnp.float64)
    delta = jnp.asarray([0.5, -0.4, 0.3, 0.6, -0.5, 0.9], dtype=jnp.float64)
    s = jnp.asarray([0.2, 0.25, 0.3, 0.15, 0.2, 0.35], dtype=jnp.float64)
    check_grads(_smooth_median_0_delta, (c, delta, s), order=2, modes=("fwd", "rev"), eps=1e-5)
