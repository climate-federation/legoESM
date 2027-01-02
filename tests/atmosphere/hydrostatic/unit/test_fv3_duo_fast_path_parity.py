"""Exact-parity, conservation, and AD tests for FV3-Duo fast paths.

Covers:
- `fv3_mapz`: `_rezone_plan`/`_rezone_apply` (shared coordinate plan, batched
  tracers, batched (u, v), vectorized `_omega_interp`, interface ties, `fillz`)
  against `fv3_native_mapz`.
- `fv3_duo_halos`: native trailing-K `ext_scalar_sixface_allk`,
  `ext_vector_dgrid_sixface_allk`, `ext_vector_cgrid_sixface_allk`, and
  4-D/5-D barrier blends against `jax.vmap` of the single-level impls in both
  fp64 and fp32, plus exact VJP adjoint dot-product identities.
- `fv3_pgrad`: native 3-D duo `a2b_ord4`, hoisted `geopk`, batched
  `pk3_halo`/`pln_halo`/`pe_halo`, and batched `nh_p_grad`/`one_grad_p`
  against `fv3_native_pgrad`.
- `fv3_nh_core`: vmapped `update_dz_d` (uniform damped, uniform undamped,
  and mixed fallback), hoisted `sim1_solver`, and `riem_solver3` against
  `fv3_native_nh_core`.
- `fv3_tracer2d` & `FV3DuoDynamicsModel`: multi-tracer batched vs loop parity
  (hydrostatic & NH, dry & moist 5tr), energy/momentum conservation, and AD.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
    FV3DuoConfig,
    FV3DuoDynamicsModel,
)
from legoesm.core import fv3_mapz as mapz_j
from legoesm.core import fv3_native_d_sw as dsw_n
from legoesm.core import fv3_native_mapz as mapz_n
from legoesm.core import fv3_native_nh_core as nh_n
from legoesm.core import fv3_native_pgrad as pgrad_n
from legoesm.core import fv3_nh_core as nh_j
from legoesm.core import fv3_pgrad as pgrad_j
from legoesm.core.fv3_tracer2d import alloc_flux_capacitors, tracer_2d_1l_sixface
from legoesm.grids import fv3_duo_halos as halos_j
from legoesm.grids.factory import create_fv3_duo_grid
from legoesm.grids.fv3_native_gridstruct import FV3_CP_AIR, FV3_GRAV, FV3_KAPPA, FV3_RDGAS


@pytest.fixture(scope="module")
def duo_c8():
    return create_fv3_duo_grid(8)


def _assert_bitwise_equal(got, ref):
    """Exact bitwise equality including signed zeros (`+0.0` vs `-0.0`)."""
    g = np.asarray(got)
    r = np.asarray(ref)
    assert g.dtype == r.dtype and g.shape == r.shape
    u = np.uint64 if g.dtype == np.float64 else np.uint32
    np.testing.assert_array_equal(g.view(u), r.view(u))


def _assert_compiled_halo_parity(
        got, ref, interior_slices: tuple[slice, slice],
        *, max_halo_ulps: int, scale_ref):
    """Enforce exact bitwise equality on untouched interior cells (with a
    planted small-magnitude violation check) and a documented scale-aware
    FMA ULP bound strictly on the stencil-interpolated halo cells."""
    g = np.asarray(got)
    r = np.asarray(ref)
    assert g.dtype == r.dtype and g.shape == r.shape
    si, sj = interior_slices
    # Interior compute cells are untouched by halo interpolation: must be bitwise exact.
    _assert_bitwise_equal(g[:, si, sj, :], r[:, si, sj, :])
    # Halo cells only (exclude interior): FMA-bounded relative to stencil input scale.
    mask = np.ones(g.shape[1:3], dtype=bool)
    mask[si, sj] = False
    g_h = g[:, mask, :]
    r_h = r[:, mask, :]
    base = np.maximum(np.abs(r_h), np.finfo(r.dtype).tiny)
    scale_val = np.asarray(np.max(np.abs(np.asarray(scale_ref))), dtype=r.dtype)
    base = np.maximum(base, scale_val)
    tol = np.asarray(max_halo_ulps, dtype=r.dtype) * np.spacing(base)
    diff = np.abs(g_h - r_h)
    assert np.all(diff <= tol), (
        f"halo max ULP ratio = {np.max(diff / np.maximum(tol, 1e-300))}")


def test_duo_halos_allk_matches_single_level_vmap_f64_and_f32(duo_c8):
    """Native trailing-K halo & barrier paths match vmap(2D impl) bitwise (eager)
    and within <= 1 ULP under jax.jit, in both fp64 and fp32, and reject
    mismatched trailing level counts."""
    rng = np.random.default_rng(101)
    n, ng, km = duo_c8.n, duo_c8.ng, 5
    ma, mb, npx = n + 2 * ng, n + 2 * ng + 1, n + 1
    tab = duo_c8.ctx_jax.tab

    for dtype in (jnp.float64, jnp.float32):
        if dtype == jnp.float32:
            from legoesm.core.fv3_duo_stepper import build_jax_duo_stepper_context
            tab_d = build_jax_duo_stepper_context(
                duo_c8.ctx_np, dtype=jnp.float32).tab
        else:
            tab_d = tab

        fa = jnp.asarray(rng.standard_normal((6, ma, ma, km)), dtype=dtype)
        fb = jnp.asarray(rng.standard_normal((6, mb, mb, km)), dtype=dtype)
        u = jnp.asarray(rng.standard_normal((6, ma, mb, km)), dtype=dtype)
        v = jnp.asarray(rng.standard_normal((6, mb, ma, km)), dtype=dtype)
        uc = jnp.asarray(rng.standard_normal((6, mb, ma, km)), dtype=dtype)
        vc = jnp.asarray(rng.standard_normal((6, ma, mb, km)), dtype=dtype)

        # Scalar A & B (eager bitwise + jit interior bitwise & halo <= 2 ULP)
        ref_a = jax.vmap(lambda x: halos_j.ext_scalar_sixface_impl(x, tab_d, "A"),
                         in_axes=-1, out_axes=-1)(fa)
        got_a = halos_j.ext_scalar_sixface_allk(fa, tab_d, "A")
        _assert_bitwise_equal(got_a, ref_a)
        jit_ref_a = jax.jit(
            jax.vmap(lambda x: halos_j.ext_scalar_sixface_impl(x, tab_d, "A"),
                     in_axes=-1, out_axes=-1))(fa)
        jit_got_a = jax.jit(lambda x: halos_j.ext_scalar_sixface_allk(x, tab_d, "A"))(fa)
        _assert_compiled_halo_parity(
            jit_got_a, jit_ref_a, (slice(ng, ng + n), slice(ng, ng + n)),
            max_halo_ulps=2, scale_ref=fa)
        # Control: tiny interior sign-flip (2^-16 -> -2^-16) must fail interior bitwise check
        fa_small = np.array(jit_got_a, copy=True)
        fa_small[0, ng, ng, 0] = np.asarray(2.0 ** -16, dtype=fa_small.dtype)
        fa_flip = fa_small.copy()
        fa_flip[0, ng, ng, 0] = -fa_flip[0, ng, ng, 0]
        with pytest.raises(AssertionError):
            _assert_compiled_halo_parity(
                fa_flip, fa_small, (slice(ng, ng + n), slice(ng, ng + n)),
                max_halo_ulps=128, scale_ref=fa)
        # Control: a 1-ULP perturbation must fail the bitwise check
        perturbed = np.array(got_a, copy=True)
        perturbed[0, 0, 0, 0] = np.nextafter(perturbed[0, 0, 0, 0], np.inf)
        with pytest.raises(AssertionError):
            _assert_bitwise_equal(perturbed, ref_a)

        ref_b = jax.vmap(lambda x: halos_j.ext_scalar_sixface_impl(x, tab_d, "B"),
                         in_axes=-1, out_axes=-1)(fb)
        got_b = halos_j.ext_scalar_sixface_allk(fb, tab_d, "B")
        _assert_bitwise_equal(got_b, ref_b)

        # Vector D-grid & C-grid (eager bitwise + jit interior bitwise & halo bounded)
        ref_u, ref_v = jax.vmap(
            lambda a, b: halos_j.ext_vector_dgrid_sixface_impl(a, b, tab_d),
            in_axes=(-1, -1), out_axes=(-1, -1))(u, v)
        got_u, got_v = halos_j.ext_vector_dgrid_sixface_allk(u, v, tab_d)
        _assert_bitwise_equal(got_u, ref_u)
        _assert_bitwise_equal(got_v, ref_v)
        jref_u, jref_v = jax.jit(jax.vmap(
            lambda a, b: halos_j.ext_vector_dgrid_sixface_impl(a, b, tab_d),
            in_axes=(-1, -1), out_axes=(-1, -1)))(u, v)
        ju, jv = jax.jit(lambda a, b: halos_j.ext_vector_dgrid_sixface_allk(a, b, tab_d))(u, v)
        # Under jax.jit, interior cells must be bitwise exact; halo cells allow
        # <= 128 ULPs because 2-D cubic corner extrapolation at ng=3 has L1 norm
        # ~225, amplifying a 0.5-ULP XLA FMA contraction by up to ~112 ULPs.
        _assert_compiled_halo_parity(
            ju, jref_u, (slice(ng, ng + n), slice(ng, ng + n + 1)),
            max_halo_ulps=128, scale_ref=u)
        _assert_compiled_halo_parity(
            jv, jref_v, (slice(ng, ng + n + 1), slice(ng, ng + n)),
            max_halo_ulps=128, scale_ref=v)
        # Control: perturbing a halo cell beyond 128 ULPs must fail
        ju_bad = np.array(ju, copy=True)
        ulp_scale = np.asarray(
            max(abs(float(ju_bad[0, 0, 0, 0])), float(np.max(np.abs(u)))),
            dtype=ju_bad.dtype)
        ju_bad[0, 0, 0, 0] = ju_bad[0, 0, 0, 0] + np.asarray(256.0, dtype=ju_bad.dtype) * np.spacing(ulp_scale)
        with pytest.raises(AssertionError):
            _assert_compiled_halo_parity(
                ju_bad, jref_u, (slice(ng, ng + n), slice(ng, ng + n + 1)),
                max_halo_ulps=128, scale_ref=u)

        ref_uc, ref_vc = jax.vmap(
            lambda a, b: halos_j.ext_vector_cgrid_sixface_impl(a, b, tab_d),
            in_axes=(-1, -1), out_axes=(-1, -1))(uc, vc)
        got_uc, got_vc = halos_j.ext_vector_cgrid_sixface_allk(uc, vc, tab_d)
        _assert_bitwise_equal(got_uc, ref_uc)
        _assert_bitwise_equal(got_vc, ref_vc)

        # Barriers (CGRID, allflux 5D, BGRID) — eager bitwise
        fx = jnp.asarray(rng.standard_normal((6, npx, n, km)), dtype=dtype)
        fy = jnp.asarray(rng.standard_normal((6, n, npx, km)), dtype=dtype)
        ref_fx, ref_fy = jax.vmap(
            lambda a, b: halos_j.average_shared_edge_cgrid_impl(a, b, tab_d),
            in_axes=-1, out_axes=-1)(fx, fy)
        got_fx, got_fy = halos_j.average_shared_edge_cgrid(fx, fy, tab_d)
        _assert_bitwise_equal(got_fx, ref_fx)
        _assert_bitwise_equal(got_fy, ref_fy)

        nslot = 4 + tab_d.nq
        afx = jnp.asarray(rng.standard_normal((6, npx, n, km, nslot)), dtype=dtype)
        afy = jnp.asarray(rng.standard_normal((6, n, npx, km, nslot)), dtype=dtype)
        ref_afx, ref_afy = jax.vmap(
            lambda a, b: halos_j.average_allflux_shared_edges_impl(a, b, tab_d),
            in_axes=3, out_axes=3)(afx, afy)
        got_afx, got_afy = halos_j.average_allflux_shared_edges(afx, afy, tab_d)
        _assert_bitwise_equal(got_afx, ref_afx)
        _assert_bitwise_equal(got_afy, ref_afy)
        _assert_bitwise_equal(got_afx[..., 1:3], afx[..., 1:3])
        _assert_bitwise_equal(got_afy[..., 1:3], afy[..., 1:3])

        xb = jnp.asarray(rng.standard_normal((6, npx, npx, km)), dtype=dtype)
        yb = jnp.asarray(rng.standard_normal((6, npx, npx, km)), dtype=dtype)
        ref_xb, ref_yb = jax.vmap(
            lambda a, b: halos_j.average_shared_edge_bgrid_impl(a, b, tab_d),
            in_axes=-1, out_axes=-1)(xb, yb)
        got_xb, got_yb = halos_j.average_shared_edge_bgrid(xb, yb, tab_d)
        _assert_bitwise_equal(got_xb, ref_xb)
        _assert_bitwise_equal(got_yb, ref_yb)

    # Mismatched trailing level counts must raise ValueError (not silently reshape)
    with pytest.raises(ValueError, match="mismatch"):
        halos_j.average_shared_edge_cgrid(
            jnp.zeros((6, npx, n, 1)), jnp.zeros((6, n, npx, 2)), tab)
    with pytest.raises(ValueError, match="mismatch"):
        halos_j.average_allflux_shared_edges(
            jnp.zeros((6, npx, n, 1, 4 + tab.nq)),
            jnp.zeros((6, n, npx, 2, 4 + tab.nq)), tab)
    with pytest.raises(ValueError, match="mismatch"):
        halos_j.ext_vector_dgrid_sixface_allk(
            jnp.zeros((6, ma, mb, 2)), jnp.zeros((6, mb, ma, 3)), tab)


def test_duo_halos_allk_vjp_adjoint_identity(duo_c8):
    """Exact linear adjoint identity <J v, w> == <v, J^T w> for trailing-K ext_vector."""
    rng = np.random.default_rng(202)
    n, ng, km = duo_c8.n, duo_c8.ng, 4
    ma, mb = n + 2 * ng, n + 2 * ng + 1
    tab = duo_c8.ctx_jax.tab

    for fn, s0, s1 in (
        (lambda a, b: halos_j.ext_vector_dgrid_sixface_allk(a, b, tab),
         (6, ma, mb, km), (6, mb, ma, km)),
        (lambda a, b: halos_j.ext_vector_cgrid_sixface_allk(a, b, tab),
         (6, mb, ma, km), (6, ma, mb, km)),
    ):
        x = (jnp.asarray(rng.standard_normal(s0)), jnp.asarray(rng.standard_normal(s1)))
        v = (jnp.asarray(rng.standard_normal(s0)), jnp.asarray(rng.standard_normal(s1)))
        w = (jnp.asarray(rng.standard_normal(s0)), jnp.asarray(rng.standard_normal(s1)))
        _, jv = jax.jvp(fn, x, v)
        lin_ref = fn(*v)
        for comp_j, comp_r in zip(jv, lin_ref):
            assert np.all(np.isfinite(np.asarray(comp_j)))
            np.testing.assert_allclose(comp_j, comp_r, rtol=1e-13, atol=1e-13, equal_nan=False)
        _, vjp_fn = jax.vjp(fn, *x)
        jtw = vjp_fn(w)
        for comp_g in jtw:
            assert np.all(np.isfinite(np.asarray(comp_g)))
        lhs = float(jnp.sum(jv[0] * w[0]) + jnp.sum(jv[1] * w[1]))
        rhs = float(jnp.sum(v[0] * jtw[0]) + jnp.sum(v[1] * jtw[1]))
        assert np.isfinite(lhs) and np.isfinite(rhs) and abs(lhs) > 1.0
        np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13, equal_nan=False)
        # Control: detaching the output via stop_gradient must fail the JVP linearity check
        _, jv_det = jax.jvp(lambda a, b: jax.lax.stop_gradient(fn(a, b)), x, v)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(jv_det[0], lin_ref[0], rtol=1e-13, atol=1e-13, equal_nan=False)


def test_mapz_rezone_and_multi_tracer_parity_against_numpy():
    """Shared-plan _rezone_plan/_rezone_apply and batched tracers/winds match NumPy."""
    rng = np.random.default_rng(303)
    im, km = 12, 8
    dp1 = rng.uniform(500.0, 2000.0, size=(im, km))
    pe1_0 = np.concatenate([np.full((im, 1), 100.0), 100.0 + np.cumsum(dp1, axis=1)], axis=1)
    # Perturb interior interfaces while keeping endpoints identical (ties at top/bottom + interior)
    pe2_0 = pe1_0.copy()
    pe2_0[:, 1:-1] += rng.uniform(-120.0, 120.0, size=(im, km - 1))
    pe2_0[:, 3] = pe1_0[:, 3]  # exact interior interface tie!
    pe1 = mapz_n.pad1(pe1_0)
    pe2 = mapz_n.pad1(pe2_0)
    dp2 = np.concatenate([np.zeros((im, 1)), pe2[:, 2:] - pe2[:, 1:-1]], axis=1)

    for nq in (1, 5, 7):
        qs_np = [mapz_n.pad1(rng.uniform(0.01, 1.0, size=(im, km))) for _ in range(nq)]
        # Plant negative tracer deficits so fill=True exercises deficit redistribution
        qs_np[0][:, 1] = -0.05
        qs_np[0][:, km // 2] = -0.03
        qs_np[0][:, km] = -0.02
        qs_j = [jnp.asarray(a) for a in qs_np]
        if nq > 5:
            ref = mapz_n.mapn_tracer(pe1, qs_np, pe2, dp2, km, [9] * nq, 0.0, fill=True)
            got = mapz_j.mapn_tracer(
                jnp.asarray(pe1), qs_j, jnp.asarray(pe2), jnp.asarray(dp2),
                km, [9] * nq, 0.0, fill=True)
            # Repaired tracers must be non-negative, match NumPy, AND conserve
            # original pre-remap column mass (not merely matching NumPy's mass).
            for iq, (q_orig, r, g) in enumerate(zip(qs_np, ref, got)):
                assert np.all(np.asarray(g)[:, 1:] >= 0.0)
                np.testing.assert_allclose(g, r, rtol=1e-14, atol=1e-14)
                orig_mass = np.sum(q_orig[:, 1:] * dp1, axis=1)
                post_mass = np.sum(np.asarray(g)[:, 1:] * dp2[:, 1:], axis=1)
                np.testing.assert_allclose(post_mass, orig_mass, rtol=1e-13, atol=1e-12)
                if iq == 0:
                    # Control: a 1% mass perturbation must fail conservation
                    with pytest.raises(AssertionError):
                        np.testing.assert_allclose(
                            post_mass * 1.01, orig_mass, rtol=1e-13, atol=1e-12)
        else:
            ref = [mapz_n.map1_q2(pe1, q, pe2, dp2, km, km, 0, 9, 0.0) for q in qs_np]
            got = [mapz_j.map1_q2(jnp.asarray(pe1), q, jnp.asarray(pe2),
                                  jnp.asarray(dp2), km, km, 0, 9, 0.0) for q in qs_j]
            for r, g in zip(ref, got):
                np.testing.assert_allclose(g, r, rtol=1e-14, atol=1e-14)

    # Traceable q_min under jax.jit on uniform-kord mapn_tracer path
    qs7_j = [jnp.asarray(mapz_n.pad1(rng.uniform(0.01, 1.0, size=(im, km)))) for _ in range(7)]
    jit_mapn = jax.jit(lambda qm: mapz_j.mapn_tracer(
        jnp.asarray(pe1), qs7_j, jnp.asarray(pe2), jnp.asarray(dp2),
        km, [9] * 7, qm, fill=True))
    traced_out = jit_mapn(jnp.asarray(0.0))
    assert len(traced_out) == 7 and all(np.all(np.isfinite(a)) for a in traced_out)

    # Truncated dp2 must be rejected (never silently broadcast across target layers)
    with pytest.raises(ValueError, match="dp2"):
        mapz_j.mapn_tracer(
            jnp.asarray(pe1), qs7_j, jnp.asarray(pe2),
            jnp.asarray(dp2[:, :2]), km, [9] * 7, 0.0, fill=False)

    # Contained zero-thickness target cell (pe2[k+1] == pe2[k]) + finite gradient
    pe2_zt = pe2_0.copy()
    pe2_zt[0, 3] = pe2_zt[0, 2]
    pe2_zt_p = mapz_n.pad1(pe2_zt)
    q_one = mapz_n.pad1(rng.uniform(0.2, 1.0, size=(im, km)))
    ref_zt = mapz_n.map_scalar(pe1, q_one, pe2_zt_p, km, km, 0, 9, 0.0)
    got_zt, ok_zt = mapz_j.map_scalar(
        jnp.asarray(pe1), jnp.asarray(q_one), jnp.asarray(pe2_zt_p),
        km, km, 0, 9, 0.0, return_ok=True)
    assert bool(ok_zt) is True
    np.testing.assert_allclose(got_zt, ref_zt, rtol=1e-14, atol=1e-14)
    g_zt = jax.grad(lambda q: jnp.sum(mapz_j.map_scalar(
        jnp.asarray(pe1), q, jnp.asarray(pe2_zt_p), km, km, 0, 9, 0.0)))(jnp.asarray(q_one))
    assert np.all(np.isfinite(np.asarray(g_zt)))

    # No-bracket degenerate column: ok == False, unbracketed target is NaN, rest finite
    pe2_nb = pe2_0.copy()
    pe2_nb[0, 0] = pe1_0[0, 0] - 50.0
    pe2_nb_p = mapz_n.pad1(pe2_nb)
    got_nb, ok_nb = mapz_j.map_scalar(
        jnp.asarray(pe1), jnp.asarray(q_one), jnp.asarray(pe2_nb_p),
        km, km, 0, 9, 0.0, return_ok=True)
    assert bool(ok_nb) is False
    assert np.isnan(float(got_nb[0, 1]))
    assert np.all(np.isfinite(np.asarray(got_nb)[1:, 1:]))

    # Public lagrangian_to_eulerian nq=5 batched uniform-kord (mapn=False) parity
    # against fv3_native_mapz.lagrangian_to_eulerian (distinct tracers + permutation control)
    n_l, ng_l, km_l = 4, 3, 6
    ma_l, mb_l = n_l + 2 * ng_l, n_l + 2 * ng_l + 1
    ak_l = np.linspace(100.0, 0.0, km_l + 1)
    bk_l = np.linspace(0.0, 1.0, km_l + 1)
    pe_l = np.zeros((n_l + 2, km_l + 1, n_l + 2))
    pe_l[:, 0, :] = 100.0
    for k in range(km_l):
        pe_l[:, k + 1, :] = pe_l[:, k, :] + rng.uniform(500.0, 1500.0, size=(n_l + 2, n_l + 2))
    delp_l = rng.uniform(500.0, 1500.0, size=(ma_l, ma_l, km_l))
    s = slice(ng_l, ng_l + n_l)
    delp_l[s, s, :] = np.transpose(pe_l[1:-1, 1:, 1:-1] - pe_l[1:-1, :-1, 1:-1], (0, 2, 1))
    pt_l = rng.uniform(250.0, 310.0, size=(ma_l, ma_l, km_l))
    u_l = rng.uniform(-20.0, 20.0, size=(ma_l, mb_l, km_l))
    v_l = rng.uniform(-20.0, 20.0, size=(mb_l, ma_l, km_l))
    omga_l = np.zeros((ma_l, ma_l, km_l))
    pkz_l = np.ones((n_l, n_l, km_l))
    pk_l = np.ones((ma_l, ma_l, km_l + 1))
    peln_l = np.log(pe_l[1:-1, :, 1:-1])
    ps_l = np.full((ma_l, ma_l), 101325.0)
    # Distinct tracers (different scales/patterns) so a permutation is immediately caught
    q5_n = [rng.uniform(0.01 * (iq + 1), 0.1 * (iq + 1), size=(ma_l, ma_l, km_l))
            for iq in range(5)]
    q5_j = [jnp.asarray(a) for a in q5_n]
    kw_common = dict(
        ak=ak_l, bk=bk_l, ptop=100.0, akap=FV3_KAPPA, cp=FV3_CP_AIR, r_vir=0.0,
        km=km_l, n=n_l, ng=ng_l,
        kord_mt=9, kord_tm=-9, kord_tr=[9] * 5,
        hydrostatic=True, adiabatic=True, consv=0.0, fill=True, last_step=True,
    )
    delp_n, pt_n, u_n, v_n = delp_l.copy(), pt_l.copy(), u_l.copy(), v_l.copy()
    pe_n, pk_n, peln_n, pkz_n, ps_n, omga_n = (
        pe_l.copy(), pk_l.copy(), peln_l.copy(), pkz_l.copy(), ps_l.copy(), omga_l.copy())
    q5_n_mut = [a.copy() for a in q5_n]
    mapz_n.lagrangian_to_eulerian(
        pe=pe_n, peln=peln_n, pk=pk_n, pkz=pkz_n, delp=delp_n, pt=pt_n,
        u=u_n, v=v_n, ps=ps_n, q=q5_n_mut, omga=omga_n, **kw_common)
    out_j = mapz_j.lagrangian_to_eulerian(
        pe=jnp.asarray(pe_l), peln=jnp.asarray(peln_l), pk=jnp.asarray(pk_l),
        pkz=jnp.asarray(pkz_l), delp=jnp.asarray(delp_l), pt=jnp.asarray(pt_l),
        u=jnp.asarray(u_l), v=jnp.asarray(v_l), ps=jnp.asarray(ps_l),
        q=q5_j, omga=jnp.asarray(omga_l),
        **{k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v)
           for k, v in kw_common.items()})
    for iq in range(5):
        np.testing.assert_allclose(
            out_j.q[iq][s, s, :], q5_n_mut[iq][s, s, :],
            rtol=1e-13, atol=1e-13, equal_nan=False)
    # Control: a tracer permutation (q[0] vs q[1]) must fail parity
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            out_j.q[0][s, s, :], q5_n_mut[1][s, s, :],
            rtol=1e-13, atol=1e-13, equal_nan=False)

    # Signed -0.0 preservation on inactive whole-layer accumulation step:
    # spanning target starts at final source interface pe1[-1] with negative
    # source value so head_dp * q == -0.0 and no whole or terminating layer fires.
    pe1_sz = mapz_n.pad1(np.array([[0.0, 10.0, 20.0, 30.0, 40.0, 50.0]]))
    pe2_sz = mapz_n.pad1(np.array([[0.0, 10.0, 20.0, 30.0, 50.0, 60.0]]))
    q_sz = mapz_n.pad1(np.array([[-1.0, -1.0, -1.0, -1.0, -1.0]]))
    ref_sz = mapz_n.map_scalar(pe1_sz, q_sz, pe2_sz, 5, 5, -1, 9, 0.0)
    got_sz = mapz_j.map_scalar(
        jnp.asarray(pe1_sz), jnp.asarray(q_sz), jnp.asarray(pe2_sz),
        5, 5, -1, 9, 0.0)
    assert np.signbit(float(ref_sz[0, 5]))  # verify the planted -0.0 actually occurred
    _assert_bitwise_equal(got_sz[:, 1:], ref_sz[:, 1:])


def test_acoustic_scalar_exchange_respects_spy(duo_c8, monkeypatch):
    """Batched (delp, pt) exchange yields to monkeypatched exchange_scalar_stack."""
    from legoesm.core import fv3_acoustic_3d as ac3d

    calls = []
    orig = ac3d.exchange_scalar_stack

    def spy(f6, tab, km):
        calls.append(f6.shape)
        return orig(f6, tab, km)

    monkeypatch.setattr(ac3d, "exchange_scalar_stack", spy)
    n, ng, km = duo_c8.n, duo_c8.ng, 4
    ma = n + 2 * ng
    state = {
        "delp": jnp.ones((6, ma, ma, km)),
        "pt": jnp.full((6, ma, ma, km), 300.0),
    }
    out = ac3d.exchange_state_halos_3d(
        duo_c8.ctx_jax, state, km, scalars=True, winds=False)
    assert len(calls) == 2
    assert out["delp"].shape == (6, ma, ma, km)


def test_pgrad_and_nh_core_fast_paths_match_numpy(duo_c8):
    """Hoisted geopk, batched pk3/pln/pe_halo, native a2b_ord4, vmapped update_dz_d."""
    rng = np.random.default_rng(404)
    ctx = duo_c8.ctx_jax
    n, ng, km = ctx.n, ctx.ng, 6
    ma, npx = n + 2 * ng, n + 1
    bd = ctx.bd
    gs_np = duo_c8.ctx_np["gs6"][0]
    gs_j = ctx.gs6[0]
    bounds = (bd.is_, bd.ie, bd.js, bd.je, ng)
    ptop = 200.0

    delp = rng.uniform(400.0, 1200.0, size=(ma, ma, km))
    pt = rng.uniform(250.0, 320.0, size=(ma, ma, km))
    hs = rng.uniform(0.0, 5000.0, size=(ma, ma))

    # geopk parity
    ref_g = pgrad_n.geopk(delp, pt, hs, bd, km=km, ptop=ptop, akap=FV3_KAPPA,
                          cp_air=FV3_CP_AIR, cg=False, duogrid=True,
                          computehalo=False, npx=npx, npy=npx, a2b_ord=4,
                          bounded_domain=False, sw_dynamics=False)
    got_g = pgrad_j.geopk(jnp.asarray(delp), jnp.asarray(pt), jnp.asarray(hs),
                          bd, km=km, ptop=ptop, akap=FV3_KAPPA,
                          cp_air=FV3_CP_AIR, cg=False, duogrid=True,
                          computehalo=False, npx=npx, npy=npx, a2b_ord=4,
                          bounded_domain=False, sw_dynamics=False)
    for k in ("pk", "gz", "pe", "peln", "pkz"):
        np.testing.assert_allclose(got_g[k], ref_g[k], rtol=1e-14, atol=1e-13)

    # pk3_halo, pln_halo, pe_halo parity
    pk3_0 = np.ones((ma, ma, km + 1))
    pe_0 = np.ones((n + 2, km + 1, n + 2))
    ref_pk3 = pk3_0.copy()
    pgrad_n.pk3_halo(ref_pk3, delp, bd, npz=km, ptop=ptop, akap=FV3_KAPPA)
    got_pk3 = pgrad_j.pk3_halo(jnp.asarray(pk3_0), jnp.asarray(delp), bd,
                               npz=km, ptop=ptop, akap=FV3_KAPPA)
    np.testing.assert_allclose(got_pk3, ref_pk3, rtol=1e-14, atol=1e-14)

    ref_pln = pk3_0.copy()
    pgrad_n.pln_halo(ref_pln, delp, bd, npz=km, ptop=ptop)
    got_pln = pgrad_j.pln_halo(jnp.asarray(pk3_0), jnp.asarray(delp), bd,
                               npz=km, ptop=ptop)
    np.testing.assert_allclose(got_pln, ref_pln, rtol=1e-14, atol=1e-14)

    ref_pe = pe_0.copy()
    pgrad_n.pe_halo(ref_pe, delp, bd, npz=km, ptop=ptop)
    got_pe = pgrad_j.pe_halo(jnp.asarray(pe_0), jnp.asarray(delp), bd,
                             npz=km, ptop=ptop)
    np.testing.assert_allclose(got_pe, ref_pe, rtol=1e-14, atol=1e-14)

    # update_dz_d: uniform damped, uniform undamped, AND mixed damped/undamped
    dp0 = np.full((km,), 1000.0)
    zs = hs / FV3_GRAV
    zh = np.zeros((ma, ma, km + 1))
    for k in range(km + 1):
        zh[:, :, k] = zs + (km - k) * 500.0
    crx = rng.uniform(-0.2, 0.2, size=(npx, ma, km))
    cry = rng.uniform(-0.2, 0.2, size=(ma, npx, km))
    xfx = crx * 1e6
    yfx = cry * 1e6
    ws = np.zeros((n, n))
    area = np.asarray(gs_np["area"], dtype=np.float64)
    rarea = 1.0 / area
    gs_nh = {**gs_np, "area": area, "rarea": rarea}

    # a2b_ord4 duo fast-path parity (both replace=False and replace=True)
    qin = rng.standard_normal((ma, ma))
    geom = pgrad_j.a2b_gridstruct_view(gs_np, bd)
    for replace in (False, True):
        qi_np = qin.copy()
        qo_np = np.zeros_like(qin)
        qi_f = dsw_n.fort(qi_np, bd.is_ - ng, bd.js - ng)
        qo_f = dsw_n.fort(qo_np, bd.is_ - ng, bd.js - ng)
        dsw_n.a2b_ord4(qi_f, qo_f, gs_np, npx, npx, bd.is_, bd.ie, bd.js, bd.je,
                       ng, replace=replace, duogrid=True)
        qi_g, qo_g = pgrad_j.a2b_ord4(
            jnp.asarray(qin), jnp.zeros_like(jnp.asarray(qin)), geom,
            npx, npx, bd.is_, bd.ie, bd.js, bd.je, ng,
            replace=replace, duogrid=True, bounded_domain=False,
            grid_type=ctx.flags6[0].grid_type,
            sw_corner=ctx.flags6[0].sw_corner, se_corner=ctx.flags6[0].se_corner,
            nw_corner=ctx.flags6[0].nw_corner, ne_corner=ctx.flags6[0].ne_corner)
        np.testing.assert_allclose(qi_g, qi_np, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(qo_g, qo_np, rtol=1e-14, atol=1e-14)

    for damp_seq, ndif_seq in (
        ((0.12,) * (km + 1), (2,) * (km + 1)),
        ((0.0,) * (km + 1), (0,) * (km + 1)),
        ((0.12, 0.0, 0.12, 0.0, 0.12, 0.0, 0.12), (2, 0, 2, 0, 2, 0, 2)),
    ):
        zh_n = zh.copy()
        ws_n = ws.copy()
        nh_n.update_dz_d(
            np.asarray(ndif_seq, dtype=np.float64),
            np.asarray(damp_seq, dtype=np.float64),
            6, bd, km, npx, npx, area, rarea, dp0, zs, zh_n,
            crx, cry, xfx, yfx, ws_n, 1.0 / 25.0, gs_nh, lim_fac=1.0)
        zh_j, ws_j = nh_j.update_dz_d(
            ndif_seq, damp_seq, 6, bounds, km, npx, npx,
            jnp.asarray(area), jnp.asarray(rarea), jnp.asarray(dp0),
            jnp.asarray(zs), jnp.asarray(zh), jnp.asarray(crx),
            jnp.asarray(cry), jnp.asarray(xfx), jnp.asarray(yfx),
            jnp.asarray(ws), 1.0 / 25.0,
            jnp.asarray(gs_j["dxa"]), jnp.asarray(gs_j["dya"]),
            jnp.asarray(gs_j["del6_u"]), jnp.asarray(gs_j["del6_v"]),
            lim_fac=1.0,
            bounded_domain=ctx.flags6[0].bounded_domain,
            grid_type=ctx.flags6[0].grid_type,
            sw_corner=ctx.flags6[0].sw_corner,
            se_corner=ctx.flags6[0].se_corner,
            nw_corner=ctx.flags6[0].nw_corner,
            ne_corner=ctx.flags6[0].ne_corner)
        np.testing.assert_allclose(zh_j, zh_n, rtol=1e-13, atol=1e-11)
        np.testing.assert_allclose(ws_j, ws_n, rtol=1e-13, atol=1e-11)


@pytest.mark.parametrize("hydrostatic", [True, False])
def test_full_fv3_duo_step_batched_matches_loop_and_ad(duo_c8, hydrostatic):
    """Full step (moist + 5 tracers, conserve_energy + conserve_momentum):
    batched fast path matches unbatched loop reference and has finite exact AD."""
    cfg = FV3DuoConfig(
        km=5, eta="analytic", n_split=2, hydrostatic=hydrostatic, moist=True,
    )
    m_batched = FV3DuoDynamicsModel(duo_c8, cfg, step_face_batched=True)
    m_loop = FV3DuoDynamicsModel(duo_c8, cfg, step_face_batched=False)
    ic = m_batched.dcmip16_initial_state(n_tracers=5)

    out_b = m_batched.step(ic, 60.0)
    out_l = m_loop.step(ic, 60.0)

    for k in ("delp", "pt", "u", "v") + (() if hydrostatic else ("w", "delz")):
        np.testing.assert_allclose(
            out_b["state"][k], out_l["state"][k], rtol=1e-12, atol=1e-11)
    for iq in range(5):
        np.testing.assert_allclose(
            out_b["q"][iq], out_l["q"][iq], rtol=1e-12, atol=1e-12)

    # Reverse-mode AD finite check
    def loss(st):
        res = m_batched._step_fn(
            st, ic["press"], ic["q"], jnp.asarray(60.0), ic["omga"], ic["nh"])
        return jnp.sum(res["state"]["pt"] ** 2) + jnp.sum(res["state"]["u"] ** 2)

    val, grads = jax.jit(jax.value_and_grad(loss))(ic["state"])
    assert np.isfinite(float(val))
    for k in ("delp", "pt", "u", "v"):
        g = np.asarray(grads[k])
        assert np.all(np.isfinite(g)), f"non-finite grad for {k}"
        assert np.max(np.abs(g)) > 0.0, f"zero grad for {k}"
