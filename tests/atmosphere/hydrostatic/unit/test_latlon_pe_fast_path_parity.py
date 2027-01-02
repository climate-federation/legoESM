"""Parity, conservation, dtype, and AD tests for lat-lon C-grid PE fast paths.

Pins every algebraic, pole-slicing, and single-pass optimization across
``polar_filter.py``, ``operators_fv_latlon_3d.py``, ``primitive_eq_generic.py``,
and ``primitive_eq_latlon_cgrid.py`` against independent unfused references:

1. ``fourier_filter`` / ``fourier_filter_3d`` pole-only & contiguous-axis paths
   vs full-grid ``rfft/irfft`` across symmetric, single-hemisphere, all-ones,
   and non-monotone masks, mixed fp32/fp64 dtypes, and ``jax.grad`` w.r.t.
   both field and mask.
2. ``polar_band_limit_heat`` zonal-mean & pole-slicing fast path vs the
   independent 3-FFT reference over zonally varying ``dp`` (local and mock
   2-D lon-gather context), verifying exact row-heat conservation and AD.
3. ``cgrid_fv_flux_divergence_latlon_multi_3d`` vs per-tracer
   ``cgrid_fv_flux_divergence_latlon_3d`` in both local and batched-halo paths
   (fp64 + fp32, primal + ``jax.grad``).
4. Closed-form ``latlon_frictional_heating`` (with/without ``ke_weights``) vs
   ``jax.jvp(latlon_trisk_kinetic_energy)`` (primal + ``jax.grad``).
5. Single-pass ``return_damping=True`` in ``cgrid_latlon_pe_tendencies``
   (``as83`` and ``legacy``, all four damping terms active) vs separate
   ``latlon_dissipation``, plus fallback when ``cgrid_latlon_pe_tendencies``
   is monkeypatched without ``return_damping``.
6. End-to-end production ``as83`` moist (5 tracers) + polar filter + ``div4``
   + frictional heating + ``tracer_mass_weighted_rk`` step: dry mass, tracer
   mass, energy closure, and central finite-difference AD parity.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as ll
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
from legoesm.core.conservation import dycore_column_energy
from legoesm.core.operators_fv_latlon_3d import (
    cgrid_fv_flux_divergence_latlon_3d,
    cgrid_fv_flux_divergence_latlon_multi_3d,
)
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.polar_filter import (
    compute_polar_filter_mask,
    fourier_filter,
    fourier_filter_3d,
    polar_filter_untouched_band,
    set_polar_filter_lon_gather,
)
from legoesm.grids.vertical import dp_from_hybrid, make_cam6_l32_levels


@pytest.fixture(autouse=True)
def _fp64_policy():
    orig = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(orig)


def _ref_rfft_2d(x, mask, n_lon):
    return jnp.fft.irfft(jnp.fft.rfft(x, axis=-1) * mask, n=n_lon, axis=-1)


def _ref_rfft_3d(x, mask, n_lon):
    return jnp.fft.irfft(jnp.fft.rfft(x, axis=1) * mask[:, :, None], n=n_lon, axis=1)


@pytest.mark.parametrize("mask_kind", ["sym_35", "south_only", "north_only", "all_ones", "non_monotone"])
@pytest.mark.parametrize("field_dtype,mask_dtype", [
    (jnp.float64, jnp.float32),
    (jnp.float32, jnp.float32),
    (jnp.float32, jnp.float64),
])
def test_fourier_filter_pole_slice_and_dtypes_match_full_rfft(mask_kind, field_dtype, mask_dtype):
    grid = create_latlon_grid(n_lat=16, radius=constants.R_earth, omega=constants.Omega)
    n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, 4
    base_mask = compute_polar_filter_mask(grid, dt=900.0, cutoff_lat_deg=35.9041)
    ones_mask = jnp.ones_like(base_mask)
    if mask_kind == "sym_35":
        mask = base_mask
    elif mask_kind == "south_only":
        mask = ones_mask.at[:4].set(base_mask[:4])
    elif mask_kind == "north_only":
        mask = ones_mask.at[-4:].set(base_mask[-4:])
    elif mask_kind == "all_ones":
        mask = ones_mask
    else:
        mask = ones_mask.at[6:10].set(base_mask[:4])
        assert polar_filter_untouched_band(mask) is None
    mask = mask.astype(mask_dtype)

    rng = np.random.default_rng(11)
    x2 = jnp.asarray(rng.standard_normal((n_lat, n_lon)), dtype=field_dtype)
    x3 = jnp.asarray(rng.standard_normal((n_lat, n_lon, nlev)), dtype=field_dtype)

    got2 = fourier_filter(x2, grid, mask)
    ref2 = _ref_rfft_2d(x2, mask, n_lon)
    assert got2.dtype == ref2.dtype
    tol = 1e-5 if field_dtype == jnp.float32 else 1e-13
    np.testing.assert_allclose(np.asarray(got2), np.asarray(ref2), rtol=tol, atol=tol)

    got3 = fourier_filter_3d(x3, grid, mask)
    ref3 = _ref_rfft_3d(x3, mask, n_lon)
    assert got3.dtype == ref3.dtype
    np.testing.assert_allclose(np.asarray(got3), np.asarray(ref3), rtol=tol, atol=tol)


def test_fourier_filter_grad_wrt_field_and_mask():
    grid = create_latlon_grid(n_lat=16, radius=constants.R_earth, omega=constants.Omega)
    mask = compute_polar_filter_mask(grid, dt=900.0, cutoff_lat_deg=35.9041).astype(jnp.float64)
    rng = np.random.default_rng(23)
    x2 = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon)), dtype=jnp.float64)
    x3 = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 4)), dtype=jnp.float64)
    w2 = jnp.asarray(rng.standard_normal(x2.shape), dtype=jnp.float64)
    w3 = jnp.asarray(rng.standard_normal(x3.shape), dtype=jnp.float64)

    # Differentiating w.r.t. BOTH field and mask (mask is a Tracer!).
    g2_got = jax.grad(lambda x, m: jnp.sum(fourier_filter(x, grid, m) * w2), argnums=(0, 1))(x2, mask)
    g2_ref = jax.grad(lambda x, m: jnp.sum(_ref_rfft_2d(x, m, grid.n_lon) * w2), argnums=(0, 1))(x2, mask)
    for g, r in zip(g2_got, g2_ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-13, atol=1e-13)

    g3_got = jax.grad(lambda x, m: jnp.sum(fourier_filter_3d(x, grid, m) * w3), argnums=(0, 1))(x3, mask)
    g3_ref = jax.grad(lambda x, m: jnp.sum(_ref_rfft_3d(x, m, grid.n_lon) * w3), argnums=(0, 1))(x3, mask)
    for g, r in zip(g3_got, g3_ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-13, atol=1e-13)

    # Differentiating w.r.t. field ONLY (mask is concrete -> exercises pole-slice VJP!).
    gx3_got = jax.grad(lambda x: jnp.sum(fourier_filter_3d(x, grid, mask) * w3))(x3)
    gx3_ref = jax.grad(lambda x: jnp.sum(_ref_rfft_3d(x, mask, grid.n_lon) * w3))(x3)
    np.testing.assert_allclose(np.asarray(gx3_got), np.asarray(gx3_ref), rtol=1e-13, atol=1e-13)


def test_polar_band_limit_heat_matches_3fft_reference_and_lon_gather():
    grid = create_latlon_grid(n_lat=16, radius=constants.R_earth, omega=constants.Omega)
    mask = compute_polar_filter_mask(grid, dt=900.0, cutoff_lat_deg=35.9041)
    rng = np.random.default_rng(31)
    H = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 4)), dtype=jnp.float64)
    # Zonally varying dp (simulating terrain).
    dp = jnp.asarray(1e4 * (1.0 + 0.25 * rng.random(H.shape)), dtype=jnp.float64)

    def ref_3fft(h_in, d_in):
        F = _ref_rfft_3d(h_in, mask, grid.n_lon)
        m0 = jnp.zeros_like(mask).at[:, 0].set(1.0)
        return F + _ref_rfft_3d(d_in * (h_in - F), m0, grid.n_lon) / _ref_rfft_3d(d_in, m0, grid.n_lon)

    got = ll.polar_band_limit_heat(H, dp, grid, mask)
    ref = ref_3fft(H, dp)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-13, atol=1e-13)
    # Exact row-level heat conservation.
    np.testing.assert_allclose(
        np.asarray(jnp.sum(dp * got, axis=1)),
        np.asarray(jnp.sum(dp * H, axis=1)),
        rtol=1e-13,
        atol=1e-10,
    )
    # AD parity.
    w = jnp.asarray(rng.standard_normal(H.shape), dtype=jnp.float64)
    g_got = jax.grad(lambda h, d: jnp.sum(ll.polar_band_limit_heat(h, d, grid, mask) * w), argnums=(0, 1))(H, dp)
    g_ref = jax.grad(lambda h, d: jnp.sum(ref_3fft(h, d) * w), argnums=(0, 1))(H, dp)
    for g, r in zip(g_got, g_ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-12, atol=1e-12)

    # Also test the 2-D lon-gather context path with a gather whose native
    # transpose raises (proving self_adjoint_vjp=True never calls gather's VJP).
    @jax.custom_vjp
    def _no_transpose_gather(x):
        return x

    def _ntg_fwd(x):
        return x, None

    def _ntg_bwd(_, ct):
        raise RuntimeError("native gather transpose must not be invoked when self_adjoint_vjp=True")

    _no_transpose_gather.defvjp(_ntg_fwd, _ntg_bwd)

    try:
        set_polar_filter_lon_gather(_no_transpose_gather, lambda x: x, self_adjoint_vjp=True)
        got_ctx = ll.polar_band_limit_heat(H, dp, grid, mask)
        np.testing.assert_allclose(np.asarray(got_ctx), np.asarray(ref), rtol=1e-13, atol=1e-13)
        g_ctx = jax.grad(lambda h, d: jnp.sum(ll.polar_band_limit_heat(h, d, grid, mask) * w), argnums=(0, 1))(H, dp)
        for g, r in zip(g_ctx, g_ref):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-12, atol=1e-12)
    finally:
        set_polar_filter_lon_gather(None, None)

    # All-identity mask with fp32 H/mask and fp64 dp must preserve promoted fp64 dtype.
    ones_mask32 = jnp.ones_like(mask, dtype=jnp.float32)
    got_id = ll.polar_band_limit_heat(H.astype(jnp.float32), dp.astype(jnp.float64), grid, ones_mask32)
    assert got_id.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(got_id), np.asarray(H.astype(jnp.float32).astype(jnp.float64)), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("use_fp32", [False, True])
def test_cgrid_fv_flux_divergence_multi_matches_single_and_ad(use_fp32, monkeypatch):
    if use_fp32:
        set_policy(PrecisionPolicy.fp32())
    dt = jnp.float32 if use_fp32 else jnp.float64
    grid = create_latlon_grid(n_lat=12, radius=constants.R_earth, omega=constants.Omega)
    rng = np.random.default_rng(7)
    u = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon + 1, 4)), dtype=dt)
    v = jnp.asarray(rng.standard_normal((grid.n_lat + 1, grid.n_lon, 4)), dtype=dt)
    qs = tuple(
        jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 4)), dtype=dt)
        for _ in range(4)
    )
    refs = tuple(cgrid_fv_flux_divergence_latlon_3d(q, u, v, grid) for q in qs)
    rtol = 1e-5 if use_fp32 else 1e-13

    def _assert_scaled_close(gots):
        for g, r in zip(gots, refs):
            scale = float(jnp.max(jnp.abs(r)))
            assert scale > 1e-8
            np.testing.assert_allclose(
                np.asarray(g), np.asarray(r), rtol=rtol, atol=rtol * scale,
            )

    # Local halo backend path.
    gots_local = cgrid_fv_flux_divergence_latlon_multi_3d(qs, u, v, grid)
    _assert_scaled_close(gots_local)
    # Planted sensitivity check: a 1% perturbation must exceed the scaled tolerance.
    with pytest.raises(AssertionError):
        _assert_scaled_close((gots_local[0] * 1.01, *gots_local[1:]))

    # Distributed batched-halo path (mock non-local backend label while keeping local pad).
    import legoesm.core.operators_fv_latlon_3d as op3d
    monkeypatch.setattr(op3d, "get_halo_backend", lambda: "spmd_mock")
    gots_dist = cgrid_fv_flux_divergence_latlon_multi_3d(qs, u, v, grid)
    _assert_scaled_close(gots_dist)

    if not use_fp32:
        # Distinct per-tracer cotangent weights so tracer-axis mixups cannot cancel.
        ws = tuple(
            jnp.asarray(rng.standard_normal(qs[0].shape), dtype=jnp.float64)
            for _ in range(len(qs))
        )

        def loss_multi(q_tuple, uf, vf):
            outs = cgrid_fv_flux_divergence_latlon_multi_3d(q_tuple, uf, vf, grid)
            return sum(jnp.sum(o * w) for o, w in zip(outs, ws))

        def loss_ref(q_tuple, uf, vf):
            outs = tuple(cgrid_fv_flux_divergence_latlon_3d(q, uf, vf, grid) for q in q_tuple)
            return sum(jnp.sum(o * w) for o, w in zip(outs, ws))

        # Distributed batched-halo AD parity (mocked backend still active).
        gm_dist = jax.grad(loss_multi, argnums=(0, 1, 2))(qs, u, v)
        monkeypatch.undo()
        gr = jax.grad(loss_ref, argnums=(0, 1, 2))(qs, u, v)
        for a, b in zip(jax.tree.leaves(gm_dist), jax.tree.leaves(gr)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-12)
        # Local halo AD parity.
        gm_local = jax.grad(loss_multi, argnums=(0, 1, 2))(qs, u, v)
        for a, b in zip(jax.tree.leaves(gm_local), jax.tree.leaves(gr)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-12)

        # Direct heterogeneous-dtype call (fp32 + fp64) must agree across local and distributed paths.
        het_qs = (qs[0].astype(jnp.float32), qs[1])
        het_local = cgrid_fv_flux_divergence_latlon_multi_3d(het_qs, u, v, grid)
        monkeypatch.setattr(op3d, "get_halo_backend", lambda: "spmd_mock")
        het_dist = cgrid_fv_flux_divergence_latlon_multi_3d(het_qs, u, v, grid)
        monkeypatch.undo()
        het_ref0 = cgrid_fv_flux_divergence_latlon_3d(het_qs[0].astype(jnp.float64), u, v, grid)
        for got_h in (het_local[0], het_dist[0]):
            assert got_h.dtype == jnp.float64
            scale_h = float(jnp.max(jnp.abs(het_ref0)))
            np.testing.assert_allclose(
                np.asarray(got_h), np.asarray(het_ref0),
                rtol=1e-13, atol=1e-13 * scale_h,
            )


def test_latlon_tracer_tendencies_mixed_dtype_promotes_dp_division():
    """fp32 dp with fp64 tracers must promote dp before dividing so dp*dq closes
    tracer mass to fp64 roundoff (both horizontal PPM and vertical SB)."""
    grid = create_latlon_grid(n_lat=12, radius=constants.R_earth, omega=constants.Omega)
    hybrid = make_cam6_l32_levels()
    st = ll.hydrostatic_to_cgrid(baroclinic_wave_init_latlon(grid, hybrid), grid)
    rng = np.random.default_rng(13)
    # Spatially varying fp32 p_s -> spatially varying fp32 dp; fp64 tracers/winds.
    ps32 = (st.p_s * (1.0 + 0.05 * jnp.cos(grid.lat2d) * jnp.sin(2.0 * grid.lon2d))).astype(jnp.float32)
    dp32 = dp_from_hybrid(hybrid, ps32).astype(jnp.float32)
    dp_u = ll.interp_cell_to_uface(dp32)
    dp_v = ll.interp_cell_to_vface_halo(dp32)
    u64, v64 = st.u.astype(jnp.float64), st.v.astype(jnp.float64)
    u_c, v_c = ll.face_to_cell_winds(u64, v64)
    u_m, v_m = dp_u.astype(jnp.float64) * u64, dp_v.astype(jnp.float64) * v64
    div_dp = ll.divergence_cgrid(u_m, v_m, grid)
    cumsum_dp = jnp.cumsum(div_dp, axis=-1)
    mf = ll.compute_mass_flux_from_cumsum(cumsum_dp, cumsum_dp[..., -1:], hybrid)
    tracers = {
        nm: jnp.asarray(1e-2 * (0.5 + rng.random(st.T.shape)), dtype=jnp.float64)
        for nm in ("q_v", "q_c")
    }
    cfg = ll.CGridLatLonPrimitiveEquationConfig(tracer_vertical_scheme="sb")
    tends = ll.latlon_tracer_tendencies(
        tracers, u64, v64, u_c, v_c, dp_u, dp_v, div_dp, dp32,
        mf, ps32, grid, hybrid, cfg, True, mass_flux_horiz=(u_m, v_m),
    )
    # Exact instantaneous mass-weighted integral: sum(area * (dp*dq + q*div_dp)) == 0
    # (for vertical SB, sum_k dp*vert_q + q*d(mdot) = 0; horizontal sum_col dp*horiz_q - q*div_dp = 0).
    # Compare directly against fp64-promoted dp reference.
    tends_ref = ll.latlon_tracer_tendencies(
        tracers, u64, v64, u_c, v_c, dp_u.astype(jnp.float64), dp_v.astype(jnp.float64),
        div_dp, dp32.astype(jnp.float64), mf, ps32.astype(jnp.float64), grid, hybrid, cfg, True,
        mass_flux_horiz=(u_m, v_m),
    )
    for nm in tracers:
        assert tends[nm].dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(tends[nm]), np.asarray(tends_ref[nm]), rtol=1e-13, atol=1e-15)

    # Heterogeneous tracer dtypes (fp32 q_v + fp64 q_c) must promote q_v to fp64
    # BEFORE PPM reconstruction and vertical differencing (matching common-fp64
    # promotion on both local and distributed backends).
    qv32 = tracers["q_v"].astype(jnp.float32)
    het_tracers = {"q_v": qv32, "q_c": tracers["q_c"]}
    common_fp64_tracers = {"q_v": qv32.astype(jnp.float64), "q_c": tracers["q_c"]}
    tends_het = ll.latlon_tracer_tendencies(
        het_tracers, u64, v64, u_c, v_c, dp_u, dp_v, div_dp, dp32,
        mf, ps32, grid, hybrid, cfg, True, mass_flux_horiz=(u_m, v_m),
    )
    tends_common = ll.latlon_tracer_tendencies(
        common_fp64_tracers, u64, v64, u_c, v_c, dp_u, dp_v, div_dp, dp32,
        mf, ps32, grid, hybrid, cfg, True, mass_flux_horiz=(u_m, v_m),
    )
    assert tends_het["q_v"].dtype == jnp.float64
    assert tends_het["q_c"].dtype == jnp.float64
    np.testing.assert_allclose(
        np.asarray(tends_het["q_v"]), np.asarray(tends_common["q_v"]),
        rtol=1e-13, atol=1e-15,
    )
    # Planted unpromoted control: reconstructing qv32 alone (without fp64 peer)
    # runs PPM/SB in fp32 and must diverge measurably from the promoted fp64 reference.
    tends_unpromoted = ll.latlon_tracer_tendencies(
        {"q_v": qv32}, u64, v64, u_c, v_c, dp_u, dp_v, div_dp, dp32,
        mf, ps32, grid, hybrid, cfg, True, mass_flux_horiz=(u_m, v_m),
    )
    scale_qv = float(jnp.max(jnp.abs(tends_common["q_v"])))
    diff_unpromoted = float(jnp.max(jnp.abs(tends_unpromoted["q_v"] - tends_common["q_v"])))
    assert diff_unpromoted / scale_qv > 1e-8

    # Unknown tracer_vertical_scheme must still raise on empty-tracer AS83 tendency.
    bad_cfg = ll.CGridLatLonPrimitiveEquationConfig(
        vertical_form="as83", tracer_vertical_scheme="bad_scheme",
    )
    with pytest.raises(ValueError, match="unknown tracer vertical scheme"):
        peg.cgrid_latlon_pe_tendencies(st, grid, hybrid, bad_cfg, vertical_form="as83")


def test_latlon_frictional_heating_closed_form_matches_jvp_and_ad():
    grid = create_latlon_grid(n_lat=12, radius=constants.R_earth, omega=constants.Omega)
    rng = np.random.default_rng(19)
    u = jnp.asarray(10.0 * rng.standard_normal((grid.n_lat, grid.n_lon + 1, 4)), dtype=jnp.float64)
    v = jnp.asarray(10.0 * rng.standard_normal((grid.n_lat + 1, grid.n_lon, 4)), dtype=jnp.float64)
    du = jnp.asarray(1e-3 * rng.standard_normal(u.shape), dtype=jnp.float64)
    dv = jnp.asarray(1e-3 * rng.standard_normal(v.shape), dtype=jnp.float64)

    A_u, A_v = ll.latlon_face_ke_weights(grid)
    area = jnp.asarray(grid.area)

    def ref_jvp(uu, vv, duu, dvv):
        _, dK = jax.jvp(
            lambda x, y: peg.latlon_trisk_kinetic_energy(x, y, A_u, A_v, area),
            (uu, vv),
            (duu, dvv),
        )
        return -dK / constants.c_pd

    got_auto = ll.latlon_frictional_heating(u, v, du, dv, grid)
    got_cached = ll.latlon_frictional_heating(u, v, du, dv, grid, ke_weights=(A_u, A_v))
    ref = ref_jvp(u, v, du, dv)
    np.testing.assert_allclose(np.asarray(got_auto), np.asarray(ref), rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(np.asarray(got_cached), np.asarray(ref), rtol=1e-14, atol=1e-16)

    w = jnp.asarray(rng.standard_normal(ref.shape), dtype=jnp.float64)
    g_got = jax.grad(lambda uu, vv, duu, dvv: jnp.sum(ll.latlon_frictional_heating(uu, vv, duu, dvv, grid, ke_weights=(A_u, A_v)) * w), argnums=(0, 1, 2, 3))(u, v, du, dv)
    g_ref = jax.grad(lambda uu, vv, duu, dvv: jnp.sum(ref_jvp(uu, vv, duu, dvv) * w), argnums=(0, 1, 2, 3))(u, v, du, dv)
    for g, r in zip(g_got, g_ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize("vform", ["as83", "legacy"])
def test_single_pass_return_damping_matches_separate_dissipation(vform):
    grid = create_latlon_grid(n_lat=12, radius=constants.R_earth, omega=constants.Omega)
    hybrid = make_cam6_l32_levels()
    st = ll.hydrostatic_to_cgrid(baroclinic_wave_init_latlon(grid, hybrid), grid)
    dt = 600.0
    cfg = ll.CGridLatLonPrimitiveEquationConfig(
        vertical_form=vform,
        use_polar_filter=True,
        polar_filter_cutoff_deg=35.9041,
        A_h=1e4,
        nu_del4=1e14,
        nu_div4_scale=0.5,
        sponge_coeff=1e-4,
        frictional_heating=False,
    )
    du, dv, dT, dps, dq, (D_u, D_v) = peg.cgrid_latlon_pe_tendencies(
        st, grid, hybrid, cfg, dt=dt, vertical_form=vform, return_damping=True,
    )
    du_ref, dv_ref, dT_ref, dps_ref, _ = peg.cgrid_latlon_pe_tendencies(
        st, grid, hybrid, cfg, dt=dt, vertical_form=vform, return_damping=False,
    )
    z_u, z_v, z_T = jnp.zeros_like(du_ref), jnp.zeros_like(dv_ref), jnp.zeros_like(st.T)
    D_u_ref, D_v_ref, _ = ll.latlon_dissipation(
        z_u, z_v, z_T, st.u, st.v, st.T, st.p_s, grid, hybrid, cfg, dt, True,
    )
    D_v_ref = ll.latlon_pole_bc(D_v_ref, cfg)
    for g, r in ((du, du_ref), (dv, dv_ref), (dT, dT_ref), (dps, dps_ref), (D_u, D_u_ref), (D_v, D_v_ref)):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-13, atol=1e-16)


def test_production_as83_moist_step_conservation_and_fd_ad():
    grid = create_latlon_grid(n_lat=12, radius=constants.R_earth, omega=constants.Omega)
    hybrid = make_cam6_l32_levels()
    st = ll.hydrostatic_to_cgrid(baroclinic_wave_init_latlon(grid, hybrid), grid)
    rng = np.random.default_rng(5)
    tracers = {
        nm: jnp.asarray((5e-3 if nm == "q_v" else 2e-5) * (0.5 + rng.random(st.T.shape)), dtype=jnp.float64)
        for nm in ("q_v", "q_c", "q_r", "q_i", "q_s")
    }
    st = st._replace(tracers=tracers)
    dt = 600.0
    cfg = ll.CGridLatLonPrimitiveEquationConfig(
        vertical_form="as83",
        use_polar_filter=True,
        polar_filter_cutoff_deg=35.9041,
        nu_div4_scale=1.0,
        frictional_heating=True,
        energy_fixer=True,
        fix_mass=True,
        tracer_mass_weighted_rk=True,
    )
    model = ll.CGridLatLonPrimitiveEquationModel(grid, hybrid, cfg, dt=dt)
    st1 = model.step(st, dt)

    # Exact dry air mass, per-tracer mass, and AS83 face-KE total energy conservation.
    m0 = float(model.compute_mass(st))
    m1 = float(model.compute_mass(st1))
    np.testing.assert_allclose(m1, m0, rtol=1e-13, atol=1e-6)
    dp0 = dp_from_hybrid(hybrid, st.p_s)
    dp1 = dp_from_hybrid(hybrid, st1.p_s)
    area3 = grid.area[..., None]
    for nm in tracers:
        q0 = float(jnp.sum(area3 * dp0 * st.tracers[nm]))
        q1 = float(jnp.sum(area3 * dp1 * st1.tracers[nm]))
        np.testing.assert_allclose(q1, q0, rtol=1e-12, atol=1e-12)

    A_u, A_v = ll.latlon_face_ke_weights(grid)
    area = jnp.asarray(grid.area, dtype=jnp.float64)

    def total_energy(s):
        dp_s = dp_from_hybrid(hybrid, s.p_s)
        ke_s = peg.latlon_trisk_kinetic_energy(s.u, s.v, A_u, A_v, area)
        return float(jnp.sum(area * dycore_column_energy(s.T, ke_s, dp_s, s.phis, s.p_s)))

    e0 = total_energy(st)
    e1 = total_energy(st1)
    assert abs(e1 - e0) / abs(e0) < 1e-13
    # Planted control: a 0.1 K temperature perturbation must fail the energy check.
    e_bad = total_energy(st1._replace(T=st1.T + 0.1))
    assert abs(e_bad - e0) / abs(e0) > 1e-4

    # Independent central finite-difference directional derivative check for full moist step.
    def loss(T_in):
        s_in = st._replace(T=T_in)
        out = model._step_cgrid(s_in, dt)[0]
        return (
            jnp.sum((out.T - st.T) ** 2)
            + jnp.sum((out.u - st.u) ** 2)
            + 1e4 * jnp.sum((out.tracers["q_v"] - st.tracers["q_v"]) ** 2)
        )

    val, g_ad = jax.value_and_grad(loss)(st.T)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(g_ad)))
    direction = jnp.asarray(rng.standard_normal(st.T.shape), dtype=jnp.float64)
    eps = 1e-4
    fd = (float(loss(st.T + eps * direction)) - float(loss(st.T - eps * direction))) / (2.0 * eps)
    ad = float(jnp.sum(g_ad * direction))
    assert abs(fd) > 1e-8
    np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-12)
