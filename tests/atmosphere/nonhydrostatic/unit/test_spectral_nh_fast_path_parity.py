"""Exact-parity, AD, fallback, and conservation tests for Spectral-NH fast paths."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import spectral_nh as snh
from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    compute_exner_perturbation,
    moist_theta_factors,
)
from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
from legoesm.core.operators_3d import vertical_transport_mass_flux
from legoesm.grids import gaussian as gmod
from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate


@pytest.fixture(autouse=True)
def _force_default_sh_gemm_env(monkeypatch):
    """Isolate fast-path assertions from any inherited SH env overrides."""
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")
    monkeypatch.setenv("LEGOESM_SH_CHUNK_SIZE", "0")
    monkeypatch.setenv("LEGOESM_SH_GEMM_BF16", "0")


def _assert_close(got, ref, *, rtol=1e-13, atol=1e-13, label=""):
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref),
        rtol=rtol, atol=atol, equal_nan=False, err_msg=label,
    )


def _make_tc1_moist(n_max=15, nlev=8, n_tr=3, *, seed=7):
    grid = gmod.create_gaussian_grid(n_max=n_max)
    st, hc, tm = snh.dcmip25_tc1_init_spectral(grid, n_levels=nlev)
    rng = np.random.default_rng(seed)
    # Add non-trivial perturbations in vor, div, w, theta', jrho', tracers
    q_grid = jnp.asarray(rng.uniform(1e-4, 4e-3, (grid.n_lat, grid.n_lon, nlev, n_tr)))
    rho_tot = hc.rho_ref[None, None, :] + gmod.sh_synthesis_3d(
        grid, st.jrho_prime_hat.data,
    ) / tm.jacobian[..., None]
    jrq_hat = gmod.sh_analysis_3d(
        grid,
        (tm.jacobian[..., None, None] * rho_tot[..., None] * q_grid).reshape(
            grid.n_lat, grid.n_lon, nlev * n_tr,
        ),
    ).reshape(grid.n_sh, nlev, n_tr)
    w_pert = jnp.asarray(rng.normal(0.0, 0.25, (grid.n_lat, grid.n_lon, nlev + 1)))
    w_pert = w_pert.at[..., (0, -1)].set(0.0)
    w_hat = st.w_hat.data + gmod.sh_analysis_3d(grid, w_pert)
    # Add vertically sheared vorticity perturbation so vertical momentum
    # transport (du/dz, dv/dz) is materially active.
    vor_shear = jnp.asarray(rng.normal(0.0, 1e-5, (grid.n_lat, grid.n_lon, nlev)))
    vor_hat = st.vor_hat.data + gmod.sh_analysis_3d(grid, vor_shear)
    th_pert = jnp.asarray(rng.normal(0.0, 0.2, (grid.n_lat, grid.n_lon, nlev)))
    th_hat = st.theta_prime_hat.data + gmod.sh_analysis_3d(grid, th_pert)
    mask = gmod.dealiasing_mask(grid, 0.667)
    st = st._replace(
        vor_hat=st.vor_hat.replace(data=vor_hat * mask[:, None]),
        w_hat=st.w_hat.replace(data=w_hat * mask[:, None]),
        theta_prime_hat=st.theta_prime_hat.replace(data=th_hat * mask[:, None]),
        tracers_hat=st.tracers_hat.replace(data=jrq_hat * mask[:, None, None]),
    )
    st = snh._with_ground_w(st, grid, hc, tm, mask)
    return grid, st, hc, tm


def test_grid_to_grid_sh_operators_parity_and_ad(monkeypatch):
    """Verify spectral_gradient_3d, spectral_gradient_grid_3d,
    spectral_flux_divergence_grid_3d, spectral_wind_projection_grid_3d, and
    CPU large-batch split against independent references (primal, JVP, VJP, HVP,
    mixed dtypes, chunking, and LEGOESM_SH_GEMM=0 fallback)."""
    grid = gmod.create_gaussian_grid(n_max=15)
    nlev = 6
    rng = np.random.default_rng(11)
    f = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, nlev)))
    fu = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, nlev))) * grid.cos_lat[:, None, None]
    fv = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, nlev))) * grid.cos_lat[:, None, None]
    mask = gmod.dealiasing_mask(grid, 0.667)

    # Independent unbatched references
    def _ref_grad_hat(coeffs):
        a = grid.radius
        cos_lat = jnp.clip(grid.cos_lat[:, None], 1e-6, None)[..., None]
        im = (1j * grid.ms.astype(jnp.float64)).astype(coeffs.dtype)[:, None]
        return (
            gmod.sh_synthesis_3d(grid, im * coeffs) / (a * cos_lat),
            -gmod.sh_synthesis_H_3d(grid, coeffs) / (a * cos_lat),
        )

    def _ref_grad_grid(x):
        return _ref_grad_hat(gmod.sh_analysis_3d(grid, x))

    def _ref_div_grid(u, v, m):
        im_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / grid.radius
        div_hat = im_a * gmod.sh_analysis_oc2_3d(grid, u) - gmod.sh_analysis_dmu_3d(grid, v) / grid.radius
        if m is not None:
            div_hat = div_hat * m[:, None]
        return gmod.sh_synthesis_3d(grid, div_hat)

    def _ref_proj_grid(u, v, m):
        im_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / grid.radius
        curl = im_a * gmod.sh_analysis_oc2_3d(grid, v) + gmod.sh_analysis_dmu_3d(grid, u) / grid.radius
        divf = im_a * gmod.sh_analysis_oc2_3d(grid, u) - gmod.sh_analysis_dmu_3d(grid, v) / grid.radius
        if m is not None:
            curl = curl * m[:, None]
            divf = divf * m[:, None]
        return gmod.uv_from_vordiv_3d(grid, curl, divf)

    # 1. spectral_gradient_3d (fused IRFFT vs separate)
    f_hat = gmod.sh_analysis_3d(grid, f)
    gx_f, gy_f = gmod.spectral_gradient_3d(grid, f_hat)
    gx_r, gy_r = _ref_grad_hat(f_hat)
    _assert_close(gx_f, gx_r, label="spectral_gradient_3d dx")
    _assert_close(gy_f, gy_r, label="spectral_gradient_3d dy")

    # 2. spectral_gradient_grid_3d (precomputed op vs on-demand vs reference)
    grad_op = gmod.spectral_gradient_grid_op(grid)
    assert grad_op is not None
    gx_g, gy_g = gmod.spectral_gradient_grid_3d(grid, f, op=grad_op)
    gx_g0, gy_g0 = gmod.spectral_gradient_grid_3d(grid, f)
    np.testing.assert_array_equal(np.asarray(gx_g), np.asarray(gx_g0))
    np.testing.assert_array_equal(np.asarray(gy_g), np.asarray(gy_g0))
    _assert_close(gx_g, gx_r, label="spectral_gradient_grid_3d dx")
    _assert_close(gy_g, gy_r, label="spectral_gradient_grid_3d dy")

    # 3. spectral_flux_divergence_grid_3d (mask=None and Orszag 2/3 mask)
    for m_in in (None, mask):
        div_op = gmod.spectral_flux_divergence_grid_op(grid, m_in)
        assert div_op is not None
        d_got = gmod.spectral_flux_divergence_grid_3d(grid, fu, fv, mask=m_in, op=div_op)
        d_got0 = gmod.spectral_flux_divergence_grid_3d(grid, fu, fv, mask=m_in)
        np.testing.assert_array_equal(np.asarray(d_got), np.asarray(d_got0))
        _assert_close(d_got, _ref_div_grid(fu, fv, m_in), label=f"flux_div mask={m_in is not None}")

    # 4. spectral_wind_projection_grid_3d (mask=None and Orszag 2/3 mask)
    for m_in in (None, mask):
        proj_op = gmod.spectral_wind_projection_grid_op(grid, m_in)
        assert proj_op is not None
        pu, pv = gmod.spectral_wind_projection_grid_3d(grid, fu, fv, mask=m_in, op=proj_op)
        pu0, pv0 = gmod.spectral_wind_projection_grid_3d(grid, fu, fv, mask=m_in)
        np.testing.assert_array_equal(np.asarray(pu), np.asarray(pu0))
        np.testing.assert_array_equal(np.asarray(pv), np.asarray(pv0))
        ru, rv = _ref_proj_grid(fu, fv, m_in)
        _assert_close(pu, ru, label=f"wind_proj u mask={m_in is not None}")
        _assert_close(pv, rv, label=f"wind_proj v mask={m_in is not None}")

    # Planted failure control: flipping sign of A_uv block in M_proj must fail parity
    proj_op = gmod.spectral_wind_projection_grid_op(grid, mask)
    n_half = grid.n_lat // 2
    bad_proj_op = gmod.SpectralGridOp(
        matrix=proj_op.matrix.at[:, :, :, n_half:].multiply(-1.0),
        mask=proj_op.mask,
    )
    bad_u, _ = gmod.spectral_wind_projection_grid_3d(grid, fu, fv, mask=mask, op=bad_proj_op)
    ru, _ = _ref_proj_grid(fu, fv, mask)
    with pytest.raises(AssertionError):
        _assert_close(bad_u, ru, rtol=1e-6, atol=1e-6)

    # 5. JVP, VJP, and HVP parity wrt grid inputs
    tf = jnp.asarray(rng.standard_normal(f.shape))
    tu = jnp.asarray(rng.standard_normal(fu.shape)) * grid.cos_lat[:, None, None]
    tv = jnp.asarray(rng.standard_normal(fv.shape)) * grid.cos_lat[:, None, None]
    div_op = gmod.spectral_flux_divergence_grid_op(grid, mask)

    def _loss_fast(x, u, v):
        gx, gy = gmod.spectral_gradient_grid_3d(grid, x, op=grad_op)
        d = gmod.spectral_flux_divergence_grid_3d(grid, u, v, mask=mask, op=div_op)
        pu, pv = gmod.spectral_wind_projection_grid_3d(grid, u, v, mask=mask, op=proj_op)
        return jnp.sum(gx ** 2 + gy ** 2 + d ** 2 + pu ** 2 + pv ** 2)

    def _loss_ref(x, u, v):
        gx, gy = _ref_grad_grid(x)
        d = _ref_div_grid(u, v, mask)
        pu, pv = _ref_proj_grid(u, v, mask)
        return jnp.sum(gx ** 2 + gy ** 2 + d ** 2 + pu ** 2 + pv ** 2)

    v_f, jvp_f = jax.jvp(_loss_fast, (f, fu, fv), (tf, tu, tv))
    v_r, jvp_r = jax.jvp(_loss_ref, (f, fu, fv), (tf, tu, tv))
    _assert_close(v_f, v_r, label="loss primal")
    _assert_close(jvp_f, jvp_r, label="loss JVP")

    g_fast = jax.grad(_loss_fast, argnums=(0, 1, 2))(f, fu, fv)
    g_ref = jax.grad(_loss_ref, argnums=(0, 1, 2))(f, fu, fv)
    for gf, gr in zip(g_fast, g_ref):
        _assert_close(gf, gr, label="loss VJP")

    _, hvp_f = jax.jvp(jax.grad(_loss_fast, argnums=(0, 1, 2)), (f, fu, fv), (tf, tu, tv))
    _, hvp_r = jax.jvp(jax.grad(_loss_ref, argnums=(0, 1, 2)), (f, fu, fv), (tf, tu, tv))
    for hf, hr in zip(hvp_f, hvp_r):
        _assert_close(hf, hr, label="loss HVP")

    # 6. Mixed fp32 inputs on fp64 grid (must promote identically to reference)
    f32, fu32, fv32 = f.astype(jnp.float32), fu.astype(jnp.float32), fv.astype(jnp.float32)
    gx32, gy32 = gmod.spectral_gradient_grid_3d(grid, f32, op=grad_op)
    gx32_r, gy32_r = _ref_grad_grid(f32)
    assert gx32.dtype == gx32_r.dtype
    _assert_close(gx32, gx32_r, rtol=1e-12, atol=1e-12, label="fp32-on-fp64 grad dx")
    _assert_close(gy32, gy32_r, rtol=1e-12, atol=1e-12, label="fp32-on-fp64 grad dy")
    d32 = gmod.spectral_flux_divergence_grid_3d(grid, fu32, fv32, mask=mask, op=div_op)
    _assert_close(d32, _ref_div_grid(fu32, fv32, mask), rtol=1e-12, atol=1e-12, label="fp32-on-fp64 div")
    pu32, pv32 = gmod.spectral_wind_projection_grid_3d(grid, fu32, fv32, mask=mask, op=proj_op)
    ru32, rv32 = _ref_proj_grid(fu32, fv32, mask)
    _assert_close(pu32, ru32, rtol=1e-12, atol=1e-12, label="fp32-on-fp64 proj u")
    _assert_close(pv32, rv32, rtol=1e-12, atol=1e-12, label="fp32-on-fp64 proj v")

    # 6b. Mixed fx (fp32) + fy (fp64) wind projection preserves independent FFT dtypes
    pu_mx, pv_mx = gmod.spectral_wind_projection_grid_3d(grid, fu32, fv, mask=mask, op=proj_op)
    ru_mx, rv_mx = _ref_proj_grid(fu32, fv, mask)
    _assert_close(pu_mx, ru_mx, rtol=1e-13, atol=1e-13, label="mixed fp32/fp64 proj u")
    _assert_close(pv_mx, rv_mx, rtol=1e-13, atol=1e-13, label="mixed fp32/fp64 proj v")

    # 6c. Inverse mixed precision: fp64 fields on an fp32 Gaussian grid must NOT
    # lose precision to an fp32 precontracted composite operator.
    g32 = gmod.create_gaussian_grid(n_max=15, run_dtype=jnp.float32)
    mask32 = gmod.dealiasing_mask(g32, 0.667)
    grad_op32 = gmod.spectral_gradient_grid_op(g32)
    div_op32 = gmod.spectral_flux_divergence_grid_op(g32, mask32)
    proj_op32 = gmod.spectral_wind_projection_grid_op(g32, mask32)
    assert grad_op32.dtype == jnp.float32
    im32 = 1j * g32.ms.astype(g32.Pnm.dtype)[:, None] / g32.radius
    gx64_32, gy64_32 = gmod.spectral_gradient_grid_3d(g32, f, op=grad_op32)
    gx64_32_r, gy64_32_r = gmod.spectral_gradient_3d(g32, gmod.sh_analysis_3d(g32, f))
    assert gx64_32.dtype == jnp.float64
    _assert_close(gx64_32, gx64_32_r, rtol=1e-13, atol=1e-13, label="fp64-on-fp32 grad dx")
    _assert_close(gy64_32, gy64_32_r, rtol=1e-13, atol=1e-13, label="fp64-on-fp32 grad dy")
    d64_32 = gmod.spectral_flux_divergence_grid_3d(g32, fu, fv, mask=mask32, op=div_op32)
    d64_32_r = gmod.sh_synthesis_3d(
        g32, mask32[:, None] * (im32 * gmod.sh_analysis_oc2_3d(g32, fu) - gmod.sh_analysis_dmu_3d(g32, fv) / g32.radius),
    )
    _assert_close(d64_32, d64_32_r, rtol=1e-13, atol=1e-13, label="fp64-on-fp32 div")
    pu64_32, pv64_32 = gmod.spectral_wind_projection_grid_3d(g32, fu, fv, mask=mask32, op=proj_op32)
    curl64_32 = mask32[:, None] * (im32 * gmod.sh_analysis_oc2_3d(g32, fv) + gmod.sh_analysis_dmu_3d(g32, fu) / g32.radius)
    div64_32 = mask32[:, None] * (im32 * gmod.sh_analysis_oc2_3d(g32, fu) - gmod.sh_analysis_dmu_3d(g32, fv) / g32.radius)
    ru64_32, rv64_32 = gmod.uv_from_vordiv_3d(g32, curl64_32, div64_32)
    _assert_close(pu64_32, ru64_32, rtol=1e-13, atol=1e-13, label="fp64-on-fp32 proj u")
    _assert_close(pv64_32, rv64_32, rtol=1e-13, atol=1e-13, label="fp64-on-fp32 proj v")

    # 6d. Promoted-mask loophole check: an fp64 mask on an fp32 grid promotes op.matrix.dtype
    # to fp64, but grid.Pnm.dtype is still fp32 so fp64 inputs MUST still take the fallback,
    # AND passing ONLY op=... (omitting mask=) must preserve the operator's mask!
    mask64_on_g32 = mask32.astype(jnp.float64)
    div_op32_m64 = gmod.spectral_flux_divergence_grid_op(g32, mask64_on_g32)
    proj_op32_m64 = gmod.spectral_wind_projection_grid_op(g32, mask64_on_g32)
    assert div_op32_m64.matrix.dtype == jnp.float64
    assert proj_op32_m64.matrix.dtype == jnp.float64
    d_m64 = gmod.spectral_flux_divergence_grid_3d(g32, fu, fv, op=div_op32_m64)
    _assert_close(d_m64, d64_32_r, rtol=1e-13, atol=1e-13, label="fp64-mask-on-fp32 div (op only)")
    pu_m64, pv_m64 = gmod.spectral_wind_projection_grid_3d(g32, fu, fv, op=proj_op32_m64)
    _assert_close(pu_m64, ru64_32, rtol=1e-13, atol=1e-13, label="fp64-mask-on-fp32 proj u (op only)")
    _assert_close(pv_m64, rv64_32, rtol=1e-13, atol=1e-13, label="fp64-mask-on-fp32 proj v (op only)")

    # 6e. Explicit overriding mask must always be honored on BOTH fast path and
    # fallback even when `op` was built unmasked or with a different mask.
    zero_mask = jnp.zeros_like(mask)
    div_op_unmasked = gmod.spectral_flux_divergence_grid_op(grid, None)
    proj_op_unmasked = gmod.spectral_wind_projection_grid_op(grid, None)
    for op_d, op_p in ((div_op_unmasked, proj_op_unmasked), (div_op, proj_op)):
        d_zero = gmod.spectral_flux_divergence_grid_3d(
            grid, fu, fv, mask=zero_mask, op=op_d,
        )
        pu_zero, pv_zero = gmod.spectral_wind_projection_grid_3d(
            grid, fu, fv, mask=zero_mask, op=op_p,
        )
        np.testing.assert_allclose(np.asarray(d_zero), 0.0, atol=1e-14)
        np.testing.assert_allclose(np.asarray(pu_zero), 0.0, atol=1e-14)
        np.testing.assert_allclose(np.asarray(pv_zero), 0.0, atol=1e-14)

    # 7. Env-var fallbacks: LEGOESM_SH_GEMM=0, LEGOESM_SH_CHUNK_SIZE=3, LEGOESM_SH_GEMM_BF16=1
    # Pass ONLY op=div_op / op=proj_op (omitting mask=) to verify masked-op fallback semantics,
    # INCLUDING when `op` itself is constructed while the fast path is disabled!
    d_unmasked = _ref_div_grid(fu, fv, None)
    pu_unmasked, _ = _ref_proj_grid(fu, fv, None)
    assert float(jnp.max(jnp.abs(d_unmasked - _ref_div_grid(fu, fv, mask)))) > 1e-8
    assert float(jnp.max(jnp.abs(pu_unmasked - ru))) > 1e-4
    for env_k, env_v in (
        ("LEGOESM_SH_GEMM", "0"),
        ("LEGOESM_SH_CHUNK_SIZE", "3"),
        ("LEGOESM_SH_GEMM_BF16", "1"),
    ):
        with monkeypatch.context() as mp:
            mp.setenv(env_k, env_v)
            assert not gmod.sh_grid_op_enabled(grid)
            assert gmod.spectral_gradient_grid_op(grid) is None
            div_op_fb = gmod.spectral_flux_divergence_grid_op(grid, mask)
            proj_op_fb = gmod.spectral_wind_projection_grid_op(grid, mask)
            assert isinstance(div_op_fb, gmod.SpectralGridOp) and div_op_fb.matrix is None
            assert isinstance(proj_op_fb, gmod.SpectralGridOp) and proj_op_fb.matrix is None
            if env_k != "LEGOESM_SH_GEMM_BF16":
                gx_fb, gy_fb = gmod.spectral_gradient_grid_3d(grid, f, op=grad_op)
                d_fb = gmod.spectral_flux_divergence_grid_3d(grid, fu, fv, op=div_op)
                pu_fb, pv_fb = gmod.spectral_wind_projection_grid_3d(grid, fu, fv, op=proj_op)
                d_fb2 = gmod.spectral_flux_divergence_grid_3d(grid, fu, fv, op=div_op_fb)
                pu_fb2, pv_fb2 = gmod.spectral_wind_projection_grid_3d(grid, fu, fv, op=proj_op_fb)
                _assert_close(gx_fb, gx_r, label=f"fallback {env_k}={env_v} dx")
                _assert_close(gy_fb, gy_r, label=f"fallback {env_k}={env_v} dy")
                _assert_close(d_fb, _ref_div_grid(fu, fv, mask), label=f"fallback {env_k}={env_v} div (op only)")
                _assert_close(pu_fb, ru, label=f"fallback {env_k}={env_v} proj u (op only)")
                _assert_close(pv_fb, rv, label=f"fallback {env_k}={env_v} proj v (op only)")
                _assert_close(d_fb2, _ref_div_grid(fu, fv, mask), label=f"fallback-built {env_k}={env_v} div (op only)")
                _assert_close(pu_fb2, ru, label=f"fallback-built {env_k}={env_v} proj u (op only)")
                _assert_close(pv_fb2, rv, label=f"fallback-built {env_k}={env_v} proj v (op only)")
        # Calling an op constructed during fallback after GEMM is re-enabled also preserves mask!
        d_re = gmod.spectral_flux_divergence_grid_3d(grid, fu, fv, op=div_op_fb)
        pu_re, pv_re = gmod.spectral_wind_projection_grid_3d(grid, fu, fv, op=proj_op_fb)
        _assert_close(d_re, _ref_div_grid(fu, fv, mask), label=f"reenabled {env_k} div (op only)")
        _assert_close(pu_re, ru, label=f"reenabled {env_k} proj u (op only)")
        _assert_close(pv_re, rv, label=f"reenabled {env_k} proj v (op only)")

    # 8. Large-channel CPU split threshold (>128 channels) in sh_analysis_multi_3d
    # and sh_synthesis_uv_and_scalars_3d matches unsplit individual transforms
    big_p = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 50)))
    big_o = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 50)))
    big_d = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 50)))
    p_h, o_h, _, d_h = gmod.sh_analysis_multi_3d(grid, plain=big_p, oc2=big_o, dmu=big_d)
    _assert_close(p_h, gmod.sh_analysis_3d(grid, big_p), label="multi >128 plain")
    _assert_close(o_h, gmod.sh_analysis_oc2_3d(grid, big_o), label="multi >128 oc2")
    _assert_close(d_h, gmod.sh_analysis_dmu_3d(grid, big_d), label="multi >128 dmu")

    vor_b = jnp.asarray(rng.standard_normal((grid.n_sh, 10)) + 1j * rng.standard_normal((grid.n_sh, 10)))
    div_b = jnp.asarray(rng.standard_normal((grid.n_sh, 10)) + 1j * rng.standard_normal((grid.n_sh, 10)))
    sc_b = jnp.asarray(rng.standard_normal((grid.n_sh, 120)) + 1j * rng.standard_normal((grid.n_sh, 120)))
    u_b, v_b, sp_b, _ = gmod.sh_synthesis_uv_and_scalars_3d(grid, vor_b, div_b, scalars_pnm=sc_b)
    u_ref, v_ref = gmod.uv_from_vordiv_3d(grid, vor_b, div_b)
    _assert_close(u_b, u_ref, label="synth_uv >128 u")
    _assert_close(v_b, v_ref, label="synth_uv >128 v")
    _assert_close(sp_b, gmod.sh_synthesis_3d(grid, sc_b), label="synth_uv >128 scalars")


def test_spectral_nh_slow_tendencies_independent_oracle():
    """Compare batched spectral_nh_slow_tendencies against an independent
    unbatched oracle for both substep_horizontal_acoustic=True/False and
    moist vs passive tracers."""
    grid, st, hc, tm = _make_tc1_moist(n_max=15, nlev=6, n_tr=3)

    def _oracle_slow(state, cfg, *, omit_vert_mom=False):
        a = grid.radius
        c_p = constants.c_pd
        J = tm.jacobian
        vor = gmod.sh_synthesis_3d(grid, state.vor_hat.data)
        div = gmod.sh_synthesis_3d(grid, state.div_hat.data)
        theta_p = gmod.sh_synthesis_3d(grid, state.theta_prime_hat.data)
        rho_p = gmod.sh_synthesis_3d(grid, state.jrho_prime_hat.data) / J[..., None]
        w = gmod.sh_synthesis_3d(grid, state.w_hat.data)
        u_cos, v_cos = gmod.uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
        cos_safe = jnp.clip(grid.cos_lat[:, None, None], 1e-6, None)
        u, v = u_cos / cos_safe, v_cos / cos_safe
        theta_total, rho_total = sanitize_theta_rho(hc.theta_ref + theta_p, hc.rho_ref + rho_p)
        n_sh, nlev, n_tr = state.tracers_hat.data.shape
        rq = gmod.sh_synthesis_3d(
            grid, state.tracers_hat.data.reshape(n_sh, nlev * n_tr),
        ).reshape(grid.n_lat, grid.n_lon, nlev, n_tr) / J[..., None, None]
        moist = moist_theta_factors(
            theta_total, rq / rho_total[..., None],
            cfg.water_vapour_slot, cfg.condensate_slots, density="total",
        )
        if moist is None:
            pi_p = compute_exner_perturbation(rho_p, theta_p, hc)
            theta_pgf = theta_total
        else:
            pi_p = compute_exner_perturbation(rho_p, theta_p + moist[0], hc)
            theta_pgf = moist[1]
        dpi_dx, dpi_dy = gmod.spectral_gradient_3d(grid, gmod.sh_analysis_3d(grid, pi_p))
        pgf_x, pgf_y = c_p * theta_pgf * dpi_dx, c_p * theta_pgf * dpi_dy
        sx, sy, proj = snh._terrain_terms(u, v, grid, hc, tm)
        pz = snh._slope_pressure_force(pi_p, theta_pgf, hc, tm, cfg.g)
        pgf_x, pgf_y = pgf_x - sx * pz, pgf_y - sy * pz
        omega = (w - proj).at[..., (0, -1)].set(0.0)
        if cfg.substep_horizontal_acoustic:
            pgf_x = jnp.zeros_like(pgf_x)
            pgf_y = jnp.zeros_like(pgf_y)
        im_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / a
        inv_a = 1.0 / a
        abs_vor = vor + grid.f[..., None]
        A, B = abs_vor * u_cos, abs_vor * v_cos
        pu_c, pv_c = pgf_x * grid.cos_lat[:, None, None], pgf_y * grid.cos_lat[:, None, None]
        KE = 0.5 * (u_cos ** 2 + v_cos ** 2)
        dvor = -(im_a * gmod.sh_analysis_oc2_3d(grid, A) - inv_a * gmod.sh_analysis_dmu_3d(grid, B)) - (
            im_a * gmod.sh_analysis_oc2_3d(grid, pv_c) + inv_a * gmod.sh_analysis_dmu_3d(grid, pu_c)
        )
        ddiv = (im_a * gmod.sh_analysis_oc2_3d(grid, B) + inv_a * gmod.sh_analysis_dmu_3d(grid, A)) - (
            grid.lap[:, None] * gmod.sh_analysis_oc2_3d(grid, KE)
        ) - (im_a * gmod.sh_analysis_oc2_3d(grid, pu_c) - inv_a * gmod.sh_analysis_dmu_3d(grid, pv_c))
        if not omit_vert_mom:
            flux = 0.5 * (rho_total[..., :-1] + rho_total[..., 1:]) * omega[..., 1:-1]
            lm = J[..., None] * rho_total * hc.dz
            vu = vertical_transport_mass_flux(u, flux, lm) * grid.cos_lat[:, None, None]
            vv = vertical_transport_mass_flux(v, flux, lm) * grid.cos_lat[:, None, None]
            dvor = dvor + im_a * gmod.sh_analysis_oc2_3d(grid, vv) + inv_a * gmod.sh_analysis_dmu_3d(grid, vu)
            ddiv = ddiv + im_a * gmod.sh_analysis_oc2_3d(grid, vu) - inv_a * gmod.sh_analysis_dmu_3d(grid, vv)
        dtheta = -(
            im_a * gmod.sh_analysis_oc2_3d(grid, theta_total * u_cos)
            - inv_a * gmod.sh_analysis_dmu_3d(grid, theta_total * v_cos)
        ) + gmod.sh_analysis_3d(grid, theta_total * div)
        ru, rv = rho_total * u_cos * J[..., None], rho_total * v_cos * J[..., None]
        drho = (
            jnp.zeros_like(dtheta) if cfg.substep_horizontal_acoustic
            else -(im_a * gmod.sh_analysis_oc2_3d(grid, ru) - inv_a * gmod.sh_analysis_dmu_3d(grid, rv))
        )
        if cfg.substep_horizontal_acoustic:
            dtr = jnp.zeros_like(state.tracers_hat.data)
        else:
            rqu = (rq * u_cos[..., None] * J[..., None, None]).reshape(grid.n_lat, grid.n_lon, nlev * n_tr)
            rqv = (rq * v_cos[..., None] * J[..., None, None]).reshape(grid.n_lat, grid.n_lon, nlev * n_tr)
            dtr = -(im_a * gmod.sh_analysis_oc2_3d(grid, rqu) - inv_a * gmod.sh_analysis_dmu_3d(grid, rqv)).reshape(
                n_sh, nlev, n_tr,
            )
        m = gmod.dealiasing_mask(grid, cfg.dealiasing_fraction)
        return (
            dvor * m[:, None],
            ddiv * m[:, None],
            dtheta * m[:, None],
            drho * m[:, None],
            dtr * m[:, None, None],
            (ru, rv, c_p * theta_pgf, hc.exner_ref + pi_p, snh._specific_kinetic(u, v, w)),
        )

    for sub_h in (True, False):
        for wv_slot in (0, None):
            cfg = snh.SpectralNHConfig(
                substep_horizontal_acoustic=sub_h,
                water_vapour_slot=wv_slot,
                sponge_coeff=0.0,
            )
            grad_h = snh._terrain_gradient(grid, tm)
            grad_op = gmod.spectral_gradient_grid_op(grid)
            got, parts_g = snh.spectral_nh_slow_tendencies(
                st, grid, hc, tm, cfg, return_energy_parts=True,
                grad_h=grad_h, grad_op=grad_op,
            )
            r_vor, r_div, r_th, r_rho, r_tr, parts_r = _oracle_slow(st, cfg)
            _assert_close(got.vor_hat.data, r_vor, label=f"vor sub_h={sub_h} wv={wv_slot}")
            _assert_close(got.div_hat.data, r_div, label=f"div sub_h={sub_h} wv={wv_slot}")
            _assert_close(got.theta_prime_hat.data, r_th, label=f"th sub_h={sub_h} wv={wv_slot}")
            _assert_close(got.jrho_prime_hat.data, r_rho, label=f"rho sub_h={sub_h} wv={wv_slot}")
            _assert_close(got.tracers_hat.data, r_tr, label=f"tr sub_h={sub_h} wv={wv_slot}")
            for pg, pr in zip(parts_g, parts_r):
                _assert_close(pg, pr, label=f"parts sub_h={sub_h} wv={wv_slot}")

    # Planted failure control: omitting vertical momentum transport must fail parity
    cfg_t = snh.SpectralNHConfig(substep_horizontal_acoustic=True, sponge_coeff=0.0)
    got_t = snh.spectral_nh_slow_tendencies(st, grid, hc, tm, cfg_t)
    bad_vor, _, _, _, _, _ = _oracle_slow(st, cfg_t, omit_vert_mom=True)
    with pytest.raises(AssertionError):
        _assert_close(got_t.vor_hat.data, bad_vor, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize(
    "outer,semi_implicit,damping",
    [
        ("ssp_rk3", False, 0.0),
        ("ssp_rk3", True, 0.0),
        ("ws_rk3", False, 0.05),
        ("ws_rk3", True, 0.05),
    ],
)
def test_spectral_nh_full_split_helmholtz_projection_parity_and_ad(
    monkeypatch, outer, semi_implicit, damping,
):
    """Compare fast Helmholtz-projection acoustic substeps against the
    spectral-carry fallback (LEGOESM_SH_GEMM=0) for primal AND VJP across
    ssp_rk3/ws_rk3, explicit/semi-implicit, and sound damping."""
    grid, st, hc, tm = _make_tc1_moist(n_max=15, nlev=6, n_tr=3)
    cfg = snh.SpectralNHConfig(
        n_acoustic_substeps=6,
        outer_integrator=outer,
        semi_implicit_acoustic=semi_implicit,
        sound_damping=damping,
    )
    dt = 2.0
    model_fast = snh.SpectralCompressibleEulerModel(
        grid, hc, tm, cfg, allow_unsupported_backend=True,
    )
    assert gmod.sh_grid_op_enabled(grid)
    out_fast = jax.jit(lambda s: model_fast._dynamics(s, dt))(st)

    # Also verify an already-constructed model respects env-var fallback changes
    # (including LEGOESM_SH_GEMM=0 and LEGOESM_SH_GEMM_BF16=1).
    with monkeypatch.context() as mp:
        mp.setenv("LEGOESM_SH_GEMM", "0")
        assert not gmod.sh_grid_op_enabled(grid)
        out_ref = jax.jit(lambda s: model_fast._dynamics(s, dt))(st)
        model_ref_fresh = snh.SpectralCompressibleEulerModel(
            grid, hc, tm, cfg, allow_unsupported_backend=True,
        )
        out_ref_fresh = jax.jit(lambda s: model_ref_fresh._dynamics(s, dt))(st)
    for name in ("vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat", "tracers_hat"):
        np.testing.assert_array_equal(
            np.asarray(getattr(out_ref, name).data),
            np.asarray(getattr(out_ref_fresh, name).data),
        )
    if (outer, semi_implicit) == ("ssp_rk3", False):
        cfg_nomom = cfg._replace(conserve_momentum=False)
        model_bf16_pre = snh.SpectralCompressibleEulerModel(
            grid, hc, tm, cfg_nomom, allow_unsupported_backend=True,
        )
        with monkeypatch.context() as mp:
            mp.setenv("LEGOESM_SH_GEMM_BF16", "1")
            out_bf16_existing = jax.jit(lambda s: model_bf16_pre._dynamics(s, dt))(st)
            model_bf16_fresh = snh.SpectralCompressibleEulerModel(
                grid, hc, tm, cfg_nomom, allow_unsupported_backend=True,
            )
            out_bf16_fresh = jax.jit(lambda s: model_bf16_fresh._dynamics(s, dt))(st)
        for name in ("vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat", "tracers_hat"):
            np.testing.assert_array_equal(
                np.asarray(getattr(out_bf16_existing, name).data),
                np.asarray(getattr(out_bf16_fresh, name).data),
            )

    for name in ("vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat", "tracers_hat"):
        _assert_close(
            getattr(out_fast, name).data,
            getattr(out_ref, name).data,
            rtol=1e-11, atol=1e-12,
            label=f"{outer} si={semi_implicit} damp={damping} {name}",
        )

    # Reverse-mode AD parity on one explicit and one semi-implicit damped regime
    if (outer, semi_implicit) in (("ssp_rk3", False), ("ws_rk3", True)):
        def _loss(model, s):
            ns = model._dynamics(s, dt)
            return (
                jnp.sum(jnp.abs(ns.vor_hat.data) ** 2)
                + jnp.sum(jnp.abs(ns.div_hat.data) ** 2)
                + jnp.sum(jnp.abs(ns.w_hat.data) ** 2)
                + jnp.sum(jnp.abs(ns.theta_prime_hat.data) ** 2)
                + jnp.sum(jnp.abs(ns.jrho_prime_hat.data) ** 2)
                + jnp.sum(jnp.abs(ns.tracers_hat.data) ** 2)
            )

        v_f, g_f = jax.jit(jax.value_and_grad(lambda s: _loss(model_fast, s)))(st)
        with monkeypatch.context() as mp:
            mp.setenv("LEGOESM_SH_GEMM", "0")
            model_ref2 = snh.SpectralCompressibleEulerModel(
                grid, hc, tm, cfg, allow_unsupported_backend=True,
            )
            v_r, g_r = jax.jit(jax.value_and_grad(lambda s: _loss(model_ref2, s)))(st)
        _assert_close(v_f, v_r, rtol=1e-11, atol=1e-12, label="AD loss primal")
        for name in ("vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat", "tracers_hat"):
            gf_a = np.asarray(getattr(g_f, name).data)
            gr_a = np.asarray(getattr(g_r, name).data)
            assert np.all(np.isfinite(gf_a)), f"non-finite grad for {name}"
            assert np.max(np.abs(gf_a)) > 0.0, f"zero grad for {name}"
            _assert_close(gf_a, gr_a, rtol=1e-10, atol=1e-11, label=f"AD grad {name}")


def test_spectral_nh_conservation_and_fp32_dynamics(monkeypatch):
    """Verify dry-mass and tracer-mass conservation, fp32 air-flux invariance
    with fp64 passive tracers, and perturbed fp32 dynamics parity vs fallback
    with a planted operator-defect failure control."""
    grid, st, hc, tm = _make_tc1_moist(n_max=15, nlev=6, n_tr=3)
    cfg = snh.SpectralNHConfig(
        n_acoustic_substeps=6,
        conserve_energy=True,
        conserve_momentum=True,
    )
    model = snh.SpectralCompressibleEulerModel(
        grid, hc, tm, cfg, allow_unsupported_backend=True,
    )
    # No extra cached operator attributes should be attached to the model
    assert not hasattr(model, "_proj_op")
    assert not hasattr(model, "_grad_op")
    assert not hasattr(model, "_div_op")
    m0 = float(model.compute_dry_mass(st))
    tm0 = np.asarray(model.compute_tracer_mass(st))
    st1 = model.step(st, 3.0)
    m1 = float(model.compute_dry_mass(st1))
    tm1 = np.asarray(model.compute_tracer_mass(st1))
    assert abs(m1 / m0 - 1.0) < 1e-13
    np.testing.assert_allclose(tm1, tm0, rtol=1e-13, atol=1e-13)

    # Perturbed float32 grid + state (non-trivial winds, terrain, theta', tracers)
    g32 = gmod.create_gaussian_grid(n_max=15, run_dtype=jnp.float32)
    st32_base = jax.tree.map(
        lambda x: (
            x.astype(jnp.complex64) if isinstance(x, jax.Array) and jnp.iscomplexobj(x)
            else x.astype(jnp.float32) if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
            else x
        ),
        st,
    )
    tm32 = jax.tree.map(
        lambda x: x.astype(jnp.float32) if isinstance(x, jax.Array) else x, tm,
    )
    hc32 = jax.tree.map(
        lambda x: x.astype(jnp.float32) if isinstance(x, jax.Array) else x, hc,
    )
    cfg_fp32 = snh.SpectralNHConfig(
        n_acoustic_substeps=6,
        conserve_energy=True,
        conserve_momentum=True,
    )
    m32 = snh.SpectralCompressibleEulerModel(
        g32, hc32, tm32, cfg_fp32, allow_unsupported_backend=True,
    )
    out32_fast = m32.step(st32_base, 2.0)
    with monkeypatch.context() as mp:
        mp.setenv("LEGOESM_SH_GEMM", "0")
        out32_ref = jax.jit(lambda s: m32._dynamics(s, 2.0))(st32_base)
    for name in ("vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat", "tracers_hat"):
        a_f = getattr(out32_fast, name).data
        a_r = getattr(out32_ref, name).data.astype(a_f.dtype)
        a_0 = getattr(st32_base, name).data
        assert a_f.dtype == jnp.complex64
        assert bool(jnp.all(jnp.isfinite(a_f)))
        assert float(jnp.max(jnp.abs(a_f - a_0))) > 0.0, f"{name} did not evolve"
        scale = max(float(jnp.max(jnp.abs(a_r))), 1e-30)
        _assert_close(
            a_f, a_r, rtol=1e-4, atol=1e-4 * scale, label=f"fp32 perturbed {name}",
        )

    # Planted defect control on fp32: negating the projection op flips the
    # substepped wind acceleration and breaks jrho_prime_hat parity (~80x over tol).
    orig_proj_op = snh.spectral_wind_projection_grid_op
    with monkeypatch.context() as mp:
        def _neg_proj_op(g, mask=None):
            op = orig_proj_op(g, mask)
            return gmod.SpectralGridOp(matrix=-op.matrix, mask=op.mask)
        mp.setattr(snh, "spectral_wind_projection_grid_op", _neg_proj_op)
        out32_bad = jax.jit(lambda s: m32._dynamics(s, 2.0))(st32_base)
    jrho_scale = float(jnp.max(jnp.abs(out32_ref.jrho_prime_hat.data)))
    _assert_close(
        out32_fast.jrho_prime_hat.data, out32_ref.jrho_prime_hat.data,
        rtol=1e-6, atol=1e-6 * jrho_scale, label="fp32 tight jrho_prime_hat",
    )
    with pytest.raises(AssertionError):
        _assert_close(
            out32_bad.jrho_prime_hat.data, out32_ref.jrho_prime_hat.data,
            rtol=1e-6, atol=1e-6 * jrho_scale,
        )

    # Air-flux precision invariance: promoting passive tracers from fp32 -> fp64
    # must NOT alter the fp32 dynamical air fields (jrho_prime_hat, vor_hat, div_hat).
    cfg_passive = snh.SpectralNHConfig(
        n_acoustic_substeps=6,
        water_vapour_slot=None,
        conserve_energy=False,
        conserve_momentum=False,
    )
    m32_p = snh.SpectralCompressibleEulerModel(
        g32, hc32, tm32, cfg_passive, allow_unsupported_backend=True,
    )
    st32_tr64 = st32_base._replace(
        tracers_hat=st32_base.tracers_hat.replace(
            data=st32_base.tracers_hat.data.astype(jnp.complex128),
        ),
    )
    out_p32 = jax.jit(lambda s: m32_p._dynamics(s, 2.0))(st32_base)
    out_p64 = jax.jit(lambda s: m32_p._dynamics(s, 2.0))(st32_tr64)
    for name in ("vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat"):
        assert getattr(out_p64, name).data.dtype == getattr(out_p32, name).data.dtype
        np.testing.assert_array_equal(
            np.asarray(getattr(out_p64, name).data),
            np.asarray(getattr(out_p32, name).data),
        )

    # Class-level monkeypatch compatibility for _build_se_functions(self, physics_fn=None, ledger=None)
    orig_build = snh.SpectralCompressibleEulerModel._build_se_functions
    seen = []

    def _legacy_build(self, physics_fn=None, ledger=None):
        seen.append((physics_fn, ledger))
        return orig_build(self, physics_fn, ledger)

    with monkeypatch.context() as mp:
        mp.setattr(snh.SpectralCompressibleEulerModel, "_build_se_functions", _legacy_build)
        out_mp = m32_p._dynamics(st32_base, 2.0)
    assert len(seen) == 1
    _assert_close(out_mp.vor_hat.data, out_p32.vor_hat.data, rtol=1e-6, atol=1e-12)
