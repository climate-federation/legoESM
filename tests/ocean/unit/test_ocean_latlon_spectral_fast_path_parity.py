"""Parity, conservation, and AD regression tests for ocean lat-lon & spectral fast paths.

Covers every exact-algebra optimization introduced in Phase 6:
1. ``diffusion_thomas_solve_shared`` (1-D, rank-2 lower-rank broadcast, and full 3-D
   coefficients, VJP, JVP, HVP, FD).
2. ``implicit_vertical_diffusion_ocean`` / ``implicit_vertical_change`` /
   ``implicit_vertical_change_pair`` / ``implicit_vertical_solve_gpu_f32_batch``
   (including scalar K + 1-D dz broadcast, ``LEGOESM_TRIDIAG=legacy`` override,
   fp32 and fp64, with and without ``extra_diag``, VJP/JVP/FD vs dense oracle).
3. ``eta_floor.clamp_and_redistribute`` (2-channel fused reduction + precomputed area)
   vs independent reference loop, exact volume conservation, and AD/FD.
4. ``frictional_heat._potential_energy_change`` / ``potential_energy_of_mixing`` /
   ``column_heat_capacity`` (vmap-over-pressure 4-point Gauss quadrature) vs
   independent looped-Gauss oracle across built-in EOSs (under fp64 precision policy
   to round-off, plus custom nonlinear EOS stacking ``[t, s, p]``), plus VJP/FD.
5. ``spectral_ocean_pe.spectral_ocean_tendencies`` & ``_spectral_conservation_fixer``
   vs a complete independent unfused SH oracle for ALL five prognostic tendencies
   (``vor_hat``, ``div_hat``, ``T_hat``, ``S_hat``, ``eta_hat``) and conservation
   fixer, using ``spectral_gradient_3d`` / ``uv_from_vordiv_3d`` / separate analyses,
   plus planted-defect control and AD/FD.
6. ``LatLonCGridOceanModel`` (2D pure-z* ``coriolis_pair_coefficients`` + folded
   12-pass trapezoidal Coriolis in 3-D, ``barotropic_implicit_latlon_cgrid``,
   ``barotropic_substeps_latlon_cgrid``, and ``_exchange_and_surface_loss``, on
   both spherical and tripolar north-fold grids, pure-z* and partial-cell) vs
   independent unbatched 3-D oracles + AD/FD + planted-defect controls.
"""
from __future__ import annotations

import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import (
    create_gaussian_grid,
    sh_analysis,
    sh_analysis_3d,
    sh_analysis_dmu_3d,
    sh_analysis_oc2_3d,
    sh_synthesis_3d,
    spectral_gradient_3d,
    spectral_hyperdiffusion,
    spectral_hyperdiffusion_3d,
    uv_from_vordiv_3d,
)
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.tripole import create_synthetic_tripole, create_synthetic_tripole_pivot
from legoesm.ocean.dynamics.barotropic_implicit_latlon_cgrid import (
    barotropic_implicit_latlon_cgrid,
)
from legoesm.ocean.dynamics.barotropic_latlon_cgrid import (
    barotropic_substeps_latlon_cgrid,
)
from legoesm.ocean.dynamics.eta_floor import clamp_and_redistribute
from legoesm.ocean.dynamics.latlon_cgrid_operators import (
    N_CORIOLIS_PASSES,
    coriolis_pair_coefficients,
    coriolis_pair_u,
    coriolis_pair_v,
    gradient_x_cgrid,
    gradient_y_cgrid,
    min_cell_to_uface,
    min_cell_to_vface,
)
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
    LatLonCGridOceanModel,
    _exchange_and_surface_loss,
    _forward_backward_coriolis_3d,
)
from legoesm.ocean.dynamics.ocean_tendency_common import boussinesq_density
from legoesm.ocean.dynamics.spectral_ocean_pe import (
    SpectralOceanModel,
    _spectral_conservation_fixer,
    rest_state_spectral_ocean,
    spectral_ocean_tendencies,
)
from legoesm.ocean.eos import LinearEOSConfig, make_eos_fn
from legoesm.ocean.frictional_heat import (
    _potential_energy_change,
    column_heat_capacity,
    potential_energy_of_mixing,
)
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.mixing import vertical_diffusion
from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
    implicit_vertical_change,
    implicit_vertical_change_pair,
    implicit_vertical_diffusion_ocean,
    implicit_vertical_diffusion_ocean_pair,
    implicit_vertical_solve_gpu_f32_batch,
)
from legoesm.ocean.state import LatLonCGridOceanConfig, SpectralOceanConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness,
    compute_ocean_jacobian,
    create_ocean_z_star,
    create_partial_cell_coordinate,
    layer_depth,
    vertical_advection_ocean,
)
from legoesm.timestepping.tridiagonal import (
    diffusion_thomas_solve,
    diffusion_thomas_solve_shared,
)


@pytest.fixture(autouse=True)
def _scoped_fp64():
    """Enable x64 + fp64 policy for each test and restore prior state afterwards."""
    entry_policy = get_policy()
    entry_x64 = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(entry_policy)
        jax.config.update("jax_enable_x64", entry_x64)


# ---------------------------------------------------------------------------
# 1. diffusion_thomas_solve_shared & implicit vertical mixing parity + AD
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("coeff_mode", ["full", "1d", "rank2_nlev3"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_diffusion_thomas_solve_shared_parity_and_ad(coeff_mode, dtype):
    """Shared-factor levels-first Thomas matches single-RHS oracle, VJP, JVP, HVP."""
    seed_map = {"full": 101, "1d": 102, "rank2_nlev3": 103}
    rng = np.random.default_rng(seed_map[coeff_mode])
    if coeff_mode == "rank2_nlev3":
        # Deliberately make nlev - 1 == ny == 2 so naive right-aligned broadcast
        # would silently confuse interface axis with latitude axis.
        nlev, ny, nx = 3, 2, 6
        dtf_raw = jnp.asarray(rng.uniform(0.05, 0.4, (nlev - 1, nx)), dtype=dtype)
        inv_raw = jnp.asarray(rng.uniform(0.01, 0.1, (nlev, nx)), dtype=dtype)
        dtf_ref = jnp.broadcast_to(dtf_raw[:, None, :], (nlev - 1, ny, nx))
        inv_ref = jnp.broadcast_to(inv_raw[:, None, :], (nlev, ny, nx))
        extra = jnp.asarray(0.02, dtype=dtype)
    elif coeff_mode == "1d":
        nlev, ny, nx = 8, 5, 6
        dtf_raw = jnp.asarray(rng.uniform(0.05, 0.4, (nlev - 1,)), dtype=dtype)
        inv_raw = jnp.asarray(rng.uniform(0.01, 0.1, (nlev,)), dtype=dtype)
        dtf_ref = jnp.broadcast_to(dtf_raw[:, None, None], (nlev - 1, ny, nx))
        inv_ref = jnp.broadcast_to(inv_raw[:, None, None], (nlev, ny, nx))
        extra = jnp.asarray(0.02, dtype=dtype)
    else:
        nlev, ny, nx = 8, 5, 6
        dtf_raw = jnp.asarray(rng.uniform(0.05, 0.4, (nlev - 1, ny, nx)), dtype=dtype)
        inv_raw = jnp.asarray(rng.uniform(0.01, 0.1, (nlev, ny, nx)), dtype=dtype)
        dtf_ref, inv_ref = dtf_raw, inv_raw
        extra = jnp.asarray(rng.uniform(0.0, 0.05, (nlev, ny, nx)), dtype=dtype)

    r1 = jnp.asarray(rng.standard_normal((nlev, ny, nx)), dtype=dtype)
    r2 = jnp.asarray(rng.standard_normal((nlev, ny, nx)), dtype=dtype)

    x1_s, x2_s = diffusion_thomas_solve_shared(dtf_raw, inv_raw, extra, (r1, r2))
    x1_ref = diffusion_thomas_solve(dtf_ref, inv_ref, extra, r1)
    x2_ref = diffusion_thomas_solve(dtf_ref, inv_ref, extra, r2)

    tol = 1e-6 if dtype == jnp.float32 else 1e-13
    np.testing.assert_allclose(np.asarray(x1_s), np.asarray(x1_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(x2_s), np.asarray(x2_ref), rtol=tol, atol=tol)

    if dtype == jnp.float64:
        w1 = jnp.asarray(rng.standard_normal((nlev, ny, nx)), dtype=dtype)
        w2 = jnp.asarray(rng.standard_normal((nlev, ny, nx)), dtype=dtype)

        def loss_shared(dtf_, inv_, r1_, r2_):
            a, b = diffusion_thomas_solve_shared(dtf_, inv_, extra, (r1_, r2_))
            return jnp.sum(a * w1) + jnp.sum(b * w2)

        def loss_ref(dtf_, inv_, r1_, r2_):
            a = diffusion_thomas_solve(dtf_, inv_, extra, r1_)
            b = diffusion_thomas_solve(dtf_, inv_, extra, r2_)
            return jnp.sum(a * w1) + jnp.sum(b * w2)

        g_s = jax.grad(loss_shared, argnums=(0, 1, 2, 3))(dtf_ref, inv_ref, r1, r2)
        g_r = jax.grad(loss_ref, argnums=(0, 1, 2, 3))(dtf_ref, inv_ref, r1, r2)
        for gs, gr in zip(g_s, g_r):
            np.testing.assert_allclose(np.asarray(gs), np.asarray(gr), rtol=1e-12, atol=1e-12)

        v = (
            jnp.asarray(rng.standard_normal(dtf_ref.shape), dtype=dtype),
            jnp.asarray(rng.standard_normal(inv_ref.shape), dtype=dtype),
            jnp.asarray(rng.standard_normal(r1.shape), dtype=dtype),
            jnp.asarray(rng.standard_normal(r2.shape), dtype=dtype),
        )
        _, jvp_s = jax.jvp(loss_shared, (dtf_ref, inv_ref, r1, r2), v)
        _, jvp_r = jax.jvp(loss_ref, (dtf_ref, inv_ref, r1, r2), v)
        np.testing.assert_allclose(float(jvp_s), float(jvp_r), rtol=1e-12, atol=1e-12)

        _, hvp_s = jax.jvp(lambda *a: jax.grad(loss_shared, argnums=(0, 1, 2, 3))(*a), (dtf_ref, inv_ref, r1, r2), v)
        _, hvp_r = jax.jvp(lambda *a: jax.grad(loss_ref, argnums=(0, 1, 2, 3))(*a), (dtf_ref, inv_ref, r1, r2), v)
        for hs, hr in zip(hvp_s, hvp_r):
            np.testing.assert_allclose(np.asarray(hs), np.asarray(hr), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_implicit_vmix_pair_and_gpu_batch_vs_dense_oracle(dtype):
    """Pair diffusion, pair change, scalar-K/1D-dz single solve, and GPU batch vs dense oracle."""
    rng = np.random.default_rng(202)
    ny, nx, nlev = 6, 8, 10
    T = jnp.asarray(15.0 + rng.standard_normal((ny, nx, nlev)), dtype=dtype)
    S = jnp.asarray(35.0 + 0.5 * rng.standard_normal((ny, nx, nlev)), dtype=dtype)
    u = jnp.asarray(0.2 * rng.standard_normal((ny, nx + 1, nlev)), dtype=dtype)
    K_t = jnp.asarray(rng.uniform(1e-5, 2e-2, (ny, nx, nlev - 1)), dtype=dtype)
    K_u = jnp.asarray(rng.uniform(1e-4, 5e-2, (ny, nx + 1, nlev - 1)), dtype=dtype)
    dz = jnp.asarray(rng.uniform(20.0, 400.0, (ny, nx, nlev)), dtype=dtype)
    dz_h = 0.5 * (dz[..., :-1] + dz[..., 1:])
    dz_u = jnp.asarray(rng.uniform(20.0, 400.0, (ny, nx + 1, nlev)), dtype=dtype)
    dz_hu = 0.5 * (dz_u[..., :-1] + dz_u[..., 1:])
    extra_u = jnp.zeros_like(u).at[..., -1].set(jnp.asarray(0.03, dtype=dtype))
    dt = 600.0

    def dense_solve(phi, K, h, hh, extra=None):
        phi64 = np.asarray(phi, dtype=np.float64)
        K64 = np.broadcast_to(np.asarray(K, dtype=np.float64), phi64.shape[:-1] + (nlev - 1,))
        h64 = np.broadcast_to(np.asarray(h, dtype=np.float64), phi64.shape)
        hh64 = np.broadcast_to(np.asarray(hh, dtype=np.float64), phi64.shape[:-1] + (nlev - 1,))
        ex64 = np.zeros_like(phi64) if extra is None else np.broadcast_to(np.asarray(extra, dtype=np.float64), phi64.shape)
        out = np.empty_like(phi64)
        for idx in np.ndindex(phi64.shape[:-1]):
            A = np.eye(nlev, dtype=np.float64) + np.diag(ex64[idx])
            for k in range(nlev - 1):
                f = dt * K64[idx][k] / hh64[idx][k]
                A[k, k] += f / h64[idx][k]
                A[k, k + 1] -= f / h64[idx][k]
                A[k + 1, k] -= f / h64[idx][k + 1]
                A[k + 1, k + 1] += f / h64[idx][k + 1]
            out[idx] = np.linalg.solve(A, phi64[idx])
        return out

    T_ref = dense_solve(T, K_t, dz, dz_h)
    S_ref = dense_solve(S, K_t, dz, dz_h)
    u_ref = dense_solve(u, K_u, dz_u, dz_hu, extra_u)

    T_new, S_new = implicit_vertical_diffusion_ocean_pair(T, S, K_t, dz, dz_h, dt)
    dT_p, dS_p = implicit_vertical_change_pair(T, S, K_t, dz, dz_h, dt)
    dT_1 = implicit_vertical_change(T, K_t, dz, dz_h, dt)
    u_new = implicit_vertical_diffusion_ocean(u, K_u, dz_u, dz_hu, dt, extra_diag=extra_u)

    tol = 2e-6 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(T_new), T_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(S_new), S_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(u_new), u_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dT_p), np.asarray(dT_1), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(T) + np.asarray(dT_p), T_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(S) + np.asarray(dS_p), S_ref, rtol=tol, atol=tol)

    # Scalar K + 1-D dz + per-level extra_diag (exercises GPU f32 broadcast guard)
    dz_1d = jnp.asarray(np.linspace(20.0, 200.0, nlev), dtype=dtype)
    dz_h1d = 0.5 * (dz_1d[:-1] + dz_1d[1:])
    K_scalar = jnp.asarray(1e-2, dtype=dtype)
    extra_1d = jnp.zeros((nlev,), dtype=dtype).at[-1].set(jnp.asarray(0.02, dtype=dtype))
    T_s1d = implicit_vertical_diffusion_ocean(T, K_scalar, dz_1d, dz_h1d, dt, extra_diag=extra_1d)
    dT_s1d = implicit_vertical_change(T, K_scalar, dz_1d, dz_h1d, dt)
    np.testing.assert_allclose(np.asarray(T_s1d), dense_solve(T, K_scalar, dz_1d, dz_h1d, extra_1d), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(T) + np.asarray(dT_s1d), dense_solve(T, K_scalar, dz_1d, dz_h1d), rtol=tol, atol=tol)

    # Exact column integral conservation (zero-flux BCs) on BOTH Thomas & cuSPARSE paths
    np.testing.assert_allclose(
        np.sum(np.asarray(T_new) * np.asarray(dz), axis=-1),
        np.sum(np.asarray(T) * np.asarray(dz), axis=-1),
        rtol=tol, atol=tol,
    )
    # Aligned pair-vs-single parity (same Thomas arithmetic on both CPU & GPU)
    T_1 = implicit_vertical_diffusion_ocean(T, K_t, dz, dz_h, dt)
    S_1 = implicit_vertical_diffusion_ocean(S, K_t, dz, dz_h, dt)
    np.testing.assert_allclose(np.asarray(T_new), np.asarray(T_1), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(S_new), np.asarray(S_1), rtol=tol, atol=tol)

    # Batched GPU f32 helper (honors LEGOESM_TRIDIAG=legacy, CPU, and f64 fallback)
    batched = implicit_vertical_solve_gpu_f32_batch([
        (T, K_t, dz, dz_h, dt, 0.0, True),
        (S, K_t, dz, dz_h, dt, 0.0, True),
        (u, K_u, dz_u, dz_hu, dt, extra_u, False),
    ])
    is_legacy = os.environ.get("LEGOESM_TRIDIAG", "").lower() == "legacy"
    if dtype == jnp.float64 or jax.default_backend() not in ("gpu", "cuda") or is_legacy:
        assert batched is None
    else:
        assert batched is not None
        np.testing.assert_allclose(np.asarray(batched[0]), np.asarray(dT_p), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(batched[1]), np.asarray(dS_p), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(batched[2]), u_ref, rtol=2e-6, atol=2e-6)
        # Column integral conservation on GPU cuSPARSE f32 path
        np.testing.assert_allclose(
            np.sum(np.asarray(batched[0]) * np.asarray(dz), axis=-1),
            0.0, atol=5e-4,
        )
        np.testing.assert_allclose(
            np.sum(np.asarray(batched[1]) * np.asarray(dz), axis=-1),
            0.0, atol=5e-4,
        )

        wT = jnp.asarray(rng.standard_normal(T.shape), dtype=jnp.float32)
        wu = jnp.asarray(rng.standard_normal(u.shape), dtype=jnp.float32)

        def batch_loss(T_in, u_in):
            res = implicit_vertical_solve_gpu_f32_batch([
                (T_in, K_t, dz, dz_h, dt, 0.0, True),
                (u_in, K_u, dz_u, dz_hu, dt, extra_u, False),
            ])
            return jnp.sum(res[0] * wT) + jnp.sum(res[1] * wu)

        gT, gu = jax.grad(batch_loss, argnums=(0, 1))(T, u)
        assert bool(jnp.all(jnp.isfinite(gT))) and bool(jnp.all(jnp.isfinite(gu)))
        dT_dir = jnp.asarray(rng.standard_normal(T.shape), dtype=jnp.float32)
        du_dir = jnp.asarray(rng.standard_normal(u.shape), dtype=jnp.float32)
        eps = 1e-2
        fd = (float(batch_loss(T + eps * dT_dir, u + eps * du_dir))
              - float(batch_loss(T - eps * dT_dir, u - eps * du_dir))) / (2 * eps)
        ad = float(jnp.sum(gT * dT_dir) + jnp.sum(gu * du_dir))
        np.testing.assert_allclose(ad, fd, rtol=5e-3, atol=1e-4)


@pytest.mark.parametrize("with_remainder", [True, False])
def test_model_apply_implicit_vmix_fp32_gpu_batch_parity_and_closure(with_remainder, monkeypatch):
    """fp32 LatLonCGridOceanModel._apply_implicit_vertical_mixing GPU cuSPARSE batch
    actually fires on CUDA, matches the LEGOESM_TRIDIAG=legacy Thomas path (with &
    without explicit nonzero T_lo/S_lo remainders, dt_mom_ratio=2, and
    zdf_drag_in_matrix=True), detects dropped remainders, and closes column heat & salt."""
    import legoesm.ocean.physics.vertical_mixing.implicit_solver as _ivm_mod
    import legoesm.ocean.physics.vertical_mixing as _ivm_pkg

    # Construct grid, vertical coord, and state in pure fp32 so dz_cell stays fp32
    # and the GPU cuSPARSE f32 batch path actually executes on CUDA devices.
    entry_policy = get_policy()
    entry_x64 = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    set_policy(PrecisionPolicy.fp32())
    try:
        grid = create_latlon_grid(n_lat=8, n_lon=16, radius=constants.R_earth, omega=constants.Omega)
        z_base = create_ocean_z_star(6, H_max=4000.0)
        H_bathy = jnp.full((8, 16), 3500.0, dtype=jnp.float32)
        H_bathy = H_bathy.at[0, :].set(0.0).at[-1, :].set(0.0)
        z = create_partial_cell_coordinate(z_base, H_bathy)
        st32 = rest_state_latlon_cgrid_ocean(grid, z, H_max=4000.0)
        st32 = st32._replace(H_bathy=st32.H_bathy.replace(data=H_bathy * st32.land_mask.data))
        rng = np.random.default_rng(250 + int(with_remainder))
        u_p = jnp.asarray(rng.normal(0.0, 0.1, st32.u.data.shape), dtype=jnp.float32)
        u_p = u_p.at[:, -1, :].set(u_p[:, 0, :]) * st32.u_mask.data[..., None]
        st32 = st32._replace(
            T=st32.T.replace(data=(st32.T.data + jnp.asarray(rng.normal(0.0, 0.5, st32.T.data.shape), dtype=jnp.float32)) * st32.land_mask.data[..., None]),
            S=st32.S.replace(data=(st32.S.data + jnp.asarray(rng.normal(0.0, 0.2, st32.S.data.shape), dtype=jnp.float32)) * st32.land_mask.data[..., None]),
            u=st32.u.replace(data=u_p),
            v=st32.v.replace(data=jnp.asarray(rng.normal(0.0, 0.1, st32.v.data.shape), dtype=jnp.float32) * st32.v_mask.data[..., None]),
        )
        if with_remainder:
            assert st32.T_lo is not None and st32.S_lo is not None
            # Seed explicit sub-ULP nonzero remainders (~4e-7, below fp32 ULP of
            # T~20 / S~35) so they live strictly in the remainder slot.
            t_lo_seed = jnp.asarray(rng.uniform(2e-7, 4e-7, st32.T.data.shape), dtype=jnp.float32) * st32.land_mask.data[..., None]
            s_lo_seed = jnp.asarray(rng.uniform(2e-7, 4e-7, st32.S.data.shape), dtype=jnp.float32) * st32.land_mask.data[..., None]
            st32 = st32._replace(
                T_lo=st32.T_lo.replace(data=t_lo_seed),
                S_lo=st32.S_lo.replace(data=s_lo_seed),
            )
        else:
            st32 = st32._replace(T_lo=None, S_lo=None)

        cfg = LatLonCGridOceanConfig.from_flat(
            use_conservation_fixer=False,
            fix_eta_drift=False,
            implicit_vertical_mixing=True,
            K_v=1e-2,
            A_v=5e-2,
            bottom_drag_scheme="nemo_linear",
            zdf_drag_in_matrix=True,
            barotropic_drag_substep=True,
            zdf_baroclinic_only=True,
            bottom_drag_r=5e-4,
            frictional_heating=False,
        )
        model = LatLonCGridOceanModel(grid, z, cfg)
        dt = 600.0
        dt_mom = 300.0

        # Spy on implicit_vertical_solve_gpu_f32_batch so we prove CUDA runs cuSPARSE
        # on the fast call and takes the Thomas fallback on the legacy call.
        orig_batch = _ivm_mod.implicit_vertical_solve_gpu_f32_batch
        batch_outcomes: list[bool] = []

        def _spy_batch(systems):
            res = orig_batch(systems)
            batch_outcomes.append(res is not None)
            return res

        monkeypatch.setattr(_ivm_mod, "implicit_vertical_solve_gpu_f32_batch", _spy_batch)
        monkeypatch.setattr(_ivm_pkg, "implicit_vertical_solve_gpu_f32_batch", _spy_batch)

        monkeypatch.setenv("LEGOESM_TRIDIAG", "")
        out_fast = model._apply_implicit_vertical_mixing(
            st32, dt, None, K_v_phys=None, A_v_phys=None, K33_iso=None,
            dt_mom=dt_mom, surface_tracer_forcing=None,
        )
        monkeypatch.setenv("LEGOESM_TRIDIAG", "legacy")
        out_ref = model._apply_implicit_vertical_mixing(
            st32, dt, None, K_v_phys=None, A_v_phys=None, K33_iso=None,
            dt_mom=dt_mom, surface_tracer_forcing=None,
        )

        # Sub-ULP mixing test (with_remainder=True): with small K_v=1e-6, dT/dS ~ 1e-8
        # is smaller than fp32 ULP at T~20 / S~35, so the entire diffusive change
        # lives in T_lo / S_lo; dropping remainders loses 100% of the mixing signal.
        sub_fast = sub_ref = None
        if with_remainder:
            cfg_sub = LatLonCGridOceanConfig.from_flat(
                use_conservation_fixer=False,
                fix_eta_drift=False,
                implicit_vertical_mixing=True,
                K_v=1e-6,
                A_v=5e-2,
                bottom_drag_scheme="nemo_linear",
                zdf_drag_in_matrix=True,
                barotropic_drag_substep=True,
                zdf_baroclinic_only=True,
                bottom_drag_r=5e-4,
                frictional_heating=False,
            )
            model_sub = LatLonCGridOceanModel(grid, z, cfg_sub)
            monkeypatch.setenv("LEGOESM_TRIDIAG", "")
            sub_fast = model_sub._apply_implicit_vertical_mixing(
                st32, dt, None, K_v_phys=None, A_v_phys=None, K33_iso=None,
                dt_mom=dt_mom, surface_tracer_forcing=None,
            )
            monkeypatch.setenv("LEGOESM_TRIDIAG", "legacy")
            sub_ref = model_sub._apply_implicit_vertical_mixing(
                st32, dt, None, K_v_phys=None, A_v_phys=None, K33_iso=None,
                dt_mom=dt_mom, surface_tracer_forcing=None,
            )
    finally:
        set_policy(entry_policy)
        jax.config.update("jax_enable_x64", entry_x64)

    expected_calls = [True, False, True, False] if with_remainder else [True, False]
    if jax.default_backend() in ("gpu", "cuda"):
        assert batch_outcomes == expected_calls, f"expected {expected_calls}, got {batch_outcomes}"
    else:
        assert batch_outcomes == [False] * len(expected_calls)

    for fname in ("T", "S", "u", "v"):
        a = np.asarray(getattr(out_fast, fname).data)
        b = np.asarray(getattr(out_ref, fname).data)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

    # Column heat & salt conservation on wet columns + explicit remainder verification
    h_k = np.asarray(compute_layer_thickness(st32.eta.data, st32.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m), dtype=np.float64)
    wet = np.asarray(st32.land_mask.data) > 0.5
    for fname, lo_name in (("T", "T_lo"), ("S", "S_lo")):
        q_in = np.asarray(getattr(st32, fname).data, dtype=np.float64)
        q_out = np.asarray(getattr(out_fast, fname).data, dtype=np.float64)
        q_ref = np.asarray(getattr(out_ref, fname).data, dtype=np.float64)
        if with_remainder:
            assert getattr(out_fast, lo_name) is not None
            assert getattr(out_ref, lo_name) is not None
            lo_in = np.asarray(getattr(st32, lo_name).data, dtype=np.float64)
            lo_fast = np.asarray(getattr(out_fast, lo_name).data, dtype=np.float64)
            lo_ref = np.asarray(getattr(out_ref, lo_name).data, dtype=np.float64)
            start = (q_in + lo_in)[wet]
            # Compare compensated CHANGE (not total) with an absolute-only tolerance
            # derived from the change magnitude, and prove the exact same comparator
            # rejects both dropped-remainder and dropped-mixing defects.
            d_stiff_fast = (q_out + lo_fast)[wet] - start
            d_stiff_ref = (q_ref + lo_ref)[wet] - start
            tol_stiff = 5e-3 * float(np.max(np.abs(d_stiff_ref)))
            assert tol_stiff > 0.0
            np.testing.assert_allclose(d_stiff_fast, d_stiff_ref, rtol=0.0, atol=tol_stiff)

            # Sub-ULP mixing change (K_v=1e-6): entire mixing change lives in lo slot.
            s_fast_hi = np.asarray(getattr(sub_fast, fname).data, dtype=np.float64)
            s_fast_lo = np.asarray(getattr(sub_fast, lo_name).data, dtype=np.float64)
            s_ref_hi = np.asarray(getattr(sub_ref, fname).data, dtype=np.float64)
            s_ref_lo = np.asarray(getattr(sub_ref, lo_name).data, dtype=np.float64)
            d_sub_fast = (s_fast_hi[wet] + s_fast_lo[wet]) - start
            d_sub_ref = (s_ref_hi[wet] + s_ref_lo[wet]) - start
            tol_sub = 5e-3 * float(np.max(np.abs(d_sub_ref)))
            assert tol_sub > 0.0
            np.testing.assert_allclose(d_sub_fast, d_sub_ref, rtol=0.0, atol=tol_sub)
            # Same comparator MUST reject both dropped remainders and zero mixing
            with pytest.raises(AssertionError):
                np.testing.assert_allclose(s_fast_hi[wet] - start, d_sub_ref, rtol=0.0, atol=tol_sub)
            with pytest.raises(AssertionError):
                np.testing.assert_allclose(np.zeros_like(d_sub_ref), d_sub_ref, rtol=0.0, atol=tol_sub)
            q_in = q_in + lo_in
            q_out = q_out + lo_fast
        c_in = np.sum(q_in * h_k, axis=-1)[wet]
        c_out = np.sum(q_out * h_k, axis=-1)[wet]
        np.testing.assert_allclose(c_out, c_in, rtol=2e-6, atol=1e-3)


# ---------------------------------------------------------------------------
# 2. eta_floor.clamp_and_redistribute parity, conservation & AD
# ---------------------------------------------------------------------------

def test_eta_floor_fused_reduction_parity_conservation_and_ad():
    """Fused 2-channel reduction matches independent reference, conserves volume, AD==FD."""
    rng = np.random.default_rng(303)
    ny, nx = 10, 16
    mask = np.ones((ny, nx), dtype=np.float64)
    mask[0, :] = 0.0
    mask[-1, :] = 0.0
    mask[4:6, 7:9] = 0.0
    area = rng.uniform(1e9, 4e9, (ny, nx))
    eta_floor = np.full((ny, nx), -10.0)
    eta = rng.normal(0.0, 2.0, (ny, nx)) * mask
    eta[2, 3] = -15.0
    eta[3, 5] = -12.0

    e_ref = eta.copy()
    for _ in range(3):
        wa = area * mask
        clamped = np.maximum(e_ref, eta_floor) * mask
        deficit = np.sum((clamped - e_ref) * wa)
        above = (clamped > eta_floor + 1e-12) * mask
        above_area = np.sum(above * wa)
        shift = np.where(above_area > 0.0, deficit / np.maximum(above_area, 1.0), 0.0)
        e_ref = (clamped - shift * above) * mask

    e_opt = clamp_and_redistribute(
        jnp.asarray(eta), jnp.asarray(eta_floor), jnp.asarray(mask), jnp.asarray(area), n_iter=3,
    )
    np.testing.assert_allclose(np.asarray(e_opt), e_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        float(jnp.sum(e_opt * jnp.asarray(area * mask))),
        float(np.sum(eta * area * mask)),
        rtol=1e-13, atol=1e-12,
    )
    w = jnp.asarray(rng.standard_normal((ny, nx)))
    loss = lambda e: jnp.sum(clamp_and_redistribute(e, jnp.asarray(eta_floor), jnp.asarray(mask), jnp.asarray(area), n_iter=3) * w)
    g = jax.grad(loss)(jnp.asarray(eta))
    d = jnp.asarray(rng.standard_normal((ny, nx))) * jnp.asarray(mask)
    eps = 1e-6
    fd = (float(loss(jnp.asarray(eta) + eps * d)) - float(loss(jnp.asarray(eta) - eps * d))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(g * d)), fd, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. frictional_heat._potential_energy_change batched Gauss parity + AD
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("eos_name", ["wright", "linear", "unesco80", "nemo_teos10", "veros_gsw", "custom_stack"])
def test_potential_energy_change_batched_gauss_parity_and_ad(eos_name):
    """vmap-over-pressure 4-point Gauss quadrature matches independent looped oracle to fp64 round-off."""
    rng = np.random.default_rng(404)
    T = jnp.asarray(rng.uniform(2.0, 22.0, (4, 6, 8)))
    S = jnp.asarray(rng.uniform(32.0, 37.0, (4, 6, 8)))
    dT = jnp.asarray(rng.normal(0.0, 1e-3, (4, 6, 8)))
    dS = jnp.asarray(rng.normal(0.0, 1e-4, (4, 6, 8)))
    h = jnp.asarray(rng.uniform(50.0, 500.0, (4, 6, 8)))
    depth = layer_depth(h, jnp.zeros((4, 6)))
    rho_0, g = constants.rho_ocean, constants.g

    if eos_name == "custom_stack":
        # Custom nonlinear EOS requiring identically-shaped (t, s, p) via jnp.stack
        def eos_fn(t, s, p):
            feats = jnp.stack([t, s, p * 1e-7], axis=-1)
            return rho_0 - 0.18 * feats[..., 0] + 0.76 * feats[..., 1] + 0.45 * feats[..., 2] - 0.002 * feats[..., 0] * feats[..., 2]
    else:
        eos_fn = make_eos_fn(eos_name, LinearEOSConfig())

    def oracle(T_, S_, dT_, dS_):
        S_safe = jnp.maximum(S_, 1e-10)
        gauss = (0.5 - 12**-0.5, 0.5 + 12**-0.5)
        heights = [depth + (x - 0.5) * h for x in gauss]
        _, change = jax.jvp(
            lambda t, s: 0.25 * sum(z * eos_fn(t, s, rho_0 * g * z * x) for z in heights for x in gauss),
            (T_, S_safe), (dT_, dS_),
        )
        return -g / rho_0 * jnp.sum(change, axis=-1)

    got = _potential_energy_change(T, S, dT, dS, h, depth, eos_fn, rho_0, g)
    want = oracle(T, S, dT, dS)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-13, atol=1e-13)

    # Planted defect control: perturbing dT must fail parity
    bad = _potential_energy_change(T, S, dT * 1.05, dS, h, depth, eos_fn, rho_0, g)
    assert float(jnp.max(jnp.abs(bad - want))) > 1e-2 * float(jnp.max(jnp.abs(want)))

    # Reverse-mode AD parity to fp64 round-off
    w = jnp.asarray(rng.standard_normal((4, 6)))
    g_opt = jax.grad(lambda t, s: jnp.sum(_potential_energy_change(t, s, dT, dS, h, depth, eos_fn, rho_0, g) * w), (0, 1))(T, S)
    g_ref = jax.grad(lambda t, s: jnp.sum(oracle(t, s, dT, dS) * w), (0, 1))(T, S)
    for go, gr in zip(g_opt, g_ref):
        np.testing.assert_allclose(np.asarray(go), np.asarray(gr), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("nx", [4, 6])
def test_potential_energy_change_1d_vertical_profile_broadcast(nx):
    """1-D (nlev,) h/depth broadcast cleanly against (ny, nx, nlev) T/S even when nx == 4."""
    rng = np.random.default_rng(415 + nx)
    ny, nlev = 3, 8
    T = jnp.asarray(rng.uniform(2.0, 22.0, (ny, nx, nlev)))
    S = jnp.asarray(rng.uniform(32.0, 37.0, (ny, nx, nlev)))
    dT = jnp.asarray(rng.normal(0.0, 1e-3, (ny, nx, nlev)))
    dS = jnp.asarray(rng.normal(0.0, 1e-4, (ny, nx, nlev)))
    h_1d = jnp.asarray(np.linspace(50.0, 400.0, nlev))
    depth_1d = jnp.cumsum(h_1d) - 0.5 * h_1d
    eos_fn = make_eos_fn("wright", LinearEOSConfig())
    rho_0, g = constants.rho_ocean, constants.g

    got = _potential_energy_change(T, S, dT, dS, h_1d, depth_1d, eos_fn, rho_0, g)
    want = _potential_energy_change(
        T, S, dT, dS,
        jnp.broadcast_to(h_1d, T.shape),
        jnp.broadcast_to(depth_1d, T.shape),
        eos_fn, rho_0, g,
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Spectral ocean fused SH parity (ALL 5 tendencies + fixer) & AD
# ---------------------------------------------------------------------------

def _unfused_spectral_ocean_tendencies_oracle(
    state, grid, z_coord, config, *,
    flip_chi_y_sign: bool = False,
    swap_av_channels: bool = False,
    flip_ey_sign: bool = False,
):
    """Independent unfused SH oracle using canonical public gaussian.py operators."""
    a = grid.radius
    g = config.g
    rho_0 = config.rho_0
    mask = state.land_mask_grid.data
    mask_3d = mask[..., None]
    lap = grid.lap[:, None]
    inv_lap_safe = jnp.where(lap == 0.0, jnp.inf, lap)
    cos_lat_3d = grid.cos_lat[:, None, None]
    cos_lat_safe = jnp.maximum(cos_lat_3d, 1.0e-6)
    im_over_a = (1j * grid.ms.astype(grid.Pnm.dtype) / a)[:, None]
    one_over_a = 1.0 / a

    u_cos, v_cos = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
    vor = sh_synthesis_3d(grid, state.vor_hat.data) * mask_3d
    T = sh_synthesis_3d(grid, state.T_hat.data)
    S = sh_synthesis_3d(grid, state.S_hat.data)
    eta = sh_synthesis_3d(grid, state.eta_hat.data[:, None])[..., 0] * mask
    H_bathy = sh_synthesis_3d(grid, state.H_bathy_hat.data[:, None])[..., 0].real
    H_bathy = jnp.maximum(H_bathy, 1.0) * mask + (1.0 - mask)
    eta_floor = jnp.asarray(config.min_water_column_m, dtype=eta.real.dtype) - H_bathy
    eta_safe = jnp.maximum(eta.real, eta_floor) * mask

    u = u_cos / cos_lat_safe * mask_3d
    v = v_cos / cos_lat_safe * mask_3d
    J = compute_ocean_jacobian(eta_safe, H_bathy, z_coord, min_water_column_m=config.min_water_column_m)
    h_k = compute_layer_thickness(eta_safe, H_bathy, z_coord, min_water_column_m=config.min_water_column_m)

    eos_fn = make_eos_fn(config.eos, getattr(config, "eos_linear", None))
    rho, compression = boussinesq_density(T.real, S.real, h_k.real, eos_fn, rho_0, g, eta=eta_safe[..., None])
    rho_prime = rho - rho_0
    dp_layer = rho_prime * g * h_k.real
    p_prime = jnp.cumsum(dp_layer, axis=-1) - 0.5 * dp_layer - 0.125 * g * compression * h_k.real**2

    KE_cos2 = 0.5 * (u_cos.real**2 + v_cos.real**2)
    abs_vor = vor + grid.f[..., None]

    # Independent gradients via canonical spectral_gradient_3d
    eta_x, eta_y = spectral_gradient_3d(grid, sh_analysis_3d(grid, eta_safe[..., None]))
    H_x, H_y = spectral_gradient_3d(grid, sh_analysis_3d(grid, H_bathy[..., None]))
    m_x, m_y = spectral_gradient_3d(grid, sh_analysis_3d(grid, mask[..., None]))

    dsigma = z_coord.dz_ref / z_coord.H_max
    if config.eta_hyperdiff_coeff > 0:
        phi_hat = spectral_hyperdiffusion(
            grid, state.eta_hat.data, config.eta_hyperdiff_coeff, config.hyperdiff_order,
        )[:, None] / inv_lap_safe
        grad_phi_x, grad_phi_y = spectral_gradient_3d(grid, phi_hat)
        hu_cos_pre = (h_k.real * u_cos - grad_phi_x * dsigma * cos_lat_3d) * mask_3d
        hv_cos_pre = (h_k.real * v_cos - grad_phi_y * dsigma * cos_lat_3d) * mask_3d
    else:
        grad_phi_x = grad_phi_y = None
        hu_cos_pre = h_k.real * u_cos * mask_3d
        hv_cos_pre = h_k.real * v_cos * mask_3d

    div_hv_hat = im_over_a * sh_analysis_oc2_3d(grid, hu_cos_pre) - one_over_a * sh_analysis_dmu_3d(grid, hv_cos_pre)
    div_hv_pre = sh_synthesis_3d(grid, div_hv_hat).real * mask_3d

    w_inner = -jnp.cumsum(div_hv_pre[..., ::-1], axis=-1)[..., ::-1]
    w_euler = jnp.pad(w_inner, ((0, 0), (0, 0), (0, 1)))
    sigma = (z_coord.z_half_ref + z_coord.H_max) / z_coord.H_max
    w = w_euler - sigma * w_euler[..., 0:1]

    A_vor = abs_vor * u_cos * mask_3d
    B_vor = abs_vor * v_cos * mask_3d
    vert_adv_u = vertical_advection_ocean(u.real, w, z_coord, J.real, face="mean")
    vert_adv_v = vertical_advection_ocean(v.real, w, z_coord, J.real, face="mean")
    pressure_potential = p_prime / rho_0 + (g * eta_safe)[..., None]
    frac = 1.0 + (z_coord.z_half_ref[:-1] + z_coord.z_half_ref[1:]) / (2.0 * z_coord.H_max)
    b_prime = g * rho_prime / rho_0
    slope_u = -b_prime * (frac * eta_x + (frac - 1.0) * H_x)
    slope_v = -b_prime * (frac * eta_y + (frac - 1.0) * H_y)
    vert_u_cos = ((vert_adv_u + slope_u) * mask_3d + pressure_potential * m_x) * cos_lat_3d
    vert_v_cos = ((vert_adv_v + slope_v) * mask_3d + pressure_potential * m_y) * cos_lat_3d

    A_oc2, A_dmu = sh_analysis_oc2_3d(grid, A_vor), sh_analysis_dmu_3d(grid, A_vor)
    B_oc2, B_dmu = sh_analysis_oc2_3d(grid, B_vor), sh_analysis_dmu_3d(grid, B_vor)
    vu_oc2, vu_dmu = sh_analysis_oc2_3d(grid, vert_u_cos), sh_analysis_dmu_3d(grid, vert_u_cos)
    vv_oc2, vv_dmu = sh_analysis_oc2_3d(grid, vert_v_cos), sh_analysis_dmu_3d(grid, vert_v_cos)
    pres_hat = sh_analysis_3d(grid, pressure_potential * mask_3d)
    KE_oc2 = sh_analysis_oc2_3d(grid, KE_cos2 * mask_3d)
    E_hat = KE_oc2 + pres_hat

    dvor_hat = -(im_over_a * A_oc2 - one_over_a * B_dmu) + (im_over_a * vv_oc2 + one_over_a * vu_dmu)
    ddiv_hat = (im_over_a * B_oc2 + one_over_a * A_dmu) - grid.lap[:, None] * E_hat + (im_over_a * vu_oc2 - one_over_a * vv_dmu)

    fric_vor = jnp.zeros_like(dvor_hat)
    fric_div = jnp.zeros_like(ddiv_hat)
    if config.A_h > 0:
        fric_vor = fric_vor + config.A_h * lap * state.vor_hat.data
        fric_div = fric_div + config.A_h * lap * state.div_hat.data
    if config.A_v > 0:
        vdu = vertical_diffusion(u.real, z_coord, J.real, config.A_v) * mask_3d * cos_lat_3d
        vdv = vertical_diffusion(v.real, z_coord, J.real, config.A_v) * mask_3d * cos_lat_3d
        if swap_av_channels:
            vdu, vdv = vdv, vdu
        fric_vor = fric_vor + im_over_a * sh_analysis_oc2_3d(grid, vdv) + one_over_a * sh_analysis_dmu_3d(grid, vdu)
        fric_div = fric_div + im_over_a * sh_analysis_oc2_3d(grid, vdu) - one_over_a * sh_analysis_dmu_3d(grid, vdv)
    if config.hyperdiff_coeff > 0:
        fric_vor = fric_vor + spectral_hyperdiffusion_3d(grid, state.vor_hat.data, config.hyperdiff_coeff, config.hyperdiff_order, wind=True)
        fric_div = fric_div + spectral_hyperdiffusion_3d(grid, state.div_hat.data, config.hyperdiff_coeff, config.hyperdiff_order, wind=True)
    dvor_hat = dvor_hat + fric_vor
    ddiv_hat = ddiv_hat + fric_div

    # Tracers (unfused T and S separately, using canonical spectral_gradient_3d)
    diffuses = config.K_h > 0 or config.hyperdiff_coeff > 0
    dtr_grids = []
    mixed_list = []
    for q_hat, q_grid in ((state.T_hat.data, T.real), (state.S_hat.data, S.real)):
        uq = q_grid * hu_cos_pre
        vq = q_grid * hv_cos_pre
        lat_div_q = None
        if diffuses:
            chi_q = config.K_h * q_hat + spectral_hyperdiffusion_3d(grid, q_hat, config.hyperdiff_coeff, config.hyperdiff_order) / inv_lap_safe
            cx_q, cy_q = spectral_gradient_3d(grid, chi_q)
            if flip_chi_y_sign:
                cy_q = -cy_q
            h_cos = h_k.real * cos_lat_3d * mask_3d
            lu, lv = h_cos * cx_q, h_cos * cy_q
            uq, vq = uq - lu, vq - lv
            if config.frictional_heating:
                lat_div_q = sh_synthesis_3d(
                    grid, im_over_a * sh_analysis_oc2_3d(grid, lu) - one_over_a * sh_analysis_dmu_3d(grid, lv),
                ).real * mask_3d
        fdiv_q = sh_synthesis_3d(
            grid, im_over_a * sh_analysis_oc2_3d(grid, uq) - one_over_a * sh_analysis_dmu_3d(grid, vq),
        ).real
        t_div = (q_grid * div_hv_pre - fdiv_q) / jnp.maximum(h_k.real, 1e-10) * mask_3d
        t_vadv = vertical_advection_ocean(q_grid, w, z_coord, J.real, face="thickness_mean") * mask_3d
        dq = t_div + t_vadv
        m_q = jnp.zeros_like(q_grid)
        if lat_div_q is not None:
            m_q = m_q + lat_div_q
        if config.K_v > 0:
            tvd = vertical_diffusion(q_grid, z_coord, J.real, config.K_v)
            dq = dq + tvd * mask_3d
            m_q = m_q + h_k.real * tvd
        dtr_grids.append(dq)
        mixed_list.append(m_q)

    if config.frictional_heating:
        depth = layer_depth(h_k.real, eta_safe)
        fu_cos, fv_cos = uv_from_vordiv_3d(grid, fric_vor, fric_div)
        if config.eta_hyperdiff_coeff > 0:
            E_col_hat = jnp.matmul(E_hat, dsigma, precision="highest")[:, None]
            e_x, e_y = spectral_gradient_3d(grid, E_col_hat)
            if flip_ey_sign:
                e_y = -e_y
            eta_hd_loss = (
                grad_phi_x[..., 0] * (e_x[..., 0] - jnp.sum(slope_u * dsigma, axis=-1))
                + grad_phi_y[..., 0] * (e_y[..., 0] - jnp.sum(slope_v * dsigma, axis=-1))
            )
        else:
            eta_hd_loss = 0.0
        col_loss = (
            -jnp.sum(h_k.real * (u.real * fu_cos.real + v.real * fv_cos.real), axis=-1) / cos_lat_safe[..., 0]
            + eta_hd_loss
        )
        if diffuses or config.K_v > 0:
            col_loss = col_loss - potential_energy_of_mixing(
                T.real, S.real, mixed_list[0], mixed_list[1], h_k.real, depth, eos_fn, config.rho_0, config.g,
            )
        dT_heat = col_loss / (jnp.sum(h_k.real, axis=-1) * column_heat_capacity(
            T.real, S.real, h_k.real, depth, eos_fn, config.rho_0, config.g,
        ))
        dtr_grids[0] = dtr_grids[0] + jnp.broadcast_to(dT_heat[..., None] * mask_3d, h_k.shape)

    dT_hat = sh_analysis_3d(grid, dtr_grids[0])
    dS_hat = sh_analysis_3d(grid, dtr_grids[1])
    deta_hat = sh_analysis(grid, -jnp.sum(div_hv_pre, axis=-1) * mask)
    return {
        "vor_hat": dvor_hat,
        "div_hat": ddiv_hat,
        "T_hat": dT_hat,
        "S_hat": dS_hat,
        "eta_hat": deta_hat,
    }


def _unfused_spectral_conservation_fixer_oracle(
    state_new, state_old, grid, z_coord, config, *, drop_salt_corr: bool = False,
):
    """Independent unfused conservation fixer using separate SH transforms."""
    mask = state_old.land_mask_grid.data
    mask_3d = mask[..., None]
    area = (grid.radius ** 2) * grid.weights[:, None] * (2.0 * np.pi / grid.n_lon)
    wa = mask * area

    eta_old = sh_synthesis_3d(grid, state_old.eta_hat.data[:, None])[..., 0].real * mask
    eta_new = sh_synthesis_3d(grid, state_new.eta_hat.data[:, None])[..., 0].real * mask
    H_bathy = sh_synthesis_3d(grid, state_old.H_bathy_hat.data[:, None])[..., 0].real
    H_bathy = jnp.maximum(H_bathy, 1.0) * mask + (1.0 - mask)
    eta_floor = jnp.asarray(config.min_water_column_m, dtype=eta_new.dtype) - H_bathy
    eta_new = jnp.maximum(eta_new, eta_floor) * mask
    eta_corr = (jnp.sum(eta_old * wa) - jnp.sum(eta_new * wa)) / jnp.maximum(jnp.sum(wa), 1.0)
    eta_fixed = jnp.maximum(eta_new + eta_corr * mask, eta_floor) * mask

    h_old = compute_layer_thickness(eta_old, H_bathy, z_coord, min_water_column_m=config.min_water_column_m)
    h_new = compute_layer_thickness(eta_fixed, H_bathy, z_coord, min_water_column_m=config.min_water_column_m)
    T_old = sh_synthesis_3d(grid, state_old.T_hat.data).real
    T_new = sh_synthesis_3d(grid, state_new.T_hat.data).real
    S_old = sh_synthesis_3d(grid, state_old.S_hat.data).real
    S_new = sh_synthesis_3d(grid, state_new.S_hat.data).real

    vol = jnp.maximum(jnp.sum(jnp.sum(h_new, axis=-1) * wa), 1.0)
    heat_corr = (jnp.sum(jnp.sum(T_old * h_old, axis=-1) * wa) - jnp.sum(jnp.sum(T_new * h_new, axis=-1) * wa)) / vol
    salt_corr = 0.0 if drop_salt_corr else (jnp.sum(jnp.sum(S_old * h_old, axis=-1) * wa) - jnp.sum(jnp.sum(S_new * h_new, axis=-1) * wa)) / vol
    return {
        "eta_hat": sh_analysis(grid, eta_fixed).astype(state_new.eta_hat.data.dtype),
        "T_hat": sh_analysis_3d(grid, T_new + heat_corr * mask_3d),
        "S_hat": sh_analysis_3d(grid, S_new + salt_corr * mask_3d),
    }


def test_spectral_ocean_fast_path_parity_and_ad():
    """Fused spectral ocean tendencies + fixer match independent unfused SH oracle."""
    grid = create_gaussian_grid(12, radius=constants.R_earth, omega=constants.Omega)
    z = create_ocean_z_star(4, H_max=4000.0)
    st = rest_state_spectral_ocean(grid, z, H_max=4000.0, land_lat_threshold=80.0)
    rng = np.random.default_rng(505)
    pert = jnp.asarray(rng.normal(0.0, 0.5, (grid.n_lat, grid.n_lon, 4)))
    pert_v = jnp.asarray(rng.normal(0.0, 1.0, (grid.n_lat, grid.n_lon, 4)))
    pert_d = jnp.asarray(rng.normal(0.0, 0.5, (grid.n_lat, grid.n_lon, 4)))
    pert2d = jnp.asarray(rng.normal(0.0, 0.4, (grid.n_lat, grid.n_lon)))
    st = st._replace(
        vor_hat=st.vor_hat.replace(data=sh_analysis_3d(grid, pert_v * 1e-4)),
        div_hat=st.div_hat.replace(data=sh_analysis_3d(grid, pert_d * 5e-5)),
        T_hat=st.T_hat.replace(data=st.T_hat.data + sh_analysis_3d(grid, pert)),
        S_hat=st.S_hat.replace(data=st.S_hat.data + sh_analysis_3d(grid, pert * 0.4)),
        eta_hat=st.eta_hat.replace(data=sh_analysis(grid, pert2d)),
    )
    # Use strong A_v, A_h, and eta_hyperdiff_coeff so rewritten A_v channels and
    # eta_hd_loss contribute cleanly above round-off.
    cfg = SpectralOceanConfig(
        A_h=1e5, K_h=1e4, A_v=2.0, K_v=1e-2,
        hyperdiff_coeff=1e15, eta_hyperdiff_coeff=1e16,
        frictional_heating=True, use_conservation_fixer=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = SpectralOceanModel(grid, z, cfg)

    t_opt = spectral_ocean_tendencies(
        st, grid, z, cfg, _grad_op=model._grad_op, _flux_div_op=model._flux_div_op,
    )
    t_ref = _unfused_spectral_ocean_tendencies_oracle(st, grid, z, cfg)
    for f in ("vor_hat", "div_hat", "T_hat", "S_hat", "eta_hat"):
        ref_arr = np.asarray(t_ref[f])
        scale = max(float(np.max(np.abs(ref_arr))), 1e-30)
        np.testing.assert_allclose(
            np.asarray(getattr(t_opt, f).data),
            ref_arr,
            rtol=1e-10, atol=1e-10 * scale,
        )

    # Planted defect controls: (1) flipped chi_y sign, (2) swapped A_v channels,
    # (3) flipped e_y sign in eta_hd_loss — each MUST be detected cleanly.
    t_bad_chi = _unfused_spectral_ocean_tendencies_oracle(st, grid, z, cfg, flip_chi_y_sign=True)
    assert float(jnp.max(jnp.abs(t_opt.T_hat.data - t_bad_chi["T_hat"]))) > 1e-4 * float(jnp.max(jnp.abs(t_ref["T_hat"])))

    t_bad_av = _unfused_spectral_ocean_tendencies_oracle(st, grid, z, cfg, swap_av_channels=True)
    assert float(jnp.max(jnp.abs(t_opt.vor_hat.data - t_bad_av["vor_hat"]))) > 1e-5 * float(jnp.max(jnp.abs(t_ref["vor_hat"])))

    # Isolate eta_hd_loss at zero wind with strong eta_hyperdiff_coeff so
    # eta_hd_loss dominates T_hat and flipping e_y sign produces a loud discrepancy.
    st_rest_v = st._replace(
        vor_hat=st.vor_hat.replace(data=jnp.zeros_like(st.vor_hat.data)),
        div_hat=st.div_hat.replace(data=jnp.zeros_like(st.div_hat.data)),
    )
    cfg_ehd = cfg._replace(K_h=0.0, K_v=0.0, hyperdiff_coeff=0.0, A_h=0.0, A_v=0.0, eta_hyperdiff_coeff=1e17)
    t_ehd_opt = spectral_ocean_tendencies(st_rest_v, grid, z, cfg_ehd, _grad_op=model._grad_op, _flux_div_op=model._flux_div_op)
    t_ehd_ref = _unfused_spectral_ocean_tendencies_oracle(st_rest_v, grid, z, cfg_ehd)
    t_ehd_bad = _unfused_spectral_ocean_tendencies_oracle(st_rest_v, grid, z, cfg_ehd, flip_ey_sign=True)
    ehd_scale = max(float(np.max(np.abs(np.asarray(t_ehd_ref["T_hat"])))), 1e-30)
    np.testing.assert_allclose(np.asarray(t_ehd_opt.T_hat.data), np.asarray(t_ehd_ref["T_hat"]), rtol=1e-10, atol=1e-10 * ehd_scale)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(np.asarray(t_ehd_opt.T_hat.data), np.asarray(t_ehd_bad["T_hat"]), rtol=1e-10, atol=1e-10 * ehd_scale)
    assert float(jnp.max(jnp.abs(t_ehd_opt.T_hat.data - t_ehd_bad["T_hat"]))) > 1e-3 * ehd_scale

    # Conservation fixer parity (eta_hat, T_hat, AND S_hat vs unfused oracle + planted salt defect)
    st_cand = st._replace(
        T_hat=st.T_hat.replace(data=st.T_hat.data + 120.0 * t_opt.T_hat.data + sh_analysis_3d(grid, jnp.full((grid.n_lat, grid.n_lon, 4), 0.15))),
        S_hat=st.S_hat.replace(data=st.S_hat.data + 120.0 * t_opt.S_hat.data + sh_analysis_3d(grid, jnp.full((grid.n_lat, grid.n_lon, 4), 0.25))),
        eta_hat=st.eta_hat.replace(data=st.eta_hat.data + 120.0 * t_opt.eta_hat.data + sh_analysis(grid, jnp.full((grid.n_lat, grid.n_lon), 0.05))),
    )
    fixed_opt = _spectral_conservation_fixer(st_cand, st, grid, z, cfg)
    fixed_ref = _unfused_spectral_conservation_fixer_oracle(st_cand, st, grid, z, cfg)
    for f in ("eta_hat", "T_hat", "S_hat"):
        ref_arr = np.asarray(fixed_ref[f])
        scale = max(float(np.max(np.abs(ref_arr))), 1e-30)
        np.testing.assert_allclose(np.asarray(getattr(fixed_opt, f).data), ref_arr, rtol=1e-12, atol=1e-12 * scale)
    # Planted salinity-correction defect MUST fail S_hat parity
    fixed_bad_s = _unfused_spectral_conservation_fixer_oracle(st_cand, st, grid, z, cfg, drop_salt_corr=True)
    assert float(jnp.max(jnp.abs(fixed_opt.S_hat.data - fixed_bad_s["S_hat"]))) > 1e-3

    # Exact aquaplanet volume, heat, and salt conservation check
    st_aqua = rest_state_spectral_ocean(grid, z, H_max=4000.0, land_lat_threshold=90.0)
    st_aqua_cand = st_aqua._replace(
        T_hat=st_aqua.T_hat.replace(data=st_aqua.T_hat.data + sh_analysis_3d(grid, jnp.full((grid.n_lat, grid.n_lon, 4), 0.1))),
        S_hat=st_aqua.S_hat.replace(data=st_aqua.S_hat.data + sh_analysis_3d(grid, jnp.full((grid.n_lat, grid.n_lon, 4), 0.2))),
        eta_hat=st_aqua.eta_hat.replace(data=st_aqua.eta_hat.data + sh_analysis(grid, jnp.full((grid.n_lat, grid.n_lon), 0.05))),
    )
    fixed_aqua = _spectral_conservation_fixer(st_aqua_cand, st_aqua, grid, z, cfg)
    area = (grid.radius ** 2) * grid.weights[:, None] * (2.0 * np.pi / grid.n_lon)
    H_a = jnp.full((grid.n_lat, grid.n_lon), 4000.0)
    eta_a_old = sh_synthesis_3d(grid, st_aqua.eta_hat.data[:, None])[..., 0].real
    eta_a_fix = sh_synthesis_3d(grid, fixed_aqua.eta_hat.data[:, None])[..., 0].real
    h_a_old = compute_layer_thickness(eta_a_old, H_a, z, min_water_column_m=cfg.min_water_column_m)
    h_a_fix = compute_layer_thickness(eta_a_fix, H_a, z, min_water_column_m=cfg.min_water_column_m)
    vol_pert = float(jnp.sum(0.05 * area))
    np.testing.assert_allclose(float(jnp.sum(eta_a_fix * area)), float(jnp.sum(eta_a_old * area)), rtol=0.0, atol=1e-12 * vol_pert)
    np.testing.assert_allclose(
        float(jnp.sum(jnp.sum(sh_synthesis_3d(grid, fixed_aqua.T_hat.data).real * h_a_fix, axis=-1) * area)),
        float(jnp.sum(jnp.sum(sh_synthesis_3d(grid, st_aqua.T_hat.data).real * h_a_old, axis=-1) * area)),
        rtol=1e-12, atol=1e-6,
    )
    np.testing.assert_allclose(
        float(jnp.sum(jnp.sum(sh_synthesis_3d(grid, fixed_aqua.S_hat.data).real * h_a_fix, axis=-1) * area)),
        float(jnp.sum(jnp.sum(sh_synthesis_3d(grid, st_aqua.S_hat.data).real * h_a_old, axis=-1) * area)),
        rtol=1e-12, atol=1e-6,
    )
    # Direct fixer call with complex64 eta_hat + complex128 tracers keeps eta_hat complex64
    st_mix = st._replace(eta_hat=st.eta_hat.replace(data=st.eta_hat.data.astype(jnp.complex64)))
    st_cand_mix = st_cand._replace(eta_hat=st_cand.eta_hat.replace(data=st_cand.eta_hat.data.astype(jnp.complex64)))
    fixed_mix = _spectral_conservation_fixer(st_cand_mix, st_mix, grid, z, cfg)
    assert fixed_mix.eta_hat.data.dtype == jnp.complex64

    # Full step AD vs FD check
    def sp_loss(T_r, eta_r):
        s_in = st._replace(
            T_hat=st.T_hat.replace(data=T_r + 1j * jnp.imag(st.T_hat.data)),
            eta_hat=st.eta_hat.replace(data=eta_r + 1j * jnp.imag(st.eta_hat.data)),
        )
        out = model.step(s_in, 120.0)
        return jnp.sum(jnp.abs(out.T_hat.data) ** 2) + jnp.sum(jnp.abs(out.eta_hat.data) ** 2)

    T_r0 = jnp.real(st.T_hat.data)
    eta_r0 = jnp.real(st.eta_hat.data)
    gT, gE = jax.grad(sp_loss, argnums=(0, 1))(T_r0, eta_r0)
    dT_dir = jnp.asarray(rng.standard_normal(T_r0.shape))
    dE_dir = jnp.asarray(rng.standard_normal(eta_r0.shape))
    eps = 1e-6
    fd = (float(sp_loss(T_r0 + eps * dT_dir, eta_r0 + eps * dE_dir))
          - float(sp_loss(T_r0 - eps * dT_dir, eta_r0 - eps * dE_dir))) / (2 * eps)
    ad = float(jnp.sum(gT * dT_dir) + jnp.sum(gE * dE_dir))
    np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# 5. Lat-Lon C-Grid Coriolis (sphere + tripolar fold, 3D + barotropic + loss)
# ---------------------------------------------------------------------------

def _make_grid_and_state(layout: str, use_partial_cell: bool, seed: int):
    n_lat, n_lon, nlev = 12, 24, 6
    if layout == "sphere":
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon, radius=constants.R_earth, omega=constants.Omega)
    elif layout == "tripole_dup":
        grid = create_synthetic_tripole(n_lat, n_lon)
    elif layout == "tripole_pivot":
        grid = create_synthetic_tripole_pivot(n_lat, n_lon)
    else:
        raise ValueError(layout)

    H_bathy = jnp.asarray(
        2500.0 + 1200.0 * np.sin(np.linspace(0.2, np.pi - 0.2, n_lat))[:, None] * np.ones((1, n_lon))
    )
    z_base = create_ocean_z_star(nlev, H_max=4000.0)
    z = create_partial_cell_coordinate(z_base, H_bathy) if use_partial_cell else z_base
    st = rest_state_latlon_cgrid_ocean(grid, z, H_max=4000.0)
    rng = np.random.default_rng(seed)
    u_raw = jnp.asarray(rng.normal(0.0, 0.1, st.u.data.shape))
    u_raw = u_raw.at[:, -1, :].set(u_raw[:, 0, :]) * st.u_mask.data[..., None]
    v_raw = jnp.asarray(rng.normal(0.0, 0.1, st.v.data.shape)) * st.v_mask.data[..., None]
    eta_raw = jnp.asarray(rng.normal(0.0, 0.2, st.eta.data.shape)) * st.land_mask.data
    st = st._replace(
        u=st.u.replace(data=u_raw),
        v=st.v.replace(data=v_raw),
        eta=st.eta.replace(data=eta_raw),
        H_bathy=st.H_bathy.replace(data=H_bathy * st.land_mask.data),
    )
    return grid, z, st


@pytest.mark.parametrize("layout", ["sphere", "tripole_dup", "tripole_pivot"])
@pytest.mark.parametrize("use_partial_cell", [False, True])
def test_latlon_coriolis_3d_parity_sphere_and_fold(layout, use_partial_cell):
    """2D pure-z* + folded 12-pass 3-D Coriolis matches unbatched 3-D oracle on sphere & fold."""
    grid, z, st = _make_grid_and_state(layout, use_partial_cell, seed=606 + int(use_partial_cell))
    cfg = LatLonCGridOceanConfig.from_flat(use_conservation_fixer=False, fix_eta_drift=False)
    dt = 600.0

    h_k = compute_layer_thickness(st.eta.data, st.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    h_u = min_cell_to_uface(h_k) * st.u_mask.data[..., None]
    h_v = min_cell_to_vface(h_k, grid) * st.v_mask.data[..., None]
    u0, v0 = st.u.data, st.v.data
    U_bar = jnp.sum(u0 * h_u, axis=-1) / jnp.maximum(jnp.sum(h_u, axis=-1), cfg.min_water_column_m) * st.u_mask.data
    V_bar = jnp.sum(v0 * h_v, axis=-1) / jnp.maximum(jnp.sum(h_v, axis=-1), cfg.min_water_column_m) * st.v_mask.data
    u_p = (u0 - U_bar[..., None]) * st.u_mask.data[..., None]
    v_p = (v0 - V_bar[..., None]) * st.v_mask.data[..., None]
    pre_3d = coriolis_pair_coefficients(grid, h_u, h_v, st.u.data.dtype)
    up_ref, vp_ref = u_p, v_p
    for _ in range(N_CORIOLIS_PASSES):
        up_next = (u_p + dt * coriolis_pair_u(pre_3d, 0.5 * (v_p + vp_ref))) * st.u_mask.data[..., None]
        vp_next = (v_p + dt * coriolis_pair_v(pre_3d, 0.5 * (u_p + up_ref), grid)) * st.v_mask.data[..., None]
        up_ref, vp_ref = up_next, vp_next
    u_ref = (U_bar[..., None] + up_ref) * st.u_mask.data[..., None]
    v_ref = (V_bar[..., None] + vp_ref) * st.v_mask.data[..., None]

    u_opt, v_opt = _forward_backward_coriolis_3d(
        u0, v0, dt, grid, z, cfg,
        st.u_mask.data, st.v_mask.data, st.land_mask.data, st.eta.data, st.H_bathy.data,
        u_old=u0, v_old=v0,
    )
    np.testing.assert_allclose(np.asarray(u_opt), np.asarray(u_ref), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v_opt), np.asarray(v_ref), rtol=1e-13, atol=1e-14)

    # Planted defect control: single-pass Euler must fail parity
    u_bad = (U_bar[..., None] + (u_p + dt * coriolis_pair_u(pre_3d, v_p))) * st.u_mask.data[..., None]
    assert float(jnp.max(jnp.abs(u_bad - u_ref))) > 1e-5


@pytest.mark.parametrize("layout", ["sphere", "tripole_dup", "tripole_pivot"])
def test_barotropic_2d_pair_and_implicit_coriolis_parity(layout):
    """2D pure-z* pair coefficients + folded 12-pass implicit barotropic match 3D oracles."""
    grid, z, st = _make_grid_and_state(layout, use_partial_cell=False, seed=650)
    cfg_impl = LatLonCGridOceanConfig.from_flat(
        use_conservation_fixer=False, fix_eta_drift=False, barotropic_solver="implicit_cn",
    )
    dt = 600.0

    # 1. Exact parity of 2D pure-z* coriolis_pair_coefficients vs 3D depth_sum=True
    h_k = compute_layer_thickness(st.eta.data, st.H_bathy.data, z, min_water_column_m=cfg_impl.min_water_column_m)
    H_col = jnp.sum(h_k, axis=-1)
    pair_3d = coriolis_pair_coefficients(
        grid, min_cell_to_uface(h_k) * st.u_mask.data[..., None],
        min_cell_to_vface(h_k, grid) * st.v_mask.data[..., None], st.eta.data.dtype, depth_sum=True,
    )
    pair_2d = coriolis_pair_coefficients(
        grid, (min_cell_to_uface(H_col) * st.u_mask.data)[..., None],
        (min_cell_to_vface(H_col, grid) * st.v_mask.data)[..., None], st.eta.data.dtype, depth_sum=True,
    )
    for a, b in zip(pair_2d, pair_3d):
        b_arr = np.asarray(b)
        scale = max(float(np.max(np.abs(b_arr))), 1e-30)
        np.testing.assert_allclose(np.asarray(a), b_arr, rtol=1e-13, atol=1e-13 * scale)

    # 2. Implicit barotropic predictor + full solve vs partial-cell-wrapped same geometry
    #    (partial-cell coordinate with full active columns routes through the unrewritten
    #    3-D pair build while computing identical physics — direct A/B check).
    H_flat = jnp.full_like(st.H_bathy.data, z.H_max) * st.land_mask.data
    z_pc_flat = create_partial_cell_coordinate(z, H_flat)
    st_flat = st._replace(H_bathy=st.H_bathy.replace(data=H_flat))

    out_impl_zstar = barotropic_implicit_latlon_cgrid(st_flat, dt, grid, z, cfg_impl)
    out_impl_pc = barotropic_implicit_latlon_cgrid(st_flat, dt, grid, z_pc_flat, cfg_impl)
    np.testing.assert_allclose(np.asarray(out_impl_zstar[0].eta.data), np.asarray(out_impl_pc[0].eta.data), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(out_impl_zstar[0].u.data), np.asarray(out_impl_pc[0].u.data), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(out_impl_zstar[0].v.data), np.asarray(out_impl_pc[0].v.data), rtol=1e-13, atol=1e-14)

    # 3. Explicit barotropic substeps pure-z* 2D pair vs partial-cell 3D pair
    cfg_expl = LatLonCGridOceanConfig.from_flat(use_conservation_fixer=False, fix_eta_drift=False)
    out_expl_zstar = barotropic_substeps_latlon_cgrid(st_flat, dt, 6, grid, z, cfg_expl)
    out_expl_pc = barotropic_substeps_latlon_cgrid(st_flat, dt, 6, grid, z_pc_flat, cfg_expl)
    np.testing.assert_allclose(np.asarray(out_expl_zstar[0].eta.data), np.asarray(out_expl_pc[0].eta.data), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(out_expl_zstar[0].u.data), np.asarray(out_expl_pc[0].u.data), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(out_expl_zstar[0].v.data), np.asarray(out_expl_pc[0].v.data), rtol=1e-13, atol=1e-14)

    # 4. _exchange_and_surface_loss pure-z* 2D pair vs partial-cell 3D pair
    h_flat = compute_layer_thickness(st_flat.eta.data, st_flat.H_bathy.data, z, min_water_column_m=cfg_expl.min_water_column_m)
    h_faces = (min_cell_to_uface(h_flat), min_cell_to_vface(h_flat, grid))
    zeros_u, zeros_v = jnp.zeros_like(st_flat.u.data), jnp.zeros_like(st_flat.v.data)
    f_u, f_v = jnp.zeros_like(st_flat.u_mask.data), jnp.zeros_like(st_flat.v_mask.data)
    loss_z = _exchange_and_surface_loss(
        st_flat, out_expl_zstar[0], (zeros_u, zeros_v), (st_flat.u.data, st_flat.v.data),
        h_faces, (f_u, f_v), out_expl_zstar[1],
        dt, grid, z, cfg_expl, open_boundary=False,
    )
    loss_pc = _exchange_and_surface_loss(
        st_flat, out_expl_zstar[0], (zeros_u, zeros_v), (st_flat.u.data, st_flat.v.data),
        h_faces, (f_u, f_v), out_expl_zstar[1],
        dt, grid, z_pc_flat, cfg_expl, open_boundary=False,
    )
    for lz, lpc in zip(loss_z, loss_pc):
        np.testing.assert_allclose(np.asarray(lz), np.asarray(lpc), rtol=1e-13, atol=1e-14)

    # 5. Direct check of barotropic_implicit_latlon_cgrid's folded 12-pass trapezoidal
    #    predictor against the independent unbatched 3D coriolis_pair_u/v oracle on
    #    sphere + both tripolar fold layouts.
    out_impl = barotropic_implicit_latlon_cgrid(st, dt, grid, z, cfg_impl)
    U_old = jnp.sum(st.u.data * min_cell_to_uface(h_k), axis=-1) / jnp.maximum(jnp.sum(min_cell_to_uface(h_k), axis=-1), cfg_impl.min_water_column_m) * st.u_mask.data
    V_old = jnp.sum(st.v.data * min_cell_to_vface(h_k, grid), axis=-1) / jnp.maximum(jnp.sum(min_cell_to_vface(h_k, grid), axis=-1), cfg_impl.min_water_column_m) * st.v_mask.data
    U_star = U_old - dt * cfg_impl.g * gradient_x_cgrid(st.eta.data, grid)
    V_star = V_old - dt * cfg_impl.g * gradient_y_cgrid(st.eta.data, grid)
    u_r, v_r = U_star * st.u_mask.data, V_star * st.v_mask.data
    for _ in range(N_CORIOLIS_PASSES):
        u_r_n = (U_star + dt * coriolis_pair_u(pair_3d, 0.5 * (V_old + v_r))) * st.u_mask.data
        v_r_n = (V_star + dt * coriolis_pair_v(pair_3d, 0.5 * (U_old + u_r), grid)) * st.v_mask.data
        u_r, v_r = u_r_n, v_r_n
    # Recover U_pred, V_pred from barotropic_implicit_latlon_cgrid's corrector output:
    # u_out = u_old + (U_new - U_old), U_new = U_pred - theta_pgf * dt * g * grad(d_eta)
    theta_pgf = cfg_impl.barotropic.barotropic_implicit_theta_pgf
    d_eta = out_impl[0].eta.data - st.eta.data
    U_new_actual = U_old + (out_impl[0].u.data[..., 0] - st.u.data[..., 0])
    V_new_actual = V_old + (out_impl[0].v.data[..., 0] - st.v.data[..., 0])
    U_pred_actual = (U_new_actual + theta_pgf * dt * cfg_impl.g * gradient_x_cgrid(d_eta, grid)) * st.u_mask.data
    V_pred_actual = (V_new_actual + theta_pgf * dt * cfg_impl.g * gradient_y_cgrid(d_eta, grid)) * st.v_mask.data
    np.testing.assert_allclose(np.asarray(U_pred_actual), np.asarray(u_r), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(V_pred_actual), np.asarray(v_r), rtol=1e-11, atol=1e-12)
    # Planted defect control: single-pass Euler must fail parity
    u_bad = (U_star + dt * coriolis_pair_u(pair_3d, V_old)) * st.u_mask.data
    assert float(jnp.max(jnp.abs(u_bad - u_r))) > 1e-5


@pytest.mark.parametrize("solver", ["explicit_substep", "implicit_cn"])
def test_latlon_full_step_ad_vs_fd(solver):
    """End-to-end LatLonCGridOceanModel.step AD matches central finite differences."""
    grid = create_latlon_grid(n_lat=10, n_lon=20, radius=constants.R_earth, omega=constants.Omega)
    z = create_ocean_z_star(4, H_max=4000.0)
    st = rest_state_latlon_cgrid_ocean(grid, z, H_max=4000.0)
    rng = np.random.default_rng(707)
    u_p = jnp.asarray(rng.normal(0.0, 0.03, st.u.data.shape), dtype=jnp.float64)
    u_p = u_p.at[:, -1, :].set(u_p[:, 0, :]) * st.u_mask.data[..., None]
    st = st._replace(
        T=st.T.replace(data=jnp.asarray(st.T.data + rng.normal(0.0, 0.2, st.T.data.shape), dtype=jnp.float64)),
        S=st.S.replace(data=jnp.asarray(st.S.data + rng.normal(0.0, 0.05, st.S.data.shape), dtype=jnp.float64)),
        u=st.u.replace(data=u_p),
        v=st.v.replace(data=jnp.asarray(rng.normal(0.0, 0.03, st.v.data.shape), dtype=jnp.float64) * st.v_mask.data[..., None]),
        eta=st.eta.replace(data=jnp.asarray(rng.normal(0.0, 0.05, st.eta.data.shape), dtype=jnp.float64) * st.land_mask.data),
        H_bathy=st.H_bathy.replace(data=jnp.asarray(st.H_bathy.data, dtype=jnp.float64)),
        land_mask=st.land_mask.replace(data=jnp.asarray(st.land_mask.data, dtype=jnp.float64)),
        u_mask=st.u_mask.replace(data=jnp.asarray(st.u_mask.data, dtype=jnp.float64)),
        v_mask=st.v_mask.replace(data=jnp.asarray(st.v_mask.data, dtype=jnp.float64)),
    )
    cfg = LatLonCGridOceanConfig.from_flat(
        use_conservation_fixer=False,
        fix_eta_drift=False,
        barotropic_solver=solver,
        n_barotropic_substeps=10,
        implicit_vertical_mixing=True,
    )
    model = LatLonCGridOceanModel(grid, z, cfg)

    def loss(T_in, eta_in):
        out = model.step(
            st._replace(T=st.T.replace(data=T_in), eta=st.eta.replace(data=eta_in)),
            300.0,
        )
        return jnp.sum(out.T.data ** 2) + jnp.sum(out.eta.data ** 2) + jnp.sum(out.u.data ** 2)

    gT, gE = jax.grad(loss, argnums=(0, 1))(st.T.data, st.eta.data)
    assert bool(jnp.all(jnp.isfinite(gT))) and bool(jnp.all(jnp.isfinite(gE)))
    dT = jnp.asarray(rng.standard_normal(st.T.data.shape)) * st.land_mask.data[..., None]
    dE = jnp.asarray(rng.standard_normal(st.eta.data.shape)) * st.land_mask.data
    eps = 1e-6
    fd = (float(loss(st.T.data + eps * dT, st.eta.data + eps * dE))
          - float(loss(st.T.data - eps * dT, st.eta.data - eps * dE))) / (2 * eps)
    ad = float(jnp.sum(gT * dT) + jnp.sum(gE * dE))
    np.testing.assert_allclose(ad, fd, rtol=1e-4, atol=1e-7)


def test_latlon_cgrid_geometry_respects_fp32_storage_dtype():
    """create_latlon_geometry keeps cast metrics in fp32 when dtype=fp32 under x64."""
    from legoesm.grids.latlon import create_latlon_geometry

    geom_f32 = create_latlon_geometry(
        12, 24, radius=constants.R_earth, omega=constants.Omega, dtype=jnp.float32,
    )
    geom_f64 = create_latlon_geometry(
        12, 24, radius=constants.R_earth, omega=constants.Omega, dtype=jnp.float64,
    )
    for name in ("dx", "dx_T", "dx_u", "dx_v", "dy_T", "dy_u", "dy_v", "area_q", "area_T"):
        arr32 = getattr(geom_f32, name)
        arr64 = getattr(geom_f64, name)
        assert arr32.dtype == jnp.float32, f"{name} widened to {arr32.dtype}"
        assert arr64.dtype == jnp.float64, f"{name} expected float64, got {arr64.dtype}"
        np.testing.assert_allclose(np.asarray(arr32), np.asarray(arr64), rtol=1e-5, atol=0.0)

    # Non-uniform (stretched) latitude spacing also preserves fp32 storage dtype
    lat_var = jnp.arcsin(jnp.tanh(jnp.linspace(-1.0, 1.0, 12, dtype=jnp.float64)))
    geom_var = create_latlon_geometry(
        12, 24, radius=constants.R_earth, omega=constants.Omega,
        lat_1d=lat_var, dtype=jnp.float32,
    )
    for name in ("dx", "dx_T", "dx_u", "dx_v", "dy_T", "dy_u", "dy_v", "area_q", "area_T"):
        assert getattr(geom_var, name).dtype == jnp.float32, f"var {name} widened"

    # nemo_isotropic keeps its cast T/u/area_q metrics in fp32
    # (dy_v intentionally uses uncast cos_lat_v_1d per create_latlon_geometry)
    geom_iso = create_latlon_geometry(
        12, 24, radius=constants.R_earth, omega=constants.Omega,
        metric_convention="nemo_isotropic", dtype=jnp.float32,
    )
    for name in ("dx", "dx_T", "dx_u", "dx_v", "dy_T", "dy_u", "area_q", "area_T"):
        assert getattr(geom_iso, name).dtype == jnp.float32, f"iso {name} widened"
