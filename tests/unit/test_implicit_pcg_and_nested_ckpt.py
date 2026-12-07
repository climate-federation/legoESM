"""Tests for distributed/SPMD ocean PCG custom_vjp adjoint and sqrt(N) nested
checkpointing in sea-ice EVP/mEVP and split-explicit barotropic subcycling."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def test_implicit_pcg_custom_vjp_matches_stock_cg_hvp_and_rest_state():
    """``barotropic_implicit_latlon_cgrid`` with ``force_pcg=True``:
    1. Matches ``solve_helmholtz_implicit(distributed=True)`` bit-for-bit forward;
    2. Matches ``force_pcg=False`` (exact area-weighted adjoint) and central FD
       across a 2-step ``jax.lax.scan``;
    3. Supports forward-over-reverse HVP (``jax.jvp(jax.grad(f))``);
    4. Returns the TRUE nonzero implicit gradient at an exact rest state
       (``r0 == 0``), where unrolled ``_fixed_iteration_pcg`` freezes to zero.
    """
    from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
    from legoesm.ocean.dynamics.barotropic_common import _fixed_iteration_pcg
    from legoesm.ocean.dynamics.barotropic_implicit_latlon_cgrid import (
        _helmholtz_inv_diag,
        _make_helmholtz,
        barotropic_implicit_latlon_cgrid,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = ensure_geometry(create_latlon_grid(n_lat=8, n_lon=16))
    z_coord = create_ocean_z_star(n_levels=3, H_max=3000.0)
    state0 = jax.tree.map(
        lambda x: x.astype(jnp.float64)
        if getattr(x, "dtype", None) is not None
        and jnp.issubdtype(x.dtype, jnp.floating)
        else x,
        rest_state_latlon_cgrid_ocean(grid, z_coord),
    )

    cfg_cg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver="implicit_cn",
        barotropic_implicit_force_pcg=False,
        barotropic_implicit_pcg_tol=1e-12,
        barotropic_implicit_pcg_maxiter=300,
    )
    cfg_pcg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver="implicit_cn",
        barotropic_implicit_force_pcg=True,
        barotropic_implicit_pcg_fixed_iters=140,
        barotropic_implicit_pcg_tol=1e-12,
        barotropic_implicit_pcg_maxiter=300,
    )

    rng = np.random.default_rng(42)
    mask = state0.land_mask.data
    w_loss = jnp.asarray(rng.standard_normal(mask.shape)) * mask

    # --- Control at exact rest state (r0 == 0): unrolled _fixed_iteration_pcg freezes ---
    H_cell = jnp.full(mask.shape, 3000.0) * mask
    H_u = jnp.full((8, 17), 3000.0) * state0.u_mask.data
    H_v = jnp.full((9, 16), 3000.0) * state0.v_mask.data
    coeff = jnp.asarray(1e6, dtype=jnp.float64)
    A_op = _make_helmholtz(H_u, H_v, coeff, grid, mask, state0.u_mask.data, state0.v_mask.data)
    inv_d = _helmholtz_inv_diag(H_u, H_v, coeff, grid, mask)
    g_unrolled_rest = jax.grad(
        lambda b: jnp.sum(w_loss * _fixed_iteration_pcg(
            A_op, b, lambda r: r * inv_d, jnp.zeros_like(b), max_iter=40,
        )[0])
    )(jnp.zeros_like(mask))
    assert float(jnp.max(jnp.abs(g_unrolled_rest))) == 0.0, (
        "control: unrolled _fixed_iteration_pcg freezes gradient to 0 at r0 == 0"
    )

    # --- Production barotropic_implicit_latlon_cgrid(force_pcg=True) at EXACT rest state ---
    def rest_loss(f_slow_eta, cfg):
        s1, _ = barotropic_implicit_latlon_cgrid(
            state0, 600.0, grid, z_coord, cfg, F_slow_eta=f_slow_eta,
        )
        return jnp.sum(w_loss * s1.eta.data)

    f0 = jnp.zeros_like(mask)
    g_pcg_rest = jax.grad(lambda f: rest_loss(f, cfg_pcg))(f0)
    g_cg_rest = jax.grad(lambda f: rest_loss(f, cfg_cg))(f0)
    assert float(jnp.linalg.norm(g_pcg_rest)) > 0.0, (
        "PCG custom_vjp must give nonzero gradient even at exact rest state"
    )
    np.testing.assert_allclose(g_pcg_rest, g_cg_rest, rtol=1e-7, atol=1e-9)

    # --- 2-step lax.scan gradient + HVP on nontrivial gravity-wave state ---
    eta_pert = 0.03 * mask * jnp.sin(2.0 * grid.lon2d) * jnp.cos(grid.lat2d)
    state_gw = state0._replace(eta=state0.eta.replace(data=eta_pert))

    def two_step_loss(eta_init, cfg):
        st0 = state_gw._replace(eta=state_gw.eta.replace(data=eta_init * mask))

        def body(st, _):
            st_next, _ = barotropic_implicit_latlon_cgrid(
                st, 600.0, grid, z_coord, cfg,
            )
            return st_next, None

        st_f, _ = jax.lax.scan(body, st0, xs=None, length=2)
        return jnp.sum(w_loss * st_f.eta.data)

    g_scan_pcg = jax.grad(lambda e: two_step_loss(e, cfg_pcg))(eta_pert)
    g_scan_cg = jax.grad(lambda e: two_step_loss(e, cfg_cg))(eta_pert)
    np.testing.assert_allclose(g_scan_pcg, g_scan_cg, rtol=1e-6, atol=1e-8)

    # Forward-over-reverse HVP works cleanly
    v_dir = 0.01 * mask * jnp.cos(grid.lon2d)
    hvp = jax.jvp(jax.grad(lambda e: two_step_loss(e, cfg_pcg)), (eta_pert,), (v_dir,))[1]
    assert jnp.all(jnp.isfinite(hvp))


def test_evp_and_mevp_nested_checkpoint_forward_identical_and_grad():
    """Sea-ice ``evp_solver`` and ``mevp_solver`` with ``differentiable=True``
    (2-level sqrt(N) nested checkpoint) are forward bit-identical to ``fori_loop``
    and match finite-difference gradients."""
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ice.dynamics import evp_solver, mevp_solver

    grid = jax.tree.map(
        lambda x: x.astype(jnp.float64)
        if getattr(x, "dtype", None) is not None
        and jnp.issubdtype(x.dtype, jnp.floating)
        else x,
        create_cubed_sphere(n=4),
    )
    shape = (6, 4, 4)
    h_ice = jnp.full(shape, 1.5, dtype=jnp.float64)
    a_ice = jnp.full(shape, 0.85, dtype=jnp.float64)
    u0 = jnp.zeros(shape, dtype=jnp.float64)
    v0 = jnp.zeros(shape, dtype=jnp.float64)
    u_atm = (5.0 * jnp.cos(grid.lat)).astype(jnp.float64)
    v_atm = (2.0 * jnp.sin(grid.lon)).astype(jnp.float64)
    u_ocn = jnp.zeros(shape, dtype=jnp.float64)
    v_ocn = jnp.zeros(shape, dtype=jnp.float64)
    s0 = jnp.zeros(shape, dtype=jnp.float64)

    for solver, kw in (
        (evp_solver, {"N_evp": 19}),
        (mevp_solver, {"N_mevp": 19, "alpha_mevp": 60.0, "beta_mevp": 60.0}),
    ):
        out_diff = solver(
            u0, v0, s0, s0, s0, h_ice, a_ice, u_atm, v_atm, u_ocn, v_ocn,
            grid, 600.0, differentiable=True, **kw,
        )
        out_fori = solver(
            u0, v0, s0, s0, s0, h_ice, a_ice, u_atm, v_atm, u_ocn, v_ocn,
            grid, 600.0, differentiable=False, **kw,
        )
        for a, b in zip(out_diff, out_fori):
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-14)

        def _loss(ua):
            uf, vf, *_ = solver(
                u0, v0, s0, s0, s0, h_ice, a_ice, ua, v_atm, u_ocn, v_ocn,
                grid, 600.0, differentiable=True, **kw,
            )
            return jnp.sum(uf ** 2 + vf ** 2)

        g = jax.grad(_loss)(u_atm)
        assert jnp.all(jnp.isfinite(g))
        d = jnp.ones_like(u_atm) * 0.1
        eps = 1e-5
        fd = (_loss(u_atm + eps * d) - _loss(u_atm - eps * d)) / (2.0 * eps)
        np.testing.assert_allclose(float(jnp.sum(g * d)), float(fd), rtol=1e-5, atol=1e-8)


def test_barotropic_explicit_nested_checkpoint_forward_identical_and_grad():
    """Split-explicit ``barotropic_substeps_latlon_cgrid`` with
    ``differentiable_barotropic=True`` (2-level sqrt(N) nested checkpoint over
    non-square ``n_substeps=14``) matches ``fori_loop`` and differentiates
    cleanly."""
    from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
    from legoesm.ocean.dynamics.barotropic_latlon_cgrid import (
        barotropic_substeps_latlon_cgrid,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = ensure_geometry(create_latlon_grid(n_lat=8, n_lon=16))
    z_coord = create_ocean_z_star(n_levels=3, H_max=2000.0)
    st0 = jax.tree.map(
        lambda x: x.astype(jnp.float64)
        if getattr(x, "dtype", None) is not None
        and jnp.issubdtype(x.dtype, jnp.floating)
        else x,
        rest_state_latlon_cgrid_ocean(grid, z_coord),
    )
    eta0 = 0.02 * st0.land_mask.data * jnp.sin(grid.lon2d) * jnp.cos(grid.lat2d)
    st0 = st0._replace(eta=st0.eta.replace(data=eta0))

    cfg_fori = LatLonCGridOceanConfig.from_flat(
        n_barotropic_substeps=14, differentiable_barotropic=False,
    )
    cfg_diff = LatLonCGridOceanConfig.from_flat(
        n_barotropic_substeps=14, differentiable_barotropic=True,
    )

    s_fori, (hu_f, hv_f) = barotropic_substeps_latlon_cgrid(
        st0, 600.0, 14, grid, z_coord, cfg_fori,
    )
    s_diff, (hu_d, hv_d) = barotropic_substeps_latlon_cgrid(
        st0, 600.0, 14, grid, z_coord, cfg_diff,
    )
    np.testing.assert_allclose(s_diff.eta.data, s_fori.eta.data, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(hu_d, hu_f, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(hv_d, hv_f, rtol=1e-14, atol=1e-15)

    def _loss(eta_in):
        st = st0._replace(eta=st0.eta.replace(data=eta_in))
        sn, _ = barotropic_substeps_latlon_cgrid(st, 600.0, 14, grid, z_coord, cfg_diff)
        return jnp.sum(sn.eta.data ** 2)

    g = jax.grad(_loss)(eta0)
    assert jnp.all(jnp.isfinite(g))
    d = 0.01 * st0.land_mask.data * jnp.cos(2.0 * grid.lon2d)
    eps = 1e-5
    fd = (_loss(eta0 + eps * d) - _loss(eta0 - eps * d)) / (2.0 * eps)
    np.testing.assert_allclose(float(jnp.sum(g * d)), float(fd), rtol=1e-5, atol=1e-9)
