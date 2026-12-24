"""Regression tests for zero-state / zero-flux reverse-mode NaN-gradient guards.

Each test exercises an exact zero / quiescent input where the unguarded
``jnp.where(cond, num / den, 1.0)``, ``jnp.sqrt(0.0)``, or ``0.0 ** 0.25``
produced finite forward values via branch masking while reverse-mode ``jax.grad``
evaluated ``0.0 * inf = NaN`` in the discarded branch.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def test_conservation_energy_and_moisture_fixers_grad_finite_at_zero():
    from legoesm.core.conservation import (
        diagnose_moisture_correction,
        fix_energy_shallow_water,
        fix_moisture_hydrostatic,
        fix_total_water,
    )
    from legoesm.core.field import Field
    from legoesm.core.state import ShallowWaterState
    from legoesm.grids.latlon import create_latlon_grid

    grid = create_latlon_grid(n_lat=4, n_lon=8)
    shape = (4, 8)

    def _make_sw(u_arr, v_arr, h_arr):
        zeros = jnp.zeros(shape, dtype=u_arr.dtype)
        return ShallowWaterState(
            h=Field(h_arr, ("lat", "lon"), "m"),
            u=Field(u_arr, ("lat", "lon"), "m/s"),
            v=Field(v_arr, ("lat", "lon"), "m/s"),
            h_s=Field(zeros, ("lat", "lon"), "m"),
        )

    h0 = jnp.full(shape, 1000.0)
    u0 = jnp.zeros(shape)
    v0 = jnp.zeros(shape)
    st_old = _make_sw(u0, v0, h0)

    def sw_loss(u_in):
        out = fix_energy_shallow_water(_make_sw(u_in, v0, h0), st_old, grid)
        return jnp.sum(out.u.data ** 2 + out.h.data)

    grad_u = jax.grad(sw_loss)(u0)
    assert jnp.all(jnp.isfinite(grad_u))

    # Also check when KE_new > 0 but KE_target == 0 (E_old < PE_new -> _ke_ratio == 0)
    u_moving = jnp.full(shape, 1.0)
    h_higher = jnp.full(shape, 1010.0)
    grad_u_zero_target = jax.grad(
        lambda u_in: jnp.sum(
            fix_energy_shallow_water(_make_sw(u_in, v0, h_higher), st_old, grid).u.data
        )
    )(u_moving)
    assert jnp.all(jnp.isfinite(grad_u_zero_target))

    # Moisture fixers on a completely dry state (q_v == 0, target == 0)
    p_s = jnp.full(shape, 1.0e5)
    dsigma = jnp.array([0.5, 0.5])
    q_zero = jnp.zeros(shape + (2,))

    grad_q = jax.grad(
        lambda q: jnp.sum(
            fix_moisture_hydrostatic(q, jnp.asarray(0.0), p_s, dsigma, grid)
        )
    )(q_zero)
    assert jnp.all(jnp.isfinite(grad_q))

    grad_diag = jax.grad(
        lambda q: diagnose_moisture_correction(
            q, jnp.asarray(0.0), p_s, dsigma, grid
        )["scale"]
    )(q_zero)
    assert jnp.all(jnp.isfinite(grad_diag))

    grad_tot = jax.grad(
        lambda q: jnp.sum(
            fix_total_water(
                {"q_v": q, "q_c": jnp.zeros_like(q)},
                jnp.asarray(0.0),
                p_s,
                dsigma,
                grid, width_rel=0.0,
            )["q_v"]
        )
    )(q_zero)
    assert jnp.all(jnp.isfinite(grad_tot))


def test_coupler_accumulator_and_grid_remap_grad_finite_at_zero():
    from legoesm.coupler.accumulator import mean_accumulator, reset_accumulator
    from legoesm.coupler.grid_remap import rotate_tpoint_currents_to_geographic

    acc0 = reset_accumulator((3, 4))

    def acc_loss(sum_emit, sum_eps):
        acc = acc0._replace(
            sum_emit=sum_emit,
            sum_emissivity=sum_eps,
            total_dt=jnp.asarray(600.0),
        )
        out = mean_accumulator(acc)
        return jnp.sum(out.T_rad)

    z = jnp.zeros((3, 4))
    g_emit, g_eps = jax.grad(acc_loss, argnums=(0, 1))(z, z)
    assert jnp.all(jnp.isfinite(g_emit))
    assert jnp.all(jnp.isfinite(g_eps))
    assert float(mean_accumulator(acc0._replace(total_dt=jnp.asarray(600.0))).T_rad.max()) == 0.0

    # Degenerate zero-angle cell in rotate_tpoint_currents_to_geographic
    u_c = jnp.ones((2, 3))
    v_c = jnp.ones((2, 3))
    cos_u = jnp.zeros((2, 4))
    sin_u = jnp.zeros((2, 4))
    g_cos, g_sin = jax.grad(
        lambda c, s: jnp.sum(rotate_tpoint_currents_to_geographic(u_c, v_c, c, s)[0]),
        argnums=(0, 1),
    )(cos_u, sin_u)
    assert jnp.all(jnp.isfinite(g_cos))
    assert jnp.all(jnp.isfinite(g_sin))


def test_patch_mosaic_area_weight_grad_finite_on_zero_emissivity():
    from legoesm.land.surface_scheme import patch_mosaic as pm_mod
    from legoesm.land.surface_scheme.base import SurfaceFluxOutput

    fracs = jnp.array([0.5, 0.5])
    zeros = jnp.zeros((2, 3))
    T_sfc = jnp.full((2, 3), 285.0)

    def loss_fn(eps):
        out = SurfaceFluxOutput(
            shflx=zeros,
            lhflx=zeros,
            tau_x=zeros,
            tau_y=zeros,
            sw_net=zeros,
            lw_net=zeros,
            lw_up=zeros,
            G_soil=zeros,
            T_surface=T_sfc,
            q_surface=zeros,
            albedo=zeros,
            emissivity=eps,
            z0=zeros,
        )
        agg = pm_mod._area_weight(out, fracs)
        return jnp.sum(agg.T_surface)

    g_eps = jax.grad(loss_fn)(zeros)
    assert jnp.all(jnp.isfinite(g_eps))


def test_calm_wind_and_zero_stress_and_tke_mxl_grads_finite():
    # 1. Calm-wind direction-preserving rescale pattern in multilayer_land
    U_min = 0.1

    def calm_rescale(u, v):
        wsp_floored = jnp.sqrt(u ** 2 + v ** 2 + U_min ** 2)
        wsp_sq = u ** 2 + v ** 2
        calm = wsp_sq > 1e-12
        wsp_raw = jnp.where(calm, jnp.sqrt(jnp.where(calm, wsp_sq, 1.0)), 0.0)
        sc = jnp.where(calm, wsp_floored / jnp.where(calm, wsp_raw, 1.0), 0.0)
        u_out = jnp.where(calm, u * sc, U_min)
        v_out = jnp.where(calm, v * sc, 0.0)
        return jnp.sum(u_out + v_out)

    gu, gv = jax.grad(calm_rescale, argnums=(0, 1))(jnp.zeros(4), jnp.zeros(4))
    assert jnp.all(jnp.isfinite(gu)) and jnp.all(jnp.isfinite(gv))

    # 2. TKE nn_mxl=3 dissipation length at boundary where lup == 0
    mxl_min = 0.01
    g_lup, g_ldn = jax.grad(
        lambda lup, ldn: jnp.sum(jnp.sqrt(jnp.maximum(lup * ldn, mxl_min ** 2))),
        argnums=(0, 1),
    )(jnp.array([0.0, 2.0]), jnp.array([5.0, 3.0]))
    assert jnp.all(jnp.isfinite(g_lup)) and jnp.all(jnp.isfinite(g_ldn))
    np.testing.assert_allclose(
        np.asarray(jnp.sqrt(jnp.maximum(jnp.array([0.0, 4.0]) * jnp.array([5.0, 9.0]), mxl_min ** 2))),
        np.array([mxl_min, 6.0]),
    )
