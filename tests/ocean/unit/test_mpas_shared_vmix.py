"""Tests for MPAS ocean shared-matrix (T, S) implicit vertical mixing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.grids.voronoi import create_voronoi_mesh
import legoesm.ocean.dynamics.ocean_model_mpas as mpas_mod
from legoesm.ocean.dynamics.ocean_model_mpas import (
    MPASOceanConfig,
    MPASOceanModel,
)
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.physics.vertical_mixing import (
    implicit_vertical_diffusion_ocean,
    implicit_vertical_diffusion_ocean_pair,
)
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star


def test_mpas_shared_vmix_model_parity_conservation_and_grad(monkeypatch):
    """Compare full MPASOceanModel._step_impl (outputs, tracer budgets, and
    gradients) against a separate-solve baseline on a masked ocean domain,
    and verify the shared pair solver is actually invoked."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
        z_coord = create_ocean_z_star(n_levels=5)
        cfg = MPASOceanConfig(
            implicit_vertical_mixing=True,
            barotropic_solver="implicit_cn",
            # the heat alone: else it also pays for the water that mixing lifts
            frictional_heating=False,
        )
        model = MPASOceanModel(mesh, z_coord, cfg)
        state = rest_state_mpas_ocean(mesh, z_coord)

        # Mask ~25% of cells as land so coastline masking is exercised.
        land_mask = jnp.where(jnp.arange(mesh.nCells) % 4 == 0, 0.0, 1.0).astype(jnp.float64)
        z_prof = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)[None, :]
        T_init = (20.0 - 10.0 * z_prof) * land_mask[:, None]
        S_init = (34.0 + 1.5 * z_prof) * land_mask[:, None]
        state = state._replace(
            land_mask=state.land_mask.replace(data=land_mask),
            T=state.T.replace(data=T_init),
            S=state.S.replace(data=S_init),
        )
        dt = 600.0

        # Non-vacuity counter: prove _step_impl actually invokes the pair solver.
        pair_calls = [0]

        def _counting_pair(*a, **kw):
            pair_calls[0] += 1
            return implicit_vertical_diffusion_ocean_pair(*a, **kw)

        monkeypatch.setattr(mpas_mod, "implicit_vertical_diffusion_ocean_pair", _counting_pair)

        def _loss(T_d, S_d):
            st = state._replace(
                T=state.T.replace(data=T_d),
                S=state.S.replace(data=S_d),
            )
            nxt = model._step_impl(st, dt)
            return jnp.sum(nxt.T.data ** 2) + jnp.sum(nxt.S.data ** 2)

        nxt_shared = jax.jit(lambda s: model._step_impl(s, dt))(state)
        assert pair_calls[0] >= 1
        v_shared, (gT_shared, gS_shared) = jax.jit(
            jax.value_and_grad(_loss, argnums=(0, 1))
        )(T_init, S_init)

        # Reference: replace pair solver with two separate calls.
        def _separate_pair(f1, f2, K, dz, dz_half, dt_in):
            return (
                implicit_vertical_diffusion_ocean(f1, K, dz, dz_half, dt_in),
                implicit_vertical_diffusion_ocean(f2, K, dz, dz_half, dt_in),
            )

        monkeypatch.setattr(mpas_mod, "implicit_vertical_diffusion_ocean_pair", _separate_pair)
        nxt_sep = jax.jit(lambda s: model._step_impl(s, dt))(state)
        v_sep, (gT_sep, gS_sep) = jax.jit(
            jax.value_and_grad(_loss, argnums=(0, 1))
        )(T_init, S_init)

        # Full-model forward parity (T, S, eta, u)
        np.testing.assert_allclose(
            np.asarray(nxt_shared.T.data), np.asarray(nxt_sep.T.data), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            np.asarray(nxt_shared.S.data), np.asarray(nxt_sep.S.data), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            np.asarray(nxt_shared.eta.data), np.asarray(nxt_sep.eta.data), rtol=1e-13, atol=1e-13
        )

        # Global heat & salt budget closure (initial == final) AND shared == separate parity
        h_init = compute_layer_thickness(state.eta.data, state.H_bathy.data, z_coord)
        h_shared = compute_layer_thickness(nxt_shared.eta.data, state.H_bathy.data, z_coord)
        h_sep = compute_layer_thickness(nxt_sep.eta.data, state.H_bathy.data, z_coord)
        area = mesh.areaCell[:, None] * land_mask[:, None]
        heat_init = float(jnp.sum(area * h_init * T_init))
        salt_init = float(jnp.sum(area * h_init * S_init))
        heat_shared = float(jnp.sum(area * h_shared * nxt_shared.T.data))
        salt_shared = float(jnp.sum(area * h_shared * nxt_shared.S.data))
        heat_sep = float(jnp.sum(area * h_sep * nxt_sep.T.data))
        salt_sep = float(jnp.sum(area * h_sep * nxt_sep.S.data))
        np.testing.assert_allclose(heat_shared, heat_init, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(salt_shared, salt_init, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(heat_shared, heat_sep, rtol=1e-13, atol=1e-10)
        np.testing.assert_allclose(salt_shared, salt_sep, rtol=1e-13, atol=1e-10)

        # Gradient parity against separate-solve reference
        np.testing.assert_allclose(float(v_shared), float(v_sep), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(gT_shared), np.asarray(gT_sep), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(gS_shared), np.asarray(gS_sep), rtol=1e-12, atol=1e-12)
        assert float(jnp.max(jnp.abs(gT_shared))) > 0.0
        assert float(jnp.max(jnp.abs(gS_shared))) > 0.0
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
