"""Lat-lon legacy bottom drag on a shallow face column: no sign flip, stress = momentum removed.

The explicit drag -r u / h_bot on a face whose open water column H_face is a few
metres drives the column-mean mode at rate r / H_face; with r dt / H_face > 2 the
column-mean velocity flips sign every step and grows (OceanBench 2008-11-23,
5.5N 126E, a 9-level face).  The coefficient now carries 1 / (1 + r dt / H_face).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids.latlon import create_regional_latlon_grid
from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _bc_bottom_drag
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star, create_partial_cell_coordinate

jax.config.update("jax_enable_x64", True)

DT = 1800.0
R = 0.0145   # [m/s]: r dt / H_face = 2.2 on the 12 m column, the unstable explicit regime


def _drag(H_max, n_levels=6, u0=0.5):
    grid, _ = create_regional_latlon_grid(4, 4, lat_south=4.0, lat_north=8.0, lon_west=124.0,
                                          lon_east=128.0, periodic_x=True, dtype=jnp.float64)
    z = create_partial_cell_coordinate(
        create_ocean_z_star(n_levels=n_levels, H_max=H_max, dz_surface=H_max / n_levels,
                            dz_deep=H_max / n_levels),
        jnp.full((4, 4), H_max))
    cfg = LatLonCGridOceanConfig.from_flat(bottom_drag_r=R, bottom_drag_bbl_thickness=0.0,
                                           bottom_drag_bg_velocity=0.0)
    h = jnp.full((4, 5, n_levels), H_max / n_levels)
    hv = jnp.full((5, 4, n_levels), H_max / n_levels)
    u = jnp.full((4, 5, n_levels), u0)
    v = jnp.zeros((5, 4, n_levels))
    _, _, du, _ = _bc_bottom_drag(jnp.zeros_like(u), jnp.zeros_like(v), u, v, h, hv,
                                  jnp.ones((4, 4)), z, cfg, grid, dt_mom=DT)
    return np.asarray(du), np.asarray(h), u0


def test_shallow_face_column_mean_does_not_flip_sign():
    du, h, u0 = _drag(H_max=12.0)
    H = h.sum(-1)
    u_mean_new = u0 + DT * (du * h).sum(-1) / H
    assert np.all(u_mean_new > 0.0), u_mean_new      # explicit form: u0 (1 - 2.2) < 0


def test_stress_equals_momentum_removed_and_deep_columns_unchanged():
    for H_max in (12.0, 4000.0):
        du, h, u0 = _drag(H_max=H_max)
        removed = -(du * h).sum(-1)                   # [m2/s2] column momentum sink
        a = R * DT / H_max
        np.testing.assert_allclose(removed, R * u0 / (1.0 + a), rtol=1e-12)
        assert np.all(du[..., :-1] == 0.0)            # only the bottom level
    du, h, u0 = _drag(H_max=4000.0)
    np.testing.assert_allclose(-(du * h).sum(-1), R * u0, rtol=1e-2)   # factor ~1 when deep


@pytest.mark.parametrize("H_max", [12.0, 4000.0])
def test_drag_gradient_in_r_finite_and_nonzero(H_max):
    grid, _ = create_regional_latlon_grid(4, 4, lat_south=4.0, lat_north=8.0, lon_west=124.0,
                                          lon_east=128.0, periodic_x=True, dtype=jnp.float64)
    z = create_partial_cell_coordinate(
        create_ocean_z_star(n_levels=6, H_max=H_max, dz_surface=H_max / 6, dz_deep=H_max / 6),
        jnp.full((4, 4), H_max))
    h = jnp.full((4, 5, 6), H_max / 6)
    u = jnp.full((4, 5, 6), 0.5)
    v = jnp.zeros((5, 4, 6))

    def f(r):
        cfg = LatLonCGridOceanConfig.from_flat(bottom_drag_r=r, bottom_drag_bbl_thickness=0.0,
                                               bottom_drag_bg_velocity=0.0)
        return _bc_bottom_drag(jnp.zeros_like(u), jnp.zeros_like(v), u, v, h,
                               jnp.full((5, 4, 6), H_max / 6), jnp.ones((4, 4)), z, cfg, grid,
                               dt_mom=DT)[2].sum()
    g = jax.grad(f)(jnp.asarray(R))
    assert np.isfinite(float(g)) and float(g) != 0.0


def test_walled_face_quadratic_drag_uses_the_open_column():
    """A face walled to 6 of 12 levels: H_face is the open 12 m, not the 24 m column, and the
    quadratic-with-floor coefficient (u_bg > 0) carries the same factor."""
    n, H_max, u0, u_bg = 12, 24.0, 0.5, 0.1
    grid, _ = create_regional_latlon_grid(4, 4, lat_south=4.0, lat_north=8.0, lon_west=124.0,
                                          lon_east=128.0, periodic_x=True, dtype=jnp.float64)
    class _Walled:   # the regional grid has no wall fields; the drag reads them by getattr
        face_nlev_u, face_nlev_v = jnp.full((4, 5), 6), jnp.full((5, 4), 6)

        def __getattr__(self, k):
            return getattr(grid, k)
    grid = _Walled()
    z = create_partial_cell_coordinate(
        create_ocean_z_star(n_levels=n, H_max=H_max, dz_surface=H_max / n, dz_deep=H_max / n),
        jnp.full((4, 4), H_max))
    cfg = LatLonCGridOceanConfig.from_flat(bottom_drag_r=R, bottom_drag_bbl_thickness=0.0,
                                           bottom_drag_bg_velocity=u_bg)
    h = jnp.full((4, 5, n), H_max / n)
    u = jnp.full((4, 5, n), u0)
    v = jnp.zeros((5, 4, n))
    _, _, du, _ = _bc_bottom_drag(jnp.zeros_like(u), jnp.zeros_like(v), u, v, h,
                                  jnp.full((5, 4, n), H_max / n), jnp.ones((4, 4)), z, cfg,
                                  grid, dt_mom=DT)
    du = np.asarray(du)
    r_eff = R / u_bg * np.sqrt(u0 ** 2 + u_bg ** 2)
    removed = -(du * np.asarray(h)).sum(-1)
    np.testing.assert_allclose(removed, r_eff * u0 / (1.0 + r_eff * DT / 12.0), rtol=1e-12)
    assert np.all(du[..., 5] != 0.0) and np.all(du[..., 6:] == 0.0) and np.all(du[..., :5] == 0.0)
