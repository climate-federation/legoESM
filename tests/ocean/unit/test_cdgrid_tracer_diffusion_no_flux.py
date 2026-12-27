"""Cube-ocean horizontal tracer diffusion does not cross land and conserves content.

The old A-grid centred Laplacian reads two cells away, so two basins split by a
one-cell land strip exchanged tracer (2.0e-10 psu/s per psu on C8, K_h=1e3).
``OceanConfig.tracer_diffusion_no_flux_coast`` (default True) uses the C-grid
compact, thickness-weighted Laplacian with dry faces closed.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

N = 8


@pytest.fixture(autouse=True)
def _fp64():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _setup(duogrid=False):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.vertical import create_ocean_z_star
    from legoesm.ocean.init import rest_state_ocean

    grid = create_cubed_sphere(N, use_duogrid=duogrid, duogrid_ng=2 if duogrid else None, gnomonic="ed")
    z = create_ocean_z_star(n_levels=2, H_max=1000.0)
    st = rest_state_ocean(grid, z, H_max=1000.0)
    i = jnp.arange(N)[None, :, None] * jnp.ones((6, N, N), int)
    face0 = jnp.arange(6)[:, None, None] == 0
    strip = face0 & (i == 4)
    mask = jnp.where(strip, 0.0, 1.0).astype(jnp.float64)
    zero = jnp.zeros_like(st.u.data, dtype=jnp.float64)
    st = st._replace(land_mask=st.land_mask.replace(data=mask),
                     u=st.u.replace(data=zero), v=st.v.replace(data=zero))
    return grid, z, st, face0, i, strip


def _tend(grid, z, st, S, no_flux):
    from legoesm.ocean.state import OceanConfig
    from legoesm.ocean.dynamics.ocean_model import OceanModel

    cfg = OceanConfig(A_h=0.0, K_h=1e3, A_v=0.0, K_v=0.0,
                      tracer_diffusion_no_flux_coast=no_flux)
    m = OceanModel(grid, z, cfg)
    return m.tendencies(st._replace(S=st.S.replace(data=S))).dS_dt.data


def _response(no_flux):
    """dS/dt response to +1 psu on the cells just east of the strip."""
    grid, z, st, face0, i, strip = _setup()
    base = jnp.where(strip, 0.0, 35.0)[..., None] * jnp.ones_like(st.S.data, dtype=jnp.float64)
    pert = base + jnp.where(face0 & (i == 5), 1.0, 0.0)[..., None]
    d = _tend(grid, z, st, pert, no_flux) - _tend(grid, z, st, base, no_flux)
    return d[..., 0], face0, i


def test_default_on():
    from legoesm.ocean.state import OceanConfig

    assert OceanConfig().tracer_diffusion_no_flux_coast is True


def test_no_diffusion_across_one_cell_strip():
    d, face0, i = _response(True)
    assert float(jnp.max(jnp.abs(d[face0 & (i == 3)]))) == 0.0
    assert float(jnp.min(d[face0 & (i == 6)])) > 0.0  # same basin still diffuses


def test_old_operator_still_crosses_strip():
    d, face0, i = _response(False)
    assert float(jnp.max(jnp.abs(d[face0 & (i == 3)]))) > 1e-11


@pytest.mark.parametrize("duogrid", [False, True])
def test_diffusion_conserves_content(duogrid):
    from legoesm.ocean.vertical import compute_layer_thickness

    grid, z, st, face0, i, strip = _setup(duogrid=duogrid)
    rng = np.random.default_rng(0)
    wet = st.land_mask.data[..., None]
    S = (35.0 + jnp.asarray(rng.standard_normal(st.S.data.shape))) * wet
    dS = _tend(grid, z, st, S, True)
    h = compute_layer_thickness(st.eta.data, st.H_bathy.data, z)
    A = jnp.asarray(grid.area, jnp.float64)[..., None] * wet
    rate = float(jnp.sum(A * h * dS))
    scale = float(jnp.sum(A * h * jnp.abs(dS)))
    assert scale > 0.0
    assert abs(rate) <= 1e-12 * scale


def test_gradient_3d_matches_2d_per_level():
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
    from legoesm.core.operators_cdgrid import cgrid_gradient_2d

    cd = create_cubed_sphere_cdgrid(create_cubed_sphere(N))
    f = jnp.asarray(np.random.default_rng(1).standard_normal((6, N, N, 3)))
    gx3, gy3 = cgrid_gradient_2d(f, cd)
    for k in range(3):
        gx, gy = cgrid_gradient_2d(f[..., k], cd)
        np.testing.assert_array_equal(np.asarray(gx3[..., k]), np.asarray(gx))
        np.testing.assert_array_equal(np.asarray(gy3[..., k]), np.asarray(gy))


def _seam_land_setup(duogrid):
    """Strip crossing face-0 seams plus a land cell in a cube corner."""
    grid, z, st, face0, i, strip = _setup(duogrid=duogrid)
    j = jnp.arange(N)[None, None, :] * jnp.ones((6, N, N), int)
    corner = (jnp.arange(6)[:, None, None] == 2) & (i == 0) & (j == 0)
    mask = jnp.where(strip | corner, 0.0, 1.0)
    st = st._replace(land_mask=st.land_mask.replace(data=mask))
    return grid, z, st, face0, i, j


@pytest.mark.parametrize("duogrid", [False, True])
def test_uniform_tracer_next_to_seam_land_has_no_diffusion(duogrid):
    grid, z, st, *_ = _seam_land_setup(duogrid)
    wet = st.land_mask.data[..., None]
    d = _tend(grid, z, st, 35.0 * wet * jnp.ones_like(st.S.data, dtype=jnp.float64), True)
    assert float(jnp.max(jnp.abs(d * wet))) <= 1e-22


def test_diffusion_crosses_wet_seam():
    grid, z, st, face0, i, j = _seam_land_setup(True)
    wet = st.land_mask.data[..., None]
    base = 35.0 * wet * jnp.ones_like(st.S.data, dtype=jnp.float64)
    pert = base + jnp.where(face0 & (i == 0) & (j == 3), 1.0, 0.0)[..., None]
    resp = (_tend(grid, z, st, pert, True) - _tend(grid, z, st, base, True))[..., 0]
    other = jnp.where(jnp.arange(6)[:, None, None] != 0, resp, 0.0)
    assert float(jnp.max(other)) > 0.0
    assert float(jnp.min(other)) >= 0.0


@pytest.mark.parametrize("duogrid", [False, True])
def test_corner_land_cell_gets_no_flux_and_content_conserved(duogrid):
    from legoesm.ocean.vertical import compute_layer_thickness

    grid, z, st, *_ = _seam_land_setup(duogrid)
    wet = st.land_mask.data[..., None]
    S = (35.0 + jnp.asarray(np.random.default_rng(0).standard_normal(st.S.data.shape))) * wet
    d = _tend(grid, z, st, S, True)
    assert float(jnp.max(jnp.abs(d[2, 0, 0]))) == 0.0
    h = compute_layer_thickness(st.eta.data, st.H_bathy.data, z)
    A = jnp.asarray(grid.area, jnp.float64)[..., None] * wet
    assert abs(float(jnp.sum(A * h * d))) <= 1e-12 * float(jnp.sum(A * h * jnp.abs(d)))


@pytest.mark.parametrize("duogrid", [False, True])
def test_strip_ending_at_seam_does_not_leak_and_is_monotone(duogrid):
    """+1 psu on one side of the strip's seam end never reaches the other side's
    cells across the seam, and every off-diagonal response is >= 0."""
    grid, z, st, face0, i, strip = _setup(duogrid=duogrid)
    wet = st.land_mask.data[..., None]
    base = 35.0 * wet * jnp.ones_like(st.S.data, dtype=jnp.float64)
    for pi in (3, 5):
        pert = base.at[0, pi, 0, :].add(1.0)
        r = (_tend(grid, z, st, pert, True) - _tend(grid, z, st, base, True))[..., 0]
        off = r.at[0, pi, 0].set(0.0)
        assert float(jnp.min(off)) >= 0.0
        hit = [(f, a, b) for f in range(1, 6) for a in range(N) for b in range(N)
               if float(r[f, a, b]) != 0.0]
        assert len(hit) == 1, hit  # only the face-adjacent cell across the seam


def test_subcycled_diffusion_is_monotone_at_large_k_dt():
    """At K_h*dt far beyond the single-step bound the subcycled step stays inside
    the initial range (each substep is an M-matrix update)."""
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
    from legoesm.ocean.dynamics.ocean_pe_cdgrid import (
        _no_flux_tracer_diffusion, no_flux_diffusion_substeps)

    cd = create_cubed_sphere_cdgrid(create_cubed_sphere(N))
    K, dt = 5e8, 3600.0
    assert no_flux_diffusion_substeps(cd, K, dt) > 1
    h = jnp.ones((6, N, N, 2)) * jnp.array([50.0, 950.0])
    q0 = jnp.asarray(np.random.default_rng(2).standard_normal((6, N, N, 4)))
    one = _no_flux_tracer_diffusion(q0, h, jnp.ones_like(h), 2, K, None, None, cd)
    assert float(jnp.max(jnp.abs(q0 + dt * one))) > 2.0 * float(jnp.max(jnp.abs(q0)))  # one step overshoots
    q = q0
    for _ in range(30):
        n_sub = no_flux_diffusion_substeps(cd, K, dt)
        q = q + dt * _no_flux_tracer_diffusion(q, h, jnp.ones_like(h), 2, K, dt, n_sub, cd)
    assert float(jnp.max(q)) <= float(jnp.max(q0)) and float(jnp.min(q)) >= float(jnp.min(q0))


def test_traced_dt_with_no_flux_diffusion_raises_and_concrete_dt_runs():
    grid, z, st, *_ = _setup()
    from legoesm.ocean.state import OceanConfig
    from legoesm.ocean.dynamics.ocean_model import OceanModel

    m = OceanModel(grid, z, OceanConfig(A_h=0.0, K_h=1e3, A_v=0.0, K_v=0.0))
    assert np.isfinite(np.asarray(m.tendencies(st, None, 300.0).dS_dt.data)).all()
    with pytest.raises(ValueError, match="concrete dt"):
        jax.jit(lambda d: m.tendencies(st, None, d).dS_dt.data)(300.0)


def test_nan_on_land_does_not_leak():
    from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
    from legoesm.ocean.dynamics.ocean_pe_cdgrid import _no_flux_tracer_diffusion

    grid, z, st, face0, i, strip = _setup()
    cd = create_cubed_sphere_cdgrid(grid)
    wet = jnp.broadcast_to(st.land_mask.data[..., None], (6, N, N, 2))
    h = jnp.ones((6, N, N, 2)) * jnp.array([50.0, 950.0])
    q = jnp.asarray(np.random.default_rng(3).standard_normal((6, N, N, 4)))
    q = jnp.where(jnp.repeat(wet, 2, axis=-1) > 0.5, q, jnp.nan)
    for dt, n_sub in ((None, None), (3600.0, 3)):
        d = _no_flux_tracer_diffusion(q, h, wet, 2, 1e3, dt, n_sub, cd)
        assert np.isfinite(np.asarray(d)).all()
