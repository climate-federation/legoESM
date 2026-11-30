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

    grid = create_cubed_sphere(N, use_duogrid=duogrid, duogrid_ng=2 if duogrid else None)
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


def test_diffusion_conserves_content_on_duogrid():
    """Seam fluxes are synchronised only on duogrid (as for the mass flux)."""
    from legoesm.ocean.vertical import compute_layer_thickness

    grid, z, st, face0, i, strip = _setup(duogrid=True)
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
