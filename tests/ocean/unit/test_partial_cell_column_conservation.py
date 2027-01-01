"""Ocean column mixing conserves heat, salt and momentum on cut bottom cells.

Constant, Richardson, KPP and enhanced-diffusion mixing took the REFERENCE
layer thickness, so their flux entered the rock (0.8 W/m2 of heat in the cube
ocean); the plume lost 1100 W/m2 where it fired.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.ocean.init import rest_state_ocean
from legoesm.ocean.physics.combined import OceanPhysicsConfig, make_ocean_physics
from legoesm.ocean.physics.convection.config import OceanConvectionConfig
from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
from legoesm.ocean.physics.surface_forcing.config import SurfaceForcingConfig
from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, compute_ocean_jacobian, create_ocean_z_star,
    create_partial_cell_coordinate, layer_thickness_from_jacobian,
)

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _columns(partial):
    """Sheared columns, half of them cold on top (unstable)."""
    grid = create_cubed_sphere(4, gnomonic="ed")
    z = create_ocean_z_star(8, H_max=4000.0)
    H = 1000.0 + 1500.0 * (1.0 + jnp.sin(2.0 * grid.lat))
    if partial:
        z = create_partial_cell_coordinate(z, H)
    s = rest_state_ocean(grid, z)
    k = jnp.arange(8.0)
    wet = z.is_active * 1.0 if partial else jnp.ones_like(s.T.data)
    s = s._replace(
        eta=s.eta.replace(data=0.5 * jnp.cos(grid.lat)),
        T=s.T.replace(data=s.T.data - 18.0 * jnp.exp(-3.0 * k)
                      * (grid.lon < 3.0)[..., None]),
        S=s.S.replace(data=s.S.data + 0.3 * jnp.sin(k)),
        u=s.u.replace(data=0.3 * jnp.exp(-0.5 * k) * wet))
    if partial:
        s = s._replace(H_bathy=s.H_bathy.replace(data=H))
    h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z)
    return grid, z, s, h * wet


@pytest.mark.parametrize("partial", [False, True], ids=["full", "partial"])
@pytest.mark.parametrize("scheme", [
    "constant", "richardson", "kpp", "enhanced_diffusion", "plume"])
def test_column_budget_closes(scheme, partial):
    grid, z, s, h = _columns(partial)
    mixing = scheme in ("constant", "richardson", "kpp")
    out = make_ocean_physics(OceanPhysicsConfig(
        vertical_mixing=VerticalMixingConfig(scheme=scheme if mixing else "none"),
        convection=OceanConvectionConfig(scheme="none" if mixing else scheme),
        lateral_mixing=LateralMixingConfig(scheme="none"),
        surface_forcing=SurfaceForcingConfig(scheme="none"),
        shortwave_penetration=None))(s, grid, z, dt=600.0)
    for q in (out.dT_dt.data, out.dS_dt.data) + ((out.du_dt.data,) if mixing else ()):
        assert float(jnp.max(jnp.abs(q))) > 0.0
        gross = jnp.sum(jnp.abs(q) * h, axis=-1)
        net = jnp.abs(jnp.sum(q * h, axis=-1))
        # each column against its own exchange (floor: columns at rest)
        assert float(jnp.max(net / jnp.maximum(gross, 1e-6 * jnp.max(gross)))) <= 1e-11


def test_layer_thickness_ends_at_the_sea_floor():
    """Against the geometry itself: reference interfaces cut at H, stretched
    with the free surface; the column is H + eta."""
    for partial in (False, True):
        _, z, s, _ = _columns(partial)
        eta, H = np.asarray(s.eta.data), np.asarray(s.H_bathy.data)
        h = np.asarray(layer_thickness_from_jacobian(
            z, compute_ocean_jacobian(s.eta.data, s.H_bathy.data, z)))
        np.testing.assert_allclose(h.sum(-1), H + eta, rtol=1e-12)
        if partial:
            top = np.concatenate([[0.0], np.cumsum(np.asarray(z.dz_ref))])
            cut = np.minimum(top[1:], H[..., None]) - np.minimum(top[:-1], H[..., None])
            np.testing.assert_allclose(h, cut * (1 + eta / H)[..., None],
                                       rtol=1e-9, atol=1e-9)
