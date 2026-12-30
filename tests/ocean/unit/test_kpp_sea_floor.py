"""KPP looks for the boundary-layer depth above the sea floor only.

Reference: the same column on a vertical grid that ends at its deepest cell.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy  # noqa: E402
from legoesm.ocean.eos import wright_eos  # noqa: E402
from legoesm.ocean.physics.vertical_mixing import kpp  # noqa: E402
from legoesm.ocean.physics.vertical_mixing.config import KPPConfig  # noqa: E402
from legoesm.ocean.vertical import (  # noqa: E402
    create_ocean_z_star,
    create_partial_cell_coordinate,
)

NLEV = 40


@pytest.fixture(autouse=True)
def _fp64():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


def _grids(nwet):
    full = create_ocean_z_star(n_levels=NLEV, H_max=4000.0)
    depth = jnp.cumsum(full.dz_ref)
    shallow = create_partial_cell_coordinate(full, depth[nwet - 1:nwet])
    assert int(shallow.bottom_level[0]) == nwet - 1
    ends_there = full._replace(dz_ref=full.dz_ref[:nwet], dz_half_ref=full.dz_half_ref[:nwet - 1])
    return shallow, ends_there, np.asarray(depth - 0.5 * full.dz_ref)


def _column(z, nwet, dT_dz, dry_T):
    T = np.where(np.arange(NLEV) < nwet, 15.0 - dT_dz * z, dry_T)
    return jnp.asarray(T[None]), jnp.full((1, NLEV), 35.0), jnp.asarray(1.0e4 * z[None])


def _kpp(coord, T, S, p, n, structure, B_f, u=None):
    T, S, p = T[:, :n], S[:, :n], p[:, :n]
    u = jnp.zeros_like(T) if u is None else u[:, :n]
    cfg = KPPConfig(bld_structure=structure)
    rest = jnp.zeros_like(T)
    rho = wright_eos(T, S, p)
    u_star, B = jnp.array([7e-3]), jnp.array([B_f])
    h = kpp._boundary_layer_depth(
        rho, T, S, u, rest, coord, jnp.ones(1), u_star, B, cfg, eos_fn=wright_eos)
    out = kpp.kpp_vertical_mixing(
        u, rest, T, S, rho, jnp.zeros(1), coord, jnp.ones(1), cfg,
        tau_x=jnp.array([0.05]), tau_y=jnp.zeros(1), B_f=B, Q_sfc_T=jnp.array([-1e-5]),
        Q_sfc_S=jnp.zeros(1), apply_diffusion=False, eos_fn=wright_eos, p_cell=p)
    return float(h[0]), np.asarray(out.K_v[0]), np.asarray(out.A_v[0])


@pytest.mark.parametrize("structure", ["legacy", "cvmix"])
@pytest.mark.parametrize("nwet", [4, 10, 18])
@pytest.mark.parametrize("dT_dz, B_f", [(0.0, 1e-7), (0.0, -1e-9), (1e-3, -1e-9), (0.1, 1e-7)])
def test_shallow_column_equals_a_grid_that_ends_at_the_sea_floor(structure, nwet, dT_dz, B_f):
    shallow, ends_there, z = _grids(nwet)
    reference = _kpp(ends_there, *_column(z, nwet, dT_dz, 0.0), nwet, structure, B_f)
    for dry_T in (15.0, 0.0, 30.0):     # what is stored below the sea floor must not matter
        h, K_v, A_v = _kpp(shallow, *_column(z, nwet, dT_dz, dry_T), NLEV, structure, B_f)
        assert h <= z[nwet - 1] + 1e-9
        np.testing.assert_allclose(h, reference[0], rtol=1e-10)
        np.testing.assert_allclose(K_v[:nwet - 1], reference[1], rtol=1e-10)
        np.testing.assert_allclose(A_v[:nwet - 1], reference[2], rtol=1e-10)


@pytest.mark.parametrize("structure", ["legacy", "cvmix"])
@pytest.mark.parametrize("dT_dz", [1e-3, 3e-3, 1e-2])
@pytest.mark.parametrize("shear", [0.1, 0.3, 1.0])
def test_sheared_column_does_not_see_the_water_stored_below_the_sea_floor(
        structure, dT_dz, shear):
    """With shear the depth can fall into the deepest cells, whose stratification
    must not be taken across the sea floor."""
    nwet = 6
    shallow, ends_there, z = _grids(nwet)
    u = jnp.asarray((shear * (1.0 - z / z[nwet - 1]) * (np.arange(NLEV) < nwet))[None])
    reference = _kpp(ends_there, *_column(z, nwet, dT_dz, 0.0), nwet, structure, -1e-9, u)
    for dry_T in (15.0, -1.0, 30.0):
        h, K_v, A_v = _kpp(
            shallow, *_column(z, nwet, dT_dz, dry_T), NLEV, structure, -1e-9, u)
        np.testing.assert_allclose(h, reference[0], rtol=1e-10)
        np.testing.assert_allclose(K_v[:nwet - 1], reference[1], rtol=1e-10)
        np.testing.assert_allclose(A_v[:nwet - 1], reference[2], rtol=1e-10)


@pytest.mark.parametrize("structure", ["legacy", "cvmix"])
def test_gradient_through_a_shallow_and_a_land_column_is_finite(structure):
    full = create_ocean_z_star(n_levels=NLEV, H_max=4000.0)
    coord = create_partial_cell_coordinate(full, jnp.array([120.0, 0.0, 4000.0]))
    z = jnp.cumsum(full.dz_ref) - 0.5 * full.dz_ref
    cfg = KPPConfig(bld_structure=structure)

    def depth(slope):
        T = jnp.broadcast_to(15.0 - slope * z, (3, NLEV))
        S, rest = jnp.full_like(T, 35.0), jnp.zeros_like(T)
        return kpp._boundary_layer_depth(
            wright_eos(T, S, 1e4 * z), T, S, rest, rest, coord, jnp.ones(3),
            jnp.full(3, 7e-3), jnp.full(3, 1e-8), cfg, eos_fn=wright_eos)

    h, dh = jax.jvp(depth, (1e-3,), (1.0,))
    g = jax.grad(lambda s: jnp.sum(depth(s)))(1e-3)
    assert np.all(np.isfinite(h)) and np.isfinite(float(g))
    np.testing.assert_allclose(float(g), float(jnp.sum(dh)), rtol=1e-8)
