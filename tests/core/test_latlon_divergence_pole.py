"""Divergence and curl on the lat-lon grid converge in the row at a pole (#3331).

The side at the pole has no length.  It got a flux, and the error in the polar
row was 6 and 12 times the field at 24 and 48 latitudes.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.field import Field
from legoesm.core.operators_fv_latlon_3d import fv_flux_divergence_latlon_3d
from legoesm.core.operators_latlon import curl_z, divergence
from legoesm.core.operators_latlon_3d import divergence_3d, vorticity_3d
from legoesm.grids.latlon import create_latlon_grid

AXIS = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)


@pytest.fixture(autouse=True, scope="module")
def _x64():
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _polar_error(n, operator, wind):
    """Largest error in the two rows at each pole over the RMS; exact = 2 AXIS.x / R."""
    grid = create_latlon_grid(n, 2 * n, dtype=jnp.float64)
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    place = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    w = wind(place)
    u, v = (jnp.asarray((w * e).sum(-1)) for e in (east, np.cross(place, east)))
    got = np.asarray(operator(u[..., None], v[..., None], grid))[..., 0] * grid.radius
    flat = {divergence_3d: divergence, vorticity_3d: curl_z}[operator]
    np.testing.assert_allclose(
        np.asarray(flat(Field(data=u), Field(data=v), grid).data) * grid.radius, got, atol=1e-11)
    exact = 2.0 * place @ AXIS
    rows = np.r_[0:2, -2:0]
    return np.abs(got[rows] - exact[rows]).max() / np.sqrt((exact**2).mean())


@pytest.mark.parametrize("operator, wind", [
    (divergence_3d, lambda x: (x @ AXIS)[..., None] * x - AXIS),
    (vorticity_3d, lambda x: np.cross(np.broadcast_to(AXIS, x.shape), x)),
], ids=["divergence", "curl"])
def test_converges_at_the_pole(operator, wind):
    coarse, fine = (_polar_error(n, operator, wind) for n in (24, 48))
    assert coarse < 0.04 and coarse > 1.9 * fine, (coarse, fine)  # measured 0.028, 0.014


def test_is_the_flux_operator_with_a_tracer_of_one_and_closes():
    grid = create_latlon_grid(16, 32, dtype=jnp.float64)
    rng = np.random.default_rng(2)
    u, v = (jnp.asarray(rng.standard_normal(grid.area.shape + (1,))) for _ in range(2))
    got = divergence_3d(u, v, grid)
    np.testing.assert_allclose(
        got, -fv_flux_divergence_latlon_3d(jnp.ones_like(u), u, v, grid),
        rtol=0, atol=1e-8 * float(jnp.abs(got).max()))  # that one leaves 1e-10 of a pole side
    net = grid.area[..., None] * got
    assert abs(float(net.sum())) < 1e-14 * float(jnp.abs(net).sum())
