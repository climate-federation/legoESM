"""The halo across a pole of the lat-lon grid holds the cells half a turn away.

It sat ``halo`` columns off, and divergence and curl gave the pole, which has
no length, a flux.  See the numbers per operator in the pull request.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.operators_fv_latlon_3d import (
    cgrid_fv_scalar_advection_latlon_3d,
    fv_flux_divergence_latlon_3d,
)
from legoesm.core.operators_latlon_3d import divergence_3d, gradient_y_3d, vorticity_3d
from legoesm.grids.halo_latlon import (
    pad_halo_latlon,
    pad_halo_latlon_3d,
    pad_halo_latlon_vector,
    pad_halo_latlon_vector_3d,
)
from legoesm.grids.horizontal_kinematics import strain_rates
from legoesm.grids.latlon import create_latlon_grid
from legoesm.parallel.latlon_mpi import exchange_halo_latlon, make_latlon_band_layout


@pytest.fixture(autouse=True, scope="module")
def _x64():
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


@pytest.mark.parametrize("halo", [1, 2, 3])
@pytest.mark.parametrize("nlev", [None, 2])
@pytest.mark.parametrize("wind", [False, True])
def test_the_halo_is_half_a_turn_away(halo, nlev, wind):
    n_lat, n_lon = 6, 12
    f = np.random.default_rng(0).random((n_lat, n_lon) + (() if nlev is None else (nlev,)))
    pad = {(None, False): pad_halo_latlon, (None, True): pad_halo_latlon_vector,
           (2, False): pad_halo_latlon_3d, (2, True): pad_halo_latlon_vector_3d}[nlev, wind]
    got = np.asarray(pad(jnp.asarray(f), halo))
    sign = -1.0 if wind else 1.0
    for row in range(halo):
        for col in range(-halo, n_lon + halo):
            there = (col + n_lon // 2) % n_lon
            np.testing.assert_array_equal(got[halo - 1 - row, halo + col], sign * f[row, there])
            np.testing.assert_array_equal(got[halo + n_lat + row, halo + col], sign * f[-1 - row, there])

    one_rank = make_latlon_band_layout(0, 1, n_lat, n_lon)
    for flag in (("is_vector_u", "is_vector_v") if wind else ("is_vector_v",)):
        np.testing.assert_array_equal(
            exchange_halo_latlon(jnp.asarray(f), one_rank, halo, **{flag: wind}),
            got[:, halo:-halo])


AXIS = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)


def _sphere(n):
    grid = create_latlon_grid(n, 2 * n, dtype=jnp.float64)

    def at(lat, lon):
        lat, lon = np.meshgrid(np.asarray(lat), np.asarray(lon), indexing="ij")
        place = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
        east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
        return place, east, np.cross(place, east)

    return grid, at


def _polar_error(got, exact):
    rows = np.r_[0:2, -2:0]
    return np.abs(np.asarray(got)[rows] - exact[rows]).max() / np.sqrt((exact**2).mean())


def _scalar(place):
    return 1.0 + 0.4 * place[..., 0] + 0.3 * place[..., 1] * place[..., 2]


def _slope(place):
    """Gradient of ``_scalar`` in space (unit sphere)."""
    return np.stack([0.4 + 0 * place[..., 0], 0.3 * place[..., 2], 0.3 * place[..., 1]], -1)


def _advection(n):
    grid, at = _sphere(n)
    place, _, _ = at(grid.lat, grid.lon)
    west = np.asarray(grid.lon)[0] + (np.arange(2 * n + 1) - 0.5) * float(grid.dlon)
    turn = lambda p: np.cross(np.broadcast_to(AXIS, p.shape), p)  # noqa: E731
    pu, eu, _ = at(grid.lat, west)
    pv, _, nv = at(grid.lat_v, grid.lon)
    v = (turn(pv) * nv).sum(-1)
    v[0] = v[-1] = 0.0
    got = cgrid_fv_scalar_advection_latlon_3d(
        jnp.asarray(_scalar(place))[..., None], jnp.asarray((turn(pu) * eu).sum(-1))[..., None],
        jnp.asarray(v)[..., None], grid)[..., 0]
    return _polar_error(got * grid.radius, -(turn(place) * _slope(place)).sum(-1))


def _gradient(n):
    grid, at = _sphere(n)
    place, _, north = at(grid.lat, grid.lon)
    got = gradient_y_3d(jnp.asarray(_scalar(place))[..., None], grid)[..., 0]
    return _polar_error(got * grid.radius, (_slope(place) * north).sum(-1))


def _cells(wind, grid, at):
    place, east, north = at(grid.lat, grid.lon)
    w = wind(place)
    return place, jnp.asarray((w * east).sum(-1)), jnp.asarray((w * north).sum(-1))


def _towards(place):
    return AXIS - (place @ AXIS)[..., None] * place


def _around(place):
    return np.cross(np.broadcast_to(AXIS, place.shape), place)


def _divergence(n):
    grid, at = _sphere(n)
    place, u, v = _cells(_towards, grid, at)
    got = divergence_3d(u[..., None], v[..., None], grid)[..., 0]
    return _polar_error(got * grid.radius, -2.0 * place @ AXIS)


def _curl(n):
    grid, at = _sphere(n)
    place, u, v = _cells(_around, grid, at)
    got = vorticity_3d(u[..., None], v[..., None], grid)[..., 0]
    return _polar_error(got * grid.radius, 2.0 * place @ AXIS)


def _ice_strain(n):
    """A rigid rotation has none."""
    grid, at = _sphere(n)
    _, u, v = _cells(_around, grid, at)
    return max(float(jnp.abs(e).max()) for e in strain_rates(u, v, grid)) * float(grid.radius)


# Largest error at 24 latitudes, and the least factor it falls by at 48.
# With the halo off by its width: 0.2, 0.1, 6, 6, 0.4; divergence and curl grew
# with resolution.
LIMITS = {_advection: (0.06, 1.8), _gradient: (0.03, 3.0), _divergence: (0.2, 1.8),
          _curl: (0.2, 1.8), _ice_strain: (0.06, 1.8)}


@pytest.mark.parametrize("error", LIMITS)
def test_operators_converge_beside_the_pole(error):
    most, falls = LIMITS[error]
    coarse, fine = error(24), error(48)
    assert coarse < most and fine * falls < coarse, (coarse, fine)


def test_divergence_is_the_flux_operator_with_a_tracer_of_one():
    grid, _ = _sphere(16)
    rng = np.random.default_rng(2)
    u, v = (jnp.asarray(rng.standard_normal(grid.area.shape + (1,))) for _ in range(2))
    got = divergence_3d(u, v, grid)
    np.testing.assert_allclose(
        got, -fv_flux_divergence_latlon_3d(jnp.ones_like(u), u, v, grid),
        rtol=0, atol=1e-8 * float(jnp.abs(got).max()))  # that one leaves 1e-10 of a pole side


def test_the_net_divergence_is_zero():
    grid, _ = _sphere(16)
    rng = np.random.default_rng(1)
    u, v = (jnp.asarray(rng.standard_normal(grid.area.shape)) for _ in range(2))
    net = grid.area * divergence_3d(u[..., None], v[..., None], grid)[..., 0]
    assert abs(float(net.sum())) < 1e-13 * float(jnp.abs(net).sum())
