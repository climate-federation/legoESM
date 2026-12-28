"""Transport by the wind over hours on a Gaussian grid (semi_lagrangian_gaussian.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.dynamics.gcm.semi_lagrangian_gaussian import (
    _sample,
    carried,
    departure_points,
)
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.vertical import create_hybrid_coordinate, pressure_from_hybrid

from legoesm import constants

DT = 10800.0


@pytest.fixture(scope="module", autouse=True)
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _levels(n, dtype=jnp.float64):
    s = np.linspace(0.0, 1.0, n + 1)
    return create_hybrid_coordinate(n, 0.02 * (1.0 - s), s, 1e5, dtype=dtype)


def test_air_moves_over_the_pole():
    """Solid rotation about an axis tilted by 60 degrees: the departure points, and a
    blob of humidity and of potential temperature and the wind vector found there."""
    grid, n = create_gaussian_grid(42), 2
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    tilt, speed = np.deg2rad(60.0), 40.0
    u = speed * (np.cos(lat) * np.cos(tilt) + np.sin(lat) * np.cos(lon) * np.sin(tilt))
    v = -speed * np.sin(lon) * np.sin(tilt)
    full = lambda a: jnp.repeat(jnp.asarray(a)[..., None], n, axis=-1)  # noqa: E731
    got = np.asarray(departure_points(grid, full(u), full(v), DT))
    here = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    axis, angle = np.array([-np.sin(tilt), 0.0, np.cos(tilt)]), -speed * DT / grid.radius
    exact = (here * np.cos(angle) + np.cross(axis, here) * np.sin(angle)
             + (here @ axis)[..., None] * axis * (1.0 - np.cos(angle)))
    moved = np.abs(exact - here).max()
    assert moved > 0.06 and np.abs(got[:, :, 0] - exact).max() < 2e-3 * moved

    blob = lambda r: np.exp(-15.0 * ((r - np.array([0.3, -0.2, 0.93])) ** 2).sum(-1))  # noqa: E731
    ps = jnp.full(lat.shape, 1e5)
    exner = ((pressure_from_hybrid(_levels(n), ps) / constants.p_ref)
             ** (constants.R_d / constants.c_pd))
    new = carried(grid, _levels(n), dict(ps=ps, u=full(u), v=full(v), q=full(blob(here)),
                                         t=full(300.0 + blob(here)) * exner), DT)
    change = np.abs(blob(exact) - blob(here)).max()
    assert change > 0.2
    for a in (np.asarray(new["q"]), np.asarray(new["t"] / exner) - 300.0):
        error = np.abs(a[..., 1] - blob(exact)) / change
        assert error.max() < 0.025                  # the rows next to a pole
        assert error[np.abs(np.rad2deg(lat)) < 80.0].max() < 5e-3
    wind = speed * np.cross(axis, exact)
    for k, unit in (("u", np.stack([-np.sin(lon), np.cos(lon), 0.0 * lon], -1)),
                    ("v", np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon),
                                    np.cos(lat)], -1))):
        np.testing.assert_allclose(np.asarray(new[k])[..., 0], (wind * unit).sum(-1),
                                   atol=2e-3 * speed)


def test_gradients():
    grid, n = create_gaussian_grid(10), 6
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    wave = jnp.asarray(np.cos(lat) ** 2 * np.cos(2.0 * lon))[..., None]
    key = np.random.default_rng(0)
    pick = {k: jnp.asarray(key.standard_normal((grid.n_lat, grid.n_lon, n))) / w
            for k, w in (("u", 10.0), ("v", 10.0), ("q", 1e-2), ("t", 100.0))}

    def f(c):
        state = {"ps": 1e5 * (1.0 + 1e-3 * c * wave[..., 0]), "v": 5.0 * wave * jnp.ones(n),
                 "u": 30.0 * jnp.cos(grid.lat)[:, None, None] * jnp.ones_like(pick["u"]) + 3.0 * c,
                 "t": 280.0 + jnp.linspace(8.0, 0.0, n) + (1.0 + c) * wave,
                 "q": 5e-3 * (1.0 + c * wave) * jnp.linspace(0.1, 1.0, n)}
        out = carried(grid, _levels(n), state, DT)
        return sum((out[k] * pick[k]).sum() for k in pick)

    # air that comes from a pole or from right beside it
    rows = jnp.asarray(key.standard_normal((grid.n_lat + 4, grid.n_lon, 1, 1)))
    for r in ([0.0, 0.0, 1.0], [1e-7, -1e-7, -1.0]):
        slope = jax.grad(lambda r: _sample(rows, grid.lat, r[None, None, None], cubic=True).sum())(
            jnp.array(r))
        assert float(jnp.abs(slope).max()) < 1.0
    check_grads(f, (0.1,), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3)
