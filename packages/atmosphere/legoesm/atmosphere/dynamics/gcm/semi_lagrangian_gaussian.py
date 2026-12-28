"""Transport by the wind over hours on a Gaussian grid (semi-Lagrangian).

Air is followed back along a great circle with the wind at the middle of its path, and
humidity, potential temperature and the wind vector are read where it came from.  It
stays on its model level, and no force acts.

Sign conventions: ``u`` eastward, ``v`` northward.  Air, water and energy are not
conserved; a caller that needs closed budgets restores them afterwards.
Pure JAX, differentiable.

References: Staniforth and Cote (1991), semi-Lagrangian schemes; Ritchie (1987),
paths on the sphere in Cartesian coordinates.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.grids.gaussian import GaussianGrid
from legoesm.grids.vertical import HybridSigmaPressureCoordinate, pressure_from_hybrid

from legoesm import constants

_BEYOND = 2             # rows kept beyond each pole: the reach of the cubic stencil
_POLE = 1e-4            # sine of the angle to a pole
_PATH_ITERATIONS = 4


def _circle(f):
    """The rows of ``f`` continued over the north pole and down the opposite meridian."""
    return jnp.concatenate([f, jnp.roll(f, f.shape[1] // 2, axis=1)[::-1]], axis=0)


def _with_rows_beyond(circle):
    n = circle.shape[0] // 2
    return jnp.concatenate([circle[-_BEYOND:], circle[:n + _BEYOND]], axis=0)


def _spline(f):
    """Coefficients of the cubic B-spline through ``f``, solved on closed circles in
    column and row number.  Rows are evenly spaced but for the gap across a pole,
    1.5 times wider, which costs accuracy in the rows next to it."""
    c = _circle(f)
    for axis in (0, 1):
        n = c.shape[axis]
        gain = 3.0 / (2.0 + np.cos(2.0 * np.pi * np.arange(n // 2 + 1) / n))
        gain = jnp.asarray(gain, f.dtype).reshape((-1,) + (1,) * (c.ndim - 1 - axis))
        c = jnp.fft.irfft(jnp.fft.rfft(c, axis=axis) * gain, n=n, axis=axis)
    return _with_rows_beyond(c)


def _rows_lat(lat):
    return jnp.concatenate([-jnp.pi - lat[:_BEYOND][::-1], lat, jnp.pi - lat[-_BEYOND:][::-1]])


def _weights(x, cubic):
    if not cubic:
        return (0, 1.0 - x), (1, x)
    return ((-1, (1.0 - x) ** 3 / 6.0), (0, (4.0 - 6.0 * x**2 + 3.0 * x**3) / 6.0),
            (1, (1.0 + 3.0 * x + 3.0 * x**2 - 3.0 * x**3) / 6.0), (2, x**3 / 6.0))


def _sample(rows, lat, points, cubic):
    """``rows`` (lat and rows beyond, lon, level, field) at unit vectors
    ``points`` (lat, lon, level, 3), each on its own level."""
    x, y, z = jnp.moveaxis(points, -1, 0)
    # next to a pole (600 m) longitude is held at 0: its derivative grows without bound there
    near = x * x + y * y < _POLE**2
    across = jnp.sqrt(jnp.where(near, _POLE**2, x * x + y * y))
    lon = jnp.arctan2(jnp.where(near, 0.0, y), jnp.where(near, 1.0, x))
    n_lon, level = rows.shape[1], jnp.arange(rows.shape[2])
    row = jnp.interp(jnp.arctan2(z, across), _rows_lat(lat),
                     jnp.arange(rows.shape[0], dtype=lat.dtype))
    col = lon * (n_lon / (2.0 * np.pi))
    i, j = jnp.floor(row), jnp.floor(col)
    a, b = row - i, col - j
    i, j = i.astype(jnp.int32), j.astype(jnp.int32)

    @jax.checkpoint                         # reverse mode reads again instead of keeping 16 copies
    def part(rows, weight, i, j):
        return weight[..., None] * rows[i, j % n_lon, level]

    return sum(part(rows, wp * wq, i + p, j + q)
               for p, wp in _weights(a, cubic) for q, wq in _weights(b, cubic))


def _basis(grid, dtype):
    """Unit vectors (lat, lon, 1, 3): position, east, north."""
    lat, lon = (jnp.asarray(a, dtype) for a in (grid.lat[:, None, None], grid.lon[None, :, None]))
    s, c, so, co = jnp.sin(lat), jnp.cos(lat), jnp.sin(lon), jnp.cos(lon)
    return tuple(jnp.stack(jnp.broadcast_arrays(*v), axis=-1) for v in (
        (c * co, c * so, s), (-so, co, 0.0 * s), (-s * co, -s * so, c)))


def departure_points(grid: GaussianGrid, u, v, dt):
    """Unit vectors (lat, lon, level, 3) of where air at the grid points was ``dt``
    earlier, with the wind [m/s] at the middle of its path."""
    position, east, north = _basis(grid, u.dtype)
    lat = jnp.asarray(grid.lat, u.dtype)
    wind = u[..., None] * east + v[..., None] * north
    rows = _with_rows_beyond(_circle(wind))
    for _ in range(_PATH_ITERATIONS):
        middle = position - wind * (dt / (2.0 * grid.radius))
        middle = middle / jnp.linalg.norm(middle, axis=-1, keepdims=True)
        wind = _sample(rows, lat, middle, cubic=False)
    return 2.0 * jnp.sum(position * middle, axis=-1, keepdims=True) * middle - position


def carried(grid: GaussianGrid, levels: HybridSigmaPressureCoordinate, state: dict,
            dt: float) -> dict:
    """``state`` moved for ``dt`` seconds by its own wind: ``u``, ``v`` [m/s], ``t`` [K] and
    ``q`` [kg/kg] (lat, lon, level) after it.  ``state`` holds the same and ``ps`` [Pa]
    (lat, lon), which stays."""
    u, v, dtype = state["u"], state["v"], state["u"].dtype
    exner = ((pressure_from_hybrid(levels, state["ps"]) / constants.p_ref)
             ** (constants.R_d / constants.c_pd)).astype(dtype)
    _, east, north = _basis(grid, dtype)
    fields = jnp.concatenate([u[..., None] * east + v[..., None] * north,
                              jnp.stack([state["t"] / exner, state["q"]], axis=-1)], axis=-1)
    new = _sample(_spline(fields), jnp.asarray(grid.lat, dtype), departure_points(grid, u, v, dt),
                  cubic=True)
    return {"u": jnp.sum(new[..., :3] * east, axis=-1), "v": jnp.sum(new[..., :3] * north, axis=-1),
            "t": new[..., 3] * exner, "q": new[..., 4]}
