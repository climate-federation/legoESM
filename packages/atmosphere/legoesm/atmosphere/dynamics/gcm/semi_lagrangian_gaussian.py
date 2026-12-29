"""One long semi-Lagrangian step on a Gaussian grid, centred on a forecast of its end.

Given a state and any model's forecast of the state ``dt`` later, air is followed
back along the mean of the two winds.  Humidity, potential temperature and momentum
after the step are those found where the air came from; at large scales the wind also
gets the pressure force and the Coriolis term, averaged over the two ends of the path.
At small scales the two ends show gravity waves that reverse within the step.
What transport decides is then no longer up to the forecast, only the path is.

Potential temperature is kept (dry adiabatic flow), so the air arriving at a level
comes from the level where its potential temperature was found at the start.  The
vertical motion needs no divergence: over hours the divergence at the two ends is
mostly gravity waves, not the mean over the step.

Sign conventions: ``u`` eastward, ``v`` northward, levels count downward, a positive
level shift means the air came from further down.  The step does not conserve
air, water or energy; a caller that needs closed budgets restores them afterwards.
Pure JAX, differentiable.

References: Staniforth and Cote (1991), semi-Lagrangian schemes; Ritchie (1987),
paths on the sphere in Cartesian coordinates.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.grids.gaussian import (
    GaussianGrid,
    sh_analysis_3d,
    sh_synthesis_3d,
    spectral_gradient_3d,
    uv_from_vordiv_3d,
    vordiv_from_uv_3d,
)
from legoesm.grids.vertical import (
    HybridSigmaPressureCoordinate,
    compute_geopotential_hybrid,
    compute_mass_flux_from_cumsum,
    dp_from_hybrid,
    pressure_from_hybrid,
    sb81_full_level_ln_p,
)

from legoesm import constants

_BEYOND = 2             # rows kept beyond each pole: the reach of the cubic stencil
_POLE = 1e-4            # sine of the angle to a pole
_PATH_ITERATIONS = 4
_SHIFT_ITERATIONS = 6
_LARGEST_SHIFT = 4.0    # levels
_LEAST_GRADIENT = 0.15  # K per level: where potential temperature hardly changes a shift means little


def _circle(f):
    """The rows of ``f`` continued over the north pole and down the opposite meridian."""
    return jnp.concatenate([f, jnp.roll(f, f.shape[1] // 2, axis=1)[::-1]], axis=0)


def _with_rows_beyond(circle):
    n = circle.shape[0] // 2
    return jnp.concatenate([circle[-_BEYOND:], circle[:n + _BEYOND]], axis=0)


def _spline_gain(n):
    return 3.0 / (2.0 + np.cos(2.0 * np.pi * np.arange(n // 2 + 1) / n))


def _spline(f):
    """Coefficients of the cubic B-spline through ``f``, solved on closed circles in
    column and row number.  Rows are evenly spaced but for the gap across a pole,
    1.5 times wider, which costs accuracy in the rows next to it."""
    n_lat, n_lon = f.shape[:2]
    gain = jnp.asarray(_spline_gain(n_lon), f.dtype).reshape((-1,) + (1,) * (f.ndim - 2))
    f = jnp.fft.irfft(jnp.fft.rfft(f, axis=1) * gain, n=n_lon, axis=1)
    # along the meridians as one matrix: on a GPU faster than transforms across the arrays
    one = np.fft.irfft(_spline_gain(2 * n_lat), n=2 * n_lat)
    row, from_row = np.arange(-_BEYOND, n_lat + _BEYOND), np.arange(2 * n_lat)
    solve = jnp.asarray(one[(row[:, None] - from_row) % (2 * n_lat)], f.dtype)
    with jax.default_matmul_precision("highest"):
        return jnp.tensordot(solve, _circle(f), axes=1)


def _rows_lat(lat):
    return jnp.concatenate([-jnp.pi - lat[:_BEYOND][::-1], lat, jnp.pi - lat[-_BEYOND:][::-1]])


def _row(angle, lat):
    """``(row, part of the way to the next)`` of latitudes ``angle`` in :func:`_rows_lat`.
    Gaussian latitudes are so evenly spaced that the first estimate is at most one row off."""
    rows, n = _rows_lat(lat), lat.size
    row = (_BEYOND + (angle - lat[0]) * ((n - 1) / (lat[-1] - lat[0]))).astype(jnp.int32)
    row = jnp.clip(row, 1, n + 2 * _BEYOND - 3)
    row = row + (angle >= rows[row + 1]).astype(jnp.int32) - (angle < rows[row]).astype(jnp.int32)
    return row, (angle - rows[row]) / (rows[row + 1] - rows[row])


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
    i, a = _row(jnp.arctan2(z, across), lat)
    col = lon * (n_lon / (2.0 * np.pi))
    j = jnp.floor(col)
    j, b = j.astype(jnp.int32), col - j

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


def _at_level(f, shift):
    """``f`` (..., level, field) at ``level + shift``: linear, held at top and bottom."""
    n = f.shape[-2]
    k = jnp.clip(jnp.arange(n) + shift, 0.0, n - 1.0)
    i = jnp.minimum(k.astype(jnp.int32), n - 2)
    r = (k - i)[..., None]
    return (jnp.take_along_axis(f, i[..., None], axis=-2) * (1.0 - r)
            + jnp.take_along_axis(f, i[..., None] + 1, axis=-2) * r)


def level_shift(theta, target):
    """How many levels further down ``theta`` (..., level) equals ``target``, by Newton
    steps.  With slopes centred on the levels they always approach the solution; the
    last, with the slope between the two levels, lands on it and has its derivative
    (through all steps that would explode beside well-mixed air).  Where ``theta``
    changes by less than ``_LEAST_GRADIENT`` per level, the steps and the derivative
    shrink with the slope, to none in well-mixed air."""
    both = jnp.stack([theta, jnp.gradient(theta, axis=-1)], axis=-1)
    between = jnp.diff(theta, axis=-1)
    level, last = jnp.arange(theta.shape[-1]), theta.shape[-1] - 2
    shift = jnp.zeros_like(theta)
    for n in range(_SHIFT_ITERATIONS):
        shift = jax.lax.stop_gradient(shift)
        value, slope = jnp.moveaxis(_at_level(both, shift), -1, 0)
        if n == _SHIFT_ITERATIONS - 1:
            above = jnp.clip((level + shift).astype(jnp.int32), 0, last)
            slope = jnp.take_along_axis(between, above, axis=-1)
        slope = jax.lax.stop_gradient(slope)
        step = (value - target) * slope / jnp.maximum(slope ** 2, _LEAST_GRADIENT ** 2)
        shift = jnp.clip(shift - jnp.clip(step, -1.0, 1.0), -_LARGEST_SHIFT, _LARGEST_SHIFT)
    return shift


def _pressure_force(grid, levels, ps, t, surface_geopotential):
    """Eastward and northward acceleration [m/s2] by the hydrostatic pressure force,
    ``-grad(Phi) - R_d T grad(ln p)`` as in the spectral core."""
    phi = compute_geopotential_hybrid(t, ps, levels, surface_geopotential)
    # a GPU's default for these products in single precision (TF32, 10 bits) loses the
    # gradient in the rounding of the geopotential
    with jax.default_matmul_precision("highest"):
        east, north = spectral_gradient_3d(grid, sh_analysis_3d(grid, jnp.concatenate(
            [phi, sb81_full_level_ln_p(levels, ps)], axis=-1)))
    n = t.shape[-1]
    return tuple((-g[..., :n] - constants.R_d * t * g[..., n:]).astype(t.dtype)
                 for g in (east, north))


def _large_scales(grid, u, v, degree):
    """The vector field ``u, v`` without the degrees above ``degree``."""
    keep, dtype = (grid.ls <= degree)[:, None], jnp.result_type(u.dtype, jnp.complex64)
    with jax.default_matmul_precision("highest"):
        parts = uv_from_vordiv_3d(grid, *(jnp.where(keep, a, 0.0).astype(dtype)
                                          for a in vordiv_from_uv_3d(grid, u, v)))
    return tuple((a / grid.cos_lat[:, None, None]).astype(u.dtype) for a in parts)


def _exner(levels, ps, dtype):
    return ((pressure_from_hybrid(levels, ps) / constants.p_ref)
            ** (constants.R_d / constants.c_pd)).astype(dtype)


def _carry(grid, points, u, v, *scalars):
    """The wind as a vector (3 Cartesian components) and ``scalars`` at ``points``:
    (lat, lon, level, 3 + number of scalars)."""
    _, east, north = _basis(grid, u.dtype)
    fields = jnp.concatenate([u[..., None] * east + v[..., None] * north,
                              jnp.stack(scalars, axis=-1)], axis=-1)
    return _sample(_spline(fields), jnp.asarray(grid.lat, u.dtype), points, cubic=True)


def carried(grid: GaussianGrid, levels: HybridSigmaPressureCoordinate, state: dict,
            dt: float) -> dict:
    """``state`` (as in :func:`semi_lagrangian_step`) moved for ``dt`` seconds by its own
    wind along the levels: no forces and no vertical motion.  Kept are humidity,
    potential temperature and the wind vector."""
    u, v = state["u"], state["v"]
    exner = _exner(levels, state["ps"], u.dtype)
    new = _carry(grid, departure_points(grid, u, v, dt), u, v, state["t"] / exner, state["q"])
    _, east, north = _basis(grid, u.dtype)
    return {"u": jnp.sum(new[..., :3] * east, axis=-1), "v": jnp.sum(new[..., :3] * north, axis=-1),
            "t": new[..., 3] * exner, "q": new[..., 4]}


def vertical_motion(grid: GaussianGrid, levels: HybridSigmaPressureCoordinate, state: dict,
                    dt: float) -> dict:
    """The changes of ``state`` (``ps``, ``t``, ``q``, ``u``, ``v``) over ``dt`` seconds by the
    vertical motion that the wind's divergence demands, held at its present rate: potential
    temperature, humidity and wind from the level where the air came from, at most
    ``_LARGEST_SHIFT`` away (a tendency times a long ``dt`` would grow without bound), and
    the air gathered in the column."""
    ps, dtype = state["ps"], state["t"].dtype
    with jax.default_matmul_precision("highest"):
        divergence = sh_synthesis_3d(grid, vordiv_from_uv_3d(grid, state["u"], state["v"])[1])
        east, north = spectral_gradient_3d(grid, sh_analysis_3d(grid, ps[..., None]))
    # div(v dp) = dp div(v) + v . grad(dp), summed from the top; the flux is positive downward
    dp = dp_from_hybrid(levels, ps)
    outflow = jnp.cumsum(divergence * dp + levels.dB * (
        state["u"] * east + state["v"] * north), axis=-1)
    flux = compute_mass_flux_from_cumsum(outflow, outflow[..., -1:], levels)
    exner = _exner(levels, ps, dtype)
    shift = jnp.clip(-dt * (flux[..., :-1] + flux[..., 1:]) / (2.0 * dp),
                     -_LARGEST_SHIFT, _LARGEST_SHIFT).astype(dtype)
    f = jnp.stack([state["t"] / exner, state["q"], state["u"], state["v"]], axis=-1)
    t, q, u, v = jnp.moveaxis(_at_level(f, shift) - f, -1, 0)
    return {"t": t * exner, "q": q, "u": u, "v": v, "ps": (-dt * outflow[..., -1]).astype(dtype)}


def forces(grid: GaussianGrid, levels: HybridSigmaPressureCoordinate, state: dict, dt: float,
           surface_geopotential):
    """The change of ``u`` and ``v`` over ``dt`` seconds by the present pressure force and
    Coriolis term."""
    u, v = state["u"], state["v"]
    f = 2.0 * grid.omega * jnp.sin(jnp.asarray(grid.lat, u.dtype))[:, None, None]
    fx, fy = _pressure_force(grid, levels, state["ps"], state["t"], surface_geopotential)
    return dt * (fx + f * v), dt * (fy - f * u)


def semi_lagrangian_step(grid: GaussianGrid, levels: HybridSigmaPressureCoordinate,
                         start: dict, end: dict, dt: float, surface_geopotential,
                         force_degree: int) -> dict:
    """The state ``dt`` seconds after ``start`` from one semi-Lagrangian step.

    ``start`` and ``end`` (a forecast): ``ps`` [Pa] (lat, lon) and ``u``, ``v`` [m/s],
    ``t`` [K], ``q`` [kg/kg] (lat, lon, level).  The pressure force and the Coriolis
    term act on degrees up to ``force_degree``.  Returns ``u``, ``v`` and ``q``, and in
    ``t`` the temperature that the air would have without any vertical motion."""
    dtype = start["u"].dtype
    _, east, north = _basis(grid, dtype)
    f = 2.0 * grid.omega * jnp.sin(jnp.asarray(grid.lat, dtype))[:, None, None]
    u, v, h = start["u"], start["v"], dt / 2.0
    points = departure_points(grid, (u + end["u"]) / 2.0, (v + end["v"]) / 2.0, dt)
    fx, fy = _pressure_force(grid, levels, start["ps"], start["t"], surface_geopotential)
    fx, fy = _large_scales(grid, fx + f * v, fy - f * u, force_degree)
    along = _carry(grid, points, u + h * fx, v + h * fy,
                   start["t"] / _exner(levels, start["ps"], dtype), start["q"])

    theta, scale = along[..., 3], _exner(levels, end["ps"], dtype)
    came = _at_level(along, level_shift(theta, end["t"] / scale))
    a, b = (jnp.sum(came[..., :3] * unit, axis=-1) for unit in (east, north))
    fx, fy = _pressure_force(grid, levels, end["ps"], end["t"], surface_geopotential)
    p, q, r = a + h * fx, b + h * fy, h * f         # u - r v = p, v + r u = q
    du, dv = _large_scales(grid, (p + r * q) / (1.0 + r * r) - a, (q - r * p) / (1.0 + r * r) - b,
                           force_degree)
    return {"u": a + du, "v": b + dv, "q": came[..., 4], "t": theta * scale}
