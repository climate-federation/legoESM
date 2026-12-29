"""Moving sea ice on the cube and the lat-lon grid keeps its volume (#3319).

The flux divergence took the wind along the i grid lines for the wind through
the x-faces, although the two stand 60 to 120 degrees apart, and each panel
computed its own flux through a common edge.  A patch that slid along a cube
edge gained 16 % of its volume in 20 days, one over a cube corner 41 %.  On both
grids a cell beside a sharp ice edge gave more than it had, and the cut at zero
that followed was new ice: 2 to 7 % for a disc on the lat-lon grid.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.core.operators_fv import fv_flux_divergence
from legoesm.core.operators_fv_latlon import fv_flux_divergence_latlon
from legoesm.grids.cubed_sphere import (
    create_cubed_sphere,
    create_cubed_sphere_panel,
    rotate_winds_geo_to_grid,
)
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ice.transport import advect_ice_tracers

FORMS = ("ed", "equiangular")          # the two cubes
GRIDS = (*FORMS, "lat-lon")
# The lat-lon halo across the pole sits a few columns off (known, see
# _serial_pad_then_strip_lon in parallel/latlon_mpi.py), and a pole face has
# 1e-10 of its length left; with the halo put right the books close to 1e-16.
ROUND_OFF = {"ed": 1e-13, "equiangular": 1e-13, "lat-lon": 1e-12}


@pytest.fixture(autouse=True, scope="module")
def _x64():
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _grid(n, form):
    if form == "lat-lon":
        return create_latlon_grid(2 * n, 4 * n, dtype=jnp.float64)
    return create_cubed_sphere(n, gnomonic=form, dtype=jnp.float64)


def _divergence(ice, u, v, grid, **options):
    flat = ice.ndim == 2
    return (fv_flux_divergence_latlon if flat else fv_flux_divergence)(ice, u, v, grid, **options)


def _wind(grid, blow):
    """Unit vectors to the cells, and ``blow(place)`` on the grid's own axes."""
    lon, lat = np.asarray(grid.lon), np.asarray(grid.lat)
    if lat.ndim == 1:
        lat, lon = np.meshgrid(lat, lon, indexing="ij")
    place = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    wind = blow(place)
    u = jnp.asarray((wind * east).sum(-1))
    v = jnp.asarray((wind * np.cross(place, east)).sum(-1))
    if lat.ndim == 3:
        u, v = rotate_winds_geo_to_grid(u, v, grid.angle)
    return place, u, v


def _rotation(grid, axis, speed):
    """Wind of a rigid rotation: no divergence, exact motion known."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return _wind(grid, lambda place: speed * np.cross(np.broadcast_to(axis, place.shape), place))


# Northward along the cube edge at 45 E; the faster patch passes the cube corner at 35 N.
PATHS = {"along an edge": (1.0, 0.0), "over a corner": (5.0, 0.2)}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("rim", ["thin ice", "open water"])
@pytest.mark.parametrize("form", GRIDS)
def test_a_moving_patch_keeps_its_volume_area_heat_and_snow(form, rim, path):
    """Closed to round-off.  Beside open water the model takes out what is
    thinner than 1e-12 m (``_VOL_FLOOR``), hence the wider limit there."""
    n, dt, steps = 12, 7200.0, 120
    grid = _grid(n, form)
    speed, z0 = PATHS[path]
    place, u, v = _rotation(grid, (1.0, -1.0, 0.0), speed)
    centre = np.array([1.0, 1.0, z0]) / np.sqrt(2.0 + z0**2)
    r = np.arccos(np.clip(place @ centre, -1.0, 1.0))
    one = np.ones_like(r)
    if rim == "open water":
        state, rtol = (2.0 * one, np.where(r < 0.35, 0.5, 0.0), 260.0 * one, 0.3 * one), 1e-9
    else:
        bump = np.exp(-((r / 0.25) ** 2))
        state, rtol = (1.0 + bump, 0.05 + 0.45 * bump, 255.0 + 15.0 * place[..., 0],
                       0.1 + 0.2 * bump), ROUND_OFF[form]
    state = tuple(jnp.asarray(x) for x in state)

    def content(h, cover, temperature, snow):
        return jnp.stack([jnp.sum(grid.area * x) for x in (
            h * cover, cover, temperature * h * cover, snow * cover)])

    def step(state, _):
        h, cover, temperature, snow = state
        # As in sea_ice.py: the snow rides with the cover before the step.
        moved = advect_ice_tracers(h, cover, temperature, u, v, grid, dt)
        snow = advect_ice_tracers(snow, cover, temperature, u, v, grid, dt)[0]
        return (*moved, snow), jnp.min(jnp.stack([moved[0], moved[1], snow]))

    after, lowest = jax.jit(lambda s: jax.lax.scan(step, s, None, length=steps))(state)
    assert float(jnp.max(jnp.abs(after[1] - state[1]))) > 0.1       # it has moved
    assert float(lowest.min()) >= 0.0
    np.testing.assert_allclose(content(*after), content(*state), rtol=rtol)


@pytest.mark.parametrize("form", FORMS)
def test_uniform_ice_stays_uniform(form):
    """Thickness and temperature to round-off in any wind.  The cover follows
    the divergence of the wind on the grid, which for a rotation goes to zero:
    0.25 of speed / radius at any resolution before (#3319)."""
    worst = []
    for n in (12, 24, 48):
        grid = _grid(n, form)
        _, u, v = _rotation(grid, (1.0, 2.0, -3.0), 1.0)
        one = jnp.ones((6, n, n))
        worst.append(float(grid.radius * jnp.max(jnp.abs(fv_flux_divergence(one, u, v, grid)))))
    assert worst[-1] < 0.02 and worst[1] < 0.6 * worst[0] and worst[2] < 0.6 * worst[1], worst

    grid = _grid(12, form)
    place, _, _ = _rotation(grid, (0.0, 0.0, 1.0), 1.0)
    u, v = 5.0 * place[..., 0], 5.0 * place[..., 1] * place[..., 2]     # not free of divergence
    h, cover, temperature = advect_ice_tracers(
        jnp.full((6, 12, 12), 2.0), jnp.full((6, 12, 12), 0.5), jnp.full((6, 12, 12), 260.0),
        jnp.asarray(u), jnp.asarray(v), grid, 7200.0)
    assert float(jnp.ptp(cover)) > 1e-3
    np.testing.assert_allclose(h, 2.0, rtol=1e-13)
    np.testing.assert_allclose(temperature, 260.0, rtol=1e-13)


def test_thickness_categories_are_moved_like_single_ones():
    n = 8
    grid = _grid(n, "ed")
    rng = np.random.default_rng(5)
    h, cover = (jnp.asarray(rng.random((6, n, n, 2))) for _ in range(2))
    cover = jnp.where(cover < 0.5, 0.0, 0.5 * cover)
    temperature = jnp.asarray(rng.uniform(250.0, 270.0, (6, n, n, 2)))
    _, u, v = _rotation(grid, (1.0, 2.0, -3.0), 10.0)
    both = advect_ice_tracers(h, cover, temperature, u, v, grid, 7200.0)
    for k in range(2):
        alone = advect_ice_tracers(
            h[..., k], cover[..., k], temperature[..., k], u, v, grid, 7200.0)
        for a, b in zip(both, alone):
            np.testing.assert_allclose(a[..., k], b, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("form", ["ed", "lat-lon"])
def test_cover_above_one_becomes_thicker_ice(form):
    """Wind that piles the ice up: the cover is cut at one, and volume, heat and
    snow of the cut part stay in the cell."""
    grid = _grid(12, form)
    towards = np.array([1.0, 0.4, 0.5]) / np.linalg.norm([1.0, 0.4, 0.5])
    place, u, v = _wind(grid, lambda p: 5.0 * (towards - (p @ towards)[..., None] * p))
    one = jnp.ones(place.shape[:-1])
    h, cover, temperature, snow = 2.0 * one, 0.9 * one, 260.0 * one, 0.3 * one
    start = [float(jnp.sum(grid.area * x)) for x in (h * cover, cover, snow * cover)]
    for _ in range(48):
        old = cover
        snow, _, _ = advect_ice_tracers(snow, old, temperature, u, v, grid, 3600.0)
        h, cover, temperature = advect_ice_tracers(h, old, temperature, u, v, grid, 3600.0)
    end = [float(jnp.sum(grid.area * x)) for x in (h * cover, cover, snow * cover)]
    assert float(cover.max()) == 1.0 and float(h.max()) > 2.1        # the cut acts
    assert end[1] < 0.999 * start[1]
    np.testing.assert_allclose([end[0], end[2]], [start[0], start[2]], rtol=1e-12)
    np.testing.assert_allclose(temperature, 260.0, rtol=1e-12)


@pytest.mark.parametrize("form", ["ed", "lat-lon"])
@pytest.mark.parametrize("courant", [0.1, 3.0])
def test_no_cell_gives_more_than_it_has(courant, form):
    """Scattered ice, random wind: an empty cell gave ice away beside a step, and
    the cut at zero that followed was new ice (#3319)."""
    n = 12
    grid = _grid(n, form)
    shape = grid.area.shape
    rng = np.random.default_rng(3319)
    ice = jnp.asarray(np.where(rng.random(shape) < 0.6, 0.0, rng.random(shape)))
    u, v = (jnp.asarray(rng.uniform(-1.0, 1.0, shape)) for _ in range(2))
    dt = courant * float(jnp.sqrt(jnp.min(grid.area)))
    free = ice + dt * _divergence(ice, u, v, grid)
    assert float(free.min()) < -1e-3                          # the case is a real one
    new = ice + dt * _divergence(ice, u, v, grid, dt=dt)
    assert float(new.min()) > -1e-15
    np.testing.assert_allclose(float(jnp.sum(grid.area * new)),
                               float(jnp.sum(grid.area * ice)), rtol=ROUND_OFF[form])


@pytest.mark.parametrize("form", ["ed", "lat-lon"])
def test_gradient_through_the_outflow_limit(form):
    """The limit is the exact minimum of ``core/positive_definite.py``: the
    derivative is right on both sides of it, and an empty cell passes on what
    is added to it."""
    n = 4
    grid = _grid(n, form)
    shape = grid.area.shape
    rng = np.random.default_rng(1)
    ice = jnp.asarray(0.2 + rng.random(shape))
    u, v = (jnp.asarray(rng.uniform(-1.0, 1.0, shape)) for _ in range(2))
    dt = 1.5 * float(jnp.sqrt(jnp.min(grid.area)))

    def step(ice, u, v):
        return ice + dt * _divergence(ice, u, v, grid, limiter=False, dt=dt)

    limited = step(ice, u, v) - ice - dt * _divergence(ice, u, v, grid, limiter=False)
    assert float(jnp.max(jnp.abs(limited))) > 0.01             # the limit acts
    check_grads(step, (ice, u, v), order=1, eps=1e-6, rtol=1e-6, atol=1e-6)

    cell, east_of_it = ((4, 5), (4, 6)) if form == "lat-lon" else ((0, 1, 1), (0, 2, 1))
    drift = jnp.full(shape, 0.1)
    _, passed_on = jax.jvp(lambda q: step(q, drift, 0.0 * drift),
                           (jnp.zeros(shape),), (jnp.zeros(shape).at[cell].set(1.0),))
    assert float(passed_on[east_of_it]) > 0.01


def test_walls_of_a_one_face_panel_are_closed():
    n = 8
    panel = create_cubed_sphere_panel(n, dtype=jnp.float64)
    ice = jnp.asarray(np.random.default_rng(2).random((1, n, n)))
    u = v = jnp.ones((1, n, n))
    dt = 1e4
    new = ice + dt * fv_flux_divergence(ice, u, v, panel, dt=dt)
    np.testing.assert_allclose(float(jnp.sum(panel.area * new)),
                               float(jnp.sum(panel.area * ice)), rtol=1e-14)
