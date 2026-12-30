"""One long semi-Lagrangian step on a Gaussian grid (semi_lagrangian_gaussian.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.dynamics.gcm.semi_lagrangian_gaussian import (
    _row,
    _rows_lat,
    _sample,
    _spline,
    carried,
    departure_points,
    forces,
    level_shift,
    semi_lagrangian_step,
    vertical_motion,
)
from legoesm.grids.gaussian import (
    create_gaussian_grid,
    sh_synthesis_3d,
    uv_from_vordiv_3d,
    vordiv_from_uv_3d,
)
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


def _step(grid, start, end, force_degree=42):
    dtype, n = start["u"].dtype, start["u"].shape[-1]
    return semi_lagrangian_step(grid, _levels(n, dtype), start, end, DT,
                                jnp.zeros((grid.n_lat, grid.n_lon), dtype), force_degree)


def _steady(grid, n, dtype=jnp.float64, speed=30.0):
    """Solid-body rotation of an isothermal atmosphere over a flat surface: an exact
    steady solution.  Humidity depends on latitude and level only."""
    t0, s = 280.0, np.sin(np.asarray(grid.lat))[:, None]
    ps = 1e5 * np.exp(-(grid.radius * grid.omega * speed + speed**2 / 2.0) * s**2
                      / (constants.R_d * t0)) * np.ones((1, grid.n_lon))
    full = lambda a: jnp.asarray(np.broadcast_to(a, (grid.n_lat, grid.n_lon, n)), dtype)  # noqa: E731
    u = speed * np.cos(np.asarray(grid.lat))[:, None, None]
    q = 1e-2 * np.exp(-3.0 * s[..., None] ** 2) * np.linspace(0.1, 1.0, n)
    return dict(ps=jnp.asarray(ps, dtype), u=full(u), v=full(0.0), t=full(t0), q=full(q))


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


@pytest.mark.parametrize("n_max", [10, 42, 255])
def test_the_row_of_a_latitude(n_max):
    """As a search through all rows finds it, from pole to pole and on the rows themselves."""
    lat = jnp.asarray(create_gaussian_grid(n_max).lat)
    angle = jnp.concatenate([jnp.linspace(-jnp.pi / 2, jnp.pi / 2, 5001), lat])
    row, part = _row(angle, lat)
    rows = _rows_lat(lat)
    np.testing.assert_allclose(row + part, jnp.interp(angle, rows, jnp.arange(rows.size)),
                               rtol=0, atol=1e-10)
    assert part.min() >= 0.0 and part.max() < 1.0


def test_the_spline_passes_through_the_fields():
    grid, rng = create_gaussian_grid(21), np.random.default_rng(0)
    f = jnp.asarray(rng.normal(size=(grid.n_lat, grid.n_lon, 2, 3)))
    c, lat, lon = _spline(f), np.asarray(grid.lat)[:, None, None], np.asarray(grid.lon)[:, None]
    points = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                                          np.sin(lat)), axis=-1)
    points = jnp.asarray(np.broadcast_to(points, (*f.shape[:3], 3)))
    np.testing.assert_allclose(_sample(c, jnp.asarray(grid.lat), points, cubic=True), f, atol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_a_steady_flow_stays(dtype):
    grid = create_gaussian_grid(42, run_dtype=dtype)
    s = _steady(grid, 8, dtype)
    out = _step(grid, s, s)
    for k in ("u", "v"):
        assert out[k].dtype == dtype
        assert float(jnp.abs(out[k] - s[k]).max()) < 0.1, k      # of 30 m/s
    assert float(jnp.abs(out["q"] - s["q"]).max()) < 1e-5        # of 1e-2
    assert float(jnp.abs(out["t"] - s["t"]).max()) < 0.01


def test_the_pressure_force_asks_for_full_precision_products(monkeypatch):
    """In single precision a GPU keeps 10 bits of a matrix product unless asked not to:
    on an A100 the wind after the step was then wrong by more than its change."""
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")                   # the transforms' path on a GPU
    grid = create_gaussian_grid(10, run_dtype=jnp.float32)
    s, levels = _steady(grid, 4, jnp.float32), _levels(4, jnp.float32)
    with jax.default_matmul_precision("tensorfloat32"):          # what configure_backend selects
        text = jax.jit(lambda a: semi_lagrangian_step(grid, levels, a, a, DT, 0.0 * a["ps"], 10)
                       ).lower(s).as_text()
    assert text.count("dot_general") == text.count("precision = [HIGHEST, HIGHEST]") > 0


def test_without_the_forces_the_steady_flow_turns():
    """The test above can fail: the Coriolis term alone turns the wind by 30 m/s."""
    grid = create_gaussian_grid(42)
    s = _steady(grid, 8)
    flat = {**s, "ps": jnp.full_like(s["ps"], 1e5)}               # no pressure gradient
    out = _step(grid, flat, flat)
    assert float(jnp.abs(out["v"]).max()) > 5.0


def test_the_forces_balance_a_steady_flow():
    """What pressure and Coriolis leave over keeps the air on its circle of latitude."""
    grid = create_gaussian_grid(42)
    state = _steady(grid, 4)
    east, north = forces(grid, _levels(4), state, DT, jnp.zeros((grid.n_lat, grid.n_lon)))
    lat = np.asarray(grid.lat)[:, None, None]
    want = DT * 30.0**2 * np.cos(lat) * np.sin(lat) / grid.radius
    np.testing.assert_allclose(north, np.broadcast_to(want, north.shape), atol=1e-4 * want.max())
    assert np.abs(np.asarray(east)).max() < 1e-4 * want.max()


def test_forces_act_at_large_scales_only():
    """A temperature wave of degree 30 in the forecast pushes the wind only if asked to."""
    grid = create_gaussian_grid(42)
    s = _steady(grid, 8)
    wave = jnp.cos(grid.lat)[:, None] ** 30 * jnp.cos(30.0 * grid.lon)[None, :]
    wavy = {**s, "t": s["t"] + 2.0 * wave[..., None]}
    change = [float(jnp.abs(_step(grid, s, wavy, n)["u"] - _step(grid, s, s, n)["u"]).max())
              for n in (20, 42)]
    assert change[0] < 1e-3 and change[1] > 0.5, change


def test_air_comes_from_the_level_of_its_potential_temperature():
    """Sinking by 1.5 levels: the humidity of 1.5 levels further up arrives."""
    grid, n = create_gaussian_grid(10), 20
    k = np.arange(n)
    ps = jnp.full((grid.n_lat, grid.n_lon), 1e5)
    exner = np.asarray((pressure_from_hybrid(_levels(n), ps) / constants.p_ref)[0, 0]
                       ** (constants.R_d / constants.c_pd))
    full = lambda a: jnp.asarray(np.broadcast_to(a, (grid.n_lat, grid.n_lon, n)))  # noqa: E731
    theta = lambda j: 500.0 - 10.0 * j                                             # noqa: E731
    start = dict(ps=ps, u=full(0.0), v=full(0.0), t=full(theta(k) * exner), q=full(1e-3 * k))
    end = {**start, "t": full(theta(k - 1.5) * exner)}
    out = _step(grid, start, end)
    np.testing.assert_allclose(np.asarray(out["q"])[:, :, 2:], np.broadcast_to(
        1e-3 * (k - 1.5), out["q"].shape)[:, :, 2:], rtol=1e-9)
    np.testing.assert_allclose(np.asarray(level_shift(full(theta(k)), end["t"] / exner))[0, 0, 2:],
                               -1.5, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(out["t"]), np.asarray(start["t"]), rtol=1e-12)


def test_the_level_of_origin_in_unstable_and_well_mixed_air():
    k = jnp.arange(12.0)
    np.testing.assert_allclose(level_shift(300.0 + k, 301.0 + k)[:-1], 1.0, rtol=1e-9)    # warmer below
    np.testing.assert_array_equal(level_shift(0.0 * k + 300.0, 0.0 * k + 301.0), 0.0)


def test_the_level_of_origin_has_the_derivative_of_the_solution():
    """One over the slope where it is found and at least 0.15 K per level, and bounded
    beside well-mixed air."""
    found = lambda a, b: level_shift(a, b)[1:-1]                            # noqa: E731
    rate = lambda theta, by: jax.jvp(lambda b: found(theta, b), (theta + by,),  # noqa: E731
                                     (jnp.ones_like(theta),))[1]
    theta = 500.0 - 10.0 * jnp.arange(12.0)
    np.testing.assert_allclose(rate(theta, 3.0), -0.1, rtol=1e-9)
    check_grads(found, (theta, theta + 3.0), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-6)
    mixed = jnp.array([330.0, 320.0, 310.0, 301.0, 300.0, 300.0, 300.0, 300.4])
    assert float(jnp.abs(rate(mixed, 0.3)).max()) < 1.0 / 0.15 + 1e-6


def test_vertical_motion_follows_from_the_wind():
    """Air gathers below and leaves above one half of the globe: it rises and cools there.
    The mass flux is compared with the divergence of the layers' mass transport."""
    grid, n = create_gaussian_grid(42), 6
    levels, one = _levels(n), jnp.ones((grid.n_lat, grid.n_lon))
    at = int(np.flatnonzero((np.asarray(grid.ls) == 1) & (np.asarray(grid.ms) == 0))[0])
    hat = jnp.zeros((grid.ls.size, n), complex).at[at].set(-1e-4 * np.linspace(1.0, -1.0, n))
    u, v = (a / grid.cos_lat[:, None, None] for a in uv_from_vordiv_3d(grid, 0.0 * hat, hat))
    ps = 1e5 * (1.0 + 0.02 * grid.cos_lat[:, None] * jnp.cos(jnp.asarray(grid.lon))[None])
    exner = (pressure_from_hybrid(levels, ps) / constants.p_ref) ** (constants.R_d / constants.c_pd)
    theta = one[..., None] * jnp.linspace(400.0, 290.0, n)
    q = one[..., None] * jnp.linspace(0.0, 1e-2, n)
    got = vertical_motion(grid, levels, dict(ps=ps, u=u, v=v, t=theta * exner, q=q), DT)
    warmer, gathered = got["t"], got["ps"]

    edges = np.asarray(pressure_from_hybrid(levels, ps, full=False))
    dp = np.diff(edges, axis=-1)
    parts = vordiv_from_uv_3d(grid, jnp.cumsum(u * dp, -1), jnp.cumsum(v * dp, -1))
    out = np.asarray(sh_synthesis_3d(grid, parts[1]))
    np.testing.assert_allclose(gathered, -DT * out[..., -1], atol=1e-6 * DT * np.abs(out).max())
    share = np.asarray(levels.B_half)
    down = share * out[..., -1:] - np.concatenate([0.0 * out[..., :1], out], -1)
    assert np.abs(down[..., [0, -1]]).max() < 1e-9 * np.abs(down).max()
    came = np.arange(n) - DT * (down[..., :-1] + down[..., 1:]) / (2.0 * dp)     # its level
    assert 0.3 < np.abs(came - np.arange(n)).max() < 4.0
    for k, f, by in (("t", theta, exner), ("q", q, 1.0), ("u", u, 1.0), ("v", v, 1.0)):
        for i, j in ((5, 3), (30, 60), (50, 100)):
            now = np.asarray(f)[i, j]
            want = (np.interp(came[i, j], np.arange(n), now) - now) * np.broadcast_to(by, f.shape)[i, j]
            np.testing.assert_allclose(got[k][i, j], want, atol=1e-6 * np.abs(want).max())
    fast = vertical_motion(grid, levels, dict(ps=ps, u=1e3 * u, v=1e3 * v, t=theta * exner, q=q), DT)
    assert np.abs(np.asarray(fast["t"] / exner)).max() <= float(theta.max() - theta.min())
    rises = down[..., n // 2] < 0.0
    assert rises.any() and (~rises).any()
    assert (np.asarray(warmer)[rises].sum(-1) < 0.0).all()
    assert (np.asarray(warmer)[~rises].sum(-1) > 0.0).all()


def test_gradients():
    grid, n = create_gaussian_grid(10), 6
    s = _steady(grid, n)
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    wave = jnp.asarray(np.cos(lat) ** 2 * np.cos(2.0 * lon))
    s["t"] = s["t"] + jnp.linspace(8.0, 0.0, n) + wave[..., None]
    s["v"] = s["v"] + 5.0 * wave[..., None]
    key = np.random.default_rng(0)
    pick = {k: jnp.asarray(key.standard_normal((grid.n_lat, grid.n_lon, n))) / w
            for k, w in (("u", 10.0), ("v", 10.0), ("q", 1e-2), ("t", 100.0))}

    def f(a, b):
        state = lambda c: {**s, "t": s["t"] + c * wave[..., None], "u": s["u"] + 3.0 * c,  # noqa: E731
                           "ps": s["ps"] * (1.0 + 1e-3 * c * wave)}
        out = _step(grid, state(a), state(b))
        return sum((out[k] * pick[k]).sum() for k in pick)

    # air that comes from a pole or from right beside it
    rows = jnp.asarray(key.standard_normal((grid.n_lat + 4, grid.n_lon, 1, 1)))
    for r in ([0.0, 0.0, 1.0], [1e-7, -1e-7, -1.0]):
        slope = jax.grad(lambda r: _sample(rows, grid.lat, r[None, None, None], cubic=True).sum())(
            jnp.array(r))
        assert float(jnp.abs(slope).max()) < 1.0
    check_grads(f, (0.1, 0.2), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3)
