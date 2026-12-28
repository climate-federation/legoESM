"""The force of the ice stress and the ice cover: momentum is handed over, not made (#3223).

The solvers work per ice-covered area. Their stress force was div(S), which gives
two neighbours of different cover different shares of the same pull: with observed
cover 1 to 2 % of the summed force had no counterpart. It is now div(A S) / A.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.horizontal_kinematics import cubed_sphere_ice_stencil, strain_rates
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ice.dynamics import (
    evp_solver,
    ice_stress_force,
    mevp_solver,
    stress_divergence,
)

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _cube(n):
    """Grid without the Earth's rotation, cell area, position and wind directions."""
    g = create_cubed_sphere(n, gnomonic="ed")
    lat, lon, a = (np.asarray(v) for v in (g.lat, g.lon, g.angle))
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    c, s = np.cos(a)[..., None], np.sin(a)[..., None]
    return (g._replace(f=jnp.zeros(lat.shape)), np.asarray(g.area), r,
            c * e + s * np.cross(r, e), -s * e + c * np.cross(r, e))


# mEVP damps the change of one subcycle by 1 / (beta + 1): the coast's share too.
@pytest.mark.parametrize("solver, share, options", [
    (evp_solver, 1.0, {}), (mevp_solver, 0.5, {"beta_mevp": 1.0, "alpha_mevp": 5.0})])
def test_ice_and_coast_keep_the_angular_momentum(solver, share, options):
    """Cover 0.2 to 1, a quarter of the cells without ice; no wind, no water drag.
    What the ice gains, the cells without ice (coast, open water) lose:
    change of sum(area rho h A r x u) + torque on them = 0."""
    g, area, r, x, y = _cube(8)
    rng = np.random.default_rng(2)
    cover = np.where(rng.random(area.shape) > 0.25, 0.2 + 0.8 * rng.random(area.shape), 0.0)
    ice, h, rho, dt = cover > 0, 1.0 + rng.random(area.shape), 900.0, 300.0
    state = [jnp.asarray(q) for q in rng.normal(size=(5, *area.shape))
             * ice * np.reshape([0.1, 0.1, 1e4, 1e4, 1e4], (5, 1, 1, 1))]
    none = jnp.zeros(area.shape)

    def torque(weight, a, b):
        vector = np.asarray(a)[..., None] * x + np.asarray(b)[..., None] * y
        return (weight * area)[..., None] * np.cross(r, vector)

    start, coast, moved = torque(rho * h * cover, *state[:2]), 0.0, 0.0
    for _ in range(4):         # one subcycle at a time: its stress is the one returned
        old = state[:2]
        state = solver(*state, jnp.asarray(h), jnp.asarray(cover), none, none, none, none,
                       g, dt, 1, rho_ice=rho, C_ai=0.0, C_oi=0.0, **options)
        force = ice_stress_force(*state[2:], jnp.asarray(cover), g)
        coast = coast + share * dt * torque(~ice, *force).sum((0, 1, 2))
        moved = moved + np.abs(torque(rho * h * cover, *(a - b for a, b in zip(state, old)))).sum()
    gained = (torque(rho * h * cover, *state[:2]) - start).sum((0, 1, 2))
    assert np.linalg.norm(gained + coast) < 1e-12 * moved
    assert np.linalg.norm(coast) > 1e-3 * moved and np.linalg.norm(gained) > 1e-3 * moved


def test_work_of_the_ice_stress_is_the_loss():
    """Same cover: sum(area A u.F) = -sum(loss area A S:eps), the energy lost in the ice."""
    g, area, _, _, _ = _cube(8)
    rng = np.random.default_rng(3)
    cover = np.where(rng.random(area.shape) > 0.25, 0.2 + 0.8 * rng.random(area.shape), 0.0)
    u, v, *s = rng.normal(size=(5, *area.shape)) * (cover > 0)
    fx, fy = ice_stress_force(*map(jnp.asarray, s), jnp.asarray(cover), g)
    e = strain_rates(jnp.asarray(u), jnp.asarray(v), g)
    work = np.sum(area * cover * (u * np.asarray(fx) + v * np.asarray(fy)))
    loss = np.asarray(cubed_sphere_ice_stencil(g)[2]) * cover * (
        s[0] * np.asarray(e[0]) + s[1] * np.asarray(e[1]) + 2 * s[2] * np.asarray(e[2]))
    assert abs(work + loss.sum()) < 1e-12 * np.abs(loss).sum()


@pytest.mark.parametrize("grid", ["cube", "lat-lon", "MPAS"])
def test_uniform_cover_changes_nothing(grid):
    g = {"cube": lambda: create_cubed_sphere(6), "lat-lon": lambda: create_latlon_grid(12, 24),
         "MPAS": lambda: create_voronoi_mesh(subdivision_level=2, lloyd_iterations=5)}[grid]()
    shape = g.latCell.shape if grid == "MPAS" else g.f.shape
    stress = [jnp.asarray(q) for q in np.random.default_rng(4).normal(size=(3, *shape))]
    for cover in (1.0, 0.4):
        got = ice_stress_force(*stress, jnp.full(shape, cover), g)
        for a, b in zip(got, stress_divergence(*stress, g)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * float(jnp.max(jnp.abs(b))))


def test_gradient_to_the_cover():
    """Finite also in cells without ice, which are not divided by their cover."""
    g = create_cubed_sphere(4)
    rng = np.random.default_rng(5)
    stress = [jnp.asarray(q) for q in rng.normal(size=(3, *g.area.shape))]
    cover = jnp.asarray(np.where(rng.random(g.area.shape) > 0.3, 0.6, 0.0))

    def f(k):
        return sum(jnp.sum((1e6 * q) ** 2) for q in ice_stress_force(*stress, k * cover, g))

    slope = jax.grad(f)(1.2)
    want = (f(1.2 + 1e-5) - f(1.2 - 1e-5)) / 2e-5
    assert np.isfinite(slope) and abs(slope - want) < 1e-6 * abs(want)
