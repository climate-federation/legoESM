"""The force of the ice stress and the ice cover: momentum is handed over, not made (#3223).

The solvers work per ice-covered area. Their stress force was div(S), which gives
two neighbours of different cover different shares of the same pull: with observed
cover 1 to 2 % of the summed force had no counterpart. It is now div(A S) / A_u, with
A_u the cover averaged to the velocity point; mass, wind stress and ocean drag of a cell
count over the same A_u.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.coupler.config import TileConfig
from legoesm.coupler.ocean_forcing import blend_ice_ocean_forcing
from legoesm.coupler.tile_fractions import blend_tiles, compute_tile_fractions
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.horizontal_kinematics import ice_stencil, mean_over_corners, strain_rates
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ice import dynamics, sea_ice
from legoesm.ice.config import RidgingConfig, SeaIceConfig, SnowConfig
from legoesm.ice.constants_config import NEMO_SI3_CONSTANTS_CONFIG
from legoesm.ice.dynamics import (
    evp_solver,
    ice_stress_force,
    ice_velocity_cover,
    mevp_solver,
    stress_divergence,
)
from legoesm.ice.sea_ice import step_sea_ice
from legoesm.ice.state import init_dynamic_ice_state
from legoesm.ocean.state import OceanSurfaceForcing

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _world(kind, fine=0):
    """Grid, cell area, position and the two wind directions of every cell."""
    if kind == "MPAS":
        g = create_voronoi_mesh(2 + fine)
        lat, lon, a, area = g.latCell, g.lonCell, 0.0 * g.latCell, g.areaCell
    elif kind == "cube":
        g = create_cubed_sphere(8, gnomonic="ed")
        lat, lon, a, area = g.lat, g.lon, g.angle, g.area
    else:
        g = create_latlon_grid(18 + 12 * fine, 36 + 24 * fine)
        lat, lon = np.meshgrid(g.lat, g.lon, indexing="ij")
        a, area = 0.0 * lat, g.area
    lat, lon, a, area = (np.asarray(v, np.float64) for v in (lat, lon, a, area))
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    c, s = np.cos(a)[..., None], np.sin(a)[..., None]
    return g, area, r, c * e + s * np.cross(r, e), -s * e + c * np.cross(r, e)


def _torque(world, weight, a, b):
    """Torque of every cell: weight * area * r x (a, b)."""
    _, area, r, x, y = world
    vector = np.asarray(a)[..., None] * x + np.asarray(b)[..., None] * y
    return (weight * area)[..., None] * np.cross(r, vector)


def _air(shape, wind, warm=0.0):
    """Calm winter weather, `warm` kelvin above it, without sun, rain and snow."""
    full = lambda v: jnp.full(shape, v)  # noqa: E731
    return AtmToSurface(
        sw_down=full(0.0), lw_down=full(180.0), precip_total=full(0.0), precip_snow=full(0.0),
        T_lowest=full(243.0 + warm), q_lowest=full(2e-4), u_lowest=wind[0], v_lowest=wind[1],
        p_lowest=full(9.9e4), p_surface=full(1e5), rho_lowest=full(1.4), cos_zenith=full(0.0),
        co2_ppmv=full(400.0), has_radiation=full(1.0), has_precipitation=full(1.0))


def _ice(cover, h, n):
    """State with n categories, each with 1/n of the cover."""
    parts = (lambda q: q) if n == 1 else (lambda q: np.stack([q] * n, -1))
    s = init_dynamic_ice_state(parts(cover).shape, n_categories=n)
    return s._replace(h_ice=s.h_ice.replace(data=jnp.asarray(parts(h * (cover > 0)))),
                      concentration=s.concentration.replace(data=jnp.asarray(parts(cover / n))))


def _patchy(shape, rng):
    """Cover 0.2 to 0.9, a quarter of the cells without ice."""
    return np.where(rng.random(shape) > 0.25, 0.2 + 0.7 * rng.random(shape), 0.0)


# mEVP damps the change of one subcycle by 1 / (beta + 1): the coast's share too.
@pytest.mark.parametrize("kind", ["cube", "MPAS"])
@pytest.mark.parametrize("solver, share, options", [
    (evp_solver, 1.0, {}), (mevp_solver, 0.5, {"beta_mevp": 1.0, "alpha_mevp": 5.0})])
def test_ice_and_coast_keep_the_angular_momentum(kind, solver, share, options, monkeypatch):
    """No wind, no water drag, no rotation of the Earth. What the ice gains, the cells
    without ice (coast, open water) lose:
    change of sum(area rho h A_u r x u) + torque on them = 0."""
    world = _world(kind)
    g, area = world[:2]
    rng = np.random.default_rng(2)
    cover = _patchy(area.shape, rng)
    ice, h, rho, dt = cover > 0, 1.0 + rng.random(area.shape), 900.0, 300.0
    mass = rho * h * np.asarray(ice_velocity_cover(jnp.asarray(cover), g))
    size = np.reshape([0.1, 0.1, 1e4, 1e4, 1e4], (5, *(1 for _ in area.shape)))
    state = [jnp.asarray(q) for q in rng.normal(size=(5, *area.shape)) * ice * size]
    none = jnp.zeros(area.shape)
    monkeypatch.setattr(dynamics, "_grid_coriolis", lambda grid: none)

    def total(weight, *vector):
        return _torque(world, weight, *vector).reshape(-1, 3).sum(0)

    @jax.jit
    def subcycle(state):       # one at a time: its stress is the one returned
        state = solver(*state, jnp.asarray(h), jnp.asarray(cover), none, none, none, none,
                       g, dt, 1, rho_ice=rho, C_ai=0.0, C_oi=0.0, **options)
        return state, ice_stress_force(*state[2:], jnp.asarray(cover), g)

    start, coast, moved = total(mass, *state[:2]), 0.0, 0.0
    for _ in range(4):
        old = state[:2]
        state, force = subcycle(tuple(state))
        coast = coast + share * dt * total(~ice, *force)
        moved += np.abs(_torque(world, mass, *(a - b for a, b in zip(state, old)))).sum()
    gained = total(mass, *state[:2]) - start
    assert np.linalg.norm(gained + coast) < 1e-12 * moved
    assert np.linalg.norm(coast) > 1e-3 * moved and np.linalg.norm(gained) > 1e-3 * moved


@pytest.mark.parametrize("kind", ["cube", "MPAS"])
@pytest.mark.parametrize("options", [
    {"dynamics": "evp"}, {"dynamics": "mevp", "snow": SnowConfig(enabled=True)},
    {"dynamics": "mevp", "n_categories": 5, "bulk_scheme": "coare3"}])
def test_what_the_wind_gives_the_ice_reaches_ocean_and_coast(kind, options):
    """Full ice step under a steady wind, repeated from the same ice until the ice no
    longer accelerates. Budget of the ice on the whole sphere:
    torque of the wind + of the Earth's rotation = torque the ocean receives + torque
    on the cells without ice, though the ice cover grows by freezing in the same step.
    The atmosphere loses the torque of the wind: the same stress acts on both (#3333)."""
    world = _world(kind)
    g, area, r = world[:3]
    rng = np.random.default_rng(6)
    cover, h = _patchy(area.shape, rng), 1.0 + rng.random(area.shape)
    ice = cover > 0
    # Almost linear viscous ice, as strong as the water drag; relaxation that converges.
    cfg = SeaIceConfig(P_star=2e7, Delta_min=1e-6, alpha_mevp=40.0, beta_mevp=40.0,
                       N_mevp=600, **options)
    full = lambda v: jnp.full(area.shape, v)  # noqa: E731
    wind = jnp.asarray(8.0 * rng.normal(size=(2, *area.shape)))
    water = jnp.asarray(0.05 * rng.normal(size=(2, *area.shape)))
    air, n = _air(area.shape, wind), cfg.n_categories
    start = _ice(cover, h, n)

    @jax.jit
    def step(moving):
        s = start._replace(**moving)
        s, response = step_sea_ice(s, air, full(cfg.T_freeze_ocean), *water, cfg, 1.0,
                                   3600.0, grid=g)
        return {k: getattr(s, k) for k in moving}, s.concentration.data, response

    names = ("u_ice", "v_ice", "sigma_11", "sigma_22", "sigma_12")
    moving = {k: getattr(start, k) for k in names}
    for _ in range(200):
        moving, later, response = step(moving)
    later = np.asarray(later if n == 1 else jnp.sum(later, -1))
    assert np.max(np.abs(later - cover)) > 0.01
    u, v, *stress = (moving[k].data for k in names)
    a_u = np.asarray(ice_velocity_cover(jnp.asarray(cover), g))
    given = _torque(world, a_u, -response.tau_x, -response.tau_y)
    f = np.asarray(dynamics._grid_coriolis(g))
    turned = _torque(world, a_u * cfg.rho_ice * h * f, v, -u)
    coast = _torque(world, ~ice, *ice_stress_force(*stress, jnp.asarray(cover), g))

    tiles = compute_tile_fractions(
        TileConfig(f_land=full(0.0), f_lake=full(0.0)), jnp.asarray(later))
    none = jax.tree.map(jnp.zeros_like, response)
    coupled = blend_tiles(none, response, none, none, tiles)
    _, forced = blend_ice_ocean_forcing(
        open_sf=OceanSurfaceForcing(sw_down=None, q_net=None, tau_x=None, tau_y=None),
        open_fw=None, ice_resp=response, ice_concentration=jnp.asarray(later))
    size = np.abs(given).sum()
    assert np.abs(given + _torque(world, 1.0, coupled.tau_x, coupled.tau_y)).sum() < 1e-13 * size
    for ocean in ((coupled.ocean_stress_x, coupled.ocean_stress_y), (-forced.tau_x, -forced.tau_y)):
        lost = given + turned - _torque(world, 1.0, *ocean) - coast
        assert np.linalg.norm(lost.reshape(-1, 3).sum(0)) < 1e-12 * size
    assert np.linalg.norm(coast.reshape(-1, 3).sum(0)) > 1e-3 * size


@pytest.mark.parametrize("scheme", ["evp", "free_drift"])
def test_stresses_of_ice_in_categories(scheme):
    """Per ice area the wind stress is the bulk formula's and the water drag that of the ice
    velocity, whatever becomes of the ice in the step: also where it ridges, melts away or
    freezes in open water."""
    g, area = _world("cube")[:2]
    rng = np.random.default_rng(9)
    wind = 20.0 * rng.normal(size=(2, *area.shape))
    cover = np.where(rng.random(area.shape) > 0.25, 0.9, 0.0)
    h = np.where(rng.random(area.shape) > 0.3, 1.0, 0.002)
    cfg = SeaIceConfig(dynamics=scheme, n_categories=5, snow=SnowConfig(enabled=True),
                       ridging=RidgingConfig(enabled=scheme == "evp"), itd_remap="lipscomb2001")
    air, still = _air(area.shape, jnp.asarray(wind), warm=30.0), jnp.zeros(area.shape)
    s, response = step_sea_ice(
        _ice(cover, h, 5), air, still + 280.0, still, still, cfg, 1.0, 3600.0, grid=g)
    later = np.sum(s.concentration.data, -1)
    left = later > 0
    assert np.any((cover > 0) & ~left)
    if scheme == "evp":
        assert np.any(left & (later < 0.8))
        np.testing.assert_allclose(
            response.stress_cover, ice_velocity_cover(jnp.asarray(cover), g), rtol=1e-14)
    else:
        assert response.stress_cover is None
    speed = np.sqrt(wind[0] ** 2 + wind[1] ** 2 + 1.0)         # with the least speed, 1 m/s
    for tau, w in zip((response.tau_x, response.tau_y), wind):
        np.testing.assert_allclose(
            tau, -np.asarray(air.rho_lowest) * cfg.Cd_ice * speed * w, rtol=1e-12)
    on_ice = dynamics.ocean_ice_stress(
        s.u_ice.data, s.v_ice.data, still, still, cfg.rho_ocean_ref, cfg.drag_ocean)
    for on_ocean, drag in zip((response.ocean_stress_x, response.ocean_stress_y), on_ice):
        np.testing.assert_allclose(on_ocean, -drag, rtol=1e-12)
        assert np.all(np.asarray(on_ocean)[cover > 0] != 0.0)


@pytest.mark.parametrize("options", [
    {}, {"bulk_scheme": "coare3"}, {"dynamics": "free_drift"},
    {"dynamics": "free_drift", "snow": SnowConfig(enabled=True), "bulk_scheme": "large_yeager"},
    {"dynamics": "free_drift", "n_categories": 5},
    {"dynamics": "free_drift", "n_categories": 5, "snow": SnowConfig(enabled=True),
     "itd_remap": "lipscomb2001", "bulk_scheme": "coare3"}],
    ids=["slab", "slab, coare3", "drift", "drift, snow", "drift, 5", "drift, 5, snow"])
def test_ice_without_rheology_hands_the_wind_stress_to_the_ocean(options):
    """In every cell the air loses what the ocean under the ice receives (#3339): over a
    moving ocean, beside land, while ice freezes and melts; in the coupled and in the
    forced blend."""
    shape, rng = (6, 4, 4), np.random.default_rng(12)
    cfg = SeaIceConfig(**options)
    wind = jnp.asarray(8.0 * rng.normal(size=(2, *shape)))
    water = jnp.asarray(0.1 * rng.normal(size=(2, *shape)))
    cover, land = _patchy(shape, rng), 0.4 * rng.random(shape)
    sst = jnp.asarray(cfg.T_freeze_ocean + 3.0 * (rng.random(shape) > 0.5))
    s, response = step_sea_ice(_ice(cover, 1.0, cfg.n_categories), _air(shape, wind), sst,
                               *water, cfg, 1.0, 3600.0)
    later = s.concentration.data
    later = later if cfg.n_categories == 1 else jnp.sum(later, -1)
    assert np.any(np.asarray(later) > cover) and np.any(np.asarray(later) < cover)
    none = jax.tree.map(jnp.zeros_like, response)
    tiles = compute_tile_fractions(
        TileConfig(f_land=jnp.asarray(land), f_lake=jnp.zeros(shape)), later)
    coupled = blend_tiles(none, response, none, none, tiles)
    _, forced = blend_ice_ocean_forcing(
        open_sf=OceanSurfaceForcing(sw_down=None, q_net=None, tau_x=None, tau_y=None),
        open_fw=None, ice_resp=response, ice_concentration=later)
    size = np.hypot(coupled.tau_x, coupled.tau_y)
    assert np.max(size) > 0.1
    for air_loses, ocean_gets, in_ocean, tau in (
            (coupled.tau_x, coupled.ocean_stress_x, forced.tau_x, response.tau_x),
            (coupled.tau_y, coupled.ocean_stress_y, forced.tau_y, response.tau_y)):
        assert np.max(np.abs(air_loses + ocean_gets) / np.maximum(size, 1e-3)) < 1e-12
        np.testing.assert_allclose(in_ocean, later * tau, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("dtype, tol", [(jnp.float32, 2e-6), (jnp.float64, 1e-13)])
def test_free_drift_inverts_the_water_drag(dtype, tol):
    """The water drag at the drift is the wind stress, from calm to storm, with a finite
    derivative at zero stress."""
    cfg = SeaIceConfig()

    def drift(tau):
        return dynamics.free_drift_velocity(
            0.0, 0.0, None, None, drag_ocean=cfg.drag_ocean, rho_ocean=cfg.rho_ocean_ref,
            air_stress=(tau, -0.5 * tau))

    tau = jnp.asarray([0.0, 1e-20, 1e-9, 1e-4, 0.1, 3.0], dtype)
    drag_x, drag_y = dynamics.ocean_ice_stress(
        *drift(tau), jnp.zeros((), dtype), jnp.zeros((), dtype), cfg.rho_ocean_ref, cfg.drag_ocean)
    assert drag_x.dtype == dtype
    np.testing.assert_allclose(-drag_x, tau, rtol=tol)
    np.testing.assert_allclose(drag_y, 0.5 * tau, rtol=tol)
    slope = jax.vmap(jax.grad(lambda t: drift(t)[0]))(tau)
    assert np.all(np.isfinite(slope)) and np.all(np.asarray(slope) > 0.0)


@pytest.mark.parametrize("snow", [False, True])
def test_wind_stress_is_the_mean_over_the_categories(snow):
    """With a drag that depends on the temperature of the ice, cold and warm ice of one
    cell share the stress in the ratio of their cover."""
    g, area = _world("cube")[:2]
    rng = np.random.default_rng(3)
    air = _air(area.shape, jnp.asarray(8.0 * rng.normal(size=(2, *area.shape))))
    still, share = jnp.zeros(area.shape), np.array([0.6, 0.2])

    def stress(cover, warmth):
        n = len(cover)
        cfg = SeaIceConfig(dynamics="evp", n_categories=n, bulk_scheme="coare3",
                           snow=SnowConfig(enabled=snow), N_evp=2,
                           **({"itd_remap": "lipscomb2001"} if snow else {}))
        s = _ice(np.full(area.shape, sum(cover)), 1.0, n)
        put = lambda q, v: q.replace(data=jnp.asarray(  # noqa: E731
            np.broadcast_to(v if n > 1 else v[0], q.data.shape)))
        s = s._replace(concentration=put(s.concentration, cover), T_ice=put(s.T_ice, warmth))
        r = step_sea_ice(s, air, still + 271.0, still, still, cfg, 1.0, 3600.0, grid=g)[1]
        return np.stack([r.tau_x, r.tau_y])

    cold, warm = stress([0.8], [238.0]), stress([0.8], [270.0])
    assert np.max(np.abs(warm / cold - 1.0)) > 0.05
    np.testing.assert_allclose(stress(share, np.array([238.0, 270.0])),
                               0.75 * cold + 0.25 * warm, rtol=1e-12)


def test_wind_stress_gradient_of_a_sliver_of_ice_is_finite():
    """float32, two categories: no ice, a sliver, ice."""
    g = _world("cube")[0]
    shape, cfg = g.lat.shape, SeaIceConfig(dynamics="evp", n_categories=2)
    air = jax.tree.map(lambda q: q.astype(jnp.float32), _air(shape, jnp.full((2, *shape), 5.0)))
    warmth = jnp.full((*shape, 2), 255.0, dtype=jnp.float32)
    for cover in (0.0, 1e-25, 1e-12, 0.4):
        slope = jax.grad(lambda c: jnp.sum(sea_ice._wind_stress_on_ice(
            warmth, c, air, cfg, 1.0)[0]))(jnp.full((*shape, 2), cover, dtype=jnp.float32))
        assert slope.dtype == jnp.float32 and jnp.all(jnp.isfinite(slope)), cover


@pytest.mark.parametrize("scheme, motion", [
    *((s, "evp") for s in ("constant", "most", "coare3", "large_yeager", "nemo_si3_constant")),
    ("constant", "free_drift"), ("nemo_si3_constant", "free_drift")])
def test_drift_has_a_gradient_in_calm_air(scheme, motion):
    """Ice in a current without wind: the derivative with respect to the wind is finite."""
    g, area = _world("cube")[:2]
    c = constants.bulk_transfer_ice_orca1
    nemo = dict(Cd_ice=c, Ch_ice=c, Ce_ice=c, emissivity_ice=constants.emissivity_ice_nemo,
                ice_constants=NEMO_SI3_CONSTANTS_CONFIG)
    cfg = SeaIceConfig(dynamics=motion, bulk_scheme=scheme, N_evp=3, differentiable_dynamics=True,
                       **(nemo if scheme == "nemo_si3_constant" else {}))
    still, start = jnp.zeros(area.shape), _ice(np.full(area.shape, 0.8), 1.0, 1)

    def drift(wind):
        s = step_sea_ice(start, _air(area.shape, wind), still + 271.0, still + 0.1, still,
                         cfg, 1.0, 3600.0, grid=g)[0]
        return jnp.sum(s.u_ice.data)

    assert jnp.all(jnp.isfinite(jax.grad(drift)(jnp.zeros((2, *area.shape)))))


@pytest.mark.parametrize("solver", ["evp", "mevp"])
def test_the_ice_feels_the_drag_of_the_bulk_formula(solver):
    """Derivative of the drift with respect to the drag coefficient the atmosphere uses."""
    g, area = _world("cube")[:2]
    rng = np.random.default_rng(4)
    air = _air(area.shape, jnp.asarray(8.0 * rng.normal(size=(2, *area.shape))))
    still, start = jnp.zeros(area.shape), _ice(_patchy(area.shape, rng), 1.0, 1)

    def drift(drag):
        cfg = SeaIceConfig(dynamics=solver, Cd_ice=drag, differentiable_dynamics=True)
        s = step_sea_ice(start, air, still + 271.0, still, still, cfg, 1.0, 3600.0, grid=g)[0]
        return jnp.mean(s.u_ice.data ** 2 + s.v_ice.data ** 2)

    slope = jax.grad(drift)(1.5e-3)
    assert slope > 0.0
    np.testing.assert_allclose(
        slope, (drift(1.501e-3) - drift(1.499e-3)) / 2e-6, rtol=1e-4)


@pytest.mark.parametrize("kind", ["cube", "lat-lon", "MPAS"])
@pytest.mark.parametrize("solver", ["evp", "mevp"])
def test_thin_cover_beside_pack_ice_does_not_jump(kind, solver):
    """A third of the pack has just got ice (1.1 % cover). No cell may run faster than ice
    without internal stress in the strongest wind; with a cell's own cover instead of
    the mean the fastest runs 1.4 to 1.5 times that on all three grids."""
    g, area, r, x, y = _world(kind, fine=1)
    rng = np.random.default_rng(7)
    cover = np.where(rng.random(area.shape) < 0.3, 0.011, 0.99)
    cover = np.where(rng.random(area.shape) < 0.1, 0.0, cover)
    swirl = 12.0 * np.cross([0.3, -0.5, 0.8], r) * np.cos(3 * r[..., :1])
    wind = [jnp.asarray(np.sum(swirl * b, -1)) for b in (x, y)]
    none = jnp.zeros(area.shape)
    state, cfg = [none] * 5, SeaIceConfig()
    run = jax.jit(lambda s: getattr(dynamics, f"{solver}_solver")(
        *s, 2.0 * (cover > 0), jnp.asarray(cover), *wind, none, none, g, 3600.0))
    fastest = 0.0
    for _ in range(6):
        state = run(state)
        fastest = max(fastest, float(jnp.max(jnp.hypot(*state[:2]))))
    free = np.sqrt(cfg.rho_air_ref * cfg.drag_atm / (cfg.rho_ocean_ref * cfg.drag_ocean))
    assert fastest < 1.05 * free * float(jnp.max(jnp.hypot(*wind)))


@pytest.mark.parametrize("kind", ["cube", "lat-lon", "MPAS"])
def test_the_mean_over_the_corners(kind):
    g, area = _world(kind)[:2]
    rng = np.random.default_rng(8)
    np.testing.assert_allclose(mean_over_corners(jnp.ones(area.shape), g), 1.0, rtol=1e-14)
    q = rng.random(area.shape)
    mean = np.asarray(mean_over_corners(jnp.asarray(q), g))
    if kind != "MPAS":                             # away from the poles and panel edges
        w = np.array([0.25, 0.5, 0.25])
        want = sum(w[i] * w[j] * q[..., i:i - 2 or None, j:j - 2 or None]
                   for i in range(3) for j in range(3))
        # The cells of the cube are not quite square: weights within 0.012 at 8 x 8.
        np.testing.assert_allclose(mean[..., 1:-1, 1:-1], want, rtol=0,
                                   atol=0.02 if kind == "cube" else 1e-14)
    # The cover: only cells with ice count, between the least and the most of them.
    cover = _patchy(area.shape, rng)
    a_u = np.asarray(ice_velocity_cover(jnp.asarray(cover), g, ice_stencil(g)))
    assert np.all((a_u > 0) == (cover > 0))
    assert a_u[cover > 0].min() >= cover[cover > 0].min() and a_u.max() <= cover.max()
    assert np.max(np.abs(a_u - cover)) > 0.1


def test_work_of_the_ice_stress_is_the_loss():
    """sum(area A_u u.F) = -sum(loss area A S:eps), the energy lost in the ice."""
    for kind in ("cube", "MPAS"):
        g, area = _world(kind)[:2]
        rng = np.random.default_rng(3)
        cover = _patchy(area.shape, rng)
        u, v, *s = rng.normal(size=(5, *area.shape)) * (cover > 0)
        fx, fy = ice_stress_force(*map(jnp.asarray, s), jnp.asarray(cover), g)
        e = strain_rates(jnp.asarray(u), jnp.asarray(v), g)
        a_u = np.asarray(ice_velocity_cover(jnp.asarray(cover), g))
        work = np.sum(area * a_u * (u * np.asarray(fx) + v * np.asarray(fy)))
        loss = np.asarray(ice_stencil(g)[2]) * cover * (
            s[0] * np.asarray(e[0]) + s[1] * np.asarray(e[1]) + 2 * s[2] * np.asarray(e[2]))
        assert abs(work + loss.sum()) < 1e-12 * np.abs(loss).sum()


@pytest.mark.parametrize("kind", ["cube", "lat-lon", "MPAS"])
def test_uniform_cover_changes_nothing(kind):
    g, area = _world(kind)[:2]
    stress = [jnp.asarray(q) for q in np.random.default_rng(4).normal(size=(3, *area.shape))]
    for cover in (1.0, 0.4):
        got = ice_stress_force(*stress, jnp.full(area.shape, cover), g)
        for a, b in zip(got, stress_divergence(*stress, g)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * float(jnp.max(jnp.abs(b))))


@pytest.mark.parametrize("kind", ["cube", "lat-lon", "MPAS"])
def test_gradient_to_the_cover(kind):
    """Finite also in cells without ice, which are not divided by their cover."""
    g, area = _world(kind)[:2]
    rng = np.random.default_rng(5)
    stress = [jnp.asarray(q) for q in rng.normal(size=(3, *area.shape))]
    cover = jnp.asarray(np.where(rng.random(area.shape) > 0.3, 0.6 * rng.random(area.shape), 0.0))
    way = jnp.asarray(rng.random(area.shape)) * cover

    @jax.jit
    def f(c):
        return sum(jnp.sum((1e6 * q) ** 2) for q in ice_stress_force(*stress, c, g))

    slope = jax.grad(f)(cover)
    want = (f(cover + 1e-6 * way) - f(cover - 1e-6 * way)) / 2e-6
    assert np.all(np.isfinite(slope))
    assert abs(jnp.sum(slope * way) - want) < 1e-6 * abs(want)
