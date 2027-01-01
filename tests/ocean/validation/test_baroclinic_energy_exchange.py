"""Energy exchange of a 3 K wave in the ocean cores: 4 h of adjustment.

The gate's ocean probes start from horizontally uniform columns and bound the
energy drift of a small surface bump against the whole ocean's energy, which a
core that dissipated all of the wave would pass.  Here the density field drives
the flow and the budget is held against the energy EXCHANGED: what kinetic
plus potential energy lose must appear as heat (friction and the upwind part of
the vertical momentum transport warm the water), and heat and salt are exact.

Each core also runs over a floor between 1200 and 2800 m on the same 4000 m
coordinate.  Before 2026-12-27 the pressure force used the coordinate's layer
thickness (twice too large at 2000 m) and no slope term: a resting ocean over
that floor reached 0.05-0.07 m/s in 4 h, now 6e-4.

What is left is the numerical mixing of the limited tracer transport.  Before
2026-12-26 a start state deeper than its coordinate lost 20-35 % on every core
(the pressure force is integrated on the coordinate's layers), the cube's
transport did not conserve heat (3.5e-6 of the content in 20 steps), and
first-order upwind in its vertical created 13 %.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.budgets import compute_boussinesq_total_energy
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.vertical import (
    compute_centroid_depth,
    compute_layer_thickness,
    create_ocean_z_star,
)

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")

# background vertical diffusion (1e-4 m2/s by default) really lifts 41 J/m2: off
FIXERS_OFF = dict(K_v=0.0, use_conservation_fixer=False, fix_volume=False, fix_heat=False,
                  fix_salt=False)
N_STEPS, DT = 24, 600.0


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _cube(z, eos="linear"):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    g = create_cubed_sphere(12, gnomonic="ed")
    m = OceanModel(g, z, OceanConfig(eos=eos, **FIXERS_OFF))
    return m, rest_state_ocean(g, z), g, "cubed_sphere", g.lat, g.lon, g.area


def _latlon(z, eos="linear", **pressure):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    g = create_latlon_grid(n_lat=36, radius=constants.R_earth, omega=constants.Omega)
    m = LatLonCGridOceanModel(g, z, LatLonCGridOceanConfig.from_flat(
        eos=eos, fix_eta_drift=False, **pressure, **FIXERS_OFF))
    lat, lon = jnp.meshgrid(g.lat, g.lon, indexing="ij")
    return m, rest_state_latlon_cgrid_ocean(g, z), g, "latlon", lat, lon, g.area


def _mpas(z, eos="linear", **advection):
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from scripts.matrix.conservation_probes import probe_mesh
    g = probe_mesh(3)
    m = MPASOceanModel(g, z, MPASOceanConfig(
        eos=eos, **advection, **FIXERS_OFF))
    return m, rest_state_mpas_ocean(g, z), g, "mpas", g.latCell, g.lonCell, g.areaCell


def _mpas_tvd(z, **kw):
    return _mpas(z, **kw)                      # the default


def _mpas_upwind(z):
    return _mpas(z, tracer_advection="upwind")


def _latlon_trapezoid(z):
    return _latlon(z, pgf_quadrature="nemo_trapezoid")


def _over_floor(s, z, lat, lon):
    """Stratification that depends on depth alone, floor 1200-2800 m."""
    H = 2000.0 * (1.0 + 0.4 * jnp.sin(2.0 * lat) * jnp.cos(lon))
    T = 2.0 + 18.0 * jnp.exp(-compute_centroid_depth(0.0 * H, H, z) / 1000.0)
    return s._replace(H_bathy=s.H_bathy.replace(data=H), T=s.T.replace(data=T))


# Created (+) or lost energy over energy exchanged.  Every step returns as heat
# what it loses to the first-order time error of the exchange (1.6 % per 600 s
# of time step) and takes from it what the limiter's mixing lifts (1.1 %; 17 %
# with first-order upwind).  Left on lat-lon and MPAS: 3e-4 over a flat floor.
# Over the sloping one -0.0022 on 8 layers and -0.0005 on 16, with any
# tracer scheme and time step, as the square of the slope: the slope term of the
# pressure force that keeps water at rest.  On the cube -0.0018 and -0.0003 (floor):
# its pressure force and its transport pair only to that.
@pytest.mark.parametrize("core,limit,floor,n_layers", [
    (_cube, 3e-3, False, 8), (_latlon, 5e-4, False, 8), (_mpas_tvd, 5e-4, False, 8),
    (_mpas_upwind, 5e-4, False, 8), (_cube, 1e-3, True, 8), (_latlon, 1e-3, True, 16),
    (_mpas_tvd, 1e-3, True, 16)],
    ids=["cube", "latlon", "mpas-tvd", "mpas-upwind", "cube-floor", "latlon-floor",
         "mpas-tvd-floor"])
def test_energy_exchange_heat_and_salt(core, limit, floor, n_layers):
    z = create_ocean_z_star(n_layers, H_max=4000.0)
    model, s0, grid, kind, lat, lon, area = core(z)
    if floor:
        s0 = _over_floor(s0, z, lat, lon)
    wave_T = 3.0 * jnp.cos(3.0 * lat) * jnp.cos(2.0 * lon)
    wave_S = 0.6 * jnp.sin(2.0 * lon) * jnp.cos(lat)
    s0 = s0._replace(T=s0.T.replace(data=s0.T.data + wave_T[..., None]),
                     S=s0.S.replace(data=s0.S.data + wave_S[..., None]))
    c = model.config
    rho_0, eos = float(c.rho_0), make_eos_fn(c.eos, c.eos_linear)

    def content(s, q):
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
        return float(jnp.sum(q * h * (s.land_mask.data * area)[..., None]))

    def energy(s):
        return compute_boussinesq_total_energy(
            s, z, grid_type=kind, grid=grid, eos_fn=eos, rho_0=rho_0,
            g_val=float(c.g), min_water_column_m=1.0)
    s = s0
    for _ in range(N_STEPS):
        s = model.step(s, DT)
    e0, e1 = energy(s0), energy(s)
    exchanged = e0.PE_interior - e1.PE_interior
    heat = rho_0 * constants.c_sw * (content(s, s.T.data) - content(s0, s0.T.data))
    assert exchanged / float(jnp.sum(area)) > (1e3 if floor else 3e3)  # J/m2: it acts
    for q in (lambda x: x.S.data, lambda x: jnp.ones_like(x.S.data)):  # salt, volume
        assert abs(content(s, q(s)) / content(s0, q(s0)) - 1.0) < 1e-14
    print(f"{kind} floor={floor} heat/exchanged {heat / exchanged:.3e} "
          f"created/exchanged {(e1.total - e0.total + heat) / exchanged:.4f}")
    if kind == "cubed_sphere":      # default friction, 0.10-0.14 of the exchange
        assert 0.05 < heat / exchanged < 0.2
    assert abs(e1.total - e0.total + heat) < limit * exchanged


def _surface_front(z, lat, lon, floor):
    """Floor [m], T, S: a front whose contrast fades with depth (800 m)."""
    H = 2500.0 + 1200.0 * jnp.sin(3.0 * lon) * jnp.cos(lat) if floor else 0.0 * lat + 4000.0
    fade = jnp.exp(-compute_centroid_depth(0.0 * H, H, z) / 800.0)
    return (H, 2.0 + 22.0 * (jnp.cos(lat) ** 2)[..., None] * fade,
            35.0 + 0.5 * (jnp.cos(lat) * jnp.sin(4.0 * lon))[..., None] * fade)


@pytest.mark.parametrize("floor", [False, True], ids=["flat", "floor"])
@pytest.mark.parametrize("core", [_cube, _latlon, _mpas_tvd], ids=["cube", "latlon", "mpas"])
def test_energy_exchange_of_a_front_near_the_surface(core, floor):
    """Sea-water density and unequal layers: the depth-mean flow does work on the
    column's mean pressure (a wave as deep as the ocean, above, hides that), and
    the density must be that of the energy.  Measured 1.5e-3 to 1.9e-3 on every
    grid.  Until 2026-12-29: 4.0e-2 and 2.9e-2 (floor) created on lat-lon and MPAS;
    the cube lost 5e-3 and 1.1e-2, two errors of opposite sign."""
    z = create_ocean_z_star(10, H_max=4000.0)
    model, s, grid, kind, lat, lon, area = core(z, eos="wright")
    H, T, S = _surface_front(z, lat, lon, floor)
    s = s._replace(H_bathy=s.H_bathy.replace(data=H), T=s.T.replace(data=T), S=s.S.replace(data=S))
    c = model.config

    def energy(q):
        e = compute_boussinesq_total_energy(
            q, z, grid_type=kind, grid=grid, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=1.0)
        h = compute_layer_thickness(q.eta.data, q.H_bathy.data, z, min_water_column_m=1.0)
        heat = jnp.sum((jnp.sum(q.T.data * h, axis=-1) + q.heat_residual.data)
                       * q.land_mask.data * area)
        return np.array([e.PE_interior, e.total + float(c.rho_0) * constants.c_sw * heat])

    s = model.step(s, DT)
    before = energy(s)
    for _ in range(N_STEPS):
        s = model.step(s, DT)
    released, created = (energy(s) - before) / float(jnp.sum(area))
    print(f"{kind} floor={floor} released {-released:.0f} J/m2, created/released "
          f"{-created / released:.2e}")
    assert -released > 500.0
    assert abs(created) < 2.5e-3 * abs(released)


@pytest.mark.parametrize("core", [_cube, _latlon, _latlon_trapezoid, _mpas_tvd],
                         ids=["cube", "latlon", "latlon-trapezoid", "mpas"])
def test_pressure_force_on_shallow_columns(core):
    """Half the depth, half the force; density uniform in height, no force."""
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s0, _, _, lat, lon, _ = core(z)

    def speed(s):
        return float(jnp.max(jnp.abs(model.step(s, 60.0).u.data)))

    wave = s0._replace(T=s0.T.replace(
        data=s0.T.data + (3.0 * jnp.cos(3.0 * lat) * jnp.cos(2.0 * lon))[..., None]))
    half = wave._replace(H_bathy=wave.H_bathy.replace(data=0.5 * wave.H_bathy.data))
    full_speed = speed(wave)
    assert abs(speed(half) / full_speed - 0.5) < 1e-4                 # was 1.0
    assert speed(_over_floor(s0, z, lat, lon)) < 0.006 * full_speed   # was 0.25-0.32


def _rough(core, cut):
    """Core over a random floor (2000-4000 m), on z* or on cut cells."""
    from legoesm.ocean.bathymetry import snap_partial_cells
    from legoesm.ocean.vertical import create_partial_cell_coordinate
    z = create_ocean_z_star(8, H_max=4000.0)
    m, s, g, kind, lat, lon, area = core(z)
    H = 4000.0 * (1.0 - 0.5 * np.random.default_rng(0).random(lat.shape))
    H = jnp.asarray(np.asarray(snap_partial_cells(H.ravel(), z)).reshape(H.shape))
    if kind == "latlon":                                   # one depth per polar row
        H = H.at[0].set(H[0, 0]).at[-1].set(H[-1, 0])
    if cut:
        z = create_partial_cell_coordinate(z, H)
    m = type(m)(g, z, m.config)
    return m, s._replace(H_bathy=s.H_bathy.replace(data=H)), g, kind, lat, z


@pytest.mark.parametrize("cut", [False, True], ids=["zstar", "cut"])
@pytest.mark.parametrize("core", [_latlon, _mpas_tvd], ids=["latlon", "mpas"])
def test_pressure_work_equals_released_energy_over_a_rough_floor(core, cut, monkeypatch):
    """The part of dE/dt odd in the velocity (pressure work minus released
    potential energy) after 4 h of an 8 K front, over the release.  Measured
    0.0008 at most; the cell-integral pressure gave 0.004 (lat-lon z*), -0.006
    (lat-lon, cut) and the bare gradient 0.013 (MPAS, cut).  Energy counted with
    the cell thickness instead of the one that carries the flow read 0.18-0.31.
    Centred tracer fluxes: the limiter's mixing is not part of the exchange."""
    from legoesm.ocean.dynamics import ocean_model_mpas
    monkeypatch.setattr(ocean_model_mpas, "resolve_tvd_limiter",
                        lambda name: jnp.ones_like)
    m, s, g, kind, lat, z = _rough(core, cut)
    if kind == "latlon":
        m = type(m)(g, z, m.config._replace(tracer_advection="centered"))
    c = m.config
    depth = compute_centroid_depth(0.0 * lat, s.H_bathy.data, z)
    s = s._replace(T=s.T.replace(data=2.0 + 18.0 * jnp.exp(-depth / 1000.0)
                                 + 4.0 * jnp.tanh(jnp.degrees(lat) / 15.0)[..., None]))
    for _ in range(24):
        s = m.step(s, DT)

    def change(sign):
        x = s._replace(u=s.u.replace(data=sign * s.u.data))
        if kind == "latlon":
            x = x._replace(v=s.v.replace(data=sign * s.v.data))
        a, b = (compute_boussinesq_total_energy(
            y, z, grid_type=kind, grid=g, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=1.0)
            for y in (x, m.step(x, 1.0)))
        return np.array([b.total - a.total, a.PE_interior - b.PE_interior])
    created, released = change(1.0) - change(-1.0)
    assert released > 0.0
    assert abs(created) < 0.0015 * released


@pytest.mark.parametrize("cut", [False, True], ids=["zstar", "cut"])
@pytest.mark.parametrize("core", [_latlon, _mpas_tvd], ids=["latlon", "mpas"])
def test_no_force_at_rest_for_density_linear_in_depth(core, cut):
    """Round-off after one minute.  Cut cells had 7e-5 to 2e-4 m/s, z* 8e-7 from
    a density taken as uniform over the sloping top half layer."""
    m, s, _, _, lat, z = _rough(core, cut)
    depth = compute_centroid_depth(0.0 * lat, s.H_bathy.data, z)
    s = s._replace(T=s.T.replace(data=20.0 - depth / 250.0))
    assert float(jnp.max(jnp.abs(m.step(s, 60.0).u.data))) < 1e-10


def test_spectral_ocean_budgets():
    """Default model without friction's heat: heat and salt exact over a sloping floor (free-surface
    damping and hyperdiffusion leaked 0.3 W/m2 of heat).  Inviscid: pressure work
    equals the energy the tracer fluxes release, in the tendencies (2e-6) and
    over 24 steps (4e-5, falling 11 times at half the step), and density uniform
    in height drives no flow (was 0.76 of the release created, 0.30 of the
    wave's force at rest)."""
    from legoesm.grids.gaussian import (
        create_gaussian_grid, sh_analysis, sh_analysis_3d, sh_synthesis_3d,
        uv_from_vordiv_3d)
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    from legoesm.ocean.state import SpectralOceanConfig
    g = create_gaussian_grid(21)
    z = create_ocean_z_star(8, H_max=4000.0)
    c = SpectralOceanConfig(eos="linear", A_h=0.0, K_v=0.0, A_v=0.0,
                            hyperdiff_coeff=0.0, eta_hyperdiff_coeff=0.0)
    eos = make_eos_fn(c.eos, c.eos_linear)
    w = g.weights[:, None] / jnp.sum(g.weights) / g.n_lon
    H = 2000.0 * (1.0 + 0.4 * jnp.sin(2.0 * g.lat2d) * jnp.cos(g.lon2d))
    T = 2.0 + 18.0 * jnp.exp(-compute_centroid_depth(0.0 * H, H, z) / 1000.0)
    wave = (2.0 * jnp.cos(3.0 * g.lat2d) * jnp.cos(2.0 * g.lon2d))[..., None]
    rest = sp.rest_state_spectral_ocean(g, z, land_lat_threshold=90.0)
    rest = rest._replace(H_bathy_hat=rest.H_bathy_hat.replace(data=sh_analysis(g, H)))

    def start(T):
        return rest._replace(T_hat=rest.T_hat.replace(data=sh_analysis_3d(g, T)))

    def energy(s):
        eta, depth = (sh_synthesis_3d(g, q.data[:, None]).real[..., 0]
                      for q in (s.eta_hat, s.H_bathy_hat))
        h = compute_layer_thickness(eta, depth, z)
        u, v = (q.real / g.cos_lat[:, None, None]
                for q in uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data))
        rho = eos(sh_synthesis_3d(g, s.T_hat.data).real,
                  sh_synthesis_3d(g, s.S_hat.data).real, 0.0 * h) - c.rho_0
        height = eta[..., None] - (jnp.cumsum(h, -1) - 0.5 * h)
        return (c.rho_0 * jnp.sum(0.5 * w[..., None] * (u ** 2 + v ** 2) * h),
                0.5 * c.rho_0 * c.g * jnp.sum(w * eta ** 2),
                c.g * jnp.sum(w[..., None] * rho * h * height))

    def content(s):
        eta, depth = (sh_synthesis_3d(g, q.data[:, None]).real
                      for q in (s.eta_hat, s.H_bathy_hat))
        h = compute_layer_thickness(eta[..., 0], depth[..., 0], z) * w[..., None]
        return [float(jnp.sum(h * sh_synthesis_3d(g, q.data).real))
                for q in (s.T_hat, s.S_hat)]

    s = start(T + wave)
    s = s._replace(S_hat=s.S_hat.replace(
        data=s.S_hat.data - 0.1 * sh_analysis_3d(g, wave * jnp.ones(8))))
    before = content(s)
    model = sp.SpectralOceanModel(g, z, SpectralOceanConfig(
        eos="linear", frictional_heating=False))
    for _ in range(12):
        s = model.step(s, DT)
    assert max(abs(a / b - 1.0) for a, b in zip(content(s), before)) < 1e-12
    rate = jax.jvp(energy, (s,), (sp.spectral_ocean_tendencies(s, g, z, c),))[1]
    assert rate[2] < -0.02                                             # W/m2: it acts
    assert abs(sum(rate)) < 1e-5 * abs(rate[2])

    inviscid = sp.SpectralOceanModel(g, z, c)
    first = start(T + wave)
    last = jax.lax.fori_loop(0, N_STEPS, lambda _, x: inviscid.step(x, DT), first)
    e0, e1 = energy(first), energy(last)
    assert e0[2] - e1[2] > 300.0                                       # J/m2
    assert abs(sum(e1) - sum(e0)) < 1e-4 * (e0[2] - e1[2])

    def force(s):
        return float(jnp.max(jnp.abs(
            sp.spectral_ocean_tendencies(s, g, z, c).div_hat.data)))

    assert force(start(T)) < 0.01 * force(start(T + wave))


@pytest.mark.parametrize("floor", [False, True], ids=["flat", "floor"])
def test_spectral_ocean_exchange_with_sea_water(floor):
    """The rate of the energy in the tendencies, once the front has moved for 3 h:
    4.5e-4 of the release (floor 2.8e-4), the layers' share of a density curved in
    depth.  Density at the true pressure created 2.8e-3; a linear one closes to
    round-off."""
    from legoesm.grids.gaussian import (
        create_gaussian_grid, sh_analysis, sh_analysis_3d, sh_synthesis_3d, uv_from_vordiv_3d)
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    from legoesm.ocean.state import SpectralOceanConfig
    g, z = create_gaussian_grid(21), create_ocean_z_star(10, H_max=4000.0)
    c = SpectralOceanConfig(A_h=0.0, K_v=0.0, A_v=0.0, hyperdiff_coeff=0.0,
                            eta_hyperdiff_coeff=0.0)
    eos, w = make_eos_fn(c.eos, c.eos_linear), g.weights[:, None] / jnp.sum(g.weights) / g.n_lon
    nodes = list(zip(*np.polynomial.legendre.leggauss(4)))

    def energy(s):
        eta, depth = (sh_synthesis_3d(g, q.data[:, None]).real[..., 0]
                      for q in (s.eta_hat, s.H_bathy_hat))
        T, S = (sh_synthesis_3d(g, q.data).real for q in (s.T_hat, s.S_hat))
        u, v = (q.real / g.cos_lat[:, None, None]
                for q in uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data))
        h = compute_layer_thickness(eta, depth, z)
        potential = 0.0
        for x, a in nodes:             # over the layer, then from there to z = 0
            height = eta[..., None] - jnp.cumsum(h, -1) + 0.5 * h * (1.0 + x)
            potential += 0.5 * a * c.g * height * sum(0.5 * b * (
                eos(T, S, -0.5 * c.rho_0 * c.g * height * (1.0 - y)) - c.rho_0) for y, b in nodes)
        return (c.rho_0 * jnp.sum(0.5 * w[..., None] * (u ** 2 + v ** 2) * h),
                0.5 * c.rho_0 * c.g * jnp.sum(w * eta ** 2), jnp.sum(w[..., None] * potential * h))

    H, T, S = _surface_front(z, g.lat2d, g.lon2d, floor)
    s = sp.rest_state_spectral_ocean(g, z, land_lat_threshold=90.0)
    s = s._replace(H_bathy_hat=s.H_bathy_hat.replace(data=sh_analysis(g, H)),
                   T_hat=s.T_hat.replace(data=sh_analysis_3d(g, T)),
                   S_hat=s.S_hat.replace(data=sh_analysis_3d(g, S)))
    model = sp.SpectralOceanModel(g, z, c)
    s = jax.lax.fori_loop(0, 18, lambda _, x: model.step(x, DT), s)
    rate = jax.jvp(energy, (s,), (sp.spectral_ocean_tendencies(s, g, z, c),))[1]
    print("spectral", floor, [f"{float(r):.3e}" for r in rate], f"{sum(rate) / abs(rate[2]):.1e}")
    assert rate[2] < -0.1                                              # W/m2: it acts
    assert abs(sum(rate)) < 7e-4 * abs(rate[2])


@pytest.mark.parametrize("precision,limit", [("fp64", 4e-13), ("fp32", 4e-5)])
@pytest.mark.parametrize("core", [_latlon, _mpas_tvd], ids=["latlon", "mpas"])
def test_uniform_salt_stays_uniform_on_cut_cells(core, precision, limit):
    """Only if the volume change of every single cell is what its stored
    transport brings.  A rough surface (1 m) over a rough floor for an hour;
    measured 3.6e-14 psu in double, 1.1e-5 psu (3 units in the last place) in
    single precision."""
    set_policy(getattr(PrecisionPolicy, precision)())
    m, s, _, kind, lat, z = _rough(core, cut=True)
    dtype = jnp.dtype("float64" if precision == "fp64" else "float32")
    s = jax.tree.map(lambda x: x.astype(dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x, s)
    eta = jnp.asarray(np.random.default_rng(1).standard_normal(lat.shape), dtype)
    if kind == "latlon":                                   # one level per polar row
        eta = eta.at[0].set(eta[0, 0]).at[-1].set(eta[-1, 0])
    s = s._replace(eta=s.eta.replace(data=eta * s.land_mask.data),
                   T=s.T.replace(data=jnp.full_like(s.T.data, 10.0)),
                   S=s.S.replace(data=jnp.full_like(s.S.data, 35.0)))
    for _ in range(12):
        s = m.step(s, 300.0)
    wet = z.is_active * s.land_mask.data[..., None]
    assert float(jnp.max(jnp.abs(s.u.data))) > 0.05        # the water does move
    assert float(jnp.max(jnp.abs(s.S.data - 35.0) * wet)) < limit
