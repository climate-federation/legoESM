"""``conserve_momentum`` of the MPAS cores: the axial angular momentum changes
by the mountain torque alone, in the core's own kinetic energy metric."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe  # noqa: E402
from legoesm.core.conservation import (  # noqa: E402
    column_angular_momentum,
    planet_rotation,
    voronoi_mountain_push,
    voronoi_rotation_wind,
)
from legoesm.core.operators_voronoi import divergence_cell, kinetic_energy_cell_3d  # noqa: E402
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402
from legoesm.grids.voronoi import create_voronoi_mesh  # noqa: E402

DT = 300.0


@pytest.fixture(scope="module")
def mesh():
    return create_voronoi_mesh(3)


def _hill(mesh, height=2000.0):
    r2 = (jnp.sin(0.5 * (mesh.latCell - 0.6)) ** 2
          + jnp.cos(mesh.latCell) * np.cos(0.6) * jnp.sin(0.5 * (mesh.lonCell - 1.0)) ** 2)
    return height * jnp.exp(-r2 / 0.03)


def _planet(mesh):
    axis, omega = planet_rotation(mesh.lonEdge, mesh.latEdge, mesh.fEdge)
    return axis, omega * float(mesh.radius)


def _momentum(mass, u, mesh, planet, turn):
    m = mass * mesh.areaCell[:, None]
    return [float(column_angular_momentum(
        lambda x: jnp.sum(m * kinetic_energy_cell_3d(x, mesh), axis=1), *a).sum())
        for a in ((u, turn[:, None], planet[1]), (0.0 * u, turn[:, None], 1.0))]


def _wave(mesh, sigma):
    """Zonal jet with a tracer over the hill."""
    zs = _hill(mesh)
    turn = voronoi_rotation_wind(mesh, (0.0, 0.0, 1.0))
    state = pe.MPASHydrostaticState(
        u=pe.Field(data=20.0 * turn[:, None] * jnp.linspace(1.5, 0.5, sigma.n_levels),
                   name="u", dims=("nEdges", "nlev"), units="m/s", staggering="edge"),
        T=pe.Field(data=250.0 + 30.0 * jnp.broadcast_to(
            jnp.cos(mesh.latCell)[:, None] ** 2, (mesh.nCells, sigma.n_levels)),
            name="T", dims=("nCells", "nlev"), units="K", staggering="cell"),
        p_s=pe.Field(data=constants.p_ref * jnp.exp(-zs / 7300.0), name="p_s",
                     dims=("nCells",), units="Pa", staggering="cell"),
        phis=pe.Field(data=constants.g * zs, name="phis", dims=("nCells",),
                      units="m2/s2", staggering="cell"))
    return state


@pytest.mark.parametrize("energy_fixer", [False, True])
def test_hydrostatic(mesh, energy_fixer):
    sigma = create_sigma_coordinate(6)

    def run(on):
        model = pe.MPASPrimitiveEquationModel(mesh, sigma, pe.MPASPrimitiveEquationConfig(
            fix_mass=False, energy_fixer=energy_fixer, conserve_momentum=on))
        turn, s, left = voronoi_rotation_wind(mesh, _planet(mesh)[0]), _wave(mesh, sigma), []

        def books(s):
            mass = s.p_s.data[:, None] * sigma.dsigma / constants.g
            m, arm = _momentum(mass, s.u.data, mesh, _planet(mesh), turn)
            return m, arm, float(voronoi_mountain_push(
                s.p_s.data, s.phis.data, mesh, turn).sum())
        old = books(s)
        for _ in range(3):
            s = model.step(s, DT)
            new = books(s)
            push = 0.5 * DT * (old[2] + new[2])
            left.append(abs(new[0] - old[0] - push) / new[1])
            old = new
        return np.max(left), abs(push) / new[1], s
    left, push, s = run(True)
    left_off, _, s_off = run(False)
    assert left < 1e-11, left                                # [m/s] of mean wind
    assert left_off > 1e-7 and push > 1e-5, (left_off, push)
    assert np.abs(np.asarray(s.u.data - s_off.u.data)).max() < 1e-2


def test_heat_pays_for_the_wind(mesh):
    """Column by column: the enthalpy lost is the kinetic energy gained."""
    from legoesm.core.conservation import voronoi_hydrostatic_momentum_return
    sigma, planet = create_sigma_coordinate(6), ((0.0, 0.0, 1.0), 465.0)
    s = _wave(mesh, sigma)
    lost = s._replace(u=s.u.replace(data=0.9 * s.u.data))
    u, T = voronoi_hydrostatic_momentum_return(s, lost, mesh, sigma, mesh.areaCell, DT, planet)
    gain = kinetic_energy_cell_3d(u, mesh) - kinetic_energy_cell_3d(lost.u.data, mesh)
    assert float(jnp.abs(gain).max()) > 1.0
    np.testing.assert_allclose(constants.c_pd * (s.T.data - T), gain, atol=1e-9)


def test_nonhydrostatic():
    from legoesm.core.conservation import compute_nh_dry_mass_mpas
    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
        dcmip25_tc1_init_mpas,
    )
    mesh = create_voronoi_mesh(3)
    start, hc, tm, base = dcmip25_tc1_init_mpas(
        mesh, n_levels=10, params={"mountain_halfwidth": 1.5e6, "mountain_height": 1000.0})
    assert float(tm.z_half_3d[:, -1].max()) > 100.0

    def run(on):
        model = nh.MPASCompressibleEulerModel(mesh, hc, tm, nh.MPASCompressibleEulerConfig(
            conserve_energy=False, energy_fixer=False, conserve_momentum=on), base_state=base)
        turn, s, left = voronoi_rotation_wind(mesh, _planet(mesh)[0]), start, []

        def books(s):
            phi, load, rho, _, T_m = nh.mpas_nh_energy_terms(
                (s.u.data, s.w.data, s.theta_prime.data, s.rho_prime.data, s.tracers.data),
                model._hc_dyn, tm, mesh, model.config)  # noqa: SLF001
            dz = tm.jacobian[:, None] * hc.dz
            m, arm = _momentum(rho * load * dz, s.u.data, mesh, _planet(mesh), turn)
            p = constants.R_d * rho[:, -1] * T_m[:, -1]
            p_s = p * jnp.exp(0.5 * constants.g * rho[:, -1] * load[:, -1] * dz[:, -1] / p)
            energy = jnp.sum(mesh.areaCell[:, None] * dz * rho * (
                load * phi + constants.c_vd * T_m))
            return m, arm, float(voronoi_mountain_push(
                p_s, constants.g * tm.z_half_3d[:, -1], mesh, turn).sum()), float(energy)
        old = books(s)
        for _ in range(3):
            s = model.step(s, 6.0)
            new = books(s)
            push = 3.0 * (old[2] + new[2])
            left.append(abs(new[0] - old[0] - push) / new[1])
            old = new
        return np.max(left), abs(push) / new[1], new[3], s
    left, push, energy, s = run(True)
    left_off, _, energy_off, _ = run(False)
    assert left < 1e-11, left
    assert left_off > 1e-7 and push > 1e-9, (left_off, push)
    assert abs(energy / energy_off - 1.0) < 1e-13            # paid out of heat
    np.testing.assert_allclose(compute_nh_dry_mass_mpas(s.rho_prime.data, hc, tm, mesh),
                               compute_nh_dry_mass_mpas(start.rho_prime.data, hc, tm, mesh),
                               rtol=1e-14)


def test_mountain_push(mesh):
    """No torque in total on an isothermal atmosphere at rest; the torque of a
    pressure pattern of known answer, ``dp = P x`` over ``h = H y``: ``-P H a
    4 pi / 3``; the unit rotation wind has no divergence."""
    turn = voronoi_rotation_wind(mesh, (0.0, 0.0, 1.0))
    phis = constants.g * _hill(mesh)
    rest = voronoi_mountain_push(1e5 * jnp.exp(-phis / (constants.R_d * 250.0)), phis, mesh, turn)
    assert abs(float(rest.sum())) < 1e-13 * float(jnp.abs(rest).sum())
    x, y = (jnp.cos(mesh.latCell) * f(mesh.lonCell) for f in (jnp.cos, jnp.sin))
    np.testing.assert_allclose(
        float(voronoi_mountain_push(1e5 + 100.0 * x, constants.g * 1e2 * y, mesh, turn).sum()),
        -100.0 * 1e2 * mesh.radius * 4.0 * np.pi / 3.0, rtol=0.02)
    np.testing.assert_allclose(np.asarray(turn), np.asarray(
        jnp.cos(mesh.angleEdge) * jnp.cos(mesh.latEdge)), atol=2e-2)
    assert float(jnp.abs(divergence_cell(turn, mesh)).max()) * mesh.radius < 1e-12
    axis, omega = planet_rotation(mesh.lonEdge, mesh.latEdge, mesh.fEdge)
    np.testing.assert_allclose((*axis, omega), (0.0, 0.0, 1.0, constants.Omega), atol=1e-14)


def test_nonhydrostatic_keeps_the_torque_of_the_physics():
    """Friction inside the step brakes the planet's wind: the return of the
    scheme's own loss must not hand it back."""
    from legoesm.core.state import MPASNonHydrostaticTendencies
    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
        dcmip25_tc1_init_mpas,
    )
    mesh = create_voronoi_mesh(3)
    s, hc, tm, base = dcmip25_tc1_init_mpas(
        mesh, n_levels=10, params={"mountain_height": 0.0})
    model = nh.MPASCompressibleEulerModel(
        mesh, hc, tm, nh.MPASCompressibleEulerConfig(sponge_coeff=0.0), base_state=base)
    rate = 1e-4 * (jnp.arange(10) == 9)                     # lowest layer [1/s]

    def friction(x, *_):
        z = jax.tree.map(jnp.zeros_like, x)
        return MPASNonHydrostaticTendencies(
            du_dt=z.u.replace(data=-rate * x.u.data), dw_dt=z.w,
            dtheta_prime_dt=z.theta_prime, drho_prime_dt=z.rho_prime,
            dphis_dt=z.phis, dtracers_dt=z.tracers)

    turn = voronoi_rotation_wind(mesh, _planet(mesh)[0])

    def spin(x, layers=slice(None)):
        rho = (model._hc_dyn.rho_ref + x.rho_prime.data)[:, layers]  # noqa: SLF001
        return _momentum(rho * hc.dz[layers], x.u.data[:, layers], mesh,
                         _planet(mesh), turn)[0]
    out = model.step(s, 6.0, physics_fn=friction)
    resting = spin(s._replace(u=s.u.replace(data=0.0 * s.u.data)), slice(9, None))
    expect = -6.0 * 1e-4 * (spin(s, slice(9, None)) - resting)
    assert expect < 0.0
    np.testing.assert_allclose(spin(out) - spin(s), expect, rtol=1e-3)
