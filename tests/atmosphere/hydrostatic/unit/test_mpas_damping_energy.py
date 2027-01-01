"""Every damping of the MPAS cores returns what it takes: with any of them on,
the energy tendency of a noisy state is the one of the undamped core."""
import jax
import jax.numpy as jnp
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as ce
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationConfig,
    mpas_damping_with_heat,
)
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
from legoesm.grids.vertical import make_cam6_l32_levels
from legoesm.grids.voronoi import create_voronoi_mesh

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="double precision")


def _noisy(field, amplitude, seed):
    x = field.data.astype(jnp.float64)
    return field.replace(data=x + amplitude * jax.random.normal(
        jax.random.PRNGKey(seed), x.shape, x.dtype))


@pytest.fixture(scope="module")
def hydrostatic():
    mesh, coord = create_voronoi_mesh(3), make_cam6_l32_levels()
    s = baroclinic_wave_init_mpas(mesh, coord)
    # a rough ground too: the surface-pressure damping moves air up and down it
    s = s._replace(u=_noisy(s.u, 1.0, 1), T=_noisy(s.T, 1.0, 2),
                   p_s=_noisy(s.p_s, 100.0, 3), phis=_noisy(s.phis, 1000.0, 4))

    def energy(u, T, p_s):
        half = coord.pressure_at_half(p_s)
        dp = half[:, 1:] - half[:, :-1]
        return jnp.sum(mesh.areaCell * (
            jnp.sum(dp * (constants.c_pd * T + kinetic_energy_cell_3d(u, mesh)), axis=1)
            + s.phis.data * p_s)) / constants.g / jnp.sum(mesh.areaCell)

    def rate(**damping):   # W/m^2
        t = mpas_pe_tendencies(s, mesh, coord, MPASPrimitiveEquationConfig(**damping))
        return float(jax.jvp(energy, (s.u.data, s.T.data, s.p_s.data),
                             (t.du_dt.data, t.dT_dt.data, t.dp_s_dt.data))[1])
    return rate


@pytest.mark.parametrize("damping", [
    dict(nu_del2=1e5), dict(nu_del4=1e17), dict(nu_div4=1e17),
    dict(nu_del2=1e5, nu_del4=1e17, sponge_del2_top_layers=5, sponge_del2_top_factor=10.0),
    dict(K_h=1e5), dict(K_h=1e5, K_h_pressure_surfaces=True),
    dict(nu_del4_ps=1e17), dict(nu_del4_ps=1e17, ps_del4_t_ref_K=0.0),
    dict(nu_vert4_T=1e-7)], ids=lambda d: "+".join(d))
def test_hydrostatic_damping_keeps_energy(hydrostatic, damping):
    # the unreturned losses were 0.02 to 2 W/m^2 (wind), 1e-4 to 1e-2 (heat, p_s)
    assert abs(hydrostatic(**damping) - hydrostatic()) < 1e-7


@pytest.mark.parametrize("mesh_dtype", ["float32", "float64"])
def test_heat_of_a_float32_wind(mesh_dtype):
    """A float32 wind on either mesh: the same heat to float32 round-off."""
    mesh = create_voronoi_mesh(3)
    config = MPASPrimitiveEquationConfig(nu_del2=1e5)
    u = jax.random.normal(jax.random.PRNGKey(0), (mesh.nEdges, 3), jnp.float64)
    want = mpas_damping_with_heat(u, mesh, config)[1]
    mesh = jax.tree.map(lambda x: x.astype(mesh_dtype) if hasattr(x, "dtype")
                        and jnp.issubdtype(x.dtype, jnp.floating) else x, mesh)
    got = mpas_damping_with_heat(u.astype(jnp.float32), mesh, config)[1]
    assert got.dtype == mesh_dtype
    assert float(jnp.max(jnp.abs(got - want))) < 1e-5 * float(jnp.max(jnp.abs(want)))


def test_nonhydrostatic_damping_keeps_energy():
    """Loss of one short step with a damping on, beyond that of the step without."""
    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
        dcmip25_tc1_init_mpas)
    mesh = create_voronoi_mesh(3)
    s, hc, tm, base = dcmip25_tc1_init_mpas(mesh, n_levels=10, params={"mountain_height": 0.0})
    # density and temperature vary together, so heat diffuses across pressure
    warm = 5.0 * jnp.sin(mesh.latCell)[:, None]
    s = s._replace(u=_noisy(s.u, 1.0, 1),
                   theta_prime=s.theta_prime.replace(data=s.theta_prime.data + warm),
                   rho_prime=s.rho_prime.replace(data=s.rho_prime.data + 1e-3 * warm))
    dt = 0.1

    def change(**damping):   # W/m^2
        cfg = ce.MPASCompressibleEulerConfig(
            sponge_coeff=0.0, energy_fixer=False, conserve_momentum=False, **damping)
        model = ce.MPASCompressibleEulerModel(mesh, hc, tm, cfg, base_state=base)

        def energy(x):
            phi, load, rho, _, T = ce.mpas_nh_energy_terms(
                ce._energy_fields(x), model._hc_dyn, tm, mesh, cfg)
            return jnp.sum(mesh.areaCell[:, None] * tm.jacobian[:, None] * hc.dz * rho
                           * (load * phi + constants.c_vd * T)) / jnp.sum(mesh.areaCell)
        return float(energy(model.step(s, dt)) - energy(s)) / dt

    still = change()
    for damping in (dict(nu_del2=1e6), dict(nu_del4=1e17), dict(K_h=1e6)):
        # a few digits of the total energy over dt (one is 1e-5)
        assert abs(change(**damping) - still) < 5e-5, damping
