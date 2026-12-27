"""Organic matter in the soil heat properties (SoilThermalConfig.organic_fraction).

Reference: CLM5 SoilStateInitTimeConstMod.F90, solids mixed linearly by the organic
share (conduction 0.25 and 0.05 W/m/K dry, storage 2.5 MJ/m3/K).  float64."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land import soil_thermal as st
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="float64 energy gates; run with JAX_ENABLE_X64=1")
GRID = make_soil_grid(SoilGridConfig(n_layers=10, dz_top=0.0029, growth_factor=2.0, total_depth=3.0))
HYD = SoilHydraulicsConfig()
OM = jnp.asarray([[0.0] * 10, [0.4] * 10, [1.0] * 3 + [0.7] * 3 + [0.1] * 4])


def test_share_of_a_map():
    got = st.organic_soil_fraction(jnp.asarray([0.0, 65.0, 130.0, 437.0, jnp.nan]))
    np.testing.assert_allclose(np.asarray(got), [0.0, 0.5, 1.0, 1.0, 0.0])


@pytest.mark.parametrize("wet", [0.0, 0.5, 1.0])
def test_values_follow_clm5(wet):
    cfg = st.SoilThermalConfig(organic_fraction=OM)
    por, theta = HYD.theta_sat, jnp.full(OM.shape, HYD.theta_r + wet * (HYD.theta_sat - HYD.theta_r))
    om = np.asarray(OM)
    dry = (1 - om) * (0.135 * 1400 + 64.7) / (constants.rho_soil_particle - 0.947 * 1400) + om * 0.05
    sat = ((1 - om) * 2.0 + om * 0.25) ** (1 - por) * 0.57 ** por
    ke = {0.0: 0.0, 0.5: np.log10(0.5) + 1, 1.0: 1.0}[wet]
    np.testing.assert_allclose(np.asarray(st.compute_thermal_conductivity(theta, HYD, cfg)),
                               dry + (sat - dry) * ke, rtol=1e-9)
    solids = (1 - por) * ((1 - om) * 2.0e6 + om * 2.5e6)
    np.testing.assert_allclose(
        np.asarray(st.compute_heat_capacity(theta, HYD, cfg)),
        solids + np.asarray(theta) * cfg.C_water_vol + (por - np.asarray(theta)) * cfg.C_air, rtol=1e-12)


def test_no_organic_matter_is_the_mineral_soil_bit_for_bit():
    T, theta = 270.0 + jnp.arange(10.0)[None], jnp.full((1, 10), 0.3)
    kw = dict(G_surface=jnp.asarray([80.0]), dt=1800.0)
    for ft in (False, True):
        a, b = (st.solve_soil_thermal(T, theta, GRID, HYD, st.SoilThermalConfig(
            enable_freeze_thaw=ft, organic_fraction=om), **kw) for om in (None, jnp.zeros((1, 10))))
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_enthalpy_and_heat_capacity_agree_through_freezing():
    """dE/dT is the apparent heat capacity and the inversion returns the temperature."""
    cfg = st.SoilThermalConfig(enable_freeze_thaw=True, organic_fraction=OM)
    T = jnp.linspace(268.0, 278.0, 30).reshape(3, 10)
    theta = jnp.full(T.shape, 0.3)
    E = lambda T_: st.soil_layer_enthalpy(T_, theta, GRID.dz, HYD, cfg)
    dE = jax.jvp(E, (T,), (jnp.ones_like(T),))[1]
    np.testing.assert_allclose(np.asarray(dE), np.asarray(
        st.compute_apparent_heat_capacity(T, theta, HYD, cfg) * GRID.dz), rtol=1e-10)
    # and the organic solids add exactly their own storage, frozen or not
    more = (1.0 - HYD.theta_sat) * OM * (2.5e6 - 2.0e6)
    plain = cfg._replace(organic_fraction=None)
    np.testing.assert_allclose(
        np.asarray(E(T) - st.soil_layer_enthalpy(T, theta, GRID.dz, HYD, plain)),
        np.asarray(more * (T - constants.T_freeze) * GRID.dz), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(st.compute_apparent_heat_capacity(T, theta, HYD, cfg)
                   - st.compute_apparent_heat_capacity(T, theta, HYD, plain)), np.asarray(more), rtol=1e-6, atol=1e-6)
    back = st.invert_soil_layer_enthalpy(E(T), T + 1.5, theta, GRID.dz, HYD, cfg)
    np.testing.assert_allclose(np.asarray(back), np.asarray(T), atol=1e-8)


@pytest.mark.parametrize("ft", [False, True])
def test_solve_keeps_the_heat_and_organic_soil_takes_less(ft):
    """The column stores what enters it, and more organic matter lets less heat
    through to 9 cm."""
    cfg = st.SoilThermalConfig(enable_freeze_thaw=ft, organic_fraction=OM, Q_geothermal=0.0)
    T0, theta, G, dt = jnp.full((3, 10), 272.0), jnp.full((3, 10), 0.25), jnp.full(3, 120.0), 1800.0
    T = st.solve_soil_thermal(T0, theta, GRID, HYD, cfg, G, dt)
    if ft:
        stored = (st.soil_layer_enthalpy(T, theta, GRID.dz, HYD, cfg)
                  - st.soil_layer_enthalpy(T0, theta, GRID.dz, HYD, cfg)).sum(1)
    else:
        stored = (st.compute_heat_capacity(theta, HYD, cfg) * GRID.dz * (T - T0)).sum(1)
    np.testing.assert_allclose(np.asarray(stored), np.asarray(G * dt), rtol=1e-9)
    deep = np.asarray(T - T0)[:, 5]
    assert deep[0] > deep[1] > deep[2] > 0


def test_gradient_of_the_mineral_values_matches_a_finite_difference():
    T0, theta = jnp.full((3, 10), 272.8), jnp.full((3, 10), 0.3)
    def loss(p):
        cfg = st.SoilThermalConfig(enable_freeze_thaw=True, organic_fraction=OM, k_solid=2.0 * p[0], C_soil=2e6 * p[1])
        return (st.solve_soil_thermal(T0, theta, GRID, HYD, cfg, jnp.full(3, 150.0), 1800.0) ** 2)[:, :3].sum()
    p = jnp.ones(2)
    g = np.asarray(jax.grad(loss)(p))
    fd = np.asarray([(loss(p.at[i].add(1e-5)) - loss(p.at[i].add(-1e-5))) / 2e-5 for i in range(2)])
    assert (np.abs(g) > 1e-3).all()
    np.testing.assert_allclose(g, fd, rtol=1e-5)
