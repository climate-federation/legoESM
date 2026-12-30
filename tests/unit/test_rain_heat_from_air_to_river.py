"""One kilogram of rain and one of vapour through every book: air, soil, river (#3346, #3414).

The MPAS step with production's CLUBB and energy fixer, on top of the land step with five
snow layers.  Rain leaves the air at the temperature of its layer, reaches the ground at that
of the lowest layer, evaporates, runs off.  Counted from liquid water at 0 degC, what air,
ground and river gain together is the net radiation, in every column.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.core.coupling_fields import AtmToSurface  # noqa: E402
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d  # noqa: E402
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy  # noqa: E402
from legoesm.land.config import MultiLayerLandConfig  # noqa: E402
from legoesm.land.multilayer_land import (  # noqa: E402
    init_multilayer_land_state, seed_snow_layers, step_multilayer_land_with_diagnostics)
from legoesm.land.snow_column import SnowColumnState, column_enthalpy  # noqa: E402
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid  # noqa: E402
from legoesm.land.soil_hydraulics import psi_from_theta  # noqa: E402
from legoesm.land.soil_thermal import SoilThermalConfig, soil_layer_enthalpy  # noqa: E402
from legoesm.land.surface_scheme import TwoLeafCanopyConfig  # noqa: E402
from tests.land.unit.test_soil_water_heat_boundary import cam6_like_land  # noqa: E402

DT, NLEV, L_V, L_F = 600.0, 8, constants.L_v, constants.L_f     # latent-ok: reference energies of the air's and the snow's books
_GRID = SoilGridConfig(n_layers=10, total_depth=3.0)
_CFG = MultiLayerLandConfig(
    soil_grid=_GRID, snow_scheme="layered", thermal=SoilThermalConfig(enable_freeze_thaw=True),
    surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=True))
# warm and wet, warm and dry, near saturation, frozen, melting snow
_KIND = dict(T=[300.0, 310.0, 288.0, 268.0, 274.0], theta=[0.35, 0.12, 0.42, 0.25, 0.30],
             swe=[0.0, 0.0, 0.0, 0.0, 15.0])


@pytest.fixture(scope="module")
def air():
    """A resting, uniform atmosphere of 25 degC: the dynamics have nothing to do."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    before = get_policy()
    set_policy(PrecisionPolicy.fp64())
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    sigma = create_sigma_coordinate(NLEV, sigma_top=0.05)
    s = held_suarez_init_mpas(mesh, sigma, T_init=constants.T_freeze + 25.0,
                              perturbation_amplitude=0.0)
    s = jax.tree_util.tree_map(lambda x: x.astype(jnp.float64) if isinstance(
        x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating) else x, s)
    s = s._replace(tracers={"q_v": s.T.replace(data=jnp.full_like(s.T.data, 0.008), name="q_v")})
    yield MPASPrimitiveEquationModel(mesh, sigma, MPASPrimitiveEquationConfig(
        fix_mass=True, energy_fixer=True)), mesh, sigma, s
    set_policy(before)


def _ground(cfg, cells, puddle):
    kind, layers = {k: jnp.asarray(v)[cells] for k, v in _KIND.items()}, cfg.soil_grid.n_layers
    s = init_multilayer_land_state(cells.size, cfg, T_init=280.0, theta_init=0.2)
    theta = kind["theta"][:, None] * jnp.ones((1, layers))
    return seed_snow_layers(s._replace(
        T_soil=kind["T"][:, None] - 0.8 * jnp.arange(float(layers)), snow_depth=kind["swe"],
        theta_soil=theta, psi_soil=psi_from_theta(theta, cfg.hydraulics),
        surface_water=jnp.full(cells.size, puddle)), cfg)


def _ground_energy(s, cfg):
    dz = jnp.asarray(make_soil_grid(cfg.soil_grid).dz)
    soil = soil_layer_enthalpy(s.T_soil, s.theta_soil, dz, cfg.hydraulics, cfg.thermal)
    pack = column_enthalpy(SnowColumnState(
        s.snow_ice_layers, s.snow_liq_layers, s.snow_T_layers, s.snow_rho_layers))
    return (soil - constants.rho_water * L_F * dz * s.theta_soil).sum(1) + pack - L_F * s.snow_depth


def _land(s, T_air, q_air, rain, cfg, lp):
    o = jnp.ones(T_air.size)
    return step_multilayer_land_with_diagnostics(s, AtmToSurface(
        sw_down=350 * o, lw_down=330 * o, precip_total=rain * o, precip_snow=0 * o,
        T_lowest=T_air, q_lowest=q_air, u_lowest=4 * o, v_lowest=0 * o,
        p_lowest=0.99e5 * o, p_surface=1e5 * o, rho_lowest=1e5 / (constants.R_d * T_air),
        cos_zenith=0.6 * o, co2_ppmv=400 * o, has_radiation=o, has_precipitation=o),
        cfg, 1.0, DT, lat=0.4 * o, land_params=lp)


def _books(air, rain, sleet=False):
    """Gains over one step [J/m2] of air and ground, the river's heat and the net radiation."""
    from legoesm.atmosphere.physics.turbulence.clubb import (
        CLUBBConfig, init_clubb_moments, pack_clubb_moments)
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.integration import _make_mpas_turbulence
    model, mesh, sigma, s0 = air
    n = s0.T.data.shape[0]
    cfg, lp, cells = _CFG, None, np.arange(5)
    if sleet:           # air of 0.85 degC over the CAM6-like deck's land with puddles
        s0 = s0._replace(T=s0.T.replace(data=jnp.full_like(s0.T.data, 274.0)), tracers={
            "q_v": s0.tracers["q_v"].replace(data=jnp.full_like(s0.T.data, 0.0025))})
        cells, (cfg, lp) = np.array([2, 3, 4]), cam6_like_land("clm5")
    old = _ground(cfg, cells, 5e-3 * sleet)
    new, r, _, d = _land(old, s0.T.data[:cells.size, -1], s0.tracers["q_v"].data[:cells.size, -1],
                         rain, cfg, lp)
    assert not np.asarray(d.held).any()
    if sleet:
        print("\nsnow on frozen ground", new.snow_depth[1], "of", rain * DT, "kg/m2 of sleet and 5 of puddle")
    ground = _ground_energy(new, cfg) - _ground_energy(old, cfg)
    net = d.sw_net + d.lw_net + cfg.thermal.Q_geothermal
    river = getattr(d, "runoff_heat", 0.0 * r.shflx)
    # the ground's cells in turn under the uniform air's
    at = jnp.arange(n) % cells.size
    ground, net, river = (DT**k * x[at] for k, x in ((0, ground), (1, net), (1, river)))
    r = jax.tree_util.tree_map(lambda x: x[at], r)
    clubb = CLUBBConfig(prognostic=True)
    turb = _make_mpas_turbulence(TurbulenceConfig(scheme="clubb", clubb=clubb), DT,
                                 f_land=jnp.ones(n))
    carry = SimpleNamespace(clubb_moments=pack_clubb_moments(init_clubb_moments(n, NLEV, clubb)))

    def physics(on):
        def fn(state, mesh, coord, phys_state=None, forcing=None):
            out = turb(state, mesh, coord, carry, forcing=dict(
                T_sfc=r.T_sfc, shflx_land=r.shflx, lhflx_land=r.lhflx,
                evap_land=r.surface_mass_flux, evap_land_frozen=r.frozen_mass_flux))
            out = out[0] if isinstance(out, tuple) else out
            # the rain condenses in layer 3, leaves its heat there and falls
            fall = rain * constants.g / coord.layer_thickness_dp(state.p_s.data)[:, 3]
            raw = lambda x: getattr(x, "data", x) if not isinstance(x, jax.Array) else x  # noqa: E731
            dT = raw(out.dT_dt).at[:, 3].add(L_V / constants.c_pd * fall)
            dq = raw(out.tracer_tendencies["q_v"]).at[:, 3].add(-fall)
            tend = out._replace(dT_dt=state.T.replace(data=dT, name="dT"),
                                tracer_tendencies={"q_v": state.T.replace(data=dq, name="dq")})
            return tend if on else jax.tree_util.tree_map(jnp.zeros_like, tend)
        return fn

    def energy(s):
        dp = sigma.layer_thickness_dp(s.p_s.data)
        return ((constants.c_pd * (s.T.data - constants.T_freeze) + L_V * s.tracers["q_v"].data
                 + kinetic_energy_cell_3d(s.u.data, mesh)) * dp).sum(1) / constants.g

    dry, wet = (model.step(s0, DT, physics_fn=physics(on)) for on in (False, True))
    np.testing.assert_allclose((wet.p_s.data - dry.p_s.data) / constants.g,
                               DT * (r.surface_mass_flux - rain), rtol=0, atol=1e-9)
    return SimpleNamespace(
        air=np.asarray(energy(wet) - energy(dry)), ground=np.asarray(ground),
        river=np.asarray(river), radiation=np.asarray(net),
        turb=np.asarray(DT * (r.shflx + r.lhflx - L_F * r.frozen_mass_flux)),
        evap=np.asarray(DT * r.surface_mass_flux), shflx=np.asarray(DT * r.shflx))


@pytest.mark.parametrize("rain, sleet", [(0.0, False), (5.0e-3, False), (5.0e-3, True)],
                         ids=["dry", "rain", "sleet"])
def test_air_ground_and_river_gain_the_net_radiation(air, rain, sleet):
    b = _books(air, rain, sleet)
    print("\nrain", rain * DT, "kg/m2; evaporation", b.evap[:5].round(4))
    print("air beyond its fluxes ", (b.air - b.turb)[:5].round(3))
    print("ground and river      ", (b.ground + b.river + b.turb - b.radiation)[:5].round(3))
    left = b.air + b.ground + b.river - b.radiation
    print("left over             ", left[:5].round(3))
    np.testing.assert_allclose(left, 0.0, atol=2e-2)
