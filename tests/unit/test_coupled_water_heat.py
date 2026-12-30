"""Heat of rain, snow and evaporation between the coupled atmosphere and a 3-D ocean (#3157).

The atmosphere counts liquid water at zero enthalpy and snow at ``-L_f``.  So
over one window, whatever the ocean gains for its water, the atmosphere pays:
``ocean gain + atmosphere charge - (-L_f snow) = 0``.  Checked for both lanes of
``CoupledESMDriver`` (shared and cross grid, land, ice), with the heat a real
ocean model gains, through the two routes into the atmosphere's heat boundary,
and for gradients.  ``test_functional_rollout_closure.py`` covers the rollout.
"""
from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.coupler.grid_remap import make_grid_remapper, remap_field  # noqa: E402
from legoesm.driver.coupled_config import CoupledConfig  # noqa: E402
from legoesm.driver.coupled_esm_driver import CoupledESMDriver  # noqa: E402
from legoesm.grids.latlon import create_latlon_grid  # noqa: E402
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel  # noqa: E402
from legoesm.ocean.freshwater import FreshwaterForcing  # noqa: E402
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean  # noqa: E402
from legoesm.ocean.state import LatLonCGridOceanConfig, OceanSurfaceForcing  # noqa: E402
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star  # noqa: E402
from legoesm.thermo import latent_heat_sublimation, surface_latent_heat  # noqa: E402

DT = 600.0
TF = constants.T_freeze


@pytest.fixture(autouse=True)
def _fp64():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(prev)


def _ocean(grid, fixer, **flat):
    """Small ocean with land, currents at rest, SST from 1 to 27 degC."""
    zc = create_ocean_z_star(n_levels=3, H_max=300.0)
    shape = tuple(grid.grid_shape_2d)
    wet = np.ones(shape)
    wet[0] = 0.0
    wet[2:4, 3:6] = 0.0
    st = rest_state_latlon_cgrid_ocean(grid, zc, land_mask_override=jnp.asarray(wet),
                                       H_bathy_override=jnp.full(shape, 300.0))
    T = np.linspace(1.0, 27.0, shape[0])[:, None, None] - np.arange(3.0) * 0.1
    st = st._replace(T=st.T.replace(data=jnp.broadcast_to(jnp.asarray(T), st.T.data.shape)))
    model = LatLonCGridOceanModel(grid, zc, LatLonCGridOceanConfig.from_flat(
        freshwater_closure="real_freshwater", implicit_vertical_mixing=True,
        use_conservation_fixer=fixer, fix_heat=fixer, fix_salt=fixer, fix_volume=False, **flat))
    return model, st, zc, wet


def _driver(lane, cross=False, fixer=False, **flat):
    """``CoupledESMDriver`` with a real ocean, remap and dry->wet route; the
    atmosphere is a bag of fields."""
    ga = create_latlon_grid(8)
    go = create_latlon_grid(16) if cross else ga
    d = CoupledESMDriver.__new__(CoupledESMDriver)
    d.coupled_cfg = CoupledConfig(
        atm_owns_surface=lane == "owned", couple_surface_fluxes=lane == "shared",
        ocean_dt_s=DT / 2)
    d._atm = types.SimpleNamespace(grid=ga, _carry_aux={})
    d._ocean_grid, d._ocean_area_w = go, go.grid_area
    d._ocean_model, d._ocean_state, zc, wet = _ocean(go, fixer, **flat)
    d._ocean_step = d._ocean_model.step
    d._is_dynamic_ocean = True
    d._ocean_spmd_mesh = d._sharded_ocean_step = d._ocean_T_target = d._ocean_S_target = None
    d._ocean_land_mask = jnp.asarray(wet)
    d._grid_remapper = make_grid_remapper(ga, go)
    d._atm_water_heat = None
    d._build_dry_to_wet_map()
    return d, zc, np.asarray(ga.grid_area), np.asarray(go.grid_area), wet


def _weather(d, scale=1.0):
    """Warm rain, cold snow, evaporation on the atmosphere grid; ``(forcing on
    the ocean grid, fields)``.  Ice covers a third of every cell."""
    shape = tuple(d._atm.grid.grid_shape_2d)
    rng = np.random.default_rng(3)
    f = {"rain": rng.uniform(0, 3e-4, shape), "snow": rng.uniform(0, 1e-4, shape),
         "evap": rng.uniform(-1e-5, 1e-4, shape), "T": np.linspace(255.0, 300.0, shape[0])[:, None]
         + rng.uniform(-1, 1, shape)}
    f = {k: jnp.asarray(v) for k, v in f.items()}
    f.update({k: f[k] * scale for k in ("rain", "snow", "evap")})
    z = jnp.zeros(shape)
    p, s = f["rain"] + f["snow"], f["snow"]
    d._atm._carry_aux = {
        **{f"seg_{k}": z for k in ("ow_sw_net", "ow_lw_net", "shflx_ow", "lhflx_ow",
                                   "taux_ow", "tauy_ow", "runoff_land")},
        "seg_evap_ow": f["evap"], "seg_precip_ow": 2 / 3 * p, "seg_precip_ice": 1 / 3 * p,
        "seg_precip_frozen_ow": 2 / 3 * s, "seg_precip_frozen_ice": 1 / 3 * s}
    from legoesm.coupler.coupler import OwnedOceanExchange
    d._owned_to_ocean = OwnedOceanExchange(*([z] * 5))
    a2o = d._grid_remapper.a2o
    return types.SimpleNamespace(**{k: remap_field(v, a2o) for k, v in (
        ("precip_total", p), ("precip_snow", s), ("T_lowest", f["T"]))}), f


def _coupler_owned(d, forcing, f):
    """What the coupler-owned assembly hands over with only water exchanged:
    open water over 2/3 of the cell, all precipitation to the ocean."""
    wet = d._ocean_land_mask
    z = jnp.zeros_like(wet)
    fw = FreshwaterForcing(precip=wet * forcing.precip_total,
                           evap=wet * 2 / 3 * remap_field(f["evap"], d._grid_remapper.a2o),
                           runoff=z, ice_fw=z)
    return OceanSurfaceForcing(q_net=z, sw_down=z, tau_x=z, tau_y=z, ice_concentration=z), fw


def _heat(d, zc, area, wet):
    st = d._ocean_state
    h = np.asarray(compute_layer_thickness(st.eta.data, st.H_bathy.data, zc))
    return constants.rho_ocean * constants.c_sw * np.sum(
        (area * wet)[..., None] * h * np.asarray(st.T.data))


@pytest.mark.parametrize("fixer", [False, True], ids=["free", "heat_fixer"])
@pytest.mark.parametrize("cross", [False, True], ids=["one_grid", "cross_grid"])
@pytest.mark.parametrize("lane", ["owned", "shared"])
def test_window_closes_between_ocean_heat_atmosphere_and_snow(lane, cross, fixer):
    """No other heat flux: what a real ocean step gains, plus what the
    atmosphere is charged, is the fusion heat of the snow."""
    d, zc, aa, ao, wet = _driver(lane, cross, fixer)
    forcing, f = _weather(d)
    seen = {}
    if lane == "shared":
        d._assemble_ocean_forcing = lambda atm: _coupler_owned(d, atm, f)
    add = d._add_water_heat

    def spy(sf, fw, atm):
        seen["sf0"], seen["fw"] = sf, fw
        seen["sf"] = add(sf, fw, atm)
        return seen["sf"]
    d._add_water_heat = spy
    sst_C = np.asarray(d._ocean_state.T.data)[..., 0].copy()
    H0 = _heat(d, zc, ao, wet)
    CoupledESMDriver._step_ocean(d, forcing, DT)
    gain = _heat(d, zc, ao, wet) - H0
    charge = np.sum(aa * np.asarray(d._atm_water_heat)) * DT

    a2o = d._grid_remapper.a2o
    fw = seen["fw"]
    P = np.asarray(fw.precip)
    if lane == "owned":
        S = np.asarray(d._owned_exports_to_ocean(f["snow"]))
    else:
        S = np.asarray(remap_field(f["snow"], a2o)) * wet
    fusion = -constants.L_f * np.sum(ao * wet * S) * DT
    scale = sum(abs(np.sum(ao * wet * x)) for x in (
        constants.L_f * S, P * constants.c_sw * 20.0)) * DT
    roundoff = 1e-15 * abs(H0)            # of the ocean's whole heat content
    assert roundoff < 1e-6 * scale
    assert abs(gain + charge - fusion) < 1e-12 * scale + 20 * roundoff
    # the interface alone, free of the ocean's round-off
    sent = np.sum(ao * wet * np.asarray(seen["sf"].q_net - seen["sf0"].q_net)) * DT
    assert abs(sent + charge - fusion) < 1e-12 * scale
    # and it is the heat of this water, term by term (+ into the ocean)
    air_C = np.asarray(forcing.T_lowest) - TF
    want = ((P - S) * constants.c_sw * air_C - S * constants.L_f
            + S * constants.c_pi * np.minimum(air_C, 0.0)
            - np.asarray(fw.evap) * constants.c_sw * sst_C)
    np.testing.assert_allclose(np.asarray(seen["sf"].q_net)[wet > 0], want[wet > 0], rtol=1e-11)
    np.testing.assert_allclose(np.asarray(seen["sf"].q_water_dilution),
                               (P - np.asarray(fw.evap)) * constants.c_sw * sst_C, rtol=1e-12)
    # none of the three is trivially zero (locally: the global sums can cancel)
    for a, x in ((aa, d._atm_water_heat), (ao * wet, constants.L_f * S), (ao * wet, want)):
        assert np.sum(a * np.abs(np.asarray(x))) * DT > 1e-3 * scale


@pytest.mark.parametrize("lane", ["owned", "shared"])
def test_window_closes_between_ocean_heat_the_air_itself_and_snow(lane):
    """The window above, with the AIR's own energy in place of the charge:
    the same rain, snow and evaporation also change the mass of a real
    lat-lon atmosphere step, which must gain the charge and nothing else."""
    from tests.unit.test_dycore_energy_fixer import (
        _heat_above_freezing, _move_vapour)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_trisk_kinetic_energy)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState, CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel, latlon_face_ke_weights)
    from legoesm.grids.vertical import make_cam6_l32_levels
    d, zc, aa, ao, wet = _driver(lane)
    forcing, f = _weather(d)
    if lane == "shared":
        d._assemble_ocean_forcing = lambda atm: _coupler_owned(d, atm, f)
    H0 = _heat(d, zc, ao, wet)
    seen, add = {}, d._add_water_heat
    d._add_water_heat = lambda sf, fw, atm: seen.update(fw=fw) or add(sf, fw, atm)
    CoupledESMDriver._step_ocean(d, forcing, DT)
    gain = _heat(d, zc, ao, wet) - H0
    fw = seen["fw"]
    snow = (np.asarray(d._owned_exports_to_ocean(f["snow"])) if lane == "owned"
            else np.asarray(f["snow"]) * wet)

    grid, coord = d._atm.grid, make_cam6_l32_levels()
    shape = tuple(grid.grid_shape_2d)
    K = np.asarray(coord.A_full).size
    T = np.linspace(210.0, 295.0, K) + 8.0 * np.cos(np.asarray(grid.lat))[:, None, None]
    s0 = CGridLatLonHydrostaticState(
        u=jnp.full((shape[0], shape[1] + 1, K), 10.0),
        v=jnp.zeros((shape[0] + 1, shape[1], K)),
        T=jnp.asarray(np.broadcast_to(T, (*shape, K))), p_s=jnp.full(shape, 1.0e5),
        phis=jnp.zeros(shape), tracers={"q_v": jnp.full((*shape, K), 0.01)})
    model = CGridLatLonPrimitiveEquationModel(
        grid, coord, CGridLatLonPrimitiveEquationConfig(fix_mass=True, energy_fixer=True), dt=DT)
    # what the air loses and gains is the water the ocean received
    water = {K // 2: -jnp.asarray(fw.precip), K - 1: jnp.asarray(fw.evap)}

    def books(moves, charge):
        s = model._step_cgrid(s0, DT, None, _move_vapour(moves, charge), None)[0]
        ke = latlon_trisk_kinetic_energy(s.u, s.v, *latlon_face_ke_weights(grid),
                                         jnp.asarray(grid.area))
        return np.asarray(_heat_above_freezing(s.T, ke, coord.layer_thickness_dp(s.p_s)))
    air = np.sum(aa * (books(water, d._atm_water_heat) - books({}, 0.0)))
    fusion = -constants.L_f * np.sum(ao * wet * snow) * DT
    scale = np.sum(aa * np.abs(np.asarray(d._atm_water_heat))) * DT
    # the defect, c_pd (T - T_freeze) of the net water, is 1e-2 of it and more
    assert abs(gain + air - fusion) < 1e-5 * scale


def test_the_water_heat_uses_the_heat_capacity_of_the_ocean_model():
    """Heat of liquid water in, dilution out, both proportional to c_sw: an
    ocean configured with another c_sw must end at the same temperature."""
    from legoesm.coupler.ocean_forcing import ocean_heat_capacity
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
    physics = OceanPhysicsConfig(lateral_mixing=LateralMixingConfig(scheme="none"),
                                 shortwave_penetration=None)
    T = []
    for c in (constants.c_sw, 1.1 * constants.c_sw):
        d, *_ = _driver("owned", c_sw=c, physics=physics)
        assert ocean_heat_capacity(d._ocean_model.config) == c
        forcing, _ = _weather(d)
        for k in ("seg_precip_frozen_ow", "seg_precip_frozen_ice"):
            d._atm._carry_aux[k] = 0.0 * d._atm._carry_aux[k]
        T0 = np.asarray(d._ocean_state.T.data)
        CoupledESMDriver._step_ocean(d, forcing, DT)
        T.append(np.asarray(d._ocean_state.T.data))
    assert np.max(np.abs(T[0] - T0)) > 1e-5
    np.testing.assert_allclose(T[1], T[0], rtol=0, atol=1e-12)


def test_evaporation_at_the_surface_temperature_is_no_cooling_for_mixing():
    from legoesm.ocean.physics.vertical_mixing._shared import mixing_heat_flux
    d, *_ = _driver("owned")
    forcing, _ = _weather(d)
    sf, fw = d._assemble_owned_ocean_forcing()
    fw = fw._replace(precip=0.0 * fw.precip)
    out = d._add_water_heat(sf, fw, forcing)
    assert float(jnp.max(jnp.abs(out.q_net))) > 1.0
    np.testing.assert_allclose(np.asarray(mixing_heat_flux(out)), 0.0, atol=1e-12)


def test_beside_an_atmosphere_with_its_own_fluxes_the_ocean_pays_only_the_fusion_heat():
    """Nothing is handed back to it, so only the energy its snow left with
    reaches the ocean; rain and evaporation stay at 0 degC on both sides."""
    d, _, _, _, wet = _driver("independent")
    forcing, f = _weather(d)
    sf, fw = _coupler_owned(d, forcing, f)
    out = d._add_water_heat(sf, fw, forcing)
    np.testing.assert_allclose(np.asarray(out.q_net),
                               -constants.L_f * np.asarray(f["snow"]) * wet, rtol=1e-12)
    assert out.q_water_dilution is None and d._atm_water_heat is None


def test_the_owned_window_hands_the_charge_back():
    from tests.unit.test_coupled_atm_owns_surface import _segment_stub
    d, _, _ = _segment_stub((4,))
    owed = jnp.arange(4.0)
    d._atm_water_heat = None

    def step(forcing, dt, q_flux=None):
        d._atm_water_heat, d._atm_rain_capacity = owed, 2.0 * owed
    d._step_ocean = step
    CoupledESMDriver._segment_hook(d, None, 1.0, 1800.0)
    np.testing.assert_array_equal(np.asarray(d._surface_handback.water_heat), np.asarray(owed))
    np.testing.assert_array_equal(np.asarray(d._surface_handback.rain_capacity), 2.0 * np.asarray(owed))
    assert float(d._surface_handback.shflx[0]) == 7.0


def test_the_shared_flux_segment_hands_back_the_mean_charge():
    from tests.coupler.unit.test_coupled_exchange_closure import _hook_stub
    shape, n_sub = (3, 4), 6
    stub = _hook_stub(shape, n_sub)
    owed = []

    def step(forcing, dt, q_flux=None):
        owed.append(jnp.full(shape, 2.0 ** len(owed)))
        stub._atm_water_heat = owed[-1]
    stub._step_ocean = step
    CoupledESMDriver._override_sfc_fluxes(stub)
    CoupledESMDriver._segment_hook(stub, None, 1.0, n_sub * 3600.0)
    fusion = constants.L_f * sum(1.0 + k for k in range(n_sub))   # of the stub's sublimated ice
    np.testing.assert_allclose(np.asarray(stub._atm.get_sfc_flux_override(1.0)[-1]) * n_sub + fusion,
                               np.asarray(sum(owed)), rtol=1e-9)


def _column_heat(out, sigma, p_s):
    dp = np.diff(np.asarray(sigma.pressure_at_half(p_s)), axis=-1)
    return np.sum(constants.c_pd * np.asarray(out.dT_dt.data) * dp, axis=-1) / constants.g


@pytest.mark.parametrize("scheme", ["louis", "clubb_lite", "clubb"])
def test_the_column_books_the_charge_but_does_not_report_it_as_sensible_heat(scheme, monkeypatch):
    """Atmosphere-owned lane: the turbulence step warms the column by exactly
    the water's heat; the reported sensible, latent and water fluxes do not move."""
    from legoesm.atmosphere.physics.turbulence import config as tcfg
    from tests.unit.test_column_lane_handback import _hb_keys, _mpas_case, _turb
    real = tcfg.TurbulenceConfig
    monkeypatch.setattr(tcfg, "TurbulenceConfig", lambda **kw: real(**{**kw, "scheme": scheme}))
    case = _mpas_case()
    _, sigma, state, ncol = case
    sst = jnp.full((ncol,), 301.0)
    base = {"T_sfc": sst, "T_sfc_ocean": sst, **_hb_keys(ncol, jnp.full((ncol,), 0.6))}
    owed = jnp.linspace(-40.0, 8.0, ncol)
    a = _turb(np.zeros(ncol), base, case)
    b = _turb(np.zeros(ncol), {**base, "water_heat_hb": owed}, case)
    p_s = state.p_s.data
    c = _turb(np.zeros(ncol), {**base, "shflx_hb": base["shflx_hb"] + owed}, case)
    np.testing.assert_allclose(np.asarray(b.dT_dt.data), np.asarray(c.dT_dt.data),
                               rtol=1e-12, atol=1e-18)      # booked like any sensible heat
    gain = _column_heat(b, sigma, p_s) - _column_heat(a, sigma, p_s)
    # clubb_lite weights its layers with rho dz, not dp/g, so it loses 4.3e-6 of
    # any sensible heat it is given (measured on this column, not this charge's doing).
    np.testing.assert_allclose(gain, np.asarray(owed), atol=1e-9,
                               rtol=1e-5 if scheme == "clubb_lite" else 1e-9)
    for name in ("shflx_sfc", "lhflx_sfc", "evap_sfc"):
        np.testing.assert_allclose(np.asarray(getattr(b, name).data),
                                   np.asarray(getattr(a, name).data), rtol=1e-12, err_msg=name)


def test_the_shared_flux_pipeline_books_the_charge_but_does_not_report_it():
    from legoesm.driver.compiled_segments import pack_forcing
    from tests.unit.test_air_sea_flux_coupling_conservation import NLEV, _base_inputs, _pipeline
    pipe, _ = _pipeline()
    inp, s2 = _base_inputs(pipe)
    h3, h2 = jnp.zeros((*s2, NLEV)), jnp.zeros(s2)
    one = jnp.ones(s2)

    def call(owed):
        f = pack_forcing(inp["sst"], inp["sic"], 1.0, 0.0, one, 1361.0, h3, h3,
                         sfc_shflx_override=30.0 * one, sfc_lhflx_override=80.0 * one,
                         sfc_evap_override=3.0e-5 * one, sfc_water_heat_override=owed)
        return pipe.physics_step_no_rad(
            inp["T"], inp["p_s"], inp["q_v"], inp["q_c"], inp["q_r"],
            jnp.zeros((pipe.adapter.ncol,)), inp["u"], inp["v"], inp["sst"], inp["sic"],
            inp["lat"], 600.0, h3, h2, h2, h2, h2, h2,
            sfc_shflx_override=f.sfc_shflx_override, sfc_lhflx_override=f.sfc_lhflx_override,
            sfc_evap_override=f.sfc_evap_override,
            sfc_water_heat_override=f.sfc_water_heat_override)
    a, b = call(None), call(-12.0 * one)
    dp = inp["p_s"][..., None] * jnp.diff(pipe.sigma_half)
    heat = jnp.sum(constants.c_pd * (b.dT_dt - a.dT_dt) * dp, axis=-1) / constants.g
    np.testing.assert_allclose(np.asarray(heat), -12.0, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(b.shflx), np.asarray(a.shflx), rtol=1e-13)


def test_a_checkpoint_without_the_field_owes_nothing():
    from legoesm.coupler.coupler import SurfaceHandback
    from legoesm.driver.model_driver import (
        surface_handback_from_payload, surface_handback_payload)
    H = SurfaceHandback(*(np.full(5, 1.0 + i) for i, _ in enumerate(SurfaceHandback._fields)))
    ck = surface_handback_payload(H)
    np.testing.assert_array_equal(surface_handback_from_payload(ck).water_heat, H.water_heat)
    del ck["cpl_win_hb_water_heat"], ck["cpl_win_hb_evap_frozen"]
    old = surface_handback_from_payload(ck)
    assert np.all(np.asarray(old.water_heat) == 0.0) and float(old.shflx[0]) == 1.0
    # The part that left ice is recovered from the latent heat.  Cells: sea ice sublimating,
    # sea ice frosting, sea ice beside a warm lake, snow on land without any sea ice, a warm
    # lake alone.  What is off is the temperature of the charge, not kept: under 1 % of the water.
    ice, lake = 1.0e-5 * np.array([2.0, -1.0, 2.0, 1.5, 0.0]), 1.0e-5 * np.array([0.0, 0.0, 0.5, 0.0, 3.0])
    lh = latent_heat_sublimation(255.0) * ice + surface_latent_heat(np.array([280.0, 280.0, 276.0, 280.0, 300.0]), 0.0) * lake
    known = {**ck, "cpl_win_hb_lhflx": lh, "cpl_win_hb_evap": ice + lake,
             "cpl_win_hb_f_ice": np.array([0.8, 0.5, 0.4, 0.0, 0.0])}
    got = np.asarray(surface_handback_from_payload(known).evap_frozen)
    np.testing.assert_allclose(got, ice, rtol=0, atol=0.01 * 2.5e-5)
    np.testing.assert_array_equal(got[[0, 1, 3, 4]], ice[[0, 1, 3, 4]])      # never more than the cell's water, never less than none
    del ck["cpl_win_hb_evap"]
    with pytest.raises(ValueError, match="partial"):
        surface_handback_from_payload(ck)


@pytest.mark.parametrize("cross", [False, True], ids=["one_grid", "cross_grid"])
def test_gradients_flow_to_both_sides(cross):
    from jax.test_util import check_grads
    d, _, aa, ao, wet = _driver("owned", cross)

    def both(scale, dT):
        forcing, _ = _weather(d, scale)
        forcing.T_lowest = forcing.T_lowest + dT
        sf, fw = d._assemble_owned_ocean_forcing()
        out = d._add_water_heat(sf, fw, forcing)
        atm, d._atm_water_heat = d._atm_water_heat, None
        w = jnp.arange(aa.size).reshape(aa.shape) / aa.size
        return (jnp.sum(ao * wet * out.q_net) / np.sum(ao),
                jnp.sum(aa * w * atm) / np.sum(aa))
    g = jax.jacobian(both, argnums=(0, 1))(1.0, 0.0)
    assert all(np.isfinite(x) and abs(x) > 1e-3 for pair in g for x in pair)
    check_grads(both, (1.0, 0.0), order=1, modes=["rev"], rtol=1e-6)


def test_probe_terms_add_up_and_the_figure_draws():
    from legoesm.ocean.freshwater import surface_water_heat_flux
    from scripts.plot.plot_coupled_water_heat import BARS, make_figure
    from scripts.validate.coupled_water_heat_budget import water_heat_terms
    rain, snow, evap = np.array([1e-4, 0.0]), np.array([0.0, 2e-5]), np.array([4e-5, 1e-5])
    sst, air = np.array([28.0, 0.5]), np.array([26.0, -8.0])
    t = water_heat_terms(rain, snow, evap, sst, air)
    np.testing.assert_allclose(sum(t.values()), np.asarray(surface_water_heat_flux(
        rain, snow, evap, sst, air, array_namespace=np)), rtol=1e-13)
    assert t["evap"][0] < 0 < t["rain"][0] and t["snow_sensible"][1] < 0 and t["fusion"][1] < 0
    lat, lon = np.meshgrid([-0.5, 0.5], [0.1, 3.0], indexing="ij")
    run = {"wet": np.ones((2, 2)), "lat": lat, "lon": lon, "map_ocean": lat,
           "sst_final": lon, "ts_day": np.arange(3.0),
           **{f"ts_{k}": np.arange(3.0) for k, _ in BARS}}
    assert len(make_figure(run, {**run, "sst_final": lat}, "synthetic").axes) == 6
