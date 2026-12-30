"""Heat of the rain, snow and evaporation over a sea that keeps no water (#3346, #3414).

Prescribed SST or slab: the water's store lies outside the model.  Its heat is what the 3-D
ocean would get, it reaches the air through the heat lower boundary, once, and with it air,
ground, river and outside sea close in every column.
"""
from __future__ import annotations

import glob
import os
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.coupler.ocean_forcing import prescribed_sea_water_heat  # noqa: E402
from tests.unit import test_rain_heat_from_air_to_river as land_case  # noqa: E402
from tests.unit.test_rain_heat_from_air_to_river import air  # noqa: E402,F401
from tests.unit.test_coupled_water_heat import DT as DT_O, _driver, _fp64, _weather  # noqa: E402,F401

DT, L_V, L_F, T0 = land_case.DT, constants.L_v, constants.L_f, constants.T_freeze  # latent-ok: reference energies of the air's book
CSW, CPI = constants.c_sw, constants.c_pi


# --- one step of air, land, river and outside sea -------------------------------------------
def _columns(air, f_land, T_air, q_air, rain, snow, times, sic=0.0,
             sst_C=(0.0, 0.0, 0.0)):
    """Gains [J/m2 of cell] of the air (its own T, q and wind) and of ground, river, sea and
    ice; ``times`` the sea's water heat is handed to the air."""
    from legoesm.atmosphere.physics.turbulence.clubb import (
        CLUBBConfig, init_clubb_moments, pack_clubb_moments)
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.integration import _make_mpas_turbulence
    model, mesh, sigma, s0 = air
    n = s0.T.data.shape[0]
    s0 = s0._replace(T=s0.T.replace(data=jnp.full_like(s0.T.data, T_air)), tracers={
        "q_v": s0.tracers["q_v"].replace(data=jnp.full_like(s0.T.data, q_air))})
    P, at = rain + snow, jnp.arange(n) % 3
    if f_land:      # warm and wet, dry, near saturation
        cfg, cells = land_case._CFG, np.arange(3)
        old = land_case._ground(cfg, cells, 0.0)
        new, r, _, d = land_case._land(old, s0.T.data[:3, -1], s0.tracers["q_v"].data[:3, -1], P, cfg, None)
        assert not np.asarray(d.held).any() and snow == 0.0
        ground = (land_case._ground_energy(new, cfg) - land_case._ground_energy(old, cfg)
                  + DT * d.runoff_heat - DT * (d.sw_net + d.lw_net + cfg.thermal.Q_geothermal))[at]
        r = jax.tree_util.tree_map(lambda x: x[at], r)
    else:
        z = jnp.zeros(n)
        ground, r = z, SimpleNamespace(T_sfc=z + T_air, shflx=z, lhflx=z, surface_mass_flux=z,
                                       frozen_mass_flux=z)
    sst = T0 + jnp.array(sst_C)[at]
    clubb = CLUBBConfig(prognostic=True)
    turb = _make_mpas_turbulence(TurbulenceConfig(scheme="clubb", clubb=clubb), DT,
                                 f_land=jnp.full(n, f_land))
    carry = SimpleNamespace(clubb_moments=pack_clubb_moments(init_clubb_moments(n, land_case.NLEV, clubb)))
    skin = jnp.full(n, 262.0)
    forcing = dict(T_sfc=r.T_sfc, T_sfc_ocean=(1.0 - sic) * sst + sic * skin,
                   shflx_land=r.shflx, lhflx_land=r.lhflx, evap_land=r.surface_mass_flux,
                   evap_land_frozen=r.frozen_mass_flux)
    if sic:
        forcing.update(sea_ice_frac=jnp.full(n, sic), T_sfc_ice=skin, T_sfc_water=sst)

    def run_turb(state, coord, heat, capacity=None):
        out = turb(state, mesh, coord, carry, forcing=dict(
            forcing, water_heat_hb=heat, **({} if capacity is None else {"rain_heat_capacity": capacity})))
        return out[0] if isinstance(out, tuple) else out
    flux = run_turb(s0, sigma, jnp.zeros(n))
    sea = 1.0 - f_land
    heat = prescribed_sea_water_heat(jnp.full(n, sea * P), jnp.full(n, sea * snow),
                                     flux.evap_ow.data, s0.T.data[:, -1], sst)
    capacity = jnp.full(n, sea * rain * CSW) + (f_land * d.rain_heat_capacity[at] if f_land else 0.0)

    def physics(on):
        def fn(state, mesh, coord, phys_state=None, forcing=None):
            out = run_turb(state, coord, times * heat, capacity)
            fall = constants.g / coord.layer_thickness_dp(state.p_s.data)[:, 3]
            raw = lambda x: getattr(x, "data", x) if not isinstance(x, jax.Array) else x  # noqa: E731
            dT = raw(out.dT_dt).at[:, 3].add((L_V * P + L_F * snow) / constants.c_pd * fall)
            dq = raw(out.tracer_tendencies["q_v"]).at[:, 3].add(-P * fall)
            tend = out._replace(dT_dt=state.T.replace(data=dT, name="dT"),
                                tracer_tendencies={"q_v": state.T.replace(data=dq, name="dq")})
            return tend if on else jax.tree_util.tree_map(jnp.zeros_like, tend)
        return fn

    def energy(s):
        dp = sigma.layer_thickness_dp(s.p_s.data)
        return ((constants.c_pd * (s.T.data - T0) + L_V * s.tracers["q_v"].data
                 + land_case.kinetic_energy_cell_3d(s.u.data, mesh)) * dp).sum(1) / constants.g
    dry, wet = (model.step(s0, DT, physics_fn=physics(on)) for on in (False, True))
    ice = 0.0 if flux.evap_frozen_sfc is None else flux.evap_frozen_sfc.data
    np.testing.assert_allclose((wet.p_s.data - dry.p_s.data) / constants.g,
                               DT * (flux.evap_sfc.data - P), rtol=0, atol=1e-9)
    # Written out: what sea and ice give through the fluxes, and their water's own heat.  Water
    # counts from liquid at 0 degC, ice from -L_f; sublimation takes its latent heat alone.
    gave = (flux.shflx_sfc.data + flux.lhflx_sfc.data - L_F * ice
            - f_land * (r.shflx + r.lhflx - L_F * r.frozen_mass_flux))
    air_C = T_air - T0
    water = (sea * (rain * CSW * air_C + snow * (CPI * min(air_C, 0.0) - L_F))
             - flux.evap_ow.data * CSW * (sst - T0))
    return SimpleNamespace(air=np.asarray(energy(wet) - energy(dry)),
                           land=np.asarray(f_land * ground), sea=np.asarray(DT * (water - gave)),
                           heat=np.asarray(DT * heat), evap=np.asarray(flux.evap_ow.data), flux=flux)


@pytest.mark.parametrize("name, case", [
    ("rain", dict(f_land=0.4, T_air=T0 + 25.0, q_air=0.008, rain=5.0e-3, snow=0.0,
                  sst_C=(5.0, 26.0, 29.0))),       # dew on the cold sea, evaporation from the warm one
    ("cold rain", dict(f_land=0.4, T_air=T0 + 8.0, q_air=0.006, rain=5.0e-3, snow=0.0,
                       sst_C=(1.0, 9.0, 12.0))),
    ("snow on sea and ice", dict(f_land=0.0, T_air=262.0, q_air=0.001, rain=0.0, snow=2.0e-3, sic=0.6,
                                 sst_C=(-1.7, -1.7, -1.5))),
])
def test_air_land_river_and_outside_sea_close_in_every_column(air, name, case):  # noqa: F811
    left = {}
    for times in (1.0, 0.0, 2.0):
        b = _columns(air, times=times, **case)
        left[times] = b.air + b.land + b.sea
    print(f"\n{name}: sea water heat {b.heat[:3].round(1)} J/m2; left over",
          {k: v[:3].round(4) for k, v in left.items()})
    np.testing.assert_allclose(left[1.0], 0.0, atol=2e-2)
    if not case.get("sic"):
        assert b.evap[0] < 0.0 < b.evap[2]          # dew and evaporation
    # left out or counted twice, the books miss it whole
    big = np.abs(b.heat)
    assert big.min() > 1.0
    np.testing.assert_allclose(left[0.0], -b.heat, atol=2e-2)
    np.testing.assert_allclose(left[2.0], b.heat, atol=2e-2)
    # told of as its own term, never as sensible heat
    np.testing.assert_allclose(np.asarray(b.flux.water_heat_sfc.data), 0.0, atol=0)


# --- the same heat as with an ocean that keeps its water --------------------------------------
def test_the_air_gets_the_same_from_a_prescribed_sea_a_slab_and_the_3d_ocean():
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    d, _, _, _, wet = _driver("owned")
    _, f = _weather(d)
    aux = {k: v * wet for k, v in d._atm._carry_aux.items()}      # nothing falls beside the sea
    d._atm._carry_aux = aux
    forcing = SimpleNamespace(precip_total=f["rain"] + f["snow"], precip_snow=f["snow"], T_lowest=f["T"])
    sst = d._ocean_surface_KuvC()[0]
    CoupledESMDriver._step_ocean(d, forcing, DT_O)
    ocean = np.asarray(d._atm_water_heat)
    np.testing.assert_allclose(np.asarray(d._atm_rain_capacity), CSW * wet * np.asarray(f["rain"]),
                               rtol=1e-12, atol=1e-15)      # the rain's share, told the air beside it
    alone = prescribed_sea_water_heat(
        wet * forcing.precip_total, wet * f["snow"], aux["seg_evap_ow"], f["T"], sst)
    np.testing.assert_allclose(np.asarray(alone), ocean, rtol=1e-12, atol=1e-12)
    assert np.abs(ocean).max() > 1.0

    seen = {}
    d._is_dynamic_ocean, d._ocean_model, d._atm_water_heat = False, None, None
    d._ocean_state = SimpleNamespace(T_sfc=SimpleNamespace(data=sst))
    d._ocean_step = lambda st, atm, dt, **k: seen.update(k) or (st, sst, 0 * sst, 0 * sst)
    d._owned_slab_surface_flux = lambda: "its own"
    CoupledESMDriver._step_ocean(d, forcing, DT_O)
    np.testing.assert_allclose(np.asarray(d._atm_water_heat), ocean, rtol=1e-12, atol=1e-12)
    assert seen["surface_flux"] == "its own"        # the slab's heat budget is as before


def test_zero_point_and_gradients():
    """Liquid water at 0 degC brings nothing, melting is not charged to the air, and what
    comes and goes at one temperature cancels."""
    q = lambda *a: float(prescribed_sea_water_heat(*map(jnp.asarray, a)))  # noqa: E731
    assert q(1e-4, 0.0, 1e-4, T0, T0) == 0.0 and q(1e-4, 1e-4, 0.0, T0, T0) == 0.0
    assert abs(q(1e-4, 0.0, 1e-4, 300.0, 300.0)) < 1e-12
    np.testing.assert_allclose(q(1e-4, 0.0, 0.0, T0 + 20, 300.0), -1e-4 * CSW * 20, rtol=1e-12)
    np.testing.assert_allclose(q(0.0, 0.0, 1e-4, 280.0, T0 + 20), 1e-4 * CSW * 20, rtol=1e-12)
    np.testing.assert_allclose(q(1e-4, 1e-4, 0.0, T0 - 10, 280.0), 1e-4 * CPI * 10, rtol=1e-12)

    def f(rain, snow, evap, T, sst):     # in g/m2/s, so that all slopes are of order one
        return jnp.sum(prescribed_sea_water_heat(1e-3 * (rain + snow), 1e-3 * snow, 1e-3 * evap, T, sst))
    at = (jnp.array([0.2, 0.1]), jnp.array([0.1, 0.2]), jnp.array([0.05, -0.02]),
          jnp.array([285.0, 262.0]), jnp.array([290.0, 272.0]))
    check_grads(f, at, order=1, modes=["fwd", "rev"], rtol=1e-6)
    dry = jax.grad(f, argnums=(0, 1, 2, 3, 4))(*(jnp.zeros(2),) * 3, *at[3:])
    assert all(np.isfinite(np.asarray(g)).all() for g in dry)


def test_gradient_through_the_column():
    """d(column heating)/d(SST) with evaporation, its heat and the turbulence in the chain."""
    from tests.unit.test_column_lane_handback import _mpas_case, _turb
    from tests.unit.test_coupled_water_heat import _column_heat
    case = _mpas_case()
    _, sigma, state, n = case
    z = jnp.zeros(n)

    def heat(sst):
        f = dict(T_sfc=z + sst, T_sfc_ocean=z + sst, shflx_land=z, lhflx_land=z, evap_land=z)
        ev = _turb(np.zeros(n), dict(f, water_heat_hb=z), case).evap_ow.data
        q = prescribed_sea_water_heat(z + 2e-3, z, ev, state.T.data[:, -1], z + sst)
        out = _turb(np.zeros(n), dict(f, water_heat_hb=q), case)
        return out, q
    dp = jnp.diff(sigma.pressure_at_half(state.p_s.data), axis=-1)
    total = lambda sst, i: jnp.mean(  # noqa: E731
        (constants.c_pd * heat(sst)[0].dT_dt.data * dp).sum(-1) / constants.g if i else heat(sst)[1])
    for i in (0, 1):
        check_grads(lambda s: total(s, i), (300.5,), order=1, modes=["rev"], rtol=1e-5, eps=1e-4)
        assert abs(float(jax.grad(total)(300.5, i))) > 1e-3
    out, q = heat(300.5)
    np.testing.assert_allclose(np.asarray(out.water_heat_sfc.data), np.asarray(q), rtol=1e-14)
    assert np.isfinite(_column_heat(out, sigma, state.p_s.data)).all()


# --- the AMIP driver ----------------------------------------------------------------------------
@pytest.mark.usefixtures("allow_version_drift")
def test_the_driver_hands_on_the_last_steps_heat_and_restarts_bit_for_bit(monkeypatch, tmp_path):
    """Every step books the heat of the step before; two steps, a checkpoint and two more are
    four steps bit for bit, and are not when the checkpoint lost the field."""
    from legoesm.coupler import ocean_forcing
    from legoesm.driver.model_driver import _sfc_diag_slot
    from tests.unit.test_mpas_multilayer_land_port import (
        _LS_KW, _build_driver, _patch_land_loaders, FOUR_STEPS_DAYS, TWO_STEPS_DAYS)
    _patch_land_loaders(monkeypatch)
    seen, real = [], ocean_forcing.prescribed_sea_water_heat

    def spy(*a):
        out = real(*a)
        jax.debug.callback(lambda *x: seen.append([np.asarray(v) for v in x]), *a, out, ordered=True)
        return out
    monkeypatch.setattr(ocean_forcing, "prescribed_sea_water_heat", spy)

    def run(name, days, ckpt=None):
        d = _build_driver(str(tmp_path / name), days, **_LS_KW, microphysics="kessler")
        at = {} if ckpt is None else dict(zip(("start_step", "start_day"), d.load_checkpoint(ckpt)))
        seen.clear()
        assert d.run(**at) == "COMPLETED"
        jax.effects_barrier()
        return d, [list(s) for s in seen], np.asarray(d.model._sfc_diag[_sfc_diag_slot("water_heat_sfc")].data)
    whole, calls, booked = run("c", FOUR_STEPS_DAYS)
    assert len(calls) == 4
    np.testing.assert_array_equal(booked, calls[2][-1])     # step 4 took what step 3 left
    precip, snow, evap, T_air, sst, out = calls[-1]
    diag = whole.model._sfc_diag
    np.testing.assert_array_equal(evap, np.asarray(diag[_sfc_diag_slot("evap_ow")].data))
    np.testing.assert_allclose(precip, 0.5 * np.asarray(diag[2].data), rtol=1e-14)   # half land
    np.testing.assert_array_equal(T_air, np.asarray(whole.state.T.data[:, -1]))
    assert np.abs(out).max() > 1e-3 and np.abs(evap).max() > 0.0       # a calm, dry start

    # the turbulence is told the rain's heat capacity flux, sea and land
    window = whole._land_window
    np.testing.assert_allclose(np.asarray(window["land_held_sea_rain"]), CSW * (precip - snow), rtol=1e-12)
    assert "land_held_rain" in window

    run("a", TWO_STEPS_DAYS)
    ckpt = sorted(glob.glob(os.path.join(str(tmp_path / "a"), "checkpoint_day_*.npz")))[-1]
    old = str(tmp_path / "old_checkpoint_day_0000.npz")
    with np.load(ckpt) as z:
        assert np.abs(z["land_held_sea_water_heat"]).max() > 0.0
        np.savez(old, **{k: z[k] for k in z.files if k != "land_held_sea_water_heat"})
    again, _, _ = run("b", TWO_STEPS_DAYS, ckpt)
    np.testing.assert_array_equal(np.asarray(again.state.T.data), np.asarray(whole.state.T.data))
    lost, _, _ = run("o", TWO_STEPS_DAYS, old)
    assert np.abs(np.asarray(lost.state.T.data) - np.asarray(whole.state.T.data)).max() > 0.0
