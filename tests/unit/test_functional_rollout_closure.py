"""x64 budget closure of the differentiable coupled rollout (CLAUDE.md RULE 0).

Identity atmosphere step, so every atmospheric change is the surface exchange.
Each test asserts ``atmosphere change + what the surface received = 0`` to
round-off for water, momentum and energy (moist enthalpy + kinetic energy):

* slab ocean, cell-centred winds: the slab's water and momentum accumulators;
* slab ocean, C-grid winds (pole rows, unequal cell areas);
* 3-D ocean with land and a surface current, same grid and cross grid: the
  forcing handed to the ocean step, recorded, and the heat the ocean gained,
  with the heat of its rain, snow and evaporation.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonHydrostaticState,
)
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.core.state import HydrostaticState
from legoesm.coupler.functional_rollout import (
    CoupledFunctionalCarry,
    coupled_total_energy,
    integrate_coupled_functional,
    make_coupled_functional_step,
)
from legoesm.coupler.grid_remap import make_grid_remapper
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.ocean.budgets import compute_boussinesq_total_energy
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.init_latlon_cgrid import (
    idealized_bathymetry_latlon_cgrid,
    rest_state_latlon_cgrid_ocean,
)
from legoesm.ocean.simple_ocean import SimpleOceanConfig, init_slab_state
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

from legoesm import constants

N_LAT, N_LON, N_LEV = 6, 12, 3
DT = 600.0
PRECIP = 1.0e-5


@pytest.fixture(autouse=True)
def _x64():
    prev_policy = get_policy()
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev_policy)
        jax.config.update("jax_enable_x64", prev)


def _atm(cgrid):
    T = jnp.full((N_LAT, N_LON, N_LEV), 285.0)
    ps = jnp.full((N_LAT, N_LON), 100500.0).at[:, ::2].set(99000.0)
    phis = jnp.zeros((N_LAT, N_LON))
    if cgrid:
        v = jnp.full((N_LAT + 1, N_LON, N_LEV), 3.0).at[0].set(0.0).at[-1].set(0.0)
        return CGridLatLonHydrostaticState(
            u=jnp.full((N_LAT, N_LON + 1, N_LEV), 6.0), v=v, T=T, p_s=ps, phis=phis,
        )
    return HydrostaticState(
        u=jnp.full((N_LAT, N_LON, N_LEV), 6.0), v=jnp.full((N_LAT, N_LON, N_LEV), 3.0),
        T=T, p_s=ps, phis=phis,
    )


def _water_and_momentum_change(atm0, q0, atm1, q1, sigma, area):
    """Atmospheric water and momentum change, from state differences (the
    surface exchange leaves p_s unchanged, so column masses are fixed)."""
    p_half = sigma.pressure_at_half(atm0.p_s)
    m = (p_half[..., 1:] - p_half[..., :-1]) / constants.g * area[..., None]
    du, dv = atm1.u - atm0.u, atm1.v - atm0.v
    if du.shape == m.shape:
        dmx, dmy = jnp.sum(m * du), jnp.sum(m * dv)
    else:
        m_u = 0.5 * (jnp.roll(m, 1, axis=1) + m)
        m_v = 0.5 * (m[:-1] + m[1:])
        dmx, dmy = jnp.sum(m_u * du[:, :-1]), jnp.sum(m_v * dv[1:-1])
    return jnp.sum(m * (q1 - q0)), dmx, dmy


def _rel(residual, scale):
    return abs(float(residual)) / abs(float(scale))


@pytest.mark.parametrize("cgrid", [False, True], ids=["centred", "cgrid"])
def test_slab_rollout_closes_water_momentum_and_total_energy(cgrid):
    grid = create_latlon_grid(n_lat=N_LAT, n_lon=N_LON)
    area = jnp.asarray(grid.area)
    sigma = create_sigma_coordinate(n_levels=N_LEV)
    slab_cfg = SimpleOceanConfig(mode="slab", h_mix=25.0)
    step = make_coupled_functional_step(
        atm_step_fn=lambda s, _dt: s, sigma=sigma, atm_dt=DT, n_atm_substeps=1,
        slab_ocean_config=slab_cfg, sw_down=200.0, lw_down=330.0,
        precip_total=PRECIP, atm_cell_area=area,
    )
    atm0 = _atm(cgrid)
    q0 = jnp.full(atm0.T.shape, 0.008)
    c0 = CoupledFunctionalCarry(
        atm_state=atm0, ocean_state=init_slab_state((N_LAT, N_LON), T_sfc_init=296.0), q_v=q0,
    )
    c1 = integrate_coupled_functional(c0, step, n_segments=3, checkpoint=True)

    dw, dmx, dmy = _water_and_momentum_change(atm0, q0, c1.atm_state, c1.q_v, sigma, area)
    slab_w = jnp.sum(area * c1.slab_water_int)
    slab_m = jnp.sum(area[None] * c1.slab_momentum_int, axis=(1, 2))
    assert _rel(dw + slab_w, slab_w) < 1e-12
    assert _rel(dmx + slab_m[0], slab_m[0]) < 1e-12
    assert _rel(dmy + slab_m[1], slab_m[1]) < 1e-12

    E0 = coupled_total_energy(c0, sigma, area, area, slab_cfg)
    E1 = coupled_total_energy(c1, sigma, area, area, slab_cfg)
    ext_in = jnp.sum(area * (c1.net_rad_abs_int + c1.freeze_int))
    assert _rel((E1 - E0) - ext_in, ext_in) < 1e-8


class _Recorder:
    """Ocean model wrapper that records the surface forcing of each ocean step."""

    def __init__(self, model):
        self.m = model
        self.config = model.config
        self.log = []

    def _step_impl(self, st, dt, *, freshwater, surface_forcing):
        sf, fw = surface_forcing, freshwater
        jax.debug.callback(
            lambda *a: self.log.append([np.asarray(x) for x in a]),
            sf.q_net, sf.tau_x, sf.tau_y, fw.precip, fw.evap, sf.q_water_dilution,
        )
        return self.m._step_impl(st, dt, freshwater=fw, surface_forcing=sf)


def _atm_energy(atm, q_v, sigma, area):
    """Moist enthalpy + kinetic energy of the atmosphere only [J]."""
    slab = SimpleOceanConfig()
    carry = CoupledFunctionalCarry(
        atm_state=atm, ocean_state=init_slab_state((N_LAT, N_LON), T_sfc_init=0.0), q_v=q_v,
    )
    return coupled_total_energy(carry, sigma, area, area, slab)


@pytest.mark.parametrize("ocean_friction_heat", [False, True], ids=["heat_alone", "with_motion"])
@pytest.mark.parametrize("cross_grid", [False, True], ids=["same_grid", "cross_grid"])
def test_3d_ocean_rollout_closes_with_land_rain_currents_and_friction_heat(
        cross_grid, ocean_friction_heat):
    a_grid = create_latlon_grid(n_lat=N_LAT, n_lon=N_LON)
    o_grid = create_latlon_grid(n_lat=8, n_lon=16) if cross_grid else a_grid
    a = jnp.asarray(a_grid.area)
    o_area = np.asarray(o_grid.area)
    sigma = create_sigma_coordinate(n_levels=N_LEV)
    z = create_ocean_z_star(n_levels=3, H_max=3000.0)
    H, mask = idealized_bathymetry_latlon_cgrid(o_grid, H_max=3000.0, land_lat_threshold=45.0)
    model = LatLonCGridOceanModel(o_grid, z, LatLonCGridOceanConfig.from_flat(
        barotropic_solver="explicit_substep", n_barotropic_substeps=3,
        momentum_time_integrator="euler", pgf_scheme="smc03",
        implicit_vertical_mixing=True, A_h=2.0e4, freshwater_closure="real_freshwater",
        frictional_heating=ocean_friction_heat,
    ))
    ost = rest_state_latlon_cgrid_ocean(
        o_grid, z, T_water_init_C=16.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=mask, H_bathy_override=H,
    )
    # A wet-only surface current, so the stress does work on the ocean and a
    # coastal atmosphere cell sees a partly-dry current.
    ost = ost._replace(
        u=ost.u.replace(data=ost.u.data.at[..., 0].set(0.3 * ost.u_mask.data)),
        v=ost.v.replace(data=ost.v.data.at[..., 0].set(-0.2 * ost.v_mask.data)),
    )
    model.prime_step_caches(ost)
    model._ensure_vertex_mask(ost)
    rec = _Recorder(model)
    kw = {}
    if cross_grid:
        remapper = make_grid_remapper(a_grid, o_grid)
        kw = dict(a2o_weights=remapper.a2o, o2a_weights=remapper.o2a)
    step = make_coupled_functional_step(
        atm_step_fn=lambda s, _dt: s, sigma=sigma, atm_dt=DT, n_atm_substeps=1,
        ocean_model=rec, ocean_dt=DT, sw_down=200.0, lw_down=330.0, precip_total=PRECIP,
        precip_snow=0.25 * PRECIP, **kw,
    )
    atm0 = _atm(False)
    q0 = jnp.full(atm0.T.shape, 0.008)
    c1 = integrate_coupled_functional(
        CoupledFunctionalCarry(atm_state=atm0, ocean_state=ost, q_v=q0), step,
        n_segments=1, checkpoint=False,
    )
    q_net, tx, ty, pr, ev, q_dil = rec.log[-1]
    assert float(np.max(np.abs(pr))) > 0.0 and float(np.min(np.asarray(mask))) == 0.0

    dw, dmx, dmy = _water_and_momentum_change(atm0, q0, c1.atm_state, c1.q_v, sigma, a)
    ocean_water = np.sum(o_area * (pr - ev)) * DT
    assert _rel(dw + ocean_water, np.sum(o_area * pr) * DT) < 1e-12
    # The ocean core applies -tau (stress ON the atmosphere convention).
    assert _rel(dmx - np.sum(o_area * tx) * DT, np.sum(o_area * tx) * DT) < 1e-12
    assert _rel(dmy - np.sum(o_area * ty) * DT, np.sum(o_area * ty) * DT) < 1e-12

    # Energy: atmospheric moist enthalpy + KE change, plus the turbulent heat
    # and the work the stress does on the time-centred cell-centre ocean current.
    u = 0.5 * (np.asarray(ost.u.data) + np.asarray(c1.ocean_state.u.data))[..., 0]
    v = 0.5 * (np.asarray(ost.v.data) + np.asarray(c1.ocean_state.v.data))[..., 0]
    u_c = 0.5 * (u[:, :-1] + u[:, 1:])
    v_c = 0.5 * (v[:-1] + v[1:])
    work_into_ocean = -np.sum(o_area * (tx * u_c + ty * v_c)) * DT
    assert abs(work_into_ocean) > 0.0
    dE_atm = _atm_energy(c1.atm_state, c1.q_v, sigma, a) - _atm_energy(atm0, q0, sigma, a)
    turb_into_ocean = np.sum(o_area * q_net) * DT - float(np.sum(o_area * c1.net_rad_abs_int))
    assert _rel(dE_atm + turb_into_ocean + work_into_ocean, turb_into_ocean) < 1e-8

    # The same closure with the heat the ocean itself gained instead of the flux it was sent,
    # and the size of the water's heat in it: a quarter of the rain is snow (issue #3157).
    def ocean_heat(st):
        h = np.asarray(compute_layer_thickness(st.eta.data, st.H_bathy.data, z))
        return np.sum(o_area[..., None] * np.asarray(st.land_mask.data)[..., None]
                      * constants.rho_ocean * constants.c_sw * h * np.asarray(st.T.data))
    dH = ocean_heat(c1.ocean_state) - ocean_heat(ost)
    rad = float(np.sum(o_area * c1.net_rad_abs_int))
    left = float(dE_atm) + dH + work_into_ocean - rad
    if ocean_friction_heat:
        # The ocean's heat also pays for its motion and for the lifting by mixing (1e-3 of
        # dH), so only heat plus mechanical energy closes.  The 2.9 % of the wind's work
        # left are 1.2 % potential energy that surface heat and water bring in themselves,
        # and 1.6 % mostly of the three thick layers: the lift is priced at each layer's
        # mid pressure, 1 % off here and 0.1 % with six (test_friction_heat.py is strict).
        def motion(st):
            e = compute_boussinesq_total_energy(
                st, z, grid_type="latlon", grid=o_grid, rho_0=float(model.config.rho_0),
                eos_fn=make_eos_fn(model.config.eos, model.config.eos_linear),
                g_val=float(model.config.g))
            return float(e.KE + e.PE_surface + e.PE_interior)
        gained = motion(c1.ocean_state) - motion(ost)
        assert abs(left) > 0.5 * abs(work_into_ocean)
        assert abs(left + gained - work_into_ocean) < 0.035 * abs(work_into_ocean)
    else:
        assert abs(left) < 1e-6 * abs(dH)
    sst_C, air_C = np.asarray(ost.T.data)[..., 0], 285.0 - constants.T_freeze
    water = (0.75 * pr * constants.c_sw * air_C - 0.25 * pr * constants.L_f
             + 0.25 * pr * constants.c_pi * min(air_C, 0.0) - ev * constants.c_sw * sst_C)
    assert abs(np.sum(o_area * water)) * DT > 1e-3 * abs(dH)     # seen by the checks above
    np.testing.assert_allclose(q_dil, (pr - ev) * constants.c_sw * sst_C, rtol=1e-12)


def test_a_tripole_ocean_is_refused():
    """Its ocean-to-atmosphere weights average wet cells, which keeps no flux integral."""
    model = SimpleNamespace(grid=SimpleNamespace(fold=SimpleNamespace(is_active=True)))
    with pytest.raises(NotImplementedError, match="tripole"):
        make_coupled_functional_step(
            atm_step_fn=lambda s, _dt: s, sigma=create_sigma_coordinate(n_levels=N_LEV),
            atm_dt=DT, n_atm_substeps=1, ocean_model=model)
