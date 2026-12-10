"""x64 budget closure of the differentiable coupled rollout (CLAUDE.md RULE 0).

Identity atmosphere step, so every atmospheric change is the surface exchange.
Each test asserts ``atmosphere change + what the surface received = 0`` to
round-off for water, momentum and energy (moist enthalpy + kinetic energy):

* slab ocean, cell-centred winds: the slab's water and momentum accumulators;
* slab ocean, C-grid winds (pole rows, unequal cell areas);
* 3-D ocean with land: the forcing handed to the ocean step, recorded.
"""

from __future__ import annotations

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
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.init_latlon_cgrid import (
    idealized_bathymetry_latlon_cgrid,
    rest_state_latlon_cgrid_ocean,
)
from legoesm.ocean.simple_ocean import SimpleOceanConfig, init_slab_state
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star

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
            sf.q_net, sf.tau_x, sf.tau_y, fw.precip, fw.evap,
        )
        return self.m._step_impl(st, dt, freshwater=fw, surface_forcing=sf)


def _atm_energy(atm, q_v, sigma, area):
    """Moist enthalpy + kinetic energy of the atmosphere only [J]."""
    slab = SimpleOceanConfig()
    carry = CoupledFunctionalCarry(
        atm_state=atm, ocean_state=init_slab_state((N_LAT, N_LON), T_sfc_init=0.0), q_v=q_v,
    )
    return coupled_total_energy(carry, sigma, area, area, slab)


def test_3d_ocean_rollout_closes_with_land_rain_and_friction_heat():
    grid = create_latlon_grid(n_lat=N_LAT, n_lon=N_LON)
    area = np.asarray(grid.area)
    a = jnp.asarray(area)
    sigma = create_sigma_coordinate(n_levels=N_LEV)
    z = create_ocean_z_star(n_levels=3, H_max=3000.0)
    H, mask = idealized_bathymetry_latlon_cgrid(grid, H_max=3000.0, land_lat_threshold=45.0)
    model = LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat(
        barotropic_solver="explicit_substep", n_barotropic_substeps=3,
        momentum_time_integrator="euler", pgf_scheme="smc03",
        implicit_vertical_mixing=True, A_h=2.0e4,
    ))
    ost = rest_state_latlon_cgrid_ocean(
        grid, z, T_water_init_C=16.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=mask, H_bathy_override=H,
    )
    model.prime_step_caches(ost)
    model._ensure_vertex_mask(ost)
    rec = _Recorder(model)
    step = make_coupled_functional_step(
        atm_step_fn=lambda s, _dt: s, sigma=sigma, atm_dt=DT, n_atm_substeps=1,
        ocean_model=rec, ocean_dt=DT, sw_down=200.0, lw_down=330.0, precip_total=PRECIP,
    )
    atm0 = _atm(False)
    q0 = jnp.full(atm0.T.shape, 0.008)
    c1 = integrate_coupled_functional(
        CoupledFunctionalCarry(atm_state=atm0, ocean_state=ost, q_v=q0), step,
        n_segments=1, checkpoint=False,
    )
    q_net, tx, ty, pr, ev = rec.log[-1]
    assert float(np.max(np.abs(pr))) > 0.0 and float(np.min(np.asarray(mask))) == 0.0

    dw, dmx, dmy = _water_and_momentum_change(atm0, q0, c1.atm_state, c1.q_v, sigma, a)
    ocean_water = np.sum(area * (pr - ev)) * DT
    assert _rel(dw + ocean_water, np.sum(area * pr) * DT) < 1e-12
    # The ocean core applies -tau (stress ON the atmosphere convention).
    assert _rel(dmx - np.sum(area * tx) * DT, np.sum(area * tx) * DT) < 1e-12
    assert _rel(dmy - np.sum(area * ty) * DT, np.sum(area * ty) * DT) < 1e-12

    # Ocean at rest: no work on the current, so all lost kinetic energy is heat.
    dE_atm = _atm_energy(c1.atm_state, c1.q_v, sigma, a) - _atm_energy(atm0, q0, sigma, a)
    turb_into_ocean = np.sum(area * q_net) * DT - float(jnp.sum(a * c1.net_rad_abs_int))
    assert _rel(dE_atm + turb_into_ocean, turb_into_ocean) < 1e-8
