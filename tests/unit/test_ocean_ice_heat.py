"""Ocean plus sea ice keep their heat and water when ice forms and melts (#3434).

The ice counts its energy from liquid water at 0 degC and hands the heat to the ocean in
``q_net`` (the zero-layer ice ``L_f`` per kg; SI3 also the heat of the water itself,
``hfx_thd``).  So its water, ``ice_fw``, may bring no heat of its own.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.core.coupling_fields import AtmToSurface  # noqa: E402
from legoesm.coupler.ocean_forcing import ocean_heat_capacity  # noqa: E402
from legoesm.ice import SeaIceConfig, init_dynamic_ice_state, step_sea_ice  # noqa: E402
from legoesm.ice.bitz_lipscomb import (  # noqa: E402
    SI3ColumnArrays,
    SI3SurfaceForcing,
    si3_column_step_arrays,
)
from legoesm.ice.config import BrineConfig  # noqa: E402
from legoesm.ice.constants_config import IceConstantsConfig  # noqa: E402
from legoesm.ocean.freshwater import FreshwaterForcing  # noqa: E402
from legoesm.ocean.state import OceanSurfaceForcing  # noqa: E402
from legoesm.ocean.vertical import compute_layer_thickness  # noqa: E402

DT = 300.0


@pytest.fixture(autouse=True)
def _fp64():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(prev)


def _ocean(grid):
    """``(model, state, cell areas)`` of a small ocean with the default freshwater option."""
    # frictional_heating off: vertical mixing pays for the water it lifts with heat (1.2 W/m2
    # in the melting MPAS case, KPP in a coarse stratified column), which is not the ice water's
    off = dict(freshwater_closure="virtual_salt_flux", use_conservation_fixer=False,
               normalize_freshwater=False, frictional_heating=False)
    if grid == "mpas":
        from tests.coupler.unit.test_mpas_dynamic_ocean import _build_mpas_driver
        d, mesh = _build_mpas_driver()
        m = d._ocean_model
        return type(m)(mesh, m.z_coord, m.config._replace(**off)), d._ocean_state, mesh.areaCell
    if grid == "tripole":
        from tests.coupler.unit.test_tripole_dynamic_ocean import TestTripoleDynamicOcean
        d = TestTripoleDynamicOcean()._build()
        m, state, area = d._ocean_model, d._ocean_state, d._ocean_grid.grid_area
    else:
        from legoesm.grids.latlon import create_latlon_grid
        from tests.unit.test_coupled_water_heat import _ocean as build
        g = create_latlon_grid(8)
        m, state, _, _ = build(g, False)
        area = g.grid_area
    return type(m)(m.grid, m.z_coord, m.config.replace_flat(**off)), state, area


def _zero_layer(process, one):
    """One ice step under still air at the freezing point: the ice gets no heat from above.
    Gains of the ice [J/m2, kg/m2], then flux [W/m2] and water [kg/m2/s] into the ocean."""
    cfg = SeaIceConfig(dynamics="none", n_categories=1, brine=BrineConfig(enabled=True),
                       lead_freeze_source="nemo_qlead")
    Tf, z = cfg.T_freeze_ocean, 0.0 * one
    ice = init_dynamic_ice_state(one.shape, S_ice_init=0.0)
    ice = ice._replace(**{k: getattr(ice, k).replace(data=v * one) for k, v in
                          (("h_ice", 1.0), ("concentration", 0.5), ("T_ice", Tf))})
    air = AtmToSurface(
        sw_down=z, lw_down=constants.sigma_sb * Tf**4 * one, precip_total=z, precip_snow=z,
        T_lowest=Tf * one, q_lowest=3e-3 * one, u_lowest=z, v_lowest=z, p_lowest=1e5 * one,
        p_surface=1e5 * one, rho_lowest=1.3 * one, cos_zenith=z, co2_ppmv=400.0 * one,
        has_radiation=one, has_precipitation=z, z_lowest=10.0 * one)
    new, out = step_sea_ice(ice, air, (Tf + 2.0 * (process == "melt")) * one, z, z, cfg, 0.0, DT,
                            q_open_top=-200.0 * (process == "freeze") * one, ocean_dz_top_m=10.0)
    mass = cfg.rho_ice * (new.h_ice.data * new.concentration.data - 0.5 * one)
    return -cfg.L_f * mass, mass, -out.ocean_heat_extraction, out.freshwater_flux


def _si3(process, one):
    """The same from one column of the SI3 port, with the sum NEMO hands its ocean
    (``qt_oce_ai``, iceupdate.F90:138-147; no driver couples this ice yet)."""
    c, z = IceConstantsConfig(), jnp.zeros(1)
    S, T, Tm = 5.0, -5.0, -5.0 * IceConstantsConfig().liquidus_slope
    e = c.rho_ice * (c.c_ice * (Tm - T) + c.latent_fusion * (1.0 - Tm / T) - c.c_ocean * Tm)
    ice = SI3ColumnArrays(
        concentration=z + 0.5, h_ice=z + 1.0, h_snow=z, T_surface=z + constants.T_freeze + T,
        e_ice=jnp.full((1, 3), e), e_snow=jnp.zeros((1, 3)), S_bulk=z + S,
        S_layers=jnp.full((1, 3), S), age_volume=z)
    air = SI3SurfaceForcing(**{k: z for k in SI3SurfaceForcing._fields})._replace(
        t_bottom=z + constants.T_freeze - 1.8, sss=z + 34.0, sst=z - 1.8, sst_m=z - 1.8,
        qsb_ice_bottom=z + 400.0 * (process == "melt"),
        qlead=z - 100.0 * DT * (process == "freeze"))
    out = si3_column_step_arrays(ice, air, DT, c)
    f, new = out.fluxes, out.exit
    melt_energy = lambda s: s.concentration * s.h_ice * jnp.mean(s.e_ice, axis=-1)  # noqa: E731
    heat = (f.hfx_thd + f.hfx_res + f.hfx_sub + f.hfx_spr - f.hfx_sum - f.hfx_bom
            - f.hfx_bog - f.hfx_dif - f.hfx_opw - f.hfx_snw)
    water = f.wfx_bog + f.wfx_bom + f.wfx_res + f.wfx_sni + f.wfx_sum + f.wfx_opw
    mass = c.rho_ice * (new.concentration * new.h_ice - 0.5)
    return tuple(x[0] * one for x in (melt_energy(ice) - melt_energy(new), mass, heat, water))


@pytest.mark.parametrize("process", ["freeze", "melt"])
@pytest.mark.parametrize("ice", [_zero_layer, _si3], ids=["zero_layer", "si3"])
@pytest.mark.parametrize("grid", ["latlon", "tripole", "mpas"])
def test_ocean_and_ice_together_keep_their_heat_and_water(grid, ice, process):
    model, state, area = _ocean(grid)
    wet = jnp.asarray(state.land_mask.data)
    area = np.asarray(area * wet)
    ice_heat, ice_mass, flux, water = (np.asarray(x * wet) for x in ice(process, jnp.ones(wet.shape)))
    z = jnp.zeros(wet.shape)
    new = model.step(state, DT, surface_forcing=OceanSurfaceForcing(
        q_net=jnp.asarray(flux), sw_down=z, tau_x=z, tau_y=z),
        freshwater=FreshwaterForcing(precip=z, evap=z, runoff=z, ice_fw=jnp.asarray(water)))

    def content(s, tracer):
        h = np.asarray(compute_layer_thickness(s.eta.data, s.H_bathy.data, model.z_coord))
        return model.config.rho_0 * np.sum(area[..., None] * h * tracer)
    cp = ocean_heat_capacity(model.config)
    heat = cp * (content(new, np.asarray(new.T.data)) - content(state, np.asarray(state.T.data)))
    mass = content(new, 1.0) - content(state, 1.0)

    moved = np.sum(area * np.abs(ice_mass))
    assert moved > 1e-2 * area.sum()                    # kg/m2: the ice did change
    assert np.sign(np.sum(ice_mass)) == (1 if process == "freeze" else -1)
    assert abs(mass + np.sum(area * ice_mass)) < 1e-6 * moved
    # ice water at the surface temperature would add cp * SST per kg
    warm = np.sum(area * np.abs(ice_mass) * np.abs(np.asarray(state.T.data)[..., 0]))
    assert warm > 0.5 * moved
    assert abs(heat + np.sum(area * ice_heat)) < 1e-3 * cp * moved
