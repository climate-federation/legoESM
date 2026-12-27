"""Vertical mixing sees the heat flux that changes the surface temperature, not the heat that
evaporating water merely takes along (``OceanSurfaceForcing.q_water_dilution``).

Water evaporating at the surface temperature changes no temperature: the flux ``-E c SST`` and the
dilution ``+E SST`` cancel in the tracer step.  So a boundary-layer scheme must give the same
answer with and without that heat in ``q_net``.  Checked on every lane that turns ``q_net`` into a
surface buoyancy flux: explicit KPP, ePBL, implicit K profiles (lat-lon) and KPP on MPAS.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.coupler.ocean_forcing import add_surface_water_heat
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.physics.combined import OceanPhysicsConfig
from legoesm.ocean.physics.vertical_mixing.config import EPBLConfig, VerticalMixingConfig
from legoesm.ocean.physics.vertical_mixing.integration import make_vertical_mixing_physics
from legoesm.ocean.physics.vertical_mixing.k_profiles import compute_vertical_K_profiles
from legoesm.ocean.physics.vertical_mixing.mpas_integration import make_kpp_physics_mpas
from legoesm.ocean.state import OceanSurfaceForcing
from legoesm.ocean.vertical import create_ocean_z_star

jax.config.update("jax_enable_x64", True)

START = dict(T_water_init_C=20.0, T_deep=2.0, S_uniform=35.0)


def _lane(name):
    """(mixing as a function of the surface forcing, surface temperature)."""
    z = create_ocean_z_star(n_levels=8, H_max=1000.0, dz_surface=10.0, dz_deep=300.0)
    if name == "mpas_kpp":
        mesh = create_voronoi_mesh(subdivision_level=1)
        state = rest_state_mpas_ocean(mesh, z, H_max=1000.0, land_lat_threshold=85.0, **START)
        fn = make_kpp_physics_mpas(VerticalMixingConfig(scheme="kpp"))
        return lambda sf: fn(state, mesh, z, sf), state.T.data[..., 0]
    grid = create_latlon_grid(n_lat=8, n_lon=12)
    state = rest_state_latlon_cgrid_ocean(grid, z, **START)
    if name == "implicit_kpp":
        cfg = OceanPhysicsConfig(vertical_mixing=VerticalMixingConfig(scheme="kpp"))
        state = state._replace(u=state.u.replace(data=jnp.zeros_like(state.T.data)),   # cell centres
                               v=state.v.replace(data=jnp.zeros_like(state.T.data)))
        return (lambda sf: compute_vertical_K_profiles(state, z, sf, cfg)), state.T.data[..., 0]
    fn = make_vertical_mixing_physics(                 # ePBL only hands K to the implicit solve
        VerticalMixingConfig(scheme=name, epbl=EPBLConfig(dt_s=1200.0)), apply_diffusion=name != "epbl")
    return (lambda sf: fn(state, grid, z, sf)), state.T.data[..., 0]


@pytest.mark.parametrize("name", ["kpp", "epbl", "implicit_kpp", "mpas_kpp"])
def test_evaporation_at_the_surface_temperature_is_no_cooling(name):
    mix, sst = _lane(name)
    one = jnp.ones_like(sst)
    evap = 8e-5 * one
    dry = OceanSurfaceForcing(q_net=-60.0 * one, tau_x=0.05 * one, tau_y=0.0 * one, freshwater=-evap)
    fw = FreshwaterForcing(precip=0.0 * one, evap=evap, runoff=0.0 * one, ice_fw=0.0 * one)
    wet = add_surface_water_heat(dry, fw, precip_total=0.0 * one, precip_snow=0.0 * one,
                                 T_air_K=290.0 * one, ocean_sst_K=sst + constants.T_freeze)
    assert float(jnp.max(dry.q_net - wet.q_net)) > 5.0                       # W/m2
    leaves = lambda sf: [np.asarray(x) for x in jax.tree_util.tree_leaves(mix(sf))]
    a, b = leaves(dry), leaves(wet)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-18)
    blind = leaves(wet._replace(q_water_dilution=None))                      # the check can fail
    assert any(not np.allclose(x, y, rtol=1e-6, atol=1e-18) for x, y in zip(a, blind, strict=True))
