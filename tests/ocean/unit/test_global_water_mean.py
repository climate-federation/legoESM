"""``normalize_freshwater`` balances ocean and ice together, restoring included.

NEMO 5.0.1, ``nn_fwb = 1`` with the default ``nn_fwb_voltype = 1``: sbcfwb.F90:234-238
takes ``snwice_fmass`` out of the mean, and sbc_ssr has added the restoring water to
``emp`` before (sbcmod.F90:513-515, sbcssr.F90:137).
"""
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.coupler.ocean_forcing import ice_mass_rate, omip_sea_ice_surface_forcing
from legoesm.ice.config import SeaIceConfig
from legoesm.ice.state import init_dynamic_ice_state
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

DT = 300.0


@pytest.fixture(autouse=True)
def _fp64():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _cgrid():
    from legoesm.grids.latlon import create_beta_plane_cgrid_geometry
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    g, z = create_beta_plane_cgrid_geometry(8, 8, dx_m=50e3, f0=1e-4, beta=0.0), create_ocean_z_star(3, H_max=300.0)
    cfg = LatLonCGridOceanConfig.from_flat(
        freshwater_closure="real_freshwater", normalize_freshwater=True,
        use_conservation_fixer=False, fix_salt=False, fix_volume=False,
        enable_runtime_checks=False, n_barotropic_substeps=20,
        frictional_heating=False)       # only the water may bring heat
    return LatLonCGridOceanModel(g, z, cfg), rest_state_latlon_cgrid_ocean(g, z, land_lat_threshold=90.0), cfg, z, g.area_T


def _mpas(closure="real_freshwater"):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    mesh, z = create_voronoi_mesh(2), create_ocean_z_star(4, H_max=400.0)
    cfg = MPASOceanConfig(freshwater_closure=closure, normalize_freshwater=True,
                          use_conservation_fixer=False, fix_volume=False,
                          # only the water may bring heat, at the surface temperature
                          # of the start: mixing would cool it within the step
                          frictional_heating=False, K_v=0.0)
    return MPASOceanModel(mesh, z, cfg), rest_state_mpas_ocean(mesh, z), cfg, z, mesh.areaCell


@pytest.mark.parametrize("term", ["ice", "restoring", "all"])
@pytest.mark.parametrize("core", [_cgrid, _mpas])
def test_ocean_and_ice_together_keep_their_water(core, term):
    model, st, cfg, z, area = core()
    w = np.asarray(area * st.land_mask.data)
    x = jnp.asarray(np.random.default_rng(0).random(w.shape))
    o = jnp.zeros(w.shape)
    rain, evap, rivers = (4e-5 * x, 1e-5 * (1 - x), 2e-5 * x) if term == "all" else (o, o, o)
    freeze = o if term == "restoring" else 3e-5 * x**2          # sea water that turns into ice
    snow = 1e-5 * x if term == "all" else o                     # falls on the ice and stays there
    rest = o if term == "ice" else 5e-5 * (x - 0.3)
    s1 = model.step(st, DT, freshwater=FreshwaterForcing(
        rain, evap, rivers, -freeze, rest, ice_mass_rate=freeze + snow))

    def total(s, tracer=1.0):
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z,
                                    min_water_column_m=cfg.min_water_column_m)
        return float(np.sum(w[..., None] * np.asarray(h * tracer)))

    def mean(f):
        return float(np.sum(w * np.asarray(f)) / w.sum())
    ocean = (total(s1) - total(st)) * cfg.rho_0 / w.sum() / DT  # kg/m2/s
    scale = 1e-5
    # the sea level follows the ice mass; ocean plus ice keep their water
    assert abs(ocean + mean(freeze + snow)) < 1e-6 * scale
    if term != "restoring":
        assert ocean < -0.5 * scale
    else:       # its mean is gone, the restoring itself is not
        wet = w > 0
        fresher = np.asarray(st.S.data - s1.S.data)[..., 0][wet]
        assert np.corrcoef(fresher, np.asarray(rest)[wet])[0, 1] > 0.9
    # no water brings salt; rivers, ice water and the removed mean bring the
    # surface temperature, rain, evaporation and restoring water nothing
    salt = (total(s1, s1.S.data) - total(st, st.S.data)) * cfg.rho_0 / w.sum() / DT
    assert abs(salt) < 1e-6 * scale * 35.0
    sst = np.asarray(st.T.data[..., 0])
    removed = mean(rain - evap + rivers - freeze + rest) + mean(freeze + snow)
    heat = (total(s1, s1.T.data) - total(st, st.T.data)) * cfg.rho_0 / w.sum() / DT
    assert abs(heat - mean((rivers - freeze - removed) * sst)) < 1e-5 * scale * np.abs(sst).max()


def test_the_virtual_salt_option_keeps_its_own_mean():
    """Its salt flux is normalised with the ice water and without the restoring."""
    model, st, cfg, _, area = _mpas("virtual_salt_flux")
    w = np.asarray(area * st.land_mask.data)
    x = jnp.asarray(np.random.default_rng(0).random(w.shape))
    freeze, rest = 3e-5 * x**2, 5e-5 * (x - 0.3)
    s1 = model.step(st, DT, freshwater=FreshwaterForcing(
        0 * x, 0 * x, 0 * x, -freeze, rest, ice_mass_rate=freeze))
    gained = np.sum(w * np.asarray(s1.eta.data - st.eta.data)) * cfg.rho_0 / w.sum() / DT
    np.testing.assert_allclose(gained, np.sum(w * np.asarray(rest)) / w.sum(), rtol=1e-6)


def test_ice_mass_rate_is_the_change_of_ice_snow_and_ponds():
    cfg = SeaIceConfig()
    old = init_dynamic_ice_state((2, 3))
    new = old._replace(**{k: getattr(old, k).replace(data=jnp.full((2, 3), v)) for k, v in dict(
        h_ice=2.0, concentration=0.5, h_snow=0.3, pond_area=0.2, pond_depth=0.1).items()})
    sea = jnp.asarray([[1.0, 1.0, 0.0]] * 2)
    new = new._replace(h_ice=new.h_ice.replace(data=jnp.where(sea > 0, 2.0, jnp.nan)))
    want = 0.5 * (2.0 * cfg.rho_ice + 0.3 * cfg.snow.rho_snow + 0.02 * constants.rho_water)
    np.testing.assert_allclose(ice_mass_rate(old, new, cfg, sea, 10.0), want / 10.0 * sea, rtol=1e-6)
    grad = jax.grad(lambda c: jnp.sum(ice_mass_rate(old, new._replace(
        concentration=new.concentration.replace(data=c)), cfg, sea, 10.0)))(new.concentration.data)
    np.testing.assert_allclose(grad, 2.0 * want / 10.0 * sea, rtol=1e-6)


def test_the_drivers_hand_over_the_ice_mass():
    from tests.unit.test_omip_sea_ice_coupling import SHAPE, _atm, _ice_state, _open_ocean_forcing
    sf, fw = _open_ocean_forcing()
    ice, cfg = _ice_state(conc=0.9, h_ice=1.0, T_ice=250.0), SeaIceConfig()
    new, fw, _ = omip_sea_ice_surface_forcing(
        ice_state=ice, ice_config=cfg, atm=_atm(240.0),
        ocean_sst_K=jnp.full(SHAPE, constants.T_freeze_ocean),
        open_ocean_sf=sf, open_ocean_fw=fw, dt=3600.0)
    grown = cfg.rho_ice * (new.h_ice.data * new.concentration.data
                           - ice.h_ice.data * ice.concentration.data) / 3600.0
    assert float(jnp.min(jnp.abs(grown))) > 0.0
    np.testing.assert_allclose(fw.ice_mass_rate, grown, rtol=1e-6)
    from scripts.run import run_omip_core2 as R
    assert "ice_mass_rate(\n                    _ice_before, ice_state," in inspect.getsource(R.main)
