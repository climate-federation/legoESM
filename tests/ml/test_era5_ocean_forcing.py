"""Direct tests of legoesm.training.era5_ocean_forcing: sign conventions of both modes, the
open-water scaling (stress/evaporation/heat scale with 1-A; precipitation/runoff full-cell)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.training import era5_ocean_forcing as F

jax.config.update("jax_enable_x64", True)
SHAPE = (4, 6)


def _day(**over):
    base = dict(u10=8.0, v10=0.0, t2m=290.0, d2m=285.0, msl=101300.0, sp=101300.0, ssrd=200.0,
                strd=350.0, tp=3e-8, sf=0.0, sshf=-20.0, slhf=-100.0, ssr=180.0, str=-50.0,
                ewss=0.1, nsss=-0.05, e=-4e-8)
    base.update(over)
    return np.stack([np.full(SHAPE, base[n]) for n in F.CHANNELS])


def _cfg():
    from legoesm.coupler.config import CouplerConfig
    return CouplerConfig(bulk_scheme="large_yeager", z_ref=10.0, z_t_atm=2.0, z_q_atm=2.0)


def _run(mode, ice=0.0, sst=20.0, **over):
    lat = jnp.deg2rad(jnp.linspace(-30, 30, SHAPE[0]))[:, None] * jnp.ones(SHAPE)
    lon = jnp.deg2rad(jnp.linspace(0, 300, SHAPE[1]))[None, :] * jnp.ones(SHAPE)
    return F.surface_forcing(mode, _day(**over), jnp.full(SHAPE, sst), jnp.full(SHAPE, 1e-5),
                             jnp.full(SHAPE, ice), jnp.ones(SHAPE), lat_rad=lat, lon_rad=lon,
                             day=10.5, ref_year=1995, coupler_cfg=_cfg())


def test_prescribed_signs_and_values():
    fw, sf = _run("prescribed")
    water = constants.rho_water * constants.c_sw * (3e-8 * (290.0 - constants.T_freeze) - 4e-8 * 20.0)
    np.testing.assert_allclose(sf.q_net, 180.0 - 50.0 - 20.0 - 100.0 + water)
    np.testing.assert_allclose(sf.tau_x, -0.1)          # coupler convention: stress on the air
    np.testing.assert_allclose(fw.evap, 4e-8 * constants.rho_water)   # positive up
    np.testing.assert_allclose(fw.precip, 3e-8 * constants.rho_water)


def test_bulk_stress_matches_coupler_sign_and_heat_loss():
    fw, sf = _run("bulk", sst=25.0)
    assert (np.asarray(sf.tau_x) < 0).all()             # eastward wind -> negative, as prescribed
    assert (np.asarray(fw.evap) > 0).all()
    fw2, sf2 = _run("bulk", sst=27.0)                    # warmer sea loses more heat
    assert (np.asarray(sf2.q_net) < np.asarray(sf.q_net)).all()


@pytest.mark.parametrize("mode", ["bulk", "prescribed"])
def test_full_ice_cover_scales_air_sea_fluxes_only(mode):
    fw, sf = _run(mode, ice=1.0)
    for x in (sf.tau_x, sf.tau_y, sf.sw_down, fw.evap):
        np.testing.assert_allclose(x, 0.0, atol=1e-12)
    np.testing.assert_allclose(          # what is left is the heat of the full-cell rain
        sf.q_net, fw.precip * constants.c_sw * (290.0 - constants.T_freeze), rtol=1e-12)
    np.testing.assert_allclose(fw.runoff, 1e-5)
    assert (np.asarray(fw.precip) > 0).all()


@pytest.mark.parametrize("mode", ["bulk", "prescribed"])
def test_water_heat_follows_the_water_the_ocean_receives(mode):
    """Snow and evaporation at 40 % ice: evaporation counts for the open 60 %, snow for the whole
    cell, each once.  Differences against the same day without snow isolate the snow's heat."""
    day = dict(ice=0.4, sst=1.0, t2m=268.0, d2m=265.0)
    fw, sf = _run(mode, tp=3e-8, sf=2e-8, **day)
    fw0, sf0 = _run(mode, tp=0.0, sf=0.0, **day)
    rho, air = constants.rho_water, 268.0 - constants.T_freeze
    np.testing.assert_allclose(sf.q_net - sf0.q_net, rho * (
        1e-8 * constants.c_sw * air + 2e-8 * (constants.c_pi * air - constants.L_f)), rtol=1e-9)
    if mode == "prescribed":
        np.testing.assert_allclose(
            sf0.q_net, 0.6 * (180.0 - 50.0 - 20.0 - 100.0 - 4e-8 * rho * constants.c_sw * 1.0))


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown forcing mode"):
        _run("jra55")


def test_bulk_water_is_what_the_latent_heat_evaporated():
    """Dividing the latent heat by a fixed L_v would lose about 2.5 % of the water at 25 degC."""
    from legoesm.coupler.coupler import ocean_tile_response
    from legoesm.coupler.ocean_forcing import open_water_bulk_forcing
    from legoesm.forcing.jra55_do import jra55_to_atm_surface
    from legoesm.thermo import latent_heat_vaporization
    slc = F.era5_to_slice(_day(), jnp.zeros(SHAPE))
    atm = jra55_to_atm_surface(slc, None, None, 0.0, cos_zenith=jnp.full(SHAPE, 0.5))
    sst = jnp.full(SHAPE, 298.15)
    fw, sf = open_water_bulk_forcing(atm, sst, slc.friver, _cfg())
    tile = ocean_tile_response(atm, sst, 0.0 * sst, 0.0 * sst, _cfg())
    np.testing.assert_allclose(fw.evap * latent_heat_vaporization(sst), tile.lhflx, rtol=1e-12)
    np.testing.assert_allclose(sf.q_net, atm.sw_down * (1.0 - tile.albedo) + atm.lw_down
                               - tile.lw_up - tile.shflx - tile.lhflx, rtol=1e-12)
