"""Snow on the ground loses its vapour by the resistance of the air alone.

The soil holds its own vapour back by a surface resistance and by the humidity of its pores.  Until
2026-12-28 both also held back the snow lying on it, and frozen soil, which has little liquid water,
counted as dry: next to nothing left the snow (CLM5 has 20 s/m of soil resistance there).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.boundary_data.gap_fill import bare_canopy_params
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.canopy.solver import CanopyForcingBundle, canopy_forward
from legoesm.land.multilayer_land import (
    MultiLayerLandConfig, init_multilayer_land_state, step_multilayer_land_with_diagnostics)
from legoesm.land.surface_scheme import TwoLeafCanopyConfig
from legoesm.thermo import latent_heat_sublimation, latent_heat_vaporization

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 budgets; JAX_ENABLE_X64=1")

_COLD = 262.0
_L_V, _L_S = float(latent_heat_vaporization(_COLD)), float(latent_heat_sublimation(_COLD))
# A thin canopy over ground at 262 K in dry air at 265 K.
_COLUMN = dict(
    LAI=0.8, SZA=60.0, La=210.0, epsf=0.97, epss=0.96, fSun=0.6, APAR_Sun=150.0, APAR_Sh=40.0,
    Vcmax25_Sun=20.0, Vcmax25_Sh=15.0, Vcmax25_C4Sun=0.0, Vcmax25_C4Sh=0.0,
    ASW_Sun=50.0, ASW_Sh=15.0, ASW_Soil=60.0, Ts_bc=_COLD, Ca=400.0, Ps=9.8e4, Ta=265.0,
    lam=_L_V, Cp=constants.c_pd, rhoa=1.28, Tv_atm=265.1, q_atm=6.0e-4, m=9.0, b0=0.01,
    alf=0.3, TgC=5.0, fC4=0.0, fStress_soil=0.6, ur=4.0, CI=0.75, z0m=0.05, displa=0.3,
    z0=30.0, cv=0.0135, d_leaf=0.04, r_soil_surface=2400.0, fwet=0.0)
_STATE = jnp.asarray([264.5, 264.0, 280.0, 280.0, 264.0, 8.0e-4])   # leaves, CO2, canopy air


def _ground(state=_STATE, **changes):
    c = CanopyConfig()
    bundle = CanopyForcingBundle(**{k: jnp.asarray(v) for k, v in (_COLUMN | changes).items()})
    return canopy_forward(
        state, bundle, c.LE_module, c.stomatal_model, "off", c.use_ta_for_photosynthesis,
        c.rh_cap_smoothing_width, c.zeta_cap_smoothing_width, c.most_n_iters,
        c.wet_supply_smoothing_width)


def test_snow_and_soil_evaporate_side_by_side():
    """At one state of the air: the soil's flux where there is no snow, the snow's without the soil's
    two brakes where there is nothing else, and between them the mean by area, each at its own
    latent heat."""
    soil, snow = _ground(), _ground(fStress_soil=1.0, r_soil_surface=0.0, lam_soil=_L_S)
    assert soil["LE_snow"] is None and float(snow["LE_Soil"]) > 5.0 * float(soil["LE_Soil"]) > 0.0
    for cover in (0.0, 0.3, 1.0):
        both = _ground(ground_snow=cover, lam_snow=_L_S)
        of_snow, of_soil = cover * float(snow["LE_Soil"]), (1.0 - cover) * float(soil["LE_Soil"])
        np.testing.assert_allclose(float(both["LE_snow"]), of_snow, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(both["LE_Soil"]), of_snow + of_soil, rtol=1e-12)
        np.testing.assert_allclose(float(both["LE_Soil"] / both["L_ground"]),
                                   of_snow / _L_S + of_soil / _L_V, rtol=1e-12)


def test_the_flux_follows_the_snow_cover_smoothly():
    def flux(cover):
        return _ground(ground_snow=cover, lam_snow=_L_S)["LE_Soil"]
    slope = float(jax.grad(flux)(0.3))
    assert slope > 1.0
    np.testing.assert_allclose(float(flux(0.3 + 1e-4) - flux(0.3 - 1e-4)) / 2e-4, slope, rtol=1e-6)
    assert all(np.isfinite(float(jax.grad(flux)(cover))) for cover in (0.0, 1.0))


def _step(series_resistance, swe):
    """One hour of a leafless column over frozen soil at 262 K, its pores half full, with one of the
    two brakes on the soil's evaporation: a resistance in series, or a factor on its wetness."""
    config = MultiLayerLandConfig(surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
                                  soil_evap_series_resistance=series_resistance)
    config = config._replace(thermal=config.thermal._replace(enable_freeze_thaw=True))
    state = init_multilayer_land_state(1, config, T_init=_COLD)._replace(
        snow_depth=jnp.full(1, swe))
    o = jnp.ones(1)
    weather = AtmToSurface(
        sw_down=150.0 * o, lw_down=210.0 * o, precip_total=0.0 * o, precip_snow=0.0 * o,
        T_lowest=265.0 * o, q_lowest=6.0e-4 * o, u_lowest=5.0 * o, v_lowest=0.0 * o,
        p_lowest=9.8e4 * o, p_surface=9.8e4 * o, rho_lowest=1.28 * o, cos_zenith=0.4 * o,
        co2_ppmv=400.0 * o, has_radiation=o, has_precipitation=o)
    new, _, _, surface = step_multilayer_land_with_diagnostics(
        state, weather, config, 1.0, 3600.0, lat=jnp.full(1, 1.0),
        land_params=bare_canopy_params(1))
    return float(state.snow_depth[0] - new.snow_depth[0]), float(surface.LE_soil[0])


def test_the_soil_under_the_snow_does_not_hold_it_back():
    """Whatever brakes the soil, the snow on it loses the same ice, and all the vapour of the ground
    leaves as ice.  Without snow the frozen soil gives next to nothing."""
    (lost, flux), (lost_too, _) = _step(True, 50.0), _step(False, 50.0)
    np.testing.assert_allclose(lost, lost_too, rtol=1e-12)
    np.testing.assert_allclose(lost, flux / _L_S * 3600.0, rtol=1e-9)
    assert lost > 0.02                                                           # mm in the hour
    assert abs(_step(True, 0.0)[1]) < 0.01 * flux
