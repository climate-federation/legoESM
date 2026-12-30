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
from legoesm.land.canopy import solver
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.canopy.solver import CanopyForcingBundle, canopy_forward
from legoesm.land.multilayer_land import (
    MultiLayerLandConfig, init_multilayer_land_state, step_multilayer_land_with_diagnostics)
from legoesm.land.surface_scheme import TwoLeafCanopyConfig
from legoesm.thermo import latent_heat_sublimation, latent_heat_vaporization
from tests.land.unit.test_snow_latent_charged_heat import _two_leaf_step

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


def _bundle(**changes):
    return CanopyForcingBundle(**{k: jnp.asarray(v) for k, v in (_COLUMN | changes).items()})


def _ground(state=_STATE, **changes):
    c, bundle = CanopyConfig(), _bundle(**changes)
    return canopy_forward(
        state, bundle, c.LE_module, c.stomatal_model, "off", c.use_ta_for_photosynthesis,
        c.rh_cap_smoothing_width, c.zeta_cap_smoothing_width, c.most_n_iters,
        c.wet_supply_smoothing_width)


def test_snow_and_soil_evaporate_side_by_side():
    """At one state of the air: the soil's flux where there is no snow, the snow's without the soil's
    two brakes where there is nothing else, and between them the mean by area, each at its own
    latent heat."""
    soil, snow = _ground(), _ground(fStress_soil=1.0, r_soil_surface=0.0, lam_soil=_L_S)
    assert "LE_snow" not in soil and float(snow["LE_Soil"]) > 5.0 * float(soil["LE_Soil"]) > 0.0
    for cover in (0.0, 0.3, 1.0):
        both = _ground(ground_snow=cover, lam_snow=_L_S)
        of_snow, of_soil = cover * float(snow["LE_Soil"]), (1.0 - cover) * float(soil["LE_Soil"])
        np.testing.assert_allclose(float(both["LE_snow"]), of_snow, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(float(both["LE_Soil"]), of_snow + of_soil, rtol=1e-9)


@pytest.mark.parametrize("pores", [0.6, 0.0], ids=["moist soil", "dry soil"])
def test_the_fluxes_follow_the_snow_cover_smoothly(pores):
    """Both are straight lines in the cover, from the first flake on, also over soil that gives
    nothing."""
    whole = {part: float(_ground(ground_snow=1.0, lam_snow=_L_S)[part]) for part in ("LE_snow", "LE_Soil")}
    bare = {"LE_snow": 0.0, "LE_Soil": float(_ground(fStress_soil=pores)["LE_Soil"])}
    for part in whole:
        slope = jax.grad(lambda cover: _ground(ground_snow=cover, lam_snow=_L_S, fStress_soil=pores)[part])
        for cover in (0.0, 0.3, 1.0):
            np.testing.assert_allclose(float(slope(cover)), whole[part] - bare[part], rtol=1e-9)


def test_the_canopy_air_hands_on_the_vapour_of_leaves_snow_and_soil(monkeypatch):
    """The humidity of the canopy air is solved with the same path: what rises from it is the vapour of
    the leaves and the soil, and that of the snow by its own latent heat."""
    monkeypatch.setattr(solver, "_LM_RTOL", 1e-22)
    monkeypatch.setattr(solver, "_LM_ATOL", 1e-28)
    part = dict(ground_snow=0.4, lam_snow=_L_S)
    state, _, solved = solver.solve_canopy_closure_diag(_STATE, _bundle(**part), CanopyConfig(le_cap_mode="off"))[:3]
    f = {k: float(v) for k, v in _ground(state, **part).items()}
    given = ((f["LE_Sun"] + f["LE_Sh"] + f["LE_Soil"] - f["LE_snow"]) / _L_V + f["LE_snow"] / _L_S
             - f["condensation"])
    risen = _COLUMN["rhoa"] * (float(state[5]) - _COLUMN["q_atm"]) / f["raw_above"]
    assert bool(solved) and f["LE_snow"] > 1.0
    np.testing.assert_allclose(risen, given, rtol=1e-7)


def _step(series_resistance, swe, constant=False):
    """One hour of a leafless column over frozen soil at 262 K, its pores half full, with one of the
    two brakes on the soil's evaporation: a resistance in series, or a factor on its wetness."""
    scheme = TwoLeafCanopyConfig(implicit_ground_flux=False, constant_latent_heat=constant)
    config = MultiLayerLandConfig(
        surface_scheme=scheme, soil_evap_series_resistance=series_resistance)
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


@pytest.mark.parametrize("constant", [False, True])
def test_the_canopy_solves_with_the_latent_heat_the_pack_pays(constant, monkeypatch):
    """One kilogram of ice takes the same heat in the solve of the canopy air and in the pack, at the
    ground's temperature or, with ``constant_latent_heat``, at freezing."""
    L = constants.L_s if constant else _L_S
    seen, path = [], solver._ground_vapour_path

    def spy(raw_below, b):
        jax.debug.callback(lambda x: seen.append(np.asarray(x)), b.lam_snow)
        return path(raw_below, b)
    monkeypatch.setattr(solver, "_ground_vapour_path", spy)
    jax.clear_caches()                    # a compiled solve would not call the spy
    lost, flux = _step(True, 50.0, constant)
    jax.effects_barrier()
    jax.clear_caches()
    assert len(seen) > 2 and abs(constants.L_s / _L_S - 1.0) > 5e-4
    np.testing.assert_allclose(np.stack(seen), L, rtol=1e-12)
    np.testing.assert_allclose(lost, flux / L * 3600.0, rtol=1e-9)


def test_a_thin_layered_pack_pays_its_own_part():
    """3 mm in layers cover part of the ground.  The snow takes far more of the vapour than of the
    area; the pack loses exactly that as ice, and the air receives the sum of the two masses.
    The ground's is that of the end of the step, a little less than the solve's (#3349)."""
    _, [(old, new, response, surface)] = _two_leaf_step("layered", swe=3.0)
    T = float(old.T_soil[0, 0])
    L_v, L_s = float(latent_heat_vaporization(T)), float(latent_heat_sublimation(T))
    of_snow, of_ground, of_all = (float(x[0]) for x in (surface.LE_snow, surface.LE_soil, surface.lhflx))
    cover = (float(surface.L_soil[0]) - L_v) / (L_s - L_v)
    assert 0.05 < cover < 0.8 and of_all >= of_ground > 1.0                      # no dew
    assert of_snow > 1.2 * cover * of_ground
    np.testing.assert_allclose(float(old.snow_depth[0] - new.snow_depth[0]), of_snow / L_s * 1800.0, rtol=1e-9)
    np.testing.assert_allclose(float(response.surface_mass_flux[0]),
                               of_snow / L_s + (float(response.lhflx[0]) - of_snow) / L_v, rtol=1e-9)
    np.testing.assert_allclose(float(response.lhflx[0]), of_all, rtol=1e-6)
