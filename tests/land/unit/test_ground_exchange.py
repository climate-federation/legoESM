"""CLM5's evaporation and heat exchange of the ground under the two-leaf canopy
(``MultiLayerLandConfig.ground_exchange = "clm5"``).

The dry surface layer itself is checked against the Fortran in
``test_clm_ml_soil_resistance_sl14``; here its input (the top 2 cm of our thinner
layers, with ice), the exchange weight, and the land step that uses both.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.land import multilayer_land
from legoesm.land.canopy.stability import (
    compute_aerodynamics, compute_below_canopy_resistance, snowy_ground_roughness)
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.multilayer_land import (
    dry_layer_evap_resistance, init_multilayer_land_state,
    step_multilayer_land_with_diagnostics)
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.land.soil_thermal import compute_heat_capacity
from legoesm.land.surface_scheme import SimpleSEBConfig
from tests.land.unit.test_canopy_snow import _cfg, _forcing, _N, _params

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 numbers; JAX_ENABLE_X64=1")

_GRID = make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0))
_CH = SoilHydraulicsConfig(retention_curve="clapp_hornberger", theta_sat=0.45,
                           psi_sat=-0.3, b_ch=6.0)
# water of the top three layers, liquid share of it, temperature [K]
_SOILS = {"dry": ((0.05, 0.07, 0.09), 1.0, 300.0), "moist": ((0.20, 0.22, 0.25), 1.0, 295.0),
          "wet": ((0.44, 0.45, 0.45), 1.0, 285.0), "part frozen": ((0.30, 0.30, 0.30), 0.4, 272.5),
          "frozen, full": ((0.44, 0.44, 0.44), 0.05, 260.0),
          # inside the smoothing band of the ice-free pore floor (0.01)
          "ice floor": ((0.44 * 0.917 / 0.995,) * 3, 0.005, 250.0)}
# default smoothing against CLM5's hard min / max, relative (measured 2026-12-28)
_GAPS = {"ice floor": 0.00014663184771257498}          # exact outside the switches' bands


def _columns(name):
    top, liquid, T = _SOILS[name]
    theta = jnp.concatenate([jnp.asarray(top), jnp.full(7, 0.3)])[None]
    return theta, liquid * theta, jnp.full_like(theta, T)


def _by_hand(name):
    """SurfaceResistanceMod.F90:92-116 on the thickness-weighted top 2 cm."""
    theta, liq, T = (np.asarray(x)[0] for x in _columns(name))
    z = np.asarray(_GRID.z_interface)
    w = np.clip(np.minimum(z[1:], 0.02) - z[:-1], 0.0, None) / 0.02
    assert abs(w.sum() - 1.0) < 1e-12 and (w[:3] > 0.1).all()     # three thin layers share it
    watsat, b, liquid, ice = 0.45, 6.0, w @ liq, w @ (theta - liq) * 1000.0 / 917.0
    eff = max(0.01, watsat - min(watsat, ice))
    aird = watsat * (300.0 / 1.0e7) ** (1.0 / b)
    d0 = 2.12e-5 * (T[0] / constants.T_freeze) ** 1.75
    eps = watsat - aird
    dg = eps * d0 * (eps / watsat) ** (3.0 / max(3.0, b))
    dsl = 15.0 * max(0.001, 0.8 * eff - liquid) / max(0.001, 0.8 * watsat - aird)
    return min(1.0e6, min(max(dsl, 0.0), 200.0) / (dg * eps * 1.0e3) + 20.0)


@pytest.mark.parametrize("name", _SOILS)
def test_dry_layer_of_the_top_two_centimetres(name):
    """CLM5's numbers at the hard limit; the default's recorded gap (RULE 5)."""
    args = (*_columns(name), _GRID, _CH)
    ref = _by_hand(name)
    hard = float(dry_layer_evap_resistance(*args, 0.0)[0])
    np.testing.assert_allclose(hard, ref, rtol=1e-12)
    single = dry_layer_evap_resistance(*(x.astype(jnp.float32) for x in args[:3]), *args[3:])
    np.testing.assert_allclose(float(single[0]), float(dry_layer_evap_resistance(*args)[0]), rtol=2e-3)
    gap = float(dry_layer_evap_resistance(*args)[0]) / ref - 1.0
    np.testing.assert_allclose(gap, _GAPS.get(name, 0.0), rtol=1e-6, atol=1e-12)


def test_dry_layer_gradients():
    """Water, its liquid share and temperature move the resistance, also where the
    soil is almost full of ice."""
    def r(theta1, liquid, T):
        theta = jnp.concatenate([theta1 * jnp.ones(3), jnp.full(7, 0.3)])[None]
        return dry_layer_evap_resistance(theta, liquid * theta, jnp.full_like(theta, T),
                                         _GRID, _CH)[0]
    for x in ((0.12, 1.0, 300.0), (0.30, 0.4, 272.5)):
        check_grads(r, tuple(map(jnp.asarray, x)), order=1, modes=["rev"], rtol=1e-6)
        assert all(abs(float(g)) > 1e-6 for g in jax.grad(r, (0, 1, 2))(*map(jnp.asarray, x)))


def test_exchange_weight_is_clm5s():
    """CanopyFluxesMod.F90:802-827 by hand; without the weight, the old formula."""
    u, area = jnp.asarray([0.1, 0.4, 0.8]), jnp.asarray([0.0, 1.5, 6.0])
    csoilb = 0.4 / (0.13 * (0.01 * np.asarray(u) / 1.5e-5) ** 0.45)
    w = np.exp(-np.asarray(area))
    ref = 1.0 / ((csoilb * w + 0.004 * (1.0 - w)) * np.asarray(u))
    got, _ = compute_below_canopy_resistance(u, 1.0, area, bare_weight=jnp.exp(-area))
    np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-12)
    old, _ = compute_below_canopy_resistance(u, 0.8, area)
    np.testing.assert_array_equal(np.asarray(old), np.asarray(compute_below_canopy_resistance(
        u, 0.8, area, bare_weight=jnp.exp(-0.5 * 0.8 * area))[0]))
    assert float(got[2] / old[2]) > 2.0          # dense canopy: far weaker than before


# snow [kg/m2]: the default's roughness length over CLM5's, minus 1 (measured 2026-12-28)
_SNOW_GAPS = {0.0: 0.0, 0.01: 3.1079179171300026, 1.0: 0.6904702884282041, 5.0: 0.009662215044879963, 100.0: 0.0}


@pytest.mark.parametrize("swe", _SNOW_GAPS)
def test_snow_makes_the_ground_smoother(swe):
    """CLM5's 0.0024 m from the first flake on at the hard limit, 0.01 m without snow; the
    default's recorded gap (RULE 5) and its gradient."""
    ref, x = (0.0024 if swe > 0.0 else 0.01), jnp.asarray([swe])
    assert float(snowy_ground_roughness(x, 0.0)[0]) == pytest.approx(ref, rel=1e-12)
    np.testing.assert_allclose(float(snowy_ground_roughness(x, 1.0)[0]) / ref - 1.0, _SNOW_GAPS[swe],
                               rtol=1e-6, atol=1e-12)
    if swe < 50.0:                                            # at the first flake too
        check_grads(lambda y: snowy_ground_roughness(y, 1.0), (x,), order=1, modes=["rev"], rtol=1e-6)
        assert float(jax.grad(lambda y: snowy_ground_roughness(y, 1.0)[0])(x)[0]) < 0.0


def test_the_roughness_of_the_ground_enters_canopy_and_below():
    """CanopyFluxesMod.F90:672-675 and 802-822 by hand with the roughness of snow."""
    hc, area, z = np.asarray([17.0, 0.5]), np.asarray([1.2, 0.3]), 0.0024
    egvf = (1.0 - np.exp(-area)) / (1.0 - np.exp(-2.0))
    z0, d = compute_aerodynamics(*map(jnp.asarray, (hc, area)), jnp.full(2, 0.055), jnp.full(2, 0.67),
                                 z0mg=jnp.full(2, z))
    np.testing.assert_allclose(z0, np.exp(egvf * np.log(0.055 * hc) + (1.0 - egvf) * np.log(z)), rtol=1e-12)
    np.testing.assert_allclose(d, 0.67 * hc * egvf, rtol=1e-12)
    # plants of 0.1 m: smooth in the snow beneath them, also where its roughness passes theirs
    short = lambda swe: compute_aerodynamics(jnp.full(1, 0.1), jnp.ones(1), jnp.full(1, 0.05), jnp.full(1, 0.67),   # noqa: E731
                                             z0mg=snowy_ground_roughness(swe, 1.0))[0]
    for swe in (0.3, 0.66, 0.67, 2.0):
        slope = float(jax.jacfwd(short)(jnp.asarray([swe]))[0, 0] / short(jnp.asarray([swe]))[0])
        want = np.log(0.24) * np.exp(-swe) * (1.0 - (1.0 - np.exp(-1.0)) / (1.0 - np.exp(-2.0)))
        assert slope == pytest.approx(want, rel=1e-10)
    u = jnp.asarray([0.2, 0.7])
    got, _ = compute_below_canopy_resistance(u, 1.0, jnp.asarray(area), z0mg=jnp.full(2, z),
                                             bare_weight=jnp.exp(-jnp.asarray(area)))
    bare = 0.4 / (0.13 * (z * np.asarray(u) / 1.5e-5) ** 0.45)
    np.testing.assert_allclose(got, 1.0 / ((bare * np.exp(-area) + 0.004 * (1.0 - np.exp(-area)))
                                           * np.asarray(u)), rtol=1e-12)


def test_snow_is_saturated_whatever_the_soil_beneath(monkeypatch):
    """Deep snow over dry and over moist frozen soil gives off the same vapour (dry soil's
    pores used to hold the snow's back); without snow, under trees, 12 % less.  The dry layer's own
    resistance, which CLM5 leaves under snow, is held fixed."""
    monkeypatch.setattr(multilayer_land, "dry_layer_evap_resistance", lambda *a: jnp.full(_N, 50.0))
    f = _forcing((268.0, 268.0, 268.0))._replace(
        precip_total=jnp.zeros(_N), precip_snow=jnp.zeros(_N), sw_down=jnp.full(_N, 300.0))
    cfg, step = _land("clm5")
    vapour = {}
    for snow in (200.0, 0.0):
        for theta in (0.08, 0.35):                # at the dry limit of this soil, and moist
            s = init_multilayer_land_state(_N, cfg, T_init=268.0, theta_init=theta)._replace(
                snow_depth=jnp.full(_N, snow))
            vapour[snow, theta] = np.asarray(step(s, f)[3].LE_soil)
    np.testing.assert_allclose(vapour[200.0, 0.08], vapour[200.0, 0.35], rtol=0.02)
    assert (vapour[200.0, 0.08] > 1.0).all()
    assert (vapour[0.0, 0.08] < 0.95 * vapour[0.0, 0.35])[:2].all(), vapour


def heat_gain(s, s2, cfg):
    """Heat a snow-free soil column gained in a step [J/m2]."""
    C = compute_heat_capacity(s2.theta_soil, cfg.hydraulics, cfg.thermal)
    return np.asarray(jnp.sum(C * make_soil_grid(cfg.soil_grid).dz * (s2.T_soil - s.T_soil), -1))


def _land(exchange, **kw):
    cfg = _cfg(node=True)._replace(ground_exchange=exchange, **kw)
    return cfg, jax.jit(lambda s, f: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.full(_N, 0.5), land_params=_params()))


def test_land_step_closes_and_evaporates_less_from_the_ground():
    """Snow-free moist soil under two spruces and on bare ground, eight warm steps:
    water closes, the energy of the surface and of the soil column closes, and the
    ground under the trees loses less water than with the old exchange."""
    f = _forcing((295.0, 290.0, 295.0))._replace(
        precip_total=jnp.zeros(_N), precip_snow=jnp.zeros(_N), sw_down=jnp.full(_N, 600.0),
        lw_down=jnp.full(_N, 350.0), q_lowest=jnp.full(_N, 0.006))
    lost = {}
    for ex in ("sellers", "clm5"):
        cfg, step = _land(ex)
        dz = make_soil_grid(cfg.soil_grid).dz
        water = lambda s: (jnp.sum(dz * s.theta_soil, -1) + s.surface_water) * constants.rho_water \
            + s.snow_depth + s.W_canopy_snow
        s = init_multilayer_land_state(_N, cfg, T_init=290.0)
        total = 0.0
        for _ in range(8):
            s2, r, _, so = step(s, f)
            assert int(np.asarray(so.n_held).sum()) == 0
            res = water(s2) - water(s) + (r.surface_mass_flux + s2.runoff_surface
                                          + s2.runoff_subsurface) * 1800.0
            np.testing.assert_allclose(np.asarray(res), 0.0, atol=1e-9)
            rn = so.sw_net + so.lw_net
            np.testing.assert_allclose(np.asarray(so.shflx + so.lhflx + so.G_soil), np.asarray(rn), rtol=0, atol=1e-6)
            np.testing.assert_allclose(heat_gain(s, s2, cfg), np.asarray(
                rn - r.shflx - r.lhflx + cfg.thermal.Q_geothermal) * 1800.0, rtol=0, atol=1e-3)
            total, s = total + np.asarray(so.LE_soil), s2
        lost[ex] = total / 8
    assert (lost["clm5"][:2] < 0.5 * lost["sellers"][:2]).all(), lost
    assert (lost["clm5"] > 1.0).all(), lost


def test_unknown_or_unsupported_choices_are_refused():
    f = _forcing((280.0,) * _N)
    cfg, _ = _land("clm5")
    s = init_multilayer_land_state(_N, cfg, T_init=280.0)
    step = lambda c, lp: step_multilayer_land_with_diagnostics(
        s, f, c, 1.0, 1800.0, lat=jnp.full(_N, 0.5), land_params=lp)
    with pytest.raises(ValueError, match="Unknown MultiLayerLandConfig.ground_exchange"):
        step(cfg._replace(ground_exchange="clm4"), _params())
    with pytest.raises(ValueError, match="ground_exchange='clm5' is implemented only"):
        step(cfg, _params()._replace(SAI_dom=None))
    plain = MultiLayerLandConfig(surface_scheme=SimpleSEBConfig(), ground_exchange="clm5")
    with pytest.raises(ValueError, match="ground_exchange='clm5' is implemented only"):
        step_multilayer_land_with_diagnostics(
            init_multilayer_land_state(_N, plain, T_init=280.0), f, plain, 1.0, 1800.0,
            lat=jnp.full(_N, 0.5), land_params=_params())
