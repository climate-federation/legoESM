"""The largest plant types of a cell, each with its own two-leaf canopy over the cell's one
soil, snow and leaf water (``CanopyConfig.n_plant_types``), with CLM5's plant constants."""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land import multilayer_land
from legoesm.land.boundary_data import make_step_land_params_updater
from legoesm.land.boundary_data._internals import plant_lookup_arrays
from legoesm.land.boundary_data.step_updater import (
    _largest_types, apply_canopy_updater, precompute_canopy_updater, slice_canopy_updater)
from legoesm.land.canopy.interception import CanopySnowConfig, InterceptionConfig
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, land_skin_temperature, seed_snow_layers,
    step_multilayer_land_with_diagnostics)
from legoesm.land.snow_column import (
    CLM5_LAYERS, SnowColumnConfig, SnowColumnState, column_enthalpy)
from legoesm.land.soil_grid import make_soil_grid
from legoesm.land.soil_thermal import SoilThermalConfig, soil_layer_enthalpy
from legoesm.surface_albedo import snow_cover_fraction
from legoesm.thermo import latent_heat_sublimation, latent_heat_vaporization
from legoesm.land.surface_scheme import TwoLeafCanopyConfig, patch_mosaic
from legoesm.land.surface_scheme.patch_mosaic import (
    compute_plant_type_fluxes, flat_plant_types)
from tests.land.boundary_data.test_land_inputs import _gsd
from tests.land.unit.test_canopy_snow import _forcing, _N
from tests.land.unit.test_ground_exchange import heat_gain

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 budgets; JAX_ENABLE_X64=1")

_BARE, _SPRUCE, _TROPICAL, _ARCTIC, _C4, _CROP = 0, 2, 4, 12, 14, 15
_LEAVES = {_SPRUCE: (3.0, 1.0, 17.0, 8.5), _TROPICAL: (5.0, 0.8, 30.0, 1.0),      # leaf, stem area,
           _ARCTIC: (1.0, 0.4, 0.5, 0.0), _C4: (1.5, 0.5, 0.6, 0.0), _CROP: (3.0, 0.3, 0.6, 0.0)}  # top, bottom
_ROOTS = {"root_depth": np.linspace(0.2, 1.8, 17), "theta_wp": np.linspace(0.05, 0.12, 17),
          "theta_fc": np.linspace(0.25, 0.33, 17)}


def _surface(cover=({_SPRUCE: 0.5, _ARCTIC: 0.3, _BARE: 0.2}, {_C4: 0.4, _TROPICAL: 0.6}, {_CROP: 1.0})):
    """Three cells: spruce, arctic grass and bare ground; tropical trees and C4 grass; crops."""
    n = len(cover)
    frac = np.zeros((1, n, 17))
    for c, shares in enumerate(cover):
        for k, v in shares.items():
            frac[0, c, k] = v
    m = np.zeros((4, 12, n, 17))
    for k, v in _LEAVES.items():
        m[..., k] = np.asarray(v)[:, None, None]
    one = jnp.ones((1, n))
    return _gsd(n)._replace(
        pft_frac=jnp.asarray(frac), soil_color=jnp.full(n, 10), f_land=one, f_lake=0 * one, f_glacier=0 * one,
        **{f"{k}_monthly": jnp.asarray(m[i]) for i, k in enumerate(("lai", "sai", "htop", "hbot"))})


def _scheme(n, **kw):
    return TwoLeafCanopyConfig(n_plant_types=n, plant_constants="clm5", stomatal_model="medlyn_clm",
                               stress_b0=False, **kw)


def _lp(n, surface=None, **kw):
    update = make_step_land_params_updater(surface or _surface(), _scheme(n, **kw), plant_types=True,
                                           pft_root_params=_ROOTS)
    return update(jnp.full(_N, 0.2), jnp.asarray(196.0), jnp.asarray(2015.0))[0]


def _cfg(n, **kw):
    """The options of the CAM6-like deck."""
    return MultiLayerLandConfig(
        snow_albedo_feedback=True, canopy_snow_masking=True, canopy_two_stream_albedo=True,
        albedo_by_band=True, thermal=SoilThermalConfig(snow_insulation=True), ground_exchange="clm5",
        canopy_snow=CanopySnowConfig(), interception=InterceptionConfig(),
        surface_scheme=_scheme(n, **{"sw_scheme": "clm5", **kw}))


@lru_cache(maxsize=None)
def _step(n, max_iters=60):
    cfg = _cfg(n, max_iters=max_iters)
    return cfg, jax.jit(lambda s, f, lp: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp))


_DAY = _forcing((288.0, 300.0, 295.0))._replace(
    sw_down=jnp.full(_N, 600.0), lw_down=jnp.full(_N, 370.0), q_lowest=jnp.asarray([0.006, 0.014, 0.008]),
    cos_zenith=jnp.full(_N, 0.7), precip_snow=jnp.zeros(_N), precip_total=jnp.full(_N, 2.0e-4))
_COLD = _forcing((262.0, 271.0, 274.5))


# --- the parameters ----------------------------------------------------------------------------------------------

def test_largest_types_and_their_shares():
    f = np.zeros((3, 17))
    f[0, [2, 5, 9]], f[1, [3, 8]], f[2, 0] = (0.2, 0.5, 0.3), (0.5, 0.5), 1.0
    top, share = map(np.asarray, _largest_types(f, 2))
    np.testing.assert_array_equal(top, [[5, 9], [3, 8], [0, 0]])                    # ties: the lower index
    np.testing.assert_allclose(share, [[0.625, 0.375], [0.5, 0.5], [1.0, 0.0]])


def test_every_type_gets_the_parameters_of_a_cell_it_has_to_itself():
    lp, lut = _lp(3), plant_lookup_arrays("clm5")
    assert lp.tiles.share.shape == (_N, 3)
    np.testing.assert_allclose(lp.tiles.share, [[0.5, 0.3, 0.2], [0.6, 0.4, 0.0], [1.0, 0.0, 0.0]], rtol=1e-6)
    want = ((_SPRUCE, _ARCTIC, _BARE), (_TROPICAL, _C4), (_CROP,))
    for c, types in enumerate(want):
        for k, t in enumerate(types):
            alone = _lp(1, _surface([{t: 1.0}] * _N))
            assert alone.tiles is None
            for name, x in lp.tiles.params._asdict().items():
                if x is not None:
                    np.testing.assert_allclose(x[c, k], getattr(alone, name)[c], rtol=1e-12, err_msg=name)
            p = jax.tree.map(lambda x: float(x[c, k]), lp.tiles.params)
            assert p.root_depth == pytest.approx(_ROOTS["root_depth"][t])
            assert (p.Vcmax25_C3_leaf, p.Vcmax25_C4_leaf) == (lut["vc3"][t], lut["vc4"][t])
            assert p.m_C3 == p.m_C4 == lut["slope"][t] and p.b0_C3 == p.b0_C4 == 1.0e-4
    np.testing.assert_allclose(lp.LAI, [0.5 * 3 + 0.3 * 1, 0.6 * 5 + 0.4 * 1.5, 3.0], rtol=1e-6)
    np.testing.assert_allclose(lp.SAI_dom, [0.5 * 1 + 0.3 * 0.4, 0.6 * 0.8 + 0.4 * 0.5, 0.3], rtol=1e-6)


@pytest.mark.parametrize("constants", ["calibrated", "clm5"])
def test_leaf_capacity_factor_acts_on_either_set_of_constants(constants):
    factor = tuple(np.linspace(0.5, 2.1, 17)); plain, scaled = (plant_lookup_arrays(constants, f) for f in (None, factor))
    for k in plain:
        np.testing.assert_array_equal(scaled[k], plain[k] * (np.asarray(factor) if k in ("vc3", "vc4") else 1.0))
    if constants == "clm5":                      # and reaches every type's canopy, and the dominant type's
        kw, f = dict(vcmax25_scale_per_pft=factor), np.asarray(factor)
        for name, c, types in (("Vcmax25_C3_leaf", 0, [_SPRUCE, _ARCTIC]), ("Vcmax25_C4_leaf", 1, [_TROPICAL, _C4])):
            a, b = (getattr(_lp(3, **k).tiles.params, name)[c, :2] for k in (kw, {}))
            np.testing.assert_allclose(a, b * f[types], rtol=1e-6)
            assert float(b[1]) > 0.0
        np.testing.assert_allclose(_lp(1, **kw).Vcmax25_C3_leaf, _lp(1).Vcmax25_C3_leaf * f[[_SPRUCE, _TROPICAL, _CROP]], rtol=1e-6)


def test_types_survive_packing_of_the_land_columns():
    pre, idx = (precompute_canopy_updater(_surface(), pft_root_params=_ROOTS, plant_types=True, n_plant_types=3),
                np.array([2, 0, 0]))
    at = lambda p, m: apply_canopy_updater(p, jnp.full(m, 0.2), jnp.asarray(40.0), jnp.asarray(2015.0))[0]
    whole, packed = at(pre, _N), at(slice_canopy_updater(pre, idx), 3)
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(np.asarray(a)[idx], b), whole.tiles, packed.tiles)


# --- the land step -----------------------------------------------------------------------------------------------

def _store(cfg):
    dz = make_soil_grid(cfg.soil_grid).dz
    return lambda s: ((jnp.sum(dz * s.theta_soil, -1) + s.surface_water) * constants.rho_water
                      + s.snow_depth + s.W_canopy_snow + s.W_canopy)


def _start(cfg, T, snow=0.0, leaf_water=0.0):
    return init_multilayer_land_state(_N, cfg, T_init=T)._replace(snow_depth=jnp.full(_N, snow), W_canopy=jnp.full(_N, leaf_water))


@pytest.mark.parametrize("max_iters", [60, 1])
@pytest.mark.parametrize("weather", ["wet leaves", "snow", "one type without usable water"])
def test_water_and_energy_close(weather, max_iters):
    """Eight steps; with one Newton iteration no canopy is solved and the fallback has to close.
    What a type transpires that its roots cannot draw leaves as sensible heat."""
    cfg, step = _step(3, max_iters)
    f, s = ((_COLD, _start(cfg, 270.0, snow=40.0)) if weather == "snow"
            else (_DAY, _start(cfg, 290.0, leaf_water=0.05)))
    water, lp, wet, solved = _store(cfg), _lp(3), 0.0, True
    if weather == "one type without usable water":
        p = lp.tiles.params
        lp = lp._replace(tiles=lp.tiles._replace(params=p._replace(
            theta_wp=p.theta_wp.at[:, 0].set(0.5), theta_fc=p.theta_fc.at[:, 0].set(0.6),
            b0_C3=p.b0_C3.at[:, 0].set(0.05))))
    for _ in range(8):
        s2, r, _, so = step(s, f, lp)
        res = water(s2) - water(s) + (r.surface_mass_flux + s2.runoff_surface + s2.runoff_subsurface
                                      - f.precip_total) * 1800.0
        np.testing.assert_allclose(np.asarray(res), 0.0, atol=1e-9)
        held = np.asarray(so.n_held)
        np.testing.assert_allclose(np.asarray(so.shflx + so.lhflx + so.G_soil)[held == 0],
                                   np.asarray(so.sw_net + so.lw_net)[held == 0], rtol=0, atol=1e-6)
        if weather != "snow":                            # all of it is in the soil
            np.testing.assert_allclose(heat_gain(s, s2, cfg)[held == 0], np.asarray(
                so.sw_net + so.lw_net - r.shflx - r.lhflx + cfg.thermal.Q_geothermal)[held == 0] * 1800.0,
                rtol=0, atol=1e-3)
        assert (np.asarray(s2.W_canopy) >= 0.0).all() and s2.canopy_x.shape == (_N, 18)
        wet, solved, s = wet + np.asarray(so.LE_wet_canopy), solved and bool(np.asarray(so.converged).all()), s2
    assert solved is (max_iters == 60)
    if weather == "wet leaves" and max_iters == 60:
        assert (wet > 1.0).all()
    if weather == "one type without usable water":            # it did lose water it could not draw
        assert (np.asarray(so.lhflx - r.lhflx) > 0.5).any(), np.asarray(so.lhflx - r.lhflx)


def _snowy(n=3, firn=(False, False, False)):
    """The deck's land with CLM5-like snow layers and brightness; ``firn`` marks ice sheets."""
    return _cfg(n)._replace(
        thermal=SoilThermalConfig(enable_freeze_thaw=True, firn_ground=jnp.asarray(firn)),
        snow_scheme="layered", snow_column=SnowColumnConfig(albedo="snicar", **CLM5_LAYERS))


def _layers(s):
    return SnowColumnState(s.snow_ice_layers, s.snow_liq_layers, s.snow_T_layers, s.snow_rho_layers)


@pytest.mark.parametrize("ground, heat", [("clm5", "shared"), ("sellers", "shared"), ("clm5", "own"), ("sellers", "own")])
@pytest.mark.parametrize("weather", ["cold", "melting", "rain"])
def test_water_and_energy_close_with_snow_layers(weather, ground, heat):
    """RULE 0 with everything on: three plant types, snow and rain on their leaves, trees
    that hide the ground's snow, five snow layers, soil that freezes, and an ice sheet
    whose snow takes no part in the heat conduction (third cell).  Water to 1e-9 kg/m2,
    snow plus soil heat to 1e-3 J/m2 per step."""
    cfg, lp = _snowy(firn=(False, False, True))._replace(ground_exchange=ground, snow_ground_heat=heat), _lp(3)
    f = {"cold": _COLD,
         "melting": _DAY._replace(T_lowest=jnp.asarray([279.0, 277.0, 278.0]), q_lowest=jnp.full(_N, 0.005),
                                  precip_total=jnp.zeros(_N)),
         "rain": _DAY._replace(T_lowest=jnp.asarray([276.0, 275.0, 275.5]), q_lowest=jnp.full(_N, 0.0045),
                               sw_down=jnp.full(_N, 60.0), precip_total=jnp.full(_N, 8.0e-4))}[weather]
    s = seed_snow_layers(_start(cfg, 268.0, snow=60.0, leaf_water=0.02), cfg)
    s = s._replace(W_canopy_snow=jnp.asarray([4.0, 0.0, 0.0]))
    step = jax.jit(lambda s: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp))
    water, dz, q_geo = _store(cfg), make_soil_grid(cfg.soil_grid).dz, cfg.thermal.Q_geothermal
    heat = lambda x: soil_layer_enthalpy(x.T_soil, x.theta_soil, dz, cfg.hydraulics, cfg.thermal)
    first = s
    for _ in range(12):
        s2, r, _, so = step(s)
        assert int(np.asarray(so.n_held).sum()) == 0
        np.testing.assert_allclose(np.asarray(s2.snow_ice_layers + s2.snow_liq_layers).sum(-1), s2.snow_depth, rtol=1e-12)
        res = water(s2) - water(s) + (r.surface_mass_flux + s2.runoff_surface + s2.runoff_subsurface
                                      - f.precip_total) * 1800.0
        np.testing.assert_allclose(np.asarray(res), 0.0, atol=1e-9)
        moved = constants.rho_water * constants.L_f * dz * (s2.theta_soil - s.theta_soil)
        gain = (column_enthalpy(_layers(s2)) - column_enthalpy(_layers(s)) + jnp.sum(heat(s2) - heat(s) - moved, -1))
        np.testing.assert_allclose(np.asarray(gain), np.asarray(
            1800.0 * (so.snow_ground_heat_applied + q_geo) + so.snow_advected_heat), rtol=0, atol=1e-3)
        # what the surface absorbed went into the air and the ground, on the ice sheet also into melt
        left = np.asarray(so.sw_net + so.lw_net - r.shflx - r.lhflx - so.snow_ground_heat_applied)
        np.testing.assert_allclose(left[:2], 0.0, atol=1e-6)
        if weather == "melting":                       # no snowfall: what the ice sheet lost beside vapour
            L_v, L_s = (float(g(s.T_soil[2, 0])) for g in (latent_heat_vaporization, latent_heat_sublimation))
            frost = (L_v * r.surface_mass_flux[2] - r.lhflx[2]) / (L_s - L_v)
            assert left[2] * 1800.0 / constants.L_f == pytest.approx(
                float(s.snow_depth[2] - s2.snow_depth[2] + 1800.0 * frost), rel=1e-6, abs=1e-6)
        s = s2
    # a restart hands the atmosphere the snow's surface, over the ice sheet the firn's
    cover = np.asarray(snow_cover_fraction(s.snow_depth, cfg.land_albedo)) * [1.0, 1.0, 0.0]
    np.testing.assert_allclose(land_skin_temperature(s, cfg), cover * np.minimum(s.snow_T_layers[:, 0],
                               constants.T_freeze) + (1.0 - cover) * s.T_soil[:, 0], rtol=1e-12)
    np.testing.assert_allclose(s.snow_T_layers[2], constants.T_freeze, rtol=0, atol=1e-9)     # the ice sheet's: no heat
    melted = np.asarray(first.snow_depth - s.snow_depth + s.snow_liq_layers.sum(-1))   # drained or held
    if weather == "cold":
        assert float(s.snow_T_layers[0, 0]) < constants.T_freeze - 3.0
    if weather == "melting":
        assert (melted > 4.0).all(), melted


def test_gradient_through_the_snow_layers_with_everything_on():
    """d(snow and soil surface temperature, snow mass)/d(snow on the ground, snow on the leaves,
    sunlight [100 W/m2], water on the ground [cm]), snow, bare soil and water with their own heat,
    the third cell an ice sheet: finite, not zero, and equal to a central difference."""
    cfg = _snowy(firn=(False, False, True))._replace(snow_ground_heat="own", surface_water_scheme="clm5")
    lp = _lp(3)._replace(saturated_area=jnp.full(_N, 0.1), topographic_slope_deg=jnp.full(_N, 0.5))
    base = seed_snow_layers(_start(cfg, 266.0, snow=30.0), cfg)
    sunny = _COLD._replace(sw_down=jnp.full(_N, 200.0), cos_zenith=jnp.full(_N, 0.5))

    @jax.jit
    def out(x):
        s = base._replace(snow_ice_layers=base.snow_ice_layers + 0.2 * x[0], snow_depth=base.snow_depth + x[0],
                          W_canopy_snow=jnp.asarray([4.0, 3.0, 1.0]) + x[1], surface_water=0.01 * (1.0 + x[3]) * jnp.ones(_N))
        new = step_multilayer_land_with_diagnostics(s, sunny._replace(sw_down=sunny.sw_down + 100.0 * x[2]), cfg, 1.0,
                                                    1800.0, lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp)[0]
        return jnp.sum(new.snow_T_layers[:, 0]) + jnp.sum(new.T_soil[:, 0]) + jnp.sum(new.snow_depth)

    g, h = np.asarray(jax.jit(jax.grad(out))(jnp.zeros(4))), 1.0e-3
    fd = np.asarray([(out(h * e) - out(-h * e)) / (2 * h) for e in jnp.eye(4)])
    assert np.isfinite(g).all() and (np.abs(g) > 1e-6).all(), g
    np.testing.assert_allclose(g, fd, rtol=1e-3)


def test_identical_types_are_one_type():
    lp1 = _lp(1, _surface([{_SPRUCE: 1.0}, {_TROPICAL: 1.0}, {_CROP: 1.0}]))
    share = jnp.asarray([[0.2, 0.3, 0.5]] * _N)
    own = {f: jnp.stack([x] * 3, 1) for f, x in lp1._asdict().items()
           if x is not None and f not in ("tiles", "plant_types", "ice_sheet")}
    lp3 = lp1._replace(tiles=_lp(3).tiles._replace(
        share=share, params=type(lp1)(**{f: None for f in lp1._fields} | own)))
    for f, T, snow in ((_DAY, 290.0, 0.0), (_COLD, 268.0, 30.0)):
        a, b = (_step(n)[1](_start(_step(n)[0], T, snow=snow, leaf_water=0.03), f, lp)
                for n, lp in ((1, lp1), (3, lp3)))
        for name in ("shflx", "lhflx", "G_soil", "gpp", "T_surface", "T_2m", "LE_canopy", "LE_wet_canopy", "tau_x"):
            np.testing.assert_allclose(getattr(b[3], name), getattr(a[3], name), rtol=1e-9, atol=1e-12, err_msg=name)
        for name in ("theta_soil", "T_soil", "snow_depth", "W_canopy", "W_canopy_snow"):
            np.testing.assert_allclose(getattr(b[0], name), getattr(a[0], name), rtol=1e-9, atol=1e-15, err_msg=name)


def test_order_of_the_types_and_a_type_without_area_do_not_matter():
    lp, turn = _lp(3), jnp.asarray([2, 0, 1])
    cfg, step = _step(3)
    s = _start(cfg, 290.0, leaf_water=0.03)
    turned = lp._replace(tiles=jax.tree.map(lambda x: x[:, turn], lp.tiles))
    grass = lp.tiles.params._replace(LAI=lp.tiles.params.LAI.at[1, 2].set(4.0))              # its share is 0
    a, b, c = (step(s, _DAY, p)[3] for p in (lp, turned, lp._replace(tiles=lp.tiles._replace(params=grass))))
    for name in ("shflx", "lhflx", "G_soil", "gpp", "T_2m", "LE_wet_canopy", "n_iters", "converged"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), rtol=1e-9, err_msg=name)
        np.testing.assert_allclose(getattr(c, name), getattr(a, name), rtol=1e-12, err_msg=name)


def test_each_type_draws_water_with_its_own_roots_and_leaves(monkeypatch):
    """The cell's uptake is the sum over its types: area share, transpiration and rooted, moist layers of each.
    The water on the leaves is split by plant area: together the types may evaporate it once."""
    seen = {}
    real_soil, real_types = multilayer_land.solve_richards, multilayer_land.compute_plant_type_fluxes
    monkeypatch.setattr(multilayer_land, "solve_richards", lambda psi, theta, grid, h, r, top, sink, *a, **k: (
        seen.update(sink=sink, grid=grid), real_soil(psi, theta, grid, h, r, top, sink, *a, **k))[1])

    def types(share, **k):
        out, drawn = real_types(share, **k)
        # the leaf water [kg/m2] each type's canopy may evaporate in this step
        per = k["by_type"]["fwet_per_supply"]
        may = jnp.where(per > 0.0, jnp.repeat(k["by_column"]["fwet"], 3) / jnp.where(per > 0.0, per, 1.0), 0.0) * 1800.0
        seen.update(drawn=drawn, stress=k["by_type"]["w_frac_rz"], may=may.reshape(share.shape))
        return out, drawn
    monkeypatch.setattr(multilayer_land, "compute_plant_type_fluxes", types)
    real_canopy = patch_mosaic.compute_two_leaf_canopy_fluxes

    def canopy(**k):
        out = real_canopy(**k)
        seen.update(transpired=out.LE_canopy - out.LE_wet_canopy)
        return out
    monkeypatch.setattr(patch_mosaic, "compute_two_leaf_canopy_fluxes", canopy)
    cfg, lp = _cfg(3), _lp(3)
    s = _start(cfg, 295.0, leaf_water=0.05)
    # dry on top, moist below: the shallow C4 grass and the deep trees do not feel the same soil
    theta = jnp.broadcast_to(jnp.linspace(0.08, 0.30, s.theta_soil.shape[1]), s.theta_soil.shape)
    s = s._replace(theta_soil=theta, psi_soil=multilayer_land.psi_from_theta(theta, cfg.hydraulics))

    @jax.jit
    def run(s):
        seen.clear()
        step_multilayer_land_with_diagnostics(s, _DAY, cfg, 1.0, 1800.0, lat=jnp.full(_N, 0.5), land_params=lp)
        return tuple(seen[k] for k in ("sink", "drawn", "stress", "transpired", "may"))
    sink, drawn, stress, transpired, may = run(s)
    share, area = np.asarray(lp.tiles.share), np.asarray(lp.tiles.params.LAI + lp.tiles.params.SAI_dom)
    np.testing.assert_allclose((share * may).sum(1), 0.05, rtol=1e-9)
    np.testing.assert_allclose(may * area[:, :1], np.asarray(may)[:, :1] * area, rtol=1e-9)
    transpired = share * np.asarray(transpired).reshape(_N, 3)
    np.testing.assert_allclose(drawn, transpired / transpired.sum(1, keepdims=True), rtol=1e-12)
    grid = make_soil_grid(cfg.soil_grid)
    z, dz = np.asarray(grid.z_interface), np.asarray(grid.dz)
    types = ((_SPRUCE, _ARCTIC, _BARE), (_TROPICAL, _C4, _TROPICAL), (_CROP,) * 3)
    for c in range(_N):
        want = np.zeros(len(dz))
        for k, t in enumerate(types[c]):
            root = np.exp(-z[:-1] / _ROOTS["root_depth"][t]) - np.exp(-z[1:] / _ROOTS["root_depth"][t])
            root /= root.sum()
            beta = np.clip((np.asarray(theta[c]) - _ROOTS["theta_wp"][t])
                           / (_ROOTS["theta_fc"][t] - _ROOTS["theta_wp"][t]), 0.0, 1.0)
            np.testing.assert_allclose(stress.reshape(_N, 3)[c, k], (root * beta).sum(), rtol=1e-9)
            want += float(drawn[c, k]) * root * beta / (root * beta).sum()
        got = np.asarray(sink[c] * dz)
        np.testing.assert_allclose(got / got.sum(), want, rtol=1e-9)
    assert 0.02 < float(drawn[1, 1]) < 0.6 and float(drawn[1, 2]) == 0.0


def test_sensitivity_to_one_types_capacity():
    """Reverse mode against differences for the cell's evaporation, through every type's solve and the common ground."""
    lp = _lp(3)
    flat = flat_plant_types(lp)
    cell = dict(T_soil_top=jnp.full(_N, 292.0), forcing=_DAY, wind_speed=jnp.full(_N, 6.0),
                wind_dir_x=jnp.ones(_N), wind_dir_y=jnp.zeros(_N))

    def evaporation(v, c, k):
        p = flat._replace(Vcmax25_C3_leaf=flat.Vcmax25_C3_leaf.at[3 * c + k].set(v))
        out, _ = compute_plant_type_fluxes(
            lp.tiles.share, by_column=cell, by_type=dict(canopy_params=p, w_frac_rz=jnp.full(3 * _N, 0.8)),
            soil_thermal_fn=lambda G, dt: 292.0 + 0.01 * G, canopy_seed=None, canopy_config=_scheme(3, tol=1e-12),
            land_config=MultiLayerLandConfig(), dt=1800.0)
        return out.lhflx[c]
    grad, val = jax.jit(jax.grad(evaporation), static_argnums=(1, 2)), jax.jit(evaporation, static_argnums=(1, 2))
    for c, k, v in ((0, 0, 54.5), (0, 1, 50.2)):
        ad, fd = float(grad(v, c, k)), float(val(v + 0.5, c, k) - val(v - 0.5, c, k))
        assert ad > 1e-3
        np.testing.assert_allclose(ad, fd, rtol=5e-3)


def test_refusals(monkeypatch):
    with pytest.raises(ValueError, match="plant_types=True"):
        make_step_land_params_updater(_surface(), _scheme(3))
    changing = _surface()._replace(pft_frac=jnp.repeat(_surface().pft_frac, 2, 0), years=jnp.asarray([2000.0, 2010.0]))
    with pytest.raises(ValueError, match="one year of plant cover"):
        make_step_land_params_updater(changing, _scheme(3), plant_types=True)
    cfg = _cfg(3)
    s = _start(cfg, 290.0)
    for lp in (_lp(1), _lp(2)):
        with pytest.raises(ValueError, match="n_plant_types=3"):
            step_multilayer_land_with_diagnostics(s, _DAY, cfg, 1.0, 1800.0, land_params=lp)
    for bad in (dict(n_plant_types=0), dict(n_plant_types=18), dict(n_plant_types=2.0), dict(n_plant_types=True),
                dict(plant_constants="clm4"), dict(plant_constants="clm5"), dict(plant_mixture=True, n_plant_types=2)):
        with pytest.raises(ValueError, match="plant"):
            TwoLeafCanopyConfig(**bad).validate()
    with pytest.raises(ValueError, match="plant_constants"):
        plant_lookup_arrays("clm4")
    monkeypatch.setattr(multilayer_land, "compute_prognostic_lai", lambda *a: jnp.ones(_N))
    with pytest.raises(ValueError, match="prescribed leaf area only"):
        step_multilayer_land_with_diagnostics(s, _DAY, cfg, 1.0, 1800.0, lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=_lp(3))
