"""CLM5's soil heat formulas (``SoilThermalConfig.scheme = "clm5"``).

Oracle: the formulas of CTSM release-clm5.0 SoilStateInitTimeConstMod.F90:455-497 and
SoilTemperatureMod.F90:686-697, 733, written out in numpy with CLM5's hard switches.
RULE 5: at width 0 (and far from freezing, no residual water) ours equals them; the
default's gap is pinned per case; the switches carry finite, non-zero gradients.
RULE 0: soil and snow layer gain exactly what enters.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.land.soil_thermal import (
    SoilThermalConfig, compute_apparent_heat_capacity, compute_thermal_conductivity,
    snow_thermal_conductivity, soil_layer_enthalpy, solve_snow_node_soil_thermal, solve_soil_thermal)

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 oracle; JAX_ENABLE_X64=1")

# name: (water m3/m3, pore space, solids W/m/K, organic share, temperature K)
_CASES = {
    "dry sand": (0.03, 0.40, 8.0, 0.0, 300.0),
    "moist loam": (0.25, 0.45, 5.5, 0.05, 290.0),
    "wet peat": (0.42, 0.45, 1.0, 0.9, 300.0),
    "frozen loam": (0.30, 0.45, 5.5, 0.1, 250.0),
    "at the switch": (0.0415, 0.40, 7.0, 0.0, 300.0),
}


def _clm5(theta, pores, solids, organic, T):
    share, rho = min(1.0, theta / pores), constants.rho_soil_particle * (1.0 - pores)
    dry = (0.135 * rho + 64.7) / (constants.rho_soil_particle - 0.947 * rho) * (1.0 - organic) + 0.05 * organic
    frozen = T < constants.T_freeze
    kersten = share if frozen else max(0.0, np.log10(share) + 1.0)
    wet = solids ** (1.0 - pores) * (2.29 if frozen else 0.57) ** pores
    return kersten * wet + (1.0 - kersten) * dry


def _ours(case, **kw):
    theta, pores, solids, organic, T = _CASES[case]
    th = SoilThermalConfig(scheme="clm5", k_solid=solids, organic_frac=organic,
                           enable_freeze_thaw=True)._replace(**kw)
    one = lambda x: jnp.full((1, 1), x)
    return float(compute_thermal_conductivity(
        one(theta), SoilHydraulicsConfig()._replace(theta_sat=pores), th, one(T))[0, 0])


@pytest.mark.parametrize("case", sorted(_CASES))
def test_hard_limit_is_clm5(case):
    ours = _ours(case, kersten_smoothing_width=0.0, theta_liq_residual_frac=0.0)
    np.testing.assert_allclose(ours, _clm5(*_CASES[case]), rtol=1e-12)


@pytest.mark.parametrize("case", sorted(_CASES))
def test_default_gap_per_case(case):
    """The default differs from CLM5 by the rounded switch (share 0.10 to 0.112) and by
    the 5 % of the water that stays liquid in frozen soil; nowhere else."""
    theta, pores, solids, organic, T = _CASES[case]
    gap = _ours(case) - _clm5(*_CASES[case])
    rho, share = constants.rho_soil_particle * (1.0 - pores), theta / pores
    dry = (0.135 * rho + 64.7) / (constants.rho_soil_particle - 0.947 * rho) * (1.0 - organic) + 0.05 * organic
    want = 0.0
    if case == "at the switch":
        x = np.log10(share) + 1.0
        want = ((x / 0.05) ** 2 * (2.0 - x / 0.05) * 0.05 - x) * (solids ** (1 - pores) * 0.57 ** pores - dry)
        assert want < -0.01
    if case == "frozen loam":
        wet = solids ** (1 - pores) * 0.57 ** (0.05 * pores) * 2.29 ** (0.95 * pores)
        kersten = 0.05 * (np.log10(share) + 1.0) + 0.95 * share
        want = dry + (wet - dry) * kersten - _clm5(*_CASES[case])
        assert abs(want) > 0.01
    np.testing.assert_allclose(gap, want, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("theta,T", [(0.0415, 300.0), (0.3, constants.T_freeze - 0.2)])
def test_gradients_through_both_switches(theta, T):
    hyd = SoilHydraulicsConfig()._replace(theta_sat=0.40)
    th = SoilThermalConfig(scheme="clm5", k_solid=7.0, organic_frac=0.1, enable_freeze_thaw=True)
    k = lambda x: compute_thermal_conductivity(x[:1, None], hyd, th, x[1:, None])[0, 0]
    x = jnp.array([theta, T])
    check_grads(k, (x,), order=2, modes=("fwd", "rev"), eps=1e-5, rtol=1e-4)
    assert abs(float(jax.grad(k)(x)[0])) > 1e-3
    if T < 280.0:
        assert float(jax.grad(k)(x)[1]) < -1e-3        # thawing soil conducts less


def test_unknown_scheme_and_missing_temperature_raise():
    hyd, o = SoilHydraulicsConfig(), jnp.full((1, 1), 0.3)
    with pytest.raises(ValueError, match="scheme"):
        compute_thermal_conductivity(o, hyd, SoilThermalConfig(scheme="clm4"), o + 280.0)
    with pytest.raises(ValueError, match="soil temperature"):
        compute_thermal_conductivity(o, hyd, SoilThermalConfig(scheme="clm5"))


def _map(glacier=(0.0, 0.0, 0.5, 1.0)):
    n = len(glacier)
    pft = np.zeros((n, 17))
    pft[:, 4] = 1.0
    o = np.ones(n)
    density = np.linspace(130.0, 13.0, 10) * np.array([1.0, 0.2, 1.0, 1.0])[:n, None]
    return dict(pft_fractions=jnp.asarray(pft), pct_sand=jnp.asarray(45.0 * o), pct_clay=jnp.asarray(20.0 * o),
                pct_sand_levels=o[:, None] * np.linspace(60.0, 30.0, 10), pct_clay_levels=np.full((n, 10), 20.0),
                glacier_frac=jnp.asarray(glacier), organic=jnp.asarray(density))


def test_builder_takes_organic_matter_by_depth_and_no_calibrated_factor():
    from legoesm.land.clm_surface_map import clm5_soil_thermal_config
    from tests.land.unit.test_clm5_soil_water import level_by_hand
    edges = make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0)).z_interface
    th = clm5_soil_thermal_config(_map(), edges)
    level = level_by_hand(edges)
    assert len(set(level)) > 5
    share, sand = np.linspace(1.0, 0.1, 10)[level], np.linspace(60.0, 30.0, 10)[level]
    solid, cap = (8.80 * sand + 2.92 * 20) / (sand + 20), (2.128e6 * sand + 2.385e6 * 20) / (sand + 20)
    np.testing.assert_allclose(th.organic_frac[0], share, rtol=1e-12)
    np.testing.assert_allclose(th.k_solid[0], (1 - share) * solid + share * 0.25, rtol=1e-12)
    np.testing.assert_allclose(th.C_soil[1], (1 - 0.2 * share) * cap + 0.2 * share * 2.5e6, rtol=1e-12)
    # ice sheets: the ice endpoint, no organic matter; half a sheet: half of each
    assert not np.asarray(th.organic_frac[3]).any()
    np.testing.assert_allclose(th.k_solid[3], constants.k_ice_default, rtol=1e-12)
    np.testing.assert_allclose(th.k_solid[2], 0.5 * (th.k_solid[0] + th.k_solid[3]), rtol=1e-12)
    np.testing.assert_allclose(th.organic_frac[2], 0.5 * share, rtol=1e-12)
    with pytest.raises(ValueError, match="ORGANIC"):
        clm5_soil_thermal_config({**_map(), "organic": None}, edges)


def test_firn_keeps_its_values_under_clm5_formulas():
    from legoesm.land.clm_surface_map import clm5_soil_thermal_config, firn_glacier_thermal
    m = _map()
    hyd = SoilHydraulicsConfig()._replace(theta_sat=jnp.asarray([0.40, 0.42, 0.45, 0.38])[:, None])
    th = clm5_soil_thermal_config(m, np.linspace(0.0, 3.0, 11))._replace(enable_freeze_thaw=True)
    firn = firn_glacier_thermal(th, m, hyd, 400.0)
    w, cold = jnp.full((4, 10), 0.28), jnp.full((4, 10), 240.0)
    np.testing.assert_allclose(compute_thermal_conductivity(w, hyd, firn, cold)[3],
                               float(snow_thermal_conductivity(400.0)), rtol=1e-12)
    np.testing.assert_allclose(compute_apparent_heat_capacity(cold, w, hyd, firn)[3],
                               400.0 * constants.c_pi, rtol=1e-12)
    for k in ("k_solid", "C_soil"):
        np.testing.assert_array_equal(getattr(firn, k)[:2], getattr(th, k)[:2])    # no ice: untouched
    assert np.asarray(firn.firn_ground).tolist() == [False, False, False, True]    # mostly ice only


@pytest.mark.parametrize("swe", [0.0, 30.0])
def test_energy_closes_and_layers_conduct_in_series(swe):
    """Peat over sand, through freezing, unequal layers, with and without snow."""
    grid = make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0))
    hyd = SoilHydraulicsConfig()
    organic = jnp.asarray(np.where(np.arange(10) < 3, 0.9, 0.0))[None, :]
    th = SoilThermalConfig(scheme="clm5", organic_frac=organic, enable_freeze_thaw=True,
                           snow_insulation=True, k_solid=8.0 * (1 - organic) + 0.25 * organic,
                           C_soil=2.2e6 * (1 - organic) + 2.5e6 * organic)
    theta = jnp.linspace(0.12, 0.35, 10)[None, :]
    T, Ts, dt = jnp.linspace(271.0, 276.0, 10)[None, :], jnp.array([266.0]), 1800.0
    snow, cover = jnp.array([swe]), jnp.array([0.7 if swe else 0.0])
    ci, tf = constants.c_pi, constants.T_freeze
    E = lambda T, Ts: float((soil_layer_enthalpy(T, theta, grid.dz, hyd, th).sum(1) + ci * snow * (Ts - tf))[0])
    for G in (-120.0, 90.0, 300.0):
        g = jnp.array([G])
        Ts1, T1 = solve_snow_node_soil_thermal(Ts, snow, T, theta, grid, hyd, th, g, dt, n_substeps=6,
                                               snow_cover=cover, empty_cover_swe=10.0)
        assert abs(E(T1, Ts1) - E(T, Ts) - (G + th.Q_geothermal) * dt) < 1e-5
        T, Ts = T1, Ts1
    # one linear step without freezing: the heat between layers 1 and 2 crosses half of each
    th = th._replace(enable_freeze_thaw=False)
    warm = jnp.linspace(300.0, 281.0, 10)[None, :]
    k = np.asarray(compute_thermal_conductivity(theta, hyd, th, warm))[0]
    new = np.asarray(solve_soil_thermal(warm, theta, grid, hyd, th, jnp.zeros(1), dt))[0]
    C = np.asarray((1 - hyd.theta_sat) * th.C_soil + theta * th.C_water_vol
                   + (hyd.theta_sat - theta) * th.C_air)[0]
    dz = np.asarray(grid.dz)
    out = -(C * dz * (new - np.asarray(warm)[0]))[:3].sum() / dt               # leaves layers 1-3
    want = (new[2] - new[3]) / (dz[2] / (2 * k[2]) + dz[3] / (2 * k[3]))        # peat | sand
    np.testing.assert_allclose(out, want, rtol=1e-10)


def _calibrated_organic(m, edges):
    from legoesm.land.clm_surface_map import calibrated_organic_soil_thermal_config
    return calibrated_organic_soil_thermal_config(m, edges)


def test_organic_matter_on_the_calibrated_minerals():
    """``calibrated_organic`` (#3455): the calibrated soil with the file's organic matter mixed in, layer by layer,
    in its solids and its dry conductivity; without organic matter and under ice sheets it IS the calibrated soil."""
    from legoesm.land import clm_surface_map as clm
    edges = np.asarray(make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0)).z_interface)
    m, base = _map(), clm.clm_multilayer_thermal_config(_map())
    th = _calibrated_organic(m, edges)
    # each layer: the mean over its depth, by a million thin slices
    z = (np.arange(1_000_000) + 0.5) * edges[-1] / 1_000_000
    slices = np.linspace(1.0, 0.1, 10)[np.searchsorted(clm._SURFDATA_LEVEL_BOTTOM_M, z)]
    share = [np.mean(slices[(z > a) & (z < b)]) for a, b in zip(edges[:-1], edges[1:])] * (
        np.array([1.0, 0.2, 0.5, 0.0])[:, None])                                   # ... of the soil's part of the cell
    np.testing.assert_allclose(th.organic_frac, share, atol=2e-4)
    share = np.asarray(th.organic_frac)
    k0 = (8.80 * 45 + 2.92 * 20) / 65 * clm._TUNED_PFT_KSCALE_MULTILAYER[4]
    c0 = (2.128e6 * 45 + 2.385e6 * 20) / 65 * clm._TUNED_PFT_CSCALE_MULTILAYER[4]
    for c in (0, 1):                                                               # peat on top; a fifth of it
        np.testing.assert_allclose(th.k_solid[c], (1 - share[c]) * k0 + share[c] * 0.25, rtol=1e-12)
        np.testing.assert_allclose(th.C_soil[c], (1 - share[c]) * c0 + share[c] * 2.5e6, rtol=1e-12)
    np.testing.assert_allclose(th.k_solid[2], 0.5 * (th.k_solid[0] + th.k_solid[3]), rtol=1e-12)   # half an ice sheet
    np.testing.assert_allclose(th.k_solid[3], constants.k_ice_default, rtol=1e-12)
    # conduction: Johansen with the dry value mixed by the same share, all else as calibrated
    hyd = SoilHydraulicsConfig()._replace(theta_sat=0.45, theta_r=0.0)
    theta = jnp.full((4, 10), 0.2)
    rho = th.rho_bulk
    dry = (0.135 * rho + 64.7) / (constants.rho_soil_particle - 0.947 * rho)
    dry, wet = dry * (1 - share) + 0.05 * share, th.k_solid ** 0.55 * th.k_water ** 0.45
    np.testing.assert_allclose(compute_thermal_conductivity(theta, hyd, th),
                               dry + (wet - dry) * (np.log10(0.2 / 0.45) + 1.0), rtol=1e-9)
    assert (compute_thermal_conductivity(theta, hyd, th)[0] < compute_thermal_conductivity(theta, hyd, base)[0]).all()
    none = _calibrated_organic({**m, "organic": 0.0 * m["organic"]}, edges)
    for f in (compute_thermal_conductivity, lambda w, h, t: compute_apparent_heat_capacity(theta + 270.0, w, h, t)):
        np.testing.assert_array_equal(f(theta, hyd, none), f(theta, hyd, base))
        np.testing.assert_array_equal(f(theta, hyd, th)[3], f(theta, hyd, base)[3])
    with pytest.raises(ValueError, match="calibrated_organic soil heat scheme needs ORGANIC"):
        _calibrated_organic({**m, "organic": None}, edges)


def test_organic_matter_of_the_column_is_the_file_s():
    """Whatever the layers, the column holds the organic matter the file has over its depth."""
    from legoesm.land import clm_surface_map as clm
    m, tops = _map(), np.r_[0.0, clm._SURFDATA_LEVEL_BOTTOM_M[:-1]]
    for layers, depth in ((10, 3.0), (4, 1.0), (30, 3.4331)):
        edges = np.asarray(make_soil_grid(SoilGridConfig(n_layers=layers, total_depth=depth, growth_factor=1.3)).z_interface)
        held = np.asarray(_calibrated_organic(m, edges).organic_frac[0]) @ np.diff(edges) * 130.0        # kg/m2
        there = np.clip(np.minimum(clm._SURFDATA_LEVEL_BOTTOM_M, edges[-1]) - tops, 0.0, None) @ np.asarray(m["organic"][0])
        np.testing.assert_allclose(held, there, rtol=1e-6)
