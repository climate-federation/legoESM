"""Multi-layer snow-column (_future) conservation + physics validation.

Covers: the equal-mass remap conservation (water + enthalpy), water-mass
conservation over a run, the FULL energy budget through liquid heat capacity /
melt / refreeze / boundary fluxes / drainage (including the all-liquid,
above-freezing drainage edge case), accumulation, melt->drainage, empty-pack
safety, and JIT + differentiability.
"""

import jax
import jax.numpy as jnp

import numpy as np
import pytest

from legoesm import constants
from legoesm.land.snow_column import (
    CLM5_LAYERS,
    SnowColumnConfig,
    SnowColumnState,
    _enthalpy,
    _remap_equal_mass,
    column_enthalpy,
    initial_snow_state,
    snow_phase_and_percolate,
    snow_remap_compact,
    snow_thermal_props,
    step_snow_column,
    total_water,
)

jax.config.update("jax_enable_x64", True)

CFG = SnowColumnConfig()
CLM5_TOP_M = CLM5_LAYERS["top_layer_max_m"]
_W = 3.0   # wind speed [m/s] for fresh-snow density and drift
_LF = constants.L_f
_TF = constants.T_freeze


def _packed_state(ncol=3, n=5, key=0):
    """A partly-melting pack: positive ice, some liquid, T straddling freezing."""
    k = jax.random.PRNGKey(key)
    k1, k2, k3 = jax.random.split(k, 3)
    ice = 2.0 + jax.random.uniform(k1, (ncol, n))
    liq = 0.1 * jax.random.uniform(k2, (ncol, n))
    T = _TF - 5.0 + 6.0 * jax.random.uniform(k3, (ncol, n))
    return SnowColumnState(swe_ice=ice, swe_liq=liq, T=T, density=jnp.full((ncol, n), 200.0))


def test_remap_conserves_water_and_enthalpy():
    """The equal-mass remap conserves total WATER and total ENTHALPY (the
    ice/liquid split re-equilibrates from the conserved pair)."""
    s = _packed_state()
    ice2, liq2, T2, _ = _remap_equal_mass(s.swe_ice, s.swe_liq, s.T, s.density)
    assert jnp.allclose(jnp.sum(ice2 + liq2, -1),
                        jnp.sum(s.swe_ice + s.swe_liq, -1), rtol=1e-10)
    assert jnp.allclose(jnp.sum(_enthalpy(ice2, liq2, T2), -1),
                        jnp.sum(_enthalpy(s.swe_ice, s.swe_liq, s.T), -1), rtol=1e-9)
    m = ice2 + liq2
    assert jnp.allclose(m, m[..., :1], rtol=1e-9)   # equal SWE-mass layers
    assert jnp.all((liq2 < 1e-9) | (T2 >= _TF - 1e-6))   # no liquid below freezing
    assert jnp.all((ice2 < 1e-9) | (T2 <= _TF + 1e-6))   # no ice above freezing


def test_thin_upper_layers_keep_their_limits_and_conserve():
    """CLM5-like layers: no upper layer thicker than its limit, a thin pack stays in
    equal layers, and water, enthalpy and thickness are kept as with equal masses."""
    top = np.asarray(CLM5_TOP_M)
    s = _packed_state(ncol=4)
    s = s._replace(swe_ice=s.swe_ice * jnp.asarray([[0.0], [0.3], [8.0], [90.0]]),
                   swe_liq=s.swe_liq * jnp.asarray([[0.0], [0.3], [8.0], [90.0]]),
                   density=s.density * jnp.asarray([0.4, 0.8, 1.0, 1.2, 1.5]))
    r = SnowColumnState(*_remap_equal_mass(*s, CLM5_TOP_M))
    np.testing.assert_allclose(total_water(r), total_water(s), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(column_enthalpy(r), column_enthalpy(s), rtol=1e-10, atol=1e-9)
    thick = lambda p: np.asarray((p.swe_ice + p.swe_liq) / p.density)
    dz, total = thick(r), thick(s).sum(-1)
    np.testing.assert_allclose(dz.sum(-1), total, rtol=1e-12, atol=1e-15)
    assert (dz[:, :4] <= top * (1 + 1e-12)).all()
    np.testing.assert_allclose(dz[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(dz[1], total[1] / 5, rtol=1e-12)         # 2 cm: all equal
    np.testing.assert_allclose(dz[3, :4], top, rtol=1e-12)              # deep: all at the limit
    assert dz[3, 4] == pytest.approx(total[3] - top.sum())
    again = _remap_equal_mass(*r, CLM5_TOP_M)
    np.testing.assert_allclose(again[0], r.swe_ice, rtol=1e-9, atol=1e-12)


def test_thin_upper_layers_have_a_finite_matching_gradient():
    s = _packed_state(ncol=1)
    f = lambda x: jnp.sum(jnp.arange(1.0, 6.0) * snow_remap_compact(
        s._replace(swe_ice=s.swe_ice * x), 1800.0, jnp.asarray([4.0]), CLM5_TOP_M).T)
    g, h = float(jax.grad(f)(3.0)), 1e-6
    assert np.isfinite(g) and g == pytest.approx(float((f(3.0 + h) - f(3.0 - h)) / (2 * h)), rel=1e-5)
    empty = initial_snow_state((1,), CFG)
    z = jax.grad(lambda x: jnp.sum(jnp.stack(_remap_equal_mass(
        *empty._replace(swe_ice=empty.swe_ice + x), CLM5_TOP_M))))(0.0)
    assert np.isfinite(float(z))


def test_the_stand_alone_step_takes_the_layer_limits():
    """Half a metre of snow, one cold step: CLM5's thin upper layers, else equal masses."""
    rho = jnp.full((1, 5), 250.0)
    s = SnowColumnState(jnp.full((1, 5), 25.0), jnp.zeros((1, 5)), jnp.full((1, 5), _TF - 10.0), rho)
    zero = jnp.zeros(1)
    for cfg, want in ((CFG, [0.1] * 5), (CFG._replace(**CLM5_LAYERS), [*CLM5_TOP_M, 0.5 - sum(CLM5_TOP_M)])):
        out, _, _ = step_snow_column(s, zero, zero + _TF - 10.0, zero, zero, 60.0, cfg, wind=_W)
        np.testing.assert_allclose((out.swe_ice / out.density)[0], want, rtol=2e-3)      # a minute of settling


def test_conductivity_choices():
    """"jordan" is CLM5's law (0.223 W/m/K at 250 kg/m3), "sturm" the default."""
    from legoesm.land.soil_thermal import snow_thermal_conductivity
    s = _packed_state()._replace(density=jnp.full((3, 5), 250.0))
    r_base = lambda c: np.asarray(snow_thermal_props(s, CFG._replace(conductivity=c), 1.0, 0.0)[2])
    dz = np.asarray((s.swe_ice + s.swe_liq)[:, -1] / 250.0)
    np.testing.assert_allclose(r_base("jordan"), dz / (2 * float(snow_thermal_conductivity(250.0))), rtol=1e-12)
    assert float(snow_thermal_conductivity(250.0)) == pytest.approx(0.223, abs=5e-4)
    assert (r_base("sturm") > 1.2 * r_base("jordan")).all()
    with pytest.raises(ValueError, match="conductivity"):
        r_base("jordann")


def test_pores_hold_meltwater_as_in_clm5():
    """CTSM SnowWater: a layer keeps 3.3 % of its pores (thickness less the ice's volume)
    filled, the rest runs through; water that arrives leaves the thickness as it is, a
    layer that loses water shrinks with it, one without ice keeps nothing.  Mass and
    enthalpy close."""
    cfg = CFG._replace(**CLM5_LAYERS)
    ice = jnp.asarray([[2.5, 6.5, 17.0, 43.0, 30.0], [0.0, 1.0, 1.0, 1.0, 1.0]])
    rho = jnp.asarray([[100.0, 200.0, 250.0, 300.0, 400.0], [100.0] * 5])
    liq = jnp.asarray([[2.2, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0]])
    s = SnowColumnState(ice, liq, jnp.full((2, 5), _TF), rho)
    out, drain, heat = snow_phase_and_percolate(s, cfg)
    np.testing.assert_allclose(total_water(out) + drain, total_water(s), rtol=1e-14)
    np.testing.assert_allclose(column_enthalpy(out) + heat, column_enthalpy(s), rtol=1e-13)
    dz = np.asarray((ice + liq) / rho)
    hold = 0.033 * constants.rho_water * (dz - np.asarray(ice) / constants.rho_ice)
    left = 2.2 - hold[0, 0]                                   # flows into the second layer ...
    assert 0.0 < left < hold[0, 1] and float(drain[0]) == 0.0    # ... which keeps it
    np.testing.assert_allclose(out.swe_liq[0], [hold[0, 0], left, 0.0, 0.0, 0.0], rtol=1e-12, atol=1e-15)
    dz1 = np.asarray((out.swe_ice + out.swe_liq) / out.density)
    assert dz1[0, 0] == pytest.approx(dz[0, 0] * (2.5 + hold[0, 0]) / 4.7)
    np.testing.assert_allclose(dz1[0, 1:], dz[0, 1:], rtol=1e-12)
    assert float(out.swe_liq[1, 0]) == 0.0
    old = snow_phase_and_percolate(s, CFG)[0]
    np.testing.assert_allclose(old.swe_liq[0, :2], 0.05 * ice[0, :2], rtol=1e-12)
    f = lambda x: jnp.sum(snow_phase_and_percolate(s._replace(density=rho * x), cfg)[0].swe_liq[0, 0])
    g = float(jax.grad(f)(1.0))
    assert g == pytest.approx(float(f(1.0 + 1e-6) - f(1.0 - 1e-6)) / 2e-6, rel=1e-6) and g < 0.0
    with pytest.raises(ValueError, match="liquid_holding"):
        snow_phase_and_percolate(s, CFG._replace(liquid_holding="pores"))


def test_water_mass_conservation_with_drainage():
    """total_water_final == init + sum(snowfall*dt) - sum(drainage)."""
    s = _packed_state()
    dt, ncol = 1800.0, 3
    snowfall = jnp.full((ncol,), 1e-4)
    T_air = jnp.full((ncol,), _TF - 2.0)
    Q_top = jnp.full((ncol,), 60.0)
    w0 = total_water(s)
    total_drain = jnp.zeros((ncol,))
    for _ in range(20):
        s, drain, _ = step_snow_column(s, snowfall, T_air, Q_top, jnp.zeros((ncol,)), dt, CFG, wind=_W)
        total_drain = total_drain + drain
    assert jnp.allclose(total_water(s), w0 + snowfall * dt * 20 - total_drain,
                        atol=1e-8, rtol=1e-9)
    assert jnp.all(total_drain >= 0.0)


def _run_energy(s, Q_top, G_bottom, nsteps, dt=1800.0, snowfall=None, T_air=None, cfg=CFG):
    ncol = s.swe_ice.shape[0]
    if snowfall is None:
        snowfall = jnp.zeros((ncol,))
    if T_air is None:
        T_air = jnp.full((ncol,), _TF)
    H0 = column_enthalpy(s)
    tot_drain_H = jnp.zeros((ncol,))
    for _ in range(nsteps):
        s, _, dH = step_snow_column(s, snowfall, T_air, Q_top, G_bottom, dt, cfg, wind=_W)
        tot_drain_H = tot_drain_H + dH
    dH_actual = column_enthalpy(s) - H0
    # No snowfall -> dH = (Q_top - G_bottom)*dt*nsteps - drainage_heat.
    expected = (Q_top - G_bottom) * dt * nsteps - tot_drain_H
    return dH_actual, expected


def test_energy_budget_closes_with_liquid_and_drainage():
    """Column enthalpy change == boundary heat - drainage enthalpy, for a
    liquid-bearing pack undergoing melt / refreeze / drainage."""
    dH, expected = _run_energy(_packed_state(), jnp.full((3,), 50.0), jnp.full((3,), 8.0), 15)
    assert jnp.allclose(dH, expected, rtol=1e-6, atol=1e-1)


def test_energy_budget_all_liquid_above_freezing_drainage():
    """Edge case: strong warming (Q >> L_f) makes a layer all-liquid ABOVE
    freezing, then it drains — the sensible heat of the drained water must be
    in ``drainage_heat`` for the budget to close."""
    s = SnowColumnState(swe_ice=jnp.array([[1.0]]), swe_liq=jnp.array([[0.0]]),
                        T=jnp.array([[_TF]]), density=jnp.array([[200.0]]))
    cfg = SnowColumnConfig(n_layers=1)
    Q = jnp.array([_LF + 2.0e4])            # more than enough to melt + superheat
    dH, expected = _run_energy(s, Q, jnp.zeros((1,)), 1, dt=1.0, cfg=cfg)
    assert jnp.allclose(dH, expected, rtol=1e-8, atol=1e-3)


def test_accumulation_adds_swe():
    s = initial_snow_state((2,), CFG)
    snowfall = jnp.full((2,), 5e-4)
    s, _, _ = step_snow_column(s, snowfall, jnp.full((2,), _TF - 10.0),
                               jnp.zeros((2,)), jnp.zeros((2,)), 3600.0, CFG, wind=_W)
    assert jnp.allclose(total_water(s), snowfall * 3600.0, atol=1e-8)


def test_melt_produces_drainage():
    s = _packed_state()
    ice0 = jnp.sum(s.swe_ice, -1)
    s2, drain, _ = step_snow_column(s, jnp.zeros((3,)), jnp.full((3,), _TF),
                                    jnp.full((3,), 300.0), jnp.zeros((3,)), 3600.0, CFG, wind=_W)
    assert jnp.all(jnp.sum(s2.swe_ice, -1) <= ice0 + 1e-9)   # ice melted, not created
    assert jnp.all(drain >= 0.0)


def test_empty_pack_is_safe():
    s = initial_snow_state((4,), CFG)
    s2, _, _ = step_snow_column(s, jnp.zeros((4,)), jnp.full((4,), 250.0),
                                jnp.zeros((4,)), jnp.zeros((4,)), 3600.0, CFG, wind=_W)
    assert jnp.all(jnp.isfinite(s2.T)) and jnp.all(jnp.isfinite(s2.swe_ice))
    assert jnp.allclose(total_water(s2), 0.0, atol=1e-12)


def test_jit_and_differentiable():
    """Static-N under jit (config closed over) + grad flow."""
    s = _packed_state()
    step = jax.jit(lambda st, q: step_snow_column(
        st, jnp.zeros((3,)), jnp.full((3,), _TF), q, jnp.zeros((3,)), 3600.0, CFG, wind=_W))
    out = step(s, jnp.full((3,), 40.0))[0]
    assert jnp.all(jnp.isfinite(out.T))
    g = jax.grad(lambda q: jnp.mean(step(s, jnp.full((3,), q))[0].T))(40.0)
    assert jnp.isfinite(g)
