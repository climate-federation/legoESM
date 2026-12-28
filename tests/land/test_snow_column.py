"""Multi-layer snow-column (_future) conservation + physics validation.

Covers: the equal-mass remap conservation (water + enthalpy), water-mass
conservation over a run, the FULL energy budget through liquid heat capacity /
melt / refreeze / boundary fluxes / drainage (including the all-liquid,
above-freezing drainage edge case), accumulation, melt->drainage, empty-pack
safety, and JIT + differentiability; the grains, soot and dust that the layers carry for
their brightness.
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
    seed_snow_state,
    snow_add_mass,
    snow_albedo_by_band,
    snow_grains,
    snow_phase_and_percolate,
    snow_remap_compact,
    snow_thermal_props,
    step_snow_column,
    total_water,
)
from legoesm.land.snow_optics import DUST_WASHED, RADIUS_MIN_UM, SOOT_WASHED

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
    ice2, liq2, T2 = _remap_equal_mass(s)[:3]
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
    r = _remap_equal_mass(s, CLM5_TOP_M)
    np.testing.assert_allclose(total_water(r), total_water(s), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(column_enthalpy(r), column_enthalpy(s), rtol=1e-10, atol=1e-9)
    thick = lambda p: np.asarray((p.swe_ice + p.swe_liq) / p.density)
    dz, total = thick(r), thick(s).sum(-1)
    np.testing.assert_allclose(dz.sum(-1), total, rtol=1e-12, atol=1e-15)
    assert (dz[:, :4] <= top * (1 + 1e-12)).all()
    np.testing.assert_allclose(dz[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(dz[1, 1:], dz[1, 4], rtol=1e-12)         # 2 cm: all equal but the top one
    assert 0.5 * total[1] / 5 * (1 - 1e-12) <= dz[1, 0] <= total[1] / 5 * (1 + 1e-12)
    np.testing.assert_allclose(dz[3, :4], top, rtol=1e-12)              # deep: all at the limit
    assert dz[3, 4] == pytest.approx(total[3] - top.sum())
    again = _remap_equal_mass(r, CLM5_TOP_M)
    np.testing.assert_allclose(again[0], r.swe_ice, rtol=1e-9, atol=1e-12)


def test_thin_upper_layers_have_a_finite_matching_gradient():
    s = _packed_state(ncol=1)
    f = lambda x: jnp.sum(jnp.arange(1.0, 6.0) * snow_remap_compact(
        s._replace(swe_ice=s.swe_ice * x), 1800.0, jnp.asarray([4.0]), CLM5_TOP_M).T)
    g, h = float(jax.grad(f)(3.0)), 1e-6
    assert np.isfinite(g) and g == pytest.approx(float((f(3.0 + h) - f(3.0 - h)) / (2 * h)), rel=1e-5)
    empty = initial_snow_state((1,), CFG)
    z = jax.grad(lambda x: jnp.sum(jnp.stack(_remap_equal_mass(
        empty._replace(swe_ice=empty.swe_ice + x), CLM5_TOP_M)[:4])))(0.0)
    assert np.isfinite(float(z))


def test_the_stand_alone_step_takes_the_layer_limits():
    """A metre of snow, one cold step: CLM5's thin upper layers, else equal masses."""
    rho = jnp.full((1, 5), 250.0)
    s = SnowColumnState(jnp.full((1, 5), 50.0), jnp.zeros((1, 5)), jnp.full((1, 5), _TF - 10.0), rho)
    zero = jnp.zeros(1)
    for cfg, want in ((CFG, [0.2] * 5), (CFG._replace(**CLM5_LAYERS), [*CLM5_TOP_M, 1.0 - sum(CLM5_TOP_M)])):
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


# --- grains, soot and dust in the layers (albedo = "snicar") ---

SNICAR = CFG._replace(albedo="snicar", **CLM5_LAYERS)


def _dirty(**kw):
    s, k = _packed_state(**kw), jnp.arange(1.0, 6.0)
    return s._replace(radius=100.0 * k + 0.0 * s.T, soot=1e-7 * k * s.swe_ice, dust=1e-5 / k * s.swe_ice)


def _clean(s):
    return s._replace(radius=None, soot=None, dust=None)


@pytest.mark.parametrize("top", [(), CLM5_TOP_M])
def test_remap_mixes_grains_soot_and_dust_by_mass(top):
    s = _dirty(ncol=4)
    s = s._replace(**{k: getattr(s, k) * jnp.asarray([[0.0], [0.3], [8.0], [90.0]])
                      for k in ("swe_ice", "swe_liq", "soot", "dust")})
    r, plain = _remap_equal_mass(s, top), _remap_equal_mass(_clean(s), top)
    for a, b in zip(_clean(r), plain):
        assert a is b is None or np.array_equal(a, b)                          # the snow itself: no difference
    mass = lambda p: p.swe_ice + p.swe_liq  # noqa: E731
    for total in (lambda p: p.soot, lambda p: p.dust):
        np.testing.assert_allclose(jnp.sum(total(r), -1)[1:], jnp.sum(total(s), -1)[1:], rtol=1e-12)
    np.testing.assert_allclose(r.radius[0], RADIUS_MIN_UM)                     # no snow
    dry = s._replace(swe_ice=mass(s), swe_liq=0.0 * s.swe_liq, T=jnp.minimum(s.T, _TF - 1.0))
    d = _remap_equal_mass(dry, top)
    np.testing.assert_allclose(jnp.sum(d.radius * mass(d), -1)[1:], jnp.sum(dry.radius * mass(dry), -1)[1:], rtol=1e-12)
    assert (d.radius[1:] >= 100.0 - 1e-9).all() and (d.radius[1:] <= 500.0 + 1e-9).all()
    # water that freezes as it is mixed with colder snow makes large grains
    wet = s._replace(T=jnp.minimum(s.T, _TF))
    w = _remap_equal_mass(wet, top)
    froze = jnp.sum(w.swe_ice - wet.swe_ice, -1)[1:]
    grew = jnp.sum(w.radius * mass(w) - wet.radius * mass(wet), -1)[1:]
    assert (froze > 0.0).all() and (grew >= 500.0 * froze).all() and (grew <= 900.0 * froze).all()
    # soot that fell on a top layer which is gone stays in the pack; without a pack nothing holds it
    gone = jnp.asarray([0.0, 1.0, 1.0, 1.0, 1.0])
    s = s._replace(swe_ice=s.swe_ice * gone, swe_liq=s.swe_liq * gone)
    assert (s.soot[1:, 0] > 0.0).all() and float(s.swe_ice[1:, 0].max()) == 0.0
    r = _remap_equal_mass(s, top)
    for a, b in ((r.soot, s.soot), (r.dust, s.dust)):
        np.testing.assert_allclose(jnp.sum(a, -1)[1:], jnp.sum(b, -1)[1:], rtol=1e-12)
    none = _remap_equal_mass(s._replace(swe_ice=0.0 * s.swe_ice, swe_liq=0.0 * s.swe_liq), top)
    assert float(none.soot.max()) == 0.0


# dzmin, dzmax_u and dzmax_l of CTSM's SnowHydrologyMod [cm]
_CTSM_MIN, _CTSM_UP, _CTSM_LOW = [1.0, 1.5, 2.5, 5.5], [2.0, 5.0, 11.0, 23.0], [3.0, 7.0, 18.0, 41.0]


def _ctsm_layers(q):
    """CombineSnowLayers and DivideSnowLayers for the layers there are, top first (at most 5);
    ``q`` (layers, contents), the first content being the thickness [cm]."""
    q, i, kept = list(q), 0, 0
    while len(q) > 1 and i < len(q):
        if q[i][0] >= _CTSM_MIN[min(kept, 3)]:
            i, kept = i + 1, kept + 1
            continue
        up = i > 0 and (i == len(q) - 1 or q[i - 1][0] < q[i + 1][0])  # the thinner neighbour
        a = i - 1 if up else i
        q[a:a + 2] = [q[a] + q[a + 1]]                                 # looked at again if merged downward
    k = 0
    while k < len(q) and k < 4:
        if k == len(q) - 1 and q[k][0] > _CTSM_LOW[k]:
            q[k:] = [q[k] / 2] * 2
        if k < len(q) - 1 and q[k][0] > _CTSM_UP[k]:
            keep = _CTSM_UP[k] / q[k][0]
            q[k + 1], q[k] = q[k + 1] + (1 - keep) * q[k], keep * q[k]
        k += 1
    return np.array(q)


@jax.jit
def _our_layers(q):
    h, w, soot, aged = q.T[:, None]
    r = _remap_equal_mass(SnowColumnState(w, 0.0 * w, 0.0 * w + _TF - 5.0, 100.0 * w / h, aged / w, soot, soot), CLM5_TOP_M)
    return jnp.stack([100.0 * r.swe_ice / r.density, r.swe_ice, r.soot, r.radius * r.swe_ice], axis=-1)[0]


@pytest.mark.parametrize("melt, snow, days, soot_off, age_off",
                         [(5.0, 0.0, 20, (1.0, 1.34), (1.0, 1.0)), (3.0, 1.0, 40, (1.0, 1.34), (0.97, 1.06)),
                          (0.0, 1.0, 60, (1.0, 1.34), (1.0, 1.26)), (0.0, 0.05, 60, (0.99, 1.01), (0.99, 1.01))])
def test_the_top_of_the_pack_is_stirred_and_renewed_as_with_ctsms_layers(melt, snow, days, soot_off, age_off):
    """Soot, and the age of the snow, of the top 5 kg/m2 over CTSM's own rules for merging and
    splitting layers: 120 kg/m2 that melt from the top and leave their soot, or lie under
    ``snow`` [kg/m2/day] that falls every third day at 100 kg/m3 and settles toward 300."""
    def half_hour(q, falls):
        q = np.array(q, float)
        q[:, 3] += q[:, 1] / 48                                        # a day older each day
        q[0] += [falls, falls, 0.002, 0.0]
        off = melt / 48
        for x in q:
            here = min(off, x[1] * (1 - 1e-6))
            x[[0, 1, 3]] *= 1 - here / x[1]
            off -= here
        q[:, 0] *= 1 - np.clip(1 - q[:, 1] / q[:, 0] / 3.0, 0.0, None) / 16
        return q

    def top(q, j):
        part = np.diff(np.minimum(np.r_[0.0, np.cumsum(q[:, 1])], 5.0))
        return (part * q[:, j] / q[:, 1]).sum()
    start = np.array([[40.0, 120.0, 120.0, 1200.0]])
    ours, theirs, ratios, moved = np.repeat(start / 5, 5, axis=0), start, [], 0
    for _ in range(9):
        ours, theirs = np.asarray(_our_layers(ours)), _ctsm_layers(theirs)
    for _ in range(4):
        total = np.zeros((2, 2))
        for t in range(12 * days):
            falls = snow * 3 / 12 if t % 144 < 12 else 0.0
            before = half_hour(ours, falls)
            ours, theirs = np.asarray(_our_layers(before)), _ctsm_layers(half_hour(theirs, falls))
            np.testing.assert_allclose(ours.sum(0), before.sum(0), rtol=1e-12)
            moved += np.abs(ours - before).max() > 1e-6
            total += [[top(q, j) for j in (2, 3)] for q in (ours, theirs)]
        ratios.append(total[0] / total[1])
    assert moved > 12 * days          # it had work to do in at least a quarter of the half hours
    # both lost the same mass and kept the same soot; the age that melts away depends on which
    # snow is on top (each step of the rule keeps it, above)
    np.testing.assert_allclose(ours.sum(0)[1:3], theirs.sum(0)[1:3], rtol=1e-9)
    for got, (low, high) in zip(np.transpose(ratios), (soot_off, age_off)):
        assert low - 1e-6 <= got.min() and got.max() <= high + 1e-6, ratios


def test_new_snow_and_frozen_water_change_the_grains():
    cold = SnowColumnState(*(jnp.asarray([[x]]) for x in (4.0, 0.0, _TF - 15.0, 200.0, 300.0, 1e-7, 1e-5)))
    one = SNICAR._replace(n_layers=1)
    s = snow_add_mass(cold, jnp.asarray([1.0]), jnp.asarray([_TF - 15.0]), rho_fresh=100.0)
    assert float(s.radius[0, 0]) == pytest.approx((4.0 * 300.0 + 129.526) / 5.0)
    assert float(s.soot[0, 0]) == 1e-7                                         # the snow falls clean
    # rain that freezes in cold snow, and liquid water that freezes in a layer: large grains
    wet = snow_add_mass(cold, 0.0, jnp.asarray([_TF]), rain=jnp.asarray([0.2]), T_rain=jnp.asarray([_TF]))
    assert float(wet.swe_liq[0, 0]) == 0.0
    assert float(wet.radius[0, 0]) == pytest.approx((4.0 * 300.0 + 0.2 * 1000.0) / 4.2)
    s, _, _ = snow_phase_and_percolate(cold._replace(swe_liq=jnp.asarray([[0.1]])), one)
    frozen = 0.1 - float(s.swe_liq[0, 0])
    assert frozen > 0.05 and float(s.radius[0, 0]) == pytest.approx((300.0 * (4.1 - frozen) + 1000.0 * frozen) / 4.1)
    # snow that melts keeps its grains
    s, _, _ = snow_phase_and_percolate(cold._replace(T=jnp.asarray([[_TF + 20.0]])), one)
    assert float(s.swe_liq[0, 0]) > 0.0 and float(s.radius[0, 0]) == 300.0


def test_meltwater_takes_little_soot_and_dust_along():
    """By hand in CLM5's order: each layer first receives what comes from above, then gives the
    washed share of its content per mass of water left, never more than it holds."""
    s = SnowColumnState(swe_ice=jnp.asarray([[2.0, 5.0], [0.01, 5.0]]), swe_liq=jnp.asarray([[3.0, 1.0], [2.0, 0.0]]),
                        T=jnp.full((2, 2), _TF), density=jnp.full((2, 2), 300.0), radius=jnp.full((2, 2), 500.0),
                        soot=jnp.asarray([[4e-7, 1e-7], [4e-7, 1e-7]]), dust=jnp.asarray([[2e-5, 1e-5], [2e-5, 1e-5]]))
    new, drain, _ = snow_phase_and_percolate(s, SNICAR._replace(n_layers=2))
    left = np.asarray(new.swe_ice + new.swe_liq)
    d1 = np.asarray(s.swe_ice + s.swe_liq)[:, 0] - left[:, 0]
    d2 = np.asarray(drain)
    assert (d1 > 1.0).all() and (d2 > 0.0).all()
    for k, share in (("soot", SOOT_WASHED), ("dust", DUST_WASHED)):
        a, b = np.asarray(getattr(s, k)).T
        out1 = np.minimum(share * d1 / left[:, 0], 1.0) * a
        out2 = np.minimum(share * d2 / left[:, 1], 1.0) * (b + out1)
        np.testing.assert_allclose(getattr(new, k), np.stack([a - out1, b + out1 - out2], 1), rtol=1e-12)
    assert float(new.soot[1, 0]) == 0.0                                        # a thin wet layer loses all of it
    gone, _, _ = snow_phase_and_percolate(s._replace(T=jnp.full((2, 2), _TF + 400.0)), SNICAR._replace(n_layers=2))
    assert float(jnp.sum(gone.swe_ice)) == 0.0


def test_the_water_and_heat_do_not_feel_the_grains():
    """The same pack with and without grains, soot and dust, twenty steps of snowfall and melt."""
    a, b = _dirty(), _clean(_dirty())
    zero, dt = jnp.zeros(3), 1800.0
    soot, melted = jnp.sum(a.soot, -1), jnp.zeros(3)
    for k in range(20):
        w = (jnp.full(3, 1e-4), jnp.full(3, _TF - 2.0), jnp.full(3, -20.0 if k < 10 else 150.0), zero, dt)
        a, drain, _ = step_snow_column(a, *w, SNICAR, wind=_W)
        b, _, _ = step_snow_column(b, *w, SNICAR._replace(albedo="age"), wind=_W)
        for x, y in zip(_clean(a), b):
            assert x is y is None or np.array_equal(x, y)
        melted = melted + drain
        if k < 9:
            np.testing.assert_allclose(jnp.sum(a.soot, -1), soot, rtol=1e-12)  # nothing drains: nothing leaves
            assert (melted == 0.0).all()
    assert (melted > 0.0).all() and (jnp.sum(a.soot, -1) < soot).all()


def test_the_end_of_the_step():
    """Soot and dust settle on the uppermost snow there is; warm and wet snow grows faster."""
    s = _dirty()._replace(T=jnp.asarray([[_TF - 40.0] * 5, [_TF - 2.0] * 5, [_TF] * 5]))
    s = s._replace(swe_ice=s.swe_ice.at[0].set(0.0), swe_liq=jnp.asarray([[0.0]] * 2 + [[0.3]]) * jnp.ones(5),
                   soot=s.soot.at[0].set(0.0))
    new = snow_grains(s, jnp.full(3, 0.7), jnp.full(3, _TF - 1.0), 0.02, jnp.full(3, 1e-9), jnp.full(3, 1e-7), 1800.0, SNICAR)
    np.testing.assert_allclose(new.soot - s.soot, [[0.0] * 5] + [[1e-9, 0, 0, 0, 0]] * 2, atol=1e-20)
    np.testing.assert_allclose(jnp.sum(new.dust - s.dust, -1), [0.0, 1e-7, 1e-7], rtol=1e-9)
    grown = np.asarray(new.radius - s.radius)[1:]
    assert (grown >= 0.0).all() and grown[1, 0] > 2.0 * grown[0, 0]
    s = s._replace(swe_ice=s.swe_ice.at[1, :2].set(0.0), swe_liq=0.0 * s.swe_liq)    # the upper two have melted
    new = snow_grains(s, jnp.full(3, 0.7), jnp.full(3, _TF - 1.0), 0.02, jnp.full(3, 1e-9), jnp.full(3, 1e-7), 1800.0, SNICAR)
    np.testing.assert_allclose((new.soot - s.soot)[1], [0, 0, 1e-9, 0, 0], atol=1e-20)


def test_who_carries_grains():
    for state in (initial_snow_state((2,), SNICAR), seed_snow_state(jnp.asarray([0.0, 30.0]), jnp.asarray([260.0] * 2), SNICAR)):
        np.testing.assert_allclose(state.radius, RADIUS_MIN_UM)
        assert float(jnp.sum(state.soot + state.dust)) == 0.0
    assert initial_snow_state((2,), CFG)[4:] == (None, None, None)
    with pytest.raises(ValueError, match="SnowColumnConfig.albedo"):
        initial_snow_state((2,), CFG._replace(albedo="bright"))


def test_brightness_of_a_pack():
    """Thick clean fresh snow is bright; soot darkens the visible; no snow shows the ground."""
    ground = jnp.asarray([[0.1, 0.25]] * 3)
    s = seed_snow_state(jnp.asarray([0.0, 60.0, 60.0]), jnp.full(3, 260.0), SNICAR)
    s = s._replace(soot=s.soot.at[2].set(5e-7 * s.swe_ice[2]))
    a = np.asarray(snow_albedo_by_band(s, jnp.full(3, 0.5), ground, SNICAR))
    np.testing.assert_allclose(a[0], np.asarray(ground[0])[:, None] * np.ones(2), atol=0.01)
    assert (a[1, 0] > 0.95).all() and (a[1, 1] > 0.6).all() and (a[1, 0] - a[2, 0] > 0.03).all()
