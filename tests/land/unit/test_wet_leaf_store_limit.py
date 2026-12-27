"""Wet leaves evaporate no more than the water they hold, and smoothly so.

Two defects pinned here: the wetted fraction jumped from 0 to 1e-4 at the first
drop (latent heat was discontinuous in the store), and an hour of wet-leaf
evaporation could exceed the store many times over, the rest being charged to
the root zone.  CLM5 (CanopyFluxesMod) limits it inside the leaf solve.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.canopy.energy_balance import saturation_specific_humidity
from legoesm.land.canopy.interception import (
    InterceptionConfig, validate_interception_config, wetted_fraction,
    wetted_fraction_per_water)
from legoesm.land.canopy.solver import (
    CanopyForcingBundle, canopy_forward, solve_canopy_closure)
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, liquid_soil_water,
    step_multilayer_land_with_diagnostics)
from legoesm.land.richards import dry_floor
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_thermal import SoilThermalConfig
from legoesm.land.surface_scheme import TwoLeafCanopyConfig
from legoesm.thermo import latent_heat_vaporization

_DT, _LAI = 3600.0, 3.0
_PM_EXCESS = 0.02        # allowed excess with Penman-Monteith (this column: 2 % below the store)
_CC = CanopyConfig(max_iters=50)
_HARD_IC = InterceptionConfig(fwet_ramp=0.0, relative_width=0.0)
_HARD_CC = _CC._replace(wet_supply_smoothing_width=0.0)
# A sunny, breezy vegetated column.
_DAY = CanopyForcingBundle(**{k: jnp.asarray(v) for k, v in dict(
    LAI=_LAI, SZA=30.0, La=360.0, epsf=0.97, epss=0.96, fSun=0.45,
    APAR_Sun=900.0, APAR_Sh=150.0, Vcmax25_Sun=70.0, Vcmax25_Sh=70.0,
    Vcmax25_C4Sun=0.0, Vcmax25_C4Sh=0.0, ASW_Sun=300.0, ASW_Sh=80.0,
    ASW_Soil=120.0, Ts_bc=294.0, Ca=415.0, Ps=1.0e5, Ta=295.0, lam=2.45e6,
    Cp=constants.c_pd, rhoa=1.18, Tv_atm=296.8, q_atm=0.010, m=9.0, b0=0.01,
    alf=0.3, TgC=20.0, fC4=0.0, fStress_soil=0.9, ur=3.0, CI=0.75, z0m=0.3,
    displa=3.3, z0=30.0, cv=0.0135, d_leaf=0.04, r_soil_surface=300.0).items()})
_X0 = jnp.array([295.0, 295.0, 290.0, 290.0, 295.0, 0.012])


def _wetted(b, W, ic):
    pai = jnp.asarray(_LAI)
    return b._replace(fwet=wetted_fraction(W, pai, ic),
                      fwet_per_supply=_DT * wetted_fraction_per_water(W, pai, ic))


def _fluxes(x, b, cc=_CC):
    return canopy_forward(x, b, cc.LE_module, cc.stomatal_model, cc.le_cap_mode,
                          cc.use_ta_for_photosynthesis, cc.rh_cap_smoothing_width,
                          cc.zeta_cap_smoothing_width, cc.most_n_iters,
                          cc.wet_supply_smoothing_width)


def _solve(W, ic=InterceptionConfig(), cc=_CC, b=_DAY, x0=_X0):
    """(converged, wet-leaf evaporation, canopy LE [W m-2], unlimited demand);
    water in kg m-2 per step."""
    b = _wetted(b, W, ic)
    x, _, conv = solve_canopy_closure(x0, b, cc)
    f = _fluxes(x, b, cc)
    e_pot = b.rhoa * sum((saturation_specific_humidity(x[i], b.Ps) - x[5]) / f[r]
                         for i, r in ((0, "Rb_Sun"), (1, "Rb_Sh")))
    return (conv, (f["LE_wet_Sun"] + f["LE_wet_Sh"]) / b.lam * _DT,
            f["LE_Sun"] + f["LE_Sh"], b.fwet * e_pot * _DT)


_jsolve = jax.jit(jax.vmap(_solve))
_STORES = jnp.array([1e-12, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.29])


def test_wetted_fraction_is_continuous_and_consistent():
    ic, pai = InterceptionConfig(), jnp.asarray(_LAI)
    W = jnp.logspace(-14, 0, 200)
    f, k = wetted_fraction(W, pai, ic), wetted_fraction_per_water(W, pai, ic)
    np.testing.assert_allclose(k * W, f, rtol=1e-13)
    assert float(f[0]) < 1e-11                    # the old floor gave 1e-4 here
    assert np.all(np.diff(np.asarray(f)) >= 0.0)
    assert float(wetted_fraction(jnp.asarray(0.0), pai, ic)) == 0.0
    slope = float(jax.grad(lambda w: wetted_fraction(w, pai, ic))(0.0))
    assert slope == pytest.approx(float(wetted_fraction_per_water(jnp.asarray(0.0), pai, ic)))
    for w in (0.4e-3 * 0.3, 5e-3 * 0.3):
        check_grads(lambda x: wetted_fraction(x * 1e-3, pai, ic), (w * 1e3,), order=2)


def test_wetted_fraction_hard_limit_and_recorded_gap():
    pai, cap = jnp.asarray(_LAI), 0.3
    x = jnp.array([1e-6, 1e-4, 1.5e-4, 5e-4, 1e-3, 5e-3, 0.5, 0.05 ** (1 / 0.667)])
    clm = jnp.minimum(x ** 0.667, 0.05)
    np.testing.assert_allclose(wetted_fraction(x * cap, pai, _HARD_IC), clm, rtol=1e-13)
    gap = clm - wetted_fraction(x * cap, pai, InterceptionConfig())
    assert float(gap[-1]) == pytest.approx(0.05 * 0.05 / 4)      # where the cap starts
    x, gap = x[:-1], gap[:-1]
    p, y = 0.667, jnp.minimum(x / 1e-3, 1.0)
    np.testing.assert_allclose(
        gap, 1e-3 ** p * (y ** p - (2 - p) * y - (p - 1) * y * y), rtol=1e-9, atol=1e-15)
    assert 0.0 <= float(gap.min()) and float(gap.max()) < 0.09 * 1e-3 ** p


def test_widths_are_validated():
    for bad in (-1.0, 1.5):
        for name in ("fwet_ramp", "relative_width"):
            with pytest.raises(ValueError, match=name):
                validate_interception_config(InterceptionConfig(**{name: bad}))
        with pytest.raises(ValueError, match="wet_supply_smoothing_width"):
            CanopyConfig(wet_supply_smoothing_width=bad).validate()
    validate_interception_config(_HARD_IC)
    _HARD_CC.validate()


@pytest.mark.parametrize("cc, b", [
    (_CC, _DAY),
    (_CC._replace(stomatal_model="ball_berry_clm"), _DAY._replace(leaf_share=jnp.asarray(0.6)))],
    ids=["leaves", "leaves among stems"])
def test_evaporation_is_held_to_the_store(cc, b):
    conv, wet, _, asked = jax.jit(jax.vmap(lambda w: _solve(w, cc=cc, b=b)))(_STORES)
    assert np.all(conv)
    assert float(asked[1]) > 2.0 * float(_STORES[1])      # the limit is active
    assert np.all(np.asarray(wet) <= np.asarray(_STORES) * (1 + 1e-12))
    assert np.all(np.asarray(wet) > 0.0)


def test_hard_limit_is_the_clm5_min_and_default_gap_is_bounded():
    # Without the leaf latent-heat cap, which lowers the flux a little further.
    hard, soft = (jax.jit(jax.vmap(lambda w, c=c: _solve(w, _HARD_IC, c)))
                  for c in (_HARD_CC._replace(le_cap_mode="off"),
                            _CC._replace(le_cap_mode="off")))
    # Once the fraction is capped the demand no longer depends on the store, so
    # the demand of a full canopy is the store at which demand / store = 1.
    stores = jnp.append(_STORES, hard(jnp.array([0.29]))[3][0])
    (ch, wh, _, ah), (cs, ws, _, _) = hard(stores), soft(stores)
    assert np.all(ch) and np.all(cs)
    m = np.minimum(np.asarray(ah), np.asarray(stores))
    np.testing.assert_allclose(wh, m, rtol=1e-6)
    gap = (np.asarray(wh) - np.asarray(ws)) / m
    assert np.all(gap >= -1e-6) and gap.max() <= 0.05 / 4 + 1e-6
    assert gap[-1] > 0.005                               # the smooth form is really on


def test_latent_heat_is_continuous_at_the_first_drop():
    le = np.asarray(_jsolve(jnp.array([0.0, 1e-9, 1e-6]))[2])
    assert abs(le[1] - le[0]) < 1e-5 and abs(le[2] - le[0]) < 1e-2, le


def test_gradient_matches_differences_and_stays_bounded_when_dry():
    wet = lambda w: _solve(w)[1]
    g = jax.jit(jax.vmap(jax.grad(wet)))
    W = jnp.array([1e-4, 1e-3, 1e-2, 0.1])
    fd = (_jsolve(W * (1 + 1e-5))[1] - _jsolve(W * (1 - 1e-5))[1]) / (2e-5 * W)
    np.testing.assert_allclose(g(W), fd, rtol=1e-4, atol=1e-6)
    # Empty store: what a step passes on of a perturbation must stay in [0, 1],
    # or the adjoint of the store grows without bound over a dry spell.
    g0 = float(g(jnp.array([0.0]))[0])
    assert g0 == pytest.approx(float(_jsolve(jnp.array([1e-9]))[1][0]) / 1e-9, rel=1e-3)
    assert 0.0 <= g0 <= 1.0 + 1e-9


def _mixed_sign_leaves():
    """A state (not a root) with a hot sunlit leaf, a cold shaded one and canopy
    air between them, set so that the two fully-wet fluxes cancel."""
    x = jnp.array([302.0, 284.0, 290.0, 290.0, 294.0, 0.0])
    f = _fluxes(x.at[5].set(0.015), _DAY)
    g = 1.0 / jnp.array([f["Rb_Sun"], f["Rb_Sh"]])
    q = saturation_specific_humidity(x[:2], _DAY.Ps)
    return x.at[5].set(jnp.sum(g * q) / jnp.sum(g))


@pytest.mark.parametrize("cap", ["soft", "off", "hard"])
def test_dew_on_one_leaf_does_not_let_the_other_overdraw(cap):
    x, cc = _mixed_sign_leaves(), _CC._replace(le_cap_mode=cap)

    def wet(W):
        f = _fluxes(x, _wetted(_DAY, W, InterceptionConfig()), cc)
        return (f["LE_wet_Sun"] + f["LE_wet_Sh"]) / _DAY.lam * _DT, f["LE_Sun"], f["LE_Sh"]

    w, le_sun, le_sh = jax.vmap(wet)(_STORES)
    assert np.all(np.asarray(le_sun) > 0.0) and np.all(np.asarray(le_sh) <= 0.0)
    assert np.all(np.asarray(w) <= np.asarray(_STORES) * (1 + 1e-12))
    assert float(w[1]) > 0.9 * float(_STORES[1])                  # and it is active
    assert 0.0 <= float(jax.grad(lambda W: wet(W)[0])(0.0)) <= 1.0 + 1e-9


def test_wet_share_is_continuous_across_zero_humidity_gradient_in_pm():
    """Penman-Monteith evaporates where the leaf-air humidity difference is 0, so
    that difference must not switch the wet share on and off."""
    cc, W = _CC._replace(LE_module="PM"), jnp.asarray(1e-4)
    q = saturation_specific_humidity(jnp.asarray(294.0), _DAY.Ps)

    def wet(dT):
        x = jnp.array([294.0 + dT, 294.0 + dT, 290.0, 290.0, 294.0, q])
        f = _fluxes(x, _wetted(_DAY, W, InterceptionConfig()), cc)
        return f["LE_wet_Sun"] + f["LE_wet_Sh"]

    lo, hi = float(wet(-1e-7)), float(wet(1e-7))
    assert lo > 0.0 and hi == pytest.approx(lo, rel=1e-4)


def test_penman_monteith_holds_the_store_to_its_expansion_error():
    conv, wet, _, _ = jax.jit(jax.vmap(
        lambda w: _solve(w, cc=_CC._replace(LE_module="PM"))))(_STORES)
    over = np.asarray(wet) / np.asarray(_STORES) - 1.0
    assert np.all(conv) and over.max() < _PM_EXCESS


def test_single_precision():
    f32 = lambda t: jax.tree.map(lambda v: jnp.asarray(v, jnp.float32), t)
    W = f32(jnp.array([0.0, 1e-9, 1e-6, 1e-3, 0.05, 0.29]))
    run = lambda w: _solve(w, b=f32(_DAY), x0=f32(_X0))
    conv, wet, _, _ = jax.jit(jax.vmap(run))(W)
    assert wet.dtype == jnp.float32 and np.all(conv)
    assert np.all(np.asarray(wet) <= np.asarray(W) * (1 + 1e-5))
    g = jax.jit(jax.vmap(jax.grad(lambda w: run(w)[1])))(W)
    assert np.all(np.isfinite(g)) and np.all((g >= -1e-3) & (g <= 1 + 1e-3)), g


def _run(rain, n=30, W0=2.0e-4, T=295.0, q=0.011, T_soil=290.0, theta=0.3,
         freeze=False):
    """Hourly steps, day/night sun, ``rain`` [kg m-2 s-1] every 12th hour."""
    cfg = MultiLayerLandConfig(
        soil_grid=SoilGridConfig(n_layers=8, total_depth=3.0),
        surface_scheme=TwoLeafCanopyConfig(max_iters=50),
        interception=InterceptionConfig(),
        thermal=SoilThermalConfig(enable_freeze_thaw=freeze))
    o = jnp.ones(1)
    from legoesm.land.canopy import CanopyLandParams
    p = CanopyLandParams(**{k: v * o for k, v in dict(
        LAI=_LAI, hc=5.0, fC4=0.0, FNonVeg=0.0, CI=0.75, kn=0.3,
        Vcmax25_C3_leaf=60.0, Vcmax25_C4_leaf=40.0, m_C3=9.0, m_C4=4.0,
        b0_C3=0.01, b0_C4=0.04, alf=0.3, TgC=20.0, ALB_VIS=0.1, ALB_NIR=0.2,
        emissivity=0.97, rz0m=0.055, rd=0.67).items()})
    st = init_multilayer_land_state(1, cfg, T_init=T_soil, theta_init=theta)
    st = st._replace(W_canopy=W0 * o)
    dz = jnp.asarray(make_soil_grid(cfg.soil_grid).dz)
    if freeze:
        assert float(jnp.max(liquid_soil_water(st.theta_soil, st.T_soil, cfg))) < 0.5 * theta

    def water(s):
        return ((jnp.sum(dz * s.theta_soil[0]) + s.surface_water[0])
                * constants.rho_water + s.W_canopy[0] + s.snow_depth[0])

    def body(s, k):
        mu = jnp.maximum(jnp.cos(2 * jnp.pi * (k - 4) / 24), 0.0)
        P = jnp.where(k % 12 == 0, rain, 0.0)
        f = AtmToSurface(
            sw_down=800 * mu * o, lw_down=360.0 * o, precip_total=P * o,
            precip_snow=0 * o, T_lowest=T * o, q_lowest=q * o,
            u_lowest=3.0 * o, v_lowest=0 * o, p_lowest=0.98e5 * o,
            p_surface=1e5 * o, rho_lowest=1.17 * o, cos_zenith=mu * o,
            co2_ppmv=412 * o, has_radiation=True, has_precipitation=True)
        s2, r, _, so = step_multilayer_land_with_diagnostics(
            s, f, cfg, 1.0, _DT, lat=0 * o, land_params=p)
        res = water(s2) - water(s) - (P - r.surface_mass_flux[0]) * _DT + (
            s2.runoff_surface[0] + s2.runoff_subsurface[0]) * _DT
        # what the wet leaves give off, and the vapour the column gives off in all
        L_v = latent_heat_vaporization(s.T_soil[0, 0])
        wet, net = so.LE_wet_canopy[0] / L_v * _DT, (so.lhflx[0] / L_v + so.condensation[0]) * _DT
        held = jnp.minimum(s.W_canopy[0] + P * jnp.tanh(_LAI) * _DT
                           + so.condensation[0] * _DT, 0.1 * _LAI)
        return s2, (res, wet, held - s2.W_canopy[0], s2.W_canopy[0], so.converged[0], net)

    _, out = jax.jit(lambda s: jax.lax.scan(body, s, jnp.arange(n)))(st)
    return out


@pytest.mark.parametrize("rain, start", [
    (1e-7, {}), (1e-4, {}), (1e-7, dict(theta=dry_floor(MultiLayerLandConfig().hydraulics)[1])),
    (1e-7, dict(T_soil=262.0, T=276.0, q=0.003, freeze=True)), (1e-4, dict(q=0.0165))],
    ids=["traces", "showers", "dry soil", "frozen soil", "dew beside it"])
def test_land_step_draws_all_wet_evaporation_from_the_store(rain, start):
    """The latent heat reported as wet-leaf evaporation is water the store gave
    (less what dew elsewhere in the column offsets): none is charged to the root
    zone, and the column water closes."""
    res, wet, drawn, store, conv, net = map(np.asarray, _run(rain, **start))
    assert conv.all()
    assert np.abs(res).max() < 1e-10, np.abs(res).max()
    assert wet.sum() > 1e-4 and store.min() >= 0.0
    np.testing.assert_allclose(drawn, np.clip(net, 0.0, wet), rtol=0, atol=1e-12)
    assert (wet - net).max() > 1e-4 or start != dict(q=0.0165)      # the dew case is one


def test_land_step_adjoint_of_an_empty_store_is_bounded():
    g = float(jax.grad(lambda w: _run(0.0, n=8, W0=w)[3][-1])(0.0))
    assert 0.0 <= g <= 1.0
