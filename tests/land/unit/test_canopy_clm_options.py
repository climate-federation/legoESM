"""CLM options of the two-leaf canopy: leaf surface layer, photoperiod, light taken by stems, plant mixture.

Reference: CLM4.5 technical note (NCAR/TN-503+STR), eqs. 8.1, 8.24-8.25 and 8.31-8.35.
"""
from __future__ import annotations

import sys
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.solar import solar_declination
from legoesm.land.boundary_data import (
    apply_canopy_updater, make_step_land_params_updater, precompute_canopy_updater, slice_canopy_updater,
    surface_data_to_land_params)
from legoesm.land.boundary_data.builders import build_canopy_params
from legoesm.land.boundary_data.gap_fill import bare_canopy_params, fill_land_param_gaps
from legoesm.land.canopy import radiative_transfer, solver
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.canopy.energy_balance import _GS_MIN_MOL, _ball_berry_leaf_surface, _medlyn_leaf_surface
from legoesm.land.canopy.solver import canopy_forward, solve_canopy_closure_diag
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.multilayer_land import init_multilayer_land_state, step_multilayer_land_with_diagnostics
from legoesm.land.stomata import ball_berry_gs
from legoesm.land.surface_params import CLM5_PFT_NAMES
from legoesm.land.surface_scheme import TwoLeafCanopyConfig, two_leaf_canopy
from legoesm.thermo import (
    latent_heat_sublimation, latent_heat_vaporization, saturation_specific_humidity, saturation_vapor_pressure_aerk, vapor_pressure_from_specific_humidity)
from tests.land.unit.test_canopy_warm_start import _X0, _bundle

CA, PS = 410.0, 1.0e5


@pytest.fixture(autouse=True)
def _x64():
    """Double precision for these tests only."""
    before = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _run(monkeypatch=None, lp_changes=None, w=1.0, **config):
    """Six columns, humid to dry, C3 and C4; returns the fluxes and the light partition used."""
    seen = []
    if monkeypatch is not None:
        for name in ("canopy_shortwave_rt", "canopy_shortwave_two_stream"):
            real = getattr(radiative_transfer, name)
            monkeypatch.setattr(two_leaf_canopy, name, lambda *a, real=real: seen.append(real(*a)) or seen[-1])
    photoperiod = config.pop("photoperiod", None)
    n = 6
    full = lambda v: jnp.full(n, v)
    lp = bare_canopy_params(n)._replace(
        LAI=jnp.asarray([4.5, 4.5, 2.0, 2.0, 1.0, 1.0]), FNonVeg=full(0.0), hc=full(5.0), CI=full(0.75),
        fC4=jnp.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]), Vcmax25_C3_leaf=full(60.0), Vcmax25_C4_leaf=full(50.0),
        m_C3=full(9.0), m_C4=full(4.0), b0_C3=full(0.01), b0_C4=full(0.04), TgC=full(22.0), SAI_dom=full(0.8),
        **{k: full(v) for k, v in radiative_transfer.two_stream_leaf_optics("DBF").items()})
    lp = lp._replace(**(lp_changes or {}))
    forcing = AtmToSurface(
        T_lowest=full(298.0), q_lowest=jnp.asarray([0.018, 0.006] * 3), u_lowest=full(3.0), v_lowest=full(0.0),
        p_lowest=full(98000.0), p_surface=full(PS), rho_lowest=full(1.17), sw_down=full(700.0), lw_down=full(390.0),
        cos_zenith=full(0.8), precip_total=full(0.0), precip_snow=full(0.0), co2_ppmv=full(CA), has_radiation=True,
        has_precipitation=False)
    out = two_leaf_canopy.compute_two_leaf_canopy_fluxes(
        T_soil_top=full(297.0), forcing=forcing, canopy_config=TwoLeafCanopyConfig(max_iters=60, **config),
        land_config=MultiLayerLandConfig(), canopy_params=lp, w_frac_rz=full(w), wind_speed=full(3.0),
        wind_dir_x=full(1.0), wind_dir_y=full(0.0), soil_thermal_fn=lambda g, dt_: full(297.0), dt=1800.0,
        photoperiod=photoperiod)
    return out, (seen[0] if seen else None), lp


# --- leaf surface layer ------------------------------------------------------------------------------------------

def test_leaf_surface_closure_solves_clms_equations():
    A, rh, gb, b0 = (v.ravel() for v in np.meshgrid(
        [-2.0, 0.0, 2.0, 15.0, 40.0], [0.05, 0.3, 0.8, 1.0], [0.2, 1.0, 5.0], [0.0, 0.01, 0.04]))
    m = 9.0
    gs, ci = map(np.asarray, _ball_berry_leaf_surface(*map(jnp.asarray, (A, rh)), CA, jnp.asarray(gb), m, jnp.asarray(b0)))
    A = np.maximum(A, 0.0)
    cs = CA - 1.4 * A / gb                                   # eq. 8.31, CO2 at the leaf surface
    hs = (gb * rh + gs) / (gb + gs)                          # eq. 8.32, humidity at the leaf surface
    want = m * A * hs / cs + b0                              # eq. 8.1
    free = gs > _GS_MIN_MOL
    assert free.sum() > 150
    np.testing.assert_allclose(gs[free], want[free], rtol=1e-10)
    np.testing.assert_allclose(ci, cs - 1.6 * A / gs, rtol=1e-10, atol=1e-9)                 # everywhere, no clip
    np.testing.assert_allclose(gs[(A == 0) & (b0 > 0)], b0[(A == 0) & (b0 > 0)], rtol=1e-12)
    assert np.isfinite(gs).all() and (gs >= _GS_MIN_MOL).all() and (ci[A == 0] == CA).all()


def test_leaf_surface_closure_without_boundary_layer_is_ball_berry():
    A, rh = jnp.asarray([0.0, 5.0, 20.0]), jnp.asarray([0.9, 0.6, 0.3])
    gs, _ = _ball_berry_leaf_surface(A, rh, CA, 1e9, 9.0, 0.01)
    np.testing.assert_allclose(gs, ball_berry_gs(A, rh, CA, 9.0, 0.01), rtol=1e-6)


@pytest.mark.parametrize("A, gb", [(5.0, 1.0), (30.0, 0.3), (0.5, 4.0)])
def test_leaf_surface_closure_derivatives(A, gb):
    check_grads(lambda a, r, g, m: _ball_berry_leaf_surface(a, r, CA, g, m, 0.01), (A, 0.6, gb, 9.0), order=2,
                modes=("fwd", "rev"), rtol=1e-5)


CLM = CanopyConfig(stomatal_model="ball_berry_clm", max_iters=300)
DRY_C4 = dict(fC4=1.0, Vcmax25_Sun=0.0, Vcmax25_Sh=0.0, m=0.4, b0=0.004, Vcmax25_C4Sun=8.0, Vcmax25_C4Sh=5.0)
LEAVES = {"humid C3": dict(q_atm=0.016, ASW_Sun=500.0), "30 % leaves, C3": dict(leaf_share=0.3), "dry air C3": dict(q_atm=0.004), "calm C3": dict(ur=0.3), "stressed C4": DRY_C4,
          "C4": dict(DRY_C4, m=4.0, b0=0.04, Vcmax25_C4Sun=80.0, Vcmax25_C4Sh=50.0)}


def _solve(cfg=CLM, **forcing):
    b = _bundle(**{k: jnp.asarray(v) for k, v in forcing.items()})
    x, _, ok, *_ = solve_canopy_closure_diag(_X0, b, cfg)
    return b, x, ok, canopy_forward(x, b, cfg.LE_module, cfg.stomatal_model, cfg.le_cap_mode, cfg.use_ta_for_photosynthesis,
                                    cfg.rh_cap_smoothing_width, cfg.zeta_cap_smoothing_width, cfg.most_n_iters)


@pytest.mark.parametrize("LE_module", ["BT", "PM"])
@pytest.mark.parametrize("name", LEAVES)
def test_solved_canopy_satisfies_clms_leaf_surface_equations(name, LE_module):
    """Uptake and supply agree at the solution.  The boundary layer comes from the sensible heat, H = rho cp (Tf - Tc) / Rb,
    not from the CO2; the humidity from the canopy air's vapour over saturation at each leaf's OWN temperature.  Among
    stems the leaves have their share of that boundary layer, and the reported conductance is that of the stomata alone."""
    b, x, ok, out = _solve(CLM._replace(LE_module=LE_module), **LEAVES[name])
    assert bool(ok)
    Tc, e_c, ci = float(x[4]), float(vapor_pressure_from_specific_humidity(x[5], b.Ps)), np.asarray(x[2:4])
    for k, leaf in enumerate(("Sun", "Sh")):
        Tf, An, H = float(x[k]), float(out[f"An_{leaf}"]), float(out[f"H_{leaf}"])
        assert abs(Tf - Tc) > 1e-5 and An > 0
        mol = float(b.Ps) / (constants.R_universal * Tf)                                                  # m s-1 -> mol m-2 s-1
        gb = mol * H / (float(b.rhoa) * float(b.Cp) * (Tf - Tc)) * LEAVES[name].get("leaf_share", 1.0)
        gs = mol * float(out[f"gs_{leaf}"])
        cs = float(b.Ca) - 1.4 * An / gb
        np.testing.assert_allclose(cs - 1.6 * An / gs, ci[k], rtol=2e-3, atol=0.2)            # eq. 8.31
        rh = e_c / float(saturation_vapor_pressure_aerk(Tf))
        assert rh < 0.95                                                                     # clear of the smooth cap at 1
        np.testing.assert_allclose(gs, float(b.m) * An * (gb * rh + gs) / (gb + gs) / cs + float(b.b0), rtol=2e-3)
    if name == "stressed C4":
        assert ci.max() < 0.1 * float(b.Ca)                   # a floor there would let uptake exceed the supply


def test_reported_conductance_of_very_few_leaves_in_single_precision():
    """Leaves of a millionth of the canopy: their own boundary layer dwarfs the stomata, which must still be reported."""
    x = jnp.asarray([298.0, 297.5, 280.0, 285.0, 297.0, 0.012])
    def gs(dtype):
        b = jax.tree.map(lambda v: v.astype(dtype), _bundle(leaf_share=jnp.asarray(1e-6), Vcmax25_Sun=jnp.asarray(4e-5), Vcmax25_Sh=jnp.asarray(2e-5)))
        out = canopy_forward(x.astype(dtype), b, CLM.LE_module, CLM.stomatal_model, CLM.le_cap_mode, CLM.use_ta_for_photosynthesis,
                             CLM.rh_cap_smoothing_width, CLM.zeta_cap_smoothing_width, CLM.most_n_iters)
        return np.asarray([out["gs_Sun"], out["gs_Sh"]], float)
    np.testing.assert_allclose(gs(jnp.float32), gs(jnp.float64), rtol=2e-3)


@pytest.mark.parametrize("fSun", [0.06, 0.08, 0.1])
def test_few_sunlit_leaves_keep_the_blend_of_both_leaf_equations(fSun):
    """Where the solver leans the sunlit leaf on the shaded one, its CO2 row is a blend; the form that bounds trial
    states must not shift that blend."""
    b, x, ok, out = _solve(**dict(DRY_C4, fSun=fSun, Vcmax25_C4Sun=2.0, ASW_Sun=60.0, APAR_Sun=80.0))
    assert bool(ok)
    # the sunlit temperature is a blend too, so the boundary layer comes from the shaded leaves, by area
    Rb_Sh = float(b.rhoa) * float(b.Cp) * float(x[1] - x[4]) / float(out["H_Sh"])
    mol = float(b.Ps) / (constants.R_universal * float(x[0]))
    gb = mol / Rb_Sh * fSun / (1 - fSun)
    supply = float(b.Ca) - float(out["An_Sun"]) * (1.4 / gb + 1.6 / (mol * float(out["gs_Sun"])))
    w = 0.5 * (1 - np.tanh((fSun - 0.08) / 0.03))
    np.testing.assert_allclose(w * float(x[2] - x[3]) + (1 - w) * (float(x[2]) - supply), 0.0, atol=0.3)


def test_leaf_surface_layer_at_night_and_in_full_drought():
    night = dict(APAR_Sun=0.0, APAR_Sh=0.0, ASW_Sun=0.0, ASW_Sh=0.0, ASW_Soil=0.0, SZA=90.0, fSun=0.5)
    drought = dict(m=0.0, b0=0.0, Vcmax25_Sun=0.0, Vcmax25_Sh=0.0)
    for forcing, gs in ((night, 0.01), (drought, _GS_MIN_MOL), (dict(night, **drought), _GS_MIN_MOL)):
        b, x, ok, out = _solve(**forcing)
        assert bool(ok) and float(out["An_Sun"]) == float(out["An_Sh"]) == 0.0
        np.testing.assert_allclose(x[2:4], b.Ca, rtol=1e-6)
        np.testing.assert_allclose(float(out["gs_Sh"]) * float(b.Ps) / (constants.R_universal * float(x[1])), gs, rtol=2e-3)


@pytest.mark.parametrize("name, value, step", [("cv", 0.01, 1e-5), ("m", 9.0, 1e-2), ("Vcmax25_Sun", 40.0, 0.05),
                                               ("q_atm", 0.010, 1e-5)])
def test_leaf_surface_layer_gradient_through_the_solve(monkeypatch, name, value, step):
    # The default stop leaves ~1e-4 K in the root, which differences amplify and reverse mode does not see.
    monkeypatch.setattr(solver, "_LM_RTOL", 1e-20)
    monkeypatch.setattr(solver, "_LM_ATOL", 1e-20)
    uptake = lambda v: _solve(**{name: v})[3]["Agross_Sun"]
    ad, fd = float(jax.grad(uptake)(value)), float(uptake(value + step) - uptake(value - step)) / (2 * step)
    assert fd != 0.0
    np.testing.assert_allclose(ad, fd, rtol=1e-4)


# --- CLM5's Medlyn stomata ---------------------------------------------------------------------------------------

MEDLYN = CanopyConfig(stomatal_model="medlyn_clm", max_iters=300)
_C3_LEAF = dict(m=4.12, b0=1e-4)                                # Medlyn slope [kPa^0.5] and intercept


def test_medlyn_closure_is_clm5s():
    """PhotosynthesisMod.F90 ci_func_PHS: its quadratic in umol m-2 s-1, and the equation that it solves."""
    A, D, gb, g0 = (v.ravel() for v in np.meshgrid([0.0, 0.5, 5.0, 15.0, 40.0], [0.05, 0.6, 2.0, 5.0],
                                                   [0.2, 1.0, 5.0], [1e-4, 0.01]))
    g1 = 4.12
    gs, ci = map(np.asarray, _medlyn_leaf_surface(*map(jnp.asarray, (A, D)), CA, jnp.asarray(gb), g1, jnp.asarray(g0)))
    cs = CA - 1.4 * A / gb
    term = 1.6 * A / cs
    b = -(2.0 * (g0 + term) + (g1 * term) ** 2 / (gb * D))
    c = g0 * g0 + (2.0 * g0 + term * (1.0 - g1 * g1 / D)) * term
    np.testing.assert_allclose(gs, 0.5 * (-b + np.sqrt(b * b - 4 * c)), rtol=1e-9)
    np.testing.assert_allclose(gs, g0 + term * (1.0 + g1 / np.sqrt(D * gb / (gb + gs))), rtol=1e-9)
    np.testing.assert_allclose(ci, cs - 1.6 * A / gs, rtol=1e-10, atol=1e-9)
    asleep, _ = _medlyn_leaf_surface(jnp.asarray(-1.0), 1.0, CA, 1.0, g1, 1e-4)
    assert float(asleep) == 1e-4


@pytest.mark.parametrize("A, D, gb", [(5.0, 1.0, 1.0), (30.0, 0.3, 0.3), (0.5, 3.0, 4.0)])
def test_medlyn_closure_derivatives(A, D, gb):
    check_grads(lambda a, d, g, m: _medlyn_leaf_surface(a, d, CA, g, m, 1e-4), (A, D, gb, 4.12), order=2,
                modes=("fwd", "rev"), rtol=1e-5)
    assert np.isfinite(jax.grad(lambda a: _medlyn_leaf_surface(a, D, CA, gb, 4.12, 1e-4)[0])(1e-12))      # uptake ends


# leaf temperature [K] and vapour pressure of the canopy air [Pa]; default smooth floor over CLM5's hard one,
# relative (measured 2026-12-28)
_DEFICIT = {"dry": (303.0, 1500.0, 0.0), "humid": (293.0, 2250.0, 0.17535465136238937),
            "at the switch": (293.0, 2261.8590612386156, 0.32049171802990184),
            "below the floor": (293.0, 2290.0, 0.11990112195375868),
            "over-saturated": (283.0, 1300.0, 3.244176253192066e-06)}


@pytest.mark.parametrize("name", _DEFICIT)
def test_vapour_deficit_floor(name):
    """RULE 5: CLM5's max(deficit, 50 Pa) at the hard limit, the default's recorded gap, a gradient through it."""
    Tf, e, gap = _DEFICIT[name]
    deficit = lambda e_, w: solver._stomatal_humidity("medlyn_clm", e_, 0.0, Tf, w)
    ref = max(float(saturation_vapor_pressure_aerk(Tf)) - e, 50.0)
    np.testing.assert_allclose(float(deficit(e, 1e-9)), ref, rtol=1e-6)
    width = CanopyConfig().rh_cap_smoothing_width
    np.testing.assert_allclose(float(deficit(e, width)) / ref - 1.0, gap, rtol=1e-6, atol=1e-12)
    check_grads(lambda e_: deficit(e_, width), (e,), order=1, modes=("rev",), rtol=1e-5)
    assert float(jax.grad(deficit)(e, width)) < 0.0


@pytest.mark.parametrize("name, forcing", [
    ("humid", dict(q_atm=0.016)), ("dry air", dict(q_atm=0.004)), ("calm", dict(ur=0.3)),
    ("C4", dict(fC4=1.0, Vcmax25_Sun=0.0, Vcmax25_Sh=0.0, m=1.62, Vcmax25_C4Sun=30.0, Vcmax25_C4Sh=20.0))])
def test_solved_canopy_satisfies_clm5s_medlyn_equations(name, forcing):
    """At the solution: CO2 and vapour deficit at the leaf surface, the deficit against each leaf's OWN temperature."""
    b, x, ok, out = _solve(MEDLYN, **{**_C3_LEAF, **forcing})
    assert bool(ok)
    Tc, e_c, ci = float(x[4]), float(vapor_pressure_from_specific_humidity(x[5], b.Ps)), np.asarray(x[2:4])
    for k, leaf in enumerate(("Sun", "Sh")):
        Tf, An, H = float(x[k]), float(out[f"An_{leaf}"]), float(out[f"H_{leaf}"])
        assert abs(Tf - Tc) > 1e-5 and An > 0
        mol = float(b.Ps) / (constants.R_universal * Tf)
        gb = mol * H / (float(b.rhoa) * float(b.Cp) * (Tf - Tc))
        gs, cs = mol * float(out[f"gs_{leaf}"]), float(b.Ca) - 1.4 * An / gb
        D = (float(saturation_vapor_pressure_aerk(Tf)) - e_c) / 1000.0
        assert D > 0.3                                                                       # clear of the smooth floor
        np.testing.assert_allclose(cs - 1.6 * An / gs, ci[k], rtol=2e-3, atol=0.2)
        want = float(b.b0) + 1.6 * An / cs * (1.0 + float(b.m) / np.sqrt(D * gb / (gb + gs)))
        np.testing.assert_allclose(gs, want, rtol=2e-3)


def test_drought_lowers_the_capacity_but_not_clm5s_slope(monkeypatch):
    used = []
    real = two_leaf_canopy.CanopyForcingBundle
    monkeypatch.setattr(two_leaf_canopy, "CanopyForcingBundle", lambda **k: used.append(k) or real(**k))
    slope = {"m_C3": jnp.full(6, 4.12), "m_C4": jnp.full(6, 1.62), "b0_C3": jnp.full(6, 1e-4), "b0_C4": jnp.full(6, 1e-4)}
    _run(stomatal_model="medlyn_clm", w=0.4, lp_changes=slope)
    clm5 = used[0]
    used.clear()
    _run(w=0.4)
    np.testing.assert_allclose(clm5["m"], [4.12] * 4 + [1.62] * 2, rtol=1e-12)
    np.testing.assert_allclose(clm5["b0"], 1e-4, rtol=1e-12)
    assert (np.asarray(used[0]["m"]) < 0.5 * np.asarray([9.0] * 4 + [4.0] * 2)).all()
    assert (np.asarray(used[0]["b0"]) < 0.5 * np.asarray([0.01] * 4 + [0.04] * 2)).all()    # the older forms stay stressed
    np.testing.assert_array_equal(clm5["Vcmax25_Sun"], used[0]["Vcmax25_Sun"])


def test_leaf_surface_layer_is_off_by_default():
    assert TwoLeafCanopyConfig().stomatal_model == "ball_berry"
    assert (np.abs(np.asarray(_run(stomatal_model="ball_berry_clm")[0].gpp / _run()[0].gpp) - 1) > 1e-4).all()


# --- photoperiod -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("constant", [False, True])
def test_the_leaves_solve_with_the_latent_heat_they_are_charged(constant, monkeypatch):
    """Independent of the conversion to water downstream: the psychrometric constant of every
    call, the solve's and the final fluxes', holds the option's L; and the vapour the canopy air
    passes on by its own humidity and resistance, times L, is the latent heat."""
    seen, callers = [], set()
    real = solver.canopy_met_variables

    def met(Ps, Tc, q_c, width, lam=None):
        callers.add(sys._getframe(1).f_code.co_name)
        out = real(Ps, Tc, q_c, width, lam)
        jax.debug.callback(lambda *x: seen.append([np.asarray(v) for v in x]), Ps, Tc, out[-1])
        return out
    monkeypatch.setattr(solver, "canopy_met_variables", met)
    jax.clear_caches()                    # a compiled solve would not call the spy
    out, _, _ = _run(constant_latent_heat=constant)
    jax.effects_barrier()
    jax.clear_caches()
    assert len(callers) == 2 and len(seen) > 2, callers
    for Ps, Tc, gamma in seen:
        L = constants.L_v if constant else latent_heat_vaporization(Tc)
        np.testing.assert_allclose(gamma, constants.c_pd / constants.epsilon * Ps / L, rtol=1e-12)
    L = constants.L_v if constant else latent_heat_vaporization(297.0)
    water = out.exchange[1] * (out.q_surface - jnp.asarray([0.018, 0.006] * 3))
    # humid columns, to the solve's own tolerance (in the dry ones the latent heat is capped)
    np.testing.assert_allclose((out.lhflx / L)[::2], water[::2], rtol=2e-3)
    assert constants.L_v / latent_heat_vaporization(297.0) - 1.0 > 0.02


def _land_step(T_air, snow, constant):
    """One land step of forest, grass and bare ground (bare ground alone under snow)."""
    n = 3
    full = lambda v: jnp.full(n, v)  # noqa: E731
    cfg = MultiLayerLandConfig(surface_scheme=TwoLeafCanopyConfig(constant_latent_heat=constant))
    lp = bare_canopy_params(n)
    if snow == 0.0:
        lp = lp._replace(LAI=jnp.asarray([4.0, 1.5, 0.0]), hc=jnp.asarray([20.0, 0.5, 0.1]))
    st = init_multilayer_land_state(n, cfg, T_init=T_air - 1.0)._replace(snow_depth=full(snow))
    f = AtmToSurface(
        sw_down=full(500.0), lw_down=full(0.75 * constants.sigma_sb * T_air**4), precip_total=full(0.0),
        precip_snow=full(0.0), T_lowest=full(T_air),
        q_lowest=0.4 * saturation_specific_humidity(full(T_air), full(PS)), u_lowest=full(5.0),
        v_lowest=full(0.0), p_lowest=full(99000.0), p_surface=full(PS),
        rho_lowest=full(PS / (constants.R_d * T_air)), cos_zenith=full(0.6), co2_ppmv=full(CA),
        has_radiation=full(1.0), has_precipitation=full(1.0))
    _, r, _, so = step_multilayer_land_with_diagnostics(
        st, f, cfg, 1.0, 1800.0, lat=full(0.3), land_params=lp)
    assert int(np.asarray(so.n_held).sum()) == 0
    return r, st.T_soil[:, 0]


@pytest.mark.parametrize("T_air, snow", [(303.0, 0.0), (255.0, 40.0)])
def test_constant_latent_heats_are_clm5s(T_air, snow):
    """CLM5 charges hvap and hsub at every temperature: per kilogram what the atmosphere counts
    its vapour with (plus fusion from snow).  At the surface's temperature it is ~3 % less at
    30 degC.  The water itself hardly moves: its latent heat does."""
    on, _ = _land_step(T_air, snow, True)
    off, charged_at = _land_step(T_air, snow, False)       # at the land's state before the step
    L, law = ((constants.L_s, latent_heat_sublimation) if snow else
              (constants.L_v, latent_heat_vaporization))
    assert (constants.L_v, constants.L_f) == (2.501e6, 3.337e5)  # const-ok: CESM's shr_const_mod
    assert float(on.surface_mass_flux.min()) > 0.0
    rtol = 1e-5 if snow else 1e-9                          # 4e-5 of the ground shows no snow
    np.testing.assert_allclose(on.lhflx, L * on.surface_mass_flux, rtol=rtol)
    np.testing.assert_allclose(off.lhflx, law(charged_at) * off.surface_mass_flux, rtol=rtol)
    if not snow:
        np.testing.assert_allclose(on.surface_mass_flux, off.surface_mass_flux, rtol=0.03)
        assert np.all(np.asarray(on.lhflx / off.lhflx)[:2] > 1.01)


def test_photoperiod_is_clms_day_length_squared():
    lat, doy = (jnp.asarray(v.ravel()) for v in np.meshgrid(np.radians([-85.0, -60.0, -30.0, 0.0, 10.0, 45.0, 66.0, 80.0]),
                                                            np.arange(0.0, 365.0, 7.0)))
    def day_length(la, decl):                                 # eq. 8.25 [s]
        x = -np.sin(la) * np.sin(decl) / (np.cos(la) * np.cos(decl))
        return 2 * 13750.9871 * np.arccos(np.clip(x, -1, 1))
    la, decl = np.asarray(lat), np.asarray(solar_declination(doy + 1.0))
    want = np.clip((day_length(la, decl) / day_length(la, np.sign(la) * np.radians(23.45))) ** 2, 0.01, 1.0)
    got = np.asarray(two_leaf_canopy.photoperiod_factor(lat, doy))
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert got[np.isclose(la, 0.0)].min() > 1 - 1e-9 and got.min() == 0.01             # equator; polar night
    north = np.isclose(la, np.radians(45.0))
    assert np.asarray(doy)[north][got[north].argmax()] == pytest.approx(171, abs=7)      # June
    for dtype in (jnp.float32, jnp.float64):                                           # polar day 1, polar night 0.01
        for day, both in ((172.0, [1.0, 0.01]), (355.0, [0.01, 1.0])):
            poles = two_leaf_canopy.photoperiod_factor(jnp.asarray([np.pi / 2, -np.pi / 2], dtype), jnp.asarray(day, dtype))
            np.testing.assert_allclose(poles, both, rtol=1e-6)


def test_photoperiod_scales_the_capacity():
    factor = jnp.asarray([1.0, 0.3, 0.3, 0.7, 0.7, 0.05])
    on, *_ = _run(photoperiod_capacity=True, photoperiod=factor)
    same, *_ = _run(lp_changes={"Vcmax25_C3_leaf": 60.0 * factor, "Vcmax25_C4_leaf": 50.0 * factor})
    np.testing.assert_array_equal(on.gpp, same.gpp)
    np.testing.assert_array_equal(_run(photoperiod=factor)[0].gpp, _run()[0].gpp)            # read only when switched on
    with pytest.raises(ValueError, match="photoperiod"):
        _run(photoperiod_capacity=True)


# --- stems -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", ["ryu", "two_stream"])
def test_stems_take_light_but_no_capacity(monkeypatch, scheme):
    used = []                                                 # what the leaf solve is handed
    real = two_leaf_canopy.CanopyForcingBundle
    monkeypatch.setattr(two_leaf_canopy, "CanopyForcingBundle", lambda **k: used.append(k) or real(**k))
    out, rt, lp = _run(monkeypatch, stems_in_canopy=True, sw_scheme=scheme)
    base, rt0, _ = _run(monkeypatch, sw_scheme=scheme)
    shade, rt1, _ = _run(monkeypatch, sw_scheme=scheme, lp_changes={"LAI": lp.LAI + 0.8})
    with_stems = used[0]
    if scheme == "ryu":                                       # sunlit leaves by hand: leaves and stems evenly mixed
        L, x = np.asarray(lp.LAI)[:, None], (np.arange(100_000) + 0.5) / 100_000
        kb, CI = 0.5 / 0.8, 0.75
        sunlit = (np.exp(-0.3 * L * x) * CI * np.exp(-kb * CI * (L + 0.8) * x)).mean(1) * L[:, 0]
        np.testing.assert_allclose(rt.Vcmax25_C3Sun, 60.0 * sunlit, rtol=1e-6)
    # the canopy holds the capacity of its leaves, whatever the stems
    for c in ("C3", "C4"):
        total = lambda r: getattr(r, f"Vcmax25_{c}Sun") + getattr(r, f"Vcmax25_{c}Sh")
        np.testing.assert_allclose(total(rt), total(rt0), rtol=1e-9)
    # it absorbs like leaf + stem area ...
    for name in ("APAR_Sun", "APAR_Sh", "ASW_Sun", "ASW_Sh", "ASW_Soil", "fSun"):
        np.testing.assert_allclose(getattr(rt, name), getattr(rt1, name), rtol=1e-12, err_msg=name)
    np.testing.assert_allclose(out.sw_net, shade.sw_net, rtol=1e-12)
    # ... all of that energy enters the energy balance, but the leaves use only their share of the light
    share = np.asarray(lp.LAI / (lp.LAI + 0.8))
    for name, part in (("ASW_Sun", 1.0), ("ASW_Sh", 1.0), ("APAR_Sun", share), ("APAR_Sh", share)):
        np.testing.assert_allclose(with_stems[name], part * np.asarray(getattr(rt, name)), rtol=1e-12, err_msg=name)
    assert (np.asarray(out.gpp) < np.asarray(base.gpp)).all()


@pytest.mark.parametrize("stomata", ["ball_berry", "ball_berry_clm"])
def test_stems_give_off_the_heat_they_absorb(stomata):
    """Sensible heat of the canopy = temperature excess over the boundary layer of leaf + stem area, for leafy, nearly
    leafless and leafless plants; the leafless one takes up no carbon and hardly loses water."""
    LAI = jnp.asarray([4.5, 1.0, 0.1, 1e-3, 1e-7, 0.0])
    out, _, lp = _run(stems_in_canopy=True, stomatal_model=stomata, lp_changes={"LAI": LAI, "fC4": jnp.zeros(6)})
    assert np.asarray(out.converged).all()
    wind = np.sqrt(np.asarray(out.tau_mag) / 1.17)                                       # friction velocity
    rb = 1.0 / (TwoLeafCanopyConfig().cv * np.sqrt(wind / 0.025))
    excess = np.asarray(out.fSun * (out.Tf_Sun - out.T_canopy_air) + (1 - out.fSun) * (out.Tf_Sh - out.T_canopy_air))
    np.testing.assert_allclose(out.H_canopy, 1.17 * constants.c_pd * np.asarray(LAI + 0.8) * excess / rb, rtol=0.02, atol=1.0)
    assert np.abs(np.asarray(out.Tf_Sun - out.T_canopy_air)).max() < 15                  # nothing overheats
    assert abs(float(out.gpp[-1])) < 1e-9 * float(out.gpp[0]) + 1e-10                    # gC m-2 s-1
    assert abs(float(out.LE_canopy[-1])) < 1.0 and float(out.H_canopy[-1]) > 5


@pytest.mark.parametrize("module", ["leaf_energy_balance_bt", "leaf_energy_balance_pm"])
def test_only_the_leaves_transpire(module):
    """A canopy of which the leaves are 30 %: vapour flux of leaves with a boundary layer of their own, heat of all."""
    from legoesm.land.canopy import energy_balance as eb
    Tf, Tc, qc, Rb, share = 303.0, 300.0, 0.012, 12.0, 0.3
    e, es, vpd, rh, d1, d2, gamma = eb.canopy_met_variables(PS, Tc, qc, 0.05)
    common = dict(An=15.0, ASW=200.0, ALW=-20.0, Tf=Tf, Ps=PS, Ca=CA, Tc=Tc, VPD_c=vpd, RH_c=rh, Cp=constants.c_pd, rhoa=1.17,
                  m=9.0, b0=0.01, stomatal_model="ball_berry_clm", le_cap_mode="off")
    common |= (dict(q_f=eb.saturation_specific_humidity(Tf, PS), q_c=qc, lam=constants.L_v) if module.endswith("bt")
               else dict(desTc=d1, ddesTc=d2, gamma_c=gamma))
    f = getattr(eb, module)
    Rn, LE, H, Tnew, gs, ci = f(**common, Rb=Rb, leaf_share=share)
    np.testing.assert_allclose(Tnew, Tc + Rb * H / (1.17 * constants.c_pd), rtol=1e-12)          # heat: the whole canopy
    own = f(**common, Rb=Rb / share)
    np.testing.assert_allclose(ci, own[5], rtol=1e-12)
    np.testing.assert_allclose(1 / (Rb + 1 / gs), 1 / (Rb / share + 1 / own[4]), rtol=1e-12)
    if module.endswith("bt"):
        np.testing.assert_allclose(LE, own[1], rtol=1e-12)


def test_canopy_without_stems_is_unchanged_and_missing_stem_area_raises():
    zero = {"SAI_dom": jnp.zeros(6)}
    np.testing.assert_allclose(_run(stems_in_canopy=True, lp_changes=zero)[0].gpp, _run()[0].gpp, rtol=1e-12)
    with pytest.raises(ValueError, match="SAI_dom"):
        _run(stems_in_canopy=True, lp_changes={"SAI_dom": None})


# --- plant mixture ----------------------------------------------------------------------------------------------

def _surface(years=(2015.0,)):
    """Four columns: tree 0.6 + C4 grass 0.4; the same with cover changing over the years; pure C4 grass; bare."""
    from tests.land.boundary_data.test_land_inputs import _gsd
    tree, c4 = (CLM5_PFT_NAMES.index(k) for k in ("broadleaf_evergreen_tropical", "c4_grass"))
    g = _gsd(ncol=4)
    cover = np.zeros((len(years), 4, len(CLM5_PFT_NAMES)))
    cover[:, 0, tree], cover[:, 0, c4] = 0.6, 0.4
    cover[:, 1, tree] = np.linspace(0.7, 0.55, len(years)); cover[:, 1, c4] = 1 - cover[:, 1, tree]
    cover[:, 2, c4], cover[:, 3, 0] = 1.0, 1.0
    lai = np.zeros((12, 4, len(CLM5_PFT_NAMES)))
    lai[:, :, tree], lai[:, :, c4] = 5.0, np.linspace(0.5, 1.5, 12)[:, None]           # annual mean 1.0
    ones = np.ones((len(years), 4))
    return g._replace(pft_frac=jnp.asarray(cover), lai_monthly=jnp.asarray(lai), years=jnp.asarray(years),
                      soil_color=jnp.asarray([5, 18, 5, 18]),
                      f_land=jnp.asarray(ones), f_lake=jnp.asarray(0 * ones), f_glacier=jnp.asarray(0 * ones)), tree, c4


def test_mixture_weights_each_type_with_its_leaves():
    g, *_ = _surface()
    lp = build_canopy_params(g, 196.0, jnp.full(4, 0.2), plant_mixture=True)
    c4_share = lambda f: (1 - f) * 1.0 / (f * 5.0 + (1 - f) * 1.0)
    np.testing.assert_allclose(lp.fC4, [c4_share(0.6), c4_share(0.7), 1.0, 0.0], rtol=1e-12)
    np.testing.assert_allclose(lp.Vcmax25_C3_leaf, [55.0, 55.0, 0.0, 0.0], rtol=1e-12)
    np.testing.assert_allclose(lp.Vcmax25_C4_leaf, [51.6, 51.6, 51.6, 0.0], rtol=1e-12)
    dominant = build_canopy_params(g, 196.0, jnp.full(4, 0.2))
    np.testing.assert_array_equal(dominant.fC4, [0.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(lp.LAI, dominant.LAI)                                  # leaf area stays the dominant type's


@pytest.mark.parametrize("year", [2000.0, 2004.0, 2010.0])
@pytest.mark.parametrize("transient", [False, True])
def test_step_updater_gives_the_builders_mixture(year, transient):
    """Also for a dominant type that changes, missing cover, a glacier and a column without surface data."""
    g, tree, c4 = _surface((2000.0, 2010.0) if transient else (2010.0,))
    cover, land, ice = (np.array(v) for v in (g.pft_frac, g.f_land, g.f_glacier))
    cover[-1, 1, tree], cover[-1, 1, c4] = 0.2, 0.8                                    # tree in 2000, grass in 2010
    cover[:, 3] = 0.0                                                                  # no cover given
    land[:, 2], ice[:, 2] = 0.1, 0.9                                                   # glacier over the C4 grass
    g = g._replace(pft_frac=jnp.asarray(cover), f_land=jnp.asarray(land), f_glacier=jnp.asarray(ice))
    theta = jnp.full(4, 0.2)
    want = fill_land_param_gaps(build_canopy_params(g, 196.0, theta, plant_mixture=True, year=year), g)
    pre, idx = precompute_canopy_updater(g, plant_mixture=True), np.array([1, 3, 0, 2])
    for inputs, take in ((pre, slice(None)), (slice_canopy_updater(pre, idx), idx)):
        got, _ = apply_canopy_updater(inputs, theta[take], jnp.asarray(196.0), jnp.asarray(year))
        for name in ("fC4", "Vcmax25_C3_leaf", "Vcmax25_C4_leaf", "LAI"):
            np.testing.assert_allclose(getattr(got, name), np.asarray(getattr(want, name))[take], rtol=1e-12, atol=1e-14,
                                       err_msg=name)
    share = float(want.fC4[1])
    assert share == pytest.approx({2000.0: 0.3 / 3.8, 2004.0: 0.5 / 3.0, 2010.0: 0.8 / 1.8}[year if transient else 2010.0])


def test_the_canopy_setting_reaches_both_builders():
    g, *_ = _surface()
    for on in (False, True):
        scheme = TwoLeafCanopyConfig(plant_mixture=on)
        built = surface_data_to_land_params(g, scheme, day_of_year=196.0, theta_top=jnp.full(4, 0.2))
        stepped, _ = make_step_land_params_updater(g, scheme)(jnp.full(4, 0.2), jnp.asarray(196.0), jnp.asarray(2015.0))
        for lp in (built, stepped):
            assert (float(lp.fC4[0]) > 0) is on


@pytest.mark.parametrize("years", [(2015.0,), (2000.0, 2015.0)])
@pytest.mark.parametrize("mixture", [False, True])
def test_capacity_factors_act_on_each_plant_type(mixture, years):
    """Both builders, constant and changing cover: a cell's capacity is that of its scaled types."""
    g, tree, c4 = _surface(years)
    crop = CLM5_PFT_NAMES.index("crop_c3")
    cover, lai = np.array(g.pft_frac), np.array(g.lai_monthly)
    cover[:, 3] = 0.0; cover[:, 3, tree], cover[:, 3, crop] = 0.6, 0.4                 # two C3 types
    lai[:, :, crop] = 2.0
    g = g._replace(pft_frac=jnp.asarray(cover), lai_monthly=jnp.asarray(lai))
    scale = [1.0] * len(CLM5_PFT_NAMES)
    scale[tree], scale[crop], scale[c4] = 1.1, 0.7, 0.6
    both = (0.6 * 5.0 * 55.0 * 1.1 + 0.4 * 2.0 * 100.7 * 0.7) / (0.6 * 5.0 + 0.4 * 2.0)
    want_c3 = [60.5, 60.5, 0.0, both if mixture else 60.5]
    want_c4 = [30.96, 30.96, 30.96, 0.0] if mixture else [0.0, 0.0, 30.96, 0.0]

    def params(**k):
        scheme = TwoLeafCanopyConfig(plant_mixture=mixture, **k).validate()
        yield surface_data_to_land_params(g, scheme, day_of_year=196.0, theta_top=jnp.full(4, 0.2), year=2015.0)
        yield make_step_land_params_updater(g, scheme)(jnp.full(4, 0.2), jnp.asarray(196.0), jnp.asarray(2015.0))[0]

    for lp, plain in zip(params(vcmax25_scale_per_pft=tuple(scale)), params()):
        np.testing.assert_allclose(lp.Vcmax25_C3_leaf, want_c3, rtol=1e-12)
        np.testing.assert_allclose(lp.Vcmax25_C4_leaf, want_c4, rtol=1e-12)
        for name in set(lp._fields) - {"Vcmax25_C3_leaf", "Vcmax25_C4_leaf"}:
            if getattr(plain, name) is not None:
                np.testing.assert_array_equal(getattr(lp, name), getattr(plain, name), err_msg=name)


@pytest.mark.parametrize("bad", [(1.0,) * 16, *((1.0,) * 16 + (x,) for x in (0.0, True, np.bool_(True), float("nan"), 6.0, "1")),
                                 [1.0] * 17, 0.7])                                     # a list would make the config unhashable
def test_capacity_factors_are_checked(bad):
    hash(TwoLeafCanopyConfig(vcmax25_scale_per_pft=(1.0,) * 15 + (2, np.float32(0.7))).validate())
    with pytest.raises(ValueError, match="vcmax25_scale_per_pft"):
        TwoLeafCanopyConfig(vcmax25_scale_per_pft=bad).validate()


def test_photoperiod_reaches_the_land_step():
    from tests.land.unit.test_canopy_snow import _N, _forcing, _params
    cfg = MultiLayerLandConfig(surface_scheme=TwoLeafCanopyConfig(photoperiod_capacity=True))
    state = init_multilayer_land_state(_N, cfg, T_init=288.0, TgC_init=15.0)
    forcing = _forcing((288.0,) * _N)._replace(precip_snow=jnp.zeros(_N), q_lowest=jnp.full(_N, 0.008), sw_down=jnp.full(_N, 400.0))
    lp = _params()._replace(Vcmax25_C3_leaf=jnp.full(_N, 60.0), FNonVeg=jnp.zeros(_N))
    step = lambda doy, lat: step_multilayer_land_with_diagnostics(
        state, forcing, cfg, 1.0, 1800.0, lat=lat, doy=doy, land_params=lp)[3].gpp
    lat = jnp.full(_N, 1.0)
    winter, summer = np.asarray(step(355.0, lat)), np.asarray(step(172.0, lat))
    assert (winter[:2] < 0.5 * summer[:2]).all() and summer[0] > 0
    with pytest.raises(ValueError, match="photoperiod"):
        step(172.0, None)


def test_switches_must_be_plain_booleans():
    for name in ("photoperiod_capacity", "stems_in_canopy", "plant_mixture"):
        assert getattr(TwoLeafCanopyConfig(), name) is False
        with pytest.raises((TypeError, ValueError)):
            TwoLeafCanopyConfig(**{name: "yes"}).validate()
