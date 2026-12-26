"""cam_saturation_curves: CAM6's Goff-Gratch curves in CLUBB (liquid,
``saturation_equation = "gfdl"``, clubb_intr.F90:66) and in the cldfrc2m
ice-stratus fraction (``qsat_water``, ``svp_water``, ``svp_ice``,
cldfrc2m.F90:1010, :1023-1024).  Run with JAX_ENABLE_X64=1.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.clouds.cloud_fraction import cam6_ice_stratus_fraction
from legoesm.atmosphere.physics.clouds.config import CloudConfig
from legoesm.atmosphere.physics.turbulence.clubb import (
    SATURATION_FORMULAS,
    CLUBBConfig,
    liquid_saturation,
    sat_mixrat_liq,
    sat_mixrat_liq_gfdl,
)
from tests.unit import test_cam6_cloud_fraction as aist_t
from tests.unit import test_clubb_column_budget as budget_t

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

T_FLOOR = 203.15


# --- independent transcriptions (numpy) -------------------------------------
def _esat_liq_gg(T):
    """saturation.F90 sat_vapor_press_liq_gfdl WITHOUT its clip =
    wv_sat_methods.F90 GoffGratch_svp_water."""
    tb = 373.16
    return 100.0 * 10.0 ** (-7.90298 * (tb / T - 1.0) + 5.02808 * np.log10(tb / T)
                            - 1.3816e-7 * (10.0 ** (11.344 * (1.0 - T / tb)) - 1.0)
                            + 8.1328e-3 * (10.0 ** (-3.49149 * (tb / T - 1.0)) - 1.0)
                            + np.log10(1013.246))


def _esat_ice_gg(T):
    """wv_sat_methods.F90 GoffGratch_svp_ice."""
    tt = 273.16
    return 100.0 * 10.0 ** (-9.09718 * (tt / T - 1.0) - 3.56654 * np.log10(tt / T)
                            + 0.876793 * (1.0 - T / tt) + np.log10(6.1071))


def _rsat_gfdl_ref(p, T):
    """saturation.F90 sat_mixrat_liq with the gfdl curve (hard clip)."""
    es = _esat_liq_gg(np.maximum(T_FLOOR, T))
    ep = constants.epsilon
    return np.where(p - es < 1.0, ep, ep * es / np.where(p - es < 1.0, 1.0, p - es))


_T = np.linspace(170.0, 320.0, 61)
_P = np.array([1.0e2, 5.0e3, 5.0e4, 1.0e5])[:, None]


# --- 1. hard limit = the reference -------------------------------------------
def test_gfdl_at_the_hard_limit_is_the_reference():
    got = np.asarray(sat_mixrat_liq_gfdl(jnp.asarray(_P), jnp.asarray(_T)[None, :], math.inf))
    want = _rsat_gfdl_ref(_P, _T[None, :])
    np.testing.assert_allclose(got, want, rtol=1e-13)
    assert (want == constants.epsilon).any()                 # CLUBB's p - esat < 1 guard
    below = _T < T_FLOOR
    assert below.sum() > 5 and np.ptp(got[:, below], axis=1).max() == 0.0   # clipped: flat


# --- 2. the smooth default: recorded gap per case -----------------------------
# (T [K]) -> mixing ratio at sharpness 10 / hard limit - 1, at p = 2e4 Pa.
_GAP_T = [180.0, 200.0, 203.0, 203.15, 203.3, 204.0, 205.0, 207.0, 210.0, 230.0, 285.0]
_GAPS = {180.0: 0.0, 200.0: 0.0, 203.0: 2.885502942e-03, 203.15: 9.962275921e-03, 203.3: 2.880279930e-03,
         204.0: 2.881224035e-06, 205.0: 1.292670415e-10, 207.0: 0.0, 210.0: 0.0, 230.0: 0.0, 285.0: 0.0}   # job 29365358


def test_default_sharpness_gap_per_case():
    assert CLUBBConfig().sat_gfdl_floor_sharpness_per_K == 10.0
    T = jnp.asarray(_GAP_T)
    p = jnp.full_like(T, 2.0e4)
    gap = np.asarray(sat_mixrat_liq_gfdl(p, T, 10.0) / sat_mixrat_liq_gfdl(p, T, math.inf) - 1.0)
    print("GAPS = {" + ", ".join(f"{t!r}: {g:.9e}" for t, g in zip(_GAP_T, gap)) + "}")
    want = np.array([_GAPS[t] for t in _GAP_T])
    np.testing.assert_allclose(gap, want, rtol=1e-6, atol=1e-13)
    assert gap.min() >= 0.0 and gap[3] == gap.max() and 5e-3 < gap[3] < 1.5e-2   # ln2/10 K at the floor


# --- 3. gradient through the clip at the default ------------------------------
@pytest.mark.parametrize("T0", [200.0, T_FLOOR, 204.0, 260.0])
def test_gradient_through_the_floor_at_the_default(T0):
    f = lambda T: sat_mixrat_liq_gfdl(jnp.asarray(2.0e4), T, 10.0) * 1.0e6
    check_grads(f, (jnp.asarray(T0),), order=2, modes=("fwd", "rev"), rtol=1e-6, atol=1e-9)
    g = float(jax.grad(f)(jnp.asarray(T0)))
    assert np.isfinite(g) and (g > 0.0)
    if T0 == T_FLOOR:     # half the free slope at the floor; the hard clip has a kink there
        free = float(jax.grad(lambda T: sat_mixrat_liq_gfdl(jnp.asarray(2.0e4), T, 1.0) * 1.0e6)(jnp.asarray(260.0)))
        assert free > 0.0
        hard_below = float(jax.grad(lambda T: sat_mixrat_liq_gfdl(jnp.asarray(2.0e4), T, math.inf))(jnp.asarray(200.0)))
        assert hard_below == 0.0


# --- dispatch ------------------------------------------------------------------
def test_dispatch_default_is_the_flatau_function_itself():
    assert SATURATION_FORMULAS == ("flatau", "gfdl")
    assert CLUBBConfig().saturation_formula == "flatau"
    assert liquid_saturation(CLUBBConfig()) is sat_mixrat_liq
    g = liquid_saturation(CLUBBConfig(saturation_formula="gfdl"))
    T, p = jnp.asarray([240.0, 285.0, 300.0]), jnp.asarray([4.0e4, 9.0e4, 1.0e5])
    np.testing.assert_allclose(np.asarray(g(p, T)), np.asarray(sat_mixrat_liq_gfdl(p, T, 10.0)), rtol=0)
    # the curves differ: Goff-Gratch is 0.12 % (300 K) to 0.50 % (240 K) below Flatau
    r = np.asarray(g(p, T) / sat_mixrat_liq(p, T) - 1.0)
    assert np.all((r < -5e-4) & (r > -8e-3)), r
    for bad in ("goff_gratch", "GFDL", "", None, 3):
        with pytest.raises(ValueError, match="saturation_formula"):
            liquid_saturation(CLUBBConfig(saturation_formula=bad))
    for bad in (0.5, 0.0, -1.0, float("nan"), True, "10"):
        with pytest.raises(ValueError, match="sat_gfdl_floor_sharpness_per_K"):
            liquid_saturation(CLUBBConfig(saturation_formula="gfdl", sat_gfdl_floor_sharpness_per_K=bad))
    hard = liquid_saturation(CLUBBConfig(saturation_formula="gfdl", sat_gfdl_floor_sharpness_per_K=math.inf))
    np.testing.assert_allclose(np.asarray(hard(p, T)), _rsat_gfdl_ref(np.asarray(p), np.asarray(T)), rtol=1e-13)


# --- the CLUBB kernel: selection reaches the closure, budgets close ------------
def _cfg(**kw):
    return CLUBBConfig(prognostic=True, clubb_dt=budget_t.CLUBB_DT, trop_cloud_top_press=15000.0, **kw)


def test_clubb_default_is_unchanged_and_gfdl_moves_the_liquid():
    kw = budget_t._column()
    ref = budget_t._run(kw, cfg=_cfg())
    same = budget_t._run(kw, cfg=_cfg(saturation_formula="flatau"))
    gg = budget_t._run(kw, cfg=_cfg(saturation_formula="gfdl"))
    for f in ("dT_dt", "dq_v_dt", "dq_c_dt", "du_dt"):
        assert np.array_equal(np.asarray(getattr(ref, f)), np.asarray(getattr(same, f))), f
    d = np.abs(np.asarray(gg.dq_c_dt - ref.dq_c_dt)).max() / np.abs(np.asarray(ref.dq_c_dt)).max()
    print("CLUBB liquid tendency, gfdl vs flatau, max-norm relative:", d)
    assert d > 1e-3, d


@pytest.mark.parametrize("p_top", [2.0e4, 2.0e3])
def test_clubb_with_gfdl_closes_column_water_and_energy(p_top):
    kw = budget_t._column(p_top=p_top)
    out = budget_t._run(kw, cfg=_cfg(saturation_formula="gfdl"))
    m = np.asarray((kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g)
    dW = np.sum(m * np.asarray(out.dq_v_dt + out.dq_c_dt), axis=1)
    evap = np.asarray(out.evap_sfc)
    assert np.all(evap > 1e-6), evap
    np.testing.assert_allclose(dW, evap, rtol=1e-9, atol=0.0)
    res = budget_t._energy_residual(kw, out)
    print("CLUBB gfdl energy residual W/m2:", res, "surface supply", np.asarray(out.shflx + out.lhflx))
    assert np.all(np.abs(res) < 1e-7), res


# --- ice-stratus fraction --------------------------------------------------------
def _aist_ref(qv, T, p, qi, rhmini, rhmaxi):
    """cldfrc2m.F90 aist_vector iceopt 5 with CAM's curves (numpy, elementwise)."""
    ep = constants.epsilon
    esl, esi = _esat_liq_gg(T), _esat_ice_gg(T)
    qs = ep * esl / (p - (1.0 - ep) * esl)
    rhi = (qv + qi) / qs * (esl / esi)
    aist = np.minimum(1.0, np.maximum((rhi - rhmini) / (rhmaxi - rhmini), 0.0) ** 2)
    aist = np.where(qi < 1.0e-12, 0.0, np.maximum(1.0e-4, aist))
    safe = np.where(aist > 0.0, aist, 1.0)
    icimr = qi / safe
    aist = np.where((qi >= 1.0e-12) & (icimr < 1.0e-7), np.clip(qi / 1.0e-7, 0.0, 1.0), aist)
    aist = np.where((qi >= 1.0e-12) & (icimr > 5.0e-3), np.clip(qi / 5.0e-3, 0.0, 1.0), aist)
    return np.clip(aist, 0.0, 0.999)


def _aist(curves, cap=None):
    T, p, q_v, q_i, lat, p_half = aist_t._grid()
    cfg = CloudConfig(scheme="cam6_clubb", **({} if curves is None else {"cam6_saturation_curves": curves}))
    got = np.asarray(cam6_ice_stratus_fraction(
        jnp.asarray(q_v), jnp.asarray(T), jnp.asarray(p), jnp.asarray(q_i),
        jnp.asarray(lat), cfg, jnp.asarray(p_half[:, :-1]), **aist_t.NO_TOP))
    return got, (T, p, q_v, q_i, lat, p_half), cfg


def test_ice_stratus_goff_gratch_is_cams_curves_and_default_unchanged():
    dflt, _, _ = _aist(None)
    lego, _, _ = _aist("legoesm")
    assert np.array_equal(dflt, lego)
    got, (T, p, q_v, q_i, lat, p_half), cfg = _aist("goff_gratch")
    strat = p_half[:, :-1] <= (25000.0 - 15000.0 * np.cos(lat) ** 2)[:, None]
    want = np.where(strat, _aist_ref(q_v, T, p, q_i, cfg.cam6_rhminis, cfg.cam6_rhmaxis + 1e-300),
                    _aist_ref(q_v, T, p, q_i, cfg.cam6_rhmini, cfg.cam6_rhmaxi))
    trop = ~strat
    np.testing.assert_allclose(got[trop], want[trop], rtol=1e-9, atol=1e-300)
    ramp = trop & (got > 1.0e-4) & (got < 0.999)
    assert ramp.sum() >= 3
    assert np.abs(got - lego)[ramp].max() > 1e-4          # the curves matter on the ramp
    with pytest.raises(ValueError, match="cam6_saturation_curves"):
        _aist("gfdl")


# --- the flat switch reaches both leaves, or is refused ---------------------------
def _exp(argv):
    from tests.unit.test_zm_clubb_scalar_fields import _mpas, _parse
    return _mpas(_parse(["--convection", "zhang_mcfarlane", "--turbulence", "clubb",
                         "--clubb-prognostic", "--clouds", "cam6_clubb"] + argv))


def test_cli_reaches_clubb_and_the_cloud_config():
    from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
    from legoesm.driver.model_driver import _standalone_cloud_config
    from legoesm.driver.physics_pipeline import turbulence_config_for
    cfg = _exp(["--cam-saturation-curves", "goff_gratch"])
    assert cfg.cam_saturation_curves == "goff_gratch"
    assert turbulence_config_for(cfg).clubb.saturation_formula == "gfdl"
    assert _standalone_cloud_config(cfg, cfg.cloud_scheme).cam6_saturation_curves == "goff_gratch"
    unset = _exp([])
    assert unset.cam_saturation_curves is None
    assert materialize_sub_config(turbulence_config_for(unset)).clubb.saturation_formula == "flatau"
    assert _standalone_cloud_config(unset, unset.cloud_scheme).cam6_saturation_curves == "legoesm"
    lego = _exp(["--cam-saturation-curves", "legoesm"])
    assert turbulence_config_for(lego).clubb.saturation_formula == "flatau"
    with pytest.raises(SystemExit):
        _exp(["--cam-saturation-curves", "gfdl"])


def test_refusals():
    from legoesm.driver.physics_pipeline import turbulence_config_for
    good = _exp(["--cam-saturation-curves", "goff_gratch"])
    errs = lambda c: _errors(c)
    assert not [e for e in errs(good) if "cam_saturation_curves" in e]
    for bad in (good._replace(cam_saturation_curves="gfdl"),
                good._replace(turbulence="louis", clubb_prognostic=False),
                good._replace(cloud_scheme="sundqvist")):
        assert [e for e in errs(bad) if "cam_saturation_curves" in e], bad.turbulence
    with pytest.raises(ValueError, match="cam_saturation_curves"):
        turbulence_config_for(good._replace(cam_saturation_curves="gfdl"))


def _errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as exc:
        return str(exc).split("\n")
    return []
