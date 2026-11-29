"""ZhangMcFarlaneConfig.parcel_heat_capacities: CAM's liquid-water / vapour
heat capacities (cpliq 4188, cpwv 1810) in the parcel entropy, the one place
CAM6's ZM/CLUBB/MG2/cldfrc2m/drag physics reads them (zm_conv.F90:4507, :4576,
:4583).  Run with JAX_ENABLE_X64=1.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.convection._zm_dilute import (
    invert_entropy,
    moist_entropy,
)
from legoesm.atmosphere.physics.convection.config import ZhangMcFarlaneConfig
from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
    PARCEL_HEAT_CAPACITIES,
    parcel_heat_capacities,
)
from legoesm.thermo import saturation_specific_humidity_goff_gratch
from tests._zm_cold_start import zm_cold_start as zm
from tests.unit.test_zhang_mcfarlane import _synthetic_column

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

CAM = dict(c_liquid=constants.c_pw_cam, c_vapour=constants.c_pv_cam)


def test_names_and_values():
    assert PARCEL_HEAT_CAPACITIES == {"legoesm": (constants.c_pw, constants.c_pv),
                                      "cam6": (constants.c_pw_cam, constants.c_pv_cam)}
    # shr_const_mod.F90 SHR_CONST_CPFW / SHR_CONST_CPWV
    assert (constants.c_pw_cam, constants.c_pv_cam) == (4188.0, 1810.0)
    assert ZhangMcFarlaneConfig().parcel_heat_capacities == "legoesm"
    for bad in ("CAM6", "cam", "", None, 4188.0, True):
        with pytest.raises(ValueError, match="parcel_heat_capacities"):
            parcel_heat_capacities(bad)


def _entropy_cam_formula(T, p, qtot, cpliq, cpwv):
    """zm_conv.F90 ``entropy`` (:4560-4585) written out independently (Pa)."""
    qs = np.asarray(saturation_specific_humidity_goff_gratch(jnp.asarray(T), jnp.asarray(p)))
    qv = np.minimum(qtot, qs)
    e = qv * p / (constants.epsilon + qv)
    L = constants.L_v - (cpliq - cpwv) * (T - constants.T_freeze)
    return ((constants.c_pd + qtot * cpliq) * np.log(T / constants.T_freeze)
            - constants.R_d * np.log((p - e) / constants.p_ref)
            + L * qv / T - qv * constants.R_v * np.log(qv / qs))


_T = np.array([230.0, 255.0, constants.T_freeze, 285.0, 300.0, 300.0])
_P = np.array([3.0e4, 5.0e4, 7.0e4, 8.5e4, 1.0e5, 1.0e5])
_Q = np.array([2.0e-4, 1.5e-3, 6.0e-3, 9.0e-3, 2.6e-2, 1.2e-2])   # saturated and not


@pytest.mark.parametrize("name", ["legoesm", "cam6"])
def test_entropy_is_cam_formula_with_the_named_pair(name):
    cl, cv = PARCEL_HEAT_CAPACITIES[name]
    got = np.asarray(moist_entropy(jnp.asarray(_T), jnp.asarray(_P), jnp.asarray(_Q),
                                   c_liquid=cl, c_vapour=cv))
    np.testing.assert_allclose(got, _entropy_cam_formula(_T, _P, _Q, cl, cv), rtol=1e-13)


def test_default_arguments_are_the_legoesm_pair_bit_for_bit():
    a = moist_entropy(jnp.asarray(_T), jnp.asarray(_P), jnp.asarray(_Q))
    b = moist_entropy(jnp.asarray(_T), jnp.asarray(_P), jnp.asarray(_Q),
                      c_liquid=constants.c_pw, c_vapour=constants.c_pv)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    c = moist_entropy(jnp.asarray(_T), jnp.asarray(_P), jnp.asarray(_Q), **CAM)
    # the pair matters: away from T_freeze the entropies differ (measured
    # 7e-6 at 230 K to 3e-4 at 300 K), far above the 1e-13 of the formula test
    rel = np.abs(np.asarray(c) - np.asarray(a)) / np.abs(np.asarray(a))
    assert rel[2] < 1e-14 and rel[[0, 1, 3, 4, 5]].min() > 5e-6, rel


def test_inversion_uses_the_same_pair():
    T, p, q = jnp.asarray(_T), jnp.asarray(_P), jnp.asarray(_Q)
    s = moist_entropy(T, p, q, **CAM)
    np.testing.assert_allclose(np.asarray(invert_entropy(s, p, q, T + 3.0, **CAM)), _T, atol=1e-9)
    off = np.asarray(invert_entropy(s, p, q, T + 3.0)) - _T      # legoESM pair on a CAM entropy
    assert np.abs(off[[0, 1, 3, 4, 5]]).min() > 2e-4, off   # measured 3e-4 .. 1e-2 K


def _run(name, **col):
    T, q_v, p_full, p_half, u, v = _synthetic_column(**col)
    cfg = ZhangMcFarlaneConfig(land_fraction="none", enable_cmt=False,
                               parcel_heat_capacities=name)
    out, _ = zm(T=T, q_v=q_v, p_full=p_full, p_half=p_half, u=u, v=v,
                conv_prog_profile=jnp.zeros_like(T), dt=1800.0, config=cfg)
    return out, p_half[:, 1:] - p_half[:, :-1]


def test_kernel_default_is_unchanged_and_cam6_moves_cape():
    ref, _ = _run("legoesm")
    T, q_v, p_full, p_half, u, v = _synthetic_column()
    dflt, _ = zm(T=T, q_v=q_v, p_full=p_full, p_half=p_half, u=u, v=v,
                 conv_prog_profile=jnp.zeros_like(T), dt=1800.0,
                 config=ZhangMcFarlaneConfig(land_fraction="none", enable_cmt=False))
    for f in ("dT_dt", "dq_v_dt", "dq_c_conv_dt", "dq_r_conv_dt", "cape"):
        assert np.array_equal(np.asarray(getattr(ref, f)), np.asarray(getattr(dflt, f))), f
    cam, _ = _run("cam6")
    assert float(jnp.min(ref.cape)) > 100.0
    rel = np.abs(np.asarray(cam.cape) - np.asarray(ref.cape)) / np.asarray(ref.cape)
    assert 1e-4 < rel.min() and rel.max() < 0.2, rel


# Column budgets (in - out - storage = 0), each setting.  Water: vapour lost =
# detrained condensate + net rain production.  Energy (CAM check_energy for
# convect_deep, with the vapour budget substituted): c_pd dT + L_v dq_v
# integrates to L_f times the surface snow flux; the heat capacities of water
# do not appear, whichever pair the parcel entropy used.
@pytest.mark.parametrize("name", ["legoesm", "cam6"])
@pytest.mark.parametrize("col", [dict(), dict(T_sfc=283.0, q_sfc=7.5e-3)])
def test_column_water_and_energy_close(name, col):
    out, dp = _run(name, **col)
    integ = lambda x: np.asarray(jnp.sum(x * dp, axis=1) / constants.g)
    rain = integ(out.dq_c_conv_dt + out.dq_r_conv_dt)
    assert rain.min() > 1e-6, rain                      # convecting
    np.testing.assert_allclose(-integ(out.dq_v_dt), rain, rtol=1e-11)
    heat = integ(constants.c_pd * out.dT_dt)
    snow = np.asarray(out.precip_frozen_sfc)
    resid = heat + constants.L_v * integ(out.dq_v_dt) - constants.L_f * snow
    print(f"ENERGY {name} {col} heat {heat} W/m2 snow {snow} resid {resid}")
    np.testing.assert_allclose(resid, 0.0, atol=1e-9 * np.abs(heat).max())


def test_gradient_through_the_cam6_pair_is_finite_and_nonzero():
    T, q_v, p_full, p_half, u, v = _synthetic_column()
    cfg = ZhangMcFarlaneConfig(land_fraction="none", enable_cmt=False,
                               parcel_heat_capacities="cam6")

    def cape(dT):
        out, _ = zm(T=T + dT, q_v=q_v, p_full=p_full, p_half=p_half, u=u, v=v,
                    conv_prog_profile=jnp.zeros_like(T), dt=1800.0, config=cfg)
        return jnp.sum(out.cape)

    g = float(jax.grad(cape)(0.0))
    fd = float((cape(1e-3) - cape(-1e-3)) / 2e-3)
    assert np.isfinite(g) and abs(g) > 1.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)
