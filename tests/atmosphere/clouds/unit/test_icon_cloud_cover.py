"""ICON NWP cloud cover port (cldcov_koe, cover_cosmo, cloud_cover_simple) vs the
compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/cloud_cover/banked/fixtures`` (inputs before /
outputs after the oracle call; gcov coverage and the UNCOVERED arms in RULES.md).  The
bitwise run is a subprocess with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'`` and glibc exp / log / pow hooks (the ICON graupel
ports' configuration).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.clouds import icon_cloud_cover as icc  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "cloud_cover"
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())


def test_icon_cloud_cover_oracle_bitwise():
    """Every banked fixture, every OUT/INOUT array, bitwise at the hard limit."""
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       capture_output=True, text=True, env=env, timeout=1800)
    line = f"RESULT port-vs-oracle (hard, libm=True, mutant=''): {len(META)} fixtures, ALL BITWISE"
    assert r.returncode == 0 and line in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_fixtures_cover_every_routine_and_switch():
    assert {m["kind"] for m in META.values()} == {"koe", "cosmo", "simple"}
    koe = [m for m in META.values() if m["kind"] == "koe"]
    base = META["koe_base"]["opts"]
    seen = set()
    for m in koe:
        seen |= set(m["config"]) | {k for k, v in m["opts"].items() if v != base[k]}
    for k in ("lsgs_cond", "l_addsnow", "icpl_turb_clc", "itype_icecloud_diag", "loutput_strato",
              "loutput_qnx", "tune_sc_eis", "tune_cu_alfa", "itype_satpres", "reinit", "linit", "kidia",
              "tune_tau_shallow"):
        assert k in seen, k
    assert {m["opts"]["inwp_cldcover"] for m in META.values() if m["kind"] == "simple"} == {0, 5}
    default = icc.IconCloudCoverConfig()
    for name, m in META.items():          # every variant really changes what it names
        for k, v in m.get("config", {}).items():
            assert v != getattr(default, k), (name, k)
    taus = META["koe_tau"]["config"]
    assert len({taus["tune_tau_shallow"], taus["tune_tau_mid"], taus["tune_tau_deep"]}) == 3
    # each convection type (ktype 1, 2, 3) has detraining cells whose oracle cover changes
    zt, zb = np.load(FIX / "koe_tau.npz"), np.load(FIX / "koe_base.npz")
    for kt in (1, 2, 3):
        cols = zt["in_ktype"] == kt
        active = cols[:, None] & (zt["in_pmfude_rate"] > 0.0)
        assert active.any(), kt
        assert np.any(zt["out_cc_tot"][active] != zb["out_cc_tot"][active]), kt


def test_constants_are_icons():
    """ICON's rv / cpd / tmelt are the repo's; rd / alv / grav are ICON's own."""
    c = icc.icon_cloud_cover_constants(icc.IconCloudCoverConfig())
    assert (c["rv"], c["tmelt"]) == (constants.R_v, constants.T_freeze)
    assert c["grav"] == 9.80665 and c["lvocv"] == 2.5008e6 / (constants.c_pd - 287.04)
    assert c["rdv"] == 287.04 / constants.R_v
    assert (c["c3les"], c["c4les"]) == (17.269, 35.86)
    assert icc.icon_cloud_cover_constants(icc.IconCloudCoverConfig(itype_satpres=2))["c4ies"] == -0.7


def test_config_update_is_cldcov_koe_init():
    """first_init: the new config whole; re-init: only the three EPS-perturbed fields."""
    a = icc.IconCloudCoverConfig()
    b = a._replace(tune_box_liq=0.07, tune_box_liq_asy=2.0, tune_thicklayfac=0.004, tune_sgsclifac=-1.0,
                   tune_box_ice=0.2)
    assert icc.icon_koe_config_update(a, b, True) == b
    r = icc.icon_koe_config_update(a, b, False)
    assert (r.tune_box_liq, r.tune_box_liq_asy, r.tune_thicklayfac) == (0.07, 2.0, 0.004)
    assert r._replace(**{k: getattr(a, k) for k in icc.KOE_REINIT_FIELDS}) == a


@pytest.mark.parametrize("bad", [dict(icpl_turb_clc=3), dict(itype_icecloud_diag=0), dict(itype_satpres=3),
                                 dict(tune_cu_alfa=0.5, tune_cu_cdnc=50e6)])
def test_unknown_switch_raises(bad):
    with pytest.raises(ValueError):
        icc.icon_cloud_cover_constants(icc.IconCloudCoverConfig(**bad))


def test_simple_unknown_case_raises():
    z = jnp.zeros((2, 3))
    cfg = icc.IconCloudCoverConfig()
    with pytest.raises(ValueError, match="inwp_cldcover"):
        icc.icon_cloud_cover_simple(1, z, z, z, z, z, icc.icon_cloud_cover_constants(cfg), cfg)


def test_cover_cosmo_zeroes_clc_con_outside_the_range():
    """ICON zeroes the whole clc_con first (vote W6): outside the subdomain it is 0,
    every other INOUT array keeps the caller's sentinel there."""
    z = np.load(FIX / "cosmo_subdomain.npz")
    m = META["cosmo_subdomain"]["opts"]
    assert np.all(z["in_clc_con"] != 0.0)
    out = z["out_clc_con"]
    sel = np.zeros(out.shape, bool)
    sel[m["istartrad"] - 1:m["iendparrad"], m["kstart"] - 1:] = True
    assert np.all(out[~sel] == 0.0)
    for k in ("clc_sgs", "zwv", "zclc", "zclwc", "zciwc"):
        np.testing.assert_array_equal(z[f"out_{k}"][~sel], z[f"in_{k}"][~sel])


def test_tfac_hard_limit():
    cold = constants.T_freeze - 38.
    temperature = cold + jnp.array([-1., 0., 19., 38., 39.])
    np.testing.assert_array_equal(
        icc.koe_liquid_fraction(temperature, width=0.), [0., 0., 0.25, 1., 1.])


def test_tfac_default_endpoint_gaps():
    cold = constants.T_freeze - 38.
    temperature = jnp.array([cold + 0.05, constants.T_freeze - 0.05])
    hard = icc.koe_liquid_fraction(temperature, width=0.)
    gap = icc.koe_liquid_fraction(temperature) - hard
    np.testing.assert_allclose(gap, [-7.574445983379091e-7, 0.0006571373095567],
                               rtol=1e-6, atol=1e-12)


def test_tfac_default_gradient_at_both_endpoints():
    from jax.test_util import check_grads

    temperature = jnp.array([constants.T_freeze - 37.95, constants.T_freeze - 0.05])
    f = lambda x: jnp.sum(icc.koe_liquid_fraction(x))
    assert bool(jnp.all(jax.grad(f)(temperature) > 0.))
    check_grads(f, (temperature,), order=1, eps=1e-5, atol=1e-9, rtol=1e-6)


def test_koe_ice_presence_hard_limit():
    threshold = icc.IconCloudCoverConfig().zcldlim
    q_ice = threshold * jnp.array([0.99, 1., 1.005, 1.02])
    np.testing.assert_array_equal(icc.koe_ice_presence(q_ice, threshold, width=0.),
                                  [False, False, True, True])


def test_koe_ice_presence_default_gap():
    threshold = icc.IconCloudCoverConfig().zcldlim
    q_ice = threshold * jnp.array([0.99, 1., 1.005, 1.02])
    hard = icc.koe_ice_presence(q_ice, threshold, width=0.)
    gap = icc.koe_ice_presence(q_ice, threshold) - hard
    np.testing.assert_allclose(gap, [0., 0., -0.5, 0.], rtol=1e-6, atol=1e-12)


def test_koe_ice_presence_default_gradient():
    from jax.test_util import check_grads

    threshold = icc.IconCloudCoverConfig().zcldlim
    f = lambda x: icc.koe_ice_presence(x * threshold, threshold)
    x = jnp.asarray(1.005)
    assert float(jax.grad(f)(x)) > 0.
    check_grads(f, (x,), order=1, eps=1e-6, atol=1e-4, rtol=1e-6)


@pytest.mark.parametrize("width", [float("nan"), float("inf"), -float("inf")])
def test_koe_rejects_nonfinite_widths(width):
    config = icc.IconCloudCoverConfig()
    with pytest.raises(ValueError, match="presence_width"):
        icc.icon_cloud_cover_widths(config._replace(presence_width=width))
    widths = {**icc.icon_cloud_cover_widths(config), "presence_width": width}
    with pytest.raises(ValueError, match="presence_width"):
        icc.icon_cldcov_koe(None, None, config, linit=False, dtime=60., widths=widths)
    with pytest.raises(ValueError, match="KOE ice presence"):
        icc.koe_ice_presence(0., 1., width)
    with pytest.raises(ValueError, match="KOE liquid fraction"):
        icc.koe_liquid_fraction(constants.T_freeze, width)


def test_koe_requires_icon_turbulence_and_cloud_radiation():
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig

    config = PhysicsConfig(
        turbulence=TurbulenceConfig(scheme="icon_turb"),
        radiation=RadiationConfig(scheme="rrtmgp", cloud_scheme="icon_koe",
                                  rrtmgp=RRTMGPConfig(include_clouds=True)),
    )
    with pytest.raises(ValueError, match="requires turbulence"):
        make_physics(config._replace(turbulence=TurbulenceConfig()))
    with pytest.raises(ValueError, match="requires scheme='rrtmgp' with include_clouds=True"):
        make_physics(config._replace(radiation=config.radiation._replace(scheme="gray")))
    with pytest.raises(ValueError, match="tiedtke_type_rel_width"):
        make_physics(config._replace(
            icon_koe=config.icon_koe._replace(tiedtke_type_rel_width=float("nan"))))


def test_koe_optics_uses_current_cover_and_two_condensates():
    from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
    from legoesm.atmosphere.physics.clouds.config import CloudConfig

    config = CloudConfig(scheme="icon_koe")
    T = jnp.full((1, 2), constants.T_freeze)
    p = jnp.array([[65000., 85000.]])
    dp = jnp.full_like(p, 20000.)
    q_v = jnp.full_like(p, 0.003)
    cc, qc, qi = jnp.array([[[0.25, 0.75]], [[1e-7, 1e-6]], [[2e-7, 3e-6]]])
    with pytest.raises(ValueError, match="cc_tot, qc_tot and qi_tot"):
        compute_cloud_properties(T, p, q_v, dp, config)
    out = compute_cloud_properties(T, p, q_v, dp, config,
                                   icon_koe_clouds=icc.KoeCloudProfiles(cc, qc, qi))
    np.testing.assert_array_equal(out.cloud_fraction, cc)
    np.testing.assert_allclose(out.lwp, qc * dp / constants.g, rtol=1e-12, atol=0.)
    np.testing.assert_allclose(out.iwp, qi * dp / constants.g, rtol=1e-12, atol=0.)


def test_koe_zero_weight_classes_ignore_inactive_plume():
    from legoesm.grids.vertical import create_sigma_coordinate

    temperature = jnp.full((2, 8), 290.)
    pressure = jnp.full((2,), constants.p_ref)
    coord = create_sigma_coordinate(temperature.shape[-1])
    qv = jnp.full_like(temperature, 0.01)
    zeros = jnp.zeros_like(qv)
    sdss = jnp.zeros((2, 9))
    weights = jnp.array([[0., 1.], [1., 0.], [0., 0.], [0., 0.]])
    rate = jnp.full_like(qv, 1e-4)
    liquid = jnp.full_like(qv, 1e-3)

    def diagnose(rate, liquid):
        plume = icc.KoeConvection(None, weights, rate, liquid)
        return icc.run_icon_koe_columns(
            temperature, pressure, {"q_v": qv, "q_c": zeros}, coord, sdss, zeros,
            60., convection=(plume, zeros))

    expected = diagnose(rate.at[1].set(0.), liquid.at[1].set(0.))
    actual = diagnose(rate.at[1].set(jnp.nan), liquid.at[1].set(jnp.nan))
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
    assert bool(jnp.all(jnp.isfinite(actual.cc_tot)))
    assert bool(jnp.any(actual.qc_tot[0] > actual.qc_tot[1]))
