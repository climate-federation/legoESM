"""CAM6 MG2 ``accrete_cloud_ice_snow`` (snow collects cloud ice, prai/nprai;
micro_mg_utils.F90:1372-1414) on the Morrison lane, CAM6 MG2 mode only
(``MorrisonConfig.mg2_snow_accretes_ice``, default on).

Ported by hand from the AGU campaign tree (03e30de558, its part A) onto main's
newer MG2.  The rate is checked against a line-by-line transcription and the
RUNNING MG2 (the compiled oracle's tap of prai / nprai before the ice limiters,
``mg2_prognostic_nc_icelim.npz`` / ``_frz.npz``) at the hard limit; the RULE 5
smooth default against the recorded per-case gap; the whole call for the
ice -> snow transfer and column water closure, on and off.  x64.
"""
from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.thermo import saturation_mixing_ratio_ice  # noqa: E402

from tests.atmosphere.microphysics.unit.test_mg2_warm_rain_oracle import (  # noqa: E402
    HARD_LIMIT,
    _production_morrison,
)

ROOT = Path(__file__).resolve().parents[4]
FX = ROOT / "tests/atmosphere/microphysics/oracle_fixtures"
J = jnp.asarray
HW = 0.0                         # exact inclusive CAM6 T <= tmelt hard arm
PROD_W = W.RAMP_WIDTH_PER_SHARPNESS / _production_morrison().melt_sharpness
PROD_TOP = _production_morrison().mg2_presence_ramp_top
QSMALL = W.MG2_QSMALL
HARD_TOP = QSMALL                # presence_top <= qsmall = CAM's hard q >= qsmall test
# MG2 constants of accrete_cloud_ice_snow for the transcription
# (micro_mg_utils.F90 :186 eii, :139-140 as/bs; rhosu = 85000/(rd tmelt))
EII, AS, BS = 0.5, 11.72, 0.41
RHOSU = 8.5e4 / (C.R_d * C.T_freeze)
# RULE 5 recorded gap: share of MG2's rate kept by the C2 cold step at the
# production width (2 K), at T_freeze - (30 K, 1, 0.5, 0.1 widths) and at
# T_freeze (campaign tree, same step).
GAP_COLD_STEP = [1.0, 1.0, 0.5, 0.00856, 0.0]


def _cfg(**kw):
    """Production deck's Morrison config, CAM6 MG2 mode, hard switches."""
    return M.resolve_morrison_flavor(_production_morrison()._replace(
        **HARD_LIMIT, warm_rain_scheme="kk2000_cam6", **kw))


def _prai_fortran(t, rho, qiic, niic, qsic, lams, n0s):
    """accrete_cloud_ice_snow, micro_mg_utils.F90:1372-1414, as written."""
    prai = np.zeros_like(t)
    nprai = np.zeros_like(t)
    g = math.gamma(3.0 + BS)
    for i in range(t.size):
        asn = AS * (RHOSU / rho.flat[i]) ** 0.54
        if qsic.flat[i] >= QSMALL and qiic.flat[i] >= QSMALL and t.flat[i] <= C.T_freeze:
            rate = (math.pi / 4.0 * EII * asn * rho.flat[i] * n0s.flat[i]
                    * g / lams.flat[i] ** (BS + 3.0))
            prai.flat[i] = rate * qiic.flat[i]
            nprai.flat[i] = rate * niic.flat[i]
    return prai, nprai


# ----------------------------------------------------------------- the rate
def test_default_on_and_mg_flavour_constants():
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.driver.config import ExperimentConfig
    assert MorrisonConfig().mg2_snow_accretes_ice is True
    assert ExperimentConfig._field_defaults["morrison_mg2_snow_accretes_ice"] is True
    production = _production_morrison()
    assert production.mg2_snow_accretes_ice is True
    print("resolved production snow collects ice:", production.mg2_snow_accretes_ice,
          "cold width K:", PROD_W, "presence top kg/kg:", PROD_TOP)
    cfg = _cfg()
    assert cfg.snow_aggregation_eii == EII
    assert cfg.fall_a_s == AS and cfg.fall_b_s == BS
    assert cfg.rho_su == pytest.approx(RHOSU, rel=1e-12)


def test_prai_matches_the_fortran_transcription_at_the_hard_limit():
    rng = np.random.default_rng(20261114)
    n = 400
    t = rng.uniform(200.0, 280.0, n)
    rho = rng.uniform(0.2, 1.3, n)
    qiic = 10.0 ** rng.uniform(-9, -3, n)
    niic = 10.0 ** rng.uniform(2, 6, n)
    qsic = 10.0 ** rng.uniform(-9, -3, n)
    lams = 10.0 ** rng.uniform(2.7, 5.0, n)
    n0s = 10.0 ** rng.uniform(3, 8, n)
    qiic[:20] = rng.choice([0.0, 0.5 * QSMALL], 20)        # below qsmall: no rate
    qsic[20:40] = rng.choice([0.0, 0.5 * QSMALL], 20)
    lams[20:40] = 0.0                                      # MG2's lams where there is no snow
    want_p, want_n = _prai_fortran(t, rho, qiic, niic, qsic, lams, n0s)
    got_p, got_n = (np.asarray(x) for x in W.mg2_accrete_cloud_ice_snow(
        J(t), J(rho), J(qiic), J(niic), J(qsic), J(lams), J(n0s), _cfg(), HW,
        HARD_TOP))
    assert (want_p > 0).sum() >= 150 and (want_p == 0).sum() >= 60
    assert np.all(np.isfinite(got_p)) and np.all(np.isfinite(got_n))
    np.testing.assert_allclose(got_p, want_p, rtol=1e-12, atol=0)
    np.testing.assert_allclose(got_n, want_n, rtol=1e-12, atol=0)


def test_hard_limit_includes_freezing_and_presence_thresholds():
    """CAM6 uses inclusive freezing and cloud-ice thresholds; absent snow is off."""
    t = J([C.T_freeze, C.T_freeze + 0.1, C.T_freeze - 0.1,
           C.T_freeze, C.T_freeze, C.T_freeze])
    qi = J([2e-4, 2e-4, QSMALL, 2e-4, QSMALL, 0.5 * QSMALL])
    qs = J([3e-4, 3e-4, 3e-4, 0.5 * QSMALL, 3e-4, 3e-4])
    one = jnp.ones_like(t)
    args = (0.6 * one, qi, 5e4 * one, qs, 3e3 * one, 4e6 * one)
    want = _prai_fortran(*(np.asarray(x) for x in (t, *args)))
    cfg = _cfg()._replace(melt_sharpness=math.inf)
    width = W.RAMP_WIDTH_PER_SHARPNESS / cfg.melt_sharpness
    assert width == HW

    def f(temp):
        return W.mg2_accrete_cloud_ice_snow(temp, *args, cfg, width, HARD_TOP)

    for got in (f(t), jax.jit(f)(t)):
        for g, w in zip(got, want):
            np.testing.assert_allclose(g, w, rtol=1e-12, atol=0)
    assert np.asarray(want[0])[[0, 2, 4]].min() > 0


def test_joint_presence_default_gaps_and_gradients():
    """Both new presence use sites retain their C2 gaps and derivatives."""
    cfg = _cfg()
    u = J([0.25, 0.5, 0.75])
    one = jnp.ones_like(u)

    def rates(ui, us, top):
        qi = QSMALL + ui * (PROD_TOP - QSMALL)
        qs = QSMALL + us * (PROD_TOP - QSMALL)
        return W.mg2_accrete_cloud_ice_snow(
            (C.T_freeze - 30.0) * one, 0.6 * one, qi, 5e4 * one,
            qs, 3e3 * one, 4e6 * one, cfg, PROD_W, top)

    # Quintic shares at 1/4, 1/2, 3/4; both ramps act on each rate.
    kept = np.asarray([0.010715484619140625, 0.25, 0.8036842346191406])
    hard = rates(u, u, HARD_TOP)
    soft = rates(u, u, PROD_TOP)
    for h, s in zip(hard, soft):
        np.testing.assert_allclose(s / h, kept, rtol=1e-6, atol=1e-12)
    print("joint presence share kept:", kept.tolist())

    # Normalize tiny mass and number rates to O(1), so FD can resolve them.
    def normalized(ui, us):
        p, n = rates(ui, us, PROD_TOP)
        return jnp.concatenate((p / hard[0], n / hard[1]))

    check_grads(normalized, (u, u), order=2, modes=["rev"],
                eps=1e-3, atol=1e-6, rtol=1e-3)
    grads = jax.grad(lambda ui, us: normalized(ui, us).sum(), argnums=(0, 1))(u, u)
    for g in grads:
        assert np.all(np.isfinite(g)) and np.all(np.asarray(g) > 0)


@pytest.mark.parametrize("name", ["mg2_prognostic_nc_icelim", "mg2_prognostic_nc_frz"])
def test_prai_matches_the_running_mg2(name):
    """prai / nprai that the compiled MG2 hands to its ice limiters, from
    MG2's own state at that point (tap_ilim1) through the port's in-cloud
    ice, ice slope and in-precip snow."""
    fx = dict(np.load(FX / f"{name}.npz"))
    cfg = _cfg()
    a = {k[10:]: J(fx[k]) for k in fx if k.startswith("ora_ilim1_")}
    rho, ns = J(fx["col_rho"]), J(fx["col_ns_kg"])
    has = a["qi"] >= QSMALL
    qiic = jnp.where(has, jnp.minimum(a["qi"] / a["icldm"], W.KK2000_CAM6_QC_MAX), 0.0)
    niic = jnp.where(has, jnp.maximum(a["ni"] / a["icldm"], 0.0), 0.0)
    nadj, _ = W.mg2_ice_slope(qiic, niic, cfg.rho_cloud_ice, cfg.ice_snow_d_auto, 0.0)
    qsic, _, lams, n0s = W.mg2_inprecip_snow(a["qs"], ns, a["precip_frac"], cfg,
                                             psd_sharpness=1.0e9)
    p, npr = (np.asarray(x) for x in W.mg2_accrete_cloud_ice_snow(
        a["t"], rho, qiic, nadj, qsic, lams, n0s, cfg, HW, HARD_TOP))
    wp, wn = fx["ora_ilim1_prai"], fx["ora_ilim1_nprai"]
    assert (wp > 0).sum() >= 150 and not (np.asarray(a["t"]) == C.T_freeze).any()
    for g, w, k in ((p, wp, "prai"), (npr, wn, "nprai")):
        err = np.abs(g - w) / np.where(w > 0, w, 1.0)
        print(name, k, "max rel err", err[w > 0].max(), "points", (w > 0).sum())
        assert err[w > 0].max() <= 1.0e-9, k
        assert np.all(g[w == 0] == 0.0), k


def test_prai_smooth_default_gap_and_gradient():
    """RULE 5: at the production widths the rate is the hard-limit rate times
    the C2 cold step (exactly 0 at T_freeze, full from -width), recorded per
    case, and the presence ramp is 1 above its top; the derivative through
    the cold step and the presence ramp is finite and non-zero."""
    cfg = _cfg()
    T = J([C.T_freeze - 30.0, C.T_freeze - PROD_W, C.T_freeze - 0.5 * PROD_W,
           C.T_freeze - 0.1 * PROD_W, C.T_freeze])
    one = jnp.ones_like(T)
    args = (0.6 * one, 2.0e-4 * one, 5.0e4 * one, 3.0e-4 * one, 3.0e3 * one, 4.0e6 * one)
    hard = np.asarray(W.mg2_accrete_cloud_ice_snow(T, *args, cfg, HW, HARD_TOP)[0])
    soft = np.asarray(W.mg2_accrete_cloud_ice_snow(T, *args, cfg, PROD_W, PROD_TOP)[0])
    assert PROD_W == pytest.approx(2.0)
    gap = soft / np.where(hard > 0, hard, 1.0)
    print("cold-step share kept:", [float(x) for x in gap])
    np.testing.assert_allclose(gap, GAP_COLD_STEP, rtol=1e-6, atol=1e-12)
    assert hard[-1] > 0.0           # CAM6 collects at exactly T_freeze; soft is 0

    def f(t, qi, qs):
        return W.mg2_accrete_cloud_ice_snow(
            t, 0.6 * one[:3], qi, 5.0e4 * one[:3], qs, 3.0e3 * one[:3], 4.0e6 * one[:3],
            cfg, PROD_W, PROD_TOP)[0]

    x = (C.T_freeze - J([0.75, 0.5, 0.15]) * PROD_W, 2.0e-4 * one[:3], 3.0e-4 * one[:3])
    check_grads(f, x, order=1, modes=("rev",), rtol=1e-6)
    g = jax.grad(lambda t: f(t, x[1], x[2]).sum())(x[0])
    assert np.all(np.isfinite(g)) and np.all(np.asarray(g) < 0)
    # Inside the presence ramp (qsmall < q_sic < top): continuous, finite,
    # non-zero derivative in q_sic; 0 rate and finite gradient at q_sic = 0.
    qs_ramp = QSMALL + J([0.25, 0.5, 0.75]) * (PROD_TOP - QSMALL)
    gq = jax.grad(lambda q: f(x[0], x[1], q).sum())(qs_ramp)
    assert np.all(np.isfinite(gq)) and np.all(np.asarray(gq) > 0)
    g0 = jax.grad(lambda q: f(x[0], x[1], q).sum())(jnp.zeros(3))
    assert np.all(np.isfinite(g0))
    assert np.all(np.asarray(f(x[0], x[1], jnp.zeros(3))) == 0.0)


# --------------------------------------------------------------- whole call
def _columns(ncol=8, nlev=20, seed=5):
    """Cold (-45..-5 C), liquid-free columns with cloud ice, snow and a
    varying cloud fraction: no melting, no warm rain."""
    rng = np.random.default_rng(seed)
    p_half = np.linspace(2.0e4, 7.0e4, nlev + 1)[None].repeat(ncol, 0)
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    T = (np.linspace(C.T_freeze - 45.0, C.T_freeze - 5.0, nlev)[None]
         + rng.uniform(-1, 1, (ncol, nlev)))
    rho = p_full / (C.R_d * T)
    dz = np.diff(p_half, axis=1) / (C.g * rho)
    qvi = np.asarray(saturation_mixing_ratio_ice(J(T), J(p_full)))
    q_v = qvi * rng.uniform(0.85, 1.0, (ncol, nlev))
    r_i = 10.0 ** rng.uniform(-5.0, -4.3, (ncol, nlev))       # crystal radius [m]
    q_i = 10.0 ** rng.uniform(-6.0, -4.0, (ncol, nlev))
    N_i = q_i / (4.0 / 3.0 * math.pi * W._MG2_HOMOG_ICE_RHO * r_i ** 3)
    d_s = 10.0 ** rng.uniform(-3.7, -3.0, (ncol, nlev))       # flake diameter [m]
    q_s = 10.0 ** rng.uniform(-6.0, -4.0, (ncol, nlev))
    N_s = q_s / (math.pi / 6.0 * _cfg().rho_snow * d_s ** 3)
    cf = np.clip(rng.random((ncol, nlev)), 0.05, 1.0)
    z = np.zeros((ncol, nlev))
    g = dict(T=T, q_v=q_v, p_full=p_full, p_half=p_half, rho=rho, dz=dz, cf=cf,
             q_i=q_i, N_i=N_i, q_s=q_s, N_s=N_s, z=z)
    return {k: J(v) for k, v in g.items()}


def _run(g, cfg, q_i=None, dt=600.0):
    hyd = HydrometeorState(q_c=g["z"], q_r=g["z"], q_i=g["q_i"] if q_i is None else q_i,
                           q_s=g["q_s"], q_g=g["z"], N_c=g["z"], N_r=g["z"], N_i=g["N_i"],
                           N_s=g["N_s"])
    return M.morrison_microphysics(
        g["T"], g["q_v"], hyd, g["p_full"], g["p_half"], g["rho"], g["dz"], dt, cfg,
        cloud_fraction=g["cf"])


def _col(g, x):
    return np.asarray((x * g["rho"] * g["dz"]).sum(1))


def _water(g, o):
    return _col(g, o.dq_v_dt + o.dq_c_dt + o.dq_r_dt + o.dq_i_dt + o.dq_s_dt + o.dq_g_dt)


@pytest.mark.parametrize("smooth", [False, True], ids=["hard", "production"])
def test_whole_call_moves_ice_to_snow_and_closes_water(smooth):
    """What cloud ice loses, snow gains (column sums, with the surface fluxes
    and the vapour of snow sublimation, whose limiter sees the new source);
    crystals are removed; column water closes on and off.  Fails with the
    sink removed (the on-off difference is then zero)."""
    g = _columns()
    base = (M.resolve_morrison_flavor(_production_morrison()._replace(
        warm_rain_scheme="kk2000_cam6")) if smooth else _cfg())
    off = _run(g, base._replace(mg2_snow_accretes_ice=False))
    assert base.mg2_snow_accretes_ice is True
    on = _run(g, base)
    dqi = _col(g, on.dq_i_dt - off.dq_i_dt)
    dqs = _col(g, on.dq_s_dt - off.dq_s_dt)
    dpr = np.asarray(on.precipitation - off.precipitation)
    dqv = _col(g, on.dq_v_dt - off.dq_v_dt)
    scale = np.abs(_col(g, off.dq_i_dt)).max()
    assert (dqi < 0).all() and dqi.min() < -1e-3 * scale     # ice lost in every column
    assert dqs.max() > 0 and np.abs(dqv).max() < 0.5 * np.abs(dqi).max()
    assert np.abs(dqi + dqs + dqv + dpr).max() <= 1e-12 * scale   # ... to snow
    assert _col(g, on.dN_i_dt - off.dN_i_dt).max() < 0       # crystals are lost
    print("transfer", "production" if smooth else "hard",
          "ice kg/m2/s", dqi.tolist(), "snow kg/m2/s", dqs.tolist(),
          "paired residual kg/m2/s", (dqi + dqs + dqv + dpr).tolist())
    for label, o in (("on", on), ("off", off)):
        residual = _water(g, o) + np.asarray(o.precipitation)
        print("water closure", "production" if smooth else "hard", label,
              "kg/m2/s", residual.tolist(), "scale kg/m2/s", scale)
        assert np.abs(residual).max() <= 1e-12 * scale


def test_whole_call_gradient_through_the_sink():
    g = _columns(ncol=2, nlev=8)
    cfg = M.resolve_morrison_flavor(_production_morrison()._replace(
        warm_rain_scheme="kk2000_cam6"))                     # smooth production widths

    def col_snow(s, c):
        o = _run(g, c, q_i=g["q_i"] * s)
        return (o.dq_s_dt * g["rho"] * g["dz"]).sum()

    on = jax.grad(lambda s: col_snow(s, cfg._replace(mg2_snow_accretes_ice=True)))(1.0)
    off = jax.grad(lambda s: col_snow(s, cfg._replace(mg2_snow_accretes_ice=False)))(1.0)
    assert np.isfinite(on) and np.isfinite(off)
    assert abs(float(on - off)) > 1e-3 * abs(float(on))


def test_needs_the_mg_ferrier_ice_slope():
    """The sink reads MG2's ice slope (mg_ferrier); the CAM6 MG2 mode refuses
    any other ice-to-snow scheme at entry (pre-existing guard, pinned here)."""
    g = _columns(ncol=1, nlev=4)
    with pytest.raises(ValueError, match="mg_ferrier"):
        _run(g, _cfg(mg2_snow_accretes_ice=True,
                     ice_to_snow_scheme="m2005_autoconv"))


# ------------------------------------------------------------ config wiring
def test_switch_wiring():
    from scripts.run.run_amip import (
        _postprocess_args,
        build_arg_parser,
        build_config_from_args,
    )

    from legoesm.atmosphere.physics.microphysics.config import (
        MorrisonConfig,
        ThompsonConfig,
        apply_microphysics_experiment_flags,
    )
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    flat, leaf = "morrison_mg2_snow_accretes_ice", "mg2_snow_accretes_ice"
    base = MorrisonConfig()
    assert getattr(apply_microphysics_experiment_flags(
        base, "morrison", **{flat: True}), leaf) is True
    with pytest.raises(ValueError, match=flat):
        apply_microphysics_experiment_flags(ThompsonConfig(), "thompson", **{flat: True})
    with pytest.raises(TypeError, match="bool"):
        apply_microphysics_experiment_flags(base, "morrison", **{flat: "true"})
    ExperimentConfig(microphysics="morrison", **{flat: True}).validate_strict()
    with pytest.raises(ValueError, match=flat):
        ExperimentConfig(microphysics="thompson", **{flat: False}).validate_strict()
    assert thread_morrison_scalars(ExperimentConfig(microphysics="morrison"),
                                   "morrison", base) is base
    assert getattr(thread_morrison_scalars(
        ExperimentConfig(microphysics="morrison", **{flat: False}), "morrison", base),
        leaf) is False
    parser = build_arg_parser()
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = load_yaml_config(ROOT / "config/amip/amip_production.yaml", parser)
    assert deck[flat] is True
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--morrison-mg2-snow-accretes-ice"]), parser))
    assert getattr(on, flat) is True
    assert getattr(build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser)), flat) is True
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--no-morrison-mg2-snow-accretes-ice"]), parser))
    assert getattr(off, flat) is False
    assert getattr(thread_morrison_scalars(off, "morrison", base), leaf) is False
