"""CAM6 MG2 snow collects rain (accrete_rain_snow: pracs, npracs), opt-in
``MorrisonConfig.mg2_snow_accretes_rain``, and the Cooper stand-in switch
``cirrus_mixed_phase_standin``.

Hard limit: the kernel against the reference formula as cesm-jax 28bac06 writes it
(``pumas/micro_pumas_utils.py::accrete_rain_snow``).  RULE 5: recorded share of the
hard rate kept by the cold step and by the presence step at the production widths,
and a gradient through both.  RULE 0: column water, frozen moist static energy and
the rain-to-snow transfer close; the on-off difference is zero if the sink is removed.
x64.
"""
from __future__ import annotations

import math
import os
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

J = jnp.asarray
HW = 1.0e-9                                   # cold-step width standing in for the hard T <= tmelt
PROD_W = W.RAMP_WIDTH_PER_SHARPNESS / _production_morrison().melt_sharpness
PROD_TOP = _production_morrison().mg2_presence_ramp_top
HARD_TOP = W.MG2_QSMALL
ICSMALL = 1.0e-8
# reference constants (micro_pumas_utils.py: ar, br, as, bs, ecr, rhow; rhosu = 85000/(rd tmelt))
AR, BR, AS, BS = 841.99667, 0.8, 11.72, 0.41
RHOSU = 8.5e4 / (C.R_d * C.T_freeze)
# RULE 5 recorded gaps: share of the hard rate kept at the production widths
GAP_COLD_STEP = [1.0, 1.0, 0.5, 0.00856, 0.0]          # T_freeze - (30 K, 1, 0.5, 0.1 widths), T_freeze
# Whole-call gaps to the CAM reference are STORED and asserted to 1e-6 relative (the two whole calls
# differ elsewhere, e.g. sedimentation, so the gap is not round-off; any change must be re-measured on
# purpose: MG2_PRACS_WRITE_GAPS=1), per cell after codex review.  Round 1: author A (stored) / codex B (2e-3) / GLM C (1e-2), no
# majority; runoff A vs B: author A, GLM A, codex B -> A.  Measured 2026-12-03 (cesm-jax 28bac06):
# rain 2.6e-4, snow 1.7e-3, rain number 2.1e-4, snow number 9.1e-4 of the reference's largest on-off.
FIXTURE_DIR = Path(__file__).resolve().parents[1] / "oracle_fixtures"
ORACLE_GAPS = FIXTURE_DIR / "mg2_snow_accretes_rain_residuals.npz"
GAP_PRESENCE = [0.103515625, 0.5, 0.896484375]         # rain 1/4, 1/2, 3/4 of the way up its step


def _cfg(**kw):
    # snow-collects-ice off: the stored whole-call residuals were measured without it
    return M.resolve_morrison_flavor(_production_morrison()._replace(
        **{**HARD_LIMIT, "warm_rain_scheme": "kk2000_cam6", "mg2_snow_accretes_ice": False, **kw}))


def _reference(t, rho, qric, qsic, lamr, n0r, lams, n0s):
    """accrete_rain_snow as the reference writes it, with its own fall speeds."""
    rhof = (RHOSU / rho) ** 0.54
    arn, asn = AR * rhof, AS * rhof
    umr = np.minimum(arn * math.gamma(4 + BR) / (6 * lamr ** BR), 9.1 * rhof)
    unr = np.minimum(arn * math.gamma(1 + BR) / lamr ** BR, 9.1 * rhof)
    ums = np.minimum(asn * math.gamma(4 + BS) / (6 * lams ** BS), 1.2 * rhof)
    uns = np.minimum(asn * math.gamma(1 + BS) / lams ** BS, 1.2 * rhof)
    on = (qric >= ICSMALL) & (qsic >= ICSMALL) & (t <= C.T_freeze)
    common = math.pi * 1.0 * rho * n0r * n0s / (lamr ** 3 * lams)
    d = lamr / lams
    pracs = common * math.pi * 1000.0 * np.sqrt((1.2 * umr - 0.95 * ums) ** 2 + 0.08 * ums * umr) / lamr ** 3 * (
        (0.5 * d + 2.0) * d + 5.0)
    npracs = common * 0.5 * np.sqrt(1.7 * (unr - uns) ** 2 + 0.3 * unr * uns) * ((d + 1.0) * d + 1.0)
    return np.where(on, pracs, 0.0), np.where(on, npracs, 0.0)


def _points(n=3000, seed=3):
    r = np.random.default_rng(seed)
    t = C.T_freeze - r.uniform(0.01, 45.0, n)
    t[:100] = C.T_freeze + r.uniform(0.01, 5.0, 100)           # warm: no collection
    rho = r.uniform(0.3, 1.25, n)
    qric = 10.0 ** r.uniform(-9.0, -3.0, n)                     # straddles icsmall
    qsic = 10.0 ** r.uniform(-9.0, -3.0, n)
    lamr = 10.0 ** r.uniform(3.0, 5.0, n)
    lams = 10.0 ** r.uniform(2.7, 5.0, n)
    n0r = 10.0 ** r.uniform(5.0, 9.0, n)
    n0s = 10.0 ** r.uniform(5.0, 9.0, n)
    return t, rho, qric, qsic, lamr, n0r, lams, n0s


def _kernel(t, rho, qric, qsic, lamr, n0r, lams, n0s, cfg, w, top):
    return W.mg2_accrete_rain_snow(J(t), J(rho), J(qric), J(qsic), J(lamr), J(n0r), J(lams), J(n0s), cfg, w, top)


def test_default_off_and_reference_constants():
    cfg = _cfg()
    assert cfg.mg2_snow_accretes_rain is False and cfg.cirrus_mixed_phase_standin == "cooper"
    assert (cfg.fall_a_r, cfg.fall_b_r, cfg.fall_a_s, cfg.fall_b_s) == (AR, BR, AS, BS)
    assert cfg.rho_su == pytest.approx(RHOSU, rel=1e-12) and C.rho_water == 1000.0


def test_kernel_matches_the_reference_at_the_hard_limit():
    p = _points()
    want_m, want_n = _reference(*p)
    below = p[0] < C.T_freeze - 1e-6
    got_m, got_n = (np.asarray(x) for x in _kernel(*p, _cfg(), HW, HARD_TOP))
    assert (want_m > 0).sum() > 800 and (want_m == 0).sum() > 800
    for got, want in ((got_m, want_m), (got_n, want_n)):
        np.testing.assert_allclose(got[below], want[below], rtol=1e-12, atol=0.0)
        assert (got[~below] == 0.0).all()


def test_zero_width_is_the_inclusive_mg2_test_at_freezing():
    """cold_width_K == 0 collects AT T_freeze as MG2 does and is finite there."""
    p = [x[200:203] for x in _points()]
    p[0] = C.T_freeze + np.array([0.0, -1.0, 1.0e-6])
    p[2] = p[3] = np.full(3, 1.0e-4)
    want_m, want_n = _reference(*p)
    assert (want_m[:2] > 0).all() and want_m[2] == 0.0
    for got, want in zip(_kernel(*p, _cfg(), 0.0, HARD_TOP), (want_m, want_n)):
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=0.0)


def test_smooth_default_gaps_and_gradient():
    cfg = _cfg()
    T = J([C.T_freeze - 30.0, C.T_freeze - PROD_W, C.T_freeze - 0.5 * PROD_W, C.T_freeze - 0.1 * PROD_W, C.T_freeze])
    one = jnp.ones_like(T)
    a = dict(rho=0.8 * one, qric=2.0e-4 * one, qsic=3.0e-4 * one, lamr=2.0e3 * one, n0r=1.0e7 * one, lams=3.0e3 * one,
             n0s=4.0e6 * one)
    hard = np.asarray(_kernel(T, *a.values(), cfg, HW, HARD_TOP)[0])
    soft = np.asarray(_kernel(T, *a.values(), cfg, PROD_W, PROD_TOP)[0])
    np.testing.assert_allclose(soft / np.where(hard > 0, hard, 1.0), GAP_COLD_STEP, rtol=1e-6, atol=1e-12)
    assert hard[-1] == 0.0                                   # KNOWN DIFFERENCE: MG2 collects at exactly T_freeze
    top_r = ICSMALL * PROD_TOP / W.MG2_QSMALL
    q3 = ICSMALL + J([0.25, 0.5, 0.75]) * (top_r - ICSMALL)
    o3 = jnp.ones(3)
    b = [0.8 * o3, q3, 3.0e-4 * o3, 2.0e3 * o3, 1.0e7 * o3, 3.0e3 * o3, 4.0e6 * o3]
    t3 = (C.T_freeze - 30.0) * o3
    share = np.asarray(_kernel(t3, *b, cfg, PROD_W, PROD_TOP)[0]) / np.asarray(_kernel(t3, *b, cfg, HW, HARD_TOP)[0])
    np.testing.assert_allclose(share, GAP_PRESENCE, rtol=1e-6, atol=1e-12)

    def f(t, u):                      # u scales the rain water inside its presence step
        return 1e9 * W.mg2_accrete_rain_snow(t, b[0], q3 * u, b[2], b[3], b[4], b[5], b[6], cfg, PROD_W, PROD_TOP)[0]

    x = (C.T_freeze - J([0.75, 0.5, 0.15]) * PROD_W, jnp.ones(3))
    check_grads(f, x, order=1, modes=("rev",), rtol=1e-4)
    gt = np.asarray(jax.grad(lambda t: f(t, x[1]).sum())(x[0]))
    gq = np.asarray(jax.grad(lambda u: f(x[0], u).sum())(x[1]))
    assert np.isfinite(gt).all() and (gt < 0).all() and np.isfinite(gq).all() and (gq > 0).all()
    g0 = np.asarray(jax.grad(lambda u: f(x[0], u).sum())(jnp.zeros(3)))
    assert np.isfinite(g0).all() and (np.asarray(f(x[0], jnp.zeros(3))) == 0.0).all()


# --------------------------------------------------------------- whole call
def _columns(ncol=8, nlev=20, seed=7, t_top_C=-30.0):
    """Cold (t_top_C..-2 C) liquid-free columns with rain, snow, a little cloud ice."""
    rng = np.random.default_rng(seed)
    p_half = np.linspace(3.5e4, 8.5e4, nlev + 1)[None].repeat(ncol, 0)
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    T = np.linspace(C.T_freeze + t_top_C, C.T_freeze - 2.0, nlev)[None] + rng.uniform(-1, 1, (ncol, nlev))
    rho = p_full / (C.R_d * T)
    dz = np.diff(p_half, axis=1) / (C.g * rho)
    q_v = np.asarray(saturation_mixing_ratio_ice(J(T), J(p_full))) * rng.uniform(0.9, 1.0, (ncol, nlev))
    q_r = 10.0 ** rng.uniform(-6.0, -4.0, (ncol, nlev))
    N_r = q_r * rho / (math.pi / 6.0 * C.rho_water * (10.0 ** rng.uniform(-3.7, -3.2, (ncol, nlev))) ** 3)
    q_s = 10.0 ** rng.uniform(-6.0, -4.0, (ncol, nlev))
    N_s = q_s / (math.pi / 6.0 * _cfg().rho_snow * (10.0 ** rng.uniform(-3.7, -3.0, (ncol, nlev))) ** 3)
    q_i = 10.0 ** rng.uniform(-7.0, -5.5, (ncol, nlev))
    N_i = q_i / (4.0 / 3.0 * math.pi * W._MG2_HOMOG_ICE_RHO * (2.0e-5) ** 3)
    cf = np.clip(rng.random((ncol, nlev)), 0.05, 1.0)
    g = dict(T=T, q_v=q_v, p_full=p_full, p_half=p_half, rho=rho, dz=dz, cf=cf, q_r=q_r, N_r=N_r, q_s=q_s, N_s=N_s,
             q_i=q_i, N_i=N_i, z=np.zeros((ncol, nlev)))
    return {k: J(v) for k, v in g.items()}


def _run(g, cfg, q_r=None, dt=600.0, **kw):
    hyd = HydrometeorState(q_c=g["z"], q_r=g["q_r"] if q_r is None else q_r, q_i=g["q_i"], q_s=g["q_s"], q_g=g["z"],
                           N_c=g["z"], N_r=g["N_r"], N_i=g["N_i"], N_s=g["N_s"])
    return M.morrison_microphysics(g["T"], g["q_v"], hyd, g["p_full"], g["p_half"], g["rho"], g["dz"], dt, cfg,
                                   cloud_fraction=g["cf"], **kw)


def _col(g, x):
    return np.asarray((x * (g["p_half"][:, 1:] - g["p_half"][:, :-1]) / C.g).sum(1))


@pytest.mark.parametrize("smooth", [False, True], ids=["hard", "production"])
def test_whole_call_budgets_close_and_rain_goes_to_snow(smooth):
    g = _columns()
    base = (M.resolve_morrison_flavor(_production_morrison()._replace(warm_rain_scheme="kk2000_cam6"))
            if smooth else _cfg())._replace(do_graupel=False)
    off = _run(g, base._replace(mg2_snow_accretes_rain=False))
    on = _run(g, base._replace(mg2_snow_accretes_rain=True))
    scale = np.abs(_col(g, off.dq_r_dt)).max()
    for o in (on, off):
        water = _col(g, o.dq_v_dt + o.dq_c_dt + o.dq_r_dt + o.dq_i_dt + o.dq_s_dt + o.dq_g_dt)
        assert np.abs(water + np.asarray(o.precipitation)).max() <= 1e-12 * scale
        # frozen moist static energy changes only through the frozen surface flux
        dh = _col(g, C.c_pd * o.dT_dt + C.L_v * o.dq_v_dt - C.L_f * (o.dq_i_dt + o.dq_s_dt + o.dq_g_dt))
        assert np.abs(dh - C.L_f * np.asarray(o.precip_frozen)).max() <= 1e-10 * C.L_f * scale
    # the sink moves rain to snow, warms, and removes drops; all zero if the sink is removed
    d_frozen = (_col(g, (on.dq_s_dt + on.dq_i_dt) - (off.dq_s_dt + off.dq_i_dt))
                + np.asarray(on.precip_frozen - off.precip_frozen))
    d_liquid = (_col(g, (on.dq_r_dt + on.dq_v_dt) - (off.dq_r_dt + off.dq_v_dt))
                + np.asarray((on.precipitation - on.precip_frozen) - (off.precipitation - off.precip_frozen)))
    assert (d_frozen > 0).all() and d_frozen.min() > 1e-3 * scale
    assert np.abs(d_frozen + d_liquid).max() <= 1e-12 * scale
    assert (_col(g, on.dT_dt - off.dT_dt) > 0).all()


FIXTURE = FIXTURE_DIR / "mg2_snow_accretes_rain.npz"
ORACLE_PAIRS = (("dq_r_dt", "qrtend", 1.0), ("dq_s_dt", "qstend", 1.0), ("dN_r_dt", "nrtend", "rho"),
                ("dN_s_dt", "nstend", 1.0))


def _oracle_residuals():
    """Sink-on minus sink-off, ours minus the CAM reference (make_fixture.py), per cell and field
    (numbers per kg), and the reference's largest |on - off| per field."""
    fx = np.load(FIXTURE)
    g = {k[3:]: J(fx[k]) for k in fx.files if k.startswith("in_")}   # _columns(t_top_C=-8.0)
    base = _cfg()._replace(do_graupel=False)
    off = _run(g, base._replace(mg2_snow_accretes_rain=False))
    on = _run(g, base._replace(mg2_snow_accretes_rain=True))
    rho = np.asarray(g["rho"])
    res, scale = {}, {}
    for ours_k, ref_k, unit in ORACLE_PAIRS:
        d_o = np.asarray(getattr(on, ours_k) - getattr(off, ours_k)) / (rho if unit == "rho" else 1.0)
        d_r = fx["on_" + ref_k] - fx["off_" + ref_k]
        res[ours_k], scale[ours_k] = d_o - d_r, float(np.abs(d_r).max())
    return res, scale


def test_sink_matches_the_reference_value_for_value():
    """Every cell's residual (ours - reference, sink on - off) is the stored one, to 1e-6 relative
    with a floor of 1e-12 of the field's largest reference value."""
    res, scale = _oracle_residuals()
    print("sink on-off, max |ours - ref| / max |ref|:", {k: float(np.abs(v).max() / scale[k]) for k, v in res.items()})
    if os.environ.get("MG2_PRACS_WRITE_GAPS") == "1":
        np.savez(ORACLE_GAPS, **res)
        pytest.fail("residuals re-measured: review them, then rerun without MG2_PRACS_WRITE_GAPS")
    stored = np.load(ORACLE_GAPS)
    assert sorted(stored.files) == sorted(k for k, *_ in ORACLE_PAIRS)
    for k, v in res.items():
        assert np.abs(v).max() < 0.01 * scale[k], k            # a fraction of a percent, as measured
        np.testing.assert_allclose(v, stored[k], rtol=1e-6, atol=1e-12 * scale[k], err_msg=k)


def test_switch_refused_outside_the_mg2_mode():
    g = _columns(ncol=1, nlev=4)
    with pytest.raises(ValueError, match="mg2_snow_accretes_rain"):
        _run(g, _cfg(do_graupel=False, warm_rain_incloud=False, mg2_snow_accretes_rain=True))
    with pytest.raises(ValueError, match="mg2_cam_inputs"):
        _run(g, _cfg(do_graupel=False, warm_rain_incloud=False, mg2_cam_inputs=True))


def test_whole_call_gradient_through_the_sink():
    g = _columns(ncol=2, nlev=8)
    cfg = M.resolve_morrison_flavor(_production_morrison()._replace(warm_rain_scheme="kk2000_cam6", do_graupel=False))

    def col_snow(s, c):
        o = _run(g, c, q_r=g["q_r"] * s)
        return (o.dq_s_dt * g["rho"] * g["dz"]).sum()

    on = jax.grad(lambda s: col_snow(s, cfg._replace(mg2_snow_accretes_rain=True)))(1.0)
    off = jax.grad(lambda s: col_snow(s, cfg._replace(mg2_snow_accretes_rain=False)))(1.0)
    assert np.isfinite(on) and np.isfinite(off) and abs(float(on - off)) > 1e-3 * abs(float(on))


# ------------------------------------------------------- Cooper stand-in switch
def test_cooper_standin_none_removes_the_cooper_source_only():
    g = _columns()
    g["q_v"] = 1.3 * saturation_mixing_ratio_ice(g["T"], g["p_full"])       # Cooper's gate open
    lp = _cfg(do_graupel=False, cirrus_nucleation="cam6_liu_penner", homogeneous_ice_nucleation=True)
    naai = jnp.zeros_like(g["T"])
    cooper = _run(g, lp, naai=naai)
    none = _run(g, lp._replace(cirrus_mixed_phase_standin="none"), naai=naai)
    zeroed = _run(g, lp._replace(N_i_nuc_max=0.0), naai=naai)
    assert float(jnp.max(cooper.dN_i_dt - none.dN_i_dt)) > 0.0
    for k in ("dN_i_dt", "dq_i_dt", "dq_v_dt", "dT_dt"):
        np.testing.assert_allclose(np.asarray(getattr(none, k)), np.asarray(getattr(zeroed, k)), rtol=1e-13, atol=0)
    with pytest.raises(ValueError, match="cirrus_mixed_phase_standin"):
        _run(g, lp._replace(cirrus_mixed_phase_standin="meyers"), naai=naai)
    with pytest.raises(ValueError, match="read only under"):
        _run(g, _cfg(do_graupel=False, cirrus_mixed_phase_standin="none"))


# ------------------------------------------------------------ config wiring
@pytest.mark.parametrize("flat,leaf,value,cli,extra", [
    ("morrison_mg2_snow_accretes_rain", "mg2_snow_accretes_rain", True, ["--morrison-mg2-snow-accretes-rain"], {}),
    ("morrison_mg2_cam_inputs", "mg2_cam_inputs", True, ["--morrison-mg2-cam-inputs"], {}),
    ("morrison_cirrus_mixed_phase_standin", "cirrus_mixed_phase_standin", "none",
     ["--morrison-cirrus-mixed-phase-standin", "none"], {}),
])
def test_switch_wiring(flat, leaf, value, cli, extra):
    from scripts.run.run_amip import build_arg_parser

    from legoesm.atmosphere.physics.microphysics.config import (
        MorrisonConfig,
        ThompsonConfig,
        apply_microphysics_experiment_flags,
    )
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    base = MorrisonConfig()
    assert getattr(apply_microphysics_experiment_flags(base, "morrison", **{flat: value}), leaf) == value
    with pytest.raises(ValueError, match=flat):
        apply_microphysics_experiment_flags(ThompsonConfig(), "thompson", **{flat: value})
    with pytest.raises((TypeError, ValueError)):
        apply_microphysics_experiment_flags(base, "morrison", **{flat: "bogus"})
    assert thread_morrison_scalars(ExperimentConfig(microphysics="morrison"), "morrison", base) is base
    assert getattr(thread_morrison_scalars(ExperimentConfig(microphysics="morrison", **{flat: value}), "morrison",
                                           base), leaf) == value
    args = build_arg_parser().parse_args(["--dataset", "analytical", "--microphysics", "morrison", *cli])
    assert getattr(args, flat) == value
    assert ExperimentConfig._field_defaults[flat] == MorrisonConfig._field_defaults[leaf]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), True])
def test_melt_sharpness_field_validated(bad):
    from legoesm.driver.config import ExperimentConfig
    ExperimentConfig(microphysics="morrison", morrison_melt_sharpness=40.0).validate_strict()
    with pytest.raises(ValueError, match="morrison_melt_sharpness"):
        ExperimentConfig(microphysics="morrison", morrison_melt_sharpness=bad).validate_strict()
