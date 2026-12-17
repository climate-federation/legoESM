"""microphysics="icon_aes_graupel": repo satad -> ICON AES graupel -> repo satad,
as ICON's cloud_mig (mo_cloud_mig.f90:108-235) with the repo adjustment (user
2026-12-15).  Dispatch, registry, the call sequence and its arguments, water
bookkeeping of the adjustments, gradients and jit parity at the default.  The
graupel switches' RULE 5 tests are in test_icon_aes_graupel_smooth.py; the
KNOWN DIFFERENCE vs ICON's own cloud_mig is measured by port/sequence_gap.py.
"""
import math
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.integration import (  # noqa: E402
    get_microphysics_fn, min_tracer_slots)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.driver.kernel_registry import MICROPHYSICS_REGISTRY, resolve_kernel  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_muphys"
from test_icon_aes_graupel_smooth import sg  # noqa: E402  (the AES port's smooth_gaps)

CASES = {name: (arrays, opts) for name, arrays, opts in sg.cases(PV / "banked" / "fixtures")}
COLS = list(range(0, 300, 38))[:8]
SRC = dict(q_c="qc", q_r="qr", q_i="qi", q_s="qs", q_g="qg")
TEND = ("dT_dt", "dq_v_dt", "dq_c_dt", "dq_r_dt", "dq_i_dt", "dq_s_dt", "dq_g_dt", "precipitation")
GSAM_HARD = dict(gsam_satadj_excess_sharpness=math.inf, gsam_satadj_qc_floor_sharpness=math.inf,
                 gsam_satadj_p_min_width_pa=0.0)


def _inputs(name="base", cols=COLS):
    arrays, opts = CASES[name]
    a = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in arrays.items()}
    z = jnp.zeros_like(a["t"])
    h = HydrometeorState(**{k: a[v] for k, v in SRC.items()},
                         **{f: z for f in HydrometeorState._fields if f not in SRC})
    return a, h, float(opts["dt"])


def _call(a, h, dt, cfg=ag.IconAesGraupelConfig()):
    return ag.icon_aes_graupel_microphysics(a["t"], a["qv"], h, a["p"], None, a["rho"], a["dz"], dt, cfg)


def _gsam(t, qv, qc, p, cfg):
    return saturation_adjustment_gsam(
        t, qv, qc, p, excess_sharpness=cfg.gsam_satadj_excess_sharpness,
        qc_floor_sharpness=cfg.gsam_satadj_qc_floor_sharpness,
        p_min_width_pa=cfg.gsam_satadj_p_min_width_pa)


def _graupel(a, h, t, qv, qc, dt, cfg):
    """graupel_run with cloud_mig's arguments (mo_cloud_mig.f90:139-161), written
    out independently of the scheme wrapper."""
    n = t.shape[0]
    z2, z1 = jnp.zeros_like(t), jnp.zeros((n,), t.dtype)
    f = ag.AesGraupelFields(dz=a["dz"], t=t, p=a["p"], rho=a["rho"], qv=qv, qc=qc, qi=h.q_i, qr=h.q_r,
                            qs=h.q_s, qg=h.q_g, qnc=jnp.full((n,), 50.0e6), prr_gsp=z1, pri_gsp=z1,
                            prs_gsp=z1, prg_gsp=z1, pflx=z2, pre_gsp=z1)
    return ag.icon_aes_graupel(f, ag.icon_aes_graupel_constants(), dt=dt, cia=cfg.cia, iv_start=0, iv_end=n,
                               k_start=0, widths=ag.icon_aes_graupel_widths(cfg))


def test_dispatch_registry_and_slots():
    name, fn, cfg = get_microphysics_fn(MicrophysicsConfig(scheme="icon_aes_graupel"))
    assert name == "icon_aes_graupel" and cfg == ag.IconAesGraupelConfig()
    a, h, dt = _inputs(cols=COLS[:2])
    got = fn(a["t"], a["qv"], h, a["p"], None, a["rho"], a["dz"], dt, cfg)
    ref = _call(a, h, dt)
    for k in TEND:
        assert np.isfinite(np.asarray(getattr(ref, k))).all(), k
        np.testing.assert_array_equal(np.asarray(getattr(got, k)), np.asarray(getattr(ref, k)), err_msg=k)
    assert resolve_kernel(MICROPHYSICS_REGISTRY, "icon_aes_graupel") is ag.icon_aes_graupel_microphysics
    assert min_tracer_slots("icon_aes_graupel") == 6


def test_defaults():
    """cloud_mig_config cia default 1.0; cloud_num 50e6 (mo_cloud_mig.f90:21)."""
    assert ag.IconAesGraupelConfig().cia == 1.0 and ag._AES_CLOUD_NUM == 50.0e6


@pytest.mark.parametrize("hard", [False, True])
def test_is_satad_graupel_satad(hard):
    """The call equals adjustment -> graupel_run -> adjustment with cloud_mig's
    tendencies, and each step changes the state."""
    a, h, dt = _inputs()
    cfg = ag.IconAesGraupelConfig(**GSAM_HARD)._replace(**ag.ICON_AES_GRAUPEL_HARD_LIMIT) if hard \
        else ag.IconAesGraupelConfig()
    t1, qv1, qc1 = _gsam(a["t"], a["qv"], h.q_c, a["p"], cfg)
    g = _graupel(a, h, t1, qv1, qc1, dt, cfg)
    t2, qv2, qc2 = _gsam(g.t, g.qv, g.qc, a["p"], cfg)
    out = _call(a, h, dt, cfg)
    zdtr = 1.0 / dt
    exp = dict(dT_dt=(t2 - a["t"]) * zdtr, precipitation=g.prr_gsp + (g.pri_gsp + g.prs_gsp + g.prg_gsp),
               precip_frozen=g.pri_gsp + g.prs_gsp + g.prg_gsp)
    if hard:   # cloud_mig: MAX((new - old) * zdtr, -old * zdtr); smooth form: test_..._smooth
        for k, new, old in (("dq_v_dt", qv2, a["qv"]), ("dq_c_dt", qc2, h.q_c), ("dq_r_dt", g.qr, h.q_r),
                            ("dq_i_dt", g.qi, h.q_i), ("dq_s_dt", g.qs, h.q_s), ("dq_g_dt", g.qg, h.q_g)):
            exp[k] = ag.fmax((new - old) * zdtr, -old * zdtr)
    for k, v in exp.items():
        np.testing.assert_array_equal(np.asarray(getattr(out, k)), np.asarray(v), err_msg=k)
    assert float(jnp.abs(t1 - a["t"]).max()) > 0.0
    assert float(jnp.abs(g.t - t1).max()) > 0.0
    assert float(jnp.abs(t2 - g.t).max()) > 0.0
    for k in ("dN_c_dt", "dN_r_dt", "dN_i_dt"):
        assert not np.asarray(getattr(out, k)).any(), k


def test_adjustments_add_no_water():
    """Each adjustment conserves q_v + q_c cell by cell; the call's column water
    residual (state change + dt * surface precipitation) is graupel's own."""
    a, h, dt = _inputs()
    cfg = ag.IconAesGraupelConfig()
    m = a["rho"] * a["dz"]
    scale = (m * (a["qv"] + sum(getattr(h, k) for k in SRC))).sum(1)
    t1, qv1, qc1 = _gsam(a["t"], a["qv"], h.q_c, a["p"], cfg)
    g = _graupel(a, h, t1, qv1, qc1, dt, cfg)
    t2, qv2, qc2 = _gsam(g.t, g.qv, g.qc, a["p"], cfg)
    for (qa, ca), (qb, cb) in (((a["qv"], h.q_c), (qv1, qc1)), ((g.qv, g.qc), (qv2, qc2))):
        np.testing.assert_allclose(np.asarray((m * (qb + cb - qa - ca)).sum(1) / scale), 0.0, rtol=0.0, atol=1e-12)
    q1 = qv1 + qc1 + h.q_r + h.q_i + h.q_s + h.q_g
    qg = g.qv + g.qc + g.qr + g.qi + g.qs + g.qg
    res_graupel = (m * (qg - q1)).sum(1) + dt * (g.prr_gsp + g.pri_gsp + g.prs_gsp + g.prg_gsp)
    np.testing.assert_allclose(np.asarray(res_graupel / scale), 0.0, rtol=0.0, atol=1e-12)
    out = _call(a, h, dt, cfg)
    dq = dt * (out.dq_v_dt + out.dq_c_dt + out.dq_r_dt + out.dq_i_dt + out.dq_s_dt + out.dq_g_dt)
    res_call = (m * dq).sum(1) + dt * out.precipitation
    np.testing.assert_allclose(np.asarray(res_call / scale), np.asarray(res_graupel / scale), rtol=0.0, atol=1e-12)


def _flat_fn(a, h, dt):
    base = {k: a[k] for k in ("t", "qv")} | {k: getattr(h, k) for k in SRC}
    out0 = _call(a, h, dt)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(out0, k)).max()), 1e-300) for k in TEND}

    def f(u):
        st = {k: base[k] * (1.0 + u[i]) for i, k in enumerate(base)}
        o = _call(dict(a, t=st["t"], qv=st["qv"]), h._replace(**{k: st[k] for k in SRC}), dt)
        return jnp.concatenate([(getattr(o, k) * norm[k]).ravel() for k in TEND])
    return f, len(base)


def test_gradients_at_the_default():
    """Finite, non-zero reverse-mode gradient; forward derivative converges to
    central differences per output array (test_icon_aes_graupel_smooth.fd_bad)."""
    from test_icon_aes_graupel_smooth import fd_bad
    a, h, dt = _inputs()
    f, nvar = _flat_fn(a, h, dt)
    f = jax.jit(f)
    u = jnp.zeros((nvar,) + a["t"].shape)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0
    n2, n1 = a["t"].size, a["t"].shape[0]
    bad = fd_bad(f, u, TEND, [n1 if k == "precipitation" else n2 for k in TEND])
    assert not bad, bad


def test_eager_vs_jit_parity():
    a, h, dt = _inputs()
    jit_out = jax.jit(_call, static_argnums=(2,))(a, h, dt)
    with jax.disable_jit():
        eager = _call(a, h, dt)
    for k in TEND + ("precip_frozen",):
        np.testing.assert_allclose(np.asarray(getattr(eager, k)), np.asarray(getattr(jit_out, k)),
                                   rtol=1e-9, atol=1e-18, err_msg=k)
