"""microphysics="icon_graupel": repo satad -> ICON graupel -> repo satad.

Wiring (user 2026-12-15: the repo saturation adjustment, no second one; votes
V42 in .physics-validator/icon_oracle/graupel_1mom/port/RULES.md): dispatch,
registry, the driver sequence and its arguments, conservation of the two
adjustments, gradients and jit parity at the default.  The graupel switches'
RULE 5 tests are in test_icon_graupel_smooth.py, the adjustment's in the gSAM
tests; the KNOWN DIFFERENCE against ICON's own satad -> graupel -> satad is
measured by port/sequence_gap.py (no oracle match is claimed here).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.integration import (  # noqa: E402
    get_microphysics_fn, min_tracer_slots)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.driver.kernel_registry import MICROPHYSICS_REGISTRY, resolve_kernel  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "graupel_1mom"
sys.path.insert(0, str(PV / "port"))
import smooth_gaps as sg  # noqa: E402

CASES = {name: (arrays, init, opts) for name, arrays, init, opts in sg.cases(PV / "banked" / "fixtures")}
COLS = list(range(0, 300, 38))[:8]
SRC = dict(q_c="qc", q_r="qr", q_i="qi", q_s="qs", q_g="qg")
TEND = ("dT_dt", "dq_v_dt", "dq_c_dt", "dq_r_dt", "dq_i_dt", "dq_s_dt", "dq_g_dt", "precipitation")
GSAM_HARD = dict(gsam_satadj_excess_sharpness=math.inf, gsam_satadj_qc_floor_sharpness=math.inf,
                 gsam_satadj_p_min_width_pa=0.0)


def _inputs(name="base", cols=COLS):
    arrays, _, opts = CASES[name]
    a = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in arrays.items()}
    z = jnp.zeros_like(a["t"])
    h = HydrometeorState(**{k: a[v] for k, v in SRC.items()},
                         **{f: z for f in HydrometeorState._fields if f not in SRC})
    return a, h, float(opts["zdt"])


def _call(a, h, dt, cfg=ig.IconGraupelConfig()):
    return ig.icon_graupel_microphysics(a["t"], a["qv"], h, a["p"], None, a["rho"], a["dz"], dt, cfg)


def _gsam(t, qv, qc, p, cfg):
    return saturation_adjustment_gsam(
        t, qv, qc, p, excess_sharpness=cfg.gsam_satadj_excess_sharpness,
        qc_floor_sharpness=cfg.gsam_satadj_qc_floor_sharpness,
        p_min_width_pa=cfg.gsam_satadj_p_min_width_pa)


def _graupel(a, h, t, qv, qc, dt, cfg):
    """graupel_run with the arguments mo_nwp_gscp_interface.f90:471-510 passes
    (namelist defaults), written out independently of the scheme wrapper."""
    n = t.shape[0]
    z2, z1 = jnp.zeros_like(t), jnp.zeros((n,), t.dtype)
    f = ig.IconGraupelFields(
        dz=a["dz"], t=t, p=a["p"], rho=a["rho"], qv=qv, qc=qc, qi=h.q_i, qr=h.q_r, qs=h.q_s,
        qg=h.q_g, qnc=jnp.full((n,), 200.0e6), qnc3d=None,
        zninc=5.0 * jnp.exp(0.304 * (constants.T_freeze - t)),
        prr_gsp=z1, prs_gsp=z1, pri_gsp=z1, prg_gsp=z1, qrsflux=z2, ddt_tend_t=z2,
        ddt_tend_qv=z2, ddt_tend_qc=z2, ddt_tend_qi=z2, ddt_tend_qr=z2, ddt_tend_qs=z2)
    return ig.icon_graupel(f, ig.icon_graupel_coefficients(cfg), zdt=dt, qi0=0.0, qc0=0.0,
                           iv_start=0, iv_end=n, k_start=0, use3dcdnc=False, l_cv=cfg.l_cv,
                           ldass_lhn=False, ldiag_ttend=False, ldiag_qtend=False,
                           ithermo_water=0, lvariable_rain_n0=False,
                           widths=ig.icon_graupel_widths(cfg))


def test_dispatch_registry_and_slots():
    name, fn, cfg = get_microphysics_fn(MicrophysicsConfig(scheme="icon_graupel"))
    assert name == "icon_graupel" and cfg == ig.IconGraupelConfig()
    a, h, dt = _inputs(cols=COLS[:2])
    got = fn(a["t"], a["qv"], h, a["p"], None, a["rho"], a["dz"], dt, cfg)
    ref = _call(a, h, dt)
    for k in TEND:   # dispatch wraps the backend (precision override); same numbers
        assert np.isfinite(np.asarray(getattr(ref, k))).all(), k
        np.testing.assert_array_equal(np.asarray(getattr(got, k)), np.asarray(getattr(ref, k)), err_msg=k)
    assert resolve_kernel(MICROPHYSICS_REGISTRY, "icon_graupel") is ig.icon_graupel_microphysics
    assert min_tracer_slots("icon_graupel") == 6


def test_driver_defaults():
    """ICON namelist defaults, except l_cv (c_pd heating, vote R1)."""
    c = ig.IconGraupelConfig()
    assert (c.qi0, c.qc0, c.ithermo_water, c.l_cv) == (0.0, 0.0, 0, False)
    assert ig._ICON_CLOUD_NUM == 200.0e6


@pytest.mark.parametrize("hard", [False, True])
def test_is_satad_graupel_satad(hard):
    """The call equals adjustment -> graupel_run (driver arguments) -> adjustment,
    and each of the three steps changes the state (no step is a no-op here)."""
    a, h, dt = _inputs()
    cfg = ig.IconGraupelConfig(**GSAM_HARD) if hard else ig.IconGraupelConfig()
    if hard:
        cfg = cfg._replace(**ig.ICON_GRAUPEL_HARD_LIMIT)
    t1, qv1, qc1 = _gsam(a["t"], a["qv"], h.q_c, a["p"], cfg)
    g = _graupel(a, h, t1, qv1, qc1, dt, cfg)
    t2, qv2, qc2 = _gsam(g.t, g.qv, g.qc, a["p"], cfg)
    out = _call(a, h, dt, cfg)
    exp = dict(dT_dt=(t2 - a["t"]) / dt, dq_v_dt=(qv2 - a["qv"]) / dt, dq_c_dt=(qc2 - h.q_c) / dt,
               dq_r_dt=(g.qr - h.q_r) / dt, dq_i_dt=(g.qi - h.q_i) / dt,
               dq_s_dt=(g.qs - h.q_s) / dt, dq_g_dt=(g.qg - h.q_g) / dt,
               precipitation=g.prr_gsp + (g.prs_gsp + g.pri_gsp + g.prg_gsp),
               precip_frozen=g.prs_gsp + g.pri_gsp + g.prg_gsp)
    for k, v in exp.items():
        np.testing.assert_array_equal(np.asarray(getattr(out, k)), np.asarray(v), err_msg=k)
    assert float(jnp.abs(t1 - a["t"]).max()) > 0.0       # satad #1 acts
    assert float(jnp.abs(g.t - t1).max()) > 0.0          # graupel acts
    assert float(jnp.abs(t2 - g.t).max()) > 0.0          # satad #2 acts
    for k in ("dN_c_dt", "dN_r_dt", "dN_i_dt"):
        assert not np.asarray(getattr(out, k)).any(), k


def test_adjustments_add_no_water():
    """ICON's graupel does not close the column water budget in one call (the
    surface rate is the mean of old and new flux, gscp_graupel.f90:1430: base
    fixture 7.3e-3 of the column water at the hard limit, bitwise the oracle's).
    Each adjustment conserves q_v + q_c cell by cell, and the call's residual is
    graupel's own, measured from graupel's input (vote R5: 1e-12)."""
    a, h, dt = _inputs()
    cfg = ig.IconGraupelConfig()
    m = a["rho"] * a["dz"]
    q0 = a["qv"] + sum(getattr(h, k) for k in SRC)
    scale = (m * q0).sum(1)
    t1, qv1, qc1 = _gsam(a["t"], a["qv"], h.q_c, a["p"], cfg)
    g = _graupel(a, h, t1, qv1, qc1, dt, cfg)
    t2, qv2, qc2 = _gsam(g.t, g.qv, g.qc, a["p"], cfg)
    for (qa, ca), (qb, cb) in (((a["qv"], h.q_c), (qv1, qc1)), ((g.qv, g.qc), (qv2, qc2))):
        np.testing.assert_allclose(np.asarray((m * (qb + cb - qa - ca)).sum(1) / scale), 0.0,
                                   rtol=0.0, atol=1e-12)
    q1 = qv1 + qc1 + h.q_r + h.q_i + h.q_s + h.q_g
    qg = g.qv + g.qc + g.qr + g.qi + g.qs + g.qg
    res_graupel = (m * (qg - q1)).sum(1) + dt * (g.prr_gsp + g.prs_gsp + g.pri_gsp + g.prg_gsp)
    assert float(jnp.abs(res_graupel / scale).max()) > 1e-6     # the graupel residual is real
    out = _call(a, h, dt, cfg)
    dq = dt * (out.dq_v_dt + out.dq_c_dt + out.dq_r_dt + out.dq_i_dt + out.dq_s_dt + out.dq_g_dt)
    res_call = (m * dq).sum(1) + dt * out.precipitation
    np.testing.assert_allclose(np.asarray(res_call / scale), np.asarray(res_graupel / scale),
                               rtol=0.0, atol=1e-12)


def test_mixed_precision_geometry_is_cast():
    """fp32 state with fp64 dz / p / rho (vote R2) runs and equals the all-fp32 call."""
    a, h, dt = _inputs()
    assert all(a[k].dtype == jnp.float64 for k in ("p", "rho", "dz"))
    a32 = {k: v.astype(jnp.float32) for k, v in a.items()}
    h32 = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), h)
    ref = _call(a32, h32, dt)
    mixed = ig.icon_graupel_microphysics(a32["t"], a32["qv"], h32, a["p"], None, a["rho"],
                                         a["dz"], dt, ig.IconGraupelConfig())
    for k in TEND + ("precip_frozen",):
        x = np.asarray(getattr(mixed, k))
        assert x.dtype == np.float32 and np.isfinite(x).all(), k
        np.testing.assert_array_equal(x, np.asarray(getattr(ref, k)), err_msg=k)


def _flat_fn(a, h, dt):
    base = {k: a[k] for k in ("t", "qv")} | {k: getattr(h, k) for k in SRC}
    out0 = _call(a, h, dt)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(out0, k)).max()), 1e-300) for k in TEND}

    def f(u):
        st = {k: base[k] * (1.0 + u[i]) for i, k in enumerate(base)}
        hh = h._replace(**{k: st[k] for k in SRC})
        o = ig.icon_graupel_microphysics(st["t"], st["qv"], hh, a["p"], None, a["rho"], a["dz"], dt,
                                         ig.IconGraupelConfig())
        return jnp.concatenate([(getattr(o, k) * norm[k]).ravel() for k in TEND])
    return f, len(base)


def test_gradients_at_the_default():
    """Finite, non-zero reverse-mode gradient; forward derivative matches
    central differences per output array (criterion of
    test_icon_graupel_smooth.py::test_gradients_at_the_default, votes V27/V38)."""
    a, h, dt = _inputs()
    f, nvar = _flat_fn(a, h, dt)
    f = jax.jit(f)
    u = jnp.zeros((nvar,) + a["t"].shape)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0
    v = jax.random.normal(jax.random.PRNGKey(1), u.shape)
    ad = np.asarray(jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])(u, v))
    n2, n1 = a["t"].size, a["t"].shape[0]
    sizes = [n1 if k == "precipitation" else n2 for k in TEND]
    edges = np.cumsum([0] + sizes)
    fds = [(np.asarray(f(u + e * v)) - np.asarray(f(u - e * v))) / (2 * e)
           for e in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)]
    bad = {}
    for k, lo, hi in zip(TEND, edges[:-1], edges[1:]):
        scale = max(np.abs(ad[lo:hi]).max(), np.abs(fds[-1][lo:hi]).max())
        if scale == 0.0:
            continue
        errs = [np.abs(fd[lo:hi] - ad[lo:hi]).max() / scale for fd in fds]
        converging = min(errs) <= 1e-2 and any(errs[i] >= 5.0 * errs[i + 1] >= 25.0 * errs[i + 2]
                                               for i in range(len(errs) - 2))
        if not (min(errs) <= 1e-5 or converging):
            bad[k] = errs
    assert not bad, bad


def test_eager_vs_jit_parity():
    a, h, dt = _inputs()
    jit_out = jax.jit(_call, static_argnums=(2,))(a, h, dt)
    with jax.disable_jit():
        eager = _call(a, h, dt)
    for k in TEND + ("precip_frozen",):
        np.testing.assert_allclose(np.asarray(getattr(eager, k)), np.asarray(getattr(jit_out, k)),
                                   rtol=1e-9, atol=1e-18, err_msg=k)
