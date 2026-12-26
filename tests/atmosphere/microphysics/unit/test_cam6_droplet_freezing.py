"""CAM's bulk-aerosol droplet freezing, ``MorrisonConfig.cirrus_mixed_phase_standin="cam6_bulk"``
(use_hetfrz_classnuc = .false.): MG2 Bigg immersion + dust contact freezing of cloud droplets
(``_warm_rain.mg2_droplet_freezing``), the immersion runaway limit nnuccc*lcldm <= nnuccd, and the
Meyers (1992) deposition term in naai (``cam6_nucleate_ice.nucleati(meyers=True)``).

Oracle: the cesm-jax translation of CESM 2.2.2 ``immersion_freezing``, ``contact_freezing`` and
``nucleati`` (``scripts/validate/oracle/cam6_droplet_freezing/make_fixture.py``), rtol 1e-12 at the
hard limits.  RULE 5: per-case gaps of the three smooth switches at the faithful deck's widths,
and gradients through them.  RULE 0: the whole call closes water and frozen moist static energy,
and the freezing moves cloud water to cloud ice with its heat of fusion.  x64.
"""
from __future__ import annotations

import json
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
from legoesm.atmosphere.physics.microphysics import cam6_nucleate_ice as NI  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics.cam6_ndrop_bam import (  # noqa: E402
    BulkAerosolProps,
    cam6_bulk_contact_nacon,
)
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402

from tests.atmosphere.microphysics.unit import test_morrison_prognostic_nc_act as A  # noqa: E402
from tests.atmosphere.microphysics.unit import test_morrison_prognostic_nc_ice as I  # noqa: E402
from tests.atmosphere.microphysics.unit.test_morrison_prognostic_nc import _cfg  # noqa: E402

J = jnp.asarray
F = np.load(Path(__file__).resolve().parents[1] / "oracle_fixtures" / "cam6_droplet_freezing.npz")
META = json.loads(str(F["meta"]))
HARD = MorrisonConfig()._replace(melt_sharpness=math.inf, mg2_presence_ramp_top=W.MG2_QSMALL)
DECK_MELT_SHARPNESS = 40.0       # amip_production_cam6_faithful_micro.yaml (0.1 K)
DECK_T_W, DECK_REL_W = 0.1, 0.01  # morrison_cirrus_T_width_K / _rel_width in the faithful deck
TOP = 5                          # top_lev used below

# RULE 5 recorded gaps (share of the hard value kept at the deck widths), measured 2026-12-09
GAP_COLD_STEP = [1.0, 1.0, 0.5, 0.00856, 0.0]              # T = 269.15 - (2, 1, 0.5, 0.1, 0) widths
GAP_PRESENCE = [0.103515625, 0.5, 0.896484375]             # in-cloud water 1/4, 1/2, 3/4 up the presence step
GAP_RUNAWAY = [1.0, 1.0, 0.99306853, 0.90908978, 0.5]   # nnuccd / (nnuccc lcldm) = 4, 2, 1, 1.1^-1, 0.5 (hard: min(1, x))
GAP_MEYERS_T = [1.0, 0.5, 0.0]                             # tc = -0.0, +0.05, +0.1 (warm side of tc < 0)
GAP_MEYERS_QC = [1.0, 0.5, 0.0]                            # qc = 1e-12 (1 + 0.01 x (0+, 0.5, 1)) below


def _kernel(cfg, t=None, **over):
    a = {k: J(F[k]) for k in ("t", "p", "qcic", "ncic", "pgam", "lamc", "relvar")}
    if t is not None:
        a["t"] = t
    a.update(over)
    return W.mg2_droplet_freezing(a["t"], a["p"], a["qcic"], a["ncic"], a["pgam"], a["lamc"], a["relvar"],
                                  J(F["nacon"].T), cfg)


def test_fixture_covers_the_branches():
    assert META["bimm"] == HARD.bigg_bimm and META["aimm"] == HARD.bigg_aimm
    for k in ("nnuccc", "nnucct"):
        assert (F[k] > 0).sum() > 2000 and (F[k] == 0).sum() > 300
    assert (F["onimey"] > 0).sum() > 1000 and (F["onimey"] == 0).sum() > 1000


def test_kernels_match_the_reference_at_the_hard_limit():
    got = [np.asarray(x) for x in _kernel(HARD)]
    for g, k in zip(got, ("mnuccc", "nnuccc", "mnucct", "nnucct")):
        np.testing.assert_allclose(g, F[k], rtol=1e-12, atol=0.0, err_msg=k)
        assert ((g == 0.0) == (F[k] == 0.0)).all(), k


def _nucleati(T, p, qc, rho, meyers, wT=0.0, wr=0.0):
    z = jnp.zeros_like(T)
    one = jnp.ones_like(T)
    return NI.nucleati(0.5 * one, T, p, one, 0.5 * one, qc, z, z, rho, z, z, z, NI.SUBGRID, wT, wr,
                       meyers=meyers)[0]


def _meyers(T, rho):
    """Meyers et al. (1992) number [1/kg], ungated."""
    esl, esi = NI._svp(T)
    return np.asarray(NI.MEYERS[0] * jnp.exp(NI.MEYERS[1] * (esl - esi) / esi - NI.MEYERS[2]) * NI.PER_CM3 / rho)


def test_meyers_matches_the_reference_at_the_hard_limit():
    args = [J(F[k]) for k in ("mey_t", "mey_p", "mey_qc", "mey_rho")]
    on = np.asarray(_nucleati(*args, True))
    np.testing.assert_allclose(on, F["nuci"], rtol=1e-12, atol=0.0)
    assert ((on == 0.0) == (F["nuci"] == 0.0)).all()
    assert (np.asarray(_nucleati(*args, False)) == 0.0).all()      # no aerosol: Meyers is all of it


def test_contact_nuclei_are_dust_bins_2_to_4_below_top_lev():
    names = ("SULFATE", "DUST1", "DUST2", "DUST3", "DUST4")
    props = BulkAerosolProps(names, (1.0,) * 5, (2.0,) * 5, (0.5,) * 5, (1e15, 2e15, 3e15, 4e15, 5e15))
    T = jnp.full((2, 8), 260.0)
    p = jnp.full((2, 8), 6e4)
    mmr = jnp.stack([jnp.full((2, 8), 1e-9 * (i + 1)) for i in range(5)])
    nacon = np.asarray(cam6_bulk_contact_nacon(mmr, T, p, props, TOP))
    rho = 6e4 / (C.R_d * 260.0)
    assert nacon.shape == (4, 2, 8) and (nacon[0] == 0).all() and (nacon[:, :, :TOP] == 0).all()
    for b, i in ((1, 2), (2, 3), (3, 4)):
        np.testing.assert_allclose(nacon[b, :, TOP:], 1e-9 * (i + 1) * rho * props.num_to_mass[i], rtol=1e-14)
    with pytest.raises(ValueError):
        cam6_bulk_contact_nacon(mmr[:2], T, p, BulkAerosolProps(*(f[:2] for f in props)), TOP)


# ------------------------------------------------------------------ RULE 5
def test_smooth_default_gaps_per_case():
    cfg = HARD._replace(melt_sharpness=DECK_MELT_SHARPNESS)
    w = W.RAMP_WIDTH_PER_SHARPNESS / DECK_MELT_SHARPNESS
    i = int(np.argmax(F["nnucct"] * F["nnuccc"]))                  # a point with both kernels on
    pick = {k: J(np.full(5, F[k][i])) for k in ("p", "qcic", "ncic", "pgam", "lamc", "relvar")}
    T = 269.15 - J([2.0, 1.0, 0.5, 0.1, 0.0]) * w
    nac = J(np.repeat(F["nacon"][i][:, None], 5, 1))
    args = (pick["p"], pick["qcic"], pick["ncic"], pick["pgam"], pick["lamc"], pick["relvar"], nac)
    soft = np.asarray(W.mg2_droplet_freezing(T, *args, cfg)[1])
    hard = np.asarray(W.mg2_droplet_freezing(T - 1e-9, *args, HARD)[1])   # just inside T < 269.15
    np.testing.assert_allclose(soft / hard, GAP_COLD_STEP, rtol=1e-6, atol=1e-12)
    # immersion runaway limit: the factor on nnuccc at the deck width vs MG2's min(1, nnuccd/(nnuccc lcldm))
    want = J([4.0, 2.0, 1.0, 1.0 / 1.1, 0.5])
    dt = 1800.0
    soft = np.asarray(W.mg2_qi_conservation_ratio(want * dt, jnp.zeros(5), jnp.ones(5), dt, 1.0, width=DECK_REL_W))
    np.testing.assert_allclose(soft, GAP_RUNAWAY, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(np.asarray(W.mg2_qi_conservation_ratio(want * dt, jnp.zeros(5), jnp.ones(5), dt, 1.0)),
                               np.minimum(1.0, np.asarray(want)), rtol=1e-14)
    # Meyers gates, each on its warm / dry side, relative to the ungated Meyers value at the same state
    o3 = jnp.ones(3)
    p, rho = 6e4 * o3, 6e4 / (C.R_d * 270.0) * o3
    tT = C.T_freeze + J([1e-9, 0.5, 1.0]) * DECK_T_W
    got = np.asarray(_nucleati(tT, p, 1e-6 * o3, rho, True, DECK_T_W, DECK_REL_W)) / _meyers(tT, rho)
    np.testing.assert_allclose(got, GAP_MEYERS_T, rtol=1e-6, atol=1e-9)
    qc = NI.QC_SMALL * (1.0 - DECK_REL_W * J([1e-9, 0.5, 1.0]))
    T5 = (C.T_freeze - 10.0) * o3
    got = np.asarray(_nucleati(T5, p, qc, rho, True, DECK_T_W, DECK_REL_W)) / _meyers(T5, rho)
    np.testing.assert_allclose(got, GAP_MEYERS_QC, rtol=1e-6, atol=1e-9)


def test_cloud_water_presence_step_gap_and_gradient():
    """qcic >= 1e-18 kg/kg: recorded share at the default step, MG2's hard test at its floor, and a
    non-zero finite derivative through the step."""
    i = int(np.argmax(F["nnucct"] * F["nnuccc"]))
    pick = {k: J(np.full(3, F[k][i])) for k in ("t", "p", "ncic", "pgam", "lamc", "relvar")}
    nac = J(np.repeat(F["nacon"][i][:, None], 3, 1))
    top = MorrisonConfig().mg2_presence_ramp_top
    assert top > W.MG2_QSMALL
    soft_cfg = HARD._replace(mg2_presence_ramp_top=top)

    def frz(u, cfg):          # u: position in the step
        q = W.MG2_QSMALL + u * (top - W.MG2_QSMALL)
        return W.mg2_droplet_freezing(pick["t"], pick["p"], q, *(pick[k] for k in ("ncic", "pgam", "lamc", "relvar")),
                                      nac, cfg)
    u = J([0.25, 0.5, 0.75])
    for s, h in zip(frz(u, soft_cfg), frz(u, HARD)):
        assert (np.asarray(h) > 0).all()
        np.testing.assert_allclose(np.asarray(s / h), GAP_PRESENCE, rtol=1e-6, atol=1e-12)
    f = lambda x: 1e-3 * frz(x, soft_cfg)[3]  # noqa: E731
    check_grads(f, (u,), order=1, modes=("rev",), rtol=1e-4, eps=1e-4)
    assert (np.asarray(jax.grad(lambda x: f(x).sum())(u)) > 0).all()


def test_gradients_through_the_smooth_switches():
    cfg = HARD._replace(melt_sharpness=DECK_MELT_SHARPNESS)
    w = W.RAMP_WIDTH_PER_SHARPNESS / DECK_MELT_SHARPNESS
    i = int(np.argmax(F["nnucct"] * F["nnuccc"]))
    pick = [J(np.full(3, F[k][i])) for k in ("p", "qcic", "ncic", "pgam", "lamc", "relvar")]
    nac = J(np.repeat(F["nacon"][i][:, None], 3, 1))

    def frz(t):
        m1, _, m2, n2 = W.mg2_droplet_freezing(t, *pick, nac, cfg)
        return 1e6 * (m1 + m2) + 1e-3 * n2

    t0 = 269.15 - J([0.75, 0.5, 0.25]) * w
    check_grads(frz, (t0,), order=1, modes=("rev",), rtol=1e-4)
    assert (np.asarray(jax.grad(lambda t: frz(t).sum())(t0)) < 0).all()

    o3 = jnp.ones(3)
    p, rho = 6e4 * o3, 6e4 / (C.R_d * 270.0) * o3

    def mey(t, u):     # u: position inside the cloud-water gate, qc = qsmall_m (1 - w u)
        qc = NI.QC_SMALL * (1.0 - DECK_REL_W * u)
        return _nucleati(t, p, qc, rho, True, DECK_T_W, DECK_REL_W) * 1e-6

    t1 = C.T_freeze + J([0.02, 0.05, 0.08])
    u1 = J([0.2, 0.5, 0.8])
    check_grads(lambda t: mey(t, -100.0 * o3), (t1,), order=1, modes=("rev",), rtol=1e-4, eps=1e-4)
    check_grads(lambda u: mey((C.T_freeze - 10.0) * o3, u), (u1,), order=1, modes=("rev",), rtol=1e-4, eps=1e-3)
    gt = np.asarray(jax.grad(lambda t: mey(t, -100.0 * o3).sum())(t1))
    gu = np.asarray(jax.grad(lambda u: mey((C.T_freeze - 10.0) * o3, u).sum())(u1))
    assert np.isfinite(gt).all() and (gt < 0).all() and np.isfinite(gu).all() and (gu < 0).all()

    def lim(nd):
        return W.mg2_qi_conservation_ratio(nd * 1800.0, jnp.zeros(3), jnp.ones(3), 1800.0, 1.0, width=DECK_REL_W)

    nd = J([0.995, 1.0, 1.005])
    check_grads(lim, (nd,), order=1, modes=("rev",), rtol=1e-4)
    assert (np.asarray(jax.grad(lambda x: lim(x).sum())(nd)) > 0).all()


# ---------------------------------------------------------------- whole call
def _whole(standin, naai_kg=5e6, smooth=False, force_nacon=False, dust=1.0):
    """Cold (258 K) mixed-phase columns of the prognostic-number fixture, with dust and naai."""
    fx = A._fx()
    c, T, hyd = I._cold(fx)
    g = {k: J(fx[f"col_{k}"]) for k in
         ("q_v", "q_c", "cf", "q_r", "N_r", "p_full", "p_half", "rho", "nc_kg", "relvar", "npccn")}
    dz = (g["p_half"][:, 1:] - g["p_half"][:, :-1]) / (C.g * g["rho"])
    z = jnp.zeros_like(T)
    kw = dict(q_c=g["q_c"], q_r=g["q_r"], q_i=z, q_s=z, q_g=z, N_c=g["nc_kg"] * g["rho"], N_r=g["N_r"], N_i=z,
              N_s=z)
    kw.update(hyd)
    cfg = _cfg(do_snow_to_graupel=False, cirrus_nucleation="cam6_liu_penner", homogeneous_ice_nucleation=True,
               cirrus_mixed_phase_standin=standin)
    if smooth:
        cfg = cfg._replace(melt_sharpness=DECK_MELT_SHARPNESS, cirrus_T_width_K=DECK_T_W,
                           cirrus_rel_width=DECK_REL_W)
    extra = {}
    if standin == "cam6_bulk" or force_nacon:
        extra["nacon"] = jnp.stack([z] + [jnp.where(c, dust * x, 0.0) for x in (1e4, 3e4, 1e4)])
    out = M.morrison_microphysics(
        T, g["q_v"], HydrometeorState(**kw), g["p_full"], g["p_half"], g["rho"], dz, float(fx["dt"]), cfg,
        cloud_fraction=g["cf"], relvar=g["relvar"], npccn=g["npccn"] * g["rho"],
        naai=jnp.where(c, naai_kg, 0.0), **extra)
    return out, g, hyd, c


def _col(g, x):
    return np.asarray((x * (g["p_half"][:, 1:] - g["p_half"][:, :-1]) / C.g).sum(1))


@pytest.mark.parametrize("smooth", [False, True], ids=["hard", "deck"])
def test_whole_call_conserves_and_freezes_droplets(smooth):
    on, g, _, _ = _whole("cam6_bulk", smooth=smooth)
    off, _, _, _ = _whole("none", smooth=smooth)
    scale = np.abs(_col(g, off.dq_c_dt)).max()
    for o in (on, off):
        water = _col(g, o.dq_v_dt + o.dq_c_dt + o.dq_r_dt + o.dq_i_dt + o.dq_s_dt + o.dq_g_dt)
        assert np.abs(water + np.asarray(o.precipitation)).max() <= 1e-12 * scale
        dh = _col(g, C.c_pd * o.dT_dt + C.L_v * o.dq_v_dt - C.L_f * (o.dq_i_dt + o.dq_s_dt + o.dq_g_dt))
        assert np.abs(dh - C.L_f * np.asarray(o.precip_frozen)).max() <= 1e-10 * C.L_f * scale
    frz = np.asarray(on.qc_budget["heterogeneous_freezing"])
    assert "heterogeneous_freezing" not in off.qc_budget
    assert (frz <= 0).all() and -frz.min() > 1e-5 * np.abs(np.asarray(off.dq_c_dt)).max()
    # cloud water lost to freezing reappears as frozen water
    d_frozen = (_col(g, (on.dq_i_dt + on.dq_s_dt) - (off.dq_i_dt + off.dq_s_dt))
                + np.asarray(on.precip_frozen - off.precip_frozen))
    assert d_frozen.max() > 1e-5 * scale   # its heat of fusion is checked by the energy closure above
    nb = on.nc_budget["heterogeneous_freezing"]
    assert (np.asarray(nb) <= 0).all() and float(nb.min()) < 0


def test_immersion_limited_by_nnuccd(monkeypatch):
    """No contact nuclei: droplets frozen per step never exceed MG2's nnuccd, cell by cell (read from the
    limiter's own call), are zero with no naai, and the bound binds somewhere."""
    fx = A._fx()
    rho = np.asarray(fx["col_rho"])
    # MG2's nnuccd = (naai max(cf, mincld) - N_i)/dt binds only in a narrow window: aim at 0.1 /kg/s per cell
    naai_bind = (1e5 + 0.1 * float(fx["dt"])) / np.maximum(np.asarray(fx["col_cf"]), W.MG2_MINCLD)
    zero, _, _, _ = _whole("cam6_bulk", naai_kg=0.0, dust=0.0)
    assert (np.asarray(zero.qc_budget["heterogeneous_freezing"]) == 0.0).all()
    real = M.mg2_qi_conservation_ratio
    binds = False
    for naai in (naai_bind, 1e7):
        calls = []
        monkeypatch.setattr(M, "mg2_qi_conservation_ratio", lambda *a, **k: calls.append(a) or real(*a, **k))
        out, _, _, _ = _whole("cam6_bulk", naai_kg=naai, dust=0.0)
        q_avail, src, snk, dt = (np.asarray(x) for x in calls[0][:4])
        nnuccd, unlimited = q_avail / dt, snk                                   # [1/kg/s, grid]
        assert (src == 0).all()
        frozen = -np.asarray(out.nc_budget["heterogeneous_freezing"]) / rho    # [1/kg/s]
        assert (frozen <= np.minimum(nnuccd, unlimited) * (1.0 + 1e-12)).all()
        binds |= bool(((unlimited > 2.0 * nnuccd) & (nnuccd > 0) & (frozen > 0.99 * nnuccd)).any())
    assert binds


def test_switch_refusals():
    with pytest.raises(ValueError, match="nacon"):
        fx = A._fx()
        c, T, hyd = I._cold(fx)
        g = {k: J(fx[f"col_{k}"]) for k in ("q_v", "cf", "p_full", "p_half", "rho", "relvar")}
        z = jnp.zeros_like(T)
        h = HydrometeorState(q_c=z, q_r=z, q_i=z, q_s=z, q_g=z, N_c=z, N_r=z, N_i=z, N_s=z)
        M.morrison_microphysics(T, g["q_v"], h, g["p_full"], g["p_half"], g["rho"], z + 100.0, 600.0,
                                _cfg(cirrus_nucleation="cam6_liu_penner", homogeneous_ice_nucleation=True,
                                     cirrus_mixed_phase_standin="cam6_bulk"),
                                cloud_fraction=g["cf"], relvar=g["relvar"], npccn=z, naai=z)
    with pytest.raises(ValueError, match="nacon= is read only"):
        _whole("none", force_nacon=True)
