"""FV3 duo ``-DUSE_COND`` (+ ``-DMOIST_CAPPA`` on NH) condensate loading.

ORACLE STATUS: no ``-DUSE_COND`` Fortran fixture exists yet (no local
Fortran compiler; the cluster build is prepared in
``scripts/cluster/fv3_native/build_use_cond_oracle.sbatch``, awaiting
approval).  Until it lands, every USE_COND arm is gated here against
HAND-DERIVED, LITERAL NumPy transcriptions of the Fortran loops (cited
line by line), plus the structural identities that must hold bit for
bit:

* the default program is untouched (use_cond off: no new key, no new op);
* a USE_COND step with ZERO condensate on the hydrostatic arm is bitwise
  the vapour-only moist step (every new factor is ``x*(1-0.)``, exact);
* ``q_con = 0`` makes geopk's ``peg``/``pkg`` the full ``p1d``/``pk``
  bitwise.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm.core.fv3_native_physics_coupling import (  # noqa: E402
    FV3_WATER_SPECIES,
    fv3_q_con,
    moist_cv_fv3,
)
from legoesm.core.fv3_nh_core import riem_solver3, riem_solver_c, sim1_solver  # noqa: E402
from legoesm.core.fv3_pgrad import geopk  # noqa: E402
from legoesm.grids.fv3_native_gridstruct import (  # noqa: E402
    FV3_C_ICE,
    FV3_C_LIQ,
    FV3_CP_AIR,
    FV3_CV_AIR,
    FV3_CV_VAP,
    FV3_GRAV,
    FV3_KAPPA,
    FV3_RDGAS,
    FV3_RVGAS,
)
from tests.grids.test_fv3_pgrad import BD, _geopk_kw, _synthetic  # noqa: E402

RTOL = 1.0e-12


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# ---------------------------------------------------------------- thermo
def test_cv_constants_are_fv_mapz_parameters():
    # fv_mapz.F90:46-47 on the GFS pair (gfs_constants.h: rvgas 461.50,
    # rdgas 287.05, cp_air 1004.6): cv_vap = 3*rvgas = 1384.5 (the
    # Fortran's own comment), cv_air = cp_air - rdgas = 717.55
    assert FV3_CV_VAP == pytest.approx(1384.5, rel=1e-15)  # const-ok: fv_mapz.F90:46
    assert FV3_CV_AIR == pytest.approx(717.55, rel=1e-14)  # const-ok: fv_mapz.F90:47


@pytest.mark.parametrize("nwat", [3, 5, 6])
def test_moist_cv_and_q_con_literal(nwat):
    rng = np.random.default_rng(3)
    q = [rng.uniform(0.0, 2e-3, (5, 4)) for _ in range(nwat)]
    cvm, qd = moist_cv_fv3(q, cv_air=FV3_CV_AIR, cv_vap=FV3_CV_VAP,
                           c_liq=FV3_C_LIQ, c_ice=FV3_C_ICE)
    if nwat == 3:     # fv_mapz.F90:3616-3620  case(4)
        qd_ref = q[1] + q[2]
        cvm_ref = ((1. - (q[0] + qd_ref)) * FV3_CV_AIR + q[0] * FV3_CV_VAP
                   + qd_ref * FV3_C_LIQ)
    else:             # :3621-3628 case(5) / :3629-3636 case(6)
        ql = q[1] + q[2]
        qs = q[3] + q[4] if nwat == 5 else q[3] + q[4] + q[5]
        qd_ref = ql + qs
        cvm_ref = ((1. - (q[0] + qd_ref)) * FV3_CV_AIR + q[0] * FV3_CV_VAP
                   + ql * FV3_C_LIQ + qs * FV3_C_ICE)
    assert np.array_equal(qd, qd_ref) and np.array_equal(cvm, cvm_ref)
    assert np.array_equal(fv3_q_con(q), qd_ref)
    assert FV3_WATER_SPECIES[:3] == ("q_v", "q_c", "q_r")


# ---------------------------------------------------------------- geopk
def _geopk_literal(delp, pt, hs, q_con, *, km, ptop, akap, cp_air, box):
    """dyn_core.F90:2713-2779 USE_COND branch, literal loops over box."""
    (i0, i1), (j0, j1) = box
    ptk = ptop ** akap
    gz = {}
    for i in range(i0, i1):
        for j in range(j0, j1):
            peg = [ptop]
            pkg = [ptk]
            for k in range(1, km + 1):
                peg.append(peg[k - 1] + delp[i, j, k - 1] * (1. - q_con[i, j, k - 1]))
                pkg.append(np.exp(akap * np.log(peg[k])))
            g = [0.0] * (km + 1)
            g[km] = hs[i, j]
            for k in range(km - 1, -1, -1):
                g[k] = g[k + 1] + cp_air * pt[i, j, k] * (pkg[k + 1] - pkg[k])
            gz[i, j] = np.array(g)
    return gz


@pytest.mark.parametrize("cg", [True, False])
def test_geopk_use_cond_literal(cg):
    km = 3
    st = _synthetic(km)
    rng = np.random.default_rng(11)
    q_con = rng.uniform(0.0, 5e-3, st["delp"].shape)
    kw = {**_geopk_kw(km, cg=cg, computehalo=False), "q_con": q_con,
          "use_cond": True}
    got = geopk(jnp.asarray(st["delp"]), jnp.asarray(st["pt"]),
                jnp.asarray(st["hs"]), BD, **kw)
    lo = BD.ng - (1 if cg else 2)
    hi = BD.ng + BD.ie + (1 if cg else 2)
    box = ((lo, hi), (lo, hi))
    ref = _geopk_literal(st["delp"], st["pt"], st["hs"], q_con, km=km,
                         ptop=kw["ptop"], akap=kw["akap"],
                         cp_air=kw["cp_air"], box=box)
    gz = np.asarray(got["gz"])
    worst = max(_rel(gz[i, j, :], ref[i, j]) for (i, j) in ref)
    assert worst <= RTOL, worst
    # pk/pe/peln/pkz stay the FULL-pressure dry outputs (only gz changes)
    dry = geopk(jnp.asarray(st["delp"]), jnp.asarray(st["pt"]),
                jnp.asarray(st["hs"]), BD,
                **_geopk_kw(km, cg=cg, computehalo=False))
    for nm in ("pk", "pe", "peln", "pkz"):
        assert np.array_equal(np.asarray(got[nm]), np.asarray(dry[nm])), nm
    assert not np.array_equal(gz, np.asarray(dry["gz"]))


def test_geopk_use_cond_zero_q_con_is_bitwise_dry():
    km = 3
    st = _synthetic(km)
    args = (jnp.asarray(st["delp"]), jnp.asarray(st["pt"]),
            jnp.asarray(st["hs"]), BD)
    kw = _geopk_kw(km, cg=False, computehalo=False)
    dry = geopk(*args, **kw)
    wet = geopk(*args, **{**kw, "q_con": np.zeros_like(st["delp"]),
                          "use_cond": True})
    for nm in dry:
        assert np.array_equal(np.asarray(dry[nm]), np.asarray(wet[nm])), nm


def test_geopk_use_cond_guards():
    km = 3
    st = _synthetic(km)
    kw = _geopk_kw(km, cg=True, computehalo=False)
    with pytest.raises(ValueError, match="USE_COND"):
        geopk(st["delp"], st["pt"], st["hs"], BD, **{**kw, "use_cond": True})
    # without USE_COND q_con stays unreferenced (the certified contract)
    a = geopk(st["delp"], st["pt"], st["hs"], BD, **kw)
    b = geopk(st["delp"], st["pt"], st["hs"], BD,
              **{**kw, "q_con": np.full_like(st["delp"], 0.3)})
    for nm in a:
        assert np.array_equal(np.asarray(a[nm]), np.asarray(b[nm])), nm


# ---------------------------------------------------------------- SIM1
def _sim1_literal(dt, rgas, gama, kappa, dm2, pm2, pem, w2, dz2, pt2, ws,
                  p_fac, gm2, cp2):
    """nh_utils.F90:1193-1324 with -DMOIST_CAPPA, literal i/k loops."""
    ni, km = dm2.shape
    r3 = 1.0 / 3.0
    pe = np.zeros((ni, km + 1))
    w2 = w2.copy()
    dz2 = dz2.copy()
    for i in range(ni):
        t1g = 2. * dt * dt
        rdt = 1. / dt
        aa = np.zeros(km); bb = np.zeros(km); dd = np.zeros(km)
        w1 = np.zeros(km); g_rat = np.zeros(km); gam = np.zeros(km + 1)
        pp = np.zeros(km + 1)
        for k in range(km):
            pe[i, k] = np.exp(gm2[i, k] * np.log(-dm2[i, k] / dz2[i, k] * rgas * pt2[i, k])) - pm2[i, k]
            w1[k] = w2[i, k]
        for k in range(km - 1):
            g_rat[k] = dm2[i, k] / dm2[i, k + 1]
            bb[k] = 2. * (1. + g_rat[k])
            dd[k] = 3. * (pe[i, k] + g_rat[k] * pe[i, k + 1])
        bet = bb[0]
        pp[0] = 0.
        pp[1] = dd[0] / bet
        bb[km - 1] = 2.
        dd[km - 1] = 3. * pe[i, km - 1]
        for k in range(1, km):
            gam[k] = g_rat[k - 1] / bet
            bet = bb[k] - gam[k]
            pp[k + 1] = (dd[k] - pp[k]) / bet
        for k in range(km - 1, 0, -1):
            pp[k] = pp[k] - gam[k] * pp[k + 1]
        for k in range(1, km):
            aa[k] = t1g * 0.5 * (gm2[i, k - 1] + gm2[i, k]) / (dz2[i, k - 1] + dz2[i, k]) * (pem[i, k] + pp[k])
        bet = dm2[i, 0] - aa[1]
        w2[i, 0] = (dm2[i, 0] * w1[0] + dt * pp[1]) / bet
        for k in range(1, km - 1):
            gam[k] = aa[k] / bet
            bet = dm2[i, k] - (aa[k] + aa[k + 1] + aa[k] * gam[k])
            w2[i, k] = (dm2[i, k] * w1[k] + dt * (pp[k + 1] - pp[k]) - aa[k] * w2[i, k - 1]) / bet
        p1 = t1g * gm2[i, km - 1] / dz2[i, km - 1] * (pem[i, km] + pp[km])
        gam[km - 1] = aa[km - 1] / bet
        bet = dm2[i, km - 1] - (aa[km - 1] + p1 + aa[km - 1] * gam[km - 1])
        w2[i, km - 1] = (dm2[i, km - 1] * w1[km - 1] + dt * (pp[km] - pp[km - 1]) - p1 * ws[i] - aa[km - 1] * w2[i, km - 2]) / bet
        for k in range(km - 2, -1, -1):
            w2[i, k] = w2[i, k] - gam[k + 1] * w2[i, k + 1]
        pe[i, 0] = 0.
        for k in range(km):
            pe[i, k + 1] = pe[i, k] + dm2[i, k] * (w2[i, k] - w1[k]) * rdt
        p1 = (pe[i, km - 1] + 2. * pe[i, km]) * r3
        dz2[i, km - 1] = -dm2[i, km - 1] * rgas * pt2[i, km - 1] * np.exp((cp2[i, km - 1] - 1.) * np.log(max(p_fac * pm2[i, km - 1], p1 + pm2[i, km - 1])))
        for k in range(km - 2, -1, -1):
            p1 = (pe[i, k] + bb[k] * pe[i, k + 1] + g_rat[k] * pe[i, k + 2]) * r3 - g_rat[k] * p1
            dz2[i, k] = -dm2[i, k] * rgas * pt2[i, k] * np.exp((cp2[i, k] - 1.) * np.log(max(p_fac * pm2[i, k], p1 + pm2[i, k])))
    return pe, w2, dz2


def _column(ni=5, km=6, seed=2):
    rng = np.random.default_rng(seed)
    akap = FV3_KAPPA
    ptop = 300.0
    dp = np.linspace(4.0e3, 1.6e4, km)[None, :] * (1.0 + 0.02 * rng.standard_normal((ni, km)))
    pem = np.concatenate([np.full((ni, 1), ptop), ptop + np.cumsum(dp, axis=1)], axis=1)
    pm2 = dp / np.log(pem[:, 1:] / pem[:, :-1])
    T = 250.0 + 30.0 * np.linspace(0, 1, km)[None, :] + rng.standard_normal((ni, km))
    pkz = pm2 ** akap
    pt2 = T / pkz
    dm2 = dp / FV3_GRAV
    dz2 = -FV3_RDGAS * T / FV3_GRAV * np.log(pem[:, 1:] / pem[:, :-1]) * (1.0 + 0.01 * rng.standard_normal((ni, km)))
    w2 = rng.standard_normal((ni, km))
    ws = 0.1 * rng.standard_normal(ni)
    cp2 = akap * (1.0 + 0.02 * rng.uniform(-1, 1, (ni, km)))
    gm2 = 1.0 / (1.0 - cp2)
    return dict(dm2=dm2, pm2=pm2, pem=pem, w2=w2, dz2=dz2, pt2=pt2, ws=ws,
                gm2=gm2, cp2=cp2, akap=akap)


def test_sim1_moist_cappa_literal():
    c = _column()
    dt, p_fac = 20.0, 0.05
    gama = 1.0 / (1.0 - c["akap"])
    ref = _sim1_literal(dt, FV3_RDGAS, gama, c["akap"], c["dm2"], c["pm2"],
                        c["pem"], c["w2"], c["dz2"], c["pt2"], c["ws"],
                        p_fac, c["gm2"], c["cp2"])
    got = sim1_solver(dt, FV3_RDGAS, gama, c["akap"], *[jnp.asarray(c[k]) for k in
                      ("dm2", "pm2", "pem", "w2", "dz2", "pt2", "ws")],
                      p_fac, gm2=jnp.asarray(c["gm2"]), cp2=jnp.asarray(c["cp2"]))
    for a, b, nm in zip(got, ref, ("pe", "w2", "dz2")):
        assert _rel(a, b) <= RTOL, (nm, _rel(a, b))


def test_sim1_constant_cappa_matches_dry_kappa():
    """cappa == kappa everywhere: the MOIST_CAPPA algebra reduces to the
    dry one (t1g*0.5*(gm2+gm2) == gama*2dt*dt up to rounding)."""
    c = _column()
    dt, p_fac = 20.0, 0.05
    akap = c["akap"]
    gama = 1.0 / (1.0 - akap)
    ops = [jnp.asarray(c[k]) for k in ("dm2", "pm2", "pem", "w2", "dz2", "pt2", "ws")]
    dry = sim1_solver(dt, FV3_RDGAS, gama, akap, *ops, p_fac)
    cp2 = jnp.full_like(ops[0], akap)
    wet = sim1_solver(dt, FV3_RDGAS, gama, akap, *ops, p_fac,
                      gm2=1.0 / (1.0 - cp2), cp2=cp2)
    for a, b in zip(wet, dry):
        assert _rel(a, b) <= RTOL
    with pytest.raises(ValueError, match="both or neither"):
        sim1_solver(dt, FV3_RDGAS, gama, akap, *ops, p_fac, gm2=cp2)


# ---------------------------------------------------- Riemann solvers (pm2)
def _riem_state(ni=4, nj=4, ng=3, km=6, seed=5):
    rng = np.random.default_rng(seed)
    m = ni + 2 * ng
    dp = np.linspace(4.0e3, 1.6e4, km)[None, None, :] * (1.0 + 0.01 * rng.standard_normal((m, m, km)))
    ptop = 300.0
    pe = np.concatenate([np.full((m, m, 1), ptop), ptop + np.cumsum(dp, axis=2)], axis=2)
    T = 250.0 + 30.0 * np.linspace(0, 1, km)[None, None, :]
    pt = T / ((dp / np.log(pe[..., 1:] / pe[..., :-1])) ** FV3_KAPPA)
    dz = -FV3_RDGAS * T / FV3_GRAV * np.log(pe[..., 1:] / pe[..., :-1])
    zs = np.zeros((m, m))
    zh = np.concatenate([np.cumsum(-dz[..., ::-1], axis=2)[..., ::-1], zs[..., None]], axis=2)
    q_con = rng.uniform(0.0, 4e-3, (m, m, km))
    cappa = FV3_KAPPA * (1.0 + 0.01 * rng.uniform(-1, 1, (m, m, km)))
    return dict(dp=dp, pt=pt, zh=zh, zs=zs, q_con=q_con, cappa=cappa, ptop=ptop,
                w=0.1 * rng.standard_normal((m, m, km)), ni=ni, nj=nj, ng=ng, km=km, m=m)


def test_riem_solver3_use_cond_pm2_literal(monkeypatch):
    """nh_core.F90:99-131: pm2 from the condensate-free peg/pelng, and the
    per-cell gm2/cp2 handed to SIM1 -- captured at the SIM1 call."""
    import legoesm.core.fv3_nh_core as nc
    s = _riem_state()
    seen = {}
    real = nc.sim1_solver

    def spy(*a, **k):
        seen["pm2"] = np.asarray(a[5])
        seen["pem"] = np.asarray(a[6])
        seen.update({kk: np.asarray(v) for kk, v in k.items()})
        return real(*a, **k)

    monkeypatch.setattr(nc, "sim1_solver", spy)
    ni, nj, ng, km, m = s["ni"], s["nj"], s["ng"], s["km"], s["m"]
    z = lambda *sh: jnp.zeros(sh)  # noqa: E731
    nc.riem_solver3(0, 10.0, (1 + 0, ni, 1, nj, ng), km, FV3_KAPPA, FV3_CP_AIR,
                    s["ptop"], jnp.asarray(s["zs"]), jnp.asarray(s["w"]),
                    z(ni, nj, km), jnp.asarray(s["pt"]), jnp.asarray(s["dp"]),
                    jnp.asarray(s["zh"]), z(ni + 2, km + 1, nj + 2),
                    z(m, m, km + 1), z(m, m, km + 1), z(ni, nj, km + 1),
                    z(ni, km + 1, nj), z(ni, nj), 0.05, 1.0,
                    q_con=jnp.asarray(s["q_con"]), cappa=jnp.asarray(s["cappa"]))
    w = (slice(ng, ng + ni), slice(ng, ng + nj))
    dp = s["dp"][w].reshape(-1, km)
    qc = s["q_con"][w].reshape(-1, km)
    pm2 = np.zeros_like(dp)
    for b in range(dp.shape[0]):
        peg = [s["ptop"]]; pelng = [np.log(s["ptop"])]
        for k in range(1, km + 1):
            peg.append(peg[k - 1] + dp[b, k - 1] * (1. - qc[b, k - 1]))
            pelng.append(np.log(peg[k]))
        for k in range(km):
            pm2[b, k] = (peg[k + 1] - peg[k]) / (pelng[k + 1] - pelng[k])
    assert _rel(seen["pm2"], pm2) <= RTOL
    cp2 = s["cappa"][w].reshape(-1, km)
    assert np.array_equal(seen["cp2"], cp2)
    assert np.array_equal(seen["gm2"], 1. / (1. - cp2))
    # pem stays the FULL pressure (nh_core.F90:107-108)
    pem = np.concatenate([np.full((dp.shape[0], 1), s["ptop"]),
                          s["ptop"] + np.cumsum(dp, axis=1)], axis=1)
    assert _rel(seen["pem"], pem) <= 1e-15


def test_riem_solver_c_use_cond_pm2_literal(monkeypatch):
    """nh_utils.F90:355-383 (log(ratio) form, ring window is-1..ie+1)."""
    import legoesm.core.fv3_nh_core as nc
    s = _riem_state()
    seen = {}
    real = nc.sim1_solver

    def spy(*a, **k):
        seen["pm2"] = np.asarray(a[5])
        seen.update({kk: np.asarray(v) for kk, v in k.items()})
        return real(*a, **k)

    monkeypatch.setattr(nc, "sim1_solver", spy)
    ni, nj, ng, km, m = s["ni"], s["nj"], s["ng"], s["km"], s["m"]
    gz = s["zh"] * FV3_GRAV
    nc.riem_solver_c(1, 10.0, (1, ni, 1, nj, ng), km, FV3_KAPPA, FV3_CP_AIR,
                     s["ptop"], jnp.asarray(s["zs"]), jnp.asarray(s["w"]),
                     jnp.asarray(s["pt"]), jnp.asarray(s["dp"]),
                     jnp.asarray(gz), jnp.zeros((m, m, km + 1)),
                     jnp.zeros((m, m)), 0.05, 1.0,
                     q_con=jnp.asarray(s["q_con"]), cappa=jnp.asarray(s["cappa"]))
    w = (slice(ng - 1, ng + ni + 1), slice(ng - 1, ng + nj + 1))
    dp = s["dp"][w].reshape(-1, km)
    qc = s["q_con"][w].reshape(-1, km)
    pm2 = np.zeros_like(dp)
    for b in range(dp.shape[0]):
        peg = [s["ptop"]]
        for k in range(1, km + 1):
            peg.append(peg[k - 1] + dp[b, k - 1] * (1. - qc[b, k - 1]))
        for k in range(km):
            pm2[b, k] = (peg[k + 1] - peg[k]) / np.log(peg[k + 1] / peg[k])
    assert _rel(seen["pm2"], pm2) <= RTOL
    cp2 = s["cappa"][w].reshape(-1, km)
    assert np.array_equal(seen["cp2"], cp2)
    assert np.array_equal(seen["gm2"], 1. / (1. - cp2))


# ---------------------------------------------------------------- d_sw2
def test_d_sw2_q_con_update_literal():
    """sw_core.F90:1111-1129 (mass-weighted update with the OLD delp from
    allflux slot 3) and d_sw5 :1628-1633 (divide by the NEW delp); the
    certified delp/pt outputs are unchanged by carrying q_con."""
    from legoesm.core.fv3_duo_sw_core import GridFlags, d_sw2_duo
    from legoesm.core.fv3_native_sw_core import Bounds
    n, ng, nq = 4, 3, 1
    bd = Bounds.single_tile(n, ng)
    m = n + 2 * ng
    rng = np.random.default_rng(9)
    delp = 1.0e3 * (1.0 + 0.1 * rng.uniform(size=(m, m)))
    pt = 300.0 + rng.uniform(size=(m, m))
    q_con = 1e-3 * rng.uniform(size=(m, m))
    afx = rng.standard_normal((n + 1, n, 4 + nq))
    afy = rng.standard_normal((n, n + 1, 4 + nq))
    rarea = 1.0 / (1.0e8 * (1.0 + 0.1 * rng.uniform(size=(m, m))))
    gs = {"rarea": rarea}
    args = (jnp.asarray(delp), jnp.asarray(pt), jnp.asarray(afx),
            jnp.asarray(afy), gs, GridFlags(), bd)
    dry = d_sw2_duo(*args)
    wet = d_sw2_duo(*args, q_con=jnp.asarray(q_con))
    assert np.array_equal(np.asarray(dry["delp"]), np.asarray(wet["delp"]))
    assert np.array_equal(np.asarray(dry["pt"]), np.asarray(wet["pt"]))
    assert "q_con" not in dry
    got = np.asarray(wet["q_con"])
    ref = q_con.copy()
    for i in range(n):
        for j in range(n):
            I, J = i + ng, j + ng
            ra = rarea[I, J]
            qcm = delp[I, J] * q_con[I, J] + (afx[i, j, 2] - afx[i + 1, j, 2]
                                              + afy[i, j, 2] - afy[i, j + 1, 2]) * ra
            dpn = delp[I, J] + (afx[i, j, 0] - afx[i + 1, j, 0]
                                + afy[i, j, 0] - afy[i, j + 1, 0]) * ra
            ref[I, J] = qcm / dpn
    assert np.array_equal(got, ref)


# ---------------------------------------------------------------- model
@pytest.fixture(scope="module")
def _grid():
    from legoesm.grids.factory import create_fv3_duo_grid
    return create_fv3_duo_grid(12)


def _model(grid, **kw):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel)
    return FV3DuoDynamicsModel(grid, FV3DuoConfig(km=10, eta="analytic",
                                                  **kw))


def test_config_guards(_grid):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig
    assert FV3DuoConfig().use_cond is False      # opt-in (vote recorded)
    with pytest.raises(ValueError, match="moist=True"):
        _model(_grid, use_cond=True)
    with pytest.raises(ValueError, match="cond_nwat"):
        _model(_grid, use_cond=True, moist=True, cond_nwat=4)


def test_hydrostatic_zero_condensate_is_bitwise_vapour_only(_grid):
    """Every USE_COND factor is x*(1.-0.) = x exactly when q_c = q_r = 0,
    so on the hydrostatic arm (no moist kappa) the step is bit-identical
    to the vapour-only moist step."""
    m0 = _model(_grid, moist=True)
    m1 = _model(_grid, moist=True, use_cond=True)
    st = m0.dcmip16_initial_state(do_pert=True)
    q0 = st["q"][0]
    st = {**st, "q": [q0, jnp.zeros_like(q0), jnp.zeros_like(q0)]}
    a = m0.step(st, 900.0)
    b = m1.step(st, 900.0)
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    assert set(a["state"]) == set(st["state"]) == set(b["state"])
    for x, y in zip(la, lb):
        assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("hydrostatic", [True, False])
def test_condensate_changes_the_dynamics_and_conserves_mass(_grid,
                                                            hydrostatic):
    """A condensate anomaly is NOT passive under use_cond (the winds move)
    and the step conserves dry+moist air mass (global delp*area) to
    round-off; the condensate tracers' own mass likewise."""
    m1 = _model(_grid, moist=True, use_cond=True, hydrostatic=hydrostatic)
    st = m1.dcmip16_initial_state(do_pert=False)
    q0 = st["q"][0]
    qc = 1.0e-3 * (q0 > 0)
    base = {**st, "q": [q0, jnp.zeros_like(q0), jnp.zeros_like(q0)]}
    wet = {**st, "q": [q0, qc, jnp.zeros_like(q0)]}
    a = m1.step(base, 900.0)
    b = m1.step(wet, 900.0)
    du = float(jnp.max(jnp.abs(a["state"]["u"] - b["state"]["u"])))
    assert du > 1e-6, du
    ng, n = _grid.ng, _grid.n
    area = np.stack([np.asarray(_grid.ctx_np["gs6"][t]["area"])[ng:ng + n, ng:ng + n]
                     for t in range(6)])

    def mass(s, f):
        return float(np.sum(np.asarray(f)[:, ng:ng + n, ng:ng + n, :]
                            * area[..., None]))
    m0 = mass(wet, wet["state"]["delp"])
    m1_ = mass(b, b["state"]["delp"])
    assert abs(m1_ - m0) / m0 <= 1e-12, (m1_ - m0) / m0
    c0 = mass(wet, wet["state"]["delp"] * wet["q"][1])
    c1 = mass(b, b["state"]["delp"] * b["q"][1])
    assert abs(c1 - c0) / c0 <= 1e-12, (c1 - c0) / c0


def test_hydrostatic_q_con_routing_and_transport_budget(_grid, monkeypatch):
    """The C-grid geopk sees the ENTRY q_con (moist_cp qd of the tracers,
    dyn_core.F90:533 precedes d_sw), the D-grid geopk the d_sw-ADVECTED
    one (:1401 follows :1344); and the in-step condensate mass closes to
    round-off (q_con seam flux averaged, see the assert)."""
    import legoesm.core.fv3_cgrid_phase_3d as cg
    import legoesm.core.fv3_dsw_tail_3d as tl
    import legoesm.core.fv3_dynamics as fd
    ng, n = _grid.ng, _grid.n
    area = jnp.asarray(np.stack(
        [np.asarray(_grid.ctx_np["gs6"][t]["area"])[ng:ng + n, ng:ng + n]
         for t in range(6)]))
    rec = {"c": [], "d": [], "budget": []}

    def _spy_geopk(mod, key):
        real = mod.geopk

        def spy(*a, q_con=None, use_cond=False, **k):
            if use_cond:
                jax.debug.callback(
                    lambda x: rec[key].append(np.asarray(x)),
                    q_con[ng:ng + n, ng:ng + n, :])
            return real(*a, q_con=q_con, use_cond=use_cond, **k)
        monkeypatch.setattr(mod, "geopk", spy)

    _spy_geopk(cg, "c")
    _spy_geopk(tl, "d")
    real_loop = fd.acoustic_loop_3d

    def loop_spy(ctx, st, *a, **k):
        out = real_loop(ctx, st, *a, **k)

        def cm(s):
            return jnp.sum(s["delp"][:, ng:ng + n, ng:ng + n, :]
                           * s["q_con"][:, ng:ng + n, ng:ng + n, :]
                           * area[..., None])
        jax.debug.callback(lambda x, y: rec["budget"].append(
            (float(x), float(y))), cm(st), cm(out["state"]))
        return out
    monkeypatch.setattr(fd, "acoustic_loop_3d", loop_spy)

    m = _model(_grid, moist=True, use_cond=True)
    st = m.dcmip16_initial_state(do_pert=True)
    q0 = st["q"][0]
    qc = 2.0e-3 * q0 / jnp.max(q0)
    st = {**st, "q": [q0, qc, 0.5 * qc]}
    m.step(st, 900.0)
    entry = [np.asarray(fv3_q_con([np.asarray(st["q"][i][t])[ng:ng + n, ng:ng + n, :]
                                   for i in range(3)])) for t in range(6)]
    # callbacks under vmap/scan carry no ordering guarantee: match by value
    c_all = [np.asarray(x).reshape(n, n, -1) for x in rec["c"]]
    d_all = [np.asarray(x).reshape(n, n, -1) for x in rec["d"]]
    assert len(c_all) == len(d_all) > 0
    for e in entry:                      # first sub-step C stage = entry
        assert any(np.array_equal(e, c) for c in c_all)
    for d in d_all:                      # D stage = always post-transport
        assert not any(np.array_equal(e, d) for e in entry)
    (b0, b1), = rec["budget"]
    # RULE 0: in-step condensate mass closes to round-off.  The Fortran
    # leaves slot 3 (q_con) un-averaged at the face seams
    # (dyn_core.F90:856), which drifts -3.2003e-06 relative per call here
    # (C12 L10, n_split=8, dt=900 s); the port averages it (departure,
    # fv3_dsw_phase_3d._average_q_con_slot), measured -3.4e-15.
    assert abs((b1 - b0) / b0) <= 1e-13, (b1 - b0) / b0


def test_hydrostatic_close_out_divides_by_one_minus_q_con():
    """Vote V1 (the one departure): the hydrostatic last-step close-out
    returns T, not T*(1-q_con).  Same face, same remap, use_cond on vs
    off: the only difference is the extra (1-q_con) divisor, q_con of
    the REMAPPED tracers.  Fails if that divisor is dropped (pt_on would
    equal pt_off, off by q_con ~ 1e-3 relative)."""
    from legoesm.core.fv3_mapz import lagrangian_to_eulerian
    from tests.grids.test_fv3_mapz import _tracers
    from tests.grids.test_fv3_native_mapz import _face

    def run(use_cond):
        f = _face()[0]
        f["r_vir"] = FV3_RVGAS / FV3_RDGAS - 1.0
        q = _tracers(f, ntracer=3)
        return lagrangian_to_eulerian(
            **{k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v)
               for k, v in f.items()},
            q=[jnp.asarray(x) for x in q], sphum_index=0,
            adiabatic=False, use_cond=use_cond, cond_nwat=3), f

    on, f = run(True)
    off, _ = run(False)
    ia, n = f["ng"], f["n"]
    w = (slice(ia, ia + n), slice(ia, ia + n))
    pt_on = np.asarray(on.pt)[w]
    pt_off = np.asarray(off.pt)[w]
    qc = np.asarray(on.q_con)
    assert qc.min() > 1e-4, qc.min()
    assert _rel(pt_on * (1.0 - qc), pt_off) <= RTOL
    assert _rel(pt_on, pt_off) > 1e-4          # non-vacuity: divisor bites
