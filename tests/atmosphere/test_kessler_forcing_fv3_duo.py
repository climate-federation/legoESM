"""Kessler on the FV3 duo six-face bundle: the pressure-native column body
and the duo layout bridge (``apply_kessler_step_sixface_jax``).

Run alone or with x64: the duo lane is fp64.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
jax.config.update("jax_enable_x64", True)

from legoesm.grids.vertical import (  # noqa: E402
    create_sigma_coordinate, pressure_from_sigma)
from legoesm.thermo import saturation_mixing_ratio  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import KesslerConfig  # noqa: E402
from legoesm.atmosphere.forcing.idealized.kessler_forcing import (  # noqa: E402
    KESSLER_TRACER_SLOTS, apply_kessler_step_sixface_jax,
    kessler_column_tendencies, kessler_column_tendencies_pressure)
from legoesm.core.fv3_native_physics_coupling import (  # noqa: E402
    moist_cp_warm_rain)
from legoesm.grids.fv3_native_gridstruct import (  # noqa: E402
    FV3_C_LIQ, FV3_CP_AIR, FV3_CP_VAPOR, FV3_GRAV, FV3_KAPPA)

N, NG, KM = 4, 3, 5
M = N + 2 * NG
DT = 300.0
PTOP = 100.0
KW = dict(n=N, ng=NG, km=KM, ptop=PTOP, akap=FV3_KAPPA)


def _columns(ncol=7, nlev=12, seed=3):
    rng = np.random.default_rng(seed)
    T = jnp.asarray(250.0 + 40.0 * rng.random((ncol, nlev)))
    p_s = jnp.asarray(9.0e4 + 2.0e4 * rng.random(ncol))
    sigma = create_sigma_coordinate(nlev, dtype=jnp.float64)
    p_full = pressure_from_sigma(sigma.sigma_full, p_s)
    q_sat = saturation_mixing_ratio(T, p_full)
    q_v = q_sat * jnp.asarray(0.5 + 0.8 * rng.random((ncol, nlev)))  # some supersat
    q_c = jnp.asarray(1e-4 * rng.random((ncol, nlev)))
    q_r = jnp.asarray(1e-4 * rng.random((ncol, nlev)))
    q_c = q_c.at[0, 0].set(-1e-5)                # the floor must still fire
    return T, p_s, sigma, q_v, q_c, q_r


def test_pressure_body_is_the_sigma_adapter_bitwise():
    """The refactor is a pure extraction: sigma adapter == pressure body
    fed the sigma pressures, bytes equal."""
    T, p_s, sigma, q_v, q_c, q_r = _columns()
    cfg = KesslerConfig()
    a = kessler_column_tendencies(T, p_s, q_v, q_c, q_r, sigma, dt=DT,
                                  config=cfg)
    b = kessler_column_tendencies_pressure(
        T, pressure_from_sigma(sigma.sigma_full, p_s),
        pressure_from_sigma(sigma.sigma_half, p_s), q_v, q_c, q_r,
        dt=DT, config=cfg)
    assert any(float(jnp.abs(x).max()) > 0 for x in a), "vacuous: no tendency"
    for x, y in zip(a, b):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


@pytest.fixture(scope="module")
def duo_bundle():
    """A synthetic six-face duo bundle with the lane's OWN pressure
    producer (p_var_hydrostatic), as the HS coupling tests build it."""
    from legoesm.core.fv3_dynamics import p_var_hydrostatic
    from legoesm.grids.fv3_native_gridstruct import FV3_KAPPA
    rng = np.random.default_rng(11)
    ptop = PTOP
    # surface pressure varies per FACE and per COLUMN (codex 2026-09-24:
    # a uniform profile cannot see a pe slice shifted by one cell or a
    # swapped horizontal axis), stretched layers so p_full != sigma * p_s
    ps = 1.0e5 + 2.0e3 * rng.random((6, M, M))
    delp = np.empty((6, M, M, KM))
    for k in range(KM):
        delp[..., k] = (ps - ptop) * (k + 1) / (KM * (KM + 1) / 2)
    press = p_var_hydrostatic(delp, ptop=ptop, akap=FV3_KAPPA, n=N, ng=NG,
                              km=KM)
    press = {nm: np.asarray(press[nm]) for nm in press}   # all five leaves
    pt = 260.0 + 20.0 * rng.random((6, M, M, KM))
    state = dict(u=rng.normal(size=(6, M, M + 1, KM)),
                 v=rng.normal(size=(6, M + 1, M, KM)), pt=pt, delp=delp)
    # q_v near saturation at the layer pressure so Kessler has work to do
    peln6 = np.transpose(press["peln"], (0, 1, 3, 2))
    ci = slice(NG, NG + N)
    p_full_c = delp[:, ci, ci] / (peln6[..., 1:] - peln6[..., :-1])
    q_v = np.zeros((6, M, M, KM))
    q_v[:, ci, ci] = np.asarray(saturation_mixing_ratio(
        jnp.asarray(pt[:, ci, ci]), jnp.asarray(p_full_c))) * 1.2
    q_c = np.zeros_like(q_v); q_c[:, ci, ci] = 2e-4
    q_r = np.zeros_like(q_v); q_r[:, ci, ci] = 1e-4
    return state, press, [jnp.asarray(q_v), jnp.asarray(q_c), jnp.asarray(q_r)]


def test_bridge_matches_a_column_by_column_call(duo_bundle):
    """Layout check: the bridge's (6,n,n,km) transposes/slices reproduce a
    per-column call built independently from pe/peln, bitwise."""
    from legoesm import constants
    from legoesm.atmosphere.physics._shared import virtual_temperature
    state, press, q = duo_bundle
    out_state, out_press, out_q = apply_kessler_step_sixface_jax(
        state, press, q, dt=DT, **KW)
    ci = slice(NG, NG + N)
    cfg = KesslerConfig()
    for t in range(6):
        for i in range(N):
            for j in range(N):
                pe = np.asarray(press["pe"])[t, 1 + i, :, 1 + j]        # (km+1,)
                peln = np.asarray(press["peln"])[t, i, :, j]            # (km+1,)
                # pe carries a one-cell halo, peln does not: the two
                # slices above address the SAME column iff exp(peln)==pe
                # (an off-by-halo pairing cannot satisfy this, GLM)
                assert np.allclose(np.exp(peln), pe, rtol=1e-12, atol=0)
                dp = state["delp"][t, NG + i, NG + j]
                dlnp = peln[1:] - peln[:-1]
                p_full = dp / dlnp
                T = state["pt"][t, NG + i, NG + j]
                qv0 = np.maximum(np.asarray(q[0])[t, NG + i, NG + j], 0.0)
                # FV3's hypsometric thickness, as the bridge passes it
                dz = np.asarray(constants.R_d * virtual_temperature(
                    jnp.asarray(T), jnp.asarray(qv0)) / FV3_GRAV) * dlnp
                dT, dqv, dqc, dqr = kessler_column_tendencies_pressure(
                    jnp.asarray(T)[None], jnp.asarray(p_full)[None],
                    jnp.asarray(pe)[None],
                    *(jnp.asarray(np.asarray(q[s])[t, NG + i, NG + j])[None]
                      for s in range(3)), dt=DT, config=cfg,
                    dz=jnp.asarray(dz)[None])
                # FV3's moist update, written out (fv_update_phys.F90:
                # 324, 335-336, 352, 367-371), NOT the twin under test
                qo = [np.asarray(q[s])[t, NG + i, NG + j] for s in range(3)]
                dq = [np.asarray(d)[0] for d in (dqv, dqc, dqr)]
                q_upd = [a + DT * b for a, b in zip(qo, dq)]
                ps_dt = 1.0 + DT * (dq[0] + dq[1] + dq[2])
                q_adj = [a / ps_dt for a in q_upd]
                cvm = np.asarray(moist_cp_warm_rain(
                    *q_adj, cp_air=FV3_CP_AIR, cp_vapor=FV3_CP_VAPOR,
                    c_liq=FV3_C_LIQ))
                exp_pt = T + np.asarray(dT)[0] * DT * constants.c_pd / cvm
                exp_delp = dp * ps_dt
                assert np.allclose(np.asarray(out_state["pt"])[t, NG + i, NG + j],
                                   exp_pt, rtol=1e-14, atol=0), (t, i, j)
                assert np.allclose(np.asarray(out_state["delp"])[t, NG + i, NG + j],
                                   exp_delp, rtol=1e-14, atol=0), (t, i, j)
                for s in range(3):
                    assert np.allclose(np.asarray(out_q[s])[t, NG + i, NG + j],
                                       q_adj[s], rtol=1e-14, atol=0), (t, i, j, s)
                # the rebuilt pressures follow the new delp: bottom pe
                # is ptop + the column sum, top pe is ptop
                pe_new = np.asarray(out_press["pe"])[t, 1 + i, :, 1 + j]
                assert pe_new[0] == PTOP
                assert np.allclose(
                    pe_new[-1],
                    PTOP + np.asarray(out_state["delp"])[t, NG + i, NG + j].sum(),
                    rtol=1e-14, atol=0)
    moved = np.abs(np.asarray(out_state["pt"]) - state["pt"])[:, ci, ci]
    assert moved.max() > 0.0, "vacuous: Kessler moved nothing"


def test_bridge_touches_only_pt_delp_pressures_and_tracers_on_the_block(
        duo_bundle):
    state, press, q = duo_bundle
    out_state, out_press, out_q = apply_kessler_step_sixface_jax(
        state, press, q, dt=DT, **KW)
    for nm in ("u", "v"):
        assert np.asarray(out_state[nm]).tobytes() == np.asarray(
            state[nm]).tobytes(), nm
    ci = slice(NG, NG + N)
    halo = np.ones((M, M), bool); halo[ci, ci] = False
    for nm in ("pt", "delp"):
        assert np.array_equal(np.asarray(out_state[nm])[:, halo],
                              state[nm][:, halo]), nm
    for s in range(3):
        assert np.array_equal(np.asarray(out_q[s])[:, halo],
                              np.asarray(q[s])[:, halo])
    assert len(out_q) == len(q)
    assert set(out_press) == set(press)
    # rain fell: the column lost mass somewhere
    assert (np.asarray(out_state["delp"])[:, ci, ci].sum(-1)
            < state["delp"][:, ci, ci].sum(-1)).any()


def test_column_mass_change_is_the_surface_rain(duo_bundle):
    """FV3's mass adjustment removes EXACTLY the water that sedimented
    out of the column bottom: sum_k d(delp)/g == -precip*dt per column,
    with precip the dt-limited surface flux the shared core reports
    (to rounding: rho*dz == delp/g on the hydrostatic column)."""
    from legoesm import constants
    from legoesm.atmosphere.physics._shared import compute_rho, virtual_temperature
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
    from legoesm.atmosphere.physics.microphysics.output import make_zero_hydrometeors
    state, press, q = duo_bundle
    out_state, _, _ = apply_kessler_step_sixface_jax(state, press, q, dt=DT,
                                                     **KW)
    ci = slice(NG, NG + N)
    ncol = 6 * N * N
    peln6 = np.transpose(np.asarray(press["peln"]), (0, 1, 3, 2))
    pe6 = np.transpose(np.asarray(press["pe"])[:, 1:N + 1, :, 1:N + 1],
                       (0, 1, 3, 2))
    delp_c = state["delp"][:, ci, ci]
    T = jnp.asarray(state["pt"][:, ci, ci].reshape(ncol, KM))
    p_full = jnp.asarray((delp_c / (peln6[..., 1:] - peln6[..., :-1]))
                         .reshape(ncol, KM))
    p_half = jnp.asarray(pe6.reshape(ncol, KM + 1))
    qv, qc, qr = (jnp.maximum(jnp.asarray(q[i])[:, ci, ci].reshape(ncol, KM), 0.0)
                  for i in range(3))
    hydro = make_zero_hydrometeors(ncol, KM, dtype=T.dtype)._replace(q_c=qc, q_r=qr)
    # FV3's hypsometric thickness, so rho*dz == delp/g (the bridge's dz)
    dlnp = jnp.asarray((peln6[..., 1:] - peln6[..., :-1]).reshape(ncol, KM))
    dz = constants.R_d * virtual_temperature(T, qv) / FV3_GRAV * dlnp
    out = kessler_microphysics(T=T, q_v=qv, hydrometeors=hydro, p_full=p_full,
                               p_half=p_half, rho=compute_rho(T, p_full, qv),
                               dz=dz, dt=DT, config=KesslerConfig())
    precip = np.asarray(out.precipitation).reshape(6, N, N)      # kg/m^2/s
    # the DYCORE's column mass is sum(delp)/FV3_GRAV (codex 2026-09-24:
    # dividing by legoESM's g here would hide a 5e-5 slip in the bridge)
    d_mass = (np.asarray(out_state["delp"])[:, ci, ci] - delp_c).sum(-1) / FV3_GRAV
    assert precip.max() > 0.0, "vacuous: no rain reached the surface"
    assert np.allclose(d_mass, -precip * DT, rtol=1e-9, atol=1e-14)


def test_bridge_jit_equals_eager(duo_bundle):
    state, press, q = duo_bundle
    f = lambda st, pr, qq: apply_kessler_step_sixface_jax(  # noqa: E731
        st, pr, qq, dt=DT, **KW)
    a_state, a_press, a_q = f(state, press, q)
    b_state, b_press, b_q = jax.jit(f)(state, press, q)
    # XLA fusion re-associates (FMA), so jit vs eager is rounding-level,
    # not bitwise -- the HS twin's gate, 1e-13 of peak
    def _close(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return np.abs(x - y).max() <= 1e-13 * max(np.abs(x).max(), 1e-300)
    assert _close(a_state["pt"], b_state["pt"])
    assert _close(a_state["delp"], b_state["delp"])
    assert _close(a_press["pe"], b_press["pe"])
    for x, y in zip(a_q, b_q):
        assert _close(x, y)


def test_bridge_refuses_fewer_than_three_tracers(duo_bundle):
    state, press, q = duo_bundle
    with pytest.raises(ValueError, match="Kessler needs 3 tracers"):
        apply_kessler_step_sixface_jax(state, press, q[:2], dt=DT, **KW)
    assert KESSLER_TRACER_SLOTS == ("q_v", "q_c", "q_r")


# RULE 5 record (x64 SLURM 2026-11-11): max |q| per species (q_v, q_c, q_r)
# after one default step on all-zero water; the bounded smooth switch's
# round-off residual.  Exactly zero at the hard limit.
DEFAULT_GAP_DRY_Q = (3.4496277765e-20, 3.707203646e-20, 0.0)


@pytest.mark.parametrize("hard", [True, False], ids=["hard_limit", "default"])
def test_dry_columns_are_a_no_op(duo_bundle, hard):
    """No vapour, no cloud, no rain -> zero tendency everywhere (a sign or
    layout slip would show up as spurious heating on a dry column)."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    cfg = KesslerConfig(saturation_sharpness=1.0e30) if hard else None
    state, press, _ = duo_bundle
    zeros = [jnp.zeros((6, M, M, KM)) for _ in range(3)]
    out_state, out_press, out_q = apply_kessler_step_sixface_jax(
        state, press, zeros, dt=DT, config=cfg, **KW)
    assert np.array_equal(np.asarray(out_state["pt"]), state["pt"])
    assert np.array_equal(np.asarray(out_state["delp"]), state["delp"])
    for nm in press:
        assert np.array_equal(np.asarray(out_press[nm]), np.asarray(press[nm])), nm
    if hard:
        for x in out_q:
            assert not np.asarray(x).any()
    else:
        np.testing.assert_allclose([float(np.abs(np.asarray(x)).max()) for x in out_q],
                                   DEFAULT_GAP_DRY_Q, rtol=1e-6, atol=1e-12)


# ---------------------------------------------------------------------
# -DUSE_COND deck (FV3DuoConfig.use_cond, PR #2758): the layer thickness
# FV3 hands physics is integrated over the CONDENSATE-FREE pressure
# (fv_compute_p_z, driver/coupled/atmosphere.F90:1203-1225)
# ---------------------------------------------------------------------

def _with_q_con(state, q_con):
    """The use_cond bundle: ``state`` + the dynamics' q_con carry."""
    return {**state, "q_con": jnp.asarray(q_con)}


def _tracer_qd(q):
    return jnp.asarray(q[1]) + jnp.asarray(q[2])      # moist_cp case(4)


def _use_cond_literal_dz_rho(state, press, q):
    """fv_compute_p_z's USE_COND hydrostatic branch, written as the
    Fortran loops (NOT the shared helper under test), on the compute
    window: peg(1) = pe(1); peg(k) = peg(k-1) + delp(k-1)*(1-q_con(k-1));
    dz = rrg*pt*(1+zvir*q_v)*log(peg(k+1)/peg(k)) (FV3 rdgas/zvir, raw
    q_v) with pt = T*(1-(q_c+q_r)), the temperature FV3's hydrostatic
    close-out hands physics; and the column-mass
    density den = delp/(grav*dz)."""
    from legoesm.grids.fv3_native_gridstruct import FV3_RDGAS, FV3_RVGAS
    rrg, zvir = FV3_RDGAS / FV3_GRAV, FV3_RVGAS / FV3_RDGAS - 1.0
    ci = slice(NG, NG + N)
    pe6 = np.transpose(np.asarray(press["pe"])[:, 1:N + 1, :, 1:N + 1],
                       (0, 1, 3, 2))
    delp = np.asarray(state["delp"])[:, ci, ci]
    T = np.asarray(state["pt"])[:, ci, ci]
    qv, qc, qr = (np.asarray(q[s])[:, ci, ci] for s in range(3))
    # Atm%q_con, the dynamics' carry -- NOT re-derived from qc, qr
    q_con = np.asarray(state["q_con"])[:, ci, ci]
    dz = np.empty_like(delp)
    for t in range(6):
        for i in range(N):
            for j in range(N):
                peg = [pe6[t, i, j, 0]]
                for k in range(1, KM + 1):
                    peg.append(peg[k - 1] + delp[t, i, j, k - 1]
                               * (1.0 - q_con[t, i, j, k - 1]))
                for k in range(KM):
                    dlg = np.log(peg[k + 1] / peg[k])
                    # tvm with the RAW q_sph (:1216), no floor; pt is
                    # FV3's hydrostatic close-out T*(1-qd) (vote V7)
                    pt_f = T[t, i, j, k] * (1. - (qc[t, i, j, k]
                                                  + qr[t, i, j, k]))
                    tvm = rrg * pt_f * (1. + zvir * qv[t, i, j, k])
                    dz[t, i, j, k] = tvm * dlg
    return dz, delp / (FV3_GRAV * dz)


def test_use_cond_thickness_is_fv_compute_p_z_literal(duo_bundle,
                                                       monkeypatch):
    """use_cond=True feeds the shared core FV3's condensate-free dz and
    the matching den = delp/(grav*dz), so rho*dz == delp/grav exactly."""
    import legoesm.atmosphere.forcing.idealized.kessler_forcing as KF
    from legoesm.atmosphere.forcing.idealized.kessler_forcing import (
        kessler_tendencies_sixface_jax)
    seen = {}
    real = KF.kessler_column_tendencies_pressure

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(KF, "kessler_column_tendencies_pressure", spy)
    state, press, q = duo_bundle
    # one NEGATIVE vapour cell: fv_compute_p_z reads q_sph raw, so a
    # floor in the thickness would show here
    q = [q[0].at[0, NG, NG, 2].set(-1e-4), q[1], q[2]]
    # a carry that is NOT the tracers' qd (the hydrostatic case: q_con
    # is transported in d_sw, never re-diagnosed by the remap), so a
    # bridge recomputing q_con from the tracers fails the literal
    state = _with_q_con(state, 0.5 * _tracer_qd(q))
    kessler_tendencies_sixface_jax(state, press, q, dt=DT, n=N, ng=NG,
                                   km=KM, use_cond=True)
    dz_lit, rho_lit = _use_cond_literal_dz_rho(state, press, q)
    dz = np.asarray(seen["dz"]).reshape(dz_lit.shape)
    rho = np.asarray(seen["rho"]).reshape(dz_lit.shape)
    assert np.allclose(dz, dz_lit, rtol=1e-13, atol=0)
    assert np.allclose(rho, rho_lit, rtol=1e-13, atol=0)
    ci = slice(NG, NG + N)
    assert np.allclose(rho * dz, np.asarray(state["delp"])[:, ci, ci]
                       / FV3_GRAV, rtol=1e-15, atol=0)
    # the condensate is not a zero: the loading moved the thickness
    seen.clear()
    kessler_tendencies_sixface_jax(state, press, q, dt=DT, n=N, ng=NG, km=KM)
    assert seen["rho"] is None, "default lane must keep the shared rho"
    dz0 = np.asarray(seen["dz"]).reshape(dz_lit.shape)
    assert np.abs(dz / dz0 - 1.0).max() > 1e-5
    # the carry, not the tracers, sets the thickness
    seen.clear()
    kessler_tendencies_sixface_jax(_with_q_con(state, _tracer_qd(q)), press,
                                   q, dt=DT, n=N, ng=NG, km=KM, use_cond=True)
    dz_tr = np.asarray(seen["dz"]).reshape(dz_lit.shape)
    assert np.abs(dz / dz_tr - 1.0).max() > 1e-6
    # use_cond without the carry is refused, never silently re-derived
    with pytest.raises(ValueError, match=r"state\['q_con'\]"):
        kessler_tendencies_sixface_jax(
            {k: v for k, v in state.items() if k != "q_con"}, press, q,
            dt=DT, n=N, ng=NG, km=KM, use_cond=True)


def test_use_cond_omitted_equals_explicit_false(duo_bundle):
    """The keyword default IS use_cond=False, byte for byte.  (Byte
    identity of the default program against main is the cross-revision
    probe recorded in docs/atmosphere/fv3_duo_use_cond.md, not this.)"""
    state, press, q = duo_bundle
    a = apply_kessler_step_sixface_jax(state, press, q, dt=DT, **KW)
    b = apply_kessler_step_sixface_jax(state, press, q, dt=DT,
                                       use_cond=False, **KW)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_use_cond_zero_condensate_reduces_to_the_default(duo_bundle):
    """q_c = q_r = 0: peg is pe and the thickness is the default
    hypsometric one up to log(a/b) vs log a - log b rounding."""
    state, press, q = duo_bundle
    q0 = [q[0], jnp.zeros_like(q[1]), jnp.zeros_like(q[2])]
    a = apply_kessler_step_sixface_jax(state, press, q0, dt=DT, **KW)
    b = apply_kessler_step_sixface_jax(
        _with_q_con(state, np.zeros_like(state["delp"])), press, q0,
        dt=DT, use_cond=True, **KW)
    # physics never updates Atm%q_con (fv_update_phys.F90 has no q_con)
    assert not np.asarray(b[0].pop("q_con")).any()
    moved = np.abs(np.asarray(a[0]["pt"]) - state["pt"]).max()
    assert moved > 0.0, "vacuous: no saturation adjustment"
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        x, y = np.asarray(x), np.asarray(y)
        assert np.abs(x - y).max() <= 1e-11 * max(np.abs(x).max(), 1e-300)


def test_use_cond_column_mass_change_is_the_surface_rain(duo_bundle):
    """Conservation on the USE_COND thickness: the layer mass FV3 removes
    is EXACTLY the rain the core sedimented out of the bottom (no water
    created or lost inside the column; no fixer)."""
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
    from legoesm.atmosphere.physics.microphysics.output import make_zero_hydrometeors
    state, press, q = duo_bundle
    state = _with_q_con(state, 0.5 * _tracer_qd(q))
    out_state, _, out_q = apply_kessler_step_sixface_jax(
        state, press, q, dt=DT, use_cond=True, **KW)
    ci = slice(NG, NG + N)
    ncol = 6 * N * N
    dz_lit, rho_lit = _use_cond_literal_dz_rho(state, press, q)
    peln6 = np.transpose(np.asarray(press["peln"]), (0, 1, 3, 2))
    pe6 = np.transpose(np.asarray(press["pe"])[:, 1:N + 1, :, 1:N + 1],
                       (0, 1, 3, 2))
    delp_c = state["delp"][:, ci, ci]
    T = jnp.asarray(state["pt"][:, ci, ci].reshape(ncol, KM))
    p_full = jnp.asarray((delp_c / (peln6[..., 1:] - peln6[..., :-1]))
                         .reshape(ncol, KM))
    qv, qc, qr = (jnp.maximum(jnp.asarray(q[i])[:, ci, ci].reshape(ncol, KM), 0.0)
                  for i in range(3))
    hydro = make_zero_hydrometeors(ncol, KM, dtype=T.dtype)._replace(q_c=qc, q_r=qr)
    out = kessler_microphysics(
        T=T, q_v=qv, hydrometeors=hydro, p_full=p_full,
        p_half=jnp.asarray(pe6.reshape(ncol, KM + 1)),
        rho=jnp.asarray(rho_lit.reshape(ncol, KM)),
        dz=jnp.asarray(dz_lit.reshape(ncol, KM)), dt=DT, config=KesslerConfig())
    precip = np.asarray(out.precipitation).reshape(6, N, N)
    d_mass = (np.asarray(out_state["delp"])[:, ci, ci] - delp_c).sum(-1) / FV3_GRAV
    assert precip.max() > 0.0, "vacuous: no rain reached the surface"
    assert np.allclose(d_mass, -precip * DT, rtol=1e-9, atol=1e-14)
    # split: the WATER column (delp * (q_v+q_c+q_r)) loses exactly the
    # surface rain and the DRY air column is unchanged -- so the tracers
    # were renormalised to the new layer mass, not just delp moved
    delp1 = np.asarray(out_state["delp"])[:, ci, ci]
    w0 = (delp_c * sum(np.asarray(q[s])[:, ci, ci] for s in range(3))).sum(-1)
    w1 = (delp1 * sum(np.asarray(out_q[s])[:, ci, ci] for s in range(3))).sum(-1)
    assert np.allclose((w1 - w0) / FV3_GRAV, -precip * DT, rtol=1e-9, atol=1e-14)
    dry0 = (delp_c * (1.0 - sum(np.asarray(q[s])[:, ci, ci] for s in range(3)))).sum(-1)
    dry1 = (delp1 * (1.0 - sum(np.asarray(out_q[s])[:, ci, ci] for s in range(3)))).sum(-1)
    assert np.allclose(dry1, dry0, rtol=1e-13, atol=0)
