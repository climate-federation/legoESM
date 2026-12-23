"""ICON Tiedtke-Bechtold port vs the compiled ICON 2026.10 oracle (CLAUDE.md RULE 6).

Fixtures: ``.physics-validator/icon_oracle/tiedtke_bechtold/banked/fixtures``
(job 11790659; oracle, no-flag and --coverage builds bitwise equal, 1868/1868
arrays).  Stage "cuinit": CUININ + CUBASEN (:mod:`..convection._icon_cuinit`).
Stage "thermo": ICON's convection constants (sucst/su_yoethf, arm N; the
legoESM overwrite, arm L), the mo_cufunctions statement functions, SATUR (KFLAG 1)
and CUADJTQ KCALL 1/2/3 -- the last two reuse the repo's
:mod:`legoesm.atmosphere.physics._ifs_thermo` unchanged.  Bitwise needs glibc exp
and no FMA / quotient reassociation, so it runs in a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` (vote D7).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import _ifs_thermo as T

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "tiedtke_bechtold"
FIX = PV / "banked" / "fixtures"
COMPARE = PV / "port" / "compare_port.py"
ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
           JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")


def _run(*extra):
    return subprocess.run([sys.executable, str(COMPARE), str(FIX), *extra], capture_output=True,
                          text=True, env=ENV, timeout=1800)


def test_thermo_bitwise_vs_icon_oracle():
    r = _run("--libm-exp")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT thermo port-vs-oracle stage=thermo libm_exp=True mutant=None: 140/140 bitwise ALL BITWISE" in r.stdout


def test_thermo_mutant_is_caught():
    """Non-vacuity: SATUR with OpenIFS's virtual correction (ZQS instead of Q) must fail."""
    r = _run("--libm-exp", "--mutant", "satur_openifs")
    assert r.returncode == 0 and "(CAUGHT)" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


def test_cuinin_cubasen_bitwise_vs_icon_oracle():
    """SATUR -> CUININ -> CUBASEN chained on the port's own outputs, 4 arms x 3 sets."""
    r = _run("--stage", "cuinit", "--libm-exp")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT cuinit port-vs-oracle stage=cuinit libm_exp=True mutant=None: 300/300 bitwise ALL BITWISE" in r.stdout


def test_cuinit_mutant_is_caught():
    """Non-vacuity: test-parcel mixing RH offset 1.3 -> 1.25 must fail."""
    r = _run("--stage", "cuinit", "--libm-exp", "--mutant", "cubasen_zmix")
    assert r.returncode == 0 and "(CAUGHT)" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


MOUNTAIN_SETS = "L32_MTN03,L32_MTN10"


@pytest.mark.parametrize("stage,count", [("cuinit", 200), ("cumastrn", 272)])
def test_mountain_fixtures_bitwise_vs_icon_oracle(stage, count):
    r = _run("--stage", stage, "--libm-exp", "--sets", MOUNTAIN_SETS)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (f"RESULT {stage} port-vs-oracle stage={stage} libm_exp=True mutant=None: "
            f"{count}/{count} bitwise ALL BITWISE") in r.stdout


def test_mountain_reduction_mutant_is_caught():
    r = _run("--stage", "cuinit", "--libm-exp", "--sets", MOUNTAIN_SETS,
             "--mutant", "cubasen_zredfac")
    assert r.returncode == 0 and "(CAUGHT)" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    assert "cubasen pcape" in r.stdout


# In-situ stages: each routine on the oracle's own CUMASTRN inputs (trace dumps of
# banked/trace, job 11790727; instrumented CUMASTRN outputs 444/444 bitwise).
TRACE_STAGES = [("cuascn", 288, "cuascn_detr"), ("cudescn", 228, "cuddrafn_entr"),
                ("cuflxn", 240, "cuflxn_wetb"), ("cutend", 60, "cutend_rmfsol")]


@pytest.mark.parametrize("stage,n,mutant", TRACE_STAGES)
def test_trace_stage_bitwise_vs_icon_oracle(stage, n, mutant):
    r = _run("--stage", stage, "--libm-exp")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (f"RESULT {stage} port-vs-oracle stage={stage} libm_exp=True mutant=None: "
            f"{n}/{n} bitwise ALL BITWISE") in r.stdout


@pytest.mark.parametrize("stage,n,mutant", TRACE_STAGES)
def test_trace_stage_mutant_is_caught(stage, n, mutant):
    """Non-vacuity: one perturbed fixed number per stage must fail."""
    r = _run("--stage", stage, "--libm-exp", "--mutant", mutant)
    assert r.returncode == 0 and "(CAUGHT)" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


def test_icon_cudescn_cuflxn_nondefault_switch_raises():
    import inspect

    from legoesm.atmosphere.physics.convection import _icon_cudescn as D
    from legoesm.atmosphere.physics.convection import _icon_cuflxn as F

    def nargs(f):
        return sum(q.kind == q.POSITIONAL_OR_KEYWORD for q in inspect.signature(f).parameters.values())
    with pytest.raises(ValueError):
        D.icon_cudlfsn(*[None] * nargs(D.icon_cudlfsn), lcdnc_interp=True)
    for kw in ("lmfdsnow", "lcdnc_interp"):
        with pytest.raises(ValueError):
            F.icon_cuflxn(*[None] * nargs(F.icon_cuflxn), **{kw: True})


def test_icon_cubasen_nondefault_switch_raises():
    """Through the public entry point; every non-default static switch."""
    import inspect

    from legoesm.atmosphere.physics.convection import _icon_cuinit as C
    n = sum(q.kind == q.POSITIONAL_OR_KEYWORD for q in inspect.signature(C.icon_cubasen).parameters.values())
    kw = dict(entrorg=None, fac_entrorg=None, entstpc1=None, entstpc2=None, rdepths=None, texc=None,
              qexc=None, mtnmask=None, ldland=None, ldlake=None)
    for bad in (dict(itype_parcel_ascent=2), dict(lgrayzone_deepconv=True), dict(lvv_shallow_deep=True)):
        with pytest.raises(ValueError):
            C.icon_cubasen(*[None] * n, **kw, **bad)


@pytest.mark.parametrize("arm,bundle", [("N13", T.icon_thermo), ("L13", T.lego_thermo)])
def test_constants_bitwise_vs_icon_oracle(arm, bundle):
    """In-process (no exp involved): the oracle's mo_cuparameters constants after
    sucst/su_yoethf (N) or the legoESM overwrite (L) equal the bundle bit for bit."""
    st = json.loads(str(np.load(FIX / f"{arm}_L32.npz")["state"]))
    th = bundle()
    for k in ("rg", "rd", "rv", "rcpd", "retv", "rlvtt", "rlstt", "rlmlt", "rtt", "r2es", "r3les",
              "r3ies", "r4les", "r4ies", "r5les", "r5ies", "r5alvcp", "r5alscp", "ralvdcp",
              "ralsdcp", "ralfdcp", "rtice", "rticecu", "rtwat_rtice_r", "rtwat_rticecu_r"):
        assert np.float64(st[k]).tobytes() == np.float64(getattr(th, k.upper())).tobytes(), k


def test_icon_satur_uses_specific_humidity():
    """ICON SATUR: qsat = min(0.5, e/p) / (1 - RETV*q), not OpenIFS's / (1 - RETV*qsat)."""
    jax.config.update("jax_enable_x64", True)
    th = T.icon_thermo()
    t, p = jnp.float64(300.0), jnp.float64(9.0e4)
    zqs = T.foeewmcu(th, t) / p
    for q in (0.0, 0.01, 0.02):
        np.testing.assert_allclose(T.icon_satur_qsat(th, t, p, q), zqs / (1.0 - th.RETV * q), rtol=1e-15)
    assert float(T.icon_satur_qsat(th, t, p, 0.0)) != float(T.satur_qsat(th, t, p, kflag=1))
    # the hard 0.5 cap (vote D8) binds where e/p > 0.5
    assert float(T.icon_satur_qsat(th, t, jnp.float64(100.0), 0.0)) == 0.5


def test_icon_satur_gradient():
    jax.config.update("jax_enable_x64", True)
    th = T.icon_thermo()
    from jax.test_util import check_grads
    check_grads(lambda t, q: T.icon_satur_qsat(th, t, 8.0e4, q), (jnp.float64(285.0), jnp.float64(0.008)),
                order=1, modes=("rev",))


# CUMASTRN end to end: icon_cumastrn chains the ported callees (votes G1-G4, H1-H3).
EXTRA = PV / "banked" / "extra"
SETS3 = ("L32", "L137", "STRESS")


def _runf(fix, *extra):
    return subprocess.run([sys.executable, str(COMPARE), str(fix), "--stage", "cumastrn", *extra],
                          capture_output=True, text=True, env=ENV, timeout=3600)


@pytest.mark.parametrize("fix,kind,n", [
    (FIX, "", 408),            # the 12 banked fixture sets
    (EXTRA, "_RND", 408),      # G3a: persistent-field arrays started from random values
    (EXTRA, "_ALONE", 408),    # G3b: every column run alone (KLON = 1)
    (EXTRA, "_FUZZ0", 408), (EXTRA, "_FUZZ1", 408), (EXTRA, "_FUZZ2", 408)])   # H2
def test_cumastrn_bitwise_vs_icon_oracle(fix, kind, n):
    """Every CUMASTRN output the Fortran defines (34 per set; MF_BULK/MF_PERTURB/MF_NUM are
    INTENT(OUT) left undefined at the default), 4 arms x 3 sets, plus the H1 invariants."""
    r = _runf(fix, "--libm-exp", "--sets", ",".join(s + kind for s in SETS3))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (f"RESULT cumastrn port-vs-oracle stage=cumastrn libm_exp=True mutant=None: "
            f"{n}/{n} bitwise ALL BITWISE") in r.stdout
    assert "RESULT invariants: 84/84 hold" in r.stdout


def test_cumastrn_mutant_is_caught():
    """Non-vacuity: the downdraught stability limit 0.98 -> 0.97 (glue, not a callee)."""
    r = _runf(FIX, "--libm-exp", "--mutant", "cumastrn_ddlim")
    assert r.returncode == 0 and "(CAUGHT)" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


def test_cumastrn_xla_transcendentals_known_difference():
    """KNOWN DIFFERENCE (H3): with XLA's own exp/pow (production; the glibc hooks are
    test-only) 240/408 arrays are bitwise, max |port - oracle| / max |oracle| 1.001e-12
    (measured on this machine and XLA build, pin 3fcbf3f9eb: a pinned measurement, so a
    backend change shows up here); the invariants (finite outputs included) still hold."""
    r = _runf(FIX)
    out = r.stdout[-3000:] + r.stderr[-3000:]
    assert ("RESULT cumastrn port-vs-oracle stage=cumastrn libm_exp=False mutant=None: "
            "240/408 bitwise (max rel gap 1.001e-12)") in r.stdout, out
    assert "RESULT invariants: 84/84 hold" in r.stdout, out


def test_cumastrn_invariants_can_fail():
    """Non-vacuity of the H1 invariants: each named invariant flags its own violation."""
    sys.path.insert(0, str(COMPARE.parent))
    import compare_port as cp
    K, kt = 10, 2
    good = dict(ldcum=np.array([True]), kctop=np.array([4]), kcbot=np.array([8]),
                ktype=np.array([1]), pmfu=np.zeros((1, K + 1)), pmfd=np.zeros((1, K + 1)),
                pmflxr=np.zeros((1, K + 2)), pmflxs=np.zeros((1, K + 2)), prain=np.zeros(1),
                pcape=np.zeros(1))
    p, x = {"kcon2": 3}, {"k700": np.array([5]), "k950": np.array([7])}

    def failing(o, xx=x):
        return {n.split(" inv ")[1] for n, ok in cp.invariants("t", K, kt, p, xx, o) if not ok}
    assert failing(good) == set()
    for b, name in ((dict(kctop=np.array([2])), "levels"), (dict(kcbot=np.array([10])), "levels"),
                    (dict(ktype=np.array([0])), "ktype"), (dict(pmfu=-np.ones((1, K + 1))), "pmfu>=0"),
                    (dict(pmfd=np.ones((1, K + 1))), "pmfd<=0"),
                    (dict(prain=-np.ones(1)), "precip fluxes>=0"),
                    (dict(pcape=np.full(1, np.nan)), "finite")):
        assert failing(dict(good, **b)) == {name}, (b, name)
    for k, v in (("k700", 2), ("k950", K + 1)):
        assert failing(good, dict(x, **{k: np.array([v])})) == {"k700/k950 in MSEE range"}


def test_sucumf_bitwise_vs_icon_oracle():
    """Vote U5a: the ported SUCUMF (default path) equals every SUCUMF scalar of the oracle
    state bitwise on all 12 fixture files (4 arms x 3 PMEAN profiles); the end-to-end
    CUMASTRN tests build their parameters from it (U5c)."""
    r = _run("--stage", "sucumf")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert ("RESULT sucumf port-vs-oracle stage=sucumf libm_exp=False mutant=None: "
            "12/12 bitwise ALL BITWISE") in r.stdout


def test_sucumf_mutant_is_caught():
    """U5b non-vacuity: the 20 km resolution threshold moved to 19 km changes the 13 km arms."""
    r = _run("--stage", "sucumf", "--mutant", "sucumf_zres")
    assert r.returncode == 0 and "6/12 arrays differ (CAUGHT)" in r.stdout, r.stdout[-3000:]


def test_sucumf_nondefault_raises():
    """U3: only SUCUMF's default path is ported; U2: unknown tune keys raise."""
    from legoesm.atmosphere.physics.convection import _icon_cumastrn as M
    pm = np.linspace(1.0e3, 1.0e5, 10)
    assert M.icon_sucumf(13.0e3, pm, 9.80665, lshallow_only=False)["kcon2"] >= 2
    for kw in (dict(lshallow_only=True), dict(lmflimiter_off=True), dict(icapdcycl=3),
               dict(itype_parcel_ascent=2), dict(not_a_flag=False), dict(tune={"entrorgx": 1.0})):
        with pytest.raises(ValueError):
            M.icon_sucumf(13.0e3, pm, 9.80665, **kw)
    assert M.icon_sucumf(13.0e3, pm, 9.80665, tune={"entrorg": 1e-3})["entrorg"] == 1e-3


M_DEFAULT = dict(itype_parcel_ascent=1, lstoch_expl=False, lstoch_deep=False, lmsgwam=False)


def test_icon_cumastrn_nondefault_switch_raises():
    from legoesm.atmosphere.physics.convection import _icon_cumastrn as M
    for kw in (dict(icapdcycl=3), dict(lmfit=True), dict(lmfdd=False), dict(rmfsoltq=0.0),
               dict(lmfscv=False), dict(lstoch=True), dict(unknown_switch=True)):
        with pytest.raises(ValueError):
            M.icon_cumastrn(None, 1, 1, 1.0, {}, {}, **kw)
    for p in (dict(itype_parcel_ascent=2), dict(lstoch_expl=True), dict(lstoch_deep=True),
              dict(lmsgwam=True)):
        with pytest.raises(ValueError):       # carried in the parameter dict
            M.icon_cumastrn(None, 1, 1, 1.0, p, {})
        with pytest.raises(ValueError):       # a default keyword does not mask it (vote F3)
            M.icon_cumastrn(None, 1, 1, 1.0, p, {}, **{k: M_DEFAULT[k] for k in p})
    with pytest.raises(ValueError):           # MS-GWaM switched on in the argument dict
        M.icon_cumastrn(None, 1, 1, 1.0, {}, {"lmsgwam": True})
    with pytest.raises(ValueError):           # SPP is on whenever PERTB is present
        M.icon_cumastrn(None, 1, 1, 1.0, {}, {"pertb": None})


# RULE 5, CUMASTRN glue (votes S1-S11, F1-F6, E1-E3) and callees (votes R1-R8): smooth
# switches (hard_switches=False, one IfsSmooth passed to every callee).  The hard limit is
# test_cumastrn_bitwise_vs_icon_oracle (hard_switches=True, 408/408) and the stage tests.
SMOOTH = json.loads((PV / "banked" / "smooth_gaps.json").read_text())


@pytest.fixture(scope="module")
def smooth_run():
    r = _runf(FIX, "--libm-exp", "--smooth", "gaps")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_cumastrn_smooth_gap_per_column(smooth_run):
    """KNOWN DIFFERENCE: per case (arm x set), output and fixture column (vote G8), max over
    levels |smooth - oracle| / max |oracle| over the case, as stored (1e-6 relative,
    1e-12 absolute floor); invariants hold."""
    rows = [ln.split() for ln in smooth_run.splitlines() if ln.startswith("GAP ")]
    got = {" ".join(r[1:-1]): float(r[-1]) for r in rows}
    assert len(got) == len(rows), "duplicate GAP keys"
    assert set(got) == set(SMOOTH["gap"])
    for k, want in SMOOTH["gap"].items():
        assert abs(got[k] - want) <= max(1e-6 * abs(want), 1e-12), (k, got[k], want)
    assert "invariants 84/84 hold" in smooth_run


def test_cumastrn_budgets(smooth_run):
    """Column water closes (<= 1e-10 of max column drying, E1) and the LMFUVDIS heating
    cancels the column KE tendency (E3) in both modes; enthalpy in the frame
    cp dT + Lv dq - Lf (ice + snow) does NOT close (finding, E2): the hard residual and the
    smooth-minus-hard change of it (vote W2) are pinned per case."""
    rows = [ln.split() for ln in smooth_run.splitlines() if ln.startswith("BUDGET ")]
    cases = [" ".join(r[2:4]).rstrip(":") for r in rows]
    assert sorted(cases) == sorted(SMOOTH["enthalpy_hard"]), cases   # one row per case
    for case, r in zip(cases, rows):
        water, ke, dsh = float(r[5]), float(r[7]), float(r[12])
        hwater, hke, henth = float(r[15]), float(r[17]), float(r[19])
        vals = (water, ke, dsh, hwater, hke, henth)
        assert all(np.isfinite(v) for v in vals), r
        assert water <= 1e-10 and hwater <= 1e-10, r
        assert ke <= SMOOTH["ke_tol"] and hke <= SMOOTH["ke_tol"], r
        want = SMOOTH["enthalpy_hard"][case]
        assert abs(henth - want) <= 1e-6 * want, (case, henth, want)
        want = SMOOTH["enthalpy_smooth_minus_hard"][case]
        assert abs(dsh - want) <= max(1e-6 * want, 1e-12), (case, dsh, want)


def test_cumastrn_smooth_gradients():
    """Gradient at the smooth default through the whole scheme (every float output in the
    loss): finite in every case, nonzero in every convecting one (vote R7c; FD vs AD is
    reported, not asserted: the structural switches stay hard)."""
    r = _runf(FIX, "--libm-exp", "--smooth", "grads")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT smooth grads: 12/12 cases finite; 12/12 convecting cases nonzero" in r.stdout


def _cudtdqn_heating(th, sm):
    from legoesm.atmosphere.physics.convection._icon_cuflxn import icon_cudtdqn

    paph = jnp.array([0.0, 50_000.0, 65_000.0, 80_000.0, 100_000.0])
    half_zero = jnp.zeros_like(paph)
    zero = jnp.zeros(4)
    q = jnp.full_like(zero, 0.01)
    # With only a condensate flux through the lowest full level, its
    # heating depends on temperature through FOELHMCU.
    pmful = zero.at[3].set(0.01)

    @jax.jit
    def heating(t):
        temperature = jnp.full_like(zero, th.RTWAT).at[3].set(t)
        return icon_cudtdqn(
            th, 3, 1, 600.0, jnp.int32(2), jnp.int32(2), True, False,
            paph=paph, pgeoh=half_zero, pgeo=zero, pten=temperature,
            ptenh=temperature, pqen=q, pqenh=q, pqsen=q, plglac=zero,
            plude=zero, pmfu=zero, pmfd=zero, pmfus=zero, pmfds=zero,
            pmfuq=zero, pmfdq=zero, pmful=pmful, pdmfup=zero, pdpmel=zero,
            ptent=zero, ptenq=zero, penth=zero, sm=sm,
        )["ptent"][3]

    return heating


def test_cudtdqn_smooth_liquid_fraction_check_grads():
    from jax.test_util import check_grads

    from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth

    with jax.enable_x64(True):
        th = T.lego_thermo()
        heating = _cudtdqn_heating(th, IfsSmooth(False))
        freezing = jnp.asarray(th.RTWAT)
        inside_window = freezing - 0.25 * T._W_TCU
        check_grads(heating, (inside_window,), order=1, eps=1e-5, atol=1e-8, rtol=1e-3)
        assert jax.grad(heating)(inside_window) < 0
        np.testing.assert_allclose(jax.grad(heating)(freezing), 0.0, atol=1e-12, rtol=0)


@pytest.mark.parametrize("offset", [-0.25, 0.25], ids=["cold", "warm"])
def test_cudtdqn_smooth_phase_ramp_forward(monkeypatch, cumastrn_l32_case, offset):
    from legoesm.atmosphere.physics.convection import _icon_cumastrn as M

    cudtdqn = M.icon_cudtdqn
    smoothing = []

    def record_smoothing(*args, sm=None):
        smoothing.append(sm)
        return cudtdqn(*args, sm=sm)

    with jax.enable_x64(True), monkeypatch.context() as patch:
        patch.setattr(M, "icon_cudtdqn", record_smoothing)
        th, K, ktdia, dt, p, x = cumastrn_l32_case
        jax.eval_shape(jax.vmap(lambda col: M.icon_cumastrn(
            th, K, ktdia, dt, p, col, hard_switches=False,
        )), x)
        [sm] = smoothing

    with jax.enable_x64(True):
        th = T.lego_thermo()
        hard = _cudtdqn_heating(th, None)
        smooth = _cudtdqn_heating(th, sm)
        width_K = 0.0187
        t = th.RTT + offset * width_K
        # R5 smooths the clip only on the cold side of RTT.
        if offset > 0:
            np.testing.assert_array_equal(smooth(th.RTT), hard(th.RTT))
            np.testing.assert_array_equal(smooth(t), hard(t))
            return

        below_window = th.RTT - 2 * width_K
        np.testing.assert_array_equal(smooth(below_window), hard(below_window))
        edge_lo, edge_hi = sorted((hard(th.RTT - width_K), hard(th.RTT)))
        actual = smooth(t)
        assert edge_lo <= actual <= edge_hi
        assert actual != hard(t)


def test_cumastrn_smooth_cap_and_sqrt_check_grads():
    """Per-site (vote S10): the smooth sequential cap inside its window and the safe sqrt
    at 0, jax.test_util.check_grads (x64)."""
    from jax.test_util import check_grads

    from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
    from legoesm.atmosphere.physics.convection import _icon_cumastrn as M
    with jax.enable_x64(True):
        sm = IfsSmooth(False)
        on = jnp.asarray(True)
        for s in (0.999, 1.0, 1.004):   # ratio lim/mf = 1: inside the 0.01 window
            check_grads(lambda s, lim, mf: M._seq_cap(sm, on, s, lim, mf),
                        (jnp.float64(s), jnp.float64(2.0), jnp.float64(2.0)), order=2,
                        modes=("fwd", "rev"), eps=1e-6)
        assert float(M._seq_cap(sm, on, jnp.float64(1.0), jnp.float64(1.0), jnp.float64(1.0))) <= 1.0
        g = jax.grad(lambda x: M._sqrt(sm, x))(jnp.float64(0.0))
        assert jnp.isfinite(g)
        check_grads(lambda x: M._sqrt(sm, x), (jnp.float64(0.5),), order=2, eps=1e-6)
        for dt in (jnp.float32, jnp.float64):   # extreme ratio, inactive lane: finite (G3)
            g = jax.grad(lambda s: M._seq_cap(sm, on, s, dt(1e-20), dt(1.0)))(dt(1.0))
            assert jnp.isfinite(g)
            assert M._seq_cap(sm, jnp.asarray(False), dt(0.7), dt(0.1), dt(1.0)) == dt(0.7)
        assert M._seq_cap(sm, on, jnp.float64(0.5), jnp.float64(1.0), jnp.float64(1.0)) == 0.5


# Votes G9/R7c: each smoothed site's primitive at its class width, inside the window.
_SITES = [  # (module, class, form, operands in units of the window w; inside the window)
    ("cumastrn", "MF", "min", (0.5, 0.0)), ("cumastrn", "MF", "max", (0.5, 0.0)),
    ("cumastrn", "MF", "pos", (0.5,)), ("cumastrn", "DH", "max", (0.5, 0.0)),
    ("cumastrn", "CAPE", "min", (0.5, 0.0)), ("cumastrn", "CAPE", "max", (0.5, 0.0)),
    ("cumastrn", "HEAT", "max", (0.5, 0.0)), ("cumastrn", "TIME", "max", (0.5, 0.0)),
    ("cumastrn", "VEL", "min", (0.5, 0.0)), ("cumastrn", "VEL", "max", (0.5, 0.0)),
    ("cumastrn", "RATE", "pos", (0.5,)), ("cumastrn", "DDQF", "lt", (0.0, 0.1)),
    ("cumastrn", "QLIM", "pos", (0.5,)), ("cumastrn", "LUDE", "pos", (0.5,)),
    ("cumastrn", "SATFR", "le", (0.0, 0.1)),
    ("cuinit", "SE", "max", (0.5, 0.0)), ("cuinit", "VAP", "min", (0.5, 0.0)),
    ("cuinit", "VAP", "pos", (0.5,)), ("cuinit", "TEX", "max", (0.5, 0.0)),
    ("cuinit", "COND", "pos", (0.5,)), ("cuinit", "COND", "min", (0.5, 0.0)),
    ("cuinit", "CAPEL", "pos", (0.5,)), ("cuinit", "KE", "pos", (0.5,)),
    ("cuinit", "ONE", "min", (0.5, 0.0)), ("cuinit", "QSMIN", "max", (0.5, 0.0)),
    ("cuascn", "MF", "min", (0.5, 0.0)), ("cuascn", "MF", "max", (0.5, 0.0)),
    ("cuascn", "MF", "pos", (0.5,)), ("cuascn", "MF", "on", (0.5, 0.0)),
    ("cuascn", "COND", "on", (0.5, 0.0)), ("cuascn", "COND", "pos", (0.5,)),
    ("cuascn", "T", "ge", (0.0, 0.1)), ("cuascn", "T", "min", (0.5, 0.0)),
    ("cuascn", "BUO", "lt", (0.0, 0.1)), ("cuascn", "BUO", "gt", (0.1, 0.0)),
    ("cuascn", "PRES", "on", (0.5, 0.0)), ("cuascn", "CAPE", "gt", (0.1, 0.0)),
    ("cuascn", "KE", "max", (0.5, 0.0)), ("cuascn", "VEL", "min", (0.5, 0.0)),
    ("cuascn", "ONE", "min", (0.5, 0.0)), ("cuascn", "OENTR", "min", (0.5, 0.0)),
    ("cuascn", "ENTR", "max", (0.5, 0.0)),
    ("cudescn", "DDEN", "max", (0.5, 0.0)), ("cudescn", "DDEN", "pos", (0.5,)),
    ("cudescn", "DDEN", "on", (0.5, 0.0)), ("cudescn", "DDBUO", "pos", (0.5,)),
    ("cudescn", "KED", "pos", (0.5,)), ("cudescn", "ONE", "min", (0.5, 0.0)),
    ("cuflxn", "QDEF", "pos", (0.5,)), ("cuflxn", "TFRZ", "on", (0.5, 0.0)),
    ("cuflxn", "TFRZ", "lt", (0.0, 0.1)), ("cuflxn", "TFRZ", "pos", (0.5,)),
    ("cuflxn", "PFLX", "pos", (0.5,)), ("cuflxn", "PFLX", "max", (0.5, 0.0)),
    ("cuflxn", "PFLX", "on", (0.5, 0.0))]


def _icon_mod(name):
    import importlib
    return importlib.import_module("legoesm.atmosphere.physics.convection._icon_" + name)


@pytest.mark.parametrize("mod,cls,form,ops", _SITES)
def test_cumastrn_smooth_site_check_grads(mod, cls, form, ops):
    """Finite, nonzero, check_grads-verified derivative through each class's switch."""
    from jax.test_util import check_grads

    from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
    w = getattr(_icon_mod(mod), "_W_" + cls)
    sm = IfsSmooth(False)
    f = getattr(sm, form)
    with jax.enable_x64(True):
        args = tuple(jnp.float64(o * w) for o in ops)
        fn = lambda *a: f(*a, w)  # noqa: E731
        g = jax.grad(fn)(*args)
        assert jnp.isfinite(g) and g != 0.0, (cls, form, g)
        check_grads(fn, args, order=1, modes=("fwd", "rev"), eps=1e-3 * w)


# measured at pin cb6742f78a (glue + callees, vote R7c; the two sqrt sites' pos calls dropped
# when they moved to sqrt_c1, codex review round 1): (IfsSmooth method, "module:class"
# of the width, "|"-joined when several classes share a value; "?" = a width of the reused
# IFS helpers, e.g. foealfcu's phase split or CUADJTQ) -> call sites; ("foealfcu", module,
# smooth) counts each module's foealfcu calls and whether they get the smooth split (G5)
WIRED_CALLS = {
    ('foealfcu', 'cuascn', True): 4,
    ('foealfcu', 'cuflxn', True): 2,
    ('foealfcu', 'cuinit', True): 2,
    ('foealfcu', 'cumastrn', True): 1,
    ('foelhmcu', 'cuflxn', False): 1,
    ('foelhmcu', 'cuflxn', True): 1,
    ('foelhmcu', 'cudescn', False): 1,
    ('ge', 'cuascn:T'): 1,
    ('gt', 'cuascn:BUO'): 1,
    ('gt', 'cuascn:CAPE'): 1,
    ('le', 'cumastrn:SATFR'): 1,
    ('lt', 'cuascn:BUO'): 2,
    ('lt', 'cuflxn:TFRZ'): 2,
    ('lt', 'cumastrn:DDQF'): 1,
    ('max', 'cuascn:ENTR'): 1,
    ('max', 'cuascn:KE'): 3,
    ('max', 'cuascn:MF'): 2,
    ('max', 'cuascn:ONE|cudescn:ONE|cuinit:ONE'): 1,
    ('max', 'cudescn:DDEN'): 2,
    ('max', 'cuflxn:PFLX'): 1,
    ('max', 'cuinit:QSMIN'): 1,
    ('max', 'cuinit:SE'): 2,
    ('max', 'cuinit:TEX'): 2,
    ('max', 'cuinit:VAP'): 1,
    ('max', 'cumastrn:CAPE'): 4,
    ('max', 'cumastrn:DH'): 3,
    ('max', 'cumastrn:HEAT'): 1,
    ('max', 'cumastrn:MF'): 2,
    ('max', 'cumastrn:TIME'): 1,
    ('max', 'cumastrn:VEL'): 2,
    ('min', 'cuascn:ENTR'): 10,
    ('min', 'cuascn:MF'): 3,
    ('min', 'cuascn:OENTR'): 2,
    ('min', 'cuascn:ONE|cudescn:ONE|cuinit:ONE'): 8,
    ('min', 'cuascn:T'): 1,
    ('min', 'cuascn:VEL'): 2,
    ('min', 'cuinit:COND'): 1,
    ('min', 'cuinit:TEX'): 1,
    ('min', 'cuinit:VAP'): 2,
    ('min', 'cumastrn:CAPE'): 2,
    ('min', 'cumastrn:MF'): 5,
    ('min', 'cumastrn:VEL'): 3,
    ('on', '?'): 4,
    ('on', 'cuascn:COND'): 3,
    ('on', 'cuascn:MF'): 1,
    ('on', 'cuascn:PRES'): 1,
    ('on', 'cudescn:DDEN'): 1,
    ('on', 'cuflxn:PFLX'): 3,
    ('on', 'cuflxn:TFRZ'): 1,
    ('pos', '?'): 43,
    ('pos', 'cuascn:COND'): 5,
    ('pos', 'cuascn:MF'): 3,
    ('pos', 'cuascn:ONE|cudescn:ONE|cuinit:ONE'): 1,
    ('pos', 'cudescn:DDBUO'): 1,
    ('pos', 'cudescn:DDEN'): 1,
    ('pos', 'cudescn:KED'): 1,
    ('pos', 'cuflxn:PFLX'): 10,
    ('pos', 'cuflxn:QDEF'): 3,
    ('pos', 'cuflxn:TFRZ'): 1,
    ('pos', 'cuinit:CAPEL'): 1,
    ('pos', 'cuinit:COND'): 1,
    ('pos', 'cuinit:VAP'): 2,
    ('pos', 'cumastrn:LUDE'): 1,
    ('pos', 'cumastrn:MF'): 1,
    ('pos', 'cumastrn:QLIM'): 1,
    ('pos', 'cumastrn:RATE'): 2,
}


@pytest.fixture
def cumastrn_l32_case():
    import importlib.util

    x64 = jax.config.jax_enable_x64
    spec = importlib.util.spec_from_file_location("icon_tb_compare_port", COMPARE)
    cp = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(cp)   # the harness enables x64 globally at import
    finally:
        jax.config.update("jax_enable_x64", x64)
    with jax.enable_x64(True):
        _, th, K, ktdia, dt, p, x, _ = next(
            cp.cumastrn_cases(FIX, PV / "banked" / "trace", ["L32"])
        )
    return th, K, ktdia, dt, p, x


def test_cumastrn_smooth_call_sites_wired(monkeypatch, cumastrn_l32_case):
    """Codex round 4: the per-site tests above exercise the primitives only.  Trace the smooth
    scheme (eval_shape, no compute) and pin the IfsSmooth call counts per class width (glue and
    callees, vote R7c; a width shared by several classes is labelled with all of them) and
    whether each module's foealfcu or foelhmcu gets the smooth phase split (G5/R5):
    replacing a site's call (e.g. the TIME/VEL/HEAT bounds, which have no fixture
    samples in-window) by a hard form changes a count.  A call whose result is discarded is
    not detected: this pins call counts, not data flow."""
    import collections

    from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
    from legoesm.atmosphere.physics.convection import _icon_cumastrn as M
    mods = {n: _icon_mod(n) for n in ("cumastrn", "cuinit", "cuascn", "cudescn", "cuflxn")}
    lab = collections.defaultdict(set)
    for mn, mod in mods.items():
        for n in dir(mod):
            if n.startswith("_W_") and n != "_W_REL":
                lab[float(getattr(mod, n))].add(f"{mn}:{n[3:]}")
    cls = {v: "|".join(sorted(k)) for v, k in lab.items()}
    calls = collections.Counter()

    class Rec(IfsSmooth):
        pass
    for nm in ("min", "max", "pos", "lt", "le", "gt", "ge", "on"):
        def f(self, *a, _n=nm, **kw):
            w = a[2] if _n == "on" else a[-1]
            calls[(_n, cls.get(float(w), "?"))] += 1
            return getattr(IfsSmooth, _n)(self, *a, **kw)
        setattr(Rec, nm, f)
    monkeypatch.setattr(M, "IfsSmooth", Rec)
    for mn, mod in mods.items():
        for name in ("foealfcu", "foelhmcu"):
            if hasattr(mod, name):
                def phase(th, t, sm=None, _f=getattr(mod, name), _m=mn, _name=name):
                    calls[(_name, _m, sm is not None and not sm.hard)] += 1
                    return _f(th, t, sm)
                monkeypatch.setattr(mod, name, phase)
    with jax.enable_x64(True):
        th, K, ktdia, dt, p, x = cumastrn_l32_case
        jax.eval_shape(jax.vmap(lambda xx: M.icon_cumastrn(th, K, ktdia, dt, p, xx, hard_switches=False)), x)
    want = WIRED_CALLS
    assert dict(calls) == want, dict(calls)
