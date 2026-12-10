"""Certification of the JAX 3-D acoustic driver (module 4 of 6).

Authority: ``legoesm.core.fv3_native_acoustic_3d`` is the SPECIFICATION
(hop B of ``docs/atmosphere/fv3_duo_jax_lane_strategy.md``).

This module introduces no numerics at all -- every arithmetic operation
happens inside the three phase modules, each of which has its own gate
file.  What it contributes is WHICH phase runs at which sub-step, and
that is what the gates below interrogate:

* **THE THREE SUB-STEPS ARE THREE DIFFERENT PROGRAMS.**  ``it == 1``
  refreshes the SCALARS as well as the winds and, on the NH arm, seeds
  ``gz`` from ``zs`` and rebuilds it from ``delz``; ``it == n_split``
  takes the ``pk`` snapshot the vertical remap reads and calls
  ``pe_halo``; the middle ones are identical to each other.  A
  ``lax.scan`` body must be ONE program, so the loop is peel / scan /
  peel -- and the gates check the composition at ``n_split`` = 1, 2, 3
  and 4, which is the smallest set covering "no middle", "no scan" and
  "a scan of two".

* **THE gz <-> zh CADENCE** (the module's stated trap): the first
  sub-step exchanges ``gz`` and SAVES ``zh = gz``; every later one
  RESTORES ``gz = zh``.  Backwards, the run stays finite and plausible.

* **THE FUNCTIONAL CARRY.**  The spec mutates ``state``, the NH carry
  and the flux capacitors in place across sub-steps; this lane threads
  them through the scan carry and returns them.  A key that the spec
  writes and this lane drops is a silent divergence, so the returned
  set is asserted against a manifest rather than eyeballed.

TOLERANCE POLICY.  Everything here composes limiter-heavy kernels, so
per strategy section 4 every numeric bound is MEASURED (job 9425294,
the LEGOESM_FV3_TOL_MEASURE sweep) and set to measured x 10 with its
class label kept.  The worst figure in the file is the composed-loop
u parity at 7.075e-13 (n_split=3).
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from legoesm.core import fv3_acoustic_3d as jac  # noqa: E402
from legoesm.core import fv3_native_acoustic_3d as npac  # noqa: E402
from legoesm.core.fv3_cgrid_phase_3d import (  # noqa: E402
    state_3d_to_jax,
)
from legoesm.core.fv3_duo_stepper import (  # noqa: E402
    build_jax_duo_stepper_context,
)
from legoesm.core.fv3_native_duo_stepper import (  # noqa: E402
    build_six_face_duo_context,
)
from legoesm.core.fv3_native_state_3d import (  # noqa: E402
    STATE_FIELDS,
    build_state_3d,
)

from tests.grids.fv3_gate_helpers import (  # noqa: E402
    assert_real,
    cmp_fields,
    counted,
    deepcopy_faces,
)

# Same geometry as every other 3-D gate file, so the four are comparable.
N, NG, KM = 12, 3, 3
MA = N + 2 * NG
DT_ATMOS = 60.0
PTOP, AKAP, CP_AIR = 100.0, 2.0 / 7.0, 1004.6


@pytest.fixture(scope="module")
def ctx():
    return build_six_face_duo_context(N, NG, use_ext_bundle=True,
                                      oracle_conventions=True)


@pytest.fixture(scope="module")
def jctx(ctx):
    return build_jax_duo_stepper_context(ctx)


def _seeded(km, seed=5):
    """A physical column, distinct per face AND per level."""
    rng = np.random.default_rng(seed)
    st = build_state_3d(N, NG, km, hydrostatic=True)
    for t, face in enumerate(st):
        for k in range(km):
            face["delp"][:, :, k] = 1.0e4 * (1.0 + 0.05 * t + 0.02 * k) \
                + 50.0 * rng.standard_normal((MA, MA))
            face["pt"][:, :, k] = 280.0 + 2.0 * t + 3.0 * k \
                + 0.5 * rng.standard_normal((MA, MA))
            face["u"][:, :, k] = 5.0 + 0.3 * t + 0.1 * k \
                + rng.standard_normal((MA, MA + 1))
            face["v"][:, :, k] = -4.0 + 0.2 * t - 0.1 * k \
                + rng.standard_normal((MA + 1, MA))
    return st


@pytest.fixture(scope="module")
def state_np():
    return _seeded(KM)


@pytest.fixture(scope="module")
def jstate(state_np):
    return state_3d_to_jax(state_np)


def _np_loop(ctx, state_np, n_split):
    """The spec's loop, on a COPY -- it mutates its state in place."""
    st = deepcopy_faces(state_np)
    npac.acoustic_loop_3d(ctx, st, DT_ATMOS, KM, n_split=n_split,
                          ptop=PTOP, akap=AKAP, cp_air=CP_AIR)
    return st


@pytest.mark.parametrize("n_split", [1, 2, 3, 4])
def test_loop_parity_across_the_peel_scan_peel_structure(
        ctx, jctx, state_np, jstate, n_split):
    """The smallest set of trip counts that covers the structure.

    ``n_split = 1`` is the peel alone (and IS the remap step);
    ``2`` is two peels and no scan; ``3`` scans one middle sub-step;
    ``4`` scans two.  A composition that works at one of these and not
    the others is exactly what a single-value test would miss.
    """
    ref = _np_loop(ctx, state_np, n_split)
    got = jac.acoustic_loop_3d(jctx, jstate, DT_ATMOS, KM,
                               n_split=n_split, ptop=PTOP, akap=AKAP,
                               cp_air=CP_AIR)
    state = got["state"] if isinstance(got, dict) else got
    # `w` is IDENTICALLY ZERO on the hydrostatic arm -- the anti-vacuity
    # guard in assert_real caught the first version comparing it (job
    # 9417521), which is the guard working: a relative comparison of
    # zero against zero passes at any tolerance and certifies nothing.
    # It gets a CONTRACT assertion instead, below.
    compared = [nm for nm in STATE_FIELDS if nm in state and nm != "w"]
    assert {"delp", "pt", "u", "v"} <= set(compared), compared
    for nm in compared:
        want = np.stack([np.asarray(ref[t][nm]) for t in range(6)])
        assert_real(want, f"numpy loop {nm} (n_split={n_split})")
        # MEASURED (job 9425294 sweep): worst u (n_split=3) 7.075e-13 (composed sub-steps); bound = measured x 10 =
        # 7.1e-12.
        cmp_fields(state[nm], want, f"loop {nm} n_split={n_split}", 7.1e-12)
    if "w" in state:
        # The contract, asserted rather than compared: nothing on the
        # hydrostatic arm writes w, in EITHER lane.
        for lane, arr in (("jax", np.asarray(state["w"])),
                          ("numpy", np.stack([np.asarray(ref[t]["w"])
                                              for t in range(6)]))):
            assert not arr.any(), (
                f"{lane}: w is non-zero on the hydrostatic arm, where "
                f"nothing writes it")


def test_loop_does_not_mutate_its_input_state(jctx, jstate):
    """The spec mutates ``state`` in place across sub-steps; this lane
    threads it through the carry and returns it."""
    before = {k: np.array(v) for k, v in jstate.items()}
    jac.acoustic_loop_3d(jctx, jstate, DT_ATMOS, KM, n_split=2,
                         ptop=PTOP, akap=AKAP, cp_air=CP_AIR)
    for k, v in before.items():
        assert np.array_equal(v, np.asarray(jstate[k]), equal_nan=True), (
            f"acoustic_loop_3d mutated its input state[{k!r}]")


def test_a_second_substep_is_not_a_repeat_of_the_first(jctx, jstate):
    """``first_substep`` must CHANGE the program.

    It refreshes the scalar halos as well as the winds, so a lane that
    ignored the flag would give the same answer for both -- and the
    difference would only show up much later, as a stale-halo drift.
    """
    a = jac.acoustic_substep_3d(jctx, jstate, DT_ATMOS, KM,
                                first_substep=True, ptop=PTOP,
                                akap=AKAP, cp_air=CP_AIR)
    b = jac.acoustic_substep_3d(jctx, jstate, DT_ATMOS, KM,
                                first_substep=False, ptop=PTOP,
                                akap=AKAP, cp_air=CP_AIR)
    sa, sb = a["state"], b["state"]
    moved = [nm for nm in STATE_FIELDS
             if nm in sa and not np.array_equal(
                 np.asarray(sa[nm]), np.asarray(sb[nm]), equal_nan=True)]
    assert moved, (
        "first_substep=True and False gave a BITWISE identical state, so "
        "the flag selects nothing -- the entry exchange must refresh the "
        "scalars only on the first sub-step")


def test_n_split_must_be_at_least_one(jctx, jstate):
    with pytest.raises(ValueError, match="n_split"):
        jac.acoustic_loop_3d(jctx, jstate, DT_ATMOS, KM, n_split=0,
                             ptop=PTOP, akap=AKAP, cp_air=CP_AIR)


def test_km_must_be_a_python_int(jctx, jstate):
    with pytest.raises(TypeError, match="km must be a Python int"):
        jac.acoustic_substep_3d(jctx, jstate, DT_ATMOS, float(KM),
                                first_substep=True, ptop=PTOP,
                                akap=AKAP, cp_air=CP_AIR)


def test_nh_arm_refuses_a_missing_carry(jctx, jstate):
    """``hydrostatic=False`` without the NH carry and dp0 must RAISE,
    not run a hydrostatic step under an NH name."""
    with pytest.raises((ValueError, TypeError, KeyError)):
        jac.acoustic_substep_3d(jctx, jstate, DT_ATMOS, KM,
                                first_substep=True, ptop=PTOP,
                                akap=AKAP, cp_air=CP_AIR,
                                hydrostatic=False)


def test_loop_jit_equals_eager_and_dt_stays_dynamic(jctx, jstate):
    """``dt_atmos`` is DYNAMIC (convention C3): a new outer time step
    must not recompile the loop."""
    eager = jac.acoustic_loop_3d(jctx, jstate, DT_ATMOS, KM, n_split=2,
                                 ptop=PTOP, akap=AKAP, cp_air=CP_AIR)
    box, wrapped = counted(jac.acoustic_loop_3d)
    monkey = jac.acoustic_loop_3d
    try:
        jac.acoustic_loop_3d = wrapped
        fast = jac.make_acoustic_loop_3d_jit(
            jctx, KM, n_split=2, ptop=PTOP, akap=AKAP, cp_air=CP_AIR)
        got = fast(jstate, DT_ATMOS)
        got2 = fast(jstate, 0.5 * DT_ATMOS)
    finally:
        jac.acoustic_loop_3d = monkey
    assert box["n"] == 1, (
        f"{box['n']} traces: dt_atmos must be dynamic, or every new "
        f"outer step recompiles the whole acoustic loop")
    assert got2 is not None
    ge = eager["state"] if isinstance(eager, dict) else eager
    gg = got["state"] if isinstance(got, dict) else got
    for nm in ("u", "v"):
        # MEASURED (job 9425294 sweep): worst u 5.718e-13 (FMA over sub-steps); bound = measured x 10 =
        # 5.8e-12.
        cmp_fields(gg[nm], ge[nm], f"loop jit-vs-eager {nm}", 5.8e-12)


# =====================================================================
# ONE SUB-STEP, which is the bisect between "the sub-step is wrong" and
# "the loop plumbing is wrong".  Added when the loop parity showed u
# off by 2.106e-02 on 1512 of 6156 cells while delp and pt matched
# (job 9417532) -- a discrepancy that could sit on either side.
# =====================================================================

@pytest.mark.parametrize("first_substep", [True, False])
def test_substep_parity(ctx, jctx, state_np, jstate, first_substep):
    """One ``it`` of the loop, both lanes, from the same state.

    ``remap_step`` is tied to ``first_substep`` here only to keep the
    two cases distinct; the loop gate covers the combinations.
    """
    st = deepcopy_faces(state_np)
    npac.acoustic_substep_3d(ctx, st, DT_ATMOS, KM,
                             first_substep=first_substep, ptop=PTOP,
                             akap=AKAP, cp_air=CP_AIR,
                             remap_step=first_substep)
    got = jac.acoustic_substep_3d(jctx, jstate, DT_ATMOS, KM,
                                  first_substep=first_substep,
                                  ptop=PTOP, akap=AKAP, cp_air=CP_AIR,
                                  remap_step=first_substep)
    state = got["state"]
    for nm in ("delp", "pt", "u", "v"):
        want = np.stack([np.asarray(st[t][nm]) for t in range(6)])
        assert_real(want, f"numpy substep {nm}")
        # MEASURED (job 9425294 sweep): worst u (first=True) 7.092e-14; bound = measured x 10 =
        # 7.1e-13.
        cmp_fields(state[nm], want, f"substep {nm} first={first_substep}",
                   7.1e-13)


def test_entry_exchange_parity(ctx, jctx, state_np, jstate):
    """The entry halo exchange alone, both lanes.

    The next bisect after the sub-step: ``u`` is off by 2.106e-02 inside
    ONE sub-step (job 9417545) while ``delp`` and ``pt`` match, and the
    entry exchange is the first thing that touches ``u``.  If this
    passes, the wind difference is made downstream; if it fails, it is
    made here, and the halo is where a 2 % wind error with a panel-edge
    footprint would come from.
    """
    st = deepcopy_faces(state_np)
    npac.exchange_state_halos_3d(ctx, st, KM, scalars=True, winds=True)
    got = jac.exchange_state_halos_3d(jctx, jstate, KM, scalars=True,
                                      winds=True)
    for nm in ("delp", "pt", "u", "v"):
        want = np.stack([np.asarray(st[t][nm]) for t in range(6)])
        assert_real(want, f"numpy entry-exchange {nm}")
        # MEASURED (job 9425294 sweep): exactly 0.0 (bitwise), every field; bound =
        # 1e-15 eps guard (measured exactly 0.0).
        cmp_fields(got[nm], want, f"entry exchange {nm}", 1e-15)


def test_substep_stage_bisect(ctx, jctx, state_np, jstate):
    """Which STAGE of the sub-step first disagrees.

    The sub-step gate says the wind error is made inside one sub-step
    and the entry-exchange gate says it is not made there, so the
    remaining candidates are the four phases the sub-step composes.
    Each is separately parity-gated on its OWN fixture, which means the
    defect is in what this module hands one of them -- and that is a
    statement about a specific stage boundary, so the bisect walks them
    in order and reports the FIRST one that moves.

    Ordered exactly as the sub-step runs them; the first failure names
    the stage and everything after it is consequence, so this test
    deliberately does not continue past it.
    """
    import legoesm.core.fv3_native_cgrid_phase_3d as npcg
    import legoesm.core.fv3_native_dsw_phase_3d as npdsw
    import legoesm.core.fv3_native_dsw_tail_3d as nptail
    from legoesm.core.fv3_cgrid_phase_3d import (
        cgrid_pressure_phase_3d,
        csw_phase_3d,
    )
    from legoesm.core.fv3_dsw_phase_3d import dsw_transport_phase_3d
    from legoesm.core.fv3_dsw_tail_3d import dsw_tail_phase_3d

    dt, dt2 = DT_ATMOS, 0.5 * DT_ATMOS

    # both lanes from the SAME exchanged state
    st = deepcopy_faces(state_np)
    npac.exchange_state_halos_3d(ctx, st, KM, scalars=True, winds=True)
    jst = jac.exchange_state_halos_3d(jctx, jstate, KM, scalars=True,
                                      winds=True)

    n_csw = npcg.csw_phase_3d(ctx, deepcopy_faces(st), dt2=dt2, km=KM,
                              nord=2, duogrid=True)
    j_csw = csw_phase_3d(jctx, jst, dt2, KM, nord=2)
    for nm in ("uc", "vc", "divg_d"):
        want = np.stack([np.asarray(n_csw[t][nm]) for t in range(6)])
        # MEASURED (job 9425294 sweep): exactly 0.0 (bitwise), every field; bound =
        # 1e-15 eps guard (measured exactly 0.0).
        cmp_fields(j_csw[nm], want, f"stage c_sw {nm}", 1e-15)

    # The NumPy pressure phase's RETURN is not used: what this stage
    # contributes to the winds is its in-place mutation of n_csw's
    # uc/vc, which is the reference compared below.
    npcg.cgrid_pressure_phase_3d(ctx, n_csw, KM, dt2=dt2, ptop=PTOP,
                                 akap=AKAP, cp_air=CP_AIR)
    j_press = cgrid_pressure_phase_3d(jctx, j_csw, KM, dt2=dt2,
                                      ptop=PTOP, akap=AKAP,
                                      cp_air=CP_AIR)
    for nm in ("uc", "vc"):
        want = np.stack([np.asarray(n_csw[t][nm]) for t in range(6)])
        # p_grad_c mutates uc/vc in the NumPy lane, so the reference is
        # the MUTATED n_csw, not the returned bundle.
        cmp_fields(j_press[nm], want, f"stage p_grad_c {nm}", 1e-12)

    j_csw = {**j_csw, "uc": j_press["uc"], "vc": j_press["vc"]}
    # the SAME n_csw object, as the spec does (see the NumPy-chain gate)
    n_dsw = npdsw.dsw_transport_phase_3d(ctx, deepcopy_faces(st), n_csw,
                                         dt=dt, km=KM)
    j_dsw = dsw_transport_phase_3d(jctx, jst, j_csw, dt, KM)
    # S07: the transport phase EXCHANGES uc/vc/divg_d and returns them;
    # the tail reads the exchanged ones (job 9417625).
    j_csw = {**j_csw, "uc": j_dsw["uc"], "vc": j_dsw["vc"],
             "divg_d": j_dsw["divg_d"]}
    # `delp`/`pt` are the d_sw2 UPDATE and sit at the top level of the
    # spec's per-face dict; `ut`/`vt` live inside its "levels" list (the
    # per-level d_sw1 outputs), so they are stacked from there rather
    # than looked up at the top, which is what raised KeyError on the
    # first run of this bisect.
    for nm in ("delp", "pt"):
        want = np.stack([np.asarray(n_dsw[t][nm]) for t in range(6)])
        cmp_fields(j_dsw[nm], want, f"stage d_sw1/2 {nm}", 1e-12)
    for nm in ("ut", "vt"):
        want = np.stack([
            np.stack([np.asarray(lvl[nm]) for lvl in n_dsw[t]["levels"]],
                     axis=2) for t in range(6)])
        cmp_fields(j_dsw[nm], want, f"stage d_sw1 {nm}", 1e-12)

    n_tail = nptail.dsw_tail_phase_3d(ctx, deepcopy_faces(st), n_csw,
                                      deepcopy_faces(n_dsw), dt=dt,
                                      km=KM)
    j_tail = dsw_tail_phase_3d(jctx, jst, j_csw, j_dsw, dt, KM)
    for nm in ("u", "v"):
        want = np.stack([np.asarray(n_tail[t][nm]) for t in range(6)])
        cmp_fields(j_tail[nm], want, f"stage d_sw3-6 {nm}", 1e-12)

    # --- the two stages the first version of this bisect stopped short
    # of, and therefore the only remaining candidates: the post-d_sw
    # delp/pt exchange (dyn_core.F90:1336-1337) and the D-grid pressure
    # chain (:1401 geopk, :1531 one_grad_p).  The stages above all
    # PASSED (job 9417559), so the wind error is made in one of these.
    import legoesm.grids.fv3_native_gridstruct as npgs  # noqa: F401
    from legoesm.core.fv3_dsw_tail_3d import dgrid_pressure_phase_3d

    for _nm in ("delp", "pt"):
        for k in range(KM):
            f6 = [n_dsw[t][_nm][:, :, k] for t in range(6)]
            npac._pad_scalars_6(f6, ctx, N, NG,
                                npgs.exchange_agrid_scalar_halos)
    j_dsw = {**j_dsw, "delp": jac._exchange_scalar_stack(
        j_dsw["delp"], jctx.tab, KM),
        "pt": jac._exchange_scalar_stack(j_dsw["pt"], jctx.tab, KM)}
    for nm in ("delp", "pt"):
        want = np.stack([np.asarray(n_dsw[t][nm]) for t in range(6)])
        cmp_fields(j_dsw[nm], want, f"stage post-d_sw exchange {nm}",
                   1e-12)

    # one_grad_p MUTATES the tail winds IN PLACE, so the copy handed to
    # it is the object that ends up holding the updated u/v -- keep it.
    # The first version passed `deepcopy_faces(n_tail)` inline and then
    # compared against `n_tail`, i.e. against the PRE-one_grad_p winds,
    # and duly reported rel = 1.000e+00 (job 9417607).  A comparison
    # against the wrong side of a mutation looks exactly like a defect.
    n_tail_prs = deepcopy_faces(n_tail)
    n_prs = nptail.dgrid_pressure_phase_3d(ctx, deepcopy_faces(n_dsw),
                                           n_tail_prs, KM,
                                           dt=dt, ptop=PTOP, akap=AKAP,
                                           cp_air=CP_AIR)
    j_prs = dgrid_pressure_phase_3d(jctx, j_dsw, j_tail, KM, dt=dt,
                                    ptop=PTOP, akap=AKAP, cp_air=CP_AIR)
    for nm in ("pk", "gz"):
        want = np.stack([np.asarray(n_prs[t][nm]) for t in range(6)])
        cmp_fields(j_prs[nm], want, f"stage D geopk {nm}", 1e-12)
    for nm in ("u", "v"):
        want = np.stack([np.asarray(n_tail_prs[t][nm]) for t in range(6)])
        cmp_fields(j_prs[nm], want, f"stage one_grad_p {nm}", 1e-12)


def test_substep_equals_its_own_stage_chain(ctx, jctx, state_np, jstate):
    """JAX vs JAX: the sub-step against the SAME phases composed by hand.

    Every stage matches the NumPy lane (job 9417609) and the sub-step
    does not (2.106e-02 on u at remap_step=True, 1.931e-02 at False --
    so remap_step is not the variable either).  Two possibilities remain
    and this separates them without the NumPy lane in the picture: if
    the hand-composed chain reproduces the sub-step, my bisect and the
    sub-step differ in an ARGUMENT and the bisect is the thing that is
    wrong; if it does not, the sub-step's own plumbing differs from the
    calls it claims to make.
    """
    from legoesm.core.fv3_cgrid_phase_3d import (
        cgrid_pressure_phase_3d,
        csw_phase_3d,
    )
    from legoesm.core.fv3_dsw_phase_3d import dsw_transport_phase_3d
    from legoesm.core.fv3_dsw_tail_3d import (
        dgrid_pressure_phase_3d,
        dsw_tail_phase_3d,
    )

    dt, dt2 = DT_ATMOS, 0.5 * DT_ATMOS
    jst = jac.exchange_state_halos_3d(jctx, jstate, KM, scalars=True,
                                      winds=True)
    csw = csw_phase_3d(jctx, jst, dt2, KM, nord=2)
    prs_c = cgrid_pressure_phase_3d(jctx, csw, KM, dt2=dt2, ptop=PTOP,
                                    akap=AKAP, cp_air=CP_AIR)
    csw = {**csw, "uc": prs_c["uc"], "vc": prs_c["vc"]}
    dsw = dsw_transport_phase_3d(jctx, jst, csw, dt, KM)
    csw = {**csw, "uc": dsw["uc"], "vc": dsw["vc"],
           "divg_d": dsw["divg_d"]}
    tail = dsw_tail_phase_3d(jctx, jst, csw, dsw, dt, KM)
    dsw = {**dsw,
           "delp": jac._exchange_scalar_stack(dsw["delp"], jctx.tab, KM),
           "pt": jac._exchange_scalar_stack(dsw["pt"], jctx.tab, KM)}
    prs = dgrid_pressure_phase_3d(jctx, dsw, tail, KM, dt=dt, ptop=PTOP,
                                  akap=AKAP, cp_air=CP_AIR)

    got = jac.acoustic_substep_3d(jctx, jstate, dt, KM,
                                  first_substep=True, ptop=PTOP,
                                  akap=AKAP, cp_air=CP_AIR)["state"]
    hand = {"delp": dsw["delp"], "pt": dsw["pt"],
            "u": prs["u"], "v": prs["v"]}
    for nm, want in hand.items():
        assert_real(want, f"hand-composed {nm}")
        # BITWISE: the same functions on the same values in the same
        # order must give the same bits.  Any difference is a difference
        # in what the sub-step actually calls.
        assert np.array_equal(np.asarray(got[nm]), np.asarray(want),
                              equal_nan=True), (
            f"the sub-step's {nm} differs from the hand-composed chain "
            f"-- max|diff| "
            f"{float(np.nanmax(np.abs(np.asarray(got[nm]) - np.asarray(want)))):.3e}")


def test_numpy_substep_equals_its_own_stage_chain(ctx, state_np):
    """NumPy vs NumPy: the SPEC's sub-step against the same NumPy phases
    composed by hand, in the order its source lists them.

    This is the last piece of the triangle, and it is where the
    contradiction has to resolve.  Measured so far: every stage matches
    across lanes (job 9417609), and the JAX sub-step is BITWISE its own
    hand-composed chain (job 9417615) -- yet the JAX sub-step disagrees
    with the SPEC's sub-step on u.  Those three cannot all hold unless
    the spec's sub-step does something the hand-composed chain does not.

    If this fails, my model of the sub-step is what is incomplete and
    the JAX module may be right; if it passes, the two lanes' sub-steps
    differ for a reason neither chain exposes.
    """
    import legoesm.core.fv3_native_cgrid_phase_3d as npcg
    import legoesm.core.fv3_native_dsw_phase_3d as npdsw
    import legoesm.core.fv3_native_dsw_tail_3d as nptail
    import legoesm.grids.fv3_native_gridstruct as npgs

    dt, dt2 = DT_ATMOS, 0.5 * DT_ATMOS

    st = deepcopy_faces(state_np)
    npac.exchange_state_halos_3d(ctx, st, KM, scalars=True, winds=True)
    csw = npcg.csw_phase_3d(ctx, deepcopy_faces(st), dt2=dt2, km=KM,
                            nord=2)
    npcg.cgrid_pressure_phase_3d(ctx, csw, KM, dt2=dt2, ptop=PTOP,
                                 akap=AKAP, cp_air=CP_AIR)
    # The SAME csw object, as the spec does: the transport phase mutates
    # its uc/vc/divg_d with the post-p_grad_c exchanges, and the tail
    # reads the mutated ones.  Handing each phase a fresh copy is what
    # made this chain disagree with the spec's sub-step by 2.106e-02.
    dsw = npdsw.dsw_transport_phase_3d(ctx, deepcopy_faces(st), csw,
                                       dt=dt, km=KM)
    tail = nptail.dsw_tail_phase_3d(ctx, deepcopy_faces(st), csw,
                                    deepcopy_faces(dsw), dt=dt, km=KM)
    for _nm in ("delp", "pt"):
        for k in range(KM):
            f6 = [dsw[t][_nm][:, :, k] for t in range(6)]
            npac._pad_scalars_6(f6, ctx, N, NG,
                                npgs.exchange_agrid_scalar_halos)
    nptail.dgrid_pressure_phase_3d(ctx, dsw, tail, KM, dt=dt, ptop=PTOP,
                                   akap=AKAP, cp_air=CP_AIR)

    ref = deepcopy_faces(state_np)
    npac.acoustic_substep_3d(ctx, ref, dt, KM, first_substep=True,
                             ptop=PTOP, akap=AKAP, cp_air=CP_AIR)

    for nm, src in (("delp", dsw), ("pt", dsw), ("u", tail), ("v", tail)):
        want = np.stack([np.asarray(ref[t][nm]) for t in range(6)])
        got = np.stack([np.asarray(src[t][nm]) for t in range(6)])
        assert_real(want, f"spec substep {nm}")
        cmp_fields(got, want, f"numpy chain vs spec substep {nm}", 1e-12)


# ---------------------------------------------------------------------
# FV3 d_con: dyn_core's dissipative-heating closure (dyn_core.F90:
# 1754-1777) -- del2_cubed smoothing then pt += heat/(cp*delp*pkz)
# ---------------------------------------------------------------------

def _heat_fixture(jctx, km, seed=9):
    rng = np.random.default_rng(seed)
    heat = jnp.asarray(rng.normal(0.0, 50.0, (6, N, N, km)))
    pkz = jnp.asarray(2.0 + 0.1 * rng.random((6, N, N, km)))
    st = state_3d_to_jax(_seeded(km))
    return heat, pkz, st


def test_dissipative_heating_adds_exactly_the_heat_to_enthalpy(jctx):
    """Budget: sum_area cp*delp*dT == sum_area heat, T = pt*pkz, up to
    del2_cubed's seam residual: the duo halo is INTERPOLATED, so the two
    faces of a seam see different fluxes and FV3's smoothing is not
    exactly conservative on the duo grid (a known reference property,
    kept).  MEASURED 2026-12-01 on this grid-scale-noise heat field:
    5.67e-4 of sum|heat|; bound 1e-3."""
    from legoesm.core.fv3_duo_stepper import SWConfig
    heat, pkz, st = _heat_fixture(jctx, KM)
    cfg = SWConfig(damp_v=0.2, nord=1, d_con=1.0)
    out = jac.apply_dissipative_heating_3d(jctx, st, heat, pkz, KM,
                                           cfg=cfg, cp_air=CP_AIR,
                                           bdt=DT_ATMOS)
    w = slice(NG, NG + N)
    area = np.stack([np.asarray(jctx.gs6[t]["area"])[w, w] for t in range(6)])
    dT = (np.asarray(out["pt"]) - np.asarray(st["pt"]))[:, w, w, :] \
        * np.asarray(pkz)
    got = np.sum(area[..., None] * CP_AIR
                 * np.asarray(st["delp"])[:, w, w, :] * dT)
    want = np.sum(area[..., None] * np.asarray(heat))
    scale = np.sum(area[..., None] * np.abs(np.asarray(heat)))
    assert abs(got - want) <= 1e-3 * scale, (got, want, scale)
    # pt changes only inside the compute window
    np.testing.assert_array_equal(np.asarray(out["pt"])[:, :NG],
                                  np.asarray(st["pt"])[:, :NG])


def test_del2_cubed_3d_constant_field_is_a_fixed_point(jctx):
    """A spatially constant field has zero flux everywhere (the duo
    exchange reproduces a constant), so del2_cubed leaves it unchanged."""
    q = jnp.full((6, MA, MA, KM), 3.5)
    out = jac.del2_cubed_3d(jctx, q, KM, cd=0.2 * float(jctx.flags6[0].da_min),
                            nmax=2)
    np.testing.assert_allclose(np.asarray(out)[:, NG:NG + N, NG:NG + N],
                               3.5, rtol=1e-13)


def test_dissipative_heating_gradient_is_live_at_zero_heat(jctx):
    """The k >= 3 delt_max limiter is the identity near zero, so
    d(pt)/d(heat) must not vanish there on any level (a sign()*min()
    form zeroes it)."""
    from legoesm.core.fv3_duo_stepper import SWConfig
    _, pkz, st = _heat_fixture(jctx, KM)
    cfg = SWConfig(damp_v=0.2, nord=1, d_con=1.0)

    def f(h):
        out = jac.apply_dissipative_heating_3d(jctx, st, h, pkz, KM, cfg=cfg,
                                               cp_air=CP_AIR, bdt=DT_ATMOS)
        return jnp.sum(out["pt"], axis=(0, 1, 2))[KM - 1]
    g = jax.grad(f)(jnp.zeros((6, N, N, KM)))
    assert float(jnp.sum(jnp.abs(g[..., KM - 1]))) > 0.0


def test_del2_cubed_3d_stencil_interior_and_across_a_seam(jctx):
    """One pass (nmax=1, compute window): a unit spike at an interior
    cell spreads exactly by the flux form; a spike on a face's last
    compute column reaches the NEIGHBOUR face through the exchange
    (so the smoothing is not an identity and does cross seams)."""
    cd = 0.2 * float(jctx.flags6[0].da_min)
    i0 = j0 = NG + N // 2
    q = jnp.zeros((6, MA, MA, 1)).at[0, i0, j0, 0].set(1.0)
    out = np.asarray(jac.del2_cubed_3d(jctx, q, 1, cd=cd, nmax=1))[..., 0]
    g = jctx.gs6[0]
    d6v, d6u = np.asarray(g["del6_v"]), np.asarray(g["del6_u"])
    ra = np.asarray(g["rarea"])
    want_c = 1.0 - cd * ra[i0, j0] * (d6v[i0, j0] + d6v[i0 + 1, j0]
                                      + d6u[i0, j0] + d6u[i0, j0 + 1])
    np.testing.assert_allclose(out[0, i0, j0], want_c, rtol=1e-13)
    np.testing.assert_allclose(out[0, i0 + 1, j0],
                               cd * ra[i0 + 1, j0] * d6v[i0 + 1, j0],
                               rtol=1e-13)
    np.testing.assert_allclose(out[0, i0, j0 - 1],
                               cd * ra[i0, j0 - 1] * d6u[i0, j0], rtol=1e-13)
    assert out[0, i0 + 1, j0] > 0.0
    qe = jnp.zeros((6, MA, MA, 1)).at[0, NG + N - 1, j0, 0].set(1.0)
    oe = np.asarray(jac.del2_cubed_3d(jctx, qe, 1, cd=cd, nmax=1))[..., 0]
    w = slice(NG, NG + N)
    assert np.abs(oe[1:, w, w]).max() > 0.0


def test_acoustic_loop_sums_every_substep_heat_and_uses_final_pkz(
        jctx, jstate, monkeypatch):
    """dyn_core accumulates heat_s over ALL sub-steps (peeled first,
    scanned middle, peeled last) and closes with the remap step's pkz."""
    from legoesm.core.fv3_duo_stepper import SWConfig
    cfg = SWConfig(damp_v=0.2, nord=1, d_con=1.0)
    km = KM

    def fake_sub(ctx, state, dt, km_, *, first_substep, remap_step,
                 **kw):
        tag = 1.0 if first_substep else (100.0 if remap_step else 10.0)
        pkz = jnp.full((6, N, N, km_), 2.0 if remap_step else 1.0)
        return {"state": state, "nh": kw.get("nh"),
                "flux_cap": kw.get("flux_cap"), "pg": None,
                "press": {"pkz": pkz}, "stages": {},
                "heat_s": jnp.full((6, N, N, km_), tag)}
    seen = {}

    def fake_apply(ctx, state, heat, pkz, km_, *, cfg, cp_air, bdt):
        seen["heat"], seen["pkz"] = np.asarray(heat), np.asarray(pkz)
        return state
    monkeypatch.setattr(jac, "acoustic_substep_3d", fake_sub)
    monkeypatch.setattr(jac, "apply_dissipative_heating_3d", fake_apply)
    for n_split, want in ((3, 111.0), (4, 121.0)):
        seen.clear()
        jac.acoustic_loop_3d(jctx, jstate, DT_ATMOS, km, n_split=n_split,
                             ptop=PTOP, akap=AKAP, cp_air=CP_AIR, cfg=cfg)
        np.testing.assert_array_equal(seen["heat"], want)
        np.testing.assert_array_equal(seen["pkz"], 2.0)


def test_del2_cubed_3d_two_passes_equal_two_single_passes_inside(jctx):
    """The production schedule (nmax=2: one exchange, a pass on the
    window extended by one cell, then the compute window) equals two
    single passes on cells away from the seams -- catches stopping after
    one pass or a wrong extended window."""
    cd = 0.2 * float(jctx.flags6[0].da_min)
    rng = np.random.default_rng(4)
    q = jnp.asarray(rng.normal(size=(6, MA, MA, 1)))
    two = np.asarray(jac.del2_cubed_3d(jctx, q, 1, cd=cd, nmax=2))
    one = jac.del2_cubed_3d(jctx, q, 1, cd=cd, nmax=1)
    twice = np.asarray(jac.del2_cubed_3d(jctx, one, 1, cd=cd, nmax=1))
    inner = slice(NG + 2, NG + N - 2)
    np.testing.assert_allclose(two[:, inner, inner], twice[:, inner, inner],
                               rtol=1e-12, atol=1e-13)
    once = np.asarray(one)
    assert np.abs(two[:, inner, inner] - once[:, inner, inner]).max() > 1e-6


# ---------------------------------------------------------------------
# FV3 d_con, NON-hydrostatic closure (dyn_core.F90:1779-1801)
# ---------------------------------------------------------------------

def _nh_heat_fixture(jctx, scale=50.0):
    heat, _, st = _heat_fixture(jctx, KM)
    w = slice(NG, NG + N)
    # the (negative) delz that makes T = pt*pkz = 250 K everywhere
    pt = st["pt"][:, w, w, :]
    rdg = -AKAP * CP_AIR / jac.FV3_GRAV
    delz = rdg * st["delp"][:, w, w, :] * pt / (250.0 / pt) ** ((1.0 - AKAP) / AKAP)
    return heat * (scale / 50.0), {**st, "delz": delz}


def _nh_T(st):
    """T = pt*pkz with FV3's NH pkz (fv3_mapz's own conversion)."""
    w = slice(NG, NG + N)
    rdg = -AKAP * CP_AIR / jac.FV3_GRAV
    pt, dp = np.asarray(st["pt"])[:, w, w, :], np.asarray(st["delp"])[:, w, w, :]
    return pt * np.exp(AKAP / (1.0 - AKAP) * np.log(rdg * dp / np.asarray(st["delz"]) * pt))


def _nh_apply(jctx, st, heat, bdt=DT_ATMOS, **kw):
    from legoesm.core.fv3_duo_stepper import SWConfig
    cfg = SWConfig(damp_v=0.2, nord=1, d_con=1.0, **kw)
    return cfg, jac.apply_dissipative_heating_3d(
        jctx, st, heat, None, KM, cfg=cfg, cp_air=CP_AIR, bdt=bdt,
        hydrostatic=False, akap=AKAP)


@pytest.mark.parametrize("wf", [0.0, 0.1])
def test_nh_energy_closure_holds_a_cooling_larger_than_T_and_reports_it(jctx, wf):
    """A cooling the rate limit lets through (huge |bdt|) but larger
    than T: theta stays finite, T keeps at least
    (1 - D_CON_ENERGY_MAX_COOLING_FRAC) of itself, and heat applied + heat
    reported withheld is the heat asked for, per column (RULE 0)."""
    heat, st = _nh_heat_fixture(jctx, scale=5.0e6)
    w = slice(NG, NG + N)
    cv = CP_AIR * (1.0 - AKAP)
    dp = np.asarray(st["delp"])[:, w, w, :]
    t0 = _nh_T(st)
    heat = heat * 2.0e4                  # dT of order -1e4..+1e4 K asked
    cfg, (out, _, cut) = _nh_apply(jctx, st, heat, bdt=1.0e7, d_con_nh_closure="energy",
                                   d_con_limiter_width_frac=wf)
    want = np.asarray(jac._smoothed_heat_window(jctx, heat, KM, cfg))
    assert (want / (cv * dp) < -1.2 * t0).any()         # the case is reached
    t1 = _nh_T(out)
    assert np.isfinite(t1).all()
    assert (t1 >= (1.0 - jac.D_CON_ENERGY_MAX_COOLING_FRAC) * t0 * (1.0 - 1e-12)).all()
    got = (cv * (t1 - t0) * dp).sum(-1) + np.asarray(cut)[..., 0]
    np.testing.assert_allclose(got, want.sum(-1), rtol=1e-9,
                               atol=1e-9 * np.abs(want).sum(-1).max())
    assert np.asarray(cut)[..., 1].max() > 0.0

    def tot(a):                          # differentiable through the hold
        o = _nh_apply(jctx, st, a * heat, bdt=1.0e7, d_con_nh_closure="energy",
                      d_con_limiter_width_frac=wf)[1][0]
        return jnp.sum((o["pt"] - st["pt"]) ** 2)
    g = float(jax.grad(tot)(1.0))
    fd = float((tot(1.0 + 1e-6) - tot(1.0 - 1e-6)) / 2e-6)
    assert np.isfinite(g) and g != 0.0 and abs(g - fd) <= 1e-5 * abs(g)


def test_nh_dissipative_heating_energy_closure_and_the_fortran_line(jctx):
    """RULE 0 budget, per cell: with ``d_con_nh_closure="energy"`` the
    internal energy gained, cv*dT*delp (T recomputed from the heated theta
    exactly as the remap does), IS the smoothed heat, to round-off -- and
    nothing is withheld.  FV3's own line (``"fortran"``) warms T by cp/cv
    times as much: this assertion fails for it, and its measured ratio is
    pinned.  pkz returned is the pre-heating one; delp/delz/winds untouched."""
    # heat sized for dT ~ 0.5 K: large against the 3e-14 K round-off of
    # T_after - T_before, inside the top level's 0.95*6 K identity range
    heat, st = _nh_heat_fixture(jctx, scale=5.0e6)
    w = slice(NG, NG + N)
    cv = CP_AIR * (1.0 - AKAP)
    dp = np.asarray(st["delp"])[:, w, w, :]
    t0 = _nh_T(st)
    cfg, (out, pkz, cut) = _nh_apply(jctx, st, heat, d_con_nh_closure="energy")
    want = np.asarray(jac._smoothed_heat_window(jctx, heat, KM, cfg))
    assert 0.1 < np.abs(want / (cv * dp)).max() < 0.9 * 0.1 * DT_ATMOS
    got = cv * (_nh_T(out) - t0) * dp
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9 * np.abs(want).max())
    assert abs(got.sum() - want.sum()) <= 1e-11 * np.abs(want).sum()
    assert np.asarray(cut).shape == (6, N, N, 2) and not np.asarray(cut).any()
    np.testing.assert_allclose(np.asarray(pkz) * np.asarray(st["pt"])[:, w, w, :], t0,
                               rtol=1e-14)
    for k in ("delp", "delz", "u", "v"):
        assert out[k] is st[k]
    np.testing.assert_array_equal(np.asarray(out["pt"])[:, :NG],
                                  np.asarray(st["pt"])[:, :NG])
    # FV3's line, at a heat small enough (dT ~ 1e-3 K) that the first-order
    # ratio is seen: (1 + d/T)**(cp/cv) - 1 = (cp/cv) d/T (1 + 0.2 d/T + ...)
    heat = heat * 1.0e-3
    want = want * 1.0e-3
    _, (outf, pkz, _) = _nh_apply(jctx, st, heat, d_con_nh_closure="fortran")
    big = np.abs(want) > 1e-2 * np.abs(want).max()
    ratio = (cv * (_nh_T(outf) - t0) * dp)[big] / want[big]
    np.testing.assert_allclose(ratio, 1.0 / (1.0 - AKAP), rtol=1e-4)   # cp/cv
    # the Fortran line itself: pt += dtmp/pkz, dtmp = heat/(cv*delp)
    np.testing.assert_allclose(
        np.asarray(outf["pt"])[:, w, w, :],
        np.asarray(st["pt"])[:, w, w, :] + want / (cv * dp) / np.asarray(pkz), rtol=1e-14)


def test_nh_dissipative_heating_needs_a_closure_and_a_legal_width(jctx):
    heat, st = _nh_heat_fixture(jctx)
    with pytest.raises(ValueError, match="d_con_nh_closure"):
        _nh_apply(jctx, st, heat)
    with pytest.raises(ValueError, match="d_con_nh_closure"):
        _nh_apply(jctx, st, heat, d_con_nh_closure="cp")
    for bad in (-0.1, 1.5, 4.0):         # above 2 the clamp's bands overlap
        with pytest.raises(ValueError, match="d_con_limiter_width_frac"):
            _nh_apply(jctx, st, heat, d_con_nh_closure="energy",
                      d_con_limiter_width_frac=bad)
    for wf in (0.1, 1.0):                # 0 stays 0, bounded, monotone
        x = jnp.linspace(-3.0, 3.0, 601)
        c = np.asarray(jac.clamp_c1_rel(x, 1.0, wf))
        assert float(jac.clamp_c1_rel(jnp.asarray(0.0), 1.0, wf)) == 0.0
        assert np.abs(c).max() <= 1.0 + 1e-15
        assert (np.diff(c) >= -1e-15).all()


def test_nh_heating_limiter_hard_limit_is_the_fortran_line(jctx):
    """RULE 5 test 1: ``d_con_limiter_width_frac = 0`` is dyn_core.F90:1784-
    1796, both signs, with the 0.1 / 0.5 factors on the top two levels; and
    the withheld heat is what the clip removed."""
    from legoesm.core.fv3_duo_stepper import SWConfig
    heat, st = _nh_heat_fixture(jctx)
    w = slice(NG, NG + N)
    cv = CP_AIR * (1.0 - AKAP)
    dp = np.asarray(st["delp"])[:, w, w, :]
    delt = abs(DT_ATMOS) * jac.FV3_DELT_MAX * np.array([0.1, 0.5] + [1.0] * (KM - 2))
    # the smoothing is linear and level-by-level: scale each level's heat
    # so its limited quantity has the spread of that level's limit
    h1 = np.asarray(jac._smoothed_heat_window(jctx, heat, KM, SWConfig(nord=1)))
    heat = heat * jnp.asarray(delt / (h1 / (cv * dp)).std(axis=(0, 1, 2)))
    cfg, (out, pkz, cut) = _nh_apply(jctx, st, heat, d_con_nh_closure="fortran",
                                     d_con_limiter_width_frac=0.0)
    hw = np.asarray(jac._smoothed_heat_window(jctx, heat, KM, cfg))
    dtmp = hw / (cv * dp)
    lim = np.sign(dtmp) * np.minimum(delt, np.abs(dtmp))
    for k in range(KM):          # every level binds somewhere, both signs, and not everywhere
        assert (dtmp[..., k] > delt[k]).any() and (dtmp[..., k] < -delt[k]).any()
        assert (np.abs(dtmp[..., k]) < delt[k]).any()
    np.testing.assert_allclose(np.asarray(out["pt"])[:, w, w, :],
                               np.asarray(st["pt"])[:, w, w, :] + lim / np.asarray(pkz),
                               rtol=1e-14)
    held = hw - cv * dp * lim
    np.testing.assert_allclose(np.asarray(cut)[..., 0], held.sum(-1), rtol=1e-11,
                               atol=1e-12 * np.abs(hw).sum(-1).max())
    np.testing.assert_allclose(np.asarray(cut)[..., 1], np.abs(held).sum(-1), rtol=1e-11,
                               atol=1e-12 * np.abs(hw).sum(-1).max())
    # opposite-sign levels cancel in the net, not in the magnitudes
    assert (np.asarray(cut)[..., 1] > 1.5 * np.abs(np.asarray(cut)[..., 0])).any()
    assert np.abs(np.asarray(cut)[..., 0]).max() > 0.1 * np.abs(hw).sum(-1).max()


#: RULE 5 test 2 -- the C1 limiter at its default width 0.1 against the hard
#: clip, per case (x/bound -> smooth - hard, in units of the bound).  Closed
#: form of smooth_min_c1: inside the band y = x - 1 + w/2 in (0, w) the value
#: is x - y**2/(2w).  Re-derive if the form or the default width changes.
_CLAMP_GAPS = {0.5: 0.0, 0.95: 0.0, 0.97: -0.002, 1.0: -0.0125, 1.04: -0.0005,
               1.05: 0.0, 3.0: 0.0, -0.97: 0.002, -1.0: 0.0125, -3.0: 0.0}


def test_nh_heating_limiter_smooth_default_gap_per_case():
    from legoesm.core.fv3_duo_stepper import SWConfig
    wf = SWConfig().d_con_limiter_width_frac
    assert wf == 0.1
    for bound in (1.0, 15.0, 150.0):
        for x, gap in _CLAMP_GAPS.items():
            got = float(jac.clamp_c1_rel(jnp.asarray(x * bound), bound, wf))
            hard = float(np.clip(x * bound, -bound, bound))
            assert abs(got) <= bound * (1.0 + 1e-14)
            np.testing.assert_allclose(got - hard, gap * bound, rtol=1e-6,
                                       atol=1e-12 * bound)
            assert float(jac.clamp_c1_rel(jnp.asarray(x * bound), bound, 0.0)) == hard


def test_nh_heating_limiter_gradient_at_the_default(jctx):
    """RULE 5 test 3: finite, non-zero derivative through the limiter at
    the default width, inside the band on both sides, and through the whole
    NH heating (both closures) with respect to the heat."""
    from jax.test_util import check_grads
    f = lambda x: jac.clamp_c1_rel(x, 15.0, 0.1)  # noqa: E731
    for x in (0.3, 14.6, 15.2, -14.9):
        check_grads(f, (jnp.asarray(x),), order=1, modes=("fwd", "rev"))
        g = float(jax.grad(f)(jnp.asarray(x)))
        assert np.isfinite(g) and 0.0 < g <= 1.0
    heat, st = _nh_heat_fixture(jctx, scale=5.0e6)
    for closure in ("fortran", "energy"):
        def tot(a, closure=closure):     # the increment, not pt: pt**2 swamps it
            out = _nh_apply(jctx, st, a * heat, d_con_nh_closure=closure)[1][0]
            return jnp.sum((out["pt"] - st["pt"]) ** 2)
        check_grads(tot, (jnp.asarray(1.0),), order=1, modes=("fwd", "rev"),
                    rtol=1e-5)
        assert abs(float(jax.grad(tot)(jnp.asarray(1.0)))) > 0.0
