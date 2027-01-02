"""3-D acoustic sub-step driver, km-general, six faces -- JAX lane (part A).

Functional, jit-compilable twin of ``legoesm.core.fv3_native_acoustic_3d``.
Part A: the entry exchanges, the NH carry builder, one acoustic sub-step
and their ``make_*_jit`` factories.  ``acoustic_loop_3d`` (the
``do it=1,n_split`` driver) is appended to this same file as part B.

ORACLE CADENCE (the spec's block, checksum-pinned tree; dyn_core.F90):

    :339  do it=1,n_split
    :470  ext_scalar(delp), ext_scalar(pt)     [it == 1 only]
    :504  ext_vector(u, v)                     [every it]
    :489  c_sw                                 [do k=1,npz]
    :533  geopk   (C-grid)
    :629  p_grad_c
    :831  d_sw1                                [do k=1,npz]
    :872  BARRIER 1  (CGRID_NE)
    :950  d_sw2      :961  d_sw3
    :984  BARRIER 2  (BGRID_NE)
    :1102 d_sw4      :1107  d_sw5      :1256  d_sw6
    :1401 geopk   (D-grid)
    :1531 one_grad_p

The two duo BARRIERS act one level at a time with all six faces of that
level present; their extents (barrier 1 over i = is..ie / j = js..je,
barrier 2 over i = is..ie+1 / j = js..je+1, tile corners included) are
``legoesm.grids.fv3_duo_halos``'s -- this module never re-derives an
extent or an exchange, it calls the named halo routines.

CONVENTIONS inherited from the sibling 3-D phases: C1 ONE dict of
face-stacked arrays (face t = Fortran tile t+1, Fortran index 1-ng at
numpy 0, km at axis 2, so a stacked field is (6, i, j, km)); C3 ctx, km
and every deck constant or Python-branch selector are STATIC, dt is
DYNAMIC; C4 every array the spec mutates comes back in the returned dict
(the NH carry, delz, pkc, the D winds); C5 no data-dependent guard
survives jit -- the spec's per-substep validate becomes the static
``check_state`` keyword, which RAISES on a tracer rather than silently
skipping; C6 stage observation is by return, never a callback; C7 the
deck comes from the spec's own duo configuration, never restated here.

WHAT THIS MODULE DOES NOT DO: it introduces no numerics of its own --
every arithmetic operation lives in an already-ported phase or halo
module, and this driver owns only WHICH phase runs at WHICH sub-step,
what the entry exchanges refresh, and how the state and NH carry are
threaded; uc/vc are never carried (the C grid is diagnostic, rebuilt
from the D grid every sub-step, per fv_arrays.F90, so only delp, pt,
u, v -- and w/delz on NH -- survive a sub-step); FV3 d_con comes from the
deck (``cfg.d_con``, 0.0 on the oracle decks): above 1e-5 the loop
accumulates the tail's per-sub-step heat_s and, after the last sub-step,
applies dyn_core's closure (:func:`apply_dissipative_heating_3d`,
hydrostatic arm only); and the moist
/ tracer path is dead on this cadence -- nothing here reads moisture.
"""
from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import Tracer
from legoesm.core.fv3_cgrid_phase_3d import (
    cgrid_nh_pressure_phase_3d,
    cgrid_pressure_phase_3d,
    csw_phase_3d,
)
from legoesm.core.fv3_dsw_phase_3d import dsw_transport_phase_3d
from legoesm.core.fv3_dsw_tail_3d import (
    dgrid_nh_pressure_phase_3d,
    dgrid_pressure_phase_3d,
    dsw_tail_phase_3d,
)

# ⛔ THESE THREE ARE NOT IN fv3_phase3d_common, and the first draft of
# this module imported them from there (it would have failed at import).
# `field_shape` and `require_no_remap_needed` are the NumPy lane's shape
# authority and remap guard; FV3_GRAV is the gridstruct's constant.  The
# repo rule that a shared helper has ONE home cuts both ways: it also
# means guessing the home is a defect, not a detail.
from legoesm.core.fv3_native_state_3d import (
    STATE_FIELDS,
    field_shape,
    require_no_remap_needed,
)
from legoesm.core.fv3_phase3d_common import (
    batch_size,
    require_bool,
    require_f64_jax,  # dtype-uniformity entry gate, reads only static dtypes
    require_km,
    validate_stacked,
)
from legoesm.grids.fv3_duo_halos import (
    ext_scalar_sixface_allk,
    ext_vector_dgrid_sixface_allk,
)
from legoesm.core.smooth import (
    smooth_max_c1, smooth_min_c1, validate_smoothing_width)
from legoesm.grids.fv3_native_gridstruct import FV3_GRAV

__all__ = [
    "exchange_state_halos_3d",
    "build_nh_carry",
    "acoustic_substep_3d",
]

# Orders of magnitude above anything a dry hydrostatic column can hold:
# tripping one means the integration diverged, not that a coefficient
# needs adjusting (the spec's own words for _SANE_MAX).
_SANE_MAX = {"delp": 1.0e6, "pt": 1.0e4, "u": 1.0e4, "v": 1.0e4, "w": 1.0e3}


def _duo_tables(ctx):
    """The DuoHaloTables the JAX ctx carries (csw_phase_3d's contract:
    ctx already carries the halo tables its callees need)."""
    # `ctx.tab`, which is what build_jax_duo_stepper_context names it and
    # what every sibling phase passes to the halo routines.  The first
    # draft looked for `ctx.duo_halos` -- a name nothing sets -- so this
    # guard fired on a perfectly good context (job 9417502).  The guard
    # itself is right and stays: it is the reason the wrong name was a
    # loud failure instead of a silent stale-corner exchange.
    tab = getattr(ctx, "tab", None)
    if tab is None:
        # Fail closed, mirroring the spec: the D-wind exchange at
        # dyn_core.F90:504 is ext_vector; this lane has NO interim
        # substitute to fall back to, so a context without the tables
        # must say so loudly, not get a stale-corner exchange silently.
        raise ValueError(
            "fv3_acoustic_3d: this lane exchanges the D winds with "
            "ext_vector (dyn_core.F90:504) and has no interim helper to "
            "substitute; the context must carry its DuoHaloTables.")
    return tab


def exchange_scalar_stack(f6, tab, km):
    """A-grid scalar halo refresh on a (6, m, m, km) stack, ONE batched
    exchange call (v2a).

    Each level's exchange reads and writes only that level; the former
    per-k Python loop now lives verbatim inside
    ``ext_scalar_sixface_allk``'s certified path (byte-identical), and
    the ring path replaces km collectives with one -- the per-call
    fixed cost was the measured C192/C384 SPMD slowdown (jobs 9495469).

    ⛔ ``ext_scalar_sixface_allk``, NOT ``exchange_agrid_scalar_halos``.
    The spec routes every one of these sites through ``_pad_scalars_6``,
    which uses the EXT bundle and falls back to the interim
    index-copy helper only when the context explicitly declares the
    substitution.  The two are not interchangeable: the interim helper
    leaves the CORNER DIAGONALS untouched, and that exact substitution
    is what produced the ``u = 1.17534e+11`` acoustic blow-up in this
    campaign's NumPy phase -- the 3-D lane had used the index-copy
    helper where the km=1 lane already used ext_scalar.  Measured here
    as a 37 % delp disagreement against the spec on the first composed
    run (job 9417519).
    """
    if f6.shape[-1] != km:
        raise ValueError(
            f"exchange_scalar_stack: trailing axis {f6.shape[-1]} != "
            f"km {km} -- the batched exchange runs the WHOLE stack, so "
            f"a mismatch would exchange different levels than the old "
            f"per-k loop")
    return ext_scalar_sixface_allk(f6, tab, "A")


_ORIG_EXCHANGE_SCALAR_STACK = exchange_scalar_stack


def _exchange_delp_pt_stack(delp6, pt6, tab, km):
    """Exchange ``delp`` and ``pt`` A-grid scalar halos together when local,
    un-monkeypatched, and dtype/shape-compatible; otherwise dispatch separately
    through ``exchange_scalar_stack``."""
    delp6_j = jnp.asarray(delp6)
    pt6_j = jnp.asarray(pt6)
    if (getattr(tab, "window_comm", None) is None
            and exchange_scalar_stack is _ORIG_EXCHANGE_SCALAR_STACK
            and delp6_j.dtype == pt6_j.dtype
            and delp6_j.shape == pt6_j.shape):
        if delp6_j.shape[-1] != km:
            raise ValueError(
                f"exchange_scalar_stack: trailing axis {delp6_j.shape[-1]} != "
                f"km {km} -- the batched exchange runs the WHOLE stack, so "
                f"a mismatch would exchange different levels than the old "
                f"per-k loop")
        dp_pt = ext_scalar_sixface_allk(
            jnp.concatenate([delp6_j, pt6_j], axis=-1), tab, "A")
        return dp_pt[..., :km], dp_pt[..., km:]
    return (exchange_scalar_stack(delp6, tab, km),
            exchange_scalar_stack(pt6, tab, km))


def _exchange_dgrid_winds_stack(u6, v6, tab, km):
    """``ext_vector`` duo exchange of the D winds (the k2e Lagrange
    exchange that replaces the WHOLE padded array, corner diagonals
    included -- dyn_core.F90:504), ONE batched call (v2a): the former
    per-k loop lives verbatim inside
    ``ext_vector_dgrid_sixface_allk``'s certified path.  Levels do not
    interact (same independence argument as the scalar stack)."""
    if u6.shape[-1] != km or v6.shape[-1] != km:
        raise ValueError(
            f"_exchange_dgrid_winds_stack: trailing axes "
            f"({u6.shape[-1]}, {v6.shape[-1]}) != km {km}")
    return ext_vector_dgrid_sixface_allk(u6, v6, tab)


def _check_sane_state(state: dict, label: str) -> None:
    """C5 port of the spec's post-substep validate: a data-dependent
    check cannot run under jit, so it RAISES on a tracer instead of
    silently skipping -- silent skipping is the failure mode this repo
    has been bitten by most often."""
    for name, hi in _SANE_MAX.items():
        if name not in state:
            continue
        for leaf in jax.tree_util.tree_leaves(state[name]):
            if isinstance(leaf, Tracer):
                raise ValueError(
                    f"acoustic_3d[{label}]: check_state=True but '{name}' "
                    "is a tracer -- the spec's per-substep validate is "
                    "data-dependent and cannot run under jit (C5). Run it "
                    "unjitted or pass check_state=False on purpose.")
            a = np.asarray(leaf)
            if not np.isfinite(a).all() or (np.abs(a) > hi).any():
                raise ValueError(
                    f"acoustic_3d[{label}]: '{name}' left the sane "
                    f"envelope (non-finite or |x| > {hi:g}) -- the "
                    "sub-step has diverged, this is not a tuning issue.")


def exchange_state_halos_3d(ctx, state: dict, km: int, *, scalars: bool,
                            winds: bool, w_field: bool = False) -> dict:
    """Entry duo halo exchanges, per level; returns a NEW state (C4).

    dyn_core.F90:470/471 exchanges delp and pt (``scalars`` -- true only
    on it == 1, the :465 gate); :504 exchanges the D winds every
    sub-step; :479-480 exchanges w (NH only, ``w_field``) every
    sub-step, AFTER the D winds, in that order.

    The D-wind exchange is ``ext_vector``, never an index-copy helper:
    on this lane ``ext_vector_dgrid_sixface`` is the only
    implementation, so the NumPy lane's fail-closed guard (against
    silently substituting the interim mpp-analog whose corner diagonals
    stay stale) has no analogue -- there is nothing to substitute, and
    a context without the halo tables fails closed in ``_duo_tables``.
    """
    require_f64_jax("exchange_state_halos_3d", state)
    tab = _duo_tables(ctx)
    out = dict(state)
    if scalars:
        out["delp"], out["pt"] = _exchange_delp_pt_stack(
            out["delp"], out["pt"], tab, km)
    if winds:
        out["u"], out["v"] = _exchange_dgrid_winds_stack(
            out["u"], out["v"], tab, km)
    if w_field:
        out["w"] = exchange_scalar_stack(out["w"], tab, km)
    return out


def build_nh_carry(ctx, km: int, hs6) -> dict:
    """Build the persistent NH carry one acoustic loop threads across
    sub-steps: ONE face-stacked float64 dict (C1), keys and shapes each
    traced to its origin (the spec's build_nh_carry plus the kernel
    contracts quoted in dgrid_nh_pressure_phase_3d's docstring):

    zh, gz   (6, m_a, m_a, km+1) padded -- update_dz_d's contract
             "zh (isd:ied, jsd:jed, km+1)"; the first-substep seed
             writes gz[..., km] = zs over the PADDED box, so zs is
             padded too.
    zs       (6, m_a, m_a) = hs6 / FV3_GRAV (the spec: zs = phis/grav,
             dyn_core.F90:262-278).
    ws3      (6, m_a, m_a) padded 2-D, the C-stage surface velocity
             update_dz_c fills and Riem_Solver_C reads.
    ws       (6, n, n) compute-window 2-D, the D-stage one.
    pk3      (6, m_a, m_a, km+1) padded interfaces.
    pe, peln (6,) + field_shape(name, n, ng, km) -- the oracle layouts
             (the oracle allocates pe with k as its middle axis and the
             D-stage never k-indexes it).
    pk       (6, n, n, km+1) -- dyn_core's pk is COMPUTE-window
             (is:ie, js:je, npz+1); Riem_Solver3 writes pk[:, jc, k]
             with ni rows, a different array from the padded hydro-geopk
             pk that field_shape("pk") describes.
    """
    require_f64_jax("build_nh_carry",
                    {f"hs6[{t}]": h for t, h in enumerate(hs6)})
    n, ng = ctx.n, ctx.ng
    m_a = n + 2 * ng
    nb = batch_size(ctx)
    # The NH carry follows the run's STORAGE dtype (fp32/mixed increment
    # 2): it seeds from hs6 (the topography, already cast to storage dtype
    # by the context builder) and threads through the f32/f64 step, so its
    # workspace zeros take hs6's dtype -- NOT a hardcoded float64 that
    # would mix with an f32 carry. For the certified fp64 run hs6 is f64,
    # so this is byte-identical (was jnp.asarray(hs6, dtype=jnp.float64)).
    hs6 = jnp.asarray(hs6)   # list of faces OR stacked; keep incoming dtype
    _cdt = hs6.dtype
    return {
        "zs": hs6 / FV3_GRAV,
        "gz": jnp.zeros((nb, m_a, m_a, km + 1), dtype=_cdt),
        "zh": jnp.zeros((nb, m_a, m_a, km + 1), dtype=_cdt),
        "ws3": jnp.zeros((nb, m_a, m_a), dtype=_cdt),
        "ws": jnp.zeros((nb, n, n), dtype=_cdt),
        "pk3": jnp.zeros((nb, m_a, m_a, km + 1), dtype=_cdt),
        "pe": jnp.zeros((nb,) + tuple(field_shape("pe", n, ng, km)),
                        dtype=_cdt),
        "pk": jnp.zeros((nb, n, n, km + 1), dtype=_cdt),
        "peln": jnp.zeros((nb,) + tuple(field_shape("peln", n, ng, km)),
                          dtype=_cdt),
    }


def acoustic_substep_3d(ctx, state: dict, dt, km: int, *,
                        first_substep: bool,
                        ptop: float, akap: float, cp_air: float,
                        cfg=None,
                        a2b_ord: int = 4,
                        exchange: bool = True,
                        remap_step: bool = False,
                        remap_follows: bool = False,
                        hydrostatic: bool = True,
                        nh: dict | None = None,
                        p_fac: float = 0.05, a_imp: float = 1.0,
                        dp0=None,
                        use_logp: bool = False,
                        hydrostatic_logp: bool = False,
                        beta: float = 0.0,
                        pg_prev: dict | None = None,
                        flux_cap: dict | None = None,
                        check_state: bool = False,
                        substep: int | None = None,
                        batched: bool = False) -> dict:
    """One ``it`` of ``do it=1,n_split`` (dyn_core.F90:339).  Returns:

    state     delp/pt/u/v updated -- delp/pt from d_sw2 AFTER the
              :1336-1337 exchange, u/v from one_grad_p (hydrostatic) or
              nh_p_grad (NH); on NH, w (Riemann_Solver3's update) and
              delz too.  Every other key passes through untouched.
    nh        the threaded NH carry (None on the hydrostatic arm);
              everything the spec mutates in the nh dict, in delz6 and
              in csw_press["pkc"] comes back here / in press / in
              state (C4).
    flux_cap  the accumulated tracer capacitor bundle (None when none
              was given).  The CALLER zeroes it once per acoustic loop:
              the "Empty the flux capacitors" block runs at dyn_core
              entry, not per sub-step.
    press     the D-grid pressure bundle; ``pk_remap`` is inside it IFF
              remap_step, exactly as the spec gates it.
    stages    the payloads NOT recoverable from the other returns (C6 --
              the spec's stage_hook is not ported, it would be handed
              tracers): S10 = d_sw3's PRE-barrier-2
              ubb/vbb/ubbtemp/vbbtemp stacks; S11 = the POST-barrier
              ubb/vbbtemp stacks; S16 = geopk's pk/gz as they stood
              BEFORE one_grad_p (hydrostatic arm only -- one_grad_p
              scratches both in place, a2b_ord4 replace=.true., and the
              NH tail has no one_grad_p at all), lifted from the
              pressure phase's own S16 return.  S12 (corner KE) and
              S13/S14 (d_sw5 diagnostics, d_sw6 winds) are NOT
              re-returned: they are recoverable from the above plus the
              returned fields, and dsw_tail_phase_3d already returns
              them in ``tail``-derived quantities.  S02/S03/S15 are
              recoverable from the returned state.

    STATIC/DYNAMIC (C3): ``dt`` is dynamic -- a new time step must not
    recompile the phase; ctx, km, first_substep, exchange, remap_step,
    remap_follows, hydrostatic, use_logp, cfg, a2b_ord, check_state and
    substep are static.  ptop/akap/cp_air/p_fac/a_imp are STATIC: every
    callee taking them type-annotates them as float deck constants and
    dgrid_pressure_phase_3d's contract states them static (geopk's own
    contract); they never vary within a run.  state, nh, dp0 and
    flux_cap are dynamic arrays.

    ``first_substep`` is the :465/:470 gate (scalars are exchanged once
    per acoustic loop, the winds every sub-step -- an explicit argument,
    never inferred) and, on NH, seeds gz[..., km] = zs, rebuilds gz
    from delz, duo-exchanges gz and saves zh = gz; every LATER substep
    RESTORES gz = zh (:535-581) -- get that backwards and the run is
    finite, plausible and wrong.  ``remap_step`` is the it == n_split
    gate (:344-348).  ``check_state`` (C5) RAISES on a tracer instead
    of silently skipping.  The post-d_sw delp/pt exchange runs BEFORE
    the D-grid pressure phase every sub-step: without it the spec
    recorded sub-step 2 producing 278 non-finite delp values.

    ``beta`` (STATIC, default 0 = FV3's namelist default) /
    ``pg_prev``: FV3's hydrostatic PG off-centering (dyn_core.F90:1528,
    grad1_p_update).  This sub-step's weight is ``beta_d = 0`` when
    ``first_substep`` (:440-441, ``it == 1``) else ``beta``.
    ``pg_prev`` is the previous sub-step's ``{"du", "dv"}``; on the first
    sub-step it may be None and is the init_step zero (:304-309).  The
    new increment is returned as ``out["pg"]`` (None at beta = 0).  The
    nonhydrostatic beta > 0 arm (split_p_grad, :1537-1538) is NOT ported
    and raises.
    """
    km = require_km("acoustic_substep_3d", km)
    require_no_remap_needed(km, remap_follows=remap_follows)
    require_f64_jax("acoustic_substep_3d", state)
    if a2b_ord not in (2, 4):
        raise ValueError(
            f"acoustic_substep_3d: unknown a2b_ord {a2b_ord!r}")
    # The timestep enters jit as a traced float64 (x64 default), so every
    # dt-derived scalar (dt2, rdt, the sim1/riem multipliers) would be f64
    # and promote the f32 carry (fp32/mixed increment 2). Cast dt to the
    # run's STORAGE dtype once, here, so all derived quantities follow. For
    # the certified fp64 run the carry is f64 -> byte-identical.
    dt = jnp.asarray(dt, dtype=state["delp"].dtype)
    dt2 = 0.5 * dt
    if not hydrostatic and (nh is None or dp0 is None):
        raise ValueError(
            "acoustic_substep_3d: hydrostatic=False needs the persistent "
            "nh carry (build_nh_carry) and dp0 (dp_ref)")
    if not hydrostatic:
        require_f64_jax("acoustic_substep_3d[nh]", nh)
    require_bool("acoustic_substep_3d", "hydrostatic_logp", hydrostatic_logp)
    if hydrostatic_logp and not hydrostatic:
        # the Lin (1997) log-p option is a HYDROSTATIC one_grad_p switch;
        # the NH path has FV3's own `use_logp` (nh_p_grad) for that.
        raise ValueError("acoustic_substep_3d: hydrostatic_logp=True needs "
                         "hydrostatic=True (NH path: use_logp)")
    if isinstance(beta, jax.Array) or isinstance(beta, bool) or not (
            isinstance(beta, (int, float)) and 0.0 <= float(beta) <= 1.0):
        raise ValueError(f"acoustic_substep_3d: beta must be a static "
                         f"float in [0, 1], got {beta!r}")
    beta = float(beta)
    if beta > 0.0 and not hydrostatic:
        raise NotImplementedError(
            "acoustic_substep_3d: beta > 0 on the nonhydrostatic path is "
            "FV3's split_p_grad (dyn_core.F90:1537-1538), not ported; "
            "use beta=0 (nh_p_grad) on hydrostatic=False")
    if beta > 0.0:
        if pg_prev is None:
            if not first_substep:
                raise ValueError(
                    "acoustic_substep_3d: beta > 0 needs pg_prev (the "
                    "previous sub-step's du/dv) after the first sub-step")
            # dyn_core.F90:304-309: du/dv zeroed at init_step
            pg_prev = {"du": jnp.zeros_like(state["u"]),
                       "dv": jnp.zeros_like(state["v"])}
    elif pg_prev is not None:
        raise ValueError("acoustic_substep_3d: pg_prev given with beta = 0")
    beta_d = 0.0 if first_substep else beta   # :440-444

    tab = _duo_tables(ctx)
    # Sub-face WINDOW lane (fv3_duo_windows): every horizontal array's seam
    # pad is rebuilt from its owner ONCE here, at sub-step entry, and never
    # again inside the sub-step -- the intra-face reach of one sub-step is
    # 8 cells (static bound, job 9631177) and the window pad exceeds it.
    # The cross-face firings below then move only their write-sets.
    # Static branch: with no window bundle the traced program is unchanged.
    wcomm = getattr(tab, "window_comm", None)
    if wcomm is not None:
        # The three entry bundles are refreshed in ONE firing (codex
        # 2026-09-11): the substep-entry refresh measured 21 ms/step of a
        # 0.219 s step at 54 ranks, three separate shard_map boundaries.
        # The refresh is a pure copy of neighbour rows into pad rows, so
        # merging the dicts changes the packed message layout, never a
        # value.  ATTRIBUTION: comm.fuse_entry_refresh = False restores
        # the three calls, for an interleaved A/B in one allocation (both
        # arms bitwise; selects no physics).
        bundles = {"state": state}
        if nh is not None:
            bundles["nh"] = nh
        if flux_cap is not None:
            bundles["flux_cap"] = flux_cap
        if getattr(wcomm, "fuse_entry_refresh", True):
            refreshed = wcomm.refresh({
                (namespace, name): value
                for namespace, bundle in bundles.items()
                for name, value in bundle.items()
            })
            bundles = {
                namespace: {
                    name: refreshed[namespace, name] for name in bundle
                }
                for namespace, bundle in bundles.items()
            }
        else:
            bundles = {namespace: wcomm.refresh(bundle)
                       for namespace, bundle in bundles.items()}
        state = bundles["state"]
        if nh is not None:
            nh = bundles["nh"]
        if flux_cap is not None:
            flux_cap = bundles["flux_cap"]
    bd = ctx.bd
    i0 = bd.is_ - bd.isd
    j0 = bd.js - bd.jsd
    n = ctx.n

    if not hydrostatic and first_substep:
        # :384-416 -- gz[..., km] = zs over the PADDED box, then the
        # downward recurrence gz(k) = gz(k+1) - delz(k) over the COMPUTE
        # window only (halo values below km+1 keep their old contents,
        # exactly as the spec's windowed assignment leaves them).
        gz = nh["gz"].at[:, :, :, km].set(nh["zs"])
        wi = slice(i0, i0 + n)
        wj = slice(j0, j0 + n)
        # delz is allocated COMPUTE-ONLY -- field_shape("delz") is
        # (n, n, km), not the padded (m_a, m_a, km) every neighbouring
        # field uses. Windowing it again took a 9x9 sub-block of the
        # 12x12 window and tried to subtract it from the 12x12 zs, which
        # is where "(6, 12, 12) vs (6, 9, 9)" came from.
        dz_cw = state["delz"]                              # (6,n,n,km)

        def _dz_down(gzw, dz):
            gzw = gzw - dz
            return gzw, gzw

        # k-recurrence -> lax.scan (never cumsum).  reverse=True walks
        # k = km-1 .. 0 from the zs carry; ys stack in xs order, so
        # ys[k] is gz at level k -- so the SECOND element is the one
        # wanted here. Taking the carry would keep only k = 0 and then
        # fail to fit the (…, :km) destination.
        _, gzcw = jax.lax.scan(_dz_down, nh["zs"][:, wi, wj],
                               jnp.moveaxis(dz_cw, -1, 0), reverse=True)
        gz = gz.at[:, wi, wj, :km].set(jnp.moveaxis(gzcw, 0, -1))
        nh = {**nh, "gz": gz}

    if exchange:
        # :465 -- delp/pt only on it == 1; winds every sub-step (:504);
        # w on NH, after the winds (:479-480).
        state = exchange_state_halos_3d(ctx, state, km,
                                        scalars=first_substep, winds=True,
                                        w_field=not hydrostatic)

    csw = csw_phase_3d(ctx, state, dt2=dt2, km=km, nord=2, batched=batched,
                       hydrostatic=hydrostatic,
                       remap_follows=remap_follows)

    if hydrostatic:
        # `check_delpc` is a DATA-DEPENDENT check and this sub-step is
        # traced inside `acoustic_loop_3d`'s scan, where the C-grid
        # phase REFUSES it rather than skipping silently (its C5
        # contract, and it fired at n_split=3 in job 9417652).  It is
        # threaded from this function's own `check_state` flag, so the
        # eager entry can still ask for it and the traced lane cannot
        # accidentally get it.
        # batched threaded (2026-09-05): without it this phase ran its
        # per-face LOOP inside every batched step -- on a window-sharded
        # state GSPMD then gathers every window to one device per
        # iteration and all-reduces the stack back (the 4 x 117 ms
        # all-reduces and 276 whole-window permutes per step of job
        # 9648613, ~60% of the 54-rank step time).
        csw_press = cgrid_pressure_phase_3d(ctx, csw, km, dt2=dt2,
                                            ptop=ptop, akap=akap,
                                            cp_air=cp_air,
                                            a2b_ord=a2b_ord,
                                            remap_follows=remap_follows,
                                            check_delpc=check_state,
                                            batched=batched)
    else:
        if first_substep:
            # :535-557 -- duo-exchange gz, then save zh = gz (padded).
            if exchange:
                # stag "A" (0,0): gz is a cell-centred scalar per level,
                # all six faces -- the halo module's extent.  km+1
                # interface levels, ONE batched call (v2a).
                nh = {**nh,
                      "gz": ext_scalar_sixface_allk(nh["gz"], tab, "A")}
            nh = {**nh, "zh": nh["gz"]}
        else:
            # :559-581 -- restore gz = zh (padded).
            nh = {**nh, "gz": nh["zh"]}
        csw_press = cgrid_nh_pressure_phase_3d(
            ctx, csw, nh["gz"], nh["ws3"], km, dt2=dt2, ptop=ptop,
            akap=akap, cp_air=cp_air, p_fac=p_fac, a_imp=a_imp,
            dp0=dp0, zs6=nh["zs"], remap_follows=remap_follows,
            batched=batched)
        # C4: the C stage comes back with the REBUILT geopotential gz
        # and the refilled ws3 -- thread both into the carry (the
        # in-place twin of the spec's mutation).
        nh = {**nh, "gz": csw_press["gz"], "ws3": csw_press["ws3"]}

    # p_grad_c mutates uc/vc in place in the oracle; here they come back
    # in the pressure dict, so merge them into the c_sw bundle the
    # D-grid phases read (both arms return "uc"/"vc").
    csw = {**csw, "uc": csw_press["uc"], "vc": csw_press["vc"]}

    dsw = dsw_transport_phase_3d(ctx, state, csw, dt=dt, km=km, cfg=cfg,
                                 batched=batched,
                                 hydrostatic=hydrostatic,
                                 remap_follows=remap_follows,
                                 flux_cap=flux_cap)
    if flux_cap is not None:
        # C4: d_sw1 accumulates into the capacitors every sub-step (the
        # UN-averaged fluxes, before barrier 1); the transport phase
        # returns the accumulated bundle only when one was given.
        #
        # It returns them FLAT, as top-level mfx/mfy/cx/cy keys
        # (fv3_dsw_phase_3d's `out.update(caps)`), not nested under
        # "flux_cap" -- reading the nested name raised KeyError the
        # first time a non-None bundle ever reached here, which was the
        # module-6 gate. Reassembled by name so the two modules' shapes
        # of the same data stay explicit at the seam.
        flux_cap = {nm: dsw[nm] for nm in flux_cap}

    # ⛔ THE TAIL READS THE EXCHANGED uc/vc, NOT THE ONES THE C STAGE
    # PRODUCED.  The spec hands the SAME `csw` object to the transport
    # phase and then to the tail, and the transport phase MUTATES
    # uc/vc/divg_d in place with the post-p_grad_c duo exchanges
    # (dyn_core.F90:652/:655).  On this functional lane those come back
    # in the transport phase's return as stage S07, so they have to be
    # threaded in here -- exactly convention C4, at a seam that a
    # phase-by-phase reading does not show.
    #
    # MEASURED (job 9417625): composing the NUMPY phases by hand with a
    # fresh csw for the tail reproduces this lane's answer and differs
    # from the spec's own sub-step by 2.106e-02 on u, 1512 of 6156
    # cells -- the identical number this module was showing.  d_sw3 and
    # d_sw5 both read uc/vc, so stale halos there move the winds.
    csw = {**csw, "uc": dsw["uc"], "vc": dsw["vc"],
           "divg_d": dsw["divg_d"]}

    tail = dsw_tail_phase_3d(ctx, state, csw, dsw, dt=dt, km=km, cfg=cfg,
                             batched=batched,
                             hydrostatic=hydrostatic,
                             remap_follows=remap_follows)

    # POST-d_sw scalar exchange, BEFORE the D-grid geopk (:1336-1337,
    # every sub-step, ahead of :1401): d_sw2 has just rewritten
    # delp/pt, so without this their halos are stale into the pressure
    # chain and the NEXT sub-step.  Static `if` on `exchange` (C3).
    if exchange:
        delp_ex, pt_ex = _exchange_delp_pt_stack(
            dsw["delp"], dsw["pt"], tab, km)
        dsw = {**dsw, "delp": delp_ex, "pt": pt_ex}

    if hydrostatic:
        press = dgrid_pressure_phase_3d(ctx, dsw, tail, km, dt=dt,
                                        batched=batched,
                                        ptop=ptop, akap=akap,
                                        cp_air=cp_air, a2b_ord=a2b_ord,
                                        remap_step=remap_step,
                                        remap_follows=remap_follows,
                                        hydrostatic_logp=hydrostatic_logp,
                                        beta=beta, beta_d=beta_d,
                                        pg_prev=pg_prev)
        # u/v are one_grad_p's updated winds (the S17 payload); the
        # press dict also carries pk_remap IFF remap_step (the spec's
        # press contract: "plus pk_remap on a remap step").
        u_new, v_new = press["u"], press["v"]
    else:
        res = dgrid_nh_pressure_phase_3d(
            ctx, csw_press, dsw, tail, nh, km, dt=dt, ptop=ptop,
            batched=batched,
            akap=akap, cp_air=cp_air, p_fac=p_fac, a_imp=a_imp,
            dp0=dp0, delz=state["delz"], remap_step=remap_step,
            use_logp=use_logp, cfg=cfg, remap_follows=remap_follows)
        # C4 / rule: everything the spec mutates comes back.  nh
        # members, delz, pkc (the csw_press storage Riemann_Solver3
        # overwrites), the D winds and the Riemann-updated w.
        # The NH tail returns its carry NESTED under "nh" (its C4 dict is
        # {"nh", "delz", "w", "pkc", "u", "v", "press"}); reading the
        # members at the top level was a KeyError the first time this
        # branch ran. `pkc`, `u`, `v`, `delz` and `w` ARE top-level --
        # only the carry is nested.
        _rnh = res["nh"]
        nh = {**nh,
              "zh": _rnh["zh"], "gz": _rnh["gz"], "zs": _rnh["zs"],
              "pk3": _rnh["pk3"], "pe": _rnh["pe"], "pk": _rnh["pk"],
              "peln": _rnh["peln"], "ws": _rnh["ws"]}
        # press aliases the returned nh members exactly as the spec's
        # press list aliases the nh carry; pkc rides along (C4).
        press = {"pe": _rnh["pe"], "pk": _rnh["pk"], "peln": _rnh["peln"],
                 "ws": _rnh["ws"], "pkc": res["pkc"]}
        # NO pk_remap ON THE NH ARM. It is the HYDROSTATIC chain's
        # snapshot, taken before one_grad_p scratches pk; the NH tail
        # never produces one, because Riem_Solver3's last_call writes
        # the compute-window `pk` the remap reads instead. The consumer
        # agrees -- fv_dynamics_step takes g["pk_remap"] only on the
        # hydrostatic branch and g["pk"] on this one.
        state = {**state, "delz": res["delz"]}
        u_new, v_new = res["u"], res["v"]

    # Prognostic write-back: delp/pt from the EXCHANGED d_sw2 outputs,
    # u/v from the pressure tail, w (NH) from the Riemann solver.
    state = {**state, "delp": dsw["delp"], "pt": dsw["pt"],
             "u": u_new, "v": v_new}
    if not hydrostatic:
        state = {**state, "w": res["w"]}

    if check_state:
        _check_sane_state(state, f"it={substep}" if substep else "?")

    # C6 stage payloads -- only the ones not recoverable elsewhere.
    stages = {
        "S10": {nm: tail[nm] for nm in
                ("ubb_prebarrier", "vbb_prebarrier",
                 "ubbtemp_prebarrier", "vbbtemp_prebarrier")},
        "S11": {"ubb": tail["ubb_postbarrier"],
                "vbbtemp": tail["vbbtemp_postbarrier"]},
    }
    if hydrostatic:
        # S16 keys follow the dsw lane's <field>_pre<stage> convention;
        # dgrid_pressure_phase_3d returns the S16 payload itself.
        # The producing phase names these `pk_pre_onegradp` /
        # `gz_pre_onegradp`; this part was authored against a guessed
        # spelling and raised KeyError on the first composed run (job
        # 9417516). Read them by the names the phase returns.
        stages["S16"] = {"pk": press["pk_pre_onegradp"],
                         "gz": press["gz_pre_onegradp"]}

    pg = ({"du": press["du"], "dv": press["dv"]} if beta > 0.0 else None)
    # FV3 d_con: this sub-step's heat_s (6, n, n, km); None when off
    return {"state": state, "nh": nh, "flux_cap": flux_cap,
            "press": press, "stages": stages, "pg": pg,
            "heat_s": tail.get("heat_s")}


# =====================================================================
# Part B -- the outer driver: `do it = 1, n_split` (dyn_core.F90:339),
# written as peel / lax.scan / peel.  This routine introduces NO
# numerics: every arithmetic operation lives in acoustic_substep_3d
# (Part A) and the phase modules it assembles.
#
# Part A contract relied on below:
#   acoustic_substep_3d(...) -> (state, nh, flux_cap, press, stages, pg)
#     state     face-stacked dict (C1), rebuilt functionally;
#     nh        the NH carry dict (None when hydrostatic);
#     flux_cap  the six-face tracer flux capacitor this sub-step
#               accumulated into (dyn_core.F90:313-316 zeroes it once
#               per dyn_core call, i.e. in the CALLER of this loop);
#     press     the D-grid pressure bundle when remap_step=True, else
#               None;
#     stages    S10/S11/S16 payloads by return (C6/R8), plus pk_remap
#               only when remap_step=True -- exactly as the spec gates.
# =====================================================================


def _check_substep_state(state, ctx, km, it, n_split, hydrostatic,
                         remap_follows):
    """Eager twin of the spec's per-sub-step ``validate`` block.

    Only ever runs on concrete arrays: acoustic_loop_3d raises on
    check_state=True under a tracer (C5/D3), so nothing here can be
    handed a tracer.  Raises naming the sub-step that broke.
    """
    try:
        # NOT `validate_stacked`, which is the shared ENTRY gate
        # (fname, container, ctx, km, required, *, what).  What the
        # spec calls here is the NumPy lane's state validator, and its
        # JAX-side equivalent is the shape/keys check plus the finite
        # check below.
        validate_stacked("acoustic_loop_3d", state, ctx, km,
                         STATE_FIELDS, what=f"state after sub-step {it}")
    except Exception as exc:
        raise RuntimeError(
            f"state invalid after acoustic sub-step {it}/{n_split}: "
            f"{exc}") from None
    bd = ctx.bd
    i0, j0 = bd.is_ - bd.isd, bd.js - bd.jsd
    ni, nj = bd.ie - bd.is_ + 1, bd.je - bd.js + 1
    fields = (("delp", "pt", "u", "v") if hydrostatic
              else ("delp", "pt", "u", "v", "w"))
    for t in range(batch_size(ctx)):
        for name in fields:
            # Compute window only (C1: state[name] is (6, i, j, km)); the
            # corner-diagonal halo carries `sentinel` by construction, so
            # scoring the padded array would flag every healthy step, and
            # scoring a[isfinite(a)] is a tautology that cannot fail.
            win = state[name][t, i0:i0 + ni, j0:j0 + nj, :]
            bad = int(jnp.count_nonzero(~jnp.isfinite(win)))
            if bad:
                raise RuntimeError(
                    f"sub-step {it}/{n_split}: face {t + 1} {name} has "
                    f"{bad} non-finite value(s) inside the compute window")
            if name == "delp":
                dmin = float(win.min())
                if dmin <= 0.0:
                    # FINITENESS IS NOT ENOUGH: a non-positive layer mass
                    # is finite, drives delpc negative one sub-step later
                    # and only turns NaN inside geopk's log.  Name the
                    # sub-step that actually diverged.
                    raise RuntimeError(
                        f"sub-step {it}/{n_split}: face {t + 1} delp min "
                        f"{dmin:.6g} <= 0 -- non-positive layer mass")
            lim = _SANE_MAX.get(name)
            if lim is not None:
                peak = float(jnp.abs(win).max())
                if peak > lim:
                    raise RuntimeError(
                        f"sub-step {it}/{n_split}: face {t + 1} {name} "
                        f"peaked at {peak:.6g}, above the sanity bound "
                        f"{lim:g}. Finite but non-physical -- the "
                        f"divergence starts HERE, not where the NaN "
                        f"appears.")


def acoustic_loop_3d(ctx, state, dt_atmos, km, *, n_split, ptop, akap,
                     cp_air, cfg=None, check_state=False,
                     remap_follows=False, hydrostatic=True, nh=None,
                     p_fac=0.05, a_imp=1.0, dp0=None, use_logp=False,
                     flux_cap=None, batched: bool = False,
                     hydrostatic_logp: bool = False, beta: float = 0.0,
                     budget_diag: bool = False):
    """``do it = 1, n_split`` -- one outer dynamics step, JAX lane.

    ``dt = bdt/n_split`` (dyn_core.F90:249); the shipped duo decks run
    ``k_split = 1``, so one call of this is one ``dt_atmos``.  dt is
    DYNAMIC (C3/D4): ``dt_atmos`` is traced, ``n_split`` is a Python
    trip count and scan length and can never be traced.

    Structure (D1): the sub-steps are NOT all the same program --
    sub-step 1 has first_substep=True (the entry exchange refreshes
    delp/pt as well as the winds, and the NH arm seeds ``gz[..., km] =
    zs``, rebuilds gz from delz and saves ``zh = gz``), sub-step n_split
    has remap_step=True (the pk snapshot the vertical remap reads; the
    NH tail calls pe_halo), and every sub-step between is the SAME
    program.  A lax.scan body must be one program, so sub-steps 1 and
    n_split are peeled and only the identical middle runs under scan.

    Returns the C4 dict ``{"state", "nh", "flux_cap", "press",
    "stages"}``:

      state / nh / flux_cap
            everything the spec mutates; the caller threads ``nh`` and
            ``flux_cap`` forward (D5 -- the NH carry is functional).
      press
            the FINAL sub-step's D-grid pressure bundle -- the spec's
            ``press_out`` receives only the remap-step bundle, so the
            middle bundles are dropped; the twin always returns it (the
            spec's ``press_out=None`` merely declined to capture it).
      stages
            observation by return, never a callback (C6/R8); the spec's
            stage_hook is not ported.  ``"first"`` and ``"last"`` carry
            that sub-step's payload from acoustic_substep_3d: S10 (the
            PRE-barrier ubb/vbb/ubbtemp/vbbtemp stacks, d_sw3's output),
            S11 (the POST-barrier ubb/vbbtemp stacks) and S16 (geopk's
            pk/gz as they stood BEFORE one_grad_p scratched them in
            place, hence unrecoverable afterwards).  ``"last"``
            additionally carries pk_remap, remap step only, exactly as
            the spec gates it.  Middle sub-steps' payloads are not
            returned; run the eager entry per sub-step to observe them.
            For n_split == 1 both keys alias the single sub-step.

    check_state (C5/D3): the spec's ``validate`` block re-checks the
    state after every sub-step; that is data-dependent and cannot exist
    inside a scan.  With check_state=True the checks run EAGERLY after
    every sub-step (the middle sub-steps then run as a Python loop over
    the identical program instead of a scan) and the routine RAISES if
    asked for while jitted, rather than silently skipping.

    ``hydrostatic=False`` with ``nh=None`` builds the carry from
    ``ctx.hs6`` via build_nh_carry (``zs = phis / grav``, D5).

    ``beta`` (STATIC): FV3's hydrostatic PG off-centering
    (grad1_p_update, dyn_core.F90:1528).  The ``du``/``dv`` PG increment
    rides the sub-step carry; it starts at zero on ``it == 1`` with
    ``beta_d = 0`` there (:304-309, :440-444), so nothing crosses a
    call of this routine (one dyn_core call) -- exactly the Fortran's
    lifetime, since the ``it == 1`` weight is zero.
    """
    # The f64 gate belongs on the ARRAYS, and it runs inside
    # acoustic_substep_3d on the state and the carry.  The first draft
    # called `require_f64_jax(ctx)` here -- ctx is the context OBJECT,
    # not a dict of arrays, and the helper's signature is
    # (fname, arrays), so this raised TypeError on the first call.
    km = require_km("acoustic_loop_3d", km)
    require_no_remap_needed(km, remap_follows=remap_follows)
    if n_split < 1:
        raise ValueError(f"n_split must be >= 1, got {n_split}")
    if check_state and isinstance(dt_atmos, jax.core.Tracer):
        raise ValueError(
            "acoustic_loop_3d: check_state=True is a data-dependent "
            "per-sub-step validation (the spec's `validate`) and cannot "
            "run under jit; call the eager entry with check_state=True "
            "outside jit instead (C5/D3)")
    if not hydrostatic and nh is None:
        # The JAX ctx is an OBJECT (attribute access), not the spec's
        # dict -- `.get` does not exist on it. Module 3 got this right
        # and says so in a comment; these two sites kept the spec's dict
        # idiom and raised AttributeError the first time the NH path
        # built its own carry.
        hs6 = getattr(ctx, "hs6", None)
        if hs6 is None:
            raise ValueError(
                "acoustic_loop_3d: hydrostatic=False needs ctx.hs6 "
                "(phis) to build the NH carry")
        nh = build_nh_carry(ctx, km, hs6)
    dt = dt_atmos / float(n_split)

    def _sub(state_, nh_, flux_cap_, pg_, first, remap, heat_=None):
        # Single call site for all three positions.  `first` / `remap`
        # are static Python bools -- a loop-index predicate is a static
        # partition here, never jnp.where (R2).
        out = acoustic_substep_3d(
            ctx, state_, dt, km, first_substep=first, ptop=ptop,
            akap=akap, cp_air=cp_air, cfg=cfg, remap_step=remap,
            remap_follows=remap_follows, hydrostatic=hydrostatic, nh=nh_,
            p_fac=p_fac, a_imp=a_imp, dp0=dp0, use_logp=use_logp,
            hydrostatic_logp=hydrostatic_logp, beta=beta, pg_prev=pg_,
            flux_cap=flux_cap_, batched=batched)
        # Part A returns a DICT, not the 5-tuple this part was authored
        # against: the two halves were written in separate calls and the
        # seam is exactly where a contract goes missing.  Unpacked ONCE,
        # here, so the three call sites below stay unchanged.
        # FV3 d_con: dyn_core.F90:1280-1286 heat_source += heat_s every
        # sub-step (zeroed once per dyn_core call, :318-321); None = off.
        hs_ = out["heat_s"]
        if hs_ is not None and heat_ is not None:
            hs_ = heat_ + hs_
        return (out["state"], out["nh"], out["flux_cap"], out["pg"],
                out["press"], out["stages"], hs_)

    # --- sub-step 1 (it = 1) is peeled: first_substep=True is a
    # different program from the middle.  When n_split == 1 it is ALSO
    # the remap step, so the flag is this static Python bool.
    state, nh, flux_cap, pg, press, stages_first, heat = _sub(
        state, nh, flux_cap, None, True, n_split == 1)
    stages_last = stages_first
    if check_state:
        _check_substep_state(state, ctx, km, 1, n_split, hydrostatic,
                             remap_follows)

    if n_split > 2:
        if check_state:
            # C5: the eager path must hold each middle state in hand to
            # validate it, so it runs the IDENTICAL middle program in a
            # Python loop instead of a scan.
            for it in range(2, n_split):
                state, nh, flux_cap, pg, _press, _stages, heat = _sub(
                    state, nh, flux_cap, pg, False, False, heat)
                _check_substep_state(state, ctx, km, it, n_split,
                                     hydrostatic, remap_follows)
        else:
            # D2: the carry is (state, nh, flux_cap) -- the same pytree
            # every iteration (first_substep changes the entry exchange,
            # not shapes, dtypes or keys; nothing may appear or
            # disappear).  press is NOT in the carry: only the FINAL
            # sub-step's bundle is returned, exactly as the spec's
            # press_out receives only the remap-step bundle.  Middle
            # stage payloads are dropped (see docstring).
            def _middle(carry, _):
                st, nhc, capc, pgc, hc = carry
                st, nhc, capc, pgc, _press, _stages, hc = _sub(
                    st, nhc, capc, pgc, False, False, hc)
                return (st, nhc, capc, pgc, hc), None

            (state, nh, flux_cap, pg, heat), _ = lax.scan(
                _middle, (state, nh, flux_cap, pg, heat), None,
                length=n_split - 2)

    if n_split > 1:
        # --- sub-step n_split is peeled: remap_step=True is a different
        # program from the middle (pk snapshot; pe_halo on the NH tail).
        state, nh, flux_cap, pg, press, stages_last, heat = _sub(
            state, nh, flux_cap, pg, False, True, heat)
        if check_state:
            _check_substep_state(state, ctx, km, n_split, n_split,
                                 hydrostatic, remap_follows)

    extra = {}
    if heat is not None:
        # dyn_core.F90:1754-1777, after the n_split loop: smooth, then
        # heat pt (theta_v here) with the remap-step pkz
        if hydrostatic:
            state = apply_dissipative_heating_3d(
                ctx, state, heat, press["pkz"], km, cfg=cfg, cp_air=cp_air,
                bdt=dt_atmos)
        else:
            before_heat = state
            state, pkz_nh, heat_cut = apply_dissipative_heating_3d(
                ctx, state, heat, None, km, cfg=cfg, cp_air=cp_air,
                bdt=dt_atmos, hydrostatic=False, akap=akap)
            # dyn_core.F90:1791 stores the pre-heating pkz it recomputed
            press = {**press, "pkz": pkz_nh}
            extra = {"heat_limiter_removed": heat_cut}
            if budget_diag:
                extra['heat_budget'] = dissipative_heat_budget(
                    ctx, before_heat, state, heat, pkz_nh, heat_cut, km,
                    cfg=cfg, cp_air=cp_air, akap=akap)

    return {"state": state, "nh": nh, "flux_cap": flux_cap,
            "press": press,
            "stages": {"first": stages_first, "last": stages_last}, **extra}


def dissipative_heat_budget(ctx, before, after, heat, pkz, cut, km, *,
                            cfg, cp_air, akap):
    """Output-only NH heat audit, per column [requested, actual, withheld].

    Units Pa m2/s2 (multiply by area/g for J); positive enters internal
    energy. Actual return is measured from the two native temperatures,
    independently of the limited temperature increment used by the kernel.
    This audits the heat application, not the upstream KE-removal estimate.
    """
    n, ng = ctx.n, ctx.ng
    w = slice(ng, ng + n)
    dp = before['delp'][:, w, w, :]
    old = before['pt'][:, w, w, :]
    new = after['pt'][:, w, w, :]
    rdgas = akap * cp_air
    cv = cp_air - rdgas
    new_pkz = jnp.exp((akap / (1.0 - akap)) * jnp.log(
        (-rdgas / FV3_GRAV) * dp / before['delz'] * new))
    actual = cv * dp * (new * new_pkz - old * pkz)
    requested = _smoothed_heat_window(ctx, heat, km, cfg)
    return jnp.stack((jnp.sum(requested, -1), jnp.sum(actual, -1),
                      cut[..., 0]), axis=-1)


#: FV3 namelist ``delt_max`` default (fv_arrays.F90:492, "limiter for
#: dissipative heating rate", K/s); dyn_core.F90:1773-1774 caps the
#: k >= 3 heating at ``abs(bdt)*delt_max``.
FV3_DELT_MAX = 1.0
#: closure "energy" only: the largest cooling one call may apply, as a
#: fraction of T (the closure's power law has no value at T + dT <= 0).
#: Not in the Fortran, whose line has no such limit; the cooling it holds
#: back is part of ``heat_limiter_removed``.
D_CON_ENERGY_MAX_COOLING_FRAC = 0.5


def del2_cubed_3d(ctx, q, km: int, *, cd: float, nmax: int):
    """``del2_cubed`` (dyn_core.F90:2793-2902) on a face-stacked
    ``(6, m_a, m_a, km)`` A-grid stack, duo lane.

    One ``mpp_update_domains`` (the lane's duo A-grid scalar exchange,
    :func:`exchange_scalar_stack`), then ``ntimes = min(3, nmax)``
    passes; pass ``n`` runs on the window extended by ``nt = ntimes - n``
    (the compute window on the last pass)::

        fx(i,j) = del6_v(i,j)*(q(i-1,j) - q(i,j))   i = is-nt..ie+1+nt
        fy(i,j) = del6_u(i,j)*(q(i,j-1) - q(i,j))   j = js-nt..je+1+nt
        q(i,j) += cd*rarea(i,j)*(fx(i,j)-fx(i+1,j)+fy(i,j)-fy(i,j+1))

    The tile-corner averaging is gated on ``.not. dg%is_initialized`` and
    ``copy_corners`` is a no-op on the duo grid, so neither runs.  NOT
    shared with ``grids.terrain_filter`` (fv_surf_map's
    ``del2_cubed_sphere``): that one uses the ``USE_SG``
    ``dy*sina_u*rdxc`` products (same quantity as ``del6_v``, different
    rounding), a host-side numpy exchange (not jit-able) and an
    exchange-every-pass schedule.
    """
    tab = _duo_tables(ctx)
    q = exchange_scalar_stack(q, tab, km)
    ng, n = ctx.ng, ctx.n
    ntimes = min(3, int(nmax))
    nb = batch_size(ctx)
    d6v = jnp.stack([jnp.asarray(ctx.gs6[t]["del6_v"]) for t in range(nb)])
    d6u = jnp.stack([jnp.asarray(ctx.gs6[t]["del6_u"]) for t in range(nb)])
    rarea = jnp.stack([jnp.asarray(ctx.gs6[t]["rarea"]) for t in range(nb)])
    for pas in range(1, ntimes + 1):
        nt = ntimes - pas
        lo, hi = ng - nt, ng + n + nt          # cells is-nt .. ie+nt
        cj = slice(lo, hi)
        ex = slice(lo, hi + 1)                 # edges is-nt .. ie+1+nt
        fx = d6v[:, ex, cj, None] * (q[:, lo - 1:hi, cj, :]
                                     - q[:, lo:hi + 1, cj, :])
        fy = d6u[:, cj, ex, None] * (q[:, cj, lo - 1:hi, :]
                                     - q[:, cj, lo:hi + 1, :])
        q = q.at[:, cj, cj, :].add(
            cd * rarea[:, cj, cj, None] * (fx[:, :-1] - fx[:, 1:]
                                           + fy[:, :, :-1] - fy[:, :, 1:]))
    return q


#: ``SWConfig.d_con_nh_closure`` selections (NH arm of
#: :func:`apply_dissipative_heating_3d`).
D_CON_NH_CLOSURES = ("fortran", "energy")


def validate_d_con_limiter_width_frac(name: str, w) -> None:
    """0 (the Fortran's hard limit) or a legal smoothing width no larger
    than 1: above 2 the two bands of :func:`clamp_c1_rel` overlap (it
    would return non-zero at 0 and exceed the bound)."""
    validate_smoothing_width(name, w)
    if w > 1.0:
        raise ValueError(f"{name} must be at most 1, got {w!r}")


def clamp_c1_rel(x, bound, width_frac: float):
    """``clip(x, -bound, bound)`` (``bound > 0``) as a C1 function (RULE 5):
    exactly ``x`` for ``|x| <= bound*(1 - width_frac/2)``, exactly
    ``+-bound`` beyond ``bound*(1 + width_frac/2)``, monotone and never
    outside ``[-bound, bound]`` (:func:`legoesm.core.smooth.smooth_min_c1`
    on ``x/bound``).  ``width_frac = 0`` is the hard clip; ``width_frac``
    in (0, 1] (see :func:`validate_d_con_limiter_width_frac`)."""
    if width_frac == 0:
        return jnp.clip(x, -bound, bound)
    y = x / bound
    c = bound * smooth_max_c1(smooth_min_c1(y, 1.0, width_frac), -1.0,
                              width_frac)
    # x itself (not bound*(x/bound)) wherever the limiter is not acting
    return jnp.where(jnp.abs(y) <= 1.0 - 0.5 * width_frac, x, c)


def apply_dissipative_heating_3d(ctx, state, heat, pkz, km: int, *, cfg,
                                 cp_air: float, bdt, hydrostatic: bool = True,
                                 akap=None):
    """dyn_core.F90:1754-1802.  Hydrostatic arm (:1757-1777): the accumulated
    ``heat_source`` (compute window, ``(6, n, n, km)``) is smoothed by
    :func:`del2_cubed_3d` (``cd = 0.20*da_min``, ``nf_ke = min(3,
    nord+1)``) and added to ``pt`` (theta_v here) on ``k <= n_con``::

        k < 3 :  pt += heat/(cp*delp*pkz)
        k >= 3:  pt += sign(min(|bdt|*delt_max, |heat/(cp*delp)|), .)/pkz

    ``n_con = km`` because ``vtdm4 > 1e-4`` (:323-324); this lane has no
    ``convert_ke`` / ``d2_bg_k1`` arm, so a deck with ``vtdm4 <= 1e-4``
    is refused.  ``delp`` and ``pkz`` are the post-loop values (the remap
    step's pkz), as in the Fortran.

    NON-hydrostatic arm (``hydrostatic=False``, :1779-1801; ``pkz`` is not
    read, ``akap`` is required), every level::

        delt = |bdt|*delt_max            (k = 1: 0.1*delt; k = 2: 0.5*delt)
        pkz  = exp(k1k*log(rdg*delp/delz*pt))      k1k = akap/(1 - akap)
        dtmp = heat/(cv_air*delp)                  cv_air = cp_air - rdgas
        pt  += sign(min(delt, |dtmp|), dtmp)/pkz

    and returns ``(state, pkz, heat_limiter_removed)``: the pre-heating
    ``pkz`` the Fortran stores, and per column ``(6, n, n)`` the heat the
    limiter withheld, ``sum_k (heat - cv_air*delp*limited dtmp)``
    [Pa m2/s2; /g = J/m2] -- energy the damping removed that is NOT
    returned (RULE 0: a known non-conserving path, zero while the limiter
    does not bind).

    KNOWN DIFFERENCES from the Fortran, NH arm:

    * limiter (RULE 5): ``sign(min(delt, |dtmp|), dtmp)`` is ported as
      :func:`clamp_c1_rel` of width ``cfg.d_con_limiter_width_frac``
      (0.1): identical while ``|dtmp| <= 0.95*delt``, at most
      ``delt*width/8`` inside the hard value in the band.
      ``d_con_limiter_width_frac = 0`` is the Fortran's hard limit.
    * ``cfg.d_con_nh_closure`` (must be chosen, no default):
      ``"fortran"`` is the line above.  Because the NH ``pkz`` is a
      function of ``pt`` at fixed ``delp``/``delz`` (``T = pt*pkz ~
      pt**(cp/cv)``), that line warms T by ``(cp/cv)*dtmp`` to first
      order, i.e. deposits ``cp/cv = 1.4`` times the heat it was given.
      MEASURED 2026-12-10, C192 L64, 3 h from ERA5, double precision,
      global energy rate: heating off -0.532, ``"energy"`` -0.261,
      ``"fortran"`` -0.153 W/m2 (heat returned 0.271 vs 0.379 = 1.40x).
      ``"energy"`` instead sets ``pt *= (1 + dtmp/T)**(cv/cp)``, which
      warms T by exactly the limited ``dtmp``, so ``cv_air*dT*delp``
      equals the heat to round-off.  A cooling beyond
      ``D_CON_ENERGY_MAX_COOLING_FRAC`` of T (possible only for
      |bdt|*delt_max of that size) is held there and the rest reported
      as withheld.
    * the w-damping part of ``heat`` is per level here (each level's
      d_sw6 reads that level's d_sw2 heat, as in single-loop FV3); the
      split-loop Fortran this lane's oracle was built from shares ONE 2-D
      ``heat_s`` workspace between its d_sw2 and d_sw6 level loops
      (dyn_core.F90:914-966, :1218-1260), so a level does not read its
      own w heat there.
    * ``heat_limiter_removed`` (``(6, n, n, 2)``: net and sum over levels
      of the magnitudes, Pa m2/s2) covers this call;
      ``fv_dynamics_step`` sums it over the step's remap cycles.
    """
    if not hydrostatic:
        return _apply_dissipative_heating_nh(ctx, state, heat, km, cfg=cfg,
                                             cp_air=cp_air, bdt=bdt,
                                             akap=akap)
    from legoesm.core.fv3_duo_stepper import SWConfig
    if not isinstance(cfg, SWConfig):
        raise TypeError("apply_dissipative_heating_3d: cfg must be the "
                        "SWConfig deck that produced the heat")
    if not cfg.damp_v > 1.0e-4:
        raise NotImplementedError(
            "apply_dissipative_heating_3d: n_con needs vtdm4 > 1e-4 "
            "(dyn_core.F90:323-333's d2_bg_k1/k2 arms are not ported)")
    ng, n = ctx.ng, ctx.n
    w = slice(ng, ng + n)
    hw = _smoothed_heat_window(ctx, heat, km, cfg)
    delp = state["delp"][:, w, w, :]
    pkz = jnp.asarray(pkz)
    if pkz.shape != hw.shape:
        raise ValueError(f"apply_dissipative_heating_3d: pkz shape "
                         f"{pkz.shape} != heat window {hw.shape}")
    lim = jnp.abs(bdt) * FV3_DELT_MAX
    # k < 3: heat/(cp_air*delp*pkz), the Fortran's own grouping; k >= 3:
    # sign(min(lim, |dtmp|), dtmp)/pkz == clip(dtmp, -lim, lim)/pkz, clip
    # keeping the identity derivative at dtmp = 0 (sign() would zero it)
    top = hw / (cp_air * delp * pkz)
    low = jnp.clip(hw / (cp_air * delp), -lim, lim) / pkz
    pt = state["pt"].at[:, w, w, :].add(
        jnp.where(jnp.arange(km) < 2, top, low))
    return {**state, "pt": pt}


def _smoothed_heat_window(ctx, heat, km: int, cfg):
    """dyn_core.F90:1755-1756: ``del2_cubed`` on the accumulated heat
    (``cd = 0.20*da_min``, ``nf_ke = min(3, nord+1)``), compute window."""
    ng, n = ctx.ng, ctx.n
    nb = batch_size(ctx)
    m_a = n + 2 * ng
    w = slice(ng, ng + n)
    # gridstruct%da_min is the GLOBAL minimum cell area
    da_min = min(float(ctx.flags6[t].da_min) for t in range(nb))
    q = jnp.zeros((nb, m_a, m_a, km), heat.dtype).at[:, w, w, :].set(heat)
    q = del2_cubed_3d(ctx, q, km, cd=0.20 * da_min,
                      nmax=min(3, cfg.nord + 1))
    return q[:, w, w, :]


def _apply_dissipative_heating_nh(ctx, state, heat, km: int, *, cfg, cp_air,
                                  bdt, akap):
    from legoesm.core.fv3_duo_stepper import SWConfig
    if not isinstance(cfg, SWConfig):
        raise TypeError("apply_dissipative_heating_3d: cfg must be the "
                        "SWConfig deck that produced the heat")
    if not cfg.damp_v > 1.0e-4:
        raise NotImplementedError(
            "apply_dissipative_heating_3d: n_con needs vtdm4 > 1e-4 "
            "(dyn_core.F90:323-333's d2_bg_k1/k2 arms are not ported)")
    if cfg.d_con_nh_closure not in D_CON_NH_CLOSURES:
        raise ValueError(
            f"d_con > 0 on the non-hydrostatic arm needs d_con_nh_closure in "
            f"{D_CON_NH_CLOSURES}, got {cfg.d_con_nh_closure!r}")
    validate_d_con_limiter_width_frac("d_con_limiter_width_frac",
                                      cfg.d_con_limiter_width_frac)
    if akap is None:
        raise ValueError("apply_dissipative_heating_3d: the NH arm needs akap")
    ng, n = ctx.ng, ctx.n
    w = slice(ng, ng + n)
    hw = _smoothed_heat_window(ctx, heat, km, cfg)
    delp = state["delp"][:, w, w, :]
    delz = jnp.asarray(state["delz"])
    ptw = state["pt"][:, w, w, :]
    if delz.shape != hw.shape:
        raise ValueError(f"apply_dissipative_heating_3d: delz shape "
                         f"{delz.shape} != heat window {hw.shape}")
    rdgas = akap * cp_air
    cv_air = cp_air - rdgas                                  # :255
    k1k = akap / (1.0 - akap)                                # :265
    rdg = -rdgas / FV3_GRAV                                  # :254
    pkz = jnp.exp(k1k * jnp.log(rdg * delp / delz * ptw))    # :1791
    # :1784-1787, a static per-level profile (level index, not state)
    fac = np.ones(km)
    fac[:2] = (0.1, 0.5)[:min(km, 2)]
    delt = jnp.abs(bdt) * FV3_DELT_MAX * jnp.asarray(fac, hw.dtype)
    dtmp = hw / (cv_air * delp)                              # :1795
    dlim = clamp_c1_rel(dtmp, delt, cfg.d_con_limiter_width_frac)
    if cfg.d_con_nh_closure == "fortran":
        pt_new = ptw + dlim / pkz                            # :1796
    else:
        # cooling held to D_CON_ENERGY_MAX_COOLING_FRAC of T (C1, same
        # relative width); exactly dlim above the band
        tw = ptw * pkz
        wf = cfg.d_con_limiter_width_frac
        y = dlim / (D_CON_ENERGY_MAX_COOLING_FRAC * tw)
        dlim = jnp.where(
            y >= -1.0 + 0.5 * wf, dlim,
            D_CON_ENERGY_MAX_COOLING_FRAC * tw * smooth_max_c1(y, -1.0, wf))
        # T = pt*pkz and pkz ~ pt**k1k at fixed delp, delz: this warms T
        # by exactly dlim (1 - akap = cv/cp)
        pt_new = ptw * (1.0 + dlim / tw) ** (1.0 - akap)
    # withheld heat per column, [net, sum of |.|]: levels of opposite sign
    # cancel in the net, never in the second; exactly 0 where dlim is dtmp
    cut = cv_air * delp * (dtmp - dlim)
    heat_cut = jnp.stack([jnp.sum(cut, axis=-1),
                          jnp.sum(jnp.abs(cut), axis=-1)], axis=-1)
    pt = state["pt"].at[:, w, w, :].set(pt_new)
    return {**state, "pt": pt}, pkz, heat_cut


def make_acoustic_loop_3d_jit(ctx, km, *, n_split, ptop, akap, cp_air,
                              cfg=None, check_state=False,
                              remap_follows=False, hydrostatic=True,
                              use_logp=False, p_fac=0.05, a_imp=1.0,
                              beta: float = 0.0):
    """jit factory for acoustic_loop_3d (one per public routine).

    STATIC, captured here (a change recompiles): ctx, km, n_split (a
    Python trip count and scan length -- never traceable), cfg, and the
    Python-branch selectors remap_follows / hydrostatic / use_logp.
    The hydrostatic=False carry is built inside acoustic_loop_3d from
    the closed-over ctx when nh is None, or threaded in as a traced
    dict when it is given.

    DYNAMIC, keyword arguments of the returned callable (C3/D4):
    state, dt_atmos (a new time step must not recompile this phase),
    nh, flux_cap, dp0, ptop, akap, cp_air, p_fac, a_imp.  The five
    physics scalars stay dynamic because no landed callee branches on
    them in Python (R12).  No donate_argnums (R3); the f64 gate runs
    once here on static dtypes, not per call.
    """
    # (see the note in acoustic_loop_3d: the f64 gate runs on the
    # arrays inside the sub-step, not on the context object.)
    require_no_remap_needed(km, remap_follows=remap_follows)
    if n_split < 1:
        raise ValueError(f"n_split must be >= 1, got {n_split}")
    if check_state:
        # The loop is jitted by construction here, so asking for the
        # data-dependent per-sub-step validation must RAISE, not
        # silently skip (C5/D3).
        raise ValueError(
            "make_acoustic_loop_3d_jit: check_state=True cannot run "
            "jitted (data-dependent, the spec's `validate`); call the "
            "eager acoustic_loop_3d with check_state=True instead")

    # ptop/akap/cp_air/p_fac/a_imp are BAKED IN, not traced.  The first
    # draft took them as arguments of the jitted closure, which makes
    # them Tracers -- and the D-grid pressure phase REFUSES a traced
    # ptop/akap/cp_air by design (its C5-style screen), so the closure
    # could not have traced at all.  Deck constants are static (C3);
    # only the state and dt_atmos are dynamic, which is what keeps a new
    # outer time step from recompiling the loop.
    def _loop(state, dt_atmos, *, nh=None, flux_cap=None, dp0=None):
        return acoustic_loop_3d(
            ctx, state, dt_atmos, km, n_split=n_split, ptop=ptop,
            akap=akap, cp_air=cp_air, cfg=cfg, check_state=False,
            remap_follows=remap_follows, hydrostatic=hydrostatic, nh=nh,
            p_fac=p_fac, a_imp=a_imp, dp0=dp0, use_logp=use_logp,
            flux_cap=flux_cap, beta=beta)

    return jax.jit(_loop)
