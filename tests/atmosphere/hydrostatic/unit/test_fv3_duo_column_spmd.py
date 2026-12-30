"""M7: the FV3 duo COLUMN model on the closed lane's SPMD layouts, on 24
virtual CPU devices.  Run ALONE (the device count must be set before jax
is imported)::

    XLA_FLAGS=--xla_force_host_platform_device_count=24 pytest this_file

Every identity is against the SAME column model built on one device:
the FACE layout (6 devices, ``step_out_shardings = P("face")``) and the
WINDOW layout (kt=2, 24 devices, the window SPMD tests' certified pad)
stepped with a state-dependent synthetic physics (winds, heating, a
humidity sink and a cloud tendency that drives the positivity borrow
every step).  Claims B1-B4 of fv3_duo_gaps/q_review/m7_design.md: B1
(dynamics bitwise under the layout) was REFUTED by measurement (see
``REL`` below), so every identity is asserted at the closed lane's own
multi-process parity gate, 1e-11 of peak, and a leaf that differs names
itself with its number.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("XLA_FLAGS",
                      "--xla_force_host_platform_device_count=24")
jax = pytest.importorskip("jax")
jnp = jax.numpy
jax.config.update("jax_enable_x64", True)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from legoesm.core.state import HydrostaticTendencies  # noqa: E402

N, NG, KM, KT, PAD = 24, 3, 5, 2, 4
DT = 300.0
N_STEPS = 4
TAU = 6.0 * 3600.0


@pytest.fixture(scope="module")
def grid():
    if jax.device_count() < 6 * KT * KT:
        pytest.skip(f"need {6 * KT * KT} devices (XLA_FLAGS "
                    f"--xla_force_host_platform_device_count)")
    from legoesm.grids.factory import create_fv3_duo_grid
    return create_fv3_duo_grid(N, NG)


def _cfg():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig
    return FV3DuoConfig(km=KM, hydrostatic=True, moist=True)


def _column(dyn):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import (
        FV3DuoColumnModel)
    return FV3DuoColumnModel(dyn)


def _plain(grid):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoDynamicsModel)
    return _column(FV3DuoDynamicsModel(grid, _cfg()))


def _faces_model(grid):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoDynamicsModel)
    mesh = Mesh(np.array(jax.devices()[:6]), ("face",))
    return _column(FV3DuoDynamicsModel(
        grid, _cfg(), step_spmd_mesh=mesh,
        step_out_shardings=NamedSharding(mesh, P("face")),
        step_face_batched=True))


def _windows_model(grid):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoDynamicsModel)
    mesh = Mesh(np.array(jax.devices()[:6 * KT * KT]).reshape(6, KT, KT),
                ("face", "tile_i", "tile_j"))
    return _column(FV3DuoDynamicsModel(
        grid, _cfg(), step_spmd_mesh=mesh, step_windows=(KT, PAD),
        step_face_batched=True))


def _ic(model):
    """The DCMIP16 IC with a dash of cloud so the positivity stage has
    something to borrow against once the sink drives it negative."""
    b = model.dyn.dcmip16_initial_state(do_pert=True, n_tracers=3)
    ci = slice(NG, NG + N)
    q = [jnp.asarray(x) for x in b["q"]]
    q[1] = q[1].at[:, ci, ci].set(2e-7)
    return {**b, "q": q}


def _physics(state, mesh, coord, phys_state=None, forcing=None):
    """State-dependent, column-local, deterministic: Rayleigh winds,
    Newtonian heating towards a latitude profile, a humidity sink and
    a cloud sink larger than the cloud itself (negatives every step)."""
    lat = jnp.asarray(mesh.latCell)[:, None]
    T_ref = 250.0 + 40.0 * jnp.cos(lat) ** 2
    z = jnp.zeros_like(state.p_s.data)
    fld = lambda like, d, nm: like.replace(data=d, name=nm)  # noqa: E731
    return HydrostaticTendencies(
        du_dt=fld(state.u, -state.u.data / TAU, "du_dt"),
        dv_dt=fld(state.v, -state.v.data / TAU, "dv_dt"),
        dT_dt=fld(state.T, (T_ref - state.T.data) / TAU, "dT_dt"),
        dp_s_dt=fld(state.p_s, z, "dp_s"),
        dphis_dt=fld(state.phis, z, "dphis"),
        tracer_tendencies={
            "q_v": fld(state.tracers["q_v"],
                       -state.tracers["q_v"].data / TAU, "dq_v"),
            "q_c": fld(state.tracers["q_c"],
                       -jnp.full_like(state.tracers["q_c"].data, 1e-9),
                       "dq_c")})


def _run(model, n_steps, bundle=None):
    st = model.from_bundle(_ic(model) if bundle is None else bundle)
    for _ in range(n_steps):
        st = model.step(st, DT, physics_fn=_physics)
    return st


def _host_faces(model, state):
    return model.to_flat(model.to_bundle(state))


# The closed lane's sharded dynamics step is NOT bitwise with one device:
# MEASURED 2026-10-04 (job 10201205), dynamics only, 4 steps C24 km5:
# column u max |d| 8.3e-14 (faces) / 4.8e-14 (windows) of peak 20.6 m/s,
# i.e. the GSPMD-partitioned HLO fuses differently.  With physics the
# numbers are the same class (8.9e-14 / 5.5e-14), so the column seam adds
# nothing the dynamics did not already carry.  The gate is therefore the
# closed lane's own multi-process parity gate, 1e-11 of each leaf's peak
# (fv3duo_driver_hs_mp_parity.sbatch REL_PEAK_MAX), not bitwise.
REL = 1e-11
# TRACERS: a LIMITER-BRANCH flip, not rounding.  MEASURED (probe
# scripts/tmp/_m7_tracer_diff_probe.py, job 10201329, dynamics only,
# C24 km5, faces / windows vs one device): step 1 delp*q_c differs by
# 6e-18 (3e-15 of peak, 0 cells above 1e-16); at step 2 it jumps to
# 1.6e-13 / 4.8e-14 (8e-11 / 2.4e-11 of peak) in 36 / 10 of 17280 cells
# and then DECAYS (7.3e-11 at step 8, 34 cells): the 1e-14 wind
# difference flipped a monotonicity-limiter branch in a few cells once,
# at flux magnitude, and the scheme diffused it.  u/pt/delp stay at
# 1e-14 of peak throughout.  Gate for the mass-weighted tracers: 1e-9
# of peak -- a real seam defect (a dropped tendency, a wrong slot, a
# permuted column) is 1e-6 and up.
REL_TRACER = 1e-9


def _close(x, y, label, rel=REL):
    x, y = np.asarray(x), np.asarray(y)
    peak = max(float(np.abs(y).max()), 1e-300)
    d = float(np.abs(x - y).max())
    assert d <= rel * peak, (
        f"{label} differs, max |d| = {d:.3e} of peak {peak:.3e} "
        f"({d / peak:.2e} rel > {rel:.0e})")


def _assert_columns_equal(a, b, label, rel=REL):
    """The column leaves the driver sees; tracers are gated on the faces
    (mass-weighted, below), the columns being a slice of the same."""
    for nm in ("u", "v", "T", "p_s"):
        _close(getattr(a, nm).data, getattr(b, nm).data,
               f"{label}: column {nm}", rel)
    assert set(a.tracers) == set(b.tracers)


def _assert_faces_equal(a, b, label, rel=REL):
    ci = slice(NG, NG + N)
    ce = slice(NG, NG + N + 1)
    win = {"u": (slice(None), ci, ce), "v": (slice(None), ce, ci)}
    for k in ("u", "v", "pt", "delp"):
        w = win.get(k, (slice(None), ci, ci))
        _close(np.asarray(a["state"][k])[w], np.asarray(b["state"][k])[w],
               f"{label}: state {k}", rel)
    for k in a["press"]:
        _close(a["press"][k], b["press"][k], f"{label}: press {k}", rel)
    # tracers MASS-weighted (delp*q, what the dycore transports): a 2e-7
    # mixing ratio differed by 1.6e-17 absolute between layouts (job
    # 10201234) -- one ulp of delp*q, 8e-11 of the mixing ratio's peak
    dpa = np.asarray(a["state"]["delp"])[:, ci, ci]
    dpb = np.asarray(b["state"]["delp"])[:, ci, ci]
    for i, (x, y) in enumerate(zip(a["q"], b["q"])):
        _close(dpa * np.asarray(x)[:, ci, ci], dpb * np.asarray(y)[:, ci, ci],
               f"{label}: delp*q{i}",
               rel if rel == 0.0 else max(rel, REL_TRACER))


@pytest.fixture(scope="module")
def reference(grid):
    model = _plain(grid)
    st = _run(model, N_STEPS)
    return model, st, _host_faces(model, st)


def test_the_physics_moves_the_state_and_drives_the_borrow(grid, reference):
    """Non-vacuity: every column leaf moved, and the cloud sink produced
    negatives the positivity stage had to repair (q_c stays >= 0)."""
    model, st, faces = reference
    ic = _ic(model)
    st0 = model.from_bundle(ic)
    for nm in ("u", "v", "T", "p_s"):
        assert np.abs(np.asarray(getattr(st, nm).data)
                      - np.asarray(getattr(st0, nm).data)).max() > 0.0, nm
    qc = np.asarray(st.tracers["q_c"].data)
    assert qc.min() >= 0.0
    assert qc.max() < 2e-7           # the sink acted
    assert qc.min() == 0.0           # ... and the floor/borrow bound


@pytest.mark.parametrize("build", [_faces_model, _windows_model],
                         ids=["faces", "windows"])
def test_dynamics_only_on_the_layout_is_within_the_parity_gate(grid, build):
    """B1 in isolation: physics_fn=None (dynamics + the positivity stage),
    the layout vs one device, at the parity gate; a difference here is the
    closed lane's own sharded-step class, not the column seam's."""
    plain = _plain(grid)
    ref = plain.from_bundle(_ic(plain))
    model = build(grid)
    st = model.from_bundle(_ic(model))
    for _ in range(N_STEPS):
        ref = plain.step(ref, DT)
        st = model.step(st, DT)
    _assert_columns_equal(st, ref, f"{build.__name__} dynamics-only")
    _assert_faces_equal(_host_faces(model, st), _host_faces(plain, ref),
                        f"{build.__name__} dynamics-only")


def test_face_layout_is_the_single_device_lane_within_the_gate(grid, reference):
    _, ref_st, ref_faces = reference
    model = _faces_model(grid)
    st = _run(model, N_STEPS)
    # the band sharding took effect (not a silently replicated physics)
    assert st.u.data.sharding.is_equivalent_to(model._col_sharding, 2)
    assert st.native["state"]["pt"].sharding.is_equivalent_to(
        model.step_out_shardings, 4)
    _assert_columns_equal(st, ref_st, "face layout")
    _assert_faces_equal(_host_faces(model, st), ref_faces, "face layout")


def test_window_layout_is_the_single_device_lane_within_the_gate(grid, reference):
    _, ref_st, ref_faces = reference
    model = _windows_model(grid)
    assert model.window_layout is not None and model.window_layout.nb == 24
    st = _run(model, N_STEPS)
    assert st.u.data.sharding.is_equivalent_to(model._col_sharding, 2)
    assert int(st.native["state"]["pt"].shape[0]) == 24
    _assert_columns_equal(st, ref_st, "window layout")
    _assert_faces_equal(_host_faces(model, st), ref_faces, "window layout")


@pytest.mark.parametrize("build", [_faces_model, _windows_model],
                         ids=["faces", "windows"])
def test_restart_across_layouts_is_within_the_gate(grid, reference, build):
    """A host six-face bundle written by one layout resumes on another
    (and on one device) and lands on the uninterrupted run at the gate --
    the checkpoint file is layout-free (G3 at the model level)."""
    _, ref_st, ref_faces = reference
    a = build(grid)
    st_a = _run(a, 2)
    host = _host_faces(a, st_a)
    # the checkpoint writer's input: HOST arrays under windows (to_flat is a
    # host scatter), fully addressable arrays on the face layout (identity)
    for v in host["state"].values():
        if build is _windows_model:
            assert type(v) is np.ndarray, type(v)
        else:
            assert not isinstance(v, jax.Array) or v.is_fully_addressable
    plain = _plain(grid)
    st_p = _run(plain, N_STEPS - 2, bundle=host)
    _assert_columns_equal(st_p, ref_st, f"{build.__name__} -> one device")
    # and the other way: one device -> this layout
    p1 = _plain(grid)
    st_1 = _run(p1, 2)
    b = build(grid)
    st_b = _run(b, N_STEPS - 2, bundle=_host_faces(p1, st_1))
    _assert_faces_equal(_host_faces(b, st_b), ref_faces,
                        f"one device -> {build.__name__}")


def test_column_edits_write_back_on_the_window_layout(grid):
    """The driver's post-step T / tracer edit reaches the window bundle
    (the write-back scatters to faces and gathers back)."""
    model = _windows_model(grid)
    st = _run(model, 1)
    T_new = st.T.replace(data=st.T.data + 1.0)
    edited = st._replace(T=T_new)
    bundle = model.to_bundle(edited)
    faces = model.to_flat(bundle)
    ci = slice(NG, NG + N)
    before = np.asarray(model.to_flat(st.native)["state"]["pt"])[:, ci, ci]
    after = np.asarray(faces["state"]["pt"])[:, ci, ci]
    assert np.array_equal(after, before + 1.0)


def test_kt1_windows_are_refused(grid):
    from types import SimpleNamespace
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import (
        FV3DuoColumnModel)
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoDynamicsModel)
    dyn = FV3DuoDynamicsModel(grid, _cfg())
    dyn.window_layout = SimpleNamespace(nb=6)
    with pytest.raises(NotImplementedError, match="kt=1"):
        FV3DuoColumnModel(dyn)


# ---------------------------------------------------------------------
# the DRIVER on the window layout (S2/S3): the factory's shared layout
# policy, the checkpoint seam, the restart and the terrain rewrap
# ---------------------------------------------------------------------

# C24: on C12 a (nb, W, W, nq*km=15) tracer stack is AMBIGUOUS to the
# window layout's horizontal-extent rule (15+1 lies in [n, m_a+1] = [12, 19]),
# a pre-existing window-lane limit (fv3_duo_windows.horizontal_axes); C24
# km5 with three tracers is the window SPMD tests' own certified shape.
DN, DKM, DDT = 24, 5, 1920.0


def _driver_cfg(out_dir, *, windows, **over):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    dyc = dict(model_type="hydrostatic", discretization="fv3_duo",
               dt=over.pop("dt", DDT),
               column_lane=over.pop("column_lane", True))
    # the energy fixer (F15) runs on the column lane; the closed lane does not
    # run it and refuses True, so its reference runs opt out explicitly
    dyc["energy_fixer"] = over.pop("energy_fixer", dyc["column_lane"])
    if windows:
        dyc.update(fv3_duo_windows=2, fv3_duo_window_pad=4)
    base = dict(
        grid=GridConfig(grid_type="cubed_sphere", resolution=DN, nlev=DKM),
        dycore=DycoreConfig(**dyc), days=over.pop("days", 1),
        radiation="none", convection="none", microphysics="none",
        turbulence="none", gravity_wave_drag="none", precision="fp64",
        output=OutputConfig(diag_days=0,
                            checkpoint_days=over.pop("checkpoint_days", 0),
                            output_dir=str(out_dir)))
    base.update(over)
    return ExperimentConfig(**base)


def _driver(out_dir, *, windows, run=True, **over):
    from legoesm.driver.model_driver import ModelDriver
    out_dir.mkdir(parents=True, exist_ok=True)
    drv = ModelDriver(_driver_cfg(out_dir, windows=windows, **over),
                      output_dir=out_dir)
    drv.setup()
    if run:
        assert drv.run() == "COMPLETED"
    return drv


def _driver_faces(drv):
    return drv.model.to_flat(drv.model.to_bundle(drv.state))


def _assert_driver_faces_close(a, b, label, n=DN, ng=3, rel=REL,
                               rel_tracer=REL_TRACER):
    ci, ce = slice(ng, ng + n), slice(ng, ng + n + 1)
    win = {"u": (slice(None), ci, ce), "v": (slice(None), ce, ci)}
    for k in ("u", "v", "pt", "delp"):
        w = win.get(k, (slice(None), ci, ci))
        _close(np.asarray(a["state"][k])[w], np.asarray(b["state"][k])[w],
               f"{label}: state {k}", rel)
    _close(a["press"]["ps"], b["press"]["ps"], f"{label}: ps", rel)
    dpa = np.asarray(a["state"]["delp"])[:, ci, ci]
    dpb = np.asarray(b["state"]["delp"])[:, ci, ci]
    for i, (x, y) in enumerate(zip(a["q"], b["q"])):
        _close(dpa * np.asarray(x)[:, ci, ci], dpb * np.asarray(y)[:, ci, ci],
               f"{label}: delp*q{i}",
               rel if rel == 0.0 else max(rel, rel_tracer))


# ONE step of two layouts from the SAME state: round-off and nothing else.
# MEASURED on 1d002ab35a, Kessler deck below (the driver's CFL limit makes
# its 1920 s 300 s: 288 steps a day), from 16 states of the day:
# at most 7.4e-14 of peak (cloud water; the winds never above 1e-15).
REL_ONE_STEP = 1e-12
# Kessler parity is checked at every step from the window run's input.
# A 1e-15 temperature perturbation on one device can cross an FV3 transport
# switch and produce a day-end wind difference of about 9e-7 of the peak.


def _recording_driver(out_dir, *, replay=None, **over):
    """A finished run, its end state on the host and the arguments of its
    last step. Optionally compare every step with a single-device replay."""
    drv = _driver(out_dir, run=False, **over)
    step, last = drv.model.step, {}

    def recorded(state, dt, **kw):
        start = drv.model.to_bundle(state)
        number = last.get("number", 0) + 1
        last.update(start=start, dt=dt, kw=kw, number=number)
        if replay is None:
            return step(state, dt, **kw)
        faces = _host_tree(drv.model.to_flat(start))
        other = replay.step(replay.from_bundle(faces), dt, **kw)
        end = step(state, dt, **kw)
        _assert_driver_faces_close(
            drv.model.to_flat(drv.model.to_bundle(end)),
            replay.to_flat(replay.to_bundle(other)),
            f"Kessler step {number}, windows vs one device", rel_tracer=REL)
        return end
    drv.model.step = recorded
    assert drv.run() == "COMPLETED"
    drv.model.step = step
    return drv, _host_tree(_driver_faces(drv)), last


@pytest.mark.parametrize("phys", [{}, {"microphysics": "kessler"}],
                         ids=["dry", "kessler"])
def test_driver_column_lane_on_windows_is_the_single_device_run(tmp_path, phys):
    """Compare the MPAS column lane on 24 devices (kt=2 pad=4) and one.
    Check the last step from the same state to round-off in both cases.
    For dry dynamics, also compare the free-run day endpoints. For Kessler,
    replay every window step on one device from the same input.
    """
    one, one_end, one_last = _recording_driver(tmp_path / "one", windows=False, **phys)
    assert one.model.window_layout is None
    win, win_end, win_last = _recording_driver(
        tmp_path / "win", windows=True, replay=one.model if phys else None, **phys)
    assert win.model.window_layout is not None
    assert win.model.window_layout.nb == 24
    assert win.model.step_out_shardings is not None
    start = _host_tree(one.model.to_flat(one_last["start"]))
    if phys:                # the step under test rains
        assert win_last["number"] == 288
        assert np.abs(np.asarray(start["q"][2])).max() > 1e-6
    ends = [d.model.to_flat(d.model.to_bundle(d.model.step(
        d.model.from_bundle(start), last["dt"], **last["kw"])))
        for d, last in ((win, win_last), (one, one_last))]
    _assert_driver_faces_close(*ends, f"one step, windows vs one device "
                               f"({phys})", rel=REL_ONE_STEP,
                               rel_tracer=REL_ONE_STEP)
    # the dry gate is the CLOSED lane's own windows-vs-one-device difference on
    # this deck (MEASURED 7.5e-11 of peak after a day at C24: the sharded
    # dynamics' class, not the column seam's), x10 -- the column seam must
    # add nothing to it.  The FV3-rules damping deck (user decision
    # 2026-11-27: nord_v=min(2,nord)=1, vtdm4=d4_bg/3 instead of del-6 at
    # 0.12) damps the layout round-off less, so the Kessler closed-lane
    # reference grew to 1.66e-9 (measured); its sanity bound is 1e-8.
    c_win = _driver(tmp_path / "c_win", windows=True,
                    column_lane=False, **phys)
    c_one = _driver(tmp_path / "c_one", windows=False,
                    column_lane=False, **phys)
    ci = slice(3, 3 + DN)
    worst = 0.0
    for k in ("u", "v", "pt", "delp"):
        x = np.asarray(c_win.model.to_flat(c_win.state)["state"][k])[:, ci, ci]
        y = np.asarray(c_one.state["state"][k])[:, ci, ci]
        worst = max(worst, float(np.abs(x - y).max() / np.abs(y).max()))
    assert 0.0 < worst < 1e-8, worst       # the reference itself is bounded
    if not phys:
        _assert_driver_faces_close(
            win_end, one_end,
            f"driver windows vs one device (dry; closed lane's own {worst:.2e})",
            rel=max(REL, 10.0 * worst))
    # the run moved (not a vacuous identity on the IC)
    ic = win.model.to_flat(win.model.dyn.dcmip16_initial_state(do_pert=True))
    assert np.abs(np.asarray(win_end["state"]["pt"])
                  - np.asarray(ic["state"]["pt"])).max() > 0.0


# ---------------------------------------------------------------------
# restart across layouts.  The day-2 one-device-vs-window comparison on
# the production deck (beta 0.4) is NOT a restart test: replaying resumed
# step 60 (2026-11-30) showed the two layouts agree to 5.6e-16 on an
# IDENTICAL input, while their accumulated 2.7e-13 round-off difference
# straddles the switching surface of the reference hord_mt=6 PPM
# smoothness test (sw_core.F90 ytp_v ``3*|b0| < |bl-br|``, cell npy-2 of
# face 2 level 2: margin -5.3e-13 vs +1.4e-12) and flips it -> 1.35e-7
# in one step, 6.7e-8 at day 2.  Evidence: merge2 scratch replay/,
# codex rounds 3-4 (symmetryclean reference checked).  So the restart
# claims are split (codex+author vote D): the round trip, the first
# resumed step and the resumed day are asserted strictly; the day-2
# cross-layout number is a smoke bound on this deck and keeps its 1e-8
# gate on a deck pinned to beta=0.
# ---------------------------------------------------------------------

def _host_tree(tree):
    """A host COPY of every array leaf (None / structure kept)."""
    return jax.tree_util.tree_map(lambda a: np.array(a, copy=True), tree)


def _bitwise_mismatches(x, y):
    """Every difference between two bundles: tree structure (keys, list
    lengths -- no zip truncation), then per leaf shape, dtype and bytes."""
    tx, ty = (jax.tree_util.tree_structure(x),
              jax.tree_util.tree_structure(y))
    if tx != ty:
        return [f"tree structure {tx} != {ty}"]
    out = []
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(x)[0],
                            jax.tree_util.tree_leaves(y)):
        a, b = np.asarray(a), np.asarray(b)
        name = jax.tree_util.keystr(path)
        if a.shape != b.shape or a.dtype != b.dtype:
            out.append(f"{name}: {a.shape}/{a.dtype} != {b.shape}/{b.dtype}")
        elif a.tobytes() != b.tobytes():
            out.append(f"{name}: bytes differ (max |d| "
                       f"{np.nanmax(np.abs(a - b)):.3e})")
    return out


def _rel_mismatches(x, y, rel):
    """Leaves of ``x`` farther than ``rel`` of ``y``'s peak; same coverage
    as ``_bitwise_mismatches`` (every leaf, halos included).  NaN and +-inf
    must sit in the same cells (same sign) on both sides; the error and
    the peak are taken over the finite cells; a leaf whose finite
    reference peak is zero must be exactly equal there."""
    if jax.tree_util.tree_structure(x) != jax.tree_util.tree_structure(y):
        return ["tree structure differs"]
    out = []
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(x)[0],
                            jax.tree_util.tree_leaves(y)):
        a, b = np.asarray(a), np.asarray(b)
        name = jax.tree_util.keystr(path)
        if a.shape != b.shape or a.dtype != b.dtype:
            out.append(f"{name}: shape/dtype"); continue
        if a.dtype.kind not in "fc":
            if not np.array_equal(a, b):
                out.append(f"{name}: non-float leaf differs")
            continue
        if not (np.array_equal(np.isnan(a), np.isnan(b))
                and np.array_equal(np.isposinf(a), np.isposinf(b))
                and np.array_equal(np.isneginf(a), np.isneginf(b))):
            out.append(f"{name}: non-finite masks differ"); continue
        fin = np.isfinite(b)
        d = float(np.abs(a[fin] - b[fin]).max(initial=0.0))
        pk = float(np.abs(b[fin]).max(initial=0.0))
        if (d != 0.0) if pk == 0.0 else (d > rel * pk):
            out.append(f"{name}: max |d| {d:.3e} of peak {pk:.3e}")
    return out


class _RestartProbe:
    """Test-local probes (pass-through, change nothing).  At every
    ``save_checkpoint`` call, BEFORE serialisation, the RAW live state: the
    native bundle as the model holds it (window-stacked on the window
    layout) and the driver's column T / tracers, host copies -- none of it
    through the writer's ``to_bundle`` / ``to_flat``.  At the ENTRY of the
    column steps numbered in ``counts`` (per model) the raw state the
    driver hands in, i.e. the state after the driver FINISHED the previous
    iteration (post-step edits included).  Every beta the FV3 model
    constructor resolves.  Every driver / model seen is kept alive so
    ``id`` keys cannot be reused."""

    def __init__(self, mp, counts):
        import legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics as fdyn
        from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import (
            FV3DuoColumnModel)
        from legoesm.driver.model_driver import ModelDriver
        self.saves, self.steps, self._n, self._keep = {}, {}, {}, []
        self.betas = []
        o_beta = fdyn.resolve_pgrad_beta

        def beta(config):
            b = o_beta(config)
            self.betas.append(b)
            return b
        mp.setattr(fdyn, "resolve_pgrad_beta", beta)
        self.counts = set(counts)
        probe, o_save, o_step = self, ModelDriver.save_checkpoint, \
            FV3DuoColumnModel.step

        def save(drv, step, day):
            m, st = drv.model, drv.state
            if not isinstance(m, FV3DuoColumnModel):
                return o_save(drv, step, day)      # not a restart probe
            probe._keep.append(drv)
            probe.saves.setdefault(id(drv), []).append(dict(
                step=int(step), day=float(day), lay=m.window_layout,
                native=_host_tree(st.native), cols=_column_leaves(st),
                names=tuple(m.tracer_names)))
            return o_save(drv, step, day)

        def step(m, state, dt, *a, **k):
            probe._keep.append(m)
            n = probe._n[id(m)] = probe._n.get(id(m), 0) + 1
            if n in probe.counts:
                probe.steps.setdefault(id(m), {})[n] = (
                    _owned_faces(m.window_layout, _host_tree(state.native)),
                    _column_leaves(state))
            return o_step(m, state, dt, *a, **k)
        mp.setattr(ModelDriver, "save_checkpoint", save)
        mp.setattr(FV3DuoColumnModel, "step", step)


def _column_leaves(st):
    """The raw column fields of a column state (host copies), tracers in
    sorted-key order so an extra or missing entry changes the tree."""
    return {"u": np.array(st.u.data, copy=True),
            "v": np.array(st.v.data, copy=True),
            "T": np.array(st.T.data, copy=True),
            "p_s": np.array(st.p_s.data, copy=True),
            "tracers": {nm: np.array(st.tracers[nm].data, copy=True)
                        for nm in sorted(st.tracers)}}


def _owned_faces(lay, tree):
    """Window-stacked native bundle -> six faces by the layout primitive
    alone (``scatter_owned``: each face cell from its owner window);
    identity copy on the face layouts (``lay`` None)."""
    from legoesm.grids.fv3_duo_windows import horizontal_axes, scatter_owned

    def own(a):
        if (lay is not None and hasattr(a, "ndim")
                and horizontal_axes(lay, a.shape, lay.nb) is not None):
            return scatter_owned(lay, np.asarray(a), np)
        return np.array(a, copy=True)
    return jax.tree_util.tree_map(own, tree)


def _view_mismatches(faces, cols, names, n=DN, ng=3):
    """The column fields as a VIEW of a six-face bundle: ``T`` and every
    tracer must be the bundle's compute window, bitwise (a driver edit not
    yet written back into the native bundle would show here)."""
    ci = slice(ng, ng + n)
    sh = lambda a: a[:, ci, ci].reshape((6 * n * n,) + a.shape[3:])  # noqa: E731
    got = [sh(np.asarray(faces["state"]["pt"]))] + [
        sh(np.asarray(faces["q"][i])) for i in range(len(names))]
    want = [cols["T"]] + [cols["tracers"][nm] for nm in names]
    assert sorted(cols["tracers"]) == sorted(names)
    return _bitwise_mismatches(got, want)


@pytest.fixture(scope="module")
def restart_window_run(tmp_path_factory):
    """The uninterrupted 2-day window run (Kessler, checkpoint each day),
    shared by the restart tests, with the restart probe installed for the
    rest of the module."""
    with pytest.MonkeyPatch.context() as mp:
        root = tmp_path_factory.mktemp("restart")
        # counts: the state after the first resumed iteration enters the
        # window run's step N+2 (N = steps per day, 288 at the CFL dt of
        # 300 s) and a resumed run's step 2; recorded for every model,
        # read selectively below
        probe = _RestartProbe(mp, counts=(2, 290))
        a = _driver(root / "a", windows=True, days=2, checkpoint_days=1,
                    microphysics="kessler")
        mid = root / "a" / "checkpoint_day_0001.npz"
        assert mid.is_file()
        with np.load(mid) as d:
            assert str(d["_schema"]) == "fv3duo_ckpt_v1"
            assert d["state_pt"].shape[0] == 6    # six faces, not windows
            file_names = tuple(str(n) for n in d["fv3duo_tracer_names"])
        yield dict(root=root, probe=probe, a=a, mid=mid,
                   file_names=file_names, final=_driver_faces(a))


def _resume(root, name, *, windows, ckpt=None, seed=None, step=None,
            day=None, **over):
    """A 1-day continuation (checkpointing at its end): from ``ckpt``
    through the loader, or seeded with the host bundle ``seed`` at the
    given (step, day), bypassing the loader."""
    from legoesm.driver.model_driver import ModelDriver
    d = root / name
    d.mkdir()
    drv = ModelDriver(_driver_cfg(d, windows=windows, days=1,
                                  checkpoint_days=1, microphysics="kessler",
                                  **over), output_dir=d)
    drv.setup()
    if ckpt is not None:
        loaded = drv.load_checkpoint(ckpt)
    else:
        drv.state = drv.model.from_bundle(_host_tree(seed))
        loaded = (step, day)
    return drv, loaded


def test_driver_column_lane_restart_on_windows_is_bitwise(
        restart_window_run):
    """G3, same layout: a checkpoint written on the window layout (six host
    faces) resumes on the window layout BITWISE with the uninterrupted run
    (the SAME jitted programs from the same faces)."""
    r = restart_window_run
    b, (step, day) = _resume(r["root"], "b_win", windows=True, ckpt=r["mid"])
    assert (step, day) == (int(round(86400.0 / b.config.dycore.dt)), 1.0)
    assert b.run(start_step=step, start_day=day) == "COMPLETED"
    assert _bitwise_mismatches(_driver_faces(b), r["final"]) == []


def test_driver_column_lane_restart_on_one_device(restart_window_run):
    """G3 across layouts on the production deck (vote D): window
    checkpoint -> one device.  (1) the loaded state IS the live day-1
    window state, bitwise, with names / order / clock checked against
    independently known values; (2) the first resumed step is the window
    run's step within 1e-12 on every leaf; (3) the resumed day is BITWISE a
    one-device continuation seeded from the live snapshot WITHOUT the
    loader, and that comparison catches a planted tracer-slot swap and a
    one-step clock error; (4) day 2 vs the window run is a smoke bound."""
    r = restart_window_run
    a, probe = r["a"], r["probe"]
    n_beta = len(probe.betas)
    assert n_beta >= 1 and set(probe.betas) == {0.4}   # production deck
    dt = float(a.config.dycore.dt)
    n_day = int(round(86400.0 / dt))
    assert n_day * dt == 86400.0, dt
    assert n_day == 288      # the probe's capture counts (2, 290) assume it
    # -- the live day-1 window state (taken before serialisation) --------
    saves_a = probe.saves[id(a)]
    assert [(v["step"], v["day"]) for v in saves_a] == [(n_day, 1.0),
                                                        (2 * n_day, 2.0)]
    assert saves_a[0]["lay"] is a.model.window_layout is not None
    names = saves_a[0]["names"]
    assert names == tuple(a.model.tracer_names) == r["file_names"]
    # the raw native bundle, projected to faces by the layout primitive
    # alone; the live columns must be its view (no pending driver edit), so
    # the native bundle IS the whole restart state on this deck
    snap = _owned_faces(saves_a[0]["lay"], saves_a[0]["native"])
    assert len(snap["q"]) == len(names) == 3            # q_v, q_c, q_r
    assert _view_mismatches(snap, saves_a[0]["cols"], names) == []
    # -- (1) checkpoint round trip, bitwise -------------------------------
    b, (step, day) = _resume(r["root"], "b_one", windows=False,
                             ckpt=r["mid"])
    assert b.model.window_layout is None
    assert (step, day) == (n_day, 1.0)
    assert tuple(b.model.tracer_names) == names
    # the RAW loaded state: the native bundle and every column field
    # (tracer KEY SET included: _column_leaves keys by the raw mapping)
    assert _bitwise_mismatches(_host_tree(b.state.native), snap) == []
    assert _bitwise_mismatches(_column_leaves(b.state),
                               saves_a[0]["cols"]) == []
    assert b.run(start_step=step, start_day=day) == "COMPLETED"
    # -- (2) the first resumed iteration vs the window run's iteration N+1
    # (each the state the driver hands to the NEXT step: post-step edits in)
    first_b = probe.steps[id(b.model)][2]
    first_a = probe.steps[id(a.model)][n_day + 2]
    assert _rel_mismatches(first_b, first_a, 1e-12) == []   # native+cols
    # the active cells are finite (the column fields, and the compute
    # window of every native state leaf): matching non-finite values are
    # tolerated only in the native bundle's padding
    ci = slice(3, 3 + DN)
    assert all(np.isfinite(x).all()
               for x in jax.tree_util.tree_leaves((first_b[1], first_a[1])))
    assert all(np.isfinite(np.asarray(f["state"][k])[:, ci, ci]).all()
               for f in (first_b[0], first_a[0]) for k in f["state"])
    # -- (3) the resumed day vs a loader-free continuation, bitwise ---------
    # the end state is the one run() returns (after every post-step edit);
    # the clock is the stamp of the run's own end-of-day save
    end_b = ((probe.saves[id(b)][-1]["step"], probe.saves[id(b)][-1]["day"]),
             (_host_tree(b.state.native), _column_leaves(b.state)))
    assert end_b[0] == (2 * n_day, 2.0)

    def continuation(name, seed, step0, day0):
        c, _ = _resume(r["root"], name, windows=False, seed=seed,
                       step=step0, day=day0)
        assert c.run(start_step=step0, start_day=day0) == "COMPLETED"
        last = probe.saves[id(c)][-1]
        return ((last["step"], last["day"]),
                (_host_tree(c.state.native), _column_leaves(c.state)))

    def compare(end):
        out = [] if end[0] == end_b[0] else [f"clock {end[0]} != {end_b[0]}"]
        return out + _bitwise_mismatches(end[1], end_b[1])

    assert compare(continuation("c_seed", snap, n_day, 1.0)) == []
    # negative controls: the comparison must catch a restart defect
    swapped = {**snap, "q": [snap["q"][0], snap["q"][2], snap["q"][1]]}
    bad_slot = compare(continuation("c_slot", swapped, n_day, 1.0))
    assert any(m.startswith("[0]['q']") for m in bad_slot), bad_slot
    bad_clock = compare(continuation("c_clock", snap, n_day - 1,
                                     1.0 - dt / 86400.0))
    assert any(m.startswith("clock") for m in bad_clock), bad_clock
    # every model built here (b + three continuations) resolved beta 0.4
    assert len(probe.betas) >= n_beta + 4 and set(probe.betas) == {0.4}
    # -- (4) day 2 vs the uninterrupted window run: SMOKE bound only -------
    # (the hord6 limiter flip above makes 6.7e-8 a property of this deck's
    # trajectory, not of the restart; no general ceiling follows from it)
    _assert_driver_faces_close(_driver_faces(b), r["final"],
                               "restart on one device, day 2 (smoke)",
                               rel=1e-5)


def test_driver_column_lane_restart_on_one_device_beta0_gate(
        tmp_path, monkeypatch):
    """The original day-2 cross-layout gate (1e-8; MEASURED 5.2e-10 before
    beta, 2.5e-12 after the fixer's per-column deficit) on a deck PINNED
    to beta=0, so the trajectory regression check survives the production
    default's limiter-sensitive trajectory."""
    import legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics as fdyn
    calls = []

    def beta0(config):
        calls.append(config)
        return 0.0
    monkeypatch.setattr(fdyn, "resolve_pgrad_beta", beta0)
    a = _driver(tmp_path / "a", windows=True, days=2, checkpoint_days=1,
                microphysics="kessler")
    assert calls, "beta pin never consulted: the deck is not beta=0"
    b, (step, day) = _resume(tmp_path, "b", windows=False,
                             ckpt=tmp_path / "a" / "checkpoint_day_0001.npz")
    assert (step, day) == (int(round(86400.0 / b.config.dycore.dt)), 1.0)
    assert b.run(start_step=step, start_day=day) == "COMPLETED"
    assert len(calls) >= 2       # both models built under the pin
    _assert_driver_faces_close(_driver_faces(b), _driver_faces(a),
                               "restart on one device, beta=0 deck",
                               rel=1e-8)


def test_driver_terrain_rewrap_keeps_the_layout_and_the_knobs(tmp_path):
    """codex M7 claim review: the terrain rebuild must not silently drop
    the decomposition or reset the positivity knobs."""
    from legoesm.driver.config import DycoreConfig
    # a NON-default knob (codex: both defaults would pass a dropped carry)
    cfg = _driver_cfg(tmp_path / "w", windows=True)
    cfg = cfg._replace(dycore=cfg.dycore._replace(
        mpas_conservative_tracer_clamp=False))
    assert DycoreConfig().mpas_conservative_tracer_clamp is True
    from legoesm.driver.model_driver import ModelDriver
    (tmp_path / "w").mkdir()
    drv = ModelDriver(cfg, output_dir=tmp_path / "w")
    drv.setup()
    old = drv.model
    assert old.window_layout is not None
    assert old.conservative_tracer_clamp is False
    drv._fv3_duo_column_rewrap(old.grid)
    new = drv.model
    assert new is not old
    assert new.window_layout is not None and new.window_layout.nb == 24
    assert new.step_spmd_mesh is not None
    assert new.step_out_shardings is not None
    assert new.conservative_tracer_clamp == old.conservative_tracer_clamp
    assert (new.energy_consistent_moisture_clip
            == old.energy_consistent_moisture_clip)
    # the energy fixer (F15): on by the driver default, off on the raw model,
    # so a dropped carry reads False
    assert old.energy_fixer is True and new.energy_fixer is True
    assert drv.grid is new.mesh
