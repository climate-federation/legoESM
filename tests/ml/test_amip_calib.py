"""AMIP parameter calibration: loss, forcing threading, transform, no-inert
gate, rollout parity (``legoesm.training.amip_calib``).

The rollout tests run the exported production-loop step on the small MPAS
fixture of ``tests/coupler/unit/test_mpas_diff_step.py`` (mesh level 2, 8
levels, gray radiation, SBM, TKE, Kessler, physics every 2 steps, radiation
every 4), exported after a 4-step EAGER prefix of the run loop.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.training import amip_calib as ac  # noqa: E402
from legoesm.training.inert_params import assert_no_inert  # noqa: E402

DT, PREFIX, N = 600.0, 4, 8


# ---------------------------------------------------------------- manifest
def _rows(*rows):
    return [{"param_key": k, "status": s, "production_value": v,
             "bounds": list(b)} for k, s, v, b in rows]


def test_load_active_params_later_file_supersedes(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_rows(("x.A", "UNREACHABLE", 1.0, (0, 2)),
                                  ("x.B", "ACTIVE", 2.0, (1, 3)),
                                  ("x.C", "INERT", 1.0, (0, 2)))))
    b.write_text(json.dumps(_rows(("x.A", "ACTIVE", 1.0, (0, 2)),
                                  ("x.A", "ACTIVE", 1.0, (0, 2)))))
    got = ac.load_active_params([a, b])
    assert got == {"x.A": (1.0, (0.0, 2.0)), "x.B": (2.0, (1.0, 3.0))}
    # reversed order: the UNREACHABLE row wins for A
    assert set(ac.load_active_params([b, a])) == {"x.B"}


def test_load_active_params_refuses_inconsistent_rows(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps(_rows(("x.A", "ACTIVE", 1.0, (0, 2)),
                                  ("x.A", "INERT", 1.0, (0, 2)))))
    with pytest.raises(ValueError, match="inconsistent"):
        ac.load_active_params([a])


# ---------------------------------------------------------------- loss
def _toy(seed=0, nc=5, nl=3):
    rng = np.random.default_rng(seed)
    t = {k: jnp.asarray(rng.standard_normal((nc, nl))) for k in ac.LOSS_VARS}
    area = jnp.asarray(rng.uniform(0.5, 2.0, nc))
    dp = jnp.asarray(rng.uniform(1e3, 3e3, (nc, nl)))
    return t, area, dp


def test_loss_recovers_a_constant_offset():
    t, area, dp = _toy()
    w, var = ac.loss_weights(t, area, dp)
    off = {"T": 2.0, "q_v": 0.5, "u": -1.0, "v": 3.0}
    L, per = ac.era5_state_loss({k: t[k] + off[k] for k in t}, t, w, var)
    W = area[:, None] * dp
    for k, c in off.items():
        want = float(jnp.sum(W * c ** 2 / var[k]) / jnp.sum(W))
        np.testing.assert_allclose(float(per[k]), want, rtol=1e-12)
    np.testing.assert_allclose(float(L), np.mean([float(per[k]) for k in off]),
                               rtol=1e-12)
    L0, _ = ac.era5_state_loss(t, t, w, var)
    assert float(L0) == 0.0


def test_loss_is_area_weighted_and_variance_is_area_weighted():
    t, area, dp = _toy(nc=4, nl=1)
    dp = jnp.ones_like(dp)
    w, var = ac.loss_weights(t, area, dp)
    a = area / jnp.sum(area)
    mu = jnp.sum(a * t["T"][:, 0])
    np.testing.assert_allclose(float(var["T"][0]),
                               float(jnp.sum(a * (t["T"][:, 0] - mu) ** 2)),
                               rtol=1e-12)
    errs = []
    for i in (0, 1):
        f = dict(t, T=t["T"].at[i, 0].add(1.0))
        errs.append(float(ac.era5_state_loss(f, t, w, var)[1]["T"]))
    np.testing.assert_allclose(errs[0] / errs[1], float(area[0] / area[1]),
                               rtol=1e-12)


def test_loss_weights_refuse_a_zero_variance_level():
    t, area, dp = _toy()
    t = dict(t, q_v=t["q_v"].at[:, 1].set(1.0))
    with pytest.raises(ValueError, match="zero variance"):
        ac.loss_weights(t, area, dp)


# ---------------------------------------------------------------- transform
def test_sigmoid_box_respects_spec_bounds():
    from legoesm.training.param_collector import build_trainable_params
    names = ("atm.conv.ZhangMcFarlaneConfig.tau", "atm.turb.CLUBBParams.C8",
             "atm.micro.MorrisonConfig.autocon_fact")
    tp = build_trainable_params(tier=0, include=names, dtype=jnp.float64)
    assert sorted(tp.raw_values) == sorted(names)
    con = {c.name: c for c in tp.constraints}
    for z in (-60.0, -3.0, 0.0, 3.0, 60.0):
        vals = type(tp)(raw_values={k: jnp.asarray(z) for k in names},
                        constraints=tp.constraints).as_dict()
        for k in names:
            assert con[k].min_val <= float(vals[k]) <= con[k].max_val


def test_window_forcing_refuses_a_day_crossing():
    exp = {"step0": 0, "forcing": {"T_sfc": jnp.zeros(3)},
           "force_day": lambda k: 4.0 + k * 0.3,
           "calendar": lambda k: (5.0, 0.0)}
    ac.window_forcing(exp, 3)          # 4.0 .. 4.6: same day
    with pytest.raises(NotImplementedError, match="forcing-day boundary"):
        ac.window_forcing(exp, 5)      # reaches 5.2


# ---------------------------------------------------------------- fixture
@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    tmp = tmp_path_factory.mktemp("amip_calib")

    def driver(name, n_steps):
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type="mpas", resolution=2, nlev=8,
                            vertical_coord="hybrid"),
            dycore=DycoreConfig(dt=DT, discretization="mpas"),
            output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
            days=(n_steps + 0.5) * DT / 86400.0, start_day=0.0,
            dataset="analytical", radiation="gray",
            convection="sbm", turbulence="tke", microphysics="kessler",
            physics_update_steps=2, rad_update_steps=4,
            mpas_qv_smooth_del2_m2s=1.0e5, sponge_enabled=True,
            precision="fp64", distributed=False)
        d = ModelDriver(cfg, output_dir=str(tmp / name))
        d.setup()
        return d
    eager_prefix = driver("eager_prefix", PREFIX)
    assert eager_prefix.run() == "COMPLETED"
    eager_full = driver("eager_full", PREFIX + N)
    assert eager_full.run() == "COMPLETED"
    exp = driver("export", PREFIX + N).export_mpas_step(prefix_steps=PREFIX)
    return eager_prefix, eager_full, exp


def _arrays(state):
    return {"u": state.u.data, "T": state.T.data, "p_s": state.p_s.data,
            **{k: f.data for k, f in state.tracers.items()}}


def test_prefix_export_is_the_eager_loop_state(fx):
    eager_prefix, _, exp = fx
    assert exp["step0"] == PREFIX
    for k, x in _arrays(eager_prefix.state).items():
        np.testing.assert_array_equal(np.asarray(x),
                                      np.asarray(_arrays(exp["state"])[k]),
                                      err_msg=k)


def test_jitted_rollout_matches_the_eager_loop(fx):
    """jit/eager parity: the jitted block rollout from the prefix export vs
    the eager run loop over the same steps (bitwise is not required: the
    eager loop jits each step separately; fp64 agreement to 1e-10 rel)."""
    _, eager_full, exp = fx
    static, per = ac.window_forcing(exp, N)
    st, _ = jax.jit(lambda s, p, f, q: ac.rollout(exp, s, p, f, q, N))(
        exp["state"], exp["phys_state"], static, per)
    for k, x in _arrays(eager_full.state).items():
        y = _arrays(st)[k]
        np.testing.assert_allclose(np.asarray(y), np.asarray(x), rtol=1e-10,
                                   atol=1e-10 * float(jnp.max(jnp.abs(x)) + 1e-300),
                                   err_msg=k)


def _phys_rebuilt(exp, overrides=None):
    """The loop's builder on the resolved config with ``{scheme_key: {field:
    value}}`` spliced in (the calibration's route), then the held variant."""
    from legoesm.atmosphere.physics.combined import held_physics_variant
    from legoesm.training.aimip_params import _splice_scheme_overrides
    cfg = exp["phys_cfg"]
    if overrides:
        cfg = _splice_scheme_overrides(cfg, overrides)
    full = exp["build_physics"](cfg)
    return (full, exp["build_physics"](cfg, need_rad=False),
            held_physics_variant(full))


def _clock_spies(exp, seen):
    """The exported physics variants wrapped to record the per-step clock
    each step's physics receives (markers copied by functools.wraps)."""
    import functools

    def spy(fn):
        @functools.wraps(fn)
        def f(state, grid, sigma, phys_state=None, forcing=None):
            jax.debug.callback(lambda t: seen.append(float(t)),
                               forcing["seconds_of_day"])
            return fn(state, grid, sigma, phys_state=phys_state, forcing=forcing)
        return f
    return tuple(spy(exp[k]) for k in
                 ("physics_fn", "physics_fn_norad", "physics_fn_held"))


def test_per_step_forcing_reaches_each_step_as_an_argument(fx):
    """Every step's physics receives ITS OWN clock value from the per-step
    argument; new values flow through the compiled rollout with no retrace,
    while the same forcing captured in a closure stays baked in."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    seen, traces = [], []
    fns = _clock_spies(exp, seen)

    def run(f, q):
        traces.append(1)
        return ac.rollout(exp, exp["state"], exp["phys_state"], f, q, N,
                          physics_fns=fns)[0].T.data
    jrun = jax.jit(run)
    jax.block_until_ready(jrun(static, per))
    np.testing.assert_allclose(sorted(seen), sorted(np.asarray(per["seconds_of_day"])))
    shifted = dict(per, seconds_of_day=per["seconds_of_day"] + 3600.0)
    seen.clear()
    jax.block_until_ready(jrun(static, shifted))
    assert len(traces) == 1
    np.testing.assert_allclose(sorted(seen),
                               sorted(np.asarray(shifted["seconds_of_day"])))
    box = {"per": per}
    jclosed = jax.jit(lambda: ac.rollout(exp, exp["state"], exp["phys_state"],
                                         static, box["per"], N,
                                         physics_fns=fns)[0].T.data)
    seen.clear()
    jax.block_until_ready(jclosed())
    box["per"] = shifted
    seen.clear()
    jax.block_until_ready(jclosed())
    np.testing.assert_allclose(sorted(seen), sorted(np.asarray(per["seconds_of_day"])))


def test_static_forcing_argument_changes_the_output_without_retrace(fx):
    """The held forcing fields are an argument too: a warmer prescribed
    surface (``T_sfc``) changes the end state through the same executable."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    assert "T_sfc" in static
    traces = []

    def run(f):
        traces.append(1)
        return ac.rollout(exp, exp["state"], exp["phys_state"], f, per, N)[0].T.data
    jrun = jax.jit(run)
    T0 = jrun(static)
    T1 = jrun(dict(static, T_sfc=static["T_sfc"] + 5.0))
    assert len(traces) == 1
    assert float(jnp.max(jnp.abs(T1 - T0))) > 0.0


def _sbm_tau(exp):
    """(scheme_key, production value) of the fixture's SBM relaxation time."""
    from legoesm.training.param_collector import build_registry
    m = next(m for m in build_registry()
             if m.config_class == "SBMConfig" and m.field == "tau_c")
    return m.scheme_key, float(exp["phys_cfg"].convection.sbm.tau_c)


def test_no_inert_gate_aborts_on_a_synthetic_inert_leaf(fx):
    """A traced SBM parameter carries gradient through the rollout; a leaf
    the forward never reads is identically zero and aborts the run."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    key, v0 = _sbm_tau(exp)

    def loss(p):
        fns = _phys_rebuilt(exp, {key: {"tau_c": v0 * jnp.exp(p["live"])}})
        st, _ = ac.rollout(exp, exp["state"], exp["phys_state"], static, per,
                           N, physics_fns=fns)
        return jnp.sum(st.tracers["q_v"].data)
    g = jax.jit(jax.grad(lambda p: loss(p)))(
        {"live": jnp.asarray(0.0), "inert": jnp.asarray(0.0)})
    assert float(jnp.abs(g["live"])) > 0.0
    assert float(g["inert"]) == 0.0
    with pytest.raises(ValueError, match="identically-zero gradient"):
        assert_no_inert(g)
    assert_no_inert({"live": g["live"]})


def test_rebuilt_physics_matches_the_exported_physics(fx):
    """physics_fns rebuilt by the loop's builder from the resolved config (no
    override) give the exported rollout bitwise (the calibration rebuilds
    the physics this way)."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    a = jax.jit(lambda s, p: ac.rollout(exp, s, p, static, per, N))(
        exp["state"], exp["phys_state"])[0]
    b = jax.jit(lambda s, p: ac.rollout(exp, s, p, static, per, N,
                                        physics_fns=_phys_rebuilt(exp)))(
        exp["state"], exp["phys_state"])[0]
    for k, x in _arrays(a).items():
        np.testing.assert_array_equal(np.asarray(x), np.asarray(_arrays(b)[k]),
                                      err_msg=k)


def test_pushforward_prefix_cuts_the_gradient(fx):
    """A pushforward prefix covering every block but the last leaves the end
    state with no gradient w.r.t. the initial T (the carry is
    stop_gradient'ed), while full BPTT has one."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    s0 = exp["state"]

    def loss(T, prefix):
        st, _ = ac.rollout(exp, s0._replace(T=s0.T.replace(data=T)),
                           exp["phys_state"], static, per, N,
                           prefix_steps=prefix)
        return jnp.sum(st.T.data)
    g_full = jax.grad(lambda T: loss(T, 0))(s0.T.data)
    g_push = jax.grad(lambda T: loss(T, N - ac.cadence_period(exp)))(s0.T.data)
    assert float(jnp.max(jnp.abs(g_full))) > 0.0
    assert float(jnp.max(jnp.abs(g_push))) == 0.0


def test_binomial_schedule_gives_the_uniform_gradient(fx):
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    s0 = exp["state"]

    def loss(T, sched):
        st, _ = ac.rollout(exp, s0._replace(T=s0.T.replace(data=T)),
                           exp["phys_state"], static, per, N, schedule=sched)
        return jnp.sum(st.T.data ** 2)
    gu = jax.jit(jax.grad(lambda T: loss(T, "uniform")))(s0.T.data)
    gb = jax.jit(jax.grad(lambda T: loss(T, "binomial")))(s0.T.data)
    np.testing.assert_allclose(np.asarray(gb), np.asarray(gu), rtol=1e-10,
                               atol=1e-12 * float(jnp.max(jnp.abs(gu))))


def test_segmented_window_matches_the_monolithic_gradient(fx):
    """The segment chain (one compiled segment forward + its VJP) gives the
    loss and parameter gradient of the one-piece rollout, also with a
    pushforward segment."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    key, v0 = _sbm_tau(exp)
    seg = ac.cadence_period(exp)
    rng = np.random.default_rng(3)
    target = jnp.asarray(exp["state"].T.data
                         + rng.standard_normal(exp["state"].T.data.shape))

    def fns_of(raw):
        return _phys_rebuilt(exp, {key: {"tau_c": v0 * jnp.exp(raw["tau"])}})

    def loss_of_state(st, tgt):
        d = jnp.mean((st.T.data - tgt) ** 2) + jnp.mean(st.tracers["q_v"].data)
        return d, {"T": d}

    raw = {"tau": jnp.asarray(0.1)}
    sw = ac.SegmentedWindow(exp, seg, fns_of, loss_of_state)
    for prefix in (0, 1):
        (L, _), g = sw.value_and_grad(raw, exp["state"], exp["phys_state"],
                                      static, per, N // seg, target,
                                      prefix_segments=prefix)

        def mono(r, _p=prefix):
            st, _ = ac.rollout(exp, exp["state"], exp["phys_state"], static, per,
                               N, physics_fns=fns_of(r), prefix_steps=_p * seg)
            return loss_of_state(st, target)[0]
        Lm, gm = jax.jit(jax.value_and_grad(mono))(raw)
        np.testing.assert_allclose(float(L), float(Lm), rtol=1e-12)
        assert float(jnp.abs(gm["tau"])) > 0.0
        np.testing.assert_allclose(float(g["tau"]), float(gm["tau"]), rtol=1e-9)


def test_identity_carry_grad_keeps_forward_and_cuts_state_jacobians(fx):
    """carry_grad='identity': forward bitwise the full rollout; the end state's
    gradient w.r.t. the initial T is exactly the identity (no step
    Jacobians)."""
    _, _, exp = fx
    static, per = ac.window_forcing(exp, N)
    s0 = exp["state"]

    def end_T(T, mode):
        st, _ = ac.rollout(exp, s0._replace(T=s0.T.replace(data=T)),
                           exp["phys_state"], static, per, N, carry_grad=mode)
        return st.T.data
    a = jax.jit(lambda T: end_T(T, "full"))(s0.T.data)
    b = jax.jit(lambda T: end_T(T, "identity"))(s0.T.data)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    g = jax.jit(jax.grad(lambda T: jnp.sum(end_T(T, "identity"))))(s0.T.data)
    np.testing.assert_array_equal(np.asarray(g), np.ones_like(np.asarray(g)))
    with pytest.raises(ValueError, match="carry_grad"):
        ac.rollout(exp, s0, exp["phys_state"], static, per, N, carry_grad="x")
