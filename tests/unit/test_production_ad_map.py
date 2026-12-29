"""Direct test of the production gradient-map probe's instruments
(scripts/validate/production_ad_map.py; the probe itself needs the AMIP
forcing files and runs under sbatch).

The instrument is checked on cases with KNOWN answers before its numbers are
quoted: a linear map (FD/AD exactly 1), a function with a severed gradient
(the check must report AD = 0 against a non-zero FD, not a pass), and the
module spies (record the first concrete call, keep the dispatcher markers).
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "validate"))
import production_ad_map as pam  # noqa: E402


@pytest.fixture(autouse=True)
def _model_as_it_was(monkeypatch):
    """The tool changes model modules in place; put them back after each test."""
    import legoesm.atmosphere.physics.combined as comb
    from legoesm.atmosphere.physics.clouds import subcolumns
    from legoesm.atmosphere.physics.microphysics import _warm_rain
    monkeypatch.setattr(subcolumns, "cam_seed_shift", subcolumns.cam_seed_shift)
    monkeypatch.setattr(_warm_rain, "MG2_TRACE_GRADIENT_FLOOR",
                        _warm_rain.MG2_TRACE_GRADIENT_FLOOR)
    monkeypatch.setattr(pam, "RAD_FP64", pam.RAD_FP64)
    for name in pam._SPIED:
        monkeypatch.setattr(comb, name, getattr(comb, name))


def test_grad_check_on_a_known_linear_map():
    A = jnp.asarray([[1.0, 2.0], [3.0, -1.0]])
    x = {"T": jnp.asarray([0.5, -0.25]), "q_v": jnp.asarray([2.0, 1.0])}
    v = {"T": jnp.asarray([1.0, 0.0]), "q_v": jnp.asarray([0.0, 1.0])}
    rec = pam.grad_check(lambda z: pam._proj_loss(A @ z["T"] + z["q_v"]),
                         x, v, 1e-3, "linear")
    assert rec["finite"] and abs(rec["ratio"] - 1.0) < 1e-10


def test_grad_check_exposes_a_severed_gradient():
    x = {"a": jnp.asarray([1.0, 2.0])}
    v = {"a": jnp.asarray([1.0, 1.0])}
    rec = pam.grad_check(lambda z: jnp.sum(jax.lax.stop_gradient(z["a"]) ** 2)
                         + 0.0 * jnp.sum(z["a"]), x, v, 1e-3, "severed")
    assert rec["ad"] == 0.0 and abs(rec["fd"]) > 1.0


def test_spies_record_first_concrete_call_and_keep_markers(monkeypatch):
    import legoesm.atmosphere.physics.combined as comb

    def fake_factory(*a, **k):
        def fn(x, scale=1.0):
            return x * scale
        fn._wants_forcing = True
        return fn
    for name in pam._SPIED:
        monkeypatch.setattr(comb, name, fake_factory)
    rec = {}
    pam.install_spies(rec)
    fn = comb.make_convection_physics()
    assert getattr(fn, "_wants_forcing", False) is True
    jax.jit(fn)(jnp.ones(2))                 # traced call: not recorded
    assert "make_convection_physics" not in rec
    fn(jnp.ones(2), scale=2.0)
    fn(jnp.zeros(2))                         # only the FIRST concrete call
    _f, args, kw = rec["make_convection_physics"]
    assert float(args[0][0]) == 1.0 and kw == {"scale": 2.0}


def test_held_cloud_sample_does_not_see_the_pressure():
    from legoesm.atmosphere.physics.clouds import subcolumns
    p = jnp.asarray([[5.0e4, 1.0e5 + 0.25], [5.0e4, 1.0e5 + 0.25]])
    cf = jnp.asarray([[0.3, 0.6], [0.3, 0.6]])

    def mask(p):
        return subcolumns.generate_subcolumns(cf, 8, subcolumns.cam_seed_shift(p), width=1e-3)

    assert not jnp.array_equal(mask(p), mask(p + 0.3))      # production: a new draw
    pam.hold_cloud_sample()
    assert jnp.array_equal(mask(p), mask(p + 0.3))
    assert not jnp.array_equal(mask(p)[:, 0], mask(p)[:, 1])   # columns still differ
    parse = pam.build_parser().parse_args
    assert parse(["--stage", "step"]).hold_cloud_sample
    assert not parse(["--stage", "step", "--no-hold-cloud-sample"]).hold_cloud_sample


class _Exported(Exception):
    """main() got as far as exporting the model's step."""


def _main_up_to_the_export(monkeypatch, *argv, chunk=0):
    from types import SimpleNamespace

    def export():
        raise _Exported

    monkeypatch.setattr(pam, "build_driver", lambda *a: SimpleNamespace(
        config=SimpleNamespace(rrtmgp_column_chunk_size=chunk),
        export_mpas_step=export))
    with pytest.raises(_Exported):
        pam.main(list(argv))


def test_held_cloud_sample_refuses_radiation_column_chunks(monkeypatch):
    with pytest.raises(SystemExit, match="radiation-column-chunk"):
        _main_up_to_the_export(monkeypatch, "--stage", "step", chunk=64)
    _main_up_to_the_export(monkeypatch, "--stage", "step")
    _main_up_to_the_export(monkeypatch, "--stage", "step", "--no-hold-cloud-sample", chunk=64)


def test_followed_trace_condensate_has_the_exact_derivative():
    from legoesm.atmosphere.physics.microphysics import _warm_rain

    def slope(q):
        return float(jax.grad(lambda q: _warm_rain.mg2_absent_gradient_gate(q, q))(q))

    assert slope(1.0e-10) == 0.0        # the model: a trace is held
    pam.follow_trace_condensate()
    assert slope(2.0e-18) == 1.0
    assert slope(0.5e-18) == 0.0        # absent for the scheme itself: still held
    assert _warm_rain.mg2_number_floor("N_r") == _warm_rain.MG2_QSMALL


@pytest.mark.parametrize("argv,follows", [
    (["--stage", "step"], True),
    (["--stage", "step", "--no-follow-trace-condensate"], False),
    (["--stage", "timing"], False),
    (["--stage", "timing", "--check-windows"], True),
    (["--stage", "memory"], False),
    (["--stage", "memory", "--follow-trace-condensate"], True)])
def test_trace_condensate_is_followed_where_finite_differences_judge(
        monkeypatch, argv, follows):
    from legoesm.atmosphere.physics.microphysics import _warm_rain
    model = _warm_rain.MG2_TRACE_GRADIENT_FLOOR
    assert model > _warm_rain.MG2_QSMALL
    _main_up_to_the_export(monkeypatch, *argv)
    assert _warm_rain.MG2_TRACE_GRADIENT_FLOOR == (
        _warm_rain.MG2_QSMALL if follows else model)


def test_window_verdict_refuses_the_training_gradient():
    with pytest.raises(SystemExit, match="trace condensate"):
        pam.main(["--stage", "timing", "--check-windows", "--no-follow-trace-condensate"])


def _run_check_windows(monkeypatch, *argv, derivative=1.0, started=None):
    """``main`` on a three-line model; ``derivative`` scales the gradient of q_v and
    ``started`` collects the step each segment starts from."""
    import collections
    from types import SimpleNamespace

    import legoesm.driver.mpas_diff_step as mds
    from legoesm.core.field import Field
    S = collections.namedtuple("S", "T tracers")

    def field(a, name):
        return Field(data=a, name=name, units="1")

    def export(day):
        temp = 280.0 + day + jnp.arange(12.0).reshape(4, 3)
        state = S(field(temp, "T"), {"q_v": field(1e-3 + 1e-5 * temp, "q_v"),
                                  "q_r": field(jnp.zeros((4, 3)), "q_r")})
        return dict(state=state, phys_state=jnp.zeros(()), forcing={"day": day},
                    model=SimpleNamespace(mesh=None, sigma_coord=None), land_k=1,
                    calendar=lambda step: (1.0, 0.0), phys_update_steps=1,
                    rad_update_steps=1)

    def segment(exp, s, p, n, forcing=None, clock=None, step0=0, **kw):
        if started is not None:
            started.append(step0)
        temp, q = s.T.data, s.tracers["q_v"].data
        q1 = q * jnp.exp(-0.01 * n * (temp - 280.0))
        q1 = derivative * q1 + jax.lax.stop_gradient((1.0 - derivative) * q1)
        return S(field(temp + 100.0 * n * jnp.tanh(q), "T"),
                 {"q_v": field(q1, "q_v"), "q_r": s.tracers["q_r"]}), p

    def stack(exps, n):
        one = [(e["state"], e["phys_state"], e["forcing"], {}) for e in exps]
        return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *one)

    def driver(argv, resolution, n_steps):
        day = float(argv[argv.index("--start-day") + 1]) if "--start-day" in argv else 0.0
        return SimpleNamespace(export_mpas_step=lambda: export(day), config=SimpleNamespace(
            rrtmgp_column_chunk_size=0, start_day=0.0))
    monkeypatch.setattr(mds, "mpas_segment", segment)
    monkeypatch.setattr(mds, "stack_windows", stack)
    monkeypatch.setattr(pam, "build_driver", driver)
    return pam.main(["--stage", "timing", "--check-windows", "--timing-steps", "2",
                     "--repeats", "1", *argv])


_TWO = ("--batch", "2", "--schedule", "uniform", "--window-spacing-days", "3")


@pytest.mark.parametrize("batch", [("--batch", "1"), (), _TWO], ids=["1", "default", "2"])
def test_check_windows_judges_every_field_of_every_window(monkeypatch, capsys, batch):
    """--batch 1 (the default) used to skip every check and exit 0 (#2679)."""
    import json

    def rows():
        return {(r["window"], r["field"]): r["verdict"] for r in (
            json.loads(ln.removeprefix("GRADIENT_VERDICT "))
            for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("GRADIENT_VERDICT "))}
    windows = (0, 1) if batch == _TWO else (0,)
    want = {(b, k): v for b in windows for k, v in (
        ("T", "RIGHT"), ("q_v", "RIGHT"), ("q_r", "NO_RESPONSE"))}
    assert _run_check_windows(monkeypatch, *batch) == 0
    assert rows() == want
    assert _run_check_windows(monkeypatch, *batch, derivative=1.01) == 1
    assert rows() == {k: "WRONG" if k[1] == "q_v" else v for k, v in want.items()}


def test_a_window_from_a_later_step_keeps_its_clock(monkeypatch):
    started = []
    assert _run_check_windows(monkeypatch, "--at-step", "3", started=started) == 0
    assert started[0] == 0 and set(started[1:]) == {3}      # the spin-up, then the window


def test_check_windows_that_checks_nothing_fails(monkeypatch, capsys):
    assert _run_check_windows(monkeypatch, "--timing-steps", "") == 4
    assert "NOTHING WAS CHECKED" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--stage timing"):
        pam.main(["--stage", "step", "--check-windows"])


@pytest.mark.parametrize("argv,fp64", [
    (("--check-windows",), True), ((), False), (("--rad-fp64",), True),
    (("--check-windows", "--no-rad-fp64"), False)])
def test_radiation_is_double_where_finite_differences_judge(monkeypatch, capsys, argv, fp64):
    _main_up_to_the_export(monkeypatch, "--stage", "timing", *argv)
    assert f"rad_fp64={fp64} " in capsys.readouterr().out
    assert pam.RAD_FP64 is fp64


def test_state_roundtrip_helpers():
    import collections

    from legoesm.core.field import Field
    T = Field(data=jnp.ones((3, 2)), name="T", units="K")
    q = Field(data=jnp.full((3, 2), 0.01), name="q_v", units="kg/kg")
    S = collections.namedtuple("S", "T tracers")
    st = S(T=T, tracers={"q_v": q})
    x = pam._state_x(st)
    assert set(pam.state_fields(st)) == {"T", "q_v"}
    x2 = {"T": x["T"] + 1.0, "q_v": x["q_v"] * 2.0}
    st2 = pam._with_x(st, x2)
    assert float(st2.T.data[0, 0]) == 2.0
    assert float(st2.tracers["q_v"].data[0, 0]) == pytest.approx(0.02)


@pytest.mark.parametrize("argv,schedule,checkpoints,storage", [
    (["--stage", "step"], "none", None, "recompute"),
    (["--stage", "step", "--schedule", "binomial", "--checkpoints", "12",
      "--storage", "host"], "binomial", 12, "host"),
])
def test_parser_round_trips_the_schedule_flags(argv, schedule, checkpoints,
                                               storage):
    a = pam.build_parser().parse_args(argv)
    assert (a.schedule, a.checkpoints, a.storage) == (schedule, checkpoints,
                                                      storage)


def test_parser_rejects_an_unknown_schedule():
    with pytest.raises(SystemExit):
        pam.build_parser().parse_args(["--stage", "step", "--schedule", "sqrt"])


def test_peak_gib_is_a_positive_finite_number():
    g = pam.peak_gib()
    assert g > 0.0 and g == g


def test_grad_stash_records_the_adjoint_entering_each_step():
    """Known map: each step multiplies leaf a by 3 (b by 0.5); with the
    loss weighting a by w, the cotangent on a entering step k is
    max(w) * 3**(n-k), its argmax is w's argmax, and the primal recorded
    there is a's value entering step k."""
    n = 5
    ex = ({"a": jnp.ones(3), "b": jnp.ones(3)}, {"c": jnp.ones(2)})
    stash, rec, names = pam.make_grad_stash(n, ex)
    assert names == ["[0]['a']", "[0]['b']", "[1]['c']"]
    w = jnp.asarray([1.0, 1.0, 2.0])             # the argmax cotangent is entry 2

    def step(s, p):
        return {"a": 3.0 * s["a"] + jnp.sin(s["b"]), "b": 0.5 * s["b"]}, p

    def loss(s, p):
        for k in range(n):
            s, p = stash(k, s, p)
            s, p = jax.checkpoint(step)(s, p)
        return jnp.sum(w * s["a"]) + jnp.sum(s["b"]) + jnp.sum(p["c"])
    g = jax.jit(jax.grad(loss))(*ex)
    rows = jnp.asarray(rec["log"][...])
    assert rows.shape == (n, 3)
    assert jnp.allclose(rows[:, 0], 2.0 * 3.0 ** jnp.arange(n, 0, -1))
    assert float(g["a"][2]) == 2.0 * 3.0 ** n
    assert bool(jnp.all(rows[:, 2] == 1.0))      # p is carried untouched
    assert bool(jnp.all(jnp.asarray(rec["loc"][...])[:, 0] == 2))
    # primal of a[2] entering step k: a_k = 3 a_{k-1} + sin(b_{k-1}), a_0 = 1
    a_k, b_k, prim = 1.0, 1.0, []
    for _ in range(n):
        prim.append(a_k)
        a_k, b_k = 3.0 * a_k + float(jnp.sin(b_k)), 0.5 * b_k
    assert jnp.allclose(jnp.asarray(rec["val"][...])[:, 0], jnp.asarray(prim))
    assert rec["shapes"] == [(3,), (3,), (2,)]


def test_parser_round_trips_stash_grads():
    a = pam.build_parser().parse_args(["--stage", "step", "--stash-grads"])
    assert a.stash_grads is True
    assert pam.build_parser().parse_args(["--stage", "step"]).stash_grads is False


def test_parser_round_trips_at_step_variant_and_x_tracers():
    a = pam.build_parser().parse_args(
        ["--stage", "components", "--at-step", "16", "--physics-variant",
         "norad", "--x-tracers", "q_v,q_i"])
    assert (a.at_step, a.physics_variant, a.x_tracers) == (16, "norad", "q_v,q_i")
    d = pam.build_parser().parse_args(["--stage", "step"])
    assert (d.at_step, d.physics_variant, d.x_tracers) == (0, "full", "q_v")


def test_state_helpers_follow_the_tracer_list(monkeypatch):
    import collections

    from legoesm.core.field import Field
    monkeypatch.setattr(pam, "_X_TRACERS", ("q_v", "q_i"))
    S = collections.namedtuple("S", "T tracers")
    st = S(T=Field(data=jnp.ones((3, 2)), name="T", units="K"),
           tracers={"q_v": Field(data=jnp.full((3, 2), 0.01), name="q_v", units="kg/kg"),
                    "q_i": Field(data=jnp.full((3, 2), 1e-6), name="q_i", units="kg/kg")})
    x = pam._state_x(st)
    assert set(x) == {"T", "q_v", "q_i"}
    v = pam._direction(x)
    assert set(v) == set(x) and float(jnp.max(jnp.abs(v["q_i"]))) < 1e-7
    st2 = pam._with_x(st, {**x, "q_i": x["q_i"] * 3.0})
    assert float(st2.tracers["q_i"].data[0, 0]) == pytest.approx(3e-6)


def test_call_stash_records_each_call_in_and_out():
    """Two chained calls of a module that triples x: the cotangent at each
    tap is the downstream Jacobian product (9, 3, 3, 1 for in0, out0, in1,
    out1 of loss = sum(w*out1)), rows follow trace order, reset() renumbers,
    an integer leaf records NaN, and the tap is the identity in value."""
    tap, rec, reset = pam.make_call_stash(max_calls=8, max_leaves=4)
    w = jnp.asarray([1.0, 2.0])

    def mod(x):
        return 3.0 * x

    def f(x):
        reset()
        y = x
        for _ in range(2):
            y, _k = tap("m:in", (y, jnp.int32(1)))
            y = tap("m:out", mod(y))
        return jnp.sum(w * y)
    x = jnp.asarray([1.0, 1.0])
    assert float(jax.jit(f)(x)) == pytest.approx(27.0)
    g = jax.jit(jax.grad(f))(x)
    assert jnp.allclose(g, 9.0 * w)
    rows = jnp.asarray(rec["log"][...])
    assert [rec["labels"][i] for i in range(4)] == ["m:in", "m:out"] * 2
    assert jnp.allclose(rows[:4, 0], jnp.asarray([18.0, 6.0, 6.0, 2.0]))
    assert bool(jnp.isnan(rows[0, 1]))            # the int leaf
    assert bool(jnp.all(jnp.asarray(rec["loc"][...])[:4, 0] == 1))
    assert jnp.allclose(jnp.asarray(rec["val"][...])[:4, 0],
                        jnp.asarray([1.0, 3.0, 3.0, 9.0]))
    assert rec["i"] == 4


def test_parser_round_trips_stash_modules():
    assert pam.build_parser().parse_args(
        ["--stage", "physics", "--stash-modules"]).stash_modules is True


def test_state_save_load_round_trip_is_bitwise(tmp_path):
    tree = ({"T": jnp.linspace(200.0, 300.0, 6).reshape(3, 2),
             "n": jnp.arange(3, dtype=jnp.int32)}, (jnp.asarray(1e-300),))
    f = tmp_path / "s.npz"
    pam.save_state(f, tree, {"at_step": 16})
    like = jax.tree_util.tree_map(jnp.zeros_like, tree)
    got, meta = pam.load_state(f, like)
    assert meta == {"at_step": 16}
    assert pam.state_digest(got) == pam.state_digest(tree)
    assert pam.state_digest(like) != pam.state_digest(tree)
    bad = ({"T": jnp.zeros((2, 3)), "n": tree[0]["n"]}, tree[1])
    with pytest.raises(SystemExit, match="leaf"):
        pam.load_state(f, bad)


def test_eqn_trace_reproduces_grad_and_names_the_floor_division():
    """Known function with a floored division (the suspected microphysics
    pattern) inside a jitted helper (must be recursed into, reported with its
    own source line), a scan and a cond (stay opaque): the
    per-equation reverse pass must reproduce jax.grad exactly, and the
    largest gain must be the division by the 1e-20 floor, with the source
    line of that division."""
    @jax.jit
    def ratio(n, q):
        return n / jnp.maximum(q, 1e-20)          # LINE_FLOOR

    def f(x):
        r = ratio(x["n"], x["q"])
        y, _ = jax.lax.scan(lambda c, z: (c + jnp.tanh(z), None),
                            jnp.zeros(()), r * 1e-25)
        y = jax.lax.cond(y > -1.0, lambda u: u * 2.0, lambda u: u, y)
        return y + jnp.sum(jnp.sin(x["q"]))
    x = {"n": jnp.asarray([1e-30, 2.0, 0.0]), "q": jnp.asarray([0.0, 1.0, 3.0])}
    g_eq, rows = pam.eqn_trace(f, x)
    g = jax.grad(f)(x)
    for k in x:
        assert jnp.allclose(g_eq[k], g[k], rtol=1e-12, atol=0.0), k
    top = max(rows, key=lambda r: r["gain"])
    assert top["prim"] == "div"
    assert top["gain"] >= 1e19
    assert top["src"].split(":")[0].endswith("test_production_ad_map.py")
    assert {"scan", "cond"} <= {r["prim"] for r in rows}
    assert "pjit" not in {r["prim"] for r in rows} and "jit" not in {r["prim"] for r in rows}


def test_time_compiled_separates_compile_from_steady_state_runs():
    calls = []

    def f(x):
        calls.append(1)            # runs at trace time only
        return jnp.sum(jnp.sin(x) ** 2)
    t_c, t_1, reps, out = pam.time_compiled(f, (jnp.ones(1000),), 4)
    assert len(calls) == 1          # traced once, reused for every call
    assert len(reps) == 4 and all(r >= 0.0 for r in reps)
    assert t_c > 0.0 and t_1 >= 0.0
    assert float(out) == pytest.approx(1000 * float(jnp.sin(1.0) ** 2))


def test_parser_round_trips_timing_flags():
    a = pam.build_parser().parse_args(
        ["--stage", "timing", "--timing-steps", "32,128", "--repeats", "2"])
    assert (a.timing_steps, a.repeats) == ("32,128", 2)


def test_grad_stash_rows_are_window_relative_for_a_nonzero_step0(capsys):
    """A window starting at absolute step 16: the tap receives absolute steps,
    rows are filled from 0, nothing is lost or written out of bounds, and the
    printer handles the full table (and an empty row) without crashing."""
    n, step0 = 3, 16
    ex = ({"a": jnp.ones(2)}, {"c": jnp.ones(1)})
    stash, rec, names = pam.make_grad_stash(n, ex, step0=step0)

    def loss(s, p):
        for k in range(n):
            s, p = stash(step0 + k, s, p)
            s = {"a": 2.0 * s["a"]}
        return jnp.sum(s["a"])
    jax.grad(loss)(*ex)
    rows = jnp.asarray(rec["log"][...])
    assert jnp.allclose(rows[:, 0], jnp.asarray([8.0, 4.0, 2.0]))
    pam.print_grad_stash(rec, names, "w")
    rec2 = dict(rec, log=jax.new_ref(jnp.full((n, len(names)), jnp.nan)))
    pam.print_grad_stash(rec2, names, "empty")
    out = capsys.readouterr().out
    assert "ADJOINT w step=0 max=8.000e+00" in out
    assert "ADJOINT empty step=0 no cotangent recorded" in out


def test_code_provenance_names_the_imported_file():
    line = pam.code_provenance(("json",))
    assert line.startswith("json=") and "json" in line and "@" in line
    assert "UNIMPORTABLE" in pam.code_provenance(("no_such_module_xyz",))


def test_memory_report_prints_xla_accounting_per_column(capsys):
    # argument size is exact (n f64); the temp size is XLA's (fusion may
    # elide the n*n buffer), so only its per-column arithmetic is checked
    import json
    n = 2048

    def mem_outer(x):
        o = jnp.outer(x, x)
        return jnp.sum(jnp.sin(o), axis=0) + jnp.sum(jnp.cos(o), axis=1)
    pam.memory_report("outer", mem_outer, (jnp.ones(n),), ncol=n)
    line = [ln for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("MEMORY ")][-1]
    rec = json.loads(line[len("MEMORY "):])
    assert rec["label"] == "outer" and rec["ncol"] == n
    assert rec["argument_gib"] * 2**30 == 8 * n
    assert rec["temp_mb_per_col"] == rec["temp_gib"] * 2**30 / 1e6 / n


def test_parser_accepts_the_memory_stage():
    assert pam.build_parser().parse_args(["--stage", "memory"]).stage == "memory"


def test_parser_round_trips_batch():
    a = pam.build_parser().parse_args(
        ["--stage", "timing", "--schedule", "uniform", "--batch", "4"])
    assert a.batch == 4 and pam.build_parser().parse_args(
        ["--stage", "timing"]).batch == 1


def test_loop_census_ranks_the_scan_that_stacks_residuals(capsys):
    # grad of a 5-step scan of sin stores the 5 carries (5x3 f64) for the
    # reverse pass; a loop with no stacked output ranks below it
    def body(c, _):
        return jnp.sin(c) * 1.1, None

    def f(x):
        c, _ = jax.lax.scan(body, x, None, length=5)
        y = jax.lax.fori_loop(0, 3, lambda i, v: v * 0.5, x)
        return jnp.sum(c) + jnp.sum(y)
    rows = pam.loop_census(jax.grad(f), jnp.ones(3))
    top = rows[0]
    assert top["prim"] == "scan" and top["length"] == 5
    assert top["stacked"] == ["float64[5,3]"]
    assert top["stacked_mib"] * 2**20 == 5 * 3 * 8
    assert top["src"].split(":")[0].endswith("test_production_ad_map.py")
    assert "LOOP " in capsys.readouterr().out


def test_parser_accepts_the_modmem_stage():
    assert pam.build_parser().parse_args(["--stage", "modmem"]).stage == "modmem"


def test_nonfinite_census_names_windows_and_columns(capsys):
    import numpy as np
    g = {"T": np.zeros((3, 5, 2)), "q": np.zeros((3, 5))}
    g["T"][2, 4, 1] = np.nan
    g["T"][0, 1, 0] = np.inf
    pam.nonfinite_census(g, batched=True)
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and "['T']" in out[0]
    assert "count=2/30" in out[0] and "windows=[0, 2]" in out[0]
    assert "cols=[1, 4]" in out[0]
    pam.nonfinite_census(g)
    assert "windows" not in capsys.readouterr().out


def test_window_check_compares_chosen_windows_with_their_own_export(
        monkeypatch, capsys):
    """Fake segment: x scaled by the export's own factor * n_steps, no clock
    or forcing passed (the export's own).  Checks the chosen windows only:
    loss alone vs batched, gradient diffs (zero for a correct window, 0.5 max
    for a corrupted one), and the vmap-of-one noise floor on the first."""
    import json
    import numpy as np
    import legoesm.driver.mpas_diff_step as mds

    def seg(exp, s, p, n, **kw):
        assert "clock" not in kw and "forcing" not in kw and "step0" not in kw
        return {k: v * exp["fac"] * n for k, v in s.items()}, p
    monkeypatch.setattr(mds, "mpas_segment", seg)
    monkeypatch.setattr(pam, "_with_x", lambda s, x: x)
    monkeypatch.setattr(pam, "_state_x", lambda s: s)
    monkeypatch.setattr(pam, "_proj_loss",
                        lambda s: sum(jnp.sum(v ** 2) for v in s.values()))
    xs = jnp.arange(6.0).reshape(3, 2) + 1.0
    exps = [dict(fac=float(b + 1), state={"T": xs[b]}, phys_state=None)
            for b in range(3)]
    fac = jnp.arange(1.0, 4.0)[:, None] * 4
    g = {"T": (2 * xs * fac ** 2).at[2, 1].multiply(1.5)}
    losses = np.asarray(jnp.sum((xs * fac) ** 2, axis=1))
    verdicts = pam.window_check(exps, g, losses, 4, {}, [2, 0])
    out = capsys.readouterr().out.splitlines()
    rows = [json.loads(line[len("WINDOW_CHECK "):])
            for line in out if line.startswith("WINDOW_CHECK ")]
    # the corrupted window fails its one-ulp floor, the clean one passes;
    # 2 windows x 1 variable -> 39 draws each
    assert [(v["window"], v["verdict"], v["ulp_draws"]) for v in verdicts] \
        == [(2, "FAIL", 39), (0, "PASS", 39)]
    assert sum(ln.startswith("WINDOW_VERDICT ") for ln in out) == 2
    assert [r["window"] for r in rows] == [2, 0]
    for r in rows:
        np.testing.assert_allclose(r["loss_alone"], r["loss_batched"], rtol=1e-12)
        assert r["alone_finite"]
    d2, d0 = rows[0]["batched_vs_alone"]["T"], rows[1]["batched_vs_alone"]["T"]
    np.testing.assert_allclose(d2["max_rel"], 0.5, rtol=1e-12)
    assert d2["norm_rel"] > 0 and d2["cos"] < 1.0
    assert d0["max_rel"] == 0.0 and d0["norm_rel"] == 0.0
    assert "vmap1_vs_alone" in rows[0] and "vmap1_vs_alone" not in rows[1]
    assert rows[0]["vmap1_vs_alone"]["T"]["max_rel"] == 0.0


@pytest.mark.parametrize("bad_window", [None, 1])
def test_window_check_holds_each_path_against_its_own_fd(
        monkeypatch, capsys, bad_window):
    """Quadratic fake segment (central differences exact): both paths match
    their own FD in every direction; a batched gradient corrupted in one
    window fails its FD there and only there, and along the gap direction
    the standalone gradient is the one the FD confirms."""
    import json
    import numpy as np
    import legoesm.driver.mpas_diff_step as mds
    monkeypatch.setattr(mds, "mpas_segment", lambda e, s, p, n, **kw: (
        {k: v * e["fac"] * n for k, v in s.items()}, p))
    monkeypatch.setattr(pam, "_with_x", lambda s, x: x)
    monkeypatch.setattr(pam, "_state_x", lambda s: s)
    monkeypatch.setattr(pam, "_proj_loss",
                        lambda s: sum(jnp.sum(v ** 2) for v in s.values()))
    monkeypatch.setattr(pam, "H_SWEEP", (10.0, 1.0, 0.1))
    xb = {"T": jnp.arange(6.0).reshape(2, 3) + 1.0,
          "q_v": jnp.arange(6.0).reshape(2, 3) * 0.1 + 0.2}
    exps = [dict(fac=float(b + 1), phys_state=None,
                 state={k: v[b] for k, v in xb.items()}) for b in range(2)]
    fac = jnp.asarray([4.0, 8.0])[:, None]
    # a real vmap: a batch of the wrong size is an error, not a broadcast
    fwd = jax.vmap(lambda z, f: sum(jnp.sum((v * f) ** 2) for v in z.values()))
    fwd = functools.partial(lambda f, z: f(z, fac), fwd)
    g = {k: 2.0 * v * fac ** 2 for k, v in xb.items()}
    if bad_window is not None:
        g["T"] = g["T"].at[bad_window].multiply(1.02)
    # A deliberately large ulp floor must not hide a resolvable FD error.
    real_grad_diff = pam.grad_diff
    def large_floor(got, ref):
        metrics = real_grad_diff(got, ref)
        for v in metrics.values():
            v["norm_rel"] = 1.0
        return metrics
    monkeypatch.setattr(pam, "grad_diff", large_floor)
    verdicts = pam.window_check(exps, g, np.asarray(fwd(xb)), 4, {}, [0, 1],
                               fwd_batch=fwd, h=1e-2)
    assert all(v["verdict"] == ("FAIL" if v["window"] == bad_window else "PASS")
               for v in verdicts)
    monkeypatch.setattr(pam, "grad_diff", real_grad_diff)
    out = capsys.readouterr().out.splitlines()
    fd = [json.loads(ln[len("FD_CHECK "):]) for ln in out
          if ln.startswith("FD_CHECK ")]
    seen = {(r["path"], r["window"], r["direction"]) for r in fd}
    for path in ("batched", "alone"):
        for b in (0, 1):
            for d in ("both", "T", "q_v"):
                assert (path, b, d) in seen
    if bad_window is not None:
        assert {("alone", 1, "gap"), ("batched", 1, "gap")} <= seen
    for r in fd:
        err = max(abs(e) for e in r["fd_over_ad_minus_1"].values())
        wrong = (r["path"] == "batched" and r["window"] == bad_window
                 and r["direction"] != "q_v")
        assert (err > 1e-3) if wrong else (err < 1e-7), r
        if r["direction"] == "gap":
            right = r["ad_other_path"] if r["path"] == "batched" else r["ad"]
            assert right != 0.0
            for d in r["fd"].values():
                assert d == pytest.approx(right, rel=1e-7), r
    rows = [json.loads(ln[len("WINDOW_CHECK "):]) for ln in out
            if ln.startswith("WINDOW_CHECK ")]
    for r in rows:
        assert r["repeat_vs_alone"]["T"]["max_rel"] == 0.0
        assert r["ulp_vs_alone"]["T"]["max_rel"] < 1e-14
        assert r["loss_alone_fwd"] == pytest.approx(r["loss_alone"], rel=1e-12)


def test_grad_diff_metrics():
    import numpy as np
    d = pam.grad_diff({"a": np.array([1.0, 2.0])}, {"a": np.array([1.0, 1.0])})["a"]
    np.testing.assert_allclose(d["max_rel"], 1.0)
    np.testing.assert_allclose(d["norm_rel"], 1.0 / np.sqrt(2.0))
    np.testing.assert_allclose(d["cos"], 3.0 / (np.sqrt(5.0) * np.sqrt(2.0)))
    for scale in (1e-200, 1e200):
        scaled = pam.grad_diff({"a": np.array([1.0, 2.0]) * scale},
                               {"a": np.ones(2) * scale})["a"]
        for key in d:
            np.testing.assert_allclose(scaled[key], d[key], rtol=1e-14)
    tiny_gap = pam.grad_diff({"a": np.array([1.0, 1e-200])},
                             {"a": np.array([1.0, 0.0])})["a"]
    np.testing.assert_allclose(tiny_gap["norm_rel"], 1e-200, rtol=1e-14, atol=0.0)


def test_parser_check_windows():
    assert pam.build_parser().parse_args(["--stage", "timing", "--check-windows"]).check_windows


def test_parser_window_spacing_days():
    ap = pam.build_parser()
    assert ap.parse_args(["--stage", "timing"]).window_spacing_days is None
    assert ap.parse_args(["--stage", "timing", "--window-spacing-days",
                          "30"]).window_spacing_days == 30.0


def test_parser_check_window_ids():
    a = pam.build_parser().parse_args(["--stage", "timing", "--check-window-ids", "0,5,7"])
    assert a.check_window_ids == "0,5,7"


def test_ulp_draws_use_nominal_rank_test_allocation():
    # #2679 vote: K + 1 = n_tests / 5 %  (2 windows x {T, q_v} -> K = 79)
    assert pam.ulp_draws_for(4) == 79
    assert pam.ulp_draws_for(1) == 19
    assert pam.ulp_draws_for(16) == 319


def test_window_verdict_passes_at_and_below_the_ulp_floor(capsys):
    import json
    draws = [{"T": 1e-3, "q_v": 2e-3}, {"T": 3e-3, "q_v": 1e-3}]
    rows = pam.window_verdict(5, {"T": 3e-3, "q_v": 2.5e-3}, draws)
    got = {r["var"]: r for r in rows}
    assert got["T"]["verdict"] == "PASS"          # d0 == max draw passes
    assert got["q_v"]["verdict"] == "FAIL"        # above every draw
    assert got["q_v"]["ulp_floor_max"] == 2e-3 and got["T"]["ulp_draws"] == 2
    nan = pam.window_verdict(0, {"T": float("nan")}, [{"T": 1.0}])
    assert nan[0]["verdict"] == "FAIL"            # non-finite never passes
    lines = [json.loads(ln[len("WINDOW_VERDICT "):])
             for ln in capsys.readouterr().out.splitlines()]
    assert [r["verdict"] for r in lines] == ["PASS", "FAIL", "FAIL"]


def test_one_ulp_seeds_are_distinct_and_reproducible():
    import numpy as np
    x = {"T": jnp.full(64, 280.0), "q_v": jnp.full(64, 1e-2)}
    a, b = pam.one_ulp(x, 0), pam.one_ulp(x, 1)
    assert not np.array_equal(np.asarray(a["T"]), np.asarray(b["T"]))
    np.testing.assert_array_equal(np.asarray(a["T"]),
                                  np.asarray(pam.one_ulp(x, 0)["T"]))
    # exactly one representable step from x, both directions used, zeros too
    for k in ("T", "q_v"):
        x0, y = np.asarray(x[k]), np.asarray(a[k])
        assert np.all((y == np.nextafter(x0, np.inf))
                      | (y == np.nextafter(x0, -np.inf)))
        assert len(np.unique(y)) == 2
    z = pam.one_ulp({"q_v": jnp.zeros(8)}, 3)["q_v"]
    assert np.all(np.abs(np.asarray(z)) == np.nextafter(0.0, 1.0))


@pytest.mark.parametrize("got, expected, cosine", [
    ([0.0, 0.0], 0.0, 1.0), ([0.0, 1.0], float("inf"), 0.0),
])
def test_grad_diff_zero_reference(got, expected, cosine):
    import numpy as np
    d = pam.grad_diff({"a": np.array(got)}, {"a": np.zeros(2)})["a"]
    for key in ("max_rel", "norm_rel"):
        assert np.isnan(d[key]) if np.isnan(expected) else d[key] == expected
    assert np.isnan(d["cos"]) if np.isnan(cosine) else d["cos"] == cosine


@pytest.mark.parametrize("ids", [[0, 2], [0, 0, 2]])
def test_window_check_rejects_forward_loss_error(monkeypatch, capsys, ids):
    import json
    import legoesm.driver.mpas_diff_step as mds
    monkeypatch.setattr(mds, "mpas_segment", lambda e, s, p, n, **kw: (s, p))
    monkeypatch.setattr(pam, "_with_x", lambda s, x: x)
    monkeypatch.setattr(pam, "_state_x", lambda s: s)
    monkeypatch.setattr(pam, "_proj_loss", lambda s: jnp.sum(s["T"] ** 2))
    exps = [dict(state={"T": jnp.ones(2)}, phys_state=None)] * 3
    rows = pam.window_check(exps, {"T": jnp.full((3, 2), 2.0)},
                            [2.0, 2.0, 2.1], 1, {}, ids)
    assert [r["verdict"] for r in rows] == ["FAIL" if b == 2 else "PASS" for b in ids]
    assert not rows[-1]["forward_ok"]
    coverage = next(json.loads(ln.removeprefix("WINDOW_COVERAGE "))
                    for ln in capsys.readouterr().out.splitlines()
                    if ln.startswith("WINDOW_COVERAGE "))
    assert coverage == dict(checked=ids, unchecked=[1], scope="selected_subset")


@pytest.mark.parametrize("fds, noise, expected", [
    ({"1e-2": 2.0, "1e-3": 2.0}, 0.0, "FAIL"),
    ({"1e-2": 2.0, "1e-3": 2.0}, 1.0, "INCONCLUSIVE"),
    ({"1e-2": 2.0, "1e-3": 3.0}, 0.0, "INCONCLUSIVE"),
    ({"1e-3": 2.0}, 0.0, "INCONCLUSIVE"),
    ({"1e-2": float("nan"), "1e-3": 2.0}, 0.0, "FAIL"),
])
def test_fd_resolution_decides_only_consistent_sweeps(fds, noise, expected):
    row = pam.print_fd_check("batched", 0, "gap", 1.0, 2.0, fds, noise)
    assert row["fd_status"] == expected



def test_window_check_fd_below_loss_quantum_is_inconclusive(monkeypatch, capsys):
    """The correct derivative is four, but adding it to a huge constant
    hides every FD perturbation. Zero input-ulp response is not zero noise."""
    import json
    import numpy as np
    import legoesm.driver.mpas_diff_step as mds
    monkeypatch.setattr(mds, "mpas_segment", lambda e, s, p, n, **kw: (s, p))
    monkeypatch.setattr(pam, "_with_x", lambda s, x: x)
    monkeypatch.setattr(pam, "_state_x", lambda s: s)
    monkeypatch.setattr(pam, "_proj_loss", lambda s: 1e20 + jnp.sum(s["T"] ** 2))
    monkeypatch.setattr(pam, "check_directions",
                        lambda x: {"T": {"T": jnp.ones_like(x["T"])}})
    monkeypatch.setattr(pam, "H_SWEEP", (10.0, 1.0, 0.1))
    xb = {"T": jnp.ones((1, 2))}
    fwd = jax.vmap(lambda x: 1e20 + jnp.sum(x["T"] ** 2))
    rows = pam.window_check(
        [dict(state={"T": xb["T"][0]}, phys_state=None)],
        {"T": 2.0 * xb["T"]}, np.asarray(fwd(xb)), 1, {}, [0],
        fwd_batch=fwd, h=1e-2)
    assert rows[0]["verdict"] == "PASS"
    checks = [json.loads(line.removeprefix("FD_CHECK "))
              for line in capsys.readouterr().out.splitlines()
              if line.startswith("FD_CHECK ")]
    assert len(checks) == 2
    for row in checks:
        assert row["ad"] == 4.0 and set(row["fd"].values()) == {0.0}
        assert row["fd_status"] == "INCONCLUSIVE"
        assert min(row["fd_rounding"].values()) > abs(row["ad"])
