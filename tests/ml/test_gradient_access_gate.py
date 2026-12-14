"""Gradient-access gate (``inert_params.gradient_access_gate``), one process.

Every failure class the gate exists for is planted in a tiny model and must
abort, naming the leaf; the healthy model must pass.  Cross-rank cases
(cancellation, single-rank failures) are in
``tests/distributed/test_gradient_access_gate_mpi.py``.
"""
import jax
import jax.numpy as jnp
import optax
import pytest

from legoesm.ml.training import TrainingConfig, create_optimizer, make_lr_schedule
from legoesm.training import data_parallel as dp
from legoesm.training.inert_params import GradientAccessError, gradient_access_gate

jax.config.update("jax_enable_x64", True)

TC = TrainingConfig(lr=1e-2, optimizer="adamw", warmup_steps=4, total_steps=40,
                    weight_decay=0.1, grad_clip_norm=1.0)
X = jnp.array([0.3, -0.7, 1.1])


def _params():
    return {"w": jnp.array([0.5, -0.2, 0.8]), "head": jnp.array([1.5, 0.4]),
            "emb": jnp.array([0.1, 0.2, 0.3])}


def _loss(p, x):
    h = jnp.tanh(p["w"] * x + p["emb"])
    return jnp.sum((p["head"][0] * h + p["head"][1] - 1.0) ** 2)


def _units(loss=_loss, n=10):
    vg = jax.value_and_grad(loss)
    return [(vg, X * (1.0 + 0.1 * i)) for i in range(n)]


def _gate(params=None, loss=_loss, units=None, opt=None, state=None, **kw):
    params = _params() if params is None else params
    opt = create_optimizer(TC) if opt is None else opt
    state = opt.init(params) if state is None else state
    return gradient_access_gate(
        _units(loss) if units is None else units, [params, state], opt,
        kw.pop("schedule", make_lr_schedule(TC)),
        optimizer_name=kw.pop("optimizer_name", "adamw"), **kw)


def _fails(match, **kw):
    with pytest.raises(GradientAccessError, match=match):
        _gate(**kw)


def test_healthy_model_passes_with_four_steps_on_a_fresh_run():
    rep = _gate()
    assert rep["k"] == 4 and rep["lrs"][0] == 0.0 and all(lr > 0 for lr in rep["lrs"][1:])
    assert all(r["checked"] == r["size"] for r in rep["rows"])


def test_resume_past_step_zero_needs_three_steps():
    opt, p = create_optimizer(TC), _params()
    s = opt.init(p)
    for x in (X, X):
        _, g = jax.value_and_grad(_loss)(p, x)
        u, s = opt.update(g, s, p)
        p = optax.apply_updates(p, u)
    assert _gate(params=p, opt=opt, state=s)["k"] == 3


def test_detached_head_aborts():
    def loss(p, x):
        return _loss({**p, "head": jax.lax.stop_gradient(p["head"])}, x)
    _fails(r"\['head'\].*no_grad=2", loss=loss)


def test_detached_embedding_aborts():
    def loss(p, x):
        return _loss({**p, "emb": jax.lax.stop_gradient(p["emb"])}, x)
    _fails(r"\['emb'\].*no_grad=3", loss=loss)


def test_weight_decay_only_leaf_aborts():
    # Unused leaf: AdamW decay moves it every step; g and du stay exactly 0.
    _fails(r"\['unused'\].*no_grad=2 no_update=2",
           params={**_params(), "unused": jnp.array([0.7, -0.3])})


def test_wrapped_optimizer_refused_even_under_the_adamw_name():
    # An update mask (here zeroing the head's update) changes the optimizer
    # state's structure; the gate refuses anything but the plain chain.
    opt = optax.chain(create_optimizer(TC), optax.masked(
        optax.set_to_zero(), {"w": False, "head": True, "emb": False}))
    _fails("optimizer state is not the clip_by_global_norm", opt=opt)


def test_non_adamw_optimizer_refused():
    _fails("optimizer 'adam' is not one", optimizer_name="adam")


def test_non_finite_loss_aborts():
    def loss(p, x):
        return _loss(p, x) * jnp.nan
    _fails("non-finite local loss", loss=loss)


def test_excluded_element_with_gradient_aborts():
    ex = {"w": jnp.array([False, False, True]), "head": jnp.zeros(2, bool),
          "emb": jnp.zeros(3, bool)}
    p = {**_params(), "w": jnp.array([0.5, -0.2, 0.0])}
    _fails(r"excluded_with_grad=1|excluded elements of \['w'\] moved off 0", params=p, excluded=ex)


def test_excluded_element_must_be_zero():
    ex = {"w": jnp.array([False, False, True]), "head": jnp.zeros(2, bool),
          "emb": jnp.zeros(3, bool)}
    _fails("excluded elements must be exactly 0", excluded=ex)


def test_excluded_dead_element_passes():
    def loss(p, x):   # w[2] has no path to the loss, and is registered
        return _loss({**p, "w": p["w"].at[2].set(0.0)}, x)
    ex = {"w": jnp.array([False, False, True]), "head": jnp.zeros(2, bool),
          "emb": jnp.zeros(3, bool)}
    p = {**_params(), "w": jnp.array([0.5, -0.2, 0.0])}
    rep = _gate(params=p, loss=loss, excluded=ex)
    assert [r["excluded"] for r in rep["rows"] if r["leaf"] == "['w']"] == [1]


def test_a_run_ending_early_rehearses_every_remaining_step():
    rep = _gate(units=_units(n=3))          # lr = [0, a, b], then the end
    assert rep["k"] == 3 and sum(lr > 0 for lr in rep["lrs"]) == 2


def test_no_updating_step_left_refuses():
    _fails("no lr > 0 step left in the run", units=_units(n=1))


def test_lr_zero_too_long_refuses():
    _fails("keeps lr at 0 too long", schedule=lambda c: 0.0)


def test_zero_init_chains_pass_as_soon_as_verified_up_to_the_cap():
    def chain1(p, x):   # w2 zero-init: w1 dead until w2 moves
        return jnp.sum((p["w2"] * jnp.tanh(p["w1"] * x) - 1.0) ** 2)

    def chain2(p, x):   # NeuralGCM shape: zero embedding e AND zero last layer
        return jnp.sum((p["w2"] * jnp.tanh(p["w1"] * x + p["c"] * p["e"])
                        - 1.0) ** 2)

    def chain3(p, x):
        return jnp.sum((p["w3"] * p["w2"] * jnp.tanh(p["w1"] * x) - 1.0) ** 2)
    p1 = {"w1": jnp.ones(3), "w2": jnp.zeros(3)}
    assert _gate(params=p1, loss=chain1)["k"] == 4
    p2 = {**p1, "c": jnp.ones(3), "e": jnp.zeros(3)}
    assert _gate(params=p2, loss=chain2)["k"] == 4
    # A product of two zero-initialised leaves is a saddle: never live.
    with pytest.raises(GradientAccessError, match=r"over 8 rehearsal steps.*\['w1'\].*no_grad=3"):
        _gate(params={**p1, "w3": jnp.zeros(3)}, loss=chain3)

    def late(p, x):     # r is live only after f moved, f only after e moved
        return jnp.sum((p["w2"] * jnp.tanh(
            p["w1"] * x + p["c"] * p["e"]
            + p["e"] * p["f"] * (1.0 + p["r"])) - 1.0) ** 2)
    # r is unverified at the third lr > 0 step: the rehearsal goes on one
    # more step and stops there, not at the cap.
    p3 = {**p2, "f": jnp.zeros(3), "r": jnp.zeros(3)}
    assert _gate(params=p3, loss=late)["k"] == 5
    # With no room to go on (the rule before 2026-12-14) the same run aborts.
    with pytest.raises(GradientAccessError, match=r"over 4 rehearsal steps.*\['r'\].*no_grad=3"):
        _gate(params=p3, loss=late, k_max=4)


def test_a_leaf_never_verified_aborts_at_the_cap_not_before():
    def loss(p, x):
        return _loss({**p, "head": jax.lax.stop_gradient(p["head"])}, x)
    _fails(r"over 8 rehearsal steps.*\['head'\].*no_grad=2", loss=loss)


def test_update_below_precision_everywhere_is_apply_unverified():
    p = {**_params(), "big": jnp.array([1e15, -1e15])}

    def loss(q, x):
        return _loss(q, x) + 1e-3 * jnp.sum(q["big"]) * 1e-9
    _fails(r"\['big'\].*apply_unverified=1", params=p, loss=loss)


def test_update_lost_in_the_movement_probe_aborts(monkeypatch):
    # The movement probe (decay-free update du) applies eagerly through the
    # shared tree-level apply; the run's own update applies inside the
    # compiled step, which traces that function once.  Losing du only in the
    # eager (probe) calls must abort as not_moved, though the run's update is
    # applied correctly.
    real = dp.apply_param_updates

    def lose_probe(p, u):
        traced = any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(u))
        return real(p, u) if traced else p
    monkeypatch.setattr(dp, "apply_param_updates", lose_probe)
    _fails(r"not_moved=[1-9]")


def test_every_rehearsal_step_matches_the_loop_bitwise(monkeypatch):
    # Record the gate's parameters after each of its run-form updates.
    seen = []
    real = dp.optimizer_step

    def rec(*a):
        out = real(*a)
        seen.append(out[0])
        return out
    monkeypatch.setattr(dp, "optimizer_step", rec)
    opt, p0 = create_optimizer(TC), _params()
    s0 = opt.init(p0)
    units = _units()
    rep = _gate(params=p0, opt=opt, state=s0, units=units)
    monkeypatch.setattr(dp, "optimizer_step", real)
    assert len(seen) == rep["k"]
    p, s = p0, s0
    for j, (vg, x) in enumerate(units[:rep["k"]]):
        p, s, _ = dp.mpi_data_parallel_train_step(vg, p, s, opt, x, 1)
        assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.all(a == b)),
                                         p, seen[j])), f"step {j + 1} differs"
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.all(a == b)),
                                     s, rep["opt_state"]))


def test_loop_and_gate_share_the_update(monkeypatch):
    # The run's update: one shared compiled step per gate step and per loop
    # step.  The movement probe: one eager shared apply per gate step.
    steps, applies = [], []
    real_step, real_apply = dp.optimizer_step, dp.apply_param_updates

    def counted_step(*a):
        steps.append(1)
        return real_step(*a)

    def counted_apply(p, u):
        if not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(u)):
            applies.append(1)
        return real_apply(p, u)
    monkeypatch.setattr(dp, "optimizer_step", counted_step)
    monkeypatch.setattr(dp, "apply_param_updates", counted_apply)
    rep = _gate()
    assert len(steps) == rep["k"] and len(applies) == rep["k"]
    opt, p = create_optimizer(TC), _params()
    dp.mpi_data_parallel_train_step(jax.value_and_grad(_loss), p, opt.init(p),
                                    opt, X, 1)
    assert len(steps) == rep["k"] + 1


def test_run_update_dropped_while_probe_works_aborts(monkeypatch):
    # The run's compiled step returns its update but leaves the parameters
    # unchanged; the movement probe still works.  Must abort.
    real = dp.optimizer_step

    def drop(opt, g, s, p):
        _, s2, u = real(opt, g, s, p)
        return p, s2, u
    monkeypatch.setattr(dp, "optimizer_step", drop)
    _fails("the update was not applied")


def test_run_update_of_one_ulp_dropped_aborts(monkeypatch):
    # A dropped update of exactly one ulp sits within the one-ulp tolerance
    # of p + upd; the element must still be required to move.
    real = dp.optimizer_step

    def drop_one_ulp(opt, g, s, p):
        _, s2, _ = real(opt, g, s, p)
        return p, s2, jax.tree.map(jnp.spacing, p)
    monkeypatch.setattr(dp, "optimizer_step", drop_one_ulp)
    _fails("the update was not applied")


def test_run_update_truncated_by_more_than_one_ulp_aborts(monkeypatch):
    # Half of the update written: misses p + upd by far more than one unit
    # in the last place, so the tolerance must not hide it.
    real = dp.optimizer_step

    def half(opt, g, s, p):
        _, s2, u = real(opt, g, s, p)
        return jax.tree.map(lambda a, b: a + 0.5 * b, p, u), s2, u
    monkeypatch.setattr(dp, "optimizer_step", half)
    _fails("the update was not applied")


def test_update_that_nearly_cancels_the_parameter_is_not_a_dropped_update(monkeypatch):
    # The compiled add may contract with the update's last multiply: the
    # result then differs from round(p + upd) by up to half an ulp of upd,
    # which is thousands of ulp of the RESULT where upd nearly cancels p
    # (measured on CPU, tests/ml/test_wb_sfno_full.py).  Planted on the last
    # rehearsal step: an update one part in 1e6 from -p, written a quarter
    # ulp of upd off.
    real = dp.optimizer_step
    n = {"calls": 0}

    def contracted(opt, g, s, p):
        p2, s2, u = real(opt, g, s, p)
        n["calls"] += 1
        if n["calls"] == 4:
            u = jax.tree.map(lambda v: -v * (1.0 + 1e-6), p)
            p2 = jax.tree.map(lambda a, v: (a + v) + 0.25 * jnp.spacing(v), p, u)
        return p2, s2, u
    monkeypatch.setattr(dp, "optimizer_step", contracted)
    assert _gate()["k"] == 4 and n["calls"] == 4
