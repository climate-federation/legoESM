"""The gradient criterion of #2679 (scripts/validate/gradient_criterion.py) on functions
whose derivative is known: a right gradient passes, every planted error is named WRONG
in the field and window it sits in, and a planted switch is listed, never waved through.
"""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "validate"))
import gradient_criterion as gc  # noqa: E402

STEPS = (1e-3, 1e-4, 1e-5)
CELL = (1, 7, 2)            # window, column, level of every planted entry
_KEY = jax.random.PRNGKey(3)
X = {"T": 280.0 + 8.0 * jax.random.normal(_KEY, (2, 40, 5)),
     "q_v": 0.005 + 0.002 * jax.random.uniform(jax.random.fold_in(_KEY, 1), (2, 40, 5))}
V = {"T": 0.1 * jax.random.normal(jax.random.fold_in(_KEY, 2), (2, 40, 5)),
     "q_v": 1e-3 * X["q_v"] * jax.random.normal(jax.random.fold_in(_KEY, 3), (2, 40, 5))}


def model(x, heating=lambda a: a):
    """Three fields of very different size; ``heating`` wraps one module's output."""
    warm = x["T"] - 280.0
    heat = heating(0.5 * jnp.tanh(0.3 * warm) * 200.0 * x["q_v"])
    return {"T": x["T"] + heat + 0.1 * jnp.roll(x["T"], 1, axis=2),
            "q_v": x["q_v"] * jnp.exp(-0.01 * warm) - 1e-4 * heat,
            "N_i": 1e8 * x["q_v"] * (1.0 + 0.1 * jnp.sin(warm))}


def scaled_derivative(a, factor):
    """``a`` in value, ``factor`` times its derivative."""
    return factor * a + jax.lax.stop_gradient((1.0 - factor) * a)


def judge(fields, differentiated=None, x=X, v=V, steps=STEPS, seed=0):
    """Verdicts of the gradient of ``differentiated`` (default: the right one)."""
    @jax.jit
    def grad(z, w):
        return jax.grad(lambda y: sum(jnp.vdot(w[k], a) for k, a in (
            differentiated or fields)(y).items()))(z)
    rows = gc.judge_gradient(jax.jit(fields), grad, x, v, steps, seed)
    return {(r["window"], r["field"]): r for r in rows}, gc.exit_code(rows)


def verdicts(rows):
    return {k: r["verdict"] for k, r in rows.items()}


@pytest.mark.parametrize("seed", range(5))
def test_the_right_gradient_is_right_in_every_field(seed):
    rows, code = judge(model, seed=seed)
    assert set(verdicts(rows).values()) == {gc.RIGHT} and code == 0
    for r in rows.values():
        assert r["error_below"] < 1e-5          # far inside the 0.1 % that is asked for
        assert r["entries"] == dict(smooth=200, one_sided=0, undecided=0)


def _one_cell(factor):
    def bad(x):
        out = model(x)
        a = out["T"]
        return {**out, "T": a.at[CELL].set(scaled_derivative(a[CELL], factor))}
    return bad


@pytest.mark.parametrize("bad,where", [
    # one field, both windows: the sign, 1 % too much
    (lambda x: {**model(x), "N_i": scaled_derivative(model(x)["N_i"], -1.0)}, "N_i"),
    (lambda x: {**model(x), "T": scaled_derivative(model(x)["T"], 1.01)}, "T"),
    # one module's gradient stopped: both fields it feeds
    (lambda x: model(x, heating=jax.lax.stop_gradient), "T q_v"),
    # the gradient of one entry of one window stopped
    (_one_cell(0.0), "T1"),
], ids=["sign", "factor", "stopped_module", "one_cell"])
def test_a_planted_error_is_wrong_where_it_sits_and_only_there(bad, where):
    rows, code = judge(model, bad)
    for (window, field), got in verdicts(rows).items():
        hit = window == 1 if where == "T1" and field == "T" else field in where.split()
        assert got == (gc.WRONG if hit else gc.RIGHT), (window, field)
    assert code == 1


def with_switch(add, field="T"):
    """The model plus ``add(s)`` in one entry; ``s`` is the distance of that entry's
    input from ``X`` in units of the direction ``V`` (0 at ``x``)."""
    def f(x):
        out = model(x)
        s = (x["T"][CELL] - X["T"][CELL]) / V["T"][CELL]
        return {**out, field: out[field].at[CELL].add(add(s))}
    return f


@pytest.mark.parametrize("where", [1e-6, -1e-6, 4e-6, 2e-4])
def test_a_jump_on_one_side_is_listed_and_the_clean_side_decides(where):
    """Also the case of the issue: a sub-step count that jumps on one side."""
    f = with_switch(lambda s: jnp.where(jnp.sign(where) * s > abs(where), 0.3, 0.0))
    rows, code = judge(f)
    assert set(verdicts(rows).values()) == {gc.RIGHT} and code == 0
    r = rows[1, "T"]
    if abs(where) < min(STEPS) / 4.0:          # inside every step: no central difference
        assert r["entries"]["one_sided"] == 1 and r["listed"][0]["at"] == list(CELL[1:])
        jump, clean = (("right", "left") if where > 0 else ("left", "right"))
        assert abs(r["listed"][0][jump]) > 1e4 > 1.0 > abs(r["listed"][0][clean])
    # the entry is still judged: a wrong derivative there is found

    def bad(x):
        out = f(x)
        return {**out, "T": out["T"].at[CELL].set(scaled_derivative(out["T"][CELL], 1.5))}
    rows, code = judge(f, bad)
    assert rows[1, "T"]["verdict"] == gc.WRONG and rows[0, "T"]["verdict"] == gc.RIGHT


@pytest.mark.parametrize("add", [
    lambda s: jnp.where(jnp.abs(s) > 1e-6, 0.3, 0.0),       # jumps on both sides
    lambda s: 5.0 * jnp.abs(s),                             # a kink exactly at x
], ids=["jumps", "kink"])
def test_an_entry_without_a_derivative_is_never_waved_through(add):
    rows, code = judge(with_switch(add))
    r = rows[1, "T"]
    assert r["verdict"] == gc.NOT_DECIDABLE and code == 3
    assert r["entries"]["undecided"] == 1 and r["listed"][0]["at"] == list(CELL[1:])
    assert r["undecided"] > 1.0 and "undecided entries" in r["reason"]
    assert {k: v for k, v in verdicts(rows).items() if k != (1, "T")} == dict.fromkeys(
        set(rows) - {(1, "T")}, gc.RIGHT)
    # a wrong gradient elsewhere in the same field stays WRONG
    f = with_switch(add)
    rows, code = judge(f, lambda x: {**f(x), "T": scaled_derivative(f(x)["T"], -1.0)})
    assert rows[1, "T"]["verdict"] == gc.WRONG and code == 1


def test_a_negligible_undecided_entry_passes_unless_its_gradient_is_large():
    def f(x, extra=0.0):
        """One entry of T is 280 + 1e-4 |s|: a kink at x, 6e-5 of the field's response."""
        s = (x["T"][CELL] - X["T"][CELL]) / V["T"][CELL]
        out = model(x)
        return {**out, "T": out["T"].at[CELL].set(280.0 + 1e-4 * jnp.abs(s) + extra * s)}
    rows, code = judge(f)
    assert rows[1, "T"]["verdict"] == gc.RIGHT and code == 0
    assert rows[1, "T"]["entries"]["undecided"] == 1
    assert rows[1, "T"]["listed"][0]["at"] == list(CELL[1:])
    assert 5e-5 < rows[1, "T"]["undecided"] < gc.LIMIT
    # same values in every run, but a gradient that blew up in this entry
    rows, code = judge(f, lambda x: f(x, extra=1.0))
    assert rows[1, "T"]["verdict"] == gc.NOT_DECIDABLE and code == 3
    assert rows[1, "T"]["undecided"] > gc.LIMIT


@pytest.mark.parametrize("far_jump", [0.0, 0.02])
def test_an_undecided_entry_counts_with_the_range_of_its_quotients(far_jump):
    """A tiny kink on an ordinary slope: undecided, but known to 2e-5.  Its full size
    would be 5 % of the response; only what is unknown about it counts, and a switch
    that only the largest step reaches does not add to that (a fall-speed count)."""
    f = with_switch(lambda s: 0.1 * s + 1e-5 * jnp.abs(s) + far_jump * (s > 2e-4))
    rows, code = judge(f)
    assert rows[1, "T"]["verdict"] == gc.RIGHT and code == 0
    assert rows[1, "T"]["entries"]["undecided"] == 1
    assert rows[1, "T"]["norm_share"]["undecided"] > gc.LIMIT > 10 * rows[1, "T"]["undecided"]

    def bad(x):             # a wrong gradient in just this entry is not RIGHT
        out = f(x)
        return {**out, "T": out["T"].at[CELL].set(scaled_derivative(out["T"][CELL], -1.0))}
    rows, code = judge(f, bad)
    assert rows[1, "T"]["verdict"] == gc.NOT_DECIDABLE and code == 3


def test_a_resolved_mismatch_below_the_limit_is_reported_not_condemned():
    """The model holds traces constant on purpose: a mismatch of 2e-8 is no defect."""
    rows, code = judge(model, lambda x: {**model(x), "T": scaled_derivative(
        model(x)["T"], 1.0 + 1e-5)})
    r = rows[0, "T"]
    assert r["verdict"] == gc.RIGHT and code == 0
    assert r["mismatch"] > r["tolerance"] and "resolved" in r["reason"]


def test_a_gradient_that_scatters_with_the_last_digit_is_not_called_wrong():
    """The derivative of the ripple changes with every ulp of T, its value is far
    below one ulp of the result: no finite difference can see it."""
    def f(x):
        return {"T": x["T"] + 1e-17 * jnp.sin(1e16 * x["T"])}
    rows, code = judge(f)
    assert set(verdicts(rows).values()) == {gc.NOT_DECIDABLE} and code == 3
    assert "one-ulp" in rows[0, "T"]["reason"]


def test_differences_below_the_rounding_error_decide_nothing():
    """Quotients of T + 1e14: its last digit, 0.016, over the steps is far above 0.1."""
    rows, code = judge(lambda x: {"T": x["T"] + 1e14})
    assert set(verdicts(rows).values()) == {gc.NO_RESPONSE} and code == 4
    # a response just above the rounding error: seen, but not to 0.1 %
    rows, code = judge(lambda x: {"T": x["T"] + 1e9})
    assert set(verdicts(rows).values()) == {gc.NOT_DECIDABLE} and code == 3


def test_a_response_lost_in_a_cancellation_is_not_called_wrong():
    """(q + T) - q is 0 in every run for T = 1e-15 and q = 280; its derivative is 1."""
    x = {"T": jnp.full((1, 3), 1e-15), "q_v": jnp.full((1, 3), 280.0)}
    v = {"T": jnp.full((1, 3), 1e-18), "q_v": jnp.zeros((1, 3))}
    rows, code = judge(lambda z: {"T": (z["q_v"] + z["T"]) - z["q_v"]}, x=x, v=v)
    assert verdicts(rows) == {(0, "T"): gc.NOT_DECIDABLE} and code == 3
    assert "no run moves" in rows[0, "T"]["reason"]


def test_exit_codes_and_a_field_that_does_not_move():
    rows, code = judge(lambda x: {**model(x), "q_g": jnp.zeros((2, 40, 5))})
    assert {k: v for k, v in verdicts(rows).items() if v != gc.RIGHT} == {
        (0, "q_g"): gc.NO_RESPONSE, (1, "q_g"): gc.NO_RESPONSE} and code == 0
    rows, code = judge(lambda x: {"q_g": 0.0 * x["T"]})
    assert code == gc.EXIT_NOTHING_CHECKED == gc.exit_code([])
    row = [dict(verdict=v) for v in (gc.RIGHT, gc.NOT_DECIDABLE, gc.WRONG)]
    assert [gc.exit_code(row[:n]) for n in (1, 2, 3)] == [0, 3, 1]


def test_non_finite_gradient_is_wrong_in_its_window_only():
    def bad(x):
        out = model(x)
        return {**out, "T": out["T"].at[CELL].multiply(jnp.sqrt(0.0 * x["T"][CELL]) + 1.0)}
    rows, code = judge(model, bad)
    assert rows[1, "T"]["verdict"] == gc.WRONG and "finite" in rows[1, "T"]["reason"]
    assert rows[0, "T"]["verdict"] == gc.RIGHT and code == 1


def test_single_precision_is_refused():
    with pytest.raises(SystemExit, match="float64"):
        judge(lambda x: {"T": x["T"].astype(jnp.float32)})
    with pytest.raises(SystemExit, match="float64"):    # an input named like an output
        judge(lambda x: {"T": x["T"].astype(jnp.float64)},
              x={**X, "T": X["T"].astype(jnp.float32)})


@pytest.mark.parametrize("ratio,converges", [(0.5, True), (0.66, True), (0.7, False), (2.0, False)])
def test_convergence_ratio_and_the_bound_it_implies(ratio, converges):
    """Quotients D(h) = 1 + ratio ** log2(1/h): the bound holds for every accepted ratio."""
    order = -np.log2(ratio)
    s = np.array(gc._POINTS)
    step = np.where(s == 0.0, 1.0, np.abs(s))
    df = (s * (1.0 + step ** order))[:, None]
    cls, kink, ref, change, *_ = gc.references(df, np.zeros(1), 1.0, 1.0)
    assert (cls[0] == 0) == converges and not kink[0]
    if converges:
        assert 0.0 < abs(ref[0] - 1.0) <= change[0]             # the central difference
    # the same on the right side only: the extrapolated quotient of that side
    cls, _, ref, change, *_ = gc.references(
        np.where(s < 0.0, 1.0, df[:, 0])[:, None], np.zeros(1), 1.0, 1.0)
    assert (cls[0] == 1) == converges
    if converges:
        assert abs(ref[0] - 1.0) <= change[0]


@pytest.mark.parametrize("f", [
    lambda s: s + 8 * s ** 2 - 5 / 16 * s ** 3 + s ** 5,    # C(1/2) = C(1/4) = 63/64
    lambda s: 40 * (s < -1e-3) + s - 6 * s ** 2 + 8 * s ** 3 if s else 0.0,  # D(1/2) = D(1/4)
], ids=["central", "one_sided"])
def test_a_last_change_that_cancels_by_accident_is_not_the_bound(f):
    """The derivative is 1; the last change is 0, the change before it is not."""
    _, ref, bound = gc.best_references(_runs(f, (1.0,)), np.zeros(1), 1.0)
    assert 1e-2 < abs(ref[0] - 1.0) <= bound[0]


def _runs(f, steps=(1.0, 0.1)):
    """Runs of the scalar ``f(s)`` at every step, as ``best_references`` takes them."""
    return {h: np.array([f(s * h) - f(0.0) for s in gc._POINTS])[:, None] for h in steps}


def test_two_steps_that_contradict_each_other_leave_the_entry_undecided():
    """The left side always jumps.  On the right two kinks happen to pass the ratio test
    at h = 1 with the limit 0.625; h = 0.1 sees the true slope, 0."""
    def f(s):
        return max(0.0, s - 1 / 16) - 1.2 * max(0.0, s - 0.75) - 5.0 * (s < -1e-3)
    # the quotients at h = 0.1 are 0 to 200
    for steps, cls, ref in (((1.0,), 1, 0.625), ((0.1,), 1, 0.0), ((1.0, 0.1), 2, 100.0)):
        got = gc.best_references(_runs(f, steps), np.zeros(1), 1.0)
        assert (got[0][0], round(float(got[1][0]), 6)) == (cls, ref), steps


def test_the_range_holds_every_quotient_not_only_the_last():
    """Two kinks cancel the last quotient on both sides: -300, -200 and 0."""
    def f(s):
        return 100.0 * s - 500.0 * max(0.0, abs(s) - 0.2) * np.sign(s)
    cls, middle, width = gc.best_references(_runs(f, (1.0,)), np.zeros(1), 1.0)
    assert (cls[0], middle[0], width[0]) == (2, -150.0, 300.0)


def test_kessler_column_physics():
    """A real column scheme (condensation, conversion, evaporation, rain fall)."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states
    from legoesm.thermo import saturation_mixing_ratio

    from legoesm import constants
    nlev = 12
    p = jnp.broadcast_to(jnp.linspace(3.0e4, 9.8e4, nlev), (6, nlev))
    dz = jnp.full((6, nlev), 700.0)
    temp = 230.0 + 65.0 * (p / 9.8e4) + jnp.arange(6.0)[:, None]
    rho = p / (constants.R_d * temp)
    wet = jnp.linspace(0.6, 1.05, 6)[:, None]
    x = {"T": temp[None], "q_v": (wet * saturation_mixing_ratio(temp, p))[None]}
    q_c, q_r = jnp.full((6, nlev), 1.5e-3), jnp.full((6, nlev), 5.0e-4)
    v = {"T": 0.1 * jax.random.normal(_KEY, (1, 6, nlev)),
         "q_v": 1e-3 * x["q_v"] * jax.random.normal(_KEY, (1, 6, nlev))}

    def scheme(z, freeze=lambda a: a):
        out = kessler_step_states(
            z["T"][0], freeze(z["q_v"][0]), q_c, q_r, p, rho, dz, 300.0, KesslerConfig())[:5]
        return {k: a[None] for k, a in zip(("T", "q_v", "q_c", "q_r", "rain"), out)}
    rows, code = judge(scheme, x=x, v=v)
    assert set(verdicts(rows).values()) == {gc.RIGHT} and code == 0, verdicts(rows)
    rows, code = judge(scheme, lambda z: scheme(z, jax.lax.stop_gradient), x=x, v=v)
    assert rows[0, "q_v"]["verdict"] == rows[0, "T"]["verdict"] == gc.WRONG and code == 1
