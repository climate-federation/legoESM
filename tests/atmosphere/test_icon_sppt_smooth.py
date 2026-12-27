"""RULE 5 tests of ICON's SPPT core (physics/icon_sppt.py): the smooth default of its one switch, the clip of the tracers at 0.

* HARD LIMIT: ``ICON_SPPT_HARD_LIMIT`` = the compiled ICON, bitwise (test_icon_sppt_oracle.py).
* GAP: per tracer and column of every banked case with a clip and of synthetic ``probe`` columns inside the band
  (port/smooth_gaps.py), stored in ``icon_sppt_smooth_gaps.json``.
* VALUES AND DERIVATIVES: against the formula in exact rational arithmetic; ``check_grads`` inside the band and through the whole step.
The tolerances are vote D of the scheme's RULES.md."""
import functools
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics import icon_sppt as sp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_sppt_core"
BANK = PV / "banked" / "fixtures"
_spec = importlib.util.spec_from_file_location("nwp_sppt_core_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp

GAPS = json.loads(Path(__file__).with_name("icon_sppt_smooth_gaps.json").read_text())
CASES = dict(sg.cases(BANK))
DEFAULT, HARD = sp.IconSpptConfig(), sp.IconSpptConfig(**sp.ICON_SPPT_HARD_LIMIT)


def banked(name):
    with np.load(BANK / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def updated(q, change, config=DEFAULT):
    """One tracer after a step of 1 s"""
    return sp.icon_sppt_apply({"qv": q}, {"qv": change}, 1.0, config=config)[0]["qv"]


# ------------------------------------------------------------------ configuration and recorded gaps
def test_defaults_and_hard_limit():
    assert DEFAULT == (False, 0.01) and sp.ICON_SPPT_HARD_LIMIT == {"positive_part_rel_width": 0.0}


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), True, "0.01", jnp.asarray(0.01)], ids=str)
def test_illegal_widths_are_refused(bad):
    one = jnp.ones((1, 2))
    updated(one, one, DEFAULT._replace(positive_part_rel_width=1.0))
    with pytest.raises(ValueError, match="positive_part_rel_width"):
        updated(one, one, DEFAULT._replace(positive_part_rel_width=bad))
    with pytest.raises(ValueError, match="positive_part_rel_width"):        # also a tracer: the width chooses the form
        jax.jit(lambda w: updated(one, one, DEFAULT._replace(positive_part_rel_width=w)))(0.01)


@pytest.mark.parametrize("case", CASES)
def test_gap_to_icon_per_column_is_the_recorded_one(icon_gaps, case):
    icon_gaps.check(icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[case], GAPS[case])


def test_the_probe_sits_in_the_band():
    inside = [i for i, t in enumerate(sg.PROBE_T) if 0.0 < t < 1.0]
    assert set(GAPS) == set(CASES) and len(inside) == 4
    assert set(GAPS["probe"]) == {f"tracer.{k}:{i}" for k in cp.WATER for i in inside}


@pytest.mark.parametrize("case", CASES)
def test_the_default_differs_from_icon_inside_the_band_only(case):
    """Equal values outside, less inside; without jit, because XLA may round two programs differently"""
    z = CASES[case]
    with jax.disable_jit():
        soft, hard = (cp.run_case(case, z, w) for w in (sg.DEFAULT, sp.ICON_SPPT_HARD_LIMIT))
    water, treated = cp.water_of(z), z["set_active"][:, None] & (np.arange(z["in_tracer"].shape[1]) >= int(z["set_kstart_moist"]) - 1)
    n_inside = 0
    for i, k in enumerate(water + cp.OTHER):
        q = cp.flush(z["in_tracer"][..., i])
        incr = cp.flush(z["in_incr"][..., i]) if "in_incr" in z and k in water else np.asarray(hard.get(f"incr.{k}", np.zeros_like(q)))
        change = np.where(treated, cp.flush(incr * z["set_dt"]), 0.0)
        left = cp.flush(q + change)
        inside = (left > 0.0) & (left < 0.01 * (np.abs(q) + np.abs(change)))
        n_inside += inside.sum()
        for prefix in ("", "step:") if case.startswith("chain") else ("",):
            a, b = (cp.flush(np.asarray(x[f"{prefix}tracer.{k}"])) for x in (soft, hard))
            assert (a[inside] < b[inside]).all() and (a >= 0.0).all()
            np.testing.assert_array_equal(a[~inside], b[~inside])
    assert n_inside >= len({key.rpartition(":")[0] for key in GAPS[case]})


# ------------------------------------------------------------------ the formula again, in exact arithmetic
def exact(q, change):
    """Value and derivatives by the tracer and by its change: 2 x^2 / b - x^3 / b^2 inside the band"""
    q, change, width = Fraction(q), Fraction(change), Fraction(0.01)
    x, b = q + change, width * (abs(q) + abs(change))
    if x <= 0 or x >= b:
        return (x, 1, 1) if x > 0 or b == 0 else (0, 0, 0)
    by_x, by_b = 4 * x / b - 3 * (x / b) ** 2, 2 * (x / b) ** 3 - 2 * (x / b) ** 2
    return 2 * x**2 / b - x**3 / b**2, by_x + by_b * width * (1 if q > 0 else -1), by_x + by_b * width * (1 if change > 0 else -1)


@pytest.mark.parametrize("dtype, rtol", [(np.float64, 1e-13), (np.float32, 1e-5)], ids=["float64", "float32"])
@pytest.mark.parametrize("size", [1.0e-3, 1.0e-12, 1.0e-30])
def test_values_and_derivatives_against_exact_arithmetic(size, dtype, rtol):
    """A tracer that loses nearly all it has, and one that was negative and is filled"""
    left = 0.02 * np.array([-10.0, -1.0, 0.0, 1e-3, 0.1, 1.0 / 3.0, 0.5, 0.9, 0.98, 1.001, 1.1, 10.0])
    q = (size * np.concatenate([np.ones(12), left - 1.0, [1.0, -1.0, 0.0]])).astype(dtype)
    change = (size * np.concatenate([left - 1.0, np.ones(12), [0.0, 0.0, 0.0]])).astype(dtype)
    want = np.array([[float(v) for v in exact(float(a), float(b))] for a, b in zip(q, change, strict=True)]).T
    assert ((want[1] > 0.0) & (want[1] != 1.0)).sum() >= 12
    f, one = jax.jit(updated, static_argnums=2), jnp.ones(q.shape, dtype)
    value, back = jax.vjp(lambda *a: f(*a, DEFAULT), jnp.asarray(q), jnp.asarray(change))
    forward = [jax.jvp(lambda *a: f(*a, DEFAULT), (jnp.asarray(q), jnp.asarray(change)), t)[1] for t in ((one, 0 * one), (0 * one, one))]
    assert value.dtype == dtype
    for got, x in zip((value, *back(one), *forward), want[[0, 1, 2, 1, 2]], strict=True):
        np.testing.assert_allclose(np.asarray(got), x, rtol=rtol, atol=0.0)


def test_shortfall_of_the_default():
    """Never negative, never more than ICON leaves but for the last bit, at most 4/27 of the band less"""
    q = np.full(4001, 1.0e-6)
    change = np.linspace(-1.05, -0.95, q.size) * q
    soft, hard = (np.asarray(updated(jnp.asarray(q), jnp.asarray(change), c)) for c in (DEFAULT, HARD))
    assert (soft >= 0.0).all() and (soft <= hard).all()
    np.testing.assert_allclose(((hard - soft) / (0.01 * (q + np.abs(change)))).max(), 4.0 / 27.0, rtol=1e-3)
    q = np.array([81.0 / 128.0 * 101.0 + 3.0 * 2.0**-47])                       # just below the edge x t (2 - t) can round to above x
    change = jnp.asarray(81.0 / 64.0 - q)
    soft, hard = (updated(jnp.asarray(q), change, c).item() for c in (DEFAULT, HARD))
    assert abs(soft - hard) <= np.spacing(hard)


# ------------------------------------------------------------------ derivatives
def check_relative_changes(f, inputs, pattern):
    """``check_grads`` for one relative change per input, with a random ``pattern`` over its cells or uniform; every input must change a result.
    ``f`` takes the inputs and the configuration; its results are divided by the largest value of the hard form (by 1 where that is 0)."""
    rng, flat = np.random.default_rng(0), [(jnp.asarray(x), i) for i, a in enumerate(inputs) for x in jax.tree.leaves(a)]
    shape = [jnp.asarray(rng.uniform(-1.0, 1.0, x.shape)) if pattern else 1.0 for x, _ in flat]
    trees = jax.tree.structure(inputs)

    def g(u, config):
        return f(*jax.tree.unflatten(trees, [x * (1.0 + u[i] * s) for (x, i), s in zip(flat, shape, strict=True)]), config)
    zero = jnp.zeros(len(inputs))
    size = [float(jnp.abs(x).max()) or 1.0 for x in jax.tree.leaves(g(zero, HARD))]

    def scaled(u, config=DEFAULT):
        return [x / s for x, s in zip(jax.tree.leaves(g(u, config)), size, strict=True)]
    check_grads(jax.jit(scaled), (zero,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    slope, hard = (np.concatenate([np.asarray(x).reshape(-1, len(inputs)) for x in jax.jacrev(functools.partial(scaled, config=c))(zero)])
                   for c in (DEFAULT, HARD))
    assert np.isfinite(slope).all() and (np.abs(slope).max(axis=0) > 0.0).all()
    return np.abs(slope - hard).max()


def test_gradients_inside_the_band():
    """In every probe column; inside the band the derivative comes from the switch: it differs from the hard form's"""
    z = sg.probe()
    for i, t in enumerate(sg.PROBE_T):
        q, incr = z["in_tracer"][i, :, 0], z["in_incr"][i, :, 0]
        change = check_relative_changes(lambda q, incr, dt, c: sp.icon_sppt_apply({"qv": q}, {"qv": incr}, dt, config=c), [q, incr, z["set_dt"]], False)
        print(f"SLOPE t = {t:.2f}: {change:.2e}")
        assert change > 1e-3 if 0.0 < t < 1.0 else change < 1e-12


def test_gradient_of_the_step():
    """Pattern to tracers on a banked chain: every input reaches a result"""
    z = banked("chain")
    names = cp.WATER + cp.OTHER
    taper = cp.sp.icon_sppt_taper(z["in_height"])
    inputs = [z["in_rn"], taper, z["in_rho_atm"], z["set_dt"], z["in_temp_now"], z["in_temp"], cp.fields(z["in_tracer_now"], names),
              cp.fields(z["in_tracer"], names), {k: z["in_" + v] for k, v in cp.SLOW.items()}, {"u": z["in_ddt_u_turb"], "v": z["in_ddt_v_turb"]},
              cp.fields(z["in_conv"], cp.WATER[:5])]

    def step(*a):
        return sp.icon_sppt_step(*a[:-1], active=z["set_active"], config=a[-1]._replace(detrain_conv_prec=True))
    check_relative_changes(step, inputs, True)


def test_derivative_of_a_cell_without_a_change():
    """A dry cell can gain water: at 0 the derivative is that of the unclipped side, in both forms.  Without a change the band closes and the derivative
    jumps at 0, as in ICON; what nothing perturbs has no derivative by the perturbation"""
    q = jnp.array([-1.0e-3, 0.0, 1.0e-3])
    for diff in (jax.jacfwd, jax.jacrev):
        for config in (DEFAULT, HARD):
            by_q, by_water = diff(lambda q, w, c=config: sp.icon_sppt_apply({"qv": q}, {"qv": w}, 100.0, config=c)[0]["qv"], argnums=(0, 1))(q, 0.0 * q)
            np.testing.assert_array_equal(by_q, np.diag([0.0, 1.0, 1.0]))
            np.testing.assert_array_equal(by_water, np.diag([0.0, 100.0, 100.0]))
        by_water = diff(lambda w: sp.icon_sppt_apply({"qv": q}, {"qv": w}, 100.0, start_level=3)[0]["qv"])(0.0 * q)
        np.testing.assert_array_equal(by_water, np.diag([0.0, 0.0, 100.0]))


# ------------------------------------------------------------------ the scheme at the default
@pytest.mark.parametrize("config", [DEFAULT, HARD], ids=["default", "hard"])
def test_an_untreated_column_reaches_no_derivative(config):
    """Its tendency may be undefined: neither the tracers nor the slope for the time step see it"""
    q, tendency = jnp.full((2, 1), 0.5), jnp.array([[0.125], [jnp.nan]])
    f = lambda dt: sp.icon_sppt_apply({"qv": q}, {"qv": tendency}, dt, active=jnp.array([True, False]), config=config)[0]["qv"].sum()    # noqa: E731
    assert (float(f(1.0)), float(jax.grad(f)(1.0)), float(jax.jvp(f, (1.0,), (1.0,))[1])) == (1.125, 0.125, 0.125)


def test_an_untreated_column_reaches_no_derivative_of_the_step():
    """Whatever ICON leaves undefined in a column it skips (pattern, old state, tendencies, density) enters no derivative by what the columns share: the taper and the time step"""
    one, bad = jnp.ones((2, 1)), jnp.array([[1.0], [jnp.nan]])
    old, tendencies = dict.fromkeys(cp.WATER[:5], bad), dict.fromkeys(("qv", "qc", "qi"), bad)

    def total(a, dt):
        out = sp.icon_sppt_step(bad[:, 0], a * jnp.ones(1), bad, dt, bad, 2.0 * one, old, dict.fromkeys(cp.WATER[:5], 2.0 * one),
                                dict.fromkeys("tuv", one), dict.fromkeys("uv", bad), tendencies, active=jnp.array([True, False]))
        return sum(x.sum() for x in jax.tree.leaves(out))
    # slow: t (1 + a) + a / dt, u and v 1 + 2 a, and 3 untreated; tracers 10 + 10; increments qv, qc, qi (1 + 1 / dt) a dt, qr and qs a: 5 a + 3 a dt
    a, dt = 0.5, 2.0
    want = (26.0 + 10.0 * a + a / dt + 3.0 * a * dt, 10.0 + 1.0 / dt + 3.0 * dt, 3.0 * a - a / dt**2)
    got = (total(a, dt), *jax.grad(total, argnums=(0, 1))(a, dt))
    np.testing.assert_allclose(got, want, rtol=1e-14)
    np.testing.assert_allclose([jax.jvp(total, (a, dt), t)[1] for t in ((1.0, 0.0), (0.0, 1.0))], want[1:], rtol=1e-14)


def test_perturbation_by_hand():
    """(1 + r) slow + r fast and r (conv / rho + fast); r = 0 changes nothing"""
    def column(*x):
        return jnp.array(x)
    slow = {k: column(2.0, -2.0) for k in ("t", "u", "v")}
    fast = {k: column(3.0, -3.0) for k in ("t", "u", "v", "qv", "qc", "qi", "qr", "qs", "qg")}
    conv = {k: column(4.0, -4.0) for k in ("qv", "qc", "qi", "qr", "qs")}
    for detrain, rain in ((False, 1.5), (True, 2.5)):
        config = sp.IconSpptConfig(detrain_conv_prec=detrain)
        new, water = sp.icon_sppt_perturb(column(0.5, 0.5), column(2.0, 2.0), slow, fast, conv, config=config)
        assert {k: v.tolist() for k, v in new.items()} == dict.fromkeys("tuv", [4.5, -4.5])
        assert {k: v[0].item() for k, v in water.items()} == dict(qv=2.5, qc=2.5, qi=2.5, qr=rain, qs=rain, qg=1.5)
        assert all(v[1] == -v[0] for v in water.values())
    q = {"qv": column(1.0, 2.0)}
    new, tracers, added = sp.icon_sppt_step(jnp.array(0.0), jnp.ones(2), column(2.0, 2.0), 20.0, column(280.0, 281.0), column(281.0, 280.0),
                                      {k: q["qv"] for k in cp.WATER}, {k: q["qv"] for k in cp.WATER}, slow, {k: fast[k] for k in "uv"}, conv)
    assert all((new[k] == slow[k]).all() for k in "tuv") and not any(v.any() for v in added.values())
    assert tracers.keys() == set(cp.WATER) and all((v == q["qv"]).all() for v in tracers.values())
    tracers, added = sp.icon_sppt_apply(q, {"qv": column(-0.1, 0.1)}, 5.0)
    np.testing.assert_allclose(tracers["qv"], [0.5, 2.5], rtol=1e-15)
    assert not added["qv"].any()


@pytest.mark.parametrize("config", [DEFAULT, HARD], ids=["default", "hard"])
def test_water_budget_of_the_clip(config):
    """What a column holds afterwards = before + perturbation + the returned amount.  The hard clip only adds; the default also takes, inside
    the band, at most 4/27 of it"""
    for case in ("apply_graupel1_kstart1", "probe"):
        z = CASES[case]
        q, change = z["in_tracer"][..., :6], np.where(z["set_active"][:, None, None], z["in_incr"] * z["set_dt"], 0.0)
        new, added = sp.icon_sppt_apply(cp.fields(q, cp.WATER), cp.fields(z["in_incr"], cp.WATER), z["set_dt"], active=z["set_active"], config=config)
        new, added = (np.stack([d[k] for k in cp.WATER], axis=-1) for d in (new, added))
        budget, size = (q + change + added - new).sum(axis=1), (np.abs(q) + np.abs(change)).sum(axis=1)
        assert (np.abs(budget) <= 1e-14 * size).all() and (added > 0.0).any()
        if config == HARD:
            assert (added >= 0.0).all()
        else:
            assert (added < 0.0).any() and (added >= -4.0 / 27.0 * 0.01 * (np.abs(q) + np.abs(change)) * (1.0 + 1e-9)).all()


@pytest.mark.parametrize("case", ["taper_rn", "calc_tend", "pert_graupel1_detrain1", "apply_graupel1_kstart1", "chain"])
def test_eager_equals_jit(case):
    """compare_port.py calls every function of the port under jit, but the taper, which is set-up work on the host"""
    z = banked(case)
    jitted = cp.run_case(case, z, sg.DEFAULT)
    with jax.disable_jit():
        eager = cp.run_case(case, z, sg.DEFAULT)
    assert set(jitted) == set(eager)
    for k, v in jitted.items():
        size = np.abs(np.asarray(eager[k])).max()
        np.testing.assert_allclose(np.asarray(v), np.asarray(eager[k]), rtol=0.0, atol=1e-12 * size, err_msg=k)
