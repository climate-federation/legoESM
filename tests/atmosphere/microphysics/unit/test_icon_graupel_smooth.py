"""RULE 5 tests of the smoothed ICON graupel port (votes D11-D22, port/RULES.md).

Five smoothing fields of ``IconGraupelConfig`` (one per switch family); the
three tests per field:

* HARD LIMIT: every field at 0 is the literal hard form, compared bitwise with
  the compiled oracle by ``test_icon_graupel.py::test_icon_graupel_oracle_bitwise``
  (``compare_port.py`` passes ``ICON_GRAUPEL_HARD_LIMIT``); it is the same
  configuration for every field (D18).  ``test_hard_limit_is_literal`` checks
  that width 0 returns the hard expression object itself.
* GAP: per fixture column, that field at its default width (others 0) vs the
  hard limit, default XLA path, x64, each output array scaled by its
  whole-fixture max |hard| (D24); stored in ``icon_graupel_smooth_gaps.json``
  (``port/smooth_gaps.py --write``), asserted at rtol 1e-6 / atol 1e-12 plus the
  zero/non-zero column pattern (D17).  The all-fields-default gap (the
  production setting) is stored and asserted the same way (review C7, vote V4;
  supersedes D25).
* GRADIENT: ``check_grads`` order 1 (rev) at the default (all fields smooth) on
  the 4 base-fixture columns with that field's largest gap (D19, D30: the
  helpers are C1, so order 2 is ill-posed at band edges; measured 9.5 % order-2
  mismatch, see port/RULES.md), plus finite ``jax.grad`` and a non-zero
  difference between the VJP at the default and with that field hard (the
  field's smoothing carries derivative there; review C7, vote V5).  Plus finite
  gradients where qc + qr is tiny (review C3).

Plus the end-to-end ``jax.grad`` with central finite differences on four tuning
coefficients (D20) and eager vs jit parity (D21).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "graupel_1mom"
FIX = PV / "banked" / "fixtures"
sys.path.insert(0, str(PV / "port"))
import smooth_gaps as sg  # noqa: E402

_GAPS_JSON = Path(__file__).with_name("icon_graupel_smooth_gaps.json")
GAPS = json.loads(_GAPS_JSON.read_text()) if _GAPS_JSON.exists() else {}
CASES = {name: (arrays, init, opts) for name, arrays, init, opts in sg.cases(FIX)}
DEFAULTS = {"presence_rel_width": 0.01, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
STATE = ("t", "qv", "qc", "qi", "qr", "qs", "qg")


def test_defaults_and_hard_limit():
    assert ig.icon_graupel_widths(ig.IconGraupelConfig()) == DEFAULTS
    assert ig.ICON_GRAUPEL_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(sg.FIELDS) == set(DEFAULTS) == set(GAPS) - {"all_default"} and "all_default" in GAPS
    with pytest.raises(ValueError, match="temperature_width_K"):
        ig.icon_graupel_widths(ig.IconGraupelConfig(temperature_width_K=-0.1))
    arrays, init, opts = CASES["base"]
    with pytest.raises(ValueError, match="widths must name exactly"):
        sg.run(arrays, init, opts, {"presence_rel_width": 0.01})


def test_hard_limit_is_literal():
    sw = ig._Switches(ig.ICON_GRAUPEL_HARD_LIMIT)
    hard = jnp.asarray([True, False])
    x = jnp.asarray([1.0, -1.0])
    assert sw.gt("comparison_rel_width", hard, x, x) is hard
    assert sw.le("temperature_width_K", hard, x, x) is hard
    assert sw.pos(x, x, x) is x
    assert not sw.diff and sw.safe(x, hard) is x
    soft = ig._Switches(DEFAULTS)
    assert soft.diff and soft.gt("comparison_rel_width", hard, x, x) is not hard


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    arrays, init, opts = CASES[name]
    hard = sg.run(arrays, init, opts, ig.ICON_GRAUPEL_HARD_LIMIT)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    gap = sg.column_gap(sg.run(arrays, init, opts, widths), hard)
    rec = np.zeros_like(gap)
    for i, v in GAPS[field][name].items():
        rec[int(i)] = v
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)
    assert np.array_equal(gap > 0.0, rec > 0.0)


def _cols(field, n=4):
    g = GAPS[field]["base"]
    return sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _sub(arrays, cols):
    return {k: v[np.asarray(cols, int)] for k, v in arrays.items()}


def _call(fields, coefs, opts, init, widths):
    st = sg.static_of(init, opts)
    st.update(iv_start=0, iv_end=fields.t.shape[0])
    return ig.icon_graupel(fields, coefs, zdt=opts["zdt"], qi0=opts["qi0"], qc0=opts["qc0"],
                           widths=widths, **st)


def _relative_state_fn(arrays, init, opts, widths):
    """Outputs as a function of a dimensionless relative perturbation ``u`` of
    the state (``x (1 + u)``: zeros stay zero), normalised per array."""
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    base = {k: jnp.asarray(v) for k, v in arrays.items()}
    hard = _call(ig.IconGraupelFields(**base), coefs, opts, init, ig.ICON_GRAUPEL_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in STATE}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
        out = _call(ig.IconGraupelFields(**st), coefs, opts, init, widths)
        return jnp.stack([getattr(out, k) * norm[k] for k in STATE])
    return f


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field):
    cols = _cols(field)
    assert cols, f"no base-fixture column has a {field} gap: gradient test would be vacuous"
    arrays, init, opts = CASES["base"]
    f = jax.jit(_relative_state_fn(_sub(arrays, cols), init, opts, DEFAULTS))
    u = jnp.zeros((len(STATE),) + arrays["t"][np.asarray(cols)].shape)
    check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), u.shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    f_hard = jax.jit(_relative_state_fn(_sub(arrays, cols), init, opts, dict(DEFAULTS, **{field: 0.0})))
    g_hard = np.asarray(jax.jit(lambda v: jax.vjp(f_hard, v)[1](ct)[0])(u))
    assert np.isfinite(g).all()
    # measured 0.32 (presence) .. 1.45e3 (temperature), job 11737005
    assert np.abs(g - g_hard).max() > 0.0, f"{field}: its smoothing carries no derivative on {cols}"


def test_gradient_finite_at_tiny_cloud_water():
    """qc = 1e-200, qr = 0 at one level: (qc + qr)**2 underflows; the gradient
    stays finite (non-finite in every column before the guards, job 11736909)."""
    arrays, init, opts = CASES["base"]
    sub = _sub(arrays, list(range(8)))
    sub["qc"], sub["qr"] = sub["qc"].copy(), sub["qr"].copy()
    sub["qc"][:, 3], sub["qr"][:, 3] = 1e-200, 0.0
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f0 = {k: jnp.asarray(v) for k, v in sub.items() if k in ig.IconGraupelFields._fields}

    def loss(d):
        out = _call(ig.IconGraupelFields(**dict(f0, **{k: f0[k] + d[k] for k in STATE})), coefs, opts, init,
                    DEFAULTS)
        return sum(jnp.sum(getattr(out, k)) for k in STATE) + jnp.sum(out.prr_gsp + out.prs_gsp)
    g = jax.jit(jax.grad(loss))({k: jnp.zeros_like(f0[k]) for k in STATE})
    bad = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items()}
    assert not any(bad.values()), bad


def test_rain_n0_multiplier_exact_at_factor_one():
    """MIN(1, MAX(1, x)) = 1 for every x (ICON); the tied smooth MIN gave 0.9975
    (review round 2, N7, job 11739002; vote V13)."""
    x = jnp.asarray([0.0, 1e-6, 0.5, 0.97, 1.03, 2.0])
    m = ig._rain_n0_multiplier(ig._Switches(DEFAULTS), jnp.asarray(1.0), x)
    assert np.array_equal(np.asarray(m), np.ones(6))


def test_snow_deposition_never_above_its_cap():
    """Rate just above 0 (sign weight fractional), cap below it: ICON returns the
    cap; the IF blended with the fractional weight returned more (review round 2,
    N3: 6.3 % of the supersaturation budget at qv = 1.01 qsat_ice, job 11739002;
    vote V11).  Negative rates stay untouched."""
    sw = ig._Switches(DEFAULTS)
    zsvmax = jnp.asarray([1e-6, 1e-6, 1e-6, -1e-6])
    zsvidep = jnp.asarray([1e-6 - 1e-12, 9.9e-7, 0.0, 0.0])
    ssdep = jnp.asarray([5e-12, 5e-9, 5e-7, -3e-7])
    out = np.asarray(ig._snow_dep_cap(sw, ssdep, zsvmax, zsvidep))
    cap = np.asarray(zsvmax - zsvidep)
    assert (out[:3] <= cap[:3]).all() and (out[:3] > 0).all(), (out, cap)
    assert out[3] == -3e-7


def test_zero_species_gradient_is_the_right_hand_one():
    """A level with q = 0 and nothing acting on it: d q_out / d q_in is the
    right-hand derivative (> 0), not the hard kink's 0 (review round 2, N8: 4248
    of 4248 zero-graupel cells of the real ICON input had 0, job 11739002; vote V14)."""
    arrays, init, opts = CASES["base"]
    sub = _sub(arrays, [0, 1])
    for q in ("qc", "qi", "qr", "qs", "qg"):
        sub[q] = np.zeros_like(sub[q])
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f0 = {k: jnp.asarray(v) for k, v in sub.items() if k in ig.IconGraupelFields._fields}
    for q in ("qg", "qs", "qi", "qr", "qc"):
        def out_q(d, q=q):
            out = _call(ig.IconGraupelFields(**dict(f0, **{q: f0[q] + d})), coefs, opts, init, DEFAULTS)
            return jnp.sum(getattr(out, q)[:, 5])
        g = np.asarray(jax.grad(out_q)(jnp.zeros_like(f0[q])))[:, 5]
        assert np.isfinite(g).all() and (g > 0).all(), (q, g)


E2E_COLS = list(range(0, 300, 38))[:8]
E2E_COEFS = ("zcsg", "zvz0i", "icesedi_exp", "zceff_min")


def _e2e_loss():
    arrays, init, opts = CASES["base"]
    sub = {k: jnp.asarray(v) for k, v in _sub(arrays, E2E_COLS).items()}
    fields = ig.IconGraupelFields(**sub)

    @jax.jit
    def loss(coefs):
        out = _call(fields, coefs, opts, init, DEFAULTS)
        return (jnp.sum(out.prr_gsp + out.prs_gsp + out.pri_gsp + out.prg_gsp)
                + jnp.mean(out.t - fields.t))
    return loss, ig.icon_graupel_coefficients(sg.config_of(init))


def test_end_to_end_grad_matches_finite_differences():
    loss, coefs = _e2e_loss()
    c = {k: jnp.asarray(v) for k, v in coefs.items()}
    g = jax.grad(loss)(c)
    assert all(np.isfinite(np.asarray(v)).all() for v in g.values())
    nonzero = 0
    for k in E2E_COEFS:
        h = 1e-6 * abs(coefs[k])
        fd = (float(loss(dict(c, **{k: c[k] + h}))) - float(loss(dict(c, **{k: c[k] - h})))) / (2 * h)
        ad = float(g[k])
        print(f"e2e d loss / d {k}: ad {ad:.10e} fd {fd:.10e}")
        assert ad == pytest.approx(fd, rel=1e-4, abs=1e-14)
        nonzero += ad != 0.0
    assert nonzero >= 2


def test_eager_vs_jit_parity_at_the_default():
    arrays, init, opts = CASES["base"]
    sub = {k: jnp.asarray(v) for k, v in _sub(arrays, E2E_COLS).items()}
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    fields = ig.IconGraupelFields(**sub)
    jit_out = jax.jit(lambda f, c: _call(f, c, opts, init, DEFAULTS))(fields, coefs)
    with jax.disable_jit():
        eager = _call(fields, coefs, opts, init, DEFAULTS)
    for k in ig.IconGraupelFields._fields:
        np.testing.assert_allclose(np.asarray(getattr(eager, k)), np.asarray(getattr(jit_out, k)),
                                   rtol=1e-9, atol=1e-18, err_msg=k)
