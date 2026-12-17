"""RULE 5 tests of the smoothed ICON 2-moment port (stage S6): the graupel ports' five switch
fields and method (icon_switches; votes V80-V93 in .physics-validator/icon_oracle/sb2m/port/
RULES.md).

* HARD LIMIT: every field at 0 is ICON's form, bitwise with the compiled oracle
  (test_icon_2mom.py::test_icon_2mom_oracle_bitwise runs compare_port.py with
  ICON_2MOM_HARD_LIMIT).
* GAP: per whole-call fixture column, that field at its default (others 0) vs the hard limit,
  stored in icon_2mom_smooth_gaps.json (port/smooth_gaps.py --write), asserted at rtol 1e-6 /
  atol 1e-12 plus the non-zero pattern; the all-fields-default gap likewise (V90).
* GRADIENT: at the default, on the 4 mcrph_ice_dt30 columns with that field's largest gap
  (V91): forward derivative converges to central differences per output array, check_grads
  order 1 (rev) or, where its single eps crosses a band edge, an FD-step sweep of its own
  projection converging to the VJP, and the VJP differs from the one with that field hard.
Plus eager vs jit parity and an end-to-end gradient vs finite differences.  Column water
closure at the default and the hard limit: test_icon_2mom.py::test_column_water_closure.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
_spec = importlib.util.spec_from_file_location("sb2m_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
# the FD-convergence criterion of the graupel ports (votes V27/V35/V36/V38 of graupel_1mom)
_spec = importlib.util.spec_from_file_location("aes_smooth_test", Path(__file__).with_name(
    "test_icon_aes_graupel_smooth.py"))
_aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aes)
fd_bad = _aes.fd_bad

GAPS = json.loads(Path(__file__).with_name("icon_2mom_smooth_gaps.json").read_text())
CASES = {name: (state, dt) for name, state, dt in sg.cases(PV / "banked" / "fixtures")}
DEFAULTS = {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
STATE = ("tk", "qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
         "ninact")
LEVEL_OUT = STATE
SFC_OUT = ("prec_r", "prec_i", "prec_s", "prec_g", "prec_h")


def test_defaults_and_hard_limit():
    assert m.icon_2mom_widths(m.Icon2momConfig()) == DEFAULTS
    assert m.ICON_2MOM_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(DEFAULTS) == set(GAPS) - {"all_default"}
    state, dt = CASES["mcrph_dt30"]
    c = m.icon_2mom_constants()
    with pytest.raises(ValueError, match="temperature_width_K"):
        m.icon_2mom(state, c, dt, widths=dict(DEFAULTS, temperature_width_K=-0.1))
    with pytest.raises(ValueError, match="widths must name exactly"):
        m.icon_2mom(state, c, dt, widths={"presence_width": 1e-9})


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    state, dt = CASES[name]
    hard = sg.run(state, dt, m.ICON_2MOM_HARD_LIMIT)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    gap = sg.column_gap(sg.run(state, dt, widths), hard)
    rec = np.zeros_like(gap)
    for i, v in GAPS[field][name].items():
        rec[int(i)] = v
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)
    assert np.array_equal(gap > 0.0, rec > 0.0)


def _cols(field, n=4):
    g = GAPS[field]["mcrph_ice_dt30"]
    return sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _relative_fn(cols, widths):
    """Level outputs and surface fluxes (flattened, normalised per array by the hard-limit
    maximum) as a function of a relative perturbation ``u`` of the state, ``x (1 + u)``."""
    state, dt = CASES["mcrph_ice_dt30"]
    base = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in state.items()}
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    hard = m.icon_2mom(base, c, dt, widths=m.ICON_2MOM_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(hard[k]).max()), 1e-300) for k in LEVEL_OUT + SFC_OUT}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
        out = m.icon_2mom(st, c, dt, widths=widths)
        return jnp.concatenate([(out[k] * norm[k]).ravel() for k in LEVEL_OUT + SFC_OUT])
    return f, base["tk"].shape


def _vjp_sweep(f, u):
    """check_grads' own projection (RandomState(0): tangent, then cotangent) by central
    differences over eps 1e-6 .. 1e-10, relative to the VJP inner product."""
    rng = np.random.RandomState(0)
    y, vjp = jax.vjp(f, u)
    t = rng.randn(*u.shape)
    ct = rng.randn(*np.shape(y))
    ip = float(np.dot(t.ravel(), np.asarray(vjp(jnp.asarray(ct))[0]).ravel()))
    return [abs(float(np.dot(((np.asarray(f(u + e * t)) - np.asarray(f(u - e * t))) / (2 * e)).ravel(),
                             ct.ravel())) - ip) / abs(ip) for e in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)]


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field):
    cols = _cols(field)
    assert cols, f"no mcrph_ice_dt30 column has a {field} gap: gradient test would be vacuous"
    f, shp = _relative_fn(cols, DEFAULTS)
    f = jax.jit(f)
    u = jnp.zeros((len(STATE),) + shp)
    n = shp[0] * shp[1]
    bad = fd_bad(f, u, LEVEL_OUT + SFC_OUT, [n] * len(LEVEL_OUT) + [shp[0]] * len(SFC_OUT),
                 first_order=True)
    assert not bad, bad
    try:
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    except AssertionError:
        # a single eps crossing a band edge: the projection must converge to the VJP instead
        r = _vjp_sweep(f, u)
        assert min(r) <= 1e-3 and any(r[i] >= 5.0 * r[i + 1] for i in range(len(r) - 1)), r
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    fh = jax.jit(_relative_fn(cols, dict(DEFAULTS, **{field: 0.0}))[0])
    gh = np.asarray(jax.jit(lambda v: jax.vjp(fh, v)[1](ct)[0])(u))
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0
    assert np.abs(g - gh).max() > 0.0, f"{field}: its smoothing carries no derivative on {cols}"


def test_gradient_finite_on_every_fixture_column():
    """No NaN / inf in the reverse-mode gradient of the column-total outputs anywhere (the
    log / division / sqrt arguments behind exactly-zero weights are replaced)."""
    for name in ("mcrph_dt30", "mcrph_ice_dt30"):
        state, dt = CASES[name]
        c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
        base = {k: jnp.asarray(v) for k, v in state.items()}

        def loss(u):
            st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
            out = m.icon_2mom(st, c, dt)
            return sum(jnp.sum(out[k]) / (jnp.abs(out[k]).max() + 1e-300) for k in LEVEL_OUT + SFC_OUT)
        g = np.asarray(jax.jit(jax.grad(loss))(jnp.zeros((len(STATE),) + base["tk"].shape)))
        assert np.isfinite(g).all(), name
        assert (g != 0.0).any(), name


def test_end_to_end_grad_matches_finite_differences():
    """d(total surface precipitation)/d(uniform warming) of the ice fixture: reverse mode vs
    central differences, best of eps 1e-3 .. 1e-6 K within 1e-4 relative (the graupel precedent)."""
    state, dt = CASES["mcrph_ice_dt30"]
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    base = {k: jnp.asarray(v) for k, v in state.items()}

    def loss(dT):
        out = m.icon_2mom(dict(base, tk=base["tk"] + dT), c, dt)
        return sum(jnp.sum(out[k]) for k in SFC_OUT)
    lj = jax.jit(loss)
    g = float(jax.jit(jax.grad(loss))(0.0))
    fds = [(float(lj(e)) - float(lj(-e))) / (2 * e) for e in (1e-3, 1e-4, 1e-5, 1e-6)]
    assert g != 0.0 and np.isfinite(g)
    assert min(abs(fd - g) for fd in fds) <= 1e-4 * abs(g), (g, fds)


def test_eager_vs_jit_parity_at_the_default():
    state, dt = CASES["mcrph_ice_dt30"]
    sub = {k: jnp.asarray(v[:4]) for k, v in state.items()}
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    jit_out = jax.jit(lambda s: m.icon_2mom(s, c, dt))(sub)
    with jax.disable_jit():
        eager = m.icon_2mom(sub, c, dt)
    for k in LEVEL_OUT + SFC_OUT:
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(jit_out[k]), rtol=1e-9, atol=1e-18,
                                   err_msg=k)
