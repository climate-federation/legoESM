"""RULE 5 tests of the smoothed ICON turbdiff port (votes S1-S8, U1-U5 in
``.physics-validator/icon_oracle/turbdiff/RULES.md``), mirroring
test_icon_turb_transfer_smooth.py.

* HARD LIMIT: all widths 0 is the literal hard form, bitwise with the compiled oracle
  (test_icon_turb_diffusion.py::test_turbdiff_bitwise_vs_oracle).
* GAP: per banked turbdiff call, output and column, each width field at its default
  (others 0) and all fields at their defaults vs the hard limit, stored in
  icon_turb_diffusion_smooth_gaps.json, asserted at rtol 1e-6 / atol 1e-12 plus the
  non-zero pattern. The original cases use smooth_gaps.py --routine turbdiff --write.
  The five forcing-smoothed calls use the same run and column_gaps helpers at
  frcsmot=0.2 on both sides and are stored under all_default.
* GRADIENT: at the default, ``check_grads`` order 2 on the init call and a time-step call
  (relative perturbation of the state inputs) per width field, and the VJP differs from
  the one with that field hard (its smoothing carries derivative); ``check_grads`` runs
  un-jitted (vote Z4).
Plus eager vs jit parity at the default and finite gradients on edge states (vote U5).
"""
import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_diffusion as td  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"
_spec = importlib.util.spec_from_file_location("turb_smooth_gaps", PV / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_turb_diffusion_smooth_gaps.json").read_text())
# the banked inputs' ICON-undefined elements (sentinels, never read: the hard limit is
# bitwise with them in) set to 0, so derivatives through them are finite
CALLS = {c["file"]: (c, {k: jnp.where(jnp.isfinite(v), v, 0.0) for k, v in a.items()})
         for c, _, a in sg.turbdiff_calls(PV / "banked")}
SMOOTHED_CALLS = {
    f"mode{mode}/{c['file']}": (c, a, mode)
    for mode in (1, 2)
    for c, _, a in sg.turbdiff_calls(PV / "banked" / "smoothing" / f"mode{mode}")
}
DEFAULTS = {"limiter_rel_width": 0.01, "positive_part_rel_width": 0.01,
            "comparison_rel_width": 0.01}
STATE = ("u", "v", "t", "qv", "qc", "tke", "tkvm", "tkvh", "rcld", "t_g", "qv_s", "ps")
STEP_STATE = STATE + ("tketens", "hdef2", "hdiv", "ut_sso", "vt_sso")
GRAD_CALLS = ("01_turbdiff.npz", "02_turbdiff.npz")   # init and first time step (vote Z5)
GAP_MIN = 1e-12   # a gap at or below this is round-off, not a switch in its band (Z5)
# Cases where the field has no gap on the bank (votes Z5, Z6): no positive-part band is
# reached on the init call (covered on 02); no comparison switch carries derivative on the
# time-step call, not even tkvmini's gz0 < 0.01 with gz0 put inside its band (5e-17 in
# all four l_pat > 0 columns; covered on 01 and by test_tkvmini_gz0_switch_gradient).
SKIP = {("positive_part_rel_width", "01_turbdiff.npz"),
        ("comparison_rel_width", "02_turbdiff.npz")}
CHECK = {"order": 2, "eps": 1e-7, "atol": 1e-6, "rtol": 1e-3}   # AES graupel test values


def test_defaults_and_bank():
    assert sg.default_widths() == DEFAULTS
    assert set(DEFAULTS) == set(GAPS) - {"all_default"}
    assert {c["linit"] for c, _ in CALLS.values()} == {1, 0}
    assert set(GAPS["all_default"]) == CALLS.keys() | SMOOTHED_CALLS.keys()


def _assert_recorded_gap(gaps, recorded):
    assert set(gaps) == set(recorded)
    for k, gap in gaps.items():
        rec = np.zeros_like(gap)
        for i, v in recorded[k].items():
            rec[int(i)] = v
        np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12, err_msg=k)
        assert np.array_equal(gap > 0.0, rec > 0.0), k


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    c, a = CALLS[name]
    hard = sg.run(it.ICON_TURB_HARD_LIMIT, c, a)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    _assert_recorded_gap(sg.column_gaps(sg.run(widths, c, a), hard), GAPS[field][name])


@pytest.mark.parametrize("name", sorted(SMOOTHED_CALLS))
def test_forcing_smoothed_default_gap_per_column_is_the_recorded_one(name):
    c, a, mode = SMOOTHED_CALLS[name]
    options = {"frcsmot": 0.2, "imode_frcsmot": mode}
    hard = sg.run(dict(it.ICON_TURB_HARD_LIMIT, **options), c, a)
    soft = sg.run(dict(DEFAULTS, **options), c, a)
    _assert_recorded_gap(sg.column_gaps(soft, hard), GAPS["all_default"][name])


def test_vert_smooth_magnitude_bounds_signed_forcing():
    x = jnp.asarray([[0.0, 1.0, -2.0, 1.0, 0.0]])
    disc = jnp.ones_like(x)
    # Both effective factors (3/4 and 9/16) make the central coefficient negative.
    for mask in (None, jnp.asarray([0.75])):
        opts = {"k_tp": 1, "k_sf": x.shape[1], "smotfac": mask}
        signed = it.vert_smooth(x, disc, 0.75, **opts)
        scale = it.vert_smooth(jnp.abs(x), disc, 0.75, magnitude=True, **opts)
        assert jnp.all(jnp.abs(signed) <= scale), mask


def _relative_fn(name, widths):
    """Every output (flattened, normalised per array by its hard-limit max) as a function
    of relative perturbations ``x (1 + u)`` of the state inputs."""
    c, a = CALLS[name]
    state = STATE if c["linit"] == 1 else STEP_STATE
    hard = sg.run(it.ICON_TURB_HARD_LIMIT, c, a)
    norm = {k: 1.0 / max(float(np.abs(v).max()), 1e-300) for k, v in hard.items()}
    run = sg.diff_fn(it.IconTurbConfig()._replace(**widths), c)

    def f(*us):
        out = sg.defined(c, run(dict(a, **{k: a[k] * (1.0 + u) for k, u in zip(state, us)})))
        return jnp.concatenate([(out[k] * norm[k]).ravel() for k in sorted(norm)])
    return f, tuple(jnp.zeros_like(a[k]) for k in state)


@pytest.mark.parametrize("name", GRAD_CALLS)
@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field, name):
    if (field, name) in SKIP:
        pytest.skip("the field has no gap and no in-band case on this call (votes Z5, Z6)")
    assert max((v for o in GAPS[field][name].values() for v in o.values()),
               default=0.0) > GAP_MIN, f"{field} has no gap on {name}: test would be vacuous"
    f, us = _relative_fn(name, DEFAULTS)
    # un-jitted: jaxlib 0.9.1's CPU backend segfaults in the jitted reverse-over-forward
    # program of a time-step call at the default XLA optimisation (passes at
    # --xla_backend_optimization_level=0 and eager; vote Z4)
    check_grads(f, us, **CHECK)
    f = jax.jit(f)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, *us).shape)
    g = jax.jit(lambda *v: jax.vjp(f, *v)[1](ct))(*us)
    fh = jax.jit(_relative_fn(name, dict(DEFAULTS, **{field: 0.0}))[0])
    gh = jax.jit(lambda *v: jax.vjp(fh, *v)[1](ct))(*us)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert all(np.isfinite(np.asarray(x)).all() for x in gh)
    gmax = max(float(jnp.abs(x).max()) for x in g)
    assert max(float(jnp.abs(x - y).max()) for x, y in zip(g, gh)) > 1e-6 * gmax, \
        f"{field}: its smoothing carries no derivative on {name}"


def test_forcing_smoothing_gradients():
    bank = PV / "banked" / "smoothing" / "mode2"
    c, _, a = next(case for case in sg.turbdiff_calls(bank) if case[0]["file"] == "step.npz")
    a = {k: jnp.where(jnp.isfinite(v), v, 0.0) for k, v in a.items()}
    cfg = it.IconTurbConfig()
    smooth = sg.diff_fn(cfg._replace(frcsmot=0.2), c)
    unsmoothed = sg.diff_fn(cfg, c)

    def tke(run, change):
        return run(dict(a, u=a["u"] * (1.0 + change))).tke

    change = jnp.zeros_like(a["u"])
    direction = jax.random.normal(jax.random.PRNGKey(0), change.shape)
    _, tangent = jax.jvp(lambda x: tke(smooth, x), (change,), (direction,))
    _, baseline = jax.jvp(lambda x: tke(unsmoothed, x), (change,), (direction,))
    assert jnp.all(jnp.isfinite(tangent))
    assert jnp.max(jnp.abs(tangent - baseline)) > 1e-6 * jnp.max(jnp.abs(tangent))
    check_grads(lambda x: tke(smooth, x), (change,), **CHECK)


@pytest.mark.parametrize("rcld", [0.0, 1.0])
def test_circulation_term_gradient_at_clear_and_overcast(rcld):
    """circulation_term's SQRT(fakt tls l_hori) at fakt = 1 - 2|rcld - 0.5| = 0 exactly,
    with l_pat = 0 so the MAX picks that SQRT: finite gradient w.r.t. every input at the
    default widths (votes U1, AA5)."""
    x = tuple(jnp.asarray([v]) for v in (rcld, 50.0, 0.0, 2.0e4, 1.0e-4, 10.0, 1.2))
    assert float(1.0 - 2.0 * jnp.abs(x[0] - 0.5)[0]) == 0.0
    g = jax.grad(lambda *a: it.circulation_term(it.IconTurbConfig(), *a).sum(),
                 argnums=tuple(range(7)))(*x)
    assert all(np.isfinite(np.asarray(v)).all() for v in g)


@pytest.mark.parametrize("gz0", [0.0095, 0.00995, 0.0105])
def test_tkvmini_gz0_switch_gradient(gz0):
    """tkvmini's MERGE on gz0 < 0.01 .AND. l_pat > 0 (vote U4) with the floors binding
    (tkvm, tkvh tiny): band 0.0098 < gz0 < 0.01 (comparison width 0.01, scale |gz0| +
    0.01); derivative w.r.t. gz0 non-zero exactly inside it, where the hard one is 0
    (vote Z6, as turbtran's G2)."""
    cfg = it.IconTurbConfig()._replace(**sg.one_field("comparison_rel_width"))
    one, two = jnp.ones(1), jnp.ones((1, 2))

    def f(g):
        return jnp.concatenate(td.tkv_minimum(
            cfg, lini=False, hhl=jnp.asarray([[30.0, 20.0, 10.0, 0.0]]), gz0=g,
            l_pat=0.3 * one, tkred_sfc=one, tkred_sfc_h=one, xri=two, trop_mask=0 * one,
            innertrop_mask=0 * one, tkvm=1e-6 * two, tkvh=1e-6 * two), axis=1)
    g = jnp.asarray([gz0])
    check_grads(f, (g,), **CHECK)
    d = jax.jacfwd(f)(g)
    assert np.isfinite(np.asarray(d)).all()
    assert (float(jnp.abs(d).max()) > 0.0) == (gz0 == 0.00995)


def test_eager_vs_jit_parity_at_the_default():
    c, a = CALLS["05_turbdiff.npz"]
    run = sg.diff_fn(it.IconTurbConfig(), c)
    jit_out = sg.defined(c, jax.jit(run)(a))
    with jax.disable_jit():
        eager = sg.defined(c, run(a))
    for k, v in jit_out.items():   # atol relative to the array's scale (vote Z3)
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(v), rtol=1e-9,
                                   atol=1e-12 * float(jnp.abs(v).max()), err_msg=k)


def test_edge_states_have_finite_gradients():
    """Edge states on a time-step call at the default (vote U5): column 0 calm at every
    level with no horizontal deformation or divergence (shear SQRT at 0, U1), columns 1
    and 2 with input cover 0 and 1 (re-diagnosed before the circulation term, whose SQRT
    at 0 is tested directly below, vote AA5), column 3 with no SSO tendency.  Gradients
    w.r.t. every floating-point input."""
    c, a = CALLS["05_turbdiff.npz"]
    a = dict(a)
    for k in ("u", "v", "hdef2", "hdiv"):
        a[k] = a[k].at[0].set(0.0)
    a["rcld"] = a["rcld"].at[1].set(0.0).at[2].set(1.0)
    for k in ("ut_sso", "vt_sso"):
        a[k] = a[k].at[3].set(0.0)
    run = sg.diff_fn(it.IconTurbConfig(), c)
    keys = tuple(k for k, v in a.items()
                 if hasattr(v, "dtype") and jnp.issubdtype(v.dtype, jnp.floating))

    def f(x):
        return sum(jnp.sum(v) for v in sg.defined(c, run(dict(a, **x))).values())
    assert np.isfinite(float(jax.jit(f)({k: a[k] for k in keys})))
    g = jax.jit(jax.grad(f))({k: a[k] for k in keys})
    bad = [k for k in keys if not np.isfinite(np.asarray(g[k])).all()]
    assert not bad, bad
