"""The smooth default of the ICON LES turbulence port (turbulence/icon_les_metric.py, RULE 5; switch table and votes in
``.physics-validator/icon_oracle/les_sgs_3d_metric/RULES.md``) and direct tests of the module.

Every switch on the model state has three tests:

* HARD LIMIT: ``ICON_LES_METRIC_HARD_LIMIT`` is ICON bitwise (test_icon_les_metric_oracle.py).
* GAP: recorded in ``icon_les_metric_smooth_gaps.json`` and measured again here, per banked case and column: the whole step
  with each field of the hard limit alone at its default and with all of them, and every switch by itself.
* GRADIENT: ``check_grads`` of the switch at banked points inside its band, and of the whole step at the default.
"""
from __future__ import annotations

import ast
import functools
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.turbulence import icon_les_metric as les

PORT = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "les_sgs_3d_metric" / "port"


def _load_gap_script(name="les_sgs_3d_metric_smooth_gaps"):
    spec = importlib.util.spec_from_file_location(name, PORT / "smooth_gaps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sg = _load_gap_script()
cp = sg.cp
CASES = cp.cases(cp.BANK)
GAPS = json.loads(Path(__file__).with_name("icon_les_metric_smooth_gaps.json").read_text())
ARMS, SITES = GAPS["arms"], GAPS["sites"]


@functools.cache
def _soft(case):
    return sg.step(case, sg.DEFAULT)


@functools.cache
def _operands(case):
    return sg.operands(case)


@pytest.fixture(autouse=True, scope="module")
def _double_precision():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


# ---- settings
def test_defaults_and_hard_limit():
    widths = dict.fromkeys(les.WIDTH_FIELDS, 0.01)
    assert sg.DEFAULT == {**widths, "deardorff_edge_winds": "interpolated"}
    assert sg.HARD == {**dict.fromkeys(widths, 0.0), "deardorff_edge_winds": "zero"}
    les.validate_config(les.IconLesMetricConfig())


@pytest.mark.parametrize("field, value", [
    ("positive_part_rel_width", -0.1), ("positive_part_rel_width", 1.5), ("limiter_rel_width", 2.0),
    ("limiter_rel_width", float("nan")), ("comparison_rel_width", True), ("deardorff_edge_winds", "module")])
def test_bad_setting_raises(field, value):
    with pytest.raises(ValueError, match=field):
        les.validate_config(les.IconLesMetricConfig(**{field: value}))


# ---- recorded gaps
@pytest.fixture(scope="module")
def measured(icon_gaps):
    return icon_gaps.measure(PORT / "smooth_gaps.py")


@pytest.mark.parametrize("arm", [*sg.HARD, "all"])
def test_gap_of_the_step_is_the_recorded_one(measured, icon_gaps, arm):
    assert measured["arms"].keys() == ARMS.keys() == {*sg.HARD, "all"}
    got, recorded = measured["arms"][arm], ARMS[arm]
    assert got.keys() == recorded.keys() == set(CASES)
    assert any(recorded.values())                                      # every field moves something
    for case in recorded:
        assert got[case].keys() == recorded[case].keys(), case
        for out in recorded[case]:
            icon_gaps.check(got[case][out], recorded[case][out], floor=sg.FLOOR)


@pytest.mark.parametrize("site", sorted(sg.SITES))
def test_gap_of_every_switch_alone_is_the_recorded_one(measured, icon_gaps, site):
    assert measured["sites"].keys() == SITES.keys() == sg.SITES.keys()
    got, recorded = measured["sites"][site], SITES[site]
    assert recorded and got.keys() == recorded.keys()                  # at least one banked column in the band
    for case in recorded:
        icon_gaps.check(got[case], recorded[case], floor=sg.FLOOR)


# ---- which choices are switches
def _calls_and_choices():
    """``(helper calls, comparisons and hard MAX / MIN / selections)`` per function, from the source"""
    named = {"fmax_gf10", "fmin_gf10", "where", "maximum", "minimum", "fmax", "fmin", "max", "min", "abs", "clip", "sign", "select",
             "cond", "switch", "piecewise", "heaviside", "relu", "greater", "greater_equal", "less", "less_equal", "equal",
             "not_equal", "sort", "argmax", "argmin", "nan_to_num", "round", "trunc", "floor", "ceil", "sqrt"}
    calls, choices = [], {}

    def look(node, function):
        name = getattr(node.func, "id", getattr(node.func, "attr", None)) if isinstance(node, ast.Call) else None
        if name in sg.HELPERS and function not in sg.HELPERS:
            calls.append((function, name))
        if isinstance(node, ast.Compare) or name in named:
            choices.setdefault(function, []).append(ast.unparse(node))
            if name != "where":
                return
        for child in ast.iter_child_nodes(node):
            look(child, function)
    for f in ast.parse(inspect.getsource(les)).body:
        if isinstance(f, ast.FunctionDef) and f.name != "validate_config":
            look(f, f.name)
    return calls, choices


def test_every_switch_is_in_the_table():
    calls, _ = _calls_and_choices()
    expected = [(function, helper) for function, helper, _ in sg.SITES.values()]
    assert sorted(calls) == sorted(expected)


def test_no_other_choice_on_the_state():
    """Everything written without a switch helper: the helpers' own hard forms, static settings, and what RULES.md lists
    under "Kept exact"."""
    static = re.compile(r"cfg\.\w+ == ('\w+'|0)|\w+ is (not )?None|st\.vn\.shape\[1\] < _MIN_LEVELS").fullmatch
    found = {f: sorted(c for c in cs if not static(c)) for f, cs in _calls_and_choices()[1].items()}
    assert {f: cs for f, cs in found.items() if cs} == {
        "_max": ["fmax_gf10(a, b)", "w == 0"],                         # w: the width
        "_min": ["fmin_gf10(a, b)", "w == 0"],
        "_floor_below_top": ["fmax_gf10(x[:, :1], cfg.km_min)"],       # half level 1 holds km_min, no state
        "_reset_negative": sorted([
            "jnp.where(new < 0.0, low, new)", "new < 0.0", "size > 0.0",
            "jnp.where(size > 0.0, if_(step_rel(new, size, cfg.comparison_rel_width), new, low), hard)"]),
        "diffuse_tke": ["fmax_gf10(jnp.concatenate([km_e, jnp.zeros_like(km_e[:, :1])], axis=1), cfg.km_min)"],
        "prognostic_tke": sorted([
            "fmin_gf10(l_grid[:, -1], cap)",                           # grid only
            "dthvdz > 0.0", "jnp.where(stable, _GRAV * dthvdz / thv[:, 1:-1], 1.0)",
            "jnp.where(stable, _min(cfg, l_grid, l_stable), l_grid)"])}


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("tke_")])
def test_ties_of_constants_are_not_shifted(case):
    """The viscosities of half level 1 are km_min itself; the edge viscosity of the TKE diffusion is a mean of floored
    values.  A smooth MAX there would add 0.25 % although no state is near a switch."""
    soft, hard = _soft(case), sg.step(case, sg.HARD)
    for k in ("km_iv", "km_ie", "km_ic", "kh_ie"):
        np.testing.assert_array_equal(soft[k][:, 0], hard[k][:, 0], err_msg=k)
    if case not in SITES["TKE diffusion MAX(km_min, km_c) (:3260)"]:
        np.testing.assert_array_equal(soft["diff_tke"], hard["diff_tke"])


# ---- derivative of every switch inside its band
def _points(site, n=6):
    """``[(helper, arguments, size of the value)]``: up to ``n`` banked points per case where smooth and hard form differ"""
    found = []
    for case in SITES[site]:
        name, args = _operands(case)[site]
        if name == "_floor_below_top":                                 # a smooth MAX below its first level
            name, args = "_max", (args[0], args[1][:, 1:], args[0])
        soft, hard = (np.asarray(sg.switch(name, w, args)) for w in (sg.DEFAULT, sg.HARD))
        size = np.maximum(np.abs(soft), np.abs(hard))
        at = np.argwhere(np.abs(soft - hard) > 1e-9 * size)
        at = tuple(at[np.linspace(0, len(at) - 1, min(n, len(at))).astype(int)].T)
        found.append((name, tuple(np.asarray(a)[at] if np.ndim(a) else a for a in args), size[at]))
    return found


CHECK_SWITCH = {"order": 1, "modes": ("fwd", "rev"), "eps": 1e-7, "atol": 1e-7, "rtol": 1e-7}      # of values of size 1; 1e-8 passes too


def _check_switch(name, args, size):
    """relative changes of every operand that is state; the derivative is finite and not zero"""
    state = [i for i, a in enumerate(args) if np.ndim(a)]

    def f(*us):
        x = list(args)
        for i, u in zip(state, us, strict=True):
            x[i] = jnp.asarray(args[i]) * (1.0 + u)
        return sg.switch(name, sg.DEFAULT, x) / size
    assert len(size) and all((np.asarray(args[i]) != 0.0).all() for i in state)      # a relative change of 0 tests nothing
    us = tuple(jnp.zeros(len(size)) for _ in state)
    check_grads(f, us, **CHECK_SWITCH)
    slopes = np.stack([np.diagonal(np.asarray(j)) for j in jax.jacrev(f, argnums=tuple(range(len(us))))(*us)])
    assert np.isfinite(slopes).all() and (np.abs(slopes).max(axis=0) > 0.0).all()


@pytest.mark.parametrize("site", sorted(sg.SITES))
def test_gradient_through_the_switch(site):
    points = _points(site)
    assert points
    for name, args, size in points:
        _check_switch(name, args, size)


def test_gradient_through_the_reset_of_negative_tke():
    """The bank has one point inside this band: five more, with the new TKE put at 0.1 to 0.9 of it."""
    _, (km_min, new, old, *increments) = _operands("tke_edges")["tke_new < 0 (:1092)"]
    terms = np.stack([np.asarray(x) for x in (old, *increments)])
    at = np.argwhere((terms != 0.0).all(axis=0))[::60][:5]             # neutral air has no buoyancy term
    old, *increments = terms[(slice(None), *at.T)]
    band = 0.01 * np.sqrt(old**2 + sum(x**2 for x in increments))
    new = np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * band
    _check_switch("_reset_negative", (km_min, new, old, *increments), 0.1 * old + new)


def test_kinks_stay_where_every_term_is_zero():
    """The bands are relative: where all terms of a comparison vanish at once, nothing is smoothed.  The stability term of neutral
    air is then |shear|, the new TKE of a cell without TKE and with one budget term is ICON's MAX(0, term).  Derivatives are finite."""
    h = jnp.array([-1e-3, -1e-9, 0.0, 1e-9, 1e-3])
    cases = {
        "root": (lambda x: sg.switch("stability_term_classic", sg.DEFAULT, (2.0 * x * x, 0.0 * x, 3.0)), jnp.abs(h), [-1, -1, 0, 1, 1]),
        "reset": (lambda x: sg.switch("_reset_negative", sg.DEFAULT, (0.001, x, 0.0 * x, x)), jnp.maximum(h, 0.0), [0, 0, 1, 1, 1])}
    for name, (f, value, slope) in cases.items():
        np.testing.assert_allclose(f(h), value, rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(jax.vmap(jax.grad(f))(h), slope, rtol=1e-12, atol=1e-12, err_msg=name)


def test_neutral_air_has_one_derivative():
    """``IF (dthvdz > 0)`` has no width: with TKE the stability length is far above the grid length around neutral air, without
    TKE there is no viscosity.  Cells 0 to 19 of ``tke_edges`` are exactly neutral; some of their levels have no TKE."""
    cfg, dt, st, m, grid, *_ = cp.load(cp.BANK, "tke_edges", sg.DEFAULT)
    neutral = np.arange(20)
    thv = np.asarray(st.tempv / st.exner)[neutral]
    assert (thv == 300.0).all() and (np.asarray(st.tke)[neutral, 1:-1] == 0.0).any()
    change = np.zeros(st.tempv.shape)
    change[neutral] = np.random.default_rng(1).normal(size=thv.shape)

    def f(e):
        out = les.les_metric_step(cfg, dt, st._replace(tempv=st.tempv + e * change), m, grid)
        return {k: out[k][neutral] for k in ("km_ic", "kh_ic", "tke_new")}
    base, slope = jax.jvp(f, (0.0,), (1.0,))
    size = float(jnp.abs(slope["tke_new"]).max())
    assert size > 0.0
    for e in (1e-4, -1e-4, 1e-5, -1e-5):                               # [K]; one derivative on both sides
        x = f(e)
        assert float(jnp.abs((x["tke_new"] - base["tke_new"]) / e - slope["tke_new"]).max()) < 1e-3 * size, e
        for k in ("km_ic", "kh_ic"):                                   # made from the old TKE: the stratification does not reach them
            np.testing.assert_array_equal(x[k], base[k])
            assert float(jnp.abs(slope[k]).max()) == 0.0


# ---- derivatives of the whole step at the default
# relative changes, but of T, Tv and the Exner function in units of 1/300: N2 is a small difference of theta_v
UNIT = dict.fromkeys(("temp", "tempv", "exner"), 1.0 / 300.0)


def _state(st):
    return {k: v for k, v in st._asdict().items() if v is not None}


def _projection(case):
    """One number per output (a random projection of the output over its largest value) as a function of relative changes of
    every state input"""
    cfg, dt, st, m, grid, profiles, *_ = cp.load(cp.BANK, case, sg.DEFAULT)
    x = _state(st)
    base = les.les_metric_step(cfg, dt, st, m, grid, profiles)
    r = np.random.default_rng(0)
    weight = {k: r.normal(size=v.shape) / (float(jnp.abs(v).max()) or 1.0) for k, v in base.items()}

    @jax.jit
    def f(us):
        out = les.les_metric_step(cfg, dt, st._replace(**{k: v * (1.0 + UNIT.get(k, 1.0) * us[k]) for k, v in x.items()}),
                                  m, grid, profiles)
        return jnp.stack([jnp.sum(out[k] * w) for k, w in weight.items()])
    return f, {k: jnp.zeros_like(v) for k, v in x.items()}


CHECK_STEP = {"order": 1, "modes": ("fwd", "rev"), "eps": 1e-7, "atol": 1e-5, "rtol": 1e-5}        # 1e-6 passes too


@pytest.mark.parametrize("case", ["smag_band", "smag_explicit", "tke_band", "tke_explicit"])
def test_gradients_of_the_step_at_the_default(case):
    f, us = _projection(case)
    check_grads(f, (us,), **CHECK_STEP)


@pytest.mark.parametrize("case", CASES)
def test_derivatives_are_finite_in_every_case(case):
    """Reverse mode with respect to every state input; air at rest and cells without TKE included."""
    cfg, dt, st, m, grid, profiles, *_ = cp.load(cp.BANK, case, sg.DEFAULT)
    out, pullback = jax.vjp(lambda x: les.les_metric_step(cfg, dt, st._replace(**x), m, grid, profiles), _state(st))
    g = pullback(jax.tree.map(jnp.ones_like, out))[0]
    assert not [k for k, v in {**out, **g}.items() if not np.isfinite(np.asarray(v)).all()]
    unused = {"qv", "qc", "lhfl_s"} if cfg.dry else set()
    if case == "tke_edges":          # flat and implicit: the full-level TKE enters with the slopes and in the explicit scheme only
        unused |= {"tke_full", "tke_below"}
    assert {k for k, v in g.items() if not np.abs(np.asarray(v)).max() > 0.0} == unused


@pytest.mark.parametrize("case", ["smag_implicit", "smag_rest", "tke_edges", "tke_explicit"])
def test_single_precision_keeps_its_type_and_finite_derivatives(case):
    cfg, dt, st, m, grid, profiles, *_ = cp.load(cp.BANK, case, sg.DEFAULT)
    st, m, grid, profiles = jax.tree.map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x,
                                         (st, m, grid, profiles))
    out, pullback = jax.vjp(lambda x: les.les_metric_step(cfg, dt, st._replace(**x), m, grid, profiles), _state(st))
    g = pullback(jax.tree.map(jnp.ones_like, out))[0]
    assert {v.dtype for v in (*out.values(), *g.values())} == {jnp.dtype("float32")}
    assert not [k for k, v in {**out, **g}.items() if not np.isfinite(np.asarray(v)).all()]


@pytest.mark.parametrize("case", ["smag_implicit", "smag_explicit", "tke_implicit", "tke_explicit"])
def test_jit_equals_eager_at_the_default(case):
    cfg, dt, st, m, grid, profiles, *_ = cp.load(cp.BANK, case, sg.DEFAULT)
    eager = les.les_metric_step(cfg, dt, st, m, grid, profiles)
    jitted = jax.jit(lambda st: les.les_metric_step(cfg, dt, st, m, grid, profiles))(st)
    for k, v in eager.items():
        np.testing.assert_allclose(jitted[k], v, rtol=0.0, atol=1e-10 * float(jnp.abs(v).max()), err_msg=k)


# ---- direct tests of the module at the default
@pytest.mark.parametrize("case", CASES)
def test_floors_hold_and_tke_stays_positive(case):
    km_min = cp.load(cp.BANK, case)[0].km_min
    out = _soft(case)
    for k in ("km_c", "km_iv", "km_ie", "km_ic", *(["kh_ie"] if "kh_ie" in out else [])):
        assert float(out[k].min()) >= km_min * (1.0 - 1e-15), k
    if "tke_new" in out:
        assert float(out["tke_new"].min()) >= 0.0 and float(out["tke_full_new"].min()) >= 0.0


@pytest.mark.parametrize("case", ["smag_implicit", "smag_explicit", "tke_implicit", "tke_explicit"])
def test_air_at_rest_stays_at_rest(case):
    st = cp.load(cp.BANK, case)[2]
    out = sg.step(case, sg.DEFAULT, **{k: 0.0 * getattr(st, k) for k in ("w", "vn", "u", "v", "umfl_s", "vmfl_s")})
    for k in ("ddt_u", "ddt_v", "ddt_w", "vn_new", "w_new"):
        assert float(jnp.abs(out[k]).max()) == 0.0, k


@pytest.mark.parametrize("case", ["smag_implicit", "smag_explicit", "tke_implicit", "tke_explicit"])
def test_surface_fluxes_have_icons_sign(case):
    """Heat and moisture fluxes are positive upward and enter the lowest level; the stress is what the surface takes from the
    air in the direction of the wind."""
    st = cp.load(cp.BANK, case)[2]
    base = _soft(case)
    more = sg.step(case, sg.DEFAULT, shfl_s=st.shfl_s + 50.0, lhfl_s=st.lhfl_s + 50.0, umfl_s=st.umfl_s + 0.1)
    assert bool((more["ddt_temp"][:, -1] > base["ddt_temp"][:, -1]).all())
    assert bool((more["ddt_qv"][:, -1] > base["ddt_qv"][:, -1]).all())
    np.testing.assert_array_equal(more["ddt_qc"], base["ddt_qc"])
    area = cp.load(cp.BANK, case)[4].cell_area
    assert float(((more["ddt_u"] - base["ddt_u"])[:, -1] * area).sum()) < 0.0


def test_water_is_conserved_on_flat_layers_only():
    """Residual over the sum of the absolute changes.  Over slopes ICON's horizontal flux divergence has no layer thickness."""
    for case in ("smag_flat", "tke_edges"):
        assert all(abs(residual) < 1e-12 * size for residual, size in sg.water_residual(case, sg.DEFAULT).values()), case
    residual, size = sg.water_residual("smag_implicit", sg.DEFAULT)["qv"]
    assert residual / size == pytest.approx(2.37e-3, rel=0.01)


def test_the_edge_wind_option_reaches_the_winds_only():
    a, b = _soft("tke_explicit"), sg.step("tke_explicit", {**sg.DEFAULT, "deardorff_edge_winds": "zero"})
    changed = {k for k in a if not np.array_equal(a[k], b[k])}
    assert changed == {"vn_new", "ddt_u", "ddt_v", "hor_tend_w", "ddt_w", "w_new"}


def test_the_harness_leaves_no_generic_module_name(monkeypatch):
    """A test of another scheme that says ``import compare_port`` must not get this one."""
    generic, path = ("compare_port", "smooth_gaps", "run_oracle", "fixtures", "extract"), list(sys.path)
    for name in generic:                                               # this file or another may have loaded them already
        monkeypatch.delitem(sys.modules, name, raising=False)
    _load_gap_script("les_sgs_3d_metric_smooth_gaps_again")
    assert not set(generic) & set(sys.modules)
    assert sys.path == path
