"""The smooth default of the ICON TKESV port (turbulence/icon_tkesv.py, RULE 5; switch table and votes in
``.physics-validator/icon_oracle/nwp_tkesv/RULES.md``) and direct tests of the module.

Every switch on the model state has three tests:

* HARD LIMIT: all widths 0 is ICON bitwise (test_icon_tkesv_oracle.py).
* GAP: recorded in ``icon_tkesv_smooth_gaps.json`` and measured again here: per banked call, output and column with each
  width field alone and with all of them, and per switch site alone (port/smooth_gaps.py).
* GRADIENT: ``check_grads`` of the switch itself at the points of the banked and planted columns that lie inside its band,
  and of both whole routines at the default.
"""
import ast
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.turbulence import icon_tkesv as tk

jax.config.update("jax_enable_x64", True)

PORT = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_tkesv" / "port"
_spec = importlib.util.spec_from_file_location("tkesv_smooth_gaps", PORT / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp

GAPS = json.loads(Path(__file__).with_name("icon_tkesv_smooth_gaps.json").read_text())
ARMS, SITES = GAPS["arms"], GAPS["sites"]
CHECK = {"order": 2, "eps": 1e-7, "atol": 1e-7, "rtol": 1e-4}     # of values of size 1; 10 times smaller bounds pass too


# ---- widths and gaps
def test_defaults_and_hard_limit():
    assert sg.DEFAULT == {"limiter_rel_width": 0.01, "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01,
                          "presence_width": 1.0e-9}
    assert tk.ICON_TKESV_HARD_LIMIT == dict.fromkeys(sg.DEFAULT, 0.0)
    assert set(ARMS) == {*sg.DEFAULT, "all"} and set(ARMS["all"]) == set(sg.META)
    for bad in (dict(limiter_rel_width=-0.1), dict(presence_width=float("nan")), dict(comparison_rel_width=True)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            tk.switches(tk.IconTkesvConfig(**bad))


@pytest.mark.parametrize("arm, call", [(arm, call) for arm in ARMS for call in ARMS[arm]])
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, arm, call):
    gaps, recorded = icon_gaps.measure(PORT / "smooth_gaps.py")[arm][call], ARMS[arm][call]
    assert gaps.keys() == recorded.keys()
    for out in recorded:
        icon_gaps.check(gaps[out], recorded[out], floor=sg.FLOOR)


def test_gap_of_every_switch_alone_is_the_recorded_one(icon_gaps):
    table = icon_gaps.measure(PORT / "smooth_gaps.py", "--sites")
    assert table.keys() == SITES.keys()                          # a new or changed switch needs a recorded gap
    for site, row in SITES.items():
        assert table[site]["field"] == row["field"], site
        np.testing.assert_allclose(table[site]["gap"], row["gap"], rtol=1e-6, atol=1e-12, err_msg=site)


# ---- derivative of every switch inside its band
@pytest.fixture(scope="module")
def operands():
    """{site: [(helper, arguments)]} at the default, over the banked and planted columns of both routines"""
    calls = {}
    for kind in sg.BASE:
        for site, c in sg.operands(kind).items():
            calls.setdefault(site, []).extend(c)
    return calls


def _in_band(name, args, n=6):
    """``args`` at up to ``n`` points inside the band, and the size of the value: a weight well between 0 and 1, or a value
    other than the hard one"""
    soft, hard = (np.stack([np.asarray(x) for x in sg.apply(w, name, args)]) for w in (sg.DEFAULT, sg.HARD))
    soft, hard = np.broadcast_arrays(soft, hard)
    size = np.maximum(np.abs(soft), np.abs(hard))
    inside = (soft > 1e-4) & (soft < 1.0 - 1e-4) if name in ("gt", "pres", "cgt") else np.abs(soft - hard) > 1e-9 * size
    at = np.argwhere(inside.any(axis=0))
    if not len(at):
        return None
    at = tuple(at[np.linspace(0, len(at) - 1, min(n, len(at))).astype(int)].T)
    args = [x if x is None or isinstance(x, str) else jnp.asarray(np.broadcast_to(np.asarray(x), soft.shape[1:])[at])
            for x in args]
    return args, size[(slice(None), *at)]


def _check_switch(name, args, size):
    """check_grads for relative changes of every operand; finite, and not zero"""
    first = {"gt": 2}.get(name, int(name in sg.METHODS))         # width field (gt only) and hard form of a method
    assert len(args) > first

    def f(*us):
        x = [*args[:first], *(a * (1.0 + u) for a, u in zip(args[first:], us, strict=True))]
        return jnp.stack(sg.apply(sg.DEFAULT, name, x)) / size
    us = tuple(jnp.zeros_like(a) for a in args[first:])
    check_grads(f, us, **CHECK)
    jac = [np.asarray(j) for j in jax.jacrev(f, argnums=tuple(range(len(us))))(*us)]
    assert all(np.isfinite(j).all() for j in jac) and max(np.abs(j).max() for j in jac) > 0.0


# MAX(x, 1e-25) with x far from 1e-25 in every column; their band is 1e-27 wide
FLOORS = {"init_turb_tkesv: _max(sw, s2, _SMALL)", "init_turb_tkesv: _max(sw, tt, _SMALL)",
          "init_turb_tkesv: _max(sw, _SMALL, qq)",
          "init_turb_tkesv: _max(sw, _SMALL, sw.sqrt_pos(jnp.sqrt(fmax(0.0, var)), var, var_size))"}


@pytest.mark.parametrize("site", sorted(SITES))
def test_gradient_through_the_switch(operands, site):
    points = [(name, p) for name, args in operands[site] if (p := _in_band(name, args)) is not None]
    assert bool(points) == (site not in FLOORS), f"{site}: {len(points)} calls with points in the band"
    for name, (args, size) in points:
        _check_switch(name, args, size)
    if site in FLOORS:
        assert SITES[site]["gap"] == 0.0 and {name for name, _ in operands[site]} == {"_max"}
        x = jnp.asarray([0.996e-25, 1.0e-25, 1.004e-25])
        _check_switch("_max", [x, jnp.full(3, 1.0e-25)], np.asarray(x))


def test_every_switch_is_in_the_table(operands):
    """also: no two switches of a function have the same source text, which would merge them into one row"""
    assert operands.keys() == SITES.keys()
    helpers = {*sg.FUNCTIONS, *sg.METHODS}
    calls = [n for f in ast.parse(inspect.getsource(tk)).body if isinstance(f, ast.FunctionDef) and f.name not in sg.ATOMS
             for n in ast.walk(f) if isinstance(n, ast.Call)]
    assert sum(_called(c) in helpers for c in calls) == len(SITES)


def _called(node):
    return getattr(node.func, "id", getattr(node.func, "attr", None)) if isinstance(node, ast.Call) else None


# every MAX, MIN, test and selection written without a switch helper: guards that cannot act on a state of the scheme, or that act at
# TKE = 0 only (RULES.md, "Kept exact", vote G9), selections that keep unused values finite, choices by level, height, mask, option;
# in the helpers of the module (first six) the hard forms and the scaling of a norm; magnitudes in the size of a sum whose terms of
# either sign are 0 only where the size has no influence
WITHOUT_HELPER = {
    "_size": ["jnp.maximum(top, jnp.abs(jax.lax.stop_gradient(x)))", "jnp.where(top > 0.0, top, 1.0)"],
    "_max": ["w == 0", "fmax(a, b)", "sw.max(a, b)"],
    "_min": ["sw.w['limiter_rel_width'] == 0", "fmin(a, b)"],
    "_floored": ["w != 0", "jnp.where(x >= w * scale, x, root * root)"],
    "_theta_v_variance": ["sw.w[_CMP] != 0", "pt < _SMALL", "jnp.where(low, _SMALL, pt)", "jnp.abs(th_l_th_v) > _SMALL",
                          "jnp.where(split, th_l_th_v, 1.0)", "jnp.where(low, jnp.where(split, th_l_low, 0.0), th_l_th_v)",
                          "jnp.where(low, jnp.where(split, q_t_th_v * th_l_low / th_l_safe, pt / wet_part), q_t_th_v)"],
    "_cleared": ["sw.w['presence_width'] != 0", "cld < _SMALL", "q_l < _SMALL", "jnp.where(clear, 0.0, cld)",
                 "jnp.where(clear, 0.0, q_l)"],
    "_pressure": ["fmax(exner, _SMALL)"],
    "_deficit_variance": ["jnp.abs(qq)", "jnp.abs(tt)", "jnp.abs(p_th * qt)"],
    "sgscld_b95": ["rcld <= _SMALL", "jnp.abs((jnp.copysign(1.0, svar) + 1.0) * 0.5)", "jnp.where(no_sigma, 1.0, rcld)",
                   "jnp.abs(q1)", "jnp.abs(q1)", "jnp.where(nonzero(not_(pos)), q1, 0.0)", "jnp.where(no_sigma, cld_01, cld)",
                   "jnp.where(no_sigma, cld_01 * svar, q_l)"],
    "stabfun_tkesv_light": ["fmax(0.0, discr)"],
    "coef_tridiag": ["grid == 1", "grid == 2", "low_bc_type == 'Neumann'", "low_bc_type != 'Dirichlet'", "grid == 1"],
    "minimum_diffusivities": ["l_pat > 0.0", "cfg.tkhmin_strat > 0.0", "cfg.tkmmin_strat > 0.0",
                              "fmin(1.0, _STRAT_FAC * fmax(0.0, z - _STRAT_BASE))",
                              "fmin(1.0, _STRAT_FAC * fmax(0.0, _STRAT_TROP - z))",
                              "fmin(1.0, _STRAT_FAC * fmax(0.0, _STRAT_INNERTROP - z))", "fmin(x4, x4i)"],
    "turb_tkesv": ["max(kstart_moist, _K_ST)", "k_cld >= ke", "jnp.arange(_K_ST, ke + 2) >= k_cld",
                   "jnp.where(moist, jnp.sqrt(ss) * q_th, 0.0)",
                   "jnp.where(moist[:-1], x, 0.0)", "jnp.abs(q1)", "fmax(_SMALL, sqrt_tke)",
                   "jnp.where(tau < _SMALL, _TAU_RI_REF, tau)",
                   "fmax(s2, _SMALL)", "fmin(1.0, _HSHR_HGT_FAC * dz)"],
    "init_turb_tkesv": ["fmin(1.0, _half(as_weight(sw.pres(qc > _SMALL, qc, _SMALL), qc.dtype), w))",
                        "jnp.abs(bvf)", "jnp.abs(bvf)", "jnp.where(used, -bvf, 0.0)", "jnp.where(used, s2_pos, 1.0)", "num > 0.0",
                        "jnp.where(above, 2.0 * k2 / jnp.where(above, num + root, 1.0), "
                        "(num - root) / jnp.where(above, 1.0, 2.0 * den))",
                        "fmax(x * c_eps_var * c_eps_var, _SMALL)",
                        "fmax(jnp.sqrt(tke), _SMALL)", "jnp.where(tau < _SMALL, _TAU_RI_REF, tau)", "fmax(tke, _TKEMIN)"]}


def test_no_other_choice_without_a_helper():
    """a comparison, or a call named as below, added next to the helpers would have no row in the table and no gradient test"""
    hard_form = {"gt": 1, "pres": 0, "cgt": 0, "pos": 0, "sqrt_pos": 0, "clip_q": 1}     # argument that holds ICON's own form
    found = {}

    def look(node, function):
        name = _called(node)
        if isinstance(node, ast.Compare) or name in {
                "fmax", "fmin", "max", "min", "maximum", "minimum", "abs", "where", "select", "cond", "switch", "clip", "clamp",
                "sign", "copysign", "heaviside", "relu", "floor", "ceil", "round"}:
            found.setdefault(function, []).append(ast.unparse(node))
            return
        skip = node.args[hard_form[name]] if name in hard_form else None
        for child in ast.iter_child_nodes(node):
            if child is not skip:
                look(child, function)
    for f in ast.parse(inspect.getsource(tk)).body:
        if isinstance(f, ast.FunctionDef):
            look(f, f.name)
    assert found == WITHOUT_HELPER


def test_the_harness_leaves_no_generic_module_name():
    """a test of another scheme that says ``import compare_port`` must not get this one"""
    modules, path = set(sys.modules), list(sys.path)
    cp.load("tkesv_smooth_gaps_again", PORT / "smooth_gaps.py")
    assert not {"compare_port", "smooth_gaps", "run_oracle", "fixtures", "prepare"} & (set(sys.modules) - modules)
    assert sys.path == path


# ---- derivatives of the whole routines at the default
# Relative changes, but of T, Exner and ps in units of 1/300: the test on the stratification has a band of 1e-8 s-2, which
# 1e-7 of T itself, 3e-5 K between two levels, would leave.
UNIT = dict.fromkeys(("t", "t_g", "epr", "ps"), 1.0 / 300.0)
STATE = {"init": ("epr", "u", "v", "t", "qv", "qc", "gz0", "tke_sfc"),
         "step": ("epr", "rho", "u", "v", "t", "qv", "qc", "tke", "tt", "qq", "qt", "hdef2", "hdiv", "ut_sso", "vt_sso",
                  "shfl_s", "qvfl_s", "umfl_s", "vmfl_s", "lbc_tt", "lbc_qq", "t_g", "qv_s", "ps", "gz0", "tvm")}


def _relative_fn(kind, call, widths):
    """One number per output (a random projection of the output over its largest hard value) as a function of relative
    changes ``x (1 + UNIT u)`` of the state inputs"""
    a = {k: jnp.asarray(v) for k, v in cp.inputs(sg.BANK, sg.META, call).items()}
    # columns 10 and 11 hold exactly neutral layers, the lower end of a C1 step, where central differences converge only
    # linearly (measured, job 11935382): 1e-4 K of noise puts every level inside or outside the band
    a["t"] = a["t"] + 1.0e-4 * jax.random.normal(jax.random.PRNGKey(1), a["t"].shape)
    if kind == "init":
        a["tke_sfc"] = a.pop("tke")[:, -1]
    o = sg.META[call]["opts"]

    def run(a, widths):
        cfg = cp.config(o, widths)
        if kind == "init":
            return tk.init_turb_tkesv(cfg, **a)
        return tk.turb_tkesv(cfg, kstart_moist=o["kstart_moist"], ltmpcor=bool(o["ltmpcor"]), dt=o["dt"], **a)
    hard = jax.jit(lambda a: run(a, sg.HARD))(a)
    keys = jax.random.split(jax.random.PRNGKey(0), len(hard))
    weight = [jax.random.normal(k, h.shape) / (float(jnp.abs(h).max()) or 1.0) for k, h in zip(keys, hard, strict=True)]

    def f(*us):
        out = run(dict(a, **{k: a[k] * (1.0 + UNIT.get(k, 1.0) * u) for k, u in zip(STATE[kind], us, strict=True)}), widths)
        return jnp.stack([jnp.sum(x * w) for x, w in zip(out, weight, strict=True)])
    return f, tuple(jnp.zeros_like(a[k]) for k in STATE[kind])


@pytest.mark.parametrize("kind, call", [("init", "init"), ("init", "init_ri"), ("step", "step_01"), ("step", "step_30")])
def test_gradients_of_the_routines_at_the_default(kind, call):
    f, us = _relative_fn(kind, call, sg.DEFAULT)
    check_grads(jax.jit(f), us, order=1, modes=("fwd", "rev"), eps=1e-8, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("kind, call", [("init", "init"), ("step", "step_01")])
def test_exactly_neutral_layer_has_one_derivative(kind, call):
    """Column 11: potential temperature and humidity do not change with height, so the test on the stratification sits on
    its threshold.  Slopes to either side approach the derivative linearly in the size of the step."""
    a = {k: jnp.asarray(v[11:12]) for k, v in cp.inputs(sg.BANK, sg.META, call).items()}
    r = np.random.default_rng(3)
    change = {k: jnp.asarray(r.standard_normal(a[k].shape)) * a[k] * UNIT.get(k, 1.0) for k in ("t", "qv")}

    def f(e):
        out = cp.call(sg.META, call, dict(a, **{k: a[k] + e * c for k, c in change.items()}), sg.DEFAULT)
        return jnp.concatenate([out.tkvm[0], out.tkvh[0]])
    base, slope = jax.jvp(f, (0.0,), (1.0,))
    error = {(e, s): float(jnp.abs((f(s * e) - base) / (s * e) - slope).max() / jnp.abs(slope).max())
             for e in (1.0e-8, 1.0e-9) for s in (1, -1)}
    assert float(jnp.abs(slope).max()) > 0.0
    for s in (1, -1):
        assert error[1.0e-9, s] < 0.02 and error[1.0e-9, s] < 0.2 * error[1.0e-8, s] + 1e-6, error


@pytest.mark.parametrize("kind", list(sg.BASE))
def test_derivatives_are_finite_in_every_column(kind):
    """reverse mode with respect to every input, over all banked columns (calm, dry, no turbulence, TKE = 1e60, ...) and
    planted ones"""
    a, _ = sg.batch(kind)
    o = sg.META[sg.BASE[kind][0]]["opts"]

    def f(a):
        if kind == "init":
            return tk.init_turb_tkesv(tk.IconTkesvConfig(), **a)
        return tk.turb_tkesv(tk.IconTkesvConfig(), kstart_moist=o["kstart_moist"], ltmpcor=True, dt=o["dt"], **a)

    @jax.jit
    def pullback(a):
        out, vjp = jax.vjp(f, a)
        return out, vjp(jax.tree.map(jnp.ones_like, out))[0]
    out, g = pullback(a)
    assert not [k for k, v in out._asdict().items() if not np.isfinite(np.asarray(v)).all()]
    assert not {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items() if not np.isfinite(np.asarray(v)).all()}
    assert all(np.abs(np.asarray(g[k])).max() > 0.0 for k in STATE[kind])


@pytest.mark.parametrize("kind, call", [("init", "init"), ("init", "init_ri"), ("init", "init_aligned"), ("step", "step_01"),
                                        ("step", "step_30")])
def test_single_precision_keeps_its_type_and_finite_derivatives(kind, call):
    """float32 state: 1e-25 squared is 0 there, so the derivative of a plain quotient by a floored S2 is not a number in the calm
    columns of ``init_ri`` and ``init_aligned``"""
    a = {k: jnp.asarray(v, jnp.float32) for k, v in cp.inputs(sg.BANK, sg.META, call).items()}
    if kind == "init":
        a["tke_sfc"] = a.pop("tke")[:, -1]
    o, cfg = sg.META[call]["opts"], tk.IconTkesvConfig()

    def f(a):
        if kind == "init":
            return tk.init_turb_tkesv(cfg, **a)
        return tk.turb_tkesv(cfg, kstart_moist=o["kstart_moist"], ltmpcor=True, dt=o["dt"], **a)
    out, vjp = jax.vjp(jax.jit(f), a)
    g = vjp(jax.tree.map(jnp.ones_like, out))[0]
    assert {v.dtype for v in (*out, *g.values())} == {jnp.dtype("float32")}
    assert not [k for k, v in (*out._asdict().items(), *g.items()) if not np.isfinite(np.asarray(v)).all()]


@pytest.mark.parametrize("kind, call", [("init", "init"), ("step", "step_02")])
def test_jit_equals_eager_at_the_default(kind, call):
    a = cp.inputs(sg.BANK, sg.META, call)
    jitted = cp.call(sg.META, call, a, sg.DEFAULT)
    with jax.disable_jit():
        eager = cp.call(sg.META, call, a, sg.DEFAULT)
    for k, v in jitted._asdict().items():
        np.testing.assert_allclose(np.asarray(getattr(eager, k)), np.asarray(v), rtol=1e-9,
                                   atol=1e-12 * float(jnp.abs(v).max()), err_msg=k)


# ---- direct tests of the module at the default
def _column(ke=20, ncol=2):
    """dry, resting, neutral air at 1000 hPa-ish pressure over a smooth surface; no surface flux, no variance"""
    hhl = jnp.tile(jnp.linspace(2000.0, 0.0, ke + 1), (ncol, 1))
    full, half, sfc = jnp.ones((ncol, ke)), jnp.ones((ncol, ke + 1)), jnp.ones(ncol)
    dz = 2000.0 / ke
    p = {k: 0.0 * full for k in ("u", "v", "qv", "qc", "ut_sso", "vt_sso")}
    h = {k: 0.0 * half for k in ("tt", "qq", "qt", "hdef2", "hdiv")}
    s = {k: 0.0 * sfc for k in ("shfl_s", "qvfl_s", "umfl_s", "vmfl_s", "lbc_tt", "lbc_tq", "lbc_qt", "lbc_qq", "tvm",
                                "trop_mask", "innertrop_mask", "l_pat", "qv_s")}
    return dict(p, **h, **s, hhl=hhl, rdz_half=half / dz, rdz_full=full / dz, epr=1.0 * full, t=300.0 * full,
                rho=1.1 * full, dp0=1000.0 * full, tke=0.5 * half, ps=1.0e5 * sfc, t_g=300.0 * sfc, gz0=0.1 * sfc,
                l_hori=1.0e4 * sfc, tkred_sfc=1.0 * sfc, tkred_sfc_h=1.0 * sfc)


def _step(a, **kw):
    return tk.turb_tkesv(tk.IconTkesvConfig(), **{"kstart_moist": 2, "ltmpcor": False, "dt": 60.0, **kw}, **a)


def test_rest_state_has_no_tendency_and_loses_tke():
    out = _step(_column())
    for k in ("u_tens", "v_tens", "qv_tens", "qc_tens"):
        assert float(jnp.abs(getattr(out, k)).max()) == 0.0, k
    assert float(jnp.abs(out.t_tens).max()) < 1e-14              # K/s; one bit of 300 K over 60 s is 9.5e-16
    assert bool((out.tke_new[:, 1:-1] < 0.5).all()) and bool((out.tke_new >= tk._TKEMIN).all())


def test_surface_fluxes_and_drag_have_icons_sign():
    """fluxes are positive downward: they take heat and water out of the column, and the column keeps the rest"""
    a = _column()
    a.update(qv=1.0e-3 + 0.0 * a["qv"], u=5.0 + 0.0 * a["u"], shfl_s=jnp.array([20.0, -50.0]),
             qvfl_s=jnp.array([1.0e-5, -4.0e-5]), tvm=jnp.array([0.01, 0.02]))
    out = _step(a)
    mass = a["rho"] * (a["hhl"][:, :-1] - a["hhl"][:, 1:])
    np.testing.assert_allclose((mass * (out.qv_tens + out.qc_tens)).sum(axis=1), -a["qvfl_s"], rtol=1e-9)
    # Exner = 1, but the surface flux is divided by the Exner function of ps
    exner_s = float(tk._exp(tk._RD_O_CPD * tk._log(1.0e5 / tk._P0REF)))
    np.testing.assert_allclose((mass * out.t_tens).sum(axis=1) * tk._CPD, -a["shfl_s"] / exner_s, rtol=1e-9)
    u_low = a["u"][:, -1] + 60.0 * out.u_tens[:, -1]
    rho_s = a["ps"] / (tk._RD * a["t_g"])
    np.testing.assert_allclose((mass * out.u_tens).sum(axis=1), -rho_s * a["tvm"] * u_low, rtol=1e-9)
    assert bool((out.u_tens[:, -1] < 0.0).all())


def test_shear_makes_turbulence_and_stratification_damps_it():
    a = _column()
    z = 0.5 * (a["hhl"][:, :-1] + a["hhl"][:, 1:])
    sheared = dict(a, u=0.01 * z)
    neutral, stable, unstable = (_step(dict(sheared, t=300.0 + g * z)) for g in (0.0, 5.0e-3, -5.0e-3))
    calm = _step(a)
    inner = slice(2, -2)
    assert bool((neutral.vap_flux[:, inner] > 0.0).all()) and float(jnp.abs(calm.vap_flux).max()) == 0.0
    assert bool((stable.tet_flux[:, inner] < 0.0).all()) and bool((unstable.tet_flux[:, inner] > 0.0).all())
    assert bool((stable.tkvh[:, inner] < neutral.tkvh[:, inner]).all())
    assert bool((neutral.tkvh[:, inner] < unstable.tkvh[:, inner]).all())
    assert bool((stable.tke_new[:, inner] < neutral.tke_new[:, inner]).all())
    assert bool((neutral.tke_new[:, inner] < unstable.tke_new[:, inner]).all())
    assert bool((stable.tt_new[:, inner] > 1.0e-6).all())        # variance is produced against a gradient of either sign
    assert bool((unstable.tt_new[:, inner] > 1.0e-6).all())


# all terms of the drag vanish together; the same at a level without TKE; one of them vanishes inside the band; calm and neutral,
# where both operands of the MAX of tet_flux vanish with the change of the temperature gradient
@pytest.mark.parametrize("change, out, start, step", [
    ("sso", "tke_new", 0.0, 1.0e-8), ("sso, no TKE", "tke_new", 0.0, 1.0e-11), ("sso", "tke_new", -1.0e-6, 1.0e-8),
    ("lapse", "tet_flux", 0.0, 1.0e-8)])
def test_vanishing_terms_leave_one_derivative(change, out, start, step):
    """slopes to either side approach the same derivative where a term goes through 0"""
    a, levels = _column(), slice(1, -1)
    if change == "sso, no TKE":                                  # the neighbours of level 10 keep its new TKE above the floor
        a["tke"], levels = a["tke"].at[:, 10].set(0.0), slice(10, 11)
    z = 0.5 * (a["hhl"][:, :-1] + a["hhl"][:, 1:])
    wind = jnp.ones_like(z)

    def f(e):
        if change == "lapse":
            b = dict(a, t=300.0 + e * z)
        elif start == 0.0:
            b = dict(a, u=wind, ut_sso=-e * wind)
        else:
            b = dict(a, u=wind, v=wind, ut_sso=start * wind, vt_sso=-e * wind)
        return getattr(_step(b), out)[:, levels]
    base, slope = jax.jvp(f, (0.0,), (1.0,))
    full = max(float(jnp.abs(f(s * 1.0e-3) - base).max()) for s in (1, -1)) / 1.0e-3     # outside the band
    q = {(e, s): float(jnp.abs((f(s * e) - base) / (s * e) - slope).max()) / full for e in (step, 0.1 * step) for s in (1, -1)}
    assert full > 0.0
    for s in (1, -1):
        assert q[0.1 * step, s] < 0.02 and q[0.1 * step, s] < 0.2 * q[step, s] + 1e-6, q


def test_covariance_through_zero_leaves_one_derivative_of_pt():
    """variances of 5e-26: Pt - 1e-25 is inside the band where the covariance changes sign"""
    sw, v, w = tk.switches(tk.IconTkesvConfig()), 0.5025e-25, 200.0

    def f(e):
        return tk._theta_v_variance(sw, jnp.asarray(v), jnp.asarray(v / w ** 2), e * 1.0e-25 / w, 1.0, w)[2] / 1.0e-25
    base, slope = jax.jvp(f, (0.0,), (1.0,))
    q = {(e, s): abs(float((f(s * e) - base) / (s * e) - slope)) / abs(float(slope)) for e in (1.0e-6, 1.0e-7) for s in (1, -1)}
    for s in (1, -1):
        assert q[1.0e-7, s] < 0.02 and q[1.0e-7, s] < 0.2 * q[1.0e-6, s] + 1e-6, q


def test_vapour_added_to_dry_air_stays_vapour():
    """MIN(cloud, total water) where both are 0; without TKE, because a non-gradient flux of 1e-27 would keep the water off 0"""
    a = _column()
    a["tke"] = 0.0 * a["tke"]
    change = jnp.zeros_like(a["qv"]).at[:, 10].set(1.0)
    _, slope = jax.jvp(lambda e: _step(dict(a, qv=a["qv"] + e * change)), (0.0,), (1.0,))
    assert float(jnp.abs(slope.qc_tens).max()) == 0.0 and float(jnp.abs(slope.qv_tens).max()) > 0.0


def test_cold_start_in_single_precision_at_the_removable_pole():
    """the equation for Gm2 reads 0/0 at Ri = 0.00925, in weakly stable shear; columns with Ri = 0.0090 to 0.0095"""
    ncol, ke = 50, 40
    hhl = jnp.tile(jnp.linspace(4000.0, 0.0, ke + 1), (ncol, 1))
    z, one, sfc = 0.5 * (hhl[:, :-1] + hhl[:, 1:]), jnp.ones((ncol, ke)), jnp.ones(ncol)
    ri = jnp.linspace(0.0090, 0.0095, ncol)[:, None]
    a = dict(gz0=0.1 * sfc, hhl=hhl, rdz_half=0.01 * jnp.ones_like(hhl), epr=one, u=0.01 * z, v=0.0 * one, qv=0.0 * one,
             qc=0.0 * one, t=300.0 * (1.0 + ri * 1.0e-4 / tk._GRAV * z), tke_sfc=sfc)
    single = {k: jnp.asarray(v, jnp.float32) for k, v in a.items()}
    double = {k: jnp.asarray(v, jnp.float64) for k, v in single.items()}
    x, y = (tk.init_turb_tkesv(tk.IconTkesvConfig(), **b) for b in (single, double))
    for k in ("tke", "tkvm", "tkvh"):
        np.testing.assert_allclose(getattr(x, k), getattr(y, k), rtol=1e-5, err_msg=k)


def test_single_precision_without_turbulence_or_water():
    """the squares of a trace of vapour (1e-25) and of the length-scale denominator at TKE = 0 (1e-23) are 0 in float32"""
    a = dict(_column(), qvfl_s=jnp.full(2, 1.0e-24))             # takes water out of dry air
    a["tke"] = 0.0 * a["tke"]
    a = {k: jnp.asarray(v, jnp.float32) for k, v in a.items()}
    out, vjp = jax.vjp(jax.jit(lambda a: _step(a)), a)
    assert bool((out.qv_tens >= 0.0).all()) and bool((out.qc_tens >= 0.0).all())
    g = vjp(jax.tree.map(jnp.ones_like, out))[0]
    assert not [k for k, v in (*out._asdict().items(), *g.items()) if not np.isfinite(np.asarray(v)).all()]


def test_cloud_cover_and_variance_split_keep_their_bounds():
    cfg, r = tk.IconTkesvConfig(), np.random.default_rng(3)
    q1, sigma, q_t = (jnp.asarray(x) for x in (r.uniform(-6.0, 6.0, 4000), 10.0 ** r.uniform(-7.0, -3.0, 4000),
                                               10.0 ** r.uniform(-9.0, -2.0, 4000)))
    cover, water = tk.sgscld_b95(cfg, tk.closure(cfg), q1 * sigma, sigma, q_t)
    assert bool((cover >= 0.0).all()) and bool((cover <= 1.0).all())
    assert bool((water >= 0.0).all()) and bool((water <= q_t).all())
    tt, ratio, cor, wet = (jnp.asarray(x) for x in (r.uniform(0.0, 1.0, 4000), r.uniform(0.8, 1.2, 4000),
                                                    r.uniform(-1.05, -0.95, 4000), r.uniform(100.0, 400.0, 4000)))
    qq = tt * ratio * (1.01 / wet) ** 2                          # heat and moisture parts nearly cancel: inside the band
    th, q, pt = tk._theta_v_variance(tk.switches(cfg), tt, qq, cor * jnp.sqrt(tt * qq), 1.01, wet)
    size = 1.01 ** 2 * tt * (1.0 + ratio + 2.0 * jnp.abs(cor) * jnp.sqrt(ratio))
    floor = np.asarray(pt == 1.0e-25)
    assert bool((pt >= 1.0e-25).all()) and floor.any() and bool(((pt > 1.0e-25) & (pt < 0.01 * size)).any())
    np.testing.assert_allclose(th * 1.01 + q * wet, pt, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose((th * 1.01 + q * wet)[floor], 1.0e-25, rtol=1e-9)


def test_water_stays_non_negative_at_the_default():
    a, label = sg.batch("step")
    o = sg.META["sweep"]["opts"]
    out = jax.jit(lambda a: tk.turb_tkesv(tk.IconTkesvConfig(), kstart_moist=o["kstart_moist"], ltmpcor=True, dt=o["dt"],
                                          **a))(a)
    for k in ("qv", "qc"):
        new = np.asarray(a[k] + o["dt"] * getattr(out, f"{k}_tens"))
        assert new.min() >= -1e-15 * np.abs(np.asarray(a[k])).max(), (k, label[int(new.min(axis=1).argmin())])
