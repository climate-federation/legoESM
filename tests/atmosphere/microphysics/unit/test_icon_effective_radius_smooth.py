"""RULE 5 tests of the smoothed ICON effective-radius port: the switch fields of the ICON
microphysics ports (icon_switches) and their method (test_icon_cloud_cover_smooth.py).

* HARD LIMIT: every field at 0 is the literal hard form, bitwise with the compiled
  oracle (test_icon_effective_radius.py::test_icon_effective_radius_oracle_bitwise).
* GAP: per fixture column, that field at its default (others 0) vs the hard limit,
  stored in icon_effective_radius_smooth_gaps.json (port/smooth_gaps.py --write),
  asserted at rtol 1e-6 / atol 1e-12 plus the non-zero pattern; all-fields-default too.
* GRADIENT: at the default, on the 4 columns of the fixture with that field's largest
  gap: forward derivative converges to central differences per output array, the VJP is
  finite and differs from the one with that field hard, plus ``check_grads``.
Plus eager vs jit parity at the default.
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

from legoesm.atmosphere.physics.microphysics import icon_effective_radius as ire  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "effective_radius"
FIX = PV / "banked" / "fixtures"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sg = _load("reff_smooth_gaps", PV / "port" / "smooth_gaps.py")
cp = sg.cp
fd_bad = _load("aes_smooth_tests", Path(__file__).with_name("test_icon_aes_graupel_smooth.py")).fd_bad

GAPS = json.loads(Path(__file__).with_name("icon_effective_radius_smooth_gaps.json").read_text())
CASES = {name: (z, m) for name, z, m in sg.cases(FIX)}
DEFAULTS = {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
UNUSED = {"positive_part_rel_width"}     # no MAX(0, x) in mo_reff_main
OUTS = {"reff": ("reff", "ncn"), "combine": ("q1", "reff1", "clc"), "set_max": ("q", "reff")}
# fields whose largest-gap columns hold cells on a C1 band edge (FD first order allowed)
EDGE_FIELDS = set()
# (field, kind) whose largest-gap columns hold a cell exactly on a one-sided band edge:
# combine's q2 = qcrit tie cell (fixture c_full, the qcrit mutant's witness) sits on the
# presence band's C1 edge, so check_grads' single central difference (eps 1e-7) carries
# O(eps) truncation (measured 2.4e-3 rel, job 11794517).  The FD-step sweep (fd_bad,
# error <= 1e-2 and falling >= 5x per decade over three steps) still has to converge there; only check_grads is skipped
# (BRIEF: "if a single eps fails near band edges, assert an FD-step sweep converges").
EDGE_CASES = {("presence_width", "combine")}


def test_defaults_and_hard_limit():
    assert ire.icon_reff_widths(ire.IconReffConfig()) == DEFAULTS
    assert ire.ICON_REFF_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(DEFAULTS) | {"all_default"} == set(GAPS)
    assert not any(GAPS[f][n] for f in UNUSED for n in GAPS[f])
    with pytest.raises(ValueError, match="limiter_rel_width"):
        ire.icon_reff_widths(ire.IconReffConfig(limiter_rel_width=-0.1))


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    z, m = CASES[name]
    hard = sg.run(z, m, ire.ICON_REFF_HARD_LIMIT)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    gap = sg.column_gap(sg.run(z, m, widths), hard)
    rec = np.zeros_like(gap)
    for i, v in GAPS[field][name].items():
        rec[int(i)] = v
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)
    assert np.array_equal(gap > 0.0, rec > 0.0)


def _largest_gap(field, kind=None, n=4):
    names = [c for c in GAPS[field] if kind is None or CASES[c][1]["kind"] == kind]
    name = max(names, key=lambda c: max(GAPS[field][c].values(), default=0.0))
    g = GAPS[field][name]
    return name, sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _relative_fn(name, cols, widths):
    """Outputs (flattened, normalised per array by the hard form's max) as a function of
    a relative perturbation ``u`` of the routine's state inputs, ``x (1 + u)``; the
    column range is the selected columns, the level range the fixture's."""
    z, m = CASES[name]
    kind = m["kind"]
    sel = np.asarray(cols)
    a = {k[3:]: jnp.asarray(z[k][sel]) for k in z.files if k.startswith("in_")}
    rng = dict(m["rng"], is_=1, ie=len(cols))
    if kind == "reff":
        a["ncn2d"] = a["ncn2d"].reshape(len(cols))
        for k in ("q", "qtot", "ncn3d", "reff"):
            a[k] = a[k].reshape(a["rho"].shape)
        calc = cp.init_calc(m)
        st = tuple(k for k, use in (("q", True), ("qtot", calc.has_qtot), ("ncn3d", calc.has_ncn3d),
                                    ("rho", True), ("t", True), ("clc", True)) if use)
        consts = ire.icon_reff_constants(calc)

        def call(s, w):
            out = cp.reff_kernel(calc, dict(m, rng=rng), w)(dict(a, **s), consts)
            return [out[k] for k in OUTS[kind]]
    elif kind == "combine":
        st = ("q1", "reff1", "q2", "reff2", "clc")

        def call(s, w):
            return ire.icon_combine_reff(*[s[k] for k in st], **cp._rng(rng), widths=w)
    else:
        st = ("q", "reff")

        def call(s, w):
            return ire.icon_set_max_reff(s["q"], s["reff"], jnp.asarray(m["reff_max"]), **cp._rng(rng), widths=w)
    base = {k: a[k] for k in st}
    hard = call(base, ire.ICON_REFF_HARD_LIMIT)
    norm = [1.0 / max(float(jnp.abs(h).max()), 1e-300) for h in hard]

    def f(u):
        out = call({k: base[k] * (1.0 + u[i]) for i, k in enumerate(st)}, widths)
        return jnp.concatenate([(o * s).ravel() for o, s in zip(out, norm)])
    return f, (len(st),) + base[st[0]].shape, OUTS[kind]


# per field its largest-gap fixture; combine_reff and set_max_reff also on their own
GRAD_CASES = [(f, None) for f in sorted(set(DEFAULTS) - UNUSED)] + [("comparison_rel_width", "combine"),
                                                                     ("presence_width", "combine"),
                                                                     ("comparison_rel_width", "set_max")]


@pytest.mark.parametrize("field, kind", GRAD_CASES)
def test_gradients_at_the_default(field, kind):
    name, cols = _largest_gap(field, kind)
    assert cols, f"no fixture column has a {field} gap: gradient test would be vacuous"
    f, shp, outs = _relative_fn(name, cols, DEFAULTS)
    f = jax.jit(f)
    u = jnp.zeros(shp)
    bad = fd_bad(f, u, outs, [shp[1] * shp[2]] * len(outs), first_order=field in EDGE_FIELDS)
    assert not bad, (name, cols, bad)
    if field not in EDGE_FIELDS and (field, kind) not in EDGE_CASES:
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    fh = jax.jit(_relative_fn(name, cols, dict(DEFAULTS, **{field: 0.0}))[0])
    gh = np.asarray(jax.jit(lambda v: jax.vjp(fh, v)[1](ct)[0])(u))
    assert np.isfinite(g).all()
    v = jax.random.normal(jax.random.PRNGKey(1), shp)          # VJP = transpose of the swept JVP
    jv = np.asarray(jax.jit(lambda w: jax.jvp(f, (u,), (w,))[1])(v))
    np.testing.assert_allclose(np.vdot(np.asarray(ct), jv), np.vdot(g, np.asarray(v)), rtol=1e-10)
    assert np.abs(g - gh).max() > 0.0, f"{field}: its smoothing carries no derivative on {name} {cols}"


@pytest.mark.parametrize("name", ["d2_qs", "d3_qi_grid", "c_full"])
def test_eager_vs_jit_parity_at_the_default(name):
    f, shp, _ = _relative_fn(name, list(range(8)), DEFAULTS)
    u = jnp.zeros(shp)
    with jax.disable_jit():
        eager = np.asarray(f(u))
    np.testing.assert_allclose(eager, np.asarray(jax.jit(f)(u)), rtol=1e-9, atol=1e-18)


@pytest.mark.parametrize("name", ["d2_qi", "c_full", "m_qc"])
def test_omitted_widths_are_the_config_defaults(name):
    z, m = CASES[name]
    omitted = sg.run_raw(z, m, None)
    explicit = sg.run(z, m, DEFAULTS)
    hard = sg.run(z, m, ire.ICON_REFF_HARD_LIMIT)
    for k in hard:
        np.testing.assert_array_equal(omitted[k], explicit[k], err_msg=k)
    assert any(np.any(omitted[k] != hard[k]) for k in hard)
