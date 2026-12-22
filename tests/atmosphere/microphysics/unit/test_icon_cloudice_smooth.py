"""RULE 5 fixture gaps and first-order gradients for the five cloudice switches.

The all-zero width config is tested against compiled ICON by test_icon_cloudice.
These tests cover the five individual default widths and the combined default.
"""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_cloudice as ig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "cloudice_1mom"
FIX = PV / "banked" / "fixtures"
sg = SimpleNamespace(**runpy.run_path(str(PV / "port" / "smooth_gaps.py")))

_GAPS_JSON = Path(__file__).with_name("icon_cloudice_smooth_gaps.json")
GAPS = json.loads(_GAPS_JSON.read_text())
CASES = {name: (arrays, init, opts) for name, arrays, init, opts in sg.cases(FIX)}
DEFAULTS = {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
STATE = ("t", "qv", "qc", "qi", "qr", "qs")
# diagnostics also checked by finite differences (review round 3, C9, vote V25)
DIAG = ("prr_gsp", "prs_gsp", "pri_gsp", "ddt_tend_t", "ddt_tend_qv", "ddt_tend_qc",
        "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs")


def test_defaults_and_hard_limit():
    assert ig.icon_cloudice_widths(ig.IconCloudiceConfig()) == DEFAULTS
    assert ig.ICON_CLOUDICE_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(sg.FIELDS) == set(DEFAULTS) == set(GAPS) - {"all_default"} and "all_default" in GAPS
    with pytest.raises(ValueError, match="temperature_width_K"):
        ig.icon_cloudice_widths(ig.IconCloudiceConfig(temperature_width_K=-0.1))
    arrays, init, opts = CASES["base"]
    with pytest.raises(ValueError, match="widths must name exactly"):
        sg.run(arrays, init, opts, {"presence_width": 1e-9})


def test_hard_limit_is_literal():
    sw = Switches(ig.ICON_CLOUDICE_HARD_LIMIT)
    hard = jnp.asarray([True, False])
    x = jnp.asarray([1.0, -1.0])
    assert sw.gt("comparison_rel_width", hard, x, x) is hard
    assert sw.le("temperature_width_K", hard, x, x) is hard
    assert sw.pos(x, x, x) is x
    assert not sw.diff and sw.safe(x, hard) is x
    soft = Switches(DEFAULTS)
    assert soft.diff and soft.gt("comparison_rel_width", hard, x, x) is not hard


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    arrays, init, opts = CASES[name]
    hard = sg.run(arrays, init, opts, ig.ICON_CLOUDICE_HARD_LIMIT)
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
    return ig.icon_cloudice(fields, coefs, zdt=opts["zdt"], qi0=opts["qi0"], qc0=opts["qc0"],
                           widths=widths, **st)


def _relative_state_fn(arrays, init, opts, widths):
    """State and diagnostic outputs (flattened, normalised per array) as a
    function of a dimensionless relative perturbation ``u`` of the state
    (``x (1 + u)``: zeros stay zero; their derivatives are checked exactly by the
    zero-species and ddt-tie tests)."""
    coefs = ig.icon_cloudice_coefficients(sg.config_of(init))
    base = {k: jnp.asarray(v) for k, v in arrays.items()}
    hard = _call(ig.IconCloudiceFields(**base), coefs, opts, init, ig.ICON_CLOUDICE_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in STATE + DIAG}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
        out = _call(ig.IconCloudiceFields(**st), coefs, opts, init, widths)
        return jnp.concatenate([(getattr(out, k) * norm[k]).ravel() for k in STATE + DIAG])
    return f


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field):
    cols = _cols(field)
    assert cols, f"no base-fixture column has a {field} gap: gradient test would be vacuous"
    arrays, init, opts = CASES["base"]
    f = jax.jit(_relative_state_fn(_sub(arrays, cols), init, opts, DEFAULTS))
    u = jnp.zeros((len(STATE),) + arrays["t"][np.asarray(cols)].shape)
    # First-order FD convergence per output also covers switches near C1 band edges.
    v = jax.random.normal(jax.random.PRNGKey(1), u.shape)
    ad = np.asarray(jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])(u, v))
    n = arrays["t"][np.asarray(cols)].size
    sizes = [len(cols) if k.startswith("pr") else n for k in STATE + DIAG]  # fluxes (ncol,), rest (ncol, nlev)
    assert sum(sizes) == ad.size
    edges = np.cumsum([0] + sizes)
    eps_ladder = (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
    fds = [(np.asarray(f(u + e * v)) - np.asarray(f(u - e * v))) / (2 * e) for e in eps_ladder]
    assert np.isfinite(ad).all() and all(np.isfinite(fd).all() for fd in fds)
    bad = {}
    for name, lo, hi in zip(STATE + DIAG, edges[:-1], edges[1:]):
        # FD in the scale too (at the smallest eps, nearest the true derivative): an AD derivative
        # zeroed by mistake must give error ~1, not skip its array or shrink (GLM, r4 self-review)
        scale = max(np.abs(ad[lo:hi]).max(), np.abs(fds[-1][lo:hi]).max())
        if scale == 0.0:
            continue
        errs = [np.abs(fd[lo:hi] - ad[lo:hi]).max() / scale for fd in fds]
        # Use any three consecutive steps before roundoff dominates.
        converging = min(errs) <= 1e-2 and any(errs[i] >= 5.0 * errs[i + 1] >= 25.0 * errs[i + 2]
                                               for i in range(len(errs) - 2))
        if not (min(errs) <= 1e-5 or converging):
            bad[name] = errs
    assert not bad, bad
    # The one-step VJP check crosses narrow bands for these two sets of
    # columns. Use the converged array-wise sweep above and the adjoint
    # identity below for their reverse-mode check.
    if field not in ("limiter_rel_width", "presence_width"):
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    f_hard = jax.jit(_relative_state_fn(_sub(arrays, cols), init, opts, dict(DEFAULTS, **{field: 0.0})))
    g_hard = np.asarray(jax.jit(lambda v: jax.vjp(f_hard, v)[1](ct)[0])(u))
    assert np.isfinite(g).all()
    np.testing.assert_allclose(np.vdot(g, np.asarray(v)), np.vdot(np.asarray(ct), ad), rtol=1e-9, atol=1e-9)
    assert np.abs(g - g_hard).max() > 0.0, f"{field}: its smoothing carries no derivative on {cols}"

