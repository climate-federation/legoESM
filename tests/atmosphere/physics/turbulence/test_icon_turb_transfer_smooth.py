"""RULE 5 tests of the smoothed ICON turbtran port (votes S1-S8, G1-G3 in
``.physics-validator/icon_oracle/turbdiff/RULES.md``), mirroring the AES graupel ones.

* HARD LIMIT: all widths 0 (``ICON_TURB_HARD_LIMIT``) is the literal hard form, bitwise
  with the compiled oracle (test_icon_turb_transfer.py::test_turbtran_bitwise_vs_oracle).
* GAP: per banked turbtran call and column, each width field at its default (others 0)
  and all fields at their defaults vs the hard limit, stored in
  icon_turb_transfer_smooth_gaps.json (smooth_gaps.py --write), asserted at rtol 1e-6 /
  atol 1e-12 plus the non-zero pattern.
* GRADIENT: at the default, ``check_grads`` order 2 on the init call and a time-step
  call (all columns, relative perturbation of the state inputs), and the VJP differs
  from the one with that field hard (its smoothing carries derivative).  No positive
  part is inside its band on the bank, so that field is checked on alpha0_char inside
  and outside the band of MAX(0, u10 - 17.5) (vote G2).
Plus eager vs jit parity at the default.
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
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as tt  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"
_spec = importlib.util.spec_from_file_location("turb_smooth_gaps", PV / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_turb_transfer_smooth_gaps.json").read_text())
CALLS = {c["file"]: (c, a) for c, _, a in sg.turbtran_calls(PV / "banked")}
DEFAULTS = {"limiter_rel_width": 0.01, "positive_part_rel_width": 0.01,
            "comparison_rel_width": 0.01}
STATE = ("u", "v", "t", "qv", "qc", "tke", "tkvm", "tkvh", "t_g", "qv_s", "ps")
GRAD_CALLS = ("00_turbtran.npz", "07_turbtran.npz")   # iini 1 and iini 0 (vote G1)
CHECK = {"order": 2, "eps": 1e-7, "atol": 1e-6, "rtol": 1e-3}   # AES graupel test values


def test_defaults_and_hard_limit():
    assert sg.default_widths() == DEFAULTS
    assert it.ICON_TURB_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(DEFAULTS) == set(GAPS) - {"all_default"}
    assert {c["iini"] for c, _ in CALLS.values()} == {1, 0, -1}
    with pytest.raises(ValueError, match="comparison_rel_width"):
        it.switches(it.IconTurbConfig(comparison_rel_width=-0.01))


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    c, a = CALLS[name]
    hard = sg.run(it.ICON_TURB_HARD_LIMIT, c, a)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    gap = sg.column_gap(sg.run(widths, c, a), hard)
    rec = np.zeros_like(gap)
    for i, v in GAPS[field][name].items():
        rec[int(i)] = v
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)
    assert np.array_equal(gap > 0.0, rec > 0.0)


def _relative_fn(name, widths):
    """Every output (flattened, normalised per array by its hard-limit max) as a function
    of relative perturbations ``x (1 + u)`` of the state inputs."""
    c, a = CALLS[name]
    hard = sg.run(it.ICON_TURB_HARD_LIMIT, c, a)
    norm = {k: 1.0 / max(float(np.abs(v).max()), 1e-300) for k, v in hard.items()}
    run = sg.call_fn(it.IconTurbConfig()._replace(**widths), c)

    def f(*us):
        out = run(dict(a, **{k: a[k] * (1.0 + u) for k, u in zip(STATE, us)}))._asdict()
        return jnp.concatenate([(out[k] * norm[k]).ravel() for k in sorted(out)])
    return f, tuple(jnp.zeros_like(a[k]) for k in STATE)


@pytest.mark.parametrize("name", GRAD_CALLS)
@pytest.mark.parametrize("field", ["limiter_rel_width", "comparison_rel_width"])
def test_gradients_at_the_default(field, name):
    assert max(GAPS[field][name].values(), default=0.0) > 0.0, \
        f"{field} has no gap on {name}: gradient test would be vacuous"
    f, us = _relative_fn(name, DEFAULTS)
    f = jax.jit(f)
    check_grads(f, us, **CHECK)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, *us).shape)
    g = jax.jit(lambda *v: jax.vjp(f, *v)[1](ct))(*us)
    fh = jax.jit(_relative_fn(name, dict(DEFAULTS, **{field: 0.0}))[0])
    gh = jax.jit(lambda *v: jax.vjp(fh, *v)[1](ct))(*us)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert max(float(jnp.abs(x - y).max()) for x, y in zip(g, gh)) > 0.0, \
        f"{field}: its smoothing carries no derivative on {name}"


@pytest.mark.parametrize("u10", [17.4, 17.6, 30.0])
def test_positive_part_gradient_on_alpha0_char(u10):
    """ured = MAX(0, u10 - 17.5): band 17.5 .. 17.5 + 0.01 (|u10| + 17.5) m/s (vote G2)."""
    cfg = it.IconTurbConfig()._replace(**sg.one_field("positive_part_rel_width"))
    u = jnp.asarray([u10])
    check_grads(lambda x: tt.alpha0_char(cfg, x), (u,), **CHECK)
    d = jax.grad(lambda x: tt.alpha0_char(cfg, x).sum())(u)
    dh = jax.grad(lambda x: tt.alpha0_char(it.IconTurbConfig()._replace(
        **it.ICON_TURB_HARD_LIMIT), x).sum())(u)
    assert np.isfinite(np.asarray(d)).all()
    assert (float(jnp.abs(d - dh).max()) > 0.0) == (u10 == 17.6)


def test_eager_vs_jit_parity_at_the_default():
    c, a = CALLS["07_turbtran.npz"]
    run = sg.call_fn(it.IconTurbConfig(), c)
    jit_out = jax.jit(run)(a)._asdict()
    with jax.disable_jit():
        eager = run(a)._asdict()
    for k in jit_out:
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(jit_out[k]),
                                   rtol=1e-9, atol=1e-18, err_msg=k)
