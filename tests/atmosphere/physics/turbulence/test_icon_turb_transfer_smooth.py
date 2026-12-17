"""RULE 5 tests of the smoothed ICON turbtran port (votes S1-S8, G1-G3 in
``.physics-validator/icon_oracle/turbdiff/RULES.md``), mirroring the AES graupel ones.

* HARD LIMIT: all widths 0 (``ICON_TURB_HARD_LIMIT``) is the literal hard form, bitwise
  with the compiled oracle (test_icon_turb_transfer.py::test_turbtran_bitwise_vs_oracle).
* GAP: per banked turbtran call, output and column (vote R6), each width field at its
  default (others 0) and all fields at their defaults vs the hard limit, stored in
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
# On the time-step calls no comparison switch is in its band after R1/R2, so that case puts
# column 8's (glacier) gz0 inside the band of gz0 < 0.01 and perturbs gz0 too (vote R9).
GLACIER_IN_BAND = {"gz0": (8, 0.00995)}
CHECK = {"order": 2, "eps": 1e-7, "atol": 1e-6, "rtol": 1e-3}   # AES graupel test values
ICE_COLUMN = 6  # The bank's sea-ice column, evaluated inside the Y1 ramp.
ICE_FRACTION = 0.505
# Peak output-normalized gap in the ice column, against the logical mask
# with all other comparisons at the same default widths.
SEA_ICE_GAPS = {
    "00_turbtran.npz": 0.08808069241825307,
    "04_turbtran.npz": 0.0008939221857713277,
    "07_turbtran.npz": 0.0008936940138037596,
    "10_turbtran.npz": 0.0008911941918376531,
    "13_turbtran.npz": 0.0008894484019056273,
    "16_turbtran.npz": 0.0008890754324730828,
}


@pytest.mark.parametrize("name", GRAD_CALLS)
def test_sea_ice_hard_limit_matches_logical_mask(name):
    c, a = CALLS[name]
    cfg = it.IconTurbConfig(comparison_rel_width=0.0)
    run = sg.call_fn(cfg, c)
    for frac in (0.0, 0.5, ICE_FRACTION, 1.0):
        sic = jnp.where(a["l_sice"], frac, 0.0)
        reference = run(dict(a, l_sice=sic > 0.5))
        hard = run(dict(a, l_sice=None, sea_ice_frac=sic))
        for field, expected, actual in zip(reference._fields, reference, hard):
            np.testing.assert_array_equal(actual, expected, err_msg=field)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_sea_ice_default_gap_per_case(name):
    c, a = CALLS[name]
    np.testing.assert_array_equal(np.flatnonzero(a["l_sice"]), [ICE_COLUMN])
    sic = jnp.where(a["l_sice"], ICE_FRACTION, 0.0)
    run = sg.call_fn(it.IconTurbConfig(), c)
    hard = sg.defined(c, run(a))
    smooth = sg.defined(c, run(dict(a, l_sice=None, sea_ice_frac=sic)))
    gaps = sg.column_gaps(smooth, hard)
    other_cols = np.arange(sic.size) != ICE_COLUMN
    for field, gap in gaps.items():
        np.testing.assert_array_equal(gap[other_cols], 0.0, err_msg=field)
    peak = max(float(gap[ICE_COLUMN]) for gap in gaps.values())
    np.testing.assert_allclose(peak, SEA_ICE_GAPS[name], rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("name", GRAD_CALLS)
def test_sea_ice_gradients_through_default_switch(name):
    c, a = CALLS[name]
    single = {k: v[ICE_COLUMN:ICE_COLUMN + 1] for k, v in a.items()}
    run = sg.call_fn(it.IconTurbConfig(), c)

    def roughness(frac):
        out = run(dict(single, l_sice=None, sea_ice_frac=frac))
        return out.gz0.sum()

    fraction = jnp.asarray([ICE_FRACTION])
    check_grads(roughness, (fraction,), **CHECK)
    derivative = jax.grad(roughness)(fraction)
    assert bool(jnp.all(jnp.isfinite(derivative) & (derivative != 0.0)))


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
    gaps = sg.column_gaps(sg.run(widths, c, a), hard)
    assert set(gaps) == set(GAPS[field][name])
    for k, gap in gaps.items():
        rec = np.zeros_like(gap)
        for i, v in GAPS[field][name][k].items():
            rec[int(i)] = v
        np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12, err_msg=k)
        assert np.array_equal(gap > 0.0, rec > 0.0), k


def _relative_fn(name, widths, override=None, state=STATE):
    """Every output (flattened, normalised per array by its hard-limit max) as a function
    of relative perturbations ``x (1 + u)`` of the ``state`` inputs; ``override``:
    {input: (column, value)}."""
    c, a = CALLS[name]
    a = dict(a, **{k: a[k].at[i].set(v) for k, (i, v) in (override or {}).items()})
    hard = sg.run(it.ICON_TURB_HARD_LIMIT, c, a)
    norm = {k: 1.0 / max(float(np.abs(v).max()), 1e-300) for k, v in hard.items()}
    run = sg.call_fn(it.IconTurbConfig()._replace(**widths), c)

    def f(*us):
        out = run(dict(a, **{k: a[k] * (1.0 + u) for k, u in zip(state, us)}))._asdict()
        return jnp.concatenate([(out[k] * norm[k]).ravel() for k in sorted(out)])
    return f, tuple(jnp.zeros_like(a[k]) for k in state)


@pytest.mark.parametrize("name", GRAD_CALLS)
@pytest.mark.parametrize("field", ["limiter_rel_width", "comparison_rel_width"])
def test_gradients_at_the_default(field, name):
    glacier = field == "comparison_rel_width" and name != "00_turbtran.npz"
    over, state = (GLACIER_IN_BAND, STATE + ("gz0",)) if glacier else (None, STATE)
    if not glacier:
        assert max((v for o in GAPS[field][name].values() for v in o.values()),
                   default=0.0) > 0.0, f"{field} has no gap on {name}: test would be vacuous"
    f, us = _relative_fn(name, DEFAULTS, over, state)
    f = jax.jit(f)
    check_grads(f, us, **CHECK)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, *us).shape)
    g = jax.jit(lambda *v: jax.vjp(f, *v)[1](ct))(*us)
    fh = jax.jit(_relative_fn(name, dict(DEFAULTS, **{field: 0.0}), over, state)[0])
    gh = jax.jit(lambda *v: jax.vjp(fh, *v)[1](ct))(*us)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert all(np.isfinite(np.asarray(x)).all() for x in gh)   # vote R12
    gmax = max(float(jnp.abs(x).max()) for x in g)
    assert max(float(jnp.abs(x - y).max()) for x, y in zip(g, gh)) > 1e-6 * gmax, \
        f"{field}: its smoothing carries no derivative on {name}"   # vote R7


@pytest.mark.parametrize("u10", [17.4, 17.6, 19.0])
def test_positive_part_gradient_on_alpha0_char(u10):
    """ured = MAX(0, u10 - 17.5): band 17.5 .. 17.5 + 0.01 (|u10| + 17.5) m/s (vote G2);
    19 m/s is above it with alpha0 below alpha0_max (vote R8)."""
    cfg = it.IconTurbConfig()._replace(**sg.one_field("positive_part_rel_width"))
    u = jnp.asarray([u10])
    check_grads(lambda x: tt.alpha0_char(cfg, x), (u,), **CHECK)
    d = jax.grad(lambda x: tt.alpha0_char(cfg, x).sum())(u)
    dh = jax.grad(lambda x: tt.alpha0_char(it.IconTurbConfig()._replace(
        **it.ICON_TURB_HARD_LIMIT), x).sum())(u)
    assert np.isfinite(np.asarray(d)).all()
    assert (float(jnp.abs(d - dh).max()) > 0.0) == (u10 == 17.6)
    if u10 > 17.5:
        assert float(jnp.abs(d).max()) > 0.0


def test_eager_vs_jit_parity_at_the_default():
    c, a = CALLS["07_turbtran.npz"]
    run = sg.call_fn(it.IconTurbConfig(), c)
    jit_out = jax.jit(run)(a)._asdict()
    with jax.disable_jit():
        eager = run(a)._asdict()
    for k in jit_out:
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(jit_out[k]),
                                   rtol=1e-9, atol=1e-18, err_msg=k)


def test_edge_states_have_finite_gradients():
    """Review round 2 edge states (votes R3-R5) on a time-step call at the default:
    column 0 calm at the lowest level, column 1 bone dry (qv_2m = 0), column 2 a 4.5 m
    lowest layer with a small tkvm at ke, so rat_m clips to prfsecu = 0.5 < 1 - h_top/10
    and the masked 10 m surface-layer log argument is negative.  Gradients w.r.t. every
    floating-point input (vote R11)."""
    c, a = CALLS["07_turbtran.npz"]
    a = dict(a)
    a["u"] = a["u"].at[0, -1].set(0.0)
    a["v"] = a["v"].at[0, -1].set(0.0)
    for k in ("qv", "qc"):
        a[k] = a[k].at[1].set(0.0)
    a["qv_s"] = a["qv_s"].at[1].set(0.0)
    a["hhl"] = a["hhl"].at[2, -2].set(a["hhl"][2, -1] + 4.5)
    a["tkvm"] = a["tkvm"].at[2, -2].set(1.0e-3)
    run = sg.call_fn(it.IconTurbConfig(), c)
    keys = tuple(k for k, v in a.items()
                 if hasattr(v, "dtype") and jnp.issubdtype(v.dtype, jnp.floating))

    def f(x):
        out = run(dict(a, **x))._asdict()
        return sum(jnp.sum(v) for v in out.values())
    assert np.isfinite(float(jax.jit(f)({k: a[k] for k in keys})))
    g = jax.jit(jax.grad(f))({k: a[k] for k in keys})
    bad = [k for k in keys if not np.isfinite(np.asarray(g[k])).all()]
    assert not bad, bad
