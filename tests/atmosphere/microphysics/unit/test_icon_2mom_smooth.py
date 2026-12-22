"""RULE 5 tests of the smoothed ICON 2-moment port (stage S6): the graupel ports' five switch
fields and method (icon_switches; votes V80-V93 in .physics-validator/icon_oracle/sb2m/port/
RULES.md, with gradient scope revised by V96).

* HARD LIMIT: every field at 0 is ICON's form, bitwise with the compiled oracle
  (test_icon_2mom.py::test_icon_2mom_oracle_bitwise runs compare_port.py with
  ICON_2MOM_HARD_LIMIT).
* GAP: per whole-call fixture column, that field at its default (others 0) vs the hard limit,
  stored in icon_2mom_smooth_gaps.json (port/smooth_gaps.py --write), asserted at rtol 1e-6 /
  atol 1e-12 plus the pattern of entries above that floor; the all-fields-default gap likewise (V90).
* GRADIENT (V96): reverse mode per width field on a process with an active switch at
  the default widths. Check central differences and a finite, non-zero VJP that
  changes when that width is zero. Whole-call forward mode checks central differences
  for relative condensate and number perturbations on the four largest all-default-gap
  mcrph_ice_dt30 columns, finite and non-zero
  JVPs on both dt30 fixtures, and total surface precipitation sensitivity to uniform warming.
  Both modes use order-1 check_grads with a finite-difference sweep fallback.
Eager vs jit parity is checked here. Column water closure at the default and hard limit
is checked in test_icon_2mom.py::test_column_water_closure.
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
    # Entries below the absolute floor are rounding noise.
    assert np.array_equal(gap > 1e-12, rec > 1e-12)


def test_partial_sublimation_gate_respects_ice_reservoir():
    c = m.icon_2mom_constants()
    sw = m.Switches(DEFAULTS)
    tk = jnp.asarray(255.0)
    qsat_i = m._e_es(c, tk) / (c["rv"] * tk)
    qv, qi = 0.99 * qsat_i, 1e-9
    assert 0.0 < sw.cgt(qv < qsat_i, qsat_i, qv) < 1.0

    out = m._vapor_dep_relaxation(c, 30.0, tk, 8e4, 1.0, qv, qi, 1e4,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sw)
    condensate = np.asarray(out[1:9:2])
    assert np.all(condensate >= 0.0), condensate
    assert out[0] >= 0.0
    np.testing.assert_allclose(out[0] + condensate.sum(), qv + qi, rtol=1e-15, atol=0.0)


def test_inactive_riming_with_zero_conversion_denominator_has_finite_gradient():
    c = m.icon_2mom_constants()
    sw = m.Switches(DEFAULTS)
    qi, ni = jnp.asarray(1e-5), 1e4
    # Pick a power-of-two diameter so the conversion bracket is exactly zero in x64.
    c = dict(c, ice_a_geo=2.0**-12, ice_b_geo=0.0)
    x = m._meanmass(c, qi, ni, c["ice_x_min"], c["ice_x_max"], sw)
    d = m._diameter(c, "ice", x)
    c["pi6_rhoice"] = x / (d * (d * d))
    assert c["pi6_rhoice"] * (d * (d * d)) / x - 1.0 == 0.0

    def graupel(qc):
        # No cloud water means the conversion weight is zero.
        out = m._ice_snow_riming(c, "ice", 30.0, jnp.asarray(255.0), 1.0, 1.0, 0.0,
                                 qc, 1e6, 0.0, 0.0, qi, ni, 0.0, 0.0, 0.0, 0.0, sw)
        return out[8]

    grad = jax.grad(graupel)(jnp.asarray(0.0))
    assert np.isfinite(grad), grad


def _cols(field, n=4):
    g = GAPS[field]["mcrph_ice_dt30"]
    return sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _relative_fn(cols, widths, inputs):
    """Level outputs and surface fluxes (flattened, normalised per array by the hard-limit
    maximum) as a function of a relative perturbation ``u`` of the selected inputs,
    ``x (1 + u)``."""
    state, dt = CASES["mcrph_ice_dt30"]
    base = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in state.items()}
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    hard = m.icon_2mom(base, c, dt, widths=m.ICON_2MOM_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(hard[k]).max()), 1e-300) for k in LEVEL_OUT + SFC_OUT}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(inputs)})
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


@pytest.mark.parametrize("field, fixture, cell, inputs, outputs, process, switch, vary", [
    # qr just above q_crit, inside the rain sedimentation presence ramp.
    pytest.param("presence_width", "proc_7_sedi_vel_rain", (6, 17),
                 ("qr", "qnr", "rhocorr"), ("vn", "vq"),
                 lambda c, dt, x, sw: m._sedi_vel_rain(c, *x, sw=sw), "pres", "qr",
                 id="presence_width"),
    # tk is 0.01 K above tmelt, inside the evaporation temperature ramp.
    pytest.param("temperature_width_K", "proc_18_evaporation_snow", (8, 0),
                 ("tk", "qv", "rhocorr", "qs", "qns"), ("qv", "qs", "qns"),
                 lambda c, dt, x, sw: m._evaporation(c, "snow", dt, *x, sw=sw), "tgt", "tk",
                 id="temperature_width_K"),
    # The MIN(tau, 1) cap in accretion sees tau just below 1.
    pytest.param("limiter_rel_width", "proc_2_accretionSB", (10, 23),
                 ("qc", "qnc", "qr"), ("qc", "qnc", "qr"),
                 lambda c, dt, x, sw: m._accretion_sb(c, dt, *x, sw=sw), "min", "qc",
                 id="limiter_rel_width"),
    # The number update (melt_q - qg) / x + qng is small positive after cancellation.
    pytest.param("positive_part_rel_width", "proc_16_graupel_melting", (7, 0),
                 ("tk", "qv", "rhocorr", "qg", "qng", "qr", "qnr"), ("qg", "qng", "qr", "qnr"),
                 lambda c, dt, x, sw: m._graupel_melting(c, dt, *x, sw=sw), "pos", "qng",
                 id="positive_part_rel_width"),
    # Vapour pressure is just above ice saturation in the heterogeneous nucleation gate.
    # Vary qv at fixed tk so the Phillips immersion lookup's float32 temperature stays fixed.
    pytest.param("comparison_rel_width", "proc_11_ice_nucleation_homhet", (5, 14),
                 ("tk", "pres", "w", "qv", "qc", "qi", "qni", "ninact"),
                 ("qv", "qi", "qni", "ninact"),
                 lambda c, dt, x, sw: m._ice_nucleation_homhet(c, *x, sw=sw), "cgt", "qv",
                 id="comparison_rel_width"),
])
def test_process_gradients_at_the_default(field, fixture, cell, inputs, outputs, process,
                                          switch, vary, monkeypatch):
    """Use one banked density-unit cell (zero-based column, level, w at the upper face)."""
    with np.load(PV / "banked" / "fixtures" / f"{fixture}.npz") as z:
        base = jnp.asarray([z[f"in_{k}"][cell] for k in inputs])
        dt = float(z["dt"])
    c = m.icon_2mom_constants()
    sw = m.Switches(DEFAULTS)
    hard = m.Switches(dict(DEFAULTS, **{field: 0.0}))
    calls = []
    apply_switch = getattr(sw, switch)

    def record(*args):
        value = apply_switch(*args)
        calls.append((args, value))
        return value

    with monkeypatch.context() as patch:
        patch.setattr(sw, switch, record)
        at_default = jnp.asarray(process(c, dt, base, sw))
    args, value = calls[0]
    if switch == "min":
        a, b = args
        span = DEFAULTS[field] * (jnp.abs(a) + jnp.abs(b))
        # The relative MIN uses the MAX ramp on (-a, -b).
        weight = 0.5 + (b - a) / span
        assert value < jnp.minimum(a, b), f"{field}: the limiter returned its hard value"
    elif switch == "pos":
        _, x, _ = args
        assert x > 0.0
        weight = value / x
    else:
        weight = value
    assert 0.0 < weight < 1.0, f"{field}: switch is inactive on {fixture}{cell} (weight={weight})"

    at_hard = jnp.asarray(process(c, dt, base, hard))
    scale = jnp.maximum(jnp.maximum(jnp.abs(at_default), jnp.abs(at_hard)), 1e-300)
    index = inputs.index(vary)

    def relative_process(u, switches):
        x = base.at[index].multiply(1.0 + u[0])
        return jnp.asarray(process(c, dt, x, switches)) / scale

    f = jax.jit(lambda u: relative_process(u, sw))
    fh = jax.jit(lambda u: relative_process(u, hard))
    u = jnp.zeros(1)
    bad = fd_bad(f, u, outputs, [1] * len(outputs), first_order=True)
    assert not bad, bad
    try:
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    except AssertionError:
        # a single eps crossing a band edge: the projection must converge to the VJP instead
        r = _vjp_sweep(f, u)
        assert min(r) <= 1e-3 and any(r[i] >= 5.0 * r[i + 1] for i in range(len(r) - 1)), r
    ct = jax.random.normal(jax.random.PRNGKey(0), at_default.shape)
    g = np.asarray(jax.vjp(f, u)[1](ct)[0])
    gh = np.asarray(jax.vjp(fh, u)[1](ct)[0])
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0
    assert np.isfinite(gh).all()
    assert np.abs(g - gh).max() > 0.0, f"{field}: its smoothing carries no derivative on {fixture}{cell}"


def _jvp_sweep(f, u):
    """Compare the check_grads forward direction to central differences across step sizes."""
    t = jnp.asarray(np.random.RandomState(0).randn(*u.shape))
    jvp = np.asarray(jax.jvp(f, (u,), (t,))[1])
    scale = np.abs(jvp).max()
    assert np.isfinite(jvp).all() and scale > 0.0
    return [
        np.abs((np.asarray(f(u + e * t)) - np.asarray(f(u - e * t))) / (2 * e) - jvp).max() / scale
        for e in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
    ]


def test_whole_call_jvp_at_the_default():
    cols = _cols("all_default")
    assert len(cols) == 4
    # Hold temperature and vapour fixed to avoid float32 lookup rounding in the
    # Phillips nucleation table across the small finite-difference steps.
    inputs = tuple(k for k in STATE if k not in ("tk", "qv"))
    f, shp = _relative_fn(cols, DEFAULTS, inputs)
    f = jax.jit(f)
    u = jnp.zeros((len(inputs),) + shp)
    n = shp[0] * shp[1]
    bad = fd_bad(f, u, LEVEL_OUT + SFC_OUT, [n] * len(LEVEL_OUT) + [shp[0]] * len(SFC_OUT),
                 first_order=True)
    assert not bad, bad
    try:
        check_grads(f, (u,), order=1, modes=["fwd"], eps=1e-7, atol=1e-6, rtol=1e-3)
    except AssertionError:
        r = _jvp_sweep(f, u)
        assert min(r) <= 1e-3 and any(a >= 5.0 * b for a, b in zip(r, r[1:])), r


@pytest.mark.parametrize("name", ("mcrph_dt30", "mcrph_ice_dt30"))
def test_jvp_finite_on_every_fixture_column(name):
    """Every output tangent is finite across all columns of the fixture."""
    state, dt = CASES[name]
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    base = {k: jnp.asarray(v) for k, v in state.items()}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
        return m.icon_2mom(st, c, dt)

    u = jnp.zeros((len(STATE),) + base["tk"].shape)
    v = jax.random.normal(jax.random.PRNGKey(0), u.shape)
    tangent = jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])(u, v)
    for k, value in tangent.items():
        assert np.isfinite(value).all(), (name, k)
    assert any(np.any(value != 0.0) for value in tangent.values()), name


def test_end_to_end_jvp_matches_finite_differences():
    """d(total surface precipitation)/d(uniform warming) of the ice fixture: forward mode vs
    central differences, best of eps 1e-3 .. 1e-6 K within 1e-4 relative (the graupel precedent)."""
    state, dt = CASES["mcrph_ice_dt30"]
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    base = {k: jnp.asarray(v) for k, v in state.items()}

    def loss(dT):
        out = m.icon_2mom(dict(base, tk=base["tk"] + dT), c, dt)
        return sum(jnp.sum(out[k]) for k in SFC_OUT)
    lj = jax.jit(loss)
    g = float(jax.jit(lambda dT: jax.jvp(loss, (dT,), (jnp.ones_like(dT),))[1])(0.0))
    fds = [(float(lj(e)) - float(lj(-e))) / (2 * e) for e in (1e-3, 1e-4, 1e-5, 1e-6)]
    assert g != 0.0 and np.isfinite(g)
    assert min(abs(fd - g) for fd in fds) <= 1e-4 * abs(g), (g, fds)


def test_eager_vs_jit_parity_at_the_default():
    state, dt = CASES["mcrph_ice_dt30"]
    sub = {k: jnp.asarray(v[:4]) for k, v in state.items()}
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    jit_out = jax.jit(lambda s: m.icon_2mom(s, c, dt))(sub)
    explicit = jax.jit(lambda s: m.icon_2mom(s, c, dt, widths=DEFAULTS))(sub)
    assert jit_out.keys() == explicit.keys()
    for k in jit_out:
        np.testing.assert_array_equal(np.asarray(jit_out[k]).view(np.uint64),
                                      np.asarray(explicit[k]).view(np.uint64), err_msg=k)
    with jax.disable_jit():
        eager = m.icon_2mom(sub, c, dt)
    for k in LEVEL_OUT + SFC_OUT:
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(jit_out[k]), rtol=1e-9, atol=1e-18,
                                   err_msg=k)
