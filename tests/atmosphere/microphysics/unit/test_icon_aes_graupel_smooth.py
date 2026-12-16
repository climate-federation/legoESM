"""RULE 5 tests of the smoothed ICON AES graupel port: the NWP port's five
switch fields and method (icon_switches; test_icon_graupel_smooth.py).

* HARD LIMIT: every field at 0 is the literal hard form, bitwise with the
  compiled oracle (test_icon_aes_graupel.py::test_icon_aes_graupel_oracle_bitwise).
* GAP: per fixture column, that field at its default (others 0) vs the hard
  limit, stored in icon_aes_graupel_smooth_gaps.json (port/smooth_gaps.py
  --write), asserted at rtol 1e-6 / atol 1e-12 plus the non-zero pattern; the
  all-fields-default gap likewise.
* GRADIENT: at the default, on the 4 base columns with that field's largest
  gap: forward derivative converges to central differences per output array
  (``fd_bad``), ``check_grads`` order 1 (rev), and the VJP differs from the one
  with that field hard (its smoothing carries derivative).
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

from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_muphys"
# own module name: the NWP tests import their port's smooth_gaps as ``smooth_gaps``
_spec = importlib.util.spec_from_file_location("aes_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_aes_graupel_smooth_gaps.json").read_text())
CASES = {name: (arrays, opts) for name, arrays, opts in sg.cases(PV / "banked" / "fixtures")}
DEFAULTS = {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
STATE = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
DIAG = ("pflx", "prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp", "pre_gsp")


def fd_bad(f, u, names, sizes, key=1, first_order=False):
    """Arrays whose forward derivative does not converge to central differences:
    error per array normalised by its own max |derivative|; pass when <= 1e-5 at
    some eps, or <= 1e-2 and falling >= 5x per decade over three consecutive eps
    (the NWP criterion, votes V27/V35/V36/V38).  ``first_order``: also pass when
    EVERY element's error (on the array's scale) is <= 1e-5 at some eps or falls
    >= 5x at each of the last three eps steps, the O(eps) truncation of central
    differences at a C1 band edge (vote V22); per element, so a constant error in
    one cell cannot hide behind a converging one in another (review round 2)."""
    v = jax.random.normal(jax.random.PRNGKey(key), u.shape)
    ad = np.asarray(jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])(u, v))
    assert sum(sizes) == ad.size
    edges = np.cumsum([0] + list(sizes))
    fds = [(np.asarray(f(u + e * v)) - np.asarray(f(u - e * v))) / (2 * e) for e in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)]
    assert np.isfinite(ad).all() and all(np.isfinite(fd).all() for fd in fds)
    bad = {}
    for name, lo, hi in zip(names, edges[:-1], edges[1:]):
        scale = max(np.abs(ad[lo:hi]).max(), np.abs(fds[-1][lo:hi]).max())
        if scale == 0.0:
            continue
        errs = [np.abs(fd[lo:hi] - ad[lo:hi]).max() / scale for fd in fds]
        converging = not first_order and min(errs) <= 1e-2 and any(errs[i] >= 5.0 * errs[i + 1] >= 25.0 * errs[i + 2]
                                               for i in range(len(errs) - 2))
        linear = False
        if first_order:
            e = np.stack([np.abs(fd[lo:hi] - ad[lo:hi]) / scale for fd in fds])
            drops = np.all(e[1:-1] >= 5.0 * e[2:], axis=0)
            linear = bool(np.all((e.min(axis=0) <= 1e-5) | drops))
        if not (min(errs) <= 1e-5 or converging or linear):
            bad[name] = errs
    return bad


def test_defaults_and_hard_limit():
    assert ag.icon_aes_graupel_widths(ag.IconAesGraupelConfig()) == DEFAULTS
    assert ag.ICON_AES_GRAUPEL_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(DEFAULTS) == set(GAPS) - {"all_default"}
    with pytest.raises(ValueError, match="temperature_width_K"):
        ag.icon_aes_graupel_widths(ag.IconAesGraupelConfig(temperature_width_K=-0.1))
    arrays, opts = CASES["base"]
    with pytest.raises(ValueError, match="widths must name exactly"):
        sg.run(arrays, opts, {"presence_width": 1e-9})


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    arrays, opts = CASES[name]
    hard = sg.run(arrays, opts, ag.ICON_AES_GRAUPEL_HARD_LIMIT)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    gap = sg.column_gap(sg.run(arrays, opts, widths), hard)
    rec = np.zeros_like(gap)
    for i, v in GAPS[field][name].items():
        rec[int(i)] = v
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)
    assert np.array_equal(gap > 0.0, rec > 0.0)


def _cols(field, n=4):
    g = GAPS[field]["base"]
    return sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _relative_fn(cols, widths):
    """State and diagnostics (flattened, normalised per array) as a function of a
    relative perturbation ``u`` of the state, ``x (1 + u)``."""
    arrays, opts = CASES["base"]
    base = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in arrays.items()}
    c = ag.icon_aes_graupel_constants()

    def call(st, w):
        return ag.icon_aes_graupel(ag.AesGraupelFields(**st), c, dt=opts["dt"], cia=opts["cia"], iv_start=0,
                                   iv_end=len(cols), k_start=0, widths=w)
    hard = call(base, ag.ICON_AES_GRAUPEL_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in STATE + DIAG}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
        out = call(st, widths)
        return jnp.concatenate([(getattr(out, k) * norm[k]).ravel() for k in STATE + DIAG])
    return f, base["t"].shape


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field):
    cols = _cols(field)
    assert cols, f"no base column has a {field} gap: gradient test would be vacuous"
    f, shp = _relative_fn(cols, DEFAULTS)
    f = jax.jit(f)
    u = jnp.zeros((len(STATE),) + shp)
    n = shp[0] * shp[1]
    # temperature: its columns hold cells exactly on T thresholds (tfrz_hom 236.15 K), the
    # one-sided C1 step's band edge; FD error falls 10x per decade over the whole ladder
    # (qr 485 .. 0.37, job d5e7e9e87f, port/grad_localize.py), so first-order convergence is
    # accepted and check_grads skipped there (vote V22, as NWP for presence/comparison)
    edge = field == "temperature_width_K"
    bad = fd_bad(f, u, STATE + DIAG, [n if k in STATE + ("pflx",) else shp[0] for k in STATE + DIAG],
                 first_order=edge)
    assert not bad, bad
    if field == "comparison_rel_width":
        # check_grads' single eps 1e-7 crosses band edges here (VJP projection off by 22 %), so its
        # own projection (RandomState(0): tangent, then cotangent) must instead converge to the VJP
        # over eps 1e-8 .. 1e-11: >= 5x drops to 1e-10 and min <= 1e-3 (vote V23; measured 5.1e-2,
        # 5.1e-3, 5.1e-4, 4.8e-5, port/grad_sweep.py, table in port/RULES.md)
        rng = np.random.RandomState(0)
        y, vjp = jax.vjp(f, u)
        t = rng.randn(*u.shape)
        c = rng.randn(*np.shape(y))
        ip = float(np.dot(t.ravel(), np.asarray(vjp(jnp.asarray(c))[0]).ravel()))
        r = [abs(float(np.dot(((np.asarray(f(u + e * t)) - np.asarray(f(u - e * t))) / (2 * e)).ravel(),
                              c.ravel())) - ip) / abs(ip) for e in (1e-8, 1e-9, 1e-10, 1e-11)]
        assert min(r) <= 1e-3 and r[0] >= 5.0 * r[1] and r[1] >= 5.0 * r[2], r
    elif not edge:
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    fh = jax.jit(_relative_fn(cols, dict(DEFAULTS, **{field: 0.0}))[0])
    gh = np.asarray(jax.jit(lambda v: jax.vjp(fh, v)[1](ct)[0])(u))
    assert np.isfinite(g).all()
    assert np.abs(g - gh).max() > 0.0, f"{field}: its smoothing carries no derivative on {cols}"


def test_eager_vs_jit_parity_at_the_default():
    arrays, opts = CASES["base"]
    sub = {k: jnp.asarray(v[:16]) for k, v in arrays.items()}
    c = ag.icon_aes_graupel_constants()

    def call(st):
        return ag.icon_aes_graupel(ag.AesGraupelFields(**st), c, dt=opts["dt"], cia=opts["cia"], iv_start=0,
                                   iv_end=16, k_start=0, widths=DEFAULTS)
    jit_out = jax.jit(call)(sub)
    with jax.disable_jit():
        eager = call(sub)
    for k in STATE + DIAG:
        np.testing.assert_allclose(np.asarray(getattr(eager, k)), np.asarray(getattr(jit_out, k)),
                                   rtol=1e-9, atol=1e-18, err_msg=k)


@pytest.mark.parametrize("name", ["base", "subdomain"])
def test_pflx_kept_where_icon_does_not_write(name):
    """pflx is INTENT(OUT) but written only in the selected columns at and below the
    first level holding a precipitating species (input state, from kstart); a
    non-zero sentinel there must come back unchanged, and every written cell differs."""
    arrays, opts = CASES[name]
    sentinel = 7.0
    out = sg.run(dict(arrays, pflx=np.full_like(arrays["pflx"], sentinel)), opts, ag.ICON_AES_GRAUPEL_HARD_LIMIT)
    qmin = ag.icon_aes_graupel_constants()["qmin"]
    ncol, nlev = arrays["t"].shape
    pres = np.zeros((ncol, nlev), bool)
    for s in ("qr", "qi", "qs", "qg"):
        pres |= arrays[s] > qmin
    pres[:, : opts["kstart"] - 1] = False
    written = np.cumsum(pres, axis=1) > 0
    cols = np.zeros(ncol, bool)
    cols[opts["ivstart"] - 1: opts["ivend"]] = True
    written &= cols[:, None]
    assert written.any() and (~written).any()
    np.testing.assert_array_equal(out["pflx"][~written], sentinel)
    assert (out["pflx"][written] != sentinel).all()


@pytest.mark.parametrize("hard", [True, False])
@pytest.mark.parametrize("name", sorted(CASES))
def test_column_water_closes(name, hard):
    """Per selected column: |sum_k rho dz (q_tot' - q_tot) + dt * surface precipitation|
    <= 1e-12 sum_k rho dz q_tot, hard form and default (vote V21; the smooth limiter
    and sink of votes V17/V18 and no clip, V19)."""
    arrays, opts = CASES[name]
    widths = ag.ICON_AES_GRAUPEL_HARD_LIMIT if hard else sg.default_widths()
    out = sg.run(arrays, opts, widths)
    m = arrays["rho"] * arrays["dz"]
    sp = ("qv", "qc", "qi", "qr", "qs", "qg")
    q0, q1 = sum(arrays[s] for s in sp), sum(out[s] for s in sp)
    res = (m * (q1 - q0)).sum(1) + opts["dt"] * sum(out[k] for k in ("prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp"))
    sl = slice(opts["ivstart"] - 1, opts["ivend"])
    np.testing.assert_array_less(np.abs(res[sl]) / (m * q0).sum(1)[sl], 1e-12)
