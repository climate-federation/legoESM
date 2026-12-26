"""RULE 5 tests of the smoothed ICON graupel port (votes D11-D22, port/RULES.md).

Five smoothing fields of ``IconGraupelConfig`` (one per switch family); the
three tests per field:

* HARD LIMIT: every field at 0 is the literal hard form, compared bitwise with
  the compiled oracle by ``test_icon_graupel.py::test_icon_graupel_oracle_bitwise``
  (``compare_port.py`` passes ``ICON_GRAUPEL_HARD_LIMIT``); it is the same
  configuration for every field (D18).  ``test_hard_limit_is_literal`` checks
  that width 0 returns the hard expression object itself.
* GAP: per fixture column, that field at its default width (others 0) vs the
  hard limit, default XLA path, x64, each output array scaled by its
  whole-fixture max |hard| (D24); stored in ``icon_graupel_smooth_gaps.json``
  (``port/smooth_gaps.py --write``), asserted at rtol 1e-6 / atol 1e-12 plus the
  zero/non-zero column pattern (D17).  The all-fields-default gap (the
  production setting) is stored and asserted the same way (review C7, vote V4;
  supersedes D25).
* GRADIENT: ``check_grads`` order 1 (rev) at the default (all fields smooth) on
  the 4 base-fixture columns with that field's largest gap (D19, D30: the
  helpers are C1, so order 2 is ill-posed at band edges; measured 9.5 % order-2
  mismatch, see port/RULES.md), plus finite ``jax.grad`` and a non-zero
  difference between the VJP at the default and with that field hard (the
  field's smoothing carries derivative there; review C7, vote V5).  Plus finite
  gradients where qc + qr is tiny (review C3).

Plus the end-to-end ``jax.grad`` with central finite differences on four tuning
coefficients (D20) and eager vs jit parity (D21).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "graupel_1mom"
FIX = PV / "banked" / "fixtures"
sys.path.insert(0, str(PV / "port"))
import smooth_gaps as sg  # noqa: E402

_GAPS_JSON = Path(__file__).with_name("icon_graupel_smooth_gaps.json")
GAPS = json.loads(_GAPS_JSON.read_text()) if _GAPS_JSON.exists() else {}
CASES = {name: (arrays, init, opts) for name, arrays, init, opts in sg.cases(FIX)}
DEFAULTS = {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
STATE = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
# diagnostics also checked by finite differences (review round 3, C9, vote V25)
DIAG = ("prr_gsp", "prs_gsp", "pri_gsp", "prg_gsp", "ddt_tend_t", "ddt_tend_qv", "ddt_tend_qc",
        "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs")


def test_defaults_and_hard_limit():
    assert ig.icon_graupel_widths(ig.IconGraupelConfig()) == DEFAULTS
    assert ig.ICON_GRAUPEL_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(sg.FIELDS) == set(DEFAULTS) == set(GAPS) - {"all_default"} and "all_default" in GAPS
    with pytest.raises(ValueError, match="temperature_width_K"):
        ig.icon_graupel_widths(ig.IconGraupelConfig(temperature_width_K=-0.1))
    arrays, init, opts = CASES["base"]
    with pytest.raises(ValueError, match="widths must name exactly"):
        sg.run(arrays, init, opts, {"presence_width": 1e-9})


def test_hard_limit_is_literal():
    sw = ig._Switches(ig.ICON_GRAUPEL_HARD_LIMIT)
    hard = jnp.asarray([True, False])
    x = jnp.asarray([1.0, -1.0])
    assert sw.gt("comparison_rel_width", hard, x, x) is hard
    assert sw.le("temperature_width_K", hard, x, x) is hard
    assert sw.pos(x, x, x) is x
    assert not sw.diff and sw.safe(x, hard) is x
    soft = ig._Switches(DEFAULTS)
    assert soft.diff and soft.gt("comparison_rel_width", hard, x, x) is not hard


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field, name):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py", FIX, "--write")
    icon_gaps.check(gaps[field][name], GAPS[field][name])


def _cols(field, n=4):
    g = GAPS[field]["base"]
    return sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _sub(arrays, cols):
    return {k: v[np.asarray(cols, int)] for k, v in arrays.items()}


def _call(fields, coefs, opts, init, widths):
    st = sg.static_of(init, opts)
    st.update(iv_start=0, iv_end=fields.t.shape[0])
    return ig.icon_graupel(fields, coefs, zdt=opts["zdt"], qi0=opts["qi0"], qc0=opts["qc0"],
                           widths=widths, **st)


def _relative_state_fn(arrays, init, opts, widths):
    """State and diagnostic outputs (flattened, normalised per array) as a
    function of a dimensionless relative perturbation ``u`` of the state
    (``x (1 + u)``: zeros stay zero; their derivatives are checked exactly by the
    zero-species and ddt-tie tests)."""
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    base = {k: jnp.asarray(v) for k, v in arrays.items()}
    hard = _call(ig.IconGraupelFields(**base), coefs, opts, init, ig.ICON_GRAUPEL_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in STATE + DIAG}

    def f(u):
        st = dict(base, **{k: base[k] * (1.0 + u[i]) for i, k in enumerate(STATE)})
        out = _call(ig.IconGraupelFields(**st), coefs, opts, init, widths)
        return jnp.concatenate([(getattr(out, k) * norm[k]).ravel() for k in STATE + DIAG])
    return f


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field):
    cols = _cols(field)
    assert cols, f"no base-fixture column has a {field} gap: gradient test would be vacuous"
    arrays, init, opts = CASES["base"]
    f = jax.jit(_relative_state_fn(_sub(arrays, cols), init, opts, DEFAULTS))
    u = jnp.zeros((len(STATE),) + arrays["t"][np.asarray(cols)].shape)
    # Per-array FD -> AD convergence for every field (votes V27, V35, V36): each output array's
    # error is normalised by ITS OWN max |AD| (the former max over all arrays hid the snow flux,
    # max |AD| 1.9e-2 vs 9.9; review round 4, codex 4).  Presence and comparison have O(eps)
    # truncation at C1 band edges (qr 5.2 / 5.2e-3 at eps 1e-7 / 1e-10, 10x per decade, job
    # 11744705), so check_grads cannot pass there; it stays for the other three fields.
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
        # >= 5x per decade over ANY three consecutive eps (roundoff may take over at 1e-10:
        # comparison ddt_tend_t 3.7e-5 -> 1.8e-5, job 11747570; vote V38)
        converging = min(errs) <= 1e-2 and any(errs[i] >= 5.0 * errs[i + 1] >= 25.0 * errs[i + 2]
                                               for i in range(len(errs) - 2))
        if not (min(errs) <= 1e-5 or converging):
            bad[name] = errs
    assert not bad, bad
    if field not in ("comparison_rel_width", "presence_width"):
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    f_hard = jax.jit(_relative_state_fn(_sub(arrays, cols), init, opts, dict(DEFAULTS, **{field: 0.0})))
    g_hard = np.asarray(jax.jit(lambda v: jax.vjp(f_hard, v)[1](ct)[0])(u))
    assert np.isfinite(g).all()
    # measured 0.32 (presence) .. 1.45e3 (temperature), job 11737005
    assert np.abs(g - g_hard).max() > 0.0, f"{field}: its smoothing carries no derivative on {cols}"


def test_gradient_finite_at_tiny_cloud_water():
    """qc = 1e-200, qr = 0 at one level: (qc + qr)**2 underflows; the gradient
    stays finite (non-finite in every column before the guards, job 11736909)."""
    arrays, init, opts = CASES["base"]
    sub = _sub(arrays, list(range(8)))
    sub["qc"], sub["qr"] = sub["qc"].copy(), sub["qr"].copy()
    sub["qc"][:, 3], sub["qr"][:, 3] = 1e-200, 0.0
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f0 = {k: jnp.asarray(v) for k, v in sub.items() if k in ig.IconGraupelFields._fields}

    def loss(d):
        out = _call(ig.IconGraupelFields(**dict(f0, **{k: f0[k] + d[k] for k in STATE})), coefs, opts, init,
                    DEFAULTS)
        return sum(jnp.sum(getattr(out, k)) for k in STATE) + jnp.sum(out.prr_gsp + out.prs_gsp)
    g = jax.jit(jax.grad(loss))({k: jnp.zeros_like(f0[k]) for k in STATE})
    bad = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items()}
    assert not any(bad.values()), bad


def test_rain_n0_multiplier_exact_at_factor_one():
    """MIN(1, MAX(1, x)) = 1 for every x (ICON); the tied smooth MIN gave 0.9975
    (review round 2, N7, job 11739002; vote V13)."""
    x = jnp.asarray([0.0, 1e-6, 0.5, 0.97, 1.03, 2.0])
    m = ig._rain_n0_multiplier(ig._Switches(DEFAULTS), jnp.asarray(1.0), x)
    assert np.array_equal(np.asarray(m), np.ones(6))


# dyadic factors: 1 - f and 1 - (1 - f) are exact, so "m == f" below is an exact statement
N0_FACTORS = (0.5, 0.875, 1 - 2.0 ** -7, 1 - 2.0 ** -9, 1 - 2.0 ** -14)
N0_X = jnp.linspace(0.0, 1.2, 240001)


def test_rain_n0_multiplier_hard_limit_is_icon():
    """Width 0: ICON's MIN(1, MAX(f, x)) exactly (RULE 5 hard-limit test of the multiplier)."""
    sw = ig._Switches(ig.ICON_GRAUPEL_HARD_LIMIT)
    for f in N0_FACTORS + (1.0, 1.5):
        m = np.asarray(ig._rain_n0_multiplier(sw, jnp.asarray(f), N0_X))
        assert np.array_equal(m, np.minimum(1.0, np.maximum(f, np.asarray(N0_X)))), f


def test_rain_n0_multiplier_bounds_at_the_default():
    """f <= m <= 1 (ICON's MIN(1, .) bounds it; the smooth MAX of f just below 1 and
    MIN(1, x) = 1 gave up to 1.00245, review round 3, C5, job 11742145; vote V23), and
    ICON's value exactly outside the bands: f for x <= f/2, 1 for x >= 1.05 (a constant
    m == 1 fails the first; review round 4, GLM)."""
    sw = ig._Switches(DEFAULTS)
    x = np.asarray(N0_X)
    for f in N0_FACTORS:
        m = np.asarray(ig._rain_n0_multiplier(sw, jnp.asarray(f), N0_X))
        assert (m <= 1.0).all() and (m >= f).all(), f
        assert (m[x <= f / 2] == f).all() and (m[x >= 1.05] == 1.0).all(), f


def test_rain_n0_multiplier_gradient_at_the_default():
    """C1 through ICON's cap: the AD derivative changes by less than 0.05 between grid
    points 5e-6 apart (votes V29, V30: the hard MIN(1, .) on the smooth form jumped 0.21 at
    f = 0.999, review round 4, codex 1, job 11744453; the C1 form 0.025), is strictly
    between 0 and 1 somewhere (the switch carries derivative), and passes check_grads
    inside the bands."""
    sw = ig._Switches(DEFAULTS)
    for f in N0_FACTORS:
        def m(x, f=f):
            return ig._rain_n0_multiplier(sw, jnp.asarray(f), x)
        d = np.asarray(jax.vmap(jax.grad(m))(N0_X))
        assert np.isfinite(d).all() and np.abs(np.diff(d)).max() < 0.05, (f, np.abs(np.diff(d)).max())
        assert ((d > 0.0) & (d < 1.0)).any(), f
        for x0 in ((f, 1.0 - 0.25 * (1.0 - f), 0.995) if f <= N0_FACTORS[2] else ()):
            check_grads(m, (jnp.asarray(x0),), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)


def test_float32_state_under_x64():
    """float32 fields with x64 enabled: the smooth gates keep the state dtype (the
    lax.scan carry raised TypeError float32 vs float64; review round 3, C1, job
    11742145; vote V20), and the float32 run stays within 1e-4 of the float64 run per
    array, max |f32 - f64| / max |f64| (measured worst 1.42e-5 default, 3.42e-5 hard qg,
    job 11744554; review round 4, GLM; vote V37)."""
    arrays, init, opts = CASES["base"]
    sub64 = _sub(arrays, E2E_COLS)
    sub = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in sub64.items()}
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    for widths in (DEFAULTS, ig.ICON_GRAUPEL_HARD_LIMIT):
        out = _call(ig.IconGraupelFields(**{k: jnp.asarray(v) for k, v in sub.items()}), coefs, opts, init, widths)
        ref = _call(ig.IconGraupelFields(**{k: jnp.asarray(v) for k, v in sub64.items()}), coefs, opts, init, widths)
        for k in STATE:
            assert getattr(out, k).dtype == jnp.float32, k
            assert np.isfinite(np.asarray(getattr(out, k))).all(), k
        rel = {k: float(np.abs(np.asarray(getattr(out, k), np.float64) - np.asarray(getattr(ref, k))).max()
                        / max(np.abs(np.asarray(getattr(ref, k))).max(), 1e-300))
               for k in STATE + ("prr_gsp", "prs_gsp")}
        assert all(np.isfinite(r) and r <= 1e-4 for r in rel.values()), rel


@pytest.mark.parametrize("other", ["dz", "rho", "qnc"])
def test_mixed_float_dtypes_raise(other):
    """float32 fields with one float64 field (x64 on): ICON is all REAL(wp); the mix made
    the lax.scan carry types differ (TypeError, review round 4, codex 3, job 11744453),
    now a ValueError naming the field, hard and default (vote V31)."""
    arrays, init, opts = CASES["base"]
    sub = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in _sub(arrays, E2E_COLS).items()}
    sub[other] = _sub(arrays, E2E_COLS)[other]
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    for widths in (ig.ICON_GRAUPEL_HARD_LIMIT, DEFAULTS):
        try:   # any other outcome (a run, the scan's TypeError) is an assertion failure
            _call(ig.IconGraupelFields(**{k: jnp.asarray(v) for k, v in sub.items()}), coefs, opts, init, widths)
            err = None
        except Exception as e:  # noqa: BLE001 -- the exception type is the assertion
            err = e
        assert isinstance(err, ValueError) and "t's dtype" in str(err) and other in str(err), repr(err)


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bool_, jnp.complex128])
def test_nonfloating_temperature_raises(dtype):
    """Even uniformly non-floating fields must fail the REAL(wp) guard."""
    arrays, _, _ = CASES["base"]
    fields = ig.IconGraupelFields(**{
        k: jnp.asarray(v, dtype=dtype) for k, v in _sub(arrays, E2E_COLS).items()
        if k in ig.IconGraupelFields._fields
    })
    for check in (ig.icon_1mom_dtype, jax.jit(ig.icon_1mom_dtype, static_argnums=1)):
        with pytest.raises(ValueError, match="t must have a floating dtype"):
            check(fields, "icon_graupel")


def test_cold_warm_deposition_follows_icon_nesting():
    """ICON: IF (present) IF (T <= t0) cold ELSE IF (melting) (IF (qv < qsw0) melt ELSE 0)
    ELSE evaporation, as exclusive-branch weights l4 (tle c + (1 - tle)(mw evm m + (1 - mw) e)).
    Distinct dyadic weights and rates (every product exact): a nesting that weights any
    branch differently gives another value.  The blend that counted warm twice gave 2.0
    at (1, 0.5, 1, 1) (review round 3, C3, job 11742145; vote V21); the single 1.5 point
    could not tell several nestings apart (review round 4, GLM)."""
    l4, tle, mw, evm, c, m, e = 0.5, 0.25, 0.75, 0.5, 8.0, 16.0, 64.0
    out = ig._cold_warm_dep(*(jnp.asarray(v) for v in (l4, tle, mw, evm, c, m, e)))
    assert float(out) == l4 * (tle * c + (1 - tle) * (mw * evm * m + (1 - mw) * e)) == 9.25


@pytest.mark.parametrize("dT", [0.1 + 1e-6, 0.5])
def test_no_riming_or_snow_to_graupel_while_shedding(dT):
    """T = t0 + dT everywhere (dT = 0.5 K, and the edge of the 0.1 K temperature band),
    qi = 0, snow present, cloud water inside its presence band (warm3 fractional): ICON
    sheds all rimed water to rain (srim, srim2, sconsg = 0), so neither snow nor graupel
    depends on qc.  Gating on warm3 * (T >= t0) let srim and sconsg act (review round 3,
    C4: srim up to 0.21 qc/dt, job 11742145; vote V22).  qs and qg are differentiated
    separately: in sum(qs + qg) the snow -> graupel conversion cancels (review round 4,
    codex 5: with only the conversion gate reverted, d qs/d qc moved 1.81 -> 1.69 at
    t0 + 0.025 K while d (qs + qg)/d qc stayed 60.27, job 11744453; votes V32, V33)."""
    from legoesm import constants
    arrays, init, opts = CASES["base"]
    sub = {k: np.array(v) for k, v in _sub(arrays, [0, 1, 2, 3]).items()}
    sub["t"] = np.full_like(sub["t"], constants.T_freeze + dT)
    assert (sub["t"] == constants.T_freeze + dT).all(), "isolate the shedding temperature"
    sub["qi"] = np.zeros_like(sub["qi"])
    sub["qc"] = np.full_like(sub["qc"], 1e-15 + 0.5 * DEFAULTS["presence_width"])
    sub["qs"] = np.full_like(sub["qs"], 1e-4)
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f0 = {k: jnp.asarray(v) for k, v in sub.items() if k in ig.IconGraupelFields._fields}
    for q in ("qs", "qg"):
        def species(d, q=q):
            out = _call(ig.IconGraupelFields(**dict(f0, qc=f0["qc"] + d)), coefs, opts, init, DEFAULTS)
            return jnp.sum(getattr(out, q))
        g = np.asarray(jax.jit(jax.grad(species))(jnp.zeros_like(f0["qc"])))
        assert np.isfinite(g).all() and (g == 0.0).all(), (q, np.abs(g).max())


def test_ddt_tend_zero_tie_takes_state_branch():
    """At q_in == q_out == 0, d(ddt_tend_q)/dq_in equals that of (q_out - q_in)/dt
    (the right-hand one); the tie took -1/dt in 919 of 1209 zero-qc base cells
    (review round 3, C7, job 11742145; vote V24)."""
    arrays, init, opts = CASES["base"]
    sub = _sub(arrays, E2E_COLS)
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f0 = {k: jnp.asarray(v) for k, v in sub.items() if k in ig.IconGraupelFields._fields}
    zdtr = 1.0 / opts["zdt"]
    for q in ("qc", "qi", "qr", "qs"):
        def run(d, q=q):
            return _call(ig.IconGraupelFields(**dict(f0, **{q: f0[q] + d})), coefs, opts, init, DEFAULTS)
        g1 = np.asarray(jax.jit(jax.grad(lambda d: jnp.sum(getattr(run(d), f"ddt_tend_{q}"))))(jnp.zeros_like(f0[q])))
        g2 = np.asarray(jax.jit(jax.grad(lambda d: jnp.sum((getattr(run(d), q) - (f0[q] + d)) * zdtr)))(
            jnp.zeros_like(f0[q])))
        z = sub[q] == 0.0
        assert z.any(), q
        assert np.array_equal(g1[z], g2[z]), (q, int((g1[z] != g2[z]).sum()))


def test_snow_deposition_never_above_its_cap():
    """Rate just above 0 (sign weight fractional), cap below it: ICON returns the
    cap; the IF blended with the fractional weight returned more (review round 2,
    N3: 6.3 % of the supersaturation budget at qv = 1.01 qsat_ice, job 11739002;
    vote V11).  Negative rates stay untouched."""
    sw = ig._Switches(DEFAULTS)
    zsvmax = jnp.asarray([1e-6, 1e-6, 1e-6, -1e-6])
    zsvidep = jnp.asarray([1e-6 - 1e-12, 9.9e-7, 0.0, 0.0])
    ssdep = jnp.asarray([5e-12, 5e-9, 5e-7, -3e-7])
    out = np.asarray(ig.snow_dep_cap(sw, ssdep, zsvmax, zsvidep))
    cap = np.asarray(zsvmax - zsvidep)
    assert (out[:3] <= cap[:3]).all() and (out[:3] > 0).all(), (out, cap)
    assert out[3] == -3e-7


def test_zero_species_gradient_is_the_right_hand_one():
    """A level with q = 0 and nothing acting on it: d q_out / d q_in is the
    right-hand derivative (> 0), not the hard kink's 0 (review round 2, N8: 4248
    of 4248 zero-graupel cells of the real ICON input had 0, job 11739002; vote V14)."""
    arrays, init, opts = CASES["base"]
    sub = _sub(arrays, [0, 1])
    for q in ("qc", "qi", "qr", "qs", "qg"):
        sub[q] = np.zeros_like(sub[q])
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f0 = {k: jnp.asarray(v) for k, v in sub.items() if k in ig.IconGraupelFields._fields}
    for q in ("qg", "qs", "qi", "qr", "qc"):
        def out_q(d, q=q):
            out = _call(ig.IconGraupelFields(**dict(f0, **{q: f0[q] + d})), coefs, opts, init, DEFAULTS)
            return jnp.sum(getattr(out, q)[:, 5])
        g = np.asarray(jax.grad(out_q)(jnp.zeros_like(f0[q])))[:, 5]
        assert np.isfinite(g).all() and (g > 0).all(), (q, g)


E2E_COLS = list(range(0, 300, 38))[:8]
E2E_COEFS = ("zcsg", "zvz0i", "icesedi_exp", "zceff_min")


def _e2e_loss():
    arrays, init, opts = CASES["base"]
    sub = {k: jnp.asarray(v) for k, v in _sub(arrays, E2E_COLS).items()}
    fields = ig.IconGraupelFields(**sub)

    @jax.jit
    def loss(coefs):
        out = _call(fields, coefs, opts, init, DEFAULTS)
        return (jnp.sum(out.prr_gsp + out.prs_gsp + out.pri_gsp + out.prg_gsp)
                + jnp.mean(out.t - fields.t))
    return loss, ig.icon_graupel_coefficients(sg.config_of(init))


def test_end_to_end_grad_matches_finite_differences():
    loss, coefs = _e2e_loss()
    c = {k: jnp.asarray(v) for k, v in coefs.items()}
    g = jax.grad(loss)(c)
    assert all(np.isfinite(np.asarray(v)).all() for v in g.values())
    nonzero = 0
    for k in E2E_COEFS:
        h = 1e-6 * abs(coefs[k])
        fd = (float(loss(dict(c, **{k: c[k] + h}))) - float(loss(dict(c, **{k: c[k] - h})))) / (2 * h)
        ad = float(g[k])
        print(f"e2e d loss / d {k}: ad {ad:.10e} fd {fd:.10e}")
        assert ad == pytest.approx(fd, rel=1e-4, abs=1e-14)
        nonzero += ad != 0.0
    assert nonzero >= 2


def test_eager_vs_jit_parity_at_the_default():
    arrays, init, opts = CASES["base"]
    sub = {k: jnp.asarray(v) for k, v in _sub(arrays, E2E_COLS).items()}
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    fields = ig.IconGraupelFields(**sub)
    jit_out = jax.jit(lambda f, c: _call(f, c, opts, init, DEFAULTS))(fields, coefs)
    with jax.disable_jit():
        eager = _call(fields, coefs, opts, init, DEFAULTS)
    for k in ig.IconGraupelFields._fields:
        np.testing.assert_allclose(np.asarray(getattr(eager, k)), np.asarray(getattr(jit_out, k)),
                                   rtol=1e-9, atol=1e-18, err_msg=k)
