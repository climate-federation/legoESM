"""RULE 5 tests of the smoothed ICON sub-grid orography port (votes D5, E1-E8; RULES.md in
``.physics-validator/icon_oracle/sso_cosmo/port``).

Five width fields of ``IconSSOConfig`` (one per switch family); three tests per field:

* HARD LIMIT: every width 0 is the literal hard form, bitwise vs the compiled oracle in
  ``test_icon_sso.py::test_hard_form_bitwise_vs_oracle`` (same configuration for all).
* GAP: per fixture column, that width at its default (others 0) vs the hard limit, default
  XLA path, x64; per column and output array |smooth - hard| / max|hard| (E7), max over
  arrays and levels; stored in ``icon_sso_smooth_gaps.json`` (``compare_port.py --gaps``),
  asserted at rtol 1e-6 / atol 1e-12 plus the zero/non-zero column pattern (E8).  The
  all-default gap (the production setting) likewise.
* GRADIENT: ``check_grads`` order 1 (rev) at all-default widths on the column with that
  field's largest gap (E6), finite ``jax.grad`` on every fixture column, and a non-zero
  difference between the VJP at the default and with that field hard.
"""
import importlib.util
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag import icon_sso as isso  # noqa: E402
from legoesm.grids.topography import SSOFields  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sso_cosmo"
FIX = PV / "banked" / "fixtures"
sys.path.insert(0, str(PV / "port"))
# Unique module name: other ICON oracle ports also ship a compare_port.py.
_spec = importlib.util.spec_from_file_location("icon_sso_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

GAPS = json.loads(Path(__file__).with_name("icon_sso_smooth_gaps.json").read_text())
CASES = {name: (z, m, c) for name, z, m, c in cp.cases(FIX)}
FIELDS = sorted(isso.WIDTH_FIELDS)


def test_gap_table_covers_every_field_and_case():
    assert set(GAPS) == set(FIELDS) | {"all_default"}
    assert all(set(GAPS[f]) == set(CASES) for f in GAPS)
    assert all(np.isfinite(c).all() for f in GAPS for c in GAPS[f].values())
    assert isso.ICON_SSO_HARD_LIMIT == {k: 0.0 for k in FIELDS}


@pytest.mark.parametrize("field", FIELDS + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field):
    widths = cp.WIDTHS if field == "all_default" else dict(cp.HARD, **{field: cp.WIDTHS[field]})
    got = cp.column_gaps(FIX, widths)
    for name in CASES:
        gap, rec = np.asarray(got[name]), np.asarray(GAPS[field][name])
        np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12, err_msg=name)
        assert np.array_equal(gap > 1e-12, rec > 1e-12), name     # pattern above atol (vote F1)


def _largest_gap(field):
    best = max(((v, n, i) for n, col in GAPS[field].items() for i, v in enumerate(col)))
    assert best[0] > 1e-12, f"no fixture column has a {field} gap above rounding (vote Q1): gradient test would be vacuous"
    return best[1], best[2]


def _loss(name, i, widths):
    """Weighted sum of the column's tendencies and surface stress vs (u, v, T, stdh); stdh
    is the argument of the zeff switch (vote R1)."""
    z, m, c = CASES[name]
    cfg = isso.IconSSOConfig(**m["params"], **widths)
    a = {k: jnp.asarray(z[f"in_{k}"][i:i + 1]) for k in (
        "p_full", "p_half", "geo_full", "T", "u", "v", "geo_sfc", "std", "gamma", "theta",
        "sigma", "lat_mask", "sfcfric_fac")}
    k1, k2 = jax.random.split(jax.random.PRNGKey(7))
    r1, r2 = (jax.random.normal(k, a["u"].shape) for k in (k1, k2))

    def f(u, v, t, std):
        o = isso.icon_sso_drag(
            a["p_full"], a["p_half"], a["geo_full"], t, u, v,
            SSOFields(std, a["gamma"], a["theta"], a["sigma"]), geo_sfc=a["geo_sfc"],
            lat_mask=a["lat_mask"], sfcfric_fac=a["sfcfric_fac"], dt=m["dt"], cfg=cfg,
            g=c["g"], R_d=c["R_d"], c_pd=c["c_pd"])
        return (jnp.sum(r1 * o.dudt + r2 * o.dvdt) * m["dt"] + jnp.sum(o.taux_sfc + o.tauy_sfc))
    return f, (a["u"], a["v"], a["T"], a["std"])


@pytest.mark.parametrize("field", FIELDS)
def test_gradients_at_the_default(field):
    name, i = _largest_gap(field)
    f, x = _loss(name, i, cp.WIDTHS)
    check_grads(f, x, order=1, modes=["rev"], eps=1e-6)
    g_def = jax.grad(f, argnums=(0, 1, 2, 3))(*x)
    fh, _ = _loss(name, i, dict(cp.WIDTHS, **{field: 0.0}))
    g_hard = jax.grad(fh, argnums=(0, 1, 2, 3))(*x)
    assert all(np.isfinite(np.asarray(a)).all() for a in g_def + g_hard)     # vote P2
    assert any(np.any(np.asarray(a) != np.asarray(b)) for a, b in zip(g_def, g_hard)), \
        f"{field}: smoothing carries no derivative on {name}[{i}]"


@pytest.mark.parametrize("name", sorted(CASES))
def test_gradient_finite_on_every_column(name):
    z = CASES[name][0]
    for i in range(z["in_T"].shape[0]):
        f, x = _loss(name, i, cp.WIDTHS)
        for gk in jax.grad(f, argnums=(0, 1, 2, 3))(*x):
            assert np.all(np.isfinite(np.asarray(gk))), f"{name}[{i}]"


@pytest.mark.parametrize("case", ["flat_stdh0", "calm_uv0", "p_top0"])
def test_gradient_finite_on_degenerate_inputs(case):
    """Masked branches must not leak NaN into gradients (vote I4): stdh = 0 (flat terrain,
    0/0 before the lo_sso mask), u = v = 0 (sqrt at 0 in the wind norms), p_half[0] = 0
    (top placeholder density).  Gradient w.r.t. (u, v, T, p_half), all-default widths and
    hard form."""
    z, m, c = CASES["l90_default"]
    i = m["columns"].index("westerly")
    a = {k: jnp.asarray(z[f"in_{k}"][i:i + 1]) for k in (
        "p_full", "p_half", "geo_full", "T", "u", "v", "geo_sfc", "std", "gamma", "theta",
        "sigma", "lat_mask", "sfcfric_fac")}
    if case == "flat_stdh0":
        a.update(std=jnp.zeros_like(a["std"]), sigma=jnp.zeros_like(a["sigma"]))
    elif case == "calm_uv0":
        a.update(u=jnp.zeros_like(a["u"]), v=jnp.zeros_like(a["v"]))
    else:
        a.update(p_half=a["p_half"].at[:, 0].set(0.0))
    for widths in (cp.WIDTHS, cp.HARD):
        cfg = isso.IconSSOConfig(**m["params"], **widths)

        def f(u, v, t, ph, cfg=cfg):
            o = isso.icon_sso_drag(
                a["p_full"], ph, a["geo_full"], t, u, v,
                SSOFields(a["std"], a["gamma"], a["theta"], a["sigma"]), geo_sfc=a["geo_sfc"],
                lat_mask=a["lat_mask"], sfcfric_fac=a["sfcfric_fac"], dt=m["dt"], cfg=cfg,
                g=c["g"], R_d=c["R_d"], c_pd=c["c_pd"])
            return jnp.sum(o.dudt + o.dvdt) * m["dt"] + jnp.sum(o.taux_sfc + o.tauy_sfc)
        for gk in jax.grad(f, argnums=(0, 1, 2, 3))(a["u"], a["v"], a["T"], a["p_half"]):
            assert np.all(np.isfinite(np.asarray(gk))), (case, widths is cp.HARD)


def test_clamp01_bounded_exact_c1():
    """Soft linear-segment fraction clamp (votes J1, K3, L1): within [0, 1] everywhere, exact
    on [w, 1 - w], 0 / 1 outside; derivative finite, in [0, 4/3] (the cubic's slope 4t - 3t^2
    peaks at t = 2/3) and continuous at the four joins."""
    w = cp.WIDTHS["crossing_rel_width"]
    f = jnp.linspace(-2.0, 3.0, 50001)
    c = np.asarray(isso._clamp01(f, w))
    assert c.min() >= 0.0 and c.max() <= 1.0
    fn = np.asarray(f)
    inner = (fn >= w) & (fn <= 1.0 - w)
    np.testing.assert_allclose(c[inner], fn[inner], rtol=0, atol=1e-15)
    assert np.all(c[fn <= 0.0] == 0.0) and np.all(c[fn >= 1.0] == 1.0)
    d = np.asarray(jax.vmap(jax.grad(lambda x: isso._clamp01(x, w)))(f))
    assert np.all(np.isfinite(d)) and d.min() >= 0.0 and d.max() <= 4.0 / 3.0 + 1e-12
    dg = jax.grad(lambda x: isso._clamp01(x, w))
    for x, want in ((0.0, 0.0), (w, 1.0), (1.0 - w, 1.0), (1.0, 0.0)):
        for e in (-1e-9, 1e-9):          # slope from both sides of each join
            np.testing.assert_allclose(float(dg(x + e)), want, atol=1e-6)


@pytest.mark.parametrize("w", [0.5, 2.0])
def test_clamp01_endpoints_at_wide_bands(w):
    """Endpoints stay exact and the clamp bounded at any accepted width (vote GG2)."""
    f = jnp.linspace(-2.0, 3.0, 5001)
    c = np.asarray(isso._clamp01(f, w))
    fn = np.asarray(f)
    assert c.min() >= 0.0 and c.max() <= 1.0
    assert np.all(c[fn <= 0.0] == 0.0) and np.all(c[fn >= 1.0] == 1.0)


@pytest.mark.parametrize("w", [1e-18, 0.01, 1.0, 10.0])
def test_tendency_cap_exact_zero_bounded(w):
    """Soft top-level cap (votes HH1, HH2): exact inside its band (0 maps to 0), exactly +-C
    from +-C on with slope 0 there (also when the band is below one ulp of C), bounded at any
    accepted width; check_grads inside the upper band and a derivative there that differs
    from the hard cap's."""
    c = isso._TEND_CAP
    x = jnp.linspace(-3.0 * c, 3.0 * c, 6001)
    y = np.asarray(isso._cap(x, c, w))
    xn, we = np.asarray(x), min(w, 1.0)
    assert np.abs(y).max() <= c and float(isso._cap(0.0, c, w)) == 0.0
    inner = np.abs(xn) < c * (1.0 - we)
    assert np.array_equal(y[inner], xn[inner])
    assert np.all(y[xn >= c] == c) and np.all(y[xn <= -c] == -c)
    dcap = jax.grad(lambda v: isso._cap(v, c, w))
    assert all(float(dcap(jnp.asarray(s * c))) == 0.0 for s in (1.0, -1.0, 3.0, -3.0))
    if w < 1e-6:                                    # band below one ulp of C: no interior
        return
    # closed form written here, independent of the helper (vote JJ1): one-sided t (2 - t) band
    for sgn in (1.0, -1.0):
        b = (sgn * xn >= c * (1.0 - we)) & (sgn * xn < c)
        zb = c - sgn * xn[b]
        tb = zb / (we * c)
        np.testing.assert_allclose(y[b], sgn * (c - zb * tb * (2.0 - tb)), rtol=1e-12, atol=0.0)
    xb = jnp.asarray(c * (1.0 - 0.5 * we))
    check_grads(lambda v: isso._cap(v, c, w), (xb,), order=1, modes=["rev"], eps=1e-9 * c)
    assert float(dcap(xb)) != 1.0                   # hard slope is 1


@pytest.mark.parametrize("case,w", [("l90_strong", 0.9), ("l90_strong", 10.0),
                                    ("l90_bands", 0.01)])
def test_tendency_cap_dispatch_on_strong_column(case, w):
    """The production path uses the soft cap (votes HH3, KK2; l90_bands' cap_band column
    reaches the default-width band): only that width set, the top three levels equal
    _cap(hard) (the cap is the last operation there: |hard| < C is the raw tendency,
    hard = +-C means |raw| >= C, where _cap saturates too), lower levels are bitwise the
    hard ones, and the band is hit."""
    z, m, c = CASES[case]
    hard = cp.run(z, m, c, cp.HARD)
    soft = cp.run(z, m, c, dict(cp.HARD, tendency_cap_rel_width=w))
    n, cap, we = isso._N_CAPPED, isso._TEND_CAP, min(w, 1.0)
    hit = False
    for k in ("dudt", "dvdt"):
        assert np.isfinite(hard[k]).all() and np.isfinite(soft[k]).all(), k   # vote JJ2
        want = np.asarray(jax.jit(lambda h: isso._cap(h, cap, w))(hard[k][:, :n]))
        np.testing.assert_allclose(soft[k][:, :n], want, rtol=1e-12, atol=0.0, err_msg=k)
        assert cp.same(soft[k][:, n:], hard[k][:, n:]), k      # vote II3
        a = np.abs(hard[k][:, :n])
        inb = (a > cap * (1.0 - we)) & (a < cap)
        hit |= bool(np.any(soft[k][:, :n][inb] != hard[k][:, :n][inb]))
    assert hit, "no top-level entry inside the band changed"


def test_tendency_cap_gradient_on_strong_column():
    """check_grads through the soft cap at width 0.9 (votes HH3, HH4; other widths at their
    defaults, as in test_gradients_at_the_default) on an l90_strong column whose top-level
    tendency, at those widths with only the cap hard (vote II1), lies inside the band
    (C/10, C) (unsaturated top-level values there reach 0.39 C), and a gradient that
    differs from the one with only the cap hard (both finite, vote II2)."""
    z, m, c = CASES["l90_strong"]
    hard = cp.run(z, m, c, dict(cp.WIDTHS, tendency_cap_rel_width=0.0))
    n, cap = isso._N_CAPPED, isso._TEND_CAP
    top = np.abs(np.concatenate([hard["dudt"][:, :n], hard["dvdt"][:, :n]], axis=1))
    band = np.where(((top > 0.1 * cap) & (top < cap)).any(axis=1))[0]
    assert band.size, "no l90_strong column has a top-level tendency in (C/10, C)"
    i = int(band[0])
    f, x = _loss("l90_strong", i, dict(cp.WIDTHS, tendency_cap_rel_width=0.9))
    check_grads(f, x, order=1, modes=["rev"], eps=1e-6)
    fh, _ = _loss("l90_strong", i, dict(cp.WIDTHS, tendency_cap_rel_width=0.0))
    gs, gh = (jax.grad(h, argnums=(0, 1, 2, 3))(*x) for h in (f, fh))
    assert all(np.isfinite(np.asarray(a)).all() for a in gs + gh)
    assert any(np.any(np.asarray(a) != np.asarray(b)) for a, b in zip(gs, gh))


def test_stdh_derivative_through_zeff_switch():
    """zeff = pp(3 stdh - zblock) (vote V2): derivative w.r.t. stdh alone, (u, v, T) held
    fixed, checked against finite differences and changed by the positive-part width alone."""
    name, i = _largest_gap("positive_part_rel_width")
    f, x = _loss(name, i, cp.WIDTHS)
    fh, _ = _loss(name, i, dict(cp.WIDTHS, positive_part_rel_width=0.0))
    fs = lambda s: f(*x[:3], s)                  # noqa: E731
    check_grads(fs, (x[3],), order=1, modes=["rev"], eps=1e-6)
    gd = np.asarray(jax.grad(fs)(x[3]))
    gh = np.asarray(jax.grad(lambda s: fh(*x[:3], s))(x[3]))
    assert np.isfinite(gd).all() and np.isfinite(gh).all() and np.any(gd != gh)


@pytest.mark.parametrize("mix", ["lat_mask_f64", "g_f64", "gkwake_f64", "g_f32_cols_f64",
                                 "gkwake_f32_cols_f64"])
def test_float32_state_with_float64_lat_mask(mix):
    """Mixed input dtypes run in one promoted working dtype (votes V1, T1, U1, X1, Y1): float32
    state with the module's float64 latitude-mask helper; all-float32 columns with a float64 g
    or a float64 JAX tunable whose value rounds in float32; float64 columns with a float32 JAX
    g.  Each equals, bitwise, the run with every input and typed scalar promoted to float64
    beforehand (so no float32 arithmetic followed by an output upcast can pass)."""
    z, m, c = CASES["l90_default"]
    col = {k: jnp.asarray(z[f"in_{k}"], jnp.float32) for k in (
        "p_full", "p_half", "geo_full", "T", "u", "v", "geo_sfc", "std", "gamma", "theta",
        "sigma", "sfcfric_fac")}
    lm = isso.icon_sso_lat_mask(np.radians(np.linspace(-80.0, 80.0, col["T"].shape[0])))
    kw, prm = {}, dict(m["params"])
    if mix == "g_f64":
        lm, kw = jnp.asarray(lm, jnp.float32), {"g": np.float64(c["g"])}
    elif mix == "gkwake_f64":
        lm = jnp.asarray(lm, jnp.float32)
        prm["gkwake"] = jnp.asarray(prm["gkwake"] + 2.0 ** -30, jnp.float64)  # not a float32
    elif mix == "g_f32_cols_f64":
        col = {k: jnp.asarray(x, jnp.float64) for k, x in col.items()}
        kw = {"g": jnp.asarray(c["g"], jnp.float32)}
    elif mix == "gkwake_f32_cols_f64":       # float32(1.3) * dt rounds in float32 (vote Z1)
        col = {k: jnp.asarray(x, jnp.float64) for k, x in col.items()}
        prm["gkwake"] = jnp.asarray(1.3, jnp.float32)

    def drag(cl, lmask, prms, kws):
        return isso.icon_sso_drag(
            cl["p_full"], cl["p_half"], cl["geo_full"], cl["T"], cl["u"], cl["v"],
            SSOFields(cl["std"], cl["gamma"], cl["theta"], cl["sigma"]), geo_sfc=cl["geo_sfc"],
            lat_mask=lmask, sfcfric_fac=cl["sfcfric_fac"], dt=m["dt"],
            cfg=isso.IconSSOConfig(**prms, **cp.WIDTHS), **kws)

    def up(x):
        return x if type(x) in (int, float) else jnp.asarray(x, jnp.float64)
    o = drag(col, lm, prm, kw)
    ref = drag({k: up(x) for k, x in col.items()}, up(lm), {k: up(x) for k, x in prm.items()},
               {k: up(x) for k, x in kw.items()})
    assert all(np.isfinite(np.asarray(a)).all() for a in (o.dudt, o.dvdt, o.taux_sfc, o.tauy_sfc))
    assert all(a.dtype == jnp.float64 for a in (o.dudt, o.dvdt, o.taux_sfc, o.tauy_sfc))  # X1
    assert all(cp.same(np.asarray(a), np.asarray(b)) for a, b in zip(o, ref))   # W1, Y1
