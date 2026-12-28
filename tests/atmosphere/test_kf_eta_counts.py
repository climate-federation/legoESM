"""RULE 5 tests of the KF-Eta closure's whole-number counts (issue #2280).

E12s/C-NICs (TIMEC and its rounding to time steps), E16s/C-NSTEPs (subsidence
time step and its rounding to substeps) and C-KLCL2s (the base level of the
closure's re-ascent) average the complete solutions of the two neighbouring
counts.  Hard limit = the oracle (test_kain_fritsch_oracle.py runs ``KF_HARD``);
per-case gaps at the default: ``oracle_fixtures/kf_eta_rule5_gaps.json``.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.convection import _kf_eta as kfe
from legoesm.atmosphere.physics.convection.kain_fritsch import kain_fritsch_convection
from legoesm.atmosphere.physics.convection.kain_fritsch_wrf import _KF_REF_DX_M

from legoesm import constants
from tests.atmosphere.test_kain_fritsch_oracle import _FIX, _OUT, _WRF_DEFAULT, _consts
from tests.atmosphere.test_kf_eta_rule5_local import _DEFAULT, _sweep_column

_COUNTS = ("timec_clip_width_s", "timec_count_width", "substep_count_width",
           "substep_limit_width", "closure_lcl_width")
_HARD_COUNTS = _DEFAULT._replace(**{f: 0.0 for f in _COUNTS})
_FX = dict(np.load(_FIX))
_DT, _DX = 300.0, 25.0e3


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    yield
    jax.clear_caches()


# --- helpers: the oracle outside the bands, C2 inside -------------------------

@pytest.mark.parametrize("w", [0.1, 0.5])
def test_adjacent_counts_are_nint_outside_the_band_and_at_ties(w):
    n = np.arange(1.0, 40.0)
    for x in (n, n + 0.5 - 1.001 * w, n + 0.5, n + 0.75, n + 0.999):
        lo, hi, wt = kfe._adjacent_counts(jnp.asarray(x), w)
        assert np.all((np.asarray(wt) == 0.0) | (np.asarray(wt) == 1.0))
        np.testing.assert_array_equal(jnp.where(wt >= 1.0, hi, lo), kfe._nint(jnp.asarray(x)))
    # below one half the oracle's count is 0: kept (its division then fails loud)
    lo, _, wt = kfe._adjacent_counts(jnp.asarray([0.5 - 1.001 * w - 1e-9, 0.5, 0.7]), w)
    np.testing.assert_array_equal(lo, [0.0, 1.0, 1.0])
    np.testing.assert_array_equal(wt[1:], 0.0)
    assert w == 0.5 or float(wt[0]) == 0.0


def test_adjacent_count_average_is_continuous_and_twice_differentiable():
    w = _DEFAULT.timec_count_width

    def f(x):  # the average of n^2, whose hard form jumps by 2n + 1
        lo, hi, wt = kfe._adjacent_counts(x, w)
        return kfe._blend(wt, lo ** 2, hi ** 2)

    for x in (6.5 - 0.3 * w, 6.5 - 0.7 * w):
        check_grads(f, (x,), order=2, modes=("fwd", "rev"), eps=1e-4, rtol=1e-4)
        assert float(jax.grad(f)(x)) > 0.0
    for e in (6.5 - w, 6.5, 7.0):
        assert abs(float(f(e + 1e-9) - f(e - 1e-9))) < 1e-6
        assert abs(float(jax.grad(f)(e + 1e-9) - jax.grad(f)(e - 1e-9))) < 1e-3


def test_blend_ignores_a_member_of_zero_weight():
    bad = jnp.asarray(jnp.nan)
    for wt, lo, hi in ((0.0, 2.0, bad), (1.0, bad, 2.0)):
        assert float(kfe._blend(jnp.asarray(wt), lo, hi)) == 2.0
        g = jax.grad(lambda v: kfe._blend(jnp.asarray(wt), v if wt == 0.0 else bad,
                                          bad if wt == 0.0 else v))(2.0)
        assert float(g) == 1.0


def test_timec_clip_is_the_oracle_outside_its_bands_and_smooth_inside():
    w, lo, hi = _DEFAULT.timec_clip_width_s, 1800.0, 3600.0

    def f(v):
        return kfe._timec_clip(v, _DX, lo, hi, w)

    t = jnp.asarray([lo - 500.0, lo, lo + w, 2500.0, hi - w, hi, hi + 10.0, 5e5])
    np.testing.assert_allclose(f(_DX / t), jnp.clip(t, lo, hi), rtol=1e-14)
    assert float(f(jnp.asarray(0.0))) == hi and float(jax.grad(f)(0.0)) == 0.0
    s = f(_DX / jnp.linspace(1000.0, 5000.0, 2001))
    assert float(s.min()) >= lo and float(s.max()) <= hi
    for t in (lo + 0.4 * w, hi - 0.4 * w):
        check_grads(f, (_DX / t,), order=1, modes=("fwd", "rev"), eps=1e-5)
        assert abs(float(jax.grad(f)(_DX / t))) > 0.0


def test_substep_limit_fold_is_never_above_the_oracle_and_exact_off_ties():
    w, timec, dp = _DEFAULT.substep_limit_width, 2400.0, 5.0e3
    rng = np.random.default_rng(1)
    dtt = jnp.asarray(timec * rng.uniform(0.05, 1.0, 4000))
    # half of the faces tie with the running minimum
    omg = jnp.asarray(np.where(rng.uniform(size=4000) < 0.5, kfe._FRDP * dp / np.asarray(dtt)
                               * np.exp(rng.uniform(-w, w, 4000)), 10.0 ** rng.uniform(-6, 1, 4000)))
    hard = kfe._substep_limit(dtt, omg, dp, dp, timec, True, None)
    soft = kfe._substep_limit(dtt, omg, dp, dp, timec, True, None, w)
    assert np.all(np.asarray(soft) <= np.asarray(hard) * (1 + 1e-14))
    assert np.all(np.asarray(soft) >= np.asarray(hard) * np.exp(-w / 8.0) * (1 - 1e-14))
    r = np.abs(np.log(kfe._FRDP * dp / np.asarray(omg)) - np.log(np.asarray(dtt)))
    np.testing.assert_allclose(np.asarray(soft)[r > w], np.asarray(hard)[r > w], rtol=1e-13)
    assert np.any(np.asarray(soft)[r < 0.3 * w] < np.asarray(hard)[r < 0.3 * w])

    def f(d):
        return kfe._substep_limit(d, kfe._FRDP * dp / 1000.0, dp, dp, timec, True, None, w)

    check_grads(f, (1000.0 * (1.0 + 0.2 * w),), order=1, modes=("fwd", "rev"), eps=1e-3)
    assert 0.0 < float(jax.grad(f)(1000.0 * (1.0 + 0.2 * w))) < 1.0


# --- whole columns -----------------------------------------------------------

def _wind_column(x, smoothing, dtype=jnp.float64):
    """Audit column 0 in a uniform wind that makes DX / VCONV = x time steps."""
    T = jnp.asarray(_FX["T"][:1, ::-1], dtype)
    prof = [jnp.asarray(np.asarray(_FX[k])[:1, ::-1], dtype) for k in ("T", "q", "p_full")]
    return kfe.kf_eta_para(
        jnp.full_like(T, 1.0) * _DX / (_DT * x), jnp.zeros_like(T), *prof,
        jnp.asarray(_FX["dz_bu"][:1], dtype), jnp.full_like(T, 0.05),
        jnp.asarray(_FX["rhoe_L_bu"][:1], dtype), dt=_DT, dx=_DX, constants=_consts(_FX, "L"),
        trigger=3, warm_rain=True, cudt=5.0, smoothing=smoothing)


def _water(o, mass):
    s = sum(np.asarray(o[k]) for k in _OUT[1:])
    return (np.abs(np.sum(mass * s, axis=1) + np.asarray(o["pratec"])),
            np.sum(mass * np.abs(np.asarray(o["dqdt"])), axis=1))


def test_timec_count_crossing_is_smooth_conserving_and_between_the_two_counts():
    """At 7.46 time steps the smooth closure averages the 7- and 8-step ones; the
    oracle jumps at 7.5."""
    w = _DEFAULT.timec_count_width
    only = _HARD_COUNTS._replace(timec_count_width=w)
    x = 7.5 - 0.4 * w
    run = jax.jit(lambda x: _wind_column(x, only))
    hard = jax.jit(lambda x: _wind_column(x, _HARD_COUNTS))
    mid, n7, n8 = run(x), hard(7.5 - 1e-6), hard(7.5 + 1e-6)
    assert int(n7["ishall"][0]) == 0 and float(n8["timec"][0]) - float(n7["timec"][0]) == _DT
    jump = np.asarray(n8["dtdt"] - n7["dtdt"])
    assert np.abs(jump).max() > 1e-6                       # the oracle's jump [K/s]
    wt = float(kfe._adjacent_counts(jnp.asarray(x), w)[2])
    assert 0.1 < wt < 0.9
    for k in ("dtdt", "dqdt", "dqcdt", "pratec", "umf"):
        lo, hi = np.asarray(n7[k]), np.asarray(n8[k])
        np.testing.assert_allclose(mid[k], lo + wt * (hi - lo), rtol=0.0,
                                   atol=1e-5 * np.abs(hi - lo).max() + 1e-12 * np.abs(hi).max())
    # across the tie the smooth column moves with the wind only
    d = np.abs(np.asarray(run(7.5 + 1e-6)["dtdt"] - run(7.5 - 1e-6)["dtdt"])).max()
    assert d < 1e-3 * np.abs(jump).max()
    mass = np.asarray(_FX["dz_bu"][:1] * _FX["rhoe_L_bu"][:1])
    res, scale = _water(mid, mass)
    assert np.all(res <= 1e-13 * scale)
    # the rain profile the wrapper builds still sums to PRATEC
    np.testing.assert_allclose(np.asarray(mid["rain_prod"]).sum() / _DX ** 2, mid["pratec"][0],
                               rtol=1e-12)


def _same_profile(a, b, name):
    """Equal to 1e-12 of the profile's largest value, zero on the same levels.
    Two compiled programs round differently, and a tendency is a difference of
    ~300 K temperatures over TIMEC: 1e-16 K/s of rounding is 1e-10 of a level
    that hardly changes."""
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_array_equal(a == 0.0, b == 0.0, err_msg=name)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12 * np.max(np.abs(b)), err_msg=name)


def test_timec_blend_alone_is_the_old_result_outside_its_band():
    """One variable: with only the TIMEC count width on, a column outside the
    band (weight 0 below 7.4, 1 from 7.5 on) is the whole-number result in
    heating, rain and every water tendency."""
    only = _HARD_COUNTS._replace(timec_count_width=_DEFAULT.timec_count_width)
    soft = jax.jit(lambda x: _wind_column(x, only))
    hard = jax.jit(lambda x: _wind_column(x, _HARD_COUNTS))
    for x in (7.35, 7.39, 7.5 + 1e-6, 7.6):
        a, b = soft(x), hard(x)
        assert bool(b["fired"][0]) and float(b["pratec"][0]) > 0.0
        for k in _OUT + ("pratec", "rain_prod", "umf", "ainc"):
            _same_profile(a[k], b[k], f"{k} {x}")
    mid, b = soft(7.45), hard(7.45)  # and inside the band it is not
    assert abs(float(mid["pratec"][0]) / float(b["pratec"][0]) - 1.0) > 1e-3


def test_substep_blend_alone_moves_a_column_only_through_an_iteration_in_its_band():
    """One variable.  The substep count is taken anew in every closure iteration:
    audit column 0 runs through TIMEC/DTT + 1 = 2.00, 2.23, 2.45, 2.55.  A width of
    0.01 holds none of them and gives the whole-number result; the default 0.1
    holds the third and ends 1.3 % lower in rain."""
    soft = jax.jit(lambda x, w=0.01: _wind_column(
        x, _HARD_COUNTS._replace(substep_count_width=w)), static_argnums=1)
    b = _wind_column(7.35, _HARD_COUNTS)
    a = soft(7.35, 0.01)
    for k in _OUT + ("pratec", "rain_prod", "umf", "ainc"):
        _same_profile(a[k], b[k], k)
    ratio = float(soft(7.35, _DEFAULT.substep_count_width)["pratec"][0] / b["pratec"][0])
    np.testing.assert_allclose(ratio, 0.98655, atol=1e-4)


@pytest.mark.parametrize("x", [7.42, 7.45, 7.48])
def test_wrapper_closes_energy_and_water_inside_the_timec_band(x):
    T = jnp.asarray(_FX["T"][:1])
    out, _ = kain_fritsch_convection(
        T=T, q_v=jnp.asarray(_FX["q"][:1]), p_full=jnp.asarray(_FX["p_full"][:1]),
        p_half=jnp.asarray(_FX["p_half"][:1]), u=jnp.full_like(T, _KF_REF_DX_M / (_DT * x)),
        v=jnp.zeros_like(T), w_grid=jnp.full_like(T, 0.05), dt=_DT,
        conv_prog_profile=jnp.zeros_like(T), config=_WRF_DEFAULT)
    m = np.diff(_FX["p_half"][:1], axis=1) / constants.g
    heat, lat = m * constants.c_pd * out.dT_dt, m * constants.L_v * out.dq_v_dt
    water = [m * np.asarray(w) for w in (out.dq_v_dt, out.dq_c_conv_dt, out.dq_r_conv_dt)]
    eps = 64 * np.finfo(np.float64).eps
    assert abs(float(out.energy_correction[0])) > 1.0
    assert abs(np.sum(heat + lat)) <= eps * np.sum(np.abs(heat) + np.abs(lat))
    assert abs(sum(w.sum() for w in water)) <= eps * sum(np.abs(w).sum() for w in water)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-5), (jnp.float32, 0.2)])
def test_timec_count_gradient_in_the_band(dtype, rtol):
    x = 7.5 - 0.4 * _DEFAULT.timec_count_width

    def f(x, dtype=dtype):
        return jnp.sum(_wind_column(x, _DEFAULT, dtype)["dtdt"]) * 1e4

    g = float(jax.grad(f)(jnp.asarray(x, dtype)))
    h = 1e-4
    r = jax.jit(lambda x: f(x, jnp.float64))
    fd = float(8 * (r(x + h) - r(x - h)) - (r(x + 2 * h) - r(x - 2 * h))) / (12 * h)
    assert abs(fd) > 1e-3
    np.testing.assert_allclose(g, fd, rtol=rtol)


@pytest.mark.parametrize("diag,width", [("nstep", "substep_count_width"),
                                        ("klcl_adj", "closure_lcl_width")])
def test_count_crossing_is_smooth_and_conserving(diag, width):
    """Bisect a temperature shift of a sweep column to the point where the
    oracle's whole number changes: its heating jumps there, the smooth column's
    does not (value and slope), and water closes on both sides."""
    only = _HARD_COUNTS._replace(**{width: getattr(_DEFAULT, width)})
    grid = np.linspace(-1.5, 1.5, 61)
    for i in (90, 6, 8, 13, 20, 27, 34, 41):
        if str(_FX["sweep_combos"][_FX["sweep_combo"][i]][2]) != "1":
            continue
        T0 = _sweep_column(_FX, i)[1]
        hard = jax.jit(lambda s: _sweep_column(_FX, i, T0 + s, _HARD_COUNTS)[0])
        soft = jax.jit(lambda s: _sweep_column(_FX, i, T0 + s, only)[0])
        same = [np.array([int(o[k][0]) for k in ("fired", "ishall", "ltop", "lcl", "lc", "kpbl")]
                         + [int(o[diag][0])]) for o in map(hard, grid)]
        # only the number under test changes, in a deep column
        ks = [k for k in range(60) if same[k][0] and same[k][1] == 0
              and np.array_equal(same[k][:-1], same[k + 1][:-1]) and same[k][-1] != same[k + 1][-1]]
        for k in ks:
            lo, hi = grid[k], grid[k + 1]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if int(hard(mid)[diag][0]) == same[k][-1] else (lo, mid)
            jump = np.abs(np.asarray(hard(hi)["dtdt"] - hard(lo)["dtdt"])).max()
            if jump > 1e-9:
                break
        else:
            jax.clear_caches()
            continue
        break
    else:
        pytest.fail(f"no column where {diag} jumps")
    move = np.abs(np.asarray(soft(hi)["dtdt"] - soft(lo)["dtdt"])).max()
    print("CROSSING", diag, "column", i, "shift", lo, "jump", jump, "smooth", move)
    assert move < 1e-3 * jump
    # one-sided slopes agree across the crossing
    h, c = 1e-5, 0.5 * (lo + hi)
    up, dn = (np.asarray(soft(c + 2 * e)["dtdt"] - soft(c + e)["dtdt"]) / e for e in (h, -h))
    assert np.abs(up - dn).max() <= 0.05 * max(np.abs(up).max(), np.abs(dn).max(), 1e-9)
    mass = np.asarray(_FX["sweep_dz"][i] * _FX["sweep_rhoe"][i])[None]
    for s in (c - 1e-3, c, c + 1e-3):
        res, scale = _water(soft(s), mass)
        assert np.all(res <= 1e-13 * scale)


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_timec_members_where_only_one_fires(upper, dtype):
    """A member that does not fire contributes zeros: the averaged rain profile
    still sums to the averaged PRATEC, the wrapper's LCL is the firing member's,
    and a vanishing share keeps finite gradients in fp32."""
    prod = jnp.asarray([1.0, 3.0], dtype)

    def avg(wt, p):
        on = dict(fired=jnp.asarray(True), rain_prod=prod * p, pratec=4.0 * p, lcl=jnp.asarray(5))
        members = {k: jnp.stack([jnp.zeros_like(v), v] if upper else [v, jnp.zeros_like(v)])
                   for k, v in on.items()}
        return kfe._blend_timec_members(wt, members)

    p = jnp.asarray(2.0, dtype)
    for share in (1e-12, 0.25, 0.75):
        wt = jnp.asarray(share if upper else 1.0 - share, dtype)
        o = avg(wt, p)
        live = float(wt) if upper else 1.0 - float(wt)
        ulp = 8.0 * 4 * np.finfo(dtype).eps  # of the firing member's 8.0
        np.testing.assert_allclose(jnp.sum(o["rain_prod"]), o["pratec"], rtol=0.0, atol=ulp)
        np.testing.assert_allclose(o["pratec"], 8.0 * live, rtol=0.0, atol=ulp)
        if live > 0.0:
            assert bool(o["fired"]) and int(o["lcl"]) == 5
        g = jax.grad(lambda w, p: jnp.sum(avg(w, p)["rain_prod"]), argnums=(0, 1))(wt, p)
        assert all(np.isfinite(float(x)) for x in g)


def test_base_donor_borrow_conserves_when_the_base_is_the_layer_below(monkeypatch):
    """C-KLCL2s: just above the cloud base the layer below and the base donor are
    one layer, which must give everything once.  Negative vapour is planted there,
    and half of the cloud tops are put there: only a top borrows from the base."""
    w = _DEFAULT._replace(closure_lcl_width=1.0)
    top_weights, upstream_step = kfe._top_weights, kfe._upstream_step

    def low_tops(E1, E2, s_ex, CW, kk, K, LCL, KX, KPBL, let_fixed=None):
        W = top_weights(E1, E2, s_ex, CW, kk, K, LCL, KX, KPBL, let_fixed)
        low = kk == jnp.maximum(LCL, KPBL) + 1
        return 0.5 * W + 0.5 * jnp.sum(W) * (low[:, None] & low[None, :])

    monkeypatch.setattr(kfe, "_top_weights", low_tops)
    o = _wind_column(7.3, w)
    nk = int(jnp.maximum(o["lcl"][0], o["kpbl"][0])) + 1

    def planted(X, OMG, FXM, inc, LTOP, kk, src, dtime, EMSD, uw=None):
        out = upstream_step(X, OMG, FXM, inc, LTOP, kk, src, dtime, EMSD, uw)
        # move all vapour of level nk, and 1e-5 more, up one level: mass-neutral
        is_q = (jnp.max(jnp.abs(X)) < 0.1) & (jnp.max(X) > 1e-3)
        d = jnp.where(is_q, out[nk] + 1e-5, 0.0)
        return out.at[nk].add(-d).at[nk + 1].add(d * EMSD[nk + 1] / EMSD[nk])

    monkeypatch.setattr(kfe, "_upstream_step", planted)
    o = _wind_column(7.3, w)
    assert bool(o["fired"][0])
    assert int(o["klcl_adj"][0]) in (nk - 1, nk)                # one of the two bases is nk - 1
    left = _FX["q"][0, ::-1][nk - 1] + float(o["dqdt"][0, nk - 1] * o["timec"][0])
    assert abs(left) < 1e-6                                     # the borrow left its floor there
    res, scale = _water(o, np.asarray(_FX["dz_bu"][:1] * _FX["rhoe_L_bu"][:1]))
    print("water residual / exchange", res / scale)
    assert np.all(res <= 1e-12 * scale)


@pytest.mark.parametrize("share", [0.0, 0.3, 0.8])
def test_water_and_gradient_at_forced_partial_weights(monkeypatch, share):
    """Every count at a partial weight: water closes to round-off and the
    gradient stays finite (warm-rain column)."""
    orig = kfe._adjacent_counts

    def forced(x, w):
        lo, hi, _ = orig(x, w)
        return lo, hi, jnp.full_like(lo, share)

    monkeypatch.setattr(kfe, "_adjacent_counts", forced)
    o = _wind_column(7.3, _DEFAULT)
    assert bool(o["fired"][0])
    mass = np.asarray(_FX["dz_bu"][:1] * _FX["rhoe_L_bu"][:1])
    res, scale = _water(o, mass)
    assert np.all(res <= 1e-13 * scale)
    g = jax.grad(lambda x: jnp.sum(_wind_column(x, _DEFAULT)["dtdt"]) * 1e4)(7.3)
    assert np.isfinite(float(g))


def test_reascent_base_weight_moves_the_closure_and_reaches_the_oracle():
    """C-KLCL2s: with the whole layer as band the lower base keeps a share and
    the closure moves; at width -> 0 the hard closure is recovered."""
    cols = [i for i in range(0, len(_FX["sweep_combo"]), 7)][:12]
    moved = 0
    for i in cols:
        hard = _sweep_column(_FX, i, smoothing=_HARD_COUNTS)[0]
        tiny = _sweep_column(_FX, i, smoothing=_HARD_COUNTS._replace(closure_lcl_width=1e-9))[0]
        wide = _sweep_column(_FX, i, smoothing=_HARD_COUNTS._replace(closure_lcl_width=1.0))[0]
        for k in ("dtdt", "dqdt", "pratec"):
            np.testing.assert_allclose(tiny[k], hard[k], rtol=1e-12, atol=1e-18)
        moved += float(np.abs(np.asarray(wide["dtdt"] - hard["dtdt"])).max()) > 1e-12
        jax.clear_caches()
    assert moved > 0


def test_counts_converge_to_the_hard_counts_as_the_widths_shrink():
    tiny = _DEFAULT._replace(**{f: 1e-9 * getattr(_DEFAULT, f) for f in _COUNTS})
    fired = 0
    for i in range(3, len(_FX["sweep_combo"]), 13):
        a, b = _sweep_column(_FX, i, smoothing=tiny)[0], _sweep_column(_FX, i, smoothing=_HARD_COUNTS)[0]
        for k in ("dtdt", "dqdt", "pratec", "umf", "nstep", "timec"):
            x, y = np.asarray(a[k], float), np.asarray(b[k], float)
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12 * (np.abs(y).max() + 1e-30))
        fired += int(b["fired"][0])
        jax.clear_caches()
    assert fired > 0


@pytest.mark.parametrize("name,bad", [("timec_count_width", 0.6), ("substep_count_width", 0.6),
                                      ("timec_clip_width_s", 901.0), ("substep_limit_width", 1.1),
                                      ("closure_lcl_width", 1.1)])
def test_count_widths_are_validated(name, bad):
    with pytest.raises(ValueError, match=name):
        kfe.validate_kf_smoothing(_DEFAULT._replace(**{name: bad}))
