"""RULE 5 tests of ICON's hail growth model HAILCAST (physics/microphysics/icon_hailcast.py): the smooth default.

* HARD LIMIT: ``ICON_HAILCAST_HARD_LIMIT`` = the compiled ICON, bitwise (test_icon_hailcast_oracle.py).
* GAP: per column and embryo of the banked driver cases, per element of the banked growth routines, and per switch on a synthetic window
  that holds its band (port/smooth_gaps.py), stored in ``icon_hailcast_smooth_gaps.json``.
* PER SWITCH: ICON's form jumps or has a corner on the window, the default is C1, and its derivative passes ``check_grads``.
* WHOLE FLIGHT: derivatives against finite differences, forward against reverse, single precision; mass budget.
The tolerances are vote D of the scheme's RULES.md."""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.microphysics import icon_hailcast as hc

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_hailcast"
BANK = PV / "banked" / "fixtures"
_spec = importlib.util.spec_from_file_location("nwp_hailcast_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_hailcast_smooth_gaps.json").read_text())
DEFAULT, HARD = sg.DEFAULT, sg.HARD
WIDTHS = tuple(hc.ICON_HAILCAST_HARD_LIMIT)
DRIVER = ("storm", "regime", "levels65")


@pytest.fixture(autouse=True)
def short_loop(monkeypatch):
    monkeypatch.setattr(hc, "_N_STEPS", sg.N_STEPS)


def arguments(case):
    return sg.cp.arguments(sg.bank(BANK, case))


# ------------------------------------------------------------------ configuration and recorded gaps
def test_defaults_and_hard_limit():
    assert DEFAULT == (900.0, 1.0, 1.0, 1.0e-9, 0.1, 0.01, 0.01, 0.01)
    assert hc.ICON_HAILCAST_HARD_LIMIT == dict.fromkeys(DEFAULT._fields[1:], 0.0)


@pytest.mark.parametrize("field", WIDTHS)
def test_illegal_widths_are_refused(field):
    a = arguments("levels65")
    for bad in (-0.01, float("nan"), float("inf"), True, "0.01"):
        with pytest.raises(ValueError, match=field):
            hc.icon_hailcast(**a, config=DEFAULT._replace(**{field: bad}))


def test_widest_clip_leaves_a_frozen_stone_frozen():
    """Up to 1 the clip of the water fraction at 1 does not reach a fraction of 0; wider ones, which would make water of ice, are refused"""
    def left(width):
        return hc._fraction(hc._switches(DEFAULT._replace(positive_part_rel_width=width)), jnp.zeros(1), jnp.full(1, 1.0e-3))
    assert left(1.0)[0] == 0.0
    x = jnp.linspace(0.0, 1.0, 10001)                     # what the clip melts without heat: nothing below 1 - w, at most 4/27 w above
    gain = np.asarray(hc._fraction(hc._switches(DEFAULT), x, jnp.full(x.shape, 1.0e-3)) - x)[x >= 1.0e-3]
    assert (np.abs(gain[: -101]) == 0.0).all() and gain.min() >= -4.0e-16
    np.testing.assert_allclose(gain.max(), 4.0 / 27.0 * 0.01, rtol=1.0e-3)
    with pytest.raises(ValueError, match="positive_part_rel_width must be <= 1"):
        left(1.01)


def test_gap_to_icon_is_the_recorded_one(icon_gaps):
    measured = icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)
    assert measured.keys() == GAPS.keys() == {*DRIVER, *sg.cp.OR.KERNELS, "switches", "values_where_icon_has_nan"} and GAPS["switches"].keys() == (sg.SWITCHES | sg.PARTIAL).keys()
    for case, gaps in measured.items():
        icon_gaps.check(gaps, GAPS[case])


def test_every_width_has_a_gap_of_its_own():
    """Each width alone moves the default away from ICON in the bank or on a window"""
    a, table = arguments("regime"), [n for n in sg.SWITCHES if n in ("cloud_base", "rime_density_900")]
    for k in WIDTHS:
        one = HARD._replace(**{k: getattr(DEFAULT, k)})
        gap = np.abs(np.asarray(hc.icon_hailcast(**a, config=one)) - np.asarray(hc.icon_hailcast(**a, config=HARD))).max()
        assert max(gap, *(np.abs(sg.values(n, one) - sg.values(n, HARD)).max() for n in table)) > 1.0e-3, k


# ------------------------------------------------------------------ one switch at a time
def profile(f, lo, hi, config, n):
    """Values and slopes on the window, both in units of the window"""
    x = jnp.linspace(lo, hi, n)
    v, d = jax.jit(lambda x: jax.jvp(lambda x: f(x, config), (x,), (jnp.full_like(x, hi - lo),)))(x)
    return np.asarray(v), np.asarray(d)


def steps(f, lo, hi, config, n):
    """Largest step of value and slope between neighbouring points, for ``n`` and for ``4 n`` points: a jump does not shrink"""
    return np.array([[np.abs(np.diff(x)).max() for x in profile(f, lo, hi, config, m + 1)] for m in (n, 4 * n)])


@pytest.mark.parametrize("name", [n for n in sg.SWITCHES if n not in sg.FLIGHTS])
def test_window_holds_the_whole_band(name):
    gap = np.abs(sg.values(name, DEFAULT) - sg.values(name, HARD))
    assert max(gap[0], gap[-1]) <= 1.0e-9 * gap.max()


@pytest.mark.parametrize("name, lo, hi", [(n, *((1999.0, 2001.0) if n == "cap_2000_s" else w[1:])) for n, w in sg.SWITCHES.items()])
def test_switch_is_c1_at_the_default_and_not_in_icon(name, lo, hi):
    """Four times the points: a jump of value or slope stays (ratio 1); without one, a function made of smooth pieces, as here, takes steps about a quarter
    as large (0.4 allowed).  The band of the 2000 s cap is 40 s wide, and in it the flight passes bands of other switches only 0.01 s wide, too steep
    for this many points: its middle is seen here"""
    f = sg.SWITCHES[name][0]
    n = 125 if name in sg.FLIGHTS else 5000
    icon = steps(f, lo, hi, HARD, n)
    assert np.isnan(icon).any() or (icon[1] > 0.9 * icon[0])[icon[1] > 0.0].any(), icon
    coarse, fine = steps(f, lo, hi, DEFAULT, n)
    assert (fine < 0.4 * coarse).all(), (coarse, fine)


@pytest.mark.parametrize("lo", [1979.7, 2019.7])
def test_ends_of_the_band_of_the_2000_s_cap_are_c1(lo):
    coarse, fine = steps(sg.SWITCHES["cap_2000_s"][0], lo, lo + 1.0, DEFAULT, 125)
    assert (fine < 0.4 * coarse).all(), (coarse, fine)


@pytest.mark.parametrize("name", sg.SWITCHES)
def test_gradient_through_the_switch(name):
    """At the steepest of the points where the default differs from ICON.  One switch changes the diameter by 1e-8 mm only: a longer difference there"""
    f, lo, hi = sg.SWITCHES[name]
    x = sg.window(name)
    soft, slope = profile(f, lo, hi, DEFAULT, x.size)
    gap = np.abs(soft - sg.values(name, HARD))
    x = x[np.where(gap > 1.0e-3 * gap.max(), np.abs(slope), -1.0).argmax()]

    g = jax.jit(lambda u: f(jnp.array([x + (hi - lo) * u]), DEFAULT)[0] / np.ptp(soft))
    assert abs(float(jax.grad(g)(0.0))) > 0.1
    check_grads(g, (0.0,), order=1, modes=("fwd", "rev"), eps=1e-3 if name == "wet_bulb_change_1e-4" else 1e-6, atol=1e-5, rtol=1e-5)


def test_small_water_fraction_in_single_precision():
    """The clip at 1 leaves the digits of a small fraction alone"""
    x = 2.0**-26
    (single, slope), (double, exact) = (jax.jvp(lambda x: hc._fraction(hc._switches(DEFAULT), x, t(3.0e-4)), (t(x),), (t(1.0),)) for t in (jnp.float32, jnp.float64))
    assert single.dtype == jnp.float32 and double > 0.0
    np.testing.assert_allclose([single, slope], [double, exact], rtol=1.0e-6)


def test_regime_with_a_narrow_band_is_the_one_without():
    """``comparison_rel_width`` towards 0 with the other widths at their defaults: a wet stone turns dry at ICON's threshold, not at the clipped fraction"""
    none, narrow = (sg.values("wet_turns_dry", DEFAULT._replace(comparison_rel_width=w)) for w in (0.0, 1.0e-12))
    np.testing.assert_array_equal(narrow, none)
    fw = jnp.linspace(1.0e-7, 2.0e-5, 200)                # no heat, no water: the fraction stays
    dry = [np.asarray(sg.heat(DEFAULT._replace(comparison_rel_width=w), tc=hc._T0 - 1.0e-12, dgm=0.0, dgmw=0.0, delrw=0.0, **{**sg.WET, "fw": fw})[2]) == 0.0
           for w in (0.0, 1.0e-12)]
    np.testing.assert_array_equal(dry[0], dry[1])
    assert 0 < dry[0].sum() < 200 and (np.asarray(fw)[dry[0]] <= hc._FW_DRY * (1.0 + 1.0e-12)).all()


def test_density_where_icon_has_none():
    """At 5 of the 600 banked points of MASSAGR the fit of the impact velocity is negative on a stone below -5 degC and ICON's density is NaN: the
    default is finite (values in the gap file)"""
    a = sg.bank(BANK, "massagr")
    icon, soft = (np.asarray(sg.cp.growth("massagr", a, c)["DENSE"]) for c in (HARD, DEFAULT))
    assert np.flatnonzero(np.isnan(icon)).tolist() == [98, 102, 106, 434, 591] and np.isfinite(soft).all()


@pytest.mark.parametrize("name", sg.PARTIAL)
def test_density_next_to_where_icon_has_none(name):
    """With such a velocity the default goes from 100 to 900 kg/m3 as a C1 function of the stone's temperature, where ICON goes from NaN to 900: where
    the argument of the fits passes -1.6 (slow stone), and at -5 degC (fast stone).  The argument of the warm fit is kept above -3 for the exponential:
    just above -5 degC, where that fit counts by 3e-8, this joint is inside the limits, and there ICON has 900.  The gaps are in the gap file"""
    f, lo, hi = sg.PARTIAL[name]
    icon = sg.values(name, HARD)
    known = np.flatnonzero(~np.isnan(icon))
    assert (icon[known] == 900.0).all() and (np.diff(known) == 1).all() and known[-1] == icon.size - 1 and (known[0] > 0) == (name != "warm_fit_argument")
    value, slope = profile(f, lo, hi, DEFAULT, 5001)
    assert np.isfinite(slope).all()
    if known[0] > 0:
        assert value[0] == 100.0 and value[-1] == 900.0 and (np.diff(value) >= 0.0).all()
    else:
        assert 100.0 < value.min() and value.max() < 900.0
    coarse, fine = steps(f, lo, hi, DEFAULT, 5000)
    assert (fine < 0.4 * coarse).all(), (coarse, fine)
    steepest = np.linspace(lo, hi, 5001)[np.abs(slope).argmax()]
    g = jax.jit(lambda u: f(jnp.array([steepest + (hi - lo) * u]), DEFAULT)[0] / np.ptp(value))
    assert abs(float(jax.grad(g)(0.0))) > 0.1
    check_grads(g, (0.0,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_full_stone_takes_no_water_in(dtype):
    """A wet stone of 900 kg/m3 has no room for water, but for a rounding error of either sign.  Where there is no cloud water, that sign must not decide
    the derivative: water added there stays outside, at 900 kg/m3, and the density keeps still"""
    eps = float(jnp.finfo(dtype).eps)
    d, off = (x.ravel() for x in jnp.meshgrid(jnp.linspace(5.0e-3, 5.0e-2, 100, dtype=dtype), jnp.arange(-2, 3, dtype=dtype)))
    dense = 900.0 * (1.0 + off * eps)
    rest = {k: dtype(v) for k, v in dict(tc=260.0, ts=265.0, p=5.0e4, densa=0.7, fw=0.1, vt=20.0, xi=0.0, dt=5.0, wet=1.0, delrw=0.0).items()}
    gm = hc._PI / 6.0 * hc._pow(d, 3.0) * dense
    room = np.asarray(hc._RHO_MAX * (gm / dense) - gm)
    assert (room > 0.0).any() and (room < 0.0).any()

    def grown(xw, dense):
        g = hc.mass_growth(d=d, dense=dense, xw=xw, **rest)
        return g.dense, g.gm
    collected = rest["dt"] * hc._PI / 4.0 * d**2 * rest["vt"]
    for xw in (0.0, 1.0e-3):
        at, still = (jnp.full_like(d, xw), dense), jnp.zeros_like(d)
        (new, _), (slope, mass) = jax.jvp(grown, at, (jnp.ones_like(d), still))
        np.testing.assert_allclose(new, 900.0, rtol=8.0 * eps)
        np.testing.assert_allclose(mass, collected, rtol=100.0 * eps)
        assert (np.abs(slope) <= 16.0 * eps * 900.0 * np.asarray(collected / gm)).all()
        assert (np.abs(jax.jvp(grown, at, (still, jnp.ones_like(d)))[1][0]) <= 16.0 * eps).all()      # filled up again to 900 kg/m3


@pytest.mark.parametrize("wet", [True, False], ids=["wet", "dry"])
@pytest.mark.parametrize("delrw", [0.0, 1.0e-3], ids=["no_vapour", "vapour"])
def test_negative_cloud_water_acts_as_in_icon(wet, delrw):
    """ICON's cloud water is negative over a cloud base between 235.155 and 237.155 K: it comes out of the pores of a wet stone, whose density falls and
    whose size stays, and off a dry one as a layer of 500 kg/m3"""
    a = dict(d=0.02, dense=900.0, tc=260.0, ts=265.0, p=5.0e4, densa=0.7, fw=0.1, vt=20.0, xw=-1.0e-3, xi=0.0, dt=5.0, delrw=delrw)
    soft, icon = (hc.mass_growth(**{k: jnp.array([v]) for k, v in a.items()}, wet=w, config=c) for w, c in ((jnp.full(1, float(wet)), DEFAULT), (jnp.full(1, wet), HARD)))
    assert icon.dgmw[0] < 0.0 and (icon.dgmv[0] > 0.0) == (delrw > 0.0)
    if wet and delrw == 0.0:
        assert icon.dense[0] < 893.0 and abs(icon.d[0] / 0.02 - 1.0) < 1.0e-7
    if wet or delrw == 0.0:                             # else ICON's density is NaN: the number of drops has no cube root
        for k in ("d", "dense", "gm"):
            np.testing.assert_allclose(getattr(soft, k), getattr(icon, k), rtol=1.0e-14, err_msg=k)
    assert np.isfinite(soft.dense).all() and np.isnan(icon.dense).all() == (not wet and delrw > 0.0)
    if not wet:                                         # C1 where the water changes its sign, also with vapour inside the band of its clip
        for vapour in (delrw, 1.0e-6 * (delrw > 0.0)):
            f = lambda xw, v=vapour: hc.mass_growth(**{**a, "xw": xw, "delrw": v}, wet=0.0).d        # noqa: E731
            (d0, s0), (d1, s1) = (jax.jvp(f, (x,), (1.0,)) for x in (-1.0e-16, 1.0e-16))
            np.testing.assert_allclose([d0, s0], [d1, s1], rtol=1.0e-6)


def test_hard_form_keeps_a_stored_nan_as_icon():
    kept = hc._larger(hc._switches(HARD), jnp.array([0.01, 0.01, jnp.nan]), jnp.array([jnp.nan, 5.0, 5.0]), jnp.ones(3, bool))
    np.testing.assert_array_equal(kept, [jnp.nan, 10.0, 5.0])


def test_melting_without_humidity():
    """The dew point tends to 0 K as 1/log(humidity): value and slope at humidity 0 are the limits from the moist side, finite in single precision too"""
    def f(r):
        return hc.melt_below_cloud(0.02, 290.0, 9.0e4, r, 2.0e3, 20.0)
    dry, moist = (jax.jvp(f, (r,), (1.0,)) for r in (0.0, 1.0e-290))
    np.testing.assert_allclose(jax.grad(f)(0.0), dry[1], rtol=1.0e-12)
    np.testing.assert_allclose(moist[0], dry[0], rtol=1.0e-14)
    np.testing.assert_allclose(moist[1], dry[1], rtol=0.01)                  # 6 % with the dew point of humidity 1
    np.testing.assert_allclose(f(0.0), hc.melt_below_cloud(0.02, 290.0, 9.0e4, jnp.array(0.0), 2.0e3, 20.0, HARD), rtol=1.0e-14)
    single = [jnp.float32(x) for x in (0.02, 290.0, 9.0e4, 1.0e-20, 2.0e3, 20.0)]
    slope = jax.jvp(lambda r: hc.melt_below_cloud(*single[:3], r, *single[4:]), (single[3],), (jnp.float32(1.0),))[1]
    np.testing.assert_allclose(slope, jax.grad(f)(1.0e-20), rtol=1.0e-2)


def test_stone_without_fall_speed():
    """The ventilation grows as the square root of the fall speed: slope 0 is returned at speed 0, not infinity"""
    for f in (lambda v: sg.growth(DEFAULT, vt=v).ae, lambda re: sg.heat(DEFAULT, re=re)[0]):
        value, slope = jax.jvp(f, (0.0,), (1.0,))
        assert np.isfinite(value) and slope == 0.0
        assert abs(jax.grad(f)(0.1)) > 1.0e-4


# ------------------------------------------------------------------ whole flights
def relative(a, pattern):
    """The arguments as a function of one relative change ``u``; temperatures change by up to 1 K"""
    return lambda u: {k: v + u * pattern[k] * (1.0 if k == "temp" else v) for k, v in a.items()}


@pytest.mark.parametrize("case", DRIVER)
def test_gradient_of_the_diameters(case):
    """Finite, forward equals reverse, and equal to finite differences for a random change of all inputs.  Left out: two columns at 900 s, where the
    slope is 0 on both sides but grows too fast for these differences, and the column with a level exactly at the embryo's temperature, where the
    start level jumps (NOT SMOOTH in the docstring)"""
    a, rng = arguments(case), np.random.default_rng(3)
    keep = np.setdiff1d(np.arange(a["temp"].shape[0]), [0, 1, 33] if case == "regime" else [])
    a = {k: v[keep] for k, v in a.items()}
    along = relative(a, {k: jnp.asarray(rng.uniform(-1.0, 1.0, v.shape)) for k, v in a.items()})
    f = jax.jit(lambda u: hc.icon_hailcast(**along(u)))
    slope = np.asarray(jax.jvp(f, (0.0,), (1.0,))[1])
    difference = np.asarray(f(1.0e-7) - f(-1.0e-7)) / 2.0e-7
    np.testing.assert_allclose(slope, difference, rtol=1.0e-3, atol=1.0e-3)
    weight = jnp.asarray(rng.uniform(-1.0, 1.0, slope.shape))
    back = jax.jit(jax.grad(lambda a: (weight * hc.icon_hailcast(**a)).sum()))(a)
    assert all(np.isfinite(v).all() and np.abs(v).max() > 0.0 for k, v in back.items() if k != "dhail")
    direct = float((weight * slope).sum())
    change = jax.jvp(along, (0.0,), (1.0,))[1]
    np.testing.assert_allclose(sum(float(jnp.vdot(back[k], change[k])) for k in back), direct, rtol=1.0e-9)


def test_columns_at_900_s():
    """At 900 s ICON computes nothing, one bit later full-size hail: here the stored diameters come back and nothing else counts, forward and reverse"""
    a = {k: v[:2] for k, v in arguments("regime").items()}
    assert a["updraught_time"].tolist() == [900.0, np.nextafter(900.0, 1.0e3)]
    stored = a["dhail"] + 3.0
    out, slope = jax.jvp(lambda t: hc.icon_hailcast(**{**a, "updraught_time": t, "dhail": stored}), (a["updraught_time"],), (jnp.ones(2),))
    np.testing.assert_array_equal(out, stored)
    assert (np.abs(slope) < 1.0e-9).all() and (np.abs(hc.icon_hailcast(**a, config=HARD) - a["dhail"]) > 1.0).any(1).tolist() == [False, True]
    back = jax.grad(lambda a: hc.icon_hailcast(**a).sum())({**a, "dhail": stored})
    assert (back.pop("dhail") == 1.0).all() and all((np.abs(v) < 1.0e-9).all() for v in back.values())


@pytest.mark.parametrize("case", DRIVER)
def test_single_precision(case):
    """The default has the type of its inputs, stays within 0.02 mm of double precision, and has finite derivatives"""
    a = arguments(case)
    b = {k: v.astype(jnp.float32) for k, v in a.items()}
    d = hc.icon_hailcast(**b)
    assert d.dtype == jnp.float32
    np.testing.assert_allclose(d, hc.icon_hailcast(**a), rtol=0.0, atol=0.02)
    assert all(np.isfinite(v).all() for v in jax.jit(jax.grad(lambda b: hc.icon_hailcast(**b).sum()))(b).values())


@pytest.mark.parametrize("config", [DEFAULT, HARD], ids=["default", "hard"])
def test_mass_budget_of_a_stone(config):
    """Mass and water after a step = before + collected - shed, the ice of a stone that sheds stays, and mass = density x volume"""
    a = {k: jnp.asarray(v) for k, v in sg.bank(BANK, "massagr").items()}
    a = {k.lower(): v for k, v in a.items() if k not in ("ITYPE", "SEKDEL")}
    known = ~np.isnan(np.asarray(sg.cp.growth("massagr", sg.bank(BANK, "massagr"), HARD)["DENSE"])) | (config == DEFAULT)
    for wet in (0.0, 0.3, 1.0) if config == DEFAULT else (False, True):
        g = hc.mass_growth(**a, dt=5.0, wet=jnp.full(a["d"].shape, wet), config=config)
        size = np.asarray(g.gm1 + g.dgmw + jnp.abs(g.dgmi) + g.dgmv)
        assert (np.abs(np.asarray(g.gm1 + g.dgmw + g.dgmi + g.dgmv - g.gm)) <= 1.0e-14 * size).all()
        assert (np.abs(np.asarray(g.gm - hc._PI / 6.0 * g.dense * g.d**3))[known] <= 1.0e-6 * size[known]).all()       # ICON's 1/3 has 8 digits
    fw, gm = jnp.linspace(0.0, 1.0, 1001), jnp.full(1001, 1.0e-3)
    d, left, share = hc.shed_water(600.0, gm, fw, config=config)
    if config == HARD:                                   # ICON calls BREAKUP only then
        d, left, share, fw, gm = (x[fw * gm > hc._WATER_ON_SURFACE] for x in (d, left, share, fw, gm))
    np.testing.assert_allclose(left * (1.0 - share), gm * (1.0 - fw), rtol=0.0, atol=1.0e-17)
    np.testing.assert_allclose(hc._PI / 6.0 * 600.0 * d**3, left, rtol=1.0e-6)
    assert (left * share <= hc._WATER_ON_SURFACE * (1.0 + (3.0e-3 if config == DEFAULT else 1.0e-12))).all() and (left <= gm).all()


def test_stored_diameter_never_passes_the_true_maximum():
    sw, new = hc._switches(DEFAULT), jnp.linspace(0.0, 40.0, 4001)
    for stored in (0.0, 5.0, 20.0):
        once = hc._larger(sw, 1.0e-3 * new, stored, True)
        again = once
        for _ in range(50):
            again = hc._larger(sw, 1.0e-3 * new, again, True)
        true = np.maximum(new, stored)
        for d in (once, again):
            assert (np.asarray(d) >= stored).all() and (d <= true * (1.0 + 4.0e-16)).all() and (d >= 0.9947 * true).all() and (np.diff(d) >= 0.0).all()
        assert stored == 0.0 or (np.asarray(once) < 0.995 * true).any()
    np.testing.assert_allclose(hc._larger(sw, jnp.array([0.254, 0.2592]), 7.0, True), [254.0, 7.0], rtol=1.0e-15)


def test_liquid_fraction_stays_below_one():
    """Water at the supersaturated cloud base = (q_base - q_sat) times the liquid fraction, which is 1 above 242.155 K as in ICON and never more"""
    t = jnp.linspace(241.9, 242.4, 1001)
    soft, icon = (np.asarray(sg.column(c, lambda c: c.water[:, 3], temp=(3, t))) for c in (DEFAULT, HARD))
    fraction = np.where(t > hc._T_WATER, 1.0, 1.0 - (hc._T_WATER - np.asarray(t)) / hc._ICE_RANGE)
    soft, warm = soft / (icon / fraction), np.asarray(t) >= hc._T_WATER
    np.testing.assert_allclose(soft[warm], 1.0, rtol=1.0e-13)
    assert (soft <= 1.0 + 1.0e-13).all() and (soft >= fraction - 1.0e-13).all() and (soft[~warm] > 1.0001 * fraction[~warm]).any()


def test_parts_of_a_stone_add_up():
    """The end of a flight is the sum over the steps in which parts of the stone reach the cloud base: the parts add up to 1, mass, water and volume
    are those of the parts, the height is their mean"""
    _, c, first, last = sg.cp.flight(sg.bank(BANK, "levels65"), DEFAULT)
    _, (s, ends) = jax.lax.scan(lambda s, _: (lambda new, more: (new, (new, more["ends"])))(*hc._step(c, s, DEFAULT)), first, None, length=sg.N_STEPS)
    z, ends = np.asarray(s.z), np.asarray(ends)
    left = np.cumprod(np.concatenate([np.ones_like(ends[:1]), 1.0 - ends]), axis=0)
    part = left[:-1] * ends
    np.testing.assert_allclose(part.sum(0) + left[-1], 1.0, rtol=1.0e-14)
    np.testing.assert_allclose((part * z).sum(0) + left[-1] * z[-1], last.z, rtol=1.0e-12)
    for end, x in ((last.gm, s.gm), (last.gm * last.fw, s.gm * s.fw), (last.gm / last.dense, s.gm / s.dense)):      # mass, water, volume
        np.testing.assert_allclose(end, (part * np.asarray(x)).sum(0) + left[-1] * np.asarray(x)[-1], rtol=1.0e-12)
    np.testing.assert_allclose(hc._PI / 6.0 * last.d**3, last.gm / last.dense, rtol=1.0e-6)
    assert (left[-1] == 0.0).all() and ((part > 0.0).sum(0) == 2).any()


def test_stones_still_aloft_at_the_time_limit_end_as_they_are(monkeypatch):
    monkeypatch.setattr(hc, "_N_STEPS", 60)
    _, c, first, last = sg.cp.flight(sg.bank(BANK, "levels65"), DEFAULT)
    plain, ends = jax.lax.scan(lambda s, _: (lambda new, more: (new, more["ends"]))(*hc._step(c, s, DEFAULT)), first, None, length=60)
    aloft = np.asarray(ends).max(0) == 0.0
    assert aloft.any()
    for k in ("p", "z", "vt", "d", "gm", "fw", "dense"):
        np.testing.assert_allclose(np.asarray(getattr(last, k))[aloft], np.asarray(getattr(plain, k))[aloft], rtol=1.0e-7 if k == "d" else 1.0e-15, err_msg=k)


def test_bands_start_at_icons_threshold():
    """No hail up to 900 s, ICON's from one step above; no cloud up to 1e-12 kg/kg, a full one from ``presence_width`` above it on"""
    t = jnp.array([890.0, 900.0, 902.5, 905.0, 910.0])
    soft, icon = (np.asarray(sg.storm(c, updraught_time=t)) for c in (DEFAULT, HARD))
    assert soft[0] == soft[1] == icon[0] == icon[1] and soft[1] < soft[2] < soft[3]
    np.testing.assert_allclose(soft[3:], icon[3:], rtol=0.02)
    cloud = hc._cloudy(hc._switches(DEFAULT), jnp.array([0.0, 1.0e-12, 5.0e-10, 1.0011e-9]))
    assert cloud[0] == cloud[1] == 0.0 < cloud[2] < cloud[3] == 1.0


@pytest.mark.parametrize("name", sg.cp.OR.KERNELS)
def test_eager_equals_jit(name):
    a = sg.bank(BANK, name)
    eager, jitted = sg.cp.growth(name, a, DEFAULT), jax.jit(lambda a: sg.cp.growth(name, a, DEFAULT))({k: jnp.asarray(v) for k, v in a.items()})
    for k, v in eager.items():
        size = np.abs(np.asarray(v, float)).max()
        np.testing.assert_allclose(np.asarray(jitted[k], float), np.asarray(v, float), rtol=0.0, atol=1.0e-12 * size, err_msg=k)
