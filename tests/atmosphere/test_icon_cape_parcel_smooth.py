"""RULE 5 tests of the smooth default of the ICON CAPE/CIN parcel routines.

* HARD LIMIT: every width 0 is ICON, bitwise, on the band columns too (test_icon_cape_parcel_oracle.py).
* GAP: per banked column, each width field alone at its default and all together against the hard limit, stored in
  icon_cape_parcel_smooth_gaps.json (port/smooth_gaps.py --write).
* GRADIENT: at the default, on the ``smooth_bands`` columns, which sit 0.3 and 0.7 of the way into the band of the switch
  their label names, and on the ``function_bands`` points.
* LOGIC: with every band a million times narrower the smooth form gives the hard one's numbers on the random columns.
"""
import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics import icon_cape_parcel as cp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_cape_parcel"


def _load(name):
    """A script of port/ under its own name, as the scripts import each other."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, PV / "port" / f"{name}.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


port, sg = _load("compare_port"), _load("smooth_gaps")

TABLE = json.loads(Path(__file__).with_name("icon_cape_parcel_smooth_gaps.json").read_text())
CASES = {name: port.load(PV / "banked", name)[0] for name in port.CASES}
BANDS = [str(x) for x in CASES["smooth_bands"]["label"]]
HARD = dict(cp.ICON_CAPE_PARCEL_HARD_LIMIT)

# switch of a smooth_bands label -> width field, routine (port.routines), outputs it must move.  cape_ml cannot see the 25 hPa
# limit: only levels below the LFC are added or dropped there
SWITCHES = {
    "500 hPa": ("pressure_rel_width", "si", "si sli swiss12 swiss00"),
    "850 hPa": ("pressure_rel_width", "si", "si swiss00"),
    "50 hPa layer": ("pressure_rel_width", "ml", "cape_ml cin_ml cape_3km"),
    "25 hPa layer": ("pressure_rel_width", "ml", "cin_ml"),
    "300 hPa layer": ("pressure_rel_width", "cape_mu_cosmo", "cape_mu_cosmo"),
    "nearest to 600 hPa": ("comparison_rel_width", "si", "swiss00"),
    "nearest to 650 hPa": ("comparison_rel_width", "si", "swiss12"),
    "saturation": ("comparison_rel_width", "free", "asc_cape asc_cape3km asc_si asc_zlcl"),
    "cloud cover": ("comparison_rel_width", "cloudtop", "cloudtop"),
    "inversion": ("comparison_rel_width", "free", "asc_cape asc_cape3km asc_cin asc_zlfc"),
    "larger CAPE": ("comparison_rel_width", "cape_mu_cosmo", "cape_mu_cosmo cin_mu_cosmo"),
    "buoyancy > 0": ("temperature_width_K", "free", "asc_cape asc_cape3km asc_zlfc"),
    "buoyancy < 0": ("temperature_width_K", "free", "asc_cin"),
    "theta_e increase": ("temperature_width_K", "mu", "cape_mu cin_mu"),
    "wet bulb not quite warm": ("temperature_width_K", "snowlmt", "snowlmt"),
    "wet bulb just warm": ("temperature_width_K", "snowlmt", "snowlmt"),
    "dew-point spread 600 hPa": ("temperature_width_K", "si", "swiss00"),
    "dew-point spread 650 hPa": ("temperature_width_K", "si", "swiss12"),
    "humidity floor": ("limiter_rel_width", "snowlmt", "snowlmt"),
}
# points of function_bands: output -> width field
POINTS = {"fqvs": "limiter_rel_width", "dewpoint_water_dwd": "presence_width", "dewpoint_water_ifs": "presence_width"}
SCALE = 1.0e3            # J/kg, m; the indices [K] are compared on the same scale


def _columns(switch):
    return [i for i, label in enumerate(BANDS) if label.rsplit(":", 1)[0] == switch]


def _routine(case, name, cols=slice(None), **widths):
    """``f(relative changes of the floating-point arguments) -> {output: value / SCALE}``, and zero changes."""
    fx = CASES[case]
    for names, fn, args in port.routines(fx, **widths):
        if name in (names, names[0]):
            break
    if name == "free":                                   # with the heights of the LCL and the LFC
        config = port.configuration(widths, itype_satpres=int(fx["itype"]))
        names, fn = (*port.ASCENTS["free"], "asc_zlcl", "asc_zlfc"), (
            lambda *a: cp.icon_parcel_ascent(*a, int(fx["kmoist"]) - 1, config))
    elif names in port.ASCENTS:
        names, traced = port.ASCENTS[names], fn
        fn = lambda *a: traced(*a)[0]  # noqa: E731
    args = [a[cols] for a in args]
    state = [i for i, a in enumerate(args) if jnp.issubdtype(a.dtype, jnp.floating)]

    def f(changes):
        a = list(args)
        for i, d in zip(state, changes, strict=True):
            a[i] = a[i] * (1.0 + d)
        return {k: x / SCALE for k, x in zip(names, fn(*a), strict=True) if k not in sg.LABELS}
    return f, tuple(jnp.zeros_like(args[i]) for i in state)


def _by_column(f, u0, names):
    """The gradient of the sum of the named outputs, one row per column (columns are independent)."""
    grads = jax.jit(jax.grad(lambda u: sum(f(u)[k].sum() for k in names)))(u0)
    return np.concatenate([np.asarray(g).reshape(len(g), -1) for g in grads], axis=1)


def test_defaults_and_hard_limit():
    assert sg.DEFAULT == {"temperature_width_K": 0.1, "comparison_rel_width": 0.01, "pressure_rel_width": 0.01,
                          "limiter_rel_width": 0.01, "presence_width": 1e-9, "newton_rel_width": 10.0}
    assert dict.fromkeys(sg.DEFAULT, 0.0) == cp.ICON_CAPE_PARCEL_HARD_LIMIT
    x, hhl = jnp.linspace(2.0e4, 1.0e5, 3), jnp.array([3.0, 2.0, 1.0, 0.0])
    for name in sg.DEFAULT:
        config = cp.IconCapeParcelConfig(**{name: -0.1})
        for call in (lambda c: cp.icon_parcel_ascent(x, x, x, hhl, 2, 0.0, 300.0, 0, c),
                     lambda c: cp.icon_cape_cin_ml(x, x, x, hhl, 0, c), lambda c: cp.icon_cape_cin_mu(x, x, x, hhl, 0, c),
                     lambda c: cp.icon_cape_cin_mu_cosmo(x, x, x, hhl, 0, c),
                     lambda c: cp.icon_si_sli_swiss(x, x, x, hhl, x, x, 0, c), lambda c: cp.icon_cloud_top(x, x, 0, c),
                     lambda c: cp.icon_snowfall_limit(x, x, x, hhl, hhl, c), lambda c: cp.icon_fqvs(x, x, c),
                     lambda c: cp.icon_dewpoint_water(x, x, c)):
            with pytest.raises(ValueError, match=name):
                call(config)


@pytest.mark.parametrize("arm", sorted(sg.ARMS))
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, arm):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--write")
    assert got["gap"].keys() == TABLE["gap"].keys() == got["flag"].keys() == TABLE["flag"].keys() == sg.ARMS.keys()
    assert got["flag"][arm] == TABLE["flag"][arm]
    assert got["gap"][arm].keys() == TABLE["gap"][arm].keys() == CASES.keys()
    for case, recorded in TABLE["gap"][arm].items():
        measured = got["gap"][arm][case]
        assert measured.keys() == recorded.keys(), case
        for name, ref in recorded.items():
            icon_gaps.check(measured[name], ref)


def test_every_switch_has_a_recorded_gap():
    """Non-vacuity: each band column moves under the width field of the switch it is built for, in every output listed."""
    assert {b.rsplit(":", 1)[0] for b in BANDS} == SWITCHES.keys() | {"calm wind"}
    for switch, (field, _, names) in SWITCHES.items():
        assert len(_columns(switch)) == 2
        for i in _columns(switch):
            for name in names.split():
                assert TABLE["gap"][field]["smooth_bands"][name].get(str(i), 0.0) > 1e-6, (BANDS[i], name)
    for name, field in POINTS.items():
        assert len(TABLE["gap"][field]["function_bands"][name]) == 4


@pytest.mark.parametrize("switch", sorted(SWITCHES))
def test_gradient_through_every_switch(switch):
    field, routine, names = SWITCHES[switch]
    names, cols = names.split(), np.array(_columns(switch))
    f, u0 = _routine("smooth_bands", routine, cols, **sg.DEFAULT)
    # the finite difference is off in proportion to its step, because the columns also sit on ICON's other thresholds, where a
    # C1 function has no second derivative: 2e-2 at 1e-6 down to 2e-5 at 1e-9 in the worst switch (25 hPa layer)
    check_grads(jax.jit(lambda u: {k: f(u)[k] for k in names}), (u0,), order=1, modes=("fwd", "rev"), eps=1e-9, atol=1e-6, rtol=1e-4)
    without = _routine("smooth_bands", routine, cols, **{**sg.DEFAULT, field: 0.0})[0]
    for name in names:
        grad, grad_hard = (_by_column(g, u0, [name]) for g in (f, without))
        assert np.isfinite(grad).all()
        moved = np.linalg.norm(grad - grad_hard, axis=1) / np.linalg.norm(grad, axis=1)
        # the band itself carries derivative.  Without the temperature width the snowfall limit has none: 0 / 0 on the top level
        assert ((moved > 1e-6) | (np.isnan(moved) & (switch.startswith("wet bulb")))).all(), (name, moved)


@pytest.mark.parametrize("name", sorted(POINTS))
def test_gradient_of_the_elemental_functions(name):
    fx = CASES["function_bands"]
    (_, fn, args), = [r for r in port.elemental(fx, **sg.DEFAULT) if r[0] == name]
    _, hard, _ = next(r for r in port.elemental(fx) if r[0] == name)

    def relative(fn):
        return lambda u: fn(*(a * (1.0 + d) for a, d in zip(args, u, strict=True)))

    u0 = tuple(jnp.zeros_like(a) for a in args)
    check_grads(relative(fn), (u0,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    grad, grad_hard = (np.stack(jax.grad(lambda u, g=g: relative(g)(u).sum())(u0)) for g in (fn, hard))
    assert np.isfinite(grad).all() and (np.abs(grad - grad_hard).max(axis=0) > 1e-3 * np.abs(grad).max(axis=0)).all()


def test_gradient_of_the_functions_without_a_switch():
    """esat_water has a guard at 35.86 K, where the formula and its derivative are 0; the vertical integral is linear in f."""
    t = jnp.array([20.0, 35.8600005, 35.87, 100.0, 280.0, 320.0])
    slope = np.asarray(jax.vmap(jax.grad(cp.icon_esat_water))(t))
    np.testing.assert_array_equal(slope[:3], 0.0)
    assert (slope[3:] > 0.0).all()
    kwargs = dict(order=1, modes=("fwd", "rev"), eps=1e-5, atol=1e-6, rtol=1e-6)
    check_grads(lambda t: jnp.log(cp.icon_esat_water(t)), (t[3:],), **kwargs)
    check_grads(cp.icon_fthetae, (jnp.array([280.0]), jnp.array([9.0e4]), jnp.array([0.006])), **{**kwargs, "rtol": 1e-5})
    hhl, f = jnp.array([9000.0, 5000.0, 2000.0, 500.0, 0.0]), jnp.array([1.0, -2.0, 3.0, 0.5])
    for mean, rescale in ((False, False), (True, False), (False, True)):
        check_grads(lambda f, m=mean, r=rescale: cp.icon_vertical_integral(hhl, f, 300.0, 6000.0, True, m, r), (f,), **kwargs)


def test_moist_adiabat_is_converged_at_the_default():
    """ICON stops at a residual of 0.03 K of theta_e; at the default the residual is round-off, and the derivatives are those of
    the equation theta_e(T, p) = const, by the implicit function theorem."""
    config = cp.IconCapeParcelConfig()
    p, thp = jnp.array([9.0e4, 7.0e4, 5.0e4, 2.0e4]), jnp.array([350.0, 340.0, 330.0, 345.0])

    def theta_e(t, p):
        return cp.icon_fthetae(t, p, cp.icon_fqvs(cp.icon_esat_water(t, config), p, config))

    def solve(thp, p, config=config):
        return cp._moist_adiabat(jnp.array([295.0, 285.0, 268.0, 230.0]), thp, p, jnp.ones(4, dtype=bool), config)[0]

    t = solve(thp, p)
    assert np.abs(theta_e(t, p) - thp).max() < 1e-10
    icon = np.abs(theta_e(solve(thp, p, config._replace(**HARD)), p) - thp)
    assert 1e-7 < icon.max() < 0.03
    dt, dp = (np.asarray(jax.grad(lambda t, p, i=i: theta_e(t, p).sum(), argnums=i)(t, p)) for i in (0, 1))
    g_thp, g_p = jax.grad(lambda thp, p: solve(thp, p).sum(), argnums=(0, 1))(thp, p)
    np.testing.assert_allclose(g_thp, 1.0 / dt, rtol=1e-8)
    np.testing.assert_allclose(g_p, -dp / dt, rtol=1e-8)


@pytest.mark.parametrize("case", sorted(set(CASES) - {"functions", "function_bands", "nonconverged"}))
def test_default_gradient_is_finite_and_jit_equals_eager(case):
    for names, _, _ in port.routines(CASES[case]):
        name = names if names in port.ASCENTS else names[0]
        f, u0 = _routine(case, name, **sg.DEFAULT)
        assert np.isfinite(_by_column(f, u0, f(u0))).all(), name
        jitted = jax.jit(f)(u0)
        for k, x in f(u0).items():
            np.testing.assert_allclose(np.asarray(jitted[k]), np.asarray(x), rtol=1e-12, atol=1e-14, err_msg=k)


def test_smooth_logic_is_icons_outside_the_bands(icon_gaps):
    """The recorded gaps could hide an error of the smooth form.  With bands a million times narrower (and ICON's stop of the
    iteration) no random column is inside one, and every output is the hard form's up to round-off.  The other cases are left
    out: they sit on ICON's thresholds, or ICON's choice between two start levels rests on round-off (RULES.md)."""
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--arms", "narrow", "--write")
    for case in ("free_random", "soundings"):
        assert got["flag"]["narrow"][case] == {}
        assert max(max(g.values()) for g in got["gap"]["narrow"][case].values()) < 1e-9, got["gap"]["narrow"][case]


def test_calm_wind():
    """ICON takes the root of u**2 + v**2; at the default its derivative at calm wind is 0, not NaN, and the value is the same."""
    i = np.array([BANDS.index("calm wind")])
    for widths in (sg.DEFAULT, {}):
        f, u0 = _routine("smooth_bands", "si", i, **widths)
        grad = _by_column(f, u0, ["swiss00", "swiss12"])
        assert np.isfinite(grad).all() == bool(widths)
    np.testing.assert_array_equal(cp._switches(cp.IconCapeParcelConfig()).sqrt(jnp.array([0.0, 4.0])), [0.0, 2.0])


# ------------------------------------------------------------------------------------------ closed form of the blends
@pytest.mark.parametrize("part", [0.3, 0.7])
@pytest.mark.parametrize("widths", [sg.DEFAULT, {"comparison_rel_width": 0.01}], ids=["default", "comparison only"])
def test_partial_restart_above_an_inversion(widths, part):
    """Dry air: CAPE A in the lowest level, an inversion with the CIN H, two thin levels with a buoyancy of 0.15 K, CAPE above;
    2 H - A at ``part`` of the band.  With s the weight of the restart, CAPE = (1 - s) A + the rest, CIN = s H, and the
    LFC height is the mean of the two.  On the second thin level the inversion test is still inside its band: a restart there as well
    (codex, vote C5) would raise s."""
    hhl = np.array([12000.0, 8000.0, 4000.0, 1540.0, 1520.0, 1500.0, 1000.0, 0.0])
    prs = np.array([2.5e4, 4.0e4, 7.0e4, 8.4e4, 8.42e4, 8.7e4, 9.5e4])
    exner, g_dz = (prs / 1.0e5) ** cp._KAPPA, cp._GRAV * -np.diff(hhl)
    theta = np.array([296.0, 296.0, 296.0, 300.0 - 0.15 / exner[3], 300.0 - 0.15 / exner[4], 0.0, 297.0])
    low = (300.0 / 297.0 - 1.0) * g_dz[6]
    cin = 0.5 * low * (1.0 + 0.01 * part) / (1.0 - 0.01 * part)
    theta[5] = 300.0 / (1.0 - cin / g_dz[5])
    a = cp.icon_parcel_ascent(*map(jnp.asarray, (theta * exner, np.zeros(7), prs, hhl)), 6, 0.0, 300.0 * exner[6], 0,
                              cp.IconCapeParcelConfig(**{**HARD, **widths}))
    z, t = 0.5 * (hhl[:-1] + hhl[1:]), part
    s = t * t * (3.0 - 2.0 * t)
    np.testing.assert_allclose(a.cape, (1.0 - s) * low + ((300.0 / theta - 1.0) * g_dz)[:5].sum(), rtol=1e-9)
    np.testing.assert_allclose(a.cin, s * cin, rtol=1e-9)
    np.testing.assert_allclose(a.z_lfc, (1.0 - s) * z[6] + s * z[4], rtol=1e-9)


@pytest.mark.parametrize("widths", [sg.DEFAULT, {}], ids=["default", "hard"])
@pytest.mark.parametrize("second", [298.0, 303.0], ids=["buoyant above", "inversion above"])
def test_partly_chosen_start_level_gives_the_mean_of_two_ascents(widths, second):
    """A dry parcel with theta = 300 K starts with the weight 0.4 on the second lowest level and 0.6 on the lowest: CAPE, CIN and
    LFC height are the means of the two ascents, with an LFC on the lowest level that the inversion above it cancels or not."""
    hhl = np.array([12000.0, 8000.0, 4000.0, 2000.0, 1000.0, 500.0, 0.0])
    prs = np.array([2.5e4, 4.0e4, 7.0e4, 8.5e4, 9.2e4, 9.8e4])
    exner = (prs / 1.0e5) ** cp._KAPPA
    te = np.array([296.0, 296.0, 296.0, second, second, 299.0]) * exner
    config = cp.IconCapeParcelConfig(**{**HARD, **widths})

    def ascent(kstart, p):
        return cp.icon_parcel_ascent(*map(jnp.asarray, (te, np.zeros(6), prs, hhl)), kstart, 0.0,
                                     300.0 * (p / 1.0e5) ** cp._KAPPA, 0, config)

    weights = jnp.array([0.0, 0.0, 0.0, 0.0, 0.4, 0.6])
    both, high, low = ascent(weights, weights @ prs), ascent(4, prs[4]), ascent(5, prs[5])
    assert low.cape > 1.0 and (low.cin > high.cin if second > 300.0 else low.cape > high.cape)
    for name in ("cape", "cin", "z_lfc"):
        mean = 0.4 * getattr(high, name) + 0.6 * getattr(low, name)
        np.testing.assert_allclose(getattr(both, name), mean, rtol=1e-9, atol=1e-9, err_msg=name)


def test_missing_values_are_never_blended():
    """Every output of the smooth form is ICON's missing number or a plausible value; nothing in between."""
    for case, fx in CASES.items():
        if "te" not in fx:
            continue
        out = sg.outputs(fx, sg.DEFAULT)
        for k in ("cin_ml", "lcl_ml", "lfc_ml", "cin_mu", "cin_mu_cosmo", "si", "sli", "swiss00", "asc_cin", "asc_si",
                  "asc_zlcl", "asc_zlfc", "cloudtop", "snowlmt"):
            x = out[k][np.isfinite(out[k])]
            flag = cp.ICON_MISSING_SNOWLMT if k == "snowlmt" else cp.ICON_MISSING
            assert ((x == flag) | (x > -400.0)).all(), (case, k, x[(x != flag) & (x <= -400.0)])


def test_level_weights():
    """A search over partly true tests: the weights of the levels, the rest on the default, or normalised."""
    test = jnp.array([[0.0, 0.25, 0.5, 1.0, 1.0], [0.0, 0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(cp._first(test, 4), [[0, 0.25, 0.375, 0.375, 0], [0, 0, 0.2, 0, 0.8], [0, 0, 0, 0, 1]])
    np.testing.assert_allclose(cp._first(test, -1), [[0, 0.25, 0.375, 0.375, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(cp._not_found(cp._first(test, -1)), [False, False, True])
    one_hot = cp._first(test > 0.3, 4)
    np.testing.assert_array_equal(one_hot, [2, 4, 4])
    np.testing.assert_array_equal(cp._first((test > 0.3).astype(float), 4), jax.nn.one_hot(one_hot, 5))


def test_limits_of_temperatures():
    """MAX(T/T_dew, 1) and MAX(T_dew, 57 K) act on an output only where two levels have nearly the same theta_e, so they are
    checked here: exact outside the first 0.1 K above the limit, C1 inside."""
    x = jnp.array([-1.0, 0.0, 0.05, 0.1, 3.0])
    got = cp._at_least(285.0 + x, 285.0, None, 0.1)
    np.testing.assert_allclose(got - 285.0, [0.0, 0.0, 0.05 * 0.5 * 1.5, 0.1, 3.0], rtol=0.0, atol=1e-12)
    ratio = cp._at_least((285.0 + x) / 285.0, 1.0, None, 0.1, unit=jnp.full(5, 285.0))
    np.testing.assert_allclose((ratio - 1.0) * 285.0, got - 285.0, rtol=0.0, atol=1e-12)
    slope = jax.vmap(jax.grad(lambda t: cp._at_least(t, 285.0, None, 0.1)))(285.0 + x)
    np.testing.assert_allclose(slope, [0.0, 0.0, 1.25, 1.0, 1.0], rtol=0.0, atol=1e-9)
    check_grads(lambda t: cp._at_least(t, 285.0, None, 0.1), (285.0 + x[2:3],), order=1, eps=1e-5)
    np.testing.assert_array_equal(cp._at_least(285.0 + x, 285.0, jnp.maximum(285.0 + x, 285.0), 0.0), jnp.maximum(285.0 + x, 285.0))
