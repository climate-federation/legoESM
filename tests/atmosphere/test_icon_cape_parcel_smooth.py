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
    spec = importlib.util.spec_from_file_location(name, PV / "port" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


port = _load("compare_port")
with pytest.MonkeyPatch.context() as _m:       # smooth_gaps.py imports it by this name, which other schemes' scripts share
    _m.setitem(sys.modules, "compare_port", port)
    sg = _load("smooth_gaps")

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
    "humidity 600 hPa": ("presence_width", "si", "swiss00"),
    "humidity 650 hPa": ("presence_width", "si", "swiss12"),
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
    else:
        raise KeyError(name)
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
        recorded = TABLE["gap"][field]["function_bands"][name]
        assert len(recorded) == 4 and min(recorded.values()) > 1e-6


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
        size = np.linalg.norm(grad, axis=1)
        assert np.isfinite(size).all() and (size > 0.0).all()
        # the band itself carries derivative.  Without the temperature width the snowfall limit has none: 0 / 0 on the top level
        none = np.isnan(grad_hard).any(axis=1)
        assert not np.isinf(grad_hard).any()
        assert not none.any() or switch.startswith("wet bulb")
        assert (none | (np.linalg.norm(grad - grad_hard, axis=1) > 1e-6 * size)).all(), name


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
    assert np.isfinite(grad).all() and np.isfinite(grad_hard).all()
    assert (np.abs(grad - grad_hard).max(axis=0) > 1e-3 * np.abs(grad).max(axis=0)).all()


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
@pytest.mark.parametrize("lowest, second, share", [
    (299.0, 298.0, (0.0, 0.4, 0.6)), (299.0, 303.0, (0.0, 0.4, 0.6)), (290.0, 301.4, (0.0, 0.4, 0.6)), (299.0, 298.0, (0.4, 0.3, 0.3)),
], ids=["buoyant above", "inversion above", "inversion above, too weak", "three levels"])
def test_partly_chosen_start_level_gives_the_mean_of_the_ascents(widths, lowest, second, share):
    """A dry parcel with theta = 300 K starts with these weights on the three lowest levels: CAPE, CIN and LFC height are the means of
    the single ascents.  The one from the lowest level finds an LFC there, and the inversion above it cancels that LFC or is too weak:
    twice its CIN is 0.8 of the CAPE below, but more than 0.6 of it, the share of the parcel that has this CAPE."""
    hhl = np.array([12000.0, 8000.0, 4000.0, 2000.0, 1000.0, 500.0, 0.0])
    prs = np.array([2.5e4, 4.0e4, 7.0e4, 8.5e4, 9.2e4, 9.8e4])
    exner = (prs / 1.0e5) ** cp._KAPPA
    te = np.array([296.0, 296.0, 296.0, second, second, lowest]) * exner
    config = cp.IconCapeParcelConfig(**{**HARD, **widths})

    def ascent(kstart, p):
        return cp.icon_parcel_ascent(*map(jnp.asarray, (te, np.zeros(6), prs, hhl)), kstart, 0.0,
                                     300.0 * (p / 1.0e5) ** cp._KAPPA, 0, config)

    weights = np.array([0.0, 0.0, 0.0, *share])
    both, single = ascent(jnp.asarray(weights), weights @ prs), {k: ascent(k, prs[k]) for k in np.flatnonzero(weights)}
    assert single[5].cape > 1.0 and (single[5].cape, single[5].cin) != (single[4].cape, single[4].cin)
    for name in ("cape", "cin", "z_lfc"):
        mean = sum(weights[k] * getattr(a, name) for k, a in single.items())
        np.testing.assert_allclose(getattr(both, name), mean, rtol=1e-9, atol=1e-9, err_msg=name)


def test_partly_chosen_start_level_in_saturated_air():
    """On the lowest level only the part that starts there is present: the state is that of the ascent from there alone, moist."""
    te, qve, prs, hhl = (jnp.asarray(CASES["soundings"][k][0]) for k in ("te", "qve", "prs", "hhl"))
    config, theta = cp.IconCapeParcelConfig(), 300.0
    q = 1.05 * cp.icon_fqvs(cp.icon_esat_water(theta), prs[-1])

    def lowest(kstart, p):
        return jax.tree.map(lambda x: x[-1], cp._ascent(te, qve, prs, hhl, kstart, q, theta * (p / cp._P0) ** cp._KAPPA, 0, config)[1][0])

    weights = jnp.zeros(40).at[-2:].set(jnp.array([0.4, 0.6]))
    both, alone = lowest(weights, weights @ prs), lowest(39, prs[-1])
    np.testing.assert_allclose([both.moist, alone.moist], [0.6, 1.0], rtol=1e-12)
    for name in ("tp", "qvp", "thp"):
        np.testing.assert_allclose(getattr(both, name), getattr(alone, name), rtol=1e-12, err_msg=name)


def test_missing_values_are_flags(monkeypatch):
    """-999.9 and -999 are never mixed into a number: with other flags in the module the same places are missing and every number is the
    same.  SWISS12 is left out where the lifted index is missing, ICON adds the flag there."""
    def outputs():
        return {case: sg.outputs(fx, sg.DEFAULT) for case, fx in CASES.items() if "te" in fx}

    first, flags = outputs(), {"snowlmt": (cp.ICON_MISSING_SNOWLMT, -7000.0)}
    monkeypatch.setattr(cp, "ICON_MISSING", -5000.0)
    monkeypatch.setattr(cp, "ICON_MISSING_SNOWLMT", -7000.0)
    second = outputs()
    for case, out in first.items():
        for k, x in out.items():
            old, new = flags.get(k, (-999.9, -5000.0))
            missing = x == old
            np.testing.assert_array_equal(second[case][k] == new, missing, err_msg=f"{case} {k}")
            if k == "swiss12":
                missing |= out["sli"] == old
            np.testing.assert_allclose(second[case][k][~missing], x[~missing], rtol=1e-12, err_msg=f"{case} {k}")
    assert all(any((out[k] == flags.get(k, (-999.9,))[0]).any() for out in first.values())
               for k in ("cin_ml", "lcl_ml", "lfc_ml", "cin_mu", "si", "sli", "swiss00", "swiss12", "cloudtop", "snowlmt"))


def test_no_derivative_where_an_output_is_missing():
    f, u0 = _routine("soundings", "ml", **sg.DEFAULT)
    out = f(u0)
    for name in ("cin_ml", "lcl_ml", "lfc_ml"):
        missing = np.asarray(out[name]) == cp.ICON_MISSING / SCALE
        assert 0 < missing.sum() < len(missing), name
        np.testing.assert_array_equal(_by_column(f, u0, [name])[missing], 0.0)


def test_level_that_dries_out():
    """The SWISS indices take their dew point near 600 and 650 hPa from two levels near the middle between them.  Where one of the two
    loses its humidity, the index follows without a jump, and it is missing only if both have none."""
    fx, i = CASES["smooth_bands"], BANDS.index("nearest to 600 hPa:0.3")
    a = [jnp.asarray(fx[k][i]) for k in ("te", "qve", "prs", "hhl", "u", "v")]

    def swiss00(q, levels):
        return cp.icon_si_sli_swiss(a[0], a[1].at[jnp.array(levels)].set(q), *a[2:], 1)[3]

    np.testing.assert_allclose(swiss00(1e-13, [9]), swiss00(0.0, [9]), rtol=0.0, atol=1e-6)
    assert abs(swiss00(1e-9, [9]) - swiss00(0.0, [9])) > 1.0
    assert swiss00(0.0, [8, 9]) == cp.ICON_MISSING


def test_level_weights():
    """A search over partly true tests: the weights of the levels, the rest on the default, or normalised."""
    test = jnp.array([[0.0, 0.25, 0.5, 1.0, 1.0], [0.0, 0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(cp._first(test, 4), [[0, 0.25, 0.375, 0.375, 0], [0, 0, 0.2, 0, 0.8], [0, 0, 0, 0, 1]])
    np.testing.assert_allclose(cp._first(test, -1), [[0, 0.25, 0.375, 0.375, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(cp._not_found(cp._first(test, -1)), [False, False, True])
    one_hot = cp._first(test > 0.3, 4)
    np.testing.assert_array_equal(one_hot, [2, 4, 4])
    np.testing.assert_array_equal(cp._first((test > 0.3).astype(float), 4), jax.nn.one_hot(one_hot, 5))


@pytest.mark.parametrize("widths", [sg.DEFAULT, {}], ids=["default", "hard"])
def test_snowfall_limit_of_two_equally_warm_levels(widths):
    """ICON interpolates between the first warm level and the one above it.  If the first level searched and the one above it are
    equally warm that is a division by 0, and the default gives ICON's -Inf too, not a plausible height.  Equally cold levels
    inside the band give the height of the level."""
    t, p, q = jnp.array([290.0, 290.0, 280.0]), jnp.array([8.0e4, 8.0e4, 9.0e4]), jnp.array([8.0e-3, 8.0e-3, 4.0e-3])
    hhl = jnp.array([3000.0, 2000.0, 1000.0, 0.0])
    config = cp.IconCapeParcelConfig(**{**HARD, **widths})
    wet = float(cp._wet_bulb_C(t, p, q, config)[1])
    assert np.isneginf(cp.icon_snowfall_limit(t, p, q, hhl, hhl, config._replace(wbl_C=wet - 1.0)))
    just_below = cp.icon_snowfall_limit(t, p, q, hhl, hhl, config._replace(wbl_C=wet + 0.05))
    assert just_below == (1500.0 if widths else cp.ICON_MISSING_SNOWLMT)


LCL_GAP = {"T = T_dew": [0.0033312333770254554, 0.0014273214886770802],            # [K] at 0.3 and 0.7 of the band
           "T_dew = 57 K": [0.014640711256781458, 0.006273515089063153]}


@pytest.mark.parametrize("limit", sorted(LCL_GAP))
def test_limits_of_the_lcl_temperature(limit):
    """MAX(T/T_dew, 1) and MAX(T_dew, 57 K) reach CAPE only through a tie in theta_e, so gap and derivative are taken where
    icon_cape_cin_mu uses them, in the temperature at the LCL.  A dew point near 57 K occurs only inside the band of ``presence_width``."""
    default, p, part = cp.IconCapeParcelConfig(), jnp.full(2, 9.0e4), 0.1 * jnp.array([0.3, 0.7])
    hard = default._replace(temperature_width_K=0.0)
    if limit == "T = T_dew":
        q = jnp.full(2, 8.0e-3)
        t = cp.icon_dewpoint_water(q, p) + part
    else:
        lo, hi, t = jnp.full(2, 1.0e-16), jnp.full(2, 1.0e-9), jnp.full(2, 280.0)
        for _ in range(80):
            q = 0.5 * (lo + hi)
            low = cp.icon_dewpoint_water(q, p) < 57.0 + part
            lo, hi = jnp.where(low, q, lo), jnp.where(low, hi, q)

    def relative(config):
        return lambda u: cp._lcl_temperature(t * (1.0 + u[0]), q * (1.0 + u[1]), p * (1.0 + u[2]), config)

    u0 = (jnp.zeros(2),) * 3
    np.testing.assert_allclose(jnp.abs(relative(default)(u0) - relative(hard)(u0)), LCL_GAP[limit], rtol=1e-6)
    check_grads(relative(default), (u0,), order=1, modes=("fwd", "rev"), eps=1e-7, atol=1e-6, rtol=1e-6)
    grad, grad_hard = (np.stack(jax.grad(lambda u, c=c: relative(c)(u).sum())(u0)) for c in (default, hard))
    assert np.isfinite(grad).all() and np.isfinite(grad_hard).all()
    assert (np.linalg.norm(grad - grad_hard, axis=0) > 1e-3 * np.linalg.norm(grad, axis=0)).all()


def test_limits_of_temperatures():
    """The form of the two limits: exact outside the first 0.1 K above the limit, C1 inside."""
    x = jnp.array([-1.0, 0.0, 0.05, 0.1, 3.0])
    got = cp._at_least(285.0 + x, 285.0, None, 0.1)
    np.testing.assert_allclose(got - 285.0, [0.0, 0.0, 0.05 * 0.5 * 1.5, 0.1, 3.0], rtol=0.0, atol=1e-12)
    ratio = cp._at_least((285.0 + x) / 285.0, 1.0, None, 0.1, unit=jnp.full(5, 285.0))
    np.testing.assert_allclose((ratio - 1.0) * 285.0, got - 285.0, rtol=0.0, atol=1e-12)
    slope = jax.vmap(jax.grad(lambda t: cp._at_least(t, 285.0, None, 0.1)))(285.0 + x)
    np.testing.assert_allclose(slope, [0.0, 0.0, 1.25, 1.0, 1.0], rtol=0.0, atol=1e-9)
    check_grads(lambda t: cp._at_least(t, 285.0, None, 0.1), (285.0 + x[2:3],), order=1, eps=1e-5)
    np.testing.assert_array_equal(cp._at_least(285.0 + x, 285.0, jnp.maximum(285.0 + x, 285.0), 0.0), jnp.maximum(285.0 + x, 285.0))


def test_other_schemes_keep_their_own_compare_port():
    assert sg.port is port and sys.modules.get("compare_port") is not port
