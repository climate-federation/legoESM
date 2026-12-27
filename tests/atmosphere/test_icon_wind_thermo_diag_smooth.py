"""RULE 5 tests of the smooth default of ICON's wind, thermodynamic and convection diagnostics.

* HARD LIMIT: every width 0 is ICON, bitwise, on the band columns too (test_icon_wind_thermo_diag_oracle.py).
* GAP: per banked column, each width field alone at its default and all together against the hard limit, stored in
  icon_wind_thermo_diag_smooth_gaps.json (port/smooth_gaps.py --write).
* GRADIENT: at the default, on the ``smooth_bands`` columns, which sit inside the band of the switch their label names.
* LOGIC: with every band a million times narrower the smooth form gives the hard one's numbers on the random columns.
"""
import functools
import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics import icon_nwp_util_phys as util
from legoesm.atmosphere.physics import icon_wind_thermo_diagnostics as wt

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_opt_diag_wind_thermo"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"wind_thermo_diag_{name}", PV / "port" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


port = _load("compare_port")
with pytest.MonkeyPatch.context() as _m:       # smooth_gaps.py imports it by this name, which other schemes' scripts share
    _m.setitem(sys.modules, "compare_port", port)
    sg = _load("smooth_gaps")

TABLE = json.loads(Path(__file__).with_name("icon_wind_thermo_diag_smooth_gaps.json").read_text())
CASES = {name: port.load(PV / "banked", name)[0] for name in port.CASES}
RANDOM = ("alt", "free_random", "low_start", "soundings")
BANDS = [str(x) for x in CASES["smooth_bands"]["label"]]
HARD = wt.IconWindThermoDiagConfig(**wt.ICON_WIND_THERMO_DIAG_HARD_LIMIT)

# switch of a smooth_bands label -> width field, outputs that it must move
T, C, L, P, W = wt.WIND_THERMO_DIAG_WIDTH_FIELDS
SWITCHES = {
    "just above 0 C": (T, "lpi"),
    "just below -20 C": (T, "lpi"),
    "only layer, just above 0 C": (T, "lpi"),
    "updraft of 0.5 m/s": (C, "lpi"),
    "share of cells with an updraft": (C, "lpi_env"),
    "graupel above 2e-4": (L, "lpi"),
    "graupel below 1e-3": (L, "lpi"),
    "little cloud ice": (L, "lpi"),
    "little snow": (L, "lpi"),
    "little liquid water": (L, "lpi"),
    "graupel and hail cancel": (L, "lpi"),
    "cloud cover": (C, "ceiling"),
    "accumulated cover": (C, "ceiling"),
    "overlap of two layers": (L, "ceiling"),
    "larger of two covers": (L, "ceiling"),
    "incoming maximum": (C, "uh_max vorw_ctmax"),
    "largest w": (W, "w_ctmax"),
    "weak updraft": (W, "uh_max"),
    "updraft of 10 m/s": (C, "wdur wup_mask"),
    "longest duration": (L, "wdur"),
    "net shortwave": (C, "dursun_m"),
    "first sunshine": (C, "dursun_r"),
    "sunshine ratio 100 %": (L, "dursun_r"),
    "sunshine ratio 0 %": (L, "dursun_r"),
    "dry air column": (P, "dursun_m"),
    "500 hPa just below a level": (C, "lapserate"),
    "850 hPa just above the third-lowest level": (L, "lapserate"),
    "two pressures close together": (C, "lapserate"),
    "weak wind shear": (W, "srh"),
    "humidity 40 %": (C, "vis"),
    "humidity 98.2 %": (C, "vis"),
    "saturation": (L, "vis"),
    "larger of two humidities": (L, "vis"),
    "inversion of 5 K": (L, "vis"),
    "haze visibility 1 km": (L, "vis"),
    "wind shear of 4 m/s": (L, "vis"),
    "wind shear of 6 m/s": (L, "vis"),
    "haze visibility 10 km": (L, "vis"),
    "visibility 90 km": (L, "vis"),
    "night factor 1.25": (L, "vis"),
    "night factor 2.25": (L, "vis"),
    "haze or hydrometeors": (L, "vis"),
    "snow at 271.15 K": (L, "vis"),
    "snow at 272.15 K": (L, "vis"),
    "cloud water without rain": (L, "vis"),
    "cloud ice without snow": (L, "vis"),
    "cloud ice without graupel": (L, "vis"),
    "larger of two concentrations": (L, "vis"),
    "trace of cloud water": (P, "vis"),
    "trace of cloud ice": (P, "vis"),
    "trace of rain": (P, "vis"),
    "trace of snow": (P, "vis"),
    "trace of graupel": (P, "vis"),
    "strength of the inversion": (C, "inv_height low_ent_zone"),
    "strongest layer of the inversion": (C, "inv_height low_ent_zone"),
}
FIXED = ("z_mc", "z_ifc", "ddqz_z_full", "cosmu0")         # not model state: tests on them are exact, with corners
OTHER_COLUMNS = ("filler", "longest duration, the neighbour", "dry updraft beside it", "quiet")


def _columns(switch):
    return [i for i, label in enumerate(BANDS) if label.rsplit(":", 1)[0] == switch]


@functools.cache
def _routine(case, name, fixed=(), dtype=float, **widths):
    """``f(relative changes of the floating-point inputs) -> {output: array}``, jitted; its gradient of ``sum(seed * output)``; zero
    changes.  Inputs named in ``fixed`` do not change."""
    fx = CASES[case]
    (names, fn, args), = [r for r in port.routines(fx, **widths) if name in r[0]]
    inputs, args = args.split(), [jnp.asarray(fx[k], dtype if fx[k].dtype.kind == "f" else None) for k in args.split()]
    state = [i for i, a in enumerate(args) if jnp.issubdtype(a.dtype, jnp.floating) and inputs[i] not in fixed]

    @jax.jit
    def f(changes):
        a = list(args)
        for i, d in zip(state, changes, strict=True):
            a[i] = a[i] * (1.0 + d)
        return dict(zip(names, fn(*a), strict=True))

    grad = jax.jit(jax.grad(lambda u, name, seed: jnp.sum(f(u)[name] * seed)), static_argnums=1)
    return f, grad, tuple(jnp.zeros_like(args[i]) for i in state)


def _relative_slope(case, name, i, **widths):
    """The derivative of the relative change of output ``name`` in column ``i`` with respect to those of all inputs, as one vector."""
    f, grad, u0 = _routine(case, name, FIXED, **widths)
    value = np.asarray(f(u0)[name])
    if value.dtype.kind == "i":                              # the mask of the hard form
        return 0.0
    seed = np.zeros_like(value)
    seed[i] = np.where(value[i] == 0.0, 0.0, 1.0 / np.where(value[i] == 0.0, 1.0, value[i]))
    return np.concatenate([np.asarray(g).ravel() for g in grad(u0, name, jnp.asarray(seed))])


def test_defaults_and_hard_limit():
    assert sg.DEFAULT == {"temperature_width_K": 0.1, "comparison_rel_width": 0.01, "limiter_rel_width": 0.01, "presence_width": 1e-9,
                          "wind_width_m_s": 0.01}
    assert dict.fromkeys(sg.DEFAULT, 0.0) == wt.ICON_WIND_THERMO_DIAG_HARD_LIMIT
    x, half = jnp.linspace(2.0e4, 1.0e5, 5), jnp.arange(5.0, -1.0, -1.0)
    z, one = 0.5 * (half[1:] + half[:-1]), jnp.ones((1, 5))
    for name in sg.DEFAULT:
        c = wt.IconWindThermoDiagConfig(**{name: -0.1})
        for call in (lambda: wt.icon_lpi_column(x, half, x, x, x, x, x, x, kstart=0, config=c), lambda: wt.icon_lpi_environment(x, x, c),
                     lambda: wt.icon_ceiling(x, z, 0.0, 0, c), lambda: wt.icon_updraft_helicity_max(half, half, x, 0.0, 3.0, 0.0, c),
                     lambda: wt.icon_vorticity_ctmax(half, x, 0.0, c), lambda: wt.icon_w_ctmax(z, half, 0.0, c),
                     lambda: wt.icon_updraft_duration(half, x[0], x[0] > 0.0, x[:3], x[:3] > 0.0, 20.0, c),
                     lambda: wt.icon_sunshine_duration(*[x[0]] * 9, 20.0, 1361.0, 200.0, 60.0, c),
                     lambda: wt.icon_lapse_rate(x, x, z, 5.0e4, 8.0e4, c),
                     lambda: wt.icon_storm_relative_helicity(half, z, x, x, (1.0,), 4.0, 1.0, 3.0, 1.0, c),
                     lambda: wt.icon_visibility(*[x] * 11, 0.5, config=c),
                     lambda: wt.icon_inversion_height(one, jnp.ones((1, 6)), one, one, one, 0, c)):
            with pytest.raises(ValueError, match=name):
                call()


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


@pytest.fixture(scope="module")
def band_outputs():
    """The outputs of the band columns at the default, and with one width field after the other set to 0."""
    fx = CASES["smooth_bands"]
    return {field: port.port_arrays(fx, True, **{**sg.DEFAULT, **({field: 0.0} if field else {})}) for field in (None, *sg.DEFAULT)}


def test_every_switch_moves_its_columns(band_outputs):
    """Non-vacuity: every band column has a recorded gap at the default, and setting the width field of its switch to 0 changes every
    output listed."""
    names = {b.rsplit(":", 1)[0] for b in BANDS}
    assert {n for n in names if not n.startswith(OTHER_COLUMNS)} == SWITCHES.keys()
    for switch, (field, outputs) in SWITCHES.items():
        assert len(_columns(switch)) == 2, switch
        for i in _columns(switch):
            for name in outputs.split():
                assert TABLE["gap"]["all"]["smooth_bands"][name].get(str(i), 0.0) > 0.0, (BANDS[i], name)
                default, without = (np.asarray(band_outputs[key][name][i], dtype=float) for key in (None, field))
                # the limiter width also changes the visibility of every quiet column by 3e-6: two nearly equal humidities
                least = 1e-5 if (field, name) == (L, "vis") else 1e-6
                assert np.abs(default - without).max() > least * np.abs(without).max(), (BANDS[i], name)


@pytest.mark.parametrize("switch", sorted(SWITCHES))
def test_gradient_through_every_switch(switch):
    field, outputs = SWITCHES[switch]
    for name in outputs.split():
        f, _, u0 = _routine("smooth_bands", name, FIXED, **sg.DEFAULT)
        cols = np.array(_columns(switch))
        value = f(u0)[name][cols]
        assert (np.abs(np.asarray(value)).max(axis=tuple(range(1, value.ndim))) > 0.0).all()
        unit = jnp.where(value == 0.0, 1.0, value)
        # the columns also sit on ICON's other limits (total ice = grid-scale ice), where a C1 function has no second derivative: the
        # finite difference is off by about 1e-6 at a step of 1e-8, and by round-off as much
        check_grads(lambda u, f=f, name=name, unit=unit, cols=cols: f(u)[name][cols] / unit, (u0,), order=1, modes=("fwd", "rev"),
                    eps=1e-8, atol=1e-5, rtol=1e-4)
        for i in cols:
            slope, without = (_relative_slope("smooth_bands", name, i, **{**sg.DEFAULT, field: width})
                              for width in (sg.DEFAULT[field], 0.0))
            size, usable = np.linalg.norm(slope), np.isfinite(without)       # without a width: roots and powers of an absent species
            assert np.isfinite(size) and size > 0.0, (BANDS[i], name)
            # the band itself carries derivative
            assert np.linalg.norm(np.where(usable, slope - np.where(usable, without, 0.0), 0.0)) > 1e-6 * size, (BANDS[i], name)


@pytest.mark.parametrize("case", sorted(CASES))
def test_default_gradient_is_finite_and_jit_equals_eager(case):
    for names, fn, args in port.routines(CASES[case], **sg.DEFAULT):
        f, grad, u0 = _routine(case, names[0], **sg.DEFAULT)
        eager = dict(zip(names, fn(*(jnp.asarray(CASES[case][k]) for k in args.split())), strict=True))
        for k, x in f(u0).items():
            seed = jnp.where(jnp.isfinite(x), 1.0, 0.0)      # omega on the levels ICON was not asked for
            assert k == "omega_sub" or np.isfinite(x).all(), k
            assert all(np.isfinite(g).all() for g in grad(u0, k, seed)), k
            # the sunshine ramp of 0.01 W/m2 enlarges the round-off of an irradiance of 120 W/m2
            np.testing.assert_allclose(np.asarray(x), np.asarray(eager[k]), rtol=1e-11 if k.startswith("dursun") else 1e-12, atol=1e-14,
                                       err_msg=k)


@pytest.mark.parametrize("case", ["calm_wind", "smooth_bands"])
def test_default_gradient_is_finite_in_single_precision(case):
    """Bands, denominators and floors stay representable in float32, the precision of most model runs."""
    for names, _, _ in port.routines(CASES[case], **sg.DEFAULT):
        f, grad, u0 = _routine(case, names[0], dtype=jnp.float32, **sg.DEFAULT)
        for k, x in f(u0).items():
            seed = jnp.where(jnp.isfinite(x), 1.0, 0.0).astype(x.dtype)
            assert x.dtype == jnp.float32 or k in ("lpi_env", "srh"), k
            assert k == "omega_sub" or np.isfinite(x).all(), k
            assert all(np.isfinite(g).all() for g in grad(u0, k, seed)), k


def test_lightning_gradient_of_traces_is_finite_in_single_precision():
    """Cloud water of 2e-19 beside as much rimed graupel: their product is close to the smallest float32 number."""
    one, level = jnp.ones(3, jnp.float32), jnp.array([0.0, 1.0, 0.0], jnp.float32)

    def lpi(qc, qi, qg):
        return wt.icon_lpi_column(260.0 * one, jnp.full(4, 10.0, jnp.float32), 500.0 * one, qc, 0.0 * one, qi, 0.0 * one, qg, kstart=0)[0]

    value, slopes = jax.value_and_grad(lpi, (0, 1, 2))(2.0e-19 * level, 1.3e-14 * level, 2.0e-3 * level)
    assert value.dtype == jnp.float32 and value > 0.0
    assert all(np.isfinite(g).all() for g in slopes) and slopes[0][1] > 0.0


def test_smooth_logic_is_icons_outside_the_bands(icon_gaps):
    """The recorded gaps could hide an error of the smooth form.  With bands a million times narrower no random column is inside one,
    and every output is the hard form's up to round-off."""
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--arms", "narrow", "--write")
    for case in RANDOM:
        assert got["flag"]["narrow"][case] == {}
        assert max((max(g.values()) for g in got["gap"]["narrow"][case].values()), default=0.0) < 1e-9, got["gap"]["narrow"][case]


# ------------------------------------------------------------------------------------------ closed forms of the blends
def step(t):
    return t * t * (3.0 - 2.0 * t)


Z_HALF = 500.0 * jnp.arange(24, -1, -1.0)                 # 12 km, layers of 500 m, ground at sea level
Z = 0.5 * (Z_HALF[:-1] + Z_HALF[1:])
ZERO = 0.0 * Z


def close(x, value):
    np.testing.assert_allclose(x, value, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("part", [0.0, 0.3, 0.7, 1.0])
def test_limiter(part):
    """``MAX``, ``MIN`` and a ramp: exact at the limit and from the end of the band on, never beyond the larger one, C1."""
    sw = wt._switches(wt.IconWindThermoDiagConfig())
    lost = 0.01 * (part - part * part * (2.0 - part))         # x - limit - what is left of it, in units of the scale
    x = 5.0 * (1.0 + 0.01 * part)
    np.testing.assert_allclose(wt._max(sw, None, 5.0, x, 5.0), x - 5.0 * lost, rtol=1e-14)
    np.testing.assert_allclose(wt._min(sw, None, -5.0, -x, 5.0), -x + 5.0 * lost, rtol=1e-14)
    np.testing.assert_allclose(wt._ramp(sw, None, jnp.array([0.01 * part, 1.0 - 0.01 * part])),
                               [0.01 * part - lost, 1.0 - 0.01 * part + lost],
                               rtol=1e-12, atol=1e-16)
    a, b = 3.0 * (1.0 + 0.01 * part), 3.0 * (1.0 - 0.01 * part)                  # two states: the band is relative to both
    np.testing.assert_allclose(wt._max(sw, None, b, a), a - 6.0 * lost, rtol=1e-14)
    assert wt._max(sw, None, a, b) == a and wt._max(sw, None, a, a) == a and wt._max(sw, None, 0.0, -1.0) == 0.0
    slope = jax.grad(lambda x: wt._max(sw, None, 5.0, x, 5.0))(x)
    np.testing.assert_allclose(slope, part * (4.0 - 3.0 * part), rtol=0.0, atol=1e-9)


def test_first_value_of_a_maximum_grows_with_slope_one():
    sw = wt._switches(wt.IconWindThermoDiagConfig())
    for new in (-1.0e-30, 0.0, 1.0e-30, 2.0):
        assert jax.value_and_grad(lambda x: wt._larger_magnitude(sw, x, jnp.zeros(())))(new) == (new, 1.0)
        assert jax.value_and_grad(lambda x: wt._max(sw, None, jnp.zeros(()), x))(abs(new)) == (abs(new), 1.0)


def test_a_maximum_of_the_other_sign_can_lower_the_stored_magnitude():
    """KNOWN DIFFERENCE: vorticity 0.0101 1/s of the other sign after 0.01 1/s.  ICON keeps it; at the default the stored value is a mean of
    both, close to 0, and 0.005 1/s takes its place later."""
    mean = 0.01 - 0.0201 * step(0.0001 / 0.000201)
    for config, stored, later in ((HARD, -0.0101, -0.0101), (wt.IconWindThermoDiagConfig(), mean, 0.005)):
        new = wt.icon_vorticity_ctmax(Z_HALF, ZERO - 0.0101, 0.01, config)
        close(new, stored)
        close(wt.icon_vorticity_ctmax(Z_HALF, ZERO + 0.005, new, config), later)


def test_largest_w_after_a_reset_has_no_corner():
    """Stored value 0, one level whose w goes through 0: C1 over 1 cm/s."""
    def largest(x):
        return wt.icon_w_ctmax(Z, jnp.zeros(25).at[15].set(x), 0.0)

    for x, value, slope in ((-0.02, 0.0, 0.0), (0.0, 0.0, 0.0), (0.003, 0.003 * 0.3 * 1.7, 0.3 * (4.0 - 0.9)), (0.01, 0.01, 1.0),
                            (5.0, 5.0, 1.0)):
        np.testing.assert_allclose(jax.value_and_grad(largest)(x), (value, slope), rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize("part", [0.3, 0.7, -1.0])
def test_floors_of_the_denominators(part):
    """ICON's guards against 0/0, 1e-20 kg/kg in the lightning index and a cover of 1e-7 in the overlap: C1 over 1 % below the floor and never
    below the sum (the cover), so the charge stays at most 1 and the index at most w**2.  ``part`` -1: above the floor, exact."""
    def floor(x, limit):
        return max(x, limit) if part < 0.0 else x + (limit - x) * part * (2.0 - part)

    # solid water of 5e-21 kg/kg: graupel 1e-3 times the bridged root at a share of ice of 1.4e-12
    share = 1.0e-3 * 1.4e-15 / (1.0e-3 + 1.4e-15) ** 2
    solid = 1.0e-3 * 0.01 * (share / 1.0e-4) ** 2 * (2.5 - 1.5 * share / 1.0e-4)
    liquid, one = 1.0e-20 * (1.0 - 0.01 * part) - solid, jnp.ones(1)

    def index(change):
        water = (liquid * (1.0 + change) * one, 0.0 * one, 1.4e-15 * one, 0.0 * one, 1.0e-3 * one)
        return wt.icon_lpi_column(260.0 * one, jnp.full(2, 10.0), one, *water, kstart=0)[0]

    close(index(0.0), 200.0 * np.sqrt(liquid * solid) / floor(liquid + solid, 1.0e-20))
    assert max(index(x) for x in np.linspace(-0.05, 0.05, 41)) <= 100.0 * (1.0 + 1e-12)

    sw, middle, low = wt._switches(wt.IconWindThermoDiagConfig()), 1.0e-7 * (1.0 - 0.01 * part), 5.0e-8

    def cover(change):
        return wt._accumulated_cover(sw, jnp.stack([middle * (1.0 + change), low]), jnp.array([1250.0, 500.0]))[0] / 1.0e-7

    overlap, t = low / floor(middle, 1.0e-7), (middle - low) / 0.01
    largest, random = low + (middle - low) * t * (2.0 - t), middle + low - middle * low
    close(cover(0.0), (overlap * largest + (1.0 - overlap) * random) / 1.0e-7)
    for f in (index, cover):
        check_grads(f, (0.0,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-5, rtol=1e-4)
        assert abs(jax.grad(f)(0.0)) > 1e-3


def test_ratio_of_the_sunshine_durations_is_kept_at_night():
    """No clear-sky sunshine yet: the stored ratio, whatever it is within 0..100, does not move call after call, and its slope is 1."""
    def night(ratio):
        return wt.icon_sunshine_duration(0.0, 0.0, ratio, 0.0, 0.0, 0.0, -0.2, 1.0e5, 20.0, 60.0, 1361.0, 120.0, 0.01)[2]

    for ratio in (0.0, 0.5, 99.5, 100.0):
        assert jax.value_and_grad(night)(ratio) == (ratio, 1.0)
    assert night(-3.0) == 0.0 and night(103.0) == 100.0


def test_small_weights_and_thin_layers_in_single_precision():
    """A cover 1e-6 above the limit has the weight 3e-8, which 1 - (1 - weight) loses in float32; two pressures one step of float32 apart
    have the same logarithm there: neither a NaN in the derivative of other layers nor a wrong height inside."""
    f32 = functools.partial(jnp.array, dtype=jnp.float32)
    x = 2.0 ** -20
    slope = jax.grad(lambda c: wt.icon_ceiling(c, f32([11000.0, 1000.0]), f32(0.0), 0))(f32([0.0, 0.5 + x]))[1]
    t, inner = x / (0.01 * (1.0 + x)), 1.0 / (0.01 * (1.0 + x) ** 2)
    np.testing.assert_allclose(slope, -1.0e4 * 6.0 * t * (1.0 - t) * inner, rtol=1e-4)
    tiny = f32([0.0, 2.7e-8])
    assert wt._any(tiny) == wt._lowest(tiny, tiny)[1] == tiny[1]
    pres = f32([65536.0, 65536.0078125, 75000.0, 85000.0, 92500.0, 100000.0])
    temp, z = f32([255.0, 256.0, 265.0, 275.0, 280.0, 285.0]), f32([3501.0, 3500.0, 2400.0, 1400.0, 700.0, 100.0])
    value, slopes = jax.value_and_grad(lambda *a: wt.icon_lapse_rate(*a, z, 7.0e4, 8.0e4), (0, 1))(temp, pres)
    np.testing.assert_allclose(value, wt.icon_lapse_rate(temp, pres, z, 7.0e4, 8.0e4, HARD), rtol=1e-5)
    assert all(np.isfinite(s).all() and np.abs(s).max() > 0.0 for s in slopes)
    np.testing.assert_allclose(wt.icon_lapse_rate(temp, pres, z, pres[1], 7.5e4), 9.0 / -1100.0, rtol=1e-5)            # in the thin layer itself
    # just below it: 1 % of the next layer would continue the gradient of the thin one 12000 times its thickness downwards
    np.testing.assert_allclose(wt.icon_lapse_rate(temp, pres, z, 65584.0, 7.5e4), 9.0 / -1100.0, rtol=1e-5)
    pres = f32([0.0005, 0.002, 65536.0, 75000.0, 85000.0, 92500.0])            # a pressure 1e8 times smaller than that of an unused layer
    z = f32([60000.0, 50000.0, 3500.0, 2400.0, 1400.0, 700.0])
    value, slopes = jax.value_and_grad(lambda *a: wt.icon_lapse_rate(*a, z, 0.001, 7.0e4), (0, 1))(temp, pres)
    part = np.log(70000.0 / 65536.0) / np.log(75000.0 / 65536.0)
    np.testing.assert_allclose(value, (255.5 - (265.0 + 10.0 * part)) / (55000.0 - (3500.0 - 1100.0 * part)), rtol=1e-5)
    assert all(np.isfinite(s).all() for s in slopes)


def test_slope_at_a_cover_of_zero():
    """A cover cannot be negative: at 0 the derivative is the one towards positive values, in the lowest layer and in one above it."""
    config = wt.IconWindThermoDiagConfig(itune_ceiling_diag=2)
    cover = ZERO.at[8].set(0.505)
    slope = jax.grad(lambda c: wt.icon_ceiling(c, Z, 0.0, 0, config))(cover)
    for k in (23, 15):
        forward = (wt.icon_ceiling(cover.at[k].set(1.0e-8), Z, 0.0, 0, config) - wt.icon_ceiling(cover, Z, 0.0, 0, config)) / 1.0e-8
        assert abs(forward) > 1.0e3
        np.testing.assert_allclose(slope[k], forward, rtol=1e-4)


def test_equal_zeros_have_one_derivative():
    """Two humidities of 0, and stored durations of 0 beside an updraft: the slope in both together is the sum of the two slopes, as a
    derivative demands.  A band relative to the two numbers would have no width there."""
    def visibility(q):
        qv = ZERO.at[-2:].set(q)
        return wt.icon_visibility(300.0 + ZERO, 9.0e4 + ZERO, qv, ZERO, ZERO, ZERO, ZERO, None, 1.0 + ZERO, ZERO, ZERO, 0.5)

    w = jnp.zeros((1, 25)).at[0, 5].set(11.0)

    def duration(stored):
        """Of the cell itself, then of its three neighbours."""
        return wt.icon_updraft_duration(w, stored[:1], jnp.array([False]), stored[None, 1:], jnp.zeros((1, 3), bool), 20.0)[0][0]

    for f, n, eps in ((visibility, 2, 1.0e-9), (duration, 4, 1.0e-6)):
        slope = np.asarray(jax.grad(f)(jnp.zeros(n)))
        for direction in (*np.eye(n), np.ones(n)):
            forward = (f(eps * jnp.asarray(direction)) - f(jnp.zeros(n))) / eps
            # of the size of the slope: along the second argument alone only the curvature of the band is left of it
            np.testing.assert_allclose(slope @ direction, forward, rtol=0.0, atol=1e-3 * np.linalg.norm(slope))


def test_heights_of_the_inversion_search_are_exact():
    """ICON looks above 100 m: an inversion whose lower level lies at 101 m counts fully, although a second one follows above it."""
    z = jnp.concatenate([301.0 + 200.0 * jnp.arange(12.0, -1.0, -1.0), jnp.array([101.0, 60.0, 20.0])])[None]
    z_half = jnp.concatenate([z[:, :1] + 100.0, 0.5 * (z[:, 1:] + z[:, :-1]), 0.0 * z[:, :1]], axis=1)
    theta, zero, one = 300.0 + 40.0 * (z > 200.0) + 60.0 * (z > 1200.0), 0.0 * z, jnp.ones_like(z)
    height, base = wt.icon_inversion_height(z, z_half, zero, theta, one, 0)
    assert height[0] == z_half[0, 13] == 201.0 and base[0] == z_half[0, 15]
    args = (util.IconNwpUtilPhysConfig(), z, z_half[:, -1], zero, theta, one)
    np.testing.assert_allclose([util.inversion_level_weights(*args, exact_heights=exact)[0][0, 13] for exact in (True, False)],
                               [1.0, step(1.0 / 2.01)], rtol=1e-12)


def test_traces_fade_with_slope_zero():
    """x**b with b < 1 has an infinite slope at 0."""
    sw = wt._switches(wt.IconWindThermoDiagConfig())
    for exponent in (None, 0.75, 0.4):
        f = lambda x, b=exponent: wt._present(sw, x, 1000.0, b)  # noqa: E731
        power = 1.0 if exponent is None else exponent
        assert jax.value_and_grad(f)(0.0) == (0.0, 0.0)
        close(f(0.3e-6), step(0.3) * 0.3e-6 ** power)
        close(f(1.0e-6), 1.0e-6 ** power)


def test_lowest_level_of_partly_true_tests():
    test = jnp.array([[1.0, 0.5, 0.25, 0.0], [0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    x = jnp.array([40.0, 30.0, 20.0, 10.0])
    mean, found = wt._lowest(test, x)
    close(found[:2], [1.0, 0.2])
    close(mean[:2], [0.25 * 20.0 + 0.375 * 30.0 + 0.375 * 40.0, 30.0])
    assert found[2] == 0.0
    close(wt._any(jnp.array([[1.0, 0.5], [0.5, 0.2], [0.0, 0.0]])), [1.0, 0.6, 0.0])


@pytest.mark.parametrize("part", [0.3, 0.7])
def test_ceiling_of_a_partly_counted_layer(part):
    """Variant 1: the layer at the limit counts with the weight s, the rest goes to the next cloud above it or to ICON's height
    without a cloud base."""
    half, s = 0.5 * (1.0 + 0.01 * part) / (1.0 - 0.01 * part), step(part)
    for other, above in ((0.0, Z[0]), (0.9, Z[8])):
        cover = ZERO.at[jnp.array([8, 15])].set(jnp.array([other, half]))
        close(wt.icon_ceiling(cover, Z, 0.0, 0), s * Z[15] + (1.0 - s) * above)
        assert wt.icon_ceiling(cover, Z, 0.0, 0, HARD) == Z[15]


@pytest.mark.parametrize("part", [0.3, 0.7])
def test_lightning_index_of_a_partly_counted_layer(part):
    """All water charged: w**2 of the levels that count.  A single level just above 0 C counts with its weight, although a mean over
    this level alone would be w**2 for any weight."""
    q, s = jnp.full(24, 2.0e-3), 1.0 - step(part)
    temp = jnp.where(jnp.arange(24) == 12, constants.T_freeze + 0.1 * part, 300.0)
    lpi, updraft = wt.icon_lpi_column(temp, jnp.full(25, 4.0), jnp.full(24, 500.0), q, ZERO, q, q, q, kstart=0)
    close(lpi, 16.0 * s)
    close(updraft, s)
    close(wt.icon_lpi_environment(7.0, 0.5 * (1.0 - 0.01 * part) / (1.0 + 0.01 * part)), 7.0 * s)
    assert wt.icon_lpi_environment(7.0, 0.6, HARD) == 7.0 and wt.icon_lpi_environment(7.0, 0.4, HARD) == 0.0


def test_negative_liquid_water_adds_no_lightning():
    """ICON takes the root of a negative number: NaN.  At the default the level adds nothing, and the derivatives are finite."""
    q, temp = jnp.full(24, 2.0e-3), jnp.full(24, 260.0)

    def index(qc, config=wt.IconWindThermoDiagConfig()):
        return wt.icon_lpi_column(temp, jnp.full(25, 4.0), jnp.full(24, 500.0), qc, ZERO, q, q, q, kstart=0, config=config)[0]

    qc = q.at[:12].set(-1.0e-9)
    assert np.isnan(index(qc, HARD))
    close(index(qc), 8.0)
    assert np.isfinite(jax.grad(index)(qc)).all()


def test_updraft_duration_of_a_partial_updraft():
    w = jnp.zeros((1, 25)).at[0, 5].set(10.0 * (1.0 - 0.003) / (1.0 + 0.003))
    s, none = 1.0 - step(0.3), jnp.zeros((1, 3))
    duration, now = wt.icon_updraft_duration(w, jnp.array([40.0]), jnp.array([False]), none, none > 0.0, 22.5)
    close(now, s)
    close(duration, s * 62.0)
    duration, _ = wt.icon_updraft_duration(0.0 * w, jnp.array([40.0]), now, none, none > 0.0, 22.5)         # the weight is handed on
    close(duration, s * 62.0)


def test_storm_motion_without_shear():
    """ICON: NaN.  At the default the storm moves with the mean wind; with a weak shear the 7.5 m/s to its right fade in."""
    level = jnp.arange(24)                                    # no shear between the lowest layer and the one below 6 km
    u, v = 5.0 + jnp.where(level == 20, 6.0, 0.0), jnp.where(level == 19, 12.0, 0.0)
    args = ((3000.0,), 6000.0, 250.0, 5750.0, 500.0)
    assert np.isnan(wt.icon_storm_relative_helicity(Z_HALF, Z, u, v, *args, HARD)[0])

    def gradient(f):                                          # over the levels above and below, one-sided at the ground
        return np.append(np.asarray(f[17:22] - f[19:24]) / 1000.0, (f[22] - f[23]) / 500.0)

    du, dv, low = gradient(u), gradient(v), slice(18, None)
    by_hand = 500.0 * ((np.asarray(v)[low] - 1.0) * du - (np.asarray(u)[low] - 5.5) * dv).sum()      # mean wind (5.5, 1)
    calm = wt.icon_storm_relative_helicity(Z_HALF, Z, u, v, *args)[0]
    close(calm, by_hand)
    weak = wt.icon_storm_relative_helicity(Z_HALF, Z, u + jnp.where(level == 12, 0.003, 0.0), v, *args)[0]
    close(weak - calm, 500.0 * (7.5 * step(0.3) * du + 0.003 / 12.0 * dv).sum())


@pytest.mark.parametrize("case", (*RANDOM, "thresholds", "smooth_bands"))
def test_the_base_of_the_entrainment_zone_is_not_above_the_inversion(case):
    """Both heights are means over the same inversions.  With the weights of every search, also those that find no inversion, the base
    of a partly found inversion would move up to the end of the search."""
    out = port.port_arrays(CASES[case], True, **sg.DEFAULT)
    found = out["inv_height"] != wt.NO_INVERSION
    np.testing.assert_array_equal(found, out["low_ent_zone"] != wt.NO_INVERSION)
    assert (out["low_ent_zone"][found] <= out["inv_height"][found]).all()


def test_weights_of_the_base_given_an_inversion():
    """Neutral air with one inversion whose strength is inside the band: weight s.  The marginal weights of the base sum to 1, those of
    ``inversion_only`` to s, on the level below the inversion."""
    limit = util._LAPSE_LIM
    z_half = 200.0 * jnp.arange(16, -1, -1.0)[None]
    z = 0.5 * (z_half[:, 1:] + z_half[:, :-1])
    config, s = util.IconNwpUtilPhysConfig(), step(0.3)
    theta = 300.0 + jnp.where(jnp.arange(16) <= 10, 200.0 * limit * (1.0 + 0.003) / (1.0 - 0.003), 0.0)[None]
    args = (config, z, z_half[:, -1], 0.0 * z, theta, jnp.ones_like(z))
    inversion, marginal = util.inversion_level_weights(*args)
    same, base = util.inversion_level_weights(*args, inversion_only=True)
    np.testing.assert_array_equal(inversion, same)
    close(inversion[0, 11], s)
    close(jnp.stack([marginal.sum(), base.sum(), base[0, 11]]), [1.0, s, s])


def test_derivatives_of_the_routines_without_a_switch():
    """omega = -rho g w is linear in w and in rho, the wind shear in the wind; the height of the shallow convection is one level's."""
    w, rho, one = jnp.linspace(-3.0, 5.0, 25), jnp.linspace(0.3, 1.2, 24), jnp.ones(24)
    close(jax.jvp(wt.icon_omega, (w, rho), (jnp.ones(25), ZERO))[1], -constants.g_icon * rho)
    close(jax.jvp(wt.icon_omega, (w, rho), (0.0 * w, one))[1], -constants.g_icon * 0.5 * (w[1:] + w[:-1]))
    shear = jax.jvp(lambda u: wt.icon_wind_shear(Z, 0.0, u, (100.0, 1000.0, 6000.0, 11750.0)), (jnp.sin(Z),), (Z,))[1]
    close(shear, [0.0, 750.0, 5750.0, 0.0])   # of the field z itself: height above the lowest level (250 m)
    for ktype, slope in ((2, 1.0), (1, 0.0)):
        np.testing.assert_array_equal(jax.grad(wt.icon_shallow_convection_height)(Z, 7, ktype), slope * (jnp.arange(24) == 7))


def test_sun_in_the_zenith_and_below_the_horizon():
    """asin has an infinite slope at 1 and -1; the sine of the elevation is the cosine of the zenith angle."""
    def clear(mu):
        return wt.icon_sunshine_duration(0.0, 0.0, 0.0, 900.0, 0.0, 0.0, mu, 1.0e5, 20.0, 60.0, 1361.0, 900.0, 600.0)[1]
    for mu in (1.0, 0.9, -1.0):
        value, slope = jax.value_and_grad(clear)(mu)
        assert np.isfinite(value) and np.isfinite(slope) and (value > 0.0) == (mu > 0.0)
    np.testing.assert_allclose(clear(1.0), clear(1.0 - 1.0e-12), rtol=1e-9)


def test_other_schemes_keep_their_own_compare_port():
    assert sg.port is port and sys.modules.get("compare_port") is not port
