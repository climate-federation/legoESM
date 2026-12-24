"""ICON's Tegen / CAMS aerosol input to radiation: RULE 5 tests of the smooth default, three per switch.

Switches: ``icon_tegen_aerosol._SWITCHES`` (eight MIN / MAX on model state, and the corners of the CAMS interpolation).

* HARD LIMIT: all widths 0 is bitwise ICON (test_icon_tegen_aerosol_oracle.py).
* GAP: each switch alone and all together, per banked case, column and aerosol type, stored in
  icon_tegen_aerosol_smooth_gaps.json (``port/smooth_gaps.py``, which also requires the un-jitted port to give the bits
  of the jitted one).
* GRADIENT: ``check_grads`` through the kernel at the default, at a point inside the band of the switch, where the hard
  form has another derivative.

Beside them: the derivative with respect to every input that is model state, against finite differences and finite on
the banked columns without a NaN.
"""
import importlib.util
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig, icon_cloud_cover_constants
from legoesm.atmosphere.physics.microphysics.icon_switches import tetens_vapor_pressure
from legoesm.atmosphere.physics.radiation import icon_tegen_aerosol as ita

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_tegen_aerosol_optics"
GAPS = json.loads(Path(__file__).with_name("icon_tegen_aerosol_smooth_gaps.json").read_text())
Config = ita.IconTegenAerosolConfig
HARD = ita.ICON_TEGEN_AEROSOL_HARD_LIMIT
WIDTH = 0.01

_spec = importlib.util.spec_from_file_location("tegen_fixtures", PV / "fixtures.py")
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)
STATE = ("temp", "pres", "pres_ifc", "qv", "aer_mo1", "aer_mo2", "pref_aerdis", "dpres_mc", "aerosol")
CAMS_STATE = ("pres", "pres_sfc", "cams_pres", "cams")


def test_default_widths():
    assert {f: getattr(Config(), f) for f in HARD} == dict.fromkeys(HARD, WIDTH)
    assert set(HARD) == set(ita._SWITCHES.values()) and not any(HARD.values())
    assert {s: f for s, f in ita._SWITCHES.items() if f != "limiter_rel_width"} == {
        "stability_floor": "positive_part_rel_width", "tropopause": "positive_part_rel_width",
        "cams_level": "level_rel_width"}


@pytest.mark.parametrize("arm", [*ita._SWITCHES, "all_default"])
def test_gap_to_icon_per_column_is_the_recorded_one(icon_gaps, arm):
    measured, recorded = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked")[arm], GAPS[arm]
    assert measured.keys() == recorded.keys()
    assert any(gap for case in recorded.values() for gap in case.values())
    for case, quantities in measured.items():
        assert quantities.keys() == recorded[case].keys()
        for quantity, gap in quantities.items():
            icon_gaps.check(gap, recorded[case][quantity])


# --- gradient inside the band of every switch ---
# Each point is a function of u whose switch argument moves by u times the width of the band.
PRES_IFC = np.linspace(1.0e4, 1.0e5, 7)
PRES = 0.5 * (PRES_IFC[1:] + PRES_IFC[:-1])


def _tegen(aerosol_type, *, level=None, anthro=0, **changes):
    """Optical depth of one type (one level or the column) of a 6-level column at 45 N; ``changes`` = functions of u."""
    aod = jnp.full(5, 0.1)
    base = dict(temp=jnp.full(6, 280.0), pres=jnp.asarray(PRES), pres_ifc=jnp.asarray(PRES_IFC), qv=jnp.zeros(6),
                aer_mo1=aod, aer_mo2=aod, pref_aerdis=jnp.asarray(1.0e5), latitude=jnp.asarray(0.25 * math.pi),
                dpres_mc=jnp.diff(PRES_IFC), k850=jnp.asarray(4))

    def f(u, widths):
        column = {**base, **{k: change(u, base[k]) for k, change in changes.items()}}
        out = ita.nwp_aerosol_tegen(**{k: v[None] for k, v in column.items()}, time_weight=0.0, aerosol=aod[None],
                                    aercl=aod[None], config=Config(i2daero_anthro=anthro, **widths))
        layers = out.zaeq[aerosol_type][0]
        return jnp.sum(layers) if level is None else layers[level]
    return f


ORGANICS, SEA_SALT, BLACK_CARBON = 0, 1, 3


def _stability(target):
    """Temperatures for which dT/dz + g/cp between levels 3 and 4 (k850 = 4, nlev - 1 = 5) is ``target(u)``."""
    def change(u, temp):
        dz_per_t = -constants.R_d_icon / constants.g_icon * (PRES[3] - PRES[4]) / (PRES[3] + PRES[4])
        x = (target(u) - constants.g_icon / constants.c_pd) * dz_per_t
        return temp.at[3].set(temp[4] * (1.0 + x) / (1.0 - x))
    return change


def _humidity(rh):
    def change(u, qv):
        c = icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=1))
        e = rh(u) * tetens_vapor_pressure(jnp.exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], 280.0)
        return qv.at[2].set(c["rdv"] * e / (PRES[2] - c["one_m_rdv"] * e))
    return change


def _growth_cap():
    """Relative humidity at which the growth polynomial is 0.2 band widths above its cap 2, and its slope there."""
    a = np.asarray(ita._RH_CUBIC) - [0.0, 0.0, 0.0, 2.0 * (1.0 + 0.2 * WIDTH)]
    rh = next(r.real for r in np.roots(a) if abs(r.imag) < 1e-12 and 0.0 < r.real < 1.0)
    return rh, np.polyval(np.polyder(a), rh)


def _background():
    """Organics optical depth 0.2 band widths below the background in layer 2."""
    def at(aod):
        return float(_tegen(ORGANICS, level=2, aer_mo1=lambda u, x: x.at[1].set(aod))(0.0, HARD))
    scale = at(0.0) / at(1.0)
    return lambda u, x: x.at[1].set(scale * (1.0 + (u - 0.2) * WIDTH))


def _strato(x):
    """Pressure of level 0 for which the stratosphere factor before its limits is ``x(u)`` (45 N: 200 hPa)."""
    return lambda u, pres: pres.at[0].set(2.0e4 * (1.0 - 0.1 * x(u)))


CAMS_PRES = np.linspace(2.0e3, 9.9e4, 21)
CAMS = 1e-8 * np.random.default_rng(1).uniform(1.0, 5.0, 21)
RESCALE = 9.0e4 / (CAMS_PRES[-1] / (0.5 * ita._CAMS_HALF_SIGMA[21]))
CAMS_HALF_BAND = 0.5 * WIDTH * (CAMS_PRES[1] - CAMS_PRES[0]) * RESCALE


def _cams(level, where):
    """Mixing ratio at ``where + u`` band half-widths below CAMS level ``level``."""
    def f(u, widths):
        pres = CAMS_PRES[level] * RESCALE + (where + u) * CAMS_HALF_BAND
        return ita.vinterp_cams(jnp.reshape(pres, (1, 1)), jnp.asarray([9.0e4]), jnp.asarray(CAMS_PRES)[None],
                                jnp.asarray(CAMS)[None], config=Config(**widths))[0, 0]
    return f


_RH0, _SLOPE0 = _growth_cap()
POINTS = {
    "reference_pressure": _tegen(SEA_SALT, pref_aerdis=lambda u, x: 0.95 * x * (1.0 + (u - 0.2) * WIDTH)),
    "stability_floor": _tegen(BLACK_CARBON, temp=_stability(lambda u: 0.015 * WIDTH * (0.1 + u))),
    "stability_cap": _tegen(BLACK_CARBON, temp=_stability(lambda u: 0.015 * (1.0 + (0.2 + u) * WIDTH))),
    "saturation": _tegen(BLACK_CARBON, level=2, anthro=1, qv=_humidity(lambda u: 1.0 + (0.2 + u) * WIDTH)),
    "growth_cap": _tegen(BLACK_CARBON, level=2, anthro=1, qv=_humidity(lambda u: _RH0 + 2.0 * WIDTH * u / _SLOPE0)),
    "background": _tegen(ORGANICS, level=2, aer_mo1=_background()),
    "tropopause": _tegen(SEA_SALT, level=0, pres=_strato(lambda u: (0.1 + u) * WIDTH)),
    "stratosphere": _tegen(SEA_SALT, level=0, pres=_strato(lambda u: 1.0 + (0.2 + u) * WIDTH)),
    "cams_level:first": _cams(0, -0.3), "cams_level:inner": _cams(9, 0.3), "cams_level:last": _cams(20, 0.3),
}


@pytest.mark.parametrize("name", POINTS)
def test_gradient_inside_the_band_at_the_default(name):
    f, field = POINTS[name], ita._SWITCHES[name.split(":")[0]]
    zero = jnp.asarray(0.0)
    default = dict.fromkeys(HARD, WIDTH)
    slope = float(jax.grad(f)(zero, default))
    hard_slope = float(jax.grad(f)(zero, {**default, field: 0.0}))
    assert math.isfinite(slope) and slope != 0.0
    assert abs(slope - hard_slope) > 0.1 * abs(slope)
    check_grads(lambda u: f(u, default) / slope, (zero,), order=1, modes=("fwd", "rev"), eps=1e-4, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", POINTS)
def test_gap_grows_with_the_width(name):
    f, field = POINTS[name], ita._SWITCHES[name.split(":")[0]]
    hard, narrow, wide = (float(f(jnp.asarray(0.0), {**HARD, field: w})) for w in (0.0, WIDTH, 2.0 * WIDTH))
    assert abs(wide - hard) > 1.05 * abs(narrow - hard) > 0.0


def test_every_switch_has_a_gradient_point():
    assert {name.split(":")[0] for name in POINTS} == set(ita._SWITCHES)


# --- the whole bank at the default ---
def _banked(case):
    with np.load(PV / "banked" / f"{case}.npz") as z:
        return {k[3:]: z[k] for k in z.files if k.startswith("in_")}


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("case", [c for c in fixtures.CASES if c.startswith("tegen_")])
def test_optical_depths_and_all_derivatives_are_finite(case, dtype):
    """Includes the column with k850 = nlev - 1, where ICON divides 0 by 0."""
    fx = _banked(case)
    if case == "tegen_nan_probe":
        keep = [i for i, label in enumerate(fx["label"]) if not label.startswith("nan:")]
        assert "k850=nlev-1" in fx["label"][keep]
        fx = {k: v[keep] if np.ndim(v) else v for k, v in fx.items()}
    config = Config(**{k: int(fx[k]) for k in ("i2daero_dust", "i2daero_seas", "i2daero_anthro", "itype_satpres")})
    rest = dict(latitude=jnp.asarray(fx["latitude"], dtype), k850=jnp.asarray(fx["k850"]),
                time_weight=jnp.asarray(fx["time_weight"], dtype),
                aercl=jnp.asarray(fx["aercl"], dtype))

    @jax.jit
    def run(state):
        zaeq, pullback = jax.vjp(lambda s: ita.nwp_aerosol_tegen(**s, **rest, config=config).zaeq, state)
        return zaeq, pullback(tuple(jnp.ones_like(z) for z in zaeq))[0]

    zaeq, grad = run({k: jnp.asarray(fx[k], dtype) for k in STATE})
    for x in zaeq:
        assert x.dtype == dtype
        assert np.isfinite(np.asarray(x)).all() and np.all(np.asarray(x) >= 0.0)
    for k, g in grad.items():
        assert g.dtype == dtype
        assert np.isfinite(np.asarray(g)).all(), k


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("nk", [21, 60, 137])
def test_cams_values_stay_in_range_and_derivatives_are_finite(nk, dtype):
    fx = _banked(f"vinterp_{nk}")
    args = [jnp.asarray(fx[k], dtype) for k in CAMS_STATE]
    out, pullback = jax.vjp(jax.jit(ita.vinterp_cams), *args)
    assert out.dtype == dtype
    for g in pullback(jnp.ones_like(out)):
        assert g.dtype == dtype and np.isfinite(np.asarray(g)).all()
    rescale = fx["pres_sfc"] / (fx["cams_pres"][:, -1] / (0.5 * ita._CAMS_HALF_SIGMA[nk]))
    scaled = np.asarray(out) * rescale[:, None]
    low, high = fx["cams"].min(axis=1, keepdims=True), fx["cams"].max(axis=1, keepdims=True)
    rounding = 10.0 * jnp.finfo(dtype).eps * high
    assert np.all(scaled <= high + rounding) and np.all(scaled >= low - rounding)


def _layer_values(kernel, fx, config):
    """Every layer value of a case as one vector, as a function of its state inputs."""
    if kernel == "vinterp":
        return lambda state: ita.vinterp_cams(*(state[k] for k in CAMS_STATE), config=config).ravel()
    rest = {k: jnp.asarray(fx[k]) for k in ("latitude", "k850", "time_weight", "aercl")}
    return lambda state: jnp.stack(ita.nwp_aerosol_tegen(**state, **rest, config=config).zaeq).ravel()


@pytest.mark.parametrize(("kernel", "name"), [*(("tegen", k) for k in STATE), *(("vinterp", k) for k in CAMS_STATE)])
def test_derivative_with_respect_to_every_state_input(kernel, name):
    """One input of a banked case changes by random relative amounts (dust, organics, black carbon and sulphate are
    prognostic, sea salt is the climatology); the weighted sum of all layer values follows as finite differences say."""
    fx = _banked("tegen_101" if kernel == "tegen" else "vinterp_21")
    config = Config(i2daero_dust=1, i2daero_anthro=1) if kernel == "tegen" else Config()
    values = _layer_values(kernel, fx, config)
    # the bank holds NaN in the aerosol slot that ICON overwrites (sea salt)
    state = {k: jnp.nan_to_num(jnp.asarray(fx[k])) for k in (STATE if kernel == "tegen" else CAMS_STATE)}
    rng = np.random.default_rng(3)
    change = jnp.asarray(rng.uniform(-1.0, 1.0, np.shape(fx[name])))
    out = values(state)
    weight = jnp.asarray(rng.uniform(0.5, 1.5, out.shape)) / jnp.max(out)

    def f(u):
        return jnp.sum(weight * values({**state, name: state[name] * (1.0 + u * change)}))

    zero = jnp.asarray(0.0)
    slope = float(jax.grad(f)(zero))
    assert math.isfinite(slope) and slope != 0.0
    check_grads(lambda u: f(u) / slope, (zero,), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-5, atol=1e-5)


def test_dry_air_near_the_mesopause_has_finite_derivatives_in_single_precision():
    """At 95 K the square of the saturation pressure is below the normal float32 range."""
    fx = _banked("tegen_001")
    state = {k: jnp.asarray(fx[k], jnp.float32) for k in STATE}
    state["temp"], state["qv"] = state["temp"].at[:, 0].set(95.0), state["qv"].at[:, 0].set(0.0)
    fx = {k: v.astype(np.float32) if np.asarray(v).dtype == np.float64 else v for k, v in fx.items() if k != "label"}
    values = _layer_values("tegen", fx, Config(i2daero_anthro=1))
    grad = jax.grad(lambda s: jnp.sum(values(s)))(state)
    for k, g in grad.items():
        assert g.dtype == jnp.float32 and np.isfinite(np.asarray(g)).all(), k


@pytest.mark.parametrize("level", [0, 9, 20])
def test_cams_slope_is_continuous_at_a_level(level):
    """At a CAMS level the slope is the mean of the slopes on its two sides (0 beyond the first and the last level); at
    the ends of the arc it is theirs."""
    slopes = np.pad(np.diff(CAMS) / np.diff(CAMS_PRES) * CAMS_HALF_BAND / (RESCALE * RESCALE), 1)
    above, below = slopes[level:level + 2]
    default = dict.fromkeys(HARD, WIDTH)

    def slope(where):
        return float(jax.grad(_cams(level, where))(jnp.asarray(0.0), default))

    np.testing.assert_allclose([slope(w) for w in (-1.0 - 1e-6, -1.0 + 1e-6, 0.0, 1.0 - 1e-6, 1.0 + 1e-6)],
                               [above, above, 0.5 * (above + below), below, below],
                               rtol=0.0, atol=1e-4 * max(abs(above), abs(below)))


def test_nan_inputs_give_nan_at_the_default():
    """ICON hides some of them (oracle test, hard limit); the default does not."""
    fx = _banked("vinterp_nan_probe")
    out = np.asarray(ita.vinterp_cams(*(jnp.asarray(fx[k]) for k in CAMS_STATE)))
    count = dict(zip(fx["label"], np.isnan(out).sum(axis=1), strict=True))
    assert count["random"] == 0 and count["nan:pres(4)"] == 1
    assert count["nan:pres_sfc"] == count["nan:cams_pres(nk)"] == out.shape[1]
    assert count["nan:cams_pres(9)"] > 0 and count["nan:cams(9)"] > 0
    fx = _banked("tegen_nan_probe")
    out = ita.nwp_aerosol_tegen(**{k: jnp.asarray(fx[k]) for k in (*STATE, "latitude", "k850", "aercl")},
                                time_weight=fx["time_weight"], config=Config(i2daero_anthro=1))
    column = {label: i for i, label in enumerate(fx["label"])}
    assert np.isnan(np.asarray(out.zaeq[BLACK_CARBON])[column["nan:temp(k850)"]]).all()
    for label in ("nan:temp(8)", "nan:qv(8)"):
        assert np.flatnonzero(np.isnan(np.asarray(out.zaeq[BLACK_CARBON])[column[label]])).tolist() == [8]


def test_gradients_of_the_kernels_without_switches():
    """Column sum, band product and dust factor (latitude and longitude are not state, its strength is a parameter)."""
    rng = np.random.default_rng(2)
    check = dict(order=1, modes=("fwd", "rev"), rtol=1e-6, atol=1e-6)
    check_grads(ita.calc_aod550_kinne, (jnp.asarray(rng.uniform(size=(2, 5))),), **check)
    check_grads(lambda lw, sw: ita.init_aerosol_props_tegen_ecrad(lw, sw, l_rrtm_gas_model=False),
                (jnp.asarray(rng.uniform(size=(16, 3))), jnp.asarray(rng.uniform(size=(14, 2)))), **check)
    sahara = jnp.asarray([0.3]), jnp.asarray([0.2])

    def dust(strength):
        return ita.tune_dust(*sahara, config=Config(tune_dust_abs=strength))

    check_grads(dust, (jnp.asarray(0.5),), **check)
    assert float(jax.jvp(dust, (jnp.asarray(0.5),), (jnp.asarray(1.0),))[1][0, 0]) > 1.0


@pytest.mark.parametrize("field", HARD)
@pytest.mark.parametrize("width", [-0.01, 1.01, float("nan"), True, False])
def test_illegal_widths_are_refused(field, width):
    levels = jnp.ones((1, 21))
    with pytest.raises(ValueError, match=field):
        ita.vinterp_cams(jnp.ones((1, 3)), jnp.ones(1), levels, levels, config=Config(**{field: width}))
