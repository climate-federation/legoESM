"""ICON's prognostic 2-D aerosol (atmosphere/physics/microphysics/icon_aerosol_2d.py): RULE 5 tests of the smooth default.

Switches: ``icon_aerosol_2d._SWITCHES``, the MAX and MIN on traced values.  Three tests each:

* HARD LIMIT: all widths 0 is ICON bitwise (test_icon_aerosol_2d_oracle.py).
* GAP: each switch alone and all together per banked case, column and species, and each switch at five positions inside its
  band, stored in icon_aerosol_2d_smooth_gaps.json (``port/smooth_gaps.py``, which also requires the un-jitted port to give
  the bits of the jitted one).
* GRADIENT: ``check_grads`` through the whole routine at the default, in the middle of the band of the switch.

Beside them: the derivative with respect to every input, against finite differences and finite on the banked columns; values
outside the masks; NaN inputs; the bounds the smooth forms keep.
"""
import contextlib
import importlib.util
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.physics.microphysics import icon_aerosol_2d as ia

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_2d_aerosol_sources"
FIX, GAPS_PY = PV / "banked", PV / "port" / "smooth_gaps.py"
GAPS = json.loads(Path(__file__).with_name("icon_aerosol_2d_smooth_gaps.json").read_text())
HARD = ia.ICON_AEROSOL_2D_HARD_LIMIT
DEFAULT = {k: getattr(ia.IconAerosol2DConfig(), k) for k in HARD}

_spec = importlib.util.spec_from_file_location("nwp_2d_aerosol_sources_smooth_gaps", GAPS_PY)
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp


# ---------------------------------------------------------------- widths and gaps
def test_widths():
    assert DEFAULT == {"limiter_rel_width": 0.01, "positive_part_rel_width": 0.01} == dict.fromkeys(HARD, sg.WIDTH)
    assert set(ia._SWITCHES.values()) == set(HARD) and not any(HARD.values())
    for field in HARD:
        for bad in (-0.01, 1.01, float("nan"), True):
            with pytest.raises(ValueError, match=field):
                ia.calc_hsnow_fac(ia.IconAerosol2DConfig(**{field: bad}), 0.0)


def test_every_switch_is_measured():
    assert {p.split(":")[0] for p in sg.POINTS} == set(ia._SWITCHES) == set().union(*map(sg.switches_of, sg.CASES))
    assert set(GAPS["bank"]) == {*ia._SWITCHES, "all"} and set(GAPS["bank"]["all"]) == set(sg.CASES)
    assert GAPS["planted"].keys() == sg.POINTS.keys()


@pytest.mark.parametrize("arm", [*ia._SWITCHES, "all"])
def test_gap_of_every_banked_column_is_the_recorded_one(icon_gaps, arm):
    now, recorded = icon_gaps.measure(GAPS_PY, FIX)["bank"][arm], GAPS["bank"][arm]
    assert now.keys() == recorded.keys()
    for case, outputs in recorded.items():
        assert now[case].keys() == outputs.keys(), case
        for name, gap in outputs.items():
            icon_gaps.check(now[case][name], gap)


@pytest.mark.parametrize("point", sg.POINTS)
def test_gap_inside_the_band_is_the_recorded_one(icon_gaps, point):
    now = icon_gaps.measure(GAPS_PY, FIX)["planted"][point]
    assert all(GAPS["planted"][point])
    np.testing.assert_allclose(now, GAPS["planted"][point], rtol=1e-6, atol=1e-12)


def test_recorded_gaps_are_those_of_the_formulas():
    """The shape written down independently of the port, for the switches whose result is proportional to their MAX or MIN.
    At ``t`` of the band MAX(0, x) is ``x t (2 - t)``; at ``a - b = s w (a + b)`` MAX and MIN(a, b) are ``w (a + b) (1/2 -
    |s|)**2 / 2`` beyond their hard value ``(a + b) (1 +- |s| w) / 2``."""
    t, w = np.array(sg.POSITIONS), sg.WIDTH
    s = np.abs(t - 0.5)
    formula = {**dict.fromkeys(("dust_threshold", "snow", "fire", "diffusion"), -(1.0 - t) ** 2),
               **dict.fromkeys(("nucleation", "floor"), w * (0.5 - s) ** 2 / (1.0 + s * w)),
               **dict.fromkeys(("present_sulphate", "supersaturation", "emission_cap"), -w * (0.5 - s) ** 2 / (1.0 - s * w))}
    checked = [p for p in sg.POINTS if p.split(":")[0] in formula]
    assert set(sg.POINTS) - set(checked) == {"soil_moisture", "transfer_coefficient", "critical_level"}
    for p in checked:
        np.testing.assert_allclose(GAPS["planted"][p], formula[p.split(":")[0]], rtol=0.0, atol=1e-10, err_msg=p)


@pytest.mark.parametrize("point", sg.POINTS)
def test_the_width_field_sets_the_band(monkeypatch, point):
    """The field of the switch alone turns it hard, and a band twice as wide moves the result further."""
    def middle(width):
        fields = {**DEFAULT, ia._SWITCHES[point.split(":")[0]]: width}
        monkeypatch.setattr(sg, "CFG", ia.IconAerosol2DConfig(i2daero_dust=1, i2daero_seas=1, i2daero_anthro=1, **fields))
        return float(sg.POINTS[point](jnp.asarray(0.5)))
    hard, narrow, wide = map(middle, (0.0, sg.WIDTH, 2.0 * sg.WIDTH))
    assert abs(wide - hard) > 1.5 * abs(narrow - hard) > 0.0


def test_jit_equals_eager_at_the_default(icon_gaps):
    assert icon_gaps.measure(GAPS_PY, FIX)["jit_equals_eager"] == list(sg.CASES)


# ---------------------------------------------------------------- gradients
@pytest.mark.parametrize("point", sg.POINTS)
def test_gradient_inside_the_band_at_the_default(point):
    """The variable is the position in the band, 0 to 1."""
    f = sg.POINTS[point]
    slopes = [float(jax.grad(f)(jnp.asarray(t))) for t in sg.POSITIONS]
    assert all(math.isfinite(s) and s != 0.0 for s in slopes)
    middle = jnp.asarray(0.5)
    slope = float(jax.grad(f)(middle))
    with sg.smooth_only(()):
        hard = float(jax.grad(f)(middle))
    assert abs(slope - hard) > 0.1 * abs(slope)
    check_grads(lambda t: f(t) / slope, (middle,), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("point", sg.POINTS)
def test_the_derivative_does_not_jump_at_the_edges_of_the_band(point):
    """Just inside and just outside, at both edges.  (After the soil water's power 0.68 the slope starts like t**0.36.)"""
    slope = jax.jit(jax.grad(sg.POINTS[point]))
    size, step = max(abs(float(slope(t))) for t in sg.POSITIONS), 1e-10
    for edge in (0.0, 1.0):
        assert abs(float(slope(edge + step)) - float(slope(edge - step))) < 1e-3 * size, edge


KERNELS = ("dust_random", "ssa_random", "so4_random", "scalars", "anthro_fire1", "anthro_fire2", "dust2d_random", "seas_random",
           "diffusion_111")
RESULT = {"dust": "aod_flux", "ssa": "aod_flux", "so4": "aod_so4", "scalars": "val_now"}


def _case(name, dtype=np.float64):
    """Inputs of a banked case without its NaN columns, and the names of the differentiable ones."""
    fx, _ = sg.without_nan_inputs(*cp.load(FIX / f"{name}.npz"))
    fx = {k: v.astype(dtype) if v.dtype == np.float64 else v for k, v in fx.items()}
    unused = ("bcfire", "ocfire", "so2fire") if fx.get("i2daero_fire") == 2 else ("bcfire_clim", "ocfire_clim", "so2fire_clim")
    return fx, [k for k, v in fx.items() if v.dtype == dtype and v.ndim and k not in unused]


def _result(name, fx, widths=DEFAULT):
    return cp.port_outputs(name, fx, widths=widths)[RESULT.get(name.split("_")[0], "aerosol")]


INPUTS = [(name, k) for name in KERNELS for k in _case(name)[1] if (name, k) != ("scalars", "scale_fac")]


@pytest.mark.parametrize("name, field", INPUTS)
def test_derivative_with_respect_to_every_input(name, field):
    """One input changes by random relative amounts in all columns; the weighted sum of the results follows.  (Their value
    without the change is taken off each: the emissions of a step are some 1000 times smaller than the optical depth.)"""
    fx, _ = _case(name)
    rng = np.random.default_rng(5)
    out = np.asarray(_result(name, fx))
    weight, change = rng.uniform(0.5, 1.5, out.shape) / np.abs(out).max(), rng.uniform(-1.0, 1.0, fx[field].shape)

    @jax.jit
    def f(u):
        return jnp.sum(weight * (_result(name, {**fx, field: fx[field] * (1.0 + u * change)}) - out))
    slope = float(jax.grad(f)(0.0))
    assert math.isfinite(slope) and slope != 0.0
    check_grads(lambda u: f(u) / slope, (0.0,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", [*sg.CASES, "ssa_random", "ssa_edges"])
def test_derivatives_are_finite_on_every_banked_column(name, dtype):
    """Calm, frozen, snowed-in, washed-out, zero and negative optical depths included; only columns with a NaN input and
    those whose plant cover is beyond the range of the roughness formula, where ICON gives NaN, are left out."""
    fx, inputs = _case(name, dtype)
    n = len(fx[inputs[0]])
    finite = np.isfinite(np.asarray(_result(name, fx))).reshape(n, -1).all(axis=1)
    left_out = (np.reshape(fx.get("plcov", fx.get("plcov_t", np.zeros(n))), (n, -1)) > 0.9967).any(axis=1)
    for k in inputs:
        left_out |= np.isnan(fx[k]).reshape(len(fx[k]), -1).any(axis=1)
    assert (finite | left_out).all()
    fx = {k: v[finite] if np.ndim(v) and len(v) == n else v for k, v in fx.items()} if left_out.any() else fx
    out, pullback = jax.vjp(jax.jit(lambda x: _result(name, {**fx, **x})), {k: jnp.asarray(fx[k]) for k in inputs})
    assert out.dtype == dtype and np.isfinite(np.asarray(out)).all()
    for k, g in pullback(jnp.ones_like(out))[0].items():
        assert g.dtype == dtype and np.isfinite(np.asarray(g)).all(), k


# ---------------------------------------------------------------- masks, NaN, bounds
@pytest.mark.parametrize("widths", [HARD, DEFAULT], ids=["hard", "default"])
@pytest.mark.parametrize("name, mask, fields, shared", [
    ("dust2d_random", "tile_mask", ("plcov_t", "frac_t", "w_so_t", "w_so_ice_t", "h_snow_t", "tcm_t"), ("rho", "u", "v")),
    ("seas_random", "open_water", ("t_seasfc", "frac_water"), ("sp_10m",))])
@pytest.mark.parametrize("garbage", [np.nan, 1.0, -9.99e33])
def test_values_outside_the_mask_do_not_count(name, mask, fields, shared, garbage, widths):
    """Not in the result, and not in the derivative by the ``shared`` inputs, which every tile of a column uses."""
    fx, _ = _case(name)
    off = ~fx[mask]
    assert off.any() and not off.all()
    bad = {k: np.where(off, garbage, fx[k]) for k in fields}
    if widths is HARD and name == "dust2d_random":            # the power of the hard form is infinitely steep at calm
        fx["u"] = np.where(np.abs(fx["u"]) < 1.0, 1.0, fx["u"])
    clean, (out, pullback) = _result(name, fx, widths), jax.vjp(
        lambda x: _result(name, {**fx, **x}, widths), {**bad, **{k: fx[k] for k in shared}})
    assert np.asarray(out).tobytes() == np.asarray(clean).tobytes()
    for k, g in pullback(jnp.ones_like(out))[0].items():
        g = np.asarray(g)
        assert np.isfinite(g).all() and g.any(), k
        assert k in shared or not g[off].any(), k


def test_nan_inputs_at_the_default():
    """ICON's MAX and MIN hide some of them (hard limit); the default lets those through."""
    extra = {}
    for name in ("dust_edges", "so4_edges", "anthro_nan_probe", "dust2d_nan_probe", "seas_nan_probe"):
        fx, _ = cp.load(FIX / f"{name}.npz")
        hard, soft = (np.isnan(np.asarray(_result(name, fx, w))).reshape(len(fx["label"]), -1) for w in (HARD, DEFAULT))
        assert not (hard & ~soft).any(), name
        extra[name] = [str(fx["label"][i]) for i in np.flatnonzero((soft & ~hard).any(axis=1))]
    assert extra == {
        "dust_edges": ["nan:w_so", "nan:w_so_ice", "nan:tcm"], "so4_edges": ["nan:cosmu0"],
        "anthro_nan_probe": ["nan:cosmu0", "nan:emi_oc", "nan:emi_so2", "nan:emi_nh3", "nan:emi_nox"],
        "dust2d_nan_probe": ["nan:aercl_du", "nan:w_so_t(tile 1)"], "seas_nan_probe": []}


def test_a_nan_temperature_or_humidity_means_no_nucleation():
    """The MAX(q, 0) kept in both forms hides it.  ICON skips such a level unless it is the first; the default stops at any."""
    fx, _ = cp.load(FIX / "so4_edges.npz")
    first, last, base, night = (list(fx["label"]).index(k) for k in ("nan:temp(first)", "nan:temp(last)", "base", "night"))
    fx["cosmu0"][night], fx["relhum"][night, 3] = fx["cosmu0"][base], np.nan           # the base column, last level without humidity
    hard, soft = (np.asarray(_result("so4_edges", fx, w)) for w in (HARD, DEFAULT))
    present = fx["aod_so4"][base]
    assert hard[first] == soft[first] == soft[last] == soft[night] == present < min(hard[last], hard[night], soft[base])


def test_an_empty_mesh_keeps_the_derivative_of_icon():
    """All terms of the clip 0, so its band is empty: value 0, derivative that of ICON's MAX(0, x), which returns x there."""
    fx, _ = _case("diffusion_111")
    empty = jnp.zeros_like(fx["aerosol"])

    def tangent(widths):
        return jax.jvp(lambda a: _result("diffusion_111", {**fx, "aerosol": a}, widths), (empty,), (fx["aerosol"],))
    (value, slope), (_, hard) = tangent(DEFAULT), tangent(HARD)
    assert not np.asarray(value).any() and np.asarray(slope).any()
    np.testing.assert_array_equal(np.asarray(slope), np.asarray(hard))


def test_a_column_without_fire():
    """All seasons 0: no source, and the derivative of ICON's MAX(0, x), the weights of the parabola half a season before the
    middle of the second one, exactly: all factors are integers or eighths.  Seasons whose sum is 0 although they are not (no
    emission is negative) cannot take any away."""
    def bc(seasons):
        return sg.anthro_step(2, aod=0.1, fire=2, bcfire=seasons[None])
    without, weights = float(sg.anthro_step(2, aod=0.1)), np.array([0.375, 0.75, -0.125, 0.0])
    for form in (contextlib.nullcontext(), sg.smooth_only(())):              # the default, all switches hard
        with form:
            assert float(bc(jnp.zeros(4))) == float(bc(1.0e-11 * jnp.asarray([1.0, -1.0, 0.0, 0.0]))) == without
            np.testing.assert_array_equal(np.asarray(jax.grad(bc)(jnp.zeros(4))), 360.0 * 3.0e4 * weights)


def test_many_equal_levels_stay_within_one_width():
    """The minimum over the levels is taken pair by pair, so equal levels add up, but never beyond the band."""
    n = 40
    column = jnp.full((1, n), 270.0), jnp.ones((1, n)), jnp.ones(1), jnp.full(1, 1.0e-3)

    def target(*on):
        with sg.smooth_only(on):
            return float(ia.calc_so4_nucleation(sg.CFG, 1, n, *column)[0])
    assert 1.0 < target("critical_level") / target() < 1.01


def test_bounds_hold_at_the_default():
    """No optical depth falls below ICON's floor, nucleation never lowers one, diffusion gives no negative one and never more
    than ICON's clip, and the factors stay within their limits."""
    cfg = ia.IconAerosol2DConfig()
    for name, i, clim in (("dust2d_random", 4, "aercl_du"), ("seas_random", 0, "aercl_ss"), ("anthro_fire1", 1, "aercl_or"),
                          ("anthro_fire1", 2, "aercl_bc"), ("anthro_fire1", 3, "aercl_su")):
        fx, _ = _case(name)
        assert (np.asarray(_result(name, fx))[:, i] >= cfg.minfrac * fx[clim]).all(), (name, i)
    for name in ("so4_random", "so4_onelevel"):
        fx, _ = _case(name)
        assert (np.asarray(_result(name, fx)) >= fx["aod_so4"]).all()
    fx, _ = _case("diffusion_111")
    soft, hard = (np.asarray(_result("diffusion_111", fx, w)) for w in (DEFAULT, HARD))
    assert (soft >= 0.0).all() and (soft <= hard).all() and (soft == 0.0).any()
    snow = np.asarray(ia.calc_hsnow_fac(cfg, np.linspace(0.0, 0.1, 100001)))
    assert snow[0] == 1.0 and (np.diff(snow) <= 0.0).all() and snow[50001:].max() == 0.0 == ia.calc_hsnow_fac(cfg, 0.05)


def test_signs():
    """Emissions raise the optical depth, rain, snow cover and soil water lower it; stronger wind raises dust and sea salt."""
    fx, inputs = _case("anthro_fire1")
    fx["cosmu0"] = np.zeros_like(fx["cosmu0"])               # night: by day the nucleation target falls with the sulphate
    g = jax.grad(lambda x: _result("anthro_fire1", {**fx, **x})[:, 1:4].sum())({k: jnp.asarray(fx[k]) for k in inputs})
    assert all((np.asarray(g[k]) >= 0.0).all() and (np.asarray(g[k]) > 0.0).any()
               for k in ("emi_bc", "emi_oc", "emi_so2", "emi_nh3", "emi_nox", "bcfire", "ocfire", "so2fire"))
    assert all((np.asarray(g[k]) <= 0.0).all() and (np.asarray(g[k]) < 0.0).any() for k in ("rr_gsp", "sr_gsp", "rr_con", "sr_con"))
    fx, inputs = _case("dust_random")
    g = jax.grad(lambda x: _result("dust_random", {**fx, **x}).sum())({k: jnp.asarray(fx[k]) for k in inputs})
    assert all((np.asarray(g[k]) <= 0.0).all() and (np.asarray(g[k]) < 0.0).any() for k in ("h_snow", "w_so", "w_so_ice", "plcov"))
    assert (np.asarray(g["u"]) * fx["u"] >= 0.0).all() and (np.asarray(g["u"]) != 0.0).any()
    fx, _ = _case("ssa_random")
    assert (np.asarray(jax.grad(lambda x: _result("ssa_random", {**fx, "sp_10m": x}).sum())(fx["sp_10m"])) > 0.0).all()
