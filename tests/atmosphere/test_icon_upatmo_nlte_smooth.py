"""ICON 2026.10 non-LTE CO2/O3 infrared scheme (radiation/icon_upatmo_nlte.py): RULE 5 tests of the smooth default.

Switches: both ends of the two fade-in weights (``limiter_rel_width``), the ends of the near-infrared range
(``nir_end_width``), the model top at x = 16.5 (``top_width``), day / night (``cos_zenith_width``).  Three tests each:

* hard limit: all widths 0 is compiled ICON bit for bit (test_icon_upatmo_nlte_oracle.py);
* gap: per width alone and all together, per banked case and column, the largest difference from compiled ICON, stored
  in icon_upatmo_nlte_smooth_gaps.json (``port/smooth_gaps.py``).  The cases heat_bands and nir_bands have one column
  with a level, the model top or the cosine inside each band;
* gradient: ``check_grads`` at the default in those columns, and a derivative that is not ICON's.
"""
import functools
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import icon_upatmo_nlte as nlte

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "upatmo_nlte_co2_o3_ir"
BANK = PV / "banked"
GAPS_FILE = Path(__file__).with_name("icon_upatmo_nlte_smooth_gaps.json")
GAPS = json.loads(GAPS_FILE.read_text())

_spec = importlib.util.spec_from_file_location("upatmo_nlte_smooth_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

DEFAULT, HARD = nlte.IconNlteConfig(), nlte.IconNlteConfig(**nlte.ICON_NLTE_HARD_LIMIT)
FIELD = {"far-infrared start": "limiter_rel_width", "far-infrared full": "limiter_rel_width",
         "near-infrared start": "limiter_rel_width", "near-infrared full": "limiter_rel_width",
         "near-infrared end": "nir_end_width", "model top": "top_width", "cosine": "cos_zenith_width"}
HEAT_CASES = [c for c in cp.CASES if c.startswith("heat_") and c != "heat_probe"]
SECONDS_PER_DAY = 86400.0


def _columns(case, rows=slice(None), dtype=jnp.float64):
    z = cp.load(BANK, case)[0]
    return {k: jnp.asarray(z[k][rows], dtype) for k in cp.COLUMNS}


def _band(name):
    i = list(cp.load(BANK, "heat_bands")[0]["label"]).index(name)
    return _columns("heat_bands", slice(i, i + 1))


def _run(columns, config, **kw):
    return nlte.icon_nlte_heating(*columns.values(), config=config, **kw)


@functools.partial(jax.jit, static_argnames="config")
def _heating(columns, config):
    """Heating rate [K/day] of the first column."""
    return SECONDS_PER_DAY * _run(columns, config).dtdt[0]


def _x(columns):
    return np.log(1.0e5 / np.asarray(columns["p"][0]))


def test_default_widths_are_the_recorded_ones():
    assert DEFAULT._asdict() == {"limiter_rel_width": 0.01, "nir_end_width": 0.01, "top_width": 0.01,
                                 "cos_zenith_width": 1e-3}
    assert HARD == (0.0, 0.0, 0.0, 0.0)


# --- recorded gaps ---

@pytest.mark.parametrize("arm", [*nlte.IconNlteConfig._fields, "all_default"])
def test_gap_to_icon_per_column_is_the_recorded_one(icon_gaps, arm):
    measured = icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[arm]
    assert measured.keys() == GAPS[arm].keys()
    for case, gaps in measured.items():
        assert gaps.keys() == GAPS[arm][case].keys()
        for result in gaps:
            icon_gaps.check(gaps[result], GAPS[arm][case][result])


def test_every_band_has_a_recorded_gap():
    labels = list(cp.load(BANK, "heat_bands")[0]["label"])
    assert labels == list(FIELD)
    for i, name in enumerate(labels):
        assert GAPS[FIELD[name]]["heat_bands"]["phnlte"][str(i)] > 0.0
    assert set(GAPS["nir_end_width"]["nir_bands"]["hnir"]) == {"0", "1"}


# --- gradients at the default ---

def _switch(name):
    """(column, its input that moves the switch as a mask on all inputs, level where the default differs most from ICON)."""
    columns = _band(name)
    gap = jnp.abs(_heating(columns, DEFAULT) - _heating(columns, DEFAULT._replace(**{FIELD[name]: 0.0})))
    level = int(jnp.argmax(gap))
    assert gap[level] > 0.0
    moves = {k: np.zeros(v.shape) for k, v in columns.items()}
    if name == "cosine":
        moves["prmu0"][0] = 1.0
    else:
        moves["p"][0, 0 if name == "model top" else level] = 1.0
    return columns, moves, level


def _response(columns, direction, level, config):
    """Heating at ``level``, as a multiple of its value, when every input grows by the factor 1 + u * direction."""
    at = _heating(columns, config)[level]

    def f(u):
        return _heating({k: v * (1.0 + u * direction[k]) for k, v in columns.items()}, config)[level] / at
    return f


def _random_direction(columns, seed):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=v.shape) for k, v in columns.items()}


@pytest.mark.parametrize("name", FIELD)
def test_gradient_through_each_switch_at_the_default(name):
    columns, moves, level = _switch(name)
    for direction in (moves, _random_direction(columns, 0), _random_direction(columns, 1)):
        check_grads(_response(columns, direction, level, DEFAULT), (0.0,), order=1, modes=("fwd", "rev"), eps=1e-7,
                    rtol=1e-5, atol=1e-5)
    soft, icon = (float(jax.grad(_response(columns, moves, level, c))(0.0))
                  for c in (DEFAULT, DEFAULT._replace(**{FIELD[name]: 0.0})))
    assert np.isfinite(soft) and abs(soft) > 1e-3 and abs(soft - icon) > 1e-2 * abs(soft)


@pytest.mark.parametrize("col, at", [(0, 1.995), (1, 14.005)])
def test_gradient_at_both_ends_of_the_near_infrared_range(col, at):
    """The routine alone: half of its own heating, half of what comes in."""
    z = {k: jnp.asarray(v[col]) for k, v in cp.load(BANK, "nir_bands")[0].items()}
    level = int(np.argmin(np.abs(z["x"] - at)))

    def f(config, dx, dh):
        return SECONDS_PER_DAY * nlte.nlte_nir(
            z["prmu0"], z["x"].at[level].add(dx), z["logco2"], z["logco2col"], z["co2x"], z["co2colx"],
            z["hnir"].at[level].add(dh / SECONDS_PER_DAY), config=config)[level]

    check_grads(functools.partial(f, DEFAULT), (0.0, 0.0), order=1, modes=("fwd", "rev"), eps=1e-7, rtol=1e-5, atol=1e-5)
    soft, icon = (jax.grad(functools.partial(f, c), (0, 1))(0.0, 0.0) for c in (DEFAULT, HARD))
    np.testing.assert_allclose(soft[1], 0.5, rtol=1e-9)
    assert abs(soft[0]) > 1.0 and icon == (0.0, 1.0)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("case", HEAT_CASES)
def test_gradients_are_finite_on_every_banked_case(case, dtype):
    columns = _columns(case, dtype=dtype)

    @jax.jit
    @jax.value_and_grad
    def total(c):
        out = _run(c, DEFAULT)
        assert out.dtdt.dtype == out.lw_factor.dtype == dtype
        return SECONDS_PER_DAY * jnp.sum(out.dtdt) + jnp.sum(out.lw_factor)

    value, grad = total(columns)
    assert np.isfinite(value)
    for k, g in grad.items():
        assert g.dtype == dtype and np.isfinite(g).all(), k
    assert np.any(np.asarray(grad["p"]) != 0.0)


# --- the default is continuous ---

def _with_level(columns, level, x):
    """The column with one level moved to ``x``."""
    p = columns["p"]
    return dict(columns, p=p.at[0, level].set(1.0e5 * jnp.exp(-x)))


STEP = 1e-9


@pytest.mark.parametrize("name, threshold", [("near-infrared end", 14.0), ("model top", 16.5), ("cosine", 0.0)])
def test_no_jump_where_icon_has_one(name, threshold):
    columns, _, level = _switch(name)
    width = getattr(DEFAULT, FIELD[name])
    far_end = threshold + (-width if name == "model top" else width)

    def jump(at, config):
        def profile(v):
            if name == "cosine":
                return _heating(dict(columns, prmu0=jnp.full(1, v)), config)
            return _heating(_with_level(columns, 0 if name == "model top" else level, v), config)
        return float(jnp.max(jnp.abs(profile(at + STEP) - profile(at - STEP))))

    icon = jump(threshold, HARD)
    assert icon > 1e-3                                              # K/day
    assert max(jump(threshold, DEFAULT), jump(far_end, DEFAULT)) < 1e-5 * icon


@pytest.mark.parametrize("config", [DEFAULT, HARD], ids=["default", "hard"])
@pytest.mark.parametrize("threshold", [12.5, 16.5])
def test_the_change_of_formula_is_continuous(threshold, config):
    """Both formulas give the same value at x = 12.5 and 16.5, so they are not blended (vote C1)."""
    columns = _band("cosine")
    level = int(np.argmin(np.abs(_x(columns) - threshold)))
    above, below = (_heating(_with_level(columns, level, threshold + s), config) for s in (STEP, -STEP))
    np.testing.assert_allclose(above, below, rtol=0.0, atol=1e-7 * float(jnp.abs(below).max()))


# --- the rest ---

def test_jit_equals_eager_at_the_default():
    columns = _columns("heat_bands")
    eager, jitted = _run(columns, DEFAULT), jax.jit(functools.partial(_run, config=DEFAULT))(columns)
    for a, b in zip(eager, jitted, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-13 * float(jnp.abs(b).max()))


@pytest.mark.parametrize("case", ["heat_deep", "heat_gas", "heat_bands", "nir", "matrix", "recurrence", "escape"])
def test_hard_limit_as_shipped_is_icon_to_rounding(case):
    """XLA's own exp and log, default flags.  Cases without a level exactly on a threshold."""
    ref = cp.load(BANK, case)[1]
    for k, got in cp.run(nlte, case, cp.load(BANK, case)[0]).items():
        np.testing.assert_allclose(got, ref[k], rtol=0.0, atol=1e-13 * np.abs(ref[k]).max())


def test_float32_result_is_near_float64():
    for case in HEAT_CASES:
        single, double = (_run(_columns(case, dtype=t), DEFAULT) for t in (jnp.float32, jnp.float64))
        for a, b in zip(single, double, strict=True):
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-3 * float(jnp.abs(b).max()))


@pytest.mark.parametrize("case", HEAT_CASES)
def test_long_wave_factor_stays_between_0_and_1(case):
    columns = _columns(case)
    factor = np.asarray(_run(columns, DEFAULT).lw_factor)
    x = np.log(1.0e5 / np.asarray(columns["p"]))
    assert factor.min() >= 0.0 and factor.max() <= 1.0
    assert np.all(factor[x <= 9.25] == 1.0) and np.all(factor[x >= 10.6] == 0.0)
    assert np.all(np.asarray(_run(columns, DEFAULT, offline=True).lw_factor) == 1.0)


def test_a_given_mask_switches_hard():
    """The caller decides (vote C5): no transition in the cosine."""
    columns = _band("cosine")
    given = [_run(columns, c, sunlit=jnp.array([True])).dtdt for c in (DEFAULT, DEFAULT._replace(cos_zenith_width=0.0))]
    np.testing.assert_array_equal(*given)
    assert np.any(np.asarray(_run(columns, DEFAULT).dtdt) != np.asarray(given[0]))
    dark = _run(columns, DEFAULT, sunlit=jnp.array([False])).dtdt
    np.testing.assert_array_equal(dark, _run(dict(columns, prmu0=jnp.array([-0.1])), DEFAULT).dtdt)


@pytest.mark.parametrize("field, width", [("limiter_rel_width", -0.01), ("limiter_rel_width", 1.5), ("nir_end_width", 1.5),
                                          ("top_width", 0.26), ("top_width", float("nan")), ("cos_zenith_width", True)])
def test_illegal_widths_are_refused(field, width):
    columns = _band("cosine")
    with pytest.raises(ValueError, match=f"IconNlteConfig.{field} must be"):
        _run(columns, DEFAULT._replace(**{field: width}))
