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
# the level looked at: the one inside the band, the top level, for the cosine one with near-infrared heating
LEVEL_X = dict(zip(FIELD, (9.2566, 10.566, 2.75375, 3.49775, 14.005, 16.495, 9.0)))
HEAT_CASES = [c for c in cp.CASES if c.startswith("heat_") and c != "heat_probe"]
SECONDS_PER_DAY = 86400.0


def _columns(case, rows=slice(None), dtype=jnp.float64):
    z = cp.load(BANK, case)[0]
    return {k: jnp.asarray(z[k][rows], dtype) for k in cp.COLUMNS}


def _band(name):
    i = list(cp.load(BANK, "heat_bands")[0]["label"]).index(name)
    return _columns("heat_bands", slice(i, i + 1))


def _eager(columns, config, **kw):
    return nlte.icon_nlte_heating(*(columns[k] for k in cp.COLUMNS), config=config, **kw)


_run = jax.jit(_eager, static_argnames=("config", "offline"))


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
    """(column, its input that moves the switch as a mask on all inputs, level looked at)."""
    columns = _band(name)
    level = int(np.argmin(np.abs(_x(columns) - LEVEL_X[name])))
    moves = {k: np.zeros(v.shape) for k, v in columns.items()}
    if name == "cosine":
        moves["prmu0"][0] = 1.0
    else:
        assert abs(_x(columns)[level] - LEVEL_X[name]) < 1e-9
        moves["p"][0, level] = 1.0
    return columns, moves, level


def _response(columns, direction, level, config):
    """Heating at ``level``, as a multiple of its value at the default, when every input grows by the factor
    1 + u * direction."""
    at = _heating(columns, DEFAULT)[level]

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


@pytest.mark.parametrize("col", [0, 7])
def test_gradient_of_a_whole_column(col):
    """A weighted sum over all levels of a sunlit column to x = 17 or more: every formula and table of the scheme."""
    columns = _columns("heat_deep", slice(col, col + 1))
    assert columns["prmu0"][0] > DEFAULT.cos_zenith_width and _x(columns).max() > 17.0
    weights = np.random.default_rng(col).normal(size=columns["p"].shape[1])
    size = float(jnp.abs(_heating(columns, DEFAULT)).max())
    for seed in (0, 1):
        direction = _random_direction(columns, seed)

        def f(u):
            changed = {k: v * (1.0 + u * direction[k]) for k, v in columns.items()}
            return jnp.sum(weights * _heating(changed, DEFAULT)) / size
        check_grads(f, (0.0,), order=1, modes=("fwd", "rev"), eps=1e-7, rtol=1e-5, atol=1e-5)
        assert abs(jax.grad(f)(0.0)) > 1e-3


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


def _finite_gradient(columns):
    """Heating rate; it and the derivative of its sum to every input must be finite."""
    (_, heating), grad = jax.jit(jax.value_and_grad(
        lambda c: (SECONDS_PER_DAY * jnp.sum(h := _eager(c, DEFAULT).dtdt), h), has_aux=True))(columns)
    assert np.isfinite(heating).all()
    for k, g in grad.items():
        assert np.isfinite(g).all(), k
    return np.asarray(heating)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_no_ozone_beside_the_model_top_leaves_the_gradient_finite(dtype):
    """Top at x = 10.45, no O3 at 10.35: the ozone grid (up to 10.5) uses only the level at the top."""
    columns = _columns("heat_deep", slice(0, 1))
    x = np.concatenate([[10.45, 10.35, 10.3], _x(columns)[_x(columns) < 10.2]])
    columns = {k: v[:, -x.size:] if k != "prmu0" else v for k, v in columns.items()}
    columns = {k: v.astype(dtype) for k, v in dict(
        columns, p=jnp.asarray(1.0e5 * np.exp(-x))[None], o3=columns["o3"].at[0, 1].set(0.0)).items()}
    _finite_gradient(columns)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_no_co2_where_only_sunlit_columns_use_it_leaves_the_gradient_finite(dtype):
    """Dark column without CO2 between x = 3 and 4: ICON never reads it, the heating is that of the full column."""
    columns = _columns("heat_deep", slice(5, 6), dtype)
    x = _x(columns)
    assert columns["prmu0"][0] == -0.5
    without = dict(columns, co2=jnp.where((x > 3.0) & (x < 4.0), 0.0, columns["co2"]))
    assert _finite_gradient(without).tobytes() == _finite_gradient(columns).tobytes()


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
            return _heating(_with_level(columns, level, v), config)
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


@pytest.mark.parametrize("start, end", [(nlte._X_FIR_START, nlte._X_FIR_FULL), nlte._X_NIR_FADE],
                         ids=["far infrared", "near infrared"])
def test_fade_in_weight(start, end):
    """Monotone, between 0 and ICON's, equal to it outside 1 % of the range at the start and +-1 % at the end."""
    r = np.linspace(-0.05, 1.05, 4401)
    x = start + r * (end - start)
    soft, icon = (np.asarray(nlte._fade_in(jnp.asarray(x), start, end, w)) for w in (DEFAULT.limiter_rel_width, 0.0))
    assert np.all(np.diff(soft) >= 0.0) and np.all(soft >= 0.0) and np.all(soft <= icon)
    outside = (r <= 0.0) | ((r > 0.0101) & (r < 0.99)) | (r > 1.0101)
    assert np.all(soft[outside] == icon[outside])
    assert 0.0024 < np.max(icon - soft) < 0.0025 + 1e-12
    at_nan = [float(nlte._fade_in(jnp.nan, start, end, w)) for w in (DEFAULT.limiter_rel_width, 0.0)]
    assert np.isnan(at_nan[0]) and at_nan[1] == 1.0                 # ICON's MIN gives 1 for a NaN


# --- the rest ---

def test_jit_equals_eager_at_the_default():
    columns = _columns("heat_bands")
    for a, b in zip(_eager(columns, DEFAULT), _run(columns, DEFAULT), strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-13 * float(jnp.abs(b).max()))


@pytest.mark.parametrize("case", ["heat_deep", "heat_gas", "heat_bands", "nir", "matrix", "recurrence", "escape"])
def test_hard_limit_as_shipped_is_icon_to_rounding(case):
    """XLA's own exp and log, default flags.  Cases without a level exactly on a threshold."""
    ref = cp.load(BANK, case)[1]
    for k, got in cp.run(nlte, case, cp.load(BANK, case)[0]).items():
        np.testing.assert_allclose(got, ref[k], rtol=0.0, atol=1e-13 * np.abs(ref[k]).max())


@pytest.mark.parametrize("case", HEAT_CASES)
def test_float32_result_is_near_float64(case):
    single, double = (_run(_columns(case, dtype=t), DEFAULT) for t in (jnp.float32, jnp.float64))
    for a, b in zip(single, double, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-4 * float(jnp.abs(b).max()))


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
