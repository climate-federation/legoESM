"""ICON 2026.10 NWP ozone (GEMS/MACC climatology, o3_pl2ml, o3_timeint): compiled-oracle and RULE 5 tests.

Hard limit: bitwise against every banked array, in a subprocess with ICON_EXACT_XLA_FLAGS and glibc's
sin/cos/pow.  Default: recorded gap per fixture column, gradients through every smoothed switch."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import ozone_icon_nwp as oz

from legoesm import constants
from tests.atmosphere.conftest import ICON_EXACT_XLA_FLAGS

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_ozone_gems_macc_climatology"
BANK = PV / "banked"
GAPS = json.loads(Path(__file__).with_name("icon_nwp_ozone_smooth_gaps.json").read_text())


def _load_script(relpath):
    spec = importlib.util.spec_from_file_location(f"nwp_ozone_{Path(relpath).stem}", PV / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load_script("port/compare_port.py")
DEFAULT, HARD = oz.IconOzoneConfig(), cp.hard(oz)
BANDS = [str(b) for b in cp.load(BANK, "gems_bands")["band"]]
VARIANTS = {1: "d05_79_2_1", 2: "d05_79_2_2"}


# --- hard limit = compiled ICON ---

def test_hard_limit_is_bitwise_icon_and_planted_faults_are_rejected():
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=ICON_EXACT_XLA_FLAGS)
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), "--mutants"],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT hard port: 343/343 arrays bitwise, 2/2 aborted cases as expected" in r.stdout
    assert "RESULT mutants: 11/11 rejected" in r.stdout


# --- one column of a calc_o3_gems case as a function of its state ---

def _column(family, case, col):
    """(inputs of calc_o3_gems for one fixture column, coupling variant)."""
    z = cp.load(BANK, family)
    c = list(z["case_name"]).index(case)
    zo3, tuning, lat = cp.gems_inputs(oz, z, c)
    one = slice(col, col + 1)
    x = {k: jnp.asarray(z[k][one]) for k in ("pres_ifc", "dpres_mc", "pres", "temp", "k850")}
    return dict(x, zo3=jnp.asarray(zo3[one]), lat=jnp.asarray(lat[one]),
                tuning=tuning._replace(shapefunc_ozone=tuning.shapefunc_ozone[one])), int(z["case_icpl_o3_tp"][c])


def _ozone(x, icpl, cfg):
    return oz.calc_o3_gems(x["zo3"], x["tuning"], x["pres_ifc"], x["dpres_mc"], x["pres"], x["temp"], x["k850"],
                           x["lat"], icpl_o3_tp=icpl, cfg=cfg)


def _projection(change, x, weights, icpl, cfg):
    """Weighted sum of the column's ozone [10 ppm] after relative changes of the full-level pressure
    and the climatological ozone and a temperature change [K]."""
    dlnp, dzo3, dtemp = change
    y = dict(x, pres=x["pres"] * (1.0 + dlnp), zo3=x["zo3"] * (1.0 + dzo3), temp=x["temp"] + dtemp)
    return jnp.sum(weights * _ozone(y, icpl, cfg)) / 1.0e-5


_projection_jit = jax.jit(_projection, static_argnums=(3, 4))
_projection_grad = jax.jit(jax.grad(_projection), static_argnums=(3, 4))


def _check_switch_gradient(x, icpl, field):
    """AD against finite differences at the default, for three seeded projections and directions; and a derivative
    that changes by at least 1e-3 of its largest entry with ``field`` alone at 0 (vote V53)."""
    at = tuple(jnp.zeros_like(x[k]) for k in ("pres", "zo3", "temp"))
    for seed in range(3):
        rng = np.random.default_rng(seed)
        weights, *turn = (rng.normal(size=a.shape) for a in (x["pres"], *at))   # check_grads has one direction only
        check_grads(lambda a: _projection_jit(tuple(t * b for t, b in zip(turn, a)), x, weights, icpl, DEFAULT),
                    (at,), order=1, modes=("fwd", "rev"), eps=1e-7, rtol=1e-4, atol=1e-6)
        soft, hard = (_projection_grad(at, x, weights, icpl, cfg)
                      for cfg in (DEFAULT, DEFAULT._replace(**{field: 0.0})))
        assert all(np.isfinite(g).all() for g in soft)
        largest = max(float(jnp.abs(g).max()) for g in soft)
        assert max(float(jnp.abs(a - b).max()) for a, b in zip(soft, hard)) >= 1e-3 * largest > 0.0


# --- smooth default ---

@pytest.mark.parametrize("field", sorted(GAPS))
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[field]
    assert gaps.keys() == GAPS[field].keys()
    for case in gaps:
        icon_gaps.check(gaps[case], GAPS[field][case])


@pytest.mark.parametrize("band", BANDS)
def test_every_switch_has_a_recorded_gap_and_a_gradient(band):
    """Each ``gems_bands`` column holds one switch in the middle of its band."""
    field = {"sharpness_start": "positive_part_rel_width", "sharpness_full": "limiter_rel_width",
             "weight_100": "limiter_rel_width"}.get(band, "comparison_rel_width")
    col = BANDS.index(band)
    live = [c for c in VARIANTS.values() if str(col) in GAPS[field].get(f"gems_bands/{c}", {})]
    assert live                                 # some switches belong to one coupling variant only
    for case in live:
        _check_switch_gradient(*_column("gems_bands", case, col), field)


def test_increment_cap_has_a_recorded_gap_and_a_gradient():
    """MIN(ozone_maxinc, .) alone: tuning on, coupling off."""
    gaps = GAPS["limiter_rel_width"]["gems_columns/d05_79_2_0"]
    _check_switch_gradient(*_column("gems_columns", "d05_79_2_0", int(max(gaps, key=gaps.get))), "limiter_rel_width")


def test_jit_equals_eager_at_the_default():
    for case in VARIANTS.values():
        x, icpl = _column("gems_bands", case, BANDS.index("wmo_depth"))
        jitted = jax.jit(_ozone, static_argnums=(1, 2))(x, icpl, DEFAULT)
        np.testing.assert_allclose(jitted, _ozone(x, icpl, DEFAULT), rtol=1e-12)


@pytest.mark.parametrize("band", [*BANDS, "three levels in 200 Pa"])
def test_smooth_coupling_is_a_convex_combination(band):
    """The coupling is linear in ozone: every weight >= 0, every row sums to 1."""
    x, _ = _column("gems_bands", VARIANTS[2], BANDS.index("source_level" if " " in band else band))
    temp, pres = x["temp"][0], x["pres"][0]
    if " " in band:             # two levels inside the 100 hPa band (codex review of 7400a39ecc)
        k = int(jnp.argmax(pres > 10000.0))
        pres = pres.at[k - 1:k + 2].set(jnp.array([9900.0, 10050.0, 10100.0]))
        assert (jnp.diff(pres) > 0.0).all()
    for icpl in VARIANTS:
        weights = np.asarray(jax.jacobian(lambda o3: oz._tropopause_coupling(
            o3, temp, pres, x["k850"][0], 1.0, icpl, DEFAULT))(jnp.ones_like(temp)))
        assert (weights != np.eye(temp.size)).any()
        assert weights.min() >= -1e-15
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-13)


def test_coupled_ozone_stays_within_the_uncoupled_column():
    z = cp.load(BANK, "gems_columns")
    zo3, tuning, lat = cp.gems_inputs(oz, z, 0)
    kernel = cp.gems_kernel(oz)
    free, *coupled = (np.asarray(kernel(zo3, tuning, *cp.gems_state(z), lat, icpl_o3_tp=i, cfg=DEFAULT))
                      for i in (0, 1, 2))
    lo, hi = free.min(axis=1, keepdims=True), free.max(axis=1, keepdims=True)
    assert (lo > 0.0).all()
    for o3 in coupled:
        assert (o3 != free).any()
        assert (o3 >= lo * (1.0 - 1e-12)).all() and (o3 <= hi * (1.0 + 1e-12)).all()


def test_smooth_coupling_of_random_columns():
    """Weights on the column's own ozone: none negative, sum 1, so ozone keeps its sign; finite gradients."""
    z = _load_script("port/random_columns.py").columns(120, seed=11)
    temp, pres, k850 = (jnp.asarray(z[k]) for k in ("temp", "pres", "k850"))
    unit, weight = jnp.eye(temp.shape[1]), np.random.default_rng(0).normal(size=temp.shape[1])
    for icpl in VARIANTS:
        def out(o3, t, p, k):
            return oz._tropopause_coupling(o3, t, p, k, 1.0, icpl, DEFAULT)

        weights = np.asarray(jax.jit(jax.vmap(jax.vmap(out, (0, None, None, None)), (None, 0, 0, 0)))(
            unit, temp, pres, k850))                    # column, level the ozone comes from, level it goes to
        soft = ((weights > 1e-6) & (weights < 1.0 - 1e-6)).any(axis=(1, 2))
        assert soft.mean() > 0.5
        assert weights.min() >= -1e-15
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-13)
        profile = jnp.geomspace(1e-5, 1e-8, temp.shape[1])
        grads = jax.jit(jax.vmap(jax.grad(lambda t, p, k: jnp.sum(weight * out(profile, t, p, k)) / 1e-5, (0, 1))))(
            temp, pres, k850)
        assert all(np.isfinite(g).all() and jnp.abs(g).max() > 0.0 for g in grads)


def test_ozone_is_positive_for_every_table(monkeypatch):
    """Least ozone density inside every climatology layer, from the cubic that gives the ozone above a level there: all
    table latitudes, every table the options give (``itune_o3`` acts on the tables of 79 and 97 only), the 12
    months unblended - a date's table is a mean of two of them with weights in [0, 1] (vote V54)."""
    assert all(0.0 <= oz.gems_month_interpolation(m, d, *time)[2] <= 1.0
               for m in range(1, 13) for d in range(1, 32) for time in ((0, 0), (12, 0), (23, 59)))
    monkeypatch.setattr(oz, "gems_month_interpolation", lambda month, *_: (month, month, 0.0))
    half = oz.load_icon_ozone_tables()["zpresh"]
    p = np.append((half[:-1, None] + np.diff(half)[:, None] * np.arange(3) / 3.0).ravel(), half[-1])[None]
    to_cubic = np.linalg.inv(np.vander(np.arange(4) / 3.0, increasing=True)).T      # from 4 values per layer
    kernel = jax.jit(oz.ozone_above_interfaces)
    for irad, itune in [(7, 0), (9, 0), (10, 0), *((i, t) for i in (79, 97) for t in range(5))]:
        for month in range(1, 13):
            table = oz.climatology_ozone_table(irad, itune, month, 15, 0, 0)
            above = np.asarray(kernel(table, np.repeat(p, len(table), axis=0)))
            _, b, c, d = np.moveaxis(np.stack([above[:, i:i + 271:3] for i in range(4)], axis=-1) @ to_cubic, -1, 0)
            vertex = np.clip(np.divide(-c, 3.0 * d, out=np.zeros_like(d), where=d != 0.0), 0.0, 1.0)
            least = np.min([b + 2.0 * c * s + 3.0 * d * s * s for s in (0.0, 1.0, vertex)], axis=0)
            assert least.min() > 0.0, (irad, itune, month)


def test_float32_stays_float32():
    x, icpl = _column("gems_bands", VARIANTS[2], BANDS.index("sharpness_full"))
    y = {k: v.astype(jnp.float32) if k in ("pres_ifc", "dpres_mc", "pres", "temp") else v for k, v in x.items()}
    o3 = _ozone(y, icpl, DEFAULT)
    assert o3.dtype == jnp.float32
    grad = jax.grad(lambda t: jnp.sum(_ozone(dict(y, temp=t), icpl, DEFAULT)))(y["temp"])
    assert grad.dtype == jnp.float32 and np.isfinite(grad).all()


# --- continuous level picks (vote V28): exact, checked between knots and one-sided at a knot ---

def test_interface_interpolation_gradient():
    half = oz.load_icon_ozone_tables()["zpresh"]
    zo3 = jnp.asarray(oz.climatology_ozone_columns(oz.climatology_ozone_table(79, 2, 7, 1, 0, 0), np.array([0.7])))
    scale = float(zo3.sum())

    def column(p):
        return oz.ozone_above_interfaces(zo3, p) / scale

    between = jnp.asarray(0.3 * half[1:91:7] + 0.7 * half[2:92:7])[None]
    check_grads(column, (between,), order=1, modes=("fwd", "rev"), eps=1e-4, rtol=1e-5, atol=0.0)
    assert (jax.grad(lambda p: column(p).sum())(between) > 0.0).all()
    knot, eps = jnp.asarray(half[40:41])[None], 1e-3
    np.testing.assert_allclose(column(knot - 1e-9), column(knot), rtol=1e-9)
    np.testing.assert_allclose(jax.grad(lambda p: column(p).sum())(knot),
                               (column(knot + eps) - column(knot)) / eps, rtol=1e-4)


def _pl2ml_inputs(cols):
    z = cp.load(BANK, "pl2ml")
    return (z["full40_pfoz"], z["full40_phoz"]), [jnp.asarray(z[k][cols]) for k in ("ppf", "pph", "full40_o3_time_int")]


def test_pressure_level_remap_gradients():
    grid, (ppf, pph, o3) = _pl2ml_inputs(slice(3, 5))

    def f(a, b, c):
        return oz.o3_pl2ml(*grid, ppf * (1.0 + a), pph * (1.0 + b), o3 * (1.0 + c)) / 1e-5

    at = (jnp.zeros_like(ppf), jnp.zeros_like(pph), jnp.zeros_like(o3))
    check_grads(f, at, order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-6, atol=0.0)
    assert all(jnp.abs(g).max() > 0.0 for g in jax.grad(lambda *a: jnp.sum(f(*a) ** 2), argnums=(0, 1, 2))(*at))
    for k, eager in enumerate(f(*at)):
        np.testing.assert_allclose(jax.jit(f)(*at)[k], eager, rtol=1e-12)


def test_time_blend_is_linear():
    ext = jnp.asarray(cp.load(BANK, "timeint")["ext_o3"])
    w = oz.time_interpolation_weights((2021, 3, 5, 6, 0, 0, 0), "proleptic_gregorian")
    g = jax.grad(lambda e: oz.o3_timeint(e, *w).sum())(ext)
    np.testing.assert_allclose(g.sum(axis=(0, 1)) / ext[..., 0].size, np.eye(14)[2] * w[0] + np.eye(14)[3] * w[1])


# --- the static side and the edges of the domain ---

def test_climatology_is_a_plausible_total_ozone_column():
    kg_m2_per_du = constants.DU_molec_m2 / constants.N_A_icon * constants.M_gas_ecrad["o3"] * 1e-3
    for irad in (7, 9, 79, 97, 10):
        for month in range(1, 13):
            du = oz.climatology_ozone_table(irad, 2, month, 15, 0, 0).sum(axis=1) / constants.g_icon / kg_m2_per_du
            assert ((du > 100.0) & (du < 550.0)).all(), (irad, month, du.min(), du.max())


def test_layer_sum_without_tuning_is_the_climatological_column():
    half = oz.load_icon_ozone_tables()["zpresh"]
    zo3 = oz.climatology_ozone_columns(oz.climatology_ozone_table(7, 0, 4, 10, 6, 0), np.deg2rad([-80.0, 3.0]))
    pres_ifc = np.tile(np.concatenate(([0.0], np.geomspace(5.0, half[85], 50))), (2, 1))
    dp, p = np.diff(pres_ifc), 0.5 * (pres_ifc[:, 1:] + pres_ifc[:, :-1])
    tuning = oz.ozone_tuning_setup(7, 0, np.linspace(70000.0, 0.0, 51), np.deg2rad([-80.0, 3.0]))
    o3 = oz.calc_o3_gems(zo3, tuning, pres_ifc, dp, p, np.full_like(p, 250.0), np.array([45, 45]),
                         np.deg2rad([-80.0, 3.0]), icpl_o3_tp=0)
    np.testing.assert_allclose((o3 * dp).sum(axis=1), zo3[:, :85].sum(axis=1), rtol=1e-12)


@pytest.mark.parametrize("cfg", [DEFAULT, HARD], ids=["default", "hard"])
def test_nan_exactly_where_icon_has_no_result(cfg):
    # interface at or below the climatology's last half level (vote V18): the oracle's probe columns
    z = _load_script("fixtures.py").gems_probe()
    zo3 = oz.climatology_ozone_columns(oz.climatology_ozone_table(79, 2, 7, 1, 0, 0), z["lat"])
    tuning = oz.ozone_tuning_setup(79, 2, z["vct_a"], z["lat"])
    for icpl in (0, 1, 2):
        o3 = np.asarray(oz.calc_o3_gems(zo3, tuning, *cp.gems_state(z), z["lat"], icpl_o3_tp=icpl, cfg=cfg))
        np.testing.assert_array_equal(np.isnan(o3), z["pres_ifc"][:, 1:] >= 110000.0)
        assert np.isnan(o3).any()
    # a tropopause in ICON's search but no 100 hPa level (votes V19, V38): whole columns, with the coupling on
    z = cp.load(BANK, "gems_low_top")
    zo3, tuning, lat = cp.gems_inputs(oz, z, 0)
    tropopause, level_100 = cp.icon_search(z)
    stops = tropopause & ~level_100
    assert stops.any() and not stops.all()
    for icpl in (0, 1, 2):
        o3 = np.asarray(oz.calc_o3_gems(zo3, tuning, *cp.gems_state(z), lat, icpl_o3_tp=icpl, cfg=cfg))
        np.testing.assert_array_equal(np.isnan(o3), np.repeat((stops & (icpl > 0))[:, None], o3.shape[1], axis=1))


@pytest.mark.parametrize("icpl", [1, 2])
def test_rejected_tropopause_without_a_100_hpa_level_leaves_ozone_alone(icpl):
    """ICON's 2 km check rejects the only candidate by less than the smoothing band (codex review of 46ddb3b114)."""
    pres = jnp.arange(11000.0, 18000.0, 1000.0)
    temp, o3 = jnp.array([218.0, 218.01, 220.0, 220.0, 230.0, 240.0, 250.0]), jnp.geomspace(1e-5, 1e-8, 7)
    for t, out in ((temp, o3), (temp.at[1].set(219.0), jnp.full(7, jnp.nan))):      # rejected; accepted, ICON aborts
        for cfg in (DEFAULT, HARD):
            np.testing.assert_array_equal(oz._tropopause_coupling(o3, t, pres, 5, 1.0, icpl, cfg), out)
    # the candidate has a partial weight here; no jump when the second level crosses 100 hPa (review of 4e4faa71f7)
    temp, pres = temp.at[1].set(217.65), pres - 2000.0
    above, below, inside = (oz._tropopause_coupling(o3, temp, pres.at[1].set(p), 5, 1.0, icpl, DEFAULT)
                            for p in (9999.999, 10000.001, 9900.0))
    np.testing.assert_allclose(above, below, rtol=1e-6)
    assert (jnp.abs(inside / below - 1.0) > 1e-3).any()


def test_unknown_options_raise():
    lat, vct_a = np.array([0.5]), np.linspace(70000.0, 0.0, 6)
    for irad, itune in ((0, 0), (6, 0), (5, 1), (79, 5), (7, -1)):
        with pytest.raises(ValueError, match="irad_o3|itune_o3"):
            oz.climatology_ozone_table(irad, itune, 1, 1, 0, 0)
        with pytest.raises(ValueError, match="irad_o3|itune_o3"):
            oz.ozone_tuning_setup(irad, itune, vct_a, lat)
    x, _ = _column("gems_bands", VARIANTS[1], 0)
    with pytest.raises(ValueError, match="icpl_o3_tp"):
        _ozone(x, 3, DEFAULT)
    with pytest.raises(ValueError, match="comparison_rel_width"):
        _ozone(x, 1, DEFAULT._replace(comparison_rel_width=-0.1))
    with pytest.raises(ValueError, match="calendar"):
        oz.time_interpolation_weights((2021, 1, 1, 0, 0, 0, 0), "julian")
    with pytest.raises(TypeError, match="calendar"):
        oz.time_interpolation_weights((2021, 1, 1, 0, 0, 0, 0))


def test_impossible_dates_raise():
    for *date, error in ((0, 1, 0, 0, ValueError), (13, 1, 0, 0, ValueError), (1, 0, 0, 0, ValueError),
                         (1, 1, 24, 0, ValueError), (1, 1, -1, 0, ValueError), (1, 1, 0, 60, ValueError),
                         (1, 1, 0, -1, ValueError), (1, 1.5, 0, 0, TypeError)):
        with pytest.raises(error, match="not a date|integer"):
            oz.gems_month_interpolation(*date)
        with pytest.raises(error, match="not a date|integer"):
            oz.time_interpolation_weights((2021, *date, 0, 0), "noleap")
