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
    assert "RESULT hard port: 347/347 arrays bitwise" in r.stdout
    assert f"RESULT mutants: {len(cp.MUTANTS)}/{len(cp.MUTANTS)} rejected" in r.stdout


# --- one column of a calc_o3_gems case as a function of its state ---

def _column(family, case, col):
    z = cp.load(BANK, family)
    c = list(z["case_name"]).index(case)
    zo3, tuning, lat = cp.gems_inputs(oz, z, c)
    one = slice(col, col + 1)
    tuning = tuning._replace(shapefunc_ozone=tuning.shapefunc_ozone[one])
    x = {k: jnp.asarray(z[k][one]) for k in ("pres_ifc", "dpres_mc", "pres", "temp", "k850")}
    return dict(x, zo3=jnp.asarray(zo3[one]), tuning=tuning, lat=lat[one], icpl=int(z["case_icpl_o3_tp"][c]))


def _ozone(x, cfg):
    return oz.calc_o3_gems(x["zo3"], x["tuning"], x["pres_ifc"], x["dpres_mc"], x["pres"], x["temp"], x["k850"],
                           x["lat"], icpl_o3_tp=x["icpl"], cfg=cfg)


def _projection(x, cfg):
    """Fixed random projection of the column's ozone (scaled to 1) as a function of relative
    pressure and absolute temperature changes at the full levels."""
    weights = np.random.default_rng(0).normal(size=x["pres"].shape)
    peak = float(jnp.max(_ozone(x, HARD)))

    def f(dlnp, dtemp):
        y = dict(x, pres=x["pres"] * (1.0 + dlnp), temp=x["temp"] + dtemp)
        return jnp.sum(weights * _ozone(y, cfg)) / peak

    return jax.jit(f), (jnp.zeros_like(x["pres"]), jnp.zeros_like(x["temp"]))


def _gradient_change(x):
    """Largest difference between the default and the hard-limit gradient, in either input."""
    soft, hard = (jax.grad(f, argnums=(0, 1))(*at) for f, at in (_projection(x, DEFAULT), _projection(x, HARD)))
    assert all(np.isfinite(g).all() for g in soft)
    return max(float(jnp.abs(a - b).max()) for a, b in zip(soft, hard))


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
    col, live = BANDS.index(band), 0
    for case in VARIANTS.values():
        if str(col) not in GAPS["all_default"].get(f"gems_bands/{case}", {}):
            continue                            # this switch belongs to the other coupling variant
        live += 1
        x = _column("gems_bands", case, col)
        f, at = _projection(x, DEFAULT)
        check_grads(f, at, order=1, modes=("fwd", "rev"), eps=1e-7, rtol=1e-4, atol=1e-6)
        assert _gradient_change(x) > 0.0
    assert live


def test_increment_cap_has_a_recorded_gap_and_a_gradient():
    """MIN(ozone_maxinc, .) alone: tuning on, coupling off."""
    case = "d05_79_2_0"
    gaps = GAPS["limiter_rel_width"][f"gems_columns/{case}"]
    col = int(max(gaps, key=gaps.get))
    x = _column("gems_columns", case, col)
    peak = float(jnp.max(_ozone(x, HARD)))

    def f(scale, cfg):
        return jnp.sum(_ozone(dict(x, zo3=x["zo3"] * scale), cfg)) / peak

    soft = jax.jit(lambda s: f(s, DEFAULT))
    check_grads(soft, (jnp.ones((1, 91)),), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-6, atol=1e-8)
    change = jax.grad(soft)(jnp.ones((1, 91))) - jax.grad(lambda s: f(s, HARD))(jnp.ones((1, 91)))
    assert float(jnp.abs(change).max()) > 0.0


def test_jit_equals_eager_at_the_default():
    for icpl, case in VARIANTS.items():
        x = _column("gems_bands", case, BANDS.index("wmo_depth"))
        kernel = cp.gems_kernel(oz)
        jitted = kernel(x["zo3"], x["tuning"], x["pres_ifc"], x["dpres_mc"], x["pres"], x["temp"], x["k850"],
                        x["lat"], icpl_o3_tp=icpl, cfg=DEFAULT)
        np.testing.assert_allclose(jitted, _ozone(x, DEFAULT), rtol=1e-12)


def test_coupled_ozone_stays_within_the_uncoupled_column():
    """The smooth coupling is a convex combination: no new extrema, so no negative ozone."""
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


def test_float32_stays_float32():
    x = _column("gems_bands", VARIANTS[2], BANDS.index("sharpness_full"))
    y = {k: v.astype(jnp.float32) if k in ("pres_ifc", "dpres_mc", "pres", "temp") else v for k, v in x.items()}
    o3 = _ozone(y, DEFAULT)
    assert o3.dtype == jnp.float32
    grad = jax.grad(lambda t: jnp.sum(_ozone(dict(y, temp=t), DEFAULT)))(y["temp"])
    assert grad.dtype == jnp.float32 and np.isfinite(grad).all()


# --- continuous level picks (vote V28): exact, checked between knots and one-sided at a knot ---

def test_interface_interpolation_gradient():
    half = oz.load_icon_ozone_tables()["zpresh"]
    zo3 = jnp.asarray(oz.climatology_ozone_columns(oz.climatology_ozone_table(79, 2, 7, 1, 0, 0), np.array([0.7])))
    scale = float(zo3.sum())

    def column(p):
        return oz.ozone_above_interfaces(zo3, p) / scale

    between = jnp.asarray(0.3 * half[1:91:7] + 0.7 * half[2:92:7])[None]
    check_grads(column, (between,), order=1, modes=("fwd", "rev"), eps=1e-4, rtol=1e-5)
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
    check_grads(f, at, order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-6)
    assert all(jnp.abs(g).max() > 0.0 for g in jax.grad(lambda *a: jnp.sum(f(*a) ** 2), argnums=(0, 1, 2))(*at))
    for k, eager in enumerate(f(*at)):
        np.testing.assert_allclose(jax.jit(f)(*at)[k], eager, rtol=1e-12)


def test_time_blend_is_linear():
    ext = jnp.asarray(cp.load(BANK, "timeint")["ext_o3"])
    w = oz.time_interpolation_weights((2021, 3, 5, 6, 0, 0, 0))
    g = jax.grad(lambda e: oz.o3_timeint(e, *w).sum())(ext)
    np.testing.assert_allclose(g.sum(axis=(0, 1)) / ext[..., 0].size, np.eye(14)[2] * w[0] + np.eye(14)[3] * w[1])


# --- the static side and the edges of the domain ---

def test_climatology_is_a_plausible_total_ozone_column():
    kg_m2_per_du = 2.6867e20 / constants.N_A_icon * constants.M_gas_ecrad["o3"] * 1e-3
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
    # a tropopause but no 100 hPa level (vote V19): NaN columns only there, and only with the coupling on
    z = cp.load(BANK, "gems_low_top")
    zo3, tuning, lat = cp.gems_inputs(oz, z, 0)
    nan = [np.isnan(np.asarray(oz.calc_o3_gems(zo3, tuning, *cp.gems_state(z), lat, icpl_o3_tp=i, cfg=cfg)))
           for i in (0, 1, 2)]
    assert not nan[0].any()
    for n in nan[1:]:
        assert n.any() and (n.all(axis=1) == n.any(axis=1)).all()
        assert not n[np.abs(np.rad2deg(lat)) <= 25.0].any()


def test_unknown_options_raise():
    lat, vct_a = np.array([0.5]), np.linspace(70000.0, 0.0, 6)
    for irad, itune in ((0, 0), (6, 0), (5, 1), (79, 5), (7, -1)):
        with pytest.raises(ValueError, match="irad_o3|itune_o3"):
            oz.climatology_ozone_table(irad, itune, 1, 1, 0, 0)
        with pytest.raises(ValueError, match="irad_o3|itune_o3"):
            oz.ozone_tuning_setup(irad, itune, vct_a, lat)
    x = _column("gems_bands", VARIANTS[1], 0)
    with pytest.raises(ValueError, match="icpl_o3_tp"):
        _ozone(dict(x, icpl=3), DEFAULT)
    with pytest.raises(ValueError, match="comparison_rel_width"):
        _ozone(x, DEFAULT._replace(comparison_rel_width=-0.1))
    with pytest.raises(ValueError, match="calendar"):
        oz.time_interpolation_weights((2021, 1, 1, 0, 0, 0, 0), "julian")
    with pytest.raises(ValueError, match="not a date"):
        oz.gems_month_interpolation(13, 1, 0, 0)
