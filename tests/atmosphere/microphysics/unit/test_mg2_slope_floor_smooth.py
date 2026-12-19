"""RULE 5 argument floor: synthetic columns straddling its predicted-N switch.

The outer PSD clamps hide the default floor's forward change to roundoff.
Pin the argument gap as well: otherwise reverting this fix passes vacuously.
Reference: CAM6 micro_mg_utils.F90:481-516, size_dist_param_basic_line.
No fixture/oracle tolerance is relaxed.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.microphysics import _warm_rain as W
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
from legoesm.atmosphere.physics.microphysics.morrison import resolve_morrison_flavor
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

@pytest.fixture(autouse=True)
def _science_precision():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(previous)


WIDTH = MorrisonConfig._field_defaults["mg2_slope_floor_rel_width"]
RATIOS = np.array([0., .9, .975, 1., 1.025, 1.1, 2.])
# Each synthetic column's relative argument mismatch vs the hard floor.
ARG_GAPS = np.array([0., 0., 0.01376977848101266, .025,
                     0.01400557061126167, 0.00005411255411255, 0.])


def _switch_gap(dtype=jnp.float64):
    lo = jnp.asarray(500., dtype)
    floor = (lo * W._MG2_SLOPE_ARG_FLOOR_FRAC) ** 3
    arg = jnp.asarray(RATIOS, dtype) * floor
    hard = jnp.maximum(arg, floor)
    soft = W._mg2_slope_argument(arg, lo, WIDTH)
    # This assertion is also the revert control for invariant-only tests.
    assert float(soft[3]) > float(hard[3])
    return soft / hard - 1


def test_hard_limit_matches_reference_and_has_smooth_default():
    _switch_gap()
    q = jnp.full(7, 1e-6)
    cfg = resolve_morrison_flavor(MorrisonConfig())
    lo, hi, shape = cfg.lams_min, cfg.lams_max, np.pi * cfg.rho_snow
    n = jnp.asarray(RATIOS) * (lo * .01) ** 3 * q / shape
    raw = (shape * np.asarray(n) / np.asarray(q)) ** (1 / 3)
    lam = np.clip(raw, lo, hi)
    nadj = np.where((raw < lo) | (raw > hi), lam**3 * np.asarray(q) / shape, n)
    got = W._mg2_size_dist_basic(q, n, shape, lo, hi, floor_rel_width=0.)
    np.testing.assert_allclose(got, [nadj, lam], rtol=1e-13, atol=0.)
    floor = (lo * .01)**3
    np.testing.assert_array_equal(W._mg2_slope_argument(jnp.asarray(RATIOS)*floor, lo, 0.),
                                  np.maximum(RATIOS*floor, floor))
    assert float(jax.grad(lambda x: W._mg2_slope_argument(x, lo, 0.))(
        jnp.asarray(floor))) == 0.
    # Banked RUNNING CAM6 oracle, not merely a second copy of the formula.
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'tests/atmosphere/microphysics/oracle_fixtures/mg2_ice_snow.npz') as fx:
        i = {k[6:]: jnp.asarray(v) for k, v in fx.items() if k.startswith('pt_in_')}
        cfg = resolve_morrison_flavor(MorrisonConfig(morrison_flavor='mg',
                                                    mg2_slope_floor_rel_width=0.))
        got = W.mg2_inprecip_snow(i['qs'], i['ns'], i['precip_frac'], cfg, jnp.inf)
        for value, name in zip(got, ('qsic', 'nsic', 'lams', 'n0s')):
            np.testing.assert_allclose(value, fx['pt_out_'+name], rtol=1e-10, atol=0.)



def test_stored_gap_per_synthetic_column(tmp_path, monkeypatch):
    assert WIDTH == .1
    import json
    import sys
    from scripts.validate.oracle.morrison_mg2_ice_snow import slope_floor
    monkeypatch.setattr(sys, 'argv', ['slope_floor', '--output-dir', str(tmp_path)])
    slope_floor.main()
    stamped = json.loads((tmp_path/'slope_floor.json').read_text())
    assert stamped['synthetic'] is True and stamped['dtype'] == 'float64'
    np.testing.assert_allclose(stamped['widths']['0.1']['argument_relative_gap'],
                               ARG_GAPS, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(_switch_gap(), ARG_GAPS, rtol=1e-6, atol=1e-12)
    cfg = resolve_morrison_flavor(MorrisonConfig())
    q = jnp.full(7, 1e-6)
    n = jnp.asarray(RATIOS) * (cfg.lams_min * .01)**3 * q / (np.pi * cfg.rho_snow)
    soft = W.mg2_snow_slope(q, n, cfg)
    hard = W.mg2_snow_slope(q, n, cfg._replace(mg2_slope_floor_rel_width=0.))
    # Stored per-column production-output gap: outer slope clamp saturates.
    np.testing.assert_allclose(np.asarray(soft) / np.asarray(hard)-1., np.zeros((2, 7)),
                               rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(soft[0], soft[1]**3*q/(np.pi*cfg.rho_snow), rtol=1e-13)
    n_ice = jnp.asarray(RATIOS) * (1000. * .01)**3 * q / (np.pi * cfg.rho_cloud_ice)
    soft_ice = W.mg2_ice_slope(q, n_ice, cfg.rho_cloud_ice, 5e-4,
                              log_width=cfg.mg2_ice_slope_log_width,
                              floor_rel_width=WIDTH)
    hard_ice = W.mg2_ice_slope(q, n_ice, cfg.rho_cloud_ice, 5e-4,
                              log_width=cfg.mg2_ice_slope_log_width,
                              floor_rel_width=0.)
    np.testing.assert_allclose(np.asarray(soft_ice)/np.asarray(hard_ice)-1., np.zeros((2, 7)),
                               rtol=1e-6, atol=1e-12)



def test_gradient_through_predicted_number_and_traced_bound():
    _switch_gap()
    def f(x, bound):
        # x is predicted N / N_floor; bound is lam_min / reference lam_min.
        return W._mg2_slope_argument(x * 125., bound * 500., WIDTH) / 125.
    x, bound = jnp.asarray(.975), jnp.asarray(1.)
    check_grads(f, (x, bound), order=2, modes=["fwd", "rev"],
                eps=1e-5, rtol=1e-5, atol=1e-6)
    grad = jax.grad(f, argnums=(0, 1))(x, bound)
    assert all(np.isfinite(g) and float(g) != 0. for g in grad)
    across = jax.vmap(jax.grad(lambda x: f(x, bound)))(
        jnp.asarray([1.-1e-6, 1.+1e-6]))
    assert np.isfinite(across).all() and np.all(np.asarray(across) > 0.)
    np.testing.assert_allclose(across[0], across[1], rtol=1e-4, atol=0.)

    # The full snow PSD still carries a finite, nonzero derivative through
    # the floor (tiny because the outer lower-slope clamp is saturated).
    cfg = resolve_morrison_flavor(MorrisonConfig())
    nf = 125.*1e-6/(np.pi*cfg.rho_snow)
    g = jax.grad(lambda x: W.mg2_snow_slope(jnp.asarray(1e-6), x*nf, cfg)[1])(x)
    assert np.isfinite(g) and float(g) != 0.


def test_fp32_values_gradients_and_traced_dcs():
    cfg = resolve_morrison_flavor(MorrisonConfig())
    with jax.enable_x64(False):
        set_policy(PrecisionPolicy.fp32())
        np.testing.assert_allclose(_switch_gap(jnp.float32), ARG_GAPS, rtol=2e-3, atol=2e-7)
        g = jax.grad(lambda x: W._mg2_slope_argument(x*125., 500., WIDTH)/125.)(
            jnp.asarray(.975, jnp.float32))
        assert np.isfinite(g) and 0. < float(g) < 1.

        q = jnp.asarray(1e-6, jnp.float32)
        def f(n, dcs):
            out = W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, dcs, log_width=.01,
                                  floor_rel_width=WIDTH)
            return jnp.stack(out)
        for n in (0., 1e-30, 1e-6, 1e5):
            args = (jnp.asarray(n, jnp.float32), jnp.asarray(5e-4, jnp.float32))
            got = jax.jit(f)(*args)
            assert got.dtype == jnp.float32 and np.isfinite(got).all()
            grads = jax.jacrev(f, argnums=(0, 1))(*args)
            assert all(np.isfinite(g).all() for g in grads)
            np.testing.assert_allclose(got, f(*args), rtol=3e-6)


def test_water_storage_plus_fallout_closes_and_width_reaches_ice(monkeypatch):
    _switch_gap()
    cfg = resolve_morrison_flavor(MorrisonConfig())
    q = jnp.full((2, 4), 1e-6)
    rho = jnp.ones_like(q)
    ph = jnp.broadcast_to(jnp.linspace(1e4, 9e4, 5), (2, 5))
    n = q * (1000.*.01)**3 / (np.pi * cfg.rho_cloud_ice)
    seen = []
    real = W._mg2_slope_argument
    def spy(arg, bound, width):
        seen.append(width)
        return real(arg, bound, width)
    monkeypatch.setattr(W, "_mg2_slope_argument", spy)
    for width in (0., WIDTH):
        out = W.mg2_ice_sedimentation(q, n, rho, rho, ph, 60., 20,
            cfg._replace(mg2_slope_floor_rel_width=width), 5e-4,
            presence_top=cfg.mg2_presence_ramp_top, slope_log_width=cfg.mg2_ice_slope_log_width)
        dqi, _, dqv, _, sfc, _ = out
        residual = jnp.sum((dqi+dqv)*jnp.diff(ph)/constants.g, axis=1)+sfc
        print("water_budget_residual_kg_m2_s", width, np.asarray(residual).tolist(),
              "surface_fallout_kg_m2_s", np.asarray(sfc).tolist())
        assert np.isfinite(residual).all()
        np.testing.assert_allclose(residual, 0., atol=1e-20)
        assert np.all(np.asarray(sfc) > 0.)  # a real, nonzero exported mass flux
        # Plant an unrecorded 10% loss of that surface flux: the same closure
        # assertion must fire, independently of the floor-reversion guard.
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(residual - .1*sfc, 0., atol=1e-20)

        np.testing.assert_array_equal(q, np.full((2, 4), 1e-6))
    assert seen == [0., WIDTH]


def test_amip_cli_production_and_pipeline_thread_the_width():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import build_arg_parser, build_config_from_args
    parser = build_arg_parser()
    root = Path(__file__).resolve().parents[4]
    deck = load_yaml_config(root/'config/amip/amip_production.yaml', parser)
    assert deck['morrison_mg2_slope_floor_rel_width'] == WIDTH
    for width in (WIDTH, 0., .25):
        args = parser.parse_args(['--morrison-mg2-slope-floor-rel-width', str(width)])
        c = build_config_from_args(args)
        assert c.morrison_mg2_slope_floor_rel_width == width
        m = thread_morrison_scalars(c, 'morrison', MorrisonConfig())
        assert m.mg2_slope_floor_rel_width == width
    assert ExperimentConfig._field_defaults['morrison_mg2_slope_floor_rel_width'] == WIDTH
    _switch_gap()


def test_ice_number_adjustment_uses_the_same_visible_smoothed_slope():
    cfg = resolve_morrison_flavor(MorrisonConfig())
    q = jnp.asarray(1e-6)
    n = q * (1000.*.01)**3 / (np.pi * cfg.rho_cloud_ice)
    # Broader *outer* slope width exposes the argument floor. At the
    # production outer width the forward correction is below roundoff.
    soft = W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, 5e-4, log_width=1.,
                          floor_rel_width=WIDTH)
    hard = W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, 5e-4, log_width=1.,
                          floor_rel_width=0.)
    assert float(soft[0]) > float(hard[0]) and float(soft[1]) > float(hard[1])
    np.testing.assert_allclose(soft[0], soft[1]**3*q/(np.pi*cfg.rho_cloud_ice), rtol=1e-13)


def test_fp32_default_width_leaves_final_slope_and_number_unchanged():
    cfg = resolve_morrison_flavor(MorrisonConfig())
    with jax.enable_x64(False):
        set_policy(PrecisionPolicy.fp32())
        _switch_gap(jnp.float32)
        q = jnp.full(7, 1e-6, jnp.float32)
        ratios = jnp.asarray(RATIOS, jnp.float32)

        def snow(width):
            n = ratios * (cfg.lams_min * .01)**3 * q / (np.pi * cfg.rho_snow)
            return W.mg2_snow_slope(q, n, cfg._replace(mg2_slope_floor_rel_width=width))

        def ice(width):
            n = ratios * (1000. * .01)**3 * q / (np.pi * cfg.rho_cloud_ice)
            return W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, 5e-4,
                                   log_width=cfg.mg2_ice_slope_log_width,
                                   floor_rel_width=width)

        for final in (snow, ice):
            for soft, hard in zip(final(WIDTH), final(0.), strict=True):
                assert soft.dtype == jnp.float32 and np.all(np.asarray(hard) > 0.)
                np.testing.assert_allclose(soft, hard, rtol=1e-6, atol=0.)


@pytest.mark.parametrize("width", [-0.1, 1.5, float("nan")])
def test_driver_rejects_width_outside_unit_range(width):
    from tests.unit.test_cam6_cloud_fraction import _exp_cfg
    cfg = _exp_cfg(microphysics="morrison", morrison_warm_rain_incloud=True,
                   morrison_mg2_slope_floor_rel_width=width)
    with pytest.raises(ValueError, match="morrison_mg2_slope_floor_rel_width must be a finite"):
        cfg.validate_strict()
