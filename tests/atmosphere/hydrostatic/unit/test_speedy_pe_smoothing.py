"""SPEEDY with the spectral PE's smoothing (``SpeedyDycoreConfig.pe_smoothing``)."""
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.atmosphere.dynamics.gcm.spectral_pe import compute_spectral_filter
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid, spectral_hyperdiffusion_3d
from legoesm.grids.vertical import create_sigma_coordinate

STEP = 1800.0
SMOOTHING = (STEP, 2.5e15, 2, 0.01, 8)


@pytest.fixture(autouse=True)
def fp64():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _damped(grid, cfg, dt):
    """Fraction of vor, div and T one zero-tendency step keeps, below the top
    level (which also has SPEEDY's own drag and del^2)."""
    sigma = create_sigma_coordinate(8)
    ops = sp.speedy_operators(grid, sigma, cfg)
    state = sp.speedy_rest_state(grid, sigma, cfg=cfg)
    one = jnp.ones_like(state.T_hat.data)
    state = state._replace(**{k: getattr(state, k).replace(data=one)
                              for k in ("vor_hat", "div_hat", "T_hat")})
    zero = jnp.zeros_like(one)
    out = sp.speedy_diffuse(sp._Tend(zero, zero, zero, zero[:, 0]), state, ops, cfg, dt, grid)
    return [np.asarray(1.0 + dt * getattr(out, k))[:, 1:] for k in ("vor", "div", "T")]


def test_one_step_keeps_what_the_spectral_pe_keeps():
    grid = create_gaussian_grid(21)
    ones = jnp.ones((grid.ls.shape[0], 1))
    rate = spectral_hyperdiffusion_3d(grid, ones, SMOOTHING[1], SMOOTHING[2])
    keep = np.asarray(jnp.exp(STEP * rate) * compute_spectral_filter(
        grid.ls.astype(jnp.float64), 21.0, order=SMOOTHING[4],
        cutoff_fraction=SMOOTHING[3])[:, None])
    assert keep.min() < 0.011 and keep.max() == 1.0
    for got in _damped(grid, sp.SpeedyDycoreConfig(pe_smoothing=SMOOTHING), STEP):
        np.testing.assert_allclose(got, np.broadcast_to(keep, got.shape), rtol=1e-10)
    # control: SPEEDY's own damping does not satisfy the identity
    for got in _damped(grid, sp.SpeedyDycoreConfig(), STEP):
        assert np.abs(got - keep).max() > 0.05


def test_leapfrog_at_half_the_step_damps_over_the_whole_step(monkeypatch):
    """SPEEDY at 900 s matches a 1800 s spectral PE exactly: 2 dt = step_s."""
    grid, sigma = create_gaussian_grid(5), create_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig(pe_smoothing=SMOOTHING)
    ops = sp.speedy_operators(grid, sigma, cfg)
    state = sp.speedy_rest_state(grid, sigma, cfg=cfg)
    carry = sp.speedy_carry(state, state, grid, sigma.dsigma)
    seen, diffuse = [], sp.speedy_diffuse
    monkeypatch.setattr(sp, "speedy_diffuse",
                        lambda t, s, o, c, dt, g=None: seen.append(dt) or diffuse(t, s, o, c, dt, g))
    sp.speedy_leapfrog_step(carry, grid, sigma, ops, cfg, STEP / 2)
    assert seen == [STEP]


def test_default_keeps_speedy_rates_and_global_means():
    grid, sigma = create_gaussian_grid(21), create_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    assert cfg.pe_smoothing is None
    ops = sp.speedy_operators(grid, sigma, cfg)
    ls = np.asarray(grid.ls, np.float64)
    own = (ls * (ls + 1) / (21 * 22)) ** 4 / (2.4 * 3600)
    np.testing.assert_array_equal(ops.dmp, own)
    np.testing.assert_array_equal(ops.dmpd, own)
    new = sp.speedy_operators(grid, sigma, cfg._replace(pe_smoothing=SMOOTHING))
    assert [f for f in ops._fields if f not in ("sigma", "fv")
            and not np.array_equal(getattr(ops, f), getattr(new, f))] == ["dmp", "dmpd"]
    assert float(new.dmp[ls == 0][0]) == 0.0 and np.all(np.asarray(new.dmp) >= 0)


def test_t63_rates_match_the_scored_forecasts():
    """Rates [1/day] printed by the forecast probe scored on 2026-12-24."""
    grid = create_gaussian_grid(63)
    r = sp.pe_smoothing_rate(grid, SMOOTHING) * 86400
    got = [round(float(r[np.asarray(grid.ls) == n][0]), 4) for n in (20, 30, 40, 63)]
    assert got == [0.0459, 0.7029, 6.6072, 4969.9106]


def test_no_filter_and_bad_values():
    grid = create_gaussian_grid(8)
    hyper_only = sp.pe_smoothing_rate(grid, (STEP, 2.5e15, 2, 0.0, 8))
    assert np.isfinite(hyper_only).all()
    assert np.all(hyper_only <= sp.pe_smoothing_rate(grid, SMOOTHING))
    np.testing.assert_array_equal(sp.pe_smoothing_rate(grid, (STEP, 0.0, 2, 0.0, 8)), 0.0)
    for bad in ((0.0, 2.5e15, 2, 0.01, 8), (float("nan"), 2.5e15, 2, 0.01, 8),
                (STEP, -1.0, 2, 0.01, 8), (STEP, 2.5e15, 2, 1.5, 8),
                (STEP, 2.5e15, 0, 0.01, 8), (STEP, 2.5e15, 2, 0.01, 0),
                (STEP, float("inf"), 2, 0.01, 8), (STEP, 1e30, 2, 0.01, 8)):
        with pytest.raises(ValueError, match="pe_smoothing"):
            sp.pe_smoothing_rate(grid, bad)
