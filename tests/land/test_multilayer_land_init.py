"""Aridity-aware cold-start soil moisture for the multilayer (Richards) land tile.

``aridity_theta_init`` fixes the issue-#730 day-8 blowup: the legacy
moisture-uniform ``0.5 * theta_sat`` seed left subtropical deserts holding
rainforest-scale water, so a hot bare-soil skin drove runaway potential
evaporation.  The helper anchors the initial plant-available water to the
near-surface RH of the IC atmosphere, mapped into ``[theta_wp, theta_fc]``.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from legoesm.land import aridity_theta_init, init_multilayer_land_state
from legoesm.land.multilayer_land import lift_to_dry_floor
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.richards import dry_floor
from legoesm.land.soil_hydraulics import theta_from_psi


def test_endpoints_map_to_wilting_and_field_capacity():
    """RH=0 -> wilting point (arid); RH=1 -> field capacity (saturated air)."""
    wp, fc = 0.12, 0.30
    assert float(aridity_theta_init(0.0, wp, fc)) == pytest.approx(wp)
    assert float(aridity_theta_init(1.0, wp, fc)) == pytest.approx(fc)
    assert float(aridity_theta_init(0.5, wp, fc)) == pytest.approx(0.5 * (wp + fc))


def test_clipped_outside_unit_interval():
    """Out-of-range RH is clipped so theta stays within [theta_wp, theta_fc]."""
    wp, fc = 0.12, 0.30
    assert float(aridity_theta_init(-0.4, wp, fc)) == pytest.approx(wp)
    assert float(aridity_theta_init(1.7, wp, fc)) == pytest.approx(fc)


def test_monotonic_increasing_in_rh():
    rh = jnp.linspace(0.0, 1.0, 11)
    theta = np.asarray(aridity_theta_init(rh, 0.1, 0.35))
    assert np.all(np.diff(theta) > 0.0)


def test_per_column_arrays_broadcast():
    """Per-column RH and per-column thresholds combine element-wise."""
    rh = jnp.array([0.05, 0.5, 0.95])          # desert, mid, humid
    wp = jnp.array([0.10, 0.12, 0.14])
    fc = jnp.array([0.28, 0.30, 0.32])
    theta = np.asarray(aridity_theta_init(rh, wp, fc))
    assert theta.shape == (3,)
    # each column lands inside its own [wp, fc] band, and the arid column is the driest
    assert np.all((theta >= np.asarray(wp) - 1e-9) & (theta <= np.asarray(fc) + 1e-9))
    assert theta[0] < theta[1] < theta[2]


def test_arid_column_starts_near_wilting_not_legacy_seed():
    """The whole point: a desert now starts near wilting, so the tile's beta
    (=beta_min + (1-beta_min)*w_frac, w_frac the plant-available saturation) is
    at its floor from step 1 -- beta multiplies q_sat(T_skin), the runaway lever.
    The legacy uniform 0.5*theta_sat seed instead starts well up the beta ramp."""
    wp, fc, theta_sat, theta_r = 0.12, 0.30, 0.45, 0.05
    legacy = 0.5 * theta_sat                    # 0.225 -- the old uniform seed
    arid = float(aridity_theta_init(0.1, wp, fc))   # low-RH desert

    def w_frac(theta):                          # plant-available saturation -> beta ramp
        return np.clip((theta - wp) / (fc - wp), 0.0, 1.0)

    assert w_frac(arid) < 0.2                    # desert beta pinned near the floor
    assert w_frac(legacy) > 0.5                   # legacy seed half-way up the ramp
    # extractable water (what the evap limiter caps against) is also strictly lower
    depth, rho_w = 3.0, 1000.0
    assert (arid - theta_r) * depth * rho_w < (legacy - theta_r) * depth * rho_w


def test_seed_is_a_valid_richards_state():
    """theta_init in [wp, fc] stays within [theta_r, theta_sat] -> finite psi."""
    cfg = MultiLayerLandConfig()
    ncol = 4
    wp = jnp.full((ncol, 1), 0.12)
    fc = jnp.full((ncol, 1), 0.30)
    rh = jnp.array([0.0, 0.3, 0.7, 1.0]).reshape(ncol, 1)
    theta_init = aridity_theta_init(rh, wp, fc)
    state = init_multilayer_land_state(ncol, cfg, T_init=290.0, theta_init=theta_init)
    theta = np.asarray(state.theta_soil)
    assert theta.shape == (ncol, cfg.soil_grid.n_layers)
    assert np.all(np.isfinite(np.asarray(state.psi_soil)))
    assert np.all((theta >= cfg.hydraulics.theta_r) & (theta <= cfg.hydraulics.theta_sat))
    # row 0 (RH=0) drier than row 3 (RH=1)
    assert theta[0, 0] < theta[3, 0]


def test_differentiable():
    """Pure + differentiable (the tile trains through the land init in calibration)."""
    g = jax.grad(lambda rh: jnp.sum(aridity_theta_init(rh, 0.12, 0.30)))
    # d(theta)/d(rh) = (fc - wp) inside (0,1)
    assert float(g(jnp.array(0.5))) == pytest.approx(0.30 - 0.12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("seed", ["issue", "residual", "just_below"])
def test_rejects_below_floor_initial_water(dtype, seed):
    """Original three-column IC and even one ULP below the solver floor fail."""
    cfg = MultiLayerLandConfig()
    cfg = cfg._replace(hydraulics=cfg.hydraulics._replace(
        theta_r=jnp.asarray(cfg.hydraulics.theta_r, dtype=dtype),
        theta_sat=jnp.asarray(cfg.hydraulics.theta_sat, dtype=dtype)))
    floor = dry_floor(cfg.hydraulics)[1]
    theta = {"issue": jnp.asarray(0.03, dtype=dtype),
             "residual": cfg.hydraulics.theta_r,
             "just_below": jnp.nextafter(floor, jnp.asarray(0.0, dtype=dtype))}[seed]
    assert bool(theta < floor)
    with pytest.raises(ValueError, match="theta_init.*Richards dry floor.*m3/m3") as err:
        init_multilayer_land_state(3, cfg, theta_init=theta)
    assert "dry_floor(config.hydraulics)[1]" in str(err.value)
    assert "Minimum theta_init=" in str(err.value)


@pytest.mark.parametrize("shape", [(3, 1), (1, 8), (3, 8)])
def test_spatial_floor_is_checked_cell_by_cell(shape):
    """A low cell can be above the global minimum and still invalid locally."""
    cfg = MultiLayerLandConfig()
    tr = jnp.linspace(0.05, 0.12, np.prod(shape)).reshape(shape)
    cfg = cfg._replace(hydraulics=cfg.hydraulics._replace(theta_r=tr))
    floor = jnp.broadcast_to(dry_floor(cfg.hydraulics)[1], (3, 8))
    good = init_multilayer_land_state(3, cfg, theta_init=floor)
    np.testing.assert_array_equal(good.theta_soil, floor)
    np.testing.assert_allclose(theta_from_psi(good.psi_soil, cfg.hydraulics),
                               floor, rtol=0.0, atol=1e-12)
    bad = floor.at[-1, -1].set(jnp.nextafter(floor[-1, -1], 0.0))
    assert float(bad[-1, -1]) > float(jnp.min(floor))
    with pytest.raises(ValueError, match="Richards dry floor"):
        init_multilayer_land_state(3, cfg, theta_init=bad)


def test_jitted_initialization_rejects_invalid_water_and_preserves_valid_gradients():
    cfg = MultiLayerLandConfig()
    init = jax.jit(lambda theta: init_multilayer_land_state(3, cfg, theta_init=theta))
    valid = jnp.array(0.3)
    st = init(valid)
    np.testing.assert_array_equal(st.theta_soil, jnp.full((3, 8), valid))
    grad = jax.jit(jax.grad(lambda theta: jnp.sum(init(theta).theta_soil)))
    assert float(grad(valid)) == 24.0
    # block_until_ready ensures the runtime check has completed before assertion.
    with pytest.raises(Exception, match="theta_init is below the Richards dry floor"):
        init(jnp.array(0.03)).theta_soil.block_until_ready()


@pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs float64 hydraulics")
def test_float32_state_at_cast_floor_is_accepted():
    """The production cold start seeds max(seed, floor.astype(float32)); with
    float64 per-column hydraulics about half those floors round down, and the
    float32 state must still be accepted."""
    cfg = MultiLayerLandConfig()
    tr = jnp.asarray(np.random.default_rng(0).uniform(0.02, 0.15, (64, 1)),
                     dtype=jnp.float64)
    cfg = cfg._replace(hydraulics=cfg.hydraulics._replace(theta_r=tr))
    floor64 = jnp.asarray(dry_floor(cfg.hydraulics)[1])
    floor32 = floor64.astype(jnp.float32)
    assert bool(jnp.any(floor32.astype(floor64.dtype) < floor64))
    st = init_multilayer_land_state(64, cfg, theta_init=floor32)
    assert st.theta_soil.dtype == jnp.float32
    below = jnp.nextafter(floor32, jnp.float32(0.0))
    with pytest.raises(ValueError, match="Richards dry floor"):
        init_multilayer_land_state(64, cfg, theta_init=below)


def test_integer_zero_initial_water_is_rejected():
    """An integer seed must not round the floor to zero and pass."""
    with pytest.raises(ValueError, match="Richards dry floor"):
        init_multilayer_land_state(3, MultiLayerLandConfig(), theta_init=0)


@pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs float64 seeds")
@pytest.mark.parametrize("seed_dtype", [jnp.float32, jnp.float64])
def test_cold_start_lift_is_accepted_in_both_seed_dtypes(seed_dtype):
    """The driver's cold-start lift (float32 storage) yields a state the init
    guard accepts, for float32 and float64 seeds alike."""
    cfg = MultiLayerLandConfig()
    tr = jnp.asarray(np.random.default_rng(1).uniform(0.02, 0.15, (64, 1)),
                     dtype=jnp.float64)
    cfg = cfg._replace(hydraulics=cfg.hydraulics._replace(theta_r=tr))
    seed = jnp.zeros((64, 1), dtype=seed_dtype)
    theta = lift_to_dry_floor(seed, cfg.hydraulics, jnp.float32)
    assert theta.dtype == seed_dtype
    init_multilayer_land_state(64, cfg, theta_init=theta)
