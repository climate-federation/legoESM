"""Regression tests for post-merge Codex and Claude review findings.

Covers:
1. Atmospheric drag sign in ``functional_rollout.py``: eastward wind over
   resting water must decelerate (``u_new < u_old``).
2. Native ``CGridLatLonHydrostaticState`` staggered ``u``/``v`` shapes in
   ``functional_rollout.py``, including nonuniform ``p_s`` face-mass
   interpolation (``(g / dp_face) * tau_face * dt``).
3. fp32 slab ocean carry + float64 cross-grid conservative remap weights stays
   dtype-stable inside ``jax.lax.scan``.
4. ``step_surface_fn`` guard rejects unimplemented multi-tile surface stepping
   instead of double-charging ocean/land tiles.
5. ``ShardedRegridWeights1D`` and ``ShardedRegridWeights2D`` can be passed as
   explicit ``jax.jit`` arguments (not closed over) without
   ``TracerBoolConversionError``.
6. ``build_spmd_train_step(..., n_accum=2)`` applies the representable mean
   of two finite microbatch gradients whose plain sum would overflow.
7. ``conservation_accumulator(ref)`` preserves ``float64`` for 64-bit / CPU
   reference arrays even when the default backend lacks float64 (e.g. Apple
   MPS with CPU spectral fallback).
8. ``SpectralSWModel._spectral_filter`` remains uncommitted on uncommitted
   grids so states placed on secondary CPU devices do not hit device mismatch.
"""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import Mesh

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonHydrostaticState,
)
from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
    SpectralSWConfig,
    SpectralShallowWaterModel,
    williamson_test2_spectral,
)
from legoesm.core.conservation import conservation_accumulator
from legoesm.core.state import HydrostaticState
from legoesm.coupler.config import CouplerConfig
from legoesm.coupler.grid_remap import (
    prepare_sharded_regrid_weights,
    remap_field,
    remap_field_sharded,
)
from legoesm.coupler.grid_remap_2d import (
    prepare_sharded_regrid_weights_2d,
    remap_field_sharded_2d,
)
from legoesm.driver.functional_rollout import (
    CoupledFunctionalCarry,
    _apply_atm_surface_flux_tendency,
    integrate_coupled_functional,
    make_coupled_functional_step,
)
from legoesm.grids.conservative_regrid import compute_overlap_weights
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.ocean.simple_ocean import SimpleOceanConfig, SlabOceanState
from legoesm.training.data_parallel import build_spmd_train_step


@pytest.fixture(autouse=True)
def _scoped_x64():
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _make_latlon_atm_state(n_lat: int, n_lon: int, n_lev: int, u0: float = 10.0, dtype=jnp.float64):
    shape3 = (n_lat, n_lon, n_lev)
    shape2 = (n_lat, n_lon)
    return HydrostaticState(
        u=jnp.full(shape3, u0, dtype=dtype),
        v=jnp.zeros(shape3, dtype=dtype),
        T=jnp.full(shape3, 285.0, dtype=dtype),
        p_s=jnp.full(shape2, 101325.0, dtype=dtype),
        phis=jnp.zeros(shape2, dtype=dtype),
    )


def _make_cgrid_atm_state(n_lat: int, n_lon: int, n_lev: int, u0: float = 10.0, dtype=jnp.float64):
    return CGridLatLonHydrostaticState(
        u=jnp.full((n_lat, n_lon + 1, n_lev), u0, dtype=dtype),
        v=jnp.zeros((n_lat + 1, n_lon, n_lev), dtype=dtype),
        T=jnp.full((n_lat, n_lon, n_lev), 285.0, dtype=dtype),
        p_s=jnp.full((n_lat, n_lon), 101325.0, dtype=dtype),
        phis=jnp.zeros((n_lat, n_lon), dtype=dtype),
    )


def test_functional_rollout_atm_drag_decelerates_eastward_wind():
    """Positive eastward wind over resting ocean must decelerate, not accelerate."""
    n_lat, n_lon, n_lev = 4, 8, 3
    sigma = create_sigma_coordinate(n_lev)
    atm0 = _make_latlon_atm_state(n_lat, n_lon, n_lev, u0=12.0, dtype=jnp.float64)
    ocn0 = SlabOceanState(
        T_sfc=jnp.full((n_lat, n_lon), 288.0, dtype=jnp.float64),
        T_deep=jnp.full((n_lat, n_lon), 278.0, dtype=jnp.float64),
    )

    step_fn = make_coupled_functional_step(
        atm_step_fn=lambda s, dt: s,
        sigma=sigma,
        atm_dt=600.0,
        n_atm_substeps=1,
        slab_ocean_config=SimpleOceanConfig(),
        coupler_config=CouplerConfig(),
    )
    carry_final = integrate_coupled_functional(
        CoupledFunctionalCarry(atm_state=atm0, ocean_state=ocn0),
        step_fn,
        n_segments=1,
    )
    u_before = float(jnp.mean(atm0.u[..., -1]))
    u_after = float(jnp.mean(carry_final.atm_state.u[..., -1]))
    assert u_after < u_before, f"Expected surface drag to decelerate wind: {u_after} vs {u_before}"
    assert u_after > 0.0, f"Unexpected wind reversal in 600s step: {u_after}"


def test_functional_rollout_native_cgrid_staggered_uv_and_nonuniform_ps():
    """Native CGridLatLonHydrostaticState uses separate stress/mass face interpolation."""
    n_lat, n_lon, n_lev = 4, 8, 3
    sigma = create_sigma_coordinate(n_lev)
    atm0 = _make_cgrid_atm_state(n_lat, n_lon, n_lev, u0=8.0, dtype=jnp.float64)
    ocn0 = SlabOceanState(
        T_sfc=jnp.full((n_lat, n_lon), 288.0, dtype=jnp.float64),
        T_deep=jnp.full((n_lat, n_lon), 278.0, dtype=jnp.float64),
    )
    cell_area = jnp.ones((n_lat, n_lon), dtype=jnp.float64)

    step_fn = make_coupled_functional_step(
        atm_step_fn=lambda s, dt: s,
        sigma=sigma,
        atm_dt=300.0,
        n_atm_substeps=1,
        slab_ocean_config=SimpleOceanConfig(),
        coupler_config=CouplerConfig(),
        atm_cell_area=cell_area,
    )
    carry_final = integrate_coupled_functional(
        CoupledFunctionalCarry(atm_state=atm0, ocean_state=ocn0),
        step_fn,
        n_segments=2,
    )
    assert carry_final.atm_state.u.shape == (n_lat, n_lon + 1, n_lev)
    assert carry_final.atm_state.v.shape == (n_lat + 1, n_lon, n_lev)
    assert float(jnp.mean(carry_final.atm_state.u[..., -1])) < 8.0

    # Nonuniform dp_low: exact impulse on u-face must be (g / dp_face) * tau_face * dt,
    # NOT 0.5 * (g/dp_L * tau_L + g/dp_R * tau_R) * dt.
    dp_low = jnp.where(
        (jnp.arange(n_lon)[None, :] % 2) == 0,
        5000.0,
        15000.0,
    )
    dp_low = jnp.broadcast_to(dp_low, (n_lat, n_lon)).astype(jnp.float64)
    tau_x = jnp.full((n_lat, n_lon), -0.2, dtype=jnp.float64)
    zeros = jnp.zeros((n_lat, n_lon), dtype=jnp.float64)
    q_v = jnp.zeros((n_lat, n_lon, n_lev), dtype=jnp.float64)
    dt = 100.0
    atm_upd, _ = _apply_atm_surface_flux_tendency(
        atm0, q_v, dp_low,
        shflx=zeros, lhflx=zeros, evap=zeros, precip=zeros,
        tau_x=tau_x, tau_y=zeros, u_sfc=zeros, v_sfc=zeros, dt=dt,
        cell_area=cell_area,
    )
    # Every u-face straddles a 5000 Pa and a 15000 Pa column -> dp_face = 10000 Pa.
    expected_du = (constants.g / 10000.0) * (-0.2) * dt
    actual_du = np.asarray(atm_upd.u[..., -1] - atm0.u[..., -1])
    np.testing.assert_allclose(actual_du, expected_du, rtol=1e-13, atol=1e-13)


def test_functional_rollout_fp32_slab_with_float64_cross_grid_weights():
    """fp32 slab carry + float64 conservative weights stays dtype-stable in scan."""
    atm_lat = np.linspace(-np.pi / 2, np.pi / 2, 5)
    atm_lon = np.linspace(0.0, 2.0 * np.pi, 9)
    ocn_lat = np.linspace(-np.pi / 2, np.pi / 2, 7)
    ocn_lon = np.linspace(0.0, 2.0 * np.pi, 13)
    a2o = compute_overlap_weights(atm_lat, atm_lon, ocn_lat, ocn_lon)
    o2a = compute_overlap_weights(ocn_lat, ocn_lon, atm_lat, atm_lon)
    sigma = create_sigma_coordinate(3)

    atm0 = _make_latlon_atm_state(4, 8, 3, u0=5.0, dtype=jnp.float32)
    ocn0 = SlabOceanState(
        T_sfc=jnp.full((6, 12), 288.0, dtype=jnp.float32),
        T_deep=jnp.full((6, 12), 278.0, dtype=jnp.float32),
    )

    step_fn = make_coupled_functional_step(
        atm_step_fn=lambda s, dt: s,
        sigma=sigma,
        atm_dt=300.0,
        n_atm_substeps=1,
        slab_ocean_config=SimpleOceanConfig(),
        coupler_config=CouplerConfig(),
        a2o_weights=a2o,
        o2a_weights=o2a,
    )
    carry_final = integrate_coupled_functional(
        CoupledFunctionalCarry(atm_state=atm0, ocean_state=ocn0),
        step_fn,
        n_segments=2,
    )
    assert carry_final.ocean_state.T_sfc.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(carry_final.ocean_state.T_sfc))


def test_functional_rollout_rejects_step_surface_fn():
    """Passing step_surface_fn raises NotImplementedError rather than double-charging."""
    sigma = create_sigma_coordinate(3)

    with pytest.raises(NotImplementedError, match="step_surface_fn"):
        make_coupled_functional_step(
            atm_step_fn=lambda s, dt: s,
            sigma=sigma,
            atm_dt=300.0,
            n_atm_substeps=1,
            slab_ocean_config=SimpleOceanConfig(),
            step_surface_fn=lambda s, f, dt: (s, f),
        )


def test_sharded_regrid_weights_1d_and_2d_as_jit_arguments():
    """ShardedRegridWeights1D and 2D work as explicit jax.jit arguments."""
    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("Requires 4 devices")

    src_lat = np.linspace(-np.pi / 2, np.pi / 2, 9)
    src_lon = np.linspace(0.0, 2.0 * np.pi, 17)
    dst_lat = np.linspace(-np.pi / 2, np.pi / 2, 9)
    dst_lon = np.linspace(0.0, 2.0 * np.pi, 17)
    weights = compute_overlap_weights(src_lat, src_lon, dst_lat, dst_lon)
    field = jnp.arange(8 * 16, dtype=jnp.float64).reshape(8, 16)
    ref = remap_field(field, weights)

    mesh_1d = Mesh(np.array(devices[:2]), ("lat",))
    w1d = prepare_sharded_regrid_weights(weights, mesh_1d)

    @jax.jit
    def _run_1d(x, w):
        return remap_field_sharded(x, w, mesh_1d)

    out_1d = _run_1d(field, w1d)
    np.testing.assert_allclose(np.asarray(out_1d), np.asarray(ref), rtol=1e-13, atol=1e-13)

    mesh_2d = Mesh(np.array(devices[:4]).reshape(2, 2), ("lat", "lon"))
    w2d = prepare_sharded_regrid_weights_2d(weights, mesh_2d)

    @jax.jit
    def _run_2d(x, w):
        return remap_field_sharded_2d(x, w, mesh_2d)

    out_2d = _run_2d(field, w2d)
    np.testing.assert_allclose(np.asarray(out_2d), np.asarray(ref), rtol=1e-13, atol=1e-13)


def test_spmd_train_step_n_accum_catches_sum_overflow():
    """Two finite microbatch grads whose plain sum overflows are averaged as a
    running mean, so the representable mean (1e308) is applied, not inf."""
    devices = jax.devices()
    mesh = Mesh(np.array(devices[:1]), ("data",))

    def loss_fn(params, batch):
        return jnp.sum(params["w"] * batch)

    optimizer = optax.sgd(1.0)
    train_step = build_spmd_train_step(
        loss_fn,
        optimizer,
        mesh,
        n_accum=2,
    )
    params0 = {"w": jnp.array([1.0], dtype=jnp.float64)}
    opt_state0 = optimizer.init(params0)
    batch = jnp.full((1, 2, 1), 1e308, dtype=jnp.float64)

    params1, _, loss = train_step(params0, opt_state0, batch)
    np.testing.assert_allclose(float(loss), 1e308, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(params1["w"]), [1.0 - 1e308], rtol=1e-12)


def test_conservation_accumulator_preserves_float64_for_cpu_ref_on_no_f64_default():
    """CPU-committed 64-bit arrays keep float64 accumulator even if default backend is MPS/TPU."""
    cpu_c128 = jax.device_put(jnp.zeros((4,), dtype=jnp.complex128), jax.devices("cpu")[0])
    with mock.patch("legoesm.runtime.backend.supports_float64", side_effect=lambda b=None: b == "cpu"):
        assert conservation_accumulator(cpu_c128) == jnp.float64
        # Traced complex128 array inside jit also preserves float64 accumulator.
        traced_dt = jax.jit(lambda x: jnp.zeros((), dtype=conservation_accumulator(x)))(cpu_c128).dtype
        assert traced_dt == jnp.float64
        # Without ref, default backend (None -> False) falls back to fp32 accumulator.
        assert conservation_accumulator() == jnp.float32


def test_spectral_sw_filter_stays_uncommitted_for_uncommitted_grid():
    """Uncommitted Gaussian grid keeps _spectral_filter uncommitted for secondary devices."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Requires >= 2 CPU devices")

    grid = create_gaussian_grid(n_max=5)
    model = SpectralShallowWaterModel(grid, config=SpectralSWConfig(spectral_filter_order=8))
    assert not model._spectral_filter.committed
    state_dev1 = jax.device_put(williamson_test2_spectral(grid), devices[1])
    filtered = model.filter_initial_state(state_dev1)
    assert jnp.all(jnp.isfinite(filtered.phi_hat.data))
