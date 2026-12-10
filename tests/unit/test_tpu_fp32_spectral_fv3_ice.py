"""Tests for Cloud TPU / fp32 precision safety across Spectral, FV3, and SI3 Ice.

Verifies that when ``supports_float64()`` is False (Cloud TPU / Apple MPS),
spectral dycores, FV3 sigma eta-table construction, and SI3 sea-ice state/bounds
initialization emit pure ``float32`` / ``complex64`` without triggering fp64
software emulation or fp32 bisection stalls, while preserving ``float64`` /
``complex128`` bit-identically on native x64 CPU/GPU backends.
"""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import duo_eta_table
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    global_dry_mass,
    isothermal_rest_state_spectral,
    spectral_dry_mass,
)
from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
    SpectralSWConfig,
    SpectralShallowWaterModel,
)
from legoesm.core.conservation import conservation_accumulator
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.ice.si3_orca2_state import (
    SI3ORCA2StateConfig,
    SI3State,
    si3_hfn_category_bounds,
)


@pytest.fixture(autouse=True)
def _enable_x64():
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def test_spectral_pe_and_sw_respect_tpu_no_float64():
    sigma = create_sigma_coordinate(n_levels=4)
    grid_64 = create_gaussian_grid(n_max=8)

    # Native x64 baseline (non-vacuous control: actually produces float64/complex128)
    assert conservation_accumulator() == jnp.float64
    st_64 = isothermal_rest_state_spectral(grid_64, sigma, T_init=280.0)
    assert st_64.vor_hat.data.dtype == jnp.complex128
    assert global_dry_mass(grid_64, st_64.lnps_hat.data).dtype == jnp.float64
    assert spectral_dry_mass(grid_64, sigma, st_64).dtype == jnp.float64

    # Simulated Cloud TPU (supports_float64() == False)
    with mock.patch("legoesm.runtime.backend.supports_float64", return_value=False):
        assert conservation_accumulator() == jnp.float32
        grid_32 = create_gaussian_grid(n_max=8)
        st_32 = isothermal_rest_state_spectral(grid_32, sigma, T_init=280.0)
        assert st_32.vor_hat.data.dtype == jnp.complex64
        assert st_32.div_hat.data.dtype == jnp.complex64
        m_dry = global_dry_mass(grid_32, st_32.lnps_hat.data)
        m_spec = spectral_dry_mass(grid_32, sigma, st_32)
        assert m_dry.dtype == jnp.float32
        assert m_spec.dtype == jnp.float32
        assert jnp.isfinite(m_dry) and jnp.isfinite(m_spec)

        sw = SpectralShallowWaterModel(
            grid_32,
            SpectralSWConfig(spectral_filter_order=4, spectral_filter_cutoff=0.5),
        )
        assert sw._spectral_filter is not None
        assert sw._spectral_filter.dtype == grid_32.Pnm.dtype


def test_fv3_sigma_eta_table_respects_tpu_no_float64():
    # Native x64 baseline
    ak_64, bk_64, _ = duo_eta_table("sigma", km=4)
    assert np.all(np.isfinite(np.asarray(ak_64)))
    assert np.all(np.isfinite(np.asarray(bk_64)))

    with mock.patch("legoesm.runtime.backend.supports_float64", return_value=False):
        ak_32, bk_32, _ = duo_eta_table("sigma", km=4)
        assert np.all(np.isfinite(np.asarray(ak_32)))
        assert np.all(np.isfinite(np.asarray(bk_32)))
        np.testing.assert_allclose(np.asarray(bk_32), np.asarray(bk_64), rtol=1e-6)


def test_si3_state_and_bisection_bounds_respect_tpu_no_float64():
    # Native x64 baseline
    st_64 = SI3State.zeros(4, 4)
    assert st_64.v_i.dtype == jnp.float64
    b_64 = si3_hfn_category_bounds(jpl=5, rn_himean=2.0, opt_hips=2)
    assert b_64.hi_max.dtype == jnp.float64

    # Simulated Cloud TPU: pure float32 AND opt_hips=2 bisection terminates cleanly
    with mock.patch("legoesm.runtime.backend.supports_float64", return_value=False):
        cfg = SI3ORCA2StateConfig(jpl=5, nlay_i=3, nlay_s=2, opt_hips=2)
        st_32 = SI3State.zeros(4, 4, config=cfg)
        assert st_32.v_i.dtype == jnp.float32
        assert st_32.prather.ice.sx.dtype == jnp.float32
        assert st_32.equivalent.h_i.dtype == jnp.float32
        assert st_32.aggregated.vt_i.dtype == jnp.float32
        assert st_32.bounds.hi_max.dtype == jnp.float32
        assert st_32.bounds.hi_mean.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(st_32.bounds.hi_mean))
        np.testing.assert_allclose(
            np.asarray(st_32.bounds.hi_mean),
            np.asarray(b_64.hi_mean),
            rtol=1e-4,
        )

        # default bounds (opt_hips=0, NEMO np_cathfn) are fp32 too
        st_def = SI3State.zeros(4, 4)
        assert st_def.bounds.hi_max.dtype == jnp.float32
        assert st_def.bounds.hi_mean.dtype == jnp.float32
        # the custom JVP's tangents match the fp32 primal
        _, t = jax.jvp(
            lambda h: si3_hfn_category_bounds(jpl=5, rn_himean=h, opt_hips=2).hi_mean,
            (2.0,), (1.0,),
        )
        assert t.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(t)))


def test_spectral_derivative_factor_follows_the_accumulator_not_the_state():
    """Mixed policy (fp32 state, x64 on): the i*m/a factor stays float64 on a
    float64-capable backend (main's behaviour); it drops to float32 only where
    the accumulator does."""
    from legoesm.atmosphere.dynamics.gcm import spectral_pe

    grid = create_gaussian_grid(n_max=8)
    sigma = create_sigma_coordinate(n_levels=4)
    rng = np.random.default_rng(3)
    shp = (grid.n_lat, grid.n_lon, 4)
    q, u, v = (jnp.asarray(rng.uniform(0.0, 1.0, shp)) for _ in range(3))
    args = (q, u, v, jnp.zeros(shp), jnp.zeros(shp[:2] + (5,)), sigma, grid)

    ref = spectral_pe._tracer_advection_gaussian(*args)
    with mock.patch.object(spectral_pe, "conservation_accumulator",
                           return_value=jnp.float32):
        lowered = spectral_pe._tracer_advection_gaussian(*args)
    # same float64 state: only the factor's dtype changed, and it shows
    assert not np.array_equal(np.asarray(lowered), np.asarray(ref))
    np.testing.assert_allclose(np.asarray(lowered), np.asarray(ref), rtol=1e-4, atol=1e-6)


def test_fv3_omga_stays_float64_under_fp32_storage_with_x64():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel)
    from legoesm.grids.factory import create_fv3_duo_grid

    dyn = FV3DuoDynamicsModel(create_fv3_duo_grid(12, 3),
                              FV3DuoConfig(km=5, n_split=2, storage_dtype="float32"))
    assert dyn.dcmip16_initial_state(n_tracers=1)["omga"].dtype == jnp.float64
