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



def _changes_when_accumulator_is_float32(fn):
    """True iff ``fn()`` differs when conservation_accumulator() says float32
    (inputs stay float64): the i*m/a factor follows the accumulator, not the
    state dtype, so the mixed policy keeps main's float64 factor."""
    from legoesm.atmosphere.dynamics.gcm import spectral_pe

    ref = fn()
    with mock.patch.object(spectral_pe, "conservation_accumulator",
                           return_value=jnp.float32, create=True), \
         mock.patch("legoesm.core.conservation.conservation_accumulator",
                    return_value=jnp.float32):
        low = fn()
    la, lb = jax.tree.leaves(ref), jax.tree.leaves(low)
    for a, b in zip(la, lb):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-3, atol=1e-6)
    return any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(la, lb))


def test_spectral_derivative_factors_follow_the_accumulator_not_the_state():
    from legoesm.atmosphere.dynamics.gcm import spectral_pe
    from legoesm.atmosphere.dynamics.gcm.tracer_transport_spectral import (
        tracer_tendencies_spectral)
    from legoesm.core.field import Field
    from legoesm.core.state import TracerState

    grid = create_gaussian_grid(n_max=8)
    sigma = create_sigma_coordinate(n_levels=4)
    rng = np.random.default_rng(3)

    # 1. tracer advection helper inside the PE dycore
    shp = (grid.n_lat, grid.n_lon, 4)
    q, u, v = (jnp.asarray(rng.uniform(0.0, 1.0, shp)) for _ in range(3))
    args = (q, u, v, jnp.zeros(shp), jnp.zeros(shp[:2] + (5,)), sigma, grid)
    assert _changes_when_accumulator_is_float32(
        lambda: spectral_pe._tracer_advection_gaussian(*args))

    # 2. the PE tendencies (vorticity-flux divergence), with winds
    st = isothermal_rest_state_spectral(grid, sigma, T_init=280.0)
    vor = (rng.standard_normal(st.vor_hat.data.shape)
           + 1j * rng.standard_normal(st.vor_hat.data.shape)) * 1e-6
    st = st._replace(vor_hat=st.vor_hat.replace(data=jnp.asarray(vor)))
    def pe_wind_tendencies():
        t = spectral_pe.spectral_pe_tendencies(st, grid, sigma, spectral_pe.SpectralPEConfig())
        return t.vor_hat.data, t.div_hat.data  # only the flux-divergence terms
    assert _changes_when_accumulator_is_float32(pe_wind_tendencies)

    # 3. standalone spectral tracer transport (solid-body wind)
    q_hat = jnp.zeros((grid.ls.shape[0], 1, 1), dtype=jnp.complex128).at[5, 0, 0].set(1.0)
    ts = TracerState(
        tracers=Field(data=q_hat, name="tracers_hat", dims=("n_sh", "lev", "tracer"), units="1"),
        time=Field(data=jnp.asarray(0.0), name="time", dims=(), units="s"))

    def wind(t, grid, sigma_coord, nlev=1):
        uu = jnp.broadcast_to((1e-5 * grid.radius * jnp.cos(grid.lat2d))[:, :, None],
                              (grid.n_lat, grid.n_lon, nlev))
        return uu, jnp.zeros_like(uu), None

    assert _changes_when_accumulator_is_float32(
        lambda: tracer_tendencies_spectral(ts, grid, None, wind).tracers.data)
