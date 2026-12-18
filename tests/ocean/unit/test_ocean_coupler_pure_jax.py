"""Pure-JAX JIT, jax.grad, NaN-safety, and RULE 0 conservation tests for the
ocean coupler applicators: ``tidal_mixing_apply``, ``ice_shelf_apply``, and
``sss_apply``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.field import Field
from legoesm.ocean.coupler.ice_shelf_apply import apply_ice_shelf_basal_step
from legoesm.ocean.coupler.sss_apply import apply_sss_restoring_step
from legoesm.ocean.coupler.tidal_mixing_apply import apply_tidal_mixing_step
from legoesm.ocean.forcing.sss_restoring import SSSRestoringConfig
from legoesm.ocean.physics.ice_shelf import IceShelfConfig


@pytest.fixture
def x64_enabled():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


class _OceanState(NamedTuple):
    T: Field
    S: Field
    eta: Field
    land_mask: Field


def _make_state(n_lat=4, n_lon=6, nlev=5, dtype=jnp.float64, *, T_celsius=False):
    rng = np.random.default_rng(7)
    base_T = 0.5 if T_celsius else 275.0
    spread_T = 0.5 if T_celsius else 5.0
    T = Field(
        jnp.asarray(base_T + spread_T * rng.standard_normal((n_lat, n_lon, nlev)), dtype=dtype),
        name="T", dims=("lat", "lon", "z"), units=("degC" if T_celsius else "K"),
        staggering="cell",
    )
    S = Field(
        jnp.asarray(34.5 + 0.5 * rng.standard_normal((n_lat, n_lon, nlev)), dtype=dtype),
        name="S", dims=("lat", "lon", "z"), units="psu",
        staggering="cell",
    )
    eta = Field(
        jnp.zeros((n_lat, n_lon), dtype=dtype),
        name="eta", dims=("lat", "lon"), units="m",
    )
    lm = np.ones((n_lat, n_lon), dtype=np.float64)
    lm[0, 0] = 0.0  # dry cell
    land_mask = Field(jnp.asarray(lm, dtype=dtype), name="land_mask", dims=("lat", "lon"), units="1")
    return _OceanState(T=T, S=S, eta=eta, land_mask=land_mask)


def test_tidal_mixing_jit_grad_seafloor_and_nan_safety(x64_enabled):
    """apply_tidal_mixing_step runs inside jax.jit, closes heat/salt with a
    zero-thickness seafloor level (no leakage), isolates dry NaNs, preserves
    fp32 + metadata, and matches FD jax.grad for both T-only and S-only."""
    st = _make_state()
    K = jnp.full((4, 6, 5), 1.0e-3, dtype=jnp.float64)
    # Level 4 is dry rock (h = 0) to test seafloor zero-flux isolation.
    h = jnp.broadcast_to(jnp.array([10.0, 20.0, 40.0, 80.0, 0.0]), (4, 6, 5))
    # Plant NaN in dry column (0, 0) and in seafloor rock level 4
    T_in0 = st.T.data.at[0, 0, :].set(jnp.nan).at[:, :, 4].set(jnp.nan)
    S_in0 = st.S.data.at[0, 0, :].set(jnp.nan).at[:, :, 4].set(jnp.nan)
    dt = 3600.0

    @jax.jit
    def _step(T_in, S_in):
        s_in = st._replace(T=st.T.replace(data=T_in), S=st.S.replace(data=S_in))
        out = apply_tidal_mixing_step(s_in, K_tidal=K, h_partial=h, dt=dt)
        return out.T.data, out.S.data

    T_new, S_new = _step(T_in0, S_in0)
    # Active non-identity update on wet cells (1:, :, :4)
    assert float(jnp.max(jnp.abs(T_new[1:, :, :4] - T_in0[1:, :, :4]))) > 1e-4
    assert np.all(np.isfinite(np.asarray(T_new[1:, :, :4])))
    assert np.all(np.isfinite(np.asarray(S_new[1:, :, :4])))
    # RULE 0: wet-column heat and salt conserved to 1e-13 (zero seafloor leakage)
    h_wet = h[1:, :, :4]
    np.testing.assert_allclose(
        np.asarray(jnp.sum(T_new[1:, :, :4] * h_wet, axis=-1)),
        np.asarray(jnp.sum(T_in0[1:, :, :4] * h_wet, axis=-1)),
        rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.sum(S_new[1:, :, :4] * h_wet, axis=-1)),
        np.asarray(jnp.sum(S_in0[1:, :, :4] * h_wet, axis=-1)),
        rtol=1e-13, atol=1e-13,
    )

    # T-only and S-only jax.grad finite and FD-verified
    loss_T = lambda T_in: jnp.sum(_step(T_in, st.S.data)[0][1:, :, :4] ** 2)
    loss_S = lambda S_in: jnp.sum(_step(st.T.data, S_in)[1][1:, :, :4] ** 2)
    gT = jax.grad(loss_T)(st.T.data)
    gS = jax.grad(loss_S)(st.S.data)
    assert np.all(np.isfinite(np.asarray(gT))) and np.all(np.isfinite(np.asarray(gS)))
    eps = 1e-6
    e = jnp.zeros_like(st.T.data).at[1, 2, 1].set(eps)
    np.testing.assert_allclose(
        float(gT[1, 2, 1]), float((loss_T(st.T.data + e) - loss_T(st.T.data - e)) / (2 * eps)), rtol=1e-6,
    )
    np.testing.assert_allclose(
        float(gS[1, 2, 1]), float((loss_S(st.S.data + e) - loss_S(st.S.data - e)) / (2 * eps)), rtol=1e-6,
    )

    # fp32 dtype + metadata preservation
    st32 = _make_state(dtype=jnp.float32)
    out32 = apply_tidal_mixing_step(st32, K_tidal=K, h_partial=h, dt=dt)
    assert out32.T.data.dtype == jnp.float32 and out32.S.data.dtype == jnp.float32
    assert out32.T.staggering == "cell" and out32.S.staggering == "cell"


def test_ice_shelf_basal_jit_grad_salt_budget_and_nan_safety(x64_enabled):
    """apply_ice_shelf_basal_step runs inside jax.jit in Celsius, closes heat,
    salt, and eta budgets to 1e-12, isolates inactive NaNs, preserves fp32 +
    metadata, and produces finite, FD-verified jax.grad w.r.t. T and S."""
    st = _make_state(T_celsius=True)
    mask = jnp.ones((4, 6), dtype=jnp.float64).at[0, 1].set(0.0)
    # Plant NaN draft on inactive cell (0, 1) and dry cell (0, 0)
    draft = jnp.full((4, 6), 50.0, dtype=jnp.float64).at[0, 1].set(jnp.nan).at[0, 0].set(jnp.nan)
    z_coord = SimpleNamespace(dz_ref=jnp.array([20.0, 40.0, 60.0, 100.0, 200.0]))
    cfg = IceShelfConfig(enabled=True)
    dt = 3600.0

    @jax.jit
    def _step(T_in, S_in):
        s_in = st._replace(T=st.T.replace(data=T_in), S=st.S.replace(data=S_in))
        out, diag = apply_ice_shelf_basal_step(
            s_in, ice_shelf_mask=mask, ice_draft_m=draft,
            z_coord=z_coord, dt=dt, config=cfg,
        )
        return out.T.data, out.S.data, out.eta.data, diag

    T_new, S_new, eta_new, diag = _step(st.T.data, st.S.data)
    assert np.all(np.isfinite(np.asarray(T_new))) and np.all(np.isfinite(np.asarray(S_new)))
    assert np.all(np.isfinite(np.asarray(eta_new)))
    # Non-vacuous active melt on warm CDW (+0.5 C)
    assert float(jnp.max(diag["m_dot_m_s"])) > 0.0
    # Inactive cell (0, 1) and dry cell (0, 0) untouched
    np.testing.assert_array_equal(np.asarray(T_new[0, 1]), np.asarray(st.T.data[0, 1]))
    np.testing.assert_array_equal(np.asarray(S_new[0, 0]), np.asarray(st.S.data[0, 0]))

    # RULE 0: heat, salt, and freshwater-mass budgets close to 1e-12
    rho_0 = float(constants.rho_ocean)
    c_p = float(constants.c_sw)
    dz = z_coord.dz_ref
    dT_col = np.asarray(jnp.sum((T_new - st.T.data) * dz, axis=-1)) * rho_0 * c_p
    np.testing.assert_allclose(dT_col, -np.asarray(diag["heat_extracted_W_m2"]) * dt, rtol=1e-12, atol=1e-12)
    dS_col = np.asarray(jnp.sum((S_new - st.S.data) * dz, axis=-1)) * rho_0
    S_amb = np.asarray(st.S.data[..., 1])  # draft=50m lies in layer 1 (20..60m)
    np.testing.assert_allclose(dS_col, -S_amb * np.asarray(diag["freshwater_kg_m2_s"]) * dt, rtol=1e-11, atol=1e-11)
    deta_mass = np.asarray(eta_new - st.eta.data) * rho_0
    np.testing.assert_allclose(deta_mass, np.asarray(diag["freshwater_kg_m2_s"]) * dt, rtol=1e-13, atol=1e-13)

    # T-only and S-only jax.grad finite (even with NaN inactive drafts!) and FD-verified
    loss_T = lambda T_in: jnp.sum(_step(T_in, st.S.data)[0] ** 2)
    loss_S = lambda S_in: jnp.sum(_step(st.T.data, S_in)[1] ** 2)
    gT = jax.grad(loss_T)(st.T.data)
    gS = jax.grad(loss_S)(st.S.data)
    assert np.all(np.isfinite(np.asarray(gT))) and np.all(np.isfinite(np.asarray(gS)))
    eps = 1e-6
    e = jnp.zeros_like(st.T.data).at[1, 1, 1].set(eps)
    np.testing.assert_allclose(
        float(gT[1, 1, 1]), float((loss_T(st.T.data + e) - loss_T(st.T.data - e)) / (2 * eps)), rtol=1e-6,
    )
    np.testing.assert_allclose(
        float(gS[1, 1, 1]), float((loss_S(st.S.data + e) - loss_S(st.S.data - e)) / (2 * eps)), rtol=1e-6,
    )

    # fp32 dtype + metadata preservation
    st32 = _make_state(dtype=jnp.float32, T_celsius=True)
    out32, _ = apply_ice_shelf_basal_step(
        st32, ice_shelf_mask=mask, ice_draft_m=draft,
        z_coord=z_coord, dt=dt, config=cfg,
    )
    assert out32.T.data.dtype == jnp.float32 and out32.S.data.dtype == jnp.float32
    assert out32.T.staggering == "cell"


def test_sss_restoring_jit_grad_nan_safety_and_dtype(x64_enabled):
    """apply_sss_restoring_step runs inside jax.jit, isolates NaN targets on
    dry cells (forward + grad), preserves fp32 + metadata, and matches FD grad."""
    st = _make_state(dtype=jnp.float64)
    grid = SimpleNamespace(
        lat=jnp.linspace(-1.0, 1.0, 4),
        lon=jnp.linspace(0.0, 5.0, 6),
    )
    z_coord = SimpleNamespace(dz_ref=jnp.array([10.0, 20.0, 40.0, 80.0, 150.0]))
    # Plant NaN target on dry cell (0, 0)
    S_target = jnp.full((4, 6), 34.0, dtype=jnp.float64).at[0, 0].set(jnp.nan)
    cfg = SSSRestoringConfig(enabled=True, tau_restore_days_default=30.0, regions=())
    dt = 3600.0

    @jax.jit
    def _step(S_in):
        s_in = st._replace(S=st.S.replace(data=S_in))
        out = apply_sss_restoring_step(
            s_in, S_target=S_target, ice_concentration=None,
            config=cfg, grid=grid, z_coord=z_coord, dt=dt,
        )
        return out.S.data

    S_new = _step(st.S.data)
    assert S_new.dtype == jnp.float64
    assert np.all(np.isfinite(np.asarray(S_new)))
    # Non-vacuous active update on wet surface cells
    assert float(jnp.max(jnp.abs(S_new[1:, :, 0] - st.S.data[1:, :, 0]))) > 1e-5
    # Dry cell (0, 0) untouched; deep layers untouched
    np.testing.assert_array_equal(np.asarray(S_new[0, 0]), np.asarray(st.S.data[0, 0]))
    np.testing.assert_array_equal(np.asarray(S_new[..., 1:]), np.asarray(st.S.data[..., 1:]))

    loss = lambda S_in: jnp.sum(_step(S_in) ** 2)
    gS = jax.grad(loss)(st.S.data)
    assert np.all(np.isfinite(np.asarray(gS)))
    eps = 1e-6
    e = jnp.zeros_like(st.S.data).at[1, 2, 0].set(eps)
    fd = float((loss(st.S.data + e) - loss(st.S.data - e)) / (2.0 * eps))
    np.testing.assert_allclose(float(gS[1, 2, 0]), fd, rtol=1e-6, atol=1e-6)

    # fp32 state preserves fp32 storage dtype and metadata
    st32 = _make_state(dtype=jnp.float32)
    out32 = apply_sss_restoring_step(
        st32, S_target=S_target, ice_concentration=None,
        config=cfg, grid=grid, z_coord=z_coord, dt=dt,
    )
    assert out32.S.data.dtype == jnp.float32
    assert out32.S.staggering == "cell"
