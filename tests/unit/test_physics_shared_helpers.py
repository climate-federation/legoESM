"""Direct tests for the shared physics-formula helpers in
:mod:`legoesm.atmosphere.physics._shared` — the canonical homes the
``test_no_formula_reimpl`` ratchet enforces (so a re-derived ``(p/p₀)^κ`` /
``g/θ`` must call these instead).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics._shared import (
    brunt_vaisala_n_squared_from_gradient,
    buoyancy_coefficient,
    exner_function,
    exner_to_pressure,
    scaled_buoyancy,
)

from legoesm import constants
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.thermo import inverse_poisson_power, poisson_power

jax.config.update("jax_enable_x64", True)


def test_mpas_sigma_edge_thickness_is_bitwise_identical():
    """Compare both slices of the same (edge, 1) surface-pressure average."""
    sigma = create_sigma_coordinate(7, dtype=jnp.float64)
    for dtype in (jnp.float32, jnp.float64):
        edge_mean = jnp.array([[91234.56], [100018.92], [76432.13]], dtype=dtype)
        dsigma = sigma.dsigma.astype(dtype)
        expected = edge_mean[:, :1] * dsigma[None, :]
        actual = sigma._replace(dsigma=dsigma).layer_thickness_dp(edge_mean[:, 0])
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


def test_raw_poisson_powers_preserve_scheme_exponents():
    # A reciprocal after the power can round differently from a negative exponent.
    for dtype in (jnp.float32, jnp.float64):
        x = jnp.array([0.001, 0.62, 1.07, 281.3], dtype=dtype)
        np.testing.assert_array_equal(poisson_power(x), x ** constants.kappa)
        np.testing.assert_array_equal(inverse_poisson_power(x), x ** (1.0 / constants.kappa))
        np.testing.assert_array_equal(
            inverse_poisson_power(x, reciprocal=True), x ** (-1.0 / constants.kappa))


def test_scaled_buoyancy_preserves_cam_order():
    for dtype in (jnp.float32, jnp.float64):
        rate = jnp.array([-0.0123, 0.037], dtype=dtype)
        parcel = jnp.array([292.1, 299.8], dtype=dtype)
        env = jnp.array([283.2, 290.2], dtype=dtype)
        np.testing.assert_array_equal(
            scaled_buoyancy(parcel, env, prefactor=rate),
            rate * constants.g * parcel / env)


def test_exner_to_pressure_is_inverse_of_exner_function():
    """``exner_to_pressure`` (iter 94) is the exact inverse of ``exner_function``
    (``p = p_ref·Π^{1/κ}`` ↔ ``Π = (p/p_ref)^κ``) — a clean round trip."""
    p = jnp.array([1.0e5, 8.5e4, 5.0e4, 2.0e4])
    np.testing.assert_allclose(
        np.asarray(exner_to_pressure(exner_function(p))), np.asarray(p), rtol=1e-12)
    # Analytic anchors: Π=1 ⇒ p_ref; the explicit p_ref·Π^{1/κ} form.
    assert float(exner_to_pressure(jnp.asarray(1.0))) == \
        float(jnp.asarray(constants.p_ref))
    pi = jnp.array([0.9, 0.7])
    np.testing.assert_allclose(
        np.asarray(exner_to_pressure(pi)),
        constants.p_ref * np.asarray(pi) ** (1.0 / constants.kappa), rtol=1e-12)


def test_buoyancy_coefficient_is_g_over_theta():
    """``buoyancy_coefficient(θ) = g/θ`` (the canonical N²/buoyancy factor)."""
    theta = jnp.array([280.0, 300.0, 320.0])
    np.testing.assert_allclose(
        np.asarray(buoyancy_coefficient(theta)),
        constants.g / np.asarray(theta), rtol=1e-12)


def test_brunt_vaisala_n_squared_from_gradient_bit_identical():
    """``brunt_vaisala_n_squared_from_gradient(θ, ∂θ/∂z)`` (iter 94) preserves the
    ``g·∂θ/∂z/θ`` arithmetic ORDER, so it is BIT-IDENTICAL to the inline form a
    caller replaces (Codex: ``(g/θ)·∂θ/∂z`` would reassociate by 1 ULP)."""
    theta = jnp.array([300.5, 301.0, 305.0])
    dtheta_dz = jnp.array([1.0e-3, 3.0e-3, 8.0e-3])
    np.testing.assert_array_equal(            # EXACT, not just close
        np.asarray(brunt_vaisala_n_squared_from_gradient(theta, dtheta_dz)),
        np.asarray(constants.g * dtheta_dz / theta))


def test_exner_helpers_differentiable():
    """Both Exner helpers are smooth + AD-safe (used in JIT'd diagnosis paths)."""
    g = jax.grad(lambda p: jnp.sum(exner_function(p)))(jnp.array([9.0e4, 1.0e5]))
    assert bool(jnp.all(jnp.isfinite(g)))
    g2 = jax.grad(lambda x: jnp.sum(exner_to_pressure(x)))(jnp.array([0.8, 0.95]))
    assert bool(jnp.all(jnp.isfinite(g2)))
