"""Shared exponential spectral filter (grids.gaussian.exponential_spectral_filter).

1. Bitwise equal to the pre-consolidation spectral PE (jnp) and spectral SW
   (host numpy float64) expressions.
2. Consumers use the shared symbol.
3. The spectral NH dycore has no post-step filter (the unused, non-conserving
   opt-in from #2882 was withdrawn in #2888).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids import gaussian
from legoesm.grids.gaussian import create_gaussian_grid, exponential_spectral_filter

# create_gaussian_grid refuses to build without x64 (float64 reductions, even
# at run_dtype=float32), so every case here needs it; the runtime-dtype path is
# covered by the dtype asserts on the stepped state.
pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"),
    reason="Gaussian grids require JAX_ENABLE_X64=1")


def _bitwise_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a.view(np.uint8), b.view(np.uint8)))


@pytest.fixture(scope="module")
def grid():
    return create_gaussian_grid(21)


def test_bitwise_vs_legacy_expressions(grid):
    # spectral_pe.compute_spectral_filter (pre-PR, jnp)
    for order, cut in ((8, 0.65), (6, 0.05), (4, 0.01)):
        alpha = -jnp.log(cut)
        # n = 1 (solid-body rotation) is left alone since; the rest is unchanged.
        above = np.asarray(grid.ls) > 1
        legacy = jnp.where(above, jnp.exp(-alpha * (grid.ls / grid.n_max) ** order), 1.0)
        assert _bitwise_equal(exponential_spectral_filter(
            grid.ls, grid.n_max, order=order, cutoff_fraction=cut), legacy)
        # spectral_sw (pre-PR, host numpy float64)
        a_np = -np.log(float(cut))
        r_np = np.asarray(grid.ls, dtype=np.float64) / float(grid.n_max)
        assert _bitwise_equal(exponential_spectral_filter(
            np.asarray(grid.ls, dtype=np.float64), float(grid.n_max),
            order=order, cutoff_fraction=float(cut), xp=np),
            np.where(above, np.exp(-a_np * r_np ** order), 1.0))


def test_filter_values(grid):
    f = np.asarray(exponential_spectral_filter(grid.ls, grid.n_max, 8, 0.1))
    ls = np.asarray(grid.ls)
    assert np.all(f[ls == 0] == 1.0)
    np.testing.assert_allclose(f[ls == grid.n_max], 0.1, rtol=1e-6)   # grid.ls dtype
    assert np.all(np.diff(f[np.argsort(ls, kind="stable")]) <= 0.0)


def test_consumers_use_the_shared_symbol(grid, monkeypatch):
    from legoesm.atmosphere.dynamics.gcm import spectral_pe, spectral_sw
    assert spectral_pe.compute_spectral_filter is gaussian.exponential_spectral_filter
    calls = []
    real = spectral_sw.exponential_spectral_filter
    monkeypatch.setattr(spectral_sw, "exponential_spectral_filter",
                        lambda *a, **k: calls.append(k.get("xp")) or real(*a, **k))
    spectral_sw.SpectralShallowWaterModel(
        grid, spectral_sw.SpectralSWConfig(spectral_filter_order=8))
    assert calls == [np]


def test_spectral_nh_has_no_filter_knob():
    """#2888: the NH filter removed KE / angular momentum with no sink and
    nothing selected it; it was withdrawn, not left as a dormant path."""
    from legoesm.atmosphere.dynamics.gcm import spectral_nh
    fields = spectral_nh.SpectralNHConfig._fields
    assert "spectral_filter_strength" not in fields
    assert "spectral_filter_order" not in fields
    assert not hasattr(spectral_nh.SpectralCompressibleEulerModel,
                       "_apply_spectral_filter")


@pytest.mark.parametrize("other", [
    np.array([2.0], dtype=np.float64),
    np.array([1.0], dtype=np.float32),
    np.array([[1.0]], dtype=np.float64),
    np.array([np.nan], dtype=np.float64),
])
def test_withdrawal_verifier_rejects_changed_leaves(other):
    """The parity instrument must reject values, dtype, shape and NaNs."""
    import runpy
    from pathlib import Path
    verifier = runpy.run_path(str(Path(__file__).resolve().parents[2]
                                 / "scripts/validate/nh_optin_withdrawal_defaults.py"))
    reference = np.array([1.0], dtype=np.float64)
    verifier["identical"](reference, reference.copy())
    with pytest.raises(AssertionError):
        verifier["identical"](reference, other)
    verifier["must_fail"](lambda: verifier["identical"](reference, other))
    with pytest.raises(AssertionError, match="planted violation was accepted"):
        verifier["must_fail"](lambda: verifier["identical"](reference, reference.copy()))
