"""Shared exponential spectral filter (grids.gaussian.exponential_spectral_filter).

1. Bitwise equal to the pre-consolidation spectral PE (jnp) and spectral SW
   (host numpy float64) expressions.
2. Consumers use the shared symbol.
3. New opt-in filter on the spectral NH dycore: off by default (no filter
   built, step unchanged); on, it multiplies exactly vor/div/theta'/w of the
   unfiltered step by the filter, leaves J*rho', tracers and n = 0 alone, and
   damps high-wavenumber noise faster than the unfiltered run.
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
        legacy = jnp.exp(-alpha * (grid.ls / grid.n_max) ** order)
        assert _bitwise_equal(exponential_spectral_filter(
            grid.ls, grid.n_max, order=order, cutoff_fraction=cut), legacy)
        # spectral_sw (pre-PR, host numpy float64)
        a_np = -np.log(float(cut))
        r_np = np.asarray(grid.ls, dtype=np.float64) / float(grid.n_max)
        assert _bitwise_equal(exponential_spectral_filter(
            np.asarray(grid.ls, dtype=np.float64), float(grid.n_max),
            order=order, cutoff_fraction=float(cut), xp=np),
            np.exp(-a_np * r_np ** order))


def test_filter_values(grid):
    f = np.asarray(exponential_spectral_filter(grid.ls, grid.n_max, 8, 0.1))
    ls = np.asarray(grid.ls)
    assert np.all(f[ls == 0] == 1.0)
    np.testing.assert_allclose(f[ls == grid.n_max], 0.1, rtol=1e-6)   # grid.ls dtype
    assert np.all(np.diff(f[np.argsort(ls, kind="stable")]) <= 0.0)


def test_consumers_use_the_shared_symbol(grid, monkeypatch):
    from legoesm.atmosphere.dynamics.gcm import spectral_nh, spectral_pe, spectral_sw
    assert spectral_pe.compute_spectral_filter is gaussian.exponential_spectral_filter
    assert spectral_nh.exponential_spectral_filter is gaussian.exponential_spectral_filter
    calls = []
    real = spectral_sw.exponential_spectral_filter
    monkeypatch.setattr(spectral_sw, "exponential_spectral_filter",
                        lambda *a, **k: calls.append(k.get("xp")) or real(*a, **k))
    spectral_sw.SpectralShallowWaterModel(
        grid, spectral_sw.SpectralSWConfig(spectral_filter_order=8))
    assert calls == [np]


# --- spectral NH opt-in filter ------------------------------------------------

def _nh(grid, **cfg):
    from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        SpectralCompressibleEulerModel, SpectralNHConfig, nh_rest_state_spectral)
    hc = create_height_coordinate(8, 24000.0)
    tm = compute_terrain_metric(jnp.zeros((grid.n_lat, grid.n_lon)), hc)
    st = nh_rest_state_spectral(grid, hc, n_tracers=1)
    rng = np.random.default_rng(4)
    ls = np.asarray(grid.ls)
    keep = ((ls > 0) & (ls <= int(0.6 * grid.n_max)))[:, None]
    add = lambda x, a: x.replace(data=(x.data + a * keep.reshape(
        (-1,) + (1,) * (x.data.ndim - 1)) * rng.standard_normal(
        x.data.shape)).astype(x.data.dtype))
    st = st._replace(vor_hat=add(st.vor_hat, 1e-6), div_hat=add(st.div_hat, 1e-7),
                     theta_prime_hat=add(st.theta_prime_hat, 1e-2),
                     w_hat=add(st.w_hat, 1e-3),
                     tracers_hat=add(st.tracers_hat, 1e-6))   # nonzero tracer modes
    m = SpectralCompressibleEulerModel(grid, hc, tm, SpectralNHConfig(
        n_acoustic_substeps=4, sponge_coeff=0.0, **cfg))
    return m, st


def test_nh_filter_off_by_default(grid):
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import SpectralNHConfig
    assert SpectralNHConfig().spectral_filter_strength == 0.0
    m, st = _nh(grid)
    assert m._spectral_filter is None
    on, _ = _nh(grid, spectral_filter_strength=0.1)
    assert on._spectral_filter.dtype == on.grid.Pnm.dtype
    assert on._spectral_filter.sharding == on.grid.ls.sharding   # lives with the grid
    out = m._apply_spectral_filter(st)
    assert out is st


def _step(m, st, path):
    if path == "on_cpu":                    # batched-CPU integrate() body
        return m._step_on_cpu(st, 30.0, m.compute_dry_mass(st))
    if path == "cpu_placement":             # Metal branch of _step_jit, CPU as both devices
        cpu = jax.devices("cpu")[0]
        m._use_cpu_for_spectral, m._cpu_device, m._default_device = True, cpu, cpu
    return m.step(st, 30.0)


@pytest.mark.parametrize("path", ["jit", "cpu_placement", "on_cpu"])
def test_nh_filter_is_exact_post_step_multiply(grid, path):
    """All three step paths, with the anchored mass fixer on (it only moves
    J*rho', which the filter does not touch)."""
    fm = dict(fix_mass=True, anchor_mass_to_initial=True)
    off, st = _nh(grid, **fm)
    on, _ = _nh(grid, spectral_filter_strength=0.2, spectral_filter_order=4, **fm)
    a, b = _step(off, st, path), _step(on, st, path)
    for k in st._fields:
        if getattr(st, k) is not None:
            assert getattr(b, k).data.dtype == getattr(st, k).data.dtype, k
    sf = np.asarray(on._spectral_filter)
    for k in ("vor_hat", "div_hat", "theta_prime_hat", "w_hat"):
        want = np.asarray(getattr(a, k).data) * sf[:, None]
        np.testing.assert_allclose(np.asarray(getattr(b, k).data), want, rtol=0, atol=0)
    for k in ("jrho_prime_hat", "tracers_hat", "phis_hat"):   # mass prognostics untouched
        assert _bitwise_equal(getattr(b, k).data, getattr(a, k).data)
    n0 = np.asarray(grid.ls) == 0
    np.testing.assert_array_equal(np.asarray(b.theta_prime_hat.data)[n0],
                                  np.asarray(a.theta_prime_hat.data)[n0])


def test_nh_filter_damps_small_scales(grid):
    """Damping-rate check on the dycore: after 5 steps the band-edge
    vorticity energy is lower with the filter than without, the large scales
    are within 1 % of the unfiltered run."""
    off, st = _nh(grid)
    on, _ = _nh(grid, spectral_filter_strength=0.1, spectral_filter_order=8)
    a = b = st
    for _ in range(5):
        a, b = off.step(a, 30.0), on.step(b, 30.0)
    ls = np.asarray(grid.ls)
    hi = (ls >= int(0.5 * grid.n_max)) & (ls <= int(0.6 * grid.n_max))
    lo = (ls > 0) & (ls <= 3)
    e = lambda s, m: float(np.sum(np.abs(np.asarray(s.vor_hat.data)[m]) ** 2))
    assert e(b, hi) < 0.9 * e(a, hi)
    np.testing.assert_allclose(e(b, lo), e(a, lo), rtol=1e-2)
    assert np.all(np.isfinite(np.asarray(b.w_hat.data)))


@pytest.mark.parametrize("bad", [dict(spectral_filter_strength=1.5),
                                 dict(spectral_filter_strength=-0.1),
                                 dict(spectral_filter_strength=0.1, spectral_filter_order=0),
                                 dict(spectral_filter_strength=0.1, spectral_filter_order=True),
                                 dict(spectral_filter_strength=True),
                                 dict(spectral_filter_strength=np.bool_(False))])
def test_nh_filter_rejects_bad_config(grid, bad):
    with pytest.raises(ValueError, match="spectral_filter"):
        _nh(grid, **bad)
