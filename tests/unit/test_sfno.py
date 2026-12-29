"""Unit tests for the SFNO architecture and ML modules."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import equinox as eqx

from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.core.normalization import (
    NormalizationStats,
    normalize,
    denormalize,
    compute_normalization_stats,
    save_normalization_stats,
    load_normalization_stats,
)
from legoesm.ml.spectral_conv import SpectralConv
from legoesm.ml.sfno_block import SFNOBlock
from legoesm.ml.sfno import SFNO, SFNOConfig

# Enable float64 for SHT accuracy
jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def grid_t10():
    """Small T10 grid for fast tests."""
    return create_gaussian_grid(n_max=10)


@pytest.fixture(scope="module")
def key():
    return jax.random.PRNGKey(42)


# =============================================================================
# Normalization tests
# =============================================================================

class TestNormalization:

    def test_round_trip(self):
        """Normalize then denormalize should recover the original."""
        x = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        stats = NormalizationStats(
            mean=jnp.array([2.0, 3.0]),
            std=jnp.array([1.0, 1.0]),
        )
        recovered = denormalize(normalize(x, stats), stats)
        np.testing.assert_allclose(recovered, x, atol=1e-6)

    def test_compute_stats(self):
        """Computed stats should give zero-mean, unit-std after normalization."""
        rng = np.random.default_rng(0)
        data = jnp.array(rng.standard_normal((100, 3)))
        stats = compute_normalization_stats(data)
        normed = normalize(data, stats)
        np.testing.assert_allclose(jnp.mean(normed, axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(jnp.std(normed, axis=0), 1.0, atol=1e-2)

    def test_eps_floor(self):
        """Channels with zero variance should get eps-floored std."""
        data = jnp.ones((10, 2))
        stats = compute_normalization_stats(data, eps=1e-6)
        assert jnp.all(stats.std >= 1e-6)

    def test_compute_stats_per_channel_and_std_floor(self):
        """Per-channel mean/std correct; a constant channel is std-floored.

        Guards the sfno_full stats path: channel 0 varies (mean/std computable),
        channel 1 is CONSTANT (var 0 -> std must be floored, not 0).
        """
        eps = 1e-6
        # (n_samples, n_spatial, n_channels): ch0 = [1,3] per sample (mean 2,
        # population std 1), ch1 constant 5.0.
        data = jnp.array(
            [[[1.0, 5.0], [3.0, 5.0]],
             [[1.0, 5.0], [3.0, 5.0]]]
        )
        stats = compute_normalization_stats(data, eps=eps)
        np.testing.assert_allclose(stats.mean, [2.0, 5.0], atol=1e-6)
        # ch0 population std = 1.0; ch1 constant -> std floored to eps.
        np.testing.assert_allclose(stats.std[0], 1.0, atol=1e-6)
        np.testing.assert_allclose(stats.std[1], eps, atol=1e-12)
        assert jnp.all(stats.std >= eps)

    def test_sidecar_round_trip(self, tmp_path):
        """save_normalization_stats -> load_normalization_stats preserves values.

        This is the checkpoint-compat mechanism for sfno_full: the eqx
        checkpoint serialises only the SFNO leaves, so norm_stats travel in an
        .npz sidecar. Train + eval must read identical values.
        """
        stats = NormalizationStats(
            mean=jnp.array([1.0, -2.5, 1.0e5, 3.0e-3]),
            std=jnp.array([0.5, 1.0e-6, 900.0, 4.0e-4]),
        )
        path = tmp_path / "norm_stats.npz"
        save_normalization_stats(stats, path)
        assert path.exists()
        loaded = load_normalization_stats(path)
        np.testing.assert_allclose(loaded.mean, stats.mean, rtol=0, atol=0)
        np.testing.assert_allclose(loaded.std, stats.std, rtol=0, atol=0)
        # Round-trips as a working NormalizationStats (normalize/denormalize).
        x = jnp.array([2.0, -2.5, 1.0e5 + 900.0, 3.0e-3])
        rec = denormalize(normalize(x, loaded), loaded)
        np.testing.assert_allclose(rec, x, rtol=1e-6)

    def test_save_rejects_shape_mismatch(self, tmp_path):
        bad = NormalizationStats(mean=jnp.zeros(3), std=jnp.ones(4))
        with pytest.raises(ValueError):
            save_normalization_stats(bad, tmp_path / "bad.npz")

    def test_load_missing_arrays_raises(self, tmp_path):
        path = tmp_path / "wrong.npz"
        np.savez(path, foo=np.zeros(3))
        with pytest.raises(KeyError):
            load_normalization_stats(path)


# =============================================================================
# SpectralConv tests
# =============================================================================

class TestSpectralConv:

    def test_output_shape(self, grid_t10, key):
        """SpectralConv should produce correct output shape."""
        n_sh = grid_t10.n_sh
        conv = SpectralConv(n_sh=n_sh, in_channels=8, out_channels=16, key=key)
        coeffs = jnp.ones((n_sh, 8), dtype=jnp.complex128)
        out = conv(coeffs)
        assert out.shape == (n_sh, 16)
        assert jnp.iscomplexobj(out)

    def test_jit_compatible(self, grid_t10, key):
        """SpectralConv should be JIT-compatible."""
        n_sh = grid_t10.n_sh
        conv = SpectralConv(n_sh=n_sh, in_channels=4, out_channels=4, key=key)
        coeffs = jnp.ones((n_sh, 4), dtype=jnp.complex128)

        @jax.jit
        def apply(conv, x):
            return conv(x)

        out = apply(conv, coeffs)
        assert out.shape == (n_sh, 4)

    def test_weight_shapes(self, key):
        """Weight arrays should have correct shapes."""
        conv = SpectralConv(n_sh=66, in_channels=8, out_channels=16, key=key)
        assert conv.weight_real.shape == (66, 16, 8)
        assert conv.weight_imag.shape == (66, 16, 8)


# =============================================================================
# SFNOBlock tests
# =============================================================================

class TestSFNOBlock:

    def test_output_shape(self, grid_t10, key):
        """SFNOBlock should preserve spatial shape and embed_dim."""
        embed_dim = 16
        block = SFNOBlock(grid=grid_t10, embed_dim=embed_dim, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, embed_dim),
            dtype=jnp.float32,
        )
        out = block(x, grid_t10)
        assert out.shape == x.shape

    def test_skip_connection(self, grid_t10, key):
        """Output should differ from input (non-trivial transform) but
        the skip connection means it's not too far from input."""
        embed_dim = 16
        block = SFNOBlock(grid=grid_t10, embed_dim=embed_dim, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, embed_dim),
            dtype=jnp.float32,
        )
        out = block(x, grid_t10)
        # Should not be identical (learned transform is non-trivial)
        assert not jnp.allclose(out, x)

    def test_no_nans(self, grid_t10, key):
        """SFNOBlock should not produce NaNs."""
        embed_dim = 16
        block = SFNOBlock(grid=grid_t10, embed_dim=embed_dim, key=key)
        rng = jax.random.PRNGKey(123)
        x = jax.random.normal(
            rng, (grid_t10.n_lat, grid_t10.n_lon, embed_dim),
            dtype=jnp.float32,
        )
        out = block(x, grid_t10)
        assert not jnp.any(jnp.isnan(out))


# =============================================================================
# Full SFNO model tests
# =============================================================================

class TestSFNO:

    def test_forward_pass_shape(self, grid_t10, key):
        """SFNO forward pass should produce correct output shape."""
        config = SFNOConfig(
            in_channels=4, out_channels=4,
            embed_dim=16, n_blocks=2, mlp_expansion=2,
        )
        model = SFNO(config=config, grid=grid_t10, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, 4),
            dtype=jnp.float32,
        )
        out = model(x, grid_t10)
        assert out.shape == (grid_t10.n_lat, grid_t10.n_lon, 4)

    def test_residual_prediction(self, grid_t10, key):
        """With residual_prediction=True, output should be close to input
        at initialization (small random weights)."""
        config = SFNOConfig(
            in_channels=4, out_channels=4,
            embed_dim=16, n_blocks=2,
            residual_prediction=True,
        )
        model = SFNO(config=config, grid=grid_t10, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, 4),
            dtype=jnp.float32,
        )
        out = model(x, grid_t10)
        # Residual prediction: output = input + small correction
        diff = jnp.mean(jnp.abs(out - x))
        # At init, the correction should be modest (not orders of magnitude)
        assert diff < 10.0

    def test_no_residual_prediction(self, grid_t10, key):
        """Without residual prediction, output can differ significantly."""
        config = SFNOConfig(
            in_channels=4, out_channels=4,
            embed_dim=16, n_blocks=2,
            residual_prediction=False,
        )
        model = SFNO(config=config, grid=grid_t10, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, 4),
            dtype=jnp.float32,
        )
        out = model(x, grid_t10)
        assert out.shape == x.shape

    def test_gradient_flow(self, grid_t10, key):
        """Gradients should flow through the full SFNO without NaNs."""
        config = SFNOConfig(
            in_channels=4, out_channels=4,
            embed_dim=16, n_blocks=2,
        )
        model = SFNO(config=config, grid=grid_t10, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, 4),
            dtype=jnp.float32,
        )

        def loss_fn(model):
            out = model(x, grid_t10)
            return jnp.mean(out ** 2)

        grads = eqx.filter_grad(loss_fn)(model)

        # Check encoder gradient exists and has no NaNs
        assert grads.encoder.weight is not None
        assert not jnp.any(jnp.isnan(grads.encoder.weight))

        # Check decoder gradient
        assert grads.decoder.weight is not None
        assert not jnp.any(jnp.isnan(grads.decoder.weight))

    def test_different_in_out_channels(self, grid_t10, key):
        """SFNO should work with different input/output channel counts."""
        config = SFNOConfig(
            in_channels=8, out_channels=3,
            embed_dim=16, n_blocks=2,
            residual_prediction=False,
        )
        model = SFNO(config=config, grid=grid_t10, key=key)
        x = jnp.ones(
            (grid_t10.n_lat, grid_t10.n_lon, 8),
            dtype=jnp.float32,
        )
        out = model(x, grid_t10)
        assert out.shape == (grid_t10.n_lat, grid_t10.n_lon, 3)

    def test_no_nans_random_input(self, grid_t10, key):
        """SFNO should not produce NaNs for random inputs."""
        config = SFNOConfig(
            in_channels=4, out_channels=4,
            embed_dim=16, n_blocks=2,
        )
        model = SFNO(config=config, grid=grid_t10, key=key)
        x = jax.random.normal(
            jax.random.PRNGKey(99),
            (grid_t10.n_lat, grid_t10.n_lon, 4),
            dtype=jnp.float32,
        )
        out = model(x, grid_t10)
        assert not jnp.any(jnp.isnan(out))
        assert jnp.all(jnp.isfinite(out))


# =============================================================================
# Per-degree spectral weights (one real matrix per total wavenumber)
# =============================================================================

def _layer(grid, conv, field):
    """Grid field (n_lat, n_lon, c) -> analysis -> conv -> synthesis."""
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
    return sh_synthesis_3d(grid, conv(sh_analysis_3d(grid, field), grid.ls, grid.ms))


def _axis_field(grid, axis):
    """Two channels, each a cubic in the cosine of the angle to ``axis``."""
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    t = (np.cos(lat) * np.cos(lon) * axis[0] + np.cos(lat) * np.sin(lon) * axis[1]
         + np.sin(lat) * axis[2])
    return t, jnp.asarray(np.stack([t**3 - 0.4 * t + 0.2, 0.7 * t**2 + t], axis=-1))


class TestPerDegreeSpectralConv:

    def test_parameter_count_and_shape(self, grid_t10, key):
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 8, 16, key=key, n_degrees=n_deg)
        leaves = jax.tree.leaves(eqx.filter(conv, eqx.is_array))
        assert [x.shape for x in leaves] == [(n_deg, 16, 8)]
        assert conv.weight_imag is None and not jnp.iscomplexobj(conv.weight_real)
        coeffs = jnp.ones((grid_t10.n_sh, 8), dtype=jnp.complex128)
        out = jax.jit(lambda c, x: c(x, grid_t10.ls, grid_t10.ms))(conv, coeffs)
        assert out.shape == (grid_t10.n_sh, 16)

    def test_matches_the_definition(self, grid_t10, key):
        """out[k, o] = sum_i W[n(k), o, i] in[k, i], by an explicit gather."""
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 3, 5, key=key, n_degrees=n_deg)
        k1, k2 = jax.random.split(key)
        coeffs = (jax.random.normal(k1, (grid_t10.n_sh, 3))
                  + 1j * jax.random.normal(k2, (grid_t10.n_sh, 3)))
        ref = jnp.einsum("koi,ki->ko", conv.weight_real[grid_t10.ls], coeffs)
        np.testing.assert_allclose(conv(coeffs, grid_t10.ls, grid_t10.ms), ref,
                                   rtol=1e-13, atol=1e-13)

    @pytest.mark.parametrize("complex_degrees", [False, True])
    def test_scatters_and_multiplies_real_numbers(self, grid_t10, key, complex_degrees):
        """A GPU runs a complex128 scatter as a loop over its indices, and a real matrix
        times complex numbers costs twice the products: neither in forward nor in
        reverse mode."""
        from jax.extend.core import jaxprs_in_params
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 3, 5, key=key, n_degrees=n_deg,
                            complex_degrees=complex_degrees)
        k1, k2 = jax.random.split(key)
        coeffs = (jax.random.normal(k1, (grid_t10.n_sh, 3))
                  + 1j * jax.random.normal(k2, (grid_t10.n_sh, 3)))

        def apply(m, x):
            return m(x, grid_t10.ls, grid_t10.ms)

        def back(m, x):
            out, pull = eqx.filter_vjp(apply, m, x)
            return pull(out)

        def heavy(jaxpr):
            for eqn in jaxpr.eqns:
                if eqn.primitive.name.startswith(("scatter", "dot_general")):
                    yield eqn.primitive.name, eqn.invars[0].aval.dtype
                for sub in jaxprs_in_params(eqn.params):
                    yield from heavy(sub)

        for fn in (apply, back):
            found = list(heavy(eqx.filter_make_jaxpr(fn)(conv, coeffs)[0].jaxpr))
            assert found and {str(t) for _, t in found} == {"float64"}, found

    def test_needs_the_degree_index(self, grid_t10, key):
        conv = SpectralConv(grid_t10.n_sh, 2, 2, key=key, n_degrees=11)
        with pytest.raises(ValueError, match="ls and ms"):
            conv(jnp.ones((grid_t10.n_sh, 2), dtype=jnp.complex128))

    @pytest.mark.parametrize("per_degree", [True, False])
    def test_commutes_with_rotations(self, grid_t10, key, per_degree):
        """A field depending only on the angle to an axis must come out as the
        SAME function of that angle whatever the axis.  The per-coefficient
        layer does not do this (control)."""
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 2, 2, key=key,
                            n_degrees=n_deg if per_degree else None)
        t0, f0 = _axis_field(grid_t10, (0.0, 0.0, 1.0))
        t1, f1 = _axis_field(grid_t10, (0.6, 0.48, 0.64))
        out0, out1 = _layer(grid_t10, conv, f0), _layer(grid_t10, conv, f1)
        err = 0.0
        for c in range(2):
            poly = np.polyfit(t0.ravel(), np.asarray(out0[..., c]).ravel(), 3)
            err = max(err, float(np.max(np.abs(np.polyval(poly, t1) - out1[..., c]))))
        scale = float(np.max(np.abs(out1)))
        if per_degree:
            assert err < 1e-10 * scale
        else:
            assert err > 1e-2 * scale

    def test_initial_weights_keep_the_field_variance(self, grid_t10, key):
        """Area-mean square out / in is O(1) at initialisation (it would be
        ~1/n_sh with the per-coefficient layer's scale)."""
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 64, 64, key=key, n_degrees=n_deg)
        k1, k2 = jax.random.split(jax.random.PRNGKey(7))
        coeffs = (jax.random.normal(k1, (grid_t10.n_sh, 64))
                  + 1j * jax.random.normal(k2, (grid_t10.n_sh, 64)))
        from legoesm.grids.gaussian import sh_synthesis_3d
        w = np.asarray(grid_t10.weights)[:, None, None]
        ms_in = float(np.mean(np.asarray(sh_synthesis_3d(grid_t10, coeffs)) ** 2 * w))
        out = conv(coeffs, grid_t10.ls, grid_t10.ms)
        ms_out = float(np.mean(np.asarray(sh_synthesis_3d(grid_t10, out)) ** 2 * w))
        assert 0.6 < ms_out / ms_in < 1.6, ms_out / ms_in

    def test_gradient(self, grid_t10, key):
        from jax.test_util import check_grads
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 2, 2, key=key, n_degrees=n_deg)
        _, f = _axis_field(grid_t10, (0.6, 0.48, 0.64))

        def loss(w):
            c = eqx.tree_at(lambda m: m.weight_real, conv, w)
            return jnp.sum(_layer(grid_t10, c, f) ** 2)

        check_grads(loss, (conv.weight_real,), order=2, modes=("rev",))
        g = jax.grad(loss)(conv.weight_real)
        # f is a cubic: degrees 0..3 carry gradient, higher ones see no input.
        assert bool(jnp.all(jnp.any(g[:4] != 0.0, axis=(1, 2))))


class TestPerDegreeSFNO:

    def test_unknown_selection_raises(self, grid_t10, key):
        with pytest.raises(ValueError, match="spectral_weights"):
            SFNO(SFNOConfig(embed_dim=8, n_blocks=1, spectral_weights="per_order"),
                 grid_t10, key=key)

    def test_default_is_unchanged(self, grid_t10, key):
        assert SFNOConfig().spectral_weights == "per_coefficient"
        model = SFNO(SFNOConfig(embed_dim=8, n_blocks=1), grid_t10, key=key)
        conv = model.blocks[0].spectral_conv
        assert conv.n_degrees is None
        assert conv.weight_real.shape == conv.weight_imag.shape == (grid_t10.n_sh, 8, 8)

    def test_default_layer_is_bit_identical_to_the_original(self, grid_t10, key):
        """Weights and output against the layer as it was, rebuilt here."""
        import math
        n_sh = grid_t10.n_sh
        conv = SpectralConv(n_sh, 3, 5, key=key)
        k_r, k_i = jax.random.split(key)
        scale = 1.0 / math.sqrt(n_sh * 3)
        w_r = scale * jax.random.normal(k_r, (n_sh, 5, 3), dtype=jnp.float64)
        w_i = scale * jax.random.normal(k_i, (n_sh, 5, 3), dtype=jnp.float64)
        assert bool(jnp.all(conv.weight_real == w_r)) and bool(jnp.all(conv.weight_imag == w_i))
        coeffs = jax.random.normal(key, (n_sh, 3)) + 1j * jax.random.normal(k_r, (n_sh, 3))
        ref = jnp.einsum("koi,ki->ko", w_r + 1j * w_i, coeffs)
        assert bool(jnp.all(conv(coeffs) == ref))
        assert bool(jnp.all(conv(coeffs, grid_t10.ls, grid_t10.ms) == ref))

    def test_forward_and_every_leaf_gets_gradient(self, grid_t10, key):
        cfg = SFNOConfig(in_channels=5, out_channels=3, embed_dim=8, n_blocks=2,
                         spectral_weights="per_degree")
        model = SFNO(cfg, grid_t10, key=key)
        n_deg = int(grid_t10.ls.max()) + 1
        assert model.blocks[0].spectral_conv.weight_real.shape == (n_deg, 8, 8)
        x = jax.random.normal(key, (grid_t10.n_lat, grid_t10.n_lon, 5), dtype=jnp.float32)
        assert model(x, grid_t10).shape == (grid_t10.n_lat, grid_t10.n_lon, 3)
        g = eqx.filter_grad(lambda m: jnp.sum(m(x, grid_t10) ** 2))(model)
        for leaf in jax.tree.leaves(g):
            assert bool(jnp.all(jnp.isfinite(leaf))) and bool(jnp.any(leaf != 0.0))


def test_gradient_checkpoint_survives_the_compiler(grid_t10, key):
    """Every block's recomputation is behind an optimization barrier (without
    it the GPU compiler merges it away and no memory is saved), and neither
    output nor gradient changes."""
    x = jax.random.normal(key, (grid_t10.n_lat, grid_t10.n_lon, 4), dtype=jnp.float32)
    grads, barriers = [], []
    for ck in (False, True):
        model = SFNO(SFNOConfig(embed_dim=8, n_blocks=3, gradient_checkpoint=ck,
                                spectral_weights="per_degree_complex"), grid_t10, key=key)
        arrays, static = eqx.partition(model, eqx.is_array)
        g = jax.jit(jax.grad(lambda a: jnp.sum(eqx.combine(a, static)(x, grid_t10) ** 2)))
        barriers.append(g.lower(arrays).as_text().count("optimization_barrier"))
        grads.append(jax.tree.leaves(g(arrays)))
    assert barriers[0] == 0 and barriers[1] >= 3, barriers
    for a, b in zip(*grads):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6 * float(jnp.max(jnp.abs(a))))


class TestEastWest:
    """A network of real per-degree filters and pointwise maps commutes with
    mirroring longitude, so it cannot represent a zonal derivative."""

    @staticmethod
    def _model(grid, key, weights):
        cfg = SFNOConfig(in_channels=2, out_channels=1, embed_dim=16, n_blocks=2,
                         residual_prediction=False, spectral_weights=weights)
        return SFNO(cfg, grid, key=key)

    @staticmethod
    def _pairs(grid, key, n):
        """Random fields f (degrees <= 5) with df/dlon, each with its mirror."""
        from legoesm.grids.gaussian import sh_synthesis_3d
        k1, k2 = jax.random.split(key)
        c = (jax.random.normal(k1, (grid.n_sh, n)) + 1j * jax.random.normal(k2, (grid.n_sh, n)))
        c = jnp.where((grid.ls <= 5)[:, None], c, 0.0)
        c = jnp.where((grid.ms == 0)[:, None], c.real, c)
        f = jnp.moveaxis(sh_synthesis_3d(grid, c), -1, 0)
        g = jnp.moveaxis(sh_synthesis_3d(grid, 1j * grid.ms[:, None] * c), -1, 0)
        f, g = (jnp.concatenate([f, f[:, :, ::-1]]),
                jnp.concatenate([g, -g[:, :, ::-1]]) / jnp.std(g))
        lat = jnp.broadcast_to(jnp.sin(grid.lat)[:, None], f.shape)
        return jnp.stack([f, lat], axis=-1).astype(jnp.float32), g[..., None]

    @pytest.mark.parametrize("weights,mirror_blind", [
        ("per_degree", True), ("per_degree_complex", False)])
    def test_mirror(self, grid_t10, key, weights, mirror_blind):
        model = self._model(grid_t10, key, weights)
        x = jax.random.normal(key, (grid_t10.n_lat, grid_t10.n_lon, 2), dtype=jnp.float32)
        a, b = model(x[:, ::-1], grid_t10), model(x, grid_t10)[:, ::-1]
        diff = float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
        assert diff < 1e-5 if mirror_blind else diff > 1e-2
        # neither prefers a longitude
        a, b = model(jnp.roll(x, 5, axis=1), grid_t10), jnp.roll(model(x, grid_t10), 5, axis=1)
        assert float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b))) < 1e-5

    @pytest.mark.parametrize("weights,learns", [
        ("per_degree", False), ("per_degree_complex", True)])
    def test_learns_a_zonal_derivative(self, grid_t10, key, weights, learns):
        """On mirrored pairs a mirror-blind prediction p of a target g scores
        |p - g|^2 + |p + g|^2 >= 2 |g|^2: never better than predicting zero."""
        import optax
        x, y = self._pairs(grid_t10, key, 8)
        w = grid_t10.weights[None, :, None, None]

        def loss(m):
            p = jax.vmap(lambda v: m(v, grid_t10))(x)
            return jnp.sum(w * (p - y) ** 2) / jnp.sum(w * y ** 2)

        model = self._model(grid_t10, key, weights)
        opt = optax.adam(3e-3)
        state = opt.init(eqx.filter(model, eqx.is_array))

        @eqx.filter_jit
        def step(m, s):
            value, g = eqx.filter_value_and_grad(loss)(m)
            up, s = opt.update(g, s)
            return eqx.apply_updates(m, up), s, value

        for _ in range(400):
            model, state, _ = step(model, state)
        final = float(loss(model))
        assert final < 0.05 if learns else final > 1.0 - 1e-5, final

    def test_complex_degrees_definition_gradient_and_zonal_mean(self, grid_t10, key):
        from jax.test_util import check_grads
        n_deg = int(grid_t10.ls.max()) + 1
        conv = SpectralConv(grid_t10.n_sh, 3, 5, key=key, n_degrees=n_deg, complex_degrees=True)
        k1, k2 = jax.random.split(key)
        c = (jax.random.normal(k1, (grid_t10.n_sh, 3))
             + 1j * jax.random.normal(k2, (grid_t10.n_sh, 3)))
        c = jnp.where((grid_t10.ms == 0)[:, None], c.real, c)
        out = conv(c, grid_t10.ls, grid_t10.ms)
        assert conv.weight_imag.shape == (n_deg - 1, 5, 3)      # degree 0 has no m > 0
        w = conv.weight_real + 1j * jnp.pad(conv.weight_imag, ((1, 0), (0, 0), (0, 0)))
        ref = jnp.einsum("koi,ki->ko", w[grid_t10.ls], c)
        zonal = np.asarray(grid_t10.ms) == 0
        np.testing.assert_allclose(out[~zonal], ref[~zonal], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(out[zonal], ref[zonal].real, rtol=1e-13, atol=1e-13)

        def loss(wr, wi):
            m = eqx.tree_at(lambda q: (q.weight_real, q.weight_imag), conv, (wr, wi))
            return jnp.sum(jnp.abs(m(c, grid_t10.ls, grid_t10.ms)) ** 2)

        check_grads(loss, (conv.weight_real, conv.weight_imag), order=2, modes=("rev",))
        for g in jax.grad(loss, (0, 1))(conv.weight_real, conv.weight_imag):
            assert bool(jnp.all(jnp.any(g != 0.0, axis=(1, 2))))  # every degree is trained
        with pytest.raises(ValueError, match="needs n_degrees"):
            SpectralConv(grid_t10.n_sh, 2, 2, key=key, complex_degrees=True)


# =============================================================================
# Single-precision transforms (grid built with run_dtype=float32)
# =============================================================================

class TestSinglePrecisionPath:

    @pytest.fixture(scope="class")
    def grid32(self):
        return create_gaussian_grid(n_max=10, run_dtype=jnp.float32)

    def test_transform_round_trip_error_single_vs_double(self, grid_t10, grid32):
        from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
        _, f = _axis_field(grid_t10, (0.6, 0.48, 0.64))          # band-limited
        back64 = sh_synthesis_3d(grid_t10, sh_analysis_3d(grid_t10, f))
        c32 = sh_analysis_3d(grid32, f.astype(jnp.float32))
        back32 = sh_synthesis_3d(grid32, c32)
        assert c32.dtype == jnp.complex64 and back32.dtype == jnp.float32
        e64 = float(jnp.max(jnp.abs(back64 - f)))
        e32 = float(jnp.max(jnp.abs(back32 - f)))
        assert e64 < 1e-12
        assert 1e-9 < e32 < 2e-5                                 # single-precision round-off

    @pytest.mark.parametrize("weights", ["per_degree", "per_degree_complex", "per_coefficient"])
    def test_model_follows_the_grid_precision(self, grid_t10, grid32, key, weights):
        cfg = SFNOConfig(in_channels=5, out_channels=3, embed_dim=8, n_blocks=2,
                         spectral_weights=weights)
        model = SFNO(cfg, grid_t10, key=key)                     # double-trained weights
        x = jax.random.normal(key, (grid_t10.n_lat, grid_t10.n_lon, 5), dtype=jnp.float32)
        from legoesm.ml.s2s.sfno_slab.training import cast_model_to_float32
        model32 = cast_model_to_float32(model)
        y64, y32 = model(x, grid_t10), model32(x, grid32)
        assert y32.dtype == jnp.float32
        err = float(jnp.max(jnp.abs(y32 - y64)) / jnp.max(jnp.abs(y64)))    # relative
        assert 0.0 < err < 1e-4
        # nothing inside runs in double: no float64 / complex128 ARRAY in the
        # traced program (scalar grid constants are cast on entry)
        import re
        double = re.compile(r"(f64|c128)\[\d")
        assert not double.search(str(jax.make_jaxpr(lambda m, v: m(v, grid32))(model32, x)))
        assert double.search(str(jax.make_jaxpr(lambda m, v: m(v, grid_t10))(model, x)))  # control
        g = eqx.filter_grad(lambda m: jnp.sum(m(x, grid32) ** 2))(model32)
        assert all(bool(jnp.all(jnp.isfinite(v))) and bool(jnp.any(v != 0.0))
                   for v in jax.tree.leaves(g))
