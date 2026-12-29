"""The network with scalar and vector channels: its transforms, frames and gradients."""
from __future__ import annotations

import equinox as eqx
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from legoesm.grids.gaussian import (  # noqa: E402
    create_gaussian_grid,
    sh_synthesis_3d,
    spectral_gradient_3d,
)
from legoesm.ml.sfno import SFNOConfig  # noqa: E402
from legoesm.ml.vector_sfno import (  # noqa: E402
    VectorBlock,
    VectorPairs,
    VectorSFNO,
    vector_analysis,
    vector_synthesis,
)

L = 15


@pytest.fixture(scope="module")
def grid():
    return create_gaussian_grid(L, dealiasing="linear")


def _hat(grid, n, seed, top=L):
    """Random coefficients of ``n`` real fields without a mean, up to degree ``top``."""
    a = np.random.default_rng(seed).normal(size=(2, grid.ls.size, n))
    ls, ms = np.asarray(grid.ls)[:, None], np.asarray(grid.ms)[:, None]
    return jnp.asarray(np.where((ls > 0) & (ls <= top), a[0] + 1j * a[1] * (ms > 0), 0.0))


def test_vectors_and_their_two_parts(grid):
    parts = _hat(grid, 3, 0), _hat(grid, 3, 1)
    east, north = vector_synthesis(grid, *parts)
    for got, want in zip(vector_analysis(grid, east, north), parts):
        np.testing.assert_allclose(got, want, atol=1e-10)
    # in the units of the vectors: the mean square over the sphere is the same
    w = np.asarray(grid.weights)[:, None, None] / (np.asarray(grid.weights).sum() * grid.n_lon)
    size = ((east ** 2 + north ** 2) * w).sum((0, 1))
    alone = sum((sh_synthesis_3d(grid, p) ** 2 * w).sum((0, 1)) for p in parts)
    np.testing.assert_allclose(size, alone, rtol=1e-10)


def test_a_filter_per_degree_holds_the_gradient(grid):
    """With one number per degree a scalar gives its gradient as a vector."""
    s = _hat(grid, 2, 2)
    degree = jnp.sqrt(grid.ls * (grid.ls + 1.0))[:, None] / grid.radius
    got = vector_synthesis(grid, 0.0 * s, -degree * s)
    np.testing.assert_allclose(got, spectral_gradient_3d(grid, s), rtol=0, atol=1e-15)
    assert float(jnp.abs(got[0]).max()) > 1e-7


def _upside_down(x):
    """A field after half a turn of the sphere about an axis through the equator, lon 0."""
    return jnp.roll(x[::-1, ::-1], 1, axis=1)


def test_a_block_does_not_depend_on_what_is_called_east(grid):
    """Half a turn about an axis through the equator turns east into west and north into
    south; the answer must turn with it (with real filters: complex ones know east)."""
    block = VectorBlock(grid, 6, 4, key=jax.random.PRNGKey(0))
    block = eqx.tree_at(lambda b: b.filter.weight_imag, block, 0.0 * block.filter.weight_imag)
    s = sh_synthesis_3d(grid, _hat(grid, 6, 3, 6))
    z = vector_synthesis(grid, _hat(grid, 4, 4, 6), _hat(grid, 4, 5, 6))
    ds, dz = block(s, z, grid)
    rs, rz = block(_upside_down(s), tuple(-_upside_down(c) for c in z), grid)
    np.testing.assert_allclose(rs, _upside_down(ds), atol=1e-5)
    for got, want in zip(rz, dz):
        np.testing.assert_allclose(got, -_upside_down(want), atol=1e-5)
    assert float(jnp.abs(ds - s).max()) > 0.1 and float(jnp.abs(dz[0] - z[0]).max()) > 0.1


def _network(grid, **change):
    pairs = VectorPairs((1, 2), (3, 4), (2.0, 1.0), (1.0, 3.0), (0.5, 0.0), (0.0, 0.0))
    config = SFNOConfig(in_channels=7, out_channels=6, embed_dim=12, n_blocks=2, mlp_expansion=4,
                        residual_prediction=False, gradient_checkpoint=True, dropout=0.0,
                        spectral_weights="per_degree_complex")._replace(**change)
    return VectorSFNO(config, grid, 4, pairs, pairs, key=jax.random.PRNGKey(1))


def test_every_weight_has_a_gradient_and_the_channels_keep_their_places(grid):
    net = _network(grid)
    x = jnp.asarray(np.random.default_rng(6).normal(size=(grid.n_lat, grid.n_lon, 7)))
    assert net(x, grid).shape == (grid.n_lat, grid.n_lon, 6)
    grads = eqx.filter_grad(lambda m: (m(x, grid) ** 2).mean())(net)
    for path, g in jax.tree_util.tree_leaves_with_path(grads):
        assert np.isfinite(g).all() and np.abs(g).max() > 0, jax.tree_util.keystr(path)
    # a vector output alone: only the wind's channels change with the vectors' decoder
    more = eqx.tree_at(lambda m: m.vector_decoder, net, 2.0 * net.vector_decoder)
    moved = np.abs(np.asarray(more(x, grid) - net(x, grid))).max((0, 1))
    assert (moved[1:5] > 0).all() and moved[0] == moved[5] == 0


def test_the_derivative_is_right(grid):
    net = _network(grid, gradient_checkpoint=False)
    net = jax.tree.map(lambda a: a.astype(jnp.float64) if eqx.is_inexact_array(a) else a, net)
    x, d = jnp.asarray(np.random.default_rng(7).normal(size=(2, grid.n_lat, grid.n_lon, 7)))
    f = lambda h: (net(x + h * d, grid) ** 2).mean()  # noqa: E731
    h = 1e-5
    np.testing.assert_allclose(jax.grad(f)(0.0), (f(h) - f(-h)) / (2 * h), rtol=1e-6)


@pytest.mark.parametrize("change", [{"embed_dim": 8}, {"spectral_weights": "per_degree"},
                                    {"dropout": 0.1}])
def test_what_does_not_fit_is_refused(grid, change):
    with pytest.raises(ValueError):
        _network(grid, **change)
