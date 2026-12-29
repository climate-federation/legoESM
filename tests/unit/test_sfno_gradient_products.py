"""The SFNO block's products of gradients and its norm over the whole sphere."""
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
from legoesm.ml.sfno import SFNO, SFNOConfig  # noqa: E402
from legoesm.ml.sfno_block import GradientProducts, SFNOBlock  # noqa: E402

L = 15


@pytest.fixture(scope="module")
def grid():
    return create_gaussian_grid(L, dealiasing="linear")


def _hat(grid, n, seed, top=6):
    """Random coefficients of ``n`` real fields without a mean, up to degree ``top``."""
    a = np.random.default_rng(seed).normal(size=(2, grid.ls.size, n))
    ls, ms = np.asarray(grid.ls)[:, None], np.asarray(grid.ms)[:, None]
    return jnp.asarray(np.where((ls > 0) & (ls <= top), a[0] + 1j * a[1] * (ms > 0), 0.0))


def test_products_are_the_dot_and_the_cross_product_of_the_gradients(grid):
    """A filter that keeps two fields, one pair (first, second): both products, exactly."""
    hat, n_l = _hat(grid, 3, 0), int(grid.ls.max()) + 1
    size = np.sqrt(np.arange(n_l) * (np.arange(n_l) + 1.0)) / float(grid.radius)
    keep = np.eye(2, 3)[None] * size[:, None, None]             # undoes the block's own scaling
    layer = GradientProducts(grid, 3, 2, 4, key=jax.random.PRNGKey(0))
    layer = eqx.tree_at(
        lambda m: (m.conv.weight_real, m.conv.weight_imag, m.pairs, m.out.weight), layer,
        (jnp.asarray(keep), jnp.zeros((n_l - 1, 2, 3)),
         jnp.asarray([[[1.0, 0.0]] * 2 + [[0.0, 1.0]] * 2, np.zeros((4, 2))]) * 1e6, jnp.eye(4)))
    got = layer(hat, grid) / 1e12
    (ax, bx), (ay, by) = (np.moveaxis(np.asarray(c[..., :2]), -1, 0)
                          for c in spectral_gradient_3d(grid, hat))
    want = np.stack([ax * bx + ay * by] * 2 + [ax * by - ay * bx] * 2, -1)
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-6 * np.abs(want).max())


def _upside_down(x):
    """A field after half a turn of the sphere about an axis through the equator, lon 0."""
    return jnp.roll(x[::-1, ::-1], 1, axis=1)


@pytest.mark.parametrize("norm", ["point", "sphere"])
def test_a_block_does_not_depend_on_what_is_called_east(grid, norm):
    """Half a turn about an axis through the equator turns east into west and north into
    south; with real filters (complex ones know east) the answer turns with the fields."""
    block = SFNOBlock(grid, 6, spectral_weights="per_degree_complex", gradient_products=3,
                      norm=norm, key=jax.random.PRNGKey(0))
    imag = lambda b: (b.spectral_conv.weight_imag, b.products.conv.weight_imag)  # noqa: E731
    block = eqx.tree_at(imag, block, tuple(0.0 * w for w in imag(block)))
    x = sh_synthesis_3d(grid, _hat(grid, 6, 3)).astype(jnp.float32)
    out = block(x, grid)
    np.testing.assert_allclose(block(_upside_down(x), grid), _upside_down(out), atol=1e-5)
    without = eqx.tree_at(lambda b: b.products.out.weight, block, replace_fn=lambda w: 0.0 * w)
    assert float(jnp.abs(out - without(x, grid)).max()) > 0.01


def test_one_size_for_the_sphere_keeps_the_shape_of_the_fields(grid):
    """The branch then sees the fields times one number, the same for every point: ten times
    the fields give the same change.  A norm per point sees other shapes."""
    x = sh_synthesis_3d(grid, _hat(grid, 6, 4)).astype(jnp.float32) + 0.3
    change = lambda b, x: b(x, grid) - x                                       # noqa: E731
    make = lambda norm: SFNOBlock(grid, 6, norm=norm, key=jax.random.PRNGKey(1),  # noqa: E731
                                  spectral_weights="per_degree_complex")
    sphere, point = make("sphere"), make("point")
    np.testing.assert_allclose(change(sphere, 10 * x), change(sphere, x), atol=1e-4)
    local = 1 + 0.5 * grid.sin_lat[:, None, None].astype(jnp.float32)
    assert float(jnp.abs(change(sphere, local * x) - change(sphere, x)).max()) > 0.05
    same = 1.0 * local                  # per point: a factor per point and a common shift vanish
    shifted = x - x.mean(-1, keepdims=True)
    np.testing.assert_allclose(change(point, same * shifted), change(point, shifted), atol=1e-3)


def test_every_weight_has_a_gradient_and_the_default_is_the_old_network(grid):
    config = SFNOConfig(in_channels=3, out_channels=2, embed_dim=8, n_blocks=2,
                        residual_prediction=False, spectral_weights="per_degree_complex")
    key = jax.random.PRNGKey(2)
    old, new = (SFNO(c, grid, key=key) for c in (
        config, config._replace(gradient_products=4, block_norm="sphere")))
    x = jnp.asarray(np.random.default_rng(6).normal(size=(grid.n_lat, grid.n_lon, 3)))
    grads = eqx.filter_grad(lambda m: (m(x, grid) ** 2).mean())(new)
    for path, g in jax.tree_util.tree_leaves_with_path(grads):
        assert np.isfinite(g).all() and np.abs(g).max() > 0, jax.tree_util.keystr(path)
    # the shared weights start the same; the old network has no others
    bare = eqx.tree_at(lambda m: [b.products for b in m.blocks], new, [None] * 2,
                       is_leaf=lambda b: b is None)
    a, b = (jax.tree.leaves(eqx.filter(m, eqx.is_array)) for m in (old, bare))
    assert len(a) == len(b) and all((p == q).all() for p, q in zip(a, b))


def test_an_unknown_norm_is_refused(grid):
    with pytest.raises(ValueError, match="norm"):
        SFNOBlock(grid, 4, norm="instance", key=jax.random.PRNGKey(0))
