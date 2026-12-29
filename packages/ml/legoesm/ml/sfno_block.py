"""Single SFNO processor block.

Each block applies:
    1. Layer normalization
    2. SH analysis (grid → spectral)
    3. Learned spectral convolution
    4. SH synthesis (spectral → grid)
    5. GELU activation
    6. Pointwise MLP
    7. Skip connection

The SH transforms reuse legoESM's existing ``sh_analysis_3d`` and
``sh_synthesis_3d`` from ``grids/gaussian.py``, treating the channel/
embed dimension identically to the level axis.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import equinox as eqx

from legoesm.grids.gaussian import (
    GaussianGrid,
    sh_analysis_3d,
    sh_synthesis_3d,
    spectral_gradient_3d,
)
from legoesm.ml.spectral_conv import SpectralConv


SPECTRAL_WEIGHTS = ("per_coefficient", "per_degree", "per_degree_complex")
BLOCK_NORMS = ("point", "sphere")


def m0_imag_mask(grid: GaussianGrid) -> jnp.ndarray:
    """(n_sh, 1, 1) bool: the SH indices with zonal wavenumber m = 0, whose
    imaginary spectral-convolution weights are dead (see SFNOBlock)."""
    return (jnp.asarray(grid.ms) == 0)[:, None, None]


class GradientProducts(eqx.Module):
    """Products of horizontal gradients for a block's hidden layer.

    A filter with one matrix per degree makes ``n_fields`` scalars; ``n_fields`` pairs of
    learned sums of their gradients, each scaled and turned, give their dot and cross
    products.  These hold what a wind from potentials carries, ``grad(chi) . grad(T) +
    k . grad(psi) x grad(T)``, and do not depend on the direction called east."""
    conv: SpectralConv
    pairs: jax.Array
    out: eqx.nn.Linear

    def __init__(self, grid: GaussianGrid, embed_dim: int, n_fields: int, n_hidden: int, *, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.conv = SpectralConv(n_sh=grid.n_sh, in_channels=embed_dim, out_channels=n_fields,
                                 key=k1, n_degrees=int(grid.ls.max()) + 1, complex_degrees=True)
        self.pairs = jax.random.normal(
            k2, (2, 2 * n_fields, n_fields), jnp.float32) / jnp.sqrt(2.0 * n_fields)
        self.out = eqx.nn.Linear(2 * n_fields, n_hidden, use_bias=False, key=k3)

    def __call__(self, coeffs, grid: GaussianGrid):
        # the filtered fields' gradients in the units of the fields
        scale = (grid.radius / jnp.sqrt(jnp.maximum(grid.ls * (grid.ls + 1.0), 1.0)))[:, None]
        with jax.default_matmul_precision("highest"):       # 1 / cos at the poles
            east, north = (c.astype(jnp.float32) for c in spectral_gradient_3d(
                grid, (self.conv(coeffs, grid.ls, grid.ms) * scale).astype(coeffs.dtype)))
        re, im = self.pairs
        e1, e2 = jnp.split(east @ re.T - north @ im.T, 2, axis=-1)
        n1, n2 = jnp.split(north @ re.T + east @ im.T, 2, axis=-1)
        return jax.vmap(jax.vmap(self.out))(
            jnp.concatenate([e1 * e2 + n1 * n2, e1 * n2 - n1 * e2], axis=-1))


class SFNOBlock(eqx.Module):
    """Single SFNO processor block.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid (used for SH transforms; not stored as a
        learnable parameter).
    embed_dim : int
        Embedding dimension (channel count).
    mlp_expansion : int
        Expansion factor for the pointwise MLP hidden dimension.
    key : jax.random.PRNGKey
        Random key for initialization.
    """
    spectral_conv: SpectralConv
    ln: eqx.nn.LayerNorm
    mlp_linear1: eqx.nn.Linear
    mlp_linear2: eqx.nn.Linear
    embed_dim: int = eqx.field(static=True)
    # STATIC on purpose.  ``eqx.nn.Dropout`` stores ``p``/``inference`` as
    # ordinary (non-static) fields, so holding one as a submodule would add two
    # LEAVES to the block and break ``eqx.tree_deserialise_leaves`` against
    # every checkpoint written before this field existed (verified: loading
    # epoch_0059.eqx then raises TreePathError at ``blocks[0].dropout.p``).
    # A static float keeps the leaf list byte-identical; the Dropout object is
    # rebuilt per call, which is free — it holds no arrays.
    dropout_p: float = eqx.field(static=True, default=0.0)
    products: GradientProducts | None = None
    norm: str = eqx.field(static=True, default="point")

    def __init__(
        self,
        grid: GaussianGrid,
        embed_dim: int,
        mlp_expansion: int = 4,
        dropout: float = 0.0,
        spectral_weights: str = "per_coefficient",
        gradient_products: int = 0,
        norm: str = "point",
        *,
        key: jax.Array,
    ):
        if norm not in BLOCK_NORMS:
            raise ValueError(f"norm={norm!r} not in {BLOCK_NORMS}")
        if spectral_weights not in SPECTRAL_WEIGHTS:
            raise ValueError(
                f"spectral_weights={spectral_weights!r} not in {SPECTRAL_WEIGHTS}"
            )
        self.embed_dim = embed_dim
        self.dropout_p = float(dropout)
        k1, k2, k3 = jax.random.split(key, 3)

        conv = SpectralConv(
            n_sh=grid.n_sh,
            in_channels=embed_dim,
            out_channels=embed_dim,
            key=k1,
            n_degrees=(
                None if spectral_weights == "per_coefficient" else int(grid.ls.max()) + 1
            ),
            complex_degrees=spectral_weights == "per_degree_complex",
        )
        # The imaginary weights at m = 0 never reach the output: a real
        # field's m = 0 coefficient is real and the synthesis drops the
        # imaginary part of the m = 0 output. Zero them (the forward pass is
        # unchanged) so a gradient-access gate can exclude them as zero by
        # construction (measured on the WB sfno_full gate, 2026-11-09; vote).
        # The per-degree forms hold no such weights.
        self.spectral_conv = conv if spectral_weights != "per_coefficient" else eqx.tree_at(
            lambda c: c.weight_imag, conv,
            jnp.where(m0_imag_mask(grid), 0.0, conv.weight_imag))

        self.ln = eqx.nn.LayerNorm(embed_dim)

        mlp_hidden = embed_dim * mlp_expansion
        self.mlp_linear1 = eqx.nn.Linear(embed_dim, mlp_hidden, key=k2)
        self.mlp_linear2 = eqx.nn.Linear(mlp_hidden, embed_dim, key=k3)
        self.norm = norm
        self.products = GradientProducts(
            grid, embed_dim, gradient_products, mlp_hidden,
            key=jax.random.fold_in(key, 1)) if gradient_products else None

    def __call__(
        self,
        x: jnp.ndarray,
        grid: GaussianGrid,
        *,
        key: jax.Array | None = None,
    ) -> jnp.ndarray:
        """Forward pass through one SFNO block.

        Parameters
        ----------
        x : array, shape (n_lat, n_lon, embed_dim)
            Input field on the Gaussian grid.
        grid : GaussianGrid
            Grid for SH transforms.
        key : jax.random.PRNGKey, optional
            Dropout key.  ``None`` (default) runs the block deterministically
            (dropout in inference mode); a key draws one MC-Dropout sample.

        Returns
        -------
        array, shape (n_lat, n_lon, embed_dim)
            Output field with skip connection.
        """
        residual = x

        # 1. Layer normalization (over embed_dim axis), or one size for the whole
        # sphere, which keeps the fields' shapes and with them their gradients
        if self.norm == "point":
            x = jax.vmap(jax.vmap(self.ln))(x)  # (n_lat, n_lon, embed_dim)
        else:
            w = grid.weights.astype(x.dtype)[:, None, None]
            x = x / jnp.sqrt((w * x ** 2).mean() / w.mean()) * self.ln.weight + self.ln.bias

        # 2. SH analysis: grid → spectral
        # sh_analysis_3d expects (n_lat, n_lon, nlev) and returns (n_sh, nlev)
        # The transforms run in the grid's precision: float64 by default; a
        # grid built with ``run_dtype=jnp.float32`` runs them (and the
        # spectral weights, cast at the call) in single precision.
        x_f64 = x.astype(grid.Pnm.dtype)
        coeffs = sh_analysis_3d(grid, x_f64)  # (n_sh, embed_dim) complex128
        products = 0.0 if self.products is None else self.products(coeffs, grid)

        # 3. Learned spectral convolution
        coeffs = self.spectral_conv(coeffs, grid.ls, grid.ms)    # (n_sh, embed_dim) complex128

        # 4. SH synthesis: spectral → grid
        x = sh_synthesis_3d(grid, coeffs)      # (n_lat, n_lon, embed_dim) float64
        x = x.astype(jnp.float32)

        # 5. GELU activation
        x = jax.nn.gelu(x)

        # 6. Pointwise MLP, with MC-Dropout on the hidden activation.
        # Position matches U-Cast's residual block (``...SiLU -> dropout ->
        # conv``): on the residual BRANCH, never on the identity path, so the
        # skip connection below stays exact.  ``key=None`` (or p=0) runs the
        # layer in inference mode, i.e. an exact no-op.
        x = jax.vmap(jax.vmap(self.mlp_linear1))(x) + products  # (n_lat, n_lon, mlp_hidden)
        x = jax.nn.gelu(x)
        x = eqx.nn.Dropout(p=self.dropout_p)(
            x, key=key, inference=key is None,
        )
        x = jax.vmap(jax.vmap(self.mlp_linear2))(x)  # (n_lat, n_lon, embed_dim)

        # 7. Skip connection
        return x + residual
