"""Spherical Fourier Neural Operator (SFNO).

Full SFNO model: encoder → N processor blocks → decoder, with an
optional big residual (skip) connection for residual prediction.

The architecture follows NVIDIA/AI2's FourCastNet v2 / ACE design:
1. Pointwise encoder lifts input channels to embed_dim
2. N SFNOBlocks apply spectral convolution + pointwise MLP
3. Pointwise decoder projects back to output channels
4. Big skip: output = input + decoder(processor(encoder(input)))

References
----------
- Bonev et al. (2023). Spherical Fourier Neural Operators: Learning
  Stable Dynamics on the Sphere. ICML.
- Watt-Meyer et al. (2023). ACE: A fast, skillful learned global
  atmospheric model for climate prediction. arXiv:2310.02074.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import equinox as eqx

from legoesm.grids.gaussian import GaussianGrid
from legoesm.ml.sfno_block import SFNOBlock


class SFNOConfig(NamedTuple):
    """Configuration for the SFNO model.

    Attributes
    ----------
    in_channels : int
        Number of input channels (state variables packed into last axis).
    out_channels : int
        Number of output channels (predicted state variables).
    embed_dim : int
        Internal embedding dimension for the processor.
    n_blocks : int
        Number of SFNO processor blocks.
    mlp_expansion : int
        Expansion factor for pointwise MLPs within blocks.
    residual_prediction : bool
        If True, predict residuals: output = input[:out_channels] + decoder(...).
    gradient_checkpoint : bool
        If True, wrap each processor block in ``jax.checkpoint`` so the
        backward pass rematerialises block activations from the input
        instead of storing them.  Trades ~30 % extra forward compute for
        roughly ``n_blocks`` × less peak training memory.  Default off:
        leave inference unaffected and let training drivers opt in.
    dropout : float
        Dropout probability inside every block's MLP.  Acts as a regulariser
        during training and, at inference, as the sole stochasticity source
        for **MC-Dropout** ensembling — the U-Cast recipe (arXiv:2604.09041,
        10 %, flat across 5–15 %).  0.0 (default) is an exact no-op: the
        network stays deterministic and needs no key.
    spectral_weights : str
        ``"per_coefficient"`` (default): one complex weight matrix per
        spherical-harmonic coefficient.  ``"per_degree"``: one real matrix
        per total wavenumber (rotation-equivariant; size grows with n_max
        rather than n_max**2); the network then treats a state and its
        east-west mirror image alike (see ``spectral_conv``).
        ``"per_degree_complex"``: one complex matrix per total wavenumber,
        without that restriction.  Anything else raises.
    learned_position_embedding : bool
        ACE2-style learned per-location embedding: one ``embed_dim`` vector
        per grid point, added to the encoder output, zero-initialised (so it
        starts as a no-op).  Off by default.
    gradient_products : int
        Number of fields of which every block makes the horizontal gradient, and
        of pairs of their sums whose dot and cross products enter its hidden
        layer (``sfno_block.GradientProducts``).  0 (default): none.
    block_norm : str
        ``"point"`` (default): layer norm at every grid point.  ``"sphere"``: one
        size for the whole sphere and all channels.  Anything else raises.
    """
    in_channels: int = 4
    out_channels: int = 4
    embed_dim: int = 256
    n_blocks: int = 8
    mlp_expansion: int = 4
    residual_prediction: bool = True
    gradient_checkpoint: bool = False
    dropout: float = 0.0
    spectral_weights: str = "per_coefficient"
    learned_position_embedding: bool = False
    gradient_products: int = 0
    block_norm: str = "point"


class SFNO(eqx.Module):
    """Spherical Fourier Neural Operator.

    Parameters
    ----------
    config : SFNOConfig
        Model configuration.
    grid : GaussianGrid
        Gaussian grid (used for SH transforms within blocks).
    key : jax.random.PRNGKey
        Random key for initialization.
    """
    encoder: eqx.nn.Linear
    blocks: list[SFNOBlock]
    decoder: eqx.nn.Linear
    pos_embed: jax.Array | None
    config: SFNOConfig = eqx.field(static=True)

    def __init__(
        self,
        config: SFNOConfig,
        grid: GaussianGrid,
        *,
        key: jax.Array,
    ):
        self.config = config
        k_enc, k_dec, k_blocks = jax.random.split(key, 3)

        # Pointwise encoder: in_channels → embed_dim
        self.encoder = eqx.nn.Linear(
            config.in_channels, config.embed_dim, key=k_enc
        )

        # Processor: N SFNO blocks
        block_keys = jax.random.split(k_blocks, config.n_blocks)
        self.blocks = [
            SFNOBlock(
                grid=grid,
                embed_dim=config.embed_dim,
                mlp_expansion=config.mlp_expansion,
                dropout=config.dropout,
                spectral_weights=config.spectral_weights,
                gradient_products=config.gradient_products,
                norm=config.block_norm,
                key=block_keys[i],
            )
            for i in range(config.n_blocks)
        ]

        # Pointwise decoder: embed_dim → out_channels
        self.decoder = eqx.nn.Linear(
            config.embed_dim, config.out_channels, key=k_dec
        )
        self.pos_embed = (
            jnp.zeros((int(grid.n_lat), int(grid.n_lon), config.embed_dim),
                      self.encoder.weight.dtype)
            if config.learned_position_embedding else None)

    def __call__(
        self,
        x: jnp.ndarray,
        grid: GaussianGrid,
        *,
        key: jax.Array | None = None,
    ) -> jnp.ndarray:
        """Forward pass through the full SFNO.

        Parameters
        ----------
        x : array, shape (n_lat, n_lon, in_channels)
            Input field on the Gaussian grid.
        grid : GaussianGrid
            Grid for SH transforms.
        key : jax.random.PRNGKey, optional
            MC-Dropout key.  ``None`` (default) is a deterministic forward
            pass — dropout runs in inference mode, so a ``dropout > 0``
            network still behaves as its own conditional mean.  Supplying a
            key draws ONE stochastic member; distinct keys give distinct
            members (that is the whole ensemble mechanism).

        Returns
        -------
        array, shape (n_lat, n_lon, out_channels)
            Predicted output field.
        """
        # Save input for big residual skip
        x_in = x

        # Encoder: (n_lat, n_lon, in_channels) → (n_lat, n_lon, embed_dim)
        x = jax.vmap(jax.vmap(self.encoder))(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        # Processor: N SFNO blocks.  When ``gradient_checkpoint`` is
        # set, wrap each block call in ``jax.checkpoint`` so the
        # backward pass rematerialises block activations from the
        # block input instead of storing them — typically ``n_blocks×``
        # peak-memory reduction at training time, ~30 % extra forward
        # FLOPs.  Inference (no AD) is unaffected because checkpoint
        # is a no-op outside of grad transforms.
        # One dropout key per block; ``None`` propagates the deterministic
        # path unchanged (and is an empty pytree, so it also passes cleanly
        # through ``jax.checkpoint``).
        block_keys = (
            (None,) * len(self.blocks) if key is None
            else tuple(jax.random.split(key, len(self.blocks)))
        )
        for block, block_key in zip(self.blocks, block_keys):
            if self.config.gradient_checkpoint:
                # keep prevent_cse=True (JAX's default): outside a scan the GPU
                # compiler otherwise merges the recomputation away
                x = jax.checkpoint(
                    lambda x_, k_, b=block: b(x_, grid, key=k_),
                )(x, block_key)
            else:
                x = block(x, grid, key=block_key)

        # Decoder: (n_lat, n_lon, embed_dim) → (n_lat, n_lon, out_channels)
        x = jax.vmap(jax.vmap(self.decoder))(x)

        # Big residual skip (ACE-style)
        if self.config.residual_prediction:
            n_out = self.config.out_channels
            x = x + x_in[..., :n_out]

        return x
