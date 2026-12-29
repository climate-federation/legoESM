"""SFNO whose latent state holds scalars and horizontal vectors.

The filters of :class:`~legoesm.ml.sfno.SFNO` with one matrix per degree treat every
zonal wavenumber alike, and its other layers act point by point: from scalars they make
no gradient, nor what is built from one (advection, the pressure force).  Here part of
the latent channels are vectors, each an eastward and a northward component.  A block
filters the scalars together with the rotational and the divergent part of the vectors,
which holds gradient, curl and divergence.  Point by point, two vectors give their dot
and cross product, and scalars scale and turn vectors.  Neither depends on the direction
called east, which changes from point to point beside a pole.

References: Bonev et al. (2023), Spherical Fourier Neural Operators; Esteves, Slotine and
Makadia (2023), Scaling Spherical CNNs (scalars and vectors as spin 0 and 1).
"""
from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from legoesm.grids.gaussian import (
    GaussianGrid,
    sh_analysis_3d,
    sh_synthesis_3d,
    uv_from_vordiv_3d,
    vordiv_from_uv_3d,
)
from legoesm.ml.spectral_conv import SpectralConv

_SIZE_FLOOR = 1e-6      # squared length below which a point's vectors are not scaled up


class VectorPairs(NamedTuple):
    """Channels that are vectors: for each, the index and the ``scale`` and ``offset``
    that turn the channel into the component in units common to both."""
    east: tuple
    north: tuple
    east_scale: tuple
    north_scale: tuple
    east_offset: tuple
    north_offset: tuple


def _degree_scale(grid):
    """``radius / sqrt(l (l + 1))``, 1 for the mean (which a vector field does not have)."""
    return grid.radius / jnp.sqrt(jnp.maximum(grid.ls * (grid.ls + 1.0), 1.0))[:, None]


def vector_analysis(grid, east, north):
    """Rotational and divergent part of the vectors, as coefficients in their units."""
    with jax.default_matmul_precision("highest"):       # differences, and 1 / cos at the poles
        parts = vordiv_from_uv_3d(grid, east, north)
    dtype = jnp.result_type(east.dtype, jnp.complex64)
    return tuple((_degree_scale(grid) * p).astype(dtype) for p in parts)


def vector_synthesis(grid, rotational, divergent):
    """The vectors ``(east, north)`` with these parts."""
    dtype, scale = rotational.dtype, _degree_scale(grid)
    with jax.default_matmul_precision("highest"):
        parts = uv_from_vordiv_3d(grid, *((p / scale).astype(dtype)
                                          for p in (rotational, divergent)))
    return tuple((p / grid.cos_lat[:, None, None]).astype(rotational.real.dtype) for p in parts)


def _turn(weight, vectors):
    """The complex matrix ``weight`` ``(2, out, in)`` on ``(east, north)`` ``(..., in)``:
    it scales, turns and adds vectors."""
    (re, im), (east, north) = weight.astype(vectors[0].dtype), vectors
    return east @ re.T - north @ im.T, north @ re.T + east @ im.T


def _complex_weight(key, n_out, n_in):
    return jax.random.normal(key, (2, n_out, n_in), jnp.float32) / jnp.sqrt(2.0 * n_in)


class VectorBlock(eqx.Module):
    """``(scalars, vectors) -> (scalars, vectors)`` with a skip connection."""
    filter: SpectralConv
    norm: eqx.nn.LayerNorm
    vector_scale: jax.Array
    hidden: eqx.nn.Linear
    factors: jax.Array
    products: eqx.nn.Linear
    scalars_out: eqx.nn.Linear
    gates: eqx.nn.Linear
    gated: jax.Array
    vectors_out: jax.Array

    def __init__(self, grid: GaussianGrid, n_scalar: int, n_vector: int, *, key):
        k = jax.random.split(key, 8)
        width = n_scalar + 2 * n_vector
        self.filter = SpectralConv(n_sh=grid.n_sh, in_channels=width, out_channels=width,
                                   key=k[0], n_degrees=int(grid.ls.max()) + 1,
                                   complex_degrees=True)
        self.norm = eqx.nn.LayerNorm(n_scalar)
        self.vector_scale = jnp.ones(n_vector, jnp.float32)
        n_hidden, n_product, n_gate = 2 * width, width // 2, width // 2
        self.hidden = eqx.nn.Linear(n_scalar, n_hidden, key=k[1])
        self.factors = _complex_weight(k[2], 2 * n_product, n_vector)
        self.products = eqx.nn.Linear(2 * n_product, n_hidden, use_bias=False, key=k[3])
        self.scalars_out = eqx.nn.Linear(n_hidden, n_scalar, key=k[4])
        self.gates = eqx.nn.Linear(n_hidden, 2 * n_gate, key=k[5])
        self.gated = _complex_weight(k[6], n_gate, n_vector)
        self.vectors_out = _complex_weight(k[7], n_vector, n_gate)

    def __call__(self, s, z, grid):
        each = lambda layer, x: jax.vmap(jax.vmap(layer))(x)                    # noqa: E731
        n_scalar, dtype = s.shape[-1], grid.Pnm.dtype
        size = jnp.sqrt(jnp.mean(z[0] ** 2 + z[1] ** 2, -1, keepdims=True) + _SIZE_FLOOR)
        hat = jnp.concatenate(
            [sh_analysis_3d(grid, each(self.norm, s).astype(dtype)),
             *vector_analysis(grid, *((self.vector_scale * c / size).astype(dtype) for c in z))],
            axis=-1)
        hat = self.filter(hat, grid.ls, grid.ms)
        a = sh_synthesis_3d(grid, hat[:, :n_scalar]).astype(s.dtype)
        b = tuple(c.astype(s.dtype) for c in vector_synthesis(
            grid, *jnp.split(hat[:, n_scalar:], 2, axis=-1)))
        (e1, e2), (n1, n2) = (jnp.split(c, 2, axis=-1) for c in _turn(self.factors, b))
        h = jax.nn.gelu(each(self.hidden, a) + each(self.products, jnp.concatenate(
            [e1 * e2 + n1 * n2, e1 * n2 - n1 * e2], axis=-1)))
        re, im = jnp.split(each(self.gates, h), 2, axis=-1)
        east, north = _turn(self.gated, b)
        out = _turn(self.vectors_out, (re * east - im * north, re * north + im * east))
        return s + each(self.scalars_out, h), (z[0] + out[0], z[1] + out[1])


class VectorSFNO(eqx.Module):
    """``(lat, lon, in_channels) -> (lat, lon, out_channels)`` like
    :class:`~legoesm.ml.sfno.SFNO`, with ``config.embed_dim - 2 n_vector`` scalars and
    ``n_vector`` vectors inside.  ``pairs_in`` and ``pairs_out`` say which channels are
    components of vectors; the others are scalars."""
    encoder: eqx.nn.Linear
    vector_encoder: jax.Array
    blocks: list[VectorBlock]
    decoder: eqx.nn.Linear
    vector_decoder: jax.Array
    pairs_in: VectorPairs = eqx.field(static=True)
    pairs_out: VectorPairs = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    gradient_checkpoint: bool = eqx.field(static=True)

    def __init__(self, config, grid: GaussianGrid, n_vector: int, pairs_in: VectorPairs,
                 pairs_out: VectorPairs, *, key):
        n_scalar = config.embed_dim - 2 * n_vector
        if n_vector < 1 or n_scalar < 1:
            raise ValueError(f"{n_vector} vectors do not fit into {config.embed_dim} channels")
        if config.spectral_weights != "per_degree_complex" or config.dropout:
            raise ValueError("VectorSFNO has complex filters per degree and no dropout")
        k = jax.random.split(key, 5)
        self.pairs_in, self.pairs_out = pairs_in, pairs_out
        self.in_channels, self.out_channels = config.in_channels, config.out_channels
        self.gradient_checkpoint = config.gradient_checkpoint
        n_in, n_out = len(pairs_in.east), len(pairs_out.east)
        self.encoder = eqx.nn.Linear(config.in_channels - 2 * n_in, n_scalar, key=k[0])
        self.vector_encoder = _complex_weight(k[1], n_vector, n_in)
        self.blocks = [VectorBlock(grid, n_scalar, n_vector, key=q)
                       for q in jax.random.split(k[2], config.n_blocks)]
        self.decoder = eqx.nn.Linear(n_scalar, config.out_channels - 2 * n_out, key=k[3])
        self.vector_decoder = _complex_weight(k[4], n_out, n_vector)

    def __call__(self, x, grid: GaussianGrid):
        each = lambda layer, y: jax.vmap(jax.vmap(layer))(y)                    # noqa: E731
        rest = lambda pairs, n: jnp.asarray(                                   # noqa: E731
            sorted(set(range(n)) - set(pairs.east) - set(pairs.north)))
        p, q = (VectorPairs(*map(jnp.asarray, pairs)) for pairs in (self.pairs_in, self.pairs_out))
        real = lambda a: a.astype(x.dtype)                                     # noqa: E731
        s = each(self.encoder, x[..., rest(self.pairs_in, self.in_channels)])
        z = _turn(self.vector_encoder, (
            x[..., p.east] * real(p.east_scale) + real(p.east_offset),
            x[..., p.north] * real(p.north_scale) + real(p.north_offset)))
        for block in self.blocks:
            run = lambda s, z, block=block: block(s, z, grid)                  # noqa: E731
            s, z = (jax.checkpoint(run) if self.gradient_checkpoint else run)(s, z)
        east, north = _turn(self.vector_decoder, z)
        out = jnp.zeros((*x.shape[:2], self.out_channels), x.dtype)
        return out.at[..., rest(self.pairs_out, self.out_channels)].set(
            each(self.decoder, s)).at[..., q.east].set(
            (east - real(q.east_offset)) / real(q.east_scale)).at[..., q.north].set(
            (north - real(q.north_offset)) / real(q.north_scale))
