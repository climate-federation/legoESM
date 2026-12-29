"""Learned spectral convolution for SFNO.

Applies a learnable linear operator in spherical harmonic space via
complex matrix multiplication. This replaces the classical spectral
convolution of Fourier Neural Operators with one that respects the
geometry of the sphere.

The operation is:
    out[k, o] = sum_i W[k, o, i] * in[k, i]

where k indexes SH coefficients, o indexes output channels, and i
indexes input channels. W is complex-valued.

With ``n_degrees`` set, the layer instead holds one REAL weight matrix per
total wavenumber (degree) n, shared by every zonal wavenumber m:
    out[k, o] = sum_i W[n(k), o, i] * in[k, i]
This is the FourCastNet-style spherical convolution: it commutes with every
rotation of the sphere (a real weight acts alike on the stored m >= 0 and the
implied m < 0 coefficients), and its size grows with n_max, not n_max**2.
It also commutes with mirroring longitude, so a network of such layers and
pointwise maps cannot obtain a scalar's zonal derivative from that scalar.
``complex_degrees=True`` gives each degree n >= 1 a complex matrix, as the
published SFNO does.  The imaginary part acts on m > 0 (a 90 degree zonal phase
shift) and not on m = 0, whose coefficients are real; degree 0 has only m = 0
and hence no imaginary matrix.  That layer commutes with rotations about the
polar axis only.  It lifts the mirror restriction; the m-proportional gain of an
exact derivative still takes several layers.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import equinox as eqx


class SpectralConv(eqx.Module):
    """Learned spectral convolution in spherical harmonic space.

    Stores complex weights of shape (n_sh, out_channels, in_channels)
    split into real and imaginary parts for compatibility with JAX
    pytree operations.

    Parameters
    ----------
    n_sh : int
        Number of spherical harmonic coefficients.
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    key : jax.random.PRNGKey
        Random key for initialization.
    n_degrees : int or None
        None (default): one complex weight matrix per coefficient.  An int
        (n_max + 1): one real weight matrix per degree, shape
        (n_degrees, out_channels, in_channels), scale 1/sqrt(in_channels);
        ``weight_imag`` is then None and the call needs ``ls`` and ``ms``.
    complex_degrees : bool
        With ``n_degrees``: a complex weight matrix per degree >= 1, both parts
        at scale 1/sqrt(2 in_channels); ``weight_imag`` has n_degrees - 1.
    """
    weight_real: jnp.ndarray  # (n_sh | n_degrees, out_channels, in_channels)
    weight_imag: jnp.ndarray | None  # (n_sh | n_degrees - 1, ...); None: real weights
    n_sh: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    n_degrees: int | None = eqx.field(static=True, default=None)

    def __init__(
        self,
        n_sh: int,
        in_channels: int,
        out_channels: int,
        *,
        key: jax.Array,
        n_degrees: int | None = None,
        complex_degrees: bool = False,
    ):
        if complex_degrees and n_degrees is None:
            raise ValueError("complex_degrees needs n_degrees")
        self.n_sh = n_sh
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_degrees = n_degrees

        # Xavier-like initialization scaled by spectral dimension
        scale = 1.0 / math.sqrt(n_sh * in_channels)
        key_r, key_i = jax.random.split(key)

        # The SHT spectral path is x64/complex128 (W = weight_real + 1j*weight_imag
        # forms a complex128 operator only when its parts are float64).  Pin the
        # weight dtype to float64 so it does not silently fall back to the
        # jax.random.normal default (float32 -> complex64), which violates the
        # spectral=x64 rule and degrades transform accuracy.  Fail LOUDLY if x64
        # is disabled rather than letting JAX downcast the request to float32.
        if not jax.config.read("jax_enable_x64"):
            raise RuntimeError(
                "SpectralConv requires JAX x64 (jax_enable_x64=True); the SHT "
                "spectral weights must be float64/complex128. Enable x64 before "
                "building the SFNO spectral path."
            )
        if n_degrees is not None:
            # One weight acts on a whole degree, and the degree projections of
            # a field are orthogonal, so 1/sqrt(in) keeps the field's variance.
            shape = (n_degrees, out_channels, in_channels)
            norm = math.sqrt((2 if complex_degrees else 1) * in_channels)
            self.weight_real = jax.random.normal(key_r, shape, dtype=jnp.float64) / norm
            self.weight_imag = (jax.random.normal(
                key_i, (n_degrees - 1, *shape[1:]), dtype=jnp.float64) / norm
                                if complex_degrees else None)
            return
        self.weight_real = scale * jax.random.normal(
            key_r, (n_sh, out_channels, in_channels), dtype=jnp.float64
        )
        self.weight_imag = scale * jax.random.normal(
            key_i, (n_sh, out_channels, in_channels), dtype=jnp.float64
        )

    def __call__(self, coeffs: jnp.ndarray, ls=None, ms=None) -> jnp.ndarray:
        """Apply spectral convolution.

        Parameters
        ----------
        coeffs : complex array, shape (n_sh, in_channels)
            Input spectral coefficients.
        ls, ms : int arrays, shape (n_sh,)
            Degree and order of each coefficient (``grid.ls``, ``grid.ms``);
            required by the per-degree form, unused otherwise.

        Returns
        -------
        complex array, shape (n_sh, out_channels)
            Output spectral coefficients.
        """
        if self.n_degrees is not None:
            if ls is None or ms is None:
                raise ValueError("per-degree SpectralConv needs ls and ms")
            # Through the dense (degree, order) layout, so the weights are
            # never gathered to (n_sh, out, in).  Real and imaginary part apart: a real
            # matrix times complex numbers would be made complex, twice the products,
            # and a GPU moves 128-bit numbers one index at a time (T383: 0.8 s).
            dtype = coeffs.real.dtype
            dense = jnp.zeros(
                (2, self.n_degrees, self.n_degrees, self.in_channels), dtype
            ).at[:, ls, ms].set(jnp.stack([coeffs.real, coeffs.imag]), unique_indices=True)
            apply = lambda w, c: jnp.einsum(  # noqa: E731
                "loi,plmi->plmo", w.astype(dtype), c)
            out = apply(self.weight_real, dense)
            if self.weight_imag is not None:
                real, imag = apply(self.weight_imag, dense[:, 1:, 1:])
                out = out.at[:, 1:, 1:].add(jnp.stack([-imag, real]))
            return jax.lax.complex(*out[:, ls, ms])
        # (cast: a no-op for complex128 input, single precision for complex64)
        W = (self.weight_real + 1j * self.weight_imag).astype(coeffs.dtype)
        # Einstein summation: for each SH coefficient k,
        # out[k, o] = sum_i W[k, o, i] * coeffs[k, i]
        return jnp.einsum("koi,ki->ko", W, coeffs)
