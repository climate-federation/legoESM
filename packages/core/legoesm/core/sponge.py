"""Shared top-sponge (absorbing-layer) profiles for every dycore.

One home for the vertical coefficient profiles of the model-top sponges, so a
dycore picks a sponge by name instead of re-deriving the taper
(docs/dycore_shared_numerics_audit.md, "sponge"). Grid-agnostic: every function
takes a 1-D level coordinate and returns a per-level profile that the caller
broadcasts onto its own field layout.

Two families, kept as separate functions because their reference schemes
differ (they are NOT averaged into one):

* **Rayleigh sponge** -- a damping RATE that ramps from 0 at the sponge base to
  its maximum at the lid. The ramp coordinate is either height
  (:func:`sponge_fraction_height`: the nonhydrostatic cores, SAM) or sigma
  (:func:`sponge_fraction_sigma`: the hydrostatic spectral core and the driver's
  lat-lon / MPAS sponges). The taper over that fraction is :func:`sponge_taper`:
  ``"sin2"`` (``sin^2(pi/2 frac)``) or ``"sam_rational"`` (SAM ``damping.f90``
  ``zzz/(1+zzz)``, ``zzz = 100 frac^2``).
* **Del-2 top sponge** -- extra horizontal del-2 viscosity on the top
  ``n_layers`` levels, geometric in the level index. MPAS applies it as a
  MULTIPLIER on its background ``nu_del2`` (:func:`del2_sponge_multiplier`);
  FV3 adds an ADDITIVE dimensionless coefficient to ``d2_bg``
  (:func:`del2_sponge_additive`). Same shape, two conventions, both kept.

Every expression below is the one its consumers used before consolidation,
term for term, so each migrated dycore is bit-identical.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from legoesm import constants

#: Taper names accepted by :func:`sponge_taper` / :func:`sponge_profile`.
SPONGE_SHAPES = ("sin2", "sam_rational")

# SAM damping.f90 rational-taper gain: zzz = 100 * frac**2.
_SAM_RATIONAL_GAIN = 100.0


def validate_sponge_shape(shape: str) -> None:
    """Raise ``ValueError`` on an unknown taper name (static config check)."""
    if shape not in SPONGE_SHAPES:
        raise ValueError(
            f"Unknown sponge profile shape: {shape!r}. Expected "
            f"'sin2' or 'sam_rational'."
        )


def sponge_fraction_height(z, H, sponge_width):
    """Fraction into a height sponge: 0 below ``H - sponge_width``, 1 at ``H``."""
    z_sponge_bottom = H - sponge_width
    return jnp.clip((z - z_sponge_bottom) / sponge_width, 0.0, 1.0)


def sponge_fraction_sigma(sigma, sigma_top):
    """Fraction into a sigma sponge: 0 at and below ``sigma_top``, 1 at sigma=0."""
    return jnp.clip((sigma_top - sigma) / sigma_top, 0.0, 1.0)


def sponge_taper(frac, shape: str = "sin2"):
    """Unit taper over ``frac`` in [0, 1]: ``"sin2"`` -> ``sin^2(pi/2 frac)``
    (gentle ramp, full strength at the lid); ``"sam_rational"`` -> SAM
    ``zzz/(1+zzz)`` with ``zzz = 100 frac^2`` (fast ramp after the base,
    ``100/101`` at the lid)."""
    if shape == "sin2":
        return jnp.sin(0.5 * jnp.pi * frac) ** 2
    if shape == "sam_rational":
        zzz = _SAM_RATIONAL_GAIN * frac ** 2
        return zzz / (1.0 + zzz)
    validate_sponge_shape(shape)


def sponge_rate(frac, coeff, shape: str = "sin2"):
    """Rayleigh rate ``coeff * taper(frac)`` [units of ``coeff``].

    The ``sam_rational`` branch is evaluated as ``coeff * zzz / (1 + zzz)``
    (left to right), the exact SAM / legacy expression, so it is NOT
    ``coeff * sponge_taper(frac)`` bit for bit."""
    if shape == "sam_rational":
        zzz = _SAM_RATIONAL_GAIN * frac ** 2
        return coeff * zzz / (1.0 + zzz)
    if shape == "sin2":
        return coeff * jnp.sin(0.5 * jnp.pi * frac) ** 2
    validate_sponge_shape(shape)


def sponge_profile(z_full, H: float, sponge_width: float, sponge_coeff: float,
                   shape: str = "sin2"):
    """Height Rayleigh-sponge rate profile (the nonhydrostatic cores' sponge).

    Rises from 0 at ``H - sponge_width`` to ``sponge_coeff`` (``sin2``) or
    ``sponge_coeff * 100/101`` (``sam_rational``, SAM ``damping.f90``: the
    fraction ``(z - (H - W))/W`` equals SAM's ``(nu - nub)/(1 - nub)``) at
    ``H``. Same shape as ``z_full``; applied by callers as ``-rate * field``.
    """
    return sponge_rate(sponge_fraction_height(z_full, H, sponge_width),
                       sponge_coeff, shape)


def w_sponge_rate(z_half, H: float, sponge_width: float, sponge_coeff: float,
                  shape: str = "sin2"):
    """:func:`sponge_profile` at the half levels for :func:`w_sponge_step`; 0 at
    the ground, where ``w`` is a boundary condition (a deep sponge reaches it)."""
    return jnp.where(z_half > 0.0, sponge_profile(
        z_half, H, sponge_width, sponge_coeff, shape), 0.0)


def w_sponge_step(w, theta, T, rate_half, dt, loading=1.0):
    """One step of a sponge on the vertical wind that keeps the total energy:
    ``(decay, dtheta)`` of ``w <- decay * w``, ``theta <- theta + dtheta``.

    ``decay = exp(-rate_half dt)`` never amplifies, at any ``dt``; it has the
    dtype of ``w``, and the heat is that of the wind ``decay * w`` as rounded:
    a decay that rounds to one heats nothing.  Half of the
    kinetic energy ``w^2/2`` of a half level belongs to each adjacent layer;
    what a layer loses heats it at fixed density, where
    ``T ~ theta^(c_p/c_v)``, so ``c_v T`` rises by exactly that amount.
    ``w``, ``rate_half``: (..., nlev+1); ``theta`` and ``T = theta exner``:
    (..., nlev); ``loading``: total over dry mass where the core's density is
    the dry one.
    """
    decay = jnp.exp(-rate_half * dt).astype(w.dtype)
    damped = decay * w
    lost = 0.5 * (w - damped) * (w + damped)
    heat = 0.5 * loading * (lost[..., :-1] + lost[..., 1:])
    return decay, theta * jnp.expm1(
        constants.c_vd / constants.c_pd * jnp.log1p(heat / (constants.c_vd * T)))


def sigma_sponge_taper(sigma_full, sigma_top, shape: str = "sin2"):
    """Unit sigma-sponge taper: 0 for ``sigma >= sigma_top``, rising to the
    lid value of :func:`sponge_taper` at sigma = 0 (1 for ``sin2``, 100/101
    for ``sam_rational``). Callers scale it (``/ tau`` or ``* k_max``) themselves so their
    expression order -- and bits -- are unchanged."""
    return sponge_taper(sponge_fraction_sigma(sigma_full, sigma_top), shape)


def del2_sponge_multiplier(nlev: int, n_layers: int, factor):
    """MPAS / CAM-style top del-2 sponge, as a MULTIPLIER on ``nu_del2``:
    ``factor**((n_layers - k)/n_layers)`` for level ``k < n_layers`` (``k = 0``
    is the top, which gets the full factor), 1.0 below; all ones when
    ``n_layers <= 0`` (byte-identical off state). ``n_layers`` is static;
    ``factor`` may be traced."""
    if n_layers <= 0:
        return jnp.ones(nlev)
    fac = jnp.asarray(factor)
    k = jnp.arange(nlev)
    exponent = jnp.maximum(n_layers - k, 0) / n_layers     # exactly 0 below the sponge
    return fac ** exponent


def del2_sponge_additive(km: int, layers: int, factor: float,
                         d2_top: float) -> tuple:
    """FV3-duo top del-2 sponge, as an ADDITIVE dimensionless coefficient on
    ``d2_bg``: a tuple of ``km`` Python floats ``d2_top * factor**(-k/layers)``
    for ``k < layers`` and exactly ``0.0`` below -- the shape of
    :func:`del2_sponge_multiplier` (``factor`` at the top, ``factor**(1/2)`` on
    the second of two layers) expressed relative to the top-layer value.
    Static Python numbers so the FV3 deck stays jit-static."""
    if layers != int(layers) or not (0 <= int(layers) <= km):
        raise ValueError(
            f"sponge_del2_top_layers must be an integer in 0..km={km}, got {layers!r}")
    layers = int(layers)
    if not (math.isfinite(factor) and factor >= 1.0):
        raise ValueError(f"sponge_del2_top_factor must be finite and >= 1, got {factor}")
    if not (math.isfinite(d2_top) and d2_top >= 0.0):
        raise ValueError(f"sponge_d2_top must be finite and >= 0, got {d2_top}")
    return tuple(float(d2_top) * float(factor) ** (-k / layers) if k < layers
                 else 0.0 for k in range(km))
