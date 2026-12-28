"""Post-hoc conservation correctors for SFNO predictions.

Neural operators do not enforce conservation laws by construction.
These correctors adjust SFNO predictions to preserve:

Atmosphere:
- Global dry air mass (via uniform surface pressure correction)
- Global moisture budget (via proportional humidity correction)
- Non-negative humidity (smooth C1 clipping; width 0 = hard clip)
- Air, vapour, energy and angular momentum of FV3's native levels, together

Ocean:
- Global ocean volume (via uniform eta correction)
- Global heat content (via uniform T correction)
- Global salt content (via uniform S correction)

References
----------
- Watt-Meyer et al. (2023). ACE: A fast, skillful learned global
  atmospheric model for climate prediction. arXiv:2310.02074.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from legoesm.core.fv3_dynamics import fv3_nh_column_energy
from legoesm.grids.fv3_native_gridstruct import (
    FV3_CP_AIR,
    FV3_GRAV,
    FV3_OMEGA,
    FV3_RADIUS_M,
    FV3_RDGAS,
)
from legoesm.grids.gaussian import GaussianGrid

_TINY = float(jnp.finfo(jnp.float32).tiny)  # Smallest normal float32 (~1.18e-38)
_FV3_CV = FV3_CP_AIR - FV3_RDGAS


def correct_dry_air_mass(
    p_s_new: jnp.ndarray,
    p_s_old: jnp.ndarray,
    grid: GaussianGrid,
) -> jnp.ndarray:
    """Correct surface pressure to conserve global dry air mass.

    Applies a spatially uniform additive correction so that the
    global mean surface pressure is preserved.

    Parameters
    ----------
    p_s_new : array, shape (n_lat, n_lon)
        Predicted surface pressure.
    p_s_old : array, shape (n_lat, n_lon)
        Original surface pressure (before SFNO step).
    grid : GaussianGrid
        Grid with Gaussian quadrature weights for area averaging.

    Returns
    -------
    array, shape (n_lat, n_lon)
        Corrected surface pressure.
    """
    # Area weights: w(lat) for Gaussian quadrature, uniform in longitude
    w = grid.weights[:, None]  # (n_lat, 1)
    # Total spherical area weight: latitude weights summed, replicated over
    # all n_lon longitudes.
    w_total = jnp.sum(w) * grid.n_lon

    # Area-weighted global-mean surface-pressure difference.  Summing
    # ``(p_s_new - p_s_old) * w`` over (lat, lon) already accumulates all
    # n_lon longitudes, so divide by the full ``w_total`` directly.  (The
    # previous form multiplied the numerator by an extra ``grid.n_lon``,
    # which double-counted longitude and made ``dp`` n_lon-times too large —
    # the correction then only no-op'd near zero imbalance.)
    dp = jnp.sum((p_s_new - p_s_old) * w) / w_total

    return p_s_new - dp


def correct_moisture(
    q_new: jnp.ndarray,
    q_old: jnp.ndarray,
    p_s: jnp.ndarray,
    dsigma: jnp.ndarray,
    grid: GaussianGrid,
) -> jnp.ndarray:
    """Correct humidity to conserve global moisture budget.

    Applies a proportional scaling so that the column-integrated
    moisture (weighted by surface pressure and layer thickness)
    is preserved globally.

    Parameters
    ----------
    q_new : array, shape (n_lat, n_lon, nlev)
        Predicted specific humidity.
    q_old : array, shape (n_lat, n_lon, nlev)
        Original specific humidity.
    p_s : array, shape (n_lat, n_lon)
        Surface pressure [Pa].
    dsigma : array, shape (nlev,)
        Sigma layer thicknesses.
    grid : GaussianGrid
        Grid for area weighting.

    Returns
    -------
    array, shape (n_lat, n_lon, nlev)
        Corrected humidity.
    """
    w = grid.weights[:, None]  # (n_lat, 1)

    # Column-integrated moisture: integral(q * dp) = p_s * sum(q * dsigma).
    # Both ``col_old`` and ``col_new`` reduce ``q * dsigma`` over the
    # level axis with the same weight; stack and reduce once.  Then the
    # subsequent area-weighted reduction collapses to one ``sum`` call.
    _col_pair = jnp.sum(
        jnp.stack([q_old, q_new], axis=-1) * dsigma[None, None, :, None],
        axis=-2,
    ) * p_s[..., None]
    _global_pair = jnp.sum(_col_pair * w[..., None], axis=(0, 1))
    global_old = _global_pair[..., 0]
    global_new = _global_pair[..., 1]

    # Proportional correction factor
    ratio = global_old / jnp.maximum(global_new, _TINY)

    return q_new * ratio


def clip_humidity(q: jnp.ndarray, *, width_kg_kg: float) -> jnp.ndarray:
    """Non-negative specific humidity: a C1 smooth clip, ONE function for both
    sfno_full pipelines (AIMIP and WeatherBench; user 2026-11-09).

    ``width_kg_kg == 0`` is exactly the hard clip ``jnp.maximum(q, 0)``.
    ``width_kg_kg > 0`` is :func:`legoesm.core.smooth.positive_part_c1` with
    sharpness ``1 / width_kg_kg``: exactly 0 for ``q <= 0``, exactly ``q`` for
    ``q >= width_kg_kg``, and a cubic ramp ``q**2 (2 - q/w) / w`` in between
    whose value and slope match at both ends.

    KNOWN DIFFERENCE (repo RULE 5: differentiability is not traded for the
    hard clip): the hard clip (ACE2 corrector step 1) sets negative q to zero
    and leaves everything else unchanged, and its derivative is a 0/1 step.
    Inside the band ``0 < q < w`` the smooth clip returns slightly LESS than
    ``max(q, 0)``. The shortfall is at most ``4 w / 27`` (at ``q = w/3``), so
    at the default ``w = 1e-7 kg/kg`` it is at most 1.48e-8 kg/kg; the
    per-case values are pinned in tests/unit/test_clip_humidity_smooth.py.
    Invariant broken: the output is not ``max(q, 0)`` inside the band. It is
    never negative and never above ``max(q, 0)``: relative to the hard clip it
    removes slightly more water inside the band, never less. (Like the hard
    clip, it ADDS water wherever ``q < 0``, by setting it to zero.)
    ``width_kg_kg = 0`` recovers the hard clip exactly.

    Parameters
    ----------
    q : array
        Specific humidity [kg/kg] (any shape).
    width_kg_kg : float
        Width of the smoothing band [kg/kg]; static Python float >= 0.

    Returns
    -------
    array
        Clipped humidity, ``>= 0``.
    """
    from legoesm.core.smooth import positive_part_c1

    if not width_kg_kg >= 0.0:
        raise ValueError(f"width_kg_kg must be >= 0, got {width_kg_kg!r}")
    if width_kg_kg == 0.0:
        return jnp.maximum(q, 0.0)
    return positive_part_c1(q, 1.0 / width_kg_kg)


# ============================================================================
# Native-level emulator of the FV3 non-hydrostatic dycore
# ============================================================================

def _fp64(*arrays):
    if not jax.config.jax_enable_x64:
        raise RuntimeError("closing the native budgets to round-off needs jax_enable_x64")
    return tuple(jnp.asarray(a, dtype=jnp.float64) for a in arrays)


def native_totals(state, phis, ak, bk, area, lat):
    """Global air mass [kg], vapour mass [kg], closed energy [J] and axial angular
    momentum [kg m2/s], and the torque of the mountains [N m] on the air (fp64).

    ``state``: ``ps`` (lat, lon) [Pa]; ``u v t delz w q`` (lat, lon, level),
    level 0 at the top, ``delz`` [m] negative (FV3), ``t`` [K], ``q`` per moist
    mass.  Layer mass is the hybrid coordinate's, ``d(ak) + d(bk) ps``: FV3
    remaps to it at the end of every step.  Energy is FV3's non-hydrostatic
    column energy with cell-centred winds plus the lid's work ``ptop * z_top``,
    the total the dycore conserves.  ``phis`` [m2/s2], ``area`` [m2], ``lat``
    [rad] of the rows, whose cells are evenly spaced around the circle.

    Angular momentum is FV3's (``compute_aam``): the eastward wind's and that of
    the air turning with the Earth.  The torque is ``-ps dz/dlon`` over the
    sphere, positive when it speeds the air up eastward: without friction
    nothing else changes the angular momentum.
    """
    phis, ak, bk, area, lat = _fp64(phis, ak, bk, area, lat)
    s = dict(zip(state, _fp64(*state.values())))
    delp = jnp.diff(ak) + jnp.diff(bk) * s["ps"][..., None]
    kinetic = 0.5 * (s["u"] ** 2 + s["v"] ** 2)
    column = fv3_nh_column_energy(
        s["t"], delp, s["delz"], s["w"], phis,
        lambda e: jnp.sum(delp * (e + kinetic), axis=-1), cv=_FV3_CV, grav=FV3_GRAV)
    column = column + ak[0] * (phis - FV3_GRAV * jnp.sum(s["delz"], axis=-1))
    total = lambda c: jnp.sum(c * area) / FV3_GRAV  # noqa: E731
    arm = _arm(lat)
    waves = jnp.fft.rfft(phis, axis=1)
    slope = jnp.fft.irfft(1j * jnp.arange(waves.shape[1]) * waves, n=phis.shape[1], axis=1)
    return {"air": total(jnp.sum(delp, axis=-1)),
            "vapour": total(jnp.sum(delp * s["q"], axis=-1)), "energy": total(column),
            "momentum": total(arm * jnp.sum(delp * (s["u"] + FV3_OMEGA * arm[..., None]), axis=-1)),
            "torque": -total(s["ps"] * slope)}


def _arm(lat):
    """Distance [m] of the rows from the Earth's axis."""
    return FV3_RADIUS_M * jnp.cos(lat)[:, None]


def conserve_native_totals(state, target, phis, ak, bk, area, lat, *, q_width, seconds):
    """``state`` (fp64), ``seconds`` after a start with the ``target`` totals of
    :func:`native_totals`, with exactly those totals; the angular momentum has
    changed by what the mountains' torque, averaged over both ends, gives in that time.

    In order: a uniform surface-pressure increment sets the air mass; ``q``
    is made positive by ``softplus(q / q_width)`` and one factor
    on it sets the vapour (so dry air follows, and what the positivity adds is
    taken back from all of ``q``); a solid-body rotation, as in FV3's
    ``consv_am``, sets the angular momentum; a uniform temperature increment sets
    the energy.  Later corrections leave the earlier totals alone; ``delz``, ``v``
    and ``w`` are not changed.  There is no torque by surface friction: the
    core has none.  Chained steps must carry this fp64 state: casting
    it to fp32 breaks the closure (cast only what the network reads).
    """
    phis, ak, bk, area, lat = _fp64(phis, ak, bk, area, lat)
    s = dict(zip(state, _fp64(*state.values())))
    totals = lambda: native_totals(s, phis, ak, bk, area, lat)  # noqa: E731
    s["ps"] = s["ps"] + (target["air"] - totals()["air"]) * FV3_GRAV / jnp.sum(area)
    # through the logarithm: where every q is far below -q_width the softplus
    # itself underflows, its ratios do not (log softplus(x) -> x)
    x = s["q"] / q_width
    log_q = jnp.where(x > -30.0, jnp.log(jax.nn.softplus(jnp.maximum(x, -30.0))), x)
    s["q"] = jnp.exp(log_q - jax.lax.stop_gradient(jnp.max(log_q)))
    now = totals()
    s["q"] = s["q"] * (target["vapour"] / now["vapour"])
    missing = target["momentum"] + seconds * (target["torque"] + now["torque"]) / 2.0 - now["momentum"]
    column = (ak[-1] - ak[0] + (bk[-1] - bk[0]) * s["ps"]) * area / FV3_GRAV
    arm = _arm(lat)
    s["u"] = s["u"] + (missing / jnp.sum(column * arm ** 2) * arm)[..., None]
    now = totals()
    s["t"] = s["t"] + (target["energy"] - now["energy"]) / (_FV3_CV * now["air"])
    return s


# ============================================================================
# Ocean conservation correctors
# ============================================================================

def correct_ocean_volume(
    eta_new: jnp.ndarray,
    eta_old: jnp.ndarray,
    grid: GaussianGrid,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """Correct sea surface height to conserve global ocean volume.

    Applies a spatially uniform additive correction to eta so that
    the global integral of eta (over ocean cells) is preserved.

    Parameters
    ----------
    eta_new : array, shape (n_lat, n_lon)
        Predicted sea surface height [m].
    eta_old : array, shape (n_lat, n_lon)
        Original sea surface height [m].
    grid : GaussianGrid
        Grid with Gaussian quadrature weights.
    mask : array, shape (n_lat, n_lon)
        Ocean mask (1=ocean, 0=land).

    Returns
    -------
    array, shape (n_lat, n_lon)
        Corrected eta.
    """
    weighted_area = mask * grid.grid_area  # canonical Gaussian cell area

    ocean_area = jnp.sum(weighted_area)
    vol_old = jnp.sum(eta_old * weighted_area)
    vol_new = jnp.sum(eta_new * weighted_area)

    correction = (vol_old - vol_new) / jnp.maximum(ocean_area, 1.0)
    return eta_new + correction * mask


def correct_ocean_tracer(
    x_new: jnp.ndarray,
    x_old: jnp.ndarray,
    h_k_new: jnp.ndarray,
    h_k_old: jnp.ndarray,
    grid: GaussianGrid,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """Correct an ocean tracer to conserve its global volume integral.

    Applies a spatially uniform additive correction to the tracer (T for
    heat, S for salt) so that its volume integral is preserved.

    Parameters
    ----------
    x_new : array, shape (n_lat, n_lon, nlev)
        Predicted tracer (T [degC] or S [PSU]).
    x_old : array, shape (n_lat, n_lon, nlev)
        Original tracer, same units as x_new.
    h_k_new : array, shape (n_lat, n_lon, nlev)
        New layer thicknesses [m].
    h_k_old : array, shape (n_lat, n_lon, nlev)
        Old layer thicknesses [m].
    grid : GaussianGrid
        Grid for area weighting.
    mask : array, shape (n_lat, n_lon)
        Ocean mask (1=ocean, 0=land).

    Returns
    -------
    array, shape (n_lat, n_lon, nlev)
        Corrected tracer.
    """
    weighted_area = mask * grid.grid_area  # canonical Gaussian cell area
    mask_3d = mask[..., None]

    # Volume-integrated tracer — fuse the 3 column reductions into one
    # stack and the 3 area reductions into one ``axis=(0, 1)`` collapse.
    _inner = jnp.sum(
        jnp.stack([x_old * h_k_old, x_new * h_k_new, h_k_new], axis=-1),
        axis=-2,
    )
    _global = jnp.sum(_inner * weighted_area[..., None], axis=(0, 1))
    total_old = _global[..., 0]
    total_new = _global[..., 1]
    ocean_volume = _global[..., 2]

    correction = (total_old - total_new) / jnp.maximum(ocean_volume, 1.0)
    return x_new + correction * mask_3d
