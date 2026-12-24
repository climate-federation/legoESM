"""ICON 2026.10 Kinne aerosol optics: monthly climatology to layer optics per band.

ORACLE.  ICON release-2026.10 (7de853356c), ``src/atm_phy_bcs/mo_bc_aeropt_kinne.f90``,
``set_bc_aeropt_kinne`` (:372-677), compiled with gfortran 10.2 and banked in
``.physics-validator/icon_oracle/kinne_aerosol_optics`` (``RULES.md`` there holds the
translation rules K1-K14 with their audit records, the votes and the UNCOVERED list).

S. Kinne's climatology gives, per column and month, the column optical depth, the
single-scattering albedo and the asymmetry factor of a coarse and a fine mode in every
shortwave band, the coarse mode in every longwave band, and one extinction profile per
mode on 40 levels of constant spacing ``dz_clim``.  The kernel

1. flips the model column, so that index 0 is the lowest level (:453-459);
2. blends the two months around the date, ``w1*X(m1) + w2*X(m2)``;
3. reads each mode's profile at the climatology level nearest to the layer height,
   ``kindex = MAX(INT(z*rdz_clim + 0.5), 1)`` with ``rdz_clim = 1/dz_clim``, and takes 0
   above level 40 (:476-497);
4. turns ``profile * dz`` into a weight by dividing by its column sum, taken from the
   ground upward; a sum <= 0 is replaced by 1 (:504-556);
5. distributes the column values with that weight ``q`` (coarse ``c``, fine ``f``):

     LW  tau = q_c (1 - ssa_c) aod_c                              (absorption, :559-596)
     SW  tau = aod_c q_c + aod_f q_f                              (:600-668)
         piz = (aod_c q_c ssa_c + aod_f q_f ssa_f) / tau          (1 where tau == 0)
         cg  = (aod_c q_c ssa_c g_c + aod_f q_f ssa_f g_f) / piz / tau   (0 where tau == 0)

HARD LIMIT.  ``IconKinneConfig(**ICON_KINNE_HARD_LIMIT)`` (all widths 0) is ICON's
arithmetic in ICON's evaluation order: in float64 it is bitwise equal to the compiled
routine on every banked kernel case under the fixed XLA flags (``port/compare_port.py``;
other precisions follow the inputs and are not compared).  Under XLA's ordinary flags the
last digits differ, by at most 1e-15 relative over the bank and 2.1e-13 in its one column with
a negative profile.  Like ICON, it divides by the
blended single-scattering albedo without a guard (:663-665): for non-negative tables the
asymmetry factor is NaN where that albedo is 0 and tau is not.

KNOWN DIFFERENCES of the default (CLAUDE.md RULE 5, votes 8 E3-E9).  ICON's switches on
traced state are smooth; outside the ramps the arithmetic is ICON's.  Sizes are the largest
differences from compiled ICON over the bank with that width alone at its default (per case
and column in tests/atmosphere/icon_kinne_smooth_gaps.json); width 0 recovers ICON.

* Climatology level (``level_width``).  ICON takes the level nearest to the layer height
  and 0 above level 40: a jump at every level edge.  Here the two neighbouring levels
  (level 41 = 0) are blended over ``level_width`` of a level, centred on the edge.  Largest
  gap 0.024 in layer optical depth, 0.021 in tau * piz, for a layer exactly on an edge;
  0.21 in piz and 0.82 in cg at the table top, where ICON's layer is already empty.
* Profile integral (``overlap_rel_width``).  ICON divides by the integral over the model
  column unless it is <= 0: the weights jump from a sum of 1 to 0 when a column loses its
  last aerosol layer.  Here the weights fade in over the first ``overlap_rel_width`` of the
  profile's integral over its own 40 levels (vote 9 F1).  Broken invariant: in that ramp the
  layer optical depths sum to less than the column optical depth (to half of it when the
  column sees 0.5 % of its profile), where ICON always distributes all of it.  Largest gap
  0.20 in layer optical depth, 0.18 in tau * piz, in a column whose surface lies at 20150 m.  For a
  NEGATIVE integral (no such climatology; one bank column) the mode gives no aerosol, where
  ICON gives un-normalised negative optical depths and piz off by up to 45.  Kept from
  ICON: the weights do not depend on the amplitude of the profile table, so a table scaled
  to exactly 0 is still a jump (vote 9 F2).  Limit in float32: the sum of a profile over its
  40 levels must stay below 3.4e38 / (``overlap_rel_width * dz_clim``), 6.8e37 at the default
  and 500 m; above it the ramp's scale is infinite and the weights are 0 or NaN (vote 18 S1).
* Zero optical depth (``tau_width``).  ICON sets piz = 1, cg = 0 where tau == 0 and uses
  the ratios elsewhere.  Here piz moves from 1 to its ratio over 0 < |tau| < ``tau_width``,
  and cg from 0 to its ratio over the same width of the scattering optical depth
  |tau * piz|.  Largest gap 0.21 in piz and 0.82 in cg, but 5.4e-8 in tau * piz and 2e-7
  in tau * piz * cg, which radiation uses.  cg is 0, not NaN, where ICON divides by a zero
  albedo.  Where optical depths of opposite sign cancel (no such climatology) ICON's cg jumps
  to 0 at tau == 0 and the default's keeps its ratio.

A NaN height gives NaN (hard limit: level 1, as gfortran's INT gives on x86-64).

NOT PORTED: the file reader and its month bookkeeping, and
``calculate_time_interpolation_weights`` (``mo_bcs_time_interpolation.f90``, called
at :434), whose two month positions and two weights are arguments here.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.core.smooth import (
    smoothstep_quintic,
    stable_div,
    step_rel,
    validate_smoothing_width,
)

__physics_contract__ = {
    "summary": (
        "ICON set_bc_aeropt_kinne: Kinne monthly aerosol climatology (column optical "
        "depth, single-scattering albedo, asymmetry factor, 40-level extinction "
        "profile) to layer optics per shortwave and longwave band."
    ),
    "inputs": {
        "zf": "m (height of the layer mid-point above sea level; index 0 = model top)",
        "dz": "m (layer thickness; index 0 = model top)",
        "tables": "IconKinneTables: optical depth, albedo, asymmetry [1]; profiles [any unit]",
        "dz_clim": "m (spacing of the 40 climatology levels)",
        "month1, month2": "1 (positions on the tables' month axis, 0-based)",
        "weight1, weight2": "1 (month weights)",
    },
    "outputs": {
        "tau_sw_vr": "1 (layer optical depth per SW band; index 0 = LOWEST level)",
        "piz_sw_vr": "1 (single-scattering albedo)",
        "cg_sw_vr": "1 (asymmetry factor)",
        "tau_lw_vr": "1 (layer absorption optical depth per LW band)",
    },
    "sign_convention": (
        "Optical depths are non-negative for non-negative tables (LW: albedo <= 1). Inputs run from the "
        "model top downward, results from the lowest level upward, as in ICON."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON 7de853356c src/atm_phy_bcs/mo_bc_aeropt_kinne.f90:372-677 (header: 'Read "
        "and apply monthly aerosol optical properties of S. Kinne'; the source cites no paper)."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_kinne_aerosol_oracle.py: hard limit bitwise equal to the "
        "compiled ICON routine on the 9 banked kernel cases (fp64, fixed XLA flags); a layer "
        "above the 40 climatology levels has tau = 0, piz = 1, cg = 0. "
        "test_icon_kinne_aerosol_smooth.py: stored gaps and gradients of the default."
    ),
}

__param_spec__ = {
    "IconKinneConfig": {
        "scheme_key": "atm.rad.IconKinneConfig",
        "excluded": {
            "level_width": "numerics: RULE 5 smoothing width [climatology levels] (vote 8 E4), 0 = ICON",
            "overlap_rel_width": "numerics: RULE 5 smoothing width (vote 8 E7), 0 = ICON",
            "tau_width": "numerics: RULE 5 smoothing width [optical depth] (vote 8 E8), 0 = ICON",
        },
        "params": {},
    },
}

# --- climatology grid (mo_bc_aeropt_kinne.f90:58) ---
_LEV_CLIM = 40  # levels of the extinction profiles (ICON PARAMETER lev_clim)


class IconKinneConfig(NamedTuple):
    """RULE 5 widths (vote 8 E3-E10); 0 = ICON's hard form, :data:`ICON_KINNE_HARD_LIMIT`."""

    level_width: float = 0.01        # blend of two climatology levels at their edge [levels], <= 1
    overlap_rel_width: float = 0.01  # profile integral <= 0 test [share of the 40-level integral], <= 1
    tau_width: float = 1.0e-6        # tau == 0 tests [optical depth]


ICON_KINNE_HARD_LIMIT = dict.fromkeys(IconKinneConfig._fields, 0.0)


class IconKinneTables(NamedTuple):
    """ICON's ``ext_aeropt_kinne(jg)%*`` for the columns of one call (no block axis):
    ``(ncol, band, month)``, the two profiles ``(ncol, 40, month)`` with level 0 lowest.
    ICON's ``asy_c_f`` is left out: the kernel never reads it."""

    aod_c_s: jax.Array  # coarse mode, SW bands: column optical depth [1]
    ssa_c_s: jax.Array  # single-scattering albedo [1]
    asy_c_s: jax.Array  # asymmetry factor [1]
    aod_f_s: jax.Array  # fine mode, SW bands
    ssa_f_s: jax.Array
    asy_f_s: jax.Array
    aod_c_f: jax.Array  # coarse mode, LW bands: column optical depth [1]
    ssa_c_f: jax.Array  # single-scattering albedo [1]
    z_km_aer_c_mo: jax.Array  # coarse-mode extinction profile [any unit: it is normalised]
    z_km_aer_f_mo: jax.Array  # fine-mode extinction profile


class IconKinneOptics(NamedTuple):
    """Layer optics in ICON's vertically reversed order (``paer_*_vr``): index 0 = LOWEST level."""

    tau_sw_vr: jax.Array  # (ncol, klev, nb_sw) optical depth [1]
    piz_sw_vr: jax.Array  # (ncol, klev, nb_sw) single-scattering albedo [1]
    cg_sw_vr: jax.Array  # (ncol, klev, nb_sw) asymmetry factor [1]
    tau_lw_vr: jax.Array  # (ncol, klev, nb_lw) absorption optical depth [1]


def _month_blend(table, month1, month2, weight1, weight2, from_coupler):
    """One table at the date (:493-497, :572-573, :591-592, :620-633); the coupler path
    reads its single month slot (:478-481, :564, :587, :605-612).  A position outside
    the month axis gives NaN (``jnp.take`` alone would wrap a negative one)."""
    if from_coupler:
        return table[..., 0]
    n_month = table.shape[-1]
    x1 = jnp.take(table, jnp.where(month1 < 0, n_month, month1), axis=-1, mode="fill")
    x2 = jnp.take(table, jnp.where(month2 < 0, n_month, month2), axis=-1, mode="fill")
    return weight1 * x1 + weight2 * x2


def _profile_at_levels(profile, height, level_width):
    """``profile(kindex)`` with ``kindex = MAX(INT(height + 0.5), 1)``, ``height`` in
    climatology levels, and 0 where ``kindex > 40`` (:476-477, :490-491).

    Smooth form: over ``level_width`` around the edge between two levels they are blended with a
    C2 step; level 41 is 0.  The two shares are formed apart from each other and from the
    level number, so that a small one keeps its digits in float32.  Clipping the lower level
    to 1..40 adds no kink: the step is flat wherever the clip starts to act.

    Hard form: the comparisons are made on the float, and only an index that is inside the
    table is converted to an integer."""
    if level_width != 0:
        padded = jnp.concatenate([profile, jnp.zeros_like(profile[:, :1])], axis=1)
        lower = jnp.clip(jnp.floor(height), 1.0, _LEV_CLIM)
        t = (height - lower - 0.5) / level_width + 0.5
        index = lower.astype(jnp.int32) - 1  # 1-based to 0-based
        return (smoothstep_quintic(1.0 - t) * jnp.take_along_axis(padded, index, axis=1)
                + smoothstep_quintic(t) * jnp.take_along_axis(padded, index + 1, axis=1))
    nearest = jnp.trunc(height + 0.5)
    kindex = jnp.where(nearest > 1.0, nearest, 1.0)
    inside = kindex <= _LEV_CLIM
    index = jnp.where(inside, kindex, 1.0).astype(jnp.int32) - 1  # 1-based to 0-based
    value = jnp.take_along_axis(profile, index, axis=1)
    return jnp.where(inside, value, 0.0)


def _cubic_over_t(t):
    """``smoothstep_cubic(t) / t`` for ``t`` in [0, 1]."""
    return t * (3.0 - 2.0 * t)


def _quintic_over_t(t):
    """``smoothstep_quintic(t) / t`` for ``t`` in [0, 1]."""
    return t * t * (10.0 - 15.0 * t + 6.0 * t * t)  # coeff-ok: the polynomial of core.smooth.smoothstep_quintic


def _faded_quotient(x, y, width, step_over_t):
    """``x / y`` times ``step(t)``, ``t = |y| / width``: 0 at ``y = 0``, the plain quotient from ``t = 1`` on.

    In the ramp it is ``step(t)/t * x/width`` with the division by ``t`` carried out in
    ``step_over_t``.  Formed as ``step(t) * (x/y)`` its float32 derivatives fail at a tiny ``y``:
    that of ``x/y`` overflows and ``t*t`` underflows.  A NaN in ``y`` or ``width`` gives NaN."""
    size = jnp.where(y < 0.0, -y, y)  # |y| with slope 1 at 0: with the sign of the divisor the slope is two-sided
    inside = ~(size >= width)
    t = jnp.where(inside, stable_div(size, jnp.where(inside, width, 1.0)), 1.0)
    no_ramp = ~inside & (y == 0.0)  # width <= 0: a table without aerosol
    fade = jnp.where(no_ramp, 0.0, step_over_t(t))
    divisor = jnp.where(inside, jnp.where(y < 0.0, -width, width), jnp.where(no_ramp, 1.0, y))
    return fade * stable_div(x, divisor)


def _normalised_weight(profile, dz_vr, ramp):
    """``dz*profile/zq_int`` with ``zq_int`` the sum of ``profile*dz`` accumulated from
    the lowest level upward, and ``zq_int <= 0 -> 1`` (:504-530, :532-556).

    Smooth form: the quotient times a C2 step of ``zq_int``, 0 for ``zq_int <= 0`` and 1
    from ``ramp`` on (``None``: ICON's hard form); the weight itself is C1 at ``zq_int = 0``."""

    def add_level(zq_int, level):
        q, dz = level
        return zq_int + q * dz, None

    start = jnp.zeros(profile.shape[0], jnp.result_type(profile, dz_vr))
    zq_int, _ = jax.lax.scan(add_level, start, (profile.T, dz_vr.T))
    amount = dz_vr * profile
    if ramp is not None:
        positive = jnp.where(zq_int <= 0.0, 0.0, zq_int)
        return _faded_quotient(amount, positive[:, None], ramp[:, None], _quintic_over_t)
    divisor = jnp.where(zq_int <= 0.0, 1.0, zq_int)[:, None]
    return amount / divisor


def _solar_ratios(tau, scattering, scattering_asy, tau_width):
    """Single-scattering albedo ``scattering/tau`` (1 where ``tau == 0``) and asymmetry
    factor ``scattering_asy/albedo/tau`` (0 where ``tau == 0``) (:652-668).

    Smooth form: C1 steps from ICON's value at 0 to its ratio, in ``|tau|`` for the albedo
    and in the scattering optical depth for the asymmetry factor.  Weighted sums, so that
    both ends are exact and a NaN stays a NaN."""
    nonzero = tau != 0.0
    den = jnp.where(nonzero, tau, 1.0)  # same quotient where it is used, finite gradient elsewhere
    if tau_width != 0:
        piz = (1.0 - step_rel(jnp.abs(tau), 1.0, tau_width)) + _faded_quotient(
            scattering, tau, tau_width, _cubic_over_t)
        in_ramp = jnp.abs(scattering) < tau_width
        den = jnp.where(in_ramp, 1.0, den)  # the plain quotients are not used in the ramp
        albedo = jnp.where(in_ramp, 1.0, stable_div(scattering, den))
        return piz, jnp.where(
            in_ramp, _faded_quotient(scattering_asy, scattering, tau_width, _cubic_over_t),
            stable_div(stable_div(scattering_asy, albedo), den))
    piz = jnp.where(nonzero, scattering / den, 1.0)
    return piz, jnp.where(nonzero, scattering_asy / piz / den, 0.0)


def _validate_config(config):
    for name in IconKinneConfig._fields:
        validate_smoothing_width(f"IconKinneConfig.{name}", getattr(config, name))
    if config.level_width > 1:
        raise ValueError(f"IconKinneConfig.level_width must be at most 1 level, got {config.level_width}")
    if config.overlap_rel_width > 1:
        raise ValueError("IconKinneConfig.overlap_rel_width must be at most 1, the whole profile, "
                         f"got {config.overlap_rel_width}")


def set_bc_aeropt_kinne(zf, dz, tables: IconKinneTables, dz_clim, month1, month2, weight1, weight2,
                        *, from_coupler: bool,
                        config: IconKinneConfig = IconKinneConfig()) -> IconKinneOptics:
    """ICON ``set_bc_aeropt_kinne`` (mo_bc_aeropt_kinne.f90:372-677).

    ``zf``, ``dz`` ``(ncol, klev)``: mid-point height and thickness [m], index 0 = model
    top.  ``dz_clim`` [m]: spacing of the climatology levels (ICON: 500 in the coupler
    path, the file's ``delta_z`` otherwise).  ``month1``, ``month2``: 0-based positions on
    the tables' month axis (ICON's ``tiw%month?_index`` minus ``imonth_beg``);
    ``weight1``, ``weight2``: their weights.  ``from_coupler`` (static): the tables hold
    one month, which is used as it is; the months and weights are ignored, as in ICON.
    ``config`` (static): the smoothing widths, see the module docstring.
    The results are in ICON's reversed order, index 0 = LOWEST level.
    """
    _validate_config(config)
    for name in ("z_km_aer_c_mo", "z_km_aer_f_mo"):
        if getattr(tables, name).shape[1] != _LEV_CLIM:
            raise ValueError(f"IconKinneTables.{name} must have {_LEV_CLIM} levels, "
                             f"got shape {getattr(tables, name).shape}")

    def at_date(table):
        return _month_blend(table, month1, month2, weight1, weight2, from_coupler)

    # (i) :453-459.  Inputs: index 0 = model top.  From here on: index 0 = lowest level.
    zdeltag_vr = dz[:, ::-1]
    zh_vr = zf[:, ::-1]

    # (ii) :462-556.  Height profile of each mode on the model levels, normalised.
    rdz_clim = 1.0 / dz_clim  # :134, :351
    height = zh_vr * rdz_clim  # [climatology levels]

    def layer_weight(table):
        profile = at_date(table)
        ramp = None
        if config.overlap_rel_width != 0:
            # A share of the profile's integral over its own 40 levels, so that its unit cancels.
            # Small factors first: in float32 finite while the sum is below 3.4e38 / (width * dz_clim).
            ramp = config.overlap_rel_width * dz_clim * jnp.sum(profile, axis=1)
        return _normalised_weight(_profile_at_levels(profile, height, config.level_width),
                                  zdeltag_vr, ramp)

    zq_aod_c = layer_weight(tables.z_km_aer_c_mo)
    zq_aod_f = layer_weight(tables.z_km_aer_f_mo)

    # (iii) :559-596.  Far infrared: absorption by the coarse mode.
    zs_i = 1.0 - at_date(tables.ssa_c_f)
    aod_lw = at_date(tables.aod_c_f)
    tau_lw = zq_aod_c[:, :, None] * zs_i[:, None, :] * aod_lw[:, None, :]

    # (iv) :600-668.  Solar: both modes.
    zs_c = at_date(tables.ssa_c_s)[:, None, :]
    zs_f = at_date(tables.ssa_f_s)[:, None, :]
    zg_c = at_date(tables.asy_c_s)[:, None, :]
    zg_f = at_date(tables.asy_f_s)[:, None, :]
    ztaua_c = at_date(tables.aod_c_s)[:, None, :] * zq_aod_c[:, :, None]
    ztaua_f = at_date(tables.aod_f_s)[:, None, :] * zq_aod_f[:, :, None]
    tau = ztaua_c + ztaua_f
    piz, cg = _solar_ratios(tau, ztaua_c * zs_c + ztaua_f * zs_f,
                            ztaua_c * zs_c * zg_c + ztaua_f * zs_f * zg_f, config.tau_width)
    return IconKinneOptics(tau_sw_vr=tau, piz_sw_vr=piz, cg_sw_vr=cg, tau_lw_vr=tau_lw)
