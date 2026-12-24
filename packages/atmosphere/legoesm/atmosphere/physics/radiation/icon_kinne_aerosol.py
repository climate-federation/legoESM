"""ICON 2026.10 Kinne aerosol optics: monthly climatology to layer optics per band (HARD form).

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

HARD FORM ONLY.  This is ICON's arithmetic in ICON's evaluation order: in float64 it is
bitwise equal to the compiled routine on every banked kernel case under the fixed XLA
flags (``port/compare_port.py``; other precisions follow the inputs and are not
compared).  It keeps ICON's switches as they are: the lookup is piecewise constant in
height, the table top and the ``sum <= 0`` and ``tau == 0`` tests are hard, and, like
ICON, it divides by the blended single-scattering albedo without a guard (:663-665): for
non-negative tables the asymmetry factor is NaN where that albedo is 0 and tau is not.  The smooth
differentiable default (CLAUDE.md RULE 5) is not in this module yet.

NOT PORTED: the file reader and its month bookkeeping, and
``calculate_time_interpolation_weights`` (``mo_bcs_time_interpolation.f90``, called
at :434), whose two month positions and two weights are arguments here.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

__physics_contract__ = {
    "summary": (
        "ICON set_bc_aeropt_kinne: Kinne monthly aerosol climatology (column optical "
        "depth, single-scattering albedo, asymmetry factor, 40-level extinction "
        "profile) to layer optics per shortwave and longwave band. Hard form."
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
    "differentiable": False,
    "reference": (
        "ICON 7de853356c src/atm_phy_bcs/mo_bc_aeropt_kinne.f90:372-677 (header: 'Read "
        "and apply monthly aerosol optical properties of S. Kinne'; the source cites no paper)."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_kinne_aerosol_oracle.py: bitwise equal to the "
        "compiled ICON routine on the 8 banked kernel cases (fp64, fixed XLA flags); a "
        "layer above the 40 climatology levels has tau = 0, piz = 1, cg = 0."
    ),
}

# --- climatology grid (mo_bc_aeropt_kinne.f90:58) ---
_LEV_CLIM = 40  # levels of the extinction profiles (ICON PARAMETER lev_clim)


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


def _profile_at_levels(profile, scaled_height):
    """``profile(kindex)`` with ``kindex = MAX(INT(scaled_height), 1)``, and 0 where
    ``kindex > 40`` (:476-477, :490-491).  The comparisons are made on the float, and only
    an index that is inside the table is converted to an integer."""
    nearest = jnp.trunc(scaled_height)
    kindex = jnp.where(nearest > 1.0, nearest, 1.0)
    inside = kindex <= _LEV_CLIM
    index = jnp.where(inside, kindex, 1.0).astype(jnp.int32) - 1  # 1-based to 0-based
    value = jnp.take_along_axis(profile, index, axis=1)
    return jnp.where(inside, value, 0.0)


def _normalised_weight(profile, dz_vr):
    """``dz*profile/zq_int`` with ``zq_int`` the sum of ``profile*dz`` accumulated from
    the lowest level upward, and ``zq_int <= 0 -> 1`` (:504-530, :532-556)."""

    def add_level(zq_int, level):
        q, dz = level
        return zq_int + q * dz, None

    start = jnp.zeros(profile.shape[0], jnp.result_type(profile, dz_vr))
    zq_int, _ = jax.lax.scan(add_level, start, (profile.T, dz_vr.T))
    zq_int = jnp.where(zq_int <= 0.0, 1.0, zq_int)
    return dz_vr * profile / zq_int[:, None]


def set_bc_aeropt_kinne(zf, dz, tables: IconKinneTables, dz_clim, month1, month2, weight1, weight2,
                        *, from_coupler: bool) -> IconKinneOptics:
    """ICON ``set_bc_aeropt_kinne`` (mo_bc_aeropt_kinne.f90:372-677), hard form.

    ``zf``, ``dz`` ``(ncol, klev)``: mid-point height and thickness [m], index 0 = model
    top.  ``dz_clim`` [m]: spacing of the climatology levels (ICON: 500 in the coupler
    path, the file's ``delta_z`` otherwise).  ``month1``, ``month2``: 0-based positions on
    the tables' month axis (ICON's ``tiw%month?_index`` minus ``imonth_beg``);
    ``weight1``, ``weight2``: their weights.  ``from_coupler`` (static): the tables hold
    one month, which is used as it is; the months and weights are ignored, as in ICON.
    The results are in ICON's reversed order, index 0 = LOWEST level.
    """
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
    scaled_height = zh_vr * rdz_clim + 0.5
    zq_aod_c = _normalised_weight(
        _profile_at_levels(at_date(tables.z_km_aer_c_mo), scaled_height), zdeltag_vr)
    zq_aod_f = _normalised_weight(
        _profile_at_levels(at_date(tables.z_km_aer_f_mo), scaled_height), zdeltag_vr)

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
    nonzero = tau != 0.0
    den = jnp.where(nonzero, tau, 1.0)  # same quotient where it is used, finite gradient elsewhere
    piz = jnp.where(nonzero, (ztaua_c * zs_c + ztaua_f * zs_f) / den, 1.0)
    cg = ztaua_c * zs_c * zg_c + ztaua_f * zs_f * zg_f
    cg = jnp.where(nonzero, cg / piz / den, 0.0)
    return IconKinneOptics(tau_sw_vr=tau, piz_sw_vr=piz, cg_sw_vr=cg, tau_lw_vr=tau_lw)
