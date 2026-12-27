"""Seam from legoESM columns to ICON NWP Tiedtke-Bechtold CUMASTRN.

KNOWN DIFFERENCES: KTDIA is 1. ICON starts at the first nominal full-level
height below htop_moist_proc (22500 m). KCON1/2, K700 and K950 are derived
from each current column, with structural integer indices in both switch
modes. ICON initializes these from reference pressure and geometric height.
K650 and PCLOUDNUM are unread at the default. Missing environmental liquid
or ice is zero. Lakes use the ocean branch until lake masks are supplied.
Temperature tendencies stay at constant pressure. ICON's cp-to-cv conversion
belongs to its dycore. Pre-convection tendencies and flux signs follow the
OpenIFS seam, including its gap for vertical diffusion.

The raw mountain mask scales with 1/dx² (mo_vertical_grid.f90:620). At the
deck's res6 spacing of 111.6 km, reaching one requires
max(zn_rms, z - zn_avg) - 200 m >= dx²/1e5, about 124.5 km. The formula
therefore keeps the res6 mask near zero. The production maximum and mean
were not measured because the launcher's ETOPO 2022 file was unavailable.
The host budget includes adjustments beyond the scheme enthalpy residual.
Production MPAS applies its energy fixer after dynamics, then dry-mass
fixing with its energy correction and conservative water-tracer clipping
after physics. The unified pipeline applies process-split cross-work heating
(#2846) after summing wind tendencies. The pipeline applies ICON's du/dv
with LMFUVDIS heating already in dT and continues to omit OpenIFS du/dv.
The hydrostatic/MPAS bridge uses its existing CMT routing for both variants.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics._shared import hydrostatic_geopotential
from legoesm.constants import g, p_ref

from .._ifs_thermo import lego_thermo
from ._icon_cumastrn import icon_cumastrn, icon_kcon_levels, icon_sucumf

__physics_contract__ = {
    "summary": "Input and output mapping for ICON NWP Tiedtke-Bechtold convection.",
    "inputs": {
        "T": "K", "q_v": "kg kg-1", "p_full": "Pa", "p_half": "Pa",
        "u": "m s-1", "v": "m s-1", "omega": "Pa s-1", "dt": "s",
        "q_c": "kg kg-1", "q_i": "kg kg-1", "latitude_deg": "degrees",
        "land_frac": "1", "mtnmask": "1", "shf_w_m2": "W m-2", "lhf_w_m2": "W m-2",
        "dT_dt_adv": "K s-1", "dq_dt_adv": "kg kg-1 s-1",
        "dT_dt_other": "K s-1", "dq_dt_other": "kg kg-1 s-1",
    },
    "outputs": {
        "dT_dt": "K s-1", "dq_v_dt": "kg kg-1 s-1",
        "dq_c_conv_dt": "kg kg-1 s-1 (detrained liquid)",
        "dq_i_conv_dt": "kg kg-1 s-1 (detrained ice)",
        "dq_r_conv_dt": "kg kg-1 s-1", "precip_frozen_sfc": "kg m-2 s-1",
        "du_dt_conv": "m s-2", "dv_dt_conv": "m s-2",
        "cape": "J kg-1", "convective_mask": "1 (bool)", "M_u": "kg m-2 s-1",
        "lpi": "J kg-1", "mlpi": "J kg-1", "koi": "K", "lfd": "flashes day-1 km-2",
    },
    "sign_convention": (
        "Surface heat and moisture fluxes are positive upward at the seam and "
        "negative upward in ICON. Updraft mass flux is positive upward."
    ),
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_nwp_conv_interface.f90 and mo_cumaster.f90",
    "idealized_test": "tests/atmosphere/test_icon_tb_wiring.py",
}

_H950_STANDARD = 540.3130233
_H850_STANDARD = 1457.235199
_PR700 = 700.0 / 1013.25
_PR400 = 400.0 / 1013.25

# ICON 2026.10 mo_nwp_phy_init.f90:422-431, tropical latitude taper.
_TROPICS_INNER_DEG = 25.0
_TROPICS_OUTER_DEG = 30.0
_TROPICS_TAPER_DEG = _TROPICS_OUTER_DEG - _TROPICS_INNER_DEG

# ICON 2026.10 mo_vertical_grid.f90:608-624, mountain mask.
_MOUNTAIN_MIN_RELIEF_M = 200.0
_MOUNTAIN_MASK_SCALE_M = 1.0e5


def icon_k700(p_full):
    """One-based K700, mo_nwp_phy_init.f90:217-219,1388-1400.

    K800's PR800 test does not affect K700 or the PR400 exit.
    """
    p_full = jnp.asarray(p_full)
    ncol, nlev = p_full.shape
    ps = p_full[:, -1]
    exit_ratio = _PR400 * jnp.sqrt(p_ref / ps)

    def search(i, carry):
        k700, active = carry
        jk = nlev - 1 - i
        ratio = p_full[:, jk - 1] / ps
        return jnp.where(active & (ratio >= _PR700), jk, k700), active & (ratio >= exit_ratio)

    return jax.lax.fori_loop(
        0, nlev - 2, search, (jnp.full(ncol, nlev, jnp.int32), jnp.ones(ncol, bool))
    )[0]


def icon_k950(geo_full, rg):
    """One-based K950, mo_nwp_phy_init.f90:1354-1386, using hydrostatic height."""
    geo_full = jnp.asarray(geo_full)
    ncol, nlev = geo_full.shape
    height = geo_full / rg

    def search(i, carry):
        k950, active = carry
        jk = nlev - i
        hag = height[:, jk - 1]
        return jnp.where(active & (hag < _H950_STANDARD), jk, k950), active & (hag < _H850_STANDARD)

    k950, _ = jax.lax.fori_loop(
        0, nlev, search, (jnp.full(ncol, nlev, jnp.int32), jnp.ones(ncol, bool))
    )
    return jnp.maximum(k950, 2)


def icon_tropics_mask(latitude_deg):
    """mo_nwp_phy_init.f90:422-431 with latitude already in degrees."""
    zlat = jnp.abs(latitude_deg)
    taper = (_TROPICS_OUTER_DEG - zlat) / _TROPICS_TAPER_DEG
    return jnp.where(zlat < _TROPICS_INNER_DEG, 1.0,
                     jnp.where(zlat > _TROPICS_OUTER_DEG, 0.0, taper))


def icon_mountain_mask(surface_height, neighbour_heights, grid_mean_resolution):
    """Raw mask for one cell, using the actual neighbour count (nine in ICON)."""
    n = len(neighbour_heights)
    if n == 0:
        return 0.0
    zn_avg = zn_sq = 0.0
    zn_min = surface_height
    for height in neighbour_heights:
        zn_avg = zn_avg + height
        zn_sq = zn_sq + height ** 2
        zn_min = min(zn_min, height)
    zn_avg = zn_avg / float(n)
    zn_sq = zn_sq / float(n)
    zn_rms = np.sqrt(max(0.0, zn_sq - zn_avg ** 2))
    if surface_height - zn_min > _MOUNTAIN_MIN_RELIEF_M and surface_height > zn_avg:
        rise = max(zn_rms, surface_height - zn_avg) - _MOUNTAIN_MIN_RELIEF_M
        return min(1.0, _MOUNTAIN_MASK_SCALE_M * max(0.0, rise)
                   / grid_mean_resolution ** 2)
    return 0.0


def icon_mountain_cell_avg(centre, edge_neighbours):
    """CELL_AVG for the mountain mask (mo_vertical_grid.f90:648-652)."""
    if len(edge_neighbours) == 0:
        return centre
    edge_weight = 0.5 / len(edge_neighbours)
    result = centre * 0.5
    for value in edge_neighbours:
        result = result + value * edge_weight
    return result


def icon_mountain_mask_columns(surface_height, vertex_neighbours, edge_neighbours,
                               grid_mean_resolution):
    """Float64 mask and CELL_AVG over all cells, with ``-1`` for absent neighbours."""
    height = np.asarray(surface_height, dtype=np.float64)
    n = np.count_nonzero(vertex_neighbours >= 0, axis=0)
    zn_avg = np.zeros_like(height)
    zn_sq = np.zeros_like(height)
    zn_min = height
    # Keep Fortran's accumulation order over neighbours. Each iteration
    # operates on the whole grid.
    for row in vertex_neighbours:
        neighbour = np.where(row >= 0, height[row], 0.0)
        zn_avg += neighbour
        zn_sq += neighbour ** 2
        zn_min = np.minimum(zn_min, np.where(row >= 0, neighbour, height))
    zn_avg /= np.maximum(n, 1)
    zn_sq /= np.maximum(n, 1)
    zn_rms = np.sqrt(np.maximum(0.0, zn_sq - zn_avg ** 2))
    rise = height - zn_avg
    raw = np.where(
        (n > 0) & (height - zn_min > _MOUNTAIN_MIN_RELIEF_M) & (rise > 0.0),
        np.minimum(1.0, _MOUNTAIN_MASK_SCALE_M
                   * np.maximum(0.0, np.maximum(zn_rms, rise) - _MOUNTAIN_MIN_RELIEF_M)
                   / grid_mean_resolution ** 2),
        0.0,
    )
    n_edge = np.count_nonzero(edge_neighbours >= 0, axis=0)
    weight = 0.5 / np.maximum(n_edge, 1)
    averaged = raw * 0.5
    for row in edge_neighbours:
        averaged += np.where(row >= 0, raw[row] * weight, 0.0)
    return np.where(n_edge > 0, averaged, raw)


def build_icon_mountain_mask(grid, phis, grid_mean_resolution):
    """Build the static ICON mask on a concrete global grid in native order."""
    if phis is None:
        raise ValueError(
            "ICON mountain mask requires explicit surface geopotential phis. "
            "Pass zero phis for flat terrain."
        )
    from legoesm.grids.topography import cell_neighbour_tables

    shape = np.shape(grid.grid_lat)
    height = np.asarray(phis, dtype=np.float64).reshape(shape) / g
    height = height.reshape(-1)
    if np.all(height == height[0]):
        return np.zeros(shape, dtype=np.float64)
    vertices, edges = cell_neighbour_tables(grid)

    def unique_neighbours(table):
        # Very small periodic grids can reach the same cell from two offsets.
        unique = table.copy()
        own = np.arange(height.size)
        for i, row in enumerate(table):
            repeated = (row == own) | np.any(row == table[:i], axis=0)
            unique[i, repeated] = -1
        return unique

    mask = icon_mountain_mask_columns(height, unique_neighbours(vertices),
                                      unique_neighbours(edges), grid_mean_resolution)
    return mask.reshape(shape)


def _check_config(config):
    default = type(config)()
    unused = []
    for name in config._fields:
        if name in ("use_ifs_ascent", "ifs_variant", "dx_m", "ifs_hard_switches", "icon_lpi", "icon_lfd"):
            continue
        value = getattr(config, name)
        try:
            same = (bool(value == getattr(default, name))
                    if isinstance(value, (bool, int, float, str, tuple, type(None)))
                    else value is getattr(default, name))
        except Exception:
            same = False
        if not same:
            unused.append(name)
    if unused:
        raise ValueError(f"Bechtold ifs_variant='icon' requires default values for {unused}")
    if not (isinstance(config.dx_m, (int, float)) and config.dx_m > 0.0):
        raise ValueError(f"Bechtold ifs_variant='icon' requires dx_m > 0, got {config.dx_m!r}")


def icon_faithful_convection(T, q_v, p_full, p_half, u, v, dt, config, shf_w_m2,
                             lhf_w_m2, land_frac, dT_dt_adv, dq_dt_adv, dT_dt_other,
                             dq_dt_other, omega, out_ctor, *, latitude_deg, mtnmask,
                             q_c=None, q_i=None):
    """Return (ConvectionOutput, M_u) on surface-last unpadded columns."""
    _check_config(config)
    if any(a is None for a in (shf_w_m2, lhf_w_m2, land_frac, latitude_deg, mtnmask)):
        raise ValueError("ICON convection requires shf_w_m2, lhf_w_m2, land_frac, latitude_deg and mtnmask")
    th = lego_thermo()
    ncol, nlev = T.shape
    p_full, p_half, shf_w_m2, lhf_w_m2 = (
        jnp.asarray(a, T.dtype) for a in (p_full, p_half, shf_w_m2, lhf_w_m2)
    )
    geo_full, geo_half = hydrostatic_geopotential(T, q_v, p_half)
    dp = p_half[:, 1:] - p_half[:, :-1]
    dphi = geo_half[:, :-1] - geo_half[:, 1:]
    zero = jnp.zeros_like(T)

    def or_zero(a):
        return zero if a is None else a

    def pad(a):
        return jnp.pad(a, ((0, 0), (1, 0)))  # Fortran index zero is unused

    ptent, ptenq = or_zero(dT_dt_other), or_zero(dq_dt_other)
    plen, pien = or_zero(q_c), or_zero(q_i)
    full_zero = pad(zero)
    half_zero = jnp.zeros((ncol, nlev + 2), T.dtype)
    ones = jnp.ones(ncol, T.dtype)
    # LDSHCV is set true in mo_nwp_conv_interface.f90:388-390.
    # FAC_* is 1 with use_ensemble_pert off (mo_ensemble_pert_config.f90:1173-1177).
    # llsm_atm_c: mo_ext_data_init.f90:1229. frlnd_thrhld=0.05 is the
    # tile creation threshold (mo_lnd_nwp_nml.f90:234).
    x = dict(
        pten=pad(T), pqen=pad(q_v), puen=pad(u), pven=pad(v),
        pap=pad(p_full), paph=pad(p_half), pgeo=pad(geo_full), pgeoh=pad(geo_half),
        zdph=pad(dp), zdgeoh=pad(dphi), pvervel=pad(or_zero(omega)),
        plen=pad(plen), pien=pad(pien), plitot=pad(plen + pien),
        pahfs=half_zero.at[:, -1].set(-shf_w_m2),
        pqhfl=half_zero.at[:, -1].set(-lhf_w_m2 / th.RLVTT),
        ptent=pad(ptent), ptenq=pad(ptenq), ptenta=pad(or_zero(dT_dt_adv)),
        ptenqa=pad(or_zero(dq_dt_adv)), ptenu=full_zero, ptenv=full_zero,
        ptenrhoq=full_zero, ptenrhol=full_zero, ptenrhoi=full_zero,
        ptu=full_zero, pqu=full_zero, plu=full_zero, pcore=full_zero, pmfd=full_zero,
        pmflxr=half_zero, pmflxs=half_zero, pdtke_con=half_zero,
        k700=icon_k700(p_full), k950=icon_k950(geo_full, th.RG),
        trop_mask=jnp.asarray(icon_tropics_mask(latitude_deg), T.dtype),
        mtnmask=jnp.asarray(mtnmask, T.dtype), ldland=jnp.asarray(land_frac) > 0.5,
        ldlake=jnp.zeros(ncol, bool), ldshcv=jnp.ones(ncol, bool),
        fac_entrorg=ones, fac_rmfdeps=ones,
    )
    params = icon_sucumf(config.dx_m, None, th.RG)
    kcon1, kcon2 = icon_kcon_levels(p_full)

    def column(x_col, k1, k2):
        return icon_cumastrn(
            th, nlev, 1, dt, dict(params, kcon1=k1, kcon2=k2), x_col,
            hard_switches=config.ifs_hard_switches, l_lpi=config.icon_lpi, l_lfd=config.icon_lfd,
        )

    o = jax.vmap(column)(x, kcon1, kcon2)
    precip_flux = o["pmflxr"][:, 1:] + o["pmflxs"][:, 1:]
    # ICON returns density tendencies for both detrained phases. Convert
    # from per volume to per layer air mass using dz=dphi/g and mass=dp/g.
    volume_per_mass = dphi / dp
    out = out_ctor(
        dT_dt=o["ptent"][:, 1:] - ptent,
        dq_v_dt=o["ptenq"][:, 1:] - ptenq,
        dq_c_conv_dt=o["ptenrhol"][:, 1:] * volume_per_mass,
        dq_i_conv_dt=o["ptenrhoi"][:, 1:] * volume_per_mass,
        dq_r_conv_dt=(th.RG / dp) * jnp.diff(precip_flux, axis=1),
        precip_frozen_sfc=o["pmflxs"][:, -1],
        cape=o["pcape"],
        convective_mask=o["ldcum"],
        du_dt_conv=o["ptenu"][:, 1:],
        dv_dt_conv=o["ptenv"][:, 1:],
        lpi=o.get("lpi"),
        mlpi=o.get("mlpi"),
        koi=o.get("koi"),
        lfd=o.get("lfd"),
    )
    return out, o["pmfu"][:, 1:]
