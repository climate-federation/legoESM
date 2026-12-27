# Derived from ICON4Py (https://github.com/C2SM/icon4py)
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss. All rights reserved.
# Used under the BSD-3-Clause license; the full notice, conditions and
# disclaimer are in ICON4PY_LICENSE in this directory.
"""ICON-NH vertical grid (SLEVE) and static metric fields (float64 numpy).

Ports, function by function, of icon4py (C2SM, BSD-3; read-only reference):

* ``grid/vertical.py``: ``_compute_vct_a_and_vct_b``,
  ``_compute_SLEVE_coordinate_from_vcta_and_topography``,
  ``_check_and_correct_layer_thickness``, damping / flat level indices;
  ``topography/smoothing.py::smooth_topography``.
* ``metrics/metric_fields.py``, ``compute_weight_factors.py``,
  ``reference_atmosphere.py``, ``compute_zdiff_gradp.py``,
  ``compute_diffusion_metrics.py``, ``math/smagorinsky.py``.

Index convention is ICON's: level ``k = 0`` is the model TOP, half level
``k = nlev`` the surface.  Every array here is static (built once per run).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics._shared import buoyancy_coefficient


class ICONVerticalConfig(NamedTuple):
    """icon4py ``VerticalGridConfig`` (ICON ``sleve_nml`` / ``nonhydrostatic_nml``).

    Defaults are the ICON namelist defaults as carried by icon4py."""

    num_levels: int
    model_top_height: float = 23500.0
    lowest_layer_thickness: float = 50.0        # min_lay_thckn (<= 0.01: uniform)
    maximal_layer_thickness: float = 25000.0    # max_lay_thckn
    top_height_limit_for_maximal_layer_thickness: float = 15000.0  # htop_thcknlimit
    stretch_factor: float = 1.0                 # stretch_fac
    flat_height: float = 16000.0
    rayleigh_damping_height: float = 45000.0    # damp_height
    sleve_decay_scale_1: float = 4000.0
    sleve_decay_scale_2: float = 2500.0
    sleve_decay_exponent: float = 1.2


# icon4py hard-coded SLEVE layer-thickness limits (init_vert_coord, not namelist)
_SLEVE_MIN_LAYER_THICKNESS_1 = 100.0
_SLEVE_MIN_LAYER_THICKNESS_2 = 500.0
_SLEVE_MIN_REL_LAYER_THICKNESS_1 = 1.0 / 3.0
_SLEVE_MIN_REL_LAYER_THICKNESS_2 = 0.5
# number of Laplacian smoothing passes of the SLEVE large-scale topography
_SLEVE_SMOOTHING_ITERATIONS = 25
# ICON extrapol_dist [m] for the downward pressure-gradient extrapolation
_EXTRAPOL_DIST = 5.0


def compute_vct_a(cfg: ICONVerticalConfig) -> np.ndarray:
    """Half-level heights over flat ground, top -> surface (icon4py
    ``_compute_vct_a_and_vct_b``)."""
    n = cfg.num_levels
    H = cfg.model_top_height
    if cfg.lowest_layer_thickness > 0.01:
        expo = (math.log(cfg.lowest_layer_thickness / H)
                / math.log(2.0 / math.pi * math.acos(((n - 1.0) ** cfg.stretch_factor)
                                                     / (float(n) ** cfg.stretch_factor))))
        vct_a = H * (2.0 / math.pi * np.arccos(
            np.arange(n + 1, dtype=np.float64) ** cfg.stretch_factor
            / float(n) ** cfg.stretch_factor)) ** expo
        m, ht = cfg.maximal_layer_thickness, cfg.top_height_limit_for_maximal_layer_thickness
        dz = vct_a[:n] - vct_a[1:]
        # icon4py applies the cap whenever the namelist range holds; with no
        # layer above the cap its np.max(empty) aborts -- skipped here
        if 2.0 * cfg.lowest_layer_thickness < m < 0.5 * ht and np.any(dz > m):
            lowest_exceed = int(np.max(np.where(dz > m)))
            mod = np.zeros(n + 1)
            k_unmod = 0
            shifted = 0
            for k in range(n - 1, -1, -1):
                if mod[k + 1] < ht:
                    mod[k] = mod[k + 1] + min(m, dz[k])
                elif k_unmod == 0:
                    k_unmod = k + 1
                    shifted = max(0, lowest_exceed - k_unmod)
                    mod[k] = mod[k + 1] + dz[k + shifted]
                else:
                    mod[k] = mod[k + 1] + dz[k + shifted]
            stretchfac = 1.0 if shifted == 0 else (
                (vct_a[0] - mod[k_unmod] - k_unmod * m) / (mod[0] - mod[k_unmod] - k_unmod * m))
            for k in range(n - 1, -1, -1):
                if vct_a[k + 1] < ht:
                    vct_a[k] = vct_a[k + 1] + min(m, dz[k])
                else:
                    vct_a[k] = vct_a[k + 1] + m + (dz[k + shifted] - m) * stretchfac
            if stretchfac != 1.0 and lowest_exceed < n - 4:
                for k in range(n - 1, -1, -1):
                    if mod[k + 1] < ht:
                        mod[k] = vct_a[k]
                    else:
                        mlt = min(1.025 * (vct_a[k] - vct_a[k + 1]),
                                  1.025 * (mod[lowest_exceed + 1] - mod[lowest_exceed + 2])
                                  / (mod[lowest_exceed + 2] - mod[lowest_exceed + 3])
                                  * (mod[k + 1] - mod[k + 2]))
                        mod[k] = min(vct_a[k], mod[k + 1] + mlt)
                if mod[0] == vct_a[0]:
                    vct_a[0:2] = mod[0:2]
                    vct_a[k_unmod + 1:n] = mod[k_unmod + 1:n]
                    vct_a[2:k_unmod + 1] = 0.5 * (mod[1:k_unmod] + mod[3:k_unmod + 2])
    else:
        vct_a = H * (float(n) - np.arange(n + 1, dtype=np.float64)) / float(n)
    if abs(vct_a[0] - H) > 1e-6 * H:
        # icon4py only warns; a moved lid silently changes the SLEVE decay
        # and the damping layer, so it is refused here
        raise ValueError(f"vertical grid: max_lay_thckn cap moved the model top from {H} m to "
                         f"{vct_a[0]:.1f} m; change maximal_layer_thickness / num_levels")
    return vct_a


def damping_layer_end_index(vct_a, damping_height) -> int:
    """icon4py ``_determine_damping_height_index`` (nrdmax)."""
    if damping_height > vct_a[0]:
        return 0
    return int(np.argmax(np.where(vct_a >= damping_height)[0]))


def flat_level_index(vct_a, flat_height) -> int:
    """icon4py ``_determine_end_index_of_flat_layers`` (nflatlev)."""
    if flat_height > vct_a[0]:
        return 0
    return int(np.max(np.where(vct_a >= flat_height)[0]))


def smooth_topography(topography, grid, num_iterations=_SLEVE_SMOOTHING_ITERATIONS):
    """icon4py ``smooth_topography``: ``num_iterations`` passes of
    ``h += 0.125 * nabla2(h) * area``."""
    n2s = np.asarray(grid.geofac_n2s)
    c2e2co = np.asarray(grid.c2e2co)
    area = np.asarray(grid.cell_area)
    h = np.array(topography, dtype=np.float64)
    for _ in range(num_iterations):
        h = h + 0.125 * np.sum(h[c2e2co] * n2s, axis=1) * area
    return h


def sleve_coordinate(vct_a, topography, grid, cfg: ICONVerticalConfig, nflatlev: int):
    """3-D half-level heights ``z_ifc (nCells, nlev+1)``: SLEVE (Leuenberger et al.
    2010) + icon4py ``_check_and_correct_layer_thickness``."""
    nlev = vct_a.shape[0] - 1
    H = cfg.model_top_height

    def decay(z, s, e):
        return np.sinh((H / s) ** e - (z / s) ** e) / np.sinh((H / s) ** e)

    topo = np.asarray(topography, dtype=np.float64)
    smooth = smooth_topography(topo, grid)
    small = topo - smooth
    z = np.zeros((topo.shape[0], nlev + 1))
    z[:, nlev] = topo
    k = np.arange(nflatlev + 1)
    z[:, k] = vct_a[k]
    k = np.arange(nflatlev + 1, nlev)
    if k.size:
        f1 = decay(vct_a[k], cfg.sleve_decay_scale_1, cfg.sleve_decay_exponent)
        f2 = decay(vct_a[k], cfg.sleve_decay_scale_2, cfg.sleve_decay_exponent)
        z[:, k] = vct_a[k][None, :] + smooth[:, None] * f1 + small[:, None] * f2
    # layer thickness check / correction
    ktop = np.full(z.shape[0], nlev, dtype=int)
    for kk in range(nlev - 1, -1, -1):
        d = vct_a[kk] - vct_a[kk + 1]
        if d < _SLEVE_MIN_LAYER_THICKNESS_1:
            mlt = _SLEVE_MIN_REL_LAYER_THICKNESS_1 * d
        elif d < _SLEVE_MIN_LAYER_THICKNESS_2:
            fac = ((_SLEVE_MIN_LAYER_THICKNESS_2 - d)
                   / (_SLEVE_MIN_LAYER_THICKNESS_2 - _SLEVE_MIN_LAYER_THICKNESS_1)) ** 2
            mlt = (_SLEVE_MIN_REL_LAYER_THICKNESS_1 * fac
                   + _SLEVE_MIN_REL_LAYER_THICKNESS_2 * (1.0 - fac)) * d
        else:
            mlt = (_SLEVE_MIN_REL_LAYER_THICKNESS_2 * _SLEVE_MIN_LAYER_THICKNESS_2
                   * (d / _SLEVE_MIN_LAYER_THICKNESS_2) ** (1.0 / 3.0))
        mlt = max(mlt, min(50.0, cfg.lowest_layer_thickness))
        ids = np.where(z[:, kk + 1] + mlt > z[:, kk])[0]
        z[ids, kk] = z[ids, kk + 1] + mlt
        ktop[ids] = kk
    ids = np.where((ktop <= nlev - 3) & (ktop >= 3))[0]
    if ids.size:
        kt = ktop[ids]
        dz1 = z[ids, kt + 1] - z[ids, kt + 2]
        dz2 = z[ids, kt - 3] - z[ids, kt - 2]
        sf = (dz2 / dz1) ** 0.25
        dz3 = (z[ids, kt - 2] - z[ids, kt + 1]) / (sf * (1.0 + sf * (1.0 + sf)))
        z[ids, kt] = np.maximum(z[ids, kt], z[ids, kt + 1] + dz3 * sf)
        z[ids, kt - 1] = np.maximum(z[ids, kt - 1], z[ids, kt] + dz3 * sf ** 2)
    if not np.all(ktop > 2) and nlev > 6:
        raise ValueError(f"SLEVE: model top too low for {nlev} levels")
    if not np.all(z[:, max(0, nflatlev - 1)] == vct_a[max(0, nflatlev - 1)]):
        raise ValueError("SLEVE: level nflatlev is not flat")
    return z


class ICONMetrics(NamedTuple):
    """Static ICON-NH metric state (jnp float64 / int32)."""

    nlev: int
    nflatlev: int
    nflat_gradp: int
    nrdmax: int                     # end_index_of_damping_layer
    divdamp_fac: float              # fourth_order_divdamp_factor (lowest-level value)
    vct_a: jnp.ndarray              # (nlev+1,)
    z_ifc: jnp.ndarray              # (nC, nlev+1)
    z_mc: jnp.ndarray               # (nC, nlev)
    ddqz_z_full: jnp.ndarray
    inv_ddqz_z_full: jnp.ndarray
    ddqz_z_half: jnp.ndarray        # (nC, nlev+1)
    ddqz_z_full_e: jnp.ndarray      # (nE, nlev)
    wgtfac_c: jnp.ndarray           # (nC, nlev+1)
    wgtfac_e: jnp.ndarray           # (nE, nlev+1)
    wgtfacq_c: jnp.ndarray          # (nC, 3)  weights of levels nlev-1, nlev-2, nlev-3
    wgtfacq_e: jnp.ndarray          # (nE, 3)
    coeff1_dwdz: jnp.ndarray        # (nC, nlev)
    coeff2_dwdz: jnp.ndarray
    ddxn_z_full: jnp.ndarray        # (nE, nlev)
    ddxt_z_full: jnp.ndarray
    theta_ref_mc: jnp.ndarray
    exner_ref_mc: jnp.ndarray
    rho_ref_mc: jnp.ndarray
    theta_ref_ic: jnp.ndarray       # (nC, nlev+1)
    d_exner_dz_ref_ic: jnp.ndarray
    rho_ref_me: jnp.ndarray         # (nE, nlev)
    theta_ref_me: jnp.ndarray
    d2dexdz2_fac1_mc: jnp.ndarray
    d2dexdz2_fac2_mc: jnp.ndarray
    exner_exfac: jnp.ndarray        # (nC, nlev)
    vwind_impl_wgt: jnp.ndarray     # (nC,)
    rayleigh_w: jnp.ndarray         # (nlev+1,)
    zdiff_gradp: jnp.ndarray        # (nE, 2, nlev)
    vertidx_gradp: jnp.ndarray      # (nE, 2, nlev) absolute level index
    pg_exdist: jnp.ndarray          # (nE, nlev)
    enh_divdamp_fac: jnp.ndarray    # (nlev,)
    enh_smag_fac: jnp.ndarray       # (nlev,)
    diff_multfac_n2w: jnp.ndarray   # (nlev+1,)
    zd_diffcoef: jnp.ndarray        # (nC, nlev)
    zd_intcoef: jnp.ndarray         # (nC, 3, nlev)
    zd_vertidx: jnp.ndarray         # (nC, 3, nlev) absolute level index
    topography: jnp.ndarray         # (nC,)
    wgtfacq1_c: jnp.ndarray         # (nC, 3)  model top: weights of levels 0, 1, 2 (ICON TMX)
    wgtfacq1_e: jnp.ndarray         # (nE, 3)


class ICONMetricsConfig(NamedTuple):
    """icon4py ``MetricsConfig`` / ``NonHydrostaticConfig`` metric parameters."""

    exner_expol: float = 1.0 / 3.0
    vwind_offctr: float = 0.15
    rayleigh_coeff: float = 0.05
    thslp_zdiffu: float = 0.025
    thhgtd_zdiffu: float = 200.0
    # fourth-order divergence damping profile (NonHydrostaticConfig)
    divdamp_fac: float = 0.0025
    divdamp_fac2: float = 0.004
    divdamp_fac3: float = 0.004
    divdamp_fac4: float = 0.004
    divdamp_z: float = 32500.0
    divdamp_z2: float = 40000.0
    divdamp_z3: float = 60000.0
    divdamp_z4: float = 80000.0
    # Smagorinsky profile (DiffusionConfig)
    smag_fac: float = 0.015
    smag_fac2: float = 2e-6 * (1600.0 + 25000.0 + math.sqrt(1600.0 * (1600 + 50000.0)))
    smag_fac3: float = 0.0
    smag_fac4: float = 1.0
    smag_z: float = 32500.0
    smag_z2: float = 1600.0 + 50000.0 + math.sqrt(1600.0 * (1600 + 50000.0))
    smag_z3: float = 50000.0
    smag_z4: float = 90000.0


def en_smag_fac_for_zero_nshift(vct_a, fac, fac2, fac3, fac4, z, z2, z3, z4):
    """icon4py ``_en_smag_fac_for_zero_nshift`` (also the 4th-order divdamp profile)."""
    dz21 = z2 - z
    alin = (fac2 - fac) / dz21
    df32, df42 = fac3 - fac2, fac4 - fac2
    dz32, dz42 = z3 - z2, z4 - z2
    bqdr = (df42 * dz32 - df32 * dz42) / (dz32 * dz42 * (dz42 - dz32))
    aqdr = df32 / dz32 - bqdr * dz32
    zf = 0.5 * (vct_a[:-1] + vct_a[1:])
    dzlin = np.minimum(dz21, np.maximum(0.0, zf - z))
    dzqdr = np.minimum(dz42, np.maximum(0.0, zf - z2))
    return fac + dzlin * alin + dzqdr * (aqdr + dzqdr * bqdr)


def _quadratic_extrapolation_weights(za, zb, zc, zd):
    """icon4py ``_compute_quadratic_extrapolation_weights``."""
    z1 = 0.5 * (zb - za)
    z2 = 0.5 * (zb + zc) - za
    z3 = 0.5 * (zc + zd) - za
    w3 = z1 * z2 / (z2 - z3) / (z1 - z3)
    w2 = (z1 - w3 * (z1 - z3)) / (z1 - z2)
    return 1.0 - (w2 + w3), w2, w3


def _first_bracketing_level(z_ifc_e, target, lower, nlev):
    """icon4py ``_first_bracketing_level`` (vectorised over edges/neighbours)."""
    shape = np.broadcast_shapes(np.shape(target), np.shape(lower), z_ifc_e[..., :1].shape)
    level = np.full(shape, nlev - 1, dtype=np.int64)
    found = np.zeros(level.shape, dtype=bool)
    for jk1 in range(nlev - 1):
        hit = (~found & (jk1 >= lower) & (target <= z_ifc_e[..., jk1:jk1 + 1])
               & (target >= z_ifc_e[..., jk1 + 1:jk1 + 2]))
        level = np.where(hit, jk1, level)
        found |= hit
    return level


def build_icon_metrics(grid, vcfg: ICONVerticalConfig, topography=None,
                       mcfg: ICONMetricsConfig = ICONMetricsConfig()) -> ICONMetrics:
    """All static metric fields of the ICON-NH solver and diffusion.

    ``topography`` [m] on cells (default flat)."""
    g, rd, cpd = constants.g, constants.R_d, constants.c_pd
    p0ref = constants.p_ref
    t0sl, del_t, h_scal = (constants.icon_ref_t0sl_bg, constants.icon_ref_del_t_bg,
                           constants.icon_ref_h_scal_bg)
    p0sl = constants.p_atm_std
    nlev = vcfg.num_levels
    nC = grid.n_cells
    e2c = np.asarray(grid.e2c)
    c_lin_e = np.asarray(grid.c_lin_e)
    topo = np.zeros(nC) if topography is None else np.asarray(topography, np.float64)

    vct_a = compute_vct_a(vcfg)
    nflatlev = flat_level_index(vct_a, vcfg.flat_height)
    nrdmax = damping_layer_end_index(vct_a, vcfg.rayleigh_damping_height)
    if nrdmax > nlev - 2:
        # icon4py would index vct_a[nrdmax + 1] past the surface
        raise ValueError(
            f"rayleigh_damping_height={vcfg.rayleigh_damping_height} gives damping-layer end "
            f"index {nrdmax} > nlev - 2 = {nlev - 2}: the w damping layer would reach the "
            "surface (a height above model_top_height disables damping)")
    z_ifc = sleve_coordinate(vct_a, topo, grid, vcfg, nflatlev)
    z_mc = 0.5 * (z_ifc[:, :-1] + z_ifc[:, 1:])

    def to_edge(f):  # c_lin_e interpolation (icon4py _interpolate_cell_field_to_edge)
        return c_lin_e[:, 0, None] * f[e2c[:, 0]] + c_lin_e[:, 1, None] * f[e2c[:, 1]]

    ddqz_full = z_ifc[:, :-1] - z_ifc[:, 1:]
    ddqz_half = np.empty((nC, nlev + 1))
    ddqz_half[:, 0] = 2.0 * (z_ifc[:, 0] - z_mc[:, 0])
    ddqz_half[:, 1:nlev] = z_mc[:, :-1] - z_mc[:, 1:]
    ddqz_half[:, nlev] = 2.0 * (z_mc[:, nlev - 1] - z_ifc[:, nlev])

    # wgtfac_c (icon4py _compute_wgtfac_c)
    wf = np.empty((nC, nlev + 1))
    wf[:, 0] = (z_ifc[:, 1] - z_ifc[:, 0]) / (z_ifc[:, 2] - z_ifc[:, 0])
    wf[:, 1:nlev] = ((z_ifc[:, :nlev - 1] - z_ifc[:, 1:nlev])
                     / (z_ifc[:, :nlev - 1] - z_ifc[:, 2:]))
    wf[:, nlev] = (z_ifc[:, nlev - 1] - z_ifc[:, nlev]) / (z_ifc[:, nlev - 2] - z_ifc[:, nlev])
    # wgtfacq_c (icon4py _compute_wgtfacq_c): weights of full levels nlev-1, -2, -3
    w1, w2, w3 = _quadratic_extrapolation_weights(
        z_ifc[:, nlev], z_ifc[:, nlev - 1], z_ifc[:, nlev - 2], z_ifc[:, nlev - 3])
    wq_c = np.stack([w1, w2, w3], axis=1)
    # wgtfacq1_c (mo_vertical_grid.f90:953-968): the same at the model top
    wq1_c = np.stack(_quadratic_extrapolation_weights(*z_ifc[:, :4].T), axis=1)

    # coeff_dwdz (icon4py _compute_coeff_dwdz)
    c1 = np.zeros((nC, nlev))
    c2 = np.zeros((nC, nlev))
    den = z_ifc[:, :nlev - 1] - z_ifc[:, 2:]
    c1[:, 1:] = ddqz_full[:, 1:] / ddqz_full[:, :-1] / den
    c2[:, 1:] = ddqz_full[:, :-1] / ddqz_full[:, 1:] / den

    # terrain slopes
    inv_dual = np.asarray(grid.inv_dual_edge_length)
    ddxn_half = inv_dual[:, None] * (z_ifc[e2c[:, 1]] - z_ifc[e2c[:, 0]])
    v2c = np.asarray(grid.v2c)
    c_intp = np.asarray(grid.c_intp)
    # c_intp rows sum to 1 - O(h^2) here (planar kites over the spherical dual
    # area): interpolating z_ifc with them would put spurious tangential slopes
    # (~z * 6e-4) on any horizontal surface, so the weights are renormalised
    # for this metric (identical to icon4py when the rows sum to 1)
    # (applied to departures from vct_a, so flat ground is exactly slope-free)
    c_intp_n = c_intp / np.sum(c_intp, axis=1, keepdims=True)
    dz_ifc = z_ifc - vct_a[None, :]
    z_ifv = vct_a[None, :] + np.sum(c_intp_n[:, :, None] * dz_ifc[np.maximum(v2c, 0)], axis=1)
    e2v = np.asarray(grid.e2v)
    tor = np.asarray(grid.tangent_orientation) * np.asarray(grid.inv_primal_edge_length)
    ddxt_half = tor[:, None] * (z_ifv[e2v[:, 1]] - z_ifv[e2v[:, 0]])
    ddxn_full = 0.5 * (ddxn_half[:, :-1] + ddxn_half[:, 1:])
    ddxt_full = 0.5 * (ddxt_half[:, :-1] + ddxt_half[:, 1:])

    # reference atmosphere (icon4py reference_atmosphere.py)
    denom = t0sl - del_t

    def p_ref_z(zz):
        return p0sl * np.exp(-g / rd * h_scal / denom
                             * np.log((np.exp(zz / h_scal) * denom + del_t) / t0sl))

    def t_ref_z(zz):
        return denom + del_t * np.exp(-zz / h_scal)

    aux = p_ref_z(z_mc)
    exner_ref_mc = (aux / p0ref) ** (rd / cpd)
    tmp = t_ref_z(z_mc)
    rho_ref_mc = aux / (rd * tmp)
    theta_ref_mc = tmp / exner_ref_mc
    theta_ref_ic = t_ref_z(z_ifc) / (p_ref_z(z_ifc) / p0ref) ** (rd / cpd)
    d_exner_dz_ref_ic = -buoyancy_coefficient(theta_ref_ic) / cpd
    z_me = to_edge(z_mc)
    aux_e = p_ref_z(z_me)
    tmp_e = t_ref_z(z_me)
    rho_ref_me = aux_e / (rd * tmp_e)
    theta_ref_me = tmp_e / (aux_e / p0ref) ** (rd / cpd)
    inv_full = 1.0 / ddqz_full
    fac1 = -g / (cpd * theta_ref_mc ** 2) * inv_full
    fac2 = (2.0 * g / (cpd * theta_ref_mc ** 3)
            * (g / cpd - del_t / h_scal * np.exp(-z_mc / h_scal)) / exner_ref_mc)

    # exner_exfac (icon4py _compute_maxslp_maxhgtd + _compute_exner_exfac)
    c2e = np.asarray(grid.c2e)
    dual = np.asarray(grid.dual_edge_length)
    maxslp = np.max(np.abs(ddxn_full)[c2e], axis=1)
    maxhgtd = np.max(np.abs(ddxn_full * dual[:, None])[c2e], axis=1)
    exfac = mcfg.exner_expol * np.minimum(1.0 - (4.0 * maxslp) ** 2, 1.0 - (0.002 * maxhgtd) ** 2)
    exfac = np.maximum(0.0, exfac)
    exfac = np.where(maxslp > 1.5, np.maximum(-1.0 / 6.0, 1.0 / 9.0 * (1.5 - maxslp)), exfac)

    # vwind_impl_wgt (icon4py compute_exner_w_implicit_weight_parameter)
    factor = max(mcfg.vwind_offctr, 0.75)
    zn = np.abs(ddxn_half[:, nlev][c2e])
    zt = np.abs(ddxt_half[:, nlev][c2e])
    maxslope = 0.425 * np.max(np.concatenate([zn, zt], axis=1), axis=1) ** 0.75
    diff = np.minimum(0.25, 0.00025 * (np.max(np.abs(zn * dual[c2e]), axis=1) - 250.0))
    offctr = np.minimum(factor, np.maximum(mcfg.vwind_offctr, np.maximum(maxslope, diff)))
    vwind = 0.5 + offctr
    zdiff2 = (z_ifc[:, :nlev] - z_ifc[:, 1:]) / (vct_a[:nlev] - vct_a[1:])
    for jk in range(max(0, nlev - 9), nlev):
        sel = zdiff2[:, jk] < 0.6
        vwind = np.where(sel, np.maximum(1.2 - zdiff2[:, jk], vwind), vwind)

    # Rayleigh damping (Klemp 2008; icon4py _compute_rayleigh_w, type 2)
    vct_a_1 = vct_a[0]
    rw = mcfg.rayleigh_coeff * (1.0 - np.tanh(3.8 * (vct_a_1 - vct_a)
                                              / max(1e-6, vct_a_1 - vcfg.rayleigh_damping_height)))
    rw = np.where(np.arange(nlev + 1) <= nrdmax, rw, 0.0)

    # pressure-gradient metrics: flat_idx_max, nflat_gradp, zdiff_gradp, pg_exdist
    k_lev = np.arange(nlev)
    zi0, zi1 = z_ifc[e2c[:, 0]], z_ifc[e2c[:, 1]]
    flat_hit = ((z_me <= zi0[:, :-1]) & (z_me >= zi0[:, 1:])
                & (z_me <= zi1[:, :-1]) & (z_me >= zi1[:, 1:]))
    flat_idx = np.max(np.where(flat_hit, k_lev[None, :], 0), axis=1)
    nflat_gradp = int(np.min(flat_idx))
    z_mc_e = z_mc[e2c]                                     # (nE, 2, nlev)
    z_ifc_e = z_ifc[e2c]                                   # (nE, 2, nlev+1)
    zdiff = z_me[:, None, :] - z_mc_e
    vidx = np.broadcast_to(k_lev, (e2c.shape[0], 2, nlev)).copy()
    lower = flat_idx[:, None, None]
    below = k_lev[None, None, :] > lower
    lev = _first_bracketing_level(z_ifc_e, z_me[:, None, :], lower, nlev)
    vidx = np.where(below, lev, vidx)
    zdiff = np.where(below, z_me[:, None, :] - np.take_along_axis(z_mc_e, lev, axis=2), zdiff)
    z_aux2 = np.maximum(topo[e2c[:, 0]], topo[e2c[:, 1]]) - _EXTRAPOL_DIST
    lev2 = _first_bracketing_level(z_ifc_e, z_aux2[:, None, None], lower, nlev)
    m2 = below & (z_me[:, None, :] < z_aux2[:, None, None])
    vidx = np.where(m2, lev2, vidx)
    zdiff = np.where(m2, z_aux2[:, None, None] - np.take_along_axis(z_mc_e, lev2, axis=2), zdiff)
    pg_exdist = np.where((k_lev[None, :] >= flat_idx[:, None] + 1) & (z_me < z_aux2[:, None]),
                         z_me - z_aux2[:, None], 0.0)

    # divergence damping and Smagorinsky profiles
    enh_dd = en_smag_fac_for_zero_nshift(vct_a, mcfg.divdamp_fac, mcfg.divdamp_fac2,
                                         mcfg.divdamp_fac3, mcfg.divdamp_fac4, mcfg.divdamp_z,
                                         mcfg.divdamp_z2, mcfg.divdamp_z3, mcfg.divdamp_z4)
    enh_sm = en_smag_fac_for_zero_nshift(vct_a, mcfg.smag_fac, mcfg.smag_fac2, mcfg.smag_fac3,
                                         mcfg.smag_fac4, mcfg.smag_z, mcfg.smag_z2, mcfg.smag_z3,
                                         mcfg.smag_z4)
    # nabla2 factor for w in the upper damping zone (icon4py init_nabla2_factor_in_upper_damping_zone)
    n2w = np.zeros(nlev + 1)
    if nrdmax >= 1:
        kk = np.arange(1, nrdmax + 1)
        n2w[kk] = 1.0 / 12.0 * ((vct_a[kk] - vct_a[nrdmax + 1]) / (vct_a[1] - vct_a[nrdmax + 1])) ** 4

    # truly horizontal temperature diffusion over steep terrain (compute_diffusion_metrics)
    c2e2c = np.asarray(grid.c2e2c)
    c_bln = np.asarray(grid.c_bln_avg)
    c2e2co = np.asarray(grid.c2e2co)
    maxslp_avg = np.sum(maxslp[c2e2co] * c_bln[:, :, None], axis=1)
    maxhgtd_avg = np.sum(maxhgtd[c2e2co] * c_bln[:, :, None], axis=1)
    zd_diffcoef = np.zeros((nC, nlev))
    zd_intcoef = np.zeros((nC, 3, nlev))
    zd_vidx = np.broadcast_to(k_lev, (nC, 3, nlev)).copy()
    max_nbhgt = np.max(z_mc[c2e2c, nlev - 1], axis=1)
    cond1 = (maxslp_avg >= mcfg.thslp_zdiffu) | (maxhgtd_avg >= mcfg.thhgtd_zdiffu)
    cell_mask = np.repeat(cond1[:, nlev - 1:nlev], nlev, axis=1)
    above = cell_mask & (z_mc >= max_nbhgt[:, None])
    last_true = nlev - 1 - np.argmax(above[:, ::-1], axis=1)
    kend = np.where(above.any(axis=1), last_true + 1, 0)
    kstart = np.argmax(cond1, axis=1)
    kstart = np.where(kstart > kend, nlev, kstart)
    valid = kend > kstart
    if valid.any():
        rng = (k_lev[None, :] >= kstart[:, None]) & (k_lev[None, :] < kend[:, None]) & valid[:, None]
        var = np.maximum(np.sqrt(np.maximum(0.0, maxslp_avg - mcfg.thslp_zdiffu)) / 250.0,
                         2.0e-4 * np.sqrt(np.maximum(0.0, maxhgtd_avg - mcfg.thhgtd_zdiffu)))
        zd_diffcoef = np.where(rng, np.minimum(0.002, var), 0.0)
        for j in range(3):
            zn_ = z_mc[c2e2c[:, j]]                         # neighbour column (nC, nlev)
            # first neighbour level whose height is <= own height (searchsorted
            # on the descending column, side='right'), clipped to [0, nlev-2]
            idx = np.sum(-zn_[:, None, :] <= -z_mc[:, :, None], axis=2) - 1
            vo = np.clip(idx, 0, nlev - 2)
            up = np.take_along_axis(zn_, vo, axis=1)
            lo = np.take_along_axis(zn_, vo + 1, axis=1)
            zd_intcoef[:, j, :] = np.where(rng, (z_mc - lo) / (up - lo), 0.0)
            zd_vidx[:, j, :] = np.where(rng, vo, k_lev[None, :])

    f64 = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
    return ICONMetrics(
        nlev=nlev, nflatlev=nflatlev, nflat_gradp=nflat_gradp, nrdmax=nrdmax,
        divdamp_fac=mcfg.divdamp_fac,
        vct_a=f64(vct_a), z_ifc=f64(z_ifc), z_mc=f64(z_mc),
        ddqz_z_full=f64(ddqz_full), inv_ddqz_z_full=f64(inv_full), ddqz_z_half=f64(ddqz_half),
        ddqz_z_full_e=f64(to_edge(ddqz_full)),
        wgtfac_c=f64(wf), wgtfac_e=f64(to_edge(wf)),
        wgtfacq_c=f64(wq_c), wgtfacq_e=f64(to_edge(wq_c)),
        wgtfacq1_c=f64(wq1_c), wgtfacq1_e=f64(to_edge(wq1_c)),
        coeff1_dwdz=f64(c1), coeff2_dwdz=f64(c2),
        ddxn_z_full=f64(ddxn_full), ddxt_z_full=f64(ddxt_full),
        theta_ref_mc=f64(theta_ref_mc), exner_ref_mc=f64(exner_ref_mc), rho_ref_mc=f64(rho_ref_mc),
        theta_ref_ic=f64(theta_ref_ic), d_exner_dz_ref_ic=f64(d_exner_dz_ref_ic),
        rho_ref_me=f64(rho_ref_me), theta_ref_me=f64(theta_ref_me),
        d2dexdz2_fac1_mc=f64(fac1), d2dexdz2_fac2_mc=f64(fac2),
        exner_exfac=f64(exfac), vwind_impl_wgt=f64(vwind), rayleigh_w=f64(rw),
        zdiff_gradp=f64(zdiff), vertidx_gradp=jnp.asarray(vidx, jnp.int32),
        pg_exdist=f64(pg_exdist), enh_divdamp_fac=f64(enh_dd), enh_smag_fac=f64(enh_sm),
        diff_multfac_n2w=f64(n2w), zd_diffcoef=f64(zd_diffcoef), zd_intcoef=f64(zd_intcoef),
        zd_vertidx=jnp.asarray(zd_vidx, jnp.int32), topography=f64(topo),
    )
