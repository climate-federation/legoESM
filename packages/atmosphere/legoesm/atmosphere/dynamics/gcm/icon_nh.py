# Derived from ICON4Py (https://github.com/C2SM/icon4py)
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss. All rights reserved.
# Used under the BSD-3-Clause license; the full notice, conditions and
# disclaimer are in ICON4PY_LICENSE in this directory.
"""ICON nonhydrostatic dynamical core (ICON-NH) in pure JAX.

Port of the ICON dynamical core (Zaengl, Reinert, Ripodas & Baldauf 2015,
QJRMS 141, 563-579; operators Wan et al. 2013, GMD 6, 735-763), stencil by
stencil from the icon4py reference implementation (C2SM, BSD-3, read-only;
``model/atmosphere/dycore`` and ``model/atmosphere/diffusion``).  No gt4py /
icon4py dependency: every stencil is a gather over :class:`ICONGrid` arrays.

Prognostics on the triangular C-grid: ``vn`` (edges, full levels), ``w`` (cells,
half levels, ``w[:, 0] = 0`` at the rigid lid), ``rho``, ``exner``, ``theta_v``
(cells, full levels).  Height-based SLEVE coordinate (``icon_nh_metrics``).

One model step = ``ndyn_substeps`` (ICON default 5) predictor-corrector
substeps of ``solve_nonhydro`` followed by ONE call of the horizontal diffusion
with the full step ``dt`` (``mo_nh_stepping``):

* predictor: velocity advection (first substep only, ``itime_scheme = 4``;
  later substeps reuse the previous corrector tendency), Exner time
  extrapolation, Miura 2nd-order upwind ``rho``/``theta_v`` at edges,
  Taylor-hydro pressure gradient on z-levels (``igradp_method = 3``),
  vertically implicit solve for ``w`` / ``rho`` / ``exner`` with Klemp (2008)
  Rayleigh damping of ``w``;
* corrector: velocity advection with the predicted winds, time-averaged
  ``rho``/``theta_v`` at half levels, divergence damping (4th order, 3-D,
  ``divdamp_order = 24`` with the 2nd-order factor 0 as in ICON test-case
  mode), implicit solve again;
* diffusion (``hdiff_order = 5``): Smagorinsky + 4th-order background on
  ``vn`` (diamond-vertex stencil from RBF vertex winds), 4th-order on ``w``
  plus 2nd order in the upper damping layer, Smagorinsky heterogeneous
  temperature diffusion with cold-pool enhancement and truly-horizontal
  z-diffusion over steep terrain.

Option set: exactly the one icon4py validates (``itime_scheme = 4``,
``iadv_rhotheta = 2``, ``igradp_method = 3``, ``rayleigh_type = 2``,
``divdamp_order = 24``, ``divdamp_type = 3``, ``extra_diffu = True``,
``hdiff_order = 5``); other values are not implemented and are refused.

MASS: the ``rho`` update is flux form; the horizontal mass flux
``rho_e * vn_avg * dz_e`` enters the two cells of an edge with opposite signs
(``geofac_div * area`` antisymmetric) and the vertical mass flux vanishes at the
lid (``w = 0``) and at the surface (ICON never sets ``rho_ic`` at the surface
half level, so the surface flux ``rho_ic * w`` is identically zero although
``w_sfc = w_concorr`` over terrain).  Total dry mass is conserved to round-off.

ENERGY: ICON-NH is not designed to conserve total energy (off-centred implicit
solve, divergence damping, diffusion, Exner extrapolation); the drift is
measured and attributed by the conservation tests, not forced.

RULE 5 switches (traced-state branches of the reference) are smooth by default
with a width field in :class:`ICONNHConfig`; width ``0`` reproduces the
reference exactly (see ``docs/icon_nh.md``, KNOWN DIFFERENCES).

KNOWN DIFFERENCES (also in ``docs/icon_nh.md``): legoESM constants
(``R_d = 287.05``, ``g = 9.80616``) instead of ICON's 287.04 / 9.80665;
SCVT-dual mesh instead of a spring-optimised ICON grid; no physics coupling,
IAU, nesting/limited area, or tracer transport in this core (prep-adv fluxes
are returned for a consistent tracer scheme); single device only.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core import operators_icon as op
from legoesm.core.conservation import (
    column_angular_momentum,
    log_mean_pressure,
    order_free_sum,
    return_angular_momentum,
)
from legoesm.core.precision import match_leaf_dtypes, round_to
from legoesm.core.smooth import (
    smooth_max_c1,
    smooth_min_c1,
    smoothstep_cubic,
    sqrt_c1,
    validate_smoothing_width,
)

# --- ICON fixed numerical constants (icon4py VerticalCflConstants / diffusion) ---
_W_LIMIT = 0.65            # vertical CFL at which extra diffusion starts
_W_MAX = 0.85              # vertical CFL clip
_EXTRA_DIFFUSION_SCALING = 0.05 / (_W_MAX - _W_LIMIT)
_THRESH_TDIFF = -5.0       # cold-pool threshold [K]
_COLD_POOL_COEF = 5.0e-4   # enhanced-diffusion coefficient per K


class ICONNHConfig(NamedTuple):
    """ICON ``nonhydrostatic_nml`` / ``diffusion_nml`` subset (icon4py defaults).

    The fixed option set (see module docstring) is not configurable.  The
    ``*_width`` fields are the RULE 5 smoothing widths of traced-state switches
    (0 = ICON's hard switch)."""

    ndyn_substeps: int = 5
    rhotheta_offctr: float = -0.1
    veladv_offctr: float = 0.25
    second_order_divdamp_factor: float = 0.0   # divdamp_fac_o2 (0: ltestcase / after spinup)
    apply_diffusion: bool = True
    hdiff_efdt_ratio: float = 36.0
    hdiff_w_efdt_ratio: float = 15.0
    apply_zdiffusion_t: bool = True
    # legoESM ADDITION (not in ICON): every cell keeps a flux-form budget of
    # total energy, in each dynamics substep (:func:`close_energy`) and in the
    # diffusion (:func:`diffused_heat`), so the total is conserved to rounding.
    # False is reference ICON, which loses 7e-6 of it per day (JW wave, level 3).
    conserve_energy: bool = True
    # RULE 5 smoothing widths (0 = reference hard switch)
    upwind_width: float = 1e-3            # [m/s]  Miura upwind side
    cfl_width: float = 0.01               # [-]    vertical CFL clip / extra diffusion
    smag_width: float = 1e-5              # [-]    Smagorinsky limiter
    coldpool_width: float = 0.1           # [K]    cold-pool thresholds
    coldpool_max_width: float = 1e-5      # [-]    max(kh, enhanced)
    # legoESM ADDITION: the axial angular momentum the step lost or made beyond
    # the mountain torque returns as a uniform rotation (FV3's ``consv_am``;
    # :func:`close_momentum`).  False is reference ICON.
    conserve_momentum: bool = True


def validate_icon_nh_config(cfg: ICONNHConfig) -> None:
    """Static checks (raise on illegal values)."""
    if not (isinstance(cfg.ndyn_substeps, int) and cfg.ndyn_substeps >= 1):
        raise ValueError(f"ndyn_substeps must be a positive int, got {cfg.ndyn_substeps!r}")
    for name in ("upwind_width", "cfl_width", "smag_width", "coldpool_width",
                 "coldpool_max_width"):
        validate_smoothing_width(name, getattr(cfg, name))
    if cfg.second_order_divdamp_factor < 0:
        raise ValueError("second_order_divdamp_factor must be >= 0")


class ICONNHState(NamedTuple):
    """ICON-NH prognostic state plus the time-level memory ICON carries.

    ``exner_pr``: ``exner - exner_ref`` of the previous substep (Exner time
    extrapolation).  ``ddt_w_adv``: last corrector advective ``w`` tendency
    (reused by the next step's first predictor, ``itime_scheme = 4``).
    ``initial``: 1.0 before the first step (the first predictor then computes
    its own ``w`` advection), 0.0 afterwards.  ``heat_lo``: heat that ``theta_v``
    and ``exner`` could not hold yet, in single precision only: what the energy
    closure returns is often below half their last digit and of one sign."""

    vn: jax.Array        # (nE, nlev)
    w: jax.Array         # (nC, nlev+1)
    rho: jax.Array       # (nC, nlev)
    exner: jax.Array     # (nC, nlev)
    theta_v: jax.Array   # (nC, nlev)
    exner_pr: jax.Array  # (nC, nlev)
    ddt_w_adv: jax.Array  # (nC, nlev+1)
    initial: jax.Array   # scalar
    tracers: jax.Array | None = None      # (nC, nlev, ntr) mixing ratios [kg/kg]
    marchuk_even: jax.Array | None = None  # scalar 0/1: tracer splitting order
    heat_lo: jax.Array | None = None      # (nC, nlev) [J/kg]


class ICONPrepAdv(NamedTuple):
    """Substep-averaged fluxes for a mass-consistent tracer transport."""

    vn_traj: jax.Array       # (nE, nlev)
    mass_flx_me: jax.Array   # (nE, nlev)  [kg m-1 s-1] (times dz: rho vn dz)
    mass_flx_ic: jax.Array   # (nC, nlev+1) [kg m-2 s-1]


def make_state(vn, w, rho, exner, theta_v, metrics, tracers=None) -> ICONNHState:
    """Initial :class:`ICONNHState` (ICON init: ``exner_pr = exner - exner_ref``;
    ICON's tracer splitting starts horizontal-first, ``marchuk_even = 0``)."""
    return ICONNHState(vn=vn, w=w, rho=rho, exner=exner, theta_v=theta_v,
                       exner_pr=exner - metrics.exner_ref_mc,
                       ddt_w_adv=jnp.zeros_like(w), initial=jnp.asarray(1.0, rho.dtype),
                       tracers=tracers,
                       marchuk_even=None if tracers is None else jnp.asarray(0.0, rho.dtype),
                       heat_lo=jnp.zeros_like(theta_v) if theta_v.dtype == jnp.float32 else None)


# =========================================================================== #
# small helpers
# =========================================================================== #

def _col(x, f):
    """(n,) -> broadcast against (n, k)."""
    return x.reshape((-1,) + (1,) * (f.ndim - 1)).astype(f.dtype)


def _step(x, width, strict=False):
    """C1 Heaviside; width 0 is the reference hard switch ``x >= 0`` (or
    ``x > 0`` when ``strict``, preserving the reference tie-break)."""
    if width == 0:
        return ((x > 0) if strict else (x >= 0)).astype(x.dtype)
    return smoothstep_cubic(x / width + 0.5)


def _clip(x, lo, hi, width):
    return smooth_min_c1(smooth_max_c1(x, lo, width), hi, width)


def interp_half(x, wgt):
    """Full -> interior half levels 1..nlev-1 (icon4py
    ``_interpolate_to_half_levels``): ``wgt * x[k] + (1 - wgt) * x[k-1]``."""
    return wgt[:, 1:-1] * x[:, 1:] + (1.0 - wgt[:, 1:-1]) * x[:, :-1]


def extrap_surface(x, wq):
    """Quadratic extrapolation to the surface half level from the 3 lowest
    full levels (icon4py ``_extrapolate_quadratically_to_surface``)."""
    return wq[:, 0] * x[:, -1] + wq[:, 1] * x[:, -2] + wq[:, 2] * x[:, -3]


def _half(top, interior, bottom):
    return jnp.concatenate([top[:, None], interior, bottom[:, None]], axis=1)


def _mask_from(k0, n, like):
    """(n,) float mask, 1 for k >= k0."""
    return (jnp.arange(n) >= k0).astype(like.dtype)


def _mask_range(k0, k1, n, like):
    k = jnp.arange(n)
    return ((k >= k0) & (k < k1)).astype(like.dtype)


# =========================================================================== #
# velocity advection (icon4py velocity_advection_*.py)
# =========================================================================== #

def diagnostics_from_vn(vn, grid, m, nflatlev):
    """vt, kinetic energy, vn_ie (incl. lid and surface), vt_ie, w_concorr_me."""
    vt = op.tangential_wind(vn, grid)
    kin = 0.5 * (vn * vn + vt * vt)
    vn_ie = _half(vn[:, 0], interp_half(vn, m.wgtfac_e), extrap_surface(vn, m.wgtfacq_e))
    vt_ie = _half(vt[:, 0], interp_half(vt, m.wgtfac_e), jnp.zeros_like(vt[:, 0]))
    wcc_me = (vn * m.ddxn_z_full + vt * m.ddxt_z_full) * _mask_from(nflatlev, vn.shape[1], vn)
    return vt, kin, vn_ie, vt_ie, wcc_me


def _is_static_int(x) -> bool:
    """True when ``x`` is a concrete Python/NumPy integer (not a JAX tracer)."""
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def w_concorr_cells(wcc_me, grid, m, nflatlev):
    """Contravariant correction at cell half levels (icon4py
    ``_interpolate_contravariant_correction_from_edges_..._half_levels``):
    nonzero for ``k >= nflatlev + 1``; surface by quadratic extrapolation."""
    nlev = wcc_me.shape[1]
    if _is_static_int(nflatlev):
        k0 = max(0, min(int(nflatlev), nlev - 3))
        if k0 > 0:
            wcc_hi = op.edge_to_cell(wcc_me[:, k0:], grid)
            wcc_mc = jnp.concatenate(
                [jnp.zeros((grid.n_cells, k0), wcc_hi.dtype), wcc_hi], axis=1)
        else:
            wcc_mc = op.edge_to_cell(wcc_me, grid)
    else:
        wcc_mc = op.edge_to_cell(wcc_me, grid)
    inner = interp_half(wcc_mc, m.wgtfac_c) * _mask_from(nflatlev + 1, nlev + 1, wcc_mc)[1:-1]
    return _half(jnp.zeros_like(wcc_mc[:, 0]), inner, extrap_surface(wcc_mc, m.wgtfacq_c))


def w_advection(w, wcc_c, vn_ie, vt_ie, grid, m, dt, cfg: ICONNHConfig):
    """(ddt_w_adv on half levels, clipped contravariant w on full levels).

    icon4py ``_compute_advection_in_vertical_momentum``."""
    nlev = m.nlev
    nrdmax = m.nrdmax
    static_nrd = _is_static_int(nrdmax)
    k_lo = max(2, int(nrdmax) - 2) if static_nrd else jnp.maximum(2, nrdmax - 2)
    k_hi = nlev - 3
    w_con = w - wcc_c
    k = jnp.arange(nlev + 1)
    in_cfl = ((k >= k_lo) & (k < k_hi)).astype(w.dtype)
    cfl_s = w_con * dt / m.ddqz_z_half
    # clip in CFL units; adding the (exactly zero when unclipped) excess keeps
    # unclipped values bit-identical to the reference
    w_clip = w_con + (_clip(cfl_s, -_W_MAX, _W_MAX, cfg.cfl_width) - cfl_s) * m.ddqz_z_half / dt
    w_con = in_cfl * w_clip + (1.0 - in_cfl) * w_con
    # vertical advection, interior half levels 1..nlev-1
    c1 = m.coeff1_dwdz[:, 1:]
    c2 = m.coeff2_dwdz[:, 1:]
    wi = w[:, 1:-1]
    vadv = -w_con[:, 1:-1] * (w[:, :-2] * c1 - w[:, 2:] * c2 + wi * (c2 - c1))
    # horizontal advection at edges -> cells (interior half levels 1..nlev-1 only)
    w_v = op.cell_to_vertex(wi, grid)
    e2c, e2v = grid.e2c, grid.e2v
    vn_i = vn_ie[:, 1:-1]
    vt_i = vt_ie[:, 1:-1]
    hadv_e = (vn_i * _col(grid.inv_dual_edge_length, vn_i) * (wi[e2c[:, 0]] - wi[e2c[:, 1]])
              + vt_i * _col(grid.inv_primal_edge_length * grid.tangent_orientation, vt_i)
              * (w_v[e2v[:, 0]] - w_v[e2v[:, 1]]))
    hadv = op.edge_to_cell(hadv_e, grid)
    # extra diffusion where |cfl| > W_LIMIT (active only on [k_lo, k_hi))
    if static_nrd:
        if k_lo < k_hi:
            cfl_act = jnp.abs(w_con[:, k_lo:k_hi]) * dt / m.ddqz_z_half[:, k_lo:k_hi]
            ramp = _clip(cfl_act - _W_LIMIT, 0.0, _W_MAX - _W_LIMIT, cfg.cfl_width)
            difcoef = (_EXTRA_DIFFUSION_SCALING / dt) * ramp
            extra_act = difcoef * _col(grid.cell_area, w) * op.nabla2_cell(w[:, k_lo:k_hi], grid)
            ddt = vadv + hadv
            ddt = ddt.at[:, k_lo - 1:k_hi - 1].add(extra_act)
        else:
            ddt = vadv + hadv
    else:
        cfl = jnp.abs(w_con) * dt / m.ddqz_z_half
        ramp = _clip(cfl - _W_LIMIT, 0.0, _W_MAX - _W_LIMIT, cfg.cfl_width)
        difcoef = (_EXTRA_DIFFUSION_SCALING / dt) * ramp * in_cfl
        extra = difcoef * _col(grid.cell_area, w) * op.nabla2_cell(w, grid)
        ddt = vadv + hadv + extra[:, 1:-1]
    z = jnp.zeros_like(w[:, 0])
    ddt_w = _half(z, ddt, z)
    w_con_full = jnp.concatenate([0.5 * (w_con[:, :nlev - 1] + w_con[:, 1:nlev]),
                                  0.5 * w_con[:, nlev - 1:nlev]], axis=1)
    return ddt_w, w_con_full


def vn_advection(vn, vt, kin, vn_ie, w_con_full, grid, m, dt, cfg: ICONNHConfig,
                 *, _graddiv_vn=None, _kin_c=None):
    """Advective vn tendency (icon4py ``_compute_advection_in_horizontal_momentum``,
    extra diffusion on)."""
    nlev = m.nlev
    zeta = op.curl(vn, grid)
    kin_c = op.edge_to_cell(kin, grid) if _kin_c is None else _kin_c
    e2c, e2v = grid.e2c, grid.e2v
    cg0 = _col(grid.coeff_gradekin[:, 0], vn)
    cg1 = _col(grid.coeff_gradekin[:, 1], vn)
    horiz = kin * (cg0 - cg1) + cg1 * kin_c[e2c[:, 1]] - cg0 * kin_c[e2c[:, 0]]
    w_e = op.cell_to_edge(w_con_full, grid)
    vert = w_e * (vn_ie[:, :-1] - vn_ie[:, 1:]) / m.ddqz_z_full_e
    cor = vt * (_col(grid.f_e, vn) + 0.5 * (zeta[e2v[:, 0]] + zeta[e2v[:, 1]]))
    ddt = -(horiz + vert + cor)
    k = jnp.arange(nlev)
    in_rng = ((k >= max(2, m.nrdmax - 2)) & (k < nlev - 4)).astype(vn.dtype)
    cfl_e = jnp.abs(w_e) * dt / m.ddqz_z_full_e
    ramp = _clip(cfl_e - _W_LIMIT, 0.0, _W_MAX - _W_LIMIT, cfg.cfl_width)
    difcoef = (_EXTRA_DIFFUSION_SCALING / dt) * ramp * in_rng
    gradvort = _col(grid.tangent_orientation * grid.inv_primal_edge_length, vn) * (
        zeta[e2v[:, 1]] - zeta[e2v[:, 0]])
    gd_vn = op.graddiv(vn, grid) if _graddiv_vn is None else _graddiv_vn
    extra = difcoef * _col(grid.edge_area, vn) * (gd_vn + gradvort)
    return ddt + extra


# =========================================================================== #
# predictor / corrector building blocks (icon4py solve_nonhydro stencils)
# =========================================================================== #

def miura_rho_theta_e(vn, vt, rho_pr, th_pr, grid, m, dt, width):
    """Miura 2nd-order upwind rho / theta_v at edges (icon4py
    ``_compute_horizontal_advection_of_rho_and_theta``)."""
    if rho_pr.dtype == th_pr.dtype:
        nlev = rho_pr.shape[1]
        gx_both, gy_both = op.grad_green_gauss(jnp.concatenate([rho_pr, th_pr], axis=1), grid)
        gr_x, gt_x = gx_both[:, :nlev], gx_both[:, nlev:]
        gr_y, gt_y = gy_both[:, :nlev], gy_both[:, nlev:]
    else:
        gr_x, gr_y = op.grad_green_gauss(rho_pr, grid)
        gt_x, gt_y = op.grad_green_gauss(th_pr, grid)
    half = 0.5 * dt
    out = []
    for side in (0, 1):
        c = grid.e2c[:, side]
        px = _col(grid.pos_on_tplane_e_x[:, side], vn)
        py = _col(grid.pos_on_tplane_e_y[:, side], vn)
        d1 = -(vn * half + px)
        d2 = -(vt * half + py)
        b1 = d1 * _col(grid.primal_normal_cell_x[:, side], vn) + d2 * _col(
            grid.dual_normal_cell_x[:, side], vn)
        b2 = d1 * _col(grid.primal_normal_cell_y[:, side], vn) + d2 * _col(
            grid.dual_normal_cell_y[:, side], vn)
        rho_e = m.rho_ref_me + rho_pr[c] + b1 * gr_x[c] + b2 * gr_y[c]
        th_e = m.theta_ref_me + th_pr[c] + b1 * gt_x[c] + b2 * gt_y[c]
        out.append((rho_e, th_e))
    s = _step(vn, width)       # 1 -> upwind cell is e2c[0]
    return s * out[0][0] + (1 - s) * out[1][0], s * out[0][1] + (1 - s) * out[1][1]


def _at_levels(f_c, cells, levels):
    """f_c[cells[e, j], levels[e, j, k]] for an (nE, 2, nlev) level-index table."""
    return f_c[cells[:, :, None], levels]


def pressure_gradient(ex_pr, ddz_ex, d2dz2_ex, z_hydro_corr, grid, m):
    """Horizontal gradient of the extrapolated perturbation Exner (icon4py
    ``_compute_horizontal_pressure_gradient``, igradp_method = 3)."""
    nlev = m.nlev
    e2c = grid.e2c
    inv = _col(grid.inv_dual_edge_length, ex_pr)
    if _is_static_int(m.nflatlev) and _is_static_int(m.nflat_gradp):
        k_flat = max(0, min(int(m.nflatlev), nlev))
        k_multi = max(k_flat, min(int(m.nflat_gradp) + 1, nlev))
        parts = []
        if k_multi > 0:
            ex0 = ex_pr[:, :k_multi]
            flat = inv * (ex0[e2c[:, 1]] - ex0[e2c[:, 0]])
            if k_flat > 0:
                parts.append(flat[:, :k_flat])
            if k_multi > k_flat:
                nonflat = (flat[:, k_flat:]
                           - m.ddxn_z_full[:, k_flat:k_multi]
                           * op.cell_to_edge(ddz_ex[:, k_flat:k_multi], grid))
                parts.append(nonflat)
        if k_multi < nlev:
            lv = m.vertidx_gradp[:, :, k_multi:]
            zd = m.zdiff_gradp[:, :, k_multi:]
            ex = _at_levels(ex_pr, e2c, lv)
            d1 = _at_levels(ddz_ex, e2c, lv)
            d2 = _at_levels(d2dz2_ex, e2c, lv)
            tay = ex + zd * (d1 + zd * d2)
            parts.append(inv * (tay[:, 1] - tay[:, 0]))
        g = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    else:
        flat = inv * (ex_pr[e2c[:, 1]] - ex_pr[e2c[:, 0]])
        nonflat = flat - m.ddxn_z_full * op.cell_to_edge(ddz_ex, grid)
        lv = m.vertidx_gradp
        zd = m.zdiff_gradp
        ex = _at_levels(ex_pr, e2c, lv)
        d1 = _at_levels(ddz_ex, e2c, lv)
        d2 = _at_levels(d2dz2_ex, e2c, lv)
        tay = ex + zd * (d1 + zd * d2)
        multi = inv * (tay[:, 1] - tay[:, 0])
        k = jnp.arange(nlev)
        is_flat = (k < m.nflatlev).astype(flat.dtype)
        is_multi = (k >= m.nflat_gradp + 1).astype(flat.dtype)
        g = is_flat * flat + (1 - is_flat) * (is_multi * multi + (1 - is_multi) * nonflat)
    return jnp.where(m.pg_exdist != 0.0, g + z_hydro_corr[:, None] * m.pg_exdist, g)


def hydrostatic_correction(theta_v, theta_v_ic, grid, m):
    """icon4py ``_compute_hydrostatic_correction_term`` on the lowest level."""
    e2c = grid.e2c
    lv = m.vertidx_gradp[:, :, -1]                 # (nE, 2)
    zd = m.zdiff_gradp[:, :, -1]
    th = theta_v[e2c, lv]
    tic = theta_v_ic[e2c, lv]
    tic1 = theta_v_ic[e2c, lv + 1]
    inv = m.inv_ddqz_z_full[e2c, lv]
    zt = th + zd * (tic - tic1) * inv
    # only edges needing downward extrapolation use the correction (static
    # mask); elsewhere a safe denominator keeps the value and its gradient finite
    active = jnp.any(m.pg_exdist != 0.0, axis=1)
    den = jnp.where(active, (zt[:, 0] + zt[:, 1]) ** 2, 1.0)
    return jnp.where(active, constants.g / constants.c_pd * grid.inv_dual_edge_length
                     * (zt[:, 1] - zt[:, 0]) * 4.0 / den, 0.0)


def implicit_solve(w_now, rho_now, exner_now, theta_now, exner_pr, w_expl, wcc_c,
                   rho_ic, theta_v_ic, mass_fl, theta_fl, grid, m, dt, rayleigh_fac):
    """Vertically implicit w / rho / exner solve (icon4py
    ``_vertically_implicit_solver_at_*_step``).  Returns new
    (w, rho, exner, theta_v) and the explicit vertical mass flux ``contr``."""
    nlev = m.nlev
    rd, cvd, cpd = constants.R_d, constants.c_vd, constants.c_pd
    impl = m.vwind_impl_wgt[:, None]
    expl = 1.0 - impl
    inv_dz = m.inv_ddqz_z_full
    if mass_fl.dtype == theta_fl.dtype:
        div_both = op.divergence(jnp.concatenate([mass_fl, theta_fl], axis=1), grid)
        div_mass, div_theta = div_both[:, :nlev], div_both[:, nlev:]
    else:
        div_mass = op.divergence(mass_fl, grid)
        div_theta = op.divergence(theta_fl, grid)
    k = jnp.arange(nlev + 1)
    inner = ((k >= 1) & (k < nlev)).astype(w_now.dtype)
    contr = rho_ic * (-wcc_c + expl * w_now) * inner
    beta = dt * rd * exner_now / (cvd * rho_now * theta_now) * inv_dz
    alpha = impl * theta_v_ic * rho_ic * (k < nlev).astype(w_now.dtype)
    rho_expl = rho_now - dt * inv_dz * (div_mass + contr[:, :-1] - contr[:, 1:])
    exner_expl = exner_pr - beta * (div_theta + theta_v_ic[:, :-1] * contr[:, :-1]
                                    - theta_v_ic[:, 1:] * contr[:, 1:])
    # tridiagonal system for w at half levels 1..nlev-1 (w[0] = 0, w[nlev] = BC)
    gamma = dt * cpd * impl * theta_v_ic / m.ddqz_z_half
    gi = gamma[:, 1:-1]
    a = -gi * beta[:, :-1] * alpha[:, :-2]
    c = -gi * beta[:, 1:] * alpha[:, 2:]
    b = 1.0 + gi * alpha[:, 1:-1] * (beta[:, :-1] + beta[:, 1:])
    d = w_expl[:, 1:-1] - gi * (exner_expl[:, :-1] - exner_expl[:, 1:])
    w_in = _thomas(a, b, c, d)
    w_new = _half(jnp.zeros_like(w_now[:, 0]), w_in, wcc_c[:, -1])
    w_new = w_new * rayleigh_fac[None, :]
    rho_ic_f = rho_ic * (k < nlev).astype(rho_ic.dtype)   # surface rho_ic is never set in ICON
    rho_new = rho_expl - impl * dt * inv_dz * (rho_ic_f[:, :-1] * w_new[:, :-1]
                                               - rho_ic_f[:, 1:] * w_new[:, 1:])
    exner_new = exner_expl + m.exner_ref_mc - beta * (alpha[:, :-1] * w_new[:, :-1]
                                                      - alpha[:, 1:] * w_new[:, 1:])
    if theta_now.dtype == jnp.float32:
        # the same as an increment: ``exner_new / exner_now - 1`` rounds the same
        # way every step, and took theta_v off the equation of state (1e-4 in 20 days)
        theta_new = theta_now + theta_now * (
            (exner_new - exner_now) / exner_now * (cvd / rd) * rho_now + (rho_now - rho_new)) / rho_new
    else:
        theta_new = rho_now * theta_now * ((exner_new / exner_now - 1.0) * (cvd / rd) + 1.0) / rho_new
    return w_new, rho_new, exner_new, theta_new, contr


def _thomas(a, b, c, d):
    """Tridiagonal solve along axis 1 (icon4py mixed-precision forward sweep +
    back substitution; ``a[:, 0]`` and ``c[:, -1]`` are not used)."""
    nlev_m1 = b.shape[1]
    unroll = min(nlev_m1, 8) if jax.default_backend() != "cpu" else 1

    def fwd(carry, x):
        q_m, d_m = carry
        a_k, b_k, c_k, d_k = x
        norm = 1.0 / (b_k + a_k * q_m)
        q = -c_k * norm
        dp = (d_k - a_k * d_m) * norm
        return (q, dp), (q, dp)
    z = jnp.zeros_like(b[:, 0])
    _, (q, dp) = jax.lax.scan(fwd, (z, z), (a.T, b.T, c.T, d.T), unroll=unroll)

    def bwd(x_p, y):
        q_k, dp_k = y
        x = dp_k + x_p * q_k
        return x, x
    _, x = jax.lax.scan(bwd, z, (q, dp), reverse=True, unroll=unroll)
    return x.T


def predictor_perturbations(state_rho, state_theta, state_exner, exner_pr_old, grid, m):
    """icon4py ``_compute_perturbed_quantities_and_interpolation`` (igradp 3)."""
    nlev = m.nlev
    ex_ex = (1.0 + m.exner_exfac) * (state_exner - m.exner_ref_mc) - m.exner_exfac * exner_pr_old
    exner_pr = state_exner - m.exner_ref_mc
    rho_pr = state_rho - m.rho_ref_mc
    th_pr = state_theta - m.theta_ref_mc
    z = jnp.zeros_like(state_rho[:, 0])
    rho_ic = _half(z, interp_half(state_rho, m.wgtfac_c), z)
    th_pr_ic = _half(z, interp_half(th_pr, m.wgtfac_c), extrap_surface(th_pr, m.wgtfacq_c))
    th_ic = _half(z, interp_half(state_theta, m.wgtfac_c),
                  m.theta_ref_ic[:, -1] + th_pr_ic[:, -1])
    expl = (1.0 - m.vwind_impl_wgt)[:, None]
    buoy_in = (expl * th_ic[:, 1:-1] * (exner_pr[:, :-1] - exner_pr[:, 1:]) / m.ddqz_z_half[:, 1:-1]
               + th_pr_ic[:, 1:-1] * m.d_exner_dz_ref_ic[:, 1:-1])
    buoy = _half(z, buoy_in, z)
    ex_ic = _half(z, interp_half(ex_ex, m.wgtfac_c), extrap_surface(ex_ex, m.wgtfacq_c))
    ddz = (ex_ic[:, :-1] - ex_ic[:, 1:]) * m.inv_ddqz_z_full * _mask_from(max(1, m.nflatlev), nlev,
                                                                          ex_ex)
    d2 = (-0.5 * ((th_pr_ic[:, :-1] - th_pr_ic[:, 1:]) * m.d2dexdz2_fac1_mc
                  + th_pr * m.d2dexdz2_fac2_mc)) * _mask_from(max(1, m.nflat_gradp), nlev, ex_ex)
    return dict(ex_ex=ex_ex, exner_pr=exner_pr, rho_pr=rho_pr, th_pr=th_pr, rho_ic=rho_ic,
                th_ic=th_ic, buoy=buoy, ddz=ddz, d2=d2)


def corrector_interpolation(w, wcc_c, rho_now, rho_new, th_now, th_new, exner_pr,
                            rho_ic_old, th_ic_old, m, dt, wgt_nnow_rth, wgt_nnew_rth):
    """icon4py ``_compute_interpolation_and_nonhydro_buoy`` (half levels 1..nlev-1;
    lid and surface values kept from the predictor)."""
    wf = m.wgtfac_c[:, 1:-1]
    back = -(w[:, 1:-1] - wcc_c[:, 1:-1]) * dt * 0.5 / m.ddqz_z_half[:, 1:-1]
    tr = wgt_nnow_rth * rho_now + wgt_nnew_rth * rho_new
    tt = wgt_nnow_rth * th_now + wgt_nnew_rth * th_new
    r, r_up = tr[:, 1:], tr[:, :-1]
    t, t_up = tt[:, 1:], tt[:, :-1]
    rho_ic = wf * r + (1 - wf) * r_up + back * (r_up - r)
    tpr = t - m.theta_ref_mc[:, 1:]
    tpr_up = t_up - m.theta_ref_mc[:, :-1]
    th_pr_ic = wf * tpr + (1 - wf) * tpr_up
    th_ic = wf * t + (1 - wf) * t_up + back * (t_up - t)
    expl = (1.0 - m.vwind_impl_wgt)[:, None]
    buoy = (expl * th_ic * (exner_pr[:, :-1] - exner_pr[:, 1:]) / m.ddqz_z_half[:, 1:-1]
            + th_pr_ic * m.d_exner_dz_ref_ic[:, 1:-1])
    z = jnp.zeros_like(w[:, 0])
    return (_half(rho_ic_old[:, 0], rho_ic, rho_ic_old[:, -1]),
            _half(th_ic_old[:, 0], th_ic, th_ic_old[:, -1]),
            _half(z, buoy, z))


# =========================================================================== #
# one dynamics substep
# =========================================================================== #

class _SubCarry(NamedTuple):
    vn: jax.Array
    w: jax.Array
    rho: jax.Array
    exner: jax.Array
    theta_v: jax.Array
    exner_pr: jax.Array
    vt: jax.Array
    ddt_vn_corr: jax.Array
    ddt_w_corr: jax.Array
    owed: jax.Array         # ``ICONNHState.heat_lo``


def solve_nonhydro_substep(c: _SubCarry, *, grid, m, cfg: ICONNHConfig, dt, first: bool,
                           w_adv_from_carry: jax.Array):
    """One ``solve_nonhydro`` substep (predictor + corrector).

    ``first``: static, first substep of the step (velocity advection in the
    predictor).  ``w_adv_from_carry``: traced 0/1, 1 when the predictor reuses
    ``c.ddt_w_corr`` instead of its own w advection (``itime_scheme = 4``: all
    substeps but the very first of the run)."""
    nlev = m.nlev
    cpd = constants.c_pd
    wn_vel, wi_vel = 0.5 - cfg.veladv_offctr, 0.5 + cfg.veladv_offctr
    wi_rth = 0.5 + cfg.rhotheta_offctr
    wn_rth = 1.0 - wi_rth
    rayl = 1.0 / (1.0 + dt * m.rayleigh_w)
    rayl = jnp.where((jnp.arange(nlev + 1) > 0) & (jnp.arange(nlev + 1) <= m.nrdmax), rayl, 1.0)

    # ---------------- predictor
    kin_c_old = None
    if first:
        vt, kin, vn_ie, vt_ie, wcc_me = diagnostics_from_vn(c.vn, grid, m, m.nflatlev)
        wcc_c = w_concorr_cells(wcc_me, grid, m, m.nflatlev)
        ddt_w_own, w_con_full = w_advection(c.w, wcc_c, vn_ie, vt_ie, grid, m, dt, cfg)
        ddt_w_pred = w_adv_from_carry * c.ddt_w_corr + (1.0 - w_adv_from_carry) * ddt_w_own
        kin_c_old = op.edge_to_cell(kin, grid)
        ddt_vn_pred = vn_advection(c.vn, vt, kin, vn_ie, w_con_full, grid, m, dt, cfg,
                                   _kin_c=kin_c_old)
    else:
        vt = c.vt
        ddt_w_pred = c.ddt_w_corr
        ddt_vn_pred = c.ddt_vn_corr

    p = predictor_perturbations(c.rho, c.theta_v, c.exner, c.exner_pr, grid, m)
    zhc = hydrostatic_correction(c.theta_v, p["th_ic"], grid, m)
    rho_e, th_e = miura_rho_theta_e(c.vn, vt, p["rho_pr"], p["th_pr"], grid, m, dt,
                                    cfg.upwind_width)
    gradh = pressure_gradient(p["ex_ex"], p["ddz"], p["d2"], zhc, grid, m)
    vn_p = c.vn + dt * (ddt_vn_pred - cpd * th_e * gradh)

    vn_avg = op.flux_average(vn_p, grid)
    graddiv_vn = op.graddiv(vn_p, grid)
    vt_p, kin_p, vn_ie_p, vt_ie_p, wcc_me_p = diagnostics_from_vn(vn_p, grid, m, m.nflatlev)
    mass_fl = rho_e * vn_avg * m.ddqz_z_full_e
    theta_fl = mass_fl * th_e
    wcc_c = w_concorr_cells(wcc_me_p, grid, m, m.nflatlev)

    w_expl = c.w + dt * (ddt_w_pred - cpd * p["buoy"])
    w_expl = w_expl.at[:, 0].set(0.0)
    w_p, rho_p, ex_p, th_p, _ = implicit_solve(
        c.w, c.rho, c.exner, c.theta_v, p["exner_pr"], w_expl, wcc_c, p["rho_ic"], p["th_ic"],
        mass_fl, theta_fl, grid, m, dt, rayl)
    dwdz = m.inv_ddqz_z_full * ((w_p[:, :-1] - w_p[:, 1:]) - (wcc_c[:, :-1] - wcc_c[:, 1:]))

    # ---------------- corrector
    ddt_w_corr, w_con_full = w_advection(w_p, wcc_c, vn_ie_p, vt_ie_p, grid, m, dt, cfg)
    ddt_vn_corr = vn_advection(vn_p, vt_p, kin_p, vn_ie_p, w_con_full, grid, m, dt, cfg,
                               _graddiv_vn=graddiv_vn)
    rho_ic, th_ic, buoy = corrector_interpolation(
        w_p, wcc_c, c.rho, rho_p, c.theta_v, th_p, p["exner_pr"], p["rho_ic"], p["th_ic"], m, dt,
        wn_rth, wi_rth)
    vn_c = c.vn + dt * (wn_vel * ddt_vn_pred + wi_vel * ddt_vn_corr - cpd * th_e * gradh)
    # divergence damping (3-D, 4th order; 2nd order only if its factor is set)
    e2c = grid.e2c
    graddiv_tot = graddiv_vn + _col(grid.inv_dual_edge_length, vn_c) * (
        dwdz[e2c[:, 1]] - dwdz[e2c[:, 0]])
    o2 = cfg.second_order_divdamp_factor
    if o2 * grid.mean_cell_area > 1.0e-6:
        vn_c = vn_c + o2 * grid.mean_cell_area * graddiv_tot
    if o2 <= 4.0 * m.divdamp_fac:   # divdamp_order 24: 4th order when o2 <= 4 * divdamp_fac
        fac = jnp.maximum(0.0, m.enh_divdamp_fac - 0.25 * o2)
        scal = -fac * grid.mean_cell_area ** 2
        vn_c = vn_c + scal[None, :] * op.graddiv(graddiv_tot, grid)

    vn_avg_c = op.flux_average(vn_c, grid)
    mass_fl_c = rho_e * vn_avg_c * m.ddqz_z_full_e
    theta_fl_c = mass_fl_c * th_e
    w_expl = c.w + dt * (wn_vel * ddt_w_pred + wi_vel * ddt_w_corr - cpd * buoy)
    w_expl = w_expl.at[:, 0].set(0.0)
    w_c, rho_c, ex_c, th_c, contr = implicit_solve(
        c.w, c.rho, c.exner, c.theta_v, p["exner_pr"], w_expl, wcc_c, rho_ic, th_ic,
        mass_fl_c, theta_fl_c, grid, m, dt, rayl)
    owed = c.owed
    mass_flx_ic = contr + rho_ic * (jnp.arange(nlev + 1) < nlev) * m.vwind_impl_wgt[:, None] * w_c
    if cfg.conserve_energy:
        th_c, ex_c, owed = close_energy(
            c, (vn_c, w_c, rho_c, ex_c, th_c), mass_fl_c, th_e,
            mass_flx_ic, th_ic, grid, m, dt, k_h_old=kin_c_old)

    new = _SubCarry(vn=vn_c, w=w_c, rho=rho_c, exner=ex_c, theta_v=th_c, exner_pr=p["exner_pr"],
                    vt=vt_p, ddt_vn_corr=ddt_vn_corr, ddt_w_corr=ddt_w_corr, owed=owed)
    return new, (vn_avg_c, mass_fl_c, mass_flx_ic)


# =========================================================================== #
# horizontal diffusion (icon4py diffusion.py, hdiff_order = 5)
# =========================================================================== #

def diffusion_coefficients(cfg: ICONNHConfig):
    """icon4py ``DiffusionParams`` + ``Diffusion.__init__`` scalars."""
    nsub = float(cfg.ndyn_substeps)
    k2 = 1.0 / (cfg.hdiff_efdt_ratio * 8.0) if cfg.hdiff_efdt_ratio > 0 else 0.0
    k4 = k2 / 8.0
    k4w = 1.0 / (cfg.hdiff_w_efdt_ratio * 36.0) if cfg.hdiff_w_efdt_ratio > 0 else 0.0
    diff_multfac_vn = min(1.0 / 128.0, k4 * nsub / 3.0)
    return dict(diff_multfac_vn=diff_multfac_vn,
                smag_limit=0.125 - 4.0 * diff_multfac_vn,
                smag_offset=0.25 * k4 * nsub,
                diff_multfac_w=min(1.0 / 48.0, k4w * nsub))


def smagorinsky_coefficient(vn, u_vert, v_vert, diff_multfac_smag, grid):
    """icon4py ``_calculate_nabla2_and_smag_coefficients_for_vn``."""
    return _smag_and_laplacian_vn(vn, u_vert, v_vert, diff_multfac_smag, grid)[0]


def _smag_and_laplacian_vn(vn, u_vert, v_vert, diff_multfac_smag, grid):
    """Shared e2c2v vertex-wind gather for ``smagorinsky_coefficient`` and
    ``laplacian_on_edge`` (identical arithmetic, half the e2c2v gathers)."""
    ex = (1,) * (vn.ndim - 1)
    ev = grid.e2c2v
    u_ev = u_vert[ev]
    v_ev = v_vert[ev]
    px = grid.primal_normal_vert_x.reshape(ev.shape + ex)
    py = grid.primal_normal_vert_y.reshape(ev.shape + ex)
    dx = grid.dual_normal_vert_x.reshape(ev.shape + ex)
    dy = grid.dual_normal_vert_y.reshape(ev.shape + ex)
    vn_v = u_ev * px + v_ev * py
    vt_v = u_ev * dx + v_ev * dy
    ilp = grid.inv_primal_edge_length.reshape((-1,) + ex)
    ivv = grid.inv_vert_vert_length.reshape((-1,) + ex)
    lp = _col(grid.tangent_orientation * grid.inv_primal_edge_length, vn)
    lvv = _col(grid.inv_vert_vert_length, vn)
    p1 = (vn_v[:, 3] - vn_v[:, 2]) * lvv - (vt_v[:, 1] - vt_v[:, 0]) * lp
    p2 = (vn_v[:, 1] - vn_v[:, 0]) * lp + (vt_v[:, 3] - vt_v[:, 2]) * lvv
    kh_raw = diff_multfac_smag[None, :] * sqrt_c1(p1 * p1 + p2 * p2, 0.0)
    lap = 4.0 * ((vn_v[:, 0] + vn_v[:, 1] - 2.0 * vn) * ilp * ilp
                 + (vn_v[:, 2] + vn_v[:, 3] - 2.0 * vn) * ivv * ivv)
    return kh_raw, lap


def diffused_heat(theta_v, exner, rho, kh_e, grid, m, cfg: ICONNHConfig):
    """Heat [J/kg] the theta_v diffusion brings to each cell, as exchanges of
    enthalpy ``c_p exner dtheta_v`` that one side loses and the other gains.
    ICON's own increments (``area div(kh grad theta_v)`` and the z-level form
    on steep slopes) carry no mass weight, so theirs do not cancel."""
    area = _col(grid.cell_area, theta_v)
    cap = rho * m.ddqz_z_full * constants.c_pd * exner       # [J/m^2/K]
    # harmonic mean over the edge: a cell gives at most twice its own capacity,
    # however heavy its neighbour
    face = 1.0 / op.cell_to_edge(1.0 / (area * cap), grid)
    gain = op.divergence(kh_e * face * op.normal_gradient(theta_v, grid), grid)
    if cfg.apply_zdiffusion_t:
        # Cell c mixes with neighbour j at its own height, between the levels
        # lo and lo + 1; half of it, for the neighbour does the same with c.
        # Two exchanges, each with the harmonic mean of its two capacities.
        nb = grid.c2e2c
        cell, side = jnp.arange(nb.shape[0])[:, None, None], jnp.arange(3)[None, :, None]
        steep = m.zd_diffcoef != 0.0
        lo = m.zd_vertidx
        hi = jnp.minimum(jnp.where(steep[:, None], lo + 1, lo), m.nlev - 1)
        f_lo = m.zd_intcoef
        rate = (0.5 * m.zd_diffcoef * area)[:, None] * grid.geofac_n2s[:, 1:, None] * (
            steep[:, None])
        own = (area * cap)[:, None]                          # [J/K]

        def exchange(level, share):
            other = (area * cap)[nb[:, :, None], level]
            return share * rate * 2.0 * own * (other / (own + other)) * (
                theta_v[nb[:, :, None], level] - theta_v[:, None])           # [J]
        from_lo, from_hi = exchange(lo, f_lo), exchange(hi, 1.0 - f_lo)
        given = jnp.zeros_like(from_lo).at[cell, side, lo].add(from_lo).at[
            cell, side, hi].add(from_hi)
        looks_back = nb[nb] == cell                          # (nC, 3, 3) bool
        # Every triangle has 3 distinct neighbours, so at most one slot s in
        # nb[nb[c, j]] equals c; gathering given[nb, back_s] reads (nC, 3, nlev)
        # instead of materializing (nC, 3, 3, nlev) given[nb].
        has_back = jnp.any(looks_back, axis=2)               # (nC, 3)
        back_s = jnp.argmax(looks_back, axis=2)              # (nC, 3)
        recv = jnp.sum(
            jnp.where(has_back[:, :, None], given[nb, back_s], 0.0), axis=1)
        gain = gain + (jnp.sum(from_lo + from_hi, axis=1) - recv) / area
    return gain / (rho * m.ddqz_z_full)


def apply_diffusion(vn, w, theta_v, exner, grid, m, dt, cfg: ICONNHConfig, rho=None, owed=0.0,
                    *, _k_h_in=None, _return_kh: bool = False):
    """One ICON horizontal-diffusion call (regular step, global grid).
    ``rho`` is needed by ``cfg.conserve_energy``; ``owed`` [J/kg] is heat to add
    with it, and comes back last with what is still owed."""
    nlev = m.nlev
    co = diffusion_coefficients(cfg)
    diff_multfac_smag = m.enh_smag_fac * dt
    u_v, v_v = op.rbf_vertex(vn, grid)
    kh_raw, nabla2 = _smag_and_laplacian_vn(vn, u_v, v_v, diff_multfac_smag, grid)
    u2, v2 = op.rbf_vertex(nabla2, grid)
    nabla4 = op.laplacian_on_edge(nabla2, u2, v2, grid)
    kh = _clip(kh_raw - co["smag_offset"], 0.0, co["smag_limit"], cfg.smag_width)
    ae = _col(grid.edge_area, vn)
    vn_new = vn + ae * (kh * nabla2 - co["diff_multfac_vn"] * nabla4 * ae)

    # w: 4th order everywhere above the surface, + 2nd order in the damping layer
    area = _col(grid.cell_area, w)
    w_int = w[:, :nlev]
    lap_w = op.nabla2_cell(w_int, grid)
    w_d = w_int - co["diff_multfac_w"] * area * area * op.nabla2_cell(lap_w, grid)
    k = jnp.arange(nlev)
    in_rd = ((k > 0) & (k < m.nrdmax + 1)).astype(w.dtype)   # icon4py passes nrdmax + 1
    w_d = w_d + in_rd * m.diff_multfac_n2w[None, :nlev] * area * lap_w
    w_new = jnp.concatenate([w_d, w[:, nlev:]], axis=1)

    # theta_v / exner: Smagorinsky heterogeneous diffusion with cold-pool boost
    c2e2c = grid.c2e2c
    tdiff = theta_v - jnp.sum(theta_v[c2e2c], axis=1) / 3.0
    trefdiff = m.theta_ref_mc - jnp.sum(m.theta_ref_mc[c2e2c], axis=1) / 3.0
    dd = tdiff - trefdiff
    w_t = cfg.coldpool_width
    s1 = _step(_THRESH_TDIFF - dd, w_t, True) * _step(-trefdiff, w_t, True)
    s2 = _step(1.5 * _THRESH_TDIFF - dd, w_t, True)
    s = 1.0 - (1.0 - s1) * (1.0 - s2)          # cold-pool activity of each cell
    # ICON: max(kh, max_E2C(enh)) with enh = VP_NEG_HUGE on inactive cells.
    # Activity-weighted form: inactive cells contribute exactly nothing, so
    # kh is left unchanged when neither cell of an edge is a cold pool; at
    # width 0 it is the reference (kh >= 0 after the limiter).
    act = s * (_THRESH_TDIFF - dd) * _COLD_POOL_COEF
    e2c = grid.e2c
    s_e = 1.0 - (1.0 - s[e2c[:, 0]]) * (1.0 - s[e2c[:, 1]])
    enh_e = smooth_max_c1(act[e2c[:, 0]], act[e2c[:, 1]], cfg.coldpool_max_width)
    kh_t = kh + s_e * smooth_max_c1(enh_e - kh, 0.0, cfg.coldpool_max_width)
    low = (k >= nlev - 2).astype(kh.dtype)
    kh_t = low * kh_t + (1.0 - low) * kh
    if cfg.conserve_energy:
        if rho is None:
            raise ValueError("conserve_energy needs rho")
        kh_old = cell_kinetic_energy_h(vn, grid) if _k_h_in is None else _k_h_in
        kh_new = cell_kinetic_energy_h(vn_new, grid)
        dE = (owed + diffused_heat(theta_v, exner, rho, kh_t, grid, m, cfg)
              + (kh_old - kh_new)
              + (cell_kinetic_energy_w(w) - cell_kinetic_energy_w(w_new)))
        th_n, ex_n, ow_n = add_heat_at_fixed_density(theta_v, exner, dE)
        if _return_kh:
            return vn_new, w_new, th_n, ex_n, ow_n, kh_new
        return vn_new, w_new, th_n, ex_n, ow_n
    z_temp = op.divergence(kh_t * op.normal_gradient(theta_v, grid), grid)
    if cfg.apply_zdiffusion_t:
        n2s = grid.geofac_n2s
        tsum = theta_v * n2s[:, :1]
        for j in range(3):
            nb = c2e2c[:, j]
            vi = m.zd_vertidx[:, j, :]
            steep = m.zd_diffcoef != 0.0
            vi1 = jnp.where(steep, vi + 1, vi)
            vi1 = jnp.minimum(vi1, nlev - 1)
            vc = m.zd_intcoef[:, j, :]
            tv0 = theta_v[nb[:, None], vi]
            tv1 = theta_v[nb[:, None], vi1]
            tsum = tsum + n2s[:, 1 + j:2 + j] * (vc * tv0 + (1.0 - vc) * tv1)
        z_temp = jnp.where(m.zd_diffcoef != 0.0, z_temp + m.zd_diffcoef * tsum, z_temp)
    th_new = theta_v + area[:, :1] * z_temp
    ex_new = exner * (1.0 + constants.R_d / constants.c_vd * (th_new / theta_v - 1.0))
    if _return_kh:
        return vn_new, w_new, th_new, ex_new, owed, None
    return vn_new, w_new, th_new, ex_new, owed


# =========================================================================== #
# full model step
# =========================================================================== #

def _refresh_carry(halo, c: _SubCarry, acc=None):
    cells = (c.w, c.rho, c.exner, c.theta_v, c.exner_pr, c.ddt_w_corr)
    edges = (c.vn, c.vt, c.ddt_vn_corr)
    if acc is not None:
        cells, edges = cells + (acc[2],), edges + (acc[0], acc[1])
    cells, edges = halo(cells, edges)
    c = c._replace(w=cells[0], rho=cells[1], exner=cells[2], theta_v=cells[3],
                   exner_pr=cells[4], ddt_w_corr=cells[5], vn=edges[0], vt=edges[1],
                   ddt_vn_corr=edges[2])
    return c if acc is None else (c, (edges[3], edges[4], cells[6]))


def icon_nh_step(state: ICONNHState, dt, *, grid, metrics, cfg: ICONNHConfig,
                 tracer_cfg=None, lsq_pinv=None, halo=None, totals=None, wide=None):
    """One ICON-NH step of length ``dt`` (``ndyn_substeps`` dynamics substeps of
    ``dt / ndyn_substeps``, then diffusion with ``dt``).  Returns
    ``(new_state, ICONPrepAdv)``.

    ``halo(cell_fields, edge_fields)``, on a device-local grid, refreshes the
    halo rows of every field from their owners: before each later substep
    and once before diffusion and transport.  The state must arrive with its
    halo filled.  ``totals(cell_fields)`` are then the global sums over the
    cells the devices own.

    ``wide``: the fp64 ``(grid, metrics)`` of a step whose ``grid`` and
    ``metrics`` are fp32.  As in ICON's mixed precision the transport then runs
    on the fp64 ones, and so does the continuity equation: the new density is
    the old one plus the divergence of the step's mean mass fluxes, the same
    the tracers see.  The solver works on the rounded density; what its own
    fp32 update differs by is dropped every step."""
    rho_old, dt_wide = state.rho, dt
    if wide is not None:
        dt = round_to(dt, state.vn.dtype)
        state = state._replace(rho=round_to(rho_old, state.vn.dtype))
    nsub = cfg.ndyn_substeps
    dts = dt / nsub
    m = metrics
    c = _SubCarry(vn=state.vn, w=state.w, rho=state.rho, exner=state.exner,
                  theta_v=state.theta_v, exner_pr=state.exner_pr,
                  vt=jnp.zeros_like(state.vn), ddt_vn_corr=jnp.zeros_like(state.vn),
                  ddt_w_corr=state.ddt_w_adv,
                  owed=jnp.zeros_like(state.rho) if state.heat_lo is None else state.heat_lo)
    reuse = 1.0 - state.initial
    c, (vn_avg, mfl, mic) = solve_nonhydro_substep(c, grid=grid, m=m, cfg=cfg, dt=dts, first=True,
                                                   w_adv_from_carry=reuse)
    acc = (vn_avg, mfl, mic)
    if nsub > 1:
        def body(carry, _):
            cc, (a0, a1, a2) = carry
            if halo is not None:
                cc = _refresh_carry(halo, cc)
            cc, (b0, b1, b2) = solve_nonhydro_substep(cc, grid=grid, m=m, cfg=cfg, dt=dts,
                                                      first=False,
                                                      w_adv_from_carry=jnp.asarray(1.0))
            return (cc, (a0 + b0, a1 + b1, a2 + b2)), None
        (c, acc), _ = jax.lax.scan(body, (c, acc), None, length=nsub - 1)
    if halo is not None:
        c, acc = _refresh_carry(halo, c, acc)
    prep = ICONPrepAdv(*(a / nsub for a in acc))
    rho, (gw, mw) = c.rho, wide or (grid, m)
    if wide is not None:
        me, ic = (x.astype(gw.cell_area.dtype) for x in (prep.mass_flx_me, prep.mass_flx_ic))
        rho = rho_old - dt_wide * mw.inv_ddqz_z_full * (
            op.divergence(me, gw) + ic[:, :-1] - ic[:, 1:])
    vn, w, th, ex, owed = c.vn, c.w, c.theta_v, c.exner, c.owed
    kh_vn = None
    if cfg.apply_diffusion:
        vn, w, th, ex, owed, kh_vn = apply_diffusion(
            vn, w, th, ex, grid, m, dt, cfg, c.rho, owed,
            _return_kh=True)
    if cfg.conserve_momentum:
        if halo is not None and totals is None:
            raise ValueError("conserve_momentum on a device-local grid needs totals")
        vn_kept = close_momentum(state, c._replace(vn=vn, exner=ex), grid, m, dt, totals)
        if cfg.conserve_energy:
            kh_before = cell_kinetic_energy_h(vn, grid) if kh_vn is None else kh_vn
            th, ex, owed = add_heat_at_fixed_density(th, ex, owed + (
                kh_before - cell_kinetic_energy_h(vn_kept, grid)))
        vn = vn_kept
    tracers, even = state.tracers, state.marchuk_even
    if tracers is not None:
        # ICON transport: substep-averaged dycore fluxes, air mass before/after
        # the step (diffusion does not change rho), Marchuk order alternating
        from legoesm.atmosphere.dynamics.gcm.icon_nh_tracers import (
            advect_tracers, guard_inadmissible, inadmissible_transport_step)
        m_now, m_new = rho_old * mw.ddqz_z_full, rho * mw.ddqz_z_full
        tracers = advect_tracers(tracers, prep, m_now, m_new, dt_wide, even, gw, mw, lsq_pinv,
                                 tracer_cfg, _guard=False)
        bad = inadmissible_transport_step(prep, m_now, m_new, dt_wide, even, gw, tracer_cfg)
        even = 1.0 - even
    new = ICONNHState(vn=vn, w=w, rho=rho, exner=ex, theta_v=th, exner_pr=c.exner_pr,
                      ddt_w_adv=c.ddt_w_corr, initial=jnp.zeros_like(state.initial),
                      tracers=tracers, marchuk_even=even,
                      heat_lo=None if state.heat_lo is None else owed)
    if tracers is not None:
        # the WHOLE step fails, not only the tracers: a caller keeping only
        # the dynamics must not get an inadmissible step (codex 2026-12-13)
        new, prep = guard_inadmissible((new, prep), bad, inputs=(state, dt))
    return new, prep


class ICONNonhydrostaticModel:
    """ICON-NH dycore on an :class:`~legoesm.grids.icon_grid.ICONGrid`.

    ``step(state, dt)`` advances one ICON step (``ndyn_substeps`` dynamics
    substeps + one diffusion call).  Serial / single-device only.

    ``work_dtype=jnp.float32``: the dynamics run in fp32 on rounded copies of
    the (fp64) ``grid`` and ``metrics``, continuity and transport in fp64 on
    the originals (``icon_nh_step``'s ``wide``).  The state says what is kept:
    with ``rho`` in fp64 and the rest in fp32 the air mass is exact."""

    def __init__(self, grid, metrics, config: ICONNHConfig | None = None,
                 tracer_config=None, *, work_dtype=None):
        from legoesm.atmosphere.dynamics.gcm.icon_nh_tracers import (
            ICONTracerConfig, lsq_pseudoinverse, validate_tracer_config)
        cfg = ICONNHConfig() if config is None else config
        tcfg = ICONTracerConfig(upwind_width=cfg.upwind_width) if tracer_config is None \
            else tracer_config
        validate_icon_nh_config(cfg)
        validate_tracer_config(tcfg)
        self.grid = grid
        self.metrics = metrics
        self.config = cfg
        self.tracer_config = tcfg
        self.lsq_pinv = lsq_pseudoinverse(grid)
        #: the grid and metrics the dynamics run on
        self.work_grid, self.work_metrics = grid, metrics
        wide = None
        if work_dtype is not None:
            wide = (grid, metrics)
            grid, metrics = self.work_grid, self.work_metrics = jax.tree.map(
                lambda x: x.astype(work_dtype) if getattr(x, "dtype", None) == jnp.float64 else x,
                wide)
        self._step = jax.jit(functools.partial(icon_nh_step, grid=grid, metrics=metrics, wide=wide,
                                               cfg=cfg, tracer_cfg=tcfg,
                                               lsq_pinv=self.lsq_pinv))

    def step(self, state: ICONNHState, dt):
        return self.step_with_fluxes(state, dt)[0]

    def step_with_fluxes(self, state: ICONNHState, dt):
        new, prep = self._step(state, jnp.asarray(dt, state.rho.dtype))
        # an fp64 grid (or ``wide``) promotes an fp32 state inside the step
        return match_leaf_dtypes(new, state), prep

    def compute_dry_mass(self, state: ICONNHState) -> jax.Array:
        """Air mass ``sum(area * dz * rho)`` [kg] of the dry core (the dycore
        does not know which tracers are water; the moist column lane's
        :meth:`ICONColumnModel.compute_dry_mass` takes them out)."""
        return total_mass(state, self.grid, self.metrics)

    def compute_total_energy(self, state: ICONNHState) -> jax.Array:
        return total_energy(state, self.grid, self.metrics)


def _close_energy_with_kh(old, new, mass_fl, th_e, mass_flx_ic, th_ic, grid, m, dt,
                          *, k_h_old=None):
    """Internal energy closure returning ``(theta_v, exner, owed, k_h_new)``."""
    vn, w, rho, ex, th = new
    kh_old = cell_kinetic_energy_h(old.vn, grid) if k_h_old is None else k_h_old
    kh_new = cell_kinetic_energy_h(vn, grid)
    k_old = kh_old + cell_kinetic_energy_w(old.w)
    k_new = kh_new + cell_kinetic_energy_w(w)
    ex_m = 0.5 * (old.exner + ex)
    mech = 0.5 * (k_old + k_new) + constants.g * m.z_mc
    nlev = rho.shape[1]
    if ex_m.dtype == mech.dtype:
        e_both = op.cell_to_edge(jnp.concatenate([ex_m, mech], axis=1), grid)
        ex_m_e, mech_e = e_both[:, :nlev], e_both[:, nlev:]
    else:
        ex_m_e = op.cell_to_edge(ex_m, grid)
        mech_e = op.cell_to_edge(mech, grid)
    flux_e = mass_fl * (constants.c_pd * th_e * ex_m_e + mech_e)
    z = jnp.zeros_like(rho[:, 0])
    flux_ic = mass_flx_ic * (constants.c_pd * th_ic * _half(z, interp_half(ex_m, m.wgtfac_c), z)
                             + _half(z, interp_half(mech, m.wgtfac_c), z))
    flux_ic = flux_ic * _mask_range(1, m.nlev, m.nlev + 1, flux_ic)
    cvd = constants.c_vd
    gained = (rho * (cvd * th * ex + k_new) - old.rho * (cvd * old.theta_v * old.exner + k_old)
              + (rho - old.rho) * constants.g * m.z_mc)
    due = -dt * m.inv_ddqz_z_full * (op.divergence(flux_e, grid)
                                     + flux_ic[:, :-1] - flux_ic[:, 1:])
    th_o, ex_o, ow_o = add_heat_at_fixed_density(th, ex, (due - gained + old.rho * old.owed) / rho)
    return th_o, ex_o, ow_o, kh_new


def close_energy(old, new, mass_fl, th_e, mass_flx_ic, th_ic, grid, m, dt,
                 *, k_h_old=None):
    """``(theta_v, exner, heat still owed)`` of ``new`` for which every cell keeps its total
    energy budget in flux form over one substep::

        d(rho (c_v T + K + g z)) dz = -dt div(F H),
        H = c_p theta_v exner + K + g z

    with ICON's own mass and theta_v fluxes. The fluxes cancel in the sum, so
    the total energy is conserved to rounding; what ICON's wind equations do
    not pay back (advection, averaging, damping) becomes heat where it
    arises."""
    return _close_energy_with_kh(
        old, new, mass_fl, th_e, mass_flx_ic, th_ic, grid, m, dt,
        k_h_old=k_h_old)[:3]


def close_momentum(old, new, grid, m, dt, totals=None):
    """``new.vn`` plus the uniform rotation for which the axial angular momentum
    changed over the step by the mountain torque alone.  ``old`` / ``new``:
    states before and after it."""
    if totals is None:
        def totals(columns):
            return [order_free_sum(x, grid.n_cells) for x in columns]
    turn = op.rotation_wind(grid)[:, None]
    planet = grid.omega * grid.radius

    def kinetic(rho):
        mass = _col(grid.cell_area, rho) * m.ddqz_z_full * rho
        return lambda u: jnp.sum(mass * cell_kinetic_energy_h(u, grid), axis=1)
    missing = (column_angular_momentum(kinetic(old.rho), old.vn, turn, planet)
               - column_angular_momentum(kinetic(new.rho), new.vn, turn, planet)
               + 0.5 * dt * (mountain_push(old, grid, m) + mountain_push(new, grid, m)))
    return return_angular_momentum(kinetic(new.rho), new.vn, turn, missing, totals)


def surface_pressure(state, m):
    """Hydrostatic from the lowest full level, exact in an isothermal layer."""
    p = constants.p_ref * state.exner[:, -1] ** (constants.c_pd / constants.R_d)
    return p * jnp.exp(0.5 * constants.g * m.ddqz_z_full[:, -1] * state.rho[:, -1] / p)


def mountain_push(state, grid, m):
    """``-int p_s dh/dlon dA / a`` of each cell [N], the torque of the terrain
    over the radius; half of what each of its edges carries.  None on level
    ground, none in total on an isothermal atmosphere at rest
    (:func:`~legoesm.core.conservation.log_mean_pressure`)."""
    p_s, h, (c0, c1) = surface_pressure(state, m), m.topography, grid.e2c.T
    edge = (log_mean_pressure(p_s[c0], p_s[c1]) * (h[c0] - h[c1])
            * op.rotation_wind(grid) * grid.primal_edge_length)
    return 0.5 * jnp.sum(edge[grid.c2e], axis=1)


def cell_kinetic_energy_h(vn, grid):
    """Horizontal KE per mass at cells: ``e_bln_c_s`` average of the ICON edge
    KE ``0.5 (vn^2 + vt^2)`` (the energy diagnostic's form)."""
    vt = op.tangential_wind(vn, grid)
    return op.edge_to_cell(0.5 * (vn * vn + vt * vt), grid)


def cell_kinetic_energy_w(w):
    """Vertical KE per mass at cells from the two bounding half levels."""
    return 0.25 * (w[:, :-1] ** 2 + w[:, 1:] ** 2)


def add_heat_at_fixed_density(theta_v, exner, dE):
    """``(theta_v, exner)`` with the internal energy ``c_v T`` (``T = theta_v
    exner``) raised by ``dE`` [J/kg] at fixed density, and the part of ``dE``
    that their precision could not hold: exact for the ICON equation of state
    (``exner ~ theta_v^(R/c_v)`` at fixed rho, so ``T ~ theta_v^(c_p/c_v)``).
    As increments: a power of ``1 + dE / (c_v T)`` is 1e-8 low on average in
    fp32, at every call.  Exact at ``dE = 0``."""
    cvd, cpd, rd = constants.c_vd, constants.c_pd, constants.R_d
    warming = jnp.log1p(dE / (cvd * theta_v * exner))
    th = theta_v + theta_v * jnp.expm1(cvd / cpd * warming)
    ex = exner + exner * jnp.expm1(rd / cpd * warming)
    return th, ex, dE - cvd * (theta_v * (ex - exner) + ex * (th - theta_v))


def total_mass(state, grid, m):
    return jnp.sum(grid.cell_area[:, None] * m.ddqz_z_full * state.rho)


def tracer_mass(state, grid, m):
    """Per-tracer total mass ``sum(area * dz * rho * q)`` [kg] (``(ntr,)``)."""
    return jnp.sum((grid.cell_area[:, None] * m.ddqz_z_full * state.rho)[:, :, None]
                   * state.tracers, axis=(0, 1))


def total_energy(state, grid, m):
    """sum(area dz rho (c_v T + K_h + w^2/2 + g z)); ``K_h`` the ICON edge kinetic
    energy ``0.5 (vn^2 + vt^2)`` bilinearly averaged to cells, ``w^2`` averaged
    from the two bounding half levels, ``T = theta_v * exner``; and the heat
    still owed (``heat_lo``)."""
    vt = op.tangential_wind(state.vn, grid)
    kin = op.edge_to_cell(0.5 * (state.vn ** 2 + vt ** 2), grid)
    w2 = 0.25 * (state.w[:, :-1] ** 2 + state.w[:, 1:] ** 2)
    T = state.theta_v * state.exner
    e = constants.c_vd * T + kin + w2 + constants.g * m.z_mc
    if state.heat_lo is not None:
        e = e + state.heat_lo
    return jnp.sum(grid.cell_area[:, None] * m.ddqz_z_full * state.rho * e)
