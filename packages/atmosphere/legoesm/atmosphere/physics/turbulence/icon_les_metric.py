"""ICON 3-D LES turbulence with terrain metric terms (``les_metric = .TRUE.``).

Port of ICON release-2026.10-public (7de853356c) ``src/atm_phy_les/mo_sgs_turbmetric.f90`` and its
include ``smagorinsky_strain_rate.inc``: strain rate, eddy viscosity (Smagorinsky with Lilly's
stability correction, or Deardorff's prognostic subgrid TKE) and the diffusion of edge wind, w,
theta, qv and qc in all three directions, with the slopes of terrain-following layers in every
gradient and flux divergence.  :func:`les_metric_step` is ICON's ``drive_subgrid_diffusion_m``
without its allocation, halo exchange and surface scheme: surface fluxes are plain inputs.

Fields are ``[ncell|nedge|nvertex, nlev]`` (full levels) or ``[..., nlev+1]`` (half levels),
index 0 = model top; ``grid`` is an :class:`legoesm.grids.icon_grid.ICONGrid`.  1 = edge-normal,
2 = edge-tangential, 3 = vertical (z up).  Eddy viscosities are density-weighted for Smagorinsky
[kg/(m s)] and, as in ICON, not for Deardorff.  Every expression keeps the Fortran evaluation
order, or one that gives the same bits (a factor of 2 taken out); the horizontal mean of the flux
profiles is a plain sum (``_cell_sum``).  The stencils, the velocity gradients and the column
solvers are the repository's (``operators_icon``, ``icon_tmx``, ``icon_tmx_horizontal``,
``tridiagonal``).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  The 13 MAX, MIN and IF on the model state have C1
forms that equal ICON's outside a narrow band (table in ``.physics-validator/icon_oracle/
les_sgs_3d_metric/RULES.md``, "Switches").  The bands are relative to the terms compared, so a kink
stays where all of them vanish at once: neutral air without shear (the stability term, and with it
``kh_ic``, is ~ abs(shear)) and a cell without TKE and without a TKE budget.

:data:`ICON_LES_METRIC_HARD_LIMIT` is ICON's hard form, bitwise with the compiled Fortran on the 14
banked cases (but for the sign of zero in ``vt_ie`` of air at rest) under the comparison's XLA
flags, with glibc's ``pow`` and a cell-by-cell sum in the profile mean (``port/compare_port.py``);
as shipped, without them, the hard form is within about 1.3e-12 of each array's largest value.

KNOWN DIFFERENCES from ICON at the default (largest difference over a banked array's largest
value, rounded; all of them, per case and column, in
``tests/atmosphere/icon_les_metric_smooth_gaps.json``):

* ``positive_part_rel_width``: ``SQRT(MAX(0, shear/2 - N2/Pr))`` starts smoothly within 1 % of its
  two terms.  Viscosity 0.024 and tendencies 0.014 in the ordinary cases; 0.29 and 0.64 in the case
  made of 40 columns with N2/Pr within 3 % of half the shear.
* ``limiter_rel_width``: the floors ``MAX(km_min, .)`` are at most 0.25 % of ``km_min`` higher, the
  MIN of grid and stability length at most 0.25 % lower.  Viscosity 0.0017, diffusivity 0.0029,
  tendencies 0.0021.
* ``comparison_rel_width``: where ICON would leave a new TKE between 0 and 1 % of the size of its
  budget terms, it is blended with ICON's reset value (0.1 of the old TKE).  0.0027 of the TKE.
* ``deardorff_edge_winds``: ICON's wind diffusion reads edge winds at half levels (``vn_ie``,
  ``vt_ie``) that the Deardorff path never sets.  The default passes the ones it computes for the
  strain rate; "zero", the value ICON sets in its test mode, is the hard limit.  Over slopes this
  changes ``ddt_u``, ``ddt_v``, ``ddt_w`` by up to about 0.11, 0.17 and 0.47, and the part of
  ``ddt_w`` made at the edges by up to about 0.53.

Invariants at the default: viscosities stay at or above ``km_min`` and TKE at or above 0, as in
ICON.  Kept exact: the test ``dthvdz > 0`` (with TKE the stability length is infinite there and the
MIN does not act, without TKE there is no viscosity) and the second floor of ``diffuse_tke``, which
sees means of floored values.  At a TKE or a stability term of exactly 0 the square root has
derivative 0 instead of infinity (``sqrt0``).

KNOWN LIMITS: ICON's source is ported as it is, with the places that look wrong or unfinished
(RULES.md, "ICON defects", lists them with line numbers):

* Water is not conserved over slopes: the horizontal diffusion of scalars has no layer thickness.
  Change of the total minus the surface source, over the sum of the absolute changes: qv 1.2e-3 to
  3.5e-3, qc up to about 9e-4 on the banked cases with terrain (the same with ICON's hard form),
  round-off (1e-14) on flat layers.  No correction and no setting for one.
* Deardorff: ICON reads the TKE one level below its array; here that level is the required input
  ``tke_below``.
* Deardorff: ICON multiplies the horizontal TKE gradient by a viscosity its driver has just set
  to 0.  That term is left out; the slope terms, which use another viscosity, are there.
* Deardorff, implicit: row 2 of ICON's matrix lacks its own upper coefficient on the diagonal
  (:3481).  Once ``4 K dt / (rho dz**2)`` exceeds about 1.6 a pivot can reach 0 and the TKE
  tendency is then meaningless.
* Deardorff: the fluxes divide by density, but ICON's viscosity on this path does not contain it
  (on the Smagorinsky path it does): the coefficient of every flux lacks a factor ``rho``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10, if_
from legoesm.atmosphere.physics.turbulence.icon_tmx import (
    brunt_vaisala,
    full_to_half,
    rturb_prandtl,
    sqrt0,
    stability_term_classic,
)
from legoesm.atmosphere.physics.turbulence.icon_tmx_horizontal import (
    at_vertices,
    normal_component_at_edge,
    velocity_gradient_tensor,
)
from legoesm.core import operators_icon as op
from legoesm.core.smooth import max_rel, min_rel, step_rel, validate_smoothing_width
from legoesm.timestepping.tridiagonal import thomas_solve

__physics_contract__ = {
    "summary": (
        "ICON 3-D LES turbulence with terrain metric terms (inwp_turb = 5 or 4, les_metric): "
        "Smagorinsky-Lilly or Deardorff-TKE viscosity and the diffusion of edge wind, w, theta, "
        "qv and qc on the triangular C-grid.  RULE 5 smooth default; ICON's hard form at "
        "ICON_LES_METRIC_HARD_LIMIT."
    ),
    "inputs": {
        "w/vn/u/v": "m/s", "rho": "kg/m^3", "exner": "1", "temp/tempv": "K", "qv/qc": "kg/kg",
        "umfl_s/vmfl_s": "N/m^2", "shfl_s/lhfl_s": "W/m^2", "tke/tke_full/tke_below": "m^2/s^2",
        "ddt_tke_adv": "m^2/s^3",
        "km_ic/kh_ic": "last step's viscosity and diffusivity, as this module returns them",
        "metrics": "layer slopes 1, distances m, inverse distances 1/m, mixing_length_sq m^2",
        "dt": "s",
    },
    "outputs": {
        "ddt_u/ddt_v/ddt_w": "m/s^2", "ddt_temp": "K/s", "ddt_qv/ddt_qc": "1/s",
        "vn_new/w_new": "m/s", "tke_new/tke_full_new": "m^2/s^2", "diff_tke": "m^2/s^3",
        "km_*/kh_*": "kg/(m s) with Smagorinsky; m^2/s with Deardorff (as in ICON, no density)",
        "profiles": "u, v: N/m^2; theta, qv, qc: W/m^2",
    },
    "sign_convention": (
        "Level 0 = model top, w and heights positive upward, edge normal from cell e2c[:, 0] to "
        "e2c[:, 1].  Surface heat and moisture fluxes and the flux profiles are positive upward; "
        "a positive surface flux warms or moistens the lowest level.  umfl_s, vmfl_s are the "
        "stress of the air on the surface: positive values slow a positive wind."
    ),
    # flat layers: qv and qc close to round-off; over slopes they do not (ICON's horizontal flux
    # divergence has no layer thickness): qv 1e-3 to 4e-3 of the gross change on the banked cases
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Smagorinsky (1963); Lilly (1962), doi 10.1111/j.2153-3490.1962.tb00128.x; "
        "Deardorff (1980), doi 10.1007/BF00119502; ICON release-2026.10-public 7de853356c "
        "src/atm_phy_les/mo_sgs_turbmetric.f90, smagorinsky_strain_rate.inc"
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_les_metric_oracle.py: bitwise with the compiled ICON at the "
        "hard limit; tests/atmosphere/test_icon_les_metric_smooth.py: air at rest stays at rest, "
        "water closes on flat layers, sign of the surface fluxes, recorded gaps, check_grads."
    ),
}

__param_spec__ = {
    "IconLesMetricConfig": {
        "scheme_key": "atm.turb.IconLesMetricConfig",
        "excluded": {
            "turb_prandtl": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "km_min": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "c_k": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "c_eps_0": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "c_eps_1": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "stable_length_coeff": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "surface_length_coeff": "ICON default; tiers and bounds decided at wiring (vote C10)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_physical_constants.f90) ---
_GRAV = constants.g_icon
_CPD = constants.c_pd
_RCPD = 1.0 / _CPD
_RCVD = 1.0 / (_CPD - constants.R_d_icon)      # rcvd = 1/(cpd - rd)
_ALV = constants.L_v_icon
_Z_1BY3, _Z_2BY3, _Z_4BY3 = 1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0
# --- prognostic_tke literals that are not closure constants ---
_THIRD_ICON = 0.333333                         # :1064, (dz*area)**0.333333_wp
_STABLE_LENGTH_FLOOR = 1.0e-5                  # :1069 [m]
_TKE_RESET = 0.1                               # :1093, a negative new TKE becomes 0.1 x the old one

_MIN_LEVELS = 6     # below it ICON's three strain loops (:430-520) overlap and count levels twice
PROFILES = ("u", "v", "theta", "qv", "qc")     # columns of the flux profiles

# --- hooks: the oracle comparison swaps in glibc's pow and a cell-by-cell sum ---
_pow = jnp.power


def _cell_sum(x):
    """Sum over cells; ICON adds them one after the other."""
    return jnp.sum(x, axis=0)


class IconLesMetricConfig(NamedTuple):
    """Settings; defaults = ICON's namelist (mo_les_nml.f90:99-114) and its Deardorff literals."""

    closure: str = "smagorinsky"               # inwp_turb: "smagorinsky" (5), "deardorff" (4)
    vertical_scheme: str = "implicit"          # vert_scheme_type: "explicit" (1), "implicit" (2)
    dry: bool = False                          # is_dry_cbl: qv and qc are not diffused
    turb_prandtl: float = 0.33333333333        # [1]
    km_min: float = 0.001                      # viscosity floor
    # Deardorff (1980) closure; names as in _future/tke_sgs_plane.TKESGSConfig
    c_k: float = 0.1                           # Km = c_k l sqrt(e)
    c_eps_0: float = 0.19                      # dissipation (c_eps_0 + c_eps_1 l/l_grid) e**1.5 / l
    c_eps_1: float = 0.74
    stable_length_coeff: float = 0.76          # l_stable = coeff sqrt(e)/N
    surface_length_coeff: float = 1.8          # l <= coeff dz at the lowest interior half level
    # edge winds at half levels in Deardorff's wind diffusion: "interpolated", or "zero" for the
    # memory that ICON never sets there (P2)
    deardorff_edge_winds: str = "interpolated"
    # RULE 5 widths, 0 = ICON's hard form (ICON_LES_METRIC_HARD_LIMIT)
    positive_part_rel_width: float = 0.01      # SQRT(MAX(0, x)): C1 band width * size of the terms
    limiter_rel_width: float = 0.01            # MAX(km_min, .), MIN(lengths): |a-b| < w (|a|+|b|)/2
    comparison_rel_width: float = 0.01         # tke_new < 0: C1 step over width * size of its terms


WIDTH_FIELDS = ("positive_part_rel_width", "limiter_rel_width", "comparison_rel_width")
ICON_LES_METRIC_HARD_LIMIT = {**dict.fromkeys(WIDTH_FIELDS, 0.0), "deardorff_edge_winds": "zero"}


def validate_config(cfg: IconLesMetricConfig) -> None:
    """Raise on an unknown setting or a bad width (static config)."""
    if cfg.closure not in ("smagorinsky", "deardorff"):
        raise ValueError("IconLesMetricConfig.closure must be 'smagorinsky' or 'deardorff', "
                         f"got {cfg.closure!r}")
    if cfg.vertical_scheme not in ("explicit", "implicit"):
        raise ValueError("IconLesMetricConfig.vertical_scheme must be 'explicit' or 'implicit', "
                         f"got {cfg.vertical_scheme!r}")
    if cfg.deardorff_edge_winds not in ("interpolated", "zero"):
        raise ValueError("IconLesMetricConfig.deardorff_edge_winds must be 'interpolated' or "
                         f"'zero', got {cfg.deardorff_edge_winds!r}")
    for name in WIDTH_FIELDS:
        validate_smoothing_width(f"IconLesMetricConfig.{name}", getattr(cfg, name))
    # wider bands contain a kink (aes_tmx/RULES.md V33)
    if cfg.limiter_rel_width >= 2.0:
        raise ValueError("IconLesMetricConfig.limiter_rel_width must be < 2, "
                         f"got {cfg.limiter_rel_width!r}")
    if cfg.positive_part_rel_width > 1.0:
        raise ValueError("IconLesMetricConfig.positive_part_rel_width must be <= 1, "
                         f"got {cfg.positive_part_rel_width!r}")


class LesMetrics(NamedTuple):
    """ICON's vertical metric state (``t_nh_metrics`` names).

    ``ddxn``/``ddxt`` = layer slope along the edge normal / tangent [1]; ``_c``, ``_v``, ``_e`` =
    at cells, vertices, edges; ``ddxn_z_full``, ``ddxt_z_full`` are at edges."""

    wgtfac_c: jnp.ndarray
    wgtfacq_c: jnp.ndarray
    wgtfacq1_c: jnp.ndarray
    wgtfac_e: jnp.ndarray
    wgtfacq_e: jnp.ndarray
    wgtfacq1_e: jnp.ndarray
    mixing_length_sq: jnp.ndarray      # [m^2], cells, half levels
    ddqz_z_half: jnp.ndarray           # [m]
    inv_ddqz_z_half: jnp.ndarray       # [1/m]
    inv_ddqz_z_half_e: jnp.ndarray
    inv_ddqz_z_half_v: jnp.ndarray
    inv_ddqz_z_full: jnp.ndarray
    inv_ddqz_z_full_e: jnp.ndarray
    inv_ddqz_z_full_v: jnp.ndarray
    ddxn_z_full: jnp.ndarray
    ddxn_z_full_c: jnp.ndarray
    ddxn_z_full_v: jnp.ndarray
    ddxn_z_half_e: jnp.ndarray
    ddxn_z_half_c: jnp.ndarray
    ddxt_z_full: jnp.ndarray
    ddxt_z_full_c: jnp.ndarray
    ddxt_z_full_v: jnp.ndarray
    ddxt_z_half_e: jnp.ndarray
    ddxt_z_half_c: jnp.ndarray
    ddxt_z_half_v: jnp.ndarray


class LesState(NamedTuple):
    """Inputs of one step.  Surface fluxes are ``[ncell]``, heat and moisture positive upward."""

    w: jnp.ndarray              # [m/s], half levels
    vn: jnp.ndarray             # [m/s], edges
    u: jnp.ndarray              # [m/s], cells
    v: jnp.ndarray
    rho: jnp.ndarray            # [kg/m^3]
    exner: jnp.ndarray
    temp: jnp.ndarray           # [K]
    tempv: jnp.ndarray          # [K]
    qv: jnp.ndarray             # [kg/kg]
    qc: jnp.ndarray
    umfl_s: jnp.ndarray         # [N/m^2]
    vmfl_s: jnp.ndarray
    shfl_s: jnp.ndarray         # [W/m^2]
    lhfl_s: jnp.ndarray         # [W/m^2]
    # Deardorff only
    tke: jnp.ndarray | None = None              # [m^2/s^2], half levels
    tke_full: jnp.ndarray | None = None         # advected TKE tracer, full levels
    tke_below: jnp.ndarray | None = None        # [ncell], the level below it that ICON reads
    ddt_tke_adv: jnp.ndarray | None = None      # [m^2/s^3], full levels
    km_ic: jnp.ndarray | None = None            # viscosity, diffusivity of last step, half levels
    kh_ic: jnp.ndarray | None = None


class LesWinds(NamedTuple):
    """Winds at vertices (``u_vert``, ``v_vert``, ``w_vert``; on half levels ``u_iv``, ``v_iv``) and
    at edges on half levels."""

    w_vert: jnp.ndarray
    w_ie: jnp.ndarray
    u_vert: jnp.ndarray
    v_vert: jnp.ndarray
    vn_ie: jnp.ndarray
    vt_ie: jnp.ndarray
    u_iv: jnp.ndarray
    v_iv: jnp.ndarray


class LesViscosity(NamedTuple):
    """Eddy viscosity ``km`` (cells on full ``_c`` and half ``_ic`` levels, vertices ``_iv``, edges
    ``_ie``) and diffusivity ``kh``."""

    km_c: jnp.ndarray
    km_iv: jnp.ndarray
    km_ie: jnp.ndarray
    km_ic: jnp.ndarray
    kh_ic: jnp.ndarray
    kh_ie: jnp.ndarray | None = None       # Deardorff only: Smagorinsky takes km_ie/Pr at edges


# ------------------------------------------------------------------ switches on the model state
def _max(cfg, a, b):
    """``MAX(a, b)``: C1 and never below it; hard form = gfortran 10.2's operand order (T4)."""
    w = cfg.limiter_rel_width
    return fmax_gf10(a, b) if w == 0 else max_rel(a, b, w)


def _min(cfg, a, b):
    """``MIN(a, b)``: C1 and never above it."""
    w = cfg.limiter_rel_width
    return fmin_gf10(a, b) if w == 0 else min_rel(a, b, w)


def _floor_below_top(cfg, x):
    """``MAX(x, km_min)``; half level 1 holds km_min itself, which is no state: hard there."""
    return jnp.concatenate([fmax_gf10(x[:, :1], cfg.km_min), _max(cfg, x[:, 1:], cfg.km_min)],
                           axis=1)


def _reset_negative(cfg, new, old, *increments):
    """``IF (tke_new < 0) tke_new = 0.1 tke_old`` (:1092).

    Smooth form: ``0.1 tke_old`` up to ``tke_new = 0``, from there a C1 step to ``tke_new`` over
    ``width * size``, ``size`` = root of the sum of squares of what ``tke_new`` is the sum of."""
    low = _TKE_RESET * old
    hard = jnp.where(new < 0.0, low, new)
    if cfg.comparison_rel_width == 0:
        return hard
    size = sqrt0(sum(x * x for x in (old, *increments)))
    return jnp.where(size > 0.0, if_(step_rel(new, size, cfg.comparison_rel_width), new, low), hard)


# ------------------------------------------------------------------ helpers
def _drop(x):
    """``x(k) - x(k+1)`` along the vertical."""
    return x[..., :-1] - x[..., 1:]


def _pad(x, top=0.0, bottom=0.0):
    """Add one level above and one below."""
    def level(v):
        return jnp.broadcast_to(jnp.asarray(v, x.dtype), x.shape[:-1])[..., None]
    return jnp.concatenate([level(top), x, level(bottom)], axis=-1)


def _extend(x):
    """Copy the first and last level outwards."""
    return _pad(x, x[..., 0], x[..., -1])


def _edge_columns(grid):
    """``(inv_dual, inv_primal, inv_vert_vert, tangent_orientation)`` with a level axis."""
    return tuple(x[:, None] for x in (grid.inv_dual_edge_length, grid.inv_primal_edge_length,
                                      grid.inv_vert_vert_length, grid.tangent_orientation))


def _divergence_plus_mean(flux_e, tend_e, grid):
    """``geofac_div . flux + e_bln_c_s . tend`` summed in one go, as ICON does (:2919, :3377)."""
    idx = jnp.concatenate([grid.c2e, grid.c2e + flux_e.shape[0]], axis=1)
    return op.nsum(jnp.concatenate([grid.geofac_div, grid.e_bln_c_s], axis=1),
                   jnp.concatenate([flux_e, tend_e]), idx)


def _horizontal_mean(x, area):
    """``levels_horizontal_mean`` (mo_statistics.f90)."""
    return _cell_sum(x * area[:, None]) / _cell_sum(area)


# ------------------------------------------------------------------ strain rate
def interpolate_winds(w, vn, m: LesMetrics, grid) -> LesWinds:
    """Winds at vertices and at half-level edges (:351-397)."""
    vn_ie = full_to_half(vn, m.wgtfac_e, m.wgtfacq_e, m.wgtfacq1_e)
    return LesWinds(op.cell_to_vertex(w, grid), op.cell_to_edge(w, grid), *op.rbf_vertex(vn, grid),
                    vn_ie, op.tangential_wind(vn_ie, grid), *op.rbf_vertex(vn_ie, grid))


def strain_rate(winds: LesWinds, w, m: LesMetrics, grid):
    """``smagorinsky_strain_rate.inc`` on full-level edges.

    Returns ``(D_11, D_12, D_13, shear, div_of_stress)``.
    ``g[i, j] = du_i/dx_j`` along the layers; the slope terms carry ICON's signs (RULES.md: D_12
    subtracts its tangential one, D_22 and D_23 add theirs)."""
    g = velocity_gradient_tensor(winds.u_vert, winds.v_vert, winds.w_vert, w, winds.vn_ie,
                                 winds.vt_ie, winds.w_ie, m.inv_ddqz_z_full_e, grid)
    dn, dt = m.ddxn_z_full, m.ddxt_z_full
    d11 = 2.0 * g[..., 0, 0] - 2.0 * g[..., 0, 2] * dn
    d12 = g[..., 0, 1] + g[..., 1, 0] - g[..., 1, 2] * dn - g[..., 0, 2] * dt
    d13 = g[..., 0, 2] + g[..., 2, 0] - g[..., 2, 2] * dn
    d22 = 2.0 * g[..., 1, 1] + 2.0 * g[..., 1, 2] * dt
    d23 = g[..., 1, 2] + g[..., 2, 1] + g[..., 2, 2] * dt
    d33 = 2.0 * g[..., 2, 2]
    shear = d11 * d11 + d22 * d22 + d33 * d33 + 2.0 * (d12 * d12 + d13 * d13 + d23 * d23)
    return d11, d12, d13, shear, 0.5 * (d11 + d22 + d33)


def strain_at_half_levels(d, m: LesMetrics):
    """``D_ij_ie`` (:430-520).  ``wgtfac_e`` weights the level ABOVE, the other way round than in
    ``full_to_half``."""
    wgt, q1, q = m.wgtfac_e[:, 1:-1], m.wgtfacq1_e, m.wgtfacq_e
    top = 0.0 + q1[:, 0] * d[:, 0] + q1[:, 1] * d[:, 1] + q1[:, 2] * d[:, 2]
    bottom = 0.0 + q[:, 2] * d[:, -3] + q[:, 1] * d[:, -2] + q[:, 0] * d[:, -1]
    return _pad(wgt * d[:, :-1] + (1.0 - wgt) * d[:, 1:], top, bottom)


def _shear_at_half_cells(shear, m, grid):
    """Shear from full-level edges to interior half-level cells (:545, :1039)."""
    cells = op.edge_to_cell(shear, grid)
    return full_to_half(cells, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)[:, 1:-1]


# ------------------------------------------------------------------ closures
def smagorinsky_viscosity(cfg: IconLesMetricConfig, mech_prod, bruvais, rho_ic, m: LesMetrics,
                          grid) -> LesViscosity:
    """Lilly-corrected Smagorinsky (:588-730).  ``mech_prod`` and ``bruvais`` [1/s^2] are on
    interior half levels."""
    kh = (rho_ic[:, 1:-1] * rturb_prandtl(cfg) * m.mixing_length_sq[:, 1:-1]
          * stability_term_classic(mech_prod, bruvais, rturb_prandtl(cfg),
                                   cfg.positive_part_rel_width))
    kh_ic = _extend(kh)
    km_c = _max(cfg, cfg.km_min, (kh_ic[:, :-1] + kh_ic[:, 1:]) * 0.5 * cfg.turb_prandtl)
    km_iv = _max(cfg, cfg.km_min, op.cell_to_vertex(kh_ic, grid) * cfg.turb_prandtl)
    km_ie = _max(cfg, cfg.km_min, op.cell_to_edge(kh_ic, grid) * cfg.turb_prandtl)
    km_ic = _max(cfg, cfg.km_min, kh_ic * cfg.turb_prandtl)
    return LesViscosity(km_c, km_iv, km_ie, km_ic, kh_ic)


def diffuse_tke(cfg: IconLesMetricConfig, dt, tke, tke_full, tke_below, rho_ic, km_ic,
                m: LesMetrics, grid):
    """``diffuse_tke`` (:3189): diffusion tendency of the half-level TKE [m^2/s^3] on the interior
    half levels."""
    inv_dual, inv_pr, _, tan = _edge_columns(grid)
    km_c = _max(cfg, cfg.km_min, 0.5 * (km_ic[:, 1:-1] + km_ic[:, 2:]))
    # level 1 is never set and stays 0 (:147); so does level nlev+1 at edges (RULES.md P4)
    km_c = jnp.concatenate([jnp.zeros_like(km_c[:, :1]), km_c], axis=1)
    km_e = op.cell_to_edge(km_c, grid)
    # hard: a mean of floored values is above the floor, so this MAX acts on the levels of zeros
    # and on round-off only; a smooth one would add 0.25 % where both cells are at the floor
    km_e = fmax_gf10(jnp.concatenate([km_e, jnp.zeros_like(km_e[:, :1])], axis=1), cfg.km_min)
    var = jnp.concatenate([tke_full, tke_below[:, None]], axis=1)              # RULES.md P3
    var_v = op.cell_to_vertex(tke_full, grid)
    var_v = jnp.concatenate([var_v, var_v[:, -1:]], axis=1)
    # slope terms at half-level edges (:3300)
    norm = -inv_dual * _drop(km_e * (var[grid.e2c[:, 1]] - var[grid.e2c[:, 0]]))
    tang = -inv_pr * tan * _drop(km_e * (var_v[grid.e2v[:, 1]] - var_v[grid.e2v[:, 0]]))
    metric = ((norm * m.ddxn_z_half_e[:, :-1] + tang * m.ddxt_z_half_e[:, :-1])
              * m.inv_ddqz_z_half_e[:, :-1])
    inv_rho = 1.0 / rho_ic[:, 1:-1]
    tend = inv_rho * op.edge_to_cell(metric, grid)[:, 1:]

    dnf, dtf, dz = m.ddxn_z_full_c, m.ddxt_z_full_c, m.inv_ddqz_z_full
    dnh, dth, dzh = m.ddxn_z_half_c[:, 1:-1], m.ddxt_z_half_c[:, 1:-1], m.inv_ddqz_z_half[:, 1:-1]
    if cfg.vertical_scheme == "explicit":
        flux = km_c * _drop(var) * dz
        up, dn = flux[:, :-1], flux[:, 1:]
        return tend + 2.0 * inv_rho * dz[:, 1:] * (
            up - dn + (up * dnf[:, :-1] - dn * dnf[:, 1:]) * dnh
            + (up * dtf[:, :-1] - dn * dtf[:, 1:]) * dth)
    a = (-2.0 * km_c[:, :-1] * dz[:, :-1] * dzh * inv_rho
         * (dnf[:, :-1] * dnh + dtf[:, :-1] * dth + 2.0))
    c = -2.0 * km_c[:, 1:] * dz[:, 1:] * dzh * inv_rho * (dnf[:, 1:] * dnh + dtf[:, 1:] * dth + 2.0)
    a, c = a.at[:, 0].set(0.0), c.at[:, -1].set(0.0)
    b = 1.0 / dt - a - c
    # ICON subtracts c of level 1 (= 0) in row 2 (:3481), so this row is not diagonally dominant
    b = b.at[:, 0].set(1.0 / dt)
    b = b.at[:, -1].add(2.0 * km_c[:, -1] * dz[:, -1] * dzh[:, -1] * inv_rho[:, -1])
    e = tke[:, 1:-1]
    # tdma_solver divides by the pivot: the solver's default order.  Its guard only acts on pivots
    # smaller than 1.2e-38 in size
    return tend + 1.0 / dt * (thomas_solve(a, b, c, e * (1.0 / dt)) - e)


def prognostic_tke(cfg: IconLesMetricConfig, dt, st: LesState, shear, theta_v, diff_tke,
                   m: LesMetrics, grid):
    """TKE budget and viscosities (:1030-1142).

    Returns ``(viscosity, new half-level TKE, new full-level TKE)``.
    ``shear`` = twice the mechanical production over Km, interior half-level cells.  The new
    viscosities come from the OLD TKE, the production from the old viscosities, as in ICON."""
    e = st.tke[:, 1:-1]
    thv = full_to_half(theta_v, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)
    adv = full_to_half(st.ddt_tke_adv, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)[:, 1:-1]
    dzh = m.ddqz_z_half
    dthvdz = (thv[:, :-2] - thv[:, 2:]) / (dzh[:, 1:-1] + dzh[:, 2:])
    production = st.km_ic[:, 1:-1] * shear
    buoyancy = st.kh_ic[:, 1:-1] * _GRAV * dthvdz / thv[:, 1:-1]
    # mixing length (:1064-1079).  ICON's MIN(l_grid, l_stable, cap) and MIN(l_grid, cap), with the
    # part that depends on the grid only taken first
    l_grid = _pow(dzh[:, 1:-1] * grid.cell_area[:, None], _THIRD_ICON)
    cap = cfg.surface_length_coeff * dzh[:, -2]
    l_grid = l_grid.at[:, -1].set(fmin_gf10(l_grid[:, -1], cap))
    # C1 across dthvdz = 0 without a width: l_stable -> inf there and the MIN lets go, or e = 0
    stable = dthvdz > 0.0
    n2 = jnp.where(stable, _GRAV * dthvdz / thv[:, 1:-1], 1.0)
    l_stable = cfg.stable_length_coeff * sqrt0(e / n2) + _STABLE_LENGTH_FLOOR
    mixlen = jnp.where(stable, _min(cfg, l_grid, l_stable), l_grid)
    ratio = mixlen / l_grid
    dissipation = (cfg.c_eps_0 + cfg.c_eps_1 * ratio) * e * sqrt0(e) / mixlen
    new = e + dt * (adv + (production - buoyancy - dissipation) + diff_tke)
    new = _extend(_reset_negative(
        cfg, new, e, *(dt * x for x in (adv, production, buoyancy, dissipation, diff_tke))))

    km = cfg.c_k * mixlen * sqrt0(e)
    kh = (1.0 + 2.0 * ratio) * km
    km, kh = (_pad(x, cfg.km_min, x[:, -1]) for x in (km, kh))
    visc = LesViscosity(
        km_c=_max(cfg, cfg.km_min, 0.5 * (km[:, :-1] + km[:, 1:])),
        km_iv=_floor_below_top(cfg, op.cell_to_vertex(km, grid)),
        km_ie=_floor_below_top(cfg, op.cell_to_edge(km, grid)),
        km_ic=_floor_below_top(cfg, km), kh_ic=kh,
        kh_ie=_floor_below_top(cfg, op.cell_to_edge(kh, grid)))
    return visc, new, 0.5 * (new[:, :-1] + new[:, 1:])


# ------------------------------------------------------------------ edge wind
def _vn_horizontal(st, winds, visc, strain_ie, div_c, m, grid):
    """Horizontal part of the vn tendency times density [kg/(m^2 s^2)], with the slope terms
    (:1283-1486)."""
    inv_dual, inv_pr, inv_vv, tan = _edge_columns(grid)
    vn, vn_ie, km_ie = st.vn, winds.vn_ie, visc.km_ie
    vn_v = at_vertices(winds.u_vert, winds.v_vert, grid, True)
    vt_v = at_vertices(winds.u_vert, winds.v_vert, grid, False)
    vn_vi = at_vertices(winds.u_iv, winds.v_iv, grid, True)
    vt_vi = at_vertices(winds.u_iv, winds.v_iv, grid, False)
    dvt = vt_v[:, 3] - vt_v[:, 2]

    def normal_stress(cell, dvn, vn_i):        # flux through the cell on one side of the edge
        c = grid.e2c[:, cell]
        return visc.km_c[c] * (4.0 * dvn * inv_vv - _Z_2BY3 * (
            vn_i[:, :-1] + 2.0 * vn_ie[:, :-1] - vn_i[:, 1:] - 2.0 * vn_ie[:, 1:])
            * m.inv_ddqz_z_full[c] * m.ddxn_z_full_c[c] - _Z_1BY3 * div_c[c])

    def shear_stress(vertex, dvn):             # flux through one end of the edge
        v = grid.e2v[:, vertex]
        km = visc.km_iv[v]
        return 0.5 * (km[:, :-1] + km[:, 1:]) * (
            tan * dvn * inv_pr * 2.0
            - _drop(vn_vi[:, vertex]) * m.inv_ddqz_z_full_v[v] * m.ddxt_z_full_v[v]
            - _drop(vt_vi[:, vertex]) * m.inv_ddqz_z_full_v[v] * m.ddxn_z_full_v[v] + dvt * inv_vv)

    d11, d12, d13 = strain_ie                  # ICON's "divergence" is D_11 + D_12 + D_13 (:1460)
    norm = -m.ddxn_z_full * m.inv_ddqz_z_full_e * (
        _drop(km_ie * (_Z_1BY3 * (d11 + d12 + d13)))
        + inv_dual * _drop(km_ie * (vn_vi[:, 3] - vn_vi[:, 2])))
    tang = -m.ddxt_z_full * m.inv_ddqz_z_full_e * (
        inv_pr * _drop(km_ie * (vn_vi[:, 1] - vn_vi[:, 0]))
        + inv_vv * _drop(km_ie * (vt_vi[:, 3] - vt_vi[:, 2])))
    across = (normal_stress(1, vn_v[:, 3] - vn, vn_vi[:, 3])
              - normal_stress(0, vn - vn_v[:, 2], vn_vi[:, 2]))
    along = shear_stress(1, vn_v[:, 1] - vn) - shear_stress(0, vn - vn_v[:, 0])
    return across * inv_dual + tan * along * inv_pr * 2.0 - norm - tang


def _vn_vertical_explicit(st, winds, km, dw, stress_e, m, inv_dual):
    """Explicit vertical part of the vn tendency times density (:1511-1656), without the 1/dz."""
    vn, w_ie, vt = st.vn, winds.w_ie, winds.vt_ie
    dzh, dn, dt = m.inv_ddqz_z_half_e, m.ddxn_z_half_e, m.ddxt_z_half_e
    dnf, dtf = m.ddxn_z_full, m.ddxt_z_full
    dvn = _drop(vn) * dzh[:, 1:-1]                         # interior half levels
    dwi = w_ie[:, :-2] - w_ie[:, 2:]
    # flux of w's horizontal gradient; the lower one takes 1/dz of the UPPER half level (:1531)
    up = km[:, 1:-1] * (dw[:, 1:-1] * inv_dual - 0.5 * dwi * dzh[:, 1:-1] * dn[:, 1:-1])
    dn_ = km[:, 2:-1] * (dw[:, 2:-1] * inv_dual - 0.5 * dwi[:, 1:] * dzh[:, 1:-2] * dn[:, 2:-1])
    vflux = km[:, 1:-1] * dvn
    # the top and the lowest level add dvn/dz to that flux too, i.e. count it twice (:1572, :1607)
    top = km[:, 1] * (dvn[:, 0] + dw[:, 1] * inv_dual[:, 0]
                      - 0.5 * dwi[:, 0] * dzh[:, 1] * dn[:, 1])
    bottom = km[:, -2] * (dvn[:, -1] + dw[:, -2] * inv_dual[:, 0]
                          - 0.5 * (w_ie[:, -3] - w_ie[:, -1] * dzh[:, -2] * dn[:, -2]))
    v_up = vflux.at[:, -1].set(km[:, 0] * dvn[:, -1])      # lowest: km of half level 1 (:1635)
    # tangential slope term, all levels
    dvt = _pad(vt[:, :-2] - vt[:, 2:], vt[:, 0] - vt[:, 1], vt[:, -2] - vt[:, -1])
    vert = 0.5 * dtf * m.inv_ddqz_z_full_e * _drop(dzh * km * dn * dvt)
    mid = (up[:, :-1] - dn_ + v_up[:, :-1] - vflux[:, 1:]
           + 2.0 * (v_up[:, :-1] * dn[:, 1:-2] - vflux[:, 1:] * dn[:, 2:-1]) * dnf[:, 1:-1]
           + (v_up[:, :-1] * dt[:, 1:-2] - vflux[:, 1:] * dt[:, 2:-1]) * dtf[:, 1:-1]
           + vert[:, 1:-1])
    first = (-top - vflux[:, 0] - 2.0 * vflux[:, 0] * dn[:, 1] * dnf[:, 0]
             - vflux[:, 0] * dt[:, 1] * dtf[:, 0] + vert[:, 0])
    last = (bottom - stress_e + v_up[:, -1] + 2.0 * v_up[:, -1] * dn[:, -2] * dnf[:, -1]
            + v_up[:, -1] * dt[:, -2] * dtf[:, -1] + vert[:, -1])
    return _pad(mid, first, last)


def _vn_vertical_implicit(st, dt, km, dw, stress_e, inv_rho, m, inv_dual):
    """New vn of the implicit vertical solve (:1675-1778)."""
    dz, dzh = m.inv_ddqz_z_full_e, m.inv_ddqz_z_half_e

    def band(kh):                              # row k with the half level above (0) or below (1) it
        half = slice(kh, kh - 1 or None)
        return -km[:, half] * (_Z_4BY3 * m.ddxn_z_half_e[:, half] * m.ddxn_z_full
                               + m.ddxt_z_half_e[:, half] * m.ddxt_z_full
                               + 1.0) * dzh[:, half] * dz * inv_rho
    a, c = band(0).at[:, 0].set(0.0), band(1).at[:, -1].set(0.0)
    flux = _pad(km[:, 1:-1] * inv_dual * dw[:, 1:-1])
    rhs = st.vn * (1.0 / dt) + _drop(flux) * dz * inv_rho
    rhs = rhs.at[:, -1].add(-(stress_e * dz[:, -1] * inv_rho[:, -1]))
    return thomas_solve(a, 1.0 / dt - a - c, c, rhs, operation_order="icon_tdma")


def diffuse_hori_velocity(cfg: IconLesMetricConfig, dt, st: LesState, winds: LesWinds,
                          visc: LesViscosity, strain_ie, div_c, m: LesMetrics, grid,
                          sampling=False):
    """``diffuse_hori_velocity`` (:1159).

    Returns ``(new vn, ddt_u, ddt_v, mean fluxes)``; the last is the pair (u, v) on half levels
    2..nlev+1, or None without sampling."""
    inv_dual = grid.inv_dual_edge_length[:, None]
    inv_rho = 1.0 / op.cell_to_edge(st.rho, grid)
    dw = st.w[grid.e2c[:, 1]] - st.w[grid.e2c[:, 0]]
    stress_e = normal_component_at_edge(st.umfl_s, st.vmfl_s, grid)
    tend = _vn_horizontal(st, winds, visc, strain_ie, div_c, m, grid) * inv_rho
    if cfg.vertical_scheme == "explicit":
        vert = _vn_vertical_explicit(st, winds, visc.km_ie, dw, stress_e, m, inv_dual)
        tend = tend + m.inv_ddqz_z_full_e * vert * inv_rho
    else:
        new = _vn_vertical_implicit(st, dt, visc.km_ie, dw, stress_e, inv_rho, m, inv_dual)
        tend = tend + (new - st.vn) * (1.0 / dt)
    vn_new = st.vn + dt * tend
    u_new, v_new = op.rbf_cell(vn_new, grid)
    ddt_u, ddt_v = (u_new - st.u) * (1.0 / dt), (v_new - st.v) * (1.0 / dt)
    if not sampling:
        return vn_new, ddt_u, ddt_v, None
    flux = -visc.km_ie[:, 1:-1] * (_drop(st.vn) * m.inv_ddqz_z_half_e[:, 1:-1]
                                   + dw[:, 1:-1] * inv_dual)
    flux = jnp.concatenate([flux, -stress_e[:, None]], axis=1)
    means = tuple(_horizontal_mean(x, grid.cell_area) for x in op.rbf_cell(flux, grid))
    return vn_new, ddt_u, ddt_v, means


# ------------------------------------------------------------------ vertical wind
def _w_horizontal(st, winds, visc, m, grid):
    """Horizontal part of the w tendency times density at interior half-level edges, with the slope
    terms (:2082-2218)."""
    inv_dual, inv_pr, inv_vv, tan = _edge_columns(grid)
    c2, v2, v1 = grid.e2c[:, 1], grid.e2v[:, 1], grid.e2v[:, 0]
    w, w_v, w_e = st.w, winds.w_vert, winds.w_ie[:, 1:-1]
    vt_e = op.tangential_wind(st.vn, grid)
    w_dia = w_v[grid.e2c2v][..., 1:-1]

    def normal_stress(cell, dw_dn):            # visc D_31 at the cell on one side
        c = grid.e2c[:, cell]
        nx, ny = grid.primal_normal_cell_x[:, cell, None], grid.primal_normal_cell_y[:, cell, None]
        u, v = st.u[c], st.v[c]
        dvn = u[:, :-1] * nx + v[:, :-1] * ny - u[:, 1:] * nx - v[:, 1:] * ny
        dzh = m.inv_ddqz_z_half[c][:, 1:-1]
        return visc.km_ic[c][:, 1:-1] * (
            dvn * dzh + dw_dn
            - 0.5 * (w[c][:, :-2] - w[c][:, 2:]) * dzh * m.ddxn_z_half_c[c][:, 1:-1])

    def shear_stress(vertex, dw_v, dzh_slope):     # visc D_32 between the edge and one of its ends
        v = grid.e2v[:, vertex]
        vt = (winds.u_vert[v] * grid.dual_normal_vert_x[:, vertex, None]
              + winds.v_vert[v] * grid.dual_normal_vert_y[:, vertex, None] + vt_e) * 0.5
        return visc.km_iv[v][:, 1:-1] * (
            _drop(vt) * m.inv_ddqz_z_half_v[v][:, 1:-1]
            + tan * dw_v / grid.edge_vert_length[:, vertex, None]
            - 0.5 * (w_v[v][:, :-2] - w_v[v][:, 2:]) * dzh_slope * m.ddxt_z_half_v[v][:, 1:-1])

    # the outward normal flux divides by the full cell distance, the inward one by half the vertex
    # distance (:2103, :2121); the flux to vertex 2 takes 1/dz of the half level above (:2167)
    across = (normal_stress(1, (w_dia[:, 3] - w_e) * inv_dual)
              - normal_stress(0, (w_e - w_dia[:, 2]) * inv_vv * 2.0))
    along = (shear_stress(1, w_dia[:, 1] - w_e, m.inv_ddqz_z_half_v[v2][:, :-2])
             - shear_stress(0, w_e - w_dia[:, 0], m.inv_ddqz_z_half_v[v1][:, 1:-1]))

    km_c = visc.km_c[c2]                       # full levels, always the cell on the normal's side
    dzh_e = m.inv_ddqz_z_half_e[:, 1:-1]
    w1, w2, wv1, wv2 = w[grid.e2c[:, 0]], w[c2], w_v[v1], w_v[v2]
    dw_c = inv_vv * km_c * (w2[:, :-1] + w2[:, 1:] - w1[:, :-1] - w1[:, 1:])
    dw_v = 0.5 * inv_pr * tan * visc.km_iv[v2][:, :-1] * (
        wv2[:, :-1] + wv2[:, 1:] - wv1[:, :-1] - wv1[:, 1:])
    norm = -dzh_e * m.ddxn_z_half_e[:, 1:-1] * (
        _drop(km_c * m.inv_ddqz_z_full_e * _drop(winds.vn_ie)) + dzh_e * _drop(dw_c))
    tang = -dzh_e * m.ddxt_z_half_e[:, 1:-1] * (
        _drop(km_c * m.inv_ddqz_z_full_e * _drop(winds.vt_ie)) - dzh_e * _drop(dw_v))
    return across * inv_dual + tan * along * inv_pr * 2.0 - norm - tang


def diffuse_vert_velocity(cfg: IconLesMetricConfig, dt, st: LesState, winds: LesWinds,
                          visc: LesViscosity, rho_ic, div_c, m: LesMetrics, grid):
    """``diffuse_vert_velocity`` (:1968): ``(edge tendency times density, ddt_w, new w)``.

    w at the model top and at the ground is not touched."""
    inv_rho = 1.0 / rho_ic[:, 1:-1]
    hor = _w_horizontal(st, winds, visc, m, grid)
    tend = inv_rho * op.edge_to_cell(hor, grid)
    w, km, dz, dzh = st.w, visc.km_c, m.inv_ddqz_z_full, m.inv_ddqz_z_half[:, 1:-1]
    dnf, dtf = m.ddxn_z_full_c, m.ddxt_z_full_c
    dnh, dth = m.ddxn_z_half_c[:, 1:-1], m.ddxt_z_half_c[:, 1:-1]
    div = km * _Z_1BY3 * div_c
    if cfg.vertical_scheme == "explicit":
        flux = km * (_drop(w) * dz - _Z_1BY3 * div_c)
        up, dn = flux[:, :-1], flux[:, 1:]
        tend = tend + 2.0 * (up - dn + (up * dnf[:, :-1] - dn * dnf[:, 1:]) * dnh
                             + (up * dtf[:, :-1] - dn * dtf[:, 1:]) * dth
                             + div[:, :-1] - div[:, 1:]) * dzh * inv_rho
    else:                                      # slopes + 2; the explicit form has 2 (1 + slopes)
        a = -km[:, :-1] * (dnf[:, :-1] * dnh + dtf[:, :-1] * dth + 2.0) * dz[:, :-1] * dzh * inv_rho
        c = -km[:, 1:] * (dnf[:, 1:] * dnh + dtf[:, 1:] * dth + 2.0) * dz[:, 1:] * dzh * inv_rho
        a, c = a.at[:, 0].set(0.0), c.at[:, -1].set(0.0)
        b = 1.0 / dt - a - c                   # w = 0 at both ends
        b = b.at[:, 0].add(2.0 * km[:, 0] * dz[:, 0] * dzh[:, 0] * inv_rho[:, 0])
        b = b.at[:, -1].add(2.0 * km[:, -1] * dz[:, -1] * dzh[:, -1] * inv_rho[:, -1])
        rhs = w[:, 1:-1] * (1.0 / dt) + 2.0 * (div[:, 1:] - div[:, :-1]) * dzh * inv_rho
        new = thomas_solve(a, b, c, rhs, operation_order="icon_tdma")
        tend = tend + (new - w[:, 1:-1]) * (1.0 / dt)
    return hor, _pad(tend), w.at[:, 1:-1].add(dt * tend)


# ------------------------------------------------------------------ scalars
def diffuse_scalar(cfg: IconLesMetricConfig, dt, var, sflux, fac, visc: LesViscosity,
                   m: LesMetrics, grid, exner=None, sampling=False):
    """``diffuse_scalar`` (:2459).

    Returns ``(tendency, var on half levels, mean flux on half levels or None)``.  ``sflux``
    [ncell] is the surface flux, positive upward, in units of ``rho * var * m/s``; ``fac`` converts
    the flux divergence to the tendency (``1/rho``; theta: ``cpd/(cvd rho)`` with ``exner``, which
    gives a temperature tendency)."""
    inv_dual, inv_pr, _, tan = _edge_columns(grid)
    rpr, e2c, e2v = rturb_prandtl(cfg), grid.e2c, grid.e2v
    if exner is None:
        ex_e, ex_ie, ex_ic = 1.0, 1.0, jnp.ones_like(visc.kh_ic)
    else:
        ex_e = op.cell_to_edge(exner, grid)
        ex_ie = full_to_half(ex_e, m.wgtfac_e, m.wgtfacq_e, m.wgtfacq1_e)
        ex_ic = full_to_half(exner, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)
    var_ic = full_to_half(var, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)
    var_ie, var_iv = op.cell_to_edge(var_ic, grid), op.cell_to_vertex(var_ic, grid)

    # slope terms; ICON sets them to 0 at the lowest level (:2822)
    norm = -rpr * inv_dual * _drop(visc.km_ie * (var_ic[e2c[:, 1]] - var_ic[e2c[:, 0]]) * ex_ie)
    tang = -rpr * inv_pr * tan * _drop(visc.km_ie * (var_iv[e2v[:, 1]] - var_iv[e2v[:, 0]]) * ex_ie)
    metric = (norm * m.ddxn_z_full + tang * m.ddxt_z_full) * m.inv_ddqz_z_full_e
    metric = metric.at[:, -1].set(0.0)
    if cfg.closure == "deardorff":
        k_e = 0.5 * (visc.kh_ie[:, :-1] + visc.kh_ie[:, 1:]) * ex_e
    else:
        k_e = 0.5 * (visc.km_ie[:, :-1] + visc.km_ie[:, 1:]) * rpr * ex_e
    flux_e = k_e * (inv_dual * (var[e2c[:, 1]] - var[e2c[:, 0]])
                    - _drop(var_ie) * m.inv_ddqz_z_full_e * m.ddxn_z_full)
    tend = fac * _divergence_plus_mean(flux_e, metric, grid)

    kh, dz, dzh = visc.kh_ic, m.inv_ddqz_z_full, m.inv_ddqz_z_half
    if cfg.vertical_scheme == "explicit":
        flux = _pad(kh[:, 1:-1] * _drop(var) * dzh[:, 1:-1] * ex_ic[:, 1:-1],
                    0.0, -sflux * ex_ic[:, -1])
        fn, ft = flux * m.ddxn_z_half_c, flux * m.ddxt_z_half_c
        # ICON leaves the tangential slope out at the top and lowest level (:2991, :3007)
        slope_t = (_drop(ft) * m.ddxt_z_full_c).at[:, 0].set(0.0).at[:, -1].set(0.0)
        tend = tend + dz * fac * (_drop(flux) + _drop(fn) * m.ddxn_z_full_c + slope_t)
    else:
        def band(kh_):                         # row k with the half level above (0) or below (1) it
            half = slice(kh_, kh_ - 1 or None)
            return -kh[:, half] * dzh[:, half] * dz * (
                m.ddxn_z_half_c[:, half] * m.ddxn_z_full_c
                + m.ddxt_z_half_c[:, half] * m.ddxt_z_full_c + 1.0
            ) * ex_ic[:, half] * fac
        a, c = band(0).at[:, 0].set(0.0), band(1).at[:, -1].set(0.0)
        rhs = var * (1.0 / dt)
        rhs = rhs.at[:, -1].add(sflux * ex_ic[:, -1] * dz[:, -1] * fac[:, -1])
        new = thomas_solve(a, 1.0 / dt - a - c, c, rhs, operation_order="icon_tdma")
        tend = tend + (new - var) * (1.0 / dt)
    if not sampling:
        return tend, var_ic, None
    mean = _pad(-kh[:, 1:-1] * _drop(var) * dzh[:, 1:-1], 0.0, sflux)
    return tend, var_ic, _horizontal_mean(mean, grid.cell_area)


# ------------------------------------------------------------------ the step
def les_metric_step(cfg: IconLesMetricConfig, dt, st: LesState, m: LesMetrics, grid,
                    profiles=None) -> dict:
    """One call of ICON's ``drive_subgrid_diffusion_m`` (:80).  Returns a dict with ICON's names:

    * tendencies ``ddt_u``, ``ddt_v`` [m/s^2, cells], ``ddt_w`` (half levels), ``ddt_temp`` [K/s],
      ``ddt_qv``, ``ddt_qc`` [1/s]; the new winds ``vn_new``, ``w_new``;
    * diagnostics: ``theta``, ``theta_v``, ``theta_ic``, ``rho_ic``, ``div_c``, ``D_11_ie``,
      ``D_12_ie``, ``D_13_ie``, ``hor_tend_w`` (interior half levels) and the fields of
      :class:`LesWinds` (as computed for the strain rate) and :class:`LesViscosity`;
    * Smagorinsky only, on interior half levels: ``mech_prod`` (twice the mechanical production
      over Km) and ``bruvais`` [1/s^2];
    * Deardorff only: ``tke_new`` (half levels), ``tke_full_new``, ``diff_tke`` (interior half
      levels);
    * ``profiles``: the array given in, ``[nlev+1, 5]`` in the order of :data:`PROFILES`, plus this
      step's mean subgrid fluxes (ICON's sampling); ``None`` = no sampling.
    """
    validate_config(cfg)
    if st.vn.shape[1] < _MIN_LEVELS:
        raise ValueError(
            f"icon_les_metric needs at least {_MIN_LEVELS} levels, got {st.vn.shape[1]}")
    sampling = profiles is not None
    wc = (m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)
    theta, theta_v = st.temp / st.exner, st.tempv / st.exner
    rho_ic = full_to_half(st.rho, *wc)
    winds = interpolate_winds(st.w, st.vn, m, grid)
    *strain, shear, div = strain_rate(winds, st.w, m, grid)
    strain_ie = tuple(strain_at_half_levels(d, m) for d in strain)
    div_c = op.edge_to_cell(div, grid)
    mech = _shear_at_half_cells(shear, m, grid)
    out = dict(theta=theta, theta_v=theta_v, rho_ic=rho_ic, div_c=div_c, **winds._asdict(),
               D_11_ie=strain_ie[0], D_12_ie=strain_ie[1], D_13_ie=strain_ie[2])
    if cfg.closure == "smagorinsky":
        bruvais = brunt_vaisala(theta_v, *wc, m.inv_ddqz_z_half)[:, 1:-1]
        visc = smagorinsky_viscosity(cfg, mech, bruvais, rho_ic, m, grid)
        out.update(mech_prod=mech, bruvais=bruvais)
    else:
        diff_tke = diffuse_tke(cfg, dt, st.tke, st.tke_full, st.tke_below,
                               rho_ic, st.km_ic, m, grid)
        visc, tke_new, tke_full_new = prognostic_tke(cfg, dt, st, mech, theta_v, diff_tke, m, grid)
        out.update(diff_tke=diff_tke, tke_new=tke_new, tke_full_new=tke_full_new)
        if cfg.deardorff_edge_winds == "zero":
            # ICON's wind diffusion reads module arrays that this path never sets (RULES.md P2)
            winds = winds._replace(vn_ie=jnp.zeros_like(winds.vn_ie),
                                   vt_ie=jnp.zeros_like(winds.vt_ie))
    out.update({k: v for k, v in visc._asdict().items() if v is not None})

    out["vn_new"], out["ddt_u"], out["ddt_v"], uv = diffuse_hori_velocity(
        cfg, dt, st, winds, visc, strain_ie, div_c, m, grid, sampling)
    out["hor_tend_w"], out["ddt_w"], out["w_new"] = diffuse_vert_velocity(
        cfg, dt, st, winds, visc, rho_ic, div_c, m, grid)
    out["ddt_temp"], out["theta_ic"], th = diffuse_scalar(
        cfg, dt, theta, st.shfl_s * _RCPD, _CPD * _RCVD / st.rho, visc, m, grid, st.exner, sampling)
    means = {} if not sampling else {"theta": th * _CPD}
    for name, sflux in (("qv", st.lhfl_s / _ALV), ("qc", jnp.zeros_like(st.lhfl_s))):
        if cfg.dry:
            out[f"ddt_{name}"] = jnp.zeros_like(st.qv)
            continue
        out[f"ddt_{name}"], _, mean = diffuse_scalar(
            cfg, dt, getattr(st, name), sflux, 1.0 / st.rho, visc, m, grid, sampling=sampling)
        if sampling:
            means[name] = mean * _ALV
    if sampling:
        old = dict(zip(PROFILES, profiles.T))
        # the wind columns restart at half level 1 (:1936, :1944)
        new = {k: jnp.concatenate([jnp.zeros_like(x[:1]), old[k][1:] + x])
               for k, x in zip("uv", uv)}
        new.update({k: old[k] + x for k, x in means.items()})
        out["profiles"] = jnp.stack([new.get(k, old[k]) for k in PROFILES], axis=1)
    return out
