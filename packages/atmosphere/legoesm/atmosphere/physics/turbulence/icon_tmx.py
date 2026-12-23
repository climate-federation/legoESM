"""ICON AES TMX vertical diffusion (``aes_vdf_config%use_tmx``), column routines.

Port of ICON release-2026.10-public (7de853356c) ``src/atm_phy_aes/tmx``:
``mo_tmx_smagorinsky.f90`` (mixing length, Louis scaling factor, the classic and
Louis stability terms, ``Smagorinsky_model``), ``mo_tmx_numerics.f90``
(``diffuse_vertical_explicit`` / ``_implicit`` with libiconmath ``tdma_solver_vec``),
the column routines of ``mo_vdf_atmo.f90`` (energy conversions, diffusion matrix,
constant eddy viscosity, eddy viscosity at full levels, virtual potential
temperature, surface energy flux) and the two vertical-grid helpers it calls from
``mo_nh_vert_interp_les.f90`` (``vert_intp_full2half_cell_3d``,
``brunt_vaisala_freq``).  :func:`vdiff_tracer` and :func:`vdiff_temperature` are the
VERTICAL parts of ``mo_vdf.f90`` ``Compute_diffusion_hydrometeors`` /
``Compute_diffusion_temperature``; :func:`update_energy_tendencies` is
``Update_energy_tendencies`` (kinetic-energy dissipation heating).

Column scope (votes V7 and V41): the wind diffusion kernels take the horizontal
contributions as inputs. The diagnostic chain takes cell-centred shear and stress
divergence, and the column step takes the edge-to-cell wind reconstruction from
the caller. Surface fluxes and surface-layer quantities come from surface/land code.

Arrays are ``[ncol, nlev]`` (full levels) or ``[ncol, nlev+1]`` (half levels),
index 0 = model top (ICON's ``jk = 1``).  Every expression keeps the Fortran
evaluation order, every MIN/MAX gfortran 10.2's NaN / signed-zero rule
(``fmax_gf10`` / ``fmin_gf10``, vote V24) with the operand order the compiler emitted at
that call site (read from the oracle's disassembly, RULES.md T2), every real power ``**`` goes through the ``_pow`` hook
(gfortran calls glibc ``pow`` for every REAL exponent), and vertical sums run
level by level as the Fortran loop.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, vote V8): the traced-state switches are
smooth at the defaults of :class:`IconTmxConfig`, width 0 = ICON's hard form
(:data:`ICON_TMX_HARD_LIMIT`):

* ``positive_part_rel_width``: the classic stability term ``SQRT(MAX(0, x))``,
  ``x = 0.5 mech_prod - rPr N2``, as one C1 bridge ``sqrt_positive_part_rel`` (band
  relative to ``0.5|mech_prod| + rPr|N2|``, vote V11);
* ``limiter_rel_width``: the Louis ``MAX(1 - Ri rPr, f(Ri))`` and ``MAX(km_min, .)``
  of the full-level eddy viscosity;
* ``ri_abs_width``: ``ABS(Ri)`` in the Louis function (``Ri tanh(Ri/w)``);
* ``comparison_rel_width``: ``fract_ice > 0.5`` (only with ``use_louis_ice=False``).

Kept hard: ``MIN(1, q)`` on the Louis quartic ``q = (1 + b s |Ri|)**-4`` (never
binds: ``q <= 1`` since the smoothed ``|Ri| >= 0``; it is applied before the MAX, as in
ICON), the ``MAX(1e-28, mech_prod)`` division floor (safety floor), the
``MIN(max_turb_scale, .)`` of the mixing length and ``fract_land > 0.5`` (grid /
static mask, no traced state), and the ``SQRT`` of both stability terms (continuous,
not a switch; ``km ~ |S|`` has its physical kink at zero shear, where the derivative
is taken as 0 instead of ``inf``, ``_sqrt0``, vote V19).

Requires ``nlev >= 3`` (ICON's quadratic top / surface extrapolation in
:func:`full_to_half`).

KNOWN DIFFERENCE (smooth default vs ICON), measured on the 9 finite banked oracle cases
(oracle job 11793892), stored per case and column in
``tests/atmosphere/physics/turbulence/icon_tmx_smooth_gaps.json``.  Largest
``|default - ICON|``, eddy viscosity as a fraction of the case's max ``|km|``, one
step of the diffusion composites absolute:

* ``positive_part_rel_width`` (classic term only): ``km_ic`` 1.7e-3, ``km_c`` 1.1e-3,
  new temperature 1.6e-2 K, new ``qv`` 1.5e-5 kg/kg;
* ``limiter_rel_width``: ``km_ic`` 3.3e-4, ``km_c`` 3.2e-4, 1.6e-3 K, 7.8e-7 kg/kg;
* ``ri_abs_width``: ``km_ic`` 1.0e-4, ``km_c`` 6.4e-5, 2.1e-4 K, 9.4e-9 kg/kg;
* ``comparison_rel_width`` (``use_louis_ice=False`` only, columns with
  ``0.5 < fract_ice < 0.51``, three placed there on purpose): ``km_ic`` 0.20,
  ``km_c`` 0.17, 1.6 K, 9.5e-4 kg/kg -- inside the ramp the classic and Louis terms
  are blended, and they differ by O(1).

The smoothing keeps ``km >= 0`` and the conservation of the implicit solve (it only
changes the coefficients).

KNOWN DIFFERENCE (NaN input, vote V28): ICON's classic ``MAX(0, x)`` is compiled as
``(x > 0) ? x : 0`` and returns 0 for ``x = NaN`` (mixing off, finite); the hard limit
follows the binary, the smooth default returns NaN there (a NaN state surfaces).

Float32 gradients (votes V29 retracted, V30): ICON's ``0.5 mp (1 - Ri rPr)`` differentiates
into a cancellation of two ``O(Ri)`` terms (float32 JVP 7.2 / VJP 8.0 against 14.4 at
``mech_prod = 1e-10``, ``N2 = -1e-4``); the smooth default evaluates the Louis MAX on
``0.5 mp``-scaled operands instead (identical in exact arithmetic) and matches the
float64 derivative to 1e-3 from ``mech_prod = 1e-10`` up (test).  KNOWN LIMITATION: at the
hard limit (ICON's form), and for ``1e-28 < mech_prod < ~1e-21`` on the quartic branch
(``dRi/dmp = -2 N2 / mp**2`` overflows float32), float32 gradients are not reliable; use
x64 there.  ``mech_prod = 0`` is handled.  Also float32 (vote V32): in very stable layers
``0.5 mp q`` underflows (e.g. ``mp = 1e-10``, ``N2 = 1e-3``, Louis factor 10: ``q ~ 2e-36``),
so the Louis root and its derivative are 0 instead of ~1e-23 s-1; the cell viscosity is
``MAX(km_min, .)`` there anyway.  Also float32 (vote V34): the classic bridge's
forward-mode tangent forms ``dx / (0.01 scale)`` and is NaN once that overflows, i.e.
``scale = 0.5|mp| + rPr|N2| < ~3e-37 |tangent|`` [s-2]; reverse mode is finite there.
``ICON_TMX_HARD_LIMIT`` recovers ICON bitwise on the banked fixtures under the
oracle compare's glibc ``pow`` hook and XLA CPU flags (``.physics-validator/
icon_oracle/aes_tmx/RULES.md``).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import (
    icon_aes_graupel_constants,
    internal_energy,
    t_from_internal_energy,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, if_
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10 as fmax
from legoesm.atmosphere.physics.microphysics.icon_switches import fmin_gf10 as fmin
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
from legoesm.atmosphere.physics.turbulence.pbl_height import diagnose_pbl_height
from legoesm.atmosphere.physics.turbulence.surface_layer import surface_moisture_flux
from legoesm.core.smooth import abs_tanh, sqrt_positive_part_rel, stable_div, validate_smoothing_width
from legoesm.timestepping.tridiagonal import thomas_solve

__physics_contract__ = {
    "summary": (
        "ICON AES TMX vertical diffusion, column routines (release-2026.10): "
        "Smagorinsky eddy viscosity with Louis stability correction, internal/static "
        "energy diffusion variable, implicit (TDMA) or explicit vertical diffusion of "
        "tracers and energy with surface fluxes as the lower boundary condition."
    ),
    "inputs": {
        "mech_prod": "1/s^2 (half levels)", "bruvais": "1/s^2 (half levels)",
        "rho_ic": "kg/m^3", "mair": "kg/m^2 (moist air mass per layer)",
        "inv_dzh": "1/m (half levels)", "temp": "K", "q*": "kg/kg (specific)",
        "shfl/ufts/ufvs": "W/m^2", "evapotrans": "kg/m^2/s", "dtime": "s",
    },
    "outputs": {
        "km_ic/kh_ic": "kg/(m s) (density-weighted eddy viscosity/diffusivity)",
        "tend": "unit/s", "new_state": "updated state",
    },
    "sign_convention": (
        "Level 0 = model top. The surface flux enters the lowest layer as "
        "rhs(nlev) = -flux/mair (ICON's sign: flux positive DOWNWARD into the surface, "
        "so an upward flux is negative and moistens/warms the column); the CO2 tracer "
        "(itrac 4) uses +flux. No flux through the model top."
    ),
    # column totals change only by the surface flux.  Energy: the diffused energy variable is
    # conserved; the KE-dissipation heat is converted with ICON's cvair (a snapshot the
    # caller supplies), so internal energy closes exactly only for dissipation_factor = 1 and
    # cvair equal to the air's current mair*cv (microphysics and moisture diffusion move cv
    # at O(dq) after the snapshot, as in ICON); for
    # f < 1, (1 - f) of the diffused kinetic energy leaves the budget, as in ICON (V31)
    "conserves": ["tracer", "energy"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_aes/tmx, libiconmath a66ba16b",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_tmx.py -- bitwise vs the compiled "
        "oracle (gfortran -O0, banked fixtures) at the hard limit, RULE 5 stored gaps, "
        "check_grads, column conservation of the implicit solve."
    ),
}

__param_spec__ = {
    "IconTmxConfig": {
        "scheme_key": "atm.turb.IconTmxConfig",
        "excluded": {
            "louis_constant_b": "ICON namelist (aes_vdf_nml louis_constant_b); tiers/bounds pending (stage 1, port only)",
            "km_const": "ICON debugging knob (CBL test case), not a physical closure",
            "scale_turb_energy_flux": "ICON debugging knob (CBL test case)",
            "smag_constant": "ICON namelist (aes_vdf_nml smag_constant); tiers/bounds pending (stage 1, port only)",
            "max_turb_scale": "ICON namelist (aes_vdf_nml max_turb_scale); tiers/bounds pending (stage 1, port only)",
            "turb_prandtl": "ICON namelist (aes_vdf_nml turb_prandtl); tiers/bounds pending (stage 1, port only)",
            "km_min": "ICON namelist floor (aes_vdf_nml km_min), numerics",
            "dissipation_factor": "ICON namelist (aes_vdf_nml dissipation_factor); energy bookkeeping, not a closure",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "ri_abs_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_granules_phys.f90 / mo_physical_constants.f90) ---
_GRAV = constants.g_icon
_RGRAV = 1.0 / _GRAV                  # rgrav = 1._wp/grav
_CPD = constants.c_pd                 # cpd (mo_granules_phys, equal to c_pd)
_RD = constants.R_d_icon
_CVD = _CPD - _RD                     # cvd = cpd - rd
_RD_O_CPD = _RD / _CPD                # rd_o_cpd = rd/cpd
_P0REF = constants.p0ref_icon
# --- mo_tmx_smagorinsky.f90 literals ---
_KAPPA = 0.4                          # compute_mixing_length: kappa = 0.4_wp
_THIRD_ICON = 0.33333                 # (dzh*area)**0.33333_wp
_MEAN_AREA_R2B8 = 97294071.23714285   # compute_scaling_factor_louis [m^2]
_EPS_LOUIS = 1.0e-28                  # eps_louis (division floor) [1/s^2]
_LOUIS_EXP = 4.0                      # (1/(1+b s |Ri|))**4._wp
_FRACT_CUT = 0.5                      # fract_land / fract_ice > 0.5_wp

# --- mo_vdf.f90 / mo_vdf_atmo.f90 coefficients ---
_Z_1BY3 = 1.0 / 3.0                  # mo_vdf.f90:1618
_NORMAL_STRESS = 2.0                 # mo_vdf.f90:1712,1729,1738-1739
_SHEAR_DIAGONAL = 4.0                # mo_vdf_atmo.f90:1464
_SHEAR_OFF_DIAGONAL = 2.0            # mo_vdf_atmo.f90:1467
_SQUARE_EXP = 2.0                    # ICON REAL exponent, see RULES.md T1

# --- elementwise hook the oracle compare swaps for glibc pow (RULES.md A1) ---
_pow = jnp.power


class IconTmxConfig(NamedTuple):
    """ICON TMX settings; defaults = ICON namelist defaults (mo_turb_vdiff_config.f90:143-184)."""
    solver_type: int = 2                     # 1 explicit, 2 implicit
    energy_type: int = 2                     # 1 dry static energy, 2 internal energy
    use_louis: bool = True
    use_louis_land: bool = True
    use_louis_ice: bool = True
    louis_constant_b: float = 4.2            # Louis (1979) b [1]
    use_km_const: bool = False
    km_const: float = 1.0                    # [m^2/s]
    use_scale_turb_energy_flux: bool = False
    scale_turb_energy_flux: float = 1.0      # [1]
    smag_constant: float = 0.23              # [1]
    max_turb_scale: float = 300.0            # [m]
    turb_prandtl: float = 0.33333333333      # [1]
    km_min: float = 0.001                    # [kg/(m s)]
    dissipation_factor: float = 1.0          # KE dissipation -> heat [1] (aes_vdf_nml)
    # RULE 5 widths (icon_switches family, vote V9); 0 = ICON (ICON_TMX_HARD_LIMIT)
    limiter_rel_width: float = 0.01          # MAX limiters: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01    # SQRT(MAX(0, x)): C1 band width*scale
    comparison_rel_width: float = 0.01       # fract_ice > 0.5: C1 step over width*(|a|+|b|)
    ri_abs_width: float = 0.01               # ABS(Ri) -> Ri tanh(Ri/w) [1]
    icon_exact: bool = False                 # True: ICON's form where the default corrects it (icon_tmx_horizontal)


class IconTmxLaneConfig(NamedTuple):
    """``turbulence='icon_tmx'``: ICON's closure and the repo surface layer that feeds it."""

    kernel: IconTmxConfig = IconTmxConfig()
    surface: SurfaceLayerConfig = SurfaceLayerConfig()


def icon_tmx_turbulence(u, v, T, q_v, p_full, p_half, z_full, z_half, T_sfc, q_sfc, rho, dt, config,
                        *, surface_flux):
    """Column-physics half of TMX: own the surface exchange, change nothing (vote X2).

    TMX mixes edge winds and ``w`` across cells, so it runs on the native state after the
    column physics (``dynamics/gcm/icon_nh_tmx.py``) with ``surface_flux`` = ``(tau_x, tau_y,
    shflx, lhflx, ustar)`` as its lower boundary. All tendencies here are zero and
    the diffusivities, not known here, are NaN. The boundary-layer height is the shared diagnostic.
    """
    _, _, shflx, lhflx, ustar = surface_flux
    zero, unknown = jnp.zeros_like(T), jnp.full_like(T, jnp.nan)
    return TurbulenceOutput(du_dt=zero, dv_dt=zero, dT_dt=zero, dq_v_dt=zero, Km=unknown, Kh=unknown,
                            shflx=shflx, lhflx=lhflx, ustar=ustar,
                            h_pbl=diagnose_pbl_height(T, q_v, u, v, p_full, z_full - z_half[:, -1:]),
                            evap_sfc=surface_moisture_flux(config.surface, lhflx, T_sfc))


TMX_WIDTH_FIELDS = ("limiter_rel_width", "positive_part_rel_width", "comparison_rel_width", "ri_abs_width")
ICON_TMX_HARD_LIMIT = {k: 0.0 for k in TMX_WIDTH_FIELDS}


def validate_config(cfg: IconTmxConfig) -> None:
    """Raise on an unknown solver/energy type or a bad width (static config)."""
    if cfg.solver_type not in (1, 2):
        raise ValueError(f"IconTmxConfig.solver_type must be 1 or 2, got {cfg.solver_type!r}")
    if cfg.energy_type not in (1, 2):
        raise ValueError(f"IconTmxConfig.energy_type must be 1 or 2, got {cfg.energy_type!r}")
    for k in TMX_WIDTH_FIELDS:
        validate_smoothing_width(f"IconTmxConfig.{k}", getattr(cfg, k))
    # C1 ranges (vote V33): a wider max_rel band contains the |a| cusp at a = 0 (w >= 2); a
    # wider root bridge contains the |N2| cusp of its scale at mech_prod = 0 (w > 1)
    if cfg.limiter_rel_width >= 2.0:
        raise ValueError(f"IconTmxConfig.limiter_rel_width must be < 2, got {cfg.limiter_rel_width!r}")
    if cfg.positive_part_rel_width > 1.0:
        raise ValueError(f"IconTmxConfig.positive_part_rel_width must be <= 1, got {cfg.positive_part_rel_width!r}")


def _switches(cfg):
    validate_config(cfg)          # static: every kernel taking a cfg checks it (codex round 9)
    w = {k: getattr(cfg, k) for k in ("limiter_rel_width", "positive_part_rel_width", "comparison_rel_width")}
    return Switches(dict(w, presence_width=0.0, temperature_width_K=0.0))


def rturb_prandtl(cfg: IconTmxConfig) -> float:
    """``rturb_prandtl = 1/turb_prandtl`` (mo_turb_vdiff_config.f90:184)."""
    return 1.0 / cfg.turb_prandtl


def _max(sw, a, b):
    """Smooth MAX at a non-zero ``limiter_rel_width``, else gfortran 10.2's MAX (the
    oracle's compiler; ``Switches.max`` carries gfortran 8's NaN rule)."""
    return fmax(a, b) if sw.w["limiter_rel_width"] == 0 else sw.max(a, b)


def _sqrt0(y):
    """ICON's ``SQRT(y)`` with a finite derivative at ``y = 0`` (vote V19): value
    bitwise ``jnp.sqrt`` (``+-0`` kept, NaN and negative arguments as ``SQRT``), the
    derivative at an exactly-zero argument is 0 instead of ``inf`` (zero shear, where
    ``km ~ |S|`` has its physical kink)."""
    zero = y == 0.0
    return jnp.where(zero, y * 0.0, jnp.sqrt(jnp.where(zero, 1.0, y)))


def _pad_ends(x):
    """Half levels 1 and nlev+1 copy their interior neighbours (``Smagorinsky_model``)."""
    return jnp.concatenate([x[:, :1], x, x[:, -1:]], axis=1)


# ---------------------------------------------------------------- mo_tmx_smagorinsky
def mixing_length_sq(dz_ic, geopot_agl_ic, area, smag_constant, max_turb_scale):
    """``compute_mixing_length``: ``l^2 = (F z)^2 / ((F/kappa)^2 + z^2)``,
    ``F = smag_constant MIN(max_turb_scale, (dz_ic area)^0.33333)``, ``z = geopot/g``
    (half levels; ``area`` [ncol])."""
    z_mc = geopot_agl_ic * _RGRAV
    les_filter = smag_constant * fmin(max_turb_scale, _pow(dz_ic * area[:, None], _THIRD_ICON))
    num = _pow(les_filter * z_mc, 2.0)
    den = _pow(les_filter / _KAPPA, 2.0) + _pow(z_mc, 2.0)
    # den = 0 only where les_filter = z = 0 (surface level at smag_constant = 0): value as
    # ICON (0/0), no gradient through it (codex round 9)
    safe = jnp.where(den == 0.0, 1.0, den)
    return jnp.where(den == 0.0, jax.lax.stop_gradient(num / den), num / safe)


def louis_scaling_factor(area):
    """``compute_scaling_factor_louis``: ``mean_area_R2B8 / area``."""
    return _MEAN_AREA_R2B8 / area


def stability_term_classic(mech_prod, bruvais, rpr, positive_part_rel_width):
    """``SQRT(MAX(0, x))``, ``x = 0.5 mech_prod - rPr N2``; at a non-zero width the C1
    :func:`sqrt_positive_part_rel` with the band relative to ``0.5|mech_prod| + rPr|N2|``
    (vote V11)."""
    x = 0.5 * mech_prod - rpr * bruvais
    if positive_part_rel_width == 0:
        return _sqrt0(fmax(x, 0.0))     # MAX(0, x) compiles as (x > 0) ? x : 0 (RULES.md T2)
    return sqrt_positive_part_rel(x, jnp.abs(0.5 * mech_prod) + jnp.abs(rpr * bruvais), positive_part_rel_width)


def stability_term_louis(sw, mech_prod, bruvais, rpr, louis_b, louis_factor, ri_abs_width):
    """``stability_term_louis``: ``Ri = 2 N2 / MAX(eps, mech_prod)``,
    ``f = MAX(1 - Ri rPr, MIN(1, (1/(1 + b s |Ri|))**4))``, ``SQRT(0.5 mech_prod f)``."""
    # MAX(eps, mp) compiles as (mp > eps) ? mp : eps (RULES.md T2); stable_div: no 1/floor**2 in the derivative
    ri = stable_div(2.0 * bruvais, fmax(mech_prod, _EPS_LOUIS))
    louis = fmin(1.0, _pow(1.0 / (1.0 + louis_b * louis_factor * abs_tanh(ri, ri_abs_width)), _LOUIS_EXP))
    if sw.w["limiter_rel_width"] == 0:
        return _sqrt0(0.5 * mech_prod * _max(sw, 1.0 - ri * rpr, louis))
    # Smooth default (vote V30): 0.5 mp moved inside the positively homogeneous max_rel,
    # 0.5 mp (1 - Ri rPr) = 0.5 mp - rPr N2 mp / MAX(eps, mp), so the convective branch
    # carries no Ri and its derivative no 0.5 (1 - Ri rPr) - 0.5 rPr mp dRi/dmp cancellation
    # (float32 gradients were off by 2x at mp = 1e-10).  Equal to the ICON form in exact
    # arithmetic; the eps floor stays hard (V21).
    m = jnp.where(mech_prod > _EPS_LOUIS, 1.0, mech_prod / _EPS_LOUIS)
    return _sqrt0(sw.max(0.5 * mech_prod - rpr * bruvais * m, 0.5 * mech_prod * louis))


def smagorinsky_model(cfg, mech_prod, bruvais, rho_ic, mix_len_sq, louis_factor, fract_land, fract_ice):
    """``Smagorinsky_model``: ``km_ic = rho_ic l^2 S``, ``kh_ic = km_ic rPr`` on the
    interior half levels; the top and surface half levels copy their neighbours.
    ``fract_land`` / ``fract_ice`` [ncol] select the classic term where Louis is off
    for that surface (non-default arms)."""
    sw = _switches(cfg)
    rpr = rturb_prandtl(cfg)
    mp, n2 = mech_prod[:, 1:-1], bruvais[:, 1:-1]
    if not cfg.use_louis:
        st = stability_term_classic(mp, n2, rpr, cfg.positive_part_rel_width)
    else:
        st = stability_term_louis(sw, mp, n2, rpr, cfg.louis_constant_b, louis_factor[:, None], cfg.ri_abs_width)
        if not (cfg.use_louis_land and cfg.use_louis_ice):
            land = jnp.logical_and(not cfg.use_louis_land, fract_land > _FRACT_CUT)   # static mask: exact
            if cfg.use_louis_ice:
                classic = land
            else:
                ice = sw.cgt(fract_ice > _FRACT_CUT, fract_ice, _FRACT_CUT)
                classic = jnp.where(land, 1.0, ice) if sw.diff else land | ice
            st = if_(classic[:, None], stability_term_classic(mp, n2, rpr, cfg.positive_part_rel_width), st)
    km = rho_ic[:, 1:-1] * mix_len_sq[:, 1:-1] * st
    return _pad_ends(km), _pad_ends(km * rpr)


# ---------------------------------------------------------------- mo_vdf_atmo
def constant_eddy_viscosity(rho_ic, km_const, rpr):
    """``Assign_constant_eddy_viscosity``: ``km_ic = rho_ic km_const``, ``kh_ic = km_ic rPr``."""
    km = rho_ic[:, 1:-1] * km_const
    return _pad_ends(km), _pad_ends(km * rpr)


def eddy_viscosity_to_cell(cfg, km_ic):
    """``interpolate_eddy_viscosity2cell``: ``MAX(km_min, (km(k) + km(k+1)) 0.5)``."""
    return eddy_viscosity_floor(cfg, (km_ic[:, :-1] + km_ic[:, 1:]) * 0.5)


def eddy_viscosity_floor(cfg, km):
    """``MAX(km_min, km)``."""
    return _max(_switches(cfg), cfg.km_min, km)


def eddy_viscosity_tmx(cfg, mech_prod, bruvais, rho_ic, mix_len_sq, louis_factor, fract_land, fract_ice):
    """``Compute_diagnostics`` closure branch: Smagorinsky, or the constant viscosity."""
    validate_config(cfg)          # both branches (codex round 10)
    if cfg.use_km_const:
        return constant_eddy_viscosity(rho_ic, cfg.km_const, rturb_prandtl(cfg))
    return smagorinsky_model(cfg, mech_prod, bruvais, rho_ic, mix_len_sq, louis_factor, fract_land, fract_ice)


def geopotential_height_above_ground(zf, zh):
    """``compute_geopotential_height_above_ground``: ``zf - zh(nlev+1)``."""
    return zf - zh[:, -1:]


def static_energy(spec_heat, temp, ghf):
    """``compute_static_energy``: ``cp T + g z``."""
    return spec_heat * temp + _GRAV * ghf


def temp_from_static_energy(spec_heat, energy, ghf):
    """``compute_temp_from_static_energy``: ``(s - g z) / cp``."""
    return (energy - _GRAV * ghf) / spec_heat


def internal_energy_tmx(ghf, qr, qs, qg, temp, qv, qc, qi):
    """``compute_internal_energy``: ``internal_energy(T, qv, qc+qr, qi+qs+qg, 1, 1)
    + g z cvd/cpd`` (mo_aes_thermo)."""
    q_liquid = qc + qr
    q_solid = qi + qs + qg
    return (internal_energy(icon_aes_graupel_constants(), temp, qv, q_liquid, q_solid, 1.0, 1.0)
            + _GRAV * ghf * _CVD / _CPD)


def temp_from_internal_energy_tmx(ghf, qr, qs, qg, energy, qv, qc, qi):
    """``compute_temperature_from_internal_energy``."""
    q_liquid = qc + qr
    q_solid = qi + qs + qg
    u = energy - _GRAV * ghf * _CVD / _CPD
    return t_from_internal_energy(icon_aes_graupel_constants(), u, qv, q_liquid, q_solid, 1.0, 1.0)


def internal_energy_vi(rho, dz, qr, qs, qg, temp, qv, qc, qi):
    """``compute_internal_energy_vi``: column sum of ``internal_energy(.., rho, dz)``,
    accumulated top to bottom as the Fortran loop."""
    e = internal_energy(icon_aes_graupel_constants(), temp, qv, qc + qr, qi + qs + qg, rho, dz)
    uvi = jnp.zeros_like(e[:, 0])
    for k in range(e.shape[1]):
        uvi = uvi + e[:, k]
    return uvi


def virtual_potential_temperature(temp_virt, pres):
    """``get_virtual_potential_temperature``: ``Tv (p0ref/p)**rd_o_cpd``."""
    return temp_virt * _pow(_P0REF / pres, _RD_O_CPD)


def _check_type(name, v):
    if v not in (1, 2):
        raise ValueError(f"{name} must be 1 or 2, got {v!r}")


def surface_energy_flux(energy_type, shflx, ufts, ufvs):
    """``compute_flux_x``: ``shflx cpd/cvd`` (dry static energy) or ``ufts + ufvs``."""
    _check_type("energy_type", energy_type)
    return shflx * _CPD / _CVD if energy_type == 1 else ufts + ufvs


def temp_to_energy(energy_type, temp, ghf, qr, qs, qg, qv, qc, qi):
    """``temp_to_energy`` dispatch (``qv/qc/qi`` = the moisture state it is told to use)."""
    _check_type("energy_type", energy_type)
    if energy_type == 1:
        return static_energy(_CPD, temp, ghf)
    return internal_energy_tmx(ghf, qr, qs, qg, temp, qv, qc, qi)


def energy_to_temp(energy_type, energy, ghf, qr, qs, qg, qv, qc, qi):
    """``energy_to_temp`` dispatch."""
    _check_type("energy_type", energy_type)
    if energy_type == 1:
        return temp_from_static_energy(_CPD, energy, ghf)
    return temp_from_internal_energy_tmx(ghf, qr, qs, qg, energy, qv, qc, qi)


def diffusion_matrix(inv_mair, inv_dz, zk, zprefac=None, lhalflvl=False):
    """``prepare_diffusion_matrix_wp`` (``_mp`` is the same body in mixed precision):
    ``a(k) = -(m zk(k+ca) inv_dz(k+ca) inv_mair(k))``, ``c`` likewise with ``k+cc``,
    ``b = -a - c``; ``a(top) = 0``, ``c(bottom) = 0``.  ``lhalflvl``: ``ca, cc = -1, 0``
    (else ``0, 1``), ICON's indices into ``zk`` / ``inv_dz``."""
    zmulti = 1.0 if zprefac is None else zprefac
    nlev = inv_mair.shape[1]
    ca, cc = (-1, 0) if lhalflvl else (0, 1)
    ka, kc = jnp.arange(1, nlev) + ca, jnp.arange(nlev - 1) + cc     # only the levels ICON reads
    a = -(zmulti * zk[:, ka] * inv_dz[:, ka] * inv_mair[:, 1:])
    c = -(zmulti * zk[:, kc] * inv_dz[:, kc] * inv_mair[:, :-1])
    zero = jnp.zeros_like(inv_mair[:, :1])
    a = jnp.concatenate([zero, a], axis=1)
    c = jnp.concatenate([c, zero], axis=1)
    b = jnp.concatenate([-c[:, :1], -a[:, 1:-1] - c[:, 1:-1], -a[:, -1:]], axis=1)
    return a, b, c


# ---------------------------------------------------------------- mo_tmx_numerics
def diffuse_vertical_explicit(a, b, c, rhs, var, tend):
    """``diffuse_vertical_explicit``: ``tend - a v(k-1) - b v - c v(k+1) + rhs``."""
    mid = tend[:, 1:-1] - a[:, 1:-1] * var[:, :-2] - b[:, 1:-1] * var[:, 1:-1] - c[:, 1:-1] * var[:, 2:] \
        + rhs[:, 1:-1]
    top = tend[:, :1] - b[:, :1] * var[:, :1] - c[:, :1] * var[:, 1:2] + rhs[:, :1]
    bot = tend[:, -1:] - a[:, -1:] * var[:, -2:-1] - b[:, -1:] * var[:, -1:] + rhs[:, -1:]
    return jnp.concatenate([top, mid, bot], axis=1)


def diffuse_vertical_implicit(a, c, bb, rhs, rdtime, var, tend):
    """``diffuse_vertical_implicit``: TDMA solve of ``(rdtime + bb) x + a x(k-1) +
    c x(k+1) = var rdtime + rhs`` (libiconmath ``tdma_solver_vec``), then
    ``tend + (x - var) rdtime``."""
    new_var = thomas_solve(a, rdtime + bb, c, var * rdtime + rhs, operation_order="icon_tdma")
    return tend + (new_var - var) * rdtime


def _solve(solver_type, a, b, c, rhs, rdtime, var, tend):
    _check_type("solver_type", solver_type)
    if solver_type == 1:
        return diffuse_vertical_explicit(a, b, c, rhs, var, tend)
    return diffuse_vertical_implicit(a, c, b, rhs, rdtime, var, tend)


# ---------------------------------------------------------------- mo_nh_vert_interp_les
def _full_to_half_interior(var, wgtfac_c):
    w = wgtfac_c[:, 1:-1]
    return w * var[:, 1:] + (1.0 - w) * var[:, :-1]


def full_to_half(var, wgtfac_c, wgtfacq_c, wgtfacq1_c):
    """``vert_intp_full2half_cell_3d``: linear interior weights, quadratic
    extrapolation to the top (``wgtfacq1_c``, levels 1..3) and surface (``wgtfacq_c``,
    levels nlev, nlev-1, nlev-2)."""
    mid = _full_to_half_interior(var, wgtfac_c)
    top = wgtfacq1_c[:, 0] * var[:, 0] + wgtfacq1_c[:, 1] * var[:, 1] + wgtfacq1_c[:, 2] * var[:, 2]
    bot = wgtfacq_c[:, 0] * var[:, -1] + wgtfacq_c[:, 1] * var[:, -2] + wgtfacq_c[:, 2] * var[:, -3]
    return jnp.concatenate([top[:, None], mid, bot[:, None]], axis=1)


def brunt_vaisala(theta_v, wgtfac_c, wgtfacq_c, wgtfacq1_c, inv_ddqz_z_half):
    """``brunt_vaisala_freq``: ``g (thv(k-1) - thv(k)) inv_dz_half / thv_ic`` on the
    interior half levels; ICON does not write the top and surface half levels, they
    are returned as 0."""
    th_ic = _full_to_half_interior(theta_v, wgtfac_c)
    n2 = _GRAV * (theta_v[:, :-1] - theta_v[:, 1:]) * inv_ddqz_z_half[:, 1:-1] / th_ic
    zero = jnp.zeros_like(n2[:, :1])
    return jnp.concatenate([zero, n2, zero], axis=1)


# ---------------------------------------------------------------- mo_vdf composites
def _bc_rhs(state, top, bottom):
    return jnp.concatenate([top[:, None], jnp.zeros_like(state[:, 1:-1]), bottom[:, None]], axis=1)


def vdiff_tracer(solver_type, dtime, mair, inv_dzh, kh_ic, sfc_flx, state, co2_sign=False):
    """Vertical part of ``Compute_diffusion_hydrometeors`` for one tracer: returns
    ``(tend, new_state)``; ``sfc_flx`` [ncol] enters as ``rhs(nlev) = -sfc_flx/mair``
    (``+`` for CO2), no flux at the top."""
    rdtime = 1.0 / dtime
    inv_mair = 1.0 / mair
    a, b, c = diffusion_matrix(inv_mair, inv_dzh, kh_ic)
    bottom = sfc_flx * inv_mair[:, -1] if co2_sign else -(sfc_flx * inv_mair[:, -1])
    rhs = _bc_rhs(state, 0.0 * inv_mair[:, 0], bottom)
    tend = _solve(solver_type, a, b, c, rhs, rdtime, state, jnp.zeros_like(state))
    return tend, state + tend * dtime


def add_evaporation_mass(dtime, mair, evapotrans, *specific):
    """Air mass after evaporation, and specific contents on it (user decision 2026-12-22).

    ICON keeps ``mair`` fixed, so evaporation displaces dry air. Here the lowest layer gains
    ``-evapotrans * dtime`` (``evapotrans`` positive down, [kg m-2 s-1]); turbulence swaps equal
    masses, so no other layer changes (vote W3). ``specific`` are contents per kg of the OLD total
    (moist) air mass, water with its surface source included (the new states of :func:`vdiff_tracer`): the
    mass of each, and of dry air, is kept. Returns ``(new_mair, *new_specific)``.
    """
    bottom = mair[:, -1]
    new = bottom - evapotrans * dtime
    return (mair.at[:, -1].set(new), *(q.at[:, -1].multiply(bottom / new) for q in specific))


def cv_moist_icon(qv, qc, qi, qr, qs, qg):
    """Isochoric heat capacity of moist air [J/(kg K)] of :func:`internal_energy_tmx`."""
    c = icon_aes_graupel_constants()
    liquid, ice = qc + qr, qi + qs + qg
    return c["cvd"] * (1.0 - liquid - ice - qv) + c["cvv"] * qv + c["clw"] * liquid + c["ci"] * ice


def evaporation_energy_flux(evapotrans, ta):
    """``compute_energy_fluxes`` ``ufvs`` (mo_tmx_surface.f90:916) [W/m^2, positive down], with
    ``ta`` the lowest-level temperature: ICON's air mass is fixed, so vapour displaces dry air."""
    c = icon_aes_graupel_constants()
    return ta * evapotrans * (c["cvv"] - c["cvd"])


def evaporated_temperature(dtime, mair, evapotrans, ta, temp, qv, qc, qi, qr, qs, qg):
    """Lowest-layer temperature once the evaporated mass is really added (vote E2).

    ``temp`` and the contents are the new state of ICON's fixed-mass solve, whose surface flux
    held :func:`evaporation_energy_flux`. The dry-air mass that solve displaced comes back at
    ``ta`` with its heat capacity ``cvd`` (its ``g z`` share cancels: same level), so the added
    vapour has brought ``cvv ta + g z cvd/cpd`` per kg. Other layers are unchanged.
    """
    old = mair[:, -1] * cv_moist_icon(qv, qc, qi, qr, qs, qg)[:, -1]
    back = -evapotrans * dtime * icon_aes_graupel_constants()["cvd"]
    return temp.at[:, -1].set((old * temp[:, -1] + back * ta) / (old + back))


def vdiff_temperature(cfg, dtime, mair, inv_dzh, kh_ic, ghf, shfl, ufts, ufvs, qr, qs, qg,
                      qv, qc, qi, qv_new, qc_new, qi_new, state_ta, horizontal_tend=None):
    """``Compute_diffusion_temperature``: the energy variable of ``cfg.energy_type`` (old
    moisture) is diffused with the surface energy flux, ``horizontal_tend`` (of the same
    variable, ``icon_tmx_horizontal.scalar_tendency``) is added, and the sum is converted
    back with the NEW moisture state; returns ``(tend_ta, new_ta)``."""
    rdtime = 1.0 / dtime
    zfactor = cfg.scale_turb_energy_flux if cfg.use_scale_turb_energy_flux else 1.0
    energy = temp_to_energy(cfg.energy_type, state_ta, ghf, qr, qs, qg, qv, qc, qi)
    sfc_flx = surface_energy_flux(cfg.energy_type, shfl, ufts, ufvs)
    inv_mair = 1.0 / mair
    a, b, c = diffusion_matrix(inv_mair, inv_dzh, kh_ic, zprefac=zfactor)
    rhs = _bc_rhs(energy, 0.0 * zfactor * inv_mair[:, 0], -(sfc_flx * zfactor * inv_mair[:, -1]))
    tend_e = _solve(cfg.solver_type, a, b, c, rhs, rdtime, energy, jnp.zeros_like(energy))
    if horizontal_tend is not None:
        tend_e = tend_e + horizontal_tend
    new_energy = energy + tend_e * dtime
    new_ta = energy_to_temp(cfg.energy_type, new_energy, ghf, qr, qs, qg, qv_new, qc_new, qi_new)
    return (new_ta - state_ta) * rdtime, new_ta


def update_energy_tendencies(dtime, dissipation_factor, mair, cvair, q_snocpymlt, u, u_new, v, v_new,
                             state_ta, tend_ta):
    """``Update_energy_tendencies`` (mo_vdf.f90), ``cvair = cv * mair`` [J m-2 K-1] and
    ``mair`` [kg m-2] as ICON supplies them: kinetic-energy dissipation of the
    wind diffusion, ``0.5 mair f (u^2 - u_new^2 + v^2 - v_new^2) / dt`` [W/m^2], plus
    the snow-on-canopy melt heat ``-q_snocpymlt`` [W/m^2, surface input] in the lowest
    layer, added to the temperature tendency as ``heating / cvair``.  Returns
    ``(heating, dissip_ke, tend_ta, new_ta)``.  Only the fraction ``f = dissipation_factor``
    of the kinetic energy the wind diffusion removes becomes heat; ``(1 - f)`` of it leaves
    the column energy budget, as in ICON (vote V31).  The heat is converted with ``cvair``
    as supplied (ICON's denominator, a snapshot taken before two-moment microphysics and this
    diffusion); measured at the air's current cv the internal-energy change is
    ``heating * mair * cv / cvair`` (V35)."""
    rdtime = 1.0 / dtime
    dke = 0.5 * mair * dissipation_factor * rdtime * (
        _pow(u, 2.0) - _pow(u_new, 2.0) + _pow(v, 2.0) - _pow(v_new, 2.0))
    melt = jnp.concatenate([jnp.zeros_like(dke[:, 1:]), -q_snocpymlt[:, None]], axis=1)
    heating = melt + dke
    tend = tend_ta + heating / cvair
    return heating, dke, tend, state_ta + tend * dtime


def vdiff_vert_wind(dtime, rho_ic, inv_dzh, inv_dzf, km_c, div_c, state, horizontal_tend=None):
    """Vertical part of ``Compute_diffusion_vert_wind`` (mo_vdf.f90:1690-1900).

    Solve implicitly on interfaces 2..nlev, with zero wind and tendency at the
    two bounding interfaces. ``horizontal_tend`` has shape ``[ncol, nlev+1]``.
    The caller performs ICON's ``e_bln_c_s`` edge-to-cell averaging and supplies
    the result before division by density. Interface rows 0 and nlev are ignored.
    Returns ``(tend, new_state)``.
    """
    rdtime = 1.0 / dtime
    inv_rho_ic = 1.0 / rho_ic[:, 1:-1]
    inv_mair_ic = inv_rho_ic * inv_dzh[:, 1:-1]
    stress = km_c * _Z_1BY3 * div_c
    rhs = _NORMAL_STRESS * inv_mair_ic * (stress[:, 1:] - stress[:, :-1])
    # Shift the origin of both coefficient arrays to minlvl=2.
    a, b, c = diffusion_matrix(inv_mair_ic, inv_dzf[:, 1:], km_c[:, 1:],
                               zprefac=_NORMAL_STRESS, lhalflvl=True)
    b = b.at[:, 0].add(_NORMAL_STRESS * km_c[:, 0] * inv_dzf[:, 0] * inv_mair_ic[:, 0])
    b = b.at[:, -1].add(_NORMAL_STRESS * km_c[:, -1] * inv_dzf[:, -1] * inv_mair_ic[:, -1])
    w = state[:, 1:-1]
    tend = diffuse_vertical_implicit(a, c, b, rhs, rdtime, w, jnp.zeros_like(w))
    if horizontal_tend is not None:
        tend = tend + inv_rho_ic * horizontal_tend[:, 1:-1]
    zero = jnp.zeros_like(state[:, :1])
    return (jnp.concatenate((zero, tend, zero), axis=1),
            jnp.concatenate((zero, w + tend * dtime, zero), axis=1))


def vdiff_hor_wind(solver_type, dtime, rho_e, inv_dzf_e, inv_dzh_e, km_ie, w_difference,
                   inv_dual_edge_length, flux_dn_e, tot_tend, vn):
    """Vertical part of ``Compute_diffusion_hor_wind`` on edge-normal columns.

    Supply the horizontal w gradient as ``(w_difference, inv_dual_edge_length)``,
    so the flux can be evaluated as ``(Km * inverse_length) * difference`` in
    ICON's order. The difference lives on half levels. ``flux_dn_e`` is the
    bottom normal stress and ``tot_tend`` is the horizontal edge tendency.
    Returns the updated edge tendency on full levels.
    """
    rdtime = 1.0 / dtime
    inv_rhoe = 1.0 / rho_e
    inv_maire_mid = inv_dzf_e[:, 1:-1] * inv_rhoe[:, 1:-1]
    km_dw = km_ie[:, 1:-1] * inv_dual_edge_length[:, None]
    dw = w_difference[:, 1:-1]
    flux = km_dw * dw
    rhs_mid = (flux[:, :-1] - flux[:, 1:]) * inv_maire_mid
    inv_maire_top = inv_rhoe[:, :1] * inv_dzf_e[:, :1]
    rhs_top = ((-km_ie[:, 1:2] * inv_dual_edge_length[:, None]) * dw[:, :1]) * inv_maire_top
    inv_maire_bottom = inv_rhoe[:, -1:] * inv_dzf_e[:, -1:]
    rhs_bottom = flux[:, -1:] * inv_maire_bottom - flux_dn_e[:, None] * inv_maire_bottom
    rhs = jnp.concatenate((rhs_top, rhs_mid, rhs_bottom), axis=1)
    inv_maire = jnp.concatenate((inv_maire_top, inv_maire_mid, inv_maire_bottom), axis=1)
    a, b, c = diffusion_matrix(inv_maire, inv_dzh_e, km_ie)
    return _solve(solver_type, a, b, c, rhs, rdtime, vn, tot_tend)


def compute_shear(vel_grad):
    """Pointwise ``compute_shear`` (mo_vdf_atmo.f90:1459-1473).

    ``vel_grad[..., i, j]`` carries ICON tensor component (i+1,j+1). Returns
    shear and the trace of the strain rate (ICON's ``div_of_stress``).
    """
    d11, d22, d33 = vel_grad[..., 0, 0], vel_grad[..., 1, 1], vel_grad[..., 2, 2]
    d12 = vel_grad[..., 0, 1] + vel_grad[..., 1, 0]
    d13 = vel_grad[..., 0, 2] + vel_grad[..., 2, 0]
    d23 = vel_grad[..., 1, 2] + vel_grad[..., 2, 1]
    diagonal = _pow(d11, _SQUARE_EXP) + _pow(d22, _SQUARE_EXP) + _pow(d33, _SQUARE_EXP)
    off_diagonal = _pow(d12, _SQUARE_EXP) + _pow(d13, _SQUARE_EXP) + _pow(d23, _SQUARE_EXP)
    shear = _SHEAR_DIAGONAL * diagonal + _SHEAR_OFF_DIAGONAL * off_diagonal
    return shear, d11 + d22 + d33


def shear_from_kinematics(hdef2, hdiv, d13, d23, d33):
    """:func:`compute_shear` from the shared horizontal kinematics (user decision 2026-12-17).

    ``hdef2``, ``hdiv`` are ``grids.horizontal_kinematics.horizontal_deformation_divergence``;
    ``d13 = du/dz + dw/dx``, ``d23 = dv/dz + dw/dy`` and ``d33 = dw/dz`` on the same points.
    ``4 (d11^2 + d22^2) + 2 d12^2 = 2 (hdef2 + hdiv^2)`` exactly. Returns ``(shear, div)``.
    """
    return (2.0 * (hdef2 + hdiv**2 + d13**2 + d23**2) + _SHEAR_DIAGONAL * d33**2, hdiv + d33)


def update_viscosity_diagnostics(cfg, km_ic, kh_ic, km_sfc, kh_sfc):
    """Full-level Km and Kh from ``mo_vdf.Update_diagnostics``, excluding tile diagnostics.

    ICON's ``jk+1`` shift drops the model-top interface ``km_ic[:, 0]`` and
    the corresponding Kh interface.
    """
    if cfg.use_km_const:
        km_sfc = jnp.full_like(km_ic[:, 0], cfg.km_const)
        kh_sfc = jnp.full_like(kh_ic[:, 0], cfg.km_const * rturb_prandtl(cfg))
    return (jnp.concatenate((km_ic[:, 1:-1], km_sfc[:, None]), axis=1),
            jnp.concatenate((kh_ic[:, 1:-1], kh_sfc[:, None]), axis=1))


def update_column_energy_diagnostics(dtime, rho, dz, ghf, qr, qs, qg, temp, qv, qc, qi,
                                     temp_new, qv_new, qc_new, qi_new, dissip_ke):
    """Return ``(ctgzvi, dissip_ke_vi, int_energy_vi_tend)`` (mo_vdf_atmo.f90:562-604)."""
    ctgz = static_energy(_CPD, temp_new, ghf)
    old_ie = internal_energy_vi(rho, dz, qr, qs, qg, temp, qv, qc, qi)
    new_ie = internal_energy_vi(rho, dz, qr, qs, qg, temp_new, qv_new, qc_new, qi_new)
    ctgzvi = jnp.zeros_like(ctgz[:, 0])
    dissip_ke_vi = jnp.zeros_like(dissip_ke[:, 0])
    for k in range(ctgz.shape[1]):
        ctgzvi = ctgzvi + ctgz[:, k] * rho[:, k] * dz[:, k]
        dissip_ke_vi = dissip_ke_vi + dissip_ke[:, k]
    return ctgzvi, dissip_ke_vi, (new_ie - old_ie) / dtime


def compute_column_diagnostics(cfg, zf, zh, temp, temp_virt, pres, rho, wgtfac_c, wgtfacq_c,
                               wgtfacq1_c, inv_dzh, shear, div_c, mix_len_sq, louis_factor,
                               fract_land, fract_ice):
    """Vertical chain of ``mo_vdf_atmo.Compute_diagnostics``.

    ``shear`` is already horizontally averaged to full-level cells, and
    ``div_c`` is the full-level cell stress divergence. Mixing lengths and
    Louis factors are supplied from the initialization kernels.

    KNOWN DIFFERENCE: the default inherits the smooth Smagorinsky switches.
    The V41 ``louis_ice_off`` fixture has a maximum ``kh_ic`` gap of 123.9
    kg m-1 s-1 in the ice ramp. The existing hard-limit widths recover ICON.
    """
    ghf = geopotential_height_above_ground(zf, zh)
    ctgz = static_energy(_CPD, temp, ghf)
    theta_v = virtual_potential_temperature(temp_virt, pres)
    rho_ic = full_to_half(rho, wgtfac_c, wgtfacq_c, wgtfacq1_c)
    bruvais = brunt_vaisala(theta_v, wgtfac_c, wgtfacq_c, wgtfacq1_c, inv_dzh)
    shear_ic = _full_to_half_interior(shear, wgtfac_c)
    zero = jnp.zeros_like(shear[:, :1])
    mech_prod = jnp.concatenate((zero, shear_ic, zero), axis=1)
    km_ic, kh_ic = eddy_viscosity_tmx(cfg, mech_prod, bruvais, rho_ic, mix_len_sq, louis_factor,
                                     fract_land, fract_ice)
    km_c = eddy_viscosity_to_cell(cfg, km_ic)
    return dict(ghf=ghf, ctgz=ctgz, theta_v=theta_v, rho_ic=rho_ic, bruvais=bruvais, div_c=div_c,
                mech_prod=mech_prod, km_ic=km_ic, kh_ic=kh_ic, km_c=km_c)


def tmx_column_step(cfg, dtime, *, mair, cvair, inv_dzh, inv_dzf, kh_ic, km_c, ghf,
                    evapotrans, shfl, ufts, ufvs, q_snocpymlt, qr, qs, qg, qv, qc, qi, temp,
                    rho_ic, div_c, w, rho_e, inv_dzf_e, inv_dzh_e, km_ie, w_difference,
                    inv_dual_edge_length, flux_dn_e, tot_tend, vn, u, v, reconstruct_uv,
                    horizontal_tend=None, co2=None):
    """Column diffusion sequence of ``mo_vdf.Compute`` (mo_vdf.f90:240-272).

    The caller supplies the start-of-step diagnostics and surface fluxes.
    ``reconstruct_uv`` maps edge tendencies to cell (u, v) tendencies as a JAX
    callable. ``co2``, when supplied, is the pair (state, surface flux). The
    result includes the edge tendency under ``vn``, (tendency, new state) pairs
    for the cell fields, and the two heating fields.
    """
    zero_flux = jnp.zeros_like(evapotrans)
    qv_result = vdiff_tracer(cfg.solver_type, dtime, mair, inv_dzh, kh_ic, evapotrans, qv)
    qc_result = vdiff_tracer(cfg.solver_type, dtime, mair, inv_dzh, kh_ic, zero_flux, qc)
    qi_result = vdiff_tracer(cfg.solver_type, dtime, mair, inv_dzh, kh_ic, zero_flux, qi)
    tracers = dict(qv=qv_result, qc=qc_result, qi=qi_result)
    if co2 is not None:
        state, flux = co2
        tracers["co2"] = vdiff_tracer(
            cfg.solver_type, dtime, mair, inv_dzh, kh_ic, flux, state, co2_sign=True)
    tend_ta, _ = vdiff_temperature(
        cfg, dtime, mair, inv_dzh, kh_ic, ghf, shfl, ufts, ufvs, qr, qs, qg,
        qv, qc, qi, qv_result[1], qc_result[1], qi_result[1], temp)
    tend_vn = vdiff_hor_wind(
        cfg.solver_type, dtime, rho_e, inv_dzf_e, inv_dzh_e, km_ie, w_difference,
        inv_dual_edge_length, flux_dn_e, tot_tend, vn)
    tend_u, tend_v = reconstruct_uv(tend_vn)
    new_u, new_v = u + tend_u * dtime, v + tend_v * dtime
    w_result = vdiff_vert_wind(dtime, rho_ic, inv_dzh, inv_dzf, km_c, div_c, w, horizontal_tend)
    heating, dissip_ke, tend_ta, new_ta = update_energy_tendencies(
        dtime, cfg.dissipation_factor, mair, cvair, q_snocpymlt, u, new_u, v, new_v, temp, tend_ta)
    return dict(tracers, temp=(tend_ta, new_ta), vn=tend_vn, u=(tend_u, new_u), v=(tend_v, new_v),
                w=w_result, heating=heating, dissip_ke=dissip_ke)
