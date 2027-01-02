"""Spectral Primitive Equation Model using spherical harmonic transforms.

Solves the hydrostatic primitive equations on the sphere using the
vorticity-divergence formulation with pseudospectral (transform) method
in sigma-pressure coordinates.

Prognostic variables (in spectral space):
    vor_hat  : Relative vorticity SH coefficients, (n_sh, nlev)
    div_hat  : Divergence SH coefficients, (n_sh, nlev)
    T_hat    : Temperature SH coefficients, (n_sh, nlev)
    lnps_hat : Log(surface pressure) SH coefficients, (n_sh,)

Equations (vorticity-divergence form, Bourke 1972):
    d(vor)/dt  = -div((vor+f)*v) + curl(vert_adv)
    d(div)/dt  = curl((vor+f)*v) - lap(K + Phi + R_d*T_v*lnps) + div(vert_adv)
    d(T)/dt    = -div(T*v) + T*div(v) - sigma_dot*dT/dsigma + kappa*T_v*omega/p
    (T_v = T (1 + (R_v/R_d - 1) q_v), CAM-EUL; Phi integrated with T_v)
    d(lnps)/dt = -integral((div + v·grad(lnps))*dsigma)   [flux form,
                 Hoskins & Simmons 1975; equals -(1/p_s)·integral(div(v·dp))]

References
----------
- Bourke, W. (1972). An Efficient, One-Level, Primitive-Equation Spectral
  Model. Monthly Weather Review, 100, 683-689.
- Hack, J. J. & Jakob, R. (1992). Description of a Global Shallow Water
  Model Based on the Spectral Transform Method. NCAR TN-343+STR.
- Hoskins, B. J. & Simmons, A. J. (1975). A multi-layer spectral model
  and the semi-implicit method. Quart. J. R. Met. Soc., 101, 637-655.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.dynamics.gcm.hybrid_gravity import build_hybrid_gravity_operator
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import moist_density_temperature
from legoesm.core.conservation import (
    CONDENSATE_TRACERS,
    aam_column_from_layer_mass,
    apply_physics_water_mass,
    apply_water_positivity,
    conservation_accumulator,
    dry_surface_pressure,
    gridded_energy_fixer_dT,
    shift_ps_keep_tracer_mass,
)
from legoesm.core.field import Field
from legoesm.core.precision import match_leaf_dtypes, resolve_dtype, round_to
from legoesm.core.sponge import sigma_sponge_taper
from legoesm.core.state import HOST_OMEGA_FORCING_KEY, HydrostaticState
from legoesm.core.tracers import N_INACT_TRACER, PARTICLE_LIQUID_PARENTS
from legoesm.grids.gaussian import (
    GaussianGrid,
    create_gaussian_grid,
    dealiasing_mask,
    sh_analysis,
    sh_analysis_3d,
    sh_analysis_multi_3d,
    sh_synthesis,
    sh_wind_laplacian_eigenvalue,
    sh_synthesis_3d,
    sh_synthesis_H,
    sh_synthesis_uv_and_scalars_3d,
    spectral_gradient_3d,
    spectral_hyperdiffusion_3d,
    uv_from_vordiv_3d,
    vordiv_from_uv_3d,
)

# Spectral PE's name for the shared exponential filter (one implementation in
# grids.gaussian, also used by spectral SW / NH); kept under this name because
# the AIMIP / SFNO / training drivers import it from here.
from legoesm.grids.gaussian import exponential_spectral_filter as compute_spectral_filter
from legoesm.grids.vertical import (
    HybridSigmaPressureCoordinate,
    SigmaCoordinate,
    compute_geopotential,
    compute_geopotential_hybrid,
    compute_mass_flux_from_cumsum,
    compute_omega_hybrid,
    dp_from_hybrid,
    local_quadratic_dT_dp,
    pressure_from_hybrid,
    sb81_full_level_ln_p,
    sb81_omega_over_p_dyn,
    sb81_omega_over_p_dyn_sigma,
    vertical_advection,
    vertical_advection_hybrid,
    vertical_advection_hybrid_sb,
    vertical_advection_sigma_sb,
    vertical_advection_tracer,
)
from legoesm.parallel.metal import place_spectral_grid
from legoesm.timestepping.dispatch import dispatch_integrator
from legoesm.timestepping.integration import (
    physics_requires_phys_state,
    refuse_unthreaded_stateful_physics,
)
from legoesm.timestepping.semi_implicit import (
    ROSENBROCK3_GAMMA,
    euler_si_step,
    leapfrog_si_step,
    precompute_si_matrices,
    rosenbrock3_step,
    ssp_rk3_step_si,
)
from legoesm.timestepping.time_filters import robert_asselin_filter

from legoesm import constants

# Log-surface-pressure clamp bounds [ln Pa].  Pure host constants — use
# ``math.log`` (not ``jnp.log``) so this module imports without dispatching a
# device computation.  An eager ``float(jnp.log(...))`` here compiles a tiny
# HLO at import time, which (a) wastes a compile on every backend and (b)
# hard-crashes the Apple/Metal backend ("unknown attribute code") before any
# model is even constructed, taking down the whole physics/driver import chain.
_LNPS_MIN = math.log(100.0)
_LNPS_MAX = math.log(2.0e6)
# Softplus transition width [ln Pa] for the two-sided lnps clamp.  The
# UNSCALED softplus has a ~1 ln-unit transition zone: ln(1e5 Pa) sits only
# 3 ln-units below _LNPS_MAX, so softplus(-3) ≈ 0.049 subtracted 1e5 Pa
# down to 95333 Pa — a 4.8% bias deep in the physical interior.  The
# scaled form (same pattern as the T_min clamp) is identity to fp64
# precision more than ~10·scale inside the bounds.
_LNPS_CLIP_SCALE = 0.05
_COS_LAT_MIN = 1.0e-6
# --- top sponge profile (CAM-SE dyn_comp.F90, nu_scale_top for ptop > 300 Pa) ---
# Per-level multipliers of nu_top for levels k = 0 (model top), 1, 2.
_CAM_SE_NU_SCALE_TOP = (4.0, 2.0, 1.0)

# --- CAM-EUL reference dissipation (DCMIP 2008 test-case document,
# Jablonowski et al., 29 May 2008, Sect. 2.1, Table 4) ---
# del4 coefficient K4 [m^4/s] of the spectral-transform Eulerian core
# (CAM3.5 EUL) per triangular truncation.  That reference keeps every
# n <= N (no 2/3 state truncation: the quadratic Gaussian grid makes the
# quadratic transform products alias-free) and carries NO exponential
# spectral filter.  Single source of the table: the test matrix and the
# drivers import it; a truncation it does not list is refused, never
# interpolated (no cited scaling law).
CAM_EUL_DCMIP2008_K4: dict[int, float] = {
    21: 2.0e16, 42: 1.0e16, 85: 1.0e15, 106: 0.5e15, 170: 1.5e14, 340: 1.5e13,
}


def cam_eul_dcmip2008_dissipation(n_max: int) -> dict:
    """SpectralPEConfig dissipation fields of the CAM-EUL reference at
    ``T<n_max>``: DCMIP 2008 Table 4 del4 K4 (``hyperdiff_order=2``), no
    exponential spectral filter, full band (``dealiasing_fraction=1.0``).

    Raises ``ValueError`` for a truncation Table 4 does not list.  Usage:
    ``SpectralPEConfig(**cam_eul_dcmip2008_dissipation(21), ...)``.  The
    reference's del2 K2 = 2.5e5 m^2/s on the top three levels is NOT part
    of this (SpectralPEConfig has no per-level del2; the CAM-SE top sponge
    ``sponge_del2_nu_top_m2s`` is a different scheme).
    """
    n_max = int(n_max)
    if n_max not in CAM_EUL_DCMIP2008_K4:
        raise ValueError(
            f"spectral T{n_max}: DCMIP 2008 Table 4 lists CAM-EUL del4 K4 only "
            f"for T{sorted(CAM_EUL_DCMIP2008_K4)}; refusing to guess one")
    return dict(hyperdiff_coeff=CAM_EUL_DCMIP2008_K4[n_max], hyperdiff_order=2,
                spectral_filter_strength=0.0, dealiasing_fraction=1.0)


def soft_clip_lnps(lnps_raw: jax.Array) -> jax.Array:
    """Two-sided C∞ clamp of ln(p_s) to [_LNPS_MIN, _LNPS_MAX].

    Scaled softplus: identity to fp64 precision in the interior, smooth
    pull-up/pull-down only within ~10·_LNPS_CLIP_SCALE ln-units of the
    bounds.  Module-level so the interior-identity property is directly
    unit-testable (the unscaled version silently mapped 1e5 Pa → 95333 Pa).
    """
    return (lnps_raw
            + _LNPS_CLIP_SCALE * jax.nn.softplus((_LNPS_MIN - lnps_raw) / _LNPS_CLIP_SCALE)
            - _LNPS_CLIP_SCALE * jax.nn.softplus((lnps_raw - _LNPS_MAX) / _LNPS_CLIP_SCALE))

# Sentinel distinguishing "no forcing arg" (3-arg physics_fn) from a forcing
# value of None (4-arg) in SpectralPrimitiveEquationModel._make_tendency_fn.
_NO_FORCING = object()


def _emits_sfc_precip(physics_fn) -> bool:
    """True for a physics fn that accepts ``return_sfc_precip=True`` and then
    also returns its surface precip (#2277; static: read at trace time)."""
    return bool(getattr(physics_fn, "_emits_sfc_precip", False))


# =============================================================================
# State and config
# =============================================================================

class SpectralHydrostaticState(NamedTuple):
    """State for the spectral hydrostatic primitive equations.

    3D spectral fields: shape (n_sh, nlev) complex128
    2D spectral fields: shape (n_sh,) complex128

    Tracers (optional): a ``dict[str, Field]`` mapping tracer name
    (``"q_v"``, ``"q_c"``, ``"q_r"``, ...) to a grid-space ``Field``
    of shape ``(n_lat, n_lon, nlev)``.  The spectral PE time-integration
    loop does NOT yet apply tracer tendencies — the field exists so
    physics bridges (radiation, convection, microphysics) can read
    ``q_v`` directly from the state without a duck-typed wrapper.
    Adding tracer advection / time-stepping is the dedicated "spectral
    PE tracers" follow-up.  Mirrors :class:`HydrostaticState.tracers`.
    """
    vor_hat: Field    # Spectral relative vorticity [1/s]
    div_hat: Field    # Spectral divergence [1/s]
    T_hat: Field      # Spectral temperature [K]
    lnps_hat: Field   # Spectral log(surface pressure) [-]
    phis_hat: Field   # Spectral surface geopotential [m^2/s^2] (static)
    tracers: dict | None = None  # name → grid-space Field (n_lat, n_lon, nlev)


_SPECTRAL_COEFF_NAMES = ("vor_hat", "div_hat", "T_hat", "lnps_hat", "phis_hat")


def reconstruct_spectral_state_from_npz(
    d, *, template: SpectralHydrostaticState | None = None, option_names=(),
):
    """Rebuild a :class:`SpectralHydrostaticState` + ``(step, day)`` from a saved
    spectral checkpoint dict ``d`` (the keys ``ModelDriver.save_checkpoint`` writes
    for a ``discretization='spectral'`` run: the five ``*_hat`` complex coefficient
    arrays + ``spectral_layout`` marker + ``step``/``day`` + optional grid-space
    ``tracer_names``/``trc_*``).

    Single canonical reconstruction used by BOTH the in-driver restart
    (``ModelDriver._load_checkpoint``, ``template=self.state`` → reuse the configured
    Field metadata + VALIDATE shapes + refuse to silently drop water) AND the
    standalone offline loader (``driver.restart.load_restart`` / the one-shot compare
    CLI, ``template=None`` → plain ``Field``-wrapped coefficients, since the spectral
    Fields carry no layout-specific metadata).  Raises if ``d`` is not a spectral
    checkpoint (missing the ``spectral_layout`` marker).
    """
    keys = d.files if hasattr(d, "files") else d
    if "spectral_layout" not in keys:
        raise ValueError(
            "reconstruct_spectral_state_from_npz: not a spectral checkpoint "
            "(missing the 'spectral_layout' marker)."
        )

    def _early_name(n):
        return n.decode() if isinstance(n, bytes | np.bytes_) else str(n)

    def _load_coeff(arr_in):
        """jnp.asarray with a LOUD x64 guard: complex128 coefficients silently
        downcast to complex64 when JAX x64 is disabled — the spectral transforms
        require x64 (Codex iter 92), so refuse rather than corrupt the restart."""
        src = np.asarray(arr_in)
        out = jnp.asarray(arr_in)
        if np.iscomplexobj(src) and src.dtype == np.complex128 and \
                out.dtype != jnp.complex128:
            raise TypeError(
                "spectral checkpoint is complex128 but JAX x64 is disabled — set "
                "JAX_ENABLE_X64=1 (spectral transforms require it); refusing to "
                "silently downcast the coefficients to complex64."
            )
        return out

    # Refuse an old-convention droplet number BEFORE loading anything.
    # Droplet number is stored PER MASS [1/kg] since 2026-08-14; an older
    # checkpoint holds it per VOLUME with nothing else to tell the two apart,
    # and reloading it as-is scales every droplet count by the air density.
    # Mirrors the MPAS restart refusal.
    _early_names = ([_early_name(n) for n in d["tracer_names"]]
                    if "tracer_names" in keys else [])
    if any(n in ("N_c", "N_r") for n in _early_names):
        _stamp = (str(np.asarray(d["number_convention"]).item())
                  if "number_convention" in keys else None)
        if _stamp != "per_mass":
            raise ValueError(
                "spectral checkpoint carries cloud/rain droplet number "
                "written under the old PER-VOLUME convention (no "
                "'number_convention' stamp); the model now stores them "
                "PER MASS [1/kg]. Re-run from the initial state, or divide "
                "the stored N_c/N_r by air density and add "
                "number_convention='per_mass' to the file."
            )

    fields = {}
    for name in _SPECTRAL_COEFF_NAMES:
        arr = _load_coeff(d[name])
        if template is not None:
            cur = getattr(template, name)
            if arr.shape != cur.data.shape:
                raise ValueError(
                    f"spectral checkpoint {name} shape {tuple(arr.shape)} != "
                    f"configured state {tuple(cur.data.shape)} (resolution/nlev "
                    f"mismatch)."
                )
            fields[name] = cur.replace(data=arr)
        else:
            fields[name] = Field(arr)

    # tracer_names may be a NumPy string OR byte-string array (dtype-dependent) —
    # decode bytes so the trc_<name> lookup key is correct (Codex iter 92).
    def _name(n):
        return n.decode() if isinstance(n, bytes | np.bytes_) else str(n)

    tracers = None
    names = [_name(n) for n in d["tracer_names"]] if "tracer_names" in keys else None
    if template is not None:
        absent = [name for name, _ in PARTICLE_LIQUID_PARENTS
                  if (name in (names or ()) or f"trc_{name}" in keys)
                  and name not in (template.tracers or {})]
        if absent:
            raise ValueError(f"Checkpoint carries option tracers {absent} absent from the configured run.")
    selected = tuple(dict.fromkeys((*option_names, N_INACT_TRACER)))
    for name in selected:
        if (name in (names or ())) != (f"trc_{name}" in keys):
            raise ValueError(
                f"spectral checkpoint {name} leaf and tracer_names disagree.")
    if names is not None:
        if template is not None:
            if template.tracers is None:
                raise ValueError(
                    f"spectral checkpoint carries tracers {names} but the configured "
                    "run has none — refusing to silently drop water."
                )
            missing_options = set(selected).intersection(template.tracers).difference(names)
            expected = set(template.tracers).difference(missing_options)
            if set(names) != expected:
                raise ValueError(
                    f"spectral checkpoint tracers {sorted(names)} != configured "
                    f"{sorted(template.tracers)} — refusing to add/drop a tracer "
                    "across restart (a different run)."
                )
        tracers = {}
        for k in names:
            arr = _load_coeff(d[f"trc_{k}"])
            if template is not None:
                cur_t = template.tracers[k]
                if arr.shape != cur_t.data.shape:
                    raise ValueError(
                        f"spectral checkpoint tracer {k} shape {tuple(arr.shape)} != "
                        f"configured {tuple(cur_t.data.shape)} (resolution/nlev "
                        "mismatch)."
                    )
                tracers[k] = cur_t.replace(data=arr)
            else:
                tracers[k] = Field(arr)
        if template is not None:
            for name in template.tracers:
                if name in missing_options:
                    tracer = template.tracers[name]
                    tracers[name] = tracer.replace(data=jnp.zeros_like(tracer.data))
    elif template is not None and template.tracers is not None:
        # The checkpoint carries NO tracers but the configured run is moist — a
        # bit-exact spectral save always writes tracer_names for a moist run, so
        # this is a dry-checkpoint-vs-moist-run mismatch; refuse to invent water
        # (the symmetric guard to the drop-water raise above) (Codex iter 92).
        raise ValueError(
            f"spectral checkpoint carries NO tracers but the configured run has "
            f"{sorted(template.tracers)} — refusing to silently invent water "
            "(a different run)."
        )

    state = (
        template._replace(tracers=tracers, **fields) if template is not None
        else SpectralHydrostaticState(tracers=tracers, **fields)
    )
    return state, int(d["step"]), float(d["day"])


class SpectralPEConfig(NamedTuple):
    """Configuration for spectral primitive equation model."""
    g: float = constants.g
    hyperdiff_coeff: float = 0.0
    hyperdiff_order: int = 2
    # #1354/#1515: column-conserving tracer positivity BORROW (shared MPAS form).
    # Default TRUE — this lane previously had NO tracer floor, so spectral
    # transport (Gibbs ringing) left negative water; the borrow moves the
    # deficit between levels, conserving each species' column integral and
    # leaving the spectral T untouched (frozen-MSE-neutral for vapour AND
    # condensate).  False restores the plain max(q,0).  The energy-consistent
    # hard-floor T correction is not available here (T is spectral); the borrow
    # is the energy-consistent path on this lane.
    conservative_tracer_clamp: bool = True
    time_integrator: str = "ssp_rk3"  # "ssp_rk3", "ssp_rk34", or "ssp_rk54"
    semi_implicit: bool = False      # Use Hoskins-Simmons semi-implicit
    si_T_ref: float = 300.0         # Reference temperature for linearization [K]
    si_alpha: float = 0.5           # Implicitness (0.5 = Crank-Nicolson)
    si_substeps: int = 1            # Internal SI substeps per external model step
    si_hyperdiff_boost: float = 1.0  # Multiply hyperdiffusion in SI mode
    # Sponge layer (implicit multiplicative filter at model top)
    sponge_sigma: float = 0.1       # Sigma below which sponge is active (damps above)
    sponge_tau: float = 0.0         # E-folding time at model top [s] (0 = off)
    # Level-dependent hyperdiffusion scaling (stronger at low pressures)
    hyperdiff_pscale: float = 0.0   # Power-law exponent: nu_k = nu * (p_ref/p_k)^exp (0 = off)
    # Temperature floor (positivity protection)
    T_min: float = 50.0             # Minimum temperature [K]
    # Post-step spectral filter (damps highest wavenumbers)
    spectral_filter_order: int = 8   # Sharpness of spectral filter
    spectral_filter_strength: float = 0.0  # Retention at n=n_max (0=off, 0.01=aggressive)
    # Tendency + state truncation to n <= floor(fraction * n_max).  DEFAULT
    # 1.0 = keep every n <= N, as CAM-EUL does (user decision 2026-11-27,
    # "option 1"): the quadratic Gaussian transform grid
    # (create_gaussian_grid default, n_lat >= (3N+1)/2, n_lon >= 3N+1) makes
    # the quadratic transform products alias-free (higher-order products,
    # e.g. the cubic terms, can still alias); the del4 damps the small
    # scales (cam_eul_dcmip2008_dissipation).  0.667 = the Orszag 2/3 cut (the
    # pre-2026-11-27 default; trained AIMIP/NeuralGCM pipelines pin it).
    dealiasing_fraction: float = 1.0
    # Implicit (multiplicative) hyperdiffusion.  Applied as a post-step
    # filter: coeff_new = coeff_old * exp(-nu * [n(n+1)/a^2]^p * dt).
    # This is UNCONDITIONALLY STABLE, unlike explicit (tendency-based)
    # hyperdiffusion which is unstable with leapfrog time integration.
    # Set implicit_hyperdiff=True to use this instead of explicit.
    implicit_hyperdiff: bool = False
    # Robert-Asselin-Williams filter for leapfrog (controls computational mode)
    robert_asselin_coeff: float = 0.05  # Filter coefficient γ (0 = off, 0.05-0.1 typical)
    # Williams 2009 α parameter.  0.53 is conditionally stable and is
    # the recommended practical RAW choice; 0.5 conserves the
    # three-time-level mean exactly but is unconditionally unstable.
    # 1.0 recovers the original Robert-Asselin filter (3rd-order phase
    # error retained).
    robert_asselin_alpha: float = 0.53
    # Iter-3: optional initial-mass anchor for the spectral primitive
    # equations.  When ``fix_mass`` is on and
    # ``anchor_mass_to_initial`` is True, ``step()`` snapshots the
    # initial total dry mass (∫ p_s dA, fp64) on first call and rescales
    # ``lnps_hat[0]`` after each step so the global integral returns to
    # the snapshot.  Mirrors ``primitive_eq_cdgrid``/``primitive_eq_latlon_cgrid``
    # behaviour.  Disabled by default to preserve pre-iter-3 baseline
    # numerics for tests that intentionally measure drift.
    fix_mass: bool = False
    anchor_mass_to_initial: bool = False
    # CAM-style global total-energy fixer (DycoreConfig.energy_fixer, F15):
    # the energy the dynamics window lost (RK + sponge / filter / truncation /
    # hyperdiffusion) comes back as ONE uniform heating before the physics.
    # Honoured by the column-split step only (composable physics P4); the
    # legacy step refuses it at the factory (refuse_unwired_energy_fixer).
    energy_fixer: bool = False
    # Vertical advection for u, v, T on BOTH vertical coordinates (sigma and
    # hybrid): "sb_centered" (DEFAULT — Simmons-Burridge energy-conserving
    # pairing; sigma via vertical_advection_sigma_sb, hybrid via
    # vertical_advection_hybrid_sb) or "upwind" (legacy, NOT recommended:
    # measured -0.48 K/day mass-weighted global-mean T leak at T63L8 and it
    # destroys 62% of the atmosphere's vertical T structure in 5 days).
    # Selecting "upwind" emits a RuntimeWarning at tendency-build time.
    # Tracers select their continuity-paired reconstruction independently.
    vertical_advection_scheme: str = "sb_centered"
    # Return the KE removed by the vor/div hyperdiffusion, the sponge and the
    # spectral filter as local frictional heating (standard GCM practice,
    # ~0.5-2 W/m^2 at T63). DEFAULT ON — disabling it leaves the total-energy
    # budget open, and warns.
    frictional_heating: bool = True
    # main's T24a tracer fields first, then this branch's additions: keeps main's positional order.
    # Appended after existing fields to preserve positional construction.
    tracer_vertical_scheme: Literal["sb", "van_leer"] = "sb"
    tracer_van_leer_width: float = 1e-10  # Mixing-ratio increments [kg/kg]
    tracer_van_leer_flux_width: float = 1e-6  # Mass flux [Pa/s]
    # CAM-SE top Laplacian sponge: del2 viscosity nu_top * _CAM_SE_NU_SCALE_TOP[k]
    # on the winds and T of the top levels, applied as an implicit post-step
    # factor: T exp(-nu_k n(n+1)/a^2 dt); vor/div exp(-nu_k (n(n+1)-2)/a^2 dt),
    # the VECTOR Laplacian of the wind (CAM-SE vlaplace_sphere_wk adds 2v/a^2
    # so rigid rotation, n=1, is not damped).  0 = off (bitwise the old step).
    # (appended last: positional ABI)
    sponge_del2_nu_top_m2s: float = 0.0
    # T damping corrected to pressure surfaces: every linear isotropic T
    # damping L acting along the eta surfaces (explicit and implicit
    # hyperdiffusion: L = -nu del^2q; post-step spectral filter or implicit
    # hyperdiffusion factor G(n): L = G - 1) gets a quadratic-in-p correction
    # toward L on the pressure surfaces, built on the AREA-MEAN T profile
    # (``T_pressure_surface_correction_hat``):
    #   L_p T ~ L T - T_p B L(pi) - 1/2 T_pp B^2 [L(pi^2) - 2 pi L(pi)],
    # T_p, T_pp from the area-mean profile, so where the local lapse rate
    # differs from the mean a first-order error remains (removes the
    # terrain-locked eta-surface structure of the mean stratification, not
    # of local anomalies).  The first-order term is CAM3's
    # partial correction (Collins et al. 2004, eqs. 3.79-3.81, 3.84, in its
    # del_eta p = B del pi form).  KNOWN DIFFERENCES from CAM3, both measured
    # on DCMIP 2012 2-0-0 under the matrix's 0.01 spectral filter: (1) the
    # curvature term -- CAM's first-order ln(pi) form leaves a one-signed
    # global heating of +69 W/m2 at T42 (second order in the terrain); (2) the
    # vertical derivatives come from the area-mean profile, not the local
    # column (CAM's T*) -- with the local column the correction feeds back on
    # T's vertical structure with a per-step gain > 1 under an O(1)-per-step
    # filter and blows up at T42 within 0.25 d (CAM's ln(pi) form by 1 d).
    # Exact for a horizontally uniform quadratic T(p) up to the Jensen term of
    # the level means (mean T_k = T(mean p_k) + T_pp/2 B_k^2 Var(pi)); its
    # size at rest, max corrected filter heating with the plain mean fit vs a
    # fit on the mean p and mean p^2: T21 0.213 vs 0.212, T42 0.95 vs 0.67
    # K/day (uncorrected 5.3 / 101).  The moment fit is not used: its 3x3
    # system can be singular on hybrid columns.
    # The top sponges are not corrected.  OPT-IN (user decision 2026-11-24):
    # False (default) is bit-identical to commit 97ddee4056; drivers select it
    # via DycoreConfig.spectral_t_damping_pressure_surfaces.
    T_damping_pressure_surfaces: bool = False
    # Condensate MASS tracers of the run's microphysics (its declaration,
    # ``microphysics.config.condensate_mass_species``; P3 reuses q_s / q_g
    # for rime mass / rime volume): the T_rho loading and the water budgets.
    condensate_species: tuple = CONDENSATE_TRACERS
    icon_2mom_lwf_bound_width_rel: float | None = None


# =============================================================================
# Internal vertical helpers (generic shapes, no cubed-sphere assumptions)
# =============================================================================

def _compute_sigma_dot_gaussian(div_3d, sigma_coord):
    """Sigma-dot on arbitrary grid shape. div_3d is (..., nlev).

    Returns ``(sigma_dot, D_total)`` where ``D_total`` is the
    column-integrated divergence (``sum(div * dsigma, axis=-1,
    keepdims=True)``) — exposing it lets the caller reuse the value
    in the surface-pressure tendency without re-summing the column.
    """
    dsigma = sigma_coord.dsigma
    fractional_sigma = sigma_coord.fractional_sigma

    div_dsigma = div_3d * dsigma
    # ``cumsum`` already contains ``sum`` as its last entry — extract it
    # rather than computing the sum independently.  Under level-sharding
    # this drops the per-stage allreduce-equivalent cumsum-axis collective
    # from 2 to 1 (the prefix-cumsum + slicing the last index reuses the
    # same prefix-scan kernel).
    cumsum_div = jnp.cumsum(div_dsigma, axis=-1)
    D_total = cumsum_div[..., -1:]

    sigma_dot_inner = fractional_sigma * D_total - cumsum_div

    # Top BC: σ̇=0; bottom BC: zero by construction
    # (frac_sigma[-1]=1, cumsum_div[-1]=D_total → sigma_dot_inner[-1]=0).
    # Drop the (∼0) trailing element + pad with zeros on both ends in
    # one ``jnp.pad`` — replaces ``jnp.pad`` + scatter (2 HLO ops) with
    # slice + Pad (2 HLO ops) but eliminates the float roundoff in
    # sigma_dot[-1].
    pad_axes = ((0, 0),) * (sigma_dot_inner.ndim - 1) + ((1, 1),)
    sigma_dot = jnp.pad(sigma_dot_inner[..., :-1], pad_axes)
    return sigma_dot, D_total


_WARNED_NON_CONSERVING: set[tuple[str, bool]] = set()


def _warn_non_conserving_numerics(scheme: str, frictional_heating: bool):
    """Warn ONCE per (scheme, heating) combination that the run is not on the
    energy-conserving numerics.

    Both defaults are now the conserving choice, so reaching this means a
    caller opted OUT. Measured cost of opting out (T63L8, zero physics,
    scripts/validate/aimip_pressure_spinup.py --global-t): the upwind
    vertical transport leaks -0.48 K/day of mass-weighted global-mean
    temperature (-2.39 K over 5 days against a true -0.16 K) and erases 62%
    of the vertical temperature structure; dropping frictional heating
    leaves the hyperdiffusion KE sink unreturned.

    Deduplicated because ``spectral_pe_tendencies`` runs 3-5x per step: an
    un-deduplicated warning would emit millions of lines per run and Python
    filters only per (message, category, module, lineno) by default, which
    a formatted message defeats.
    """
    import warnings

    key = (scheme, bool(frictional_heating))
    if key in _WARNED_NON_CONSERVING:
        return
    _WARNED_NON_CONSERVING.add(key)
    reasons = []
    if scheme != "sb_centered":
        reasons.append(
            f"vertical_advection_scheme={scheme!r} (not 'sb_centered'): the "
            "advective upwind form has no discrete conservation pairing with "
            "continuity — measured -0.48 K/day global-mean temperature leak "
            "at T63L8")
    if not frictional_heating:
        reasons.append(
            "frictional_heating=False: the kinetic energy removed by "
            "hyperdiffusion is never returned as heat, so the total-energy "
            "budget stays open")
    warnings.warn(
        "SpectralPEConfig is NOT on the energy-conserving numerics: "
        + "; ".join(reasons)
        + ". Defaults are sb_centered + frictional_heating=True; keep the "
          "legacy settings only to reproduce a pre-2026-08-11 run.",
        RuntimeWarning, stacklevel=3)


def _compute_omega_gaussian(sigma_dot, p_s, dp_s_dt, sigma_coord):
    """Pressure velocity omega = sigma * dp_s/dt + p_s * sigma_dot_full."""
    sigma_full = sigma_coord.sigma_full
    sigma_dot_full = 0.5 * (sigma_dot[..., :-1] + sigma_dot[..., 1:])
    omega = sigma_full * dp_s_dt[..., None] + p_s[..., None] * sigma_dot_full
    return omega


def _hybrid_continuity(div, dp, p_s, v_grad_lnps, sigma_coord):
    """Native hybrid mass flux and surface-pressure tendency."""
    div_dp_flux = div * dp + sigma_coord.dB * p_s[..., None] * v_grad_lnps
    cumsum_dp = jnp.cumsum(div_dp_flux, axis=-1)
    total = cumsum_dp[..., -1:]
    mass_flux = compute_mass_flux_from_cumsum(cumsum_dp, total, sigma_coord)
    dlnps_dt = -total[..., 0] / (p_s * sigma_coord.B_range)
    return mass_flux, dlnps_dt, cumsum_dp


def _lnps_gradients(grid, lnps_hat, dfdlon_lnps):
    a_cos = grid.radius * jnp.clip(grid.cos_lat[:, None], _COS_LAT_MIN, None)
    return dfdlon_lnps / a_cos, -sh_synthesis_H(grid, lnps_hat) / a_cos


def _sigma_dlnps_dt(total, sigma_coord):
    return -total[..., 0] / (1.0 - sigma_coord.sigma_half[0])


def spectral_host_omega(state, grid, sigma_coord, fields):
    """Native PE pressure velocity Dp/Dt on full levels [Pa/s]: the continuity
    part and ``v . grad p``, which the T equation adds on its own."""
    lnps_hat = state.lnps_hat.data
    # Use the same bounded pressure and divergence as the dynamical RHS.
    p_s = jnp.exp(soft_clip_lnps(sh_synthesis(grid, lnps_hat)))
    dlon = sh_synthesis(grid, (1j * grid.ms) * lnps_hat)
    dx, dy = _lnps_gradients(grid, lnps_hat, dlon)
    v_grad_lnps = fields["u"] * dx[..., None] + fields["v"] * dy[..., None]
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        mass_flux, dlnps_dt, _ = _hybrid_continuity(
            fields["div"], dp_from_hybrid(sigma_coord, p_s), p_s, v_grad_lnps, sigma_coord)
        return (compute_omega_hybrid(mass_flux, p_s, p_s * dlnps_dt, sigma_coord)
                + sigma_coord.B_full * p_s[..., None] * v_grad_lnps)
    sigma_dot, total = _compute_sigma_dot_gaussian(fields["div"] + v_grad_lnps, sigma_coord)
    return (_compute_omega_gaussian(
        sigma_dot, p_s, p_s * _sigma_dlnps_dt(total, sigma_coord), sigma_coord)
            + sigma_coord.sigma_full * p_s[..., None] * v_grad_lnps)


def _tracer_global_mass(q, dp, area_w):
    """``sum_cells area * sum_k dp_k q_k`` in the budget accumulator: a
    tracer's global mass (times g) on the grid layer masses ``dp``."""
    acc = area_w.dtype
    return jnp.sum(area_w * q.astype(acc) * dp.astype(acc))


def _tracer_advection_gaussian(
    q_grid: jnp.ndarray,
    u_cos: jnp.ndarray,
    v_cos: jnp.ndarray,
    div: jnp.ndarray,
    sigma_dot: jnp.ndarray,
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    grid: GaussianGrid,
    *, tracer_vertical_scheme="sb", tracer_van_leer_width=1e-10,
    tracer_van_leer_flux_width=1e-6, p_s=None,
) -> jnp.ndarray:
    """Compute advective tendency ``∂q/∂t = -v · ∇q - σ̇ · ∂q/∂σ`` on grid.

    Uses the conservative + correction form (matching the T equation
    in :func:`spectral_pe_tendencies`):

        ∂q/∂t = -∇·(q v_h) + q · D - σ̇ · ∂q/∂σ

    Spectral horizontal divergence via the pole-safe ``oc2`` / ``dmu``
    operators; vertical advection via the selected continuity-paired helper.

    Parameters
    ----------
    q_grid : jax.Array, shape (n_lat, n_lon, nlev)
        Tracer mixing ratio at full levels.
    u_cos, v_cos : jax.Array, shape (n_lat, n_lon, nlev)
        ``u·cos φ``, ``v·cos φ`` (pole-safe; matches the convention
        used elsewhere in the spectral PE RHS).
    div : jax.Array, shape (n_lat, n_lon, nlev)
        Horizontal divergence ``∇·v_h`` on grid.
    sigma_dot : jax.Array, shape (n_lat, n_lon, nlev+1)
        Sigma-dot at half levels (only used for the σ-coord branch).
        For hybrid coords this argument is ignored — the helper falls
        back to the same pseudospectral horizontal pathway and the
        caller drives vertical advection via
        ``vertical_advection_hybrid``.
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
    grid : GaussianGrid

    Returns
    -------
    jax.Array, shape (n_lat, n_lon, nlev)
        Tracer tendency ``∂q/∂t`` on grid (no physics added).
    """
    a = grid.radius
    im_over_a = 1j * grid.ms.astype(q_grid.dtype) / a
    one_over_a = 1.0 / a

    # Horizontal flux ``q·v_h`` with cos-φ weighting absorbed: share one FFT
    # and run only the needed Legendre weight per component (oc2 on x, dmu on y).
    flux_x = q_grid * u_cos      # = q · u · cos φ
    flux_y = q_grid * v_cos      # = q · v · cos φ
    _, flux_x_oc2, _, flux_y_dmu = sh_analysis_multi_3d(
        grid, oc2=flux_x, dmu=flux_y,
    )

    # Spectral horizontal divergence of ``(q·u, q·v)``.
    flux_q_div_hat = im_over_a[:, None] * flux_x_oc2 - one_over_a * flux_y_dmu
    flux_q_div_grid = sh_synthesis_3d(grid, flux_q_div_hat)

    # Conservative advection + divergence-of-velocity correction:
    #   -∇·(q v) + q · ∇·v  ≡  -v · ∇q       (advective form)
    horiz_adv = -flux_q_div_grid + q_grid * div

    # Vertical advection.  Hybrid coords use the mass-flux helper from
    # the dycore; sigma coordinates use the selected paired helper.
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        # ``sigma_dot`` is ignored in this branch; the hybrid path is
        # handled by the caller post-return (it has access to mass_flux
        # and p_s).  Returning horizontal-only here keeps the helper
        # non-conditional on ``sigma_dot``.
        return horiz_adv

    vert_adv = vertical_advection_tracer(
        q_grid, sigma_dot, sigma_coord, p_s, scheme=tracer_vertical_scheme,
        smoothing_width=tracer_van_leer_width,
        flux_smoothing_width=tracer_van_leer_flux_width)
    return horiz_adv + vert_adv


# =============================================================================
# Tendency computation
# =============================================================================

def spectral_pe_tendencies(
    state: SpectralHydrostaticState,
    grid: GaussianGrid,
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    config: SpectralPEConfig,
    physics_tendency: SpectralHydrostaticState | None = None,
) -> SpectralHydrostaticState:
    """Compute spectral tendencies for the hydrostatic PE.

    Uses the pseudospectral transform method:
    1. Transform prognostic fields to grid space
    2. Compute nonlinear products on grid
    3. Transform products to spectral space
    4. Assemble tendencies using spectral operators

    Returns tendencies in the same pytree structure as state (for SSP-RK3).
    """
    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    state = _work_view(state)

    # Dispatch hardening on the STATIC config value: an unknown scheme must
    # raise, not silently run different numerics (a typo here would change
    # the model's conservation properties without an error). Both vertical
    # coordinates carry both schemes.
    if config.tracer_vertical_scheme not in ("sb", "van_leer"):
        raise ValueError(f"unknown tracer vertical scheme {config.tracer_vertical_scheme!r}")
    _vadv_scheme = config.vertical_advection_scheme
    if _vadv_scheme == "upwind":
        _warn_non_conserving_numerics(_vadv_scheme, config.frictional_heating)
        _vadv_sigma = vertical_advection
        _vadv_hybrid = vertical_advection_hybrid
    elif _vadv_scheme == "sb_centered":
        if not config.frictional_heating:
            _warn_non_conserving_numerics(
                _vadv_scheme, config.frictional_heating)
        _vadv_sigma = vertical_advection_sigma_sb
        _vadv_hybrid = vertical_advection_hybrid_sb
    else:
        raise ValueError(
            f"Unknown vertical_advection_scheme "
            f"{config.vertical_advection_scheme!r}; valid: 'upwind', "
            f"'sb_centered'.")

    a = grid.radius
    R_d = constants.R_d
    kappa = constants.kappa

    # Dealiasing mask: zero wavenumbers above dealiasing_fraction * n_max
    # to prevent spectral aliasing from cubic nonlinearities.  Shared Orszag
    # 2/3-rule helper (canonical for spectral_pe/nh/sw — no inline re-derivation).
    if config.dealiasing_fraction > 0:
        _dealias = dealiasing_mask(grid, config.dealiasing_fraction)
        _dealias_3d = _dealias[:, None]  # (n_sh, 1) for 3D fields
    else:
        _dealias = None
        _dealias_3d = None

    # --- 1 & 2. Transform prognostic fields, winds, and (optional) explicit
    # hyperdiffusion winds to grid space in ONE shared-IRFFT synthesis
    # (one Pnm GEMM + one Hnm GEMM + one shared IRFFT with Fourier-combined u,v). ---
    n_sh, nlev = state.vor_hat.data.shape
    _cdt = state.vor_hat.data.dtype
    _rdt = jnp.real(state.vor_hat.data).dtype

    hyperdiff_coeff = config.hyperdiff_coeff
    if config.semi_implicit and config.si_hyperdiff_boost != 1.0:
        hyperdiff_coeff = hyperdiff_coeff * config.si_hyperdiff_boost
    _has_expl_hd = hyperdiff_coeff > 0 and not config.implicit_hyperdiff

    _hd_scale = None
    _hd_vor = _hd_div = _hd_T_base = None
    if _has_expl_hd:
        def _hd(c, **kw):
            return spectral_hyperdiffusion_3d(
                grid, c, hyperdiff_coeff, config.hyperdiff_order, **kw)
        _hd_vor = _hd(state.vor_hat.data, wind=True)
        _hd_div = _hd(state.div_hat.data, wind=True)
        _hd_T_base = _hd(state.T_hat.data)
        if config.hyperdiff_pscale > 0:
            if _hybrid:
                _sigma_full_hd = sigma_coord.A_full + sigma_coord.B_full
            else:
                _sigma_full_hd = sigma_coord.sigma_full
            _p_ref_sigma = _sigma_full_hd[-1]
            _hd_scale = (
                (_p_ref_sigma / jnp.clip(_sigma_full_hd, 1e-6, None))
                ** config.hyperdiff_pscale
            ).astype(_rdt)
            _hd_vor = _hd_vor * _hd_scale[None, :]
            _hd_div = _hd_div * _hd_scale[None, :]
            _hd_T_base = _hd_T_base * _hd_scale[None, :]
        if _dealias_3d is not None:
            _hd_vor = _hd_vor * _dealias_3d
            _hd_div = _hd_div * _dealias_3d

    _ims_lnps = (
        (1j * grid.ms).astype(jnp.result_type(state.lnps_hat.data.dtype, jnp.complex64))
        * state.lnps_hat.data
    )
    _ims_phis = (
        (1j * grid.ms).astype(jnp.result_type(state.phis_hat.data.dtype, jnp.complex64))
        * state.phis_hat.data
    )
    _vor_syn = (
        jnp.concatenate([state.vor_hat.data, _hd_vor], axis=-1)
        if _has_expl_hd else state.vor_hat.data
    )
    _div_syn = (
        jnp.concatenate([state.div_hat.data, _hd_div], axis=-1)
        if _has_expl_hd else state.div_hat.data
    )
    _scalars_pnm = jnp.concatenate(
        [
            state.vor_hat.data,
            state.div_hat.data,
            state.T_hat.data,
            state.lnps_hat.data[:, jnp.newaxis],
            state.phis_hat.data[:, jnp.newaxis],
            _ims_lnps[:, jnp.newaxis],
            _ims_phis[:, jnp.newaxis],
        ],
        axis=-1,
    )
    _u_all, _v_all, _sp_grid, _sh_grid = sh_synthesis_uv_and_scalars_3d(
        grid, _vor_syn, _div_syn,
        scalars_pnm=_scalars_pnm,
        scalars_hnm=state.lnps_hat.data[:, jnp.newaxis],
    )

    u_cos = _u_all[..., 0:nlev]
    v_cos = _v_all[..., 0:nlev]
    if _has_expl_hd:
        _hd_u_cos = _u_all[..., nlev:2 * nlev]
        _hd_v_cos = _v_all[..., nlev:2 * nlev]

    vor = _sp_grid[..., 0:nlev]
    div = _sp_grid[..., nlev:2 * nlev]
    T = _sp_grid[..., 2 * nlev:3 * nlev]
    lnps_raw = _sp_grid[..., 3 * nlev]
    phis = _sp_grid[..., 3 * nlev + 1]
    _dfdlon_lnps = _sp_grid[..., 3 * nlev + 2]
    _dphis_dlon = _sp_grid[..., 3 * nlev + 3]
    _dfdtheta_lnps = _sh_grid[..., 0]

    # Smooth positivity protection (C∞ differentiable, scaled softplus for ~0.07K bias)
    _sp_scale = 0.1
    T = T + _sp_scale * jax.nn.softplus((config.T_min - T) / _sp_scale)
    # Smooth two-sided clip with zero bias in interior (C∞): scaled
    # softplus pulls up near the lower bound / down near the upper bound
    # and is identity to fp64 precision elsewhere (see _LNPS_CLIP_SCALE).
    lnps = soft_clip_lnps(lnps_raw)

    cos_lat_3d = jnp.clip(grid.cos_lat[:, None, None], _COS_LAT_MIN, None)
    u = u_cos / cos_lat_3d
    v = v_cos / cos_lat_3d

    # --- 3. Pressure ---
    p_s = jnp.exp(lnps)
    if _hybrid:
        dp = dp_from_hybrid(sigma_coord, p_s)  # (n_lat, n_lon, nlev)

    # --- 4. Geopotential ---
    # Moisture enters buoyancy (CAM-EUL, with the user rule's condensate
    # loading): the hydrostatic integral, the PGF and the omega-alpha
    # conversion use the density temperature T_v = T(1 + 0.608 q_v - q_cond)
    # (identical array to T for a dry state).  Dry c_p (vote D1).
    Tv = moist_density_temperature(T, state.tracers, config.condensate_species)
    if _hybrid:
        Phi = compute_geopotential_hybrid(Tv, p_s, sigma_coord, phis)
    else:
        Phi = compute_geopotential(Tv, p_s, sigma_coord, phis)

    # --- 5. Kinetic energy (pole-safe via oc2 transform) ---
    KE_cos2 = 0.5 * (u_cos * u_cos + v_cos * v_cos)  # KE·cos²φ

    # --- 6. Absolute vorticity ---
    abs_vor = vor + grid.f[..., None]

    # --- 7. Vertical velocity ---
    _a_cos_2d = a * jnp.clip(grid.cos_lat[:, None], _COS_LAT_MIN, None)
    dlnps_dx = _dfdlon_lnps / _a_cos_2d
    dlnps_dy = -_dfdtheta_lnps / _a_cos_2d
    v_grad_lnps = u * dlnps_dx[..., None] + v * dlnps_dy[..., None]

    if _hybrid:
        mass_flux, dlnps_dt_grid, _cumsum_dp = _hybrid_continuity(
            div, dp, p_s, v_grad_lnps, sigma_coord)
        sigma_dot = None
        _D_total_sigma_full = None
    else:
        sigma_dot, _D_total_sigma_full = _compute_sigma_dot_gaussian(
            div + v_grad_lnps, sigma_coord,
        )

    # --- 8. Surface pressure tendency ---
    if not _hybrid:
        dlnps_dt_grid = _sigma_dlnps_dt(_D_total_sigma_full, sigma_coord)
    dp_s_dt_grid = p_s * dlnps_dt_grid

    # --- 9. Spectral operators ---
    im_over_a = 1j * grid.ms.astype(p_s.dtype) / a  # (n_sh,)
    one_over_a = 1.0 / a

    # --- 10-14. Assemble ALL grid-space nonlinear products before ONE
    # combined forward SH analysis (one shared rfft + 3 thick GEMMs). ---
    A_vor = abs_vor * u_cos
    B_vor = abs_vor * v_cos

    T_ref = config.si_T_ref
    if _hybrid:
        _dlnp_dx, _dlnp_dy = spectral_gradient_3d(
            grid, sh_analysis_3d(grid, sb81_full_level_ln_p(sigma_coord, p_s)))
        T_prime_pgf = Tv
        _pgf_dlnps_dx = _dlnp_dx
        _pgf_dlnps_dy = _dlnp_dy
    else:
        T_prime_pgf = Tv - T_ref
        _pgf_dlnps_dx = dlnps_dx[..., None]
        _pgf_dlnps_dy = dlnps_dy[..., None]
    pgf_Fx_cos = R_d * T_prime_pgf * _pgf_dlnps_dx * cos_lat_3d
    pgf_Fy_cos = R_d * T_prime_pgf * _pgf_dlnps_dy * cos_lat_3d

    if _hybrid:
        vert_adv_u = _vadv_hybrid(u, mass_flux, p_s, sigma_coord)
        vert_adv_v = _vadv_hybrid(v, mass_flux, p_s, sigma_coord)
        vert_adv_T = _vadv_hybrid(T, mass_flux, p_s, sigma_coord)
    else:
        vert_adv_u = _vadv_sigma(u, sigma_dot, sigma_coord)
        vert_adv_v = _vadv_sigma(v, sigma_dot, sigma_coord)
        vert_adv_T = _vadv_sigma(T, sigma_dot, sigma_coord)

    vert_u_cos = vert_adv_u * grid.cos_lat[:, None, None]
    vert_v_cos = vert_adv_v * grid.cos_lat[:, None, None]

    # Exact linearity of spectral div/curl combines all three vector momentum
    # fluxes (vorticity flux, PGF correction, vertical momentum advection) into
    # ONE vector pair (U_mom_cos, V_mom_cos) before transforming:
    #   dvor_hat =  curl(U_mom, V_mom) = (im/a) oc2(V_mom_cos) + (1/a) dmu(U_mom_cos)
    #   ddiv_vec =  div(U_mom, V_mom)  = (im/a) oc2(U_mom_cos) - (1/a) dmu(V_mom_cos)
    U_mom_cos = B_vor - pgf_Fx_cos + vert_u_cos
    V_mom_cos = -A_vor - pgf_Fy_cos + vert_v_cos

    # Temperature nonlinear products
    T_prime = T - T_ref
    T_prime_u_cos = T_prime * u_cos
    T_prime_v_cos = T_prime * v_cos
    T_prime_div = T_prime * div

    if _hybrid:
        omega_over_p = sb81_omega_over_p_dyn(
            _cumsum_dp, sigma_coord, p_s, dp_s_dt_grid)
    else:
        omega_over_p = sb81_omega_over_p_dyn_sigma(
            sigma_coord.fractional_sigma * _D_total_sigma_full - sigma_dot[..., 1:],
            sigma_coord, dlnps_dt_grid)
    adiabatic = kappa * Tv * omega_over_p
    v_dot_grad_lnps = (u * _dlnp_dx + v * _dlnp_dy) if _hybrid else v_grad_lnps
    adiabatic = adiabatic + kappa * Tv * v_dot_grad_lnps
    dT_grid_sum = T_prime_div + vert_adv_T + adiabatic

    # Pre-analysis explicit-hyperdiffusion frictional heating (so it joins the
    # single batched plain SH analysis below — zero extra SH calls).
    _w_hd = None
    _fric_heat = 0.0
    if _has_expl_hd:
        _w_hd = grid.grid_area[..., None] * sigma_coord.layer_thickness_dp(p_s)
        _turn = -(jnp.sum(_w_hd * _hd_u_cos, axis=(0, 1))
                  / jnp.sum(_w_hd * grid.radius * cos_lat_3d ** 2, axis=(0, 1)))
        _hd_vor = _with_rotation(_hd_vor, _turn, grid)
        _hd_u_cos = _hd_u_cos + _turn * grid.radius * cos_lat_3d ** 2
        if config.frictional_heating:
            _fric_cos2 = -(u_cos * _hd_u_cos + v_cos * _hd_v_cos)
            _fric_heat = _fric_cos2 / (constants.c_pd * cos_lat_3d * cos_lat_3d)

    # Batch tracer horizontal fluxes grouped by each tracer's individual
    # promoted dtype ``result_type(q.dtype, u_cos.dtype)``.  Tracers matching
    # ``u_cos.dtype`` join the stage's single shared-rfft analysis; any other
    # dtype group runs its own shared-rfft analysis so unrelated tracers never
    # alter each other's output dtype.
    _tr_names = list(state.tracers.keys()) if state.tracers else []
    _n_tr = len(_tr_names)
    _tr_raw = []
    _tr_same_idx = []
    _tr_other_groups: dict = {}
    _tr_flux_x_same = _tr_flux_y_same = None
    if _n_tr:
        _tr_raw = [
            (state.tracers[nm].data if hasattr(state.tracers[nm], "data")
             else state.tracers[nm])
            for nm in _tr_names
        ]
        for _ti, _q in enumerate(_tr_raw):
            _dt_i = jnp.result_type(_q.dtype, u_cos.dtype)
            if _dt_i == u_cos.dtype:
                _tr_same_idx.append(_ti)
            else:
                _tr_other_groups.setdefault(_dt_i, []).append(_ti)
        if _tr_same_idx:
            _tr_flux_x_same = jnp.concatenate(
                [_tr_raw[_i].astype(u_cos.dtype) * u_cos for _i in _tr_same_idx],
                axis=-1,
            )
            _tr_flux_y_same = jnp.concatenate(
                [_tr_raw[_i].astype(v_cos.dtype) * v_cos for _i in _tr_same_idx],
                axis=-1,
            )

    # Single shared-rfft multi-weight forward SH analysis:
    # - plain:   [dT_grid_sum, Phi, (_fric_heat), dlnps_dt_grid, p_s]
    # - oc2:     [T_prime_u_cos, KE_cos2, (_tr_flux_x_same)]
    # - oc2_dmu: [U_mom_cos, V_mom_cos, dp*u_cos, dp*v_cos]
    # - dmu:     [T_prime_v_cos, p_s*cos^2, (_tr_flux_y_same)]
    # Adding (dp*u_cos, dp*v_cos) and p_s*cos^2 here lets _without_sources
    # compute its wind inner products by exact Parseval, eliminating the
    # per-stage uv_from_vordiv_3d synthesis (2 IRFFTs + 2 Legendre GEMMs).
    _dp_ws = dp if _hybrid else p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype)
    _dp_u_cos = _dp_ws * u_cos
    _dp_v_cos = _dp_ws * v_cos
    _ps_cos2 = (p_s * (grid.cos_lat[:, None] ** 2))[..., jnp.newaxis]

    _plain_parts = [dT_grid_sum, Phi]
    if _has_expl_hd and config.frictional_heating:
        _plain_parts.append(_fric_heat)
    _plain_parts.extend([dlnps_dt_grid[..., jnp.newaxis], p_s[..., jnp.newaxis]])
    _plain_in = jnp.concatenate(_plain_parts, axis=-1)

    _oc2_parts = [T_prime_u_cos, KE_cos2]
    _dmu_parts = [T_prime_v_cos, _ps_cos2]
    if _tr_same_idx:
        _oc2_parts.append(_tr_flux_x_same)
        _dmu_parts.append(_tr_flux_y_same)
    _oc2_in = jnp.concatenate(_oc2_parts, axis=-1)
    _dmu_in = jnp.concatenate(_dmu_parts, axis=-1)
    _both_in = jnp.concatenate([U_mom_cos, V_mom_cos, _dp_u_cos, _dp_v_cos], axis=-1)

    _plain_hat, _oc2_hat, (_both_oc2_hat, _both_dmu_hat), _dmu_hat = (
        sh_analysis_multi_3d(
            grid, plain=_plain_in, oc2=_oc2_in, oc2_dmu=_both_in, dmu=_dmu_in,
        )
    )

    _dT_grid_hat = _plain_hat[:, 0:nlev]
    _Phi_hat = _plain_hat[:, nlev:2 * nlev]
    _p_off = 2 * nlev
    _fric_hat = None
    if _has_expl_hd and config.frictional_heating:
        _fric_hat = _plain_hat[:, _p_off:_p_off + nlev]
        _p_off += nlev
    _raw_dlnps_hat = _plain_hat[:, _p_off]
    _ps_hat = _plain_hat[:, _p_off + 1]

    _Tpu_oc2 = _oc2_hat[:, 0:nlev]
    _KE_oc2 = _oc2_hat[:, nlev:2 * nlev]
    _Tpv_dmu = _dmu_hat[:, 0:nlev]
    _ps_cos2_dmu = _dmu_hat[:, nlev]
    _U_mom_oc2 = _both_oc2_hat[:, 0:nlev]
    _V_mom_oc2 = _both_oc2_hat[:, nlev:2 * nlev]
    _Fu_oc2 = _both_oc2_hat[:, 2 * nlev:3 * nlev]
    _Fv_oc2 = _both_oc2_hat[:, 3 * nlev:4 * nlev]
    _U_mom_dmu = _both_dmu_hat[:, 0:nlev]
    _V_mom_dmu = _both_dmu_hat[:, nlev:2 * nlev]
    _Fu_dmu = _both_dmu_hat[:, 2 * nlev:3 * nlev]
    _Fv_dmu = _both_dmu_hat[:, 3 * nlev:4 * nlev]

    dvor_hat = im_over_a[:, None] * _V_mom_oc2 + one_over_a * _U_mom_dmu
    ddiv_hat = (
        im_over_a[:, None] * _U_mom_oc2
        - one_over_a * _V_mom_dmu
        - grid.lap[:, None] * (_KE_oc2 + _Phi_hat)
    )
    if not _hybrid:
        ddiv_hat = ddiv_hat - R_d * T_ref * grid.lap[:, None] * state.lnps_hat.data[:, None]

    flux_T_div = im_over_a[:, None] * _Tpu_oc2 - one_over_a * _Tpv_dmu
    dT_hat = -flux_T_div + _dT_grid_hat

    # --- 15. Surface pressure tendency (spectral) ---
    _dlnps_hat_pre, _dlnps_grid_pre = _without_mass_source_and_grid(
        state.lnps_hat.data,
        _raw_dlnps_hat if _dealias is None else _raw_dlnps_hat * _dealias,
        grid,
        lnps_grid_64=lnps_raw if lnps_raw.dtype == jnp.float64 else None,
    )
    dlnps_hat = _dlnps_hat_pre

    # --- The kept modes make no energy and no momentum ---
    if _dealias_3d is not None:
        dvor_hat, ddiv_hat, dT_hat = (
            x * _dealias_3d for x in (dvor_hat, ddiv_hat, dT_hat))
    dvor_hat, dT_hat = _without_sources(
        state, dvor_hat, ddiv_hat, dT_hat, dlnps_hat, u_cos, v_cos, T, p_s,
        grid, sigma_coord,
        phis=phis, dphis_dlon=_dphis_dlon, ps_hat=_ps_hat,
        dlnps_grid=_dlnps_grid_pre,
        wind_parseval=(_Fu_oc2, _Fu_dmu, _Fv_oc2, _Fv_dmu, _ps_cos2_dmu),
    )

    # --- 16. Spectral hyperdiffusion ---
    if _has_expl_hd:
        _hd_T = _hd_T_base
        if config.T_damping_pressure_surfaces:
            _corr_hd = T_pressure_surface_correction_hat(
                grid, sigma_coord, T, p_s,
                lambda c: spectral_hyperdiffusion_3d(
                    grid, c, hyperdiff_coeff, config.hyperdiff_order))
            if config.hyperdiff_pscale > 0:
                _corr_hd = _corr_hd * _hd_scale[None, :]
            _hd_T = _hd_T + _corr_hd
        if _dealias_3d is not None:
            _hd_T = _hd_T * _dealias_3d
        if config.frictional_heating:
            if _dealias_3d is not None:
                _fric_hat = _fric_hat * _dealias_3d
            _hd_T = _hd_T + _fric_hat
        _mean = (
            jnp.sum(_w_hd * _fric_heat, axis=(0, 1))
            - _layer_sums_from_ps_hat(_hd_T, _ps_hat, sigma_coord, grid)
        ) / jnp.sum(_w_hd, axis=(0, 1))
        dvor_hat = dvor_hat + _hd_vor
        ddiv_hat = ddiv_hat + _hd_div
        dT_hat = dT_hat + _hd_T.at[0].add(
            (_mean * math.sqrt(4.0 * math.pi)).astype(_hd_T.dtype))

    # --- 17. Add physics tendencies if provided ---
    if physics_tendency is not None:
        dvor_hat = dvor_hat + physics_tendency.vor_hat.data
        ddiv_hat = ddiv_hat + physics_tendency.div_hat.data
        dT_hat = dT_hat + physics_tendency.T_hat.data
        dlnps_hat = dlnps_hat + physics_tendency.lnps_hat.data

    _phys_dps_lnps_hat = None
    _phys_dps_grid_eff = None
    if (physics_tendency is not None and state.tracers is not None
            and physics_tendency.tracers is not None):
        _D = None
        for _nm in ("q_v",) + tuple(config.condensate_species):
            if _nm in physics_tendency.tracers and _nm in state.tracers:
                _v = physics_tendency.tracers[_nm]
                _v = _v.data if hasattr(_v, "data") else _v
                _D = _v if _D is None else _D + _v
        if _D is not None:
            _dp_phys = sigma_coord.layer_thickness_dp(p_s)
            _x_phys = jnp.sum(_dp_phys * _D, axis=-1) / p_s
            _phys_dps_lnps_hat = sh_analysis(grid, _x_phys)
            _accp = conservation_accumulator()
            _Px = sh_synthesis(grid, _phys_dps_lnps_hat if _dealias is None
                               else _phys_dps_lnps_hat * _dealias)
            _wA = grid.grid_area.astype(_accp) * p_s.astype(_accp)
            _c_phys = (jnp.sum(_wA * (_x_phys - _Px).astype(_accp))
                       / jnp.sum(_wA))
            _phys_dps_lnps_hat_new = _phys_dps_lnps_hat.at[0].add(
                (_c_phys * jnp.sqrt(jnp.asarray(4.0 * jnp.pi, dtype=_accp))
                 ).astype(_phys_dps_lnps_hat.dtype))
            _applied_p0 = (
                _phys_dps_lnps_hat_new[0].real.astype(_accp)
                - _phys_dps_lnps_hat[0].real.astype(_accp)
            )
            _phys_out_dt = jnp.result_type(
                grid.Pnm.dtype, jnp.real(_phys_dps_lnps_hat_new).dtype,
            )
            _phys_dps_grid_eff = (
                _Px.astype(_accp) + _applied_p0 * grid.Pnm[0, 0].astype(_accp)
            ).astype(_phys_out_dt)
            _phys_dps_lnps_hat = _phys_dps_lnps_hat_new
            dlnps_hat = dlnps_hat + _phys_dps_lnps_hat

    # Apply dealiasing truncation to prevent aliasing instability
    if _dealias_3d is not None:
        dvor_hat = dvor_hat * _dealias_3d
        ddiv_hat = ddiv_hat * _dealias_3d
        dT_hat = dT_hat * _dealias_3d
        dlnps_hat = dlnps_hat * _dealias

    # --- 18. Tracer tendencies ---
    if state.tracers is None:
        tracers_tend = None
    elif not _n_tr:
        tracers_tend = {}
    else:
        is_hybrid = _hybrid
        _acc = conservation_accumulator()
        _w_tr = grid.grid_area.astype(_acc)[..., None]
        _dp_tr = sigma_coord.layer_thickness_dp(p_s).astype(_acc)
        _b_tr = (sigma_coord.dB if is_hybrid else sigma_coord.dsigma)
        _dps_dt = p_s.astype(_acc) * _dlnps_grid_pre.astype(_acc)
        if config.fix_mass and config.anchor_mass_to_initial:
            _ps_acc = p_s.astype(_acc)
            _dps_dt = _dps_dt - _ps_acc * (
                jnp.sum(_w_tr[..., 0] * _dps_dt)
                / jnp.sum(_w_tr[..., 0] * _ps_acc))
        _ddp_dt_tr = jnp.asarray(_b_tr, dtype=_acc) * _dps_dt[..., None]
        _rw_phys = None
        if _phys_dps_lnps_hat is not None:
            _dps_eff = p_s * _phys_dps_grid_eff
            _rw_phys = (jnp.asarray(_b_tr) * _dps_eff[..., None]
                        / sigma_coord.layer_thickness_dp(p_s))

        # Batched synthesis of horizontal flux divergence per promoted dtype group.
        _tr_fq_div = [None] * _n_tr
        if _tr_same_idx:
            _tr_fx_oc2 = _oc2_hat[:, 2 * nlev:]
            _tr_fy_dmu = _dmu_hat[:, nlev + 1:]
            _im_tr = (1j * grid.ms.astype(u_cos.dtype) / a)[:, None]
            _fq_same = sh_synthesis_3d(
                grid, _im_tr * _tr_fx_oc2 - one_over_a * _tr_fy_dmu,
            )
            for _pos, _ti in enumerate(_tr_same_idx):
                _tr_fq_div[_ti] = _fq_same[..., _pos * nlev:(_pos + 1) * nlev]
        for _gdt, _gidxs in _tr_other_groups.items():
            _gfx = jnp.concatenate(
                [_tr_raw[_i].astype(_gdt) * u_cos.astype(_gdt) for _i in _gidxs],
                axis=-1,
            )
            _gfy = jnp.concatenate(
                [_tr_raw[_i].astype(_gdt) * v_cos.astype(_gdt) for _i in _gidxs],
                axis=-1,
            )
            _, _g_oc2, _, _g_dmu = sh_analysis_multi_3d(grid, oc2=_gfx, dmu=_gfy)
            _im_g = (1j * grid.ms.astype(_gdt) / a)[:, None]
            _fq_g = sh_synthesis_3d(grid, _im_g * _g_oc2 - one_over_a * _g_dmu)
            for _pos, _ti in enumerate(_gidxs):
                _tr_fq_div[_ti] = _fq_g[..., _pos * nlev:(_pos + 1) * nlev]

        tracers_tend = {}
        for _ti, name in enumerate(_tr_names):
            value = state.tracers[name]
            q_grid = _tr_raw[_ti]
            _fq_div = _tr_fq_div[_ti]
            # Keep promoted arithmetic precision through horizontal cancellation
            # and the F21 mass-rate correction (matches standalone advection).
            dq_dt_grid = -_fq_div + q_grid * div
            vert_adv_q = vertical_advection_tracer(
                q_grid, mass_flux if is_hybrid else sigma_dot, sigma_coord, p_s,
                scheme=config.tracer_vertical_scheme,
                smoothing_width=config.tracer_van_leer_width,
                flux_smoothing_width=config.tracer_van_leer_flux_width,
            )
            dq_dt_grid = dq_dt_grid + vert_adv_q
            # F21 transport mass fixer (see above).
            _num = (_tracer_global_mass(dq_dt_grid, _dp_tr, _w_tr)
                    + _tracer_global_mass(q_grid, _ddp_dt_tr, _w_tr))
            _mass = _tracer_global_mass(q_grid, _dp_tr, _w_tr)
            _live = jnp.abs(_mass) > jnp.finfo(_acc).tiny
            _lam = jnp.where(_live, _num / jnp.where(_live, _mass, 1.0), 0.0)
            dq_dt_grid = dq_dt_grid - (_lam * q_grid).astype(dq_dt_grid.dtype)
            if (
                physics_tendency is not None
                and physics_tendency.tracers is not None
                and name in physics_tendency.tracers
            ):
                phys_v = physics_tendency.tracers[name]
                phys_grid = phys_v.data if hasattr(phys_v, "data") else phys_v
                dq_dt_grid = dq_dt_grid + phys_grid
            if _rw_phys is not None:
                dq_dt_grid = dq_dt_grid - (q_grid * _rw_phys).astype(
                    dq_dt_grid.dtype)
            if hasattr(value, "data") and hasattr(value, "replace"):
                tracers_tend[name] = value.replace(data=dq_dt_grid)
            else:
                tracers_tend[name] = dq_dt_grid

    return SpectralHydrostaticState(
        vor_hat=state.vor_hat.replace(data=dvor_hat),
        div_hat=state.div_hat.replace(data=ddiv_hat),
        T_hat=state.T_hat.replace(data=dT_hat),
        lnps_hat=state.lnps_hat.replace(data=dlnps_hat),
        phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
        tracers=tracers_tend,
    )


def compute_sponge_factor(sigma_full, sponge_sigma, sponge_tau, dt):
    """Compute multiplicative sponge damping factor per level.

    Returns exp(-damping_rate * dt) where damping_rate uses a sin² profile
    ramping from zero at sponge_sigma to 1/sponge_tau at sigma=0 (the shared
    :func:`legoesm.core.sponge.sigma_sponge_taper`).
    This is an implicit (unconditionally stable) sponge filter applied
    after each time step.

    Returns shape (nlev,) array of damping factors in [0, 1].
    """
    damping_rate = sigma_sponge_taper(sigma_full, sponge_sigma) / sponge_tau
    return jnp.exp(-damping_rate * dt)


def implicit_hyperdiff_filters(grid, config, dt):
    """``(T, vor, div)`` factors ``exp(-nu eig dt)`` of the implicit
    hyperdiffusion over one step (2 dt for a leapfrog).  The winds take the
    vector Laplacian (solid-body rotation undamped); divergence gets twice
    the damping, against the gravity-wave noise of baroclinic breakdown
    (standard practice in operational GCMs)."""
    nu, order = config.hyperdiff_coeff, config.hyperdiff_order
    eig = (grid.ls * (grid.ls + 1) / grid.radius ** 2) ** order
    dt_eff = 2.0 * dt if 'leapfrog' in config.time_integrator.lower() else dt
    f_T = jnp.exp(-nu * eig * dt_eff)
    f_vor = jnp.exp(-nu * sh_wind_laplacian_eigenvalue(grid) ** order * dt_eff
                    ).astype(f_T.dtype)
    return f_T, f_vor, f_vor ** 2


def apply_implicit_hyperdiff(state, filters):
    """``state`` times :func:`implicit_hyperdiff_filters`; ln p_s and phi_s
    are not diffused."""
    f_T, f_vor, f_div = (f[:, None] for f in filters)
    return state._replace(
        vor_hat=state.vor_hat.replace(data=state.vor_hat.data * f_vor),
        div_hat=state.div_hat.replace(data=state.div_hat.data * f_div),
        T_hat=state.T_hat.replace(data=state.T_hat.data * f_T))


def _mask_state(state, mask):
    """Multiply prognostic spectral fields by the 0/1 band ``mask``."""
    return state._replace(**{
        f: getattr(state, f).replace(data=getattr(state, f).data * m)
        for f, m in (("vor_hat", mask[:, None]), ("div_hat", mask[:, None]),
                     ("T_hat", mask[:, None]), ("lnps_hat", mask))})


def truncate_state(state, mask, grid, sigma_coord):
    """vor, div, T and ln p_s times the 0/1 band ``mask``; mass, energy and
    angular momentum are kept (:func:`with_integrals`)."""
    out = _mask_state(state, mask)
    return with_integrals(out, integrals(state, grid, sigma_coord), grid,
                          sigma_coord)


def sponge_factor_for_T(sponge_factor, grid):
    """``(n_sh, nlev)`` sponge factor of T: 1 for m = 0, the level's factor
    elsewhere."""
    return jnp.where((grid.ms == 0)[:, None], 1.0, sponge_factor[None, :])


def apply_sponge_filter(state, sponge_factor, sponge_factor_T):
    """Apply multiplicative sponge damping to vor, div, and T' at top levels.

    Damps vor and div toward zero.  Damps T perturbations (m != 0 modes)
    toward the zonal mean so that the mean thermal structure is preserved
    but eddy T anomalies are suppressed.

    Parameters
    ----------
    state : SpectralHydrostaticState
    sponge_factor : jax.Array, shape (nlev,)
        Per-level damping factors in [0, 1].
    sponge_factor_T : jax.Array, shape (n_sh, nlev)
        Per-mode T damping factor.  Iter-70: precomputed in
        ``_ensure_sponge_factor`` to avoid the per-step
        ``jnp.where(is_zonal, 1.0, sf)`` cost.  Equals 1.0 at m=0
        and ``sponge_factor[None,:]`` elsewhere.
    """
    # (nlev,) Rayleigh factor, or (n_sh, nlev) when the CAM-SE del2 top
    # sponge (scale-selective) is folded in.
    sf = sponge_factor if sponge_factor.ndim == 2 else sponge_factor[None, :]

    vor_hat_damped = state.vor_hat.data * sf
    div_hat_damped = state.div_hat.data * sf
    T_hat_damped = state.T_hat.data * sponge_factor_T

    return state._replace(
        vor_hat=state.vor_hat.replace(data=vor_hat_damped),
        div_hat=state.div_hat.replace(data=div_hat_damped),
        T_hat=state.T_hat.replace(data=T_hat_damped),
    )


# --- explicit-advection stability gate (2026-08-23 WB blowup) --------------
# The semi-implicit step treats ONLY the linear gravity-wave subsystem
# implicitly; the RK3 advection stays explicit with the spectral bound
#     u_ref * n_max * dt_step / R_earth <= sqrt(3)
# (imaginary-axis limit of SSP-RK3 on the fastest resolved advective mode).
# Measured at T63: dt=1800 with si_substeps=1 sits at u_crit ~ 97 m/s — under
# real winter jets — and blew up exponentially within 12 steps on every level
# count, feeding an entire training campaign mid-blowup 6-hour states.
# u_ref is a design wind envelope ABOVE expected maxima (~2x midlatitude
# jets), not the measured threshold: gating at the measured 97 m/s would
# re-legalise the blowup configuration at equality.
# One bound, one home: the deck gate (tests/unit/test_wb_campaign_dt_stability)
# and the runtime check both import these.
ADVECTIVE_CFL_U_REF = 150.0        # [m/s]
# Hard-error floor (#1663): real winter jets reach ~100 m/s; a spectral config
# whose u_crit falls below this on ssp_rk3 is the measured 2026-08-23 blowup
# class, not a design-margin false alarm.  Between this and u_ref it WARNS.
U_CRIT_HARD_FLOOR = 100.0          # [m/s]
RK3_ADVECTIVE_BOUND = math.sqrt(3.0)


def advective_cfl_courant(n_max: int, dt_step: float,
                          u_ref: float = ADVECTIVE_CFL_U_REF) -> float:
    """Courant number of the explicit advective step at wind ``u_ref``."""
    return u_ref * float(n_max) * float(dt_step) / constants.R_earth


def refuse_semi_implicit_hybrid(config: SpectralPEConfig, sigma_coord) -> None:
    """Refuse the semi-implicit path on hybrid levels.

    The SI temperature-coupling matrix (``compute_tau_matrix``) uses the sigma
    omega, while the hybrid explicit tendency uses the hybrid omega; they
    differ by ~8.7% on CAM6 L32, so the implicit and explicit gravity-wave
    terms do not cancel.  Refuse until that matrix is made hybrid-consistent.
    """
    uses_si = config.semi_implicit or str(config.time_integrator).lower() in (
        "leapfrog", "leapfrog_si")  # leapfrog always builds the SI matrices
    if uses_si and isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        raise NotImplementedError(
            "spectral semi-implicit stepping (semi_implicit=True or a leapfrog "
            "integrator) on hybrid sigma-pressure levels is "
            "refused: the semi-implicit temperature-coupling matrix assumes "
            "sigma levels (~8.7% off the hybrid tendency on CAM6 L32).  Use "
            "time_integrator='ssp_rk54' (semi_implicit=False) or sigma levels."
        )


def check_advective_cfl(n_max: int, dt: float, config: SpectralPEConfig) -> None:
    """Refuse a spectral configuration whose explicit advection is unstable.

    ``si_substeps`` subdivides the step ONLY on the semi-implicit path;
    an explicit configuration advances at the full ``dt``.
    """
    import warnings
    n_sub = int(config.si_substeps) if config.semi_implicit else 1
    dt_step = float(dt) / max(n_sub, 1)
    c = advective_cfl_courant(n_max, dt_step)
    if c <= RK3_ADVECTIVE_BOUND:
        return
    # #1663 review (warn-plus-refuse): the old blanket hard error keyed on the
    # u_ref=150 m/s DESIGN envelope over-blocked legitimate configs — the T42
    # dt=1800 Held-Suarez benchmark (u_crit~146, real jets ~40 m/s, stable) and
    # larger-stability integrators (ssp_rk34/rk4/ssp_rk54) for which the SSP-RK3
    # sqrt(3) bound is conservative.  But downgrading to a bare warning would
    # be void in a campaign harness (printed once per location, ignored by the
    # builder), silently re-admitting the 2026-08-23 blowup.  So: hard-error
    # ONLY the measured blowup class, warn the design-margin band / non-RK3.
    #   u_crit = the wind at which the SSP-RK3 advective Courant number hits the
    #   bound.  Real winter jets reach ~100 m/s (the incident sat at u_crit~97),
    #   so u_crit below that floor on ssp_rk3 is a genuine blowup risk.
    u_crit = RK3_ADVECTIVE_BOUND * constants.R_earth / (float(n_max) * dt_step)
    _detail = (f"advective Courant number {c:.2f} > {RK3_ADVECTIVE_BOUND:.2f} "
               f"(SSP-RK3 bound): u_crit={u_crit:.0f} m/s (n_max={n_max}, "
               f"dt={dt}, si_substeps={config.si_substeps}, "
               f"semi_implicit={config.semi_implicit}, "
               f"time_integrator={config.time_integrator}).")
    # Normalise the integrator name (GLM re-review: exact-match broke on
    # "SSP_RK3"/"ssp-rk3").  Gated to ssp_rk3 — the measured-blowup + default
    # integrator; the larger-stability schemes (ssp_rk34/rk4/ssp_rk54) carry
    # more headroom than the sqrt(3) u_crit assumes, so they WARN.  FOLLOW-UP
    # (GLM): a per-integrator advective bound would let the hard gate cover
    # them precisely, and the 100 m/s floor could rise toward ~120 for NN
    # training wind transients; both are threshold choices left to the owner.
    # The SI path ALWAYS executes ssp_rk3 (ssp_rk3_step_si) regardless of the
    # time_integrator field, so semi_implicit=True is ssp_rk3 for CFL purposes
    # (codex re-review: else semi_implicit + time_integrator=ssp_rk54 would warn
    # while actually running SSP-RK3).  Only the EXPLICIT path honours the field.
    _integrator = str(config.time_integrator).strip().lower().replace("-", "_")
    _is_rk3 = bool(config.semi_implicit) or _integrator == "ssp_rk3"
    if u_crit < U_CRIT_HARD_FLOOR and _is_rk3:
        raise ValueError(
            f"unstable spectral configuration: {_detail} u_crit is below the "
            f"{U_CRIT_HARD_FLOOR:.0f} m/s winter-jet floor on ssp_rk3 — the T63 "
            "dt=1800 blowup class of 2026-08-23 that silently trained a whole "
            "campaign mid-blowup. Raise si_substeps or lower dt.")
    warnings.warn(
        f"{_detail} u_crit is in the {U_CRIT_HARD_FLOOR:.0f}-"
        f"{ADVECTIVE_CFL_U_REF:.0f} m/s design-margin band (or a "
        "larger-stability integrator where the SSP-RK3 bound is conservative) "
        "— likely a false alarm for a low-jet case such as Held-Suarez, but "
        "verify the run's expected winds stay below u_crit.",
        RuntimeWarning, stacklevel=2)


def apply_spectral_filter_to_state(state, spectral_filter, *,
                                   filter_lnps: bool = False):
    """Apply exponential spectral filter to the prognostic fields.

    ``lnps`` is NOT filtered by default. Filtering it damps the
    high-wavenumber surface pressure every step while the static orography
    ``phis_hat`` keeps its full truncation sharpness, so the terrain-locked
    fine structure hydrostatic balance requires is destroyed within hours:
    measured on the T63L8 AIMIP configuration, 36 steps of the 0.01-strength
    filter turn a 213 Pa fixed p_s offset (unfiltered) into 1108 Pa,
    land-concentrated (1595 Pa land / 736 Pa ocean), physics-independent.
    The vor/div cascade this filter exists for does not involve lnps. If a
    long-rollout lnps spectral tail ever needs damping, add a WEAK dedicated
    term (or co-truncate phis to match) rather than re-enabling this one —
    at 0.01/step it is ~1e-72 at degree 63 after 6 h.

    Parameters
    ----------
    state : SpectralHydrostaticState
    spectral_filter : jax.Array, shape (n_sh,)
        Multiplicative filter per spectral coefficient.
    filter_lnps : bool
        Also filter ``lnps_hat`` (legacy behaviour), for SFNO emulators whose
        weights were trained under it (``SFNOPrimitiveEquationConfig.filter_lnps``).
    """
    sf_3d = spectral_filter[:, None]  # (n_sh, 1) for 3D fields
    sf_2d = spectral_filter           # (n_sh,) for 2D fields

    new_lnps = (state.lnps_hat.replace(data=state.lnps_hat.data * sf_2d)
                if filter_lnps else state.lnps_hat)
    return state._replace(
        vor_hat=state.vor_hat.replace(data=state.vor_hat.data * sf_3d),
        div_hat=state.div_hat.replace(data=state.div_hat.data * sf_3d),
        T_hat=state.T_hat.replace(data=state.T_hat.data * sf_3d),
        lnps_hat=new_lnps,
    )


def T_pressure_surface_correction_hat(grid, sigma_coord, T, p_s, apply_L):
    """Spectral coefficients ``L_p T - L T`` that take a linear isotropic T
    damping ``L`` from the eta surfaces to the pressure surface through each
    point (see ``SpectralPEConfig.T_damping_pressure_surfaces``).

    With ``p_k = A_k p_ref + B_k pi`` and ``delta = p_k(y) - p_k(x)``, a
    column ``T = T(p)`` gives ``T(y) = T(x) + T_p delta + T_pp delta^2 / 2``
    on the eta surface, so (``L 1 = 0``)

        L_p T - L T = -T_p B L(pi) - 1/2 T_pp B^2 [L(pi^2) - 2 pi L(pi)],

    with ``T_p``, ``T_pp`` those of the AREA-MEAN profile ``(p_bar_k,
    T_bar_k)`` (three-level quadratic, ``local_quadratic_dT_dp``), evaluated
    at the local ``p_k`` along that quadratic.  Over terrain the level means
    carry a Jensen term (the mean of a quadratic T(p) is T(p_bar_k) +
    T_pp/2 B_k^2 Var(pi)), so the scheme is exact for a uniform quadratic
    T(p) only up to that term (measured on DCMIP 2012 2-0-0: see
    ``SpectralPEConfig.T_damping_pressure_surfaces``).  The first term is CAM3's
    partial correction (Collins et al. 2004, eqs. 3.79-3.81 / 3.84); the
    second makes it exact for a horizontally uniform T quadratic in p, up to
    the Jensen term of the area means (above).  The horizontal-gradient terms
    of eq. 3.79 are neglected, as in CAM.  The mean profile (CAM uses the
    local column) keeps the correction from feeding back on the local
    vertical T structure: with the local column it is unstable under a strong
    per-step filter (see ``SpectralPEConfig.T_damping_pressure_surfaces``).  ``L(pi)``, ``L(pi^2)`` are applied in spectral
    space; the products are formed on the Gaussian grid and analysed back
    (CAM eqs. 3.178 / 3.193); the caller's 2/3 truncation removes the
    super-cutoff part, as for every other nonlinear term.

    ``T`` (n_lat, n_lon, nlev), ``p_s`` (n_lat, n_lon) grid fields;
    ``apply_L`` maps spectral coefficients (n_sh, k) to (n_sh, k).
    Returns (n_sh, nlev).
    """
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        B = sigma_coord.B_full.astype(T.dtype)
        p_full = pressure_from_hybrid(sigma_coord, p_s)
    else:
        B = sigma_coord.sigma_full.astype(T.dtype)
        p_full = p_s[..., None] * B
    w = (grid.grid_area / jnp.sum(grid.grid_area))[..., None]
    T_bar = jnp.sum(T * w, axis=(0, 1))
    p_bar = jnp.sum(p_full * w, axis=(0, 1))
    T_p_bar, T_pp = local_quadratic_dT_dp(T_bar, p_bar)
    T_p = T_p_bar + T_pp * (p_full - p_bar)
    # pi enters only through L, and L 1 = 0: work with q = pi - mean(pi) so
    # L(q^2) - 2 q L(q) = L(pi^2) - 2 pi L(pi) loses no digits (fp32).
    q = p_s - jnp.mean(p_s)
    L_q = sh_synthesis_3d(grid, apply_L(
        sh_analysis_3d(grid, jnp.stack([q, q * q], axis=-1))))
    L1, L2 = L_q[..., 0:1], L_q[..., 1:2]
    corr = -T_p * B * L1 - 0.5 * T_pp * B * B * (L2 - 2.0 * q[..., None] * L1)
    return sh_analysis_3d(grid, corr)


def correct_T_damping_pressure_surfaces(grid, sigma_coord, pre, post, factor,
                                        dealias_mask=None):
    """``post`` plus the pressure-surface correction of a post-step
    multiplicative T damping ``factor(n)`` (``L = factor - 1``; see
    ``SpectralPEConfig.T_damping_pressure_surfaces``), evaluated on the
    pre-damping state ``pre`` and, when ``dealias_mask`` is given, truncated
    to that band.  Shared by ``SpectralPrimitiveEquationModel`` and the
    functional training rollouts (``neural_gcm_spectral``); callers apply it
    only when the option is on."""
    T = sh_synthesis_3d(grid, pre.T_hat.data)
    p_s = jnp.exp(sh_synthesis(grid, pre.lnps_hat.data))
    corr = T_pressure_surface_correction_hat(
        grid, sigma_coord, T, p_s,
        lambda c: (factor[:, None] - 1.0) * c)
    if dealias_mask is not None:
        corr = corr * dealias_mask[:, None]
    return post._replace(
        T_hat=post.T_hat.replace(data=post.T_hat.data + corr))


def check_T_damping_pressure_surfaces(pe_config, sigma_coord):
    """Refuse an inert or ill-posed ``T_damping_pressure_surfaces`` for the
    functional rollouts (same refusals as the dycore factory / the model
    constructor: non-bool; no T hyperdiffusion to correct; fewer than 3
    levels).  Also refused with ``implicit_hyperdiff``: the functional
    rollouts apply no implicit hyperdiffusion to the state (only the model
    class does), so there would be no hyperdiffusion to correct."""
    flag = pe_config.T_damping_pressure_surfaces
    if not isinstance(flag, bool):
        raise ValueError(
            f"T_damping_pressure_surfaces must be a bool, got {flag!r}")
    if not flag:
        return
    if pe_config.implicit_hyperdiff:
        raise ValueError(
            "spectral_t_damping_pressure_surfaces with implicit_hyperdiff: the "
            "tendency then carries no explicit T hyperdiffusion and the "
            "functional training rollouts run no implicit one on the state, so "
            "there is no hyperdiffusion to correct.")
    # the coefficient spectral_pe_tendencies actually uses
    _hd = pe_config.hyperdiff_coeff
    if pe_config.semi_implicit and pe_config.si_hyperdiff_boost != 1.0:
        _hd = _hd * pe_config.si_hyperdiff_boost
    if not (pe_config.hyperdiff_coeff > 0 and _hd > 0):
        raise ValueError(
            "spectral_t_damping_pressure_surfaces: this run has no T "
            "hyperdiffusion to correct (hyperdiff_coeff <= 0, or zeroed by "
            "si_hyperdiff_boost); it would be inert.")
    if sigma_coord.n_levels < 3:
        raise ValueError(
            "T_damping_pressure_surfaces needs nlev >= 3 (three-level "
            f"vertical quadratic), got nlev={sigma_coord.n_levels}")


def apply_filter_to_tracers(tracers, multiplicative_filter, grid):
    """Apply a per-SH-mode multiplicative filter to grid-space tracers.

    Tracers are stored on the model grid (shape ``(n_lat, n_lon, nlev)``)
    in :class:`SpectralHydrostaticState`, so a single SH round-trip per
    tracer per step is required: ``q_grid → q_hat → q_hat * filter →
    q_grid_filtered``.  The same diagonal filter is reused for the
    spectral exponential (de-aliasing) post-step damping AND the
    implicit hyperdiffusion damping — both are pure pointwise
    multiplications in spectral space, so they collapse into one filter
    applied via one transform pair.

    Parameters
    ----------
    tracers : dict[str, Field | jax.Array] or None
        Tracer dict with grid-space values (shape ``(n_lat, n_lon, nlev)``).
        ``Field`` and raw-array values are duck-typed.  ``None`` is a
        no-op (returns ``None``).
    multiplicative_filter : jax.Array, shape (n_sh,)
        Diagonal filter per spherical-harmonic coefficient.  Typically a
        product of ``spectral_filter`` and ``exp(-nu · eig · dt_eff)``.
    grid : GaussianGrid

    Returns
    -------
    dict or None
        Filtered tracers, container-type-preserving (Field stays Field,
        raw stays raw).
    """
    if tracers is None or multiplicative_filter is None:
        return tracers
    sf_3d = multiplicative_filter[:, None]  # (n_sh, 1) — broadcasts over level
    names = list(tracers.keys())
    if not names:
        return tracers
    # Iter-85: stack all tracers along the trailing axis and do ONE
    # SH analysis + ONE multiply + ONE SH synthesis.  Both
    # ``sh_analysis_3d`` and ``sh_synthesis_3d`` treat any trailing
    # axis as a passive batch — so 5 tracers (q_v, q_c, q_r, q_i, q_s)
    # collapse from 10 SH transforms (5 forward + 5 inverse) to 2.
    sample = tracers[names[0]]
    sample_data = sample.data if hasattr(sample, "data") else sample
    n_lat_q, n_lon_q, nlev_q = sample_data.shape
    n_tracers = len(names)
    # Track each tracer's dtype so we can cast back per-tracer at the end.
    raw = [
        (tracers[n].data if hasattr(tracers[n], "data") else tracers[n])
        for n in names
    ]
    # Promote all to the highest float dtype to avoid silent precision loss
    # in the SH transform (SH transforms internally promote to complex128).
    target_dtype = jnp.result_type(*[r.dtype for r in raw])
    stacked = jnp.stack(
        [r.astype(target_dtype) for r in raw], axis=-1,
    )  # (n_lat, n_lon, nlev, n_tracers)
    flat = stacked.reshape(n_lat_q, n_lon_q, nlev_q * n_tracers)
    hat_flat = sh_analysis_3d(grid, flat)  # (n_sh, nlev * n_tracers)
    hat_filtered_flat = hat_flat * sf_3d
    grid_filtered_flat = sh_synthesis_3d(grid, hat_filtered_flat)
    grid_filtered = grid_filtered_flat.reshape(
        n_lat_q, n_lon_q, nlev_q, n_tracers,
    )
    out = {}
    for i, name in enumerate(names):
        value = tracers[name]
        out_data = grid_filtered[..., i]
        if hasattr(value, "data") and hasattr(value, "replace"):
            out[name] = value.replace(data=out_data.astype(value.data.dtype))
        else:
            out[name] = out_data.astype(value.dtype)
    return out


# =============================================================================
# Global dry mass on sigma coordinates (free functions)
#
# The anchored-mass fixer used to live only as methods on
# ``SpectralPrimitiveEquationModel``. The AIMIP / learned-physics lane does not
# use that class — it integrates through the functional
# ``legoesm.training.neural_gcm_spectral.spectral_rollout`` — so the fixer was
# unreachable there, and both AIMIP dycore arms (classical, column_nn) drifted.
# The math lives here once; the class methods below delegate.
# =============================================================================

def layer_mass(state, grid, sigma_coord):
    """Pressure thickness ``dp >= 0`` [Pa] of every layer on the grid."""
    p_s = jnp.exp(sh_synthesis(grid, state.lnps_hat.data))
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        return jnp.maximum(dp_from_hybrid(sigma_coord, p_s), 0.0)
    return p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype)


def return_damping_loss(pre, post, grid, sigma_coord, c_p=constants.c_pd,
                        heating: bool = True, *, return_integrals: bool = False):
    """``post``, the state a damping (filter, sponge, diffusion, drag) made of
    ``pre``, with what the damping took from each layer given back:

    - its kinetic energy, as heat ``-dK / c_p`` where the wind lost it
      (``heating``);
    - its axial angular momentum, the component the primitive equations keep
      on a rotating planet, as a solid-body rotation: a damping acts on shear,
      and a rotating atmosphere at rest has none;
    - its mass-weighted mean temperature: a damping acts on differences, but
      the coefficients that keep the plain mean do not keep the one weighted
      with the layer's mass.

    The means are taken over the energy ``c_p T + K`` after the truncation of
    the heat, so each layer keeps its energy and angular momentum to
    rounding.  Over a rough surface pressure a filter of the coefficients can
    raise the mass-weighted kinetic energy of a layer: that heat is negative
    and the budget still closes.  The 2/3 state truncation, applied after
    this, keeps the global integrals, not those of each layer."""
    acc = conservation_accumulator(post.T_hat.data)
    n = post.T_hat.data.shape[-1]
    a = grid.radius
    is_hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    vor_pair = jnp.concatenate([pre.vor_hat.data, post.vor_hat.data], axis=-1)
    div_pair = jnp.concatenate([pre.div_hat.data, post.div_hat.data], axis=-1)

    same_lnps = pre.lnps_hat.data is post.lnps_hat.data
    lnps_slots = (
        [post.lnps_hat.data[:, jnp.newaxis]]
        if same_lnps
        else [pre.lnps_hat.data[:, jnp.newaxis], post.lnps_hat.data[:, jnp.newaxis]]
    )
    # On sigma coordinates when the state precision matches the conservation
    # accumulator (e.g. fp64 runs), Parseval eliminates synthesizing T_pre,
    # T_post, and heat (3*nlev fewer syntheses).  Hybrid (for max(dp, 0)
    # safety) and fp32-with-fp64-accumulator runs keep grid T in ``acc``
    # precision so pressure spectra never lose digits before subtraction.
    _use_parseval_T = (
        (not is_hybrid) and (jnp.real(post.T_hat.data).dtype == acc)
    )
    scalar_parts = ([] if _use_parseval_T
                    else [jnp.concatenate([pre.T_hat.data, post.T_hat.data], axis=-1)])
    scalar_parts.extend(lnps_slots)
    u_cos, v_cos, sp_grid, _ = sh_synthesis_uv_and_scalars_3d(
        grid, vor_pair, div_pair,
        scalars_pnm=jnp.concatenate(scalar_parts, axis=-1),
    )
    m2 = 2 * n
    lnps_off = 0 if _use_parseval_T else m2
    T = None if _use_parseval_T else sp_grid[..., 0:m2]
    cos = grid.cos_lat[:, None, None]
    u = u_cos / cos
    v = v_cos / cos

    if same_lnps:
        ps1 = jnp.exp(sp_grid[..., lnps_off])
        dp1 = (jnp.maximum(dp_from_hybrid(sigma_coord, ps1), 0.0)
               if is_hybrid else ps1[..., None] * sigma_coord.dsigma.astype(ps1.dtype))
        dp0, ps0 = dp1, ps1
    else:
        ps0 = jnp.exp(sp_grid[..., lnps_off])
        ps1 = jnp.exp(sp_grid[..., lnps_off + 1])
        if is_hybrid:
            dp0 = jnp.maximum(dp_from_hybrid(sigma_coord, ps0), 0.0)
            dp1 = jnp.maximum(dp_from_hybrid(sigma_coord, ps1), 0.0)
        else:
            dsig = sigma_coord.dsigma.astype(ps1.dtype)
            dp0, dp1 = ps0[..., None] * dsig, ps1[..., None] * dsig
    w0 = grid.grid_area[..., None].astype(acc) * dp0.astype(acc)
    w1 = w0 if same_lnps else grid.grid_area[..., None].astype(acc) * dp1.astype(acc)

    def total(x):
        return jnp.sum(x, axis=(0, 1))
    arm = grid.radius * cos
    spin = (total(w0 * arm * u[..., :n]) - total(w1 * arm * u[..., n:])) / total(
        w1 * arm ** 2)
    K0 = 0.5 * (u[..., :n] ** 2 + v[..., :n] ** 2)
    K1 = 0.5 * ((u[..., n:] + spin * arm) ** 2 + v[..., n:] ** 2)
    T_hat = post.T_hat.data
    if _use_parseval_T:
        ps_in = ([ps1[..., jnp.newaxis]] if same_lnps
                 else [ps0[..., jnp.newaxis], ps1[..., jnp.newaxis]])
        if heating:
            raw_heat = ((K0 - K1) if same_lnps else (dp0 / dp1 * K0 - K1)) / c_p
            an = sh_analysis_3d(grid, jnp.concatenate([raw_heat] + ps_in, axis=-1))
            heat = an[:, :n]
            T_hat = T_hat + heat
            ps_hats = an[:, n:]
            K_part = (total(w0 * K0) - total(w1 * K1)) / c_p
        else:
            ps_hats = sh_analysis_3d(grid, jnp.concatenate(ps_in, axis=-1))
            K_part = 0.0
        _c_acc = jnp.complex128 if acc == jnp.float64 else T_hat.dtype
        if same_lnps:
            ps1_hat = ps_hats[:, 0].astype(_c_acc)
            T_part = _layer_sums_from_ps_hat(
                pre.T_hat.data.astype(_c_acc) - T_hat.astype(_c_acc),
                ps1_hat, sigma_coord, grid,
            )
        else:
            ps0_hat = ps_hats[:, 0].astype(_c_acc)
            ps1_hat = ps_hats[:, 1].astype(_c_acc)
            T_part = (
                _layer_sums_from_ps_hat(pre.T_hat.data.astype(_c_acc), ps0_hat, sigma_coord, grid)
                - _layer_sums_from_ps_hat(T_hat.astype(_c_acc), ps1_hat, sigma_coord, grid)
            )
        mean = (T_part + K_part) / total(w1)
    else:
        T1 = T[..., n:]
        if heating:
            raw_heat = ((K0 - K1) if same_lnps else (dp0 / dp1 * K0 - K1)) / c_p
            heat = sh_analysis_3d(grid, raw_heat)
            T_hat, T1 = T_hat + heat, T1 + sh_synthesis_3d(grid, heat)
            mean = (total(w0 * (T[..., :n] + K0 / c_p)) - total(w1 * (T1 + K1 / c_p))) / total(w1)
        else:
            mean = (total(w0 * T[..., :n]) - total(w1 * T1)) / total(w1)
    T_hat_out = T_hat.at[0].add(
        (mean * math.sqrt(4.0 * math.pi)).astype(T_hat.dtype)
    ).astype(post.T_hat.data.dtype)
    out = post._replace(
        vor_hat=post.vor_hat.replace(
            data=_with_rotation(post.vor_hat.data, spin, grid)),
        T_hat=post.T_hat.replace(data=T_hat_out),
    )
    if not return_integrals:
        return out
    if (
        (not is_hybrid)
        and _use_parseval_T
        and all(
            x.dtype == jnp.complex128
            for x in (
                post.vor_hat.data,
                post.div_hat.data,
                post.T_hat.data,
                post.lnps_hat.data,
                pre.vor_hat.data,
                pre.div_hat.data,
                pre.lnps_hat.data,
            )
        )
        and ps1.dtype == jnp.float64
        and grid.Pnm.dtype == jnp.float64
        and grid.ilap.dtype == jnp.float64
    ):
        twice = jnp.where(grid.ms == 0, 1.0, 2.0)
        mass_out = jnp.sum(grid.grid_area * ps1)
        thermal_and_phis = (
            c_p * jnp.sum(_layer_sums_from_ps_hat(
                T_hat_out, ps1_hat, sigma_coord, grid,
            ))
            + (a * a) * jnp.sum(
                twice * jnp.real(jnp.conj(ps1_hat) * post.phis_hat.data),
            )
        )
        energy_out = thermal_and_phis + jnp.sum(w1 * K1)
        wind_out = jnp.sum(w1 * arm * (u[..., n:] + spin * arm))
        planet_out = jnp.sum(
            grid.grid_area * grid.omega * arm[..., 0] ** 2
            * (jnp.sum(dp1, axis=-1) - constants.p_ref),
        )
        return out, (mass_out, energy_out, wind_out + planet_out)
    return out, integrals(out, grid, sigma_coord, c_p)


def integrals(state, grid, sigma_coord, c_p=constants.c_pd):
    """``(mass, energy, spin)``, in fp64: the integrals over the sphere of
    ``p_s``, of the total energy ``sum_k dp_k (c_p T + K) + phi_s p_s`` and of
    the absolute axial angular momentum ``sum_k dp_k (r u + Omega r^2)``, less
    that of ``p_ref`` of air at rest: the planet turns at 465 m/s, and the last
    digits of its share hid the wind's (1e-12 m/s in 20 steps)."""
    return _sums(state, grid, sigma_coord, c_p)[:3]


def _sums(state, grid, sigma_coord, c_p):
    """:func:`integrals`, then of each level the angular momentum of its wind,
    its moment of inertia and its air."""
    wide = jax.tree.map(lambda x: x.astype(jnp.complex128),
                        state._replace(tracers=None))
    n = wide.T_hat.data.shape[-1]
    a = grid.radius
    is_hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    # On sigma coordinates, Parseval eliminates the fp64 synthesis of T (nlev
    # levels) and phis (1 level), replacing them with a single 2D sh_analysis(p_s).
    # Hybrid keeps grid T for max(dp, 0) safety.
    scalar_parts = (
        [wide.T_hat.data, wide.lnps_hat.data[:, jnp.newaxis],
         wide.phis_hat.data[:, jnp.newaxis]]
        if is_hybrid
        else [wide.lnps_hat.data[:, jnp.newaxis]]
    )
    u_cos, v_cos, sp_grid, _ = sh_synthesis_uv_and_scalars_3d(
        grid, wide.vor_hat.data, wide.div_hat.data,
        scalars_pnm=jnp.concatenate(scalar_parts, axis=-1),
    )
    cos = grid.cos_lat[:, None, None]
    u = u_cos / cos
    v = v_cos / cos
    off = n if is_hybrid else 0
    p_s = jnp.exp(sp_grid[..., off])
    if is_hybrid:
        T = sp_grid[..., 0:n]
        phis = sp_grid[..., off + 1]
        dp = jnp.maximum(dp_from_hybrid(sigma_coord, p_s), 0.0)
        energy = jnp.sum(
            grid.grid_area * (
                jnp.sum(dp * (c_p * T + 0.5 * (u * u + v * v)), axis=-1) + phis * p_s
            )
        )
    else:
        dp = p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype)
        ps_hat = sh_analysis(grid, p_s).astype(jnp.complex128)
        twice = jnp.where(grid.ms == 0, 1.0, 2.0)
        thermal_and_phis = (
            c_p * jnp.sum(_layer_sums_from_ps_hat(
                wide.T_hat.data, ps_hat, sigma_coord, grid,
            ))
            + (a * a) * jnp.sum(
                twice * jnp.real(jnp.conj(ps_hat) * wide.phis_hat.data),
            )
        )
        ke_energy = jnp.sum(
            grid.grid_area * jnp.sum(dp * 0.5 * (u * u + v * v), axis=-1),
        )
        energy = thermal_and_phis + ke_energy
    arm = a * cos
    planet = grid.omega * arm[..., 0] ** 2 * (jnp.sum(dp, axis=-1) - constants.p_ref)
    air = grid.grid_area[..., None] * dp
    wind, inertia, air = (jnp.sum(x, axis=(0, 1))
                          for x in (air * arm * u, air * arm ** 2, air))
    mass = jnp.sum(grid.grid_area * p_s)
    planet_sum = jnp.sum(grid.grid_area * planet)
    return mass, energy, jnp.sum(wind) + planet_sum, wind, inertia, air


def _sums_batch(states, grid, sigma_coord, c_p=constants.c_pd):
    """Batched :func:`_sums` over ``K`` states in ONE shared-IRFFT synthesis."""
    states = tuple(states)
    k_cnt = len(states)
    if k_cnt == 1:
        return (_sums(states[0], grid, sigma_coord, c_p),)
    wides = tuple(
        jax.tree.map(lambda x: x.astype(jnp.complex128), st._replace(tracers=None))
        for st in states
    )
    n = wides[0].T_hat.data.shape[-1]
    a = grid.radius
    is_hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    vor_all = jnp.concatenate([w.vor_hat.data for w in wides], axis=-1)
    div_all = jnp.concatenate([w.div_hat.data for w in wides], axis=-1)
    lnps_all = jnp.stack([w.lnps_hat.data for w in wides], axis=-1)
    scalar_parts = (
        [jnp.concatenate([w.T_hat.data for w in wides], axis=-1),
         lnps_all,
         jnp.stack([w.phis_hat.data for w in wides], axis=-1)]
        if is_hybrid
        else [lnps_all]
    )
    u_cos, v_cos, sp_grid, _ = sh_synthesis_uv_and_scalars_3d(
        grid, vor_all, div_all,
        scalars_pnm=jnp.concatenate(scalar_parts, axis=-1),
    )
    cos = grid.cos_lat[:, None, None]
    kn = k_cnt * n
    u_all = u_cos / cos
    v_all = v_cos / cos
    off = kn if is_hybrid else 0
    ps_all = jnp.exp(sp_grid[..., off:off + k_cnt])
    ps_hats = (
        None if is_hybrid
        else sh_analysis_3d(grid, ps_all).astype(jnp.complex128)
    )
    twice = jnp.where(grid.ms == 0, 1.0, 2.0)
    arm = a * cos
    results = []
    for i, w in enumerate(wides):
        sl = slice(i * n, (i + 1) * n)
        u = u_all[..., sl]
        v = v_all[..., sl]
        p_s = ps_all[..., i]
        if is_hybrid:
            T = sp_grid[..., sl]
            phis = sp_grid[..., off + k_cnt + i]
            dp = jnp.maximum(dp_from_hybrid(sigma_coord, p_s), 0.0)
            energy = jnp.sum(
                grid.grid_area * (
                    jnp.sum(dp * (c_p * T + 0.5 * (u * u + v * v)), axis=-1)
                    + phis * p_s
                )
            )
        else:
            dp = p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype)
            ps_hat = ps_hats[:, i]
            thermal_and_phis = (
                c_p * jnp.sum(_layer_sums_from_ps_hat(
                    w.T_hat.data, ps_hat, sigma_coord, grid,
                ))
                + (a * a) * jnp.sum(
                    twice * jnp.real(jnp.conj(ps_hat) * w.phis_hat.data),
                )
            )
            ke_energy = jnp.sum(
                grid.grid_area * jnp.sum(dp * 0.5 * (u * u + v * v), axis=-1),
            )
            energy = thermal_and_phis + ke_energy
        planet = grid.omega * arm[..., 0] ** 2 * (jnp.sum(dp, axis=-1) - constants.p_ref)
        air = grid.grid_area[..., None] * dp
        wind, inertia, air_s = (
            jnp.sum(x, axis=(0, 1))
            for x in (air * arm * u, air * arm ** 2, air)
        )
        mass = jnp.sum(grid.grid_area * p_s)
        planet_sum = jnp.sum(grid.grid_area * planet)
        results.append((mass, energy, jnp.sum(wind) + planet_sum, wind, inertia, air_s))
    return tuple(results)


def with_integrals_batch(states, targets, grid, sigma_coord, c_p=constants.c_pd):
    """Batched :func:`with_integrals` over ``K`` states in ONE batched synthesis."""
    states = tuple(states)
    targets = tuple(targets)
    if len(states) == 1:
        return (with_integrals(states[0], targets[0], grid, sigma_coord, c_p),)
    # Batch lnps_with_mass across all K states (2 batched 2D syntheses total).
    y00 = grid.Pnm[0, 0].astype(jnp.float64)
    shapes = [st.lnps_hat.data.at[0].set(0.0) for st in states]
    q0 = jnp.sum(
        grid.grid_area[..., None] * jnp.exp(sh_synthesis_3d(
            grid, jnp.stack([s.astype(jnp.complex128) for s in shapes], axis=-1),
        )),
        axis=(0, 1),
    )
    firsts = [
        s.at[0].set((jnp.log(t[0] / q0[i]) / y00).astype(s.dtype))
        for i, (s, t) in enumerate(zip(shapes, targets))
    ]
    q1 = jnp.sum(
        grid.grid_area[..., None] * jnp.exp(sh_synthesis_3d(
            grid, jnp.stack([f.astype(jnp.complex128) for f in firsts], axis=-1),
        )),
        axis=(0, 1),
    )
    mass_states = tuple(
        st._replace(lnps_hat=st.lnps_hat.replace(
            data=f.at[0].add((jnp.log(t[0] / q1[i]) / y00).astype(f.dtype)),
        ))
        for i, (st, f, t) in enumerate(zip(states, firsts, targets))
    )
    sums_list = _sums_batch(mass_states, grid, sigma_coord, c_p)
    out = []
    for st, (_, energy, spin), (_, e, now, wind, inertia, air) in zip(
        mass_states, targets, sums_list,
    ):
        old = st.vor_hat.data
        vor_hat = _with_rotation(old, (spin - now) / jnp.sum(inertia), grid, inertia)
        turn = jnp.sum(vor_hat.real.astype(e.dtype) - old.real, axis=0) / _VOR_HAT_OF_TURN
        e = e + jnp.sum(turn * (wind + 0.5 * turn * inertia))
        warm = (energy - e) / (c_p * jnp.sum(air))
        out.append(st._replace(
            vor_hat=st.vor_hat.replace(data=vor_hat),
            T_hat=st.T_hat.replace(data=_add_to_levels(
                st.T_hat.data, 0, warm * math.sqrt(4.0 * math.pi), air)),
        ))
    return tuple(out)


def integral_rates(state, tend, grid, sigma_coord, c_p=constants.c_pd):
    """Rates of :func:`integrals` under the tendency ``tend`` at ``state``:
    what the physics and the surface give or take; the dynamics' own share is
    its truncation error."""
    fields = ("vor_hat", "div_hat", "T_hat", "lnps_hat")

    def of(parts):
        return integrals(state._replace(**dict(zip(fields, parts))), grid,
                         sigma_coord, c_p)
    at = tuple(getattr(state, f) for f in fields)
    # a coupled run hands over fp32 states with fp64 tendencies
    along = match_leaf_dtypes(tuple(getattr(tend, f) for f in fields), at)
    return jax.jvp(of, (at,), (along,))[1]


def advance_with_integrals(state, tendency_fn, dt, grid, sigma_coord,
                           integrator, si_data=None, si_substeps: int = 1,
                           forced: bool = True, remat: bool = False, *,
                           return_totals: bool = False):
    """One step of the hydrostatic core, the integrator alone (explicit, or
    semi-implicit RK3 over ``si_substeps`` with ``si_data``).

    ``tendency_fn(state)`` returns ``(tendency, extra)``; the result is
    ``(state, extra integrated over dt)``, the latter ``None`` with
    ``si_data``.  ``forced=False`` says the tendency is the dynamics' alone,
    its friction returned as heat.
    ``remat`` checkpoints each semi-implicit substep.

    Mass, energy and angular momentum are integrated beside the state with
    the state's own stage weights, and the global means of ln p_s and T and
    the solid-body rotation follow from them: a Runge-Kutta combination of
    ln p_s, T and wind levels does not keep their products (mass 2e-11 in 20
    steps; energy -7e-8 per day after an unbalanced start)."""
    _dphis_dlon = (
        None if forced
        else sh_synthesis(
            grid,
            (1j * grid.ms).astype(
                jnp.result_type(state.phis_hat.data.dtype, jnp.complex64),
            ) * state.phis_hat.data,
        )
    )

    def rates(s, tend):
        if forced:
            return integral_rates(s, tend, grid, sigma_coord)
        # :func:`without_mass_source` and :func:`_without_sources`: known
        # without a transform of the tendency
        p_s = jnp.exp(sh_synthesis(grid, s.lnps_hat.data))
        return (jnp.zeros(()), jnp.zeros(()),
                mountain_torque(s.phis_hat.data, p_s, grid, dphis_dlon=_dphis_dlon))

    totals = integrals(state, grid, sigma_coord)
    if si_data is not None:
        def substep(pair, _):
            new = ssp_rk3_step_si(
                pair[0], lambda s: tendency_fn(s)[0], dt / si_substeps,
                si_data, grid, mass=pair[1], mass_rate=rates)
            # fp64 matrices must not promote an fp32 state
            return jax.tree.map(lambda x, old: x.astype(old.dtype), new, pair), None
        # Without ``remat`` the backward pass holds every substep's tendency
        # intermediates at once: 202 GiB for 3 substeps at T63/L32.
        body = jax.checkpoint(substep) if remat and si_substeps > 1 else substep
        pair, _ = jax.lax.scan(body, (state, totals), None, length=si_substeps)
        out = with_integrals(*pair, grid, sigma_coord)
        return (out, None, pair[1]) if return_totals else (out, None)

    def pair_fn(pair):
        tend, extra = tendency_fn(pair[0])
        return tend, (rates(pair[0], tend), extra)

    zero = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype),
                        jax.eval_shape(lambda s: tendency_fn(s)[1], state))
    result, (totals, acc) = dispatch_integrator(
        (state, (totals, zero)), pair_fn, dt, integrator)
    out = with_integrals(result, totals, grid, sigma_coord)
    return (out, acc, totals) if return_totals else (out, acc)


def mountain_torque(phis_hat, p_s, grid, *, dphis_dlon=None):
    """Axial torque of the surface on the air, ``-int p_s dphi_s/dlon dA`` [the
    unit of ``spin`` in :func:`integrals`, per second]."""
    if dphis_dlon is None:
        dphis_dlon = sh_synthesis(
            grid,
            (1j * grid.ms).astype(
                jnp.result_type(phis_hat.dtype, jnp.complex64),
            ) * phis_hat,
        )
    # Match spectral_gradient_3d's cos_lat / clip(cos_lat, _COS_LAT_MIN) factor
    # (exact 1.0 on every Gaussian grid) without computing the unused Hnm leg.
    cos_ratio = grid.cos_lat[:, None] / jnp.clip(grid.cos_lat[:, None], _COS_LAT_MIN, None)
    return -jnp.sum(grid.grid_area * cos_ratio * p_s * dphis_dlon)


def with_integrals(state, target, grid, sigma_coord, c_p=constants.c_pd):
    """``state`` with the three coefficients that hold the global
    :func:`integrals` diagnosed from ``target = (mass, energy, spin)``: the
    mean of ln p_s, of T, and the solid-body rotation; every other mode is
    unchanged.  A time step that treats gravity waves implicitly combines time
    levels of ln p_s, T and the wind linearly; mass, energy and momentum are
    products of them and do not follow."""
    mass, energy, spin = target
    state = with_mass(state, mass, grid)
    _, e, now, wind, inertia, air = _sums(state, grid, sigma_coord, c_p)
    old = state.vor_hat.data
    vor_hat = _with_rotation(old, (spin - now) / jnp.sum(inertia), grid, inertia)
    # the energy of that rotation, as stored: no second pass over the grid
    turn = jnp.sum(vor_hat.real.astype(e.dtype) - old.real, axis=0) / _VOR_HAT_OF_TURN
    e = e + jnp.sum(turn * (wind + 0.5 * turn * inertia))
    warm = (energy - e) / (c_p * jnp.sum(air))
    return state._replace(
        vor_hat=state.vor_hat.replace(data=vor_hat),
        T_hat=state.T_hat.replace(data=_add_to_levels(
            state.T_hat.data, 0, warm * math.sqrt(4.0 * math.pi), air)))


def _add_to_levels(x_hat, mode, change, weight):
    """``x_hat`` plus the real ``change`` of the coefficient ``mode`` on every
    level, keeping ``sum_k weight_k x_k``: an fp32 coefficient (the mean
    temperature, 250 K) rounds each level on its own, 1e-8 of the energy a step.
    What the storage drops of a level goes to the next, from the ground up; lost
    is what the top level drops."""
    if jnp.finfo(x_hat.dtype).dtype == jnp.finfo(change.dtype).dtype:
        return x_hat.at[mode].add(change)

    def store(dropped, level):
        x, w = level
        x = x + dropped / w
        kept = round_to(x, x_hat.real.dtype)
        return (x - kept) * w, kept
    wide = x_hat[mode].real.astype(change.dtype) + change
    kept = jax.lax.scan(store, jnp.zeros((), change.dtype),
                        (wide, weight.astype(change.dtype)), reverse=True,
                        unroll=wide.shape[0])[1]
    return x_hat.at[mode].set(kept.astype(x_hat.dtype))


def _without_sources(state, dvor_hat, ddiv_hat, dT_hat, dlnps_hat,
                     u_cos, v_cos, T, p_s, grid, sigma_coord, *,
                     phis=None, dphis_dlon=None, ps_hat=None, dlnps_grid=None,
                     wind_parseval=None):
    """``(dvor_hat, dT_hat)`` of the dynamics with the solid-body and the mean
    part that leave the global energy unchanged and the angular momentum to
    the mountain torque ``-int p_s dphi_s/dlon dA`` alone (:func:`integrals`).
    The products of the equations keep both, their truncation to the resolved
    modes does not: over a 2.5 km mountain at T42 it made 4e-7 of the energy
    and 1e-3 m/s of mean wind per day.  This is a projection of the truncated
    tendency with global sums, not a local identity: its size is the
    truncation error, and falls with the resolution (-4e-6 of the energy per
    day at T21, -4e-7 at T42).  The twin of :func:`without_mass_source`."""
    c_p, cos = constants.c_pd, grid.cos_lat[:, None, None]
    area, arm = grid.grid_area[..., None], grid.radius * cos
    w = area * sigma_coord.layer_thickness_dp(p_s)
    if dlnps_grid is None:
        dlnps_grid = sh_synthesis(grid, dlnps_hat)
    dps = p_s * dlnps_grid
    b = (sigma_coord.dB if isinstance(sigma_coord, HybridSigmaPressureCoordinate)
         else sigma_coord.dsigma)
    dw = area * b * dps[..., None]
    torque = mountain_torque(state.phis_hat.data, p_s, grid, dphis_dlon=dphis_dlon)
    if wind_parseval is not None and ps_hat is not None:
        # Exact discrete Parseval transpose of uv_from_vordiv_3d: uses the
        # (dp*u_cos, dp*v_cos) and p_s*cos^2 spectra already computed in the
        # stage's single sh_analysis_multi_3d, eliminating a full 3D synthesis.
        Fu_oc2, Fu_dmu, Fv_oc2, Fv_dmu, ps_cos2_dmu = wind_parseval
        a = grid.radius
        dpsi_hat = grid.ilap[:, None] * dvor_hat
        dchi_hat = grid.ilap[:, None] * ddiv_hat
        im_ms = (1j * grid.ms).astype(dpsi_hat.dtype)[:, None]
        twice = jnp.where(grid.ms == 0, 1.0, 2.0)
        if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
            b_lev = sigma_coord.dB.astype(dpsi_hat.real.dtype)
            dA_lev = (sigma_coord.dA * sigma_coord.p_ref).astype(dpsi_hat.real.dtype)
            cos2_dmu = jnp.where(
                grid.ms == 0,
                -2.0 * jnp.pi * jnp.sum(grid.weights[:, None] * grid.Hnm, axis=0),
                0.0,
            ).astype(ps_cos2_dmu.dtype)
            dpsi_dA = jnp.sum(dpsi_hat * dA_lev[None, :], axis=-1)
            spin_dA = -(a * a) * jnp.sum(
                twice * jnp.real(jnp.conj(cos2_dmu) * dpsi_dA),
            )
        else:
            b_lev = sigma_coord.dsigma.astype(dpsi_hat.real.dtype)
            spin_dA = 0.0
        dpsi_b = jnp.sum(dpsi_hat * b_lev[None, :], axis=-1)
        dchi_b = jnp.sum(dchi_hat * b_lev[None, :], axis=-1)
        spin_wind = (
            spin_dA
            + (a * a) * jnp.sum(twice * jnp.real(
                -jnp.conj(ps_cos2_dmu) * dpsi_b
                + jnp.conj(ps_hat) * (im_ms[:, 0] * dchi_b)
            ))
        )
        spin = (
            jnp.sum(a * dw * (u_cos + grid.omega * arm * cos))
            + spin_wind
            - torque
        )
        turn = -spin / jnp.sum(w * arm ** 2)
        ke_rate = a * jnp.sum(twice[:, None] * jnp.real(
            -jnp.conj(Fu_dmu) * dpsi_hat
            + jnp.conj(Fu_oc2) * (im_ms * dchi_hat)
            + jnp.conj(Fv_oc2) * (im_ms * dpsi_hat)
            + jnp.conj(Fv_dmu) * dchi_hat
        ))
        ke_rate_after_turn = ke_rate + turn * a * jnp.sum(w * u_cos)
    else:
        du_cos, dv_cos = uv_from_vordiv_3d(grid, dvor_hat, ddiv_hat)
        spin = jnp.sum(grid.radius * (dw * (u_cos + grid.omega * arm * cos) + w * du_cos)
                       ) - torque
        turn = -spin / jnp.sum(w * arm ** 2)
        du_cos = du_cos + turn * arm * cos
        ke_rate_after_turn = jnp.sum(
            w * (u_cos * du_cos + v_cos * dv_cos) / cos ** 2,
        )
    if phis is None:
        phis = sh_synthesis(grid, state.phis_hat.data)
    dT_sum = (
        _layer_sums_from_ps_hat(dT_hat, ps_hat, sigma_coord, grid)
        if ps_hat is not None
        else _layer_sums(dT_hat, w, grid)
    )
    energy = (
        jnp.sum(dw * (c_p * T + 0.5 * (u_cos ** 2 + v_cos ** 2) / cos ** 2))
        + ke_rate_after_turn
        + c_p * jnp.sum(dT_sum)
        + jnp.sum(grid.grid_area * dps * phis))
    warm = -energy / (c_p * jnp.sum(w))
    return _with_rotation(dvor_hat, turn, grid), dT_hat.at[0].add(
        (warm * math.sqrt(4.0 * math.pi)).astype(dT_hat.dtype))


def _layer_sums_from_ps_hat(x_hat, ps_hat, sigma_coord, grid):
    """``sum_ij (area * dp_ijk) x_ijk`` per layer using the 2D spectrum ``ps_hat``.

    Exact algebraic simplification of :func:`_layer_sums` when ``weight = area * dp``
    with ``dp_k = dA_k * p_ref + dB_k * p_s`` (or ``dsigma_k * p_s`` on sigma):
    replaces an ``nlev``-level 3D SH analysis with a single 2D spectrum ``ps_hat``.
    """
    twice = jnp.where(grid.ms == 0, 1.0, 2.0)[:, None]
    a2 = grid.radius ** 2
    ps_inner = a2 * jnp.sum(
        twice * jnp.real(jnp.conj(ps_hat)[:, None] * x_hat), axis=0,
    )
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        dA_term = (
            sigma_coord.dA * sigma_coord.p_ref
            * (a2 * math.sqrt(4.0 * math.pi))
            * jnp.real(x_hat[0, :])
        )
        return dA_term + sigma_coord.dB * ps_inner
    return sigma_coord.dsigma * ps_inner


def _layer_sums(x_hat, weight, grid):
    """``sum_ij weight_ijk x_ijk`` per layer from the coefficients of ``x``:
    the transform is its own transpose up to the quadrature weights, so the
    sum over the sphere is an inner product of coefficients (one analysis
    of ``weight / area``, no synthesis of ``x``)."""
    w_hat = sh_analysis_3d(grid, weight / grid.grid_area[..., None])
    twice = jnp.where(grid.ms == 0, 1.0, 2.0)[:, None]
    return grid.radius ** 2 * jnp.sum(twice * jnp.real(jnp.conj(w_hat) * x_hat), axis=0)


# Vorticity of a solid-body rotation: 2 turn sin(lat), and sin(lat) is the coefficient
# sqrt(4 pi / 3) of the mode (1, 0).
_VOR_HAT_OF_TURN = 2.0 * math.sqrt(4.0 * math.pi / 3.0)


def _with_rotation(vor_hat, turn, grid, inertia=None):
    """``vor_hat`` plus a solid-body rotation at the rate ``turn`` [1/s] (per
    layer or one for all), :data:`_VOR_HAT_OF_TURN`.  With the ``inertia``
    of the layers their momentum outlives the storage (:func:`_add_to_levels`)."""
    axis = jnp.nonzero((grid.ls == 1) & (grid.ms == 0), size=1)[0][0]
    change = turn * _VOR_HAT_OF_TURN
    if inertia is not None:
        return _add_to_levels(vor_hat, axis, change, inertia)
    return vor_hat.at[axis].add(change.astype(vor_hat.dtype))


def global_dry_mass(grid, lnps_hat) -> jnp.ndarray:
    """Area integral ``∫ p_s dA`` [Pa m^2] from spectral ``lnps``.

    Accumulated in float64 regardless of the state dtype: this is a global
    reduction whose whole purpose is to resolve a slow secular drift, and an
    fp32 sum over ~10^4 cells loses exactly the digits being measured.
    """
    p_s_grid = jnp.exp(sh_synthesis(grid, lnps_hat))
    acc = conservation_accumulator(lnps_hat)
    return jnp.sum(p_s_grid.astype(acc) * grid.grid_area.astype(acc))


def anchor_lnps_to_mass(grid, state, target_mass):
    """Rescale the ``lnps`` mean so ``∫ p_s dA`` returns to ``target_mass``.

    With the ``(4π)``-normalised real-SH convention this module uses,
    ``sh_analysis(ones)[0] = sqrt(4π)``, so adding a constant ``Δ`` to ``lnps``
    in physical space is adding ``Δ·sqrt(4π)`` to ``lnps_hat[0]``. Solving
    ``Δ = log(target/current)`` makes the correction MULTIPLICATIVE in ``p_s``,
    which leaves every ``p_s`` gradient (and hence the pressure-gradient force)
    exactly unchanged — the log-space twin of the additive uniform ``fix_ps_mass``
    used on the cubed-sphere / lat-lon C-grid lanes.

    Differentiable and jit-safe: ``target_mass`` is a traced argument, never
    stored on an object.
    """
    acc = conservation_accumulator(state.lnps_hat.data)
    mass_now = global_dry_mass(grid, state.lnps_hat.data)
    log_scale = jnp.log(jnp.asarray(target_mass, dtype=acc) / mass_now)
    sqrt_4pi = jnp.sqrt(jnp.asarray(4.0 * jnp.pi, dtype=acc))
    lnps_hat_new = state.lnps_hat.data.at[0].add(
        (log_scale * sqrt_4pi).astype(state.lnps_hat.data.dtype),
    )
    return state._replace(lnps_hat=state.lnps_hat.replace(data=lnps_hat_new))


def spectral_dry_mass(grid, sigma_coord, state, *, water_names=None) -> jnp.ndarray:
    """``∫ dry p_s dA`` [Pa m^2] (fp64) of a spectral state: the coordinate's
    dry surface pressure (``conservation.dry_surface_pressure``) over the
    state's grid-space water tracers; ``∫ p_s dA`` when it carries none."""
    acc = conservation_accumulator(state.lnps_hat.data)
    p_s = jnp.exp(sh_synthesis(grid, state.lnps_hat.data)).astype(acc)
    _w = {} if water_names is None else {"water_names": water_names}
    dry = dry_surface_pressure(p_s, state.tracers, sigma_coord, **_w)
    return jnp.sum(dry * grid.grid_area.astype(acc))


def _with_lnps_dtype(state, dtype):
    """``state`` with ``lnps_hat`` in ``dtype``; the same object if it is."""
    if state.lnps_hat.data.dtype == dtype:
        return state
    return state._replace(lnps_hat=state.lnps_hat.replace(
        data=round_to(state.lnps_hat.data, dtype)))


def _work_view(state):
    """``state`` with ln p_s in the dtype of the other fields: a mixed run
    stores it in complex128 (see ``step``), its tendencies are fp32 work."""
    return _with_lnps_dtype(state, state.T_hat.data.dtype)


def lnps_with_mass(lnps_hat, mass, grid):
    """``lnps_hat`` with its n = 0 coefficient DIAGNOSED from the n > 0 modes
    and the quadrature mass ``mass = sum(grid_area exp(ln p_s))`` [Pa m^2]:
    ``c_0 = ln(mass / sum(grid_area exp(L'))) / Y_00``, ``L'`` the synthesis
    of the n > 0 modes and ``Y_00`` the transform's OWN synthesis of a unit
    l = 0 coefficient (1/sqrt(4 pi) analytically; dividing by the value the
    synthesis multiplies with).  The incoming n = 0 coefficient is not read;
    the n > 0 modes are returned unchanged.

    One refinement step follows, against the mass of the ACTUAL synthesis
    of the result: the first estimate's rounding (the ``ln`` of an O(1e5)
    ratio, and ``synthesis(L' + c_0 e_0) != L' + c_0 Y_00`` bitwise) is
    nearly the same every step on a slowly varying state, so without it the
    mass drifted SYSTEMATICALLY (-6e-16 per step, 2.7e-13 in 12 d of
    Held-Suarez).  The correction is ``ln`` of a ratio near 1 (precise),
    leaving the final rounding of the coefficient (~1e-15 of the mass, not
    sign-biased: 2e-14 in 12 d; fp32: up to 5e-7).  The global sums are fp64
    in an fp32 run too: in fp32 they lost 9e-6 of the mass in 20 steps."""
    shape = lnps_hat.at[0].set(0.0)
    y00 = grid.Pnm[0, 0].astype(jnp.float64)
    c = jnp.log(mass / quadrature_mass(shape, grid)) / y00
    first = shape.at[0].set(c.astype(lnps_hat.dtype))
    r = jnp.log(mass / quadrature_mass(first, grid)) / y00
    return first.at[0].add(r.astype(lnps_hat.dtype))


def quadrature_mass(lnps_hat, grid):
    """``sum(grid_area exp(ln p_s))`` [Pa m^2], in fp64 at any run precision."""
    return jnp.sum(grid.grid_area * jnp.exp(
        sh_synthesis(grid, lnps_hat.astype(jnp.complex128))))


def lnps_mass_rate(lnps_hat, dlnps_hat, grid):
    """Rate of :func:`quadrature_mass` [Pa m^2 / s], in fp64."""
    wide = jnp.complex128
    return jnp.sum(grid.grid_area
                   * jnp.exp(sh_synthesis(grid, lnps_hat.astype(wide)))
                   * sh_synthesis(grid, dlnps_hat.astype(wide)))


def _without_mass_source_and_grid(lnps_hat, dlnps_hat, grid, *, lnps_grid_64=None):
    """``(dlnps_hat_zero_mass, dlnps_grid_zero_mass)`` with one synthesis of ``lnps``."""
    wide = jnp.complex128
    if lnps_grid_64 is not None:
        p_s_64 = jnp.exp(lnps_grid_64)
        dlnps_64 = sh_synthesis(grid, dlnps_hat.astype(wide))
    else:
        both = sh_synthesis_3d(
            grid, jnp.stack([lnps_hat.astype(wide), dlnps_hat.astype(wide)], axis=-1),
        )
        p_s_64 = jnp.exp(both[..., 0])
        dlnps_64 = both[..., 1]
    w_ps = grid.grid_area * p_s_64
    c = jnp.sum(w_ps * dlnps_64) / jnp.sum(w_ps)
    out_hat = dlnps_hat.at[0].add(
        (-c * math.sqrt(4.0 * math.pi)).astype(dlnps_hat.dtype))
    # Derive the grid correction from the actual rounded zero-mode change stored
    # in ``out_hat`` and match ``sh_synthesis(grid, out_hat).dtype``.
    applied_delta0 = (
        out_hat[0].real.astype(jnp.float64)
        - dlnps_hat[0].real.astype(jnp.float64)
    )
    out_dtype = jnp.result_type(grid.Pnm.dtype, jnp.real(dlnps_hat).dtype)
    out_grid = (
        dlnps_64 + applied_delta0 * grid.Pnm[0, 0].astype(jnp.float64)
    ).astype(out_dtype)
    return out_hat, out_grid


def without_mass_source(lnps_hat, dlnps_hat, grid):
    """``dlnps_hat`` with the n = 0 rate at which ``lnps_hat`` keeps its
    :func:`quadrature_mass`. Continuity gives d(p_s)/dt with zero global mean,
    but the truncation to the resolved modes keeps the plain mean of
    d(ln p_s)/dt, not the p_s-weighted one that is the mass: a rough p_s
    gained 1e-8 of the air in 2000 s."""
    return _without_mass_source_and_grid(lnps_hat, dlnps_hat, grid)[0]


def with_mass(state, mass, grid):
    """``state`` with the global mean of ln p_s diagnosed from ``mass``
    (:func:`lnps_with_mass`); every other mode is unchanged."""
    return state._replace(lnps_hat=state.lnps_hat.replace(
        data=lnps_with_mass(state.lnps_hat.data, mass, grid)))


def anchor_lnps_to_dry_mass(grid, sigma_coord, state, target_dry_mass, *,
                            water_names=None):
    """Restore the global DRY mass to ``target_dry_mass`` (review 2026-10-10
    F13 remainder; the dry-mass convention of the other lanes) with one
    multiplicative ``p_s`` factor ``s`` (the same ``lnps_hat[0]`` shift as
    :func:`anchor_lnps_to_mass`, so every ``p_s`` gradient is kept).  The
    tracers are NOT re-weighted (a uniform q stays uniform); the dry mass
    is affine in ``s`` for sigma and hybrid layers (``p_top`` and every
    ``dp_k`` are affine in ``p_s``), so ``s = 1 + (target - D(1)) / (D(2) -
    D(1))`` is exact.  The tracer mass the factor moves, ``(s-1)`` times the
    layer masses, is pre-subtracted by the transport fixer in
    :func:`spectral_pe_tendencies` (dynamics conserves water, so the dry
    drift it removes is the dynamics' ``sum A dp_s/dt``).  No tracers:
    ``s = target / ∫ p_s dA``, identical to :func:`anchor_lnps_to_mass`.
    Differentiable and jit-safe (``target_dry_mass`` traced)."""
    acc = conservation_accumulator(state.lnps_hat.data)
    area = grid.grid_area.astype(acc)
    p_s = jnp.exp(sh_synthesis(grid, state.lnps_hat.data)).astype(acc)
    _w = {} if water_names is None else {"water_names": water_names}
    d1 = jnp.sum(dry_surface_pressure(p_s, state.tracers, sigma_coord, **_w) * area)
    d2 = jnp.sum(
        dry_surface_pressure(2.0 * p_s, state.tracers, sigma_coord, **_w) * area)
    scale = 1.0 + (jnp.asarray(target_dry_mass, dtype=acc) - d1) / (d2 - d1)
    sqrt_4pi = jnp.sqrt(jnp.asarray(4.0 * jnp.pi, dtype=acc))
    lnps_hat_new = state.lnps_hat.data.at[0].add(
        (jnp.log(scale) * sqrt_4pi).astype(state.lnps_hat.data.dtype))
    return state._replace(lnps_hat=state.lnps_hat.replace(data=lnps_hat_new))


# =============================================================================
# Model class
# =============================================================================

class SpectralPrimitiveEquationModel:
    """Spectral primitive equation model on the sphere.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid with precomputed SH transform matrices.
    sigma_coord : SigmaCoordinate
        Vertical sigma coordinate.
    config : SpectralPEConfig, optional
        Model configuration.
    """

    def __init__(
        self,
        grid: GaussianGrid,
        sigma_coord: SigmaCoordinate,
        config: SpectralPEConfig | None = None,
        *,
        allow_unsupported_backend: bool = False,
        legoesm_config=None,
    ):
        # Guard: spectral transforms require global data on a single rank.
        # Proper gather/scatter support is a large architectural change;
        # for now, raise a clear error so users know to switch dycores.
        _mpi_world = 1
        try:
            from mpi4py import MPI
            _mpi_world = MPI.COMM_WORLD.Get_size()
        except (ImportError, RuntimeError, OSError):
            # mpi4py installed but libmpi missing/incompatible → assume
            # single-rank. Distributed launches will surface real MPI
            # errors elsewhere.
            pass
        if _mpi_world > 1:
            raise RuntimeError(
                "Spectral PE dynamics do not yet support distributed (MPI) "
                "execution.  Spherical harmonic transforms require global "
                "data on every rank.  Use a single process or switch to a "
                "finite-volume dycore for MPI runs."
            )

        self.sigma_coord = sigma_coord
        cfg = config or SpectralPEConfig()

        # Force implicit hyperdiffusion for leapfrog integrators
        if cfg.time_integrator in ("leapfrog", "leapfrog_si") and not cfg.implicit_hyperdiff:
            import warnings
            warnings.warn(
                f"Explicit hyperdiffusion is unstable with {cfg.time_integrator} "
                f"time integration. Forcing implicit_hyperdiff=True.",
                stacklevel=2,
            )
            cfg = cfg._replace(implicit_hyperdiff=True)

        # Warn if dealiasing is off
        if cfg.dealiasing_fraction == 0.0:
            import warnings
            warnings.warn(
                "dealiasing_fraction=0.0 disables the spectral truncation "
                "mask entirely; use 1.0 (keep n <= N, the default) or 0.667 "
                "(Orszag 2/3 cut).",
                stacklevel=2,
            )

        self.config = cfg
        self._use_cpu_for_spectral = False
        self._cpu_device = None
        self._default_device = None
        self._si_data = None
        self._si_dt = None
        self._si_data_lf = None  # SI data for leapfrog (dt_eff = 2*dt)
        self._si_dt_lf = None
        self._sponge_factor = None
        self._sponge_factor_T = None  # iter-70: precomputed (n_sh, nlev) T factor
        self._sponge_dt = None
        # Leapfrog state management
        self._state_prev = None  # Previous time level for leapfrog
        # Previous-step prognostic physics tendency, applied LAGGED (n-1) in the
        # leapfrog body for stability (#405 stiff-physics fix); None until the
        # first stateful step.
        self._prev_phys_tend = None
        # ... and its surface precip (#2277), so the published precip is the
        # one of the tendency actually applied.
        self._prev_sfc_precip = None
        # Surface precip (precip, precip_frozen-or-None), each (n_lat, n_lon)
        # [kg/m^2/s, +down], of the physics the LAST step applied: the
        # stage-weighted rate on the explicit-RK path, the applied (lagged)
        # tendency's on leapfrog.  None when the physics publishes none or
        # the step path cannot integrate it (semi-implicit RK, CPU batch
        # loop).  Eager-only side channel, like the MPAS model's _sfc_diag.
        self._sfc_precip = None
        # Precompute implicit hyperdiffusion filter (unconditionally stable)
        self._hyperdiff_filter = None
        self._hyperdiff_filter_div = None  # iter-69: precomputed hf**2
        self._hyperdiff_filter_dt = None
        # Tracer filter (combined spectral + implicit hyperdiff) is
        # precomputed lazily because it depends on dt.  ``None`` means
        # neither knob is active and we skip the SH round-trip on
        # tracers entirely.
        self._tracer_filter = None
        self._tracer_filter_dt = None
        # Iter-3: anchored mass target.  Lazily filled by ``step()`` on
        # first call when ``fix_mass`` and ``anchor_mass_to_initial`` are
        # both set.  Stored in fp64 so per-step corrections aren't
        # contaminated by storage round-trips.
        self._target_mass = None

        if legoesm_config is not None:
            allow_unsupported_backend = bool(
                legoesm_config.get(
                    "atmosphere.spectral.allow_unsupported", False
                )
            )

        # --- Metal detection MUST happen before any float64 computation ---
        placement = place_spectral_grid(
            grid, allow_unsupported=allow_unsupported_backend
        )
        self.grid = placement.grid
        self._use_cpu_for_spectral = placement.use_cpu_for_spectral
        self._cpu_device = placement.cpu_device
        self._default_device = placement.default_device

        # Precompute spectral filter (time-independent) — uses self.grid
        # which is now on CPU when Metal is active.
        self._spectral_filter = None
        if self.config.spectral_filter_strength > 0:
            self._spectral_filter = compute_spectral_filter(
                self.grid.ls,
                self.grid.n_max,
                order=self.config.spectral_filter_order,
                cutoff_fraction=self.config.spectral_filter_strength,
            )

        # State-truncation mask for the Orszag 2/3 rule (same fix as the
        # spectral-SW twin, 2026-07-12): the TENDENCIES of vor/div/T/lnps
        # are masked inside ``spectral_pe_tendencies``, which holds masked
        # modes CONSTANT — it cannot remove upper-third power already in
        # the state (mountainous ICs, restarts, user states).  Truncating
        # the state post-step enforces the band-limit the 2/3 rule
        # assumes; exact no-op for band-limited states, and an all-ones
        # (bitwise identity) mask at the default dealiasing_fraction=1.0.
        if self.config.T_damping_pressure_surfaces and sigma_coord.n_levels < 3:
            raise ValueError(
                "T_damping_pressure_surfaces needs nlev >= 3 (three-level "
                f"vertical quadratic), got nlev={sigma_coord.n_levels}")
        self._dealias_state = None
        if self.config.dealiasing_fraction > 0.0:
            self._dealias_state = dealiasing_mask(
                self.grid, self.config.dealiasing_fraction,
            )

        if self.config.si_substeps < 1:
            raise ValueError(
                f"si_substeps must be >= 1, got {self.config.si_substeps!r}",
            )
        refuse_semi_implicit_hybrid(self.config, self.sigma_coord)

    def _ensure_si_data(self, dt: float):
        """Lazily precompute semi-implicit matrices and refresh when dt changes."""
        if not self.config.semi_implicit:
            return

        dt_si = float(dt) / float(self.config.si_substeps)
        if self._si_data is None or self._si_dt != dt_si:
            self._si_data = precompute_si_matrices(
                self.grid, self.sigma_coord,
                T_ref=self.config.si_T_ref,
                alpha=self.config.si_alpha,
                dt=dt_si,
            )
            self._si_dt = dt_si

    def _ensure_sponge_factor(self, dt: float):
        """Lazily precompute sponge damping factors and refresh when dt changes.

        Iter-70: precompute the per-mode T sponge factor as a single
        ``(n_sh, nlev)`` array (zonal m=0 modes preserved at 1.0,
        non-zonal modes get the sponge factor).  Avoids the per-step
        ``jnp.where(is_zonal, 1.0, sf)`` op in
        ``apply_sponge_filter``.
        """
        nu_top = self.config.sponge_del2_nu_top_m2s
        if self.config.sponge_tau <= 0 and nu_top <= 0:
            return
        if self._sponge_factor is not None and self._sponge_dt == dt:
            return

        nlev = self.sigma_coord.n_levels
        if self.config.sponge_tau > 0:
            _hybrid = isinstance(self.sigma_coord, HybridSigmaPressureCoordinate)
            if _hybrid:
                sigma_full = self.sigma_coord.A_full + self.sigma_coord.B_full
            else:
                sigma_full = self.sigma_coord.sigma_full
            self._sponge_factor = compute_sponge_factor(
                sigma_full, self.config.sponge_sigma, self.config.sponge_tau, dt,
            )
            self._sponge_factor_T = sponge_factor_for_T(
                self._sponge_factor, self.grid)
        else:
            self._sponge_factor = jnp.ones(nlev)
            self._sponge_factor_T = jnp.ones((self.grid.ls.shape[0], nlev))
        if nu_top > 0:
            if self.config.time_integrator in ("leapfrog", "leapfrog_si"):
                # the factor is built for one dt; a leapfrog update spans 2 dt
                raise ValueError(
                    "sponge_del2_nu_top_m2s is not supported with leapfrog "
                    f"integrators (got {self.config.time_integrator!r})")
            if nlev < len(_CAM_SE_NU_SCALE_TOP):
                raise ValueError(
                    f"sponge_del2_nu_top_m2s needs >= {len(_CAM_SE_NU_SCALE_TOP)} "
                    f"levels, got {nlev}")
            scale = jnp.zeros(nlev).at[:len(_CAM_SE_NU_SCALE_TOP)].set(
                jnp.asarray(_CAM_SE_NU_SCALE_TOP))
            nn1 = self.grid.ls * (self.grid.ls + 1)
            a2 = self.grid.radius ** 2
            rate = nu_top * scale[None, :] * dt
            # winds: vector Laplacian, eigenvalue n(n+1)-2 (n=0 vor/div are 0)
            eig_v = jnp.maximum(nn1 - 2, 0) / a2
            self._sponge_factor = (self._sponge_factor[None, :]
                                   * jnp.exp(-rate * eig_v[:, None]))
            self._sponge_factor_T = (self._sponge_factor_T
                                     * jnp.exp(-rate * (nn1 / a2)[:, None]))
        self._sponge_dt = dt

    def _ensure_hyperdiff_filter(self, dt: float):
        """Lazily precompute implicit hyperdiffusion filter and the
        ``hf**2`` divergence variant.
        """
        if not self.config.implicit_hyperdiff or self.config.hyperdiff_coeff <= 0:
            return
        if self._hyperdiff_filter is not None and self._hyperdiff_filter_dt == dt:
            return
        (self._hyperdiff_filter, self._hyperdiff_filter_vor,
         self._hyperdiff_filter_div) = implicit_hyperdiff_filters(
            self.grid, self.config, dt)
        self._hyperdiff_filter_dt = dt

    def _apply_implicit_hyperdiff(self, state):
        """Implicit (multiplicative) hyperdiffusion, with the optional
        pressure-surface term for T."""
        if self._hyperdiff_filter is None:
            return state
        out = apply_implicit_hyperdiff(state, (
            self._hyperdiff_filter, self._hyperdiff_filter_vor,
            self._hyperdiff_filter_div))
        return self._correct_T_damping(state, out, self._hyperdiff_filter)

    def _correct_T_damping(self, pre, post, factor):
        """Add the pressure-surface correction of a post-step multiplicative
        T damping ``factor(n)`` (``L = factor - 1``, see
        ``SpectralPEConfig.T_damping_pressure_surfaces``), evaluated on the
        pre-damping state and truncated to the kept band (the implicit
        hyperdiffusion runs after the state truncation; the products would
        otherwise repopulate the discarded modes).  Identity when the option
        is off."""
        if not self.config.T_damping_pressure_surfaces:
            return post
        return correct_T_damping_pressure_surfaces(
            self.grid, self.sigma_coord, pre, post, factor,
            self._dealias_state)

    def _apply_spectral_filter(self, state):
        """Post-step spectral filter on vor/div/T, with the optional
        pressure-surface term for T."""
        return self._correct_T_damping(
            state, apply_spectral_filter_to_state(state, self._spectral_filter),
            self._spectral_filter)

    def _ensure_tracer_filter(self, dt: float):
        """Lazily precompute the combined post-step filter applied to
        tracers in grid space.

        The filter is the product of:

        * the spectral exponential filter (de-aliasing) — same factor
          used by ``apply_spectral_filter_to_state`` for vor/div/T;
        * the implicit hyperdiffusion factor ``exp(-nu · eig · dt_eff)``
          — same eigenvalue used by ``_ensure_hyperdiff_filter``.

        Both are diagonal in spectral space, so we collapse them into a
        single ``(n_sh,)`` multiplier applied per SH mode via one SH
        round-trip per tracer per step (see
        :func:`apply_filter_to_tracers`).

        Effective time step matches the integrator: ``dt_eff = 2·dt``
        for leapfrog (which spans 2 model dt per step), ``dt_eff = dt``
        for SSP-RK and semi-implicit RK.

        Stored as ``self._tracer_filter`` (or ``None`` when neither knob
        is active — the apply pathway then short-circuits).
        """
        if self._tracer_filter is not None and self._tracer_filter_dt == dt:
            return
        components = []
        if self._spectral_filter is not None:
            components.append(self._spectral_filter)
        if self.config.hyperdiff_coeff > 0:
            nu = self.config.hyperdiff_coeff
            order = self.config.hyperdiff_order
            eig = (
                self.grid.ls * (self.grid.ls + 1) / self.grid.radius ** 2
            ) ** order
            integrator = self.config.time_integrator.lower()
            dt_eff = 2.0 * dt if 'leapfrog' in integrator else dt
            components.append(jnp.exp(-nu * eig * dt_eff))
        if not components:
            self._tracer_filter = None
            self._tracer_filter_dt = dt
            return
        combined = components[0]
        for c in components[1:]:
            combined = combined * c
        self._tracer_filter = combined
        self._tracer_filter_dt = dt

    def _apply_tracer_filter(self, state):
        """Apply the spectral tracer filter (if any) then the positivity stage.

        #1354/#1515: this lane previously had NO tracer positivity — spectral
        transport (Gibbs ringing at sharp moisture edges) leaves negative water
        that microphysics reads as nonsense.  The conserving BORROW (default)
        preserves each species' column integral and leaves the SPECTRAL T
        untouched, so it is fully frozen-MSE-neutral here for vapour AND
        condensate.  The energy-consistent hard-floor T correction is NOT wired
        on this lane because T lives in spectral space (``T_hat``); the borrow
        IS the energy-consistent path here, and the non-default hard floor stays
        a plain ``max(q,0)``.
        """
        if state.tracers is None:
            return state
        dp = self._tracer_layer_mass(state)
        if self._tracer_filter is not None:
            filtered = apply_filter_to_tracers(
                state.tracers, self._tracer_filter, self.grid)
            # F21: the SH filter keeps each level's AREA mean of q, not the
            # tracer MASS (p_s varies), so restore each tracer's global mass
            # to its pre-filter value with one multiplicative factor (a
            # global factor, not per level: sparse condensate levels make a
            # per-level ratio ill-conditioned).
            _acc = conservation_accumulator()
            _w = self.grid.grid_area.astype(_acc)[..., None]
            out = {}
            for name, f in filtered.items():
                q_new = f.data if hasattr(f, "replace") else f
                o = state.tracers[name]
                q_old = o.data if hasattr(o, "replace") else o
                m_new = _tracer_global_mass(q_new, dp, _w)
                live = m_new > jnp.finfo(_acc).tiny
                fac = jnp.where(live, jnp.maximum(
                    _tracer_global_mass(q_old, dp, _w)
                    / jnp.where(live, m_new, 1.0), 0.0), 1.0)
                q_new = q_new * fac.astype(q_new.dtype)
                out[name] = (f.replace(data=q_new) if hasattr(f, "replace")
                             else q_new)
            state = state._replace(tracers=out)
        return self._apply_tracer_positivity(state, dp)

    def _tracer_layer_mass(self, state):
        """Grid-space layer mass ``dp`` from lnps (one SH synthesis), with the
        positive-weight contract ``max(dp, 0)`` on hybrid levels.  On pure
        sigma the per-column p_s cancels in the borrow rescale, but real dp is
        correct on hybrid too."""
        return layer_mass(state, self.grid, self.sigma_coord)

    def _apply_tracer_positivity(self, state, dp=None):
        """Shared tracer positivity for the spectral lane (borrow / plain).
        With the Gaussian cell area the borrow keeps the global
        net-negative-column residual mass-weighted."""
        if state.tracers is None:
            return state
        if dp is None:
            dp = self._tracer_layer_mass(state)
        tracers_out, _ = apply_water_positivity(
            state.tracers, None, dp,
            width_rel=self.config.icon_2mom_lwf_bound_width_rel,
            conservative=self.config.conservative_tracer_clamp,
            energy_consistent=False,  # T is spectral here — borrow is the E-C path
            area=self.grid.grid_area)
        return state._replace(tracers=tracers_out)

    def _ensure_si_data_leapfrog(self, dt: float):
        """Precompute SI matrices for leapfrog (dt_eff = 2*dt)."""
        dt_eff = 2.0 * float(dt)
        if self._si_data_lf is None or self._si_dt_lf != dt_eff:
            self._si_data_lf = precompute_si_matrices(
                self.grid, self.sigma_coord,
                T_ref=self.config.si_T_ref,
                alpha=self.config.si_alpha,
                dt=dt_eff,
            )
            self._si_dt_lf = dt_eff

    def _do_step(self, state, dt, tendency_fn,
                 si_data=None, sponge_factor=None, target_mass=None,
                 sfc=False):
        """Core step: explicit RK3/RK54 or semi-implicit RK3, then sponge.

        ``si_data`` and ``sponge_factor`` are passed as **dynamic args**
        (not read off ``self``).  This is required because :func:`step`
        wraps this in a ``@jax.jit`` with ``static_argnums=(0, ...)`` —
        JAX caches on object identity for ``self``, which means a
        Python-level mutation of ``self._si_data`` after a dt change
        is invisible to the cache and the compiled function would
        keep using stale matrices (verified: ``maxdiff_after_dt_change_vs_fresh
        = 2.45e-05`` at dt=300 → 600).  Threading them as dynamic
        inputs lets XLA capture them as runtime tensors without
        recompilation.
        """
        result, sfc_rate, pre_totals = self._advance_dynamics(
            state, dt, tendency_fn, si_data, sfc=sfc, return_totals=True)
        result = self._post_step(result, target_mass, pre_totals=pre_totals)
        if sfc:
            return result, sfc_rate
        return result

    def _advance_dynamics(self, state, dt, tendency_fn, si_data=None,
                          sfc=False, *, return_totals: bool = False):
        """The integrator alone (explicit RK or semi-implicit RK3 substeps):
        the first half of :meth:`_do_step`."""
        if si_data is None:
            si_data = self._si_data

        # ``phis_hat`` is static (#2704): the SSP-RK stage combinations (and
        # the semi-implicit RK3's) move a zero-tendency leaf by ULPs, so every
        # stage sees, and the step returns, the input terrain bytes.
        phis_in = state.phis_hat

        # ``sfc`` (#2277): ``tendency_fn`` is the pair closure of
        # ``_make_sfc_tendency_fn``; returns ``(state, surface precip rate)``.
        # The explicit RK integrates the precip as a 2-D accumulator with the
        # state's own stage weights, so ``accumulator / dt`` is the step-mean
        # rate the column water actually lost.  The semi-implicit RK applies
        # its correction to a spectral state only: no precip there (None).
        def pair_fn(s):
            s = s._replace(phis_hat=phis_in)
            return tendency_fn((s, None)) if sfc else (tendency_fn(s), None)

        si = self.config.semi_implicit
        adv = advance_with_integrals(
            state, pair_fn, dt, self.grid, self.sigma_coord,
            self.config.time_integrator, si_data=si_data if si else None,
            si_substeps=int(self.config.si_substeps),
            forced=(getattr(tendency_fn, "forced", True)
                    or not self.config.frictional_heating),
            return_totals=return_totals)
        if return_totals:
            result, acc, totals = adv
        else:
            result, acc = adv
        sfc_rate = (jax.tree.map(lambda a: a / dt, acc)
                    if sfc and not si else None)
        res = result._replace(phis_hat=phis_in)
        return (res, sfc_rate, totals) if return_totals else (res, sfc_rate)

    def _post_step(self, result, target_mass=None, *, pre_totals=None):
        """Sponge, spectral filter, implicit hyperdiffusion, 2/3 state
        truncation, tracer filter + positivity, anchored mass fixer: the
        second half of :meth:`_do_step`, in that order."""
        return self._post_step_tracers_and_mass(
            self._post_step_dynamics(result, pre_totals=pre_totals), target_mass)

    def _post_step_dynamics(self, result, *, pre_totals=None):
        """Sponge, spectral filter, implicit hyperdiffusion: the dissipative
        operators on the spectral state.  What they take from each layer comes
        back (:func:`return_damping_loss`).  Then the 2/3 state truncation."""
        pre = result
        # Apply implicit sponge filter (unconditionally stable)
        if self._sponge_factor is not None:
            result = apply_sponge_filter(result, self._sponge_factor, self._sponge_factor_T)

        # Apply spectral filter (damps highest wavenumbers)
        if self._spectral_filter is not None:
            result = self._apply_spectral_filter(result)

        # Implicit hyperdiffusion for the non-leapfrog integrators.
        # ``implicit_hyperdiff=True`` disables the explicit tendency term,
        # so without this multiplicative filter the SSP/RK paths ran with
        # NO vor/div/T diffusion at all (tracers still got theirs via
        # ``_apply_tracer_filter``).  ``step()`` precomputes the filter
        # via ``_ensure_hyperdiff_filter(dt)`` before entering the JIT —
        # same read-from-self pattern as ``_spectral_filter`` /
        # ``_tracer_filter`` above.
        if self.config.implicit_hyperdiff:
            result = self._apply_implicit_hyperdiff(result)

        _has_damping = (
            self._sponge_factor is not None
            or self._spectral_filter is not None
            or self._hyperdiff_filter is not None
        )
        _do_trunc = (
            self._dealias_state is not None
            and self.config.dealiasing_fraction < 1.0
        )
        if _has_damping:
            if _do_trunc:
                # When damping preserves lnps_hat and returns KE loss as heat,
                # return_damping_loss keeps (mass, energy, spin) equal to
                # pre_totals, avoiding a redundant fp64 integrals() synthesis.
                if (pre_totals is not None
                        and self.config.frictional_heating
                        and (result.lnps_hat.data is pre.lnps_hat.data)):
                    result = return_damping_loss(
                        pre, result, self.grid, self.sigma_coord,
                        heating=True)
                    return with_integrals(
                        _mask_state(result, self._dealias_state),
                        pre_totals, self.grid, self.sigma_coord)
                result, _post_tots = return_damping_loss(
                    pre, result, self.grid, self.sigma_coord,
                    heating=self.config.frictional_heating,
                    return_integrals=True)
                return with_integrals(
                    _mask_state(result, self._dealias_state),
                    _post_tots, self.grid, self.sigma_coord)
            result = return_damping_loss(
                pre, result, self.grid, self.sigma_coord,
                heating=self.config.frictional_heating)
        elif _do_trunc and pre_totals is not None:
            return with_integrals(
                _mask_state(result, self._dealias_state),
                pre_totals, self.grid, self.sigma_coord)
        # 2/3-rule STATE truncation (masked tendencies alone freeze, not
        # remove, pre-existing upper-third modes — see __init__ note), last:
        # the returned heat is truncated too.
        return self._apply_state_truncation(result)

    def _post_step_tracers_and_mass(self, result, target_mass=None):
        """Tracer filter + positivity, then the anchored mass fixer."""
        result = self._apply_tracer_filter(result)

        # Iter-3: anchored-mass fixer.  ``target_mass`` is threaded in as
        # a TRACED argument (codex 2026-07-12): a closure-captured
        # ``self._target_mass`` is baked at trace time, so a later
        # ``set_target_mass()`` / ``reset_target_mass()`` + re-anchor was
        # silently ignored by the compiled step.  ``None`` (fixer off or
        # pre-snapshot) keeps the structure stable because ``step()``
        # snapshots BEFORE the first JIT call whenever anchoring is on.
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and target_mass is not None):
            result = self._apply_mass_fixer(result, target_mass)
        return result

    def _apply_state_truncation(self, state):
        """Truncate the prognostic state to the kept band
        ``n <= floor(dealiasing_fraction * n_max)`` (identity at 1.0).

        Multiplies vor/div/T (3D) and lnps (2D) by the 0/1 dealiasing
        mask — the SAME fields whose tendencies are masked in
        ``spectral_pe_tendencies``.  Mass, energy and angular momentum are
        kept (:func:`with_integrals`).  ``phis_hat`` is static forcing and is
        never truncated; grid-space tracers are handled by the tracer
        filter.  No-op without a mask below ``n_max``.
        """
        if self._dealias_state is None or self.config.dealiasing_fraction >= 1.0:
            return state
        return truncate_state(
            state, self._dealias_state, self.grid, self.sigma_coord)

    def _apply_mass_fixer(self, state, target_mass=None):
        """Rescale ``lnps_hat[0]`` so the global integral matches ``_target_mass``.

        With the spectral basis ``(4π)``-normalised on the unit sphere
        (``sh_analysis(ones)[0] = sqrt(4π)``), adding a constant ``Δ`` to
        ``lnps`` in physical space is equivalent to adding ``Δ·sqrt(4π)``
        to ``lnps_hat[0]``.  We solve ``Δ = log(target / current)`` so
        that ``exp(lnps + Δ) = (target/current) · exp(lnps)`` and the
        integral is restored multiplicatively (gradients of ``p_s`` are
        preserved exactly — same property as the cubed-sphere/lat-lon
        ``fix_ps_mass`` additive uniform correction, just expressed in
        log-space because ``lnps`` is the prognostic variable).
        """
        if target_mass is None:
            target_mass = self._target_mass
        # DRY mass (F13 remainder): the anchor no longer puts precipitated
        # water back as dry air.  Tracers are not re-weighted; the transport
        # fixer pre-subtracts the factor's share of their mass.
        return anchor_lnps_to_dry_mass(
            self.grid, self.sigma_coord, state, target_mass,
            water_names=("q_v",) + tuple(self.config.condensate_species))

    def _maybe_snapshot_target_mass(self, state) -> None:
        """First-call anchored-mass snapshot, shared by step()/integrate().

        Snapshotting during an outer jit/grad trace would store a Tracer
        on ``self`` (leaks; the next eager step raises
        UnexpectedTracerError) — refuse with a usable remedy instead
        (codex 2026-07-12 rounds 2-3: BOTH entry points need this guard).
        """
        if not (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and self._target_mass is None):
            return
        if isinstance(state.lnps_hat.data, jax.core.Tracer):
            raise ValueError(
                "anchor_mass_to_initial cannot take its first-mass "
                "snapshot inside a jit/grad trace (it would store a "
                "tracer on the model). Call set_target_mass(<concrete "
                "fp64 mass>) or take one eager step() first."
            )
        self._target_mass = self._compute_initial_mass(state)

    def _compute_initial_mass(self, state):
        """Global DRY mass ``∫ dry p_s dA`` in fp64 (``∫ p_s dA`` for a state
        without tracers): the anchor's target (F13 remainder)."""
        return spectral_dry_mass(self.grid, self.sigma_coord, state,
                                 water_names=("q_v",) + tuple(self.config.condensate_species))

    def compute_mass(self, state) -> jax.Array:
        """Public alias of ``_compute_initial_mass`` (iter-22).

        Provides the same name as the cube / lat-lon / MPAS PE
        ``compute_mass(state)`` helpers — single API across all four
        hydrostatic dycores.
        """
        return self._compute_initial_mass(state)

    def reset_target_mass(self) -> None:
        """Clear the anchored mass target (iter-18; see iter-4 SW twin)."""
        self._target_mass = None

    def set_target_mass(self, target_mass) -> None:
        """Explicitly set the anchored mass target (iter-19)."""
        self._target_mass = target_mass

    def step_hybrid_implicit(self, state, dt: float):
        """Experimental dry hybrid Rosenbrock step with three RHS evaluations.

        This explicit API is opt-in; step(), driver defaults and legacy SI
        are unchanged. A fixed-lid hybrid coordinate, fp64, mass anchoring
        and energy_fixer=True are required. Water/physics and additional
        post-step filters are not yet supported. The physical sponge is
        split symmetrically; mass, tracers, torque-aware axial momentum and
        energy are restored once at the endpoint, in that order. Explicit
        wind with implicit waves can amplify, so large steps rely on diffusion.
        Tracer range preparation is a finite spatial change, distinct from
        temporal order on smooth positive prepared states. Initialize eagerly
        at each fixed Python-float dt before using an outer jit/grad wrapper.
        """
        cfg, coord, grid = self.config, self.sigma_coord, self.grid
        def require(valid, message):
            if not valid:
                raise ValueError('step_hybrid_implicit ' + message)
        require(isinstance(coord, HybridSigmaPressureCoordinate), 'requires hybrid levels')
        require(cfg.fix_mass and cfg.anchor_mass_to_initial and cfg.energy_fixer, 'requires mass anchoring and energy_fixer=True')
        require(not (cfg.semi_implicit or cfg.implicit_hyperdiff or cfg.spectral_filter_strength > 0 or cfg.dealiasing_fraction != 1.),
                'supports explicit diffusion and the full spectral band only')
        tracers = state.tracers or {}
        require(not {'q_v', *CONDENSATE_TRACERS, *cfg.condensate_species}.intersection(tracers),
                'currently supports dry air and passive tracers only')
        real = (grid.Pnm, grid.weights, coord.A_half, coord.B_half,
                *(f.data if hasattr(f, 'replace') else f for f in tracers.values()))
        require(all(getattr(state, n).data.dtype == jnp.complex128 for n in ('vor_hat', 'div_hat', 'T_hat', 'lnps_hat', 'phis_hat'))
                and all(x.dtype in (jnp.float64, jnp.complex128) for x in jax.tree.leaves(state))
                and all(x.dtype == jnp.float64 for x in real), 'requires complex128 spectral fields and float64 tracers/grid (fp64 state)')
        cold = not hasattr(self, '_hybrid_gravity_operator')
        refresh = (cold or getattr(self, '_hybrid_inverse_dt', None) != float(dt)
                   or ((cfg.sponge_tau > 0. or cfg.sponge_del2_nu_top_m2s > 0.) and self._sponge_dt != float(dt)/2.))
        if isinstance(state.T_hat.data, jax.core.Tracer) and refresh:
            raise ValueError('initialize step_hybrid_implicit eagerly at this dt before jit/grad')
        require(not cold or float(coord.B_half[0]) == 0., 'requires a fixed pressure lid')
        self._maybe_snapshot_target_mass(state)
        if not hasattr(self, '_hybrid_gravity_operator'):
            reference_grid = create_gaussian_grid(1, radius=grid.radius, omega=0.)
            reference = isothermal_rest_state_spectral(reference_grid, coord,
                T_init=cfg.si_T_ref, p_s_init=coord.p_ref, perturbation_amplitude=0.)
            tendency = partial(spectral_pe_tendencies, grid=reference_grid, sigma_coord=coord,
                               config=cfg._replace(hyperdiff_coeff=0., implicit_hyperdiff=False))
            self._hybrid_gravity_operator = build_hybrid_gravity_operator(
                grid, reference_grid, reference, tendency)
        operator = self._hybrid_gravity_operator
        coefficient = ROSENBROCK3_GAMMA * dt
        # All dt-dependent arrays are passed dynamically to the compiled step.
        if getattr(self, '_hybrid_inverse_dt', None) != float(dt):
            self._hybrid_inverse = operator.inverse(coefficient)
            self._hybrid_inverse_dt = float(dt)
        inverse = self._hybrid_inverse
        self._ensure_sponge_factor(float(dt)/2.)
        return self._hybrid_step_jit(state, dt, operator, inverse,
                                     self._sponge_factor, self._sponge_factor_T, self._target_mass)

    def hybrid_implicit_tendency(self, state):
        """Physical stages, with resolved passive forcing and diffusion.

        Global invariant restoration is applied only after the full step.
        """
        raw = spectral_pe_tendencies(state, self.grid, self.sigma_coord, self.config)
        if state.tracers:
            tracers = {}
            for name, field in state.tracers.items():
                q = field.data if hasattr(field, 'replace') else field
                d = raw.tracers[name]
                dq = d.data if hasattr(d, 'replace') else d
                if self.config.hyperdiff_coeff > 0.:
                    nlev = q.shape[-1]
                    hats = sh_analysis_3d(self.grid, jnp.concatenate((q, dq), axis=-1))
                    dq_hat = hats[:, nlev:] + spectral_hyperdiffusion_3d(
                        self.grid, hats[:, :nlev], self.config.hyperdiff_coeff,
                        self.config.hyperdiff_order)
                else:
                    dq_hat = sh_analysis_3d(self.grid, dq)
                resolved = sh_synthesis_3d(self.grid, dq_hat)
                tracers[name] = d.replace(data=resolved) if hasattr(d, 'replace') else resolved
            raw = raw._replace(tracers=tracers)
        return raw

    def prepare_hybrid_tracers(self, state):
        """Project passive tracers into the SH range and restore their mass.

        This finite spatial preparation is part of the experimental API,
        separate from time integration. It leaves winds, T and pressure
        untouched. Projection can produce Gibbs undershoots; the step's
        endpoint uses the canonical conserving positivity stage. Formal
        temporal order applies on the prepared smooth positive manifold.
        """
        if not state.tracers:
            return state
        if any((f.data if hasattr(f, 'replace') else f).dtype != jnp.float64
               for f in state.tracers.values()):
            raise ValueError('hybrid tracer preparation requires fp64 concentrations')
        if {'q_v', *CONDENSATE_TRACERS, *self.config.condensate_species}.intersection(state.tracers):
            raise ValueError('hybrid tracer preparation supports dry passive tracers only')
        projected = state._replace(tracers=apply_filter_to_tracers(
            state.tracers, jnp.ones_like(self.grid.lap), self.grid))
        return self._hybrid_restore_passive_mass(state, projected)

    def _hybrid_restore_passive_mass(self, pre, post):
        """Restore each passive tracer's global mass at the actual pressures."""
        if pre.tracers:
            dp0, dp1 = self._tracer_layer_mass(pre), self._tracer_layer_mass(post)
            w = self.grid.grid_area[..., None]
            tracers = {}
            for name, old in pre.tracers.items():
                new = post.tracers[name]
                q0 = old.data if hasattr(old, 'replace') else old
                q1 = new.data if hasattr(new, 'replace') else new
                m0, m1 = _tracer_global_mass(q0, dp0, w), _tracer_global_mass(q1, dp1, w)
                valid = jnp.isfinite(m0) & (m0 >= 0.) & jnp.isfinite(m1) & (m1 > 0.)
                denominator = jnp.where(valid, m1, 1.)
                factor = jnp.where(valid, m0/denominator,
                                   jnp.where((m0 == 0.) & (m1 == 0.), 1., jnp.nan))
                q1 = q1*factor
                tracers[name] = new.replace(data=q1) if hasattr(new, 'replace') else q1
            post = post._replace(tracers=tracers)
        return post

    def _hybrid_aam_torque(self, state):
        """Axial AAM [kg m2/s] and eastward mountain torque [N m]."""
        grid, coord = self.grid, self.sigma_coord
        u_cos, _ = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
        u = u_cos / grid.cos_lat[:, None, None]
        ps = jnp.exp(sh_synthesis(grid, state.lnps_hat.data))
        dp = coord.layer_thickness_dp(ps)
        aam = jnp.sum(aam_column_from_layer_mass(u, dp, grid.grid_lat,
            grid.grid_area, grid.radius, g=self.config.g, omega=grid.omega))
        # Eastward torque on air: -integral(ps * d(phis)/dlon) / g.
        slope = sh_synthesis(grid, 1j*grid.ms*state.phis_hat.data)
        torque = -jnp.sum(ps*slope*grid.grid_area)/self.config.g
        return aam, torque

    def _hybrid_restore_aam(self, pre, post, dt):
        """FV3 consv_am: one barotropic solid rotation, including mountain torque.

        Same restoration as neural_conservation.conserve_native_totals;
        unit-rotation winds come from the model's own spectral synthesis.
        Diffusion/sponge are internal stresses; their net AAM loss returns here.
        """
        grid = self.grid
        a0, t0 = self._hybrid_aam_torque(pre)
        a1, t1 = self._hybrid_aam_torque(post)
        mode = ((grid.ls == 1)&(grid.ms == 0)).astype(post.vor_hat.data.dtype)[:, None]
        unit_u, _ = uv_from_vordiv_3d(grid, mode, jnp.zeros_like(mode))
        unit_u = unit_u/grid.cos_lat[:, None, None]
        ps = jnp.exp(sh_synthesis(grid, post.lnps_hat.data))
        dp = self.sigma_coord.layer_thickness_dp(ps)
        response = jnp.sum(aam_column_from_layer_mass(unit_u, dp, grid.grid_lat,
            grid.grid_area, grid.radius, g=self.config.g, omega=0.))
        increment = (a0 + dt*(t0+t1)/2. - a1)/response
        return post._replace(vor_hat=post.vor_hat.replace(data=post.vor_hat.data+mode*increment))

    def _hybrid_project(self, pre, post, target_mass=None, *, dt):
        """Restore mass, passive mass, torque-aware AAM, then energy."""
        post = post._replace(phis_hat=pre.phis_hat)
        post = self._apply_mass_fixer(post, self.compute_mass(pre) if target_mass is None else target_mass)
        post = self._hybrid_restore_passive_mass(pre, post)
        post = self._hybrid_restore_aam(pre, post, dt)
        return self._apply_energy_fixer(pre, post)

    @partial(jax.jit, static_argnums=(0,))
    def _hybrid_step_jit(self, state, dt, operator, inverse, sponge, sponge_T, target_mass):
        def half_sponge(s):
            return s if sponge is None else apply_sponge_filter(s, sponge, sponge_T)
        start = half_sponge(self.prepare_hybrid_tracers(state))
        result = rosenbrock3_step(start, self.hybrid_implicit_tendency, dt, operator.apply,
                                 lambda v: operator.solve(v, ROSENBROCK3_GAMMA*dt, inverse))
        result = self._apply_tracer_positivity(half_sponge(result))
        return self._hybrid_project(state, result, target_mass, dt=dt)

    def step(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        physics_fn=None,
        forcing_data=None,
        phys_state=None,
    ) -> SpectralHydrostaticState:
        """Advance one time step, optionally with physics forcing.

        Dispatches to leapfrog+SI or SSP-RK3 based on config.time_integrator.

        Parameters
        ----------
        forcing_data : pytree of jax.Array, optional
            Dynamic forcing data passed as a TRACED argument to
            ``physics_fn(state, grid, sigma_coord, forcing_data)``.
            When provided, the JIT cache is keyed by physics_fn
            identity (static) but the forcing data is treated as a
            dynamic argument — JAX retraces only if the pytree
            *structure* (not values) changes.  This avoids the
            stale-day pathology of closure-captured Python state
            (audit iter-74).  When None, falls back to the legacy
            3-arg ``physics_fn(state, grid, sigma_coord)`` API for
            backward compatibility.

        In a ``mixed`` run the returned ``lnps_hat`` is complex128 whatever
        came in; a ``lax.scan`` over this step must start from that.
        """
        if resolve_dtype(None, "storage") != resolve_dtype(None, "accumulate"):
            # mixed: the air mass is exact only with ln p_s in fp64, as p_s on
            # the other grids (#1675)
            state = _with_lnps_dtype(state, jnp.complex128)
        # Prognostic (stateful) physics is threadable on the spectral PE ONLY on
        # the LEAPFROG path, which evaluates physics ONCE per step (#405).  The
        # default ssp_rk3 evaluates physics per RK SUB-STAGE, where a per-step
        # carry (TKE / stochastic convection / PRNG) is ill-defined, so a
        # stateful physics_fn there still refuses; a stateful physics_fn WITHOUT
        # a threaded carry always refuses (it would silently reseed each step).
        # Passing the carry as the second arg on the leapfrog path tells the
        # guard the carry IS threaded (so it does not refuse there).
        integrator = self.config.time_integrator.lower()
        _is_leapfrog = integrator in ("leapfrog", "leapfrog_si")
        refuse_unthreaded_stateful_physics(
            physics_fn, phys_state if _is_leapfrog else None,
            where="Spectral PE step()")
        # Iter-3: anchor mass on first call (outside JIT; the fp64 scalar
        # is then THREADED into the jitted step as a traced arg so a
        # later reset/set_target_mass is honored — codex 2026-07-12).
        self._maybe_snapshot_target_mass(state)
        # The advanced prognostic carry is published on the model (read by the
        # driver's _run_spectral loop, mirroring the MPAS self._phys_state).
        # Passthrough default; the stateful leapfrog branch overwrites it.
        self._phys_state = phys_state
        self._sfc_precip = None

        # fp64 physics tendencies promote an fp32 state inside the step
        if _is_leapfrog:
            return match_leaf_dtypes(self._leapfrog_step(
                state, dt, physics_fn, forcing_data, phys_state), state)

        self._ensure_si_data(dt)
        self._ensure_sponge_factor(dt)
        self._ensure_hyperdiff_filter(dt)
        self._ensure_tracer_filter(dt)
        if forcing_data is not None:
            result = self._step_with_forcing_jit(
                state, dt, physics_fn, forcing_data, self._target_mass,
            )
        else:
            result = self._step_jit(state, dt, physics_fn, self._target_mass)
        if _emits_sfc_precip(physics_fn):
            result, sfc = result
            self._publish_sfc_precip(sfc)
        return match_leaf_dtypes(result, state)

    def _publish_sfc_precip(self, sfc):
        """Stash the step's surface precip on ``self._sfc_precip`` -- eager
        calls only (a stashed tracer leaks into the next trace, gh-417)."""
        if sfc is not None and not any(
                isinstance(leaf, jax.core.Tracer)
                for leaf in jax.tree_util.tree_leaves(sfc)):
            self._sfc_precip = sfc

    def _call_physics(self, physics_fn, s, forcing_data=_NO_FORCING):
        """``(physics tendency, surface precip or None)`` of ``physics_fn`` at
        ``s``; the precip comes from a physics fn that publishes it
        (``_emits_sfc_precip``, #2277), else None."""
        s = _work_view(s)
        _emits = _emits_sfc_precip(physics_fn)
        _kw = {"return_sfc_precip": True} if _emits else {}
        if forcing_data is _NO_FORCING:
            r = physics_fn(s, self.grid, self.sigma_coord, **_kw)
        else:
            r = physics_fn(s, self.grid, self.sigma_coord, forcing_data, **_kw)
        if _emits:
            return r[0], r[-1]
        return (r[0] if type(r) is tuple else r), None

    def prepare_column_split(self, state, dt) -> None:
        """Eager set-up of :meth:`column_split_impl` (the spectral column
        lane, composable physics P4): the D5 refusal, the first-step mass
        anchor and the dt-dependent filters, which the traced body reads off
        ``self`` -- so a caller jitting the body keys its cache on ``dt``."""
        integrator = self.config.time_integrator.lower()
        if integrator in ("leapfrog", "leapfrog_si") or self.config.semi_implicit:
            raise ValueError(
                "Spectral PE column split: refused on time_integrator="
                f"{self.config.time_integrator!r} / semi_implicit="
                f"{self.config.semi_implicit}; the spectral column lane runs "
                "the explicit self-starting ssp_rk54 only (D5)")
        if self._use_cpu_for_spectral:
            raise NotImplementedError(
                "Spectral PE column split is not wired for the Metal "
                "CPU-offload placement")
        self._maybe_snapshot_target_mass(state)
        self._ensure_si_data(dt)
        self._ensure_sponge_factor(dt)
        self._ensure_hyperdiff_filter(dt)
        self._ensure_tracer_filter(dt)

    def column_split_impl(self, state, dt, physics_fn, forcing_data,
                          phys_state, target_mass=None, *, include_host_omega=False):
        """The column lane's operator-split step, un-jitted (the column
        adapter owns the jit, after :meth:`prepare_column_split`): a
        dynamics-only step, the sponge / filter / truncation /
        hyperdiffusion chain, the energy fixer, ONE evaluation of
        ``physics_fn(grid HydrostaticState, grid, sigma_coord, phys_state,
        forcing) -> (HydrostaticTendencies, phys_state_out)`` (``None``:
        dynamics only) on the post-dynamics grid view, the tendencies applied as grid increments
        (:func:`apply_grid_physics_increments`), then the tracer filter /
        positivity and the anchored dry-mass fixer -- the lat-lon C-grid
        step's order.  Returns ``(state, phys_state_out, tend, diag)``."""
        res, _ = self._advance_dynamics(state, dt, self._make_tendency_fn(None))
        # the dissipative chain (sponge / filter / truncation / hyperdiffusion)
        # is DYNAMICS: inside the energy fixer's window and before the
        # physics, as the lat-lon C-grid step's diffusion is
        res = self._post_step_dynamics(res)
        if self.config.energy_fixer:
            res = self._apply_energy_fixer(state, res)
        if physics_fn is None:
            # dynamics only: no physics call, no increments (the configured
            # energy fixer above still runs)
            tend, pout = None, phys_state
            zero = jnp.zeros((), dtype=conservation_accumulator())
            diag = {"dry_mass_trunc_rel_max": zero,
                    "dry_mass_trunc_rel_mean": zero}
        else:
            hs = grid_view_state(res, self.grid, self.sigma_coord)
            if include_host_omega:
                fields = spectral_pe_to_grid(res, self.grid, self.sigma_coord)
                omega = spectral_host_omega(res, self.grid, self.sigma_coord, fields)
                forcing_data = {**(forcing_data or {}), HOST_OMEGA_FORCING_KEY: omega}
            pr = physics_fn(hs, self.grid, self.sigma_coord, phys_state,
                            forcing_data)
            tend, pout = (pr[0], pr[1]) if type(pr) is tuple else (pr, phys_state)
            res, diag = apply_grid_physics_increments(
                res, tend, dt, self.grid, self.sigma_coord,
                dealias_mask=self._dealias_state,
                water_names=("q_v",) + tuple(self.config.condensate_species))
        # the lat-lon lane's safety rails after its physics increment:
        # tracer filter + positivity, then the anchored dry-mass fixer
        res = self._post_step_tracers_and_mass(res, target_mass)
        T_g = sh_synthesis_3d(self.grid, res.T_hat.data)
        diag = dict(diag, min_T=jnp.min(T_g),
                    T_floor_hits=jnp.sum(T_g < self.config.T_min))
        return res, pout, tend, diag

    def _apply_energy_fixer(self, pre, post):
        """CAM ``check_energy_fix`` on the spectral state (F15): the global
        total energy (:func:`~legoesm.core.conservation.dycore_column_energy`
        on the synthesised grid view, KE from the geographic winds) the
        dynamics window *pre* -> *post* lost comes back as ONE uniform
        heating [K], added to the ``n = 0`` mode of ``T_hat`` (a constant in
        physical space is ``dT * sqrt(4 pi)`` on that coefficient, the lnps
        anchor's normalisation: ``P_0^0 = 1/sqrt(4 pi)``).  The integrals are
        :func:`~legoesm.core.conservation.gridded_energy_fixer_dT` over the
        quadrature areas; single process (D6)."""
        def _fields(st):
            f = spectral_pe_to_grid(st, self.grid, self.sigma_coord)
            return f["T"], f["u"], f["v"], f["p_s"], f["phis"]
        dT = gridded_energy_fixer_dT(_fields(pre), _fields(post), self.grid,
                                     self.sigma_coord, area=self.grid.grid_area)
        sqrt_4pi = jnp.sqrt(jnp.asarray(4.0 * jnp.pi, dtype=dT.dtype))
        T_hat = post.T_hat.data.at[0].add(
            (dT * sqrt_4pi).astype(post.T_hat.data.dtype))
        return post._replace(T_hat=post.T_hat.replace(data=T_hat))

    def _leapfrog_step(self, state, dt, physics_fn=None, forcing_data=None,
                       phys_state=None):
        """Leapfrog + SI step with Robert-Asselin filter + implicit diffusion.

        First call: forward Euler + SI (startup).
        Subsequent calls: leapfrog + SI + RA filter + implicit hyperdiffusion.

        ``forcing_data`` is threaded through to physics_fn as a TRACED
        pytree argument when provided (iter-95 extension to the iter-92
        forcing_data API).

        ``phys_state`` (#405): when ``physics_fn`` is PROGNOSTIC
        (``_requires_phys_state``) and a carry is threaded, the physics is
        evaluated ONCE at state_n outside the jitted step so its advanced carry
        can be captured (a jitted step cannot return a host-side carry); the
        resulting FIXED spectral physics tendency enters the single-eval SI
        integrator via the ``physics_tendency`` hook — numerically identical to
        the inside-jit stateless path.  Stateless physics keeps the inside-jit
        path unchanged (byte-identical).
        """
        self._ensure_sponge_factor(dt)
        self._ensure_hyperdiff_filter(dt)
        self._ensure_tracer_filter(dt)

        # Prognostic-physics single eval at state_n (the leapfrog/euler tendency
        # evaluation point); capture the advanced carry, feed the FIXED tendency
        # to the SI step.  Stateless -> _phys_tend stays None -> existing path.
        # Wrapper-aware (matches the refusal gate's check) — a partial/wrapped
        # stateful physics_fn must take the threaded path, not silently fall
        # back to the unthreaded inside-jit path (codex).
        _stateful = (physics_requires_phys_state(physics_fn)
                     and phys_state is not None)
        _phys_tend = None
        if _stateful:
            # Physics is evaluated at state_n every step so the prognostic carry
            # (TKE / convection state / PRNG) advances once per step, consistent
            # with the current state.  BUT in the leapfrog BODY the tendency
            # APPLIED to the centered dynamics is the PREVIOUS step's — evaluated
            # at n-1 — the same lagged-physics stabiliser as the diagnostic path
            # (_make_leapfrog_tendency_fn): a stiff prognostic tendency at the
            # centered n level excites leapfrog's computational mode (clubb_lite /
            # bechtold NaN'd otherwise).  The Euler STARTUP applies the current
            # (n) tendency — a forward step with no computational mode.
            # Process-coupled lane: the dynamics-only tendency at step start
            # (grid space) is what physics' dynamics-tendency consumers read.
            if (state.tracers is not None and "q_v" in state.tracers):
                _dT, _dq = self._dyn_tendency_grid_jit(state)
                phys_state = phys_state._replace(
                    dyn_tendency_T=_dT, dyn_tendency_qv=_dq)
            _emits = _emits_sfc_precip(physics_fn)
            _r = physics_fn(
                _work_view(state), self.grid, self.sigma_coord,
                phys_state=phys_state, forcing=forcing_data,
                **({"return_sfc_precip": True} if _emits else {}))
            _phys_tend_now, _phys_state_out = _r[0], _r[1]
            _sfc_now = _r[-1] if _emits else None
            self._phys_state = _phys_state_out
            if self._state_prev is None or self._prev_phys_tend is None:
                _phys_tend = _phys_tend_now          # Euler startup: forward (n)
                _sfc = _sfc_now
            else:
                _phys_tend = self._prev_phys_tend    # leapfrog body: lagged (n-1)
                _sfc = self._prev_sfc_precip
            self._prev_phys_tend = _phys_tend_now    # store for next step's lag
            self._prev_sfc_precip = _sfc_now
            self._publish_sfc_precip(_sfc)

        if self._state_prev is None:
            # --- First step: forward Euler + SI (fully JITted) ---
            self._ensure_si_data(dt)  # SI matrices for dt
            # Also precompute leapfrog SI for next step (avoids stale jit)
            self._ensure_si_data_leapfrog(dt)
            if _stateful:
                result, state_prev = self._euler_si_phys_jit(
                    state, dt, _phys_tend, self._target_mass,
                )
            elif forcing_data is not None:
                out = self._euler_si_with_forcing_jit(
                    state, dt, physics_fn, forcing_data, self._target_mass,
                )
                if _emits_sfc_precip(physics_fn):
                    result, state_prev, _sfc = out
                    self._publish_sfc_precip(_sfc)
                else:
                    result, state_prev = out
            else:
                out = self._euler_si_jit(state, dt, physics_fn, self._target_mass)
                if _emits_sfc_precip(physics_fn):
                    result, state_prev, _sfc = out
                    self._publish_sfc_precip(_sfc)
                else:
                    result, state_prev = out
            self._state_prev = match_leaf_dtypes(state_prev, state)
            return result
        else:
            # --- Leapfrog + SI (fully JITted, including post-step & RAW) ---
            self._ensure_si_data_leapfrog(dt)
            if _stateful:
                state_np1_filtered, state_n_filtered = self._leapfrog_si_phys_jit(
                    state, self._state_prev, dt, _phys_tend, self._target_mass,
                )
            elif forcing_data is not None:
                out = self._leapfrog_si_with_forcing_jit(
                    state, self._state_prev, dt, physics_fn, forcing_data,
                    self._target_mass,
                )
                if _emits_sfc_precip(physics_fn):
                    state_np1_filtered, state_n_filtered, _sfc = out
                    self._publish_sfc_precip(_sfc)
                else:
                    state_np1_filtered, state_n_filtered = out
            else:
                out = self._leapfrog_si_jit(
                    state, self._state_prev, dt, physics_fn, self._target_mass,
                )
                if _emits_sfc_precip(physics_fn):
                    state_np1_filtered, state_n_filtered, _sfc = out
                    self._publish_sfc_precip(_sfc)
                else:
                    state_np1_filtered, state_n_filtered = out
            # the older level too: the lagged physics is evaluated at it
            self._state_prev = match_leaf_dtypes(state_n_filtered, state)
            return state_np1_filtered

    def step_with_physics(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        physics_fn=None,
    ) -> SpectralHydrostaticState:
        """Backward-compatible wrapper for step() with physics."""
        return self.step(state, dt, physics_fn=physics_fn)

    def _make_tendency_fn(self, physics_fn, forcing_data=_NO_FORCING):
        """Build the SI/leapfrog tendency closure (one per step at trace time).

        Calls ``physics_fn`` with ``(s, grid, sigma_coord)`` — or the 4-arg
        ``(..., forcing_data)`` signature when ``forcing_data`` is supplied —
        then :func:`spectral_pe_tendencies`.  The ``_NO_FORCING`` sentinel
        (not ``None``) distinguishes "no forcing arg" from a forcing value of
        ``None``, so the 3-arg and 4-arg step methods keep their exact prior
        physics_fn call.  Replaces the byte-identical closure inlined in all
        seven step methods.
        """
        def tendency_fn(s):
            phys = None
            if physics_fn is not None:
                s = _work_view(s)
                if forcing_data is _NO_FORCING:
                    _phys_result = physics_fn(s, self.grid, self.sigma_coord)
                else:
                    _phys_result = physics_fn(
                        s, self.grid, self.sigma_coord, forcing_data,
                    )
                phys = _phys_result[0] if type(_phys_result) is tuple else _phys_result
            return spectral_pe_tendencies(
                s, self.grid, self.sigma_coord, self.config, phys,
            )
        tendency_fn.forced = physics_fn is not None
        return tendency_fn

    def _make_sfc_tendency_fn(self, physics_fn, forcing_data=_NO_FORCING):
        """Tendency closure on the pair ``(state, precip accumulator)`` for a
        physics fn that publishes surface precip (#2277): returns
        ``(state tendency, surface precip)``, so an explicit RK integrator
        integrates the precip with the SAME stage weights as the state (the
        accumulator is never read)."""
        def tendency_fn(pair):
            s = pair[0]
            phys, sfc = self._call_physics(physics_fn, s, forcing_data)
            return (spectral_pe_tendencies(
                s, self.grid, self.sigma_coord, self.config, phys), sfc)
        return tendency_fn

    def _make_fixed_physics_tendency_fn(self, physics_fn, state,
                                        forcing_data=_NO_FORCING):
        """``(tendency closure, surface precip)`` with the physics evaluated
        ONCE at ``state`` -- for a step that evaluates its tendency once at
        ``state`` (Euler + SI), numerically the same as evaluating it inside
        the closure, and the precip is the applied physics' (#2277)."""
        phys, sfc = self._call_physics(physics_fn, state, forcing_data)

        def tendency_fn(s):
            return spectral_pe_tendencies(
                s, self.grid, self.sigma_coord, self.config, phys)
        tendency_fn.forced = physics_fn is not None
        return tendency_fn, sfc

    def _make_leapfrog_tendency_fn(self, physics_fn, state_lag,
                                   forcing_data=_NO_FORCING):
        """Leapfrog tendency with the PHYSICS evaluated ONCE at ``state_lag``
        (the n-1 level) while the DYNAMICS use the passed tendency-eval state (n).

        Leapfrog centers the tendency at X^n and advances X^{n-1} -> X^{n+1}
        over 2*dt.  Stiff / dissipative physics (convective adjustment,
        boundary-layer + vertical diffusion) at the CENTERED n level excites
        leapfrog's computational mode: for dX/dt = -X/tau the centered scheme
        X^{n+1} = X^{n-1} - 2*dt*X^n/tau has a computational root
        |lambda| = 1 + O(dt/tau) > 1 (unconditionally unstable).  Evaluating the
        physics at X^{n-1} instead gives X^{n+1} = X^{n-1}(1 - 2*dt/tau) +
        dynamics, stable for 2*dt/tau < 2 — the standard leapfrog "lagged
        (uncentered) physics" treatment.  The one-step (dt) physics lag is O(dt)
        and negligible for the slow parameterisations.  Empirically: gray
        radiation was stable centered (smooth heating), but sbm convection AND
        louis turbulence each NaN'd the spectral T_hat within a day — both are
        the stiff vertical processes this lag stabilises.  The Euler STARTUP
        step keeps physics at n (a forward step, which has no computational
        mode), so only the leapfrog body lags.
        """
        phys = sfc = None
        if physics_fn is not None:
            phys, sfc = self._call_physics(physics_fn, state_lag, forcing_data)

        def tendency_fn(s):
            return spectral_pe_tendencies(
                s, self.grid, self.sigma_coord, self.config, phys,
            )
        tendency_fn.forced = physics_fn is not None
        # ``sfc``: the lagged physics' surface precip (#2277), or None.
        return tendency_fn, sfc

    def _with_integrals_step(self, step_fn, tendency_fn, start, dt_eff, *,
                             return_start_integrals: bool = False):
        """``step_fn(tendency_fn)``, which evaluates the tendency once and
        advances ``start`` over ``dt_eff``, with the global integrals advanced
        by the same tendency (:func:`integral_rates`)."""
        rate = []
        forced = (getattr(tendency_fn, "forced", True)
                  or not self.config.frictional_heating)

        def recorded(s):
            tend = tendency_fn(s)
            if forced:
                rate.append(integral_rates(s, tend, self.grid, self.sigma_coord))
            else:
                im_phis = (
                    (1j * self.grid.ms).astype(
                        jnp.result_type(s.phis_hat.data.dtype, jnp.complex64),
                    )
                    * s.phis_hat.data
                )
                pair = sh_synthesis_3d(
                    self.grid, jnp.stack([s.lnps_hat.data, im_phis], axis=-1),
                )
                p_s = jnp.exp(pair[..., 0])
                rate.append((
                    jnp.zeros(()),
                    jnp.zeros(()),
                    mountain_torque(
                        s.phis_hat.data, p_s, self.grid, dphis_dlon=pair[..., 1],
                    ),
                ))
            return tend
        out = step_fn(recorded)
        (rates,) = rate
        start_tots = integrals(start, self.grid, self.sigma_coord)
        res = with_integrals(
            out,
            tuple(a + dt_eff * r for a, r in zip(start_tots, rates)),
            self.grid, self.sigma_coord,
        )
        return (res, start_tots) if return_start_integrals else res

    def _euler_si(self, state, tendency_fn, dt, target_mass=None):
        result = self._with_integrals_step(
            lambda f: euler_si_step(state, f, dt, self._si_data, self.grid),
            tendency_fn, state, dt)
        result = self._post_step_dynamics(result)
        result = self._apply_tracer_filter(result)
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and target_mass is not None):
            result = self._apply_mass_fixer(result, target_mass)
        state_prev = self._apply_state_truncation(state)
        return result, state_prev

    def _leapfrog_si(self, state_n, state_nm1, tendency_fn, dt, target_mass=None):
        state_np1, tots_nm1 = self._with_integrals_step(
            lambda f: leapfrog_si_step(
                state_n, state_nm1, f, dt, self._si_data_lf, self.grid),
            tendency_fn, state_nm1, 2.0 * dt,
            return_start_integrals=True)
        state_np1 = self._post_step_dynamics(state_np1)
        state_np1 = self._apply_tracer_filter(state_np1)
        gamma = self.config.robert_asselin_coeff
        alpha = self.config.robert_asselin_alpha
        if gamma > 0:
            levels = (state_nm1, state_n, state_np1)
            tots_n, tots_np1 = (
                s[:3] for s in _sums_batch(
                    (state_n, state_np1), self.grid, self.sigma_coord,
                )
            )
            ra_states = robert_asselin_filter(*levels, gamma, alpha=alpha)
            ra_tots = robert_asselin_filter(
                tots_nm1, tots_n, tots_np1, gamma, alpha=alpha,
            )
            _do_trunc = (
                self._dealias_state is not None
                and self.config.dealiasing_fraction < 1.0
            )
            if _do_trunc and int(self.config.dealiasing_fraction * self.grid.n_max) >= 1:
                # Masking before with_integrals is identical to
                # truncate_state(with_integrals(st, m)) whenever n=0,1 are kept,
                # eliminating 4 redundant _sums syntheses per leapfrog step.
                ra_states = tuple(
                    _mask_state(st, self._dealias_state) for st in ra_states
                )
                state_n_filtered, state_np1_filtered = with_integrals_batch(
                    ra_states, ra_tots, self.grid, self.sigma_coord,
                )
            else:
                state_n_filtered, state_np1_filtered = with_integrals_batch(
                    ra_states, ra_tots, self.grid, self.sigma_coord,
                )
                state_n_filtered = self._apply_state_truncation(state_n_filtered)
                state_np1_filtered = self._apply_state_truncation(state_np1_filtered)
        else:
            state_n_filtered = self._apply_state_truncation(state_n)
            state_np1_filtered = state_np1
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and target_mass is not None):
            state_np1_filtered = self._apply_mass_fixer(state_np1_filtered, target_mass)
        return state_np1_filtered, state_n_filtered

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def _euler_si_jit(self, state, dt, physics_fn=None, target_mass=None):
        """JIT-compiled Euler + SI step (leapfrog startup), optionally with physics.

        ``dt`` is STATIC (codex 2026-07-12): the body closure-captures the
        dt-dependent ``self._si_data`` — with a traced ``dt`` a dt change
        does not retrace, so the compiled step kept using the STALE SI
        matrices from the first dt.  A static ``dt`` keys the JIT cache on
        the value, so ``_ensure_si_data(dt)`` + retrace stay consistent.
        """
        if _emits_sfc_precip(physics_fn):
            tendency_fn, sfc = self._make_fixed_physics_tendency_fn(
                physics_fn, state)
            res, prev = self._euler_si(state, tendency_fn, dt, target_mass)
            return res, prev, sfc
        tendency_fn = self._make_tendency_fn(physics_fn)
        return self._euler_si(state, tendency_fn, dt, target_mass)

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def _euler_si_with_forcing_jit(
        self, state, dt, physics_fn, forcing_data, target_mass=None,
    ):
        """Iter-95: Euler + SI step with TRACED forcing_data threading.

        ``static_argnums=(0, 2, 3)``: ``self``, ``dt`` and ``physics_fn``
        are static (dt keys the cache — see ``_euler_si_jit``);
        ``forcing_data`` stays traced so per-step values never retrace.
        """
        if _emits_sfc_precip(physics_fn):
            tendency_fn, sfc = self._make_fixed_physics_tendency_fn(
                physics_fn, state, forcing_data)
            res, prev = self._euler_si(state, tendency_fn, dt, target_mass)
            return res, prev, sfc
        tendency_fn = self._make_tendency_fn(physics_fn, forcing_data)
        return self._euler_si(state, tendency_fn, dt, target_mass)

    @partial(jax.jit, static_argnums=(0, 3, 4))
    def _leapfrog_si_jit(
        self, state_n, state_nm1, dt, physics_fn=None, target_mass=None,
    ):
        """JIT-compiled leapfrog + SI step, optionally with physics.

        ``dt`` static — closure-captures ``self._si_data_lf`` (see
        ``_euler_si_jit``).

        Physics is LAGGED to ``state_nm1`` (n-1) for leapfrog stability — see
        :meth:`_make_leapfrog_tendency_fn`.
        """
        tendency_fn, sfc = self._make_leapfrog_tendency_fn(
            physics_fn, state_nm1)
        res, prev = self._leapfrog_si(
            state_n, state_nm1, tendency_fn, dt, target_mass)
        return (res, prev, sfc) if _emits_sfc_precip(physics_fn) else (res, prev)

    @partial(jax.jit, static_argnums=(0, 3, 4))
    def _leapfrog_si_with_forcing_jit(
        self, state_n, state_nm1, dt, physics_fn, forcing_data, target_mass=None,
    ):
        """Iter-95: leapfrog + SI step with TRACED forcing_data threading.

        ``self``, ``dt``, ``physics_fn`` static (dt keys the cache — see
        ``_euler_si_jit``); ``forcing_data`` traced.

        Physics is LAGGED to ``state_nm1`` (n-1) for leapfrog stability — see
        :meth:`_make_leapfrog_tendency_fn`.
        """
        tendency_fn, sfc = self._make_leapfrog_tendency_fn(
            physics_fn, state_nm1, forcing_data)
        res, prev = self._leapfrog_si(
            state_n, state_nm1, tendency_fn, dt, target_mass)
        return (res, prev, sfc) if _emits_sfc_precip(physics_fn) else (res, prev)

    @partial(jax.jit, static_argnums=(0, 2))
    def _euler_si_phys_jit(self, state, dt, phys_tend, target_mass=None):
        """Euler + SI startup with a PRE-COMPUTED spectral physics tendency
        (#405 prognostic-physics leapfrog path).  ``phys_tend`` (a spectral
        tendency ``SpectralHydrostaticState``) is the physics contribution
        evaluated once at state_n OUTSIDE this jit; it enters the explicit SI
        tendency via the ``physics_tendency`` hook, exactly as the inside-jit
        stateless path adds ``physics_fn``'s tendency (the SI step evaluates the
        explicit tendency once at state_n, so a state_n-fixed physics tendency is
        numerically identical).  ``phys_tend`` is a TRACED pytree arg."""
        def tendency_fn(s):
            return spectral_pe_tendencies(
                s, self.grid, self.sigma_coord, self.config, phys_tend,
            )
        tendency_fn.forced = phys_tend is not None
        return self._euler_si(state, tendency_fn, dt, target_mass)

    @partial(jax.jit, static_argnums=(0,))
    def _dyn_tendency_grid_jit(self, state):
        """Dynamics-only ``(dT/dt, dq_v/dt)`` at ``state``, grid space
        ``(n_lat, n_lon, nlev)`` (the layout the physics adapter sees)."""
        tend = spectral_pe_tendencies(
            state, self.grid, self.sigma_coord, self.config, None)
        _q = tend.tracers["q_v"]   # Field or raw array, as the state carries
        return (sh_synthesis_3d(self.grid, tend.T_hat.data),
                getattr(_q, "data", _q))

    @partial(jax.jit, static_argnums=(0, 3))
    def _leapfrog_si_phys_jit(
        self, state_n, state_nm1, dt, phys_tend, target_mass=None,
    ):
        """Leapfrog + SI with a PRE-COMPUTED spectral physics tendency — the
        leapfrog body companion to :meth:`_euler_si_phys_jit` (#405)."""
        def tendency_fn(s):
            return spectral_pe_tendencies(
                s, self.grid, self.sigma_coord, self.config, phys_tend,
            )
        tendency_fn.forced = phys_tend is not None
        return self._leapfrog_si(state_n, state_nm1, tendency_fn, dt, target_mass)

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def _step_jit(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        physics_fn=None,
        target_mass=None,
    ) -> SpectralHydrostaticState:
        """JIT-compiled inner step (SI matrices already precomputed), optionally with physics.

        ``dt`` is a **static** arg — and, since codex 2026-07-12,
        ``static_argnums`` actually says so (it previously read
        ``(0, 3)`` while this docstring claimed dt-static, so a dt
        change silently reused the STALE SI matrices / sponge / hyperdiff
        / tracer filters captured at the first trace).  Iter-211 measured
        a ~60 % throughput regression on spectral T21 GPU when ``dt`` was
        traced (479 → 284 sps): static ``dt`` lets the dt-dependent
        filter/matrix closures constant-fold, and the JIT cache keyed on
        the dt value makes ``_ensure_*`` + retrace consistent.

        ``target_mass`` is TRACED (scalar or None): the anchored-mass
        target can be reset/re-anchored between calls without a stale
        closure capture (structure is stable — ``step()`` snapshots
        before the first JIT call whenever anchoring is on).
        """
        _sfc = _emits_sfc_precip(physics_fn)
        tendency_fn = (self._make_sfc_tendency_fn(physics_fn) if _sfc
                       else self._make_tendency_fn(physics_fn))

        if self._use_cpu_for_spectral:
            state_cpu = jax.device_put(state, self._cpu_device)
            result_cpu = self._do_step(state_cpu, dt, tendency_fn,
                                       target_mass=target_mass, sfc=_sfc)
            return jax.device_put(result_cpu, self._default_device)

        return self._do_step(state, dt, tendency_fn, target_mass=target_mass,
                             sfc=_sfc)

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def _step_with_forcing_jit(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        physics_fn,
        forcing_data,
        target_mass=None,
    ) -> SpectralHydrostaticState:
        """JIT-compiled step with TRACED ``forcing_data``.

        ``forcing_data`` is a non-static pytree — values can change
        between calls without triggering retrace (only structure
        changes do).  This solves the iter-74 ``_DayRef`` JIT-cache
        stale-day issue: callers pass ``day``, ``sst``, ``sic`` etc.
        as a JAX-array dict, and JAX retraces ONCE at first call but
        treats the values as dynamic for all subsequent calls.

        physics_fn is called with ``(state, grid, sigma_coord,
        forcing_data)`` — a 4-arg signature.  Existing 3-arg
        physics_fn implementations need to be extended.

        ``static_argnums=(0, 2, 3)``: ``self``, ``dt``, ``physics_fn``
        static (dt keys the cache so the dt-dependent filter/matrix
        closures stay fresh — see ``_step_jit``); ``forcing_data`` and
        ``target_mass`` traced.
        """
        _sfc = _emits_sfc_precip(physics_fn)
        tendency_fn = (self._make_sfc_tendency_fn(physics_fn, forcing_data)
                       if _sfc
                       else self._make_tendency_fn(physics_fn, forcing_data))

        if self._use_cpu_for_spectral:
            state_cpu = jax.device_put(state, self._cpu_device)
            result_cpu = self._do_step(state_cpu, dt, tendency_fn,
                                       target_mass=target_mass, sfc=_sfc)
            return jax.device_put(result_cpu, self._default_device)

        return self._do_step(state, dt, tendency_fn, target_mass=target_mass,
                             sfc=_sfc)

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def _step_on_cpu(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        physics_fn=None,
        target_mass=None,
    ) -> SpectralHydrostaticState:
        """Step on CPU without device transfers, optionally with physics.

        Same static-arg pattern as :func:`_step_jit` (``dt`` static,
        ``target_mass`` traced).
        """
        tendency_fn = self._make_tendency_fn(physics_fn)
        return self._do_step(state, dt, tendency_fn, target_mass=target_mass)

    def integrate(
        self,
        state: SpectralHydrostaticState,
        duration: float,
        dt: float,
        save_every: int = 1,
        physics_fn=None,
        phys_state=None,
    ) -> tuple[SpectralHydrostaticState, list]:
        """Integrate forward for a given duration (Python loop).

        On Metal, batches CPU transfers: transfer state to CPU once,
        run all steps on CPU, then transfer results back to Metal.
        This avoids per-step CPU↔Metal round-trips.

        ``phys_state`` (#405): a PROGNOSTIC (``_requires_phys_state``) physics_fn
        on the leapfrog path needs its ``PhysicsState`` carry threaded — pass the
        seed here and it is advanced across the loop (mirrors ``_run_spectral``);
        the advanced carry is read back from ``self._phys_state``.  ``None``
        (default) keeps the stateless behaviour unchanged (the carry is a
        no-op passthrough).
        """
        n_steps = int(duration / dt)
        self._ensure_si_data(dt)
        self._ensure_sponge_factor(dt)
        self._ensure_hyperdiff_filter(dt)
        self._ensure_tracer_filter(dt)
        # Anchored-mass snapshot: step() does this itself on the direct
        # path, but the batched-CPU path calls _step_on_cpu directly —
        # snapshot here so BOTH paths anchor on the true initial state
        # (codex 2026-07-12: the batched path previously never anchored).
        self._maybe_snapshot_target_mass(state)

        if self._use_cpu_for_spectral:
            return self._integrate_on_cpu(state, n_steps, dt, save_every, physics_fn)

        trajectory = [state]
        for i in range(n_steps):
            state = self.step(state, dt, physics_fn=physics_fn,
                              phys_state=phys_state)
            # Advance the prognostic carry across the loop (mirrors
            # _run_spectral); no-op passthrough when phys_state is None.
            phys_state = self._phys_state
            if (i + 1) % save_every == 0:
                trajectory.append(state)
        return state, trajectory

    def _integrate_on_cpu(self, state, n_steps, dt, save_every, physics_fn=None):
        """Batch integration on CPU: transfer once, not per step."""
        # This loop does not integrate the surface precip (#2277): publish
        # none rather than a value left over from an earlier step().
        self._sfc_precip = None
        # The batch loop drives the generic SSP/SI ``_step_on_cpu`` only;
        # it has no two-time-level leapfrog state machine (``_state_prev``,
        # RA filter, Euler startup).  Silently stepping a leapfrog config
        # through it produces a DIFFERENT scheme than ``step()`` (measured
        # 1.2e-4 T_hat divergence in one step) — refuse loudly instead
        # (codex 2026-07-12 round 2; pre-existing gap).
        if self.config.time_integrator.lower() in ("leapfrog", "leapfrog_si"):
            raise NotImplementedError(
                "Batched-CPU (Metal) integrate() does not implement the "
                "leapfrog integrators; use per-step step() (which runs the "
                "leapfrog state machine) or an SSP/SI time_integrator."
            )
        state_cpu = jax.device_put(state, self._cpu_device)
        trajectory_cpu = [state_cpu]

        # Refresh dt-dependent matrices on the host once before stepping.
        # (integrate() already ensured the hyperdiff/tracer filters and
        # took the anchored-mass snapshot; direct callers get them here.)
        self._ensure_si_data(dt)
        self._ensure_sponge_factor(dt)
        self._ensure_hyperdiff_filter(dt)
        self._ensure_tracer_filter(dt)
        self._maybe_snapshot_target_mass(state_cpu)
        for i in range(n_steps):
            state_cpu = self._step_on_cpu(
                state_cpu, dt, physics_fn, self._target_mass,
            )
            if (i + 1) % save_every == 0:
                trajectory_cpu.append(state_cpu)

        # Transfer back to Metal
        state_out = jax.device_put(state_cpu, self._default_device)
        trajectory_out = [
            jax.device_put(s, self._default_device) for s in trajectory_cpu
        ]
        return state_out, trajectory_out


# =============================================================================
# Initialization helpers
# =============================================================================

def isothermal_rest_state_spectral(
    grid: GaussianGrid,
    sigma_coord: SigmaCoordinate,
    T_init: float = 300.0,
    p_s_init: float = constants.p_ref,
    phis: jnp.ndarray | None = None,
    perturbation_amplitude: float = 1.0,
    seed: int = 42,
    tracers: dict | None = None,
) -> SpectralHydrostaticState:
    """Create an isothermal rest-state initial condition in spectral space.

    All fields are at rest (zero winds) with uniform temperature and
    uniform surface pressure.  A small random temperature perturbation
    is added at the lowest level to break symmetry and trigger baroclinic
    instability, matching the cubed-sphere and lat-lon Held-Suarez inits.

    Parameters
    ----------
    grid : GaussianGrid
        Spectral/Gaussian grid.
    sigma_coord : SigmaCoordinate
        Vertical coordinate.
    T_init : float
        Initial temperature [K].
    p_s_init : float
        Initial surface pressure [Pa].
    phis : jnp.ndarray or None
        Surface geopotential [m^2/s^2], shape (n_lat, n_lon). If None,
        flat terrain is used. When provided, surface pressure is reduced
        hydrostatically: p_s = p_s_init * exp(-phis / (R_d * T_init)).
    perturbation_amplitude : float
        Amplitude of temperature perturbation [K] at the lowest level.
        Set to 0.0 to disable.
    seed : int
        Random seed for temperature perturbation.
    tracers : dict or None
        Optional initial tracer dict ``{name: Field | jax.Array}`` of
        grid-space mixing ratios with shape ``(n_lat, n_lon, nlev)``.
        Default ``None`` matches the dry pre-tracer pipeline.  Tracer
        values may be ``Field``-wrapped or raw JAX arrays — the dycore
        RHS duck-types both.
    """
    nlev = sigma_coord.n_levels
    n_sh = grid.n_sh

    dims_3d = ("spectral", "level")
    dims_2d = ("spectral",)

    _rdt = conservation_accumulator(grid.Pnm)
    _cdt = jnp.complex128 if _rdt == jnp.float64 else jnp.complex64

    # Zero winds -> zero vorticity and divergence
    vor_hat = jnp.zeros((n_sh, nlev), dtype=_cdt)
    div_hat = jnp.zeros((n_sh, nlev), dtype=_cdt)

    # Uniform temperature with perturbation at lowest level
    T_grid = jnp.full((grid.n_lat, grid.n_lon), T_init, dtype=_rdt)
    if perturbation_amplitude != 0.0:
        key = jax.random.PRNGKey(seed)
        noise = jax.random.normal(key, (grid.n_lat, grid.n_lon),
                                  dtype=_rdt)
        T_grid_pert = T_grid + perturbation_amplitude * noise
    else:
        T_grid_pert = T_grid

    # Spectral transform: perturbed field for lowest level, uniform elsewhere
    T_hat_uniform = sh_analysis(grid, T_grid)  # (n_sh,)
    T_hat = jnp.broadcast_to(T_hat_uniform[:, None], (n_sh, nlev)).copy()
    if perturbation_amplitude != 0.0:
        T_hat_pert = sh_analysis(grid, T_grid_pert)  # (n_sh,)
        T_hat = T_hat.at[:, -1].set(T_hat_pert)

    # Surface pressure (hydrostatic adjustment for topography)
    if phis is not None:
        phis_grid = jnp.asarray(phis, dtype=_rdt)
        p_s_grid = p_s_init * jnp.exp(-phis_grid / (constants.R_d * T_init))
        lnps_grid = jnp.log(p_s_grid)
    else:
        lnps_grid = jnp.full(
            (grid.n_lat, grid.n_lon), jnp.log(p_s_init), dtype=_rdt,
        )
        phis_grid = jnp.zeros((grid.n_lat, grid.n_lon), dtype=_rdt)

    lnps_hat = sh_analysis(grid, lnps_grid)

    # Topography in spectral space
    phis_hat_data = sh_analysis(grid, phis_grid)

    # an fp32 grid runs an fp32 state (it is built in the accumulator dtype)
    cdt = jnp.complex64 if grid.Pnm.dtype == jnp.float32 else _cdt
    vor_hat, div_hat, T_hat, lnps_hat, phis_hat_data = (
        x.astype(cdt) for x in (vor_hat, div_hat, T_hat, lnps_hat, phis_hat_data))

    return SpectralHydrostaticState(
        vor_hat=Field(data=vor_hat, name="vor_hat", dims=dims_3d, units="1/s"),
        div_hat=Field(data=div_hat, name="div_hat", dims=dims_3d, units="1/s"),
        T_hat=Field(data=T_hat, name="T_hat", dims=dims_3d, units="K"),
        lnps_hat=Field(data=lnps_hat, name="lnps_hat", dims=dims_2d, units=""),
        phis_hat=Field(data=phis_hat_data, name="phis_hat", dims=dims_2d, units="m^2/s^2"),
        tracers=tracers,
    )


# =============================================================================
# Diagnostic utilities
# =============================================================================

def spectral_pe_to_grid(
    state: SpectralHydrostaticState,
    grid: GaussianGrid,
    sigma_coord: SigmaCoordinate,
) -> dict[str, jax.Array]:
    """Convert spectral PE state to grid-point fields for diagnostics.

    Returns
    -------
    dict with keys: 'u', 'v', 'T', 'vor', 'div', 'lnps', 'p_s', 'phis'
    """
    # Merge the (vor, div, T) 3D batch with the (lnps, phis) 2D pair
    # via ``jnp.concatenate`` — same exploit as Loop 182 in the tendency
    # block.  Trailing axis = ``nlev*3 + 2``.  5 SH syntheses → 1.
    n_sh_d, nlev_d = state.vor_hat.data.shape
    _vdT_stack = jnp.stack(
        [state.vor_hat.data, state.div_hat.data, state.T_hat.data],
        axis=-1,
    )  # (n_sh, nlev, 3)
    _vdT_flat = _vdT_stack.reshape(n_sh_d, nlev_d * 3)
    _all_diag_flat = jnp.concatenate(
        [
            _vdT_flat,
            state.lnps_hat.data[:, jnp.newaxis],
            state.phis_hat.data[:, jnp.newaxis],
        ],
        axis=-1,
    )  # (n_sh, nlev*3 + 2)
    _all_grid_diag = sh_synthesis_3d(grid, _all_diag_flat)
    _vdT_grid = _all_grid_diag[..., : nlev_d * 3].reshape(
        grid.n_lat, grid.n_lon, nlev_d, 3,
    )
    vor = _vdT_grid[..., 0]
    div = _vdT_grid[..., 1]
    T = _vdT_grid[..., 2]
    lnps = jnp.clip(_all_grid_diag[..., nlev_d * 3], _LNPS_MIN, _LNPS_MAX)
    phis = _all_grid_diag[..., nlev_d * 3 + 1]

    u_cos, v_cos = uv_from_vordiv_3d(
        grid, state.vor_hat.data, state.div_hat.data,
    )
    cos_lat_3d = jnp.clip(grid.cos_lat[:, None, None], _COS_LAT_MIN, None)
    u = u_cos / cos_lat_3d
    v = v_cos / cos_lat_3d

    return {
        'u': u, 'v': v, 'T': T,
        'vor': vor, 'div': div,
        'lnps': lnps, 'p_s': jnp.exp(lnps),
        'phis': phis,
    }


# =============================================================================
# Composable physics P4: the grid view and the grid increments of the column
# lane's operator split (the lat-lon C-grid step's pattern on the Gaussian grid)
# =============================================================================

def grid_view_state(state: SpectralHydrostaticState, grid: GaussianGrid,
                    sigma_coord):
    """The grid-shaped :class:`~legoesm.core.state.HydrostaticState` a column
    physics reads: ``u, v, T, p_s, phis`` synthesised ``(n_lat, n_lon[, nlev])``
    (:func:`spectral_pe_to_grid`), the grid-space tracers attached as they
    are (``p_s`` TOTAL, tracers mass fractions of total air: the column
    mesh exchange convention)."""
    f = spectral_pe_to_grid(state, grid, sigma_coord)

    def fld(a, nm, un):
        return Field(data=a, name=nm, units=un)
    tracers = None
    if state.tracers:
        tracers = {nm: (t if hasattr(t, "data") else Field(data=t, name=nm))
                   for nm, t in state.tracers.items()}
    return HydrostaticState(
        u=fld(f["u"], "u", "m/s"), v=fld(f["v"], "v", "m/s"),
        T=fld(f["T"], "T", "K"), p_s=fld(f["p_s"], "p_s", "Pa"),
        phis=fld(f["phis"], "phis", "m^2/s^2"), tracers=tracers)


@jax.custom_jvp
def _select_keep_tangent(mask, a, b):
    """``where(mask, a, b)`` whose tangent is ``a``'s everywhere: the mask
    only pins bitwise-exact values where ``a`` equals ``b`` mathematically
    (an exactly-zero water tendency); the derivative stays ``a``'s."""
    return jnp.where(mask, a, b)


@_select_keep_tangent.defjvp
def _select_keep_tangent_jvp(primals, tangents):
    mask, a, b = primals
    _, a_dot, _ = tangents
    return _select_keep_tangent(mask, a, b), a_dot


def apply_grid_physics_increments(state: SpectralHydrostaticState, tend, dt,
                                  grid: GaussianGrid, sigma_coord, *,
                                  dealias_mask=None, water_names=None):
    """Apply a grid-space physics tendency (``HydrostaticTendencies`` on
    ``(n_lat, n_lon[, nlev])``) to the spectral state as Euler increments
    (design row P4 i):

    * ``T_hat += M SH(dt dT/dt)``;
    * ``vor_hat, div_hat += M vordiv_from_uv_3d(dt du/dt, dt dv/dt)`` (the
      Bourke operators of :func:`~legoesm.grids.gaussian.vordiv_from_uv_3d`,
      which the dycore's own IC path and the legacy spectral physics use);
    * tracers and ``p_s`` through :func:`apply_physics_water_mass` in grid
      space (every tracer's column mass and the column dry mass exact), then
      ``lnps_hat += M SH(ln p_s_new - ln p_s_old)`` with ``M`` the dycore's
      de-aliasing mask (*dealias_mask*; the state truncation that follows
      is then the identity on the increment), and the tracers re-weighted
      onto the layer masses of the APPLIED surface pressure ``p_s_eff =
      exp(SH^-1 lnps_hat)`` (:func:`shift_ps_keep_tracer_mass`) so every
      tracer's column mass is the one the physics left, in every column
      the applied increment reaches (codex 2026-10-14 / 2026-10-27: without
      the re-weight the truncation moved water and passenger tracers).  The truncation's
      residual lands in the per-column DRY mass, which the global anchor
      restores as it does the dynamics' own drift.

    ``dp_s_dt`` / ``dphis_dt`` are not read: ``p_s`` follows the water
    (``dp_s_dt = 0``, the column mesh contract) and ``phis`` is static.

    Returns ``(state, diag)``; ``diag['dry_mass_trunc_rel_max' / '_mean']``
    is that per-column dry-mass residual, ``|p_s_eff - p_s_new| / p_s_new``,
    max and area-mean, budgeted by the lane's gate.
    """
    _acc = conservation_accumulator()
    dt = jnp.asarray(dt, dtype=_acc)
    dT_hat = sh_analysis_3d(grid, dt * tend.dT_dt.data)
    dvor, ddiv = vordiv_from_uv_3d(grid, dt * tend.du_dt.data, dt * tend.dv_dt.data)
    if dealias_mask is not None:
        # the increments stay in the de-aliased band the state lives in, so
        # the next step's dynamics never acts on coefficients the native
        # lane would have truncated (GLM 2026-10-14); the n = 0 mode, hence
        # every global integral, is retained
        m3 = dealias_mask[:, None]
        dT_hat, dvor, ddiv = dT_hat * m3, dvor * m3, ddiv * m3
    T_hat = state.T_hat.data + dT_hat
    vor_hat = state.vor_hat.data + dvor
    div_hat = state.div_hat.data + ddiv
    lnps_hat = state.lnps_hat.data
    tracers = state.tracers
    zero = jnp.zeros((), dtype=_acc)
    diag = {"dry_mass_trunc_rel_max": zero, "dry_mass_trunc_rel_mean": zero}
    if tracers and tend.tracer_tendencies:
        p_s_old = jnp.exp(sh_synthesis(grid, lnps_hat))
        tracers, p_s_new = apply_physics_water_mass(
            tracers, tend.tracer_tendencies, p_s_old, sigma_coord, dt,
            **({} if water_names is None else {"water_names": water_names}))
        # columns whose water the physics moved: inside one jit, XLA may
        # evaluate p_s_old in two fusions with different rounding, so a
        # zero water tendency is masked out explicitly (bitwise identity)
        # rather than relied on as log(p_s / p_s) == 0 (measured 4e-17);
        # the derivative is the unmasked one (codex 2026-10-27 r2)
        moved = p_s_new != p_s_old
        lr = jnp.log(p_s_new / p_s_old)
        inc = sh_analysis(grid, _select_keep_tangent(moved, lr, jnp.zeros_like(lr)))
        if dealias_mask is not None:
            inc = inc * dealias_mask
        lnps_hat = lnps_hat + inc
        p_s_eff = jnp.exp(sh_synthesis(grid, lnps_hat))
        # the truncated increment moves p_s beyond the columns whose water
        # moved: every column with a non-zero applied ln p_s change is
        # re-weighted (an exactly-zero increment leaves the rest bitwise)
        reweight = moved | (sh_synthesis(grid, inc) != 0.0)
        rel = jnp.abs(p_s_eff - p_s_new) / p_s_new
        w = grid.grid_area.astype(_acc)
        diag = {"dry_mass_trunc_rel_max": jnp.max(rel),
                "dry_mass_trunc_rel_mean": jnp.sum(rel * w) / jnp.sum(w)}
        _, shifted = shift_ps_keep_tracer_mass(
            p_s_new, tracers, sigma_coord, p_s_eff - p_s_new)
        tracers = {nm: tr.replace(data=_select_keep_tangent(
                       reweight[..., None], shifted[nm].data, tr.data))
                   for nm, tr in tracers.items()}
    out = state._replace(
        vor_hat=state.vor_hat.replace(data=vor_hat),
        div_hat=state.div_hat.replace(data=div_hat),
        T_hat=state.T_hat.replace(data=T_hat),
        lnps_hat=state.lnps_hat.replace(data=lnps_hat),
        tracers=tracers)
    return out, diag
