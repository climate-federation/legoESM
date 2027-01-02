"""SPEEDY dynamical core: spectral primitive equations, pure JAX.

The hydrostatic dynamical core of SPEEDY (Molteni 2003; Kucharski et al.
2013), the ICTP intermediate-complexity GCM: spectral vorticity-divergence
primitive equations on sigma levels, 3-level leapfrog with a semi-implicit
treatment of the gravity-wave terms, a Robert-Asselin-Williams time filter and
backward-implicit scale-selective horizontal diffusion.  Default
configuration: T30L8 on a 96 x 48 Gaussian grid, 2400 s step.

Reuses the legoESM Gaussian-grid spectral transforms
(:mod:`legoesm.grids.gaussian`), the spectral state
(:class:`~legoesm.atmosphere.dynamics.gcm.spectral_pe.SpectralHydrostaticState`)
and the shared Gaussian grid.  The RAW filter is SPEEDY's own sequential
form (:func:`legoesm.timestepping.time_filters.raw_filter_sequential`), not
the simultaneous textbook RAW.
Everything that defines SPEEDY's numerics is SPEEDY's own, term by term:

* sigma half levels ``hsg`` (kx = 5, 7, 8 tables), full levels the layer
  MIDPOINTS (not the Simmons-Burridge levels);
* the reference temperature of the semi-implicit scheme
  ``Tref(k) = 288 max(0.2, sigma_k)^(R gamma / g)``, ``gamma = 6 K/km``,
  subtracted from T in the explicit terms (``T' = T - Tref(k)``);
* the explicit (nonlinear) tendencies at level ``n``: centred sigma-dot
  vertical advection ``-(sd_{k+1/2} dX_{k+1/2} + sd_{k-1/2} dX_{k-1/2}) /
  (2 dsigma_k)``, the ``puv = (v - vbar).grad(ln p_s)`` / ``sigm`` split of
  sigma-dot, ``kappa T omega/p`` as ``kappa/(2 sigma_k) T' (sd_{k+1/2} +
  sd_{k-1/2}) + kappa (T puv - T' Dbar)`` + reference terms;
* the linear (gravity-wave) terms -- ``-lap(Phi + R Tref ln p_s)``, the
  reference-profile T terms and ``-Dbar`` -- at level ``n - 1``, then SPEEDY's implicit correction (``alph = 0.5``: trapezoid
  between ``n - 1`` and ``n + 1``) with matrices built from the SAME
  discrete linear operators;
* the geopotential (hydrostatic half-layer integration + the lapse-rate
  correction of the zonal modes, levels 2 .. kx-1);
* ``d ln p_s / dt = -vbar.grad(ln p_s) - Dbar``; SPEEDY sets its global-mean
  (n = 0) part to zero, which conserves int ln p_s instead of the mass.
  legoESM (departure, docs/speedy_dycore.md) instead diagnoses the n = 0
  coefficient of every stored level from the conserved global mass
  (``mass_diagnostic_lnps_mean``, default on: mass to round-off; the n > 0
  modes are SPEEDY's); ``speedy_mean_lnps_invariant=True`` is SPEEDY;
* horizontal diffusion of the tendencies against the ``n - 1`` fields,
  backward-implicit over the step: del^(2 npowhd) on vor / T (``thd``) and div
  (``thdd``), T diffused with SPEEDY's orographic correction; the
  "stratospheric" del^2 (``thds``) and the zonal-mean drag on vor / div
  (``tdrs``) on the top level;
* the startup: forward half step, centred full step, then leapfrog ``2 dt``
  with the RAW filter (``rob = 0.05``, ``wil = 0.53``).

Physics is evaluated at level ``n`` and added to both levels before the dynamics
(legoESM departure, :func:`_physics_first`).

Tracers (humidity, condensate) are transported in flux form on their mass
``p_s q`` (legoESM departure from SPEEDY's advective humidity; conserves
tracer mass to round-off), and water enters buoyancy through the density
temperature (legoESM departure).  No mass, energy or humidity fixer of any
kind (legoESM rule: conservation, never fixers).

Attribution / licence
---------------------
Algorithm, levels and coefficients follow the SPEEDY model (F. Molteni,
F. Kucharski; ICTP) as documented in Molteni (2003, Clim. Dyn. 20, 175-191)
and in the Fortran sources of SPEEDY v41 / speedy.f90 (Copyright (c) 2020
Fred Kucharski, Franco Molteni, Sam Hatfield; licensed for research,
educational and other non-commercial purposes).  This module is an
independent re-implementation from the equations: no Fortran code was
copied.  See docs/speedy_dycore.md for the term-by-term mapping.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.conservation import CONDENSATE_TRACERS
from legoesm.core.field import Field
from legoesm.core.precision import match_leaf_dtypes
from legoesm.grids.gaussian import (
    GaussianGrid,
    create_gaussian_grid,
    exponential_spectral_filter,
    sh_analysis,
    sh_analysis_3d,
    sh_analysis_multi_3d,
    sh_synthesis,
    sh_synthesis_3d,
    sh_synthesis_uv_and_scalars_3d,
    uv_from_vordiv_3d,
)
from legoesm.grids.vertical import HybridSigmaPressureCoordinate, SigmaCoordinate
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    integrals,
    mountain_torque,
    return_damping_loss,
    with_integrals,
    with_integrals_batch,
    lnps_with_mass as speedy_lnps_with_mass,
    quadrature_mass as _quadrature_mass,
)
from legoesm.atmosphere.dynamics.gcm.gaussian_fv_transport import gaussian_fv_metrics
from legoesm.timestepping.time_filters import raw_filter_sequential

# --- SPEEDY constants (speedy.f90 physical_constants / ICTP indyns) ---------
SPEEDY_REARTH = constants.R_earth_speedy    # [m]
SPEEDY_OMEGA = constants.Omega               # [1/s] (SPEEDY's equals ours)
SPEEDY_GRAV = constants.g_speedy             # [m/s^2]
SPEEDY_AKAP = constants.kappa_speedy         # R/c_p
SPEEDY_CP = constants.c_p_speedy             # [J/kg/K]
SPEEDY_RGAS = SPEEDY_AKAP * SPEEDY_CP        # [J/kg/K] = 286.857...

#: SPEEDY half (sigma-dot) levels, top to bottom, per level count.
SPEEDY_HALF_LEVELS = {
    5: (0.000, 0.150, 0.350, 0.650, 0.900, 1.000),
    7: (0.020, 0.140, 0.260, 0.420, 0.600, 0.770, 0.900, 1.000),
    8: (0.000, 0.050, 0.140, 0.260, 0.420, 0.600, 0.770, 0.900, 1.000),
}

#: SPEEDY reference T30 transform grid (ix = 96, il = 48) and time step.
SPEEDY_T30_NLAT = 48
SPEEDY_T30_DT = 86400.0 / 36.0

# --- SPEEDY rest atmosphere (speedy.f90 prognostics initialize_from_rest_state)
_SPEEDY_REST_T_STRAT = 216.0     # [K] two top levels
_SPEEDY_REST_P_SEA = 1013.0e2    # [Pa] sea-level pressure (rlog0 = log 1.013)


class SpeedyDycoreConfig(NamedTuple):
    """SPEEDY dynamical-core coefficients (defaults: speedy.f90 / SPEEDY v41).

    Time scheme: ``rob`` (Robert filter), ``wil`` (Williams), ``alph``
    (semi-implicit centring).  Diffusion: damping times [h] at the
    truncation wavenumber of del^(2 npowhd) on vorticity and temperature
    (``thd``), divergence (``thdd``), the top-level del^2 (``thds``) and the
    top-level zonal-mean drag (``tdrs``); ``strat_diffusion_levels`` levels
    from the top get the del^2: 1 = SPEEDY v41 (``hordif(1, ...)``, also ICTP
    v32); None = every level, as the speedy.f90 port (0ebfdbfc) does -- that
    erodes the tropospheric jet (docs/speedy_dycore.md).  ``gamma`` [K/km] is the reference lapse
    rate of the semi-implicit Tref and of the orographic T-diffusion
    correction.  Physical constants are SPEEDY's own.
    """
    rob: float = 0.05
    wil: float = 0.53
    alph: float = 0.5
    thd: float = 2.4
    thdd: float = 2.4
    thds: float = 12.0
    tdrs: float = 24.0 * 30.0
    npowhd: int = 4
    strat_diffusion_levels: int | None = 1
    gamma: float = 6.0
    tref_surface: float = 288.0
    tref_sigma_floor: float = 0.2
    orographic_T_diffusion_correction: bool = True
    lapse_rate_geopotential_correction: bool = True
    rgas: float = SPEEDY_RGAS
    akap: float = SPEEDY_AKAP
    grav: float = SPEEDY_GRAV
    # (appended last: positional ABI)
    # SPEEDY zeroes the global-mean (n = 0) ln p_s tendency, which makes
    # int ln p_s dA -- not the mass -- the invariant.  legoESM DEPARTURE (user
    # decision 2026-12-01, mass must be conserved): default False keeps the
    # n = 0 tendency of -vbar.grad(ln p_s) - Dbar; True = faithful SPEEDY.
    speedy_mean_lnps_invariant: bool = False
    # Tracer transport (legoESM departure, docs/speedy_dycore.md): forward
    # FV sub-steps per model step (static: the positivity / q = 1 margin needs
    # every cell to export < 1/(1 + width/2) of its air per sub-step) and the
    # width of the C1 positive-definite limiter (0 = the hard min, RULE 5).
    # 24: the row next to the pole needed up to 16 at T63, 900 s (8 left a
    # uniform tracer 48 % off there); a traced run records but cannot refuse.
    tracer_substeps: int = 24
    tracer_limiter_width: float = 0.05
    # The global-mean (n = 0) ln p_s coefficient as a DIAGNOSTIC of the
    # conserved global mass (legoESM, docs/speedy_dycore.md "Exact mass"):
    # SPEEDY's leapfrog, semi-implicit trapezoid and RAW filter combine time
    # levels of ln p_s affinely while the mass int exp(ln p_s) dA is convex
    # in it, so these updates do not keep the mass (Jensen; O(dt^2) drift,
    # ~7e-8 on Held-Suarez).
    # True: the prognostic pair is (n > 0 ln p_s modes, mass M); dM/dt =
    # -int div(p_s vbar) dA = 0 exactly (plus the physics air source), and
    # each stored level's n = 0 coefficient is the one giving it mass M --
    # SPEEDY's own treatment of n = 0 (prescribed, not integrated), with the
    # mass instead of int ln p_s as the invariant.  False: the n = 0
    # tendency is integrated (the pre-2026-12-14 default, bit-identical).
    # None (default) = True unless speedy_mean_lnps_invariant (faithful
    # SPEEDY, kept bit-identical); True with it is refused (two invariants).
    mass_diagnostic_lnps_mean: bool | None = None
    # Scheme-declared condensate mass (P3 q_s / q_g are auxiliary rime).
    condensate_species: tuple = CONDENSATE_TRACERS
    # Energy and axial angular momentum are conserved (legoESM departure,
    # docs/speedy_dycore.md "Exact energy and momentum"): the diffusion and
    # the top drag give back what they take from a layer
    # (``return_damping_loss``), the leapfrog carries the global integrals
    # beside the state as it carries the mass (``with_integrals``), and the
    # adiabatic heating takes the same T_rho as the pressure force.  False =
    # SPEEDY, which loses 7e-5 of its energy and 0.16 m/s of mean wind in 20
    # days.  Off with ``speedy_mean_lnps_invariant`` (faithful SPEEDY) or
    # without the diagnosed mass: energy cannot close without mass.
    conserve_energy_and_momentum: bool = True

    # None = SPEEDY's own del^(2 npowhd) (``thd``, ``thdd``).  Otherwise
    # ``(step_s, hyperdiff_coeff, hyperdiff_order, filter_strength,
    # filter_order)`` of the spectral PE core: vor, T and div get the
    # per-second rate that removes what its exponential filter times
    # hyperdiffusion removes in one ``step_s``; ``thd`` / ``thdd`` are unused.
    pe_smoothing: tuple[float, float, int, float, int] | None = None

    # Narrowest tracer cell in meridional spacings: near the poles neighbouring
    # cells of a row are merged up to it (0 = none; gaussian_fv_transport).  At
    # T63, 900 s, 0.5 needs 1-2 sub-steps where the single cells need up to 16.
    tracer_cell_width: float = 0.0

    @property
    def mass_diagnostic_n0(self) -> bool:
        """The resolved ``mass_diagnostic_lnps_mean`` (None -> auto)."""
        if self.mass_diagnostic_lnps_mean is None:
            return not self.speedy_mean_lnps_invariant
        if self.mass_diagnostic_lnps_mean and self.speedy_mean_lnps_invariant:
            raise ValueError(
                "mass_diagnostic_lnps_mean=True conflicts with "
                "speedy_mean_lnps_invariant=True: the n = 0 ln p_s mode can "
                "conserve the mass or int ln p_s, not both")
        return bool(self.mass_diagnostic_lnps_mean)

    @property
    def closes_budgets(self) -> bool:
        return bool(self.conserve_energy_and_momentum) and self.mass_diagnostic_n0

    @property
    def time_integrator(self) -> str:
        """SPEEDY's time scheme for the driver's integrator checks: a
        semi-implicit leapfrog that evaluates the physics once per step."""
        return "leapfrog_si"


# =============================================================================
# Vertical coordinate and reference profiles
# =============================================================================

def speedy_sigma_coordinate(n_levels: int = 8) -> SigmaCoordinate:
    """SPEEDY's sigma levels as a legoESM :class:`SigmaCoordinate`.

    ``sigma_full`` are the layer midpoints (SPEEDY ``fsg``).  ``alpha`` is
    ``ln(hsg_{k+1}/fsg_k)`` (SPEEDY ``xgeop1 / R``); ``ln_ratio`` is
    ``ln(hsg_{k+1}/hsg_k)`` except for a zero top half level, where it is
    undefined: SPEEDY's hydrostatic integral never integrates the top layer
    across its full depth, and that entry is set to ``2 alpha_0`` (finite, used
    by no SPEEDY term).
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("the SPEEDY dycore needs JAX_ENABLE_X64=1 (fp64)")
    if n_levels not in SPEEDY_HALF_LEVELS:
        raise ValueError(f"SPEEDY defines kx in {sorted(SPEEDY_HALF_LEVELS)}, "
                         f"got {n_levels}")
    hsg = np.asarray(SPEEDY_HALF_LEVELS[n_levels], dtype=np.float64)
    fsg = 0.5 * (hsg[1:] + hsg[:-1])
    dhs = np.diff(hsg)
    alpha = np.log(hsg[1:] / fsg)
    with np.errstate(divide="ignore"):
        ln_ratio = np.where(hsg[:-1] > 0, np.log(hsg[1:] / np.where(
            hsg[:-1] > 0, hsg[:-1], 1.0)), 2.0 * alpha)
    frac = (hsg[1:] - hsg[0]) / (1.0 - hsg[0])
    f64 = partial(jnp.asarray, dtype=jnp.float64)
    return SigmaCoordinate(
        n_levels=n_levels, sigma_full=f64(fsg), sigma_half=f64(hsg),
        dsigma=f64(dhs), ln_ratio=f64(ln_ratio), alpha=f64(alpha),
        fractional_sigma=f64(frac), dsigma_full=f64(np.diff(fsg)))


def create_speedy_grid(n_max: int = 30, *, n_lat: int | None = None,
                       radius: float = SPEEDY_REARTH,
                       omega: float = SPEEDY_OMEGA,
                       run_dtype=jnp.float64) -> GaussianGrid:
    """SPEEDY's transform grid: T30 on 96 x 48 (``n_lat`` default 48 at T30,
    else the legoESM quadratic rule), SPEEDY's radius and rotation rate."""
    if n_lat is None and n_max == 30:
        n_lat = SPEEDY_T30_NLAT
    return create_gaussian_grid(n_max, radius=radius, omega=omega, n_lat=n_lat,
                                run_dtype=run_dtype)


class SpeedyOperators(NamedTuple):
    """Static (dt-independent) SPEEDY operators of one (grid, levels, config)."""
    hsg: jax.Array        # (kx+1,) half levels
    fsg: jax.Array        # (kx,) full levels
    dhs: jax.Array        # (kx,) layer thickness
    tref: jax.Array       # (kx,) semi-implicit reference temperature
    xgeop1: jax.Array     # (kx,) R ln(hsg_{k+1}/fsg_k)
    xgeop2: jax.Array     # (kx,) R ln(fsg_k/hsg_k) (entry 0 unused)
    corf: jax.Array       # (kx,) lapse-rate correction factor (0 at ends)
    tcorv: jax.Array      # (kx,) vertical orographic T-diffusion profile
    C: jax.Array          # (kx, kx) linear T tendency per unit D (dT = C D)
    XD: jax.Array         # (kx, kx) linear hydrostatic matrix (Phi = XD T)
    dmp: jax.Array        # (n_sh,) del^(2p) rate, vor/T [1/s]
    dmpd: jax.Array       # (n_sh,) del^(2p) rate, div [1/s]
    dmps: jax.Array       # (n_sh,) del^2 rate, top levels [1/s]
    eig: jax.Array        # (n_sh,) n(n+1)/a^2
    eig_l: jax.Array      # (n_max+1,) l(l+1)/a^2 per total wavenumber
    zonal: jax.Array      # (n_sh,) 1.0 on m = 0 modes
    ls: jax.Array         # (n_sh,) total wavenumber
    sdrag: float          # zonal-mean drag rate [1/s]
    sigma: object = None  # the SigmaCoordinate (layer masses for physics water)
    fv: object = None     # gaussian_fv_transport.GaussianFVMetrics (tracers)
    ms: jax.Array | None = None  # (n_sh,) zonal wavenumber for grouped SI solve


def speedy_reference_temperature(fsg, cfg: SpeedyDycoreConfig) -> jax.Array:
    """SPEEDY ``tref(k) = 288 max(0.2, sigma_k)^(R gamma / (1000 g))``."""
    rgam = cfg.rgas * cfg.gamma / (1000.0 * cfg.grav)
    return cfg.tref_surface * jnp.maximum(cfg.tref_sigma_floor,
                                          jnp.asarray(fsg)) ** rgam


def _half_level_terms(sd, X):
    """SPEEDY's centred vertical-advection pair: interface products
    ``sd_{k+1/2} (X_{k+1} - X_k)`` at the kx-1 interior interfaces, zero at
    the top and bottom (shape ``(..., kx+1)``)."""
    inner = sd[..., 1:-1] * (X[..., 1:] - X[..., :-1])
    pad = [(0, 0)] * (inner.ndim - 1) + [(1, 1)]
    return jnp.pad(inner, pad)


def _layer_sum(temp, dhs):
    """``(temp_{k+1} + temp_k) / (2 dhs_k)`` from interface values."""
    return (temp[..., 1:] + temp[..., :-1]) * (0.5 / dhs)


def speedy_linear_T_tendency(D, ops_v):
    """SPEEDY's linear temperature tendency of divergence ``D`` (``(..., kx)``,
    real or spectral): reference-profile vertical advection by the
    divergence part of sigma-dot, ``kappa Tref sigma-dot / sigma`` and
    ``-kappa Tref Dbar``.  ``ops_v = (dhs, fsg, tref, akap)``."""
    dhs, fsg, tref, akap = ops_v
    Dbar = jnp.sum(D * dhs, axis=-1, keepdims=True)
    inner = -jnp.cumsum(dhs[:-1] * (D[..., :-1] - Dbar), axis=-1)
    zero = jnp.zeros_like(Dbar)
    sdc = jnp.concatenate([zero, inner, zero], axis=-1)   # (..., kx+1), ends 0
    dumk = _half_level_terms(sdc, jnp.broadcast_to(tref, D.shape))
    tref3 = akap / (2.0 * fsg) * tref
    return (-_layer_sum(dumk, dhs) + tref3 * (sdc[..., 1:] + sdc[..., :-1])
            - akap * tref * Dbar)


def speedy_geopotential(T, phis, ops: SpeedyOperators, cfg: SpeedyDycoreConfig,
                        zonal=None):
    """SPEEDY geopotential of ``T`` (``(n_sh, kx)`` spectral or ``(..., kx)``)
    over surface geopotential ``phis`` (``(n_sh,)`` / ``(...)``): half-layer
    hydrostatic integration from the surface, then the lapse-rate
    correction ``corf_k (T_{k+1} - T_{k-1})`` of the ZONAL (m = 0) spectral
    modes of levels 2 .. kx-1 (``zonal``: 1 on those modes; None = no
    correction, the linear operator of the implicit scheme)."""
    layer = ops.xgeop1 * T                                  # own half layer
    below = (ops.xgeop2[1:] + ops.xgeop1[1:]) * T[..., 1:]  # full layers below
    # Phi_k = phis + xgeop1_k T_k + sum_{j>k} (xgeop1_j + xgeop2_j) T_j
    rev_cum = jnp.flip(jnp.cumsum(jnp.flip(below, -1), axis=-1), -1)
    rev_cum = jnp.concatenate([rev_cum, jnp.zeros_like(T[..., :1])], axis=-1)
    phi = phis[..., None] + layer + rev_cum
    if zonal is not None and cfg.lapse_rate_geopotential_correction:
        corr = jnp.zeros_like(phi).at[..., 1:-1].set(
            ops.corf[1:-1] * (T[..., 2:] - T[..., :-2]))
        phi = phi + zonal[:, None] * corr
    return phi


def pe_smoothing_rate(grid: GaussianGrid, smoothing) -> np.ndarray:
    """``(n_sh,)`` rate r [1/s] (>= 0; 0 at n = 0, so global means are kept)
    for ``SpeedyDycoreConfig.pe_smoothing``: a backward-implicit step of
    ``step_s`` keeps ``1 / (1 + r step_s)``, set equal to the fraction the
    spectral PE's per-step filter and hyperdiffusion keep.

    A leapfrog step damps over ``2 dt``, so the match is exact when ``2 dt ==
    step_s`` (SPEEDY at 900 s for a 1800 s spectral PE).  Over any other
    interval, the two startup steps included, the same r damps by
    ``1 / (1 + r interval)``, which is not ``keep ** (interval / step_s)``."""
    step_s, coeff, order, strength, filter_order = smoothing
    if not (math.isfinite(step_s) and step_s > 0):
        raise ValueError(f"pe_smoothing step must be positive, got {step_s!r}")
    if not (math.isfinite(coeff) and coeff >= 0 and 0 <= strength <= 1):
        raise ValueError("pe_smoothing needs a finite hyperdiff_coeff >= 0 and a "
                         f"filter strength in [0, 1], got {coeff!r}, {strength!r}")
    if order < 1 or filter_order < 1:  # order 0 would damp the global mean
        raise ValueError(f"pe_smoothing orders must be >= 1, got {order!r}, {filter_order!r}")
    ls = np.asarray(grid.ls, np.float64)
    keep = np.exp(-coeff * (ls * (ls + 1.0) / float(grid.radius) ** 2) ** order * step_s)
    if strength > 0:  # the spectral PE runs no filter at strength 0
        keep = keep * exponential_spectral_filter(
            ls, float(grid.n_max), order=filter_order, cutoff_fraction=strength, xp=np)
    if keep.min() < np.finfo(np.float64).tiny:
        raise ValueError("pe_smoothing removes the shortest waves completely in one "
                         "step: no finite rate matches it")
    return (1.0 / keep - 1.0) / step_s


def speedy_operators(grid: GaussianGrid, sigma_coord: SigmaCoordinate,
                     cfg: SpeedyDycoreConfig) -> SpeedyOperators:
    """Precompute SPEEDY's static operators: computed in fp64, returned in the
    precision of the transforms (the finite-volume tracer metrics stay fp64)."""
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        raise ValueError("the SPEEDY dycore runs on sigma levels only")
    # Validate the coordinate in ITS storage dtype before promoting it.
    # WB stores sigma in fp32: recomputing its rounded midpoints in fp64
    # tests a different coordinate and rejects otherwise identical levels.
    # Preserve all input level/thickness values; do not reconstruct geometry.
    hsg_native = np.asarray(sigma_coord.sigma_half)
    fsg_native = np.asarray(sigma_coord.sigma_full)
    dhs_native = np.asarray(sigma_coord.dsigma)
    if not np.allclose(fsg_native, 0.5 * (hsg_native[1:] + hsg_native[:-1]), rtol=0, atol=1e-12):
        raise ValueError("SPEEDY full levels are the layer midpoints; build "
                         "the coordinate with speedy_sigma_coordinate()")
    if not np.allclose(dhs_native, np.diff(hsg_native), rtol=0, atol=1e-12):
        raise ValueError("SPEEDY layer thicknesses must match the sigma interfaces")
    hsg = hsg_native.astype(np.float64)
    fsg = fsg_native.astype(np.float64)
    if abs(hsg[-1] - 1.0) > 1e-12 or abs(hsg[0]) > 0.5:
        raise ValueError("SPEEDY sigma half levels must end at 1")
    dhs = dhs_native.astype(np.float64)
    kx = fsg.size
    rgas, akap = cfg.rgas, cfg.akap
    tref = np.asarray(speedy_reference_temperature(fsg, cfg))
    xgeop1 = rgas * np.log(hsg[1:] / fsg)
    xgeop2 = np.zeros(kx)
    xgeop2[1:] = rgas * np.log(fsg[1:] / hsg[1:-1])
    corf = np.zeros(kx)
    for k in range(1, kx - 1):
        corf[k] = (xgeop1[k] * 0.5 * np.log(hsg[k + 1] / fsg[k])
                   / np.log(fsg[k + 1] / fsg[k - 1]))
    rgam = rgas * cfg.gamma / (1000.0 * cfg.grav)
    tcorv = fsg ** rgam
    tcorv[0] = 0.0
    f64 = partial(jnp.asarray, dtype=jnp.float64)
    ops_v = (f64(dhs), f64(fsg), f64(tref), akap)
    C = jax.jacfwd(lambda d: speedy_linear_T_tendency(d, ops_v))(
        jnp.zeros(kx, jnp.float64))
    base = SpeedyOperators(
        hsg=f64(hsg), fsg=f64(fsg), dhs=f64(dhs), tref=f64(tref),
        xgeop1=f64(xgeop1), xgeop2=f64(xgeop2), corf=f64(corf),
        tcorv=f64(tcorv), C=C, XD=jnp.zeros((kx, kx)),
        dmp=None, dmpd=None, dmps=None, eig=None, eig_l=None, zonal=None,
        ls=None, sdrag=0.0)
    XD = jax.jacfwd(lambda t: speedy_geopotential(
        t, jnp.zeros(()), base, cfg))(jnp.zeros(kx, jnp.float64))
    ls = np.asarray(grid.ls)
    ntr = grid.n_max
    elap = ls * (ls + 1.0) / float(ntr * (ntr + 1))
    a = float(grid.radius)
    l_all = np.arange(grid.n_max + 1, dtype=np.float64)
    if cfg.pe_smoothing is None:
        dmp = elap ** cfg.npowhd / (cfg.thd * 3600.0)
        dmpd = elap ** cfg.npowhd / (cfg.thdd * 3600.0)
    else:
        dmp = dmpd = pe_smoothing_rate(grid, cfg.pe_smoothing)
    ops = base._replace(
        XD=XD,
        dmp=f64(dmp),
        dmpd=f64(dmpd),
        dmps=f64(elap / (cfg.thds * 3600.0)),
        eig=f64(ls * (ls + 1.0) / a ** 2),
        eig_l=f64(l_all * (l_all + 1.0) / a ** 2),
        zonal=f64(np.asarray(grid.ms) == 0),
        ls=jnp.asarray(ls))
    run = grid.Pnm.dtype
    return jax.tree.map(
        lambda x: x.astype(run) if jnp.issubdtype(x.dtype, jnp.floating) else x,
        ops._replace(sdrag=None))._replace(
            sdrag=1.0 / (cfg.tdrs * 3600.0),
            sigma=sigma_coord,
            fv=gaussian_fv_metrics(grid, cfg.tracer_cell_width),
            ms=jnp.asarray(grid.ms))


#: ``a @ b`` in full precision: GPUs from Ampere on compute a plain fp32 product
#: in TF32 (10-bit mantissa)
_product = partial(jnp.matmul, precision="highest")


def _real_matmul_right(x: jax.Array, mat_real: jax.Array) -> jax.Array:
    """Multiply ``x @ mat_real`` with real/imag split when ``x`` is complex."""
    if jnp.iscomplexobj(x):
        rdt = jnp.result_type(x.real.dtype, mat_real.dtype)
        m = mat_real.astype(rdt)
        return jax.lax.complex(
            _product(x.real.astype(rdt), m),
            _product(x.imag.astype(rdt), m),
        )
    return _product(x, mat_real)


def _solve_speedy_grouped(
    Ainv: jax.Array,
    yf: jax.Array,
    ls: jax.Array,
    ms: jax.Array | None,
) -> jax.Array:
    """Apply per-degree inverse ``Ainv[l]`` via grouped-by-l batched GEMM.

    Avoids gathering ``Ainv`` to ``(n_sh, kx, kx)`` on every step while
    preserving ``yf.dtype`` (matching the original ``Ainv[ls].astype(yf.dtype)``).
    For ``complex128`` with real ``Ainv``, splits real/imag into one real GEMM
    (halving FLOPs); for ``complex64`` or complex ``Ainv``, uses a grouped
    complex einsum to preserve exact fp32 rounding order and complex support.
    Falls back to the gathered einsum if ``ms`` is omitted.
    """
    if ms is None:
        return jnp.einsum("sij,sj->si", Ainv[ls].astype(yf.dtype), yf,
                          precision="highest")
    n_deg = Ainv.shape[0]
    kx = yf.shape[-1]
    if (
        jnp.iscomplexobj(yf)
        and (not jnp.iscomplexobj(Ainv))
        and yf.dtype == jnp.complex128
    ):
        rdt = yf.real.dtype
        inv = Ainv.astype(rdt)
        buf = jnp.zeros((n_deg, n_deg, 2, kx), dtype=rdt)
        buf = buf.at[ls, ms, 0, :].set(yf.real)
        buf = buf.at[ls, ms, 1, :].set(yf.imag)
        out = jnp.einsum("lij,lmrj->lmri", inv, buf, precision="highest")
        return jax.lax.complex(out[ls, ms, 0, :], out[ls, ms, 1, :])
    buf = jnp.zeros((n_deg, n_deg, kx), dtype=yf.dtype)
    buf = buf.at[ls, ms, :].set(yf)
    out = jnp.einsum("lij,lmj->lmi", Ainv.astype(yf.dtype), buf,
                     precision="highest")
    return out[ls, ms, :]


def speedy_implicit_matrices(ops: SpeedyOperators, cfg: SpeedyDycoreConfig,
                             dt: float):
    """Inverse implicit matrices ``(I + xi^2 l(l+1)/a^2 (R tref dhs^T - XD C))^-1``
    per total wavenumber l (``xi = alph * dt``, ``dt`` the step length:
    ``dt/2``, ``dt`` in the startup, ``2 dt`` in the leapfrog)."""
    xi = cfg.alph * dt
    kx = ops.fsg.shape[0]
    G = cfg.rgas * jnp.outer(ops.tref, ops.dhs) - _product(ops.XD, ops.C)
    A = (jnp.eye(kx)[None] + (xi * xi) * ops.eig_l[:, None, None] * G[None])
    return jnp.linalg.inv(A).astype(ops.fsg.dtype)


def speedy_implicit_terms(divdt, tdt, psdt, ops: SpeedyOperators,
                          cfg: SpeedyDycoreConfig, dt: float, Ainv=None):
    """SPEEDY implicit correction of the explicit spectral tendencies
    (``alph`` weighting of the linear terms at the new level): solve for the
    divergence tendency, then update ``ln p_s`` and T consistently.  The
    l = 0 divergence tendency is zero."""
    xi = cfg.alph * dt
    if Ainv is None:
        Ainv = speedy_implicit_matrices(ops, cfg, dt)
    ye = _real_matmul_right(tdt, ops.XD.T) + (cfg.rgas * ops.tref)[None, :] * psdt[:, None]
    yf = divdt + (xi * ops.eig)[:, None] * ye
    div_new = _solve_speedy_grouped(Ainv, yf, ops.ls, ops.ms)
    div_new = jnp.where((ops.ls == 0)[:, None], 0.0, div_new)
    psdt = psdt - xi * _real_matmul_right(div_new, ops.dhs)
    tdt = tdt + xi * _real_matmul_right(div_new, ops.C.T)
    return div_new, tdt, psdt


# =============================================================================
# Tendencies
# =============================================================================

def speedy_density_temperature_increment(T, tracers, condensate=None):
    """``T_rho - T`` [K] on the grid, through the SHARED
    :func:`legoesm.atmosphere.dynamics.gcm.primitive_eq_generic.moist_density_temperature`
    (``legoesm.thermo.density_temperature``:
    ``T (1 + (R_v/R_d - 1) q_v - q_cond)``, q_cond = the condensate species
    of :data:`legoesm.core.conservation.CONDENSATE_TRACERS` present), the
    form the spectral PE and the generic PE use.  ``None`` for a state
    without tracers (the dry path, untouched).  With every water species
    exactly 0 the increment is exactly 0.

    LEGOESM DEPARTURE from SPEEDY (project rule: moisture always enters
    buoyancy in every dycore): SPEEDY integrates the hydrostatic equation and
    the ``R T' grad ln p_s`` pressure gradient with the dry T; this dycore
    uses T_rho in both.  The thermodynamic equation, the semi-implicit
    reference (Tref) and the diffusion keep T."""
    if not tracers:
        return None
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        moist_density_temperature)
    return moist_density_temperature(T, tracers, condensate) - T


def _with_mass(mass, grid, *states):
    """Each state with its n = 0 ln p_s coefficient diagnosed from ``mass``."""
    if len(states) <= 1:
        return tuple(st._replace(lnps_hat=st.lnps_hat.replace(
            data=speedy_lnps_with_mass(st.lnps_hat.data, mass, grid)))
            for st in states)
    y00 = grid.Pnm[0, 0].astype(jnp.float64)
    shapes = [st.lnps_hat.data.at[0].set(0.0) for st in states]
    q0 = jnp.sum(
        grid.grid_area[..., None] * jnp.exp(sh_synthesis_3d(
            grid, jnp.stack([s.astype(jnp.complex128) for s in shapes], axis=-1),
        )),
        axis=(0, 1),
    )
    firsts = [
        s.at[0].set((jnp.log(mass / q0[i]) / y00).astype(s.dtype))
        for i, s in enumerate(shapes)
    ]
    q1 = jnp.sum(
        grid.grid_area[..., None] * jnp.exp(sh_synthesis_3d(
            grid, jnp.stack([f.astype(jnp.complex128) for f in firsts], axis=-1),
        )),
        axis=(0, 1),
    )
    return tuple(
        st._replace(lnps_hat=st.lnps_hat.replace(
            data=f.at[0].add((jnp.log(mass / q1[i]) / y00).astype(f.dtype)),
        ))
        for i, (st, f) in enumerate(zip(states, firsts))
    )


def _forced_integrals(state, new, grid, ops, cfg, dt, *,
                      base_integrals=None, state_ps_dphis=None):
    """The :func:`integrals` one ``dt`` after ``state`` (level n with its physics),
    where the integrator arrived at ``new`` (before the time filter, whose second
    half pulls a steadily growing wind back): the dynamics keep mass and energy,
    and the mountain torque ``-int p_s dphi_s/dlon dA`` turns the air, at the mean
    of its rates at both ends."""
    mass, energy, spin = (
        base_integrals if base_integrals is not None
        else integrals(state, grid, ops.sigma, cfg.rgas / cfg.akap)
    )
    if state_ps_dphis is not None and (state.phis_hat.data is new.phis_hat.data):
        ps0, dphis0 = state_ps_dphis
        ps1 = _surface_pressure(new, grid)
        dphis1 = dphis0
    else:
        im_phis0 = (
            (1j * grid.ms).astype(
                jnp.result_type(state.phis_hat.data.dtype, jnp.complex64),
            ) * state.phis_hat.data
        )
        if state.phis_hat.data is new.phis_hat.data:
            syn = sh_synthesis_3d(
                grid,
                jnp.stack([state.lnps_hat.data, new.lnps_hat.data, im_phis0], axis=-1),
            )
            ps0, ps1 = jnp.exp(syn[..., 0]), jnp.exp(syn[..., 1])
            dphis0 = dphis1 = syn[..., 2]
        else:
            im_phis1 = (
                (1j * grid.ms).astype(
                    jnp.result_type(new.phis_hat.data.dtype, jnp.complex64),
                ) * new.phis_hat.data
            )
            syn = sh_synthesis_3d(
                grid,
                jnp.stack(
                    [state.lnps_hat.data, new.lnps_hat.data, im_phis0, im_phis1],
                    axis=-1,
                ),
            )
            ps0, ps1 = jnp.exp(syn[..., 0]), jnp.exp(syn[..., 1])
            dphis0, dphis1 = syn[..., 2], syn[..., 3]
    spin = (
        spin
        + 0.5 * dt * mountain_torque(state.phis_hat.data, ps0, grid, dphis_dlon=dphis0)
        + 0.5 * dt * mountain_torque(new.phis_hat.data, ps1, grid, dphis_dlon=dphis1)
    )
    return mass, energy, spin


def _physics_mass_gain(S, grid, ops, dt):
    """The quadrature-mass gain ``dt int S_col dA / sum(dsigma)`` [Pa m^2] of
    the physics air source ``S`` (layers, [Pa/s]): the modelled air
    ``p_s sum(dsigma)`` gains ``dt int S_col`` -- the SAME ``S`` and global
    target as :func:`speedy_physics_lnps_increment`.  A non-positive target
    mass needs ``sum_cols area (air + dt S_col) <= 0``, so some column has
    ``air + dt S_col <= 0``: that increment's ``air_deficit`` is then > 0
    (the step is refused by ``step()``, reported to traced callers)."""
    return dt * jnp.sum(grid.grid_area * jnp.sum(S, axis=-1)) / jnp.sum(ops.dhs)


def _post_source_mass(m, S, grid, ops, dt, air_def):
    """``(target, deficit)``: the post-source quadrature mass the diagnosis
    is handed and the air deficit [Pa] with the TARGET itself checked too
    (round-off near total air removal could pass every column check yet
    leave a target <= 0): a non-positive target reports ``tiny - target /
    area`` (> 0; -inf gives +inf), NaN or +inf (an overflowing global sum)
    gives NaN; both are refused by ``step()`` and reported to traced callers
    as any other infeasible sink (``jnp.maximum`` propagates NaN)."""
    target = m + _physics_mass_gain(S, grid, ops, dt)
    ok = jnp.isfinite(target) & (target > 0)
    bad = jnp.where(ok, 0.0, jnp.where(
        target <= 0, jnp.finfo(target.dtype).tiny - target / jnp.sum(grid.grid_area),
        jnp.nan))
    return target, jnp.maximum(air_def, bad)


class _Tend(NamedTuple):
    vor: jax.Array
    div: jax.Array
    T: jax.Array
    lnps: jax.Array


def _tr_data(x):
    return getattr(x, "data", x)


def _surface_pressure(state, grid):
    return jnp.exp(sh_synthesis(grid, state.lnps_hat.data))


def speedy_tracer_mass(state, grid, dsigma) -> dict:
    """Grid tracer masses ``W_k = p_s dsigma_k q_k`` [Pa] (n_lat, n_lon, nlev)
    of every tracer of ``state`` (``{}`` for a dry state)."""
    if not state.tracers:
        return {}
    ps = _surface_pressure(state, grid)[..., None] * jnp.asarray(dsigma)
    ps = ps.astype(jnp.float64)
    return {k: ps * _tr_data(v) for k, v in sorted(state.tracers.items())}


def _with_tracer_mass(state, W: dict, grid, dsigma):
    """Grid tracers ``q = W / (p_s dsigma)`` on ``state``'s own p_s."""
    if not W:
        return state
    air = _surface_pressure(state, grid)[..., None] * jnp.asarray(dsigma)
    new = {}
    for k, v in state.tracers.items():
        q = (W[k] / air).astype(_tr_data(v).dtype)
        new[k] = v.replace(data=q) if hasattr(v, "replace") else q
    return state._replace(tracers=new)


def speedy_sigma_dot(dhs, puv, div, dmean):
    """SPEEDY's half-level ``sigdt`` (sigma-dot) and ``sigm`` (its p_s-advection
    part), (..., kx+1): ``sigdt(1) = sigdt(kx+1) = 0`` and
    ``sigdt(k+1) = sigdt(k) - dhs(k) (puv(k) + div(k) - dmean)`` for k = 1..kx-1
    only (speedy.f90 ``get_grid_point_tendencies``).  The surface value is
    ZERO, not the column sum, which is ``-(1 - sum(dhs)) (...)`` = -0.02 (...)
    at L7 (top at sigma = 0.02)."""
    zero = jnp.zeros_like(dmean)[..., None]
    sigdt = jnp.concatenate([zero, -jnp.cumsum(
        dhs[:-1] * (puv + div - dmean[..., None])[..., :-1], axis=-1), zero],
        axis=-1)
    sigm = jnp.concatenate([zero, -jnp.cumsum(dhs[:-1] * puv[..., :-1], axis=-1),
                            zero], axis=-1)
    return sigdt, sigm


def speedy_explicit_tendencies(state_nl: SpectralHydrostaticState,
                               state_lin: SpectralHydrostaticState,
                               grid: GaussianGrid, ops: SpeedyOperators,
                               cfg: SpeedyDycoreConfig, *,
                               return_nl_integrals: bool = False):
    """SPEEDY ``get_tendencies`` before the implicit correction: grid-point
    (nonlinear) tendencies of ``state_nl`` (level n) + spectral (linear)
    tendencies of ``state_lin`` (level n-1)."""
    rgas, akap = cfg.rgas, cfg.akap
    dhs, tref = ops.dhs, ops.tref
    vor_h, div_h, T_h = (state_nl.vor_hat.data, state_nl.div_hat.data,
                         state_nl.T_hat.data)
    kx = T_h.shape[-1]
    # Reuse state_nl's winds and p_s to compute integrals(state_nl) with zero
    # extra SH transforms on pure-fp64 grids/states.
    _want_nl_int = (
        return_nl_integrals
        and grid.Pnm.dtype == jnp.float64
        and grid.ilap.dtype == jnp.float64
        and all(
            x.dtype == jnp.complex128
            for x in (vor_h, div_h, T_h, state_nl.lnps_hat.data, state_nl.phis_hat.data)
        )
    )
    # --- grid fields at level n (ONE shared-IRFFT synthesis for winds + vor/div/T + grad lnps) ---
    im_lnps = (
        (1j * grid.ms).astype(
            jnp.result_type(state_nl.lnps_hat.data.dtype, jnp.complex64),
        ) * state_nl.lnps_hat.data
    )
    pnm_list = [vor_h, div_h, T_h, im_lnps[:, jnp.newaxis]]
    if _want_nl_int:
        im_phis = (1j * grid.ms).astype(jnp.complex128) * state_nl.phis_hat.data
        pnm_list.extend([state_nl.lnps_hat.data[:, jnp.newaxis], im_phis[:, jnp.newaxis]])
    u_cos, v_cos, sp_g, sh_g = sh_synthesis_uv_and_scalars_3d(
        grid, vor_h, div_h,
        scalars_pnm=jnp.concatenate(pnm_list, axis=-1),
        scalars_hnm=state_nl.lnps_hat.data[:, jnp.newaxis],
    )
    vor, div, T = sp_g[..., :kx], sp_g[..., kx:2 * kx], sp_g[..., 2 * kx:3 * kx]
    cos3 = grid.cos_lat[:, None, None]
    u, v = u_cos / cos3, v_cos / cos3
    absvor = vor + grid.f[..., None]
    a_cos_grad = grid.radius * jnp.clip(grid.cos_lat[:, None], 1.0e-6, None)
    px = sp_g[..., 3 * kx] / a_cos_grad
    py = -sh_g[..., 0] / a_cos_grad
    p_s_nl = jnp.exp(sp_g[..., 3 * kx + 1]) if _want_nl_int else None
    dphis_dlon_nl = sp_g[..., 3 * kx + 2] if _want_nl_int else None
    umean = jnp.sum(u * dhs, -1)
    vmean = jnp.sum(v * dhs, -1)
    dmean = jnp.sum(div * dhs, -1)
    psdt_g = -umean * px - vmean * py
    puv = (u - umean[..., None]) * px[..., None] + (v - vmean[..., None]) * py[..., None]
    sigdt, sigm = speedy_sigma_dot(dhs, puv, div, dmean)
    Tp = T - tref
    # Buoyancy (pressure-gradient) temperature: T_rho = T_v - T q_cond when
    # the state carries water (legoESM departure from SPEEDY's dry T, see
    # speedy_density_temperature_increment); exactly Tp for a dry state.
    dT_rho = speedy_density_temperature_increment(T, state_nl.tracers, cfg.condensate_species)
    Tp_pgf = Tp if dT_rho is None else Tp + dT_rho.astype(Tp.dtype)
    utend = (v * absvor - Tp_pgf * rgas * px[..., None]
             - _layer_sum(_half_level_terms(sigdt, u), dhs))
    vtend = (-u * absvor - Tp_pgf * rgas * py[..., None]
             - _layer_sum(_half_level_terms(sigdt, v), dhs))
    temp = (_half_level_terms(sigdt, Tp)
            + _half_level_terms(sigm, jnp.broadcast_to(tref, Tp.shape)))
    fsgr = akap / (2.0 * ops.fsg)
    ttend = (Tp * div - _layer_sum(temp, dhs)
             + fsgr * Tp * (sigdt[..., 1:] + sigdt[..., :-1])
             + fsgr * tref * (sigm[..., 1:] + sigm[..., :-1])
             + akap * (T * puv - Tp * dmean[..., None]))
    if dT_rho is not None and cfg.closes_budgets:
        ttend = ttend + dT_rho * (fsgr * (sigdt[..., 1:] + sigdt[..., :-1])
                                  + akap * (puv - dmean[..., None]))
    # --- to spectral (ONE shared-rfft multi-weight analysis; skips wasted curl(-u*Tp, -v*Tp)) ---
    ke = 0.5 * (u * u + v * v)
    plain_parts = [ke, ttend, psdt_g[..., jnp.newaxis]]
    if _want_nl_int:
        plain_parts.append(p_s_nl[..., jnp.newaxis])
    plain_hat, oc2_Tp, (oc2_uv, dmu_uv), dmu_Tp = sh_analysis_multi_3d(
        grid,
        plain=jnp.concatenate(plain_parts, axis=-1),
        oc2=(-u * Tp) * cos3,
        oc2_dmu=jnp.concatenate([utend * cos3, vtend * cos3], axis=-1),
        dmu=(-v * Tp) * cos3,
    )
    a = grid.radius
    im_over_a = (1j * grid.ms.astype(grid.Pnm.dtype) / a)[:, None]
    one_over_a = 1.0 / a
    vordt = im_over_a * oc2_uv[:, kx:] + one_over_a * dmu_uv[:, :kx]
    ke_h, ttend_h = plain_hat[:, :kx], plain_hat[:, kx:2 * kx]
    divdt = (
        im_over_a * oc2_uv[:, :kx]
        - one_over_a * dmu_uv[:, kx:]
        - grid.lap[:, None] * ke_h
    )
    flux_div = im_over_a * oc2_Tp - one_over_a * dmu_Tp
    tdt = flux_div + ttend_h
    psdt = plain_hat[:, 2 * kx]
    nl_info = None
    if _want_nl_int:
        ps_hat_nl = plain_hat[:, 2 * kx + 1].astype(jnp.complex128)
        c_p = rgas / akap
        dp_nl = p_s_nl[..., None] * ops.sigma.dsigma.astype(p_s_nl.dtype)
        twice = jnp.where(grid.ms == 0, 1.0, 2.0)
        a2 = a * a
        ps_inner = a2 * jnp.sum(
            twice[:, None] * jnp.real(jnp.conj(ps_hat_nl)[:, None] * T_h), axis=0,
        )
        thermal_and_phis = (
            c_p * jnp.sum(ops.sigma.dsigma * ps_inner)
            + a2 * jnp.sum(
                twice * jnp.real(jnp.conj(ps_hat_nl) * state_nl.phis_hat.data),
            )
        )
        ke_energy = jnp.sum(grid.grid_area * jnp.sum(dp_nl * ke, axis=-1))
        arm = a * cos3
        planet = grid.omega * arm[..., 0] ** 2 * (jnp.sum(dp_nl, axis=-1) - constants.p_ref)
        air_nl = grid.grid_area[..., None] * dp_nl
        wind_sum = jnp.sum(air_nl * arm * u)
        mass_nl = jnp.sum(grid.grid_area * p_s_nl)
        planet_sum = jnp.sum(grid.grid_area * planet)
        nl_info = (
            (mass_nl, thermal_and_phis + ke_energy, wind_sum + planet_sum),
            (p_s_nl, dphis_dlon_nl),
        )
    # --- linear terms at level n-1 ---
    div_l = state_lin.div_hat.data
    dmeanc = _real_matmul_right(div_l, dhs)
    psdt = psdt - dmeanc
    if cfg.speedy_mean_lnps_invariant:   # faithful SPEEDY: psdt(1,1) = 0
        psdt = jnp.where(ops.ls == 0, 0.0, psdt)
    tdt = tdt + speedy_linear_T_tendency(div_l, (dhs, ops.fsg, tref, akap))
    T_geo = state_lin.T_hat.data
    if state_lin.tracers:   # hydrostatic integral of T_rho (moist departure)
        dT_lin = speedy_density_temperature_increment(
            sh_synthesis_3d(grid, T_geo), state_lin.tracers, cfg.condensate_species)
        T_geo = T_geo + sh_analysis_3d(grid, dT_lin).astype(T_geo.dtype)
    phi = speedy_geopotential(T_geo, state_lin.phis_hat.data,
                              ops, cfg, zonal=ops.zonal)
    divdt = divdt - grid.lap[:, None] * (
        phi + rgas * tref * state_lin.lnps_hat.data[:, None])
    tend_out = _Tend(vordt, divdt, tdt, psdt)
    return (tend_out, nl_info) if return_nl_integrals else tend_out


def speedy_diffuse(tend: _Tend, state_lin: SpectralHydrostaticState,
                   ops: SpeedyOperators, cfg: SpeedyDycoreConfig,
                   dt: float, grid: GaussianGrid | None = None) -> _Tend:
    """SPEEDY horizontal diffusion of the tendencies against the ``n-1``
    fields, backward-implicit over the step ``dt``: del^(2 npowhd) on all
    levels; the zonal-mean drag on vor/div and the del^2 on vor/div/T of the
    top ``strat_diffusion_levels`` levels."""
    def hordif(fdt, field, dmp):
        return (fdt - dmp[:, None] * field) / (1.0 + dmp[:, None] * dt)

    vor_l, div_l = state_lin.vor_hat.data, state_lin.div_hat.data
    ctmp = state_lin.T_hat.data
    if cfg.orographic_T_diffusion_correction:
        tcorh = (cfg.gamma / (1000.0 * cfg.grav)) * state_lin.phis_hat.data
        ctmp = ctmp + tcorh[:, None] * ops.tcorv[None, :]
    vordt = hordif(tend.vor, vor_l, ops.dmp)
    divdt = hordif(tend.div, div_l, ops.dmpd)
    tdt = hordif(tend.T, ctmp, ops.dmp)
    # zonal-mean drag, top level
    zon = ops.zonal * ops.sdrag
    vordt = vordt.at[:, 0].add(-zon * vor_l[:, 0])
    divdt = divdt.at[:, 0].add(-zon * div_l[:, 0])
    kx = vor_l.shape[-1]
    ns = kx if cfg.strat_diffusion_levels is None else int(cfg.strat_diffusion_levels)
    if ns > 0:
        sl = slice(0, ns)
        vordt = vordt.at[:, sl].set(hordif(vordt[:, sl], vor_l[:, sl], ops.dmps))
        divdt = divdt.at[:, sl].set(hordif(divdt[:, sl], div_l[:, sl], ops.dmps))
        tdt = tdt.at[:, sl].set(hordif(tdt[:, sl], ctmp[:, sl], ops.dmps))
    return _Tend(vordt, divdt, tdt, tend.lnps)


def _check_alph(cfg: SpeedyDycoreConfig) -> None:
    """0 < alph < 0.5: SPEEDY v41 runs it implicit (explicit only at
    alph == 0), speedy.f90 explicit (alph < 0.5) -- the references
    disagree, so it is refused (static config check)."""
    if not (cfg.alph == 0.0 or 0.5 <= cfg.alph <= 1.0):
        raise ValueError(f"alph must be 0 or in [0.5, 1], got {cfg.alph!r}")
    cfg.mass_diagnostic_n0   # refuses a conflicting n = 0 choice


def speedy_step_tendency(state_nl, state_lin, grid, ops, cfg, dt, *,
                         Ainv=None, return_nl_integrals: bool = False):
    """SPEEDY's dynamics tendency of one step of length ``dt`` (SPEEDY ``step``
    without the time integration): explicit dynamics, implicit correction,
    horizontal diffusion.  Physics is already in both levels
    (:func:`_physics_first`).  ``grid``, ``ops`` and
    ``cfg`` are static: close over them (or mark them static) under
    ``jax.jit`` -- the config drives Python branches."""
    _check_alph(cfg)
    # alph = 0: explicit gravity waves, linear terms at level n (SPEEDY
    # ``get_spectral_tendencies(..., j2)``); else at n-1 + implicit solve.
    exp_out = speedy_explicit_tendencies(
        state_nl, state_nl if cfg.alph == 0 else state_lin, grid, ops, cfg,
        return_nl_integrals=return_nl_integrals,
    )
    if return_nl_integrals:
        t, nl_info = exp_out
    else:
        t, nl_info = exp_out, None
    if cfg.alph > 0:
        div, tdt, psdt = speedy_implicit_terms(
            t.div, t.T, t.lnps, ops, cfg, dt, Ainv=Ainv,
        )
        t = _Tend(t.vor, div, tdt, psdt)
    damped = speedy_diffuse(t, state_lin, ops, cfg, dt, grid)
    if not cfg.closes_budgets:
        return (damped, nl_info) if return_nl_integrals else damped
    end = _advance(state_lin, damped, dt)
    # Share ``end.lnps_hat`` (damped.lnps is t.lnps) so return_damping_loss
    # uses its exact same_lnps fast path (halving ps transforms).
    pre = end._replace(
        vor_hat=state_lin.vor_hat.replace(data=state_lin.vor_hat.data + dt * t.vor),
        div_hat=state_lin.div_hat.replace(data=state_lin.div_hat.data + dt * t.div),
        T_hat=state_lin.T_hat.replace(data=state_lin.T_hat.data + dt * t.T),
    )
    kept = return_damping_loss(pre, end, grid, ops.sigma, cfg.rgas / cfg.akap)
    out = damped._replace(
        vor=damped.vor + (kept.vor_hat.data - end.vor_hat.data) / dt,
        T=damped.T + (kept.T_hat.data - end.T_hat.data) / dt)
    return (out, nl_info) if return_nl_integrals else out


def _advance(state_lin, tend: _Tend, dt, grid=None):
    """``F_new = F(n-1) + dt * tendency`` on the prognostic spectral fields
    (the tracers are advanced separately by :func:`speedy_tracer_step`)."""
    return state_lin._replace(
        vor_hat=state_lin.vor_hat.replace(data=state_lin.vor_hat.data + dt * tend.vor),
        div_hat=state_lin.div_hat.replace(data=state_lin.div_hat.data + dt * tend.div),
        T_hat=state_lin.T_hat.replace(data=state_lin.T_hat.data + dt * tend.T),
        lnps_hat=state_lin.lnps_hat.replace(data=state_lin.lnps_hat.data + dt * tend.lnps),
    )


def _prognostic(state):
    """The prognostic leaves the RAW filter acts on (phis_hat is static)."""
    return (state.vor_hat.data, state.div_hat.data, state.T_hat.data,
            state.lnps_hat.data)


def _with_prognostic(state, leaves):
    vor, div, T, lnps = leaves
    return state._replace(vor_hat=state.vor_hat.replace(data=vor),
                          div_hat=state.div_hat.replace(data=div),
                          T_hat=state.T_hat.replace(data=T),
                          lnps_hat=state.lnps_hat.replace(data=lnps))


def _grid_winds(state, grid):
    u_cos, v_cos = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
    c = grid.cos_lat[:, None, None]
    return u_cos / c, v_cos / c


def speedy_physics_air_sources(physics_tend, lag, grid, ops,
                               condensate_species=CONDENSATE_TRACERS):
    """The physics' mass sources of one step, evaluated at ``lag``: per-tracer
    ``p_s(lag) dsigma dq/dt`` [Pa/s] (dict), the layer air source ``S`` [Pa/s]
    (the WATER species' sum plus the explicit ln p_s source) and that explicit
    part ``S_expl = p_s(lag) dsigma dlnps/dt`` (air of the local
    composition).  ``(None, None, None)`` without physics."""
    if physics_tend is None:
        return None, None, None
    ps_l = _surface_pressure(lag, grid)[..., None] * ops.dhs
    src = {k: ps_l * _tr_data(v) for k, v in (physics_tend.tracers or {}).items()}
    S_expl = ps_l * sh_synthesis(grid, physics_tend.lnps_hat.data)[..., None]
    water = [src[k] for k in ("q_v",) + tuple(condensate_species) if k in src]
    S = (sum(water) + S_expl) if water else S_expl
    return src, S, S_expl


def speedy_physics_lnps_increment(base, S, grid, ops, dt):
    """``(d_hat, air_deficit)``: the spectral ln p_s increment that adds the
    physics air source ``S`` (layers, [Pa/s]) over ``dt`` to the MODELLED air
    ``p_s sum(dsigma)`` of the level ``base``, applied ONCE per step to both
    leapfrog levels (split, before the dynamics); and the largest amount
    [Pa] by which a column sink exceeds the column's modelled air (> 0 or NaN
    = infeasible, the increment is then undefined and ``step()`` refuses it).

    legoESM departure (SPEEDY's physics has no p_s source): applying it as a
    leapfrog tendency lets SPEEDY's sequential RAW filter damp it (a constant
    source grows p_s by 0.9884 of itself per step at rob 0.05 / wil 0.53),
    while the FV tracer step adds the full ``dt S``, so water and dry air
    would both leak through the transport's surface flux.  Here the grid
    increment ``ln(1 + dt S_col / (p_s sum(dsigma)))`` is truncated
    spectrally and its l = 0 coefficient is shifted so the GLOBAL
    (Gaussian-quadrature) increment of the modelled air ``p_s sum(dsigma)``
    of ``base`` is exactly ``dt int S_col dA``; the local truncation residual
    is moved by the transport's consistent horizontal fluxes (tracer-mass
    conserving).  ``sum(dsigma)`` is 1 at L5/L8 and 0.98 at L7 (top at
    sigma = 0.02): there the layer air the tracer step carries is
    ``p_s dsigma_k`` and ``p_s`` moves by ``S_col / 0.98``."""
    ps = _surface_pressure(base, grid)
    col = jnp.sum(S, axis=-1)
    air = ps * jnp.sum(ops.dhs)                  # modelled column air [Pa]
    margin = air + dt * col                      # column air after the source
    # NaN-propagating: margin > 0 is False for NaN -> NaN deficit
    air_deficit = jnp.max(jnp.where(margin > 0, 0.0,
                                    jnp.finfo(margin.dtype).tiny - margin))
    hat = sh_analysis(grid, jnp.log1p(dt * col / air))
    y = sh_synthesis(grid, hat)
    a = ops.fv.area[:, None]
    c = jnp.log((jnp.sum(a * air) + dt * jnp.sum(a * col))
                / jnp.sum(a * air * jnp.exp(y)))
    # an l = 0 coefficient sqrt(4 pi) synthesises to 1 (orthonormal SH)
    return hat.at[0].add((c * jnp.sqrt(4.0 * jnp.pi)).astype(hat.dtype)), air_deficit


def _add_lnps(state, d_hat):
    return state._replace(lnps_hat=state.lnps_hat.replace(
        data=state.lnps_hat.data + d_hat))


def _add_physics(ph, seen, ps_new, grid, ops, cfg, dt, *states):
    """``states`` (both leapfrog levels) plus the same physics increment of
    vorticity, divergence and temperature over ``dt``; the mixing ratios get it
    too, for the buoyancy only (the transported masses get their source in
    :func:`speedy_tracer_step`; on the older level a sink can exceed the little
    condensate there and leave a slightly negative ratio).

    legoESM departure: SPEEDY adds the physics of level n-1 inside the ``2 dt``
    leapfrog tendency, where its filter damps it (measured T21 L8: 1.1 % of a
    steady heating lost at rob 0.05, 4.4 % at 0.2; 27 % / 11 % of a heating
    that alternates every step).

    The physics computed its rates for the layer mass at ``p_s(seen)``; level n
    after the physics air source holds ``ps_new``.  The grid increments are
    scaled by the ratio, and each layer's l = 0 temperature coefficient is
    shifted so that ``int p_s dT dA`` of that level is ``dt int p_s(seen)
    (dT/dt) dA`` to round-off (unscaled: -0.011 W/m2 with CAM6 physics at T63).
    The wind impulse ``int p_s(seen) (du/dt)`` closes to the spectral truncation
    of the scaled increment.  Air added or removed by the physics takes the heat
    content and momentum of the level's own T and wind; no separate source is
    budgeted for it.

    Forward Euler in the physics: a linear damping k multiplies the anomaly by
    ``1 - k dt p_s(seen)/ps_new``.  ``k dt <= 1`` is stable where the wind
    turns the wave by up to 0.8 per step (docs/speedy_dycore.md), an
    overshooting ``k dt`` up to 2 only where it hardly turns it."""
    unknown = set(ph.tracers or {}) - set(states[0].tracers or {})
    if unknown:
        raise ValueError(
            f"physics returned tendencies for tracers {sorted(unknown)} the "
            f"state does not carry; declare them in the initial state")
    ps0 = _surface_pressure(seen, grid)
    dps = ((ps0 - ps_new) / ps_new)[..., None]          # p_s(seen)/p_s(new) - 1
    kx = ph.T_hat.data.shape[-1]
    u_cos, v_cos, sp_ph, _ = sh_synthesis_uv_and_scalars_3d(
        grid, ph.vor_hat.data, ph.div_hat.data,
        scalars_pnm=jnp.concatenate(
            [ph.T_hat.data, ph.lnps_hat.data[:, jnp.newaxis]], axis=-1,
        ),
    )
    T = sp_ph[..., :kx]
    ph_lnps_g = sp_ph[..., kx]
    d_T, _, (oc2_uv, dmu_uv), _ = sh_analysis_multi_3d(
        grid,
        plain=T * dps,
        oc2_dmu=jnp.concatenate([u_cos * dps, v_cos * dps], axis=-1),
    )
    T_hat = ph.T_hat.data + d_T
    a = grid.grid_area[..., None]
    miss = jnp.sum(a * (ps0[..., None] * T
                        - ps_new[..., None] * sh_synthesis_3d(grid, T_hat)), axis=(0, 1))
    # an l = 0 coefficient sqrt(4 pi) synthesises to 1 (orthonormal SH)
    T_hat = T_hat.at[0].add((miss / jnp.sum(a * ps_new[..., None])
                             * jnp.sqrt(4.0 * jnp.pi)).astype(T_hat.dtype))
    im_over_a = (1j * grid.ms.astype(grid.Pnm.dtype) / grid.radius)[:, None]
    one_over_a = 1.0 / grid.radius
    d_vor = im_over_a * oc2_uv[:, kx:] + one_over_a * dmu_uv[:, :kx]
    d_div = im_over_a * oc2_uv[:, :kx] - one_over_a * dmu_uv[:, kx:]
    inc = dict(vor_hat=ph.vor_hat.data + d_vor, div_hat=ph.div_hat.data + d_div,
               T_hat=T_hat)

    dq = {k: dt * _tr_data(v) for k, v in (ph.tracers or {}).items()}
    # as in speedy_tracer_step: air of local composition, then the water's own
    local = 1.0 + dt * ph_lnps_g[..., None]
    air = local + sum(dq[k] for k in ("q_v", *cfg.condensate_species) if k in dq)

    def moistened(tracers):
        if not dq:
            return tracers
        out = {}
        for k, v in tracers.items():
            q = ((_tr_data(v) * local + dq.get(k, 0.0)) / air).astype(_tr_data(v).dtype)
            out[k] = v.replace(data=q) if hasattr(v, "replace") else q
        return out
    return tuple(st._replace(tracers=moistened(st.tracers), **{
        k: getattr(st, k).replace(data=getattr(st, k).data + dt * x)
        for k, x in inc.items()}) for st in states)


def speedy_tracer_step(start, W0: dict, end, grid, ops, cfg, dt,
                       physics_tend=None, lag=None):
    """Advance the tracer masses ``W0`` to the dycore's ``end`` level over
    ``dt``: the consistent, conservative, positive FV transport of
    :mod:`gaussian_fv_transport` driven by the dycore's actual air change, with
    the time-centred winds and p_s of ``start`` and ``end``.  ``W0`` belongs to
    ``start``, or with physics to ``lag``, the level the physics was evaluated
    at (``start``: the same level after the physics).  Its tracer-mass sources
    ``p_s(lag) dsigma dq/dt`` and the air source of its water species
    (``speedy_physics_air_sources``) join the masses BEFORE the transport, as
    its heating joins the levels before the dynamics.  Returns ``(W1, end
    with q = W1 / (p_s dsigma), sub-steps needed, R, sink deficit)``: the
    count keeping a uniform tracer off the limiter (a step needing more than
    ``tracer_substeps`` loses the q = 1 guarantee); ``R`` [Pa] per tracer per
    column the mass that left through the surface with the dycore's residual
    air flux (the surface reservoir's gain); and the largest physics sink in
    excess of the mass it acts on [Pa] (> 0 = infeasible update: the mass is
    negative there, nothing is clipped; NaN = not finite).
    legoESM departure from SPEEDY's spectral humidity (docs/speedy_dycore.md)."""
    from legoesm.atmosphere.dynamics.gcm import gaussian_fv_transport as fv
    if not W0:
        return {}, end, jnp.zeros(()), {}, jnp.zeros(())
    m = ops.fv
    ds = ops.dhs
    kx = start.vor_hat.data.shape[-1]
    ps_src_state = start if physics_tend is None else lag
    same_ps0 = ps_src_state.lnps_hat.data is start.lnps_hat.data
    lnps_slots = (
        [start.lnps_hat.data, end.lnps_hat.data]
        if same_ps0
        else [start.lnps_hat.data, end.lnps_hat.data, ps_src_state.lnps_hat.data]
    )
    u_cos_pair, v_cos_pair, lnps_g, _ = sh_synthesis_uv_and_scalars_3d(
        grid,
        jnp.concatenate([start.vor_hat.data, end.vor_hat.data], axis=-1),
        jnp.concatenate([start.div_hat.data, end.div_hat.data], axis=-1),
        scalars_pnm=jnp.stack(lnps_slots, axis=-1),
    )
    c = grid.cos_lat[:, None, None]
    u0, u1 = u_cos_pair[..., :kx] / c, u_cos_pair[..., kx:] / c
    v0, v1 = v_cos_pair[..., :kx] / c, v_cos_pair[..., kx:] / c
    ps_start = jnp.exp(lnps_g[..., 0])
    ps1 = jnp.exp(lnps_g[..., 1])
    ps0 = ps_start if same_ps0 else jnp.exp(lnps_g[..., 2])
    uf, vf = fv.face_winds(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    psm = 0.5 * (ps_start + ps1)
    ps_u = 0.5 * (psm + jnp.roll(psm, 1, axis=1))
    ps_v = jnp.concatenate([psm[:1], 0.5 * (psm[1:] + psm[:-1]), psm[-1:]], axis=0)
    A = (ps1 - ps0)[..., None] * ds / dt
    # Physics, evaluated at ``lag`` (the spectral PE's convention):
    # * a tracer dq/dt (per total mass) is a tracer-mass source
    #   p_s dsigma dq/dt; the WATER species' sum is also an air source;
    # * an explicit physics ln p_s tendency adds air of the local
    #   composition: an air source p_s dsigma dlnps carrying q of every
    #   tracer (mixing ratios kept).
    # The same S moved p_s (speedy_physics_lnps_increment), so the step's
    # air budget and the tracer sources share one discrete source.
    src, S, S_expl = speedy_physics_air_sources(physics_tend, lag, grid, ops, cfg.condensate_species)
    air = fv.consistent_air_fluxes(m, uf, vf, ps_u, ps_v, ds, A, S)
    Pi0 = ps0[..., None] * ds
    width = float(cfg.tracer_limiter_width)
    if not (math.isfinite(width) and width >= 0.0):
        # a negative width halves the sub-step bound and disables the donor
        # scaling ((1 + width) out selects the limited cells)
        raise ValueError(f"tracer_limiter_width must be finite and >= 0, "
                         f"got {width!r}")
    excess = jnp.zeros(())
    if src is not None:      # the sources join masses and air before the transport
        moved = {}
        for k, w in W0.items():
            gain = dt * (src.get(k, 0.0) + w / Pi0 * S_expl)
            moved[k] = w + gain
            # a sink may drain a cell to round-off; a round-off-negative mass
            # without a sink is no excess
            take = jnp.maximum(-gain, 0.0)
            tol = 8.0 * jnp.finfo(moved[k].dtype).eps * (jnp.abs(w) + take)
            excess = jnp.maximum(excess, jnp.max(take - jnp.maximum(w, 0.0) - tol))
        W0, Pi0 = moved, Pi0 + dt * S
    need = fv.required_substeps(Pi0, ps1[..., None] * ds, air, m, dt, width)
    W1, R = fv.transport_step(
        W0, Pi0, air, m, ops.sigma, dt, int(cfg.tracer_substeps), width)
    # a mass that is not finite (any tracer, source or not) is never feasible
    for w in W1.values():
        excess = jnp.where(jnp.all(jnp.isfinite(w)), excess, jnp.nan)
    return W1, _with_tracer_mass(end, W1, grid, ds), need, R, excess


def _physics_first(ph, prev, curr, mass, grid, ops, cfg, dt):
    """``(prev, curr, mass, air deficit)``: both leapfrog levels after the
    physics ``ph`` of level n (``curr``) over ``dt``, BEFORE the dynamics and
    the time filter.  ``mass``: the conserved mass of level n, None = not
    diagnosed.

    Level n gets the increment; the older level gets it as it was one step
    earlier, moved back by the explicit (wind) terms with a midpoint step, so
    the pair is one wave travelling with the wind.  Two simpler couplings fail
    where the wind turns a wave by the angle w = k U dt per step
    (docs/speedy_dycore.md):

    * the increment added to both levels after the dynamics: strongly damped
      waves grow (1.09 per step at w = 0.39 for a damping by 0.8 per step),
      which ended a five-day T63 forecast with CAM6 physics;
    * the unmoved increment on both levels before the dynamics: stable, but
      the heating runs w / 2 ahead of the wave it belongs to and of its
      vapour sink, and condensing waves grow."""
    seen = curr
    _, S, _ = speedy_physics_air_sources(ph, seen, grid, ops, cfg.condensate_species)
    d, air_def = speedy_physics_lnps_increment(seen, S, grid, ops, dt)
    both = _add_lnps(prev, d), _add_lnps(seen, d)
    if mass is not None:   # shared n > 0 increment; both at the post-source mass
        mass, air_def = _post_source_mass(mass, S, grid, ops, dt, air_def)
        both = _with_mass(mass, grid, *both)
    prev, curr = _add_physics(ph, seen, _surface_pressure(both[1], grid), grid,
                              ops, cfg, dt, *both)

    def explicit(state):   # the linear terms, at ``prev``, cancel below
        return speedy_explicit_tendencies(state, prev, grid, ops, cfg)
    base, now = explicit(seen), _prognostic(curr)
    half = [x - 0.5 * dt * (a - b) for x, a, b in zip(now, explicit(curr), base)]
    prev = _with_prognostic(prev, [
        x - dt * (a - b) for x, a, b in zip(
            _prognostic(prev), explicit(_with_prognostic(curr, half)), base)])
    return prev, curr, mass, air_def


class SpeedyCarry(NamedTuple):
    """Two time levels of the leapfrog: ``prev`` (filtered n-1), ``curr`` (n),
    and the grid tracer masses ``W = p_s dsigma q`` (the conserved tracer
    prognostic; ``w_curr`` is paired with ``curr``'s p_s, ``w_prev`` the
    previous step's; the states' ``q`` are diagnostic copies).  Empty ``w_*``
    with tracers present = recompute from the states.""" 
    prev: SpectralHydrostaticState
    curr: SpectralHydrostaticState
    w_prev: dict = {}
    w_curr: dict = {}
    # RUNNING MAXIMA since the startup (so a trajectory reports any earlier
    # violation, not just its last step): the sub-steps a tracer step needed
    # (> tracer_substeps = q = 1 lost) and the physics sink in excess of the
    # advanced inventory [Pa] (> 0 = infeasible update, W < 0).  NaN = failed.
    tracer_substeps_needed: object = 0.0
    # DIAGNOSED surface reservoir [Pa] per tracer, (n_lat, n_lon): the tracer
    # mass that has left the atmosphere through the surface with the dycore's
    # residual air flux since the start (+ = out of the atmosphere), so
    # d(sum W) + sum(reservoir) = physics sources, to round-off.  Diagnostic
    # only: nothing reads it back into the model.
    reservoir: dict = {}
    tracer_sink_deficit: object = 0.0


def _physics_tracer_view(state, W, grid, dsigma):
    """``state`` with its tracers as the carried masses hold them, for a physics
    call only.  ``state`` stores ``q`` in fp32 in an fp32 or mixed run, rounded
    from the fp64 mass ``W``: physics that empties a cell of the rounded ``q``
    asks for up to 6e-8 of ``W`` too much, and the step refuses that.  The air
    is the one :func:`speedy_physics_air_sources` turns the rates back with.
    fp64 states are returned as they are."""
    if all(_tr_data(v).dtype == W[k].dtype
           for k, v in (state.tracers or {}).items()):
        return state
    air = _surface_pressure(state, grid)[..., None] * dsigma
    return state._replace(tracers={
        k: v.replace(data=W[k] / air) if hasattr(v, "replace") else W[k] / air
        for k, v in state.tracers.items()})


def _physics(physics_fn, state, W, grid, sigma_coord, dsigma):
    if physics_fn is None:
        return None
    state = _physics_tracer_view(state, W, grid, dsigma)
    r = physics_fn(state, grid, sigma_coord)
    return r[0] if type(r) is tuple else r


def speedy_carry(prev, curr, grid, dsigma) -> SpeedyCarry:
    """A complete carry from two states: fills the tracer masses (``dsigma``:
    the layer thicknesses), so the carry keeps one PyTree structure through
    ``jax.lax.scan``."""
    w_curr = speedy_tracer_mass(curr, grid, dsigma)
    return SpeedyCarry(prev, curr, speedy_tracer_mass(prev, grid, dsigma),
                       w_curr, jnp.zeros((), jnp.float64),
                       {k: jnp.zeros_like(v[..., 0]) for k, v in w_curr.items()},
                       jnp.zeros((), jnp.float64))


def speedy_startup(state0, grid, sigma_coord, ops, cfg, dt,
                   physics_fn=None, physics_tend=None, *,
                   Ainv_half=None, Ainv_full=None) -> SpeedyCarry:
    """SPEEDY ``first_step``: forward ``dt/2`` (all terms at level 0), then a
    centred ``dt`` step (nonlinear at the half level, linear / diffusion at
    level 0); no time filter.  The physics of level 0 is added over ``dt``
    before these steps.  Returns ``(prev=X0 + physics, curr=X1)``."""
    # a precomputed ``physics_tend`` (driver path: forcing / prognostic
    # carry) wins
    W0 = speedy_tracer_mass(state0, grid, ops.dhs)
    ph0 = (physics_tend if physics_tend is not None
           else _physics(physics_fn, state0, W0, grid, sigma_coord, ops.dhs))
    mass = _quadrature_mass(state0.lnps_hat.data, grid) if cfg.mass_diagnostic_n0 else None
    prev, air_def = state0, jnp.zeros(())
    if ph0 is not None:
        _, prev, mass, air_def = _physics_first(ph0, state0, state0, mass, grid,
                                                ops, cfg, dt)
    if cfg.closes_budgets:
        t_half, nl_prev_info = speedy_step_tendency(
            prev, prev, grid, ops, cfg, 0.5 * dt, Ainv=Ainv_half,
            return_nl_integrals=True,
        )
    else:
        t_half = speedy_step_tendency(
            prev, prev, grid, ops, cfg, 0.5 * dt, Ainv=Ainv_half,
        )
        nl_prev_info = None
    half = _advance(prev, t_half, 0.5 * dt)
    # every level carries its diagnosed n = 0 (no tendency reads it)
    if mass is not None:
        (half,) = _with_mass(mass, grid, half)
    x1 = _advance(prev, speedy_step_tendency(
        half, prev, grid, ops, cfg, dt, Ainv=Ainv_full), dt)
    if cfg.closes_budgets:
        base_prev = None if nl_prev_info is None else nl_prev_info[0]
        ps_dphis_prev = None if nl_prev_info is None else nl_prev_info[1]
        x1 = with_integrals(
            x1,
            _forced_integrals(
                prev, x1, grid, ops, cfg, dt,
                base_integrals=base_prev, state_ps_dphis=ps_dphis_prev,
            ),
            grid, ops.sigma, cfg.rgas / cfg.akap,
        )
    elif mass is not None:
        (x1,) = _with_mass(mass, grid, x1)
    W1, x1, need, R, deficit = speedy_tracer_step(prev, W0, x1, grid, ops,
                                                  cfg, dt, ph0, state0)
    prev, x1 = (match_leaf_dtypes(s, state0) for s in (prev, x1))
    return SpeedyCarry(prev=prev, curr=x1, w_prev=W0, w_curr=W1,
                       tracer_substeps_needed=jnp.asarray(need, jnp.float64),
                       reservoir=R,
                       tracer_sink_deficit=jnp.maximum(
                           jnp.asarray(deficit, jnp.float64),
                           jnp.asarray(air_def, jnp.float64)))


def speedy_leapfrog_step(carry: SpeedyCarry, grid, sigma_coord, ops, cfg, dt,
                         physics_fn=None, physics_tend=None, *,
                         Ainv=None) -> SpeedyCarry:
    """One SPEEDY leapfrog step ``2 dt`` with SPEEDY's RAW filter.  Physics is
    evaluated at level n (``carry.curr``) and added over ``dt`` before the
    dynamics (:func:`_physics_first`); ``physics_tend`` must come from that
    level."""
    prev, curr, w_prev, w_curr = carry[:4]
    if sorted(prev.tracers or {}) != sorted(curr.tracers or {}):
        raise ValueError("the two leapfrog levels carry different tracers")
    if curr.tracers and not w_curr:
        w_curr = speedy_tracer_mass(curr, grid, ops.dhs)
    ph = (physics_tend if physics_tend is not None
          else _physics(physics_fn, curr, w_curr, grid, sigma_coord, ops.dhs))
    # the conserved mass of level n: both stored levels carry it (their
    # integrated / filtered n = 0 coefficients are not read)
    mass = _quadrature_mass(curr.lnps_hat.data, grid) if cfg.mass_diagnostic_n0 else None
    seen, air_def = curr, jnp.zeros(())      # level n, paired with w_curr
    if ph is not None:
        prev, curr, mass, air_def = _physics_first(ph, prev, curr, mass, grid,
                                                   ops, cfg, dt)
    if cfg.closes_budgets:
        step_tend, nl_curr_info = speedy_step_tendency(
            curr, prev, grid, ops, cfg, 2.0 * dt, Ainv=Ainv,
            return_nl_integrals=True,
        )
    else:
        step_tend = speedy_step_tendency(
            curr, prev, grid, ops, cfg, 2.0 * dt, Ainv=Ainv,
        )
        nl_curr_info = None
    new = _advance(prev, step_tend, 2.0 * dt)
    curr_f, arrived = curr, new
    if cfg.rob > 0:
        f_n, f_np1 = raw_filter_sequential(
            _prognostic(prev), _prognostic(curr), _prognostic(new),
            cfg.rob, cfg.wil)
        curr_f = _with_prognostic(curr, f_n)      # keeps curr's q
        new = _with_prognostic(new, f_np1)
    if cfg.closes_budgets:       # mass, energy and angular momentum of level n
        c_p = cfg.rgas / cfg.akap
        if nl_curr_info is not None:
            tots_curr, ps_dphis_curr = nl_curr_info
        else:
            tots_curr = integrals(curr, grid, ops.sigma, c_p)
            ps_dphis_curr = None
        tots_new = _forced_integrals(
            curr, arrived, grid, ops, cfg, dt,
            base_integrals=tots_curr, state_ps_dphis=ps_dphis_curr,
        )
        if grid.Pnm.dtype == jnp.float64:
            curr_f, new = with_integrals_batch(
                (curr_f, new), (tots_curr, tots_new), grid, ops.sigma, c_p,
            )
        else:
            curr_f = with_integrals(curr_f, tots_curr, grid, ops.sigma, c_p)
            new = with_integrals(new, tots_new, grid, ops.sigma, c_p)
    elif mass is not None:
        curr_f, new = _with_mass(mass, grid, curr_f, new)
    # tracers: from level n to the FINAL n+1 (filtered), so the air change
    # includes the filter and exactly dt S of the physics (the tracer's source)
    w_new, new, need, R, deficit = speedy_tracer_step(curr, w_curr, new, grid,
                                                      ops, cfg, dt, ph, seen)
    res = carry.reservoir if carry.reservoir else {
        k: jnp.zeros_like(v) for k, v in R.items()}
    f64 = partial(jnp.asarray, dtype=jnp.float64)
    # the fp64 operators promote an fp32 state; the tracer masses stay fp64
    curr_f, new = (match_leaf_dtypes(s, seen) for s in (curr_f, new))
    return SpeedyCarry(
        prev=curr_f, curr=new, w_prev=w_curr, w_curr=w_new,
        tracer_substeps_needed=jnp.maximum(f64(carry.tracer_substeps_needed),
                                           f64(need)),
        reservoir={k: res[k] + R[k] for k in R},
        tracer_sink_deficit=jnp.maximum(
            f64(carry.tracer_sink_deficit),
            jnp.maximum(f64(deficit), f64(air_def))))


# =============================================================================
# Model
# =============================================================================

class SpeedyPrimitiveEquationModel:
    """SPEEDY dynamical core with the legoESM ``step(state, dt)`` contract.

    ``step`` returns level n+1 from level n; the model keeps the filtered
    level n-1 (SPEEDY's ``F(1)``).  The first call (or the first after
    :meth:`reset`) runs SPEEDY's startup.  ``physics_fn(state, grid,
    sigma_coord) -> SpectralHydrostaticState`` of spectral tendencies is
    evaluated at level n (legoESM departure, :func:`_add_physics`).  For jit / scan / AD use
    the pure functions :func:`speedy_startup` and :func:`speedy_leapfrog_step`
    (see :meth:`integrate_carry`).
    """

    def __init__(self, grid: GaussianGrid, sigma_coord: SigmaCoordinate,
                 config: SpeedyDycoreConfig | None = None):
        self.grid = grid
        self.sigma_coord = sigma_coord
        self.config = config or SpeedyDycoreConfig()
        cfg = self.config
        _check_alph(cfg)
        if cfg.strat_diffusion_levels is not None and not (
                0 <= cfg.strat_diffusion_levels <= sigma_coord.n_levels):
            raise ValueError("strat_diffusion_levels out of range")
        self.ops = speedy_operators(grid, sigma_coord, cfg)
        self._carry = None
        self._dt = None
        self._ainv_dt = None
        self._ainv_half = None
        self._ainv_full = None
        self._ainv_2dt = None
        # driver side channels (the spectral lane's contract): the advanced
        # prognostic physics carry and the applied physics' surface precip
        self._phys_state = None
        self._sfc_precip = None

    def _ensure_ainv(self, dt: float):
        """Cache precomputed implicit inverse matrices for ``dt/2``, ``dt``, ``2*dt``.

        Only concrete (non-tracer) arrays are stored on ``self`` so an outer
        ``jax.jit`` / ``jax.eval_shape`` trace can never leak a tracer into a
        subsequent eager call.
        """
        if self.config.alph <= 0:
            return None, None, None
        if isinstance(dt, jax.core.Tracer):
            return (
                speedy_implicit_matrices(self.ops, self.config, 0.5 * dt),
                speedy_implicit_matrices(self.ops, self.config, dt),
                speedy_implicit_matrices(self.ops, self.config, 2.0 * dt),
            )
        dt_f = float(dt)
        if self._ainv_dt == dt_f:
            return self._ainv_half, self._ainv_full, self._ainv_2dt
        a_half = speedy_implicit_matrices(self.ops, self.config, 0.5 * dt_f)
        a_full = speedy_implicit_matrices(self.ops, self.config, dt_f)
        a_2dt = speedy_implicit_matrices(self.ops, self.config, 2.0 * dt_f)
        if not any(isinstance(x, jax.core.Tracer) for x in (a_half, a_full, a_2dt)):
            self._ainv_half = a_half
            self._ainv_full = a_full
            self._ainv_2dt = a_2dt
            self._ainv_dt = dt_f
        return a_half, a_full, a_2dt

    # -- jitted pure steps (self static: the operators are fixed) ----------
    @partial(jax.jit, static_argnums=(0, 3))
    def _startup_jit(self, state, dt, physics_fn, ainv_half=None, ainv_full=None):
        return speedy_startup(state, self.grid, self.sigma_coord, self.ops,
                              self.config, dt, physics_fn,
                              Ainv_half=ainv_half, Ainv_full=ainv_full)

    @partial(jax.jit, static_argnums=(0, 3))
    def _leapfrog_jit(self, carry, dt, physics_fn, ainv_2dt=None):
        return speedy_leapfrog_step(carry, self.grid, self.sigma_coord,
                                    self.ops, self.config, dt, physics_fn,
                                    Ainv=ainv_2dt)

    def reset(self) -> None:
        """Forget the n-1 level: the next step re-runs SPEEDY's startup."""
        self._carry = None
        self._dt = None

    def step(self, state: SpectralHydrostaticState, dt: float,
             physics_fn: Callable | None = None, forcing_data=None,
             phys_state=None) -> SpectralHydrostaticState:
        """Advance ``state`` (level n) by ``dt``; returns level n+1."""
        dt = float(dt)
        if self._carry is not None and dt != self._dt:
            raise ValueError(f"SPEEDY leapfrog step changed dt {self._dt} -> "
                             f"{dt}; call reset() to restart from this level")
        if self._carry is not None and state is not self._carry.curr:
            raise ValueError(
                "SPEEDY leapfrog step got a state that is not the level this "
                "model last returned (its n-1 level belongs to that one); "
                "call reset() to restart from this state")
        published = (self._phys_state, self._sfc_precip)
        try:
            self._phys_state = phys_state
            self._sfc_precip = None
            ainv_half, ainv_full, ainv_2dt = self._ensure_ainv(dt)
            emits = bool(getattr(physics_fn, "_emits_sfc_precip", False))
            if physics_fn is not None and (forcing_data is not None
                                           or phys_state is not None or emits):
                # Driver physics (the spectral lane's calling conventions): the
                # physics is evaluated ONCE per step at level n (``state``)
                # and its tendency enters the step.
                ptend = self._eval_physics(physics_fn, state, forcing_data,
                                           phys_state, emits)
                if self._carry is None:
                    carry = self._startup_ph_jit(
                        state, dt, ptend, ainv_half, ainv_full,
                    )
                else:
                    carry = self._leapfrog_ph_jit(self._carry, dt, ptend, ainv_2dt)
            elif self._carry is None:
                carry = self._startup_jit(state, dt, physics_fn, ainv_half, ainv_full)
            else:
                carry = self._leapfrog_jit(self._carry, dt, physics_fn, ainv_2dt)
            need = carry.tracer_substeps_needed
            deficit = carry.tracer_sink_deficit
            msg = None
            if (carry.curr.tracers and not isinstance(need, jax.core.Tracer)
                    and not (float(need) <= self.config.tracer_substeps)):   # NaN too
                msg = (f"SPEEDY tracer transport needed {float(need)} sub-steps "
                       f"this step (tracer_substeps={self.config.tracer_substeps}): "
                       "a cell exported more air than the uniform-tracer bound "
                       "allows, so q = 1 is no longer kept exactly; raise "
                       "SpeedyDycoreConfig.tracer_substeps")
            elif (not isinstance(deficit, jax.core.Tracer)
                    and not (float(deficit) <= 0.0)):                     # NaN too
                # also without tracers: a column air sink beyond the column's air
                msg = (f"SPEEDY step infeasible: a physics sink exceeded the mass "
                       f"being advanced by {float(deficit)!r} Pa (the "
                       "physics removes more tracer or air than the cell holds; "
                       "the update would go negative and is refused, not clipped)")
            if msg is not None:
                raise RuntimeError(msg)
        except BaseException:
            # not committed: the physics outputs of a refused or failed step
            # are not published either (the last committed step's stay)
            self._phys_state, self._sfc_precip = published
            raise
        # committed only after the checks (the model keeps the last good
        # level; traced callers must check SpeedyCarry.tracer_substeps_needed
        # and SpeedyCarry.tracer_sink_deficit, running maxima)
        self._carry, self._dt = carry, dt
        return carry.curr

    def _eval_physics(self, physics_fn, state, forcing_data, phys_state, emits):
        """Physics tendency at ``state``; publishes ``self._phys_state`` (the
        advanced prognostic carry) and ``self._sfc_precip`` (eager values
        only).  Conventions of the spectral PE lane: stateless
        ``physics_fn(state, grid, sigma[, forcing_data])``, prognostic
        ``physics_fn(state, grid, sigma, phys_state=, forcing=)`` returning
        ``(tendency, new carry[, sfc precip])``."""
        kw = {"return_sfc_precip": True} if emits else {}
        view = state
        # outside the jit: an fp64 run hands physics the state itself
        if any(_tr_data(v).dtype != jnp.float64
               for v in (state.tracers or {}).values()):
            view = self._tracer_view_jit(
                state, self._carry.w_curr if self._carry is not None else {})
        if phys_state is not None:
            if state.tracers and "q_v" in state.tracers:
                dT, dq = self._dyn_tendency_grid_jit(state)
                phys_state = phys_state._replace(dyn_tendency_T=dT,
                                                 dyn_tendency_qv=dq)
            r = physics_fn(view, self.grid, self.sigma_coord,
                           phys_state=phys_state, forcing=forcing_data, **kw)
            tend, self._phys_state = r[0], r[1]
            sfc = r[2] if emits else None
        else:
            tend, sfc = self._physics_jit(physics_fn, view, forcing_data, emits)
        if sfc is not None and not any(isinstance(x, jax.core.Tracer)
                                       for x in jax.tree.leaves(sfc)):
            self._sfc_precip = sfc
        return tend

    @partial(jax.jit, static_argnums=0)
    def _tracer_view_jit(self, state, W):
        W = W or speedy_tracer_mass(state, self.grid, self.ops.dhs)
        return _physics_tracer_view(state, W, self.grid, self.ops.dhs)

    @partial(jax.jit, static_argnums=(0, 1, 4))
    def _physics_jit(self, physics_fn, state, forcing_data, emits):
        kw = {"return_sfc_precip": True} if emits else {}
        if forcing_data is None:
            r = physics_fn(state, self.grid, self.sigma_coord, **kw)
        else:
            r = physics_fn(state, self.grid, self.sigma_coord, forcing_data, **kw)
        if emits:
            return r[0], r[-1]
        return (r[0] if type(r) is tuple else r), None

    @partial(jax.jit, static_argnums=(0,))
    def _dyn_tendency_grid_jit(self, state):
        """Dynamics-only ``(dT/dt, dq_v/dt)`` at ``state``, grid space (what
        the physics' process-coupled consumers read), as the spectral PE
        supplies it: the explicit dynamics tendency evaluated entirely at the
        physics level (``state`` = n), without the semi-implicit correction
        or diffusion (the leapfrog applies those across n-1 -> n+1).  q_v from
        the FV tracer transport of the air fluxes consistent with that
        explicit ln p_s tendency (unlimited fluxes, instantaneous rate):
        ``dq/dt = (dW/dt - q dPi/dt) / Pi``."""
        from legoesm.atmosphere.dynamics.gcm import gaussian_fv_transport as fv
        t = speedy_explicit_tendencies(state, state, self.grid, self.ops,
                                       self.config)
        ds = self.ops.dhs
        ps = _surface_pressure(state, self.grid)
        q = _tr_data(state.tracers["q_v"])
        A = (ps * sh_synthesis(self.grid, t.lnps))[..., None] * ds
        u, v = _grid_winds(state, self.grid)
        uf, vf = fv.face_winds(u, v)
        ps_u = 0.5 * (ps + jnp.roll(ps, 1, axis=1))
        ps_v = jnp.concatenate([ps[:1], 0.5 * (ps[1:] + ps[:-1]), ps[-1:]], axis=0)
        air = fv.consistent_air_fluxes(self.ops.fv, uf, vf, ps_u, ps_v, ds, A)
        Pi = ps[..., None] * ds
        dW = fv.transport_rate(q, Pi, air, self.ops.fv, self.ops.sigma)
        dq = (dW - q * A) / Pi
        return sh_synthesis_3d(self.grid, t.T), dq

    @partial(jax.jit, static_argnums=(0,))
    def _startup_ph_jit(self, state, dt, ptend, ainv_half=None, ainv_full=None):
        return speedy_startup(state, self.grid, self.sigma_coord, self.ops,
                              self.config, dt, physics_tend=ptend,
                              Ainv_half=ainv_half, Ainv_full=ainv_full)

    @partial(jax.jit, static_argnums=(0,))
    def _leapfrog_ph_jit(self, carry, dt, ptend, ainv_2dt=None):
        return speedy_leapfrog_step(carry, self.grid, self.sigma_coord,
                                    self.ops, self.config, dt,
                                    physics_tend=ptend, Ainv=ainv_2dt)

    @property
    def carry(self) -> SpeedyCarry | None:
        """The full two-level carry (both levels + tracer masses): what a
        bit-exact restart must save (``set_carry`` restores it)."""
        return self._carry

    def set_carry(self, carry: SpeedyCarry, dt: float) -> None:
        """Resume from a saved carry: the next ``step(carry.curr, dt)``
        continues the leapfrog exactly.  The carry must come from
        ``step`` / ``integrate_carry`` (a leapfrog history), with its tracer
        masses filled when it carries tracers."""
        if carry.curr.tracers and not carry.w_curr:
            raise ValueError("set_carry: a moist carry needs its tracer masses "
                             "(w_prev / w_curr); build it with speedy_carry()")
        if set(carry.reservoir) != set(carry.w_curr):
            raise ValueError("set_carry: the surface reservoir must hold every "
                             "tracer of the carry; build it with speedy_carry()")
        self._carry, self._dt = carry, float(dt)

    def integrate_carry(self, state0, n_steps: int, dt: float,
                        physics_fn=None) -> SpeedyCarry:
        """Pure (jit/scan/AD-friendly) integration from a single level:
        startup + ``n_steps - 1`` leapfrog steps via ``lax.scan``.  A
        zero-step 'carry' would be no leapfrog history, so n_steps >= 1."""
        if int(n_steps) != n_steps or n_steps < 1:
            raise ValueError(f"n_steps must be an int >= 1, got {n_steps!r}")
        if self.config.alph > 0:
            ainv_half = speedy_implicit_matrices(self.ops, self.config, 0.5 * dt)
            ainv_full = speedy_implicit_matrices(self.ops, self.config, dt)
            ainv_2dt = speedy_implicit_matrices(self.ops, self.config, 2.0 * dt)
        else:
            ainv_half = ainv_full = ainv_2dt = None
        carry = speedy_startup(state0, self.grid, self.sigma_coord, self.ops,
                               self.config, dt, physics_fn,
                               Ainv_half=ainv_half, Ainv_full=ainv_full)

        def body(c, _):
            c = speedy_leapfrog_step(c, self.grid, self.sigma_coord,
                                     self.ops, self.config, dt, physics_fn,
                                     Ainv=ainv_2dt)
            return c, None
        # the carry's tracer_substeps_needed / tracer_sink_deficit are
        # running maxima: the result reports the WORST step of the trajectory
        carry, _ = jax.lax.scan(body, carry, None, length=int(n_steps) - 1)
        return carry

    def compute_mass(self, state) -> jax.Array:
        """Global ``int p_s dA / g`` [kg] (SPEEDY g), fp64."""
        return speedy_global_mass(state, self.grid, self.config)

    def compute_modelled_air_mass(self, state) -> jax.Array:
        """Global air mass of the model layers, ``sum(dsigma) int p_s dA / g``
        [kg], fp64: the mass the physics air source and the tracer step
        budget (equal to :meth:`compute_mass` at L5/L8; 0.98 of it at L7,
        whose top is sigma = 0.02)."""
        return (jnp.sum(jnp.asarray(self.ops.dhs, jnp.float64))
                * self.compute_mass(state))


# =============================================================================
# Diagnostics and initial states
# =============================================================================

def speedy_global_mass(state, grid, cfg: SpeedyDycoreConfig | None = None):
    cfg = cfg or SpeedyDycoreConfig()
    ps = jnp.exp(sh_synthesis(grid, state.lnps_hat.data))
    return jnp.sum(ps * grid.grid_area) / cfg.grav


def speedy_total_energy(state, grid, sigma_coord,
                        cfg: SpeedyDycoreConfig | None = None):
    """Global dry total energy ``int [sum_k (c_p T + K) dsigma_k p_s + phis
    p_s] / g dA`` [J] with SPEEDY's c_p = R/kappa and g."""
    cfg = cfg or SpeedyDycoreConfig()
    kx = state.T_hat.data.shape[-1]
    T = sh_synthesis_3d(grid, state.T_hat.data)
    u_cos, v_cos = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
    c2 = grid.cos_lat[:, None, None] ** 2
    ke = 0.5 * (u_cos ** 2 + v_cos ** 2) / c2
    ps = jnp.exp(sh_synthesis(grid, state.lnps_hat.data))
    phis = sh_synthesis(grid, state.phis_hat.data)
    cp = cfg.rgas / cfg.akap
    dsig = jnp.asarray(sigma_coord.dsigma)
    col = jnp.sum((cp * T + ke) * dsig, -1) * ps + phis * ps
    del kx
    return jnp.sum(col * grid.grid_area) / cfg.grav


def speedy_rest_state(grid: GaussianGrid, sigma_coord: SigmaCoordinate,
                      phis_grid=None, cfg: SpeedyDycoreConfig | None = None,
                      ) -> SpectralHydrostaticState:
    """SPEEDY ``initialize_from_rest_state``: at rest; T = 216 K in the two
    top levels, 288 K - gamma z (via ``surfs sigma^rgam``) below; ``ln p_s``
    of a 1013 hPa sea-level reference with the same lapse rate over
    ``phis_grid`` [m^2/s^2] (flat if None).  ``ln p_s`` is in ln(Pa)
    (legoESM convention; SPEEDY carries ln(p_s/p0): the same gradients)."""
    cfg = cfg or SpeedyDycoreConfig()
    kx = sigma_coord.n_levels
    fsg = np.asarray(sigma_coord.sigma_full)
    gam1 = cfg.gamma / (1000.0 * cfg.grav)
    rgam = cfg.rgas * gam1
    if phis_grid is None:
        phis_grid = jnp.zeros((grid.n_lat, grid.n_lon))
    phis_grid = jnp.asarray(phis_grid, jnp.float64)
    phis_hat = sh_analysis(grid, phis_grid)
    surfs = sh_analysis(grid, jnp.full_like(phis_grid, cfg.tref_surface)) - gam1 * phis_hat
    T_top = sh_analysis(grid, jnp.full_like(phis_grid, _SPEEDY_REST_T_STRAT))
    cols = [T_top if k < 2 else surfs * fsg[k] ** rgam for k in range(kx)]
    T_hat = jnp.stack(cols, axis=-1)
    gam2 = gam1 / cfg.tref_surface
    if cfg.gamma == 0.0:   # isothermal limit of the lapse-rate profile
        lnps = jnp.log(_SPEEDY_REST_P_SEA) - phis_grid / (cfg.rgas * cfg.tref_surface)
    else:
        lnps = (jnp.log(_SPEEDY_REST_P_SEA) + (1.0 / rgam) * jnp.log(1.0 - gam2 * phis_grid))
    lnps_hat = sh_analysis(grid, lnps)
    cdt = jnp.result_type(grid.Pnm.dtype, jnp.complex64)   # the grid's precision
    zeros = jnp.zeros((grid.n_sh, kx), cdt)
    return SpectralHydrostaticState(
        vor_hat=Field(data=zeros, name="vor_hat", dims=("spectral", "level"), units="1/s"),
        div_hat=Field(data=zeros, name="div_hat", dims=("spectral", "level"), units="1/s"),
        T_hat=Field(data=T_hat.astype(cdt), name="T_hat",
                    dims=("spectral", "level"), units="K"),
        lnps_hat=Field(data=lnps_hat.astype(cdt), name="lnps_hat",
                       dims=("spectral",), units=""),
        phis_hat=Field(data=phis_hat.astype(cdt), name="phis_hat",
                       dims=("spectral",), units="m^2/s^2"),
        tracers=None)
