"""Richards equation solver — mixed-form Picard iteration.

Solves the 1D vertical unsaturated flow equation:
    ∂θ/∂t = ∂/∂z [K(ψ) · (∂ψ/∂z + 1)] - S(z)

Uses the Celia et al. (1990) mass-conservative mixed-form discretization
with Picard iteration for nonlinearity.

The PDE above is written in z-up notation, but the discretization uses an
index-increasing-downward soil grid (layer ``k`` sits above layer ``k+1``).
Both the gravity and capillary terms use this same index direction, so the
signs are internally consistent and the result is correct.

All operations are JAX-differentiable. The Picard loop uses
``jax.lax.fori_loop`` with a fixed trip count (``max_iter``) so reverse-mode
AD works; each iteration is damped (``max_dse_per_iter``), applied in THETA
(the storage change the linearised balance solved for, ``theta += C dpsi``,
psi recovered by the inverse retention curve; the psi step divided that change
by a capacity that collapses at the dry end and produced the dry-season runoff
spikes), bounded above by the hydrostatic head of the pond with the excess
cascaded up the column, and a column that converges (``theta_tol``) is frozen
for the remaining trips. ``n_iter`` counts
the iterations each column actually applied; ``converged`` flags the columns
whose last iterate was kept unconverged.

References
----------
- Celia et al. (1990): A general mass-conservative numerical solution for the
  unsaturated flow equation. Water Resources Research, 26(7), 1483-1496.
"""

from __future__ import annotations

from typing import NamedTuple

import math

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.land.soil_grid import SoilGrid
from legoesm.land.soil_hydraulics import (
    SoilHydraulicsConfig,
    saturation_head,
    theta_from_psi,
    psi_from_theta,
    hydraulic_conductivity,
    moisture_capacity,
    hydraulics_beside_ice,
    interblock_K,
)
from legoesm.timestepping.tridiagonal import thomas_solve


__param_spec__ = {
    "RichardsConfig": {
        "scheme_key": "land.richards",
        "excluded": {
            "theta_tol": "numerics: Picard convergence tolerance [m3/m3]",
            "ice_smoothing": "numerics: RULE 5 relative width of the least pores beside ice (0 = CLM5's hard floor)",
            "max_dse_per_iter": "numerics: per-iteration Picard step limit, fraction "
            "of (theta_sat - theta_r)",
            "pond_max": "numerics: surface ponding cap before overland runoff [m]",
            "fc_drain_saturation": "config-level knob (not auto-collected): the "
            "RichardsConfig field default is 0.0 (limiter OFF, guarded by `> 0.0`), which "
            "is the value the collector would seed — the lower bound of (0.0, 0.8), with no "
            "interior sigmoid seed. It IS used in production (MultiLayerLandConfig sets "
            "0.5), but as an explicit config choice, not an auto-seeded trainable — so tune "
            "it by setting an interior S_e_fc in config, not from the 0.0 field default. "
            "(Aligning the field default to 0.5 would make it collector-tunable but changes "
            "the bare RichardsConfig() sites (tests only) relying on the 0.0=off default, so it is "
            "left a config knob.)",
        },
        "params": {
            "ice_impedance_exponent": {
                "units": "1",
                "bounds": (0.0, 10.0),
                "tunable_tier": 2,
                "transform": "sigmoid",
                "category": "hydraulics",
                "reference": "CLM5 e_ice, SoilWaterMovementMod IceImpedance "
                             "(Swenson et al. 2012)",
                "shape": None,
            },
        },
    },
}

# psi_on_curve: halvings of the bracket in ln(-psi), its wet end [m], Newton steps
# after them.
_N_PAIR_HALVINGS = 10
_WET_END_PSI = -1.0e-6
_N_PAIR_NEWTON = 6

# --- numerics: explicit-flux CFL limiter (Courant 1928) ---
# Courant-number safety factor for the explicit gravity-drainage / infiltration
# fluxes.  The stability bound is K*dt/dz <= 1; we cap at 0.9 of it to leave a
# margin against the geometric-mean interface K and the fixed-iteration Picard.
# Applied identically to the interior interface K (K_half), the surface
# infiltration conductivity (_Ksat) and the free-drainage bottom flux (K_bot).
_CFL_SAFETY = 0.9
_FULL_STEPS = 10             # numerics: iterations before the half steps beside ice.  Never config.
_LEAST_WETNESS = 0.01        # CLM5's floor of the filled share of the pores in its conductivity

# --- numerics: dry-side effective-saturation floor (Richards degeneracy guard) ---
# As a layer dries toward theta_r the matric potential psi -> -inf and BOTH the
# moisture capacity C(psi)=dtheta/dpsi AND the conductivity K(psi) collapse to ~0.
# The Picard tridiagonal diagonal (C/dt + interface conductances) then degenerates,
# so dpsi = rhs/diag explodes and the Thomas solve returns NaN — reachable whenever a
# top layer is driven to theta_r under sustained ET with no infiltration (a dry-season
# / desert column).  Clamp psi each Picard iterate at the matric potential of a small
# effective saturation Se = _SE_DRY_FLOOR, i.e. bound the ARTIFICIAL retained water at
# _SE_DRY_FLOOR*(theta_sat - theta_r) ~ 3e-5 m3/m3 INDEPENDENT of the retention-curve
# shape.  A FIXED psi floor is NOT shape-robust: for a low-n_vg soil psi = -1e7 still
# maps to Se ~ 0.4 (O(0.1) spurious water); flooring on Se instead pins the water error
# regardless of (alpha, n) — the psi floor at Se is computed once per solve from the
# (possibly per-column) hydraulics via psi_from_theta.  CLM (smpmin) / Noah-MP use the
# analogous guard.  Only ever binds below wilting; the wet side (psi >= 0) is untouched.
_SE_DRY_FLOOR = 1.0e-4
# The Se floor alone is not usable as a psi: for Clapp-Hornberger it sits at
# psi_sat*10^(4b) (-1e15 m for b = 4, -1e34 m for a b = 8.5 clay) and for a flat
# van-Genuchten curve (n_vg -> 1) further still (~ -1e80, -inf in float32).  Bound
# it at -1e6 m, ten times oven dryness (-1e5 m = -1e6 J/kg, the Kelvin-equation
# potential of a 105 C oven at ambient humidity, Campbell & Shiozawa 1992; CLM's
# smpmin = -1e8 mm).  No drier state exists, and the number matters twice.
# Numerically: a floor layer next to a wet one puts K_half*(psi_wet - psi_floor)
# on the Picard right-hand side, which the Thomas sweep must cancel against the
# much smaller storage terms; at -1e30 m that cancellation needs ~25 significant
# digits and the float64 solve returned noise (dpsi ~ 1e9 m in the wet layers,
# cascaded to a 1e7 m pond and reported as 1e11 mm/d of runoff; re-measured at
# the merge: the K clip times a 1e27 m gradient created 4.9e7 mm of water on the
# spike cell with the damping off), at -1e6 m it needs ~4.  Physically: the
# surface schemes take the pore relative humidity exp(g psi/(R_v T)) from the
# top-layer psi, 1e-3 at -1e5 m and < 1e-30 at -1e6 m, so a layer at this floor
# neither evaporates nor condenses.  theta is floored at theta(psi floor) of the
# cell's own curve, so the state stays ON the curve and the tangent capacity and
# conductivity never fall below their values there.  Representable in both
# precisions.
_PSI_FLOOR_MIN = -1.0e6


def psi_dry_floor(hydro_config: SoilHydraulicsConfig) -> jnp.ndarray:
    """The solver's dry-side matric-potential floor (see ``_SE_DRY_FLOOR``).

    psi at Se = ``_SE_DRY_FLOOR`` for the active retention curve and (possibly
    per-column) hydraulics, capped at ``_PSI_FLOOR_MIN`` so it stays finite in
    float32.  ``theta_from_psi(psi_dry_floor(h), h)`` is therefore the driest
    water content the Richards step can hold; a state below it gains water on
    its first step.
    """
    floor = psi_from_theta(
        hydro_config.theta_r
        + _SE_DRY_FLOOR * (hydro_config.theta_sat - hydro_config.theta_r),
        hydro_config)
    return jnp.maximum(floor, _PSI_FLOOR_MIN)


def dry_floor(hydro_config: SoilHydraulicsConfig):
    """``(psi_floor, theta_floor)``: the solver's dry floor as a matric
    potential and as the water content it maps to.  The land step measures
    the water the soil can give above ``theta_floor`` (the same curve point
    the solver clips at), not above ``theta_r``."""
    psi_floor = psi_dry_floor(hydro_config)
    return psi_floor, theta_from_psi(psi_floor, hydro_config)


class RichardsConfig(NamedTuple):
    """Configuration for the Richards equation solver.

    The solver runs at most ``max_iter`` damped Picard iterations per time
    step.  A column whose applied iterate changes theta by less than
    ``theta_tol`` in every layer, on an undamped step, is converged and frozen for the
    remaining iterations; a column still unconverged after ``max_iter`` keeps
    its last iterate and is reported in ``RichardsOutput.converged``.
    """
    # On a dry top layer the undamped Picard iterate cycles without converging
    # (moisture capacity -> 0 at the dry end, surface supply cap switching on/off);
    # accepting the 10th iterate put top-layer heads of 1e3-6e4 m and theta up to
    # 2.6 into AMIP runs and created 0.7-7.4 mm of water per such step.  Measured on
    # 35 recorded production steps: 10 iterations undamped -> 21/35 converged, max
    # water error 7.4 mm; 30 iterations at max_dse_per_iter=0.1 -> 32/35, 0.03 mm
    # (measured before the post-solve water take-back below existed; with it the
    # undamped spike conserves water but still leaves theta > theta_sat on top).
    max_iter: int = 30
    theta_tol: float = 1e-6       # convergence: max per-layer |dtheta| per iteration [m3/m3]
    # Damping: scale each column's (soil + surface) Picard psi update by
    # lam = min(1, this / (max_k |dtheta_trial_k| / (theta_sat - theta_r))), where
    # dtheta_trial is the UNDAMPED trial change.  Retention is nonlinear in psi,
    # so the applied theta change is not bounded by this fraction (measured up
    # to 1.04 of the range on a synthetic 180 mm/h rain on dry soil; <= 0.05 on
    # the recorded production columns).  Changes only the path, not the
    # converged solution.
    max_dse_per_iter: float = 0.1
    bottom_bc: str = "free_drainage"  # "free_drainage" or "zero_flux"
    # Surface ponding: max depth [m] held on the surface before it overflows to
    # runoff (overland flow).  Excess precip ponds up to this depth (a coupled
    # surface cell) and infiltrates on later steps; above it, overflows to runoff.
    pond_max: float = 0.05
    # Field-capacity drainage limiter.  Effective saturation S_e = (theta - theta_r)/
    # (theta_sat - theta_r) below which the GRAVITY-drainage flux is suppressed (linear
    # ramp to 0 as S_e -> fc_drain_saturation).  Capillary redistribution + root/evap
    # sinks are untouched.  The unsaturated van-Genuchten K(theta) only becomes small
    # near the -33 kPa point (S_e ~ 0.24 for loam), so the column drains ~0.1 m3/m3 below
    # the field-observed / HTESSEL-CLM5 effective field capacity (S_e ~ 0.55, theta ~0.27
    # for loam); this suppresses gravity drainage at the wetter effective fc so the root
    # zone retains realistic water.  0.0 = OFF (unbounded gravity drainage, backward-
    # compatible).  ~0.5-0.6 = a loam-like effective field capacity.
    fc_drain_saturation: float = 0.0
    # --- hydraulics: frozen-soil ice impedance (CLM5 e_ice, Swenson et al. 2012) ---
    # Conductivity multiplier 10**(-e * ice fraction), ice fraction = ice volume at
    # ice density over porosity.  Read only when the caller passes log_impedance
    # (MultiLayerLand does so whenever soil freeze/thaw is on).  CLM5 value 6.
    ice_impedance_exponent: float = 6.0
    # Conductivity between two layers: "geometric" mean of both, or as CLM5 that of the "mean_wetness"
    # (upper layer's K_sat and exponent at the mean share of the pores that liquid fills).
    interface_conductivity: str = "geometric"
    ice_smoothing: float = 0.1       # relative width of the least pores beside ice (0 = CLM5's hard one)


class RichardsOutput(NamedTuple):
    """Output from the Richards equation solver."""
    psi_new: jnp.ndarray       # (ncol, n_layers) updated matric potential [m]
    theta_new: jnp.ndarray     # (ncol, n_layers) updated water content [m3/m3]
    runoff_surface: jnp.ndarray   # (ncol,) surface runoff [kg/m2/s]
    runoff_subsurface: jnp.ndarray  # (ncol,) subsurface runoff [kg/m2/s]
    n_iter: jnp.ndarray        # (ncol,) Picard iterations applied before convergence (or max_iter)
    surface_water: jnp.ndarray  # (ncol,) updated surface ponding depth [m]
    refill: jnp.ndarray        # (ncol,) part of the imposed draw [m] the column did
    #   NOT supply (the psi dry floor refilled it): the caller must not report it
    water_created: jnp.ndarray  # (ncol,) remaining signed budget residual [m]:
    #   dStorage - (flux_top - sum(sink dz) - runoff) dt - refill
    converged: jnp.ndarray     # (ncol,) bool; False = last iterate kept (residual in water_created)
    refill_roots: jnp.ndarray  # (ncol,) the part of ``refill`` that the root sink drew [m], in
    #   proportion to its share of the draws on the layers at the floor
    flux_top: jnp.ndarray      # (ncol,) net downward flux at the surface [m/s] of the solve: the
    #   argument, with ``evap_slope`` its evaporation at the pore humidity of the last iterate.
    #   The storage closes on this number; the closing moves the top layer of a column that
    #   did not converge a little away from that humidity.


def pore_humidity(psi, T):
    """Relative humidity [-] of the air in the pores of soil at suction ``psi`` [m] and
    temperature ``T`` [K]: Kelvin's equation exp(psi g / (R_v T)), 1 at saturation."""
    return jnp.exp(jnp.minimum(psi * constants.g / (constants.R_v * jnp.maximum(T, 1.0)), 0.0))


def psi_on_curve(psi, theta, active, hydro_config: SoilHydraulicsConfig,
                 dry_floor_psi):
    """Suction head [m] with theta_from_psi(psi) = ``theta``, from the guess ``psi``.

    For the curves whose inverse is only approximate (PDI, Lu).  Halving a bracket
    in ln(-psi) gives a safe start, used where the guess is not closer already.
    Newton steps on the exact forward curve follow, in psi (converges towards
    saturation) and in ln(-psi) (converges on the dry branch, where theta is
    nearly linear in it); the closer one is kept if it improves.  The slope is the
    curve's own derivative: a finite difference in psi is 0 in float32 beyond
    about 1e3 m.  Entries that are not ``active`` return ``psi`` unchanged.

    Derivatives of any order are those of the solved equation (custom_root)."""
    def residual(h):
        return theta_from_psi(h, hydro_config) - theta

    def over_capacity(y, cap):
        ok = active & (cap >= jnp.finfo(cap.dtype).tiny)     # 1 / cap is finite
        return jnp.where(ok, y / jnp.where(ok, cap, 1.0), 0.0)

    def solve(f, out):
        best = jnp.abs(f(out))

        def keep_closer(trial, out, best):
            trial = jnp.clip(trial, dry_floor_psi, 0.0)      # theta in [floor, sat]
            miss = jnp.abs(f(trial))
            return jnp.where(miss < best, trial, out), jnp.minimum(miss, best)

        dry = jnp.broadcast_to(jnp.log(-dry_floor_psi), out.shape).astype(out.dtype)
        wet = jnp.full_like(out, math.log(-_WET_END_PSI))
        for _ in range(_N_PAIR_HALVINGS):
            mid = 0.5 * (dry + wet)
            too_dry = f(-jnp.exp(mid)) < 0.0
            dry, wet = jnp.where(too_dry, mid, dry), jnp.where(too_dry, wet, mid)
        out, best = keep_closer(-jnp.exp(0.5 * (dry + wet)), out, best)
        for _ in range(_N_PAIR_NEWTON):
            miss, cap = jax.jvp(f, (out,), (jnp.ones_like(out),))
            step = over_capacity(-miss, cap)
            below = jnp.minimum(out, _WET_END_PSI)
            in_log = below * jnp.exp(jnp.clip(step / below, -1.0, 1.0))
            out, best = keep_closer(out + step, *keep_closer(in_log, out, best))
        return out

    root = jax.lax.custom_root(residual, jnp.where(active, psi, -1.0), solve,
                               lambda g, y: over_capacity(y, g(jnp.ones_like(y))))
    return jnp.where(active, root, psi)


def solve_richards(
    psi: jnp.ndarray,
    theta: jnp.ndarray,
    grid: SoilGrid,
    hydro_config: SoilHydraulicsConfig,
    richards_config: RichardsConfig,
    flux_top: jnp.ndarray,
    sink: jnp.ndarray,
    dt: float,
    surface_water: jnp.ndarray | None = None,
    log_impedance: jnp.ndarray | None = None,
    ice_volume: jnp.ndarray | None = None,
    evap_slope: jnp.ndarray | None = None,
    T_top: jnp.ndarray | None = None,
    rock: jnp.ndarray | None = None,
) -> RichardsOutput:
    """Solve the Richards equation for one time step.

    Parameters
    ----------
    psi : jnp.ndarray
        Matric potential [m], shape (ncol, n_layers).
    theta : jnp.ndarray
        Volumetric water content [m3/m3], shape (ncol, n_layers).
    grid : SoilGrid
        Vertical soil grid.
    hydro_config : SoilHydraulicsConfig
        Hydraulic property parameters.
    richards_config : RichardsConfig
        Solver parameters.
    flux_top : jnp.ndarray
        Net downward flux at surface [m/s] (precip - evap in water depth).
        Shape (ncol,).
    sink : jnp.ndarray
        Root water uptake [m3/m3/s], shape (ncol, n_layers).
    dt : float
        Time step [s].
    surface_water : jnp.ndarray, optional
        Surface ponding depth at time n [m], shape (ncol,).
    log_impedance : jnp.ndarray, optional
        Natural log of a per-layer conductivity multiplier, shape (ncol, n_layers)
        (frozen-soil ice impedance, -e ln10 * ice fraction).  Held fixed through the
        Picard loop.  Applied to the interface conductivity (log-form geometric
        mean), the surface infiltration conductance (top layer's factor) and the
        free-drainage bottom flux (bottom layer's factor).  None = no factor, the
        original code path.
    ice_volume : jnp.ndarray, optional
        Same shape: volume of ice per volume of soil, fixed in the step (CLM5).  ``psi`` and
        ``theta`` (in and out) are then those of the LIQUID water alone, on the curves of
        :func:`hydraulics_beside_ice`: water moves towards freezing soil.  The surface keeps the
        saturated conductivity of all pores with the ice impedance, as CLM5's infiltration.
    evap_slope : jnp.ndarray, optional
        Evaporation [m/s, >= 0] per unit of pore humidity of the top layer, shape (ncol,).
        ``flux_top`` holds the evaporation at the humidity of the START of the step; with
        this slope the solve takes it at the humidity of the END, together with the water.
        A thin dry layer needs that: half an hour of evaporation takes its humidity from
        0.5 to 0, so with the humidity of the start the flux goes on and off every other
        step.  KNOWN DIFFERENCE: CLM5 (CanopyTemperatureMod) takes the start, with a top
        layer of 2 cm against 3 mm here.  None = ``flux_top`` as given.
    T_top : jnp.ndarray, optional
        Temperature of the top layer [K] for that humidity.
    rock : jnp.ndarray, optional
        Same shape as ``theta``, True for layers of rock: water that an unconverged solve lost or
        created is not settled there.  ``log_impedance`` must keep the flow out of them.

    Returns
    -------
    RichardsOutput
    """
    # Static dispatch on the retention curve for the post-solve psi update: PDI /
    # Lu invert theta -> psi only approximately, so their adjusted psi is SHIFTED
    # by the inverse's difference; exact-inverse curves keep the exact reset.
    _curve = hydro_config.retention_curve
    if _curve in ("pdi", "lu"):
        _shift_psi = True
    elif _curve in ("van_genuchten", "clapp_hornberger", "campbell", "brooks_corey"):
        _shift_psi = False
    else:
        raise ValueError(f"solve_richards: unknown retention curve scheme {_curve!r}")

    ncol = psi.shape[0]
    dz = grid.dz                  # (nlayers,)
    dz_if = grid.dz_interface     # (nlayers-1,)

    theta_n = theta  # θ at time level n (saved for mass conservation)

    # Depth-decay of saturated conductivity (Niu et al. 2005): K_sat(z) =
    # K_sat * exp(-z/k_sat_decay_m), applied per layer to the WHOLE K(theta) curve
    # to impede drainage OUT OF the root zone.  0.0 = disabled (uniform K, exact
    # backward-compat).  Static Python gate on the config float (feature switch).
    if hydro_config.k_sat_decay_m > 0.0:
        _kdecay = jnp.exp(-grid.z_node / hydro_config.k_sat_decay_m)   # (nlayers,)
    else:
        _kdecay = jnp.ones_like(grid.z_node)

    # --- Coupled surface ponding cell (ParFlow/CliMA overland store) ---
    # A surface water store h_s [m] is solved IMPLICITLY together with the soil
    # column.  The surface<->soil flux is an internal Darcy face flux
    #     q01 = K_sat * ((h_s - psi_0) / half0 + 1),
    # so a DRY surface (psi_0 << h_s) infiltrates fast via its suction (recharge),
    # and a SATURATED surface infiltrates at ~K_sat (the over-saturation drains DOWN,
    # not back up).  Because q01 enters the surface-cell balance and the layer-0
    # balance with OPPOSITE signs, the column water budget closes BY CONSTRUCTION at
    # convergence, with no Hortonian infiltration cap, no theta clip, and no max()
    # mass-creation (the codex-flagged failure modes of the decoupled Robin BC).
    # h_s is eliminated by a Schur complement folded into layer-0's diagonal + rhs;
    # the surface balance is  dh_s/dt = flux_top - q01.  Overland runoff is NOT in
    # this balance: after Picard the converged h_s is split into pond (<= pond_max)
    # and runoff (the excess), which keeps  pond_new + runoff*dt == h_s  exactly.
    _half0 = 0.5 * dz[0]
    # Top-layer saturated conductivity, per column.  Broadcast K_sat against the
    # full (ncol, nlayers) state exactly as hydraulic_conductivity does, then take
    # layer 0 — this handles scalar, (ncol,1), (ncol,nlayers) and (nlayers,) configs
    # identically and never mis-maps layer variation onto columns (codex).
    _Ksat = jnp.broadcast_to(hydro_config.K_sat, theta.shape)[:, 0] * _kdecay[0]  # (ncol,)
    if log_impedance is not None:
        _Ksat = _Ksat * jnp.exp(log_impedance[:, 0])   # frozen top layer impedes infiltration
    # CFL cap on the surface infiltration conductivity (stability at high K_sat).
    # The Robin infiltration q01 = _Ksat*((h_s-psi0)/half0 + 1) drives the layer-0
    # Schur update EXPLICITLY (rhs_0 += q01/dz0) and its linearized conductance
    # _Kc = _Ksat/half0 sets the surface coupling; with _Ksat >> dz0/dt (a sandy
    # K_sat ~ 4e-5 m/s at a 30-min step) that explicit source moves more than one
    # top cell of water per iteration and psi_0/theta_0 diverge via the unbounded
    # specific-storage term.  Cap _Ksat at the resolvable rate 0.9*dz0/dt — the same
    # CFL bound applied to the interior grav flux (K_half) below and the bottom
    # drainage (K_bot).  No-op for loam (K_sat ~ 3e-6 << dz0/dt); the water the
    # capped surface cannot infiltrate stays as ponding and leaves as overland
    # runoff in the post-Picard split, so mass is conserved.  z convention: dz>0
    # downward, q01>0 downward into the soil.
    _Ksat = jnp.minimum(_Ksat, _CFL_SAFETY * dz[0] / dt)
    _Kc = _Ksat / _half0                                    # surface conductance [1/s]
    _open = hydro_config                                    # all pores
    if ice_volume is not None:
        hydro_config = hydraulics_beside_ice(hydro_config, ice_volume, richards_config.ice_smoothing)
    if richards_config.interface_conductivity not in ("geometric", "mean_wetness"):
        raise ValueError(f"Unknown RichardsConfig.interface_conductivity {richards_config.interface_conductivity!r}; "
                         "expected 'geometric' or 'mean_wetness'")
    if richards_config.interface_conductivity == "mean_wetness" and _curve != "clapp_hornberger":
        raise ValueError("interface_conductivity='mean_wetness' needs retention_curve='clapp_hornberger'")
    _pond_max = richards_config.pond_max
    # Default zero pond carries flux_top's dtype so it never widens _work_dtype on its
    # own in a mixed-precision run (codex dtype hygiene; matches the _work_dtype care).
    h_s0 = (jnp.zeros_like(flux_top) if surface_water is None
            else jnp.broadcast_to(surface_water, (ncol,)))   # pond at time n [m]

    # Max infiltration the surface can supply this step [m/s] = existing pond drained
    # in one step + net input.  When flux_top < -h_s0/dt (evaporative demand exceeds
    # the pond), _avail_rate < 0 and the cap forces q01 < 0 — i.e. water flows soil ->
    # surface -> atmosphere.  That is the intended BARE-SOIL EVAPORATION: with no pond
    # the demand is met from the soil, and the cell reduces to the old Neumann flux_top
    # top BC (q01 == flux_top).  A demand the dry column cannot supply ends at the
    # psi dry floor, which refills it; that refill is returned as ``refill`` so the
    # caller reports only the water the soil actually gave.
    _flux_start = flux_top
    _h_start = None if evap_slope is None else pore_humidity(psi[:, 0], T_top)

    def _top_flux(psi0):
        """Net downward surface flux [m/s] at top-layer suction ``psi0``, and the rise of its
        evaporation per metre of ``psi0`` [1/s]: none in saturated soil, where a pond makes
        the step of the suction large and the straight line would debit water of its own."""
        if evap_slope is None:
            return _flux_start, 0.0
        h = pore_humidity(psi0, T_top)
        return (_flux_start - evap_slope * (h - _h_start),
                jnp.where(psi0 < jnp.broadcast_to(_h_sat, psi.shape)[:, 0],
                          evap_slope * h * constants.g / (constants.R_v * T_top), 0.0))

    def _surface_terms(h_s, psi0):
        """Return q01 (infiltration into layer 0 [m/s]), its conductance Kc_eff =
        -dq01/dpsi0, the surface residual R_s, and D_s = dR_s/dh_s, at the iterate.

        q01 is the Darcy flux K_sat*((h_s-psi0)/half0 + 1) CAPPED at the available
        surface supply (existing pond + net input).  The cap is the nonnegative-depth
        complementarity: with no pond and no input the supply is 0, so a dry surface
        cannot drive phantom suction-infiltration into the soil (which would create
        water).  The mirror cap forbids EXFILTRATION: the link is negative only
        when psi0 exceeds the pond's hydrostatic head, i.e. a saturated layer under
        excess pressure, and relieving that pressure moves only elastic water
        (S_s*theta_sat*dpsi*dz0 ~ 1e-10 m); a column with no lateral inflow has no
        return flow to represent.  An unconverged iterate with a large positive
        psi0 otherwise pumped water the soil never had into h_s, and the post-Picard
        split reported it as runoff.  The one upward flow is the evaporative demand
        (_avail_rate < 0) the supply cap already forces.  Capped either way, q01 is
        constant in (h_s, psi0) so its conductance is 0, but for the evaporation's own
        ``dE`` = -dq01/dpsi0 where q01 is the supply."""
        _flux, dE = _top_flux(psi0)
        _avail_rate = h_s0 / dt + _flux
        q01_robin = _Ksat * ((h_s - psi0) / _half0 + 1.0)
        q01_min = jnp.minimum(0.0, _avail_rate)
        capped = (q01_robin > _avail_rate) | (q01_robin < q01_min)
        q01 = jnp.clip(q01_robin, q01_min, _avail_rate)
        Kc_eff = jnp.where(capped, 0.0, _Kc)                 # -dq01/dpsi0 = dq01/dh_s
        # No overland-runoff sink in the surface balance: h_s accumulates the full
        # (input - infiltration), and the post-Picard step splits the converged
        # h_s into pond (<= pond_max) and runoff (the excess).  Putting the runoff
        # in the balance HERE would drain water the reported runoff cannot see
        # (h_s would converge to ~pond_max, so max(h_s-pond_max,0) reads ~0) — a
        # silent leak.  Splitting post-hoc keeps pond_new + runoff*dt == h_s exactly.
        R_s = (h_s - h_s0) / dt - _flux + q01
        D_s = 1.0 / dt + Kc_eff                              # dR_s/dh_s (>0)
        dE = jnp.where((q01_robin > _avail_rate) | (_avail_rate <= 0.0), dE, 0.0)
        return q01, Kc_eff, R_s, D_s, dE

    if richards_config.bottom_bc not in ("free_drainage", "zero_flux"):
        raise ValueError(
            f"Unknown Richards bottom_bc {richards_config.bottom_bc!r}; "
            "expected one of: 'free_drainage', 'zero_flux'."
        )

    # --- Picard iteration ---
    psi_m = psi  # iterate

    _psi_dry_floor, _theta_floor = dry_floor(hydro_config)
    _h_sat = saturation_head(hydro_config)

    _log_K = log_impedance

    def _between_layers(K_m, theta_m):
        """Conductivity [m/s] at the interfaces, (ncol, nlayers-1)."""
        if richards_config.interface_conductivity == "geometric":
            return interblock_K(K_m[:, :-1], K_m[:, 1:], *(
                () if _log_K is None else (_log_K[:, :-1], _log_K[:, 1:])))
        filled = jnp.clip(theta_m / _open.theta_sat, _LEAST_WETNESS, 1.0)
        upper = lambda x: jnp.broadcast_to(x, theta_m.shape)[:, :-1]                      # noqa: E731
        K = upper(_open.K_sat * _kdecay) * (0.5 * (filled[:, :-1] + filled[:, 1:])) ** (2.0 * upper(_open.b_ch) + 3.0)
        return K if _log_K is None else K * jnp.exp(0.5 * (_log_K[:, :-1] + _log_K[:, 1:]))

    def _bottom_drain_K(K_m):
        """Free-drainage bottom conductivity, CFL-capped: ONE expression shared by
        the rhs debit, the carried runoff diagnostic and its pre-loop seed, so the
        reported drainage is the debited drainage."""
        K_b = K_m[:, -1]
        if _log_K is not None:
            K_b = K_b * jnp.exp(_log_K[:, -1])
        return jnp.minimum(K_b, _CFL_SAFETY * dz[-1] / dt)

    def picard_body(m, carry):
        h_s_m, psi_m, theta_m, k_bot_m, done_m, n_it_m, turn_m, reach_m = carry

        # Recompute hydraulic properties at current iterate
        K_m = hydraulic_conductivity(psi_m, theta_m, hydro_config) * _kdecay[None, :]  # (ncol, nlayers)
        C_m = moisture_capacity(psi_m, theta_m, hydro_config)       # (ncol, nlayers)

        K_half = _between_layers(K_m, theta_m)

        # CFL flux limiter (stability at high K_sat).  The gravity-drainage flux
        # is applied EXPLICITLY (grav_flux term in the rhs below), so it must not
        # move more than one cell of water per step: K_half * dt / dz <= 1.  For a
        # 30-min step a high-K sandy soil (K_sat ~ 4e-5 m/s >> dz/dt) violates this
        # and psi/theta run away via the UNBOUNDED specific-storage term (theta =
        # theta_sat + S_s*theta_sat*psi has no upper clip).  Cap the interface
        # conductivity at 0.9*min(dz_adjacent)/dt.  No-op for low-K soils
        # (loam K_sat ~ 3e-6 << dz/dt); mass-conserving (the excess drainage is
        # simply deferred to the next step, not discarded).
        K_half = jnp.minimum(K_half, _CFL_SAFETY * jnp.minimum(dz[:-1], dz[1:]) / dt)

        # Field-capacity gravity-drainage limiter (config-gated; 0.0 = off, exact no-op).
        # Suppress the GRAVITY flux below the effective field capacity S_e so the root
        # zone retains realistic water: the van-Genuchten K(theta) only vanishes near the
        # -33 kPa point (S_e ~ 0.24 for loam), ~0.1 m3/m3 drier than the field-observed /
        # HTESSEL-CLM5 effective fc (S_e ~ 0.55).  Capillary redistribution + root/evap
        # sinks are UNTOUCHED (only K_grav, not coeff/K_half, is scaled).  Linear ramp
        # K_grav: 0 at S_e = fc_drain_saturation -> K_half at S_e = 1.  Since K_grav <=
        # K_half, the explicit gravity flux stays CFL-bounded.
        if richards_config.fc_drain_saturation > 0.0:
            _se = jnp.clip(
                (theta_m - hydro_config.theta_r)
                / jnp.maximum(hydro_config.theta_sat - hydro_config.theta_r, 1e-6),
                0.0, 1.0)                                         # (ncol, nlayers)
            _f_drain = jnp.clip(
                (_se - richards_config.fc_drain_saturation)
                / (1.0 - richards_config.fc_drain_saturation), 0.0, 1.0)
            # downward gravity flux at interface k+1/2 drains the UPPER layer k
            K_grav = K_half * _f_drain[:, :-1]                    # (ncol, nlayers-1)
        else:
            _f_drain = None
            K_grav = K_half

        # Build tridiagonal system: [C/dt + A] * dpsi = rhs
        # A is the diffusion operator from Darcy's law

        # Diffusion coefficients
        coeff = K_half / dz_if  # (ncol, nlayers-1)

        # Diagonal: C/dt + contributions from above and below interfaces
        diag = C_m / dt
        # From interface above (k-1/2): for layers 1..nlayers-1
        diag = diag.at[:, 1:].add(coeff / dz[1:])
        # From interface below (k+1/2): for layers 0..nlayers-2
        diag = diag.at[:, :-1].add(coeff / dz[:-1])

        # Sub-diagonal: -K_{k-1/2} / (dz_if * dz_k)
        sub = -coeff / dz[1:]  # (ncol, nlayers-1)

        # Super-diagonal: -K_{k+1/2} / (dz_if * dz_k)
        sup = -coeff / dz[:-1]  # (ncol, nlayers-1)

        # RHS for the Picard iteration on dpsi = psi^{m+1} - psi^m:
        #   [C/dt - L^m] · dpsi = L^m psi^m - (theta^m - theta^n)/dt
        #                         + grav_div - sink + BCs
        # The previous formulation omitted the L^m psi^m term, so the
        # converged solution satisfied (theta - theta^n)/dt = grav_div
        # − sink + BCs — i.e. *gravity-drainage only*, with no capillary
        # redistribution.  Adding L^m psi^m closes the equation back to
        # the full Richards form (Celia 1990, eq. 17).
        rhs = -(theta_m - theta_n) / dt - sink

        # L^m psi^m as a flux divergence using the same coefficients
        # as the LHS matrix.  Express as
        #     (L psi)_k = (F_in_k − F_out_k) / dz_k
        # with F_{k+1/2} = coeff_k · (psi_k − psi_{k+1}) the downward
        # Darcy flux (index-increasing-downward grid) at interface
        # k+1/2: positive F drains layer k into deeper layer k+1.
        # Boundary cells (k=0 and
        # k=N-1) naturally pick up only one flux contribution (the
        # missing interface flux is replaced by the explicit Neumann
        # BCs added below).  Two pads + one subtraction keeps the
        # trace size minimal vs. computing each flux side separately.
        F_iface = coeff * (psi_m[:, :-1] - psi_m[:, 1:])  # (ncol, N-1)
        F_in = jnp.pad(F_iface, ((0, 0), (1, 0)))
        F_out = jnp.pad(F_iface, ((0, 0), (0, 1)))
        rhs = rhs + (F_in - F_out) / dz

        # Gravitational flux: K_{k+1/2} enters from above, exits below.
        # Use ``jnp.pad`` instead of ``zeros + .at[].set`` — one Pad
        # HLO op vs alloc-then-scatter.  This block fires every Picard
        # iteration (up to 10) inside the land step.
        # Gravity flux uses K_grav (= K_half, or field-capacity-limited when the drainage
        # limiter is on).  The capillary diffusion above keeps the full K_half (coeff).
        K_half_in = K_grav / dz[1:]
        K_half_out = K_grav / dz[:-1]
        grav_flux_in = jnp.pad(K_half_in, ((0, 0), (1, 0)))
        grav_flux_out = jnp.pad(K_half_out, ((0, 0), (0, 1)))
        rhs = rhs + (grav_flux_in - grav_flux_out)

        # Top BC: coupled surface ponding cell, eliminated by a Schur complement.
        # The surface unknown h_s satisfies  D_s*dh_s - Kc*dpsi_0 = -R_s ; eliminating
        # dh_s = (-R_s + Kc*dpsi_0)/D_s folds into layer 0:
        #   diag_0 += Kc/dz0 * (1 - Kc/D_s)      (implicit infiltration conductance,
        #                                         damped by the surface storage)
        #   rhs_0  += q01/dz0 - Kc*R_s/(dz0*D_s) (explicit infiltration + storage)
        # q01 appears with opposite signs in the surface and layer-0 balances, so the
        # eliminated system is mass-conservative by construction.
        # Kc_eff is the LINEARIZED conductance -dq01/dpsi0 (= _Kc when the Darcy flux
        # is below the surface supply, 0 when capped) — use it, not _Kc, so a capped
        # (supply-limited) cell decouples from the soil and adds only an explicit
        # source q01/dz0, conserving exactly.
        q01_m, Kc_m, R_s_m, D_s_m, dE_m = _surface_terms(h_s_m, psi_m[:, 0])
        diag = diag.at[:, 0].add(Kc_m / dz[0] * (1.0 - Kc_m / D_s_m) + dE_m / dz[0])
        rhs = rhs.at[:, 0].add(q01_m / dz[0] - Kc_m * R_s_m / (dz[0] * D_s_m))

        # Bottom BC
        if richards_config.bottom_bc == "free_drainage":
            # Gravitational flux only: q_bottom = K_N (downward, z>0 down).  Applied
            # EXPLICITLY (rhs term), so CFL-cap it at the resolvable rate 0.9*dz_N/dt
            # exactly as the interior grav flux and the surface infiltration above.
            # dz_N is the thick bottom layer, so this rarely bites, but keeps every
            # explicit K path bounded so a high-K profile cannot drain > one cell/step.
            K_bot = _bottom_drain_K(K_m)
            if _f_drain is not None:
                K_bot = K_bot * _f_drain[:, -1]   # field-capacity limit at the bottom too
            rhs = rhs.at[:, -1].add(-K_bot / dz[-1])
        # zero_flux: no additional term (natural BC)

        # Solve tridiagonal system: a*dpsi[k-1] + b*dpsi[k] + c*dpsi[k+1] = rhs
        # Assemble full arrays for Thomas algorithm via ``jnp.pad``
        # (one HLO op each vs ``zeros + .at[].set``).
        a_full = jnp.pad(sub, ((0, 0), (1, 0)))
        c_full = jnp.pad(sup, ((0, 0), (0, 1)))

        dpsi = thomas_solve(a_full, diag, c_full, rhs)

        # Recover the surface-cell increment from the Schur relation, then update.
        dh_s = (-R_s_m + Kc_m * dpsi[:, 0]) / D_s_m
        # Damp the whole column update (soil and surface cell together, so the
        # Schur relation still holds) by the factor that would cap the UNDAMPED
        # trial theta change at max_dse_per_iter of the theta range.  The trial
        # change is the one the update below APPLIES: theta + C*dpsi (the
        # linearised storage change) clipped to the bounds the update clips to,
        # NOT theta(psi + dpsi) - theta: on a dry layer the psi step is the flux
        # change divided by a collapsing capacity, so the psi-based trial is
        # enormous, lam -> 0 and the column crawls to max_iter unconverged while
        # C*dpsi itself is small and bounded by the fluxes (measured on the
        # global-run spike cell: 1 mm/h of rain, 30 iterations unconverged with
        # the psi-based trial; converged in 20 with this one).  Clipped like the
        # update so a layer held at the dry floor under a draw (its whole C*dpsi
        # clipped away) counts as no change and the column can converge.  The
        # PDI / Lu curves keep the psi update (their theta -> psi inverse is
        # approximate; stepping in theta and inverting every iterate decoupled
        # theta from psi by ~0.05), hence the psi-based trial.
        theta_span = jnp.broadcast_to(hydro_config.theta_sat - hydro_config.theta_r,
                                      theta_m.shape)

        def _theta_cap(h_s):
            # Water a layer holds at the hydrostatic head of the pond, z_k + h_s.
            psi_ceiling = (grid.z_node.astype(psi_m.dtype)[None, :]
                           + jnp.maximum(h_s, 0.0)[:, None])
            return theta_from_psi(psi_ceiling, hydro_config)

        def _theta_update(dpsi, h_s_new):
            theta_lin = theta_m + C_m * dpsi
            # Bounds.  Below: the config-aware dry floor (see _SE_DRY_FLOOR).
            # Above: the water the layer holds at the hydrostatic head of the
            # pond this iterate leaves, z_k + h_s (so the top layer never sits
            # above the head the next iterate's surface link sees): no legitimate
            # state exceeds it (a pond or a water table sits exactly on it), any
            # residual overshoot does.
            theta_cap = _theta_cap(h_s_new)
            # Water above the cap is not discarded: it backs up into the layer
            # above where that one has room, on up the column otherwise, and
            # from layer 0 onto the surface store (CLM's excess-water cascade),
            # so EVERY iterate conserves water.  A clip that lost the surplus had
            # the surface balance re-request it next iteration, a 2-cycle that
            # left the step unconverged and the budget open.
            _dz_b = dz[None, :]
            room = jnp.maximum(theta_cap - theta_lin, 0.0) * _dz_b              # [m]
            over = jnp.maximum(theta_lin - theta_cap, 0.0) * _dz_b              # [m]
            theta_lin = theta_lin - over / _dz_b
            carry = jnp.zeros_like(h_s_new)
            _cols = [None] * psi_m.shape[1]
            for k in range(psi_m.shape[1] - 1, -1, -1):                     # deepest first
                carry = carry + over[:, k]
                take = jnp.minimum(carry, room[:, k])
                _cols[k] = theta_lin[:, k] + take / dz[k]
                carry = carry - take
            theta_lin = jnp.stack(_cols, axis=1)
            h_s_new = h_s_new + carry
            theta_new = jnp.clip(theta_lin, _theta_floor, theta_cap)
            # psi from theta (the elastic inverse above theta_sat), kept finite
            # in the working precision at the dry end (see _PSI_FLOOR_MIN).  A
            # layer AT the theta floor is pinned to the psi floor exactly, so the
            # post-solve floor test does not hinge on round-off of the inverse.
            psi_new = jnp.maximum(psi_from_theta(theta_new, hydro_config), _psi_dry_floor)
            psi_new = jnp.where(theta_new <= _theta_floor, _psi_dry_floor, psi_new)
            return theta_new, psi_new.astype(psi_m.dtype), h_s_new

        if _shift_psi:
            theta_try = theta_from_psi(jnp.maximum(psi_m + dpsi, _psi_dry_floor), hydro_config)
        else:
            theta_try = jnp.clip(theta_m + C_m * dpsi, _theta_floor, _theta_cap(h_s_m + dh_s))
        # The largest change is picked by its layer.  JAX divides the slope of jnp.max by the
        # number of layers equal to the maximum, which is 0 where the compiler rounds the
        # changes differently in the two places it computes them (0 / 0 = NaN).
        dse_layer = jnp.abs(theta_try - theta_m) / theta_span
        dse_try = jnp.take_along_axis(
            dse_layer, jnp.argmax(dse_layer, axis=1, keepdims=True), axis=1)[:, 0]
        # limit / max(dse, limit): equals min(1, limit/dse) without a tiny-
        # denominator division whose float32 VJP overflows (0 * inf = NaN).
        lam = richards_config.max_dse_per_iter / jnp.maximum(
            dse_try, richards_config.max_dse_per_iter)
        if evap_slope is not None:
            # Where the evaporation follows the humidity the iterates can cycle: from 0.8
            # the tangent leads past the dry floor, where nothing evaporates, and from
            # there back to the start.  Every time the step of the top layer turns round,
            # halve the change of humidity one iterate may make (it steers the iterates like
            # ``lam``; the balance they converge to does not know it).
            turn = jnp.sign(dpsi[:, 0])
            reach_m = jnp.where(turn * turn_m < 0.0, 0.5 * reach_m, reach_m)
            change = jnp.abs(pore_humidity(
                psi_m[:, 0] + dpsi[:, 0] if _shift_psi
                else psi_from_theta(theta_try, hydro_config)[:, 0], T_top)
                - pore_humidity(psi_m[:, 0], T_top))
            lam = jnp.minimum(lam, reach_m / jnp.maximum(change, reach_m))
            turn_m = turn
        # Beside ice the cap on the liquid can hand water up and take it back for ever, in a
        # cycle of a few iterates: half steps end that.
        share = jnp.where(m < _FULL_STEPS, 1.0, 0.5) if ice_volume is not None else 1.0
        dpsi = dpsi * (lam * share)[:, None]
        dh_s = dh_s * (lam * share)
        h_s_new = h_s_m + dh_s

        # Update in THETA, the storage change the linearised balance solved for,
        # then psi from theta (converged columns are frozen below).  C*dpsi is
        # bounded by the fluxes (~ rain*dt/dz); psi + dpsi is that same change
        # divided by a capacity that collapses like Se^(b+1) at the dry end of a
        # Clapp-Hornberger soil (C/dt ~ 1e-16 1/s at theta = 0.015, b = 7).  From
        # there 1 mm of rain on a 3 mm layer gave dpsi ~ +1e10 m: a positive
        # pressure the elastic branch turned into water and the surface link into
        # runoff (the dry-season runoff spikes of the global runs).  The dry floor
        # cannot catch that: it bounds the drying direction.  A saturated layer
        # that drains (a falling water table) had the mirror problem: its elastic
        # capacity is just as tiny and the psi step overshot to a deeply dry psi.
        # theta(psi) is strictly increasing through saturation (its elastic branch
        # starts at the saturation head, see soil_hydraulics.saturation_head), so
        # psi_from_theta is its inverse and the fixed point is unchanged: the
        # discrete balance with theta = theta(psi).
        if _shift_psi:
            # PDI / Lu (approximate inverse): main's psi update, unchanged.
            psi_new = jnp.maximum(psi_m + dpsi, _psi_dry_floor)
            theta_new = theta_from_psi(psi_new, hydro_config)
        else:
            theta_new, psi_new, h_s_new = _theta_update(dpsi, h_s_new)

        # Carry the bottom-layer K THIS iteration's rhs actually DEBITED: the
        # CFL-capped free-drainage flux jnp.minimum(K_m[:,-1], 0.9*dz_N/dt) — the
        # SAME expression the free-drainage bottom BC used above — NOT the raw
        # K_m[:,-1].  After the loop the last value is the drainage the solve
        # removed from the column; carrying the uncapped K (or re-evaluating at
        # psi_final) would over-report when the CFL cap binds and leave a spurious
        # budget residual (in - out - dstorage != 0).  K_m is evaluated on the FULL
        # (ncol, nlayers) state, so layer-varying K_sat configs pair the bottom psi
        # with the RIGHT layer's K_sat.  (Capped value is inert for the zero_flux BC,
        # whose runoff_subsurface is 0 regardless.)
        # Diagnostic bottom drainage MUST equal the flux the rhs actually debited above
        # (incl. the field-capacity limiter), else runoff_subsurface over-reports and the
        # water budget (in - out - dstorage) leaves a residual.
        _k_bot_diag = _bottom_drain_K(K_m)
        if _f_drain is not None:
            _k_bot_diag = _k_bot_diag * _f_drain[:, -1]
        # Converged columns keep their state for the rest of the loop; a column
        # converges on an undamped step whose applied theta change (after the
        # dry-floor clamp) is below theta_tol in every layer.
        conv = (lam >= 1.0) & (
            jnp.max(jnp.abs(theta_new - theta_m), axis=1) < richards_config.theta_tol * share)
        # where() masks the frozen lane's cotangent but not a NaN made upstream
        # in it: keep every division in this body finite at a converged state.
        h_s_new = jnp.where(done_m, h_s_m, h_s_new)
        psi_new = jnp.where(done_m[:, None], psi_m, psi_new)
        theta_new = jnp.where(done_m[:, None], theta_m, theta_new)
        _k_bot_diag = jnp.where(done_m, k_bot_m, _k_bot_diag)
        n_it_new = jnp.where(done_m, n_it_m, n_it_m + 1.0)
        return (h_s_new, psi_new, theta_new, _k_bot_diag, done_m | conv, n_it_new,
                turn_m, reach_m)

    theta_m_init = theta_from_psi(psi_m, hydro_config)

    # The Picard body upcasts ``psi_m + dpsi`` to the working precision implied
    # by EVERY float that feeds the Thomas solve (the grid spacings, the
    # infiltration/sink forcing, and the van-Genuchten hydraulics via
    # ``theta_m_init``), so the fori_loop OUTPUT carry is that dtype.  If the
    # soil state arrives as float32 in an x64 run (a downcast somewhere upstream
    # between coupled segments), the INPUT carry would be float32 while the
    # output is float64 -> "scan body carry input and output must have equal
    # types" at compile.  Promote the initial carry to the result type of all
    # those contributors so input == output for ANY input precision — narrowing
    # this to ``(psi_m, dz)`` alone would still mismatch a mixed-dtype config
    # whose hydraulics are wider than ``dz`` (codex).  Byte-identical for a
    # uniform float64 / true float32 run.
    _work_dtype = jnp.result_type(
        psi_m, theta_n, theta_m_init, dz, dz_if, flux_top, _Ksat, h_s0, sink,
        *(x for x in (_log_K, evap_slope, T_top) if x is not None))
    _psi_c0 = psi_m.astype(_work_dtype)
    _theta_c0 = theta_m_init.astype(_work_dtype)
    # Seed for the K_bot diagnostic carry: the bottom-layer drainage K at the
    # initial state, mirroring the loop body's carried expression EXACTLY (kdecay
    # applied, then CFL-capped) so its dtype matches the loop output (carry
    # input/output dtypes must agree).  Overwritten on the first iteration; only
    # reachable as-is for the degenerate max_iter=0.
    _K_bot0 = _bottom_drain_K(
        hydraulic_conductivity(_psi_c0, _theta_c0, hydro_config) * _kdecay[None, :])
    h_s_final, psi_final, theta_final, K_bot_solve, converged, n_iter_final, *_ = jax.lax.fori_loop(
        0, richards_config.max_iter,
        picard_body,
        (h_s0.astype(_work_dtype), _psi_c0, _theta_c0, _K_bot0,
         jnp.zeros(ncol, dtype=bool), jnp.zeros(ncol, dtype=_work_dtype),
         jnp.zeros(ncol, dtype=_work_dtype), jnp.ones(ncol, dtype=_work_dtype)),
    )

    # The surface flux of the solved state; the budget below closes on this one number.
    flux_top = _top_flux(psi_final[:, 0])[0]
    evap_end = None if evap_slope is None else evap_slope * pore_humidity(psi_final[:, 0], T_top)

    # Surface store + overland runoff, split from the converged surface cell.  The
    # surface balance R_s = 0 gives dh_s/dt = flux_top - q01, so the soil's +q01 and
    # the pond's -q01 cancel and d(soil + pond) = flux_top - sink - drainage exactly.
    # The cap q01 <= h_s0/dt + flux_top guarantees h_s_final >= 0 AT convergence; for
    # a column that did not converge within max_iter iterations, h_s_final can dip slightly
    # negative on Picard slack.  Clamping that to 0 would CREATE water (codex), so the
    # negative slack (the over-infiltration the pond could not actually supply) is
    # un-infiltrated from the soil column below — distributed across all layers by
    # available water (theta - theta_r) so no layer is driven below theta_r.  In the
    # normal case (avail_total >= pond_deficit) the full slack is removed, so
    # pond_new + runoff*dt + soil_debit == h_s_final exactly, conserving regardless of
    # Picard convergence; the degenerate all-at-theta_r remainder is a bounded
    # O(slack) residual (see the distribution block below).
    h_pos = jnp.maximum(h_s_final, 0.0)
    pond_deficit = h_pos - h_s_final                        # = max(-h_s_final, 0) >= 0
    runoff_surface = jnp.maximum(h_pos - richards_config.pond_max, 0.0) / dt
    surface_water_new = jnp.minimum(h_pos, richards_config.pond_max)
    # Un-infiltrate the (Picard-slack) over-draw so the pond clamp creates no
    # water.  Distribute the debit across the WHOLE soil column, weighted by each
    # layer's available water (theta - theta_r) and capped so NO layer is driven
    # below theta_r.  The former ``theta_final.at[:,0].add(-pond_deficit/dz[0])``
    # dumped the entire debit into the THIN top layer, whose tiny capacity
    # (dz[0] ~ 2 cm) made a harsh cold-start slack drive theta_0 hugely NEGATIVE
    # -> van-Genuchten psi/K blow up -> the surface q_sat/beta go garbage -> the
    # coupled SEB / atmosphere NaN.  The deep column holds ample water, so in
    # practice the FULL debit is removed (avail_total >> pond_deficit for a deep
    # 3 m column), so this is EXACTLY as conservative as the old single-layer
    # debit -- same total water removed, just spread -- to machine precision.
    # Only in the degenerate case where EVERY layer is already at theta_r AND the
    # Picard slack is large (essentially never) is the un-suppliable remainder
    # (pond_deficit - avail_total) left in the soil as a bounded O(Picard-slack)
    # mass residual rather than forced out: when a deficit exists (h_s_final < 0)
    # the surface pond and overland runoff are ALREADY zero, so there is no
    # reservoir to debit the remainder to, and pushing theta < theta_r is exactly
    # the NaN this fix removes.  That bounded residual is a strict improvement
    # over the old code (which drove theta far negative); tighten it -- if ever
    # needed -- with a Picard convergence check / more iterations, not a
    # non-physical theta clip.  psi_final is left as-is (the O(slack) psi/theta
    # mismatch re-equilibrates on the next step's Picard solve, as before).
    # Available down to the solver's dry floor (not theta_r): a debit below the
    # floor would be refilled by the next step's psi clamp, i.e. created water.
    theta_floor = theta_from_psi(_psi_dry_floor, hydro_config)
    avail = jnp.maximum((theta_final - theta_floor) * dz[None, :], 0.0)  # (ncol,nlayers) [m]
    if rock is not None:
        avail = jnp.where(rock, 0.0, avail)
    avail_total = jnp.sum(avail, axis=1)                             # (ncol,) [m]
    # The derivative of x / 1e-30 with respect to the divisor is NaN in float32,
    # so an empty column divides by the constant instead.  The fraction itself is
    # kept there: it is the slope with which new water pays the deficit.
    debit_frac = jnp.where(                                          # (ncol,) in [0,1]
        avail_total > 0.0,
        jnp.minimum(pond_deficit / jnp.where(
            avail_total > 0.0, jnp.maximum(avail_total, 1e-30), 1.0), 1.0),
        jnp.minimum(pond_deficit / 1e-30, 1.0))
    theta_final = theta_final - avail * debit_frac[:, None] / dz[None, :]

    # Subsurface runoff: gravitational drainage at bottom, reported at the SAME
    # K the last Picard iteration's rhs debited (K_bot_solve, carried out of the
    # loop) — NOT re-evaluated at psi_final.  The bottom BC is explicit in the
    # solve, so the water actually removed from the column is K at the carry
    # ENTERING the last iteration; re-evaluating at psi_final disagreed with
    # that debit by O(last dpsi) and left a matching spurious residual in the
    # column budget (in - out - dstorage).  With this, the only budget residual
    # is the last iteration's O(dpsi^2) linearization error (probe-verified).
    if richards_config.bottom_bc == "free_drainage":
        # Report the drainage the solve ACTUALLY debited: K_bot_solve is the
        # bottom-layer K carried out of the last Picard iteration — kdecay applied
        # AND CFL-capped, i.e. the SAME value the rhs bottom-BC debit used — so the
        # column water budget closes to O(dpsi^2).  Re-evaluating K at psi_final
        # would disagree with the debit by O(last dpsi) and leak (see the docstring
        # above + test_richards_drainage_reported_at_solver_debited_K).
        runoff_subsurface = K_bot_solve  # [m/s]
    else:
        runoff_subsurface = jnp.zeros_like(flux_top)  # dtype-matched (codex)

    # Convert runoff from m/s of water to kg/m2/s (surface: after the pond
    # return below)
    runoff_subsurface_kgm2s = runoff_subsurface * constants.rho_water

    # Column water budget of the imposed fluxes (pond + soil storage) [m]; > 0 =
    # water the solve created.  Two sources, handled differently:
    #  * refill: a draw (net upward top flux, root sink) the dry column could not
    #    supply, refilled by the psi dry floor -- only up to the draws on layers
    #    the floor clamp holds at the end of the solve.  The soil
    #    did not give that water, so the caller must not report it as evaporation.
    #  * everything else > 0: Picard non-convergence (from a floor-pinned layer,
    #    e.g. drizzle on a dry crust, ~1e-2 kg/m2 per step measured; tiny on a
    #    wet column).  That water went INTO the soil, so it is taken back out of
    #    it, down to the dry floor, with psi recomputed so the next solve starts
    #    consistent.  Whatever the column cannot give back stays in water_created
    #    (signed diagnostic).
    #  * < 0: water an unconverged (damped) last iterate lost, e.g. drizzle on a
    #    dry column (-0.17 kg/m2/day measured).  The solve debited it from the
    #    soil, so it is returned to the soil, the mirror of the take-back.
    def _budget(theta_end):
        return (jnp.sum((theta_end - theta_n) * dz[None, :], axis=1)
                + (surface_water_new - h_s0)
                - (flux_top - jnp.sum(sink * dz[None, :], axis=1)
                   - runoff_surface - runoff_subsurface) * dt)

    created = _budget(theta_final)
    # Only draws on layers the floor clamp holds can have been refilled.
    pinned = (psi_final <= _psi_dry_floor).astype(created.dtype)       # (ncol, nlayers)
    draw_roots = jnp.sum(jnp.maximum(sink, 0.0) * dz[None, :] * pinned, axis=1)
    draw = (jnp.maximum(-flux_top, 0.0) * pinned[:, 0] + draw_roots) * dt
    refill = jnp.clip(created, 0.0, draw)
    drawn = draw > 0.0
    refill_roots = jnp.where(drawn, refill * draw_roots * dt / jnp.where(drawn, draw, 1.0), 0.0)
    excess = jnp.maximum(created - refill, 0.0)
    deficit = jnp.maximum(-created, 0.0)    # refill = 0 whenever created < 0
    # Unsaturated layers only (psi below the saturation head, see
    # soil_hydraulics.saturation_head): a saturated layer sits on its
    # hydrostatic cap and has no room, and is never touched.
    # Excess comes out of each layer's water above the dry floor; a deficit goes
    # into each layer's room below saturation; both in proportion, capped so no
    # layer leaves [theta_floor, theta_sat].
    unsat = psi_final < _h_sat if rock is None else (psi_final < _h_sat) & ~rock
    unsat_avail = jnp.where(
        unsat, jnp.maximum((theta_final - theta_floor) * dz[None, :], 0.0), 0.0)
    unsat_room = jnp.where(
        unsat, jnp.maximum((hydro_config.theta_sat - theta_final) * dz[None, :], 0.0), 0.0)
    # Masked denominators: a 1e-30 floor's VJP (-num/den^2) overflows in float32
    # and NaNs the gradient of a column with no room / no available water.
    def _frac(num, cap):
        tot = jnp.sum(cap, axis=1)
        ok = tot > 0.0
        return jnp.where(ok, jnp.minimum(num / jnp.where(ok, tot, 1.0), 1.0), 0.0)

    take_frac = _frac(excess, unsat_avail)
    give_frac = _frac(deficit, unsat_room)
    # Signed per-layer change [m], + = water added to the layer (z down, so
    # this is storage, not a flux): returned deficit minus taken-back excess.
    adjust = unsat_room * give_frac[:, None] - unsat_avail * take_frac[:, None]
    theta_final = theta_final + adjust / dz[None, :]
    # Masked-out layers get a mid-curve theta so the unused psi_from_theta branch
    # stays finite (no NaN cotangent from saturated layers under reverse mode).
    touched = adjust != 0.0
    theta_mid = 0.5 * (theta_floor + hydro_config.theta_sat)
    theta_safe = jnp.where(touched, theta_final, theta_mid)
    if _shift_psi:
        # PDI / Lu: from the solved psi, not from their approximate inverse, which
        # is off the curve and overflows in float32 for a dry fine soil.
        psi_new_c = psi_on_curve(psi_final, theta_safe, touched, hydro_config,
                                 _psi_dry_floor)
    else:
        psi_new_c = psi_from_theta(theta_safe, hydro_config)
    psi_final = jnp.where(touched, psi_new_c, psi_final)
    # theta keeps the exact adjustment (water conserved on every curve).  PDI / Lu
    # invert only approximately (round trip off by up to ~0.08 m3/m3), so psi is
    # moved to theta by psi_on_curve; resetting theta from psi instead
    # destroyed ~0.3 kg/m2 per step on a dry column.
    # A deficit the unsaturated room could not take back (a ponded, saturated
    # column whose last unconverged iterate lost water: measured up to 4 mm per
    # step) goes back into the pond, the overflow above pond_max to overland
    # runoff, so the step closes.  Unconverged columns only: a converged column
    # carries round-off here, and a round-off pond would switch on pond physics.
    returned = jnp.where(converged, 0.0,
                         jnp.maximum(-(_budget(theta_final) - refill), 0.0))
    pond_total = surface_water_new + returned
    surface_water_new = jnp.minimum(pond_total, richards_config.pond_max)
    runoff_surface = runoff_surface + (pond_total - surface_water_new) / dt
    runoff_surface_kgm2s = runoff_surface * constants.rho_water
    if evap_slope is not None:
        # What is still open, no layer had the room or the water for: the ground evaporated
        # that much more or less, but it does not turn to dew: what goes beyond its evaporation,
        # and all of it where the ground does not evaporate, stays in water_created.
        flux_top = flux_top + jnp.where(evap_slope > 0.0, jnp.minimum(
            (_budget(theta_final) - refill) / dt, evap_end), 0.0)
    water_created = _budget(theta_final) - refill

    return RichardsOutput(
        psi_new=psi_final,
        theta_new=theta_final,
        runoff_surface=runoff_surface_kgm2s,
        runoff_subsurface=runoff_subsurface_kgm2s,
        n_iter=n_iter_final,
        surface_water=surface_water_new,
        refill=refill,
        water_created=water_created,
        converged=converged,
        refill_roots=refill_roots,
        flux_top=flux_top,
    )


