"""Louis (1979) stability-dependent turbulence scheme.

Standard GCM-type boundary layer parameterization with stability
functions applied to the eddy diffusivity. The mixing length follows
an asymptotic formula, and the Richardson number controls the
stability functions.

Oracle-faithful part (pinned against the RUNNING codes in
``tests/atmosphere/hydrostatic/unit/test_louis_oracle.py``; fixture generator
``scripts/validate/oracle/louis/``): given the gradient Richardson number, the
interface diffusivities ``K = l²·|dV/dz|·f(Ri)``.
  * Stable interfaces: OpenIFS vdfexcu.F90 (openifs @
    8f6f722f732b92fed2c39af763d8fcd1ab15f573), including its velocity-difference
    floor ``|dV|² >= REPDU2 = 0.1²`` (parphy.F90) and the heat function
    ``1/(1 + 2·b_h·Ri·sqrt(1+d·Ri))``.
  * Unstable interfaces: ECHAM/ICON "Louis 79" block (ICON icon-2026.04-public
    8597da45ef4b86323f3fb844caedc4ae5e1ffc01, mo_turb_vdiff_diag.f90:518-530),
    including its cube-root interior geometry factor.
  * Stability functions: ``physics._shared.louis_stability_functions``.
The oracles run fixed coefficients (IFS b=5, d=1, b_h=b; ICON b=c=5, b_h=1.5b);
``LouisConfig`` keeps its own defaults (c_louis=16.6, d_louis=5), so the
production configuration is the oracle algebra at different coefficients.
The sigmoid ``blend_ri_sharpness`` reduces to the oracles' hard branch switch
at its hard limit.

NOT-YET-FAITHFUL / bespoke (no running oracle compared):
  * the gradient Richardson number itself (dry theta_v form; IFS uses dry static
    energy, ICON a moist/cloudy buoyancy);
  * one mixing length ``kappa z/(1 + kappa z/l_mix_max)`` for both stabilities
    (IFS uses a different asymptotic length when unstable);
  * the optional cloud-top entrainment diffusivity (legoESM-specific, off by
    default) and the PBL-height diagnostic.

References
----------
- Louis, J.-F. (1979). A parametric model of vertical eddy fluxes in the
  atmosphere. Boundary-Layer Meteorol., 17, 187-202.
- Louis, J.-F., Tiedtke, M., & Geleyn, J.-F. (1982). A short history of
  the operational PBL parameterization at ECMWF. ECMWF Workshop on
  Planetary Boundary Layer Parameterization, 59-79.  (Separate momentum
  vs heat stability functions, ``b_h/b_m = 3/2``.)
- Holtslag, A. A. M. & De Bruin, H. A. R. (1988). Applied modeling of the
  nighttime surface energy balance over land. J. Appl. Meteorol., 27, 689-704.
  (Unstable-branch coefficient ``c_louis=16.6``.)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import smooth_max
from legoesm.thermo import saturation_specific_humidity
from legoesm.atmosphere.physics._shared import (
    buoyancy_coefficient,
    exner_function,
    ke_dissipation_heating,
    louis_stability_functions,
    mixing_length,
    virtual_temperature,
    half_to_iface_zero_ends,
)
from legoesm.atmosphere.physics.turbulence.config import LouisConfig
from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
from legoesm.atmosphere.physics.turbulence.pbl_height import (
    PBLHeightConfig,
    diagnose_pbl_height,
)
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    latent_enthalpy_correction,
    surface_moisture_flux,
    compute_surface_fluxes,
    surface_fluxes_at_lowest_level,
)
from legoesm.atmosphere.physics.turbulence.vertical_diffusion import (
    diagnostic_heat_flux_full,
    implicit_vertical_diffusion,
    dry_static_energy_diffusion_increment,
)

# Machine-checked scheme contract (see tests/test_physics_contracts.py).
__physics_contract__ = {
    "summary": (
        "Louis (1979) stability-dependent PBL turbulence: mixing-length eddy "
        "diffusivities Km, Kh scaled by Richardson-number stability functions "
        "f_m, f_h; mixes momentum, heat (dry static energy) and moisture implicitly. "
        "Optional (default-off) marine-Sc cloud-top entrainment adds a "
        "flux-matched interior diffusivity K_ent at the inversion that vents "
        "BL-top moisture into the free troposphere (column-conserving; surface "
        "layer untouched)."
    ),
    "inputs": {
        "u": "m/s", "v": "m/s", "T": "K", "q_v": "kg/kg",
        "p_full": "Pa", "p_half": "Pa", "z_full": "m", "z_half": "m",
        "T_sfc": "K", "q_sfc": "kg/kg", "rho": "kg/m^3", "dt": "s",
    },
    "outputs": {
        "du_dt": "m/s^2", "dv_dt": "m/s^2", "dT_dt": "K/s", "dq_v_dt": "kg/kg/s",
        "Km": "m^2/s", "Kh": "m^2/s", "shflx": "W/m^2", "lhflx": "W/m^2",
        "ustar": "m/s", "h_pbl": "m",
    },
    "sign_convention": (
        "Down-gradient eddy diffusion, Km = l^2*|S|*f_m >= 0, Kh = l^2*|S|*f_h "
        ">= 0; stability functions enhance mixing for Ri<0 (unstable) and "
        "suppress it for Ri>0 (stable). Column water and energy change only by "
        "the surface flux (shflx > 0 upward, lhflx > 0 upward/moistening), the "
        "bottom boundary condition; top is zero-flux; z increases upward."
    ),
    "conserves": ["moisture", "energy"],   # c_pd T + KE + L_v q against the surface fluxes
    "differentiable": True,
    "reference": (
        "Louis (1979), Boundary-Layer Meteorol. 17, 187-202; "
        "Louis, Tiedtke & Geleyn (1982) separate heat stability function"
    ),
    "idealized_test": (
        "rest state with zero surface flux and a neutral column (Ri=0) -> "
        "f_m = f_h = 1 and near-zero interior tendency; Km, Kh >= 0; "
        "stable stratification reduces Km relative to neutral."
    ),
}


# --- Shear floor (OpenIFS parphy.F90:25, REPDU2 = 0.1**2), used by
# vdfexcu.F90:361-363 ZDU2 = MAX(REPDU2, du**2 + dv**2) for the shear in K and by
# vdfhghtn.F90:286-292 for the Richardson number ---
_REPDU2_M2_S2 = 0.1 ** 2  # minimum squared velocity difference across an interface [m^2/s^2]

# --- Cloud-top entrainment (marine-Sc BL-top ventilation) constants ---
# Louis is a LOCAL K scheme with no non-local entrainment flux: at a
# stratocumulus inversion Ri>>0 => f_h->0 => Kh~0, so the sub-inversion BL is
# capped and moisture accumulates (the supply-limited marine-Sc liquid cloud).
# The optional K_ent adds a flux-matched entrainment diffusivity localized at
# the inversion that vents BL-top moisture into the dry free troposphere WITHOUT
# touching the surface layer (no evaporation trade) and conserving the column
# integral (interior diffusivity; the implicit solver keeps total q, theta).
_ENTRAIN_RH_CRIT = 0.90          # near-saturation threshold marking a cloudy BL [RH]
_ENTRAIN_RH_SHARP = 20.0         # sigmoid sharpness for the cloudy (RH) gate [1/RH]
# Inversion threshold ABOVE a typical free-tropospheric lapse (~4-7 K/km) so the
# stable FT does NOT fire; a real Sc inversion is far sharper (~0.1-0.2 K/m).
_ENTRAIN_INV_THRESHOLD = 1.0e-2  # inversion strength d(theta_v)/dz threshold (~10 K/km) [K/m]
_ENTRAIN_INV_SHARP = 500.0       # sigmoid sharpness for the inversion gate [m/K]
# Upward moisture DROP (dq_v/dz < 0) marking the cloud-top / free-troposphere
# interface: the BL is wetter than the FT above.  This gate BOTH localizes the
# term at the cloud top AND fixes the sign/direction (the down-gradient flux is
# then upward => dries the BL); where the BL is well-mixed (dq/dz~0) or moisture
# increases upward it is ~0, so the BL interior + surface layer stay untouched.
_ENTRAIN_DQ_THRESHOLD = 3.0e-5   # min upward moisture drop -dq_v/dz [ (kg/kg)/m ]
_ENTRAIN_DQ_SHARP = 1.0e5        # sigmoid sharpness for the drying/direction gate [ m/(kg/kg) ]
_ENTRAIN_W_REF = 0.02            # reference Sc entrainment velocity [m/s] (high end; A scales it)
_ENTRAIN_PRANDTL = 0.5           # momentum/heat entrainment ratio (Kent_m = frac*Kent_h)


def _cloudtop_entrainment_diffusivity(
    dz_half: jax.Array,
    dq_v_dz: jax.Array,
    dtheta_v_dz: jax.Array,
    rh_below: jax.Array,
    config: LouisConfig,
) -> jax.Array:
    """Flux-matched marine-Sc cloud-top entrainment diffusivity ``K_ent`` [m^2/s].

    Localized INTRINSICALLY at the stratocumulus cloud top by the product of
    three smooth gates (NO PBL-height diagnosis — the bulk-Ri height floors
    unreliably; codex review):

    * ``drying`` — moisture DROPS upward (``dq_v/dz < 0``: the BL is wetter than
      the free troposphere above).  This BOTH selects the cloud-top/FT interface
      AND guarantees the sign: with z increasing upward the down-gradient flux
      ``-K_ent*dq/dz > 0`` is UPWARD, drying the BL.  Where the BL is well-mixed
      (``dq/dz~0``) or moisture increases upward the gate is ~0, so the BL
      interior and the SURFACE layer are untouched (no evaporation trade) and the
      term can NEVER moisten the BL.
    * ``inverted`` — a strong static inversion caps the BL (``dtheta_v/dz`` above
      a threshold set above the FT lapse).
    * ``cloudy_below`` — the layer BELOW the interface is near-saturated (a Sc
      cloud); uses the LOWER neighbour's RH (``rh_below``), NOT the arithmetic
      midpoint, which is suppressed across the saturated-BL/dry-FT discontinuity.

    ``K_ent = A*W_REF * dz * drying * inverted * cloudy_below`` so ``K/dz ~
    A*W_REF`` is the entrainment velocity (flux-matched).  Deliberately NOT gated
    to the surface buoyancy flux (unlike YSU) so it fires for radiatively-driven
    Sc in calm subtropical highs.  All-``jnp`` + smooth => differentiable; the
    on/off is a static feature gate in the caller.  Returns >= 0, ``(ncol,
    nlev-1)``.
    """
    drying = jax.nn.sigmoid(
        _ENTRAIN_DQ_SHARP * (-dq_v_dz - _ENTRAIN_DQ_THRESHOLD)
    )
    inverted = jax.nn.sigmoid(
        _ENTRAIN_INV_SHARP * (dtheta_v_dz - _ENTRAIN_INV_THRESHOLD)
    )
    cloudy = jax.nn.sigmoid(_ENTRAIN_RH_SHARP * (rh_below - _ENTRAIN_RH_CRIT))
    w_ent = config.cloudtop_entrainment_efficiency * _ENTRAIN_W_REF
    return w_ent * dz_half * drying * inverted * cloudy


def louis_turbulence(
    u: jax.Array,
    v: jax.Array,
    T: jax.Array,
    q_v: jax.Array,
    p_full: jax.Array,
    p_half: jax.Array,
    z_full: jax.Array,
    z_half: jax.Array,
    T_sfc: jax.Array,
    q_sfc: jax.Array,
    rho: jax.Array,
    dt: float,
    config: LouisConfig,
    surface_flux: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | None = None,
) -> TurbulenceOutput:
    """Compute turbulence tendencies using Louis (1979) stability functions.

    Parameters
    ----------
    u, v : jax.Array
        Wind components at full levels [m/s], shape (ncol, nlev).
    T : jax.Array
        Temperature at full levels [K], shape (ncol, nlev).
    q_v : jax.Array
        Water vapor mixing ratio [kg/kg], shape (ncol, nlev).
    p_full : jax.Array
        Pressure at full levels [Pa], shape (ncol, nlev).
    p_half : jax.Array
        Pressure at half levels [Pa], shape (ncol, nlev+1).
    z_full : jax.Array
        Height at full levels [m], shape (ncol, nlev).
    z_half : jax.Array
        Height at half levels [m], shape (ncol, nlev+1).
    T_sfc : jax.Array
        Surface temperature [K], shape (ncol,).
    q_sfc : jax.Array
        Surface saturation specific humidity [kg/kg], shape (ncol,).
    rho : jax.Array
        Air density at full levels [kg/m^3], shape (ncol, nlev).
    dt : float
        Time step [s].
    config : LouisConfig
    surface_flux : tuple of jax.Array, optional
        Pre-computed surface fluxes ``(tau_x, tau_y, shflx, lhflx, ustar)``,
        each shape ``(ncol,)``, used as the BL bottom boundary condition in
        place of the single-surface ``compute_surface_fluxes`` call.  This
        is how the driver injects the AREA-WEIGHTED tiled (mosaic) surface
        flux — COARE3 on the ocean tile, the land Monin-Obukhov scheme on
        the land tile — instead of running one bulk scheme on the blended
        surface temperature (which runs the ocean scheme over land).  When
        ``None`` (default) the legacy single-surface flux is computed from
        ``T_sfc``/``q_sfc``/``config.surface`` (byte-identical behaviour).

    Returns
    -------
    TurbulenceOutput
    """
    ncol, nlev = T.shape

    # Heights at half-levels between full levels
    # z_half_inner[k] = 0.5 * (z_full[k] + z_full[k+1])  (nlev-1 interfaces)
    z_half_inner = 0.5 * (z_full[:, :-1] + z_full[:, 1:])  # (ncol, nlev-1)

    # Mixing length at half-levels (Blackadar 1962): shared helper, also used
    # by TKE/CLUBB-lite/EDMF/Smagorinsky (no re-inlined l_mix expression).
    l_mix = mixing_length(z_half_inner, config.l_mix_max)  # (ncol, nlev-1)

    # Layer thickness for gradient computation
    dz_half = jnp.abs(z_full[:, :-1] - z_full[:, 1:])  # (ncol, nlev-1)
    dz_half = jnp.clip(dz_half, 1.0, None)

    # Wind shear at half-levels with the OpenIFS velocity-difference floor
    # (vdfexcu.F90:361-363: ZDU2 = MAX(REPDU2, du^2+dv^2), ZDUDZ = sqrt(ZDU2)/dz).
    # KNOWN DIFFERENCE (RULE 5): the floor is smooth_max(., REPDU2,
    # shear_floor_sharpness) because du, dv are traced; inf is the hard MAX.
    # At the default 1e4 s^2/m^2 |dV|^2 exceeds vdfexcu's by
    # log(1 + exp(-s*|x - REPDU2|))/s: 6.9e-5 m^2/s^2 at |dV|^2 = REPDU2,
    # < 1e-40 m^2/s^2 once |dV|^2 >= 2*REPDU2.  Per-case gaps are pinned in
    # tests/atmosphere/hydrostatic/unit/test_louis_oracle.py.
    dU2 = smooth_max(
        (u[:, :-1] - u[:, 1:]) ** 2 + (v[:, :-1] - v[:, 1:]) ** 2,
        _REPDU2_M2_S2,
        config.shear_floor_sharpness,
    )
    S2 = dU2 / dz_half ** 2
    S = jnp.sqrt(S2)

    # Virtual potential temperature for buoyancy:
    # theta_v = T_v(T, q_v) · (p_ref / p)^kappa, with the canonical
    # T_v factor 1 + (R_v/R_d - 1) q_v ≈ 1 + 0.6078 q_v, and the canonical
    # inverse-Exner helper (same 1 Pa pressure floor).
    exner_pref = 1.0 / exner_function(p_full)
    theta_v = virtual_temperature(T, q_v) * exner_pref

    # Gradient Richardson number at half-levels; N² = (g/θ_v)·∂θ_v/∂z via the
    # shared buoyancy coefficient (clip kept at the call site).
    theta_v_bar = 0.5 * (theta_v[:, :-1] + theta_v[:, 1:])
    dtheta_v_dz = (theta_v[:, :-1] - theta_v[:, 1:]) / dz_half
    N2 = buoyancy_coefficient(jnp.clip(theta_v_bar, 1.0, None)) * dtheta_v_dz  # Brunt-Väisälä
    Ri = N2 / S2  # (ncol, nlev-1)

    # Louis stability functions via the SHARED helper
    # ``physics._shared.louis_stability_functions``: stable branch = OpenIFS
    # vdfexcu.F90:393-395, unstable branch = ICON mo_turb_vdiff_diag.f90:518-530
    # with the cube-root interior geometry from the full-level heights.
    # Momentum uses b_m = b_louis; heat uses b_h = b_heat_ratio·b_louis.
    f_m, f_h = louis_stability_functions(
        Ri, l_mix, dz_half,
        config.b_louis, config.c_louis, config.d_louis,
        config.blend_ri_sharpness,
        b_heat=config.b_heat_ratio * config.b_louis,
        z_full_pair=(z_full[:, :-1], z_full[:, 1:]),
    )

    # Eddy diffusivities at half-levels
    Km_half = l_mix ** 2 * S * f_m  # (ncol, nlev-1)
    Kh_half = l_mix ** 2 * S * f_h

    # PBL top (inversion height) — returned as a diagnostic ONLY (the cloud-top
    # entrainment below localizes intrinsically via its gates, with NO h_pbl
    # dependence).  Computed here (byte-identical to the original position: same
    # inputs, nothing mutated before the diffusion).  Threads the scheme's own
    # critical Richardson number (LouisConfig.Ri_crit) into the diagnosis.
    h_pbl = diagnose_pbl_height(
        T, q_v, u, v, p_full, z_full,
        PBLHeightConfig(Ri_crit=config.Ri_crit),
    )

    # --- Cloud-top entrainment (saturated inversion-capped cloud top) ---
    # Added UNCONDITIONALLY (NOT under a Python `if` on the efficiency): the
    # efficiency is a tier-2 TRAINABLE param, so the training loop injects it as a
    # TRACED leaf and `if <tracer> > 0` would both raise and zero d(loss)/dA at
    # A=0.  At the default A=0 (off), ``w_ent = 0.0 * W_REF = 0.0`` => K_ent is
    # identically 0.0 (all gates finite: sigmoids in (0,1), dz clipped >=1, sat
    # floored) => ``Kh_half + 0.0 == Kh_half`` BITWISE (byte-identical off), while
    # d(K_ent)/dA = W_REF*dz*gates != 0 lets training bootstrap the knob from off.
    # When on, a saturated, inversion-capped cloud top vents moisture UP into the
    # dry free troposphere (thins the cloud) instead of trapping it (Louis' local
    # f_h->0 at Ri>>0).  Interior K + UNCHANGED surface flux => the implicit solver
    # conserves the column water and energy (redistributes BL<->FT), and the
    # surface EVAPORATION flux (bottom BC) is structurally untouched => NO evap
    # trade.  Momentum gets a Prandtl fraction.  REGIME: the 3-gate product fires
    # at ANY saturated (rh_below>~0.9), inversion-capped (dtheta_v/dz>~1e-2),
    # upward-drying (dq_v/dz<0) interface — dominantly marine stratocumulus, but
    # also e.g. continental radiation fog / mid-level altostratus tops (the
    # direction stays physical there: down-gradient => dries the cloud).  W_REF is
    # a marine-Sc value; retune if applied to other regimes.
    dq_v_dz = (q_v[:, :-1] - q_v[:, 1:]) / dz_half
    rh_below = q_v[:, 1:] / jnp.maximum(
        saturation_specific_humidity(T[:, 1:], p_full[:, 1:]), 1.0e-12
    )
    K_ent = _cloudtop_entrainment_diffusivity(
        dz_half, dq_v_dz, dtheta_v_dz, rh_below, config,
    )
    Kh_half = Kh_half + K_ent
    Km_half = Km_half + _ENTRAIN_PRANDTL * K_ent

    # Interpolate to full levels for diagnostics — single concat per
    # field instead of the previous ``zeros + 3 .at[].set`` triple
    # scatter (lowers to one HLO op).  Same pattern as TKE,
    # Holtslag-Boville, and YSU.
    Km_interior = 0.5 * (Km_half[:, :-1] + Km_half[:, 1:])
    Km_full = jnp.concatenate(
        [Km_half[:, :1], Km_interior, Km_half[:, -1:]], axis=1,
    )
    Kh_interior = 0.5 * (Kh_half[:, :-1] + Kh_half[:, 1:])
    Kh_full = jnp.concatenate(
        [Kh_half[:, :1], Kh_interior, Kh_half[:, -1:]], axis=1,
    )

    # Layer thicknesses for diffusion
    dz_layer = jnp.abs(z_half[:, :-1] - z_half[:, 1:])  # (ncol, nlev)
    dz_layer = jnp.clip(dz_layer, 1.0, None)

    # Surface fluxes — either the driver-supplied tiled (mosaic) flux or
    # the legacy single-surface bulk flux from the blended T_sfc.
    if surface_flux is not None:
        tau_x, tau_y, shflx, lhflx, ustar = surface_flux
    else:
        tau_x, tau_y, shflx, lhflx, ustar = surface_fluxes_at_lowest_level(
            u[:, -1], v[:, -1], T[:, -1], q_v[:, -1],
            T_sfc, q_sfc, rho[:, -1], config.surface, z_full[:, -1] - z_half[:, -1])

    sflx_u = tau_x
    sflx_v = tau_y
    sflx_q = surface_moisture_flux(config.surface, lhflx, T_sfc)
    # Heat BC carries the latent enthalpy correction (water at L(T) vs L_v).
    sflx_T = (shflx + latent_enthalpy_correction(lhflx, sflx_q, config.surface)) / constants.c_pd

    # Implicit vertical diffusion.  Heat as dry static energy: a dry adiabat
    # stays neutral and mixing makes no energy; moisture and momentum stay in physical space.
    u_new = implicit_vertical_diffusion(u, Km_half, rho, dz_layer, dz_half, dt, sflx_u)
    v_new = implicit_vertical_diffusion(v, Km_half, rho, dz_layer, dz_half, dt, sflx_v)
    dT_mix = dry_static_energy_diffusion_increment(
        T, Kh_half, rho, dz_layer, dz_half, z_full, dt, sflx_T,
    )
    q_new = implicit_vertical_diffusion(q_v, Kh_half, rho, dz_layer, dz_half, dt, sflx_q)

    du_dt = (u_new - u) / dt
    dv_dt = (v_new - v) / dt
    # The kinetic energy the mixing and the surface stress take out returns as heat.
    dT_dt = dT_mix / dt + ke_dissipation_heating(u, v, du_dt, dv_dt, dt)

    # Q1 diagnostic (LES-suite): local down-gradient heat flux F = -Kh·∂θ/∂z (γ=0)
    # with the final (entrainment-augmented) Kh_half.  θ = T·exner_pref [=T/Π].
    # Pure diagnostic — does NOT feed tendencies.
    wtheta_flux = diagnostic_heat_flux_full(T * exner_pref, dz_half, Kh_half)

    return TurbulenceOutput(
        du_dt=du_dt,
        dv_dt=dv_dt,
        dT_dt=dT_dt,
        dq_v_dt=(q_new - q_v) / dt,
        Km=Km_full,
        Kh=Kh_full,
        shflx=shflx,
        lhflx=lhflx, evap_sfc=sflx_q,
        ustar=ustar,
        h_pbl=h_pbl,
        wtheta_flux=wtheta_flux,
        Kh_iface=half_to_iface_zero_ends(Kh_half),
    )
