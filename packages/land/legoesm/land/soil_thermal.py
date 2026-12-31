"""Multi-layer soil heat diffusion (Task 8D).

Solves the 1D heat equation:
    C_eff(z) · ∂T/∂t = ∂/∂z [k_eff(z) · ∂T/∂z]

Thermal properties depend on soil moisture via the Johansen (1975) method.
Discretized with backward Euler and solved via Thomas algorithm.

Soil water FREEZE/THAW is modelled (opt-in, ``SoilThermalConfig.
enable_freeze_thaw``) via the APPARENT-HEAT-CAPACITY method: the soil water is
partitioned into an unfrozen liquid fraction ``theta_liq(T)`` (a smooth
freezing curve, ``freeze_curve_width_K``, with a residual film-water fraction
``theta_liq_residual_frac``) and ice ``theta_ice = theta - theta_liq``.  The
latent heat of fusion enters the effective heat capacity as
``C_latent = rho_water * L_f * d(theta_liq)/dT >= 0``, so a column cooling /
warming through ``constants.T_freeze`` releases / absorbs the fusion enthalpy
``rho_water * L_f * (theta - theta_min)`` instead of changing temperature
freely — the zero-curtain plateau.  The solve is linear, with the apparent heat
capacity of the (sub-)step's start temperature; every layer then takes the
temperature whose enthalpy holds exactly the heat that solve delivered
(``_hold_delivered_heat``), so column energy closes to round-off (see
``tests/land/test_soil_freeze_thaw.py``).  When disabled (default) the module
reduces EXACTLY to sensible-heat diffusion (bit-identical to prior behaviour).

Scope of this first implementation: THERMAL freeze/thaw only (the dominant
zero-curtain physics).  Water moved by Richards at fixed temperature changes
the diagnosed ice without any temperature change; its fusion heat enters the
final thermal solve as an explicit per-layer source
(``moisture_fusion_heat_source``).  Two coupled refinements are deliberately NOT included
and are tracked follow-ups: (a) ice-aware thermal CONDUCTIVITY (frozen soil
conducts better, k_ice ~ 2.0 vs k_water ~ 0.57) — the conductivity still uses
total ``theta``; (b) hydraulic IMMOBILISATION of the ice fraction in Richards
— Richards keeps total ``theta`` and slows flow through ice with the CLM5 ice
impedance on conductivity.  Evaporation, root water stress and the land-tile
humidity see only the liquid share (``multilayer_land.liquid_soil_water``).

References
----------
- Johansen (1975): Thermal conductivity of soils. PhD thesis.
- de Vries (1963): Thermal properties of soils.
- Cox et al. (1999); Niu & Yang (2006): soil freezing curve / supercooled
  liquid water and the apparent-heat-capacity treatment of soil freeze/thaw.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import min_c1, min_rel, positive_part_c1, smooth_min_c1, smoothstep_cubic
from legoesm.land.soil_grid import SoilGrid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.thermo import latent_heat_fusion
from legoesm.timestepping.tridiagonal import thomas_solve

# Soil water freezes and snow melts at the freezing point, so every phase-change
# and enthalpy term uses the fusion latent heat there (one reference throughout,
# which the column enthalpy closure relies on).
_L_F_FREEZE = latent_heat_fusion(constants.T_freeze)

__param_spec__ = {
    "SoilThermalConfig": {
        "scheme_key": "land.soil_thermal",
        "excluded": {
            "C_soil": "material: mineral soil volumetric heat capacity",
            "C_water_vol": "material: water volumetric heat capacity (= rho_water·c_pw)",
            "C_air": "material: air volumetric heat capacity",
            "k_solid": "material: mineral soil conductivity",
            "k_water": "material: water conductivity",
            "rho_bulk": "material: soil bulk density",
            "kersten_sr_floor_coarse": "numerics: log10 argument floor (sand)",
            "kersten_sr_floor_fine": "numerics: log10 argument floor (loam)",
            "sr_clip_min": "numerics: saturation-ratio floor",
            "C_ice_vol": "material: ice volumetric heat capacity (= rho_ice·c_pi)",
            "freeze_curve_width_K": "numerics: freezing-curve smoothing half-width [K]",
            "supercooled_min_rel_width": "numerics: smoothing width of min(water, supercooled "
                                         "water), relative (RULE 5; 0 = hard)",
            "organic_frac": "material: organic share of the soil solids (surface data)",
            "kersten_smoothing_width": "numerics: smoothing width of the Kersten "
                                       "number at zero (RULE 5; 0 = hard)",
            "snow_skin_cap_width_K": "numerics: smoothing width of the snow-node "
                                     "skin cap at T_freeze [K] (RULE 5; 0 = hard)",
            "snow_bulk_density_kg_m3": "material: fixed bulk snow density of the "
                                       "one-layer snow thermal node (no density "
                                       "state; user-fixed 250 kg/m^3, 2026-10-03)",
        },
        "params": {
            "theta_liq_residual_frac": {
                "units": "1", "bounds": (0.0, 0.2), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "residual unfrozen (supercooled film) liquid-water "
                             "fraction below freezing (Niu & Yang 2006)",
                "shape": None,
            },
            "Q_geothermal": {
                "units": "W/m^2", "bounds": (0.0, 0.15), "tunable_tier": 1,
                "transform": "sigmoid", "category": "boundary",
                "reference": "Pollack et al. (1993) global mean ~0.087 W/m^2",
                "shape": None,
            },
            "k_dry_coeff_a": {
                "units": "W·m^2/(kg·K)", "bounds": (0.08, 0.20), "tunable_tier": 2,
                "transform": "sigmoid", "category": "material",
                "reference": "de Vries (1963) dry-conductivity fit", "shape": None,
            },
            "k_dry_offset_w_per_m_k": {
                "units": "W/(m·K)", "bounds": (40.0, 90.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "material",
                "reference": "de Vries (1963) dry-conductivity fit", "shape": None,
            },
            "k_dry_density_coeff": {
                "units": "1", "bounds": (0.7, 1.2), "tunable_tier": 2,
                "transform": "sigmoid", "category": "material",
                "reference": "de Vries (1963) dry-conductivity fit", "shape": None,
            },
            "kersten_slope_coarse": {
                "units": "1", "bounds": (0.4, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "Johansen (1975) Kersten number, coarse soils", "shape": None,
            },
        },
    },
}


# --- snow thermal conductivity (Jordan 1991, as in CLM5 SoilTemperatureMod) ---
# thk = tkair + (7.75e-5*rho + 1.105e-6*rho^2) * (tkice - tkair); CTSM 5.1
# SoilTemperatureMod.F90:690 with clm_varcon tkair=0.023, tkice=2.290.  The two
# end-member conductivities are part of the published fit, so they are kept with
# it rather than taken from ``constants`` (whose k_ice/k_air differ slightly).
_JORDAN_TKAIR_W_M_K = 0.023
_JORDAN_TKICE_W_M_K = 2.290
_JORDAN_LIN_M3_KG = 7.75e-5
_JORDAN_QUAD_M6_KG2 = 1.105e-6
# --- organic soil (Farouki 1981, 1986; Lawrence and Slater 2008, as CLM5) ---
K_ORGANIC_SOLID = 0.25       # [W/m/K] conductivity of the organic solids
K_ORGANIC_DRY = 0.05         # [W/m/K] conductivity of dry organic soil
C_ORGANIC_SOLID = 2.5e6      # [J/m3/K] heat capacity of the organic solids
K_BEDROCK_W_M_K = 3.0        # CLM5 thk_bedrock, saturated granite
C_BEDROCK_J_M3_K = 2.0e6     # CLM5 csol_bedrock


class SoilThermalConfig(NamedTuple):
    """Configuration for soil thermal properties.

    All heat capacities are **volumetric** (J/m³/K), not specific
    (J/kg/K).  ``C_water_vol`` derives from
    ``constants.rho_water · constants.c_pw = 1000 · 4218 ≈ 4.218e6``
    (referencing the canonical constants rather than a hardcoded
    literal — the prior 4.18e6 default used a stale c_pw=4180 and was
    ~0.9 % low relative to ``constants.c_pw``).
    Storing volumetric values directly avoids per-cell multiplication
    by density inside the heat-capacity mixing formula.
    """
    # --- material heat capacities / conductivities -------------------------
    C_soil: float = 2.0e6         # mineral soil heat capacity [J/m3/K]
    C_water_vol: float = constants.rho_water * constants.c_pw  # water heat capacity [J/m3/K]
    C_air: float = 1.25e3         # air heat capacity [J/m3/K]
    k_solid: float = 2.0          # mineral soil thermal conductivity [W/m/K]
    k_water: float = 0.57         # water thermal conductivity [W/m/K]
    rho_bulk: float = 1400.0      # bulk density [kg/m3]
    soil_texture: str = "loam"    # "sand" (coarse) or "loam" (fine)
    Q_geothermal: float = 0.05   # Geothermal heat flux at bottom [W/m2]
    # --- dry conductivity (de Vries 1963): k_dry = (a·rho_b + b) / (rho_particle − c·rho_b) ---
    k_dry_coeff_a: float = 0.135           # [W·m2/(kg·K)] numerator density slope
    k_dry_offset_w_per_m_k: float = 64.7   # [W/(m·K)] numerator offset
    k_dry_density_coeff: float = 0.947     # [-] denominator density coefficient
    # --- Kersten number (Johansen 1975): K_e = slope·log10(Sr) + 1 ---------
    kersten_slope_coarse: float = 0.7      # [-] sand slope (loam slope is 1.0)
    kersten_sr_floor_coarse: float = 0.05  # [-] log10 argument floor, sand
    kersten_sr_floor_fine: float = 0.1     # [-] log10 argument floor, loam
    sr_clip_min: float = 0.01              # [-] saturation-ratio floor
    # --- soil-water freeze/thaw (apparent heat capacity) -------------------
    enable_freeze_thaw: bool = False       # opt-in; default off = sensible-only
    C_ice_vol: float = constants.rho_ice * constants.c_pi  # ice heat cap [J/m3/K]
    freeze_curve_width_K: float = 0.5      # [K] smooth freezing-curve half-width
    theta_liq_residual_frac: float = 0.05  # [-] residual unfrozen liquid fraction
    # --- one-layer snow thermal node on the BULK snowpack (opt-in,
    # ``solve_snow_node_soil_thermal``).  False (default) = snow has no heat
    # capacity and no insulation (the legacy bucket), bit-identical to before.
    snow_insulation: bool = False
    snow_bulk_density_kg_m3: float = 250.0  # [kg/m3] fixed bulk snow density
    # [K] width of the C1 cap that holds the snow-node skin at or below
    # T_freeze (``core.smooth.min_c1``: exact at and above freezing and more
    # than this below it); 0 = the hard ``min(T_snow, T_freeze)``.
    snow_skin_cap_width_K: float = 0.1
    # --- soil heat formulas -----------------------------------------------
    # "calibrated": Johansen with the fields above (the offline fit's form);
    # "clm5": :func:`_clm5_thermal_conductivity`, with ``k_solid`` and ``C_soil``
    # from ``clm_surface_map.clm5_soil_thermal_config``.  Both read ``organic_frac``.
    scheme: str = "calibrated"
    organic_frac: float = 0.0              # [-] organic share, () or (ncol, nlayers)
    kersten_smoothing_width: float = 0.05  # [-] 0 = CLM5's hard max(0, Kersten)
    # (ncol,) True where the ground itself stands for snow and firn
    # (``clm_surface_map.firn_glacier_thermal``): no snow node on top of it.
    firn_ground: jnp.ndarray | None = None
    # Soil whose retention curve keeps water liquid below freezing, as in CLM5
    # (SoilTemperatureMod.F90, PhaseChange_beta): at T no more than the water whose
    # suction lowers the freezing point to T.  Clapp-Hornberger only; None = the residual
    # share above.  Frozen soil then conducts with its liquid water alone.
    # KNOWN DIFFERENCE: water freezes over ``freeze_curve_width_K`` around T_freeze (half of
    # what can freeze at T_freeze itself), CLM5's all below it; -> 0 recovers its supercooled
    # water, not its memory (there ice melts above T_freeze only).  Use ``CLM5_FREEZE_CURVE_WIDTH_K``.
    supercooled: SoilHydraulicsConfig | None = None
    supercooled_min_rel_width: float = 0.1  # [-] 0 = CLM5's hard min
    # (ncol, n_layers) True for rock below the soil (``water_table.bedrock_layers``): it conducts
    # and stores heat as CLM5's bedrock, whatever little water its layers hold.
    bedrock: jnp.ndarray | None = None


def compute_heat_capacity(
    theta: jnp.ndarray,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
) -> jnp.ndarray:
    """Compute effective volumetric heat capacity [J/m3/K].

    C_eff = (1 - θ_sat)·C_soil + θ·C_water_vol + (θ_sat - θ)·C_air
    """
    theta_sat = hydro_config.theta_sat
    return ((1.0 - theta_sat) * thermal_config.C_soil
            + theta * thermal_config.C_water_vol
            + (theta_sat - theta) * thermal_config.C_air)


# Half-width [K] of the freezing curve for CLM5's supercooled water; CLM5 freezes nothing above
# T_freeze.  With 0.5 K several layers held ice at up to +1 K at once, which cut off the water
# that a freezing layer draws from below.
CLM5_FREEZE_CURVE_WIDTH_K = 0.05

# Smallest lowering of the freezing point [K] in the suction of supercooled water: it keeps
# the suction off zero in warm soil, where the smooth minimum takes all the water anyway.
_MIN_FREEZING_DEPRESSION_K = 1e-6


def _liquid_with_supercooled(T_soil, theta, thermal_config):
    """:func:`liquid_water_content` with CLM5's supercooled water as what cannot freeze."""
    h, w = thermal_config.supercooled, thermal_config.freeze_curve_width_K
    if h.retention_curve != "clapp_hornberger":
        raise ValueError("SoilThermalConfig.supercooled needs retention_curve='clapp_hornberger', "
                         f"got {h.retention_curve!r}")
    below = (constants.T_freeze - T_soil) / w
    depression = w * jax.nn.softplus(below) + _MIN_FREEZING_DEPRESSION_K
    suction = _L_F_FREEZE * depression / (constants.g * T_soil)                       # [m]
    stays = min_rel(theta, h.theta_sat * (suction / -h.psi_sat) ** (-1.0 / h.b_ch),
                    thermal_config.supercooled_min_rel_width)
    return theta - (theta - stays) * jax.nn.sigmoid(below)


def liquid_water_content(
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    thermal_config: SoilThermalConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Unfrozen liquid water content ``theta_liq(T)`` and ``d(theta_liq)/dT``.

    Smooth (C-infinity) sigmoid freezing characteristic centred at
    ``constants.T_freeze`` with half-width ``freeze_curve_width_K`` [K]::

        frozen_frac(T) = sigmoid(-(T - T_freeze) / w)          in [0, 1]
        theta_min      = theta_liq_residual_frac * theta       (residual film)
        theta_liq      = theta - (theta - theta_min) * frozen_frac

    ``theta_liq`` -> ``theta`` (all liquid) for T >> T_freeze and -> ``theta_min``
    (residual supercooled film water) for T << T_freeze, monotonically
    INCREASING in T, so ``d(theta_liq)/dT >= 0``.  The total fusion enthalpy
    released between fully-thawed and fully-frozen is
    ``rho_water * L_f * (theta - theta_min)`` [J/m^3] regardless of ``w`` (which
    only sets the temperature width of the zero-curtain plateau), so energy is
    conserved by construction.

    With ``thermal_config.supercooled`` the residual film is CLM5's supercooled water, which
    shrinks as the soil gets colder; the rest is as above.

    Returns ``(theta_liq, dtheta_liq_dT)``, both the shape of ``theta``.
    """
    w = thermal_config.freeze_curve_width_K
    # ``freeze_curve_width_K`` is a fixed numerics field (never trained -> always
    # a static Python float), so validate it here: w <= 0 would divide by zero
    # and flip the sign of dtheta_liq/dT (making C_latent negative -> unstable).
    if not w > 0.0:
        raise ValueError(
            f"freeze_curve_width_K must be > 0, got {w!r}."
        )
    if thermal_config.supercooled is not None:
        T_soil, theta = jnp.broadcast_arrays(jnp.asarray(T_soil), jnp.asarray(theta))
        return jax.jvp(lambda T: _liquid_with_supercooled(T, theta, thermal_config),
                       (T_soil,), (jnp.ones_like(T_soil),))
    # ``theta_liq_residual_frac`` may be traced (tunable, tier 2) so it is not
    # Python-branched here; instead clamp the residual liquid to ``[0, theta]``
    # (traced-safe safety floor: the residual film cannot exceed the total
    # water, nor be negative).  This GUARANTEES ``theta - theta_min >= 0`` and
    # hence ``dtheta_liq/dT >= 0`` and ``C_latent >= 0`` for ANY config value.
    # It is a no-op for the spec-bounded range ``[0, 0.2]`` (r*theta < theta).
    theta_min = jnp.clip(thermal_config.theta_liq_residual_frac * theta, 0.0, theta)
    frozen = jax.nn.sigmoid(-(T_soil - constants.T_freeze) / w)  # ->1 cold, ->0 warm
    theta_liq = theta - (theta - theta_min) * frozen
    # d(frozen)/dT = sigmoid'*dx/dT = frozen*(1-frozen)*(-1/w); the minus sign
    # cancels with the -(theta - theta_min) prefactor => derivative >= 0.
    dtheta_liq_dT = (theta - theta_min) * frozen * (1.0 - frozen) / w
    return theta_liq, dtheta_liq_dT


def moisture_fusion_heat_source(
    T_soil: jnp.ndarray,
    theta_old: jnp.ndarray,
    theta_new: jnp.ndarray,
    dz: jnp.ndarray,
    thermal_config: SoilThermalConfig,
    dt: float,
) -> jnp.ndarray:
    """Fusion heat [W/m2 per layer, + = heating] of the ice change caused by a
    soil-water change at FIXED temperature.

    The apparent heat capacity only charges latent heat for ice that changes
    with T.  When water moves (infiltration, drainage, root uptake,
    evaporation) at fixed T, the diagnosed ice ``theta - theta_liq(T, theta)``
    changes too, with no fusion heat — an enthalpy leak.  This returns
    ``rho_water * L_f * [ice(T, theta_new) - ice(T, theta_old)] * dz / dt``:
    ice created releases heat, ice removed absorbs it.  ``T_soil`` MUST be the
    start-of-step temperature: with the thermal solve that follows, the layer
    enthalpy then closes to round-off, except for the sensible heat of moving water.

    Ice that leaves a layer by drainage, roots or evaporation, or moves between
    layers, is melted there at the layer's expense.

    KNOWN NON-CONSERVING CONVENTION (CLM5 has it too): moving water carries no
    sensible heat.  The layer keeps its temperature, so the ``sensible`` term of
    :func:`soil_layer_enthalpy` changes with its water, and that change is booked
    nowhere: -0.06 W/m2 over land in the mean of a year (120 km AMIP land, ERA5
    forcing 1979).
    """
    # Same dtype for both moisture states, so unchanged water gives exactly 0.
    theta_old = jnp.asarray(theta_old).astype(jnp.result_type(theta_old, theta_new))
    theta_new = jnp.asarray(theta_new).astype(theta_old.dtype)
    liq_old, _ = liquid_water_content(T_soil, theta_old, thermal_config)
    liq_new, _ = liquid_water_content(T_soil, theta_new, thermal_config)
    d_ice = (theta_new - liq_new) - (theta_old - liq_old)
    # Sign: freezing (d_ice > 0) releases latent heat into the layer.
    return constants.rho_water * _L_F_FREEZE * d_ice * dz / dt


# Bisection steps of the enthalpy inversion: 40 halvings of a bracket up to a few
# hundred K wide leave < 1e-9 K before the closing Newton step.  A loop count,
# never config.
_ENTHALPY_BISECTION_STEPS = 40
# Newton steps for the heat of water that freezes on the ground under a skin held at freezing:
# one leaves 1e-5 of it where the snow top reaches the cap, two round-off.  Never config.
_FREEZE_NEWTON_STEPS = 2
_NEARLY_GONE, _SMALLEST_WATER_M = 1.0e-3, 1.0e-12     # share of the step's water at which its area closes


def _sensible_base_and_split(theta, hydro_config, thermal_config):
    """``A`` (the heat capacity with all water counted as ice) [J/m3/K], the
    liquid-minus-ice capacity ``dC`` [J/m3/K] and the residual film ``theta_min``
    (the same clip as :func:`liquid_water_content`)."""
    theta_sat = hydro_config.theta_sat
    A = ((1.0 - theta_sat) * thermal_config.C_soil
         + theta * thermal_config.C_ice_vol
         + (theta_sat - theta) * thermal_config.C_air)
    dC = thermal_config.C_water_vol - thermal_config.C_ice_vol
    if thermal_config.supercooled is not None:
        return A, dC, jnp.zeros_like(theta)          # a lower bound; the film depends on T
    theta_min = jnp.clip(thermal_config.theta_liq_residual_frac * theta, 0.0, theta)
    return A, dC, theta_min


def soil_layer_enthalpy(
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    dz: jnp.ndarray,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
) -> jnp.ndarray:
    """Layer enthalpy [J/m2] whose temperature derivative is exactly the
    apparent heat capacity ``compute_apparent_heat_capacity * dz``.

    Reference: ice at ``T_freeze`` (zero), so liquid at ``T_freeze`` carries
    ``rho_water * L_f`` per m3, the same reference as the snowpack enthalpy
    (``snow_column``).  With ``x = T - T_freeze`` and the freezing curve of
    :func:`liquid_water_content`::

        E/dz = (A + dC*theta) x + dC (theta - theta_min) w [softplus(-x/w) - ln 2]
               + rho_w L_f theta_liq(T)

    the integral of ``C_sensible + rho_w L_f d(theta_liq)/dT`` in T, where
    ``A = (1-theta_sat) C_soil + theta C_ice + (theta_sat-theta) C_air`` and
    ``dC = C_water - C_ice``.  With supercooled water, which changes far below freezing too,
    the liquid carries its own heat, ``E/dz = A x + (rho_w L_f + dC x) theta_liq(T)``: water
    that freezes at T gives ``L_f + dC x / rho_w`` per kg (Kirchhoff; CLM5 L_f alone).
    """
    w = thermal_config.freeze_curve_width_K
    A, dC, theta_min = _sensible_base_and_split(theta, hydro_config, thermal_config)
    theta_liq, _ = liquid_water_content(T_soil, theta, thermal_config)
    x = T_soil - constants.T_freeze
    if thermal_config.supercooled is not None:
        return (A * x + (constants.rho_water * _L_F_FREEZE + dC * x) * theta_liq) * dz
    sensible = ((A + dC * theta) * x
                + dC * (theta - theta_min) * w
                * (jax.nn.softplus(-x / w) - jnp.log(2.0)))
    return (sensible + constants.rho_water * _L_F_FREEZE * theta_liq) * dz


def invert_soil_layer_enthalpy(
    E_target: jnp.ndarray,
    T_guess: jnp.ndarray,
    theta: jnp.ndarray,
    dz: jnp.ndarray,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
) -> jnp.ndarray:
    """Temperature ``T`` with ``soil_layer_enthalpy(T, theta) == E_target``.

    The enthalpy rises strictly with T (slope >= ``(A + dC*theta_min) dz > 0``),
    so ``[T_guess -+ |E_target - E(T_guess)| / slope_min]`` brackets the root.
    Bisection under ``stop_gradient`` finds it, then one Newton step from the
    bisected point carries the implicit-function derivative
    ``dT = (dE_target - dE)/C_app`` for ``jax.grad``.
    """
    sg = jax.lax.stop_gradient
    E_t, th, T_g = sg(E_target), sg(theta), sg(T_guess)
    A, dC, theta_min = _sensible_base_and_split(th, hydro_config, thermal_config)
    slope_min = (A + dC * theta_min) * dz
    half = jnp.abs(E_t - soil_layer_enthalpy(T_g, th, dz, hydro_config,
                                             thermal_config)) / slope_min

    def _bisect(_, lo_hi):
        lo, hi = lo_hi
        mid = 0.5 * (lo + hi)
        below = soil_layer_enthalpy(mid, th, dz, hydro_config, thermal_config) < E_t
        return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

    lo, hi = jax.lax.fori_loop(0, _ENTHALPY_BISECTION_STEPS, _bisect,
                               (T_g - half, T_g + half))
    T_b = sg(0.5 * (lo + hi))
    C = compute_apparent_heat_capacity(T_b, theta, hydro_config, thermal_config) * dz
    return T_b - (soil_layer_enthalpy(T_b, theta, dz, hydro_config, thermal_config)
                  - E_target) / C


def compute_apparent_heat_capacity(
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
) -> jnp.ndarray:
    """Effective volumetric heat capacity [J/m3/K] INCLUDING soil freeze/thaw.

    Apparent-heat-capacity method::

        C_app = C_sensible + C_latent
        C_sensible = (1 - theta_sat)*C_soil + theta_liq*C_water_vol
                     + theta_ice*C_ice_vol + (theta_sat - theta)*C_air
        C_latent   = rho_water * L_f * d(theta_liq)/dT              (>= 0)

    ``C_latent`` is the zero-curtain: near ``T_freeze`` it inflates the heat
    capacity so the fusion enthalpy is released / absorbed instead of the
    temperature moving freely.  Evaluated at the CURRENT temperature (the
    linearised apparent heat capacity used by ``solve_soil_thermal`` when
    ``enable_freeze_thaw`` is set); the sensible split uses ``C_ice_vol`` for
    the frozen fraction.
    """
    theta_sat = hydro_config.theta_sat
    theta_liq, dtheta_liq_dT = liquid_water_content(T_soil, theta, thermal_config)
    theta_ice = jnp.maximum(theta - theta_liq, 0.0)
    C_sensible = ((1.0 - theta_sat) * thermal_config.C_soil
                  + theta_liq * thermal_config.C_water_vol
                  + theta_ice * thermal_config.C_ice_vol
                  + (theta_sat - theta) * thermal_config.C_air)
    fusion = constants.rho_water * _L_F_FREEZE                                 # [J/m3]
    if thermal_config.supercooled is not None:                  # as in soil_layer_enthalpy
        fusion = fusion + (thermal_config.C_water_vol - thermal_config.C_ice_vol) * (
            T_soil - constants.T_freeze)
    return C_sensible + fusion * dtheta_liq_dT


def compute_thermal_conductivity(
    theta: jnp.ndarray,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
    T_soil: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute effective thermal conductivity [W/m/K].

    Uses Johansen (1975):
        k_eff = k_dry + (k_sat - k_dry) · K_e(Sr)

    where K_e is the Kersten number.  ``scheme = "clm5"`` takes CLM5's form,
    which also needs the soil temperature ``T_soil`` [K] (frozen water).
    """
    if thermal_config.scheme == "clm5":
        return _clm5_thermal_conductivity(T_soil, theta, hydro_config, thermal_config)
    if thermal_config.scheme != "calibrated":
        raise ValueError(f"Unknown SoilThermalConfig.scheme {thermal_config.scheme!r}; "
                         "expected 'calibrated' or 'clm5'.")
    theta_sat = hydro_config.theta_sat
    theta_r = hydro_config.theta_r

    # Saturation ratio
    Sr = jnp.clip(
        (theta - theta_r) / (theta_sat - theta_r + 1e-10),
        thermal_config.sr_clip_min,
        1.0,
    )

    # Dry conductivity (de Vries 1963)
    rho_b = thermal_config.rho_bulk
    k_dry = (
        thermal_config.k_dry_coeff_a * rho_b + thermal_config.k_dry_offset_w_per_m_k
    ) / (constants.rho_soil_particle - thermal_config.k_dry_density_coeff * rho_b)
    # ... with the organic share (0 = minerals only; ``k_solid`` and ``C_soil`` hold it already)
    k_dry = k_dry * (1.0 - thermal_config.organic_frac) + K_ORGANIC_DRY * thermal_config.organic_frac

    # Saturated conductivity (geometric mean)
    k_sat = (thermal_config.k_solid ** (1.0 - theta_sat)
             * thermal_config.k_water ** theta_sat)

    # Kersten number (Johansen 1975).  Validate the texture selector on the
    # static config value (dispatch-hardening: a typo like "Sand"/"silt" must
    # raise, not silently run the fine-soil branch).
    _valid_textures = ("sand", "loam")
    if thermal_config.soil_texture not in _valid_textures:
        raise ValueError(
            f"Unknown soil_texture {thermal_config.soil_texture!r}; "
            f"expected one of {_valid_textures}."
        )
    if thermal_config.soil_texture == "sand":
        K_e = thermal_config.kersten_slope_coarse * jnp.log10(
            jnp.clip(Sr, thermal_config.kersten_sr_floor_coarse, None)
        ) + 1.0
    else:  # "loam" (fine)
        K_e = jnp.log10(jnp.clip(Sr, thermal_config.kersten_sr_floor_fine, None)) + 1.0
    K_e = jnp.clip(K_e, 0.0, 1.0)

    return k_dry + (k_sat - k_dry) * K_e


def _clm5_thermal_conductivity(T_soil, theta, hydro_config, thermal_config):
    """CLM5's soil conductivity [W/m/K] (SoilStateInitTimeConstMod.F90:464-494,
    SoilTemperatureMod.F90:686-697): water share = water / pore space, frozen water
    conducts as ice, dry conductivity from the soil's own bulk density and organic
    share.  ``k_solid`` already holds the organic part.

    KNOWN DIFFERENCES: pore space is this land's (CLM5 raises it with organic matter);
    CLM5 switches the Kersten number at freezing, here it follows the frozen share of
    the water (smooth in temperature, 5 % stays liquid); ``max(0, log10(S) + 1)`` is
    rounded over ``kersten_smoothing_width`` (Kersten number at most 4/27 of the width
    low, only for S between 0.1 and 0.112; 0 = CLM5).
    """
    if T_soil is None:
        raise ValueError("SoilThermalConfig.scheme='clm5' needs the soil temperature")
    pores, organic = hydro_config.theta_sat, thermal_config.organic_frac
    share = jnp.clip(theta / pores, thermal_config.sr_clip_min, 1.0)
    liquid = (liquid_water_content(T_soil, pores, thermal_config)[0] / pores  # a share: any water
              if thermal_config.enable_freeze_thaw else 1.0)
    thaw = liquid
    if thermal_config.enable_freeze_thaw and thermal_config.supercooled is not None:   # its share depends on the water; CLM5's switch
        water = jnp.maximum(theta, 1e-6)
        liquid = liquid_water_content(T_soil, water, thermal_config)[0] / water
        thaw = jax.nn.sigmoid((T_soil - constants.T_freeze) / thermal_config.freeze_curve_width_K)
    rho_b = constants.rho_soil_particle * (1.0 - pores)
    k_dry = ((thermal_config.k_dry_coeff_a * rho_b + thermal_config.k_dry_offset_w_per_m_k)
             / (constants.rho_soil_particle - thermal_config.k_dry_density_coeff * rho_b)
             * (1.0 - organic) + K_ORGANIC_DRY * organic)
    k_sat = (thermal_config.k_solid ** (1.0 - pores)
             * thermal_config.k_water ** (liquid * pores)
             * _JORDAN_TKICE_W_M_K ** ((1.0 - liquid) * pores))
    width = thermal_config.kersten_smoothing_width
    thawed = jnp.log10(share) + 1.0
    thawed = jnp.maximum(thawed, 0.0) if width == 0 else positive_part_c1(thawed, 1.0 / width)
    k = k_dry + (k_sat - k_dry) * (thaw * thawed + (1.0 - thaw) * share)
    return k if thermal_config.bedrock is None else jnp.where(thermal_config.bedrock, K_BEDROCK_W_M_K, k)


def _hold_delivered_heat(T_old, T_lin, theta, grid, hydro_config, thermal_config):
    """Layer temperature [K] whose enthalpy holds exactly the heat that a linear
    (sub-)step delivered.

    The solve is linear in T with the apparent heat capacity of ``T_old``: it puts
    ``C_app(T_old) dz (T_lin - T_old)`` [J/m2, + = into the layer] into a layer.
    Where the freezing curve bends in between, ``T_lin`` holds a different amount,
    so keeping it makes or loses energy (land mean -0.10 W/m2 over a year, single
    steps up to 150 W/m2).  Freeze/thaw off: linear in T, ``T_lin`` is exact.
    """
    if not thermal_config.enable_freeze_thaw:
        return T_lin
    heat = (compute_apparent_heat_capacity(T_old, theta, hydro_config, thermal_config)
            * grid.dz * (T_lin - T_old))
    E_target = soil_layer_enthalpy(
        T_old, theta, grid.dz, hydro_config, thermal_config) + heat
    return invert_soil_layer_enthalpy(
        E_target, T_lin, theta, grid.dz, hydro_config, thermal_config)


def _soil_heat_system(T_soil, theta, grid, hydro_config, thermal_config, dt):
    """Backward-Euler soil heat system WITHOUT boundary terms.

    Returns ``(diag, coeff, rhs, k_eff)``: the diagonal ``C_eff*dz/dt`` plus the
    conductances, the interface conductances ``k_half/dz_if`` [W/m^2/K], the RHS
    ``C_eff*dz*T/dt`` and the layer conductivity ``k_eff`` [W/m/K].
    """
    dz = grid.dz                  # (nlayers,)
    dz_if = grid.dz_interface     # (nlayers-1,)

    # Compute thermal properties.  With freeze/thaw enabled the effective heat
    # capacity is the apparent heat capacity (sensible split + latent
    # zero-curtain), evaluated at the current T_soil; disabled (default) reduces
    # EXACTLY to the sensible-only C_eff (bit-identical for every prior caller).
    if thermal_config.enable_freeze_thaw:
        C_eff = compute_apparent_heat_capacity(
            T_soil, theta, hydro_config, thermal_config)      # (ncol, nlayers)
    else:
        C_eff = compute_heat_capacity(theta, hydro_config, thermal_config)  # (ncol, nlayers)
    k_eff = compute_thermal_conductivity(
        theta, hydro_config, thermal_config, T_soil)  # (ncol, nlayers)

    if thermal_config.scheme == "clm5":
        # The two half layers in series (CLM5's interface conductivity).
        coeff = 2.0 / (dz[:-1] / k_eff[:, :-1] + dz[1:] / k_eff[:, 1:])
    else:
        # Interface conductivity (harmonic mean for heat diffusion)
        k_half = 2.0 * k_eff[:, :-1] * k_eff[:, 1:] / (
            k_eff[:, :-1] + k_eff[:, 1:] + 1e-20
        )  # (ncol, nlayers-1)

        # Diffusion coefficient at interfaces
        coeff = k_half / dz_if  # (ncol, nlayers-1)

    # Build tridiagonal system for backward Euler:
    # C_eff * dz * (T_new - T_old) / dt = diffusion operator on T_new + source
    diag = C_eff * dz / dt
    diag = diag.at[:, 1:].add(coeff)
    diag = diag.at[:, :-1].add(coeff)
    rhs = C_eff * dz * T_soil / dt
    return diag, coeff, rhs, k_eff


# Smoothing of the turn between down- and upward flow through a layer face [kg/m2 per step];
# at rest it mixes layers with 1e-4 W/m2/K, conduction with 0.2 and more.
_FLOW_TURN_KG_M2 = 1.0e-4


def add_moved_water_heat(T_soil, theta_old, theta_new, water_in, draw, heat_top, grid,
                         hydro_config, thermal_config, dt):
    """Soil temperature [K] after water moved ``theta_old -> theta_new``.

    ``water_in`` [kg/m2] entered through the surface (negative = left there), ``draw``
    [kg/m2 per layer] went to the roots; the layers' water budget from the top down
    gives the water through each face.  First the water's own heat: a layer mixes what it
    had with what flows in from above and below at the (new) temperature of the layer it
    comes from, so no flow makes a new extreme and moving water inside the column makes no
    heat; water crosses the column's boundary at the temperature of its layer.  Water that
    roots bring to a drier layer (``draw`` < 0) has the mean temperature of the layers that
    gave it.

    Then the fusion heat of :func:`moisture_fusion_heat_source` and ``heat_top`` [J/m2, into
    the top layer: heat above liquid at ``T_freeze`` alone, the water that freezes here pays
    its fusion through the former] are conducted through the soil in one backward-Euler
    step without boundary fluxes: left in the 3 mm top layer, the heat of water drawn into
    it as it freezes held cold nights 2 K too warm.

    KNOWN DIFFERENCE: in CLM5, and in the bulk-snow path here, moved water takes the
    temperature of its new layer and the heat this makes or loses is booked nowhere.

    Returns ``(T_new, sensible)``; ``sensible`` [J/m2 per column, + = in] is the heat
    above liquid at ``T_freeze`` of the water that crossed the boundary, so column
    enthalpy changes by ``rho_w L_f`` times the water gained plus ``sensible + heat_top``.
    """
    dz, x = grid.dz, T_soil - constants.T_freeze
    c_w = thermal_config.C_water_vol / constants.rho_water                     # J/kg/K
    gained = constants.rho_water * dz * (theta_new - theta_old)                # kg/m2
    diag, coeff, rhs, _ = _soil_heat_system(
        T_soil, theta_new, grid, hydro_config, thermal_config, dt)
    # Sign: + = downward through the lower face of each layer.
    flow = water_in[:, None] - jnp.cumsum(gained + draw, axis=1)               # kg/m2
    size = jnp.sqrt(flow[:, :-1]**2 + _FLOW_TURN_KG_M2**2)
    fall, rise = (0.5 * c_w * (size + d * flow[:, :-1]) for d in (1.0, -1.0))  # J/m2/K, >= 0
    jump, lower, upper = x[:, 1:] - x[:, :-1], ((0, 0), (1, 0)), ((0, 0), (0, 1))
    # Heat capacity before the water came (rhs is C T_soil / dt, without any boundary term).
    had = rhs * dt / T_soil - c_w * gained
    # Roots carry ``got`` to drier layers; the others lend it at their old temperature.
    # Both start smoothly at 0; the few 1e-5 kg/m2 this leaves out cross at their layer's temperature.
    gave, got = (positive_part_c1(d, 1.0 / _FLOW_TURN_KG_M2) for d in (draw, -draw))
    gave = gave / jnp.maximum(jnp.sum(gave, -1, keepdims=True), _FLOW_TURN_KG_M2**2)
    lent = gave * jnp.sum(got, -1, keepdims=True)
    root = jnp.sum(gave * x, -1, keepdims=True)
    moved = thomas_solve(
        jnp.pad(-fall, lower), had + c_w * (got - lent) + jnp.pad(fall, lower) + jnp.pad(rise, upper),
        jnp.pad(-rise, upper), jnp.pad(rise * jump, upper) - jnp.pad(fall * jump, lower) + c_w * got * (root - x))
    # Leaves the column per K of its layer: roots, base, and less what enters at the top.
    out = (c_w * (draw + got - lent)).at[:, 0].add(-c_w * water_in).at[:, -1].add(c_w * flow[:, -1])
    fusion = moisture_fusion_heat_source(T_soil, theta_old, theta_new, dz, thermal_config, dt)
    E = lambda th: soil_layer_enthalpy(T_soil, th, dz, hydro_config, thermal_config)  # noqa: E731
    # Sensible heat a layer holds with its new water at its old temperature; the water came
    # as liquid, so the rest belongs to its freezing.
    held = E(theta_new) - E(theta_old) + fusion * dt - _L_F_FREEZE * gained
    frozen = thomas_solve(
        jnp.pad(-coeff, lower), diag, jnp.pad(-coeff, upper),
        (fusion + (c_w * gained * x - held) / dt).at[:, 0].add(heat_top / dt))
    return _hold_delivered_heat(T_soil, T_soil + moved + frozen, theta_new, grid, hydro_config,
                                thermal_config), -jnp.sum(out * (x + moved), axis=-1)


def solve_soil_thermal(
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    grid: SoilGrid,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
    G_surface: jnp.ndarray,
    dt: float,
    surface_conductance: jnp.ndarray | None = None,
    layer_source: jnp.ndarray | None = None,
    n_substeps: int = 1,
    return_robin_flux: bool = False,
    linear: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Solve soil heat diffusion for one time step (backward Euler).

    Parameters
    ----------
    T_soil : jnp.ndarray
        Soil temperature [K], shape (ncol, n_layers).
    theta : jnp.ndarray
        Volumetric water content [m3/m3], shape (ncol, n_layers).
    grid : SoilGrid
        Vertical soil grid.
    hydro_config : SoilHydraulicsConfig
        For theta_sat, theta_r.
    thermal_config : SoilThermalConfig
        Thermal property parameters.
    G_surface : jnp.ndarray
        Ground heat flux into top layer [W/m2], shape (ncol,).
        Positive = into soil.
    dt : float
        Time step [s].
    surface_conductance : jnp.ndarray, optional
        Surface energy-balance conductance ``lambda = -dG_surface/dT_sfc``
        [W/m2/K, >= 0], shape (ncol,).  When supplied, the top boundary is
        treated SEMI-IMPLICITLY: the linearised T_sfc-dependence of the
        surface energy balance (sigma T^4 radiation + bulk SH/LH transfer) is
        folded into the implicit solve, so a large ``dt`` with a thin top layer
        under a stiff (high-roughness / high-insolation) surface stays stable
        instead of overshooting and diverging.  ``None`` (default) reduces
        EXACTLY to the explicit Neumann ground-heat-flux BC (bit-identical for
        every existing caller).
    layer_source : jnp.ndarray, optional
        Explicit per-layer heat source [W/m2 of column, positive = heating],
        shape (ncol, n_layers), added to each layer's RHS.  ``None`` (default)
        adds nothing (bit-identical).  See ``moisture_fusion_heat_source``.
    n_substeps : int
        Number of equal backward-Euler sub-steps (static Python int, default 1
        = one step, bit-identical).  The apparent heat capacity is re-evaluated
        at each sub-step's start temperature, which keeps a thin layer from
        overshooting the freezing curtain at a long step.
    return_robin_flux : bool
        Static flag.  When True, also return the semi-implicit correction the
        solve applied at the surface, as a step-mean flux (see Returns).
    linear : bool
        Static flag, freeze/thaw only.  True returns the plain linear solve,
        whose temperature does NOT hold the heat delivered to the layer (see
        ``_hold_delivered_heat``): only for a tentative temperature that stores
        nothing, or a caller that re-equilibrates the enthalpy itself.

    Returns
    -------
    T_new : jnp.ndarray
        Updated soil temperature [K], shape (ncol, n_layers).
    robin_flux : jnp.ndarray
        Only with ``return_robin_flux``.  Step-mean of
        ``surface_conductance * (T_top_k - T_top0)`` over the sub-steps, at the
        temperatures of the linear solves (the flux they applied)
        [W/m2, shape (ncol,)]: the column received ``G_surface - robin_flux``.
        Positive = the surface LOST that much more than the explicit balance
        behind ``G_surface`` (upward, away from the soil); the caller owes it
        to the atmosphere (#2542).  Zeros when ``surface_conductance`` is None.
    """
    # Backward Euler over ``n_substeps`` equal sub-steps; G_surface, Q_geo and
    # layer_source are rates held over the whole step.  The semi-implicit
    # surface term stays linearised about the step's ORIGINAL top temperature.
    dt_sub = dt / n_substeps
    T_top0 = T_soil[:, 0]
    T = T_soil
    robin_flux = jnp.zeros_like(T_top0)
    for _ in range(n_substeps):
        # ``_soil_heat_system`` re-evaluates the apparent heat capacity at the
        # sub-step's start temperature (sensible-only when freeze/thaw is off).
        diag, coeff, rhs, _ = _soil_heat_system(
            T, theta, grid, hydro_config, thermal_config, dt_sub)

        # Top BC: ground heat flux
        rhs = rhs.at[:, 0].add(G_surface)

        # Semi-implicit (linearised) surface BC.  The surface flux into the top
        # layer is G(T_sfc_new) ~= G_surface - lambda*(T_new0 - T_top0) with
        # lambda = -dG/dT_sfc >= 0: lambda on the top diagonal, lambda*T_top0 on
        # the top RHS.  lambda=0 (surface_conductance is None) leaves the
        # explicit Neumann flux above untouched.
        if surface_conductance is not None:
            diag = diag.at[:, 0].add(surface_conductance)
            rhs = rhs.at[:, 0].add(surface_conductance * T_top0)

        # Bottom BC: geothermal heat flux (Neumann, positive into soil)
        rhs = rhs.at[:, -1].add(thermal_config.Q_geothermal)

        if layer_source is not None:
            rhs = rhs + layer_source

        # Assemble the off-diagonals via ``jnp.pad`` — one Pad HLO op per
        # diagonal vs ``zeros + .at[].set`` (alloc + scatter).
        a = jnp.pad(-coeff, ((0, 0), (1, 0)))
        c = jnp.pad(-coeff, ((0, 0), (0, 1)))
        T_lin = thomas_solve(a, diag, c, rhs)
        if surface_conductance is not None:
            robin_flux = robin_flux + surface_conductance * (T_lin[:, 0] - T_top0) / n_substeps
        T = T_lin if linear else _hold_delivered_heat(
            T, T_lin, theta, grid, hydro_config, thermal_config)
    if return_robin_flux:
        return T, robin_flux
    return T


def solve_snow_soil_thermal(
    T_snow: jnp.ndarray,
    C_snow: jnp.ndarray,
    coeff_snow: jnp.ndarray,
    r_snow_base: jnp.ndarray,
    f_snow: jnp.ndarray,
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    grid: SoilGrid,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
    G_surface: jnp.ndarray,
    dt: float,
    surface_conductance: jnp.ndarray | None = None,
    T_snow_top_ref: jnp.ndarray | None = None,
    layer_source: jnp.ndarray | None = None,
    n_substeps: int = 1,
    linear: bool = False,
    return_robin_flux: bool = False,
    skin_ref: jnp.ndarray | None = None,
    pond: tuple | None = None,
    own_light: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, ...]:
    """ONE implicit (backward-Euler) heat solve of a snowpack stacked on the soil.

    Rows ``0..ns-1`` are the pack layers (top first) with sensible heat capacity
    ``C_snow`` [J/m^2/K] and inter-layer conductances ``coeff_snow`` [W/m^2/K]
    (``snow_column.snow_thermal_props``); rows ``ns..`` are the soil layers, built
    exactly as in :func:`solve_soil_thermal` (apparent heat capacity when
    freeze/thaw is on).  The pack base couples to the top soil node through the
    series resistance ``r_snow_base + z_node0 / k_soil0`` over the snow-covered
    fraction, i.e. a cell-mean conductance ``f_snow / (r_snow_base + z_node0 /
    k_soil0)`` (CLM5 structure; ``f_snow = 1`` for a pack over the whole cell).

    The ground heat flux ``G_surface`` [W/m^2, positive INTO the ground] is split
    by the snow-covered fraction ``f_snow``: ``f*G`` enters the pack top and
    ``(1-f)*G`` the soil top (the snow-free tile).  A Robin ``surface_conductance``
    lambda is split the same way (``f*lambda`` on the pack top, ``(1-f)*lambda``
    on the soil top), each linearised about the temperature the flux was
    evaluated at: ``T_snow_top_ref`` for the pack top (default ``T_snow[:, 0]``;
    pass it when the pack was modified, e.g. by rain, after the surface fluxes)
    and the start-of-step soil top.  The
    geothermal flux enters the bottom soil row.  The solve conserves the column's
    sensible energy exactly; latent heat in the pack is handled afterwards by the
    enthalpy re-equilibration (``snow_column.snow_phase_and_percolate``).

    ``layer_source`` [W/m^2, (ncol, nlayers)] is an explicit per-SOIL-layer
    heat source and ``n_substeps`` splits the step into equal backward-Euler
    sub-steps, both exactly as in :func:`solve_soil_thermal` (the apparent heat
    capacity is re-evaluated at each sub-step's start; fluxes are rates held
    over the step; the Robin terms stay linearised about the step's original
    temperatures).  Defaults (``None``, 1) leave the single solve unchanged.
    ``linear`` as in :func:`solve_soil_thermal`, for the soil rows.

    ``skin_ref`` [K]: ``surface_conductance`` belongs to ONE flux over the cover
    blend of pack and soil top, evaluated at that skin (the two-leaf canopy).  Each
    sub-step then solves :func:`robin_ground_flux`, the skin capped at freezing
    inside, so melting snow keeps the flux of a surface at 0 C.

    ``pond``: ``(water, cover, smoothing, to_air)``, water [m, cell mean] that stands at
    ``T_freeze`` on the part ``cover`` of the cell.  While the top soil layer is below
    freezing it draws heat from that water through half its depth and half the layer
    (CLM5 ``tk_h2osfc``, ``dz_h2osfc``); ``to_air`` [W/m^2 of the water, or None] is what the water's own
    surface at ``T_freeze`` loses to the air (CLM5 ``hs_h2osfc``; negative: gains).  The water
    freezes by the sum, never more than there is, and gives its heat of fusion to the top soil
    layer.  That layer bears the surface flux of the whole bare part, over the water at
    ``T_freeze`` while the soil is colder (at the sub-step's start), so that what the air takes
    there and what freezes cancel.  Where snow leaves no room the water has its place from the
    snow.  The answers of the column and of the surface flux to that heat are solved with it.
    ``smoothing``: width [K] of its onset and relative band of its limit.

    ``own_light`` ``(ncol, ns + 1)`` [W/m^2, cell mean]: pack and bare soil each have their OWN
    surface (CLM5 ``hs_top_snow``, ``hs_soil``).  ``own_light`` is the sunlight each snow layer
    and the top soil layer take beyond their share of ``G`` (``f*G`` in the top layer, ``(1-f)*G``
    in the soil); it adds up to zero.  With ``skin_ref`` the
    flux into each part falls with that part's temperature (the pack's capped at freezing),
    ``G - lambda (T_part - skin_ref)``: their area mean is the flux over the blended skin.  Only
    the division changes, the column receives the same heat at the same skin.

    Returns ``(T_snow_new (ncol, ns), T_soil_new (ncol, nlayers))``, with
    ``return_robin_flux`` the step-mean Robin term [W/m^2] as well: the column
    received ``G_surface`` minus it (zero without ``surface_conductance``); with ``pond``
    the water left, last.
    """
    if (surface_conductance is not None and not linear and not return_robin_flux
            and thermal_config.enable_freeze_thaw):
        raise ValueError(
            "solve_snow_soil_thermal: surface_conductance with freeze/thaw needs "
            "return_robin_flux=True (or linear=True): the applied flux cannot be "
            "rebuilt from the temperatures.")
    if skin_ref is not None and (surface_conductance is None or not return_robin_flux):
        raise ValueError(
            "solve_snow_soil_thermal: skin_ref needs surface_conductance and "
            "return_robin_flux=True, or the flux the column did not take is lost.")
    ns = T_snow.shape[-1]
    dt_sub = dt / n_substeps
    T_ref = T_snow[:, 0] if T_snow_top_ref is None else T_snow_top_ref
    T_g_ref = T_soil[:, 0]
    T_s, T_g = T_snow, T_soil
    robin = jnp.zeros_like(G_surface)
    if pond is not None:
        left, pond_cover, _width, _to_air = pond
        _to_freeze = constants.rho_water * _L_F_FREEZE                 # J/m^3
        _nearly_gone = jnp.maximum(_NEARLY_GONE * left, _SMALLEST_WATER_M)
    for _ in range(n_substeps):
        d_soil, c_soil, r_soil, k_soil = _soil_heat_system(
            T_g, theta, grid, hydro_config, thermal_config, dt_sub)
        # Pack base -> top soil node over the snow-covered area only (CLM5: the
        # soil receives frac_sno * fn); f_snow = 1 is a pack over the whole cell.
        c_if = f_snow / (r_snow_base + grid.z_node[0] / k_soil[:, 0])  # (ncol,)
        coeff = jnp.concatenate([coeff_snow, c_if[:, None], c_soil], axis=-1)
        diag = jnp.concatenate([C_snow / dt_sub, d_soil], axis=-1)
        # The soil diagonal already carries its internal conductances; add the
        # pack's internal ones and the snow-soil interface to the rows they join.
        diag = diag.at[:, 1:ns + 1].add(coeff[:, :ns])
        diag = diag.at[:, :ns].add(coeff[:, :ns])
        rhs = jnp.concatenate([C_snow * T_s / dt_sub, r_soil], axis=-1)
        f_air, under = f_snow, 0.0         # snow and water that meet the air; none once it is frozen
        if pond is not None and _to_air is not None:
            under = pond_cover * smoothstep_cubic(left / _nearly_gone)
            # rounded nowhere below zero, also where water covers all of the ground
            f_air = smooth_min_c1(f_snow, 1.0 - under, _width * under * (1.0 - under))
        G_split = jnp.zeros_like(rhs).at[:, 0].set(f_snow).at[:, ns].set(1.0 - f_snow)
        if own_light is not None:
            rhs = rhs.at[:, :ns + 1].add(own_light)
        if skin_ref is None:
            rhs = rhs + G_split * G_surface[:, None]
        elif own_light is not None:    # the bare soil's own surface; the pack's is solved below
            wet = 0.0
            if pond is not None and _to_air is not None:
                colder = constants.T_freeze - T_g[:, 0]
                wet = under * (smoothstep_cubic(colder / _width) if _width else colder > 0.0)
            lam_g = (1.0 - f_air - wet) * surface_conductance
            bare_in = (1.0 - f_air) * G_surface - wet * surface_conductance * (constants.T_freeze - skin_ref)
            diag = diag.at[:, ns].add(lam_g)
            rhs = rhs.at[:, ns].add(bare_in + lam_g * skin_ref)
            G_split = jnp.zeros_like(rhs).at[:, 0].set(1.0)
        if surface_conductance is not None and skin_ref is None:
            lam_s = f_snow * surface_conductance
            lam_g = (1.0 - f_snow) * surface_conductance
            diag = diag.at[:, 0].add(lam_s).at[:, ns].add(lam_g)
            rhs = rhs.at[:, 0].add(lam_s * T_ref).at[:, ns].add(lam_g * T_g_ref)
        rhs = rhs.at[:, -1].add(thermal_config.Q_geothermal)
        if layer_source is not None:
            rhs = rhs.at[:, ns:].add(layer_source)
        a = jnp.pad(-coeff, ((0, 0), (1, 0)))
        c = jnp.pad(-coeff, ((0, 0), (0, 1)))
        T_new = thomas_solve(a, diag, c, rhs)
        if skin_ref is not None:
            dT_dG = thomas_solve(a, diag, c, G_split)
            # one flux over the blended skin, or the pack's own over its top
            _surface = ((G_surface, surface_conductance, f_snow) if own_light is None else
                        (f_air * G_surface, f_air * surface_conductance, jnp.ones_like(f_snow)))

            def _skin_flux(T):
                return robin_ground_flux(
                    *_surface[:2], skin_ref,
                    lambda g: (T[:, 0] + g * dT_dG[:, 0], T[:, ns] + g * dT_dG[:, ns]),
                    _surface[2], thermal_config.snow_skin_cap_width_K)[0]
            G = _skin_flux(T_new)
        if pond is not None:
            answer = thomas_solve(a, diag, c, jnp.zeros_like(rhs).at[:, ns].set(1.0))
            # CLM5: conductivity over half the MEAN depth of the water, distance over half its own
            resists = (0.5 * left / pond_cover + grid.z_node[0]) / (0.5 * left + grid.z_node[0]) * (
                0.5 * left / thermal_config.k_water + grid.z_node[0] / k_soil[:, 0])
            across = pond_cover / resists
            _below = constants.T_freeze + (0.0 if _to_air is None else _to_air * resists)
            gives = jnp.zeros_like(left)
            # The heat is what soil and air draw at the temperature this heat leaves the soil at; exact at
            # once in a linear column, Newton steps where the surface flux answers over the cap.
            for _ in range(1 if skin_ref is None else _FREEZE_NEWTON_STEPS):
                T_top, per_heat = T_new[:, ns], answer[:, ns]       # without the heat; per unit
                if skin_ref is not None:
                    G, dG = jax.jvp(lambda q: _skin_flux(T_new + q[:, None] * answer),
                                    (gives,), (jnp.ones_like(gives),))
                    T_top = T_top + (G - gives * dG) * dT_dG[:, ns]
                    per_heat = per_heat + dG * dT_dG[:, ns]
                cold = positive_part_c1(_below - T_top, 1.0 / _width if _width else jnp.inf)
                gives = min_rel(across * cold / (1.0 + across * per_heat),
                                left * _to_freeze / dt_sub, _width)
            T_new = T_new + gives[:, None] * answer
            left = left - gives * dt_sub / _to_freeze
            if skin_ref is not None:
                G = _skin_flux(T_new)
        if skin_ref is not None:
            T_new = T_new + G[:, None] * dT_dG
            if own_light is not None:
                G = G + bare_in - lam_g * (T_new[:, ns] - skin_ref)
            robin = robin + (G_surface - G) / n_substeps
        elif surface_conductance is not None:
            robin = robin + (lam_s * (T_new[:, 0] - T_ref)
                             + lam_g * (T_new[:, ns] - T_g_ref)) / n_substeps
        T_s = T_new[:, :ns]
        T_g = T_new[:, ns:] if linear else _hold_delivered_heat(
            T_g, T_new[:, ns:], theta, grid, hydro_config, thermal_config)
    return (T_s, T_g) + ((robin,) if return_robin_flux else ()) + (() if pond is None else (left,))


def snow_thermal_conductivity(rho_snow):
    """Bulk dry-snow thermal conductivity [W/m/K] from density [kg/m3].

    Jordan (1991), exactly as CLM5 (CTSM 5.1 SoilTemperatureMod.F90:690):
    ``k = tkair + (7.75e-5*rho + 1.105e-6*rho^2) * (tkice - tkair)``.
    0.223 W/m/K at 250 kg/m3.
    """
    return _JORDAN_TKAIR_W_M_K + (
        _JORDAN_LIN_M3_KG * rho_snow + _JORDAN_QUAD_M6_KG2 * rho_snow ** 2
    ) * (_JORDAN_TKICE_W_M_K - _JORDAN_TKAIR_W_M_K)


def melt_snow_node_excess(snow_swe, T_snow):
    """Melt snow with the snow node's heat above ``T_freeze`` (fixed enthalpy).

    The node holds ``E = c_ice * snow_swe * max(T_snow - T_freeze, 0)``
    [J/m2].  It melts ``m = min(snow_swe, E / L_f)`` [kg/m2]; the remaining
    pack sits at ``T_freeze`` and ``heat = E - m * L_f >= 0`` [J/m2] is what is
    left once the whole pack has melted (nonzero only then).  Exactly
    ``c_ice*S*(T-Tf) == m*L_f + heat``.  Returns
    ``(snow_swe - m, T_snow_new, m, heat)``; columns with no excess are
    unchanged.
    """
    tf = constants.T_freeze
    excess = constants.c_pi * snow_swe * jnp.maximum(T_snow - tf, 0.0)
    melt = jnp.minimum(snow_swe, excess / _L_F_FREEZE)
    # Leftover only where the whole pack melted (exact zero elsewhere, not a
    # rounding residue of excess - melt*L_f).
    heat = jnp.where(melt < snow_swe, 0.0, excess - melt * _L_F_FREEZE)
    T_new = jnp.where(excess > 0.0, tf, T_snow)
    return snow_swe - melt, T_new, melt, heat


def solve_snow_node_soil_thermal(
    T_snow: jnp.ndarray,
    snow_swe: jnp.ndarray,
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    grid: SoilGrid,
    hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig,
    G_surface: jnp.ndarray,
    dt: float,
    surface_conductance: jnp.ndarray | None = None,
    layer_source: jnp.ndarray | None = None,
    n_substeps: int = 1,
    *,
    snow_cover: jnp.ndarray,
    empty_cover_swe: float,
    linear: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Soil heat diffusion with ONE snow thermal node over the BULK snowpack.

    The bulk pack (``snow_swe`` [kg/m2], one SWE reservoir) becomes a single
    node stacked on the soil and solved in the same implicit system
    (:func:`solve_snow_soil_thermal` with one layer on the snow-covered
    fraction ``snow_cover`` [0-1], as CLM5 solves its snow and soil together:
    ``f*G`` enters the node, ``(1-f)*G`` the soil top, the interface
    conductance is f-weighted):

    * ``T_snow`` [K] is the SNOW-SURFACE temperature; the ground heat flux
      ``G_surface`` acts on it (explicit; a semi-implicit
      ``surface_conductance`` is refused);
    * heat capacity ``c_ice * snow_swe`` [J/m2/K] (the bucket holds no liquid);
    * the whole pack's resistance over the covered area
      ``R_s = (snow_swe/f/rho_s)/k_s`` [m2 K/W] lies between that surface node
      and the top soil node, in series with the top soil half-layer (the pack
      is ``snow_swe/f`` thick where it lies, as in
      ``snow_column.snow_thermal_props``; ``empty_cover_swe`` is the limit of
      ``snow_swe/f`` as the pack empties: ``snow_depth_crit`` for the tanh
      cover, 0 for ``f = 1``).  ``rho_s`` is the fixed bulk density
      ``snow_bulk_density_kg_m3``; ``k_s`` is Jordan (1991).  A node at the
      pack MID-depth would expose the surface to only half of ``R_s``.

    Snow-free columns (``snow_swe <= 0``) take the plain soil solve, bit-
    identical to :func:`solve_soil_thermal`, and return ``T_snow_new =
    T_soil_new[:, 0]`` (the node then mirrors the top soil).

    Energy: the solve uses the heat capacity at ``snow_swe`` (the mass the
    caller hands in, i.e. after this step's accumulation, melt and
    sublimation) and starts from ``T_snow``, so every snow-mass change carries
    ice enthalpy at the node's start-of-step temperature.  The atmosphere does
    not account for snowfall enthalpy, so the coupled budget is not closed by
    that term (~0.3 W/m2 while snow falls; accepted 2026-10-03).  ``linear`` as
    in :func:`solve_soil_thermal`.

    Returns ``(T_snow_new (ncol,), T_soil_new (ncol, n_layers))``.
    """
    if surface_conductance is not None:
        # A semi-implicit surface linearises its loss in the skin, which the
        # node caps at T_freeze; its flux must come from
        # snow_node_robin_ground_flux (cap inside the solve) and enter here
        # explicitly.
        raise ValueError(
            "solve_snow_node_soil_thermal does not support surface_conductance "
            "(semi-implicit surface); pass the explicit ground flux from "
            "snow_node_robin_ground_flux.")
    T_soil_bare = solve_soil_thermal(
        T_soil, theta, grid, hydro_config, thermal_config, G_surface, dt,
        layer_source=layer_source, n_substeps=n_substeps, linear=linear)
    swe = jnp.maximum(snow_swe, 0.0)
    rho_s = thermal_config.snow_bulk_density_kg_m3
    on_cover = (snow_cover > 0.0) & (swe > 0.0)
    swe_cov = jnp.where(on_cover, swe / jnp.where(on_cover, snow_cover, 1.0),
                        empty_cover_swe)                           # [kg/m2]
    R_snow = swe_cov / rho_s / snow_thermal_conductivity(rho_s)   # [m2 K/W]
    C_snow = constants.c_pi * swe                                  # [J/m2/K]
    T_snow_cov, T_soil_cov = solve_snow_soil_thermal(
        T_snow[:, None], C_snow[:, None], jnp.zeros_like(T_soil[:, :0]),
        R_snow, snow_cover, T_soil, theta, grid, hydro_config,
        thermal_config, G_surface, dt, layer_source=layer_source,
        n_substeps=n_substeps, linear=linear)
    covered = swe > 0.0
    T_soil_new = jnp.where(covered[:, None], T_soil_cov, T_soil_bare)
    T_snow_new = jnp.where(covered, T_snow_cov[:, 0], T_soil_bare[:, 0])
    return T_snow_new, T_soil_new


def snow_skin_cap(T_snow, width_K: float):
    """The snow-node skin cap ``min(T_snow, T_freeze)`` [K] (a pack's heat above
    freezing is melt, so its surface is never warmer than ``T_freeze``).

    RULE 5 smooth default: ``core.smooth.min_c1`` with band ``width_K`` [K] --
    exactly ``T_freeze`` at and above freezing, exactly ``T_snow`` more than
    ``width_K`` below it, C1 and monotone in between, where it lies between
    ``T_snow`` and ``T_freeze`` (at most ``4 * width_K / 27`` above ``T_snow``,
    never above ``T_freeze``).  ``width_K = 0`` is the hard ``jnp.minimum``.
    """
    if not width_K >= 0.0:
        raise ValueError(f"snow_skin_cap_width_K must be >= 0, got {width_K!r}.")
    if width_K == 0.0:
        return jnp.minimum(T_snow, constants.T_freeze)
    return min_c1(T_snow, constants.T_freeze, 1.0 / width_K)


def snow_node_robin_ground_flux(
    G0, surface_conductance, skin_ref, T_snow, snow_swe, T_soil, theta,
    grid: SoilGrid, hydro_config: SoilHydraulicsConfig,
    thermal_config: SoilThermalConfig, dt: float, *,
    snow_cover, empty_cover_swe: float, n_newton: int = 3,
):
    """:func:`robin_ground_flux` of a SimpleSEB surface over the snow node: the
    tentative solve is :func:`solve_snow_node_soil_thermal` on the start-of-step
    state, as the two-leaf canopy's Picard callback."""
    def _tops(G):
        T_node, T_g = solve_snow_node_soil_thermal(
            T_snow, snow_swe, T_soil, theta, grid, hydro_config,
            thermal_config, G, dt, snow_cover=snow_cover,
            empty_cover_swe=empty_cover_swe, linear=True)   # affine in G
        return T_node, T_g[:, 0]

    return robin_ground_flux(G0, surface_conductance, skin_ref, _tops, snow_cover,
                             thermal_config.snow_skin_cap_width_K, n_newton)


def robin_ground_flux(G0, surface_conductance, skin_ref, tops, snow_cover,
                      cap_width_K: float, n_newton: int = 3):
    """Ground heat flux [W/m2, + into the ground] of a semi-implicit surface over
    snow and soil, with the skin cap INSIDE the solve.

    The surface gives ``G(skin) = G0 - lambda * (skin - skin_ref)``, linearised
    about the skin it was evaluated at.  The skin is the cover blend of the
    capped snow top and the top soil.  ``tops(G) -> (T_snow_top, T_soil_top)`` is
    one snow + soil step under the explicit flux ``G`` and must be affine in it,
    ``T_snow_top = a + b G`` and ``T_soil_top = c + d G`` (one backward-
    Euler step whose coefficients, the apparent heat capacity with freeze/thaw
    included, are evaluated at the start-of-step temperatures; two solves, at
    ``G = 0`` and ``G = 1``, give all four), so the consistent flux is the
    root of the scalar,
    ``F(G) = G - G0 + lambda * (skin(G) - skin_ref)``.  Start: the
    exact root of the hard cap (piecewise linear: unclamped, else the snow top
    pinned at ``T_freeze``); then ``n_newton`` Newton steps on the smooth cap.
    ``lambda >= 0`` (both surface schemes clamp it) and ``b, d >= 0`` give
    ``F' >= 1``: one root, and both hard-cap pieces meet at the snow top reaching
    ``T_freeze``.  The caller applies the returned flux EXPLICITLY in its
    final solve.

    Returns ``(G, residual)``, ``residual = F(G)`` [W/m2] (diagnostic).
    """
    f = snow_cover
    lam = surface_conductance

    # (two solves, not a forward tangent: the tridiagonal solver is custom_vjp)
    a, c = tops(jnp.zeros_like(G0))
    a1, c1 = tops(jnp.ones_like(G0))
    b, d = a1 - a, c1 - c
    tf = constants.T_freeze
    G_free = (G0 + lam * (skin_ref - f * a - (1.0 - f) * c)) / (
        1.0 + lam * (f * b + (1.0 - f) * d))
    G_pin = (G0 + lam * (skin_ref - f * tf - (1.0 - f) * c)) / (
        1.0 + lam * (1.0 - f) * d)
    G = jnp.where(a + b * G_free <= tf, G_free, G_pin)

    def _F(G):
        return G - G0 + lam * (f * snow_skin_cap(a + b * G, cap_width_K)
                               + (1.0 - f) * (c + d * G) - skin_ref)

    for _ in range(n_newton):
        r, dr = jax.jvp(_F, (G,), (jnp.ones_like(G),))
        G = G - r / dr
    return G, _F(G)
