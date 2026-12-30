"""Two-leaf canopy surface scheme (DifferBESS-style).

Newton-Raphson closure of a 6-variable canopy state

    [Tf_Sun, Tf_Sh, Ci_Sun, Ci_Sh, Tc, q_c]

wrapped in an outer Picard loop that reconciles the canopy's
sub-minute turbulent response with the soil column's ~hour thermal
time constant.  Soil skin temperature ``Ts`` is prescribed and updated
between Picard passes by a caller-supplied ``soil_thermal_fn`` callback,
so this module is agnostic to whether the underlying land model is
slab (single explicit layer) or multilayer (implicit column thermal
solver).

``compute_two_leaf_canopy_fluxes`` returns a ``SurfaceFluxOutput`` that
the shared post-flux pipeline in ``step_multilayer_land`` / ``step_land``
consumes — the canopy scheme does not run its own snow / Richards /
soil-thermal post-processing, matching the design decision to keep
the post-flux block in one place.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from legoesm.core.bulk_flux import surface_reference_state
from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.solar import CIRCULAR_ORBIT_OBLIQUITY_DEG, solar_declination
from legoesm.land.canopy.config import (
    CLM5_LEAF_WIDTH,
    CanopyConfig,
    VCMAX25_C3_DEFAULT,
    VCMAX25_C4_DEFAULT,
)
from legoesm.land.canopy.photosynthesis import (
    clm5_leaf_respiration_25, co2_compensation_point)
from legoesm.land.canopy.radiative_transfer import (
    APAR_CONVERSION, CanopyLight, CanopySWOutput, TwoStreamLeafOptics,
    canopy_shortwave_rt, canopy_shortwave_two_stream, split_sw_components,
)
from legoesm.land.canopy.sif import two_leaf_canopy_sif
from legoesm.land.canopy.stability import (
    compute_aerodynamics, sat_specific_humidity, screen_level_temperature,
)
from legoesm.land.canopy.solver import (
    CanopyForcingBundle, solve_canopy_closure_diag, canopy_forward,
    canopy_state_admissible, ground_heat_conductance,
)
from legoesm.land.canopy.energy_balance import soil_surface_evap_resistance
from legoesm.land.surface_scheme.base import SurfaceFluxOutput


# =====================================================================
# Surface-scheme config — alias of the canopy biophysics config.
# =====================================================================
# ``TwoLeafCanopyConfig`` is the user-facing name for the canopy surface
# scheme dispatch.  It is exactly ``canopy.config.CanopyConfig`` (same
# NamedTuple, same fields) so ``isinstance`` dispatch in
# ``step_multilayer_land`` / ``step_land`` can tell it apart from
# ``SimpleSEBConfig`` while the canopy Newton solver continues to read
# its solver-level settings from the same object.  Per-column vegetation,
# physiology, radiative, and aerodynamic parameters live in
# ``CanopyLandParams`` — not here.
TwoLeafCanopyConfig = CanopyConfig

# Extend the default ``n_picard`` / ``picard_omega`` attributes lazily via
# ``getattr`` below — in the current ``CanopyConfig`` they do not exist as
# fields, so the surface scheme falls back to the values used by the
# original ``canopy_land.py`` implementation (n=6, ω=0.15).
_DEFAULT_N_PICARD = 6
_DEFAULT_PICARD_OMEGA = 0.15

# Retry seeds for a column with no converged solution: the cold start with leaf and
# canopy-air temperatures this much below the air, a near and a far one.  On
# humid, light-wind nights the cold start sits on the unstable side of the
# neutral-to-stable switch, where the residual has a local minimum that is not a
# root; the root is 1.5-2.2 K colder, past the ridge.  Measured on 266 such
# recorded columns: cold start converged 34, 1/2/3 K colder 259/260/260; daytime
# unchanged.  At dusk over a dense canopy wet from rain that is not enough, although
# the root is no colder: of 312 recorded columns that the last pass with these two
# seeds left unsolved (rainforest, January and July 2008), 1/3/5/8/12/15 K colder solve
# 6/181/259/306/300/226, from 5 K on in 3-4 iterations (median).  Where starts led to
# different roots, sensible heat differed by 0.3 W/m2 (median; 0.9 at the 95 % quantile).
_RETRY_COOLING_K = (1.0, 8.0)
# The retry seeds' canopy-air humidity is also capped at this fraction of
# saturation at its temperature.  The cold-start humidity (qsat(T_soil) + q_atm)/2
# at Tc = Ta is supersaturated whenever the soil is warmer than the air (measured
# 117-140% on sunny recorded columns); the dew limit then holds the first
# iterates at saturation, the canopy-humidity row loses its leaf and soil
# dependence, and the solve stalls past the iteration cap.  Only the starting
# guess changes; the equations are unchanged, though a different start may
# converge where the old one did not.
_RETRY_RH_CAP = 0.95

# Time constant of the growth-temperature exponential moving average [s].
# 30 days * 86400 s/day = 2.592e6 s.  At dt = 1800 s, ~76 days reach 95 %
# of the equilibrium.  Used by the caller (``step_*_land``) to advance
# the state-carried ``TgC`` field; this module exposes the constant so
# callers can stay consistent.
TGC_EMA_TAU_S: float = 30.0 * 86400.0
CLM5_TGC_EMA_TAU_S: float = 10.0 * 86400.0    # CLM5 T10: also a mean of this form (accumulMod)

# Virtual-temperature coefficient (1−ε)/ε ≈ 0.608, derived from the repo epsilon
# (never hardcoded per CLAUDE.md constants hygiene).
_VIRT_T_COEF = (1.0 - constants.epsilon) / constants.epsilon

# Initial intercellular-CO2 ratio Ci/Ca: chi = _CI_CA_C3 − _CI_CA_C3_MINUS_C4·fC4
# → 0.7 for C3 (fC4=0), 0.4 for C4 (fC4=1).
_CI_CA_C3 = 0.7
_CI_CA_C3_MINUS_C4 = 0.3

# μmol CO2 → gC conversion (molar mass of carbon 12 g/mol × 1e-6 mol/μmol).
_G_C_PER_UMOL_CO2 = 12.0e-6

# --- Scalar fallback defaults for per-column canopy params (used when no
#     CanopyLandParams supplied; DifferBESS / Ryu et al. 2011 midranges) ---
_DEFAULT_LAI = 1.5          # [m2/m2] leaf area index
_DEFAULT_HC = 5.0           # [m] canopy height
_DEFAULT_CI = 0.75          # [-] clumping index
_KN_PER_LEAF_AREA = 0.3     # [-] nitrogen decay per unit of leaf area above (CLM4.5 eq. 8.19-8.21)
_DEFAULT_M_C3 = 9.0         # [-] Ball-Berry slope C3
_DEFAULT_M_C4 = 4.0         # [-] Ball-Berry slope C4
_DEFAULT_B0_C3 = 0.01       # [mol m-2 s-1] Ball-Berry intercept C3
_DEFAULT_B0_C4 = 0.04       # [mol m-2 s-1] Ball-Berry intercept C4
_DEFAULT_ALF = 0.3          # [mol/mol] electron-transport quantum yield
_DEFAULT_ALB_VIS = 0.1      # [-] visible-band albedo
_DEFAULT_ALB_NIR = 0.2      # [-] NIR-band albedo
_DEFAULT_RZ0M = 0.055       # [-] z0m / hc ratio
_DEFAULT_RD = 0.67          # [-] displacement-height / hc ratio
_DEFAULT_D_LEAF = 0.025     # [m] characteristic leaf width (Schuepp 1993 midrange)


def compute_prognostic_lai(
    carbon_state,
    land_config,
    canopy_config: "TwoLeafCanopyConfig",
) -> jnp.ndarray | None:
    """Phase 6 / Stage 2b: prognostic LAI from the foliar carbon pool.

    Returns ``carbon_state.C_fol / LCMA`` when all three conditions hold:

    1. ``canopy_config.use_prognostic_lai`` is True (opt-in; defaults
       to False until the reverse-mode NaN through the MOST scan is
       resolved — see ``monin_obukhov_stability`` follow-up).
    2. ``land_config.carbon.scheme == "differland"``.
    3. ``carbon_state is not None``.

    Returns ``None`` otherwise, in which case callers fall through to
    the prescribed ``CanopyLandParams.LAI`` (or the scalar default).

    ``LCMA`` is read from ``land_config.carbon.LCMA`` — the leaf carbon
    mass per unit area [gC / m²] that maps the prognostic foliar pool
    onto a LAI value.  The typical DifferLand default is 50 gC/m²,
    giving ``LAI = 4`` at the ``C_fol_init = 200`` pool size.

    Notes
    -----
    - Canopy height ``hc`` stays prescribed in Phase 6 — there is no
      simple allometric mapping from the wood pool to canopy height,
      and the canopy closure is much less sensitive to ``hc`` than
      to ``LAI``.
    - The forward pass is fully differentiable wrt ``C_fol`` (``dLAI /
      dC_fol = 1 / LCMA``); ``jax.grad`` through the full
      ``C_fol → LAI → canopy Newton`` loop is finite + nonzero (guarded by
      ``test_prognostic_lai_jax_grad_through_feedback``).
    """
    if not getattr(canopy_config, "use_prognostic_lai", False):
        return None
    if carbon_state is None:
        return None
    if getattr(land_config.carbon, "scheme", "none") != "differland":
        return None
    LCMA = land_config.carbon.LCMA
    return carbon_state.C_fol / jnp.maximum(LCMA, 1e-6)


def advance_TgC_ema(
    TgC_old: jnp.ndarray,
    T_air_K: jnp.ndarray,
    dt: float,
    tau_s: float = TGC_EMA_TAU_S,
) -> jnp.ndarray:
    """One step of the exponential moving average on T_air [°C], 30 days by default.

    ``TgC_new = TgC_old + (dt / tau) * (T_air_C - TgC_old)``

    Parameters
    ----------
    TgC_old : current 30-day mean growth temperature [°C]
    T_air_K : instantaneous near-surface air temperature [K]
    dt      : time step [s]
    """
    T_air_C = T_air_K - constants.T_freeze
    alpha = dt / tau_s
    return TgC_old + alpha * (T_air_C - TgC_old)


def static_canopy_roughness(lp, ncol):
    """(z0m, d) from the PRESCRIBED canopy geometry with exactly the defaults
    and the aerodynamics function of the canopy solve below."""
    _lp_lai = _get(lp, "LAI", None)
    LAI = jnp.full(ncol, _DEFAULT_LAI) if _lp_lai is None else _lp_lai
    return compute_aerodynamics(
        _get(lp, "hc", jnp.full(ncol, _DEFAULT_HC)), LAI,
        _get(lp, "rz0m", jnp.full(ncol, _DEFAULT_RZ0M)),
        _get(lp, "rd", jnp.full(ncol, _DEFAULT_RD)))


def canopy_band_albedo(lp, ncol):
    """``(visible, near-infrared)`` albedo of the columns, with exactly the
    defaults of the canopy solve below where ``lp`` names none."""
    return (_get(lp, "ALB_VIS", jnp.full(ncol, _DEFAULT_ALB_VIS)),
            _get(lp, "ALB_NIR", jnp.full(ncol, _DEFAULT_ALB_NIR)))


_TWO_STREAM_OPTICS_FIELDS = ("rho_vis", "tau_vis", "rho_nir", "tau_nir",
                             "phi1", "phi2", "kd", "cos2_theta")


def _get(lp, name: str, fallback):
    """Read from per-column params if available; else return fallback.

    ``None``-valued fields count as absent: LandSurfaceParams declares every
    optional field with a ``None`` default, so ``getattr`` finds the attribute
    and hands back the ``None`` — which then detonates arithmetic ("float -
    NoneType") the first time a setup runs that never populated the field. The
    LAI read below had grown its own local guard for exactly this; the AMIP
    two-leaf run on the Voronoi mesh then hit the same trap on ``fC4``. One
    guard here covers every field the same way.
    """
    if lp is None:
        return fallback
    got = getattr(lp, name, None)
    return fallback if got is None else got


def scale_leaf_traits(land_params, config):
    """``land_params`` with leaf capacity and stomatal slope times the factors of ``config.carbon``.

    Capacity is Vcmax25, from which the canopy derives electron transport and leaf respiration; C3
    and C4 leaves share a factor.  A plant type of a column that leaves a trait unset has the
    column's.  The default, a plain 1.0 for both, returns ``land_params`` itself.
    """
    capacity, slope = config.carbon.leaf_capacity_scale, config.carbon.stomatal_slope_scale
    if all(isinstance(v, (int, float)) and v == 1 for v in (capacity, slope)):
        return land_params
    factors = dict(Vcmax25_C3_leaf=capacity, Vcmax25_C4_leaf=capacity, m_C3=slope, m_C4=slope)
    if (not isinstance(config.surface_scheme, TwoLeafCanopyConfig)
            or any(getattr(land_params, name, None) is None for name in factors)):
        raise ValueError("leaf_capacity_scale and stomatal_slope_scale act on the two-leaf canopy "
                         "with land_params that hold leaf capacity and slope")
    out = land_params._replace(**{name: getattr(land_params, name) * f for name, f in factors.items()})
    tiles = getattr(land_params, "tiles", None)
    if tiles is not None:                                       # the types are the last axis
        own = {name: getattr(tiles.params, name) * (f if jnp.ndim(f) == 0 else f[..., None])
               for name, f in factors.items() if getattr(tiles.params, name) is not None}
        out = out._replace(tiles=tiles._replace(params=tiles.params._replace(**own)))
    return out


def photoperiod_factor(lat, doy):
    """``(day length / longest day of the year)^2`` in [0.01, 1]: how leaf capacity
    follows the season in CLM (CLM4.5 technical note eqs. 8.24-8.25).

    ``lat`` [rad], ``doy`` days since January 1.  KNOWN DIFFERENCE vs CLM: the
    declination is ``core.solar.solar_declination``'s single harmonic with its own
    maximum (23.45 degrees), not CLM's orbit (at most 0.26 degrees apart).
    """
    lat = jnp.clip(lat, -0.5 * jnp.pi + 1e-6, 0.5 * jnp.pi - 1e-6)   # tan is finite at the poles
    def half_day(declination):
        x = -jnp.tan(lat) * jnp.tan(declination)
        rises = jnp.abs(x) < 1.0                     # else polar night (0) or polar day (pi)
        return jnp.where(rises, jnp.arccos(jnp.where(rises, x, 0.0)), jnp.where(x > 0.0, 0.0, jnp.pi))
    longest = half_day(jnp.sign(lat) * CIRCULAR_ORBIT_OBLIQUITY_DEG * constants.DEG_TO_RAD)
    return jnp.clip((half_day(solar_declination(doy + 1.0)) / longest) ** 2, 0.01, 1.0)   # coeff-ok: eq. 8.24's floor


def _next_stress(fluxes, stress, sunlit, LAI, leaf_share, lam, leaf_stress_fn):
    """Water stress of sunlit and shaded leaves that goes with the demand of a solved canopy.

    ``leaf over boundary``: conductances in series; a stress ``s`` on the stomata leaves the
    demand ``E (r + 1) / (r + s)`` for a transpiration ``E`` with ``r = gs Rb`` stressed.  Leaves
    that CLM5's cut-offs closed (stress 0, never by default) stay closed for the step."""
    share = 1.0 if leaf_share is None else leaf_share
    ratio, demand = [], []
    for part, s in zip(("Sun", "Sh"), stress):
        # Rb is that of leaves and stems; the leaves alone have Rb / share, as in the solver.
        r = fluxes["gs_" + part] * fluxes["Rb_" + part] / share
        E = (fluxes["LE_" + part] - fluxes["LE_wet_" + part]) / lam
        s = jnp.where(s > 0.0, s, 1.0)
        ratio.append(r / s)
        demand.append(E * (r + 1.0) / (r + s))
    new = leaf_stress_fn(*demand, *ratio, sunlit * LAI, (1.0 - sunlit) * LAI)
    return tuple(jnp.where(s > 0.0, n, 0.0) for s, n in zip(stress, new))


def compute_two_leaf_canopy_fluxes(
    *,
    T_soil_top: jnp.ndarray,          # (ncol,) soil skin T start-of-step [K]
    forcing: AtmToSurface,
    canopy_config: TwoLeafCanopyConfig,
    land_config,                      # MultiLayerLandConfig or LandConfig (for z_ref, beta_min)
    canopy_params,                    # CanopyLandParams | None
    w_frac_rz: jnp.ndarray,           # (ncol,) root-zone-weighted soil moisture beta
    wind_speed: jnp.ndarray,          # (ncol,)
    wind_dir_x: jnp.ndarray,          # (ncol,)
    wind_dir_y: jnp.ndarray,          # (ncol,)
    soil_thermal_fn: Callable[[jnp.ndarray, float], jnp.ndarray],
    dt: float,
    TgC_override: jnp.ndarray | None = None,
    LAI_override: jnp.ndarray | None = None,
    w_frac_soil_evap: jnp.ndarray | None = None,
    soil_surface_relsat: jnp.ndarray | None = None,
    fwet: jnp.ndarray | None = None,
    photoperiod: jnp.ndarray | None = None,  # (ncol,) factor on leaf capacity
    fwet_per_supply: jnp.ndarray | None = None,  # (ncol,) [m2 s/kg] store limit
    canopy_seed: jnp.ndarray | None = None,  # (ncol, 6) warm start; see below
    ground_emissivity: jnp.ndarray | None = None,  # (ncol,) overrides cc.epss
    ground_latent_heat: jnp.ndarray | None = None,  # (ncol,) [J/kg] soil LE charge
    soil_surface_resistance: jnp.ndarray | None = None,  # (ncol,) [s/m]
    ground_bare_weight: jnp.ndarray | None = None,       # (ncol,) [-]
    ground_snow: jnp.ndarray | None = None,              # (ncol,) [-] snow-covered share
    canopy_light: CanopyLight | None = None,             # (ncol,) each
    ground_roughness: jnp.ndarray | None = None,         # (ncol,) [m]
    thin_ground: bool = False,        # its skin may be a thin layer of snow: see the Picard loop
    leaf_stress_fn: Callable | None = None,  # CanopyConfig.plant_water_stress = "hydraulics"
    band_albedo: tuple[jnp.ndarray, jnp.ndarray] | None = None,  # (ncol,) each
) -> SurfaceFluxOutput:
    """Compute surface fluxes via the two-leaf canopy Newton + Picard closure.

    Parameters
    ----------
    T_soil_top : start-of-step soil skin temperature, shape ``(ncol,)``.
    forcing    : atmospheric forcing fields.
    canopy_config : ``TwoLeafCanopyConfig`` — solver and biophysics settings.
    land_config : the enclosing ``MultiLayerLandConfig`` / ``LandConfig`` —
                  only ``z_ref``, ``emissivity_land``, ``albedo_land`` are
                  used from here (the surface scheme does not touch soil
                  hydraulics / thermal configs; those are the caller's
                  responsibility via ``soil_thermal_fn``).
    canopy_params : optional per-column ``CanopyLandParams``.  When
                    ``None``, scalar defaults are used.
    w_frac_rz   : root-zone-weighted soil moisture availability,
                    shape ``(ncol,)``.  Used as both ``fStress_soil``
                    (soil evaporation stress) and ``fStress_vcmax``
                    (photosynthesis down-regulation).  Provided by the
                    caller from its own soil model — multilayer computes
                    ``sum(root_frac * beta_root)`` over the soil column;
                    slab uses the bucket fraction ``W / W_max``.
    wind_speed, wind_dir_x, wind_dir_y : pre-computed wind magnitude and
                    unit direction.
    soil_thermal_fn : ``(G [W/m^2], dt [s]) -> Ts_new [K]`` callback.
                    The canopy Picard loop calls this each iteration to
                    advance a tentative soil thermal step and update the
                    prescribed ``Ts_bc``.  Slab callers supply an explicit
                    single-layer update; multilayer callers wrap
                    ``solve_soil_thermal``.
    dt          : time step [s].
    photoperiod : ``photoperiod_factor(lat, doy)``, required by
                    ``canopy_config.photoperiod_capacity`` and read only then.
    ground_emissivity : optional per-column emissivity of the ground under the
                    canopy (e.g. the snow-cover blend of snow and soil); ``None``
                    uses the configured soil emissivity ``epss``.
    ground_latent_heat : optional per-column latent heat [J/kg] charged to the
                    ground latent flux inside the solve (over snow the caller's
                    ``surface_latent_heat(T, snow weight)``, #1875); ``None``
                    charges ``L_v(T_soil_top)`` like the leaves.  Returned as
                    ``SurfaceFluxOutput.L_soil``.
    soil_surface_resistance : optional resistance of the soil to evaporation, in
                    place of the one from ``soil_surface_relsat`` (Sellers 1992 +
                    litter).
    ground_bare_weight : optional weight of the bare-ground transfer coefficient
                    between ground and canopy air
                    (``stability.compute_below_canopy_resistance``).
    canopy_light : the sunlight absorbed by leaves and ground
                    (``radiative_transfer.clm5_canopy_light``), required by
                    ``canopy_config.sw_scheme = "clm5"`` and read only then; the leaf and
                    stem areas of ``canopy_params`` are then those above the snow.
    ground_roughness : optional roughness length of the ground, in place of bare soil's.
    band_albedo : optional visible and near-infrared albedo of the columns, in place
                    of :func:`canopy_band_albedo` of ``canopy_params``.

    Returns
    -------
    SurfaceFluxOutput with canopy diagnostics (``Tf_Sun``, ``gs_Sun``,
    ``n_iters``, ``f_veg``) populated.  ``stomatal_ratio`` is 1.0 because
    the canopy computes LE from leaf-level humidity gradients directly
    (no ``beta * q_sat`` proxy).
    """
    # Fail-early dispatch check on the static string fields (stomatal_model):
    # this runs at land-component setup, before any jitted canopy solve, so a
    # typo aborts here with a clear message rather than deep in the JAX kernel.
    cc = canopy_config.validate()
    lp = canopy_params
    ncol = T_soil_top.shape[0]

    # ---- Resolve per-column parameters (fall back to scalar defaults) ----
    # LAI priority: (1) caller-supplied ``LAI_override`` (prognostic from
    # ``C_fol / LCMA`` when carbon+canopy both active, Phase 6); (2)
    # ``CanopyLandParams.LAI`` (prescribed); (3) scalar default 1.5.
    if LAI_override is not None:
        LAI    = LAI_override
    else:
        # ``lp.LAI`` is now a real field on LandSurfaceParams (prescribed spatial
        # climatology); it is None only for non-CLM setups that never populated it,
        # in which case fall back to the scalar default (getattr alone would hand
        # back the None and break the canopy math).
        _lp_lai = _get(lp, "LAI",     None)
        LAI    = jnp.full(ncol, _DEFAULT_LAI) if _lp_lai is None else _lp_lai
    hc         = _get(lp, "hc",       jnp.full(ncol, _DEFAULT_HC))
    fC4        = _get(lp, "fC4",      jnp.zeros(ncol))
    _clm5_light = cc.sw_scheme == "clm5"
    if _clm5_light and canopy_light is None:
        raise ValueError("sw_scheme='clm5' needs the caller's canopy_light, which the "
                         "multilayer land step builds with canopy_two_stream_albedo")
    CI         = (jnp.ones(ncol) if _clm5_light      # CLM5's plants are not clumped
                  else _get(lp, "CI", jnp.full(ncol, _DEFAULT_CI)))
    kn         = _get(lp, "kn",       _KN_PER_LEAF_AREA * LAI / jnp.maximum(CI, 1e-6))

    # ---- Below-canopy soil-surface evaporation resistance [s/m] ----
    # Sellers (1992) r_ss + Sakaguchi-Zeng (2009) litter, added in SERIES with the
    # below-canopy aerodynamic resistance inside the soil energy balance (see
    # energy_balance.soil_surface_evap_resistance).  Only the MULTILAYER soil path
    # supplies ``soil_surface_relsat`` (top-layer theta_1/theta_sat); the slab path
    # leaves it None -> zero resistance (unchanged legacy behaviour).  The
    # ``soil_evap_series_resistance`` gate is a static Python bool on the config
    # (feature gate — not a traced select), and the short-circuit guarantees the
    # config field is only read when the multilayer caller opted in.
    # ``getattr`` default False so a slab ``LandConfig`` (which has no
    # ``soil_evap_series_resistance`` field) resolves to the documented
    # feature-off semantics instead of raising ``AttributeError`` if a caller
    # ever supplies ``soil_surface_relsat`` with a non-multilayer config
    # (matches the ``use_prognostic_lai`` getattr gate above; the multilayer
    # path always carries the real bool).  Still a static Python bool → the
    # ``if`` is a compile-time feature gate, not a traced select.
    if soil_surface_resistance is not None:
        r_soil_surface = soil_surface_resistance
    elif soil_surface_relsat is not None and getattr(
            land_config, "soil_evap_series_resistance", False):
        # Litter cover is driven by a persistent STRUCTURAL LAI (a deciduous forest
        # floor keeps its litter through the leaf-off season); fall back to the
        # prescribed LAI when the caller does not supply ``litter_LAI``;
        # diagnostic live foliage must not remove persistent litter cover.
        _litter_LAI = getattr(lp, "litter_LAI", None) if lp is not None else None
        if _litter_LAI is None:
            _litter_LAI = _get(lp, "LAI", jnp.full(ncol, _DEFAULT_LAI))
        r_soil_surface = soil_surface_evap_resistance(
            soil_surface_relsat, LAI, land_config.soil_evap_litter_resistance_s_m,
            litter_LAI=_litter_LAI)
    else:
        r_soil_surface = jnp.zeros(ncol)
    # No-PFT fallback Vcmax25: DBF-temperate (C3) / mean C4 grass+crop (C4),
    # not a flat 60/40.  A driver should pre-assign per-column Vcmax25 from
    # ``lookup_vcmax25(pft, climate)`` (canopy.config) when PFTs are known.
    Vc3_leaf   = _get(lp, "Vcmax25_C3_leaf", jnp.full(ncol, VCMAX25_C3_DEFAULT))
    Vc4_leaf   = _get(lp, "Vcmax25_C4_leaf", jnp.full(ncol, VCMAX25_C4_DEFAULT))
    m_C3       = _get(lp, "m_C3",     jnp.full(ncol, _DEFAULT_M_C3))
    m_C4       = _get(lp, "m_C4",     jnp.full(ncol, _DEFAULT_M_C4))
    b0_C3      = _get(lp, "b0_C3",    jnp.full(ncol, _DEFAULT_B0_C3))
    b0_C4      = _get(lp, "b0_C4",    jnp.full(ncol, _DEFAULT_B0_C4))
    alf        = _get(lp, "alf",      jnp.full(ncol, _DEFAULT_ALF))
    # TgC is handled below — the priority order (state EMA > lp > forcing)
    # is set after all the other per-column params are resolved.
    ALB_VIS, ALB_NIR = (canopy_band_albedo(lp, ncol) if band_albedo is None
                        else band_albedo)
    rz0m       = _get(lp, "rz0m",     jnp.full(ncol, _DEFAULT_RZ0M))
    rd         = _get(lp, "rd",       jnp.full(ncol, _DEFAULT_RD))
    # Characteristic leaf width [m]: a width given per column (tower sites bring theirs)
    # wins; None (the driver's plant map has none) -> 0.025 m (Schuepp 1993 midrange),
    # matching PFT_LEAF_WIDTH's default leaf class, or CLM5's with its plant constants.
    _epsf_col = _get(lp, "epsf", None)   # per-column leaf emissivity, else cc.epsf
    _d_leaf_in = _get(lp, "d_leaf", None)
    d_leaf = (jnp.full(ncol, CLM5_LEAF_WIDTH if cc.plant_constants == "clm5" else _DEFAULT_D_LEAF)
              if _d_leaf_in is None else _d_leaf_in)
    # NB: the two-stream ``canopy_longwave_rt`` resolves longwave from the
    # SEPARATE leaf and soil emissivities (cc.epsf / cc.epss) and exports the
    # conservative column ``eps_eff`` used as the surface emissivity below.  The
    # single broadband ``CanopyLandParams.emissivity`` has no unique mapping to
    # that leaf/soil pair, so this scheme uses the config-resolved pair and does
    # NOT consume the broadband field — that field drives the simpler SEB/slab
    # path instead (``simple_seb.compute_seb_fluxes``).  (Threading an OBSERVED
    # broadband emissivity into the two-stream RT would be a deliberate mapping
    # policy — a separate, validated change.)

    # ``TgC`` priority:
    #   1. Caller-supplied ``TgC_override`` (state-carried 30-day EMA from
    #      ``advance_TgC_ema``, threaded by ``step_*_land``).
    #   2. Per-column ``CanopyLandParams.TgC`` (externally prescribed).
    #   3. Instantaneous ``forcing.T_lowest - constants.T_freeze`` (degraded fallback;
    #      not a true 30-day mean — emits sensible but biased Vcmax
    #      acclimation outside any coupled / standalone driver).
    if TgC_override is not None:
        TgC = TgC_override
    else:
        TgC = _get(lp, "TgC", forcing.T_lowest - constants.T_freeze)

    # ---- Soil moisture stress ----
    # Photosynthesis/transpiration down-regulation uses the ROOT-ZONE beta.
    # Bare-soil evaporation is governed by the fast-drying SURFACE layer, not the
    # root zone: when ``w_frac_soil_evap`` (a top-layer availability) is supplied
    # by the caller, use it for ``fStress_soil``; otherwise fall back to the
    # root-zone beta (legacy behaviour).  Using the root-zone beta for soil evap
    # over-estimated forest-floor evaporation (it stays wet while the surface
    # dries), inflating LE and starving H.
    # Vcmax / transpiration down-regulation; with hydraulics the plant's own, in the loop below
    fStress_vcmax = w_frac_rz if leaf_stress_fn is None else jnp.ones_like(w_frac_rz)
    fStress_soil  = (w_frac_rz if w_frac_soil_evap is None
                     else w_frac_soil_evap)   # soil evaporation stress

    if cc.photoperiod_capacity:
        if photoperiod is None:
            raise ValueError("photoperiod_capacity needs the caller's photoperiod factor")
        Vc3_leaf, Vc4_leaf = Vc3_leaf * photoperiod, Vc4_leaf * photoperiod
    Vc3_leaf_stressed = Vc3_leaf * fStress_vcmax
    Vc4_leaf_stressed = Vc4_leaf * fStress_vcmax
    # CLM5's Medlyn slope and intercept are traits of the plant: drought lowers the
    # capacity only, and ``stress_b0`` is not read.
    _own_traits = cc.stomatal_model == "medlyn_clm"
    _m_stress = 1.0 if _own_traits else fStress_vcmax
    m_eff  = m_C3  * _m_stress
    # The Ball-Berry INTERCEPT b0 is the cuticular / residual minimum conductance.
    # ``cc.stress_b0`` (static Python bool) controls whether soil-moisture stress
    # down-regulates it too: True = legacy (b0 also stressed); False keeps the
    # cuticular leak alive under drought (baseline dry-season transpiration; the
    # photosynthesis-linked SLOPE m is still stressed).  ``_b0_stress`` is the
    # traced factor (1) or the plain scalar 1.0 — a compile-time branch, not a
    # traced select.
    _b0_stress = fStress_vcmax if cc.stress_b0 and not _own_traits else 1.0
    b0_eff = b0_C3 * _b0_stress
    m_mix  = (1.0 - fC4) * m_eff  + fC4 * m_C4  * _m_stress
    b0_mix = (1.0 - fC4) * b0_eff + fC4 * b0_C4 * _b0_stress

    # ---- Aerodynamics ----
    # CLM5: stems make a canopy rough, too.
    z0m, displa = compute_aerodynamics(
        hc, LAI + _get(lp, "SAI_dom", 0.0) if _clm5_light else LAI, rz0m, rd,
        **({} if ground_roughness is None else {"z0mg": ground_roughness}))
    # Lift reference height above the displacement + roughness sub-layer.
    Ta, z_ref_base = surface_reference_state(
        forcing.T_lowest, land_config.z_ref, forcing.z_lowest)
    z_ref = jnp.maximum(z_ref_base, displa + 10.0 * z0m + 2.0)

    # ---- SW decomposition ----
    cos_zenith = forcing.cos_zenith
    # Clip strictly below 1 before arccos: d/dx arccos(x) = -1/sqrt(1-x^2)
    # diverges at x=1 (subsolar point) and clip zeroes the subgradient above 1,
    # so the reverse-mode VJP would give 0*inf = NaN in the cos_zenith cotangent.
    SZA = jnp.degrees(jnp.arccos(jnp.clip(cos_zenith, 0.0, 1.0 - 1e-7)))
    PAR_dir, PAR_diff, NIR_dir, NIR_diff, UV = split_sw_components(
        forcing.sw_down, cos_zenith)

    # Stems and dead leaves shade like leaves and mix evenly with them, but hold no
    # capacity: the partition runs on leaf + stem area with the capacity diluted by
    # the leaf share, and the leaves use that share of the absorbed light.  The canopy
    # solve then runs on the same area: all of it absorbs, emits longwave and gives
    # off heat, only the leaves transpire.  KNOWN DIFFERENCE vs CLM
    # (SurfaceAlbedoMod vcmaxcintsun): there the stems shade the leaves but not the
    # capacity of the leaves, so sunlit leaves get more than the capacity at the
    # canopy top (19 % at leaf area 1, stem area 0.8 without nitrogen decay).
    canopy_area, leaf_share, rd25 = LAI, None, (None, None)
    if _clm5_light:       # the capacity of leaves alone, sunlit and shaded
        _capacity = [v * a for v in (Vc3_leaf_stressed, Vc4_leaf_stressed)
                     for a in (canopy_light.leaf_sun, canopy_light.leaf_sha)]
        if cc.plant_constants == "clm5":   # leaf nitrogen lies in the light as the capacity does
            _both = canopy_light.leaf_sun + canopy_light.leaf_sha
            _lit = canopy_light.leaf_sun / jnp.where(_both > 0.0, _both, 1.0)
            _respired = fStress_vcmax * clm5_leaf_respiration_25(lp.pft_dom, TgC, LAI)
            rd25 = (_respired * _lit, _respired * (1.0 - _lit))
    if cc.stems_in_canopy or _clm5_light:
        stems = _get(lp, "SAI_dom", None)
        if stems is None:
            raise ValueError("stems_in_canopy and sw_scheme='clm5' need CanopyLandParams.SAI_dom")
        canopy_area = LAI + stems
        # the floor keeps a leafless canopy finite; it holds no capacity then
        leaf_share = jnp.maximum(LAI / jnp.maximum(canopy_area, 1e-6), 1e-6)
        Vc3_leaf_stressed, Vc4_leaf_stressed = (
            v * LAI / jnp.maximum(canopy_area, 1e-6) for v in (Vc3_leaf_stressed, Vc4_leaf_stressed))
    if cc.sw_scheme == "ryu":
        sw_rt = canopy_shortwave_rt(
            PAR_dir, PAR_diff, NIR_dir, NIR_diff, UV,
            SZA, canopy_area, CI, ALB_VIS, ALB_NIR,
            Vc3_leaf_stressed, Vc4_leaf_stressed, kn)
    elif cc.sw_scheme == "two_stream":
        _optics = [_get(lp, f"leaf_{n}", None) for n in _TWO_STREAM_OPTICS_FIELDS]
        if any(o is None for o in _optics):
            raise ValueError(
                "sw_scheme='two_stream' needs per-column leaf optics (CanopyLandParams "
                f"leaf_{'/'.join(_TWO_STREAM_OPTICS_FIELDS)}); this driver does not build "
                "them (fill them with radiative_transfer.two_stream_leaf_optics(pft))")
        sw_rt = canopy_shortwave_two_stream(
            PAR_dir, PAR_diff, NIR_dir, NIR_diff, UV,
            SZA, canopy_area, CI, ALB_VIS, ALB_NIR,
            Vc3_leaf_stressed, Vc4_leaf_stressed, kn,
            TwoStreamLeafOptics(*_optics), cc.two_stream_clip_width)
    elif _clm5_light:
        sw_rt = CanopySWOutput(
            canopy_light.fSun, canopy_light.par_sun * APAR_CONVERSION,
            canopy_light.par_sha * APAR_CONVERSION, canopy_light.sw_sun,
            canopy_light.sw_sha, canopy_light.sw_ground, *_capacity)
    else:
        raise ValueError(f"unknown sw_scheme {cc.sw_scheme!r}; must be one of "
                         "('ryu', 'two_stream', 'clm5')")
    if cc.stems_in_canopy or _clm5_light:
        sw_rt = sw_rt._replace(APAR_Sun=sw_rt.APAR_Sun * leaf_share,
                               APAR_Sh=sw_rt.APAR_Sh * leaf_share)

    # ---- Thermodynamic / atmosphere variables ----
    Ps    = forcing.p_surface
    q_atm = forcing.q_lowest
    rhoa  = forcing.rho_lowest
    Tv_atm = Ta * (1.0 + _VIRT_T_COEF * q_atm)
    from legoesm.thermo import latent_heat_sublimation, latent_heat_vaporization
    # the L of water and ice the multilayer inverts (same T)
    T_latent = jnp.full_like(T_soil_top, constants.T_freeze) if cc.constant_latent_heat else T_soil_top
    lam   = latent_heat_vaporization(T_latent)
    Cp    = constants.c_pd
    Ca    = forcing.co2_ppmv

    # ---- Initial Newton state ----
    Ts_old   = T_soil_top
    q_s_init = sat_specific_humidity(Ts_old, Ps)
    q_c_init = 0.5 * (q_s_init + q_atm)
    chi = _CI_CA_C3 - _CI_CA_C3_MINUS_C4 * fC4
    Ci_init = Ca * chi

    cold_state = jnp.stack(
        [Ta, Ta, Ci_init, Ci_init, Ta, q_c_init], axis=-1)  # (ncol, 6)

    def _retry_state(cooling):
        T = Ta - cooling
        q_c = jnp.minimum(q_c_init, _RETRY_RH_CAP * sat_specific_humidity(T, Ps))
        return jnp.stack([T, T, Ci_init, Ci_init, T, q_c], axis=-1)

    # ---- Warm start (numerical cache) ----
    # ``canopy_seed`` is the previous timestep's LAST CONVERGED solution, carried
    # by the caller.  A column whose seed is not finite (never solved yet, or the
    # previous solve failed) OR lies outside the physical box a root may occupy
    # (a cache written before that box was enforced -- restarts heal here) falls
    # back to the cold start above.  The seed is sanitised BEFORE the select:
    # ``where`` evaluates both branches, and a NaN in the discarded one would
    # poison a reverse-mode tangent.
    #
    # The solve's adjoint returns a ZERO cotangent for its seed (``solver.
    # solve_bwd``), but that does NOT make the answer seed-independent: the
    # residual has spurious roots, and which one a far-off seed reaches is the
    # defect the admissibility box exists to reject.
    if canopy_seed is None:
        initial_state = cold_state
    else:
        _seed = jnp.asarray(canopy_seed, cold_state.dtype)
        _ok = canopy_state_admissible(_seed)[:, None]
        initial_state = jnp.where(_ok, jnp.nan_to_num(_seed), cold_state)

    def _bcast(v):
        if hasattr(v, "shape") and v.shape == (ncol,):
            return v
        return jnp.broadcast_to(jnp.asarray(v), (ncol,))

    def _build_bundle(Ts_bc, stress=(None, None)):
        return CanopyForcingBundle(
            stress_Sun=stress[0], stress_Sh=stress[1],
            LAI=canopy_area, SZA=SZA, La=forcing.lw_down,
            epsf=_bcast(cc.epsf if _epsf_col is None else _epsf_col),
            epss=_bcast(cc.epss if ground_emissivity is None else ground_emissivity),
            fSun=sw_rt.fSun,
            APAR_Sun=sw_rt.APAR_Sun, APAR_Sh=sw_rt.APAR_Sh,
            Vcmax25_Sun=sw_rt.Vcmax25_C3Sun, Vcmax25_Sh=sw_rt.Vcmax25_C3Sh,
            Vcmax25_C4Sun=sw_rt.Vcmax25_C4Sun, Vcmax25_C4Sh=sw_rt.Vcmax25_C4Sh,
            ASW_Sun=sw_rt.ASW_Sun, ASW_Sh=sw_rt.ASW_Sh, ASW_Soil=sw_rt.ASW_Soil,
            Ts_bc=Ts_bc,
            Ca=_bcast(Ca), Ps=Ps, Ta=Ta,
            lam=_bcast(lam), Cp=_bcast(Cp), rhoa=rhoa, Tv_atm=Tv_atm, q_atm=q_atm,
            m=m_mix, b0=b0_mix, alf=alf, TgC=TgC, Rd25_Sun=rd25[0], Rd25_Sh=rd25[1],
            fC4=fC4, fStress_soil=fStress_soil,
            ur=wind_speed, CI=CI, z0m=z0m, displa=displa, z0=z_ref,
            cv=_bcast(cc.cv), d_leaf=d_leaf,
            r_soil_surface=r_soil_surface,
            fwet=(jnp.zeros_like(w_frac_rz) if fwet is None
                  else jnp.broadcast_to(fwet, w_frac_rz.shape)),
            fwet_per_supply=(None if fwet_per_supply is None
                             else jnp.broadcast_to(fwet_per_supply, w_frac_rz.shape)),
            lam_air=_bcast(lam) if cc.constant_latent_heat else None,
            lam_soil=None if ground_latent_heat is None else _bcast(ground_latent_heat),
            ground_snow=None if ground_snow is None else _bcast(ground_snow),
            lam_snow=None if ground_snow is None else latent_heat_sublimation(T_latent),
            leaf_share=leaf_share,
            ground_bare_weight=(None if ground_bare_weight is None
                                else _bcast(ground_bare_weight)),
            kd_lw=_bcast(1.0) if _clm5_light else None,      # CLM5: emv = 1 - exp(-(L + S))
            z0mg=None if ground_roughness is None else _bcast(ground_roughness),
        )

    def _solve_one_col(x0, bun):
        # Diagnostic entry point: identical solve, plus the terminal residual /
        # damping / cap-exit flag the caller needs to tell a stalled column from
        # a nearly-solved one.  Gradients are unchanged (zero cotangent on every
        # diagnostic output).
        return solve_canopy_closure_diag(x0, bun, cc)

    def _fwd_one_col(xf, bun):
        return canopy_forward(xf, bun, cc.LE_module, cc.stomatal_model,
                               cc.le_cap_mode, cc.use_ta_for_photosynthesis,
                               cc.rh_cap_smoothing_width,
                               cc.zeta_cap_smoothing_width,
                               cc.most_n_iters,
                               cc.wet_supply_smoothing_width)

    # ---- Outer Picard loop: canopy closure ↔ soil thermal ----
    # See canopy_land.py module notes for the stability analysis.  The
    # soil_thermal_fn callback is responsible for advancing Ts tentatively
    # given the Picard-iterate G; slab and multilayer callers supply
    # different implementations.
    n_picard = getattr(cc, "n_picard", _DEFAULT_N_PICARD)
    omega    = getattr(cc, "picard_omega", _DEFAULT_PICARD_OMEGA)
    Ts_bc_k = Ts_old

    # Each Picard pass RESEEDS from the previous pass's converged solution
    # instead of restarting cold.  Successive passes differ only in ``Ts_bc``,
    # which the relaxation moves by a fraction of a kelvin, so the previous
    # solution is a far better seed than the air temperature — same fixed point,
    # fewer iterations to reach it.  Only a CONVERGED pass earns the right to
    # seed the next one: a failed solve's last iterate is not a root, and
    # reusing it would let one bad pass cascade through the rest.
    # ``x_conv`` holds the last CONVERGED solution per column, NaN until one
    # exists; it is both the next pass's seed and (after the loop) the cache
    # handed back to the caller.
    # A column with no converged solution yet changes its seed from pass to pass
    # (``seeds``), so a seed that led the solve astray gets a different retry inside
    # the same call.  The passes run over every column anyway (one batch), so this
    # costs nothing.  The last pass starts near: a column that stays unsolved takes
    # its last iterate's fluxes, and one from the far start can be out of bounds.  A
    # failed pass still relaxes the soil boundary with its cold-state fallback
    # flux (the one the land step accepts if the column ends unsolved); freezing
    # it held desert columns at their start-of-step soil.  Acceptance stays tied
    # to the LAST pass.
    x_conv = jnp.full_like(initial_state, jnp.nan)
    near, far = map(_retry_state, _RETRY_COOLING_K)
    seeds = (initial_state, near, far, initial_state, far, near)
    # Columns per batch (0 = all of them in one vmap): a batch iterates until
    # its slowest column stops; see CanopyConfig.solve_group.
    def _solve_all(args):
        if cc.compact_batch_size:
            return solve_canopy_closure_diag(*args, cc, batched=True)
        if cc.solve_group == 0:
            return jax.vmap(_solve_one_col)(*args)
        return jax.lax.map(lambda a: _solve_one_col(*a), args,
                           batch_size=cc.solve_group)
    Ts_last = answer_last = None
    # CLM5 (hybrid_PHS) iterates the stress with the leaf, from none: the stomata without
    # stress are those of the last pass over its stress, and what they would lose is the
    # demand on roots and stem.  Here one such step per pass over the ground temperature.
    stress = (None, None) if leaf_stress_fn is None else (jnp.ones(ncol, Ta.dtype),) * 2
    for _picard_iter in range(n_picard):
        bundles_k = _build_bundle(Ts_bc_k, stress)
        _fallback = seeds[_picard_iter % len(seeds)]
        _seed_k = jnp.where(jnp.all(jnp.isfinite(x_conv), axis=-1, keepdims=True),
                            jnp.nan_to_num(x_conv), _fallback)
        # One batch over every column by default (solve_group 0; user choice
        # 2026-11-09, replacing the 64-column groups chosen 2026-11-03).  Once
        # the LM step stopped forming explicit Q (PR 2398) the solve is
        # launch-bound, so one wide batch beats many narrow ones: AMIP production deck, 4 A100, fp64, 1 day,
        # 0.242 s/step with groups of 64 vs 0.138 s/step with one batch.
        # Pure performance: same per-column solve, answers differ by rounding.
        # Cost: the batch iterates until the rank's slowest column stops, so a
        # column stuck at the iteration cap holds every column to the cap.
        _out = _solve_all((_seed_k, bundles_k))
        (x_final, n_iters, converged, resid_sq, resid_rel, lam_f, hit_cap) = _out
        x_conv = jnp.where(converged[:, None], x_final, x_conv)
        # A rejected iterate may be non-finite: evaluate the fluxes of a failed
        # column at the (finite) cold state instead, so no NaN enters a
        # reverse-mode tangent.  Those fluxes are the column's FALLBACK, not a
        # root: it reports converged=False, and the multilayer land step closes
        # their energy into sensible heat and accepts the column (or reverts it
        # if non-finite or beyond the fallback guards).
        if cc.fallback_from_last_iterate:
            # CLM5 2.5.3.2: an unconverged column keeps its last iterate when
            # that is an admissible canopy state; otherwise the cold state.
            _fb_state = jnp.where(
                canopy_state_admissible(x_final)[:, None], x_final, cold_state)
        else:
            _fb_state = cold_state
        x_final = jnp.where(converged[:, None], x_final, _fb_state)
        fluxes_per_col = jax.vmap(_fwd_one_col)(x_final, bundles_k)

        if leaf_stress_fn is not None and _picard_iter < n_picard - 1:
            stress = _next_stress(fluxes_per_col, stress, sw_rt.fSun, LAI, leaf_share, lam,
                                  leaf_stress_fn)

        # Bound the tentative Picard iterate, not the exported energy budget.
        G_k = jnp.clip(fluxes_per_col["G"], -500.0, 700.0)  # coeff-ok: Picard iteration bound [W m-2]
        Ts_thermal = soil_thermal_fn(G_k, dt)
        Ts_next = (1.0 - omega) * Ts_bc_k + omega * Ts_thermal
        if thin_ground:
            # A few centimetres of fresh snow warm by 0.3-0.5 K per W/m2 in an hour (soil: below
            # 0.1) and the flux falls by up to 100 W/m2 per kelvin.  Where the product passes
            # 2 / omega - 1 = 12.3 the fixed step overshoots by more than the error it corrects and
            # the guesses run apart.  From the second guess on the secant step, wherever it is
            # the shorter one, on the ground's answer to the flux as it is (a bounded one hides
            # the slope).  The derivative of the step's length is left out: it is multiplied by
            # the gap, which goes to 0 as the guesses settle.
            answer = soil_thermal_fn(fluxes_per_col["G"], dt)
            if _picard_iter > 0:
                moved = Ts_bc_k - Ts_last
                slope = (answer - answer_last) / jnp.where(moved == 0.0, 1.0, moved)
                secant = Ts_bc_k + (answer - Ts_bc_k) * jax.lax.stop_gradient(
                    1.0 / (1.0 - jnp.minimum(slope, 0.0)))
                Ts_next = jnp.where(
                    jnp.abs(secant - Ts_bc_k) < jnp.abs(Ts_next - Ts_bc_k), secant, Ts_next)
            Ts_last, answer_last = Ts_bc_k, answer
        Ts_bc_k = Ts_next

    # ---- Converged state ----
    # State vector order: [Tf_Sun, Tf_Sh, Ci_Sun, Ci_Sh, Tc, q_c].
    Tf_Sun = x_final[:, 0]
    Tf_Sh  = x_final[:, 1]
    Tc_cvg = x_final[:, 4]   # canopy air-space temperature (aerodynamic node)
    Ts_cvg = Ts_bc_k

    fSun    = sw_rt.fSun
    LE_Sun  = fluxes_per_col["LE_Sun"]
    LE_Sh   = fluxes_per_col["LE_Sh"]
    # Wet-leaf evaporation (interception loss) — the store-sourced share of the
    # canopy latent flux; the caller routes it to the canopy-water store.
    LE_wet_canopy_d = fluxes_per_col["LE_wet_Sun"] + fluxes_per_col["LE_wet_Sh"]
    LE_Soil = fluxes_per_col["LE_Soil"]
    H_Sun   = fluxes_per_col["H_Sun"]
    H_Sh    = fluxes_per_col["H_Sh"]
    H_Soil  = fluxes_per_col["H_Soil"]
    An_Sun  = fluxes_per_col["An_Sun"]        # NET (drives SIF + leaf coupling)
    An_Sh   = fluxes_per_col["An_Sh"]
    Agross_Sun = fluxes_per_col["Agross_Sun"]  # GROSS (carbon-model GPP)
    Agross_Sh  = fluxes_per_col["Agross_Sh"]
    G       = fluxes_per_col["G"]
    gs_Sun  = fluxes_per_col["gs_Sun"]
    gs_Sh   = fluxes_per_col["gs_Sh"]
    ustar   = fluxes_per_col["ustar"]
    Rn_Sun_d  = fluxes_per_col["Rn_Sun"]
    Rn_Sh_d   = fluxes_per_col["Rn_Sh"]
    Rn_Soil_d = fluxes_per_col["Rn_Soil"]

    # Canopy-air condensation (dew limit): its vapour never reaches the
    # atmosphere and its latent heat warms the canopy air, so the top-of-canopy
    # fluxes are the surface sums shifted by L_c*C in opposite directions.  L_c
    # is the snow-weighted ground charge, the phase the land step stores it in
    # (``SurfaceFluxOutput.condensation``).
    condensation = fluxes_per_col["condensation"]
    L_cond = _bcast(lam if ground_latent_heat is None else ground_latent_heat)
    LE_tot = LE_Sun + LE_Sh + LE_Soil - L_cond * condensation
    # Positive UPWARD: leaf/soil heat warms air; land loses H_tot in Rn-H-LE.
    H_tot  = H_Sun  + H_Sh  + H_Soil + L_cond * condensation
    # GPP is GROSS carbon uptake (BEFORE leaf dark respiration).  The carbon
    # model (carbon_cycle.step_carbon) re-charges foliar MAINTENANCE
    # respiration r_maint_fol*C_fol separately, so exporting NET An here would
    # double-count leaf respiration (once as Rd folded into An, once as
    # r_maint_fol) and bias carbon-use efficiency (NPP/GPP) low.  This matches
    # the SimpleSEB path (carbon/stomata.py: gpp = max(A_gross, 0)*_MC).  NET
    # An_Sun/An_Sh still drive stomatal coupling, the leaf energy/CO2 flux, and
    # SIF (below); only the carbon-facing GPP is gross.
    GPP    = (Agross_Sun + Agross_Sh) * _G_C_PER_UMOL_CO2    # gC m-2 s-1 (GROSS)

    # ---- Optional solar-induced fluorescence (passive TOC diagnostic) ----
    # cc.sif is a static config leaf, so this Python gate does not double-trace.
    # An_Sun/An_Sh and APAR_Sun/APAR_Sh are canopy-integrated per leaf-class
    # (per ground area), so the sunlit+shaded sum is the canopy total.
    # Gamma* MUST use the same temperature the Farquhar An used — the solver
    # takes T_phot = Ta if use_ta_for_photosynthesis else Tf (solver.py) — else
    # the je inversion is inconsistent with the assimilation it inverts.
    # NOTE: the BEPS-SIF je inversion is C3-style (uses Gamma*); for a mixed
    # canopy (fC4 > 0) it is applied to the blended C3/C4 An as a documented
    # BEPS-parity approximation (no separate C4 fluorescence path).
    if cc.sif is not None:
        T_phot_Sun = Ta if cc.use_ta_for_photosynthesis else Tf_Sun
        T_phot_Sh  = Ta if cc.use_ta_for_photosynthesis else Tf_Sh
        sif_out = two_leaf_canopy_sif(
            An_Sun, x_final[:, 2], co2_compensation_point(T_phot_Sun), sw_rt.APAR_Sun,
            An_Sh, x_final[:, 3], co2_compensation_point(T_phot_Sh), sw_rt.APAR_Sh,
            cc.sif)
    else:
        sif_out = None

    # Per-component canopy fluxes (for offline diagnostic drivers).
    LE_canopy_d = LE_Sun + LE_Sh
    H_canopy_d  = H_Sun  + H_Sh
    Rn_canopy_d = Rn_Sun_d + Rn_Sh_d

    # Internal energy-balance closure diagnostic.
    Rn_int_d       = Rn_canopy_d + Rn_Soil_d
    residual_int_d = Rn_int_d - (LE_tot + H_tot + G)

    # ---- Canopy albedo diagnosed from SW absorption ----
    sw_absorbed = sw_rt.ASW_Sun + sw_rt.ASW_Sh + sw_rt.ASW_Soil
    sw_down_safe = jnp.maximum(forcing.sw_down, 1.0)
    alpha_canopy = jnp.clip(1.0 - sw_absorbed / sw_down_safe, 0.0, 1.0)
    alpha_canopy = jnp.where(
        forcing.sw_down < 1.0,
        jnp.broadcast_to(jnp.asarray(land_config.albedo_land), T_soil_top.shape),
        alpha_canopy)

    # ---- Surface emissivity + radiometric temperature (atmosphere-equivalent) ----
    # The conservative ``canopy_longwave_rt`` exports the column LW emissivity
    # ``eps_col = 1 - R_col`` (R_col = column LW reflectance) and the emission-only
    # upward flux ``LW_emit``, chosen so the atmosphere's property-coupling LW
    # boundary ``eps_col*sigma*T_surface^4 + (1-eps_col)*La`` reproduces the
    # canopy's conservative ``LW_out`` EXACTLY (verified to ~1e-13 W/m2 across
    # LAI/emissivities).  These are the physically-correct surface radiative
    # properties: the coupler tile-blends ``eps_eff`` (the column emissivity) and
    # ``T_surface`` and threads them into RRTMGP as the dynamic surface emissivity
    # + skin temperature, so the land->atmosphere LW boundary carries no static-
    # emissivity mismatch.  The raw upward flux is still ``lw_up = LW_out`` with
    # ``lw_net = La - LW_out``.
    LW_out_col = fluxes_per_col["LW_out"]
    eps_eff    = fluxes_per_col["eps_col"]
    LW_emit    = fluxes_per_col["LW_emit"]
    T_surface = (LW_emit / jnp.maximum(eps_eff * constants.sigma_sb, 1e-12)) ** 0.25

    # SW_net and the (conservative) external LW_net = La − LW_out.
    # Below 1 W/m2 the exported albedo is albedo_land (no ratio of vanishing
    # fluxes), so sw_net is the absorption itself there (#2650).
    # One type of several may take a little more than falls on its area (the column's
    # total is what counts), so CLM5's light is not passed through the clipped ratio.
    sw_net = sw_absorbed if _clm5_light else jnp.where(
        forcing.sw_down < 1.0, sw_absorbed, (1.0 - alpha_canopy) * forcing.sw_down)
    lw_net = forcing.lw_down - LW_out_col
    lw_up_out = LW_out_col   # true top-of-canopy upward LW (emission + reflection)

    # External (boundary-condition) radiation balance — what a downstream
    # observer sees from forcing + canopy-mean emission T.
    Rn_ext_d       = sw_net + lw_net
    residual_ext_d = Rn_ext_d - (LE_tot + H_tot + G)

    # Semi-implicit ground flux (CanopyConfig.implicit_ground_flux; CLM5 eqs.
    # 2.5.123-2.5.124 into 2.6.15).  G above was evaluated at the last Picard
    # pass's ground temperature ``bundles_k.Ts_bc``; the soil solve linearises
    # about it. Export the same G used by the canopy's Rn-H-LE budget: clipping
    # it discards heat even for converged columns and erases their soil AD.
    if cc.implicit_ground_flux:
        lam_g = jax.vmap(
            lambda x_, b_, c_: ground_heat_conductance(x_, b_, cc, c_))(
                x_final, bundles_k, converged)
        surface_conductance = jnp.maximum(lam_g, 0.0)
        surface_conductance_T_ref = bundles_k.Ts_bc
    else:
        surface_conductance = None
        surface_conductance_T_ref = None

    # ---- Wind stress from MOST ustar ----
    # Sign: stress ON THE AIR (opposes the wind), the convention of the ocean
    # bulk and SimpleSEB stresses this vector is tile-blended with (#2031).
    tau_mag = rhoa * ustar**2
    tau_x = -tau_mag * wind_dir_x
    tau_y = -tau_mag * wind_dir_y

    # ---- Surface specific humidity (proxy; refined post-step by the caller) ----
    # The canopy solver tracks q_c (canopy-air humidity) as part of its
    # Newton state; here we report q_c as the surface humidity so the
    # coupler sees a consistent value when it queries the pre-Richards
    # surface state.  Post-Richards, the caller recomputes q_surface
    # from T_surface_new and the updated soil moisture.
    q_c_final = x_final[:, 5]

    # Vegetation cover fraction (for root-zone transpiration partition).
    f_veg = jnp.clip(w_frac_rz, 0.0, 1.0)

    return SurfaceFluxOutput(
        shflx=H_tot, lhflx=LE_tot,
        tau_x=tau_x, tau_y=tau_y,
        exchange=(tau_mag / wind_speed, rhoa / fluxes_per_col["rah_above"]),
        sw_net=sw_net, lw_net=lw_net, lw_up=lw_up_out,
        G_soil=G,
        T_surface=T_surface,
        q_surface=q_c_final,
        albedo=alpha_canopy,
        emissivity=jnp.broadcast_to(eps_eff, T_soil_top.shape),
        z0=z0m,
        gpp=GPP,
        sif=sif_out,
        # Warm-start cache for the NEXT call: the last CONVERGED solve per
        # column (NaN where this column has never converged, which the seed
        # consumer reads as "cold start").  A numerical cache only — see the
        # ``canopy_seed`` note above.
        canopy_x=x_conv,
        canopy_resid_sq=resid_sq,
        canopy_resid_rel=resid_rel,
        canopy_hit_cap=hit_cap,
        Tf_Sun=Tf_Sun,
        Tf_Sh=Tf_Sh,
        T_canopy_air=Tc_cvg,
        T_2m=screen_level_temperature(Ta, Tc_cvg, z_ref - displa,
                                      fluxes_per_col["obu"], z0m),
        gs_Sun=gs_Sun,
        gs_Sh=gs_Sh,
        n_iters=n_iters,
        # Whether the Newton closure actually reached a root on this column.
        # False means the fluxes above are the cold-state fallback, not a
        # solution — the caller must close their energy before spending them
        # (multilayer land does).  Carried from the LAST Picard pass.
        converged=converged,
        f_veg=f_veg,
        fSun=fSun,
        Ts_solve=Ts_cvg,
        LE_canopy=LE_canopy_d,
        LE_wet_canopy=LE_wet_canopy_d,
        sw_ground=sw_rt.ASW_Soil,
        LE_soil=LE_Soil,
        LE_snow=fluxes_per_col.get("LE_snow"),
        E_bare_slope=fluxes_per_col["E_bare_slope"],
        H_canopy=H_canopy_d,
        H_soil=H_Soil,
        Rn_canopy=Rn_canopy_d,
        Rn_soil=Rn_Soil_d,
        Rn_int=Rn_int_d,
        residual_int=residual_int_d,
        Rn_ext=Rn_ext_d,
        residual_ext=residual_ext_d,
        stomatal_ratio=jnp.ones_like(T_soil_top),
        tau_mag=tau_mag,
        L_soil=L_cond,
        condensation=condensation,
        surface_conductance=surface_conductance,
        surface_conductance_T_ref=surface_conductance_T_ref,
    )
