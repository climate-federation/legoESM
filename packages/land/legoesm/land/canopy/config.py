"""Configuration for the canopy energy balance + photosynthesis biophysics.

Implements the DifferBESS-style two-leaf canopy model as a legoESM land
surface scheme.  ``CanopyConfig`` holds the solver-level scalars
(max_iters, LE_module, stomatal_model, ...) and is re-exported from
``legoesm.land.surface_scheme`` as ``TwoLeafCanopyConfig`` — both names
refer to the same NamedTuple type.

PFT Vcmax25 values from Jiang & Ryu (2016) Table A1.
Aerodynamic parameters from Ryu et al. (2011) / DifferBESS defaults.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import jax

from legoesm.core.smooth import validate_smoothing_width
from legoesm.land.canopy.plant_hydraulics import PlantHydraulicsConfig
from legoesm.land.canopy.sif import SIFConfig
from legoesm.land.surface_params import N_PFT_CLM5


# ---------------------------------------------------------------------------
# PFT Vcmax25 lookup table [μmol m-2 s-1], columns [tropical, temperate, boreal]
# (a.k.a. warm / temperate / cold).
#
# Authoritative CLM 4.5 Tech Note Table 8.1 entries blended with Jiang & Ryu
# (2016) BESS v1 Table A1 where CLM has no direct PFT mapping (Mixed Forest,
# savanna, warm-climate shrubs).  Mirrors the DifferBESS fallback table
# (util/io.py ``_VCMAX25_C3_TABLE`` / ``_VCMAX25_C4_TABLE``).  IGBP->PFT-name
# mapping: CSH+OSH -> SHR; WSA+SAV -> SAV; CRO+CNM -> CRO.  C4 grass uses the
# CLM4.5 C4-grass value (51.6); C4 crop uses Jiang & Ryu (37.0) because the
# CLM4.5 Corn value (100.7) is too aggressive for the Collatz C4 pathway here.
# ---------------------------------------------------------------------------
PFT_VCMAX25_C3: dict[str, list[float]] = {
    "ENF":    [ 62.5,  62.5,  62.6],  # [CLM45] NET Temperate/Boreal
    "EBF":    [ 55.0,  61.5,  61.5],  # [CLM45] BET Tropical/Temperate
    "DNF":    [ 39.1,  39.1,  39.1],  # [CLM45] NDT Boreal (only DNF entry)
    "DBF":    [ 41.0,  57.7,  57.7],  # [CLM45] BDT Tropical/Temperate/Boreal
    "MF":     [ 54.0,  62.0,  63.0],  # [JR] Mixed forest (no CLM MF PFT)
    "SHR":    [ 54.0,  54.0,  54.0],  # [CLM45] BDS / [JR] shrub (OSH+CSH)
    "SAV":    [ 90.0, 120.0, 120.0],  # [JR] savanna (WSA+SAV; no CLM PFT)
    "GRA":    [ 78.2,  78.2,  78.2],  # [CLM45] C3 grass
    "CRO":    [100.7, 100.7, 100.7],  # [CLM45] Crop (C3 unmanaged; CRO+CNM)
    "WET":    [ 78.2,  78.2,  78.2],  # no DifferBESS entry — use C3 grass
}

PFT_VCMAX25_C4: dict[str, list[float]] = {
    "GRA":    [51.6, 51.6, 51.6],  # [CLM45] C4 grass
    "SAV":    [51.6, 51.6, 51.6],  # [CLM45] C4 grass (WSA+SAV)
    "CRO":    [37.0, 37.0, 37.0],  # [JR] C4 crop (CLM4.5 Corn 100.7 too high)
}

# Climate-column indices for the PFT Vcmax25 tables above.
_CLIM_TROPICAL, _CLIM_TEMPERATE, _CLIM_BOREAL = 0, 1, 2
_CLIMATE_INDEX = {
    "tropical": _CLIM_TROPICAL,
    "temperate": _CLIM_TEMPERATE,
    "boreal": _CLIM_BOREAL,
}

# No-PFT fallback Vcmax25 [μmol m-2 s-1] (used when no PFT is assigned):
#   C3 -> DBF-temperate; C4 -> mean of the C4-grass and C4-crop temperate
# values.  Derived from the tables so they stay in sync (not magic literals).
VCMAX25_C3_DEFAULT: float = PFT_VCMAX25_C3["DBF"][_CLIM_TEMPERATE]            # 57.7
VCMAX25_C4_DEFAULT: float = 0.5 * (PFT_VCMAX25_C4["GRA"][_CLIM_TEMPERATE]
                                   + PFT_VCMAX25_C4["CRO"][_CLIM_TEMPERATE])  # 44.3


def lookup_vcmax25(pft: str, climate: str = "temperate", c4: bool = False) -> float:
    """Leaf Vcmax25 [μmol m-2 s-1] for a (PFT, climate), with a no-PFT default.

    Parameters
    ----------
    pft     : PFT name key (ENF/EBF/DNF/DBF/MF/SHR/SAV/GRA/CRO/WET).  Unknown
              PFTs return the no-PFT default (DBF-temperate for C3; mean C4
              grass/crop for C4).
    climate : "tropical" | "temperate" | "boreal".  Unknown -> ValueError.
    c4      : select the C4 table instead of C3.
    """
    if climate not in _CLIMATE_INDEX:
        raise ValueError(
            f"unknown climate {climate!r}; expected one of {sorted(_CLIMATE_INDEX)}")
    idx = _CLIMATE_INDEX[climate]
    table = PFT_VCMAX25_C4 if c4 else PFT_VCMAX25_C3
    default = VCMAX25_C4_DEFAULT if c4 else VCMAX25_C3_DEFAULT
    entry = table.get(pft)
    return float(entry[idx]) if entry is not None else float(default)

# ---------------------------------------------------------------------------
# PFT aerodynamic parameters (DifferBESS / Ryu et al. 2011)
# rz0m = z0m / hc ratio
# rd   = displacement height / hc ratio
# ---------------------------------------------------------------------------
PFT_AERO_PARAMS: dict[str, dict[str, float]] = {
    "ENF": {"rz0m": 0.055, "rd": 0.67},
    "EBF": {"rz0m": 0.075, "rd": 0.67},
    "DNF": {"rz0m": 0.055, "rd": 0.67},
    "DBF": {"rz0m": 0.055, "rd": 0.67},
    "MF":  {"rz0m": 0.055, "rd": 0.67},
    "SHR": {"rz0m": 0.12,  "rd": 0.68},
    "SAV": {"rz0m": 0.12,  "rd": 0.68},
    "GRA": {"rz0m": 0.12,  "rd": 0.68},
    "CRO": {"rz0m": 0.12,  "rd": 0.68},
    "WET": {"rz0m": 0.12,  "rd": 0.68},
}

# Characteristic leaf width per PFT [m] (Schuepp 1993 midrange; DifferBESS
# aa6e8b9).  Drives the leaf boundary-layer resistance rb = 1/(cv*sqrt(uav/
# d_leaf)).  Small needles vs broad leaves; default 0.025 when unspecified.
PFT_LEAF_WIDTH: dict[str, float] = {
    "ENF": 0.01,
    "EBF": 0.04,
    "DNF": 0.01,
    "DBF": 0.025,
    "MF":  0.025,
    "SHR": 0.02,   # OSH + CSH
    "SAV": 0.025,  # WSA + SAV
    "GRA": 0.02,
    "CRO": 0.025,
    "WET": 0.02,
}

# CLM5's leaf boundary layer, the same for all plant types (clm5_params.c171117: cv, dleaf):
# transfer coefficient [m s-0.5] and leaf width [m].  Exchange 1.7 times weaker than with
# ``CanopyConfig.cv`` = 0.0135 and 0.025 m.
CLM5_LEAF_CV, CLM5_LEAF_WIDTH = 0.01, 0.04

# --- Leaf optics per PFT for the two-stream shortwave (CLM5 Tech Note Table 2.3.1) ---
# (rho_vis, tau_vis, rho_nir, tau_nir, chi_L): leaf reflectance / transmittance per
# band and the Ross-Goudriaan leaf-angle index, exactly as DifferBESS
# ``util/constants.py`` DEFAULT_LEAF_OPTICS (table version clm5_table_2.3.1_2026-10-03),
# keyed by this model's PFT names.  SHR = CLM broadleaf deciduous shrub (BDS, the
# upstream CSH/OSH row); SAV is a tree + C3-grass mixture (see
# PFT_LEAF_OPTICS_MIXTURE); WET has no upstream row and takes the C3-grass optics
# (wetland canopies are graminoid-dominated; voted 2026-11-17).
PFT_LEAF_OPTICS: dict[str, tuple[float, float, float, float, float]] = {
    "ENF": (0.07, 0.05, 0.35, 0.10, 0.01),    # CLM NET
    "DNF": (0.07, 0.05, 0.35, 0.10, 0.01),    # CLM NDT
    "EBF": (0.10, 0.05, 0.45, 0.25, 0.10),    # CLM BET
    "DBF": (0.10, 0.05, 0.45, 0.25, 0.25),    # CLM BDT temperate
    "MF":  (0.085, 0.05, 0.40, 0.175, 0.13),  # mean(NET, BDT temperate)
    "SHR": (0.10, 0.05, 0.45, 0.25, 0.25),    # CLM BDS
    "GRA": (0.11, 0.05, 0.35, 0.34, -0.30),   # CLM C3 grass
    "CRO": (0.11, 0.05, 0.35, 0.34, -0.30),   # CLM C3 crop
    "WET": (0.11, 0.05, 0.35, 0.34, -0.30),   # C3-grass optics (no CLM wetland row)
}
# Tree/grass mixtures by leaf-area share (DifferBESS MIXED_COVER_TREE_FRACTION):
# our SAV merges IGBP woody savanna and savanna; it takes the woody-savanna share
# 0.45 (IGBP 30-60 % tree-cover midpoint) of the BDT tree row, the rest C3 grass.
PFT_LEAF_OPTICS_MIXTURE: dict[str, tuple[str, str, float]] = {
    "SAV": ("DBF", "GRA", 0.45),
}

# Default canopy heights per PFT [m]  (used when gridded hc not provided)
PFT_CANOPY_HEIGHT: dict[str, float] = {
    "ENF": 15.0,
    "EBF": 20.0,
    "DNF": 12.0,
    "DBF": 15.0,
    "MF":  12.0,
    "SHR": 1.5,
    "SAV": 3.0,
    "GRA": 0.5,
    "CRO": 0.8,
    "WET": 0.8,
}


# ---------------------------------------------------------------------------
# CanopyConfig — scalar physics settings (static Python values, not traced)
# ---------------------------------------------------------------------------
# Valid values for the static leaf-gas-exchange dispatch field.  Kept next to
# the config so the fail-early validator and the config default cannot drift.
_VCMAX25_SCALE_MAX = 5.0   # sanity bound on a factor on leaf capacity
_VALID_STOMATAL_MODELS = ("ball_berry", "medlyn", "ball_berry_clm", "medlyn_clm")
# CLM's forms: CO2 and humidity at the leaf surface, behind the leaf boundary layer
LEAF_SURFACE_STOMATA = ("ball_berry_clm", "medlyn_clm")
VALID_PLANT_CONSTANTS = ("calibrated", "clm5")
VALID_SW_SCHEMES = ("ryu", "two_stream", "clm5")
VALID_LE_MODULES = ("BT", "PM")

# Valid values for the CLM-ML canopy-airspace turbulence dispatch field
# (``CLMMLCanopyConfig.turbulence_scheme``).  Public so the interface that
# applies the scheme and the config validator share one source of truth.
VALID_CLM_ML_TURBULENCE_SCHEMES = ("rsl_bonan", "most")

# CLM-ML soil evaporative resistance (``CLMMLCanopyConfig.soil_resistance_scheme``):
# "sl14" = Swenson & Lawrence (2014) dry surface layer from the top soil layer's
# water (CLM5 default); "fixed" = the constant ``soilresis_default_s_m``.
VALID_CLM_ML_SOIL_RESISTANCE_SCHEMES = ("sl14", "fixed")

# CLM-ML leaf stomatal-conductance model (``CLMMLCanopyConfig.stomatal_model``)
# → backend ``gs_type`` integer.  "wue" (default) is the backend default; only
# "medlyn" wires the traced per-site ``vcmaxpft_jax`` injection path (used for
# gradient-based Vcmax25 training).  Public so the interface applier and the
# validator share one source of truth.
CLM_ML_STOMATAL_GS_TYPE = {"medlyn": 0, "ball_berry": 1, "wue": 2}
VALID_CLM_ML_STOMATAL_MODELS = tuple(CLM_ML_STOMATAL_GS_TYPE)


# Largest accepted smooth-RH-cap width: at 0.1, RH_c at saturation is 7% low.
RH_CAP_WIDTH_MAX = 0.1
# Same guard for the stable-stability cap width (zeta <= 0.5).
ZETA_CAP_WIDTH_MAX = 0.1


def validate_vcmax25_scale(scale) -> None:
    """``None``, or a tuple (the config must stay hashable) of one factor in (0, 5] per CLM5 plant type."""
    if scale is None:
        return
    if (not isinstance(scale, tuple) or len(scale) != N_PFT_CLM5
            or any(isinstance(x, bool) or not isinstance(x, Real) or not 0.0 < x <= _VCMAX25_SCALE_MAX
                   for x in scale)):
        raise ValueError(f"vcmax25_scale_per_pft must be a tuple of {N_PFT_CLM5} numbers in (0, {_VCMAX25_SCALE_MAX:g}] "
                         f"(CLM5 plant-type order), got {scale!r}")


class CanopyConfig(NamedTuple):
    """Physics settings for the canopy energy balance solver."""

    # Damped least-squares solver (see solver.py).  The safeguarded step breaks
    # the period-2 oscillation that starved plain Newton on hot/bright/calm
    # columns, but it is SLOWER on the stiffest low-leaf-area columns: a bare
    # LAI=0.02 column takes 50 iterations to reach the residual tolerance (plain
    # Newton took 39).  Budget 60 so those columns converge with margin rather
    # than landing exactly on the cap; the extra rounds touch only the ~0.35% of
    # columns that need them.
    max_iters: int = 60
    tol: float = 1e-2
    # Only the DifferBESS FULLY_COUPLED scheme is implemented (leaves and
    # soil share the canopy air space Tc, q_c via clumping-weighted
    # below-canopy resistance).  The VEG_ONLY / LEAVES_ATMO variants were
    # removed to keep the Newton residual minimal — re-introduce them via
    # a new static config string if a multi-scheme comparison is needed.
    LE_module: str = "BT"                   # "BT" (Bulk Transfer, default) | "PM" (Penman-Monteith)
    # Stomatal conductance model used inside the leaf energy balance
    # closure.  "ball_berry" interprets ``m``/``b0`` as Ball-Berry slope
    # and intercept; "medlyn" interprets ``m`` as the Medlyn g1 slope
    # [kPa^0.5] and ``b0`` as g0 [mol/m2/s]; "ball_berry_clm" is Ball-Berry
    # with CO2 and humidity at the leaf SURFACE, behind the leaf boundary
    # layer, as CLM solves it ("ball_berry" takes both from the canopy air);
    # "medlyn_clm" is Medlyn that way, as CLM5 (dry soil lowers the leaf
    # capacity, not the slope).
    # Captured as a static Python string via functools.partial — never traced.
    stomatal_model: str = "ball_berry"      # one of _VALID_STOMATAL_MODELS
    use_ta_for_photosynthesis: bool = False  # use Ta (True) or Tf (False) for photosynthesis
    # Energy-balance latent-heat cap that keeps the leaf-temperature Newton
    # solve from diverging (NaN leaf T -> NaN fluxes) under hot/dry/high-VPD
    # forcing.  "soft" (default) is a smooth softplus bound that still admits
    # dew and a modest LE>Rn excess; "off" reproduces the pre-cap behaviour;
    # "hard" is the legacy clip(LE, 0, max(Rn,0)).  Resolved at trace time
    # (static, like LE_module/stomatal_model).  See energy_balance.apply_le_cap.
    le_cap_mode: str = "soft"               # "soft" (default) | "hard" | "off"
    # Prognostic LAI feedback (Phase 6 / Stage 2b).  When True and the
    # carbon cycle is active with ``scheme="differland"``, the canopy's
    # LAI is recomputed each step from ``C_fol / LCMA``, bypassing any
    # prescribed ``CanopyLandParams.LAI``.  **Defaults to False** until
    # the reverse-mode ``jax.grad`` NaN through the ``C_fol → LAI →
    # canopy Newton`` feedback loop is resolved (see ``monin_obukhov_
    # stability`` custom-VJP follow-up).  Forward pass and non-feedback
    # gradient paths are unaffected by this default — enable explicitly
    # for coupled carbon ↔ canopy runs that do not require ``jax.grad``
    # through the feedback loop.
    use_prognostic_lai: bool = False

    # NOTE: The former ``G_alpha`` tunable (G = G_alpha · Rn_soil) has been
    # removed.  Ground heat flux is now diagnosed as the surface energy
    # budget residual ``G = Rn_soil - LE_soil - H_soil`` using
    # T_soil[:, 0] as the prescribed skin temperature, then fed as the
    # top BC to ``solve_soil_thermal`` — same pattern as multilayer_land.

    # Emissivities
    epsf: float = 0.97   # leaf emissivity
    epss: float = 0.96   # soil emissivity

    # Leaf boundary-layer forced-convection transfer coefficient
    # [m^-0.5 s^0.5] in rb = 1 / (cv * sqrt(uav / d_leaf)).  CLM5-aligned
    # default (Campbell & Norman 1998; Bonan 2019) replacing the older BESS
    # value 0.01 — see DifferBESS aa6e8b9.  Paired with kB^-1 = 0 in MOST.
    cv: float = 0.0135

    # Optional solar-induced fluorescence (SIF) diagnostic.  ``None`` (default)
    # disables it; a ``SIFConfig`` enables the passive top-of-canopy SIF output
    # (sunlit+shaded sum) on ``SurfaceFluxOutput.sif``.  Static config leaf —
    # never traced, so the Python ``is not None`` gate does not double-trace.
    sif: SIFConfig | None = None
    # Whether the soil-moisture stress factor down-regulates the Ball-Berry
    # INTERCEPT b0 (cuticular / residual minimum conductance) as well as the slope
    # m.  True = legacy (both stressed).  False keeps b0 unstressed: the leaf
    # cuticle keeps leaking under drought, so a baseline dry-season transpiration
    # persists (raises LE at drought-adapted / phreatophytic sites), while adding
    # negligible CO2 uptake — light/LAI-limited GPP is essentially unchanged
    # (identically unchanged only at full Vcmax stress, where An -> 0 regardless
    # of gs; at partial drought a slightly higher gs raises Ci and can nudge An
    # up marginally).  Also floors gs at b0>0, avoiding the gs->0 Newton
    # degeneracy.  Static Python bool.  Appended (not inserted mid-tuple) so a
    # positional / tuple reconstruction of a pre-field CanopyConfig stays aligned
    # and defaults this to the legacy True.  "medlyn_clm" does not read it: in
    # daylight CLM5 never lowers the intercept with drought.
    stress_b0: bool = True
    # Width [-] of the smooth cap on canopy-air relative humidity used by the
    # stomatal model, RH_c = r - w*softplus((r-1)/w) with r = e/e_sat(Tc),
    # instead of the hard clip(r, 0, 1).  The hard cap's kink stalled the canopy
    # Newton solve wherever the canopy air saturates (warm wet ground under a
    # canopy): 857 captured stalled production columns converged 105 -> 697.
    # Intended physics change, not bit-identical: RH_c is lowered by w*ln2 at
    # saturation and by <5e-4 below r = 0.97, so Ball-Berry (gs - b0) is at most
    # 0.7% lower.  The 857-column replay still leaves 160 stalled (night: An
    # floored at 0, Ci at its 0.9*Ca clamp) -- a separate kink.  Must be > 0.
    # Static under jit (excluded from __param_spec__ tuning).  Appended at the
    # end of the tuple (positional ABI).
    rh_cap_smoothing_width: float = 0.01
    # Smoothing width [-] of the stable Monin-Obukhov cap zeta <= 0.5 (CLM5
    # clips hard).  The hard clip is a derivative kink in zeta, ustar, rah and
    # Rb that stalls the canopy Newton solve in stable low-wind air; 857
    # captured slow production columns converged 697 -> 746 at 0.05.  zeta at
    # the cap reads 0.5 - w*ln2.  Must be > 0.  Static under jit (excluded
    # from __param_spec__ tuning).  Appended at the end of the tuple.
    zeta_cap_smoothing_width: float = 0.05
    # Fixed-point iterations of the above-canopy Monin-Obukhov solve (CLM5
    # FrictionVelocity form, Zeng 1998 bulk-Ri start).  The loop always
    # converges (no oscillation measured), but 5 iterations left unstable
    # columns short: on 5760 captured production columns aerodynamic
    # resistance was off by up to 11% (p99 2.3%), sensible heat by up to
    # 13.5 W/m2; at 10 the worst error is 0.25%.  Default 5 -> 10 (user
    # 2026-09-30).  Appended at the end of the tuple.
    most_n_iters: int = 10
    # Columns per batch of the canopy Newton solve; 0 = every column of the
    # call (one batch per GPU in the model).  A batch iterates until its
    # slowest column stops, so small batches stop early but launch more
    # kernels; with the step launch-bound, one batch is fastest (AMIP 4 A100:
    # 64 -> 0.242 s/step, 1024 -> 0.148, one batch -> 0.138).  A positive value
    # bounds the solve's memory.  Answers equal to rounding for every value.
    # 64 -> 0 (user 2026-11-07).  Appended at the end of the tuple.
    solve_group: int = 0
    # Canopy shortwave partition: "ryu" = Ryu et al. (2011) closed forms (the
    # default, ``canopy_shortwave_rt``); "two_stream" = the Sellers (1985) analytic
    # two-stream with CLM5 per-PFT leaf optics and leaf-angle geometry, DifferBESS
    # v10 ``two_stream_shared`` (``canopy_shortwave_two_stream``; needs the
    # ``leaf_*`` CanopyLandParams); "clm5" = CLM5's own: the two-stream over the leaf
    # and stem area above the snow and the snowy ground (``clm5_canopy_light``), the
    # same area for the exchange of heat, no clumping, longwave extinction 1 per unit
    # of area (multilayer land only).  Static Python string.  Appended at the end.
    sw_scheme: str = "ryu"
    # Smoothing width [-] of the two-stream clip of the sunlit share of canopy
    # absorption (sunlit / canopy absorbed) to [0, 1] (upstream clips hard).  0 =
    # the reference's hard clip.  Read only by sw_scheme="two_stream".
    two_stream_clip_width: float = 0.01
    # Hand the soil the ground heat flux together with its derivative with
    # respect to the ground temperature, so the final soil solve treats the
    # top boundary semi-implicitly (CLM5 Technical Description, eqs. 2.5.123
    # and 2.5.124 for the derivative, 2.6.15 for the linearised flux in the
    # soil solve).  False = the explicit Neumann flux: a converged midday solve
    # over sparse dry canopy then put 290-390 W/m2 into the 2.9 mm top layer
    # and raised it 17-43 K in one 1800 s step (I. Di Carlo, legoESM-enso
    # 16f7ac09a7).  Default False -> True (user 2026-11-20: fixed value is the
    # default).  Bulk snowpack without the snow thermal node only.  Appended.
    implicit_ground_flux: bool = True
    # A column whose canopy solve stops at the iteration cap takes the fluxes
    # of its LAST iterate (when that iterate is an admissible state), as CLM5
    # does after its forty iterations (Technical Description 2.5.3.2, step 12;
    # the energy error goes to sensible heat, eqs. 2.5.135, 2.5.138-2.5.139,
    # which the multilayer land's fallback closure already does).  False = the
    # cold state (canopy at air temperature), whose sensible heat reached
    # 1,100-1,430 W/m2 over hot dry soil and was then rejected and held
    # (legoESM-enso 9b70a0f84b).  Default True (user 2026-11-20).  Appended.
    # The retained iterate has zero solver cotangent. It failed the root
    # certificate, so its residual Jacobian can give an unstable root
    # adjoint. Explicit dependencies of the fallback fluxes still propagate.
    # Use False to differentiate fluxes evaluated at the cold fallback instead.
    fallback_from_last_iterate: bool = True
    # Scheduling of the canopy solve, same solution: after compact_initial_passes
    # Newton passes over all columns, those still iterating finish in batches of
    # compact_batch_size (1.6x faster land step on a 2-degree grid, one A100).
    # 0 = all columns iterate until the slowest one stops.
    compact_batch_size: int = 0
    compact_initial_passes: int = 0
    # Leaf capacity follows the photoperiod: Vcmax25, and with it every rate
    # derived from it, times (day length / longest day of the year)^2, CLM4.5
    # technical note eq. 8.24.  Needs the caller's latitude.  Appended.
    photoperiod_capacity: bool = False
    # Stems and dead leaves (``CanopyLandParams.SAI_dom``) belong to the canopy
    # as in CLM: they take their share of the light, emit longwave and exchange
    # heat; capacity and transpiration stay those of the leaves.  KNOWN
    # DIFFERENCE vs CLM: roughness and displacement follow the leaves.  Appended.
    stems_in_canopy: bool = False
    # C4 share and leaf capacity are those of all plant types of a cell, each
    # weighted with its leaf area, instead of the dominant type's.  Read where
    # the gridded canopy parameters are built.  Appended.
    plant_mixture: bool = False
    # Relative smoothing width [-] of the limit that holds wet-leaf evaporation
    # to the water stored on the leaves (0 = CLM5's hard min, <= 1).  Read only
    # when a canopy-water or canopy-snow store is on.  Appended.
    wet_supply_smoothing_width: float = 0.05
    # Leaf capacity (Vcmax25 of C3 and C4 leaves) of each plant type times this
    # factor, 17 values in CLM5 order; None = the table's values.  Electron
    # transport and leaf respiration keep their ratios to it.  Read where the
    # gridded canopy parameters are built (not by the tower driver).  Appended.
    vcmax25_scale_per_pft: tuple[float, ...] | None = None
    # Leaf capacity, stomatal slope and intercept of the plant types, and the width of a
    # leaf: "calibrated" = this model's own tables; "clm5" = CLM5's
    # (``boundary_data._internals.plant_lookup_arrays``), for stomatal_model
    # "medlyn_clm" only.  Read where the gridded parameters are built.  Appended.
    plant_constants: str = "calibrated"
    # How many of a cell's plant types, the largest by area, get their own canopy
    # over the cell's one soil and snow (``CanopyLandParams.tiles``), as in CLM.
    # 1 = the dominant type stands for the cell.  Appended.
    n_plant_types: int = 1
    # Latent heats of the canopy and of the ground and snow below it: False = those at
    # the surface's temperature (Kirchhoff, 3 % less at 30 degC than at 0); True = CLM5's
    # constants, their values at freezing, which are the ones the atmosphere counts
    # vapour with.  Multilayer land only.  Appended.
    constant_latent_heat: bool = False
    # A canopy that the solver leaves without a root gets a second attempt, started
    # from the best of this many steps taken as CLM5's leaf iteration takes them
    # (``solver._clm5_steps``; CLM5's own limit is 40).  Same equations and
    # certificate; where it fails too, the first attempt's answer stays.  0 = off.
    # Needs compact_batch_size > 0.  Appended.
    retry_steps: int = 0
    # What holds the leaves back in dry soil: "soil" = the water of the root zone between two
    # limits; "hydraulics" = CLM5's flow of water from the soil layers through roots, stem and
    # leaves (``canopy.plant_hydraulics``), which also shares the uptake between the layers.
    # Multilayer land with plant types of its own (``n_plant_types`` > 1) only.  Appended.
    plant_water_stress: str = "soil"
    plant_hydraulics: PlantHydraulicsConfig = PlantHydraulicsConfig()

    def validate(self) -> "CanopyConfig":
        """Fail-early check of the static string-dispatch fields.

        Called at the non-jitted two-leaf entry (``compute_two_leaf_canopy_
        fluxes``) so a typo'd ``stomatal_model`` aborts at land-component setup
        with a clear message, instead of dying deep inside the JAX leaf kernel
        ``energy_balance.compute_gs_and_ci`` on the first solve/trace (which
        keeps its own raise as a backstop).  Returns ``self`` for chaining.
        """
        if self.stomatal_model not in _VALID_STOMATAL_MODELS:
            raise ValueError(
                f"unknown stomatal_model {self.stomatal_model!r}; the stomatal "
                f"conductance scheme must be one of {_VALID_STOMATAL_MODELS}")
        if self.LE_module not in VALID_LE_MODULES:
            raise ValueError(
                f"unknown LE_module {self.LE_module!r}; the leaf-energy module "
                f"must be one of {VALID_LE_MODULES} ('BT'=bulk transfer, "
                f"'PM'=Penman-Monteith). The internal dispatch is a bare "
                f"'else: # PM', so a typo would silently run PM.")
        if not 0.0 < self.rh_cap_smoothing_width <= RH_CAP_WIDTH_MAX:
            raise ValueError(
                f"rh_cap_smoothing_width must be in (0, {RH_CAP_WIDTH_MAX}] (the smooth "
                "relative-humidity cap divides by it), got "
                f"{self.rh_cap_smoothing_width!r}")
        if not 0.0 < self.zeta_cap_smoothing_width <= ZETA_CAP_WIDTH_MAX:
            raise ValueError(
                f"zeta_cap_smoothing_width must be in (0, {ZETA_CAP_WIDTH_MAX}] "
                "(the smooth stability cap divides by it), got "
                f"{self.zeta_cap_smoothing_width!r}")
        if not (isinstance(self.most_n_iters, int) and self.most_n_iters >= 1):
            raise ValueError("most_n_iters must be a positive int, got "
                             f"{self.most_n_iters!r}")
        for name in ("compact_batch_size", "compact_initial_passes", "retry_steps"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an int >= 0, got {value!r}")
        if self.plant_water_stress not in ("soil", "hydraulics"):
            raise ValueError(f"unknown plant_water_stress {self.plant_water_stress!r}; "
                             "expected 'soil' or 'hydraulics'")
        if self.plant_water_stress == "hydraulics" and not (
                self.n_plant_types > 1 and self.stomatal_model == "medlyn_clm"):
            raise ValueError("plant_water_stress='hydraulics' needs n_plant_types > 1 and "
                             "stomatal_model='medlyn_clm'")
        if self.retry_steps and not self.compact_batch_size:
            raise ValueError("retry_steps needs compact_batch_size > 0")
        if self.compact_batch_size and self.solve_group:
            raise ValueError("compaction requires solve_group=0")
        if not (isinstance(self.solve_group, int) and self.solve_group >= 0):
            raise ValueError("solve_group must be an int >= 0 (0 = one batch), "
                             f"got {self.solve_group!r}")
        if self.sw_scheme not in VALID_SW_SCHEMES:
            raise ValueError(
                f"unknown sw_scheme {self.sw_scheme!r}; the canopy shortwave "
                f"scheme must be one of {VALID_SW_SCHEMES}")
        validate_smoothing_width("two_stream_clip_width", self.two_stream_clip_width)
        if self.two_stream_clip_width > 1.0:
            raise ValueError(
                "two_stream_clip_width must be <= 1 (the smoothing bands at 0 and 1 of "
                f"the sunlit share would overlap), got {self.two_stream_clip_width!r}")
        validate_smoothing_width("wet_supply_smoothing_width",
                                 self.wet_supply_smoothing_width)
        if self.wet_supply_smoothing_width > 1.0:
            raise ValueError(
                "wet_supply_smoothing_width must be <= 1 (a wider band could turn the "
                f"limit negative), got {self.wet_supply_smoothing_width!r}")
        for _f in ("implicit_ground_flux", "fallback_from_last_iterate",
                   "photoperiod_capacity", "stems_in_canopy", "plant_mixture"):
            if not isinstance(getattr(self, _f), bool):
                raise ValueError(f"{_f} must be a bool, got {getattr(self, _f)!r}")
        validate_vcmax25_scale(self.vcmax25_scale_per_pft)
        if self.plant_constants not in VALID_PLANT_CONSTANTS:
            raise ValueError(f"unknown plant_constants {self.plant_constants!r}; must be "
                             f"one of {VALID_PLANT_CONSTANTS}")
        if self.plant_constants == "clm5" and self.stomatal_model != "medlyn_clm":
            raise ValueError("plant_constants='clm5' holds Medlyn slopes: it needs "
                             f"stomatal_model='medlyn_clm', got {self.stomatal_model!r}")
        if self.sw_scheme == "clm5" and self.plant_constants != "clm5":
            raise ValueError("sw_scheme='clm5' spreads the leaf capacities of "
                             "plant_constants='clm5' over sunlit and shaded leaves, got "
                             f"plant_constants={self.plant_constants!r}")
        if not (type(self.n_plant_types) is int
                and 1 <= self.n_plant_types <= N_PFT_CLM5):
            raise ValueError(f"n_plant_types must be an int in 1..{N_PFT_CLM5}, "
                             f"got {self.n_plant_types!r}")
        if self.plant_mixture and (self.n_plant_types > 1 or self.plant_constants != "calibrated"):
            raise ValueError("plant_mixture averages the calibrated constants over a cell's "
                             "types: not with n_plant_types > 1 or plant_constants='clm5'")
        return self


# Machine-readable tunable/fixed classification for every ``: float`` field of
# CanopyConfig (see tests/test_param_specs.py). Values live on the NamedTuple;
# this spec adds only units/bounds/tier/transform/category/reference.
__param_spec__ = {
    "CanopyConfig": {
        "scheme_key": "land.two_leaf_canopy",
        "excluded": {
            "tol": "numerics: Newton-Raphson convergence tolerance",
            "rh_cap_smoothing_width": "numerics: smoothing width of the "
                                      "RH_c <= 1 cap (keeps the canopy "
                                      "Newton residual differentiable)",
            "two_stream_clip_width": "numerics: smoothing width of the "
                                     "two-stream sunlit-fraction clip "
                                     "(RULE 5; 0 = upstream hard clip)",
            "zeta_cap_smoothing_width": "numerics: smoothing width of the "
                                        "stable zeta <= 0.5 cap (keeps the "
                                        "canopy Newton residual differentiable)",
            "wet_supply_smoothing_width": "numerics: smoothing width of the "
                                          "limit of wet-leaf evaporation to "
                                          "the stored water (RULE 5; 0 = "
                                          "CLM5's hard min)",
        },
        "params": {
            "epsf": {
                "units": "1", "bounds": (0.90, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "radiation",
                "reference": "leaf longwave emissivity (Ryu et al. 2011 / CLM5)",
                "shape": None,
            },
            "epss": {
                "units": "1", "bounds": (0.90, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "radiation",
                "reference": "soil longwave emissivity (Ryu et al. 2011 / CLM5)",
                "shape": None,
            },
            "cv": {
                "units": "m^-0.5 s^0.5", "bounds": (0.005, 0.03), "tunable_tier": 2,
                "transform": "sigmoid", "category": "aerodynamics",
                "reference": "leaf boundary-layer forced-convection coefficient "
                             "(Campbell & Norman 1998 / CLM5)",
                "shape": None,
            },
        },
    },
    "CLMMLCanopyConfig": {
        "scheme_key": "land.canopy.clm_ml",
        "excluded": {
            "dtime_ml_target_s": (
                "numerics: the sub-step CLM-ML's canopy air-space budget is "
                "designed for (upstream MLclm_varctl.dtime_ml = 300 s). A "
                "discretisation cadence, not a physical parameter — tuning it "
                "changes the integration error, not the physics."
            ),
            "dew_limit_smoothing_mol": "numerics: smoothing width of the "
                                       "canopy-air dew-limit switch (RULE 5); 0 = hard",
        },
        "params": {
            "o2ref": {
                "units": "mmol/mol",
                "bounds": (180.0, 230.0),
                "tunable_tier": 0,
                "transform": "none",
                "category": "atmospheric",
                "reference": "standard atmosphere O2 = 209 mmol/mol",
                "shape": None,
            },
            "f_vis": {
                "units": "1",
                "bounds": (0.40, 0.55),
                "tunable_tier": 2,
                "transform": "sigmoid",
                "category": "radiation",
                "reference": "Weiss & Norman (1985); observation mean ~0.46",
                "shape": None,
            },
            "f_dir": {
                "units": "1 (or -1 for auto)",
                "bounds": (-1.0, 1.0),
                "tunable_tier": 0,
                "transform": "none",
                "category": "radiation",
                "reference": "Erbs et al. (1982) clearness-index estimate; -1=auto",
                "shape": None,
            },
            "smp_default_mm": {
                "units": "mm",
                "bounds": (-200000.0, -1000.0),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "CLM4.5 standalone; moderate stress -50000 mm",
                "shape": None,
            },
            "hk_default_mm_s": {
                "units": "mm/s",
                "bounds": (1.0e-7, 1.0e-2),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "silty clay loam at moderate dryness",
                "shape": None,
            },
            "sl14_liq_floor_width_kg_m2": {
                "units": "kg/m2",
                "bounds": (0.0, 1.0e-7),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "RULE 5 smoothing width of the SL14 liquid floor (1e-6); 0 = CLM",
                "shape": None,
            },
            "sl14_deficit_floor_width": {
                "units": "m3/m3",
                "bounds": (0.0, 1.0e-4),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "RULE 5 smoothing width of the SL14 dryness-deficit floor (0.001); 0 = CLM",
                "shape": None,
            },
            "sl14_dsl_cap_width_mm": {
                "units": "mm",
                "bounds": (0.0, 20.0),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "RULE 5 smoothing width of the SL14 dry-layer cap (200 mm); 0 = CLM",
                "shape": None,
            },
            "sl14_rs_cap_width_s_m": {
                "units": "s/m",
                "bounds": (0.0, 1.0e5),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "RULE 5 smoothing width of the SL14 resistance cap (1e6 s/m); 0 = CLM",
                "shape": None,
            },
            "soilresis_default_s_m": {
                "units": "s/m",
                "bounds": (50.0, 10000.0),
                "tunable_tier": 0,
                "transform": "none",
                "category": "soil",
                "reference": "Sellers-Lockwood formula; ~2000 s/m at Se=0.15",
                "shape": None,
            },
            "root_biomass_default_g_m2": {
                "units": "g/m²",
                "bounds": (50.0, 1000.0),
                "tunable_tier": 2,
                "transform": "sigmoid",
                "category": "vegetation",
                "reference": "Jackson et al. (1997) Global Ecol. Biogeogr.; 150–500 g/m²",
                "shape": None,
            },
            "albgrd_vis_default": {
                "units": "1",
                "bounds": (0.04, 0.30),
                "tunable_tier": 1,
                "transform": "sigmoid",
                "category": "radiation",
                "reference": "CLM4.5 loam soil lookup; moist ~0.10, dry ~0.17",
                "shape": None,
            },
            "albgrd_nir_default": {
                "units": "1",
                "bounds": (0.08, 0.50),
                "tunable_tier": 1,
                "transform": "sigmoid",
                "category": "radiation",
                "reference": "CLM4.5 loam soil lookup; moist ~0.20, dry ~0.34",
                "shape": None,
            },
            "hbot_frac": {
                "units": "1",
                "bounds": (0.02, 0.30),
                "tunable_tier": 0,
                "transform": "sigmoid",
                "category": "vegetation",
                "reference": "DifferBESS / Bonan et al. (2021) GMD; hbot = 0.1 * htop",
                "shape": None,
            },
            "thk_soil_default_W_m_K": {
                "units": "W/m/K",
                "bounds": (0.1, 3.0),
                "tunable_tier": 0,
                "transform": "sigmoid",
                "category": "soil",
                "reference": "CLM4.5 Table 3.3 moist loam; 0.9–1.5 for wetter soils",
                "shape": None,
            },
            "f_dir_noclearness_fallback": {
                "units": "1",
                "bounds": (0.10, 0.50),
                "tunable_tier": 0,
                "transform": "sigmoid",
                "category": "radiation",
                "reference": "Erbs et al. (1982) overcast-sky limit; low clearness index",
                "shape": None,
            },
        },
    },
}


# Persistence of the litter on the ground [days].  The litter in the soil-evaporation
# resistance follows a running maximum of the leaf area that decays over this time, so a
# deciduous forest keeps it through the leaf-off season (it decomposes over months, not
# with the live canopy).  The resistance was calibrated with it at the flux towers.
LITTER_PERSISTENCE_DAYS = 180.0


# ---------------------------------------------------------------------------
# CanopyLandParams — spatially varying prescribed per-column fields
# All array fields have shape (ncol,) and are provided externally
# (MODIS seasonal cycle, satellite LAI, gridded canopy height maps, etc.)
# ---------------------------------------------------------------------------
class PlantTiles(NamedTuple):
    """The largest plant types of every column (``CanopyConfig.n_plant_types``)."""
    share: jax.Array            # (ncol, n) area share [-], sums to 1
    params: "CanopyLandParams"  # each type's own, every array (ncol, n)


class CanopyLandParams(NamedTuple):
    """Per-column (ncol,) prescribed land surface parameters for the canopy model.

    Fields that vary over PFTs (e.g. rz0m, rd, Vcmax25) should be pre-assigned
    from PFT_VCMAX25_C3 / PFT_AERO_PARAMS by the driver before passing here.
    """

    # ---- Vegetation structure ----
    LAI: jax.Array              # Leaf area index [m2/m2] — seasonally prescribed
    hc: jax.Array               # Canopy height [m] — gridded map OR replicated PFT default
    fC4: jax.Array              # C4 fraction [0–1] — from land-cover map
    FNonVeg: jax.Array          # Non-vegetated fraction [0–1]
    CI: jax.Array               # Clumping index [-] — gridded or PFT default
    # Nitrogen decay over the whole canopy, divided by CI [-] (DifferBESS tower fit);
    # None = CLM4.5's 0.30 per unit of leaf area above.
    kn: jax.Array | None

    # ---- Vcmax25 at leaf scale [μmol m-2 s-1] from lookup table ----
    Vcmax25_C3_leaf: jax.Array  # C3 maximum carboxylation rate at 25°C
    Vcmax25_C4_leaf: jax.Array  # C4 maximum carboxylation rate at 25°C

    # ---- Ball-Berry stomatal parameters ----
    m_C3: jax.Array             # Stomatal slope C3 [mol m-2 s-1 / RH] (typical: 9)
    m_C4: jax.Array             # Stomatal slope C4 (typical: 4)
    b0_C3: jax.Array            # Stomatal intercept C3 [mol m-2 s-1] (typical: 0.01)
    b0_C4: jax.Array            # Stomatal intercept C4 (typical: 0.04)

    # ---- Photosynthesis ----
    # alf is the quantum yield for electron transport [mol CO2 / mol photons].
    # It drives the RuBP-regeneration-limited rate Wj in C3 and the
    # light-limited rate in C4; it is independent of Vcmax25.
    alf: jax.Array              # Quantum yield (typical: 0.3 for C3, 0.067 for C4)
    TgC: jax.Array              # mean growth temperature [°C] for Vcmax acclimation, unless the state carries it

    # ---- Radiative ----
    ALB_VIS: jax.Array          # Visible-band surface albedo (from MODIS)
    ALB_NIR: jax.Array          # NIR-band surface albedo (from MODIS)
    emissivity: jax.Array       # Broadband surface emissivity

    # ---- Aerodynamics ----
    # rz0m and rd are PFT-specific ratios from PFT_AERO_PARAMS, replicated to (ncol,)
    rz0m: jax.Array             # z0m / hc ratio
    rd: jax.Array               # Displacement height / hc ratio
    # Characteristic leaf width [m] from PFT_LEAF_WIDTH (Schuepp 1993).
    # Trailing optional field — None falls back to the 0.025 m midrange so
    # existing CanopyLandParams constructors need not be updated.
    d_leaf: jax.Array | None = None
    # Persistent STRUCTURAL leaf area index [m2/m2] driving the forest-floor litter
    # cover in the soil-evaporation resistance (a slowly-varying / seasonal-maximum
    # LAI, so a deciduous forest floor keeps its litter through the leaf-off
    # season).  Trailing optional field — None falls back to the live ``LAI``.
    litter_LAI: jax.Array | None = None

    # ---- Root-zone water uptake (per-column; optional) ----
    # Root e-folding depth [m] and the PLANT moisture-stress thresholds that set
    # ``beta_root``/``w_frac_rz`` in ``multilayer_land.root_zone_moisture_stress``.
    # Trailing optional fields — ``None`` falls back to the SCALAR
    # ``MultiLayerLandConfig.root_depth``/``theta_wp``/``theta_fc``, which is what
    # every pre-existing constructor gets (``multilayer_land._get`` maps a None
    # field to the config fallback), so adding these is behaviour-preserving.
    # Populated per column from the calibrated per-PFT tables
    # (``clm_surface_map.TUNED_PFT_ROOT_DEPTH/WP/FC_MULTILAYER``) when the caller
    # selects the tuned parameter set.
    root_depth: jax.Array | None = None      # [m]
    theta_wp: jax.Array | None = None        # [m3/m3]
    theta_fc: jax.Array | None = None        # [m3/m3]

    # ---- Soil-colour albedo bounds (per-column; optional) ----
    # Dry / saturated background soil albedo per band (CLM soil-colour table;
    # glacier columns carry dry == sat == the ice albedo).  When set, the land
    # step recomputes ``ALB_VIS``/``ALB_NIR`` from the live top-layer soil water
    # (``soil_albedo.rewet_soil_bands``), as CTSM does; ``ALB_VIS``/``ALB_NIR``
    # then hold only the value at build time.  ``None`` = prescribed albedo.
    ALB_VIS_DRY: jax.Array | None = None
    ALB_VIS_SAT: jax.Array | None = None
    ALB_NIR_DRY: jax.Array | None = None
    ALB_NIR_SAT: jax.Array | None = None

    # ---- Canopy structure for the canopy-over-snow albedo (optional) ----
    # Dominant-PFT stem area index [m2/m2], canopy-bottom height [m] and CLM5
    # PFT index (0..16, stored as float so float pytree maps stay valid), same
    # dominant-PFT convention as ``LAI``.  Read ONLY by the canopy snow masking
    # (``MultiLayerLandConfig.canopy_snow_masking``); deliberately NOT named
    # ``SAI``, which the interception store and the CLM-ML adapters already
    # read, so building them changes nothing with the switch off.
    SAI_dom: jax.Array | None = None
    hbot_dom: jax.Array | None = None
    pft_dom: jax.Array | None = None
    # Every plant type of the column, shape (ncol, 17, 5): area share (sums to 1,
    # type 0 = bare ground), leaf area, stem area, height of the canopy's top and
    # bottom [m].  Read ONLY by ``MultiLayerLandConfig.canopy_two_stream_albedo``.
    plant_types: jax.Array | None = None
    # 1 on ice sheets, else 0, built with ``plant_types``.  Read ONLY by
    # ``MultiLayerLandConfig.albedo_by_band``.
    ice_sheet: jax.Array | None = None
    # Soot and dust that fall on the column [kg/m2/s], (ncol, 2); None = none.  Read ONLY
    # by the layered snow whose brightness follows from its grains.
    soot_dust_deposition: jax.Array | None = None
    # Part of the cell whose ground is saturated [-] and its mean slope [deg], (ncol,).  Read
    # ONLY by ``MultiLayerLandConfig.surface_water_scheme = "clm5"``.
    saturated_area: jax.Array | None = None
    topographic_slope_deg: jax.Array | None = None

    # ---- Canopy band albedo and leaf emissivity (per-column; optional) ----
    # Snow-free band albedo of the vegetation itself.  When set (with the
    # soil-colour bounds), ``soil_albedo.rewet_soil_bands`` blends it with the
    # wet soil bands by canopy cover, ``cov*CAN + (1-cov)*SOIL``.  ``None`` keeps
    # the soil-colour bands alone (byte-identical to before these fields).
    ALB_VIS_CAN: jax.Array | None = None
    ALB_NIR_CAN: jax.Array | None = None
    # Leaf longwave emissivity; ``None`` uses the scheme's scalar ``epsf``.
    epsf: jax.Array | None = None

    # ---- Leaf optics + leaf-angle geometry for the two-stream shortwave ----
    # Read ONLY when ``CanopyConfig.sw_scheme == "two_stream"`` (which refuses a
    # column without them); built per PFT by
    # ``radiative_transfer.two_stream_leaf_optics``.  Band leaf reflectance /
    # transmittance [-], the Ross-Goudriaan coefficients phi1/phi2 [-], the
    # diffuse extinction k_d [-] and the diffuse-upscatter cos^2(theta_bar) [-].
    leaf_rho_vis: jax.Array | None = None
    leaf_tau_vis: jax.Array | None = None
    leaf_rho_nir: jax.Array | None = None
    leaf_tau_nir: jax.Array | None = None
    leaf_phi1: jax.Array | None = None
    leaf_phi2: jax.Array | None = None
    leaf_kd: jax.Array | None = None
    leaf_cos2_theta: jax.Array | None = None

    # The largest plant types of the column, each solved with its own canopy.  With
    # it ``LAI`` and ``SAI_dom`` above are the area means over these types.
    tiles: PlantTiles | None = None


# NOTE: ``CanopyLandConfig`` has been removed.  Canopy is now a surface
# scheme of ``MultiLayerLandConfig`` (and, in Phase 3b, ``LandConfig``):
#
#     cfg = MultiLayerLandConfig(surface_scheme=TwoLeafCanopyConfig(...))
#
# Dispatch happens inside ``step_multilayer_land`` / ``step_land`` via
# ``isinstance`` on the ``surface_scheme`` field.


# ---------------------------------------------------------------------------
# CLMMLCanopyConfig — configuration for the CLM-ML-JAX multilayer canopy
# ---------------------------------------------------------------------------

# CLM's shr_orb_decl (Berger cubic series): 0.008 deg true-anomaly error at
# e=0.1, 0.68 deg at e=0.3 vs exact Kepler.
CLM_ML_MAX_ECCENTRICITY = 0.1


class CLMMLCanopyConfig(NamedTuple):
    """Configuration for the CLM-ML-JAX multilayer canopy surface scheme.

    Used as ``MultiLayerLandConfig(surface_scheme=CLMMLCanopyConfig())``.
    Dispatch inside ``step_multilayer_land`` detects this type via
    ``isinstance`` and routes to the CLM-ML-JAX interface in
    ``legoesm.land.canopy.clm_ml_interface``.

    All fields are static (Python scalars captured in the closure at
    JIT compile time — never traced).  Per-column spatial parameters
    (LAI, SAI, htop, hbot) are provided via ``LandSurfaceParams`` at
    each timestep.
    """

    # Canopy vertical discretisation
    # Total canopy layers: ``nlevmlcan - nlayer_above`` within-canopy layers
    # spanning 0..htop, plus ``nlayer_above`` layers from htop to the reference
    # height.  These select CLM-ML's EXPLICIT layer-count mode; the backend's
    # alternative height-increment mode (dz_tall = 0.5 m) puts ~54 layers in a
    # 27 m forest canopy, whose thin beta-distribution tails fall below
    # ``dpai_min`` and abort the run with "canopy layer has zero plant area
    # index".  Installed by ``clm_ml_interface._apply_canopy_layering``.
    nlevmlcan: int = 9          # Number of canopy layers (within + above)
    nlayer_above: int = 1       # ...of which above-canopy (htop -> zref)

    # Sub-cycling / Runge-Kutta integration
    # 10 → Euler (nrk_steps = 0); 2x → RK with x stages
    runge_kutta_type: int = 10

    # CLM-ML sub-steps per legoESM timestep.  The canopy sub-step is
    # ``dtime_ml = dt / num_ml_steps``, and CLM-ML is designed to run at
    # ``dtime_ml_target_s`` (upstream ``MLclm_varctl.dtime_ml = 300 s``) — the
    # canopy AIR-SPACE storage term is stiff on a timescale of minutes, so a
    # sub-step much longer than that is a numerical, not a physical, choice.
    #
    # ``None`` (default) DERIVES the count from ``dtime_ml_target_s``, so the
    # canopy stays at or below its design sub-step whatever host ``dt`` it is
    # coupled at.  An explicit int pins the count; one implying a sub-step
    # COARSER than the design value is rejected unless
    # ``allow_coarse_ml_substep`` is set.
    #
    # Why this is not simply ``1``: at a 1800 s host step, ``num_ml_steps=1``
    # runs the canopy air budget at 6x its design sub-step.  Measured at
    # FLUXNET US-MMS, that inflates the storage term to +157 W/m² at midday and
    # -100 W/m² at night — a 27 m canopy air column holds ~32.6 kJ/m²/K, so
    # +157 W/m² over 1800 s implies it warming 8.7 K per step, which is not
    # physical.  The buffered energy is released late: sensible heat peaks ~4 h
    # after observed, and nighttime latent heat reaches 44 W/m² against an
    # observed ~2 W/m² (2000-step window; the shorter sweep window below gives
    # 78.7 vs ~3.9 for the same case — the windows differ, not the finding).
    # Sub-cycling to 300 s cuts the latent-heat diurnal RMSE by 58%
    # (60.9 -> 25.3 W/m², matching the two-leaf canopy) and flips nighttime
    # sensible heat back to the observed downward sign.
    #
    # That the storage term is a DISCRETISATION artefact rather than physics is
    # settled by its scaling.  A sub-step sweep at US-MMS over a 24x range:
    #
    #   dtime_ml [s]      1800     300     150      75
    #   midday storage  +156.8   +27.1   +13.2    +6.5   W/m²
    #   storage/dtime_ml  0.087   0.090   0.088   0.087  W/m²/s   <- CONSTANT
    #   nighttime LE       78.7    20.6    13.8    10.2   W/m² (observed ~3.9)
    #   LE diurnal RMSE   60.87   25.30   23.65   22.34   W/m²
    #
    # A storage per unit sub-step that is constant across a 24x range is first
    # order in dt and vanishes as dt -> 0 — which a physical storage term would
    # not do.
    #
    # CAVEAT — 300 s is a CONVERGENCE TARGET, not a converged value.  The table
    # is still improving at 75 s, and nighttime latent heat remains ~2.5x
    # observed there, so absolute canopy fluxes should not be trusted without
    # re-checking convergence for the configuration at hand.  On the table's LE
    # RMSE metric 300 s recovers (60.87-25.30)/(60.87-22.34) = 92% of the
    # improvement available down to 75 s, at 1/6 the cost, and is the sub-step
    # the scheme was designed for — hence the default rather than the finest.
    num_ml_steps: int | None = None

    # Reference O2 concentration [mmol/mol]
    o2ref: float = 209.0

    # Atmospheric forcing interpolation mode:
    #   0 → no interpolation (single forcing value per CLM step)
    #   3 → 3-point centred interpolation (bef / cur / next)
    met_type: int = 0

    # CLM PFT index (1-based, 0=bare).  Controls Vcmax25, plant hydraulic
    # parameters, beta-distribution PAD shape, and canopy height defaults
    # from the MLpftcon lookup table.
    #   7  = broadleaf deciduous temperate tree (BDT) — default for forests
    #   13 = C3 non-arctic grass — CLM default grass PFT
    # When in doubt, choose the PFT whose Vcmax25 and htop match the site.
    pft_clm: int = 7

    # Leaf stomatal-conductance model → backend ``gs_type``.  "wue" (default)
    # is the CLM-ML water-use-efficiency optimization; "medlyn"/"ball_berry" are
    # the Medlyn (2011) / Ball-Berry closures.  Selecting "medlyn" activates the
    # traced ``vcmaxpft_jax`` injection path, so a per-site / trainable Vcmax25
    # (``vcmax25_override``) can flow gradients — under "wue" that injection is
    # inert and Vcmax25 is applied through the module-global lookup instead.
    stomatal_model: str = "wue"

    # Per-site Vcmax25 override [µmol m-2 s-1].  ``None`` (default) keeps the
    # MLpftcon per-PFT lookup value.  A float replaces the global lookup for THIS
    # column's PFT — the "go beyond the global table" per-site value — by feeding
    # the traced ``vcmaxpft_jax`` array to the backend nitrogen-profile routine,
    # which selects it before leaf photosynthesis under ANY stomatal model (WUE,
    # Medlyn, Ball-Berry).  A trainable Vcmax25 is supplied as the traced
    # ``vcmaxpft_jax`` argument from the training loop instead.
    vcmax25_override: float | None = None

    # SW band partitioning.
    # f_vis: fraction of total SW in the visible (PAR) band [0.4–0.7 µm].
    #   Observation-based climatological mean is ~0.46 (not 0.5).
    # f_dir: direct-beam fraction of total SW.
    #   -1.0 → estimate from solar zenith angle and clearness index (default).
    #   0.0–1.0 → fixed override (use only when the coupler guarantees a
    #              constant sky condition, e.g. idealised aquaplanet runs).
    f_vis: float = 0.46
    f_dir: float = -1.0         # -1 → auto-estimated from zenith + clearness

    # Default soil matric potential [mm] when psi_soil is not provided.
    # -50 000 mm = -0.49 MPa — moderate stress, mid-range of plant-available water
    # (FC ≈ -33 kPa = -3 400 mm; permanent wilting point ≈ -1.5 MPa = -153 000 mm).
    # Previous value (-3 000 mm = -0.029 MPa) was at field capacity and kept
    # btran≈1 (no plant stress) for all May timesteps in the CHATS7 default run.
    # The Fortran standalone uses -10 000 to -40 000 mm for a California walnut.
    smp_default_mm: float = -50_000.0

    # Default unsaturated hydraulic conductivity [mm/s].
    # 1e-5 mm/s ≈ 0.86 mm/day, representative of silty clay loam at
    # moderate dryness.  The prior default (1e-4) was 10× too high.
    hk_default_mm_s: float = 1.0e-5

    # Constant soil evaporative resistance [s/m], used ONLY with
    # soil_resistance_scheme="fixed" (the default "sl14" raises without soil
    # hydraulics; it never falls back to this value).
    # Sellers-Lockwood formula with silty clay loam parameters and Se≈0.15
    # (corresponding to smp_default_mm = -50000 mm) gives rs ≈ 1927 s/m.
    # Using 2000 s/m as a round number.  Previous default (100 s/m) matched
    # saturated conditions only and was ~20× too low for the new dry default.
    soilresis_default_s_m: float = 2000.0

    # Soil evaporative resistance scheme (VALID_CLM_ML_SOIL_RESISTANCE_SCHEMES).
    # "sl14" (default, user 2026-12-10): CLM5 Swenson & Lawrence (2014) from the
    # top soil layer's water; "fixed": the constant soilresis_default_s_m.
    soil_resistance_scheme: str = "sl14"
    # RULE 5 widths of the SL14 switches on traced soil water (C1 smooth min/max,
    # 1% of each switch's scale; 0 = CLM hard form, vote V28).
    sl14_liq_floor_width_kg_m2: float = 1.0e-8
    sl14_deficit_floor_width: float = 1.0e-5
    sl14_dsl_cap_width_mm: float = 2.0
    sl14_rs_cap_width_s_m: float = 1.0e4

    # Default fine root biomass per unit ground area [g/m²].
    # Used by CLM-ML SoilResistance to compute root length density and soil
    # hydraulic conductance.  The default mlcanopy_type initializes this to
    # spval=1e36, which produces anomalous root conductance.
    # Literature range for temperate deciduous trees: 150–500 g/m²
    # (Jackson et al. 1997 Global Ecol. Biogeogr.); using 300 g/m² as default.
    root_biomass_default_g_m2: float = 300.0

    # Sub-canopy soil (ground) spectral albedo for the CLM-ML two-stream RT.
    # These are the SOIL bottom-boundary albedos used by MLSolarRadiationMod,
    # NOT the vegetation broadband albedo.  CLM4.5 loam soil lookup values:
    #   VIS (0.4–0.7 µm):  ~0.10  (moist loam; dry loam ~0.17)
    #   NIR (0.7–5.0 µm):  ~0.20  (moist loam; dry loam ~0.34)
    # These are lower than the vegetation albedo (0.15–0.20 broadband) and
    # must NOT be derived from albedo_veg.
    albgrd_vis_default: float = 0.10
    albgrd_nir_default: float = 0.20

    # Bottom-of-canopy height as fraction of canopy top height.
    # CLM-ML expects hbot < htop; 0.1 * htop is the DifferBESS default
    # (Bonan et al. 2021 GMD) for the beta-distribution PAD lower boundary.
    hbot_frac: float = 0.1

    # Leaf-area-index source (mirrors ``CanopyConfig.use_prognostic_lai``):
    #   False (default) → PRESCRIBED LAI: the climatology in
    #     ``LandSurfaceParams.LAI`` (surfdata monthly, PFT-weighted) or the
    #     scalar fallback in ``clm_ml_interface``.
    #   True → PROGNOSTIC LAI: ``LAI = C_fol / LCMA`` from the DifferLand
    #     carbon pool (``compute_prognostic_lai``), so leaf area responds to the
    #     coupled carbon dynamics.  Requires ``land_config.carbon.scheme ==
    #     "differland"`` and a non-None ``carbon_state``; otherwise the call
    #     falls back to the prescribed LAI.  Canopy STRUCTURE (SAI, htop, hbot)
    #     stays prescribed either way — the carbon cycle produces no allometric
    #     height/stem mapping.  FORWARD-ONLY: CLM-ML is eager/non-jit, so the
    #     carbon→LAI feedback is a prognostic forward coupling, not a
    #     differentiable one (do not ``jax.grad`` through the CLM-ML interface).
    use_prognostic_lai: bool = False

    # Soil thermal conductivity [W/m/K] used for the soil-to-canopy heat flux
    # linearization in MLSoilTemperatureMod.  CLM4.5 Table 3.3 moist loam
    # default; 0.9–1.5 W/m/K for wetter/sandier soils.
    thk_soil_default_W_m_K: float = 0.5

    # Direct-beam fraction fallback [0–1] when f_dir < 0 (auto-estimate) but
    # cos_zen is not available.  Corresponds to an overcast sky condition;
    # Erbs et al. (1982) gives f_dir ≈ 0.20–0.35 for low clearness index.
    f_dir_noclearness_fallback: float = 0.30

    # Optional solar-induced fluorescence (SIF) diagnostic.  ``None`` (default)
    # disables it; a ``SIFConfig`` enables the passive top-of-canopy SIF output
    # on ``SurfaceFluxOutput.sif`` — a leaf-area-weighted sum over the CLM-ML
    # canopy layers × sunlit/shaded leaves, sharing the same fluorescence core
    # as the two-leaf / big-leaf paths.  Static config leaf, never traced.
    sif: SIFConfig | None = None

    # Differentiable-mode gate (static Python bool, resolved at trace time —
    # never a traced leaf).  ``False`` (default) keeps PRODUCTION forward-only:
    # the CLM-ML driver runs its Python for-loop / host-syncing checks and NO
    # ``jax.grad`` tape is built (fast, no reverse-mode memory).  ``True`` opts
    # a TRAINING run into the JAX-native diff path: the interface passes a
    # ``GridInfo`` (``grid=``) and sets ``MLclm_varctl.DIFFERENTIABLE_MODE`` so
    # ``MLCanopyFluxes`` runs ``lax.scan`` + ``jax.checkpoint`` and the forcing→
    # flux map is fully on the ``jax.grad`` tape.  Diff mode is single-column
    # (``ncol == 1``) — the diff path reads one concrete ``(ncan, ntop, nbot)``
    # from the warm-start template.  Multi-column diff is NOT vmap-able (the
    # interface mutates CLM module globals host-side); train multiple columns by
    # looping OUTSIDE ``jax.grad`` and accumulating per-column gradients.  See
    # ``docs/land/clm_ml_differentiable_integration_scope.md``.
    differentiable: bool = False

    # Canopy-airspace turbulence: which similarity theory sets the exchange
    # between canopy top and the atmospheric reference height.
    #   "rsl_bonan" (default) — Harman & Finnigan roughness-sublayer theory as
    #       implemented by Bonan et al. (2018) appendix A2: the Monin-Obukhov
    #       ψ functions PLUS the roughness-sublayer ψ̂ correction
    #       (``psi = -psi1 + psi2 + c1*psihat(za) - c1*psihat(hc) [+ vkc/beta]``).
    #       This is CLM-ML's native formulation and the stand-alone default.
    #   "most" — the roughness-sublayer correction is switched off (ψ̂ ≡ 0), so
    #       the ψ stability functions reduce to Monin-Obukhov similarity.  Use
    #       it to isolate how much of a multilayer-vs-big-leaf difference is due
    #       to the RSL enhancement, or when a coupled run wants the canopy to
    #       drop its own RSL in favour of plain surface-layer similarity.
    #
    # SCOPE — read before attributing any model difference to this switch:
    #   * ψ̂ is removed EVERYWHERE it appears, not just above the canopy: the
    #     canopy-top→reference-height exchange AND the ψ̂ normalisation of the
    #     within-canopy wind profile (``psim_hat2``).  Removing it from only one
    #     would leave the two profiles on different theories.
    #   * "most" is NOT the two-leaf / big-leaf surface layer.  β = u*/u(h), the
    #     displacement height and the u(hc) = u*/β canopy-top anchor still come
    #     from Harman & Finnigan canopy-drag theory, and the within-canopy
    #     mixing-length closure is unchanged (CLM-ML has no alternative).  A
    #     residual flux difference against the big-leaf scheme therefore is NOT
    #     evidence about canopy physiology on its own.
    #
    # COUPLED-MODEL DIRECTION (not implemented; both options above are
    # stand-alone constructs).  Once the atmosphere resolves levels down into
    # the canopy, neither RSL nor MOST is needed as a separate canopy closure:
    # the canopy airspace is just more atmospheric layers, so it can carry the
    # ATMOSPHERE's turbulence scheme, with the canopy entering as extra terms
    # rather than as its own similarity theory —
    #   (a) form/viscous drag on the MEAN momentum equation,
    #   (b) heat/moisture/CO2 sources and sinks from the leaves,
    #   (c) porosity / plant-area weighting of the layer volumes and areas,
    #   (d) the matching canopy terms in the TURBULENCE budget itself: wake
    #       production from drag on the resolved flow, the short-circuited
    #       cascade / enhanced dissipation it feeds, and a mixing length capped
    #       by the canopy shear scale rather than by distance to the ground.
    # (d) is not optional book-keeping: drag removes mean kinetic energy, and an
    # atmospheric closure applied inside the canopy WITHOUT that pathway gets
    # in-canopy mixing (hence the whole scalar transport) wrong while silently
    # violating the TKE budget.  RSL and MOST are both surface-layer *similarity*
    # fits standing in for turbulence a stand-alone canopy cannot resolve; a
    # coupled run that shares the atmospheric closure replaces the stand-in
    # rather than choosing between two versions of it, and removes the
    # RSL-vs-MOST inconsistency between the land and atmosphere sides.
    turbulence_scheme: str = "rsl_bonan"

    # Canopy sub-step CLM-ML is designed for [s]; the basis for the derived
    # ``num_ml_steps``.  Matches upstream ``MLclm_varctl.dtime_ml = 300.0``.
    # Appended (not inserted) to keep the NamedTuple's positional order stable.
    dtime_ml_target_s: float = 300.0

    # Opt out of the sub-step guard: allow an explicit ``num_ml_steps`` that
    # runs the canopy COARSER than ``dtime_ml_target_s``.  Exists so a published
    # or legacy configuration can be reproduced verbatim; it re-enables the
    # storage-term artefact documented on ``num_ml_steps``, so it warns rather
    # than passing silently.
    allow_coarse_ml_substep: bool = False

    # S3: fold the multi-column traceable forward's per-column Python loop into a
    # jax.lax.scan (O(1) compile in ncol) WHEN the columns share vertical structure
    # (ncan/ntop/nbot/pft uniform — the explicit-count-layering case).  True (default)
    # takes the scan on that path; False forces the proven S2 per-column loop.  An
    # internal PERF toggle (like a diagnostics-mode flag), not a physics/sensitivity
    # knob — the scan is a numerical NO-OP vs the loop (validated column-for-column
    # against independent single-column runs), so it needs no driver CLI flag.  When
    # structure VARIES across columns the scan is skipped automatically regardless
    # (heterogeneous nbot/pft needs traced-nbot radiation masking — deferred; see
    # docs/land/clm_ml_s3_masked_vmap_plan.md), so this only selects the fast path
    # where it is already proven correct.
    scan_columns: bool = True

    # Derive each column's CLM PFT from the surface map's DOMINANT PFT
    # (argmax of pft_fractions) instead of the single pft_clm for all columns.
    # True => mixed-PFT / heterogeneous columns (a real biome distribution),
    # which the group-by-structure scan compiles at O(#distinct structures).
    # OPT-IN (default False keeps the single pft_clm — no behaviour change): the
    # dominant-PFT map changes bare/other-PFT columns off pft_clm, so a faithful run
    # wants the full CLM PFT parameterisation validated first.
    use_surfdata_pft: bool = False

    # Canopy-air dew limit (legoESM deviation): width [mol/mol] of the smoothed
    # complementarity "condense only where saturated" (RULE 5, CHKS smoothing in
    # humidity units).  0.0 = the hard active-set switch.  Installed every step
    # into the process-global backend control (one width per process).
    dew_limit_smoothing_mol: float = 1e-6

    # The coupled run's orbit and solar constant (legoesm.driver.orbit, set by
    # the coupled driver).  None (land-only runs) = CLM's year-2001 Berger
    # orbit and constants.S_0.  Perihelion longitude is from the moving vernal
    # equinox (radiation convention, = CESM mvelp + 180).  CLM's shr_orb_decl
    # is Berger's cubic series, so eccentricity above 0.1 is refused.
    orbit_eccentricity: float | None = None
    orbit_obliquity_deg: float | None = None
    orbit_long_perihelion_deg: float | None = None
    solar_s0: float | None = None

    def validate(self) -> "CLMMLCanopyConfig":
        """Fail-early check of the static string-dispatch fields.

        Called at the non-jitted CLM-ML entry (``compute_clm_ml_canopy_
        fluxes``) so a typo'd ``turbulence_scheme`` aborts at land-component
        setup instead of silently running the default RSL physics.  Returns
        ``self`` for chaining.
        """
        _orb = (self.orbit_eccentricity, self.orbit_obliquity_deg,
                self.orbit_long_perihelion_deg)
        if any(v is None for v in _orb) and any(v is not None for v in _orb):
            raise ValueError(
                f"CLM-ML orbit needs all three elements or none; got {_orb}")
        if (self.orbit_eccentricity is not None
                and not 0.0 <= self.orbit_eccentricity <= CLM_ML_MAX_ECCENTRICITY):
            raise ValueError(
                f"CLM-ML orbit_eccentricity={self.orbit_eccentricity}: CLM's "
                f"shr_orb_decl series is only accurate to e={CLM_ML_MAX_ECCENTRICITY}")
        if self.turbulence_scheme not in VALID_CLM_ML_TURBULENCE_SCHEMES:
            raise ValueError(
                f"unknown turbulence_scheme {self.turbulence_scheme!r}; the "
                "CLM-ML canopy-airspace turbulence scheme must be one of "
                f"{VALID_CLM_ML_TURBULENCE_SCHEMES} ('rsl_bonan'=Harman & "
                "Finnigan roughness sublayer, 'most'=Monin-Obukhov only)")
        # Layering: integral, non-boolean counts (the backend allocates arrays
        # of this size and ``int()``-casts silently truncate a float).
        for _nm, _v in (("nlevmlcan", self.nlevmlcan),
                        ("nlayer_above", self.nlayer_above)):
            if isinstance(_v, bool) or not isinstance(_v, int):
                raise ValueError(
                    f"CLM-ML {_nm} must be a plain int; got {_v!r}")
        # Both counts must be >= 1, else the backend silently falls back to its
        # height-increment mode (which aborts on a tall canopy).
        if self.nlayer_above < 1 or self.nlevmlcan - self.nlayer_above < 1:
            raise ValueError(
                f"CLM-ML canopy layering needs at least one within-canopy and "
                f"one above-canopy layer; got nlevmlcan={self.nlevmlcan}, "
                f"nlayer_above={self.nlayer_above} "
                f"(within = {self.nlevmlcan - self.nlayer_above})")
        # Stomatal model → gs_type dispatch (a typo must abort, not silently run
        # the default WUE closure).
        if self.stomatal_model not in VALID_CLM_ML_STOMATAL_MODELS:
            raise ValueError(
                f"unknown CLM-ML stomatal_model {self.stomatal_model!r}; must be "
                f"one of {VALID_CLM_ML_STOMATAL_MODELS} "
                "('wue'=water-use-efficiency optimization (default), "
                "'medlyn'=Medlyn 2011, 'ball_berry'=Ball-Berry)")
        if self.soil_resistance_scheme not in VALID_CLM_ML_SOIL_RESISTANCE_SCHEMES:
            raise ValueError(
                f"unknown CLM-ML soil_resistance_scheme {self.soil_resistance_scheme!r}; "
                f"must be one of {VALID_CLM_ML_SOIL_RESISTANCE_SCHEMES}")
        for _f in ("sl14_liq_floor_width_kg_m2", "sl14_deficit_floor_width",
                   "sl14_dsl_cap_width_mm", "sl14_rs_cap_width_s_m"):
            validate_smoothing_width(_f, getattr(self, _f))
            # <= 10% of the switch's own scale (vote V35): a wider band lets the
            # smooth cap undershoot (negative dry-layer thickness / resistance).
            _hi = __param_spec__["CLMMLCanopyConfig"]["params"][_f]["bounds"][1]
            if getattr(self, _f) > _hi:
                raise ValueError(f"{_f} must be <= {_hi:g} (10% of its switch's "
                                 f"scale); got {getattr(self, _f)!r}")
        _eps = self.dew_limit_smoothing_mol
        if isinstance(_eps, bool) or not (math.isfinite(_eps) and _eps >= 0.0):
            raise ValueError(
                "CLM-ML dew_limit_smoothing_mol is a humidity width and must be "
                f"finite and >= 0; got {_eps!r}")
        return self
