"""Sea ice model configuration."""

from __future__ import annotations

from typing import NamedTuple

from legoesm import constants
from legoesm.surface_albedo import IceAlbedoConfig
from legoesm.ice.constants_config import (
    NEMO_SI3_CONSTANTS_CONFIG,
    IceConstantsConfig,
)
from legoesm.core.bulk_flux import (GFS_UNSTABLE_JOIN_WIDTH, MOST_ZETA_CAP_WIDTH,
                                      NCAR_CD_CUTOFF_WIDTH, NCAR_DTHV_WIDTH,
                                      NCAR_NEUTRAL_WIDTH)

__param_spec__ = {
    "SI3SwitchConfig": {
        "scheme_key": "ice.si3_switches",
        "excluded": {
            "relative_width": "numerics: smoothing width of the RULE 5 ramps, not a closure",
            "temperature_scale_K": "numerics: ramp width scale",
            "flux_scale_W_m2": "numerics: ramp width scale",
            "ice_switch_scale": "numerics: ramp width scale",
            "cut_fraction_scale": "numerics: ramp width scale",
            "full_cover_scale": "numerics: ramp width scale",
            "snow_ramp_width_m": "numerics: surrogate-gradient width; forward value stays NEMO's hard test",
            "thickness_scale_m": "numerics: ramp width scale",
            "salinity_scale": "numerics: ramp width scale",
            "melt_point_scale_K": "numerics: ramp width scale",
        },
        "params": {},
    },
    "SI3ThermoConfig": {
        "scheme_key": "ice.si3_thermo",
        "excluded": {
            "new_ice_salinity_fraction": "oracle identity: rn_sinew=0.75 is fixed by the ORCA1 deck",
        },
        "params": {},
    },
    "SnowConfig": {
        "scheme_key": "ice.snow",
        "excluded": {
            "h_snow_min": "numerics: min snow depth for active conductivity",
            "sublim_partition": "physics: sublimation source partition (1.0 = snow-first mode)",
        },
        "params": {},
    },
    "BrineConfig": {
        "scheme_key": "ice.brine",
        "excluded": {
            "S_ice_min": "numerics: salinity floor",
            "S_ice_max": "numerics: salinity cap for stability",
            # S_ocean_ref stays fixed: an environmental reference (ocean
            # salinity), not a tunable ice closure; defaults to constants.
        },
        "params": {
            # Salinity of newly-frozen lead/basal ice — the brine-rejection
            # closure that sets the ice<->ocean salt flux. Defaults to
            # constants.S_ice_bulk_default (4 PSU) but is a calibratable physical
            # closure, so it is exposed (eligible despite the constants default).
            "S_ice_new": {
                "units": "PSU", "bounds": (1.0, 12.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "bulk salinity of newly frozen sea ice (Notz/CICE ~4 PSU)",
                "shape": None,
            },
        },
    },
    "RidgingConfig": {
        "scheme_key": "ice.ridging",
        "excluded": {"closing_rate_max": "numerics: convergence-rate sanity cap"},
        "params": {
            "e_star": {
                "units": "m", "bounds": (0.1, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "Lipscomb (2007) participation e-folding thickness", "shape": None,
            },
            "mu_rdg": {
                "units": "1", "bounds": (2.0, 8.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "Lipscomb (2007) ridge-thickness multiplier", "shape": None,
            },
            "H_star": {
                "units": "m", "bounds": (50.0, 200.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "Hibler/Lipscomb max ridge thickness scale", "shape": None,
            },
            "snow_fraction_retained": {
                "units": "1", "bounds": (0.0, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "CICE donor-snow retention fraction in ridges", "shape": None,
            },
            "cs_shear_ridging": {
                "units": "1", "bounds": (0.0, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "Rothrock (1975) / CICE shear-ridging fraction Cs", "shape": None,
            },
        },
    },
    "MeltPondConfig": {
        "scheme_key": "ice.ponds",
        "excluded": {
            "refreeze_width_K": "numerics: refreeze-ramp smoothing half-width",
        },
        "params": {
            "drainage_timescale_s": {
                "units": "s", "bounds": (3600.0, 864000.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "CESM melt-pond drainage e-folding time", "shape": None,
                "legacy_name": "drainage_timescale",
            },
            "pond_to_ice_max_area": {
                "units": "1", "bounds": (0.2, 0.9), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "CESM cap on pond area fraction per category", "shape": None,
            },
            "depth_to_area_ratio": {
                "units": "1", "bounds": (0.3, 1.5), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "CICE pond volume->area conversion", "shape": None,
            },
            "snow_block_threshold": {
                "units": "m", "bounds": (1.0e-3, 2.0e-2), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "CICE min snow depth blocking pond formation (~5 mm)", "shape": None,
            },
        },
    },
    "SeaIceConfig": {
        "scheme_key": "ice.sea_ice",
        "excluded": {
            "large_yeager_neutral_width": "numerics: RULE 5 smoothing width of the Large-Yeager neutral Stanton switch (zeta_u)",
            "large_yeager_dthv_width": "numerics: RULE 5 smoothing width of the Large-Yeager first-guess stability switch [K]",
            "large_yeager_cd_cutoff_width": "numerics: RULE 5 smoothing band of the Large-Yeager 33 m/s drag cutoff [m/s]",
            "most_zeta_cap_width": "numerics: RULE 5 half-width of the smooth |zeta| cap at 10 (0 = hard clip)",
            "gfs_unstable_join_width": "numerics: RULE 5 width of the GFS unstable smooth join at zeta = -0.5 (0 = exact step)",
            "h_ice_min": "numerics: min ice thickness for smooth ops",
            "T_ice_min": "numerics: lower temperature bound for stability",
            "z_ref": "convention: MOST reference height (10 m standard)",
            "Delta_min": "numerics: deformation-rate regulariser floor",
            "alpha_mevp": "numerics: mEVP stress relaxation (stability-coupled to N_mevp)",
            "beta_mevp": "numerics: mEVP velocity relaxation (stability-coupled to N_mevp)",
            "T_evp": "numerics: EVP damping ratio coupled to the N_evp subcycle count (E_factor = 1/(2*T_evp*N_evp))",
            "drag_atm": "not read by the ice step, which takes the stress of the bulk formula (Cd_ice); a trainable leaf would be inert",
            "ocean_heat_ch_nemo": "fixed oracle constant: NEMO SI3 zch PARAMETER (icesbc.F90:321); active only under ocean_heat_flux_scheme='nemo_ustar', so a trainable leaf would be inert under the default scheme",
            "sw_transmittance_const": "constant-scheme SW transmittance, default 0.0 (off — delta_eddington computes its own) = the physical floor; not a well-posed sigmoid tunable (default on the bound)",
        },
        "params": {
            "albedo_ice": {
                "units": "1", "bounds": (0.4, 0.85), "tunable_tier": 1,
                "transform": "sigmoid", "category": "radiation",
                "reference": "bare-ice broadband albedo (fallback constant)", "shape": None,
            },
            "albedo_ocean": {
                "units": "1", "bounds": (0.03, 0.15), "tunable_tier": 1,
                "transform": "sigmoid", "category": "radiation",
                "reference": "open-water albedo for freezing calc", "shape": None,
            },
            "emissivity_ice": {
                "units": "1", "bounds": (0.9, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "radiation",
                "reference": "sea-ice longwave emissivity", "shape": None,
            },
            # (sw_transmittance_const: excluded — default 0.0 (off) on the bound.)
            "z0_ice": {
                "units": "m", "bounds": (1.0e-4, 5.0e-3), "tunable_tier": 2,
                "transform": "sigmoid", "category": "surface",
                "reference": "ice aerodynamic roughness length", "shape": None,
            },
            "Cd_ice": {
                "units": "1", "bounds": (5.0e-4, 5.0e-3), "tunable_tier": 2,
                "transform": "sigmoid", "category": "surface",
                "reference": "ice-atmosphere momentum drag coefficient", "shape": None,
            },
            "Ch_ice": {
                "units": "1", "bounds": (5.0e-4, 5.0e-3), "tunable_tier": 2,
                "transform": "sigmoid", "category": "surface",
                "reference": "ice-atmosphere heat transfer coefficient", "shape": None,
            },
            "drag_ocean": {
                "units": "1", "bounds": (1.0e-3, 1.0e-2), "tunable_tier": 2,
                "transform": "sigmoid", "category": "surface",
                "reference": "ocean-ice drag coefficient", "shape": None,
            },
            "ocean_heat_transfer_coeff": {
                "units": "W/m^2/K", "bounds": (5.0, 50.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "ocean-ice sensible heat transfer", "shape": None,
            },
            "h_new_ice": {
                "units": "m", "bounds": (0.01, 0.2), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "thickness of newly-formed lead ice", "shape": None,
            },
            "e_yield": {
                "units": "1", "bounds": (1.5, 2.5), "tunable_tier": 2,
                "transform": "sigmoid", "category": "rheology",
                "reference": "Hibler VP yield-curve eccentricity (=2)", "shape": None,
            },
            "P_star": {
                "units": "N/m^2", "bounds": (1.0e4, 5.0e4), "tunable_tier": 1,
                "transform": "sigmoid", "category": "rheology",
                "reference": "Hunke & Dukowicz (1997) ice strength parameter", "shape": None,
            },
            "C_strength": {
                "units": "1", "bounds": (10.0, 30.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "rheology",
                "reference": "ice-strength concentration decay constant", "shape": None,
            },
        },
    },
}


class SnowConfig(NamedTuple):
    """Snow-on-ice layer configuration.

    Snow is tracked as a single bulk layer per ice category with
    constant density.  Conductive heat flux through the combined
    snow-ice column uses harmonic averaging of conductivities.
    Snow-ice (white-ice) formation by Archimedes flooding is enabled
    when ``flooding`` is True.
    """
    enabled: bool = False              # Master gate (False = no snow tracking)
    rho_snow: float = constants.rho_snow
    k_snow: float = constants.k_snow
    c_snow: float = constants.c_snow
    h_snow_min: float = 1.0e-4         # Min snow depth for active conductivity [m]
    flooding: bool = True              # Enable snow-ice (white-ice) flooding
    sublim_partition: float = 1.0      # Fraction of sublimation mass drawn from snow
                                        # (1.0 = sublimate snow first, then ice)


class BrineConfig(NamedTuple):
    """Sea-ice bulk salinity + brine-rejection configuration.

    Tracks a single bulk ice salinity ``S_ice`` per category and routes
    the salt budget into the ocean coupler channel.

    - During freezing of new ice in a lead: a fraction
      ``(S_ocean - S_ice_new) / S_ocean`` of the salt mass stays in the
      ocean (brine rejection); ``S_ice_new`` is captured by the ice as
      bulk salinity.
    - During basal/surface melt: ice salt is returned to the ocean.
    - Snow-ice (flooding) consolidates salty seawater into the ice
      column at ocean salinity (Notz / Maykut Untersteiner convention).
    """
    enabled: bool = False              # Master gate (False = freshwater convention)
    S_ice_new: float = constants.S_ice_bulk_default  # Salinity of newly frozen ice [PSU]
    S_ocean_ref: float = constants.S_ocean_ref       # Reference ocean salinity [PSU]
    S_ice_min: float = 0.0
    S_ice_max: float = 12.0            # Cap for numerical stability


class RidgingConfig(NamedTuple):
    """Mechanical ridging configuration (Lipscomb 2007).

    Convergence-driven thickness redistribution: thin-ice categories
    "donate" area + volume to ridged ice that is added to thicker
    categories.  Participation by category follows an exponential
    function of category mean thickness; ridge thickness range follows
    the Hibler / Lipscomb formula  H_min = 2*h_part,  H_max =
    min(mu_rdg * sqrt(h_part), H_star).
    """
    enabled: bool = False
    e_star: float = 0.36               # Participation e-folding thickness [m]
                                        # (Lipscomb 2007 default e* = 0.36 m)
    mu_rdg: float = 4.0                # Ridge-thickness multiplier
                                        # (H_max = mu * sqrt(h_part))
    H_star: float = 100.0              # Maximum ridge thickness scale [m]
    snow_fraction_retained: float = 0.5  # Fraction of donor snow retained
                                          # in ridges (remainder enters ocean
                                          # via runoff, CICE convention).
    cs_shear_ridging: float = 0.25     # Shear-ridging participation fraction
                                        # Cs (Rothrock 1975 / CICE): fraction of
                                        # shear deformation that drives ridging
                                        # in addition to pure convergence.
    closing_rate_max: float = 1.0      # Cap on convergence rate [1/s]
                                        # (sanity bound; physical Δ rarely
                                        # exceeds 1e-5)
    # "strain": existing convergence + shear closure. "convergence":
    # convergence only, also available on the tripole C-grid via its existing
    # fold-aware transport divergence. Does not enable rheology or landfast.
    closing_scheme: str = "strain"


class MeltPondConfig(NamedTuple):
    """Melt-pond configuration for CESM default or SI3 ``pnd_LEV`` branch.

    Tracks pond area fraction (relative to ice area) and mean depth
    per category.  When ``scheme == 'cesm'``, pond water is sourced from
    surface melt and rainfall on bare ice and drains via linear Darcy;
    when ``scheme == 'si3_lev'``, ``step_ponds`` dispatches to SI3
    ``pnd_LEV`` in ``icethd_pnd.f90:369-550`` with explicit ``namthd_pnd``.
    """
    enabled: bool = False
    refreeze_threshold: float = constants.T_freeze  # Air T below which ponds refreeze [K]
    # Smoothing half-width [K] for the refreeze ramp around the threshold
    # (keeps the refreeze response differentiable — see step_ponds).
    refreeze_width_K: float = 0.5
    drainage_timescale_s: float = 86400.0  # Drainage e-folding time [s] (1 day)
    pond_to_ice_max_area: float = 0.6    # Cap pond fraction per category
    depth_to_area_ratio: float = 0.8     # Volume → area conversion (CICE)
    # Minimum snow depth that blocks pond formation [m], ~5 mm in CICE.
    # Thinner snow is treated as transparent to surface melt water.
    snow_block_threshold: float = 5.0e-3
    scheme: str = "cesm"                 # "cesm" or "si3_lev"
    namthd_pnd: SI3PondConfig | None = None


class SI3ThermoConfig(NamedTuple):
    """The only supported SI3 thermodynamic identity in this campaign.

    Selector provenance: BL99/P07 is ``icethd_zdf_bl99.F90:248-275``;
    option-2 salinity is ``icethd_sal.F90:204-249``; the top-level ordering is
    ``icethd.F90:148-183``.  Values are exposed for receipts and validation,
    but :func:`validate_si3_thermo_config` rejects every other combination.
    """

    n_ice_layers: int = 3
    n_snow_layers: int = 3
    conductivity: str = "p07"
    salinity_scheme: int = 2
    new_ice_salinity_fraction: float = 0.75
    drainage: bool = True
    flushing: bool = True
    ponds: bool = False
    lateral_melt: bool = False
    namthd_da: SI3LateralMeltConfig | None = None  # lateral_melt=True needs it

def validate_si3_thermo_config(config: "SeaIceConfig") -> None:
    """Reject unsupported SI3 selector mixtures before any tendency runs."""

    if config.thermo_scheme != "si3_bl99":
        return _validate_si3_orca2_o1_config(config) or _validate_si3_lev_pond_config(config)
    wanted = SI3ThermoConfig()
    if config.si3 != wanted:
        raise ValueError(
            "thermo_scheme='si3_bl99' supports only the ORCA1-resolved "
            f"identity {wanted!r}; got {config.si3!r}"
        )
    if config.ice_constants != NEMO_SI3_CONSTANTS_CONFIG:
        raise ValueError(
            "thermo_scheme='si3_bl99' requires the NEMO 5.0.2 phycst/EOS "
            "constant set; mixing canonical legoESM constants into this "
            "oracle identity is unsupported"
        )
    conflicts = []
    if config.n_categories != 1:
        conflicts.append("n_categories must be 1 (HFN single category; namitd)")
    if config.ponds.enabled:
        conflicts.append("ponds.enabled must be False (ln_pnd=.false.)")
    if config.ridging.enabled:
        conflicts.append("ridging is inert in the C1D thermodynamic column")
    if config.dynamics != "none" or config.transport != "none":
        conflicts.append("dynamics and transport must both be 'none' in C1D")
    if conflicts:
        raise ValueError("invalid SI3 C1D identity: " + "; ".join(conflicts))


def validate_si3_lane_thermo_config(config: "SeaIceConfig") -> "SeaIceConfig":
    """Resolve and validate the SI3 lane identity used by its literal step."""

    if config.thermo_scheme != "si3_bl99":
        raise ValueError("the SI3 lane requires thermo_scheme='si3_bl99'")
    if config.si3.lateral_melt and config.si3.namthd_da is None:
        config = config._replace(
            si3=config.si3._replace(
                namthd_da=_SI3_NAMELIST_ICE_REF_DEFAULTS["namthd_da"]
            )
        )
    if not config.si3.lateral_melt and config.si3.namthd_da is not None:
        config = config._replace(si3=config.si3._replace(namthd_da=None))
    wanted = SI3ThermoConfig(
        lateral_melt=config.si3.lateral_melt,
        namthd_da=config.si3.namthd_da,
    )
    if config.si3 != wanted:
        raise ValueError(
            "the SI3 lane supports only the resolved source-literal "
            f"identity {wanted!r}; got {config.si3!r}"
        )
    if config.ice_constants != NEMO_SI3_CONSTANTS_CONFIG:
        raise ValueError(
            "the SI3 lane requires the NEMO 5.0.2 phycst/EOS constant set"
        )
    conflicts = []
    if config.n_categories != 1:
        conflicts.append("n_categories must be 1")
    if config.ponds.enabled:
        conflicts.append("ponds.enabled must be False")
    if config.ridging.enabled:
        conflicts.append("ridging is inert in the C1D thermodynamic column")
    if config.dynamics != "none" or config.transport != "none":
        conflicts.append("dynamics and transport must both be 'none' in C1D")
    if conflicts:
        raise ValueError("invalid SI3 lane C1D identity: " + "; ".join(conflicts))
    return config


def validate_si3_bulk_config(config: "SeaIceConfig") -> None:
    """Reject mixtures outside the ORCA1 constant-coefficient ice identity.

    Selector provenance is ``sbcblk.F90:335-350,1085-1168`` and the ORCA1
    overlay ``namelist_cfg:129-142``.  The shipped C1D ECMWF arm is not this
    selector and remains uncertified.
    """
    if config.bulk_scheme != "nemo_si3_constant":
        return
    expected = constants.bulk_transfer_ice_orca1
    conflicts = []
    if (config.Cd_ice, config.Ch_ice, config.Ce_ice) != (
        expected, expected, expected,
    ):
        conflicts.append("Cd_ice=Ch_ice=Ce_ice must be ORCA1's 1e-3")
    if config.emissivity_ice != constants.emissivity_ice_nemo:
        conflicts.append("emissivity_ice must be NEMO sbc_phy emiss_i")
    if any(not width >= 0.0 for width in config.si3_switches):
        conflicts.append("si3_switches widths and scales must be >= 0")
    if config.ice_constants != NEMO_SI3_CONSTANTS_CONFIG:
        conflicts.append("NEMO SI3 physical-constant set is required")
    if config.n_categories != 1 or config.ponds.enabled:
        conflicts.append("only jpl=1 with ln_pnd=.false. is certified")
    if conflicts:
        raise ValueError("invalid NEMO SI3 bulk identity: " + "; ".join(conflicts))


class SI3SwitchConfig(NamedTuple):
    """C1 ramp widths of the SI3 surface ports (RULE 5; ``sea_ice._nemo_si3_*``, ``si3_surface``).

    Each ramp is ``relative_width x scale`` wide; ``relative_width = 0.0`` is
    NEMO's hard form.  The ports have no driver lane yet, so only the Goff
    floor (``bulk_scheme="nemo_si3_constant"``) reads this from a run today.

    KNOWN DIFFERENCE (RULE 5): NEMO's switches are hard; the smooth default
    differs from it by at most 0.034 W/m2 in qsr and 3.1e-4 in albedo over the
    tier-4 ORCA1 record, per case in ``si3_smooth_gaps.npz``; mass terms do not
    change.  ``relative_width = 0.0`` recovers NEMO.
    """

    relative_width: float = 0.01         # [-] user rule 2026-10-27
    temperature_scale_K: float = 1.0     # [K] votes W3-W8
    flux_scale_W_m2: float = 1.0         # [W/m2]; heat contents use dt x this
    # Fraction scales set by the tier-4 ORCA1 budget sweep (votes X1-X2): with
    # scale 1 the ramps moved qsb/fhld/qlead in hundreds of cells by O(100 W/m2).
    ice_switch_scale: float = 1.0e-10    # [-] epsi10
    cut_fraction_scale: float = 1.0e-3   # [-] qlead landfast "packed" cut
    full_cover_scale: float = 1.0e-10    # [-] epsi10
    # Snow-free test h_s == 0 [m]: the forward value is NEMO's hard test in
    # every mode (user ruling 3a); in smooth mode the gradient is that of the
    # surrogate 1 - C1(h_s / width) (straight-through).  0.0 = no surrogate
    # (zero gradient).  2e-4 m = 0.01 x snow_cover_depth_nemo (vote Y1).
    snow_ramp_width_m: float = 2.0e-4
    # SI3 column port (bitz_lipscomb, sweep votes Z1-Z20): thickness floors and
    # the BL99 minimum conduction thickness, salinity bounds, and the
    # melting-point bounds of ice temperature (vote Z17: 1e-3 K at 0.01).
    thickness_scale_m: float = 1.0e-3    # [m]
    salinity_scale: float = 1.0          # [g/kg]
    melt_point_scale_K: float = 0.1      # [K]


SI3_HARD_SWITCHES = SI3SwitchConfig(relative_width=0.0)


class SeaIceConfig(NamedTuple):
    """Thermodynamic slab + optional dynamics sea ice configuration.

    Dynamics modes:
    - ``"none"``: Slab thermodynamics only (diagnostic free-drift).
    - ``"free_drift"``: Free-drift velocity with tracer advection.
    - ``"evp"``: Elastic-Viscous-Plastic rheology (Hunke & Dukowicz 1997).
    - ``"mevp"``: Modified-EVP pseudo-time relaxation toward implicit VP
      (Bouillon 2013 / Kimmritz 2015).

    Multi-category ice:
    - ``n_categories=1``: Single-category slab (default, backward compatible).
    - ``n_categories=5``: 5-category CICE-standard ITD.

    New-physics gates (all default off for backward compatibility):
    - ``snow.enabled``: track snow-on-ice
    - ``brine.enabled``: track bulk ice salinity + route salt flux
    - ``ridging.enabled``: Lipscomb 2007 mechanical ridging
    - ``ponds.enabled``: CESM-style melt ponds
    - ``shortwave_scheme``: "constant" (default) | "maykut_untersteiner" |
      "delta_eddington"
    """
    rho_ice: float = constants.rho_ice
    c_ice: float = constants.c_pi
    k_ice: float = constants.k_ice_default
    L_f: float = constants.L_f
    h_ice_min: float = 0.01         # Min ice thickness for smooth ops [m]
    albedo_ice: float = 0.65        # Fallback constant albedo
    albedo_ocean: float = 0.06      # Ocean albedo for open-water freezing calc
    emissivity_ice: float = constants.emissivity_ice
    z0_ice: float = constants.z0_ice_default            # Ice roughness length [m]
    Cd_ice: float = constants.bulk_transfer_ice_default  # Ice-atmosphere drag coefficient
    Ch_ice: float = constants.bulk_transfer_ice_default  # Ice-atmosphere heat transfer coefficient
    # Transport
    drag_ocean: float = 5.5e-3      # Ocean-ice drag coefficient
    # Air-ice drag law of direct callers of the solvers and of ``free_drift_velocity``.
    # The ice step takes the stress of the bulk formula (``bulk_scheme``, ``Cd_ice``), the
    # one the atmosphere loses (#3333, #3339); it does not read these two.
    drag_atm: float = 1.3e-3
    rho_air_ref: float = constants.rho_air
    rho_ocean_ref: float = constants.rho_ocean
    T_freeze_ocean: float = constants.T_freeze_ocean
    # Surface (snow / upper-ice) melt point.  The ice/snow TOP is fresh,
    # so it melts at 0 C = constants.T_freeze (273.15 K) — distinct from
    # the saline basal/ocean freezing point T_freeze_ocean (271.35 K).
    # Used as the surface skin-temperature clamp ceiling and the
    # surface-melt trigger; the basal conductive gradient, open-water
    # surface temperature, and lead-freeze ocean exchange keep using
    # T_freeze_ocean.
    T_melt_surface: float = constants.T_freeze
    T_ice_min: float = 180.0        # Lower bound for numerical stability [K]
    ocean_heat_transfer_coeff: float = 20.0  # Ocean-ice heat transfer [W/m^2/K]
    # SKIN-ONLY gate.  The response latent (TileResponse.lhflx) and surface mass
    # flux ALWAYS report the realized (over-ablation-capped) values -- that is
    # the latent the atmosphere actually receives (the coupler blends the ice
    # latent as L_s * surface_mass_flux), so the atmosphere energy<->water budget
    # closes regardless of this flag.  This flag only controls whether the
    # implicit SKIN TEMPERATURE T_new is RE-SOLVED with that realized latent so
    # the returned skin temp is consistent with it.  True (default) re-solves;
    # False leaves the skin cooled by the uncapped bulk latent (a bounded thin-
    # ice residual, <= L_s*rho_ice*h/dt).  In practice reachable clamp cells are
    # MELTING -> T pinned at the melt point -> the re-solve is a no-op there; its
    # only active effect is sub-freezing clamp cells (h < h_ice_min regime).
    # Static feature gate (Python ``if``, not a traced ``where``).
    latent_skin_resolve: bool = True
    # Concentration dynamics
    h_new_ice: float = 0.05         # Thickness for new ice formation [m]
    # Bulk flux algorithm
    bulk_scheme: str = "constant"   # "constant" or "most"
    # Stable-regime (zeta>0) MOST similarity functions for the MOST-family
    # bulk schemes: "dyer1974" (default -5*zeta) | "beljaars_holtslag1991" |
    # "grachev2007_sheba" (SHEBA — the Arctic sea-ice reference) |
    # "gryanik2020".  Unknown -> ValueError at dispatch.
    stability_scheme: str = "dyer1974"
    z_ref: float = 10.0             # Reference height for MOST [m]
    bulk_n_iter: int = 5            # MOST iterations
    # Temperature-dependent albedo (Task 10)
    temp_dependent_albedo: bool = False
    ice_albedo: IceAlbedoConfig = IceAlbedoConfig()
    # --- Dynamics ---
    dynamics: str = "none"          # "none", "free_drift", "evp", or "mevp"
    differentiable_dynamics: bool = False  # scan vs fori_loop for EVP
    # --- EVP rheology parameters ---
    N_evp: int = 120                # EVP subcycle count
    e_yield: float = 2.0            # Yield curve eccentricity
    P_star: float = 2.75e4          # Ice strength parameter [N/m^2]
    C_strength: float = 20.0        # Strength exponential decay constant
    Delta_min: float = 2.0e-9       # Minimum deformation rate [1/s]
    T_evp: float = 0.36             # EVP damping timescale ratio
    # --- mEVP rheology parameters ---
    N_mevp: int = 120               # mEVP pseudo-time iteration count
    alpha_mevp: float = 500.0       # mEVP stress relaxation parameter
    beta_mevp: float = 500.0        # mEVP velocity relaxation parameter
    # --- Multi-category ice ---
    n_categories: int = 1           # 1=single-category (backward compat), 5=CICE ITD
    # --- Tracer transport ---
    transport: str = "none"         # "none" or "advect"
    # PPM transport is monotone only when |u·dt/dx| ≤ 1.  Default 1
    # substep covers the typical sea-ice regime (u ~ 0.1 m/s, dx ~
    # 50 km, dt ~ 1 h → C ~ 0.007).  Raise for storm / fine-grid
    # conditions where the Courant number can exceed 1.
    transport_subcycles: int = 1
    # --- ITD remap scheme ---
    # "simple" preserves legacy behaviour (volume-conserving local rescale).
    # "lipscomb2001" uses the piecewise-linear g(h) remapping (Lipscomb 2001).
    itd_remap: str = "simple"
    # --- New-physics modules (each gated off by default) ---
    snow: SnowConfig = SnowConfig()
    brine: BrineConfig = BrineConfig()
    ridging: RidgingConfig = RidgingConfig()
    ponds: MeltPondConfig = MeltPondConfig()
    # --- Shortwave / albedo scheme ---
    # "constant"            → uniform ``albedo_ice``
    # "maykut_untersteiner" → α(T_sfc, h_ice) thin-ice ramp
    # "delta_eddington"     → Briegleb & Light 2007 two-band albedo with
    #                         snow / pond modifications + interior SW
    #                         penetration coefficient ``i0_vis``.
    shortwave_scheme: str = "constant"
    # SW transmittance through ice+snow to the ocean for the CONSTANT
    # shortwave scheme (fraction of INCIDENT sw_down; bounded by the
    # non-reflected column input).  Debited from the ice surface-absorbed SW
    # and delivered to the ocean via the existing sw_penetrated ->
    # ocean_heat_extraction channel, closing the energy budget the old
    # ocean-side A*tau*swd surrogate left open (codex).  0.0 = bit-identical
    # legacy (no penetration); the OMIP runner passes --ice-thermo-sw-trans.
    # delta_eddington computes its own transmittance and ignores this.
    # APPENDED at the tail (after every pre-existing field) so positional
    # SeaIceConfig(...) constructors keep their meaning (codex L1-r1 #3).
    sw_transmittance_const: float = 0.0
    # Lead / open-water ice formation source (new-physics path only):
    #  * "ice_skin" (legacy): lead ice grows from the ICE-skin atmospheric
    #    deficit max(-Q_sfc, 0) x (1-A), gated on SST <= T_freeze_ocean; its
    #    latent heat is returned to the ocean, too.  The amount is not tied to
    #    the open water's own heat loss, so nothing holds the ocean at the
    #    freezing point.  Until #3504 the ocean was DEBITED the latent heat
    #    (2 L_f per kg lost): on both OMIP grids the polar top cell reached
    #    -3 C (min -8 C) by day 105 (measured 2026-09-02, with that defect).
    #  * "nemo_qlead": NEMO SI3 lead heat budget (icesbc.F90:357-405).
    #    zqld = (1-A)*q_open*dt is the open-water cooling; zqfr = rho0*cp*
    #    dz_top*(Tf-SST) the energy that brings the top cell to freezing;
    #    qlead = min(0, zqld - zqfr) forms ice, and its latent heat is
    #    RETURNED to the ocean (extraction -L_f*rho_i*dV/dt), so the ocean
    #    cools at most to Tf and a supercooled cell (zqfr > 0) freezes back
    #    to Tf (frazil).  Needs q_open_top + ocean_dz_top_m from the
    #    caller (step_sea_ice kwargs); run_omip.py and run_omip_core2.py pass
    #    them.  All thermodynamics (slab, legacy dynamic, new physics).
    lead_freeze_source: str = "ice_skin"
    # Ocean-to-ice basal sensible heat flux (new-physics path only):
    #  * "constant" (default, unchanged): ocean_heat_transfer_coeff*max(SST-Tf,0).
    #  * "nemo_ustar": NEMO SI3 icesbc.F90:327-386, rho0*rcp*zch*u_star*(SST-Tf)
    #    with u_star^2 = drag_ocean*|u_ice-u_oce|^2 (|tau|/rho0 when
    #    dynamics="none"), capped so the top cell cannot cool below Tf within
    #    one ice step.  Needs ocean_dz_top_m (step_sea_ice kwarg).
    ocean_heat_flux_scheme: str = "constant"
    # NEMO zch, ocean-ice heat transfer coefficient (icesbc.F90:321 PARAMETER).
    ocean_heat_ch_nemo: float = constants.ice_ocean_heat_transfer_nemo
    # Layered SI3 is an option inside this existing model.
    # ORDER, decided at the 2026-09-25 merge: both sides appended fields at
    # the tail claiming to preserve positional SeaIceConfig constructors, and
    # only one of the two claims can survive.  main's lead_freeze_source keeps
    # its own index (immediately after sw_transmittance_const) because main is
    # the shared tree; the four fidelity-lane fields below move one place
    # later.  No positional SeaIceConfig(...) call exists anywhere in the
    # tree -- every call site is keyword-only -- so nothing is broken either
    # way, and this comment replaces two claims that could not both be true.
    thermo_scheme: str = "zero_layer"
    si3: SI3ThermoConfig = SI3ThermoConfig()
    si3_switches: SI3SwitchConfig = SI3SwitchConfig()
    ice_constants: IceConstantsConfig = IceConstantsConfig()
    # NEMO distinguishes the Dalton (Ce) and Stanton (Ch) coefficients even
    # when ORCA1 makes them equal.
    Ce_ice: float = constants.bulk_transfer_ice_default
    # Large-Yeager (bulk_scheme="large_yeager", AeroBulk TURB_NCAR) RULE 5
    # smooth-switch widths (#2241): in-loop neutral Stanton switch half-width
    # in zeta_u, first-guess switch half-width in dthv [K], 33 m/s drag-cutoff
    # band [m/s]; 0.0 = AeroBulk's hard switch.  Read only by that scheme.
    large_yeager_neutral_width: float = NCAR_NEUTRAL_WIDTH
    large_yeager_dthv_width: float = NCAR_DTHV_WIDTH
    large_yeager_cd_cutoff_width: float = NCAR_CD_CUTOFF_WIDTH
    # Optional ORCA2 5-category 10+5-layer SI3 state configuration (`thermo_scheme='si3_orca2_o1'`).
    si3_orca2: SI3ORCA2StateConfig | None = None
    # Select CORE-II's exact precipitation closure (pond runoff, untracked
    # snowfall, and the post-thermo cover reported to the coupler).  Disable
    # only in a NEMO-comparison config that requires the legacy paths.
    core2_precipitation_closure: bool = True
    # Frozen O17 full-deck composition card.  Kept opaque here to avoid a
    # config -> dynamics -> config import cycle; the dispatcher checks its
    # concrete SI3O17Card contract before use.
    si3_o17: object | None = None
    # Unstable-regime (zeta<0) MOST form, chosen independently of
    # stability_scheme: "native" (default, byte-identical: each bulk path's own
    # form) | "businger_dyer" | "coare3".  Unknown -> ValueError at dispatch.
    unstable_scheme: str = "native"
    # MOST smooth cap on |zeta| (RULE 5; 0 = hard clip at +-10) and the GFS
    # unstable smooth-join width (0 = the exact GFS step); bulk_flux constants.
    most_zeta_cap_width: float = MOST_ZETA_CAP_WIDTH
    gfs_unstable_join_width: float = GFS_UNSTABLE_JOIN_WIDTH


from legoesm.ice.si3_orca2_state import SI3ORCA2StateConfig  # noqa: E402,F401


def _validate_si3_orca2_o1_config(config: "SeaIceConfig") -> None:
    """Validate rung-O1 ORCA2 SI3 configuration (`thermo_scheme='si3_orca2_o1'`)."""
    if config.thermo_scheme not in {"si3_orca2_o1", "si3_orca2_o2"}:
        return
    if config.thermo_scheme == "si3_orca2_o2" and config.si3_orca2 is None:
        raise ValueError(
            "thermo_scheme='si3_orca2_o2' requires an explicit "
            "SI3ORCA2StateConfig; O2 does not infer deck values"
        )
    orca2_cfg = (
        config.si3_orca2
        if config.si3_orca2 is not None
        else SI3ORCA2StateConfig()
    )
    if not isinstance(orca2_cfg, SI3ORCA2StateConfig):
        raise ValueError(
            "thermo_scheme='si3_orca2_o1' requires config.si3_orca2 to be "
            "SI3ORCA2StateConfig or None"
        )
    if (
        config.ice_constants != NEMO_SI3_CONSTANTS_CONFIG
        or orca2_cfg.ice_constants != NEMO_SI3_CONSTANTS_CONFIG
    ):
        raise ValueError(
            "thermo_scheme='si3_orca2_o1' requires the NEMO 5.0.2 phycst/EOS "
            "constant set on both SeaIceConfig.ice_constants and "
            "SI3ORCA2StateConfig.ice_constants"
        )
    conflicts = []
    if config.thermo_scheme == "si3_orca2_o1" and (
        orca2_cfg.ln_icedyn or orca2_cfg.ln_icethd
    ):
        conflicts.append(
            "ln_icedyn and ln_icethd must both be False at rung O1 "
            "(icestp.F90:167,199; active dynamics/thermo enter at rungs O4-O16 and O17/C0-C4)"
        )
    if (
        config.thermo_scheme == "si3_orca2_o2"
        and orca2_cfg.ln_icedyn
        and config.si3_o17 is None
    ):
        conflicts.append(
            "ln_icedyn must be False on the O2/O15/O16 state-and-finalization entry"
        )
    if config.dynamics != "none" or config.transport != "none":
        conflicts.append("dynamics and transport must both be 'none' at rung O1")
    if conflicts:
        raise ValueError("invalid SI3 ORCA2 O1 identity: " + "; ".join(conflicts))


def build_si3_orca2_o1_config(
    si3_orca2: SI3ORCA2StateConfig | None = None,
) -> SeaIceConfig:
    """Return the rung-O1 ORCA2 SI3 state/restart/aggregation `SeaIceConfig`."""
    cfg = si3_orca2 if si3_orca2 is not None else SI3ORCA2StateConfig()
    return SeaIceConfig(
        thermo_scheme="si3_orca2_o1",
        si3_switches=SI3_HARD_SWITCHES,
        ice_constants=cfg.ice_constants,
        si3_orca2=cfg,
    )


def build_si3_orca2_o2_config(
    si3_orca2: SI3ORCA2StateConfig,
) -> SeaIceConfig:
    """Return the rung-O2 ORCA2 SI3 scalar initial state + SSH `SeaIceConfig`."""
    if not isinstance(si3_orca2, SI3ORCA2StateConfig):
        raise TypeError("O2 requires an explicit SI3ORCA2StateConfig")
    cfg = si3_orca2
    return SeaIceConfig(
        thermo_scheme="si3_orca2_o2",
        si3_switches=SI3_HARD_SWITCHES,
        ice_constants=cfg.ice_constants,
        si3_orca2=cfg,
    )


def build_si3_orca2_o17_config(card: object) -> SeaIceConfig:
    """Return the frozen full-production O17 config; no selector is inferred."""
    from legoesm.ice.si3_o17 import SI3O17Card

    if not isinstance(card, SI3O17Card):
        raise TypeError("O17 requires an explicit SI3O17Card")
    if card.core2_precipitation_closure is not False:
        raise ValueError("O17 freezes core2_precipitation_closure=False")
    cfg = SeaIceConfig(
        dynamics="none",
        transport="none",
        thermo_scheme="si3_orca2_o2",
        si3_switches=card.surface.switches,  # one source: the step computes with card.surface
        ice_constants=card.constants,
        si3_orca2=card.state,
        core2_precipitation_closure=False,
        si3_o17=card,
    )
    _validate_si3_orca2_o1_config(cfg)
    return cfg


class SI3LateralMeltConfig(NamedTuple):
    """Resolved ``&namthd_da`` values read by ``ice_thd_da``."""

    rn_beta: float
    rn_dmin: float


_SI3_NAMELIST_ICE_REF_DEFAULTS = {
    # NEMO 5.0.2 cfgs/SHARED/namelist_ice_ref:179,183.
    "namthd_da": SI3LateralMeltConfig(rn_beta=1.0, rn_dmin=8.0),
}


class SI3PondConfig(NamedTuple):
    """``&namthd_pnd`` values read by ``ice_thd_pnd`` (``namelist_ice_ref:223-227``); no defaults."""

    rn_himin: float
    rn_apnd_min: float
    rn_apnd_max: float
    rn_pnd_flush: float
    ln_pnd_lids: bool


def _validate_si3_lev_pond_config(config: "SeaIceConfig") -> None:
    """Reject combining ``ponds.scheme='si3_lev'`` with stages that do not yet carry ``a_ip, v_ip[, v_il]`` (``pond_area, pond_depth[, h_il]``) as NEMO does."""
    if not config.ponds.enabled:
        if config.ponds.scheme != "cesm":
            raise ValueError(
                "config.ponds.scheme must be 'cesm' when config.ponds.enabled is False"
            )
        return
    if config.ponds.scheme not in ("cesm", "si3_lev"):
        raise ValueError(
            f"Unknown MeltPondConfig.scheme={config.ponds.scheme!r}; expected 'cesm' or 'si3_lev'"
        )
    if config.ponds.scheme == "cesm":
        if config.ponds.namthd_pnd is not None:
            raise ValueError(
                "step_ponds(scheme='cesm') does not accept namthd_pnd; "
                "set MeltPondConfig.scheme='si3_lev'"
            )
        return
    if not isinstance(config.ponds.namthd_pnd, SI3PondConfig):
        raise ValueError(
            "step_ponds(scheme='si3_lev') requires MeltPondConfig.namthd_pnd "
            "to be an explicit SI3PondConfig; no defaults"
        )
    if config.itd_remap not in ("simple", "lipscomb2001", "none"):
        raise ValueError(
            f"Unknown config.itd_remap={config.itd_remap!r}; expected "
            "'simple', 'lipscomb2001', or 'none'."
        )
    pnd_qty = (
        "a_ip, v_ip, v_il (pond_area, pond_depth, h_il)"
        if config.ponds.namthd_pnd.ln_pnd_lids
        else "a_ip, v_ip (pond_area, pond_depth)"
    )
    missing_stages: list[str] = []
    if config.dynamics != "none" or config.transport != "none":
        missing_stages.append(
            f"advection (dynamics={config.dynamics!r}, transport={config.transport!r}; "
            f"does not carry {pnd_qty} as NEMO rung O4 Prather advection ice_dyn_adv_pra does)"
        )
    if config.n_categories > 1 and config.itd_remap != "none":
        if config.itd_remap != "lipscomb2001":
            missing_stages.append(
                f"ITD remap (itd_remap={config.itd_remap!r}; does not carry {pnd_qty} as NEMO rung O13 ice_itd_rem does)"
            )
        elif config.si3_orca2 is None:
            missing_stages.append(
                "exact O13 ITD remap (requires explicit config.si3_orca2 for "
                "jpl/nn_icesal/HFN bounds; deck values are not inferred)"
            )
    elif config.n_categories == 1 and config.itd_remap == "lipscomb2001":
        missing_stages.append(
            f"ITD remap (itd_remap={config.itd_remap!r}; does not carry {pnd_qty} as NEMO rung O13 ice_itd_rem does)"
        )
    if config.ridging.enabled:
        missing_stages.append(
            f"ridging (ridging.enabled=True; does not carry {pnd_qty} as NEMO rung O6 ice_dyn_rdgrft does)"
        )
    if missing_stages:
        raise ValueError(
            f"MeltPondConfig(scheme='si3_lev', ln_pnd_lids={config.ponds.namthd_pnd.ln_pnd_lids}) "
            f"cannot be combined with stages that do not yet carry {pnd_qty} as NEMO does; "
            "missing stage(s): " + "; ".join(missing_stages) + ". Run thermodynamics-only O12 "
            "composition (dynamics='none', transport='none', ridging.enabled=False, and "
            f"itd_remap='none' when n_categories > 1) until rungs O4/O6/O13 carry {pnd_qty}."
        )
