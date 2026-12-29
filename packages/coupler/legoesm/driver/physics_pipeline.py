"""Physics pipeline for the composable model driver.

Wraps radiation, convection, microphysics, and boundary-layer exchange
into a single callable that replaces the inline physics step in run_amip.py.

The pipeline is **grid-agnostic**: all flattening/unflattening between
native grid layout and ``(ncol, nlev)`` column format is handled by a
``ColumnAdapter`` (see ``grid_adapters.py``).  Scheme selection is
**registry-driven**: see ``kernel_registry.py``.
"""
from __future__ import annotations

import logging
import math

import jax
import jax.numpy as jnp

# Phase-2 prescribed radiative surface BC thresholds
# (PhysicsPipeline.compute_radiation_core).
_PRESCRIBED_LW_UP_FLOOR_W_M2 = 1.0e-6  # coeff-ok: numerical floor keeping (LW_up/sigma_sb)**0.25 finite/real for near-zero (polar-night, thick-ice) upwelling LW; not a tuned physical coefficient
# Minimum downwelling SW for the SW_up/SW_down albedo ratio to be meaningful;
# below it (night side / polar winter) the ratio is 0/0 noise and the run
# keeps its own albedo (after the coupler overrides).
_PRESCRIBED_ALBEDO_MIN_SW_DOWN_W_M2 = 1.0  # coeff-ok: owner-confirmed dark-sky threshold

logger = logging.getLogger(__name__)

# Visible share of surface solar irradiance, for collapsing a canopy's two
# band albedos into the one broadband number radiation asks for.  ~0.43 of
# surface shortwave falls below 0.7 um in a clear-sky standard atmosphere
# (the PAR fraction the land schemes already assume); the remainder is NIR.
_VIS_FRAC_SOLAR = 0.43
# Guards 1/(1-albedo) as albedo -> 1 when undoing the albedo to recover
# downwelling shortwave from the net.
_ALBEDO_TO_ONE_FLOOR = 1.0e-3

from legoesm import constants
from legoesm.thermo import saturation_specific_humidity
from legoesm.forcing.surface_utils import (
    blend_surface_property,
    blend_surface_temperature,
    blended_surface_albedo,
)
from legoesm.core.bulk_flux import SURFACE_FLUX_WIDTH_DEFAULTS
from legoesm.core.grid_adapters import SingleColumnGrid, make_adapter
from legoesm.core.physics_output import PhysicsOutput  # shared tendency pytree (moved to core)
from legoesm.core.tracers import THOMPSON_AEROSOL_SCHEME
from legoesm.grids.protocol import mean_grid_spacing_m


def _pin_carry_dtype(updated, carry_in):
    """Pin an updated stateful-physics carry to its input dtype.

    Keeps the per-step carry dtype-stable (lax.scan requirement and the
    issue-#413 feed-back contract).  ``carry_in is None`` (fresh seed by
    the pipeline's warm-start fallback) leaves the update unpinned — the
    fallback seeds at the column dtype, which is then the stable dtype.
    """
    if updated is None or carry_in is None:
        return updated
    if updated.dtype != carry_in.dtype:
        return updated.astype(carry_in.dtype)
    return updated


# Land-tile roughness length [m] when the experiment does not set one.  Named
# so ``resolve_tiled_surface_configs`` and the pipeline cannot drift apart
# (#1320: a probe guessed this number and the guess was wrong).
_DEFAULT_SURFACE_Z0_LAND = 0.1


def _heights_from_sigma(T_col, p_half_col):
    """Function-scope import wrapper (core must not import atmosphere at
    module scope; see the cross-package import rule)."""
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
    return compute_heights_from_sigma(T_col, p_half_col)


def _lowest_level_height(z_full_col, z_half_col):
    """Lowest full level's height above the LOCAL surface [m], or None.

    The subtraction is an identity where the surface interface is already
    zero, and it is what keeps a column over a mountain from being handed its
    absolute altitude as a surface-layer reference height.
    """
    if z_full_col is None or z_half_col is None:
        return None
    return z_full_col[:, -1] - z_half_col[:, -1]


class PhysicsPipeline:
    """Encapsulates the full physics pipeline for operator-split stepping.

    Combines radiation, convection, microphysics, and boundary-layer
    exchange into a single JIT-compiled function.  Manages radiation
    sub-cycling (held tendencies) internally.

    All grid-specific flattening is delegated to a ``ColumnAdapter``,
    and all scheme selection is resolved at build time via the kernel
    registries — the hot path contains no ``if/elif`` dispatch.

    Parameters
    ----------
    adapter : ColumnAdapter
        Grid-agnostic column adapter for reshape operations.
    sigma_full : jax.Array
        Sigma at full levels, shape (nlev,).
    sigma_half : jax.Array
        Sigma at half levels, shape (nlev+1,).
    dsigma : jax.Array
        Layer thickness in sigma, shape (nlev,).
    convection_fn : callable
        Resolved convection kernel (column-format in/out).
    convection_config : object
        Configuration NamedTuple for the convection kernel.
    radiation_fn : callable
        JIT-compiled radiation function (column-format in/out).
    T_ice : float
        Sea-ice temperature [K].
    C_H : float
        Sensible heat exchange coefficient.
    C_E : float
        Latent heat exchange coefficient.
    albedo_ice : float
        Sea-ice albedo.
    albedo_ocean : float
        Ocean albedo.
    emissivity_ice : float
        Sea-ice emissivity.
    emissivity_ocean : float
        Ocean emissivity.
    micro_fn : callable or None
        Microphysics function.
    micro_config : object or None
        Microphysics backend config.
    dynamic_albedo : bool
        Use temperature/zenith-dependent albedo.
    """

    def __init__(
        self,
        adapter,
        sigma_full,
        sigma_half,
        dsigma,
        sigma_coord,
        convection_fn,
        convection_config,
        radiation_fn,
        T_ice=constants.T_freeze_ocean,
        C_H=None,
        C_E=None,
        albedo_ice=0.65,
        albedo_ocean=0.06,
        emissivity_ice=constants.emissivity_ice,
        emissivity_ocean=constants.emissivity_ocean,
        emissivity_land=constants.emissivity_land,
        C_land=2.0e5,
        micro_fn=None,
        micro_config=None,
        dynamic_albedo=False,
        diurnal_cycle=False,
        turbulence_fn=None,
        turbulence_config=None,
        gwd_fn=None,
        gwd_config=None,
        physics_parameterization=None,
        column_mesh=None,
        co2_ppmv=None,
        surface_bulk_scheme="constant",
    ):
        self.adapter = adapter
        self.surface_bulk_scheme = surface_bulk_scheme
        # The run's fixed CO2 [ppmv] (radiation's, when no GHG file drives it);
        # the land canopy reads the same value (land_co2_ppmv).
        self.co2_ppmv = co2_ppmv
        self.sigma_full = sigma_full
        self.sigma_half = sigma_half
        self.dsigma = dsigma
        self.sigma_coord = sigma_coord
        self.convection_fn = convection_fn
        self.convection_config = convection_config
        self.radiation_fn = radiation_fn
        self.T_ice = T_ice
        # Resolve the surface exchange coefficients to the canonical
        # ``ExperimentConfig`` defaults when not supplied, so the single
        # source of truth lives in the config schema (the sole caller
        # ``build_physics_pipeline`` always passes explicit values).
        if C_H is None or C_E is None:
            from legoesm.driver.config import ExperimentConfig
            _defaults = ExperimentConfig._field_defaults
            if C_H is None:
                C_H = _defaults["C_H"]
            if C_E is None:
                C_E = _defaults["C_E"]
        self.C_H = C_H
        self.C_E = C_E
        self.albedo_ice = albedo_ice
        self.albedo_ocean = albedo_ocean
        self.emissivity_ice = emissivity_ice
        self.emissivity_ocean = emissivity_ocean
        self.emissivity_land = emissivity_land
        # Slab-land heat capacity [J/m^2/K] — effective for a ~0.15 m
        # active soil layer (rho*c ~ 1.4e6 J/m^3/K).  Updated once per
        # radiation call via a semi-implicit surface energy balance.
        self.C_land = C_land
        # Land surface fields — None disables the land tile entirely
        # (pure ocean/ice surface).  Set post-construction by the driver:
        #   f_land      : (..., ) land fraction in [0, 1]
        #   albedo_land : (..., ) land surface albedo
        # rad_update_steps is the radiation sub-cycle cadence; the slab
        # land steps by ``rad_update_steps * dt`` each radiation call.
        self.f_land = None
        self.icon_mtnmask = None
        # True only when the driver has checked that the run has NO land
        # anywhere; then McFarlane gets an explicit zero land fraction.  A
        # pipeline the driver never marked (built elsewhere, e.g. the lat-band
        # SPMD band pipeline) keeps passing None, which McFarlane refuses.
        self.run_has_no_land = False
        self.albedo_land = None
        self.rad_update_steps = 1
        # Optional MULTILAYER (Richards) land tile.  When ``land_ml_cfg`` is set the
        # differentiable forward advances a MultiLayerLandState (carried in
        # SegmentCarry.land_ml) in place of the scalar-T_land slab, supplying the land
        # surface temperature and albedo for the blend.  All None ⇒ slab path.
        self.land_ml_cfg = None        # MultiLayerLandConfig
        self.land_ml_params = None     # LandSurfaceParams (per land column)
        self.land_ml_lat = None        # (ncol,) latitude [rad], column order
        # (theta_top, doy, year) -> (land_params, lai) per-step rebuild of the
        # two-leaf canopy params (MPAS lane); None = params fixed at setup.
        self.land_ml_params_update = None
        self.land_ml_params_update_factory = None   # () -> the above, lazily
        self.land_ml_doy = 0.0
        self.land_ml_u_min = 1.0
        # CONCRETE dynamics timestep [s] for the CLM-ML canopy's static sub-step
        # count (the segment passes dt as a tracer; set at driver setup). None ⇒
        # use the traced dt (simple_seb / two_leaf, byte-identical).
        self.land_ml_dt = None
        # Optional PRESCRIBED carbon state (fixed leaf carbon -> fixed LAI) for the
        # multilayer tile.  None (default) ⇒ no carbon coupling (Jarvis stomata /
        # byte-identical).  When set (+ land_ml_cfg.stomata.enabled +
        # carbon="differland") the Farquhar photosynthesis-stomata path activates,
        # making Vc_max25 / g1 / LCMA affect the surface flux — i.e. TRAINABLE in the
        # coupled calibration — without paying a multi-decade carbon-pool spin-up.
        self.land_ml_carbon = None     # CarbonState (prescribed) or None
        # CLM-ML canopy: concrete per-column GridInfo tuple (structural ints
        # ncan/ntop/nbot per column) extracted from the warm-started canopy at
        # driver setup and threaded into the jitted step so the CLM-ML forward runs
        # traceably over ncol>1 (S2).  None ⇒ not a CLM-ML run (byte-identical for
        # simple_seb / two_leaf, which pass it straight through as None).
        self.clm_ml_grid_info = None
        # Per-column CLM PFT (concrete (ncol,) int array) for mixed-PFT columns;
        # set in model_driver._setup_multilayer_land from the surface map's dominant
        # PFT when CLMMLCanopyConfig.use_surfdata_pft. None => single pft_clm.
        self.clm_ml_pft_per_col = None
        # When True, T_land is stepped each radiation call (full slab-land
        # tile, --land-mask-file path).  When False, T_land is carried but
        # NOT updated — the land albedo/T_sfc blend still applies (passive
        # mode, --topography path with no explicit land IC).
        self.slab_land_active = False
        # Flux law the slab SEB debits at the land-air interface (set by
        # ``build_physics_pipeline`` from ExperimentConfig.land_interface_flux).
        # "legacy_dual" (default, byte-identical) keeps the slab's own
        # constant-C_H/C_E no-stability bulk law; "unified" debits the SAME
        # surface-layer law the atmosphere's turbulence scheme applies (see
        # ``_step_slab_land``).
        self.land_interface_flux = "legacy_dual"
        # Tiled (mosaic) surface fluxes: when True, the turbulent surface
        # fluxes are computed SEPARATELY per surface tile (ocean / sea-ice /
        # land) — the ocean bulk scheme (e.g. COARE3) on the ocean tile and
        # the fixed-roughness land Monin-Obukhov scheme ("most") on the land
        # tile — then area-weighted, instead of applying one scheme to the
        # blended surface temperature (which runs the ocean scheme over
        # land, the bm_v3 blowup).  Set post-construction by the driver from
        # ExperimentConfig.surface_tiled.  ``surface_z0_land`` is the land
        # roughness length [m] used by the land tile's MOST scheme.
        self.surface_tiled = False
        self.surface_z0_land = _DEFAULT_SURFACE_Z0_LAND
        # Prognostic soil-water bucket (Manabe 1969) for the slab-land tile.
        # When True, the land evaporation efficiency beta = beta_min +
        # (1-beta_min)*clip(W/W_max, 0, 1) (the SAME formula as
        # legoesm.land.slab_land) limits land latent heat by soil wetness,
        # instead of evaporating at the saturated (swamp) rate everywhere.
        # ``w_land`` (soil water [kg/m^2]) is a prognostic carry threaded like
        # ``T_land``.  Set post-construction by the driver from
        # ExperimentConfig.  All no-ops (beta=1, byte-identical to the
        # wet-surface path) when ``land_soil_bucket`` is False.
        self.land_soil_bucket = False
        self.land_bucket_w_max = 150.0     # bucket capacity [kg/m^2]
        self.land_beta_min = 0.1           # min moisture availability (dry soil)
        self.land_bucket_w_init_frac = 0.5  # initial fill fraction of W_max
        # Bucket runoff partition (Green-Ampt infiltration excess + saturation
        # excess), shared with legoesm.land.slab_land via partition_bucket_runoff.
        # Set post-construction by the driver from ExperimentConfig.
        self.land_K_infiltration = 1.0e-5    # saturated infiltration capacity [m/s]
        self.land_infil_suction_boost = 2.0  # Green-Ampt suction enhancement [-]
        self.land_infiltration_excess = True  # enable Hortonian infiltration excess
        # ``land_stomatal_beta``: route the soil-water availability through the
        # SHARED land stomatal model (Jarvis 1976) instead of the bare bucket
        # ramp — the soil beta becomes ``min(beta_soil, beta_canopy)`` where
        # the canopy term closes stomata in low light / high VPD (Pierre's
        # steer: use the existing stomatal soil-water limitation, not a
        # parallel bucket).  ``stomata_config`` (a land ``StomataConfig``) is
        # set by the driver when enabled.  Off → soil-only beta (the prior
        # bucket path, byte-identical).  Requires ``land_soil_bucket`` (the
        # bucket supplies ``beta_soil``).
        self.land_stomatal_beta = False
        self.stomata_config = None
        # Prognostic snow + snow-albedo feedback on the slab-land tile.  ``snow``
        # (SWE [kg/m^2]) + ``snow_age`` [s] are prognostic carries threaded like
        # ``w_land``; when ``snow_albedo_feedback`` is on the land albedo is
        # brightened by the snow cover (``legoesm.surface_albedo.land_albedo``).
        # Set by the driver from ExperimentConfig.  Off → static vegetation
        # albedo (byte-identical).
        self.snow_albedo_feedback = False
        from legoesm.surface_albedo import LandAlbedoConfig
        self.land_albedo_config = LandAlbedoConfig()
        self.micro_fn = micro_fn
        self.option_tracers = ()  # set by build_physics_pipeline
        self.needs_host_omega = False  # as well: the microphysics reads the dycore's omega
        self.micro_config = micro_config
        # ``dynamic_albedo``: zenith-angle-dependent ocean albedo
        # (Briegleb 1992 via ``legoesm.surface_albedo.ocean_albedo``)
        # applied in ``compute_radiation_core`` before the sea-ice/land
        # blends.  ``diurnal_cycle`` selects instantaneous cos(SZA) vs
        # the daytime-effective daily-mean cosine — matching the zenith
        # convention the radiation solver itself uses.
        self.dynamic_albedo = dynamic_albedo
        # ``dynamic_albedo`` with the rrtmgp solver: CESM2.1 open-ocean albedo
        # split (cime5.6.47 seq_flux_mct.F90 L881-894), as on the MPAS lane --
        # DIFFUSE 0.06, DIRECT = the zenith curve at the radiation call's own
        # cosine.  Set by ``build_physics_pipeline``; False keeps the single
        # zenith albedo above on both beams (gray, direct constructions).
        self.cesm_ocean_albedo = False
        # True when ``radiation_fn`` is the rrtmgp solver (set by
        # ``build_physics_pipeline``): the only consumer of the cloud droplet
        # radius, as the MPAS physics_fn gates its CCN radiation path.
        self.rrtmgp_radiation = False
        # Realistic Earth orbit (Berger 1978) for AMIP-II/CMIP insolation;
        # None ⇒ circular orbit.  Set by ``build_physics_pipeline`` from
        # ``ExperimentConfig.orbital_insolation``; used by the radiation
        # builders (closed over ``config``) and the diagnostics below.
        self.orbit = None
        self.diurnal_cycle = diurnal_cycle
        self.turbulence_fn = turbulence_fn
        self.turbulence_config = turbulence_config
        self.gwd_fn = gwd_fn
        self.gwd_config = gwd_config
        self.physics_parameterization = physics_parameterization
        # Issue #273 follow-up: optional column-shard mesh for the
        # per-column radiation kernel.  When supplied, the column-format
        # arrays passed into ``self.radiation_fn`` are placed on the
        # mesh's ``'col'`` axis so radiation executes distributed
        # without changing the JIT'd radiation kernel itself.
        # ``None`` (default) preserves bit-exact single-mesh behavior.
        self.column_mesh = column_mesh
        self._cloud_scheme = "none"  # set by build_physics_pipeline
        self.icon_koe_config = None
        # Clear-sky diagnostic (#843): static Python bool set by
        # build_physics_pipeline from config.output.clear_sky_diag.  When True,
        # the compiled segment runs a SECOND clouds-off compute_radiation_core
        # pass to produce CMOR rsutcs/rlutcs; when False (default) every
        # clear-sky code path is a byte-identical no-op.
        self._clear_sky_diag = False  # set by build_physics_pipeline (#843)
        # Per-process column budget ledger (core.process_ledger):
        # static Python bool set by build_physics_pipeline from
        # config.output.budget_ledger.  When True, physics_step_no_rad
        # attributes its column water/dry-enthalpy tendency rates per
        # operator and returns them on PhysicsOutput.budget_ledger; when
        # False (default) every ledger code path is a byte-identical no-op
        # (feature-gating exception: Python ``if``, never jnp.where).
        self.budget_ledger = False  # set by build_physics_pipeline
        # Cell areas weighting the ledger's global means (None = one column).
        self._ledger_area = None
        # condensate-MASS species (the microphysics scheme's declaration;
        # P3's q_s/q_g carry rime mass inside q_i / rime volume)
        self._condensate_mass = ("q_c", "q_r", "q_i", "q_s", "q_g")
        # grid-cell area [m^2] for Sundqvist's GFS ice-autoconversion blend
        # (set by the builder; None on grids without one -> Sundqvist raises)
        self.grid_area = None
        # Opt-in convective cumulus cloud-fraction source (set by
        # build_physics_pipeline from ExperimentConfig.convective_cloud).
        # When True, compute_radiation_core feeds the lagged convective precip
        # to the cloud diagnosis so the convecting tropics get radiative cloud.
        self._cloud_convective = False
        # Optional cloud-tuning overrides (None => CloudConfig default =>
        # byte-identical); set by build_physics_pipeline from ExperimentConfig.
        self._cloud_rh_crit = None
        self._cloud_q_c_diagnostic = None
        self._cloud_conv_cloud_coeff = None
        self._cloud_conv_cloud_max = None
        self._cloud_conv_cloud_condensate = None
        self._cloud_Nc_default = None
        self._cloud_inhomogeneity_factor = None
        self._cloud_optics_inhomogeneity = None
        self._cloud_partial_coverage_optics = None
        self._cloud_vertical_overlap_optics = None
        self._cloud_n_subcolumns = None
        self._cloud_fsd = None
        self._cloud_p_xr = None
        self._cloud_alpha_xr = None
        self._cloud_diagnostic_condensate_scheme = None
        self._cloud_adiabatic_lwc_rate = None
        self._cloud_saturation_scheme = None
        self._cloud_r_eff_scheme = None
        self._cloud_icon_reff_hard_limit = None
        self._cloud_cover_condensate_q_ref = None
        # Convection scheme name + grid/vertical-coordinate objects for
        # grid-operator-backed convection inputs (moisture convergence,
        # resolved w, CMT winds).  Set by build_physics_pipeline; with
        # the defaults the profile-prognostic input plumbing is inert
        # (consuming schemes engage their built-in proxies).
        self._conv_scheme = "none"
        self._grid = None
        self._sigma_coord = None
        # Stateful-physics carry plumbing (issue #413).  Set by
        # build_physics_pipeline from the experiment config; the
        # defaults keep every carry slot inert (diagnostic schemes).
        # ``_turb_energy_field`` is the kernel keyword AND PhysicsState
        # slot ("tke" / "qke" / "icon_turb_state") from the shared traits;
        # ``_gwd_prognostic`` marks the spectral GWD scheme whose wave-
        # action spectrum threads through ``gwd_spectrum``.
        self._turb_energy_field = None
        self._gwd_prognostic = False
        # ``_gwd_orographic`` marks schemes (single or '+'-composite) whose
        # launch stress accepts the per-column ``h_topo_col``;
        # ``subgrid_topo_stddev`` is the grid-shaped SSO field the driver
        # attaches from ``subgrid_orography_path`` (and re-scatters under
        # MPI, like ``f_land``). None -> kernels use scalar config.h_topo.
        self._gwd_orographic = False
        # ``_gwd_takes_netdt`` marks the e3sm_cam CONVECTIVE (Beres) source:
        # the pipeline threads the convection scheme's heating as
        # ``netdt_col`` (E3SM TTEND_DP analogue); builder-set.
        self._gwd_takes_netdt = False
        # ``_gwd_takes_land_frac`` marks the single scheme (``e3sm_cam``)
        # whose kernel accepts ``land_frac_col`` for the E3SM driver-level
        # orographic landfrac scaling; the builder sets it from the config.
        self._gwd_takes_land_frac = False
        # ``_gwd_mcfarlane`` marks a scheme with a ``mcfarlane`` (CAM6
        # gw_oro) part: it takes the reference interfaces and land fraction.
        self._gwd_mcfarlane = False
        # ``_gwd_e3sm`` marks a scheme with an ``e3sm_cam`` part: it takes the
        # reference interfaces (E3SM pref_edge); builder-set.
        self._gwd_e3sm = False
        # ``_gwd_takes_frontgf`` marks the frontal (CM) e3sm_cam source on a
        # grid family with a frontogenesis producer (E3SM FRONTGF analogue,
        # gravity_wave_drag/frontogenesis.py); the pipeline then computes
        # frontgf per step from the pre-physics (u, v, T, p) fields.
        self._gwd_takes_frontgf = False
        # Offline Beres ``mfcc`` table (loaded once by the builder from
        # ``e3sm_cam_mfcc_table_path``); None -> the kernel's stand-in.
        self._gwd_mfcc_table = None
        self.subgrid_topo_stddev = None
        # Set for a stateless '+'-composite GWD (issue #834): the combined
        # executor returns a (GWDOutput, spectrum) tuple even with no stateful
        # part, so the pipeline must unpack it.
        self._gwd_composite = False

    def _blend_land(self, ocean_field, land_field):
        """Blend an ocean/ice surface field with a land field by ``f_land``.

        ``f_land`` broadcasts against the 2-D surface fields.  Only called
        when ``self.f_land is not None`` (the land tile is active).
        """
        return self.f_land * land_field + (1.0 - self.f_land) * ocean_field

    def static_surface_emissivity(self, sic, *, land_active):
        """Surface LW emissivity blend radiation emits with absent an override.

        Mirrors the ocean/ice (+ optional land) blend formed in
        ``compute_radiation_core`` so the coupled drivers can invert the held
        ``lw_net_sfc`` back to gross ``lw_down`` with the SAME emissivity field
        radiation actually used — not a constant ocean/ice approximation (which
        ignores the configured ``emissivity_*`` values and the land tile, biasing
        the reconstructed surface forcing).

        Parameters
        ----------
        sic : array
            Sea-ice concentration [0, 1].
        land_active : bool
            Whether the land tile contributes (``f_land`` set AND a land skin
            temperature present); matches ``compute_radiation_core``'s gate.
        """
        emissivity = blend_surface_property(
            sic, self.emissivity_ice, self.emissivity_ocean)
        if land_active and self.f_land is not None:
            emissivity = self._blend_land(emissivity, self.emissivity_land)
        return emissivity

    def static_surface_albedo(self, sic, *, land_active, lat=None, snow=None):
        """Surface SW albedo radiation uses absent a coupler override.

        The shortwave twin of :meth:`static_surface_emissivity`, and for the
        same reason: a coupled driver that holds only ``sw_net_sfc`` has to
        divide by ``1 - albedo`` to recover the gross ``sw_down`` it hands the
        surface, and it must divide by the albedo radiation actually USED.
        Deblending an ocean/ice-only albedo while ``compute_radiation_core``
        blended the land tile in loses ~36 W/m^2 over a land column at
        ``albedo_land = 0.20`` — silently, with a surface energy budget that
        does not close (#1556).

        Mirrors the ocean/ice (+ optional land, + snow brightening) blend
        formed in ``compute_radiation_core``.  ``lat``/``snow`` are optional in
        the signature but NOT optional in practice: omitted, the land term
        silently falls back to the bare vegetation albedo (via
        :meth:`_land_albedo_eff`'s own ``None`` guard), which under
        ``snow_albedo_feedback`` re-opens this defect over every snow-covered
        column.  Both coupled drivers pass ``lat`` and the ``snow`` carry (via
        ``snow_for_albedo_deblend``, which withholds it on ensembles, where it
        is member-shaped).

        That carry is the SEGMENT-END snow, so it is NOT the sample radiation
        brightened with — and it is AHEAD of it, not behind: radiation receives
        the snow at its refresh, then the physics step advances snow, and the
        carry is written after the segment.  Under radiation subcycling the
        held flux can be a refresh interval or more older still.  It is a small
        correction on a correction and shares the segment-boundary staleness of
        ``held_sw_net_sfc`` and ``_last_sfc_response``; the alternative,
        dropping snow entirely, is a first-order error over every snow-covered
        column.  The dynamic ``couple_surface_radiation`` path avoids the
        question by deblending with the EXACT per-segment override it handed
        radiation — one field per atmosphere segment, shared by every radiation
        refresh inside it, not a per-refresh snapshot.

        NOT the whole of that blend, and the gap is named rather than implied.
        ``compute_radiation_core`` has two further terms this cannot see, both
        matching the scope of the emissivity sibling (which likewise ignores
        the multilayer tile's per-column ``emissivity``):

          * ``dynamic_albedo`` — the zenith-dependent open-ocean albedo, which
            needs the radiation solver's own cos(SZA) and the diurnal/orbital
            state, none of which reach this call.
          * the multilayer land tile's per-column ``albedo_veg``, used in place
            of ``self.albedo_land`` whenever that tile is live.

        So under either of those this returns a CLOSE blend, not the identical
        one.  That is still strictly better than the ocean/ice-only expression
        it replaces — it fixes the first-order land term, which is the tens of
        W/m^2 — but a caller that needs the exact field should use the coupler's
        dynamic path: with ``couple_surface_radiation`` on, the driver deblends
        with ``_last_sfc_response.albedo``, the very field it fed radiation as
        ``sfc_albedo_override``.  That holds for every segment AFTER a surface
        response exists; the first segment (and any segment where the response
        is still missing) seeds the override from this method, so it is on the
        dynamic path too, just at the start of it.

        Parameters
        ----------
        sic : array
            Sea-ice concentration [0, 1].
        land_active : bool
            Whether the land tile contributes; matches
            ``compute_radiation_core``'s gate.
        lat, snow : array or None
            Latitude and snow water equivalent for the snow-albedo feedback.
            ``None`` ⇒ static vegetation albedo.

        Raises
        ------
        ValueError
            Via :func:`blended_surface_albedo`, when a land fraction is active
            with no land albedo — rather than silently reflecting the OCEAN
            albedo from every land column, which is the shape of the defect
            this method exists to prevent.
        """
        _land = self.f_land if land_active else None
        return blended_surface_albedo(
            sic, _land, self.albedo_ice, self.albedo_ocean,
            self._land_albedo_eff(lat, snow) if _land is not None else None,
        )

    def _land_surface_bulk(self, T_low, u_low, v_low, p_s):
        """Lowest-level air density [kg/m^3] and wind speed [m/s] for the
        land surface bulk fluxes.

        Shared by the slab-land SEB step and the soil-water bucket so the
        two use ONE consistent transfer estimate (no re-derived bulk
        formula).  ``1.0`` is the [m^2/s^2] wind-speed floor.
        """
        rho_low = self.sigma_coord.pressure_at_full(p_s)[..., -1] / (constants.R_d * T_low)
        wind_speed = jnp.sqrt(u_low ** 2 + v_low ** 2 + 1.0)
        return rho_low, wind_speed

    def _uses_jarvis_land_beta(self, w_land, T_land, sw_down_sfc, q_air, p_s):
        return (self.land_soil_bucket and w_land is not None
                and self.land_stomatal_beta and self.stomata_config is not None
                and T_land is not None and sw_down_sfc is not None
                and q_air is not None and p_s is not None)

    def _land_beta(self, w_land, T_land=None, sw_down_sfc=None,
                   q_air=None, p_s=None):
        """Soil-moisture evaporation efficiency ``beta`` in ``[beta_min, 1]``.

        ``beta_soil = beta_min + (1-beta_min)*clip(W/W_max, 0, 1)`` — the SAME
        Manabe bucket availability ramp as ``legoesm.land.slab_land`` (no
        re-derived hydrology).  Returns ``None`` (the caller treats it as
        ``beta = 1``, a wet/swamp surface) when the bucket is inactive or
        ``w_land`` is ``None``, so the slab-land path is byte-identical to
        the pre-bucket behaviour.

        When ``land_stomatal_beta`` is set AND the stomatal forcing
        (``T_land``, ``sw_down_sfc``, ``q_air``, ``p_s``) is supplied, the
        soil availability is routed through the SHARED land Jarvis (1976)
        stomatal model: ``beta = compute_stomatal_beta(jarvis_gs(...),
        beta_soil)`` = ``min(beta_soil, clip(gs/gs_ref))`` — REUSING
        ``legoesm.land.stomata`` (no re-derived conductance numerics,
        the same fallback path ``compute_effective_beta`` takes when the
        carbon state is unavailable).  ``gs`` closes the canopy term in low
        light (so ``beta -> 0`` at night) and high VPD.  Without the forcing
        (or when disabled) the soil-only ramp is returned unchanged.
        """
        if not self.land_soil_bucket or w_land is None:
            return None
        w_frac = jnp.clip(w_land / self.land_bucket_w_max, 0.0, 1.0)
        beta_soil = self.land_beta_min + (1.0 - self.land_beta_min) * w_frac
        if not self._uses_jarvis_land_beta(w_land, T_land, sw_down_sfc, q_air, p_s):
            return beta_soil
        # Shared Jarvis stomatal limitation (carbon state unavailable on the
        # AMIP slab path -> LAI=None -> min(beta_soil, beta_canopy)).
        from legoesm.land.stomata import (
            compute_stomatal_beta,
            jarvis_gs,
        )
        gs = jarvis_gs(T_land, sw_down_sfc, q_air, p_s, beta_soil,
                       self.stomata_config)
        return compute_stomatal_beta(gs, None, beta_soil, self.stomata_config)

    def _bucket_update(self, w_land, precip_total, beta_land,
                       T_land, T_low, q_air, u_low, v_low, p_s, dt):
        """Advance the Manabe (1969) soil-water bucket one physics step, adding the
        Green-Ampt-style infiltration-excess + saturation-excess runoff partition.

            infiltration = min(P, K_s*rho*(1 + B*(1 - W/W_max)))   (Hortonian cap)
            dW/dt = infiltration - E,   W in [0, W_max]
            runoff = (P - infiltration)  +  max(W - W_max, 0)/dt   (Hortonian + Dunne)

        ``P`` (``precip_total``) is total surface precip over land [kg/m^2/s]; ``E``
        is the ``beta``-limited land evaporation — the SAME ``beta``-scaled bulk
        latent flux /L_v that cools ``T_land`` in :meth:`_step_slab_land` and
        moistens the BL upstream.  The bucket consumes that SAME ``E``
        (``limit_evaporation=False``) so it stays consistent with the already-
        applied energy/moisture flux rather than re-limiting in isolation (which
        would desync the bucket water from the BL — only the standalone
        ``slab_land.step_land`` tile, which recomputes its own latent flux from the
        water-limited evaporation, may water-limit).  This adds the runoff
        diagnostic (previously the overflow was silently clipped away and lost); the
        bucket can still clip at 0 under the beta-floor over-evaporation exactly as
        the prior code did.  Partition shared with ``legoesm.land.slab_land`` via
        ``partition_bucket_runoff`` (no re-derived bucket numerics).  Returns
        ``(w_land, None)`` unchanged when the bucket is inactive.
        """
        if not self.land_soil_bucket or w_land is None:
            return w_land, None
        beta = 1.0 if beta_land is None else beta_land
        rho_low, wind_speed = self._land_surface_bulk(T_low, u_low, v_low, p_s)
        q_sat_land = saturation_specific_humidity(T_land, p_s)
        # beta-limited land evaporation mass flux [kg/m^2/s] (negative = dew
        # onto soil, a source); the SAME flux applied to the SEB / BL upstream.
        evap = beta * rho_low * self.C_E * wind_speed * (q_sat_land - q_air)
        from legoesm.land.bucket_hydrology import partition_bucket_runoff
        w_new, _evap_act, runoff, _ri, _rs = partition_bucket_runoff(
            w_land, precip_total, evap, dt, self.land_bucket_w_max,
            self.land_K_infiltration, self.land_infil_suction_boost,
            infiltration_excess=self.land_infiltration_excess,
            limit_evaporation=False,
        )
        return w_new, runoff

    def _land_albedo_eff(self, lat, snow):
        """Snow-brightened land albedo via ``legoesm.surface_albedo.land_albedo``
        when snow-albedo feedback is active; else the static vegetation albedo.

        ``snow_age`` is fixed at 0 (fresh-snow albedo) — SWE-only snow.  The
        gate is a compile-time Python ``if`` (off ⇒ returns ``self.albedo_land``
        unchanged, byte-identical); the snow-cover blend inside ``land_albedo``
        is ``jnp.where`` (traced, per cell).
        """
        if not self.snow_albedo_feedback or snow is None or lat is None:
            return self.albedo_land
        from legoesm.surface_albedo import land_albedo
        base = (jnp.broadcast_to(self.albedo_land, snow.shape)
                if self.albedo_land is not None else None)
        return land_albedo(lat, snow, jnp.zeros_like(snow),
                           self.land_albedo_config, base_albedo=base)

    def _land_tile_surface_cfg(self):
        """LAND-tile ``SurfaceLayerConfig``: the fixed-roughness land
        Monin-Obukhov scheme (``"most"``, roughness ``surface_z0_land``, no
        Charnock/gustiness, default thermo convention) derived from the
        experiment's ocean surface config.  Single source of truth for
        :meth:`_tiled_surface_flux` (the atmosphere's land tile) and the
        unified slab SEB (:meth:`_unified_land_fluxes`) so the two can never
        diverge into different land flux laws again."""
        return land_tile_surface_cfg(
            self.turbulence_config.surface, self.surface_z0_land)

    def _unified_land_fluxes(self, T_land, T_air, q_air, u_low, v_low, p_s,
                             beta_land=None, T_sfc_ocean=None, z_low=None):
        """Land sensible/latent heat flux [W/m^2] + d(SH+LE)/dT_land under
        THE SAME surface-layer law the atmosphere side applies
        (``land_interface_flux="unified"``).

        Which law the atmosphere actually feels over land, mirrored exactly:

        - non-tiled (``surface_tiled=False``, e.g. the compiled lat-lon AMIP
          lane with holtslag_boville): the turbulence kernel runs
          ``surface_fluxes_at_lowest_level(..., config.surface, z_low)`` on the BLENDED
          surface temperature ``T_sfc = blend(T_sfc_ocean, T_land)`` with a
          saturated ``q_sfc = q_sat(T_sfc)`` and NO beta limiting
          (physics_step_no_rad).  The law is evaluated HERE on the same
          blend (``T_sfc_ocean`` is the pre-land ocean/ice blend), so the
          per-unit-area turbulent law matches the atmosphere's at EVERY
          ``f_land`` — not only at 1 (codex R1 blocker: evaluating at
          ``T_land`` split the law on fractional cells).  ``beta_land``
          is ignored because the atmosphere path does not apply it — the
          slab must debit what the atmosphere actually gains.  NOTE the
          bucket water budget still drains the legacy beta*C_E bulk
          evaporation (pre-existing non-tiled inconsistency, warned at
          driver setup) — this fix unifies the ENERGY interface only.
        - tiled (``surface_tiled=True``, louis/clubb lanes): the
          atmosphere's land TILE is the fixed-roughness MOST law at
          ``T_land`` with the beta-limited effective humidity
          (``_tiled_surface_flux``); the same ``_land_tile_surface_cfg`` +
          q_sfc convention is evaluated here at ``T_land`` — per-tile
          the same law on both sides at every ``f_land``.  The
          stomatal-beta PAR input is mirrored too (codex R3/R4): unified
          mode feeds the slab's ``_land_beta`` the SAME reconstructed
          ``sw_net/(1-albedo_land)`` PAR the atmosphere-side beta uses
          (see the ``_sw_beta`` mirror in ``compute_radiation_core``), so
          the two sides' Jarvis beta is the same function of the same
          inputs at the refresh state, at every ``f_land``.

        The temperature derivative is the EXACT ``jax.jvp`` of the same law
        (through the blend, ``q_sat``, and the stability functions), used
        only as the semi-implicit damping estimate — the fixed point of the
        slab update is set by the flux law alone.  ``beta_land`` is treated
        as constant w.r.t. ``T_land`` (same linearization choice as the
        legacy path).  Fractional-cell radiative terms keep the legacy
        land-tile convention (slab's own eps/albedo at ``T_land``) — that
        one-tile ambiguity predates this fix and is unchanged.
        """
        if (self.turbulence_config is None
                or getattr(self.turbulence_config, "surface", None) is None):
            raise ValueError(
                "land_interface_flux='unified' requires an active turbulence "
                "scheme whose config carries a SurfaceLayerConfig ('surface') "
                "— that surface layer IS the unified interface flux law. "
                f"Got turbulence_config={type(self.turbulence_config).__name__}."
            )
        from legoesm.atmosphere.physics.turbulence.surface_layer import (
            surface_fluxes_at_lowest_level,
        )
        # SAME lowest-full-level density the turbulence path feeds its surface
        # layer (rho_col_phys[:, -1] = p_full/(R_d*T)), NOT the legacy
        # _land_surface_bulk value — the law must see identical inputs.
        rho_low = self.sigma_coord.pressure_at_full(p_s)[..., -1] / (constants.R_d * T_air)
        if self.surface_tiled:
            cfg = self._land_tile_surface_cfg()
        else:
            cfg = self.turbulence_config.surface
            if T_sfc_ocean is None:
                raise ValueError(
                    "unified non-tiled land fluxes need T_sfc_ocean (the "
                    "pre-land ocean/ice surface-temperature blend): the "
                    "atmosphere evaluates its surface law on the blended "
                    "T_sfc, so the slab must too — omitting it would "
                    "silently split the law on fractional land cells."
                )
        use_beta = self.surface_tiled and beta_land is not None

        def _fluxes(T_l):
            if self.surface_tiled:
                T_sfc = T_l                       # per-tile law at T_land
            else:
                T_sfc = self._blend_land(T_sfc_ocean, T_l)  # atmosphere blend
            q_sfc = saturation_specific_humidity(T_sfc, p_s)
            if self._turb_energy_field == "icon_vdiff_state" and not self.surface_tiled:
                from legoesm.atmosphere.physics.turbulence.integration import icon_vdiff_surface_humidity
                q_sfc = icon_vdiff_surface_humidity(
                    T_sfc, p_s, p_s, self.f_land, cfg)
            if use_beta:
                # Tiled land tile: soil-moisture-limited effective humidity
                # (same convention as _tiled_surface_flux's slab branch).
                q_sfc = q_air + beta_land * (q_sfc - q_air)
            # The SAME law the atmosphere applies, including the reference
            # height: routing only the atmosphere through the corrected helper
            # would leave the slab debiting a different flux -- and a
            # different derivative -- from the one the column receives, which
            # is exactly the split this method exists to prevent (codex).
            _, _, sh, lh, _ = surface_fluxes_at_lowest_level(
                u_low, v_low, T_air, q_air, T_sfc, q_sfc, rho_low, cfg,
                z_low,
            )
            return sh, lh

        (shflx, lhflx), (dsh, dlh) = jax.jvp(
            _fluxes, (T_land,), (jnp.ones_like(T_land),),
        )
        return shflx, lhflx, dsh + dlh

    def _step_slab_land(self, T_land, sw_down_sfc, lw_down_sfc,
                        T, p_s, q_v, u, v, dt, beta_land=None,
                        albedo_land=None, T_sfc_ocean=None, z_low=None):
        """Advance the slab-land skin temperature by one radiation step.

        Semi-implicit surface energy balance::

            C_land dT/dt = SW_net + eps*LW_down - eps*sigma*T^4 - SH - LH

        linearized about the current ``T_land``.  Every flux term damps
        (``dF/dT < 0``), so the denominator ``C_land - dt*dF/dT`` is
        always larger than ``C_land`` and the update is unconditionally
        stable for any radiation cadence.

        ``beta_land`` is the soil-moisture evaporation efficiency
        (:meth:`_land_beta`): it scales the land latent heat flux (and its
        temperature derivative) so a dry bucket evaporates less and warms
        (the desert-heating effect).  ``None`` ⇒ ``beta = 1`` (the legacy
        saturated wet-surface flux, byte-identical to the pre-bucket path).

        ``land_interface_flux``: with ``"unified"`` the turbulent SH/LE (and
        their exact dT derivative) come from :meth:`_unified_land_fluxes` —
        THE SAME surface-layer law the atmosphere's turbulence scheme debits
        each physics step — evaluated at the radiation-refresh state and held
        over the radiation window (the same held-forcing discretization as
        the radiation fluxes themselves).  This removes the FLUX-LAW split:
        both sides are now one function of one state.

        THE INTERFACE IS NOT EXACTLY CONSERVATIVE — it is much closer.
        Two discrete effects survive: the update is SEMI-IMPLICIT (the skin
        loses ``F + F'·ΔT`` while the atmosphere is credited the explicit
        ``F``), and the atmosphere re-evaluates its flux against the UPDATED
        skin on the no-radiation substeps while the slab held the refresh
        value.  Both are TIME-DISCRETIZATION terms that shrink with ΔT per
        refresh; neither is a second flux law.  Measured honestly — the
        actual ``PhysicsOutput.shflx+lhflx`` INTEGRATED over a full window
        and differenced against the slab's applied turbulent debit, C4
        synthetic stable column (skin 278 K, air 285 K, far from
        equilibrium), window-mean residual:

            window            legacy_dual        unified
            1 x 600 s          116.8 W/m^2        1.02 W/m^2  (115x smaller)
            24 x 600 s (4 h)   251.3 W/m^2        3.75 W/m^2  (67x smaller)

        Going fully explicit would close the implicitness exactly but is
        UNSTABLE at a 4 h cadence in convective conditions (measured
        amplification ``dt·dF/dT`` over the LW-only denominator = 2.7 > 1),
        so the implicitness is kept deliberately; a shorter
        ``rad_update_steps`` (or a larger ``C_land``) is the lever that
        shrinks the residual.  ``tests/unit/test_land_interface_flux.py::
        TestUnifiedLaneOneFluxLaw::test_window_integrated_residual_
        beats_legacy`` measures exactly this quantity on both settings and
        goes red if unified stops beating legacy.

        The default ``"legacy_dual"`` keeps the slab's own constant-``C_H``/
        ``C_E`` no-stability bulk law below.
        """
        T_air = T[..., -1]
        if z_low is not None:
            # The heights come from column-shaped (ncol, nlev) arrays while
            # this solve keeps the native grid shape, so on a structured grid
            # a flat (ncol,) height would not broadcast against an
            # (nlat, nlon) air temperature at all (codex).
            z_low = jnp.asarray(z_low).reshape(T_air.shape)
        q_air = q_v[..., -1]
        eps = self.emissivity_land
        sb = constants.sigma_sb

        # Snow-brightened albedo when supplied by the caller (snow-albedo
        # feedback); else the static vegetation albedo (byte-identical).
        _alb = self.albedo_land if albedo_land is None else albedo_land
        sw_net = sw_down_sfc * (1.0 - _alb)
        lw_net = eps * lw_down_sfc - eps * sb * T_land ** 4

        if self.land_interface_flux == "unified":
            # SINGLE FLUX LAW AT THE INTERFACE: the slab debits the SAME
            # sensible+latent fluxes the atmosphere's turbulence surface
            # layer credits to the column (see _unified_land_fluxes for the
            # per-lane law resolution).  The exact jvp derivative is clamped
            # to damping (>= 0) so the semi-implicit denominator can never
            # shrink below C_land in pathological stability-function corners;
            # the clamp changes only the approach rate, never the fixed point.
            shflx, lhflx, d_turb_dT = self._unified_land_fluxes(
                T_land, T_air, q_air, u[..., -1], v[..., -1], p_s,
                beta_land=beta_land, T_sfc_ocean=T_sfc_ocean, z_low=z_low,
            )
            flux = sw_net + lw_net - shflx - lhflx
            dflux_dT = (-4.0 * eps * sb * T_land ** 3
                        - jnp.maximum(d_turb_dT, 0.0))
        elif self.land_interface_flux == "legacy_dual":
            # LEGACY-DUAL FALLBACK (default): the slab's OWN constant
            # C_H/C_E no-stability bulk law.  WARNING: this is NOT the flux
            # law the atmosphere debits over land when a turbulence scheme is
            # active (measured same-state mismatch +75..+152 W/m^2 — a
            # spurious skin heat source; energy is not conserved at the
            # interface).  Kept only for byte-identical reproducibility of
            # existing runs and for turbulence='none' configs, where no
            # turbulence-side surface layer exists to unify with.  Select
            # land_interface_flux='unified' for a single-law interface
            # (see _step_slab_land for the residual that remains).
            rho_low, wind_speed = self._land_surface_bulk(
                T_air, u[..., -1], v[..., -1], p_s,
            )
            sh_coef = rho_low * constants.c_pd * self.C_H * wind_speed
            lh_coef = rho_low * constants.L_v * self.C_E * wind_speed
            beta = 1.0 if beta_land is None else beta_land
            q_sat_land = saturation_specific_humidity(T_land, p_s)
            shflx = sh_coef * (T_land - T_air)
            lhflx = beta * lh_coef * (q_sat_land - q_air)
            flux = sw_net + lw_net - shflx - lhflx

            # Clausius-Clapeyron derivative of saturation specific humidity
            # (the latent term carries the same beta factor as ``lhflx``).
            dqsat_dT = (q_sat_land * constants.L_v
                        / (constants.R_v * T_land ** 2))
            dflux_dT = (-4.0 * eps * sb * T_land ** 3
                        - sh_coef - beta * lh_coef * dqsat_dT)
        else:
            # Dispatch hardening: an unknown selector must never silently
            # run a default flux law (build_physics_pipeline validates too;
            # this guards direct/mutated pipelines at trace time).
            raise ValueError(
                f"Unknown land_interface_flux "
                f"{self.land_interface_flux!r}; expected 'legacy_dual' or "
                f"'unified'."
            )

        dt_rad = dt * self.rad_update_steps
        return T_land + dt_rad * flux / (self.C_land - dt_rad * dflux_dT)

    def _step_multilayer_land_tile(self, land_ml, sw_down_col, lw_down_col,
                                   T, p_s, q_v, u, v, precip_col, dt,
                                   land_ml_params=None, cos_zenith_col=None,
                                   ghg_vmr_override=None,
                                   precip_frozen_col=None, *, return_exchange=False):
        """Advance the MULTILAYER (Richards) land tile one radiation step and return
        ``(land_ml_new, T_sfc_col, albedo_col)`` — all in flattened COLUMN space.

        Builds the ``AtmToSurface`` forcing from the lowest atmospheric level (T, q,
        wind, p) plus the surface down-welling SW/LW and the lagged precip, then steps
        ``step_multilayer_land`` with the pipeline's land config / per-column params.
        Pure + differentiable w.r.t. the land params (the whole point of the refactor).
        Deferred land imports avoid a core->land top-level cross-package cycle."""
        from legoesm.core.coupling_fields import (
            AtmToSurface, land_co2_ppmv, lowest_level_height)
        from legoesm.land.multilayer_land import (
            step_multilayer_land, step_multilayer_land_with_diagnostics,
        )
        from legoesm.thermo import moist_air_density
        ad = self.adapter
        f2 = lambda g: ad.flatten_2d(g)
        T_air = f2(T[..., -1]); q_air = f2(q_v[..., -1])
        u_low = f2(u[..., -1]); v_low = f2(v[..., -1]); p_s_col = f2(p_s)
        # Canonical extractor convention (coupler surface_exchange): the
        # coordinate's lowest full-level pressure and the MOIST density there
        # (F28: was p_s / (R_d T) with p_lowest = 0.99 p_s).
        p_full_col = self.sigma_coord.pressure_at_full(p_s_col)
        p_low = p_full_col[..., -1]
        rho = moist_air_density(T_air, p_low, q_air)
        precip = precip_col if precip_col is not None else jnp.zeros_like(p_s_col)
        # Snowfall = the atmosphere's OWN frozen surface flux (lagged like
        # the total), bounded by the total (review 2026-10-10 F29; was a hard
        # 0 C re-split of the total).  No precip passed -> no snow either.
        if precip_col is None:
            snow_col = jnp.zeros_like(p_s_col)
        else:
            from legoesm.core.coupling_fields import require_precip_frozen
            snow_col = jnp.clip(
                require_precip_frozen(
                    precip_frozen_col, "the pipeline multilayer land tile"),
                0.0, jnp.maximum(precip, 0.0))
        ones = jnp.ones_like(p_s_col)
        # Solar zenith: CLM-ML consumes cos_zenith as its beam-extinction geometry
        # (kb = 0.5/cosz), so it needs the REAL diurnal / latitudinal value threaded
        # from the radiation core (``cos_zenith_col``).  The two_leaf / simple_seb
        # tiles pass None here and keep the historical 0.5 placeholder (unchanged —
        # a shared faithful-zenith upgrade for those is a separate follow-up).
        _cosz = cos_zenith_col if cos_zenith_col is not None else 0.5 * ones
        # Photosynthesis CO2 = radiation's CO2 (GHG file, else the run's fixed).
        _co2 = land_co2_ppmv(ghg_vmr_override, self.co2_ppmv)
        if _co2 is None:
            raise ValueError("PhysicsPipeline.co2_ppmv is unset; the land canopy "
                             "needs the run's CO2 (build_physics_pipeline sets it).")
        forcing = AtmToSurface(
            z_lowest=lowest_level_height(
                T_air, self.sigma_coord.pressure_at_half(p_s_col), p_full_col),
            sw_down=sw_down_col, lw_down=lw_down_col, precip_total=precip,
            precip_snow=snow_col,
            T_lowest=T_air, q_lowest=q_air, u_lowest=u_low, v_lowest=v_low,
            p_lowest=p_low, p_surface=p_s_col, rho_lowest=rho,
            cos_zenith=_cosz, co2_ppmv=_co2 * ones,
            has_radiation=ones, has_precipitation=ones)
        dt_rad = dt * self.rad_update_steps
        # CLM-ML needs a CONCRETE dt to resolve its static ML sub-step count
        # (num_ml_steps = ceil(dt/dtime_ml)); the jitted segment passes dt as a
        # TRACER, which fails require_positive_finite.  The timestep is fixed, so
        # the concrete config dt (threaded from setup) is numerically identical.
        # Only the clm_ml path substitutes it — simple_seb / two_leaf keep the
        # traced dt_rad (byte-identical).
        if self.clm_ml_grid_info is not None and self.land_ml_dt is not None:
            dt_rad = float(self.land_ml_dt) * self.rad_update_steps
        # carbon_state is PRESCRIBED (fixed LAI) when set — the returned, evolved
        # carbon pools are discarded so the prescribed leaf carbon is reused every
        # step (no carbon spin-up), activating the Farquhar Vc_max25/g1/LCMA path.
        # Transient land-use cover threads the per-segment params as a traced arg
        # (SegmentForcing doctrine); None -> the baked self.land_ml_params, so the
        # static path is byte-identical.
        _lmp = land_ml_params if land_ml_params is not None else self.land_ml_params
        step_land = (step_multilayer_land_with_diagnostics
                     if return_exchange else step_multilayer_land)
        out = step_land(
            land_ml, forcing, self.land_ml_cfg, self.land_ml_u_min, dt_rad,
            lat=self.land_ml_lat, doy=self.land_ml_doy,
            land_params=_lmp, carbon_state=self.land_ml_carbon,
            clm_ml_grid_info=self.clm_ml_grid_info,
            clm_ml_pft_per_col=self.clm_ml_pft_per_col)
        land_new, resp = out[:2]
        if return_exchange:
            return land_new, resp, out[3]
        return land_new, resp.T_sfc, resp.albedo

    def _land_par_from_net_sw(self, sw_net_sfc, lat, snow):
        """Downwelling shortwave at the land surface, from the NET the step holds.

        The physics step carries only the NET surface shortwave, while every
        land stomatal model wants the DOWNWELLING light.  Undoing the albedo is
        the reconstruction the slab land already used; it lives here so the slab
        beta and the multilayer canopy cannot end up looking at different suns
        for the same column.  Falls back to the net flux when no land albedo map
        is loaded, which is the best available and never larger than the truth.

        DO NOT fold the lookalike in ``physics_step_no_rad`` (the Jarvis PAR
        term) into this.  It runs the same arithmetic but its no-albedo-map case
        means something DIFFERENT: it computes no light at all, and the slab beta
        then stays ``None`` — a wet surface.  Routing it through here would hand
        it the net flux instead and silently start throttling ocean-only runs.
        """
        if self.albedo_land is None:
            return sw_net_sfc
        _alb = (self._land_albedo_eff(lat, snow)
                if (self.snow_albedo_feedback and snow is not None)
                else self.albedo_land)
        return sw_net_sfc / jnp.maximum(1.0 - _alb, _ALBEDO_TO_ONE_FLOOR)

    def _land_qsfc_multilayer(self, land_ml, T_land, p_s, land_ml_params=None):
        """Effective land-tile surface humidity for the multilayer land tile,
        ``q_sfc = beta_soil * q_sat(T_land)`` (the alpha method), in GRID format.

        NOT the same closure the land scheme uses, despite what this said before:
        ``simple_seb`` applies its throttle to the humidity GRADIENT and bypasses
        it for snow and dew.  This is a soil-moisture throttle on the atmosphere's
        own bulk flux, which is all it has ever been.

        ``beta_soil`` is the root-zone soil-moisture stress the land SEB itself
        applies (``legoesm.land.multilayer_land.land_tile_beta_soil``, resolved
        from the SAME config / land_params thresholds).  Threaded into
        :meth:`_tiled_surface_flux` so the atmospheric land latent flux is
        throttled by soil moisture instead of running at the ``beta = 1``
        saturated-surface potential rate — the fix for the multilayer land
        over-evaporation (land hfls ~775 W/m^2, Bowen ~0.04 -> physical), where
        the throttled land-model flux was discarded and the atmosphere
        re-derived a saturated land surface.  ``T_land`` is the (grid) skin
        temperature already coupled from the Richards column.

        THE CANOPY IS NOT HERE, AND CANNOT BE ADDED THIS WAY (2026-08-19).
        Routing the canopy conductance into this humidity was tried and REFUTED
        by review: the land scheme applies its throttle to the humidity GRADIENT
        and bypasses it entirely for snow and dew, so re-deriving the flux from
        a scaled saturation humidity can reach the opposite SIGN; and the
        atmosphere re-derives the exchange with a scalar roughness while the
        land uses a per-column tuned one, so the two coefficients differ anyway.
        The correct handoff is the land tile's SOLVED fluxes, which is what the
        unstructured lane does.  Doing that here needs those fluxes carried at
        the radiation cadence through ``SegmentCarry`` — see the runbook.
        """
        from legoesm.land.multilayer_land import land_tile_beta_soil
        ad = self.adapter
        _lmp = land_ml_params if land_ml_params is not None else self.land_ml_params
        beta_col = land_tile_beta_soil(
            land_ml.theta_soil, land_ml.T_soil, self.land_ml_cfg, _lmp)
        q_sat_land_col = ad.flatten_2d(
            saturation_specific_humidity(T_land, p_s))
        return ad.unflatten_2d(beta_col * q_sat_land_col)

    def _tiled_surface_flux(self, u_low, v_low, T_low, q_low, rho_low,
                           sst, sic, T_land, p_s, beta_land=None,
                           q_sfc_land_override=None, z_low=None, return_water=False,
                           T_ice_skin=None, return_exchange=False,
                           native_land_exchange=None, land_z0=None, land_fraction=None):
        """Area-weighted (mosaic) surface turbulent flux over ocean/ice/land.

        Used when ``self.surface_tiled`` is True (the active land tile).  The
        ocean tile uses the experiment's ocean bulk scheme (e.g. COARE3 +
        convective gustiness, from ``turbulence_config.surface``); the land
        tile uses the FIXED-ROUGHNESS land Monin-Obukhov scheme (``"most"``,
        roughness ``surface_z0_land``, no Charnock/gustiness); sea ice uses
        constant neutral coefficients.  This keeps the ocean air-sea scheme
        off the land columns — the bm_v3 blowup was COARE3 run over land.

        Ocean/ice surface humidities are wet-surface (saturated).  The LAND
        tile uses the soil-moisture-limited effective humidity
        ``q_eff = q_air + beta*(q_sat(T_land) - q_air)`` so the land latent
        flux is ``beta`` times its potential (wet-surface) value — the same
        ``beta`` (:meth:`_land_beta`) that limits the SEB in
        :meth:`_step_slab_land`.  ``beta_land=None`` ⇒ ``beta = 1`` (the
        legacy saturated land surface, byte-identical to the pre-bucket
        path).  Returns ``(tau_x, tau_y, shflx, lhflx, ustar)`` in column
        format.
        """
        from legoesm.atmosphere.physics.turbulence.surface_layer import (
            SurfaceTileSpec,
            compute_tiled_surface_fluxes,
        )

        ad = self.adapter
        f_land = ad.flatten_2d(self.f_land if land_fraction is None else land_fraction)
        sic_col = ad.flatten_2d(sic)
        frac_land = f_land
        frac_ice = (1.0 - f_land) * sic_col
        frac_ocean = (1.0 - f_land) * (1.0 - sic_col)

        T_ocean = ad.flatten_2d(sst)
        T_ice_grid = jnp.broadcast_to(
            jnp.asarray(self.T_ice if T_ice_skin is None else T_ice_skin,
                        dtype=sst.dtype), sst.shape,
        )

        # Land tile: soil-moisture-limited effective surface humidity.
        # Three cases, in precedence order:
        #  1. q_sfc_land_override (MULTILAYER land): the land model's own
        #     alpha-method humidity q_sfc = beta_soil*q_sat(T_land) computed by
        #     _land_qsfc_multilayer — used directly so the atmospheric land
        #     latent flux matches the throttled land SEB (fix for the beta=1
        #     over-evaporation, hfls ~775 -> physical).
        #  2. beta_land (SLAB bucket): q_eff = q_air + beta*(q_sat - q_air) makes
        #     the land latent flux beta times its wet-surface potential.
        #  3. neither (beta_land None): beta=1, the saturated land surface.
        q_sat_land_col = ad.flatten_2d(saturation_specific_humidity(T_land, p_s))
        if q_sfc_land_override is not None:
            q_sfc_land_col = ad.flatten_2d(q_sfc_land_override)
        elif beta_land is None:
            q_sfc_land_col = q_sat_land_col
        else:
            beta_col = ad.flatten_2d(beta_land)
            q_sfc_land_col = q_low + beta_col * (q_sat_land_col - q_low)

        # Sea water, not fresh, when the run asks for it: the coupler's own
        # ocean tile already applies this factor, so a fresh-water ocean tile
        # here put the two sides of one air-sea interface 2% apart -- about
        # 10% of the latent heat flux, since the flux scales with
        # (q_sfc - q_air) and not with q_sfc (codex).
        _tiled_saline = (
            constants.q_sat_saline_fraction
            if getattr(self.turbulence_config.surface, "ocean_q_sfc_saline",
                       False) else 1.0)
        tiles = SurfaceTileSpec(
            frac_ocean=frac_ocean,
            frac_ice=frac_ice,
            frac_land=frac_land,
            T_ocean=T_ocean,
            T_ice=ad.flatten_2d(T_ice_grid),
            T_land=ad.flatten_2d(T_land),
            # Sea water, not fresh: the coupler's own ocean tile already
            # applies this factor, so building the atmosphere's ocean tile
            # from fresh-water saturation put the two sides of one air-sea
            # interface 2% apart -- about 10% of the latent heat flux, since
            # the flux scales with (q_sfc - q_air), not with q_sfc (codex).
            q_sfc_ocean=ad.flatten_2d(
                _tiled_saline * saturation_specific_humidity(sst, p_s)),
            q_sfc_ice=ad.flatten_2d(
                saturation_specific_humidity(T_ice_grid, p_s)
            ),
            q_sfc_land=q_sfc_land_col,
        )

        ocean_cfg, ice_cfg, land_cfg = tiled_surface_tile_configs(
            self.turbulence_config.surface, self._land_tile_surface_cfg())

        if land_z0 is not None:
            land_cfg = land_cfg._replace(z0=land_z0)
        return compute_tiled_surface_fluxes(
            u_low, v_low, T_low, q_low, rho_low,
            tiles, ocean_cfg, ice_cfg, land_cfg, z_low=z_low,
            return_water=return_water, return_exchange=return_exchange,
            native_land_exchange=native_land_exchange,
        )

    def _resolved_omega(self, u, v, p_s, ncol, nlev, winds_on_t_grid, who):
        """Resolved omega [Pa/s, (ncol, nlev)] by full sigma continuity, for
        the WRF ports (Tiedtke's omega, Thompson's w); refuses what it cannot
        diagnose (staggered winds, hybrid coordinate, grid without a
        divergence operator)."""
        from legoesm.atmosphere.physics.convection.integration import (
            diagnose_omega_columns_hydrostatic,
        )
        from legoesm.grids.vertical import HybridSigmaPressureCoordinate
        if not winds_on_t_grid:
            raise ValueError(f"{who} needs cell-centre winds (omega)")
        if isinstance(self._sigma_coord, HybridSigmaPressureCoordinate):
            raise ValueError(
                f"{who} needs omega, which is diagnosed by PURE-sigma "
                "continuity; a hybrid coordinate would get a wrong omega")
        omega = (None if self._grid is None else
                 diagnose_omega_columns_hydrostatic(
                     u, v, p_s, self._grid, self._sigma_coord, ncol, nlev,
                     full_continuity=True))
        if omega is None:
            raise ValueError(
                f"{who} needs the resolved pressure velocity, diagnosed on "
                "the cubed-sphere and lat-lon grids only")
        return omega

    def physics_step_no_rad(self, T, p_s, q_v, q_c, q_r, conv_prog, u, v, sst, sic,
                            lat, dt, dT_dt_rad, sw_net_sfc, lw_net_sfc,
                            sw_up_toa, lw_up_toa, sw_down_toa,
                            sbm_tau_c=None, sbm_RH_ref=None,
                            C_H=None, C_E=None,
                            q_i=None, q_s=None, q_g=None,
                            N_c=None, N_r=None, N_i=None,
                            T_land=None, aerosol_od=None, aerosol_ccn_aod=None,
                            sfc_shflx_override=None, sfc_lhflx_override=None,
                            sfc_taux_override=None, sfc_tauy_override=None,
                            sfc_evap_override=None, sfc_water_heat_override=None,
                            tke=None, qke=None, gwd_spectrum=None,
                            w_land=None, snow=None, land_ml=None,
                            land_ml_params=None, cloud_fraction=None,
                            T_ice_skin=None, cell_area=None,
                            dq_v_dt_dyn=None, turb_dq_v_prev=None,
                            evap_sfc_prev=None, mynn_initflag=None,
                            sundqvist_prev=None, pblh_prev=None,
                            icon_vdiff_state=None, phis=None, T_sfc_override=None,
                            icon_vdiff_land=None, land_fraction=None,
                            icon_conv_precip=None, lon=None, icon_mtnmask=None,
                            option_moisture=None, host_omega=None,
                            icon_turb_state=None, qc_sgs=None):
        """Convection + microphysics + BL exchange with held radiation.

        KNOWN DIFFERENCE (sigma): continuity-derived w, not resolved.
        KNOWN DIFFERENCE (hybrid lat-lon and cube ICON options): native pressure
        velocity converted to w, not resolved. ``host_omega`` is the dycore's
        full-level pressure velocity [Pa/s] on the physics grid.

        ``sundqvist_prev`` (microphysics='sundqvist' only): the previous
        step's gscond carry ``{"zc_T_prev", "zc_q_v_prev", "zc_p_s_prev"}``,
        grid shape (zeros = fresh start); the updated carry rides the returned
        ``PhysicsOutput.sundqvist_carry``.  None makes the scheme refuse.

        ``pblh_prev`` (convection='zhang_mcfarlane' only, p_s shape): the
        previous step's PBL height (CAM pbuf ``pblh``, zeros = CAM's cold
        start) bounding ZM's launch-level search; the updated value rides the
        returned ``PhysicsOutput.pblh``.  None makes ZM refuse.

        ``icon_mtnmask`` supplies the static local grid slice when one pipeline
        serves multiple latitude bands. Other ICON builds read the mask on the
        pipeline itself.

        ``mynn_initflag`` (static bool, turbulence='mynn25' only): True on the
        run's cold-start step (WRF MYNN-EDMF initflag), False on every other
        (votes M3/N4/R1); fixed by :meth:`build_step_unified`.

        ``dq_v_dt_dyn`` (this step's dynamics q_v tendency, grid shape) and
        ``turb_dq_v_prev`` / ``evap_sfc_prev`` (the previous step's turbulence
        q_v tendency and surface water flux) are WRF Tiedtke's ``qvften``,
        ``qvpblten`` and ``qfx``; read only by ``convection='tiedtke'``.

        ``T_ice_skin`` (optional, per column, grid shape) replaces the scalar
        ``T_ice`` in every surface-temperature blend: the prognostic ice skin.

        ``T_land`` is the slab-land skin temperature.  When the land tile
        is active (``self.f_land is not None``) the surface temperature
        used for bulk turbulent fluxes is the land/ocean blend, so land
        columns exchange heat and moisture against the land surface.

        ``aerosol_od`` is the per-layer aerosol optical depth in COLUMN
        format (ncol, nlev) from the external forcing pipeline.  Consumed
        only when the microphysics config sets ``nc_from_aerosol``: the
        column AOD is inverted to a specified droplet number
        (Andreae 2009, ``aerosol_activation.ccn_from_aod``) that fills
        ``hydrometeors.N_c`` for specified-Nc double-moment schemes.

        ``tke`` / ``qke`` / ``gwd_spectrum`` are the stateful-physics
        carries (issue #413), flattened-column layout like
        ``conv_prog``: prognostic turbulent energy ``(ncol, nlev)`` for
        the TKE-family / MYNN-2.5 schemes and the wave-action spectrum
        ``(ncol, n_azimuths, n_wavenumbers)`` for the prognostic
        spectral GWD.  The updated values ride the returned
        ``PhysicsOutput`` (like ``conv_prog``); inactive slots pass
        through unchanged.  A ``None`` or wrong-shape carry for an
        ACTIVE scheme raises at trace time — a silent reseed here is
        exactly the issue-#405 bug class.  Seed with
        ``init_physics_state`` and feed the updated value back.
        """
        if getattr(self, "icon_vdiff_auxiliary", False):
            raise ValueError("icon_vdiff: this auxiliary pipeline hands turbulence "
                             "to the native column loop")

        icon_vdiff = self._turb_energy_field == "icon_vdiff_state"
        _C_H = self.C_H if C_H is None else C_H
        _C_E = self.C_E if C_E is None else C_E

        icon_koe = self._cloud_scheme == "icon_koe"
        koe_config = self.icon_koe_config
        ad = self.adapter
        nlev = self.sigma_full.shape[0]
        shape_3d = T.shape
        shape_2d = p_s.shape

        T_sfc = blend_surface_temperature(
            sst, sic, self.T_ice if T_ice_skin is None else T_ice_skin)
        if self.f_land is not None and T_land is not None:
            T_sfc = self._blend_land(T_sfc, T_land)
        if icon_vdiff and T_sfc_override is not None:
            T_sfc = T_sfc_override

        # Soil-moisture evaporation efficiency for the land tile + bucket
        # (None ⇒ beta=1, wet surface; byte-identical to the pre-bucket path).
        # Recover the surface downwelling SW from the held net SW for the
        # Jarvis PAR term (sw_net = sw_down*(1-albedo); over a land tile the
        # blend albedo ≈ albedo_land, so this is accurate where stomata
        # apply).  Only computed when a land tile is present — ``albedo_land``
        # is ``None`` on ocean-only runs (``1.0 - None`` is an eager Python
        # subtraction, NOT dead-code-eliminated), so guard it; beta stays None
        # (=1, wet surface) with no land albedo.
        if self.albedo_land is not None:
            # Snow brightens the land albedo when the feedback is active (else
            # the static vegetation albedo, byte-identical).
            _alb_par = (self._land_albedo_eff(lat, snow)
                        if (self.snow_albedo_feedback and snow is not None)
                        else self.albedo_land)
            _sw_down_sfc = sw_net_sfc / jnp.maximum(1.0 - _alb_par, 1e-3)
            beta_land = self._land_beta(
                w_land, T_land=T_land, sw_down_sfc=_sw_down_sfc,
                q_air=q_v[..., -1], p_s=p_s,
            )
        else:
            beta_land = None

        p_full = self.sigma_coord.pressure_at_full(p_s)
        p_half = self.sigma_coord.pressure_at_half(p_s)

        # Flatten to columns via adapter
        T_col = ad.flatten_3d(T)
        p_full_col = ad.flatten_3d(p_full)
        p_half_col = p_half.reshape(ad.ncol, nlev + 1)
        q_v_col = ad.flatten_3d(q_v)
        p_s_col = ad.flatten_2d(p_s)
        lat_col = ad.flatten_2d(lat)
        if self.column_mesh is not None:
            T_col, p_full_col, p_half_col, q_v_col, p_s_col, lat_col = (
                self._shard_col_tree(
                    (T_col, p_full_col, p_half_col, q_v_col, p_s_col, lat_col),
                    ad.ncol,
                )
            )

        z_full_col = None
        z_half_col = None
        if (self.physics_parameterization is not None
                or self.turbulence_fn is not None
                or self.gwd_fn is not None):
            from legoesm.atmosphere.physics._shared import compute_heights_from_sigma

            z_full_col, z_half_col = compute_heights_from_sigma(T_col, p_half_col)

        _conv_cfg = self.convection_config
        _icon = self._conv_scheme == "bechtold" and _conv_cfg.ifs_variant == "icon"

        if sbm_tau_c is not None and _conv_cfg is not None and hasattr(_conv_cfg, 'tau_c'):
            _conv_cfg = _conv_cfg._replace(tau_c=sbm_tau_c)
        if sbm_RH_ref is not None and _conv_cfg is not None and hasattr(_conv_cfg, 'rh_ref'):
            _conv_cfg = _conv_cfg._replace(rh_ref=sbm_RH_ref)

        # Static per-scheme plumbing traits (shared with the bridge
        # factories so the two call paths cannot drift).
        from legoesm.atmosphere.physics.convection.integration import (
            convection_scheme_traits,
            diagnose_w_grid_columns_hydrostatic,
        )
        from legoesm.atmosphere.physics._shared import (
            compute_heights_from_sigma,
            compute_moisture_convergence,
            moisture_convergence_supported,
        )

        _ctr = convection_scheme_traits(self._conv_scheme)

        # --- Convective prognostic carry --------------------------------
        # Scalar-prognostic schemes (mass_flux M_c / edmf a_u) carry
        # (ncol,); profile-prognostic schemes carry the full (ncol, nlev)
        # conv_prog_profile.  A None or wrong-shape seed (warm start /
        # scheme switch / legacy (ncol,) zeros) re-initializes to the
        # scheme default, mirroring the bridge.  Inside lax.scan callers
        # must seed the correct shape up front — a mismatch there
        # surfaces as a loud carry-structure trace error, never silent.
        _prog_shape = (
            (ad.ncol, nlev) if _ctr.is_profile_prognostic else (ad.ncol,)
        )
        if conv_prog is None or tuple(conv_prog.shape) != _prog_shape:
            if _conv_cfg is not None and hasattr(_conv_cfg, 'M_c_init'):
                conv_prog = jnp.full(_prog_shape, _conv_cfg.M_c_init, dtype=T_col.dtype)
            elif _conv_cfg is not None and hasattr(_conv_cfg, 'a_u_init'):
                conv_prog = jnp.full(_prog_shape, _conv_cfg.a_u_init, dtype=T_col.dtype)
            else:
                conv_prog = jnp.zeros(_prog_shape, dtype=T_col.dtype)
        conv_prog_out = conv_prog

        # Stateful turbulence / GWD carries (issue #413): pass through
        # unchanged unless the active scheme advances them below.
        tke_out = tke
        qke_out = qke
        icon_vdiff_out = icon_vdiff_state
        gwd_spectrum_out = gwd_spectrum
        icon_turb_out = None

        # --- Grid-operator-backed convection inputs ----------------------
        # Winds for CMT (ZM/Tiedtke/Bechtold), resolved w for the KF
        # trigger / Kuo's w_lcl gate, and large-scale moisture
        # convergence for Tiedtke/Bechtold/Kuo.  ``u``/``v`` must live on
        # the T grid (cell centres); staggered layouts (e.g. MPAS edge
        # winds) degrade exactly like the bridge: zero CMT, zero/None w,
        # None MC (consumers then engage their built-in proxies; Kuo is
        # correctly quiescent).
        _winds_on_t_grid = (
            u is not None and v is not None
            and u.shape == shape_3d and v.shape == shape_3d
        )
        u_conv_col = v_conv_col = None
        # Only the opt-in WRF KF-Eta variant reads winds; the smooth KF
        # default keeps main's inputs (no winds).
        _kf_wrf_winds = (self._conv_scheme == "kain_fritsch"
                         and _conv_cfg.variant == "wrf_kfeta")
        if _ctr.is_cmt_capable or _kf_wrf_winds:
            if _winds_on_t_grid:
                u_conv_col = ad.flatten_3d(u)
                v_conv_col = ad.flatten_3d(v)
            elif not _ctr.is_cmt_capable:
                # Kain-Fritsch needs the real winds (TIMEC, shear): no zero fallback.
                raise ValueError(
                    "convection: kain_fritsch_variant='wrf_kfeta' needs the winds on the T grid "
                    f"(got u {None if u is None else u.shape}, expected {shape_3d})")
            else:
                u_conv_col = jnp.zeros((ad.ncol, nlev), dtype=T_col.dtype)
                v_conv_col = jnp.zeros((ad.ncol, nlev), dtype=T_col.dtype)

        w_grid_col = None
        if _ctr.is_w_grid_consumer or _ctr.is_simple_mc_consumer:
            if (self._grid is not None and self._sigma_coord is not None
                    and _winds_on_t_grid):
                w_grid_col = diagnose_w_grid_columns_hydrostatic(
                    u, v, p_s, self._grid, self._sigma_coord,
                    T_col, p_full_col, q_v_col,
                    need_concrete=_ctr.is_w_grid_consumer,
                    dtype=T_col.dtype,
                )
            elif _ctr.is_w_grid_consumer:
                # KF reads w_grid unconditionally — concrete zeros.
                w_grid_col = jnp.zeros((ad.ncol, nlev), dtype=T_col.dtype)

        mc_col = None
        if _ctr.is_mc_consumer or _ctr.is_simple_mc_consumer:
            if (self._grid is not None and _winds_on_t_grid
                    and moisture_convergence_supported(self._grid)):
                mc_col = compute_moisture_convergence(q_v, u, v, self._grid)

        turb_out = None
        micro_out_ml = None
        predicted_micro = {}
        if self.physics_parameterization is not None:
            if _conv_cfg is None or not hasattr(_conv_cfg, 'M_c_init'):
                raise ValueError(
                    "physics_parameterization requires physical mass_flux convection",
                )
            if self.turbulence_config is None:
                raise ValueError(
                    "physics_parameterization requires physical louis turbulence",
                )
            from legoesm.atmosphere.physics.convection.mass_flux import (
                diagnose_mass_flux_closure,
            )
            from legoesm.atmosphere.physics.ml_parameterization import (
                apply_physics_parameterization,
            )

            T_sfc_col = ad.flatten_2d(T_sfc)
            q_sat_sfc_col = ad.flatten_2d(saturation_specific_humidity(T_sfc, p_s))
            rho_col_phys = p_full_col / (constants.R_d * T_col)
            closure = diagnose_mass_flux_closure(
                T=T_col,
                q_v=q_v_col,
                p_full=p_full_col,
                p_half=p_half_col,
                M_c=conv_prog,
                dt=dt,
                config=_conv_cfg,
            )
            conv_out, conv_prog_out, turb_out, micro_out_ml, predicted_micro = apply_physics_parameterization(
                self.physics_parameterization,
                closure=closure,
                T=T_col,
                u=ad.flatten_3d(u),
                v=ad.flatten_3d(v),
                q_v=q_v_col,
                q_c=ad.flatten_3d(q_c) if q_c is not None else jnp.zeros_like(T_col),
                q_r=ad.flatten_3d(q_r) if q_r is not None else jnp.zeros_like(T_col),
                p_full=p_full_col,
                p_half=p_half_col,
                p_s=p_s_col,
                z_full=z_full_col,
                z_half=z_half_col,
                T_sfc=T_sfc_col,
                q_sfc=q_sat_sfc_col,
                lat=lat_col,
                rho=rho_col_phys,
                M_c=conv_prog,
                dt=dt,
                mass_flux_config=_conv_cfg,
                louis_config=self.turbulence_config,
            )
        # Convection (resolved kernel; the branches below are STATIC
        # Python on the build-time scheme traits — no traced dispatch).
        elif _ctr.is_profile_prognostic:
            if _ctr.is_stochastic:
                # Bechtold, deterministic only (enable_stochastic=True is
                # rejected at build in _resolve_convection).  With
                # prng_key=None the AR1 state passes through untouched and
                # the stochastic multiplier is exactly 1, so a zero stoch
                # input is bit-identical and needs no carry slot.
                _stoch_zero = jnp.zeros((ad.ncol,), dtype=T_col.dtype)
                # Fail loudly at trace time on a silently-inert flag
                # (dispatch-hardening, mirrors the shallow/capdcycl guard
                # below): this pipeline does not supply the dynamics
                # tendencies the RCAPQADV correction consumes, so the flag
                # would be a no-op configuration.
                if getattr(_conv_cfg, "use_ifs_cape_qadv", False):
                    raise ValueError(
                        "use_ifs_cape_qadv=True: the physics pipeline does "
                        "not supply the dynamics tendencies "
                        "(dT_dt_dyn/dq_dt_dyn), so the RCAPQADV CAPE "
                        "correction would be silently inert.  Keep the flag "
                        "False until the driver wiring lands, or call "
                        "bechtold_convection directly with the tendencies."
                    )
                # IFS shallow PBL-equilibrium closure inputs (STATIC config
                # gate): same-step bulk SHF/LHF (tiled mosaic when the land
                # tile is active, else the ocean bulk scheme) + the held
                # radiative heating for the sub-cloud convergence term.
                _extra_conv = {}
                # land_frac alone serves the land RHEBC; the surface-flux
                # path is needed only by the shallow closure / RCAPDCYCL
                # (codex R2: land-RHEBC-only must not demand a surface
                # config).
                _prescribed_heat = (sfc_shflx_override is not None
                                    and sfc_lhflx_override is not None)
                _have_sfc_source = (
                    _prescribed_heat
                    or (self.surface_tiled and self.f_land is not None)
                    or getattr(self.turbulence_config, "surface", None)
                    is not None
                )
                # EXPLICIT opt-in shallow closure: hard raise FIRST (before
                # any capdcycl downgrade) so a shallow/no-surface config
                # fails cleanly without a misleading downgrade notice.
                if (getattr(_conv_cfg, "use_ifs_shallow_closure", False)
                        and not _have_sfc_source):
                    raise ValueError(
                        "use_ifs_shallow_closure needs bulk surface "
                        "fluxes: configure a turbulence scheme (its "
                        "SurfaceLayerConfig supplies the exchange "
                        "coefficients) or enable the tiled land surface."
                    )
                # capdcycl is a DEFAULT-ON faithfulness flag (flipped
                # 2026-07-17): on flux-less configs (turbulence 'none', no
                # tiled land) it must degrade gracefully to the leaf's
                # documented None=>inert path, not raise — a default may
                # not break configs that never opted in.  Python-time
                # downgrade; the notice is LATCHED on the pipeline (once
                # per build, not per eager step; f_land is a post-setup
                # mutation, so this cannot be resolved earlier at build).
                if (not _icon and getattr(_conv_cfg, "use_ifs_capdcycl", False)
                        and not _have_sfc_source):
                    if not getattr(self, "_capdcycl_notice_done", False):
                        print(
                            "[physics] bechtold use_ifs_capdcycl: no "
                            "surface-flux source (turbulence 'none', no "
                            "tiled land) — diurnal CAPE correction inert "
                            "for this run."
                        )
                        self._capdcycl_notice_done = True
                    _conv_cfg = _conv_cfg._replace(use_ifs_capdcycl=False)
                _need_land = getattr(_conv_cfg, "use_ifs_land_rhebc", False)
                _need_sfc_inputs = (
                    _icon or getattr(_conv_cfg, "use_ifs_shallow_closure", False)
                    or getattr(_conv_cfg, "use_ifs_capdcycl", False)
                )
                if _icon and not _have_sfc_source:
                    raise ValueError("ICON convection needs prescribed, tiled, or bulk surface heat fluxes")
                if _need_land and not _need_sfc_inputs:
                    _extra_conv = dict(land_frac=(
                        ad.flatten_2d(self.f_land)
                        if self.f_land is not None
                        else jnp.zeros((ad.ncol,), dtype=T_col.dtype)))
                if _need_sfc_inputs:
                    # Unreachable-without-source by construction: shallow
                    # raised above and capdcycl downgraded; keep a hard
                    # assert as the tripwire (fail loud, not silent).
                    assert _have_sfc_source, (
                        "surface-flux path entered without a source — "
                        "guard ordering regressed"
                    )
                    _T_low = T_col[:, -1]
                    _q_low = q_v_col[:, -1]
                    _u_low = u_conv_col[:, -1]
                    _v_low = v_conv_col[:, -1]
                    # SAME density the applied-flux path uses (lowest FULL
                    # level, not p_s — codex R1 #3).  Derived locally:
                    # rho_col_phys is only bound later / in other branches
                    # (codex R2 #1 UnboundLocalError).
                    _rho_low = p_full_col[:, -1] / (
                        constants.R_d * jnp.maximum(_T_low, 1.0))
                    if _prescribed_heat:
                        # A prescribed (coupler / ERA5) heat flux is the
                        # authoritative surface flux for EVERY consumer: the
                        # convective closure sees the same boundary the
                        # turbulence scheme applies, not a bulk estimate.
                        _shf_c = ad.flatten_2d(sfc_shflx_override)
                        _lhf_c = ad.flatten_2d(sfc_lhflx_override)
                    elif self.surface_tiled and self.f_land is not None:
                        # SAME mosaic arguments as the turbulence path
                        # (beta-limited land evaporation + multilayer q_sfc
                        # override — codex R1 #2: omitting them treated land
                        # as saturated and overstated the supply).
                        _q_sfc_land_ml = (
                            self._land_qsfc_multilayer(
                                land_ml, T_land, p_s,
                                land_ml_params=land_ml_params)
                            if land_ml is not None else None
                        )
                        _, _, _shf_c, _lhf_c, _ = self._tiled_surface_flux(
                            _u_low, _v_low, _T_low, _q_low, _rho_low,
                            sst, sic, T_land, p_s,
                            beta_land=beta_land, T_ice_skin=T_ice_skin,
                            q_sfc_land_override=_q_sfc_land_ml,
                            z_low=_lowest_level_height(z_full_col, z_half_col))
                    else:
                        from legoesm.atmosphere.physics.turbulence.surface_layer import (  # noqa: E501
                            surface_fluxes_at_lowest_level)
                        _T_sfc_c = ad.flatten_2d(T_sfc)
                        _q_sfc_c = ad.flatten_2d(
                            saturation_specific_humidity(T_sfc, p_s))
                        _, _, _shf_c, _lhf_c, _ = (
                            surface_fluxes_at_lowest_level(
                                _u_low, _v_low, _T_low, _q_low,
                                _T_sfc_c, _q_sfc_c, _rho_low,
                                self.turbulence_config.surface,
                                _lowest_level_height(z_full_col, z_half_col)))
                    _land_c = (
                        ad.flatten_2d(self.f_land)
                        if self.f_land is not None
                        else jnp.zeros((ad.ncol,), dtype=T_col.dtype))
                    _extra_conv = dict(
                        shf_w_m2=_shf_c, lhf_w_m2=_lhf_c,
                        dT_dt_rad=ad.flatten_3d(dT_dt_rad),
                        land_frac=_land_c)
                if icon_koe:
                    _extra_conv.update(icon_koe=True, koe_config=koe_config)
                if _icon:
                    mask = self.icon_mtnmask if icon_mtnmask is None else icon_mtnmask
                    if mask is None:
                        raise ValueError(
                            "ICON convection requires an explicit mountain mask. "
                            "Build with phis (zero for flat terrain) or supply icon_mtnmask."
                        )
                    _icon_inputs = dict(
                        latitude_deg=jnp.degrees(lat_col),
                        mtnmask=ad.flatten_2d(jnp.asarray(mask)),
                        q_c=(jnp.zeros_like(T_col) if q_c is None else ad.flatten_3d(q_c)),
                        q_i=(jnp.zeros_like(T_col) if q_i is None else ad.flatten_3d(q_i)),
                    )
                    _extra_conv.update(self._shard_col_tree(_icon_inputs, ad.ncol)
                                       if self.column_mesh is not None else _icon_inputs)
                conv_out, conv_prog_out, _ = self.convection_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    u=u_conv_col, v=v_conv_col,
                    conv_prog_profile=conv_prog,
                    conv_stoch_state=_stoch_zero,
                    prng_key=None,
                    dt=dt, config=_conv_cfg,
                    moisture_convergence=mc_col,
                    **_extra_conv,
                )
            elif self._conv_scheme == "emanuel":
                # Emanuel: CONVECT FU/FV (read only with enable_cmt).
                conv_out, conv_prog_out = self.convection_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=conv_prog,
                    dt=dt, config=_conv_cfg,
                    u=u_conv_col, v=v_conv_col,
                )
            elif self._conv_scheme == "tiedtke":
                # WRF Tiedtke port (same inputs as the hydrostatic bridge):
                # qvften = this step's dynamics q_v tendency from the caller;
                # qvpblten / qfx = the previous step's turbulence (it runs
                # after convection here) riding the segment carry.
                if (dq_v_dt_dyn is None or turb_dq_v_prev is None
                        or evap_sfc_prev is None):
                    raise ValueError(
                        "convection='tiedtke' needs dq_v_dt_dyn, "
                        "turb_dq_v_prev and evap_sfc_prev; this caller "
                        "supplies "
                        f"{[n for n, v in (('dq_v_dt_dyn', dq_v_dt_dyn), ('turb_dq_v_prev', turb_dq_v_prev), ('evap_sfc_prev', evap_sfc_prev)) if v is None]} "
                        "as None")
                _omega = self._resolved_omega(
                    u, v, p_s, ad.ncol, nlev, _winds_on_t_grid,
                    "convection='tiedtke'")
                _z_full, _ = compute_heights_from_sigma(
                    T_col, p_half_col, q_v_col)
                conv_out, conv_prog_out = self.convection_fn(
                    T_col, q_v_col, p_full_col, p_half_col,
                    u_conv_col, v_conv_col, dt,
                    geopotential=constants.g * _z_full,
                    omega=_omega.astype(T_col.dtype),
                    dq_v_dt_dyn=ad.flatten_3d(dq_v_dt_dyn),
                    dq_v_dt_pbl=ad.flatten_3d(turb_dq_v_prev),
                    surface_moisture_flux=ad.flatten_2d(evap_sfc_prev),
                    land_frac=(ad.flatten_2d(self.f_land)
                               if self.f_land is not None else None),
                    sigma=jnp.broadcast_to(
                        self._sigma_coord.sigma_full,
                        (ad.ncol, nlev)).astype(T_col.dtype),
                    **({"icon_koe": True, "koe_config": koe_config} if icon_koe else {}),
                )
            elif _ctr.is_cmt_capable:
                # Zhang-McFarlane (CAM6): CMT winds, no MC kwarg; the
                # land fraction selects the c0 autoconversion
                # coefficient; the previous step's cloud-fraction carry
                # (CLUBB's PDF cloud fraction, None otherwise -> CAM's
                # (1 - cldfrc) = 1) feeds the rain evaporation; the
                # 40 hPa cap is fixed from the REFERENCE interfaces.
                conv_out, conv_prog_out = self.convection_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    u=u_conv_col, v=v_conv_col,
                    conv_prog_profile=conv_prog,
                    dt=dt, config=_conv_cfg,
                    land_frac=(
                        ad.flatten_2d(self.f_land)
                        if self.f_land is not None else None),
                    cld_frac=(None if cloud_fraction is None
                              else cloud_fraction.reshape(T_col.shape)),
                    pref_edge=self.sigma_half * constants.p_ref,
                    pblh=(None if pblh_prev is None
                          else ad.flatten_2d(pblh_prev)),
                )
            elif _ctr.is_w_grid_consumer:
                # Kain-Fritsch: resolved-w trigger.
                conv_out, conv_prog_out = self.convection_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    w_grid=w_grid_col,
                    u=u_conv_col, v=v_conv_col,
                    conv_prog_profile=conv_prog,
                    dt=dt, config=_conv_cfg,
                )
            else:
                # Plain profile carry (no current scheme: Emanuel has its own
                # branch above since #2266).
                conv_out, conv_prog_out = self.convection_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=conv_prog,
                    dt=dt, config=_conv_cfg,
                )
        elif _conv_cfg is not None and hasattr(_conv_cfg, 'M_c_init'):
            conv_out, conv_prog_out = self.convection_fn(
                T=T_col, q_v=q_v_col, p_full=p_full_col, p_half=p_half_col,
                M_c=conv_prog, dt=dt, config=_conv_cfg,
            )
        elif _conv_cfg is not None and hasattr(_conv_cfg, 'a_u_init'):
            conv_out, conv_prog_out = self.convection_fn(
                T=T_col, q_v=q_v_col, p_full=p_full_col, p_half=p_half_col,
                a_u=conv_prog, dt=dt, config=_conv_cfg,
            )
        elif _ctr.is_simple_mc_consumer:
            # Kuo: stateless leaf driven by the large-scale moisture
            # convergence, plus resolved w for the oracle's ``w_lcl>0``
            # gate (None → convergence-sign proxy).  Previously the
            # pipeline called Kuo without MC, leaving it permanently
            # quiescent on resolved grids (latent bug, fixed 2026-06-10).
            conv_out = self.convection_fn(
                T=T_col, q_v=q_v_col, p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=_conv_cfg,
                moisture_convergence=mc_col,
                w_grid=w_grid_col,
            )
        else:
            conv_out = self.convection_fn(
                T=T_col, q_v=q_v_col, p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=_conv_cfg,
            )
        dT_dt_conv = ad.unflatten_3d(conv_out.dT_dt)
        dq_v_dt_conv = ad.unflatten_3d(conv_out.dq_v_dt)
        # Convection no longer surfaces its own precip diagnostic. Its
        # detrained condensate joins the cloud-water bucket and is
        # routed through microphysics for proper sedimentation /
        # melting / evaporation; surface precipitation is owned by
        # ``micro_out.precipitation`` (read into ``precip_micro`` below).
        dq_c_dt_conv = ad.unflatten_3d(conv_out.dq_c_conv_dt)
        precip = jnp.zeros(shape_2d, dtype=T.dtype)

        # Microphysics (resolved kernel — no dispatch here)
        _sd = T.dtype  # inherit storage dtype from state arrays
        dT_dt_micro = jnp.zeros(shape_3d, dtype=_sd)
        dq_v_dt_micro = jnp.zeros(shape_3d, dtype=_sd)
        dq_c_dt = jnp.zeros(shape_3d, dtype=_sd)
        dq_r_dt = jnp.zeros(shape_3d, dtype=_sd)
        dq_i_dt = jnp.zeros(shape_3d, dtype=_sd)
        dq_s_dt = jnp.zeros(shape_3d, dtype=_sd)
        dq_g_dt = jnp.zeros(shape_3d, dtype=_sd)
        option_tendencies = None
        dN_c_dt = jnp.zeros(shape_3d, dtype=_sd)
        dN_r_dt = jnp.zeros(shape_3d, dtype=_sd)
        dN_i_dt = jnp.zeros(shape_3d, dtype=_sd)
        precip_micro = jnp.zeros(shape_2d, dtype=_sd)
        # FROZEN part of precip_micro [kg/m2/s] (F29): zeros without a
        # microphysics, None when the scheme does not publish it.
        frozen_micro = jnp.zeros(shape_2d, dtype=_sd)
        # Isolated saturation-adjustment condensation (q_v->q_c) for the joint
        # vapour donor clamp below; None unless the micro scheme exposes it.
        _micro_dq_v_to_qc = None
        # CFL sedimentation sub-steps the scheme required this step; None
        # unless the scheme publishes it (Morrison with sub-stepping on).
        _sed_req = None
        # Sundqvist's next-step gscond carry (grid shape); None otherwise.
        _sundqvist_carry = None

        if micro_out_ml is not None:
            dT_dt_micro = ad.unflatten_3d(micro_out_ml.dT_dt)
            dq_v_dt_micro = ad.unflatten_3d(micro_out_ml.dq_v_dt)
            dq_c_dt = ad.unflatten_3d(micro_out_ml.dq_c_dt)
            dq_r_dt = ad.unflatten_3d(micro_out_ml.dq_r_dt)
            precip_micro = ad.unflatten_2d(micro_out_ml.precipitation)
            frozen_micro = None  # the ML emulator publishes no phase split
            dq_i_dt = ad.unflatten_3d(micro_out_ml.dq_i_dt)
            dq_s_dt = ad.unflatten_3d(micro_out_ml.dq_s_dt)
            dq_g_dt = ad.unflatten_3d(micro_out_ml.dq_g_dt)
            dN_c_dt = ad.unflatten_3d(micro_out_ml.dN_c_dt)
            dN_r_dt = ad.unflatten_3d(micro_out_ml.dN_r_dt)
            dN_i_dt = ad.unflatten_3d(micro_out_ml.dN_i_dt)
        elif self.micro_fn is not None:
            from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
            q_c_col = ad.flatten_3d(q_c)
            q_r_col = ad.flatten_3d(q_r)
            # the column bridges' moist (virtual-temperature) density and
            # layer thickness (vote U1a; this lane used the dry p/(R_d T))
            from legoesm.atmosphere.physics._shared import (
                compute_layer_dz,
                compute_rho,
            )
            rho_col = compute_rho(T_col, p_full_col, q_v_col)
            dz_col = compute_layer_dz(T_col, p_half_col, q_v_col)
            if self.option_tracers:
                dz_col = jnp.diff(p_half_col, axis=-1) / (constants.g * rho_col)
            _z = jnp.zeros_like(q_c_col)
            # Aerosol-CCN specified droplet number: under specified-Nc
            # (``predict_Nc=False`` — the N_c carry slot exists for
            # double-moment schemes but is dead zeros, never evolved),
            # fill the N_c input with the Andreae (2009) AOD->CCN
            # diagnostic so ``effective_Nc(..., nc_specified_field=True)``
            # sees the aerosol-driven per-column value instead of the
            # constant Nc_0 — the aerosol -> microphysics link.  The
            # override is unconditional on the carry VALUE: gating on
            # ``N_c is None`` would silently skip every Morrison run
            # (the full moisture registry always allocates the N_c
            # tracer; codex review 2026-06-10 hypothesis confirmed).
            # Prognostic-Nc runs (predict_Nc=True) keep their carry.
            _nc_aer_wanted = (
                getattr(self.micro_config, "nc_from_aerosol", False)
                and not getattr(self.micro_config, "predict_Nc", False)
            )
            if _nc_aer_wanted and aerosol_od is None:
                # Fail fast at trace time: a configured aerosol-CCN
                # coupling with no aerosol field would silently feed
                # zero N_c (→ Nc_0 fallback) into every column —
                # exactly the silent no-op class the codex review
                # flagged.  ``aerosol_od`` is a static-None only when
                # the forcing pipeline was never wired.
                raise ValueError(
                    "nc_from_aerosol=True but no aerosol_od was passed "
                    "to physics_step_no_rad — enable external aerosol "
                    "forcing (--aerosol-forcing external) or disable "
                    "--aerosol-ccn."
                )
            _nc_aer_specified = _nc_aer_wanted and aerosol_od is not None
            if _nc_aer_specified:
                from legoesm.atmosphere.physics.microphysics.aerosol_activation import (  # noqa: E501
                    ccn_from_aod,
                )
                # Column AOD = sum of the per-layer ODs the forcing
                # pipeline distributed from the Kinne climatology
                # (~550 nm).  The Andreae fit uses AOT500; the
                # 500-vs-550 nm difference (~5-10 % for Angstrom
                # exponents 0.7-1.7) is well inside the fit's factor-2
                # scatter, so no spectral correction is applied.
                # ``aerosol_ccn_aod`` (tropospheric visible column, volcanic
                # excluded) replaces the sum when the driver supplies it.
                _aod_col = (jnp.sum(aerosol_od, axis=-1)       # (ncol,)
                            if aerosol_ccn_aod is None else aerosol_ccn_aod)
                _n_ccn = ccn_from_aod(_aod_col)                # (ncol,)
                _n_c_col = jnp.broadcast_to(
                    _n_ccn[:, None], q_c_col.shape,
                )
            else:
                _n_c_col = ad.flatten_3d(N_c) if N_c is not None else _z
            hydrometeors = HydrometeorState(
                q_c=q_c_col, q_r=q_r_col,
                q_i=ad.flatten_3d(q_i) if q_i is not None else _z,
                q_s=ad.flatten_3d(q_s) if q_s is not None else _z,
                q_g=ad.flatten_3d(q_g) if q_g is not None else _z,
                N_c=_n_c_col,
                N_r=ad.flatten_3d(N_r) if N_r is not None else _z,
                N_i=ad.flatten_3d(N_i) if N_i is not None else _z,
            )
            if (
                self.physics_parameterization is not None
                and getattr(self.physics_parameterization.model, "microphysics_scheme", "none")
                == "sundqvist"
                and "rain_survival_fraction" in predicted_micro
            ):
                from legoesm.atmosphere.physics.ml_parameterization import (
                    apply_predicted_sundqvist_rain_survival_fraction,
                )
                micro_out = apply_predicted_sundqvist_rain_survival_fraction(
                    predicted_micro["rain_survival_fraction"],
                    T=T_col,
                    q_v=q_v_col,
                    hydrometeors=hydrometeors,
                    p_full=p_full_col,
                    p_half=p_half_col,
                    rho=rho_col,
                    dz=dz_col,
                    dt=dt,
                    config=self.micro_config,
                    carries_q_i=q_i is not None,
                    cell_area=self._sundqvist_kwargs(
                        ad, None, cell_area).get("cell_area"),
                    prev_state=self._sundqvist_kwargs(
                        ad, None, cell_area, sundqvist_prev).get("prev_state"),
                )
            else:
                _sq_kw = self._sundqvist_kwargs(ad, q_i, cell_area,
                                                sundqvist_prev)
                from legoesm.atmosphere.physics._shared import (
                    diagnose_grid_w_from_omega,
                )
                from legoesm.atmosphere.physics.microphysics.config import (
                    ThompsonConfig,
                )
                from legoesm.atmosphere.physics.microphysics.integration import (
                    continuity_option_inputs,
                    number_per_mass_to_per_volume,
                    number_per_volume_to_per_mass,
                    option_tendency,
                    require_thompson_tracers,
                )
                def continuity_w(who):
                    return diagnose_grid_w_from_omega(
                        self._resolved_omega(
                            u, v, p_s, ad.ncol, nlev, _winds_on_t_grid, who),
                        T_col, p_full_col, q_v_col)

                def option_w():
                    from legoesm.grids.vertical import HybridSigmaPressureCoordinate
                    if isinstance(self._sigma_coord, HybridSigmaPressureCoordinate):
                        if host_omega is None:
                            raise ValueError(
                                f"microphysics={self._micro_scheme!r} on a hybrid grid "
                                "requires the dycore's native pressure velocity (host_omega)")
                        return diagnose_grid_w_from_omega(
                            ad.flatten_3d(host_omega), T_col, p_full_col, q_v_col)
                    return continuity_w(f"microphysics={self._micro_scheme!r}")

                if self.option_tracers:
                    names = tuple(t.name for t in self.option_tracers)
                    missing = [name for name in names if name not in (option_moisture or {})]
                    if missing:
                        raise ValueError(f"{self._micro_scheme!r} requires named tracers {missing}.")
                    columns = {name: ad.flatten_3d(option_moisture[name]) for name in names}
                    hydrometeors, option_kw = continuity_option_inputs(
                        hydrometeors, columns, dz_col, option_w,
                        phis, lat, self._micro_scheme)
                    _sq_kw.update(option_kw)
                if isinstance(self.micro_config, ThompsonConfig):
                    # the column bridges' full-registry refusal (vote W1a/Y2a)
                    require_thompson_tracers("thompson", [
                        k for k, x in (("q_v", q_v), ("q_c", q_c),
                                       ("q_r", q_r), ("q_i", q_i),
                                       ("q_s", q_s), ("q_g", q_g),
                                       ("N_c", N_c), ("N_r", N_r),
                                       ("N_i", N_i)) if x is not None])
                    # WRF Thompson reads the resolved w (votes H2/J6)
                    _sq_kw["w"] = option_w()
                # The per-mass N_c/N_r carry <-> every scheme's per-volume
                # numbers, with the column bridges' moist density (the
                # bridges always did this; this lane fed the carry raw to
                # every scheme but thompson).  The aerosol-CCN N_c is
                # already per volume (as the bridges' activated field).
                _rho_n = rho_col
                hydrometeors = hydrometeors._replace(
                    N_c=(hydrometeors.N_c if _nc_aer_specified else
                         number_per_mass_to_per_volume(hydrometeors.N_c, _rho_n)),
                    N_r=number_per_mass_to_per_volume(hydrometeors.N_r, _rho_n))
                if self.column_mesh is not None:
                    hydrometeors = self._shard_col_tree(hydrometeors, ad.ncol)
                    rho_col = self._shard_col_tree(rho_col, ad.ncol)
                    dz_col = self._shard_col_tree(dz_col, ad.ncol)
                    _sq_kw = self._shard_col_tree(_sq_kw, ad.ncol)
                micro_out = self.micro_fn(
                    T=T_col, q_v=q_v_col, hydrometeors=hydrometeors,
                    p_full=p_full_col, p_half=p_half_col,
                    rho=rho_col, dz=dz_col, dt=dt,
                    config=self.micro_config, **_sq_kw,
                )
                micro_out = micro_out._replace(
                    dN_c_dt=number_per_volume_to_per_mass(micro_out.dN_c_dt, _rho_n),
                    dN_r_dt=number_per_volume_to_per_mass(micro_out.dN_r_dt, _rho_n))
            dT_dt_micro = ad.unflatten_3d(micro_out.dT_dt)
            dq_v_dt_micro = ad.unflatten_3d(micro_out.dq_v_dt)
            dq_c_dt = ad.unflatten_3d(micro_out.dq_c_dt)
            dq_r_dt = ad.unflatten_3d(micro_out.dq_r_dt)
            precip_micro = ad.unflatten_2d(micro_out.precipitation)
            frozen_micro = (None if micro_out.precip_frozen is None
                            else ad.unflatten_2d(micro_out.precip_frozen))
            dq_i_dt = ad.unflatten_3d(micro_out.dq_i_dt)
            dq_s_dt = ad.unflatten_3d(micro_out.dq_s_dt)
            dq_g_dt = ad.unflatten_3d(micro_out.dq_g_dt)
            if self.option_tracers:
                option_tendencies = {
                    t.name: ad.unflatten_3d(option_tendency(micro_out, t.name))
                    for t in self.option_tracers}
            dN_c_dt = ad.unflatten_3d(micro_out.dN_c_dt)
            dN_r_dt = ad.unflatten_3d(micro_out.dN_r_dt)
            dN_i_dt = ad.unflatten_3d(micro_out.dN_i_dt)
            _sed_req = getattr(micro_out, "sed_substeps_required", None)
            if getattr(micro_out, "carry", None) is not None:
                _sundqvist_carry = {
                    k: (ad.unflatten_2d(v) if k == "zc_p_s_prev"
                        else ad.unflatten_3d(v))
                    for k, v in micro_out.carry.items()}
            if _sed_req is not None:
                _sed_req = ad.unflatten_2d(_sed_req)
            _c = micro_out.dq_v_to_qc_dt
            _micro_dq_v_to_qc = (
                ad.unflatten_3d(_c) if _c is not None else None)

        # NOTE: the JOINT vapour donor clamp (codex cycle-3) is applied later,
        # AFTER convection + turbulence + GWD are summed into the total
        # tendencies (see "JOINT vapour donor clamp" just before the
        # PhysicsOutput return).  It must see EVERY same-step vapour sink —
        # convection AND turbulence drying (codex#4 round-2 HIGH) — not just
        # convection, so it can only be applied on the assembled totals.

        # --- Budget-ledger capture: microphysics + convection rows ---------
        # Taken HERE because dq_c_dt/dq_r_dt/... still hold the MICRO-ONLY
        # values (the convective detrainment is merged just below and the
        # donor clamp adjusts them at the end).  Ledger sign convention:
        # positive = the process adds water/dry enthalpy to the column
        # (process_ledger module docstring).
        if self.budget_ledger:
            from legoesm.core.process_ledger import ledger_entry
            _bl_dsigma = self.sigma_half[1:] - self.sigma_half[:-1]
            # left-to-right as before (bit-identical for non-P3 schemes)
            _bl_mq = dq_v_dt_micro + dq_c_dt + dq_r_dt + dq_i_dt
            if "q_s" in self._condensate_mass:
                _bl_mq = _bl_mq + dq_s_dt
            if "q_g" in self._condensate_mass:
                _bl_mq = _bl_mq + dq_g_dt
            if option_tendencies and "q_h" in option_tendencies:
                _bl_mq = _bl_mq + option_tendencies["q_h"]
            _bl_micro = ledger_entry(
                _bl_mq,
                dT_dt_micro, p_s, _bl_dsigma, area=self._ledger_area)
            # Convection's column store contribution: vapour tendency plus —
            # for detraining (mass-flux) schemes only — the anvil condensate
            # routed into q_c below.  The in-updraft rain (dq_r_conv_dt) and
            # the adjustment-scheme condensate go straight to surface precip,
            # i.e. they LEAVE the column and correctly do not appear here: a
            # conserving scheme's water row equals −(its surface precip).
            _bl_conv_q = dq_v_dt_conv + (
                dq_c_dt_conv if _ctr.detrains_to_cloud
                else jnp.zeros_like(dq_v_dt_conv))
            # detrained precipitation handed to the rain/snow species stays
            # in the column (IFS PSNDE)
            for _detr in (getattr(conv_out, "dq_r_detr_dt", None),
                          getattr(conv_out, "dq_s_detr_dt", None),
                          getattr(conv_out, "dq_i_conv_dt", None)):
                if _detr is not None:
                    _bl_conv_q = _bl_conv_q + ad.unflatten_3d(_detr)
            _bl_conv = ledger_entry(_bl_conv_q, dT_dt_conv, p_s, _bl_dsigma,
                                    area=self._ledger_area)

        # Convection→microphysics coupling: TRUE detrainment (plume / mass-flux
        # schemes, ``detrains_to_cloud``) adds convective condensate to the
        # cloud-water tendency; microphysics processes the augmented bucket on
        # the next step (operator splitting), giving proper autoconversion /
        # sedimentation / evaporation for convective rain.
        #
        # An ADJUSTMENT scheme (Betts-Miller sbm / dca / Kuo) instead produces a
        # column-net DRYING that is convective PRECIPITATION, not lingering
        # grid-scale cloud water.  Routing it into q_c let q_c accumulate ~100x
        # (in-cloud LWP -> tens of kg/m2, planetary albedo ~0.85, net TOA loss
        # ~-190 W/m2, runaway cold drift / OLR collapse) because Kessler
        # autoconversion cannot rain out a convective-precip-rate source.  So
        # precipitate the column-integrated convective condensate DIRECTLY: the
        # latent heat is already in ``dT_dt_conv`` (energy-neutral) and the
        # column water removed equals the added precip (mass-conserving).
        if _ctr.detrains_to_cloud:
            dq_c_dt = dq_c_dt + dq_c_dt_conv
            _dqi_conv = getattr(conv_out, "dq_i_conv_dt", None)
            if _dqi_conv is not None:
                if q_i is None:
                    raise ValueError(
                        "convection detrains cloud ice (WRF Tiedtke) but this "
                        "run carries no q_i species")
                dq_i_dt = dq_i_dt + ad.unflatten_3d(_dqi_conv)
            # #832: mass-flux schemes (bechtold/tiedtke) SPLIT the detrained
            # condensate by ``precip_efficiency``: ``dq_c_conv_dt`` = anvil cloud
            # (added to q_c above -> microphysics next step) and ``dq_r_conv_dt``
            # = in-updraft rain that falls out THIS step.  The pipeline consumed
            # ONLY ``dq_c_conv_dt``, so the rain fraction (default 70%) vanished
            # from the water budget while its condensation latent heat stayed in
            # ``dT_dt_conv`` -> near-zero convective surface precip and an
            # upper-tropospheric warm drift (detrainment-level +30 K).
            # Precipitate the in-updraft rain DIRECTLY (it is already a falling
            # species, not lingering grid cloud water).
            #   SIGN: ``dq_r_conv_dt >= 0`` is a rain SOURCE [kg/kg/s] (tiedtke/
            #     bechtold docstring), so the column-integrated rain formed
            #     ``sum(dq_r_conv_dt*dp/g) >= 0`` leaves as surface precip
            #     (positive-down); the ``maximum(.,0)`` is a defensive floor.
            #   ENERGY: neutral — the condensation latent heat of ALL condensate
            #     (cloud + rain) is already in ``dT_dt_conv`` (the scheme heated
            #     on condensation); precipitating the liquid adds no heat.
            #   MASS: NO ADDITIONAL leak — ``dq_r_conv_dt`` is EXACTLY the fraction
            #     split off ``dq_c_conv_dt`` by ``precip_efficiency`` in the scheme
            #     (tiedtke.py), and we precipitate exactly that field, so the water
            #     the scheme diverted to rain now reaches the surface instead of
            #     vanishing.  (The absolute column budget is only as tight as
            #     Tiedtke's underlying mass-flux solve — the default "advective"
            #     path conserves to truncation order, not machine-exact — but that
            #     residual pre-dates and is independent of this routing fix.)
            # None for schemes/efficiencies that emit no separate rain species
            # (precip_efficiency=0) -> no-op, byte-identical.
            if conv_out.dq_r_conv_dt is not None:
                dq_r_dt_conv = ad.unflatten_3d(conv_out.dq_r_conv_dt)
                _dp_r = self.sigma_coord.layer_thickness_dp(p_s)
                precip_conv_rain = jnp.maximum(
                    jnp.sum(dq_r_dt_conv * _dp_r / constants.g, axis=-1),
                    0.0)  # (..., n, n) kg/m2/s in-updraft rain to the surface
                precip = precip + precip_conv_rain
            # Detrained precipitation (IFS PSNDE) goes to the host's rain and
            # snow species, as CUDTDQN hands it to the grid-scale cloud
            # scheme; its condensation heat is already in dT_dt_conv.
            _detr_r = getattr(conv_out, "dq_r_detr_dt", None)
            _detr_s = getattr(conv_out, "dq_s_detr_dt", None)
            if _detr_r is not None or _detr_s is not None:
                if q_s is None:
                    raise ValueError(
                        "convection detrains rain and snow (IFS PSNDE) but "
                        "this run carries no snow species")
                dq_r_dt = dq_r_dt + ad.unflatten_3d(_detr_r)
                if "q_s" in self._condensate_mass:
                    dq_s_dt = dq_s_dt + ad.unflatten_3d(_detr_s)
                else:
                    # q_s holds rime mass (P3): the snow joins the one free
                    # ice category, number and rime unchanged (vote
                    # 2026-12-03 V3: author/GLM/codex a, b, b)
                    dq_i_dt = dq_i_dt + ad.unflatten_3d(_detr_s)
        else:
            # Convective precip = the column-net VAPOUR sink of the convective
            # tendency (mass-EXACT for every adjustment scheme: water removed
            # from q_v == surface precip, independent of how a scheme defines
            # its dq_c_conv_dt — sbm/dca rescale it to this, but Kuo's
            # heating-derived condensate does not equal it exactly).
            _dp = self.sigma_coord.layer_thickness_dp(p_s)
            precip_conv = jnp.maximum(
                -jnp.sum(dq_v_dt_conv * _dp / constants.g, axis=-1),
                0.0)  # (..., n, n) kg/m2/s
            precip = precip + precip_conv

        # Boundary layer surface exchange (grid-agnostic: uses [..., -1] indexing).
        #
        # Surface scalar exchange must be applied EXACTLY ONCE per step.
        # When a turbulence scheme (Smagorinsky/Louis/TKE/YSU/HB/CLUBB-lite/
        # EDMF) or the joint physics_parameterization is active, surface
        # heat/moisture flux is the bottom BC of the implicit vertical-
        # diffusion solve inside turbulence — applying the bulk BL kick
        # here on top of that double-counts the flux and roughly doubles
        # the effective surface drag/heating (audit 2026-05-12 HIGH #2).
        #
        # Strategy: always compute bulk shflx/lhflx for diagnostics so the
        # output struct has well-defined values, but only inject the
        # bottom-layer T/q kick when no turbulence scheme owns surface
        # exchange.  If turbulence is active, its TurbulenceOutput.shflx /
        # lhflx overrides the bulk values further below.
        # Implicit over ``dt`` (the interval this tendency is applied over):
        # sensible heat never carries the lowest layer past T_sfc.
        from legoesm.atmosphere.physics.turbulence.surface_layer import (
            bottom_layer_surface_kick, implicit_bulk_surface_fluxes)
        dp_low = self.sigma_coord.layer_thickness_dp(p_s)[..., -1]
        shflx, lhflx = implicit_bulk_surface_fluxes(
            T[..., -1], q_v[..., -1], u[..., -1], v[..., -1],
            self.sigma_coord.pressure_at_full(p_s)[..., -1], p_s, T_sfc,
            _C_H, _C_E, dp_low, dt)
        evap_sfc = None   # the water flux actually applied to the column (set below)

        turb_owns_surface = (
            self.turbulence_fn is not None
            or self.physics_parameterization is not None
        )

        # --- SHARED / PRESCRIBED surface fluxes (coupler-authoritative) ------
        # When the coupled driver supplies the tile-blended surface SH/LH (its
        # bulk scheme, q_sfc = 0.98*q_sat mixing ratio, ocean-tile C_H/C_E),
        # the atmosphere DISCARDS its own bulk estimate and uses the coupler's
        # numbers so the heat + water leaving the atmosphere EQUALS what the
        # coupler feeds the ocean (the air-sea budget closes).  ``None`` vs
        # array is a STATIC structural choice (set once by the driver closure
        # for the whole run), so a Python ``if`` is correct here -- the JAX
        # feature-gating exception (NOT a data-dependent jnp.where, which would
        # trace both branches).  Sign convention: the heat-flux overrides are
        # [W/m2, positive UP = surface->atmosphere], identical to the bulk
        # ``shflx``/``lhflx`` they replace, and the stress overrides are [Pa,
        # stress ON THE ATMOSPHERE] (positive stress accelerates the air), so
        # the bottom-level T/q/momentum kicks and the returned PhysicsOutput
        # diagnostics are sign-consistent with the ocean side (which applies
        # q_net = ... - shflx - lhflx, i.e. the SAME positive-up fluxes as a
        # heat SINK on the ocean).
        #
        # Phase 2: a prescribed flux (heat AND momentum, coupler or ERA5) is
        # now ALSO the lower boundary condition of a running turbulence
        # scheme — folded into the kernel config below via
        # fold_prescribed_surface_fluxes (the kernels apply
        # config.surface.prescribed_* through
        # surface_layer.compute_surface_fluxes -> _apply_prescribed_scalar_
        # fluxes: heat replaced, stress replaced and ustar rebuilt) — so the
        # former "incompatible with a turbulence scheme" ValueError is gone:
        # the prescribed flux REPLACES the scheme's own bulk flux instead of
        # double-counting it.
        _flux_override = (
            sfc_shflx_override is not None and sfc_lhflx_override is not None
        )
        _prescribed_sfc_flux = (
            _flux_override
            or sfc_taux_override is not None
            or sfc_tauy_override is not None
        )
        if _prescribed_sfc_flux and self.physics_parameterization is not None:
            # The joint learned parameterization owns its surface exchange
            # inside the learned kernel; there is no hook to inject a
            # prescribed lower BC — fail LOUDLY rather than silently drop the
            # coupler/ERA5 flux (CLAUDE.md: no silent degradation).
            raise ValueError(
                "Prescribed surface fluxes (sfc_shflx_override / "
                "sfc_lhflx_override / sfc_taux_override / sfc_tauy_override) "
                "have no hook into the joint learned physics_parameterization: "
                "its surface exchange lives inside the learned kernel and "
                "cannot yet ingest a prescribed lower boundary condition."
            )
        if (sfc_shflx_override is None) != (sfc_lhflx_override is None):
            # Heat is prescribed as a pair too: half of it would fold into a
            # turbulence kernel but be ignored on the bulk path.
            raise ValueError(
                "physics_step_no_rad: surface heat-flux overrides must be "
                "prescribed as a pair (sfc_shflx_override AND "
                "sfc_lhflx_override) — only one was given."
            )
        if sfc_evap_override is not None and sfc_lhflx_override is None:
            raise ValueError(
                "physics_step_no_rad: sfc_evap_override (the tiles' water flux) "
                "needs sfc_lhflx_override (the physical latent heat those tiles "
                "charged) alongside it; the heat consumers must not re-derive "
                "one from the other."
            )
        if (sfc_taux_override is None) != (sfc_tauy_override is None):
            # Stress is a vector: prescribing only one component would leave
            # the other at the scheme's own estimate — a caller bug.
            raise ValueError(
                "physics_step_no_rad: surface stress overrides must be "
                "prescribed as a pair (sfc_taux_override AND "
                "sfc_tauy_override) — only one component was given."
            )
        if self.surface_bulk_scheme == "none":
            # ExperimentConfig.surface_bulk_scheme="none": no surface exchange.
            # validate_strict rejects it next to any scheme that owns surface
            # fluxes; a prescribed flux here would be a second, contradicting
            # surface choice, so refuse it rather than pick one.
            if _prescribed_sfc_flux or turb_owns_surface:
                raise ValueError(
                    "surface_bulk_scheme='none' but this step was given "
                    "prescribed surface fluxes or a scheme that owns surface "
                    "exchange; 'none' means no surface fluxes at all.")
            shflx = jnp.zeros_like(shflx)
            lhflx = jnp.zeros_like(lhflx)
        if _flux_override and not turb_owns_surface:
            # Bulk path only.  With a turbulence scheme the config fold below
            # makes the prescribed flux the kernel's lower BC, and the
            # kernel's own TurbulenceOutput.shflx/lhflx (the prescribed
            # values) take over the diagnostics further below.
            shflx = sfc_shflx_override
            lhflx = sfc_lhflx_override

        dT_dt = dT_dt_rad + dT_dt_conv + dT_dt_micro
        dq_v_dt = dq_v_dt_conv + dq_v_dt_micro

        # Apply the bottom-level surface kick from the (implicit) bulk path OR
        # the coupler override — only when NO scheme owns surface exchange
        # (``not turb_owns_surface``); a turbulence scheme instead receives
        # the prescribed flux as its diffusion bottom BC via the config fold
        # below, never both (that would double-count the flux).
        if not turb_owns_surface:
            # The coupler's water flux when given; else the inverse of the SAME
            # L_v(T_sfc) the bulk law charged (surface_layer.surface_moisture_flux).
            dT_BL, dq_BL, evap_sfc = bottom_layer_surface_kick(
                shflx, lhflx, T_sfc, dp_low, evap=sfc_evap_override)
            dT_dt = dT_dt.at[..., -1].add(dT_BL)
            dq_v_dt = dq_v_dt.at[..., -1].add(dq_BL)

        # Momentum tendencies from turbulence and GWD
        du_dt = jnp.zeros(shape_3d, dtype=_sd)
        dv_dt = jnp.zeros(shape_3d, dtype=_sd)
        # Sum over the process-split wind parts of (du_i^2 + dv_i^2): the
        # splitting cross-work closure after the last wind add needs it.
        _wind_sq = jnp.zeros(shape_3d, dtype=_sd)
        if self._conv_scheme == "tiedtke" or (
                (self._conv_scheme == "zhang_mcfarlane" or _icon)
                and conv_out.du_dt_conv is not None):
            # WRF Tiedtke cumulus friction (cududv, RUCUTEN/RVCUTEN) and the
            # ZM / CAM6 momtran CMT (flux form, column-conserving; its seten
            # KE-dissipation heating is already in conv_out.dT_dt) act on the
            # resolved winds, as in WRF / CAM.
            # ICON likewise includes the work of its momentum tendencies in
            # its heating. Apply those tendencies alongside that heating.
            # The finite-step cross-work this process split leaves between
            # momtran's seten and the other wind parts is heated by the
            # splitting closure after the last wind add (#2846).
            # KNOWN NON-CONSERVING PATH (RULE 0, vote Q1 B/C/B): the compiled
            # lat-lon lane lifts these cell-centre increments onto the C-grid
            # faces with no heating correction, so seten (closed against the
            # CELL KE) misses the dycore's TRiSK FACE KE and face column
            # momentum: -2.6e-4 W/m2 global, 0.56 W/m2 max column, 3.4 %
            # relative, measured ONLY on the 16x32 L8, 600 s, fp64 noisy-wind
            # fixture of test_pipeline_profile_convection::
            # test_zm_cmt_latlon_face_lift_gap_recorded (production size
            # unmeasured); shared by every physics wind tendency; #2862.
            _du_i = ad.unflatten_3d(conv_out.du_dt_conv)
            _dv_i = ad.unflatten_3d(conv_out.dv_dt_conv)
            du_dt, dv_dt = du_dt + _du_i, dv_dt + _dv_i
            _wind_sq = _wind_sq + _du_i ** 2 + _dv_i ** 2

        # Prescribed surface MOMENTUM flux, bulk path: the coupler/ERA5 stress
        # ON THE ATMOSPHERE [Pa] accelerates the lowest layer — the sign
        # convention of implicit_vertical_diffusion's positive-up surface flux
        # (positive stress on the atmosphere accelerates the air).  When a
        # turbulence scheme runs this kick is NOT applied: the stress is
        # folded into the kernel config below and applied as the diffusion's
        # lower BC (both would double-count the surface drag).
        if sfc_taux_override is not None and not turb_owns_surface:
            _du_s = constants.g * sfc_taux_override / dp_low
            _dv_s = constants.g * sfc_tauy_override / dp_low
            du_dt = du_dt.at[..., -1].add(_du_s)
            dv_dt = dv_dt.at[..., -1].add(_dv_s)
            _wind_sq = _wind_sq.at[..., -1].add(_du_s ** 2 + _dv_s ** 2)

        if (self.turbulence_fn is not None and turb_out is None) or self.gwd_fn is not None:
            u_col = ad.flatten_3d(u)
            v_col = ad.flatten_3d(v)
            rho_col_phys = p_full_col / (constants.R_d * T_col)
            if z_full_col is None or z_half_col is None:
                from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
                z_full_col, z_half_col = compute_heights_from_sigma(T_col, p_half_col)

        if turb_out is not None:
            _du_i = ad.unflatten_3d(turb_out.du_dt)
            _dv_i = ad.unflatten_3d(turb_out.dv_dt)
            du_dt, dv_dt = du_dt + _du_i, dv_dt + _dv_i
            _wind_sq = _wind_sq + _du_i ** 2 + _dv_i ** 2
            dT_dt = dT_dt + ad.unflatten_3d(turb_out.dT_dt)
            dq_v_dt = dq_v_dt + ad.unflatten_3d(turb_out.dq_v_dt)
            # Surface flux diagnostic comes from the stability-dependent
            # surface layer inside the turbulence scheme rather than the
            # bulk-formula placeholder.
            if getattr(turb_out, 'shflx', None) is not None:
                shflx = ad.unflatten_2d(turb_out.shflx)
            if getattr(turb_out, 'lhflx', None) is not None:
                lhflx = ad.unflatten_2d(turb_out.lhflx)
            if getattr(turb_out, 'evap_sfc', None) is not None:
                evap_sfc = ad.unflatten_2d(turb_out.evap_sfc)
            elif getattr(turb_out, 'lhflx', None) is not None:
                # A kernel that replaced lhflx without publishing its water: the
                # bulk kick's value would now pair with the wrong heat -- report
                # absence, never a stale pair.  (The mirror case, water without
                # lhflx, keeps the bulk heat: no in-tree kernel does it and each
                # leg stays individually truthful.)
                evap_sfc = None
        elif self.turbulence_fn is not None:
            surface_rho = rho_col_phys[:, -1]
            surface_z_low = _lowest_level_height(z_full_col, z_half_col)
            if icon_vdiff:
                from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho
                if q_v is None or q_c is None or phis is None or u is None or v is None:
                    raise ValueError("icon_vdiff needs q_v, q_c, winds and surface geopotential")
                z_full_col, z_half_col = compute_heights_from_sigma(
                    T_col, p_half_col, q_v=q_v_col)
                rho_col_phys = compute_rho(T_col, p_full_col, q_v=q_v_col)
                # With a unified slab, keep the exact bulk inputs its SEB
                # debits. The ICON interior still uses moist heights.
                if not (self.land_interface_flux == "unified"
                        and T_land is not None and land_ml is None):
                    surface_rho = rho_col_phys[:, -1]
                    surface_z_low = _lowest_level_height(z_full_col, z_half_col)
            T_sfc_col = ad.flatten_2d(T_sfc)
            q_sat_sfc_col = ad.flatten_2d(
                saturation_specific_humidity(T_sfc, p_s)
            )
            _turb_kwargs = dict(
                u=u_col, v=v_col, T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                z_full=z_full_col, z_half=z_half_col,
                T_sfc=T_sfc_col, q_sfc=q_sat_sfc_col,
                rho=rho_col_phys, dt=dt, config=self.turbulence_config,
            )
            # Tiled (mosaic) surface flux: compute the surface turbulent flux
            # PER TILE (ocean bulk scheme on ocean, land Monin-Obukhov on
            # land) and inject it as the BL bottom boundary condition, rather
            # than running one scheme on the blended surface temperature.
            # Restricted to the kernels that accept the injected ``surface_flux``
            # tuple by ExperimentConfig.validate_strict.
            # ``beta_land`` (None unless the soil-water bucket is active)
            # soil-moisture-limits the land tile's latent flux.
            _tiled_water = None
            icon_tiles = None
            native_land = None
            land_z0 = None
            tile_land_fraction = self.f_land if land_fraction is None else land_fraction
            if icon_vdiff and land_ml is not None:
                from legoesm.land.multilayer_land import static_land_roughness
                if icon_vdiff_land is None:
                    raise ValueError("icon_vdiff needs the held multilayer land exchange")
                land_z0, _ = static_land_roughness(
                    self.land_ml_params if land_ml_params is None else land_ml_params,
                    self.land_ml_cfg, ad.ncol)
                sh, lh, evap, humidity, km, kh = icon_vdiff_land.T
                native_land = (sh, lh, evap, km, kh)
            if ((self.surface_tiled or native_land is not None)
                    and tile_land_fraction is not None and T_land is not None):
                # MULTILAYER land: override the land-tile surface humidity with
                # the land model's soil-moisture-throttled q_sfc so the BL
                # latent flux is not the beta=1 saturated potential rate.
                _q_sfc_land_ml = (
                    self._land_qsfc_multilayer(land_ml, T_land, p_s,
                                               land_ml_params=land_ml_params)
                    if land_ml is not None else None
                )
                if native_land is not None:
                    _q_sfc_land_ml = ad.unflatten_2d(
                        jnp.where(kh > 0, humidity, ad.flatten_2d(_q_sfc_land_ml)))
                tiled = self._tiled_surface_flux(
                    u_col[:, -1], v_col[:, -1], T_col[:, -1], q_v_col[:, -1],
                    surface_rho, sst, sic, T_land, p_s,
                    beta_land=beta_land, q_sfc_land_override=_q_sfc_land_ml,
                    T_ice_skin=T_ice_skin,
                    z_low=surface_z_low,
                    return_water=True, return_exchange=icon_vdiff,
                    native_land_exchange=native_land, land_z0=land_z0,
                    land_fraction=tile_land_fraction,
                )
                _turb_kwargs["surface_flux"], _tiled_water = tiled[:2]
                if icon_vdiff:
                    from legoesm.atmosphere.physics.turbulence.icon_vdiff import icon_vdiff_tiles
                    icon_tiles = icon_vdiff_tiles(
                        tiled[2], T_col[:, -1], q_v_col[:, -1], surface_rho)
            # --- prescribed surface flux = the scheme's lower BC -------------
            # Fold the coupler/ERA5 overrides (grid-shaped; flattened to
            # (ncol,) here with the adapter) into the kernel config for THIS
            # call only — the stored ``self.turbulence_config`` is never
            # mutated (NamedTuple._replace copy).  The kernels apply
            # config.surface.prescribed_* as the diffusion's lower boundary
            # condition, so the prescribed flux REPLACES the scheme's own bulk
            # surface flux.  A tiled-surface bulk ``surface_flux`` tuple formed
            # above is exactly what the prescribed flux replaces — drop it
            # (injecting both would double-count / silently disagree).
            #
            # The moisture BC: the coupler's water when it prescribes it; else,
            # on the mosaic path, the per-tile-inverted water blend (a mixed
            # cell's blended heat over one L_v(T_blend) is not the summed tile
            # water) -- folded EVEN WITH NO OVERRIDES, paired with the tiled
            # blended heat the kernel reads from the tuple; a heat override
            # keeps the kernel's own L_v(T_sfc) inverse of that override.
            _fold_lhflx = (None if sfc_lhflx_override is None
                           else ad.flatten_2d(sfc_lhflx_override))
            if sfc_evap_override is not None:
                _fold_evap = ad.flatten_2d(sfc_evap_override)
            elif _tiled_water is not None and sfc_lhflx_override is None:
                _fold_evap = _tiled_water
                _fold_lhflx = _turb_kwargs["surface_flux"][3]
            else:
                _fold_evap = None
            if _prescribed_sfc_flux or _fold_evap is not None:
                from legoesm.atmosphere.physics.turbulence.integration import (
                    fold_prescribed_surface_fluxes
                )
                from legoesm.atmosphere.physics.turbulence.surface_layer import (
                    prescribed_into_surface_flux,
                )
                if _prescribed_sfc_flux and "surface_flux" in _turb_kwargs:
                    # The tiled tuple is what the kernel will read, so the
                    # prescribed components replace THEIR slots in it and
                    # the unprescribed ones (e.g. the tiled stress when the
                    # coupler prescribes heat only) survive.
                    _turb_kwargs["surface_flux"] = prescribed_into_surface_flux(
                        _turb_kwargs["surface_flux"], surface_rho,
                        shflx=(None if sfc_shflx_override is None
                               else ad.flatten_2d(sfc_shflx_override)),
                        lhflx=_fold_lhflx,
                        tau_x=(None if sfc_taux_override is None
                               else ad.flatten_2d(sfc_taux_override)),
                        tau_y=(None if sfc_tauy_override is None
                               else ad.flatten_2d(sfc_tauy_override)),
                    )
                _turb_kwargs["config"] = fold_prescribed_surface_fluxes(
                    self.turbulence_config,
                    shflx_w_m2=(
                        None if sfc_shflx_override is None
                        else ad.flatten_2d(sfc_shflx_override)
                    ),
                    lhflx_w_m2=_fold_lhflx,
                    evap_kg_m2_s=_fold_evap,
                    tau_x_pa=(
                        None if sfc_taux_override is None
                        else ad.flatten_2d(sfc_taux_override)
                    ),
                    tau_y_pa=(
                        None if sfc_tauy_override is None
                        else ad.flatten_2d(sfc_tauy_override)
                    ),
                )
            if self._turb_energy_field == "icon_turb_state":
                from legoesm.atmosphere.physics._shared import compute_rho
                from legoesm.atmosphere.physics.turbulence.icon_turb import (
                    IconTurbColumn, icon_turb_column_step, icon_turb_surface,
                )
                from legoesm.grids.horizontal_kinematics import horizontal_deformation_divergence

                if not _winds_on_t_grid:
                    raise ValueError("ICON turbulence requires winds on the physics grid")
                if q_c is None:
                    raise ValueError("ICON turbulence requires atmospheric cloud liquid")
                z_full, z_half = compute_heights_from_sigma(T_col, p_half_col, q_v=q_v_col)
                column = IconTurbColumn(
                    u_col, v_col, T_col, q_v_col, ad.flatten_3d(q_c),
                    p_full_col, p_half_col, z_full, z_half,
                    compute_rho(T_col, p_full_col, q_v=q_v_col),
                    jnp.diff(p_half_col, axis=-1) / constants.g,
                )
                land = self.f_land
                if land is None and getattr(self, "run_has_no_land", False):
                    land = jnp.zeros_like(p_s)
                surface, l_hori = icon_turb_surface(
                    _turb_kwargs["config"], self._grid, T_sfc_col, q_sat_sfc_col,
                    land_frac=land, forcing={"sea_ice_frac": sic})
                if isinstance(self._grid, SingleColumnGrid):
                    # KNOWN DIFFERENCE: the isolated column has zero resolved
                    # horizontal deformation and divergence.
                    hdef2 = hdiv = jnp.zeros_like(u)
                else:
                    hdef2, hdiv = horizontal_deformation_divergence(u, v, self._grid)
                turb_out, icon_turb_out = icon_turb_column_step(
                    _turb_kwargs["config"], column, surface, icon_turb_state,
                    dt=dt, l_hori=l_hori, coord=self.sigma_coord,
                    hdef2=ad.flatten_3d(hdef2), hdiv=ad.flatten_3d(hdiv),
                    surface_flux=_turb_kwargs.get("surface_flux"),
                )
            elif icon_vdiff:
                from legoesm.atmosphere.physics.turbulence.integration import (
                    icon_vdiff_single_surface, icon_vdiff_surface_humidity,
                )
                if icon_tiles is None:
                    ps_col = ad.flatten_2d(p_s)
                    q_sat_sfc_col = icon_vdiff_surface_humidity(
                        T_sfc_col, ps_col, ps_col,
                        None if tile_land_fraction is None else ad.flatten_2d(tile_land_fraction),
                        _turb_kwargs["config"].surface)
                    flux, icon_tiles = icon_vdiff_single_surface(
                        u_col[:, -1], v_col[:, -1], T_col[:, -1], q_v_col[:, -1],
                        surface_rho, surface_z_low,
                        T_sfc_col, q_sat_sfc_col, _turb_kwargs["config"].surface)
                    _turb_kwargs["surface_flux"] = flux
                _turb_kwargs.pop("rho")
                _turb_kwargs.pop("q_sfc")
                lat_col = ad.flatten_2d(lat)
                grid = getattr(self, "_grid", None)
                omega = getattr(grid, "omega", None)
                coriolis = getattr(grid, "grid_coriolis", None)
                if omega is not None:
                    # A band pipeline is built once and serves every SPMD
                    # band, so use the step's coordinates with the grid's
                    # rotation parameters rather than the template band's f.
                    alpha = getattr(grid, "coriolis_alpha", 0.0)
                    if alpha:
                        from legoesm.core.williamson_sw_analytic import rotated_coriolis
                        lon_col = ad.flatten_2d(grid.grid_lon if lon is None else lon)
                        coriolis = rotated_coriolis(lon_col, lat_col, omega=omega, alpha=alpha, xp=jnp)
                    else:
                        coriolis = 2.0 * omega * jnp.sin(lat_col)
                elif coriolis is None or coriolis.size != ad.ncol:
                    coriolis = 2.0 * constants.Omega * jnp.sin(lat_col)
                _turb_kwargs.update(
                    carry=icon_vdiff_state, tiles=icon_tiles, q_c=ad.flatten_3d(q_c),
                    q_i=None if q_i is None else ad.flatten_3d(q_i),
                    phis=ad.flatten_2d(phis), lat=lat_col,
                    coriolis=jnp.reshape(coriolis, (ad.ncol,)),
                    cloud_config=self.icon_vdiff_cloud_config,
                    conv_precip=(None if icon_conv_precip is None
                                 else ad.flatten_2d(icon_conv_precip)))
                if self.column_mesh is not None:
                    _turb_kwargs = self._shard_col_tree(_turb_kwargs, ad.ncol)
                turb_out, icon_vdiff_out = self.turbulence_fn(**_turb_kwargs)
            elif self._turb_energy_field is not None:
                # Stateful scheme (issue #413): kernel takes the
                # prognostic energy under its trait-named keyword
                # ("tke" for the MY-2.5 family, "qke" for MYNN-2.5)
                # and returns (TurbulenceOutput, energy_new).  A None
                # or wrong-shape carry for the ACTIVE scheme means the
                # caller dropped it — fail loudly at trace time rather
                # than silently reseed every step (the #405 bug class;
                # codex review).  Seed via ``init_physics_state`` and
                # feed the ``PhysicsOutput`` value back each step.
                _energy_in = tke if self._turb_energy_field == "tke" else qke
                _mynn = _is_mynn_kernel(self.turbulence_fn)
                # WRF MYNN-EDMF carries (qke, qsq, el) packed (vote N1)
                _e_shape = ((ad.ncol, 3, nlev) if _mynn else (ad.ncol, nlev))
                if (_energy_in is None
                        or tuple(_energy_in.shape) != _e_shape):
                    raise ValueError(
                        f"turbulence scheme carries prognostic "
                        f"{self._turb_energy_field!r} but the caller "
                        "passed "
                        f"{None if _energy_in is None else tuple(_energy_in.shape)} "
                        f"(expected {_e_shape}) — the carry would "
                        "silently reseed every step (issue #405/#413). "
                        "Seed it with init_physics_state and thread the "
                        "updated PhysicsOutput value back."
                    )
                _turb_kwargs[self._turb_energy_field] = _energy_in
                if _mynn:
                    # vote N5: moist density and moist hydrostatic heights
                    # (this lane hands the other kernels dry ones; codex R3 r7)
                    from legoesm.atmosphere.physics._shared import (
                        compute_heights_from_sigma, compute_rho)
                    _zf_m, _zh_m = compute_heights_from_sigma(
                        T_col, p_half_col, q_v=q_v_col)
                    _turb_kwargs.update(
                        rho=compute_rho(T_col, p_full_col, q_v=q_v_col),
                        z_full=_zf_m, z_half=_zh_m)
                    _turb_kwargs.update(self._mynn_kwargs(
                        ad, nlev, u, v, p_s, T_col, p_full_col, q_v_col, q_c,
                        q_i, cell_area, _winds_on_t_grid, mynn_initflag))
                if self.column_mesh is not None:
                    _turb_kwargs = self._shard_col_tree(_turb_kwargs, ad.ncol)
                turb_out, _energy_new = self.turbulence_fn(**_turb_kwargs)
                if self._turb_energy_field == "tke":
                    tke_out = _energy_new
                else:
                    qke_out = _energy_new
            else:
                if self.column_mesh is not None:
                    _turb_kwargs = self._shard_col_tree(_turb_kwargs, ad.ncol)
                turb_out = self.turbulence_fn(**_turb_kwargs)
            _du_i = ad.unflatten_3d(turb_out.du_dt)
            _dv_i = ad.unflatten_3d(turb_out.dv_dt)
            du_dt, dv_dt = du_dt + _du_i, dv_dt + _dv_i
            _wind_sq = _wind_sq + _du_i ** 2 + _dv_i ** 2
            dT_dt = dT_dt + ad.unflatten_3d(turb_out.dT_dt)
            dq_v_dt = dq_v_dt + ad.unflatten_3d(turb_out.dq_v_dt)
            if self._turb_energy_field == "icon_turb_state":
                dq_c_dt = dq_c_dt + ad.unflatten_3d(turb_out.dq_c_dt)
            if icon_vdiff or _is_mynn_kernel(self.turbulence_fn):
                # Route the paired condensate tendencies to their host tracers.
                dq_c_dt = dq_c_dt + ad.unflatten_3d(turb_out.dq_c_dt)
                if turb_out.dq_i_dt is not None:
                    dq_i_dt = dq_i_dt + ad.unflatten_3d(turb_out.dq_i_dt)
            if getattr(turb_out, 'shflx', None) is not None:
                shflx = ad.unflatten_2d(turb_out.shflx)
            if getattr(turb_out, 'lhflx', None) is not None:
                lhflx = ad.unflatten_2d(turb_out.lhflx)
            if getattr(turb_out, 'evap_sfc', None) is not None:
                evap_sfc = ad.unflatten_2d(turb_out.evap_sfc)
            elif getattr(turb_out, 'lhflx', None) is not None:
                # A kernel that replaced lhflx without publishing its water: the
                # bulk kick's value would now pair with the wrong heat -- report
                # absence, never a stale pair.  (The mirror case, water without
                # lhflx, keeps the bulk heat: no in-tree kernel does it and each
                # leg stays individually truthful.)
                evap_sfc = None

        koe_profiles = ttend_clcov = None
        if icon_koe:
            from legoesm.atmosphere.physics.clouds.icon_cloud_cover import run_icon_koe_columns
            from legoesm.atmosphere.physics.physics_state import require_icon_qc_sgs

            carry = require_icon_qc_sgs(qc_sgs, ad.ncol, nlev)
            plume = conv_out.icon_koe_convection
            if plume is None and self._conv_scheme in ("bechtold", "tiedtke"):
                raise ValueError(
                    f"ICON KOE requires a plume from {self._conv_scheme!r} convection")
            qi_koe = q_i
            if q_i is not None and conv_out.dq_i_conv_dt is not None:
                qi_koe = q_i + dt * ad.unflatten_3d(conv_out.dq_i_conv_dt)
            clouds = run_icon_koe_columns(
                T + dt * (dT_dt_conv + ad.unflatten_3d(turb_out.dT_dt)), p_s,
                {"q_v": q_v + dt * (dq_v_dt_conv + ad.unflatten_3d(turb_out.dq_v_dt)),
                 "q_c": q_c + dt * (dq_c_dt_conv + ad.unflatten_3d(turb_out.dq_c_dt)),
                 "q_i": qi_koe, "q_s": q_s, "N_c": N_c, "N_i": N_i},
                self._sigma_coord, turb_out.sdss, carry[:, 0, :], dt,
                convection=None if plume is None else (plume, conv_out.dq_c_conv_dt),
                config=koe_config)
            koe_profiles = clouds.pack_carry(carry.dtype)
            ttend_clcov = ad.unflatten_3d(clouds.ttend_clcov)
            dT_dt = dT_dt + ttend_clcov

        # --- Budget-ledger capture: turbulence row -------------------------
        # The BL scheme's tendencies INCLUDE its implicit surface-flux bottom
        # BC, so surface evaporation enters the ledger through this row.  On
        # a no-turbulence (bulk-kick) config the surface exchange lands in
        # the other_physics residual instead (documented in process_ledger).
        if self.budget_ledger:
            from legoesm.core.process_ledger import ledger_entry
            if turb_out is not None:
                # every water species this lane applied: mynn25 also moves
                # condensate (routed above), no other kernel's is routed here
                _dq_turb = turb_out.dq_v_dt
                if _is_mynn_kernel(self.turbulence_fn):
                    _dq_turb = _dq_turb + turb_out.dq_c_dt
                    if turb_out.dq_i_dt is not None:
                        _dq_turb = _dq_turb + turb_out.dq_i_dt
                _bl_turb = ledger_entry(
                    ad.unflatten_3d(_dq_turb),
                    ad.unflatten_3d(turb_out.dT_dt),
                    p_s, _bl_dsigma, area=self._ledger_area)
            else:
                _bl_turb = ledger_entry(None, None, p_s, _bl_dsigma,
                                        area=self._ledger_area)

        if self.gwd_fn is not None:
            lat_col = ad.flatten_2d(lat)
            _gwd_kwargs = dict(
                u=u_col, v=v_col, T=T_col,
                p_full=p_full_col, p_half=p_half_col,
                z_full=z_full_col, z_half=z_half_col,
                rho=rho_col_phys, lat=lat_col,
                dt=dt, config=self.gwd_config,
            )
            _e3sm_kw = {}
            if (self._gwd_takes_land_frac
                    and self.f_land is not None):
                # E3SM gw_drag.F90:904-906: oro drag is landfrac-scaled
                # (zeroed over ocean) BEFORE the heating closure; the
                # e3sm_cam kernel applies it to its orographic source.
                _e3sm_kw["land_frac_col"] = ad.flatten_2d(self.f_land)
            if self._gwd_takes_frontgf:
                # E3SM drives the frontal (CM) source from the dycore
                # frontogenesis function (pbuf FRONTGF, gw_drag.F90 via
                # gravity_waves_sources.F90).  Compute it here from THIS
                # step's pre-physics fields with the grid family's
                # producer (covariant ugradv recipe; the build-time gate
                # guarantees the family is supported).
                from legoesm.atmosphere.physics.gravity_wave_drag.frontogenesis import (  # noqa: E501
                    compute_frontogenesis,
                )
                _fgf_col, _ = compute_frontogenesis(
                    u, v, T, p_full, self._grid,
                )
                _e3sm_kw["frontgf_col"] = _fgf_col
            if self._gwd_takes_netdt:
                # E3SM drives the Beres convective GW source from the
                # deep-convective heating (pbuf TTEND_DP,
                # gw_drag.F90:766-778: gw_beres_src(..., ttend_dp, ...)).
                # We pass THIS STEP's convection-scheme heating in the
                # same column layout.  DOCUMENTED DEPARTURE: our
                # convection schemes report TOTAL convective heating
                # (deep + shallow + downdraft), not E3SM's deep-only
                # TTEND_DP; Beres's hdepth/q0 scan then sees the full
                # convective column.  The kernel's gw_beres_src takes
                # it as netdt_col [K/s]; the offline mfcc table (if any)
                # rides along.
                _e3sm_kw["netdt_col"] = conv_out.dT_dt
                _e3sm_kw["mfcc_table"] = self._gwd_mfcc_table
            from legoesm.atmosphere.physics.gravity_wave_drag.integration import (  # noqa: E501
                reference_interface_pressures,
            )
            if self._gwd_e3sm:
                # E3SM pref_edge (gw_drag.F90:313-346): every spectral level
                # index and the Newtonian alpha profile.
                _e3sm_kw["p_ref_half"] = reference_interface_pressures(
                    self.sigma_coord, T_col.dtype)
            _mcf_kw = {}
            if self._gwd_mcfarlane:
                # CAM6 gw_oro: pref_edge = coordinate at p_ref (CAM psr),
                # cam_in%landfrac and every carried constituent (CAM diffuses
                # all pcnst, gw_common.F90:673-678).  p_ref_half is evaluated
                # at trace time so the kernel's model-top check runs under jit.
                with jax.ensure_compile_time_eval():
                    _p_ref_half = reference_interface_pressures(
                        self.sigma_coord, T_col.dtype)
                _mcf_kw = {
                    "p_ref_half": _p_ref_half,
                    # A run the driver marked as having no land anywhere
                    # (aquaplanet, land_fraction_source = zero) IS CAM
                    # landfrac = 0: zero orographic drag, not a missing input
                    # (codex + GLM, PR #2238).  Unmarked + None stays None so
                    # the kernel refuses it loudly.
                    "land_frac_col": (
                        ad.flatten_2d(self.f_land) if self.f_land is not None
                        else jnp.zeros((ad.ncol,), dtype=T_col.dtype)
                        if self.run_has_no_land else None),
                    # N_c / N_r carries are per MASS [1/kg] (checkpoint stamp
                    # number_convention = per_mass), N_i per mass too, so the
                    # mixing-ratio diffusion applies to them unchanged.
                    "tracers": {
                        k: ad.flatten_3d(x) for k, x in (
                            ("q_v", q_v), ("q_c", q_c), ("q_r", q_r),
                            ("q_i", q_i), ("q_s", q_s), ("q_g", q_g),
                            ("N_c", N_c), ("N_r", N_r), ("N_i", N_i))
                        if x is not None},
                }
            if self._gwd_prognostic:
                # Prognostic spectral GWD (issue #413): the wave-action
                # spectrum is the carry; kernel returns
                # (GWDOutput, spectrum_new).  None / wrong shape for the
                # ACTIVE scheme = dropped carry — fail loudly rather
                # than silently reseed every step (the #405 bug class;
                # codex review).
                # For a '+'-composite (issue #834) the resolved gwd_config is
                # the full GravityWaveDragConfig; the spectrum params live on
                # its ``prognostic_spectral`` sub-config.  For pure
                # ``prognostic_spectral`` the resolved config IS that
                # sub-config (get_gwd_fn returns config.prognostic_spectral).
                _sc = getattr(self.gwd_config, "prognostic_spectral",
                              self.gwd_config)
                _spec_shape = (ad.ncol, _sc.n_azimuths, _sc.n_wavenumbers)
                _spec_in = gwd_spectrum
                if (_spec_in is None
                        or tuple(_spec_in.shape) != _spec_shape):
                    raise ValueError(
                        "prognostic_spectral GWD carries a wave-action "
                        "spectrum but the caller passed "
                        f"{None if _spec_in is None else tuple(_spec_in.shape)} "
                        f"(expected {_spec_shape}) — the carry would "
                        "silently reseed every step (issue #405/#413). "
                        "Seed it with init_physics_state and thread the "
                        "updated PhysicsOutput value back."
                    )
                gwd_out, gwd_spectrum_out = self.gwd_fn(
                    spectrum_in=_spec_in, **_gwd_kwargs, **_e3sm_kw,
                    **({"mcfarlane_kwargs": _mcf_kw} if self._gwd_mcfarlane
                       else {}),
                )
            elif self._gwd_composite:
                # Stateless '+'-composite (e.g. ``hines+mcfarlane``, issue #834):
                # the combined executor mirrors the prognostic signature and
                # returns ``(GWDOutput, spectrum_out)`` even with no stateful
                # part, so pass ``spectrum_in=None`` and discard the (None)
                # spectrum — there is no wave-action carry to thread.  A
                # composite with an orographic member (mcfarlane/lindzen) still
                # needs the per-column SSO h_topo_col (else that member falls
                # back to scalar config.h_topo — a 500 m mountain over ocean).
                if (self._gwd_orographic
                        and self.subgrid_topo_stddev is not None):
                    _gwd_kwargs["h_topo_col"] = ad.flatten_2d(
                        self.subgrid_topo_stddev
                    )
                gwd_out, _ = self.gwd_fn(
                    spectrum_in=None, mcfarlane_kwargs=_mcf_kw,
                    **_gwd_kwargs, **_e3sm_kw)
            else:
                if (self._gwd_orographic
                        and self.subgrid_topo_stddev is not None):
                    _gwd_kwargs["h_topo_col"] = ad.flatten_2d(
                        self.subgrid_topo_stddev
                    )
                gwd_out = self.gwd_fn(**_gwd_kwargs, **_e3sm_kw, **_mcf_kw)
            if icon_turb_out is not None:
                from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
                    orographic_acceleration,
                )
                from legoesm.atmosphere.physics.turbulence.icon_turb import with_icon_sso

                sso = orographic_acceleration(self._gwd_scheme, gwd_out)
                if sso is not None:
                    icon_turb_out = with_icon_sso(icon_turb_out, *sso)
            _du_i = ad.unflatten_3d(gwd_out.du_dt)
            _dv_i = ad.unflatten_3d(gwd_out.dv_dt)
            du_dt, dv_dt = du_dt + _du_i, dv_dt + _dv_i
            _wind_sq = _wind_sq + _du_i ** 2 + _dv_i ** 2
            dT_dt = dT_dt + ad.unflatten_3d(gwd_out.dT_dt)
            # GW eddy diffusion of the constituents (mcfarlane).
            _gdq = {k: ad.unflatten_3d(x)
                    for k, x in (gwd_out.dq_dt or {}).items()}
            if _gdq:
                dq_v_dt = dq_v_dt + _gdq["q_v"]
                dq_c_dt = dq_c_dt + _gdq.get("q_c", 0.0)
                dq_r_dt = dq_r_dt + _gdq.get("q_r", 0.0)
                dq_i_dt = dq_i_dt + _gdq.get("q_i", 0.0)
                dq_s_dt = dq_s_dt + _gdq.get("q_s", 0.0)
                dq_g_dt = dq_g_dt + _gdq.get("q_g", 0.0)
                dN_c_dt = dN_c_dt + _gdq.get("N_c", 0.0)
                dN_r_dt = dN_r_dt + _gdq.get("N_r", 0.0)
                dN_i_dt = dN_i_dt + _gdq.get("N_i", 0.0)

        # Splitting cross-work closure (RULE 0, #2846).  Every wind part a_i
        # above is computed from the SAME input winds and the parts are summed,
        # so the applied kinetic-energy change per unit mass,
        #   [KE(u + dt*S) - KE(u)]/dt = sum_i (u*a_i + dt/2*a_i^2)
        #                               + dt*sum_{i<j} a_i*a_j,   S = sum_i a_i,
        # carries a pairwise cross term that no scheme books (each closes, at
        # most, against its own increment, e.g. ZM momtran's seten).  Heat it
        # here so the split adds no energy beyond what each scheme does alone:
        #   c_pd*dT = -dt*sum_{i<j} a_i*a_j = -dt/2*(S^2 - sum_i a_i^2),
        # u and v components alike.  Momentum unchanged; polynomial, so
        # differentiable; zero with fewer than two wind parts.  Lands in the
        # budget ledger's OTHER row by construction.
        dT_dt = dT_dt - 0.5 * dt * (
            du_dt ** 2 + dv_dt ** 2 - _wind_sq) / constants.c_pd

        # JOINT vapour donor clamp (codex cycle-3, applied on ASSEMBLED totals).
        # Kessler reports the saturation condensation it performed
        # (_micro_dq_v_to_qc), computed from the PRE-physics q_v.  But the same
        # summed step also removes vapour via convection AND turbulence drying
        # (TurbulenceOutput.dq_v_dt is signed and CAN dry a level).  If the
        # combined sink drives q_v below 0 the state update floors q_v to 0 but
        # KEEPS the q_c increment -> q_c created from vapour that was floored
        # away (the ~1 kg/kg impossible cloud water -> planetary-albedo runaway
        # / OLR collapse, the coupled cold drift).
        #
        # Applying it HERE (after convection+turbulence+GWD are summed) is what
        # lets it see every same-step vapour sink, closing the turbulence-drying
        # hole that an earlier convection-only placement left (codex#4 round-2
        # HIGH).  ``dq_v_dt`` already CONTAINS ``-_sink_cond``, so
        # ``dq_v_dt + _sink_cond`` is the vapour tendency from all OTHER
        # processes; the condensation may consume at most the vapour that
        # survives them.  Reverting un-suppliable condensation is a mass/energy-
        # exact triple for Kessler: vapour kept (dq_v_dt += cond_lost), cloud not
        # formed (dq_c_dt -= cond_lost), latent heat not released
        # (dT_dt -= L_v*cond_lost/c_pd).  Convective + turbulent tendencies are
        # left UNTOUCHED (codex#4 round-1 HIGH x2): scaling convective drying
        # creates water for detraining schemes and breaks SBM/Kuo column-MSE
        # closure.  No-op (scale=1) whenever vapour is sufficient.
        if _micro_dq_v_to_qc is not None:
            _sink_cond = jnp.maximum(_micro_dq_v_to_qc, 0.0)  # [kg/kg/s] >= 0
            # Vapour available to the saturation condensation after every OTHER
            # same-step vapour process (dq_v_dt holds -_sink_cond; add it back).
            _q_v_for_cond = jnp.clip(q_v + dt * (dq_v_dt + _sink_cond), 0.0)
            # AD-safe donor scale min(1, q/(sink·dt)): the floored divisor bounds
            # the VJP under fp32 exactly as _warm_rain.donor_clamp_scale does
            # (inlined to avoid a cross-package private-module import).
            _sink_dt = jnp.maximum(dt * _sink_cond, 1.0e-15)
            _scale = jnp.minimum(1.0, _q_v_for_cond / _sink_dt)
            _cond_lost = _sink_cond * (1.0 - _scale)  # vapour couldn't supply
            dq_v_dt = dq_v_dt + _cond_lost            # keep the vapour
            dq_c_dt = dq_c_dt - _cond_lost            # do not form the cloud
            dT_dt = dT_dt - constants.L_v * _cond_lost / constants.c_pd

        # Advance the prognostic soil-water bucket (no-op / w_land unchanged
        # when the bucket is inactive).  Total surface precip is the source;
        # the beta-limited land evaporation is the sink.  ``land_runoff`` is the
        # diagnosed Hortonian + saturation-excess runoff leaving the column.
        w_land_new, land_runoff = self._bucket_update(
            w_land, precip + precip_micro, beta_land,
            T_land, T[..., -1], q_v[..., -1],
            u[..., -1], v[..., -1], p_s, dt,
        )

        # FROZEN part of the surface precip [kg/m2/s, +down] (review
        # 2026-10-10 F29): the microphysics' ice+snow+graupel plus the
        # convective snow, each bounded by the flux it belongs to -- the
        # atmosphere's OWN phase partition, whose fusion heat it already
        # booked (the MPAS lane's ``precip_frozen`` rule).  None when a
        # precipitating scheme does not publish it (ML microphysics
        # emulator): a land consumer then refuses, never a temperature
        # re-split.
        _cf = getattr(conv_out, "precip_frozen_sfc", None)
        precip_frozen = (
            None if (frozen_micro is None or _cf is None)
            else jnp.clip(frozen_micro, 0.0, jnp.maximum(precip_micro, 0.0))
            + jnp.clip(ad.unflatten_2d(_cf), 0.0, jnp.maximum(precip, 0.0)))

        # Advance the prognostic snow water equivalent (snow-albedo feedback):
        # snowfall (the atmosphere's frozen surface flux, F29) minus
        # degree-day melt.  No-op / snow unchanged when the feedback is off.
        if self.snow_albedo_feedback and snow is not None:
            from legoesm.core.coupling_fields import require_precip_frozen
            from legoesm.land.snow_budget import update_snow
            precip_snow_diag = require_precip_frozen(
                precip_frozen, "the slab snow budget (snow_albedo_feedback)")
            snow_new, _, _ = update_snow(
                snow, jnp.zeros_like(snow), T_land, precip_snow_diag, dt,
                Q_net=None,
                snow_age_activation_K=0.0,  # age output discarded below
            )
        else:
            snow_new = snow

        # --- Budget-ledger assembly: radiation row + other_physics residual.
        # ``other_physics`` = assembled totals − (turb+conv+micro+rad), so
        # the five physics rows sum to the PhysicsOutput totals BY
        # CONSTRUCTION (GWD heating, the donor clamp, the bulk-BL kick and
        # any future operator land there until given their own row).  The
        # clips/dynamics rows stay zero here — the segment driver fills them.
        _bl_out = None
        if self.budget_ledger:
            from legoesm.core.process_ledger import (
                N_LEDGER, ROW_CONVECTION, ROW_MICROPHYSICS, ROW_OTHER,
                ROW_RADIATION, ROW_TURBULENCE, ledger_entry,
            )
            _bl_rad = ledger_entry(None, dT_dt_rad, p_s, _bl_dsigma,
                                   area=self._ledger_area)
            _bl_tq = dq_v_dt + dq_c_dt + dq_r_dt + dq_i_dt
            if "q_s" in self._condensate_mass:
                _bl_tq = _bl_tq + dq_s_dt
            if "q_g" in self._condensate_mass:
                _bl_tq = _bl_tq + dq_g_dt
            if option_tendencies and "q_h" in option_tendencies:
                _bl_tq = _bl_tq + option_tendencies["q_h"]
            _bl_total = ledger_entry(
                _bl_tq,
                dT_dt, p_s, _bl_dsigma, area=self._ledger_area)
            _bl_other = _bl_total - (_bl_turb + _bl_conv + _bl_micro + _bl_rad)
            _bl_out = jnp.zeros((N_LEDGER, 2), dtype=_bl_total.dtype)
            _bl_out = _bl_out.at[ROW_TURBULENCE].set(_bl_turb)
            _bl_out = _bl_out.at[ROW_CONVECTION].set(_bl_conv)
            _bl_out = _bl_out.at[ROW_MICROPHYSICS].set(_bl_micro)
            _bl_out = _bl_out.at[ROW_RADIATION].set(_bl_rad)
            _bl_out = _bl_out.at[ROW_OTHER].set(_bl_other)

        convective = (conv_out.lightning_diagnostics(
            lpi=_conv_cfg.icon_lpi, lfd=_conv_cfg.icon_lfd) if _icon else None)
        return PhysicsOutput(
            convective_diagnostics=(
                {key: value.reshape(T.shape[:-1]) for key, value in convective.items()}
                if convective is not None else None
            ),
            dT_dt=dT_dt,
            dq_v_dt=dq_v_dt,
            dq_c_dt=dq_c_dt,
            dq_r_dt=dq_r_dt,
            precip=precip + precip_micro,
            precip_frozen=precip_frozen,
            sw_net_sfc=sw_net_sfc,
            lw_net_sfc=lw_net_sfc,
            sw_up_toa=sw_up_toa,
            lw_up_toa=lw_up_toa,
            sw_down_toa=sw_down_toa,
            du_dt=du_dt,
            dv_dt=dv_dt,
            dq_i_dt=dq_i_dt,
            dq_s_dt=dq_s_dt,
            dq_g_dt=dq_g_dt,
            option_tendencies=option_tendencies,
            dN_c_dt=dN_c_dt,
            dN_r_dt=dN_r_dt,
            dN_i_dt=dN_i_dt,
            conv_prog=conv_prog_out,
            # without the water's heat that sfc_shflx_override carries
            shflx=(shflx if sfc_water_heat_override is None
                   else shflx - sfc_water_heat_override),
            lhflx=lhflx,
            evap_sfc=evap_sfc,
            # Carry dtype stability: pin each updated carry to its INPUT
            # dtype so the value fed back next step (and the lax.scan
            # carry) never changes dtype.  The prognostic-spectral GWD
            # carry in particular must stay at the seed's default float
            # dtype — its internal level scan promotes via the config-
            # derived wavelength grid, so an f32 spectrum breaks the
            # kernel under x64 (same dtype rule as the MPAS seed).
            tke=_pin_carry_dtype(tke_out, tke),
            qke=_pin_carry_dtype(qke_out, qke),
            icon_vdiff_state=_pin_carry_dtype(icon_vdiff_out, icon_vdiff_state),
            icon_vdiff_land=icon_vdiff_land,
            gwd_spectrum=_pin_carry_dtype(gwd_spectrum_out, gwd_spectrum),
            icon_turb_state=icon_turb_out,
            qc_sgs=koe_profiles, ttend_clcov=ttend_clcov,
            w_land=_pin_carry_dtype(w_land_new, w_land),
            snow=_pin_carry_dtype(snow_new, snow),
            land_runoff=land_runoff,
            # Diagnostic CLUBB sub-grid cloud fraction (marine-Sc albedo lever):
            # carried out so the NEXT radiation step can use it in the cloud
            # optics.  ``turb_out`` is None when turbulence is disabled and
            # ``turb_out.cloud_fraction`` is None for closures with no PDF cloud
            # (louis / tke / ...) — both give None here.  With a STATIC turbulence
            # config this is stable across the lax.scan (always-array for
            # diagnostic CLUBB, always-None otherwise), so no dtype flip.
            cloud_fraction=(
                turb_out.cloud_fraction if turb_out is not None else None),
            budget_ledger=_bl_out,
            sed_substeps_required=_sed_req,
            turb_dq_v_dt=(
                ad.unflatten_3d(turb_out.dq_v_dt)
                if self._conv_scheme == "tiedtke" and turb_out is not None
                else None),
            # ZM's lagged PBL height for the next step: this step's
            # turbulence h_pbl, else the carried value (column-lane
            # PhysicsState.pblh semantics: only turbulence writes it).
            pblh=(None if self._conv_scheme != "zhang_mcfarlane"
                  else pblh_prev if turb_out is None
                  else ad.unflatten_2d(turb_out.h_pbl)),
            sundqvist_carry=_sundqvist_carry,
        )

    def _mynn_kwargs(self, ad, nlev, u, v, p_s, T_col, p_full_col, q_v_col,
                     q_c, q_i, cell_area, winds_on_t_grid, initflag):
        """WRF MYNN-EDMF lane inputs on the pipeline (as the hydrostatic
        bridge's ``mynn_lane_kwargs``): w from full sigma-continuity omega,
        q_c (required), q_i (None = no ice), dx from the cell area, xland
        from the land fraction (None = water), the static initflag."""
        from legoesm.atmosphere.physics.convection.integration import (
            diagnose_omega_columns_hydrostatic)
        from legoesm.atmosphere.physics._shared import (
            diagnose_grid_w_from_omega)
        from legoesm.grids.vertical import HybridSigmaPressureCoordinate
        if not isinstance(initflag, bool):
            raise ValueError(
                "turbulence='mynn25' needs build_step_unified(mynn_initflag="
                f"True/False); got {initflag!r}")
        if q_c is None:
            raise ValueError(
                "turbulence='mynn25' returns a cloud-water tendency; this "
                "pipeline call carries no q_c")
        if not winds_on_t_grid:
            raise ValueError(
                "turbulence='mynn25' needs cell-centre winds for omega")
        if isinstance(self._sigma_coord, HybridSigmaPressureCoordinate):
            raise ValueError(
                "turbulence='mynn25' needs w, diagnosed by PURE-sigma "
                "continuity; a hybrid coordinate would get a wrong omega")
        omega = (None if self._grid is None else
                 diagnose_omega_columns_hydrostatic(
                     u, v, p_s, self._grid, self._sigma_coord, ad.ncol, nlev,
                     full_continuity=True))
        if omega is None:
            raise ValueError(
                "turbulence='mynn25' needs the resolved vertical velocity, "
                "diagnosed on the cubed-sphere and lat-lon grids only")
        area = self.grid_area if cell_area is None else cell_area
        if area is None:
            raise ValueError(
                "turbulence='mynn25' needs the grid-cell area (dx)")
        return dict(
            w=diagnose_grid_w_from_omega(omega, T_col, p_full_col,
                                         q_v_col).astype(T_col.dtype),
            q_c=ad.flatten_3d(q_c),
            q_i=None if q_i is None else ad.flatten_3d(q_i),
            cell_area=ad.flatten_2d(jnp.asarray(area)),
            land_frac=(None if self.f_land is None
                       else ad.flatten_2d(jnp.asarray(self.f_land))),
            initflag=initflag)

    def _toa_insolation(self, lat, lon, day_of_year, seconds_of_day, s_0):
        """Prescribed TOA incident shortwave [W/m^2] — the incoming solar the
        radiation solver is GIVEN, used for the ``rsdt`` diagnostic.

        ``rsdt`` previously read ``sw_flux_down`` at the top halo, which at
        the time was a range-limited quadratic extrapolation of interior faces
        (``rte/two_stream._replace_top_flux``, since removed: it zeroed the
        top layer's radiation) and sat ~15 % below ``S_0 cos(SZA)``.  The
        solver now keeps the physical boundary value there, but the TOA
        incident flux is still best reported from its own definition — the
        prescribed insolation boundary condition (the solver clamps a tiny
        cos(SZA) to 0.01 before applying it).  This returns that
        insolation with the EXACT convention the solver uses (the column
        ``insol`` in the radiation builders): instantaneous ``S_0 cos(SZA)``
        under a diurnal cycle, else the daily-mean insolation.  Computed on the
        native grid (``lat``/``lon``) so it is ``sw_down_toa`` directly, and
        consistent with ``rsut`` (same ``S_0``/zenith), keeping the TOA budget
        ``R = rsdt - rsut - rlut`` correct.  Heating rates are unaffected (the
        halo is stripped before use); the BUG-B clamp on the halo is untouched.
        """
        from legoesm.core.solar import (
            cos_zenith_angle,
            daily_mean_insolation,
            earth_sun_distance_factor,
        )
        orbit = getattr(self, "orbit", None)
        eccf = (earth_sun_distance_factor(day_of_year, orbit)
                if orbit is not None else 1.0)
        if self.diurnal_cycle:
            hour = seconds_of_day / 3600.0
            cos_sza = cos_zenith_angle(lat, lon, day_of_year, hour, orbit=orbit)
            return s_0 * eccf * jnp.maximum(cos_sza, 0.0)
        return daily_mean_insolation(lat, day_of_year, s_0, orbit=orbit)

    def _shard_col_tree(self, tree, ncol: int):
        """Place column-leading leaves (axis-0 length ``ncol``) on
        ``self.column_mesh`` when configured; no-op when ``self.column_mesh``
        is ``None``.

        Safe for both concrete arrays (``shard_columns``) and JAX tracers
        inside ``jax.jit`` / ``jax.lax.scan`` (``jax.lax.with_sharding_constraint``).
        """
        if self.column_mesh is None:
            return tree
        n_dev = int(self.column_mesh.size)
        if ncol % n_dev != 0:
            raise ValueError(
                f"column_mesh requires ncol={ncol} divisible by "
                f"n_devices={n_dev}.  Pick an n_devices that divides "
                f"the flattened column count, or disable column sharding."
            )
        from jax.sharding import NamedSharding, PartitionSpec as P
        from legoesm.parallel.column_shard import shard_columns

        names = self.column_mesh.axis_names
        mesh_ax = names[0] if len(names) == 1 else tuple(names)

        def _place(x):
            if x is None or not hasattr(x, "shape") or getattr(x, "ndim", 0) < 1:
                return x
            if int(x.shape[0]) != ncol:
                return x
            if isinstance(x, jax.core.Tracer):
                spec = (mesh_ax,) + (None,) * (x.ndim - 1)
                return jax.lax.with_sharding_constraint(
                    x, NamedSharding(self.column_mesh, P(*spec))
                )
            if isinstance(x, jax.Array):
                return shard_columns(x, self.column_mesh)
            return x

        return jax.tree_util.tree_map(_place, tree)

    def _effective_cos_zenith(self, lat, lon, day_of_year, seconds_of_day, s_0):
        """Effective cos(solar zenith) in [0, 1] per grid cell for a surface canopy.

        The SAME value the radiation solar path uses (mirrors the ``_mu`` block in
        ``compute_radiation_core``'s dynamic-albedo branch): the INSTANTANEOUS
        cos(SZA) under a diurnal cycle, else the daytime-effective daily-mean cosine
        ``mu = Q_day / (S_0 * f_day)``.  The CLM-ML canopy consumes this as its solar
        zenith (beam extinction ``kb = 0.5/cosz``), so it sees the real diurnal /
        latitudinal sun instead of the fixed 0.5 placeholder.  Returned on the native
        grid (lat/lon shape); the caller flattens to column space.
        """
        from legoesm.core.solar import (
            cos_zenith_angle, daily_mean_insolation, daylight_fraction,
            earth_sun_distance_factor,
        )
        _orbit = getattr(self, "orbit", None)
        if self.diurnal_cycle:
            _hour = seconds_of_day / 3600.0
            return jnp.maximum(
                cos_zenith_angle(lat, lon, day_of_year, _hour, orbit=_orbit), 0.0)
        _eccf = (earth_sun_distance_factor(day_of_year, _orbit)
                 if _orbit is not None else 1.0)
        _q_day = daily_mean_insolation(lat, day_of_year, s_0, orbit=_orbit) / _eccf
        _f_day = daylight_fraction(lat, day_of_year, orbit=_orbit)
        return jnp.clip(_q_day / (s_0 * jnp.maximum(_f_day, 1.0e-6)), 0.0, 1.0)

    def resolved_cloud_config(self, cloud_scheme, convective_cloud):
        """The ``CloudConfig`` the radiation path builds for *cloud_scheme*
        (shared ``build_cloud_config``, so the clt diagnostic selects the same
        cloud fraction, #689)."""
        from legoesm.atmosphere.physics.clouds.config import build_cloud_config
        return build_cloud_config(
            cloud_scheme,
            convective_cloud=convective_cloud,
            rh_crit=getattr(self, "_cloud_rh_crit", None),
            q_c_diagnostic=getattr(self, "_cloud_q_c_diagnostic", None),
            conv_cloud_coeff=getattr(self, "_cloud_conv_cloud_coeff", None),
            conv_cloud_max=getattr(self, "_cloud_conv_cloud_max", None),
            conv_cloud_condensate=getattr(
                self, "_cloud_conv_cloud_condensate", None),
            Nc_default=getattr(self, "_cloud_Nc_default", None),
            cloud_inhomogeneity_factor=getattr(
                self, "_cloud_inhomogeneity_factor", None),
            cloud_optics_inhomogeneity=getattr(
                self, "_cloud_optics_inhomogeneity", None),
            cloud_fsd=getattr(self, "_cloud_fsd", None),
            cloud_partial_coverage_optics=getattr(
                self, "_cloud_partial_coverage_optics", None),
            cloud_vertical_overlap_optics=getattr(
                self, "_cloud_vertical_overlap_optics", None),
            cloud_n_subcolumns=getattr(self, "_cloud_n_subcolumns", None),
            p_xr=getattr(self, "_cloud_p_xr", None),
            alpha_xr=getattr(self, "_cloud_alpha_xr", None),
            diagnostic_condensate_scheme=getattr(
                self, "_cloud_diagnostic_condensate_scheme", None),
            adiabatic_lwc_rate=getattr(
                self, "_cloud_adiabatic_lwc_rate", None),
            clubb_cf_override_strength=getattr(
                self, "_clubb_cf_override_strength", None),
            clubb_cf_override_floor=getattr(
                self, "_clubb_cf_override_floor", None),
            saturation_scheme=getattr(
                self, "_cloud_saturation_scheme", None),
            r_eff_scheme=getattr(self, "_cloud_r_eff_scheme", None),
            icon_reff_hard_limit=getattr(self, "_cloud_icon_reff_hard_limit", None),
            cover_condensate_q_ref=getattr(
                self, "_cloud_cover_condensate_q_ref", None),
            clubb_mf_cloud=getattr(self, "_clubb_mf_cloud", None),
            mf_cldfrac_fac=getattr(self, "_cloud_clubb_mf_cldfrac_fac", None),
        )

    def _sundqvist_kwargs(self, ad, q_i, cell_area=None, prev=None):
        """Sundqvist's extra inputs on this lane: the cell area per column,
        whether q_i is carried, and the gscond previous-step carry ``prev``
        (grid shape, flattened here; None = the scheme refuses); ``{}`` for
        every other scheme.  ``cell_area`` (the band's / tile's own areas, grid
        shape) overrides the pipeline's build-time ``grid_area`` on lanes that
        share one build across bands."""
        from legoesm.atmosphere.physics.microphysics.config import SundqvistConfig
        if not isinstance(self.micro_config, SundqvistConfig):
            return {}
        area = self.grid_area if cell_area is None else cell_area
        return dict(
            cell_area=None if area is None else ad.flatten_2d(jnp.asarray(area)),
            carries_q_i=q_i is not None,
            prev_state=None if prev is None else {
                k: (ad.flatten_2d(v) if k == "zc_p_s_prev" else ad.flatten_3d(v))
                for k, v in prev.items()})

    def compute_radiation_core(self, T, p_s, q_v, sst, sic, lat, lon,
                               day_of_year, seconds_of_day,
                               solar_weights, s_0,
                               o3_vmr_precomputed, aerosol_od_precomputed,
                               aerosol_lw_od_precomputed=None,
                               aerosol_sw_volc_precomputed=None,
                               aerosol_ccn_aod=None,
                               o3_top_vmr=None,
                               tau_equator=None, tau_pole=None,
                               albedo_ice=None, albedo_ocean=None,
                               ghg_vmr_override=None,
                               q_c=None, q_r=None,
                               q_i=None, N_c=None, N_i=None,
                               cloud_scheme="none",
                               u=None, v=None, dt=None, T_land=None,
                               sfc_albedo_override=None,
                               sfc_T_override=None,
                               sfc_emissivity_override=None,
                               sfc_lw_up=None,
                               sfc_sw_up=None, sfc_sw_down=None,
                               conv_precip=None, land_ml=None, w_land=None,
                               snow=None, land_ml_params=None,
                               cloud_fraction=None, conv_precip_frozen=None,
                               T_ice_skin=None, icon_vdiff_land=None, qc_sgs=None):
        """Compute radiation tendencies and fluxes (pure JAX, no I/O).

        Returns ``(dT_dt_rad, sw_net_sfc, lw_net_sfc, sw_up_toa,
        lw_up_toa, sw_down_toa, T_land_new, land_ml_new)`` as an 8-tuple
        (``land_ml_new`` is the advanced multilayer land state, or the
        unchanged ``land_ml`` / ``None`` on the slab path).

        When the land tile is active (``self.f_land is not None``) the
        surface temperature/albedo/emissivity passed to the radiation
        solver are land/ocean blends, and the slab-land skin temperature
        ``T_land`` is advanced one radiation step by a semi-implicit
        surface energy balance.  Otherwise ``T_land`` is returned
        unchanged and the surface is pure ocean/ice.
        """
        _albedo_ice = self.albedo_ice if albedo_ice is None else albedo_ice
        _albedo_ocean = self.albedo_ocean if albedo_ocean is None else albedo_ocean

        ad = self.adapter
        nlev = self.sigma_full.shape[0]

        T_sfc = blend_surface_temperature(
            sst, sic, self.T_ice if T_ice_skin is None else T_ice_skin)
        open_ocean_frac = None
        if self.dynamic_albedo and self.cesm_ocean_albedo:
            # CESM2.1 split (rrtmgp): this blend is the DIFFUSE albedo, open
            # ocean at 0.06; the rrtmgp radiation_fn swaps the open-ocean part
            # of the DIRECT beam for the zenith curve at its own cosine
            # (integration.cesm_direct_surface_albedo).  Same recipe as the
            # MPAS lane (model_driver ``_cesm_ocean_alb``).
            from legoesm.atmosphere.physics.radiation.integration import (
                OCEAN_ALBEDO_DIFFUSE_CESM,
            )
            albedo = blend_surface_property(sic, _albedo_ice,
                                            OCEAN_ALBEDO_DIFFUSE_CESM)
            open_ocean_frac = 1.0 - sic
        elif self.dynamic_albedo:
            # Zenith-dependent ocean albedo (Briegleb 1992).  Use the
            # SAME zenith convention as the radiation solver: the
            # instantaneous cos(SZA) under a diurnal cycle, else the
            # daytime-effective daily-mean cosine
            # mu = Q_day / (S_0 · f_day) (what RRTMGP sees as
            # cos_zenith on the non-diurnal path).  Ice/land albedo
            # blends below are unchanged.
            from legoesm.surface_albedo import (
                ocean_albedo, OceanAlbedoConfig,
            )
            from legoesm.core.solar import (
                cos_zenith_angle, daily_mean_insolation, daylight_fraction,
                earth_sun_distance_factor,
            )
            _orbit = getattr(self, "orbit", None)
            if self.diurnal_cycle:
                _hour = seconds_of_day / 3600.0
                _mu = jnp.maximum(
                    cos_zenith_angle(lat, lon, day_of_year, _hour,
                                     orbit=_orbit), 0.0,
                )
            else:
                # mu is the optical-path cosine (geometry): use the orbital
                # declination but NOT the (a/r)^2 flux factor (divide it out).
                _eccf = (earth_sun_distance_factor(day_of_year, _orbit)
                         if _orbit is not None else 1.0)
                _q_day = daily_mean_insolation(lat, day_of_year, s_0,
                                               orbit=_orbit) / _eccf
                _f_day = daylight_fraction(lat, day_of_year, orbit=_orbit)
                _mu = jnp.clip(
                    _q_day / (s_0 * jnp.maximum(_f_day, 1.0e-6)), 0.0, 1.0,
                )
            _albedo_ocean_dyn = ocean_albedo(
                _mu, OceanAlbedoConfig(method="zenith"),
            )
            albedo = blend_surface_property(sic, _albedo_ice,
                                            _albedo_ocean_dyn)
        else:
            albedo = blend_surface_property(sic, _albedo_ice, _albedo_ocean)
        emissivity = blend_surface_property(sic, self.emissivity_ice, self.emissivity_ocean)

        # --- Land tile: blend land surface into T_sfc / albedo / emissivity.
        # MULTILAYER tile (land_ml present) supplies the surface T (top soil layer) +
        # per-column albedo/emissivity; else the scalar-T_land slab.
        _ml_active = self.land_ml_cfg is not None and land_ml is not None
        _land_active = self.f_land is not None and (T_land is not None or _ml_active)
        # Transient land-use cover: per-segment traced multilayer params (None ->
        # the baked self.land_ml_params, byte-identical static path).  Resolved
        # once here so it is in scope for BOTH the radiation-albedo blend and the
        # land skin-T update below whenever the multilayer tile is active.
        _lmp_rad = (land_ml_params if land_ml_params is not None
                    else self.land_ml_params) if _ml_active else None
        if _land_active:
            if _ml_active:
                from legoesm.land.multilayer_land import land_skin_temperature
                T_land_grid = ad.unflatten_2d(land_skin_temperature(land_ml, self.land_ml_cfg))
                # Radiation wants ONE broadband land albedo.  A bulk surface
                # supplies it directly as ``albedo_veg``; a CANOPY parameter set
                # has no such field — it carries the two solar BAND albedos and
                # lets the canopy do its own radiative transfer.  Combine them
                # rather than crash, which is what reading ``albedo_veg`` did on
                # every structured-grid canopy run (codex).
                _alb_veg = getattr(_lmp_rad, "albedo_veg", None)
                if _alb_veg is None:
                    # Soil bands at the tile's current top-layer water (the
                    # land step rewets the same bounds with its own water).
                    from legoesm.land.soil_albedo import rewet_soil_bands
                    _lmp_alb = rewet_soil_bands(_lmp_rad, land_ml.theta_soil[:, 0])
                    alb_land = ad.unflatten_2d(
                        _VIS_FRAC_SOLAR * _lmp_alb.ALB_VIS
                        + (1.0 - _VIS_FRAC_SOLAR) * _lmp_alb.ALB_NIR)
                else:
                    alb_land = ad.unflatten_2d(_alb_veg)
                emis_land = ad.unflatten_2d(_lmp_rad.emissivity)
            else:
                # Snow-brightened land albedo (snow-albedo feedback); the
                # static vegetation albedo when off (byte-identical).
                _alb_land_eff = (
                    self._land_albedo_eff(lat, snow)
                    if (self.snow_albedo_feedback and snow is not None)
                    else self.albedo_land)
                T_land_grid, alb_land, emis_land = (
                    T_land, _alb_land_eff, self.emissivity_land)
            T_sfc = self._blend_land(T_sfc, T_land_grid)
            albedo = self._blend_land(albedo, alb_land)
            emissivity = self._blend_land(emissivity, emis_land)
            if open_ocean_frac is not None:
                open_ocean_frac = (1.0 - self.f_land) * open_ocean_frac

        # --- Coupler-provided dynamic surface overrides ---
        # In a coupled run the ocean/sea-ice/land tile models compute dynamic
        # surface albedo (temperature/zenith/snow-dependent) and skin
        # temperature and the coupler tile-blends them into a single field.
        # When threaded back as a per-segment traced forcing (NOT a closure
        # const → no recompile; mirrors the SST/SIC feedback), these REPLACE
        # the static internal blend above so the radiation actually sees the
        # ice-albedo feedback / zenith ocean albedo / snow brightening and the
        # ice/land prognostic skin temperature.  ``None`` (AMIP / standalone /
        # uncoupled) leaves the static blend untouched ⇒ byte-identical.
        if open_ocean_frac is not None and (sfc_albedo_override is not None
                                            or sfc_sw_up is not None):
            raise ValueError(
                "dynamic_albedo with rrtmgp forms the direct-beam albedo from "
                "the pipeline's own blend (open ocean 0.06 diffuse); a coupler "
                "albedo override or a prescribed surface SW replaces that blend "
                "and the direct beam would be built on the wrong field. Drop "
                "dynamic_albedo or the override.")
        if sfc_albedo_override is not None:
            albedo = sfc_albedo_override
        if sfc_T_override is not None:
            T_sfc = sfc_T_override
        # Dynamic surface emissivity (tile-blended, incl. the canopy's LAI-
        # dependent eps_eff) replaces the static blend so the LW boundary
        # ``eps·σ·T_sfc⁴ + (1−eps)·La`` uses the SAME emissivity the land tile
        # used to form its conservative ``LW_out`` / ``T_surface`` — closing the
        # land→atmosphere LW consistency gap.  ``None`` ⇒ static blend (AMIP /
        # uncoupled), byte-identical.
        if sfc_emissivity_override is not None:
            emissivity = sfc_emissivity_override

        # --- Prescribed surface RADIATIVE BC (coupler / ERA5 fluxes) --------
        # Phase 2: when the driver threads measured/prescribed surface
        # radiative fluxes, the radiative boundary itself is formed from them
        # (it wins over the coupler overrides above): T_rad =
        # (LW_up / sigma_sb)**0.25 with emissivity 1 — LW_up is an actual
        # upwelling radiance, not a grey-body eps*sigma*T_sfc^4 — and
        # albedo = SW_up / SW_down wherever SW_down is large enough for the
        # ratio to be meaningful; below the threshold (night side / polar
        # winter, where the ratio is 0/0 noise) keep the albedo the run would
        # otherwise use (the static blend AFTER any coupler override above).
        # The TURBULENT surface temperature (the sst/sic/T_land blend feeding
        # the BL fluxes in physics_step_no_rad) is deliberately NOT replaced:
        # when a radiative BC is prescribed the turbulent fluxes are
        # prescribed too (phase-2 doctrine: one authoritative flux set), so no
        # consumer of the turbulent T_sfc keeps running on a stale blend.
        if (sfc_sw_up is None) != (sfc_sw_down is None):
            raise ValueError(
                "compute_radiation_core: sfc_sw_up and sfc_sw_down must be "
                "prescribed together — the albedo = SW_up/SW_down boundary "
                "condition needs both (caller bug).")
        if sfc_lw_up is not None:
            T_sfc = (jnp.maximum(sfc_lw_up, _PRESCRIBED_LW_UP_FLOOR_W_M2)
                     / constants.sigma_sb) ** 0.25  # coeff-ok: exact fourth root of the Stefan-Boltzmann inversion
            emissivity = jnp.ones_like(T_sfc)
        if sfc_sw_up is not None:
            _alb = jnp.clip(
                sfc_sw_up / jnp.maximum(
                    sfc_sw_down, _PRESCRIBED_ALBEDO_MIN_SW_DOWN_W_M2),
                0.0, 1.0)  # coeff-ok: physical albedo bounds [0,1], not tuned
            albedo = jnp.where(
                sfc_sw_down >= _PRESCRIBED_ALBEDO_MIN_SW_DOWN_W_M2,
                jnp.nan_to_num(_alb), albedo)

        p_full = self.sigma_coord.pressure_at_full(p_s)
        p_half = self.sigma_coord.pressure_at_half(p_s)

        # Flatten to columns via adapter.  ``q_v`` is kept in the
        # repo's mixing-ratio convention here; each ``radiation_fn``
        # wrapper is responsible for converting to the unit its solver
        # expects.  Gray radiation consumes mixing ratio directly (its
        # optical depth uses ``q_v · dp / g`` as column water).  The
        # RRTMGP wrapper converts to specific humidity inside the
        # builder before invoking the solver (audit 2026-05-12 #6 fix,
        # narrowed to RRTMGP per Codex review).
        T_col = ad.flatten_3d(T)
        p_full_col = ad.flatten_3d(p_full)
        p_half_col = p_half.reshape(ad.ncol, nlev + 1)
        q_v_col = ad.flatten_3d(q_v)
        T_sfc_col = ad.flatten_2d(T_sfc)
        lat_col = ad.flatten_2d(lat)
        lon_col = ad.flatten_2d(lon)
        albedo_col = ad.flatten_2d(albedo)
        emis_col = ad.flatten_2d(emissivity)
        open_ocean_frac_col = (None if open_ocean_frac is None
                               else ad.flatten_2d(open_ocean_frac))

        # Compute cloud properties for cloud-radiation coupling
        cloud_kwargs = {}
        if cloud_scheme != "none":
            from legoesm.atmosphere.physics.clouds.cloud_fraction import (
                compute_cloud_properties,
            )
            dp_col = p_half_col[:, 1:] - p_half_col[:, :-1]
            # ``convective_cloud`` (opt-in) adds a bounded cumulus cloud cover
            # from the lagged convective precip so the convecting tropics get
            # radiative cloud the RH-based stratiform scheme misses.  Default
            # False => CloudConfig defaults (no convective term, no guard).
            # Activate the convective cloud term only where the convective
            # precip is actually plumbed (the compiled segment threads it via
            # the lagged carry).  Auxiliary callers that don't pass conv_precip
            # — the single warm-up step, any non-compiled per-step path —
            # degrade to no convective cloud rather than tripping the loud
            # compute_cloud_properties guard.  The guard still fires for a
            # direct convective_cloud=True + conv_precip=None misconfiguration.
            # Optional cloud-tuning overrides (None => CloudConfig default =>
            # byte-identical).  The SW/LW knob for e.g. the coare3 moisture-
            # driven albedo overshoot (raise rh_crit / lower q_c_diagnostic).
            # Built via the shared ``build_cloud_config`` so the clt diagnostic
            # (DiagnosticCollector) selects the SAME cloud fraction (#689).
            cloud_config = self.resolved_cloud_config(
                cloud_scheme,
                convective_cloud=(getattr(self, "_cloud_convective", False)
                                  and conv_precip is not None))
            # Column convective precip [kg/m²/s] for the convective cloud cover;
            # flattened to the (ncol,) column layout like the other inputs.
            conv_precip_col = (
                None if conv_precip is None else ad.flatten_2d(conv_precip)
            )
            # When no microphysics is wired (``self.micro_fn is None``)
            # the prognostic ``q_c`` is a zero tracer and feeding it to
            # ``compute_cloud_properties`` short-circuits the diagnostic
            # condensate path: explicit-condensate overrides the
            # ``cf · q_c_diagnostic`` fallback, producing nonzero
            # cloud fraction but zero LWP/IWP — i.e. an optically inert
            # cloud (audit 2026-05-12 MEDIUM-HIGH #7).  Pass
            # ``q_cloud=None`` in that case so the diagnostic scheme
            # builds in-cloud condensate from the fraction and a
            # typical value.
            if self.micro_fn is None or q_c is None:
                q_c_col = None
            else:
                q_c_col = ad.flatten_3d(q_c)
            # Cloud ice + double-moment NUMBER columns (None for warm-rain /
            # diagnostic-cloud runs ⇒ constant r_eff, legacy behaviour). When a
            # double-moment scheme supplies them, they drive the M2005 PSD
            # liquid/ice effective radii.  The N_c CARRY is stored per MASS
            # [#/kg] (checkpoint stamp ``number_convention = per_mass``); the
            # PSD wants N_c per VOLUME [#/m³], so bridge with the MOIST air
            # density — the SAME conversion the radiation physics_fn entry does
            # (radiation/integration.py ``_extract_tracer_columns``).  #1715:
            # this site passed the carry RAW, so a prognostic droplet number
            # reached the liquid r_eff a factor rho too small, i.e. r_eff too
            # large by rho^(-1/3).  Realistic envelope 0-20%: typical liquid at
            # 700-900 hPa sees 0-8%, and the coldest supercooled tops ~19-22%.
            # (An earlier version of this comment said ~26% by pairing rho=0.5
            # with 500 hPa; rho at 500 hPa is ~0.68, and rho=0.5 is ~340 hPa,
            # which is too cold to carry liquid at all -- GLM review on #1730.)
            # Inert in production only because
            # the specified-Nc+CCN path overrides the (dead-zeros) carry below;
            # live the moment predict_Nc feeds it.  N_i is used per-mass and
            # passes through raw, matching the reference entry.
            q_i_col = None if q_i is None else ad.flatten_3d(q_i)
            if N_c is None:
                n_cloud_col = None
            else:
                from legoesm.atmosphere.physics._shared import compute_rho
                # MOIST density, with no floor on T at this site because
                # ``compute_rho`` already applies one internally
                # (``jnp.clip(T_v, 1.0, None)``).  An earlier version of this
                # comment argued the floor mattered -- that an unfloored T = 0
                # gives rho = inf and 0 * inf = NaN.  MEASURED, and it is
                # false: there is no infinity and no NaN on either path, and
                # over 20000 sampled columns the floored and unfloored forms
                # are bit-identical everywhere above 100 K, differing only at
                # temperatures below 1 K that no column can hold.  Flooring
                # here is simply redundant, which is the real reason not to do
                # it.  Pinned by ``test_rho_helper_floors_temperature_itself``.
                _rho_nc = compute_rho(T_col, p_full_col, q_v_col)
                n_cloud_col = jnp.maximum(
                    ad.flatten_3d(N_c) * _rho_nc, 0.0)
            n_ice_col = None if N_i is None else ad.flatten_3d(N_i)
            _nc_in_cloud = False
            # Aerosol-CCN droplet number for the radiation PSD: under
            # specified-Nc with aerosol coupling, feed the SAME
            # Andreae (2009) AOD->CCN diagnostic into the cloud-optics
            # effective radius so the Twomey (first indirect) effect is
            # consistent between the microphysics and the radiation.
            # Overrides the (dead-zeros) N_c carry — same rationale as
            # the microphysics fill in ``physics_step_no_rad``;
            # prognostic-Nc runs keep their carry.
            if (aerosol_od_precomputed is not None
                    and getattr(self.micro_config, "nc_from_aerosol",
                                False)
                    and not getattr(self.micro_config, "predict_Nc",
                                    False)):
                from legoesm.atmosphere.physics.microphysics.aerosol_activation import (  # noqa: E501
                    ccn_from_aod,
                )
                _aod_col = (jnp.sum(aerosol_od_precomputed, axis=-1)
                            if aerosol_ccn_aod is None else aerosol_ccn_aod)
                n_cloud_col = jnp.broadcast_to(
                    ccn_from_aod(_aod_col)[:, None], T_col.shape,
                )
                # specified IN-CLOUD number (MG2 nccons), flagged as on the
                # MPAS lane where rrtmgp consumes the radius (gray discards
                # it); compute_cloud_properties refuses schemes with no
                # in-cloud pairing reference.
                _nc_in_cloud = self.rrtmgp_radiation
            # ``compute_cloud_properties`` is parameterised on mixing
            # ratio (RH from q_v vs q_sat_mixing_ratio); leave the
            # mixing-ratio q_v here and only feed the converted
            # specific humidity to the radiation solver.
            # CLUBB sub-grid cloud-fraction override (marine-Sc albedo lever):
            # the prior physics step wrote diagnostic CLUBB's PDF cloud fraction
            # to the ``cloud_fraction`` carry; route it into the optics so the
            # ``cf * q_c_diagnostic`` LWP floor reflects the moist closure instead
            # of the RH grid-scale fraction.  Gated on the pipeline flag so a
            # non-clubb run passes None (byte-identical).  The carry is ALWAYS
            # flattened column form (ncol, nlev) — it is written from
            # ``turb_out.cloud_fraction`` (column layout) and carried as-is — so
            # reshape unconditionally to the local column shape ``T_col.shape``
            # (a no-op when already matching), exactly like the radiation
            # physics_fn sibling in radiation/integration.py.  (An earlier
            # ndim-conditional ``ad.flatten_3d`` branch was WRONG: flatten_3d
            # expects a 3D GRID array, not the 2D column carry, and misfired on
            # latlon where T is itself already column-shaped.)
            _cf_ovr = None
            if getattr(self, "_use_clubb_cloud_fraction", False) \
                    and cloud_fraction is not None:
                _cf_ovr = cloud_fraction.reshape(T_col.shape)
            from legoesm.atmosphere.physics.microphysics.config import (
                mg2_rel_ice_params,
            )
            _mg2_ice_dcs_m, _mg2_ice_slope_w = mg2_rel_ice_params(
                self.micro_config)
            icon_koe_clouds = None
            if cloud_scheme == "icon_koe":
                from legoesm.atmosphere.physics.clouds.icon_cloud_cover import KoeCloudProfiles
                from legoesm.atmosphere.physics.physics_state import require_icon_qc_sgs

                carry = require_icon_qc_sgs(qc_sgs, ad.ncol, nlev)
                icon_koe_clouds = KoeCloudProfiles.from_carry(carry)
            cloud_props = compute_cloud_properties(
                T=T_col, p_full=p_full_col, q_v=q_v_col, dp=dp_col,
                config=cloud_config, q_cloud=q_c_col, q_ice=q_i_col,
                n_cloud=n_cloud_col, n_ice=n_ice_col,
                conv_precip=conv_precip_col,
                cloud_fraction_override=_cf_ovr,
                n_cloud_in_cloud=_nc_in_cloud,
                # CAM6 ice radius: the run's MG2 dcs + ice-slope width (same
                # helper and refusal as the MPAS radiation lane).
                mg2_ice_dcs_m=_mg2_ice_dcs_m,
                mg2_ice_slope_log_width=_mg2_ice_slope_w,
                icon_koe_clouds=icon_koe_clouds,
                mg2_slope_floor_rel_width=getattr(
                    self.micro_config, "mg2_slope_floor_rel_width", None),
            )
            # ``to_rrtmg_kwargs`` builds the kwargs without
            # ``cloud_fraction`` (commit 4c9591bb, lost in AIMIP-#312
            # merge, restored iter-15) — see docstring for why.  iter-17
            # centralised the helper so the bug can't resurface at a
            # third call site.
            cloud_kwargs = cloud_props.to_rrtmg_kwargs()
            # Ice table size at the run's bulk ice density (rrtmgp rescales
            # r_eff by rho/500; exactly 1 at CAM's 500).
            cloud_kwargs["cloud_rho_ice"] = cloud_config.rho_cloud_ice

        # Issue #273 follow-up: when a column mesh is configured, place
        # every column-format input on the mesh's 'col' axis before
        # invoking the JIT'd radiation kernel.  Sharding propagates
        # through the kernel automatically because the column ops are
        # purely functional; the kernel itself is unchanged.
        if self.column_mesh is not None:
            (
                T_col, p_full_col, p_half_col, q_v_col, T_sfc_col,
                lat_col, lon_col, albedo_col, emis_col, open_ocean_frac_col,
                o3_vmr_precomputed, aerosol_od_precomputed,
                aerosol_lw_od_precomputed, aerosol_sw_volc_precomputed,
                o3_top_vmr,
            ) = self._shard_col_tree(
                (
                    T_col, p_full_col, p_half_col, q_v_col, T_sfc_col,
                    lat_col, lon_col, albedo_col, emis_col, open_ocean_frac_col,
                    o3_vmr_precomputed, aerosol_od_precomputed,
                    aerosol_lw_od_precomputed, aerosol_sw_volc_precomputed,
                    o3_top_vmr,
                ),
                ad.ncol,
            )
            if cloud_kwargs:
                cloud_kwargs = self._shard_col_tree(cloud_kwargs, ad.ncol)

        rad_out = self.radiation_fn(
            T_col, p_full_col, p_half_col, q_v_col,
            T_sfc_col, lat_col, lon_col,
            day_of_year, seconds_of_day,
            albedo_col, emis_col,
            o3_vmr_precomputed, aerosol_od_precomputed,
            solar_weights, s_0,
            tau_equator=tau_equator, tau_pole=tau_pole,
            ghg_vmr_override=ghg_vmr_override,
            aerosol_lw_od_col=aerosol_lw_od_precomputed,
            o3_top_vmr_col=o3_top_vmr,
            **({} if aerosol_sw_volc_precomputed is None
               else {"aerosol_sw_volc_col": aerosol_sw_volc_precomputed}),
            # only the rrtmgp radiation_fn takes it (cesm_ocean_albedo)
            **({} if open_ocean_frac_col is None
               else {"open_ocean_frac_col": open_ocean_frac_col}),
            **cloud_kwargs,
        )

        # Unflatten back to native grid shape via adapter
        dT_dt_rad = ad.unflatten_3d(rad_out.heating_rate)
        sw_down_sfc = ad.unflatten_2d(rad_out.sw_flux_down[:, -1])
        if open_ocean_frac_col is None:
            sw_net_sfc = sw_down_sfc * (1.0 - albedo)
        else:
            # Two surface albedos: the solver's own surface net, as on the
            # MPAS lane (radiation/integration.py physics_fn).
            sw_net_sfc = sw_down_sfc - ad.unflatten_2d(rad_out.sw_flux_up[:, -1])
        lw_net_sfc = ad.unflatten_2d(
            rad_out.lw_flux_down[:, -1] - rad_out.lw_flux_up[:, -1]
        )
        sw_up_toa = ad.unflatten_2d(rad_out.sw_flux_up[:, 0])
        lw_up_toa = ad.unflatten_2d(rad_out.lw_flux_up[:, 0])
        # rsdt = prescribed TOA incident SW the solver was given (#620), not the
        # quadratically clamped top-halo SW flux (rad_out.sw_flux_down[:, 0],
        # ~15% low).  Halo fallback keeps a value for any path (e.g. the
        # zero-radiation stub) that leaves toa_insolation=None.
        sw_down_toa = ad.unflatten_2d(
            rad_out.toa_insolation if rad_out.toa_insolation is not None
            else rad_out.sw_flux_down[:, 0]
        )

        # --- Land skin-temperature / soil-state update ---
        if _ml_active:
            # MULTILAYER: advance the Richards soil column from the surface SW/LW
            # (column space) + the lagged precip; the slab T_land rides through.
            precip_col = (ad.flatten_2d(conv_precip)
                          if conv_precip is not None else None)
            # its frozen part, lagged the same way (F29)
            precip_frozen_col = (ad.flatten_2d(conv_precip_frozen)
                                 if conv_precip_frozen is not None else None)
            # CLM-ML: thread the REAL per-column solar zenith (same value the
            # radiation solar path uses) so the canopy radiation sees the diurnal /
            # latitudinal sun, not the 0.5 placeholder.  Only for clm_ml — two_leaf
            # / simple_seb keep 0.5 (unchanged).  lat/lon/day/s_0 are in scope here.
            _cosz_col = None
            if self.clm_ml_grid_info is not None:
                _cosz_col = ad.flatten_2d(self._effective_cos_zenith(
                    lat, lon, day_of_year, seconds_of_day, s_0)).reshape(-1)
            land_step = self._step_multilayer_land_tile(
                land_ml, rad_out.sw_flux_down[:, -1], rad_out.lw_flux_down[:, -1],
                T, p_s, q_v, u, v, precip_col, dt, land_ml_params=_lmp_rad,
                cos_zenith_col=_cosz_col, ghg_vmr_override=ghg_vmr_override,
                precip_frozen_col=precip_frozen_col,
                **({"return_exchange": True} if icon_vdiff_land is not None else {}))
            if icon_vdiff_land is not None:
                land_ml_new, resp, surface = land_step
                T_sfc_ml_col = resp.T_sfc
                if surface.exchange is None:
                    raise ValueError("icon_vdiff requires native land exchange conductances")
                km, kh = surface.exchange
                keep = (kh <= 0) | ~jnp.isfinite(kh) | ~jnp.isfinite(km)
                if surface.held is not None:
                    keep = keep | (surface.held > 0)
                km = jnp.where(keep, icon_vdiff_land[:, 4], km)
                kh = jnp.where(keep, icon_vdiff_land[:, 5], kh)
                icon_vdiff_land = jnp.stack(
                    (resp.shflx, resp.lhflx, resp.surface_mass_flux, resp.q_surface,
                     km, kh), axis=-1).astype(icon_vdiff_land.dtype)
            else:
                land_ml_new, T_sfc_ml_col, _ = land_step
            # Couple the multilayer land SKIN TEMPERATURE back to T_land so the
            # atmospheric BL surface fluxes (tiled _tiled_surface_flux / the non-
            # tiled T_sfc blend) see the EVOLVING Richards soil column.  Previously
            # T_land rode through frozen -> the multilayer land drove ONLY radiation
            # (albedo/LW), never the turbulent-flux boundary, so use_multilayer_land
            # was a passive passenger in AMIP.  Land-fraction blending downstream
            # masks this to land cells (ocean uses SST), matching the slab path.
            # FOLLOW-UP (tracked): the tile also returns q_surface + per-cell z0
            # (resp.q_surface/resp.z0) which the atmospheric land flux does NOT yet
            # consume (it recomputes q_sfc from slab beta_land + uses the scalar
            # surface_z0_land).  So the multilayer HYDROLOGY/stomata drive T_sfc but
            # not yet the BL latent flux directly.  Full coupling = thread
            # q_sfc_land_col + z0_land_col into _tiled_surface_flux; deferred to a
            # validated follow-up (needs the CLM surfdata staged to run end-to-end).
            # Cast to the carried T_land dtype: the multilayer response T_sfc is at
            # working precision (float64 under x64) but T_land rides the SegmentCarry
            # at storage dtype (float32) — a lax.scan carry needs matching dtypes.
            T_land_new = ad.unflatten_2d(T_sfc_ml_col).astype(T_land.dtype)
        # --- Slab-land skin temperature update (semi-implicit SEB) ---
        # ``beta_land`` (None unless the soil-water bucket is active)
        # soil-moisture-limits the land latent flux, so a dry bucket warms
        # the land skin (desert-heating).  w_land itself is advanced in
        # physics_step_no_rad (where total precip is available).
        elif _land_active and self.slab_land_active:
            lw_down_sfc = ad.unflatten_2d(rad_out.lw_flux_down[:, -1])
            # Snow-brightened land albedo for the SEB net SW (feedback on);
            # static vegetation albedo when off (byte-identical).
            _alb_seb = (self._land_albedo_eff(lat, snow)
                        if (self.snow_albedo_feedback and snow is not None)
                        else None)
            # Stomatal-beta PAR input.  Legacy: the TRUE sw_down.  Unified
            # (codex R4): mirror physics_step_no_rad's reconstruction
            # sw_net / (1 - albedo_land) EXACTLY — that is the PAR the
            # atmosphere-side beta uses (it only holds sw_net), and feeding
            # the slab's beta a different PAR made the two sides' Jarvis
            # beta (hence the tiled land-tile latent flux) differ on
            # fractional cells.  Same guard structure as the mirror source
            # (albedo_land present; 1e-3 albedo->1 floor).
            _sw_beta = sw_down_sfc
            if (self.land_interface_flux == "unified"
                    and self.albedo_land is not None):
                _sw_beta = self._land_par_from_net_sw(sw_net_sfc, lat, snow)
            T_land_new = self._step_slab_land(
                T_land, sw_down_sfc, lw_down_sfc, T, p_s, q_v, u, v, dt,
                beta_land=self._land_beta(
                    w_land, T_land=T_land, sw_down_sfc=_sw_beta,
                    q_air=q_v[..., -1], p_s=p_s,
                ),
                albedo_land=_alb_seb,
                z_low=_lowest_level_height(*_heights_from_sigma(
                    T_col, p_half_col)),
                # Pre-land ocean/ice blend: the unified non-tiled law
                # evaluates on the SAME blended T_sfc the atmosphere's
                # turbulence surface layer sees (inert on the legacy path).
                T_sfc_ocean=blend_surface_temperature(
                    sst, sic,
                    self.T_ice if T_ice_skin is None else T_ice_skin),
            )
            land_ml_new = land_ml
        else:
            T_land_new = T_land
            land_ml_new = land_ml

        out = (dT_dt_rad, sw_net_sfc, lw_net_sfc, sw_up_toa, lw_up_toa,
               sw_down_toa, T_land_new, land_ml_new)
        return out if icon_vdiff_land is None else (*out, icon_vdiff_land)

    def build_step_unified(self, static_need_rad: bool | None = None,
                           rad_stop_gradient: bool = False,
                           jit: bool = True, mynn_initflag=None,
                           rad_update_steps: int = 1):
        """Build a JIT-compiled unified physics step with radiation sub-cycling.

        ``rad_stop_gradient`` (radiation-as-forcing): wrap the radiation core's
        outputs (heating + TOA/surface fluxes) in ``jax.lax.stop_gradient`` so
        radiation is applied FORWARD but carries no reverse-mode gradient.
        rrtmgp's adjoint is the dominant XLA compile cost of the differentiable
        rollout (it grows with grid size — minutes at T21, >10 h at T106), yet
        the only rrtmgp-tunable param is surface albedo (2 scalars; ``tau`` is
        gray-only).  Treating radiation as a slowly-varying forcing collapses
        that compile so high-res training becomes feasible; the state loss
        still trains convection/turbulence/surface, and TOA/surface fluxes
        follow once the state matches.  Albedo, if needed, is tuned via a cheap
        separate path (forward-mode / finite-diff on the 2 scalars), NOT this
        rollout adjoint.  Default False (full adjoint, unchanged behavior).

        SCOPE: this also makes the slab-land skin temperature ``T_land_new``
        forward-only — it is a ``compute_radiation_core`` output, so leaving it
        differentiable would drag the rrtmgp adjoint back in.  Intended (the
        radiation-driven land skin update is forcing too); moot for ocean-only
        AIMIP (``T_land`` inert).  A land run needing differentiable skin-T
        must use the full adjoint (False).

        ``jit`` (default True) wraps the step in ``jax.jit`` — the production path.
        Pass ``jit=False`` for differentiable parameter calibration that feeds a
        TRACED value into the pipeline via an attribute the step reads (e.g.
        ``land_ml_params`` in the coupled land calibrator): a jitted step would
        capture that tracer as a closure constant and leak it across
        ``value_and_grad`` calls (``UnexpectedTracerError``).  The un-jitted step
        is inlined into the caller's ``lax.scan`` trace, so there is no separate
        compiled artefact to capture the tracer.

        Returns a function ``step_unified(need_rad, T, p_s, q_v, q_c, q_r,
        conv_prog, u, v, sst, sic, lat, lon, day_of_year, seconds_of_day, dt,
        solar_weights, s_0, o3_vmr, aerosol_od, held, ..., T_land, land_ml) ->
        (PhysicsOutput, held tuple, T_land_new, land_ml_new)``.

        ``T_land`` is the slab-land skin temperature carried through the
        radiation sub-cycle; it is advanced on radiation steps and held
        constant otherwise.  Pass ``None`` (the default) for ocean-only
        runs — the land tile is then inert.  ``land_ml`` is the prognostic
        multilayer (Richards) land state pytree carried alongside the slab
        ``T_land`` (``None`` for the slab/ocean-only path) and returned as
        the 4th value ``land_ml_new``.  Every consumer MUST unpack all four
        returns — see ``compiled_segments`` (length-aware) and the per-step
        loop in ``model_driver``.

        Parameters
        ----------
        static_need_rad : bool or None, optional
            Issue #316: ``jax.lax.cond`` inside a ``lax.scan`` body
            materialises both branches in the HLO graph; with a large
            radiation branch (RRTMGP: ~30 g-point band solves) the
            Conditional inflates the WhileLoop body, and XLA
            optimization passes (algebraic_simplifier, CSE) scale
            poorly — XLA JIT time grew from ~50 s at scan length 1 to
            > 2 h at scan length 4 320 in production AMIP runs.
            When the caller knows at build time whether radiation
            fires every step (``True``) or never (``False``) — the
            normal case under :func:`build_segment_fn` subcycling —
            the cond is elided here and only one branch is traced.
            ``None`` (default) preserves the original data-dependent
            cond for callers that still gate radiation inline.
        rad_update_steps : int, optional
            ICON KOE uses the incoming profiles on cadenced radiation calls.
            The direct pipeline can also build the held-only KOE step for a
            separate radiation refresh.
        """
        pipeline = self
        fused_koe = (pipeline._cloud_scheme == "icon_koe"
                     and static_need_rad is not False and rad_update_steps <= 1)
        if pipeline._cloud_scheme == "icon_koe":
            from legoesm.atmosphere.physics.turbulence.icon_turb import icon_turb_turbulence

            if pipeline.turbulence_fn is not icon_turb_turbulence:
                raise ValueError("cloud_scheme='icon_koe' requires turbulence='icon_turb'")
        if fused_koe and pipeline._conv_scheme == "bechtold" and (
                pipeline.convection_config.use_ifs_shallow_closure
                or pipeline.convection_config.use_ifs_capdcycl):
            raise NotImplementedError(
                "Fused ICON KOE cannot supply current radiative heating to the "
                "Bechtold shallow or diurnal CAPE closure before its plume is computed")
        # turbulence='mynn25': the cold-start build (True) or every other
        # step (False), REQUIRED; any other scheme must not get it (N4/R1).
        if _is_mynn_kernel(self.turbulence_fn):
            if not isinstance(mynn_initflag, bool):
                raise ValueError(
                    "turbulence='mynn25' needs build_step_unified("
                    "mynn_initflag=True) for the cold-start step and False "
                    f"for every other; got {mynn_initflag!r}")
        elif mynn_initflag is not None:
            raise ValueError(
                "mynn_initflag is the mynn25 cold-start switch; this "
                "pipeline does not run mynn25")

        def step_unified(need_rad, T, p_s, q_v, q_c, q_r, conv_prog, u, v,
                         sst, sic, lat, lon,
                         day_of_year, seconds_of_day, dt,
                         solar_weights, s_0,
                         o3_vmr, aerosol_od,
                         held_dT_rad, held_sw_net_sfc, held_lw_net_sfc,
                         held_sw_up_toa, held_lw_up_toa, held_sw_down_toa,
                         tau_equator=None, tau_pole=None,
                         sbm_tau_c=None, sbm_RH_ref=None,
                         C_H=pipeline.C_H, C_E=pipeline.C_E,
                         albedo_ice=pipeline.albedo_ice,
                         albedo_ocean=pipeline.albedo_ocean,
                         ghg_vmr_override=None,
                         aerosol_lw_od=None,
                         aerosol_sw_volc=None,
                         aerosol_ccn_aod=None,
                         o3_top_vmr=None,
                         T_land=None,
                         q_i=None, q_s=None, q_g=None,
                         N_c=None, N_r=None, N_i=None,
                         sfc_albedo_override=None,
                         sfc_T_override=None,
                         sfc_emissivity_override=None,
                         sfc_shflx_override=None,
                         sfc_lhflx_override=None,
                         sfc_evap_override=None, sfc_water_heat_override=None,
                         sfc_taux_override=None, sfc_tauy_override=None,
                         sfc_lw_up=None, sfc_sw_up=None, sfc_sw_down=None,
                         land_frac=None, phis=None,
                         tke=None, qke=None, gwd_spectrum=None,
                         conv_precip=None, land_ml=None, w_land=None,
                         snow=None, land_ml_params=None, cloud_fraction=None,
                         conv_precip_frozen=None, ice_T_skin=None,
                         cell_area=None, dq_v_dt_dyn=None,
                         turb_dq_v_prev=None, evap_sfc_prev=None,
                         zc_T_prev=None, zc_q_v_prev=None, zc_p_s_prev=None,
                         zm_pblh_prev=None, icon_vdiff_state=None, icon_vdiff_land=None,
                         icon_mtnmask=None, option_moisture=None, host_omega=None,
                         icon_turb_state=None, qc_sgs=None):

            # Sundqvist gscond carry (grid shape); all three or none.
            _zc_in = (zc_T_prev, zc_q_v_prev, zc_p_s_prev)
            if any(x is None for x in _zc_in) and not all(
                    x is None for x in _zc_in):
                raise ValueError(
                    "step_unified: the Sundqvist carry is all of zc_T_prev, "
                    "zc_q_v_prev, zc_p_s_prev or none of them")
            sundqvist_prev = (None if zc_T_prev is None else
                              {"zc_T_prev": zc_T_prev,
                               "zc_q_v_prev": zc_q_v_prev,
                               "zc_p_s_prev": zc_p_s_prev})

            if pipeline.ice_skin_prognostic and ice_T_skin is None:
                raise ValueError(
                    "ice_skin_prognostic=True but this lane's carry has no "
                    "ice_T_skin (#2106); the constant T_ice would run "
                    "silently. Seed the skin in the carry (pack_carry("
                    "ice_T_skin=...)).")
            if ice_T_skin is not None:
                # Melt-dependent sea-ice albedo on the carried skin (scalar
                # albedo_ice under "constant").
                from legoesm.ice.shortwave import sea_ice_albedo
                albedo_ice = sea_ice_albedo(
                    pipeline.sea_ice_albedo_scheme, albedo_ice,
                    T_skin=ice_T_skin, h_ice_m=pipeline.ice_thickness_m,
                    melt_width_K=pipeline.sea_ice_melt_ramp_width_K)

            def _skin_tail(skin, held, physics_out, sic, dt):
                # Same per-step update as the MPAS column lane: this step's
                # (fresh or held) radiative net + turbulent fluxes, consumed by
                # the NEXT step's surface blends.  A 5th return value ONLY when
                # the skin is on, so every 4-value caller is unchanged.
                if skin is None:
                    return ()
                from legoesm.forcing.surface_utils import advance_ice_skin
                new = advance_ice_skin(
                    skin, held[1], held[2], physics_out.shflx,
                    physics_out.lhflx, sic, dt_s=dt,
                    h_ice_m=pipeline.ice_thickness_m,
                    melt_cap_width_K=pipeline.ice_skin_melt_cap_width_K)
                return (new.astype(skin.dtype),)

            def _rad_branch(args):
                (T, p_s, q_v, q_c, q_r, conv_prog, u, v, sst, sic, lat, lon,
                 day_of_year, seconds_of_day, dt,
                 solar_weights, s_0, o3_vmr, aerosol_od, aerosol_lw_od,
                 held_dT_rad, held_sw_net_sfc, held_lw_net_sfc,
                 held_sw_up_toa, held_lw_up_toa, held_sw_down_toa,
                 tau_equator, tau_pole, sbm_tau_c, sbm_RH_ref,
                 C_H, C_E, albedo_ice, albedo_ocean,
                 ghg_vmr_override, T_land,
                 q_i, q_s, q_g, N_c, N_r, N_i,
                 sfc_albedo_override, sfc_T_override, sfc_emissivity_override,
                 sfc_shflx_override, sfc_lhflx_override,
                 sfc_taux_override, sfc_tauy_override, sfc_evap_override, sfc_water_heat_override,
                 sfc_lw_up, sfc_sw_up, sfc_sw_down,
                 land_frac, phis,
                 tke, qke, gwd_spectrum,
                 conv_precip, land_ml, w_land, snow, land_ml_params,
                 cloud_fraction, conv_precip_frozen, ice_T_skin) = args
                # The ICON Seifert–Beheng bridge uses phis for interface heights.
                # Learned wrappers also receive land_frac at this boundary.

                def solve_radiation(profiles):
                    rad_result = pipeline.compute_radiation_core(
                            T, p_s, q_v, sst, sic, lat, lon,
                            day_of_year, seconds_of_day,
                            solar_weights, s_0, o3_vmr, aerosol_od,
                            aerosol_lw_od_precomputed=aerosol_lw_od,
                            aerosol_sw_volc_precomputed=aerosol_sw_volc,
                            aerosol_ccn_aod=aerosol_ccn_aod,
                            o3_top_vmr=o3_top_vmr,
                            tau_equator=tau_equator, tau_pole=tau_pole,
                            albedo_ice=albedo_ice, albedo_ocean=albedo_ocean,
                            ghg_vmr_override=ghg_vmr_override,
                            q_c=q_c, q_i=q_i, N_c=N_c, N_i=N_i,
                            cloud_scheme=pipeline._cloud_scheme,
                            u=u, v=v, dt=dt, T_land=T_land,
                            sfc_albedo_override=sfc_albedo_override,
                            sfc_T_override=sfc_T_override,
                            sfc_emissivity_override=sfc_emissivity_override,
                            sfc_lw_up=sfc_lw_up,
                            sfc_sw_up=sfc_sw_up, sfc_sw_down=sfc_sw_down,
                            conv_precip=conv_precip, land_ml=land_ml, w_land=w_land,
                            snow=snow, land_ml_params=land_ml_params,
                            cloud_fraction=cloud_fraction,
                            conv_precip_frozen=conv_precip_frozen,
                            T_ice_skin=ice_T_skin,
                            qc_sgs=profiles,
                            **({"icon_vdiff_land": icon_vdiff_land}
                               if icon_vdiff_land is not None else {}),
                        )
                    (dT_dt_rad, sw_net_sfc, lw_net_sfc,
                     sw_up_toa, lw_up_toa, sw_down_toa, T_land_new, land_ml_new) = rad_result[:8]
                    land_exchange = None if icon_vdiff_land is None else rad_result[8]

                    # Radiation-as-forcing: cut radiation's reverse-mode so the
                    # expensive rrtmgp adjoint never enters the rollout backward
                    # graph (the dominant, grid-size-scaling compile cost).
                    # T_land_new is included (it is a radiation-core output;
                    # leaving it differentiable re-introduces the rrtmgp adjoint)
                    # -> the slab-land skin update is forward-only too. Moot for
                    # ocean-only AIMIP; see build_step_unified docstring SCOPE.
                    if rad_stop_gradient:
                        (dT_dt_rad, sw_net_sfc, lw_net_sfc, sw_up_toa,
                         lw_up_toa, sw_down_toa, T_land_new) = jax.lax.stop_gradient(
                            (dT_dt_rad, sw_net_sfc, lw_net_sfc, sw_up_toa,
                             lw_up_toa, sw_down_toa, T_land_new))

                    return ((dT_dt_rad, sw_net_sfc, lw_net_sfc,
                             sw_up_toa, lw_up_toa, sw_down_toa), T_land_new, land_ml_new, land_exchange)

                if fused_koe:
                    flux_zero = jnp.zeros_like(p_s)
                    if (pipeline.albedo_land is not None and pipeline._uses_jarvis_land_beta(
                            w_land, T_land, flux_zero, q_v[..., -1], p_s)):
                        raise NotImplementedError(
                            "Fused ICON KOE cannot supply current downwelling shortwave to "
                            "Jarvis land evaporation before its turbulence diagnosis")
                    # KOE needs convection and turbulence first. The remaining
                    # eligible processes do not consume the radiation outputs.
                    radiative = (jnp.zeros_like(T),) + (flux_zero,) * 5
                else:
                    radiative, T_land_new, land_ml_new, land_exchange = solve_radiation(qc_sgs)

                physics_out = pipeline.physics_step_no_rad(
                    T, p_s, q_v, q_c, q_r, conv_prog, u, v, sst, sic, lat, dt,
                    *radiative,
                    sbm_tau_c=sbm_tau_c, sbm_RH_ref=sbm_RH_ref,
                    C_H=C_H, C_E=C_E, T_land=T_land,
                    q_i=q_i, q_s=q_s, q_g=q_g, N_c=N_c, N_r=N_r, N_i=N_i,
                    option_moisture=option_moisture,
                    host_omega=host_omega,
                    aerosol_od=aerosol_od,
                    aerosol_ccn_aod=aerosol_ccn_aod,
                    sfc_shflx_override=sfc_shflx_override,
                    sfc_lhflx_override=sfc_lhflx_override,
                    sfc_evap_override=sfc_evap_override,
                    sfc_water_heat_override=sfc_water_heat_override,
                    sfc_taux_override=sfc_taux_override,
                    sfc_tauy_override=sfc_tauy_override,
                    tke=tke, qke=qke, gwd_spectrum=gwd_spectrum,
                    icon_turb_state=icon_turb_state, qc_sgs=qc_sgs,
                    icon_vdiff_state=icon_vdiff_state, phis=phis,
                    T_sfc_override=sfc_T_override, icon_vdiff_land=icon_vdiff_land,
                    land_fraction=land_frac if icon_vdiff_state is not None else None,
                    icon_conv_precip=conv_precip, lon=lon,
                    cell_area=cell_area,
                    dq_v_dt_dyn=dq_v_dt_dyn, turb_dq_v_prev=turb_dq_v_prev,
                    evap_sfc_prev=evap_sfc_prev,
                    w_land=w_land, snow=snow, land_ml=land_ml,
                    land_ml_params=land_ml_params, cloud_fraction=cloud_fraction,
                    T_ice_skin=ice_T_skin, mynn_initflag=mynn_initflag,
                    pblh_prev=zm_pblh_prev,
                    sundqvist_prev=sundqvist_prev,
                    icon_mtnmask=icon_mtnmask,
                )

                if fused_koe:
                    radiative, T_land_new, land_ml_new, land_exchange = solve_radiation(physics_out.qc_sgs)
                    dT_dt_rad, sw_net_sfc, lw_net_sfc, sw_up_toa, lw_up_toa, sw_down_toa = radiative
                    ledger = physics_out.budget_ledger
                    if ledger is not None:
                        from legoesm.core.process_ledger import ROW_RADIATION, ledger_entry

                        dsigma = pipeline.sigma_half[1:] - pipeline.sigma_half[:-1]
                        ledger = ledger.at[ROW_RADIATION].set(ledger_entry(
                            None, dT_dt_rad, p_s, dsigma, area=pipeline._ledger_area))
                    physics_out = physics_out._replace(
                        dT_dt=physics_out.dT_dt + dT_dt_rad,
                        sw_net_sfc=sw_net_sfc, lw_net_sfc=lw_net_sfc,
                        sw_up_toa=sw_up_toa, lw_up_toa=lw_up_toa,
                        sw_down_toa=sw_down_toa, budget_ledger=ledger,
                    )
                if icon_vdiff_land is not None:
                    physics_out = physics_out._replace(icon_vdiff_land=land_exchange)

                # Cast to storage dtype so both lax.cond branches match.
                # The stateful-physics carries are EXEMPT: their dtype is
                # pinned to the carry-in dtype by physics_step_no_rad
                # (storage-downcasting the GWD spectrum here fed an f32
                # carry back into the f64-internal kernel scan next step).
                from legoesm.core.precision import get_policy
                _dt = get_policy().storage
                _cast = lambda x: x.astype(_dt) if hasattr(x, 'astype') else x
                new_held = tuple(_cast(h) for h in radiative)
                _carries = (physics_out.tke, physics_out.qke,
                            physics_out.gwd_spectrum, physics_out.w_land,
                            physics_out.snow, physics_out.cloud_fraction,
                            physics_out.icon_turb_state, physics_out.qc_sgs,
                            physics_out.icon_vdiff_state, physics_out.icon_vdiff_land)
                physics_out = jax.tree.map(_cast, physics_out)
                physics_out = physics_out._replace(
                    tke=_carries[0], qke=_carries[1],
                    gwd_spectrum=_carries[2], w_land=_carries[3],
                    snow=_carries[4], cloud_fraction=_carries[5],
                    icon_turb_state=_carries[6], qc_sgs=_carries[7],
                    icon_vdiff_state=_carries[8], icon_vdiff_land=_carries[9],
                )
                return ((physics_out, new_held, _cast(T_land_new), land_ml_new)
                        + _skin_tail(ice_T_skin, new_held, physics_out, sic,
                                     dt))

            def _no_rad_branch(args):
                (T, p_s, q_v, q_c, q_r, conv_prog, u, v, sst, sic, lat, lon,
                 day_of_year, seconds_of_day, dt,
                 solar_weights, s_0, o3_vmr, aerosol_od, aerosol_lw_od,
                 held_dT_rad, held_sw_net_sfc, held_lw_net_sfc,
                 held_sw_up_toa, held_lw_up_toa, held_sw_down_toa,
                 tau_equator, tau_pole, sbm_tau_c, sbm_RH_ref,
                 C_H, C_E, albedo_ice, albedo_ocean,
                 ghg_vmr_override, T_land,
                 q_i, q_s, q_g, N_c, N_r, N_i,
                 sfc_albedo_override, sfc_T_override, sfc_emissivity_override,
                 sfc_shflx_override, sfc_lhflx_override,
                 sfc_taux_override, sfc_tauy_override, sfc_evap_override, sfc_water_heat_override,
                 sfc_lw_up, sfc_sw_up, sfc_sw_down,
                 land_frac, phis,
                 tke, qke, gwd_spectrum,
                 conv_precip, land_ml, w_land, snow, land_ml_params,
                 cloud_fraction, conv_precip_frozen, ice_T_skin) = args
                del conv_precip_frozen
                del sfc_lw_up, sfc_sw_up, sfc_sw_down  # unused on the no-rad path
                # The ICON Seifert–Beheng bridge uses phis for interface heights.
                # Learned wrappers also receive land_frac at this boundary.

                physics_out = pipeline.physics_step_no_rad(
                    T, p_s, q_v, q_c, q_r, conv_prog, u, v, sst, sic, lat, dt,
                    held_dT_rad, held_sw_net_sfc, held_lw_net_sfc,
                    held_sw_up_toa, held_lw_up_toa, held_sw_down_toa,
                    sbm_tau_c=sbm_tau_c, sbm_RH_ref=sbm_RH_ref,
                    C_H=C_H, C_E=C_E, T_land=T_land,
                    q_i=q_i, q_s=q_s, q_g=q_g, N_c=N_c, N_r=N_r, N_i=N_i,
                    option_moisture=option_moisture,
                    host_omega=host_omega,
                    aerosol_od=aerosol_od,
                    aerosol_ccn_aod=aerosol_ccn_aod,
                    sfc_shflx_override=sfc_shflx_override,
                    sfc_lhflx_override=sfc_lhflx_override,
                    sfc_evap_override=sfc_evap_override,
                    sfc_water_heat_override=sfc_water_heat_override,
                    sfc_taux_override=sfc_taux_override,
                    sfc_tauy_override=sfc_tauy_override,
                    tke=tke, qke=qke, gwd_spectrum=gwd_spectrum,
                    icon_turb_state=icon_turb_state, qc_sgs=qc_sgs,
                    icon_vdiff_state=icon_vdiff_state, phis=phis,
                    T_sfc_override=sfc_T_override, icon_vdiff_land=icon_vdiff_land,
                    land_fraction=land_frac if icon_vdiff_state is not None else None,
                    icon_conv_precip=conv_precip, lon=lon,
                    cell_area=cell_area,
                    dq_v_dt_dyn=dq_v_dt_dyn, turb_dq_v_prev=turb_dq_v_prev,
                    evap_sfc_prev=evap_sfc_prev,
                    w_land=w_land, snow=snow, land_ml=land_ml,
                    land_ml_params=land_ml_params, cloud_fraction=cloud_fraction,
                    T_ice_skin=ice_T_skin, mynn_initflag=mynn_initflag,
                    pblh_prev=zm_pblh_prev,
                    sundqvist_prev=sundqvist_prev,
                    icon_mtnmask=icon_mtnmask,
                )

                # Cast to storage dtype — must match _rad_branch
                # (including the stateful-carry exemption).
                from legoesm.core.precision import get_policy
                _dt = get_policy().storage
                _cast = lambda x: x.astype(_dt) if hasattr(x, 'astype') else x
                new_held = tuple(_cast(h) for h in (
                    held_dT_rad, held_sw_net_sfc, held_lw_net_sfc,
                    held_sw_up_toa, held_lw_up_toa, held_sw_down_toa,
                ))
                _carries = (physics_out.tke, physics_out.qke,
                            physics_out.gwd_spectrum, physics_out.w_land,
                            physics_out.snow, physics_out.cloud_fraction,
                            physics_out.icon_turb_state, physics_out.qc_sgs,
                            physics_out.icon_vdiff_state, physics_out.icon_vdiff_land)
                physics_out = jax.tree.map(_cast, physics_out)
                physics_out = physics_out._replace(
                    tke=_carries[0], qke=_carries[1],
                    gwd_spectrum=_carries[2], w_land=_carries[3],
                    snow=_carries[4], cloud_fraction=_carries[5],
                    icon_turb_state=_carries[6], qc_sgs=_carries[7],
                    icon_vdiff_state=_carries[8], icon_vdiff_land=_carries[9],
                )
                # multilayer land state (if any) rides through the no-rad sub-steps
                # unchanged — it advances only on radiation steps (like the slab).
                return ((physics_out, new_held, _cast(T_land), land_ml)
                        + _skin_tail(ice_T_skin, new_held, physics_out, sic,
                                     dt))

            args = (T, p_s, q_v, q_c, q_r, conv_prog, u, v, sst, sic, lat, lon,
                    day_of_year, seconds_of_day, dt,
                    solar_weights, s_0, o3_vmr, aerosol_od, aerosol_lw_od,
                    held_dT_rad, held_sw_net_sfc, held_lw_net_sfc,
                    held_sw_up_toa, held_lw_up_toa, held_sw_down_toa,
                    tau_equator, tau_pole, sbm_tau_c, sbm_RH_ref,
                    C_H, C_E, albedo_ice, albedo_ocean,
                    ghg_vmr_override, T_land,
                    q_i, q_s, q_g, N_c, N_r, N_i,
                    sfc_albedo_override, sfc_T_override, sfc_emissivity_override,
                    sfc_shflx_override, sfc_lhflx_override,
                    sfc_taux_override, sfc_tauy_override, sfc_evap_override, sfc_water_heat_override,
                    sfc_lw_up, sfc_sw_up, sfc_sw_down,
                    land_frac, phis,
                    tke, qke, gwd_spectrum,
                    conv_precip, land_ml, w_land, snow, land_ml_params,
                    cloud_fraction, conv_precip_frozen, ice_T_skin)

            # Issue #316 fix: when the caller knows at build time which
            # branch to take, skip the cond — keeps only the live branch
            # in the HLO graph and bounds XLA compile time when this
            # function is called inside a long ``lax.scan``.
            if static_need_rad is True:
                del need_rad
                return _rad_branch(args)
            if static_need_rad is False:
                del need_rad
                return _no_rad_branch(args)
            return jax.lax.cond(need_rad, _rad_branch, _no_rad_branch, args)

        step = jax.jit(step_unified) if jit else step_unified
        if any(tracer.name == "qgl" for tracer in self.option_tracers):
            step.icon_2mom_lwf_bound_width_rel = self.micro_config.icon_2mom_lwf_bound_width_rel
        return step


# ---------------------------------------------------------------------------
# Radiation wrapper builders
# ---------------------------------------------------------------------------

def _build_none_radiation_fn(config):
    """Build a zero-tendency radiation_fn for ``radiation='none'``.

    Returns a :class:`RadiationOutput` with all-zero heating rates and SW/LW
    fluxes, so the pipeline EXPLICITLY disables radiation. Previously
    ``radiation='none'`` (a documented disable value) fell through the dispatch
    and silently built the full RRTMGP scheme. Matches the gray/rrtmgp
    radiation_fn call signature (all inputs ignored).
    """
    del config
    from legoesm.atmosphere.physics.radiation.output import RadiationOutput

    @jax.jit
    def radiation_fn(T_col, p_full_col, p_half_col, q_v_col, T_sfc_col,
                     lat_col, lon_col, day_of_year, seconds_of_day,
                     albedo_col, emis_col, o3_vmr_col, aerosol_od_col,
                     solar_weights, s_0=0.0,
                     tau_equator=None, tau_pole=None,
                     ghg_vmr_override=None,
                     aerosol_lw_od_col=None,
                     o3_top_vmr_col=None,
                     cloud_path_liq=None, cloud_path_ice=None,
                     cloud_path_liq_lw=None, cloud_path_ice_lw=None,
                     cloud_r_eff_liq=None, cloud_r_eff_ice=None,
                     cloud_rho_ice=None,
                     cloud_fraction=None, aerosol_sw_volc_col=None):
        del aerosol_lw_od_col, o3_top_vmr_col  # zero-radiation: no-ops
        if aerosol_sw_volc_col is not None:
            raise ValueError("zero radiation cannot consume the volcanic SW "
                             "per-band aerosol optics; use rrtmgp radiation.")
        ncol, nlev = T_col.shape
        z_full = jnp.zeros((ncol, nlev), dtype=T_col.dtype)
        z_half = jnp.zeros((ncol, nlev + 1), dtype=T_col.dtype)
        return RadiationOutput(
            lw_flux_up=z_half, lw_flux_down=z_half,
            sw_flux_up=z_half, sw_flux_down=z_half,
            heating_rate=z_full, lw_heating_rate=z_full,
            sw_heating_rate=z_full,
        )

    return radiation_fn, None


def _build_gray_radiation_fn(config):
    """Build a JIT-compiled gray radiation wrapper from config."""
    from legoesm.atmosphere.physics.radiation.config import GrayRadiationConfig
    from legoesm.core.solar import (
        cos_zenith_angle, daily_mean_insolation,
        earth_sun_distance_factor,
    )
    from legoesm.driver.kernel_registry import (
        RADIATION_REGISTRY, resolve_kernel,
    )

    gray_radiation = resolve_kernel(RADIATION_REGISTRY, "gray")
    diurnal = config.diurnal_cycle
    S_0 = config.S_0
    # Realistic (Berger 1978) orbit for AMIP-II/CMIP; None ⇒ circular orbit,
    # so idealized runs are bit-for-bit unchanged.
    from legoesm.driver.orbit import experiment_orbit
    orbit = experiment_orbit(config)

    gray_config = GrayRadiationConfig(
        tau_equator=config.tau_equator,
        tau_pole=config.tau_pole,
        S_0=S_0,
        sfc_albedo=config.albedo_ocean,
        perpetual_equinox=False,
    )

    @jax.jit
    def radiation_fn(T_col, p_full_col, p_half_col, q_v_col, T_sfc_col,
                     lat_col, lon_col, day_of_year, seconds_of_day,
                     albedo_col, emis_col, o3_vmr_col, aerosol_od_col,
                     solar_weights, s_0=S_0,
                     tau_equator=None, tau_pole=None,
                     ghg_vmr_override=None,
                     aerosol_lw_od_col=None,
                     o3_top_vmr_col=None,
                     cloud_path_liq=None, cloud_path_ice=None,
                     cloud_path_liq_lw=None, cloud_path_ice_lw=None,
                     cloud_r_eff_liq=None, cloud_r_eff_ice=None,
                     cloud_rho_ice=None,
                     cloud_fraction=None, aerosol_sw_volc_col=None):
        del ghg_vmr_override  # gray radiation does not use GHG concentrations
        del aerosol_lw_od_col, o3_top_vmr_col  # gray: no aerosol LW od / ozone
        if aerosol_sw_volc_col is not None:
            raise ValueError("gray radiation cannot consume the volcanic SW "
                             "per-band aerosol optics; use rrtmgp radiation.")
        del cloud_path_liq, cloud_path_ice, cloud_r_eff_liq, cloud_r_eff_ice, cloud_fraction
        del cloud_rho_ice
        del cloud_path_liq_lw, cloud_path_ice_lw  # gray: no cloud optics
        # Rebuild config with traced tau values when provided
        _cfg = gray_config
        if tau_equator is not None:
            _cfg = _cfg._replace(tau_equator=tau_equator)
        if tau_pole is not None:
            _cfg = _cfg._replace(tau_pole=tau_pole)

        if diurnal:
            hour = seconds_of_day / 3600.0
            cos_sza = cos_zenith_angle(lat_col, lon_col, day_of_year, hour,
                                       orbit=orbit)
            # Eccentricity scales the incident flux by (a/r)^2 (1.0 when
            # circular); the cosine carries geometry only.
            eccf = (earth_sun_distance_factor(day_of_year, orbit)
                    if orbit is not None else 1.0)
            insol = s_0 * eccf * jnp.maximum(cos_sza, 0.0)
        else:
            insol = daily_mean_insolation(lat_col, day_of_year, s_0,
                                          orbit=orbit)
        # Thread the pipeline's blended (ice/ocean/land, plus coupler
        # overrides) surface albedo into the gray SW reflection so the
        # solver sees the same surface as the energy budget — previously
        # gray used only the static ``config.sfc_albedo`` and the
        # blended albedo was silently dropped (audit 2026-06-10).
        #
        # NOTE — ``emis_col`` (the blended / coupler-dynamic surface emissivity,
        # incl. the canopy eps_eff) is INTENTIONALLY NOT forwarded here.  Gray
        # radiation keeps its idealized black-surface convention
        # (``GrayRadiationConfig.sfc_emissivity = 1.0``, the Held-Suarez /
        # Frierson default).  Only RRTMGP honours the dynamic surface emissivity
        # (``solve_columns(sfc_emissivity=emis_col)``); threading it into gray
        # would shift every idealized gray run's surface LW by ~3-5 %.  This is a
        # deliberate scheme divergence from the albedo handling above, not the
        # same silently-dropped bug (user decision 2026-06-21).
        del emis_col
        return gray_radiation(
            T=T_col, p_full=p_full_col, p_half=p_half_col,
            sfc_temperature=T_sfc_col, lat=lat_col,
            q_v=q_v_col, insolation=insol, config=_cfg,
            sfc_albedo=albedo_col,
        )

    return radiation_fn, {"scheme": gray_config, "orbit": orbit}


def rrtmgp_config_from_experiment(config, **lane_fields):
    """The RRTMGP config fields every lane takes from the experiment config,
    plus the lane's own (``lane_fields``).  One builder so a new RRTMGP knob
    reaches every lane: ``rrtmgp_use_scan`` used to reach only this pipeline.
    ``use_scan`` None defers to ``rte_utils.recurrent_op_with_halos``, which
    picks scan on GPU/TPU and the unrolled loop on CPU/Metal (issue #273)."""
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import gas_table_files
    lw_gas, sw_gas = gas_table_files(getattr(config, 'rrtmgp_gas_tables', 'reduced'))
    return RRTMGPConfig(
        lw_gas_file=lw_gas,
        sw_gas_file=sw_gas,
        co2_ppmv=config.co2_ppmv,
        ch4_ppbv=config.ch4_ppbv,
        n2o_ppbv=config.n2o_ppbv,
        hcfc22_pptv=config.hcfc22_pptv,
        ccl4_pptv=config.ccl4_pptv,
        cf4_pptv=config.cf4_pptv,
        cfc11_pptv=config.cfc11_pptv,
        cfc12_pptv=config.cfc12_pptv,
        S_0=config.S_0,
        use_scan=getattr(config, 'rrtmgp_use_scan', None),
        gpoint_batch_size=getattr(config, 'rrtmgp_gpoint_batch_size', 0),
        gpoint_checkpoint=getattr(config, 'rrtmgp_gpoint_checkpoint', True),
        column_chunk_size=getattr(config, 'rrtmgp_column_chunk_size', 0),
        overhead_layer=bool(getattr(config, 'rrtmgp_overhead_layer', False)),
        aerosol_delta_scaling=bool(
            getattr(config, 'rrtmgp_aerosol_delta_scaling', True)),
        mitchell_ice_file=getattr(config, 'rrtmgp_mitchell_ice_file', ''),
        ice_optics=getattr(config, 'rrtmgp_ice_optics', 'rrtmgp'),
        ice_lw_cap_width=float(getattr(config, 'rrtmgp_ice_lw_cap_width', 0.25)),
        liquid_optics=getattr(config, 'rrtmgp_liquid_optics', 'rrtmgp'),
        cam6_liquid_file=getattr(config, 'rrtmgp_cam6_liquid_file', ''),
        held_heating_mass_rescale=bool(getattr(
            config, 'rad_held_heating_mass_rescale', False)),
        ghg_profile=getattr(config, 'rrtmgp_ghg_profile', 'uniform'),
        ghg_trcmix_width=getattr(config, 'rrtmgp_ghg_trcmix_width', 0.01),
        **lane_fields,
    )


def solar_config_from_experiment(config):
    """The external-solar config for a run.  Its per-band spectrum is expanded
    to the g-points of the SW table the radiation runs (``rrtmgp_gas_tables``),
    taken from the same map the RRTMGP builder above uses."""
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import gas_table_files
    from legoesm.forcing.external import SolarConfig
    return SolarConfig(
        S_0=config.S_0, source=config.solar_source,
        path=config.solar_file, tsi_var=config.solar_tsi_var,
        spectral_var=config.solar_spectral_var,
        spectral_band_order=getattr(config, "solar_spectral_band_order", "auto"),
        start_year=config.start_year,
        sw_gas_file=gas_table_files(getattr(config, "rrtmgp_gas_tables", "reduced"))[1],
    )


def _build_rrtmgp_radiation_fn(config):
    """Build a JIT-compiled RRTMGP radiation wrapper from config."""
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    from legoesm.core.solar import (
        cos_zenith_angle, daily_mean_insolation, daylight_fraction,
        earth_sun_distance_factor,
    )
    from legoesm.atmosphere.physics.radiation.output import RadiationOutput

    diurnal = config.diurnal_cycle
    S_0 = config.S_0
    # Realistic (Berger 1978) orbit for AMIP-II/CMIP; None ⇒ circular orbit,
    # so idealized runs are bit-for-bit unchanged.
    from legoesm.driver.orbit import experiment_orbit
    orbit = experiment_orbit(config)

    rrtmg_config = rrtmgp_config_from_experiment(
        config,
        sfc_emissivity=config.sfc_emissivity,
        sfc_albedo=config.albedo_ocean,
        include_clouds=(getattr(config, 'cloud_scheme', 'none') != 'none'),
    )

    solver = RRTMGP.from_legoesm_config(rrtmg_config)

    @jax.jit
    def radiation_fn(T_col, p_full_col, p_half_col, q_v_col, T_sfc_col,
                     lat_col, lon_col, day_of_year, seconds_of_day,
                     albedo_col, emis_col, o3_vmr_col, aerosol_od_col,
                     solar_weights, s_0=S_0,
                     tau_equator=None, tau_pole=None,
                     ghg_vmr_override=None,
                     aerosol_lw_od_col=None,
                     o3_top_vmr_col=None,
                     cloud_path_liq=None, cloud_path_ice=None,
                     cloud_path_liq_lw=None, cloud_path_ice_lw=None,
                     cloud_r_eff_liq=None, cloud_r_eff_ice=None,
                     cloud_rho_ice=None,
                     cloud_fraction=None, open_ocean_frac_col=None,
                     aerosol_sw_volc_col=None):
        del tau_equator, tau_pole  # RRTMGP does not use gray optical depth
        _sw_scale = None
        # Eccentricity scales the incident SW *flux* by (a/r)^2; the orbital
        # declination enters the geometry (cos_zenith).  1.0 ⇒ circular orbit.
        eccf = (earth_sun_distance_factor(day_of_year, orbit)
                if orbit is not None else 1.0)
        # Per-step incident irradiance relative to the solver's baked-in S_0.
        # The RRTMGP solver is built ONCE with the static config S_0, so the
        # actual irradiance reaching the SW fluxes must be applied as an output
        # scale: this captures BOTH time-varying TSI (solar_source=file passes
        # s_0 = TSI(t)) AND the (a/r)^2 distance factor.  Without it, the rsdt
        # diagnostic (built from s_0 below) would move while the solved SW
        # fluxes/heating silently stayed at the static S_0 — a hidden TOA
        # energy-budget inconsistency.  s_0 == S_0 and a circular orbit ⇒ 1.0
        # (bit-identical output to the legacy path).
        _irr_scale = (s_0 / S_0) * eccf
        if diurnal:
            hour = seconds_of_day / 3600.0
            cos_sza = cos_zenith_angle(lat_col, lon_col, day_of_year, hour,
                                       orbit=orbit)
            cos_zenith = jnp.maximum(cos_sza, 0.0)
            # Prescribed TOA incident SW = s_0·(a/r)^2·max(cosθ,0) for the rsdt
            # diagnostic (#620); matches _compute_insolation's diurnal return.
            insol = s_0 * eccf * cos_zenith
            # cos_zenith stays geometric; the irradiance (TSI x distance vs the
            # solver's S_0) scales the SW flux.
            _sw_scale = jnp.full((cos_zenith.shape[0],), _irr_scale,
                                 dtype=cos_zenith.dtype)
        else:
            # Daytime-effective cos(SZA): use daylight fraction so the solver
            # sees the correct optical path during sunlit hours.  SW fluxes
            # are then rescaled by f_day to recover daily-mean energy.
            # daily_mean_insolation already includes the (a/r)^2 factor when
            # ``orbit`` is set; divide it out for the geometric cosine.
            insol = daily_mean_insolation(lat_col, day_of_year, s_0,
                                          orbit=orbit)
            f_day = daylight_fraction(lat_col, day_of_year, orbit=orbit)
            f_day_safe = jnp.maximum(f_day, 1.0e-6)
            # insol ∝ s_0·eccf; dividing by (s_0·f_day) leaves a geometric
            # cos_zenith (both s_0 and eccf cancel) — the optical path stays
            # <= 1 and irradiance-independent.
            insol_geom = insol / eccf
            cos_zenith = jnp.clip(
                insol_geom / (s_0 * f_day_safe), 0.0, 1.0,
            )
            _sw_scale = f_day * _irr_scale

        # Water-vapor unit convention: the upstream pipeline passes
        # ``q_v`` as **mixing ratio** r = m_v / m_d.  RRTMGP's internal
        # H2O VMR formula ``mol_ratio * q / (1 - q)`` expects **specific
        # humidity** q = m_v / (m_v + m_d).  Convert at the solver
        # boundary so that gray radiation and other consumers of
        # ``q_v_col`` (e.g. cloud-fraction diagnostics) keep their
        # mixing-ratio inputs while RRTMGP sees the right unit.
        # Audit 2026-05-12 #6, narrowed to RRTMGP per Codex review.
        q_v_specific = q_v_col / (1.0 + jnp.clip(q_v_col, 0.0, None))
        _rad_kwargs = dict(
            T=T_col, p_full=p_full_col, p_half=p_half_col,
            sfc_temperature=T_sfc_col, q_v=q_v_specific,
            cos_zenith=cos_zenith,
            sfc_albedo=albedo_col,
            sfc_emissivity=emis_col,
            o3_vmr=o3_vmr_col,
            aerosol_optical_depth=aerosol_od_col,
            aerosol_absorption_optical_depth_lw=aerosol_lw_od_col,
            **({} if aerosol_sw_volc_col is None
               else {"aerosol_volcanic_moments_sw": aerosol_sw_volc_col}),
            solar_spectral_fraction=solar_weights if solar_weights.size > 0 else None,
            ghg_vmr_override=ghg_vmr_override,
            cloud_path_liq=cloud_path_liq,
            cloud_path_ice=cloud_path_ice,
            cloud_path_liq_lw=cloud_path_liq_lw,
            cloud_path_ice_lw=cloud_path_ice_lw,
            cloud_r_eff_liq=cloud_r_eff_liq,
            cloud_r_eff_ice=cloud_r_eff_ice,
            cloud_rho_ice=cloud_rho_ice,
            cloud_fraction=cloud_fraction,
        )
        if (ghg_vmr_override is not None
                and rrtmg_config.ghg_profile == "cam_trcmix"):
            from legoesm.atmosphere.physics.radiation.cam_ghg_profile import (
                apply_cam_trcmix,
            )
            _rad_kwargs["ghg_vmr_override"] = apply_cam_trcmix(
                ghg_vmr_override, lat_col, p_full_col,
                rrtmg_config.ghg_trcmix_width)
        if o3_top_vmr_col is not None:  # overhead-layer ozone
            _rad_kwargs["o3_top_vmr"] = o3_top_vmr_col
        if open_ocean_frac_col is not None:
            # CESM2.1 ocean albedo split (dynamic_albedo): ``albedo_col`` is
            # the diffuse blend; the direct beam takes the open-ocean zenith
            # curve at THIS call's cosine (the one the solver uses).
            from legoesm.atmosphere.physics.radiation.integration import (
                cesm_direct_surface_albedo,
            )
            _rad_kwargs["sfc_albedo_direct"] = cesm_direct_surface_albedo(
                albedo_col, open_ocean_frac_col, cos_zenith)
        # Column-chunk the rrtmgp solve when configured: the per-block body
        # compiles ONCE at column_chunk_size, capping the super-linear rrtmgp
        # XLA compile time at higher horizontal resolution.  Columns are
        # independent → numerically exact.  ``column_chunk_size`` is a static
        # closure int, so this is a compile-time feature gate (plain ``if``).
        if rrtmg_config.column_chunk_size and rrtmg_config.column_chunk_size > 0:
            result = solver.solve_columns_chunked(
                column_chunk_size=rrtmg_config.column_chunk_size, **_rad_kwargs,
            )
        else:
            result = solver.solve_columns(**_rad_kwargs)

        # Rescale SW fluxes/heating to daily-mean when using daytime-effective SZA
        if _sw_scale is not None:
            s = _sw_scale[:, None]
            result = RadiationOutput(
                lw_flux_up=result.lw_flux_up,
                lw_flux_down=result.lw_flux_down,
                sw_flux_up=result.sw_flux_up * s,
                sw_flux_down=result.sw_flux_down * s,
                heating_rate=result.lw_heating_rate + result.sw_heating_rate * s,
                lw_heating_rate=result.lw_heating_rate,
                sw_heating_rate=result.sw_heating_rate * s,
            )

        # Carry the prescribed TOA insolation so the CMOR rsdt diagnostic
        # reads true TOA incident SW, not the clamped top-halo flux (#620).
        # AFTER the rescale rebuild (which drops the field) so it survives.
        result = result._replace(toa_insolation=insol)
        return result

    return radiation_fn, {"scheme": rrtmg_config, "orbit": orbit}


def _build_ecrad_ifs_radiation_fn(config):
    """``radiation='ecrad_ifs'`` runs on the MPAS column lane's combined
    physics only (vote L2a); the compiled pipeline is built at setup on every
    lane, so it gets a radiation_fn that REFUSES when called rather than a
    silent substitute."""
    del config

    def radiation_fn(*args, **kwargs):
        raise ValueError(
            "radiation='ecrad_ifs' is not wired into the compiled physics "
            "pipeline; it runs on the MPAS column lane only (vote L2a).")

    return radiation_fn, None


# Map radiation scheme names to builder functions.
_RADIATION_BUILDERS: dict[str, callable] = {
    "ecrad_ifs": _build_ecrad_ifs_radiation_fn,  # MPAS lane only; refuses here
    "none": _build_none_radiation_fn,  # explicit zero-radiation (was silently rrtmgp)
    "gray": _build_gray_radiation_fn,
    "rrtmgp": _build_rrtmgp_radiation_fn,
    "rrtmg": _build_rrtmgp_radiation_fn,  # common alias
}


# ---------------------------------------------------------------------------
# Convection resolver
# ---------------------------------------------------------------------------

# Schemes accepted by ``ExperimentConfig.validate_strict`` that the
# unified pipeline can NOT build.  Empty since audit 2026-06-10 — every
# registered convection scheme is wired through
# ``PhysicsPipeline.physics_step_no_rad`` (the carry is a full
# ``(ncol, nlev)`` ``conv_prog_profile`` for the profile-prognostic
# schemes, plus CMT winds / w_grid / moisture-convergence plumbing
# mirroring the bridge factory).  ``tests/unit/test_advertised_buildability.py``
# keeps this shrink-only: adding an entry is a reviewed decision.
_PIPELINE_UNSUPPORTED_CONVECTION = frozenset()


# The land-tile law's one owner lives with the surface layer (the MPAS
# turbulence integration calls it too); re-exported here for its callers.
from legoesm.atmosphere.physics.turbulence.surface_layer import (  # noqa: E402,F401
    land_tile_surface_cfg,
)


def resolve_tiled_surface_configs(config, z0_land=None):
    """(ocean, ice, land) surface-layer configs from an ExperimentConfig.

    The whole chain in one call: the experiment's surface bulk scheme,
    gustiness depth, thermodynamic convention and stability scheme are resolved
    exactly as ``_resolve_turbulence`` resolves them for the run, then the
    three tile laws are derived by the same functions the pipeline uses.

    This exists because a probe that RECONSTRUCTS this chain gets it wrong:
    the #1320 quantification run invented the sea-ice scheme and roughness and
    used a gustiness depth production does not set, and its number had to be
    retracted. Both reviewers of the first version of this seam said the same
    thing -- exposing only the tile derivation still leaves the RESOLUTION to
    be guessed -- so it is exposed here too.

    ``z0_land`` defaults to the experiment's value, falling back to the
    pipeline's own default; pass it only to ask a what-if.

    Returns ``(None, None, None)`` when the selected turbulence scheme carries
    no surface-layer config at all (``turbulence="none"``), rather than
    inventing one.
    """
    from legoesm.atmosphere.physics.turbulence.integration import (
        get_turbulence_fn,
    )
    tc = turbulence_config_for(config)
    _name, _fn, sub = get_turbulence_fn(tc)
    ocean_cfg = getattr(sub, "surface", None)
    if ocean_cfg is None:
        return (None, None, None)
    if z0_land is None:
        z0_land = getattr(config, "surface_z0_land", _DEFAULT_SURFACE_Z0_LAND)
    return tiled_surface_tile_configs(
        ocean_cfg, land_tile_surface_cfg(ocean_cfg, z0_land))


def tiled_surface_tile_configs(ocean_cfg, land_cfg):
    """The THREE surface-layer configs the tiled surface actually runs.

    One owner for the tile laws, so a probe, a port or a scorecard can ask what
    the run does instead of reconstructing it.  That reconstruction is not a
    hypothetical failure: the #1320 quantification probe was retracted because
    it invented the ice tile's scheme and roughness and then compared the port
    against its own invention.

    Parameters
    ----------
    ocean_cfg
        The OCEAN tile law: the experiment's resolved surface config, exactly
        as ``turbulence_config.surface`` gives it (so ``--surface-bulk-scheme``,
        the gustiness depth and the thermodynamic convention are already in).
    land_cfg
        The LAND tile law, from ``PhysicsPipeline._land_tile_surface_cfg`` --
        shared with the unified slab surface-energy balance so the two sides
        cannot diverge into different land flux laws.

    Returns
    -------
    (ocean_cfg, ice_cfg, land_cfg)
        ``ice_cfg`` is the ocean law with ``bulk_scheme="constant"``: sea ice
        runs the constant-coefficient surface layer, NOT the ocean's MOST or
        COARE scheme and NOT a roughness of its own.  That single fact is what
        the retracted probe got wrong.
    """
    return ocean_cfg, ocean_cfg._replace(bulk_scheme="constant"), land_cfg


def convection_config_for(config, grid_dx_m=None):
    """The ``ConvectionConfig`` (scheme + tuned per-scheme leaf) to build a
    combined-physics convection kernel from.

    Single source of truth mirroring :func:`turbulence_config_for`: the
    combined-physics lanes (MPAS, spectral) previously built
    ``ConvectionConfig(scheme=...)`` with BARE scheme defaults, so every
    tuned ExperimentConfig field (``bechtold_*``, ``sbm_tau_c``,
    ``convective_precip_efficiency``, ...) silently never reached them —
    the same gap class as the 2026-07-23 hard-sat override. This wraps the
    FV resolver so all lanes share ONE tuned leaf.

    ``grid_dx_m``: the caller's grid spacing [m] (sqrt of mean cell area).
    Fills Bechtold's IFS ZTAURES ``dx_m`` when the user left the 0.0
    sentinel — otherwise the deep CAPE closure runs the legacy
    resolution-agnostic turnover (factor 1.0 instead of ~3 at 2°),
    over-vigorous convection on coarse meshes (codex 2026-07-23 finding A).
    An explicit ``bechtold_dx_m``/``--params`` value always wins.  Static
    Python float — trace-time constant, no retrace.
    """
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig

    scheme = config.convection
    cc = ConvectionConfig(scheme=scheme)
    _zm_overrides(config)  # refuse zm_* before the "none" early return
    if scheme == "none":
        return cc
    cc = cc._replace(rain_to_surface=bool(
        getattr(config, "convective_rain_to_surface", False)))
    _, leaf = _resolve_convection(config)
    if leaf is None or scheme not in cc._fields:
        # Schemes without a leaf slot (or resolver-handled specially) keep
        # the plain scheme selection — the factory dispatch validates it.
        return cc
    leaf = _fill_bechtold_dx(scheme, leaf, grid_dx_m)
    cc = cc._replace(**{scheme: leaf})
    # WRF Tiedtke always runs cumulus friction (no enable_cmt knob).
    if ((getattr(leaf, "enable_cmt", False) or scheme == "tiedtke")
            and _is_mpas_grid(config)):
        # The MPAS bridge reconstructs winds only on this explicit switch;
        # any scheme whose CMT resolved ON for an MPAS run asks for it
        # (Bechtold via _resolve_enable_cmt; Zhang-McFarlane / Tiedtke via
        # their leaf default).  Gating this on Bechtold alone handed ZM zero
        # winds and silently discarded its momtran output.
        cc = cc._replace(mpas_cmt=True)
    return cc


def _fill_bechtold_dx(scheme, leaf, grid_dx_m):
    """Bechtold ``dx_m`` from the grid when the user left the 0.0 sentinel
    (see :func:`convection_config_for`); every other case unchanged."""
    if (scheme == "bechtold" and grid_dx_m is not None
            and float(grid_dx_m) > 0.0 and leaf.dx_m == 0.0):
        return leaf._replace(dx_m=float(grid_dx_m))
    return leaf


def _zm_overrides(config):
    """ZM leaf overrides from the flat zm_* scalars; refuses them when the run
    does not select zhang_mcfarlane (they would be silently inert)."""
    from legoesm.driver.config import (
        ZM_CHOICE_FIELDS, ZM_SCALAR_FIELDS, ZM_TRIGGER_FIELDS, ZM_WIDTH_FIELDS,
    )

    table = {**ZM_SCALAR_FIELDS, **ZM_WIDTH_FIELDS, **ZM_TRIGGER_FIELDS,
             **ZM_CHOICE_FIELDS}
    given = [f for f in table if getattr(config, f, None) is not None]
    if given and config.convection != "zhang_mcfarlane":
        raise ValueError(
            f"{given} are Zhang-McFarlane parameters; got "
            f"convection={config.convection!r}, which does not read them.")
    _bools = [f for f in given if f in ZM_SCALAR_FIELDS
              and isinstance(getattr(config, f), bool)]
    if _bools:  # float() would read YAML true/false as 1.0/0.0 (#2708)
        raise ValueError(f"{_bools} must be numbers, not booleans.")
    out = {table[f]: float(getattr(config, f)) for f in given
           if f in ZM_SCALAR_FIELDS}
    widths = {ZM_WIDTH_FIELDS[f]: getattr(config, f) for f in given
              if f in ZM_WIDTH_FIELDS}
    if widths:
        # Raw values: float() would read a YAML ``false`` as 0 = the hard switch.
        from legoesm.atmosphere.physics.convection.config import (
            ZhangMcFarlaneConfig,
        )
        from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
            validate_detrain_widths,
        )
        validate_detrain_widths(*(widths.get(leaf, getattr(
            ZhangMcFarlaneConfig(), leaf)) for leaf in ZM_WIDTH_FIELDS.values()))
        out.update({k: float(v) for k, v in widths.items()})
    for f in given:
        if f in ZM_TRIGGER_FIELDS:
            from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
                validate_trigger_width,
            )
            v = getattr(config, f)
            validate_trigger_width(v)
            out[ZM_TRIGGER_FIELDS[f]] = float(v)
        if f in ZM_CHOICE_FIELDS:
            from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
                parcel_heat_capacities,
            )
            v = getattr(config, f)
            parcel_heat_capacities(v)
            out[ZM_CHOICE_FIELDS[f]] = v
    return out


def _resolve_convection(config):
    """Resolve convection kernel and config from ExperimentConfig.

    Returns (kernel_fn, kernel_config).

    All registered schemes are supported.  Scalar-prognostic schemes
    (mass_flux ``M_c``, edmf ``a_u``) thread a ``(ncol,)`` carry;
    profile-prognostic schemes (zhang_mcfarlane, kain_fritsch, emanuel,
    tiedtke, bechtold) thread the full ``(ncol, nlev)``
    ``conv_prog_profile`` — see the trait-driven dispatch in
    ``physics_step_no_rad``.

    One explicit exclusion: Bechtold with ``enable_stochastic=True``
    needs a per-segment PRNG-key carry that the unified driver does not
    thread (the AR1 state would also need a checkpoint slot).  The
    deterministic default (``enable_stochastic=False``) is bit-identical
    to the bridge path; stochastic runs use
    :func:`legoesm.atmosphere.physics.convection.integration.make_convection_physics`.
    """
    from legoesm.atmosphere.physics.convection.config import (
        ConvectionConfig,
        SBMConfig,
    )
    from legoesm.driver.kernel_registry import (
        CONVECTION_REGISTRY, resolve_kernel,
    )

    scheme = config.convection
    _zm_set = _zm_overrides(config)
    if scheme == "none":
        return _noop_convection, None

    conv_fn = resolve_kernel(CONVECTION_REGISTRY, scheme)

    # Build the per-scheme config
    if scheme == "sbm":
        conv_config = SBMConfig(
            tau_c=config.sbm_tau_c,
            rh_ref=config.sbm_RH_ref,
            cape_threshold=getattr(config, 'sbm_cape_threshold', 70.0),
        )
    elif scheme == "bechtold":
        # Expose the Bechtold CAPE trigger threshold so it is tunable for the
        # coarse-resolution convective-precip deficit (default matches
        # BechtoldConfig.cape_threshold ⇒ byte-identical when unset).  Also
        # thread the shared convective rain-split knob (#832 follow-up):
        # Bechtold otherwise detrains 100% of its condensate to cloud (no
        # dq_r_conv_dt), the over-bright-anvil / dry-column-runaway failure
        # mode; precip_efficiency > 0 drains it as rain like Tiedtke.
        from legoesm.atmosphere.physics.convection.config import BechtoldConfig
        # #929 None-sentinel precip_efficiency + campaign split/downdraft
        # threading, combined.  ``None`` keeps BechtoldConfig's 0.7 default (ON,
        # the anvil-drain fix); an EXPLICIT value overrides (0.0 = legacy).
        _pe = getattr(config, "convective_precip_efficiency", None)
        _bechtold_kwargs = dict(
            cape_threshold=getattr(config, 'bechtold_cape_threshold', 70.0),
            # #869 campaign levers: mass-flux stability cap + Gregory-1997 CMT
            # coefficients.  Defaults match BechtoldConfig.
            # The ExperimentConfig field (2026-09-15); the earlier
            # getattr(..., 'bechtold_m_b_max', 0.02) read a field that never
            # existed and silently capped every run at 0.02.
            M_b_max=config.bechtold_M_b_max,
            # Vertical subsidence solve selector (day-65 blowup bisect,
            # 2026-07-22): fallback matches the BechtoldConfig default.
            subsidence_solve=getattr(
                config, 'bechtold_subsidence_solve', 'implicit_flux'),
            # Rain vapour-sink placement (2026-09-21): fallback matches the
            # BechtoldConfig default (formation-local).
            rain_vapor_sink=getattr(config, 'bechtold_rain_vapor_sink', 'formation'),
            enable_cmt=_resolve_enable_cmt(config),
            cmt_c_u=getattr(config, 'bechtold_cmt_c_u', 0.7),
            cmt_c_d=getattr(config, 'bechtold_cmt_c_d', 0.7),
            p_conv_top_pa=getattr(config, 'bechtold_conv_top_pa', 15000.0),
            # Bechtold takes this dedicated branch (never the shared _split
            # block below), so thread the precip-split selector + autoconv
            # params HERE or "--convective-precip-split autoconversion" silently
            # runs the constant split (codex HIGH).
            precip_split_scheme=getattr(config, 'convective_precip_split', 'constant'),
            autoconv_q_c_crit=getattr(config, 'autoconv_q_c_crit', 5.0e-4),
            autoconv_pe_max=getattr(config, 'autoconv_pe_max', 0.9),
            # Convective-downdraft strength (#847) + penetrative transport
            # (opt-in): re-evaporation moistens the sub-cloud layer; the
            # transport advects low-MSE dry air down (downdraft_alpha·M_b),
            # drying the BL.  Defaults reproduce BechtoldConfig (byte-identical).
            downdraft_evap_efficiency=getattr(config, 'bechtold_downdraft_evap', 0.05),
            downdraft_alpha=getattr(config, 'bechtold_downdraft_alpha', 0.3),
            downdraft_RH_min=getattr(config, 'bechtold_downdraft_rh_min', 0.2),
            downdraft_transport=getattr(config, 'bechtold_downdraft_transport', False),
            downdraft_entrain_rate=getattr(config, 'bechtold_downdraft_entrain_rate', 3.0e-4),
            downdraft_detrain_scale_m=getattr(config, 'bechtold_downdraft_detrain_scale_m', 700.0),
            # Full IFS deep CAPE closure (PR #1095) — threaded so the flag is
            # REACHABLE from the AMIP driver.  Missing-field fallback = True,
            # matching both config defaults (a config-like caller without the
            # field gets the scheme default, not the legacy closure).
            use_ifs_cape_closure=getattr(
                config, 'bechtold_use_ifs_cape_closure', True),
            use_ifs_ascent=getattr(config, 'bechtold_use_ifs_ascent', False),
            ifs_variant=getattr(config, 'bechtold_ifs_variant', 'openifs'),
            # IFS Kessler sub-cloud rain evaporation (fallback True =
            # the scheme default since the 2026-07-16 flip).
            use_ifs_subcloud_evap=getattr(
                config, 'bechtold_use_ifs_subcloud_evap', True),
            # IFS in-updraft precipitation formation (fallback True = the
            # scheme default since the 2026-07-16 flip).
            use_ifs_inplume_precip=getattr(
                config, 'bechtold_use_ifs_inplume_precip', True),
            rprcon=getattr(config, 'bechtold_rprcon', 1.4e-3),
            epsilon_deep=getattr(config, 'bechtold_epsilon_deep', 1.75e-3),
            delta_deep=getattr(config, 'bechtold_delta_deep', 0.75e-4),
            capdcycl_land_tau_scale=getattr(
                config, 'bechtold_capdcycl_land_tau_scale', 1.0),
            subcloud_evap_scale=getattr(config, 'bechtold_subcloud_evap_scale', 1.0),
            rhebc_land=getattr(config, 'bechtold_rhebc_land', 0.75),
            rhebc_land_deep=getattr(config, 'bechtold_rhebc_land_deep', 0.70),
            dnoprc=getattr(config, 'bechtold_dnoprc', 3.0e-4),
            dx_m=getattr(config, 'bechtold_dx_m', 0.0),
            use_ifs_downdraft=getattr(
                config, 'bechtold_use_ifs_downdraft', True),
            use_ifs_shallow_closure=getattr(
                config, 'bechtold_use_ifs_shallow_closure', False),
            use_ifs_capdcycl=getattr(
                config, 'bechtold_use_ifs_capdcycl', True),
            ifs_shallow_nosupply=config.bechtold_ifs_shallow_nosupply,
            ifs_hard_switches=config.bechtold_ifs_hard_switches,
            icon_lpi=config.bechtold_icon_lpi,
            icon_lfd=config.bechtold_icon_lfd,
            ifs_openifs_cloud_top_fixer=config.bechtold_ifs_openifs_cloud_top_fixer,
            ifs_enthalpy_correction=config.bechtold_ifs_enthalpy_correction,
            use_ifs_land_rhebc=getattr(
                config, 'bechtold_use_ifs_land_rhebc', True),
            use_ifs_snow_melt=getattr(
                config, 'bechtold_use_ifs_snow_melt', True),
        )
        if _pe is not None:
            _bechtold_kwargs["precip_efficiency"] = _pe
        _w = config.bechtold_snow_refill_width_kg_m2_s
        if _w is not None:
            from legoesm.core.smooth import validate_smoothing_width
            validate_smoothing_width("bechtold_snow_refill_width_kg_m2_s", _w)
            _bechtold_kwargs["snow_refill_width_kg_m2_s"] = float(_w)
        conv_config = BechtoldConfig(**_bechtold_kwargs)
    else:
        cc = ConvectionConfig(scheme=scheme)
        conv_config = getattr(cc, scheme)
        # #832/#929: thread the shared ExperimentConfig convective rain-split
        # knob into EVERY mass-flux scheme whose config exposes
        # ``precip_efficiency`` (tiedtke, zhang_mcfarlane, kain_fritsch,
        # mass_flux, edmf — the shared ``split_convective_rain``; Bechtold is
        # threaded in its own branch above).  ``None`` (the default sentinel)
        # keeps each scheme's OWN default (Tiedtke 0.0 = legacy no-split,
        # byte-identical); an EXPLICIT >0 value overrides it.
        _pe = getattr(config, "convective_precip_efficiency", None)
        if (_pe is not None and _pe > 0.0
                and hasattr(conv_config, "precip_efficiency")):
            conv_config = conv_config._replace(precip_efficiency=_pe)
        if scheme == "kain_fritsch":
            conv_config = conv_config._replace(
                variant=config.kain_fritsch_variant)
        # Emanuel FU/FV (#2266): an explicit emanuel_enable_cmt wins; None
        # keeps EmanuelConfig.enable_cmt.
        _em_cmt = getattr(config, "emanuel_enable_cmt", None)
        if scheme == "emanuel" and _em_cmt is not None:
            conv_config = conv_config._replace(enable_cmt=bool(_em_cmt))
        if scheme == "zhang_mcfarlane":
            conv_config = conv_config._replace(
                land_fraction=config.zm_land_fraction,
                transport_cloud_tracers=config.zm_transport_cloud_tracers,
                positivity_after_zm=config.positivity_after_zm,
                **_zm_set)

        # Convective precip-split SCHEME (Bechtold / Tiedtke expose
        # ``precip_split_scheme`` + the autoconv params).  "autoconversion"
        # replaces the constant ``precip_efficiency`` with the PHYSICAL
        # Sundqvist-1978 split on the plume updraft cloud water.  hasattr-guarded
        # so a scheme without the field keeps its default "constant"; the scheme
        # body raises on an unknown value (dispatch-hardening).
        _split = getattr(config, "convective_precip_split", "constant")
        # Thread the Sundqvist-split autoconversion scalars UNCONDITIONALLY on
        # any scheme that exposes them (tiedtke here; bechtold threads its own
        # dedicated kwargs above) — mirroring bechtold, so the --params /
        # _ATM_SCALAR_PARAM_MAP reachability claim holds regardless of the
        # split selector.  Byte-identical at defaults (5.0e-4 / 0.9 == the
        # scheme defaults); the values are inert until the split activates.
        if hasattr(conv_config, "precip_split_scheme"):
            conv_config = conv_config._replace(
                autoconv_q_c_crit=getattr(config, "autoconv_q_c_crit", 5.0e-4),
                autoconv_pe_max=getattr(config, "autoconv_pe_max", 0.9))
        if _split != "constant":
            if not hasattr(conv_config, "precip_split_scheme"):
                # A requested non-constant split on a scheme that cannot honour
                # it must fail loudly, not silently run constant physics (codex
                # MED). Only bechtold exposes the plume q_c_u it needs.
                raise ValueError(
                    f"convective_precip_split={_split!r} requires a convection "
                    "scheme with the physical autoconversion split (bechtold); "
                    f"scheme {scheme!r} does not support it")
            conv_config = conv_config._replace(precip_split_scheme=_split)

    _check_pipeline_convection_supported(scheme, conv_config)

    return conv_fn, conv_config


def _resolve_enable_cmt(config) -> bool:
    """Bechtold CMT switch: an explicit ``bechtold_enable_cmt`` wins; unset is
    the scheme default (``BechtoldConfig.enable_cmt``) on EVERY lane.  It used
    to resolve OFF on MPAS only (F22, review 2026-10-10: the same deck ran
    different physics per grid); MPAS reconstructs cell winds for CMT since
    2026-09-15, so no lane needs a different default."""
    from legoesm.atmosphere.physics.convection.config import BechtoldConfig

    val = getattr(config, "bechtold_enable_cmt", None)
    if val is not None:
        return bool(val)
    return bool(BechtoldConfig().enable_cmt)


def _is_mpas_grid(config) -> bool:
    from legoesm.driver.config import normalize_grid_type

    _grid = getattr(config, "grid", None)
    _gt = (getattr(_grid, "grid_type", None) if _grid is not None
           else getattr(config, "grid_type", "cubed_sphere"))
    return normalize_grid_type(_gt) in ("mpas", "voronoi")


def _check_pipeline_convection_supported(scheme, conv_config):
    """Build-time guard: reject convection configs whose extra state the
    unified driver cannot thread.  Currently only Bechtold's stochastic
    mode (today's ``ExperimentConfig`` cannot reach it — Bechtold
    tunables aren't exposed there yet — but the guard keeps any future
    tunable wiring from silently running the deterministic path)."""
    if scheme == "bechtold" and getattr(conv_config, "enable_stochastic", False):
        raise NotImplementedError(
            "bechtold with enable_stochastic=True is not supported by the "
            "unified driver pipeline: the stochastic AR1 multiplier needs "
            "a per-segment PRNG-key carry (and a conv_stoch_state "
            "checkpoint slot) that the driver does not thread.  Run the "
            "deterministic default (enable_stochastic=False, bit-identical "
            "plumbing), or drive the scheme through `legoesm.atmosphere."
            "physics.convection.integration.make_convection_physics`."
        )


def _noop_convection(T, q_v, p_full, p_half, dt, config):
    """No-op convection kernel returning zeros."""
    from legoesm.atmosphere.physics.convection.output import ConvectionOutput
    ncol, nlev = T.shape
    z2 = jnp.zeros_like(T)
    z1 = jnp.zeros((ncol,), dtype=T.dtype)
    return ConvectionOutput(
        dT_dt=z2, dq_v_dt=z2, dq_c_conv_dt=z2, cape=z1, convective_mask=z1,
        precip_frozen_sfc=z1,  # no precipitation, nothing frozen (F29)
    )


# ---------------------------------------------------------------------------
# Microphysics resolver
# ---------------------------------------------------------------------------

# Schemes accepted by ``ExperimentConfig.validate_strict`` that the
# unified pipeline can NOT build.  Empty since audit 2026-06-10 (p3 and
# ml_emulator are wired below); shrink-only, guarded by
# ``tests/unit/test_advertised_buildability.py``.
_PIPELINE_UNSUPPORTED_MICROPHYSICS = frozenset()


def required_microphysics_tracer_slots(
    scheme_name: str,
    scheme_config=None,
) -> int:
    """Return the canonical minimum global tracer slots for a scheme."""
    from legoesm.atmosphere.physics.microphysics.integration import (
        min_tracer_slots,
    )

    try:
        return int(min_tracer_slots(scheme_name, scheme_config))
    except KeyError as exc:
        raise ValueError(
            f"Unknown microphysics scheme {scheme_name!r}; cannot determine "
            "required tracer slots."
        ) from exc


# Convection schemes that detrain cloud ICE (``dq_i_conv_dt``): a warm-trio
# microphysics then needs the q_i slot to receive it (issue #2781).
_ICE_DETRAINING_CONVECTION = ("tiedtke",)


def moisture_registry_for(scheme_name: str, scheme_config=None,
                          convection=None):
    """The driver's tracer registry for a microphysics scheme: the
    warm-rain trio unless the scheme needs the ice/number slots, then the
    full nine (ten, + the snow number N_s, for Morrison's CAM6 MG2 mode --
    pass the run's ``scheme_config``, :func:`registry_scheme_config`).  ONE
    selector for the MPAS lane's driver and the fv3_duo
    column model's slot list, so both carry the same names in the same
    order (the duo's q_<i> is a slot index).

    ``convection`` (optional): with ``microphysics='sundqvist'`` and an
    ice-detraining convection scheme (WRF Tiedtke) the registry is the warm
    trio plus q_i (slot [3], the full layout's prefix) so the detrained ice is
    carried and Sundqvist condenses / precipitates it (issue #2781); every
    other combination is unchanged."""
    from legoesm.core.tracers import (
        TracerInfo, TracerRegistry, make_full_moisture_registry,
        make_moisture_registry, option_tracers)
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    mc = MicrophysicsConfig(scheme=scheme_name, **(
        {} if scheme_config is None else {scheme_name: scheme_config}))
    options = option_tracers(mc)
    if options:
        return TracerRegistry(tracers=make_full_moisture_registry().tracers + options)
    if scheme_name == "ifs_cloudsc":
        # IFS CLOUDSC carries a prognostic, advected cloud fraction (vote
        # VC18a): the full nine in FV3 water order, then the fraction as a
        # passenger.  Only for this scheme; every other registry unchanged.
        return TracerRegistry(tracers=make_full_moisture_registry().tracers + (
            TracerInfo("cloud_fraction_ifs", "1", True, True,
                       "IFS prognostic cloud fraction"),))
    warm = make_moisture_registry()
    need = required_microphysics_tracer_slots(scheme_name, scheme_config)
    if need > warm.n_tracers:
        return make_full_moisture_registry(
            snow_number=need > make_full_moisture_registry().n_tracers)
    if scheme_name == "sundqvist" and convection in _ICE_DETRAINING_CONVECTION:
        return TracerRegistry(
            tracers=make_full_moisture_registry().tracers[:warm.n_tracers + 1])
    return warm


def registry_scheme_config(config):
    """The run's resolved scheme config leaf for ``config.microphysics`` (the
    flat ``morrison_*`` rows threaded in, as every lane builds it), i.e. what
    :func:`moisture_registry_for` keys the optional slots on (Morrison's CAM6
    MG2 mode carries the snow number).  ``None`` for ``microphysics='none'``."""
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    leaf = getattr(MicrophysicsConfig(scheme=config.microphysics),
                   config.microphysics, None)
    if leaf is None:
        return None
    if config.microphysics == "seifert_beheng":
        leaf = leaf._replace(variant=config.seifert_beheng_variant,
                             icon_2mom_lprogmelt=config.icon_2mom_lprogmelt,
                             icon_2mom_luse_mu_Dm_rain=config.icon_2mom_luse_mu_Dm_rain)
    return thread_morrison_scalars(config, config.microphysics, leaf)


def validate_microphysics_tracer_slots(
    scheme_name: str,
    have_slots: int,
    *,
    context: str,
    scheme_config=None,
) -> int:
    """Fail loudly if a global tracer state cannot hold scheme tendencies."""
    need_slots = required_microphysics_tracer_slots(scheme_name, scheme_config)
    if have_slots < need_slots:
        raise ValueError(
            f"{context} has too few tracer slots for microphysics scheme "
            f"{scheme_name!r}: have={have_slots}, need={need_slots}. "
            "Slot layout is [0]=q_v, [1]=q_c, [2]=q_r, [3]=q_i, "
            "[4]=q_s, [5]=q_g, [6]=N_c, [7]=N_r, [8]=N_i."
        )
    return need_slots


def thread_morrison_scalars(config, scheme, micro_config):
    """Forward user-touched ``morrison_*`` flat scalars to the shared applier.

    Explicit attribute reads (not getattr-with-a-variable) so the
    flag-reachability AST audit can SEE them — a dynamic read is exactly the
    blind spot its review documented.  Values equal to the ExperimentConfig
    default are NOT forwarded: the defaults are locked equal to the
    MorrisonConfig leaves by test, so an untouched config is byte-identical
    on Morrison and silent on every other scheme.  Shared by the FV
    (``_resolve_microphysics``) and MPAS (``model_driver``) lanes.
    """
    from legoesm.driver.config import refuse_bool_floats
    refuse_bool_floats(config)  # float() reads YAML true/false as 1/0 (#2708)
    import math

    from legoesm.driver.config import ExperimentConfig as _ExpCfg

    # ONE tolerance for both touched-ness (here, vs the flat default) and
    # application (in the applier, vs the current leaf): float32-host storage
    # noise is ~1.2e-7 relative (2^-23), so differences below 1e-6 relative
    # are treated as THE DEFAULT everywhere — never half-recognised as
    # "touched" but then not applied (codex 2026-07-26 round 2, item 4).
    # These are order-of-magnitude process coefficients; a deliberate retune
    # below 1e-6 relative is physically meaningless.
    _touched = {}
    for _exp_name, _leaf_name, _val in (
        ("morrison_bergeron_rate", "bergeron_rate",
         getattr(config, "morrison_bergeron_rate", None)),
        ("morrison_rime_coeff", "rime_coeff",
         getattr(config, "morrison_rime_coeff", None)),
        ("morrison_dep_coeff", "dep_coeff",
         getattr(config, "morrison_dep_coeff", None)),
        ("morrison_agg_coeff", "agg_coeff",
         getattr(config, "morrison_agg_coeff", None)),
        ("morrison_k_au", "k_au",
         getattr(config, "morrison_k_au", None)),
        ("morrison_fall_a_i", "fall_a_i",
         getattr(config, "morrison_fall_a_i", None)),
        ("morrison_hom_ice_nuc_N", "hom_ice_nuc_N",
         getattr(config, "morrison_hom_ice_nuc_N", None)),
        ("morrison_autocon_fact", "autocon_fact",
         getattr(config, "morrison_autocon_fact", None)),
        ("morrison_accre_enhan_fact", "accre_enhan_fact",
         getattr(config, "morrison_accre_enhan_fact", None)),
        ("morrison_mg2_berg_eff_factor", "mg2_berg_eff_factor",
         getattr(config, "morrison_mg2_berg_eff_factor", None)),
        ("morrison_mg2_drop_readjust_log_width", "mg2_drop_readjust_log_width",
         getattr(config, "morrison_mg2_drop_readjust_log_width", None)),
        ("morrison_mg2_drop_early_reset_log_width", "mg2_drop_early_reset_log_width",
         getattr(config, "morrison_mg2_drop_early_reset_log_width", None)),
        ("morrison_mg2_drop_sed_reset_log_width", "mg2_drop_sed_reset_log_width",
         getattr(config, "morrison_mg2_drop_sed_reset_log_width", None)),
        ("morrison_mg2_slope_floor_rel_width", "mg2_slope_floor_rel_width",
         getattr(config, "morrison_mg2_slope_floor_rel_width", None)),
        ("morrison_sed_cfl_substeps_width", "sed_cfl_substeps_width",
         getattr(config, "morrison_sed_cfl_substeps_width", None)),
        ("morrison_qsfm_freeze_ramp_K", "qsfm_freeze_ramp_K",
         getattr(config, "morrison_qsfm_freeze_ramp_K", None)),
        ("morrison_cirrus_T_width_K", "cirrus_T_width_K",
         getattr(config, "morrison_cirrus_T_width_K", None)),
        ("morrison_cirrus_rel_width", "cirrus_rel_width",
         getattr(config, "morrison_cirrus_rel_width", None)),
        ("morrison_hetfrz_T_width_K", "hetfrz_T_width_K",
         getattr(config, "morrison_hetfrz_T_width_K", None)),
        ("morrison_hetfrz_rel_width", "hetfrz_rel_width",
         getattr(config, "morrison_hetfrz_rel_width", None)),
        ("morrison_melt_sharpness", "melt_sharpness",
         getattr(config, "morrison_melt_sharpness", None)),
        ("morrison_ice_nuc_radius", "ice_nuc_radius",
         getattr(config, "morrison_ice_nuc_radius", None)),
        ("morrison_boutle_fsd_factor", "boutle_fsd_factor",
         getattr(config, "morrison_boutle_fsd_factor", None)),
        ("morrison_boutle_overcast_ramp_width", "boutle_overcast_ramp_width",
         getattr(config, "morrison_boutle_overcast_ramp_width", None)),
    ):
        if _val is not None and not math.isclose(
                float(_val), float(_ExpCfg._field_defaults[_exp_name]),
                rel_tol=1e-6, abs_tol=0.0):
            _touched[_leaf_name] = float(_val)
    # DCS: an explicit value always wins; unset (None) stays unset on the leaf
    # and resolves by flavour at scheme entry (resolve_morrison_flavor).
    _dcs = getattr(config, "morrison_ice_snow_d_auto", None)
    if _dcs is not None:
        _touched["ice_snow_d_auto"] = float(_dcs)
    # Flavor is a string selector, not a float: forward only when it deviates
    # from the leaf default ("mg"), mirroring the touched-scalar rule so a
    # default config stays byte-identical on Morrison and silent elsewhere.
    _flavor = getattr(config, "morrison_flavor", None)
    if _flavor in (None, "mg"):
        _flavor = None
    _wrs = getattr(config, "morrison_warm_rain_scheme", None)
    if _wrs == _ExpCfg._field_defaults["morrison_warm_rain_scheme"]:
        _wrs = None
    _sed_sub = getattr(config, "morrison_sed_cfl_substeps",
                       _ExpCfg._field_defaults["morrison_sed_cfl_substeps"])
    _sed_strict = getattr(config, "morrison_sed_cfl_substeps_strict",
                          _ExpCfg._field_defaults["morrison_sed_cfl_substeps_strict"])
    _sed_max = getattr(config, "morrison_sed_cfl_substeps_max",
                       _ExpCfg._field_defaults["morrison_sed_cfl_substeps_max"])
    _graupel = getattr(config, "morrison_do_graupel",
                       _ExpCfg._field_defaults["morrison_do_graupel"])
    _incloud = getattr(config, "morrison_warm_rain_incloud",
                       _ExpCfg._field_defaults["morrison_warm_rain_incloud"])
    _prog_nc = getattr(config, "morrison_prognostic_droplet_number",
                       _ExpCfg._field_defaults["morrison_prognostic_droplet_number"])
    _sed_spec = getattr(config, "morrison_specified_nc_droplet_sedimentation",
                        _ExpCfg._field_defaults[
                            "morrison_specified_nc_droplet_sedimentation"])
    _acc_ice = getattr(config, "morrison_mg2_snow_accretes_ice",
                       _ExpCfg._field_defaults["morrison_mg2_snow_accretes_ice"])
    _acc_rain = getattr(config, "morrison_mg2_snow_accretes_rain",
                        _ExpCfg._field_defaults["morrison_mg2_snow_accretes_rain"])
    _mg2_cam = getattr(config, "morrison_mg2_cam_inputs",
                       _ExpCfg._field_defaults["morrison_mg2_cam_inputs"])
    for _nm, _v in (("morrison_sed_cfl_substeps", _sed_sub),
                    ("morrison_sed_cfl_substeps_strict", _sed_strict),
                    ("morrison_do_graupel", _graupel),
                    ("morrison_warm_rain_incloud", _incloud),
                    ("morrison_prognostic_droplet_number", _prog_nc),
                    ("morrison_specified_nc_droplet_sedimentation", _sed_spec),
                    ("morrison_mg2_snow_accretes_ice", _acc_ice),
                    ("morrison_mg2_snow_accretes_rain", _acc_rain),
                    ("morrison_mg2_cam_inputs", _mg2_cam)):
        if not isinstance(_v, bool):
            raise TypeError(f"{_nm} must be a bool, got {_v!r}")
    if not isinstance(_sed_max, int) or isinstance(_sed_max, bool) or _sed_max < 1:
        raise ValueError(
            f"morrison_sed_cfl_substeps_max must be an int >= 1, got {_sed_max!r}")
    # Forward only when the flat value deviates from the ExperimentConfig
    # default (locked equal to the MorrisonConfig leaf by test), so an
    # untouched config stays byte-identical on Morrison and silent elsewhere.
    _sed_sub = (None if _sed_sub is _ExpCfg._field_defaults["morrison_sed_cfl_substeps"]
                else _sed_sub)
    _sed_strict = (None if _sed_strict
                   is _ExpCfg._field_defaults["morrison_sed_cfl_substeps_strict"]
                   else _sed_strict)
    _sed_max = (None if _sed_max
                == _ExpCfg._field_defaults["morrison_sed_cfl_substeps_max"]
                else _sed_max)
    _graupel = (None if _graupel
                is _ExpCfg._field_defaults["morrison_do_graupel"] else _graupel)
    _incloud = (None if _incloud
                is _ExpCfg._field_defaults["morrison_warm_rain_incloud"]
                else _incloud)
    _prog_nc = (None if _prog_nc
                is _ExpCfg._field_defaults["morrison_prognostic_droplet_number"]
                else _prog_nc)
    _sed_spec = (None if _sed_spec is _ExpCfg._field_defaults[
        "morrison_specified_nc_droplet_sedimentation"] else _sed_spec)
    _acc_ice = (None if _acc_ice is _ExpCfg._field_defaults[
        "morrison_mg2_snow_accretes_ice"] else _acc_ice)
    _acc_rain = (None if _acc_rain is _ExpCfg._field_defaults[
        "morrison_mg2_snow_accretes_rain"] else _acc_rain)
    _mg2_cam = (None if _mg2_cam is _ExpCfg._field_defaults[
        "morrison_mg2_cam_inputs"] else _mg2_cam)
    _standin = getattr(config, "morrison_cirrus_mixed_phase_standin",
                       _ExpCfg._field_defaults["morrison_cirrus_mixed_phase_standin"])
    _standin = (None if _standin == _ExpCfg._field_defaults[
        "morrison_cirrus_mixed_phase_standin"] else _standin)
    _ni_cap = getattr(config, "morrison_cirrus_number_cap",
                      _ExpCfg._field_defaults["morrison_cirrus_number_cap"])
    _ni_cap = (None if _ni_cap == _ExpCfg._field_defaults[
        "morrison_cirrus_number_cap"] else _ni_cap)
    _cirrus = getattr(config, "morrison_cirrus_nucleation",
                      _ExpCfg._field_defaults["morrison_cirrus_nucleation"])
    _cirrus = (None if _cirrus == _ExpCfg._field_defaults["morrison_cirrus_nucleation"]
               else _cirrus)
    _relvar = getattr(config, "morrison_relvar_scheme",
                      _ExpCfg._field_defaults["morrison_relvar_scheme"])
    _relvar = (None if _relvar == _ExpCfg._field_defaults["morrison_relvar_scheme"]
               else _relvar)
    if (not _touched and _flavor is None and _sed_sub is None
            and _sed_strict is None and _sed_max is None and _graupel is None
            and _wrs is None and _incloud is None and _prog_nc is None
            and _sed_spec is None and _cirrus is None and _relvar is None
            and _acc_ice is None and _acc_rain is None and _standin is None
            and _ni_cap is None and _mg2_cam is None):
        return micro_config
    from legoesm.atmosphere.physics.microphysics.config import (
        apply_microphysics_experiment_flags,
    )
    return apply_microphysics_experiment_flags(
        micro_config, scheme, morrison_scalars=_touched,
        morrison_flavor=_flavor, morrison_sed_cfl_substeps=_sed_sub,
        morrison_sed_cfl_substeps_max=_sed_max,
        morrison_sed_cfl_substeps_strict=_sed_strict,
        morrison_do_graupel=_graupel, morrison_warm_rain_scheme=_wrs,
        morrison_warm_rain_incloud=_incloud,
        morrison_prognostic_droplet_number=_prog_nc,
        morrison_specified_nc_droplet_sedimentation=_sed_spec,
        morrison_cirrus_nucleation=_cirrus,
        morrison_relvar_scheme=_relvar,
        morrison_mg2_snow_accretes_rain=_acc_rain,
        morrison_cirrus_mixed_phase_standin=_standin,
        morrison_cirrus_number_cap=_ni_cap,
        morrison_mg2_snow_accretes_ice=_acc_ice,
        morrison_mg2_cam_inputs=_mg2_cam)


def resolve_lwf_bound_width(config):
    """Read the host subset width from the resolved run microphysics leaf."""
    if not config.icon_2mom_lprogmelt:
        return None
    _, leaf = _resolve_microphysics(config)
    return leaf.icon_2mom_lwf_bound_width_rel


def _resolve_microphysics(config):
    """Resolve microphysics kernel and config from ExperimentConfig.

    Returns (kernel_fn, kernel_config) or (None, None) if disabled.

    ``p3`` matches the standard kernel contract directly — its prognostic
    ice properties reuse the 9-slot hydrometeor layout (``q_s`` → rime
    mass ``q_rim``, ``q_g`` → rime volume ``B_rim``; the driver's full
    moisture registry already allocates those tracers for p3).

    ``ml_emulator`` takes the Equinox network as an extra argument, so —
    mirroring the bridge factory — the emulator is built once here from
    the scheme config (random-init from ``config.seed``; training code
    swaps trained weights in) and bound into a standard-contract wrapper.
    """
    if config.microphysics == "none":
        return None, None

    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.driver.kernel_registry import (
        MICROPHYSICS_REGISTRY, resolve_kernel,
    )

    scheme = config.microphysics
    from legoesm.atmosphere.physics.microphysics.config import (
        MICROPHYSICS_PRECISION_MODULE,
    )
    from legoesm.core.precision import with_precision_override
    micro_fn = with_precision_override(MICROPHYSICS_PRECISION_MODULE)(
        resolve_kernel(MICROPHYSICS_REGISTRY, scheme))
    mc = MicrophysicsConfig(scheme=scheme)
    micro_config = getattr(mc, scheme)
    required_microphysics_tracer_slots(scheme, micro_config)

    # Aerosol-CCN coupling (Andreae 2009 AOD->CCN): only meaningful for
    # schemes whose warm rain consumes a droplet number through
    # ``effective_Nc`` with a specified-Nc mode (currently Morrison).
    # Fail loudly on a scheme that would silently ignore the flag.
    if getattr(config, "nc_from_aerosol", False):
        if "nc_from_aerosol" not in getattr(micro_config, "_fields", ()):
            raise ValueError(
                f"nc_from_aerosol=True is not supported by the "
                f"{scheme!r} microphysics scheme (no specified-Nc "
                "aerosol mode); use --microphysics morrison or drop "
                "--aerosol-ccn."
            )
        micro_config = micro_config._replace(nc_from_aerosol=True)

    # Sub-grid in-cloud warm-rain closure (#613): evaluate the non-linear
    # KK2000 warm-rain rates on in-cloud condensate (q_c / cloud fraction).
    # Fail loudly on a scheme that has no such field rather than silently
    # ignoring the flag.
    if getattr(config, "subgrid_autoconversion", False):
        if "subgrid_autoconversion" not in getattr(micro_config, "_fields", ()):
            raise ValueError(
                f"subgrid_autoconversion=True is not supported by the "
                f"{scheme!r} microphysics scheme (no sub-grid warm-rain "
                "closure); use --microphysics morrison or drop "
                "--subgrid-autoconv."
            )
        micro_config = micro_config._replace(subgrid_autoconversion=True)

    # Hard (iterated) saturation-adjustment guard (opt-in): drain local super-
    # saturation pools the smooth sigmoid path cannot, landing q_v on the liquid
    # saturation curve (conserving c_pd*T + L_v*q_v).  Fail loudly on a scheme
    # without the field (e.g. sundqvist) rather than silently ignoring it.
    if getattr(config, "hard_saturation_adjustment", False):
        if "hard_saturation_adjustment" not in getattr(
                micro_config, "_fields", ()):
            raise ValueError(
                f"hard_saturation_adjustment=True is not supported by the "
                f"{scheme!r} microphysics scheme (no warm-rain saturation "
                "adjustment); use a warm-rain scheme (kessler, seifert_beheng, "
                "morrison, thompson, p3) or drop --hard-saturation-adjustment."
            )
        micro_config = micro_config._replace(hard_saturation_adjustment=True)

    # Optional trigger/heating-cap overrides (flat ExperimentConfig scalars /
    # --params via _ATM_SCALAR_PARAM_MAP).  Threaded through the SHARED helper
    # so the fail-loud "scheme lacks the field" contract is written once
    # (mirrors the model_driver MPAS call site); validate_strict has already
    # refused an override without the boolean gate.
    # ``homogeneous_ice_nucleation`` shares this call but is INDEPENDENT of the
    # hard-sat overrides: both of those default to None, so gating the call on
    # them alone made the cirrus-nucleation flag SILENTLY INERT on this lane
    # unless the user happened to also pass --hard-sat-adjust-threshold /
    # --hard-sat-max-heating-k (measured: morrison.homogeneous_ice_nucleation
    # stayed False for ExperimentConfig(homogeneous_ice_nucleation=True)).
    # Include it in the guard so the flag reaches the scheme on its own.
    _hs_thr = getattr(config, "hard_sat_adjust_threshold", None)
    _hs_cap = getattr(config, "hard_sat_max_heating_K", None)
    _hom_nuc = bool(getattr(config, "homogeneous_ice_nucleation", False))
    # Second half of the CLUBB liquid partition; see the MPAS call site.
    _liq_closure = bool(config._liquid_partition_resolved())
    # Called UNCONDITIONALLY.  The clearing assignment inside the helper is
    # what stops a microphysics override that already carries
    # liquid_from_closure=True from reaching a built model with no liquid
    # source; gating the call on the other flags being set left exactly that
    # leak standing (GLM).  All-None / all-False is a no-op on every other
    # knob, so this is free.
    from legoesm.atmosphere.physics.microphysics.config import (
        apply_microphysics_experiment_flags,
    )
    micro_config = apply_microphysics_experiment_flags(
        micro_config, scheme,
        kessler_variant=getattr(config, "kessler_variant", "escomp"),
        seifert_beheng_variant=getattr(config, "seifert_beheng_variant", "gsam_m2005"),
        icon_2mom_lprogmelt=config.icon_2mom_lprogmelt,
        icon_2mom_luse_mu_Dm_rain=config.icon_2mom_luse_mu_Dm_rain,
        icon_2mom_lwf_bound_width_rel=config.icon_2mom_lwf_bound_width_rel,
        thompson_aerosol=config.thompson_aerosol, thompson=config.thompson,
        hard_sat_adjust_threshold=_hs_thr,
        hard_sat_max_heating_K=_hs_cap,
        homogeneous_ice_nucleation=_hom_nuc,
        liquid_from_closure=_liq_closure,
    )

    # Morrison ice-process tunables (flat ``morrison_*`` ExperimentConfig
    # scalars, declared with "MorrisonConfig.<field>" comments but NEVER
    # wired — the flag-reachability audit's cause-1/2 gap).  Threaded through
    # the SAME shared helper as the flags above so the hard
    # scheme=="morrison" gate lives in ONE place (Thompson/P3 share leaf
    # NAMES with different defaults — a presence-keyed overlay here silently
    # retuned them; codex 2026-07-26 Critical).  Only user-touched values are
    # forwarded, so a non-Morrison scheme with untouched defaults stays
    # silent and a Morrison config at defaults is byte-identical.
    micro_config = thread_morrison_scalars(config, scheme, micro_config)
    if scheme == "morrison" and not config.column_loop_lane:
        # This pipeline has no CLUBB relvar hand-off; the column-loop lane
        # runs make_physics instead, whose factory applies the same guard.
        from legoesm.atmosphere.physics.microphysics.integration import (
            require_relvar_for_kk2000_cam6,
            require_relvar_scheme_lane,
        )
        require_relvar_for_kk2000_cam6(
            MicrophysicsConfig(scheme="morrison", morrison=micro_config), False)
        # no CLUBB cloud fraction either: a non-default relvar_scheme is refused
        require_relvar_scheme_lane(
            MicrophysicsConfig(scheme="morrison", morrison=micro_config), "pipeline")

    if scheme == "ml_emulator":
        from legoesm.atmosphere.physics.microphysics.ml_emulator import (
            MicrophysicsEmulator,
        )
        _model = MicrophysicsEmulator(
            micro_config.n_input, micro_config.n_hidden,
            micro_config.n_layers, micro_config.n_output,
            key=jax.random.PRNGKey(micro_config.seed),
        )
        _ml_kernel = micro_fn

        def micro_fn(*, T, q_v, hydrometeors, p_full, p_half, rho, dz, dt,
                     config):
            return _ml_kernel(
                T, q_v, hydrometeors, p_full, p_half, rho, dz, dt,
                config, _model,
            )

    return micro_fn, micro_config


# ---------------------------------------------------------------------------
# Turbulence resolver
# ---------------------------------------------------------------------------

def apply_surface_flux_config(tc, config):
    """Propagate the experiment-level surface bulk-flux settings into the
    active scheme's ``SurfaceLayerConfig``.

    Single source of truth for EVERY dycore backend (#870): the FV pipeline,
    the MPAS standalone physics, and the spectral path all consume the
    ``TurbulenceConfig`` this returns, so ``surface_bulk_scheme=coare3`` /
    ``surface_gustiness_zi`` / ``surface_thermo_convention`` /
    ``surface_stability_scheme`` reach the surface fluxes identically on all
    grids.  (Previously this injection lived only in the FV
    ``_resolve_turbulence`` — the MPAS AMIP lane silently ran the default
    constant-coefficient surface layer.)

    Default experiment settings => ``tc`` returned UNCHANGED (same object,
    byte-identical; the override identity contract in
    ``test_turbulence_config_for_default_vs_override`` relies on this).
    """
    sbs = getattr(config, "surface_bulk_scheme", "constant")
    gzi = getattr(config, "surface_gustiness_zi", None)
    stc = getattr(config, "surface_thermo_convention", "legoesm")
    sss = getattr(config, "surface_stability_scheme", "dyer1974")
    sus = getattr(config, "surface_unstable_scheme", "native")
    zml = getattr(config, "surface_z_ref_model_level", None)
    sitl = getattr(config, "sea_ice_tile_law", None)
    # RULE 5 surface-flux widths (Large-Yeager #2241, zeta cap, GFS join): only
    # values that differ from the shared default are injected, so a default run
    # keeps the fast path.
    wd = SURFACE_FLUX_WIDTH_DEFAULTS
    lyw = {
        "large_yeager_neutral_width": getattr(
            config, "surface_large_yeager_neutral_width", wd["large_yeager_neutral_width"]),
        "large_yeager_dthv_width": getattr(
            config, "surface_large_yeager_dthv_width", wd["large_yeager_dthv_width"]),
        "large_yeager_cd_cutoff_width": getattr(
            config, "surface_large_yeager_cd_cutoff_width", wd["large_yeager_cd_cutoff_width"]),
        "most_zeta_cap_width": getattr(
            config, "surface_most_zeta_cap_width", wd["most_zeta_cap_width"]),
        "gfs_unstable_join_width": getattr(
            config, "surface_gfs_unstable_join_width", wd["gfs_unstable_join_width"]),
    }
    lyw = {k: v for k, v in lyw.items() if v != SURFACE_FLUX_WIDTH_DEFAULTS[k]}

    _qsal_req = getattr(config, "surface_ocean_q_sfc_saline", None)
    # None = "on wherever the lane can honour it".  CAPABILITY, not grid: the
    # sea-water surface humidity needs a path that separates the ocean from
    # the land, which is the MPAS bridge's ocean fraction OR the mosaic
    # (tiled) surface, whose ocean tile carries its own SST and fraction.
    # Keying this off the grid alone was wrong and left the tiled lane
    # evaporating fresh water while the code to fix it sat unreachable two
    # files away (GLM).
    # the FV3 duo column lane runs the MPAS loop (its bridge carries the
    # ocean fraction), so it resolves this the way the MPAS deck does
    _can_saline = (_is_mpas_grid(config)
                   or bool(getattr(config, "column_loop_lane", False))
                   or bool(getattr(config, "surface_tiled", False)))
    qsal = _can_saline if _qsal_req is None else bool(_qsal_req)
    if _qsal_req and not _can_saline:
        # The sea-water surface humidity needs an ocean FRACTION to apply to,
        # and only the MPAS bridge carries one into the turbulence call.  The
        # height switch no longer belongs in this guard: every turbulence
        # kernel now routes through surface_fluxes_at_lowest_level and honours
        # it with the level height it already has.
        raise ValueError(
            "surface_ocean_q_sfc_saline needs a surface path that separates "
            "ocean from land (the MPAS bridge's ocean fraction, or the tiled "
            "mosaic surface); this run has neither. Grid is "
            f"{getattr(getattr(config, 'grid', None), 'grid_type', '?')!r}")
    _dew = bool(getattr(config, "cam_dew_limiter", False))
    _dew_w = float(getattr(config, "cam_dew_limiter_rel_width", 0.01))
    _held_air = bool(getattr(config, "surface_coupler_air", False))
    if (sbs == "constant" and gzi is None and stc == "legoesm"
            and sss == "dyer1974" and sus == "native" and zml is None
            and _qsal_req is None
            and not qsal and not lyw and sitl is None and not _dew and not _held_air):
        # The two surface switches gate this fast path on whether they have
        # anything to SAY, not on whether they are true:
        #   zml is None  -> the experiment stated nothing, so leaving the
        #                   scheme's own value alone is the correct outcome
        #                   and returning early does exactly that.
        #   _qsal_req is None and not qsal -> nothing stated and nothing to
        #                   turn on.  Testing only `not qsal` let an EXPLICIT
        #                   False return early and leave a scheme-level True
        #                   standing -- the fourth time a value was dropped
        #                   here, so the condition now asks whether the run
        #                   SAID anything, never what the answer was.
        # Testing `not zml` instead dropped an experiment's explicit False
        # (codex); testing neither dropped the RESOLVED default-on, so the
        # sea-water humidity died on any run that left the bulk scheme,
        # gustiness, thermodynamics and stability at their defaults -- i.e.
        # the minimal configuration of the very lane it was written for, with
        # the correction silently contingent on an unrelated knob (GLM).
        return tc
    # `TurbulenceConfig.clubb` defaults to None and dispatch substitutes a fresh
    # CLUBBConfig(), so bailing on the None sub-config here SILENTLY DROPPED the
    # injection for turbulence="clubb": the run used CLUBB's own default
    # constant surface layer while the user asked for e.g. coare3 (codex).
    # Materialize exactly what dispatch will, through the shared helper.  Note
    # this is reached only PAST the all-defaults early return above, so a
    # default config still returns `tc` unchanged (same object) and the identity
    # contract in test_turbulence_config_for_default_vs_override holds.
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )
    tc = materialize_sub_config(tc)
    sub = getattr(tc, tc.scheme, None)  # e.g. tc.louis; "none" => None, safe
    if sub is None or getattr(sub, "surface", None) is None:
        if _dew:
            raise ValueError(
                f"cam_dew_limiter needs a turbulence scheme with a surface "
                f"layer; {tc.scheme!r} has none, so the limiter would not run.")
        return tc
    surf = sub.surface
    if sbs != "constant":
        surf = surf._replace(bulk_scheme=sbs)
    if gzi is not None:
        # COARE convective-gustiness BL depth (only effective with a MOST
        # bulk_scheme); the diagnosed fix for the calm-warm-ocean low hfls.
        surf = surf._replace(gustiness_w_zi=gzi)
    # Propagate the RESOLVED value, not only a True -- returning early on
    # False left the scheme's own default in force, so a run asking for the
    # legacy behaviour did not get it (codex).  But None means "not stated",
    # and must leave a directly-configured scheme value alone: replacing
    # unconditionally fixed the dropped opt-out by introducing a dropped
    # opt-in (GLM).
    if zml is not None:
        surf = surf._replace(z_ref_model_level=bool(zml))
    if _qsal_req is not None or _can_saline:
        surf = surf._replace(ocean_q_sfc_saline=qsal)
    if stc != "legoesm":
        # AeroBulk thermodynamic-constants parity (#762; only effective
        # with a MOST bulk_scheme).
        surf = surf._replace(thermo_convention=stc)
    if sss != "dyer1974":
        # Stable-regime MOST functions: keep the atmosphere surface layer
        # on the SAME stable functions as the coupler ocean tile (both
        # driven by the one --surface-stability-scheme flag) so the
        # interface cannot split Dyer-vs-SHEBA across its two sides.
        surf = surf._replace(stability_scheme=sss)
    if sus != "native":
        # Unstable-regime MOST form, same single flag for both interface sides.
        surf = surf._replace(unstable_scheme=sus)
    if lyw:
        surf = surf._replace(**lyw)
    if _dew:
        surf = surf._replace(cam_dew_limiter=True, cam_dew_limiter_rel_width=_dew_w)
    if _held_air:
        surf = surf._replace(coupler_air=True)
    if sitl is not None:
        # MPAS split's ice-tile law (#1320 stage 2).  None = the experiment
        # said nothing, so a turbulence override's own value stands; any
        # stated value (incl. an explicit "ocean") wins.
        surf = surf._replace(sea_ice_tile_law=sitl)
    return tc._replace(**{tc.scheme: sub._replace(surface=surf)})


def turbulence_config_for(config):
    """The ``TurbulenceConfig`` to build the turbulence kernel from.

    The explicit ``config.turbulence_override`` if set (it must share
    ``config.turbulence``'s scheme — enforced by
    ``ExperimentConfig.validate_strict``), else the default
    ``TurbulenceConfig(scheme=config.turbulence)``.  Single source of truth so
    every dycore backend (FV ``_resolve_turbulence``, MPAS, spectral) honours an
    injected override consistently (e.g. a corrected per-column
    ``clubb_lite.C_K`` from the LES-informed correction loop).

    The experiment-level surface bulk-flux settings are applied here too
    (``apply_surface_flux_config``) so every backend gets the same surface
    layer (#870).
    """
    from legoesm.driver.config import refuse_bool_floats
    refuse_bool_floats(config)  # float() reads YAML true/false as 1/0 (#2708)
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig

    override = getattr(config, "turbulence_override", None)
    if override is None:
        tc = TurbulenceConfig(scheme=getattr(config, "turbulence", "none"))
        # Thread the experiment-level marine-Sc cloud-top entrainment flag into
        # the ACTIVE scheme's nested config HERE — the single source of truth all
        # dycores consume (FV via _resolve_turbulence, MPAS + spectral directly),
        # so the knob is not silently inert on MPAS/spectral (the l_mix lesson).
        # Only for a scheme that carries the field (louis).  Default off (flag
        # False) => byte-identical (no _replace).  An explicit turbulence_override
        # (below) is authoritative and is never touched here.
        eff = getattr(config, "louis_cloudtop_entrainment_efficiency", 0.0)
        if eff > 0.0:
            scheme = tc.scheme
            nested = getattr(tc, scheme, None)
            if (nested is not None
                    and "cloudtop_entrainment_efficiency" in getattr(nested, "_fields", ())):
                tc = tc._replace(**{scheme: nested._replace(
                    cloudtop_entrainment_efficiency=eff)})
        # Louis stability-function scalars (the calibration campaign's
        # inert-params finding, 2026-08-01): ExperimentConfig documents
        # louis_l_mix_max / louis_Ri_crit / louis_{b,c,d}_louis as targeting
        # LouisConfig, and the ML tuning path (aimip_params) injects them —
        # but THIS function, the single source every dycore's production
        # kernel consumes, silently dropped them: setting --louis-l-mix-max
        # changed nothing while reporting success.  Thread any NON-DEFAULT
        # value into the active louis sub-config; an all-defaults config
        # takes no _replace, preserving the byte-identity contract above.
        # Prognostic CLUBB: thread the experiment-level switch into the ACTIVE
        # scheme's nested config here, for the same reason the marine-Sc flag
        # above is threaded here -- this function is the single source every
        # dycore's kernel consumes, so a knob set anywhere else is inert on the
        # backends that do not read it.  Only meaningful for clubb; a run that
        # asks for it under a different closure is refused rather than silently
        # ignored, because "the flag did nothing" is the failure mode this
        # placement exists to prevent.
        if getattr(config, "clubb_prognostic", False):
            if tc.scheme != "clubb":
                raise ValueError(
                    f"clubb_prognostic=True requires turbulence='clubb', got "
                    f"{tc.scheme!r}. Prognostic higher-order moments are a "
                    f"CLUBB feature; no other closure carries them.")
            # ``TurbulenceConfig.clubb`` defaults to None and dispatch
            # substitutes a fresh CLUBBConfig(), so _replace on the None here
            # would crash -- and skipping it would drop the request silently,
            # which is the same defect the surface-layer injection below was
            # fixed for.  Materialize exactly what dispatch will, via the
            # shared helper.
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(prognostic=True))
        # CAM6's liquid saturation curve in CLUBB (cam_saturation_curves):
        # same threading and refusal.  None => CLUBBConfig's own formula.
        _sc = getattr(config, "cam_saturation_curves", None)
        if _sc is not None:
            from legoesm.driver.config import CAM_SATURATION_CURVES
            if _sc not in CAM_SATURATION_CURVES:
                raise ValueError(
                    "cam_saturation_curves must be one of "
                    f"{tuple(CAM_SATURATION_CURVES)}; got {_sc!r}")
            if tc.scheme != "clubb":
                raise ValueError(
                    "cam_saturation_curves selects CLUBB's liquid saturation "
                    f"curve; got turbulence={tc.scheme!r}.")
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(
                saturation_formula=CAM_SATURATION_CURVES[_sc]))
        # RULE 5 width of the parcel exit in CLUBB's mixing length: same threading.
        _w = getattr(config, "clubb_lscale_exit_rel_width", None)
        if _w is not None:
            if tc.scheme != "clubb":
                raise ValueError("clubb_lscale_exit_rel_width is read only by CLUBB; got "
                                 f"turbulence={tc.scheme!r}.")
            from legoesm.atmosphere.physics.turbulence.clubb import validate_exit_rel_width
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            validate_exit_rel_width("clubb_lscale_exit_rel_width", _w)
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(lscale_exit_rel_width=float(_w)))
        # Host-interface choices of prognostic CLUBB (CLUBB_HOST_CHOICES):
        # same threading and refusal.  None => CLUBBConfig's own value.
        from legoesm.driver.config import CLUBB_HOST_CHOICES, CLUBB_LIQUID_CHOICES
        _hc_given = [f for f in CLUBB_HOST_CHOICES
                     if getattr(config, f, None) is not None]
        _hc = {CLUBB_HOST_CHOICES[f][0]: getattr(config, f) for f in _hc_given}
        _w = getattr(config, "clubb_rcm_supersat_rel_width", None)
        if _w is not None and _hc.get("rcm_supersat") != "cam21":
            raise ValueError("clubb_rcm_supersat_rel_width needs clubb_rcm_supersat='cam21'; "
                             f"got {_hc.get('rcm_supersat')!r}.")
        if _hc:
            for f in _hc_given:
                leaf, legal = CLUBB_HOST_CHOICES[f]
                if _hc[leaf] not in legal:
                    raise ValueError(f"{f} must be one of {legal}; got {_hc[leaf]!r}")
            if tc.scheme != "clubb" or not getattr(config, "clubb_prognostic", False):
                raise ValueError(
                    f"{_hc_given} are read only by prognostic CLUBB; got "
                    f"turbulence={tc.scheme!r}.")
            _liquid = [f for f in _hc_given if f in CLUBB_LIQUID_CHOICES]
            if _liquid and not getattr(config, "clubb_liquid_partition", False):
                raise ValueError(
                    f"{_liquid} are read only by prognostic CLUBB with the "
                    "liquid partition; got clubb_liquid_partition=False.")
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            if _w is not None:
                from legoesm.core.smooth import validate_smoothing_width
                validate_smoothing_width("clubb_rcm_supersat_rel_width", _w)
                _hc["rcm_supersat_rel_width"] = float(_w)
            tc = tc._replace(clubb=tc.clubb._replace(**_hc))
        # CLUBB's two-sided cloud-liquid exchange with the host (CAM
        # clubb_intr.F90).  Same threading and the same refusal as the flag
        # above, plus a prognostic requirement: the liquid the closure writes
        # back is the POST-ADVANCE PDF's rcm, which only the prognostic path
        # produces from advanced moments.
        if getattr(config, "clubb_liquid_partition", False):
            if tc.scheme != "clubb":
                raise ValueError(
                    f"clubb_liquid_partition=True requires turbulence='clubb', "
                    f"got {tc.scheme!r}. The exchanged liquid is the CLUBB PDF's "
                    f"own rcm; no other closure diagnoses one.")
            if not getattr(config, "clubb_prognostic", False):
                raise ValueError(
                    "clubb_liquid_partition=True requires clubb_prognostic=True: "
                    "the liquid handed back is the post-advance PDF closure's "
                    "rcm, which the diagnostic path does not produce.")
            tc = tc._replace(liquid_partition=True)
        # CLUBB's mean vertical velocity from the host omega (CAM
        # clubb_intr.F90:1677-1679).  Same threading and refusals.
        if getattr(config, "clubb_host_omega", False):
            if tc.scheme != "clubb":
                raise ValueError(
                    f"clubb_host_omega=True requires turbulence='clubb', got "
                    f"{tc.scheme!r}. The host omega is CLUBB's wm input.")
            if not getattr(config, "clubb_prognostic", False):
                raise ValueError(
                    "clubb_host_omega=True requires clubb_prognostic=True: only "
                    "the prognostic closure takes the host omega.")
            tc = tc._replace(host_omega=True)
        # CAM7 CLUBB-MF on the prognostic closure.  Same threading and refusals.
        if getattr(config, "clubb_mf", False):
            if tc.scheme != "clubb":
                raise ValueError(
                    f"clubb_mf=True requires turbulence='clubb', got {tc.scheme!r}.")
            if not getattr(config, "clubb_prognostic", False):
                raise ValueError(
                    "clubb_mf=True requires clubb_prognostic=True: the plume "
                    "flux is the prognostic closure's thl/rt forcing.")
            tc = tc._replace(clubb_mf=True)
        _alph = getattr(config, "clubb_mf_alphturb", None)
        if _alph is not None:
            if not getattr(config, "clubb_mf", False):
                raise ValueError("clubb_mf_alphturb requires clubb_mf=True.")
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(mf_alphturb=float(_alph)))
        # CLUBB's upper domain limit (CAM ``trop_cloud_top_press``), same
        # threading and the same refusal as the prognostic flag.  None (default)
        # => the scheme's own default stands (CLUBBConfig, CAM6 100 Pa).
        _ctp = getattr(config, "clubb_trop_cloud_top_press", None)
        if _ctp is not None:
            if tc.scheme != "clubb":
                raise ValueError(
                    f"clubb_trop_cloud_top_press requires turbulence='clubb', "
                    f"got {tc.scheme!r}.")
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(
                trop_cloud_top_press=float(_ctp)))
        # Cloud-base mixing probe: same threading and refusal.  None (default)
        # => byte-identical: the scheme's own 1.0 stands.  The --params class
        # router cannot reach CLUBBConfig on the MPAS/spectral lanes (they
        # rebuild configs from the flat ExperimentConfig), hence a driver field.
        _qfs = getattr(config, "clubb_q_flux_scale", None)
        if _qfs is not None:
            if tc.scheme != "clubb":
                raise ValueError(
                    f"clubb_q_flux_scale requires turbulence='clubb', got "
                    f"{tc.scheme!r}.")
            if getattr(config, "clubb_prognostic", False):
                raise ValueError(
                    "clubb_q_flux_scale is a diagnostic-CLUBB mechanism probe; "
                    "clubb_prognostic=True does not read it.")
            _band = getattr(config, "clubb_q_flux_scale_sigma_band", None)
            if _band is None or len(_band) != 2:
                raise ValueError(
                    "clubb_q_flux_scale requires clubb_q_flux_scale_sigma_band "
                    f"(lo, hi), got {_band!r}.")
            _lo, _hi = (float(_band[0]), float(_band[1]))
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(
                q_flux_scale=float(_qfs), q_flux_scale_sigma_lo=float(_lo),
                q_flux_scale_sigma_hi=float(_hi)))
        # CAM6-namelist CLUBB tunables (CLUBB_SCALAR_FIELDS): same threading
        # and refusal.  None (default) => the scheme's own CLUBBParams value.
        from legoesm.driver.config import (
            CLUBB_PROGNOSTIC_ONLY,
            CLUBB_SCALAR_FIELDS,
        )
        _cp_given = [f for f in CLUBB_SCALAR_FIELDS
                     if getattr(config, f, None) is not None]
        _cp_bools = [f for f in _cp_given
                     if isinstance(getattr(config, f), bool)]
        if _cp_bools:  # float() would read YAML true/false as 1.0/0.0 (#2708)
            raise ValueError(f"{_cp_bools} must be numbers, not booleans.")
        _cp = {CLUBB_SCALAR_FIELDS[f]: float(getattr(config, f))
               for f in _cp_given}
        if _cp:
            if tc.scheme != "clubb":
                raise ValueError(
                    f"{_cp_given} are CLUBB parameters; got "
                    f"turbulence={tc.scheme!r}.")
            _diag_inert = sorted(set(_cp_given) & CLUBB_PROGNOSTIC_ONLY)
            if _diag_inert and not getattr(config, "clubb_prognostic", False):
                raise ValueError(
                    f"{_diag_inert} are read only by prognostic CLUBB; "
                    "set clubb_prognostic=True.")
            from legoesm.atmosphere.physics.turbulence.integration import (
                materialize_sub_config,
            )
            tc = materialize_sub_config(tc)
            tc = tc._replace(clubb=tc.clubb._replace(
                params=tc.clubb.params._replace(**_cp)))
        if getattr(config, "icon_tmx_exact", False):
            from legoesm.atmosphere.physics.turbulence.icon_tmx import (
                ICON_TMX_HARD_LIMIT, IconTmxConfig, IconTmxLaneConfig,
            )
            if tc.scheme != "icon_tmx":
                raise ValueError(f"icon_tmx_exact requires turbulence='icon_tmx', got {tc.scheme!r}.")
            tc = tc._replace(icon_tmx=IconTmxLaneConfig(
                kernel=IconTmxConfig(icon_exact=True, **ICON_TMX_HARD_LIMIT)))
        if tc.scheme == "louis" and tc.louis is not None:
            _louis_updates = {}
            for exp_name, leaf_name in (
                    ("louis_l_mix_max", "l_mix_max"),
                    ("louis_Ri_crit", "Ri_crit"),
                    ("louis_b_louis", "b_louis"),
                    ("louis_c_louis", "c_louis"),
                    ("louis_d_louis", "d_louis")):
                val = getattr(config, exp_name, None)
                if val is not None and float(val) != float(
                        getattr(tc.louis, leaf_name)):
                    _louis_updates[leaf_name] = float(val)
            if _louis_updates:
                tc = tc._replace(louis=tc.louis._replace(**_louis_updates))
        # Same single-source-of-truth threading for the free-atmosphere
        # diffusivity-floor override (schemes carrying ``kvf_min``:
        # holtslag_boville).  None (default) => byte-identical (no _replace).
        kvf = getattr(config, "hb_kvf_min", None)
        if kvf is not None:
            scheme = tc.scheme
            nested = getattr(tc, scheme, None)
            if (nested is not None
                    and "kvf_min" in getattr(nested, "_fields", ())):
                tc = tc._replace(**{scheme: nested._replace(kvf_min=kvf)})
        return apply_surface_flux_config(tc, config)
    # Under MPI a GLOBAL per-column override must be sliced to the rank's columns
    # (else broadcast_column_param mismatches the rank-local l_mix). Deferred so the
    # parallel layout machinery is only touched when an override is actually set;
    # active_column_layout() is None in serial → a strict no-op (override verbatim),
    # and resolves the layout across lat-lon / cubed-sphere / MPAS grid families.
    from legoesm.atmosphere.physics.turbulence.override_sharding import (
        active_column_layout,
        localize_turbulence_override,
    )

    layout = active_column_layout()
    tc = override if layout is None else localize_turbulence_override(
        override, layout)
    # An explicit override is authoritative and is NOT rewritten here -- but it
    # must not silently swallow the prognostic-CLUBB request either, which is
    # what "authoritative" would otherwise mean in practice: the run would ask
    # for prognostic moments, be told nothing, and quietly get the diagnostic
    # closure.  Refuse instead, and say where to set it.
    if getattr(config, "clubb_prognostic", False):
        _sub = getattr(tc, "clubb", None)
        if tc.scheme != "clubb" or _sub is None or not _sub.prognostic:
            raise ValueError(
                "clubb_prognostic=True but an explicit turbulence_override is "
                "in force and does not select prognostic CLUBB (override "
                f"scheme={tc.scheme!r}, prognostic="
                f"{getattr(_sub, 'prognostic', None)!r}). The override is "
                "authoritative, so set CLUBBConfig(prognostic=True) inside it "
                "rather than relying on the experiment-level flag.")
    if getattr(config, "clubb_liquid_partition", False):
        # Same refusal, and it matters more here: swallowing this one silently
        # would run a deck that asked for the liquid exchange with the closure
        # still throwing its liquid away, which looks exactly like the defect
        # the lever exists to remove.
        if tc.scheme != "clubb" or not tc.liquid_partition:
            raise ValueError(
                "clubb_liquid_partition=True but an explicit turbulence_override "
                "is in force and does not select it (override "
                f"scheme={tc.scheme!r}, liquid_partition="
                f"{getattr(tc, 'liquid_partition', None)!r}). The override is "
                "authoritative, so set TurbulenceConfig(liquid_partition=True) "
                "on it rather than relying on the experiment-level flag.")
    if getattr(config, "clubb_host_omega", False):
        if tc.scheme != "clubb" or not getattr(tc, "host_omega", False):
            raise ValueError(
                "clubb_host_omega=True but an explicit turbulence_override is "
                "in force and does not select it (override "
                f"scheme={tc.scheme!r}, host_omega="
                f"{getattr(tc, 'host_omega', None)!r}). The override is "
                "authoritative, so set TurbulenceConfig(host_omega=True) on it "
                "rather than relying on the experiment-level flag.")
    if getattr(config, "clubb_mf", False):
        if tc.scheme != "clubb" or not getattr(tc, "clubb_mf", False):
            raise ValueError(
                "clubb_mf=True but an explicit turbulence_override is in force "
                f"and does not select it (override scheme={tc.scheme!r}, "
                f"clubb_mf={getattr(tc, 'clubb_mf', None)!r}). Set "
                "TurbulenceConfig(clubb_mf=True) on the override.")
    if getattr(config, "cam_saturation_curves", None) is not None:
        raise ValueError(
            "cam_saturation_curves is set but an explicit turbulence_override "
            "is in force; the override is authoritative, so set "
            "CLUBBConfig(saturation_formula=...) on it instead.")
    from legoesm.driver.config import CLUBB_HOST_CHOICES
    _hc_set = sorted(f for f in (*CLUBB_HOST_CHOICES, "clubb_rcm_supersat_rel_width",
                                 "clubb_lscale_exit_rel_width")
                     if getattr(config, f, None) is not None)
    if _hc_set:
        raise ValueError(
            f"{_hc_set} are set but an explicit turbulence_override is in "
            "force; set them in the override's CLUBBConfig instead.")
    if getattr(config, "clubb_q_flux_scale", None) is not None:
        # Same reason as the prognostic refusal above, and the same rule as
        # validate_strict: the override is authoritative, so the
        # experiment-level probe is refused outright rather than reconciled
        # (an override carrying the same scale but its own band would
        # otherwise pass and scale a different set of faces).
        raise ValueError(
            "clubb_q_flux_scale is set but an explicit turbulence_override is "
            "in force; set CLUBBConfig(q_flux_scale=..., q_flux_scale_sigma_lo/hi=...) "
            "inside the override instead of the experiment-level probe.")
    from legoesm.driver.config import CLUBB_SCALAR_FIELDS
    _cp_set = sorted(f for f in CLUBB_SCALAR_FIELDS
                     if getattr(config, f, None) is not None)
    if _cp_set:
        raise ValueError(
            f"{_cp_set} are set but an explicit turbulence_override is in "
            "force; set them in the override's CLUBBParams instead.")
    return apply_surface_flux_config(tc, config)


def _is_mynn_kernel(fn):
    """Is ``fn`` the WRF MYNN-EDMF lane kernel (turbulence='mynn25')?
    Deferred import: this module keeps atmosphere imports function-scope."""
    from legoesm.atmosphere.physics.turbulence.mynn_wrf_adapter import (
        mynn_wrf_turbulence)
    return fn is mynn_wrf_turbulence


def _resolve_turbulence(config):
    """Resolve turbulence kernel and config from ExperimentConfig.

    Returns (kernel_fn, kernel_config) or (None, None) if disabled.
    """
    scheme = getattr(config, 'turbulence', 'none')
    if scheme == "none":
        return None, None
    from legoesm.atmosphere.physics.turbulence.integration import get_turbulence_fn

    tc = turbulence_config_for(config)
    # The experiment-level surface bulk-flux settings (coare3 / gustiness /
    # thermo convention / stability scheme) are already applied by
    # ``turbulence_config_for`` -> ``apply_surface_flux_config`` (#870), so
    # the sub-config returned here carries the patched SurfaceLayerConfig.
    _name, turb_fn, turb_config = get_turbulence_fn(tc)
    return turb_fn, turb_config


# ---------------------------------------------------------------------------
# Gravity wave drag resolver
# ---------------------------------------------------------------------------

def physics_gradient_config_for(config):
    """The ``PhysicsGradientConfig`` (``PhysicsConfig.gradient``) a lane builds
    its combined physics with, from ``ExperimentConfig.physics_gradient``.

    That field is the run YAML's ``physics_gradient:`` mapping kept as plain
    data (JSON-native, so a checkpoint round-trips it unchanged); here its
    lists become the NamedTuple's tuples (``kernel_backward`` pairs included).
    ``None`` is the default config, the exact derivative.  An unknown key, a
    non-mapping value, or an unknown name raises ``ValueError`` (the gradient
    module's own validation), so a typo cannot select a different derivative.
    """
    from legoesm.atmosphere.physics.gradient import (
        PhysicsGradientConfig,
        validate_physics_gradient,
    )
    raw = getattr(config, "physics_gradient", None)
    if raw is None:
        return PhysicsGradientConfig()
    if not isinstance(raw, dict):
        raise ValueError("physics_gradient must be a mapping of PhysicsGradientConfig "
                         f"fields, got {raw!r}")
    unknown = sorted(set(raw) - set(PhysicsGradientConfig._fields))
    if unknown:
        raise ValueError(f"physics_gradient: unknown key(s) {unknown}; choose from "
                         f"{list(PhysicsGradientConfig._fields)}")

    def as_tuple(v):
        if isinstance(v, (list, tuple)):
            return tuple(as_tuple(x) for x in v)
        return v

    cfg = PhysicsGradientConfig(**{k: as_tuple(v) for k, v in raw.items()})
    validate_physics_gradient(cfg)
    return cfg


def gwd_config_for(config):
    """The ``GravityWaveDragConfig`` (scheme + tuned per-scheme leaves) to
    build a gravity-wave-drag kernel from.

    Third member of the resolver family (:func:`turbulence_config_for`,
    :func:`convection_config_for`): every lane — FV pipeline, MPAS,
    spectral — previously built ``GravityWaveDragConfig(scheme=...)`` from
    the scheme STRING alone, so the tuned ExperimentConfig scalars
    (``mcfarlane_k_wave`` / ``mcfarlane_directional_spread``, and the
    Hines launch amplitude) silently never
    reached the kernel on ANY production AMIP path; only the AIMIP training
    path consumed them.  Same gap class as the 2026-07-23 convection and
    hard-sat overrides.

    ``config.gravity_wave_drag_override`` (a full config whose ``scheme``
    must equal ``config.gravity_wave_drag`` — enforced by
    ``validate_strict``) still wins verbatim: an explicitly injected config
    is never second-guessed by the scalar overlay.

    COMPOSITE schemes ("mcfarlane+hines") carry BOTH leaves, so the overlay
    is applied per-leaf independently of which names appear in the string.
    Static Python floats — trace-time constants, no retrace.
    """
    from legoesm.driver.config import CAM6_RIDGE_DECK_FIELDS, refuse_bool_floats
    refuse_bool_floats(config)  # float() reads YAML true/false as 1/0 (#2708)
    from legoesm.atmosphere.physics.gravity_wave_drag.config import (
        GravityWaveDragConfig,
    )

    scheme = getattr(config, "gravity_wave_drag", "none")
    override = getattr(config, "gravity_wave_drag_override", None)
    if override is not None:
        return override
    gc = GravityWaveDragConfig(scheme=scheme)
    if scheme == "none":
        return gc
    # McFarlane (orographic) tunables.
    mc = gc.mcfarlane._replace(
        k_wave=float(getattr(config, "mcfarlane_k_wave", gc.mcfarlane.k_wave)),
        directional_spread=float(getattr(
            config, "mcfarlane_directional_spread",
            gc.mcfarlane.directional_spread)),
        effgw_oro=float(getattr(config, "mcfarlane_effgw_oro",
                                gc.mcfarlane.effgw_oro)),
    )
    # CAM6 ridge scheme: every deck row cam6_ridge_<field>.
    rd = gc.cam6_ridge._replace(**{
        f: type(getattr(gc.cam6_ridge, f))(getattr(config, f"cam6_ridge_{f}"))
        for f in CAM6_RIDGE_DECK_FIELDS if hasattr(config, f"cam6_ridge_{f}")})
    # Hines (non-orographic) launch rms wind + launch pressure.
    hn = gc.hines._replace(
        total_rms_wind=float(getattr(config, "hines_total_rms_wind",
                                     gc.hines.total_rms_wind)),
        launch_p=float(config.hines_launch_p),
    )
    fr = gc.e3sm_cam.frontal._replace(
        taubgnd=float(getattr(config, "e3sm_cam_taubgnd",
                              gc.e3sm_cam.frontal.taubgnd)),
        c0=float(getattr(config, "e3sm_cam_c0", gc.e3sm_cam.frontal.c0)),
        launch_p=float(getattr(config, "e3sm_cam_launch_p",
                               gc.e3sm_cam.frontal.launch_p)),
        latitude_taper=bool(getattr(config, "e3sm_cam_latitude_taper",
                                    gc.e3sm_cam.frontal.latitude_taper)),
    )
    _effgw_cm = getattr(config, "e3sm_cam_effgw_cm", None)
    if _effgw_cm is not None:
        fr = fr._replace(effgw=float(_effgw_cm))
    _frontgfc = getattr(config, "e3sm_cam_frontgfc", None)
    if _frontgfc is not None:
        fr = fr._replace(frontgfc=float(_frontgfc))
    # Beres (convective) source: offline table path, its own efficiency, and
    # the oracle variant of the source kernel ("e3sm" = the E3SM defaults,
    # "cam6" = CAM6 gw_convect.F90: end-off spectrum shift, real storm speed,
    # index_of_nearest row lookup; both oracles take the source level from the
    # reference interfaces).  hdepth_min_km / cf / al stay --params.
    _variant = str(getattr(config, "e3sm_cam_beres_variant", "e3sm"))
    # "cam6" also carries CAM's deep-convection descriptor values
    # (gw_drag.F90:882 min_hdepth = 1000 m; index_of_nearest row lookup); a
    # later --params override of hdepth_min_km still wins (applied after).
    _variant_flags = {
        "e3sm": dict(spectrum_shift="circular", storm_speed_truncate=True,
                     source_level_rule="interface_below_p", hd_index_rule="nint"),
        "cam6": dict(spectrum_shift="end_off", storm_speed_truncate=False,
                     source_level_rule="interface_below_p",
                     hd_index_rule="nearest_grid", hdepth_min_km=1.0),
    }
    if _variant not in _variant_flags:
        raise ValueError(
            f"e3sm_cam_beres_variant must be one of {tuple(_variant_flags)}, "
            f"got {_variant!r}")
    br = gc.e3sm_cam.beres._replace(
        mfcc_table_path=str(getattr(config, "e3sm_cam_mfcc_table_path", "")),
        **_variant_flags[_variant],
    )
    _effgw_beres = getattr(config, "e3sm_cam_effgw_beres", None)
    if _effgw_beres is not None:
        br = br._replace(effgw=float(_effgw_beres))
    ec = gc.e3sm_cam._replace(
        source=str(getattr(config, "e3sm_cam_source", gc.e3sm_cam.source)),
        pgwv=int(getattr(config, "e3sm_cam_pgwv", gc.e3sm_cam.pgwv)),
        effgw=float(getattr(config, "e3sm_cam_effgw", gc.e3sm_cam.effgw)),
        # CAM6 intrinsic-frequency spectral heating sum_l (c_l - ubm) gwut_l
        # (gw_common.F90:690) vs the E3SM-3.0.1 ground-relative form.
        dttke_use_intrinsic=bool(getattr(config, "e3sm_cam_dttke_intrinsic",
                                         gc.e3sm_cam.dttke_use_intrinsic)),
        frontal=fr,
        beres=br,
    )
    return gc._replace(mcfarlane=mc, hines=hn, e3sm_cam=ec, cam6_ridge=rd)


def _resolve_gwd(config):
    """Resolve gravity wave drag kernel and config from ExperimentConfig.

    Returns (kernel_fn, kernel_config) or (None, None) if disabled.

    ``config.gravity_wave_drag_override`` (a full ``GravityWaveDragConfig``
    whose ``scheme`` must equal ``config.gravity_wave_drag`` — enforced by
    ``ExperimentConfig.validate_strict``) is honoured verbatim, mirroring
    ``turbulence_override``: without it the coupled path rebuilt the config
    from the scheme STRING alone, silently discarding every nested scheme
    option (``mcfarlane.use_e3sm_hdsp``, ``e3sm_cam.use_discrete_ke_heating``,
    tuned ``fcrit2``, ...) — the codex-flagged unreachable-flag defect.
    """
    scheme = getattr(config, 'gravity_wave_drag', 'none')
    if scheme == "none":
        return None, None

    from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
        get_gwd_fn,
    )

    _name, gwd_fn, gwd_config = get_gwd_fn(gwd_config_for(config))
    return gwd_fn, gwd_config


def _resolve_physics_parameterization(config, nlev: int):
    """Resolve the optional joint ML physics parameterization."""
    scheme = getattr(config, 'physics_parameterization', 'none')
    if scheme == "none":
        return None
    if scheme != "ml":
        raise ValueError(
            f"Unknown physics_parameterization={scheme!r}. Supported: 'none', 'ml'.",
        )
    if getattr(config, 'convection', 'none') != "mass_flux":
        raise ValueError(
            "physics_parameterization='ml' requires convection='mass_flux'",
        )
    if getattr(config, 'turbulence', 'none') != "louis":
        raise ValueError(
            "physics_parameterization='ml' requires turbulence='louis'",
        )
    if getattr(config, "kessler_variant", "escomp") == "icon":
        raise ValueError(
            "physics_parameterization='ml' has no ICON Kessler model.")
    microphysics_scheme = getattr(config, 'microphysics', 'none')
    if microphysics_scheme not in ("none", "kessler", "sundqvist"):
        raise ValueError(
            "physics_parameterization='ml' currently supports "
            "microphysics='none', 'kessler', or 'sundqvist'",
        )
    from legoesm.atmosphere.physics.ml_parameterization import (
        load_physics_parameterization_assets,
    )
    return load_physics_parameterization_assets(
        nlev=nlev,
        hidden_dim=getattr(config, 'physics_parameterization_hidden_dim', 128),
        n_layers=getattr(config, 'physics_parameterization_layers', 3),
        seed=getattr(config, 'physics_parameterization_seed', 0),
        checkpoint_path=getattr(config, 'physics_parameterization_checkpoint', ''),
        stats_path=getattr(config, 'physics_parameterization_stats', ''),
        microphysics_scheme=microphysics_scheme,
    )


# ---------------------------------------------------------------------------
# Top-level builder
# ---------------------------------------------------------------------------

def _validated_C_land(value):
    """Slab-land heat capacity guard for direct pipeline builders (same
    bounds as ``ExperimentConfig.validate_strict``): C_land <= 0 flips the
    sign of the semi-implicit denominator ``C_land - dt*dflux_dT`` and the
    update diverges — fail at build time, not mid-integration."""
    if not (1.0e4 <= float(value) <= 1.0e8):
        raise ValueError(
            f"C_land (slab-land heat capacity [J/m^2/K]) must be finite in "
            f"[1e4, 1e8]; got {value!r}."
        )
    return value


def cap_floor_lane_applies(config) -> bool:
    """True on the lanes whose radiation goes through the standalone backend
    (MPAS grid, spectral dycore), the only place the polar-cap cloud floor is
    applied; every other lane runs this pipeline's own radiation."""
    from legoesm.driver.config import runs_spectral_lane
    return (config.grid.grid_type == "mpas"
            or runs_spectral_lane(config.dycore.discretization))


def refuse_cap_floor_on_fv(config) -> None:
    """Refuse an enabled polar-cap cloud floor on any lane that would never
    apply it.  Called at the top of ModelDriver.run (the pipeline object is
    built on all lanes, so the refusal cannot live in build_physics_pipeline)."""
    if getattr(config, "cloud_cap_floor_on", False) and not cap_floor_lane_applies(config):
        raise ValueError(
            "cloud_cap_floor_on is applied only in the standalone radiation path "
            "(MPAS / spectral); the finite-volume PhysicsPipeline does not apply it "
            "and refuses rather than silently running without it.")


def build_physics_pipeline(grid, sigma, config, spacing_grid=None, *,
                           column_auxiliary=False, phis=None, column_area=None):
    """Build a PhysicsPipeline from an ExperimentConfig.

    All scheme selection happens here via registries; the resulting
    ``PhysicsPipeline`` contains only resolved callables and performs
    no ``if/elif`` dispatch at runtime.

    Parameters
    ----------
    grid : CubedSphereGrid, LatLonGrid, SingleColumnGrid, or similar
        Any grid satisfying ``GridProtocol``.
    sigma : SigmaCoordinate or HybridSigmaPressureCoordinate
    config : ExperimentConfig
    spacing_grid : grid, optional
        The GLOBAL grid Bechtold's ``dx_m`` is filled from when ``grid`` is
        only this process's piece (MPI band, lat-band shard, cube tile), so
        every piece runs the single-process spacing.  Defaults to ``grid``.
    column_area : float, optional
        Area in m² for ICON turbulence on a direct SingleColumnGrid.
    phis : array, optional
        Static surface geopotential on ``grid``. ICON convection builds its
        mountain mask from this global field. Partitioned drivers can
        assign the globally computed, local slice to ``pipeline.icon_mtnmask``.
        ICON requires one of these inputs before stepping.

    Returns
    -------
    PhysicsPipeline
    """
    from legoesm.driver.config import icon_koe_pairing_errors, refuse_bool_floats
    refuse_bool_floats(config)  # float() reads YAML true/false as 1/0 (#2708)
    if config.microphysics == THOMPSON_AEROSOL_SCHEME and not hasattr(grid, "edgesOnCell"):
        raise ValueError(
            f"microphysics={THOMPSON_AEROSOL_SCHEME!r} runs in the single column and on the "
            "hydrostatic MPAS lane; the compiled grid lanes start no aerosol profile")
    icon_column_spacing = None
    icon_turb = config.turbulence == "icon_turb"
    icon_column = icon_turb and isinstance(grid, SingleColumnGrid)
    if icon_column:
        if (column_area is None or isinstance(column_area, bool)
                or getattr(column_area, "dtype", None) == jnp.bool_
                or not math.isfinite(column_area) or column_area <= 0):
            raise ValueError("ICON turbulence on SingleColumnGrid requires positive finite column_area (m²)")
        icon_column_spacing = math.sqrt(column_area)
    elif column_area is not None:
        raise ValueError("column_area is only used by ICON turbulence on SingleColumnGrid")
    cloud_scheme = getattr(config, "cloud_scheme", "none")
    koe_config = None
    if cloud_scheme == "icon_koe":
        errors = icon_koe_pairing_errors(config.turbulence, config.radiation)
        if errors:
            raise ValueError("\n".join(errors))
        if getattr(config, "physics_update_steps", 1) != 1:
            raise ValueError("cloud_scheme='icon_koe' cannot hold non-radiative physics")
        if getattr(config, "cld_macmic_num_steps", 1) != 1:
            raise ValueError("cloud_scheme='icon_koe' requires cld_macmic_num_steps=1")
        if config.microphysics == "ifs_cloudsc":
            raise ValueError("cloud_scheme='icon_koe' cannot run with microphysics='ifs_cloudsc'")
        from legoesm.atmosphere.physics.clouds.icon_cloud_cover import (
            IconCloudCoverConfig, validate_icon_koe_config,
        )
        koe_config = getattr(config, "icon_koe", None)
        if koe_config is None:
            koe_config = IconCloudCoverConfig()
        validate_icon_koe_config(koe_config)
    icon_vdiff = getattr(config, "turbulence", None) == "icon_vdiff"
    if icon_vdiff and config.use_multilayer_land and config.land_surface_scheme == "clm_ml":
        raise ValueError("icon_vdiff requires native land exchange velocities; "
                         "land_surface_scheme='clm_ml' does not export them")
    # Build grid-agnostic column adapter
    adapter = make_adapter(grid)

    # Resolve radiation via registry-driven builder
    rad_scheme = config.radiation
    if rad_scheme not in _RADIATION_BUILDERS:
        raise ValueError(
            f"Unknown radiation scheme {rad_scheme!r}; expected one of "
            f"{sorted(_RADIATION_BUILDERS)}. (Previously this silently defaulted "
            "to rrtmgp, masking typos and running full RRTMGP for 'none'.)"
        )
    radiation_fn, radiation_config = _RADIATION_BUILDERS[rad_scheme](config)

    # Resolve convection via registry
    convection_fn, convection_config = _resolve_convection(config)
    if (cloud_scheme == "icon_koe" and config.convection == "bechtold"
            and convection_config.ifs_variant == "icon"):
        raise ValueError("ICON Bechtold requires a KOE plume mapping")
    # Bechtold's resolution-aware closure, filled from the grid as on the
    # column lanes (a single column has no horizontal spacing).
    grid_spacing = None
    if not isinstance(grid, SingleColumnGrid):
        metric_grid = grid if spacing_grid is None else spacing_grid
        if icon_turb and getattr(metric_grid, "grid_area", None) is None:
            raise ValueError("ICON turbulence requires host grid cell area")
        grid_spacing = mean_grid_spacing_m(metric_grid)
        convection_config = _fill_bechtold_dx(
            config.convection, convection_config, grid_spacing)

    # Resolve microphysics via registry
    micro_fn, micro_config = _resolve_microphysics(config)

    # Water-budget closure guard (root cause of the coarse-CMIP6 pr=0 +
    # corrupted-TOA-flux bug, 2026-06-15).  Convection no longer surfaces its
    # own precipitation: it detrains condensate into the cloud-water bucket
    # (``dq_c_conv_dt``) and surface precip is owned by
    # ``micro_out.precipitation`` (see ``physics_step_no_rad``).  With
    # ``microphysics='none'`` that convective condensate has NO sink, so:
    #   (a) surface precipitation is identically zero (CMOR ``pr`` = 0), and
    #   (b) ``q_c`` accumulates without bound — and if a cloud scheme is
    #       active, the unbounded ``q_c`` drives the cloud optics to
    #       optically-thick/garbage values, corrupting the radiation
    #       (TOA SW/LW fluxes diverged: rsut->470, rlut->8 W/m^2).
    # Idealized dry/moist-adjustment tests legitimately run convection with no
    # microphysics, so this is a loud WARNING (not a hard error); a realistic
    # coupled run must enable a microphysics scheme (e.g. 'kessler') to close
    # the water budget.  ADJUSTMENT schemes (sbm/dca/kuo, ``detrains_to_cloud=
    # False``) are EXEMPT — they precipitate their convective drying DIRECTLY
    # (the TOA-drift fix), so they close the budget without microphysics and
    # never trap q_c; only TRUE-detrainment schemes (which feed q_c, whose only
    # sink is microphysics) hit this trap.
    from legoesm.atmosphere.physics.convection.integration import (
        convection_scheme_traits as _cst,
    )
    if (config.convection != "none" and config.microphysics == "none"
            and _cst(config.convection).detrains_to_cloud):
        _extra = (
            " AND cloud_scheme=%r is active, so the unbounded cloud water "
            "will also corrupt the cloud-radiation optics" % config.cloud_scheme
            if getattr(config, "cloud_scheme", "none") != "none" else ""
        )
        logger.warning(
            "convection=%r with microphysics='none': the detrained ANVIL "
            "cloud water (dq_c_conv_dt) has no precipitation sink and "
            "accumulates unbounded (water trap)%s. Mass-flux schemes with an "
            "in-updraft rain split (precip_efficiency>0 — e.g. Bechtold's 0.7 "
            "default) DO precipitate their rain fraction (dq_r_conv_dt) to the "
            "surface each step, so surface precipitation is NOT necessarily "
            "zero, but the suspended anvil fraction still needs a microphysics "
            "sink. Enable a microphysics scheme (e.g. --microphysics kessler) "
            "to close the water budget.",
            config.convection, _extra,
        )

    # Resolve turbulence
    if icon_vdiff and column_auxiliary:
        from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
        turb_fn = None
        turb_config = materialize_sub_config(turbulence_config_for(config)).icon_vdiff
    else:
        turb_fn, turb_config = _resolve_turbulence(config)
    if icon_turb:
        spacing = icon_column_spacing if icon_column else grid_spacing
        if spacing is None or not math.isfinite(spacing) or spacing <= 0.:
            raise ValueError("ICON turbulence requires positive finite host grid spacing")
        turb_config = turb_config._replace(l_hori=spacing)

    # Resolve gravity wave drag
    gwd_fn, gwd_config = _resolve_gwd(config)

    # Resolve optional joint ML physics parameterization
    physics_parameterization = _resolve_physics_parameterization(
        config,
        nlev=int(sigma.sigma_full.shape[0]),
    )

    # Issue #273 follow-up: build a column-shard mesh when the
    # ExperimentConfig opts in.  The mesh shards the flattened column
    # axis across the *runtime-selected* device set so the per-column
    # radiation kernel parallelizes on device counts that fail
    # cubed-sphere face-divisibility (e.g. 4-GPU node) while still
    # honoring whatever subset of visible devices the active
    # ``ParallelRuntime`` / ``DeviceConfig`` owns.
    #
    # Codex adversarial review 019e544b (2026-05-23): using raw
    # ``jax.devices()`` here would silently override a runtime that
    # had been bootstrapped onto a subset of devices (e.g. an
    # ensemble member that explicitly took 2-of-4) and create
    # hard-to-debug cross-mesh resharding.  Always prefer the active
    # ``DeviceConfig.mesh.devices``; fall back to ``jax.devices()``
    # only when no runtime is active (e.g. unit tests that build the
    # pipeline directly without a bootstrap step).
    column_mesh = None
    if getattr(config, "shard_radiation_columns", False):
        from legoesm.parallel.column_shard import create_column_mesh
        from legoesm.parallel.mesh import get_active_config
        import jax

        active = get_active_config()
        if active is not None and active.mesh is not None:
            runtime_devices = list(active.mesh.devices.reshape(-1))
        else:
            runtime_devices = list(jax.devices())

        n_runtime_devices = len(runtime_devices)
        if n_runtime_devices > 1:
            # Validate up-front so a misconfiguration fails at build
            # time, not deep inside the JIT'd hot path on the first
            # radiation call.
            if adapter.ncol % n_runtime_devices != 0:
                raise ValueError(
                    f"shard_radiation_columns=True requires "
                    f"adapter.ncol={adapter.ncol} divisible by the "
                    f"runtime-active device count "
                    f"({n_runtime_devices}).  Pick a device count "
                    f"that divides 6·n·n on the cubed sphere, "
                    f"reduce ExperimentConfig.n_devices to a value "
                    f"that divides ncol, or disable "
                    f"shard_radiation_columns."
                )
            column_mesh = create_column_mesh(
                n_devices=n_runtime_devices,
                devices=runtime_devices,
            )

    pipeline = PhysicsPipeline(
        adapter=adapter,
        sigma_full=sigma.sigma_full,
        sigma_half=sigma.sigma_half,
        dsigma=sigma.dsigma,
        sigma_coord=sigma,
        convection_fn=convection_fn,
        convection_config=convection_config,
        radiation_fn=radiation_fn,
        T_ice=config.T_ice,
        C_H=config.C_H,
        C_E=config.C_E,
        albedo_ice=config.albedo_ice,
        albedo_ocean=config.albedo_ocean,
        emissivity_ice=config.emissivity_ice,
        emissivity_ocean=config.sfc_emissivity,
        emissivity_land=config.emissivity_land,
        # Slab-land heat capacity: previously NOT threaded, so the
        # ExperimentConfig.C_land knob was silently inert (the pipeline always
        # ran the constructor default 2e5).  Byte-identical at the default.
        # Validated here too (mirrors validate_strict) because direct builders
        # can skip validate_strict and C_land <= 0 flips the semi-implicit
        # denominator sign (codex R3).
        C_land=_validated_C_land(getattr(config, "C_land", 2.0e5)),
        micro_fn=micro_fn,
        micro_config=micro_config,
        dynamic_albedo=config.dynamic_albedo,
        diurnal_cycle=config.diurnal_cycle,
        turbulence_fn=turb_fn,
        turbulence_config=turb_config,
        gwd_fn=gwd_fn,
        gwd_config=gwd_config,
        physics_parameterization=physics_parameterization,
        column_mesh=column_mesh,
        co2_ppmv=config.co2_ppmv,
        surface_bulk_scheme=config.surface_bulk_scheme,
    )
    pipeline.icon_vdiff_auxiliary = icon_vdiff and column_auxiliary
    pipeline.rrtmgp_radiation = rad_scheme in ("rrtmgp", "rrtmg")
    pipeline.cesm_ocean_albedo = (bool(config.dynamic_albedo)
                                  and pipeline.rrtmgp_radiation)
    from legoesm.driver.orbit import experiment_orbit
    pipeline.orbit = experiment_orbit(config)
    # Slab-land interface flux law (see _step_slab_land).  Checked here so a
    # config that dodged validate_strict (direct pipeline builders) still
    # fails at BUILD time — not at trace time inside the compiled step — when
    # "unified" is selected without a turbulence-side surface layer to unify
    # with (turbulence='none', or a scheme whose config has no 'surface').
    pipeline.land_interface_flux = str(
        getattr(config, "land_interface_flux", "legacy_dual"))
    if pipeline.land_interface_flux not in ("legacy_dual", "unified"):
        # Direct builders can skip validate_strict — a typo must not
        # silently run the legacy flux law (codex R1 finding 6).
        raise ValueError(
            f"Unknown land_interface_flux "
            f"{pipeline.land_interface_flux!r}; expected 'legacy_dual' or "
            f"'unified'."
        )
    if (pipeline.land_interface_flux == "unified"
            and getattr(turb_config, "surface", None) is None):
        raise ValueError(
            "land_interface_flux='unified' requires an active turbulence "
            "scheme whose config carries a SurfaceLayerConfig ('surface') — "
            "that surface layer IS the unified land-air interface flux law. "
            f"Got turbulence={getattr(config, 'turbulence', 'none')!r}."
        )
    # The radiation scheme config the builder baked into radiation_fn.
    pipeline.radiation_config = radiation_config
    from legoesm.core.tracers import needs_host_omega, option_tracers
    pipeline.option_tracers = option_tracers(config)
    pipeline.needs_host_omega = bool(pipeline.option_tracers) or needs_host_omega(config)
    pipeline._micro_scheme = config.microphysics
    pipeline._cloud_scheme = cloud_scheme
    pipeline.icon_koe_config = koe_config
    # CLUBB sub-grid cloud fraction -> radiation (marine-Sc albedo lever).  Route
    # diagnostic CLUBB's PDF cloud fraction (carried out of physics_step_no_rad on
    # ``PhysicsOutput.cloud_fraction`` and back in to compute_radiation_core) into
    # the cloud optics instead of the RH grid-scale one.  Requires the cf
    # producer (diagnostic CLUBB turbulence); refuse LOUDLY otherwise so the flag
    # is never a silent no-op.  Default off is byte-identical.
    pipeline._use_clubb_cloud_fraction = getattr(
        config, 'use_clubb_cloud_fraction', False)
    if pipeline._use_clubb_cloud_fraction:
        # Both CLUBB paths (diagnostic and prognostic) publish
        # ``TurbulenceOutput.cloud_fraction``; any other closure produces none.
        if getattr(config, 'turbulence', 'none') != 'clubb':
            raise ValueError(
                "use_clubb_cloud_fraction=True requires CLUBB turbulence "
                "(turbulence='clubb', diagnostic or prognostic) to produce the "
                "sub-grid cloud fraction; got turbulence="
                f"{getattr(config, 'turbulence', 'none')!r}.  Enable CLUBB "
                "or unset use_clubb_cloud_fraction."
            )
    # Clear-sky diagnostic (#843): enable the 2nd clouds-off radiation pass
    # only when config.output.clear_sky_diag is set (default off).
    pipeline._clear_sky_diag = bool(
        getattr(getattr(config, 'output', None), 'clear_sky_diag', False))
    # Per-process budget ledger (same OutputConfig flow as clear_sky_diag).
    pipeline.budget_ledger = bool(
        getattr(getattr(config, 'output', None), 'budget_ledger', False))
    if pipeline.budget_ledger and not isinstance(grid, SingleColumnGrid):
        pipeline._ledger_area = grid.grid_area
    from legoesm.atmosphere.physics.microphysics.config import (
        condensate_mass_species,
    )
    pipeline._condensate_mass = condensate_mass_species(
        getattr(config, 'microphysics', 'none'))
    pipeline.grid_area = getattr(grid, "grid_area", None)
    if config.convection == "bechtold" and convection_config.ifs_variant == "icon" and phis is not None:
        from legoesm.atmosphere.physics.convection._icon_faithful import build_icon_mountain_mask

        pipeline.icon_mtnmask = build_icon_mountain_mask(grid, phis, convection_config.dx_m)
    pipeline._cloud_convective = getattr(config, 'convective_cloud', False)
    pipeline._cloud_rh_crit = getattr(config, 'cloud_rh_crit', None)
    pipeline._cloud_q_c_diagnostic = getattr(config, 'cloud_q_c_diagnostic', None)
    pipeline._cloud_conv_cloud_max = getattr(config, 'cloud_conv_cloud_max', None)
    pipeline._cloud_conv_cloud_condensate = getattr(
        config, 'cloud_conv_cloud_condensate', None)
    pipeline._cloud_conv_cloud_coeff = getattr(
        config, 'cloud_conv_cloud_coeff', None)
    pipeline._cloud_Nc_default = getattr(config, 'cloud_Nc_default', None)
    pipeline._cloud_inhomogeneity_factor = getattr(
        config, 'cloud_inhomogeneity_factor', None)
    pipeline._cloud_optics_inhomogeneity = getattr(
        config, 'cloud_optics_inhomogeneity', None)
    pipeline._cloud_partial_coverage_optics = getattr(
        config, 'cloud_partial_coverage_optics', None)
    pipeline._cloud_vertical_overlap_optics = getattr(
        config, 'cloud_vertical_overlap_optics', None)
    pipeline._cloud_n_subcolumns = getattr(config, 'cloud_n_subcolumns', None)
    pipeline._cloud_fsd = getattr(config, 'cloud_fsd', None)
    pipeline._cloud_p_xr = getattr(config, 'cloud_p_xr', None)
    pipeline._cloud_alpha_xr = getattr(config, 'cloud_alpha_xr', None)
    pipeline._cloud_diagnostic_condensate_scheme = getattr(
        config, 'cloud_diagnostic_condensate_scheme', None)
    pipeline._cloud_adiabatic_lwc_rate = getattr(
        config, 'cloud_adiabatic_lwc_rate', None)
    # CAM7 CLUBB-MF plume cloud into the cam6_clubb deep cloud (opt-in).
    pipeline._clubb_mf_cloud = bool(getattr(config, 'clubb_mf', False)) or None
    pipeline._cloud_clubb_mf_cldfrac_fac = getattr(
        config, 'cloud_clubb_mf_cldfrac_fac', None)
    pipeline._cloud_saturation_scheme = getattr(
        config, 'cloud_saturation_scheme', None)
    pipeline._cloud_r_eff_scheme = getattr(config, 'cloud_r_eff_scheme', None)
    pipeline._cloud_icon_reff_hard_limit = getattr(
        config, 'cloud_icon_reff_hard_limit', None)
    pipeline._cloud_cover_condensate_q_ref = getattr(
        config, 'cloud_cover_condensate_q_ref', None)
    # Marine-Sc albedo lever: blend strength toward diagnostic-CLUBB cf in the BL
    # (partial replacement — full replacement drove a real-SST surface-heating
    # runaway).  None => CloudConfig default (1.0 = full replacement).
    pipeline._clubb_cf_override_strength = getattr(
        config, 'cloud_clubb_cf_override_strength', None)
    pipeline._clubb_cf_override_floor = getattr(
        config, 'cloud_clubb_cf_override_floor', None)
    pipeline._conv_scheme = getattr(config, 'convection', 'none')
    pipeline._grid = grid
    pipeline._sigma_coord = sigma
    # Stateful-physics carry plumbing (issue #413): energy slot from the
    # shared traits (cannot drift from seeding/guard), prognostic GWD flag.
    from legoesm.atmosphere.physics.turbulence.integration import (
        turbulence_scheme_traits,
    )
    pipeline._turb_energy_field = turbulence_scheme_traits(
        getattr(config, 'turbulence', 'none'),
    ).energy_field
    if pipeline._turb_energy_field == "sfclay":
        # R4 vote J4: this pipeline threads only tke/qke through its step and
        # segment carry; the WRF surface-layer state of turbulence=ysu would
        # be dropped every step.
        raise ValueError(
            "turbulence='ysu' (WRF surface layer + YSU) carries the surface-layer "
            "state PhysicsState.sfclay, which the driver physics pipeline does "
            "not thread; select ysu on a lane that threads PhysicsState "
            "(hydrostatic / MPAS / spectral_pe physics factories).")
    # A GWD scheme threads the prognostic wave-action spectrum when it is
    # ``prognostic_spectral`` OR a '+'-composite that contains it (issue #834).
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
        gwd_carries_spectrum,
    )
    _gwd_scheme = getattr(config, 'gravity_wave_drag', 'none')
    pipeline._gwd_scheme = _gwd_scheme
    pipeline._gwd_prognostic = gwd_carries_spectrum(_gwd_scheme)
    # A stateless '+'-composite (no prognostic_spectral part) still returns the
    # (GWDOutput, spectrum_out) tuple from the combined executor, so the
    # pipeline must unpack it via the composite branch rather than the plain
    # single-return path.
    pipeline._gwd_composite = (
        "+" in _gwd_scheme and not pipeline._gwd_prognostic
    )
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
        gwd_scheme_is_orographic,
    )
    pipeline._gwd_orographic = gwd_scheme_is_orographic(
        getattr(config, 'gravity_wave_drag', 'none'),
    )
    # E3SM driver-level oro landfrac scaling (gw_drag.F90:904-906): only the
    # ``e3sm_cam`` kernel accepts ``land_frac_col``; the pipeline threads its
    # own ``f_land`` (set by the model driver next to ``subgrid_topo_stddev``)
    # into the GWD call for exactly this scheme.
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
        e3sm_mfcc_table,
        e3sm_sources,
    )
    _resolved_gwd = gwd_config_for(config) if _gwd_scheme != "none" else None
    _e3sm_srcs = e3sm_sources(_resolved_gwd) if _resolved_gwd is not None else ()
    pipeline._gwd_takes_land_frac = "e3sm_cam" in _gwd_scheme.split("+")
    pipeline._gwd_mcfarlane = "mcfarlane" in _gwd_scheme.split("+")
    pipeline._gwd_e3sm = "e3sm_cam" in _gwd_scheme.split("+")
    # Beres netdt threading: only when the resolved e3sm_cam config actually
    # selects the convective source (the kernel accepts the kwarg for every
    # source but only Beres consumes it — avoid useless plumbing otherwise).
    # Multi-source ("orographic+frontal+convective") and GWD composites
    # ("mcfarlane+e3sm_cam") are read from the resolved config's source set.
    pipeline._gwd_takes_netdt = "convective" in _e3sm_srcs
    pipeline._gwd_mfcc_table = (
        e3sm_mfcc_table(_resolved_gwd) if _resolved_gwd is not None else None
    )
    # Frontal (CM) source needs the frontogenesis function FRONTGF (E3SM's
    # producer lives in the SE dynamics, gravity_waves_sources.F90).  A
    # producer now exists for the single-column / spectral-Gaussian /
    # lat-lon families (gravity_wave_drag/frontogenesis.py, wired per step
    # above); on any OTHER grid family the kernel's frontgf_col=None ->
    # zeros path would make a coupled frontal selection a SILENT no-op —
    # keep rejecting loudly there (the leaf keeps None->zeros for
    # standalone/unit callers that pass frontgf explicitly).
    if "frontal" in _e3sm_srcs:
        from legoesm.atmosphere.physics.gravity_wave_drag.frontogenesis import (
            frontogenesis_supported,
        )
        if not frontogenesis_supported(grid):
            raise ValueError(
                "gravity_wave_drag='e3sm_cam' with source='frontal' is not "
                "wired for this grid family: the frontogenesis (FRONTGF) "
                "producer supports single-column, spectral-Gaussian, and "
                "lat-lon grids only, so the frontal source would launch "
                "nothing here (silent no-op). Use source='orographic' or "
                "'convective', or drive e3sm_cam_gwd directly with an "
                "explicit frontgf_col."
            )
        pipeline._gwd_takes_frontgf = True
    # Prognostic ice skin (#2106): the carried per-column skin is advanced in
    # step_unified and its sea-ice albedo resolved from these.
    from legoesm.driver.config import resolve_sea_ice_albedo_scheme
    pipeline.sea_ice_albedo_scheme = resolve_sea_ice_albedo_scheme(config)
    pipeline.ice_thickness_m = float(config.ice_thickness_m)
    pipeline.sea_ice_melt_ramp_width_K = float(
        config.sea_ice_melt_ramp_width_K)
    pipeline.ice_skin_melt_cap_width_K = float(config.ice_skin_melt_cap_width_K)
    pipeline.ice_skin_prognostic = bool(config.ice_skin_prognostic)
    if icon_vdiff:
        pipeline.icon_vdiff_cloud_config = (
            pipeline.resolved_cloud_config(config.cloud_scheme, config.convective_cloud)
            if config.cloud_scheme != "none" else None)
    return pipeline
