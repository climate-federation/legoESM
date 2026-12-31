"""Driver configuration dataclasses.

Provides the **canonical runtime configuration** for legoESM:

- ``ExperimentConfig`` is the single authoritative in-memory schema.
- ``GridConfig``, ``DycoreConfig``, ``OutputConfig`` are composed sub-configs.
- Native JSON serialization via ``experiment_config_to_dict`` /
  ``experiment_config_from_dict`` — no intermediate format needed.
- Backward-compatible conversion to/from the legacy
  ``AMIPExperimentConfig`` for checkpoint I/O is preserved but restricted
  to serialization boundaries (see ``to_amip_config`` / ``from_amip_config``).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_type_hints

from legoesm import constants
from legoesm.atmosphere.physics.tofd import TOFDParameters, validate_tofd_parameters
from legoesm.core.bulk_flux import (GFS_UNSTABLE_JOIN_WIDTH, MOST_ZETA_CAP_WIDTH,
                                      NCAR_CD_CUTOFF_WIDTH, NCAR_DTHV_WIDTH,
                                      NCAR_NEUTRAL_WIDTH, VALID_UNSTABLE_SCHEMES)
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig
from legoesm.atmosphere.physics.microphysics.config import (
    ThompsonAerosolConfig, ThompsonConfig, thompson_smoothing, validate_thompson_config)
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    C_E_BULK_DEFAULT, C_H_BULK_DEFAULT)
from legoesm.land import snow_column as _snow_column
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    SEGMENT_SAT_ADJUST_RH_WIDTH)
from legoesm.ice import shortwave as _ice_sw

# Snow emissivity: ONE default and ONE legal range, both owned by the snow
# column's parameter spec.
_SNOW_EMISSIVITY_DEFAULT = _snow_column.SnowColumnConfig._field_defaults["emissivity_snow"]
_SNOW_EMISSIVITY_BOUNDS = (
    _snow_column.__param_spec__["SnowColumnConfig"]["params"]["emissivity_snow"]["bounds"])

# Prescribed-ice melt-albedo width and skin melt-cap width: defaults and the
# melt-width range owned by the ice shortwave parameter spec.
_ICE_SFC_DEFAULTS = _ice_sw.PrescribedIceSurfaceConfig._field_defaults
_ICE_MELT_WIDTH_BOUNDS = (_ice_sw.__param_spec__["PrescribedIceSurfaceConfig"]
                          ["params"]["sea_ice_melt_ramp_width_K"]["bounds"])

# Canonical AIMIP variant set.  Single source of truth — imported by
# ``scripts/run/run_aimip.py`` and the ``validate_strict`` rule below.
# Empty string = not an AIMIP run (preserves backward-compat for
# existing AMIP configs).
AIMIP_VARIANTS: tuple[str, ...] = (
    "", "classical", "column_nn", "sfno_full",
)


# Canonical convection-scheme set.  Single source of truth — imported by
# ``scripts/run/run_amip.py`` for its ``--convection`` CLI ``choices`` and
# used by the ``validate_strict`` membership check below.  Mirrors the
# ``integration.py`` / ``physics_pipeline`` convection factory sets, so a
# scheme added to the pipeline must be added here (and the CLI picks it up
# automatically — no second list to drift, which is exactly the bug this
# constant prevents: ``--convection tiedtke`` was rejected by a stale CLI
# ``choices`` while ``validate_strict`` accepted it).
VALID_CONVECTION_SCHEMES: tuple[str, ...] = (
    "none", "sbm", "dca", "kuo", "mass_flux", "edmf",
    "zhang_mcfarlane", "kain_fritsch", "emanuel", "tiedtke", "bechtold",
)


class GridConfig(NamedTuple):
    """Horizontal and vertical grid configuration.

    ``grid_type`` is one of the canonical names:
    ``cubed_sphere``, ``gaussian``, ``latlon``, ``mpas``.

    ``mpas`` is the SCVT Voronoi mesh + TRiSK discretization
    (Ringler 2010, Thuburn 2009).  Pre-2026-05 the codebase used
    multiple aliases for this single mesh on the atmosphere side
    (``voronoi``, ``icosahedral``, ``mpas_voronoi``) while the ocean
    consistently used ``mpas``.  All variants now normalize to
    ``mpas`` at the config boundary so the atmosphere and ocean
    use one identifier; internal dispatch checks only the canonical
    name.  See :func:`normalize_grid_type`.
    """
    grid_type: str = "cubed_sphere"  # cubed_sphere, gaussian, latlon, mpas
    resolution: int = 16             # N for CS, n_max for spectral
    nlev: int = 40
    vertical_coord: str = "hybrid"   # sigma, hybrid, cam_l32 (CAM6 32-level table), speedy (SPEEDY kx 5/7/8)
    p_top_Pa: float = 200.0
    stretching: float = 2.0
    # B(eta) = eta**transition_exponent on the hybrid lane.  Default 3 is
    # UNCHANGED -- no committed run moves by this field existing.  It exists
    # because 3 makes the coordinate carry NEGATIVE layer mass below 663.9 hPa,
    # i.e. above ~3450 m of orography, which is 0.92% of the planet by area
    # (Tibet, the altiplano, the Greenland and Antarctic domes) and is fatal
    # where it bites: two such cells killed a 200-day idealized run in 200
    # steps (#1029).  2 moves that threshold to ~498 hPa / ~5870 m, which
    # covers all of ETOPO.  Selecting it CHANGES LEVEL PLACEMENT, so it is a
    # new baseline, not a comparison against existing runs.
    transition_exponent: int = 3
    # SIGMA-coordinate layer redistribution toward the tropopause, at FIXED
    # nlev (grids/vertical.tropopause_refined_sigma_half).  1.0 = the uniform
    # grid, bit-identical.  Uniform sigma gives ~33 hPa layers everywhere at
    # nlev=30, so the tropical tropopause is spanned by ~4 levels and no cold
    # point forms; refine=3 doubles the levels in 70-200 hPa, paid for by the
    # mid-troposphere (the lowest layer coarsens ~30%, measured).  Ignored by
    # the hybrid coordinate, which has its own `stretching`.
    tropopause_refine: float = 1.0
    # Sigma-lane lid as a fraction of surface pressure (0.01 = 10 hPa at
    # 1000 hPa); ignored by the hybrid coordinate, which uses
    # p_top_Pa/stretching.  Recorded here so the resolved config is truthful.
    sigma_top: float = 0.01
    # Centre (sigma) and log-sigma half-width of the tropopause_refine density
    # bump (grids/vertical.tropopause_refined_sigma_half).  Defaults are the
    # function's own (0.12 / 0.45 = the tropical cold point); a boundary-layer
    # refinement sets e.g. 0.95 / 0.06 (2026-09-16 arm).  Inert at
    # tropopause_refine = 1.0.
    sigma_refine: float = 0.12
    sigma_refine_width: float = 0.45
    # Sigma-lane level layout (grids.vertical.SIGMA_LAYOUTS): "standard" =
    # uniform/tropopause-refined; "l30_trop_logstrat" = the L30 troposphere
    # kept bit-identical below sigma 0.109 plus nlev-27 log-spaced
    # stratospheric layers up to sigma_top (the raised-lid experiment).
    sigma_layout: str = "standard"
    use_duogrid: bool = False        # enable FV3 Duo-Grid halo (required for MPI multi-node)
    # Saved global MPAS mesh (grid_type "mpas" only).  A regenerated SCVT mesh
    # is not bitwise portable: the cells agree across machines to ~4e-5 chord
    # but their ORDER can differ (1,973 of 2,562 level 4 cells moved between a
    # Mac and Snellius), so per-cell inputs built on one machine land on the
    # wrong cells on the other.  When set, the driver loads this file
    # (scripts/data/save_mpas_mesh.py) instead of calling create_grid, and
    # refuses to run unless mpas_mesh_sha256 matches the file's content hash
    # and the file's resolution matches ``resolution``.  "" = regenerate as
    # before (unchanged).
    mpas_mesh_file: str = ""
    mpas_mesh_sha256: str = ""
    # The saved mesh is variable resolution (not 10 x 4**r + 2 cells): the
    # loader checks the file's own cell count and its variable_mesh mark
    # instead of the subdivision level (load_voronoi_mesh_for_run).
    mpas_mesh_variable: bool = False


# Canonical name for the SCVT Voronoi mesh + TRiSK discretization.
# Atmosphere-side pre-2026-05 aliases that all refer to the same mesh:
_GRID_TYPE_ALIASES: dict[str, str] = {
    "voronoi": "mpas",
    "icosahedral": "mpas",
    "ico": "mpas",
    "mpas_voronoi": "mpas",
}


def normalize_grid_type(name: str) -> str:
    """Canonicalise legacy aliases for the SCVT Voronoi mesh.

    Maps ``"voronoi"``, ``"icosahedral"``, ``"ico"``,
    ``"mpas_voronoi"`` all to ``"mpas"`` (the name the ocean side
    has always used).  Every other grid_type string passes through
    unchanged.

    Callers
    -------
    * ``scripts/run_amip*.py`` argparse postprocessors.
    * Test fixtures that construct ``GridConfig`` directly with the
      legacy names.
    * Internal code that branches on grid_type SHOULD assume the
      string has already been normalised — i.e. compare to
      ``"mpas"``, not to the aliases.

    Returns
    -------
    str
        Canonical grid-type name.
    """
    return _GRID_TYPE_ALIASES.get(name, name)


#: discretizations that run the ModelDriver's spectral lane (_run_spectral):
#: the legoESM spectral PE and the SPEEDY dycore (speedy_pe.py)
SPECTRAL_LANE_DISCRETIZATIONS = ("spectral", "speedy")


def runs_spectral_lane(discretization: str) -> bool:
    """True for a discretization the driver runs through its spectral lane."""
    return discretization in SPECTRAL_LANE_DISCRETIZATIONS


class DycoreConfig(NamedTuple):
    """Dynamical core configuration."""
    model_type: str = "hydrostatic"       # shallow_water, hydrostatic, nonhydrostatic
    discretization: str = "fv3_duo"        # fv3_duo, spectral, sfno, u_cast, mpas, latlon_cgrid
    dt: float = 600.0
    hyperdiff_scale: float = 1.0
    div_damp_scale: float = 1.0
    # Cube-vertex halo corner fill (grids.halo.CORNER_FILL_MODES).  "avg" =
    # the current behaviour; applied at model build.  Inert off the cube.
    corner_fill: str = "avg"
    # Scale on the 2nd-order Laplacian viscosity A_h (see compute_diffusion).
    # The legacy A_h=0.05*dx^2/dt over-damped resolved baroclinic eddies on a
    # ~5 h timescale (faster than their ~1-2 day growth), suppressing the
    # midlatitude jets / storm tracks (dry Held-Suarez jet 2.9 vs spectral
    # 37 m/s).  a_h_scale=0 relies on the scale-selective 4th-order hyperdiff
    # alone for grid-noise control.
    a_h_scale: float = 1.0
    conservation_fixer: bool = True
    fix_mass: bool = True
    # Issue #273 Phase 3: Hoskins–Simmons FV3 D-grid implicit
    # gravity-wave damping.  When ``implicit_grav_wave_use_pcg=True``
    # and ``implicit_grav_wave_damping > 0``, the post-RK3 surface-
    # pressure correction switches from explicit forward-Euler
    # diffusion (conditionally stable at α dt / dx² < 0.5) to an
    # implicit Helmholtz solve via ``cg_helmholtz_solve`` — removing
    # the CFL ceiling on the gravity-wave-damping coefficient and
    # enabling larger production ``dt``.  Empirically supports
    # α dt / dx² up to ~50 at tol=1e-10 on a (6, n, n) cube.
    # Default OFF (False, 0.0) preserves legacy bit-exact behavior.
    implicit_grav_wave_use_pcg: bool = False
    implicit_grav_wave_damping: float = 0.0

    # Stage 3-E: Fourier polar filter for lat-lon C-grid.
    # The polar CFL problem: dx_pole = R * dlon * cos(π/2 - dlat/2) → 0
    # at the poles, forcing an explicit ``dt`` ≤ ~5 s at 1° resolution
    # even when the equatorial CFL allows ~600 s.  Enabling
    # ``use_polar_filter`` truncates Fourier modes in longitude that
    # would violate CFL at high latitudes, so the run can use the
    # equatorial-CFL ``dt`` everywhere.  Without this, 100-y AMIP at
    # 1° lat-lon FV requires ~600 B time steps and is not feasible
    # within a chained 72-h SLURM budget.
    #
    # The filter is lon-only FFT (``jnp.fft.rfft`` along axis -1), so
    # under lat-band MPI each rank applies it independently on its
    # own band — no MPI exchange needed for the filter itself.  See
    # ``polar_filter.py`` for the algorithm and
    # ``CGridLatLonPrimitiveEquationConfig.use_polar_filter`` for the
    # model-side flag this propagates to.
    use_polar_filter: bool = False
    polar_filter_cutoff_deg: float = 60.0
    polar_filter_max_wave_speed: float = 300.0

    # #836: hydrostatic lat-lon C-grid top sponge (Rayleigh damping increasing
    # toward the model lid; absorbs upward gravity-wave energy that would else
    # reflect off the rigid lid).  ``sponge_coeff=0`` (default) is OFF and
    # bit-identical.  Threaded into ``CGridLatLonPrimitiveEquationConfig`` by
    # ``component_factory`` (mirrors the polar-filter passthrough).
    sponge_coeff: float = 0.0             # Rayleigh damping scale [1/s] (exact lid
    #                                      value for 'sin2'; 'sam_rational' -> *100/101)
    sponge_width_m: float = 10000.0       # sponge-layer depth below the top [m]
    sponge_shape: str = "sin2"            # "sin2" | "sam_rational"
    sponge_scale_height_m: float = 7500.0  # log-pressure scale height for sigma->z

    # #1028: keep the cubed-sphere hydrostatic prognostic winds in FV3 D
    # staggering BETWEEN steps instead of interpolating cell-centre -> D-grid
    # corners on entry and back on exit EVERY step.  That outer round trip is
    # a measured eddy damper, not a bookkeeping detail: a paired same-commit
    # 200-day C36 Held-Suarez run (PR #1462) moved the equilibrated max wind
    # 13.0 -> 38.6 m/s (sigma) and 12.6 -> 40.9 (hybrid) with this as the only
    # change, i.e. from FAILING the #1049 dead-jet floor to clearing the
    # ~30 m/s benchmark.  The dycore has always accepted either staggering
    # (``CDGridPrimitiveEquationModel.step`` dispatches on the state type);
    # what was missing was a production driver that carries the D state.
    #
    # Cubed-sphere hydrostatic ONLY.  Every other lane (lat-lon, MPAS,
    # spectral, shallow water, non-hydrostatic) and the lanes this does not
    # cover yet (tiled / sub-face SPMD, ensembles) REFUSE it loudly rather
    # than silently running the damped path.  Default False keeps every
    # existing run byte-identical.
    persistent_dgrid: bool = False


    # Task #25: time integrator override.  Lat-lon C-grid uses
    # ``ssp_rk3`` by default — three RK3 stages unrolled with the
    # tendency function inlined 3×.  Setting
    # ``time_integrator="ssp_rk3_scan"`` folds the 3 stages into a
    # single ``jax.lax.scan`` body so XLA optimises the tendency
    # pipeline ONCE.  Same SSP coefficients (α = (0, 0.75, 1/3),
    # β = (1, 0.25, 2/3)), same number of tendency calls per step,
    # IEEE-identical output (pinned by
    # tests/timestepping/test_ssp_rk3_scan_bit_equivalence.py).
    # At the production AMIP shape (lat-lon C-grid + tracers + polar
    # filter) profile job 8070275 measured a 1.3–1.9× JIT compile
    # speedup — meaningful for the 100-y AMIP submission where the
    # smoke jobs were paying ~2.5 h of compile per rank-count.
    #
    # On cube / lat-lon, ``"auto"`` resolves to ``ssp_rk3`` — bit-
    # equivalent behaviour for the existing scientific validation
    # suite.  ``"ssp_rk3_scan"`` is the opt-in for production at scale.
    #
    # ``"auto"`` (the default here AND the run_amip CLI default) selects
    # each dycore's own stable default in ``component_factory``:
    # cube / lat-lon keep ``ssp_rk3``; MPAS gets ``ssp_rk54_scan``
    # (its biharmonic hyperdiffusion eigenvalues at production dt fall
    # outside the ssp_rk3 stability region — the former "hidden CFL"
    # blow-up); spectral keeps ``ssp_rk54``.  Any explicit scheme name
    # (including ``ssp_rk3`` on MPAS) is forwarded verbatim, so
    # deliberate integrator-sensitivity runs are still possible.
    # Default flipped ``"ssp_rk3"`` → ``"auto"`` (2026-07-12): a direct
    # ``DycoreConfig()`` on MPAS previously inherited the documented-
    # unstable ssp_rk3 (diverges within ~3 steps at dt=600 with
    # hyperdiff ON) — only the run_amip CLI got the safe per-dycore
    # resolution.  ``"auto"`` never reaches ``dispatch_integrator``
    # (every factory branch maps it first; dispatch raises loudly on
    # unknown names as defense in depth).
    time_integrator: str = "auto"
    # #771: transport the (attached) moisture tracers horizontally with the
    # mass-conserving flux-form post-RK3 substep instead of the in-RK3 advective
    # -(u·∇q).  Fixes the cube column-water non-conservation / day-150 blow-up.
    # Only takes effect on the cubed_sphere cdgrid PE dycore AND with moisture
    # attached (``ExperimentConfig.moisture_advection=True``).  EXPERIMENTAL,
    # default off (advective path bit-exact); serial-only (fail-closed under MPI
    # face-scatter until the reductions are allreduce-aware).  Appended last to
    # preserve positional ABI.
    moisture_flux_form: bool = False
    # #930: vertical biharmonic (∂⁴/∂σ⁴) hyperdiffusion coefficient [1/s] for T
    # on the MPAS hydrostatic dycore — scale-selective damping of the grid-scale
    # 2Δσ vertical checkerboard that the adiabatic κ·T·ω/p term amplifies (no
    # other vertical operator in that dycore opposes it) until it rides the
    # silent T_min=50 K floor (#871/#912/#915).  del4 damps 2Δσ ~47× faster
    # than an 8Δσ resolved wave, so resolved vertical structure is ~untouched;
    # explicit-stable to huge dt (16·ν·dt≪1).  Only wired to the MPAS PE dycore
    # (``component_factory``).  Set 0.0 to reproduce the pre-#930 dycore exactly.
    # Appended last to preserve positional ABI.
    mpas_nu_vert4_T: float = 2.0e-6
    # Column-CONSERVING tracer positivity clamp in the MPAS floors stage.
    # The plain ``max(q, 0)`` is NOT mass-neutral: with no limiter in
    # ``tracer_transport_mpas``, horizontal advection undershoot alone made it
    # invent +0.0822 kg/m2/day (+30 kg/m2/yr) of water on the AMIP century
    # (measured 2026-07-26, 96% from q_i/q_c), driving column water 23->42
    # kg/m2, OLR 199->109 W/m2 and +10 K/yr warming.  True borrows the clipped
    # deficit back from the positives (10.4x less spurious mass, measured).
    # Default TRUE since 2026-08-16 (owner decision: "conserving form
    # always"); ``--no-mpas-conservative-tracer-clamp`` restores the legacy
    # mass-creating clamp for bit-comparison against older runs.
    # #1354/#1515: this knob is now GRID-GENERAL — it also drives the borrow on
    # the cube, spectral and lat-lon lanes (each previously had a plain clamp or
    # NO floor at all), so every grid's tracer positivity is equivalent.  The
    # ``mpas_`` prefix is legacy; a rename is deferred to avoid a schema churn.
    mpas_conservative_tracer_clamp: bool = True
    # Grid-general (MPAS, lat-lon, MPAS-MPI lanes; lanes whose positivity
    # stage has no grid-point T -- spectral, FV3 duo -- keep the legacy
    # borrow): before the borrow, pay a column's net-negative condensate from
    # the same column's vapour with its latent heat, conserving water and
    # column frozen MSE.  False = the legacy form, which creates water when
    # the globe cannot repay the deficit.  Ported from the ENSO fork
    # (I. Di Carlo), owner decision 2026-11-20: fixed form is the default.
    positivity_condensate_from_vapour: bool = True
    # #1029 ω-side: SB81 α-weighted κT·ω/p energy conversion on the hybrid
    # lat-lon C-grid lane (discretization-consistent with the geopotential
    # and the momentum/thermo ln p^SB gradients).  Default ON; False keeps
    # the legacy arithmetic ω/p form for A/B only.  Threaded by
    # ``component_factory`` (mirrors the sponge/polar-filter passthrough).
    # Appended last to preserve positional ABI (codex #1029 r3 #2).
    sb81_omega_conversion: bool = True
    # Separate scale for the horizontal THERMAL diffusivity K_h (None = follow
    # a_h_scale exactly as before, byte-identical).  Decouples the circulation
    # lever (momentum nu_del2) from the thermal smoothing that damps vertical
    # computational modes.  WIRED ONLY into the MPAS thermal diffusion path;
    # validate_strict refuses it on other discretizations (silently-inert
    # guard, same pattern as hard_sat_ice_curve).  Appended at the tuple END
    # to preserve the positional ABI (codex review).
    k_h_scale: float | None = None
    # Vertical advection scheme of the MPAS lane for THETA and EDGE WINDS
    # ("sb" | "upwind" | "van_leer" | "ppm"); tracers select separately via
    # ``tracer_vertical_scheme`` (except "ppm", which also transports tracers
    # and refuses another tracer selection).  DEFAULT "sb" since
    # 2026-11-28 (user approved): the conservative Simmons-Burridge flux-form
    # T transport, on sigma (run on the A = 0 hybrid view, ``sigma_as_hybrid``)
    # and hybrid alike; JW energy rate ~-0.002 W/m^2 vs +0.30 (sigma) /
    # +0.52 (hybrid) W/m^2 with "upwind".
    # The notes below describe the sigma-only "upwind"/"van_leer" options.
    # First-order upwind's implicit diffusion K_σ = |σ̇|·Δσ/2 is +0.822 K/day at
    # the tropical UTLS maximum (15S-15N, 91.4 hPa, cldF_fsd, N=37) — larger
    # than the whole production temperature tendency there and 2.1x the
    # radiative cooling.  "van_leer" is the 2nd-order TVD alternative: bounded
    # face reconstruction, monotone update under a Courant condition
    # ~ nu_k + nu_{k+1} <= 1 DERIVED FOR A UNIFORM GRID (stretched grids and
    # varying sigma_dot have regression evidence only — see the kernel
    # docstring).  Measured global max of that pair on that run: 0.0642, 15.6x
    # inside the uniform-grid bound, from 37 checkpoint snapshots.
    # Requires nlev >= 4.
    # WIRED ONLY into the MPAS sigma lane; validate_strict refuses it on other
    # discretizations / vertical coordinates rather than let it run silently
    # inert ("upwind" and "sb" are accepted, and ignored, off the MPAS lane).
    # Appended at the tuple END: preserves POSITIONAL CONSTRUCTION by existing
    # callers, not full tuple ABI (exact unpacking / len() still break).
    mpas_vert_advection_scheme: str = "sb"
    # MPAS lane, CAM-style top diffusion sponge: del2 viscosity x factor**((n-k)/n)
    # in the top n layers (raised-lid experiment); 0 / 1.0 = off.
    mpas_sponge_del2_top_layers: int = 0
    mpas_sponge_del2_top_factor: float = 1.0
    # FV3 duo window SPMD (M6): split every face into kt x kt windows, one
    # per device (6*kt*kt ranks).  Both EXPLICIT, no auto-selection and no
    # default pad: the pad is a measured, per-deck halo width (11 at C48
    # with 3 acoustic substeps), not a formula, so it must appear in the
    # run's config (user call 2026-09-21).  None = the face layout.
    # MERGE NOTE: appended AFTER main's sponge pair, so main's positional
    # layout is untouched and these two land at the new tuple end -- the same
    # invariant both sides were preserving independently.
    fv3_duo_windows: int | None = None
    fv3_duo_window_pad: int | None = None
    # Column lane (route A, 2026-09-26; composable physics P2): the dycore
    # runs as a ColumnModel (legoesm.grids.column_mesh) behind the shared
    # column loop, so the CAM6 AMIP suite (physics on (nCells, nlev)
    # columns) drives it without any physics rewrite.  fv3_duo only today.
    # Old key ``fv3_duo_column_lane`` is an alias (RENAMED_CONFIG_KEYS).
    # False = the closed certified duo lane.
    column_lane: bool = False
    # FV3's own tracer positivity in the vertical remap (fv_mapz.F90 fill
    # -> fillz column borrow, fv_fill.F90).  Default False = the certified
    # oracle deck (input.nml fill=.F.); the CAM6 deck sets it True
    # (decision B3, 2026-10-01: every-step repair cadence as on MPAS).
    fv3_duo_fill: bool = False
    # #2857: FV3 NH limiter local energy closure; False = reference no heat.
    w_limiter_heat_return: bool = True
    # fv3_duo d_sw5 divergence damping: order (1 = del-4, CAM6 ldiv4 class;
    # 2 = del-6, the oracle deck) and coefficient d4_bg (sw_core.F90:1811).
    # Defaults = the PRODUCTION values, matched to MPAS's ldiv4 by
    # measurement (decision B2 2026-10-01; default moved by user decision
    # 1b 2026-10-02).  The oracle deck (2, 0.12) is selected explicitly by
    # oracle-parity runs.
    fv3_duo_nord: int = 1
    fv3_duo_d4_bg: float = 0.05
    # fv3_duo top-of-model del-2 momentum sponge (decision B1 / 2a, user
    # 2026-10-02): the MPAS/CAM top sponge ported as an additive del-2 on
    # divergence and vorticity over the top `layers` levels, coefficient
    # sponge_d2_top * factor**(-k/layers).  Defaults = production, the
    # coefficient MATCHED to MPAS's total top-layer del-2 by measurement;
    # layers=0 = OFF (the oracle deck, selected by oracle-parity runs).
    fv3_duo_sponge_layers: int = 2
    fv3_duo_sponge_factor: float = 8.0
    fv3_duo_sponge_d2_top: float = 0.0016

    # Divergence-SELECTIVE biharmonic damping on the MPAS hydrostatic lane,
    # as a multiple of CAM-FV's own ldiv4 coefficient 0.01*area^2/dt
    # (cd_core.F90:655-683; fv_div24del2flag=4 is the CAM6 physics default at
    # every horizontal grid).  1.0 = CAM's strength, 0.0 = off and
    # byte-identical.  The existing nu_del2/nu_del4 are VECTOR Laplacians and
    # damp balanced flow together with the divergent mode; this term does not.
    # Appended at the tuple END: preserves POSITIONAL CONSTRUCTION.
    mpas_div_damp4_scale: float = 0.0
    # CAM-style dycore total-energy fixer (check_energy_fix, review 2026-10-10
    # F15, choice by vote): every step the energy the dynamics window loses --
    # the KE the del2 sponge / del4 / div4 (MPAS) and the d_con=0 damping
    # (duo) remove, plus numerical dissipation -- is returned as a uniform
    # heating dT = (E_before - E_after) / (c_pd * M), E = sum((c_pd*T + KE)
    # dp/g) + phis*p_s/g, before physics.  Default True = the fix.  Wired on
    # the MPAS (serial + MPI), FV3-duo column, lat-lon C-grid and cube C-D
    # grid hydrostatic lanes (F15b), and on the MPAS non-hydrostatic core in
    # its height-coordinate form: c_vd instead of c_pd, moist air loading, and
    # a window over the whole step net of the physics work.  The other lanes
    # (spectral, the other non-hydrostatic cores, FV3-duo non-column,
    # sub-face-tiled cube) do not
    # run it (the driver refuses True there, never silently).  On those
    # lanes a dry-mass fixer that runs OUTSIDE the window (after physics on
    # MPAS / lat-lon, after the dycore step on the segment lanes) is made
    # energy-neutral the same way, as CAM's window covers its mass fixer
    # (review 2026-10-14 F15 V8, vote B).
    energy_fixer: bool = True
    # (appended last: positional ABI)
    # Tracer names whose vertical del4 filter uses the mass-weighted FLUX form
    # instead of the projected form (``vertical_del4_tracer_tendency_flux``).
    # The projected form subtracts the column-mean tendency as a uniform
    # mixing-ratio offset, which drains stratospheric water vapour (measured
    # -0.4 ppmv/day at 45-70N, -3 ppmv/day in the tropics on e12_year).
    # Was ("q_v",) from 2026-10 (60-day A/B vs projected: 45-70N 70-150 hPa
    # vapour 0.64 -> 4.05 ppmv); empty since 2026-10-15, when q_v moved to the
    # log form below (a tracer may not be in both lists).  Empty with an empty
    # log list = every tracer projected (the pre-2026-10 form).
    mpas_vert4_flux_form_tracers: tuple = ()
    # Tracer names whose vertical del4 filter acts on ln(q + 1e-7) with a
    # water-weighted, mass-conserving flux (``vertical_del4_tracer_tendency_log``):
    # the flux form's fourth difference of q removes 4.5-8.8 %/day of
    # upper-tropospheric water from ERA5 profiles; the log form does not drift
    # an exponential-in-level profile.  Must not overlap the flux-form list.
    # Default ("q_v",) since 2026-10-15 (user decision after the 30/60-day pair
    # against the flux form); amip_production.yaml also pins it explicitly.
    mpas_vert4_log_form_tracers: tuple = ("q_v",)
    # Vertical form of the shared hydrostatic PE core on the lat-lon C-grid and
    # MPAS lanes (``primitive_eq_generic.VERTICAL_FORMS``), or "auto"
    # (default since 2026-11-28, user directive "never lose or gain energy"):
    # ``component_factory.resolve_vertical_form`` -> "as83" (energy-conserving)
    # on the lat-lon C-grid dycore on EVERY decomposition (serial, lat-band
    # SPMD, MPI, 2-D tiled), except "legacy" when latlon_vert_advection_scheme
    # is set explicitly (that knob is a legacy-form switch: such configs keep
    # what they ran before); "as83" on MPAS hydrostatic in every driver lane
    # (owner decision 2026-12-18, #2977); "legacy" on other solvers.
    # "legacy" is each lane's pre-core tendency, unchanged: TEMPORARY, retired
    # after the A/B; it carries #930 (lat-lon), #1029 (MPAS), the lat-lon 50 K
    # floor and the lat-lon energy leaks (see CGridLatLonPrimitiveEquation-
    # Config.vertical_form).  validate_strict refuses any explicit non-legacy
    # form off those two lanes.
    vertical_form: str = "auto"
    # Spectral lane, CAM-SE top Laplacian sponge (dyn_comp.F90 nu_top): del2
    # viscosity [m2/s] x (4, 2, 1) on vor, div and T of the top three levels.
    # 0.0 = off (bit-identical).  (appended after vertical_form: positional ABI)
    spectral_sponge_nu_top_m2s: float = 0.0
    # Pressure-coordinate tracer selector (sigma and hybrid). None resolves
    # per lane: lat-lon/spectral SB, MPAS van Leer. Explicit selections on
    # height, FV3 and other unsupported lanes remain refused (F2).  "ppm"
    # (CAM-FV's parabolas) runs on the MPAS hybrid lane only.
    tracer_vertical_scheme: Literal["sb", "van_leer", "ppm"] | None = None
    tracer_van_leer_width: float = 1e-10  # Mixing-ratio increments [kg/kg]
    tracer_van_leer_flux_width: float = 1e-6  # Mass flux [Pa/s]
    # Rate [1/s] of the MPAS vertical del4 filter on tracers.  None = follow
    # ``mpas_nu_vert4_T`` (bit-identical); 0.0 leaves tracers unfiltered while
    # T keeps ``mpas_nu_vert4_T``.  Threaded by ``component_factory``.
    mpas_nu_vert4_tracer: float | None = None
    # Sharpness of the PPM limiter's branch decisions under
    # mpas_vert_advection_scheme = "ppm" (RULE 5): inf = CAM-FV's ppm2m
    # exactly.  Unused by every other scheme.
    mpas_vert_ppm_limiter_sharpness: float = 1.0e4
    # MPAS hydrostatic lane, terrain and variable meshes (ENSO fork port,
    # shared PE core only: vertical_form != "legacy").  Threaded by
    # ``component_factory`` into MPASPrimitiveEquationConfig fields of the
    # same name without the ``mpas_`` prefix:
    # horizontal tracer transport "advective" (centred), "flux_fct" (flux
    # form + Zalesak FCT) or "flux_fct3" (the same with MPAS-A's third-order edge
    # value, as CAM's MPAS core); the FCT switches' RULE 5 widths (relative, and the
    # upwind speed scale in m/s; 0 = hard);
    # K_h temperature diffusion on pressure surfaces (CAM3 eq. 3.84 leading
    # term); per-edge damping scaled by meshDensity with exponents for the
    # del2 (and K_h) and del4 (and ps del4, ldiv4) terms.  All off = unchanged.
    mpas_tracer_horizontal_scheme: str = "advective"
    mpas_fct_smoothing_width: float = 1.0e-4
    mpas_fct_upwind_width_ms: float = 1.0e-3
    mpas_kh_pressure_surfaces: bool = False
    mpas_edge_scaled_damping: bool = False
    mpas_damping_exp_del2: float = 2.0
    mpas_damping_exp_del4: float = 4.0
    # T damping corrected to pressure surfaces, one opt-in per core (user
    # decision 2026-11-24; both default OFF = bit-identical to 97ddee4056):
    # lat-lon C-grid PE A_h Laplacian on T, CAM3 eq. 3.80 partial correction
    # (CGridLatLonPrimitiveEquationConfig.A_h_pressure_surfaces); spectral PE
    # hyperdiffusion / filter on T, quadratic correction on the area-mean
    # profile (SpectralPEConfig.T_damping_pressure_surfaces).  Each is refused
    # on any other core (validate_strict and the dycore factory).
    latlon_ah_pressure_surfaces: bool = False
    spectral_t_damping_pressure_surfaces: bool = False
    # Lat-lon C-grid PE vertical TEMPERATURE transport
    # (CGridLatLonPrimitiveEquationConfig.vert_advection_scheme).  "auto"
    # (default, user decision 2026-11-26) = the centred Simmons-Burridge form
    # on a hybrid coordinate (legacy / sb81_theta forms) and upwind on sigma;
    # "upwind" = the first-order donor cell of runs before 2026-11-26 (the
    # opt-out that reproduces them); "sb" = centred, hybrid legacy/sb81_theta
    # only.  The as83 forms carry their own centred transport (inert there).
    # Appended at the tuple END (positional ABI).
    latlon_vert_advection_scheme: str = "auto"
    # fv3_duo vorticity / delp / pt damping coefficient (FV3 namelist
    # vtdm4).  None = FV3 rule vtdm4 = d4_bg / 3 (user decision
    # 2026-11-27, see fv3_duo_dynamics.duo_sw_deck); oracle-parity runs
    # pass the oracle deck's 0.12 explicitly.  Its order is not a knob:
    # nord_v = min(2, fv3_duo_nord), as in FV3 (dyn_core.F90:757).
    # Appended at the tuple END (positional ABI).
    fv3_duo_vtdm4: float | None = None
    # Lat-lon C-grid PE frictional heating
    # (CGridLatLonPrimitiveEquationConfig.frictional_heating): the KE removed
    # by the explicit momentum damping (A_h del-2, del-4, div-4, top sponge)
    # returns as local heat, so the damping/heat pair leaves the total-energy
    # TENDENCY unchanged to roundoff (semi-discrete).  True
    # (default, user decision 2026-11-28); False = the open-budget runs
    # before it.  Read by the lat-lon C-grid PE lane only (the spectral lane
    # carries its own SpectralPEConfig.frictional_heating, default on).
    # Appended at the tuple END (positional ABI).
    latlon_frictional_heating: bool = True
    # MPAS shared PE core: reference temperature [K] of the surface-pressure del4, which
    # diffuses p_s exp(phis/(R_d T_ref)) so the terrain-balanced state is not diffused
    # (rest-over-terrain wind, 2026-12-17); 0 = raw p_s.  Appended at the tuple END.
    mpas_ps_del4_t_ref_K: float = 300.0
    # Multiplier on MPAS hydrostatic surface-pressure del4 only; momentum
    # hyperdiffusion is untouched.  0 disables the term; 1 preserves it
    # (owner-approved B20, 2026-12-16, pending current-head budget evidence).
    # KNOWN DIFFERENCE: tracer tendencies compensate the moved layer mass,
    # but finite-step water residuals and uncompensated column-energy work
    # remain budget debt with fixers off. Older campaign leak numbers do not
    # measure this base. A single-checkpoint raw-work sample is documented in
    # docs/atmosphere/validation/i2977_mpas_auto_as83.md; no climate drift
    # rate is established by that sample.
    # Appended at the tuple END: preserves POSITIONAL CONSTRUCTION.
    mpas_ps_hyperdiff_scale: float = 1.0
    # MPAS top sponge with its OWN base del2 coefficient, as a scale on the
    # same formula as a_h_scale (scale * 3e-3 * dx_min**2 / dt).  0.0 = off:
    # the sponge multiplies the background del2 (a_h_scale), byte-identical.
    # > 0: the top mpas_sponge_del2_top_layers levels get this base times the
    # sponge profile instead, so a_h_scale may be 0 (no del2 below the
    # sponge).  Equal to a_h_scale = the same tendency as the default.
    # Positive own bases require energy_fixer=True (damping KE returned as heat).
    # Appended at the tuple END: preserves POSITIONAL CONSTRUCTION.
    mpas_sponge_del2_base_scale: float = 0.0
    # Vertical transport of the MPAS winds (shared PE core): "form" = the
    # vertical form's own (as83: centred, damps nothing); "ppm" = CAM-FV's
    # parabolas for winds (te_map.F90, kord 4), hybrid only.  They remove
    # kinetic energy, which energy_fixer (required) returns as heat.
    mpas_wind_vertical_scheme: Literal["form", "ppm"] = "form"
    # Weight of the upwind third-order part under mpas_tracer_horizontal_scheme =
    # "flux_fct3" and mpas_theta_horizontal_scheme = "mpas3", in [0, 1]: 1.0 = CAM's
    # mpas_coef_3rd_order, 0.25 = MPAS-A's own.
    mpas_tracer_coef_3rd_order: float = 1.0
    # Sideways transport of the MPAS potential temperature (shared PE core, as83):
    # "form" = centred, paired with the pressure force; "mpas3" = MPAS-A's third-order
    # edge value, as CAM's MPAS core (mpas_theta_adv_order 3); energy_fixer (required)
    # returns the energy the pair no longer closes.
    mpas_theta_horizontal_scheme: Literal["form", "mpas3"] = "form"


class EvaluationConfig(NamedTuple):
    """Post-run ClimateEval configuration.

    When ``enabled=True`` and ``cmip_output=True``, the driver invokes
    ClimateEval (via ``climateeval_hook.maybe_run_climateeval``) after a
    successful AMIP run, comparing CMOR outputs against ERA5 /
    observational reference data. ClimateEval is a separate, externally
    installed tool (github.com/climate-federation/ClimateEval) — NEVER a
    legoESM dependency (its iris/ESMValTool stack is heavy/conda-only and
    conflicts with the JAX environment). The hook shells out to
    ``climateeval_python`` rather than importing ``climateeval`` into this
    process. ``suites`` are pass-through names consumed by that external
    tool (not legoESM scheme dispatch), so they are intentionally not
    membership-validated here; an unknown suite fails loudly inside
    ClimateEval's own ``Suite()`` constructor. All listed suites are
    rendered into ONE combined HTML report. **Empty (the default) = run
    ALL bundled suites (every tier)**; a suite whose data is missing /
    inapplicable is skipped and reported by the runner, not fatal.

    ``climateeval_python`` and ``data_root_dir`` have no hardcoded
    personal defaults — the CLI (``run_amip.py --evaluation-climateeval-
    python`` / ``--evaluation-data-root-dir``) defaults them from the
    ``LEGOESM_CLIMATEEVAL_PYTHON`` / ``LEGOESM_CLIMATEEVAL_DATA_ROOT``
    environment variables instead, since both paths are inherently
    per-user/per-machine (there is no shared, canonical install or
    reference-data location). If either is left unset while
    ``enabled=True``, ``ExperimentConfig.validate_strict`` raises LOUDLY
    before the run starts (see setup instructions in
    ``docs/user-guide/climateeval_evaluation.md``).
    """
    enabled: bool = False
    suites: tuple[str, ...] = ()  # empty = ALL bundled suites (every tier)
    # Empty = the CMOR writer's OutputConfig.cmip_source_id /
    # cmip_variant_label (one source of truth: the ids ClimateEval looks
    # up are the ones stamped on the files; owner decision 2026-10-28).
    model_id: str = ""
    experiment_id: str = "amip"
    variant_id: str = ""
    data_root_dir: str = ""
    fail_on_missing_data: bool = False
    download_missing_data: bool = False
    timerange: str = ""
    climateeval_python: str = ""


class OutputConfig(NamedTuple):
    """Output and diagnostics configuration."""
    output_dir: str = ""
    diag_days: float = 5.0   # diagnostic cadence [days]; sub-daily values are honoured (a NaN is reported at the first sample, so a coarse cadence only bounds it from above)
    checkpoint_days: int = 0
    monthly_means: bool = False
    cmip_output: bool = False
    clear_sky_diag: bool = False
    # Per-process column water/energy budget ledger (diagnostics.
    # process_ledger): attributes the global column-store tendencies to
    # turbulence/convection/microphysics/radiation/other/clips/dynamics
    # every step and writes segment-mean rates to budget_ledger.npz.
    # Static diagnostic gate (default OFF = byte-identical model);
    # single-rank only.
    budget_ledger: bool = False
    # Restrict every ledger row to a sigma band (lo, hi), lo < hi in [0, 1] and
    # sigma increasing downward.  None = the whole column.  WHY: the column
    # ledger is structurally blind to a vertical-REDISTRIBUTION bias, because a
    # mass-flux convection scheme's column water row is exactly zero (measured:
    # 0.0000 kg/m2/day on the production AMIP) while the tropical free
    # troposphere is twice as moist as observed.  Banding is what makes the
    # table answer "which process supplies THIS layer", without changing the
    # shape of the accumulator carried through the jitted step.
    budget_ledger_sigma_band: tuple | None = None
    checkpoint_format: str = "npz"  # npz, zarr
    diagnostics_perf_mode: str = "auto"  # auto, always, never
    cmip_resolution_deg: float = 5.0  # lat-lon grid spacing for CMIP output [degrees]
    # CMOR writer identity / layout (CFWriter's own defaults).  The
    # institution_id / source_id defaults are NOT registered in the CMIP6
    # CV (docs/validation/cmip6_publication_blockers.md); registration and
    # the values are the owner's call.  cmip_drs_tree=True writes the ESGF
    # DRS directory tree instead of cmor/<table>/.
    cmip_drs_tree: bool = False
    cmip_institution_id: str = "CU"
    cmip_source_id: str = "legoESM-1-0"
    cmip_variant_label: str = "r1i1p1f1"
    # Wallclock-aware mid-job checkpointing for long (century-scale) HPC chains.
    # ``max_wallclock_seconds=0`` disables it (default); set it to the SLURM
    # ``--time`` budget so the run checkpoints and exits cleanly with
    # ``restart_buffer_seconds`` to spare, letting a dependency chain resume.
    max_wallclock_seconds: float = 0.0
    restart_buffer_seconds: float = 600.0
    evaluation: EvaluationConfig = EvaluationConfig()
    # FV3 duo column lane only: window means of the low-level momentum
    # budget terms (dynamics before/after the remap, applied physics, the
    # per-process physics rows, hydrostatic omega) written with every
    # checkpoint as momdiag_day_NNNN.npz.  Default OFF = the same programs.
    # Appended LAST so no positional OutputConfig argument moves.
    momentum_budget_diag: bool = False


# Single source of truth for the valid column-physics scheme literals — consumed
# by ExperimentConfig.validate_strict AND by run-driver CLI ``choices=`` so the
# CLI allowlist cannot drift from the config validation (e.g. omitting an
# advertised scheme like ``ml_emulator``).
#
# These were function-local variables inside validate_strict, so nothing could
# import them and every driver kept its own hand-copied list — which is exactly
# why they drifted: each axis happened to be pinned by a point-fix test in ONE
# driver and silently diverged in the other (run_coupled blocked bechtold/
# tiedtke/emanuel/kain_fritsch/zhang_mcfarlane; run_amip blocked mynn25).
# ``tests/unit/test_scheme_reachability_audit.py`` now machine-audits every
# driver's ``choices=`` against these tuples, against a shrink-only baseline of
# deliberate exclusions.
VALID_MICROPHYSICS = (
    "none", "kessler", "sundqvist", "seifert_beheng",
    "morrison", "thompson", "p3", "sdm", "fast_sbm", "ml_emulator",
    "ifs_cloudsc", "icon_graupel", "icon_cloudice", "icon_cloudice2mom", "icon_aes_graupel",
    "thompson_aerosol",
)

_CLUBB_LITE_WARNED = False  # one stand-in warning per process

VALID_TURBULENCE = (
    "smagorinsky", "louis", "tke", "mynn25", "clubb_lite", "clubb",
    "holtslag_boville", "ysu", "edmf", "ifs_vdf", "icon_turb", "icon_vdiff",
    "icon_tmx", "none",
)

VALID_RADIATION = ("none", "gray", "rrtmgp", "rrtmg", "ecrad_ifs")

VALID_CLOUD_SCHEMES = ("none", "sundqvist", "xu_randall", "resolved", "cam6_clubb", "icon_koe")


def icon_koe_pairing_errors(turbulence: str, radiation: str) -> list[str]:
    """Check KOE's scheme pairing using the public run-config names."""
    errors = []
    if turbulence != "icon_turb":
        errors.append("cloud_scheme='icon_koe' requires turbulence='icon_turb'")
    if radiation not in ("rrtmg", "rrtmgp"):
        errors.append("cloud_scheme='icon_koe' requires radiation='rrtmg' or 'rrtmgp'")
    return errors


# ``gravity_wave_drag`` additionally accepts a ``+``-joined COMPOSITION of these
# (e.g. "hines+mcfarlane"); validate_strict splits on "+" before membership.
VALID_GWD = (
    "rayleigh", "lindzen", "mcfarlane", "cam6_ridge", "hines",
    "prognostic_spectral", "e3sm_cam", "ml_emulator", "ifs_wms", "icon_wms",
    "none",
)

# ExperimentConfig rows ``cam6_ridge_<field>`` -> ``CAM6RidgeConfig.<field>``.
CAM6_RIDGE_DECK_FIELDS = (
    "n_rdg", "effgw_rdg", "effgw_rdg_max", "cd_llb", "c_gammamax", "frx0",
    "frx1", "fr_c", "orohmin_m", "orostratmin", "orom2min", "prndl",
)


def parse_gwd_spec(value: str) -> str:
    """argparse ``type=`` for ``--gravity-wave-drag``.

    GWD is the one axis a plain ``choices=`` CANNOT express: it accepts a
    ``+``-joined COMPOSITION whose source tendencies are summed (issue #834,
    e.g. "hines+mcfarlane"), because orographic and non-orographic drag
    parameterize distinct wave populations and are run together in CMIP-class
    GCMs.  run_amip therefore dropped ``choices`` entirely -- which left the
    flag with NO cli-level typo rejection -- while run_coupled kept ``choices``
    and so REJECTED every composite, making #834 unreachable from the coupled
    driver.  Both drivers now share this validator: composites work everywhere,
    and a typo is still caught at the CLI.

    Delegates the SEMANTICS to ``ExperimentConfig.validate_strict`` rather than
    re-implementing them: a membership-only check accepted composites strict
    rejects -- "none+hines", "ml_emulator+hines", duplicates
    like "hines+hines" (codex) -- so the CLI would advertise a spec the config
    then refuses. Asking the real validator keeps the two from diverging by
    construction, which is the same lesson as resolving the effective surface
    config through the production path in driver/air_sea_consistency.py.
    """
    import argparse

    for part in value.split("+"):
        if part not in VALID_GWD:
            raise argparse.ArgumentTypeError(
                f"invalid gravity-wave-drag source {part!r} in {value!r}; "
                f"expected one of {VALID_GWD}, or a '+'-joined composite of "
                f"them (e.g. 'hines+mcfarlane')"
            )
    try:
        # The e3sm_cam-in-composite rule depends on --e3sm-cam-source, parsed
        # separately; probe with the one source that composes so the real
        # gate fires at build time with the actual value, not here.
        _parts = value.split("+")
        _probe = ({"e3sm_cam_source": "background", "e3sm_cam_pgwv": 1}
                  if "e3sm_cam" in _parts and len(_parts) > 1 else {})
        if "cam6_ridge" in _parts:
            # same: the ridge table path is its own flag, checked at build time
            _probe["oro_ridge_path"] = "<probe>"
        ExperimentConfig(gravity_wave_drag=value, **_probe).validate_strict()
    except ValueError as exc:
        # Report ONLY a genuine gravity_wave_drag complaint. validate_strict
        # reports every error for the whole config, so falling back to the full
        # message would blame this flag for an unrelated bad default elsewhere
        # (codex). If nothing here is about GWD, this value is not the problem
        # -- let it through and let the config's own validation report the real
        # error, in its own words, at build time.
        msg = "; ".join(m for m in str(exc).splitlines()
                        if "gravity_wave_drag" in m)
        if msg:
            raise argparse.ArgumentTypeError(msg) from None
    return value


# The ATMOSPHERE surface layer's bulk-flux algorithm.  "most" is deliberately
# ABSENT: turbulence/surface_layer.py dispatches MOST on ("coare3",
# "large_yeager") only, so an accepted "most" would silently degrade to the
# constant-coefficient branch — a loud rejection is better than wrong physics.
# See driver/air_sea_consistency.py.
# "none" = no interactive surface bulk exchange at all (no sensible, latent,
# moisture or momentum flux from the bulk law) — the dry idealized benchmarks
# (Held-Suarez, Jablonowski-Williamson) need it explicitly.
VALID_SURFACE_BULK = ("constant", "coare3", "large_yeager", "large_yeager_cesm",
                      "none")


# Hard ceiling of ``morrison_sed_cfl_substeps_max``, imported from the leaf
# config that owns the field so the two validators cannot drift apart (GLM
# 2026-09-22).  The loop cost is LINEAR in the cap, so a typo ("2560")
# silently decouples a run's cost from its physics; the largest configured
# lane needs 269 (CAM L32 at 1800 s).
def _sed_substeps_cap_limit() -> int:
    """The leaf config's hard ceiling (deferred import: this module must not
    pull the atmosphere package at import time)."""
    from legoesm.atmosphere.physics.microphysics.config import (
        SED_CFL_SUBSTEPS_MAX_LIMIT,
    )
    return SED_CFL_SUBSTEPS_MAX_LIMIT


# Flat ExperimentConfig scalar -> scheme leaf for the Zhang-McFarlane and CLUBB
# tunables.  The MPAS / spectral lanes rebuild their scheme configs from the
# flat ExperimentConfig, so the post-setup --params class router cannot reach
# these there; the flat scalars (and their --params scalar-map entries) can.
# None = keep the scheme's own default.  Legal ranges come from the scheme's
# ``__param_spec__`` (one range per parameter), read in ``validate_strict``.
ZM_SCALAR_FIELDS = {
    "zm_c0_lnd": "c0_lnd",
    "zm_c0_ocn": "c0_ocn",
    "zm_ke": "ke",
    "zm_dmpdz": "dmpdz",
    "zm_tau": "tau",
    "zm_capelmt": "capelmt",
}
# Flat ExperimentConfig scalar -> ZhangMcFarlaneConfig smoothing width of the
# CAM6 detrainment booking (zhang_mcfarlane.cam6_detrain_condensate, RULE 5).
# Excluded from __param_spec__ (tier 0, no --params route); the one legal range
# is zhang_mcfarlane.validate_detrain_widths.  Read only by the MPAS macmic
# loop with ZM + CLUBB (combined.py ``_defer_dlf``), so validate_strict refuses
# them elsewhere.  None = keep the scheme's own default.
ZM_WIDTH_FIELDS = {
    "zm_detrain_phase_width_K": "detrain_phase_width_K",
    "zm_detrain_number_width_kgkg_s": "detrain_number_width_kgkg_s",
}
# Flat ExperimentConfig scalar -> ZhangMcFarlaneConfig RULE 5 width of the
# cape > capelmt trigger, read wherever convection == zhang_mcfarlane.  Excluded
# from __param_spec__; the one legal range is
# zhang_mcfarlane.validate_trigger_width.  None = the scheme default.
ZM_TRIGGER_FIELDS = {
    "zm_trigger_width_J_kg": "trigger_width_J_kg",
}
# Flat ExperimentConfig name -> ZhangMcFarlaneConfig string choice, read
# wherever convection == zhang_mcfarlane.  The legal names are
# zhang_mcfarlane.PARCEL_HEAT_CAPACITIES.  None = the scheme default.
# cam_saturation_curves name -> CLUBBConfig.saturation_formula (the same name
# is CloudConfig.cam6_saturation_curves).
CAM_SATURATION_CURVES = {"legoesm": "flatau", "goff_gratch": "gfdl"}
# Flat ExperimentConfig name -> (CLUBBConfig string field, legal values): the
# host-interface choices of prognostic CLUBB.  None = the scheme default.
CLUBB_HOST_CHOICES = {
    "clubb_mixing_length_thvm": ("mixing_length_thvm", ("host", "clubb")),
    "clubb_host_thetal_form": ("host_thetal_form", ("cam21", "cam22")),
    "clubb_rcm_supersat": ("rcm_supersat", ("off", "cam21")),
    "clubb_hydrometeor_mixing": ("hydrometeor_mixing", ("off", "cam6")),
    "clubb_levels": ("levels", ("release", "cesm")),
    "clubb_friction_heating": ("friction_heating", ("local", "column")),
    "clubb_surface_stress": ("surface_stress", ("vector", "implicit")),
}
# Of these, the ones that act only through the closure's cloud liquid and so need
# clubb_liquid_partition.  The mixing diffuses the host's own tracers; the levels
# also rule the fluxes of heat and water.
CLUBB_LIQUID_CHOICES = frozenset(CLUBB_HOST_CHOICES) - {
    "clubb_hydrometeor_mixing", "clubb_levels", "clubb_friction_heating",
    "clubb_surface_stress"}
ZM_CHOICE_FIELDS = {
    "zm_parcel_heat_capacities": "parcel_heat_capacities",
}
CLUBB_SCALAR_FIELDS = {
    "clubb_c14": "C14",
    "clubb_c8": "C8",
    "clubb_c11": "C11",
    "clubb_c11b": "C11b",
    "clubb_gamma_coef": "gamma_coef",
    "clubb_gamma_coefb": "gamma_coefb",
    "clubb_beta": "beta",
    "clubb_c_k10": "c_K10",
    "clubb_c6rtb": "C6rtb",
}
# Read only by the prognostic CLUBB path (advance_clubb_core and its
# advance_xp2_xpyp / advance_wp2_wp3 / compute_clubb_diagnostics); the
# diagnostic path (clubb_turbulence) reads gamma_coef and beta only.
CLUBB_PROGNOSTIC_ONLY = frozenset({
    "clubb_c14", "clubb_c8", "clubb_c11", "clubb_c11b", "clubb_gamma_coefb",
    "clubb_c_k10", "clubb_c6rtb"})


def resolve_tracer_vertical_scheme(value, solver_name, *, mpas_vert_advection_scheme) -> str | None:
    """Resolve the pressure-coordinate tracer operator; None on lanes retaining their operator.

    An explicit selection must be honored by the lane, including direct factory
    callers. Widths only affect van Leer; each can independently be zero.
    MPAS under ``vert_advection_scheme='ppm'`` transports tracers with PPM, so
    another selection there would be inert and is refused.
    """
    if value not in (None, "sb", "van_leer", "ppm"):
        raise ValueError("dycore.tracer_vertical_scheme must be None, 'sb', 'van_leer' or 'ppm'")
    if value == "ppm" and solver_name != "mpas_primitive_equations":
        raise ValueError("dycore.tracer_vertical_scheme='ppm' runs on the MPAS lane only")
    if (value in ("sb", "van_leer") and solver_name == "mpas_primitive_equations"
            and mpas_vert_advection_scheme == "ppm"):
        raise ValueError("dycore.tracer_vertical_scheme is inert under "
                         "mpas_vert_advection_scheme='ppm' (tracers take PPM); use None")
    defaults = {"latlon_cgrid_primitive_equations": "sb",
                "mpas_primitive_equations": "van_leer",
                "spectral_primitive_equations": "sb"}
    if solver_name not in defaults:
        if value is not None:
            raise ValueError("dycore.tracer_vertical_scheme would be silently inert on this lane; use None")
        return None
    return defaults[solver_name] if value is None else value


def resolve_sea_ice_albedo_scheme(cfg) -> str:
    """The sea-ice albedo scheme a run actually uses.

    ``"auto"`` resolves to ``"maykut_untersteiner"`` when the run carries the
    prognostic ice skin (an ice surface temperature exists) and to
    ``"constant"`` otherwise; an explicit value is returned unchanged.
    """
    scheme = getattr(cfg, "sea_ice_albedo_scheme", "auto")
    if scheme != "auto":
        return scheme
    return ("maykut_untersteiner" if getattr(cfg, "ice_skin_prognostic", False)
            else "constant")


def resolve_ice_skin_prognostic(cfg, *, latlon_mpi: bool = False,
                                coupled: bool = False) -> tuple[bool, str]:
    """``(on, reason)`` for the prognostic ice skin of this run.

    ``ice_skin_prognostic=None`` ("auto") turns the skin on wherever the lane
    carries it and off, with the reason, where it does not; an explicit
    ``True``/``False`` is returned unchanged ("explicit").  An explicit
    ``True`` on a coupled driver raises (the coupled sea-ice model owns the
    ice surface); the static lanes refuse it in ``validate_strict`` and the
    checkpoint writers at run start.
    """
    value = getattr(cfg, "ice_skin_prognostic", None)
    if value is not None:
        if value and coupled:
            raise ValueError(
                "ice_skin_prognostic=True on a coupled driver: the coupled "
                "sea-ice model owns the ice surface temperature (#2106). "
                "Leave it unset (auto) or false.")
        return bool(value), "explicit"
    d, out = cfg.dycore, cfg.output
    if runs_spectral_lane(d.discretization):
        return False, "the spectral lane does not carry the skin yet"
    if d.discretization == "fv3_duo" and not d.column_lane:
        return False, "the closed fv3_duo lane has no radiation or surface fluxes"
    if cfg.radiation == "none":
        return False, "radiation='none' exports no surface fluxes"
    if coupled:
        return False, "coupled drivers: the sea-ice model owns the ice surface"
    if out.checkpoint_days > 0 and out.checkpoint_format == "zarr":
        return False, "zarr checkpoints cannot store the skin"
    if out.checkpoint_days > 0 and latlon_mpi:
        return False, "lat-lon MPI checkpoints cannot store the skin"
    return True, "the lane carries the skin"


class ExperimentConfig(NamedTuple):
    """Top-level experiment configuration.

    This is the **canonical runtime schema** for legoESM.  All driver,
    physics, forcing, and diagnostic code should consume this type.

    Composes GridConfig, DycoreConfig, OutputConfig with physics
    and forcing parameters.
    """
    grid: GridConfig = GridConfig()
    dycore: DycoreConfig = DycoreConfig()
    output: OutputConfig = OutputConfig()

    # Integration
    days: int = 200
    start_day: float = 0.0
    # Optional seasonal alignment for the radiation insolation ONLY (decoupled
    # from the relative-indexed AMIP SST forcing). When set, model day 0 maps to
    # this noleap day-of-year [1, 366) for the insolation day_of_year, so an
    # AMIP run started from a non-January ERA5 date can run the matching solar
    # season WITHOUT shifting start_day (which would push the relative SST out of
    # range). None => legacy behavior: day 0 -> Jan 1 (day_to_calendar(0)).
    # See docs/COMPARE_REANALYSIS.md (iter 449). CODEX PENDING (radiation path).
    insolation_start_doy: float | None = None

    # Forcing
    dataset: str = "analytical"
    forcing_path: str = ""
    sic_path: str = ""             # optional separate SIC file
    sst_var: str = ""
    sic_var: str = ""
    time_var: str = ""
    lat_var: str = ""
    lon_var: str = ""
    sst_offset: float = 0.0
    sic_scale: float = 1.0

    # Radiation
    radiation: str = "gray"
    rad_update_steps: int = 1
    # Physics cadence (CAM6 suite): run the WHOLE column physics every N
    # steps and re-apply its cached tendency set (u, v, T, p_s, every
    # tracer, precip / surface / TOA diagnostics, ledger rows) on the steps
    # in between -- CAM's physics-every-1800-s pattern.  1 = every step
    # (byte-identical to before).  MPAS lane only; ``rad_update_steps`` must
    # be a multiple of it so radiation stays on physics steps.
    physics_update_steps: int = 1
    # Un-fuse radiation from the compiled-segment scan (issue: ~3h XLA
    # compile).  Static Python gate (NOT trainable); default OFF keeps
    # every existing run byte-identical.  When True AND
    # ``rad_update_steps > 1`` the PRODUCTION ``_run_compiled`` path lifts
    # the radiation-cycle loop from XLA to the host so rrtmgp and the
    # dynamics+physics scan compile as TWO SEPARATE executables (a jit
    # placed inside a ``lax.scan`` is inlined by XLA, not a distinct
    # compile unit — only a host-level jit is its own executable).
    unfused_radiation: bool = False
    diurnal_cycle: bool = False
    # Realistic (Berger 1978) orbital insolation for AMIP-II / CMIP.  When
    # True the radiation uses the present-day orbital declination and scales
    # TOA insolation by the Earth-Sun distance factor (a/r)^2 (eccentricity
    # perihelion/aphelion asymmetry, ~+/-3.4%).  Default False keeps the
    # circular-orbit approximation for idealized/aquaplanet runs.
    orbital_insolation: bool = False
    # User-set orbit (requires orbital_insolation=True; resolved by
    # legoesm.driver.orbit.experiment_orbit, the one orbit every solar
    # consumer reads).  orbit_year = Berger (1978) orbit of that year AD
    # (negative = BC); the three elements override present day one by one
    # (unset = present day).  Year and elements are mutually exclusive.
    # orbit_long_perihelion_deg is measured from the moving vernal equinox
    # (Berger convention, = CESM mvelp + 180).
    orbit_year: int | None = None
    orbit_eccentricity: float | None = None
    orbit_obliquity_deg: float | None = None
    orbit_long_perihelion_deg: float | None = None
    # How the solar longitude is computed: CESM's Berger series (exact CESM
    # match, e <= 0.1) or an exact Kepler solve (e <= 0.9).
    orbit_solver: str = "berger_series"
    # RRTMGP column recurrence implementation:
    #   False = Python for-loop (fully unrolled XLA graph, GPU-friendly default)
    #   True  = jax.lax.scan (smaller graph, often slower per step on GPU but
    #           reduces compile time and is preferred for large nlev or AD)
    # Issue #273 GPU tuning: ``None`` defers the choice to
    # ``rte_utils.recurrent_op_with_halos`` which auto-picks
    # ``True`` on GPU/TPU (collapses ``nlev`` separate kernel
    # launches into one fused ``lax.scan`` — the biggest single win
    # against the 2600s cold-compile time called out in issue #273)
    # and ``False`` on CPU.  Explicit ``True``/``False`` overrides.
    rrtmgp_use_scan: bool | None = None
    # G-point parallelism in the RRTMGP two-stream solve (see
    # ``RRTMGPConfig.gpoint_batch_size``).  DEFAULT 16 (was 0): the vmap-block
    # path compiles ONE reused body (the scan path's per-g-point prevent_cse
    # body inflated the reverse-mode-AD compile to ~9 h) and runs ~26x faster,
    # with peak memory bounded to this many g-points.  Set 0 only to reproduce
    # the exact legacy g-point accumulation order.
    rrtmgp_gpoint_batch_size: int = 16
    # G-point checkpointing in the RRTMGP two-stream scan (see
    # ``RRTMGPConfig.gpoint_checkpoint``).  True (default) = ``jax.checkpoint``
    # with ``prevent_cse=True`` per g-point — memory-frugal, REQUIRED for
    # reverse-mode AD / training.  False = plain ``lax.scan`` (no prevent_cse):
    # smaller compiled footprint / faster cold compile for FORWARD/inference
    # runs, used to relieve the XLA-CPU LLVM-JIT code-region pressure.
    rrtmgp_gpoint_checkpoint: bool = True
    # Column-chunk the rrtmgp solve to cap the XLA compile time at higher
    # horizontal resolution (see ``RRTMGPConfig.column_chunk_size``).  0 =
    # off (byte-identical). >0 = jax.lax.map the solve over fixed-size column
    # blocks; the per-block body compiles ONCE at this size (columns are
    # independent → numerically exact; must divide the column count).
    rrtmgp_column_chunk_size: int = 0
    # CAM RRTMG-style transported layer above the model top (see
    # ``RRTMGPConfig.overhead_layer``).  False = off (byte-identical).
    rrtmgp_overhead_layer: bool = False
    # RRTMGP gas-optics table set: "reduced" (LW g128 / SW g112, the module
    # default) or "full" (LW g256 / SW g224, the reference tables; RFMIP
    # forcing error <=0.04 W/m2 vs up to 0.24).  Production AMIP selects "full".
    # "rrtmg_sw": the longwave of "full", the shortwave of CAM6 (RRTMG_SW, g112:
    # gas absorption and scaling of haze and cloud), for the CAM6-like deck.
    rrtmgp_gas_tables: str = "reduced"
    # Cloud-ice optics table: "rrtmgp" (RRTMGP's own table, medium roughness;
    # production) or "cam6_mitchell" (CAM6's Mitchell table; needs
    # ``rrtmgp_mitchell_ice_file``, the sha256-pinned iceoptics_c080917.nc).
    rrtmgp_ice_optics: str = "rrtmgp"
    rrtmgp_mitchell_ice_file: str = ""
    # Cloud-liquid optics table: "rrtmgp" (RRTMGP's own; production) or
    # "cam6_gammadist" (CAM6's gamma-distribution table on MG2's droplet shape
    # and slope; needs ``rrtmgp_cam6_liquid_file``, the sha256-pinned
    # F_nwvl200_mu20_lam50_res64_t298_c080428.nc, and the cam6_clubb cloud
    # scheme with an in-cloud droplet number).
    rrtmgp_liquid_optics: str = "rrtmgp"
    rrtmgp_cam6_liquid_file: str = ""
    # Smoothing width of CAM's Mitchell cloud-ice LW depth cap (0 = hard min).
    rrtmgp_ice_lw_cap_width: float = 0.25
    co2_ppmv: float = 415.0
    ch4_ppbv: float = 1900.0
    n2o_ppbv: float = 332.0
    S_0: float = constants.S_0
    ozone_source: str = "standard"
    ozone_forcing: str = "inline"       # inline, external, off
    ozone_file: str = ""
    ghg_forcing: str = "constant"       # constant, external
    ghg_file: str = ""
    # radiation='ecrad_ifs' aerosols: the IFS CAMS 2D column-mass
    # climatology (48r1 aerosol_cams_climatology_43R3a.nc, declared departure
    # A2a; user 2026-11-04 item 3).  Required for ecrad_ifs (vote C2a).
    ecrad_ifs_aerosol_file: str = ""

    # Solar
    solar_source: str = "constant"      # constant, file, spectral_file
    solar_file: str = ""
    solar_tsi_var: str = "tsi"
    solar_spectral_var: str = "solar_fraction_by_gpt"
    solar_spectral_band_order: str = "auto"   # auto | as_is | rrtmg_sw (#322)

    # Aerosol
    aerosol_forcing: str = "off"        # off, external
    aerosol_file: str = ""
    # Optional separate AOD file for the AOD->CCN proxy only (e.g. fine-mode
    # Kinne while ``aerosol_file`` is fine+coarse for radiation); "" = same.
    aerosol_ccn_file: str = ""
    aerosol_reference_aod: float = 0.03
    volcanic_aerosol_file: str = ""
    volcanic_aerosol_scale: float = 1.0
    # A run date outside a multi-year (non-cyclic) ozone / aerosol / CCN /
    # volcanic file RAISES; True opts in to holding the file's end record
    # there instead (review 2026-10-10 F37, majority vote: an 1850 coupled run
    # silently read the January-1979 aerosol record for 129 years).
    forcing_hold_outside_file_years: bool = False
    # Volcanic stratospheric LONGWAVE aerosol (gap #9): when True, ALSO
    # load the ``ext_earth`` LW band from ``volcanic_aerosol_file`` and
    # thread it into RRTMGP as the LW absorption optical depth.  Default
    # OFF ⇒ no LW aerosol (byte-identical; zeros LW od is a solver no-op).
    volcanic_aerosol_lw: bool = False

    # Clouds & Microphysics
    cloud_scheme: str = "none"
    # Route a moist higher-order turbulence closure's (CLUBB) sub-grid PDF cloud
    # fraction into the cloud optics instead of the RH grid-scale one — the
    # marine-Sc over-bright albedo lever.  Maps to
    # ``RadiationConfig.use_clubb_cloud_fraction``; requires diagnostic CLUBB
    # turbulence (turbulence='clubb').  False (default) is byte-identical.
    use_clubb_cloud_fraction: bool = False
    # Run CLUBB as a PROGNOSTIC higher-order closure rather than a diagnostic
    # one: the scheme then carries 15 higher-order moments as real state,
    # including the total-water variance, the liquid-water-potential-temperature
    # variance and their covariance.  Diagnostic CLUBB instead estimates those
    # variances each step from a mixing length times a local gradient, so the
    # cloud PDF is handed an equilibrium guess rather than a quantity with
    # memory.  Requires turbulence='clubb'; ``init_physics_state`` seeds the
    # packed (ncol, 15, nlev+1) carry when this is on, and the turbulence
    # dispatch refuses to run prognostic CLUBB against an unseeded carry rather
    # than silently re-seeding it every step.  False (default) is the
    # byte-identical diagnostic path.
    clubb_prognostic: bool = False
    # Whether CLUBB exchanges CLOUD LIQUID with the host, as CAM's
    # ``clubb_intr.F90`` does (rt = q_v + q_c in, q_v = rt - rcm and
    # q_c := rcm out).  False (default) keeps the historical bridge, which
    # hands the advanced total water back wholly as vapour and so never gives
    # the host the liquid the closure's own PDF diagnosed -- the host then
    # takes cloud FRACTION from CLUBB and cloud WATER from a tracer CLUBB never
    # wrote.  Requires turbulence='clubb' and the prognostic path, plus a
    # condensate tracer to write into; the MPAS lane is the only one wired to
    # route the liquid tendency, and the others refuse rather than drop it.
    # Turning this on MOVES water between two host tracers and changes the
    # cloud radiative state, so it is a prognostic change, not a diagnostic one.
    clubb_liquid_partition: bool = False
    # CLUBB's upper domain limit [Pa] (CAM ``trop_cloud_top_press``): the
    # scheme's mixing is tapered to zero above this pressure.  None (default)
    # keeps the scheme's own default (CLUBBConfig: CAM6's 100 Pa).
    clubb_trop_cloud_top_press: float | None = None
    # Moisture-only multiplier on CLUBB's q_v eddy diffusivity at the faces
    # whose sigma lies in ``clubb_q_flux_scale_sigma_band`` (cloud-base mixing
    # probe, 2026-09-20).  None (default) keeps the scheme's own 1.0,
    # byte-identical.  Diagnostic CLUBB only.
    clubb_q_flux_scale: float | None = None
    clubb_q_flux_scale_sigma_band: tuple[float, float] | None = None
    # Opt-in convective (cumulus) cloud-fraction source (Slingo-1987-inspired surrogate).  The
    # RH-based stratiform cloud schemes give ~0 cloud where an adjustment
    # convection scheme (sbm) holds the column subsaturated, so the convecting
    # tropics radiate surface LW to space (~4.5 K coupled cold bias).  When
    # True, the convective precip rate drives a bounded cumulus cover in the
    # cloud diagnosis (see CloudConfig.convective_cloud).  Default False =>
    # byte-identical to the validated stratiform-only path.
    convective_cloud: bool = False
    # Optional cloud-tuning overrides for the diagnostic stratiform/convective
    # cloud (None => CloudConfig defaults => byte-identical).  Exposed so a
    # coupled run can trade SW (planetary albedo) vs LW (greenhouse / surface
    # LW_down) without editing CloudConfig in source:
    #   cloud_rh_crit        — Sundqvist critical RH; HIGHER => less stratiform
    #                          cloud (lower albedo).  Bounds (0.5, 0.99).
    #   cloud_q_c_diagnostic — diagnostic in-cloud condensate [kg/kg]; LOWER =>
    #                          optically THINNER cloud (lower albedo, still
    #                          LW-active).  Bounds (1e-6, 1e-3) — the lower end
    #                          was widened from 5e-5; see validate_strict.
    #   cloud_conv_cloud_max — convective (Slingo-1987-inspired surrogate) cover cap.  Bounds (0.1, 1.0).
    #   cloud_conv_cloud_condensate — convective anvil in-cloud condensate
    #                          [kg/kg]; LOWER => optically THINNER / more realistic
    #                          anvil (lower albedo, still LW-active).  Bounds
    #                          (1e-5, 1e-3).
    # These are the SW/LW knob for the coare3 moisture-driven albedo overshoot.
    cloud_rh_crit: float | None = None
    cloud_q_c_diagnostic: float | None = None
    # Cahalan (1994) horizontal-inhomogeneity factor chi on the radiative cloud
    # water path (plane-parallel albedo bias); LOWER => thinner optics => lower
    # albedo. None => CloudConfig default 1.0 (homogeneous, no change).
    cloud_inhomogeneity_factor: float | None = None
    # Sub-grid cloud-optics inhomogeneity scheme: "constant" (Cahalan scalar,
    # legacy/byte-identical) or "two_region" (ecRad McICA gamma scaling per
    # max_random subcolumn cell). cloud_fsd = fractional
    # std-dev of in-cloud water for two_region (Shonk-Hogan ~0.75).
    cloud_optics_inhomogeneity: str = "constant"
    cloud_fsd: float | None = None
    # Partial-cloud-COVER optics: "none" (legacy/byte-identical) or
    # "two_column".  The solver has no McICA/overlap and sees ONE
    # homogeneous column at the grid-mean path, i.e. R(cf*tau_ic); the
    # independent-column answer cf*R(tau_ic)+(1-cf)*R(0) is DARKER because R
    # is concave.  "two_column" applies the exact inversion of that identity.
    cloud_partial_coverage_optics: str = "none"
    # VERTICAL overlap optics: "none" (legacy/byte-identical) or
    # "max_random" (n_sub deterministic maximum-random-overlap subcolumns,
    # measured -30% cloud albedo and +18 W/m2 OLR vs a Monte-Carlo
    # reference; costs n_sub x the radiation time) or "mcica" (CAM6: one
    # such subcolumn per g-point, a single solve). MUTUALLY EXCLUSIVE with
    # cloud_partial_coverage_optics="two_column" -- both correct partial
    # coverage, so enabling both double-discounts the cloud.
    cloud_vertical_overlap_optics: str = "none"
    cloud_n_subcolumns: int = 8
    # Saturation curve for the cloud-fraction RH (CloudConfig.saturation_scheme):
    # "mixed_phase" (DEFAULT since 2026-09-17: RH against the
    # ice-fraction-blended liquid/ice curve, IFS alpha(T) convention — so
    # ice-saturated TTL/anvil/POLAR air reads RH ~1 and the RH cloud schemes see
    # the cirrus the model already carries, #1521) or "liquid" (legacy, liquid
    # Tetens saturation at all T; byte-identical reproduction of pre-2026-09-17
    # runs only).
    #
    # Why the default moved, and it is a defect report rather than a preference:
    # cover is zero below rh_crit (0.85 in production) and "liquid" measured RH
    # against the LIQUID curve at every temperature.  At 230 K and 900 hPa,
    # ice-saturated air has RH_liquid = 0.662, so reaching 0.85 needs ~28 % ice
    # SUPERsaturation — Arctic cloud was arithmetically impossible, and the
    # measured February cover north of 80N was 0.0 % against 35-40 % observed.
    # Zero cover then also removes EXPLICIT ice condensate from the radiative
    # subcolumns, so the model's own cirrus was radiatively invisible there.
    cloud_saturation_scheme: str = "mixed_phase"
    # Radiative effective radii (CloudConfig.r_eff_scheme): "repo" (default,
    # unchanged) or "icon_nwp" (ICON mo_reff_main, icalc_reff 1/2);
    # cloud_icon_reff_hard_limit selects ICON's hard switches.
    cloud_r_eff_scheme: str = "repo"
    cloud_icon_reff_hard_limit: bool = False
    #   cloud_p_xr / cloud_alpha_xr — Xu-Randall cloud-fraction sensitivity
    #   knobs; HIGHER p_xr / LOWER alpha_xr => fraction stays fractional as
    #   moisture rises (flattens the overcast runaway).
    cloud_p_xr: float | None = None
    cloud_alpha_xr: float | None = None
    # Condensate-aware cover floor cf >= q_cond/(q_cond + q_ref) [kg/kg] for the
    # RH-diagnosed schemes (CloudConfig.cover_condensate_q_ref).  None => scheme
    # default (0.0 = off).  Paired-arm lever for the invisible-ice defect.
    cloud_cover_condensate_q_ref: float | None = None
    # CAM6 ice-stratus fraction aist ramp (cldfrc2m.F90:846-856; namelist
    # cldfrc2m_rhmini/rhmaxi/rhminis/rhmaxis, CLUBB defaults 0.80/1.0/1.0/1.0)
    # for cloud_scheme='cam6_clubb': radiation cloud cover and the in-cloud
    # warm-rain ast.  None => CloudConfig default (the CAM6 CLUBB values).
    cloud_cam6_rhmini: float | None = None
    cloud_cam6_rhmaxi: float | None = None
    cloud_cam6_rhminis: float | None = None
    cloud_cam6_rhmaxis: float | None = None
    # CAM6 cldfrc2m_do_subgrid_growth (CloudConfig.cam6_do_subgrid_growth):
    # MG2's sub-grid saturation factor qsatfac (cldfrc2m.F90:1116-1117,
    # micro_mg2_0.F90:880, 922-927); .true. in the cam6 namelist defaults.
    # False = qsfm = 1 (upstream legoESM choice bc696df77e).
    cloud_cam6_do_subgrid_growth: bool = False
    # CAM6 convective water in the radiation (CloudConfig.cam6_conv_water_in_rad;
    # conv_water.F90 conv_water_4rad, cam6 namelist conv_water_in_rad = 1 and
    # conv_water_frac_limit = 0.01).  0 (default) = off, the stratiform water
    # alone.  cloud_scheme='cam6_clubb' only.  None frac_limit => 0.01.
    cloud_cam6_conv_water_in_rad: int = 0
    cloud_cam6_conv_water_frac_limit: float | None = None
    # CAM6 snow in the radiation (CloudConfig.cam6_snow_in_rad): the snow
    # fraction cldfsnow, in-cloud snow path and MG2 snow diameter, through the
    # Mitchell ice optics, combined with the cloud by fraction under McICA.
    # Needs cloud_scheme='cam6_clubb', cloud_vertical_overlap_optics='mcica'
    # and the path of CESM inputdata atm/cam/physprops/iceoptics_c080917.nc.
    cloud_cam6_snow_in_rad: bool = False
    cloud_cam6_snow_optics_file: str = ""
    # Radiation droplet number under specified droplets
    # (CloudConfig.cam6_rad_specified_nc): MG2's Nc_0 in cloud, as CAM6 does
    # with micro_mg_nccons, instead of the N_c tracer that ZM detrainment
    # feeds and nothing removes.  Needs cloud_scheme='cam6_clubb', Morrison
    # with morrison_prognostic_droplet_number=False and aerosol_ccn off.
    cloud_cam6_rad_specified_nc: bool = False
    # Radiation radii under the PROGNOSTIC droplet number
    # (CloudConfig.cam6_rad_prognostic_nc): CAM6's REL and effi from the
    # grid-mean N_c in cloud over max(ast, mincld), and its fixed convective
    # sizes where the stratiform cover is below 1e-4.  Needs cloud_scheme=
    # 'cam6_clubb', Morrison with morrison_prognostic_droplet_number=True and
    # aerosol_ccn off.  False = the older M2005/Martin radius, as before.
    cloud_cam6_rad_prognostic_nc: bool = False
    # RULE 5 width (ln space) of the CAM6 convective-water and snow-in-radiation
    # thresholds (CloudConfig.cam6_rad_gate_log_width); None => 0.01, 0 = CAM6's
    # hard switches.
    cloud_cam6_rad_gate_log_width: float | None = None
    # Polar-cap radiative cloud floor (CloudConfig.cap_floor_*): an attribution
    # lever for the 2026-09 Arctic self-isolation A/B, radiation-only, MPAS /
    # spectral standalone radiation path only (the FV pipeline refuses it).
    # Off in production; None on the floats => CloudConfig defaults.
    cloud_cap_floor_on: bool = False
    cloud_cap_floor_lat_deg: float | None = None
    cloud_cap_floor_p_max_pa: float | None = None
    cloud_cap_floor_cf: float | None = None
    cloud_cap_floor_q_c: float | None = None
    # Snow grain-growth activation temperature [K] (BATS ~5000): the snow-age
    # clock accumulates dt*exp(A*(1/T_freeze - 1/T_snow)) so cold dry snow keeps
    # its fresh albedo. None => LandAlbedoConfig default (5000 K, BATS;
    # 0.0 selects the calendar clock).
    snow_age_activation_K: float | None = None
    # Snow-albedo age e-folding time [days].  None => the calibration's value
    # (3.674 d under land_calibrated_physics, 11.64 d otherwise).
    # WHY THIS IS A KNOB AT ALL: measured 2026-09-11 on the production AMIP,
    # every snow-covered polar cell sat at the fully-aged albedo 0.521 against
    # an observed 0.70 (Arctic tundra) to 0.82 (Antarctic plateau), because a
    # 3.7-day clock darkens anything older than a few weeks regardless of how
    # cold it is.  Turning on the temperature dependence alone does NOT fix it:
    # an arm at the BATS activation of 5000 K slowed the clock by only 5-12% in
    # ten days and left the albedo unchanged at 0.521.  The e-folding time is
    # the binding parameter, and it was previously a hardcoded calibrated
    # constant no run could select.  NOTE the calibration fitted 3.674 d with
    # the temperature dependence OFF, so the two should eventually be refitted
    # together; an arm moving this alone trades against that land-surface
    # temperature calibration and must be scored on both.
    # DEFAULT 150 d (user 2026-09-15) once the canopy's absorbed shortwave and
    # the exported albedo were reconciled: measured on a 30-day pair together
    # with albedo_ice 0.80, polar clear-sky reflected SW bias -15.7 -> -2.7
    # W/m2. None restores the calibration's 3.674 d.
    land_snow_tau_days: float | None = 150.0
    # Marine-Sc albedo lever: blend strength [0,1] toward diagnostic-CLUBB cf in
    # the BL when --use-clubb-cloud-fraction is on (1.0 = full replacement, which
    # drove a real-SST surface-heating runaway; ~0.3-0.5 is gentler + stable).
    # None => CloudConfig default (1.0).
    cloud_clubb_cf_override_strength: float | None = None
    # Marine-Sc lever cloud-collapse floor [0,1]: minimum BL cloud the override
    # may leave (breaks the cloud-temperature runaway that full reduction caused).
    # None => CloudConfig default (0.0 = no floor).
    cloud_clubb_cf_override_floor: float | None = None
    cloud_conv_cloud_max: float | None = None
    cloud_conv_cloud_condensate: float | None = None
    # Diagnostic in-cloud condensate vertical structure for the stratiform
    # radiative floor (CloudConfig.diagnostic_condensate_scheme):
    #   "constant"  — flat q_c_diagnostic at every cloudy level (validated
    #                 default; byte-identical to the legacy floor).
    #   "adiabatic" — depth-scaled adiabatic in-cloud LWC (dims THIN warm
    #                 marine stratocumulus while deep clouds stay at the cap),
    #                 the source-side marine-BL albedo fix.  cloud_adiabatic_lwc_rate
    #                 [kg/kg/m] is the LWC growth per metre of cloudy depth
    #                 (None => CloudConfig default 1.5e-6 ~ 1.5 g/kg per km).
    cloud_diagnostic_condensate_scheme: str = "constant"
    cloud_adiabatic_lwc_rate: float | None = None
    microphysics: str = "none"
    # Number of microphysics sub-steps inside one dynamics step.  Morrison's
    # double-moment product terms (q_c·q_r, q_i·q_c) run away at the
    # ~600s dynamics step; 10 sub-steps (60s each) keep it bounded.
    # Sundqvist / Kessler stay at 1 (no behaviour change).
    micro_substeps: int = 1
    # Aerosol-CCN coupling: diagnose the specified cloud-droplet number
    # from the prescribed aerosol optical depth (Andreae 2009 AOT–CCN
    # inversion) instead of the scheme's constant Nc_0.  Requires
    # aerosol_forcing="external" and a specified-Nc double-moment
    # microphysics (morrison); validated in build_physics_pipeline.
    nc_from_aerosol: bool = False
    # Sub-grid in-cloud warm-rain closure (#613): evaluate the non-linear
    # Morrison KK2000 autoconversion/accretion on in-cloud q_c (q_c / cloud
    # fraction), then scale back — recovers the drizzle that grid-mean rates
    # under-produce in partly-filled boxes at coarse resolution (raises precip
    # AND drains suspended cloud water -> lower LWP).  Morrison only; validated
    # in build_physics_pipeline.
    subgrid_autoconversion: bool = False

    # Sub-grid in-cloud autoconversion/accretion (Morrison & Gettelman 2008):
    # evaluate warm-rain rates on in-cloud q_c/cf and scale by cf so the
    # non-linear KK2000 rate is not under-fed by the grid-mean.  Requires
    # morrison microphysics.  Physics-fidelity correction (no tunable knob).
    subgrid_autoconversion: bool = False

    # Hard (iterated) saturation-adjustment guard, carried by EVERY guarded
    # scheme (microphysics/config.HARD_SAT_GUARD_SCHEMES: the five bulk
    # warm-rain ones plus sundqvist and ml_emulator): where q_v exceeds the
    # scheme's hard_sat_adjust_threshold * q_sat, an iterated saturation
    # adjustment drains q_v ONTO the liquid saturation curve (conserving
    # c_pd*T + L_v*q_v exactly), rate-limited to hard_sat_max_heating_K per step,
    # removing local super-saturation pools the smooth sigmoid path cannot.
    # PLACEMENT differs by dycore path (the integration trial showed placement is
    # load-bearing): on the SPECTRAL/COUPLED path it is applied IN-SCHEME
    # (threaded onto the per-scheme micro config via
    # apply_microphysics_experiment_flags); on the MPAS path it is applied
    # POST-STEP in model_driver._run_column, on the final state after the dycore's
    # vertical vapour transport -- the in-scheme placement cannot correct the
    # per-step transport spike within the dt window (it detonated at day 24),
    # while the post-step correction is the proven-stable intervention.  The
    # float trigger + heating cap default to the per-scheme __param_spec__
    # values (1.1, 5 K -- matching the validated configuration) and are
    # overridable via the flat scalars below (threaded through
    # apply_microphysics_experiment_flags on BOTH placement paths; routed for
    # --params via _ATM_SCALAR_PARAM_MAP -- the 2026-07-23 day-137 summer-
    # regime tuning need).  Default OFF => the moist path is byte-identical to
    # the smooth-only scheme.
    hard_saturation_adjustment: bool = False
    # Optional overrides of the hard-saturation-adjustment trigger + per-step
    # heating cap (None = per-scheme __param_spec__ defaults).  Setting either
    # without hard_saturation_adjustment=True is refused (silently-inert
    # configuration); bounds follow the scheme __param_spec__.
    hard_sat_adjust_threshold: float | None = None   # RH trigger, q_v > thr*q_sat
    hard_sat_max_heating_K: float | None = None      # per-step latent-heating cap [K]
    # Mixed-phase (ice-curve) drain: gate + land on the w(T)-blended
    # liquid/ice saturation curve with the blended latent heat below
    # freezing, and route cold condensate to cloud ice.  The liquid-only
    # drain leaves permanent ~60% ice-supersaturation at TTL temperatures —
    # the 20x-ERA5 TTL vapour bias (+17.8 K warm bias at 100 hPa) of the
    # first ClimateEval scorecard.  Requires hard_saturation_adjustment.
    hard_sat_ice_curve: bool = False
    # Homogeneous (Koop 2000 / Ren-MacKenzie 2005) cirrus ice nucleation in
    # Morrison.  The scheme's M2005 deposition needs PRE-EXISTING ice to
    # consume supersaturation, so with this off nothing caps RH_ice in
    # ice-free cirrus air: the century reached RH_ice = 288% at 228 K /
    # 222 hPa in mid-latitude storm tracks (2026-07-25 autopsy), which the
    # rate-limited drain then could not remove -> detonation.  Enabling it
    # adds the supersaturation-gated ice-NUMBER source that pins RH_ice near
    # S_hom ~ 1.45-1.6, i.e. treats the CAUSE rather than the symptom.
    # Morrison only; default OFF = byte-identical.
    homogeneous_ice_nucleation: bool = False

    # Convective in-updraft precipitation efficiency [0,1] (Tiedtke 1989 in-
    # updraft precipitation).  A value >0 diverts that fraction of the
    # convective condensate to rain (sediments via microphysics, invisible to
    # radiation) instead of detraining it all as suspended cloud.  Observed
    # deep-convective CPE ~0.5-0.9.  Supported by Tiedtke and Bechtold (threaded
    # in _resolve_convection).  SENTINEL: ``None`` (default) = use each scheme's
    # OWN default (Tiedtke 0.0 = legacy no-split; Bechtold 0.7 = ON, the #929
    # anvil-drain fix); an EXPLICIT value overrides it (0.0 forces the legacy
    # detrain-all path, dq_r None).  ``None`` distinguishes "unset" from an
    # explicit 0.0 so Bechtold's ON-by-default is not silently disabled.
    convective_precip_efficiency: float | None = None
    # Convective precip-split scheme (Bechtold / Tiedtke): "constant" uses the
    # fixed convective_precip_efficiency above; "autoconversion" derives the
    # precip fraction PHYSICALLY from the plume updraft cloud water (Sundqvist
    # 1978, convective_autoconversion_split), threaded to conv_config in
    # physics_pipeline; the scheme body raises on an unknown value.
    convective_precip_split: str = "constant"
    # True: the in-updraught convective rain surviving the scheme's own sub-cloud
    # evaporation leaves the column as surface precipitation (IFS); False: it is
    # handed to the microphysics rain tracer, which re-evaporated it at grid-mean
    # humidity (4.1 kg/m2/day below 700 hPa in the tropics).  DEFAULT True
    # (user 2026-09-16, with the cloud-cover threshold re-tuned on the drier
    # column): 30-day pair tropical-ocean prw -9 kg/m2, evaporation +4 %.
    convective_rain_to_surface: bool = True
    autoconv_q_c_crit: float = 5.0e-4   # [kg/kg] Sundqvist critical updraft cloud water
    autoconv_pe_max: float = 0.9        # [1] ceiling on the emergent precip fraction

    # Convection / Turbulence / GWD
    convection: str = "sbm"            # sbm, dca, kuo, mass_flux, edmf, zhang_mcfarlane, none
    turbulence: str = "none"           # smagorinsky, louis, tke, none
    # Surface-layer bulk-flux algorithm (SurfaceLayerConfig.bulk_scheme):
    # "constant" (neutral coefficients; DEFAULT, byte-identical) | "coare3" |
    # "large_yeager".  The constant scheme has NO convective-gustiness term, so
    # evaporation over a calm, convectively-unstable warm tropical ocean is
    # anemic (cold/dry surface-air bias).  The stability-dependent MOST schemes
    # add the free-convection velocity scale w*.  For interface energy
    # consistency the coupler ocean tile (CouplerConfig.bulk_scheme) MUST use the
    # same scheme — run_coupled wires both together.
    surface_bulk_scheme: str = "constant"
    # COARE 3.0 convective-gustiness BL depth z_i [m] for the MOST surface
    # fluxes (coare3/large_yeager): 0/None = off (byte-identical), ~600 = enable
    # the w* free-convection gust that lets a calm warm ocean evaporate
    # (the persistent tropical hfls<<Earth / R_TOA imbalance lever).  Threaded
    # into the atmosphere SurfaceLayerConfig + the slab SimpleOceanConfig.
    surface_gustiness_zi: float | None = None
    # Ocean surface-layer corrections (MPAS lane; both default off pending a
    # user decision): tell the MOST solver the lowest level's real height, and
    # use sea-water saturation at the surface pressure for the ocean q_sfc.
    # None = leave whatever the scheme config already carries (so a caller
    # who set it directly is not clobbered); True/False force it.  The AMIP
    # driver's own default is True -- see run_amip -- which is what makes the
    # correction the production default without this field silently
    # overruling an explicit scheme-level choice.
    surface_z_ref_model_level: bool | None = None
    # None = apply the sea-water surface humidity on every lane that can
    # honour it (today: MPAS, the only turbulence bridge carrying an ocean
    # fraction).  Explicit True on a lane that cannot is an error rather than
    # a silent no-op; explicit False reproduces the pre-2026-09-20 behaviour,
    # in which the atmosphere evaporated fresh water while the coupler's own
    # ocean tile evaporated sea water.
    surface_ocean_q_sfc_saline: bool | None = None
    # Thermodynamic constants set for the MOST surface fluxes (#762):
    # "legoesm" (default, byte-identical) = constant L_v / dry c_pd;
    # "aerobulk" = NEMO/AeroBulk/COARE parity (SST-dependent L_vap(T_sfc),
    # moist cp_air(q_atm)) — up to ~3 % LH at warm SST.  Threaded into the
    # atmosphere SurfaceLayerConfig (run_coupled additionally wires the slab
    # SimpleOceanConfig + coupler ocean tile to the same convention).
    surface_thermo_convention: str = "legoesm"
    # Stable-regime (zeta>0) MOST similarity functions for the MOST-family
    # surface bulk schemes.  Threaded into BOTH the atmosphere
    # SurfaceLayerConfig and the coupler ocean tile (CouplerConfig) by
    # run_coupled so the two sides of the interface always use the SAME
    # stable functions ("dyer1974" default = byte-identical: -5*zeta on the
    # constant/most/large_yeager Businger-Dyer path, and the COARE-native
    # stable form on coare3 — itself BH91 with rounded constants, so on
    # coare3 selecting "beljaars_holtslag1991" is a rounding-level change and
    # the genuinely different SBL tails are "grachev2007_sheba"/"gryanik2020";
    # see bulk_flux.psi_m_coare).
    surface_stability_scheme: str = "dyer1974"
    # Tiled (mosaic) surface fluxes: when True, the atmosphere surface
    # turbulent flux is computed SEPARATELY per surface tile and area-weighted
    # — ``surface_bulk_scheme`` (e.g. coare3) runs on the OCEAN tile, the
    # fixed-roughness land Monin-Obukhov scheme ("most", roughness
    # ``surface_z0_land``) runs on the LAND tile, and sea ice uses constant
    # coefficients — instead of applying one scheme to the blended surface
    # temperature (which runs the ocean air-sea scheme over land: the bm_v3
    # land-tile energy blowup).  Requires an active land tile + the louis
    # turbulence scheme (the only kernel that accepts the injected tiled flux).
    surface_tiled: bool = False
    surface_z0_land: float = 0.1       # land roughness length [m] for the tiled land MOST scheme
    # Prognostic soil-water bucket (Manabe 1969) for the slab-land tile: the
    # land evaporation efficiency beta = beta_min + (1-beta_min)*W/W_max
    # limits land latent heat by soil wetness (no longer a saturated swamp
    # everywhere).  Requires an active land tile.  ``w_land`` (soil water,
    # restart-persisted) advances from precip (source) and beta-limited land
    # evaporation (sink) with overflow runoff.  Same beta ramp as
    # legoesm.land.slab_land.  Off → byte-identical saturated-surface path.
    land_soil_bucket: bool = False
    land_bucket_w_max: float = 150.0      # soil-water bucket capacity [kg/m^2]
    land_beta_min: float = 0.1            # min moisture availability (dry soil)
    land_bucket_w_init_frac: float = 0.5  # initial soil water as fraction of W_max
    # Bucket runoff partition: Green-Ampt infiltration excess (Hortonian) +
    # saturation excess (Dunne).  Shared with legoesm.land.slab_land.
    land_K_infiltration: float = 1.0e-5     # saturated infiltration capacity K_s [m/s]
    land_infil_suction_boost: float = 2.0   # Green-Ampt suction enhancement psi_f/L_f [-]
    land_infiltration_excess: bool = True   # enable Hortonian infiltration-excess runoff
    # Route the soil-water availability through the SHARED land Jarvis (1976)
    # stomatal model (legoesm.land.stomata) instead of the bare bucket
    # ramp: beta = min(beta_soil, beta_canopy), the canopy term closing
    # stomata in low light / high VPD.  Requires land_soil_bucket (which
    # supplies beta_soil).  Off → soil-only bucket beta (byte-identical).
    land_stomatal_beta: bool = False
    # Global maximum stomatal (canopy) conductance [mol/m2/s] for the Jarvis /
    # Farquhar land stomata (StomataConfig.gs_max).  This is the calibration knob
    # for land evapotranspiration: gs = gs_max * f(PAR) * f(T) * f(VPD) * f(soil),
    # so lowering it raises canopy resistance and pulls land ET below potential.
    # Only Vc_max25 / g1 are PFT-overridden, so gs_max stays a clean *global*
    # lever (issue #730: the multilayer land over-transpires at potential because
    # the free-drainage equilibrium sits at field capacity where beta_root=1 with
    # no canopy resistance).  Default 0.3 matches StomataConfig.gs_max (byte-
    # identical when unchanged); only active when land_stomatal_beta=True.
    land_gs_max: float = 0.3
    # Multilayer-land surface scheme (#730). "simple_seb" (default) = bulk SEB
    # with the beta_soil moisture path; "two_leaf" = DifferBESS two-leaf canopy
    # energy balance (Kelvin h_r bare-soil evap + two-leaf stomatal transpiration),
    # which holds land ET below potential and breaks the over-evaporation wet loop
    # that the SimpleSEB beta_soil path (=1 at field capacity, no canopy resistance)
    # produces. Only affects use_multilayer_land runs.
    # DEFAULT: the two-leaf canopy.  It reads per-PFT CANOPY parameters, which
    # the driver now builds through the same routine the offline LMIP
    # simulations use; a canopy run without that surfdata is refused rather than
    # quietly given generic constants.
    #
    # "simple_seb" is ACADEMIC ONLY: measured on a well-watered column it
    # evaporates at potential with stomata off, and with them on its humidity
    # gradient SELF-EXTINGUISHES — the throttle warms the surface, saturation
    # rises, the throttle shrinks it back, and evaporation stops (2 W/m2 over
    # bare soil, surface 8-12 K hot).
    land_surface_scheme: str = "two_leaf"
    # Initial multilayer soil water as a fraction of saturation (theta_init =
    # frac * theta_sat) for the cold-start (#730). Default 0.5 is byte-identical to
    # the init_multilayer_land_state default. The multilayer over-evaporation wet
    # loop is precip-recycling-driven (land P ~= land ET), so a DRIER start (e.g.
    # 0.25) can tip the land into the slab-like dry attractor (less ET -> less low
    # cloud -> warmer land) instead of the cold-cloudy wet attractor. Only affects
    # use_multilayer_land runs.
    land_soil_moisture_init_frac: float = 0.5
    # Iteration cap of the two-leaf canopy energy-balance solver
    # (CanopyConfig.max_iters; its own default is 60).  The cap BINDS every
    # step in production (columns at LAI->0 never converge; the vmapped
    # while_loop runs to the slowest column), so it is the land step's cost:
    # ~95 % of a CAM6 step on every lane (measured 2026-10-04).  Only read
    # for land_surface_scheme='two_leaf'.
    land_canopy_max_iters: int = 60
    # HOW the multilayer soil is seeded at a cold start.
    #
    #   "aridity" (default, unchanged) — from the initial atmosphere's
    #       near-surface relative humidity, mapped into the plant-available
    #       range: theta = theta_wp + RH*(theta_fc - theta_wp).  Arid columns
    #       start near wilting, which is what stops a desert cold-start
    #       evaporation runaway (#730).  NOTE this caps the start at FIELD
    #       CAPACITY and makes ``land_soil_moisture_init_frac`` INERT — that
    #       field was only ever a fallback for an initial state carrying no
    #       humidity, which a real AMIP run never has (measured 2026-08-19: two
    #       arms differing only in the fraction were byte-identical).
    #
    #   "saturation_fraction" — theta = land_soil_moisture_init_frac * theta_sat,
    #       so the fraction becomes a real control and the soil can start ABOVE
    #       field capacity, up to near saturation.  Use it to keep a run out of
    #       the dry-soil attractor, where low soil water suppresses evaporation,
    #       which dries the boundary layer, which suppresses evaporation further.
    #       The trade is the runaway the aridity seed exists to prevent, so a
    #       wet start wants watching over the first week rather than trusting.
    land_soil_init: str = "aridity"
    # Prognostic snow + snow-albedo feedback on the AMIP slab-land tile: snow
    # water (SWE) accumulates from snowfall and melts (degree-day), brightening
    # the land albedo (snow ~0.5-0.8 vs vegetation ~0.15) — the positive
    # snow-albedo feedback SOTA AMIP land has.  Requires an active land tile.
    # Off (default) ⇒ static vegetation albedo (byte-identical legacy path).
    snow_albedo_feedback: bool = False
    gravity_wave_drag: str = "none"    # rayleigh, lindzen, mcfarlane, hines, prognostic_spectral, e3sm_cam, ml_emulator, ifs_wms, icon_wms, none

    # Conservation
    fix_moisture: bool = False
    # Issue #323: the physics tracer update's vapour floor also books the
    # latent heat of each cell's vapour change, so c_pd*T + L_v*q_v is
    # unchanged per cell (opt-in for the kessler+sbm wind blow-up).
    # LANE-DEPENDENT (review 2026-10-10 F10): on the cube / lat-lon pipeline
    # lanes (per-step, compiled, tiled, SPMD, training segments) the floor is
    # the same column-conserving vapour borrow as with False, plus that T
    # correction (core.conservation.energy_consistent_moisture_floor); it
    # creates water only in net-negative columns, like the borrow.  In the
    # dycores' own positivity stage (MPAS, cube C-D, lat-lon C-grid) the key
    # matters only with mpas_conservative_tracer_clamp=False, where the hard
    # floor ADDS the clipped water (announced at dycore build); with the
    # default borrow it is ignored there.
    energy_consistent_moisture_clip: bool = False
    # Resolved-wind moisture advection (issue #771): attach q_v/q_c/q_r/q_i/
    # q_s/q_g (+ the per-mass ice number N_i) to the dycore state each step so
    # the primitive-equation step advects them.  Without it, cube moisture is
    # COLUMN-LOCKED (physics tendencies + hyperdiffusion smoothing only) — the
    # wet-drift / day-150 blowup family.  Effective on cubed_sphere with the
    # cdgrid PE dycore (incl. the ``centered``/``finite_volume`` aliases that
    # resolve to cdgrid); other combos log a notice and keep the legacy path.
    #
    # OPT-IN / EXPERIMENTAL (default off => bit-identical): the transport is
    # ADVECTIVE form -(u·∇q), NOT flux form, so it does not discretely conserve
    # column/global water ∫ q·δp·dA under divergent flow — it drifts (pair with
    # ``fix_moisture_hydrostatic`` / ``energy_consistent_moisture_clip`` to
    # close the budget).  The per-VOLUME droplet/rain number densities N_c/N_r
    # are intentionally NOT advected here (a per-volume number is not a mass
    # mixing ratio; density-aware number transport is future work), so a
    # double-moment opt-in run advects the masses but leaves N_c/N_r
    # column-locked.  A flux-form mass-conserving tracer path is the follow-up.
    moisture_advection: bool = False

    # Topography
    topography: str = "flat"
    topo_smoothing: int = 4
    # Optional land-sea-mask NetCDF (CMIP6 sftlf / ERA5 lsm).  When set,
    # the land fraction is taken from this file and the slab-land tile
    # is activated; empty → ocean-only surface.
    land_mask_path: str = ""
    # One geography file (legoesm.grids.geography) for terrain, land fraction,
    # barriers and the land surface map; replaces topography / land_mask_path /
    # surfdata_path / clm_surfdata_path.  geography_regrid ("legacy" = the
    # topography + land-mask path bitwise, "binned") is required with it.
    geography: str = ""
    geography_regrid: str = ""
    geography_barrier_width_cells: int = 1
    # Where the column land fraction comes from, for the land model AND the
    # physics alike (one coastline; user 2026-10-28, R3/R5/R6):
    #   "topography" -- the terrain / land_mask_path above (every lane so far);
    #   "era5"       -- the ERA5 land-sea mask from land_fraction_era5_zarr
    #                   (required, no default); lat-lon grids only;
    #   "zero"       -- an all-ocean column set, chosen explicitly; lat-lon only.
    land_fraction_source: str = "topography"
    land_fraction_era5_zarr: str = ""
    # Optional land-surface-albedo NetCDF (e.g. ICON-extpar ALB on a
    # regular lat-lon grid).  When set AND ``land_mask_path`` is set, the
    # static land albedo field replaces the latitude-band fallback used
    # in ``ModelDriver._create_physics``.  ``albedo_land_month`` (1-12)
    # picks a single month from a monthly climatology; 0 → annual mean.
    albedo_land_path: str = ""
    albedo_land_month: int = 0
    # Optional subgrid orographic stddev NetCDF (ICON-extpar ``SSO_STDH`` on a
    # regular lat-lon grid, e.g. ``extpar_sso_latlon_0p25deg.nc``).  When set
    # AND an orographic GWD scheme (``mcfarlane`` / ``lindzen``) is active, the
    # per-column launch height ``h_topo`` is taken from this field (real
    # mountains, ~0 over ocean) instead of the scalar ``McFarlaneConfig.h_topo``
    # = 500 m everywhere.  Empty → scalar fallback (legacy behaviour).
    subgrid_orography_path: str = ""
    tofd_beljaars: bool = False
    tofd_sgh30_path: str = ""
    tofd_sgh30_sha256: str = ""
    tofd: TOFDParameters = TOFDParameters()
    # Slab-land surface-energy-balance knobs.  Only relevant when the
    # land tile is active (``land_mask_path`` set).
    #   C_land           : effective heat capacity [J/m^2/K]
    #   emissivity_land  : LW emissivity
    C_land: float = 2.0e5
    emissivity_land: float = constants.emissivity_land

    # Multilayer land surface (Phase L1).  When True, replaces the slab
    # _step_slab_land call with step_multilayer_land from legoesm.land,
    # which carries a prognostic (T_soil, theta_soil, psi_soil, snow)
    # state per column.  Requires land_mask_path to also be set.  The
    # slab knobs (C_land, emissivity_land) become unused and
    # the multilayer config below takes over.
    use_multilayer_land: bool = False
    # ML/AIMIP training entry points only: lets full physics (multilayer land)
    # run on the compiled pipeline, which production refuses.  Not a run_amip
    # argument, so no deck can set it.
    ml_pipeline: bool = False
    # PRESCRIBED LAND SURFACE (atmosphere-only AMIP, MPAS lane): instead of a
    # land model, a monthly climatology file (legoesm.forcing.prescribed_land;
    # built by scripts/data/build_era5_prescribed_land.py) hands the
    # atmosphere the land surface through the multilayer land's own hand-off
    # channels, blended over the land fraction.  Explicit selection, OFF by
    # default; it REPLACES the land tile (use_multilayer_land and
    # slab_land_active must be off) -- it is not what "no land model" means.
    #   "off"       (default): no prescribed land; every path unchanged.
    #   "ts":        land skin temperature only; the atmosphere's bulk law
    #                computes the land fluxes against it (land humidity from
    #                the static land_beta).
    #   "ts_lh":     skin temperature + the file's LATENT heat (and its water,
    #                hfls / phase-aware latent heat at ts); sensible heat from the bulk law against
    #                the prescribed skin.
    #   "ts_fluxes": skin temperature + the file's sensible AND latent heat
    #                (the campaign configuration).
    # The file's albedo, when it carries one, replaces the land albedo in
    # every mode.  Fluxes positive UPWARD (into the atmosphere).
    land_prescribed_channels: str = "off"
    # The climatology file; required (and only read) when the mode is not
    # "off".  A missing file or variable is an error at setup.
    land_prescribed_flux_file: str = ""
    # "ts_fluxes" only: over glacier-dominant columns (glacier_mask of
    # surfdata_path: Antarctica, Greenland) the land SENSIBLE heat is the
    # fixed-roughness land-tile Monin-Obukhov law against the prescribed skin
    # instead of the file's flux (whose downward ~-25 W/m2 over the ice sheets
    # is taken from the lowest air whatever its temperature).  None = no replacement;
    # select True explicitly to replace the file; True outside "ts_fluxes" is refused.  Static mask.
    land_prescribed_ice_sheet_bulk_sensible: bool | None = None
    # Explicit land exchange roughness [m]; no ocean-law fallback.
    land_prescribed_z0_m: float | None = None
    # Numerical smoothing width [K] of inferred surface frozen fraction.
    land_prescribed_phase_width_K: float = 1.0
    # Roughness length [m] of that land-tile law: 0.0024 m = CLM5 snow/glacier
    # momentum roughness (zsno; CLM5 Tech Note sect. 2.5.1).  Read only when
    # the ice-sheet option resolves on.
    land_prescribed_ice_sheet_z0_m: float = 0.0024
    # Prescribed land 'ts_lh' / 'ts_fluxes': the land tile's surface STRESS
    # uses the file's momentum roughness ``z0m`` (ERA5 fsr climatology) in
    # place of the fixed land_prescribed_z0_m.  Momentum only: the tile's heat
    # and moisture keep the fixed value.  False (default) = fixed roughness.
    land_prescribed_z0m_from_file: bool = False
    # Land-tile call interval [s]; 0.0 (default) advances the land every
    # host step (legacy).  A positive value calls the tile every
    # round(land_update_seconds/dt) steps with the atmosphere forcing
    # AVERAGED over the interval (mass/energy of the interval conserved)
    # and the tile's fluxes/skin held in between — the same shape as the
    # hourly radiation cadence.  MPAS multilayer-land lane only.
    land_update_seconds: float = 0.0
    multilayer_n_layers: int = 10        # soil discretization
    multilayer_soil_depth: float = 3.0   # m
    # Soil-water freeze/thaw (latent zero-curtain, SoilThermalConfig
    # .enable_freeze_thaw) in the multilayer land. CLM5 always has it; the
    # land IC spin-up ran with it ON; the land calibration's tables were fitted
    # with it OFF. Library default False = sensible-only (legacy): whether the
    # default should move is an open user decision, so decks set it explicitly.
    land_soil_freeze_thaw: bool = False
    # Multilayer-land snowpack: "bulk" (one SWE reservoir, energy-limited melt at
    # the soil skin — the library default) or "layered" (legoesm.land.snow_column:
    # five equal-mass layers solved implicitly with the soil column, enthalpy
    # phase change, percolation, rain-on-snow).  Whether the library default
    # should move is an open user decision, so decks set it explicitly.
    land_snow_scheme: str = "bulk"
    # Thermal-IR emissivity of snow for the layered pack's surface blend.  The
    # default and legal range are the snow_column parameter spec's (observations:
    # Warren 1982; Hori et al. 2006), so the two doors cannot disagree.
    land_snow_emissivity: float = _SNOW_EMISSIVITY_DEFAULT
    # Frozen-soil ice impedance exponent e (CLM5 e_ice): soil conductivity is
    # multiplied by 10**(-e * ice fraction).  Active only with
    # land_soil_freeze_thaw; 6 = CLM5 (user 2026-09-28), 0 = no impedance.
    land_soil_ice_impedance_exponent: float = 6.0
    # Soil-water numerics of the multilayer land (user 2026-10-14), stated here so
    # the run records it: the air-entry head [m] of the modified van Genuchten
    # retention curve (Vogel et al. 2001; <= 0, 0 = the classic curve).  Default is
    # the land library's.
    land_soil_vg_air_entry_m: float = -0.02
    # Two-leaf canopy (land_surface_scheme="two_leaf"): whether soil-moisture
    # stress also down-regulates the Ball-Berry intercept b0
    # (TwoLeafCanopyConfig.stress_b0). Library default True (both stressed);
    # the FLUXNET-validated EC-site setup uses False. Whether the default should
    # move is an open user decision, so decks set it explicitly.
    land_canopy_stress_b0: bool = True
    # Two-leaf canopy rain interception (MultiLayerLandConfig.interception =
    # InterceptionConfig()): a prognostic canopy water store, throughfall and
    # wet-leaf evaporation. Default off; decks set it explicitly.
    land_canopy_interception: bool = False
    # Trees hide ground snow in the land column albedo: CLM5 two-stream over the
    # snow-buried leaf + stem area of the dominant plant type, applied to the
    # snow increment only (snow-free albedo unchanged), no canopy snow (a
    # bare-branch bound). Two-leaf canopy on the multilayer land only. Off by
    # default pending the A/B (user 2026-10-03).
    land_canopy_snow_masking: bool = False
    # Intercepted canopy snow, CLM5.0 snowveg_flag ON_RAD (MultiLayerLandConfig.
    # canopy_snow = CanopySnowConfig): a prognostic canopy snow store that
    # intercepts snowfall, sheds and unloads it, sublimates and whitens the
    # masked canopy.  Needs land_canopy_snow_masking and the bulk snowpack
    # without the snow thermal node.  Default off.  The three RULE 5 widths
    # (temperature switches [K], relative caps [-], fcansno ramp [-]; 0 =
    # CLM5's hard form) keep CanopySnowConfig's value when None; one legal
    # range: interception.validate_canopy_snow_config.
    land_canopy_snow: bool = False
    land_canopy_snow_temperature_width_K: float | None = None
    land_canopy_snow_relative_width: float | None = None
    land_canopy_snow_fcansno_ramp: float | None = None
    # One-layer snow thermal node (SoilThermalConfig.snow_insulation): the
    # snowpack gets a temperature, ice heat capacity and Jordan (1991)
    # insulation between its surface and the soil, solved with the soil as in
    # CLM5; ice sheets turned into firn by land_ice_sheet_firn_density_kg_m3 are
    # left out.  Off (default) = the heat-free snow bucket.  Opt-in A/B switch
    # (northern-winter cold bias, 2026-10-03); decks set it explicitly.
    land_snow_insulation: bool = False
    # Run the multilayer land tile in EXACTLY the configuration its baked
    # per-PFT tables were calibrated under (the single definition lives in
    # ``legoesm.land.config.calibrated_multilayer_setup``): MOST surface
    # exchange, the SimpleSEB surface scheme, Farquhar stomata on a PRESCRIBED
    # carbon state, and the calibration soil column (8 layers, 3 m, geometric
    # growth 1.5).  Off (default) leaves every existing run's numerics
    # unchanged.
    #
    # Without it the baked canopy conductance (Vc_max25/g1/LCMA) is INERT: the
    # coupled tile took the no-stomata branch of ``compute_effective_beta``, so
    # the tables were deployed under land physics they were never fitted to.
    # Setting ``land_stomatal_beta`` alone does NOT fix that — with no carbon
    # state the same dispatch falls to JARVIS, a different stomatal model.
    # Validation below requires the overlapping config keys to already carry the
    # calibration values, so nothing is silently overridden.
    land_calibrated_physics: bool = False
    # CLM-ML only: derive each column's PFT from the surface map's DOMINANT PFT
    # (argmax of pft_fractions) instead of one pft_clm for all columns -> mixed-PFT
    # heterogeneous columns, compiled at O(#distinct structures) by the group-by-
    # structure canopy scan.  Opt-in (default False = single pft_clm, no change): the
    # dominant-PFT map moves bare/other columns off pft_clm, so a faithful run wants
    # the full CLM PFT parameterisation validated.  Ignored unless land_surface_scheme
    # == 'clm_ml' (+ use_multilayer_land).
    clm_ml_use_surfdata_pft: bool = False
    # Spun-up land INITIAL CONDITION (#746 item 1): a MultiLayerLandState
    # restart (.npz) written by ``scripts/run/run_land_spinup.py`` after an
    # offline multi-year land spin-up.  When set (and use_multilayer_land is
    # True) it REPLACES the cold-start ``init_multilayer_land_state`` +
    # aridity-theta seed with the equilibrated soil column, so a coupled AMIP
    # run starts from a settled deep-soil temperature/moisture instead of the
    # day-0 cold-start shock that drives the land cloud-albedo cold trap.  The
    # restart's ncol / n_layers must match the run's grid (validated on load).
    # An ERA5 soil-temperature variant is built by
    # ``scripts/data/regrid_land_ic.py --era5-soil-t``.
    land_ic_path: str = ""
    # Pre-staged CLM surfdata NetCDF (PFT/texture/glacier maps) for the multilayer
    # land.  Empty => download from UCAR to /tmp (fails on compute nodes with no
    # outbound internet, so stage the file and set this).  The multilayer soil
    # column reads it only when use_multilayer_land is True; ADDITIONALLY (and
    # regardless of use_multilayer_land) a staged path supplies RADIATION's
    # static land albedo via the ERA5-tuned CLM map when neither
    # albedo_land_path nor surfdata_path is set — a slab/no-land-model AMIP run
    # staging this file deliberately gets the calibrated albedo instead of the
    # latitude fallback (2026-08-10; previously the fallback silently won).
    clm_surfdata_path: str = ""

    # Transient land-use/land-cover (LULC).  ``land_cover_surfdata`` is a harmonized
    # transient legoesm_surfdata NetCDF (``pft_frac(year, npft, lat, lon)`` in
    # percent on the CLM5 17-PFT axis; built by ``scripts/data/build_*_surfdata.py``
    # from LUH2/HYDE/Pongratz/KK10).  When ``transient_land_cover`` is True (and
    # use_multilayer_land is True) the per-column multilayer VEGETATION params
    # (albedo / z0 / root / emissivity / stomata + the plant btran wilting/field-
    # capacity thresholds) are re-weighted every segment at
    # ``cover_year = start_year + elapsed_days/365`` (``interp_annual`` on the annual
    # cover); per-cell SOIL texture/hydraulics/thermal + prescribed LAI stay frozen
    # (land use changes vegetation, not soil; transient LAI is a documented
    # follow-up).  The rebuilt ``LandSurfaceParams`` is passed to the jitted step as
    # a TRACED per-segment ``SegmentForcing`` arg (not the closure-baked
    # ``pipeline.land_ml_params``), so the compiled AMIP step follows the evolving
    # cover with NO retrace.  Off (default) => static single-year cover, byte-
    # identical to the pre-transient behaviour.  Ignored unless use_multilayer_land.
    transient_land_cover: bool = False
    land_cover_surfdata: str = ""

    # Activate the slab-land SEB tile without loading a separate LSM file.
    # Useful when --topography already provides a good f_land (ETOPO) and
    # no separate mask file is available.  Ignored when land_mask_path is set
    # (the file path already implies activation).
    slab_land_active: bool = False
    # Optional harmonized surface-data NetCDF (legoesm_surfdata_*.nc).  When
    # set together with land_mask_path, the static land albedo field is taken
    # from the surfdata (per-column soil-colour + PFT-vegetation blend, glacier
    # override) instead of the latitude-only land_vegetation_albedo() curve;
    # empty → latitude-only land albedo (unchanged behaviour).
    surfdata_path: str = ""

    # Surface
    T_init: float = 300.0
    rh_init: float = 0.7
    dynamic_albedo: bool = False

    # Initial conditions
    #   "default"  — isothermal held_suarez_init at T_init (e.g. 300 K)
    #   "standard" — realistic lapse-rate profile (held_suarez_init with the
    #                temperature replaced by a standard atmosphere)
    #   "era5"     — ERA5 reanalysis snapshot (requires ic_path)
    ic: str = "default"
    ic_path: str = ""     # ERA5 Zarr path when ic="era5"
    # an ERA5 store without surface geopotential is refused (decision C);
    # True zero-fills it for an idealized store (loud warning)
    era5_allow_flat_phis: bool = False

    # CMIP
    experiment: str = ""
    start_year: int = 1979

    # Surface parameters
    C_H: float = C_H_BULK_DEFAULT
    C_E: float = C_E_BULK_DEFAULT
    # T_ice is the seawater freezing point used as the SST floor /
    # SIC ramp threshold — NOT the ice surface temperature.  Legacy
    # name kept for AMIP config compatibility.
    T_ice: float = constants.T_freeze_ocean
    # Flat over the prescribed ice fraction (no snow-on-ice / pond / temperature
    # dependence on the MPAS lane). 0.80 = snow-covered late-winter ice
    # (CICE/CCSM3 dry snow-on-ice broadband); 0.65 was a bare/melting value.
    # DEFAULT moved 0.65 -> 0.80 (user 2026-09-15), see land_snow_tau_days.
    albedo_ice: float = 0.80
    albedo_ocean: float = 0.06
    sfc_emissivity: float = constants.emissivity_ocean
    emissivity_ice: float = constants.emissivity_ice
    tau_equator: float = 7.2
    tau_pole: float = 1.8
    tau_moist_coeff: float = 0.0115        # gray-rad moisture LW optical depth [m²/kg]
    # Additional gray-radiation knobs (GrayRadiationConfig fields), exposed on
    # ExperimentConfig so the calibration can tune them.  NOT YET WIRED: no
    # consumer threads them to the gray kernel (the pipeline gray builder passes
    # only tau_equator, tau_pole, S_0 and albedo_ocean), so linear_frac,
    # lw_diff_factor, sw_tau_0, sw_exponent and tau_moist_coeff currently have
    # no effect on gray radiation (tier-2 oracle audit probe).  NOTE:
    # sfc_emissivity (above) is NOT honoured by gray radiation — gray keeps its
    # idealized black-surface convention (eps=1.0, Held-Suarez/Frierson); the
    # sfc_emissivity value feeds RRTMGP and the dynamic surface-emissivity blend
    # instead (see the gray builder's `del emis_col` note in physics_pipeline).
    linear_frac: float = 0.2               # linear vs sigma^4 LW weighting
    lw_diff_factor: float = 1.66           # LW diffusivity factor D
    sw_tau_0: float = 0.22                 # SW optical-depth scale
    sw_exponent: float = 2.0               # SW optical-depth vertical exponent
    sbm_tau_c: float = 7200.0
    sbm_RH_ref: float = 0.7
    sbm_cape_threshold: float = 70.0
    sundqvist_auto_rate: float = 1.5e-4    # Sundqvist autoconversion rate [1/s] (GFS prautco)
    # Convection / microphysics / turbulence / GWD scheme knobs exposed for
    # calibration (AIMIP commit 0c747d4).  These mirror the scheme-config
    # defaults; the calibration threads them to the schemes as a
    # `physics_cfg_overrides` dict-of-dicts (keys: micro/conv/turb/gwd).
    louis_l_mix_max: float = 100.0              # LouisConfig.l_mix_max [m]
    # Marine-Sc cloud-top entrainment (Louis BL): vents trapped BL-top moisture
    # into the dry free troposphere to thin excess stratocumulus liquid cloud
    # (the AMIP albedo bias) without a surface-evaporation trade.  SINGLE knob:
    # 0.0 = off (default => byte-identical), > 0 = on.  Deploy warm-start/ramp.
    louis_cloudtop_entrainment_efficiency: float = 0.0  # LouisConfig.cloudtop_entrainment_efficiency [0,1]; 0=off
    louis_Ri_crit: float = 0.25                 # LouisConfig.Ri_crit
    louis_b_louis: float = 5.0                  # LouisConfig.b_louis
    louis_c_louis: float = 16.6                 # LouisConfig.c_louis
    louis_d_louis: float = 5.0                  # LouisConfig.d_louis
    # Exact 2*pi/100 km — MUST equal McFarlaneConfig.k_wave's own
    # expression: gwd_config_for overlays this onto the leaf, so a
    # truncated literal would silently perturb the default kernel.
    mcfarlane_k_wave: float = 2.0 * math.pi / 100e3  # McFarlaneConfig.k_wave [1/m]
    mcfarlane_directional_spread: float = 1.0   # McFarlaneConfig.directional_spread
    mcfarlane_effgw_oro: float = 0.125          # McFarlaneConfig.effgw_oro [1] (#1712)
    # Morrison ice-microphysics tunables (active when microphysics='morrison'
    # — silently filtered out by hasattr when Sundqvist/Kessler is active).
    morrison_bergeron_rate: float = 1e-3        # MorrisonConfig.bergeron_rate [1/s]
    morrison_rime_coeff: float = 1.0            # MorrisonConfig.rime_coeff
    morrison_dep_coeff: float = 1e-3            # MorrisonConfig.dep_coeff
                                                # (was 1e-8 — 1e5 OFF the real
                                                # leaf default while unwired;
                                                # flag-reachability audit
                                                # 2026-07-25.  MUST equal the
                                                # MorrisonConfig default so
                                                # wiring is a no-op at rest.)
                                                 # (Morrison-2005 q_i^(1/3)·N_i^(2/3) form)
    morrison_agg_coeff: float = 1e-3            # MorrisonConfig.agg_coeff [1/s]
    morrison_k_au: float = 6e2                  # MorrisonConfig.k_au [1/(kg*s)]
    # Anvil-ice sink/source scalars (2026-07-27 warm-drift diagnosis: IWP 34x
    # obs because small-crystal cirrus defeats both ice sinks while hom
    # nucleation keeps seeding number — these three knobs bracket the loop).
    morrison_fall_a_i: float = 700.0            # MorrisonConfig.fall_a_i [m^(1-b)/s]
    morrison_ice_snow_d_auto: float | None = None  # MorrisonConfig.ice_snow_d_auto [m];
                                                # None = the flavor's DCS, resolved
                                                # in the scheme (SAM 250 um, mg =
                                                # CAM6 MG2 micro_mg_dcs 500 um);
                                                # an explicit value always wins
    morrison_hom_ice_nuc_N: float = 1.0e6       # MorrisonConfig.hom_ice_nuc_N [1/m^3]
                                                # (consumed only inside the
                                                # homogeneous_ice_nucleation
                                                # branch; validate_strict
                                                # refuses the inert combo)
    # (morrison_phase_aware_sat_adj / cloud_rh_ice_crit / cloud_rh_ice_sat
    # DELETED 2026-07-26: their comments documented physics that was NEVER
    # implemented — no MorrisonConfig.phase_aware_sat_adj, no
    # CloudConfig.rh_ice_crit/rh_ice_sat exist anywhere (flag-reachability
    # audit cause 3, codex-verified).  Old serialized configs carrying them
    # load fine: the known-field filter drops unknown keys.)
    # Bechtold deep-convection CAPE trigger threshold [J/kg].  Deep convection
    # fires only above this CAPE; lowering it lets convection trigger more
    # readily at coarse resolution (where CAPE is under-resolved), which is
    # the lever for the AMIP convective-precipitation deficit.  Default matches
    # BechtoldConfig.cape_threshold (byte-identical when unset).
    bechtold_cape_threshold: float = 70.0
    # Bechtold compensating-subsidence vertical solve (BechtoldConfig.
    # subsidence_solve): "implicit_flux" (conservative, the 2026-07-22
    # default) or "advective" (legacy, truncation-order conservation only,
    # kept selectable for byte-exact reproduction and as a stability
    # escape hatch while the implicit bottom-boundary behaviour is under
    # investigation — day-65 pilot blowup bisect, 2026-07-22).
    bechtold_subsidence_solve: str = "implicit_flux"
    # Where the in-plume rain's vapour is debited (BechtoldConfig.rain_vapor_sink):
    # "formation" (default, at the rain-formation levels) or "vapour_mass"
    # (legacy spread over the whole column by vapour mass; the A/B control).
    bechtold_rain_vapor_sink: str = "formation"
    # Zhang-McFarlane column land-fraction policy (ZhangMcFarlaneConfig.
    # land_fraction): "required" (default; a run without a land fraction
    # raises) or "none" (explicit aquaplanet, ocean coefficients everywhere).
    zm_land_fraction: str = "required"
    # Zhang-McFarlane convective transport of the carried cloud/precipitation
    # tracers (ZhangMcFarlaneConfig.transport_cloud_tracers; CAM6 convtran).
    zm_transport_cloud_tracers: bool = True
    # Kain-Fritsch implementation (KainFritschConfig.variant; user 2026-10-30,
    # PR #2249): "smooth" (default surrogate) or "wrf_kfeta" (faithful WRF
    # v4.8.0 KF-Eta port, OPT-IN, NOT RULE 5 compliant, #2280).
    kain_fritsch_variant: str = "smooth"
    # Water positivity right after ZM's update in the macmic loop
    # (ZhangMcFarlaneConfig.positivity_after_zm; where CAM6 runs qneg3, here
    # the column-conserving borrow; MPAS lane, cld_macmic_num_steps >= 2).
    positivity_after_zm: bool = False
    # Bechtold convective-top pressure [Pa]; terminates the (non-detraining)
    # plume + subsidence gate. 150 hPa stability cap (see BechtoldConfig.
    # p_conv_top_pa); raise toward 100 hPa if deep tropical tops are clipped.
    bechtold_conv_top_pa: float = 15000.0
    # Bechtold convective-downdraft strength (marine-evaporation / precip lever,
    # #847). The downdraft's sub-cloud effect is rain re-evaporation only — it
    # COOLS + locally moistens (no dry-air advection; see physics_pipeline note).
    # Raising downdraft_evap (0.05 -> ~0.3 Tiedtke) increases that cooling, which
    # drives cold pools that ENHANCE convective triggering -> more precip -> net
    # column drying -> larger sea-air gradient -> higher surface evaporation.
    # downdraft_rh_min gates the trigger sigmoid((rh_min - rh_below)·sharpness):
    # the downdraft fires where the below-LCL RH < rh_min, so RAISING rh_min
    # activates it in more (moister) columns. Defaults reproduce BechtoldConfig
    # (byte-identical).
    bechtold_downdraft_evap: float = 0.05
    bechtold_downdraft_alpha: float = 0.3
    bechtold_downdraft_rh_min: float = 0.2
    # Penetrative-downdraft thermodynamic transport (marine-BL ventilation).
    # The re-evaporation downdraft above only MOISTENS the sub-cloud layer;
    # transport ON advects low-MSE (dry) mid-level air DOWN into the BL,
    # DRYING it -> stronger surface evaporation + less BL liquid cloud (lower
    # albedo).  Default OFF => byte-identical to the re-evaporation-only
    # downdraft.  See BechtoldConfig.downdraft_transport.
    bechtold_downdraft_transport: bool = False
    bechtold_downdraft_entrain_rate: float = 3.0e-4  # IFS ENTRDD (sucumf.F90:144)
    bechtold_downdraft_detrain_scale_m: float = 700.0
    # Full IFS deep CAPE closure ZMFUB1=ZCAPE*ZMFUB/(ZHEAT*ZXTAU)
    # (openifs cumastrn.F90:704-833; PR #1095).  Default ON (2026-07-16,
    # validated: codex x11 + gray-RCE A/B + C24 AMIP smoke A/B, both stable /
    # neutral); --no-bechtold-use-ifs-cape-closure restores the legacy
    # surrogate byte-identically.  Mirrors BechtoldConfig.use_ifs_cape_closure.
    bechtold_use_ifs_cape_closure: bool = True
    # Run the CUMASTRN port selected by bechtold_ifs_variant. The OpenIFS
    # port reads the six Bechtold run-set levers and ICON uses default
    # tuning. Mirrors BechtoldConfig.use_ifs_ascent.
    bechtold_use_ifs_ascent: bool = False
    # OpenIFS 49r1 METHOX stratospheric water source (methane oxidation +
    # photolysis, methane_oxidation.py); limit from the run's CH4 (vote M2a).
    ifs_methox: bool = False
    # OpenIFS 49r1 Cariolle ozone chemistry on an advected o3_ifs tracer
    # (tracer only: radiation keeps its own ozone; user 2026-11-10).
    ifs_ozone_chem: bool = False
    ozone_chem_variant: str = "ifs"  # ifs | icon
    # IFS Kessler sub-cloud rain evaporation (cuflxn.F90:436-475).  Default
    # ON (2026-07-16, validated: codex x3 + gray-RCE A/B + C24 AMIP A/B);
    # mirrors BechtoldConfig.use_ifs_subcloud_evap (fallbacks match).
    bechtold_use_ifs_subcloud_evap: bool = True
    # IFS in-updraft precipitation formation (cuascn.F90:718-773).  Default
    # ON (2026-07-16, validated: codex x3 + gray-RCE A/B + C24 AMIP A/B);
    # mirrors BechtoldConfig.use_ifs_inplume_precip (fallbacks match).
    bechtold_use_ifs_inplume_precip: bool = True
    # Grid spacing [m] for the IFS ZTAURES turnover resolution factor
    # (cumastrn.F90:762-768).  0 = legacy factor 1.0.  Mirrors
    # BechtoldConfig.dx_m.
    # IFS in-plume conversion constants (anvil-source control, 2026-07-27):
    # more conversion (rprcon up / dnoprc down) = drier detrained outflow.
    bechtold_rprcon: float = 1.4e-3   # BechtoldConfig.rprcon [1/m]
    # Cloud-base mass-flux cap [kg/m^2/s]. The pipeline used to read a field of
    # this name that did not exist and fell back to 0.02 (2.5x tighter than the
    # scheme's own 0.05), which bound in 71 % of tropical-ocean columns.
    # DEFAULT 0.05 = the scheme's own value (user 2026-09-16); 5-day arms at
    # 0.05/0.10 were stable with small effects (cover -2/-5 pts).
    bechtold_M_b_max: float = 0.05   # BechtoldConfig.M_b_max [kg/m^2/s]
    # Gregory-1997 convective momentum transport, applied to MPAS edge winds
    # through the shared cell->edge projection (2026-09-15).  None = the
    # scheme's own default (BechtoldConfig.enable_cmt, ON) on every lane
    # (review 2026-10-10 F22, majority vote; it used to be OFF on MPAS only).
    bechtold_enable_cmt: bool | None = None
    # Emanuel CONVECT FU/FV convective momentum transport (#2266).  None = the
    # scheme's own default (EmanuelConfig.enable_cmt, OFF pending the user's
    # default decision) on every lane.
    emanuel_enable_cmt: bool | None = None
    bechtold_dnoprc: float = 3.0e-4   # BechtoldConfig.dnoprc [kg/kg]
    # Deep-plume entrainment / detrainment base rates (IFS cuascn), exposed
    # 2026-08-14. These set the ITCZ WIDTH and tropical rain concentration:
    # raising epsilon_deep dilutes the deep plume faster in dry air, so
    # convection survives only where the column is already moist -> a narrower,
    # wetter rain band. Both are scaled in-scheme by the IFS height/RH factors;
    # these are the BASE rates. Defaults are the published IFS deep values and
    # are byte-identical to the previous hard-coded behaviour.
    bechtold_epsilon_deep: float = 1.75e-3   # BechtoldConfig.epsilon_deep [1/m]
    bechtold_delta_deep: float = 0.75e-4     # BechtoldConfig.delta_deep [1/m]
    bechtold_dx_m: float = 0.0
    # IFS convective downdraft (cudlfsn+cuddrafn).  Default ON since
    # 2026-07-17 (RCE/AMIP A/B); mirrors BechtoldConfig.use_ifs_downdraft.
    bechtold_use_ifs_downdraft: bool = True  # flipped 2026-07-17 (RCE/AMIP A/B)
    # IFS shallow PBL-equilibrium closure (cumastrn.F90).  Default STILL
    # OFF — HELD by the 2026-07-17 flip campaign (largest mean-state
    # reshape; needs a skill-gated run); mirrors
    # BechtoldConfig.use_ifs_shallow_closure.
    bechtold_use_ifs_shallow_closure: bool = False
    # IFS diurnal CAPE correction + land RH break (default ON since
    # 2026-07-17); mirror BechtoldConfig.use_ifs_capdcycl / use_ifs_land_rhebc.
    bechtold_use_ifs_capdcycl: bool = True
    bechtold_use_ifs_land_rhebc: bool = True
    bechtold_use_ifs_snow_melt: bool = True
    # The faithful chain's no-supply shallow mode
    # (BechtoldConfig.ifs_shallow_nosupply; bechtold_use_ifs_ascent above).
    bechtold_ifs_shallow_nosupply: str = "zero"
    # The faithful chain's elementwise switches: False = RULE 5 smooth forms,
    # True = OpenIFS exact (BechtoldConfig.ifs_hard_switches, #2281).
    bechtold_ifs_hard_switches: bool = False
    # The faithful chain's cloud-top negative-humidity fixer: False =
    # corrected, True = OpenIFS as written (BechtoldConfig.
    # ifs_openifs_cloud_top_fixer, #2594).
    bechtold_ifs_openifs_cloud_top_fixer: bool = False
    # The faithful chain's LMFENTHCONS column enthalpy correction: "exact"
    # (default, closes the column), "openifs" (the source's form), "off"
    # (sucumf) (BechtoldConfig.ifs_enthalpy_correction, #2571).
    bechtold_ifs_enthalpy_correction: str = "exact"
    sigma_b: float = 0.7
    k_BL_max_per_day: float = 1.0
    k_free_per_day: float = 0.1
    # Top-of-atmosphere sponge (#836): a Rayleigh damping increasing toward the
    # model lid to absorb upward-propagating gravity-/convective-wave energy.
    # The k_BL drag above is maximal at the SURFACE, so the hydrostatic
    # latlon-cgrid dycore otherwise has NO top sponge -> waves reflect off the
    # rigid ~35 hPa lid (upper-level noise; blocks aggressive cloud-thinning
    # calibration).  OFF by default (byte-identical); enabled in the reference
    # AMIP config.  sin^2 ramp from 0 at sigma=sponge_sigma_top to
    # sponge_coeff_per_day at the model top; folded into the existing fric_decay.
    sponge_enabled: bool = False
    sponge_coeff_per_day: float = 2.0   # Rayleigh damping rate at the model top [1/day]
    sponge_sigma_top: float = 0.15      # sponge base: sigma below which damping ramps up

    # --- MPAS land surface boundary (standalone MPAS lane only) -------------
    # The MPAS combined-physics lane has NO land tile: the AMIP loader fills
    # land cells with the NEAREST-OCEAN SST (a sea-level temperature) and the
    # surface humidity is saturated everywhere, so every land cell acts as a
    # warm infinite swamp (+5-12 K vs its own air over elevated terrain).
    # Instrumented on the 2026-07-23 pilot: tropical-land latent flux 110-240
    # W/m2 (vs 74 ocean), SBM precip up to 19 mm/day on highlands, and a
    # cell-scale CWV recharge/discharge speckle.  Two first-order corrections:
    # lapse-adjust the land anchor (T_eff = T_sfc - f_land*lapse*z) and
    # throttle the land evaporation efficiency (beta).  Defaults are OFF /
    # byte-identical.  FV / spectral lanes have a real land tile — these
    # knobs are refused there (validate_strict).
    land_lapse_K_per_km: float = 0.0  # land anchor lapse [K/km]; 0=off, 6.5=ICAO std
    land_beta: float | None = None            # land evaporation efficiency [0-1]; None=unspecified (1 outside prescribed ts)
    # Phase 2b (#1312): traced per-cell root-zone beta_soil from the
    # interactive multilayer land -> the MPAS turbulence surface humidity
    # (forcing["beta_land"], one-step lag like the skin-T blend).  Replaces
    # the STATIC land_beta over land when on (the land latent flux is
    # then throttled by the soil's own moisture state — the same
    # land_tile_beta_soil the coupled pipeline applies).  Requires
    # use_multilayer_land on the MPAS lane; default OFF = byte-identical.
    # NOTE: this now publishes the land tile's SOLVED surface humidity AND its
    # solved sensible/latent fluxes to the atmosphere, not merely a root-zone
    # beta — the flux handoff replaced the humidity-only one after the latter was
    # measured to deliver about a tenth of the solved flux.  With it off the mesh
    # lane discards all three and keeps the static ``land_beta``.
    land_beta_soil: bool = False
    # MPAS lane: the surface STRESS over the land fraction comes from the land
    # model (its own roughness / canopy drag and stability, rho u*^2) instead of
    # the atmosphere's bulk call, which on the non-tiled surface uses the bulk
    # scheme's OCEAN roughness over land too.  Heat and moisture fluxes are the
    # land's already.  Tri-state (user decision 2026-10-03, "a major default"):
    # None = AUTO, on exactly where it applies (see
    # ``resolve_land_stress_from_land``); True = required (refused where it
    # cannot apply); False = explicit off, the old bulk stress (comparison runs).
    land_stress_from_land: bool | None = None
    # MPAS lane, land-flux handoff on (#1320 stage 1): the NON-LAND fraction's
    # bulk surface fluxes (heat, water, stress) are evaluated on the ocean/ice
    # surface -- the SST/SIC blend, without the land skin and without the land
    # lapse correction -- instead of on the land-blended surface temperature
    # and humidity.  The land fraction keeps the land model's own fluxes.
    # Tri-state (user decision 2026-10-26): None = AUTO, on exactly where an
    # explicit True is accepted (see ``ocean_flux_surface_eligibility``),
    # resolved at ModelDriver setup so the manifest / saved config / replay
    # record the boolean; True = required (refused where inert); False = off.
    ocean_flux_on_ocean_surface: bool | None = None
    # MPAS lane, partly ice-covered sea cells (#2573, user decision
    # 2026-11-19): the non-land TURBULENT exchange (heat, water, stress) is
    # evaluated separately on the prognostic ice skin and on the open water
    # (SST) and cover-weighted for the atmosphere; the ice skin is charged the
    # ice tile's own sensible and latent heat instead of the cell mean.
    # Radiation is not split.  Tri-state like ocean_flux_on_ocean_surface:
    # None = AUTO, on exactly where an explicit True is accepted
    # (``sea_ice_flux_split_eligibility``), resolved at ModelDriver setup;
    # True = required (refused where inert); False = one blended surface.
    sea_ice_flux_split: bool | None = None
    # MPAS lane, sea_ice_flux_split on (#1320 stage 2): the ice tile's bulk
    # law.  "ocean" = the ocean law and non-land humidity on the ice skin too
    # (as #2610 shipped); "tiled" = the tiled surface's ice law (ocean law at
    # bulk_scheme="constant", fresh saturation at the ice skin), the one owner
    # ``physics_pipeline.tiled_surface_tile_configs``.  None = unstated: the
    # surface layer's own value ("ocean") stands. "ice_most" = candidate
    # fixed ice roughness MOST/SHEBA, ice saturation and sublimation heat;
    # B2 approved developing/validating this before production adoption.
    # "cice" = CESM2's own sea-ice law (CICE 5 atmo_boundary_layer), the
    # CAM6-like deck's choice.
    sea_ice_tile_law: str | None = None
    # MPAS lane, interactive multilayer land: rebuild the two-leaf canopy's
    # surface parameters (LAI, canopy height, soil-colour albedo from the top
    # soil layer's wetness) from the surfdata climatology at every land step,
    # as the offline LMIP calibration of those tables does.  Off = the start
    # day's parameters for the whole run (January leaf area all year).
    land_params_refresh: bool = True

    # Held-Suarez forcing
    held_suarez_forcing: bool = False  # add HS Newtonian relaxation + Rayleigh drag

    # Joint ML physics parameterization
    physics_parameterization: str = "none"  # none, ml
    physics_parameterization_checkpoint: str = ""
    physics_parameterization_stats: str = ""
    physics_parameterization_hidden_dim: int = 128
    physics_parameterization_layers: int = 3
    physics_parameterization_seed: int = 0

    # AIMIP intercomparison variant tag.  Empty string => not an AIMIP run
    # (preserves backward compatibility for all existing AMIP configs).
    # When set, ``scripts/run/run_aimip.py`` dispatches to the matching
    # training entry point and ``validate_strict`` enforces the
    # corresponding scheme prerequisites.
    aimip_variant: str = ""  # "", classical, column_nn, sfno_full

    # Performance
    precision: str = "fp32"           # fp32, fp64, mixed, or mixed_fp64_storage
    # "fp64": the MPAS-lane multilayer land step runs in float64 inside a
    # lower-precision run (inputs up-cast, outputs back to the carry/storage
    # dtype; x64 enabled).  The two-leaf canopy solver's convergence test sits
    # at the fp32 rounding floor: in fp32, 43% of land columns never converge.
    # "policy": land follows ``precision``.
    land_compute_precision: str = "policy"
    # "fp64": every microphysics kernel runs in float64 inside a
    # lower-precision run (inputs up-cast, tendencies back to the storage
    # dtype; x64 enabled).  User ruling 2026-08: microphysics stays fp64.
    # "policy": microphysics follows ``precision``.
    microphysics_compute_precision: str = "policy"
    gradient_checkpoint: bool = False  # wrap scan body with jax.checkpoint for AD
    # How the combined physics is differentiated (``PhysicsConfig.gradient``,
    # ``legoesm.atmosphere.physics.gradient.PhysicsGradientConfig``): one
    # mapping with that NamedTuple's fields (``freeze_modules``,
    # ``stop_condensate``, ``stop_carries``, ``stop_sites``,
    # ``kernel_backward`` as ``[[kernel, treatment], ...]``, ``param_partials``),
    # kept as plain data (JSON-native) and resolved by
    # ``physics_pipeline.physics_gradient_config_for``.  Never changes a
    # forward value.  None = the exact derivative (default).  Column lane
    # (MPAS grid or ``dycore.column_lane``) only; other lanes refuse it.  A
    # deck that sets the key replaces an included deck's mapping WHOLE (the
    # include merge is per key, not per field).
    physics_gradient: dict | None = None

    # Reproducibility (Stage A1).  Master RNG seed for the run: every random key
    # descends from this via ``legoesm.runtime.rng.split_keys``, so the run is
    # reproducible from the seed recorded in the run manifest.
    seed: int = 0

    # Segment/forcing cadence when NO host cadence exists (diag_days=0 AND
    # checkpoint_days=0 — e.g. distributed_mode='spmd' milestone-1): the
    # compiled-segment fallback length, which is ALSO how often
    # time-varying forcing (SST/SIC, solar, ozone/aerosol, coupler
    # overrides) is re-sampled — forcing updates only at segment
    # boundaries.  Ignored whenever diagnostics or checkpoints set a
    # finer cadence.  Without a fallback the segment collapses to 1 step
    # and every step pays a host boundary (multi-controller: a
    # cross-process rendezvous per step — the production-SPMD
    # anti-scaling, job 8471423).
    forcing_update_days: float = 1.0

    # Distributed
    distributed: bool = False
    # How multi-process runs federate (read only when distributed=True):
    #   "mpi"  — mpi4jax halo backend: replicated cubed-sphere dynamics
    #            (full 6-face state per rank, physics-only scatter),
    #            lat-lon band, or Voronoi cell partition.  Legacy default.
    #   "spmd" — multi-controller jax.distributed: ONE global device
    #            mesh, true cubed-sphere domain decomposition (the bench
    #            --cs-spmd path productionised; shard-local parity
    #            6.7e-10 @5 steps, job 8462928).  Cubed-sphere only;
    #            mpi4jax is NEVER armed in this mode — mpi4jax and
    #            jax.distributed collectives in one program is the
    #            documented mixed-stack deadlock.
    distributed_mode: str = "mpi"
    ensemble_size: int = 1
    n_devices: int | str = "auto"  # number of GPUs, or "auto" for all visible
    # Issue #273 follow-up: opt-in horizontal-column sharding for the
    # per-column radiation kernel.  Decouples per-column physics
    # throughput from cubed-sphere face-divisibility (4-GPU node
    # unblock).  Requires ``6 · n · n`` (the flattened column count)
    # divisible by the active device count — typically holds for
    # production resolutions (C16=1536, C48=13824).  Default off
    # preserves bit-exact behavior.
    shard_radiation_columns: bool = False
    # Issue #273 follow-up: opt-in level-parallel cubed-sphere mesh
    # for device counts that fail face-sharding divisibility (e.g.
    # 4 on a 4×A100 node).  When True, ``bootstrap()`` routes the
    # dycore mesh to ``cubed_sphere_level`` (replicated horizontal
    # stencil, level-sharded) instead of clamping to the nearest
    # face-compatible count.  Pair with ``shard_radiation_columns``
    # for the full 4-GPU unblock.  Default off.
    allow_level_fallback: bool = False
    # A1 (lat-lon SPMD): opt-in single-process multi-device lat-BAND
    # decomposition for the lat-lon C-grid hydrostatic dycore (the atm twin
    # of the ocean lat-band SPMD step).  Routes ModelDriver.run() to the
    # dedicated ``_run_compiled_latlon_spmd`` segment loop
    # (``run_atm_latlon_spmd``).  DISTINCT from ``distributed_mode='spmd'``
    # (that is the multi-controller cubed-sphere path); this is the
    # single-process ``n_devices>1`` path and never arms mpi4jax.  Requires
    # grid.grid_type='latlon', n_lat % n_devices == 0, and DYNAMICS-ONLY or a
    # STATELESS physics (Held-Suarez / per-column); a stateful PhysicsState
    # carry is not yet SPMD-routed.  Default off preserves all existing paths.
    enable_latlon_spmd: bool = False
    # RETIRED (#2775): the tiled C/D-grid cube lane is gone (fv3_duo
    # replaces it).  Kept only so serialized configs load; validate_strict
    # refuses True.
    enable_tiled_dycore: bool = False
    # M2b (scaling): run each lat-lon SPMD segment as ONE compiled
    # ``lax.scan`` (``make_sharded_atm_latlon_segment`` — band-sharded
    # geometry, one host dispatch + one in-graph finite-scalar read per
    # segment) instead of the historical per-step Python loop.  Applies to
    # the STATELESS ``run_atm_latlon_spmd`` lane (dynamics-only /
    # Held-Suarez); the operator-split unified-physics SPMD lane has no
    # compiled-scan segments yet and REFUSES this flag loudly (never a
    # silent no-op).  Requires ``enable_latlon_spmd=True`` (validated).
    # Default off = byte-identical per-step path.
    latlon_spmd_compiled_segments: bool = False

    # Optional explicit turbulence scheme config (a
    # ``atmosphere.physics.turbulence.config.TurbulenceConfig``) overriding the
    # default ``TurbulenceConfig(scheme=turbulence)`` that the driver builds from
    # the scheme STRING.  Lets a caller inject a refined / per-column scheme
    # sub-config (e.g. a corrected per-column ``clubb_lite.C_K`` field from the
    # LES-informed correction loop) WITHOUT a new driver signature.  Its
    # ``.scheme`` MUST equal ``turbulence`` (it refines the same scheme, it does
    # NOT switch schemes — validated in ``validate_strict``).  ``None`` (default)
    # ⇒ the driver builds the default config, byte-identical to before.  Typed
    # ``Any`` to avoid importing the atmosphere physics config into the driver
    # config module.
    turbulence_override: Any = None
    # Full ``GravityWaveDragConfig`` override, mirroring ``turbulence_override``:
    # ``.scheme`` MUST equal ``gravity_wave_drag`` (refines the same scheme —
    # validated in ``validate_strict``).  ``None`` (default) ⇒ the driver builds
    # ``GravityWaveDragConfig(scheme=...)``, byte-identical to before.  This is
    # the ONLY coupled-path route to nested GWD scheme options
    # (``mcfarlane.use_e3sm_hdsp``, ``e3sm_cam.use_discrete_ke_heating``, tuned
    # ``fcrit2``, ...); without it they were silently discarded.
    gravity_wave_drag_override: Any = None

    # Horizontal q_v smoothing on the MPAS lane [m^2/s]; 0 = off (byte-
    # identical; appended at the tuple END to preserve the positional ABI).
    # The MPAS lane historically had NO horizontal moisture smoothing (the FV
    # lanes smooth q_v every step in their step factories) — the confirmed
    # missing third suspect behind the cell-scale CWV recharge/discharge
    # speckle (2026-07-23).  Applied post-step as an UNWEIGHTED SCVT del2 (∇²)
    # (monotone under the setup-time CFL guard), followed by a floor that
    # restores each level's WATER MASS sum_c A_c max(dp_c,0) q_c to its
    # pre-smoothing value (review 2026-10-10 F12: the unweighted operator
    # alone conserves only sum_c A_c q_c, so across a surface-pressure gradient
    # it created/destroyed water after the step's fixers had run).  The
    # operator stays unweighted (not dp-weighted): the default hybrid
    # coordinate's surface-layer dp goes <= 0 for p_s below ~2/3 p_ref over
    # high terrain, which a dp-weighted operator would divide by (Inf/NaN).  It is
    # a del2 (∇²), not the FV lanes' scale-selective del4 (∇⁴): del2 damps
    # resolved gradients more broadly — use a gentle coefficient.
    # MPAS-only: refused on other discretizations (validate_strict).
    mpas_qv_smooth_del2_m2s: float = 0.0   # del2 diffusivity [m^2/s]; ~1e5-1e6 typical at 240 km
    # Scale-SELECTIVE companion to the del2 above, added 2026-09-11 after the
    # del2's cost was measured: across thirteen arms differing only in
    # mpas_qv_smooth_del2_m2s, the humidity field's structure-function growth
    # exponent falls monotonically from 1.56 at 2e5 to 0.46 at 1.1e4 — i.e. the
    # del2 IS holding grid-scale noise down, but it has to be strong enough to
    # flatten the resolved gradients that set tropical cloud cover along with
    # it.  A biharmonic's eigenvalue is exactly minus the SQUARE of the del2's
    # on every mesh mode, so its damping ratio between any two scales is the
    # del2's squared: measured on the subdivision-6 mesh, 2.47x between 240 and
    # 479 km becomes 6.08x.  (The continuum figures 4 and 16 do not apply to
    # the discrete operator.)  It is NOT monotone, so the floor's clip is
    # load-bearing when it is on; the same water-mass-restoring floor as the
    # del2 (F12) removes what the clip creates.  The driver enforces
    # nu4*dt*g_max^2 <= 0.5 at setup.  MPAS-only, same as the del2.  Default 0.0 pending the controlled
    # pair that picks the coefficient — see the arm before changing it.
    mpas_qv_smooth_del4_m4s: float = 0.0   # del4 diffusivity [m^4/s]
    # Lat-lon COLUMN lane's post-step q_v del4: the lat-lon grid's own
    # biharmonic (operators_latlon_3d.hyperdiffusion_3d), then the same
    # water-mass-restoring floor as the MPAS smoother.  The lat-lon pipeline
    # lane applies 0.5x the dycore hyperdiffusion unconditionally; on the
    # column lane it is this explicit field.  0 = off.
    latlon_qv_smooth_del4_m4s: float = 0.0   # del4 diffusivity [m^4/s]
    # Prognostic sea-ice skin temperature on the MPAS lane (Semtner 1976
    # zero-layer conduction + slab thermal inertia; forcing/surface_utils
    # helper).  The prescribed-SST anchor otherwise pins ice-covered cells
    # at the CONSTANT T_ice (271.35 K) year-round — the +8.6 K polar tas
    # warm bias of the first ClimateEval scorecard (real central-Arctic
    # winter skin ~245-250 K).  None = auto: on wherever the lane carries the
    # skin, off (with the reason logged) elsewhere — see
    # resolve_ice_skin_prognostic, applied at ModelDriver.setup.
    ice_skin_prognostic: bool | None = None
    ice_thickness_m: float = 2.0      # climatological ice slab thickness [m]
    # Hines (1997) non-orographic GWD launch amplitude + saturation flux cap.
    # Reached through gwd_config_for on EVERY lane (like the mcfarlane_*
    # scalars above, which were silently inert on every production path until
    # that resolver existed).  The low-level extratropical westerlies are the
    # observable lever: hines deposits momentum that decelerates them.
    # Appended at the tuple END to preserve the positional ABI.
    hines_total_rms_wind: float = 1.0           # HinesConfig.total_rms_wind [m/s] (LMDZ rmscon)
    # HinesConfig.launch_p [Pa], legal range HINES_LAUNCH_P_RANGE_PA.  No
    # surface launch: a non-orographic wave launched there is born
    # supersaturated in the weakly stratified BL and breaks at its own
    # launch level (measured: 55% of its momentum deposited below 1 km).
    hines_launch_p: float = 7.0e4
    e3sm_cam_source: str = "orographic"         # E3SMCAMConfig.source
    e3sm_cam_pgwv: int = 0                      # phase-speed half-width (waves either side of c0)
    e3sm_cam_effgw: float = 0.125               # E3SMCAMConfig.effgw [dimensionless]
    e3sm_cam_taubgnd: float = 1.5e-3            # E3SMFrontalConfig.taubgnd [Pa]
    e3sm_cam_c0: float = 30.0                   # E3SMFrontalConfig.c0 [m/s]
    e3sm_cam_launch_p: float = 5.0e4            # E3SMFrontalConfig.launch_p [Pa]
    e3sm_cam_latitude_taper: bool = False       # E3SMFrontalConfig.latitude_taper:
                                                # OFF, E3SM's unstructured branch
                                                # (our grids); see that field's docs
    # CAM6-suite additions (2026-09-21).  ``e3sm_cam_source`` also accepts a
    # ``+``-joined set ("orographic+frontal+convective").  None = the kernel's
    # single ``e3sm_cam_effgw`` (byte-identical); CAM6 f09 sets effgw_cm=1.0,
    # effgw_beres_dp=0.4.  ``e3sm_cam_beres_variant``: "e3sm" (default) or
    # "cam6" (gw_convect.F90 end-off shift, real storm speed, interface
    # source level; see gwd_config_for).  ``e3sm_cam_mfcc_table_path``: the
    # offline Beres table (newmfspectra40_dc25.nc); "" = stand-in spectrum.
    e3sm_cam_effgw_cm: float | None = None      # E3SMFrontalConfig.effgw
    e3sm_cam_effgw_beres: float | None = None   # E3SMBeresConfig.effgw
    e3sm_cam_frontgfc: float | None = None      # E3SMFrontalConfig.frontgfc
                                                # [K^2/(m^2 s)]; None = kernel
                                                # default 1.25e-15; CAM6 f09 3.0e-15
    e3sm_cam_beres_variant: str = "e3sm"        # "e3sm" | "cam6" (also sets
                                                # CAM's min_hdepth 1 km + row lookup)
    e3sm_cam_mfcc_table_path: str = ""          # E3SMBeresConfig.mfcc_table_path
    e3sm_cam_dttke_intrinsic: bool = False      # E3SMCAMConfig.dttke_use_intrinsic
                                                # (CAM6 heating form; E3SM-3.0.1 off)
    # Appended at the tuple END to preserve the positional ABI (codex
    # 2026-07-27 flavor review, Major 1).
    morrison_flavor: str = "mg"                 # MorrisonConfig.morrison_flavor:
                                                # "mg" (E3SM MG, GCM default) |
                                                # "sam" (gSAM M2005 anvil tune)
    # Flux law the SLAB-land skin energy balance debits at the land-air
    # interface (physics_pipeline._step_slab_land):
    #   "legacy_dual" (default, byte-identical): the slab debits its OWN
    #       constant-C_H/C_E no-stability bulk fluxes while the atmosphere's
    #       turbulence scheme debits stability-dependent surface-layer fluxes
    #       (surface_fluxes_at_lowest_level, config.surface) from the SAME interface —
    #       two different flux laws, measured same-state mismatch
    #       +75..+152 W/m^2 (a spurious skin heat source; energy is NOT
    #       conserved at the interface).  Kept as the default only for
    #       reproducibility of existing runs.
    #   "unified": the slab consumes the SAME sensible+latent flux law the
    #       atmosphere side applies (the turbulence scheme's surface layer on
    #       the blended surface; the tiled land-MOST law when surface_tiled),
    #       so both sides are ONE function of ONE state — the flux-LAW split
    #       is gone.  What remains is the semi-implicit time-discretization
    #       term max(d(SH+LE)/dT,0)*dT_skin (vanishes as the skin nears
    #       equilibrium; NOT a systematic two-law bias, but the same ORDER as
    #       the removed defect at a 4-hourly radiation cadence — see
    #       _step_slab_land's measured table; a shorter rad_update_steps or a
    #       larger C_land shrinks it).  ENERGY-ONLY scope: the soil-water
    #       bucket still drains its legacy beta*C_E bulk evaporation (the
    #       pre-existing non-tiled water-budget non-closure, warned at driver
    #       setup, is unchanged).  Requires an active turbulence scheme and
    #       an active slab land tile on the pipeline lanes (validate_strict).
    # Appended at the tuple END to preserve the positional ABI.
    land_interface_flux: str = "legacy_dual"

    # Free-atmosphere diffusivity floor override [m^2/s] for schemes carrying a
    # ``kvf_min`` field (holtslag_boville).  None = scheme default (byte-
    # identical).  CAUSALITY-PROBE knob for the polar-night stable-transport
    # runaway (interior K floors at kvf_min under a surface inversion while the
    # LW deficit is tens of W/m^2); the paper-grade remedy is an interior
    # stable-tail selector, not this floor.  Appended at the tuple END to
    # preserve the positional ABI.
    hb_kvf_min: float | None = None
    # IFS deep entrainment/detrainment base rates (plume-mixing control):
    # epsilon_deep up = more dilution, weaker and shallower plumes;
    # delta_deep down = less condensate leaked to the anvil, more left in
    # the plume to rain out.  Wired 2026-08-13; before this the deep
    # entrainment rate could not be set from any MIP driver at all.
    # APPENDED, not inserted beside the other bechtold_* fields: this is a
    # NamedTuple, so a mid-struct insertion silently reassigns every later
    # positional argument.
    bechtold_epsilon_deep: float = 1.75e-3  # BechtoldConfig.epsilon_deep [1/m]
    bechtold_delta_deep: float = 0.75e-4    # BechtoldConfig.delta_deep [1/m]
    # Scale on the LAND branch of the diurnal-cycle CAPE subtraction. The IFS
    # value assumes a ~10 km mesh; 1.0 reproduces it, 0.0 removes the land
    # branch while leaving the ocean branch alone -- which the on/off flag
    # cannot do, because it disables both.
    bechtold_capdcycl_land_tau_scale: float = 1.0
    bechtold_subcloud_evap_scale: float = 1.0
    bechtold_rhebc_land: float = 0.75
    bechtold_rhebc_land_deep: float = 0.70

    # --- CAM6 macro/micro sub-cycle + MG2 CFL sedimentation --------------
    # APPENDED AT THE TUPLE END to preserve the positional ABI (a field
    # inserted mid-tuple silently re-binds every positional construction and
    # every pickle written before it).
    # CAM6 ``cld_macmic_num_steps``: turbulence (macrophysics) and
    # microphysics run N times sequentially at dt_phys/N inside each physics
    # step, after the convective increment (CAM tphysbc macmic loop).  1 =
    # the parallel split (byte-identical).  MPAS lane.
    cld_macmic_num_steps: int = 1
    # MorrisonConfig.sed_cfl_substeps: MG2 CFL sub-stepped sedimentation
    # (default ON, user 2026-09-22; False = the legacy one-pass form).
    morrison_sed_cfl_substeps: bool = True
    # MorrisonConfig.sed_cfl_substeps_max: static bound of the sub-step loop.
    # The loop cost is LINEAR in it (2048 columns, CPU x64, whole Morrison
    # call: one pass 10 ms, 16 -> 24 ms, 96 -> 59 ms, 256 -> 131 ms), and the
    # required counts are 8 on production sigma-36 at 112.5 s and 90 on CAM
    # L32 at 600 s, so a deck should size it instead of paying for 256.
    morrison_sed_cfl_substeps_max: int = 256
    # MorrisonConfig.sed_cfl_substeps_strict: runtime error when a column
    # needs more sub-steps than the cap.
    morrison_sed_cfl_substeps_strict: bool = False
    # MorrisonConfig.do_graupel: the prognostic graupel category (riming of
    # cloud water and rain onto graupel, frozen rain -> graupel).  CAM6's MG2
    # carries no graupel; False routes frozen rain to snow, moves graupel
    # already in the state (a graupel-on restart) to snow and drops the
    # graupel riming sink.  Default equals the leaf (True).
    morrison_do_graupel: bool = True
    # Morrison warm rain (appended at the END: positional ABI).
    # MorrisonConfig.warm_rain_scheme; None = unset, resolved by
    # morrison_flavor (mg -> kk2000_cam6, sam -> kk2000).
    morrison_warm_rain_scheme: str | None = None
    morrison_autocon_fact: float = 1.0          # MorrisonConfig.autocon_fact (kk2000 only)
    morrison_accre_enhan_fact: float = 1.0      # MorrisonConfig.accre_enhan_fact (kk2000 only)
    # MorrisonConfig.warm_rain_incloud: CAM6 MG2 in-cloud warm rain on the
    # CLUBB cloud fraction (needs turbulence='clubb', cld_macmic_num_steps>=2).
    morrison_warm_rain_incloud: bool = False

    # --- ZM / CLUBB tunables (ZM_SCALAR_FIELDS / CLUBB_SCALAR_FIELDS) ------
    # APPENDED AT THE TUPLE END (positional ABI).  None = the scheme default.
    zm_c0_lnd: float | None = None
    zm_c0_ocn: float | None = None
    zm_ke: float | None = None
    zm_dmpdz: float | None = None
    zm_tau: float | None = None
    zm_capelmt: float | None = None
    clubb_c14: float | None = None
    clubb_c8: float | None = None
    clubb_c11: float | None = None
    clubb_c11b: float | None = None
    clubb_gamma_coef: float | None = None
    clubb_gamma_coefb: float | None = None
    clubb_beta: float | None = None
    clubb_c_k10: float | None = None
    # Two-leaf canopy solver smoothing widths (CanopyConfig.rh_cap_smoothing_
    # width / zeta_cap_smoothing_width): the canopy-air RH <= 1 cap and the
    # stable Monin-Obukhov zeta <= 0.5 cap are smooth mins of these widths so
    # the canopy Newton solve has no kink.  Applied AFTER the land calibration
    # (which rebuilds the canopy config), so a deck value always reaches the
    # solve.  None keeps CanopyConfig's value; the production deck names both.
    # Range: CanopyConfig.validate (one range, owned by the land package).
    land_canopy_rh_cap_smoothing_width: float | None = None
    land_canopy_zeta_cap_smoothing_width: float | None = None
    # CanopyConfig.most_n_iters: fixed-point iterations of the above-canopy
    # Monin-Obukhov solve (same placement and None semantics as the widths).
    land_canopy_most_n_iters: int | None = None
    # MorrisonConfig.prognostic_droplet_number: CAM6 MG2 prognostic droplet
    # number with prescribed-aerosol activation (microp_aero_run); MPAS lane.
    morrison_prognostic_droplet_number: bool = False
    # MorrisonConfig.specified_nc_droplet_sedimentation: CAM6 MG2 cloud-droplet
    # sedimentation with the specified droplet number (MG2 nccons=.true.).
    # Needs morrison_warm_rain_incloud and the specified-droplet mode.
    morrison_specified_nc_droplet_sedimentation: bool = False
    # MorrisonConfig.mg2_snow_accretes_ice: CAM6 MG2 snow collects cloud ice
    # (prai/nprai), read only in the CAM6 MG2 mode; default = the leaf (on).
    morrison_mg2_snow_accretes_ice: bool = True
    # Directory of the sha256-pinned CAM6 PPE member-000 aerosol climatology +
    # MAM4 property files read by that activation; None = unset.
    cam6_aerosol_dir: str | None = None
    # MorrisonConfig.cirrus_nucleation: "fixed" (Koop threshold, fixed number)
    # or "cam6_liu_penner" (CAM6 nucleate_ice with pre-existing ice; MPAS lane;
    # needs cirrus_aerosol_file).
    morrison_cirrus_nucleation: str = "fixed"
    # npz of a CAM prescribed MAM3 aerosol climatology mapped onto the run's
    # cells (cam6_cirrus_aerosol.map_to_cells); None = unset.
    cirrus_aerosol_file: str | None = None
    # Sea-ice shortwave albedo (#2106).
    #   "auto" (default)      -> resolved per run by resolve_sea_ice_albedo_scheme:
    #     "maykut_untersteiner" when the lane carries the prognostic ice skin,
    #     else "constant"; the RESOLVED value replaces "auto" in the driver's
    #     config (log, experiment_config.json, run manifest).
    #   "constant"            -> albedo_ice everywhere, every season.
    #   "maykut_untersteiner" -> ice.shortwave.maykut_untersteiner_albedo on the
    #     prognostic ice skin, recomputed every step: albedo_ice when the skin
    #     is <= T_freeze - width, the scheme's melting bare-ice value at
    #     T_freeze, linear between.  Needs ice_skin_prognostic=True.
    #   "snow_ponds"          -> ice.prescribed_cover: snow and melt ponds evolve on
    #     the prescribed ice and set its brightness, as in CESM's prescribed-ice
    #     mode (2 m thick north, 1 m south); lighter skin, charged with the ice's
    #     own radiation.  Needs the ice tile's own fluxes and sea_ice_tile_law
    #     "cice"; starts from sea_ice_snow_init_file.
    sea_ice_albedo_scheme: str = "auto"
    sea_ice_melt_ramp_width_K: float = _ICE_SFC_DEFAULTS[
        "sea_ice_melt_ramp_width_K"]   # melt-ramp width below T_freeze [K]
    # Smooth 0 C cap on the prognostic ice skin (RULE 5): smooth_min(T, T_freeze,
    # sharpness=1/width).  0 = the hard clip (pre-#2106 behaviour).
    ice_skin_melt_cap_width_K: float = _ICE_SFC_DEFAULTS[
        "ice_skin_melt_cap_width_K"]
    # ZM detrainment smoothing widths (ZM_WIDTH_FIELDS).  None = the scheme
    # default; the production deck names both.
    zm_detrain_phase_width_K: float | None = None
    zm_detrain_number_width_kgkg_s: float | None = None
    # APPENDED LAST (positional order of the fields above unchanged).
    # Large-Yeager (surface_bulk_scheme="large_yeager", AeroBulk TURB_NCAR)
    # RULE 5 smooth-switch widths (#2241), threaded into the atmosphere
    # SurfaceLayerConfig by apply_surface_flux_config; 0.0 = AeroBulk's hard
    # switch.  large_yeager_cesm and the other schemes never read them.
    surface_large_yeager_neutral_width: float = NCAR_NEUTRAL_WIDTH
    surface_large_yeager_dthv_width: float = NCAR_DTHV_WIDTH
    surface_large_yeager_cd_cutoff_width: float = NCAR_CD_CUTOFF_WIDTH
    # MorrisonConfig.mg2_drop_readjust_log_width: RULE 5 width of MG2's final
    # droplet mean-size readjust (prognostic droplet number only); 0 = MG2's
    # hard clip.  Range [0, 1], checked in validate_strict.
    morrison_mg2_drop_readjust_log_width: float = 0.01
    # MorrisonConfig.mg2_drop_early_reset_log_width: RULE 5 width of MG2's
    # early droplet size reset (before autoconversion; both droplet-number
    # paths: read by the kk2000_cam6 autoconversion and the MG2 snow riming);
    # 0 = MG2's hard clip.  Range [0, 1], checked in validate_strict.
    morrison_mg2_drop_early_reset_log_width: float = 0.01
    # MorrisonConfig.mg2_drop_sed_reset_log_width: RULE 5 width of MG2's
    # droplet size reset in the sedimentation fall speeds (prognostic droplet
    # number only); 0 = MG2's hard clip.  Range [0, 1], checked in validate_strict.
    morrison_mg2_drop_sed_reset_log_width: float = 0.01
    # MorrisonConfig argument-floor C1 width (dimensionless); range [0, 1].
    morrison_mg2_slope_floor_rel_width: float = 0.1
    # MorrisonConfig.qsfm_freeze_ramp_K: RULE 5 width [K] of MG2's qsfm switch
    # at T_freeze (read only with cloud_cam6_do_subgrid_growth); 0 = MG2's
    # hard switch.  Range [0, 1], checked in validate_strict.
    morrison_qsfm_freeze_ramp_K: float = 0.1
    # MorrisonConfig.cirrus_T_width_K / cirrus_rel_width: RULE 5 widths of the
    # cam6_liu_penner cirrus switches (temperature [K]; relative for humidity,
    # updraft, ice and number thresholds); 0 = CAM6's hard switches.  Range
    # [0, 1], checked in validate_strict.
    morrison_cirrus_T_width_K: float = 0.1
    morrison_cirrus_rel_width: float = 0.01
    # CanopyConfig.solve_group: columns per batch of the two-leaf canopy Newton
    # solve, 0 = one batch per GPU (same placement and None semantics as
    # land_canopy_most_n_iters; the production deck names it).
    land_canopy_solve_group: int | None = None
    # ZhangMcFarlaneConfig.trigger_width_J_kg (ZM_TRIGGER_FIELDS): RULE 5 width
    # of the deep-convection trigger [J/kg]; 0 = CAM's hard switch.  None = the
    # scheme default; the production deck names it.
    zm_trigger_width_J_kg: float | None = None
    # BechtoldConfig.snow_refill_width_kg_m2_s: RULE 5 width of the legacy
    # Bechtold sub-cloud snow refill [kg/m^2/s]; 0 = the oracle's hard switch.
    # None = the scheme default; decks running legacy Bechtold name it.
    bechtold_snow_refill_width_kg_m2_s: float | None = None
    # APPENDED LAST (positional order).  Unstable-regime (zeta < 0) MOST form, chosen independently of
    # surface_stability_scheme and threaded to the same consumers: "native"
    # (default, byte-identical: each bulk path's own form) | "businger_dyer" |
    # "coare3".  See bulk_flux.compute_most_fluxes.
    surface_unstable_scheme: str = "native"
    # APPENDED LAST.  RULE 5 widths threaded into every MOST surface config
    # (bulk_flux.surface_flux_widths): smooth |zeta| cap half-width (0 = hard
    # clip at +-10) and the GFS unstable join width (0 = exact GFS step).
    surface_most_zeta_cap_width: float = MOST_ZETA_CAP_WIDTH
    surface_gfs_unstable_join_width: float = GFS_UNSTABLE_JOIN_WIDTH
    # APPENDED LAST.  CanopyConfig.implicit_ground_flux / fallback_from_last_
    # iterate (two-leaf canopy: semi-implicit ground heat flux, CLM5 eqs.
    # 2.5.123-2.5.124 and 2.6.15; unconverged columns keep their last admissible
    # iterate, CLM5 2.5.3.2).  Same placement and None semantics as
    # land_canopy_most_n_iters; the production deck names both.
    land_canopy_implicit_ground_flux: bool | None = None
    land_canopy_fallback_from_last_iterate: bool | None = None
    # APPENDED LAST.  CAM6 hands prognostic CLUBB the host's large-scale
    # pressure velocity (clubb_intr.F90:1654-1656, 1677-1679, 1778
    # cam_cesm2_1_rel_60), so its flux, variance and wp2/wp3 equations feel
    # the subsidence.  False (default) = wm 0 (byte-identical).  MPAS lane;
    # requires turbulence='clubb' and clubb_prognostic=True.
    clubb_host_omega: bool = False
    # APPENDED LAST.  MorrisonConfig.relvar_scheme / boutle_fsd_factor /
    # boutle_overcast_ramp_width: the MG2 relvar source on the CLUBB liquid
    # partition lane, "cam6_clubb" (default, byte-identical) or "boutle2014"
    # (Boutle et al. 2014 liquid FSD); MPAS lane.
    morrison_relvar_scheme: str = "cam6_clubb"
    morrison_boutle_fsd_factor: float = 1.0
    morrison_boutle_overcast_ramp_width: float = 0.01
    # APPENDED LAST.  CAM7 CLUBB-MF (TurbulenceConfig.clubb_mf): stochastic
    # plume mass flux as prognostic CLUBB's thl/qt forcing, reduced setting
    # (fixed L0 = 200 m, CAM's KISS draws).  False (default) = no mass flux
    # (byte-identical).  Requires turbulence='clubb' and clubb_prognostic=True.
    clubb_mf: bool = False
    # APPENDED LAST.  CAM7 CLUBB-MF plume-area to deep-cloud-fraction factor
    # (CloudConfig.mf_cldfrac_fac, clubb_mf_cldfrac_fac).  None = 10 (CAM7).
    # Needs clubb_mf with cloud_scheme='cam6_clubb'.
    cloud_clubb_mf_cldfrac_fac: float | None = None
    # APPENDED LAST.  CAM7 CLUBB-MF TKE-enhanced entrainment
    # (CLUBBConfig.mf_alphturb, clubb_mf_alphturb).  None = 0 (off); CAM7 = 3.
    # Needs clubb_mf.
    clubb_mf_alphturb: float | None = None
    # APPENDED LAST.  CLUBB_SCALAR_FIELDS member (CLUBBParams.C6rtb).
    clubb_c6rtb: float | None = None
    # minor halogens [pptv] (RRTMGP global means), appended at the tuple end
    hcfc22_pptv: float = 240.0
    ccl4_pptv: float = 75.0
    cf4_pptv: float = 85.0
    cfc11_pptv: float = 220.0
    cfc12_pptv: float = 500.0
    # APPENDED LAST.  ``PhysicsConfig.module_checkpoint``: each physics module
    # call under ``jax.checkpoint`` on the hydrostatic and MPAS lanes (gradient
    # memory; forward values unchanged).  False = no module remat: faster
    # gradients where memory is not the limit.  The spectral lane's physics
    # builder does not read it.
    physics_module_checkpoint: bool = True
    # APPENDED LAST.  MPAS lane only: RRTMGP optics + RTE solve in float32
    # under x64 (the dycore stays fp64; ~2x faster forward).  The other lanes
    # solve RRTMGP in the run precision.  False = fp64 radiation, for gradient
    # runs (fp32 rounding dominates a multi-step gradient).
    mpas_rrtmgp_fp32: bool = True

    # B15/B16 fields appended to preserve existing positional arguments.
    # Delta-scale the SW aerosol optics before mixing (see
    # ``RRTMGPConfig.aerosol_delta_scaling``, issue #2824).  False = off.
    rrtmgp_aerosol_delta_scaling: bool = True
    # CAM's prescribed aerosol as the radiation solver's aerosol (rrtmgp, MPAS
    # lane), REPLACING the external aerosol there (the aerosol-CCN proxy still
    # reads the external one).  Either file switches it on; None = off.
    #   bulk_file: aero_1.9x2.5_L26_2000clim_c091112.nc (13 bulk species,
    #     per-species CAM optics with humidity growth);
    #   strat_file: a CAM zonal-mean three-mode stratospheric sulfate file
    #     (so4mass_a1-3, diamwet_a1-3), read CYCLICAL or SERIAL
    #     (strat_cyclic), cut at CAM's tropopause rule (strat_use_chemtrop:
    #     prescribed_strataero_use_chemtrop) with a smooth width [Pa] (0 = CAM);
    #   physprops_dir: CESM inputdata atm/cam/physprops;
    #   delta_scale: delta-scale the aerosol with CAM's forward-scattering term
    #     before the two-stream solve;
    #   rh_cap_width: smooth width of CAM's min(q/qs, 1) (0 = CAM).
    cam6_radiation_aerosol_bulk_file: str | None = None
    cam6_radiation_aerosol_strat_file: str | None = None
    cam6_radiation_aerosol_strat_cyclic: bool | None = None
    cam6_radiation_aerosol_strat_use_chemtrop: bool | None = None
    cam6_radiation_aerosol_strat_cut_width_pa: float = 1000.0
    cam6_radiation_aerosol_physprops_dir: str | None = None
    cam6_radiation_aerosol_delta_scale: bool | None = True
    cam6_radiation_aerosol_rh_cap_width: float = 0.01
    # Appended to preserve the positional config and checkpoint ABI.
    bechtold_ifs_variant: str = "openifs"  # openifs | icon

    kessler_variant: str = "escomp"  # escomp, icon
    seifert_beheng_variant: str = "gsam_m2005"  # gsam_m2005 | icon_2mom
    # Optional scheme configuration for cloud_scheme='icon_koe'.
    icon_koe: IconCloudCoverConfig | None = None
    bechtold_icon_lpi: bool = False
    bechtold_icon_lfd: bool = False
    icon_2mom_lprogmelt: bool = False
    icon_2mom_luse_mu_Dm_rain: bool = False
    icon_2mom_lwf_bound_width_rel: float | None = None
    # turbulence='icon_tmx': False conserves air, water and energy and smooths the limiters; True selects
    # ICON's own formulas and unsmoothed limiters (surface fluxes stay this repo's in both).
    icon_tmx_exact: bool = False
    # --- CAM6 MG2 options for the faithful deck (appended: positional ABI) ---
    # Droplet activation of morrison_prognostic_droplet_number (modal: dropmixnuc on
    # cam6_aerosol_dir; bulk: ndrop_bam on the CAM radiation aerosol of
    # cam6_radiation_aerosol_bulk_file / _strat_file).
    morrison_droplet_activation: str = "cam6_modal"  # cam6_modal | cam6_bulk
    # RULE 5 log widths of the bulk activation's q_c >= qsmall gate (qc) and
    # max(ast, mincld) floor (cf); 0 = that CAM hard switch.  Read only under cam6_bulk.
    morrison_bulk_activation_qc_log_width: float = 0.01
    morrison_bulk_activation_cf_log_width: float = 0.01
    # MorrisonConfig.mg2_snow_accretes_rain: CAM6 MG2 snow collects rain
    # (pracs/npracs), read only in the CAM6 MG2 mode; default = the leaf (off).
    morrison_mg2_snow_accretes_rain: bool = False
    # MorrisonConfig.cirrus_mixed_phase_standin: "cooper" (default) | "none" |
    # "cam6_bulk" (CAM's bulk-aerosol droplet freezing: Meyers in naai + MG2
    # immersion and contact freezing; needs bulk droplet activation) |
    # "cam6_hetfrz" (CAM6 CMIP6 classical-nucleation freezing on BC and dust,
    # Meyers off; needs prognostic droplet number and hetfrz_aerosol_file);
    # read only under morrison_cirrus_nucleation="cam6_liu_penner".
    morrison_cirrus_mixed_phase_standin: str = "cooper"
    # npz of the CNT freezing aerosol (14 MAM4 constituents, cloud-borne ratio,
    # mode properties) mapped onto the run's cells by
    # scripts/data/build_cam6_hetfrz_aerosol.py; read only under
    # morrison_cirrus_mixed_phase_standin="cam6_hetfrz".  None = unset.
    hetfrz_aerosol_file: str | None = None
    # MorrisonConfig.cirrus_number_cap: "none" (default) | "mg2_nimax" (MG2's
    # cap of the ice-number process tendency at the nuclei limit); read only
    # under morrison_cirrus_nucleation="cam6_liu_penner".
    morrison_cirrus_number_cap: str = "none"
    # MorrisonConfig.hetfrz_T_width_K / hetfrz_rel_width: RULE 5 widths of the
    # cam6_hetfrz switches (temperature [K]; relative band of the value
    # thresholds, mins and maxes); 0 = CAM6's hard switches.  Range [0, 1],
    # checked in validate_strict.
    morrison_hetfrz_T_width_K: float = 0.1
    morrison_hetfrz_rel_width: float = 0.01
    # MorrisonConfig.melt_sharpness [1/K]: RULE 5 sharpness of the switches at
    # the melting point (ramp width = 4/sharpness K: 2 K at the default 2.0);
    # larger = closer to the hard switches of SAM/CAM.  Must be > 0.
    morrison_melt_sharpness: float = 2.0
    # MorrisonConfig.ice_nuc_radius [m]: radius of a new crystal (mass mi0);
    # CAM6 MG2 mi0 uses 1 um (micro_mg_utils.F90:150).
    morrison_ice_nuc_radius: float = 10.0e-6
    # Vertical profile of CH4, N2O, CFC-11, CFC-12 in radiation: "uniform"
    # (default) or "cam_trcmix" (CAM6 ghg_data trcmix, see
    # ``RRTMGPConfig.ghg_profile``).  Needs rrtmgp/rrtmg and external GHG.
    rrtmgp_ghg_profile: str = "uniform"
    # RULE 5 width of trcmix's tropopause min in p/p_trop
    # (``RRTMGPConfig.ghg_trcmix_width``); 0 = CAM's hard min.
    rrtmgp_ghg_trcmix_width: float = 0.01
    # Held radiative heating rescaled by layer mass on every step between
    # radiation calls (CAM's Q*dp hold); False = held in K/s.
    rad_held_heating_mass_rescale: bool = False
    # Floor on the cloud fraction dividing the water path handed to radiation
    # (CloudConfig.rad_incloud_cf_floor; CAM 1e-4).  None => 1e-3.
    cloud_rad_incloud_cf_floor: float | None = None
    # Hydrostatic height form handed to ZM, CLUBB, the orographic drag and
    # the form drag on the MPAS lane: "pressure_thickness" (dz from dp/p_mid,
    # full levels midway between interfaces) or "cam_fv" (CAM finite-volume
    # geopotential_t: log-pressure interfaces, pressure-weighted mid height).
    # KNOWN DIFFERENCE: the land/coupler reference height (lowest_level_height)
    # and the published 2 m temperature keep their own height formulas (lowest
    # level 63.38 m against 63.22 m under cam_fv on the CAM L32 table).
    physics_height_form: str = "pressure_thickness"
    # Saturation curves of the CAM6 physics where they are not CAM's already:
    # CLUBB's liquid curve (CLUBBConfig.saturation_formula: "legoesm" = flatau,
    # "goff_gratch" = gfdl) and the cldfrc2m ice-stratus fraction's three
    # curves (CloudConfig.cam6_saturation_curves).  None = the scheme defaults
    # ("legoesm").  ZM and MG2 use CAM's Goff-Gratch regardless.
    cam_saturation_curves: str | None = None
    # CLUBBConfig.mixing_length_thvm: "host" | "clubb" (CLUBB's own
    # calculate_thvm from the pre-advance PDF liquid).  None = the scheme
    # default ("host").  Prognostic CLUBB with the liquid partition only.
    clubb_mixing_length_thvm: str | None = None
    # CLUBBConfig.host_thetal_form: "cam21" | "cam22" (the host map between T
    # and liquid-water potential temperature).  None = the scheme default
    # ("cam21").  Prognostic CLUBB with the liquid partition only.
    clubb_host_thetal_form: str | None = None
    # CLUBBConfig.rcm_supersat: "off" | "cam21" (vapour above saturation left
    # by the PDF closure becomes cloud water, CESM 2.1).  None = the scheme
    # default ("off").  Prognostic CLUBB with the liquid partition only.
    clubb_rcm_supersat: str | None = None
    # CLUBBConfig.rcm_supersat_rel_width: RULE 5 width of that step's test
    # RH > 1, relative to the saturation mixing ratio [1]; 0 = CESM's hard
    # test.  None = the scheme default (1e-3).  Needs clubb_rcm_supersat="cam21".
    clubb_rcm_supersat_rel_width: float | None = None
    # CLUBBConfig.hydrometeor_mixing: "off" | "cam6" (CLUBB's eddy diffusivity
    # also mixes cloud ice, rain, snow, their numbers, nwfa and nifa).  None = the
    # scheme default ("off").  Prognostic CLUBB on the MPAS lane only.
    clubb_hydrometeor_mixing: str | None = None
    # CAM6 ridge table (scripts/data/build_cam6_ridges.py) for
    # gravity_wave_drag="cam6_ridge"; required by that scheme, unused otherwise.
    oro_ridge_path: str = ""
    # CAM6 ridge scheme (gravity_wave_drag="cam6_ridge"): the CAM6 f09
    # namelist values, one row per CAM6RidgeConfig field of the same name.
    cam6_ridge_n_rdg: int = 10                  # n_rdg_beta
    cam6_ridge_effgw_rdg: float = 1.0           # effgw_rdg_beta
    cam6_ridge_effgw_rdg_max: float = 1.0       # effgw_rdg_beta_max
    cam6_ridge_cd_llb: float = 1.0              # rdg_beta_cd_llb
    cam6_ridge_c_gammamax: float = 2.0          # gw_rdg_C_GammaMax
    cam6_ridge_frx0: float = 2.0                # gw_rdg_Frx0
    cam6_ridge_frx1: float = 3.0                # gw_rdg_Frx1
    cam6_ridge_fr_c: float = 1.0                # gw_rdg_Fr_c (do_divstream)
    cam6_ridge_orohmin_m: float = 0.01          # gw_rdg_orohmin [m]
    cam6_ridge_orostratmin: float = 0.002       # gw_rdg_orostratmin [1/s]
    cam6_ridge_orom2min: float = 0.1            # gw_rdg_orom2min
    cam6_ridge_prndl: float = 0.5               # gw_prndl with use_gw_rdg_beta
    # CAM6 dry adiabatic adjustment of the top 3 layers, first in the physics
    # sequence (dry_adjustment.py, CAM dadadj); gate width [K] is the RULE 5
    # width of its instability test (0 = CAM's hard test).
    cam_dry_adjustment: bool = False
    cam_dry_adjustment_gate_width_K: float = 0.1
    # CAM6 qneg4 dew limiter on the land-coupled MPAS surface flux
    # (turbulence/dew_limiter.py); rel width = RULE 5 band as a fraction of
    # |limit| (0 = CAM's hard max).
    cam_dew_limiter: bool = False
    cam_dew_limiter_rel_width: float = 0.01
    # ZhangMcFarlaneConfig.parcel_heat_capacities (ZM_CHOICE_FIELDS): "legoesm"
    # or "cam6" (CAM's cpliq / cpwv in the parcel entropy).  None = the scheme
    # default.
    zm_parcel_heat_capacities: str | None = None
    # CAM6 h2o_ch4ox_ext_file adapted by scripts/data/adapt_cesm_forcing.py
    # h2o_ch4ox: prescribed H2O source from CH4 oxidation (MPAS column lane);
    # None = off.
    cam6_h2o_ch4ox_file: str | None = None
    # --- appended last (positional ABI) ---
    # npz of the 19 interstitial MAM4 fields and PS on the run's cells, twelve
    # months of one CAM6 year (scripts/data/build_cam6_hetfrz_aerosol.py
    # --cam-h0): the modal activation reads its aerosol there; cam6_aerosol_dir
    # still gives the mode properties.  None = the climatology in that directory.
    cam6_activation_aerosol_file: str | None = None
    # Particles inside droplets at the start of every modal activation call:
    # "zero" (none) or "droplets" (as many as there are droplets, shared among
    # the modes by the file's num_c1..num_c4; needs cam6_activation_aerosol_file).
    cam6_activation_cloudborne: str = "zero"
    # npz of the original CAM6's own monthly particle optics (14 shortwave, 16
    # longwave bands, per Pa) on the run's cells (scripts/data/
    # build_cam6_hetfrz_aerosol.py --optics-out): the radiation solver's aerosol,
    # in place of the bulk and stratospheric files above.  None = those files.
    cam6_radiation_aerosol_optics_file: str | None = None
    # npz of snow and pond water per ice area on the run's cells at the first of
    # each month of one CESM year (scripts/data/build_sea_ice_snow_init.py): the
    # start of sea_ice_albedo_scheme="snow_ponds" where no checkpoint carries
    # them.  None = the ice starts bare.
    sea_ice_snow_init_file: str | None = None
    # Leaves and stems count in the land's brightness also where there is no snow
    # (MultiLayerLandConfig.canopy_two_stream_albedo): CLM5's two-stream over the
    # soil and its snow, area mean over all plant types of the cell.  Off = the wet
    # soil's brightness plus the snow increment through the dominant plant.  Needs
    # land_canopy_snow_masking and land_params_refresh.
    land_canopy_two_stream_albedo: bool = False
    # The radiation gets the surface albedo for visible and near-infrared, beam and
    # diffuse light apart, as CAM6's does, on the MPAS mesh: land
    # (MultiLayerLandConfig.albedo_by_band, with its own snow albedo for ice sheets)
    # and sea ice; open water by beam and diffuse only (dynamic_albedo).
    # Off = one albedo for the whole spectrum.  Needs radiation="rrtmg",
    # land_canopy_two_stream_albedo and sea_ice_albedo_scheme="snow_ponds".
    surface_albedo_by_band: bool = False
    # Heat conductivity and capacity of the soil.  "calibrated" = texture times
    # factors per plant type that were fitted offline to ERA5 skin temperature
    # without an insulating snowpack; the daily swing of the ground's heat uptake is
    # then two thirds of CESM2's (July 57 against 89 W/m2, January 50 against 74).
    # "clm5" = CLM5's formulas (organic matter, frozen water conducts as ice;
    # clm_surface_map.clm5_soil_thermal_config).  Use it together with
    # land_snow_insulation: without it the frozen ground of Alaska loses 42 W/m2 on
    # January nights, against 10 in CESM2.
    # "calibrated_organic" = "calibrated" with the organic matter of the CLM surface file
    # mixed into its minerals (clm_surface_map.calibrated_organic_soil_thermal_config).
    # Production's choice (#3455).
    land_soil_heat_scheme: str = "calibrated"
    # Whose organic matter "calibrated_organic" takes: "clm_surfdata" = ORGANIC of clm_surfdata_path,
    # "surfdata" = organic_matter_kg_m3 of surfdata_path (our map from HWSD2), which production reads.
    land_soil_organic_source: str = "clm_surfdata"
    # Evaporation and heat exchange of the ground under the two-leaf canopy:
    # "sellers" (resistance of the top soil layer by Sellers 1992, a litter resistance,
    # exchange weight exp(-0.5 clumping leaf area)) or "clm5" (dry surface layer of
    # Swenson & Lawrence 2014, no litter, exchange weight exp(-(leaf + stem area)));
    # MultiLayerLandConfig.ground_exchange.
    land_ground_exchange: str = "sellers"
    # Two-leaf canopy: how many plant types of a cell, the largest by area, get their
    # own canopy over the cell's one soil and snow (CanopyConfig.n_plant_types); 1 =
    # the largest type stands for the whole cell.  Five hold 99 % of the plant area.
    land_canopy_plant_types: int = 1
    # ... and leaf capacity, stomatal slope and intercept per plant type:
    # "calibrated" = the two-leaf canopy's own with its Ball-Berry stomata, "clm5" =
    # CLM5's with its Medlyn stomata at the leaf surface (CanopyConfig.plant_constants).
    land_canopy_plant_constants: str = "calibrated"
    # MorrisonConfig.sed_cfl_substeps_width: RULE 5 width [sub-steps] of the jump
    # of the whole-number fall sub-step counts (morrison_sed_cfl_substeps=True); 0 =
    # MG2's whole numbers.  Range [0, 1], checked in validate_strict.
    morrison_sed_cfl_substeps_width: float = 0.1
    # Options of microphysics="thompson_aerosol" (WRF mp_physics=28): start
    # profiles, surface sources, the ice-nuclei seeding layer and the choice
    # between the smooth form and WRF's own switches, all of
    # microphysics.config.ThompsonAerosolConfig.  None = that class's defaults.
    thompson_aerosol: ThompsonAerosolConfig | None = None
    # Options of microphysics="thompson" (WRF mp_physics=8), above all smoothing:
    # "smooth" (default: water budget closed, differentiable) or "wrf" (bit for
    # bit): microphysics.config.ThompsonConfig.  None = that class's defaults.
    thompson: ThompsonConfig | None = None
    # Ice sheets of the multilayer land: None = deep ice with the heat capacity the
    # offline fit raised 3.45 times; a density [kg/m3] = snow and firn as in CLM5
    # (land.clm_surface_map.firn_glacier_thermal).  Under the same yearly cycle of
    # skin temperature the ground's heat flux then swings a third as much.
    land_ice_sheet_firn_density_kg_m3: float | None = None
    # Layers of the five-layer snowpack (land_snow_scheme="layered"): "equal_mass" =
    # five of equal mass, conductivity after Sturm (1997), meltwater up to 5 % of the ice;
    # "clm5" = thin upper layers as CLM5 keeps them (at most 1.5, 3.2, 6.8 and 14.2 cm),
    # its conductivity (Jordan 1991: better in light snow) and its store of meltwater in
    # the pores (1.5 to 6 times as much), which refreezes at night (SnowColumnConfig).
    land_snow_layers: str = "equal_mass"
    # MorrisonConfig.mg2_berg_eff_factor = CAM micro_mg_berg_eff_factor; read
    # only on the MG2 snow path (needs morrison_warm_rain_incloud).
    morrison_mg2_berg_eff_factor: float = 1.0
    # Segment-tail saturation adjustment (runs only with microphysics='none'):
    # width [fraction of q_sat] of the C1 smoothing at saturation.
    # Default 1/300 (3-way re-vote 2026-11-06); 0.0 = the exact adjustment.  See
    # microphysics._warm_rain.saturation_adjustment_increment (KNOWN DIFFERENCE).
    sat_adjust_rh_width: float = SEGMENT_SAT_ADJUST_RH_WIDTH
    # Who absorbs the sunlight that the two-leaf canopy does not reflect: "ryu" =
    # exponential extinction in clumped leaves, the ground takes the rest; "clm5" =
    # CLM5's two-stream over the leaves and stems above the snow, between sunlit leaves,
    # shaded leaves and the (snowy) ground (CanopyConfig.sw_scheme).
    land_canopy_sw_scheme: str = "ryu"
    # Brightness of the five-layer snowpack: "age" = one number for all light, falling
    # with the time since the last snowfall; "snicar" = CLM5's, by band and for direct and
    # diffuse light, from the size of the grains (which grow with warmth, temperature
    # gradient and meltwater) and from the soot and dust on the snow, which the surface
    # file brings (soot_deposition, dust_deposition); SnowColumnConfig.albedo.
    land_snow_albedo_scheme: str = "age"
    # Cloud covers as CAM6 carries them (CloudConfig.cam6_carried_cover): radiation
    # reads the ice cover of the last macrophysics sub-step, its stratosphere above
    # the tropopause of the column, and the next step's deep convection evaporates
    # its rain outside the total cloud cover.  False: the ice cover is computed again
    # for radiation, its stratosphere above a fixed curve of latitude, and convection
    # reads the liquid cover.  cloud_scheme='cam6_clubb' on the MPAS lane.
    cloud_cam6_carried_cover: bool = False
    # Air the surface laws of sea, sea ice and land read (SurfaceLayerConfig.
    # coupler_air).  True: as CESM's coupler, the lowest layer after the radiation of
    # the step before, held through the turbulence sub-steps, with the air density and
    # surface humidities of CESM's flux laws; the form drag then follows radiation.
    # False: the current air, computed again in every sub-step.
    # surface_bulk_scheme='large_yeager_cesm' with the interactive land on the MPAS lane.
    surface_coupler_air: bool = False
    # Latent heats the two-leaf land charges: False = at the surface's temperature; True =
    # CLM5's constants, the values at freezing (CanopyConfig.constant_latent_heat).
    land_constant_latent_heat: bool = False
    # CLUBBConfig.levels: "release" | "cesm" (which release of CLUBB is followed: "cesm" =
    # the one inside CESM 2.1 and 2.2, which leaves the heat and water flux above the lowest
    # layer undamped in stable air, closes the cloud at the ground with the lowest layer's
    # pressure and keeps the trace of cloud water under a cloud base).  None = the scheme
    # default ("release").
    # Prognostic CLUBB only.
    clubb_levels: str | None = None
    # CLUBBConfig.friction_heating: "local" | "column" (the heat of the wind energy lost to
    # turbulence: into the layer that lost it, or evenly over the mixed column as in CAM).
    # None = the scheme default ("local").  Prognostic CLUBB only.
    clubb_friction_heating: str | None = None
    # MorrisonConfig.mg2_cam_inputs: MG2 on the density without vapour and with new crystals
    # that keep their number where the vapour limits their mass, as inside CAM6.  Read only
    # in the CAM6 MG2 mode (morrison_warm_rain_incloud).
    morrison_mg2_cam_inputs: bool = False
    # Ozone above the model top (rrtmgp_overhead_layer): True = CAM6's rule, from the value it
    # gives the top interface linearly in ln p to 0 at 0.5 hPa; False = the ozone source's own
    # profile up to 0 Pa.
    cam6_ozone_above_top: bool = False

    # Terrain of cells without any land: 0 (True, as before) or the topography file's own
    # height (False, as CESM, whose terrain is not cut at the coast of its land fraction).
    # A topography file without topo_smoothing only: that filter stops at the coast.
    topo_zero_over_sea: bool = True
    # Water that stands on the land.  "pond" = up to 50 mm over the whole column; "clm5" =
    # CLM5's: rain and meltwater run off a saturated part of the ground, ice in the top soil
    # holds back what may enter, the rest stands on a part of the cell, runs off from a depth
    # set by the slope and freezes into the snow.  Reads saturated_area and topographic_slope
    # from the surface file; MultiLayerLandConfig.surface_water_scheme.
    land_surface_water_scheme: str = "pond"
    # Schedule of the two-leaf canopy's Newton solve: this many iterations over all columns,
    # then the unsolved ones in batches of this size up to land_canopy_max_iters.  Same
    # answers; cheaper where few columns are slow, as one batch runs to its slowest column.
    # None = the land CanopyConfig value (0 = one batch); needs land_canopy_solve_group 0.
    land_canopy_compact_initial_passes: int | None = None
    land_canopy_compact_batch_size: int | None = None
    # A canopy left without a root gets a second attempt, started from the best of this
    # many steps taken as CLM5's leaf iteration takes them (its own limit is 40).
    # None = the land CanopyConfig value (0 = off); needs a batch size above.
    land_canopy_retry_steps: int | None = None
    # CLUBBConfig.surface_stress: "vector" | "implicit" (the coupled surface stress as an
    # explicit source, or as CLUBB's own drag on the new wind).  None = the scheme default.
    clubb_surface_stress: str | None = None
    # Retention and conductivity of soil water: "reference" = van Genuchten of the reference
    # soil of each texture class, one per column; "clm5" = CLM5's per layer, minerals mixed
    # with organic matter (clm_surface_map.clm5_soil_hydraulics_config), supercooled water,
    # frozen soil that conducts with its liquid water, the plants' wilting point and field
    # capacity at the same suctions.  Needs a soil start file made with it.
    land_soil_water_scheme: str = "reference"
    # What holds the leaves back in dry soil (CanopyConfig.plant_water_stress): "soil" = the
    # water of the root zone between two limits; "hydraulics" = CLM5's flow of water through
    # roots, stem and leaves.  Needs CLM5's plant constants and more than one plant type.
    land_plant_water_stress: str = "soil"
    # Rain or snow on the land: "air" = as the atmosphere delivers it; "clm5" = sorted again
    # by the temperature of the lowest air, all snow at 0 degC, all rain at 2 degC, the heat
    # of fusion of the change goes to the air (MultiLayerLandConfig.rain_snow_split).
    land_rain_snow_split: str = "air"
    # Ground that snow covers in part: "shared" = snow and bare soil get the ground's mean heat
    # per area; "own" = each its own sunlight and surface flux, as CLM5
    # (MultiLayerLandConfig.snow_ground_heat).
    land_snow_ground_heat: str = "shared"
    # Layers and lower end of the land's soil: "calibrated" = the layers of the land set-up, water
    # drains freely through the bottom; "clm5" = CLM5's 20 layers over 8.6 m and 5 of rock, the
    # depth to bedrock of the CLM surface file (zbedrock), a water table on it that drains sideways
    # (land.water_table).  Needs a soil start file made with it.
    land_soil_column: str = "calibrated"

    def _liquid_partition_resolved(self) -> bool:
        """Is CLUBB's cloud-liquid exchange selected, by ANY route?

        Not the experiment flag alone: an authoritative ``turbulence_override``
        can carry ``TurbulenceConfig(liquid_partition=True)`` without it ever being
        set, and that route reached a validated, built model with both
        radiative condensate floors still active (codex).

        OPEN BEFORE THIS IS ENABLED ANYWHERE, both from the round-3 reviews and
        neither closed here:

        * the optics cover accounting.  The arm this lever targets carries MORE
          cloud cover than the baseline (61.5 % against 52.2 % over the arms'
          identical first 20 days) and still reflects 14.5 W/m2 LESS sunlight,
          with clear-sky fluxes matching to 0.3.  Under the standard accounting
          more cover at fixed grid-mean water should reflect MORE, so either the
          liquid mass really is the deficit (which this lever addresses) or the
          radiation is fed an in-cloud optical depth and treats it as a
          grid-mean one (which it does not).  Read where cover enters optical
          depth versus albedo before crediting any radiative effect to this.
        * ``clubb_dt`` reconciliation across the host sub-steps, which becomes
          load-bearing because the guard above forces the macro/micro sub-cycle
          on wherever this is enabled.

        A future change that turns this on has to confront both.
        """
        if self.clubb_liquid_partition:
            return True
        _ov = self.turbulence_override
        if _ov is not None and getattr(_ov, "scheme", None) == "clubb":
            return bool(getattr(_ov, "liquid_partition", False))
        return False

    @property
    def column_loop_lane(self) -> bool:
        """True when the run executes the MPAS lane's physics loop, which
        consumes the whole ExperimentConfig surface: the MPAS dycore itself,
        or the FV3 duo as that loop's dynamics operator (route A,
        ``dycore.column_lane``; what the column model cannot honour
        is refused by name in its factory).  The lane-keyed guards in
        :meth:`validate_strict` read this, not the discretization string."""
        d = self.dycore
        return (d.discretization == "mpas"
                or normalize_grid_type(self.grid.grid_type) == "mpas"
                or bool(d.column_lane))

    def validate_icon_tmx_lane(self) -> None:
        if self.icon_tmx_exact and (self.turbulence != "icon_tmx" or self.turbulence_override is not None):
            raise ValueError("icon_tmx_exact needs turbulence='icon_tmx' without a turbulence_override "
                             "(which carries its own icon_exact)")
        if self.turbulence != "icon_tmx":
            return
        d = self.dycore
        if not (d.model_type == "nonhydrostatic" and d.discretization == "icon" and d.column_lane):
            raise ValueError(
                "turbulence='icon_tmx' mixes the native state of the ICON-grid nonhydrostatic model: it needs "
                "dycore.model_type='nonhydrostatic', discretization='icon' and column_lane=True")
        if self.physics_parameterization != "none":
            raise ValueError("icon_tmx cannot run under joint learned physics, which replaces "
                             "the column turbulence kernel that hands it the surface fluxes")
        kernel = getattr(getattr(self.turbulence_override, "icon_tmx", None), "kernel", None)
        if kernel is not None and not (kernel.use_louis_land and kernel.use_louis_ice):
            raise ValueError("icon_tmx: use_louis_land / use_louis_ice = False need the land and ice "
                             "fractions, which this lane does not hand over yet")

    def validate_icon_vdiff_lane(self) -> None:
        if self.turbulence != "icon_vdiff":
            return
        if self.grid.nlev < 3:
            raise ValueError("icon_vdiff requires at least three levels")
        if self.dycore.model_type == "nonhydrostatic":
            if self.dycore.discretization == "icon":
                raise ValueError(
                    "icon_vdiff on ICON-NH requires conservative moist remapping "
                    "of turbulent water, momentum and enthalpy fluxes. The "
                    "ICON-NH column apply accepts sedimentation transport only.")
            raise ValueError("icon_vdiff: the nonhydrostatic CD-grid drops PhysicsState "
                             "between stages and steps")
        if self.dycore.discretization == "fv3_duo" and not self.dycore.column_lane:
            raise ValueError("icon_vdiff on FV3-duo needs dycore.column_lane=True; "
                             "the lean solver runs only Held-Suarez and dynamics")
        if self.dycore.discretization == "speedy":
            raise ValueError("icon_vdiff: the SPEEDY physics path has no TTE carry")
        if self.physics_parameterization != "none":
            raise ValueError("icon_vdiff cannot run under joint learned physics, "
                             "which replaces the column turbulence kernel")
        if self.use_multilayer_land and self.land_surface_scheme == "clm_ml":
            raise ValueError("icon_vdiff requires native land exchange velocities; "
                             "land_surface_scheme='clm_ml' does not export them")

    def validate_strict(self) -> None:
        """Raise ValueError for invalid parameter values.

        Called before simulation start to catch configuration errors
        early, before JIT compilation or data loading.
        """
        g = self.grid
        d = self.dycore
        # First, so no later check reads a bool as 1.0/0.0 (#2708).
        refuse_bool_floats(self)
        errors: list[str] = []
        from legoesm.driver.orbit import validate_orbit_fields
        try:
            validate_orbit_fields(self)
        except ValueError as exc:
            errors.append(str(exc))
        if self.physics_gradient is not None:
            from legoesm.driver.physics_pipeline import physics_gradient_config_for
            try:
                _pg = physics_gradient_config_for(self)
            except ValueError as exc:
                errors.append(str(exc))
            else:
                _idle = [m for m in _pg.freeze_modules if getattr(self, m) == "none"]
                if _idle:
                    errors.append(
                        f"physics_gradient.freeze_modules lists {_idle}, whose scheme "
                        "is 'none' in this run (nothing to freeze)")
                if _pg != type(_pg)() and not (d.column_lane or g.grid_type == "mpas"):
                    errors.append(
                        "physics_gradient is wired on the column lane only (an MPAS "
                        "grid or dycore.column_lane); this lane would ignore "
                        f"{self.physics_gradient!r}")
        if self.geography:
            from legoesm.grids.geography import REGRID_MODES
            if self.geography_regrid not in REGRID_MODES:
                errors.append(f"geography needs geography_regrid in {REGRID_MODES}, "
                              f"got {self.geography_regrid!r}")
            _geo_clash = [f for f, unset in (
                ("topography", self.topography == "flat"),
                ("land_mask_path", not self.land_mask_path),
                ("surfdata_path", not self.surfdata_path),
                ("clm_surfdata_path", not self.clm_surfdata_path),
                ("land_fraction_source", self.land_fraction_source == "topography"))
                if not unset]
            if _geo_clash:
                errors.append(f"geography replaces {', '.join(_geo_clash)}; drop them")
            if (self.geography_barrier_width_cells < 1
                    or self.geography_barrier_width_cells % 2 == 0):
                errors.append("geography_barrier_width_cells must be odd and >= 1, got "
                              f"{self.geography_barrier_width_cells}")
        elif self.geography_regrid or self.geography_barrier_width_cells != 1:
            errors.append("geography_regrid / geography_barrier_width_cells need geography")
        if self.cam_saturation_curves is not None:
            if self.cam_saturation_curves not in CAM_SATURATION_CURVES:
                errors.append(
                    "cam_saturation_curves must be one of "
                    f"{tuple(CAM_SATURATION_CURVES)}; got "
                    f"{self.cam_saturation_curves!r}")
            elif self.turbulence != "clubb" or self.cloud_scheme != "cam6_clubb":
                errors.append(
                    "cam_saturation_curves selects the curves of CLUBB and of "
                    "the cam6_clubb ice-stratus fraction; got turbulence="
                    f"{self.turbulence!r}, cloud_scheme={self.cloud_scheme!r} "
                    "(it would be partly or wholly inert)")
        for _f in CLUBB_HOST_CHOICES:
            _v = getattr(self, _f)
            if _v is None:
                continue
            if _v not in CLUBB_HOST_CHOICES[_f][1]:
                errors.append(f"{_f} must be one of {CLUBB_HOST_CHOICES[_f][1]}; "
                              f"got {_v!r}")
            elif (self.turbulence != "clubb" or not self.clubb_prognostic
                    or (_f in CLUBB_LIQUID_CHOICES and not self.clubb_liquid_partition)
                    or self.turbulence_override is not None):
                errors.append(
                    f"{_f} is read only by prognostic CLUBB"
                    + (" with the liquid partition" if _f in CLUBB_LIQUID_CHOICES else "")
                    + f"; got turbulence={self.turbulence!r}, "
                    f"clubb_prognostic={self.clubb_prognostic!r}, "
                    f"clubb_liquid_partition={self.clubb_liquid_partition!r}"
                    + (" and a turbulence_override, which bypasses the "
                       "threading" if self.turbulence_override is not None else "")
                    + " (it would be inert)")
        if self.clubb_rcm_supersat_rel_width is not None:
            if self.clubb_rcm_supersat != "cam21":
                errors.append("clubb_rcm_supersat_rel_width needs clubb_rcm_supersat='cam21'; "
                              f"got {self.clubb_rcm_supersat!r} (it would be inert)")
            from legoesm.core.smooth import validate_smoothing_width
            try:
                validate_smoothing_width("clubb_rcm_supersat_rel_width",
                                         self.clubb_rcm_supersat_rel_width)
            except ValueError as exc:
                errors.append(str(exc))
        if self.physics_height_form not in ("pressure_thickness", "cam_fv"):
            errors.append(
                "physics_height_form must be one of ('pressure_thickness', "
                f"'cam_fv'); got {self.physics_height_form!r}")
        elif self.physics_height_form == "cam_fv":
            if (g.grid_type != "mpas" or d.discretization != "mpas"
                    or d.model_type != "hydrostatic" or d.column_lane):
                errors.append("physics_height_form='cam_fv' requires native "
                              "hydrostatic MPAS physics (the only lane wired)")
            if g.vertical_coord != "cam_l32":
                errors.append(
                    "physics_height_form='cam_fv' takes the log of the top "
                    "interface pressure and is audited on vertical_coord="
                    "'cam_l32' only (top 225.5 Pa); got "
                    f"{g.vertical_coord!r}")
            if (self.convection != "zhang_mcfarlane" or self.turbulence != "clubb"
                    or self.gravity_wave_drag not in ("mcfarlane", "cam6_ridge", "none")):
                errors.append(
                    "physics_height_form='cam_fv' is audited for convection="
                    "'zhang_mcfarlane', turbulence='clubb' and gravity_wave_drag="
                    "'mcfarlane' / 'cam6_ridge' only; got "
                    f"convection={self.convection!r}, turbulence={self.turbulence!r}, "
                    f"gravity_wave_drag={self.gravity_wave_drag!r}")
        if not isinstance(self.tofd_beljaars, bool):
            errors.append("tofd_beljaars must be bool")
        if self.tofd_beljaars:
            if (g.grid_type != "mpas" or d.discretization != "mpas"
                    or d.model_type != "hydrostatic" or d.column_lane):
                errors.append("tofd_beljaars requires native hydrostatic MPAS physics")
            if not self.tofd_sgh30_path or not os.path.isfile(self.tofd_sgh30_path):
                errors.append("tofd_beljaars requires an existing tofd_sgh30_path")
            if (len(self.tofd_sgh30_sha256) != 64 or any(
                    x not in "0123456789abcdef" for x in self.tofd_sgh30_sha256)):
                errors.append("tofd_beljaars requires tofd_sgh30_sha256")
            if (self.tofd_sgh30_path and os.path.isfile(self.tofd_sgh30_path)
                    and len(self.tofd_sgh30_sha256) == 64):
                from legoesm.grids.topography import load_tofd_sgh30
                try:
                    load_tofd_sgh30(None, self.tofd_sgh30_path, self.tofd_sgh30_sha256)
                except (ValueError, OSError) as exc:
                    errors.append(f"tofd_sgh30_path: {exc}")
        if self.tofd_beljaars and self.microphysics == "ifs_cloudsc":
            errors.append("tofd_beljaars cannot use ifs_cloudsc's prior-state turbulence split")
        try:
            validate_tofd_parameters(self.tofd)
        except ValueError as exc:
            errors.append(str(exc))
        if (normalize_grid_type(g.grid_type) == "cubed_sphere"
                and d.discretization != "fv3_duo"):
            errors.append(
                "Cubed-sphere atmosphere requires dycore.discretization='fv3_duo'; "
                f"retired or unsupported selection {d.discretization!r}.")
        # The faithful IFS convection hands its detrained rain and snow
        # (PSNDE) to the host's rain and snow species (user 2026-10-28, R12):
        # only schemes that carry and process both may run it.  p3's snow
        # slot holds rime, fast_sbm's ice slots stay zero, seifert_beheng is
        # liquid only, the ML emulator's layout is generic.
        # ifs_cloudsc takes the detrained precipitation itself, through the
        # CUMASTRN hand-off (vote VC2/A7').
        if self.bechtold_ifs_variant not in ("openifs", "icon"):
            errors.append(f"Unknown bechtold_ifs_variant {self.bechtold_ifs_variant!r}")
        if self.bechtold_ifs_variant == "icon" and not self.bechtold_use_ifs_ascent:
            errors.append("bechtold_ifs_variant='icon' requires bechtold_use_ifs_ascent=True")
        if ((self.bechtold_icon_lpi or self.bechtold_icon_lfd)
                and (self.convection != "bechtold" or self.bechtold_ifs_variant != "icon")):
            errors.append("bechtold_icon_lpi and bechtold_icon_lfd require "
                          "convection='bechtold' with bechtold_ifs_variant='icon'")
        if (self.convection == "bechtold" and self.bechtold_use_ifs_ascent
                and self.microphysics not in ("morrison", "thompson",
                                              "thompson_aerosol",
                                              "ifs_cloudsc")):
            errors.append(
                f"bechtold_use_ifs_ascent needs a microphysics that carries "
                f"rain and snow (morrison, thompson, thompson_aerosol, "
                f"ifs_cloudsc) for the "
                f"detrained precipitation, not {self.microphysics!r}")
        # IFS CLOUDSC reads CUMASTRN's raw detrainment and mass fluxes (vote
        # VC19a: refuse any other convection), and only the MPAS column lane
        # carries its advected cloud fraction (vote VC16b: the compiled
        # cube/lat-lon and spectral lanes refuse it; follow-up).
        if self.microphysics == "ifs_cloudsc":
            if self.bechtold_ifs_variant == "icon":
                errors.append("microphysics='ifs_cloudsc' requires bechtold_ifs_variant='openifs'")
            if not (self.convection == "bechtold"
                    and self.bechtold_use_ifs_ascent):
                errors.append(
                    "microphysics='ifs_cloudsc' needs the faithful IFS "
                    "convection (convection='bechtold' with "
                    "bechtold_use_ifs_ascent=True), whose raw PLUDE/PLUDELI/"
                    "PSNDE/PMFU/PMFD/PLU/LDCUM/KTYPE it reads; got "
                    f"convection={self.convection!r}, bechtold_use_ifs_ascent="
                    f"{self.bechtold_use_ifs_ascent!r}")
            if self.cld_macmic_num_steps != 1:
                errors.append(
                    "microphysics='ifs_cloudsc' runs CLOUDSC once per physics "
                    "step after the convection (the IFS order, vote VC23): "
                    "needs cld_macmic_num_steps=1, got "
                    f"{self.cld_macmic_num_steps!r}")
            if not self.column_loop_lane:
                errors.append(
                    "microphysics='ifs_cloudsc' runs only on the MPAS column "
                    "lane (MPAS dycore or the FV3-duo column lane), which "
                    "advects its cloud_fraction_ifs tracer; the compiled "
                    "cube/lat-lon and spectral lanes do not carry it "
                    "(follow-up)")
        from legoesm.core.tracers import N_INACT_INFO, option_tracers
        options = option_tracers(self)
        closed_duo = d.discretization == "fv3_duo" and not d.column_lane
        icon_cloudice = self.microphysics == "icon_cloudice" or options == (N_INACT_INFO,)
        icon_kessler = self.microphysics == "kessler" and self.kessler_variant == "icon"
        if d.column_lane and d.discretization == "icon" and options:
            from legoesm.atmosphere.dynamics.gcm.icon_nh_column import (
                require_interface_sedimentation_fluxes,
            )
            try:
                require_interface_sedimentation_fluxes(self)
            except ValueError as exc:
                errors.append(str(exc))
        elif ((icon_cloudice or icon_kessler) and d.model_type == "nonhydrostatic"
                and not d.column_lane and not closed_duo):
            errors.append(
                "This ModelDriver nonhydrostatic selection does not initialize "
                "the dycore's native prognostic state or route native "
                "microphysics tendencies. Use the dedicated NH/CRM driver or "
                "the ICON-NH column lane with a supported scheme.")
        elif closed_duo and icon_cloudice and not options:
            errors.append(
                f"microphysics={self.microphysics!r} is unavailable on closed FV3-duo. "
                "Select a supported column lane.")
        if not self.column_loop_lane:
            for _wms in ("ifs_wms", "icon_wms"):
                if _wms not in self.gravity_wave_drag.split("+"):
                    continue
                # Worded without the field name: the lane depends on other
                # flags, so parse_gwd_spec's single-flag probe must not fire.
                errors.append(
                    f"{_wms} drag runs only on the MPAS column lane, which "
                    "carries its retained wind tendencies")
            if self.ifs_methox:
                errors.append(
                    "ifs_methox runs only on the MPAS column lane")
            if self.cam6_h2o_ch4ox_file:
                errors.append(
                    "cam6_h2o_ch4ox_file runs only on the MPAS column lane")
            if self.cam_dry_adjustment:
                errors.append(
                    "cam_dry_adjustment runs only on the MPAS column lane")
            if self.cam_dew_limiter:
                errors.append(
                    "cam_dew_limiter runs only on the MPAS column lane")
        if self.cam6_h2o_ch4ox_file and self.ifs_methox:
            errors.append(
                "ifs_methox and cam6_h2o_ch4ox_file are both methane water "
                "sources; select one")
        if self.ozone_chem_variant not in ("ifs", "icon"):
            errors.append(f"Unknown ozone_chem_variant {self.ozone_chem_variant!r}")
        if self.ozone_chem_variant == "icon" and not self.ifs_ozone_chem:
            errors.append("ozone_chem_variant=icon requires ifs_ozone_chem")
        if self.ifs_ozone_chem and (not self.column_loop_lane
                                    or bool(self.dycore.column_lane)):
            errors.append(
                "ifs_ozone_chem runs only on the MPAS dycore lane, which "
                "carries the o3_ifs tracer (not the FV3-duo column lane)")
        _mesh_file = getattr(g, "mpas_mesh_file", "")
        _mesh_sha = getattr(g, "mpas_mesh_sha256", "")
        if _mesh_file and normalize_grid_type(g.grid_type) != "mpas":
            errors.append(
                f"mpas_mesh_file={_mesh_file!r} is only valid with grid_type "
                f"'mpas', not {g.grid_type!r}")
        if _mesh_file and not _mesh_sha:
            errors.append(
                f"mpas_mesh_file={_mesh_file!r} needs mpas_mesh_sha256 (the "
                "hash printed by scripts/data/save_mpas_mesh.py); a run "
                "never loads an unpinned mesh")
        if _mesh_sha and not _mesh_file:
            errors.append(
                "mpas_mesh_sha256 is set but mpas_mesh_file is empty; the "
                "pin would be ignored")
        if (str(self.subgrid_orography_path).endswith(".npz")
                and self.turbulence == "ifs_vdf"):
            errors.append(
                "turbulence='ifs_vdf' reads SSO_STDH_FILT from a netCDF "
                "subgrid_orography_path; a per-cell .npz file carries only sgh")
        if self.turbulence == "ifs_vdf":
            from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
                gwd_scheme_is_orographic)
            if gwd_scheme_is_orographic(str(self.gravity_wave_drag)):
                errors.append(
                    "turbulence='ifs_vdf' carries the IFS subgrid-orography drag; "
                    f"gravity_wave_drag={self.gravity_wave_drag!r} has an orographic "
                    "part too (double-counted orographic drag)")
            if self.tofd_beljaars:
                errors.append(
                    "turbulence='ifs_vdf' carries the Beljaars turbulent form drag; "
                    "tofd_beljaars=True would apply it twice (double-counted form drag)")
        if getattr(g, "mpas_mesh_variable", False) and not _mesh_file:
            errors.append(
                "mpas_mesh_variable is set but mpas_mesh_file is empty; a "
                "variable mesh is only loaded from a saved file")
        if self.land_fraction_source not in ("topography", "era5", "zero"):
            errors.append(
                f"land_fraction_source must be topography, era5 or zero, got "
                f"{self.land_fraction_source!r}")
        elif self.land_fraction_source != "topography":
            if self.grid.grid_type != "latlon":
                errors.append(
                    f"land_fraction_source={self.land_fraction_source!r} is only "
                    f"supported on the lat-lon grid, not {self.grid.grid_type!r}")
            if (self.land_fraction_source == "era5"
                    and not self.land_fraction_era5_zarr):
                errors.append("land_fraction_source='era5' needs "
                              "land_fraction_era5_zarr (no default store)")
            if self.land_mask_path:
                errors.append(
                    f"land_mask_path={self.land_mask_path!r} and "
                    f"land_fraction_source={self.land_fraction_source!r} name "
                    "two coastlines; drop one")
            if (self.land_fraction_source == "zero"
                    and (self.use_multilayer_land or self.slab_land_active)):
                errors.append(
                    "land_fraction_source='zero' with a land tile "
                    "(use_multilayer_land / slab_land_active): land physics "
                    "on no land")
        errors.extend(prescribed_land_errors(self))
        # Owner decision 2026-08-16: conserving form always, and any
        # NON-conserving form must ANNOUNCE itself when invoked. These are
        # warnings, not errors — the legacy/exception paths stay selectable
        # for bit-comparison and for the documented MSE-vs-water trade-off.
        import logging as _logging
        _wlog = _logging.getLogger(__name__)
        global _CLUBB_LITE_WARNED
        if self.turbulence == "clubb_lite" and not _CLUBB_LITE_WARNED:
            from legoesm.atmosphere.physics.turbulence.config import (
                CLUBB_LITE_STANDIN_NOTE,
            )
            _wlog.warning(CLUBB_LITE_STANDIN_NOTE)
            _CLUBB_LITE_WARNED = True
        if not d.mpas_conservative_tracer_clamp:
            _wlog.warning(
                "NON-CONSERVING form selected: "
                "mpas_conservative_tracer_clamp=False restores the plain "
                "max(q, 0) tracer clamp, which CREATES mass at every "
                "transport undershoot (+30 kg/m2/yr of water measured on "
                "the AMIP century). Legacy bit-comparison mode only.")
        # energy_consistent_moisture_clip creates water only in the dycore
        # hard floor; the factory announces it where that floor runs
        # (warn_if_vapour_floor_creates_water).
        if g.resolution <= 0:
            errors.append(f"grid.resolution must be > 0, got {g.resolution}")
        if g.nlev <= 0:
            errors.append(f"grid.nlev must be > 0, got {g.nlev}")
        if g.p_top_Pa <= 0:
            errors.append(f"grid.p_top_Pa must be > 0, got {g.p_top_Pa}")
        if g.vertical_coord == "sigma":
            if not (0.0 < g.sigma_top < 1.0):
                errors.append(
                    f"grid.sigma_top must be in (0, 1) on the sigma lane (got {g.sigma_top})")
            if not (g.sigma_top < g.sigma_refine < 1.0):
                errors.append(
                    f"grid.sigma_refine must lie in (sigma_top, 1) (got {g.sigma_refine})")
            if not (g.sigma_refine_width > 0.0 and math.isfinite(g.sigma_refine_width)):
                errors.append(
                    f"grid.sigma_refine_width must be > 0 (got {g.sigma_refine_width})")
            if g.sigma_layout not in ("standard", "l30_trop_logstrat"):
                errors.append(
                    "grid.sigma_layout must be 'standard' or 'l30_trop_logstrat' "
                    f"(got {g.sigma_layout!r})")
            elif g.sigma_layout == "l30_trop_logstrat":
                if g.nlev < 28:
                    errors.append(
                        f"grid.sigma_layout 'l30_trop_logstrat' needs nlev >= 28 (got {g.nlev})")
                if not (0.0 < g.sigma_top <= 0.05):
                    errors.append(
                        "grid.sigma_layout 'l30_trop_logstrat' needs 0 < sigma_top <= 0.05 "
                        f"(grids.vertical.L30_LOGSTRAT_SIGMA_TOP_MAX; got {g.sigma_top})")
                if g.tropopause_refine != 1.0:
                    errors.append(
                        "grid.sigma_layout 'l30_trop_logstrat' keeps the L30 troposphere and "
                        f"cannot combine with tropopause_refine={g.tropopause_refine}")
            if g.p_top_Pa != 200.0 or g.stretching != 2.0:
                errors.append(
                    "grid.p_top_Pa and grid.stretching are hybrid-only fields and are inert "
                    "on the sigma lane; leave them at their defaults (200.0, 2.0) and set "
                    "grid.sigma_top instead")
            if g.transition_exponent != 3:
                errors.append(
                    "grid.transition_exponent is a hybrid-only field and is inert on the "
                    f"sigma lane; leave it at its default 3 (got {g.transition_exponent})")
        elif (g.vertical_coord == "hybrid"
                and g.transition_exponent not in (2, 3)):
            # 1 is pure sigma spelled as a hybrid (use vertical_coord='sigma'
            # instead, which is the tested lane); >3 makes the negative-mass
            # threshold worse, not better.
            errors.append(
                "grid.transition_exponent must be 2 or 3 on the hybrid lane "
                f"(got {g.transition_exponent}); 2 admits p_s down to ~498 hPa "
                "(~5870 m of orography), 3 only to ~664 hPa (~3450 m). For a "
                "pure sigma coordinate use vertical_coord='sigma'.")
        elif g.vertical_coord == "hybrid" and g.sigma_top != 0.01:
            errors.append(
                "grid.sigma_top is inert on the hybrid lane, which uses p_top_Pa/"
                f"stretching; leave it at its default 0.01 (got {g.sigma_top})")
        elif g.vertical_coord == "hybrid" and g.sigma_layout != "standard":
            errors.append(
                f"grid.sigma_layout={g.sigma_layout!r} is inert on the hybrid lane")
        elif g.vertical_coord == "cam_l32":
            # The CAM6 table fixes every interface: nlev, top and spacing are
            # not free, and the analytic-hybrid / sigma knobs would be inert.
            if g.nlev != 32:
                errors.append(
                    f"grid.vertical_coord='cam_l32' is the CAM6 32-level table; nlev must be 32 (got {g.nlev})")
            if (g.p_top_Pa != 200.0 or g.stretching != 2.0 or g.sigma_top != 0.01
                    or g.sigma_layout != "standard" or g.tropopause_refine != 1.0):
                errors.append(
                    "grid.p_top_Pa/stretching/sigma_top/sigma_layout/tropopause_refine are inert "
                    "on vertical_coord='cam_l32' (the table fixes them); leave them at their defaults")
        elif g.vertical_coord == "speedy":
            # SPEEDY's own sigma tables (speedy_pe.SPEEDY_HALF_LEVELS): only
            # the SPEEDY dycore runs them, and the tables fix every interface.
            if g.nlev not in (5, 7, 8):
                errors.append(
                    f"grid.vertical_coord='speedy' has the kx 5/7/8 tables; got nlev={g.nlev}")
            if self.dycore.discretization != "speedy":
                errors.append(
                    "grid.vertical_coord='speedy' is the SPEEDY dycore's level table; "
                    f"dycore.discretization is {self.dycore.discretization!r}")
            if (g.p_top_Pa != 200.0 or g.stretching != 2.0 or g.sigma_top != 0.01
                    or g.sigma_layout != "standard" or g.tropopause_refine != 1.0
                    or g.transition_exponent != 3):
                errors.append(
                    "grid.p_top_Pa/stretching/sigma_top/sigma_layout/tropopause_refine/"
                    "transition_exponent are inert on vertical_coord='speedy' (the table "
                    "fixes them); leave them at their defaults")
        elif g.vertical_coord not in ("sigma", "hybrid"):
            errors.append(
                f"grid.vertical_coord must be one of ('sigma', 'hybrid', 'cam_l32', 'speedy'); got {g.vertical_coord!r}")
        if self.dycore.discretization == "speedy" and g.vertical_coord != "speedy":
            errors.append(
                "dycore.discretization='speedy' runs SPEEDY's sigma levels: set "
                f"grid.vertical_coord='speedy' (got {g.vertical_coord!r})")
        # Tropopause refinement: 1.0 = uniform.  The upper bound is NOT a
        # vertical-CFL limit — the first-order-upwind vertical advective CFL
        # is only 0.26 at refine=3 / dt=75 s / omega=5 Pa/s and 0.39 at
        # refine=6, the index-space nu_vert4_T filter does not scale with
        # dsigma at all, and both GWD schemes cap acceleration
        # thickness-independently (measured 2026-07-25).  The binding
        # criterion is GRID SMOOTHNESS: the max adjacent-layer thickness ratio
        # is 1.00 at refine=1, 1.62 at refine=3 and 2.41 at refine=6, whereas
        # every grid this model has run successfully is <= 1.07 and
        # operational practice keeps it <~ 1.2.  A sharp stretch transition
        # reflects resolved vertical waves and worsens the (pre-existing)
        # mismatch between the Simmons-Burridge pressure at which Phi_k is
        # defined and the arithmetic midpoint at which T/q/physics live.
        # 3.0 is the largest value with an actual stability arm behind it;
        # raising this bound requires a new one, not a wider constant.
        if not (1.0 <= g.tropopause_refine <= 3.0
                and math.isfinite(g.tropopause_refine)):
            errors.append(
                f"grid.tropopause_refine must be finite in [1, 3] "
                f"(1 = uniform); got {g.tropopause_refine}")
        if g.tropopause_refine != 1.0 and g.vertical_coord != "sigma":
            errors.append(
                f"grid.tropopause_refine={g.tropopause_refine} only applies "
                f"to the sigma coordinate; vertical_coord="
                f"{g.vertical_coord!r} has its own `stretching` and would "
                "silently ignore it.")
        if d.dt <= 0:
            errors.append(f"dycore.dt must be > 0, got {d.dt}")
        if self.output.momentum_budget_diag and not (
                d.discretization == "fv3_duo" and d.column_lane):
            errors.append(
                "output.momentum_budget_diag is published only by the "
                "fv3_duo column lane (dycore.column_lane); got "
                f"discretization={d.discretization!r}, column_lane="
                f"{d.column_lane!r}")
        if self.output.momentum_budget_diag and self.output.checkpoint_days <= 0:
            errors.append(
                "output.momentum_budget_diag writes its files with the "
                "checkpoints; output.checkpoint_days must be > 0, got "
                f"{self.output.checkpoint_days}")
        if d.fv3_duo_windows is not None:
            if d.discretization != "fv3_duo":
                errors.append(
                    "dycore.fv3_duo_windows is only meaningful with "
                    f"dycore.discretization='fv3_duo', got {d.discretization!r}")
            if not isinstance(d.fv3_duo_windows, int) or d.fv3_duo_windows < 2:
                errors.append(
                    "dycore.fv3_duo_windows must be an int >= 2 (kt, for "
                    f"6*kt*kt ranks), got {d.fv3_duo_windows!r}")
            if d.fv3_duo_window_pad is None:
                errors.append(
                    "dycore.fv3_duo_window_pad is REQUIRED with "
                    "dycore.fv3_duo_windows (the pad is a measured per-deck "
                    "halo width, never defaulted)")
            elif not isinstance(d.fv3_duo_window_pad, int) or d.fv3_duo_window_pad < 1:
                errors.append(
                    "dycore.fv3_duo_window_pad must be an int >= 1, got "
                    f"{d.fv3_duo_window_pad!r}")
        elif d.fv3_duo_window_pad is not None:
            errors.append(
                "dycore.fv3_duo_window_pad given without dycore.fv3_duo_windows")
        from legoesm.grids.halo import CORNER_FILL_MODES
        if d.corner_fill not in CORNER_FILL_MODES:
            errors.append(f"dycore.corner_fill must be one of {CORNER_FILL_MODES}, "
                          f"got {d.corner_fill!r}")
        if d.column_lane:
            _native_grid = {"latlon_cgrid": "latlon", "spectral": "gaussian"}
            if d.discretization not in ("fv3_duo", "icon", *_native_grid):
                errors.append(
                    "dycore.column_lane: no column adapter for "
                    f"dycore.discretization={d.discretization!r} "
                    "(fv3_duo, icon, latlon_cgrid, spectral)")
            if d.discretization == "icon" and (
                    normalize_grid_type(g.grid_type) != "mpas"
                    or d.model_type != "nonhydrostatic"):
                errors.append(
                    "dycore.column_lane with icon needs grid_type='mpas' and "
                    f"model_type='nonhydrostatic' (got {g.grid_type!r}, "
                    f"{d.model_type!r})")
            if d.discretization in _native_grid:
                _ng = _native_grid[d.discretization]
                if (g.grid_type != _ng or d.model_type != "hydrostatic"):
                    errors.append(
                        f"dycore.column_lane with {d.discretization} needs "
                        f"grid_type={_ng!r} and model_type='hydrostatic' "
                        f"(got {g.grid_type!r}, {d.model_type!r})")
                if self.distributed or self.ensemble_size != 1:
                    errors.append(
                        f"dycore.column_lane on {d.discretization} is single "
                        "device: no MPI (distributed) and no ensemble axis")
                # the column loop's MPAS q_v smoother is a Voronoi
                # operator; the lat-lon lane's is latlon_qv_smooth_del4_m4s
                # the lat-lon column model publishes the physics' rows
                if (self.output.budget_ledger
                        and d.discretization != "latlon_cgrid"):
                    errors.append(
                        f"output.budget_ledger on the {d.discretization} "
                        "column lane: its dycore publishes no per-step ledger, "
                        "so no ledger would be written")
                for _k in ("mpas_qv_smooth_del2_m2s", "mpas_qv_smooth_del4_m4s"):
                    if float(getattr(self, _k, 0.0) or 0.0) != 0.0:
                        errors.append(
                            f"{_k}={getattr(self, _k)!r} on the "
                            f"{d.discretization} column lane: the column "
                            "loop's q_v smoother needs the Voronoi mesh; set "
                            "it to 0")
            if (d.discretization == "spectral"
                    and str(d.time_integrator).lower() in ("leapfrog", "leapfrog_si")):
                errors.append(
                    "dycore.column_lane on spectral runs the explicit ssp_rk54 "
                    f"only (D5); got time_integrator={d.time_integrator!r}")
            # every column lane: the columns are a VIEW of the native
            # state and only the dycore's step may move the winds
            if self.sponge_enabled:
                errors.append("sponge_enabled=True on a column lane "
                              "(post-step wind edit)")
            # the column mesh carries no edge topology: a convection
            # scheme reading moisture convergence / resolved w would get
            # None and run inert (Kuo) or fail (Kain-Fritsch); Tiedtke /
            # Bechtold degrade to their saturation-deficit proxy
            if self.convection != "none":
                from legoesm.atmosphere.physics.convection.integration import (
                    convection_scheme_traits)
                _tr = convection_scheme_traits(self.convection)
                if _tr.is_simple_mc_consumer or _tr.is_w_grid_consumer:
                    errors.append(
                        f"convection={self.convection!r} on a column lane "
                        "(reads a grid operator -- moisture convergence / "
                        "resolved w -- the column mesh has no edge "
                        "topology for; it would run inert)")
        if d.fv3_duo_fill and d.discretization != "fv3_duo":
            errors.append(
                "dycore.fv3_duo_fill is the fv3_duo remap's fillz; got "
                f"dycore.discretization={d.discretization!r}")
        if d.fv3_duo_nord not in (0, 1, 2, 3):
            errors.append(
                f"dycore.fv3_duo_nord must be in 0..3, got {d.fv3_duo_nord}")
        if not (isinstance(d.fv3_duo_d4_bg, (int, float))
                and math.isfinite(d.fv3_duo_d4_bg) and d.fv3_duo_d4_bg >= 0):
            errors.append(
                "dycore.fv3_duo_d4_bg must be a finite number >= 0, got "
                f"{d.fv3_duo_d4_bg!r}")
        if d.fv3_duo_vtdm4 is not None and not (
                isinstance(d.fv3_duo_vtdm4, (int, float))
                and math.isfinite(d.fv3_duo_vtdm4) and d.fv3_duo_vtdm4 >= 0):
            errors.append(
                "dycore.fv3_duo_vtdm4 must be None or a finite number >= 0, "
                f"got {d.fv3_duo_vtdm4!r}")
        if ((d.fv3_duo_nord, d.fv3_duo_d4_bg, d.fv3_duo_vtdm4) != (1, 0.05, None)
                and d.discretization != "fv3_duo"):
            errors.append(
                "dycore.fv3_duo_nord/fv3_duo_d4_bg/fv3_duo_vtdm4 are the "
                f"fv3_duo d_sw damping; got dycore.discretization="
                f"{d.discretization!r}")
        if not (isinstance(d.fv3_duo_sponge_layers, int)
                and d.fv3_duo_sponge_layers >= 0):
            errors.append("dycore.fv3_duo_sponge_layers must be an int >= 0, "
                          f"got {d.fv3_duo_sponge_layers!r}")
        if not (isinstance(d.fv3_duo_sponge_factor, (int, float))
                and math.isfinite(d.fv3_duo_sponge_factor)
                and d.fv3_duo_sponge_factor >= 1):
            errors.append("dycore.fv3_duo_sponge_factor must be finite and >= 1, "
                          f"got {d.fv3_duo_sponge_factor!r}")
        if not (isinstance(d.fv3_duo_sponge_d2_top, (int, float))
                and math.isfinite(d.fv3_duo_sponge_d2_top)
                and d.fv3_duo_sponge_d2_top >= 0):
            errors.append("dycore.fv3_duo_sponge_d2_top must be finite and >= 0, "
                          f"got {d.fv3_duo_sponge_d2_top!r}")
        _sponge = (d.fv3_duo_sponge_layers, d.fv3_duo_sponge_factor,
                   d.fv3_duo_sponge_d2_top)
        _sponge_default = (DycoreConfig().fv3_duo_sponge_layers,
                           DycoreConfig().fv3_duo_sponge_factor,
                           DycoreConfig().fv3_duo_sponge_d2_top)
        if _sponge != _sponge_default and d.discretization != "fv3_duo":
            errors.append(
                "dycore.fv3_duo_sponge_* is the fv3_duo top del-2 sponge; got "
                f"dycore.discretization={d.discretization!r}")
        if d.hyperdiff_scale < 0:
            errors.append(f"dycore.hyperdiff_scale must be >= 0, got {d.hyperdiff_scale}")
        if d.div_damp_scale < 0:
            errors.append(f"dycore.div_damp_scale must be >= 0, got {d.div_damp_scale}")
        # NaN/inf must die here: the scale multiplies a coefficient that goes
        # straight into a momentum tendency, so a non-finite value does not
        # raise anywhere downstream -- it silently turns the whole wind field
        # non-finite on the first step (codex review 2026-09-22).
        _dd4 = getattr(d, "mpas_div_damp4_scale", 0.0)
        if (not isinstance(_dd4, (int, float)) or isinstance(_dd4, bool)
                or not math.isfinite(_dd4) or _dd4 < 0):
            errors.append(
                "dycore.mpas_div_damp4_scale must be a finite number >= 0, "
                f"got {_dd4!r}")
        # Same reason: this scale multiplies the surface-pressure tendency.
        _psh = getattr(d, "mpas_ps_hyperdiff_scale", 1.0)
        if (not isinstance(_psh, (int, float)) or isinstance(_psh, bool)
                or not math.isfinite(_psh) or _psh < 0):
            errors.append(
                "dycore.mpas_ps_hyperdiff_scale must be a finite number >= 0, "
                f"got {_psh!r}")
        # Dynamical-core axis membership.  Mirror the gate in
        # ``atmosphere.dynamics.resolve_solver_name`` so a typo fails here, at
        # config-validation time, instead of deep in the solver factory at JIT.
        # Deferred import (driver -> atmosphere is the allowed direction; by the
        # time validate_strict runs the dynamics package is loaded anyway).
        from legoesm.atmosphere.dynamics import (
            DISCRETIZATION_OPTIONS,
            DYNAMICS_OPTIONS,
        )
        if d.model_type not in DYNAMICS_OPTIONS:
            errors.append(
                f"dycore.model_type must be one of {DYNAMICS_OPTIONS}, "
                f"got {d.model_type!r}"
            )
        elif d.model_type == "nonhydrostatic" and (g.sigma_top != 0.01
                                                   or g.sigma_layout != "standard"):
            errors.append(
                "grid.sigma_top and grid.sigma_layout are inert on the "
                "nonhydrostatic lane, which uses a height coordinate; leave "
                f"them at their defaults 0.01/'standard' (got sigma_top="
                f"{g.sigma_top}, sigma_layout={g.sigma_layout!r})")
        if d.discretization not in DISCRETIZATION_OPTIONS:
            errors.append(
                f"dycore.discretization must be one of {DISCRETIZATION_OPTIONS}, "
                f"got {d.discretization!r}"
            )
        # NOTE (2026-07-23 fix-forward): the dycore.pgf_scheme membership
        # check (3fa76cc7b) referenced a field added by a3b450b7f, which is
        # on ap/amip-cmip6-integration and NOT yet on main — every
        # validate_strict() call died on AttributeError.  Re-add the check
        # (and its bogus-teeth coverage in test_validate_strict_coverage)
        # together with the a3b450b7f DycoreConfig.pgf_scheme field.
        _valid_precisions = ("fp32", "fp64", "mixed", "mixed_fp64_storage")
        if self.precision not in _valid_precisions:
            errors.append(
                f"precision must be one of {_valid_precisions}, got {self.precision!r}"
            )
        if self.land_compute_precision not in ("policy", "fp64"):
            errors.append(
                "land_compute_precision must be one of ('policy', 'fp64'), "
                f"got {self.land_compute_precision!r}")
        elif (self.land_compute_precision == "fp64"
              and not (self.column_loop_lane and self.use_multilayer_land)):
            errors.append(
                "land_compute_precision='fp64' acts only on the MPAS-lane "
                "multilayer land step (column_loop_lane and "
                "use_multilayer_land); this run has neither, so it would be "
                "ignored")
        if (self.use_multilayer_land and not self.column_loop_lane
                and not self.ml_pipeline):
            errors.append(
                "use_multilayer_land runs in production only on the column "
                "loop (MPAS, or dycore.column_lane); the compiled pipeline "
                f"(discretization={d.discretization!r}) keeps multilayer land "
                "only for ML training entry points, which set "
                "ml_pipeline=True.")
        if self.microphysics_compute_precision not in ("policy", "fp64"):
            errors.append(
                "microphysics_compute_precision must be one of "
                f"('policy', 'fp64'), got {self.microphysics_compute_precision!r}")
        elif (self.microphysics_compute_precision == "fp64"
              and self.microphysics == "none"):
            errors.append(
                "microphysics_compute_precision='fp64' with microphysics="
                "'none' would be ignored")
        _valid_distributed_modes = ("mpi", "spmd")
        if self.distributed_mode not in _valid_distributed_modes:
            errors.append(
                f"distributed_mode must be one of {_valid_distributed_modes}, "
                f"got {self.distributed_mode!r}"
            )
        if (self.distributed and self.distributed_mode == "spmd"
                and g.grid_type != "cubed_sphere"):
            errors.append(
                "distributed_mode='spmd' supports only "
                "grid.grid_type='cubed_sphere' (got "
                f"{g.grid_type!r}): the lat-lon/MPAS distributed paths "
                "arm the mpi4jax halo backend, which must never coexist "
                "with jax.distributed collectives in one program"
            )
        if self.distributed and self.distributed_mode == "spmd":
            # Checkpointing IS supported (cs_spmd step 5a):
            # ``save_checkpoint`` gathers the face-sharded state to a host
            # replica on EVERY process (collective process_allgather —
            # see ``_gather_spmd_tree_to_host``) and process 0 writes the
            # standard single-file restart.
            # Diagnostics are FULLY supported (steps 5b+5c): perf mode
            # runs ``collect_lightweight`` (SPMD-global jnp reductions,
            # replicated scalar results); the full ``collect()``
            # (snapshots/profiles/monthly/CMIP — cmip_output or
            # diagnostics_perf_mode='never') gathers the sharded fields
            # to host replicas on every process first.  All flush/save
            # sites are root-gated via ``_mpi_rank = jax.process_index()``.
            pass
        if self.enable_tiled_dycore:
            errors.append(
                "enable_tiled_dycore=True is retired: fv3_duo replaces the "
                "tiled C/D-grid atmosphere lane (no run can use it)"
            )

        if self.enable_latlon_spmd:
            if self.bechtold_icon_lpi or self.bechtold_icon_lfd:
                errors.append(
                    "ICON lightning flags require field output, which native "
                    "lat-band SPMD (enable_latlon_spmd=True) does not support"
                )
            # Single-process multi-device lat-band path (NOT distributed_mode).
            if g.grid_type != "latlon":
                errors.append(
                    "enable_latlon_spmd=True requires grid.grid_type='latlon' "
                    f"(got {g.grid_type!r}): the lat-band decomposition is the "
                    "lat-lon C-grid twin of the ocean SPMD step"
                )
            if self.distributed:
                errors.append(
                    "enable_latlon_spmd=True is the SINGLE-PROCESS multi-device "
                    "path and is mutually exclusive with distributed=True "
                    "(MPI / multi-controller); use one or the other"
                )
            # The n_lat % n_devices divisibility constraint is checked at
            # runtime in ModelDriver._latlon_spmd_mesh against the BUILT
            # LatLonGrid (GridConfig carries only ``resolution``, not the
            # derived n_lat/n_lon), so a wrong device count fails LOUDLY there.
        if self.latlon_spmd_compiled_segments and not self.enable_latlon_spmd:
            errors.append(
                "latlon_spmd_compiled_segments=True requires "
                "enable_latlon_spmd=True: the compiled-scan segment lane is a "
                "mode OF the lat-band SPMD run loop (run_atm_latlon_spmd) and "
                "is a silent no-op on every other path"
            )
        if self.days <= 0:
            errors.append(f"days must be > 0, got {self.days}")
        if self.seed < 0:
            errors.append(f"seed must be >= 0, got {self.seed}")
        if (self.land_update_seconds < 0
                or not math.isfinite(self.land_update_seconds)):
            errors.append(
                f"land_update_seconds must be a finite value >= 0 "
                f"(0 = every step), got {self.land_update_seconds}")
        if self.land_snow_scheme not in ("bulk", "layered"):
            errors.append(
                f"land_snow_scheme must be 'bulk' or 'layered', got "
                f"{self.land_snow_scheme!r}")
        if self.land_snow_scheme == "layered" and not self.use_multilayer_land:
            errors.append(
                "land_snow_scheme='layered' requires use_multilayer_land: only "
                "the multilayer land has the layered snowpack — the knob would be "
                "silently inert.")
        _eps_lo, _eps_hi = _SNOW_EMISSIVITY_BOUNDS
        if not (_eps_lo <= self.land_snow_emissivity <= _eps_hi):
            errors.append(
                f"land_snow_emissivity must be in [{_eps_lo}, {_eps_hi}] (the "
                f"snow_column parameter spec), got {self.land_snow_emissivity!r}")
        if self.convection == "tiedtke" and self.turbulence == "none":
            errors.append(
                "convection='tiedtke' (WRF port) reads the previous step's "
                "boundary-layer q_v tendency and surface water flux (WRF "
                "qvpblten / qfx) from the turbulence scheme; with "
                "turbulence='none' they would stay zero")
        if self.convection == "tiedtke" and (
                self.convective_precip_split != "constant"
                or (self.convective_precip_efficiency or 0.0) > 0.0):
            errors.append(
                "convection='tiedtke' (WRF port) closes its own "
                "precipitation: convective_precip_split="
                f"{self.convective_precip_split!r} / "
                f"convective_precip_efficiency="
                f"{self.convective_precip_efficiency!r} would be silently "
                "inert; leave them at 'constant' / None")
        if self.land_soil_freeze_thaw and not self.use_multilayer_land:
            errors.append(
                "land_soil_freeze_thaw requires use_multilayer_land: only the "
                "multilayer soil has a freeze/thaw scheme — the knob would be "
                "silently inert.")
        if (self.land_soil_ice_impedance_exponent
                != type(self)._field_defaults["land_soil_ice_impedance_exponent"]
                and not self.use_multilayer_land):
            errors.append(
                "land_soil_ice_impedance_exponent requires use_multilayer_land: "
                "only the multilayer soil has frozen-soil hydraulics — the knob "
                "would be silently inert.")
        if not (0.0 <= self.land_soil_ice_impedance_exponent <= 10.0):
            errors.append(
                "land_soil_ice_impedance_exponent must be finite in [0, 10] "
                f"(its declared range), got {self.land_soil_ice_impedance_exponent}")
        _f = "land_soil_vg_air_entry_m"
        if getattr(self, _f) != type(self)._field_defaults[_f] and not self.use_multilayer_land:
            errors.append(f"{_f} requires use_multilayer_land: only the multilayer "
                          "soil solves Richards — the knob would be silently inert.")
        _rho = self.land_ice_sheet_firn_density_kg_m3
        if _rho is not None and not (300.0 <= _rho <= 600.0):
            errors.append("land_ice_sheet_firn_density_kg_m3 must be None or in [300, 600] kg/m3 "
                          f"(snow and firn of the upper metres), got {_rho}")
        if _rho is not None and not (self.use_multilayer_land and self.land_soil_freeze_thaw):
            errors.append("land_ice_sheet_firn_density_kg_m3 requires use_multilayer_land (only the "
                          "multilayer soil has ice-sheet columns) and land_soil_freeze_thaw (its heat "
                          "capacity is set with the pore water frozen).")
        # One legal range per parameter: the land library's own check.
        from legoesm.land.soil_hydraulics import SoilHydraulicsConfig, saturation_head
        try:
            saturation_head(SoilHydraulicsConfig(
                retention_curve="van_genuchten",
                vg_air_entry_m=self.land_soil_vg_air_entry_m))
        except ValueError as exc:
            errors.append(f"land_soil_vg_air_entry_m: {exc}")
        if ((self.land_canopy_interception or not self.land_canopy_stress_b0)
                and not (self.use_multilayer_land
                         and self.land_surface_scheme == "two_leaf")):
            errors.append(
                "land_canopy_interception=True / land_canopy_stress_b0=False "
                "require use_multilayer_land with land_surface_scheme="
                "'two_leaf': only the two-leaf canopy reads them — the knob "
                "would be silently inert.")
        if self.land_canopy_snow_masking and not (
                self.use_multilayer_land and self.snow_albedo_feedback
                and self.land_surface_scheme == "two_leaf"):
            errors.append(
                "land_canopy_snow_masking requires use_multilayer_land, "
                "snow_albedo_feedback and land_surface_scheme='two_leaf': it is "
                "implemented only there and would be silently inert elsewhere.")
        if self.land_canopy_two_stream_albedo and not (
                self.land_canopy_snow_masking and self.land_params_refresh):
            errors.append(
                "land_canopy_two_stream_albedo requires land_canopy_snow_masking "
                "(it is the whole-column form of that two-stream) and "
                "land_params_refresh (only the refresh carries every plant type).")
        if self.surface_albedo_by_band and not (
                self.radiation in ("rrtmg", "rrtmgp")
                and self.land_canopy_two_stream_albedo
                and self.sea_ice_albedo_scheme == "snow_ponds"):
            errors.append(
                "surface_albedo_by_band requires radiation='rrtmg' (the solver that "
                "takes it), land_canopy_two_stream_albedo and "
                "sea_ice_albedo_scheme='snow_ponds' (the surfaces that give it).")
        if self.land_soil_heat_scheme not in ("calibrated", "calibrated_organic", "clm5"):
            errors.append(f"Unknown land_soil_heat_scheme {self.land_soil_heat_scheme!r}; "
                          "expected 'calibrated', 'calibrated_organic' or 'clm5'.")
        if self.land_soil_heat_scheme != "calibrated" and not self.use_multilayer_land:
            errors.append(f"land_soil_heat_scheme={self.land_soil_heat_scheme!r} requires use_multilayer_land: "
                          "no other land has soil layers.")
        if self.land_soil_organic_source not in ("clm_surfdata", "surfdata"):
            errors.append(f"Unknown land_soil_organic_source {self.land_soil_organic_source!r}; "
                          "expected 'clm_surfdata' or 'surfdata'.")
        if self.land_soil_organic_source == "surfdata" and "clm5" in (
                self.land_soil_heat_scheme, self.land_soil_water_scheme):
            errors.append("land_soil_organic_source='surfdata': the clm5 soil heat and soil water "
                          "take the organic matter of clm_surfdata_path.")
        if self.land_snow_ground_heat not in ("shared", "own"):
            errors.append(f"Unknown land_snow_ground_heat {self.land_snow_ground_heat!r}; "
                          "expected 'shared' or 'own'.")
        if self.land_snow_ground_heat == "own" and not self.use_multilayer_land:
            errors.append("land_snow_ground_heat='own' requires use_multilayer_land.")
        if self.land_rain_snow_split not in ("air", "clm5"):
            errors.append(f"Unknown land_rain_snow_split {self.land_rain_snow_split!r}; "
                          "expected 'air' or 'clm5'.")
        if self.land_rain_snow_split == "clm5" and not self.use_multilayer_land:
            errors.append("land_rain_snow_split='clm5' requires use_multilayer_land.")
        if self.land_plant_water_stress not in ("soil", "hydraulics"):
            errors.append(f"Unknown land_plant_water_stress {self.land_plant_water_stress!r}; "
                          "expected 'soil' or 'hydraulics'.")
        if self.land_plant_water_stress == "hydraulics" and not (
                self.use_multilayer_land and self.land_canopy_plant_constants == "clm5"
                and self.land_canopy_plant_types > 1):
            errors.append("land_plant_water_stress='hydraulics' requires use_multilayer_land, "
                          "land_canopy_plant_constants='clm5' and land_canopy_plant_types > 1.")
        if self.land_soil_water_scheme not in ("reference", "clm5"):
            errors.append(f"Unknown land_soil_water_scheme {self.land_soil_water_scheme!r}; "
                          "expected 'reference' or 'clm5'.")
        if self.land_soil_water_scheme == "clm5" and not (
                self.use_multilayer_land and self.land_soil_freeze_thaw):
            errors.append("land_soil_water_scheme='clm5' requires use_multilayer_land (the land "
                          "with soil layers) and land_soil_freeze_thaw (its supercooled water).")
        if self.land_soil_column not in ("calibrated", "clm5"):
            errors.append(f"Unknown land_soil_column {self.land_soil_column!r}; "
                          "expected 'calibrated' or 'clm5'.")
        if self.land_soil_column == "clm5" and not (
                self.land_soil_water_scheme == "clm5" and self.land_soil_heat_scheme == "clm5"
                and self.land_surface_water_scheme == "clm5"):
            errors.append("land_soil_column='clm5' requires land_soil_water_scheme='clm5' (its water "
                          "table drains liquid water), land_soil_heat_scheme='clm5' (it knows rock) "
                          "and land_surface_water_scheme='clm5' (it brings the slope).")
        if self.land_ground_exchange not in ("sellers", "clm5"):
            errors.append(f"Unknown land_ground_exchange {self.land_ground_exchange!r}; "
                          "expected 'sellers' or 'clm5'.")
        if self.land_ground_exchange == "clm5" and not (
                self.use_multilayer_land and self.land_surface_scheme == "two_leaf"
                and self.land_params_refresh):
            errors.append(
                "land_ground_exchange='clm5' requires use_multilayer_land with "
                "land_surface_scheme='two_leaf' (the canopy that takes it) and "
                "land_params_refresh (only the refresh carries the stem area).")
        if self.land_snow_layers not in ("equal_mass", "clm5"):
            errors.append(f"Unknown land_snow_layers {self.land_snow_layers!r}; "
                          "expected 'equal_mass' or 'clm5'.")
        if self.land_snow_layers == "clm5" and self.land_snow_scheme != "layered":
            errors.append("land_snow_layers='clm5' requires land_snow_scheme='layered': "
                          "no other snowpack has layers.")
        if self.land_snow_albedo_scheme not in ("age", "snicar"):
            errors.append(f"Unknown land_snow_albedo_scheme {self.land_snow_albedo_scheme!r}; "
                          "expected 'age' or 'snicar'.")
        if self.land_snow_albedo_scheme == "snicar" and not (
                self.land_snow_scheme == "layered" and self.surface_albedo_by_band
                and self.land_canopy_snow_masking and self.land_params_refresh):
            errors.append("land_snow_albedo_scheme='snicar' requires land_snow_scheme='layered' "
                          "(its layers hold the grains), surface_albedo_by_band, "
                          "land_canopy_snow_masking and land_params_refresh (it brings the "
                          "soot and dust that fall on the snow).")
        if self.land_constant_latent_heat and not (
                self.use_multilayer_land and self.land_surface_scheme == "two_leaf"):
            errors.append("land_constant_latent_heat=True requires the multilayer land with "
                          "land_surface_scheme='two_leaf'; no other land reads it.")
        if self.land_surface_water_scheme not in ("pond", "clm5"):
            errors.append(f"Unknown land_surface_water_scheme {self.land_surface_water_scheme!r}; "
                          "expected 'pond' or 'clm5'.")
        if self.land_surface_water_scheme == "clm5" and not (
                self.land_snow_scheme == "layered" and self.land_soil_freeze_thaw
                and self.land_ground_exchange == "clm5" and self.land_params_refresh):
            errors.append("land_surface_water_scheme='clm5' requires land_snow_scheme='layered' "
                          "(it takes the water that freezes), land_soil_freeze_thaw, "
                          "land_ground_exchange='clm5' (whose humidity counts the wet part) and "
                          "land_params_refresh (it brings the saturated area of the month).")
        if self.land_canopy_sw_scheme not in ("ryu", "clm5"):
            errors.append(f"Unknown land_canopy_sw_scheme {self.land_canopy_sw_scheme!r}; "
                          "expected 'ryu' or 'clm5'.")
        if self.land_canopy_sw_scheme == "clm5" and not (
                self.land_canopy_two_stream_albedo and self.land_canopy_plant_constants == "clm5"):
            errors.append("land_canopy_sw_scheme='clm5' requires land_canopy_two_stream_albedo "
                          "(it divides the light which that brightness leaves) and "
                          "land_canopy_plant_constants='clm5' (their leaf capacities).")
        if self.land_canopy_plant_constants not in ("calibrated", "clm5"):
            errors.append("Unknown land_canopy_plant_constants "
                          f"{self.land_canopy_plant_constants!r}; expected 'calibrated' or 'clm5'.")
        if self.land_canopy_plant_constants == "clm5" and not (
                self.use_multilayer_land and self.land_surface_scheme == "two_leaf"):
            errors.append("land_canopy_plant_constants='clm5' requires use_multilayer_land "
                          "with land_surface_scheme='two_leaf': no other land reads it.")
        if not 1 <= self.land_canopy_plant_types <= 17:
            errors.append("land_canopy_plant_types must be 1 to 17 (bare ground and 16 "
                          f"plant types), got {self.land_canopy_plant_types!r}.")
        elif self.land_canopy_plant_types > 1 and not self.land_canopy_two_stream_albedo:
            errors.append("land_canopy_plant_types > 1 requires land_canopy_two_stream_albedo "
                          "(the types share the brightness of all plants of the cell).")
        if self.land_canopy_snow and not self.land_canopy_snow_masking:
            errors.append(
                "land_canopy_snow requires land_canopy_snow_masking: the canopy snow "
                "feeds the albedo through the masking.")
        _cs_over = {k: getattr(self, f"land_canopy_snow_{k}") for k in (
            "temperature_width_K", "relative_width", "fcansno_ramp")
            if getattr(self, f"land_canopy_snow_{k}") is not None}
        if _cs_over and not self.land_canopy_snow:
            errors.append(
                f"land_canopy_snow_{sorted(_cs_over)} set but land_canopy_snow "
                "is off: the width would be silently inert.")
        if _cs_over:
            from legoesm.land.canopy.interception import (
                CanopySnowConfig, validate_canopy_snow_config)
            try:
                validate_canopy_snow_config(CanopySnowConfig()._replace(**_cs_over))
            except ValueError as exc:
                errors.append(f"land_canopy_snow_*: {exc}")
        if self.land_snow_insulation and not self.use_multilayer_land:
            errors.append(
                "land_snow_insulation requires use_multilayer_land: only the "
                "multilayer soil has a snow thermal node — the knob would be "
                "silently inert.")
        if (self.land_snow_insulation
                and self.land_surface_scheme not in ("two_leaf", "simple_seb")):
            errors.append(
                "land_snow_insulation is not supported with land_surface_scheme="
                f"{self.land_surface_scheme!r}: only the two-leaf canopy and "
                "SimpleSEB are supported; the land step would refuse at its "
                "first call.")
        if self.land_snow_insulation and self.land_snow_scheme != "bulk":
            errors.append(
                "land_snow_insulation is the one-layer thermal node of the bulk "
                f"snowpack; land_snow_scheme={self.land_snow_scheme!r} carries "
                "its own snow heat (the two would double-count it).")
        if self.land_update_seconds > 0 and not self.use_multilayer_land:
            errors.append(
                "land_update_seconds > 0 requires use_multilayer_land: the "
                "slab land has no held-flux cadence — the knob would be "
                "silently inert.")
        if self.land_update_seconds > 0 and not self.column_loop_lane:
            errors.append(
                "land_update_seconds > 0 is implemented only on the MPAS "
                f"lane; grid_type={self.grid.grid_type!r} would silently "
                "ignore it.")
        if self.forcing_update_days <= 0:
            errors.append(
                f"forcing_update_days must be > 0, got "
                f"{self.forcing_update_days}"
            )
        if self.sbm_cape_threshold < 0:
            errors.append(
                f"sbm_cape_threshold must be >= 0, got {self.sbm_cape_threshold}"
            )
        if self.bechtold_cape_threshold < 0:
            errors.append(
                f"bechtold_cape_threshold must be >= 0, got "
                f"{self.bechtold_cape_threshold}"
            )
        if self.bechtold_subsidence_solve not in ("implicit_flux", "advective"):
            errors.append(
                f"bechtold_subsidence_solve must be one of "
                f"('implicit_flux', 'advective'), got "
                f"{self.bechtold_subsidence_solve!r}"
            )
        if self.zm_land_fraction not in ("required", "none"):
            errors.append(
                f"zm_land_fraction must be one of ('required', 'none'), got "
                f"{self.zm_land_fraction!r}"
            )
        if self.kain_fritsch_variant not in ("smooth", "wrf_kfeta"):
            errors.append(
                f"kain_fritsch_variant must be one of ('smooth', 'wrf_kfeta'), "
                f"got {self.kain_fritsch_variant!r}"
            )
        elif (self.convection == "kain_fritsch"
              and self.kain_fritsch_variant == "wrf_kfeta"):
            # Fail at load, not at the first physics call: the faithful port
            # refuses every surrogate-only field away from its default.
            from legoesm.atmosphere.physics.convection.kain_fritsch_wrf import (
                check_wrf_kfeta_config,
            )
            from legoesm.driver.physics_pipeline import convection_config_for
            try:
                check_wrf_kfeta_config(convection_config_for(self).kain_fritsch)
            except ValueError as exc:
                errors.append(f"kain_fritsch_variant='wrf_kfeta': {exc}")
        if not isinstance(self.zm_transport_cloud_tracers, bool):
            errors.append(
                f"zm_transport_cloud_tracers must be a bool, got "
                f"{self.zm_transport_cloud_tracers!r}"
            )
        for _name in ("physics_module_checkpoint", "mpas_rrtmgp_fp32"):
            if not isinstance(getattr(self, _name), bool):
                errors.append(
                    f"{_name} must be a bool, got {getattr(self, _name)!r} "
                    "(a quoted YAML string is truthy, not a switch)")
        if not isinstance(self.cam_dry_adjustment, bool):
            errors.append(
                f"cam_dry_adjustment must be a bool, got "
                f"{self.cam_dry_adjustment!r}"
            )
        try:
            from legoesm.core.smooth import validate_smoothing_width
            validate_smoothing_width("cam_dry_adjustment_gate_width_K",
                                     self.cam_dry_adjustment_gate_width_K)
        except ValueError as exc:
            errors.append(str(exc))
        if not isinstance(self.cam_dew_limiter, bool):
            errors.append(
                f"cam_dew_limiter must be a bool, got {self.cam_dew_limiter!r}")
        _dw = self.cam_dew_limiter_rel_width
        if not (isinstance(_dw, float) and 0.0 <= _dw < 1.0):
            errors.append(
                f"cam_dew_limiter_rel_width must be a float in [0, 1), got {_dw!r}")
        if not isinstance(self.positivity_after_zm, bool):
            errors.append(
                f"positivity_after_zm must be a bool, got "
                f"{self.positivity_after_zm!r}"
            )
        if self.bechtold_rain_vapor_sink not in ("formation", "vapour_mass"):
            errors.append(
                f"bechtold_rain_vapor_sink must be one of "
                f"('formation', 'vapour_mass'), got "
                f"{self.bechtold_rain_vapor_sink!r}"
            )
        if (self.convective_precip_efficiency is not None
                and not (0.0 <= self.convective_precip_efficiency <= 1.0)):
            errors.append(
                f"convective_precip_efficiency must be in [0, 1] or None, got "
                f"{self.convective_precip_efficiency}"
            )
        if self.bechtold_ifs_shallow_nosupply not in ("zero", "first_guess"):
            errors.append(
                "bechtold_ifs_shallow_nosupply must be 'zero' or 'first_guess', "
                f"got {self.bechtold_ifs_shallow_nosupply!r}"
            )
        if self.bechtold_ifs_enthalpy_correction not in ("exact", "openifs", "off"):
            errors.append(
                "bechtold_ifs_enthalpy_correction must be 'exact', 'openifs' or 'off', "
                f"got {self.bechtold_ifs_enthalpy_correction!r}"
            )
        if self.convective_precip_split not in ("constant", "autoconversion"):
            errors.append(
                "convective_precip_split must be 'constant' or 'autoconversion', "
                f"got {self.convective_precip_split!r}"
            )
        if not (0.0 < self.autoconv_q_c_crit <= 1.0e-2):
            errors.append(
                f"autoconv_q_c_crit must be in (0, 1e-2] kg/kg, got "
                f"{self.autoconv_q_c_crit}"
            )
        if not (0.0 <= self.autoconv_pe_max <= 1.0):
            errors.append(
                f"autoconv_pe_max must be in [0, 1], got {self.autoconv_pe_max}"
            )
        if self.bechtold_conv_top_pa <= 0.0:
            errors.append(
                f"bechtold_conv_top_pa must be > 0 Pa (the convective-top gate "
                f"cutoff), got {self.bechtold_conv_top_pa}"
            )
        for _f, _lo, _hi in (
            # Ceiling raised with the scheme spec (see BechtoldConfig
            # __param_spec__): the production value sat on the old bound.
            ("bechtold_rprcon", 3.5e-4, 1.4e-2),
            ("bechtold_M_b_max", 0.02, 0.15),
            ("bechtold_epsilon_deep", 7.0e-4, 4.2e-3),
            ("bechtold_delta_deep", 3.0e-5, 1.8e-4),
            ("bechtold_dnoprc", 7.5e-5, 1.2e-3),
            ("bechtold_epsilon_deep", 5.775e-04, 3.5e-03),
            ("bechtold_delta_deep", 2.475e-05, 2.25e-04),
            ("bechtold_capdcycl_land_tau_scale", 0.0, 2.0),
            ("bechtold_subcloud_evap_scale", 0.1, 4.0),
            ("bechtold_rhebc_land", 0.5, 1.0),
            ("bechtold_rhebc_land_deep", 0.5, 1.0),
            ("bechtold_downdraft_evap", 0.0, 0.5),
            ("bechtold_downdraft_alpha", 0.0, 0.9),
            ("bechtold_downdraft_rh_min", 0.0, 1.0),
            ("bechtold_downdraft_entrain_rate", 1.0e-4, 2.0e-3),
            ("bechtold_downdraft_detrain_scale_m", 100.0, 3000.0),
        ):
            _v = getattr(self, _f)
            if not (_lo <= _v <= _hi):
                errors.append(f"{_f}={_v!r} out of range [{_lo}, {_hi}]")
        if self.physics_parameterization not in ("none", "ml"):
            errors.append(
                "physics_parameterization must be 'none' or 'ml', "
                f"got {self.physics_parameterization!r}"
            )
        if self.physics_parameterization_hidden_dim <= 0:
            errors.append(
                "physics_parameterization_hidden_dim must be > 0, "
                f"got {self.physics_parameterization_hidden_dim}"
            )
        if self.physics_parameterization_layers <= 0:
            errors.append(
                "physics_parameterization_layers must be > 0, "
                f"got {self.physics_parameterization_layers}"
            )
        # Radiation membership (reconciled: physics_pipeline now raises on
        # unknown and builds an explicit zero-radiation fn for "none", matching
        # this accepted set = _RADIATION_BUILDERS keys).
        _valid_radiation = VALID_RADIATION
        if self.radiation not in _valid_radiation:
            errors.append(
                f"radiation must be one of {_valid_radiation}, "
                f"got {self.radiation!r}"
            )
        # ecRad 49r1 (votes L2a, L20a, M7a): the MPAS column lane only; the
        # lane's aerosol forcing does not reach it; TSI, ozone and GHG come
        # from the input4MIPs files (user 2026-11-04), so any other source
        # would feed it silently.
        if self.radiation == "ecrad_ifs":
            if not self.column_loop_lane:
                errors.append(
                    "radiation='ecrad_ifs' runs only on the MPAS column lane "
                    "(its between-call carry lives in that lane's physics "
                    "state); the compiled cube/lat-lon and spectral lanes "
                    "refuse it")
            if self.aerosol_forcing != "off":
                errors.append(
                    "radiation='ecrad_ifs' does not read the lane's aerosol "
                    "forcing: its aerosols are the IFS CAMS climatology in "
                    "ecrad_ifs_aerosol_file; aerosol_forcing="
                    f"{self.aerosol_forcing!r} would be silently ignored, "
                    "set it to 'off'")
            if not self.ecrad_ifs_aerosol_file:
                errors.append(
                    "radiation='ecrad_ifs' needs ecrad_ifs_aerosol_file (the "
                    "IFS CAMS 2D aerosol climatology, "
                    "aerosol_cams_climatology_43R3a.nc); ecRad runs with "
                    "aerosols on")
            for _f, _v in (("ozone_forcing", self.ozone_forcing),
                           ("ghg_forcing", self.ghg_forcing)):
                if _v != "external":
                    errors.append(
                        f"radiation='ecrad_ifs' reads the input4MIPs {_f} "
                        f"file; {_f}={_v!r} would feed it another source, "
                        "set it to 'external'")
            if self.solar_source not in ("file", "spectral_file"):
                errors.append(
                    "radiation='ecrad_ifs' reads the input4MIPs TSI; "
                    f"solar_source={self.solar_source!r} would feed it the "
                    "static configured constant, set 'file' or "
                    "'spectral_file'")
            if self.experiment:
                errors.append(
                    "radiation='ecrad_ifs' does not take the CMIP-experiment "
                    f"GHG trajectory (experiment={self.experiment!r}); it "
                    "reads the ghg_file")
        _valid_cloud_schemes = VALID_CLOUD_SCHEMES
        if self.cloud_scheme not in _valid_cloud_schemes:
            errors.append(
                f"cloud_scheme must be one of {_valid_cloud_schemes}, "
                f"got {self.cloud_scheme!r}"
            )
        _valid_diag_condensate = ("constant", "adiabatic")
        if self.cloud_diagnostic_condensate_scheme not in _valid_diag_condensate:
            errors.append(
                f"cloud_diagnostic_condensate_scheme must be one of "
                f"{_valid_diag_condensate}, "
                f"got {self.cloud_diagnostic_condensate_scheme!r}"
            )
        _valid_inhom = ("constant", "two_region")
        if self.cloud_optics_inhomogeneity not in _valid_inhom:
            errors.append(
                f"cloud_optics_inhomogeneity must be one of {_valid_inhom}, "
                f"got {self.cloud_optics_inhomogeneity!r}"
            )
        _valid_cover = ("none", "two_column")
        if self.cloud_partial_coverage_optics not in _valid_cover:
            errors.append(
                f"cloud_partial_coverage_optics must be one of {_valid_cover}, "
                f"got {self.cloud_partial_coverage_optics!r}"
            )
        _valid_overlap = ("none", "max_random", "mcica")
        if self.cloud_vertical_overlap_optics not in _valid_overlap:
            errors.append(
                f"cloud_vertical_overlap_optics must be one of "
                f"{_valid_overlap}, got {self.cloud_vertical_overlap_optics!r}"
            )
        _valid_sat = ("liquid", "mixed_phase")
        if self.cloud_saturation_scheme not in _valid_sat:
            errors.append(
                f"cloud_saturation_scheme must be one of {_valid_sat}, "
                f"got {self.cloud_saturation_scheme!r}"
            )
        _valid_reff = ("repo", "icon_nwp")
        if self.cloud_r_eff_scheme not in _valid_reff:
            errors.append(
                f"cloud_r_eff_scheme must be one of {_valid_reff}, "
                f"got {self.cloud_r_eff_scheme!r}"
            )
        if (self.cloud_partial_coverage_optics != "none"
                and self.cloud_vertical_overlap_optics != "none"):
            # Caught here as well as at the scheme, so a bad config fails at
            # startup rather than inside the first radiation call.
            errors.append(
                "cloud_partial_coverage_optics and "
                "cloud_vertical_overlap_optics are mutually exclusive (both "
                "correct partial cloud coverage); got "
                f"{self.cloud_partial_coverage_optics!r} and "
                f"{self.cloud_vertical_overlap_optics!r}"
            )
        if not 1 <= int(self.cloud_n_subcolumns) <= 64:
            errors.append(
                f"cloud_n_subcolumns must be in [1, 64], got "
                f"{self.cloud_n_subcolumns}"
            )
        # External-forcing source selectors.  The driver activates each channel
        # with a ``cfg.<field> == "external"``-style equality gate
        # (model_driver._setup_external_forcing), so a typo'd value is NOT an
        # unknown-scheme error at the loader — it silently deactivates the
        # channel (an AMIP run with ``ozone_forcing="externl"`` runs the static
        # fallback profile).  Membership-check them here so the failure is
        # fail-early and loud (dispatch-hardening).
        _valid_gas_tables = ("reduced", "full", "rrtmg_sw")
        if self.rrtmgp_gas_tables not in _valid_gas_tables:
            errors.append(
                f"rrtmgp_gas_tables must be one of {_valid_gas_tables}, "
                f"got {self.rrtmgp_gas_tables!r}"
            )
        elif (self.rrtmgp_gas_tables != "reduced"
              and self.radiation not in ("rrtmg", "rrtmgp")):
            errors.append(
                f"rrtmgp_gas_tables={self.rrtmgp_gas_tables!r} is read only by "
                f"the rrtmg/rrtmgp radiation; radiation={self.radiation!r} "
                "would ignore it."
            )
        if self.rrtmgp_gas_tables == "rrtmg_sw" and not self.rrtmgp_aerosol_delta_scaling:
            errors.append("rrtmgp_gas_tables='rrtmg_sw' always scales air and haze together: "
                          "rrtmgp_aerosol_delta_scaling=False would be ignored")
        _valid_ice_optics = ("rrtmgp", "cam6_mitchell")
        if self.rrtmgp_ice_optics not in _valid_ice_optics:
            errors.append(
                f"rrtmgp_ice_optics must be one of {_valid_ice_optics}, "
                f"got {self.rrtmgp_ice_optics!r}"
            )
        elif self.rrtmgp_ice_optics != "rrtmgp":
            if self.radiation not in ("rrtmg", "rrtmgp"):
                errors.append(
                    f"rrtmgp_ice_optics={self.rrtmgp_ice_optics!r} is read only by "
                    f"the rrtmg/rrtmgp radiation; radiation={self.radiation!r} "
                    "would ignore it."
                )
            if not self.rrtmgp_mitchell_ice_file:
                errors.append(
                    "rrtmgp_ice_optics='cam6_mitchell' needs rrtmgp_mitchell_ice_file"
                )
        _valid_liquid_optics = ("rrtmgp", "cam6_gammadist")
        if self.rrtmgp_liquid_optics not in _valid_liquid_optics:
            errors.append(
                f"rrtmgp_liquid_optics must be one of {_valid_liquid_optics}, "
                f"got {self.rrtmgp_liquid_optics!r}"
            )
        elif self.rrtmgp_liquid_optics != "rrtmgp":
            if self.radiation not in ("rrtmg", "rrtmgp"):
                errors.append(
                    f"rrtmgp_liquid_optics={self.rrtmgp_liquid_optics!r} is read "
                    f"only by the rrtmg/rrtmgp radiation; radiation="
                    f"{self.radiation!r} would ignore it."
                )
            if not self.rrtmgp_cam6_liquid_file:
                errors.append(
                    "rrtmgp_liquid_optics='cam6_gammadist' needs "
                    "rrtmgp_cam6_liquid_file"
                )
        if self.rrtmgp_liquid_optics != "rrtmgp" and not (
                d.discretization == "mpas"
                and normalize_grid_type(g.grid_type) == "mpas"):
            errors.append(
                "rrtmgp_liquid_optics is wired on the native MPAS column "
                "loop only; this lane would ignore it or fail in the solver.")
        if not 0.0 <= self.rrtmgp_ice_lw_cap_width <= 10.0:
            errors.append(
                "rrtmgp_ice_lw_cap_width must be in [0, 10], got "
                f"{self.rrtmgp_ice_lw_cap_width!r}")
        if self.rad_held_heating_mass_rescale and self.radiation not in (
                "rrtmg", "rrtmgp"):
            errors.append(
                "rad_held_heating_mass_rescale is read only by the rrtmg/rrtmgp "
                f"radiation; radiation={self.radiation!r} would ignore it.")
        _mpas_only = [n for n, on in (
            ("rad_held_heating_mass_rescale", self.rad_held_heating_mass_rescale),
            ("cloud_rad_incloud_cf_floor", self.cloud_rad_incloud_cf_floor is not None)) if on]
        if _mpas_only and not (d.discretization == "mpas"
                               and normalize_grid_type(g.grid_type) == "mpas"):
            errors.append(
                ", ".join(_mpas_only) + " are wired on the native MPAS column "
                "loop only; this lane would ignore them or fail in the solver.")
        _v = self.cloud_rad_incloud_cf_floor
        if _v is not None and not 1.0e-6 <= _v <= 1.0:
            errors.append(
                f"cloud_rad_incloud_cf_floor must be in [1e-06, 1.0], got {_v!r}")
        if _v is not None and self.radiation not in ("rrtmg", "rrtmgp"):
            errors.append(
                "cloud_rad_incloud_cf_floor is read only by the rrtmg/rrtmgp "
                f"radiation; radiation={self.radiation!r} would ignore it.")
        if _v is not None and self.cloud_scheme == "none":
            errors.append("cloud_rad_incloud_cf_floor needs clouds in radiation; "
                          "cloud_scheme='none' would ignore it.")
        _valid_ghg_profile = ("uniform", "cam_trcmix")
        from legoesm.core.smooth import validate_smoothing_width
        try:
            validate_smoothing_width("rrtmgp_ghg_trcmix_width",
                                     self.rrtmgp_ghg_trcmix_width)
        except ValueError as exc:
            errors.append(str(exc))
        if self.rrtmgp_ghg_trcmix_width > 2.0:
            # the C1 band min(p/p_trop, 1) stays positive for p >= 0 only up
            # to width 2; beyond, the profile's base goes negative (NaN power)
            errors.append("rrtmgp_ghg_trcmix_width must be <= 2 (positivity of "
                          f"the smoothed p/p_trop); got {self.rrtmgp_ghg_trcmix_width!r}")
        if self.rrtmgp_ghg_profile not in _valid_ghg_profile:
            errors.append(
                f"rrtmgp_ghg_profile must be one of {_valid_ghg_profile}, "
                f"got {self.rrtmgp_ghg_profile!r}"
            )
        elif self.rrtmgp_ghg_profile != "uniform" and (
                self.radiation not in ("rrtmg", "rrtmgp")
                or self.ghg_forcing != "external"):
            errors.append(
                f"rrtmgp_ghg_profile={self.rrtmgp_ghg_profile!r} is applied to "
                "the external gas dictionary of the rrtmg/rrtmgp radiation; "
                f"radiation={self.radiation!r}, ghg_forcing="
                f"{self.ghg_forcing!r} would ignore it."
            )
        _valid_ozone_forcing = ("inline", "external", "off")
        if self.ozone_forcing not in _valid_ozone_forcing:
            errors.append(
                f"ozone_forcing must be one of {_valid_ozone_forcing}, "
                f"got {self.ozone_forcing!r}"
            )
        # "mls" (SAM RCEMIP MLS climatology) is implemented in
        # _compute_ozone_vmr and reachable from YAML/programmatic configs;
        # "ml" is NOT accepted here — it needs T/lon/ridge-weight plumbing
        # the ExperimentConfig path does not carry.
        _valid_ozone_source = ("standard", "analytical", "mls", "none")
        if self.ozone_source not in _valid_ozone_source:
            errors.append(
                f"ozone_source must be one of {_valid_ozone_source}, "
                f"got {self.ozone_source!r}"
            )
        _valid_ghg_forcing = ("constant", "external")
        if self.ghg_forcing not in _valid_ghg_forcing:
            errors.append(
                f"ghg_forcing must be one of {_valid_ghg_forcing}, "
                f"got {self.ghg_forcing!r}"
            )
        _valid_aerosol_forcing = ("off", "external")
        if self.aerosol_forcing not in _valid_aerosol_forcing:
            errors.append(
                f"aerosol_forcing must be one of {_valid_aerosol_forcing}, "
                f"got {self.aerosol_forcing!r}"
            )
        _valid_solar_source = ("constant", "file", "spectral_file")
        if self.solar_source not in _valid_solar_source:
            errors.append(
                f"solar_source must be one of {_valid_solar_source}, "
                f"got {self.solar_source!r}"
            )
        _valid_band_order = ("auto", "as_is", "rrtmg_sw")
        if self.solar_spectral_band_order not in _valid_band_order:
            errors.append(
                f"solar_spectral_band_order must be one of {_valid_band_order}, "
                f"got {self.solar_spectral_band_order!r}"
            )
        _valid_datasets = ("cobe", "hadisst", "custom", "analytical")
        if self.dataset not in _valid_datasets:
            errors.append(
                f"dataset must be one of {_valid_datasets}, "
                f"got {self.dataset!r}"
            )
        # CMIP experiment id: consumed by ghg_at_year at driver setup; reject
        # unknown ids (and the fixed-forcing x external-file contradiction)
        # before a run spends JIT time.  ``""`` = no experiment override.
        if self.experiment:
            from legoesm.forcing.experiments import EXPERIMENT_TEMPLATES
            if self.experiment not in EXPERIMENT_TEMPLATES:
                errors.append(
                    f"experiment must be one of "
                    f"{tuple(sorted(EXPERIMENT_TEMPLATES))} (or ''), "
                    f"got {self.experiment!r}"
                )
            elif (EXPERIMENT_TEMPLATES[self.experiment].forcing_type == "fixed"
                    and self.ghg_forcing == "external"):
                # The external annual GHG file takes precedence over the
                # experiment scalars in _precompute_external_forcing, so e.g.
                # abrupt-4xCO2 + ghg_forcing="external" would silently run the
                # file's (historical) trajectory instead of 4xCO2.
                errors.append(
                    f"experiment {self.experiment!r} prescribes FIXED GHG "
                    "concentrations, but ghg_forcing='external' overrides "
                    "them with the annual file trajectory; use "
                    "ghg_forcing='constant' for fixed-forcing experiments"
                )
        # The adiabatic in-cloud floor reaches radiation through the SHARED
        # physics pipeline (build_physics_pipeline -> build_cloud_config), which
        # serves the cd-grid family (cdgrid + aliases 'centered'/'finite_volume'),
        # latlon_cgrid, and the ML backends — all of which DO thread it.  Only
        # MPAS and spectral build RadiationConfig directly, bypassing the pipeline,
        # and would SILENTLY fall back to the constant floor.  Reject the opt-in on
        # ONLY those genuinely-bypassing backends (dispatch-hardening — a silent
        # no-op is a hard error), so a cd-grid alias is not falsely blocked
        # (codex/review).
        _NO_CLOUD_THREAD_DISCRETIZATIONS = ("mpas",) + SPECTRAL_LANE_DISCRETIZATIONS
        if (self.cloud_diagnostic_condensate_scheme != "constant"
                and self.dycore.discretization
                in _NO_CLOUD_THREAD_DISCRETIZATIONS):
            errors.append(
                "cloud_diagnostic_condensate_scheme="
                f"{self.cloud_diagnostic_condensate_scheme!r} is not wired into "
                f"the {self.dycore.discretization!r} radiation path (that backend "
                "builds RadiationConfig directly, bypassing the shared cloud "
                "pipeline); it would silently run 'constant'.  Use a "
                "pipeline backend (cd-grid / latlon) or scheme='constant'."
            )
        # use_clubb_cloud_fraction is enforced (turbulence must be clubb) by
        # build_physics_pipeline (cd-grid / latlon) and by combined.make_physics
        # (MPAS); the spectral standalone radiation path builds neither, so the
        # opt-in would silently no-op there.  Reject it loudly on that backend
        # (dispatch-hardening, mirrors the condensate-scheme guard above).
        if (self.use_clubb_cloud_fraction
                and runs_spectral_lane(self.dycore.discretization)
                and not self.dycore.column_lane):
            errors.append(
                "use_clubb_cloud_fraction=True is not wired into the "
                f"{self.dycore.discretization!r} radiation path (that backend "
                "builds RadiationConfig directly, bypassing the shared physics "
                "pipeline that enforces it); it would silently no-op.  Use a "
                "pipeline backend (cd-grid / latlon) or MPAS with "
                "turbulence='clubb', or drop --use-clubb-cloud-fraction."
            )
        # The CLUBB cloud-fraction routing needs the producer on EVERY lane
        # (build_physics_pipeline / combined.make_physics both raise at build
        # time; fail at config time too so a deck is refused before setup).
        if self.use_clubb_cloud_fraction and self.turbulence != "clubb":
            errors.append(
                "use_clubb_cloud_fraction=True requires turbulence='clubb' "
                "(the only cloud-fraction-producing closure); got "
                f"{self.turbulence!r}."
            )
        if self.cloud_scheme == "icon_koe":
            errors.extend(icon_koe_pairing_errors(self.turbulence, self.radiation))
            if (runs_spectral_lane(d.discretization) and not d.column_lane
                    and self.output.budget_ledger):
                errors.append("budget_ledger is not wired through the spectral driver")
            if self.icon_koe is not None:
                from legoesm.atmosphere.physics.clouds.icon_cloud_cover import validate_icon_koe_config

                try:
                    validate_icon_koe_config(self.icon_koe)
                except ValueError as exc:
                    errors.append(str(exc))
        elif self.icon_koe is not None:
            errors.append("icon_koe overrides require cloud_scheme='icon_koe'")
        # CAM6 cloud fraction (cldfrc2m ice stratus + CLUBB liquid + deepcu):
        # the liquid part IS the CLUBB PDF fraction, so it needs the producer
        # and the carry routing; wired on the MPAS combined-physics lane only
        # (the FV pipeline's cloud call and the cube CMOR collector do not
        # thread lat / the deep-convection carries).
        if self.cloud_scheme == "cam6_clubb":
            if self.turbulence != "clubb":
                errors.append(
                    "cloud_scheme='cam6_clubb' takes its liquid cloud fraction "
                    "from CLUBB's PDF; requires turbulence='clubb', got "
                    f"{self.turbulence!r}."
                )
            if not self.use_clubb_cloud_fraction:
                errors.append(
                    "cloud_scheme='cam6_clubb' requires "
                    "use_clubb_cloud_fraction=True (routes the CLUBB cloud-"
                    "fraction carry to radiation); got False."
                )
            if not self.column_loop_lane:
                errors.append(
                    "cloud_scheme='cam6_clubb' is wired on the MPAS lane only; "
                    f"got discretization={self.dycore.discretization!r}."
                )
            if self.convective_cloud:
                errors.append(
                    "cloud_scheme='cam6_clubb' carries its own deep-convective "
                    "fraction (clubb_intr deepcu); convective_cloud=True is "
                    "not part of CAM6 and is refused."
                )
            if self.microphysics == "none":
                errors.append(
                    "cloud_scheme='cam6_clubb' has no diagnostic condensate "
                    "floor (CAM6 radiates the prognostic condensate); requires "
                    "a microphysics scheme, got microphysics='none'."
                )
            if self.radiation not in ("rrtmgp", "rrtmg"):
                errors.append(
                    "cloud_scheme='cam6_clubb' needs a cloud-path radiation "
                    "(rrtmgp/rrtmg) -- 'gray'/'none' return before the cloud "
                    "call, so the CAM6 cloud field would radiate nothing while "
                    f"clt/clivi report it; got radiation={self.radiation!r}."
                )
        if self.cam6_ozone_above_top and not self.rrtmgp_overhead_layer:
            errors.append("cam6_ozone_above_top=True needs rrtmgp_overhead_layer=True: without "
                          "the layer above the model top nothing reads it.")
        if (self.rrtmgp_overhead_layer
                and self.radiation not in ("rrtmgp", "rrtmg")):
            errors.append(
                "rrtmgp_overhead_layer=True needs radiation rrtmgp/rrtmg; "
                f"radiation={self.radiation!r} would silently ignore it."
            )
        # The default aerosol scaling preference applies when RRTMGP runs;
        # other radiation schemes leave this solver-specific setting dormant.
        # Cross-field: the diagnostic-condensate FLOOR exists only for the
        # sub-grid diagnostic-fraction schemes (sundqvist / xu_randall); 'none'
        # skips clouds and 'resolved' (CRM) excludes the floor.  It is radiatively
        # active only when radiation consumes cloud paths (rrtmgp / rrtmg); 'none'
        # and 'gray' ignore them.  Reject 'adiabatic' in combinations where it
        # would be a silent no-op (dispatch-hardening).
        if self.cloud_diagnostic_condensate_scheme != "constant":
            if self.cloud_scheme not in ("sundqvist", "xu_randall"):
                errors.append(
                    "cloud_diagnostic_condensate_scheme="
                    f"{self.cloud_diagnostic_condensate_scheme!r} only affects the "
                    f"sundqvist/xu_randall diagnostic floor; cloud_scheme="
                    f"{self.cloud_scheme!r} would ignore it."
                )
            if self.radiation not in ("rrtmgp", "rrtmg"):
                errors.append(
                    "cloud_diagnostic_condensate_scheme="
                    f"{self.cloud_diagnostic_condensate_scheme!r} needs a "
                    f"cloud-path radiation (rrtmgp/rrtmg); radiation="
                    f"{self.radiation!r} ignores cloud paths."
                )
        if self.microphysics not in VALID_MICROPHYSICS:
            errors.append(
                f"microphysics must be one of {VALID_MICROPHYSICS}, "
                f"got {self.microphysics!r}"
            )
        if self.kessler_variant not in ("escomp", "icon"):
            errors.append(f"kessler_variant must be 'escomp' or 'icon', got {self.kessler_variant!r}")
        if self.kessler_variant == "icon" and self.microphysics != "kessler":
            errors.append("kessler_variant='icon' requires microphysics='kessler'")
        if self.kessler_variant == "icon" and self.physics_parameterization == "ml":
            errors.append(
                "physics_parameterization='ml' replaces the microphysics "
                "kernel with learned tendencies and has no ICON Kessler model.")
        if self.thompson_aerosol is not None:
            from legoesm.atmosphere.physics.microphysics.config import (
                validate_thompson_aerosol_config,
            )
            if self.microphysics != "thompson_aerosol":
                errors.append("the thompson_aerosol block requires microphysics='thompson_aerosol'")
            try:
                validate_thompson_aerosol_config(self.thompson_aerosol)
            except (ValueError, TypeError) as exc:
                errors.append(str(exc))
        if self.thompson is not None:
            if self.microphysics != "thompson":
                errors.append("the thompson block requires microphysics='thompson'")
            try:
                validate_thompson_config(self.thompson)
            except (ValueError, TypeError) as exc:
                errors.append(str(exc))
        if self.microphysics == "thompson_aerosol" and not (
                normalize_grid_type(g.grid_type) == "mpas" and d.model_type == "hydrostatic"
                and not d.column_lane):
            errors.append(
                "microphysics='thompson_aerosol' runs on the hydrostatic MPAS lane "
                "(grid_type='mpas', model_type='hydrostatic') and in the single column; "
                "no other lane starts its aerosol numbers from a profile")
        if self.seifert_beheng_variant not in ("gsam_m2005", "icon_2mom"):
            errors.append("seifert_beheng_variant must be 'gsam_m2005' or 'icon_2mom', "
                          f"got {self.seifert_beheng_variant!r}")
        if self.seifert_beheng_variant != "gsam_m2005" and self.microphysics != "seifert_beheng":
            errors.append(
                f"seifert_beheng_variant={self.seifert_beheng_variant!r} "
                "requires microphysics='seifert_beheng'"
            )
        if not isinstance(self.icon_2mom_lprogmelt, bool) or not isinstance(self.icon_2mom_luse_mu_Dm_rain, bool):
            errors.append("icon_2mom_lprogmelt and icon_2mom_luse_mu_Dm_rain must be static booleans")
        elif ((self.icon_2mom_lprogmelt or self.icon_2mom_luse_mu_Dm_rain)
              and (self.microphysics != "seifert_beheng" or self.seifert_beheng_variant != "icon_2mom")):
            errors.append("icon_2mom_lprogmelt and icon_2mom_luse_mu_Dm_rain require "
                          "microphysics='seifert_beheng' with variant='icon_2mom'")
        if self.icon_2mom_lwf_bound_width_rel is not None:
            from legoesm.core.smooth import validate_smoothing_width
            try:
                validate_smoothing_width("icon_2mom_lwf_bound_width_rel",
                                         self.icon_2mom_lwf_bound_width_rel)
            except ValueError as exc:
                errors.append(str(exc))
            if self.microphysics != "seifert_beheng":
                errors.append("icon_2mom_lwf_bound_width_rel requires microphysics='seifert_beheng'")
        # Physics-scheme membership (mirror the integration.py factory sets so
        # a typo fails here, not only at JIT-compile inside integration.py).
        _valid_convection = VALID_CONVECTION_SCHEMES
        if self.convection not in _valid_convection:
            errors.append(
                f"convection must be one of {_valid_convection}, "
                f"got {self.convection!r}"
            )
        self.validate_icon_vdiff_lane()
        self.validate_icon_tmx_lane()
        _valid_turbulence = VALID_TURBULENCE
        if self.turbulence not in _valid_turbulence:
            errors.append(
                f"turbulence must be one of {_valid_turbulence}, "
                f"got {self.turbulence!r}"
            )
        from legoesm.atmosphere.physics.convection.config import (
            __param_spec__ as _conv_spec,
        )
        from legoesm.atmosphere.physics.turbulence.clubb import (
            __param_spec__ as _clubb_spec,
        )
        for _table, _active, _what, _spec in (
                (ZM_SCALAR_FIELDS, self.convection == "zhang_mcfarlane",
                 f"convection={self.convection!r}",
                 _conv_spec["ZhangMcFarlaneConfig"]["params"]),
                (CLUBB_SCALAR_FIELDS,
                 self.turbulence == "clubb" and self.turbulence_override is None,
                 f"turbulence={self.turbulence!r} (refused with a "
                 "turbulence_override too, which bypasses the threading)",
                 _clubb_spec["CLUBBParams"]["params"])):
            for _f, _leaf in _table.items():
                _v = getattr(self, _f)
                if _v is None:
                    continue
                if not _active:
                    errors.append(f"{_f} sets {_leaf} of a scheme this run "
                                  f"does not select; got {_what}")
                if _f in CLUBB_PROGNOSTIC_ONLY and not self.clubb_prognostic:
                    errors.append(f"{_f} is read only by prognostic CLUBB; "
                                  "set clubb_prognostic=True")
                _lo, _hi = _spec[_leaf]["bounds"]
                try:
                    # A YAML true/false is a bool, and bool is an int:
                    # refuse it, else it reads as 1.0/0.0 (#2708).
                    _ok = (not isinstance(_v, bool)
                           and _lo <= float(_v) <= _hi)
                except (TypeError, ValueError):
                    _ok = False
                if not _ok:
                    errors.append(f"{_f} must be a number in [{_lo}, {_hi}] "
                                  f"(the scheme's __param_spec__), got {_v!r}")
        if self.bechtold_snow_refill_width_kg_m2_s is not None:
            if self.convection != "bechtold":
                errors.append("bechtold_snow_refill_width_kg_m2_s is a Bechtold "
                              f"field; got convection={self.convection!r}")
            from legoesm.core.smooth import validate_smoothing_width
            try:
                validate_smoothing_width("bechtold_snow_refill_width_kg_m2_s",
                                         self.bechtold_snow_refill_width_kg_m2_s)
            except ValueError as exc:
                errors.append(str(exc))
        for _f in ZM_CHOICE_FIELDS:
            _v = getattr(self, _f)
            if _v is None:
                continue
            if self.convection != "zhang_mcfarlane":
                errors.append(f"{_f} is a Zhang-McFarlane field; got "
                              f"convection={self.convection!r}")
            from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
                parcel_heat_capacities,
            )
            try:
                parcel_heat_capacities(_v)
            except ValueError as exc:
                errors.append(f"{_f}: {exc}")
        for _f in ZM_TRIGGER_FIELDS:
            _v = getattr(self, _f)
            if _v is None:
                continue
            if self.convection != "zhang_mcfarlane":
                errors.append(f"{_f} is a Zhang-McFarlane field; got "
                              f"convection={self.convection!r}")
            from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
                validate_trigger_width,
            )
            try:
                validate_trigger_width(_v)
            except ValueError as exc:
                errors.append(f"{_f}: {exc}")
        _zw = {f: getattr(self, f) for f in ZM_WIDTH_FIELDS
               if getattr(self, f) is not None}
        if _zw:
            _nmm_w = self.cld_macmic_num_steps
            if not (self.convection == "zhang_mcfarlane"
                    and self.turbulence == "clubb"
                    and isinstance(_nmm_w, int) and _nmm_w >= 2):
                errors.append(
                    f"{sorted(_zw)} are read only by the ZM detrainment booking "
                    "of the MPAS macro/micro sub-cycle (convection="
                    "'zhang_mcfarlane', turbulence='clubb', "
                    "cld_macmic_num_steps>=2); got convection="
                    f"{self.convection!r}, turbulence={self.turbulence!r}, "
                    f"cld_macmic_num_steps={_nmm_w!r}, where they would be "
                    "silently inert")
            from legoesm.atmosphere.physics.convection.config import (
                ZhangMcFarlaneConfig as _ZMC,
            )
            from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
                validate_detrain_widths,
            )
            _zmd = _ZMC()
            try:
                validate_detrain_widths(*(
                    _zw.get(f, getattr(_zmd, leaf))
                    for f, leaf in ZM_WIDTH_FIELDS.items()))
            except (TypeError, ValueError) as exc:
                errors.append(f"{sorted(_zw)}: {exc}")
        if (self.clubb_trop_cloud_top_press is not None
                and self.turbulence != "clubb"):
            errors.append(
                "clubb_trop_cloud_top_press is a CLUBB field; got "
                f"turbulence={self.turbulence!r} (also refused with a "
                "turbulence_override, which bypasses the CLUBB branch)"
            )
        if self.clubb_q_flux_scale is not None:
            if self.turbulence != "clubb":
                errors.append(
                    "clubb_q_flux_scale is a CLUBB field; got "
                    f"turbulence={self.turbulence!r}")
            if self.clubb_prognostic:
                errors.append(
                    "clubb_q_flux_scale is a diagnostic-CLUBB mechanism probe; "
                    "the prognostic closure does not read it")
            if self.turbulence_override is not None:
                errors.append(
                    "clubb_q_flux_scale is refused with a turbulence_override "
                    "(the override is authoritative; set CLUBBConfig."
                    "q_flux_scale inside it)")
            band = self.clubb_q_flux_scale_sigma_band
            try:
                lo, hi = (float(band[0]), float(band[1])) if len(band) == 2 else (None, None)
            except (TypeError, ValueError):
                lo, hi = None, None
            if lo is None or not (0.0 <= lo < hi <= 1.0):
                errors.append(
                    "clubb_q_flux_scale needs clubb_q_flux_scale_sigma_band "
                    f"(lo, hi) with 0 <= lo < hi <= 1, got {band!r}")
        elif self.clubb_q_flux_scale_sigma_band is not None:
            errors.append(
                "clubb_q_flux_scale_sigma_band is set but clubb_q_flux_scale is "
                "None: the band does nothing on its own")
        _valid_surface_bulk = VALID_SURFACE_BULK
        if self.surface_bulk_scheme not in _valid_surface_bulk:
            errors.append(
                f"surface_bulk_scheme must be one of {_valid_surface_bulk}, "
                f"got {self.surface_bulk_scheme!r}"
            )
        _valid_thermo_conventions = ("legoesm", "aerobulk")
        if self.surface_thermo_convention not in _valid_thermo_conventions:
            errors.append(
                f"surface_thermo_convention must be one of "
                f"{_valid_thermo_conventions}, "
                f"got {self.surface_thermo_convention!r}"
            )
        _valid_stability = ("dyer1974", "beljaars_holtslag1991",
                            "grachev2007_sheba", "gryanik2020", "gfs",
                            "wrf_revmm5", "mynn_sfc", "most_revisit_j3")
        # A tiled surface WITH REAL LAND is exempt from the second check
        # below: its land tile is ocean_cfg._replace(bulk_scheme="most", ...)
        # (physics_pipeline ~:701), so it INHERITS the injected
        # stability_scheme and runs the land Monin-Obukhov law with it — real
        # land fluxes move even though the top-level scheme is "constant"
        # (codex R3 P2: the first form of that guard was too broad and would
        # have rejected this working configuration).  "Real land" is the same
        # predicate used elsewhere in this method: an explicit mask, or an
        # active tile with a topography that actually derives f_land > 0 —
        # an IDEALIZED topography ("flat" or "gaussian") gives f_land == 0 in
        # every cell, so the tiled path never engages and the scheme would be
        # diagnostic-only again (codex R4 P2).
        # IDEALIZED topography derives no land: "flat" is zero elevation and
        # "gaussian" is an idealized bell that the driver deliberately leaves
        # all-ocean (its positive tails would otherwise label the entire globe
        # land).  Only a real elevation file or an explicit mask gives land.
        _idealized_topography = self.topography in ("flat", "gaussian")
        _tiled_with_real_land = self.surface_tiled and bool(
            (self.land_mask_path or self.geography)
            or ((self.slab_land_active or self.use_multilayer_land)
                and not _idealized_topography))
        if self.surface_unstable_scheme not in VALID_UNSTABLE_SCHEMES:
            errors.append(
                f"surface_unstable_scheme must be one of {VALID_UNSTABLE_SCHEMES}, "
                f"got {self.surface_unstable_scheme!r}"
            )
        elif (self.surface_unstable_scheme != "native"
                and self.surface_bulk_scheme not in ("coare3", "large_yeager")
                and not _tiled_with_real_land):
            # constant/none have no stability; large_yeager_cesm runs the CESM
            # solver, which has its own fixed unstable form and ignores it.
            errors.append(
                f"surface_unstable_scheme={self.surface_unstable_scheme!r} "
                f"needs surface_bulk_scheme 'coare3' or 'large_yeager' (the "
                f"iterative MOST solver) or surface_tiled=True whose land tile "
                f"runs MOST; otherwise it would be ignored."
            )
        if self.surface_stability_scheme not in _valid_stability:
            errors.append(
                f"surface_stability_scheme must be one of {_valid_stability}, "
                f"got {self.surface_stability_scheme!r}"
            )
        # The stability selector only acts on the STABLE branch of the
        # iterative MOST solver, and surface_layer.compute_surface_fluxes
        # routes ONLY ("most", "coare3", "large_yeager") through that solver —
        # bulk_scheme="constant" takes the constant-Cd path and ignores
        # stability entirely.  But the 2 m diagnostic (diagnostics.py) builds
        # a COARE profile with the selected scheme regardless, so the pair
        # would leave the physics untouched while MOVING the published tas.
        # A knob that changes only the diagnostic is worse than an inert one
        # (codex review P2) — reject it, unless _tiled_with_real_land above.
        elif (self.surface_stability_scheme != "dyer1974"
                and self.surface_bulk_scheme in ("constant", "none")
                and not _tiled_with_real_land):
            errors.append(
                f"surface_stability_scheme="
                f"{self.surface_stability_scheme!r} needs a "
                f"stability-dependent surface_bulk_scheme ('coare3' or "
                f"'large_yeager' — 'most' is a turbulence-config bulk_scheme, "
                f"not an experiment-level one, and VALID_SURFACE_BULK "
                f"rejects it), or surface_tiled=True whose land tile runs "
                f"MOST; with 'constant' and untiled surfaces the fluxes "
                f"ignore the stable branch entirely and only the 2 m "
                f"diagnostic would move."
            )
        # "none" is honoured only where the bulk BL kick is the sole surface
        # exchange: a turbulence scheme, the learned parameterization, or a land
        # model/tile would still run its own surface fluxes (or lose its energy
        # balance), so reject those pairings rather than half-apply "none".
        if self.surface_bulk_scheme == "none":
            _sfc_consumers = [
                name for name, on in (
                    (f"turbulence={self.turbulence!r}", self.turbulence != "none"),
                    ("physics_parameterization="
                     f"{self.physics_parameterization!r}",
                     self.physics_parameterization != "none"),
                    ("surface_tiled=True", self.surface_tiled),
                    ("slab_land_active=True", self.slab_land_active),
                    ("use_multilayer_land=True", self.use_multilayer_land),
                ) if on]
            # Knobs that only shape the bulk exchange are inert under "none".
            _defaults = type(self)._field_defaults
            _sfc_consumers += [
                f"{k}={getattr(self, k)!r}" for k in (
                    "C_H", "C_E", "surface_gustiness_zi",
                    "surface_thermo_convention", "surface_z_ref_model_level",
                    "surface_ocean_q_sfc_saline")
                if getattr(self, k) != _defaults[k]]
            if _sfc_consumers:
                errors.append(
                    "surface_bulk_scheme='none' (no surface fluxes) is "
                    "incompatible with " + ", ".join(_sfc_consumers) +
                    ": each runs or shapes a surface exchange.")
        # A non-"constant" surface scheme upgrades the ATMOSPHERE surface layer
        # (via _resolve_turbulence on the turbulence config).  With
        # turbulence="none" there is no SurfaceLayerConfig to update, so the
        # atmosphere would silently stay on its fallback fluxes while the
        # ocean/coupler tiles switch to MOST — an inconsistent interface.  Reject
        # loudly (codex review HIGH#2).
        if (self.surface_bulk_scheme not in ("constant", "none")
                and self.turbulence == "none"):
            errors.append(
                f"surface_bulk_scheme={self.surface_bulk_scheme!r} requires a "
                f"turbulence scheme (turbulence != 'none') so the atmosphere "
                f"surface layer uses the same bulk-flux algorithm as the ocean "
                f"tile; got turbulence='none'."
            )
        # Tiled (mosaic) surface fluxes inject a per-tile flux as the BL bottom
        # boundary condition; only the kernels that accept the injected
        # ``surface_flux=(tau_x, tau_y, shflx, lhflx, ustar)`` tuple can consume
        # it (louis and the CLUBB family — clubb_lite / clubb, the latter routing
        # the flux through clubb_step's kinematic prescribed-BC interface).
        # Reject any other scheme loudly rather than silently ignoring the
        # request (dispatch hardening).
        _tiled_turbulence = ("louis", "clubb_lite", "clubb", "icon_vdiff")
        if self.surface_tiled and self.turbulence not in _tiled_turbulence:
            errors.append(
                f"surface_tiled=True is currently supported only with "
                f"turbulence in {_tiled_turbulence} (the kernels that consume the "
                f"injected tiled surface flux); got turbulence={self.turbulence!r}."
            )
        if self.surface_tiled and not (self.slab_land_active
                                       or (self.land_mask_path or self.geography)
                                       or self.use_multilayer_land):
            errors.append(
                "surface_tiled=True requires an active land tile "
                "(--slab-land-active, --use-multilayer-land, or a land-mask file); "
                "otherwise there is no land tile to give its own surface scheme. "
                "use_multilayer_land is an active tile whose land fraction comes "
                "from --topography (elevation-derived f_land) when no mask is given."
            )
        # ...but the multilayer tile can only get f_land from topography — a FLAT
        # topography gives f_land==0 everywhere (no land), which would silently
        # no-op the requested land tile.  Require real topography OR an explicit
        # mask when multilayer is the sole land-tile signal.
        # Any requested land tile, slab or multilayer, tiled or not: an
        # idealized topography derives no land at all, so the tile runs over
        # zero land and goes silently inert -- the trap that cost the AMIP
        # campaign three tuning waves. Refused, not warned.
        if ((self.use_multilayer_land or self.slab_land_active)
                and not (self.land_mask_path or self.geography)
                and self.land_fraction_source != "era5"
                and _idealized_topography):
            errors.append(
                f"a land tile was requested (use_multilayer_land="
                f"{self.use_multilayer_land}, slab_land_active="
                f"{self.slab_land_active}) with an idealized "
                f"topography={self.topography!r} and no land-mask file, which "
                "has NO land anywhere (f_land is 0 in every cell), so the tile "
                "would silently no-op — pass a real elevation file to --topography, a "
                "--land-mask-file, or --land-fraction-source era5."
            )
        # The same "no land anywhere" trap, on the MESH lane, which does not use
        # surface_tiled and so never reached the check above: the flux handoff
        # (and any calibrated canopy conductance riding it) would build no soil
        # column at all and go silently inert.  A degenerate all-ocean MASK FILE
        # cannot be seen from the config.  The driver checks that case too, but
        # only fatally for a SINGLE-rank run: under a cell partition a rank
        # legitimately owns no land, and the cross-rank vote that would settle it
        # cannot be placed safely (it would sit downstream of per-rank setup that
        # can raise, leaving peers blocked).  Counting land points in the mask
        # file HERE, where the check is rank-symmetric, is the open follow-up.
        if (self.land_beta_soil and not (self.land_mask_path or self.geography)
                and _idealized_topography):
            errors.append(
                f"land_beta_soil with an idealized topography"
                f"={self.topography!r} and no land-mask file has NO land "
                "(f_land is 0 everywhere), so no soil column is built and the "
                "land-flux handoff is silently inert — pass a real "
                "--topography or a --land-mask-file."
            )
        # Deploying the baked land parameters under the physics they were
        # calibrated under — the biophysics LMIP two-leaf canopy. The
        # overlapping keys are CHECKED, not overridden, so a run can never
        # believe it is on the calibrated model while one key disagrees; the
        # settings with no config key of their own (soil growth factor, the
        # canopy's intrinsic stomata) come from the one shared setup.
        if self.land_calibrated_physics:
            from legoesm.land.config import biophysics_lmip_two_leaf_setup
            _cal = biophysics_lmip_two_leaf_setup()
            _grid = _cal["soil_grid"]
            if not self.use_multilayer_land:
                errors.append(
                    "land_calibrated_physics=True requires use_multilayer_land=True: "
                    "the calibrated tables are a MULTILAYER bake and the slab tile "
                    "has no equivalent (its coupled implementation is the driver's "
                    "own _step_slab_land, not the calibrated legoesm.land.slab_land "
                    "model)."
                )
            _want = {
                # The canopy runs its own Ball-Berry stomata, so the coupled
                # stomatal beta must be OFF: on, it throttles the same
                # conductance a second time.
                "land_stomatal_beta": (self.land_stomatal_beta, False),
                "land_surface_scheme": (self.land_surface_scheme, "two_leaf"),
                "multilayer_n_layers": (self.multilayer_n_layers, _grid.n_layers),
                "multilayer_soil_depth": (self.multilayer_soil_depth,
                                          _grid.total_depth),
                # gs_max only feeds the Jarvis model, which the calibrated setup
                # does not select — but the setup replaces the whole stomatal
                # config, so a value set here would vanish without a word.
                "land_gs_max": (self.land_gs_max, _cal["stomata"].gs_max),
                # The land setup forces this on, so `false` here would pass
                # validation and then be silently reversed.
                "snow_albedo_feedback": (self.snow_albedo_feedback,
                                         _cal["snow_albedo_feedback"]),
            }
            for _key, (_got, _exp) in _want.items():
                if _got != _exp:
                    errors.append(
                        f"land_calibrated_physics=True requires {_key}={_exp!r} "
                        f"(the value the baked tables were fitted under); got "
                        f"{_got!r}. Set it or drop land_calibrated_physics — "
                        "these are not silently overridden."
                    )
            # ONLY THE UNSTRUCTURED (MESH) LANE CAN CARRY THIS TODAY, and the
            # reason is specific: that lane hands the atmosphere the land tile's
            # SOLVED sensible and latent fluxes, so the calibrated canopy
            # conductance arrives as the number the land model computed.  Every
            # other lane re-derives the land flux from a scaled saturation
            # humidity, which cannot reproduce it — the land scheme applies its
            # throttle to the humidity GRADIENT and bypasses it for snow and
            # dew, so the re-derivation can reach the opposite SIGN, and the
            # atmosphere's exchange coefficient uses a scalar roughness where
            # the land uses a per-column tuned one.  Both reviewers refuted the
            # humidity route independently (2026-08-19).  Extending the FLUX
            # handoff to the structured lanes means carrying those fluxes at the
            # radiation cadence through SegmentCarry; until then, refuse rather
            # than deploy the tables under a coupling that cannot express them.
            _is_mesh_lane = self.column_loop_lane
            if not _is_mesh_lane:
                errors.append(
                    "land_calibrated_physics=True is supported only on the MPAS "
                    f"(Voronoi) lane today; discretization={d.discretization!r} "
                    "re-derives the land flux from a scaled saturation humidity "
                    "instead of taking the land tile's solved flux, which cannot "
                    "reproduce the calibrated canopy conductance (and can reach "
                    "the wrong sign over snow and dew). Run the calibrated arm on "
                    "the mesh lane. (There is no partial form: the soil growth "
                    "factor and the carbon scheme this switch supplies have no "
                    "config keys of their own.)"
                )
        # Transient land-use cover re-weights the MULTILAYER land vegetation params
        # from a transient surfdata; without both signals it would silently no-op
        # (there is no slab-land transient-cover path).  Fail early rather than run
        # a static-cover land while the user believes cover is evolving.
        if self.transient_land_cover:
            if not self.use_multilayer_land:
                errors.append(
                    "transient_land_cover=True requires use_multilayer_land=True: "
                    "the transient cover re-weights the multilayer LandSurfaceParams "
                    "(there is no slab-land transient-cover path)."
                )
            if not self.land_cover_surfdata:
                errors.append(
                    "transient_land_cover=True requires land_cover_surfdata to point "
                    "at a transient legoesm_surfdata NetCDF (pft_frac(year, npft, "
                    "lat, lon) in percent, CLM5 17-PFT axis); none was set."
                )
        if not (self.surface_z0_land > 0.0):
            errors.append(
                f"surface_z0_land must be a positive roughness length [m]; "
                f"got {self.surface_z0_land!r}."
            )
        # Prognostic soil-water bucket: needs an active land tile to step,
        # and physically-bounded parameters.
        if self.land_soil_bucket and not (
                self.slab_land_active or (self.land_mask_path or self.geography)):
            errors.append(
                "land_soil_bucket=True requires an active land tile "
                "(--slab-land-active or a land-mask file); there is no land "
                "surface to carry soil water otherwise."
            )
        # NaN-safe guards: ``NaN > 0`` / ``NaN < 0`` are both False, so a bare
        # comparison would let a NaN slip through and poison the infiltration cap.
        if not (math.isfinite(self.land_K_infiltration)
                and self.land_K_infiltration > 0.0):
            errors.append(
                f"land_K_infiltration must be a positive, finite saturated "
                f"infiltration capacity [m/s]; got {self.land_K_infiltration!r}."
            )
        if not (math.isfinite(self.land_infil_suction_boost)
                and self.land_infil_suction_boost >= 0.0):
            errors.append(
                f"land_infil_suction_boost (Green-Ampt psi_f/L_f) must be finite "
                f"and >= 0; got {self.land_infil_suction_boost!r}."
            )
        if not (self.land_bucket_w_max > 0.0):
            errors.append(
                f"land_bucket_w_max must be a positive bucket capacity "
                f"[kg/m^2]; got {self.land_bucket_w_max!r}."
            )
        if not (0.0 < self.land_beta_min <= 1.0):
            errors.append(
                f"land_beta_min (min soil-moisture availability) must be in "
                f"(0, 1]; got {self.land_beta_min!r}."
            )
        if not (0.0 <= self.land_bucket_w_init_frac <= 1.0):
            errors.append(
                f"land_bucket_w_init_frac (initial fill fraction) must be in "
                f"[0, 1]; got {self.land_bucket_w_init_frac!r}."
            )
        # --- MPAS lane land-surface consistency (fail-fast, no silent no-ops)
        # The standalone MPAS lane builds its physics from combined.make_physics
        # (NOT the driver PhysicsPipeline), so the pipeline land tile
        # (slab_land_active / land_soil_bucket / surface_tiled) never executes
        # there — accepting those flags on MPAS ran a 60-day A/B against a
        # byte-identical twin (2026-07-23).  Conversely the MPAS land boundary
        # knobs are consumed only by the MPAS lane.
        # Lane detection keys on BOTH fields: the _run_column dispatch actually
        # keys on grid_type (any Voronoi alias), and discretization stays
        # consistent only via run_amip's postprocessor; a mismatched pair is
        # fail-closed at the component factory, but the guard here must not
        # emit a wrong-lane message for grid_type-keyed configs (codex F4,
        # alias set via normalize_grid_type per codex F-B3).
        _is_mpas = self.column_loop_lane
        _pus = self.physics_update_steps
        if not isinstance(_pus, int) or isinstance(_pus, bool) or _pus < 1:
            errors.append(
                f"physics_update_steps must be an int >= 1, got {_pus!r}")
        elif _pus > 1:
            if not _is_mpas:
                errors.append(
                    f"physics_update_steps={_pus} is wired into the MPAS lane "
                    "only (combined.make_physics cadence variants); it would "
                    "be silently inert here")
            _rus = self.rad_update_steps
            if _rus < _pus or _rus % _pus != 0:
                errors.append(
                    f"rad_update_steps={_rus} must be a multiple of "
                    f"physics_update_steps={_pus} (>= it) so radiation is "
                    "recomputed on physics steps; a held-physics step cannot "
                    "solve radiation")
            if self.convection == "tiedtke":
                errors.append(
                    f"physics_update_steps={_pus} with convection='tiedtke': "
                    "Tiedtke's moisture-convergence trigger reads the "
                    "dynamics water-vapour tendency of the step physics "
                    "runs on, and held-physics steps would drop the "
                    "intervening dynamics tendencies; use "
                    "physics_update_steps=1")
        # R-ex (D-REX-1) checkpoint/radiation alignment is NOT checked here:
        # it depends on the EFFECTIVE timestep, which the driver may clamp
        # (CFL) after this validation -- see
        # checkpoint_radiation_cadence_error, called by ModelDriver.setup.
        _nmm = self.cld_macmic_num_steps
        if not isinstance(_nmm, int) or isinstance(_nmm, bool) or _nmm < 1:
            errors.append(
                f"cld_macmic_num_steps must be an int >= 1, got {_nmm!r}")
        elif _nmm > 1:
            if not _is_mpas:
                errors.append(
                    f"cld_macmic_num_steps={_nmm} is wired into the MPAS lane "
                    "only (combined.make_physics macmic loop); it would be "
                    "silently inert here")
            if self.turbulence == "none" and self.microphysics == "none":
                errors.append(
                    f"cld_macmic_num_steps={_nmm} sub-cycles turbulence and "
                    "microphysics, but both are 'none'")
        if self._liquid_partition_resolved():
            # CLUBB's liquid exchange REPLACES the host's cloud water with the
            # closure's equilibrium diagnosis, so the microphysics must read the
            # REPLACED value; CAM guarantees that by sequential-update splitting
            # inside its macmic loop (physpkg.F90:2097-2101).  This model uses
            # that order only when the loop runs: at cld_macmic_num_steps=1 the
            # combined physics takes the PARALLEL branch
            # (combined.py ``_accumulate_step``), where every module is
            # evaluated on the same start-of-step state and the tendencies are
            # SUMMED.  The final liquid would then be the closure's equilibrium
            # PLUS a microphysical increment computed from the stale, 2-3x
            # smaller liquid -- and since autoconversion goes as roughly the
            # 2.5th power of cloud water, that sink is wrong by nearly an order
            # of magnitude.  Water is still conserved, so nothing would fail
            # loudly; the climate would simply be wrong.  Refuse instead.
            if _nmm is None or not isinstance(_nmm, int) or _nmm < 2:
                errors.append(
                    "clubb_liquid_partition=True needs cld_macmic_num_steps>=2: "
                    "the closure REPLACES the host cloud water, so the "
                    "microphysics has to run on the replaced value, and only "
                    "the macro/micro sub-cycle applies the modules in sequence. "
                    f"At cld_macmic_num_steps={_nmm!r} they are evaluated in "
                    "parallel on the same state and summed, which leaves the "
                    "microphysical sinks evaluated on the pre-exchange liquid")
            # The diagnostic condensate floors exist to compensate for the very
            # liquid this lever restores, so with it on they are added on top of
            # the closure's own water and the clouds are opaque twice over.
            # They act on the RADIATIVE condensate, not on the prognostic
            # tracers, so this is an opacity error rather than a break in the
            # exchange's tracer-water pairing (codex corrected the rationale) --
            # but it is still a mechanism to switch OFF, not a number to retune.
            #
            # Checked against the RESOLVED cloud config, because ``None`` here
            # does not mean "no floor": it means "take the scheme's default",
            # which is non-zero.  Both floors count: the stratiform
            # ``q_c_diagnostic`` and the independent convective
            # ``conv_cloud_condensate`` term in cloud_fraction.py.
            try:
                from legoesm.atmosphere.physics.clouds.config import (
                    build_cloud_config,
                )
                _cc = build_cloud_config(
                    self.cloud_scheme,
                    q_c_diagnostic=self.cloud_q_c_diagnostic,
                    conv_cloud_condensate=self.cloud_conv_cloud_condensate,
                    convective_cloud=bool(self.convective_cloud))
            except Exception:                       # pragma: no cover
                _cc = None                          # reported by its own check
            if _cc is not None:
                _floors = [
                    (n, v) for n, v in
                    (("q_c_diagnostic", getattr(_cc, "q_c_diagnostic", 0.0)),
                     ("conv_cloud_condensate",
                      getattr(_cc, "conv_cloud_condensate", 0.0)
                      if bool(self.convective_cloud) else 0.0))
                    if v
                ]
                if _floors:
                    errors.append(
                        "clubb_liquid_partition=True leaves a diagnostic "
                        "condensate floor active in the RESOLVED cloud config "
                        f"({', '.join(f'{n}={v!r}' for n, v in _floors)}). "
                        "Those floors exist to compensate for the missing "
                        "closure liquid this lever restores, so they would be "
                        "imposed on top of it and the clouds would be made "
                        "opaque twice. Set them to 0 explicitly (None means "
                        "the scheme's non-zero default, not 'off')")
        if _is_mpas:
            # Grid operators the column-loop meshes (MPAS Voronoi, FV3-duo
            # columns) do not provide: column moisture convergence and the
            # resolved w (review 2026-10-10 F23/F24, majority vote).  A scheme
            # whose SOURCE or trigger is one of them is refused; Tiedtke /
            # Bechtold close on their documented saturation proxy -> named.
            if self.convection != "none":
                from legoesm.atmosphere.physics.convection.integration import (
                    convection_scheme_traits)
                _ctr = convection_scheme_traits(self.convection)
                if _ctr.is_simple_mc_consumer or _ctr.is_w_grid_consumer:
                    errors.append(
                        f"convection={self.convection!r} reads a grid operator "
                        "(moisture convergence / resolved w) the column-loop "
                        "lane (MPAS / FV3-duo column) does not provide: Kuo "
                        "would run inert, Kain-Fritsch on a CAPE-only trigger. "
                        "Use a lat-lon / cube / spectral lane or another scheme.")
                elif _ctr.is_mc_consumer:
                    _wlog.warning(
                        "SILENT DROP: convection=%r closes on its saturation "
                        "proxy on the column-loop lane (no moisture-convergence "
                        "operator there), not on the resolved moisture "
                        "convergence it uses on lat-lon / cube / spectral.",
                        self.convection)
            for _flag in ("slab_land_active", "land_soil_bucket",
                          "surface_tiled"):
                if getattr(self, _flag):
                    errors.append(
                        f"{_flag}=True is silently inert on the MPAS lane "
                        "(its physics comes from combined.make_physics, not "
                        "the driver pipeline). Use the MPAS land boundary "
                        "knobs instead: land_lapse_K_per_km / "
                        "land_beta."
                    )
            # Inert-corner rejection (codex F1-F3): each knob needs the
            # machinery it modifies to actually be on.
            if (self.land_lapse_K_per_km > 0.0
                    and self.radiation == "none"):
                errors.append(
                    "land_lapse_K_per_km adjusts the SST-forcing "
                    "surface anchor, which is only built when radiation != "
                    "'none' — the knob would be silently inert."
                )
            if self.land_beta not in (None, 1.0) and self.turbulence == "none":
                errors.append(
                    "land_beta throttles the turbulence surface "
                    "humidity; turbulence='none' has no surface latent flux "
                    "to throttle — the knob would be silently inert."
                )
            if (self.land_calibrated_physics and self.use_multilayer_land
                    and not self.land_beta_soil):
                # Without this the mesh lane SOLVES the land tile's humidity
                # and fluxes and then throws them away, keeping the static
                # land_beta instead — so the fitted plant model would
                # change the land tile's own temperature and nothing the
                # atmosphere sees (codex round 3).  A calibrated run whose
                # canopy conductance never reaches the atmosphere is the same
                # inert-parameter defect the flag exists to remove.
                errors.append(
                    "land_calibrated_physics=True on the MPAS lane requires "
                    "land_beta_soil=True: without it the lane discards the "
                    "land tile's solved humidity and fluxes and keeps the static "
                    "land_beta, so the calibrated canopy conductance would "
                    "never reach the atmosphere."
                )
            if self.land_beta_soil and self.turbulence != "none":
                # The land tile's SOLVED fluxes are handed to the turbulence
                # kernel, and a kernel whose signature has no ``surface_flux``
                # argument REFUSES them — at run time, after the job has started.
                # Ask the same signature scan the runtime guard uses, so a run
                # that could never couple the land fluxes fails at config time
                # instead of hours in (codex round 5).
                from legoesm.atmosphere.physics.turbulence.integration import (
                    schemes_accepting_surface_flux,
                )
                _flux_ok = schemes_accepting_surface_flux()
                if self.turbulence not in _flux_ok:
                    errors.append(
                        f"land_beta_soil=True hands the land tile's solved "
                        f"surface fluxes to the turbulence scheme, but "
                        f"{self.turbulence!r} takes no 'surface_flux' argument "
                        f"and refuses them at run time. Use one of {_flux_ok}."
                    )
            if (self.land_params_refresh and self.use_multilayer_land
                    and self.land_surface_scheme != "two_leaf"):
                errors.append(
                    "land_params_refresh=True rebuilds the two-leaf "
                    "canopy's parameters from the surfdata climatology each "
                    f"land step; land_surface_scheme={self.land_surface_scheme!r} "
                    "takes its parameters from another provider, which this "
                    "refresh does not rebuild. Set land_params_refresh="
                    "false for this scheme."
                )
            if self.land_beta_soil:
                # Traced beta_soil needs the multilayer land producing it and
                # the turbulence surface flux consuming it (inert-corner
                # rejection, same doctrine as the static knobs above).
                if not self.use_multilayer_land:
                    errors.append(
                        "land_beta_soil threads the multilayer land's "
                        "root-zone beta_soil into the turbulence surface "
                        "humidity; it requires use_multilayer_land=True."
                    )
                if self.turbulence == "none":
                    errors.append(
                        "land_beta_soil throttles the turbulence "
                        "surface humidity; turbulence='none' has no surface "
                        "latent flux to throttle — the flag would be "
                        "silently inert."
                    )
            # flat topography yields all-zero f_land UNLESS an explicit land
            # mask overrides it (codex F-B2); the driver's runtime all-zero
            # guard remains authoritative for degenerate mask files.
            if ((self.land_lapse_K_per_km > 0.0
                 or self.land_beta not in (None, 1.0))
                    and self.topography in ("flat", "gaussian")
                    and not (self.land_mask_path or self.geography)):
                errors.append(
                    "land_lapse_K_per_km/land_beta need a land "
                    f"fraction, but topography={self.topography!r} (with no land-mask "
                    "file) yields an all-zero f_land — the knobs would "
                    "change nothing."
                )
        else:
            if self.land_lapse_K_per_km != 0.0 or self.land_beta not in (None, 1.0):
                errors.append(
                    "land_lapse_K_per_km/land_beta are MPAS-lane "
                    f"knobs; discretization={d.discretization!r} has its own "
                    "land tile (slab_land_active / use_multilayer_land) and "
                    "would silently ignore them."
                )
            if self.land_beta_soil:
                errors.append(
                    "land_beta_soil is an MPAS-lane flag; "
                    f"discretization={d.discretization!r} threads beta_soil "
                    "through its own tiled land pipeline "
                    "(physics_pipeline._land_tile_q_sfc) and would silently "
                    "ignore it."
                )
            if self.mpas_qv_smooth_del2_m2s != 0.0:
                errors.append(
                    "mpas_qv_smooth_del2_m2s is an MPAS-lane knob; "
                    f"discretization={d.discretization!r} already smooths q_v "
                    "in its step factories (qv_smooth_coeff) and would "
                    "silently ignore it."
                )
            if self.mpas_qv_smooth_del4_m4s != 0.0:
                errors.append(
                    "mpas_qv_smooth_del4_m4s is an MPAS-lane knob; "
                    f"discretization={d.discretization!r} already smooths q_v "
                    "in its step factories (qv_smooth_coeff) and would "
                    "silently ignore it."
                )
            # The prognostic ice skin is carried by the column loop, the
            # compiled / per-step / operator-split (tiled, lat-band SPMD)
            # lanes (#2106).  The spectral lane and the closed fv3_duo lane
            # (its own HS/Kessler loop) do not carry it.
            if self.ice_skin_prognostic is True and d.discretization in (
                    "spectral", "fv3_duo"):
                errors.append(
                    "ice_skin_prognostic is not wired on the "
                    f"discretization={d.discretization!r} lane; it would "
                    "silently keep the constant T_ice anchor."
                )
        # What the compiled PhysicsPipeline lanes (lat-lon, cube; neither the
        # column loop nor spectral) and the spectral lane would silently drop
        # (composable-physics design P1, 2026-10-10). Opt-in features are
        # refused by name; drops a DEFAULT config already makes (Tiedtke is
        # the run_amip --convection default, Bechtold CMT=None resolves on,
        # params_refresh defaults True) log a warning (_wlog, as the
        # NON-CONSERVING notices above) instead of refusing the
        # default command. ponytail: flip those to errors.append once the
        # pipeline is retired from production (design P6).
        if not (_is_mpas or runs_spectral_lane(d.discretization)):
            _where = (f"the PhysicsPipeline lane (discretization="
                      f"{d.discretization!r}, grid_type={g.grid_type!r})")
            _cmt = (f"convection={self.convection!r} computes convective "
                    f"momentum transport (CMT on), which {_where} discards "
                    "(its du/dv sum never reads du_dt_conv). Use the MPAS / "
                    "FV3-duo column lane or spectral"
                    + (", or bechtold_enable_cmt=false."
                       if self.convection == "bechtold"
                       else ", or emanuel_enable_cmt=false."
                       if self.convection == "emanuel" else "."))
            _drops = []
            if self.cloud_vertical_overlap_optics != "none":
                errors.append(
                    f"cloud_vertical_overlap_optics="
                    f"{self.cloud_vertical_overlap_optics!r} is not applied on "
                    f"{_where}: its radiation solves grid-mean cloud paths "
                    "only (no McICA / max-random subcolumns). Use the MPAS / "
                    "FV3-duo column lane or spectral, or 'none'.")
            # zhang_mcfarlane is not refused: the pipeline sums its CMT
            # (du_dt_conv) like Tiedtke's since 2026-12-05.
            if self.convection == "zhang_mcfarlane" and self.enable_latlon_spmd:
                errors.append(
                    "convection='zhang_mcfarlane' is not wired on the lat-band "
                    "SPMD lane (enable_latlon_spmd=True): its carry does not "
                    "seed or thread ZM's lagged PBL height; use the "
                    "single-rank compiled lane.")
            if self.convection == "zhang_mcfarlane" and g.grid_type == "latlon":
                _wlog.warning(
                    "NON-CONSERVING path: ZM's momentum transport reaches the "
                    "lat-lon C-grid faces through the physics wind lift, "
                    "which has no heating correction (energy -2.6e-4 W/m2 "
                    "global, 0.56 W/m2 max column, 3.4 % face column momentum "
                    "on a 16x32 L8 test fixture; production size unmeasured; "
                    "issue #2862).")
            if ((self.convection == "bechtold"
                    and self.bechtold_enable_cmt)
                    or (self.convection == "emanuel"
                        and self.emanuel_enable_cmt)):
                errors.append(_cmt)
            elif (self.convection == "bechtold"
                    and self.bechtold_enable_cmt is None):
                _drops.append(_cmt)
            if self.land_params_refresh and self.use_multilayer_land:
                _drops.append(
                    f"land_params_refresh=True is inert on {_where}: "
                    "only the column loop rebuilds LAI / canopy height / soil "
                    "albedo each land step (land_params_refresh=false / "
                    "--no-mpas-land-params-refresh "
                    "silences this).")
            if self.clubb_prognostic:
                errors.append(
                    f"clubb_prognostic=True is not wired on {_where}: its "
                    "segment carry has no CLUBB-moment slot, so the CLUBB "
                    "call fails at trace time. Use the MPAS or FV3-duo "
                    "column lane.")
            if _drops:
                _wlog.warning("SILENT DROP: " + " | ".join(_drops))
        elif not _is_mpas and self.use_multilayer_land:
            errors.append(
                "use_multilayer_land=True is built but never stepped on the "
                "spectral lane (no land in _run_spectral; the f_land path is "
                "refused there). Use the MPAS or FV3-duo column lane.")
        if not (math.isfinite(self.land_lapse_K_per_km)
                and 0.0 <= self.land_lapse_K_per_km <= 20.0):
            errors.append(
                f"land_lapse_K_per_km must be finite in [0, 20] "
                f"(0=off, 6.5=ICAO standard); got "
                f"{self.land_lapse_K_per_km!r}."
            )
        if self.land_beta is not None and not (math.isfinite(self.land_beta)
                and 0.0 <= self.land_beta <= 1.0):
            errors.append(
                f"land_beta (land evaporation efficiency) must be finite "
                f"in [0, 1]; got {self.land_beta!r}."
            )
        # Numerics diffusivity, not a trainable closure: 0 = off; upper bound
        # 1e8 m^2/s is far above any del2 a stable explicit step admits (the
        # driver additionally enforces the mesh-specific CFL/monotonicity
        # bound at setup — presence of a q_v tracer is checked there too).
        if not (math.isfinite(self.mpas_qv_smooth_del2_m2s)
                and 0.0 <= self.mpas_qv_smooth_del2_m2s <= 1.0e8):
            errors.append(
                f"mpas_qv_smooth_del2_m2s (horizontal q_v del2 diffusivity "
                f"[m^2/s]) must be finite in [0, 1e8]; got "
                f"{self.mpas_qv_smooth_del2_m2s!r}."
            )
        if not (math.isfinite(self.latlon_qv_smooth_del4_m4s)
                and 0.0 <= self.latlon_qv_smooth_del4_m4s <= 1.0e18):
            errors.append(
                f"latlon_qv_smooth_del4_m4s (horizontal q_v del4 diffusivity "
                f"[m^4/s]) must be finite in [0, 1e18]; got "
                f"{self.latlon_qv_smooth_del4_m4s!r}.")
        elif (self.latlon_qv_smooth_del4_m4s != 0.0
              and not (d.column_lane and d.discretization == "latlon_cgrid")):
            errors.append(
                "latlon_qv_smooth_del4_m4s is the lat-lon COLUMN lane's q_v "
                "smoother (dycore.column_lane with latlon_cgrid); "
                f"discretization={d.discretization!r}, column_lane="
                f"{d.column_lane!r} would silently ignore it.")
        # Same shape one order up: 0 = off, and the ceiling is far above any
        # biharmonic a stable explicit step admits (the driver enforces the
        # mesh-specific bound nu4*dt*g_max^2 <= 0.5 at setup).
        if not (math.isfinite(self.mpas_qv_smooth_del4_m4s)
                and 0.0 <= self.mpas_qv_smooth_del4_m4s <= 1.0e18):
            errors.append(
                f"mpas_qv_smooth_del4_m4s (horizontal q_v del4 diffusivity "
                f"[m^4/s]) must be finite in [0, 1e18]; got "
                f"{self.mpas_qv_smooth_del4_m4s!r}."
            )
        # Ice-skin inert corners: the skin integrates the physics' exported
        # surface fluxes (radiation channel), so radiation="none" would leave
        # it frozen at its seed forever; a thickness override without the
        # boolean gate would be silently inert.
        # "rrtmg" is this driver's alias for the RRTMGP builder (the production
        # deck spells it that way); both reach the standalone radiation path.
        if self.cloud_cap_floor_on and (self.cloud_scheme == "none"
                                        or self.radiation not in ("rrtmgp", "rrtmg")):
            errors.append(
                "cloud_cap_floor_on requires an active cloud scheme and rrtmgp/rrtmg "
                f"radiation (cloud_scheme={self.cloud_scheme!r}, radiation={self.radiation!r}); "
                "otherwise the polar-cap radiative floor would be a silent no-op.")
        if self.ice_skin_prognostic is True and self.radiation == "none":
            errors.append(
                "ice_skin_prognostic integrates the surface energy "
                "fluxes exported by the physics; radiation='none' computes "
                "none — the skin would stay at its seed forever."
            )
        if (self.ice_thickness_m != 2.0
                and self.ice_skin_prognostic is False):
            errors.append(
                f"ice_thickness_m={self.ice_thickness_m!r} requires "
                "ice_skin_prognostic=True (the override would be "
                "silently inert)."
            )
        _sia = ("auto", "constant", "maykut_untersteiner", "snow_ponds")
        if self.sea_ice_albedo_scheme not in _sia:
            errors.append(
                f"sea_ice_albedo_scheme={self.sea_ice_albedo_scheme!r} "
                f"unknown; choose one of {_sia}.")
        if (self.sea_ice_albedo_scheme == "maykut_untersteiner"
                and self.ice_skin_prognostic is False):
            errors.append(
                "sea_ice_albedo_scheme='maykut_untersteiner' reads the "
                "prognostic ice skin; it requires ice_skin_prognostic=True.")
        if self.sea_ice_albedo_scheme == "snow_ponds":
            if normalize_grid_type(self.grid.grid_type) != "mpas":
                errors.append(
                    "sea_ice_albedo_scheme='snow_ponds' runs only on the MPAS "
                    "mesh.")
            if not (resolve_sea_ice_flux_split(self)
                    and self.sea_ice_tile_law == "cice"):
                errors.append(
                    "sea_ice_albedo_scheme='snow_ponds' charges the ice its own "
                    "fluxes, latent heat = L_s x vapour: it needs "
                    "sea_ice_flux_split on "
                    f"({sea_ice_flux_split_eligibility(self)[1] or 'eligible here'}) "
                    "and sea_ice_tile_law='cice'.")
            for _f in ("ice_thickness_m", "albedo_ice",
                       "sea_ice_melt_ramp_width_K"):
                if getattr(self, _f) != ExperimentConfig._field_defaults[_f]:
                    errors.append(
                        f"{_f}={getattr(self, _f)!r} would be silently inert: "
                        "sea_ice_albedo_scheme='snow_ponds' has its own.")
        elif self.sea_ice_snow_init_file:
            errors.append(
                "sea_ice_snow_init_file is read only with "
                "sea_ice_albedo_scheme='snow_ponds'.")
        if not (math.isfinite(self.ice_skin_melt_cap_width_K)
                and self.ice_skin_melt_cap_width_K >= 0.0):
            errors.append(
                "ice_skin_melt_cap_width_K must be finite and >= 0 (0 = hard "
                f"cap); got {self.ice_skin_melt_cap_width_K!r}.")
        if (self.sea_ice_melt_ramp_width_K
                != ExperimentConfig._field_defaults[
                    "sea_ice_melt_ramp_width_K"]
                and self.ice_skin_prognostic is not None
                and resolve_sea_ice_albedo_scheme(self)
                != "maykut_untersteiner"):
            errors.append(
                f"sea_ice_melt_ramp_width_K="
                f"{self.sea_ice_melt_ramp_width_K!r} requires "
                "sea_ice_albedo_scheme='maykut_untersteiner' (the override "
                "would be silently inert).")
        _lo, _hi = _ICE_MELT_WIDTH_BOUNDS
        if not (math.isfinite(self.sea_ice_melt_ramp_width_K)
                and _lo <= self.sea_ice_melt_ramp_width_K <= _hi):
            errors.append(
                f"sea_ice_melt_ramp_width_K must be in [{_lo}, {_hi}] K "
                f"(its parameter spec); got "
                f"{self.sea_ice_melt_ramp_width_K!r}.")
        if not (math.isfinite(self.ice_thickness_m)
                and 0.1 <= self.ice_thickness_m <= 10.0):
            errors.append(
                f"ice_thickness_m (climatological ice slab [m]) must be "
                f"finite in [0.1, 10]; got {self.ice_thickness_m!r}."
            )
        # Ice-curve drain preconditions (fail-fast: every one is a silent no-op
        # or an unphysical deposition otherwise).  It is a Morrison-on-MPAS
        # post-step correction that gates+lands on the blended liquid/ice curve
        # and DEPOSITS to prognostic cloud ice q_i (seeding ice number N_i):
        #   (a) needs the boolean drain gate it modifies (else inert);
        #   (b) is only wired into the MPAS post-step hook (else inert on other
        #       lanes — the in-scheme liquid adjustment is untouched);
        #   (c) needs Morrison's prognostic q_i + N_i + nucleation mass (other
        #       schemes lack a cloud-ice reservoir, so the drain would deposit
        #       LIQUID at ice saturation — re-evaporating, energy-inconsistent).
        if self.hard_sat_ice_curve:
            if not self.hard_saturation_adjustment:
                errors.append(
                    "hard_sat_ice_curve=True requires "
                    "hard_saturation_adjustment=True (the mixed-phase curve "
                    "only modifies the active drain — it would be silently "
                    "inert)."
                )
            if not (normalize_grid_type(self.grid.grid_type) == "mpas"
                    or (self.dycore.column_lane
                        and self.dycore.discretization == "latlon_cgrid")):
                errors.append(
                    "hard_sat_ice_curve=True requires the column loop on MPAS "
                    "or the lat-lon column lane (the ice-curve drain is only "
                    "wired into its post-step hook; on grid_type="
                    f"{self.grid.grid_type!r} it would be silently inert)."
                )
            if self.microphysics != "morrison":
                errors.append(
                    "hard_sat_ice_curve=True requires microphysics='morrison' "
                    "(the drain deposits to prognostic cloud ice q_i and seeds "
                    "ice number N_i from Morrison's nucleation mass; "
                    f"microphysics={self.microphysics!r} has no such reservoir)."
                )
        # Homogeneous (Koop/Ren-MacKenzie) cirrus nucleation is implemented ONLY
        # in MorrisonConfig (no other scheme carries the field), and
        # microphysics="none" early-returns in _resolve_microphysics / skips the
        # MPAS applier entirely, so the flag would be silently inert there.
        # Reject at CONFIG time rather than deep in the applier (same contract as
        # hard_sat_ice_curve above and hard_saturation_adjustment below).
        if (self.homogeneous_ice_nucleation
                and self.microphysics != "morrison"):
            errors.append(
                "homogeneous_ice_nucleation=True requires "
                "microphysics='morrison' (only MorrisonConfig implements the "
                "Koop/Ren-MacKenzie cirrus nucleation); got microphysics="
                f"{self.microphysics!r}."
            )
        # --- hard-saturation-adjustment overrides (fail-fast, no silent no-op)
        # The float overrides only act when the boolean gate is on; bounds
        # mirror the warm-rain schemes' __param_spec__ ((1, 2) trigger,
        # (0.5, 50) K heating cap).
        for _hs_name, _hs_val, _hs_lo, _hs_hi in (
                ("hard_sat_adjust_threshold",
                 self.hard_sat_adjust_threshold, 1.0, 2.0),
                ("hard_sat_max_heating_K",
                 self.hard_sat_max_heating_K, 0.5, 50.0)):
            if _hs_val is None:
                continue
            if not self.hard_saturation_adjustment:
                errors.append(
                    f"{_hs_name}={_hs_val!r} requires "
                    "hard_saturation_adjustment=True (the override would be "
                    "silently inert). Add --hard-saturation-adjustment or "
                    "drop the override."
                )
            if not (math.isfinite(_hs_val) and _hs_lo <= _hs_val <= _hs_hi):
                errors.append(
                    f"{_hs_name} must be finite in [{_hs_lo}, {_hs_hi}] "
                    f"(scheme __param_spec__ bounds); got {_hs_val!r}."
                )
        # The activation gate (and thus any override) is silently inert unless
        # the selected microphysics is a warm-rain scheme carrying the field:
        # microphysics="none" early-returns (None, None) in _resolve_microphysics
        # / the MPAS post-step drain before the flag is ever read, so the gate
        # would do nothing.  Reject it at config time (codex F3) rather than let
        # it silently no-op.  Same scheme set as the fail-loud runtime raise in
        # microphysics/config.apply_microphysics_experiment_flags.
        # Single source of truth (never re-listed here): the schemes that carry
        # the guard live in microphysics/config.HARD_SAT_GUARD_SCHEMES, with the
        # verified exemption reasons in HARD_SAT_GUARD_EXEMPT.  A hardcoded copy
        # of the tuple silently drifted out of date when sundqvist/ml_emulator
        # gained the guard.
        from legoesm.atmosphere.physics.microphysics.config import (
            HARD_SAT_GUARD_EXEMPT, HARD_SAT_GUARD_SCHEMES,
        )
        if (self.hard_saturation_adjustment
                and self.microphysics not in HARD_SAT_GUARD_SCHEMES):
            _why = HARD_SAT_GUARD_EXEMPT.get(self.microphysics, "")
            errors.append(
                "hard_saturation_adjustment requires a microphysics scheme "
                f"carrying the guard {HARD_SAT_GUARD_SCHEMES}; got "
                f"microphysics={self.microphysics!r} (the guard would be "
                f"silently inert). {_why}".rstrip()
            )
        # gs_max is a physical conductance [mol/m2/s]: must be finite and
        # strictly positive (nan/<=0 would zero or NaN the whole land latent
        # flux).  Upper sanity bound 2.0 is well above the StomataConfig
        # __param_spec__ tunable range (0.099, 0.9).
        if not (0.0 < self.land_gs_max <= 2.0):
            errors.append(
                f"land_gs_max (max stomatal conductance [mol/m2/s]) must be "
                f"finite and in (0, 2]; got {self.land_gs_max!r}."
            )
        # Marine-Sc cloud-top entrainment efficiency: finite, in [0, 1] (matches
        # LouisConfig.__param_spec__; the not(lo<=x<=hi) form also rejects NaN/Inf).
        if not (0.0 <= self.louis_cloudtop_entrainment_efficiency <= 1.0):
            errors.append(
                f"louis_cloudtop_entrainment_efficiency (marine-Sc cloud-top "
                f"entrainment A) must be finite and in [0, 1]; got "
                f"{self.louis_cloudtop_entrainment_efficiency!r}."
            )
        # k_h_scale: negative is anti-diffusive (rejected); wired ONLY into
        # the MPAS thermal diffusion — refuse elsewhere rather than run inert.
        if d.k_h_scale is not None:
            if not isinstance(d.k_h_scale, (int, float)) or not (
                    0.0 <= float(d.k_h_scale) <= 100.0):
                errors.append(
                    f"dycore.k_h_scale must be None or finite in [0, 100]; "
                    f"got {d.k_h_scale!r}.")
            if d.discretization != "mpas":
                errors.append(
                    "dycore.k_h_scale is only wired into the MPAS thermal "
                    "diffusion path; on discretization="
                    f"{d.discretization!r} it would be silently inert. "
                    "Unset it or use the MPAS lane.")
        # Vertical advection scheme: membership first, then the same
        # silently-inert refusal as k_h_scale (MPAS + sigma only).
        _vert_adv_options = ("upwind", "van_leer", "sb", "ppm")
        _snu = d.spectral_sponge_nu_top_m2s
        if not (isinstance(_snu, (int, float)) and not isinstance(_snu, bool)
                and math.isfinite(_snu) and _snu >= 0.0):
            errors.append(
                f"dycore.spectral_sponge_nu_top_m2s must be a finite number >= 0 (got {_snu!r})")
        elif _snu > 0 and (d.discretization != "spectral" or d.model_type != "hydrostatic"):
            errors.append(
                "dycore.spectral_sponge_nu_top_m2s is wired into the hydrostatic spectral "
                "dycore only; it would be silently inert here.")
        elif _snu > 0 and not (d.column_lane and d.energy_fixer):
            errors.append(
                "dycore.spectral_sponge_nu_top_m2s needs dycore.column_lane and "
                "dycore.energy_fixer: only the column-lane ssp_rk54 step returns the "
                "sponge's energy loss (global energy fixer); legacy/leapfrog steps do not.")
        for _pk in ("latlon_ah_pressure_surfaces", "spectral_t_damping_pressure_surfaces",
                    "latlon_frictional_heating"):
            if not isinstance(getattr(d, _pk), bool):
                errors.append(f"dycore.{_pk} must be a bool (got {getattr(d, _pk)!r})")
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
            LATLON_VERT_SCHEMES)
        if d.latlon_vert_advection_scheme not in LATLON_VERT_SCHEMES:
            errors.append(
                f"dycore.latlon_vert_advection_scheme must be one of "
                f"{LATLON_VERT_SCHEMES}, got {d.latlon_vert_advection_scheme!r}")
        elif d.latlon_vert_advection_scheme != "auto":
            from legoesm.driver.component_factory import (
                driver_solver_name, resolve_vertical_form)
            _resolved_vf = resolve_vertical_form(self)
            if driver_solver_name(self) != "latlon_cgrid_primitive_equations":
                errors.append(
                    "dycore.latlon_vert_advection_scheme is wired into the "
                    "hydrostatic lat-lon C-grid dycore only; on solver "
                    f"{driver_solver_name(self)!r} it would be silently inert. "
                    "Leave it at 'auto'.")
            elif d.latlon_vert_advection_scheme == "sb" and (
                    g.vertical_coord == "sigma"
                    or _resolved_vf not in ("legacy", "sb81_theta")):
                errors.append(
                    "dycore.latlon_vert_advection_scheme='sb' acts only on a "
                    "hybrid vertical coordinate in vertical_form 'legacy' or "
                    f"'sb81_theta'; with vertical_coord={g.vertical_coord!r}, "
                    f"vertical_form={d.vertical_form!r} (runs {_resolved_vf!r}) "
                    "it would be inert.")
            elif isinstance(_resolved_vf, str) and _resolved_vf.startswith("as83"):
                errors.append(
                    "dycore.latlon_vert_advection_scheme selects the vertical "
                    "temperature transport of the 'legacy' / 'sb81_theta' forms; "
                    f"vertical_form={d.vertical_form!r} runs {_resolved_vf!r}, "
                    "which carries its own centred transport, so "
                    f"{d.latlon_vert_advection_scheme!r} would be inert.  Leave it "
                    "at 'auto' (or vertical_form='auto' keeps 'legacy' for an "
                    "explicit scheme).")
        if d.latlon_ah_pressure_surfaces is True:
            if (d.model_type != "hydrostatic"
                    or d.discretization not in ("finite_volume", "centered", "latlon_cgrid")
                    or normalize_grid_type(g.grid_type) != "latlon"):
                errors.append(
                    "dycore.latlon_ah_pressure_surfaces is wired into the hydrostatic "
                    "lat-lon C-grid dycore only; with discretization="
                    f"{d.discretization!r}, model_type={d.model_type!r}, grid="
                    f"{g.grid_type!r} it would be silently inert.")
            elif not (isinstance(d.a_h_scale, (int, float)) and d.a_h_scale > 0):
                errors.append(
                    "dycore.latlon_ah_pressure_surfaces corrects the A_h T diffusion; "
                    f"with dycore.a_h_scale={d.a_h_scale!r} there is none (inert).")
        if d.spectral_t_damping_pressure_surfaces is True:
            if (d.model_type != "hydrostatic" or d.discretization != "spectral"
                    or normalize_grid_type(g.grid_type) != "gaussian"):
                errors.append(
                    "dycore.spectral_t_damping_pressure_surfaces is wired into the "
                    "hydrostatic spectral dycore only; with discretization="
                    f"{d.discretization!r}, model_type={d.model_type!r}, grid="
                    f"{g.grid_type!r} it would be silently inert.")
            elif not (isinstance(d.hyperdiff_scale, (int, float)) and d.hyperdiff_scale > 0):
                errors.append(
                    "dycore.spectral_t_damping_pressure_surfaces corrects the T "
                    f"hyperdiffusion; with dycore.hyperdiff_scale={d.hyperdiff_scale!r} "
                    "there is none (inert).")
            elif g.nlev < 3:
                errors.append(
                    "dycore.spectral_t_damping_pressure_surfaces needs grid.nlev >= 3 "
                    f"(got {g.nlev!r}).")
        _spl, _spf = d.mpas_sponge_del2_top_layers, d.mpas_sponge_del2_top_factor
        if isinstance(_spl, bool) or not isinstance(_spl, int) or _spl < 0 or _spl >= g.nlev:
            errors.append(
                f"dycore.mpas_sponge_del2_top_layers must be an int in [0, grid.nlev) (got {_spl!r})")
        if not (isinstance(_spf, (int, float)) and not isinstance(_spf, bool)
                and math.isfinite(_spf) and _spf >= 1.0):
            errors.append(
                f"dycore.mpas_sponge_del2_top_factor must be a finite number >= 1.0 (got {_spf!r})")
        if (isinstance(_spl, int) and _spl > 0
                and (d.discretization != "mpas" or d.model_type != "hydrostatic")):
            errors.append(
                "dycore.mpas_sponge_del2_top_layers is wired into the hydrostatic MPAS dycore "
                f"only; on discretization={d.discretization!r}/model_type={d.model_type!r} "
                "it would be silently inert")
        _spb = d.mpas_sponge_del2_base_scale
        if not (isinstance(_spb, (int, float)) and not isinstance(_spb, bool)
                and math.isfinite(_spb) and _spb >= 0.0):
            errors.append(
                f"dycore.mpas_sponge_del2_base_scale must be a finite number >= 0 (got {_spb!r})")
            _spb = 0.0
        if _spb > 0 and not d.energy_fixer:
            errors.append(
                "dycore.mpas_sponge_del2_base_scale > 0 requires energy_fixer=True "
                "to return damping energy as heat")
        if _spb > 0 and not (isinstance(_spl, int) and _spl > 0):
            errors.append(
                f"dycore.mpas_sponge_del2_base_scale={_spb!r} is silently inert without "
                "mpas_sponge_del2_top_layers > 0")
        if (isinstance(_spl, int) and _spl > 0 and not _spb > 0
                and isinstance(d.a_h_scale, (int, float)) and d.a_h_scale <= 0):
            errors.append(
                "dycore.mpas_sponge_del2_top_layers > 0 is silently inert when "
                f"a_h_scale={d.a_h_scale!r} turns the del2 viscosity off; use a_h_scale > 0, "
                "give the sponge its own base (mpas_sponge_del2_base_scale > 0), "
                "or set mpas_sponge_del2_top_layers=0")
        _dd4s = getattr(d, "mpas_div_damp4_scale", 0.0)
        # Consumers: the hydrostatic MPAS dycore and the lat-lon C-grid PE
        # (which builds its own per-row CAM coefficient from the scale).  The
        # lat-lon lane is keyed on the factory's own dispatch matrix, so every
        # (model_type, discretization) alias that reaches that solver counts.
        from legoesm.driver.component_factory import supported_matrix
        _latlon_pe = any(
            r["solver"] == "latlon_cgrid_primitive_equations"
            and (r["model_type"], r["discretization"], r["grid_type"])
            == (d.model_type, d.discretization, normalize_grid_type(g.grid_type))
            for r in supported_matrix())
        if (isinstance(_dd4s, (int, float)) and not isinstance(_dd4s, bool)
                and _dd4s > 0 and not _latlon_pe
                and (d.discretization != "mpas" or d.model_type != "hydrostatic")):
            errors.append(
                "dycore.mpas_div_damp4_scale is wired into the hydrostatic MPAS dycore "
                "and the lat-lon C-grid PE only; on "
                f"discretization={d.discretization!r}/model_type={d.model_type!r}/"
                f"grid_type={g.grid_type!r} it would be silently inert")
        # Only the hydrostatic MPAS dycore has the surface-pressure
        # hyperdiffusion this scales; 1.0 is the no-change default.
        _pshs = getattr(d, "mpas_ps_hyperdiff_scale", 1.0)
        if (isinstance(_pshs, (int, float)) and not isinstance(_pshs, bool)
                and _pshs != 1.0
                and (d.discretization != "mpas" or d.model_type != "hydrostatic")):
            errors.append(
                "dycore.mpas_ps_hyperdiff_scale is wired into the hydrostatic MPAS "
                "dycore only; on "
                f"discretization={d.discretization!r}/model_type={d.model_type!r} "
                "it would be silently inert")
        # Names must be known per-mass water/number tracers (typo guard; the
        # dycore skips a valid name its state does not carry).  No inertness
        # error: the default is non-empty and, like mpas_nu_vert4_T, simply
        # unused off the MPAS lane or with the filter off.
        _v4f = getattr(d, "mpas_vert4_flux_form_tracers", ())
        from legoesm.core.conservation import BORROW_ELIGIBLE_TRACERS
        if isinstance(_v4f, str):   # builders tuple() it into characters
            errors.append(
                "dycore.mpas_vert4_flux_form_tracers must be a list of tracer "
                f"names, got the string {_v4f!r}")
        elif _bad := [n for n in (_v4f or ()) if n not in BORROW_ELIGIBLE_TRACERS]:
            errors.append(
                f"dycore.mpas_vert4_flux_form_tracers: unknown tracer names {_bad} "
                "(expected per-mass water/number tracers such as q_v)")
        _v4l = getattr(d, "mpas_vert4_log_form_tracers", ())
        if isinstance(_v4l, str):
            errors.append(
                "dycore.mpas_vert4_log_form_tracers must be a list of tracer "
                f"names, got the string {_v4l!r}")
        elif _bad := [n for n in (_v4l or ()) if n not in BORROW_ELIGIBLE_TRACERS]:
            errors.append(
                f"dycore.mpas_vert4_log_form_tracers: unknown tracer names {_bad} "
                "(expected per-mass water/number tracers such as q_v)")
        elif not isinstance(_v4f, str) and (
                _both := sorted(set(_v4f or ()) & set(_v4l or ()))):
            errors.append(
                f"dycore: tracers {_both} are in both mpas_vert4_flux_form_tracers "
                "and mpas_vert4_log_form_tracers; each tracer takes one filter form. "
                f"The log-form list defaults to {DycoreConfig._field_defaults['mpas_vert4_log_form_tracers']}: "
                f"to give {_both} the flux form, also set the log-form list without "
                "them (CLI: --mpas-vert4-log-form-tracers with no names; YAML: "
                "mpas_vert4_log_form_tracers: [])")
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import VERTICAL_FORMS
        if d.vertical_form not in VERTICAL_FORMS + ("auto",):
            errors.append(f"dycore.vertical_form must be 'auto' or one of "
                          f"{VERTICAL_FORMS}, got {d.vertical_form!r}")
        elif d.vertical_form not in ("legacy", "auto"):
            from legoesm.driver.component_factory import driver_solver_name
            _solver = driver_solver_name(self)
            if _solver not in ("latlon_cgrid_primitive_equations",
                               "mpas_primitive_equations"):
                errors.append(
                    f"dycore.vertical_form={d.vertical_form!r} is only wired into "
                    "the lat-lon C-grid and MPAS hydrostatic dycores; on solver "
                    f"{_solver!r} it would be silently inert.  Leave it at 'legacy'.")
            if d.vertical_form.startswith("as83"):
                # lat-lon runs as83 on sigma through the A = 0 hybrid view
                if (g.vertical_coord == "sigma"
                        and _solver != "latlon_cgrid_primitive_equations"):
                    errors.append(
                        f"dycore.vertical_form={d.vertical_form!r} needs a hybrid "
                        "vertical coordinate on MPAS (the sigma lid moves); use "
                        "'sb81_theta' or 'legacy' on vertical_coord='sigma'.")
            # serial-parity tests on these two lanes exist for the
            # Arakawa-Suarez forms only (MPI np=2 step, (2,2) tiled tendency)
            if (_solver == "latlon_cgrid_primitive_equations"
                    and not d.vertical_form.startswith("as83")
                    and (self.distributed or self.enable_tiled_dycore)):
                errors.append(
                    f"dycore.vertical_form={d.vertical_form!r} is untested on the "
                    "lat-lon MPI and 2-D tiled lanes; they take 'legacy' or "
                    "'as83'.")
        from legoesm.driver.component_factory import driver_solver_name
        if d.tracer_vertical_scheme not in (None, "sb", "van_leer", "ppm"):
            errors.append("dycore.tracer_vertical_scheme must be None, 'sb', 'van_leer' or 'ppm'")
        else:
            if d.tracer_vertical_scheme == "ppm" and g.vertical_coord == "sigma":
                errors.append("dycore.tracer_vertical_scheme='ppm' needs a hybrid vertical_coord")
            try:
                resolve_tracer_vertical_scheme(
                    d.tracer_vertical_scheme, driver_solver_name(self),
                    mpas_vert_advection_scheme=d.mpas_vert_advection_scheme)
            except ValueError as exc:
                errors.append(str(exc))
        for name in ("tracer_van_leer_width", "tracer_van_leer_flux_width"):
            width = getattr(d, name)
            if not math.isfinite(width) or width < 0.0:
                errors.append(f"dycore.{name} must be finite and nonnegative")
        if d.mpas_vert_advection_scheme not in _vert_adv_options:
            errors.append(
                f"dycore.mpas_vert_advection_scheme must be one of "
                f"{_vert_adv_options}, got {d.mpas_vert_advection_scheme!r}")
        elif (d.mpas_vert_advection_scheme == "upwind"
              and d.discretization == "mpas"
              and d.vertical_form.startswith("as83")):
            # The Arakawa-Suarez forms own the whole vertical transport (AS83
            # theta flux for T, centred SB winds; tracers follow
            # tracer_vertical_scheme):
            # the selector is inert there, and 'upwind' would claim a
            # first-order transport the run does not have (codex 2026-11-28).
            errors.append(
                "dycore.mpas_vert_advection_scheme='upwind' is inert under "
                f"dycore.vertical_form={d.vertical_form!r} (the Arakawa-Suarez "
                "form's own conservative theta flux and centred winds run "
                "regardless). Leave it at 'sb' (default) "
                "or use vertical_form 'legacy'/'sb81_theta'.")
        elif d.mpas_vert_advection_scheme not in ("upwind", "sb"):
            # "upwind" and "sb" (the default since 2026-11-28) run on both
            # MPAS coordinates and are accepted, ignored, off the MPAS lane.
            if d.discretization != "mpas":
                errors.append(
                    "dycore.mpas_vert_advection_scheme is only wired into the "
                    "MPAS dycore; on discretization="
                    f"{d.discretization!r} it would be silently inert. "
                    "Leave it at 'sb' (default) or use the MPAS lane.")
            # 'van_leer' is sigma-only; 'ppm' (CAM-FV parabolas in the
            # conservative SB flux form) is HYBRID-only.  Each lane refuses
            # the other's scheme rather than run it silently inert.
            if (d.mpas_vert_advection_scheme == "ppm"
                    and g.vertical_coord == "sigma"):
                errors.append(
                    "dycore.mpas_vert_advection_scheme='ppm' is wired into "
                    "the HYBRID vertical transport only; on "
                    "vertical_coord='sigma' it would be silently inert. "
                    "Use a hybrid vertical_coord, or 'sb'/'upwind'/'van_leer'.")
            if (d.mpas_vert_advection_scheme == "van_leer"
                    and g.vertical_coord != "sigma"):
                errors.append(
                    "dycore.mpas_vert_advection_scheme='van_leer' is "
                    "implemented for the sigma vertical coordinate only; on "
                    f"vertical_coord={g.vertical_coord!r} it would be silently "
                    "inert. Use 'sb' (default) or vertical_coord='sigma'.")
            # The van-Leer / PPM stencils are 4 cells wide.  Reject here
            # rather than deep inside the traced kernel (codex round 3).
            if g.nlev < 4:
                errors.append(
                    f"dycore.mpas_vert_advection_scheme="
                    f"{d.mpas_vert_advection_scheme!r} needs at least 4 "
                    f"vertical levels for its 4-cell stencil; grid.nlev="
                    f"{g.nlev}.")
        _nu4t = d.mpas_nu_vert4_tracer
        if _nu4t is not None and (
                isinstance(_nu4t, bool) or not isinstance(_nu4t, (int, float))
                or not (math.isfinite(_nu4t) and _nu4t >= 0.0)):
            errors.append(
                "dycore.mpas_nu_vert4_tracer must be None or a finite number "
                f">= 0 [1/s]; got {_nu4t!r}.")
        from legoesm.driver.component_factory import resolve_vertical_form
        _run_vf = resolve_vertical_form(self)
        if d.mpas_vert_advection_scheme == "ppm" and _run_vf == "sb81_theta":
            errors.append(
                "dycore.mpas_vert_advection_scheme='ppm' is wired into the MPAS "
                "as83, as83_logmean and legacy vertical forms; with "
                f"dycore.vertical_form={d.vertical_form!r} the shared PE core "
                "refuses it.")
        if (d.mpas_vert_advection_scheme == "ppm" and not d.energy_fixer
                and _run_vf.startswith("as83")):
            errors.append("dycore.mpas_vert_advection_scheme='ppm' requires energy_fixer=True "
                          "under the as83 vertical forms (its face theta is not the one of "
                          "the hydrostatic relation).")
        _ppms = d.mpas_vert_ppm_limiter_sharpness
        if (isinstance(_ppms, bool) or not isinstance(_ppms, (int, float))
                or not (_ppms > 0)):
            errors.append(
                "dycore.mpas_vert_ppm_limiter_sharpness must be a number > 0 "
                f"(inf = CAM-FV's hard limiter); got {_ppms!r}.")
        if d.mpas_tracer_horizontal_scheme not in ("advective", "flux_fct", "flux_fct3"):
            errors.append("dycore.mpas_tracer_horizontal_scheme must be 'advective', "
                          f"'flux_fct' or 'flux_fct3'; got {d.mpas_tracer_horizontal_scheme!r}.")
        _c3 = d.mpas_tracer_coef_3rd_order
        if isinstance(_c3, bool) or not isinstance(_c3, (int, float)) or not 0.0 <= _c3 <= 1.0:
            errors.append(f"dycore.mpas_tracer_coef_3rd_order must be in [0, 1]; got {_c3!r}.")
        elif (_c3 != DycoreConfig._field_defaults["mpas_tracer_coef_3rd_order"]
              and d.mpas_tracer_horizontal_scheme != "flux_fct3"
              and d.mpas_theta_horizontal_scheme != "mpas3"):
            errors.append("dycore.mpas_tracer_coef_3rd_order is read by "
                          "mpas_tracer_horizontal_scheme='flux_fct3' and "
                          "mpas_theta_horizontal_scheme='mpas3' only; here it would be "
                          "silently inert.")
        if d.mpas_theta_horizontal_scheme not in ("form", "mpas3"):
            errors.append("dycore.mpas_theta_horizontal_scheme must be 'form' or 'mpas3'; "
                          f"got {d.mpas_theta_horizontal_scheme!r}.")
        elif d.mpas_theta_horizontal_scheme == "mpas3" and not d.energy_fixer:
            errors.append("dycore.mpas_theta_horizontal_scheme='mpas3' requires "
                          "energy_fixer=True (its edge theta is not the pressure force's)")
        elif d.mpas_theta_horizontal_scheme == "mpas3" and not _run_vf.startswith("as83"):
            errors.append("dycore.mpas_theta_horizontal_scheme='mpas3' is wired into the "
                          f"as83 vertical forms; got {_run_vf!r}.")
        if d.mpas_wind_vertical_scheme not in ("form", "ppm"):
            errors.append("dycore.mpas_wind_vertical_scheme must be 'form' or 'ppm'; "
                          f"got {d.mpas_wind_vertical_scheme!r}.")
        elif d.mpas_wind_vertical_scheme == "ppm" and g.vertical_coord == "sigma":
            errors.append("dycore.mpas_wind_vertical_scheme='ppm' needs a hybrid vertical_coord")
        elif d.mpas_wind_vertical_scheme == "ppm" and not d.energy_fixer:
            errors.append("dycore.mpas_wind_vertical_scheme='ppm' requires energy_fixer=True "
                          "(it returns the kinetic energy the parabolas remove as heat)")
        _fw = d.mpas_fct_smoothing_width
        if (isinstance(_fw, (int, float)) and not isinstance(_fw, bool)
                and math.isfinite(_fw) and _fw > 5.0 ** 0.5 - 1.0):
            errors.append("dycore.mpas_fct_smoothing_width must be <= sqrt(5)-1 "
                          f"(limiter factors stay >= 0); got {_fw!r}.")
        for _ek in ("mpas_fct_smoothing_width", "mpas_fct_upwind_width_ms",
                    "mpas_damping_exp_del2", "mpas_damping_exp_del4",
                    "mpas_ps_del4_t_ref_K"):
            _ev = getattr(d, _ek)
            if (isinstance(_ev, bool) or not isinstance(_ev, (int, float))
                    or not (math.isfinite(_ev) and _ev >= 0.0)):
                errors.append(f"dycore.{_ek} must be a finite number >= 0; got {_ev!r}.")
        _terrain = [k for k, on in (
            (f"mpas_tracer_horizontal_scheme={d.mpas_tracer_horizontal_scheme!r}",
             d.mpas_tracer_horizontal_scheme in ("flux_fct", "flux_fct3")),
            ("mpas_kh_pressure_surfaces", bool(d.mpas_kh_pressure_surfaces)),
            ("mpas_edge_scaled_damping", bool(d.mpas_edge_scaled_damping)),
            ("mpas_wind_vertical_scheme='ppm'", d.mpas_wind_vertical_scheme == "ppm"),
            ("mpas_theta_horizontal_scheme='mpas3'", d.mpas_theta_horizontal_scheme == "mpas3"),
            ("mpas_ps_del4_t_ref_K != default",
             d.mpas_ps_del4_t_ref_K != DycoreConfig._field_defaults["mpas_ps_del4_t_ref_K"]))
            if on]
        _tr = d.mpas_ps_del4_t_ref_K
        if isinstance(_tr, (int, float)) and not isinstance(_tr, bool) and 0.0 < _tr < 100.0:
            errors.append("dycore.mpas_ps_del4_t_ref_K must be 0 (raw p_s) or >= 100 K; "
                          f"got {_tr!r}.")
        if _terrain and (d.discretization != "mpas" or d.model_type != "hydrostatic"
                         or _run_vf == "legacy"):
            errors.append(
                f"dycore.{', '.join(_terrain)} is wired into the hydrostatic MPAS "
                "dycore's shared PE core only; with discretization="
                f"{d.discretization!r}, model_type={d.model_type!r}, vertical_form="
                f"{d.vertical_form!r} it would be refused or silently inert.")
        # Free-atmosphere diffusivity-floor override: None, or finite in
        # (0, 10] m^2/s (the not(lo<x<=hi) form also rejects NaN/Inf).
        if self.hb_kvf_min is not None and (
                not isinstance(self.hb_kvf_min, (int, float))
                or not (0.0 < float(self.hb_kvf_min) <= 10.0)):
            errors.append(
                f"hb_kvf_min (free-atmosphere diffusivity floor [m^2/s]) must "
                f"be None or finite in (0, 10]; got {self.hb_kvf_min!r}."
            )
        # ...and it is only consumed by a turbulence scheme whose nested
        # config carries a ``kvf_min`` field (holtslag_boville).  On any other
        # scheme _resolve_turbulence_config finds no field and the _replace
        # never happens, so the run would proceed with the knob silently
        # inert (codex review P2; same class as the k_h_scale lane guard).
        elif self.hb_kvf_min is not None and self.turbulence != "holtslag_boville":
            errors.append(
                f"hb_kvf_min is consumed only by the holtslag_boville "
                f"free-atmosphere diffusivity floor; with "
                f"turbulence={self.turbulence!r} the override reaches no "
                f"scheme field and would be silently inert."
            )
        # Slab-land interface flux law: membership + the unified law needs an
        # atmosphere-side surface-layer law to unify WITH.  turbulence="none"
        # has no turbulence-scheme surface layer, so "unified" would silently
        # degrade to the legacy slab bulk — reject loudly instead.  The
        # multilayer (Richards) land tile replaces the slab SEB entirely, so
        # the flag would be a silent no-op there — reject that too.
        _valid_land_iface = ("legacy_dual", "unified")
        if self.land_interface_flux not in _valid_land_iface:
            errors.append(
                f"land_interface_flux must be one of {_valid_land_iface}, "
                f"got {self.land_interface_flux!r}"
            )
        elif self.land_interface_flux == "unified":
            if self.turbulence == "none":
                errors.append(
                    "land_interface_flux='unified' requires an active "
                    "turbulence scheme (its surface layer IS the unified flux "
                    "law); with turbulence='none' the slab would silently "
                    "fall back to its own bulk law. Use the default "
                    "'legacy_dual' or enable a turbulence scheme."
                )
            if self.use_multilayer_land:
                errors.append(
                    "land_interface_flux='unified' applies to the SLAB land "
                    "SEB only; use_multilayer_land replaces the slab, so the "
                    "flag would be a silent no-op. Drop one of the two."
                )
            if not ((self.land_mask_path or self.geography)
                    or (self.slab_land_active
                        and self.topography not in ("flat", "gaussian"))):
                errors.append(
                    "land_interface_flux='unified' needs an ACTIVE slab land "
                    "tile with actual land: pass land_mask_path, or "
                    "slab_land_active=True with a real topography "
                    f"(got topography={self.topography!r}, "
                    f"slab_land_active={self.slab_land_active!r}, no land mask). "
                    "Idealized topography derives f_land == 0 everywhere; "
                    "without an active land tile the slab SEB never steps "
                    "and the flag is a silent no-op."
                )
            # Mirror the model_driver.run() lane dispatch exactly: the MPAS
            # (grid_type-keyed) and spectral lanes run _run_column /
            # _run_spectral with combined.make_physics — the driver
            # PhysicsPipeline slab never steps there, so 'unified' would be
            # silently inert (codex R2: land_mask_path satisfied the tile
            # gate on MPAS without tripping the slab-flag rejection).
            if _is_mpas or runs_spectral_lane(d.discretization):
                errors.append(
                    "land_interface_flux='unified' is consumed only by the "
                    "driver PhysicsPipeline slab (the compiled/per-step "
                    "lanes); the MPAS and spectral lanes build their physics "
                    "via combined.make_physics and never step the slab SEB — "
                    "the flag would be silently inert on "
                    f"discretization={d.discretization!r} / "
                    f"grid_type={g.grid_type!r}."
                )
            if self.physics_parameterization != "none":
                errors.append(
                    "land_interface_flux='unified' is not supported with "
                    "physics_parameterization='ml': the ML physics computes "
                    "its own surface fluxes (bypassing the turbulence "
                    "scheme's surface layer), so the slab would unify with a "
                    "law the atmosphere does not apply."
                )
            # The lat-lon operator-split SPMD lane builds a FRESH per-band
            # pipeline (model_driver.build_physics_pipeline on band_grid) and
            # never copies the post-construction land attributes that only
            # ever land on self.physics (f_land, slab_land_active).  The band
            # pipeline therefore sees land INACTIVE and skips the slab SEB
            # entirely, so the flag would be silently inert (codex review P1).
            # NB this is a property of the SPMD lane, not of this flag — slab
            # land does not step there at all; guarding the flag is in scope,
            # fixing that lane is not.
            if self.enable_latlon_spmd:
                errors.append(
                    "land_interface_flux='unified' is consumed by the slab "
                    "SEB, which the lat-lon operator-split SPMD lane never "
                    "steps: enable_latlon_spmd=True builds a fresh per-band "
                    "physics pipeline that never receives f_land / "
                    "slab_land_active, so the flag would be silently inert."
                )
        # Slab-land heat capacity [J/m^2/K]: must be positive-finite (the
        # semi-implicit denominator is C_land - dt*dflux_dT; C_land <= 0 flips
        # its sign and the update diverges).  Bounds span thin-skin (~1e4,
        # a few mm of soil) to full-column (~1e8, tens of m of water).
        if not (1.0e4 <= self.C_land <= 1.0e8):
            errors.append(
                f"C_land (slab-land heat capacity [J/m^2/K]) must be finite "
                f"in [1e4, 1e8]; got {self.C_land!r}."
            )
        # Soil-moisture init fraction of saturation: finite, in (0, 1].
        _soil_init_modes = ("aridity", "saturation_fraction")
        if self.land_soil_init not in _soil_init_modes:
            errors.append(
                f"land_soil_init must be one of {_soil_init_modes}, got "
                f"{self.land_soil_init!r}.")
        if not (isinstance(self.land_canopy_max_iters, int)
                and not isinstance(self.land_canopy_max_iters, bool)
                and self.land_canopy_max_iters >= 1):
            raise ValueError(
                "land_canopy_max_iters (two-leaf canopy solver iteration cap) "
                f"must be an int >= 1; got {self.land_canopy_max_iters!r}.")
        if not (0.0 < self.land_soil_moisture_init_frac <= 1.0):
            errors.append(
                f"land_soil_moisture_init_frac (theta_init/theta_sat) must be "
                f"finite and in (0, 1]; got {self.land_soil_moisture_init_frac!r}."
            )
        # Land surface-scheme membership (mirror the model_driver dispatch so a
        # typo fails here, not at run time).
        _valid_land_surface = ("simple_seb", "two_leaf", "clm_ml")
        if self.land_surface_scheme not in _valid_land_surface:
            errors.append(
                f"land_surface_scheme must be one of {_valid_land_surface}, "
                f"got {self.land_surface_scheme!r}"
            )
        # Stomatal soil-water limitation needs the bucket to supply beta_soil.
        if (self.land_stomatal_beta and not self.land_soil_bucket
                and not self.use_multilayer_land):
            errors.append(
                "land_stomatal_beta=True requires land_soil_bucket=True "
                "(the bucket supplies the soil availability beta_soil that the "
                "Jarvis stomatal model down-regulates) — UNLESS use_multilayer_land "
                "is set, in which case the Richards multilayer soil supplies the "
                "root-zone moisture availability instead (the stomata are threaded "
                "into MultiLayerLandConfig.stomata, PR #715)."
            )
        # Morrison ice-process scalar bounds (mirror MorrisonConfig's
        # __param_spec__ so an out-of-range or non-finite knob fails at
        # config time, not deep in a run — codex 2026-07-26 morrison-wiring
        # review: validate_strict accepted NaN and out-of-spec values).
        _morrison_touched = []
        for _f, _lo, _hi in (
            ("morrison_bergeron_rate", 1.0e-4, 1.0e-2),
            ("morrison_rime_coeff", 0.0, 2.0),
            ("morrison_dep_coeff", 1.0e-4, 1.0e-2),
            ("morrison_agg_coeff", 1.0e-4, 1.0e-2),
            ("morrison_k_au", 50.0, 5000.0),
            ("morrison_fall_a_i", 230.0, 6300.0),
            ("morrison_ice_snow_d_auto", 8.0e-5, 8.0e-4),
            ("morrison_hom_ice_nuc_N", 1.0e4, 1.0e7),
            ("morrison_ice_nuc_radius", 5.0e-7, 3.0e-5),
            ("morrison_autocon_fact", 0.1, 20.0),
            ("morrison_accre_enhan_fact", 0.1, 10.0),
            ("morrison_mg2_berg_eff_factor", 0.0, 1.5),
        ):
            _v = getattr(self, _f)
            if _v is None and _f == "morrison_ice_snow_d_auto":
                continue    # unset = the flavor's DCS
            if not math.isfinite(_v) or not (_lo <= _v <= _hi):
                raise ValueError(
                    f"{_f}={_v} outside MorrisonConfig spec bounds "
                    f"[{_lo}, {_hi}] (or non-finite)")
            # SAME tolerance as the resolver threading (rel_tol=1e-6):
            # a float32-noise value must be "default" in BOTH places, never
            # rejected here while the resolver would apply nothing (codex
            # 2026-07-26 round 3, item 4).
            _d = ExperimentConfig._field_defaults[_f]
            if _d is None or not math.isclose(_v, _d, rel_tol=1e-6,
                                              abs_tol=0.0):
                _morrison_touched.append(_f)
        # A touched morrison_* scalar on any OTHER scheme must be refused at
        # CONFIG time: microphysics='none' early-returns before either lane's
        # overlay, so the resolver-level hard gate never sees it and the knob
        # would be silently inert (codex 2026-07-26 round 2, item 3 — the
        # exact silent-drop class this wiring exists to close).
        if _morrison_touched and self.microphysics != "morrison":
            raise ValueError(
                f"morrison_* overrides {_morrison_touched} require "
                f"microphysics='morrison' (got {self.microphysics!r}); on "
                "any other scheme they would be silently inert or retune a "
                "foreign scheme. Drop them or switch schemes.")
        # morrison_hom_ice_nuc_N is read ONLY inside the homogeneous-
        # nucleation branch: overriding it with the flag off would be the
        # exact silently-inert class the scheme gate above closes.
        if ("morrison_hom_ice_nuc_N" in _morrison_touched
                and not self.homogeneous_ice_nucleation):
            raise ValueError(
                "morrison_hom_ice_nuc_N override requires "
                "homogeneous_ice_nucleation=True — the leaf is consumed only "
                "by the hom-nucleation branch and would be silently inert.")
        # ponytail: checks the in-cloud warm-rain switch only; the MG2 snow
        # path also needs a prognostic snow number, known only from the state.
        if ("morrison_mg2_berg_eff_factor" in _morrison_touched
                and not self.morrison_warm_rain_incloud):
            raise ValueError(
                "morrison_mg2_berg_eff_factor override requires "
                "morrison_warm_rain_incloud=True (MG2 path); elsewhere it "
                "would be silently inert.")
        _wrs = ("kk2000", "kk2000_cam6", "seifert_beheng",
                "seifert_beheng_sb2001")
        if self.morrison_warm_rain_scheme not in (None, *_wrs):
            raise ValueError(
                f"morrison_warm_rain_scheme={self.morrison_warm_rain_scheme!r} "
                f"unknown; choose one of {_wrs} or leave it unset (None).")
        if (self.morrison_warm_rain_scheme is not None
                and self.microphysics != "morrison"):
            raise ValueError(
                f"morrison_warm_rain_scheme={self.morrison_warm_rain_scheme!r} "
                f"requires microphysics='morrison' (got {self.microphysics!r}).")
        # The two warm-rain factors are read ONLY by the kk2000 branch.
        _kk_only = [f for f in ("morrison_autocon_fact",
                                "morrison_accre_enhan_fact")
                    if f in _morrison_touched]
        from legoesm.atmosphere.physics.microphysics.config import (
            MorrisonConfig, resolve_warm_rain_scheme as _resolve_wrs)
        if _kk_only and _resolve_wrs(MorrisonConfig(
                morrison_flavor=self.morrison_flavor,
                warm_rain_scheme=self.morrison_warm_rain_scheme)) not in (
                "kk2000", "kk2000_cam6"):
            raise ValueError(
                f"{_kk_only} require morrison_warm_rain_scheme='kk2000' or "
                "'kk2000_cam6' "
                f"(got {self.morrison_warm_rain_scheme!r}); they would be "
                "silently inert.")
        from legoesm.atmosphere.physics.microphysics.config import RELVAR_SCHEMES
        if self.morrison_relvar_scheme not in RELVAR_SCHEMES:
            raise ValueError(
                f"morrison_relvar_scheme={self.morrison_relvar_scheme!r} unknown; "
                f"choose one of {RELVAR_SCHEMES}.")
        if self.morrison_flavor not in ("mg", "sam"):
            raise ValueError(
                f"morrison_flavor={self.morrison_flavor!r} unknown; choose "
                "'mg' (E3SM MG, default) or 'sam' (gSAM M2005).")
        _nmm_max = self.morrison_sed_cfl_substeps_max
        if (not isinstance(_nmm_max, int) or isinstance(_nmm_max, bool)
                or not 1 <= _nmm_max <= _sed_substeps_cap_limit()):
            errors.append(
                "morrison_sed_cfl_substeps_max must be an int in "
                f"[1, {_sed_substeps_cap_limit()}] (the sub-step loop costs "
                f"linearly in it), got {_nmm_max!r}")
        if (_nmm_max != ExperimentConfig._field_defaults[
                "morrison_sed_cfl_substeps_max"] and self.microphysics != "morrison"):
            errors.append(
                f"morrison_sed_cfl_substeps_max={_nmm_max} requires "
                f"microphysics='morrison' (got {self.microphysics!r})")
        _rhw = self.land_canopy_rh_cap_smoothing_width
        _zw = self.land_canopy_zeta_cap_smoothing_width
        _mi = self.land_canopy_most_n_iters
        _sg = self.land_canopy_solve_group
        _igf = self.land_canopy_implicit_ground_flux
        _fbl = self.land_canopy_fallback_from_last_iterate
        _schedule = {k: v for k, v in (
            ("compact_initial_passes", self.land_canopy_compact_initial_passes),
            ("compact_batch_size", self.land_canopy_compact_batch_size),
            ("retry_steps", self.land_canopy_retry_steps)) if v is not None}
        if (_rhw is not None or _zw is not None or _mi is not None
                or _sg is not None or _igf is not None or _fbl is not None or _schedule):
            if self.land_surface_scheme != "two_leaf" or not self.use_multilayer_land:
                errors.append(
                    "land_canopy_* (smoothing widths / most_n_iters / solve_group / "
                    "implicit_ground_flux / fallback_from_last_iterate / compact_* / retry_steps) set but "
                    f"land_surface_scheme={self.land_surface_scheme!r}, use_multilayer_land="
                    f"{self.use_multilayer_land!r}: only the two-leaf canopy of the "
                    "multilayer land reads them, so the value would be inert")
            else:
                from legoesm.land.canopy.config import CanopyConfig
                _cc = CanopyConfig()
                try:
                    _cc._replace(**({} if _rhw is None else
                                    {"rh_cap_smoothing_width": float(_rhw)}),
                                 **({} if _zw is None else
                                    {"zeta_cap_smoothing_width": float(_zw)}),
                                 **({} if _mi is None else {"most_n_iters": _mi}),
                                 **({} if _sg is None else {"solve_group": _sg}),
                                 **({} if _igf is None
                                    else {"implicit_ground_flux": _igf}),
                                 **({} if _fbl is None
                                    else {"fallback_from_last_iterate": _fbl}),
                                 **_schedule).validate()
                except ValueError as exc:
                    errors.append(f"land_canopy_*: {exc}")
        for _nm in ("morrison_sed_cfl_substeps", "morrison_sed_cfl_substeps_strict",
                    "morrison_do_graupel", "morrison_warm_rain_incloud",
                    "morrison_prognostic_droplet_number",
                    "morrison_mg2_snow_accretes_ice",
                    "morrison_mg2_snow_accretes_rain", "morrison_mg2_cam_inputs"):
            _v = getattr(self, _nm)
            if not isinstance(_v, bool):
                errors.append(f"{_nm} must be a bool, got {_v!r}")
            elif (_v is not ExperimentConfig._field_defaults[_nm]
                    and self.microphysics != "morrison"):
                errors.append(
                    f"{_nm}={_v} requires microphysics='morrison' "
                    f"(got {self.microphysics!r}); it would be silently inert")
        _cam6_rh_set = [f for f in ("cloud_cam6_rhmini", "cloud_cam6_rhmaxi",
                                    "cloud_cam6_rhminis", "cloud_cam6_rhmaxis")
                         if getattr(self, f) is not None]
        if _cam6_rh_set and self.cloud_scheme != "cam6_clubb":
            errors.append(
                f"{', '.join(_cam6_rh_set)} set but cloud_scheme="
                f"{self.cloud_scheme!r}: the CAM6 aist ramp is read only by "
                "cloud_scheme='cam6_clubb' (otherwise silently inert).")
        if not self.topo_zero_over_sea and (
                self.topography in ("flat", "gaussian") or self.geography
                or self.topo_smoothing != 0):
            errors.append(
                "topo_zero_over_sea=False keeps a topography file's heights over cells "
                "without land; it needs that file, no geography file and topo_smoothing=0 "
                f"(got topography={self.topography!r}, geography={self.geography!r}, "
                f"topo_smoothing={self.topo_smoothing!r})")
        if self.surface_coupler_air and (
                self.surface_bulk_scheme != "large_yeager_cesm"
                or (self.sea_ice_flux_split and self.sea_ice_tile_law != "cice")
                or self.surface_z_ref_model_level is False
                or not self.use_multilayer_land or self.cld_macmic_num_steps < 2
                or self.dycore.discretization != "mpas"):
            errors.append(
                "surface_coupler_air=True needs surface_bulk_scheme='large_yeager_cesm' at the "
                "model level's height, "
                "sea_ice_tile_law='cice' for the ice of sea_ice_flux_split, "
                "use_multilayer_land=True, cld_macmic_num_steps >= 2 and the MPAS lane; got "
                f"{self.surface_bulk_scheme!r}, {self.sea_ice_tile_law!r}, {self.use_multilayer_land!r}, "
                f"{self.cld_macmic_num_steps!r}, {self.dycore.discretization!r}.")
        if self.cloud_cam6_carried_cover and (
                self.cloud_scheme != "cam6_clubb"
                or not self.morrison_warm_rain_incloud
                or self.dycore.discretization != "mpas"):
            errors.append(
                "cloud_cam6_carried_cover=True needs cloud_scheme='cam6_clubb', "
                "morrison_warm_rain_incloud=True and the MPAS lane; got "
                f"{self.cloud_scheme!r}, {self.morrison_warm_rain_incloud!r}, "
                f"{self.dycore.discretization!r}.")
        if self.cloud_cam6_do_subgrid_growth and (
                self.cloud_scheme != "cam6_clubb" or self.microphysics != "morrison"):
            errors.append(
                "cloud_cam6_do_subgrid_growth=True needs cloud_scheme='cam6_clubb' "
                "and microphysics='morrison' (MG2 mode); got "
                f"{self.cloud_scheme!r}, {self.microphysics!r}.")
        if self.cloud_cam6_snow_in_rad and (
                self.cloud_scheme != "cam6_clubb"
                or self.cloud_vertical_overlap_optics != "mcica"
                or not self.cloud_cam6_snow_optics_file):
            errors.append(
                "cloud_cam6_snow_in_rad=True needs cloud_scheme='cam6_clubb', "
                "cloud_vertical_overlap_optics='mcica' and "
                "cloud_cam6_snow_optics_file (iceoptics_c080917.nc); got "
                f"{self.cloud_scheme!r}, {self.cloud_vertical_overlap_optics!r}, "
                f"{self.cloud_cam6_snow_optics_file!r}.")
        if self.cloud_cam6_rad_specified_nc and (
                self.cloud_scheme != "cam6_clubb"
                or self.microphysics != "morrison"
                or self.morrison_prognostic_droplet_number
                or self.nc_from_aerosol):
            errors.append(
                "cloud_cam6_rad_specified_nc=True is for specified droplets: it "
                "needs cloud_scheme='cam6_clubb', microphysics='morrison', "
                "morrison_prognostic_droplet_number=False and aerosol_ccn "
                "(nc_from_aerosol) off.")
        if self.cloud_cam6_rad_prognostic_nc and (
                self.cloud_scheme != "cam6_clubb"
                or self.microphysics != "morrison"
                or not self.morrison_prognostic_droplet_number
                or self.nc_from_aerosol):
            errors.append(
                "cloud_cam6_rad_prognostic_nc=True is for the prognostic droplet "
                "number: it needs cloud_scheme='cam6_clubb', microphysics="
                "'morrison', morrison_prognostic_droplet_number=True and "
                "aerosol_ccn (nc_from_aerosol) off.")
        if self.clubb_mf_alphturb is not None and not self.clubb_mf:
            errors.append(
                "clubb_mf_alphturb needs clubb_mf=True (it scales the plume "
                "entrainment); got clubb_mf=False.")
        if self.cloud_clubb_mf_cldfrac_fac is not None and not (
                self.clubb_mf and self.cloud_scheme == "cam6_clubb"):
            errors.append(
                "cloud_clubb_mf_cldfrac_fac needs clubb_mf=True with "
                f"cloud_scheme='cam6_clubb' (got clubb_mf={self.clubb_mf!r}, "
                f"cloud_scheme={self.cloud_scheme!r}): nothing else reads it.")
        if self.cloud_cam6_conv_water_in_rad not in (0, 1):
            errors.append(
                "cloud_cam6_conv_water_in_rad must be 0 (off) or 1 (CAM6 "
                "area-weighted convective water; mode 2 is not ported), got "
                f"{self.cloud_cam6_conv_water_in_rad!r}")
        if ((self.cloud_cam6_conv_water_in_rad != 0
                or self.cloud_cam6_conv_water_frac_limit is not None)
                and self.cloud_scheme != "cam6_clubb"):
            errors.append(
                "cloud_cam6_conv_water_in_rad / _frac_limit need "
                f"cloud_scheme='cam6_clubb' (got {self.cloud_scheme!r}): the "
                "CAM6 convective water reads ast and deepcu.")
        if self.morrison_warm_rain_incloud is True and (
                self.turbulence != "clubb" or self.cld_macmic_num_steps < 2
                or self.subgrid_autoconversion
                or self.cloud_scheme != "cam6_clubb"):
            errors.append(
                "morrison_warm_rain_incloud=True needs turbulence='clubb', "
                "cloud_scheme='cam6_clubb' (CAM6 ast = max(alst, aist)), "
                "cld_macmic_num_steps>=2 and subgrid_autoconversion=False "
                "(it reads CLUBB's cloud fraction from the same macmic "
                f"sub-step); got turbulence={self.turbulence!r}, "
                f"cld_macmic_num_steps={self.cld_macmic_num_steps}, "
                f"subgrid_autoconversion={self.subgrid_autoconversion}, "
                f"cloud_scheme={self.cloud_scheme!r}")
        if (self.morrison_warm_rain_incloud is True
                and self.microphysics == "morrison"
                and not (d.column_lane
                         or (d.discretization != "fv3_duo"
                             and normalize_grid_type(g.grid_type) == "mpas"))):
            # CAM6 MG2 two-moment snow carries the snow number N_s only
            # through the MPAS column loop and the FV3-duo column lane; the
            # compiled / SPMD / per-step lanes pack the nine original tracers
            # and would silently run single-moment snow (user decision
            # 2026-10-20: refuse, do not carry N_s through them).
            errors.append(
                "morrison_warm_rain_incloud=True (CAM6 MG2 two-moment snow) "
                "runs only on the MPAS lane (grid_type='mpas') or the FV3-duo "
                "column lane: no other lane carries the snow number N_s; got "
                f"grid_type={g.grid_type!r}, discretization={d.discretization!r}, "
                f"column_lane={d.column_lane}")
        # Where each width is read: the readjust and the sedimentation reset on
        # the prognostic droplet number only; the early reset by the
        # kk2000_cam6 autoconversion (both droplet-number paths) and the MG2
        # snow riming (warm_rain_incloud, which needs the MPAS / FV3-duo
        # column lane that carries N_s).
        _morr = self.microphysics == "morrison"
        _reads = {   # (is it read, where), evaluated only for a non-default value
            "morrison_mg2_drop_readjust_log_width": (
                lambda: _morr and self.morrison_prognostic_droplet_number is True,
                "microphysics='morrison' and morrison_prognostic_droplet_number=True"),
            "morrison_mg2_drop_early_reset_log_width": (
                lambda: _morr and (self.morrison_warm_rain_incloud is True
                           or _resolve_wrs(MorrisonConfig(
                               morrison_flavor=self.morrison_flavor,
                               warm_rain_scheme=self.morrison_warm_rain_scheme))
                           == "kk2000_cam6"),
                "microphysics='morrison' and the kk2000_cam6 warm-rain scheme or "
                "morrison_warm_rain_incloud=True"),
            "morrison_mg2_slope_floor_rel_width": (
                lambda: _morr and (self.morrison_warm_rain_incloud is True
                                  or (self.cloud_scheme == "cam6_clubb"
                                      and self.radiation == "rrtmgp")),
                "microphysics='morrison' and either morrison_warm_rain_incloud=True "
                "or CAM6 RRTMGP ice optics"),
            "morrison_mg2_drop_sed_reset_log_width": (
                lambda: _morr and (self.morrison_prognostic_droplet_number is True
                                   or self.morrison_specified_nc_droplet_sedimentation is True),
                "microphysics='morrison' and morrison_prognostic_droplet_number=True "
                "or morrison_specified_nc_droplet_sedimentation=True"),
            "morrison_sed_cfl_substeps_width": (
                lambda: _morr and self.morrison_sed_cfl_substeps is True,
                "microphysics='morrison' and morrison_sed_cfl_substeps=True"),
            "morrison_qsfm_freeze_ramp_K": (
                lambda: _morr and self.cloud_cam6_do_subgrid_growth is True,
                "microphysics='morrison' and cloud_cam6_do_subgrid_growth=True"),
            "morrison_cirrus_T_width_K": (
                lambda: _morr and self.morrison_cirrus_nucleation == "cam6_liu_penner",
                "microphysics='morrison' and morrison_cirrus_nucleation='cam6_liu_penner'"),
            "morrison_cirrus_rel_width": (
                lambda: _morr and self.morrison_cirrus_nucleation == "cam6_liu_penner",
                "microphysics='morrison' and morrison_cirrus_nucleation='cam6_liu_penner'"),
            "morrison_hetfrz_T_width_K": (
                lambda: _morr and self.morrison_cirrus_mixed_phase_standin == "cam6_hetfrz",
                "microphysics='morrison' and morrison_cirrus_mixed_phase_standin='cam6_hetfrz'"),
            "morrison_hetfrz_rel_width": (
                lambda: _morr and self.morrison_cirrus_mixed_phase_standin == "cam6_hetfrz",
                "microphysics='morrison' and morrison_cirrus_mixed_phase_standin='cam6_hetfrz'"),
        }
        _ms = self.morrison_melt_sharpness
        if (isinstance(_ms, bool) or not isinstance(_ms, (int, float))
                or not math.isfinite(_ms) or not _ms > 0.0):
            errors.append(f"morrison_melt_sharpness must be a finite float > 0, got {_ms!r}")
        elif _ms != type(self)._field_defaults["morrison_melt_sharpness"] and not _morr:
            errors.append("morrison_melt_sharpness is read only with microphysics='morrison'.")
        for _rn, (_read, _where) in _reads.items():
            _rw = getattr(self, _rn)
            if (isinstance(_rw, bool) or not isinstance(_rw, (int, float))
                    or not math.isfinite(_rw) or not 0.0 <= _rw <= 1.0):
                errors.append(
                    f"{_rn} must be a finite float in "
                    f"[0, 1] (0 = MG2's hard clip), got {_rw!r}")
            elif _rw != ExperimentConfig._field_defaults[_rn] and not _read():
                errors.append(
                    f"{_rn}={_rw} is read only with {_where} "
                    "(it would be silently inert)")
        _act = self.morrison_droplet_activation
        if self.morrison_droplet_activation not in ("cam6_modal", "cam6_bulk"):
            errors.append(f"morrison_droplet_activation={_act!r}; choose 'cam6_modal' or 'cam6_bulk'")
        elif _act == "cam6_bulk" and not (self.morrison_prognostic_droplet_number is True
                                          and self.cam6_radiation_aerosol_bulk_file):
            errors.append("morrison_droplet_activation='cam6_bulk' needs "
                          "morrison_prognostic_droplet_number=True and "
                          "cam6_radiation_aerosol_bulk_file (its aerosol)")
        if (self.morrison_prognostic_droplet_number is True and _act == "cam6_modal"
                and not self.cam6_aerosol_dir):
            # user decision 2026-10-24, 3
            errors.append(
                "morrison_prognostic_droplet_number=True needs cam6_aerosol_dir "
                "(the CAM6 prescribed-aerosol climatology its activation reads).")
        if self.cam6_activation_aerosol_file and not (
                self.morrison_prognostic_droplet_number is True and _act == "cam6_modal"):
            errors.append("cam6_activation_aerosol_file is read only with "
                          "morrison_prognostic_droplet_number=True and "
                          "morrison_droplet_activation='cam6_modal'.")
        if self.cam6_activation_cloudborne not in ("zero", "droplets"):
            errors.append(f"cam6_activation_cloudborne={self.cam6_activation_cloudborne!r}; "
                          "choose 'zero' or 'droplets'")
        elif self.cam6_activation_cloudborne == "droplets" and not self.cam6_activation_aerosol_file:
            errors.append("cam6_activation_cloudborne='droplets' needs "
                          "cam6_activation_aerosol_file (its num_c1..num_c4)")
        for _bn in ("morrison_bulk_activation_qc_log_width", "morrison_bulk_activation_cf_log_width"):
            _bw = getattr(self, _bn)
            if (isinstance(_bw, bool) or not isinstance(_bw, (int, float))
                    or not math.isfinite(_bw) or not 0.0 <= _bw <= 2.0 * math.log(2.0)):
                errors.append(f"{_bn} must be a finite float in "
                              f"[0, 2 ln 2] (0 = CAM's hard switch), got {_bw!r}")
            elif _bw != ExperimentConfig._field_defaults[_bn] and _act != "cam6_bulk":
                errors.append(f"{_bn} is read only with "
                              "morrison_droplet_activation='cam6_bulk' (it would be silently inert)")
        if self.morrison_cirrus_mixed_phase_standin not in ("cooper", "none", "cam6_bulk",
                                                            "cam6_hetfrz"):
            errors.append("morrison_cirrus_mixed_phase_standin="
                          f"{self.morrison_cirrus_mixed_phase_standin!r}; choose 'cooper', "
                          "'none', 'cam6_bulk' or 'cam6_hetfrz'")
        elif (self.morrison_cirrus_mixed_phase_standin == "cam6_hetfrz"
              and not (self.morrison_prognostic_droplet_number and self.hetfrz_aerosol_file
                       and self.morrison_cirrus_nucleation == "cam6_liu_penner")):
            errors.append("morrison_cirrus_mixed_phase_standin='cam6_hetfrz' needs "
                          "morrison_prognostic_droplet_number=true, hetfrz_aerosol_file and "
                          "morrison_cirrus_nucleation='cam6_liu_penner'.")
        elif (self.morrison_cirrus_mixed_phase_standin == "cam6_bulk"
              and not (self.morrison_prognostic_droplet_number
                       and self.morrison_droplet_activation == "cam6_bulk")):
            errors.append("morrison_cirrus_mixed_phase_standin='cam6_bulk' needs "
                          "morrison_prognostic_droplet_number=true with "
                          "morrison_droplet_activation='cam6_bulk' (its aerosol gives the "
                          "contact nuclei).")
        elif (self.morrison_cirrus_mixed_phase_standin != "cooper"
              and self.morrison_cirrus_nucleation != "cam6_liu_penner"):
            errors.append("morrison_cirrus_mixed_phase_standin is read only with "
                          "morrison_cirrus_nucleation='cam6_liu_penner'.")
        if self.morrison_cirrus_number_cap not in ("none", "mg2_nimax"):
            errors.append("morrison_cirrus_number_cap="
                          f"{self.morrison_cirrus_number_cap!r}; choose 'none' or 'mg2_nimax'")
        elif (self.morrison_cirrus_number_cap != "none"
              and self.morrison_cirrus_nucleation != "cam6_liu_penner"):
            errors.append("morrison_cirrus_number_cap is read only with "
                          "morrison_cirrus_nucleation='cam6_liu_penner'.")
        if self.morrison_cirrus_nucleation not in ("fixed", "cam6_liu_penner"):
            errors.append(f"morrison_cirrus_nucleation={self.morrison_cirrus_nucleation!r}; "
                          "choose 'fixed' or 'cam6_liu_penner'.")
        if self.morrison_cirrus_nucleation == "cam6_liu_penner" and not (
                self.cirrus_aerosol_file and self.homogeneous_ice_nucleation
                and self.morrison_warm_rain_incloud):
            errors.append(
                "morrison_cirrus_nucleation='cam6_liu_penner' needs cirrus_aerosol_file, "
                "homogeneous_ice_nucleation=True and morrison_warm_rain_incloud=True.")
        if self.hetfrz_aerosol_file and self.morrison_cirrus_mixed_phase_standin != "cam6_hetfrz":
            errors.append("hetfrz_aerosol_file is read only under "
                          "morrison_cirrus_mixed_phase_standin='cam6_hetfrz'.")
        if self.cirrus_aerosol_file and self.morrison_cirrus_nucleation != "cam6_liu_penner":
            errors.append("cirrus_aerosol_file is read only under "
                          "morrison_cirrus_nucleation='cam6_liu_penner'.")
        _cra = "cam6_radiation_aerosol_"
        _cra_mass = bool(self.cam6_radiation_aerosol_bulk_file
                         or self.cam6_radiation_aerosol_strat_file)
        _cra_on = _cra_mass or bool(self.cam6_radiation_aerosol_optics_file)
        if _cra_mass and self.cam6_radiation_aerosol_optics_file:
            errors.append(f"{_cra}optics_file replaces {_cra}bulk_file and {_cra}strat_file: set one or the other")
        if _cra_on:
            if self.grid.grid_type != "mpas" and not self.dycore.column_lane:
                errors.append(f"{_cra}*_file is wired on the MPAS / column lane only")
            if self.radiation not in ("rrtmg", "rrtmgp"):
                errors.append(f"{_cra}*_file needs radiation rrtmg/rrtmgp, got {self.radiation!r}")
            if _cra_mass and not self.cam6_radiation_aerosol_physprops_dir:
                errors.append(f"{_cra}*_file needs {_cra}physprops_dir")
            if self.rrtmgp_gas_tables == "rrtmg_sw" and self.cam6_radiation_aerosol_delta_scale:
                errors.append(f"rrtmgp_gas_tables='rrtmg_sw' scales air and haze together itself: set {_cra}delta_scale false")
            if self.cam6_radiation_aerosol_delta_scale is None:
                errors.append(f"{_cra}*_file needs {_cra}delta_scale set (true or false)")
        if self.cam6_radiation_aerosol_strat_file and (
                self.cam6_radiation_aerosol_strat_cyclic is None
                or self.cam6_radiation_aerosol_strat_use_chemtrop is None):
            errors.append(f"{_cra}strat_file needs {_cra}strat_cyclic and {_cra}strat_use_chemtrop set")
        for _n in ("strat_cyclic", "strat_use_chemtrop", "physprops_dir", "delta_scale"):
            if (getattr(self, _cra + _n) is not None
                    and getattr(self, _cra + _n) != ExperimentConfig._field_defaults[_cra + _n]
                    and not (_cra_on if _n == "delta_scale" else _cra_mass)):
                errors.append(f"{_cra}{_n} is read only with a {_cra}*_file (it would be silently inert)")
        for _n in ("strat_cut_width_pa", "rh_cap_width"):
            _w = getattr(self, _cra + _n)
            if isinstance(_w, bool) or not isinstance(_w, (int, float)) or not math.isfinite(_w) or _w < 0.0:
                errors.append(f"{_cra}{_n} must be a finite float >= 0 (0 = CAM's hard form), got {_w!r}")
            elif _w != ExperimentConfig._field_defaults[_cra + _n] and not _cra_mass:
                errors.append(f"{_cra}{_n}={_w} is read only with a {_cra}*_file (it would be silently inert)")
        if (self.morrison_sed_cfl_substeps_strict is True
                and self.morrison_sed_cfl_substeps is False):
            errors.append(
                "morrison_sed_cfl_substeps_strict=True needs "
                "morrison_sed_cfl_substeps=True (nothing to check otherwise)")
        if self.morrison_flavor != "mg" and self.microphysics != "morrison":
            raise ValueError(
                f"morrison_flavor={self.morrison_flavor!r} requires "
                f"microphysics='morrison' (got {self.microphysics!r}); on any "
                "other scheme the flavor would be silently inert.")
        # Optional cloud-tuning override bounds (track CloudConfig.__param_spec__
        # so an out-of-range knob fails early, not deep in the cloud diagnosis).
        # NOT a byte-for-byte mirror: __param_spec__ additionally seeds the
        # TRAINING sigmoid re-parameterisation (param_collector._seed_raw), so a
        # bound only the forward driver needs is widened HERE alone.
        for _f, _lo, _hi in (
            ("cloud_rh_crit", 0.5, 0.99),
            # Lower bound 5.0e-5 -> 1.0e-6.  The radiative condensate floor
            # enters additively as ``cf_strat * q_liq_incloud`` /
            # ``cf_strat * q_c_diagnostic`` (cloud_fraction.py ``q_floor_liq`` /
            # ``q_floor_ice``; under diagnostic_condensate_scheme='adiabatic' the
            # LIQUID part is depth-derived and CAPPED at q_c_diagnostic instead).
            # It is never itself a denominator, and the downstream quotients that
            # see the resulting condensate are floor-protected far below 1e-6
            # (PSD radius ``q_c_pos`` at 1e-15, cloud_fraction.py:872; the
            # adiabatic liquid split at 1e-30, cloud_fraction.py:824).  So any
            # strictly positive value is numerically safe, and >0 keeps this a
            # floor rather than "off".
            # The old 5.0e-5 was the *floor of the tuning range*, not a physical
            # limit.  The MPAS AMIP campaign ran exactly ON it while carrying a
            # ~+32 W/m2 reflected-shortwave excess that an offline
            # production-fidelity RRTMGP factorial attributes almost entirely to
            # this knob (5e-5 -> 0 is -35.6 W/m2, ~103% of the gap; the ladder
            # rungs 2e-5/1e-5/5e-6 give -8.8/-15.6/-22.4).  Testing those rungs
            # coupled requires the bound to admit them.  Evidence is in the run
            # directory, not the repo: report ``floor_attribution_hifi.md``.
            # NOT widened alongside it: CloudConfig.__param_spec__ keeps
            # (5.0e-5, 1.5e-3), because those bounds ALSO seed the training
            # sigmoid re-parameterisation (param_collector._seed_raw), where a
            # widening is NOT inert.  Sub-5e-5 therefore reaches the model via
            # ``--q-c-diagnostic`` or a ``--config`` YAML, but NOT via ``--params``.
            ("cloud_q_c_diagnostic", 1.0e-6, 1.5e-3),
            ("cloud_conv_cloud_max", 0.1, 1.0),
            ("cloud_conv_cloud_condensate", 1.0e-5, 1.0e-3),
            ("cloud_inhomogeneity_factor", 0.3, 1.0),
            ("cloud_fsd", 0.0, 1.0),
            ("cloud_p_xr", 0.05, 1.0),
            ("cloud_alpha_xr", 10.0, 1000.0),
            ("cloud_cover_condensate_q_ref", 1.0e-6, 1.0e-3),
            # rhmini: CloudConfig __param_spec__ bounds (one range).  The
            # other three have no spec (fixed, excluded); their range spans
            # the CAM6 namelist values (namelist_defaults_cam.xml:1521-1533:
            # rhminis 0.85/1.0, rhmaxi and rhmaxis 1.0/1.1).
            ("cloud_cam6_rhmini", 0.5, 0.99),
            ("cloud_cam6_rhmaxi", 1.0, 1.1),
            ("cloud_cam6_rhminis", 0.85, 1.0),
            ("cloud_cam6_rhmaxis", 1.0, 1.1),
            # CAM6 namelist conv_water_frac_limit 0.01; it must stay positive
            # (every conv_water_4rad division is floored by it).
            ("cloud_cam6_conv_water_frac_limit", 1.0e-4, 0.1),
            # CloudConfig.__param_spec__ mf_cldfrac_fac bounds (vote 2026-11-24).
            ("cloud_clubb_mf_cldfrac_fac", 1.0, 20.0),
            # CLUBBConfig.__param_spec__ mf_alphturb bounds (vote 2026-11-24).
            ("clubb_mf_alphturb", 0.0, 6.0),
            ("cloud_cap_floor_lat_deg", 40.0, 89.0),
            ("cloud_cap_floor_p_max_pa", 20000.0, 100000.0),
            ("cloud_cap_floor_cf", 0.1, 1.0),
            ("cloud_cap_floor_q_c", 1.0e-6, 1.0e-3),
            ("snow_age_activation_K", 0.0, 20000.0),
            # 0.5 d = melting spring snow; 400 d spans the cold-plateau
            # timescale the literature supports (Warren & Wiscombe 1980).
            ("land_snow_tau_days", 0.5, 400.0),
            ("cloud_adiabatic_lwc_rate", 5.0e-7, 3.0e-6),
            # 0 = the scheme's own "no limit"; 1e3 Pa is above any tropopause,
            # 5e4 Pa would switch the boundary-layer scheme off in the free
            # troposphere, which is not what a taper is for.
            ("clubb_trop_cloud_top_press", 0.0, 5.0e4),
            # 1 = byte-identical; the probe's own spec bounds (CLUBBConfig).
            ("clubb_q_flux_scale", 0.1, 10.0),
        ):
            _v = getattr(self, _f)
            # 0.0 means OFF for the two radiative condensate floors.  Their
            # declared ranges start above zero because a floor of 0 was
            # previously unreachable, so without this the liquid-partition
            # guard would demand a value this loop then rejects (codex).
            #
            # UNCONDITIONAL, deliberately.  Gating it on the partition made
            # "floors off, partition off" unbuildable, which is exactly the
            # control arm needed to attribute anything to the partition: the
            # two would have had to move together and no measurement could
            # separate them.  A guard that forbids the control is a defect in
            # the guard.  This only ADDS a previously-refused configuration;
            # every existing deck keeps its value and its behaviour.
            if (_v == 0.0 and _f in ("cloud_q_c_diagnostic",
                                     "cloud_conv_cloud_condensate")):
                continue
            if _v is not None and not (_lo <= _v <= _hi):
                errors.append(
                    f"{_f}={_v!r} out of range [{_lo}, {_hi}]"
                )
        if self.turbulence_override is not None:
            from legoesm.atmosphere.physics.turbulence.config import (
                TurbulenceConfig,
            )
            if not isinstance(self.turbulence_override, TurbulenceConfig):
                errors.append(
                    "turbulence_override must be a TurbulenceConfig, got "
                    f"{type(self.turbulence_override).__name__}"
                )
            elif self.turbulence_override.scheme != self.turbulence:
                errors.append(
                    f"turbulence_override.scheme={self.turbulence_override.scheme!r} "
                    f"must equal turbulence={self.turbulence!r} (an override refines "
                    f"the same scheme's sub-config, it does not switch schemes)"
                )
        if self.gravity_wave_drag_override is not None:
            from legoesm.atmosphere.physics.gravity_wave_drag.config import (
                GravityWaveDragConfig,
            )
            if not isinstance(
                self.gravity_wave_drag_override, GravityWaveDragConfig
            ):
                errors.append(
                    "gravity_wave_drag_override must be a GravityWaveDragConfig, "
                    f"got {type(self.gravity_wave_drag_override).__name__}"
                )
            elif (self.gravity_wave_drag_override.scheme
                  != self.gravity_wave_drag):
                errors.append(
                    "gravity_wave_drag_override.scheme="
                    f"{self.gravity_wave_drag_override.scheme!r} must equal "
                    f"gravity_wave_drag={self.gravity_wave_drag!r} (an override "
                    "refines the same scheme's sub-config, it does not switch "
                    "schemes)"
                )
            else:
                from legoesm.atmosphere.physics.gravity_wave_drag.config import (
                    HINES_LAUNCH_P_RANGE_PA,
                )
                _ov_lp = self.gravity_wave_drag_override.hines.launch_p
                _lo, _hi = HINES_LAUNCH_P_RANGE_PA
                if not (isinstance(_ov_lp, (int, float))
                        and math.isfinite(_ov_lp) and _lo <= _ov_lp <= _hi):
                    errors.append(
                        f"gravity_wave_drag_override.hines.launch_p must lie in "
                        f"[{_lo:g}, {_hi:g}] Pa, got {_ov_lp!r}"
                    )
        # GWD scalars that ``gwd_config_for`` overlays onto the kernel leaves.
        # Every one is a strictly-positive physical quantity (a wavenumber, a
        # spreading factor, a stress/flux cap, an rms launch wind), and none is
        # bounds-checked anywhere else on the CLI/--config route (the
        # ``__param_spec__`` bounds only gate the ``--params`` loader).  Silent
        # failure modes without this guard: ``hines_total_rms_wind <= 0``
        # launches no wave spectrum, so the scheme silently does nothing.
        # Positivity + finiteness only — the calibratable RANGE stays in
        # ``__param_spec__`` so it is not maintained twice.
        for _f in ("mcfarlane_k_wave", "mcfarlane_directional_spread",
                   "hines_total_rms_wind",
                   "e3sm_cam_taubgnd", "e3sm_cam_c0", "e3sm_cam_launch_p",
                   "e3sm_cam_effgw"):
            _v = getattr(self, _f)
            if not math.isfinite(_v) or _v <= 0.0:
                errors.append(
                    f"{_f} must be a positive, finite gravity-wave-drag "
                    f"parameter, got {_v!r}"
                )
        from legoesm.atmosphere.physics.gravity_wave_drag.config import (
            HINES_LAUNCH_P_RANGE_PA,
        )
        _lo, _hi = HINES_LAUNCH_P_RANGE_PA
        if not (isinstance(self.hines_launch_p, (int, float))
                and math.isfinite(self.hines_launch_p)
                and _lo <= self.hines_launch_p <= _hi):
            errors.append(
                f"hines_launch_p must lie in [{_lo:g}, {_hi:g}] Pa (there is "
                f"no surface launch), got {self.hines_launch_p!r}"
            )
        _e3sm_parts = str(self.e3sm_cam_source).split("+")
        _e3sm_valid = ("orographic", "frontal", "convective", "background")
        if self.e3sm_cam_source not in _e3sm_valid and (
                any(p not in _e3sm_valid for p in _e3sm_parts)
                or len(set(_e3sm_parts)) != len(_e3sm_parts)):
            errors.append(
                f"e3sm_cam_source must be one of {_e3sm_valid} or a "
                f"'+'-joined set of distinct ones, got {self.e3sm_cam_source!r}"
            )
        if ("convective" in _e3sm_parts
                and "e3sm_cam" in str(self.gravity_wave_drag).split("+")
                and self.convection == "none"):
            errors.append(
                "e3sm_cam_source includes 'convective' (Beres) but "
                "convection='none': no scheme publishes the convective "
                "heating the Beres source reads, so it would launch nothing "
                "(silent no-op)"
            )
        _fg = self.e3sm_cam_frontgfc
        if _fg is not None and (not math.isfinite(_fg) or _fg <= 0.0):
            errors.append(
                f"e3sm_cam_frontgfc must be None or a positive, finite "
                f"frontogenesis threshold [K^2/(m^2 s)], got {_fg!r}")
        for _f in ("e3sm_cam_effgw_cm", "e3sm_cam_effgw_beres"):
            _v = getattr(self, _f)
            if _v is not None and (
                    not math.isfinite(_v) or _v <= 0.0 or _v > 1.0):
                errors.append(
                    f"{_f} must be None or a finite efficiency in (0, 1], "
                    f"got {_v!r}"
                )
        if not isinstance(self.e3sm_cam_dttke_intrinsic, bool):
            errors.append(
                f"e3sm_cam_dttke_intrinsic must be a bool, "
                f"got {self.e3sm_cam_dttke_intrinsic!r}"
            )
        if self.e3sm_cam_beres_variant not in ("e3sm", "cam6"):
            errors.append(
                f"e3sm_cam_beres_variant must be one of ('e3sm', 'cam6'), "
                f"got {self.e3sm_cam_beres_variant!r}"
            )
        if self.e3sm_cam_mfcc_table_path:
            if not os.path.isfile(self.e3sm_cam_mfcc_table_path):
                errors.append(
                    f"e3sm_cam_mfcc_table_path={self.e3sm_cam_mfcc_table_path!r} "
                    f"does not exist (the Beres table would silently fall "
                    f"back to nothing at build time)"
                )
        # Beres on the stand-in table: refused early here (the kernel also
        # raises, E3SMBeresConfig.use_stand_in_table defaults False).  The
        # effective GWD config is the override when one is set.
        _ov = self.gravity_wave_drag_override
        if _ov is not None and isinstance(_ov, GravityWaveDragConfig):
            _b_scheme, _b_src = str(_ov.scheme), str(_ov.e3sm_cam.source)
            _b_path = _ov.e3sm_cam.beres.mfcc_table_path
            _b_standin = bool(_ov.e3sm_cam.beres.use_stand_in_table)
        else:
            _b_scheme, _b_src = str(self.gravity_wave_drag), str(self.e3sm_cam_source)
            _b_path, _b_standin = self.e3sm_cam_mfcc_table_path, False
        if ("e3sm_cam" in _b_scheme.split("+") and "convective" in _b_src.split("+")
                and not _b_path and not _b_standin):
            errors.append(
                "e3sm_cam source includes 'convective' (Beres) but no table "
                "path is set: the kernel would have only the analytic stand-in "
                "spectrum, which launches almost nothing. Set "
                "e3sm_cam_mfcc_table_path (or the override's "
                "beres.mfcc_table_path) to the CESM/E3SM inputdata table "
                "atm/waccm/gw/newmfspectra40_dc25.nc (sha256 8f1528d85b36...)"
            )
        if isinstance(self.e3sm_cam_pgwv, bool) or \
                not isinstance(self.e3sm_cam_pgwv, int) or \
                self.e3sm_cam_pgwv < 0:
            errors.append(
                f"e3sm_cam_pgwv must be an int >= 0, "
                f"got {self.e3sm_cam_pgwv!r}"
            )
        if any(p in ("frontal", "background") for p in _e3sm_parts) and \
                self.e3sm_cam_pgwv < 1:
            errors.append(
                f"e3sm_cam_pgwv must be >= 1 for a launch-everywhere "
                f"spectrum; pgwv 0 is the single c=0 wave, got "
                f"{self.e3sm_cam_pgwv!r}"
            )
        if not math.isfinite(self.e3sm_cam_effgw) or \
                self.e3sm_cam_effgw > 1.0:
            errors.append(
                f"e3sm_cam_effgw must be a finite efficiency <= 1.0, "
                f"got {self.e3sm_cam_effgw!r}"
            )
        if self.gravity_wave_drag == "cam6_ridge" and not self.oro_ridge_path:
            errors.append(
                "gravity_wave_drag='cam6_ridge' needs oro_ridge_path (the "
                "ridge table built by scripts/data/build_cam6_ridges.py)")
        # Structural limits of the ridge scheme (CAM gw_rdg_readnl: Fr_c <= 1;
        # the Fr2(Frx) ramp divides by frx1 - frx0, Frx by fr_c).
        _rd = [getattr(self, f"cam6_ridge_{f}") for f in CAM6_RIDGE_DECK_FIELDS]
        if not all(math.isfinite(x) for x in _rd):
            errors.append(f"cam6_ridge_* rows must be finite, got {_rd!r}")
        elif not (0.0 < self.cam6_ridge_fr_c <= 1.0
                  and self.cam6_ridge_frx1 > self.cam6_ridge_frx0
                  and self.cam6_ridge_n_rdg >= 1
                  and self.cam6_ridge_prndl > 0.0
                  and min(self.cam6_ridge_effgw_rdg, self.cam6_ridge_effgw_rdg_max,
                          self.cam6_ridge_cd_llb, self.cam6_ridge_c_gammamax,
                          self.cam6_ridge_orohmin_m, self.cam6_ridge_orostratmin) >= 0.0):
            errors.append(
                "cam6_ridge rows need 0 < fr_c <= 1, frx1 > frx0, n_rdg >= 1, "
                "prndl > 0 and non-negative efficiencies, drag coefficient, "
                f"c_gammamax and floors; got {_rd!r}")
        # Same [0, 1] as McFarlaneConfig.__param_spec__ (one range, #1712).
        if not (math.isfinite(self.mcfarlane_effgw_oro)
                and 0.0 <= self.mcfarlane_effgw_oro <= 1.0):
            errors.append(
                f"mcfarlane_effgw_oro must be a finite efficiency in "
                f"[0, 1], got {self.mcfarlane_effgw_oro!r}"
            )
        if not math.isfinite(self.e3sm_cam_taubgnd) or \
                self.e3sm_cam_taubgnd > 1.0e-2:
            errors.append(
                f"e3sm_cam_taubgnd must be a finite base stress <= 1.0e-2 Pa, "
                f"got {self.e3sm_cam_taubgnd!r}"
            )
        if not isinstance(self.e3sm_cam_latitude_taper, bool):
            errors.append(
                f"e3sm_cam_latitude_taper must be a bool, "
                f"got {self.e3sm_cam_latitude_taper!r}"
            )
        _valid_gwd = VALID_GWD
        # A ``+``-joined string composes multiple GWD sources whose tendencies
        # are summed — orographic (mcfarlane/lindzen) and non-orographic
        # (hines/rayleigh/prognostic_spectral) parameterize distinct wave
        # populations and are run together in CMIP-class GCMs
        # (e.g. ``hines+mcfarlane`` or ``mcfarlane+prognostic_spectral``,
        # issue #834).  ``prognostic_spectral`` is the one STATEFUL composable
        # source — its wave-action spectrum threads through the physics carry,
        # so at most one stateful source may appear.  ``e3sm_cam`` /
        # ``ml_emulator`` need extra per-column source fields / a network
        # module the composite path does not carry and are NOT composable.
        _composable_stateless = ("rayleigh", "lindzen", "mcfarlane", "hines",
                                 "e3sm_cam")
        _composable_stateful = ("prognostic_spectral", "ifs_wms", "icon_wms")
        _composable = _composable_stateless + _composable_stateful
        _gwd_parts = self.gravity_wave_drag.split("+")
        if len(_gwd_parts) > 1:
            bad = [p for p in _gwd_parts if p not in _composable]
            if bad:
                errors.append(
                    f"composite gravity_wave_drag parts must each be one of "
                    f"{_composable}, got invalid {bad} in "
                    f"{self.gravity_wave_drag!r}"
                )
            # The EFFECTIVE source is the override's when one is supplied:
            # gwd_config_for returns gravity_wave_drag_override untouched, so
            # gating on the scalar would reject a valid override (codex #5).
            _ov = getattr(self, "gravity_wave_drag_override", None)
            _e3sm_src = (getattr(getattr(_ov, "e3sm_cam", None), "source", None)
                         if _ov is not None else None) or self.e3sm_cam_source
            if ("e3sm_cam" in _gwd_parts
                    and "orographic" in str(_e3sm_src).split("+")
                    and any(p in ("lindzen", "mcfarlane") for p in _gwd_parts)):
                errors.append(
                    f"composite gravity_wave_drag {self.gravity_wave_drag!r} "
                    f"pairs e3sm_cam's orographic source with lindzen/mcfarlane "
                    f"(e3sm_cam_source={_e3sm_src!r}): topographic drag would "
                    f"be double-counted; use frontal/convective/background "
                    f"sources there, or run e3sm_cam alone with "
                    f"'orographic+frontal+convective'"
                )
            # Mirror get_gwd_fn's runtime rule so a duplicate composite
            # fails HERE, not later during physics construction.
            if len(set(_gwd_parts)) != len(_gwd_parts):
                errors.append(
                    f"composite gravity_wave_drag has duplicate parts: "
                    f"{self.gravity_wave_drag!r}"
                )
            _n_stateful = sum(p in _composable_stateful for p in _gwd_parts)
            if _n_stateful > 1:
                errors.append(
                    f"composite gravity_wave_drag may contain at most one "
                    f"stateful source {_composable_stateful} (its wave-action "
                    f"spectrum is a single carry), got {_n_stateful} in "
                    f"{self.gravity_wave_drag!r}"
                )
        elif self.gravity_wave_drag not in _valid_gwd:
            errors.append(
                f"gravity_wave_drag must be one of {_valid_gwd} "
                f"(or a '+'-joined composite of {_composable}), "
                f"got {self.gravity_wave_drag!r}"
            )
        # Checkpoint serialization format (mirror the io/restart writer set so a
        # typo fails here instead of silently writing the wrong format).
        _valid_checkpoint_format = ("npz", "zarr")
        if self.output.checkpoint_format not in _valid_checkpoint_format:
            errors.append(
                f"checkpoint_format must be one of {_valid_checkpoint_format}, "
                f"got {self.output.checkpoint_format!r}"
            )
        _valid_ic = ("default", "standard", "era5")
        if self.ic not in _valid_ic:
            errors.append(f"ic must be one of {_valid_ic}, got {self.ic!r}")
        if self.ic == "era5" and not self.ic_path:
            errors.append("ic='era5' requires ic_path to be set")
        if self.ic == "standard":
            # The standard-atmosphere IC overrides a grid-space temperature
            # Field AND (lat-lon only) a geographic (eastward) thermal-wind jet.
            #   * lat-lon: the A-grid u IS geographic-east, so the realistic T/
            #     p_s AND the balanced jet are assigned directly.
            #   * cubed_sphere: the realistic T / p_s overlay is grid-agnostic
            #     and IS applied; the balanced jet is SKIPPED (u/v are cube-LOCAL
            #     components that would need a per-cell grid-angle rotation) — a
            #     coupled climate spin-up grows its own circulation from the T
            #     gradient (no balanced-jet IC needed, unlike a baroclinic-wave
            #     test).  See ModelDriver._apply_standard_atmosphere_ic.
            #   * mpas: T / p_s overlay applied, jet skipped (edge-normal u);
            #     refused at setup over non-flat topography (flat seed p_s).
            # Still not wired (fail early, before setup):
            #   * gaussian/spectral: temperature lives in spectral space (T_hat),
            #     no grid-space T Field.
            _gt_std = normalize_grid_type(self.grid.grid_type)
            if _gt_std not in ("latlon", "cubed_sphere", "mpas"):
                errors.append(
                    f"ic='standard' is implemented for grid_type "
                    f"'latlon', 'cubed_sphere' and 'mpas'; got "
                    f"grid_type={self.grid.grid_type!r} "
                    f"(discretization={self.dycore.discretization!r}). "
                    f"Use ic='default', or ic='era5' for spectral."
                )
            # T_init is the equator surface temperature; the pole is
            # T_init - 40 K (StandardAtmosphereConfig.equator_pole_delta_K). A
            # too-cold T_init drives the pole surface temperature non-positive
            # and would NaN the thermal-wind setup, so require a physical
            # equator surface temperature here (fail-early, before setup).
            if not (150.0 <= self.T_init <= 360.0):
                errors.append(
                    f"ic='standard' requires a physical equator surface "
                    f"temperature 150 K <= T_init <= 360 K; got "
                    f"T_init={self.T_init} K."
                )

        if self.aimip_variant not in AIMIP_VARIANTS:
            errors.append(
                f"aimip_variant must be one of {AIMIP_VARIANTS}, "
                f"got {self.aimip_variant!r}"
            )
        # NOTE: the classical variant runs through the AIMIP training entry
        # point (make_aimip_classical_spectral_physics), NOT the unified
        # ModelDriver pipeline — tiedtke is profile-prognostic and
        # build_physics_pipeline fails fast on it with a pointer at the
        # bridge factory (see _PIPELINE_UNSUPPORTED_CONVECTION).
        if self.aimip_variant == "classical":
            if self.convection != "tiedtke":
                errors.append(
                    "aimip_variant='classical' requires convection='tiedtke', "
                    f"got {self.convection!r}"
                )
            if self.turbulence != "louis":
                errors.append(
                    "aimip_variant='classical' requires turbulence='louis', "
                    f"got {self.turbulence!r}"
                )
            if self.gravity_wave_drag != "mcfarlane":
                errors.append(
                    "aimip_variant='classical' requires "
                    "gravity_wave_drag='mcfarlane', "
                    f"got {self.gravity_wave_drag!r}"
                )
            if self.cloud_scheme != "xu_randall":
                errors.append(
                    "aimip_variant='classical' requires "
                    "cloud_scheme='xu_randall', "
                    f"got {self.cloud_scheme!r}"
                )

        if self.output.evaluation.enabled:
            ceval_py = self.output.evaluation.climateeval_python
            if not ceval_py or not (
                Path(ceval_py).is_file() and os.access(ceval_py, os.X_OK)
            ):
                errors.append(
                    "output.evaluation.enabled=True requires "
                    "climateeval_python to point at a real, executable "
                    f"ClimateEval Python interpreter (got {ceval_py!r}). "
                    "ClimateEval is a separate, externally-installed tool "
                    "(never a legoESM dependency) — set "
                    "--evaluation-climateeval-python or the "
                    "LEGOESM_CLIMATEEVAL_PYTHON environment variable. See "
                    "docs/user-guide/climateeval_evaluation.md for setup."
                )
            data_root = self.output.evaluation.data_root_dir
            if not data_root or not Path(data_root).is_dir():
                errors.append(
                    "output.evaluation.enabled=True requires data_root_dir "
                    f"to point at a real ClimateEval reference-data "
                    f"directory (got {data_root!r}). Set "
                    "--evaluation-data-root-dir or the "
                    "LEGOESM_CLIMATEEVAL_DATA_ROOT environment variable. "
                    "See docs/user-guide/climateeval_evaluation.md."
                )

        # Truthy, not ``is True``: a loader-kept string "true" is checked too.
        if self.ocean_flux_on_ocean_surface:
            _ok, _why = ocean_flux_surface_eligibility(self)
            if not _ok:
                errors.append(
                    "ocean_flux_on_ocean_surface=True separates the "
                    "non-land fraction's surface fluxes from the land's, but "
                    f"{_why}. Leave it unset (auto) or false.")

        if self.sea_ice_flux_split:
            _ok, _why = sea_ice_flux_split_eligibility(self)
            if not _ok:
                errors.append(
                    "sea_ice_flux_split=True separates the ice and open-water "
                    f"turbulent exchange in sea-ice cells, but {_why}. Leave "
                    "it unset (auto) or false.")

        # The EFFECTIVE ice-tile law: the experiment's stated value, else a
        # turbulence override's own (apply_surface_flux_config's precedence).
        _sitl = self.sea_ice_tile_law
        if _sitl is None and self.turbulence_override is not None:
            _sitl = getattr(getattr(getattr(
                self.turbulence_override,
                getattr(self.turbulence_override, "scheme", ""), None),
                "surface", None), "sea_ice_tile_law", None)
        if _sitl not in (None, "ocean", "tiled", "ice_most", "cice"):
            errors.append(
                f"sea_ice_tile_law={_sitl!r}; expected "
                "'ocean', 'tiled', 'ice_most' or 'cice'.")
        elif (_sitl in ("tiled", "ice_most", "cice")
              and not resolve_sea_ice_flux_split(self)):
            errors.append(
                f"sea_ice_tile_law={_sitl!r} selects the ice "
                "tile's bulk law, but sea_ice_flux_split resolves off "
                f"({sea_ice_flux_split_eligibility(self)[1] or 'set false'}), "
                "so no ice tile is evaluated; it would be silently inert.")

        if self.land_stress_from_land is True:
            _ok, _why = land_stress_eligibility(self)
            if not _ok:
                errors.append(
                    "land_stress_from_land=True hands the land model's "
                    f"surface stress to the boundary layer, but {_why}; it "
                    "would be silently inert. Leave it unset (auto) or false.")

        # Seasonal insolation alignment (radiation-only; see the field doc).
        if self.insolation_start_doy is not None:
            _doy = self.insolation_start_doy
            if not (isinstance(_doy, (int, float)) and 1.0 <= float(_doy) < 366.0):
                errors.append(
                    "insolation_start_doy must be None or a noleap day-of-year "
                    f"in [1, 366), got {self.insolation_start_doy!r}"
                )

        if errors:
            raise ValueError(
                "Invalid ExperimentConfig:\n  " + "\n  ".join(errors)
            )

    def validate(self) -> list[str]:
        """Check for suspicious parameter combinations.

        Returns a list of warning strings (empty if config is clean).
        """
        warns: list[str] = []
        if self.radiation == "gray" and self.aerosol_forcing != "off":
            warns.append("aerosol_forcing is ignored with gray radiation")
        if self.microphysics != "none" and self.radiation == "gray":
            warns.append(
                "microphysics without RRTMGP radiation may give unrealistic results"
            )
        if self.dycore.dt > 900 and self.grid.resolution >= 32:
            warns.append(
                f"dt={self.dycore.dt}s may violate CFL at C{self.grid.resolution}"
            )
        if self.cloud_scheme != "none" and self.radiation == "gray":
            warns.append(
                "cloud_scheme is ignored with gray radiation; "
                "set radiation='rrtmgp' for cloud-radiation coupling"
            )
        if self.fix_moisture and self.microphysics != "none":
            # The current ``fix_moisture_hydrostatic`` implementation only
            # rescales ``q_v``, not prognostic condensate (``q_c``/``q_r``)
            # nor cumulative precipitation flux at the surface.  When a
            # precipitating microphysics scheme is active, the fixer
            # multiplies q_v back up after each precipitation event — an
            # unphysical source of water vapor that compounds with the
            # microphysical condensation/heating loop and drives the
            # column unstable (catalogued under AMIP.md "Known issues").
            warns.append(
                "fix_moisture with prognostic-condensate microphysics "
                f"({self.microphysics}) is INCORRECT: the current "
                "implementation rescales only q_v, not q_c/q_r/precip — "
                "spurious vapor sources will accumulate and may drive the "
                "column unstable.  Disable --fix-moisture or replace it "
                "with a fix_total_water path that tracks precipitation."
            )
        _valid_perf_modes = ("auto", "always", "never")
        if self.output.diagnostics_perf_mode not in _valid_perf_modes:
            raise ValueError(
                f"diagnostics_perf_mode must be one of {_valid_perf_modes}, "
                f"got {self.output.diagnostics_perf_mode!r}"
            )
        if (self.output.cmip_output
                and self.output.diagnostics_perf_mode == "always"):
            warns.append(
                "diagnostics_perf_mode='always' is incompatible with "
                "cmip_output=True; perf mode will be disabled at runtime "
                "to ensure CMIP accumulation is not skipped"
            )
        if self.physics_parameterization == "ml":
            if self.convection != "mass_flux" or self.turbulence != "louis":
                warns.append(
                    "physics_parameterization='ml' currently expects "
                    "convection='mass_flux' and turbulence='louis'"
                )
            if self.microphysics not in ("none", "kessler", "sundqvist"):
                warns.append(
                    "physics_parameterization='ml' currently supports "
                    "microphysics='none', 'kessler', or 'sundqvist'"
                )
            has_ckpt = bool(self.physics_parameterization_checkpoint)
            has_stats = bool(self.physics_parameterization_stats)
            if has_ckpt != has_stats:
                warns.append(
                    "physics_parameterization='ml' expects both "
                    "physics_parameterization_checkpoint and "
                    "physics_parameterization_stats"
                )
        return warns

    # ------------------------------------------------------------------
    # Legacy AMIP adapter (serialization boundary only)
    # ------------------------------------------------------------------

    @staticmethod
    def from_amip_config(amip_cfg) -> ExperimentConfig:
        """Convert AMIPExperimentConfig to ExperimentConfig.

        Used at deserialization boundaries (checkpoint load, legacy
        experiment factory) — not in core runtime paths.
        """
        grid = GridConfig(
            resolution=amip_cfg.resolution,
            nlev=amip_cfg.nlev,
            vertical_coord=amip_cfg.vertical_coord,
            p_top_Pa=amip_cfg.p_top_Pa,
            stretching=amip_cfg.stretching,
            tropopause_refine=getattr(amip_cfg, 'tropopause_refine', 1.0),
        )
        dycore = DycoreConfig(
            dt=amip_cfg.dt,
            hyperdiff_scale=getattr(amip_cfg, 'hyperdiff_scale', 1.0),
            a_h_scale=getattr(amip_cfg, 'a_h_scale', 1.0),
        )
        output = OutputConfig(
            output_dir=getattr(amip_cfg, 'output_dir', ''),
            diag_days=amip_cfg.diag_days,
            checkpoint_days=amip_cfg.checkpoint_days,
            monthly_means=getattr(amip_cfg, 'monthly_means', False),
            cmip_output=getattr(amip_cfg, 'cmip_output', False),
            clear_sky_diag=getattr(amip_cfg, 'clear_sky_diag', False),
            budget_ledger=getattr(amip_cfg, 'budget_ledger', False),
            budget_ledger_sigma_band=getattr(
                amip_cfg, 'budget_ledger_sigma_band', None),
            momentum_budget_diag=getattr(amip_cfg, 'momentum_budget_diag',
                                         False),
        )
        return ExperimentConfig(
            grid=grid,
            dycore=dycore,
            output=output,
            days=amip_cfg.days,
            start_day=amip_cfg.start_day,
            dataset=amip_cfg.dataset,
            forcing_path=amip_cfg.forcing_path,
            sic_path=getattr(amip_cfg, 'sic_path', ''),
            sst_var=amip_cfg.sst_var,
            sic_var=amip_cfg.sic_var,
            time_var=getattr(amip_cfg, 'time_var', ''),
            lat_var=getattr(amip_cfg, 'lat_var', ''),
            lon_var=getattr(amip_cfg, 'lon_var', ''),
            sst_offset=amip_cfg.sst_offset,
            sic_scale=amip_cfg.sic_scale,
            radiation=amip_cfg.radiation,
            rad_update_steps=amip_cfg.rad_update_steps,
            physics_update_steps=amip_cfg.physics_update_steps,
            cld_macmic_num_steps=amip_cfg.cld_macmic_num_steps,
            morrison_sed_cfl_substeps=amip_cfg.morrison_sed_cfl_substeps,
            morrison_sed_cfl_substeps_max=amip_cfg.morrison_sed_cfl_substeps_max,
            morrison_sed_cfl_substeps_strict=amip_cfg.morrison_sed_cfl_substeps_strict,
            morrison_sed_cfl_substeps_width=amip_cfg.morrison_sed_cfl_substeps_width,
            morrison_do_graupel=amip_cfg.morrison_do_graupel,
            unfused_radiation=getattr(amip_cfg, 'unfused_radiation', False),
            diurnal_cycle=amip_cfg.diurnal_cycle,
            co2_ppmv=amip_cfg.co2_ppmv,
            ch4_ppbv=amip_cfg.ch4_ppbv,
            n2o_ppbv=amip_cfg.n2o_ppbv,
            hcfc22_pptv=amip_cfg.hcfc22_pptv,
            ccl4_pptv=amip_cfg.ccl4_pptv,
            cf4_pptv=amip_cfg.cf4_pptv,
            cfc11_pptv=amip_cfg.cfc11_pptv,
            cfc12_pptv=amip_cfg.cfc12_pptv,
            S_0=amip_cfg.S_0,
            ozone_source=amip_cfg.ozone_source,
            ozone_forcing=getattr(amip_cfg, 'ozone_forcing', 'inline'),
            ozone_file=getattr(amip_cfg, 'ozone_file', ''),
            ghg_forcing=getattr(amip_cfg, 'ghg_forcing', 'constant'),
            ghg_file=getattr(amip_cfg, 'ghg_file', ''),
            solar_source=getattr(amip_cfg, 'solar_source', 'constant'),
            solar_file=getattr(amip_cfg, 'solar_file', ''),
            solar_tsi_var=getattr(amip_cfg, 'solar_tsi_var', 'tsi'),
            solar_spectral_var=getattr(amip_cfg, 'solar_spectral_var', 'solar_fraction_by_gpt'),
            solar_spectral_band_order=getattr(amip_cfg, 'solar_spectral_band_order', 'auto'),
            aerosol_forcing=getattr(amip_cfg, 'aerosol_forcing', 'off'),
            aerosol_file=getattr(amip_cfg, 'aerosol_file', ''),
            aerosol_reference_aod=getattr(amip_cfg, 'aerosol_reference_aod', 0.03),
            volcanic_aerosol_file=getattr(amip_cfg, 'volcanic_aerosol_file', ''),
            volcanic_aerosol_scale=getattr(amip_cfg, 'volcanic_aerosol_scale', 1.0),
            volcanic_aerosol_lw=getattr(amip_cfg, 'volcanic_aerosol_lw', False),
            rrtmgp_overhead_layer=getattr(
                amip_cfg, "rrtmgp_overhead_layer", False),
            rrtmgp_aerosol_delta_scaling=getattr(
                amip_cfg, "rrtmgp_aerosol_delta_scaling", True),
            rrtmgp_gas_tables=getattr(amip_cfg, "rrtmgp_gas_tables", "reduced"),
            rrtmgp_mitchell_ice_file=getattr(amip_cfg, "rrtmgp_mitchell_ice_file", ""),
            rrtmgp_ice_optics=getattr(amip_cfg, "rrtmgp_ice_optics", "rrtmgp"),
            rrtmgp_ice_lw_cap_width=getattr(amip_cfg, "rrtmgp_ice_lw_cap_width", 0.25),
            rrtmgp_ghg_profile=getattr(amip_cfg, "rrtmgp_ghg_profile", "uniform"),
            rrtmgp_ghg_trcmix_width=getattr(amip_cfg, "rrtmgp_ghg_trcmix_width", 0.01),
            rad_held_heating_mass_rescale=getattr(
                amip_cfg, "rad_held_heating_mass_rescale", False),
            cloud_rad_incloud_cf_floor=getattr(amip_cfg, "cloud_rad_incloud_cf_floor", None),
            rrtmgp_liquid_optics=getattr(amip_cfg, "rrtmgp_liquid_optics", "rrtmgp"),
            rrtmgp_cam6_liquid_file=getattr(amip_cfg, "rrtmgp_cam6_liquid_file", ""),
            cloud_scheme=amip_cfg.cloud_scheme,
            microphysics=amip_cfg.microphysics,
            convection=getattr(amip_cfg, 'convection', 'sbm'),
            turbulence=getattr(amip_cfg, 'turbulence', 'none'),
            gravity_wave_drag=getattr(amip_cfg, 'gravity_wave_drag', 'none'),
            fix_moisture=getattr(amip_cfg, 'fix_moisture', False),
            energy_consistent_moisture_clip=getattr(
                amip_cfg, 'energy_consistent_moisture_clip', False),
            sat_adjust_rh_width=getattr(
                amip_cfg, "sat_adjust_rh_width", SEGMENT_SAT_ADJUST_RH_WIDTH),
            moisture_advection=getattr(amip_cfg, 'moisture_advection', False),
            topography=amip_cfg.topography,
            topo_smoothing=amip_cfg.topo_smoothing,
            land_mask_path=getattr(amip_cfg, 'land_mask_path', ''),
            albedo_land_path=getattr(amip_cfg, 'albedo_land_path', ''),
            albedo_land_month=getattr(amip_cfg, 'albedo_land_month', 0),
            C_land=getattr(amip_cfg, 'C_land', 2.0e5),
            # Legacy checkpoints predate the flag and ran the legacy dual-law
            # slab, so the default is the correct restart behaviour.
            land_interface_flux=getattr(
                amip_cfg, 'land_interface_flux', 'legacy_dual'),
            emissivity_land=getattr(amip_cfg, 'emissivity_land', constants.emissivity_land),
            use_multilayer_land=getattr(amip_cfg, 'use_multilayer_land', False),
            multilayer_n_layers=getattr(amip_cfg, 'multilayer_n_layers', 10),
            multilayer_soil_depth=getattr(amip_cfg, 'multilayer_soil_depth', 3.0),
            surfdata_path=getattr(amip_cfg, 'surfdata_path', ''),
            T_init=amip_cfg.T_init,
            rh_init=amip_cfg.rh_init,
            dynamic_albedo=amip_cfg.dynamic_albedo,
            experiment=amip_cfg.experiment,
            start_year=amip_cfg.start_year,
            C_H=amip_cfg.C_H,
            C_E=amip_cfg.C_E,
            T_ice=amip_cfg.T_ice,
            albedo_ice=amip_cfg.albedo_ice,
            albedo_ocean=amip_cfg.albedo_ocean,
            sfc_emissivity=amip_cfg.sfc_emissivity,
            emissivity_ice=amip_cfg.emissivity_ice,
            tau_equator=amip_cfg.tau_equator,
            tau_pole=amip_cfg.tau_pole,
            tau_moist_coeff=getattr(amip_cfg, 'tau_moist_coeff', 0.0115),
            linear_frac=getattr(amip_cfg, 'linear_frac', 0.2),
            lw_diff_factor=getattr(amip_cfg, 'lw_diff_factor', 1.66),
            sw_tau_0=getattr(amip_cfg, 'sw_tau_0', 0.22),
            sw_exponent=getattr(amip_cfg, 'sw_exponent', 2.0),
            sundqvist_auto_rate=getattr(amip_cfg, 'sundqvist_auto_rate', 1.5e-4),
            cloud_rh_crit=getattr(amip_cfg, 'cloud_rh_crit', 0.7),
            louis_l_mix_max=getattr(amip_cfg, 'louis_l_mix_max', 100.0),
            louis_Ri_crit=getattr(amip_cfg, 'louis_Ri_crit', 0.25),
            louis_b_louis=getattr(amip_cfg, 'louis_b_louis', 5.0),
            louis_c_louis=getattr(amip_cfg, 'louis_c_louis', 16.6),
            louis_d_louis=getattr(amip_cfg, 'louis_d_louis', 5.0),
            # Default from the live field default (NOT a re-typed literal): the
            # truncated 6.283185307e-5 that used to sit here is ~3e-11 off the
            # exact 2*pi/100 km, which gwd_config_for now overlays onto the
            # kernel — a legacy-checkpoint upconvert would silently run a
            # different default k_wave (codex round 1, finding 6).
            mcfarlane_k_wave=getattr(
                amip_cfg, 'mcfarlane_k_wave',
                ExperimentConfig._field_defaults['mcfarlane_k_wave']),
            mcfarlane_directional_spread=getattr(amip_cfg, 'mcfarlane_directional_spread', 1.0),
            sbm_tau_c=amip_cfg.sbm_tau_c,
            sbm_RH_ref=amip_cfg.sbm_RH_ref,
            sbm_cape_threshold=getattr(amip_cfg, 'sbm_cape_threshold', 70.0),
            bechtold_cape_threshold=getattr(
                amip_cfg, 'bechtold_cape_threshold', 70.0),
            bechtold_conv_top_pa=getattr(
                amip_cfg, 'bechtold_conv_top_pa', 15000.0),
            bechtold_downdraft_evap=getattr(
                amip_cfg, 'bechtold_downdraft_evap', 0.05),
            bechtold_downdraft_alpha=getattr(
                amip_cfg, 'bechtold_downdraft_alpha', 0.3),
            bechtold_downdraft_rh_min=getattr(
                amip_cfg, 'bechtold_downdraft_rh_min', 0.2),
            bechtold_downdraft_transport=getattr(
                amip_cfg, 'bechtold_downdraft_transport', False),
            bechtold_downdraft_entrain_rate=getattr(
                amip_cfg, 'bechtold_downdraft_entrain_rate', 3.0e-4),
            bechtold_downdraft_detrain_scale_m=getattr(
                amip_cfg, 'bechtold_downdraft_detrain_scale_m', 700.0),
            # Missing-field fallback = True (the scheme default): a legacy
            # flat config predating the field must get the SAME closure a
            # fresh default run gets, not silently pin the old one.
            bechtold_use_ifs_cape_closure=getattr(
                amip_cfg, 'bechtold_use_ifs_cape_closure', True),
            bechtold_use_ifs_ascent=getattr(
                amip_cfg, 'bechtold_use_ifs_ascent', False),
            tofd_beljaars=getattr(amip_cfg, 'tofd_beljaars', False),
            tofd_sgh30_path=getattr(amip_cfg, 'tofd_sgh30_path', ''),
            tofd_sgh30_sha256=getattr(amip_cfg, 'tofd_sgh30_sha256', ''),
            tofd=TOFDParameters(**(getattr(amip_cfg, 'tofd', None) or {})),
            bechtold_ifs_variant=getattr(amip_cfg, 'bechtold_ifs_variant', 'openifs'),
            ifs_methox=getattr(amip_cfg, 'ifs_methox', False),
            cam_dry_adjustment=getattr(amip_cfg, 'cam_dry_adjustment', False),
            cam_dry_adjustment_gate_width_K=getattr(
                amip_cfg, 'cam_dry_adjustment_gate_width_K', 0.1),
            cam_dew_limiter=getattr(amip_cfg, 'cam_dew_limiter', False),
            cam_dew_limiter_rel_width=getattr(
                amip_cfg, 'cam_dew_limiter_rel_width', 0.01),
            ifs_ozone_chem=getattr(amip_cfg, 'ifs_ozone_chem', False),
            ozone_chem_variant=getattr(amip_cfg, 'ozone_chem_variant', 'ifs'),
            bechtold_use_ifs_subcloud_evap=getattr(
                amip_cfg, 'bechtold_use_ifs_subcloud_evap', True),
            bechtold_use_ifs_inplume_precip=getattr(
                amip_cfg, 'bechtold_use_ifs_inplume_precip', True),
            bechtold_dx_m=getattr(amip_cfg, 'bechtold_dx_m', 0.0),
            bechtold_epsilon_deep=getattr(amip_cfg, 'bechtold_epsilon_deep', 1.75e-3),
            bechtold_delta_deep=getattr(amip_cfg, 'bechtold_delta_deep', 0.75e-4),
            bechtold_capdcycl_land_tau_scale=getattr(
                amip_cfg, 'bechtold_capdcycl_land_tau_scale', 1.0),
            bechtold_subcloud_evap_scale=getattr(amip_cfg, 'bechtold_subcloud_evap_scale', 1.0),
            bechtold_rhebc_land=getattr(amip_cfg, 'bechtold_rhebc_land', 0.75),
            bechtold_rhebc_land_deep=getattr(amip_cfg, 'bechtold_rhebc_land_deep', 0.70),
            bechtold_rprcon=getattr(amip_cfg, 'bechtold_rprcon', 1.4e-3),
            bechtold_M_b_max=getattr(amip_cfg, 'bechtold_M_b_max', 0.05),
            bechtold_enable_cmt=getattr(amip_cfg, 'bechtold_enable_cmt', None),
            emanuel_enable_cmt=getattr(amip_cfg, 'emanuel_enable_cmt', None),
            bechtold_dnoprc=getattr(amip_cfg, 'bechtold_dnoprc', 3.0e-4),
            bechtold_subsidence_solve=getattr(amip_cfg, 'bechtold_subsidence_solve', "implicit_flux"),
            bechtold_rain_vapor_sink=getattr(amip_cfg, 'bechtold_rain_vapor_sink', "formation"),
            zm_land_fraction=getattr(amip_cfg, 'zm_land_fraction', "required"),
            zm_transport_cloud_tracers=getattr(amip_cfg, 'zm_transport_cloud_tracers', True),
            kain_fritsch_variant=getattr(amip_cfg, 'kain_fritsch_variant', "smooth"),
            positivity_after_zm=getattr(amip_cfg, 'positivity_after_zm', False),
            convective_cloud=getattr(amip_cfg, 'convective_cloud', False),
            bechtold_use_ifs_downdraft=getattr(
                amip_cfg, 'bechtold_use_ifs_downdraft', True),
            bechtold_use_ifs_shallow_closure=getattr(
                amip_cfg, 'bechtold_use_ifs_shallow_closure', False),
            bechtold_use_ifs_capdcycl=getattr(
                amip_cfg, 'bechtold_use_ifs_capdcycl', True),
            bechtold_ifs_shallow_nosupply=amip_cfg.bechtold_ifs_shallow_nosupply,
            bechtold_ifs_hard_switches=amip_cfg.bechtold_ifs_hard_switches,
            bechtold_icon_lpi=getattr(amip_cfg, 'bechtold_icon_lpi', False),
            bechtold_icon_lfd=getattr(amip_cfg, 'bechtold_icon_lfd', False),
            bechtold_ifs_openifs_cloud_top_fixer=(
                amip_cfg.bechtold_ifs_openifs_cloud_top_fixer),
            bechtold_ifs_enthalpy_correction=(
                amip_cfg.bechtold_ifs_enthalpy_correction),
            bechtold_use_ifs_land_rhebc=getattr(
                amip_cfg, 'bechtold_use_ifs_land_rhebc', True),
            bechtold_use_ifs_snow_melt=getattr(
                amip_cfg, 'bechtold_use_ifs_snow_melt', True),
            # Convective precip split family — copy through AMIP/checkpoint
            # restore so the physical autoconversion isn't dropped to defaults
            # (codex MED; convective_precip_efficiency was a pre-existing gap).
            convective_precip_efficiency=getattr(
                amip_cfg, 'convective_precip_efficiency', None),
            convective_precip_split=getattr(
                amip_cfg, 'convective_precip_split', 'constant'),
            autoconv_q_c_crit=getattr(amip_cfg, 'autoconv_q_c_crit', 5.0e-4),
            autoconv_pe_max=getattr(amip_cfg, 'autoconv_pe_max', 0.9),
            sigma_b=amip_cfg.sigma_b,
            k_BL_max_per_day=amip_cfg.k_BL_max_per_day,
            k_free_per_day=amip_cfg.k_free_per_day,
            sponge_enabled=getattr(amip_cfg, 'sponge_enabled', False),
            sponge_coeff_per_day=getattr(amip_cfg, 'sponge_coeff_per_day', 2.0),
            sponge_sigma_top=getattr(amip_cfg, 'sponge_sigma_top', 0.15),
            held_suarez_forcing=getattr(amip_cfg, 'held_suarez_forcing', False),
            physics_parameterization=getattr(
                amip_cfg, 'physics_parameterization', 'none',
            ),
            physics_parameterization_checkpoint=getattr(
                amip_cfg, 'physics_parameterization_checkpoint', '',
            ),
            physics_parameterization_stats=getattr(
                amip_cfg, 'physics_parameterization_stats', '',
            ),
            physics_parameterization_hidden_dim=getattr(
                amip_cfg, 'physics_parameterization_hidden_dim', 128,
            ),
            physics_parameterization_layers=getattr(
                amip_cfg, 'physics_parameterization_layers', 3,
            ),
            physics_parameterization_seed=getattr(
                amip_cfg, 'physics_parameterization_seed', 0,
            ),
            distributed=amip_cfg.distributed,
            ensemble_size=amip_cfg.ensemble_size,
        )

    def to_amip_config(self):
        """Convert to AMIPExperimentConfig for backward-compatible serialization.

        Used at serialization boundaries (checkpoint save, legacy config
        export) — not in core runtime paths.

        Refuses a config with ``physics_gradient`` set: the legacy format has
        no such field, so the conversion would silently return the run to the
        exact derivative.  (The reverse, ``from_amip_config``, is faithful: a
        legacy config cannot carry it.)
        """
        if self.physics_gradient is not None:
            raise ValueError(
                "to_amip_config: the legacy AMIP config format cannot carry "
                f"physics_gradient={self.physics_gradient!r}; it would be dropped.")
        for name in ("icon_koe", "thompson_aerosol", "thompson"):
            if getattr(self, name) is not None:
                raise ValueError(f"to_amip_config: the legacy AMIP config format cannot carry {name}")
        from legoesm.forcing.amip_config import AMIPExperimentConfig
        _amip_kwargs = dict(
            resolution=self.grid.resolution,
            nlev=self.grid.nlev,
            dt=self.dycore.dt,
            vertical_coord=self.grid.vertical_coord,
            p_top_Pa=self.grid.p_top_Pa,
            stretching=self.grid.stretching,
            tropopause_refine=self.grid.tropopause_refine,
            start_day=self.start_day,
            days=self.days,
            diag_days=self.output.diag_days,
            checkpoint_days=self.output.checkpoint_days,
            dataset=self.dataset,
            forcing_path=self.forcing_path,
            sic_path=self.sic_path,
            sst_var=self.sst_var,
            sic_var=self.sic_var,
            time_var=self.time_var,
            lat_var=self.lat_var,
            lon_var=self.lon_var,
            sst_offset=self.sst_offset,
            sic_scale=self.sic_scale,
            radiation=self.radiation,
            rad_update_steps=self.rad_update_steps,
            physics_update_steps=self.physics_update_steps,
            cld_macmic_num_steps=self.cld_macmic_num_steps,
            morrison_sed_cfl_substeps=self.morrison_sed_cfl_substeps,
            morrison_sed_cfl_substeps_max=self.morrison_sed_cfl_substeps_max,
            morrison_sed_cfl_substeps_strict=self.morrison_sed_cfl_substeps_strict,
            morrison_sed_cfl_substeps_width=self.morrison_sed_cfl_substeps_width,
            morrison_do_graupel=self.morrison_do_graupel,
            diurnal_cycle=self.diurnal_cycle,
            co2_ppmv=self.co2_ppmv,
            ch4_ppbv=self.ch4_ppbv,
            n2o_ppbv=self.n2o_ppbv,
            hcfc22_pptv=self.hcfc22_pptv,
            ccl4_pptv=self.ccl4_pptv,
            cf4_pptv=self.cf4_pptv,
            cfc11_pptv=self.cfc11_pptv,
            cfc12_pptv=self.cfc12_pptv,
            S_0=self.S_0,
            ozone_source=self.ozone_source,
            ozone_forcing=self.ozone_forcing,
            ozone_file=self.ozone_file,
            ghg_forcing=self.ghg_forcing,
            ghg_file=self.ghg_file,
            solar_source=self.solar_source,
            solar_file=self.solar_file,
            solar_tsi_var=self.solar_tsi_var,
            solar_spectral_var=self.solar_spectral_var,
            solar_spectral_band_order=self.solar_spectral_band_order,
            aerosol_forcing=self.aerosol_forcing,
            aerosol_file=self.aerosol_file,
            aerosol_reference_aod=self.aerosol_reference_aod,
            volcanic_aerosol_file=self.volcanic_aerosol_file,
            volcanic_aerosol_scale=self.volcanic_aerosol_scale,
            cloud_scheme=self.cloud_scheme,
            microphysics=self.microphysics,
            convection=self.convection,
            turbulence=self.turbulence,
            gravity_wave_drag=self.gravity_wave_drag,
            fix_moisture=self.fix_moisture,
            energy_consistent_moisture_clip=self.energy_consistent_moisture_clip,
            sat_adjust_rh_width=self.sat_adjust_rh_width,
            topography=self.topography,
            topo_smoothing=self.topo_smoothing,
            T_init=self.T_init,
            rh_init=self.rh_init,
            dynamic_albedo=self.dynamic_albedo,
            experiment=self.experiment,
            start_year=self.start_year,
            C_H=self.C_H,
            C_E=self.C_E,
            T_ice=self.T_ice,
            albedo_ice=self.albedo_ice,
            albedo_ocean=self.albedo_ocean,
            sfc_emissivity=self.sfc_emissivity,
            emissivity_ice=self.emissivity_ice,
            tau_equator=self.tau_equator,
            tau_pole=self.tau_pole,
            tau_moist_coeff=getattr(self, 'tau_moist_coeff', 0.0115),
            linear_frac=getattr(self, 'linear_frac', 0.2),
            lw_diff_factor=getattr(self, 'lw_diff_factor', 1.66),
            sw_tau_0=getattr(self, 'sw_tau_0', 0.22),
            sw_exponent=getattr(self, 'sw_exponent', 2.0),
            sundqvist_auto_rate=getattr(self, 'sundqvist_auto_rate', 1.5e-4),
            cloud_rh_crit=getattr(self, 'cloud_rh_crit', 0.7),
            louis_l_mix_max=getattr(self, 'louis_l_mix_max', 100.0),
            louis_Ri_crit=getattr(self, 'louis_Ri_crit', 0.25),
            louis_b_louis=getattr(self, 'louis_b_louis', 5.0),
            louis_c_louis=getattr(self, 'louis_c_louis', 16.6),
            louis_d_louis=getattr(self, 'louis_d_louis', 5.0),
            mcfarlane_k_wave=getattr(
                self, 'mcfarlane_k_wave',
                ExperimentConfig._field_defaults['mcfarlane_k_wave']),
            mcfarlane_directional_spread=getattr(self, 'mcfarlane_directional_spread', 1.0),
            sbm_tau_c=self.sbm_tau_c,
            sbm_RH_ref=self.sbm_RH_ref,
            sbm_cape_threshold=self.sbm_cape_threshold,
            bechtold_cape_threshold=self.bechtold_cape_threshold,
            convective_precip_efficiency=self.convective_precip_efficiency,
            convective_precip_split=self.convective_precip_split,
            autoconv_q_c_crit=self.autoconv_q_c_crit,
            autoconv_pe_max=self.autoconv_pe_max,
            bechtold_conv_top_pa=self.bechtold_conv_top_pa,
            bechtold_downdraft_evap=self.bechtold_downdraft_evap,
            bechtold_downdraft_alpha=self.bechtold_downdraft_alpha,
            bechtold_downdraft_rh_min=self.bechtold_downdraft_rh_min,
            bechtold_use_ifs_cape_closure=self.bechtold_use_ifs_cape_closure,
            bechtold_use_ifs_ascent=self.bechtold_use_ifs_ascent,
            tofd_beljaars=self.tofd_beljaars,
            tofd_sgh30_path=self.tofd_sgh30_path,
            tofd_sgh30_sha256=self.tofd_sgh30_sha256,
            tofd=self.tofd._asdict(),
            bechtold_ifs_variant=self.bechtold_ifs_variant,
            ifs_methox=self.ifs_methox,
            cam_dry_adjustment=self.cam_dry_adjustment,
            cam_dry_adjustment_gate_width_K=self.cam_dry_adjustment_gate_width_K,
            cam_dew_limiter=self.cam_dew_limiter,
            cam_dew_limiter_rel_width=self.cam_dew_limiter_rel_width,
            ifs_ozone_chem=self.ifs_ozone_chem,
            ozone_chem_variant=self.ozone_chem_variant,
            bechtold_use_ifs_subcloud_evap=self.bechtold_use_ifs_subcloud_evap,
            bechtold_use_ifs_inplume_precip=self.bechtold_use_ifs_inplume_precip,
            bechtold_dx_m=self.bechtold_dx_m,
            bechtold_epsilon_deep=self.bechtold_epsilon_deep,
            bechtold_delta_deep=self.bechtold_delta_deep,
            bechtold_capdcycl_land_tau_scale=self.bechtold_capdcycl_land_tau_scale,
            bechtold_subcloud_evap_scale=self.bechtold_subcloud_evap_scale,
            bechtold_rhebc_land=self.bechtold_rhebc_land,
            bechtold_rhebc_land_deep=self.bechtold_rhebc_land_deep,
            bechtold_rprcon=self.bechtold_rprcon,
            bechtold_M_b_max=self.bechtold_M_b_max,
            bechtold_enable_cmt=self.bechtold_enable_cmt,
            emanuel_enable_cmt=self.emanuel_enable_cmt,
            bechtold_dnoprc=self.bechtold_dnoprc,
            bechtold_downdraft_entrain_rate=self.bechtold_downdraft_entrain_rate,
            bechtold_downdraft_detrain_scale_m=self.bechtold_downdraft_detrain_scale_m,
            bechtold_downdraft_transport=self.bechtold_downdraft_transport,
            bechtold_subsidence_solve=self.bechtold_subsidence_solve,
            bechtold_rain_vapor_sink=self.bechtold_rain_vapor_sink,
            zm_land_fraction=self.zm_land_fraction,
            zm_transport_cloud_tracers=self.zm_transport_cloud_tracers,
            kain_fritsch_variant=self.kain_fritsch_variant,
            positivity_after_zm=self.positivity_after_zm,
            convective_cloud=self.convective_cloud,
            bechtold_use_ifs_downdraft=self.bechtold_use_ifs_downdraft,
            bechtold_use_ifs_shallow_closure=self.bechtold_use_ifs_shallow_closure,
            bechtold_use_ifs_capdcycl=self.bechtold_use_ifs_capdcycl,
            bechtold_ifs_shallow_nosupply=self.bechtold_ifs_shallow_nosupply,
            bechtold_ifs_hard_switches=self.bechtold_ifs_hard_switches,
            bechtold_icon_lpi=self.bechtold_icon_lpi,
            bechtold_icon_lfd=self.bechtold_icon_lfd,
            bechtold_ifs_openifs_cloud_top_fixer=self.bechtold_ifs_openifs_cloud_top_fixer,
            bechtold_ifs_enthalpy_correction=self.bechtold_ifs_enthalpy_correction,
            bechtold_use_ifs_land_rhebc=self.bechtold_use_ifs_land_rhebc,
            bechtold_use_ifs_snow_melt=self.bechtold_use_ifs_snow_melt,
            sigma_b=self.sigma_b,
            k_BL_max_per_day=self.k_BL_max_per_day,
            k_free_per_day=self.k_free_per_day,
            held_suarez_forcing=self.held_suarez_forcing,
            physics_parameterization=self.physics_parameterization,
            physics_parameterization_checkpoint=self.physics_parameterization_checkpoint,
            physics_parameterization_stats=self.physics_parameterization_stats,
            physics_parameterization_hidden_dim=self.physics_parameterization_hidden_dim,
            physics_parameterization_layers=self.physics_parameterization_layers,
            physics_parameterization_seed=self.physics_parameterization_seed,
            monthly_means=self.output.monthly_means,
            cmip_output=self.output.cmip_output,
            clear_sky_diag=self.output.clear_sky_diag,
            distributed=self.distributed,
            ensemble_size=self.ensemble_size,
            output_dir=self.output.output_dir,
        )
        # Filter to the legacy AMIP schema's fields — ExperimentConfig has
        # accreted many newer knobs the flat AMIPExperimentConfig never
        # mirrored; drop those instead of raising (drift-proof round-trip).
        return AMIPExperimentConfig(**{
            k: v for k, v in _amip_kwargs.items()
            if k in AMIPExperimentConfig._fields})


# Fields annotated ``float`` / ``float | None`` (resolved hints: under Python
# 3.14 the raw ``__annotations__`` are ForwardRefs, not strings).
FLOAT_FIELDS = tuple(
    f for f, h in get_type_hints(ExperimentConfig).items()
    if h is float or h == (float | None))


def refuse_bool_floats(config) -> None:
    """Raise if a float-annotated ExperimentConfig field holds a bool.

    bool is an int, so ``float(True) == 1.0``: a YAML true/false on a float
    field would otherwise reach the physics as 1.0/0.0 (#2708).  Called by
    ``validate_strict`` and by the physics-pipeline resolvers that read these
    fields with ``float()`` (for callers that skip ``validate_strict``).
    """
    bad = [f for f in FLOAT_FIELDS
           if isinstance(getattr(config, f, None), bool)]
    if bad:
        raise ValueError(f"{bad} must be numbers, not booleans.")


# ======================================================================
# Native JSON serialization for ExperimentConfig
# ======================================================================

_SUB_CONFIGS = {
    "grid": GridConfig,
    "dycore": DycoreConfig,
    "output": OutputConfig,
    "tofd": TOFDParameters,
}


# (pure stdlib, in run_config_yaml: run_amip loads that module pre-JAX)
from legoesm.driver.run_config_yaml import (  # noqa: E402
    RENAMED_CONFIG_KEYS, migrate_renamed_keys)


# Optional nested scheme blocks of ExperimentConfig: {} in YAML/JSON, None = unset.
_OPTIONAL_SCHEME_BLOCKS = {
    "icon_koe": IconCloudCoverConfig, "thompson_aerosol": ThompsonAerosolConfig,
    "thompson": ThompsonConfig}


def scheme_block_from_dict(key: str, block):
    """The nested scheme block ``key`` from its named options; unknown ones raise."""
    cls = _OPTIONAL_SCHEME_BLOCKS[key]
    if not isinstance(block, dict):
        raise ValueError(f"{key} must contain named options of the scheme")
    unknown = set(block).difference(cls._fields)
    if unknown:
        raise ValueError(f"unknown {key} option(s): {', '.join(sorted(unknown))}")
    if isinstance(block.get("smoothing"), dict):      # a block of widths
        block = {**block, "smoothing": thompson_smoothing(block["smoothing"])}
    return cls(**block)


def experiment_config_to_dict(config: ExperimentConfig) -> dict:
    """Serialize ExperimentConfig to a JSON-safe dict.

    Sub-configs (grid, dycore, output) are inlined as nested dicts. This
    is the canonical serialization format. ``output.evaluation`` is
    itself a nested ``EvaluationConfig`` NamedTuple one level deeper —
    without this it round-trips through ``json.dumps`` as a bare
    positional list (NamedTuple is a tuple), losing field names.
    """
    d = config._asdict()
    for key in _OPTIONAL_SCHEME_BLOCKS:
        if d[key] is None:
            del d[key]
        else:
            d[key] = {k: v._asdict() if hasattr(v, "_asdict") else v
                      for k, v in d[key]._asdict().items()}
    # ``turbulence_override`` is a RUNTIME-ONLY injection (it may carry a
    # per-column JAX array C_K) — it is NOT persisted: the serialized config is
    # the base config, and the override is re-applied in memory after load (the
    # correction loop's build_driver). Drop it so it cannot be stringified +
    # silently corrupted on round-trip.
    d["turbulence_override"] = None
    for key in _SUB_CONFIGS:
        sub = d[key]
        if hasattr(sub, '_asdict'):
            sub_d = sub._asdict()
            if hasattr(sub_d.get('evaluation'), '_asdict'):
                sub_d['evaluation'] = sub_d['evaluation']._asdict()
            d[key] = sub_d
    return d


def _lists_to_tuples(cls, kwargs: dict) -> dict:
    """JSON stores tuple fields as lists; restore tuples so a round-trip is ==."""
    return {k: tuple(v) if isinstance(v, list)
            and "tuple" in str(cls.__annotations__.get(k, "")) else v
            for k, v in kwargs.items()}


def experiment_config_from_dict(d: dict, *, strict: bool = False) -> ExperimentConfig:
    """Reconstruct ExperimentConfig from a dict (e.g. loaded from JSON).

    Unknown fields are silently dropped for forward-compatibility
    (so older checkpoints with removed fields still load).

    ``strict=True`` raises on any unknown key instead. Use it for LAUNCH
    configs: silently dropping a key there means a typo -- e.g. ``grid.type``
    where the field is ``grid_type`` -- loads cleanly and runs a DIFFERENT
    experiment than the file describes, with nothing in the log to say so.
    Checkpoint reload keeps the permissive default.
    """
    d = migrate_renamed_keys(d)
    if strict:
        unknown = []
        for key, cls in _SUB_CONFIGS.items():
            if key in d and isinstance(d[key], dict):
                known_sub = set(cls._fields)
                unknown += [f"{key}.{k}" for k in d[key] if k not in known_sub
                            and not (key == "output" and k == "evaluation")]
                ev = d[key].get("evaluation")
                if isinstance(ev, dict):
                    unknown += [f"{key}.evaluation.{k}" for k in ev
                                if k not in set(EvaluationConfig._fields)]
        known_top = set(ExperimentConfig._fields)
        unknown += [k for k in d if k not in known_top]
        if unknown:
            raise ValueError(
                "unknown config field(s): " + ", ".join(sorted(unknown))
                + ". Loading a launch config with strict=True refuses to "
                  "silently drop keys, because a dropped key runs a different "
                  "experiment than the file describes.")
    # Reconstruct sub-configs
    sub_values = {}
    for key, cls in _SUB_CONFIGS.items():
        if key in d and isinstance(d[key], dict):
            sub_d = dict(d[key])
            if isinstance(sub_d.get('evaluation'), dict):
                known_eval = set(EvaluationConfig._fields)
                filtered_eval = {
                    k: v for k, v in sub_d['evaluation'].items() if k in known_eval
                }
                sub_d['evaluation'] = EvaluationConfig(
                    **_lists_to_tuples(EvaluationConfig, filtered_eval))
            known_sub = set(cls._fields)
            filtered = {k: v for k, v in sub_d.items() if k in known_sub}
            sub_values[key] = cls(**_lists_to_tuples(cls, filtered))

    # Filter top-level fields
    known = set(ExperimentConfig._fields)
    filtered = _lists_to_tuples(
        ExperimentConfig, {k: v for k, v in d.items() if k in known})
    filtered.update(sub_values)
    for key in _OPTIONAL_SCHEME_BLOCKS:
        if filtered.get(key) is not None:
            filtered[key] = scheme_block_from_dict(key, filtered[key])

    # Legacy migration: ``morrison_dep_coeff`` was declared 1e-8 (1e5 OFF the
    # real MorrisonConfig.dep_coeff=1e-3) while UNWIRED, so every serialized
    # config from that era carries the inert 1e-8.  Now that the scalar is
    # wired, loading it verbatim would (a) retune Morrison's deposition 1e5
    # DOWN, or (b) raise on non-Morrison schemes — neither is what the old
    # run did (nothing).  Rewriting the old default to the new one preserves
    # the ACTUAL old behaviour (leaf stayed 1e-3).  Any other stored value is
    # kept: it was a deliberate (if then-inert) user choice.
    # Schema-version gate (codex 2026-07-26 round 3, item 2): dicts written
    # by the CURRENT codec carry ``config_schema_version`` >= 2 and are NOT
    # migrated — a fresh JSON deliberately carrying 1e-8 is loaded verbatim
    # and then REFUSED by validate_strict's bounds.  Only unmarked (legacy)
    # dicts, which predate the wiring and where 1e-8 was inert, migrate.
    _legacy = int(d.get("config_schema_version", 1)) < 2
    if _legacy and filtered.get("morrison_dep_coeff") == 1e-8:
        import warnings
        warnings.warn(
            "legacy config carries morrison_dep_coeff=1e-8 — the old INERT "
            "declaration default, which is also OUTSIDE the valid range "
            "[1e-4, 1e-2] now that the scalar is wired (validate_strict "
            "would refuse it), so no modern config can mean it. Migrating "
            "to 1e-3, the value the legacy run actually used.",
            stacklevel=2,
        )
        filtered["morrison_dep_coeff"] = 1e-3

    return ExperimentConfig(**filtered)


def config_to_dict(config) -> dict:
    """Generic config -> JSON-safe dict codec (canonical home).

    Accepts an ``ExperimentConfig`` or the legacy flat ``AMIPExperimentConfig``;
    nested sub-config NamedTuples (grid/dycore/output) are inlined as dicts.
    This is the codec the experiment-level checkpoint/restart I/O in
    ``driver`` uses, so that layer no longer reaches up into
    ``forcing.amip_config`` for serialization (federation carve, Step 3).
    """
    if isinstance(config, ExperimentConfig):
        d = experiment_config_to_dict(config)
    else:
        d = config._asdict()
        # Runtime-only injection — never serialized (see experiment_config_to_dict).
        if "turbulence_override" in d:
            d["turbulence_override"] = None
        for key, val in d.items():
            if hasattr(val, "_asdict"):
                d[key] = val._asdict()
    # Schema marker: dicts written by the current codec are exempt from
    # legacy migrations on load (see experiment_config_from_dict — v2 gates
    # the morrison_dep_coeff 1e-8 rewrite to UNMARKED legacy dicts, so a
    # fresh JSON deliberately carrying an out-of-bounds value is refused by
    # validate_strict instead of silently rewritten).  Unknown keys are
    # dropped by the loader's field filter, so this is forward-compatible.
    d["config_schema_version"] = 2
    return d


def config_from_dict(d: dict):
    """Reconstruct a config from a dict written by :func:`config_to_dict`.

    Auto-detects the schema: an ``ExperimentConfig`` serializes with nested
    ``grid``/``dycore`` sub-config dicts (and fields like ``seed`` that the AMIP
    schema lacks), so it round-trips through ``experiment_config_from_dict``;
    otherwise the dict is the legacy flat ``AMIPExperimentConfig``.  The AMIP
    type is imported lazily so this module needs no top-level ``forcing`` import.
    """
    if isinstance(d.get("grid"), dict) or isinstance(d.get("dycore"), dict):
        return experiment_config_from_dict(d)
    from legoesm.forcing.amip_config import AMIPExperimentConfig

    known = set(AMIPExperimentConfig._fields)
    return AMIPExperimentConfig(**{k: v for k, v in d.items() if k in known})


def save_experiment_config(config: ExperimentConfig, path: Path | str) -> None:
    """Save ExperimentConfig to JSON file."""
    with open(path, "w") as f:
        json.dump(experiment_config_to_dict(config), f, indent=2, default=str)


def load_experiment_config(path: Path | str, *,
                          strict: bool = False) -> ExperimentConfig:
    """Load ExperimentConfig from JSON file.

    ``strict=True`` refuses unknown keys -- see
    :func:`experiment_config_from_dict`. Launch scripts should pass it.
    """
    with open(path) as f:
        return experiment_config_from_dict(json.load(f), strict=strict)


# Land schemes whose exported stress is the land's own roughness-controlled drag
# on the MPAS lane (both run the coupled land with a fixed-roughness MOST law;
# clm_ml is refused on this lane by run_amip).
_LAND_STRESS_SCHEMES = ("two_leaf", "simple_seb")


def land_flux_handoff_eligibility(cfg) -> tuple[bool, str]:
    """Does ``cfg`` hand the land model's own surface fluxes to the MPAS
    boundary layer?  ``(eligible, reason_if_not)``; every predicate is static:
    the MPAS lane, the interactive multilayer land, its flux handoff
    (``land_beta_soil`` publishes the land's fluxes) and a turbulence
    kernel that accepts an injected surface flux.
    """
    # Mirrors ModelDriver.run's dispatch into the column loop: any column
    # lane (user decision 2026-10-09: it takes the land model's stress
    # too), else grid_type == "mpas" off the closed fv3_duo lane (which has
    # no land model).  Not column_loop_lane: an mpas discretization on
    # another grid never reaches the loop.
    if not (cfg.dycore.column_lane
            or (cfg.dycore.discretization != "fv3_duo"
                and normalize_grid_type(cfg.grid.grid_type) == "mpas")):
        return False, "this is not the MPAS lane or a column lane"
    if not cfg.use_multilayer_land:
        return False, "use_multilayer_land is off (no land model)"
    if not cfg.land_beta_soil:
        return False, ("land_beta_soil is off (the land's fluxes are not "
                       "handed to the atmosphere)")
    from legoesm.atmosphere.physics.turbulence.integration import (
        schemes_accepting_surface_flux,
    )
    if cfg.turbulence not in schemes_accepting_surface_flux():
        return False, (f"turbulence={cfg.turbulence!r} takes no injected "
                       "surface flux")
    return True, ""


def land_stress_eligibility(cfg) -> tuple[bool, str]:
    """Can the land model's surface stress reach the boundary layer in ``cfg``?

    Returns ``(eligible, reason_if_not)``: the land-flux handoff
    (:func:`land_flux_handoff_eligibility`) plus a land scheme whose
    stress is roughness-controlled.
    """
    _ok, _why = land_flux_handoff_eligibility(cfg)
    if not _ok:
        return _ok, _why
    if cfg.land_surface_scheme not in _LAND_STRESS_SCHEMES:
        return False, (f"land_surface_scheme={cfg.land_surface_scheme!r} is not "
                       f"one of {_LAND_STRESS_SCHEMES} on this lane")
    return True, ""


def checkpoint_radiation_cadence_error(cfg) -> str | None:
    """R-ex (D-REX-1): the column loop does not checkpoint the held radiation
    fluxes, so every checkpoint must sit on a radiation boundary -- the
    checkpoint cadence is an integer multiple of the radiation cadence (the
    run loop also refuses a restart anywhere else).  ``None`` when aligned.

    Call with the config holding the EFFECTIVE timestep (after the driver's
    CFL / factory clamp): the alignment is a property of the steps the run
    actually takes, and a requested dt the clamp reduces (C12 duo: 1920 s ->
    600 s) can misalign where the effective one aligns, or vice versa.
    """
    # The run loop's own coercion, so a numpy / YAML-float cadence is
    # judged here too instead of failing only once the loop starts.
    rus = max(1, int(cfg.rad_update_steps))
    ck_days = cfg.output.checkpoint_days
    dt = cfg.dycore.dt
    # Same predicate as the run loop's guard: radiation sub-cycles only when
    # it runs at all, and the checkpoint interval is the loop's integer
    # step count, int(checkpoint_days * 86400 / dt).
    if not (cfg.column_loop_lane and rus > 1
            and cfg.radiation != "none"
            and ck_days and ck_days > 0 and dt > 0):
        return None
    ck_steps = int(ck_days * 86400.0 / dt)
    if ck_steps % rus == 0:
        return None
    return (f"checkpoint_days={ck_days} ({ck_steps} steps at "
            f"dt={dt:g} s) is not an integer multiple of "
            f"rad_update_steps={rus}: the held radiation fluxes "
            "are not checkpointed, so every checkpoint must sit on a "
            "radiation boundary")


# land_prescribed_channels: the explicit prescribed-land selection ("off" =
# none) and which of the file's channels each mode hands to the atmosphere.
LAND_PRESCRIBED_CHANNELS = ("off", "ts", "ts_lh", "ts_fluxes")


def resolve_land_prescribed_ice_sheet_bulk_sensible(cfg) -> bool:
    """Ice-sheet replacement is selected only by an explicit True (B48)."""
    return cfg.land_prescribed_ice_sheet_bulk_sensible is True


def prescribed_land_errors(cfg) -> list[str]:
    """validate_strict errors of the prescribed-land selection ([] = valid).
    Static, path-free predicates only (as for the other surface-data paths):
    the climatology file and the ice-sheet option's surfdata_path are checked
    when the driver reads them."""
    mode = cfg.land_prescribed_channels
    errs: list[str] = []
    if mode not in LAND_PRESCRIBED_CHANNELS:
        return [f"land_prescribed_channels={mode!r}; expected one of "
                f"{LAND_PRESCRIBED_CHANNELS}"]
    sheet = resolve_land_prescribed_ice_sheet_bulk_sensible(cfg)
    if not (math.isfinite(cfg.land_prescribed_ice_sheet_z0_m)
            and cfg.land_prescribed_ice_sheet_z0_m > 0.0):
        errs.append(
            "land_prescribed_ice_sheet_z0_m must be a positive roughness "
            f"length [m]; got {cfg.land_prescribed_ice_sheet_z0_m!r}")
    if not isinstance(cfg.land_prescribed_z0m_from_file, bool):
        errs.append("land_prescribed_z0m_from_file must be a bool, got "
                    f"{cfg.land_prescribed_z0m_from_file!r}")
    elif cfg.land_prescribed_z0m_from_file and mode not in ("ts_lh", "ts_fluxes"):
        errs.append(
            "land_prescribed_z0m_from_file=True needs prescribed land fluxes "
            "(land_prescribed_channels 'ts_lh' or 'ts_fluxes', the land "
            f"hand-off the land stress is blended into); got {mode!r}")
    if mode == "off":
        if cfg.land_prescribed_flux_file:
            errs.append(
                "land_prescribed_flux_file is set but land_prescribed_channels"
                "='off': the file would be silently unread; select a mode")
        if sheet:
            errs.append(
                "land_prescribed_ice_sheet_bulk_sensible=True needs prescribed "
                "land (land_prescribed_channels='ts_fluxes')")
        return errs
    if mode == "ts" and cfg.land_beta is None:
        errs.append("prescribed land ts needs an explicit land_beta")
    if (cfg.land_prescribed_z0_m is None
            or not math.isfinite(cfg.land_prescribed_z0_m)
            or cfg.land_prescribed_z0_m <= 0.0):
        errs.append("prescribed land needs explicit positive land_prescribed_z0_m [m]")
    if (not math.isfinite(cfg.land_prescribed_phase_width_K)
            or cfg.land_prescribed_phase_width_K < 0.0):
        errs.append("prescribed land phase width must be finite and nonnegative [K]")
    if cfg.radiation == "none":
        errs.append("prescribed land needs radiation and an SST anchor")
    if cfg.radiation == "ecrad_ifs":
        errs.append(
            "prescribed land refuses radiation='ecrad_ifs': it updates the "
            "surface fluxes between full radiation calls, and the external "
            "land energy account has no land share of those updates")
    if mode == "ts_lh" and cfg.ocean_flux_on_ocean_surface is True:
        errs.append("prescribed land latent-only mode refuses T_sfc_ocean (B55)")
    if not cfg.land_prescribed_flux_file:
        errs.append(f"land_prescribed_channels={mode!r} needs "
                    "land_prescribed_flux_file")
    if (normalize_grid_type(cfg.grid.grid_type) != "mpas"
            or cfg.dycore.discretization != "mpas"
            or bool(cfg.dycore.column_lane)):
        errs.append(
            "prescribed land runs on the MPAS lane only (grid mpas, "
            f"discretization mpas); got grid_type={cfg.grid.grid_type!r}, "
            f"discretization={cfg.dycore.discretization!r}, "
            f"column_lane={cfg.dycore.column_lane!r}")
    if cfg.use_multilayer_land or cfg.slab_land_active:
        errs.append(
            "prescribed land replaces the land model: set "
            "use_multilayer_land=False and slab_land_active=False")
    if cfg.land_beta_soil:
        errs.append("prescribed land with land_beta_soil=True: there is no "
                    "soil to derive beta_soil from")
    if not cfg.land_mask_path and cfg.topography in ("", "flat"):
        errs.append("prescribed land needs a land fraction to blend over "
                    "(land_mask_path or a topography file)")
    if mode != "off":
        from legoesm.atmosphere.physics.turbulence.integration import (
            schemes_accepting_surface_flux,
        )
        if cfg.turbulence not in schemes_accepting_surface_flux():
            errs.append(
                f"land_prescribed_channels={mode!r} hands the boundary layer "
                f"the file's fluxes, but turbulence={cfg.turbulence!r} takes "
                f"no injected surface flux ({schemes_accepting_surface_flux()} "
                "do)")
    if sheet:
        if mode != "ts_fluxes":
            errs.append(
                "land_prescribed_ice_sheet_bulk_sensible=True replaces the "
                "FILE's sensible heat, which only land_prescribed_channels="
                f"'ts_fluxes' hands over (got {mode!r})")
    return errs


def ocean_flux_surface_eligibility(cfg) -> tuple[bool, str]:
    """Is ``ocean_flux_on_ocean_surface=True`` live in ``cfg``?
    ``(eligible, reason_if_not)``: the land-flux handoff, an SST anchor
    (radiation != 'none') and the land model's stress over land."""
    _ok, _why = land_flux_handoff_eligibility(cfg)
    if not _ok:
        return False, f"{_why}; it would be silently inert"
    if cfg.radiation == "none":
        return False, ("radiation='none' builds no SST anchor (the ocean "
                       "surface it needs); it would be silently inert")
    if not resolve_land_stress_from_land(cfg):
        # The bulk stress covers the whole cell unless the land's own stress
        # replaces it over land; evaluated on the OCEAN surface it would then
        # misstate the land share's stability.
        return False, ("it needs the land model's stress over the land "
                       "fraction (land_stress_from_land unset or true, "
                       "eligible); otherwise the ocean-surface stress covers "
                       "the land too")
    return True, ""


def resolve_ocean_flux_on_ocean_surface(cfg) -> bool:
    """The resolved tri-state ``ocean_flux_on_ocean_surface``:
    None (auto) -> on exactly where eligible; True/False as given."""
    if cfg.ocean_flux_on_ocean_surface is None:
        return ocean_flux_surface_eligibility(cfg)[0]
    return bool(cfg.ocean_flux_on_ocean_surface)


def sea_ice_flux_split_eligibility(cfg) -> tuple[bool, str]:
    """Is ``sea_ice_flux_split=True`` live in ``cfg``?
    ``(eligible, reason_if_not)``: the non-land fluxes on the ocean/ice
    surface (the anchor the split replaces) and the prognostic ice skin it
    drives (off on a coupled driver, whose sea-ice model owns the ice)."""
    if not resolve_ocean_flux_on_ocean_surface(cfg):
        _why = ("ocean_flux_on_ocean_surface is off"
                if cfg.ocean_flux_on_ocean_surface is False
                else ocean_flux_surface_eligibility(cfg)[1])
        return False, ("the non-land fluxes are not on the ocean/ice surface "
                       f"({_why})")
    if cfg.ice_skin_prognostic is False:
        return False, ("ice_skin_prognostic is off (the split charges the "
                       "prognostic ice skin)")
    return True, ""


def resolve_sea_ice_flux_split(cfg) -> bool:
    """The resolved tri-state ``sea_ice_flux_split``:
    None (auto) -> on exactly where eligible; True/False as given."""
    if cfg.sea_ice_flux_split is None:
        return sea_ice_flux_split_eligibility(cfg)[0]
    return bool(cfg.sea_ice_flux_split)


def resolve_land_stress_from_land(cfg) -> bool:
    """The resolved value of the tri-state ``land_stress_from_land``:
    None (auto) -> on exactly where eligible; True/False as given."""
    if cfg.land_stress_from_land is None:
        return land_stress_eligibility(cfg)[0]
    return bool(cfg.land_stress_from_land)
