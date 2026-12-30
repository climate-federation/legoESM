"""Model integration bridge for turbulence.

Provides `make_turbulence_physics()`, a factory that returns a physics
function matching each dynamical core's `step_with_physics` signature.

Key difference from radiation/convection: turbulence produces momentum
tendencies (du_dt, dv_dt) that are nonzero. For the spectral PE dycore,
these must be projected to spectral vorticity/divergence tendencies.

Supported model types:
- "hydrostatic"  : PrimitiveEquationModel (sigma coordinates)
- "nonhydrostatic": CompressibleEulerModel (z* coordinates)
- "spectral_pe"  : SpectralPEModel (Gaussian grid + sigma coordinates)
"""

from __future__ import annotations

import functools
import inspect
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    spectral_pe_to_grid,
)
from legoesm.atmosphere.physics._shared import (
    diagnose_grid_w_from_omega,
    falling_rain_heating,
    ke_dissipation_heating,
    mpas_midpoint_work_heating,
)
from legoesm.atmosphere.physics.clouds.cloud_fraction import cam_chem_tropopause_level
from legoesm.atmosphere.physics.convection.integration import (
    diagnose_omega_columns_hydrostatic,
    land_fraction_for_columns,
)
from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
    cam6_detrain_condensate,
)
from legoesm.atmosphere.physics.gravity_wave_drag.ifs_sso import sugwd_levels
from legoesm.atmosphere.physics.gradient import (
    apply_kernel_backward,
    apply_stop_site,
    require_default_gradient,
    require_factory_scope,
    require_gradient_targets,
)
from legoesm.atmosphere.physics.physics_state import (
    SFC_T_OVERRIDE_VALID_MIN,
)
from legoesm.atmosphere.physics.thermodynamics import (
    pressure_from_eos,
    reconstruct_half_level_pressure_hydrostatic,
    sanitize_theta_rho,
)
from legoesm.atmosphere.physics.turbulence import clubb as clubb_mod
from legoesm.atmosphere.physics.turbulence.clubb import (
    MIXED_HYDROMETEORS,
    CLUBBConfig,
    hydrometeor_mixing_form,
    init_clubb_moments,
    pack_clubb_moments,
)
from legoesm.atmosphere.physics.turbulence.clubb_lite import clubb_lite_turbulence
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.dew_limiter import dew_limit_increase
from legoesm.atmosphere.physics.turbulence.edmf import edmf_turbulence
from legoesm.atmosphere.physics.turbulence.holtslag_boville import (
    cam_pblintd_height,
    holtslag_boville_turbulence,
)
from legoesm.atmosphere.physics.turbulence.ifs_vdf import IFSVDFLaneConfig, ifs_vdf_turbulence
from legoesm.atmosphere.physics.turbulence import icon_turb
from legoesm.atmosphere.physics.turbulence.icon_turb import (
    ICON_TURB_KINEMATICS,
    IconTurbColumn,
    IconTurbInitialization,
    IconTurbLaneConfig,
    icon_turb_reference_indices,
    icon_turb_surface,
    icon_turb_turbulence,
    require_icon_turb_carry,
)
from legoesm.atmosphere.physics.turbulence.icon_tmx import IconTmxLaneConfig, icon_tmx_turbulence
from legoesm.atmosphere.physics.turbulence.icon_vdiff import (
    IconVdiffLaneConfig,
    icon_vdiff_tiles,
    check_icon_vdiff_carry,
    icon_vdiff_turbulence,
)
from legoesm.atmosphere.physics.turbulence.louis import louis_turbulence
from legoesm.atmosphere.physics.turbulence.mynn_wrf_adapter import N_CARRY as _MYNN_N_CARRY
from legoesm.atmosphere.physics.turbulence.mynn_wrf_adapter import (
    cold_start_carry as _mynn_cold_start_carry,
)
from legoesm.atmosphere.physics.turbulence.mynn_wrf_adapter import mynn_wrf_turbulence
from legoesm.atmosphere.physics.turbulence.smagorinsky import smagorinsky_turbulence
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    bottom_layer_surface_kick,
    handback_into_surface_flux,
    implicit_bulk_surface_fluxes,
    land_stress_into_surface_flux,
    land_tile_surface_cfg,
    prescribed_into_surface_flux,
    surface_fluxes_at_lowest_level,
)
from legoesm.atmosphere.physics.turbulence.tke import tke_turbulence
from legoesm.atmosphere.physics.turbulence.ysu import SFCLAY_FIELDS, ysu_turbulence
from legoesm.core.bulk_flux import (
    beta_limited_surface_humidity, cesm_surface_humidity, ocean_surface_q_sat)
from legoesm.core.field import Field
from legoesm.core.operators_voronoi import cell_to_edge_avg_3d, divergence_cell_3d
from legoesm.core.state import (
    HOST_OMEGA_FORCING_KEY,
    HydrostaticState,
    HydrostaticTendencies,
    NonHydrostaticState,
    NonHydrostaticTendencies,
)
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.gaussian import (
    sh_analysis_3d,
    vordiv_from_uv_exact_3d,
)
from legoesm.grids.horizontal_kinematics import horizontal_deformation_divergence
from legoesm.grids.latlon import LatLonGrid
from legoesm.grids.vertical import (
    HeightCoordinate,
    HybridSigmaPressureCoordinate,
    SigmaCoordinate,
    TerrainMetric,
    compute_mass_flux_from_cumsum,
    compute_omega_hybrid,
    compute_pressure_velocity,
    compute_sigma_dot_from_cumsum,
)
from legoesm.grids.voronoi import (
    VoronoiMesh,
    cell_vector_to_edge_normal,
    reconstruct_cell_velocity,
)
from legoesm.thermo import (
    charged_latent_heat,
    latent_heat_sublimation,
    mixing_ratio_to_specific_humidity,
    prescribed_land_frozen_fraction,
    prescribed_land_latent_heat,
    saturation_specific_humidity,
    saturation_specific_humidity_ice,
)

from legoesm import constants


class TurbulenceSchemeTraits(NamedTuple):
    """Static carry-plumbing traits for a turbulence scheme.

    Single source of truth for "which schemes carry a prognostic
    energy field, and in which ``PhysicsState`` slot" — consumed by
    ``init_physics_state`` (seeding), the combined-physics dispatcher,
    the driver physics pipeline, and the driver's stateful-physics
    guard, so the four call paths cannot drift (issue #405: the guard
    originally omitted ``clubb_lite`` because the set was re-derived
    by hand).

    Attributes
    ----------
    carries_energy : bool
        True when the scheme threads a prognostic turbulent-energy
        carry between steps (kernel takes the energy array as its 5th
        positional argument and returns ``(TurbulenceOutput, energy_new)``).
    energy_field : str or None
        ``PhysicsState`` field holding the carry: ``"tke"`` for the
        MY-2.5 family (tke / clubb_lite / edmf), ``"qke"`` for
        MYNN-2.5 (``q² = 2·TKE`` — distinct slot so a restart-time
        scheme switch cannot feed the wrong moment as energy).
        ``None`` for diagnostic schemes.
    """
    carries_energy: bool
    energy_field: str | None


# Sea-water saturation reduction of q_sat (coupler.py uses the same value).
_Q_SAT_SALINE_FACTOR = constants.q_sat_saline_fraction

_ENERGY_FIELD_BY_SCHEME = {
    "tke": "tke",
    "clubb_lite": "tke",
    "clubb": "tke",
    "edmf": "tke",
    "mynn25": "qke",
    # WRF surface-layer state carried by YSU (sfclayrev ust/mol/znt/hfx/qfx +
    # YSU pblh), shape (ncol, 6), not an energy profile (R4 vote J3).
    "ysu": "sfclay",
    "icon_turb": "icon_turb_state",
    "icon_vdiff": "icon_vdiff_state",
}


def mpas_flux_form_continuity(state, mesh, sigma_coord):
    """``(omega, dp_s_dt)`` of an MPAS state from the dycore's FLUX-FORM
    continuity, ``div(u dp_edge)`` with ``dp_edge`` the edge average of the
    cell layer thickness (primitive_eq_mpas step 4; the advective
    ``div(u) dp`` differs wherever grad p_s != 0), closed by the shared
    blocks of ``legoesm.grids.vertical``.  omega [Pa/s, (nCells, nlev)]."""
    p_s = state.p_s.data
    nlev = state.T.data.shape[-1]
    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    if _hybrid:
        # the edge average of the cell layer thickness, as the dycore's hybrid branch
        p_half = sigma_coord.pressure_at_half(p_s).reshape(p_s.shape[0], nlev + 1)
        dp_edge = cell_to_edge_avg_3d(p_half[:, 1:] - p_half[:, :-1], mesh)
    else:
        # p_s_edge * dsigma, as the dycore's sigma branch
        edge_ps = cell_to_edge_avg_3d(p_s[:, None], mesh)[:, 0]
        coord = sigma_coord._replace(dsigma=sigma_coord.dsigma.astype(p_s.dtype))
        dp_edge = coord.layer_thickness_dp(edge_ps)
    cum = jnp.cumsum(divergence_cell_3d(state.u.data * dp_edge, mesh), axis=-1)
    D = cum[..., -1:]
    if _hybrid:
        dps = -D[..., 0] / sigma_coord.B_range
        return compute_omega_hybrid(compute_mass_flux_from_cumsum(cum, D, sigma_coord),
                                    p_s, dps, sigma_coord), dps
    if isinstance(sigma_coord, SigmaCoordinate):
        dps = -D[..., 0] / (1.0 - sigma_coord.sigma_half[0])
        sd = compute_sigma_dot_from_cumsum(cum, D, p_s, sigma_coord)
        return compute_pressure_velocity(sd, p_s, dps, sigma_coord), dps
    raise ValueError(f"no hydrostatic continuity for {type(sigma_coord).__name__}")


def mpas_host_omega(state, mesh, sigma_coord):
    """Large-scale pressure velocity Dp/Dt [Pa/s, (nCells, nlev)] of an MPAS state: the
    dycore's own flux-form continuity omega (:func:`mpas_flux_form_continuity`) and the wind
    along the slope of the levels, ``v . grad p = B v . grad p_s``.  CAM6 adds the same part
    before its physics (``compute_vdot_gradp``, FV diag_module.F90:372) and hands CLUBB the sum
    (TurbulenceConfig.host_omega).  Needs an edge mesh: a column model with cell winds must
    supply ``forcing[HOST_OMEGA_FORCING_KEY]`` instead.
    """
    p_s, u = state.p_s.data[:, None], state.u.data
    v_grad_ps = (divergence_cell_3d(cell_to_edge_avg_3d(p_s, mesh) * u, mesh)
                 - p_s * divergence_cell_3d(u, mesh))
    slope = (sigma_coord.B_full if isinstance(sigma_coord, HybridSigmaPressureCoordinate)
             else sigma_coord.sigma_full)
    return mpas_flux_form_continuity(state, mesh, sigma_coord)[0] + slope * v_grad_ps


def turbulence_scheme_traits(scheme_name: str) -> TurbulenceSchemeTraits:
    """Return the static carry traits for *scheme_name*.

    Unknown schemes report ``carries_energy=False`` (mirrors
    ``convection_scheme_traits``); :func:`get_turbulence_fn` is the
    authority that rejects unknown scheme names.
    """
    field = _ENERGY_FIELD_BY_SCHEME.get(scheme_name)
    return TurbulenceSchemeTraits(
        carries_energy=field is not None,
        energy_field=field,
    )


def materialize_sub_config(config: TurbulenceConfig) -> TurbulenceConfig:
    """Return *config* with the ACTIVE scheme's sub-config materialized.

    ``TurbulenceConfig.clubb`` defaults to ``None`` and dispatch substitutes a
    fresh ``CLUBBConfig()`` -- so ``None`` does NOT mean "no config", it means
    "the default one".  Anything reasoning about what the atmosphere will
    actually run has to make that substitution the same way, or it reasons about
    a config the model never uses.

    That gap was a real bug: ``apply_surface_flux_config`` bailed out on the
    ``None`` sub-config, so ``surface_bulk_scheme="coare3"`` was SILENTLY
    IGNORED under ``turbulence="clubb"`` (the run used CLUBB's own default
    constant surface layer), and the air-sea guard could not see the resulting
    split against a COARE3 ocean tile (codex).  Both call sites now route
    through this one function so they cannot drift.

    ``scheme="none"`` keeps ``None``: it genuinely has no sub-config.  Every
    other scheme already carries a materialized sub-config by default.
    """
    if config.scheme == "icon_turb" and config.icon_turb is None:
        return config._replace(icon_turb=IconTurbLaneConfig())
    if config.scheme == "clubb" and config.clubb is None:
        return config._replace(clubb=CLUBBConfig())
    if config.scheme == "ifs_vdf" and config.ifs_vdf is None:
        return config._replace(ifs_vdf=IFSVDFLaneConfig())
    if config.scheme == "icon_vdiff" and config.icon_vdiff is None:
        return config._replace(icon_vdiff=IconVdiffLaneConfig())
    if config.scheme == "icon_tmx" and config.icon_tmx is None:
        return config._replace(icon_tmx=IconTmxLaneConfig())
    return config


def resolved_clubb_config(config: TurbulenceConfig):
    """The ``CLUBBConfig`` dispatch will run, or ``None`` unless
    ``config.scheme == "clubb"``.  Consumers of CLUBB's top (the cam6_clubb
    ice-stratus cut in radiation, MG2 and the CMOR cloud diagnostics) read it
    from here, so they see the same config the closure runs with."""
    return materialize_sub_config(config).clubb if config.scheme == "clubb" else None


def _smagorinsky_condensate_kwargs(scheme_name, tracers, shape) -> dict:
    """``{"q_c": .., "q_i": ..}`` columns for the WRF km_opt=3 Smagorinsky
    buoyancy (its ``qv + qc + qi`` term and ``qc`` moist test), for whichever of
    the two the state carries; other schemes get ``{}``.  A missing species
    stays zero inside the scheme (a declared departure)."""
    if scheme_name != "smagorinsky" or tracers is None:
        return {}
    out = {}
    for name in ("q_c", "q_i"):
        if name in tracers:
            raw = tracers[name]
            out[name] = (raw.data if hasattr(raw, "data") else raw).reshape(shape)
    return out


def get_turbulence_fn(config: TurbulenceConfig):
    """Select the turbulence backend based on config.scheme."""
    if getattr(config, "clubb_mf", False) and config.scheme != "clubb":
        raise ValueError(f"TurbulenceConfig.clubb_mf is CLUBB's mass flux; "
                         f"scheme={config.scheme!r} has no CLUBB closure to force")
    if config.scheme == "smagorinsky":
        return "smagorinsky", smagorinsky_turbulence, config.smagorinsky
    elif config.scheme == "louis":
        return "louis", louis_turbulence, config.louis
    elif config.scheme == "tke":
        return "tke", tke_turbulence, config.tke
    elif config.scheme == "mynn25":
        return "mynn25", mynn_wrf_turbulence, config.mynn25
    elif config.scheme == "clubb_lite":
        return "clubb_lite", clubb_lite_turbulence, config.clubb_lite
    elif config.scheme == "clubb":
        clubb_cfg = materialize_sub_config(config).clubb
        if getattr(clubb_cfg, "prognostic", False):
            fn = clubb_mod.clubb_turbulence_prognostic
            if config.clubb_routec_inversion:
                fn = functools.partial(fn, routec_inversion=True)
            if config.clubb_mf:
                fn = functools.partial(fn, clubb_mf=True)
            return "clubb", fn, clubb_cfg
        if config.clubb_mf:
            raise ValueError("TurbulenceConfig.clubb_mf needs prognostic CLUBB: "
                             "the plume flux is the prognostic closure's thl/rt forcing")
        if config.clubb_routec_inversion:
            raise ValueError("TurbulenceConfig.clubb_routec_inversion needs prognostic "
                             "CLUBB: the diagnostic path has no xm/w'x' solve to constrain")
        return "clubb", clubb_mod.clubb_turbulence, clubb_cfg
    elif config.scheme == "holtslag_boville":
        return "holtslag_boville", holtslag_boville_turbulence, config.holtslag_boville
    elif config.scheme == "ysu":
        return "ysu", ysu_turbulence, config.ysu
    elif config.scheme == "edmf":
        return "edmf", edmf_turbulence, config.edmf
    elif config.scheme == "ifs_vdf":
        return "ifs_vdf", ifs_vdf_turbulence, materialize_sub_config(config).ifs_vdf
    elif config.scheme == "icon_turb":
        return "icon_turb", icon_turb_turbulence, materialize_sub_config(config).icon_turb
    elif config.scheme == "icon_vdiff":
        return "icon_vdiff", icon_vdiff_turbulence, materialize_sub_config(config).icon_vdiff
    elif config.scheme == "icon_tmx":
        return "icon_tmx", icon_tmx_turbulence, materialize_sub_config(config).icon_tmx
    elif config.scheme == "none":
        return "none", None, None
    else:
        raise ValueError(f"Unknown turbulence scheme: {config.scheme!r}")


def kernel_accepts_surface_flux(turb_fn) -> bool:
    """Can this turbulence kernel be HANDED a surface flux instead of computing
    its own?

    The single question the MPAS land-flux hand-over turns on, and deliberately
    NOT the same question as whether the scheme carries prognostic turbulent
    energy: clubb and clubb_lite do both, so keying the decision off the carry
    refuses exactly the schemes best able to use the flux.
    """
    return (turb_fn is not None
            and "surface_flux" in inspect.signature(turb_fn).parameters)


def schemes_accepting_surface_flux() -> tuple[str, ...]:
    """Scheme names whose kernels declare ``surface_flux``, for error text.

    Derived from the same signature scan the guard uses, so the advice cannot
    go stale when a kernel gains or loses the argument.
    """
    names = []
    for name in ("smagorinsky", "louis", "tke", "mynn25", "clubb_lite",
                 "clubb", "holtslag_boville", "ysu", "edmf", "ifs_vdf", "icon_turb", "icon_vdiff",
                 "icon_tmx"):
        _n, fn, _cfg = get_turbulence_fn(TurbulenceConfig(scheme=name))
        if kernel_accepts_surface_flux(fn):
            names.append(name)
    return tuple(names)


def turbulence_carry_field(scheme_name: str, scheme_config) -> str:
    """PhysicsState field that carries this turbulence scheme's prognostic state.

    ``mynn25`` → ``qke``; prognostic CLUBB (``scheme="clubb"`` with
    ``CLUBBConfig.prognostic=True``) → ``clubb_moments`` (the packed
    CLUBBMomentState); every other TKE-carrying scheme → ``tke``. Used by both the
    per-model physics_fn (to READ the carry) and ``combined.py`` (to STORE it),
    so the read/write slots always agree.
    """
    if scheme_name == "mynn25":
        return "qke"
    if scheme_name == "ysu":
        return "sfclay"
    if scheme_name == "icon_turb":
        return "icon_turb_state"
    if scheme_name == "icon_vdiff":
        return "icon_vdiff_state"
    if scheme_name == "clubb" and getattr(scheme_config, "prognostic", False):
        return "clubb_moments"
    return "tke"


def _read_turb_carry(phys_state, carry_field, ncol, nlev, scheme_config, dtype):
    """Read (or freshly seed) the turbulence carry from ``phys_state``.

    Returns the array passed as the carry arg to ``turb_fn`` — ``(ncol, nlev)``
    TKE/qke, or the packed CLUBB moments ``(ncol, 15, nlev+1)`` for prognostic
    CLUBB. Re-seeds when ``phys_state`` is absent or the stored slot has the wrong
    shape (e.g. a minimal placeholder from a non-clubb init / scheme switch)."""
    if carry_field == "icon_turb_state":
        return require_icon_turb_carry(
            getattr(phys_state, "icon_turb_state", None), ncol, nlev)
    if carry_field == "sfclay":
        # No floor reseed for the WRF surface-layer state (vote X5/J3): a
        # missing or wrong-shape carry is a caller that dropped it.
        stored = getattr(phys_state, "sfclay", None) if phys_state else None
        want = (ncol, len(SFCLAY_FIELDS))
        if stored is None or tuple(stored.shape) != want:
            raise ValueError(
                f"turbulence=ysu needs PhysicsState.sfclay of shape {want} (the "
                "WRF surface-layer carry); got "
                f"{None if stored is None else tuple(stored.shape)}. Seed it with "
                "init_physics_state for turbulence=ysu and thread the physics state.")
        return stored
    if carry_field == "clubb_moments":
        expected = (ncol, 15, nlev + 1)
        stored = getattr(phys_state, "clubb_moments", None) if phys_state else None
        if stored is not None and stored.shape == expected:
            return stored
        if stored is not None:
            # A wrong-shape carry (e.g. the minimal (ncol,1,1) placeholder) means
            # PhysicsState was NOT initialised for prognostic CLUBB. Fail fast at
            # trace time rather than silently RESIZE the carry inside the JIT step
            # (which would recompile next step) or silently re-seed the moments.
            raise ValueError(
                f"prognostic CLUBB expects PhysicsState.clubb_moments of shape "
                f"{expected}, got {tuple(stored.shape)} — call init_physics_state "
                f"with TurbulenceConfig(scheme='clubb', clubb=CLUBBConfig("
                f"prognostic=True)) so the carry is seeded at the right shape.")
        # No phys_state at all (a one-off, non-looped physics_fn call): seed fresh.
        return pack_clubb_moments(
            init_clubb_moments(ncol, nlev, scheme_config, dtype=dtype))
    if carry_field == "qke":
        # WRF MYNN-EDMF: packed (qke, qsq, el) (vote N1).  Never re-seeded
        # here: a wrong shape (e.g. the removed surrogate's (ncol, nlev) qke)
        # is refused by the adapter, a missing carry by this read.
        if phys_state is None or getattr(phys_state, "qke", None) is None:
            raise ValueError(
                "turbulence='mynn25' carries (qke, qsq, el) in PhysicsState.qke; "
                "seed it with init_physics_state")
        return phys_state.qke
    floor = jnp.full((ncol, nlev), scheme_config.tke_min, dtype=dtype)
    if phys_state is None:
        return floor
    carry = getattr(phys_state, carry_field)
    return carry if carry.shape == (ncol, nlev) else floor


def mynn_lane_kwargs(state, grid, sigma_coord, phys_state, T_col, p_full_col,
                     q_v_col, ncol, initflag, *, voronoi=False):
    """The WRF MYNN-EDMF inputs a hydrostatic bridge adds (votes M1, M5,
    M6, M10, N14): resolved ``w`` from the SCM's prescribed ``dyn_w_ls`` or
    from full sigma-continuity omega; ``q_c`` (required) and ``q_i`` (None
    without an ice tracer); the cell area (``grid.grid_area``, required);
    the land fraction (convection's ``land_fraction_for_columns``, None =
    water); the static ``initflag``.  Refuses what it cannot form."""

    nlev = T_col.shape[1]
    tr = state.tracers or {}

    def _col(name):
        if name not in tr:
            return None
        x = tr[name]
        return getattr(x, "data", x).reshape(ncol, nlev)

    if "q_v" not in tr:
        raise ValueError(
            "turbulence='mynn25' (WRF MYNN-EDMF) returns a vapour tendency "
            "paired with its cloud-water one; this state carries no q_v "
            "tracer to route it to")
    q_c = _col("q_c")
    if q_c is None:
        raise ValueError(
            "turbulence='mynn25' (WRF MYNN-EDMF) returns a cloud-water "
            "tendency; this state carries no q_c tracer to route it to")
    w_ls = getattr(phys_state, "dyn_w_ls", None)
    if w_ls is not None:
        w = jnp.reshape(w_ls, (ncol, nlev))
    else:
        if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
            raise ValueError(
                "turbulence='mynn25' needs w, diagnosed by PURE-sigma "
                "continuity; a hybrid coordinate would get a wrong omega")
        omega = diagnose_omega_columns_hydrostatic(
            state.u.data, None if state.v is None else state.v.data,
            state.p_s.data, grid, sigma_coord, ncol, nlev,
            voronoi=voronoi, full_continuity=True)
        if omega is None:
            raise ValueError(
                "turbulence='mynn25' needs the resolved vertical velocity, "
                "which this bridge diagnoses only on the cubed-sphere, "
                "lat-lon and MPAS grids (or from the SCM's dyn_w_ls)")
        w = diagnose_grid_w_from_omega(omega, T_col, p_full_col, q_v_col)
    area = getattr(grid, "grid_area", None)
    if area is None:
        raise ValueError(
            "turbulence='mynn25' needs the grid-cell area (WRF dx = "
            "sqrt(area)); this grid declares no grid_area")
    return dict(w=w.astype(T_col.dtype), q_c=q_c, q_i=_col("q_i"),
                cell_area=jnp.reshape(jnp.asarray(area), (ncol,)),
                land_frac=land_fraction_for_columns(grid, ncol),
                initflag=initflag)


def _check_mynn_initflag(scheme_name, mynn_initflag):
    """Vote N4: a mynn25 build must be told, statically, whether it is the
    cold-start step; any other scheme must not be given the flag."""
    if scheme_name == "mynn25":
        if not isinstance(mynn_initflag, bool):
            raise ValueError(
                "turbulence='mynn25' needs mynn_initflag=True (the run's "
                "cold-start step) or False (every later step) at build time; "
                f"got {mynn_initflag!r}")
    elif mynn_initflag is not None:
        raise ValueError(
            f"mynn_initflag is the mynn25 cold-start switch; turbulence="
            f"{scheme_name!r} would ignore it")


def _clubb_mf_kwargs(turbulence_config, phys_state, ncol):
    """``{"mf_pblh": carried PBL height (ncol,)}`` when CLUBB-MF is on, else ``{}``.

    CAM's MF reads ``pblh_pbuf``, the PBL height the host diagnosed after the
    previous step's CLUBB; here ``PhysicsState.pblh``.  None (no carry yet)
    leaves clubb_step on CAM's cold-start 0.  Static on the config.
    """
    if not getattr(turbulence_config, "clubb_mf", False):
        return {}
    pblh = getattr(phys_state, "pblh", None) if phys_state is not None else None
    return {"mf_pblh": None if pblh is None else jnp.reshape(pblh, (ncol,))}


def _hydrometeor_mixing_kwargs(carry_field, config, tracers, shape):
    """``{"hydrometeors": {name: (ncol, nlev)}}`` for prognostic CLUBB with
    ``hydrometeor_mixing`` on (whatever of MIXED_HYDROMETEORS the host carries),
    else ``{}``.  Static on the config."""
    if carry_field != "clubb_moments" or hydrometeor_mixing_form(config) == "off":
        return {}
    return {"hydrometeors": {
        n: jnp.asarray(getattr(tracers[n], "data", tracers[n])).reshape(shape)
        for n in MIXED_HYDROMETEORS if n in (tracers or {})}}


def _prognostic_clubb_lat_kwargs(carry_field, lat_fn):
    """``{"lat": lat_fn()}`` [rad, (ncol,)] for prognostic CLUBB, else ``{}``.

    Prognostic CLUBB locates CAM's chemistry tropopause (its ``clubbtop``),
    whose polar rule and fallback need the column latitudes; it raises when
    they are missing.  ``lat_fn`` is only called for that scheme, so other
    kernels (which do not accept the kwarg) and grids stay untouched.  A
    static build-time decision on ``carry_field``, never on array values.
    """
    if carry_field != "clubb_moments":
        return {}
    return {"lat": lat_fn()}


from legoesm.atmosphere.physics._shared import (
    compute_heights_from_sigma as _compute_heights_from_sigma,
    layer_mass_density as _layer_mass_density,
    require_height_form as _require_height_form,
    compute_rho as _compute_rho,
    exner_function as _exner_function,
)


def _ysu_lane_kwargs(carry_field, ncol, *, land_fraction=None, cell_area=None):
    """``{"land_fraction": ..., "cell_area": ...}`` (ncol,) for turbulence=ysu
    (the WRF surface layer's xland and grid spacing, from what the lane owns;
    votes X7/X13/J5), else ``{}``.  ``None`` entries are dropped so the kernel
    requires the explicit YSUConfig fields instead (and raises when unset)."""
    if carry_field != "sfclay":
        return {}
    kw = {"land_fraction": land_fraction, "cell_area": cell_area}
    return {k: jnp.reshape(jnp.asarray(v), (ncol,)) for k, v in kw.items()
            if v is not None}


def _ifs_vdf_lane_kwargs(scheme_name, tracers, phys_state, mesh, ncol, nlev, land_fraction,
                         sigma_coord=None, sso_config=None):
    """turbulence=ifs_vdf lane inputs (vote 9 G1/G9, vote 11 G12), else ``{}``:
    cloud liquid/ice, the lagged total radiative heating, the filtered-orography
    std (``mesh.subgrid_topo_filt_stddev``), the land fraction, the Lott-Miller
    SSO fields (``mesh.sso``) and the SUGWD levels of the run's vertical
    coordinate.  An absent one is passed as ``None`` and refused by the kernel."""
    if scheme_name != "ifs_vdf":
        return {}
    if tracers is None or "q_v" not in tracers:
        # the bridge would substitute zero vapour and drop its tendency (vote 13 G24)
        raise ValueError("turbulence=ifs_vdf needs the q_v tracer; this state carries none.")

    def col(x, shape):
        if x is None:
            return None
        return jnp.reshape(jnp.asarray(x.data if hasattr(x, "data") else x), shape)

    trc = tracers or {}
    return {"q_c": col(trc.get("q_c"), (ncol, nlev)), "q_i": col(trc.get("q_i"), (ncol, nlev)),
            "rad_heating": col(getattr(phys_state, "rad_heating", None), (ncol, nlev)),
            "sigflt": col(getattr(mesh, "subgrid_topo_filt_stddev", None), (ncol,)),
            "land_fraction": col(land_fraction, (ncol,)),
            "sso": getattr(mesh, "sso", None),
            "sso_levels": (None if sigma_coord is None
                           else ifs_sso_reference_levels(sigma_coord, sso_config))}


def ifs_sso_reference_levels(sigma_coord, sso_config):
    """SUGWD levels (NKTOPG, NGWDTOP, NGWDLIM) of the run's vertical coordinate,
    with STPRE = A + B * p_atm_std at the half-level midpoints (vote 2026-12-05
    V4a).  The coordinate must be concrete (a static model attribute)."""
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        vah = np.asarray(sigma_coord.A_half, np.float64) * float(sigma_coord.p_ref)
        vbh = np.asarray(sigma_coord.B_half, np.float64)
    else:
        vbh = np.asarray(sigma_coord.sigma_half, np.float64)
        vah = np.zeros_like(vbh)
    stpre = 0.5 * (vah[:-1] + vah[1:]) + 0.5 * (vbh[:-1] + vbh[1:]) * constants.p_atm_std
    return sugwd_levels(vah, vbh, stpre, sso_config)


def _resolve_T_sfc(T_col, phys_state):
    """Pick the surface temperature seen by the bulk-flux call.

    Default convention (preserved bit-for-bit by 3-D runs): ``T_sfc ==
    T_col[:, -1]`` — the lowest air temperature stands in for the
    surface skin temperature.  The SCM driver may override this on a
    per-column basis by writing ``phys_state.surface_T_sfc_override``;
    the override uses the finite ``NO_SFC_T_OVERRIDE`` sentinel (a large
    negative value below any physical surface temperature) for "fall
    back" — keeping the state finite (#911).  Legacy checkpoints written
    with the old ``NaN`` sentinel still resolve to the fallback here
    (``NaN > min`` is False), so restarts stay backward-compatible.

    This is what gives ``SCMForcing(prescribe="T_s")`` a non-zero
    bulk-flux gradient when paired with a turbulence scheme: anchoring
    only ``T[..., -1]`` to the prescribed value would collapse
    ``T_sfc − T[..., -1]`` to zero and silently suppress the sensible
    heat flux (Phase B codex iter-1 high finding).
    """
    fallback = T_col[:, -1]
    if phys_state is None:
        return fallback
    override = getattr(phys_state, "surface_T_sfc_override", None)
    if override is None:
        return fallback
    # A physical override exceeds the threshold; the sentinel (and any legacy
    # NaN) does not -> fall back.  ``NaN > x`` is False, so old checkpoints work.
    return jnp.where(override > SFC_T_OVERRIDE_VALID_MIN, override, fallback)


def fold_prescribed_surface_fluxes(scheme_config, *, shflx_w_m2=None,
                                   lhflx_w_m2=None, tau_x_pa=None,
                                   tau_y_pa=None, evap_kg_m2_s=None):
    """Fold prescribed energetic/stress surface fluxes into a scheme config.

    Writes the given ALREADY-energetic / ALREADY-stress (ncol,) arrays into
    ``scheme_config.surface.prescribed_shflx_w_m2 /
    prescribed_lhflx_w_m2 / prescribed_tau_x_pa / prescribed_tau_y_pa`` so
    the scheme kernel applies them as the diffusion's lower boundary
    condition via ``surface_layer.compute_surface_fluxes`` ->
    ``_apply_prescribed_scalar_fluxes`` (heat replaced, stress replaced and
    ustar rebuilt) — never additionally as a forcing tendency (that would
    count the flux twice).  This is the shared fold behind BOTH the training
    path (``_resolve_prescribed_surface_fluxes``) and the production driver
    path (``PhysicsPipeline.physics_step_no_rad`` folding coupler/ERA5
    per-segment overrides into the kernel config for a single call).

    Parameters
    ----------
    scheme_config : object
        Scheme configuration NamedTuple with a ``surface`` field
        (SurfaceLayerConfig).  Not mutated; a replaced copy is returned.
    shflx_w_m2, lhflx_w_m2 : jnp.ndarray or None
        Prescribed sensible / latent heat flux [W/m^2, positive UP], (ncol,).
        No density conversion is applied.
    tau_x_pa, tau_y_pa : jnp.ndarray or None
        Prescribed surface stress [Pa, ON THE ATMOSPHERE], (ncol,).
        No conversion is applied.

    Returns
    -------
    object
        ``scheme_config`` with ``surface.prescribed_*`` set for every present
        flux; the input object unchanged (identity) when all are None.
    """
    if (shflx_w_m2 is None and lhflx_w_m2 is None
            and tau_x_pa is None and tau_y_pa is None and evap_kg_m2_s is None):
        return scheme_config
    if evap_kg_m2_s is not None and lhflx_w_m2 is None:
        raise ValueError(
            "fold_prescribed_surface_fluxes: a prescribed surface water flux "
            "(evap_kg_m2_s) must come with its latent heat flux (lhflx_w_m2); "
            "the heat consumers (buoyancy, closures, diagnostics) need the "
            "physical flux the tile charged for that water.")
    surface = scheme_config.surface
    if evap_kg_m2_s is not None:
        # Already kg/m2/s (positive up): the tiles' water flux, not re-derived.
        surface = surface._replace(prescribed_evap_kg_m2_s=evap_kg_m2_s)
    if shflx_w_m2 is not None:
        # Already W/m^2 (positive up): no rho conversion.
        surface = surface._replace(prescribed_shflx_w_m2=shflx_w_m2)
    if lhflx_w_m2 is not None:
        # Already W/m^2 (positive up): no rho conversion.
        surface = surface._replace(prescribed_lhflx_w_m2=lhflx_w_m2)
    if tau_x_pa is not None:
        # Already Pa, stress ON THE ATMOSPHERE: no conversion.
        surface = surface._replace(prescribed_tau_x_pa=tau_x_pa)
    if tau_y_pa is not None:
        # Already Pa, stress ON THE ATMOSPHERE: no conversion.
        surface = surface._replace(prescribed_tau_y_pa=tau_y_pa)
    return scheme_config._replace(surface=surface)


def _resolve_prescribed_surface_fluxes(scheme_config, phys_state, rho):
    """Fold prescribed surface fluxes from the physics state into the config.

    Two override families may ride on the physics state:

    * per-step KINEMATIC overrides, ``surface_wth_override`` [K m/s] and
      ``surface_wqv_override`` [kg/kg m/s], converted to energetic fluxes
      with the lowest-level density (``rho_sfc * c_pd * wth`` and
      ``rho_sfc * L_v * wqv``); ``update_physics_state`` RESETS these to
      None each step, so the caller re-injects them per step;
    * window-constant ENERGETIC/STRESS overrides,
      ``surface_shflx_override_w_m2`` / ``surface_lhflx_override_w_m2``
      [W/m^2, positive UP] and ``surface_tau_x_override_pa`` /
      ``surface_tau_y_override_pa`` [Pa, stress ON THE ATMOSPHERE], CARRIED
      unchanged by ``update_physics_state``; the training rollout anchors
      them once per window from ERA5, and NO density conversion is applied.

    ``surface_cd_override`` [-] is the alternative to the stress pair: the
    drag coefficient of the scheme's own constant bulk law, so the stress
    follows the model's wind.  It is refused together with a prescribed stress
    (two momentum boundaries) and under any other bulk law, which would ignore
    it.

    The overrides land in ``scheme_config.surface.prescribed_*`` so the
    scheme kernel applies them as the diffusion's lower boundary condition
    (never additionally as a forcing tendency -- that would count the flux
    twice).  Scalars and momentum are independent; specifying both the
    kinematic and the energetic override of the same scalar flux is a caller
    bug, not a choice to make silently, and raises ValueError.  The final
    write is delegated to :func:`fold_prescribed_surface_fluxes` (the shared
    fold also used by the production driver path).

    Parameters
    ----------
    scheme_config : object
        Scheme configuration NamedTuple with a ``surface`` field
        (SurfaceLayerConfig).
    phys_state : PhysicsState or None
        Threaded physics state carrying the override leaves; None disables
        all overrides.
    rho : jnp.ndarray
        Full-column density (ncol, nlev); only the lowest level is used for
        the kinematic conversions.

    Returns
    -------
    object
        ``scheme_config`` with ``surface.prescribed_*`` set for every
        present override, unchanged when none is present.
    """
    if phys_state is None:
        return scheme_config
    wth = getattr(phys_state, "surface_wth_override", None)
    wqv = getattr(phys_state, "surface_wqv_override", None)
    shf = getattr(phys_state, "surface_shflx_override_w_m2", None)
    lhf = getattr(phys_state, "surface_lhflx_override_w_m2", None)
    evp = getattr(phys_state, "surface_evap_override_kg_m2_s", None)
    tux = getattr(phys_state, "surface_tau_x_override_pa", None)
    tuy = getattr(phys_state, "surface_tau_y_override_pa", None)
    cd = getattr(phys_state, "surface_cd_override", None)
    if cd is not None:
        surface = scheme_config.surface
        if any(t is not None for t in (tux, tuy, surface.prescribed_tau_x_pa,
                                       surface.prescribed_tau_y_pa)):
            raise ValueError(
                "_resolve_prescribed_surface_fluxes: a drag coefficient "
                "(surface_cd_override) and a prescribed surface stress are two "
                "momentum boundaries; give exactly one.")
        if surface.bulk_scheme != "constant":
            raise ValueError(
                "_resolve_prescribed_surface_fluxes: surface_cd_override is the "
                "coefficient of the 'constant' bulk law; bulk_scheme="
                f"{surface.bulk_scheme!r} would ignore it.")
        scheme_config = scheme_config._replace(
            surface=surface._replace(Cd_neutral=cd))
    if (wth is None and wqv is None and shf is None and lhf is None and evp is None
            and tux is None and tuy is None):
        return scheme_config
    rho_sfc = rho[:, -1]
    if wth is not None:
        if shf is not None:
            raise ValueError(
                "_resolve_prescribed_surface_fluxes: the physics state "
                "carries BOTH the kinematic override "
                "'surface_wth_override' and the energetic override "
                "'surface_shflx_override_w_m2' for the sensible heat flux; "
                "prescribe exactly one form (caller bug).")
        # Kinematic [K m/s] -> energetic [W/m^2] with the lowest-level density.
        shf = rho_sfc * constants.c_pd * wth
    if wqv is not None:
        if lhf is not None:
            raise ValueError(
                "_resolve_prescribed_surface_fluxes: the physics state "
                "carries BOTH the kinematic override "
                "'surface_wqv_override' and the energetic override "
                "'surface_lhflx_override_w_m2' for the latent heat flux; "
                "prescribe exactly one form (caller bug).")
        # Kinematic [kg/kg m/s] -> energetic [W/m^2] with the lowest-level
        # density.
        # The kinematic override IS a water flux: hand it over as such.  Its
        # latent heat for the heat consumers is charged at the constant
        # (surface temperature and phase are not in scope on this training
        # path; the training lane prescribes ERA5 kinematic fluxes).
        evp = rho_sfc * wqv
        # kinematic training override, no surface phase in scope
        lhf = rho_sfc * constants.L_v * wqv  # latent-ok: reference energy definition
    # Energetic fluxes / stresses pass through unchanged (no rho conversion)
    # into the shared fold.
    return fold_prescribed_surface_fluxes(
        scheme_config, shflx_w_m2=shf, lhflx_w_m2=lhf, evap_kg_m2_s=evp,
        tau_x_pa=tux, tau_y_pa=tuy)


def _carry_update_with_cloud_fraction(carry_field, carry_val, turb_out):
    """Package a turbulence scheme's carry for combined.py's ``phys_updates``.

    A moist higher-order closure (CLUBB) diagnoses a sub-grid PDF cloud fraction
    (``turb_out.cloud_fraction``, shape ``(ncol, nlev)``).  When present we hand
    back a MULTI-FIELD dict — combined.py's ``isinstance(field_val, dict)``
    branch merges every key into ``PhysicsState`` — so radiation
    (``cloud_scheme="clubb"``) can read ``phys_state.cloud_fraction`` instead of
    the RH-diagnosed grid-scale one.  The scheme's prognostic carry
    (``carry_field`` -> ``carry_val``: tke / qke / clubb_moments) is co-located
    under its own key so it still evolves across the step.

    The diagnosed PBL height ``turb_out.h_pbl`` is always published as
    ``pblh`` (CAM's pbuf ``pblh``, written by clubb_intr.F90:2616): deep
    convection reads it one step lagged for its launch-level bound
    (convect_deep.F90:266).  Schemes with no PDF cloud closure leave
    ``cloud_fraction=None`` and publish only ``pblh`` plus their carry; a PDF
    closure that also returns ``relvar`` (prognostic CLUBB) publishes it next
    to ``cloud_fraction`` for MG2.
    combined.py only merges the dict when ``field_name`` (the registered carry
    field) is not None, which holds for every scheme (turbulence_carry_field
    never returns None).
    """
    # pblh for ZM; the dq_v tendency + surface water flux for WRF Tiedtke
    # (kept only where PhysicsState materialises those slots).
    updates = {"pblh": turb_out.h_pbl, "turb_tendency_qv": turb_out.dq_v_dt,
               "evap_sfc": turb_out.evap_sfc}
    if turb_out.sdss is not None:
        updates["icon_sdss"] = turb_out.sdss
    if turb_out.cloud_fraction is not None:
        updates["cloud_fraction"] = turb_out.cloud_fraction
        if turb_out.relvar is not None:
            updates["relvar"] = turb_out.relvar
    # CAM6 droplet-activation inputs (prognostic CLUBB only; None otherwise).
    if turb_out.wp2_iface is not None:
        updates["clubb_wp2_iface"] = turb_out.wp2_iface
    if turb_out.Kh_iface is not None:
        updates["clubb_kh_iface"] = turb_out.Kh_iface
    if turb_out.mf_cloudfrac is not None:
        updates["mf_cloudfrac"] = turb_out.mf_cloudfrac
        updates["mf_qc"] = turb_out.mf_qc
    if carry_field is not None and carry_val is not None:
        updates[carry_field] = carry_val
    return updates


def make_turbulence_physics(
    turbulence_config: TurbulenceConfig,
    model_type: str = "hydrostatic",
    dt: float = 300.0,  # coeff-ok: default physics timestep [s]
    f_land=None,
    land_beta: float = 1.0,
    *,
    zm_config=None,
    mynn_initflag=None,
    gradient=None,
    cloud_config=None,
    height_form: str = "pressure_thickness",
) -> Callable:
    """Create a physics function for turbulence matching a model's signature.

    Parameters
    ----------
    turbulence_config : TurbulenceConfig
        Turbulence configuration (selects scheme).
    model_type : str
        One of "hydrostatic", "nonhydrostatic", "spectral_pe".
    dt : float
        Model time step [s].
    f_land : array or None
        Static per-cell land fraction in [0, 1] for the MPAS land surface
        boundary. ICON also consumes it on the hydrostatic and spectral
        factories so cold-start and running geography can share one mask.
    land_beta : float
        Land evaporation efficiency in [0, 1] applied on the ``f_land``
        fraction of the surface humidity (MPAS-only, with ``f_land``).
        ``1.0`` (default) keeps the saturated wet surface, byte-identical.
    zm_config : ZhangMcFarlaneConfig or None
        MPAS-only: the ZM config whose detrainment smoothing widths the CLUBB
        bridge uses to book a ``forcing["conv_dlf"]`` hand-off (CAM6
        clubb_intr.F90:2345-2376).  ``None``: a handed ``conv_dlf`` raises.
    mynn_initflag : bool or None
        ``turbulence='mynn25'`` only, and then REQUIRED: ``True`` builds the
        run's cold-start step (WRF MYNN-EDMF ``initflag``, mym_initialize),
        ``False`` every later step.  The loop driver peels the one True step
        (vote M3/N4).  Must be None for every other scheme.
    gradient : PhysicsGradientConfig or None
        Derivative treatment (``PhysicsConfig.gradient``): the prognostic
        CLUBB kernel's backward override and, MPAS only, the
        ``zm_detrain_phase`` stop.  hydrostatic/mpas lanes only.

    Returns
    -------
    Callable
        Physics function with the correct signature for the model.
    """
    if turbulence_config.scheme == "icon_vdiff" and model_type == "nonhydrostatic":
        raise ValueError("icon_vdiff: the nonhydrostatic CD-grid drops PhysicsState "
                         "between stages and steps")
    if turbulence_config.scheme == "icon_tmx" and model_type != "mpas":
        raise ValueError("icon_tmx mixes the native ICON-NH state; only that dycore's column "
                         f"lane (model_type='mpas') runs it, not {model_type!r}")
    # The lever lives on TurbulenceConfig, so any scheme can carry it; only
    # CLUBB's closure implements the exchange. Refuse rather than build a
    # model that silently runs without the liquid exchange that was selected.
    if (getattr(turbulence_config, "liquid_partition", False)
            and turbulence_config.scheme != "clubb"):
        raise ValueError(
            "TurbulenceConfig.liquid_partition is CLUBB's cloud-liquid "
            f"exchange; scheme={turbulence_config.scheme!r} has no closure "
            "liquid to exchange. Use scheme='clubb' or leave it off.")
    if (getattr(turbulence_config, "liquid_partition", False)
            and not getattr(turbulence_config.clubb, "prognostic", False)):
        # The diagnostic CLUBB kernel takes no q_c; without this the lane
        # fails as a TypeError inside the traced column (GLM).
        raise ValueError(
            "TurbulenceConfig.liquid_partition needs prognostic CLUBB "
            "(CLUBBConfig(prognostic=True)); the diagnostic closure does not "
            "advance the total water the exchange partitions.")
    if getattr(turbulence_config, "host_omega", False):
        # The host omega reaches only the prognostic CLUBB kernel, and only
        # the MPAS bridge (GCM and column model) hands it over.
        if (turbulence_config.scheme != "clubb"
                or not getattr(turbulence_config.clubb, "prognostic", False)):
            raise ValueError(
                "TurbulenceConfig.host_omega hands the host pressure velocity "
                "to prognostic CLUBB (CLUBBConfig(prognostic=True)); scheme="
                f"{turbulence_config.scheme!r} would leave it silently inert.")
        if model_type != "mpas":
            raise NotImplementedError(
                "TurbulenceConfig.host_omega is wired on the MPAS turbulence "
                f"lane only; the {model_type!r} lane would leave it inert.")
    if model_type != "mpas" and zm_config is not None:
        raise ValueError(
            "zm_config feeds the MPAS CLUBB bridge's booking of ZM's detrained "
            f"condensate; the {model_type!r} turbulence lane does not book it "
            "(it would be silently inert here).")
    icon_structured = (turbulence_config.scheme == "icon_turb"
                       and model_type in ("hydrostatic", "spectral_pe"))
    if model_type != "mpas" and (land_beta != 1.0
                                 or (f_land is not None and not icon_structured)):
        raise ValueError(
            "f_land/land_beta are the MPAS land surface boundary knobs; the "
            f"{model_type!r} pipeline has its own land tile (they would be "
            "silently inert here). Drop them or use model_type='mpas'."
        )
    if model_type != "mpas":
        _sub = getattr(materialize_sub_config(turbulence_config),
                       turbulence_config.scheme, None)
        _srf = getattr(_sub, "surface", None)
        # z_ref_model_level now reaches EVERY lane: each turbulence kernel
        # calls surface_fluxes_at_lowest_level, which honours it from the
        # config with the level height the kernel already has.  The saline
        # ocean humidity still cannot: it applies to the OCEAN fraction only,
        # and the structured-grid lanes deliberately have no land fraction in
        # the turbulence factory (see the f_land guard above), so applying it
        # would put sea water under the continents.  Raise rather than ignore.
        # The liquid partition hands back a cloud-liquid tendency PAIRED with a
        # vapour tendency that has had that liquid removed. Only the MPAS lane
        # routes it to a tracer today; dropping it on a lane that cannot would
        # destroy exactly that much water every step, silently. Refuse instead.
        # The spectral_pe bridge routes it too, so only this refusal exempts
        # it; the saline refusal below still applies there.
        if model_type != "spectral_pe" and turbulence_config.liquid_partition:
            raise NotImplementedError(
                "TurbulenceConfig.liquid_partition returns a cloud-liquid tendency "
                f"(TurbulenceOutput.dq_c_dt) that the {model_type!r} turbulence "
                "lane does not route to a condensate tracer, so the liquid the "
                "closure removed from vapour would be destroyed. Use "
                "model_type='mpas', or extend this lane to apply dq_c_dt.")
        if _srf is not None and getattr(_srf, "coupler_air", False):
            raise NotImplementedError(
                "SurfaceLayerConfig.coupler_air is wired on the MPAS lane; the "
                f"{model_type!r} turbulence factory would not apply it.")
        if _srf is not None and getattr(_srf, "cam_dew_limiter", False):
            raise NotImplementedError(
                "SurfaceLayerConfig.cam_dew_limiter acts on the MPAS lane's "
                f"land-coupled surface flux; the {model_type!r} turbulence "
                "factory would not apply it.")
        if (_srf is not None and getattr(_srf, "ocean_q_sfc_saline", False)
                and turbulence_config.scheme != "icon_vdiff"):
            raise NotImplementedError(
                "SurfaceLayerConfig.ocean_q_sfc_saline needs a land fraction "
                "to apply the sea-water humidity to the ocean tile only, and "
                f"the {model_type!r} turbulence factory has none (f_land is "
                "the MPAS bridge's knob). Pass surface=...\n"
                "._replace(ocean_q_sfc_saline=False) on this lane, or extend "
                "the lane to carry a land fraction.")
    _require_height_form(height_form, model_type, turbulence_config.scheme,
                         ("clubb", "none"))
    if model_type in ("hydrostatic", "mpas"):
        # the lanes that route mynn25; the others keep their own refusal
        _check_mynn_initflag(turbulence_config.scheme, mynn_initflag)
        if gradient is not None:
            # this factory's own targets only: a CLUBB override needs
            # prognostic CLUBB; the ZM detrainment site is booked only on the
            # MPAS lane with ZM's dlf handed to CLUBB (zm_config given)
            require_factory_scope(gradient, "turbulence")
            _cl = resolved_clubb_config(turbulence_config)
            _prog_clubb = _cl is not None and bool(_cl.prognostic)
            require_gradient_targets(
                gradient, modules={}, kernels={"clubb": _prog_clubb},
                sites={"zm_detrain_phase": (model_type == "mpas" and zm_config is not None
                                            and turbulence_config.scheme == "clubb")})
    else:
        require_default_gradient(gradient, f"the {model_type!r} turbulence lane")
    if model_type == "hydrostatic":
        return _make_hydrostatic_turbulence(turbulence_config, dt,
                                            mynn_initflag, gradient=gradient, f_land=f_land,
                                            cloud_config=cloud_config)
    if model_type == "nonhydrostatic":
        return _make_nonhydrostatic_turbulence(turbulence_config, dt)
    elif model_type == "spectral_pe":
        return _make_spectral_pe_turbulence(
            turbulence_config, dt, f_land=f_land, cloud_config=cloud_config)
    elif model_type == "mpas":
        # UNBLOCKED: ``MPASPrimitiveEquationModel.step`` now (a) carries
        # ``state.tracers`` (q_v advected by the dycore — Phase B) and (b)
        # applies physics OPERATOR-SPLIT once per dt with a ``PhysicsState``
        # carry threaded in/out, so the prognostic TKE field and the q_v
        # diffusion tendency are no longer dropped.  ``_make_mpas_turbulence``
        # (Perot edge→cell reconstruction + column backend + cell→edge
        # projection) is the implementation; it reads the prescribed surface
        # temperature from the per-step ``forcing["T_sfc"]`` (AMIP SST) when
        # supplied, so the surface sensible/latent fluxes are SST-driven.
        _mpas_turb_fn = _make_mpas_turbulence(
            turbulence_config, dt, f_land=f_land, land_beta=land_beta,
            zm_config=zm_config, mynn_initflag=mynn_initflag, gradient=gradient,
            cloud_config=cloud_config, height_form=height_form)
        # Forcing-aware: the combined-physics dispatcher forwards
        # ``forcing["T_sfc"]`` to fns advertising this (mirrors radiation).
        _mpas_turb_fn._wants_forcing = True
        return _mpas_turb_fn
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            f"Choose from 'hydrostatic', 'nonhydrostatic', 'spectral_pe', 'mpas'."
        )


# ===========================================================================
# Hydrostatic PE
# ===========================================================================

def _icon_cloud_liquid(tracers, shape):
    if tracers is None or "q_v" not in tracers or "q_c" not in tracers:
        raise ValueError("ICON turbulence requires atmospheric q_v and q_c tracers")
    qc = tracers["q_c"]
    return getattr(qc, "data", qc).reshape(shape)


def icon_hydrostatic_initial_inputs(turbulence_config, state, grid, coord, dt, *,
                                   T_sfc=None, land_frac=None, forcing=None):
    """Build the C3 input from a hydrostatic host's initial atmospheric state."""
    cfg = materialize_sub_config(turbulence_config).icon_turb
    nlev = state.T.data.shape[-1]
    shape = (-1, nlev)
    temperature = state.T.data.reshape(shape)
    q_c = _icon_cloud_liquid(state.tracers, temperature.shape)
    q_v = state.tracers["q_v"]
    q_v = getattr(q_v, "data", q_v).reshape(shape)
    if state.v is None:
        u, v = reconstruct_cell_velocity(state.u.data, grid)
    else:
        u, v = state.u.data, state.v.data
    p_full = coord.pressure_at_full(state.p_s.data).reshape(shape)
    p_half = coord.pressure_at_half(state.p_s.data).reshape(-1, nlev + 1)
    z_full, z_half = _compute_heights_from_sigma(temperature, p_half, q_v=q_v)
    rho = _compute_rho(temperature, p_full, q_v=q_v)
    layer_mass = jnp.diff(p_half, axis=-1) / constants.g
    if hasattr(coord, "column_z_half"):
        z_full, z_half = coord.column_z_full, coord.column_z_half
        rho, dz = coord.column_rho_dz
        layer_mass = rho * dz
    if T_sfc is None:
        raise ValueError("ICON turbulence cold start requires host surface temperature")
    T_sfc = jnp.broadcast_to(jnp.asarray(T_sfc).reshape(-1), temperature.shape[:1])
    q_sfc = saturation_specific_humidity(T_sfc, state.p_s.data.reshape(-1))
    surface, l_hori = icon_turb_surface(cfg, grid, T_sfc, q_sfc,
                                       land_frac=land_frac, forcing=forcing)
    column = IconTurbColumn(u.reshape(shape), v.reshape(shape), temperature, q_v, q_c,
                           p_full, p_half, z_full, z_half, rho, layer_mass)
    k1500m, _ = icon_turb_reference_indices(coord)
    return IconTurbInitialization(column, surface, l_hori, k1500m, dt)


def _run_icon_turbulence(config, phys_state, *, u, v, temperature, q_v, q_c,
                         p_full, p_half, z_full, z_half, rho, T_sfc, q_sfc,
                         grid, coord, dt, forcing=None, land_frac=None,
                         column_only=False, layer_mass=None, surface_flux=None):
    shape = temperature.shape
    carry = _read_turb_carry(phys_state, "icon_turb_state", *shape, config, temperature.dtype)
    if column_only:
        if forcing is None or forcing.get(ICON_TURB_KINEMATICS) is None:
            raise ValueError(f"ICON turbulence requires forcing[{ICON_TURB_KINEMATICS!r}] "
                             "on the column lane")
        hdef2, hdiv = forcing[ICON_TURB_KINEMATICS]
    else:
        hdef2, hdiv = horizontal_deformation_divergence(u, v, grid)
    if layer_mass is None:
        layer_mass = jnp.diff(p_half, axis=-1) / constants.g
    column = IconTurbColumn(
        u.reshape(shape), v.reshape(shape), temperature, q_v, q_c, p_full, p_half,
        z_full, z_half, rho, layer_mass,
    )
    surface, l_hori = icon_turb_surface(config, grid, T_sfc, q_sfc,
                                       land_frac=land_frac, forcing=forcing)
    return icon_turb.icon_turb_column_step(
        config, column, surface, carry, dt=dt, l_hori=l_hori, coord=coord,
        hdef2=hdef2.reshape(shape), hdiv=hdiv.reshape(shape), surface_flux=surface_flux,
    )


def icon_vdiff_single_surface(u, v, T, q_v, rho, z_low, T_sfc, q_sfc, config):
    """The existing host bulk law with its native ICON boundary conductances."""
    *flux, km, kh, z0 = surface_fluxes_at_lowest_level(
        u, v, T, q_v, T_sfc, q_sfc, rho, config, z_low, return_exchange=True)
    tiles = icon_vdiff_tiles(
        [(jnp.ones_like(T_sfc), T_sfc, q_sfc, (km, kh, z0))], T, q_v, rho)
    return tuple(flux), tiles


def icon_vdiff_surface_humidity(T_sfc, p_sat, p_surface, land_fraction, config):
    """Host fresh-water humidity, with the configured saline ocean share."""
    fresh = saturation_specific_humidity(T_sfc, p_sat)
    if not config.ocean_q_sfc_saline:
        return fresh
    ocean = 1.0 if land_fraction is None else 1.0 - land_fraction
    saline = _Q_SAT_SALINE_FACTOR * mixing_ratio_to_specific_humidity(
        ocean_surface_q_sat(T_sfc, p_surface,
                            thermo_convention=config.thermo_convention,
                            bulk_scheme=config.bulk_scheme))
    return fresh + ocean * (saline - fresh)


def _icon_vdiff_grid_step(
    grid, tracers, phis, phys_state, forcing, cloud_config, config, dt,
    u, v, T, q_v, p_full, p_half, z_full, z_half, rho, T_sfc,
):
    """Structured and SCM bridge for the host's single bulk surface."""
    ncol, nlev = T.shape
    if tracers is None or not {"q_v", "q_c"} <= tracers.keys():
        raise ValueError("icon_vdiff requires host q_v and q_c tracers")

    def tracer(name):
        value = tracers.get(name)
        return None if value is None else jnp.asarray(getattr(value, "data", value)).reshape(T.shape)

    p_s = p_half[:, -1]
    if forcing is not None and forcing.get("T_sfc") is not None:
        T_sfc = jnp.asarray(forcing["T_sfc"]).reshape(ncol)
    land = getattr(grid, "land_frac", None)
    q_sfc = icon_vdiff_surface_humidity(
        T_sfc, p_full[:, -1], p_s,
        None if land is None else jnp.asarray(land).reshape(ncol), config.surface)
    flux, tiles = icon_vdiff_single_surface(
        u[:, -1], v[:, -1], T[:, -1], q_v[:, -1], rho[:, -1],
        z_full[:, -1] - z_half[:, -1], T_sfc, q_sfc, config.surface)
    return icon_vdiff_turbulence(
        u, v, T, q_v, getattr(phys_state, "icon_vdiff_state", None),
        p_full, p_half, z_full, z_half, T_sfc, dt, config,
        surface_flux=flux, tiles=tiles, q_c=tracer("q_c"), q_i=tracer("q_i"),
        phis=jnp.asarray(phis).reshape(ncol),
        coriolis=jnp.broadcast_to(jnp.ravel(grid.grid_coriolis), (ncol,)),
        lat=jnp.asarray(grid.grid_lat).reshape(ncol), cloud_config=cloud_config,
        conv_precip=getattr(phys_state, "conv_precip", None))


def _make_hydrostatic_turbulence(
    turbulence_config: TurbulenceConfig,
    dt: float,
    mynn_initflag=None,
    gradient=None,
    f_land=None,
    cloud_config=None,
) -> Callable:
    """Create turbulence physics_fn for PrimitiveEquationModel.

    Signature: (state, grid, sigma_coord, phys_state=None) -> HydrostaticTendencies

    When *phys_state* (a ``PhysicsState``) is passed, TKE is read from
    ``phys_state.tke`` and the updated TKE is returned as the second
    element of the result tuple.

    Turbulence produces nonzero du_dt, dv_dt (unlike convection/radiation).
    When tracers are available, q_v is read from ``state.tracers["q_v"]``
    and the moisture tendency ``dq_v_dt`` is returned via ``tracer_tendencies``.
    """
    scheme_name, turb_fn, scheme_config = get_turbulence_fn(turbulence_config)
    if scheme_name == "clubb" and scheme_config.prognostic:
        turb_fn = apply_kernel_backward("clubb", turb_fn, gradient)
    needs_tke = turbulence_scheme_traits(scheme_name).carries_energy
    carry_field = turbulence_carry_field(scheme_name, scheme_config)
    _mynn = scheme_name == "mynn25"
    icon_vdiff = scheme_name == "icon_vdiff"

    def physics_fn(
        state: HydrostaticState,
        grid: CubedSphereGrid,
        sigma_coord: SigmaCoordinate,
        phys_state=None,
        forcing=None,
    ):
        tke_out = None
        T = state.T.data          # (6, n, n, nlev)
        u = state.u.data
        v = state.v.data
        p_s = state.p_s.data      # (6, n, n)

        nlev = sigma_coord.n_levels
        shape_3d = T.shape
        shape_2d = p_s.shape

        # Pressure
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        # Reshape to columns
        ncol = p_s.size
        T_col = T.reshape(ncol, nlev)
        u_col = u.reshape(ncol, nlev)
        v_col = v.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)

        # Extract water vapor from tracers if available; else assume dry.
        # Pin all defaulted allocations to the state precision so we never
        # silently promote an x64 zero into a float32 column path (which
        # poisons downstream scan carries with mixed-precision dtypes).
        _state_dtype = T.dtype
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = _qv_data.reshape(ncol, nlev)
        else:
            q_v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)

        dims_3d = state.T.dims if scheme_name == "icon_turb" else ("face", "x", "y", "level")
        dims_2d = state.p_s.dims if scheme_name == "icon_turb" else ("face", "x", "y")

        if turb_fn is None:
            return HydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_turb", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_turb", dims=dims_3d, units="m/s^2"),
                dT_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dT_dt_turb", dims=dims_3d, units="K/s"),
                dp_s_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dp_s_dt_turb", dims=dims_2d, units="Pa/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dphis_dt_turb", dims=dims_2d, units="m^2/s^3"),
            ), tke_out

        # Heights and density.  Use the moist (virtual-temperature)
        # forms when q_v is available so that hydrostatic layer
        # thicknesses and ρ in the diffusion solver are consistent
        # with the actual column moisture (audit 2026-05-12
        # MEDIUM #8 — dry forms drift ~1 % in tropical moist
        # columns and produce inconsistent K · ∂φ/∂z fluxes vs the
        # mass-weighted surface BC).
        z_full, z_half = _compute_heights_from_sigma(T_col, p_half_col, q_v=q_v_col)
        rho = _compute_rho(T_col, p_full_col, q_v=q_v_col)

        # Surface conditions
        if scheme_name == "icon_turb":
            if forcing is None or forcing.get("T_sfc") is None:
                raise ValueError("ICON turbulence requires host forcing['T_sfc']")
            T_sfc = jnp.broadcast_to(jnp.asarray(forcing["T_sfc"]).reshape(-1), (ncol,))
            q_sfc = saturation_specific_humidity(T_sfc, p_s.reshape(ncol))
        else:
            T_sfc = _resolve_T_sfc(T_col, phys_state)
            q_sfc = saturation_specific_humidity(T_sfc, p_full_col[:, -1])
        # A per-step prescribed surface flux (a diurnal cycle the run-constant
        # config scalar cannot carry) enters here; identity without one.
        step_config = _resolve_prescribed_surface_fluxes(
            scheme_config, phys_state, rho)

        if scheme_name == "icon_turb":
            turb_out, tke_out = _run_icon_turbulence(
                step_config, phys_state, u=u, v=v, temperature=T_col, q_v=q_v_col,
                q_c=_icon_cloud_liquid(state.tracers, T_col.shape),
                p_full=p_full_col, p_half=p_half_col, z_full=z_full, z_half=z_half,
                rho=rho, T_sfc=T_sfc, q_sfc=q_sfc, grid=grid, coord=sigma_coord,
                dt=dt, forcing=forcing, land_frac=f_land,
                column_only=not isinstance(grid, (CubedSphereGrid, LatLonGrid)),
            )
        elif icon_vdiff:
            turb_out, tke_out = _icon_vdiff_grid_step(
                grid, state.tracers, state.phis.data, phys_state, forcing,
                cloud_config, step_config, dt, u_col, v_col, T_col, q_v_col,
                p_full_col, p_half_col, z_full, z_half, rho, T_sfc)
        elif needs_tke:
            # Read (or seed) the prognostic carry from PhysicsState — tke/qke, or
            # the packed CLUBB moments (ncol,15,nlev+1) for prognostic clubb.
            tke_in = _read_turb_carry(
                phys_state, carry_field, ncol, nlev, scheme_config, _state_dtype)
            _mynn_kw = ({} if not _mynn else mynn_lane_kwargs(
                state, grid, sigma_coord, phys_state, T_col, p_full_col,
                q_v_col, ncol, mynn_initflag))

            turb_out, tke_new = turb_fn(
                u_col, v_col, T_col, q_v_col, tke_in,
                p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config,
                **_prognostic_clubb_lat_kwargs(
                    carry_field, lambda: jnp.reshape(grid.lat, (ncol,))),
                **_clubb_mf_kwargs(turbulence_config, phys_state, ncol),
                **_mynn_kw,
                **_ysu_lane_kwargs(carry_field, ncol, land_fraction=grid.land_frac,
                                   cell_area=grid.grid_area),
            )
            tke_out = tke_new
        else:
            # No land-flux hand-over on this lane: the structured-grid driver
            # has no forcing channel carrying the surface scheme's own
            # turbulent fluxes, so the scheme computes its own from T_sfc/q_sfc.
            turb_out = turb_fn(
                u_col, v_col, T_col, q_v_col,
                p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config,
                **_smagorinsky_condensate_kwargs(
                    scheme_name, state.tracers, (ncol, nlev)),
            )

        du_dt = turb_out.du_dt.reshape(shape_3d)
        dv_dt = turb_out.dv_dt.reshape(shape_3d)
        dT_dt = turb_out.dT_dt.reshape(shape_3d)

        # Propagate moisture tendency from turbulence backend
        tracer_tends = {
            "q_v": Field(
                data=turb_out.dq_v_dt.reshape(shape_3d),
                name="dq_v_dt_turb",
                dims=dims_3d, units="kg/kg/s",
            ),
        }
        # WRF MYNN-EDMF condensate tendencies (vote N6): q_c always (the
        # lane kwargs refused a state without it), q_i where the state has it.
        for _nm, _dq in (("q_c", turb_out.dq_c_dt),
                         ("q_i", turb_out.dq_i_dt)):
            if (_mynn or icon_vdiff or scheme_name == "icon_turb") and _dq is not None:
                tracer_tends[_nm] = Field(
                    data=_dq.reshape(shape_3d), name=f"d{_nm}_dt_turb",
                    dims=dims_3d, units="kg/kg/s")

        # Surface turbulent fluxes [W/m^2, positive upward -- the schemes' own
        # sign, already the CMOR convention], exported on the tendency exactly
        # as the MPAS path below does.  They were missing HERE, so on the
        # hydrostatic lane the CMOR hfls/hfss feed (and, via evap_sfc, evspsbl)
        # had nothing to read, and a single-column water budget could not see
        # its own evaporation: the SCM-RCE budget measured E = 0.0000 mm/day on
        # a column whose bulk formula gives 1.559 (2026-08-11).  None-guarded,
        # so a scheme without surface fluxes is byte-identical to before.
        _shf_h = getattr(turb_out, "shflx", None)
        _lhf_h = getattr(turb_out, "lhflx", None)
        _evp_h = getattr(turb_out, "evap_sfc", None)
        tendencies = HydrostaticTendencies(
            du_dt=Field(data=du_dt, name="du_dt_turb", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=dv_dt, name="dv_dt_turb", dims=dims_3d, units="m/s^2"),
            dT_dt=Field(data=dT_dt, name="dT_dt_turb", dims=dims_3d, units="K/s"),
            dp_s_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dp_s_dt_turb", dims=dims_2d, units="Pa/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dphis_dt_turb", dims=dims_2d, units="m^2/s^3"),
            tracer_tendencies=tracer_tends,
            shflx_sfc=(None if _shf_h is None else Field(
                data=jnp.asarray(_shf_h).reshape(shape_2d),
                name="shflx_sfc_turb", dims=dims_2d, units="W/m^2")),
            lhflx_sfc=(None if _lhf_h is None else Field(
                data=jnp.asarray(_lhf_h).reshape(shape_2d),
                name="lhflx_sfc_turb", dims=dims_2d, units="W/m^2")),
            evap_sfc=(None if _evp_h is None else Field(
                data=jnp.asarray(_evp_h).reshape(shape_2d),
                name="evap_sfc_turb", dims=dims_2d, units="kg/m^2/s")),
        )
        return tendencies, _carry_update_with_cloud_fraction(
            carry_field, tke_out, turb_out)

    def reset_state():
        return None

    if icon_vdiff:
        physics_fn._wants_forcing = True
    physics_fn.reset_state = reset_state
    if scheme_name == "icon_turb":
        physics_fn._wants_forcing = True
    return physics_fn


# ===========================================================================
# MPAS Voronoi (hydrostatic primitive eqn)
# ===========================================================================

def _held_surface_air(held, sigma_coord, height_form, current):
    """The lowest layer's ``(u, v, T, q_v, rho, z, p, p_s)`` as CESM's coupler has it:
    from ``PhysicsState.surface_air`` of the step before, from ``current`` (u, v, T,
    q_v, p_s) where no step has been; ``rho = p / (R_d T)`` without the vapour
    (camsrfexch.F90 ``cam_out%rho``), ``z`` above the surface [m].  ``T`` is handed so
    that the laws' potential temperature, ``T + g z / c_p``, is CESM's ``cam_out%thbot =
    T p_s^kappa / <p^kappa>``, with FV's mean over the layer in ln p (dp_coupling.F90:366
    ``pic / pkzxy``); it moves by less than 0.01 K."""
    seen = held[:, 2] > 0.0
    u, v, T, q_v, p_s = (jnp.where(seen, held[:, i].astype(c.dtype), c)
                         for i, c in enumerate(current))
    p_half, kappa = sigma_coord.pressure_at_half(p_s)[:, -2:], constants.kappa
    z_full, _ = _compute_heights_from_sigma(T[:, None], p_half, q_v=q_v[:, None], form=height_form)
    z, p = z_full[:, 0], sigma_coord.pressure_at_full(p_s)[:, -1]
    rho = p / (constants.R_d * T)
    top, ground = p_half[:, 0], p_half[:, 1]
    pk_mean = (ground ** kappa - top ** kappa) / (kappa * jnp.log(ground / top))
    T = T * ground ** kappa / pk_mean - constants.g / constants.c_pd * z
    return u, v, T, q_v, rho, z, p, p_s


def _make_mpas_turbulence(
    turbulence_config: TurbulenceConfig,
    dt: float,
    f_land=None,
    land_beta: float = 1.0,
    zm_config=None,
    mynn_initflag=None,
    gradient=None,
    cloud_config=None,
    height_form: str = "pressure_thickness",
) -> Callable:
    """Create turbulence physics_fn for MPASPrimitiveEquationModel.

    Signature: ``(state, mesh, sigma_coord, phys_state=None) -> (HydrostaticTendencies, tke_out)``.

    MPAS stores the prognostic horizontal velocity as the edge-normal
    component ``state.u`` of shape ``(nEdges, nlev)`` with ``state.v is None``.
    Column physics needs cell-centered ``u``/``v`` to compute shear and
    eddy diffusivities.  We use the Perot (2000) area-weighted
    edge→cell reconstruction (:func:`legoesm.grids.voronoi.reconstruct_cell_velocity`)
    to recover ``(u_east, v_north)`` at cells, run the existing
    column turbulence backend, then convert the cell-centered wind
    tendencies back to edge-normal tendencies via
    ``du_normal = du_east * cosθ + dv_north * sinθ`` where θ is
    ``mesh.angleEdge``. Layer-mass weighting makes this the adjoint of
    reconstruction in the native KE metric. Midpoint work replaces the
    cell-wind work in the heat tendency, preserving the backend's energy
    budget (including any pre-existing backend residual).

    Audit 2026-05-12 finding MEDIUM #10.
    """
    scheme_name, turb_fn, scheme_config = get_turbulence_fn(turbulence_config)
    if scheme_name == "clubb" and scheme_config.prognostic:
        turb_fn = apply_kernel_backward("clubb", turb_fn, gradient)
    needs_tke = turbulence_scheme_traits(scheme_name).carries_energy
    carry_field = turbulence_carry_field(scheme_name, scheme_config)
    # Resolved once here from the static kernel, so an unsupported scheme
    # raises with its own name on the first step instead of as a TypeError
    # inside a traced column.
    _accepts_surface_flux = kernel_accepts_surface_flux(turb_fn)
    _coupler_air = bool(getattr(getattr(scheme_config, "surface", None), "coupler_air", False))
    icon_vdiff = scheme_name == "icon_vdiff"
    # The ice tile's bulk law under sea_ice_flux_split (#1320 stage 2), a
    # static selector validated here on the static config.
    _ice_tile_law = getattr(getattr(scheme_config, "surface", None),
                            "sea_ice_tile_law", "ocean")
    if _ice_tile_law not in ("ocean", "tiled", "ice_most", "cice"):
        raise ValueError(
            "Unknown ice-tile bulk-law scheme "
            f"SurfaceLayerConfig.sea_ice_tile_law={_ice_tile_law!r}; "
            "expected one of ('ocean', 'tiled', 'ice_most', 'cice').")
    # Static feature gate (build-time closure constant, not traced): with it off
    # the liquid exchange below is absent from the trace entirely.
    _liquid_partition = (bool(turbulence_config.liquid_partition)
                         and scheme_name == "clubb")
    # Static gate: with it off no omega is computed or traced.
    _host_omega = (bool(getattr(turbulence_config, "host_omega", False))
                   and scheme_name == "clubb")

    def physics_fn(state, mesh, sigma_coord, phys_state=None, forcing=None):

        tke_out = None
        if turb_fn is None:
            # Build zero-tendency in MPAS layout (edge-centric u).
            zero_edges = jnp.zeros_like(state.u.data)
            zero_cells = jnp.zeros_like(state.T.data)
            zero_ps = jnp.zeros_like(state.p_s.data)
            tendencies = HydrostaticTendencies(
                du_dt=state.u.replace(data=zero_edges),
                dv_dt=(None if state.v is None
                       else state.v.replace(data=jnp.zeros_like(state.v.data))),
                dT_dt=state.T.replace(data=zero_cells),
                dp_s_dt=state.p_s.replace(data=zero_ps),
                dphis_dt=state.phis.replace(data=zero_ps),
            )
            return tendencies, tke_out

        u_edge = state.u.data       # (nEdges, nlev)
        T = state.T.data            # (nCells, nlev)
        p_s = state.p_s.data        # (nCells,)
        nlev = sigma_coord.n_levels
        nCells = T.shape[0]

        # Edge -> cell wind reconstruction (Perot 2000); a column model
        # that carries cell winds (state.v present: the FV3 duo view)
        # hands them over directly and gets cell tendencies back.
        _cell_winds = state.v is not None
        if _cell_winds:
            # geographic east/north cell winds, (nCells, nlev) like T: a
            # staggered lane must never land here by carrying a v leaf
            if state.v.data.shape != T.shape or u_edge.shape != T.shape:
                raise ValueError(
                    "column-model winds must be cell fields shaped like T "
                    f"{T.shape}; got u {u_edge.shape}, v {state.v.data.shape}")
            u_cell, v_cell = u_edge, state.v.data
        else:
            u_cell, v_cell = reconstruct_cell_velocity(u_edge, mesh)

        # Pressures
        p_full = sigma_coord.pressure_at_full(p_s)  # (nCells, nlev)
        p_half = sigma_coord.pressure_at_half(p_s)  # (nCells, nlev+1)

        # Column-format inputs (already 1D × nlev, so reshape is a no-op).
        T_col = T.reshape(nCells, nlev)
        u_col = u_cell.reshape(nCells, nlev)
        v_col = v_cell.reshape(nCells, nlev)
        p_full_col = p_full.reshape(nCells, nlev)
        p_half_col = p_half.reshape(nCells, nlev + 1)

        _state_dtype = T.dtype
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = _qv_data.reshape(nCells, nlev)
        else:
            q_v_col = jnp.zeros((nCells, nlev), dtype=_state_dtype)

        # Host cloud liquid, for the CLUBB liquid partition only.  Absent the
        # lever this stays None and nothing below it is traced.  The tracer must
        # EXIST: with the lever on, a missing q_c would seed the closure with no
        # liquid and then write its rcm back over a tracer nobody carries, which
        # is the one-way ratchet the seeding exists to prevent.
        _qc_col = None
        if _liquid_partition:
            # BOTH halves of the pair, not just the liquid: the vapour block
            # above substitutes zeros for a missing 'q_v' and the tendency
            # section below then emits no vapour tendency, so a state carrying
            # liquid but no vapour would evaporate liquid into a tendency
            # nothing applies -- water destroyed, silently (codex).
            _missing = [n for n in ("q_v", "q_c")
                        if state.tracers is None or n not in state.tracers]
            if _missing:
                raise ValueError(
                    "TurbulenceConfig.liquid_partition exchanges water between the "
                    f"vapour and liquid tracers, and {_missing} is not carried "
                    "by this state. Both must exist, or the half that is "
                    "missing is destroyed. Carry them, or switch the partition "
                    "off.")
            _qc_raw = state.tracers["q_c"]
            _qc_col = (_qc_raw.data if hasattr(_qc_raw, "data")
                       else _qc_raw).reshape(nCells, nlev)

        if scheme_name == "icon_tmx":
            # the native column, for every route the surface exchange can take below
            if not hasattr(sigma_coord, "column_z_half") or isinstance(mesh, VoronoiMesh):
                raise ValueError("icon_tmx: only the ICON-NH column lane mixes the native state; here "
                                 "the surface fluxes would be dropped")
            z_full, z_half = sigma_coord.column_z_full, sigma_coord.column_z_half
            rho = sigma_coord.column_rho_dz[0]
        else:
            z_full, z_half = _compute_heights_from_sigma(
                T_col, p_half_col, q_v=q_v_col, form=height_form)
            # cam_fv as CAM's CLUBB host: the equation-of-state density does
            # not carry the layer mass on log-form depths.
            rho = (_layer_mass_density(p_half_col, z_half) if height_form == "cam_fv"
                   else _compute_rho(T_col, p_full_col, q_v=q_v_col))

        # Surface temperature for the bulk fluxes: the prescribed SST from the
        # per-step traced ``forcing["T_sfc"]`` (AMIP path) when supplied, so
        # the sensible/latent surface fluxes are SST-driven and consistent
        # with the radiation surface boundary; else the SCM/phys-carry value.
        if forcing is not None and forcing.get("T_sfc") is not None:
            T_sfc = jnp.asarray(forcing["T_sfc"]).reshape(nCells)
        elif scheme_name == "icon_turb":
            raise ValueError("ICON turbulence requires host forcing['T_sfc']")
        else:
            T_sfc = _resolve_T_sfc(T_col, phys_state)
        # Static switches from the scheme's surface sub-config (the per-step
        # prescribed-flux fold below does not touch these fields).
        _surf = scheme_config.surface
        q_sfc = saturation_specific_humidity(
            T_sfc, p_s.reshape(nCells) if scheme_name == "icon_turb" else p_full_col[:, -1])
        # The ocean correction is added AFTER the land paths below, on the
        # ocean fraction only, so the land-beta / traced-land humidity keeps
        # today's fresh-water base (codex whole-branch review, P1).
        _q_sfc_fresh = q_sfc
        # MPAS land surface boundary: throttle the LAND fraction's surface
        # humidity gradient by a soil-moisture availability beta instead of
        # the saturated infinite-swamp value the nearest-ocean SST fill
        # otherwise implies.  Two sources, traced wins:
        #   1. ``forcing["beta_land"]`` — TRACED per-cell root-zone beta_soil
        #      from the interactive multilayer land (#1312 phase 2b; one-step
        #      lag, updated by the driver loop each step without retrace).
        #   2. the STATIC ``land_beta`` build-time knob (land_beta).
        # Both gates are static Python ``if``s (dict-key membership is part
        # of the forcing pytree structure; the knob is a build-time closure
        # const — the JAX feature-gating exception): defaults keep these
        # branches out of the trace entirely, byte-identical to before.
        # ``forcing["q_sfc_land"]`` — the land scheme's SOLVED boundary
        # humidity (for the two-leaf canopy the canopy-air humidity out of the
        # stomatal + soil + aerodynamic resistance network), used DIRECTLY as
        # the land fraction's surface humidity.  Review killed the first
        # attempt at this handoff, which round-tripped the humidity through an
        # effective beta: the inversion and this reconstruction anchored their
        # saturation at different pressures and different-lag skin
        # temperatures (0.3-2.5 % of q_sat before lag error), and the [0,1]
        # clip could only ever SHRINK the flux -- truncating legitimate
        # super-saturation sources and zeroing evening-transition dew.  Passing
        # the humidity itself has no inversion, no anchor mismatch and no
        # clip.  Blended by land fraction; ocean/ice keep saturation at SST.
        _qsfc_traced = (forcing.get("q_sfc_land")
                        if forcing is not None else None)
        if _qsfc_traced is not None:
            if f_land is None:
                raise ValueError(
                    "forcing['q_sfc_land'] (traced land surface humidity) "
                    "requires the land fraction to be threaded into the "
                    "turbulence factory (make_physics f_land=...)."
                )
            _f_land_col = jnp.asarray(f_land, dtype=q_sfc.dtype).reshape(nCells)
            q_sfc = ((1.0 - _f_land_col) * q_sfc
                     + _f_land_col * jnp.asarray(
                         _qsfc_traced, dtype=q_sfc.dtype).reshape(nCells))
        _beta_traced = (forcing.get("beta_land")
                        if forcing is not None else None)
        if _qsfc_traced is not None:
            pass                     # the solved humidity supersedes beta
        elif _beta_traced is not None:
            if f_land is None:
                raise ValueError(
                    "forcing['beta_land'] (traced per-cell beta_soil) "
                    "requires the land fraction to be threaded into the "
                    "turbulence factory (make_physics f_land=...); the "
                    "driver must pass f_land whenever land_beta_soil "
                    "is enabled."
                )
            _f_land_col = jnp.asarray(f_land, dtype=q_sfc.dtype).reshape(nCells)
            q_sfc = beta_limited_surface_humidity(
                q_sfc, q_v_col[:, -1], _f_land_col,
                jnp.asarray(_beta_traced, dtype=q_sfc.dtype).reshape(nCells))
        elif f_land is not None and land_beta != 1.0:
            _f_land_col = jnp.asarray(f_land, dtype=q_sfc.dtype).reshape(nCells)
            q_sfc = beta_limited_surface_humidity(
                q_sfc, q_v_col[:, -1], _f_land_col, land_beta)
        if getattr(_surf, "ocean_q_sfc_saline", False):
            # Sea water at the SURFACE pressure (the coupled lane's convention)
            # for the ocean fraction: replace that fraction's fresh-water share
            # of the blend; the land share is untouched.  SPECIFIC humidity,
            # like the air humidity it is differenced with (CESM ssq = 0.98 x
            # saturation specific humidity): the saturation curve's MIXING
            # RATIO is converted before the salinity factor.
            _q_ocean = _Q_SAT_SALINE_FACTOR * mixing_ratio_to_specific_humidity(
                ocean_surface_q_sat(
                    T_sfc, p_s.reshape(nCells),
                    thermo_convention=_surf.thermo_convention,
                    bulk_scheme=_surf.bulk_scheme))
            _fo = (1.0 - jnp.asarray(f_land, dtype=q_sfc.dtype).reshape(nCells)
                   if f_land is not None else 1.0)
            q_sfc = q_sfc + _fo * (_q_ocean - _q_sfc_fresh)

        # A per-step prescribed surface flux (a diurnal cycle the run-constant
        # config scalar cannot carry) enters here; identity without one.
        step_config = _resolve_prescribed_surface_fluxes(
            scheme_config, phys_state, rho)
        # ``forcing["shflx_land"]`` / ``forcing["lhflx_land"]`` — the land
        # scheme's OWN turbulent fluxes, blended by land fraction into the
        # surface flux the BL scheme consumes.  This exists because handing
        # over the canopy's HUMIDITY was measured insufficient: the canopy
        # solved its flux against ITS aerodynamic resistance, so its boundary
        # humidity sits close to the air by construction, and the atmosphere
        # re-applying its own resistance to that already-collapsed gradient
        # delivered ~a tenth of the canopy's flux (Amazon latent heat 78 W/m2
        # offline -> 7 coupled, land 10 K cold in 30 days).  A flux is what
        # the land solved; a flux is what crosses the boundary.  Momentum and
        # the ocean/ice fraction keep the scheme's own bulk computation.
        _shf_land = (forcing.get("shflx_land") if forcing is not None else None)
        _presc_tile = forcing is not None and forcing.get("prescribed_land_z0_m") is not None
        _land_flux = None
        # Latent heat WITHOUT a sensible heat (prescribed land, channels
        # "ts_lh"): the land fraction's sensible heat stays the bulk value
        # against the blended T_sfc, which over land carries the prescribed
        # skin temperature.
        _lhf_only = (forcing is not None and _shf_land is None
                     and forcing.get("lhflx_land") is not None)
        # The coupler's ice/lake handback alone (an all-ocean run: no land
        # model, no land fluxes) enters the same injected-flux branch with
        # zero land terms; the land fraction must then be zero everywhere.
        _hb_only = (_shf_land is None and not _lhf_only and not _presc_tile and forcing is not None
                    and forcing.get("shflx_hb") is not None)
        # The ice tile's law is evaluated only inside the injected-flux branch
        # with the split forcing; anywhere else it would be silently inert.
        if _ice_tile_law != "ocean" and not (
                (_shf_land is not None or _lhf_only or _hb_only or _presc_tile)
                and forcing.get("sea_ice_frac") is not None):
            raise ValueError(
                f"sea_ice_tile_law={_ice_tile_law!r} selects the ice tile's "
                "law, but no ice tile is evaluated (needs the land/handback "
                "surface fluxes and the sea_ice_flux_split forcing); it "
                "would be silently inert.")
        _surface_flux = None
        icon_tiles = []
        icon_glacier_exchange = None
        _ow_flux = None
        _hb_wh, _ev_open, _rain_above, _rain_dT = 0.0, None, 0.0, None
        _ice_flux = None
        # Cover [-] of the non-land share whose tile charges its water L_s.
        _ice_charged_Ls = None
        # Host-side check on the factory's concrete mask (a jnp reduction
        # here would be staged under jit); a traced mask is the driver's to
        # guard (it requires the land model wherever the run has land).
        if (_hb_only and f_land is not None
                and not isinstance(f_land, jax.core.Tracer)
                and bool(np.any(np.asarray(f_land) > 0.0))):
            raise ValueError(
                "forcing['shflx_hb'] (coupler ice/lake flux handback) without "
                "the land's own heat fluxes (forcing['shflx_land']) needs a "
                "zero land fraction everywhere; this run has land, whose "
                "share of the surface flux would be dropped.")
        # The lowest layer's air the surface laws below read.
        _air_u, _air_v, _air_T, _air_q, _air_rho = (
            u_col[:, -1], v_col[:, -1], T_col[:, -1], q_v_col[:, -1], rho[:, -1])
        _air_z = z_full[:, -1] - z_half[:, -1]
        _air_p, _air_ps = p_full_col[:, -1], p_s.reshape(nCells)
        if _coupler_air:
            _air_u, _air_v, _air_T, _air_q, _air_rho, _air_z, _air_p, _air_ps = _held_surface_air(
                phys_state.surface_air, sigma_coord, height_form,
                (_air_u, _air_v, _air_T, _air_q, _air_ps))
        if _shf_land is not None or _lhf_only or _hb_only or _presc_tile:
            if f_land is None and not _hb_only:
                raise ValueError(
                    "forcing['shflx_land'] / ['lhflx_land'] require f_land in "
                    "the turbulence factory (make_physics f_land=...).")
            if not _accepts_surface_flux:
                raise ValueError(
                    f"turbulence scheme {scheme_name!r} cannot be handed the "
                    "land surface fluxes: its kernel takes no 'surface_flux' "
                    "argument, so it computes its own from T_sfc/q_sfc. "
                    "Silently dropping them would run the advertised land "
                    "coupling with a surface flux the land model never "
                    f"solved. Use one of {schemes_accepting_surface_flux()}, "
                    "or teach this scheme the argument.")
            _fl = (jnp.zeros((nCells,), dtype=q_sfc.dtype) if f_land is None
                   else jnp.asarray(f_land, dtype=q_sfc.dtype).reshape(nCells))
            # ``forcing["T_sfc_ocean"]`` (ocean_flux_on_ocean_surface,
            # #1320): the non-land fraction's bulk call sees the ocean/ice
            # surface instead of the land-blended T_sfc/q_sfc, whose land skin
            # and land humidity belong to the fraction the land model already
            # supplies.  Same humidity law as the blended path's ocean share.
            # T_sfc/q_sfc handed to the kernel itself stay the blended values:
            # with the flux injected the kernels do not recompute it.
            _T_oc = forcing.get("T_sfc_nonland") if _presc_tile else forcing.get("T_sfc_ocean")

            def _q_non_land(_T):
                # The non-land surface humidity law (specific humidity, as
                # the blended path's ocean share).
                if _coupler_air:
                    return cesm_surface_humidity(_T, _air_rho)
                if getattr(_surf, "ocean_q_sfc_saline", False):
                    return _Q_SAT_SALINE_FACTOR * mixing_ratio_to_specific_humidity(
                        ocean_surface_q_sat(
                            _T, p_s.reshape(nCells),
                            thermo_convention=_surf.thermo_convention,
                            bulk_scheme=_surf.bulk_scheme))
                return saturation_specific_humidity(_T, p_full_col[:, -1])

            if _T_oc is None:
                _T_bulk, _q_bulk = T_sfc, (_q_non_land(T_sfc) if _coupler_air else q_sfc)
            else:
                _T_bulk = jnp.asarray(_T_oc, dtype=T_sfc.dtype).reshape(nCells)
                _q_bulk = _q_non_land(_T_bulk)

            # Through the shared helper rather than an inline copy: this
            # branch had its own adjustment, which kept the warmed air while
            # the bulk law dropped the height on a constant-coefficient
            # scheme -- the same one-sided contrast the helper exists to
            # prevent, surviving in the one place that did not call it
            # (codex).  Height measured from the LOCAL surface.
            def _bulk(_T_s, _q_s, _cfg=step_config.surface, ice_tile=False):
                return surface_fluxes_at_lowest_level(
                    _air_u, _air_v, _air_T, _air_q, _T_s, _q_s, _air_rho, _cfg,
                    _air_z, return_exchange=icon_vdiff,
                    ice_tile=ice_tile,
                )

            def _evap_of(_lh_t, _T_s, _scheme=step_config.surface.bulk_scheme):
                # Water = latent heat over the latent heat the bulk law
                # charged at that surface (its exact inverse).
                return _lh_t / charged_latent_heat(_scheme, _T_s)

            # ``forcing["sea_ice_frac"]`` with ``T_sfc_ice`` / ``T_sfc_water``
            # (sea_ice_flux_split, #2573): the non-land turbulent exchange is
            # evaluated separately on the ice skin and on the open water and
            # cover-weighted, instead of once on their blend (which charges
            # the open water's heat loss to the ice).  Radiation is NOT split.
            # Fluxes positive UPWARD (surface -> air); the ice tile's SH/LH
            # are exported per unit ICE area for the ice skin.
            _sic_split = forcing.get("sea_ice_frac")
            _split_keys = ("sea_ice_frac", "T_sfc_ice", "T_sfc_water")
            if any(forcing.get(k) is not None for k in _split_keys):
                _miss = [k for k in _split_keys if forcing.get(k) is None]
                if _miss:
                    raise ValueError(
                        "sea_ice_flux_split forcing needs all of "
                        f"{_split_keys}; missing {_miss}.")
                if _T_oc is None:
                    raise ValueError(
                        "sea_ice_flux_split needs forcing['T_sfc_ocean'] "
                        "(the non-land surface the split replaces).")
                if forcing.get("shflx_hb") is not None:
                    raise ValueError(
                        "sea_ice_flux_split and the coupler ice/lake handback "
                        "(forcing['shflx_hb']) both claim the ice tile's "
                        "fluxes; select one.")
            if _sic_split is None:
                _tx, _ty, _sh, _lh, _us, *exchange = _bulk(_T_bulk, _q_bulk)
                if icon_vdiff:
                    icon_tiles.append((1.0 - _fl, _T_bulk, _q_bulk, exchange))
                _ev_bulk = _evap_of(_lh, _T_bulk)
            else:
                _cells_t = lambda k: jnp.asarray(  # noqa: E731
                    forcing[k], dtype=T_sfc.dtype).reshape(nCells)
                _sic_c = _cells_t("sea_ice_frac")
                _T_ice_t, _T_wat_t = _cells_t("T_sfc_ice"), _cells_t("T_sfc_water")
                if _ice_tile_law == "tiled":
                    # The tiled surface's ice law, mirrored from its one
                    # owner ``physics_pipeline.tiled_surface_tile_configs``
                    # (driver package; a drift test pins the two equal) and
                    # ``PhysicsPipeline._tiled_surface_flux``'s ice humidity:
                    # this law at bulk_scheme="constant", fresh saturation
                    # at the ice skin and the surface pressure.
                    _ice_cfg = step_config.surface._replace(
                        bulk_scheme="constant")
                    _q_ice_t = saturation_specific_humidity(
                        _T_ice_t, p_s.reshape(nCells))
                elif _ice_tile_law in ("ice_most", "cice"):
                    # ice_most: candidate, not a production recommendation (#2933 B2).
                    # Reuse the fixed-roughness solver and SHEBA stable fit;
                    # ocean roughness/Charnock and saline humidity do not
                    # describe an ice surface. The shared ice default is the
                    # existing SeaIceConfig roughness, not a new calibration.
                    # cice: CESM2's sea-ice law; charges the constant L_s.
                    if (step_config.surface.prescribed_lhflx_w_m2 is not None
                            or step_config.surface.prescribed_evap_kg_m2_s is not None):
                        raise ValueError(
                            f"{_ice_tile_law} requires computed ice heat/water fluxes; "
                            "a prescribed latent or water flux has no ice phase "
                            "contract for the sublimation conversion")
                    _ice_cfg = step_config.surface._replace(bulk_scheme="cice")
                    if _ice_tile_law == "ice_most":
                        _ice_cfg = step_config.surface._replace(
                            bulk_scheme="most", z0=constants.z0_ice_default,
                            stability_scheme="grachev2007_sheba",
                            unstable_scheme="businger_dyer", gustiness_w_zi=0.0,
                            thermo_convention="legoesm")
                    _q_ice_t = (cesm_surface_humidity(_T_ice_t, _air_rho, ice=True)
                                if _coupler_air and _ice_tile_law == "cice"
                                else saturation_specific_humidity_ice(
                                    _T_ice_t, _air_ps))
                else:
                    _ice_cfg = step_config.surface
                    _q_ice_t = _q_non_land(_T_ice_t)
                _tx_i, _ty_i, _sh_ice, _lh_ice, _us_i, *ice_exchange = _bulk(
                    _T_ice_t, _q_ice_t, _ice_cfg, ice_tile=True)
                if _ice_tile_law == "ice_most":
                    # The MOST call charged L_v(T); retain its exact water
                    # flux, charging the ice reservoir L_s(T) instead. The
                    # atmosphere's existing latent_enthalpy_correction books
                    # L_s E - L_v_ref E into the heat boundary condition.
                    # Interior theta diffusion retains its documented energy debt.
                    _L_ice = latent_heat_sublimation(_T_ice_t)
                    _ev_ice = _evap_of(_lh_ice, _T_ice_t, _ice_cfg.bulk_scheme)
                    _lh_ice = _L_ice * _ev_ice
                else:
                    _ev_ice = _evap_of(_lh_ice, _T_ice_t, _ice_cfg.bulk_scheme)
                _q_wat_t = _q_non_land(_T_wat_t)
                _tx_w, _ty_w, _sh_w, _lh_w, _us_w, *water_exchange = _bulk(
                    _T_wat_t, _q_wat_t)
                if icon_vdiff:
                    icon_tiles.extend((
                        ((1.0 - _fl) * _sic_c, _T_ice_t, _q_ice_t, ice_exchange),
                        ((1.0 - _fl) * (1.0 - _sic_c), _T_wat_t, _q_wat_t, water_exchange),
                    ))
                _mix = lambda _i, _w: _sic_c * _i + (1.0 - _sic_c) * _w  # noqa: E731
                _tx, _ty = _mix(_tx_i, _tx_w), _mix(_ty_i, _ty_w)
                _sh, _lh = _mix(_sh_ice, _sh_w), _mix(_lh_ice, _lh_w)
                # u* from the cover-weighted stress (u*^2 ~ stress / rho).
                _us = jnp.sqrt(_mix(_us_i * _us_i, _us_w * _us_w))
                _ev_bulk = _mix(_ev_ice, _evap_of(_lh_w, _T_wat_t))
                if _ice_tile_law in ("ice_most", "cice"):   # these laws charge L_s
                    _ice_charged_Ls = _sic_c
                _ice_flux = (_sh_ice, _lh_ice)
            # The surface law as the bulk call saw it (before the blended
            # water flux is pinned into ``step_config`` below).
            _surface_cfg_bulk = step_config.surface
            if _presc_tile:
                _T_land = jnp.asarray(forcing["T_sfc_land"], dtype=T_sfc.dtype).reshape(nCells)
                _q_land = land_beta * saturation_specific_humidity(_T_land, _air_ps)
                _tx_l, _ty_l, _sh_l, _lh_l, _us_l, *land_exchange = surface_fluxes_at_lowest_level(
                    _air_u, _air_v, _air_T, _air_q, _T_land, _q_land, _air_rho,
                    land_tile_surface_cfg(_surface_cfg_bulk, forcing["prescribed_land_z0_m"]),
                    _air_z, return_exchange=icon_vdiff)
                if icon_vdiff:
                    icon_tiles.append((_fl, _T_land, _q_land, land_exchange))
                _ev_l = _lh_l / charged_latent_heat("most", _T_land)
                _lh_l = _ev_l * prescribed_land_latent_heat(
                    _T_land, forcing["prescribed_land_phase_width_K"])

            if _hb_only:
                # No land fluxes: zero where there is no land; NaN where a
                # (traced, unguarded) mask has land, so a dropped land share
                # surfaces instead of passing as a plausible flux (VOTED).
                _zero_land = jnp.where(_fl > 0.0, jnp.nan, 0.0).astype(
                    q_sfc.dtype)
            _lh_land = (_lh_l if _presc_tile and forcing.get("lhflx_land") is None
                        else _zero_land if _hb_only else jnp.asarray(
                            forcing["lhflx_land"], dtype=q_sfc.dtype).reshape(nCells))
            if not _hb_only and not _presc_tile and forcing.get("evap_land") is None:
                raise ValueError(
                    "MPAS land coupling: forcing['lhflx_land'] must come with "
                    "forcing['evap_land'] (the land's own water flux); inverting "
                    "the land latent heat with the ocean's L_v(T_sfc) loses the "
                    "snow-sublimation and canopy shares of the water.")
            # The land model's own water flux, blended with the ocean half's bulk
            # water (lhflx over the latent heat its law charged: the exact inverse
            # of the bulk charge,
            # taken BEFORE the heat blend), handed to the kernel as mass.  Land
            # values over pure-ocean cells may be NaN/undefined: masked out.
            _ev_land = (_ev_l if _presc_tile and forcing.get("evap_land") is None
                        else _zero_land if _hb_only else jnp.asarray(
                            forcing["evap_land"], dtype=q_sfc.dtype).reshape(nCells))
            _ev_land = jnp.where(_fl > 0.0, _ev_land, 0.0)
            # The part of it that left snow or ice, charged L_s by the land.
            _ev_land_fr = (
                _ev_l * prescribed_land_frozen_fraction(
                    _T_land, forcing["prescribed_land_phase_width_K"])
                if _presc_tile and forcing.get("evap_land") is None
                else forcing.get("evap_land_frozen"))
            if _ev_land_fr is not None:
                _ev_land_fr = jnp.where(_fl > 0.0, jnp.asarray(
                    _ev_land_fr, dtype=q_sfc.dtype).reshape(nCells), 0.0)
            _lh_land = jnp.where(_fl > 0.0, _lh_land, 0.0)   # 0 * NaN would poison the blend
            # Coupled column lane with the atmosphere owning land and open
            # water (P5c): the bulk law covers only the open-water fraction
            # ``f_ow``; the coupler's ice+lake handback (per grid cell, already
            # weighted by those tiles' area) supplies the rest.  Absent keys:
            # the bulk law covers every non-land fraction, as before.
            _hb = forcing.get("shflx_hb")
            if icon_vdiff and _hb is not None:
                raise ValueError("icon_vdiff needs native conductances and skin state for the "                                 "coupled ice/lake flux handback, which supplies only fluxes")
            if _hb is not None:
                _hb_cells = lambda k: jnp.asarray(  # noqa: E731
                    forcing[k], dtype=q_sfc.dtype).reshape(nCells)
                _w_bulk = _hb_cells("f_ow")
                _hb_sh, _hb_lh, _hb_ev = (_hb_cells("shflx_hb"),
                                          _hb_cells("lhflx_hb"),
                                          _hb_cells("evap_hb"))
                _hb_ev_fr = (None if forcing.get("evap_frozen_hb") is None
                             else _hb_cells("evap_frozen_hb"))
            else:
                _w_bulk = 1.0 - _fl
                _hb_sh = _hb_lh = _hb_ev = 0.0
                _hb_ev_fr = None
            _wh, _rain_c = forcing.get("water_heat_hb"), forcing.get("rain_heat_capacity")
            if scheme_name in ("icon_vdiff", "icon_tmx") and not (_wh is None and _rain_c is None):
                raise ValueError(
                    f"{scheme_name} cannot take forcing['water_heat_hb'] / ['rain_heat_capacity']: "
                    "it heats the air by surface fluxes of its own or by the reported one, which "
                    "holds neither, so this heat would be lost.")
            if _wh is not None:
                # with the ice/lake handback, or from the driver over a prescribed sea
                _hb_wh = jnp.asarray(_wh, dtype=q_sfc.dtype).reshape(nCells)
            # c_w x rain [W/m2/K of the cell] of the rain whose heat the land's flux and
            # ``water_heat_hb`` charge: taken from the layers it falls through (after the
            # solve), so only the lowest layer's own share stays in the heat boundary.
            if _rain_c is not None:
                _rain_above, _rain_dT = falling_rain_heating(
                    T_col, p_half_col[:, 1:] - p_half_col[:, :-1],
                    jnp.asarray(_rain_c, dtype=q_sfc.dtype).reshape(nCells),
                    _surf.rain_zero_width_K)
            _ev_blend = _w_bulk * _ev_bulk + _fl * _ev_land + _hb_ev
            _sh_bulk = _sh   # the "ts_lh" land share keeps the unlimited value
            if getattr(_surf, "cam_dew_limiter", False):
                # CAM6 qneg4 (dew_limiter.py).  The column's extra water goes to
                # the non-land share only, the same per-area amount on ice and
                # open water, each tile's latent heat raised by that water
                # times the latent heat its bulk law charged and its sensible
                # heat lowered by the same (CAM: shflx += excess*latvap), so
                # the exports, the blend and the kernel all carry one value.
                # Land debits its own flux and keeps it (votes A/A/A).
                if _hb is not None:
                    raise ValueError(
                        "cam_dew_limiter routes its water to the bulk non-land "
                        "share; with the coupler ice/lake handback that share is "
                        "debited by the coupler, which the limiter does not tell.")
                _dew = dew_limit_increase(
                    _ev_blend, q_v_col[:, -1],
                    p_half_col[:, -1] - p_half_col[:, -2], dt,
                    float(_surf.cam_dew_limiter_rel_width))
                _has_bulk = _w_bulk > 0.0
                _d_area = jnp.where(_has_bulk, _dew / jnp.where(_has_bulk, _w_bulk, 1.0), 0.0)
                _bs = step_config.surface.bulk_scheme
                if _sic_split is None:
                    _dq = _d_area * charged_latent_heat(_bs, _T_bulk)
                    _lh, _sh = _lh + _dq, _sh - _dq
                else:
                    _dq_i = _d_area * (
                        _L_ice if _ice_tile_law == "ice_most"
                        else charged_latent_heat(_ice_cfg.bulk_scheme, _T_ice_t))
                    _dq_w = _d_area * charged_latent_heat(_bs, _T_wat_t)
                    _lh_ice, _sh_ice = _lh_ice + _dq_i, _sh_ice - _dq_i
                    _lh_w, _sh_w = _lh_w + _dq_w, _sh_w - _dq_w
                    _sh, _lh = _mix(_sh_ice, _sh_w), _mix(_lh_ice, _lh_w)
                    _ice_flux = (_sh_ice, _lh_ice)
                _ev_bulk = _ev_bulk + _d_area
                _ev_blend = _w_bulk * _ev_bulk + _fl * _ev_land + _hb_ev
                if _ice_charged_Ls is not None:
                    _ev_ice = _ev_ice + _d_area
            _frozen_parts = [_p for _p in (
                None if _ice_charged_Ls is None else _w_bulk * _ice_charged_Ls * _ev_ice,
                None if _ev_land_fr is None else _fl * _ev_land_fr,
                _hb_ev_fr) if _p is not None]
            step_config = step_config._replace(surface=step_config.surface._replace(
                prescribed_evap_kg_m2_s=_ev_blend,
                prescribed_frozen_evap_kg_m2_s=(
                    sum(_frozen_parts) if _frozen_parts else None)))
            if _lhf_only and forcing.get("T_sfc_ocean") is not None:
                raise ValueError(
                    "forcing['lhflx_land'] without ['shflx_land'] takes the "
                    "land sensible heat from the bulk call, which "
                    "forcing['T_sfc_ocean'] moves onto the ocean surface; the "
                    "land share would get the ocean's sensible heat.")
            _sh_land = (_sh_l if _presc_tile and _shf_land is None
                        else _sh_bulk if _lhf_only else _zero_land if _hb_only else jnp.where(
                _fl > 0.0, jnp.asarray(_shf_land, dtype=q_sfc.dtype).reshape(nCells), 0.0))
            # Static glacier share of LAND area, evaluated on its own skin
            # and saturation humidity. Positive heat is upward. The outer
            # land fraction is applied once below, after this within-land mix.
            # Missing roughness is refused; there is no ocean-law fallback.
            _w_sheet = forcing.get("shflx_land_bulk_weight")
            if _w_sheet is not None:
                if _lhf_only:
                    raise ValueError(
                        "forcing['shflx_land_bulk_weight'] replaces a handed-"
                        "over land sensible heat (forcing['shflx_land']); "
                        "without one it would be ignored.")
                _z0_sheet = forcing.get("shflx_land_bulk_z0")
                if _z0_sheet is None:
                    raise ValueError(
                        "forcing['shflx_land_bulk_weight'] needs "
                        "forcing['shflx_land_bulk_z0'] (roughness length [m] "
                        "of the land-tile law used on that share).")
                _w_sheet = jnp.asarray(_w_sheet, dtype=q_sfc.dtype).reshape(nCells)
                _sheet_flux = surface_fluxes_at_lowest_level(
                    _air_u, _air_v, _air_T, _air_q,
                    jnp.asarray(forcing["T_sfc_glacier"]).reshape(nCells),
                    saturation_specific_humidity(
                        jnp.asarray(forcing["T_sfc_glacier"]).reshape(nCells), _air_p),
                    _air_rho,
                    land_tile_surface_cfg(
                        _surface_cfg_bulk,
                        jnp.asarray(_z0_sheet, dtype=q_sfc.dtype)),
                    _air_z, return_exchange=icon_vdiff,
                )
                _sh_land = _w_sheet * _sheet_flux[2] + (1.0 - _w_sheet) * _sh_land
                if icon_vdiff:
                    glacier_T = jnp.asarray(forcing["T_sfc_glacier"]).reshape(nCells)
                    icon_glacier_exchange = (
                        _w_sheet, glacier_T,
                        saturation_specific_humidity(glacier_T, p_full_col[:, -1]),
                        _sheet_flux[-2])
            elif forcing.get("shflx_land_bulk_z0") is not None:
                raise ValueError(
                    "forcing['shflx_land_bulk_z0'] is only consumed together "
                    "with forcing['shflx_land_bulk_weight'].")
            _surface_flux = (
                _tx, _ty,
                # + the sensible heat of the rain on the sea and of the water that
                # evaporates from it, which the atmosphere's energy has no
                # store for: into the heat lower
                # boundary, taken out of the reported flux again below.
                _w_bulk * _sh + _fl * _sh_land + _hb_sh + _hb_wh + _rain_above,
                _w_bulk * _lh + _fl * _lh_land + _hb_lh,
                _us,
            )
            # ``forcing["z0m_land_presc"]`` (land_prescribed_z0m_from_file;
            # per-cell momentum roughness [m], ERA5 fsr) replaces the fixed
            # roughness in the prescribed land tile's STRESS only; the tile's
            # heat and water keep ``prescribed_land_z0_m``.
            _z0m_presc = forcing.get("z0m_land_presc")
            if _z0m_presc is not None:
                if forcing.get("taumag_land") is not None:
                    raise ValueError(
                        "forcing['z0m_land_presc'] (prescribed-land roughness) "
                        "and forcing['taumag_land'] (land-model stress) both "
                        "claim the land fraction's stress; select one.")
                if not _presc_tile:
                    raise ValueError(
                        "forcing['z0m_land_presc'] (prescribed-land roughness) "
                        "needs the prescribed land tile "
                        "(forcing['prescribed_land_z0_m']).")
                # Columns with no land never read the file value.
                _z0m_c = jnp.where(
                    _fl > 0.0,
                    jnp.asarray(_z0m_presc, dtype=q_sfc.dtype).reshape(nCells),
                    _surface_cfg_bulk.z0)
                # A fresh solve: an invalid land stress propagates.
                _land_stress_flux = surface_fluxes_at_lowest_level(
                    _air_u, _air_v, _air_T, _air_q, _T_land, _q_land, _air_rho,
                    land_tile_surface_cfg(_surface_cfg_bulk, _z0m_c),
                    _air_z, return_exchange=icon_vdiff)
                _tx_l, _ty_l = (jnp.where(_fl > 0.0, t, 0.0) for t in _land_stress_flux[:2])
                if icon_vdiff:
                    _, _, _, (_, kh, _) = icon_tiles[-1]
                    icon_tiles[-1] = (_fl, _T_land, _q_land,
                                      (_land_stress_flux[-3], kh, _land_stress_flux[-1]))
            if _presc_tile:
                # Land and non-land stress each own exactly one area share.
                _tx_mix = (1.0 - _fl) * _tx + _fl * _tx_l
                _ty_mix = (1.0 - _fl) * _ty + _fl * _ty_l
                _surface_flux = prescribed_into_surface_flux(
                    _surface_flux, rho[:, -1], tau_x=_tx_mix, tau_y=_ty_mix)
                _surface_flux = (*_surface_flux[:4], jnp.where(_fl > 0, _surface_flux[4], _us))
                _land_flux = (_sh_land, _lh_land, _ev_land, _tx_l, _ty_l)
            # ``forcing["taumag_land"]`` (land_stress_from_land): the land
            # model's stress replaces the bulk (ocean-roughness) stress over the
            # land fraction, with ``taumag_land_valid`` (a land step has
            # succeeded for the column; the driver carries the last valid value
            # over held solves) and the static land roughness ``z0m_land`` /
            # ``d_land`` for the neutral land drag used before that.  Absent
            # key = the bulk stress above, unchanged.
            _taum_land = forcing.get("taumag_land")
            if _taum_land is not None:
                _missing = [k for k in ("taumag_land_valid", "z0m_land",
                                        "d_land") if forcing.get(k) is None]
                if _missing:
                    raise ValueError(
                        "forcing['taumag_land'] needs taumag_land_valid, "
                        f"z0m_land and d_land too; missing {_missing}.")
                _cells = lambda k: jnp.asarray(  # noqa: E731
                    forcing[k], dtype=q_sfc.dtype).reshape(nCells)
                _surface_flux = land_stress_into_surface_flux(
                    _surface_flux, _cells("taumag_land"),
                    jnp.asarray(forcing["taumag_land_valid"]).reshape(nCells),
                    _cells("z0m_land"), _cells("d_land"),
                    _air_u, _air_v, _air_z, _fl, _air_rho)
            if _hb is not None:
                _surface_flux = handback_into_surface_flux(
                    _surface_flux, _tx, _ty, 1.0 - _fl - _w_bulk,
                    _hb_cells("taux_hb"), _hb_cells("tauy_hb"), rho[:, -1])
                # The open-water share, exactly the terms blended above: the
                # ocean is debited this (P5c K3 export).
                _ow_flux = (
                    _w_bulk * _sh, _w_bulk * _lh, _w_bulk * _ev_bulk,
                    _w_bulk * _tx, _w_bulk * _ty)
            elif _wh is not None:
                # What the open water gave, for the next step's ``water_heat_hb``.
                _ev_open = _w_bulk * (_ev_bulk if _sic_split is None else
                                      (1.0 - _sic_c) * _evap_of(_lh_w, _T_wat_t))
        elif forcing is not None and forcing.get("T_sfc_ocean") is not None:
            raise ValueError(
                "forcing['T_sfc_ocean'] (non-land surface anchor) is only "
                "consumed together with the land's own heat fluxes "
                "(forcing['shflx_land']); without them it would be ignored.")
        elif (scheme_name != "icon_turb" and forcing is not None
              and forcing.get("sea_ice_frac") is not None):
            raise ValueError(
                "forcing['sea_ice_frac'] (sea_ice_flux_split) is only "
                "consumed together with the land's own heat fluxes "
                "(forcing['shflx_land']); without them it would be ignored.")
        elif forcing is not None and (
                forcing.get("shflx_land_bulk_weight") is not None
                or forcing.get("shflx_land_bulk_z0") is not None):
            raise ValueError(
                "forcing['shflx_land_bulk_weight'] / ['shflx_land_bulk_z0'] "
                "are only consumed together with the land's own sensible "
                "heat (forcing['shflx_land']); without it they would be "
                "ignored.")
        elif forcing is not None and forcing.get("z0m_land_presc") is not None:
            raise ValueError(
                "forcing['z0m_land_presc'] (prescribed-land roughness) is only "
                "consumed together with the land's own heat fluxes "
                "(forcing['lhflx_land']); without them it would be ignored.")
        elif forcing is not None and forcing.get("taumag_land") is not None:
            raise ValueError(
                "forcing['taumag_land'] (land-model surface stress) is only "
                "consumed together with the land's own heat fluxes "
                "(forcing['shflx_land']); without them it would be ignored.")

        if _coupler_air and _surface_flux is None:
            raise ValueError(
                "SurfaceLayerConfig.coupler_air: the surface laws of the land-coupled "
                "flux read the held air (forcing['shflx_land'], ...); this run computes "
                "its surface flux inside the turbulence kernel, which would not.")
        if getattr(_surf, "cam_dew_limiter", False) and _surface_flux is None:
            raise ValueError(
                "cam_dew_limiter acts on the land-coupled surface flux (the "
                "land model's own fluxes in forcing['shflx_land']); here the "
                "kernel computes its own flux, which the limiter cannot route.")
        # Forwarded on BOTH branches: clubb and clubb_lite carry a prognostic
        # energy field and still accept the flux, so gating this on the carry
        # would drop the land coupling for exactly those two.
        _sfc_kw = ({"surface_flux": _surface_flux}
                   if _surface_flux is not None else {})
        if _liquid_partition:
            _sfc_kw = dict(_sfc_kw, q_c=_qc_col)
        if _host_omega:
            # CAM6 clubb_intr.F90:1677-1679: CLUBB's wm from state%omega,
            # the dycore's omega held through the physics.  A host that
            # supplies it (the combined macmic loop, from the pre-physics
            # state; a column model, its prescribed subsidence) wins.
            _om = (forcing.get(HOST_OMEGA_FORCING_KEY)
                   if forcing is not None else None)
            if _om is None:
                if _cell_winds:
                    raise ValueError(
                        "TurbulenceConfig.host_omega on a column model with "
                        "cell winds: there is no edge mesh to diagnose omega "
                        f"from, so the host must pass forcing[{HOST_OMEGA_FORCING_KEY!r}].")
                _om = mpas_host_omega(state, mesh, sigma_coord)
            _sfc_kw = dict(_sfc_kw, omega=jnp.asarray(
                _om, dtype=_state_dtype).reshape(nCells, nlev),
                omega_cam_layer_density=True)

        # No radiative thlp2 source is handed to CLUBB: CAM6 applies it only
        # under clubb_cloudtop_cooling (do_cldcool), default .false.
        # (namelist_defaults_cam.xml cesm2_1_rel :1200; clubb_intr.F90 :1935).

        def _mesh_lat():
            if not hasattr(mesh, "latCell"):
                raise ValueError(
                    "prognostic CLUBB needs cell latitudes (mesh.latCell) for "
                    "CAM's chemistry tropopause; this mesh has none.")
            return jnp.reshape(jnp.asarray(mesh.latCell), (nCells,))

        if scheme_name == "icon_turb":
            layer_mass = None
            if hasattr(sigma_coord, "column_z_half"):
                z_full, z_half = sigma_coord.column_z_full, sigma_coord.column_z_half
                rho, dz = sigma_coord.column_rho_dz
                layer_mass = rho * dz
            turb_out, tke_out = _run_icon_turbulence(
                step_config, phys_state, u=u_col, v=v_col,
                temperature=T_col, q_v=q_v_col,
                q_c=_icon_cloud_liquid(state.tracers, T_col.shape),
                p_full=p_full_col, p_half=p_half_col, z_full=z_full, z_half=z_half,
                rho=rho, T_sfc=T_sfc, q_sfc=q_sfc, grid=mesh, coord=sigma_coord,
                dt=dt, forcing=forcing, land_frac=f_land,
                column_only=not isinstance(mesh, VoronoiMesh),
                surface_flux=_surface_flux, layer_mass=layer_mass,
            )
        elif icon_vdiff:
            carry = getattr(phys_state, "icon_vdiff_state", None)
            check_icon_vdiff_carry(carry, nCells, nlev)
            if state.tracers is None or not {"q_v", "q_c"} <= state.tracers.keys():
                raise ValueError("icon_vdiff requires host q_v and q_c tracers")
            lowest = z_full[:, -1] - z_half[:, -1]
            surface_args = (u_col[:, -1], v_col[:, -1], T_col[:, -1], q_v_col[:, -1])
            rho_low = rho[:, -1]
            if _surface_flux is None:
                *flux, km, kh, z0 = surface_fluxes_at_lowest_level(
                    *surface_args, T_sfc, q_sfc, rho_low, step_config.surface,
                    lowest, return_exchange=True)
                _surface_flux = tuple(flux)
                icon_tiles.append((jnp.ones_like(T_sfc), T_sfc, q_sfc, (km, kh, z0)))
            if (_shf_land is not None or _lhf_only) and not _presc_tile:
                T_land = forcing.get("T_sfc_land")
                T_land = T_sfc if T_land is None else jnp.asarray(T_land).reshape(nCells)
                q_land = (q_sfc if _qsfc_traced is None else
                          jnp.asarray(_qsfc_traced).reshape(nCells))
                land_z0 = forcing.get("z0m_land_presc", forcing.get("icon_vdiff_land_z0", _surf.z0))
                land_cfg = land_tile_surface_cfg(step_config.surface, land_z0)
                *_, km, kh, z0 = surface_fluxes_at_lowest_level(
                    *surface_args, T_land, q_land, rho_low, land_cfg,
                    lowest, return_exchange=True)
                land = forcing.get("icon_vdiff_land_exchange")
                if land is not None:
                    km = jnp.where(land[:, 1] > 0, land[:, 0] / rho_low, km)
                    kh = jnp.where(land[:, 1] > 0, land[:, 1] / rho_low, kh)
                icon_tiles.append((_fl, T_land, q_land, (km, kh, z0)))
            if icon_glacier_exchange is not None:
                f, ts, qs, (km, kh, z0) = icon_tiles[-1]
                w, glacier_T, glacier_q, glacier_kh = icon_glacier_exchange
                # The glacier replaces only sensible heat. Keep the land drag
                # on both shares, but use the glacier's own thermal boundary.
                icon_tiles[-1] = (f * (1.0 - w), ts, qs, (km, kh, z0))
                icon_tiles.append((f * w, glacier_T, glacier_q, (km, glacier_kh, z0)))
            tiles = icon_vdiff_tiles(icon_tiles, T_col[:, -1], q_v_col[:, -1], rho_low)
            qc = state.tracers["q_c"]
            qi = state.tracers.get("q_i")
            turb_out, tke_out = turb_fn(
                u_col, v_col, T_col, q_v_col, carry, p_full_col, p_half_col,
                z_full, z_half, T_sfc, dt, step_config, surface_flux=_surface_flux,
                tiles=tiles, q_c=getattr(qc, "data", qc), q_i=getattr(qi, "data", qi),
                phis=state.phis.data, coriolis=mesh.grid_coriolis, lat=mesh.grid_lat,
                cloud_config=cloud_config, conv_precip=getattr(phys_state, "conv_precip", None))
        elif scheme_name == "icon_tmx":
            if _surface_flux is None:
                _surface_flux = surface_fluxes_at_lowest_level(
                    u_col[:, -1], v_col[:, -1], T_col[:, -1], q_v_col[:, -1], T_sfc, q_sfc,
                    rho[:, -1], step_config.surface, z_full[:, -1] - z_half[:, -1])
            turb_out = turb_fn(
                u_col, v_col, T_col, q_v_col, p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config, surface_flux=_surface_flux)
        elif needs_tke:
            tke_in = _read_turb_carry(
                phys_state, carry_field, nCells, nlev, scheme_config, _state_dtype)
            if carry_field == "sfclay" and (
                    getattr(_surf, "ocean_q_sfc_saline", False)
                    or (_qsfc_traced is None and (
                        _beta_traced is not None
                        or (f_land is not None and land_beta != 1.0)))):
                # votes X10/X11: the WRF surface layer takes the lane's land
                # humidity (incl. the land model's solved q_sfc_land) with
                # moisture availability 1, and computes its own saline water
                # humidity; a beta or ocean_q_sfc_saline would be a second,
                # unported surface-humidity model.
                raise ValueError(
                    "turbulence=ysu runs the WRF surface layer with moisture "
                    "availability 1 and its own water-surface humidity; a land "
                    "beta / ocean_q_sfc_saline would be a second, unported "
                    "surface-humidity model and is refused.")
            _mynn_kw = {}
            if scheme_name == "mynn25":
                # xland from the mesh's own land fraction, the one canonical
                # source (retro-vote X4b; mynn_lane_kwargs)
                _mynn_kw = mynn_lane_kwargs(
                    state, mesh, sigma_coord, phys_state, T_col, p_full_col,
                    q_v_col, nCells, mynn_initflag, voronoi=True)
            turb_out, tke_new = turb_fn(
                u_col, v_col, T_col, q_v_col, tke_in,
                p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config,
                **_sfc_kw,
                **_prognostic_clubb_lat_kwargs(carry_field, _mesh_lat),
                **_clubb_mf_kwargs(turbulence_config, phys_state, nCells),
                **_hydrometeor_mixing_kwargs(carry_field, step_config,
                                             state.tracers, (nCells, nlev)),
                **_mynn_kw,
                **_ysu_lane_kwargs(carry_field, nCells, land_fraction=f_land,
                                   cell_area=mesh.grid_area),
            )
            tke_out = tke_new
        else:
            turb_out = turb_fn(
                u_col, v_col, T_col, q_v_col,
                p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config,
                **_sfc_kw,
                **_smagorinsky_condensate_kwargs(
                    scheme_name, state.tracers, (nCells, nlev)),
                **_ifs_vdf_lane_kwargs(scheme_name, state.tracers, phys_state, mesh,
                                       nCells, nlev, f_land, sigma_coord,
                                       getattr(step_config, "sso", None)),
            )
        if _liquid_partition and turb_out.dq_c_dt is None:
            raise ValueError(
                f"turbulence scheme {scheme_name!r} accepted the liquid "
                "partition but returned no dq_c_dt, so the liquid removed from "
                "vapour would vanish. This is a scheme bug, not a config one.")
        if _rain_dT is not None:
            turb_out = turb_out._replace(dT_dt=turb_out.dT_dt + _rain_dT)
        # ZM's detrained condensate handed over by the combined macmic loop
        # (CAM6 clubb_intr.F90:2345-2376): booked on state1 AFTER the CLUBB
        # update (:2251), so everything below -- the PBL height included
        # (:2594-2617 runs after the detrainment update at :2397) -- sees it.
        _dlf = None if forcing is None else forcing.get("conv_dlf")
        _det = None
        if _dlf is not None:
            if zm_config is None:
                raise ValueError(
                    "forcing['conv_dlf'] (ZM's detrained condensate) was handed "
                    "to the MPAS turbulence bridge, but it was built without "
                    "zm_config, whose smoothing widths the booking needs.")
            _missing = [n for n in ("q_c", "q_i", "N_c", "N_i")
                        if state.tracers is None or n not in state.tracers]
            if _missing:
                raise ValueError(
                    "forcing['conv_dlf'] is booked into q_c, q_i, N_c and N_i; "
                    f"the state lacks {_missing}, whose tendencies the MPAS "
                    "step would drop.")
            _det = cam6_detrain_condensate(
                apply_stop_site("zm_detrain_phase", T_col + dt * turb_out.dT_dt, gradient),
                jnp.asarray(_dlf).reshape(nCells, nlev), zm_config)
            turb_out = turb_out._replace(dT_dt=turb_out.dT_dt + _det[0])
        if scheme_name == "clubb" and _surface_flux is not None:
            # CAM6 PBL height (oracle row 48): clubb_intr.F90:2594-2617 runs
            # hb_diff::pblintd on state1 AFTER the CLUBB update
            # (physics_update at :2251; geopotential_t re-derives zm/zi from
            # the updated T, q), with the coupler's surface stress, sensible
            # heat and water flux (cam_in%wsx/wsy/shf/cflx) and the hb_diff
            # constants; ZM reads it next step (convect_deep.F90:266).
            _T_p = T_col + dt * turb_out.dT_dt
            _q_p = q_v_col + dt * turb_out.dq_v_dt
            _zf_p, _zh_p = _compute_heights_from_sigma(
                _T_p, p_half_col, q_v=_q_p, form=height_form)
            turb_out = turb_out._replace(h_pbl=cam_pblintd_height(
                _T_p, _q_p, u_col + dt * turb_out.du_dt,
                v_col + dt * turb_out.dv_dt, p_full_col, _zf_p, _zh_p,
                _surface_flux[0], _surface_flux[1], turb_out.shflx,
                turb_out.evap_sfc,
                sigma_coord.pressure_at_full(
                    jnp.asarray(constants.p_ref, dtype=T_col.dtype)),
                turbulence_config.holtslag_boville,
                p_sfc=p_half_col[:, -1]))

        # Top-first dp [Pa]. Native momentum uses the mass adjoint of the
        # reconstruction; direct cell-wind hosts retain their column budget.
        du_cell = turb_out.du_dt  # (nCells, nlev)
        dv_cell = turb_out.dv_dt
        dT_cell = turb_out.dT_dt
        _dp_col = p_half_col[:, 1:] - p_half_col[:, :-1]
        if _cell_winds:
            du_edge_normal, _dv_leaf = du_cell, dv_cell
        else:
            du_edge_normal = cell_vector_to_edge_normal(
                du_cell, dv_cell, mesh, dp_cell=_dp_col)
            # Positive heat returns native KE loss. Only the representation
            # difference is changed: do not erase a backend's existing energy
            # residual or assume it already added cell dissipation heating.
            dT_cell = dT_cell + (
                mpas_midpoint_work_heating(
                    u_edge, du_cell, dv_cell, du_edge_normal, mesh, dt)
                - ke_dissipation_heating(u_cell, v_cell, du_cell, dv_cell, dt))
            _dv_leaf = None

        # Moisture tendency stays at cells (tracer pytree).
        tracer_tends = {}
        # icon_tmx moves its water on the native state, none here
        if scheme_name != "icon_tmx" and state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _name = "dq_v_dt_turb"
            if hasattr(_qv_raw, "replace"):
                tracer_tends["q_v"] = _qv_raw.replace(
                    data=turb_out.dq_v_dt.reshape(_qv_raw.data.shape),
                    name=_name,
                )
            else:
                tracer_tends["q_v"] = turb_out.dq_v_dt.reshape(_qv_raw.shape)
        if _liquid_partition:
            # Paired with the vapour tendency above: together they conserve
            # total water, so this must land wherever that one did.
            _qc_raw = state.tracers["q_c"]
            if hasattr(_qc_raw, "replace"):
                tracer_tends["q_c"] = _qc_raw.replace(
                    data=turb_out.dq_c_dt.reshape(_qc_raw.data.shape),
                    name="dq_c_dt_turb",
                )
            else:
                tracer_tends["q_c"] = turb_out.dq_c_dt.reshape(_qc_raw.shape)
        # CLUBB's mixing of ice, rain, snow and their numbers
        _exchange = dict(turb_out.dq_hydrometeors_dt or {})
        if scheme_name in ("mynn25", "ifs_vdf", "icon_turb", "icon_vdiff"):
            # These schemes publish condensate exchange once. ICON publishes
            # liquid diffusion only. MYNN (N6), IFS VDF (REPQMI) and ICON TTE can
            # also publish ice exchange.
            _exchange = {"q_c": turb_out.dq_c_dt, "q_i": turb_out.dq_i_dt}
        for _nm, _dq in _exchange.items():
            if _dq is None:
                continue
            _raw = state.tracers[_nm]
            tracer_tends[_nm] = (
                _raw.replace(data=_dq.reshape(_raw.data.shape),
                             name=f"d{_nm}_dt_turb")
                if hasattr(_raw, "replace") else _dq.reshape(_raw.shape))
        if _det is not None:
            for _nm, _d, _u in zip(("q_c", "q_i", "N_c", "N_i"), _det[1:],
                                   ("kg/kg/s", "kg/kg/s", "1/kg/s", "1/kg/s")):
                _d = _d.reshape(state.T.data.shape)
                _prev = tracer_tends.get(_nm)
                if _prev is None:
                    tracer_tends[_nm] = state.T.replace(
                        data=_d, name=f"d{_nm}_dt_detrain", units=_u)
                elif hasattr(_prev, "replace"):
                    tracer_tends[_nm] = _prev.replace(data=_prev.data + _d)
                else:
                    tracer_tends[_nm] = _prev + _d

        zero_ps = jnp.zeros_like(p_s)
        # Surface turbulent fluxes for the CMOR hfss/hfls feed [W/m^2,
        # positive upward — the schemes' own shflx/lhflx sign, which is
        # already the CMOR convention]. None-guarded: a scheme without
        # surface fluxes (or turbulence "none") simply leaves the fields
        # unset, byte-identical to the pre-export tendency.
        _shf = getattr(turb_out, "shflx", None)
        if _shf is not None:
            _shf = _shf - _hb_wh - _rain_above
        _lhf = getattr(turb_out, "lhflx", None)
        _evp = getattr(turb_out, "evap_sfc", None)
        _evp_frozen = getattr(getattr(step_config, "surface", None),
                              "prescribed_frozen_evap_kg_m2_s", None)
        # Surface stress on the surface [Pa, +east/north]: minus the column
        # integral of the momentum tendency (flux form, no flux at the top),
        # i.e. all the stress this scheme applied, form drag included (as
        # CAM's TAUX includes its turbulent mountain stress).  Each edge's
        # column force is exactly the average of its two cells' stresses.
        _taux = -jnp.sum(du_cell * _dp_col, axis=-1) / constants.g
        _tauy = -jnp.sum(dv_cell * _dp_col, axis=-1) / constants.g
        if scheme_name == "icon_tmx":       # applied later, on the native state
            _taux, _tauy = -_surface_flux[0], -_surface_flux[1]
        tendencies = HydrostaticTendencies(
            du_dt=state.u.replace(data=du_edge_normal, name="du_dt_turb"),
            dv_dt=(None if _dv_leaf is None
                   else state.v.replace(data=_dv_leaf, name="dv_dt_turb")),
            dT_dt=state.T.replace(data=dT_cell, name="dT_dt_turb"),
            dp_s_dt=state.p_s.replace(data=zero_ps, name="dp_s_dt_turb"),
            dphis_dt=state.phis.replace(data=zero_ps, name="dphis_dt_turb"),
            tracer_tendencies=tracer_tends if tracer_tends else None,
            # units="W/m^2": p_s.replace would otherwise INHERIT p_s's "Pa"
            # (Field.replace keeps self.units), mislabelling the flux Field.
            shflx_sfc=None if _shf is None else state.p_s.replace(
                data=_shf.reshape(p_s.shape), name="shflx_sfc_turb",
                units="W/m^2"),
            lhflx_sfc=None if _lhf is None else state.p_s.replace(
                data=_lhf.reshape(p_s.shape), name="lhflx_sfc_turb",
                units="W/m^2"),
            evap_sfc=None if _evp is None else state.p_s.replace(
                data=_evp.reshape(p_s.shape), name="evap_sfc_turb",
                units="kg/m^2/s"),
            evap_frozen_sfc=None if _evp_frozen is None else state.p_s.replace(
                data=_evp_frozen.reshape(p_s.shape), name="evap_frozen_sfc_turb",
                units="kg/m^2/s"),
            taux_sfc=state.p_s.replace(
                data=_taux.reshape(p_s.shape), name="taux_sfc_turb", units="Pa"),
            tauy_sfc=state.p_s.replace(
                data=_tauy.reshape(p_s.shape), name="tauy_sfc_turb", units="Pa"),
            **({} if _ow_flux is None else {
                _k: state.p_s.replace(data=_v.reshape(p_s.shape),
                                      name=f"{_k}_turb", units=_u)
                for _k, _v, _u in zip(
                    ("shflx_ow", "lhflx_ow", "evap_ow", "taux_ow", "tauy_ow"),
                    _ow_flux, ("W/m^2", "W/m^2", "kg/m^2/s", "Pa", "Pa"))}),
            **({} if _ev_open is None else dict(evap_ow=state.p_s.replace(
                data=_ev_open.reshape(p_s.shape), name="evap_ow_turb", units="kg/m^2/s"))),
            **({} if isinstance(_hb_wh, float) else dict(water_heat_sfc=state.p_s.replace(
                data=_hb_wh.reshape(p_s.shape), name="water_heat_sfc_turb", units="W/m^2"))),
            **({} if _land_flux is None else {
                _k: state.p_s.replace(data=_v.reshape(p_s.shape), name=_k, units=_u)
                for _k, _v, _u in zip(
                    ("shflx_land", "lhflx_land", "evap_land", "taux_land", "tauy_land"), _land_flux,
                    ("W/m^2", "W/m^2", "kg/m^2/s", "Pa", "Pa"))}),
            **({} if _ice_flux is None else {
                _k: state.p_s.replace(data=_v.reshape(p_s.shape),
                                      name=f"{_k}_turb", units="W/m^2")
                for _k, _v in zip(("shflx_ice", "lhflx_ice"), _ice_flux)}),
        )
        updates = _carry_update_with_cloud_fraction(carry_field, tke_out, turb_out)
        if getattr(phys_state, "tropopause_level", None) is not None:
            # CAM finds it in the state entering CLUBB (clubb_intr.F90:1611).
            updates["tropopause_level"] = cam_chem_tropopause_level(
                T_col, p_full_col, p_half_col, jnp.asarray(mesh.latCell).reshape(nCells)
            ).astype(phys_state.tropopause_level.dtype)
        if icon_vdiff:
            updates.pop("pblh")  # diagnostic only, no lagged convection input
        return tendencies, updates

    def reset_state():
        return None

    physics_fn.reset_state = reset_state
    physics_fn._projects_cell_winds = True
    return physics_fn


def make_surface_bulk_physics(C_H: float, C_E: float, latent: bool,
                              dt: float, heat_gain: float = 1.0) -> Callable:
    """Constant-coefficient surface exchange for the MPAS-style column lanes
    when NO turbulence scheme runs: the same law as the lat-lon/cube pipeline
    (:func:`~legoesm.atmosphere.physics.turbulence.surface_layer.constant_bulk_surface_fluxes`
    + :func:`~legoesm.atmosphere.physics.turbulence.surface_layer.bottom_layer_surface_kick`),
    applied to the lowest layer.  Heat and moisture only, no surface stress
    (the pipeline's bulk path applies none either).

    Signature ``(state, mesh, sigma_coord, forcing, phys_state) ->
    HydrostaticTendencies``; the surface temperature is the lane's
    ``forcing["T_sfc"]`` (any shape that reshapes to ``p_s``), else a
    prescribed ``phys_state.surface_T_sfc_override`` (the single-column
    model's prescribed skin, as the turbulence schemes read it).
    Edge winds are reconstructed to cells (Perot); a state carrying cell
    winds (``state.v`` present: the FV3-duo column view, a cell-centred
    lat-lon state) hands them over directly.  A dry deck
    (``latent=False``, or no ``q_v`` tracer) exchanges sensible heat only.

    The exchange is one implicit step of ``dt`` [s] (the interval the lane
    applies the tendency over) through
    :func:`~legoesm.atmosphere.physics.turbulence.surface_layer.implicit_bulk_surface_fluxes`:
    sensible heat never carries the lowest layer past ``T_sfc``, nor vapour
    past ``q_sat(T_sfc)``.  ``heat_gain``: the lane's temperature change per
    unit of this module's ``dT`` (``c_pd / c_vd`` on a lane that adds the
    heat at fixed volume).
    """

    def physics_fn(state, mesh, sigma_coord, forcing=None, phys_state=None):
        _valid = None      # per-column mask: a prescribed skin exists
        if forcing is not None and forcing.get("T_sfc") is not None:
            T_sfc_in = forcing["T_sfc"]
        elif getattr(phys_state, "surface_T_sfc_override", None) is not None:
            T_sfc_in = phys_state.surface_T_sfc_override
            _valid = T_sfc_in > SFC_T_OVERRIDE_VALID_MIN
        else:
            raise ValueError(
                "surface bulk exchange needs a surface temperature (the "
                "lane's forcing['T_sfc'] or a prescribed "
                "phys_state.surface_T_sfc_override); none was given. Pass "
                "surface_bulk_coeffs=None for no surface exchange.")
        T = state.T.data
        p_s = state.p_s.data
        if state.v is not None:
            u_low, v_low = state.u.data[..., -1], state.v.data[..., -1]
        else:
            u_cell, v_cell = reconstruct_cell_velocity(state.u.data, mesh)
            u_low, v_low = u_cell[:, -1], v_cell[:, -1]
        # A dry deck carries no vapour: sensible heat only.
        _moist = (latent and state.tracers is not None
                  and "q_v" in state.tracers)
        T_sfc = jnp.asarray(T_sfc_in).reshape(p_s.shape)
        if _valid is not None:
            # No prescribed skin in a column (the sentinel): no exchange there.
            _valid = _valid.reshape(p_s.shape)
            T_sfc = jnp.where(_valid, T_sfc, T[..., -1])
        if _moist:
            _qv_raw = state.tracers["q_v"]
            _qv = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_low = _qv[..., -1]
        else:
            q_low = jnp.zeros_like(T[..., -1])
        p_low = sigma_coord.pressure_at_full(p_s)[..., -1]
        dp_low = sigma_coord.layer_thickness_dp(p_s)[..., -1]
        shflx, lhflx = implicit_bulk_surface_fluxes(
            T[..., -1], q_low, u_low, v_low, p_low, p_s, T_sfc, C_H, C_E,
            dp_low, dt, heat_gain)
        if not _moist:
            lhflx = jnp.zeros_like(lhflx)
        if _valid is not None:
            shflx = jnp.where(_valid, shflx, 0.0)
            lhflx = jnp.where(_valid, lhflx, 0.0)
        dT_low, dq_low, evap = bottom_layer_surface_kick(
            shflx, lhflx, T_sfc, dp_low)
        dT = jnp.zeros_like(T).at[..., -1].set(dT_low.astype(T.dtype))
        tracer_tends = None
        if _moist:
            dq = jnp.zeros_like(_qv).at[..., -1].set(dq_low.astype(_qv.dtype))
            tracer_tends = {"q_v": (
                _qv_raw.replace(data=dq, name="dq_v_dt_sfc_bulk")
                if hasattr(_qv_raw, "replace") else dq)}
        zero_ps = jnp.zeros_like(p_s)
        return HydrostaticTendencies(
            du_dt=state.u.replace(data=jnp.zeros_like(state.u.data),
                                  name="du_dt_sfc_bulk"),
            dv_dt=(None if state.v is None else state.v.replace(
                data=jnp.zeros_like(state.v.data), name="dv_dt_sfc_bulk")),
            dT_dt=state.T.replace(data=dT, name="dT_dt_sfc_bulk"),
            dp_s_dt=state.p_s.replace(data=zero_ps, name="dp_s_dt_sfc_bulk"),
            dphis_dt=state.phis.replace(data=zero_ps,
                                        name="dphis_dt_sfc_bulk"),
            tracer_tendencies=tracer_tends,
            shflx_sfc=state.p_s.replace(data=shflx, name="shflx_sfc_bulk",
                                        units="W/m^2"),
            lhflx_sfc=state.p_s.replace(data=lhflx, name="lhflx_sfc_bulk",
                                        units="W/m^2"),
            evap_sfc=state.p_s.replace(data=evap, name="evap_sfc_bulk",
                                       units="kg/m^2/s"),
        )

    physics_fn._wants_forcing = True
    physics_fn._wants_phys_state_ro = True
    return physics_fn


def make_spectral_surface_bulk_physics(C_H: float, C_E: float, latent: bool,
                                       dt: float) -> Callable:
    """:func:`make_surface_bulk_physics` for the spectral PE lane: implicit
    over ``dt`` [s], the interval the lane applies the tendency over.

    Signature ``(state, grid, sigma_coord, grid_fields=None, forcing=None)
    -> SpectralHydrostaticState``; ``forcing["T_sfc"]`` is the lane's
    per-step (flattened) blended surface temperature.  No ``q_v`` tracer (or
    ``latent=False``): sensible heat only.
    """

    def physics_fn(state, grid, sigma_coord, grid_fields=None, forcing=None,
                   phys_state=None):
        _valid = None      # per-column mask: a prescribed skin exists
        if forcing is not None and forcing.get("T_sfc") is not None:
            T_sfc_in = forcing["T_sfc"]
        elif getattr(phys_state, "surface_T_sfc_override", None) is not None:
            T_sfc_in = phys_state.surface_T_sfc_override
            _valid = T_sfc_in > SFC_T_OVERRIDE_VALID_MIN
        else:
            raise ValueError(
                "surface bulk exchange needs a surface temperature (the "
                "lane's forcing['T_sfc'] or a prescribed "
                "phys_state.surface_T_sfc_override); none was given. Pass "
                "surface_bulk_coeffs=None for no surface exchange.")
        fields = grid_fields
        if fields is None:
            fields = spectral_pe_to_grid(state, grid, sigma_coord)
        T, p_s = fields["T"], fields["p_s"]
        _moist = (latent and state.tracers is not None
                  and "q_v" in state.tracers)
        if _moist:
            _qv_raw = state.tracers["q_v"]
            _qv = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_low = _qv.reshape(T.shape)[..., -1]
        else:
            q_low = jnp.zeros_like(T[..., -1])
        T_sfc = jnp.asarray(T_sfc_in).reshape(p_s.shape)
        if _valid is not None:
            # No prescribed skin in a column (the sentinel): no exchange there.
            _valid = _valid.reshape(p_s.shape)
            T_sfc = jnp.where(_valid, T_sfc, T[..., -1])
        dp_low = sigma_coord.layer_thickness_dp(p_s)[..., -1]
        shflx, lhflx = implicit_bulk_surface_fluxes(
            T[..., -1], q_low, fields["u"][..., -1], fields["v"][..., -1],
            sigma_coord.pressure_at_full(p_s)[..., -1], p_s, T_sfc, C_H, C_E,
            dp_low, dt)
        if not _moist:
            lhflx = jnp.zeros_like(lhflx)
        if _valid is not None:
            shflx = jnp.where(_valid, shflx, 0.0)
            lhflx = jnp.where(_valid, lhflx, 0.0)
        dT_low, dq_low, _ = bottom_layer_surface_kick(
            shflx, lhflx, T_sfc, dp_low)
        dT = jnp.zeros_like(T).at[..., -1].set(dT_low.astype(T.dtype))
        tracers_tend = None
        if state.tracers is not None:
            tracers_tend = {}
            for name, template in state.tracers.items():
                _d = template.data if hasattr(template, "data") else template
                arr = jnp.zeros_like(_d)
                if name == "q_v" and _moist:
                    arr = arr.reshape(T.shape).at[..., -1].set(
                        dq_low.astype(_d.dtype)).reshape(_d.shape)
                tracers_tend[name] = (template.replace(data=arr)
                                      if hasattr(template, "replace") else arr)
        zero_3d = jnp.zeros_like(state.vor_hat.data)
        return SpectralHydrostaticState(
            vor_hat=state.vor_hat.replace(data=zero_3d),
            div_hat=state.div_hat.replace(data=zero_3d),
            T_hat=state.T_hat.replace(data=sh_analysis_3d(grid, dT)),
            lnps_hat=state.lnps_hat.replace(
                data=jnp.zeros_like(state.lnps_hat.data)),
            phis_hat=state.phis_hat.replace(
                data=jnp.zeros_like(state.phis_hat.data)),
            tracers=tracers_tend,
        )

    physics_fn._wants_forcing = True
    physics_fn._wants_phys_state_ro = True
    return physics_fn


# ===========================================================================
# Non-hydrostatic Compressible Euler
# ===========================================================================

def _make_nonhydrostatic_turbulence(
    turbulence_config: TurbulenceConfig,
    dt: float,
) -> Callable:
    """Create turbulence physics_fn for CompressibleEulerModel.

    Signature: (state, grid, height_coord, terrain_metric, phys_state=None)
               -> (NonHydrostaticTendencies, tke_out)

    When *phys_state* (a ``PhysicsState``) is passed, TKE is read from
    ``phys_state.tke`` and the updated TKE is returned as the second
    element of the result tuple.
    """
    scheme_name, turb_fn, scheme_config = get_turbulence_fn(turbulence_config)
    needs_tke = turbulence_scheme_traits(scheme_name).carries_energy
    carry_field = turbulence_carry_field(scheme_name, scheme_config)
    if scheme_name == "icon_turb":
        raise NotImplementedError(
            "ICON turbulence requires a dynamics driver that persists PhysicsState. "
            "The nonhydrostatic CD-grid driver discards it after every physics call.")
    if carry_field == "sfclay":
        # R4 vote J4: this driver drops the returned PhysicsState, so the WRF
        # surface-layer carry would re-initialise every step.
        raise NotImplementedError(
            "YSU turbulence (WRF surface layer + YSU) carries the surface-layer "
            "state in PhysicsState.sfclay, which the nonhydrostatic CD-grid "
            "driver discards after every physics call. Use "
            "model_type='hydrostatic', 'mpas' or 'spectral_pe'.")
    if carry_field in ("qke", "clubb_moments"):
        # Phase C codex iter-3 high: the nonhydrostatic CD-grid dynamics
        # driver drops the returned ``PhysicsState`` after every
        # physics call (see ``slow_tendency_fn`` in
        # ``compressible_euler_cdgrid.py``), so an evolved prognostic carry
        # (qke, or the prognostic-CLUBB moments) would silently re-initialise
        # on every step.  Fail fast at factory time until phys_state is
        # threaded through the nonhydrostatic step path (out of Phase C scope).
        _what = "MYNN-2.5" if carry_field == "qke" else "prognostic CLUBB"
        raise NotImplementedError(
            f"{_what} turbulence requires a dynamics driver that "
            "persists PhysicsState across steps.  The current "
            "nonhydrostatic CD-grid driver discards the returned "
            f"phys_state, which would silently re-initialise the {carry_field} "
            "carry on every step.  Use ``model_type='hydrostatic'`` "
            f"for {_what} (MPAS turbulence is not yet wired up); tracking issue: thread "
            "PhysicsState through the nonhydrostatic step path."
        )

    def physics_fn(
        state: NonHydrostaticState,
        grid: CubedSphereGrid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
        phys_state=None,
    ):
        tke_out = None
        theta_p = state.theta_prime.data
        rho_p = state.rho_prime.data
        u_data = state.u.data
        v_data = state.v.data
        tracers = state.tracers.data

        theta_0 = height_coord.theta_ref
        rho_0 = height_coord.rho_ref

        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p,
            rho_0 + rho_p,
        )

        p = pressure_from_eos(rho_total, theta_total)
        # Exner Pi = (p/p_ref)^kappa via the canonical helper (adds the 1 Pa
        # AD-safe pressure floor; identical forward for any physical p).
        exner = _exner_function(p)
        T = theta_total * exner

        nlev = height_coord.n_levels
        shape_3d = theta_p.shape
        shape_w = state.w.data.shape
        shape_2d = state.phis.data.shape
        n_tracers = tracers.shape[-1] if tracers.ndim >= 5 else 0

        dims_3d = ("face", "x", "y", "level")
        dims_w = ("face", "x", "y", "level_half")
        dims_2d = ("face", "x", "y")
        dims_tr = ("face", "x", "y", "level", "tracer")

        ncol = shape_2d[0] * shape_2d[1] * shape_2d[2]
        # Mirror the hydrostatic bridge: pin defaulted allocations to the
        # state precision so x64-default zeros do not poison the column
        # path.
        _state_dtype = T.dtype
        _phis_dtype = state.phis.data.dtype

        if turb_fn is None:
            return NonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_turb", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_turb", dims=dims_3d, units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_turb", dims=dims_w, units="m/s^2"),
                dtheta_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dtheta_prime_dt_turb", dims=dims_3d, units="K/s"),
                drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_turb", dims=dims_3d, units="kg/m^3/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_turb", dims=dims_2d, units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(tracers), name="dtracers_dt_turb", dims=dims_tr, units="1/s"),
            ), tke_out

        # Use terrain-aware heights for NH columns.
        z_full = terrain_metric.z_full_3d.reshape(ncol, nlev)
        z_half = terrain_metric.z_half_3d.reshape(ncol, nlev + 1)

        # Interface pressure from evolving column state (not fixed reference).
        p_half = reconstruct_half_level_pressure_hydrostatic(
            p_full=p,
            rho_full=rho_total,
            z_half=terrain_metric.z_half_3d,
        ).reshape(ncol, nlev + 1)

        # Reshape to columns
        T_col = T.reshape(ncol, nlev)
        u_col = u_data.reshape(ncol, nlev)
        v_col = v_data.reshape(ncol, nlev)
        p_full_col = p.reshape(ncol, nlev)
        rho_col = rho_total.reshape(ncol, nlev)

        q_v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)
        if n_tracers > 0:
            q_v_col = tracers[..., 0].reshape(ncol, nlev)

        T_sfc = _resolve_T_sfc(T_col, phys_state)
        q_sfc = saturation_specific_humidity(T_sfc, p_full_col[:, -1])

        # A per-step prescribed surface flux (a diurnal cycle the run-constant
        # config scalar cannot carry) enters here; identity without one.
        step_config = _resolve_prescribed_surface_fluxes(
            scheme_config, phys_state, rho_col)

        if needs_tke:
            tke_in = _read_turb_carry(
                phys_state, carry_field, ncol, nlev, scheme_config, _state_dtype)
            turb_out, tke_new = turb_fn(
                u_col, v_col, T_col, q_v_col, tke_in,
                p_full_col, p_half, z_full, z_half,
                T_sfc, q_sfc, rho_col, dt, step_config,
            )
            tke_out = tke_new
        else:
            turb_out = turb_fn(
                u_col, v_col, T_col, q_v_col,
                p_full_col, p_half, z_full, z_half,
                T_sfc, q_sfc, rho_col, dt, step_config,
            )

        du_dt = turb_out.du_dt.reshape(shape_3d)
        dv_dt = turb_out.dv_dt.reshape(shape_3d)
        dT_dt = turb_out.dT_dt.reshape(shape_3d)
        dtheta_prime_dt = dT_dt / jnp.clip(exner, 1e-6, None)

        dtracers = jnp.zeros_like(tracers)
        if n_tracers > 0:
            dq_v_dt = turb_out.dq_v_dt.reshape(shape_3d)
            dtracers = dtracers.at[..., 0].set(dq_v_dt)

        tendencies = NonHydrostaticTendencies(
            du_dt=Field(data=du_dt, name="du_dt_turb", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=dv_dt, name="dv_dt_turb", dims=dims_3d, units="m/s^2"),
            dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_turb", dims=dims_w, units="m/s^2"),
            dtheta_prime_dt=Field(data=dtheta_prime_dt, name="dtheta_prime_dt_turb", dims=dims_3d, units="K/s"),
            drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_turb", dims=dims_3d, units="kg/m^3/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_turb", dims=dims_2d, units="m^2/s^3"),
            dtracers_dt=Field(data=dtracers, name="dtracers_dt_turb", dims=dims_tr, units="1/s"),
        )
        return tendencies, _carry_update_with_cloud_fraction(
            carry_field, tke_out, turb_out)

    def reset_state():
        return None

    physics_fn.reset_state = reset_state
    return physics_fn


# ===========================================================================
# Spectral PE
# ===========================================================================

def _make_spectral_pe_turbulence(
    turbulence_config: TurbulenceConfig,
    dt: float,
    *,
    f_land=None,
    cloud_config=None,
) -> Callable:
    """Create turbulence physics_fn for SpectralPEModel.

    Signature: (state, grid, sigma_coord, grid_fields=None, phys_state=None)
               -> (SpectralHydrostaticState, tke_out)

    When *phys_state* (a ``PhysicsState``) is passed, TKE is read from
    ``phys_state.tke`` and the updated TKE is returned as the second
    element of the result tuple.
    """
    scheme_name, turb_fn, scheme_config = get_turbulence_fn(turbulence_config)
    needs_tke = turbulence_scheme_traits(scheme_name).carries_energy
    carry_field = turbulence_carry_field(scheme_name, scheme_config)
    # CLUBB liquid partition (CAM clubb_intr): the closure is SEEDED with the
    # host cloud liquid and returns its own diagnosed liquid as ``dq_c_dt``,
    # paired with a vapour tendency that has had exactly that water removed.
    # Both halves are routed below; the pair conserves total water and the
    # condensation heating already rides ``dT_dt``. Static Python (build-time)
    # so a state that cannot hold the pair is refused before any trace.
    _liquid_partition = (bool(turbulence_config.liquid_partition)
                         and scheme_name == "clubb")
    if _liquid_partition and carry_field != "clubb_moments":
        # Only the prognostic closure takes the host liquid (clubb.py's
        # ``clubb_turbulence_prognostic`` has the ``q_c`` argument; the
        # diagnostic entry does not), so a diagnostic selection would seed
        # nothing and write its rcm back over a tracer the closure never saw.
        raise ValueError(
            "TurbulenceConfig.liquid_partition needs the PROGNOSTIC CLUBB closure "
            "(CLUBBConfig.prognostic=True): the diagnostic entry point takes "
            f"no host cloud liquid. Resolved carry={carry_field!r}, "
            f"scheme={scheme_name!r}.")
    if carry_field == "qke":
        # MYNN-2.5 stays refused on this lane. The mechanism below is not
        # carry-specific, so it would probably work -- but "probably" is not a
        # measurement, and nothing exercises qke here. Lift it with its own
        # continuity test, not as a side effect of the CLUBB one.
        raise NotImplementedError(
            "MYNN-2.5 turbulence carries a prognostic qke on a spectral PE "
            "lane that has no test pinning the carry across steps. Use "
            "``model_type='hydrostatic'``, or add the continuity test "
            "(tests/unit/test_spectral_prognostic_clubb_carry.py is the "
            "pattern) before enabling it here.")
    # Prognostic CLUBB used to be refused alongside it, because the spectral
    # lane dropped the returned PhysicsState and the moments would have
    # re-initialised every step. What is true NOW, consumer by consumer:
    #   * the TRAINING rollout threads it: spectral_rollout scans
    #     (state, rad_cache, phys_state) whenever the physics_fn carries the
    #     with_phys_state / init_phys_state markers, which the classical
    #     factory attaches. This is the lane the AMIP-matched WB arm runs.
    #   * the MODEL's step() threads it on the LEAPFROG path only; under
    #     ssp_rk3 physics is evaluated per sub-stage, where a per-step carry is
    #     ill-defined, and ``refuse_unthreaded_stateful_physics`` still refuses
    #     there. That guard protects the RK3 model path, not this one.
    #   * a caller that threads NOTHING is refused per step below, rather than
    #     silently re-seeding.
    # The NONHYDROSTATIC lane keeps its own refusal: that driver still drops
    # the state.

    icon_vdiff = scheme_name == "icon_vdiff"

    def physics_fn(state, grid, sigma_coord, grid_fields=None, phys_state=None, forcing=None):
        tke_out = None

        # Transform spectral state to grid space (or reuse precomputed fields).
        fields = grid_fields
        if fields is None:
            fields = spectral_pe_to_grid(state, grid, sigma_coord)
        u = fields['u']         # (n_lat, n_lon, nlev)
        v = fields['v']
        T = fields['T']
        p_s = fields['p_s']     # (n_lat, n_lon)

        nlev = sigma_coord.n_levels
        n_lat, n_lon = p_s.shape

        # Pressure at full and half levels
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        # Reshape to columns
        ncol = n_lat * n_lon
        T_col = T.reshape(ncol, nlev)
        u_col = u.reshape(ncol, nlev)
        v_col = v.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)
        # Pin the column-physics dtype to the gridded state precision so
        # we never silently flow x64 zeros into the column path.
        _state_dtype = T.dtype
        # Water vapour from the state's tracer pytree, exactly as the
        # hydrostatic / MPAS / cubed-sphere bridges above do.  This lane
        # used to hand the scheme a hard-coded ZERO humidity column: the
        # turbulence closure then saw a bone-dry atmosphere (no moist
        # buoyancy in w'thv', a PDF cloud fraction computed from q_v = 0)
        # and its surface latent flux was evaluated against q_v = 0, i.e.
        # the largest moisture gradient the bulk formula can produce.
        # Clipped at zero on the way in, matching the microphysics bridge.
        _qc_col = None
        if _liquid_partition:
            # BOTH halves, as on the MPAS bridge: the vapour block below
            # substitutes zeros for a missing 'q_v', so a state carrying
            # liquid but no vapour would evaporate liquid into a tendency
            # nothing applies -- water destroyed, silently.
            _missing = [n for n in ("q_v", "q_c")
                        if state.tracers is None or n not in state.tracers]
            if _missing:
                raise ValueError(
                    "TurbulenceConfig.liquid_partition exchanges water between the "
                    f"vapour and liquid tracers, and {_missing} is not carried "
                    "by this spectral state. Both must exist, or the half that "
                    "is missing is destroyed. Carry them, or switch the "
                    "partition off.")
            _qc_raw = state.tracers["q_c"]
            _qc_col = (_qc_raw.data if hasattr(_qc_raw, "data")
                       else _qc_raw).reshape(ncol, nlev)
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = jnp.maximum(_qv_data.reshape(ncol, nlev), 0.0)
        else:
            q_v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)

        zero_3d = jnp.zeros_like(state.vor_hat.data)
        zero_2d = jnp.zeros_like(state.lnps_hat.data)

        if turb_fn is None:
            return SpectralHydrostaticState(
                vor_hat=state.vor_hat.replace(data=zero_3d),
                div_hat=state.div_hat.replace(data=zero_3d),
                T_hat=state.T_hat.replace(data=jnp.zeros_like(state.T_hat.data)),
                lnps_hat=state.lnps_hat.replace(data=zero_2d),
                phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
            ), tke_out

        # Heights and density (moist form — audit 2026-05-12 MEDIUM #8).
        z_full, z_half = _compute_heights_from_sigma(T_col, p_half_col, q_v=q_v_col)
        rho = _compute_rho(T_col, p_full_col, q_v=q_v_col)

        if scheme_name == "icon_turb":
            if forcing is None or forcing.get("T_sfc") is None:
                raise ValueError("ICON turbulence requires host forcing['T_sfc']")
            T_sfc = jnp.broadcast_to(jnp.asarray(forcing["T_sfc"]).reshape(-1), (ncol,))
            q_sfc = saturation_specific_humidity(T_sfc, p_s.reshape(ncol))
        else:
            T_sfc = _resolve_T_sfc(T_col, phys_state)
            q_sfc = saturation_specific_humidity(T_sfc, p_full_col[:, -1])
        # A per-step prescribed surface flux (a diurnal cycle the run-constant
        # config scalar cannot carry) enters here; identity without one.
        step_config = _resolve_prescribed_surface_fluxes(
            scheme_config, phys_state, rho)

        if scheme_name == "icon_turb":
            turb_out, tke_out = _run_icon_turbulence(
                step_config, phys_state, u=u, v=v, temperature=T_col, q_v=q_v_col,
                q_c=_icon_cloud_liquid(state.tracers, T_col.shape),
                p_full=p_full_col, p_half=p_half_col, z_full=z_full, z_half=z_half,
                rho=rho, T_sfc=T_sfc, q_sfc=q_sfc, grid=grid, coord=sigma_coord, dt=dt,
                forcing=forcing, land_frac=f_land,
            )
        elif icon_vdiff:
            if forcing is not None and forcing.get("T_sfc") is None and forcing.get("sst") is not None:
                forcing = {**forcing, "T_sfc": forcing["sst"]}
            turb_out, tke_out = _icon_vdiff_grid_step(
                grid, state.tracers, fields["phis"], phys_state, forcing,
                cloud_config, step_config, dt, u_col, v_col, T_col, q_v_col,
                p_full_col, p_half_col, z_full, z_half, rho, T_sfc)
        elif needs_tke:
            if carry_field == "clubb_moments" and phys_state is None:
                # Seeding fresh here would look like a working run and be a
                # memoryless one: the moments would restart from the floor
                # every step. A caller on this lane must thread the carry (the
                # markers on the classical factory do).
                raise ValueError(
                    "prognostic CLUBB on the spectral PE lane was called "
                    "without a physics state, so its moments would re-seed "
                    "every step. Thread the carry (spectral_rollout does this "
                    "through the with_phys_state/init_phys_state markers), or "
                    "select diagnostic CLUBB.")
            tke_in = _read_turb_carry(
                phys_state, carry_field, ncol, nlev, scheme_config, _state_dtype)
            _liq_kw = {"q_c": _qc_col} if _liquid_partition else {}
            turb_out, tke_new = turb_fn(
                u_col, v_col, T_col, q_v_col, tke_in,
                p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config, **_liq_kw,
                # Gaussian latitudes [rad] (n_lat,), lat-major like the columns.
                **_prognostic_clubb_lat_kwargs(
                    carry_field, lambda: jnp.repeat(grid.lat, n_lon)),
                **_clubb_mf_kwargs(turbulence_config, phys_state, ncol),
                # lat-major (n_lat*n_lon,) like the columns (vote J5)
                **_ysu_lane_kwargs(carry_field, ncol, land_fraction=grid.land_frac,
                                   cell_area=grid.grid_area),
            )
            tke_out = tke_new
        else:
            # No land-flux hand-over on this lane (see the hydrostatic closure).
            _liq_kw = {"q_c": _qc_col} if _liquid_partition else {}
            turb_out = turb_fn(
                u_col, v_col, T_col, q_v_col,
                p_full_col, p_half_col, z_full, z_half,
                T_sfc, q_sfc, rho, dt, step_config, **_liq_kw,
                **_smagorinsky_condensate_kwargs(
                    scheme_name, state.tracers, (ncol, nlev)),
            )

        # Reshape tendencies to grid space
        du_dt = turb_out.du_dt.reshape(n_lat, n_lon, nlev)
        dv_dt = turb_out.dv_dt.reshape(n_lat, n_lon, nlev)
        dT_dt = turb_out.dT_dt.reshape(n_lat, n_lon, nlev)

        # Exact left-inverse of the dycore's wind synthesis: the plain
        # Bourke oc2/dmu analysis amplifies a pole-row tendency ~6x per
        # pass, which the macmic sub-cycle compounds into a blow-up (#976).
        dvor_hat, ddiv_hat = vordiv_from_uv_exact_3d(grid, du_dt, dv_dt)

        # Temperature tendency to spectral
        dT_hat = sh_analysis_3d(grid, dT_dt)

        # Moisture tendency [kg/kg/s], positive = moistening, the same
        # sign convention the hydrostatic and MPAS bridges export.  Without
        # this the boundary layer moved momentum and heat but NOT water:
        # surface evaporation and vertical moisture mixing were computed by
        # the scheme and then discarded, so no turbulent flux of water
        # vapour reached the dycore on the spectral lane.  Untouched tracer
        # keys are mirrored as zeros so the combined wrapper's per-key
        # accumulation and the RK tree-map see a complete pytree.
        tracers_tend = None
        if state.tracers is not None:
            dq_v_dt = turb_out.dq_v_dt.reshape(n_lat, n_lon, nlev)
            if _liquid_partition and turb_out.dq_c_dt is None:
                raise ValueError(
                    "TurbulenceConfig.liquid_partition is on but the closure "
                    "returned no cloud-liquid tendency (dq_c_dt is None); the "
                    "vapour tendency has already had that liquid removed, so "
                    "routing only the vapour half would destroy it.")
            dq_c_dt = (turb_out.dq_c_dt.reshape(n_lat, n_lon, nlev)
                       if _liquid_partition or icon_vdiff or scheme_name == "icon_turb" else None)
            tracers_tend = {}
            for name, template in state.tracers.items():
                if name == "q_v":
                    arr = dq_v_dt
                elif name == "q_c" and dq_c_dt is not None:
                    # Paired with the vapour tendency above: together they
                    # conserve total water, so this must land wherever that
                    # one did.
                    arr = dq_c_dt
                elif name == "q_i" and icon_vdiff and turb_out.dq_i_dt is not None:
                    arr = turb_out.dq_i_dt.reshape(T.shape)
                elif hasattr(template, "data"):
                    arr = jnp.zeros_like(template.data)
                else:
                    arr = jnp.zeros_like(template)
                if hasattr(template, "data") and hasattr(template, "replace"):
                    tracers_tend[name] = template.replace(
                        data=arr.astype(template.data.dtype))
                else:
                    tracers_tend[name] = arr.astype(template.dtype)

        tendencies = SpectralHydrostaticState(
            vor_hat=state.vor_hat.replace(data=dvor_hat),
            div_hat=state.div_hat.replace(data=ddiv_hat),
            T_hat=state.T_hat.replace(data=dT_hat),
            lnps_hat=state.lnps_hat.replace(data=zero_2d),
            phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
            tracers=tracers_tend,
        )
        return tendencies, _carry_update_with_cloud_fraction(
            carry_field, tke_out, turb_out)

    def reset_state():
        return None

    if icon_vdiff:
        physics_fn._wants_forcing = True
    physics_fn.reset_state = reset_state
    if scheme_name == "icon_turb":
        physics_fn._wants_forcing = True
    return physics_fn
