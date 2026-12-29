"""Model integration bridge for microphysics.

Provides `make_microphysics_physics()`, a factory that returns a physics
function matching each dynamical core's `step_with_physics` signature.

Supported model types:
- "hydrostatic"  : PrimitiveEquationModel (sigma coordinates)
- "nonhydrostatic": CompressibleEulerModel (z* coordinates)
- "spectral_pe"  : SpectralPEModel (Gaussian grid + sigma coordinates)
"""

from __future__ import annotations

from typing import Callable

import math
import numbers

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    spectral_host_omega,
    spectral_pe_to_grid,
)
from legoesm.atmosphere.dynamics.shared.tracer_positivity import clip_positive
from legoesm.atmosphere.physics._shared import (
    compute_heights_from_sigma,
    diagnose_grid_w_from_omega,
    zero_like_tracers,
)
from legoesm.atmosphere.physics.clouds.cloud_fraction import (
    cam6_ice_stratus_fraction,
    cam_chem_tropopause_level,
)
from legoesm.atmosphere.physics.convection.integration import (
    diagnose_omega_columns_hydrostatic,
    land_fraction_for_columns,
)
from legoesm.atmosphere.physics.gradient import (
    apply_kernel_backward,
    require_default_gradient,
    require_factory_scope,
    require_gradient_targets,
)
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    boutle2014_relvar,
    check_boutle2014_cell_size,
    mg2_absent_gradient_gate,
    mg2_number_floor,
)
from legoesm.atmosphere.physics.microphysics.arg_activation import (  # noqa: E501
    ActivationConfig,
    activated_nc_field,
)
from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import (
    Cam6AerosolActivation,
    aerosol_at_model_levels,
    cloudborne_mode_share,
)
from legoesm.atmosphere.physics.microphysics.cam6_cirrus_aerosol import (
    cirrus_aerosol_at_model_levels,
)
from legoesm.atmosphere.physics.microphysics.cam6_dropmixnuc import (
    cam6_microp_aero_inputs,
    cam6_microp_aero_npccn,
)
from legoesm.atmosphere.physics.microphysics.cam6_hetfrz_classnuc import cam6_hetfrz_rates
from legoesm.atmosphere.physics.microphysics.cam6_ndrop_bam import (
    Cam6BulkActivation,
    cam6_bulk_contact_nacon,
    cam6_bulk_npccn,
)
from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import cam6_naai, wsubi_from_wp2
from legoesm.atmosphere.physics.microphysics.config import (
    MICROPHYSICS_PRECISION_MODULE,
    RELVAR_SCHEMES,
    MicrophysicsConfig,
    condensate_mass_slots,
    resolve_warm_rain_scheme,
    require_condensate_slots,
)
from legoesm.atmosphere.physics.microphysics.fast_sbm.column import (
    fast_sbm_microphysics,
)
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_graupel_microphysics
from legoesm.atmosphere.physics.microphysics.icon_cloudice import icon_cloudice_microphysics
from legoesm.atmosphere.physics.microphysics.icon_cloudice2mom import (
    icon_cloudice2mom_microphysics,
    icon_tropics_mask,
)
from legoesm.atmosphere.physics.microphysics.icon_graupel import icon_graupel_microphysics
from legoesm.atmosphere.physics.microphysics.ifs_cloudsc import (
    CloudscConvection,
    ifs_cloudsc_microphysics,
)
from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
from legoesm.atmosphere.physics.microphysics.ml_emulator import (
    MicrophysicsEmulator,
    ml_microphysics,
)
from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
from legoesm.atmosphere.physics.microphysics.p3 import p3_microphysics
from legoesm.atmosphere.physics.microphysics.sdm import sdm_microphysics
from legoesm.atmosphere.physics.microphysics.seifert_beheng import seifert_beheng_microphysics
from legoesm.atmosphere.physics.microphysics.sundqvist import sundqvist_microphysics
from legoesm.atmosphere.physics.microphysics.thompson import thompson_microphysics
from legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam6_bulk_aerosol_optics import (
    cam6_radiation_aerosol_mmr,
)
from legoesm.atmosphere.physics.thermodynamics import (
    pressure_from_eos,
    reconstruct_half_level_pressure_hydrostatic,
    sanitize_theta_rho,
)
from legoesm.atmosphere.physics.turbulence.integration import mpas_host_omega
from legoesm.core.conservation import WATER_MASS_SPECIES
from legoesm.core.field import Field
from legoesm.core.precision import with_precision_override
from legoesm.core.state import (
    HOST_OMEGA_FORCING_KEY,
    HydrostaticState,
    HydrostaticTendencies,
    MPASNonHydrostaticState,
    MPASNonHydrostaticTendencies,
    NonHydrostaticState,
    NonHydrostaticTendencies,
    PlaneNonHydrostaticState,
    PlaneNonHydrostaticTendencies,
)
from legoesm.core.tracers import (
    N_INACT_PACKED_SLOT,
    N_INACT_TRACER,
    THOMPSON_AEROSOL_SCHEME,
    THOMPSON_AEROSOL_TRACERS,
    make_full_moisture_registry,
    option_tracer_slots,
    option_tracers,
)
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.gaussian import sh_analysis_3d
from legoesm.grids.vertical import (
    HeightCoordinate,
    HybridSigmaPressureCoordinate,
    SigmaCoordinate,
    TerrainMetric,
    compute_pressure_velocity,
    compute_sigma_dot_and_total,
)


def _with_kernel_precision(select):
    """Wrap the kernel ``select`` returns in :func:`with_precision_override`
    for ``MICROPHYSICS_PRECISION_MODULE`` (None kept)."""
    def get(config):
        name, fn, scheme_config = select(config)
        if fn is not None:
            fn = with_precision_override(MICROPHYSICS_PRECISION_MODULE)(fn)
        return name, fn, scheme_config
    get.__doc__ = select.__doc__
    return get


@_with_kernel_precision
def _get_microphysics_fn(config: MicrophysicsConfig):
    """Select the microphysics backend based on config.scheme.

    Returns
    -------
    scheme_name : str
    micro_fn : callable or None
        wrapped by :func:`with_precision_override` for
        ``MICROPHYSICS_PRECISION_MODULE``
    scheme_config : NamedTuple or None
    """
    if config.scheme == "kessler":
        return "kessler", kessler_microphysics, config.kessler
    elif config.scheme == "sundqvist":
        return "sundqvist", sundqvist_microphysics, config.sundqvist
    elif config.scheme == "seifert_beheng":
        if config.seifert_beheng.variant not in ("gsam_m2005", "icon_2mom"):
            raise ValueError(f"Unknown Seifert-Beheng variant: {config.seifert_beheng.variant!r}")
        return "seifert_beheng", seifert_beheng_microphysics, config.seifert_beheng
    elif config.scheme == "morrison":
        return "morrison", morrison_microphysics, config.morrison
    elif config.scheme == "thompson":
        return "thompson", thompson_microphysics, config.thompson
    elif config.scheme == "thompson_aerosol":
        return "thompson_aerosol", thompson_microphysics, config.thompson_aerosol
    elif config.scheme == "p3":
        return "p3", p3_microphysics, config.p3
    elif config.scheme == "sdm":
        return "sdm", sdm_microphysics, config.sdm
    elif config.scheme == "fast_sbm":
        return "fast_sbm", fast_sbm_microphysics, config.fast_sbm
    elif config.scheme == "ml_emulator":
        return "ml_emulator", ml_microphysics, config.ml_emulator
    elif config.scheme == "ifs_cloudsc":
        return "ifs_cloudsc", ifs_cloudsc_microphysics, config.ifs_cloudsc
    elif config.scheme == "icon_graupel":
        return "icon_graupel", icon_graupel_microphysics, config.icon_graupel
    elif config.scheme == "icon_cloudice":
        return "icon_cloudice", icon_cloudice_microphysics, config.icon_cloudice
    elif config.scheme == "icon_cloudice2mom":
        return "icon_cloudice2mom", icon_cloudice2mom_microphysics, config.icon_cloudice2mom
    elif config.scheme == "icon_aes_graupel":
        return "icon_aes_graupel", icon_aes_graupel_microphysics, config.icon_aes_graupel
    elif config.scheme == "none":
        return "none", None, None
    else:
        raise ValueError(f"Unknown microphysics scheme: {config.scheme!r}")


def get_microphysics_fn(config: MicrophysicsConfig):
    """Public scheme dispatch: ``config.scheme`` → ``(scheme_name, micro_fn,
    scheme_config)``. The swappable per-scheme tendency interface — used by the
    grid adapters here AND external dycores (e.g. the spectral plane LES) so no
    caller imports the private ``_get_microphysics_fn``."""
    return _get_microphysics_fn(config)


# --- Droplet-number storage convention (one place, every lane) -------------
# The dycores advect every tracer with a MASS-MIXING-RATIO operator: the
# quantity is invariant following a parcel.  A per-VOLUME number density is
# not — number conservation in a material volume carries a divergence term the
# operator drops — so a per-volume N_c/N_r advected that way drifts against its
# own mass, and the diagnosed droplet size q*rho/N goes wrong by the density
# change along the trajectory.
#
# So cloud and rain number are STORED and TRANSPORTED per MASS [1/kg], exactly
# as ice number always has been, and converted to the per-VOLUME [1/m^3] the
# microphysics formulas and the radiation effective-radius coupling expect only
# at the bridge, where rho is already in hand.  Ratios of two per-mass scalars
# are then transport-invariant, which is the property the size diagnosis needs.
#
# The alternative — freezing N_c/N_r in place — was tried and is worse: it
# leaves the mass moving while the number stays, so the size error is O(1)
# rather than bounded by the density change.
_PER_MASS_NUMBER_SPECIES = ("N_c", "N_r")


def number_per_mass_to_per_volume(n_per_mass, rho):
    """Stored [1/kg] -> the [1/m^3] the microphysics formulas expect."""
    return n_per_mass * rho


def number_per_volume_to_per_mass(n_per_volume, rho):
    """Microphysics [1/m^3] -> the [1/kg] that transports like a mixing ratio.

    EXACT for a tendency, not an approximation.  What the schemes return is a
    process RATE — activation, collection, evaporation — with no dilution term
    in it, and the air mass of a parcel does not change, so dividing by rho is
    the whole conversion.  Writing the chain rule
    ``d(N/rho)/dt = (dN/dt)/rho - (N/rho^2) drho/dt`` and keeping the second
    term would DOUBLE-COUNT dilution: that term is what cancels the ``-N div(u)``
    the material derivative of a per-volume density carries, and the rate does
    not contain it.  The dycore's mixing-ratio advection carries the density
    change instead (GLM review, 2026-08-14).

    The residual is ordinary operator splitting — the rate is evaluated at the
    start-of-step density — worth about half of ``w*dt/H``: ~1% for stratiform
    ascent at a 1800 s step, and ~15% inside a deep convective core at 300 s,
    where the answer is a shorter physics step, not a chain-rule term.
    """
    return n_per_volume / jnp.maximum(rho, 1.0e-12)


def _min_tracer_slots_for_config(scheme_name: str, scheme_config=None) -> int:
    """Minimum tracer slots for a scheme, including opt-in config features."""
    base_slots = _PLANE_MIN_TRACER_SLOTS[scheme_name]
    cfg = MicrophysicsConfig(scheme=scheme_name, **(
        {} if scheme_config is None else {scheme_name: scheme_config}))
    options = option_tracers(cfg)
    if options:
        return N_INACT_PACKED_SLOT + len(options)
    if (scheme_name == "sdm"
            and getattr(scheme_config, "column_do_coalescence", False)):
        # q_v, q_c, q_r, q_i, q_s, q_g, N_c, N_r. The default SDM column
        # adapter remains condensation-only and needs only q_v/q_c; the
        # reconstructed-box coalescence path writes rain mass and cloud/rain
        # number tendencies, so slot 7 must exist.
        return 8
    if (scheme_name == "morrison"
            and getattr(scheme_config, "warm_rain_incloud", False)):
        # CAM6 MG2 mode: two-moment snow, so slot [9] = N_s (per-mass)
        # carries MG2's prognostic snow number (micro_mg2_0.F90 nsn/nstend).
        return 10
    return base_slots


def min_tracer_slots(scheme_name: str, scheme_config=None) -> int:
    """Public lookup of the minimum tracer-slot count a scheme writes (standard
    slot layout, see ``_PLANE_MIN_TRACER_SLOTS``)."""
    return _min_tracer_slots_for_config(scheme_name, scheme_config)


from legoesm.atmosphere.physics._shared import compute_layer_dz as _compute_heights_from_sigma
from legoesm.atmosphere.physics._shared import compute_rho as _compute_rho
from legoesm.atmosphere.physics._shared import require_height_form


def _incloud_liquid_cloud_fraction(phys_state, q_v_col, T_col, p_full_col,
                                   p_half_col, q_i_col, lat_col, cloud_config,
                                   clubb_config):
    """CAM6 MG2 liquid cloud fraction ``ast = max(alst, aist)``, (ncol, nlev),
    the ramp term of qsatfac (or None) and ``aist``.

    CAM6 micro_mg_cam.F90:1809-1810 liqcldf = ast, with clubb_intr.F90:2575
    ast = max(alst, aist).  ``alst`` is CLUBB's PDF cloud fraction, written
    into the carry by the turbulence sub-step that precedes this one in the
    macmic loop (clubb_tend_cam, then MG2); ``aist`` is cldfrc2m aist_vector
    on the post-CLUBB state (:2556), which is this sub-step's input state.
    With ``cloud_config.cam6_carried_cover`` its stratosphere starts at CAM's
    tropopause of the column, found in the state that entered CLUBB (:1611).
    """
    _cf = (None if phys_state is None
           else getattr(phys_state, "cloud_fraction", None))
    if _cf is None:
        raise ValueError(
            "warm_rain_incloud=True but no cloud_fraction carry "
            "reached the microphysics (needs CLUBB turbulence).")
    # cldfrc2m_do_subgrid_growth: aist's call also returns qsatfac's ramp
    # term (clubb_intr.F90:2556-2558); MG2 completes it into qsfm (:880).
    _sub_growth = bool(getattr(cloud_config, "cam6_do_subgrid_growth", False))
    # Gradient only: a trace has aist = q_i / 1e-7, and Morrison holds that q_i;
    # held here too, or the slope 1e7 stays without the q_i / aist that cancels it.
    q_i_col = mg2_absent_gradient_gate(q_i_col, q_i_col)
    _aist = cam6_ice_stratus_fraction(
        q_v_col, T_col, p_full_col, q_i_col, lat_col, cloud_config,
        p_half_col[:, :-1],
        trop_cloud_top_press=clubb_config.trop_cloud_top_press,
        trop_cloud_taper_lnp_width=clubb_config.trop_cloud_taper_lnp_width,
        troplev=(phys_state.tropopause_level.reshape(T_col.shape[0])
                 if getattr(cloud_config, "cam6_carried_cover", False) else None),
        **({"return_qsatfac": True} if _sub_growth else {}))
    _ramp = None
    if _sub_growth:
        _aist, _ramp = _aist
    return (jnp.maximum(jnp.clip(_cf.reshape(T_col.shape), 0.0, 1.0), _aist),
            _ramp, _aist)


def _check_incloud_cloud_config(scheme_config, cloud_config,
                                clubb_config, scheme_name) -> bool:
    _incloud = bool(getattr(scheme_config, "warm_rain_incloud", False))
    if _incloud and getattr(cloud_config, "scheme", None) != "cam6_clubb":
        raise ValueError(
            "warm_rain_incloud=True uses CAM6's ast = max(alst, aist); the "
            "ice-stratus fraction needs the cam6_clubb cloud config, got "
            f"{getattr(cloud_config, 'scheme', None)!r}.")
    if getattr(cloud_config, "cam6_do_subgrid_growth", False) and not (
            scheme_name == "morrison" and _incloud):
        raise ValueError(
            "CloudConfig.cam6_do_subgrid_growth feeds MG2's qsfm and is read "
            "only by morrison with warm_rain_incloud=True (silently inert "
            "otherwise).")
    if getattr(cloud_config, "cam6_carried_cover", False) and not _incloud:
        raise ValueError(
            "CloudConfig.cam6_carried_cover: the ice cover is carried from "
            "morrison with warm_rain_incloud=True; without it nothing writes it.")
    if _incloud and clubb_config is None:
        raise ValueError(
            "warm_rain_incloud=True needs the run's CLUBBConfig "
            "(clubb_config): CAM zeroes aist above CLUBB's top_lev "
            "(clubb_intr.F90:2535); got None.")
    return _incloud


def make_microphysics_physics(
    microphysics_config: MicrophysicsConfig,
    model_type: str = "hydrostatic",
    dt: float = 300.0,  # coeff-ok: default physics timestep [s]
    cloud_config=None,
    clubb_config=None,
    relvar_from_clubb: bool = False,
    cam6_activation=None,
    cirrus_aerosol=None,
    gradient=None,
    hetfrz_aerosol=None,
    height_form: str = "pressure_thickness",
    *, condensate_slots=None,
) -> Callable:
    """Create a physics function for microphysics matching a model's signature.

    ``condensate_slots`` (``model_type="plane"`` only): the plane core's
    ``CompressibleEulerConfig.condensate_slots``; must equal the scheme's
    declared condensate-mass slots (``None`` = the standard slots 1-5).

    Parameters
    ----------
    microphysics_config : MicrophysicsConfig
        Microphysics configuration (selects scheme).
    model_type : str
        One of "hydrostatic", "nonhydrostatic", "spectral_pe".
    dt : float
        Model time step [s].
    cloud_config : CloudConfig, optional
        The run's cloud config (scheme ``cam6_clubb``); read only by Morrison
        ``warm_rain_incloud`` for the CAM6 ice-stratus fraction ``aist``.
    clubb_config : CLUBBConfig, optional
        The run's CLUBB config; ``warm_rain_incloud`` requires it (raises if
        None): aist is zeroed above CLUBB's top (clubb_intr.F90:2535).
    relvar_from_clubb : bool
        Read the per-cell ``PhysicsState.relvar`` CLUBB wrote in the same
        macmic sub-step (CAM6 pbuf RELVAR) into Morrison ``kk2000_cam6``.
        hydrostatic/mpas lanes only.
    cam6_activation : Cam6AerosolActivation, optional
        Start-up constants of CAM6 prescribed-aerosol droplet activation;
        required by Morrison ``prognostic_droplet_number`` (mpas lane), which
        then reads ``forcing["cam6_aerosol"]`` every step.
    gradient : PhysicsGradientConfig, optional
        Derivative treatment (``PhysicsConfig.gradient``): the Morrison
        kernel's backward override.  hydrostatic/mpas lanes only.
    hetfrz_aerosol : cam6_hetfrz_classnuc.HetfrzSetup, optional
        Start-up constants of the CNT freezing aerosol; required by, and read
        only under, Morrison ``cirrus_mixed_phase_standin="cam6_hetfrz"``
        (hydrostatic/mpas lanes), which then reads
        ``forcing["hetfrz_aerosol"]`` every step.

    Returns
    -------
    Callable
        Physics function with the correct signature for the model.
    """
    # ``model_type="mpas"`` reuses the hydrostatic factory: the
    # ``_make_hydrostatic_microphysics`` bridge reshapes
    # ``(*shape_2d, nlev)`` to ``(ncol, nlev)`` and never references
    # grid lat/lon — works identically for cubed-sphere ``(face, n, n)``,
    # lat-lon ``(n_lat, n_lon)``, and MPAS Voronoi ``(nCells,)``.
    if relvar_from_clubb and model_type not in ("hydrostatic", "mpas"):
        raise ValueError(
            f"relvar_from_clubb=True on model_type={model_type!r}: only the "
            "hydrostatic/mpas lane forwards CLUBB's per-cell relvar to "
            "microphysics; this lane would silently use the constant.")
    require_relvar_for_kk2000_cam6(microphysics_config, relvar_from_clubb)
    require_relvar_scheme_lane(microphysics_config, model_type)
    require_height_form(height_form, model_type)
    if getattr(cloud_config, "cam6_carried_cover", False) and model_type != "mpas":
        raise ValueError("CloudConfig.cam6_carried_cover runs on the MPAS lane only; "
                         f"got model_type={model_type!r}.")
    if model_type not in ("hydrostatic", "mpas"):
        require_default_gradient(gradient, f"the {model_type!r} microphysics lane")
    elif gradient is not None:
        # this factory's own target only: a Morrison override needs Morrison
        require_factory_scope(gradient, "microphysics")
        require_gradient_targets(gradient, modules={}, sites={},
                                 kernels={"morrison": microphysics_config.scheme == "morrison"})
    if model_type in ("hydrostatic", "mpas"):
        fn = _make_hydrostatic_microphysics(microphysics_config, dt,
                                            cloud_config=cloud_config,
                                            model_type=model_type,
                                            clubb_config=clubb_config,
                                            relvar_from_clubb=relvar_from_clubb,
                                            cam6_activation=cam6_activation,
                                            cirrus_aerosol=cirrus_aerosol,
                                            gradient=gradient,
                                            hetfrz_aerosol=hetfrz_aerosol,
                                            height_form=height_form)
    elif microphysics_config.scheme == THOMPSON_AEROSOL_SCHEME:
        raise ValueError(
            f"microphysics={THOMPSON_AEROSOL_SCHEME!r} runs on the single column and the "
            f"hydrostatic/mpas lanes only (got model_type={model_type!r}): no other lane "
            "starts nwfa and nifa from a profile.")
    elif hetfrz_aerosol is not None:
        raise ValueError(f"hetfrz_aerosol is wired on the hydrostatic/mpas lanes only "
                         f"(got model_type={model_type!r}).")
    elif cirrus_aerosol is not None:
        raise ValueError(f"cirrus_aerosol is wired on the hydrostatic/mpas lanes only "
                         f"(got model_type={model_type!r}).")
    elif model_type == "nonhydrostatic":
        fn = _make_nonhydrostatic_microphysics(microphysics_config, dt)
    elif model_type == "plane":
        fn = _make_plane_microphysics(microphysics_config, dt,
                                      condensate_slots=condensate_slots)
    elif model_type == "mpas_nh":
        fn = _make_mpas_nh_microphysics(microphysics_config, dt)
    elif model_type == "spectral_pe":
        fn = _make_spectral_pe_microphysics(microphysics_config, dt,
                                            cloud_config=cloud_config,
                                            clubb_config=clubb_config)
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            f"Choose from 'hydrostatic', 'nonhydrostatic', 'plane', "
            f"'mpas_nh', 'spectral_pe', 'mpas'."
        )
    return fn


def require_relvar_for_kk2000_cam6(microphysics_config, relvar_wired: bool):
    """Refuse a lane that selects Morrison ``kk2000_cam6`` without wiring
    CLUBB's per-cell relvar (it would run the CAM6 law at a constant)."""
    m = getattr(microphysics_config, "morrison", None)
    if (microphysics_config.scheme == "morrison" and m is not None
            and resolve_warm_rain_scheme(m) == "kk2000_cam6"
            and not relvar_wired):
        raise ValueError(
            "warm_rain_scheme='kk2000_cam6' needs CLUBB's per-cell relvar "
            "(clubb_intr.F90:2416-2425), which only the MPAS/hydrostatic "
            "lane wires, with prognostic CLUBB and its liquid partition "
            "(cld_macmic_num_steps>=2); this lane passes none.  Select "
            "warm_rain_scheme='kk2000' (or another law) here; an unset "
            "warm_rain_scheme resolves to kk2000_cam6 under morrison_flavor="
            "'mg'.")


def require_relvar_scheme_lane(microphysics_config, model_type: str):
    """Refuse a Morrison ``relvar_scheme`` other than the default on any lane
    but MPAS (the only lane that hands CLUBB's cloud fraction and relvar to
    MG2), and a ``boutle_fsd_factor`` that is not a positive finite number;
    otherwise the option would be ignored or replaced silently."""
    m = getattr(microphysics_config, "morrison", None)
    if microphysics_config.scheme != "morrison" or m is None:
        return
    scheme = getattr(m, "relvar_scheme", "cam6_clubb")
    if scheme not in RELVAR_SCHEMES:
        raise ValueError(f"Unknown relvar_scheme {scheme!r}; choose one of {RELVAR_SCHEMES}.")
    if scheme != "cam6_clubb" and model_type != "mpas":
        raise ValueError(
            f"relvar_scheme={scheme!r} is wired on the MPAS lane only; got "
            f"model_type={model_type!r}.")
    def _concrete(v):
        # a concrete array must be a scalar and is checked as its value;
        # tracers pass
        if isinstance(v, jax.Array) and not isinstance(v, jax.core.Tracer):
            if v.size != 1:
                raise TypeError(f"Boutle knobs must be scalars, got shape {v.shape}.")
            return float(v)
        return v
    f, w = _concrete(m.boutle_fsd_factor), _concrete(m.boutle_overcast_ramp_width)
    for name, v in (("boutle_fsd_factor", f), ("boutle_overcast_ramp_width", w)):
        if isinstance(v, bool) or not isinstance(v, (numbers.Real, jax.Array)):
            raise TypeError(f"{name} must be a real number, got {v!r}.")
    if scheme == "cam6_clubb":
        # the Boutle knobs are read by nothing on this path: refuse a set one
        d = type(m)._field_defaults
        for name, v in (("boutle_fsd_factor", f), ("boutle_overcast_ramp_width", w)):
            if isinstance(v, numbers.Real) and v != d[name]:
                raise ValueError(
                    f"{name}={v!r} is read only by relvar_scheme='boutle2014'; "
                    "with 'cam6_clubb' it would be silently inert.")
        return
    if isinstance(f, numbers.Real) and not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"boutle_fsd_factor must be positive and finite, got {f!r}.")
    if isinstance(w, numbers.Real) and not (0.0 <= w < 1.0):
        raise ValueError(f"boutle_overcast_ramp_width must lie in [0, 1), got {w!r}.")


# ===========================================================================
# Hydrostatic PE
# ===========================================================================

_SUNDQVIST_CARRY = ("zc_T_prev", "zc_q_v_prev", "zc_p_s_prev")


def sundqvist_lane_kwargs(scheme_name, grid, ncol, carries_q_i, phys_state=None):
    """Sundqvist's lane inputs: the grid-cell area [m^2] per column (None where
    the grid has none; Sundqvist then raises), whether the lane carries q_i, and
    the gscond previous-step carry from ``phys_state`` (None on a lane that
    threads no PhysicsState; Sundqvist then raises)."""
    if scheme_name != "sundqvist":
        return {}
    area = getattr(grid, "grid_area", None)
    prev = None
    if phys_state is not None:
        prev = {k: jnp.asarray(getattr(phys_state, k)).reshape(
            (ncol,) if k == "zc_p_s_prev" else (ncol, -1)) for k in _SUNDQVIST_CARRY}
    return dict(cell_area=None if area is None else jnp.asarray(area).reshape(ncol),
                carries_q_i=carries_q_i, prev_state=prev)


def sundqvist_carry_update(micro_out, phys_state):
    """The scheme's carry reshaped to the PhysicsState field shapes."""
    return {k: micro_out.carry[k].reshape(getattr(phys_state, k).shape)
            for k in _SUNDQVIST_CARRY}


def require_thompson_tracers(scheme_name, carried, scheme_config=None):
    """Refuse the WRF Thompson port when the state does not carry every
    tracer it writes (vote W1a): the bridges zero-fill an absent tracer and
    drop its tendency, which would silently re-initialise the port's
    particle distributions each step.  ``carried`` = the state's tracer names
    (name-keyed bridges) or its slot count (slot-indexed bridges)."""
    if scheme_name not in ("thompson", THOMPSON_AEROSOL_SCHEME):
        return
    need = make_full_moisture_registry().names[
        :min_tracer_slots(scheme_name, scheme_config)]
    if scheme_name == THOMPSON_AEROSOL_SCHEME:
        need += tuple(t.name for t in THOMPSON_AEROSOL_TRACERS)
    if isinstance(carried, int):
        missing = list(need[carried:])
    else:
        missing = [n for n in need if n not in (carried or ())]
    if missing:
        raise ValueError(
            f"microphysics={scheme_name!r} writes {list(need)}, but the state "
            f"lacks {missing}: their tendencies would be dropped and the "
            "port re-initialised from zeros every step. Carry the full "
            "moisture registry.")


def thompson_lane_kwargs(scheme_name, w_fn):
    """``{"w": w_fn()}`` for the WRF Thompson port, which reads the lane's
    resolved vertical velocity [m/s, (ncol, nlev), up] (votes H2/J6: no zero
    fallback); ``{}`` for every other scheme (``w_fn`` not called), the
    aerosol-aware port included: it gets w with its option tracers."""
    return {"w": w_fn()} if scheme_name == "thompson" else {}


def half_level_w_to_full(w_half, ncol, nlev):
    """Prognostic half-level ``w`` ``(..., nlev+1)`` -> full levels
    ``(ncol, nlev)``, the two-interface mean (as the KF/Kuo bridges)."""
    w = w_half.reshape(ncol, nlev + 1)
    return 0.5 * (w[:, :-1] + w[:, 1:])


def _ice_nuclei_tropics_mask(grid, ncol):
    lat = getattr(grid, "grid_lat", None)
    if lat is None:
        raise ValueError("microphysics='icon_cloudice2mom' requires cell latitude "
                         "(grid.grid_lat in radians) for tropicsmask.")
    return icon_tropics_mask(jnp.asarray(lat).reshape(ncol))


def _packed_ice_nuclei_kwargs(grid, w_half, tracers, ncol, nlev,
                            *, nuclei_slot):
    return dict(
        w=half_level_w_to_full(w_half, ncol, nlev),
        tropicsmask=_ice_nuclei_tropics_mask(grid, ncol),
        n_inact=tracers[..., nuclei_slot].reshape(ncol, nlev),
    )


def _packed_option_inputs(hydrometeors, options, grid, w_half, z_half, tracers,
                          ncol, nlev):
    """Read option tracers and resolved, positive-up top-first interfaces."""
    if not options:
        return hydrometeors, {}
    if "q_h" not in options:
        return hydrometeors, _packed_ice_nuclei_kwargs(
            grid, w_half, tracers, ncol, nlev, nuclei_slot=options[N_INACT_TRACER])

    def read(slot):
        return tracers[..., slot].reshape(ncol, nlev)

    hydrometeors = hydrometeors._replace(**{
        name: read(slot) for name, slot in options.items() if name != N_INACT_TRACER})
    return hydrometeors, dict(
        w_half=w_half.reshape(ncol, nlev + 1), z_half=z_half.reshape(ncol, nlev + 1),
        n_inact=read(options[N_INACT_TRACER]))


def option_tendency(micro_out, name):
    """Read a registered option tracer tendency by its state name."""
    return getattr(micro_out, "dn_inact_dt" if name == N_INACT_TRACER else f"d{name}_dt")


def _write_packed_option_tendencies(dtracers, options, micro_out):
    for name, slot in options.items():
        tendency = option_tendency(micro_out, name).reshape(dtracers.shape[:-1])
        dtracers = dtracers.at[..., slot].set(tendency)
    return dtracers


def _named_option_inputs(hydrometeors, options, state, grid, dz, w, phis,
                         scheme_name):
    """Apply V114/V115 to column geometry when the options include hail."""
    names = tuple(t.name for t in options)
    required = names if "q_h" in names else ("q_v", "q_c", "q_r", "q_i", "q_s", "N_i") + names
    missing = [name for name in required if name not in (state.tracers or {})]
    if missing:
        raise ValueError(f"{scheme_name!r} requires named tracers {missing}.")
    columns = {name: getattr(state.tracers[name], "data", state.tracers[name]).reshape(dz.shape)
               for name in names}
    return continuity_option_inputs(
        hydrometeors, columns, dz, w, phis, getattr(grid, "grid_lat", None), scheme_name)


def continuity_option_inputs(hydrometeors, columns, dz, w, phis, lat, scheme_name):
    """KNOWN DIFFERENCE: continuity-derived w, not resolved.

    Read the registered option columns in per-mass units and apply V114/V115.
    """
    ncol, _ = dz.shape
    if scheme_name == THOMPSON_AEROSOL_SCHEME:
        if phis is None:
            raise ValueError(f"{scheme_name!r} requires surface geopotential for "
                             "WRF's height-dependent aerosol emission.")
        return hydrometeors._replace(**columns), {
            "w": w(), "z_sfc": phis.reshape(ncol) / constants.g}
    kwargs = {N_INACT_TRACER: columns[N_INACT_TRACER]}
    if "q_h" not in columns:
        if lat is None:
            raise ValueError("microphysics='icon_cloudice2mom' requires cell latitude "
                             "(grid.grid_lat in radians) for tropicsmask.")
        kwargs.update(w=w(), tropicsmask=icon_tropics_mask(jnp.asarray(lat).reshape(ncol)))
        return hydrometeors, kwargs
    if phis is None:
        raise ValueError(f"{scheme_name!r} requires surface geopotential to build interface heights.")
    w_full = w()
    w_half = jnp.pad((w_full[..., :-1] + w_full[..., 1:]) * 0.5, ((0, 0), (1, 1)))
    z_half = (phis.reshape(ncol, 1) / constants.g
              + jnp.pad(jnp.cumsum(dz[:, ::-1], axis=-1)[:, ::-1], ((0, 0), (0, 1))))
    hydrometeors = hydrometeors._replace(**{
        name: value for name, value in columns.items() if name != N_INACT_TRACER})
    kwargs.update(w_half=w_half, z_half=z_half)
    return hydrometeors, kwargs


def _hydrostatic_w_for_thompson(state, grid, sigma_coord, phys_state, T_col,
                                p_full_col, q_v_col, ncol, nlev, scheme_name="thompson",
                                *, host_omega=None):
    """KNOWN DIFFERENCE: continuity-derived w, not resolved.

    Reuse the SCM's prescribed large-scale w from PhysicsState.dyn_w_ls.
    Hybrid levels take the dycore's own pressure velocity, converted to w: the
    ``host_omega`` [Pa/s] its lane hands over, on MPAS computed here.
    Pure sigma uses the full continuity omega (vote J1a, as for WRF
    Tiedtke) and converts it with w = -omega/(rho g).
    """
    w_ls = getattr(phys_state, "dyn_w_ls", None)
    if w_ls is not None:
        return w_ls.reshape(ncol, nlev)
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        # Pure sigma keeps the diagnosis below.
        if host_omega is None and hasattr(grid, "edgesOnCell") and state.v is None:
            host_omega = mpas_host_omega(state, grid, sigma_coord)
        if host_omega is None:
            raise ValueError(
                f"microphysics={scheme_name!r} needs w, which this bridge diagnoses by "
                "PURE-sigma continuity; a hybrid coordinate would get a wrong w")
        return diagnose_grid_w_from_omega(
            host_omega.reshape(ncol, nlev), T_col, p_full_col, q_v_col)
    omega = diagnose_omega_columns_hydrostatic(
        state.u.data, None if state.v is None else state.v.data,
        state.p_s.data, grid, sigma_coord, ncol, nlev,
        voronoi=True, full_continuity=True)
    if omega is None and host_omega is not None:   # a column mesh has no divergence
        omega = host_omega.reshape(ncol, nlev)
    if omega is None:
        raise ValueError(
            f"microphysics={scheme_name!r} needs the resolved vertical velocity, "
            "which this bridge diagnoses only on the cubed-sphere, lat-lon "
            "and MPAS grids")
    return diagnose_grid_w_from_omega(omega, T_col, p_full_col, q_v_col)


def _require_spectral_continuity_coordinate(sigma_coord, scheme_name):
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        raise ValueError(
            f"microphysics={scheme_name!r} needs w, which the spectral bridge "
            "diagnoses by PURE-sigma continuity; a hybrid coordinate would "
            "get a wrong w")


def _spectral_w(fields, p_s, sigma_coord, T_col, p_full_col, q_v_col, ncol,
                nlev, scheme_name="thompson"):
    """KNOWN DIFFERENCE: continuity-derived w, not resolved.

    Use the omega the spectral convection bridge builds for Kain-Fritsch
    (vote J6a) from grid divergence. Pure sigma only (vote U11a).
    """
    _require_spectral_continuity_coordinate(sigma_coord, scheme_name)
    div = fields["div"].astype(T_col.dtype)
    sigma_dot, d_tot = compute_sigma_dot_and_total(div, sigma_coord)
    dps_dt = -p_s * d_tot[..., 0] / (1.0 - sigma_coord.sigma_half[0])
    omega = compute_pressure_velocity(sigma_dot, p_s, dps_dt, sigma_coord)
    return diagnose_grid_w_from_omega(omega.reshape(ncol, nlev), T_col,
                                      p_full_col, q_v_col)


#: The advected tracer holding IFS CLOUDSC's prognostic cloud fraction
#: (registry: physics_pipeline.moisture_registry_for).
CLOUDSC_CF_TRACER = "cloud_fraction_ifs"


def _cloudsc_lane_kwargs(state, grid, ncol, forcing, get_tracer):
    """CLOUDSC's lane inputs (votes VC2-VC21): the advected cloud fraction,
    the lane's land fraction (the one CUMASTRN reads) and this step's
    CUMASTRN hand-off ``forcing["ifs_cloudsc_conv"]``.  Each one missing
    raises: CLOUDSC has no meaningful default for any of them."""
    _need = ("q_v", "q_c", "q_i", "q_r", "q_s", CLOUDSC_CF_TRACER)
    _missing = [n for n in _need
                if state.tracers is None or n not in state.tracers]
    if _missing:
        # a missing species would read as zero and its CLOUDSC tendency be
        # dropped, losing the detrainment the convection no longer books
        raise ValueError(
            f"ifs_cloudsc needs the tracers {_need} in the state "
            f"(moisture_registry_for('ifs_cloudsc')); missing {_missing}.")
    conv = None if forcing is None else forcing.get("ifs_cloudsc_conv")
    if not isinstance(conv, CloudscConvection):
        raise ValueError(
            "ifs_cloudsc needs this step's CUMASTRN hand-off "
            "(forcing['ifs_cloudsc_conv'], from convection='bechtold' with "
            "use_ifs_ascent=True and ifs_variant='openifs' in the macmic loop); got "
            f"{type(conv).__name__}.")
    land = land_fraction_for_columns(grid, ncol)
    if land is None:
        raise ValueError(
            "ifs_cloudsc needs the lane's land fraction (grid.land_frac, "
            "CLOUDSC's PLSM); the grid carries none.")
    return dict(cloud_fraction=get_tracer(CLOUDSC_CF_TRACER),
                land_frac=land, conv=conv)


def _make_hydrostatic_microphysics(
    microphysics_config: MicrophysicsConfig,
    dt: float,
    cloud_config=None,
    model_type: str = "hydrostatic",
    clubb_config=None,
    relvar_from_clubb: bool = False,
    cam6_activation=None,
    cirrus_aerosol=None,
    gradient=None,
    hetfrz_aerosol=None,
    height_form: str = "pressure_thickness",
) -> Callable:
    """Create microphysics physics_fn for PrimitiveEquationModel.

    Signature: (state, grid, sigma_coord) -> HydrostaticTendencies
    """
    scheme_name, micro_fn, scheme_config = _get_microphysics_fn(microphysics_config)
    if scheme_name == "morrison":
        micro_fn = apply_kernel_backward("morrison", micro_fn, gradient)
    _sundqvist = scheme_name == "sundqvist"
    is_ml = scheme_name == "ml_emulator"
    _ml_model_cache = [None]

    # Aerosol-CCN specified droplet number (Andreae 2009 AOD->CCN): active
    # only for a specified-Nc scheme (predict_Nc=False) that exposes the
    # ``nc_from_aerosol`` switch (currently Morrison).  When active the
    # per-step traced ``forcing["aerosol_od"]`` fills ``hydrometeors.N_c``
    # so the warm-rain KK2000 ``Nc^-1.79`` autoconversion (second indirect
    # effect) sees the aerosol-driven number instead of the constant Nc_0 —
    # the same fill the coupled (cube/lat-lon) physics_pipeline does.  This
    # is the MPAS / hydrostatic combined-physics half of that wiring.
    _nc_from_aerosol = bool(
        getattr(scheme_config, "nc_from_aerosol", False)
        and not getattr(scheme_config, "predict_Nc", False)
    )

    _incloud = _check_incloud_cloud_config(scheme_config, cloud_config,
                                           clubb_config, scheme_name)
    if _incloud and model_type != "mpas":
        # Checked at build time, not the first step: aist's tropopause
        # switch needs MPAS cell latitudes (mesh.latCell).
        raise ValueError(
            "warm_rain_incloud=True is wired on the MPAS lane only (aist "
            f"needs mesh.latCell); got model_type={model_type!r}.")

    _cloudsc = scheme_name == "ifs_cloudsc"
    options = option_tracers(microphysics_config)
    _relvar_scheme = getattr(scheme_config, "relvar_scheme", "cam6_clubb")
    if _relvar_scheme not in RELVAR_SCHEMES:
        raise ValueError(f"Unknown relvar_scheme {_relvar_scheme!r}; choose one of {RELVAR_SCHEMES}.")
    _boutle = _relvar_scheme == "boutle2014"
    _mg2_cam = bool(getattr(scheme_config, "mg2_cam_inputs", False))
    if _boutle and not (relvar_from_clubb and _incloud):
        # Boutle's FSD needs CLUBB's PDF cloud fraction (the warm_rain_incloud
        # carry) and replaces the relvar CLUBB hands to the kk2000_cam6 law.
        raise ValueError(
            "relvar_scheme='boutle2014' needs the CLUBB liquid-partition lane with "
            "warm_rain_scheme='kk2000_cam6' (relvar_from_clubb) and warm_rain_incloud=True.")

    _carried_cover = bool(getattr(cloud_config, "cam6_carried_cover", False))
    _prog_nc = bool(getattr(scheme_config, "prognostic_droplet_number", False))
    if _prog_nc and not _incloud:
        # the scheme refuses this too (morrison.py start-up guard); fail at build
        raise ValueError("prognostic_droplet_number=True needs warm_rain_incloud=True "
                         "(activation reads CAM6's ast).")
    if _prog_nc and cam6_activation is None:
        raise ValueError(
            "prognostic_droplet_number=True needs the CAM6 prescribed-aerosol "
            "droplet activation (cam6_activation); none was built for this lane.")
    if cam6_activation is not None and not _prog_nc:
        raise ValueError("cam6_activation is read only under "
                         "prognostic_droplet_number=True.")
    if cam6_activation is not None and not isinstance(
            cam6_activation, (Cam6AerosolActivation, Cam6BulkActivation)):
        raise TypeError("cam6_activation must be a Cam6AerosolActivation (modal) or a "
                        f"Cam6BulkActivation (bulk), got {type(cam6_activation).__name__}")
    _bulk_act = isinstance(cam6_activation, Cam6BulkActivation)
    _cirrus_lp = getattr(scheme_config, "cirrus_nucleation", "fixed") == "cam6_liu_penner"
    if _cirrus_lp and (cirrus_aerosol is None or not _incloud):
        raise ValueError('cirrus_nucleation="cam6_liu_penner" needs the prescribed '
                         "aerosol setup (cirrus_aerosol) and warm_rain_incloud=True.")
    if cirrus_aerosol is not None and not _cirrus_lp:
        raise ValueError('cirrus_aerosol is read only under cirrus_nucleation="cam6_liu_penner".')
    _bulk_frz = getattr(scheme_config, "cirrus_mixed_phase_standin", "cooper") == "cam6_bulk"
    if _bulk_frz and not _bulk_act:
        raise ValueError('cirrus_mixed_phase_standin="cam6_bulk" (CAM\'s bulk-aerosol droplet '
                         "freezing) needs bulk droplet activation (a Cam6BulkActivation), whose "
                         "aerosol supplies the contact nuclei.")
    _hetfrz = getattr(scheme_config, "cirrus_mixed_phase_standin", "cooper") == "cam6_hetfrz"
    if _hetfrz and (hetfrz_aerosol is None or not _prog_nc):
        raise ValueError('cirrus_mixed_phase_standin="cam6_hetfrz" (CAM6 CMIP6 classical-nucleation '
                         "freezing) needs its aerosol setup (hetfrz_aerosol) and "
                         "prognostic_droplet_number=True.")
    if hetfrz_aerosol is not None and not _hetfrz:
        raise ValueError('hetfrz_aerosol is read only under cirrus_mixed_phase_standin="cam6_hetfrz".')

    def physics_fn(
        state: HydrostaticState,
        grid,
        sigma_coord: SigmaCoordinate,
        forcing=None,
        phys_state=None,
    ) -> HydrostaticTendencies:
        T = state.T.data
        p_s = state.p_s.data

        nlev = sigma_coord.n_levels
        shape_3d = T.shape
        shape_2d = p_s.shape

        # Derive Field metadata from the input state so the returned
        # tendencies match the underlying grid: cubed-sphere uses
        # ("face","x","y",...), lat-lon uses ("lat","lon",...), and
        # MPAS uses ("nCells",...).
        dims_3d = state.T.dims
        dims_2d = state.p_s.dims
        u_shape = state.u.data.shape
        u_dims = state.u.dims
        v_dims = state.v.dims if state.v is not None else None
        v_shape = state.v.data.shape if state.v is not None else None

        # Pin defaulted allocations to the state precision so we never
        # silently flow x64 zeros into the column physics path.
        _state_dtype = T.dtype

        def _zero_dv_dt():
            """``None`` for MPAS (no v), Field of zeros otherwise."""
            if state.v is None:
                return None
            return Field(
                data=jnp.zeros(v_shape, dtype=_state_dtype),
                name="dv_dt_micro", dims=v_dims, units="m/s^2",
            )

        if micro_fn is None:
            return HydrostaticTendencies(
                du_dt=Field(
                    data=jnp.zeros(u_shape, dtype=_state_dtype),
                    name="du_dt_micro", dims=u_dims, units="m/s^2",
                ),
                dv_dt=_zero_dv_dt(),
                dT_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dT_dt_micro", dims=dims_3d, units="K/s"),
                dp_s_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dp_s_dt_micro", dims=dims_2d, units="Pa/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dphis_dt_micro", dims=dims_2d, units="m^2/s^3"),
            )

        # Pressure at full and half levels
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        # Reshape to columns generically across cubed-sphere
        # ``shape_2d=(6,n,n)``, lat-lon ``(n_lat,n_lon)``, and MPAS
        # ``(nCells,)``.
        ncol = 1
        for s in shape_2d:
            ncol *= int(s)
        T_col = T.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)
        # Helper: extract a tracer from the tracer dict, returning a
        # column-reshaped (ncol, nlev) array clipped to non-negative.
        require_thompson_tracers(scheme_name, state.tracers, scheme_config)
        def _get_tracer(name):
            if state.tracers is not None and name in state.tracers:
                raw = state.tracers[name]
                data = raw.data if hasattr(raw, "data") else raw
                return jnp.maximum(data.reshape(ncol, nlev), 0.0)
            return jnp.zeros((ncol, nlev), dtype=_state_dtype)

        # Extract water vapor from tracers if available; else assume dry.
        q_v_col = _get_tracer("q_v")

        # Moist (virtual-temperature) density and thickness — the helpers
        # apply T_v = T(1+0.608 q_v); a dry rho overestimates density (and the
        # SDM column's reconstructed droplet mass) by ~0.6·q_v.
        rho = _compute_rho(T_col, p_full_col, q_v_col)
        dz = _compute_heights_from_sigma(T_col, p_half_col, q_v_col)
        # A coordinate that knows the column's actual density and layer
        # thickness (the ICON-NH lane's ICONPressureCoord: rho dz = dp/g
        # exactly) supplies them, so a scheme's sedimentation fluxes and the
        # dycore's layer masses agree; every other coordinate has none.
        _rho_dz = getattr(sigma_coord, "column_rho_dz", None)
        if _rho_dz is not None:
            if _mg2_cam:
                raise ValueError("MorrisonConfig.mg2_cam_inputs sets MG2's own air density, but this "
                                 "coordinate gives the column its density and layer thickness.")
            rho, dz = (jnp.asarray(a_, dtype=rho.dtype).reshape(rho.shape)
                       for a_ in _rho_dz)
        elif options or _mg2_cam:
            if _mg2_cam:
                rho = p_full_col / (constants.R_d * T_col)     # MG2's: without the vapour
            # Close the fallout budget on the host's layer mass dp/g. The
            # hypsometric thickness and full-level density are sampled
            # differently, so their product need not equal that layer mass.
            dz = sigma_coord.layer_thickness_dp(p_s).reshape(ncol, nlev) / (constants.g * rho)

        if _incloud and (state.tracers is None or "N_s" not in state.tracers):
            # CAM6 MG2 mode carries the snow number; without it the scheme
            # would silently run single-moment snow (user decision
            # 2026-10-20: refuse).
            raise ValueError(
                "warm_rain_incloud=True (CAM6 MG2 two-moment snow) needs the "
                "snow number tracer N_s in the state; it is absent.")
        # Extract actual hydrometeor state from tracers (fall back to zero
        # for any species not present in the tracer registry).
        _q = {k: _get_tracer(k) for k in ("q_c", "q_r", "q_i", "q_s", "q_g")}
        _n = {k: _get_tracer(k) for k in ("N_c", "N_r", "N_i")}
        _n["N_s"] = (_get_tracer("N_s") if state.tracers is not None
                     and "N_s" in state.tracers else None)
        # stored per MASS, used per VOLUME — see _PER_MASS_NUMBER_SPECIES
        _nv = {k: number_per_mass_to_per_volume(_n[k], rho) for k in ("N_c", "N_r")}
        if scheme_name == "morrison":
            # Gradient-only gate (forward bitwise): no sensitivity to a
            # hydrometeor below the trace floor, nor to its number
            # (see mg2_absent_gradient_gate).  Numbers are keyed on their own
            # mass (N_c->q_c, N_r->q_r, N_i->q_i, N_s->q_s); the per-volume
            # ones are gated AFTER the density conversion so the absent
            # number cannot reach T, p or q_v through rho either.
            _absent = {k: _q["q_" + k[2]] for k in ("N_c", "N_r", "N_i", "N_s")}
            _n = {k: (None if v is None else
                      mg2_absent_gradient_gate(v, _absent[k], mg2_number_floor(k)))
                  for k, v in _n.items()}
            _nv = {k: mg2_absent_gradient_gate(v, _absent[k], mg2_number_floor(k))
                   for k, v in _nv.items()}
            _q = {k: mg2_absent_gradient_gate(v, v) for k, v in _q.items()}
        hydrometeors = HydrometeorState(
            q_c=_q["q_c"],
            q_r=_q["q_r"],
            q_i=_q["q_i"],
            q_s=_q["q_s"],
            q_g=_q["q_g"],
            N_c=_nv["N_c"],
            N_r=_nv["N_r"],
            N_i=_n["N_i"],
            # Prognostic snow number [1/kg] when the state carries it (the
            # CAM6 MG2 mode's two-moment snow, required there, see above);
            # absent outside that mode => None => single-moment snow.
            N_s=_n["N_s"],
        )

        # Aerosol-CCN specified-Nc fill.  Override the (dead-zeros, never
        # evolved under predict_Nc=False) N_c carry with the per-column
        # Andreae (2009) AOD->CCN diagnostic.  The override is unconditional
        # on the N_c carry VALUE (the moisture registry always allocates an
        # N_c slot for Morrison), mirroring the coupled physics_pipeline.
        # Fail fast at trace time if the coupling is configured but no
        # aerosol field was threaded — silently feeding zero N_c (-> Nc_0
        # fallback) is exactly the silent no-op the cube path guards against.
        if _nc_from_aerosol:
            # Route through the activation DISPATCH: "proxy" (default) is
            # byte-identical to the Andreae (2009) ``specified_nc_field``;
            # "arg" switches to Abdul-Razzak & Ghan (2000) modal activation
            # driven by the local (T, p) and a characteristic updraft.
            _activation_cfg = getattr(
                scheme_config, "activation", ActivationConfig())
            _aer_od = forcing.get("aerosol_od") if forcing is not None else None
            # Optional PROGNOSTIC aerosol number [1/m^3]: when a driver stepping
            # the prognostic-aerosol tracer places it in ``forcing`` it drives
            # ARG activation instead of the prescribed config modes (Part-2 ->
            # Part-1 feed). Ignored by the "proxy" scheme (=> byte-identical).
            _aer_num = (
                forcing.get("aerosol_number") if forcing is not None else None)
            if _activation_cfg.scheme == "proxy" and _aer_od is None:
                raise ValueError(
                    "nc_from_aerosol=True but no 'aerosol_od' was passed to "
                    "the microphysics physics_fn via forcing — enable "
                    "external aerosol forcing (--aerosol-forcing external) "
                    "or disable --aerosol-ccn."
                )
            hydrometeors = hydrometeors._replace(
                N_c=activated_nc_field(
                    _activation_cfg, (ncol, nlev),
                    aerosol_od=None if _aer_od is None else jnp.asarray(_aer_od),
                    T=T_col, p=p_full_col,
                    aerosol_number=(
                        None if _aer_num is None else jnp.asarray(_aer_num)),
                    ccn_aod=(forcing.get("aerosol_ccn_aod")
                             if forcing is not None else None),
                ),
            )

        if is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = MicrophysicsEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output, key=key,
                )
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half_col, rho, dz, dt,
                scheme_config, _ml_model_cache[0],
            )
        else:
            _kw = {}
            _aist = None
            if _incloud:
                if not hasattr(grid, "latCell"):
                    raise ValueError(
                        "warm_rain_incloud=True: the aist tropopause switch "
                        "needs cell latitudes (MPAS mesh latCell).")
                _kw["cloud_fraction"], _ramp, _aist = _incloud_liquid_cloud_fraction(
                    phys_state, q_v_col, T_col, p_full_col, p_half_col,
                    hydrometeors.q_i, jnp.asarray(grid.latCell).reshape(ncol),
                    cloud_config, clubb_config)
                if _ramp is not None:
                    _kw["qsatfac_ramp"] = _ramp
            if relvar_from_clubb:
                # CAM6 MG2 reads pbuf RELVAR, set by clubb_tend_cam in the same
                # macmic iteration (clubb_intr.F90:2416-2425).
                _kw["relvar"] = phys_state.relvar.reshape(ncol, nlev)
                if _boutle:
                    # Boutle et al. (2014) FSD in CLUBB's PDF cloud fraction and
                    # the cell size, in place of CLUBB's rcm**2/qclvar.
                    if not hasattr(grid, "areaCell"):
                        raise ValueError("relvar_scheme='boutle2014' needs the mesh cell "
                                         "areas (grid.areaCell).")
                    _area = grid.areaCell
                    if not isinstance(_area, jax.core.Tracer):
                        check_boutle2014_cell_size(np.asarray(_area))
                    _kw["relvar"] = boutle2014_relvar(
                        jnp.clip(phys_state.cloud_fraction.reshape(ncol, nlev), 0.0, 1.0),
                        jnp.asarray(_area).reshape(ncol, 1),
                        scheme_config.boutle_fsd_factor,
                        scheme_config.boutle_overcast_ramp_width)
            if _prog_nc:
                # CAM6 microp_aero_run immediately before micro_mg (user
                # decision 2026-10-24, 2), on this sub-step's post-CLUBB state.
                _ast = _kw["cloud_fraction"]
                if _bulk_act:
                    _npccn, _bulk_mmr = cam6_bulk_activation_npccn(
                        T_col, p_full_col, p_half_col, _n["N_c"], hydrometeors.q_c,
                        hydrometeors.q_i, _ast, phys_state, forcing, cam6_activation, dt,
                        jnp.asarray(grid.latCell).reshape(ncol))
                    if _bulk_frz:
                        _kw["nacon"] = cam6_bulk_contact_nacon(
                            _bulk_mmr, T_col, p_full_col, cam6_activation.props,
                            cam6_activation.top_lev)
                else:
                    _npccn = cam6_activation_npccn(
                        T_col, q_v_col, p_full_col, p_half_col, _n["N_c"],
                        hydrometeors.q_c, hydrometeors.q_i, _ast, phys_state, forcing,
                        cam6_activation, dt, height_form)
                _kw["npccn"] = number_per_mass_to_per_volume(_npccn, rho)
                # pbuf CLDO = ast from top_lev down (micro_mg_cam.F90:1829)
                _below = jnp.arange(nlev) >= cam6_activation.top_lev
                _cldo_new = jnp.where(
                    _below, _ast, phys_state.cloud_fraction_old.reshape(ncol, nlev))
            if _cirrus_lp:
                # CAM6 microp_aero_run -> nucleate_ice_cam_calc on this sub-step's
                # post-CLUBB state, before the microphysics (as npccn above).
                _kw["naai"] = cam6_cirrus_naai(
                    T_col, q_v_col, p_full_col, p_half_col, hydrometeors.q_c,
                    hydrometeors.q_i, _n["N_i"], _kw["cloud_fraction"],
                    phys_state, forcing, cirrus_aerosol,
                    jnp.asarray(grid.latCell).reshape(ncol),
                    scheme_config.cirrus_T_width_K, scheme_config.cirrus_rel_width,
                    meyers=_bulk_frz)
            if _hetfrz:
                # CAM6 microp_aero_run -> hetfrz_classnuc_cam_calc after the droplet
                # activation and ice nucleation, on the same pre-microphysics state.
                _kw["hetfrz"] = cam6_hetfrz_frz(
                    T_col, p_full_col, hydrometeors.q_c, _n["N_c"], _ast, forcing,
                    hetfrz_aerosol, dt, scheme_config.hetfrz_T_width_K,
                    scheme_config.hetfrz_rel_width)
            _kw.update(sundqvist_lane_kwargs(
                scheme_name, grid, ncol,
                state.tracers is not None and "q_i" in state.tracers,
                phys_state))
            _kw.update(thompson_lane_kwargs(
                scheme_name, lambda: _hydrostatic_w_for_thompson(
                    state, grid, sigma_coord, phys_state, T_col, p_full_col,
                    q_v_col, ncol, nlev,
                    host_omega=(forcing or {}).get(HOST_OMEGA_FORCING_KEY))))
            if options:
                def option_w():
                    native_omega = None if forcing is None else forcing.get(HOST_OMEGA_FORCING_KEY)
                    if native_omega is not None:
                        return diagnose_grid_w_from_omega(
                            native_omega.reshape(ncol, nlev), T_col, p_full_col, q_v_col)
                    return _hydrostatic_w_for_thompson(
                        state, grid, sigma_coord, phys_state, T_col, p_full_col, q_v_col,
                        ncol, nlev, scheme_name)

                phis = getattr(state, "phis", None)
                hydrometeors, option_kw = _named_option_inputs(
                    hydrometeors, options, state, grid, dz, option_w,
                    None if phis is None else phis.data, scheme_name)
                _kw.update(option_kw)
            if _cloudsc:
                _kw.update(_cloudsc_lane_kwargs(
                    state, grid, ncol, forcing, _get_tracer))
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half_col, rho, dz, dt, scheme_config, **_kw,
            )

        dT_dt = micro_out.dT_dt.reshape(shape_3d)

        # Propagate tracer tendencies from microphysics backend
        tracer_tends = {
            "q_v": Field(data=micro_out.dq_v_dt.reshape(shape_3d),
                         name="dq_v_dt_micro", dims=dims_3d, units="kg/kg/s"),
            "q_c": Field(data=micro_out.dq_c_dt.reshape(shape_3d),
                         name="dq_c_dt_micro", dims=dims_3d, units="kg/kg/s"),
            "q_r": Field(data=micro_out.dq_r_dt.reshape(shape_3d),
                         name="dq_r_dt_micro", dims=dims_3d, units="kg/kg/s"),
            "q_i": Field(data=micro_out.dq_i_dt.reshape(shape_3d),
                         name="dq_i_dt_micro", dims=dims_3d, units="kg/kg/s"),
            "q_s": Field(data=micro_out.dq_s_dt.reshape(shape_3d),
                         name="dq_s_dt_micro", dims=dims_3d, units="kg/kg/s"),
            "q_g": Field(data=micro_out.dq_g_dt.reshape(shape_3d),
                         name="dq_g_dt_micro", dims=dims_3d, units="kg/kg/s"),
        }

        # Double-moment number-concentration tendencies.  Emitted only for the
        # prognostic number tracers the dycore actually carries (mirrors the
        # _get_tracer input side); single-moment runs carry none, so the keys
        # are absent.  Previously dropped here, so morrison/seifert_beheng/
        # thompson number concentrations were never advected on the hydrostatic
        # dycore even though the backend computes their tendencies (the
        # nonhydrostatic/plane/MPAS/spectral adapters all propagate them).
        # Units follow MicrophysicsOutput: N_c/N_r are per-VOLUME [1/(m^3 s)]
        # (Seifert-Beheng), N_i is per-MASS [1/(kg s)] (Morrison/Thompson).
        _num_tends = {
            # Converted back to the per-MASS storage convention the dycores
            # transport (see _PER_MASS_NUMBER_SPECIES).
            "N_c": (number_per_volume_to_per_mass(micro_out.dN_c_dt, rho),
                    "1/(kg s)"),
            "N_r": (number_per_volume_to_per_mass(micro_out.dN_r_dt, rho),
                    "1/(kg s)"),
            "N_i": (micro_out.dN_i_dt, "1/(kg s)"),
            "N_s": (micro_out.dN_s_dt, "1/(kg s)"),
        }
        for tracer in options:
            name = tracer.name
            units = "1/(kg s)" if tracer.units == "1/kg" else f"{tracer.units}/s"
            _num_tends[name] = (option_tendency(micro_out, name), units)
        for _nname, (_ntend, _nunits) in _num_tends.items():
            if (state.tracers is not None and _nname in state.tracers
                    and _ntend is not None):
                tracer_tends[_nname] = Field(
                    data=_ntend.reshape(shape_3d),
                    name=f"d{_nname}_dt_micro", dims=dims_3d, units=_nunits,
                )
        if _cloudsc:
            # CLOUDSC's updated cloud fraction back onto the advected tracer
            tracer_tends[CLOUDSC_CF_TRACER] = Field(
                data=((micro_out.cloud_fraction_new - _kw["cloud_fraction"])
                      / dt).reshape(shape_3d),
                name=f"d{CLOUDSC_CF_TRACER}_dt_micro", dims=dims_3d,
                units="1/s")

        tend = HydrostaticTendencies(
            du_dt=Field(
                data=jnp.zeros(u_shape, dtype=_state_dtype),
                name="du_dt_micro", dims=u_dims, units="m/s^2",
            ),
            dv_dt=_zero_dv_dt(),
            dT_dt=Field(data=dT_dt, name="dT_dt_micro", dims=dims_3d, units="K/s"),
            dp_s_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dp_s_dt_micro", dims=dims_2d, units="Pa/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=p_s.dtype), name="dphis_dt_micro", dims=dims_2d, units="m^2/s^3"),
            tracer_tendencies=tracer_tends,
            # Surface precip [kg/m^2/s, +into surface] the scheme already
            # computes (MicrophysicsOutput.precipitation); carried on the
            # tendency so the lean MPAS coupled loop can export it (the RK
            # integrator ignores this diagnostic field, so it is inert to
            # dynamics — byte-identical where unread).
            precip=Field(
                data=micro_out.precipitation.reshape(shape_2d).astype(p_s.dtype),
                name="precip_micro", dims=dims_2d, units="kg/m^2/s"),
            # its frozen part (ice + snow + graupel) for the land (F29);
            # None when the scheme does not publish it
            precip_frozen=(
                None if micro_out.precip_frozen is None else Field(
                    data=micro_out.precip_frozen.reshape(shape_2d).astype(
                        p_s.dtype),
                    name="precip_frozen_micro", dims=dims_2d,
                    units="kg/m^2/s")),
            sed_substeps_required=(
                None if micro_out.sed_substeps_required is None else Field(
                    data=micro_out.sed_substeps_required.reshape(shape_2d),
                    name="sed_substeps_required", dims=dims_2d, units="1")),
            # half-level sedimentation mass fluxes (kg m-2 s-1, +down), when
            # the scheme reports them; None otherwise
            sed_flux_half=(
                None if getattr(micro_out, "sed_flux_half", None) is None else Field(
                    data=micro_out.sed_flux_half.reshape(
                        shape_2d + micro_out.sed_flux_half.shape[-2:]),
                    name="sed_flux_half", dims=(), units="kg/m^2/s")),
        )
        if _prog_nc or _carried_cover:
            _carry = {}
            if _prog_nc:
                _carry["cloud_fraction_old"] = _cldo_new.reshape(
                    phys_state.cloud_fraction_old.shape)
            if _carried_cover:
                _carry["ice_cloud_fraction"] = _aist.reshape(
                    phys_state.ice_cloud_fraction.shape)
            return tend, _carry
        if _sundqvist:
            return tend, sundqvist_carry_update(micro_out, phys_state)
        return tend

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    # Advertise the per-step traced ``forcing`` dependency to the
    # combined-physics accumulator ONLY when the aerosol-CCN fill is active
    # (it reads ``forcing["aerosol_od"]``).  Left unset otherwise so a run
    # without --aerosol-ccn is byte-identical (the accumulator calls the fn
    # with the legacy 3-arg signature).
    if _nc_from_aerosol:
        physics_fn._wants_forcing = True
    if _cloudsc or options or scheme_name == "thompson":
        # reads the CUMASTRN hand-off forcing["ifs_cloudsc_conv"], or the
        # dycore's pressure velocity (Thompson)
        physics_fn._wants_forcing = True
    if _prog_nc or _carried_cover:
        # Writes the CLDO / AIST carry: the accumulator calls it as a carry module
        # (accepts_ps, see make_hydrostatic combined) with the forcing.
        physics_fn._wants_forcing = True
        physics_fn._writes_phys_state = True
    elif _sundqvist:
        # Writes the gscond previous-step carry (zc_*).
        physics_fn._writes_phys_state = True
    elif _incloud or relvar_from_clubb or scheme_name == "thompson" or options:
        # The SCM supplies prescribed large-scale w in PhysicsState.dyn_w_ls.
        physics_fn._wants_phys_state_ro = True
    if _cirrus_lp:
        # reads forcing["cirrus_aerosol"] and the CLUBB wp2 carry
        physics_fn._wants_forcing = True
    return physics_fn


def cam6_activation_columns(T_col, q_v_col, p_full_col, p_half_col,
                            height_form="pressure_thickness"):
    """``(pmid, pint, rpdel, zm)`` for CAM6 droplet activation, top-first: the
    heights are the hydrostatic ones the lane's turbulence (CLUBB) uses."""
    zm, _ = compute_heights_from_sigma(T_col, p_half_col, q_v=q_v_col,
                                       form=height_form)
    rpdel = 1.0 / (p_half_col[:, 1:] - p_half_col[:, :-1])
    return p_full_col, p_half_col, rpdel, zm


def cam6_activation_npccn(T_col, q_v_col, p_full_col, p_half_col, N_c_per_kg, q_c, q_i,
                          ast, phys_state, forcing, setup, dtmicro,
                          height_form="pressure_thickness"):
    """CAM6 ``microp_aero_run`` npccn [1/kg/s] from the prescribed aerosol in
    ``forcing["cam6_aerosol"]`` and the carried CLUBB / CLDO fields."""
    aer = None if forcing is None else forcing.get("cam6_aerosol")
    if aer is None:
        raise ValueError(
            "prognostic_droplet_number=True but no forcing['cam6_aerosol'] reached "
            "the microphysics; the driver must thread the CAM6 aerosol climatology.")
    ncol, nlev = T_col.shape
    pmid, pint, rpdel, zm = cam6_activation_columns(
        T_col, q_v_col, p_full_col, p_half_col, height_form)
    aer_num, aer_mass = aerosol_at_model_levels(aer, setup, pmid)
    aer_num_cw = N_c_per_kg * cloudborne_mode_share(aer, setup, pmid) if setup.droplets_hold_aerosol else None
    return cam6_microp_aero_npccn(
        N_c_per_kg, T_col, pmid, pint, rpdel, zm, q_c, q_i,
        phys_state.clubb_wp2_iface.reshape(ncol, nlev + 1),
        phys_state.clubb_kh_iface.reshape(ncol, nlev + 1),
        ast, phys_state.cloud_fraction_old.reshape(ncol, nlev), dtmicro,
        aer_num, aer_mass, setup.props, setup.top_lev, setup.n_max, aer_num_cw)


def cam6_bulk_activation_npccn(T_col, p_full_col, p_half_col, N_c_per_kg, q_c, q_i, ast,
                               phys_state, forcing, setup, dtmicro, lat_rad):
    """CAM6 ``microp_aero_run`` bulk-aerosol ``(npccn [1/kg/s], mmr)`` from the CAM
    radiation aerosol in ``forcing`` (the same species and mixing ratios radiation reads,
    returned as ``mmr`` for the contact nuclei) and CLUBB's wp2 carry."""
    ncol, nlev = T_col.shape
    mmr, _ = cam6_radiation_aerosol_mmr(setup.aerosol, forcing, T_col, p_full_col, p_half_col,
                                        lat_rad)
    wsub, _ = cam6_microp_aero_inputs(q_c, q_i, phys_state.clubb_wp2_iface.reshape(ncol, nlev + 1),
                                      setup.top_lev)
    return cam6_bulk_npccn(N_c_per_kg, T_col, p_full_col, q_c, wsub, ast, mmr, setup.props,
                           setup.top_lev, dtmicro, setup.qc_log_width,
                           setup.cf_log_width), mmr


def cam6_cirrus_naai(T_col, q_v_col, p_full_col, p_half_col, q_c, q_i, N_i, ast,
                     phys_state, forcing, setup, lat_rad, T_width_K, rel_width, meyers=False):
    """CAM6 activated ice number naai [1/kg] (microp_aero_run's wsubi and
    nucleate_ice_cam_calc) from ``forcing["cirrus_aerosol"]``, CLUBB's wp2 carry,
    the CAM chem tropopause and ``ast``."""
    aer = None if forcing is None else forcing.get("cirrus_aerosol")
    if aer is None:
        raise ValueError('cirrus_nucleation="cam6_liu_penner" but no '
                         "forcing['cirrus_aerosol'] reached the microphysics.")
    wp2 = getattr(phys_state, "clubb_wp2_iface", None) if phys_state is not None else None
    if wp2 is None:
        raise ValueError('cirrus_nucleation="cam6_liu_penner" needs the prognostic '
                         "CLUBB wp2 carry (clubb_wp2_iface).")
    ncol, nlev = T_col.shape
    a = cirrus_aerosol_at_model_levels(aer, setup, p_full_col)
    troplev = cam_chem_tropopause_level(T_col, p_full_col, p_half_col, lat_rad)
    wsubi = wsubi_from_wp2(wp2.reshape(ncol, nlev + 1), setup.top_lev)
    return cam6_naai(T_col, q_v_col, p_full_col, q_c, q_i, N_i, ast, wsubi,
                     a["num_a1"], a["num_a2"], a["num_a3"], a["dst_a3"], a["ncl_a3"],
                     a["so4_a3"], troplev, setup.top_lev, T_width_K, rel_width, meyers=meyers)


def cam6_hetfrz_frz(T_col, p_full_col, q_c, N_c_per_kg, ast, forcing, setup, dtmicro, T_width_K,
                    rel_width):
    """CAM6 CMIP6 ``(frzimm, frzcnt, frzdep)`` [1/cm^3/s] (hetfrz_classnuc_cam_calc) from
    ``forcing["hetfrz_aerosol"]`` (linear in time and pressure) and ``ast``."""
    aer = None if forcing is None else forcing.get("hetfrz_aerosol")
    if aer is None:
        raise ValueError('cirrus_mixed_phase_standin="cam6_hetfrz" but no '
                         "forcing['hetfrz_aerosol'] reached the microphysics.")
    a = cirrus_aerosol_at_model_levels(aer, setup.aerosol, p_full_col, log=False)
    rates = with_precision_override(MICROPHYSICS_PRECISION_MODULE)(cam6_hetfrz_rates)
    return rates(T_col, p_full_col, q_c, N_c_per_kg, ast, a, setup.cloudborne_ratio, setup.props,
                 dtmicro, setup.aerosol.top_lev, T_width_K, rel_width)


# ===========================================================================
# Non-hydrostatic Compressible Euler
# ===========================================================================

def _make_nonhydrostatic_microphysics(
    microphysics_config: MicrophysicsConfig,
    dt: float,
) -> Callable:
    """Create microphysics physics_fn for CompressibleEulerModel.

    Signature: (state, grid, height_coord, terrain_metric) -> NonHydrostaticTendencies
    """
    scheme_name, micro_fn, scheme_config = _get_microphysics_fn(microphysics_config)
    options = option_tracer_slots(microphysics_config)
    is_ml = scheme_name == "ml_emulator"
    _ml_model_cache = [None]

    def physics_fn(
        state: NonHydrostaticState,
        grid: CubedSphereGrid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
    ) -> NonHydrostaticTendencies:
        theta_p = state.theta_prime.data
        rho_p = state.rho_prime.data
        tracers = state.tracers.data

        theta_0 = height_coord.theta_ref
        rho_0 = height_coord.rho_ref

        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p,
            rho_0 + rho_p,
        )

        p = pressure_from_eos(rho_total, theta_total)
        exner = (p / constants.p_ref) ** constants.kappa
        T = theta_total * exner

        nlev = height_coord.n_levels
        shape_3d = theta_p.shape
        shape_w = state.w.data.shape
        shape_2d = state.phis.data.shape
        n_tracers = tracers.shape[-1] if tracers.ndim >= 5 else 0
        if options and n_tracers <= max(options.values()):
            raise ValueError(f"{scheme_name!r} requires packed option tracers "
                             f"{options}; state has {n_tracers} slots.")
        if scheme_name == "icon_cloudice" and n_tracers < min_tracer_slots(scheme_name):
            raise ValueError(f"{scheme_name!r} requires q_v, q_c, q_r, q_i and q_s; "
                             f"state has {n_tracers} slots.")
        require_thompson_tracers(scheme_name, n_tracers, scheme_config)

        dims_3d = ("face", "x", "y", "level")
        dims_w = ("face", "x", "y", "level_half")
        dims_2d = ("face", "x", "y")
        dims_tr = ("face", "x", "y", "level", "tracer")

        # Pin defaulted allocations to the state precision so x64 zeros
        # do not silently flow into the column physics path.
        _state_dtype = T.dtype
        _phis_dtype = state.phis.data.dtype
        if micro_fn is None:
            return NonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_micro", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_micro", dims=dims_3d, units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_micro", dims=dims_w, units="m/s^2"),
                dtheta_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dtheta_prime_dt_micro", dims=dims_3d, units="K/s"),
                drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_micro", dims=dims_3d, units="kg/m^3/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_micro", dims=dims_2d, units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(tracers), name="dtracers_dt_micro", dims=dims_tr, units="1/s"),
            )

        ncol = shape_2d[0] * shape_2d[1] * shape_2d[2]

        # Terrain-aware layer thickness and interface pressure.
        z_half_3d = terrain_metric.z_half_3d
        dz = jnp.abs(z_half_3d[..., :-1] - z_half_3d[..., 1:]).reshape(ncol, nlev)
        p_half = reconstruct_half_level_pressure_hydrostatic(
            p_full=p,
            rho_full=rho_total,
            z_half=z_half_3d,
        ).reshape(ncol, nlev + 1)

        # Reshape to columns
        T_col = T.reshape(ncol, nlev)
        p_full_col = p.reshape(ncol, nlev)
        rho_col = rho_total.reshape(ncol, nlev)

        # Map tracers -> HydrometeorState
        # [0]=q_v, [1]=q_c, [2]=q_r, [3]=q_i, [4]=q_s, [5]=q_g, [6]=N_c, [7]=N_r, [8]=N_i
        def _get_tracer(idx):
            # Positivity clip on the READ (codex CRM-dycore review): a
            # non-positivity-preserving advection (weno5) can leave q<0,
            # which microphysics reads as a spurious source (negative q_v
            # injects energy on condensation). Guard here so the physics
            # never sees it, matching the name-keyed bridges above.
            if n_tracers > idx:
                return clip_positive(tracers[..., idx]).reshape(ncol, nlev)
            return jnp.zeros((ncol, nlev), dtype=_state_dtype)

        q_v_col = _get_tracer(0)
        hydrometeors = HydrometeorState(
            q_c=_get_tracer(1),
            q_r=_get_tracer(2),
            q_i=_get_tracer(3),
            q_s=_get_tracer(4),
            q_g=_get_tracer(5),
            N_c=number_per_mass_to_per_volume(_get_tracer(6), rho_col),
            N_r=number_per_mass_to_per_volume(_get_tracer(7), rho_col),
            N_i=_get_tracer(8),
        )

        if is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = MicrophysicsEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output, key=key,
                )
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half, rho_col, dz, dt,
                scheme_config, _ml_model_cache[0],
            )
        else:
            hydrometeors, option_kw = _packed_option_inputs(
                hydrometeors, options, grid, state.w.data, z_half_3d,
                tracers, ncol, nlev)
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half, rho_col, dz, dt, scheme_config,
                **sundqvist_lane_kwargs(scheme_name, grid, ncol, n_tracers > 3),
                **thompson_lane_kwargs(scheme_name, lambda: half_level_w_to_full(
                    state.w.data, ncol, nlev)),
                **option_kw,
            )

        # Convert dT/dt -> dtheta'/dt using local Exner (T = theta * exner).
        dT_dt = micro_out.dT_dt.reshape(shape_3d)
        dtheta_prime_dt = dT_dt / jnp.clip(exner, 1e-6, None)

        # Map output fields -> dtracers_dt
        dtracers = jnp.zeros_like(tracers)
        # Tracer mapping: 0=q_v, 1=q_c, 2=q_r, 3=q_i, 4=q_s, 5=q_g, 6=N_c, 7=N_r, 8=N_i
        tend_fields = [
            micro_out.dq_v_dt, micro_out.dq_c_dt, micro_out.dq_r_dt,
            micro_out.dq_i_dt, micro_out.dq_s_dt, micro_out.dq_g_dt,
            number_per_volume_to_per_mass(micro_out.dN_c_dt, rho_col),
            number_per_volume_to_per_mass(micro_out.dN_r_dt, rho_col),
            micro_out.dN_i_dt,
        ]
        dtracers = _write_packed_option_tendencies(dtracers, options, micro_out)
        for idx, field in enumerate(tend_fields):
            if n_tracers > idx:
                dtracers = dtracers.at[..., idx].set(field.reshape(shape_3d))

        return NonHydrostaticTendencies(
            du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_micro", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_micro", dims=dims_3d, units="m/s^2"),
            dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_micro", dims=dims_w, units="m/s^2"),
            dtheta_prime_dt=Field(data=dtheta_prime_dt, name="dtheta_prime_dt_micro", dims=dims_3d, units="K/s"),
            drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_micro", dims=dims_3d, units="kg/m^3/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_micro", dims=dims_2d, units="m^2/s^3"),
            dtracers_dt=Field(data=dtracers, name="dtracers_dt_micro", dims=dims_tr, units="1/s"),
        )

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    return physics_fn


# ===========================================================================
# Plane (doubly-periodic Cartesian CRM)
# ===========================================================================

# Minimum tracer-slot count each scheme requires to receive its full set of
# tendency outputs without silent truncation. Slot layout is fixed:
# [0]=q_v, [1]=q_c, [2]=q_r, [3]=q_i, [4]=q_s, [5]=q_g, [6]=N_c, [7]=N_r,
# [8]=N_i. A scheme that writes any tendency at slot ``k`` requires
# ``n_tracers >= k + 1`` or it silently discards that tendency.
#
# Codex review 2026-05-24: previously the plane adapter accepted any
# n_tracers and silently dropped any tendency beyond the supplied slot
# count. That hid scheme/state-shape mismatches (e.g., Morrison on a
# 3-tracer plane state). Now we raise at factory-build time.
_PLANE_MIN_TRACER_SLOTS = {
    "kessler": 3,           # q_v, q_c, q_r
    "sundqvist": 3,         # q_v, q_c, q_r
    "seifert_beheng": 9,    # q_{v,c,r,i,s,g} + N_{c,r,i}
    "morrison": 9,          # q_{v,c,r,i,s,g} + N_{c,r,i}
    "thompson": 9,          # q_{v,c,r,i,s,g} + N_{c,r,i}
    "thompson_aerosol": 9,  # as thompson, followed by nwfa and nifa
    "p3": 9,                # q_{v,c,r,i} + q_rim(s) + B_rim(g) + N_{c,r,i}
    "sdm": 2,               # q_v, q_c by default; opt-in coalescence needs 8
    "fast_sbm": 9,          # q_v,q_c,q_r + N_c,N_r live; ice slots zero
    "ml_emulator": 9,       # generic full layout
    "ifs_cloudsc": 10,      # full nine + cloud_fraction_ifs (q_g, N_* zero)
    "icon_graupel": 6,      # q_{v,c,r,i,s,g}; writes no number (vote V42 Q10)
    "icon_cloudice2mom": 9, # q_{v,c,r,i,s,g} + N_{c,r,i}, followed by option tracers
    "icon_cloudice": 5,     # q_{v,c,r,i,s}
    "icon_aes_graupel": 6,  # q_{v,c,r,i,s,g}; writes no number
    "none": 0,              # no-op
}


def _make_plane_microphysics(
    microphysics_config: MicrophysicsConfig,
    dt: float,
    condensate_slots=None,
) -> Callable:
    """Create microphysics physics_fn for the plane CompressibleEuler model.

    Mirrors :func:`_make_nonhydrostatic_microphysics` but for
    ``PlaneNonHydrostaticState`` (shape ``(ny, nx, nlev)``).

    Signature: ``(state, grid, height_coord, terrain_metric) ->
    PlaneNonHydrostaticTendencies``.

    Raises ``ValueError`` on the first call if ``state.tracers``
    carries fewer slots than the selected scheme writes — see
    ``_PLANE_MIN_TRACER_SLOTS`` for the per-scheme minimum.
    """
    scheme_name, micro_fn, scheme_config = _get_microphysics_fn(
        microphysics_config
    )
    require_condensate_slots(scheme_name, condensate_slots, "plane microphysics")
    options = option_tracer_slots(microphysics_config)
    is_ml = scheme_name == "ml_emulator"
    _ml_model_cache = [None]
    _min_slots = _min_tracer_slots_for_config(scheme_name, scheme_config)

    def physics_fn(
        state: PlaneNonHydrostaticState,
        grid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
    ) -> PlaneNonHydrostaticTendencies:
        theta_p = state.theta_prime.data
        rho_p = state.rho_prime.data
        tracers = state.tracers.data

        theta_0 = height_coord.theta_ref
        rho_0 = height_coord.rho_ref
        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p, rho_0 + rho_p,
        )
        p = pressure_from_eos(rho_total, theta_total)
        exner = (p / constants.p_ref) ** constants.kappa
        T = theta_total * exner

        nlev = height_coord.n_levels
        shape_3d = theta_p.shape          # (ny, nx, nlev)
        shape_w = state.w.data.shape      # (ny, nx, nlev+1)
        shape_2d = state.phis.data.shape  # (ny, nx)
        ny, nx = shape_2d
        ncol = ny * nx
        n_tracers = tracers.shape[-1] if tracers.ndim >= 4 else 0

        # Codex review 2026-05-24: hard-fail when the state cannot
        # carry every tendency the scheme writes. Silent truncation
        # (the prior behaviour) hid Morrison-on-3-tracer-state
        # regressions where ice/snow/graupel/number tendencies were
        # dropped without warning.
        if n_tracers < _min_slots:
            raise ValueError(
                f"microphysics scheme {scheme_name!r} writes up to "
                f"{_min_slots} tracer-slot tendencies"
                f"{' including ' + ', '.join(options) if options else ''} (slot layout: "
                f"[0]=q_v, [1]=q_c, [2]=q_r, [3]=q_i, [4]=q_s, "
                f"[5]=q_g, [6]=N_c, [7]=N_r, [8]=N_i), but state "
                f"carries only {n_tracers} tracer slots. Allocate "
                f"the state with at least {_min_slots} tracers or "
                f"choose a scheme with fewer requirements (e.g., "
                f"kessler / sundqvist need 3)."
            )

        # Match the PlaneNonHydrostaticState field convention
        # (("y","x","z"), ("y","x","z_half"), ...) so summed tendencies
        # across surface_flux + radiation + microphysics carry
        # consistent metadata for the dycore composer.
        dims_3d = ("y", "x", "z")
        dims_w = ("y", "x", "z_half")
        dims_2d = ("y", "x")
        dims_tr = ("y", "x", "z", "tracer")

        _sd = T.dtype
        _pd = state.phis.data.dtype

        if micro_fn is None:
            return PlaneNonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd),
                            name="du_dt_micro", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd),
                            name="dv_dt_micro", dims=dims_3d, units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_sd),
                            name="dw_dt_micro", dims=dims_w, units="m/s^2"),
                dtheta_prime_dt=Field(
                    data=jnp.zeros(shape_3d, dtype=_sd),
                    name="dtheta_prime_dt_micro", dims=dims_3d, units="K/s",
                ),
                drho_prime_dt=Field(
                    data=jnp.zeros(shape_3d, dtype=_sd),
                    name="drho_prime_dt_micro", dims=dims_3d, units="kg/m^3/s",
                ),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_pd),
                               name="dphis_dt_micro", dims=dims_2d,
                               units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(tracers),
                                  name="dtracers_dt_micro", dims=dims_tr,
                                  units="1/s"),
            )

        z_half_3d = terrain_metric.z_half_3d
        dz = jnp.abs(
            z_half_3d[..., :-1] - z_half_3d[..., 1:]
        ).reshape(ncol, nlev)
        p_half = reconstruct_half_level_pressure_hydrostatic(
            p_full=p, rho_full=rho_total, z_half=z_half_3d,
        ).reshape(ncol, nlev + 1)

        T_col = T.reshape(ncol, nlev)
        p_full_col = p.reshape(ncol, nlev)
        rho_col = rho_total.reshape(ncol, nlev)

        def _get_tracer(idx):
            # Positivity clip on the READ (codex CRM-dycore review) — see
            # the companion bridge above: microphysics must never read the
            # q<0 a non-positivity-preserving advection (weno5) can leave.
            if n_tracers > idx:
                return clip_positive(tracers[..., idx]).reshape(ncol, nlev)
            return jnp.zeros((ncol, nlev), dtype=_sd)

        q_v_col = _get_tracer(0)
        hydrometeors = HydrometeorState(
            q_c=_get_tracer(1), q_r=_get_tracer(2), q_i=_get_tracer(3),
            q_s=_get_tracer(4), q_g=_get_tracer(5),
            N_c=number_per_mass_to_per_volume(_get_tracer(6), rho_col),
            N_r=number_per_mass_to_per_volume(_get_tracer(7), rho_col),
            N_i=_get_tracer(8),
            # Slot [9] = prognostic snow number ⇒ double-moment snow; absent
            # (≤9 slots) ⇒ None ⇒ single-moment snow (Morrison falls back).
            N_s=(_get_tracer(9) if n_tracers > 9 and not options else None),
            # Slot [10] = prognostic graupel number ⇒ double-moment graupel.
            N_g=(_get_tracer(10) if n_tracers > 10 and not options else None),
        )
        hydrometeors, option_kw = _packed_option_inputs(
            hydrometeors, options, grid, state.w.data, z_half_3d, tracers, ncol, nlev)

        if is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = MicrophysicsEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output, key=key,
                )
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half, rho_col, dz, dt,
                scheme_config, _ml_model_cache[0],
            )
        else:
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half, rho_col, dz, dt, scheme_config,
                **sundqvist_lane_kwargs(scheme_name, grid, ncol, n_tracers > 3),
                **thompson_lane_kwargs(scheme_name, lambda: half_level_w_to_full(
                    state.w.data, ncol, nlev)),
                **option_kw,
            )

        dT_dt = micro_out.dT_dt.reshape(shape_3d)
        dtheta_prime_dt = dT_dt / jnp.clip(exner, 1e-6, None)

        dtracers = jnp.zeros_like(tracers)
        tend_fields = [
            micro_out.dq_v_dt, micro_out.dq_c_dt, micro_out.dq_r_dt,
            micro_out.dq_i_dt, micro_out.dq_s_dt, micro_out.dq_g_dt,
            number_per_volume_to_per_mass(micro_out.dN_c_dt, rho_col),
            number_per_volume_to_per_mass(micro_out.dN_r_dt, rho_col),
            micro_out.dN_i_dt,
        ]
        if not options:
            # Legacy double-moment snow and graupel occupy slots 9 and 10.
            tend_fields.extend((micro_out.dN_s_dt, micro_out.dN_g_dt))
        for idx, field in enumerate(tend_fields):
            if field is not None and n_tracers > idx:
                dtracers = dtracers.at[..., idx].set(field.reshape(shape_3d))
        dtracers = _write_packed_option_tendencies(dtracers, options, micro_out)

        return PlaneNonHydrostaticTendencies(
            du_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd),
                        name="du_dt_micro", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd),
                        name="dv_dt_micro", dims=dims_3d, units="m/s^2"),
            dw_dt=Field(data=jnp.zeros(shape_w, dtype=_sd),
                        name="dw_dt_micro", dims=dims_w, units="m/s^2"),
            dtheta_prime_dt=Field(
                data=dtheta_prime_dt, name="dtheta_prime_dt_micro",
                dims=dims_3d, units="K/s",
            ),
            drho_prime_dt=Field(
                data=jnp.zeros(shape_3d, dtype=_sd),
                name="drho_prime_dt_micro", dims=dims_3d, units="kg/m^3/s",
            ),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_pd),
                           name="dphis_dt_micro", dims=dims_2d,
                           units="m^2/s^3"),
            dtracers_dt=Field(data=dtracers, name="dtracers_dt_micro",
                              dims=dims_tr, units="1/s"),
        )

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    if options:
        physics_fn.option_tracer_slots = options
        physics_fn.icon_2mom_lwf_bound_width_rel = microphysics_config.seifert_beheng.icon_2mom_lwf_bound_width_rel
    return physics_fn


# ===========================================================================
# MPAS Voronoi non-hydrostatic compressible Euler
# ===========================================================================

# Minimum tracer-slot count per scheme. Identical layout to
# ``_PLANE_MIN_TRACER_SLOTS`` (q_v, q_c, q_r, q_i, q_s, q_g, N_c, N_r,
# N_i). Plane and MPAS NH share the layout because the tracer column
# axis is the same.
_MPAS_NH_MIN_TRACER_SLOTS = dict(_PLANE_MIN_TRACER_SLOTS)


def _make_mpas_nh_microphysics(
    microphysics_config: MicrophysicsConfig,
    dt: float,
) -> Callable:
    """Create microphysics physics_fn for the MPAS NH dycore.

    Mirrors :func:`_make_nonhydrostatic_microphysics` but for
    ``MPASNonHydrostaticState`` (cell-centred quantities on Voronoi
    cells, shape ``(nCells, nlev)``).

    Signature: ``(state, mesh, height_coord, terrain_metric) ->
    MPASNonHydrostaticTendencies``.

    Raises ``ValueError`` on the first call if the state carries
    fewer tracer slots than the selected scheme writes — see
    ``_MPAS_NH_MIN_TRACER_SLOTS`` for the per-scheme minimum.
    """
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import moist_theta_factors
    scheme_name, micro_fn, scheme_config = _get_microphysics_fn(
        microphysics_config
    )
    options = option_tracer_slots(microphysics_config)
    has_hail = "q_h" in options
    condensate_slots = condensate_mass_slots(scheme_name)
    if has_hail:
        condensate_slots += (options["q_h"],)
    is_ml = scheme_name == "ml_emulator"
    _ml_model_cache = [None]
    _min_slots = _min_tracer_slots_for_config(scheme_name, scheme_config)

    def physics_fn(
        state: MPASNonHydrostaticState,
        mesh,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
    ) -> MPASNonHydrostaticTendencies:
        theta_p = state.theta_prime.data
        rho_p = state.rho_prime.data
        tracers = state.tracers.data       # (nCells, nlev, n_tracers)

        theta_0 = height_coord.theta_ref
        rho_0 = height_coord.rho_ref
        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p, rho_0 + rho_p,
        )
        # Moist EOS of the MPAS-NH dynamics (theta_m on the dry density,
        # the scheme's condensate-mass slots): p and T = theta*pi as the PGF
        # sees them.
        _moist = moist_theta_factors(
            theta_total, state.tracers.data,
            condensate_slots=condensate_slots)
        p = pressure_from_eos(
            rho_total, theta_total if _moist is None else theta_total + _moist[0])
        exner = (p / constants.p_ref) ** constants.kappa
        T = theta_total * exner

        nlev = height_coord.n_levels
        shape_cell_3d = (mesh.nCells, nlev)
        shape_edge_3d = state.u.data.shape
        shape_w = state.w.data.shape
        shape_2d = (mesh.nCells,)
        ncol = mesh.nCells
        n_tracers = tracers.shape[-1] if tracers.ndim >= 3 else 0

        if n_tracers < _min_slots:
            raise ValueError(
                f"microphysics scheme {scheme_name!r} writes up to "
                f"{_min_slots} tracer-slot tendencies"
                f"{' including ' + ', '.join(options) if options else ''} (slot layout: "
                f"[0]=q_v, [1]=q_c, [2]=q_r, [3]=q_i, [4]=q_s, "
                f"[5]=q_g, [6]=N_c, [7]=N_r, [8]=N_i), but MPAS NH "
                f"state carries only {n_tracers} tracer slots. "
                f"Allocate at least {_min_slots} tracers or pick a "
                f"scheme with fewer requirements (kessler / sundqvist "
                f"need 3)."
            )

        dims_cell = ("nCells", "nlev")
        dims_edge = ("nEdges", "nlev")
        dims_w = ("nCells", "nlev_half")
        dims_2d = ("nCells",)
        dims_tr = ("nCells", "nlev", "tracer")
        _sd = T.dtype
        _pd = state.phis.data.dtype

        if micro_fn is None:
            return MPASNonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_edge_3d, dtype=_sd),
                            name="du_dt_micro", dims=dims_edge,
                            units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_sd),
                            name="dw_dt_micro", dims=dims_w,
                            units="m/s^2"),
                dtheta_prime_dt=Field(
                    data=jnp.zeros(shape_cell_3d, dtype=_sd),
                    name="dtheta_prime_dt_micro",
                    dims=dims_cell, units="K/s",
                ),
                drho_prime_dt=Field(
                    data=jnp.zeros(shape_cell_3d, dtype=_sd),
                    name="drho_prime_dt_micro",
                    dims=dims_cell, units="kg/m^3/s",
                ),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_pd),
                               name="dphis_dt_micro", dims=dims_2d,
                               units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(tracers),
                                  name="dtracers_dt_micro", dims=dims_tr,
                                  units="1/s"),
            )

        # Terrain-aware layer thickness + half-level pressure.
        z_half_3d = terrain_metric.z_half_3d         # (nCells, nlev+1)
        dz = jnp.abs(z_half_3d[..., :-1] - z_half_3d[..., 1:])
        p_half = reconstruct_half_level_pressure_hydrostatic(
            p_full=p, rho_full=rho_total, z_half=z_half_3d,
        )

        T_col = T
        p_full_col = p
        rho_col = rho_total

        def _get_tracer(idx):
            # Positivity clip on the READ (codex CRM-dycore review): MPAS-NH
            # tracer transport (centered edge averages + vertical advection)
            # is not positivity-preserving either, so microphysics must never
            # read a q<0 — matching the plane / NH / spectral bridges.
            if n_tracers > idx:
                return clip_positive(tracers[..., idx])
            return jnp.zeros((ncol, nlev), dtype=_sd)

        q_v_col = _get_tracer(0)
        hydrometeors = HydrometeorState(
            q_c=_get_tracer(1), q_r=_get_tracer(2), q_i=_get_tracer(3),
            q_s=_get_tracer(4), q_g=_get_tracer(5),
            N_c=number_per_mass_to_per_volume(_get_tracer(6), rho_col),
            N_r=number_per_mass_to_per_volume(_get_tracer(7), rho_col),
            N_i=_get_tracer(8),
        )
        hydrometeors, option_kw = _packed_option_inputs(
            hydrometeors, options, mesh, state.w.data, z_half_3d, tracers, ncol, nlev)

        if is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = MicrophysicsEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output, key=key,
                )
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half, rho_col, dz, dt,
                scheme_config, _ml_model_cache[0],
            )
        else:
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half, rho_col, dz, dt, scheme_config,
                **sundqvist_lane_kwargs(scheme_name, mesh, ncol, n_tracers > 3),
                **thompson_lane_kwargs(scheme_name, lambda: half_level_w_to_full(
                    state.w.data, ncol, nlev)),
                **option_kw,
            )

        dT_dt = micro_out.dT_dt
        dtheta_prime_dt = dT_dt / jnp.clip(exner, 1e-6, None)

        dtracers = jnp.zeros_like(tracers)
        tend_fields = [
            micro_out.dq_v_dt, micro_out.dq_c_dt, micro_out.dq_r_dt,
            micro_out.dq_i_dt, micro_out.dq_s_dt, micro_out.dq_g_dt,
            number_per_volume_to_per_mass(micro_out.dN_c_dt, rho_col),
            number_per_volume_to_per_mass(micro_out.dN_r_dt, rho_col),
            micro_out.dN_i_dt,
        ]
        dtracers = _write_packed_option_tendencies(dtracers, options, micro_out)
        for idx, field in enumerate(tend_fields):
            if n_tracers > idx:
                dtracers = dtracers.at[..., idx].set(field)

        return MPASNonHydrostaticTendencies(
            du_dt=Field(data=jnp.zeros(shape_edge_3d, dtype=_sd),
                        name="du_dt_micro", dims=dims_edge,
                        units="m/s^2"),
            dw_dt=Field(data=jnp.zeros(shape_w, dtype=_sd),
                        name="dw_dt_micro", dims=dims_w,
                        units="m/s^2"),
            dtheta_prime_dt=Field(
                data=dtheta_prime_dt, name="dtheta_prime_dt_micro",
                dims=dims_cell, units="K/s",
            ),
            drho_prime_dt=Field(
                data=jnp.zeros(shape_cell_3d, dtype=_sd),
                name="drho_prime_dt_micro",
                dims=dims_cell, units="kg/m^3/s",
            ),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_pd),
                           name="dphis_dt_micro", dims=dims_2d,
                           units="m^2/s^3"),
            dtracers_dt=Field(data=dtracers, name="dtracers_dt_micro",
                              dims=dims_tr, units="1/s"),
        )

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    if options:
        physics_fn.option_tracer_slots = options
        physics_fn.icon_2mom_lwf_bound_width_rel = microphysics_config.seifert_beheng.icon_2mom_lwf_bound_width_rel
    return physics_fn


# ===========================================================================
# Spectral PE
# ===========================================================================

def _make_spectral_pe_microphysics(
    microphysics_config: MicrophysicsConfig,
    dt: float,
    cloud_config=None,
    clubb_config=None,
) -> Callable:
    """Create microphysics physics_fn for SpectralPEModel.

    Signature: (state, grid, sigma_coord, grid_fields=None) -> SpectralHydrostaticState

    The bridge pulls ``q_v`` and the full hydrometeor state out of
    ``state.tracers`` (when present), runs the column microphysics
    backend, and returns a ``SpectralHydrostaticState`` whose ``T_hat``
    carries the spectral latent-heating tendency *and* whose ``tracers``
    dict carries grid-space ``dq_v_dt`` / ``dq_c_dt`` / ``dq_r_dt`` /
    etc.  The dycore RHS (``spectral_pe_tendencies``) adds these tracer
    tendencies to its own advective tendencies during the SSP-RK stages.

    KNOWN DIFFERENCE (sigma): continuity-derived w, not resolved.
    KNOWN DIFFERENCE (hybrid): native pressure velocity converted to w, not resolved.
    """
    scheme_name, micro_fn, scheme_config = _get_microphysics_fn(microphysics_config)
    options = option_tracers(microphysics_config)
    _sundqvist = scheme_name == "sundqvist"
    is_ml = scheme_name == "ml_emulator"
    _ml_model_cache = [None]
    _incloud = _check_incloud_cloud_config(scheme_config, cloud_config,
                                           clubb_config, scheme_name)

    # Tracer key → MicrophysicsOutput attribute name.  Mirrors the
    # ``HydrometeorState`` field layout in ``microphysics/output.py``
    # plus ``q_v``.  The dycore RHS only flows tendencies for keys that
    # exist on the input ``state.tracers``; missing keys are silently
    # dropped (no carry to write into).
    _TRACER_TEND_MAP = {
        "q_v": "dq_v_dt",
        "q_c": "dq_c_dt",
        "q_r": "dq_r_dt",
        "q_i": "dq_i_dt",
        "q_s": "dq_s_dt",
        "q_g": "dq_g_dt",
        "N_c": "dN_c_dt",
        "N_r": "dN_r_dt",
        "N_i": "dN_i_dt",
        "N_s": "dN_s_dt",
    }

    _TRACER_TEND_MAP.update({
        t.name: "dn_inact_dt" if t.name == N_INACT_TRACER else f"d{t.name}_dt"
        for t in options})

    def physics_fn(state, grid, sigma_coord, grid_fields=None,
                   phys_state=None, return_sfc_precip=False):
        # Transform spectral state to grid space
        fields = grid_fields
        if fields is None:
            fields = spectral_pe_to_grid(state, grid, sigma_coord)
        T = fields['T']
        p_s = fields['p_s']

        nlev = sigma_coord.n_levels
        n_lat, n_lon = p_s.shape

        zero_3d = jnp.zeros_like(state.vor_hat.data)
        zero_2d = jnp.zeros_like(state.lnps_hat.data)
        # Pin the column-physics dtype to the gridded state precision so
        # we do not silently flow x64 zeros into the column path.
        _state_dtype = T.dtype

        if return_sfc_precip and micro_fn is not None:
            # #2277: the surface precip is recorded only when every water
            # species the scheme writes is carried -- a dropped tendency would
            # report water leaving a column that never lost it.
            base_water = tuple(n for n in WATER_MASS_SPECIES if n != "q_h")
            _need = base_water[:min(
                min_tracer_slots(scheme_name, scheme_config),
                len(base_water))]
            _need += tuple(t.name for t in options if t.name == "q_h")
            _missing = [n for n in _need
                        if state.tracers is None or n not in state.tracers]
            if _missing:
                raise ValueError(
                    f"microphysics '{scheme_name}' writes {list(_need)}, but "
                    f"the spectral state lacks {_missing}: its tendency would "
                    "be dropped while the surface precipitation is recorded. "
                    "Carry those tracers.")

        if micro_fn is None:
            # Mirror the input tracer pytree shape with zeros so the
            # orchestrator's accumulator and the dycore RHS see a
            # consistent tendency structure even when microphysics is
            # disabled.
            _z = SpectralHydrostaticState(
                vor_hat=state.vor_hat.replace(data=zero_3d),
                div_hat=state.div_hat.replace(data=zero_3d),
                T_hat=state.T_hat.replace(data=jnp.zeros_like(state.T_hat.data)),
                lnps_hat=state.lnps_hat.replace(data=zero_2d),
                phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
                tracers=zero_like_tracers(state.tracers),
            )
            if not return_sfc_precip:
                return _z
            _p0 = jnp.zeros((n_lat, n_lon), dtype=p_s.dtype)
            return _z, (_p0, _p0)

        # Pressure at full and half levels
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        # Reshape to columns
        ncol = n_lat * n_lon
        T_col = T.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)

        # Pull tracer fields out of ``state.tracers`` and reshape to the
        # column-physics ``(ncol, nlev)`` layout.  Backend microphysics
        # schemes assume non-negative mixing ratios, so clip on the way
        # in (matches the hydrostatic bridge's ``_get_tracer``).
        require_thompson_tracers(scheme_name, state.tracers, scheme_config)
        def _get_tracer(name):
            if state.tracers is not None and name in state.tracers:
                raw = state.tracers[name]
                data = raw.data if hasattr(raw, "data") else raw
                return jnp.maximum(data.reshape(ncol, nlev), 0.0)
            return jnp.zeros((ncol, nlev), dtype=_state_dtype)

        q_v_col = _get_tracer("q_v")

        # Moist (virtual-temperature) density/thickness — see the hydrostatic
        # bridge note above.
        rho = _compute_rho(T_col, p_full_col, q_v_col)
        dz = _compute_heights_from_sigma(T_col, p_half_col, q_v_col)

        hydrometeors = HydrometeorState(
            q_c=_get_tracer("q_c"),
            q_r=_get_tracer("q_r"),
            q_i=_get_tracer("q_i"),
            q_s=_get_tracer("q_s"),
            q_g=_get_tracer("q_g"),
            # stored per MASS, used per VOLUME — see _PER_MASS_NUMBER_SPECIES
            N_c=number_per_mass_to_per_volume(_get_tracer("N_c"), rho),
            N_r=number_per_mass_to_per_volume(_get_tracer("N_r"), rho),
            N_i=_get_tracer("N_i"),
            N_s=(_get_tracer("N_s") if state.tracers is not None
                 and "N_s" in state.tracers else None),
        )

        if is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = MicrophysicsEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output, key=key,
                )
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half_col, rho, dz, dt,
                scheme_config, _ml_model_cache[0],
            )
        else:
            _kw = {}
            if options:
                def option_w():
                    if "div" not in fields:
                        raise ValueError(f"microphysics={scheme_name!r} needs spectral grid "
                                         "divergence to diagnose resolved w.")
                    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
                        omega = spectral_host_omega(state, grid, sigma_coord, fields)
                        return diagnose_grid_w_from_omega(
                            omega.reshape(ncol, nlev), T_col, p_full_col, q_v_col)
                    return _spectral_w(fields, p_s, sigma_coord, T_col, p_full_col,
                                       q_v_col, ncol, nlev, scheme_name)

                hydrometeors, _kw = _named_option_inputs(
                    hydrometeors, options, state, grid, dz, option_w, fields.get("phis"), scheme_name)
            if _incloud:
                # Gaussian latitudes [rad] (n_lat,), broadcast to the
                # (n_lat, n_lon) column order of T_col.
                _lat_col = jnp.broadcast_to(
                    jnp.asarray(grid.lat)[:, None], (n_lat, n_lon)
                ).reshape(ncol)
                _kw["cloud_fraction"], _ramp, _ = _incloud_liquid_cloud_fraction(
                    phys_state, q_v_col, T_col, p_full_col, p_half_col,
                    hydrometeors.q_i, _lat_col, cloud_config, clubb_config)
                if _ramp is not None:
                    _kw["qsatfac_ramp"] = _ramp
            micro_out = micro_fn(
                T_col, q_v_col, hydrometeors,
                p_full_col, p_half_col, rho, dz, dt, scheme_config, **_kw,
                **sundqvist_lane_kwargs(
                    scheme_name, grid, ncol,
                    state.tracers is not None and "q_i" in state.tracers,
                    phys_state),
                **thompson_lane_kwargs(scheme_name, lambda: _spectral_w(
                    fields, p_s, sigma_coord, T_col, p_full_col, q_v_col,
                    ncol, nlev)),
            )

        dT_dt = micro_out.dT_dt.reshape(n_lat, n_lon, nlev)

        # Transform T tendency to spectral space
        dT_hat = sh_analysis_3d(grid, dT_dt)

        # Build the tracer tendency dict in grid-space ``(n_lat, n_lon,
        # nlev)`` layout, matching ``SpectralHydrostaticState.tracers``.
        # Wrap each tendency back into the same container type as the
        # input state's tracer (``Field`` vs raw ``jax.Array``) so the
        # SSP-RK ``tree.map`` pytree leaves line up.  Untouched tracer
        # keys are mirrored as zeros via ``zero_like_tracers``.
        tracers_tend = None
        if state.tracers is not None:
            tt = {}
            for name, attr in _TRACER_TEND_MAP.items():
                if name not in state.tracers:
                    continue
                template = state.tracers[name]
                _tend_col = getattr(micro_out, attr)
                if name == "N_s" and _tend_col is None:
                    continue
                if name in _PER_MASS_NUMBER_SPECIES:
                    # Back to the per-MASS storage the dycore transports.
                    _tend_col = number_per_volume_to_per_mass(_tend_col, rho)
                tend_grid = _tend_col.reshape(
                    n_lat, n_lon, nlev,
                )
                if hasattr(template, "data") and hasattr(template, "replace"):
                    tt[name] = template.replace(
                        data=tend_grid.astype(template.data.dtype),
                    )
                else:
                    tt[name] = tend_grid.astype(template.dtype)
            # Mirror any untouched tracer keys (e.g. a passive scalar
            # the user attached) as zeros so the orchestrator's
            # accumulator and the dycore RHS see a complete pytree.
            zeros = zero_like_tracers(state.tracers)
            if zeros is not None:
                for k, zv in zeros.items():
                    tt.setdefault(k, zv)
            tracers_tend = tt

        tend = SpectralHydrostaticState(
            vor_hat=state.vor_hat.replace(data=zero_3d),
            div_hat=state.div_hat.replace(data=zero_3d),
            T_hat=state.T_hat.replace(data=dT_hat),
            lnps_hat=state.lnps_hat.replace(data=zero_2d),
            phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
            tracers=tracers_tend,
        )
        out = (tend,)
        if _sundqvist:
            out = out + (sundqvist_carry_update(micro_out, phys_state),)
        if return_sfc_precip:
            # Surface precip [kg/m^2/s, +down] the scheme computes, and its
            # frozen part (None when the scheme does not publish it), as on the
            # hydrostatic bridge (#2277).
            _pf = micro_out.precip_frozen
            out = out + ((
                micro_out.precipitation.reshape(n_lat, n_lon).astype(p_s.dtype),
                None if _pf is None
                else _pf.reshape(n_lat, n_lon).astype(p_s.dtype)),)
        return out[0] if len(out) == 1 else out

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    if _incloud:
        physics_fn._wants_phys_state_ro = True
    # #2277: accepts ``return_sfc_precip=True`` (last return: surface precip).
    physics_fn._emits_sfc_precip = True
    if _sundqvist:
        # Writes the gscond previous-step carry (zc_*), second return.
        physics_fn._writes_phys_state = True
    return physics_fn
