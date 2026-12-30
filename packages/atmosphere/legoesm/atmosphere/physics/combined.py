"""Combined physics orchestrator for legoESM.

Provides `PhysicsConfig` and `make_physics()`, which create a single
physics function that combines radiation, convection, turbulence,
microphysics, and **gravity wave drag** tendencies. Each sub-module
can be independently enabled/disabled via its ``scheme`` field (set to
``"none"`` to disable).

Gravity wave drag is included as a first-class component on equal
footing with the other parameterizations; the supported schemes are
``"rayleigh"``, ``"lindzen"``, ``"mcfarlane"``, ``"hines"``,
``"prognostic_spectral"``, ``"e3sm_cam"``, ``"ml_emulator"``, and
``"none"`` (see ``GravityWaveDragConfig``).

The combined function accepts an optional ``phys_state`` (``PhysicsState``)
argument.  When provided, prognostic physics variables (TKE, convective
mass flux, GWD wave action) are read from and written to the state,
enabling checkpoint/restart, ensemble ``vmap``, and clean JIT tracing.

Example
-------
>>> from legoesm.atmosphere.physics import (
...     PhysicsConfig, make_physics,
...     RadiationConfig, ConvectionConfig, TurbulenceConfig,
...     MicrophysicsConfig, GravityWaveDragConfig,
... )
>>> config = PhysicsConfig(
...     radiation=RadiationConfig(scheme="gray"),
...     convection=ConvectionConfig(scheme="sbm"),
...     turbulence=TurbulenceConfig(scheme="louis"),
...     microphysics=MicrophysicsConfig(scheme="kessler"),
...     gravity_wave_drag=GravityWaveDragConfig(scheme="lindzen"),
... )
>>> physics_fn = make_physics(config, model_type="hydrostatic", dt=300.0)
>>> state = model.step_with_physics(state, dt, physics_fn)
"""

from __future__ import annotations

import functools
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.core.tracers import N_INACT_TRACER, THOMPSON_AEROSOL_TRACERS
from legoesm.core.state import (
    MPAS_SFC_DIAG_CONVECTIVE_KEYS,
    SW_DOWN_SFC_BANDS,
    HydrostaticTendencies,
    NonHydrostaticTendencies,
)

from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import (
    IconCloudCoverConfig, validate_icon_koe_config,
)
from legoesm.atmosphere.physics.convection.config import ConvectionConfig
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.microphysics.config import (
    condensate_mass_slots, condensate_mass_species,
    MicrophysicsConfig, resolve_warm_rain_scheme)
from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
from legoesm.atmosphere.physics.dry_adjustment import (
    DryAdjustmentConfig,
    make_dry_adjustment_physics,
)
from legoesm.atmosphere.physics.methane_oxidation import MethoxConfig, make_methox_physics
from legoesm.atmosphere.physics.cam6_h2o_ch4ox import make_cam6_h2o_ch4ox_physics
from legoesm.atmosphere.physics.radiation.ozone_cariolle import (
    OzoneCariolleConfig, make_cariolle_physics)

from legoesm.atmosphere.physics.microphysics._warm_rain import mg2_snow_after_instant_changes
from legoesm.atmosphere.physics.radiation.integration import (
    SNOW_INTO_MG2_KEY,
    make_radiation_physics,
)
from legoesm.atmosphere.physics.convection.integration import (
    make_convection_physics,
)
from legoesm.atmosphere.physics.turbulence.integration import (
    HOST_OMEGA_FORCING_KEY,
    get_turbulence_fn,
    make_turbulence_physics,
    mpas_host_omega,
    resolved_clubb_config,
    turbulence_carry_field,
)
from legoesm.atmosphere.physics.microphysics.integration import (
    make_microphysics_physics,
)
from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
    make_gwd_physics,
)
from legoesm.atmosphere.physics.physics_state import (
    PHYSSTATE_PER_CALL_INPUTS,
    reads_coupler_air,
    require_icon_qc_sgs,
    update_physics_state,
)
from legoesm.atmosphere.physics.tofd import (TOFDParameters, TOFD_DIAGNOSTICS, make_tofd_physics,
    refresh_tofd_state, validate_tofd_parameters)
from legoesm.atmosphere.physics.gradient import (
    PhysicsGradientConfig,
    apply_freeze,
    apply_freeze_update,
    gradient_slice,
    require_default_gradient,
    require_gradient_targets,
    validate_physics_gradient,
    wrap_physics_fn,
)
from legoesm.atmosphere.physics._shared import (
    require_positive_top_pressure, validate_height_form, zero_like_tracers)
from legoesm.grids.voronoi import reconstruct_cell_velocity
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    spectral_pe_to_grid,
)


_NUMBER_OPTION_TRACERS = (N_INACT_TRACER, *(t.name for t in THOMPSON_AEROSOL_TRACERS))


class PhysicsConfig(NamedTuple):
    """Unified physics configuration.

    Holds sub-configurations for every physics module.  Set the
    ``scheme`` field of any sub-config to ``"none"`` to disable that
    module entirely.

    Fields
    ------
    radiation : RadiationConfig
        Radiation configuration (schemes: "gray", "rrtmgp", "none").
    convection : ConvectionConfig
        Convection configuration (schemes: "sbm", "dca", "kuo",
        "mass_flux", "edmf", "zhang_mcfarlane", "kain_fritsch",
        "emanuel", "tiedtke", "bechtold", "none").
    turbulence : TurbulenceConfig
        Turbulence configuration (schemes: "smagorinsky", "louis",
        "tke", "mynn25", "clubb_lite", "clubb", "holtslag_boville",
        "ysu", "edmf", "none").
    microphysics : MicrophysicsConfig
        Microphysics configuration (schemes: "kessler", "sundqvist",
        "seifert_beheng", "morrison", "thompson", "thompson_aerosol", "p3", "sdm",
        "fast_sbm", "ml_emulator", "ifs_cloudsc", "icon_graupel", "icon_cloudice", "icon_cloudice2mom", "icon_aes_graupel",
        "none").
    gravity_wave_drag : GravityWaveDragConfig
        Gravity wave drag configuration (schemes: "rayleigh", "lindzen",
        "mcfarlane", "hines", "prognostic_spectral", "e3sm_cam",
        "ml_emulator", "none").
    gradient : PhysicsGradientConfig
        How the physics is differentiated (frozen modules, gradient stops,
        kernel backward overrides); never changes forward values.  Default:
        the exact derivative.  Hydrostatic/MPAS builder only.
    icon_koe : IconCloudCoverConfig
        Shared settings for KOE cloud diagnosis and convection type routing.
    """
    radiation: RadiationConfig = RadiationConfig()
    convection: ConvectionConfig = ConvectionConfig()
    turbulence: TurbulenceConfig = TurbulenceConfig()
    microphysics: MicrophysicsConfig = MicrophysicsConfig()
    gravity_wave_drag: GravityWaveDragConfig = GravityWaveDragConfig()
    # OpenIFS 49r1 METHOX water source (MPAS lane only; enabled=False = off).
    methox: MethoxConfig = MethoxConfig()
    # OpenIFS 49r1 Cariolle chemistry of the advected o3_ifs tracer (MPAS lane
    # only; tracer only, radiation keeps its own ozone).
    cariolle: OzoneCariolleConfig = OzoneCariolleConfig()
    tofd_beljaars: bool = False
    tofd: TOFDParameters = TOFDParameters()
    # Derivative treatment of the physics (gradient.py); default = exact.
    gradient: PhysicsGradientConfig = PhysicsGradientConfig()
    # Hydrostatic combined physics (the hydrostatic and MPAS lanes): each
    # module call under jax.checkpoint (reverse mode stores the module's
    # inputs and recomputes it -- one extra module forward per gradient step,
    # a fraction of the residual memory).  Forward values are the same either
    # way.  The spectral and nonhydrostatic builders do not read it.
    module_checkpoint: bool = True
    icon_koe: IconCloudCoverConfig = IconCloudCoverConfig()
    # CAM6 prescribed H2O source from CH4 oxidation (forcing["h2o_ch4ox_*"], every step).
    cam6_h2o_ch4ox: bool = False
    # Hydrostatic height form handed to ZM, CLUBB, the orographic drag and
    # the form drag (``_shared.HEIGHT_FORMS``; MPAS lane only).  Microphysics
    # keeps the pressure-thickness depth, as CAM's MG2 does.
    height_form: str = "pressure_thickness"
    # CAM6 dadadj, first in the physics sequence (MPAS lane only; enabled=False = off).
    dry_adjustment: DryAdjustmentConfig = DryAdjustmentConfig()


def _micro_liquid_from_closure_on(microphysics_config) -> bool:
    """True when the RESOLVED microphysics sub-config hands liquid to the closure.

    Reads the materialized sub-config, not the top-level switch, so a
    hand-built ``MicrophysicsConfig(morrison=MorrisonConfig(...))`` is seen.
    """
    if microphysics_config is None:
        return False
    # ``or ""`` because getattr(obj, None, default) raises TypeError rather
    # than returning the default, and a None scheme would crash the guard
    # itself (GLM).
    sub = getattr(microphysics_config,
                  getattr(microphysics_config, "scheme", "") or "", None)
    return bool(getattr(sub, "liquid_from_closure", False))


def _clubb_liquid_partition_on(turbulence_config) -> bool:
    """Is CLUBB's cloud-liquid exchange selected on this RESOLVED config?

    Reads the sub-config dispatch will actually run, not the experiment-level
    flag: ``TurbulenceConfig.clubb`` defaults to None and the factory
    substitutes a fresh ``CLUBBConfig()``, and an authoritative
    ``turbulence_override`` can carry the lever without the flag ever being set.
    """
    on = bool(getattr(turbulence_config, "liquid_partition", False))
    scheme = getattr(turbulence_config, "scheme", None)
    if on and scheme != "clubb":
        # Refuse, not False: make_physics skips the turbulence factory (and its
        # own guard) for scheme="none", so False here would build a model that
        # silently runs without the exchange that was selected (codex).
        raise ValueError(
            "TurbulenceConfig.liquid_partition is CLUBB's cloud-liquid "
            f"exchange; scheme={scheme!r} has no closure liquid to exchange. "
            "Use scheme='clubb' or leave it off.")
    return on


def make_physics(
    config: PhysicsConfig,
    model_type: str = "hydrostatic",
    *,
    dt: float = 300.0,  # coeff-ok: default physics timestep [s]
    column_mesh=None,
    sfc_albedo_override=None,
    sfc_emissivity_override=None,
    need_rad: bool = True,
    rad_update_steps: int = 1,
    f_land=None,
    land_beta: float = 1.0,
    budget_ledger: bool = False,
    budget_ledger_level_weight=None,
    physics_cadence: str = "off",
    physics_cadence_steps: int = 1,
    cld_macmic_num_steps: int = 1,
    surface_bulk_coeffs="default",
    momentum_rows: bool = False,
    cam6_activation=None,
    cam6_radiation_aerosol=None,
    mynn_initflag=None,
    cirrus_aerosol=None,
    five=None,
    five_host_coord=None,
    tofd_halo_exchange=None,
    icon_mtnmask=None,
    hetfrz_aerosol=None,
) -> Callable:
    """Create a combined physics function for a dynamical core.

    ``momentum_rows`` (MPAS-type columns only; default False = the same
    program): every module's per-level wind tendency is also published on
    the combined tendency as ``momentum_rows`` (one row per budget-ledger
    process), the unscaled rates a momentum budget needs.

    With the budget ledger enabled, the combined spectral PE function returns
    per-column physics rows after the physics state and before any requested
    surface precipitation.

    ``five``: a :class:`~legoesm.atmosphere.physics.five.FiveConfig`; None or
    ``enabled=False`` (default) returns exactly the function built without it.
    ``five_host_coord``: the host hybrid coordinate FIVE nests its fine grid in.
    ``icon_mtnmask``: the static mountain mask for the hydrostatic/MPAS
    convection bridge, in local cell order.

    The returned function calls each enabled physics module and sums
    their tendencies. In the hydrostatic 3-D and single-column hosts and
    the hydrostatic MPAS host, active microphysics reads the state after
    one full MYNN update (macmic or single-column microphysics sub-stepping
    with MYNN is refused). At one macmic step, other turbulence schemes
    keep their existing parallel split with microphysics, including on
    spectral PE and nonhydrostatic CD-grid. The compiled column physics
    pipeline is separate and retains its parallel split.

    Parameters
    ----------
    config : PhysicsConfig
        Unified physics configuration.
    model_type : str
        One of ``"hydrostatic"``, ``"nonhydrostatic"``, ``"spectral_pe"``,
        ``"mpas"``.
    dt : float
        Model time step [s].
    column_mesh : jax.sharding.Mesh or None, optional
        Issue #273 follow-up.  When supplied (build via
        ``legoesm.parallel.column_shard.create_column_mesh``), the
        per-column radiation kernel is sharded across the mesh's
        ``'col'`` axis so a device count that fails cubed-sphere
        face-divisibility (e.g. 4-GPU node) still keeps every device
        busy on the radiation hot path.  Default ``None`` preserves
        bit-exact behavior.
    need_rad : bool, optional
        Radiation sub-cycle selector (hydrostatic / MPAS paths only).
        ``True`` (default) builds the full-physics variant that solves
        radiation every call AND caches the resulting heating tendency in
        ``PhysicsState.rad_heating``.  ``False`` builds the held-radiation
        variant that SKIPS the RRTMGP/gray solve and re-uses the cached
        ``rad_heating`` instead — the driver alternates the two by
        ``step % rad_update_steps`` to run radiation on a coarse (e.g.
        1-hour) cadence (CESM/E3SM standard) while every other module runs
        every step.  When radiation is ``scheme="none"`` the flag is inert.
    rad_update_steps : int, optional
        With ICON KOE, a cadence greater than one makes radiation read the
        profiles carried into the call. At one, it reads the current diagnosis.

    Returns
    -------
    Callable
        Physics function with the correct signature for *model_type*.
        Carries a ``_requires_phys_state`` attribute: ``True`` when the
        configured schemes are stateful (prognostic TKE-family /
        MYNN-2.5 turbulence, prognostic-spectral GWD, prognostic
        convection), so step wrappers that cannot thread the
        ``PhysicsState`` carry can refuse loudly instead of silently
        reseeding every step (issue #405/#413).
    """
    # CAM7 CLUBB-MF plume cloud: the producer (turbulence clubb_mf) and the
    # consumer (cam6_clubb clubb_mf_cloud) must agree, else the plume cloud is
    # silently dropped or read as zeros.  A run with no radiation cloud scheme
    # (e.g. the SCM shallow-cumulus cases) runs the flux alone.
    _cc = getattr(getattr(config, "radiation", None), "cloud_config", None)
    _mf_on = bool(getattr(getattr(config, "turbulence", None), "clubb_mf", False))
    _mf_cloud = bool(getattr(_cc, "clubb_mf_cloud", False))
    _cam6 = (getattr(_cc, "scheme", None) if _cc is not None else
             getattr(getattr(config, "radiation", None), "cloud_scheme", None)) == "cam6_clubb"
    if _mf_cloud and not (_mf_on and _cam6):
        raise ValueError(
            "CloudConfig.clubb_mf_cloud needs TurbulenceConfig.clubb_mf and the "
            "cam6_clubb cloud scheme.")
    if _mf_on and _cam6 and not _mf_cloud:
        raise ValueError(
            "TurbulenceConfig.clubb_mf with the cam6_clubb cloud scheme must set "
            "CloudConfig.clubb_mf_cloud (CAM7 hands the plume cloud to radiation).")
    # Build-time surface overrides (e.g. AIMIP's trained spatial sfc_albedo /
    # sfc_emissivity) are routed to the radiation solve as per-call overrides so
    # a trained value never touches RRTMGPConfig.sfc_* (RRTMGP's solver-cache
    # key). Only the spectral_pe combined path threads them today; reject loudly
    # elsewhere rather than silently dropping a trained surface field.
    # MPAS consumes f_land and land_beta. ICON additionally uses the static
    # land fraction when the hydrostatic or spectral grid does not supply it.
    if config.radiation.cloud_scheme == "icon_koe":
        if config.turbulence.scheme != "icon_turb":
            raise ValueError("cloud_scheme='icon_koe' requires turbulence='icon_turb'")
        if config.radiation.scheme != "rrtmgp" or not config.radiation.rrtmgp.include_clouds:
            raise ValueError("cloud_scheme='icon_koe' requires scheme='rrtmgp' with include_clouds=True")
        validate_icon_koe_config(config.icon_koe)
        optics = config.radiation.cloud_config
        if optics is not None and (optics.scheme != "icon_koe" or optics.cap_floor_on):
            raise ValueError("ICON KOE requires its own cloud optics without a cover floor")
        if physics_cadence != "off" or physics_cadence_steps != 1:
            raise ValueError("cloud_scheme='icon_koe' cannot hold non-radiative physics")
        if model_type not in ("hydrostatic", "mpas", "spectral_pe"):
            if model_type == "nonhydrostatic":
                raise NotImplementedError(
                    "cloud_scheme='icon_koe' needs the previous PhysicsState.qc_sgs; "
                    "the native nonhydrostatic CD-grid driver discards PhysicsState")
            raise ValueError(f"Unknown model_type {model_type!r} has no supported ICON KOE carry path")
        if model_type == "spectral_pe" and (not need_rad or rad_update_steps != 1):
            raise NotImplementedError(
                "Spectral ICON KOE requires every-step radiation: the spectral "
                "driver does not supply held radiative heating")
        if cld_macmic_num_steps != 1:
            raise ValueError("cloud_scheme='icon_koe' requires cld_macmic_num_steps=1")
        if config.microphysics.scheme == "ifs_cloudsc":
            raise ValueError("cloud_scheme='icon_koe' cannot run with microphysics='ifs_cloudsc'")
    icon_structured = (config.turbulence.scheme == "icon_turb"
                       and model_type in ("hydrostatic", "spectral_pe"))
    if model_type != "mpas" and (land_beta != 1.0
                                 or (f_land is not None and not icon_structured)):
        raise ValueError(
            "f_land/land_beta are MPAS-only land surface boundary knobs "
            f"(model_type={model_type!r} would silently ignore them)."
        )
    if (sfc_albedo_override is not None or sfc_emissivity_override is not None) \
            and model_type != "spectral_pe":
        raise ValueError(
            "sfc_albedo_override / sfc_emissivity_override are only wired for "
            f"model_type='spectral_pe', got {model_type!r}."
        )
    if physics_cadence not in ("off", "write"):
        raise ValueError(
            f"physics_cadence must be 'off' or 'write'; got {physics_cadence!r}")
    if physics_cadence != "off" and model_type != "mpas":
        raise ValueError(
            "physics_cadence (physics_update_steps > 1) is wired into the MPAS "
            f"lane only; model_type={model_type!r} would silently ignore it")
    if (not isinstance(physics_cadence_steps, int)
            or isinstance(physics_cadence_steps, bool) or physics_cadence_steps < 1):
        raise ValueError(
            f"physics_cadence_steps must be an int >= 1, got {physics_cadence_steps!r}")
    if physics_cadence == "off" and physics_cadence_steps != 1:
        raise ValueError(
            f"physics_cadence_steps={physics_cadence_steps} with physics_cadence="
            "'off' would be silently ignored; pass physics_cadence='write'")
    if (not isinstance(cld_macmic_num_steps, int)
            or isinstance(cld_macmic_num_steps, bool) or cld_macmic_num_steps < 1):
        raise ValueError(
            f"cld_macmic_num_steps must be an int >= 1, got {cld_macmic_num_steps!r}")
    if not isinstance(config.tofd_beljaars, bool):
        raise ValueError("tofd_beljaars must be bool")
    validate_tofd_parameters(config.tofd)
    if config.tofd_beljaars and config.microphysics.scheme == "ifs_cloudsc":
        raise ValueError("tofd_beljaars cannot use ifs_cloudsc's prior-state turbulence split")
    if config.tofd_beljaars and model_type != "mpas":
        raise ValueError("tofd_beljaars requires the native MPAS physics lane")
    # VOTE-PENDING: KOE uses the original radiation state. The isolated
    # TOFD split applies TOFD before calling radiation on the evolved state.
    if config.tofd_beljaars and config.radiation.cloud_scheme == "icon_koe":
        raise ValueError("VOTE-PENDING: select the KOE/TOFD radiation ordering")
    if validate_height_form(config.height_form) == "cam_fv":
        if model_type != "mpas":
            raise ValueError("height_form='cam_fv' is wired on the MPAS lane only; "
                             f"got model_type={model_type!r}")
        if (config.convection.scheme not in ("zhang_mcfarlane", "none")
                or config.turbulence.scheme not in ("clubb", "none")
                or config.gravity_wave_drag.scheme not in ("mcfarlane", "cam6_ridge", "none")):
            raise ValueError(
                "height_form='cam_fv' is audited for convection='zhang_mcfarlane', "
                "turbulence='clubb' and gravity_wave_drag='mcfarlane' / 'cam6_ridge' only (their "
                "hosts follow CAM's layer-mass convention); got convection="
                f"{config.convection.scheme!r}, turbulence="
                f"{config.turbulence.scheme!r}, gravity_wave_drag="
                f"{config.gravity_wave_drag.scheme!r}")
    if cld_macmic_num_steps != 1 and model_type not in (
            "hydrostatic", "mpas", "spectral_pe"):
        raise ValueError(
            "cld_macmic_num_steps > 1 (CAM macrophysics/microphysics sub-cycle) is "
            "wired into the hydrostatic/MPAS/spectral combined physics only; got "
            f"{model_type!r}")
    # CLUBB's liquid exchange REPLACES the host's cloud water, so the
    # microphysics has to read the replaced value.  That ordering exists only in
    # the macmic branch of ``_accumulate_step`` below: at N=1 it returns the
    # PARALLEL ``_accumulate``, where every module is evaluated on the same
    # start-of-step state and the tendencies are summed, leaving the
    # microphysical sinks computed from the pre-exchange liquid.  Autoconversion
    # goes as roughly the 2.5th power of cloud water, so that sink is wrong by
    # nearly an order of magnitude -- and water is still conserved, so nothing
    # fails.  Checked HERE, against the RESOLVED turbulence config, because the
    # experiment-level flag is not the only way in: an authoritative
    # turbulence_override carrying TurbulenceConfig(liquid_partition=True), or a
    # direct make_physics call, both reach this factory without it (codex).
    # The MICROPHYSICS half alone deletes the model's only liquid source, so it
    # is the more dangerous half to reach by itself -- the mirror of the
    # turbulence-side guard below, and the same defect class both reviewers
    # found on that side.  A direct ``make_physics`` call bypasses every
    # ExperimentConfig guard, and they all key off the turbulence side.
    if (_micro_liquid_from_closure_on(config.microphysics)
            and not _clubb_liquid_partition_on(config.turbulence)):
        raise ValueError(
            "MorrisonConfig.liquid_from_closure=True without the CLUBB liquid "
            "partition delivering liquid: the microphysics would stop "
            "condensing and nothing would replace it, leaving the model with "
            "NO cloud-liquid source at all. Enable both halves together "
            "(ExperimentConfig.clubb_liquid_partition drives them), or "
            "neither.")
    if _clubb_liquid_partition_on(config.turbulence) and cld_macmic_num_steps < 2:
        raise ValueError(
            "TurbulenceConfig.liquid_partition needs cld_macmic_num_steps>=2: the "
            "closure REPLACES the host cloud water, so the microphysics must "
            "run on the replaced value, and only the macro/micro sub-cycle "
            f"applies the modules in sequence. At cld_macmic_num_steps="
            f"{cld_macmic_num_steps} they are evaluated in parallel on the same "
            "state and summed, leaving the microphysical sinks evaluated on the "
            "pre-exchange liquid.")
    # Surface exchange with no turbulence scheme (``surface_bulk_coeffs``
    # ``(C_H, C_E, latent)``): "default" = the default-coefficient bulk law
    # whenever turbulence is "none" on a model type that carries it; ``None``
    # = no surface exchange (surface_bulk_scheme="none").  The nonhydrostatic
    # lane has no bulk module.
    _bulk_models = ("hydrostatic", "mpas", "spectral_pe")
    if (config.convection.scheme == "tiedtke"
            and config.turbulence.scheme == "none"):
        raise ValueError(
            "convection='tiedtke' (WRF port) reads the previous step's "
            "boundary-layer q_v tendency and surface water flux (WRF "
            "qvpblten / qfx) from the turbulence scheme; with "
            "turbulence='none' they would stay at their zero seed")
    if (config.convection.scheme == "tiedtke" and physics_cadence != "off"
            and physics_cadence_steps > 1):
        raise ValueError(
            "convection='tiedtke' (WRF port) reads this step's dynamics q_v "
            "tendency (qvften); physics_cadence_steps="
            f"{physics_cadence_steps} would drop the intervening dynamics "
            "steps. Run tiedtke with physics_cadence_steps=1")
    if (config.convection.zhang_mcfarlane.positivity_after_zm
            and not (model_type == "mpas" and cld_macmic_num_steps >= 2
                     and config.convection.scheme == "zhang_mcfarlane")):
        raise ValueError(
            "positivity_after_zm=True runs only inside the MPAS macmic loop "
            "(model_type='mpas', cld_macmic_num_steps >= 2, convection="
            f"'zhang_mcfarlane'); got model_type={model_type!r}, "
            f"cld_macmic_num_steps={cld_macmic_num_steps}, convection="
            f"{config.convection.scheme!r}.")
    if config.convection.scheme == "tiedtke" and cld_macmic_num_steps > 1:
        raise ValueError(
            "convection='tiedtke' (WRF port) reads the previous step's "
            "turbulence q_v tendency and surface water flux; "
            f"cld_macmic_num_steps={cld_macmic_num_steps} sub-cycles "
            "turbulence and each sub-step overwrites them. Run tiedtke with "
            "cld_macmic_num_steps=1")
    if config.turbulence.scheme == "mynn25" and cld_macmic_num_steps > 1:
        raise ValueError(
            "turbulence='mynn25' (WRF MYNN-EDMF) runs once per physics step "
            "with the cold-start initflag on the first; cld_macmic_num_steps="
            f"{cld_macmic_num_steps} would sub-cycle it (and re-initialise on "
            "every sub-step of the first). Run it with cld_macmic_num_steps=1")
    if isinstance(surface_bulk_coeffs, str):
        if surface_bulk_coeffs != "default":
            raise ValueError(
                f"surface_bulk_coeffs={surface_bulk_coeffs!r}: pass "
                "'default', None, or (C_H, C_E, latent).")
        from legoesm.atmosphere.physics.turbulence.surface_layer import (
            C_E_BULK_DEFAULT, C_H_BULK_DEFAULT)
        surface_bulk_coeffs = (
            (C_H_BULK_DEFAULT, C_E_BULK_DEFAULT, True)
            if (config.turbulence.scheme == "none"
                and model_type in _bulk_models) else None)
    if surface_bulk_coeffs is not None and model_type not in _bulk_models:
        raise ValueError(
            f"surface_bulk_coeffs is wired for model_type {_bulk_models}; "
            f"{model_type!r} would silently drop the surface exchange.")
    if config.methox.enabled and model_type != "mpas":
        raise ValueError("ifs_methox runs only on the MPAS column lane; "
                         f"got model_type={model_type!r}")
    if config.cam6_h2o_ch4ox and model_type != "mpas":
        raise ValueError("cam6_h2o_ch4ox runs only on the MPAS column lane; "
                         f"got model_type={model_type!r}")
    if config.cam6_h2o_ch4ox and config.methox.enabled:
        raise ValueError("ifs_methox and cam6_h2o_ch4ox are both methane water "
                         "sources; select one")
    if config.radiation.rrtmgp.held_heating_mass_rescale and (
            config.radiation.scheme == "ecrad_ifs"
            or model_type not in ("hydrostatic", "mpas")):
        raise ValueError(
            "held_heating_mass_rescale acts on the held heating of the "
            f"hydrostatic/mpas lanes, not under ecrad_ifs; got scheme="
            f"{config.radiation.scheme!r}, model_type={model_type!r}")
    if config.dry_adjustment.enabled and (
            model_type != "mpas" or int(cld_macmic_num_steps) < 2
            or config.microphysics.scheme == "ifs_cloudsc"
            or config.radiation.cloud_scheme == "icon_koe"):
        raise ValueError(
            "cam_dry_adjustment runs first in the CAM sequential physics order: "
            "it needs the MPAS column lane with cld_macmic_num_steps >= 2 and "
            f"neither ifs_cloudsc nor icon_koe; got model_type={model_type!r}, "
            f"cld_macmic_num_steps={cld_macmic_num_steps!r}, "
            f"microphysics={config.microphysics.scheme!r}, "
            f"cloud_scheme={config.radiation.cloud_scheme!r}")
    if reads_coupler_air(config.turbulence) and (
            model_type != "mpas" or int(cld_macmic_num_steps) < 2
            or config.microphysics.scheme == "ifs_cloudsc"
            or config.radiation.cloud_scheme == "icon_koe"
            or (five is not None and five.enabled)):
        raise ValueError(
            "surface_coupler_air hands the surface the air after radiation in the CAM "
            "sequential physics order: it needs the MPAS column lane with "
            "cld_macmic_num_steps >= 2 and none of ifs_cloudsc, icon_koe, FIVE; got "
            f"model_type={model_type!r}, cld_macmic_num_steps={cld_macmic_num_steps!r}, "
            f"microphysics={config.microphysics.scheme!r}, "
            f"cloud_scheme={config.radiation.cloud_scheme!r}, five={five is not None and five.enabled}")
    if config.cariolle.enabled and model_type != "mpas":
        raise ValueError("ifs_ozone_chem runs only on the MPAS column lane; "
                         f"got model_type={model_type!r}")
    if hetfrz_aerosol is not None and model_type != "mpas":
        raise ValueError(f"hetfrz_aerosol is wired on the mpas lane only (got model_type={model_type!r}).")
    if five is not None and five.enabled:
        if config.dry_adjustment.enabled:
            raise ValueError("FIVE is not built with cam_dry_adjustment (its "
                             "convection replay is evaluated on the pre-physics "
                             "state, before the adjustment)")
        if cam6_radiation_aerosol is not None:
            raise ValueError("FIVE is not built with CAM's prescribed radiation aerosol")
        if getattr(config.radiation.cloud_config, "cam6_carried_cover", False):
            raise ValueError("FIVE does not map the carried ice cover "
                             "(CloudConfig.cam6_carried_cover) to its fine levels")
        # Refused before the host build (votes: GLM/Claude refuse, codex allow).
        if config.convection.zhang_mcfarlane.positivity_after_zm:
            raise ValueError("FIVE is not built with positivity_after_zm (the fine "
                             "grid replays the host ZM tendency)")
        # Direct access: a config without the field must fail, not pass as "fixed".
        if config.microphysics.morrison.cirrus_nucleation != "fixed":
            raise ValueError("FIVE is not built with cirrus_nucleation="
                             f"{config.microphysics.morrison.cirrus_nucleation!r} "
                             "(the cirrus aerosol is on the host levels)")
    validate_physics_gradient(config.gradient)
    if model_type not in ("hydrostatic", "mpas"):
        require_default_gradient(config.gradient, f"model_type={model_type!r}")
    if five is not None and five.enabled:
        # FIVE wraps the combined physics from outside, around the gradient
        # stops: its fine-grid carry and condensate would bypass them.
        require_default_gradient(config.gradient, "FIVE (the fine-grid wrapper sits "
                                 "outside the gradient stops)")
    if cam6_radiation_aerosol is not None and model_type != "mpas":
        raise ValueError("CAM prescribed aerosol for radiation is wired on the MPAS / column lane only")
    if model_type == "hydrostatic":
        fn = _make_hydrostatic_combined(
            config, dt, column_mesh=column_mesh, need_rad=need_rad,
            rad_update_steps=rad_update_steps, f_land=f_land,
            cld_macmic_num_steps=cld_macmic_num_steps,
            surface_bulk_coeffs=surface_bulk_coeffs,
            mynn_initflag=mynn_initflag, icon_mtnmask=icon_mtnmask)
    elif model_type == "nonhydrostatic":
        fn = _make_nonhydrostatic_combined(config, dt)
    elif model_type == "spectral_pe":
        fn = _make_spectral_pe_combined(
            config, dt,
            sfc_albedo_override=sfc_albedo_override,
            sfc_emissivity_override=sfc_emissivity_override,
            surface_bulk_coeffs=surface_bulk_coeffs,
            cld_macmic_num_steps=cld_macmic_num_steps, f_land=f_land,
            budget_ledger=budget_ledger,
            budget_ledger_level_weight=budget_ledger_level_weight,
        )
    elif model_type == "mpas":
        # MPAS (Voronoi mesh) uses the unified hydrostatic combined path.
        fn = _make_hydrostatic_combined(
            config, dt, model_type="mpas", column_mesh=column_mesh,
            need_rad=need_rad, rad_update_steps=rad_update_steps,
            f_land=f_land, land_beta=land_beta,
            physics_cadence=physics_cadence,
            physics_cadence_steps=physics_cadence_steps,
            cld_macmic_num_steps=cld_macmic_num_steps,
            budget_ledger=budget_ledger,
            budget_ledger_level_weight=budget_ledger_level_weight,
            surface_bulk_coeffs=surface_bulk_coeffs,
            cam6_activation=cam6_activation,
            mynn_initflag=mynn_initflag,
            tofd_halo_exchange=tofd_halo_exchange,
            cam6_radiation_aerosol=cam6_radiation_aerosol,
            cirrus_aerosol=cirrus_aerosol,
            hetfrz_aerosol=hetfrz_aerosol,
            momentum_rows=momentum_rows, icon_mtnmask=icon_mtnmask)
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            f"Choose from 'hydrostatic', 'nonhydrostatic', 'spectral_pe', 'mpas'."
        )
    # mynn25 cold-start build marker (True/False; None for other schemes):
    # loop drivers check it to peel the one initflag step (vote N4).
    fn._mynn_initflag = mynn_initflag
    fn._runs_icon_koe = config.radiation.cloud_scheme == "icon_koe"
    fn._requires_phys_state = (physics_config_requires_phys_state(config)
                               or physics_cadence != "off")
    if momentum_rows and (model_type != "mpas"
                          or (five is not None and five.enabled)):
        raise ValueError(
            "momentum_rows is built for MPAS-type column physics without "
            f"FIVE; got model_type={model_type!r}, five enabled="
            f"{bool(five is not None and five.enabled)}")
    if five is not None and five.enabled:
        fn = _wrap_five(fn, config, five, model_type, dt, column_mesh, need_rad,
                        f_land, land_beta, budget_ledger, physics_cadence,
                        cld_macmic_num_steps, surface_bulk_coeffs,
                        cam6_activation, mynn_initflag, five_host_coord,
                        icon_mtnmask)
    return fn


def _wrap_five(host_fn, config, five, model_type, dt, column_mesh, need_rad,
               f_land, land_beta, budget_ledger, physics_cadence,
               cld_macmic_num_steps, surface_bulk_coeffs, cam6_activation,
               mynn_initflag, host_coord, icon_mtnmask):
    """Build the FIVE fine physics beside ``host_fn`` (docs/85 13.24)."""
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics
    from legoesm.atmosphere.physics import five as five_mod
    five_mod.validate_five_config(five)
    if model_type != "mpas" or int(cld_macmic_num_steps) < 2:
        raise ValueError("FIVE runs on the MPAS lane with cld_macmic_num_steps >= 2")
    if budget_ledger or physics_cadence != "off":
        raise ValueError("FIVE is not built with the budget ledger or the physics cadence cache")
    if config.turbulence.scheme != "clubb":
        raise ValueError("FIVE needs CLUBB turbulence (the fine moments are CLUBB's)")
    if getattr(config.turbulence, "host_omega", False):
        raise ValueError("FIVE does not pass the host omega to the fine CLUBB yet")
    if config.microphysics.scheme == "ifs_cloudsc":
        raise ValueError("FIVE is not built with ifs_cloudsc (no convection replay hand-off)")
    if config.height_form != "pressure_thickness":
        raise ValueError("FIVE is not audited for height_form="
                         f"{config.height_form!r} (its own convection call and "
                         "replay keep the pressure-thickness heights)")
    if host_coord is None:
        raise ValueError("FIVE needs the host vertical coordinate (five_host_coord), "
                         "a hybrid sigma-pressure coordinate")
    G = five_mod.build_five_grid(host_coord, five)
    replay = (five_mod.make_conv_replay(G, config, dt, five)
              if config.convection.scheme != "none" else None)
    fine_fn = _make_hydrostatic_combined(
        config, dt, model_type="mpas", column_mesh=column_mesh,
        need_rad=need_rad, f_land=f_land, land_beta=land_beta,
        cld_macmic_num_steps=cld_macmic_num_steps,
        surface_bulk_coeffs=surface_bulk_coeffs,
        cam6_activation=cam6_activation, mynn_initflag=mynn_initflag,
        convection_override=replay)
    zm_fn = None
    if replay is not None:
        defer = (config.convection.scheme == "zhang_mcfarlane")
        zm_fn = make_convection_physics(config.convection, "mpas", dt,
                                        defer_detrainment=defer,
                                        icon_mtnmask=icon_mtnmask)
    fn = five_mod.make_five_physics(host_fn, fine_fn, zm_fn, G, five, config, dt)
    return _attach_lifecycle_hooks(
        fn, [(f, None, None) for f in (host_fn, fine_fn, zm_fn) if f is not None])


def physics_config_requires_phys_state(config: PhysicsConfig) -> bool:
    """True when *config* selects any scheme with a prognostic carry.

    Single predicate for step wrappers (sharded dynamics, lat-lon MPI)
    that cannot thread ``PhysicsState`` and must refuse loudly rather
    than silently reseed (issue #405/#413).  Mirrors the driver guard:
    energy-carrying turbulence (shared traits), prognostic/stochastic
    convection, prognostic-spectral GWD.
    """
    from legoesm.atmosphere.physics.turbulence.integration import (
        turbulence_scheme_traits,
    )
    from legoesm.atmosphere.physics.convection.integration import (
        convection_scheme_traits,
    )
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
        gwd_carries_spectrum,
        gwd_reads_conv_heating,
    )
    # Profile-prognostic convection counts as stateful (codex round 5):
    # the bridge reads phys_state.conv_prog_profile for ZM/KF/Emanuel/
    # Tiedtke/Bechtold and falls back to zeros when the carry is absent
    # — Tiedtke concretely relaxes the previous profile into M_u_new,
    # so a dropped carry silently erases that memory every step.
    conv = convection_scheme_traits(config.convection.scheme)
    # A '+'-composite containing prognostic_spectral carries the wave-action
    # spectrum too (issue #834), so it also requires a threaded PhysicsState.
    return bool(
        turbulence_scheme_traits(config.turbulence.scheme).carries_energy
        or conv.is_scalar_prognostic
        or conv.is_profile_prognostic
        or conv.is_stochastic
        or gwd_carries_spectrum(config.gravity_wave_drag.scheme)
        # The E3SM/CAM Beres convective source reads the lagged
        # ``conv_heating`` carry; unthreaded it would launch nothing.
        or gwd_reads_conv_heating(config.gravity_wave_drag)
        # Sundqvist's gscond condenses the tendencies since its previous call
        # (zc_* carry); unthreaded it refuses.
        or config.microphysics.scheme == "sundqvist"
    )


def aerosol_ccn_active(config: PhysicsConfig) -> bool:
    """True when the microphysics selects the aerosol-CCN specified-Nc fill.

    The ``nc_from_aerosol`` switch lives on the per-scheme microphysics
    sub-config (currently Morrison) and is only meaningful in specified-Nc
    mode (``predict_Nc=False``).  The combined-physics builder reads it here
    to keep the radiation cloud-optics droplet number consistent with the
    microphysics fill (both diagnose N_c from ``forcing["aerosol_od"]``).
    """
    mc = config.microphysics
    scheme = getattr(mc, "scheme", "none")
    if scheme == "none":
        return False
    sc = getattr(mc, scheme, None)
    return bool(
        getattr(sc, "nc_from_aerosol", False)
        and not getattr(sc, "predict_Nc", False)
    )


def aerosol_activation_config(config: PhysicsConfig):
    """The selected microphysics scheme's ``ActivationConfig`` (or None).

    Threaded into the radiation factory alongside ``nc_from_aerosol`` so the
    radiation cloud-optics droplet number runs the SAME proxy|arg activation
    dispatch as the microphysics N_c fill — one droplet number per step for
    both indirect effects.  None (schemes without the field / default) keeps
    the radiation fill on the default proxy, byte-identical to before.
    """
    if not aerosol_ccn_active(config):
        return None
    mc = config.microphysics
    sc = getattr(mc, getattr(mc, "scheme", "none"), None)
    return getattr(sc, "activation", None)


def _attach_lifecycle_hooks(physics_fn, tagged_fns):
    """Attach reset_state / set_time / set_T_sfc_override propagation hooks.

    Each hook forwards to every sub-physics fn in ``tagged_fns`` that
    advertises the matching attribute (radiation honours all three;
    turbulence reads T_sfc from PhysicsState).  Shared by the hydrostatic,
    non-hydrostatic and spectral combined builders — pure Python attribute
    wiring that runs outside JIT/AD.  Returns ``physics_fn`` for chaining.
    """
    def reset_state():
        for fn, _, _ in tagged_fns:
            reset_fn = getattr(fn, "reset_state", None)
            if callable(reset_fn):
                reset_fn()

    def set_time(day_of_year: float, seconds_of_day: float):
        for fn, _, _ in tagged_fns:
            st = getattr(fn, "set_time", None)
            if callable(st):
                st(day_of_year, seconds_of_day)

    def set_T_sfc_override(value):
        for fn, _, _ in tagged_fns:
            st = getattr(fn, "set_T_sfc_override", None)
            if callable(st):
                st(value)

    physics_fn.reset_state = reset_state
    physics_fn.set_time = set_time
    physics_fn.set_T_sfc_override = set_T_sfc_override
    return physics_fn


# ======================================================================
# Hydrostatic
# ======================================================================

def _copy_physics_fn_attrs(dst, src):
    # every lifecycle hook / marker the driver probes on a physics fn
    dst.__dict__.update(getattr(src, "__dict__", {}))
    dst._requires_phys_state = True
    return dst


def merge_physics_cache(prev, new):
    """The new tendency pytree in the STRUCTURE of the previous cache.

    Every field the new call produced replaces the cached one, re-wrapped in
    the cached Field (metadata and dtype from the seed, so the held-radiation
    variant's differently-named first module cannot change the carry
    structure); a field the new call did not produce (radiation-only
    diagnostics on a held-radiation step) keeps its cached value -- the same
    keep-last-per-slot rule the dycore's surface-diagnostic bundle applies.
    Any other structural difference raises.
    """
    if type(new) is not type(prev):
        raise ValueError(
            f"physics cache: seed is {type(prev).__name__}, step produced "
            f"{type(new).__name__}")
    out = {}
    for f in type(prev)._fields:
        vp, vn = getattr(prev, f), getattr(new, f, None)
        if f == "tracer_tendencies":
            if vp is None:
                if vn is not None:
                    raise ValueError("physics cache: the seed has no tracer "
                                     "tendencies but this step produced some")
                out[f] = None
            elif vn is None:
                out[f] = vp
            else:
                if set(vn) != set(vp):
                    raise ValueError(
                        "physics cache: tracer set changed between the seed "
                        f"{sorted(vp)} and this step {sorted(vn)}")
                out[f] = {k: vp[k].replace(data=_same_shape(f, vp[k].data, vn[k].data))
                          for k in vp}
            continue
        elif vp is None:
            if vn is not None:
                raise ValueError(
                    f"physics cache: the seed has no {f!r} but this step produced "
                    "one; seed the cache from the full variant")
            out[f] = None
        elif vn is None:
            out[f] = vp
        elif isinstance(vp, Field):
            out[f] = vp.replace(data=_same_shape(f, vp.data, vn.data))
        else:
            out[f] = _same_shape(f, jnp.asarray(vp), jnp.asarray(vn))
    return type(prev)(**out)


def _same_shape(name, cached, new):
    if new.shape != cached.shape:
        raise ValueError(
            f"physics cache: {name} shape changed from the seed {cached.shape} "
            f"to {new.shape}")
    return new.astype(cached.dtype)


# leafless marker `physics_cache_seed` puts in ``held_physics`` while tracing
# (a bare object is not a pytree leaf jax.eval_shape can abstract)
_SEEDING = ()


# The tendency fields the dycore integrates into the STATE (``state + dt *
# tend``); everything else on the tendency pytree (precip, surface / TOA
# fluxes, ledger rows) is a diagnostic RATE the driver accumulates per step.
_STATE_TENDENCY_FIELDS = ("du_dt", "dv_dt", "dT_dt", "dp_s_dt", "dphis_dt",
                          "tracer_tendencies")


# The frozen part of the surface precip is SUMMED across modules like
# ``precip`` (microphysics ice+snow+graupel + convective snow, F29).  A module
# that precipitates without publishing its frozen part makes the sum unknown:
# this sentinel (never a number) marks it, so the land refuses instead of
# taking a partial frozen flux for the whole.
_FROZEN_UNKNOWN = "precip_frozen: a precipitating module did not publish it"


def _frozen_add(acc, t):
    """``acc`` plus module tendency ``t``'s ``precip_frozen`` (raw array),
    ``_FROZEN_UNKNOWN`` once any precipitating module lacks it."""
    if getattr(t, "precip", None) is None:
        return acc
    f = getattr(t, "precip_frozen", None)
    if acc is _FROZEN_UNKNOWN or f is None:
        return _FROZEN_UNKNOWN
    return f.data if acc is None else acc + f.data


def _scale_state_tendencies(tend, factor):
    """``tend`` with the state-changing tendencies times ``factor`` (a static
    Python number; ``0`` gives exact zeros, never ``0 * NaN``) and every
    diagnostic field untouched."""
    def _one(f):
        if factor == 0:
            return f.replace(data=jnp.zeros_like(f.data))
        return f.replace(data=f.data * factor)
    upd = {}
    for name in _STATE_TENDENCY_FIELDS:
        v = getattr(tend, name, None)
        if v is None:
            continue
        upd[name] = ({k: _one(f) for k, f in v.items()} if isinstance(v, dict)
                     else _one(v))
    return tend._replace(**upd)


def _with_physics_cache(physics_fn, n_steps=1):
    """The physics ("write") step of the cadence.

    CAM-FV sequence (``physics_update`` applies ``ptend * ztodt`` to the state
    once per physics step, ``uv3s_update`` likewise for the winds, and the
    dynamics substeps run unforced): the state tendencies are returned times
    ``n_steps`` so the dycore's ``state + dt * tend`` on THIS step is the whole
    ``dt * n_steps`` physics increment, and the held steps in between apply
    zero (:func:`held_physics_variant`).  The cache keeps the UNSCALED rates
    (window-mean precip / fluxes / ledger rows for the accumulators).
    ``n_steps == 1`` returns the tendency unchanged.
    """
    def cached_physics_fn(state, grid, sigma_coord, phys_state=None, forcing=None):
        out = physics_fn(state, grid, sigma_coord, phys_state=phys_state, forcing=forcing)
        tend, ps_out = (out if type(out) is tuple else (out, None))
        if ps_out is None:
            ps_out = phys_state
        if ps_out is None:
            raise ValueError(
                "physics cadence 'write' needs a PhysicsState carry to hold the "
                "cache; step was called with phys_state=None")
        prev = phys_state.held_physics
        applied = tend if n_steps == 1 else _scale_state_tendencies(tend, n_steps)
        if prev == _SEEDING:
            return applied, ps_out
        if prev is None:
            raise ValueError(
                "physics cadence 'write' with an unseeded PhysicsState.held_physics: "
                "seed it with physics_cache_seed() so the carry structure is fixed "
                "before the first step")
        ps_out = update_physics_state(ps_out, {"held_physics": merge_physics_cache(prev, tend)})
        return applied, ps_out
    return _copy_physics_fn_attrs(cached_physics_fn, physics_fn)


def _remat_module(fn):
    """``fn`` (a module's ``(state, grid, sigma_coord, **kw)`` call) under
    ``jax.checkpoint``: reverse mode stores the module's inputs and recomputes
    it, so one physics call's gradient holds one module's residuals at a time
    instead of every module's.  Forward-only lowering inlines the same
    operations (no barrier: ``differentiated=False``).  The mesh and vertical
    coordinate are closed over (not JAX arrays), and so is every keyword leaf
    that is not an array (a Python flag, a callable, a string in a forcing
    dict): only array leaves pass through ``jax.checkpoint``, so a module
    that branches in Python on such a leaf still can.  The module markers
    (``_wants_forcing`` ...) are kept.  A module that exchanges MPI halos
    (``_has_mpi_exchange``) is returned as is: JAX refuses a side effect
    under ``jax.checkpoint`` in reverse mode.  Cell-wind projections can
    also exchange through the current grid layout; decide that at call time
    so serial and one-rank calls retain their checkpoints."""
    if getattr(fn, "_has_mpi_exchange", False):
        return fn
    import equinox as eqx

    @functools.wraps(fn)
    def call(state, grid, sigma_coord, **kw):
        if getattr(fn, "_projects_cell_winds", False):
            from legoesm.parallel.voronoi_mpi import get_voronoi_projection_layout
            layout = get_voronoi_projection_layout(grid)
            if layout is not None and layout.n_ranks >= 2:
                return fn(state, grid, sigma_coord, **kw)
        arrays, static = eqx.partition(kw, eqx.is_array)

        def body(s, a):
            return fn(s, grid, sigma_coord, **eqx.combine(a, static))
        return jax.checkpoint(body)(state, arrays)
    return call


def rescale_held_heating(heating, p_s_rad, p_s_now, sigma_coord):
    """Held radiative heating [K/s], (ncol, nlev), rescaled by layer mass:
    ``heating * dp(p_s_rad) / dp(p_s_now)``, CAM's Q*dp hold
    (rrtmg/radiation.F90 radiation_tend, conserve_energy), so
    ``sum(heating * dp)`` of the held step is that of the radiation step.
    A column with ``p_s_rad == 0`` (no radiation step yet) is returned as held.
    """
    seen = (p_s_rad > 0.0)[:, None]
    dp_rad = sigma_coord.layer_thickness_dp(jnp.where(p_s_rad > 0.0, p_s_rad, p_s_now))
    out = heating * dp_rad / sigma_coord.layer_thickness_dp(p_s_now)
    return jnp.where(seen, out, heating).astype(heating.dtype)


def held_physics_variant(physics_fn):
    """The held-physics step: ``PhysicsState.held_physics`` with the STATE
    tendencies zeroed (the whole physics increment was applied on the physics
    step, CAM-FV style) and the diagnostic rates (precip, surface / TOA
    fluxes, ledger rows) re-published unchanged for the per-step accumulators.

    Derived from the built ``"write"`` physics fn (no second construction of
    the module chain); carries every hook/marker of the source fn.  Apply any
    outer wrapper (Held-Suarez) to the derived fn separately.
    """
    if getattr(physics_fn, "_runs_icon_koe", False):
        raise ValueError("cloud_scheme='icon_koe' cannot hold non-radiative physics")

    def held_physics_fn(state, grid, sigma_coord, phys_state=None, forcing=None):
        cache = getattr(phys_state, "held_physics", None) if phys_state is not None else None
        if cache is None:
            raise ValueError(
                "held-physics step with an empty PhysicsState.held_physics: seed it with "
                "physics_cache_seed() and run a physics ('write') step first")
        # per-step INPUT fields are consumed (reset) like on any other call
        return _scale_state_tendencies(cache, 0), update_physics_state(phys_state, {})
    held_physics_fn = _copy_physics_fn_attrs(held_physics_fn, physics_fn)
    # reads no neighbour cell (no state at all): the MPI step skips the halo
    # exchange before it
    held_physics_fn._column_local = True
    return held_physics_fn


def physics_cache_seed(physics_fn, state, grid, sigma_coord, phys_state, forcing=None):
    """Zero-filled ``held_physics`` with the full variant's output structure.

    Traced with ``jax.eval_shape`` (no compute, no compile), so the carry has
    its final structure BEFORE the first jitted step and the full variant is
    compiled once.  Pass the state in the precision the step hands the
    physics (the dycore casts to the compute policy); the merge also casts
    every write to the seed's dtype, so the carry's dtypes are fixed here.
    """
    import jax
    def _f(s, ps, f):
        out = physics_fn(s, grid, sigma_coord, phys_state=ps, forcing=f)
        return out[0] if type(out) is tuple else out
    shapes = jax.eval_shape(
        _f, state, phys_state._replace(held_physics=_SEEDING), forcing)
    return jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)


def _check_warm_rain_incloud(config: PhysicsConfig, n_macmic: int) -> None:
    # MG2 in-cloud warm rain reads the cloud fraction CLUBB wrote in the SAME
    # macmic sub-step (CAM order); at N=1 the modules run in parallel and it
    # would read the previous step's value.
    if (getattr(getattr(config.microphysics, config.microphysics.scheme, None),
                "warm_rain_incloud", False)
            and (config.turbulence.scheme != "clubb" or n_macmic < 2)):
        raise ValueError(
            "MorrisonConfig.warm_rain_incloud=True needs CLUBB turbulence and "
            "cld_macmic_num_steps>=2 (the microphysics reads the cloud "
            "fraction CLUBB diagnosed in the same sub-step); got "
            f"turbulence.scheme={config.turbulence.scheme!r}, "
            f"cld_macmic_num_steps={n_macmic}.")


def _make_hydrostatic_combined(config: PhysicsConfig, dt: float,
                               model_type: str = "hydrostatic",
                               column_mesh=None,
                               need_rad: bool = True,
                               rad_update_steps: int = 1,
                               f_land=None,
                               land_beta: float = 1.0,
                               budget_ledger: bool = False,
                               budget_ledger_level_weight=None,
                               physics_cadence: str = "off",
                               physics_cadence_steps: int = 1,
                               cld_macmic_num_steps: int = 1,
                               surface_bulk_coeffs=None,
                               cam6_activation=None,
                               cam6_radiation_aerosol=None,
                               mynn_initflag=None,
                               convection_override=None,
                               cirrus_aerosol=None,
                               momentum_rows: bool = False,
                               tofd_halo_exchange=None,
                               icon_mtnmask=None,
                               hetfrz_aerosol=None) -> Callable:
    """Combined physics for any hydrostatic model (cubed-sphere, lat-lon, MPAS).

    ``convection_override``: a module used in place of the configured
    convection (FIVE's replay of the host ZM on the fine grid); None (default)
    builds the configured one.

    ``surface_bulk_coeffs`` ``(C_H, C_E, latent)``: the constant-coefficient surface
    exchange (:func:`~legoesm.atmosphere.physics.turbulence.integration.make_surface_bulk_physics`)
    for a lane with NO turbulence scheme; ``None`` adds no surface exchange.

    ``cld_macmic_num_steps`` (CAM6 namelist ``cld_macmic_num_steps``, 3 for
    CLUBB+MG2 at dtime=1800): 1 (default) normally evaluates modules in
    parallel on the pre-physics state. Microphysics reads the post-MYNN
    state when MYNN is active. MPAS CLOUDSC also reads the Bechtold
    increment and CUMASTRN hand-off. N > 1 ports the CAM
    ``tphysbc`` macro/micro loop: deep convection is applied to an
    intermediate state first (CAM ``physics_update`` after
    ``convect_deep_tend``), then turbulence (macrophysics) and microphysics
    run N times sequentially at ``dt/N`` on that state, each sub-step's
    increment applied before the next (``cld_macmic_ztodt``); their
    tendencies, precipitation and ledger rows are averaged over the window
    (CAM's ``1/N`` scaling).  On the MPAS/column lane with ZM and CLUBB, ZM's
    detrained condensate is booked by the CLUBB bridge in every sub-step on
    its post-CLUBB state (clubb_intr.F90:2345-2376: liquid/ice ramp, fusion
    heating, number source).  After the loop radiation runs on the
    post-macmic state with this step's cloud carries and its increment (or,
    on held-radiation steps, the cached heating) is applied, then gravity-wave
    drag runs on that state: CAM's tphysbc/tphysac order.  On the other lanes
    the detrained condensate is booked as liquid with the convective
    increment before sub-step 1.

    ``physics_cadence``: ``"off"`` (default, byte-identical to before);
    ``"write"`` additionally stores the full tendency pytree of every call in
    ``PhysicsState.held_physics`` (seed it with :func:`physics_cache_seed`)
    and returns the state tendencies times ``physics_cadence_steps`` so the
    dycore applies the whole physics increment on this step;
    :func:`held_physics_variant` derives the step that applies zero state
    tendency and re-publishes the cached diagnostic rates in between.

    Uses the unified ``HydrostaticTendencies`` with optional ``dv_dt``.
    When *model_type* is ``"mpas"``, the radiation factory is called
    with ``"mpas"`` so that lat/lon extraction uses mesh.latCell/lonCell.

    Issue #273 follow-up: when ``column_mesh`` is supplied, the
    per-column radiation kernel runs sharded across the mesh.
    """
    # Static Python gate (a closure constant, never a traced value): False
    # keeps every ledger branch out of the graph entirely, so the default path
    # is byte-identical.  This is the documented feature-gating exception --
    # jnp.where would trace BOTH branches.
    _budget_ledger = bool(budget_ledger)
    # Same static gating for the per-level momentum rows, which reuse the
    # ledger's module -> row map.
    _mom_rows = bool(momentum_rows)
    # Optional (nlev,) per-layer weight restricting every ledger row to a
    # vertical band.  The column ledger cannot see a vertical-REDISTRIBUTION
    # bias: convection's column water row is exactly zero by construction, so a
    # scheme that moves water from the boundary layer into the mid-troposphere
    # is invisible in it.  None = full column, byte-identical.
    _ledger_level_weight = budget_ledger_level_weight
    tagged_fns = []
    # Aerosol-CCN specified-Nc coupling: the microphysics factory self-
    # detects the switch from its own sub-config, but the radiation factory
    # has no microphysics config, so the flag is threaded explicitly so its
    # cloud-optics droplet number (Twomey r_eff) matches the microphysics
    # fill.  False (default) keeps both paths byte-identical.
    _nc_from_aerosol = aerosol_ccn_active(config)
    _activation_cfg = aerosol_activation_config(config)
    # CLUBB sub-grid cloud fraction -> radiation routing (marine-Sc albedo lever).
    # A moist higher-order closure diagnoses a less-overcast cloud fraction than
    # the RH grid-scale scheme; route it to the cloud optics when the user opts in
    # AND a cf-producing closure is active.  ONLY diagnostic CLUBB
    # (turbulence.scheme='clubb', CLUBBConfig.prognostic=False) writes the
    # ``PhysicsState.cloud_fraction`` carry today (clubb_lite dropped its PDF
    # moments; prognostic CLUBB carries packed moments, not a diagnosed cf).
    # Requiring the producer keeps the radiation override off the zero-init carry
    # (which would spuriously clear clouds).  Misconfiguration is LOUD, never a
    # silent no-op (dispatch-hardening).
    # BOTH CLUBB paths now publish a PDF cloud fraction.  The prognostic one
    # used to be refused here on the grounds that it emitted "packed moments, no
    # diagnosed cloud fraction" -- true of the OUTPUT, never of the closure: the
    # moment advance computes the post-advance PDF cloud fraction and simply did
    # not hand it out.  It does now, so the prognostic path is the BETTER source,
    # not an unsupported one: its variance is carried state rather than a
    # mixing-length estimate re-derived each step.
    _turb_produces_cf = config.turbulence.scheme == "clubb"
    _n_macmic = int(cld_macmic_num_steps)
    if _n_macmic > 1 and (config.turbulence.scheme == "none"
                          and config.microphysics.scheme == "none"):
        raise ValueError(
            f"cld_macmic_num_steps={_n_macmic} sub-cycles turbulence and "
            "microphysics, but both are 'none'; set it to 1")
    # Sub-cycled modules are BUILT with the sub-step length: implicit
    # diffusion, CLUBB's moment advance and Morrison's process/sedimentation
    # integration all take their own ``dt``.
    _dt_sub = dt / _n_macmic
    if config.radiation.use_clubb_cloud_fraction and not _turb_produces_cf:
        raise ValueError(
            "RadiationConfig.use_clubb_cloud_fraction=True requires a "
            "cloud-fraction-producing turbulence closure "
            "(turbulence.scheme='clubb', diagnostic or prognostic); got "
            f"turbulence.scheme={config.turbulence.scheme!r}."
        )
    _use_clubb_cf = config.radiation.use_clubb_cloud_fraction
    _coupler_air = reads_coupler_air(config.turbulence)
    _snow_in_rad = (bool(getattr(config.radiation.cloud_config, "cam6_snow_in_rad", False))
                    and config.microphysics.scheme == "morrison" and config.microphysics.morrison.warm_rain_incloud)
    _check_warm_rain_incloud(config, _n_macmic)
    # The run's resolved CLUBBConfig (None unless CLUBB runs): the cam6_clubb
    # ice-stratus fraction is cut at CLUBB's top (clubb_intr.F90:2535) in
    # radiation and MG2 alike.
    _clubb_cfg = resolved_clubb_config(config.turbulence)
    _icon_koe = config.radiation.cloud_scheme == "icon_koe"
    _ecrad_rad = config.radiation.scheme == "ecrad_ifs"
    # Derivative treatment (gradient.py): never changes a forward value; the
    # default (exact derivative) leaves every module and kernel unwrapped.
    _grad = config.gradient
    _rad_entry = None
    if config.radiation.scheme != "none":
        tagged_fns.append((
            apply_freeze("radiation", make_radiation_physics(
                config.radiation, model_type, column_mesh=column_mesh,
                nc_from_aerosol=_nc_from_aerosol,
                activation_config=_activation_cfg,
                use_clubb_cloud_fraction=_use_clubb_cf,
                clubb_config=_clubb_cfg,
                micro_leaf_config=getattr(config.microphysics,
                                          config.microphysics.scheme, None),
                cloud_fraction_tracer=(
                    "cloud_fraction_ifs"
                    if config.microphysics.scheme == "ifs_cloudsc" else None),
                condensate_slots=condensate_mass_slots(config.microphysics.scheme),
                cam6_radiation_aerosol=cam6_radiation_aerosol,
                # ecRad: the held-radiation variant runs RADHEATN on the
                # carry instead of re-adding a held heating (votes L4a/S4a)
                ecrad_ifs_full_call=need_rad,
                gradient=gradient_slice(_grad, "radiation"),
            ), _grad),
            _ecrad_rad,
            "ecrad_carry" if _ecrad_rad else None,
        ))
        _rad_entry = tagged_fns[-1]
    # CAM6 books ZM's detrained condensate in the CLUBB host on the post-CLUBB
    # state of every macmic sub-step (clubb_intr.F90:2345-2376): liquid/ice
    # ramp, fusion heating and number source.  Ported on the MPAS/column lane,
    # whose CLUBB bridge applies it; ZM then publishes dlf instead of booking
    # it into q_c.  N=1 is the parallel split (every module sees the same
    # pre-physics state, so there is no post-CLUBB state to book on): ZM
    # keeps the all-liquid booking there.
    _defer_dlf = (model_type == "mpas" and _n_macmic >= 2
                  and config.convection.scheme == "zhang_mcfarlane"
                  and config.turbulence.scheme == "clubb")
    require_gradient_targets(
        _grad,
        modules={m: getattr(config, m).scheme != "none" for m in (
            "radiation", "convection", "turbulence", "microphysics", "gravity_wave_drag")},
        kernels={"morrison": config.microphysics.scheme == "morrison",
                 "clubb": _clubb_cfg is not None and bool(_clubb_cfg.prognostic)},
        sites={"cloud_properties": (config.radiation.scheme == "rrtmgp"
                                    and config.radiation.cloud_scheme != "none"),
               "zm_detrain_phase": _defer_dlf},
        complete=True)
    # IFS CLOUDSC (votes VC2-VC30): CUMASTRN's raw detrainment and mass
    # fluxes are THIS step's hand-off to CLOUDSC, so the convection runs
    # first and CLOUDSC once, at the full step, on the post-convection state
    # (the IFS order, VC23/VC30). MYNN's increment is also applied before
    # CLOUDSC. Turbulence, radiation and GWD read the pre-physics state.
    # Only the MPAS column lane carries the advected
    # cloud fraction.
    _cloudsc = config.microphysics.scheme == "ifs_cloudsc"
    _mynn_micro = (config.turbulence.scheme == "mynn25"
                   and config.microphysics.scheme != "none")
    if _cloudsc:
        if model_type != "mpas":
            raise ValueError(
                "microphysics='ifs_cloudsc' is wired on the MPAS column lane "
                f"only; got model_type={model_type!r}.")
        if not (config.convection.scheme == "bechtold"
                and config.convection.bechtold.use_ifs_ascent
                and config.convection.bechtold.ifs_variant == "openifs"):
            raise ValueError(
                "microphysics='ifs_cloudsc' needs convection='bechtold' with "
                "use_ifs_ascent=True and ifs_variant='openifs' "
                "(CLOUDSC reads CUMASTRN's raw fields).")
        if _n_macmic != 1:
            raise ValueError(
                "microphysics='ifs_cloudsc' runs CLOUDSC once per physics "
                "step (the IFS order, no macro/micro sub-cycle): needs "
                f"cld_macmic_num_steps=1, got {_n_macmic}.")
    # Water positivity right after ZM's update (ZhangMcFarlaneConfig.
    # positivity_after_zm), where CAM6 runs qneg3.
    # (refused by make_physics wherever it would be inert)
    _zm_positivity = bool(config.convection.zhang_mcfarlane.positivity_after_zm)
    # CAM6 hands CLUBB state%omega, the dycore's omega, unchanged by the
    # physics before it (ZM moves the winds, omega is not updated), so the
    # macmic sub-cycle gets omega from the PRE-physics state, once.
    _host_omega_once = (model_type == "mpas" and _n_macmic >= 2
                        and config.turbulence.scheme == "clubb"
                        and bool(getattr(config.turbulence, "host_omega", False)))
    _conv_entry = None
    if config.convection.scheme != "none":
        tagged_fns.append((apply_freeze("convection", make_convection_physics(
            config.convection, model_type, dt,
            defer_detrainment=_defer_dlf, defer_to_cloudsc=_cloudsc,
            icon_koe=_icon_koe, koe_config=config.icon_koe, icon_mtnmask=icon_mtnmask,
            detrained_snow_species=(
                "q_s" if "q_s" in condensate_mass_species(
                    config.microphysics.scheme) else "q_i"),
            height_form=config.height_form,
            cloud_config=config.radiation.cloud_config)
            if convection_override is None else convection_override, _grad),
            True, "conv_prog_profile"))
        _conv_entry = tagged_fns[-1]
    _turb_entry = None
    _micro_entry = None
    if config.turbulence.scheme != "none":
        # MYNN-2.5 writes its prognostic ``qke = 2·TKE`` into a
        # dedicated PhysicsState field so a restart-time scheme switch
        # cannot silently feed the wrong moment as energy (Phase C
        # codex iter-1 medium finding).
        # qke (MYNN-2.5) / clubb_moments (prognostic CLUBB) / tke — must match the
        # slot the per-model physics_fn reads (turbulence_carry_field, the
        # config-aware refinement of turbulence_scheme_traits.energy_field).
        _turb_sn, _, _turb_sc = get_turbulence_fn(config.turbulence)
        _turb_field = turbulence_carry_field(_turb_sn, _turb_sc)
        cloud_config = config.radiation.cloud_config
        if (_turb_sn == "icon_vdiff" and cloud_config is None
                and config.radiation.cloud_scheme != "none"):
            from legoesm.atmosphere.physics.clouds.config import CloudConfig
            cloud_config = CloudConfig(scheme=config.radiation.cloud_scheme)
        tagged_fns.append((
            apply_freeze("turbulence", make_turbulence_physics(
                config.turbulence, model_type, _dt_sub,
                f_land=f_land, land_beta=land_beta,
                zm_config=(config.convection.zhang_mcfarlane
                           if _defer_dlf else None),
                mynn_initflag=mynn_initflag,
                gradient=gradient_slice(_grad, "turbulence"),
                cloud_config=cloud_config,
                height_form=config.height_form), _grad),
            True,
            _turb_field,
        ))
        _turb_entry = tagged_fns[-1]
    _sfc_bulk = surface_bulk_coeffs is not None
    if _sfc_bulk:
        if config.turbulence.scheme != "none":
            raise ValueError(
                "surface_bulk_coeffs adds the bulk surface exchange for a lane "
                "with no turbulence scheme; turbulence="
                f"{config.turbulence.scheme!r} already owns the surface flux, "
                "so both would apply it.")
        from legoesm.atmosphere.physics.turbulence.integration import (
            make_surface_bulk_physics)
        _C_H, _C_E, _latent, _gain, _bulk_dt = _surface_bulk_args(
            surface_bulk_coeffs, dt)
        tagged_fns.append((make_surface_bulk_physics(
            _C_H, _C_E, _latent, _bulk_dt, _gain), False, None))
    if config.microphysics.scheme != "none":
        # The run's BUILT cloud config (MPAS lane: _standalone_cloud_config),
        # never a default one: the aist rh ramps are run parameters.
        _micro_fn = make_microphysics_physics(
            config.microphysics, model_type, _dt_sub,
            cloud_config=config.radiation.cloud_config,
            clubb_config=_clubb_cfg,
            relvar_from_clubb=(
                _clubb_liquid_partition_on(config.turbulence)
                and config.microphysics.scheme == "morrison"
                and resolve_warm_rain_scheme(
                    config.microphysics.morrison) == "kk2000_cam6"),
            cam6_activation=cam6_activation,
            cirrus_aerosol=cirrus_aerosol,
            hetfrz_aerosol=hetfrz_aerosol,
            gradient=gradient_slice(_grad, "microphysics"),
            height_form=config.height_form)
        _micro_fn = apply_freeze("microphysics", _micro_fn, _grad)
        # CAM6 droplet activation writes the CLDO carry (cloud_fraction_old),
        # Sundqvist its gscond previous-step carry (zc_*), both as a dict.
        _micro_carry = getattr(_micro_fn, "_writes_phys_state", False)
        tagged_fns.append((_micro_fn, _micro_carry,
                           "cloud_fraction_old" if _micro_carry else None))
        _micro_entry = tagged_fns[-1]
    if config.gravity_wave_drag.scheme != "none":
        tagged_fns.append((apply_freeze("gravity_wave_drag", make_gwd_physics(
            config.gravity_wave_drag, model_type, dt,
            height_form=config.height_form), _grad), True, "gwd_spectrum"))
    if config.methox.enabled:
        if model_type != "mpas":
            raise ValueError("ifs_methox runs only on the MPAS column lane; "
                             f"got model_type={model_type!r}")
        tagged_fns.append((make_methox_physics(config.methox), False, None))
    if config.cam6_h2o_ch4ox:
        tagged_fns.append((make_cam6_h2o_ch4ox_physics(), False, None))
    if config.cariolle.enabled:
        if model_type != "mpas":
            raise ValueError("ifs_ozone_chem runs only on the MPAS column lane; "
                             f"got model_type={model_type!r}")
        tagged_fns.append((make_cariolle_physics(
            config.cariolle, dt, orbit=config.radiation.orbit,
            obliquity=config.radiation.gray.obliquity), False, None))
    if config.tofd_beljaars:
        tagged_fns.append((make_tofd_physics(
            dt, config.tofd, tofd_halo_exchange,
            height_form=config.height_form), False, None))
    if config.dry_adjustment.enabled:
        tagged_fns.append((make_dry_adjustment_physics(
            config.dry_adjustment, dt), False, None))
    # Macmic group of each module, PARALLEL to ``tagged_fns`` (same append
    # order): "pre" = applied to the intermediate state before the loop
    # (deep convection), "sub" = sub-cycled (turbulence, microphysics),
    # "once" = evaluated once AFTER the loop, in this order, each on the state
    # the previous one left (radiation, surface bulk, GWD: CAM tphysbc/tphysac).
    _macmic_group = []
    if config.radiation.scheme != "none":
        _macmic_group.append("once")
    if config.convection.scheme != "none":
        _macmic_group.append("pre")
    if config.turbulence.scheme != "none":
        # In the IFS lane, MYNN and convection both read the pre-physics
        # state and their combined increment is applied before CLOUDSC.
        _macmic_group.append(("pre" if _mynn_micro else "once") if _cloudsc else "sub")
    if _sfc_bulk:
        _macmic_group.append("once")
    if config.microphysics.scheme != "none":
        _macmic_group.append("sub")
    if config.gravity_wave_drag.scheme != "none":
        _macmic_group.append("once")
    if config.methox.enabled:
        _macmic_group.append("once")
    if config.cam6_h2o_ch4ox:
        _macmic_group.append("once")
    if config.cariolle.enabled:
        _macmic_group.append("once")
    if config.tofd_beljaars:
        _macmic_group.append("tofd")
    if config.dry_adjustment.enabled:
        # CAM tphysbc: dadadj first, every later module on the adjusted state
        _macmic_group.append("first")
    if _mynn_micro and tagged_fns.index(_micro_entry) != tagged_fns.index(_turb_entry) + 1:
        raise AssertionError("microphysics must directly follow MYNN to read its update")
    if len(_macmic_group) != len(tagged_fns):
        raise AssertionError(
            f"macmic group map has {len(_macmic_group)} entries for "
            f"{len(tagged_fns)} physics modules — the two append sequences "
            "have drifted; every module needs exactly one group.")

    # Radiation sub-cycle plumbing.  Radiation is always ``tagged_fns[0]``
    # when configured (appended first above), so in the accumulator below
    # ``first.dT_dt`` IS the radiative heating contribution — that is what
    # the full-physics variant caches into ``PhysicsState.rad_heating`` and
    # the held-radiation variant (``need_rad=False``) re-uses.
    # ``_non_rad_fns`` is the module list with radiation removed.
    _has_rad = config.radiation.scheme != "none"
    _held_rad_rescale = bool(config.radiation.rrtmgp.held_heating_mass_rescale)
    _non_rad_fns = tagged_fns[1:] if _has_rad else tagged_fns
    _non_rad_groups = _macmic_group[1:] if _has_rad else _macmic_group
    if _icon_koe:
        koe_prefix = ((_rad_entry, _turb_entry) if _conv_entry is None
                      else (_rad_entry, _conv_entry, _turb_entry))
        if (any(entry is None for entry in koe_prefix)
                or tuple(tagged_fns[:len(koe_prefix)]) != koe_prefix):
            raise AssertionError(
                "ICON KOE requires radiation, optional convection and turbulence "
                "at the head of the combined physics sequence")
        koe_source_count = len(koe_prefix) - 1

    # --- Per-process budget-ledger row map (#1311 MPAS attribution) --------
    # A list PARALLEL to ``tagged_fns`` giving each module's ledger row.  Kept
    # parallel rather than widening the (fn, accepts_ps, field_name) tuple:
    # that tuple is unpacked in three lifecycle-hook loops and in two OTHER
    # model-type factories, none of which need the row.
    # GWD maps to ``other_physics``, matching the FV pipeline, where GWD is
    # part of the other_physics residual.
    _ledger_row_of = []
    if _budget_ledger or _mom_rows:
        from legoesm.core.process_ledger import (
            ROW_CONVECTION, ROW_MICROPHYSICS, ROW_OTHER, ROW_RADIATION,
            ROW_TURBULENCE,
        )
        if config.radiation.scheme != "none":
            _ledger_row_of.append(ROW_RADIATION)
        if config.convection.scheme != "none":
            _ledger_row_of.append(ROW_CONVECTION)
        if config.turbulence.scheme != "none":
            _ledger_row_of.append(ROW_TURBULENCE)
        if _sfc_bulk:
            # The FV pipeline books its bulk kick in the other_physics residual.
            _ledger_row_of.append(ROW_OTHER)
        if config.microphysics.scheme != "none":
            _ledger_row_of.append(ROW_MICROPHYSICS)
        if config.gravity_wave_drag.scheme != "none":
            _ledger_row_of.append(ROW_OTHER)
        if config.methox.enabled:
            _ledger_row_of.append(ROW_OTHER)
        if config.cam6_h2o_ch4ox:
            _ledger_row_of.append(ROW_OTHER)
        if config.cariolle.enabled:
            _ledger_row_of.append(ROW_OTHER)
        if config.tofd_beljaars:
            _ledger_row_of.append(ROW_OTHER)
        if config.dry_adjustment.enabled:
            _ledger_row_of.append(ROW_OTHER)
        # Drift guard: the row list is built by REPEATING the append order
        # above, so a module added to tagged_fns without a matching row here
        # would silently mis-attribute every later module's tendencies.
        if len(_ledger_row_of) != len(tagged_fns):
            raise AssertionError(
                f"budget-ledger row map has {len(_ledger_row_of)} entries for "
                f"{len(tagged_fns)} physics modules — the two append sequences "
                f"have drifted; every module needs exactly one ledger row."
            )
    _non_rad_rows = _ledger_row_of[1:] if _has_rad else _ledger_row_of

    # Water MASS species only — the canonical shared tuple (number
    # concentrations deliberately excluded; see its docstring).
    # P3's rime slots (q_s mass inside q_i, q_g volume) are not water mass.
    _LEDGER_WATER = ("q_v",) + condensate_mass_species(
        config.microphysics.scheme) + ("q_h",)

    def _module_ledger_row(t, p_s, dsigma, dp=None):
        """One module's per-column ``[water, energy]`` from its OWN tendency.

        Simpler than the FV capture, which must reach into intermediate
        variables because its rain bypasses the column store.  Here every
        module returns its complete tendency, so the module's column-store
        contribution IS the mass integral of its water-species and dT
        tendencies — no per-scheme special-casing, and the module rows sum to
        the combined total by construction (pinned by a test).
        """
        from legoesm.core.process_ledger import ledger_entry_column
        dq = None
        tt = t.tracer_tendencies
        if tt is not None:
            for _k in _LEDGER_WATER:
                if _k in tt:
                    dq = tt[_k].data if dq is None else dq + tt[_k].data
        return ledger_entry_column(dq, t.dT_dt.data, p_s, dsigma, dp=dp,
                                   level_weight=_ledger_level_weight)

    def _zero_tendencies(state, has_v):
        dims_T = state.T.dims
        dims_ps = state.p_s.dims
        dv_dt_zero = None
        if has_v:
            dv_dt_zero = Field(
                data=jnp.zeros_like(state.v.data), name="dv_dt_phys",
                dims=state.v.dims, units="m/s^2",
            )
        return HydrostaticTendencies(
            du_dt=Field(data=jnp.zeros_like(state.u.data), name="du_dt_phys",
                        dims=state.u.dims, units="m/s^2"),
            dT_dt=Field(data=jnp.zeros_like(state.T.data), name="dT_dt_phys",
                        dims=dims_T, units="K/s"),
            dp_s_dt=Field(data=jnp.zeros_like(state.p_s.data), name="dp_s_dt_phys",
                          dims=dims_ps, units="Pa/s"),
            dphis_dt=Field(data=jnp.zeros_like(state.p_s.data), name="dphis_dt_phys",
                           dims=dims_ps, units="m^2/s^3"),
            dv_dt=dv_dt_zero,
        )

    def _accumulate(fns, state, grid, sigma_coord, phys_state, forcing,
                    ledger_rows=None):
        """Sum the tendencies of every module in ``fns`` (non-empty list).

        Returns ``(du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
        combined_tracer_tends, phys_updates, first)``.  ``first`` is the
        first module's tendency object — used both for ``Field`` templates
        and (when ``fns`` leads with radiation) to read the radiative
        heating contribution ``first.dT_dt``.
        """
        phys_updates = {}
        fn0, accepts_ps, field_name = fns[0]
        if config.module_checkpoint:
            fn0 = _remat_module(fn0)
        if accepts_ps:
            if getattr(fn0, "_wants_forcing", False):
                first, field_val = fn0(state, grid, sigma_coord,
                                       phys_state=phys_state, forcing=forcing)
            else:
                first, field_val = fn0(state, grid, sigma_coord, phys_state=phys_state)
            if field_val is not None and field_name is not None:
                # Multi-field updates (e.g., Bechtold's conv_prog_profile
                # and conv_stoch_state) are returned as a dict, which
                # we merge into ``phys_updates``.
                if isinstance(field_val, dict):
                    phys_updates.update(field_val)
                else:
                    phys_updates[field_name] = field_val
        else:
            _kw0 = {}
            if getattr(fn0, "_wants_forcing", False):
                _kw0["forcing"] = forcing
            if getattr(fn0, "_wants_phys_state_ro", False):
                # Read-only phys_state consumer (radiation reading the CLUBB
                # sub-grid cloud-fraction carry): forward phys_state but keep the
                # single-return contract — accepts_ps=False, so no carry is
                # written back.  Byte-identical when unset (empty kwargs).
                _kw0["phys_state"] = phys_state
            first = fn0(state, grid, sigma_coord, **_kw0)
        du_dt = first.du_dt.data
        dv_dt = first.dv_dt.data if first.dv_dt is not None else None
        dT_dt = first.dT_dt.data
        dp_s_dt = first.dp_s_dt.data
        dphis_dt = first.dphis_dt.data
        # Surface precip [kg/m^2/s]: summed across whichever modules produce it
        # (microphysics does; radiation/turbulence/GWD do not -> None). Kept as a
        # diagnostic (not a tendency) so the lean MPAS loop can export it.
        precip_accum = (first.precip.data
                        if getattr(first, "precip", None) is not None else None)
        frozen_accum = _frozen_add(None, first)
        # Per-module surface/TOA diagnostic fields for the lean-loop CMOR
        # feed: each comes from exactly ONE module (TOA trio + clear-sky TOA
        # pair from radiation, shflx/lhflx from turbulence), so
        # first-non-None across modules is the correct combine (no summing).
        # The ``*_clr`` pair is None unless RadiationConfig.clear_sky_diag is
        # on (#843 lean-lane port) — a None extra is never attached.
        _DIAG_FIELDS = ("sw_up_toa", "lw_up_toa", "sw_down_toa",
                        "shflx_sfc", "lhflx_sfc",
                        "sw_up_toa_clr", "lw_up_toa_clr",
                        "sed_substeps_required", "evap_sfc",
                        "shflx_ow", "lhflx_ow", "evap_ow", "taux_ow",
                        "tauy_ow", "shflx_ice", "lhflx_ice",
                        "taux_sfc", "tauy_sfc", "precip_conv_sfc",
                        "rad_absorbed_above_top", "sed_flux_half",
                        *TOFD_DIAGNOSTICS,
                        "shflx_land", "lhflx_land", "evap_land",
                        "taux_land", "tauy_land", *SW_DOWN_SFC_BANDS,
                        "evap_frozen_sfc",
                        *MPAS_SFC_DIAG_CONVECTIVE_KEYS)
        sfc_diag_extras = {k: getattr(first, k, None) for k in _DIAG_FIELDS}

        _mom = None
        if _mom_rows and ledger_rows is not None:
            from legoesm.core.process_ledger import N_LEDGER

            def _uv(t):
                if t.dv_dt is None:
                    raise ValueError(
                        "momentum_rows needs cell winds (u, v); this state "
                        "carries edge-normal winds (native MPAS)")
                return jnp.stack([t.du_dt.data, t.dv_dt.data],
                                 axis=-2)                  # (ncol, 2, nlev)
            _u0 = _uv(first)
            _mom = jnp.zeros(_u0.shape[:-2] + (N_LEDGER,) + _u0.shape[-2:],
                             dtype=_u0.dtype)
            _mom = _mom.at[..., ledger_rows[0], :, :].add(_u0)

        # Per-process ledger: capture each module's row from its OWN complete
        # tendency, before the sum below fuses them.  ``ledger_rows`` is the
        # parallel row-index list; None (default) keeps this out of the graph.
        _led = None
        if _budget_ledger and ledger_rows is not None:
            from legoesm.core.process_ledger import zero_ledger_column
            _bl_dsigma = sigma_coord.dsigma
            _bl_ps = state.p_s.data
            # The column's true layer masses: on a hybrid grid p_s*dsigma is
            # off over terrain (0.25 percent of the physics rows at MPAS level
            # 1 with CAM L32), and the ledger must match the column store.
            # p_s in the conservation accumulator's precision first, as the
            # p_s*dsigma path did: a float32 dp would put rounding of order
            # 1e-7 of the column store into a one-step budget difference.
            from legoesm.core.conservation import conservation_accumulator
            _bl_dp = sigma_coord.layer_thickness_dp(
                _bl_ps.astype(conservation_accumulator()))
            # Budget accumulator in the WIDEST available float (f64 under
            # x64, f32 otherwise — canonicalize_dtype respects the setting):
            # per-module rows arrive in MIXED precision (f32 radiation, f64
            # Louis), and seeding from any single row scatters the wider rows
            # into a narrower ledger — a silent downcast, and a JAX
            # FutureWarning slated to become an error.  Every add casts
            # explicitly.
            from jax.dtypes import canonicalize_dtype
            _led_dtype = canonicalize_dtype(jnp.float64)
            _led = zero_ledger_column(_bl_ps.shape[0], dtype=_led_dtype)
            _led = _led.at[:, ledger_rows[0], :].add(
                _module_ledger_row(first, _bl_ps, _bl_dsigma, _bl_dp)
                .astype(_led_dtype))

        # Accumulate tracer tendencies from all physics modules
        combined_tracer_tends = {}
        if first.tracer_tendencies is not None:
            for k, v in first.tracer_tendencies.items():
                combined_tracer_tends[k] = v.data

        t = first
        for _i_mod, entry in enumerate(fns[1:], start=1):
            fn, accepts_ps, field_name = entry
            module_state, module_carry = state, phys_state
            if (_mynn_micro and entry is _micro_entry
                    and fns[_i_mod - 1] is _turb_entry):
                # Only MYNN feeds microphysics here. Keep the original
                # accumulation order and the original inputs of other modules.
                module_state = _advance_state(
                    state, t.du_dt.data, t.dv_dt.data if t.dv_dt is not None else None,
                    t.dT_dt.data, t.dp_s_dt.data,
                    {k: v.data for k, v in t.tracer_tendencies.items()}, dt,
                    refresh_tofd=False)
                module_carry = _carry_within_call(phys_state, field_val)
            if config.module_checkpoint:
                fn = _remat_module(fn)
            if accepts_ps:
                if getattr(fn, "_wants_forcing", False):
                    t, field_val = fn(module_state, grid, sigma_coord,
                                      phys_state=module_carry, forcing=forcing)
                else:
                    t, field_val = fn(module_state, grid, sigma_coord, phys_state=module_carry)
                if field_val is not None and field_name is not None:
                    # Match the first-iteration branch: dict updates
                    # (e.g., Bechtold's conv_prog_profile +
                    # conv_stoch_state + prng_key) must MERGE into
                    # phys_updates, not be assigned as a single
                    # blob under field_name.
                    if isinstance(field_val, dict):
                        phys_updates.update(field_val)
                    else:
                        phys_updates[field_name] = field_val
            else:
                _kw = {}
                if getattr(fn, "_wants_forcing", False):
                    _kw["forcing"] = forcing
                if getattr(fn, "_wants_phys_state_ro", False):
                    _kw["phys_state"] = module_carry
                t = fn(module_state, grid, sigma_coord, **_kw)
            if _led is not None:
                # ``.add`` not ``.set``: two modules can legitimately map to
                # the same row (e.g. GWD and any future module on
                # other_physics), and a set would silently discard the first.
                _led = _led.at[:, ledger_rows[_i_mod], :].add(
                    _module_ledger_row(t, _bl_ps, _bl_dsigma, _bl_dp)
                    .astype(_led.dtype))
            if _mom is not None:
                _mom = _mom.at[..., ledger_rows[_i_mod], :, :].add(_uv(t))
            du_dt = du_dt + t.du_dt.data
            if dv_dt is not None and t.dv_dt is not None:
                dv_dt = dv_dt + t.dv_dt.data
            dT_dt = dT_dt + t.dT_dt.data
            dp_s_dt = dp_s_dt + t.dp_s_dt.data
            dphis_dt = dphis_dt + t.dphis_dt.data

            if t.tracer_tendencies is not None:
                for k, v in t.tracer_tendencies.items():
                    if k in combined_tracer_tends:
                        combined_tracer_tends[k] = combined_tracer_tends[k] + v.data
                    else:
                        combined_tracer_tends[k] = v.data

            if getattr(t, "precip", None) is not None:
                precip_accum = (t.precip.data if precip_accum is None
                                else precip_accum + t.precip.data)
            frozen_accum = _frozen_add(frozen_accum, t)

            for _k in _DIAG_FIELDS:
                if sfc_diag_extras[_k] is None:
                    sfc_diag_extras[_k] = getattr(t, _k, None)

        if _mom is not None:
            # summed like the flux extras across macmic sub-steps
            # (_add_scaled weights it), attached by name on the tendency
            sfc_diag_extras["momentum_rows"] = Field(
                data=_mom, name="momentum_rows",
                dims=("nCells", "process", "component", "nlev"),
                units="m/s^2")
        sfc_diag_extras["precip_frozen"] = (
            frozen_accum if frozen_accum is None or frozen_accum is _FROZEN_UNKNOWN
            else Field(data=frozen_accum, name="precip_frozen",
                       dims=first.dp_s_dt.dims, units="kg/m^2/s"))
        return (du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
                combined_tracer_tends, phys_updates, first, precip_accum,
                sfc_diag_extras, _led)

    def _build_combined(first, du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
                        combined_tracer_tends):
        # Build tracer_tendencies dict with Field wrappers
        tracer_tends_out = None
        if combined_tracer_tends:
            tracer_tends_out = {
                k: Field(data=v, name=f"d{k}_dt_phys",
                         dims=first.dT_dt.dims,
                         units="1/(kg s)" if k in _NUMBER_OPTION_TRACERS else "kg/kg/s")
                for k, v in combined_tracer_tends.items()
            }
        combined_dv_dt = None
        if first.dv_dt is not None:
            combined_dv_dt = first.dv_dt.replace(data=dv_dt)
        return HydrostaticTendencies(
            du_dt=first.du_dt.replace(data=du_dt),
            dT_dt=first.dT_dt.replace(data=dT_dt),
            dp_s_dt=first.dp_s_dt.replace(data=dp_s_dt),
            dphis_dt=first.dphis_dt.replace(data=dphis_dt),
            dv_dt=combined_dv_dt,
            tracer_tendencies=tracer_tends_out,
        )

    def _attach_sfc_precip(combined, first, precip_accum):
        """Carry surface precip [kg/m^2/s] on the combined tendency (dropped by
        _build_combined) so the lean MPAS loop can export it. No-op / byte-
        identical when microphysics produced no precip (precip_accum is None)."""
        if precip_accum is None:
            return combined
        return combined._replace(precip=Field(
            data=precip_accum, name="precip",
            dims=first.dp_s_dt.dims, units="kg/m^2/s"))

    def _zero_mom_rows(t):
        """``t`` with all-zero momentum rows when they are on: every variant
        of the physics step must publish the same tendency structure (the
        cadence cache and the column model's running sum need it)."""
        if not _mom_rows:
            return t
        if t.dv_dt is None:
            raise ValueError(
                "momentum_rows needs cell winds (u, v); this state carries "
                "edge-normal winds (native MPAS)")
        from legoesm.core.process_ledger import N_LEDGER
        du = t.du_dt.data
        z = jnp.zeros(du.shape[:-1] + (N_LEDGER, 2, du.shape[-1]), du.dtype)
        return t._replace(momentum_rows=Field(
            data=z, name="momentum_rows",
            dims=("nCells", "process", "component", "nlev"), units="m/s^2"))

    def _attach_sfc_diag_extras(combined, extras):
        """Carry the per-module surface/TOA diagnostic Fields (TOA trio from
        radiation, shflx/lhflx from turbulence) on the combined tendency —
        _build_combined constructs a fresh tendency that drops them. No-op /
        byte-identical when every extra is None (radiation+turbulence off)."""
        _set = {k: v for k, v in extras.items()
                if v is not None and v is not _FROZEN_UNKNOWN}
        return combined._replace(**_set) if _set else combined

    # Diagnostic extras that are COUNTS (int): combined across macmic
    # sub-steps as the maximum, never weighted-averaged like the fluxes.
    _COUNT_DIAG_FIELDS = frozenset({"sed_substeps_required"})
    assert _COUNT_DIAG_FIELDS <= {"sw_up_toa", "lw_up_toa", "sw_down_toa",
                                  "shflx_sfc", "lhflx_sfc", "sw_up_toa_clr",
                                  "lw_up_toa_clr", "sed_substeps_required",
                                  "evap_sfc", "shflx_ow", "lhflx_ow",
                                  "evap_ow", "taux_ow", "tauy_ow",
                                  "shflx_ice", "lhflx_ice", "taux_sfc",
                                  "tauy_sfc", "precip_conv_sfc",
                                  "rad_absorbed_above_top"}

    def _lowest_air(state, mesh):
        """``PhysicsState.surface_air`` of ``state``: u, v, T, q_v, p_s."""
        u = state.u.data[:, -1]
        u, v = (reconstruct_cell_velocity(u, mesh) if state.v is None
                else (u, state.v.data[:, -1]))
        return jnp.stack([u, v, state.T.data[:, -1], state.tracers["q_v"].data[:, -1],
                          state.p_s.data], axis=-1)

    def _advance_state(state, du_dt, dv_dt, dT_dt, dp_s_dt, tracer_tends, dt_x,
                       *, refresh_tofd=True):
        """``state + dt_x * tendency`` (CAM ``physics_update``); ``phis`` fixed."""
        kw = dict(
            u=state.u.replace(data=state.u.data + dt_x * du_dt),
            T=state.T.replace(data=state.T.data + dt_x * dT_dt),
            p_s=state.p_s.replace(data=state.p_s.data + dt_x * dp_s_dt),
        )
        if state.v is not None and dv_dt is not None:
            kw["v"] = state.v.replace(data=state.v.data + dt_x * dv_dt)
        if state.tracers is not None and tracer_tends:
            kw["tracers"] = {
                k: (f.replace(data=f.data + dt_x * tracer_tends[k])
                    if k in tracer_tends else f)
                for k, f in state.tracers.items()
            }
        advanced = state._replace(**kw)
        return (refresh_tofd_state(advanced, tofd_halo_exchange)
                if refresh_tofd and config.tofd_beljaars else advanced)

    def _add_scaled(acc, r, w):
        """``acc + w * r`` over the ``_accumulate`` result tuple (None-aware).

        ``first`` keeps the first non-None; ``phys_updates`` merge (later
        wins, so a sub-cycled carry leaves the loop at its final value).
        """
        if acc is None:
            acc = (None, None, None, None, None, {}, {}, None, None,
                   {k: None for k in r[9]}, None)
        (du, dv, dT, dps, dphis, tr, upd, first, pr, ex, led) = acc
        (du_r, dv_r, dT_r, dps_r, dphis_r, tr_r, upd_r, first_r, pr_r,
         ex_r, led_r) = r

        def _ws(a, b):
            if b is None:
                return a
            return w * b if a is None else a + w * b

        tr = dict(tr)
        for k, v in tr_r.items():
            tr[k] = _ws(tr.get(k), v)
        upd = dict(upd)
        upd.update(upd_r)
        ex = dict(ex)
        for k, v in ex_r.items():
            if v is None:
                continue
            if v is _FROZEN_UNKNOWN or ex.get(k) is _FROZEN_UNKNOWN:
                ex[k] = _FROZEN_UNKNOWN      # sticky: the window sum is unknown
                continue
            if k in _COUNT_DIAG_FIELDS:
                # a COUNT: the window's worst sub-step, not an average
                ex[k] = (v if ex.get(k) is None
                         else ex[k].replace(data=jnp.maximum(ex[k].data, v.data)))
                continue
            ex[k] = (v.replace(data=w * v.data) if ex.get(k) is None
                     else ex[k].replace(data=ex[k].data + w * v.data))
        return (_ws(du, du_r), _ws(dv, dv_r), _ws(dT, dT_r), _ws(dps, dps_r),
                _ws(dphis, dphis_r), tr, upd,
                first if first is not None else first_r,
                _ws(pr, pr_r), ex, _ws(led, led_r))

    def _carry_within_call(ps, upd):
        """Intermediate carry update INSIDE one physics call: the per-call
        inputs (dynamics tendencies, prescribed surface fluxes) stay visible
        to every later sub-module; the call's final update clears them."""
        if ps is None:
            return None
        keep = {k: getattr(ps, k) for k in PHYSSTATE_PER_CALL_INPUTS}
        return update_physics_state(ps, {**keep, **upd}, within_call=True)

    def _accumulate_step(fns, groups, state, grid, sigma_coord, phys_state,
                         forcing, ledger_rows=None, held_rad=None):
        """``_accumulate`` at N=1 or the CAM macmic loop (also used for
        the IFS CLOUDSC order at N=1: Bechtold and optional MYNN, then CLOUDSC).

        ``held_rad``: the cached radiative heating [K/s] on a held-radiation
        step (radiation not in ``fns``); CAM's radiation_tend applies it to
        the post-macmic state, so the "once" modules after it see it."""
        if _icon_koe:
            from legoesm.atmosphere.physics.clouds.icon_cloud_cover import (
                KoeCloudProfiles, run_icon_koe,
            )

            nlev = state.T.data.shape[-1]
            carry = require_icon_qc_sgs(
                getattr(phys_state, "qc_sgs", None), state.p_s.data.size, nlev)
            rad_count = int(need_rad)
            source_end = rad_count + koe_source_count
            source_rows = None if ledger_rows is None else ledger_rows[rad_count:source_end]
            sources = _accumulate(fns[rad_count:source_end], state, grid, sigma_coord,
                                  phys_state, forcing, ledger_rows=source_rows)
            cloud_state = _advance_state(state, sources[0], sources[1], sources[2],
                                         sources[3], sources[5], dt)
            updates = sources[6]
            plume = updates.pop("icon_koe_convection", None)
            if plume is None and config.convection.scheme in ("bechtold", "tiedtke"):
                raise ValueError(
                    f"ICON KOE requires a plume from {config.convection.scheme!r} convection")
            clouds = run_icon_koe(
                cloud_state, sigma_coord, updates.pop("icon_sdss"),
                carry[:, 0, :], dt, convection=plume, config=config.icon_koe)
            updates["qc_sgs"] = clouds.pack_carry(carry.dtype)
            heating = clouds.ttend_clcov.reshape(state.T.data.shape)
            sources[9]["ttend_clcov"] = Field(
                data=heating,
                name="ttend_clcov", dims=state.T.dims, units="K/s")
            ledger = sources[10]
            if ledger is not None:
                from legoesm.core.conservation import conservation_accumulator
                from legoesm.core.process_ledger import ledger_entry_column

                pressure = state.p_s.data.astype(conservation_accumulator())
                entry = ledger_entry_column(
                    None, heating, pressure, sigma_coord.dsigma,
                    dp=sigma_coord.layer_thickness_dp(pressure),
                    level_weight=_ledger_level_weight)
                ledger = ledger.at[:, ROW_OTHER, :].add(entry.astype(ledger.dtype))
            sources = sources[:2] + (sources[2] + heating,) + sources[3:10] + (ledger,)
            total = sources
            if need_rad:
                optics = (KoeCloudProfiles.from_carry(carry)
                          if rad_update_steps > 1 else clouds.optics)
                rad_forcing = {**(forcing or {}), "icon_koe_clouds": optics}
                rad_rows = None if ledger_rows is None else ledger_rows[:1]
                rad = _accumulate(fns[:1], state, grid, sigma_coord,
                                  phys_state, rad_forcing, ledger_rows=rad_rows)
                total = _add_scaled(rad, sources, 1.0)
            if fns[source_end:]:
                tail_rows = None if ledger_rows is None else ledger_rows[source_end:]
                tail = _accumulate(fns[source_end:], state, grid, sigma_coord,
                                   phys_state, forcing, ledger_rows=tail_rows)
                total = _add_scaled(total, tail, 1.0)
            return total
        if _n_macmic == 1 and not _cloudsc and not config.tofd_beljaars:
            return _accumulate(fns, state, grid, sigma_coord, phys_state,
                               forcing, ledger_rows=ledger_rows)
        rows = ledger_rows if ledger_rows is not None else [None] * len(fns)
        sel = {g: [(f, r) for f, gg, r in zip(fns, groups, rows) if gg == g]
               for g in ("once", "pre", "sub", "tofd", "first")}

        def _run(fns_rows, st, ps, frc=forcing):
            return _accumulate([f for f, _ in fns_rows], st, grid, sigma_coord,
                               ps, frc,
                               ledger_rows=([r for _, r in fns_rows]
                                            if ledger_rows is not None else None))
        # CAM order (physpkg.F90 tphysbc/tphysac): deep convection, the
        # macmic loop, THEN radiation on the post-macmic state with this
        # step's cloud carries (tphysbc 2272-2279), its increment applied,
        # then gw_tend on that state (tphysac 1496-1500).  Every module is
        # applied before the next one runs.  Summation order is unchanged: the
        # group holding ``fns[0]`` is summed first, so ``first`` (radiation
        # when configured) is the template and the radiative heating exactly
        # as at N=1; on a sub-led list it is sub-step 1's dt/N tendency and
        # must not be read quantitatively.
        parts = []
        state_m = state
        ps_m = phys_state
        dlf = None
        cloudsc_conv = None
        if sel["first"]:
            r_f = _run(sel["first"], state, phys_state)
            parts.append((r_f, 1.0))
            state_m = _advance_state(state_m, r_f[0], r_f[1], r_f[2],
                                     r_f[3], r_f[5], dt)
            ps_m = _carry_within_call(ps_m, r_f[6])
        if _n_macmic == 1 and config.tofd_beljaars and not _cloudsc:
            # Keep the legacy N=1 pre/sub parallel calculation intact. Apply
            # that completed macmic increment before the new split operator.
            batch = [(f, r) for f, gg, r in zip(fns, groups, rows)
                     if gg in ("pre", "sub")]
            if batch:
                r_b = _run(batch, state_m, ps_m)
                parts.append((r_b, 1.0))
                state_m = _advance_state(state_m, r_b[0], r_b[1], r_b[2],
                                         r_b[3], r_b[5], dt)
                ps_m = _carry_within_call(ps_m, r_b[6])
            sel = {**sel, "pre": [], "sub": []}
        if sel["pre"]:
            r_pre = _run(sel["pre"], state_m, ps_m)
            if _cloudsc:
                # CUMASTRN -> CLOUDSC hand-off, not carried state.
                _upd = dict(r_pre[6])
                cloudsc_conv = _upd.pop("ifs_cloudsc_conv")
                r_pre = r_pre[:6] + (_upd,) + r_pre[7:]
            if _defer_dlf:
                # ZM's dlf is a hand-off to the CLUBB host, not carried state.
                _upd = dict(r_pre[6])
                dlf = _upd.pop("conv_dlf", None)   # None: no q_i, booked as liquid
                if dlf is not None:
                    dlf = dlf.reshape(state.T.data.shape)
                r_pre = r_pre[:6] + (_upd,) + r_pre[7:]
            state_m = _advance_state(state_m, r_pre[0], r_pre[1], r_pre[2],
                                     r_pre[3], r_pre[5], dt)
            if _zm_positivity:
                # CAM6 runs qneg3 here (physics_update after convect_deep_tend,
                # physpkg.F90:1925); legoESM uses its column-conserving borrow.
                # The correction joins ZM's tendency, so the window total and
                # the ledger see it.
                from legoesm.core.conservation import after_convection_positivity
                _tr_in = {k: f.data for k, f in state_m.tracers.items()}
                _dp = sigma_coord.layer_thickness_dp(state_m.p_s.data)
                _tr_out, _T_out, _ = after_convection_positivity(
                    _tr_in, state_m.T.data, _dp,
                    condensate=_LEDGER_WATER[1:])
                # The borrow belongs to convection: frozen with it, the
                # correction is a constant for the derivative (forward unchanged).
                _T_out = apply_freeze_update("convection", _T_out, state_m.T.data, _grad)
                _tr_out = {k: (apply_freeze_update("convection", v, _tr_in[k], _grad)
                               if k in _tr_in else v) for k, v in _tr_out.items()}
                _tr_t = dict(r_pre[5])
                for _k, _v in _tr_out.items():
                    if _k in _tr_t:
                        _tr_t[_k] = _tr_t[_k] + (_v - _tr_in[_k]) / dt
                    elif _k in _tr_in:
                        _tr_t[_k] = (_v - _tr_in[_k]) / dt
                _dT_fix = (_T_out - state_m.T.data) / dt
                _led = r_pre[10]
                if _led is not None:
                    # book the correction (incl. any created water) in the
                    # convection's ledger row, so the rows still sum to the
                    # applied total
                    from legoesm.core.process_ledger import ledger_entry_column
                    _dq_fix = sum((_tr_out[k] - _tr_in[k]) / dt
                                  for k in _LEDGER_WATER if k in _tr_out)
                    from legoesm.core.conservation import conservation_accumulator
                    _led = _led.at[:, sel["pre"][0][1], :].add(ledger_entry_column(
                        _dq_fix, _dT_fix, state.p_s.data, sigma_coord.dsigma,
                        dp=sigma_coord.layer_thickness_dp(
                            state.p_s.data.astype(conservation_accumulator())),
                        level_weight=_ledger_level_weight).astype(_led.dtype))
                r_pre = (r_pre[:2] + (r_pre[2] + _dT_fix,)
                         + r_pre[3:5] + (_tr_t,) + r_pre[6:10] + (_led,) + r_pre[11:])
                state_m = state_m._replace(
                    T=state_m.T.replace(data=_T_out),
                    tracers={k: f.replace(data=_tr_out[k])
                             for k, f in state_m.tracers.items()})
            parts.append((r_pre, 1.0))
            # CAM order: clubb_tend_cam reads THIS step's convect_deep_tend
            # output (cmfmc, dlf), so the convective carries are visible to
            # the sub-cycle (the N=1 split hands them over one step late).
            ps_m = _carry_within_call(ps_m, r_pre[6])
        _turb_extra = {}
        if dlf is not None:
            # clubb_tend_cam books dlf on its post-CLUBB state1.
            _turb_extra["conv_dlf"] = dlf
        if (_host_omega_once and state.v is None
                and HOST_OMEGA_FORCING_KEY not in (forcing or {})):
            # edge winds (state.v is None) = the MPAS GCM: diagnose the
            # pre-physics omega once and hold it through the sub-cycle; a
            # column model (cell winds) must pass its own in the forcing
            _turb_extra[HOST_OMEGA_FORCING_KEY] = mpas_host_omega(
                state, grid, sigma_coord)
        # Each sub-cycled module is applied (state AND carry) before the next
        # one runs: CAM physics_update after clubb_tend_cam, then
        # microp_driver_tend on the updated state (physpkg.F90:2097-2101).
        _snow_in = None
        for _i in range(_n_macmic):
            for _fr in sel["sub"]:
                if _snow_in_rad and _fr[0] is _micro_entry:
                    _snow_in = mg2_snow_after_instant_changes(
                        state_m.T.data, state_m.tracers["q_s"].data, state_m.tracers["q_r"].data,
                        config.microphysics.morrison)
                if _turb_extra and _fr[0] is _turb_entry:
                    r_sub = _run([_fr], state_m, ps_m,
                                 {**(forcing or {}), **_turb_extra})
                elif cloudsc_conv is not None and _fr[0] is _micro_entry:
                    # CLOUDSC reads the detrainment RATES every sub-step
                    # (as the CLUBB host books dlf above).
                    r_sub = _run([_fr], state_m, ps_m,
                                 {**(forcing or {}),
                                  "ifs_cloudsc_conv": cloudsc_conv})
                else:
                    r_sub = _run([_fr], state_m, ps_m)
                state_m = _advance_state(state_m, r_sub[0], r_sub[1], r_sub[2],
                                         r_sub[3], r_sub[5], _dt_sub)
                ps_m = _carry_within_call(ps_m, r_sub[6])
                parts.append((r_sub, 1.0 / _n_macmic))
        once = []
        # KNOWN DIFFERENCE: this isolated TOFD step precedes radiation.
        # CAM a03b84b7c4 puts radiation in tphysbc (physpkg.F90:2272),
        # then Beljaars in tphysac's vertical diffusion (:1434).  With the
        # coupler's air (below) the order is CAM's.
        for _fr in (() if _coupler_air else sel["tofd"]):
            r_t = _run([_fr], state_m, ps_m)
            state_m = _advance_state(state_m, r_t[0], r_t[1], r_t[2],
                                     r_t[3], r_t[5], dt)
            parts.append((r_t, 1.0))
        if _cloudsc:
            # IFS lane: radiation, turbulence and GWD stay on the start-of-step
            # state (the IFS order, not CAM's tphysbc/tphysac).
            if sel["once"]:
                once.append((_run(sel["once"], state, phys_state), 1.0))
            sel = {**sel, "once": []}
        if held_rad is not None and (sel["once"] or _coupler_air):
            state_m = state_m._replace(T=state_m.T.replace(
                data=state_m.T.data + dt * held_rad.reshape(state_m.T.data.shape)))
        _after, _air = sel["once"], None
        if _coupler_air:
            # CAM: radiation ends tphysbc, cam_export hands that air to the
            # surface, tphysac's drags follow, Beljaars first.
            _n_rad = 1 + max((i for i, (f, _) in enumerate(_after)
                              if f is _rad_entry), default=-1)
            _after = _after[:_n_rad] + [None] + sel["tofd"] + _after[_n_rad:]
        for _fr in _after:
            if _fr is None:
                _air = _lowest_air(state_m, grid).astype(phys_state.surface_air.dtype)
                continue
            r_o = _run([_fr], state_m, ps_m, forcing if _snow_in is None or _fr[0] is not _rad_entry
                       else {**(forcing or {}), SNOW_INTO_MG2_KEY: _snow_in})
            state_m = _advance_state(state_m, r_o[0], r_o[1], r_o[2],
                                     r_o[3], r_o[5], dt)
            ps_m = _carry_within_call(ps_m, r_o[6])
            once.append((r_o, 1.0))
        acc = None
        for r, w in ((once + parts) if groups[0] == "once" else (parts + once)):
            acc = _add_scaled(acc, r, w)
        if _air is not None:
            acc[6]["surface_air"] = _air
        return acc

    def physics_fn(state, grid, sigma_coord, phys_state=None, forcing=None):
        if config.height_form == "cam_fv":
            require_positive_top_pressure(sigma_coord)
        has_v = state.v is not None

        # ---- Held-radiation sub-cycle variant (need_rad=False) ----
        # Skip the RRTMGP/gray solve; add the cached heating from the most
        # recent radiation step (``phys_state.rad_heating``).  The driver
        # alternates this variant with the full one by ``step %
        # rad_update_steps``; step 0 of every sub-cycle is a full step, so
        # the cache is always populated before a held step reads it.
        if (not need_rad) and _has_rad and not _ecrad_rad:
            cached_rad = (phys_state.rad_heating
                          if phys_state is not None else None)
            phys_in = phys_state
            if (cached_rad is not None and _held_rad_rescale
                    and phys_state.rad_heating_p_s is not None):
                cached_rad = rescale_held_heating(
                    cached_rad, phys_state.rad_heating_p_s,
                    state.p_s.data.reshape(-1), sigma_coord)
                # modules that read rad_heating (ifs_vdf) see what is applied;
                # the returned carry keeps the radiation step's values
                phys_in = phys_state._replace(rad_heating=cached_rad)
            if not _non_rad_fns:
                # Radiation was the only active module: held heating only.
                zt = _zero_mom_rows(_zero_tendencies(state, has_v))
                dT = zt.dT_dt.data
                if cached_rad is not None:
                    # cached_rad is column-shaped (ncol, nlev); restore the
                    # native layout to add to the native tendency data.
                    dT = dT + cached_rad.reshape(dT.shape)
                return zt._replace(dT_dt=zt.dT_dt.replace(data=dT)), phys_state
            (du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
             combined_tracer_tends, phys_updates, first,
             precip_accum, sfc_diag_extras, _led) = _accumulate_step(
                _non_rad_fns, _non_rad_groups, state, grid, sigma_coord,
                phys_in, forcing,
                ledger_rows=(_non_rad_rows if (_budget_ledger or _mom_rows)
                             else None),
                held_rad=cached_rad)
            if cached_rad is not None:
                # cached_rad is column-shaped (ncol, nlev); restore native layout.
                dT_dt = dT_dt + cached_rad.reshape(dT_dt.shape)
                if _led is not None:
                    # The held sub-step adds the CACHED radiative heating here,
                    # after _accumulate (radiation is not in _non_rad_fns), so
                    # without this the radiation row would read zero on every
                    # held step and the ledger would not sum to the applied
                    # total.  Pinned by a held-step closure test.
                    from legoesm.core.conservation import conservation_accumulator
                    from legoesm.core.process_ledger import (
                        ROW_RADIATION, ledger_entry_column,
                    )
                    _led = _led.at[:, ROW_RADIATION, :].add(
                        ledger_entry_column(
                            None, cached_rad.reshape(dT_dt.shape),
                            state.p_s.data, sigma_coord.dsigma,
                            dp=sigma_coord.layer_thickness_dp(
                                state.p_s.data.astype(conservation_accumulator())),
                            level_weight=_ledger_level_weight)
                        .astype(_led.dtype))
            combined = _build_combined(
                first, du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
                combined_tracer_tends)
            # Held-radiation sub-step: no fresh sw/lw solve, but precip (from
            # microphysics, which runs every step) is still exported — same
            # for the turbulence shflx/lhflx extras (radiation's TOA extras
            # are None here; the consumer keeps the last radiation-step
            # value slot-wise, exactly like sw/lw net).
            combined = _attach_sfc_precip(combined, first, precip_accum)
            combined = _attach_sfc_diag_extras(combined, sfc_diag_extras)
            if _led is not None:
                combined = combined._replace(ledger_rows=_led)
            # rad_heating is carried UNCHANGED (not in phys_updates).
            phys_state_out = update_physics_state(phys_state, phys_updates)
            return combined, phys_state_out

        # ---- Full-physics variant (radiation solved this step) ----
        if not tagged_fns:
            return _zero_mom_rows(_zero_tendencies(state, has_v)), None
        (du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
         combined_tracer_tends, phys_updates, first,
         precip_accum, sfc_diag_extras, _led) = _accumulate_step(
            tagged_fns, _macmic_group, state, grid, sigma_coord, phys_state,
            forcing, ledger_rows=(_ledger_row_of if (_budget_ledger or _mom_rows)
                                  else None))
        # Cache the radiative heating contribution for the held sub-cycle
        # steps.  Radiation is tagged_fns[0], so ``first.dT_dt`` is exactly
        # its contribution before any other module is summed.
        if _has_rad and phys_state is not None:
            # PhysicsState carries are COLUMN-shaped (ncol, nlev) — that is how
            # init_physics_state seeds rad_heating (and every other carry).  The
            # radiation tendency Field data is in the model's NATIVE layout: 2D
            # (ncol, nlev) for MPAS but 4D (face, x, y, nlev) for hydrostatic/SCM.
            # Storing the native array would flip the lax.scan carry shape
            # 2D->4D after step 0 (the SCM/hydrostatic radiation-substep bug);
            # flatten the horizontal axes to the canonical column shape so the
            # carry type is stable for ALL models (no-op for MPAS).  The held
            # consumers below reshape it back to native before adding.
            _rad = first.dT_dt.data
            phys_updates["rad_heating"] = _rad.reshape(-1, _rad.shape[-1])
            if _held_rad_rescale and phys_state.rad_heating_p_s is not None:
                phys_updates["rad_heating_p_s"] = state.p_s.data.reshape(-1).astype(
                    phys_state.rad_heating_p_s.dtype)
        combined = _build_combined(
            first, du_dt, dv_dt, dT_dt, dp_s_dt, dphis_dt,
            combined_tracer_tends)
        if _has_rad:
            # Carry the surface net radiative fluxes (radiation is tagged_fns[0],
            # so ``first`` holds them) on the combined tendency, so the lean MPAS
            # coupled loop can export sw/lw net to the coupler (_build_combined
            # constructs a fresh tendency that drops these diagnostic fields).
            combined = combined._replace(
                sw_net_sfc=first.sw_net_sfc, lw_net_sfc=first.lw_net_sfc,
                sw_down_sfc=first.sw_down_sfc, lw_down_sfc=first.lw_down_sfc)
        # Same for surface precip (from microphysics; _build_combined drops it)
        # and the TOA/turbulent-flux diagnostic extras.
        combined = _attach_sfc_precip(combined, first, precip_accum)
        combined = _attach_sfc_diag_extras(combined, sfc_diag_extras)
        if _led is not None:
            combined = combined._replace(ledger_rows=_led)
        phys_state_out = update_physics_state(phys_state, phys_updates)
        return combined, phys_state_out

    physics_fn = _attach_lifecycle_hooks(physics_fn, tagged_fns)
    # inside the cadence cache, so the cached tendencies carry the stops too
    physics_fn = wrap_physics_fn(physics_fn, _grad)
    if physics_cadence == "write":
        physics_fn = _with_physics_cache(physics_fn, physics_cadence_steps)
    # Host-side batching must compare the policy the closure actually uses,
    # including after a rebuild with a stale exported PhysicsConfig.
    physics_fn.physics_gradient_config = _grad
    return physics_fn


# ======================================================================
# Non-hydrostatic
# ======================================================================

def _make_nonhydrostatic_combined(config: PhysicsConfig, dt: float) -> Callable:
    tagged_fns = []
    if config.radiation.scheme != "none":
        # CLUBB-cf routing is only wired for hydrostatic today; passing the flag
        # (rather than dropping it) makes make_radiation_physics raise loudly if a
        # user set use_clubb_cloud_fraction on the nonhydrostatic path — never a
        # silent no-op.
        tagged_fns.append((make_radiation_physics(
            config.radiation, "nonhydrostatic",
            condensate_slots=condensate_mass_slots(config.microphysics.scheme),
            use_clubb_cloud_fraction=config.radiation.use_clubb_cloud_fraction,
        ), False, None))
    if config.convection.scheme != "none":
        tagged_fns.append((make_convection_physics(config.convection, "nonhydrostatic", dt), True, "conv_prog_profile"))
    if config.turbulence.scheme != "none":
        # Phase C codex iter-2 high: route MYNN-2.5 to ``qke``
        # (PhysicsState) so a non-SCM nonhydrostatic run also persists
        # qke across steps.
        # qke (MYNN-2.5) / clubb_moments (prognostic CLUBB) / tke — must match the
        # slot the per-model physics_fn reads (turbulence_carry_field).
        _turb_sn, _, _turb_sc = get_turbulence_fn(config.turbulence)
        _turb_field = turbulence_carry_field(_turb_sn, _turb_sc)
        tagged_fns.append((
            make_turbulence_physics(config.turbulence, "nonhydrostatic", dt),
            True,
            _turb_field,
        ))
    if config.microphysics.scheme != "none":
        tagged_fns.append((make_microphysics_physics(config.microphysics, "nonhydrostatic", dt), False, None))
    if config.gravity_wave_drag.scheme != "none":
        tagged_fns.append((make_gwd_physics(config.gravity_wave_drag, "nonhydrostatic", dt), True, "gwd_spectrum"))

    def physics_fn(state, grid, height_coord, terrain_metric, phys_state=None):
        if not tagged_fns:
            shape_3d = state.theta_prime.data.shape
            shape_w = state.w.data.shape
            shape_2d = state.phis.data.shape
            dims_3d = ("face", "x", "y", "level")
            dims_w = ("face", "x", "y", "level_half")
            dims_2d = ("face", "x", "y")
            dims_tr = ("face", "x", "y", "level", "tracer")
            _sd = state.theta_prime.data.dtype
            zero_tend = NonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd), name="du_dt_phys", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd), name="dv_dt_phys", dims=dims_3d, units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_sd), name="dw_dt_phys", dims=dims_w, units="m/s^2"),
                dtheta_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd), name="dtheta_prime_dt_phys", dims=dims_3d, units="K/s"),
                drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_sd), name="drho_prime_dt_phys", dims=dims_3d, units="kg/m^3/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_sd), name="dphis_dt_phys", dims=dims_2d, units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(state.tracers.data), name="dtracers_dt_phys", dims=dims_tr, units="1/s"),
            )
            return zero_tend, None

        phys_updates = {}

        fn0, accepts_ps, field_name = tagged_fns[0]
        if accepts_ps:
            first, field_val = fn0(state, grid, height_coord, terrain_metric, phys_state=phys_state)
            if field_val is not None and field_name is not None:
                # Multi-field updates (e.g., Bechtold's conv_prog_profile
                # and conv_stoch_state) are returned as a dict, which
                # we merge into ``phys_updates``.
                if isinstance(field_val, dict):
                    phys_updates.update(field_val)
                else:
                    phys_updates[field_name] = field_val
        else:
            first = fn0(state, grid, height_coord, terrain_metric)
        du_dt = first.du_dt.data
        dv_dt = first.dv_dt.data
        dw_dt = first.dw_dt.data
        dtheta_prime_dt = first.dtheta_prime_dt.data
        drho_prime_dt = first.drho_prime_dt.data
        dphis_dt = first.dphis_dt.data
        dtracers_dt = first.dtracers_dt.data

        for fn, accepts_ps, field_name in tagged_fns[1:]:
            if accepts_ps:
                t, field_val = fn(state, grid, height_coord, terrain_metric, phys_state=phys_state)
                if field_val is not None and field_name is not None:
                    # Match the first-iteration branch: dict updates
                    # (e.g., Bechtold's conv_prog_profile +
                    # conv_stoch_state + prng_key) must MERGE into
                    # phys_updates, not be assigned as a single
                    # blob under field_name.
                    if isinstance(field_val, dict):
                        phys_updates.update(field_val)
                    else:
                        phys_updates[field_name] = field_val
            else:
                t = fn(state, grid, height_coord, terrain_metric)
            du_dt = du_dt + t.du_dt.data
            dv_dt = dv_dt + t.dv_dt.data
            dw_dt = dw_dt + t.dw_dt.data
            dtheta_prime_dt = dtheta_prime_dt + t.dtheta_prime_dt.data
            drho_prime_dt = drho_prime_dt + t.drho_prime_dt.data
            dphis_dt = dphis_dt + t.dphis_dt.data
            dtracers_dt = dtracers_dt + t.dtracers_dt.data

        combined = NonHydrostaticTendencies(
            du_dt=first.du_dt.replace(data=du_dt),
            dv_dt=first.dv_dt.replace(data=dv_dt),
            dw_dt=first.dw_dt.replace(data=dw_dt),
            dtheta_prime_dt=first.dtheta_prime_dt.replace(data=dtheta_prime_dt),
            drho_prime_dt=first.drho_prime_dt.replace(data=drho_prime_dt),
            dphis_dt=first.dphis_dt.replace(data=dphis_dt),
            dtracers_dt=first.dtracers_dt.replace(data=dtracers_dt),
        )
        phys_state_out = update_physics_state(phys_state, phys_updates)
        return combined, phys_state_out

    return _attach_lifecycle_hooks(physics_fn, tagged_fns)


# ======================================================================
# Spectral PE
# ======================================================================

def _sfc_add(acc, sfc, w=1.0):
    """``acc + w * sfc`` over spectral surface-precip pairs ``(precip,
    precip_frozen)``; ``acc=None`` starts the sum.  The frozen part stays
    None (unknown) once either side's is None (#2277)."""
    if sfc is None:
        return acc
    p, pf = sfc
    if acc is None:
        return (w * p, None if pf is None else w * pf)
    return (acc[0] + w * p,
            None if (acc[1] is None or pf is None) else acc[1] + w * pf)


def _surface_bulk_args(coeffs, dt):
    """``(C_H, C_E, latent[, heat_gain[, implicit_dt]])`` ->
    ``(C_H, C_E, latent, heat_gain, implicit_dt)``.  ``heat_gain`` defaults
    to 1 (heat added at fixed pressure); ``implicit_dt`` to the physics
    ``dt``, override it where the lane applies the tendency over a longer
    interval (leapfrog: ``2 dt``)."""
    if len(coeffs) not in (3, 4, 5):
        raise ValueError(
            "surface_bulk_coeffs is (C_H, C_E, latent[, heat_gain[, "
            f"implicit_dt]]); got {len(coeffs)} entries")
    C_H, C_E, latent, *rest = coeffs
    gain = float(rest[0]) if rest else 1.0
    return C_H, C_E, latent, gain, float(rest[1]) if len(rest) > 1 else dt


def _make_spectral_pe_combined(
    config: PhysicsConfig, dt: float,
    sfc_albedo_override=None, sfc_emissivity_override=None,
    surface_bulk_coeffs=None,
    cld_macmic_num_steps: int = 1,
    f_land=None,
    budget_ledger: bool = False,
    budget_ledger_level_weight=None,
) -> Callable:
    # CAM macrophysics/microphysics sub-cycle (physpkg.F90 tphysbc): turbulence
    # and microphysics are applied IN SEQUENCE, ``cld_macmic_num_steps`` times
    # per physics step, each sub-step advancing the state the next module sees.
    # Same semantics as the hydrostatic/MPAS factory above; N=1 keeps the
    # parallel accumulate byte-identical.
    _n_macmic = int(cld_macmic_num_steps)
    _dt_sub = dt / _n_macmic
    icon_koe = config.radiation.cloud_scheme == "icon_koe"
    if _n_macmic > 1 and (config.turbulence.scheme == "none"
                          or config.microphysics.scheme == "none"):
        raise ValueError(
            f"cld_macmic_num_steps={_n_macmic} sub-cycles turbulence and "
            "microphysics, and this spectral configuration selects "
            f"turbulence={config.turbulence.scheme!r}, "
            f"microphysics={config.microphysics.scheme!r}; the sub-cycle would "
            "re-run a single module against itself.")
    _check_warm_rain_incloud(config, _n_macmic)
    tagged_fns = []
    # Same producer gate as the hydrostatic combined: routing the CLUBB
    # cloud fraction to radiation needs a closure that writes it, else the
    # override would read the zero-initialised carry and clear every cloud.
    if (config.radiation.use_clubb_cloud_fraction
            and config.turbulence.scheme != "clubb"):
        raise ValueError(
            "RadiationConfig.use_clubb_cloud_fraction=True requires a "
            "cloud-fraction-producing turbulence closure "
            "(turbulence.scheme='clubb', diagnostic or prognostic); got "
            f"turbulence.scheme={config.turbulence.scheme!r}."
        )
    if config.radiation.scheme != "none":
        # The spectral radiation builder has a READ side for the CLUBB
        # cloud-fraction carry (and the CAM6 deepcu carries); the flag
        # selects it, and the dispatcher below forwards ``phys_state`` to
        # the fn that advertises ``_wants_phys_state_ro``.
        tagged_fns.append((make_radiation_physics(
            config.radiation, "spectral_pe",
            condensate_slots=condensate_mass_slots(config.microphysics.scheme),
            sfc_albedo_override=sfc_albedo_override,
            sfc_emissivity_override=sfc_emissivity_override,
            use_clubb_cloud_fraction=config.radiation.use_clubb_cloud_fraction,
            clubb_config=resolved_clubb_config(config.turbulence),
            nc_from_aerosol=aerosol_ccn_active(config),
            activation_config=aerosol_activation_config(config),
            micro_leaf_config=getattr(config.microphysics, config.microphysics.scheme, None),
        ), False, None))
    if config.convection.scheme != "none":
        tagged_fns.append((make_convection_physics(
            config.convection, "spectral_pe", dt, icon_koe=icon_koe,
            koe_config=config.icon_koe),
            True, "conv_prog_profile"))
    if config.turbulence.scheme != "none":
        # Phase C codex iter-2 high: route MYNN-2.5 to ``qke`` on the
        # spectral PE combined path too.
        # qke (MYNN-2.5) / clubb_moments (prognostic CLUBB) / tke — must match the
        # slot the per-model physics_fn reads (turbulence_carry_field).
        _turb_sn, _, _turb_sc = get_turbulence_fn(config.turbulence)
        _turb_field = turbulence_carry_field(_turb_sn, _turb_sc)
        tagged_fns.append((
            make_turbulence_physics(
                config.turbulence, "spectral_pe", _dt_sub, f_land=f_land,
                cloud_config=config.radiation.cloud_config),
            True,
            _turb_field,
        ))
    if surface_bulk_coeffs is not None:
        if config.turbulence.scheme != "none":
            raise ValueError(
                "surface_bulk_coeffs adds the bulk surface exchange for a lane "
                "with no turbulence scheme; turbulence="
                f"{config.turbulence.scheme!r} already owns the surface flux, "
                "so both would apply it.")
        from legoesm.atmosphere.physics.turbulence.integration import (
            make_spectral_surface_bulk_physics)
        _C_H, _C_E, _latent, _gain, _bulk_dt = _surface_bulk_args(
            surface_bulk_coeffs, dt)
        if _gain != 1.0:
            raise ValueError(
                f"surface_bulk_coeffs heat_gain={_gain}: the spectral lane "
                "adds heat at fixed pressure (gain 1)")
        tagged_fns.append((make_spectral_surface_bulk_physics(
            _C_H, _C_E, _latent, _bulk_dt), False, None))
    if config.microphysics.scheme != "none":
        # The run's built cloud config: the aist rh ramps are run parameters.
        _micro_fn = make_microphysics_physics(
            config.microphysics, "spectral_pe", _dt_sub,
            cloud_config=config.radiation.cloud_config,
            clubb_config=resolved_clubb_config(config.turbulence))
        # Sundqvist writes its gscond previous-step carry (a zc_* dict).
        _micro_carry = getattr(_micro_fn, "_writes_phys_state", False)
        tagged_fns.append((_micro_fn, _micro_carry,
                           "zc_T_prev" if _micro_carry else None))
    if config.gravity_wave_drag.scheme != "none":
        tagged_fns.append((make_gwd_physics(config.gravity_wave_drag, "spectral_pe", dt), True, "gwd_spectrum"))

    # Parallel to ``tagged_fns``: which macmic group each module belongs to.
    # Mirrors the hydrostatic map — convection runs once and advances the
    # state ("pre"), turbulence and microphysics are the sub-cycled pair
    # ("sub"), radiation and gravity-wave drag run after the loop on the
    # state it left ("once", CAM tphysbc/tphysac).
    _macmic_group = []
    if config.radiation.scheme != "none":
        _macmic_group.append("once")
    if config.convection.scheme != "none":
        _macmic_group.append("pre")
    if config.turbulence.scheme != "none":
        _macmic_group.append("sub")
    if surface_bulk_coeffs is not None:
        _macmic_group.append("once")
    if config.microphysics.scheme != "none":
        _macmic_group.append("sub")
    if config.gravity_wave_drag.scheme != "none":
        _macmic_group.append("once")
    if len(_macmic_group) != len(tagged_fns):
        raise AssertionError(
            f"macmic group map has {len(_macmic_group)} entries for "
            f"{len(tagged_fns)} physics modules — the two append sequences "
            "have drifted; every module needs exactly one group.")

    if budget_ledger:
        from legoesm.core.conservation import conservation_accumulator
        from legoesm.core.process_ledger import (
            ROW_CONVECTION, ROW_MICROPHYSICS, ROW_OTHER,
            ROW_RADIATION, ROW_TURBULENCE, ledger_entry_column, zero_ledger_column,
        )
        from legoesm.grids.gaussian import sh_synthesis_3d

        active_rows = [
            row for enabled, row in (
                (config.radiation.scheme != "none", ROW_RADIATION),
                (config.convection.scheme != "none", ROW_CONVECTION),
                (config.turbulence.scheme != "none", ROW_TURBULENCE),
                (surface_bulk_coeffs is not None, ROW_OTHER),
                (config.microphysics.scheme != "none", ROW_MICROPHYSICS),
                (config.gravity_wave_drag.scheme != "none", ROW_OTHER),
            ) if enabled
        ]
        ledger_row_of = dict(zip((fn for fn, _, _ in tagged_fns), active_rows, strict=True))

    def physics_fn(state, grid, sigma_coord, phys_state=None, forcing=None,
                   return_sfc_precip=False):
        if (config.turbulence.scheme == "ysu" and forcing is not None
                and forcing.get("sic") is not None):
            # R4 votes X8/J7: WRF blends sea ice through a second surface-layer
            # call per ice fraction, which is not ported.
            raise ValueError(
                "turbulence=ysu (WRF surface layer) does not handle sea ice; "
                "this spectral run's forcing carries a sea-ice field ('sic').")
        if not tagged_fns:
            zero_3d = jnp.zeros_like(state.vor_hat.data)
            zero_2d = jnp.zeros_like(state.lnps_hat.data)
            # Preserve the input state's tracer pytree structure as a
            # zero tendency so downstream tree.map(state, tendency)
            # works.  ``zero_like_tracers`` duck-types Field vs raw-array.
            zero_tracers = zero_like_tracers(state.tracers)
            zero_tend = SpectralHydrostaticState(
                vor_hat=state.vor_hat.replace(data=zero_3d),
                div_hat=state.div_hat.replace(data=zero_3d),
                T_hat=state.T_hat.replace(data=jnp.zeros_like(state.T_hat.data)),
                lnps_hat=state.lnps_hat.replace(data=zero_2d),
                phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
                tracers=zero_tracers,
            )
            result = (zero_tend, None)
            if budget_ledger:
                result += (zero_ledger_column(grid.n_lat * grid.n_lon,
                                              dtype=conservation_accumulator()),)
            if return_sfc_precip:
                _p0 = jnp.zeros((grid.n_lat, grid.n_lon),
                                dtype=jnp.real(state.lnps_hat.data).dtype)
                result += ((_p0, _p0),)
            return result

        # Compute grid-space diagnostics once and reuse across all active modules.
        def _grid_data(value):
            return value.data if hasattr(value, "data") else value

        def _ledger_entry(dq, heating_hat, pressure):
            p_s = pressure.reshape(-1).astype(conservation_accumulator())
            heating = sh_synthesis_3d(grid, heating_hat).reshape(p_s.size, -1)
            return ledger_entry_column(
                dq, heating, p_s, sigma_coord.dsigma,
                dp=sigma_coord.layer_thickness_dp(p_s),
                level_weight=budget_ledger_level_weight)

        def _accumulate(fns, st, ps, step_forcing=forcing):
            """Sum *fns*' tendencies on state *st* — the N=1 behaviour."""
            shared = spectral_pe_to_grid(st, grid, sigma_coord)
            upd = {}
            first_t = None
            vor = div = T_a = lnps = phis = None
            acc_tr = None
            # Surface precip [kg/m^2/s, +down] (#2277): summed over the
            # modules that publish it (convection's surface-routed rain,
            # microphysics), as the hydrostatic combined does; the frozen
            # part is None (unknown) once any of them leaves it unknown.
            sfc = None
            ledger = (zero_ledger_column(grid.n_lat * grid.n_lon,
                                         dtype=conservation_accumulator())
                      if budget_ledger else None)
            for fn, accepts_ps, field_name in fns:
                _fwd = ({"forcing": step_forcing}
                        if getattr(fn, "_wants_forcing", False) else {})
                # only when the caller asked: the default call keeps every
                # module's own default (and its checks) unchanged
                _emits = (return_sfc_precip
                          and getattr(fn, "_emits_sfc_precip", False))
                if _emits:
                    _fwd = {**_fwd, "return_sfc_precip": True}
                if accepts_ps:
                    _r = fn(st, grid, sigma_coord,
                            grid_fields=shared, phys_state=ps, **_fwd)
                    t, field_val = _r[0], _r[1]
                    if field_val is not None and field_name is not None:
                        # Multi-field updates (e.g. Bechtold's
                        # conv_prog_profile + conv_stoch_state) arrive as a
                        # dict and MERGE; a single value is keyed by name.
                        if isinstance(field_val, dict):
                            upd.update(field_val)
                        else:
                            upd[field_name] = field_val
                else:
                    if getattr(fn, "_wants_phys_state_ro", False):
                        # Read-only phys_state consumer (radiation reading the
                        # CLUBB cloud-fraction / CAM6 deepcu carries): forward
                        # it but keep the single-return contract.
                        _fwd = {**_fwd, "phys_state": ps}
                    _r = fn(st, grid, sigma_coord, grid_fields=shared, **_fwd)
                    t = _r[0] if _emits else _r
                if _emits:
                    sfc = _sfc_add(sfc, _r[-1])
                if ledger is not None:
                    dq = None
                    tracers = t.tracers or {}
                    for name in (("q_v",) + condensate_mass_species(
                            config.microphysics.scheme) + ("q_h",)):
                        if name in tracers:
                            rate = _grid_data(tracers[name]).reshape(grid.n_lat * grid.n_lon, -1)
                            dq = rate if dq is None else dq + rate
                    entry = _ledger_entry(dq, t.T_hat.data, shared["p_s"])
                    ledger = ledger.at[:, ledger_row_of[fn], :].add(entry)
                if first_t is None:
                    first_t = t
                    vor = t.vor_hat.data
                    div = t.div_hat.data
                    T_a = t.T_hat.data
                    lnps = t.lnps_hat.data
                    phis = t.phis_hat.data
                    if t.tracers is not None:
                        acc_tr = {k: _grid_data(v) for k, v in t.tracers.items()}
                    continue
                vor = vor + t.vor_hat.data
                div = div + t.div_hat.data
                T_a = T_a + t.T_hat.data
                lnps = lnps + t.lnps_hat.data
                phis = phis + t.phis_hat.data
                if t.tracers is not None:
                    if acc_tr is None:
                        acc_tr = {k: _grid_data(v) for k, v in t.tracers.items()}
                    else:
                        for k, v in t.tracers.items():
                            v_data = _grid_data(v)
                            acc_tr[k] = (acc_tr[k] + v_data if k in acc_tr
                                         else v_data)
            return (vor, div, T_a, lnps, phis, acc_tr, upd, first_t, sfc, ledger)

        def _advance(st, r, dt_x):
            """``st + dt_x * tendency`` (CAM ``physics_update``); phis fixed."""
            kw = dict(
                vor_hat=st.vor_hat.replace(data=st.vor_hat.data + dt_x * r[0]),
                div_hat=st.div_hat.replace(data=st.div_hat.data + dt_x * r[1]),
                T_hat=st.T_hat.replace(data=st.T_hat.data + dt_x * r[2]),
                lnps_hat=st.lnps_hat.replace(
                    data=st.lnps_hat.data + dt_x * r[3]),
            )
            if st.tracers is not None and r[5]:
                new_tr = {}
                for k, f in st.tracers.items():
                    if k not in r[5]:
                        new_tr[k] = f
                    elif hasattr(f, "data") and hasattr(f, "replace"):
                        new_tr[k] = f.replace(data=f.data + dt_x * r[5][k])
                    else:
                        new_tr[k] = f + dt_x * r[5][k]
                kw["tracers"] = new_tr
            return st._replace(**kw)

        def _add_scaled(acc, r, w):
            """``acc + w * r`` over the ``_accumulate`` result tuple."""
            if acc is None:
                tr = (None if r[5] is None
                      else {k: w * v for k, v in r[5].items()})
                return tuple(w * x for x in r[:5]) + (
                    tr, dict(r[6]), r[7], _sfc_add(None, r[8], w),
                    None if r[9] is None else w * r[9])
            tr = acc[5]
            if r[5] is not None:
                tr = dict(tr) if tr is not None else {}
                for k, v in r[5].items():
                    tr[k] = tr[k] + w * v if k in tr else w * v
            return (tuple(a + w * b for a, b in zip(acc[:5], r[:5]))
                    + (tr, {**acc[6], **r[6]}, acc[7],
                       _sfc_add(acc[8], r[8], w),
                       None if r[9] is None else acc[9] + w * r[9]))

        def _carry_within_call(ps, upd):
            """Hand this call's carries to the next sub-cycled module."""
            if ps is None or not upd:
                return ps
            keep = {k: getattr(ps, k) for k in PHYSSTATE_PER_CALL_INPUTS}
            return update_physics_state(ps, {**keep, **upd}, within_call=True)

        def _accumulate_step(fns, groups, st, ps):
            """``_accumulate`` (N=1, byte-identical) or the CAM macmic loop."""
            if icon_koe:
                from legoesm.atmosphere.dynamics.gcm.spectral_pe import grid_view_state
                from legoesm.atmosphere.physics.clouds.icon_cloud_cover import run_icon_koe
                from legoesm.grids.gaussian import sh_analysis_3d

                nlev = sigma_coord.n_levels
                carry = require_icon_qc_sgs(
                    getattr(ps, "qc_sgs", None), grid.n_lat * grid.n_lon, nlev)
                source_end = 2 + (config.convection.scheme != "none")
                sources = _accumulate(fns[1:source_end], st, ps)
                advanced = grid_view_state(_advance(st, sources, dt), grid, sigma_coord)
                updates = sources[6]
                plume = updates.pop("icon_koe_convection", None)
                if plume is None and config.convection.scheme == "bechtold":
                    raise ValueError("ICON KOE requires a plume from Bechtold convection")
                clouds = run_icon_koe(
                    advanced, sigma_coord, updates.pop("icon_sdss"), carry[:, 0, :], dt,
                    convection=plume, config=config.icon_koe)
                updates["qc_sgs"] = clouds.pack_carry(carry.dtype)
                heat = sh_analysis_3d(grid, clouds.ttend_clcov.reshape(advanced.T.data.shape))
                heat = heat.astype(sources[2].dtype)
                ledger = sources[9]
                if ledger is not None:
                    pressure = spectral_pe_to_grid(st, grid, sigma_coord)["p_s"]
                    ledger = ledger.at[:, ROW_OTHER, :].add(_ledger_entry(None, heat, pressure))
                sources = sources[:2] + (sources[2] + heat,) + sources[3:9] + (ledger,)
                rad = _accumulate(fns[:1], st, ps,
                                  {**(forcing or {}), "icon_koe_clouds": clouds.optics})
                total = _add_scaled(rad, sources, 1.0)
                if fns[source_end:]:
                    total = _add_scaled(total, _accumulate(fns[source_end:], st, ps), 1.0)
                return total
            if _n_macmic == 1:
                return _accumulate(fns, st, ps)
            sel = {g: [f for f, gg in zip(fns, groups) if gg == g]
                   for g in ("once", "pre", "sub")}
            # Each sub-step is checkpointed: the rollout already wraps the
            # whole step in nothing_saveable remat, so without this the
            # backward pass would hold every sub-step's intermediates at once
            # and the arena would grow with the sub-cycle count (the
            # si_substeps lesson in neural_gcm_spectral).
            _ckpt = jax.checkpoint(_accumulate, static_argnums=(0,))
            parts = []
            state_m = st
            ps_m = ps
            # CAM order: convection, the macmic loop, then the "once" modules
            # (radiation, GWD) each on the state the previous one left.  The
            # group holding ``fns[0]`` is still SUMMED first, so the Field
            # template is what it is at N=1.
            if sel["pre"]:
                r_pre = _accumulate(sel["pre"], st, ps)
                parts.append((r_pre, 1.0))
                state_m = _advance(state_m, r_pre, dt)
                # CAM order: the macrophysics reads THIS step's convective
                # output (cmfmc, dlf), so the convective carries are visible
                # to the sub-cycle.
                ps_m = _carry_within_call(ps_m, r_pre[6])
            # Each sub-cycled module is applied (state AND carry) before the
            # next one runs: CAM physics_update after clubb_tend_cam, then
            # microp_driver_tend on the updated state (physpkg.F90:2097-2101).
            # lax.scan over the sub-cycles so the compiled program holds one
            # copy of the sub-cycled modules, not _n_macmic.  The per-module
            # results come back stacked and are summed afterwards in the
            # original (cycle, module) order, which keeps the summation order,
            # the last-wins carry merge and the first-template rule.
            def _cycle(carry, _):
                st_c, ps_c = carry
                rs = []
                for _f in sel["sub"]:
                    r_sub = _ckpt((_f,), st_c, ps_c)
                    st_c = _advance(st_c, r_sub, _dt_sub)
                    ps_c = _carry_within_call(ps_c, r_sub[6])
                    rs.append(r_sub)
                return (st_c, ps_c), tuple(rs)

            if sel["sub"]:
                (state_m, ps_m), stacked = jax.lax.scan(
                    _cycle, (state_m, ps_m), None, length=_n_macmic)
                for i in range(_n_macmic):
                    for ys in stacked:
                        r_sub = jax.tree.map(lambda leaf: leaf[i], ys)
                        parts.append((r_sub, 1.0 / _n_macmic))
            once = []
            for _f in sel["once"]:
                r_o = _accumulate((_f,), state_m, ps_m)
                state_m = _advance(state_m, r_o, dt)
                ps_m = _carry_within_call(ps_m, r_o[6])
                once.append((r_o, 1.0))
            acc = None
            for r, w in ((once + parts) if groups[0] == "once" else (parts + once)):
                acc = _add_scaled(acc, r, w)
            return acc

        (vor_hat, div_hat, T_hat, lnps_hat, phis_hat,
         accumulated_tracers, phys_updates, first, sfc, ledger) = _accumulate_step(
            tuple(tagged_fns), tuple(_macmic_group), state, phys_state)

        # Build the final tracers dict for the combined tendency,
        # mirroring the input state's container types so pytree leaves
        # match downstream tree.map(state, tendency) calls.  When no
        # physics module touched tracers we emit ``zero_like_tracers``
        # of the input state's tracers (the original safe default).
        if state.tracers is None:
            tracers_combined = None
        elif accumulated_tracers is None:
            tracers_combined = zero_like_tracers(state.tracers)
        else:
            tracers_combined = {}
            for k, template in state.tracers.items():
                if k in accumulated_tracers:
                    arr = accumulated_tracers[k]
                else:
                    arr = (
                        jnp.zeros_like(template.data)
                        if hasattr(template, "data")
                        else jnp.zeros_like(template)
                    )
                if hasattr(template, "data") and hasattr(template, "replace"):
                    tracers_combined[k] = template.replace(data=arr)
                else:
                    tracers_combined[k] = arr
        combined = SpectralHydrostaticState(
            vor_hat=first.vor_hat.replace(data=vor_hat),
            div_hat=first.div_hat.replace(data=div_hat),
            T_hat=first.T_hat.replace(data=T_hat),
            lnps_hat=first.lnps_hat.replace(data=lnps_hat),
            phis_hat=first.phis_hat.replace(data=phis_hat),
            tracers=tracers_combined,
        )
        phys_state_out = update_physics_state(phys_state, phys_updates)
        result = (combined, phys_state_out)
        if ledger is not None:
            result += (ledger,)
        if return_sfc_precip:
            if sfc is None:
                # no precipitating module (dry): a known zero
                _p0 = jnp.zeros((grid.n_lat, grid.n_lon),
                                dtype=jnp.real(state.lnps_hat.data).dtype)
                sfc = (_p0, _p0)
            result += (sfc,)
        return result

    physics_fn = _attach_lifecycle_hooks(physics_fn, tagged_fns)
    # #2277: accepts ``return_sfc_precip=True`` (final return: surface precip
    # (precip, precip_frozen-or-None), each (n_lat, n_lon) [kg/m^2/s, +down]).
    physics_fn._emits_sfc_precip = True
    # Marker: the combined fn consumes a per-step traced ``forcing``
    # dict when any sub-physics advertises ``_wants_forcing`` (currently
    # the spectral_pe radiation factory: T_sfc/o3_vmr/aerosol_od/ghg_vmr).
    physics_fn._wants_forcing = any(
        getattr(fn, "_wants_forcing", False) for fn, _, _ in tagged_fns
    )
    return physics_fn
