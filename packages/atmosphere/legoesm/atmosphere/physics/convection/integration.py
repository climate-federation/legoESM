"""Model integration bridge for convection.

Provides `make_convection_physics()`, a factory that returns a physics
function matching each dynamical core's `step_with_physics` signature.

Supported model types:
- "hydrostatic"  : PrimitiveEquationModel (sigma coordinates)
- "nonhydrostatic": CompressibleEulerModel (z* coordinates)
- "spectral_pe"  : SpectralPEModel (Gaussian grid + sigma coordinates)
"""

from __future__ import annotations

import logging
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.field import Field
from legoesm.core.physics_output import CONVECTIVE_DIAGNOSTIC_UNITS
from legoesm.core.state import (
    HydrostaticState,
    HydrostaticTendencies,
    NonHydrostaticState,
    NonHydrostaticTendencies,
)
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.vertical import (
    HeightCoordinate,
    HybridSigmaPressureCoordinate,
    SigmaCoordinate,
    TerrainMetric,
    compute_pressure_velocity,
    compute_sigma_dot_and_total,
)

logger = logging.getLogger("legoesm.atmosphere.convection")


def _refuse_aquaplanet_land(lf):
    if bool(np.any(np.asarray(lf) > 0)):
        raise ValueError(
            "ZhangMcFarlaneConfig.land_fraction='none' (aquaplanet) but "
            "the grid's land fraction has land; select 'required'.")


def land_fraction_for_columns(grid, ncol, scheme_config=None):
    """The per-column land fraction a convection leaf needs, or None.

    ONE helper for every bridge in this module.  The land-dependent parts of a
    convection scheme -- the sub-cloud rain evaporation humidity break and the
    diurnal-cycle CAPE subtraction -- go silently inert when this is missing,
    and that is exactly what happened on the MPAS lane: rain over tropical land
    re-evaporated under the ocean setting for the whole campaign because one
    bridge did not pass an argument the other one did.  A single helper is
    harder to omit from a new bridge than a block of inline code.

    ``VoronoiMesh`` and ``GaussianGrid`` can carry the field. If absent,
    the leaf keeps its previous ocean branch unchanged.

    Zhang-McFarlane ``land_fraction="none"`` (aquaplanet) gets None on every
    lane: drivers attach an all-zero mask to idealized grids, and the leaf
    refuses any mask under "none".  A concrete mask with land is an error here.
    """
    lf = getattr(grid, "land_frac", None)
    if getattr(scheme_config, "land_fraction", None) == "none":
        # numpy, not jnp: inside a jit trace a jnp op on a concrete array is
        # staged into the trace and bool() of it raises (measured on the MPAS
        # step).  A traced mask is checked at run time instead, by a debug
        # callback (kept by jit; its raise aborts the call -- tested under
        # jit).  JAX allows transformations to drop or repeat debug
        # callbacks, so this is a tripwire, not a guarantee, off that path.
        if lf is not None:
            if isinstance(lf, jax.core.Tracer):
                # one bool to host per call, not the whole mask
                jax.debug.callback(_refuse_aquaplanet_land, jnp.any(lf > 0))
            else:
                _refuse_aquaplanet_land(lf)
        return None
    if lf is not None:
        lf = jnp.asarray(lf).reshape(-1)
        if lf.shape[0] != ncol:
            raise ValueError(
                f"grid.land_frac carries {lf.shape[0]} values but this "
                f"convection call has {ncol} columns; a mismatched mask would "
                "silently mislabel which columns are land")
        return lf
    if scheme_config is not None and getattr(
            scheme_config, "use_ifs_land_rhebc", False):
        logger.warning(
            "convection: use_ifs_land_rhebc is set but the grid carries no "
            "land_frac, so the land/ocean split in the sub-cloud rain "
            "evaporation is INERT and the ocean humidity break is applied "
            "everywhere, land included")
    return None

from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    spectral_pe_to_grid,
)
from legoesm.atmosphere.physics._shared import (
    compute_heights_from_sigma,
    compute_moisture_convergence,
    compute_rho,
    require_height_form,
    diagnose_grid_w_from_omega,
    moisture_convergence_supported,
    zero_like_tracers,
)
from legoesm.atmosphere.physics.clouds.cloud_fraction import (
    cam6_deep_convective_fraction,
)
from legoesm.atmosphere.physics.convection.bechtold import (
    bechtold_convection,
)
from legoesm.atmosphere.physics.convection.config import ConvectionConfig
from legoesm.atmosphere.physics.convection.dca import dca_convection
from legoesm.atmosphere.physics.convection.emanuel import (
    emanuel_convection,
)
from legoesm.atmosphere.physics.convection.kain_fritsch import (
    kain_fritsch_convection,
)
from legoesm.atmosphere.physics.convection.kuo import kuo_convection
from legoesm.atmosphere.physics.convection.mass_flux import (
    edmf_convection,
    mass_flux_convection,
)
from legoesm.atmosphere.physics.convection.sbm import sbm_convection
from legoesm.atmosphere.physics.convection.tiedtke import (
    tiedtke_convection,
)
from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
    CONVTRAN1_TRACERS,
    zhang_mcfarlane_convection,
)
from legoesm.atmosphere.physics.thermodynamics import (
    pressure_from_eos,
    reconstruct_half_level_pressure_hydrostatic,
    sanitize_theta_rho,
)
from legoesm.core.operators_3d import divergence_3d as _div3_cs
from legoesm.core.operators_latlon_3d import divergence_3d as _div3_latlon
from legoesm.core.operators_voronoi import cell_to_edge_avg, divergence_cell_3d
from legoesm.grids.gaussian import (
    sh_analysis_3d,
    vordiv_from_uv_3d,
    vordiv_from_uv_exact_3d,
)
from legoesm.grids.voronoi import cell_vector_to_edge_normal, reconstruct_cell_velocity

from legoesm import constants


def _convtran1_columns(tracers, ncol, nlev):
    """``{name: (ncol, nlev)}`` of the CAM6 convtran1 tracers the state
    carries (``CONVTRAN1_TRACERS``), or ``None`` when it carries none."""
    if not tracers:
        return None
    cols = {}
    for name in CONVTRAN1_TRACERS:
        if name in tracers:
            a = tracers[name]
            cols[name] = (a.data if hasattr(a, "data") else a).reshape(ncol, nlev)
    return cols or None


def _get_convection_fn(config: ConvectionConfig):
    """Select the convection backend based on config.scheme.

    Returns
    -------
    scheme_name : str
        Name of the scheme.
    conv_fn : callable or None
        Backend convection function.
    scheme_config : NamedTuple or None
        Scheme-specific configuration.
    """
    if config.scheme == "sbm":
        return "sbm", sbm_convection, config.sbm
    elif config.scheme == "dca":
        return "dca", dca_convection, config.dca
    elif config.scheme == "kuo":
        return "kuo", kuo_convection, config.kuo
    elif config.scheme == "mass_flux":
        return "mass_flux", mass_flux_convection, config.mass_flux
    elif config.scheme == "edmf":
        return "edmf", edmf_convection, config.edmf
    elif config.scheme == "zhang_mcfarlane":
        return "zhang_mcfarlane", zhang_mcfarlane_convection, config.zhang_mcfarlane
    elif config.scheme == "kain_fritsch":
        return "kain_fritsch", kain_fritsch_convection, config.kain_fritsch
    elif config.scheme == "emanuel":
        return "emanuel", emanuel_convection, config.emanuel
    elif config.scheme == "tiedtke":
        return "tiedtke", tiedtke_convection, config.tiedtke
    elif config.scheme == "bechtold":
        # NOTE: the RCAPQADV correction (``use_ifs_cape_qadv``) needs the
        # DYNAMICS T/q tendencies (``PhysicsState.dyn_tendency_T/qv``, the
        # PTENTA/PTENQA analog).  The hydrostatic bridge threads them from
        # phys_state and raises at TRACE time if the flag is on while they are
        # absent (see ``_make_hydrostatic_convection``) — an inert flag can no
        # longer slip through.  The build-time factory therefore does not
        # reject the flag here (it cannot see the runtime phys_state).  The
        # coupler physics pipeline, which still does not populate the
        # dynamics-tendency carry, keeps its own trace-time reject.
        return "bechtold", bechtold_convection, config.bechtold
    elif config.scheme == "none":
        return "none", None, None
    else:
        raise ValueError(f"Unknown convection scheme: {config.scheme!r}")


class ConvectionSchemeTraits(NamedTuple):
    """Static plumbing traits of a convection scheme.

    Single source of truth for which inputs/carries each scheme needs,
    shared by the per-model-type bridge factories below AND the unified
    driver pipeline (``legoesm.driver.physics_pipeline``) so the two
    call paths cannot drift in what they feed a scheme.
    """
    is_scalar_prognostic: bool   # (ncol,) carry (mass_flux M_c / edmf a_u)
    is_profile_prognostic: bool  # full (ncol, nlev) conv_prog_profile carry
    is_cmt_capable: bool         # consumes u, v for convective momentum transport
    is_w_grid_consumer: bool     # consumes resolved w_grid (KF trigger)
    is_stochastic: bool          # carries conv_stoch_state (+ optional PRNG key)
    is_mc_consumer: bool         # consumes large-scale moisture convergence
    is_simple_mc_consumer: bool  # stateless MC-driven leaf (canonical Kuo)
    rain_is_net_flux: bool       # ``dq_r_conv_dt`` is a SIGNED net precipitation-flux
    # divergence (CAM ZM ``ntprprd``: production minus evaporation of rain from
    # above); it column-integrates to surface rain and is NOT a per-layer
    # tracer source -- a bridge without a surface-precip sink must refuse it.
    detrains_to_cloud: bool      # convective condensate is true DETRAINMENT into
    # the q_c cloud bucket (plume / mass-flux schemes).  False = an ADJUSTMENT
    # scheme (Betts-Miller sbm / dca / Kuo) whose column-net drying is convective
    # PRECIPITATION, not lingering grid-scale cloud water: routing it into q_c
    # let q_c accumulate ~100x (opaque clouds, ~0.85 planetary albedo, runaway
    # cold drift / OLR collapse) since Kessler autoconversion cannot rain out a
    # convective-precip-rate source.  When False the pipeline precipitates the
    # convective condensate directly (energy-neutral: latent heat is already in
    # dT_dt_conv; mass-conserving: column water removed = precip).


def convection_scheme_traits(scheme_name: str) -> ConvectionSchemeTraits:
    """Return the static plumbing traits for *scheme_name*.

    ZM is technically diagnostic but uses ``[:, -1]`` of the profile as
    an M_b carry for implicit relaxation; KF is diagnostic but routed
    through the profile path so the caller plumbs ``w_grid`` for its
    trigger.  Kuo is the canonical moisture-convergence scheme: a simple
    leaf whose source IS the large-scale convergence (``None`` MC ⇒
    correctly quiescent).
    """
    return ConvectionSchemeTraits(
        is_scalar_prognostic=scheme_name in ("mass_flux", "edmf"),
        is_profile_prognostic=scheme_name in (
            "zhang_mcfarlane", "kain_fritsch", "emanuel", "tiedtke",
            "bechtold",
        ),
        is_cmt_capable=scheme_name in ("zhang_mcfarlane", "tiedtke", "bechtold",
                                       "emanuel"),
        is_w_grid_consumer=scheme_name in ("kain_fritsch",),
        is_stochastic=scheme_name in ("bechtold",),
        is_mc_consumer=scheme_name in ("bechtold",),
        is_simple_mc_consumer=scheme_name in ("kuo",),
        # Tiedtke (WRF port) emits its SURFACE precipitation in the lowest
        # layer: column-integrated to the surface, never a per-layer source.
        rain_is_net_flux=scheme_name in ("zhang_mcfarlane", "tiedtke"),
        # Plume / mass-flux schemes genuinely detrain condensate into q_c; the
        # adjustment schemes (sbm Betts-Miller / dca / kuo) produce convective
        # PRECIPITATION (their drying falls out), so their condensate is routed
        # to precip rather than the q_c cloud bucket.
        detrains_to_cloud=scheme_name in (
            "mass_flux", "edmf", "zhang_mcfarlane", "kain_fritsch",
            "emanuel", "tiedtke", "bechtold",
        ),
    )


def _refuse_pure_sigma_w_on_hybrid(sigma_coord):
    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
        raise ValueError(
            "convection='kain_fritsch' / 'kuo' needs the resolved vertical "
            "wind, which is diagnosed here by PURE-sigma continuity; on a "
            "hybrid coordinate pass the dycore's native pressure velocity "
            "(host_omega) or use a sigma coordinate")


def diagnose_w_grid_columns_hydrostatic(
    u_grid,
    v_grid,
    p_s,
    grid,
    sigma_coord,
    T_col,
    p_full_col,
    q_v_col,
    *,
    need_concrete: bool,
    dtype,
):
    """Resolved grid-scale ``w`` [m/s] in ``(ncol, nlev)`` column layout.

    The hydrostatic dycore doesn't expose ``omega`` at the physics
    boundary, so re-derive it from the standard sigma-coordinate
    continuity::

        D       = ∇·v_h                  (per full level)
        D_t     = Σ D · Δσ               (column total)
        dp_s/dt = -p_s · D_t / (1 - σ_top)
        σ̇      = compute_sigma_dot(D)
        ω       = σ · dp_s/dt + p_s · σ̇

    then convert to ``w`` via :func:`._shared.diagnose_grid_w_from_omega`.
    Only the cubed-sphere and lat-lon grids ship a divergence operator we
    can call here; other grids fall back to ``zeros`` when
    ``need_concrete`` (Kain-Fritsch reads ``w_grid`` unconditionally) or
    ``None`` otherwise (Kuo then raises if it is given a moisture
    convergence: it needs a real ``w``, not a spurious zero-w gate).
    A single column has no horizontal divergence: its resolved ``w`` is
    zero, like its moisture convergence, and Kuo rests there.

    The continuity above is pure-sigma: where it would run on a hybrid
    coordinate it is refused.

    Shared by the hydrostatic bridge below and the unified driver
    pipeline.
    """
    ncol, nlev = T_col.shape
    omega_col = diagnose_omega_columns_hydrostatic(
        u_grid, v_grid, p_s, grid, sigma_coord, ncol, nlev,
        full_continuity=False)
    if omega_col is not None:
        _refuse_pure_sigma_w_on_hybrid(sigma_coord)
        return diagnose_grid_w_from_omega(
            omega_col, T_col, p_full_col, q_v_col,
        ).astype(dtype)
    if need_concrete or getattr(grid, "grid_n_columns", None) == 1:
        return jnp.zeros((ncol, nlev), dtype=dtype)
    return None


def diagnose_omega_columns_hydrostatic(u_grid, v_grid, p_s, grid, sigma_coord,
                                       ncol, nlev, *, voronoi=False,
                                       full_continuity):
    """Resolved pressure velocity omega [Pa/s], ``(ncol, nlev)``, by sigma
    continuity; ``None`` on grids without a divergence operator here (or
    without ``v``).  ``voronoi=True`` adds the MPAS cell divergence of the
    edge-normal ``u``.  Exact for a pure sigma coordinate only (callers
    needing omega on a hybrid coordinate must refuse it).

    ``full_continuity=True`` is the sigma-coordinate omega::

        D_k     = div(p_s v_k) / p_s
        dp_s/dt = -p_s sum_k D_k dsigma_k / (1 - sigma_top)
        omega_k = sigma_k (dp_s/dt + v_k.grad p_s) + p_s sigmadot_k

    with ``v_k.grad p_s = div(p_s v_k) - p_s div(v_k)`` (MPAS: edge p_s is
    the mean of the edge's two cells).  ``False`` is the constant-p_s form
    (``D_k = div v_k``, no ``v.grad p_s``) Kain-Fritsch's w still uses
    (reported, not changed here).
    """
    ps3 = p_s[..., None]

    def _div(fu, fv):
        if voronoi and hasattr(grid, "edgesOnCell"):
            # the Voronoi divergence gathers EDGE-normal winds by edge index;
            # cell-centred winds would be silently clamped garbage (vote V29a)
            if fu.shape[0] != int(grid.nEdges):
                raise ValueError(
                    "omega on an MPAS mesh needs the edge-normal wind "
                    f"(nEdges={int(grid.nEdges)}, nlev); got {tuple(fu.shape)} "
                    "(cell-centred winds?)")
            return divergence_cell_3d(fu, grid)
        if isinstance(grid, CubedSphereGrid):
            return None if fv is None else _div3_cs(fu, fv, grid)
        if hasattr(grid, "dlat") and hasattr(grid, "dlon"):
            return None if fv is None else _div3_latlon(fu, fv, grid)
        return None

    div_v = _div(u_grid, v_grid)
    if div_v is None:
        return None
    vgrad_ps = None
    div_grid = div_v
    if full_continuity:
        if voronoi and hasattr(grid, "edgesOnCell"):
            ps_u = cell_to_edge_avg(p_s, grid)[:, None] * u_grid
            div_psv = _div(ps_u, None)
        else:
            div_psv = _div(ps3 * u_grid, ps3 * v_grid)
        vgrad_ps = div_psv - ps3 * div_v
        div_grid = div_psv / ps3
    sigma_top = sigma_coord.sigma_half[0]
    # Iter-55: share the cumsum between σ̇ and ``D_total`` (mirrors
    # iter-52/53 in the dycores).  Saves one cross-shard reduction
    # per physics call on this w-grid diagnostic path.
    sigma_dot_grid, _D_total_full = compute_sigma_dot_and_total(
        div_grid, sigma_coord,
    )
    dp_s_dt_grid = -p_s * _D_total_full[..., 0] / (1.0 - sigma_top)
    omega_grid = compute_pressure_velocity(
        sigma_dot_grid, p_s, dp_s_dt_grid, sigma_coord,
    )
    if vgrad_ps is not None:
        omega_grid = omega_grid + sigma_coord.sigma_full * vgrad_ps
    return omega_grid.reshape(ncol, nlev)


def make_convection_physics(
    convection_config: ConvectionConfig,
    model_type: str = "hydrostatic",
    dt: float = 300.0,  # coeff-ok: default physics timestep [s]
    *,
    defer_detrainment: bool = False,
    defer_to_cloudsc: bool = False,
    icon_koe: bool = False,
    koe_config=None,
    icon_mtnmask=None,
    detrained_snow_species: str = "q_s",
    height_form: str = "pressure_thickness",
    cloud_config=None,
) -> Callable:
    """Create a physics function for convection matching a model's signature.

    ``cloud_config``: the run's ``CloudConfig``; with ``cam6_carried_cover``
    Zhang-McFarlane's rain evaporates outside CAM's total cloud cover.

    ``detrained_snow_species``: the tracer the IFS detrained snow (PSNDE)
    joins -- ``"q_s"``, or ``"q_i"`` where the microphysics keeps rime mass
    in q_s (P3: the one free ice category; vote 2026-12-03 V3: a, b, b).
    KNOWN DIFFERENCE there: mass only, N_i and rime unchanged, so the mean
    ice particle mass grows and the rime fraction drops where snow detrains.

    Parameters
    ----------
    convection_config : ConvectionConfig
        Convection configuration (selects SBM, DCA, Kuo, mass_flux,
        EDMF, or none).
    model_type : str
        One of "hydrostatic", "nonhydrostatic", "spectral_pe".
    dt : float
        Model time step [s]. Needed for relaxation timescale.
    defer_detrainment : bool
        Hydrostatic/MPAS bridge only: the detrained condensate ``dlf``
        (``dq_c_conv_dt``) is NOT booked into ``q_c``; it is published as
        ``"conv_dlf"`` ``(ncol, nlev)`` in the returned carry dict for the
        combined physics to hand to the CLUBB host, which books it per
        macmic sub-step as CAM6 does (clubb_intr.F90:2345-2386).  The state
        must carry ``q_c``, ``q_i``, ``N_c`` and ``N_i`` (the species that
        booking writes); a state lacking any of them raises ``ValueError``.
    defer_to_cloudsc : bool
        Hydrostatic/MPAS bridge only (IFS CLOUDSC, vote A7'): the scheme's
        raw ``ConvectionOutput.ifs_cloudsc_conv`` is published as
        ``"ifs_cloudsc_conv"`` in the returned carry dict for the combined
        physics to hand to CLOUDSC, and the detrained condensate
        (``dq_c_conv_dt``) and detrained rain/snow (``dq_r_detr_dt``,
        ``dq_s_detr_dt``) are NOT booked into q_c/q_r/q_s (CLOUDSC takes
        them).  A scheme that publishes no ``ifs_cloudsc_conv`` raises.
    icon_mtnmask : array, optional
        Build-time ICON mountain mask in the grid's local cell order, from
        ``build_icon_mountain_mask`` on the global surface geopotential.
        Required for ICON, including a zero mask for explicitly flat terrain.

    Returns
    -------
    Callable
        Physics function with the correct signature for the model.
    """
    if (icon_koe and convection_config.scheme == "bechtold"
            and convection_config.bechtold.ifs_variant == "icon"):
        raise ValueError("ICON Bechtold requires a KOE plume mapping")

    # ``model_type="mpas"`` reuses the hydrostatic factory: the column
    # physics bridge in ``_make_hydrostatic_convection`` reshapes
    # ``(*shape_2d, nlev)`` to ``(ncol, nlev)`` and never touches grid
    # latitude/longitude — so it is grid-agnostic across cubed-sphere
    # ``(face, n, n)``, lat-lon ``(n_lat, n_lon)``, and MPAS Voronoi
    # ``(nCells,)``.  Without this branch the MPAS combined path (which
    # passes ``model_type="mpas"`` through to all sub-physics factories)
    # crashes the moment convection is enabled on an MPAS run.
    require_height_form(height_form, model_type, convection_config.scheme,
                        ("zhang_mcfarlane", "none"))
    if not getattr(cloud_config, "cam6_carried_cover", False):
        cloud_config = None
    elif model_type != "mpas":
        raise ValueError("CloudConfig.cam6_carried_cover runs on the MPAS lane only; "
                         f"got model_type={model_type!r}.")
    if model_type in ("hydrostatic", "mpas"):
        physics_fn = _make_hydrostatic_convection(
            convection_config, dt, defer_detrainment=defer_detrainment,
            defer_to_cloudsc=defer_to_cloudsc,
            detrained_snow_species=detrained_snow_species, icon_koe=icon_koe, koe_config=koe_config,
            icon_mtnmask=icon_mtnmask, height_form=height_form,
            carried_cover_config=cloud_config)
        if model_type == "mpas":
            physics_fn._projects_cell_winds = True
        return physics_fn
    if defer_to_cloudsc:
        raise ValueError(
            "defer_to_cloudsc is implemented by the hydrostatic/MPAS bridge "
            f"only; got model_type={model_type!r}.")
    if defer_detrainment:
        raise ValueError(
            "defer_detrainment is implemented by the hydrostatic/MPAS bridge "
            f"only; got model_type={model_type!r}.")
    if model_type == "nonhydrostatic":
        return _make_nonhydrostatic_convection(convection_config, dt)
    elif model_type == "spectral_pe":
        return _make_spectral_pe_convection(
            convection_config, dt, icon_koe=icon_koe, koe_config=koe_config)
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            f"Choose from 'hydrostatic', 'nonhydrostatic', 'spectral_pe', 'mpas'."
        )


def _convective_surface_precip(dq_r_conv, p_half_col, rain_is_net_flux):
    """Column rain flux [kg/m^2/s, +down] of a convective rain source
    ``dq_r_conv`` (ncol, nlev) [kg/kg/s]: ``sum_k dq_r_k dp_k / g``, dp > 0
    (p increases downward).  A signed NET flux divergence (CAM ZM) has its
    column SUM clipped at zero; a non-negative source (bechtold/tiedtke) is
    clipped per layer.  Shared by the hydrostatic and spectral bridges."""
    dp = p_half_col[:, 1:] - p_half_col[:, :-1]
    if rain_is_net_flux:
        return jnp.maximum(jnp.sum(dq_r_conv * dp, axis=-1), 0.0) / constants.g
    return jnp.sum(jnp.maximum(dq_r_conv, 0.0) * dp, axis=-1) / constants.g


def _convective_surface_snow(conv_out, precip):
    """The scheme's frozen surface flux (ZM snow; F29) bounded to
    ``[0, precip]``, shape (ncol,); ``None`` when the scheme books none."""
    snow = getattr(conv_out, "precip_frozen_sfc", None)
    if snow is None:
        return None
    return jnp.clip(snow.reshape(precip.shape), 0.0, precip)


# ===========================================================================
# Hydrostatic PE
# ===========================================================================

def _make_hydrostatic_convection(
    convection_config: ConvectionConfig,
    dt: float,
    defer_detrainment: bool = False,
    defer_to_cloudsc: bool = False,
    icon_koe: bool = False,
    koe_config=None,
    icon_mtnmask=None,
    detrained_snow_species: str = "q_s",
    height_form: str = "pressure_thickness",
    carried_cover_config=None,
) -> Callable:
    """Create convection physics_fn for PrimitiveEquationModel.

    Signature: (state, grid, sigma_coord, phys_state=None)
               -> (HydrostaticTendencies, conv_prog_profile_new | None)

    When *phys_state* is passed, the convective prognostic profile is
    read from ``phys_state.conv_prog_profile`` (shape ``(ncol, nlev)``)
    and the updated profile is returned as the second element of the
    result tuple.  Scalar-carrying schemes (``mass_flux``, ``edmf``)
    pack their scalar at ``[:, -1]`` (cloud-base proxy) with zeros
    aloft; profile-carrying schemes (Tiedtke, Bechtold, added in later
    PRs) use the full profile.
    """
    scheme_name, conv_fn, scheme_config = _get_convection_fn(convection_config)
    icon = scheme_name == "bechtold" and scheme_config.ifs_variant == "icon"
    if defer_to_cloudsc and icon:
        raise ValueError("microphysics='ifs_cloudsc' requires Bechtold ifs_variant='openifs'")
    if icon and icon_mtnmask is None:
        raise ValueError("ICON convection requires icon_mtnmask built from explicit phis.")

    # Static plumbing traits — single source of truth shared with the
    # unified driver pipeline (see :func:`convection_scheme_traits`).
    _tr = convection_scheme_traits(scheme_name)
    rain_is_net_flux = _tr.rain_is_net_flux or icon
    is_scalar_prognostic = _tr.is_scalar_prognostic
    is_profile_prognostic = _tr.is_profile_prognostic
    is_cmt_capable = _tr.is_cmt_capable
    is_w_grid_consumer = _tr.is_w_grid_consumer
    # Only the opt-in WRF KF-Eta variant reads winds (TIMEC, shear); the smooth
    # KF default keeps main's inputs (no winds) bit for bit.
    kf_wrf_winds = (scheme_name == "kain_fritsch"
                    and scheme_config.variant == "wrf_kfeta")
    is_stochastic = _tr.is_stochastic
    is_mc_consumer = _tr.is_mc_consumer
    is_simple_mc_consumer = _tr.is_simple_mc_consumer
    # Static at closure-build time: avoid splitting / advancing the
    # master PRNG key when stochasticity is disabled, so the no-noise
    # path is exactly bit-identical to a no-Bechtold run apart from
    # the deterministic mass-flux contribution.
    needs_prng = is_stochastic and getattr(
        scheme_config, "enable_stochastic", False
    )

    prog_key = None
    prog_init = None
    if is_scalar_prognostic:
        if scheme_name == "mass_flux":
            prog_key, prog_init = "M_c", scheme_config.M_c_init
        else:  # edmf
            prog_key, prog_init = "a_u", scheme_config.a_u_init

    def physics_fn(
        state: HydrostaticState,
        grid,
        sigma_coord: SigmaCoordinate,
        phys_state=None,
        forcing=None,
    ):
        T = state.T.data          # cubed: (6,n,n,nlev) | latlon: (n_lat,n_lon,nlev) | mpas: (nCells,nlev)
        p_s = state.p_s.data      # cubed: (6,n,n)      | latlon: (n_lat,n_lon)      | mpas: (nCells,)

        nlev = sigma_coord.n_levels
        shape_3d = T.shape
        shape_2d = p_s.shape

        # Pressure at full and half levels from the coordinate's OWN protocol
        # (byte-identical to sigma*p_s on a SigmaCoordinate; on a hybrid
        # coordinate sigma_half is A+B and sigma*p_s is NOT the layer mass).
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        # Reshape to columns generically for any grid topology.
        # Cubed-sphere ``shape_2d=(6,n,n)`` → ncol = 6·n·n.
        # Lat-lon     ``shape_2d=(n_lat,n_lon)`` → ncol = n_lat·n_lon.
        # MPAS        ``shape_2d=(nCells,)`` → ncol = nCells.
        ncol = 1
        for s in shape_2d:
            ncol *= int(s)
        T_col = T.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)

        # Pin defaulted allocations to the state precision so x64-default
        # zeros do not silently flow into the column physics path.
        _state_dtype = T.dtype
        _ps_dtype = state.p_s.data.dtype
        # Extract water vapor from tracers if available; else assume dry.
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = _qv_data.reshape(ncol, nlev)
        else:
            q_v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)

        # Wind columns for CMT-capable schemes.  On cubed-sphere and
        # lat-lon the prognostic winds live at cell centres so the
        # ``(...,nlev) → (ncol, nlev)`` reshape works directly.  On
        # MPAS the prognostic ``u`` is the normal velocity on edges
        # (``shape (nEdges, nlev)``): rebuild cell-centred winds with the
        # Perot reconstruction (before 2026-09-15 this branch handed the
        # scheme zero winds, so CMT was silently dead on the MPAS lane).
        if is_cmt_capable or kf_wrf_winds:
            _u_data = state.u.data
            if _u_data.shape[0] == ncol or _u_data.shape[:-1] == shape_2d:
                u_col = _u_data.reshape(ncol, nlev)
                if state.v is None and not is_cmt_capable:
                    # Kain-Fritsch: no zero-wind fallback (TIMEC, shear).
                    raise ValueError(
                        "convection: kain_fritsch_variant='wrf_kfeta' needs both wind "
                        "components; "
                        "state.v is None")
                v_col = (
                    state.v.data.reshape(ncol, nlev)
                    if state.v is not None
                    else jnp.zeros_like(u_col)
                )
            elif hasattr(grid, "cellsOnEdge") and hasattr(grid, "angleEdge"):
                if bool(getattr(convection_config, "mpas_cmt", False)):
                    # MPAS: the prognostic wind is the edge-normal velocity
                    # (nEdges, nlev); rebuild cell-centred (u, v) for CMT.

                    u_col, v_col = reconstruct_cell_velocity(_u_data, grid)
                    u_col = u_col.astype(_state_dtype)
                    v_col = v_col.astype(_state_dtype)
                else:
                    if not is_cmt_capable:
                        # Kain-Fritsch needs the real winds (TIMEC = DX/VCONV,
                        # shear-dependent precipitation efficiency): refuse the
                        # zero-wind fallback rather than run on invented winds.
                        raise ValueError(
                            "convection: kain_fritsch_variant='wrf_kfeta' on MPAS needs "
                            "cell-centred "
                            "winds; set convection.mpas_cmt=True so they are "
                            "reconstructed from the edge normals")
                    # mpas_cmt off: keep the pre-2026-09-15 zero winds bit for
                    # bit for EVERY scheme (Tiedtke / ZM keep enable_cmt=True
                    # but received zero winds here; the diurnal-CAPE wind term
                    # stays inert on this lane — separate decisions).
                    u_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)
                    v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)
            else:
                raise ValueError(
                    "convection: CMT-capable scheme received winds of shape "
                    f"{_u_data.shape} that are neither cell columns nor MPAS "
                    "edge normals")
        else:
            u_col = None
            v_col = None

        # Grid-scale w for w-consuming schemes (Kain-Fritsch trigger;
        # Kuo's oracle ``w_lcl>0`` activation gate).  Shared helper —
        # see :func:`diagnose_w_grid_columns_hydrostatic` for the
        # sigma-continuity derivation and the per-scheme None/zeros
        # fallback semantics.
        if is_w_grid_consumer or is_simple_mc_consumer:
            w_grid_col = diagnose_w_grid_columns_hydrostatic(
                state.u.data,
                state.v.data if state.v is not None else None,
                state.p_s.data, grid, sigma_coord,
                T_col, p_full_col, q_v_col,
                need_concrete=is_w_grid_consumer,
                dtype=_state_dtype,
            )
        else:
            w_grid_col = None

        # Moisture convergence for MC-consuming schemes (Tiedtke,
        # Bechtold) and the canonical convergence-driven Kuo.  Reuses the
        # dycore's FV-flux-divergence operator via
        # :func:`._shared.compute_moisture_convergence`.  When the state
        # has no q_v tracer or wind data we pass ``None``.
        #
        # The ``None`` semantics DIFFER by scheme, intentionally:
        #   * Tiedtke/Bechtold treat ``None`` as "engage the built-in
        #     saturation-deficit proxy" (they gate on it internally).
        #   * Kuo treats ``None`` as ZERO SOURCE → QUIESCENT, which is the
        #     physically-correct canonical-Kuo behavior (no resolved
        #     large-scale convergence ⇒ nothing to converge).  So on a
        #     state with no ``v`` (e.g. MPAS edge-normal ``u`` with
        #     ``v is None``, or a single-column SCM) Kuo is deliberately
        #     OFF rather than falling back to a proxy (Codex review-1
        #     finding #2).  Wiring an edge→cell ``v`` reconstruction for
        #     MPAS would let Kuo fire there; that is a follow-up.
        if (
            (is_mc_consumer or is_simple_mc_consumer)
            and state.tracers is not None
            and "q_v" in state.tracers
            and state.v is not None
            # Degrade to None (proxy / quiescent semantics above) on
            # grids without an MC operator instead of TypeError-ing —
            # same guard as the unified pipeline (codex 2026-06-10 P2).
            and moisture_convergence_supported(grid)
        ):
            _compute_mc = compute_moisture_convergence
            # Tracer values may be Field-wrapped or raw JAX arrays.
            _qv_raw_full = state.tracers["q_v"]
            _qv_grid_full = (
                _qv_raw_full.data
                if hasattr(_qv_raw_full, "data")
                else _qv_raw_full
            )
            mc_col = _compute_mc(
                _qv_grid_full, state.u.data, state.v.data, grid,
            )
        else:
            mc_col = None

        conv_prog_out = None
        if conv_fn is None:
            # "none" scheme: return zero tendencies
            dT_dt = jnp.zeros(shape_3d, dtype=_state_dtype)
            conv_out = None
        elif is_scalar_prognostic:
            # Scalar-carrying schemes pack at [:, -1]; slice to recover
            # the per-column scalar.  Falls back to scheme default when
            # the carry is the wrong shape (warm start, scheme switch).
            if phys_state is not None and (
                phys_state.conv_prog_profile.shape == (ncol, nlev)
            ):
                prog_in = phys_state.conv_prog_profile[:, -1]
            else:
                prog_in = jnp.full(ncol, prog_init, dtype=_state_dtype)

            conv_out, prog_new = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                **{prog_key: prog_in},
                dt=dt, config=scheme_config,
            )
            # Pack the updated scalar back into the (ncol, nlev) profile.
            conv_prog_out = jnp.zeros(
                (ncol, nlev), dtype=_state_dtype
            ).at[:, -1].set(prog_new)
            dT_dt = conv_out.dT_dt.reshape(shape_3d)
        elif is_profile_prognostic:
            # Profile-carrying schemes (ZM, KF, Emanuel, Tiedtke,
            # Bechtold) take and return the full
            # ``conv_prog_profile`` directly.  Per-scheme kwarg
            # plumbing handles CMT (u, v), the KF trigger (w_grid),
            # and Bechtold's stochastic state (conv_stoch_state +
            # prng_key).
            if phys_state is not None and (
                phys_state.conv_prog_profile.shape == (ncol, nlev)
            ):
                prog_in = phys_state.conv_prog_profile
            else:
                prog_in = jnp.zeros((ncol, nlev), dtype=_state_dtype)

            if is_stochastic:
                # Bechtold: also threads conv_stoch_state, prng_key,
                # and moisture_convergence.
                if phys_state is not None and (
                    phys_state.conv_stoch_state.shape == (ncol,)
                ):
                    stoch_in = phys_state.conv_stoch_state
                else:
                    stoch_in = jnp.zeros((ncol,), dtype=_state_dtype)
                # Derive a per-step sub-key from the master phys_state
                # PRNG key by folding in a module-id (``"bechtold"`` →
                # int 0xBEC4).  ``jax.random.split`` advances the master
                # key so the next call sees a different stream.  When
                # ``needs_prng`` is False (stochasticity disabled at
                # config build time) we keep the master key untouched
                # and pass ``None`` to the leaf — that path is
                # bit-identical to a no-Bechtold run apart from the
                # deterministic mass-flux contribution.
                if needs_prng and phys_state is not None and hasattr(
                    phys_state, "prng_key"
                ):
                    bechtold_key, master_key_new = jax.random.split(
                        phys_state.prng_key, 2,
                    )
                    bechtold_key = jax.random.fold_in(
                        bechtold_key, 0xBEC4,  # coeff-ok: PRNG fold-in key
                    )
                else:
                    bechtold_key = None
                    master_key_new = None
                # RCAPQADV dynamics-tendency inputs (PTENTA/PTENQA analog):
                # read the process-split / SCM-forcing tendencies a driver
                # stashed in PhysicsState before this call.  The leaf builds
                # the ZCAPE2/ZDQCV correction ONLY when both are present; with
                # the flag on but the carry absent it would be silently inert,
                # so guard at TRACE time on the STATIC config value (mirrors
                # the coupler pipeline's guard; ``use_ifs_cape_qadv`` is a
                # Python bool on scheme_config, not a traced array).
                # Land fraction for the leaf's land/ocean split.  Read off the
                # GRID.  Only ``VoronoiMesh`` carries it today -- the driver
                # attaches it there and nowhere else -- so on a structured grid
                # this stays None and the leaf keeps its ocean branch, exactly
                # as before.  This is how the gravity-wave
                # leaf reaches it on this same bridge.  Until this existed the
                # MPAS lane called the leaf with NO land fraction, so the
                # sub-cloud rain evaporation used the OCEAN relative-humidity
                # break over the Amazon and the Congo -- convective rain
                # re-evaporating on the way down under the wrong setting, in a
                # configuration whose tropical LAND rain is 26 % short while its
                # land evaporation sits at observed levels.
                # Surface heat fluxes for the diurnal-cycle CAPE subtraction.
                # They are the PREVIOUS step's: on this lane turbulence produces
                # them AFTER convection runs, so this step's do not exist yet.
                # One step is 75 s against a daily cycle, so the lag is
                # immaterial -- and without them the mechanism that delays land
                # storms to the afternoon does not run at all, which is the
                # state this repairs.
                _shf = _lhf = None
                if forcing is not None:
                    _shf = forcing.get("shflx_sfc")
                    _lhf = forcing.get("lhflx_sfc")
                    if _shf is not None:
                        _shf = jnp.asarray(_shf).reshape(-1)
                    if _lhf is not None:
                        _lhf = jnp.asarray(_lhf).reshape(-1)
                if (getattr(scheme_config, "use_ifs_capdcycl", False)
                        and (_shf is None or _lhf is None)):
                    logger.warning(
                        "convection: use_ifs_capdcycl is set but no surface "
                        "heat fluxes reached this call, so the diurnal CAPE "
                        "subtraction is INERT and land convection will not be "
                        "delayed to the afternoon")
                _dyn_T = (getattr(phys_state, "dyn_tendency_T", None)
                          if phys_state is not None else None)
                _dyn_qv = (getattr(phys_state, "dyn_tendency_qv", None)
                           if phys_state is not None else None)
                if getattr(scheme_config, "use_ifs_cape_qadv", False) and (
                    _dyn_T is None or _dyn_qv is None
                ):
                    raise ValueError(
                        "use_ifs_cape_qadv=True but PhysicsState carries no "
                        "dyn_tendency_T/dyn_tendency_qv: the RCAPQADV CAPE "
                        "correction has no dynamics tendencies to use and "
                        "would be silently inert.  Populate the dynamics "
                        "tendencies before the convection call, together with "
                        "the POST-dynamics state (the leaf forms its reference "
                        "environment as state - dyn_tendency*dt)"
                        ", or keep the flag False."
                    )
                # Reshape a supplied (ncol, nlev) carry to the leaf's column
                # layout; None passes through (leaf leaves qadv inert).  omega
                # is not carried (SCM/process-split have no resolved 500 hPa
                # vertical velocity) — the leaf's resolved-ascent OR-gate is
                # then off, faithful where |omega| << 100 Pa/s.
                _dyn_T_col = (None if _dyn_T is None
                              else _dyn_T.reshape(ncol, nlev))
                _dyn_qv_col = (None if _dyn_qv is None
                               else _dyn_qv.reshape(ncol, nlev))
                _land_frac = land_fraction_for_columns(grid, ncol, scheme_config)
                icon_inputs = {}
                if icon:
                    def condensate_column(name):
                        tracer = (state.tracers or {}).get(name)
                        if tracer is None:
                            return jnp.zeros_like(T_col)
                        data = tracer.data if isinstance(tracer, Field) else tracer
                        return data.reshape(ncol, nlev)

                    if _land_frac is None:
                        _land_frac = jnp.zeros(ncol, dtype=_state_dtype)
                    icon_inputs = dict(
                        latitude_deg=jnp.degrees(jnp.asarray(grid.grid_lat)).reshape(ncol),
                        mtnmask=jnp.asarray(icon_mtnmask).reshape(ncol),
                        q_c=condensate_column("q_c"),
                        q_i=condensate_column("q_i"),
                    )
                conv_out, prog_new_profile, stoch_new = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    u=u_col, v=v_col,
                    conv_prog_profile=prog_in,
                    conv_stoch_state=stoch_in,
                    prng_key=bechtold_key,
                    dt=dt, config=scheme_config,
                    moisture_convergence=mc_col,
                    dT_dt_dyn=_dyn_T_col,
                    dq_dt_dyn=_dyn_qv_col,
                    land_frac=_land_frac,
                    shf_w_m2=_shf,
                    lhf_w_m2=_lhf,
                    icon_koe=icon_koe,
                    koe_config=koe_config,
                    # GLOBAL column ids for the decomposition-invariant
                    # per-column draw (a lat-band SPMD shard's carry chunk
                    # holds its own global ids); None => leaf arange.
                    col_index=(getattr(phys_state, "col_index", None)
                               if phys_state is not None else None),
                    **icon_inputs,
                )
                # Multi-field carry update — return as dict so the
                # orchestrator can ``update`` both PhysicsState slots.
                conv_prog_out = {
                    "conv_prog_profile": prog_new_profile,
                    "conv_stoch_state": stoch_new,
                }
                if master_key_new is not None:
                    conv_prog_out["prng_key"] = master_key_new
            elif scheme_name == "tiedtke":
                # WRF Tiedtke port: the oracle's own inputs (cu_tiedtke ->
                # tiecnv).  Heights above ground (WRF zi(kts) = 0); omega by
                # sigma continuity; qvften = this step's dynamics tendency;
                # qvpblten / qfx = the previous step's turbulence (it runs
                # after convection on this lane).
                _missing = [n for n, v in (
                    ("dyn_tendency_qv", getattr(phys_state, "dyn_tendency_qv", None)),
                    ("turb_tendency_qv", getattr(phys_state, "turb_tendency_qv", None)),
                    ("evap_sfc", getattr(phys_state, "evap_sfc", None)),
                ) if v is None]
                if _missing:
                    raise ValueError(
                        "convection='tiedtke' needs PhysicsState "
                        f"{_missing}: the driver writes the dynamics q_v "
                        "tendency before physics and the turbulence scheme "
                        "the other two; a lane without them cannot run it")
                _mpas = hasattr(grid, "cellsOnEdge")
                if _mpas and not bool(getattr(convection_config, "mpas_cmt", False)):
                    raise ValueError(
                        "convection='tiedtke' on MPAS needs cell-centred winds "
                        "(cumulus friction); set convection.mpas_cmt=True")
                if not _mpas and state.v is None:
                    raise ValueError(
                        "convection='tiedtke' needs both wind components "
                        "(cumulus friction, omega); state.v is None")
                _w_ls = getattr(phys_state, "dyn_w_ls", None)
                if (_w_ls is None and isinstance(
                        sigma_coord, HybridSigmaPressureCoordinate)):
                    raise ValueError(
                        "convection='tiedtke' needs omega, which this bridge "
                        "diagnoses by PURE-sigma continuity; a hybrid "
                        "coordinate would get a wrong omega")
                if _w_ls is not None:
                    # SCM: the prescribed large-scale w [m/s, up] ->
                    # omega = -rho g w (moist rho, as diagnose_grid_w_from_omega)
                    _omega = (-compute_rho(T_col, p_full_col, q_v_col)
                              * constants.g * _w_ls.reshape(ncol, nlev))
                else:
                    _omega = diagnose_omega_columns_hydrostatic(
                        state.u.data, None if state.v is None else state.v.data,
                        state.p_s.data, grid, sigma_coord, ncol, nlev,
                        voronoi=True, full_continuity=True)
                if _omega is None:
                    raise ValueError(
                        "convection='tiedtke' needs the resolved pressure "
                        "velocity, which this bridge diagnoses only on the "
                        "cubed-sphere, lat-lon and MPAS grids")
                _z_full, _ = compute_heights_from_sigma(
                    T_col, p_half_col, q_v_col)
                conv_out, prog_new_profile = conv_fn(
                    T_col, q_v_col, p_full_col, p_half_col, u_col, v_col, dt,
                    geopotential=constants.g * _z_full,
                    omega=_omega.astype(_state_dtype),
                    dq_v_dt_dyn=phys_state.dyn_tendency_qv.reshape(ncol, nlev),
                    dq_v_dt_pbl=phys_state.turb_tendency_qv.reshape(ncol, nlev),
                    surface_moisture_flux=phys_state.evap_sfc.reshape(ncol),
                    land_frac=land_fraction_for_columns(grid, ncol, scheme_config),
                    icon_koe=icon_koe,
                    koe_config=koe_config,
                    sigma=jnp.broadcast_to(
                        sigma_coord.sigma_full, (ncol, nlev)).astype(_state_dtype),
                )
                conv_prog_out = prog_new_profile
            elif scheme_name == "emanuel":
                # Emanuel: CONVECT FU/FV (read only with enable_cmt), no
                # ZM/Tiedtke-specific kwargs.
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                    u=u_col, v=v_col,
                )
                conv_prog_out = prog_new_profile
            elif is_cmt_capable:
                # Tiedtke also consumes moisture_convergence; ZM does
                # not (its signature lacks the kwarg).
                if is_mc_consumer:
                    conv_out, prog_new_profile = conv_fn(
                        T=T_col, q_v=q_v_col,
                        p_full=p_full_col, p_half=p_half_col,
                        u=u_col, v=v_col,
                        conv_prog_profile=prog_in,
                        dt=dt, config=scheme_config,
                        moisture_convergence=mc_col,
                    )
                else:
                    # Zhang-McFarlane (CAM6): land fraction selects the
                    # c0 autoconversion coefficient; the carried cloud
                    # fraction feeds the rain-evaporation (1 - cldfrc); the
                    # carried PBL height (CAM pbuf pblh, written by the
                    # previous step's turbulence) bounds the launch-level
                    # search (convect_deep.F90:266 -> zm_conv.F90:738-741);
                    # the carried CAM6 convtran1 tracers are transported
                    # (zm_conv_intr.F90:829-846).
                    _cf = (phys_state.cloud_fraction
                           if phys_state is not None
                           and getattr(phys_state, "cloud_fraction", None) is not None
                           else None)
                    _pblh = (phys_state.pblh
                             if phys_state is not None
                             and getattr(phys_state, "pblh", None) is not None
                             else None)
                    if carried_cover_config is not None:
                        # CAM: pbuf CLD of the step before, min(max(ALST, AIST)
                        # + deepcu, 1) (clubb_intr.F90:2492-2586); the carried
                        # mass flux and in-cloud water are still that step's.
                        _cf = jnp.minimum(
                            jnp.maximum(jnp.clip(_cf.reshape(ncol, nlev), 0.0, 1.0),
                                        phys_state.ice_cloud_fraction.reshape(ncol, nlev))
                            + cam6_deep_convective_fraction(
                                phys_state.conv_mass_flux_up.reshape(ncol, nlev + 1),
                                phys_state.conv_icwmr.reshape(ncol, nlev),
                                carried_cover_config), 1.0)
                    conv_out, prog_new_profile = conv_fn(
                        T=T_col, q_v=q_v_col,
                        p_full=p_full_col, p_half=p_half_col,
                        u=u_col, v=v_col,
                        conv_prog_profile=prog_in,
                        dt=dt, config=scheme_config,
                        land_frac=land_fraction_for_columns(grid, ncol, scheme_config),
                        cld_frac=None if _cf is None else _cf.reshape(ncol, nlev),
                        pblh=None if _pblh is None else _pblh.reshape(ncol),
                        pref_edge=sigma_coord.pressure_at_half(
                            jnp.asarray(constants.p_ref, dtype=T_col.dtype)),
                        tracers=_convtran1_columns(state.tracers, ncol, nlev),
                        height_form=height_form,
                    )
                conv_prog_out = prog_new_profile
            elif is_w_grid_consumer:
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    w_grid=w_grid_col,
                    u=u_col, v=v_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                )
                conv_prog_out = prog_new_profile
            else:
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                )
                conv_prog_out = prog_new_profile
            dT_dt = conv_out.dT_dt.reshape(shape_3d)
        elif is_simple_mc_consumer:
            # Kuo: simple leaf that consumes the large-scale moisture
            # convergence as its source, plus the resolved ``w_grid`` for
            # the oracle's ``w_lcl>0`` gate (None with a convergence →
            # Kuo raises).  ``mc_col`` is None on single-column grids → Kuo
            # is quiescent (correct).
            conv_out = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=scheme_config,
                moisture_convergence=mc_col,
                w_grid=w_grid_col,
            )
            dT_dt = conv_out.dT_dt.reshape(shape_3d)
        else:
            conv_out = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=scheme_config,
            )
            dT_dt = conv_out.dT_dt.reshape(shape_3d)

        # Derive dim metadata from the input state so the returned
        # Field metadata matches the underlying grid (cubed-sphere
        # ("face","x","y",...), lat-lon ("lat","lon",...), or MPAS
        # ("nCells",...)).  Hardcoding "face","x","y" produced wrong
        # dim labels on lat-lon and MPAS runs.
        dims_3d = state.T.dims
        dims_2d = state.p_s.dims

        # Propagate tracer tendencies from convection backend.
        # Convective detrained condensate (``dq_c_conv_dt``) feeds the
        # cloud-water tracer; the dynamical core's tracer registry
        # picks it up by name (``q_c``) and applies it alongside the
        # microphysics tendency on the next step. Models without a
        # ``q_c`` tracer simply ignore the entry.
        # NOTE (TOA-drift fix): for an ADJUSTMENT scheme (sbm/dca/kuo,
        # ``detrains_to_cloud=False``) this column-net drying is convective
        # PRECIPITATION, not lingering cloud water — routing it to q_c is what
        # overwhelmed microphysics and drove the coupled cold drift.  The
        # ``PhysicsPipeline`` (coupled production) path precipitates it
        # directly, and so does this bridge since #2855 (``_adj_precip``).
        tracer_tends = None
        _precip_conv = None
        _precip_conv_frozen = None
        if conv_fn is not None:
            dq_v_dt = conv_out.dq_v_dt.reshape(shape_3d)
            dq_c_conv_dt = conv_out.dq_c_conv_dt.reshape(shape_3d)
            # IFS CLOUDSC takes the raw detrainment (PLUDE/PLUDELI/PSNDE)
            # itself; nothing of it is booked into the host species here.
            _cloudsc_pub = None
            if defer_to_cloudsc:
                _cloudsc_pub = getattr(conv_out, "ifs_cloudsc_conv", None)
                if _cloudsc_pub is None:
                    raise ValueError(
                        "defer_to_cloudsc (microphysics='ifs_cloudsc') needs "
                        "the faithful IFS convection's raw CUMASTRN fields "
                        "(convection='bechtold' with use_ifs_ascent=True and ifs_variant='openifs'); "
                        f"scheme {scheme_name!r} publishes none")
                dq_c_conv_dt = jnp.zeros_like(dq_c_conv_dt)
            # #929 in-updraft rain split: mass-flux schemes (bechtold/tiedtke)
            # emit an in-updraft RAIN source ``dq_r_conv_dt`` (the fraction of
            # detrained condensate diverted to precipitation by
            # ``precip_efficiency``) alongside the anvil-cloud source
            # ``dq_c_conv_dt``.  The unified PhysicsPipeline column-integrates
            # dq_r into same-step surface precip; this standalone bridge has no
            # surface-precip accumulator of its own, so by default we CONSERVE it in
            # the column: route it to the ``q_r`` rain tracer when the state has one
            # (microphysics sediments it -- and re-evaporates it at grid-mean RH;
            # ``config.rain_to_surface`` instead emits it as the ``precip`` field the
            # combined-physics accumulator sums, the IFS convention)
            # (microphysics sediments
            # it), else fold it back into ``q_c`` so total convective condensate
            # (dq_c + dq_r) is preserved — byte-identical to the pre-split
            # all-condensate-to-cloud routing.  SIGN: ``dq_r_conv_dt >= 0`` is a
            # condensate SOURCE, the SAME sign as ``dq_c_conv_dt``.  Schemes with
            # no rain split emit ``None`` -> no-op (byte-identical).
            _dq_r_conv = conv_out.dq_r_conv_dt
            _has_qr = state.tracers is not None and "q_r" in state.tracers
            # Static Python bool (closure constant): rain_to_surface routes the
            # survivor rain out of the column as surface precip below instead
            # of into q_r / q_c.
            _to_sfc = bool(getattr(convection_config, "rain_to_surface", False))
            # A NET precipitation-flux divergence (CAM ZM) is signed per layer:
            # booking it into q_r/q_c would create condensate sinks in layers
            # holding none.  Its column integral IS the surface rain, so it
            # takes the surface route regardless of ``rain_to_surface``.
            _to_sfc = _to_sfc or rain_is_net_flux
            # #2855: an ADJUSTMENT scheme's (sbm/dca/kuo) column drying is
            # convective PRECIPITATION (the PhysicsPipeline convention), not
            # cloud water.  Booked into q_c it never left the column with
            # microphysics='none' (MPAS ico5 gray deck: ~18 kg/m2 condensate
            # by day 20).  It now leaves as surface precip (published below);
            # q_c receives nothing.
            _adj_precip = not _tr.detrains_to_cloud
            if _adj_precip:
                if _dq_r_conv is not None:
                    raise ValueError(
                        f"adjustment convection {scheme_name!r} emitted a "
                        "rain split (dq_r_conv_dt); only mass-flux schemes do")
                dq_c_conv_dt = jnp.zeros_like(dq_c_conv_dt)
            if _dq_r_conv is not None and not _has_qr and not _to_sfc:
                dq_c_conv_dt = dq_c_conv_dt + _dq_r_conv.reshape(shape_3d)
            # CAM6: ZM's own physics_update carries no cloud water; the CLUBB
            # host books dlf per macmic sub-step into CLDLIQ and CLDICE
            # (clubb_intr.F90:2345-2386), so it leaves here as a hand-off, not
            # a tendency.  The booking writes q_c, q_i, N_c and N_i; a state
            # missing one would silently lose part of it, so refuse.
            _defer = defer_detrainment
            if _defer:
                _missing = [n for n in ("q_c", "q_i", "N_c", "N_i")
                            if state.tracers is None or n not in state.tracers]
                if _missing:
                    raise ValueError(
                        "defer_detrainment (ZM + CLUBB macmic on the MPAS "
                        "lane) books ZM's detrained condensate into q_c, q_i, "
                        f"N_c and N_i; the state lacks {_missing}. Carry them "
                        "(e.g. MG2 microphysics) or run cld_macmic_num_steps=1.")
            if _defer:
                _dlf_pub = dq_c_conv_dt.reshape(ncol, nlev)
                dq_c_conv_dt = jnp.zeros_like(dq_c_conv_dt)
            tracer_tends = {
                "q_v": Field(
                    data=dq_v_dt, name="dq_v_dt_conv",
                    dims=dims_3d, units="kg/kg/s",
                ),
                "q_c": Field(
                    data=dq_c_conv_dt, name="dq_c_conv_dt",
                    dims=dims_3d, units="kg/kg/s",
                ),
            }
            if _dq_r_conv is not None and _has_qr and not _to_sfc:
                tracer_tends["q_r"] = Field(
                    data=_dq_r_conv.reshape(shape_3d), name="dq_r_conv_dt",
                    dims=dims_3d, units="kg/kg/s",
                )
            # Detrained precipitation (IFS PSNDE) goes to the rain and snow
            # species, never to the surface or to cloud water (user
            # 2026-10-28, S1''/R12); no species to take it -> refuse.
            for _nm, _detr in (("q_r", getattr(conv_out, "dq_r_detr_dt", None)),
                               (detrained_snow_species,
                                getattr(conv_out, "dq_s_detr_dt", None)),
                               ("q_i", getattr(conv_out, "dq_i_conv_dt", None))):
                if _detr is None or defer_to_cloudsc:
                    continue
                if state.tracers is None or _nm not in state.tracers:
                    raise ValueError(
                        f"convection detrains condensate into {_nm} (IFS "
                        f"PSNDE / WRF Tiedtke ice) but the state carries no "
                        f"{_nm} tracer")
                _d = _detr.reshape(shape_3d)
                if _nm in tracer_tends:
                    tracer_tends[_nm] = tracer_tends[_nm].replace(
                        data=tracer_tends[_nm].data + _d)
                else:
                    tracer_tends[_nm] = Field(
                        data=_d, name=f"d{_nm}_detr_dt", dims=dims_3d,
                        units="kg/kg/s")
            # Convective transport of carried tracers (ZM convtran): signed,
            # column-conserving, ADDED to any other tendency of that tracer.
            for _nm, _dtr in (getattr(conv_out, "tracer_transport", None) or {}).items():
                _dtr = _dtr.reshape(shape_3d)
                if _nm in tracer_tends:
                    tracer_tends[_nm] = tracer_tends[_nm].replace(
                        data=tracer_tends[_nm].data + _dtr)
                else:
                    tracer_tends[_nm] = Field(
                        data=_dtr, name=f"d{_nm}_dt_convtran", dims=dims_3d,
                        units="1/s")
            # Convective-activity diagnostic for the Slingo-1987-inspired surrogate cumulus
            # cloud fraction on this standalone path: the column-integrated
            # in-updraft RAIN PRODUCTION rate [kg/m^2/s],
            #     P_conv = (1/g) * sum_k max(dq_r_conv, 0) * dp_k,
            # published into the ``PhysicsState.conv_precip`` lag carry
            # (radiation runs before convection in the module chain and
            # reads the previous step's value — the FV pipeline's lagged
            # ``conv_precip`` convention).  DIAGNOSTIC ONLY: the rain MASS
            # still rides the ``q_r`` tracer route above (microphysics
            # sediments it), so total surface precip (``pr``) is NOT
            # double-counted.  Schemes with no rain split (``_dq_r_conv is
            # None``) publish nothing and the carry stays zero — their
            # convective cloud fraction is honestly zero here.
            # SIGN/UNITS: dq_r_conv >= 0 is a condensate source [kg/kg/s];
            # dp = p_half[k+1] - p_half[k] > 0 (p increases downward).
            if _dq_r_conv is not None:
                _p_conv_diag = _convective_surface_precip(
                    _dq_r_conv.reshape(ncol, nlev), p_half_col,
                    rain_is_net_flux)
                if _to_sfc:
                    # Column water removed == this flux (the q_r/q_c hand-off
                    # above is skipped); latent heat already booked by the plume.
                    _precip_conv = Field(
                        data=_p_conv_diag.reshape(shape_2d).astype(_ps_dtype),
                        name="precip_conv", dims=dims_2d, units="kg/m^2/s",
                    )
                    # its frozen part, when the scheme books one (ZM snow;
                    # F29), bounded by the surface flux it belongs to
                    _snow = _convective_surface_snow(conv_out, _p_conv_diag)
                    if _snow is not None:
                        _precip_conv_frozen = Field(
                            data=_snow.reshape(shape_2d).astype(_ps_dtype),
                            name="precip_frozen_conv", dims=dims_2d,
                            units="kg/m^2/s")
                if isinstance(conv_prog_out, dict):
                    conv_prog_out = {**conv_prog_out,
                                     "conv_precip": _p_conv_diag}
                elif conv_prog_out is not None:
                    conv_prog_out = {"conv_prog_profile": conv_prog_out,
                                     "conv_precip": _p_conv_diag}
                else:
                    conv_prog_out = {"conv_precip": _p_conv_diag}
            if _adj_precip:
                # The column-net vapour sink [kg/m^2/s, +down], UNFLOORED so
                # it equals exactly the column water the q_v tendency removes
                # (q_c gets nothing): a net-moistening column (Kuo with
                # divergence) publishes a negative value instead of creating
                # water (vote: codex/author B, GLM A; the PhysicsPipeline's
                # max(.,0) floor does create it).  ENERGY: the condensation
                # heat is already in dT_dt.
                _p_adj = -jnp.sum(
                    dq_v_dt.reshape(ncol, nlev)
                    * (p_half_col[:, 1:] - p_half_col[:, :-1]),
                    axis=-1) / constants.g
                _precip_conv = Field(
                    data=_p_adj.reshape(shape_2d).astype(_ps_dtype),
                    name="precip_conv", dims=dims_2d, units="kg/m^2/s")
                # frozen part within [0, max(P, 0)]: a negative P is not snow
                _snow = _convective_surface_snow(conv_out,
                                                 jnp.maximum(_p_adj, 0.0))
                if _snow is not None:
                    _precip_conv_frozen = Field(
                        data=_snow.reshape(shape_2d).astype(_ps_dtype),
                        name="precip_frozen_conv", dims=dims_2d,
                        units="kg/m^2/s")
            # Publish the TOTAL convective heating [K/s] (ncol, nlev) into the
            # ``PhysicsState.conv_heating`` lag carry: the E3SM/CAM Beres
            # convective gravity-wave source reads it next step (CAM feeds
            # deep-only TTEND_DP; documented departure, see e3sm_cam_gwd).
            _heat = conv_out.dT_dt.reshape(ncol, nlev)
            if isinstance(conv_prog_out, dict):
                conv_prog_out = {**conv_prog_out, "conv_heating": _heat}
            elif conv_prog_out is not None:
                conv_prog_out = {"conv_prog_profile": conv_prog_out,
                                 "conv_heating": _heat}
            else:
                conv_prog_out = {"conv_heating": _heat}
            # CAM6 deep-convective cloud-fraction inputs (clubb_intr deepcu):
            # published into the lagged PhysicsState carry when the scheme
            # exposes them; schemes without an updraft mass flux publish
            # nothing and the carry stays zero (deepcu exactly 0).
            if (conv_out.mass_flux_up is None) != (conv_out.icwmr is None):
                raise ValueError(
                    "ConvectionOutput.mass_flux_up and icwmr must be published "
                    "together (the CAM6 deepcu consumer refuses one without "
                    f"the other); got mass_flux_up={conv_out.mass_flux_up is not None}, "
                    f"icwmr={conv_out.icwmr is not None}.")
            if conv_out.icon_koe_convection is not None:
                conv_prog_out["icon_koe_convection"] = (conv_out.icon_koe_convection,
                                                      conv_out.dq_c_conv_dt)
            if _defer:
                conv_prog_out = {**conv_prog_out, "conv_dlf": _dlf_pub}
            if _cloudsc_pub is not None:
                conv_prog_out = {**conv_prog_out, "ifs_cloudsc_conv": _cloudsc_pub}
            if conv_out.mass_flux_up is not None:
                _mf_pub = {
                    "conv_mass_flux_up":
                        conv_out.mass_flux_up.reshape(ncol, nlev + 1),
                    "conv_icwmr": conv_out.icwmr.reshape(ncol, nlev),
                }
                if isinstance(conv_prog_out, dict):
                    conv_prog_out = {**conv_prog_out, **_mf_pub}
                elif conv_prog_out is not None:
                    conv_prog_out = {"conv_prog_profile": conv_prog_out,
                                     **_mf_pub}
                else:
                    conv_prog_out = _mf_pub

        # Convective momentum transport (CMT): use the scheme's optional
        # ``du_dt_conv``/``dv_dt_conv`` when present (Zhang-McFarlane,
        # Tiedtke, Bechtold, and Emanuel with enable_cmt).  Schemes that do
        # not produce CMT (the existing five plus Kain-Fritsch, and Emanuel
        # with enable_cmt off) leave these as
        # ``None`` and the bridge zero-fills.  On MPAS where the
        # prognostic ``u`` lives on edges and ``state.v is None`` we
        # do not return a ``dv_dt`` Field — the orchestrator's
        # ``has_v = state.v is not None`` gate handles it.  ``du_dt``
        # is shaped to match the wind grid (edges on MPAS, cells
        # elsewhere), zeroed since CMT was disabled by the column-
        # extraction step above.
        u_target_shape = state.u.data.shape
        if (conv_fn is not None and conv_out.du_dt_conv is not None
                and (state.v is not None or not hasattr(grid, "cellsOnEdge")
                     or bool(getattr(convection_config, "mpas_cmt", False)))):
            if state.v is None and hasattr(grid, "cellsOnEdge"):
                # MPAS: project the cell-centred (du, dv) onto the edge
                # normals (the turbulence bridge's projection, shared).

                _dv_conv = (conv_out.dv_dt_conv if conv_out.dv_dt_conv is not None
                            else jnp.zeros_like(conv_out.du_dt_conv))
                du_dt = cell_vector_to_edge_normal(
                    conv_out.du_dt_conv.reshape(ncol, nlev),
                    _dv_conv.reshape(ncol, nlev), grid,
                    dp_cell=p_half_col[:, 1:] - p_half_col[:, :-1],
                ).astype(_state_dtype)
            else:
                # A shape mismatch here is a wiring defect: raise, never zero.
                du_dt = conv_out.du_dt_conv.reshape(u_target_shape)
        else:
            du_dt = jnp.zeros(u_target_shape, dtype=_state_dtype)
        dv_dt_field = None
        if state.v is not None:
            v_target_shape = state.v.data.shape
            if conv_fn is not None and conv_out.dv_dt_conv is not None:
                dv_dt = conv_out.dv_dt_conv.reshape(v_target_shape)
            else:
                dv_dt = jnp.zeros(v_target_shape, dtype=_state_dtype)
            dv_dt_field = Field(
                data=dv_dt, name="dv_dt_conv",
                dims=state.v.dims, units="m/s^2",
            )

        diagnostics = (conv_out.lightning_diagnostics(
            lpi=scheme_config.icon_lpi, lfd=scheme_config.icon_lfd) if icon else None)
        tendencies = HydrostaticTendencies(
            du_dt=Field(
                data=du_dt, name="du_dt_conv",
                dims=state.u.dims, units="m/s^2",
            ),
            dv_dt=dv_dt_field,
            dT_dt=Field(
                data=dT_dt, name="dT_dt_conv",
                dims=dims_3d, units="K/s",
            ),
            dp_s_dt=Field(
                data=jnp.zeros(shape_2d, dtype=_ps_dtype), name="dp_s_dt_conv",
                dims=dims_2d, units="Pa/s",
            ),
            dphis_dt=Field(
                data=jnp.zeros(shape_2d, dtype=_ps_dtype), name="dphis_dt_conv",
                dims=dims_2d, units="m^2/s^3",
            ),
            tracer_tendencies=tracer_tends,
            precip=_precip_conv,
            precip_frozen=_precip_conv_frozen,
            # the same flux under its own name: the lean MPAS loop publishes
            # it as CMOR prc after the modules' precip are summed
            precip_conv_sfc=_precip_conv,
            **{
                name: Field(data=value.reshape(state.p_s.data.shape), name=name,
                            dims=state.p_s.dims,
                            units=CONVECTIVE_DIAGNOSTIC_UNITS[name])
                for name, value in (diagnostics or {}).items()
            },
        )
        return tendencies, conv_prog_out

    def reset_state():
        pass

    physics_fn.reset_state = reset_state
    # combined.py routes ``forcing`` only to modules that ask for it.
    physics_fn._wants_forcing = True

    return physics_fn


# ===========================================================================
# Non-hydrostatic Compressible Euler
# ===========================================================================

def _make_nonhydrostatic_convection(
    convection_config: ConvectionConfig,
    dt: float,
) -> Callable:
    """Create convection physics_fn for CompressibleEulerModel.

    Signature: (state, grid, height_coord, terrain_metric, phys_state=None)
               -> (NonHydrostaticTendencies, conv_prog_profile_new | None)

    When *phys_state* is passed, the convective prognostic profile is
    read from ``phys_state.conv_prog_profile`` (shape ``(ncol, nlev)``)
    and the updated profile is returned as the second element of the
    result tuple.  See the hydrostatic bridge for the slice/pack
    convention for scalar-carrying schemes.
    """
    scheme_name, conv_fn, scheme_config = _get_convection_fn(convection_config)
    if scheme_name == "tiedtke":
        raise ValueError(
            "convection='tiedtke' (WRF port) is wired on the hydrostatic "
            "bridge, the coupler physics pipeline and the SCM only; "
            "the non-hydrostatic lane does not supply its inputs (omega, dynamics and "
            "boundary-layer moisture tendencies, surface water flux)")
    # Static plumbing traits — single source of truth shared across the
    # bridge factories and the unified driver pipeline.
    _tr = convection_scheme_traits(scheme_name)
    is_scalar_prognostic = _tr.is_scalar_prognostic
    is_profile_prognostic = _tr.is_profile_prognostic
    is_cmt_capable = _tr.is_cmt_capable
    is_w_grid_consumer = _tr.is_w_grid_consumer
    # Only the opt-in WRF KF-Eta variant reads winds (TIMEC, shear); the smooth
    # KF default keeps main's inputs (no winds) bit for bit.
    kf_wrf_winds = (scheme_name == "kain_fritsch"
                    and scheme_config.variant == "wrf_kfeta")
    is_stochastic = _tr.is_stochastic
    is_mc_consumer = _tr.is_mc_consumer
    is_simple_mc_consumer = _tr.is_simple_mc_consumer
    needs_prng = is_stochastic and getattr(
        scheme_config, "enable_stochastic", False
    )
    prog_key = None
    prog_init = None
    if is_scalar_prognostic:
        if scheme_name == "mass_flux":
            prog_key, prog_init = "M_c", scheme_config.M_c_init
        else:  # edmf
            prog_key, prog_init = "a_u", scheme_config.a_u_init

    def physics_fn(
        state: NonHydrostaticState,
        grid: CubedSphereGrid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
        phys_state=None,
    ) -> NonHydrostaticTendencies:
        theta_p = state.theta_prime.data   # (6, n, n, nlev)
        rho_p = state.rho_prime.data       # (6, n, n, nlev)
        tracers = state.tracers.data       # (6, n, n, nlev, n_tracers)

        # Reference profiles
        theta_0 = height_coord.theta_ref
        rho_0 = height_coord.rho_ref

        # Total fields
        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p,
            rho_0 + rho_p,
        )

        # Temperature and pressure
        p = pressure_from_eos(rho_total, theta_total)
        exner = (p / constants.p_ref) ** constants.kappa
        T = theta_total * exner

        nlev = height_coord.n_levels
        shape_3d = theta_p.shape
        shape_w = state.w.data.shape
        shape_2d = state.phis.data.shape
        n_tracers = tracers.shape[-1] if tracers.ndim >= 5 else 0

        # Interface pressure from evolving column state (not fixed reference).
        p_half = reconstruct_half_level_pressure_hydrostatic(
            p_full=p,
            rho_full=rho_total,
            z_half=terrain_metric.z_half_3d,
        )

        # Reshape to columns
        ncol = shape_2d[0] * shape_2d[1] * shape_2d[2]
        T_col = T.reshape(ncol, nlev)
        p_full_col = p.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)

        # Pin defaulted allocations to the state precision so x64 zeros
        # do not silently flow into the column physics path.
        _state_dtype = T.dtype
        _phis_dtype = state.phis.data.dtype
        # Extract q_v from tracers if available
        if n_tracers > 0:
            q_v_col = tracers[..., 0].reshape(ncol, nlev)
        else:
            q_v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)

        dims_3d = ("face", "x", "y", "level")
        dims_w = ("face", "x", "y", "level_half")
        dims_2d = ("face", "x", "y")
        dims_tr = ("face", "x", "y", "level", "tracer")

        if conv_fn is None:
            return NonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_conv", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_conv", dims=dims_3d, units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_conv", dims=dims_w, units="m/s^2"),
                dtheta_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dtheta_prime_dt_conv", dims=dims_3d, units="K/s"),
                drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_conv", dims=dims_3d, units="kg/m^3/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_conv", dims=dims_2d, units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(tracers), name="dtracers_dt_conv", dims=dims_tr, units="1/s"),
            )

        # Wind columns for CMT-capable schemes.
        if is_cmt_capable or kf_wrf_winds:
            u_col = state.u.data.reshape(ncol, nlev)
            v_col = state.v.data.reshape(ncol, nlev)
        else:
            u_col = None
            v_col = None

        # Grid-scale w for w-consuming schemes (KF trigger; Kuo's
        # ``w_lcl>0`` activation gate).  ``state.w`` lives at half levels
        # — interpolate to full-level centers.  Non-hydrostatic always
        # has a real prognostic ``w``, so Kuo uses it directly (faithful
        # to the oracle's independent-``w`` gate).
        if is_w_grid_consumer or is_simple_mc_consumer:
            w_data = state.w.data.reshape(ncol, nlev + 1)
            w_grid_col = 0.5 * (w_data[:, :-1] + w_data[:, 1:])
        else:
            w_grid_col = None

        # Moisture convergence for Tiedtke / Bechtold.  Non-hydrostatic
        # state stores tracers as a (face, n, n, nlev, n_tracers) array
        # with q_v at slot 0; reuse the cubed-sphere FV-flux-divergence
        # operator on slot 0.  When the scheme runs but tracers don't
        # carry q_v we pass ``None`` so the leaf engages its built-in
        # saturation-deficit proxy (Tiedtke gates the proxy on
        # ``moisture_convergence is None`` — zero-filling bypassed it).
        if (is_mc_consumer or is_simple_mc_consumer) and n_tracers > 0:
            _compute_mc = compute_moisture_convergence
            _qv_grid_full = tracers[..., 0]   # (face, n, n, nlev)
            mc_col = _compute_mc(
                _qv_grid_full, state.u.data, state.v.data, grid,
            )
        else:
            mc_col = None

        conv_prog_out = None
        if is_scalar_prognostic:
            if phys_state is not None and (
                phys_state.conv_prog_profile.shape == (ncol, nlev)
            ):
                prog_in = phys_state.conv_prog_profile[:, -1]
            else:
                prog_in = jnp.full(ncol, prog_init, dtype=_state_dtype)

            conv_out, prog_new = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                **{prog_key: prog_in},
                dt=dt, config=scheme_config,
            )
            conv_prog_out = jnp.zeros(
                (ncol, nlev), dtype=_state_dtype
            ).at[:, -1].set(prog_new)
        elif is_profile_prognostic:
            if phys_state is not None and (
                phys_state.conv_prog_profile.shape == (ncol, nlev)
            ):
                prog_in = phys_state.conv_prog_profile
            else:
                prog_in = jnp.zeros((ncol, nlev), dtype=_state_dtype)

            if is_stochastic:
                if phys_state is not None and (
                    phys_state.conv_stoch_state.shape == (ncol,)
                ):
                    stoch_in = phys_state.conv_stoch_state
                else:
                    stoch_in = jnp.zeros((ncol,), dtype=_state_dtype)
                # Mirror the hydrostatic bridge: derive a Bechtold
                # sub-key from the master phys_state PRNG key, and only
                # advance the master when stochasticity is enabled.
                if needs_prng and phys_state is not None and hasattr(
                    phys_state, "prng_key"
                ):
                    bechtold_key, master_key_new = jax.random.split(
                        phys_state.prng_key, 2,
                    )
                    bechtold_key = jax.random.fold_in(
                        bechtold_key, 0xBEC4,  # coeff-ok: PRNG fold-in key
                    )
                else:
                    bechtold_key = None
                    master_key_new = None
                # RCAPQADV dynamics-tendency inputs (PTENTA/PTENQA analog):
                # read the process-split / SCM-forcing tendencies a driver
                # stashed in PhysicsState before this call.  The leaf builds
                # the ZCAPE2/ZDQCV correction ONLY when both are present; with
                # the flag on but the carry absent it would be silently inert,
                # so guard at TRACE time on the STATIC config value (mirrors
                # the coupler pipeline's guard; ``use_ifs_cape_qadv`` is a
                # Python bool on scheme_config, not a traced array).
                _dyn_T = (getattr(phys_state, "dyn_tendency_T", None)
                          if phys_state is not None else None)
                _dyn_qv = (getattr(phys_state, "dyn_tendency_qv", None)
                           if phys_state is not None else None)
                if getattr(scheme_config, "use_ifs_cape_qadv", False) and (
                    _dyn_T is None or _dyn_qv is None
                ):
                    raise ValueError(
                        "use_ifs_cape_qadv=True but PhysicsState carries no "
                        "dyn_tendency_T/dyn_tendency_qv: the RCAPQADV CAPE "
                        "correction has no dynamics tendencies to use and "
                        "would be silently inert.  Populate the dynamics "
                        "tendencies before the convection call, together with "
                        "the POST-dynamics state (the leaf forms its reference "
                        "environment as state - dyn_tendency*dt)"
                        ", or keep the flag False."
                    )
                # Reshape a supplied (ncol, nlev) carry to the leaf's column
                # layout; None passes through (leaf leaves qadv inert).  omega
                # is not carried (SCM/process-split have no resolved 500 hPa
                # vertical velocity) — the leaf's resolved-ascent OR-gate is
                # then off, faithful where |omega| << 100 Pa/s.
                _dyn_T_col = (None if _dyn_T is None
                              else _dyn_T.reshape(ncol, nlev))
                _dyn_qv_col = (None if _dyn_qv is None
                               else _dyn_qv.reshape(ncol, nlev))
                _land_frac = land_fraction_for_columns(grid, ncol, scheme_config)
                conv_out, prog_new_profile, stoch_new = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    u=u_col, v=v_col,
                    conv_prog_profile=prog_in,
                    conv_stoch_state=stoch_in,
                    prng_key=bechtold_key,
                    dt=dt, config=scheme_config,
                    moisture_convergence=mc_col,
                    dT_dt_dyn=_dyn_T_col,
                    dq_dt_dyn=_dyn_qv_col,
                    land_frac=_land_frac,
                    # GLOBAL column ids for the decomposition-invariant
                    # per-column draw (a lat-band SPMD shard's carry chunk
                    # holds its own global ids); None => leaf arange.
                    col_index=(getattr(phys_state, "col_index", None)
                               if phys_state is not None else None),
                )
                conv_prog_out = {
                    "conv_prog_profile": prog_new_profile,
                    "conv_stoch_state": stoch_new,
                }
                if master_key_new is not None:
                    conv_prog_out["prng_key"] = master_key_new
            elif scheme_name == "emanuel":
                # Emanuel: CONVECT FU/FV (read only with enable_cmt), no
                # ZM/Tiedtke-specific kwargs.
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                    u=u_col, v=v_col,
                )
                conv_prog_out = prog_new_profile
            elif is_cmt_capable:
                if is_mc_consumer:
                    conv_out, prog_new_profile = conv_fn(
                        T=T_col, q_v=q_v_col,
                        p_full=p_full_col, p_half=p_half_col,
                        u=u_col, v=v_col,
                        conv_prog_profile=prog_in,
                        dt=dt, config=scheme_config,
                        moisture_convergence=mc_col,
                    )
                else:
                    # Zhang-McFarlane (CAM6): land fraction selects the
                    # c0 autoconversion coefficient; the carried cloud
                    # fraction feeds the rain-evaporation (1 - cldfrc); the
                    # carried PBL height bounds the launch-level search
                    # (convect_deep.F90:266 -> zm_conv.F90:738-741).
                    _cf = (phys_state.cloud_fraction
                           if phys_state is not None
                           and getattr(phys_state, "cloud_fraction", None) is not None
                           else None)
                    _pblh = (phys_state.pblh
                             if phys_state is not None
                             and getattr(phys_state, "pblh", None) is not None
                             else None)
                    conv_out, prog_new_profile = conv_fn(
                        T=T_col, q_v=q_v_col,
                        p_full=p_full_col, p_half=p_half_col,
                        u=u_col, v=v_col,
                        conv_prog_profile=prog_in,
                        dt=dt, config=scheme_config,
                        land_frac=land_fraction_for_columns(grid, ncol, scheme_config),
                        cld_frac=None if _cf is None else _cf.reshape(ncol, nlev),
                        pblh=None if _pblh is None else _pblh.reshape(ncol),
                    )
                conv_prog_out = prog_new_profile
            elif is_w_grid_consumer:
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    w_grid=w_grid_col,
                    u=u_col, v=v_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                )
                conv_prog_out = prog_new_profile
            else:
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                )
                conv_prog_out = prog_new_profile
        elif is_simple_mc_consumer:
            conv_out = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=scheme_config,
                moisture_convergence=mc_col,
                w_grid=w_grid_col,
            )
        else:
            conv_out = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=scheme_config,
            )

        # Convert dT/dt -> dtheta'/dt using local Exner (T = theta * exner)
        dT_dt = conv_out.dT_dt.reshape(shape_3d)
        dtheta_prime_dt = dT_dt / jnp.clip(exner, 1e-6, None)

        # Tracer tendencies. The non-hydrostatic state's tracer ordering
        # is documented on ``NonHydrostaticState`` in
        # ``state.py``:
        #   moist runs → tracers[..., 0] = q_vapor,
        #                tracers[..., 1] = q_cloud,
        #                tracers[..., 2] = q_rain.
        # Slot 0 (``q_v``) carries the convection vapor tendency; slot
        # 1 (``q_c``) carries the convective detrained-condensate
        # source so that microphysics processes it through
        # autoconversion / sedimentation / evaporation rather than the
        # previous instant-fall assumption (Option C). Models with
        # ``n_tracers < 2`` (dry or vapor-only runs) silently omit the
        # ``q_c`` write — there is no slot to receive it.
        # #929: a mass-flux rain-SPLITTING scheme (bechtold/tiedtke with
        # precip_efficiency>0) emits a separate in-updraft RAIN source
        # ``dq_r_conv_dt`` that MUST be booked — bechtold's dq_v is NOT
        # -(dq_c+dq_r) pointwise (separate compensating-subsidence + rain-evap
        # terms), so silently dropping dq_r here would leak column water.  A
        # condensate-less state (n_tracers < 2) has no q_c/q_r slot to receive
        # it -> unsupported config; raise LOUDLY (static Python on n_tracers +
        # dq_r-is-None; no silent coerce, no invented re-evaporation).  Only
        # fires when dq_r is present (sbm/dca/kuo emit None -> no raise).
        if _tr.rain_is_net_flux and conv_out.dq_r_conv_dt is not None:
            raise ValueError(
                f"convection scheme '{scheme_name}' emits a signed NET rain-flux "
                "divergence (dq_r_conv_dt) that must be column-integrated to "
                "surface precipitation; the non-hydrostatic bridge has no "
                "surface-precip sink and booking it per layer into a tracer "
                "would create condensate sinks in layers holding none. Use the "
                "hydrostatic bridge or the unified PhysicsPipeline."
            )
        if conv_out.dq_r_conv_dt is not None and n_tracers < 2:
            raise ValueError(
                "convection emitted a rain-split source (dq_r_conv_dt) but the "
                f"non-hydro state has no condensate tracer (n_tracers={n_tracers} < 2) "
                "to receive it; a mass-flux rain-splitting scheme "
                "(bechtold/tiedtke, precip_efficiency>0) needs at least a q_c "
                "tracer. Set precip_efficiency=0 or add a condensate tracer."
            )
        dtracers = jnp.zeros_like(tracers)
        if n_tracers > 0:
            dq_v_dt = conv_out.dq_v_dt.reshape(shape_3d)
            dtracers = dtracers.at[..., 0].set(dq_v_dt)
        if n_tracers > 1:
            # See the hydrostatic-bridge TOA-drift note: an adjustment scheme's
            # (sbm/dca/kuo) convective drying is precipitation, not cloud water;
            # the PhysicsPipeline path precipitates it directly.  This bridge
            # retains the q_c route (no surface-precip accumulator here — an
            # AMIP/idealized follow-up).
            dq_c_conv_dt = conv_out.dq_c_conv_dt.reshape(shape_3d)
            # #929 in-updraft rain split: mass-flux schemes (bechtold/tiedtke)
            # also emit an in-updraft RAIN source ``dq_r_conv_dt``.  Slot 2 is
            # q_rain (state.py tracer ordering), so route the rain there when it
            # exists (microphysics sediments it — matches the unified pipeline's
            # precip routing); otherwise fold it into q_c (slot 1) so total
            # convective condensate (dq_c + dq_r) is CONSERVED, not dropped.
            # SIGN: ``dq_r_conv_dt >= 0`` is a condensate SOURCE, same sign as
            # ``dq_c_conv_dt``.  Schemes with no rain split emit ``None`` ->
            # no-op (byte-identical).
            _dq_r_conv = conv_out.dq_r_conv_dt
            if _dq_r_conv is not None:
                _dq_r_conv = _dq_r_conv.reshape(shape_3d)
                if n_tracers > 2:
                    dtracers = dtracers.at[..., 2].set(_dq_r_conv)
                else:
                    dq_c_conv_dt = dq_c_conv_dt + _dq_r_conv
            dtracers = dtracers.at[..., 1].set(dq_c_conv_dt)

        # CMT plumbing — see hydrostatic bridge for rationale.
        if conv_out.du_dt_conv is not None:
            du_dt_data = conv_out.du_dt_conv.reshape(shape_3d)
        else:
            du_dt_data = jnp.zeros(shape_3d, dtype=_state_dtype)
        if conv_out.dv_dt_conv is not None:
            dv_dt_data = conv_out.dv_dt_conv.reshape(shape_3d)
        else:
            dv_dt_data = jnp.zeros(shape_3d, dtype=_state_dtype)

        tendencies = NonHydrostaticTendencies(
            du_dt=Field(data=du_dt_data, name="du_dt_conv", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=dv_dt_data, name="dv_dt_conv", dims=dims_3d, units="m/s^2"),
            dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_conv", dims=dims_w, units="m/s^2"),
            dtheta_prime_dt=Field(data=dtheta_prime_dt, name="dtheta_prime_dt_conv", dims=dims_3d, units="K/s"),
            drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_conv", dims=dims_3d, units="kg/m^3/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_conv", dims=dims_2d, units="m^2/s^3"),
            dtracers_dt=Field(data=dtracers, name="dtracers_dt_conv", dims=dims_tr, units="1/s"),
        )
        return tendencies, conv_prog_out

    def reset_state():
        pass

    physics_fn.reset_state = reset_state
    return physics_fn


# ===========================================================================
# Spectral PE
# ===========================================================================

def _make_spectral_pe_convection(
    convection_config: ConvectionConfig,
    dt: float,
    *, icon_koe: bool = False, koe_config=None,
) -> Callable:
    """Create convection physics_fn for SpectralPEModel.

    Signature: (state, grid, sigma_coord, grid_fields=None, phys_state=None)
               -> (SpectralHydrostaticState, conv_prog_profile_new | None)

    When *phys_state* is passed, the convective prognostic profile is
    read from ``phys_state.conv_prog_profile`` (shape ``(ncol, nlev)``)
    and the updated profile is returned as the second element of the
    result tuple.  See the hydrostatic bridge for the slice/pack
    convention.
    """
    scheme_name, conv_fn, scheme_config = _get_convection_fn(convection_config)
    if scheme_name == "tiedtke":
        raise ValueError(
            "convection='tiedtke' (WRF port) is wired on the hydrostatic "
            "bridge, the coupler physics pipeline and the SCM only; "
            "the spectral lane does not supply its inputs (omega, dynamics and "
            "boundary-layer moisture tendencies, surface water flux)")
    # Static plumbing traits — single source of truth shared across the
    # bridge factories and the unified driver pipeline.
    _tr = convection_scheme_traits(scheme_name)
    is_scalar_prognostic = _tr.is_scalar_prognostic
    is_profile_prognostic = _tr.is_profile_prognostic
    is_cmt_capable = _tr.is_cmt_capable
    is_w_grid_consumer = _tr.is_w_grid_consumer
    # Only the opt-in WRF KF-Eta variant reads winds (TIMEC, shear); the smooth
    # KF default keeps main's inputs (no winds) bit for bit.
    kf_wrf_winds = (scheme_name == "kain_fritsch"
                    and scheme_config.variant == "wrf_kfeta")
    is_stochastic = _tr.is_stochastic
    is_mc_consumer = _tr.is_mc_consumer
    is_simple_mc_consumer = _tr.is_simple_mc_consumer
    needs_prng = is_stochastic and getattr(
        scheme_config, "enable_stochastic", False
    )
    prog_key = None
    prog_init = None
    if is_scalar_prognostic:
        if scheme_name == "mass_flux":
            prog_key, prog_init = "M_c", scheme_config.M_c_init
        else:  # edmf
            prog_key, prog_init = "a_u", scheme_config.a_u_init

    def physics_fn(state, grid, sigma_coord, grid_fields=None, phys_state=None,
                   return_sfc_precip=False):
        # 1. Transform spectral state to grid space
        fields = grid_fields
        if fields is None:
            fields = spectral_pe_to_grid(state, grid, sigma_coord)
        T = fields['T']         # (n_lat, n_lon, nlev)
        p_s = fields['p_s']     # (n_lat, n_lon)

        nlev = sigma_coord.n_levels
        n_lat, n_lon = p_s.shape

        # Pressure at full and half levels
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        # Reshape to columns
        ncol = n_lat * n_lon
        T_col = T.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)
        # Pin the column-physics dtype to the gridded state precision so
        # we never silently flow x64 zeros into the column path.
        _state_dtype = T.dtype
        # Extract water vapor if spectral state carries tracers.
        # ``SpectralHydrostaticState.tracers`` is a NamedTuple field
        # (``dict[str, Field] | None``) — no ``hasattr`` duck-typing
        # needed.
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = _qv_data.reshape(ncol, nlev)
        else:
            q_v_col = jnp.zeros((ncol, nlev), dtype=_state_dtype)

        # Spectral PE columns for CMT-capable schemes — feed the actual
        # grid-space wind reconstructed by ``spectral_pe_to_grid`` so
        # the leaf produces meaningful CMT.  The grid→spectral round-trip
        # for the resulting (du_dt_conv, dv_dt_conv) is handled below
        # via :func:`vordiv_from_uv_exact_3d`.
        if is_cmt_capable or kf_wrf_winds:
            u_grid = fields['u'].astype(_state_dtype)   # (n_lat, n_lon, nlev)
            v_grid = fields['v'].astype(_state_dtype)
            u_col = u_grid.reshape(ncol, nlev)
            v_col = v_grid.reshape(ncol, nlev)
        else:
            u_col = None
            v_col = None

        # Spectral PE has no native ``w`` field, but ``spectral_pe_to_grid``
        # already produces the horizontal divergence ``D = ∇·v_h`` per
        # full level — feed that through the standard sigma-coord
        # continuity (``compute_sigma_dot`` + ``compute_pressure_velocity``)
        # to build ``ω`` on the grid, then convert to ``w = -ω/(ρg)``
        # via :func:`._shared.diagnose_grid_w_from_omega`.  This makes
        # the KF trigger respond to dynamically-resolved low-level
        # convergence/divergence (the wedge of model behavior the
        # ``parcel_perturb_T``-only fallback is blind to).
        # Same diagnostic ``w`` also feeds Kuo's ``w_lcl>0`` activation
        # gate (faithful to the oracle's independent ``w``).
        if is_w_grid_consumer or is_simple_mc_consumer:
            _refuse_pure_sigma_w_on_hybrid(sigma_coord)
            div_grid = fields['div'].astype(_state_dtype)   # (n_lat, n_lon, nlev)
            sigma_top = sigma_coord.sigma_half[0]
            # Iter-55: share the cumsum between σ̇ and ``D_total``.
            sigma_dot_grid, _D_total_full = compute_sigma_dot_and_total(
                div_grid, sigma_coord,
            )
            dp_s_dt_grid = -p_s * _D_total_full[..., 0] / (1.0 - sigma_top)
            omega_grid = compute_pressure_velocity(
                sigma_dot_grid, p_s, dp_s_dt_grid, sigma_coord,
            )                                               # (n_lat, n_lon, nlev)
            w_grid_3d = diagnose_grid_w_from_omega(
                omega_grid.reshape(ncol, nlev),
                T_col, p_full_col, q_v_col,
            )                                               # (ncol, nlev)
            w_grid_col = w_grid_3d.astype(_state_dtype)
        else:
            w_grid_col = None

        # Moisture convergence on spectral PE.  Uses the transform
        # pathway in :func:`._shared.compute_moisture_convergence`
        # (GaussianGrid branch): synthesize ``q_v u`` and ``q_v v`` on
        # the grid, take the spectral divergence via
        # :func:`legoesm.grids.gaussian.vordiv_from_uv_3d`, synthesize
        # back, and negate.  When the spectral state has no ``q_v``
        # tracer in ``state.tracers`` we pass ``None`` so the leaf
        # engages its built-in saturation-deficit proxy (Tiedtke gates
        # the proxy on ``moisture_convergence is None`` — zero-filling
        # silently bypassed it).
        if (
            (is_mc_consumer or is_simple_mc_consumer)
            and state.tracers is not None
            and "q_v" in state.tracers
        ):
            _compute_mc = compute_moisture_convergence
            _qv_raw = state.tracers["q_v"]
            _qv_grid = (
                _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            ).astype(_state_dtype)
            u_grid_for_mc = fields['u'].astype(_state_dtype)
            v_grid_for_mc = fields['v'].astype(_state_dtype)
            mc_col = _compute_mc(
                _qv_grid, u_grid_for_mc, v_grid_for_mc, grid,
            ).astype(_state_dtype)
        else:
            mc_col = None

        conv_prog_out = None
        if conv_fn is None:
            dT_dt = jnp.zeros_like(T)
        elif is_scalar_prognostic:
            if phys_state is not None and (
                phys_state.conv_prog_profile.shape == (ncol, nlev)
            ):
                prog_in = phys_state.conv_prog_profile[:, -1]
            else:
                prog_in = jnp.full(ncol, prog_init, dtype=_state_dtype)

            conv_out, prog_new = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                **{prog_key: prog_in},
                dt=dt, config=scheme_config,
            )
            conv_prog_out = jnp.zeros(
                (ncol, nlev), dtype=_state_dtype
            ).at[:, -1].set(prog_new)
            dT_dt = conv_out.dT_dt.reshape(n_lat, n_lon, nlev)
        elif is_profile_prognostic:
            if phys_state is not None and (
                phys_state.conv_prog_profile.shape == (ncol, nlev)
            ):
                prog_in = phys_state.conv_prog_profile
            else:
                prog_in = jnp.zeros((ncol, nlev), dtype=_state_dtype)
            if is_stochastic:
                if phys_state is not None and (
                    phys_state.conv_stoch_state.shape == (ncol,)
                ):
                    stoch_in = phys_state.conv_stoch_state
                else:
                    stoch_in = jnp.zeros((ncol,), dtype=_state_dtype)
                # Mirror the hydrostatic / non-hydrostatic bridges:
                # derive a Bechtold sub-key from the master phys_state
                # PRNG key, and only advance the master when
                # stochasticity is enabled.
                if needs_prng and phys_state is not None and hasattr(
                    phys_state, "prng_key"
                ):
                    bechtold_key, master_key_new = jax.random.split(
                        phys_state.prng_key, 2,
                    )
                    bechtold_key = jax.random.fold_in(
                        bechtold_key, 0xBEC4,  # coeff-ok: PRNG fold-in key
                    )
                else:
                    bechtold_key = None
                    master_key_new = None
                # RCAPQADV dynamics-tendency inputs (PTENTA/PTENQA analog):
                # read the process-split / SCM-forcing tendencies a driver
                # stashed in PhysicsState before this call.  The leaf builds
                # the ZCAPE2/ZDQCV correction ONLY when both are present; with
                # the flag on but the carry absent it would be silently inert,
                # so guard at TRACE time on the STATIC config value (mirrors
                # the coupler pipeline's guard; ``use_ifs_cape_qadv`` is a
                # Python bool on scheme_config, not a traced array).
                _dyn_T = (getattr(phys_state, "dyn_tendency_T", None)
                          if phys_state is not None else None)
                _dyn_qv = (getattr(phys_state, "dyn_tendency_qv", None)
                           if phys_state is not None else None)
                if getattr(scheme_config, "use_ifs_cape_qadv", False) and (
                    _dyn_T is None or _dyn_qv is None
                ):
                    raise ValueError(
                        "use_ifs_cape_qadv=True but PhysicsState carries no "
                        "dyn_tendency_T/dyn_tendency_qv: the RCAPQADV CAPE "
                        "correction has no dynamics tendencies to use and "
                        "would be silently inert.  Populate the dynamics "
                        "tendencies before the convection call, together with "
                        "the POST-dynamics state (the leaf forms its reference "
                        "environment as state - dyn_tendency*dt)"
                        ", or keep the flag False."
                    )
                # Reshape a supplied (ncol, nlev) carry to the leaf's column
                # layout; None passes through (leaf leaves qadv inert).  omega
                # is not carried (SCM/process-split have no resolved 500 hPa
                # vertical velocity) — the leaf's resolved-ascent OR-gate is
                # then off, faithful where |omega| << 100 Pa/s.
                _dyn_T_col = (None if _dyn_T is None
                              else _dyn_T.reshape(ncol, nlev))
                _dyn_qv_col = (None if _dyn_qv is None
                               else _dyn_qv.reshape(ncol, nlev))
                _land_frac = land_fraction_for_columns(grid, ncol, scheme_config)
                conv_out, prog_new_profile, stoch_new = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    u=u_col, v=v_col,
                    conv_prog_profile=prog_in,
                    conv_stoch_state=stoch_in,
                    prng_key=bechtold_key,
                    dt=dt, config=scheme_config,
                    moisture_convergence=mc_col,
                    dT_dt_dyn=_dyn_T_col,
                    dq_dt_dyn=_dyn_qv_col,
                    land_frac=_land_frac,
                    # GLOBAL column ids for the decomposition-invariant
                    # per-column draw (a lat-band SPMD shard's carry chunk
                    # holds its own global ids); None => leaf arange.
                    col_index=(getattr(phys_state, "col_index", None)
                               if phys_state is not None else None),
                    icon_koe=icon_koe,
                    koe_config=koe_config,
                )
                conv_prog_out = {
                    "conv_prog_profile": prog_new_profile,
                    "conv_stoch_state": stoch_new,
                }
                if master_key_new is not None:
                    conv_prog_out["prng_key"] = master_key_new
            elif scheme_name == "emanuel":
                # Emanuel: CONVECT FU/FV (read only with enable_cmt), no
                # ZM/Tiedtke-specific kwargs.
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                    u=u_col, v=v_col,
                )
                conv_prog_out = prog_new_profile
            elif is_cmt_capable:
                # CMT-capable, non-stochastic profile schemes — ZM and
                # Tiedtke (Bechtold is stochastic and caught above).
                # Tiedtke also consumes ``moisture_convergence``; ZM
                # does not (its signature lacks the kwarg).  Mirrors the
                # hydrostatic / nonhydrostatic factory ordering — the
                # earlier flat dispatch dropped through to the catch-all
                # ``else`` and silently passed ``u``/``v`` to leaves
                # whose signature does not accept winds (Emanuel).
                if is_mc_consumer:
                    conv_out, prog_new_profile = conv_fn(
                        T=T_col, q_v=q_v_col,
                        p_full=p_full_col, p_half=p_half_col,
                        u=u_col, v=v_col,
                        conv_prog_profile=prog_in,
                        dt=dt, config=scheme_config,
                        moisture_convergence=mc_col,
                    )
                else:
                    # Zhang-McFarlane (CAM6): land fraction selects the
                    # c0 autoconversion coefficient; the carried cloud
                    # fraction feeds the rain-evaporation (1 - cldfrc); the
                    # carried PBL height bounds the launch-level search
                    # (convect_deep.F90:266 -> zm_conv.F90:738-741).
                    _cf = (phys_state.cloud_fraction
                           if phys_state is not None
                           and getattr(phys_state, "cloud_fraction", None) is not None
                           else None)
                    _pblh = (phys_state.pblh
                             if phys_state is not None
                             and getattr(phys_state, "pblh", None) is not None
                             else None)
                    conv_out, prog_new_profile = conv_fn(
                        T=T_col, q_v=q_v_col,
                        p_full=p_full_col, p_half=p_half_col,
                        u=u_col, v=v_col,
                        conv_prog_profile=prog_in,
                        dt=dt, config=scheme_config,
                        land_frac=land_fraction_for_columns(grid, ncol, scheme_config),
                        cld_frac=None if _cf is None else _cf.reshape(ncol, nlev),
                        pblh=None if _pblh is None else _pblh.reshape(ncol),
                        pref_edge=sigma_coord.pressure_at_half(
                            jnp.asarray(constants.p_ref, dtype=T_col.dtype)),
                        tracers=_convtran1_columns(state.tracers, ncol, nlev),
                    )
                conv_prog_out = prog_new_profile
            elif is_w_grid_consumer:
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    w_grid=w_grid_col,
                    u=u_col, v=v_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                )
                conv_prog_out = prog_new_profile
            else:
                # Profile-prognostic schemes that take neither winds
                # nor MC (none at present: Emanuel has its own branch
                # above since #2266).
                conv_out, prog_new_profile = conv_fn(
                    T=T_col, q_v=q_v_col,
                    p_full=p_full_col, p_half=p_half_col,
                    conv_prog_profile=prog_in,
                    dt=dt, config=scheme_config,
                )
                conv_prog_out = prog_new_profile
            dT_dt = conv_out.dT_dt.reshape(n_lat, n_lon, nlev)
        elif is_simple_mc_consumer:
            conv_out = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=scheme_config,
                moisture_convergence=mc_col,
                w_grid=w_grid_col,
            )
            dT_dt = conv_out.dT_dt.reshape(n_lat, n_lon, nlev)
        else:
            conv_out = conv_fn(
                T=T_col, q_v=q_v_col,
                p_full=p_full_col, p_half=p_half_col,
                dt=dt, config=scheme_config,
            )
            dT_dt = conv_out.dT_dt.reshape(n_lat, n_lon, nlev)

        # CAM6 deep-convective cloud-fraction inputs (clubb_intr deepcu):
        # publish the interface updraft mass flux and in-cloud water into
        # the lagged PhysicsState carry when the scheme exposes them, exactly
        # as the hydrostatic bridge does.  Schemes without an updraft mass
        # flux publish nothing and the carry stays zero (deepcu exactly 0).
        if conv_fn is not None:
            if (conv_out.mass_flux_up is None) != (conv_out.icwmr is None):
                raise ValueError(
                    "ConvectionOutput.mass_flux_up and icwmr must be published "
                    "together (the CAM6 deepcu consumer refuses one without "
                    f"the other); got mass_flux_up={conv_out.mass_flux_up is not None}, "
                    f"icwmr={conv_out.icwmr is not None}.")
            if conv_out.mass_flux_up is not None:
                _mf_pub = {
                    "conv_mass_flux_up":
                        conv_out.mass_flux_up.reshape(ncol, nlev + 1),
                    "conv_icwmr": conv_out.icwmr.reshape(ncol, nlev),
                }
                if isinstance(conv_prog_out, dict):
                    conv_prog_out = {**conv_prog_out, **_mf_pub}
                elif conv_prog_out is not None:
                    conv_prog_out = {"conv_prog_profile": conv_prog_out,
                                     **_mf_pub}
                else:
                    conv_prog_out = _mf_pub

        if icon_koe and scheme_name == "bechtold" and conv_out.icon_koe_convection is not None:
            conv_prog_out["icon_koe_convection"] = (conv_out.icon_koe_convection,
                                                   conv_out.dq_c_conv_dt)

        # Transform T tendency to spectral space.
        dT_hat = sh_analysis_3d(grid, dT_dt)

        # Tracer tendencies (q_v sink, q_c source from convection).
        # ``SpectralHydrostaticState.tracers`` is grid-space, so we
        # reshape the column-physics output ``(ncol, nlev)`` back to
        # ``(n_lat, n_lon, nlev)`` and stash it under the tracer name
        # the dycore RHS expects.  The dycore RHS adds these to its
        # own advective tracer tendencies during the SSP-RK stages.
        # When the input state has no tracer (state.tracers is None or
        # missing the relevant key) we drop the tendency — there is
        # no carry to write into.
        tracers_tend = None
        # #929: a mass-flux rain split with no tracer carry to receive it must
        # NOT be silently dropped. The routing+raise below is nested under
        # ``state.tracers is not None``; a tracer-less spectral state
        # (``state.tracers is None``) would skip it and lose the rain. Guard
        # here, consistent with the hydro/nonhydro condensate-less raises.
        # Static Python — fires only when a scheme actually emits a split
        # (``dq_r_conv_dt is not None`` => bechtold/tiedtke precip_efficiency>0);
        # the ``conv_fn is not None`` clause short-circuits before ``conv_out``
        # is read, so a physics-free spectral step is unaffected.
        # A NET precipitation-flux divergence (CAM ZM ``ntprprd``, signed per
        # layer: production minus evaporation of rain from above) is never a
        # tracer source -- booked per layer it would sink condensate from
        # layers holding none.  Its column integral IS the surface rain, so it
        # takes the surface route here exactly as on the hydrostatic bridge
        # (``_to_sfc``) and in the unified pipeline: only dq_v and dq_c are
        # booked and the rain leaves the column as surface precipitation
        # (published with ``return_sfc_precip``, #2277).  Column water then
        # closes by the
        # scheme's own contract, sum dp*dq_r = -sum dp*(dq_v + dq_c), which
        # requires BOTH q_v and q_c to be carried -- without q_c the detrained
        # condensate would vanish unrecorded.  ``rain_to_surface`` sends a
        # mass-flux scheme's survivor rain (bechtold/tiedtke) the same way, as
        # on the hydrostatic bridge, instead of handing it to q_r where the
        # microphysics would evaporate it a second time.  The routed rain is
        # the bridge's surface precip (``return_sfc_precip``, #2277), which the
        # driver exports to the coupler.
        _rain_to_sfc = conv_fn is not None and (
            _tr.rain_is_net_flux or convection_config.rain_to_surface)
        if (_rain_to_sfc and conv_out.dq_r_conv_dt is not None
                and (state.tracers is None or "q_v" not in state.tracers
                     or "q_c" not in state.tracers)):
            raise ValueError(
                f"convection scheme '{scheme_name}' routes its rain "
                "(dq_r_conv_dt) to the surface and books vapour and detrained "
                "condensate into q_v and q_c; the spectral state must carry "
                "both tracers, got "
                f"{None if state.tracers is None else sorted(state.tracers)}."
            )
        if (conv_fn is not None and state.tracers is None
                and conv_out.dq_r_conv_dt is not None):
            raise ValueError(
                "convection emitted a rain-split source (dq_r_conv_dt) but the "
                "spectral state has no tracers (state.tracers is None) to "
                "receive it; a mass-flux rain-splitting scheme (bechtold/"
                "tiedtke, precip_efficiency>0) needs at least a q_c or q_r "
                "tracer. Set precip_efficiency=0 or add a condensate tracer."
            )
        if conv_fn is not None and state.tracers is not None:
            _state_tracers = state.tracers
            tt = {}
            if "q_v" in _state_tracers:
                dq_v_dt_grid = conv_out.dq_v_dt.reshape(n_lat, n_lon, nlev)
                _qv_template = _state_tracers["q_v"]
                if hasattr(_qv_template, "data") and hasattr(_qv_template, "replace"):
                    tt["q_v"] = _qv_template.replace(
                        data=dq_v_dt_grid.astype(_qv_template.data.dtype)
                    )
                else:
                    tt["q_v"] = dq_v_dt_grid.astype(_qv_template.dtype)
            if "q_c" in _state_tracers:
                dq_c_dt_grid = conv_out.dq_c_conv_dt.reshape(n_lat, n_lon, nlev)
                _qc_template = _state_tracers["q_c"]
                if hasattr(_qc_template, "data") and hasattr(_qc_template, "replace"):
                    tt["q_c"] = _qc_template.replace(
                        data=dq_c_dt_grid.astype(_qc_template.data.dtype)
                    )
                else:
                    tt["q_c"] = dq_c_dt_grid.astype(_qc_template.dtype)
            # #929 in-updraft rain split: route the mass-flux rain source
            # ``dq_r_conv_dt`` (bechtold/tiedtke).  If the state has a ``q_r``
            # rain tracer, emit it there (microphysics sediments it — matches
            # the unified pipeline's precip routing); otherwise fold it into the
            # ``q_c`` tendency so total convective condensate (dq_c + dq_r) is
            # CONSERVED, not dropped (no surface-precip path in this bridge).
            # SIGN: ``dq_r_conv_dt >= 0`` is a condensate SOURCE, same sign as
            # ``dq_c_conv_dt`` -- when booked; a signed net-flux field
            # (``_rain_to_sfc``) is routed out above and never reaches here.
            # Schemes with no rain split emit ``None`` -> no-op (byte-identical).
            _dq_r_conv = None if _rain_to_sfc else conv_out.dq_r_conv_dt
            if _dq_r_conv is not None:
                _dq_r_grid = _dq_r_conv.reshape(n_lat, n_lon, nlev)
                if "q_r" in _state_tracers:
                    _qr_template = _state_tracers["q_r"]
                    if hasattr(_qr_template, "data") and hasattr(_qr_template, "replace"):
                        tt["q_r"] = _qr_template.replace(
                            data=_dq_r_grid.astype(_qr_template.data.dtype)
                        )
                    else:
                        tt["q_r"] = _dq_r_grid.astype(_qr_template.dtype)
                elif "q_c" in tt:
                    _qc_t = tt["q_c"]
                    if hasattr(_qc_t, "data") and hasattr(_qc_t, "replace"):
                        tt["q_c"] = _qc_t.replace(
                            data=(_qc_t.data + _dq_r_grid.astype(_qc_t.data.dtype))
                        )
                    else:
                        tt["q_c"] = _qc_t + _dq_r_grid.astype(_qc_t.dtype)
                else:
                    # #929: neither a q_r nor a q_c tracer to hold the convective
                    # rain split; bechtold's dq_v is NOT -(dq_c+dq_r) pointwise,
                    # so dropping dq_r would leak column water.  Unsupported
                    # config -> raise LOUDLY (static Python on the tracer keys +
                    # dq_r-is-None; no silent coerce, no invented re-evaporation).
                    raise ValueError(
                        "convection emitted a rain-split source (dq_r_conv_dt) "
                        "but the spectral state has neither a q_r nor a q_c "
                        "tracer to receive the convective rain split; a "
                        "mass-flux rain-splitting scheme (bechtold/tiedtke, "
                        "precip_efficiency>0) needs at least a q_c tracer. Set "
                        "precip_efficiency=0 or add a condensate tracer."
                    )
            # Convective transport of carried tracers (ZM convtran, CAM6
            # zm_conv_intr.F90:829-846): signed, column-conserving, ADDED to
            # any other tendency of that tracer (as the hydrostatic bridge).
            for _nm, _dtr in (getattr(conv_out, "tracer_transport", None) or {}).items():
                _dtr = _dtr.reshape(n_lat, n_lon, nlev)
                _tmpl = tt[_nm] if _nm in tt else _state_tracers[_nm]
                if hasattr(_tmpl, "data") and hasattr(_tmpl, "replace"):
                    _base = tt[_nm].data if _nm in tt else 0.0
                    tt[_nm] = _tmpl.replace(
                        data=(_base + _dtr).astype(_tmpl.data.dtype))
                else:
                    _base = tt[_nm] if _nm in tt else 0.0
                    tt[_nm] = (_base + _dtr).astype(_tmpl.dtype)
            # Mirror untouched tracers as zeros so the dycore RHS sees a
            # complete tracer pytree (the orchestrator's accumulation
            # also requires matching keys across modules).
            zeros = zero_like_tracers(_state_tracers)
            if zeros is not None:
                for k, zv in zeros.items():
                    tt.setdefault(k, zv)
            tracers_tend = tt

        # Convective momentum transport: round-trip the grid CMT
        # tendencies through ``vordiv_from_uv_exact_3d`` to obtain spectral
        # vor/div tendencies.  CMT-capable schemes (Zhang-McFarlane,
        # Tiedtke, Bechtold) emit ``du_dt_conv``/``dv_dt_conv`` in grid
        # space; non-CMT schemes leave both as ``None`` and we fall back
        # to zeros.  The forward transform is exact up to the n=0 mode,
        # which has no vor/div content on the sphere.
        zero_3d_spec = jnp.zeros_like(state.vor_hat.data)
        if (
            conv_fn is not None
            and conv_out.du_dt_conv is not None
            and conv_out.dv_dt_conv is not None
        ):
            du_dt_grid = conv_out.du_dt_conv.reshape(n_lat, n_lon, nlev)
            dv_dt_grid = conv_out.dv_dt_conv.reshape(n_lat, n_lon, nlev)
            # Exact left-inverse, not the plain Bourke analysis: the latter
            # amplifies a pole-row tendency ~6x per pass (#976).
            dvor_dt_hat, ddiv_dt_hat = vordiv_from_uv_exact_3d(
                grid, du_dt_grid, dv_dt_grid,
            )
            # Cast back to the spectral-state dtype so we don't silently
            # promote the assembled tendency.
            dvor_dt_hat = dvor_dt_hat.astype(state.vor_hat.data.dtype)
            ddiv_dt_hat = ddiv_dt_hat.astype(state.div_hat.data.dtype)
        else:
            dvor_dt_hat = zero_3d_spec
            ddiv_dt_hat = zero_3d_spec

        # No surface pressure tendency from convection
        zero_2d = jnp.zeros_like(state.lnps_hat.data)

        tendencies = SpectralHydrostaticState(
            vor_hat=state.vor_hat.replace(data=dvor_dt_hat),
            div_hat=state.div_hat.replace(data=ddiv_dt_hat),
            T_hat=state.T_hat.replace(data=dT_hat),
            lnps_hat=state.lnps_hat.replace(data=zero_2d),
            phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
            tracers=tracers_tend,
        )
        if not return_sfc_precip:
            return tendencies, conv_prog_out
        # Surface precip [kg/m^2/s, +down] (#2277): the rain routed out of the
        # column above, by the hydrostatic bridge's arithmetic, so the column
        # water removed equals this flux.  Rain booked into q_r / q_c has not
        # reached the surface (the microphysics records it): a known zero.
        # Frozen part: the scheme's surface snow, None (unknown) when a
        # routed scheme books none.
        if _rain_to_sfc and conv_out.dq_r_conv_dt is not None:
            _p = _convective_surface_precip(
                conv_out.dq_r_conv_dt.reshape(ncol, nlev), p_half_col,
                _tr.rain_is_net_flux)
            _pf = _convective_surface_snow(conv_out, _p)
        else:
            _p = jnp.zeros((ncol,), dtype=p_s.dtype)
            _pf = _p
        sfc = (_p.reshape(n_lat, n_lon).astype(p_s.dtype),
               None if _pf is None
               else _pf.reshape(n_lat, n_lon).astype(p_s.dtype))
        return tendencies, conv_prog_out, sfc

    def reset_state():
        pass

    physics_fn.reset_state = reset_state
    # #2277: accepts ``return_sfc_precip=True`` (third return: surface precip).
    physics_fn._emits_sfc_precip = True
    return physics_fn
