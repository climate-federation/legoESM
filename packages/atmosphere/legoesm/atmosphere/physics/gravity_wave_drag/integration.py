"""Model integration bridge for gravity wave drag.

Provides `make_gwd_physics()`, a factory that returns a physics
function matching each dynamical core's `step_with_physics` signature.

GWD produces momentum tendencies (du_dt, dv_dt) and temperature
tendencies (dT_dt). For the spectral PE dycore, wind tendencies
are projected to spectral vorticity/divergence.

Supported model types:
- "hydrostatic"  : PrimitiveEquationModel (sigma coordinates)
- "nonhydrostatic": CompressibleEulerModel (z* coordinates)
- "spectral_pe"  : SpectralPEModel (Gaussian grid + sigma coordinates)
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    spectral_pe_to_grid,
)
from legoesm.atmosphere.physics.gravity_wave_drag.cam6_ridge import cam6_ridge_gwd
from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
from legoesm.atmosphere.physics.gravity_wave_drag.e3sm_cam import (
    e3sm_cam_gwd,
    load_mfcc_table,
)
from legoesm.atmosphere.physics.gravity_wave_drag.frontogenesis import (
    compute_frontogenesis,
)
from legoesm.atmosphere.physics.gravity_wave_drag.hines import hines_gwd
from legoesm.atmosphere.physics.gravity_wave_drag.ifs_wms import (
    WMS_SCHEMES,
    ifs_wms_gwd,
    wms_carry_seed,
    wms_carry_shape,
    wms_launch_level,
)
from legoesm.atmosphere.physics.gravity_wave_drag.lindzen import lindzen_gwd
from legoesm.atmosphere.physics.gravity_wave_drag.mcfarlane import mcfarlane_gwd
from legoesm.atmosphere.physics.gravity_wave_drag.ml_emulator import (
    GWDEmulator,
    ml_gwd,
)
from legoesm.atmosphere.physics.gravity_wave_drag.output import GWDOutput
from legoesm.atmosphere.physics.gravity_wave_drag.prognostic_spectral import (
    prognostic_spectral_gwd,
)
from legoesm.atmosphere.physics.gravity_wave_drag.rayleigh import rayleigh_gwd
from legoesm.atmosphere.physics.thermodynamics import (
    pressure_from_eos,
    reconstruct_half_level_pressure_hydrostatic,
    sanitize_theta_rho,
)
from legoesm.core.field import Field
from legoesm.core.state import (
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
from legoesm.grids.vertical import (
    HeightCoordinate,
    SigmaCoordinate,
    TerrainMetric,
)
from legoesm.grids.voronoi import cell_vector_to_edge_normal, reconstruct_cell_velocity

from legoesm import constants


def get_gwd_fn(config: GravityWaveDragConfig):
    """Select the GWD backend based on config.scheme."""
    if config.scheme == "rayleigh":
        return "rayleigh", rayleigh_gwd, config.rayleigh
    elif config.scheme == "lindzen":
        return "lindzen", lindzen_gwd, config.lindzen
    elif config.scheme == "mcfarlane":
        return "mcfarlane", mcfarlane_gwd, config.mcfarlane
    elif config.scheme == "cam6_ridge":
        return "cam6_ridge", cam6_ridge_gwd, config.cam6_ridge
    elif config.scheme == "hines":
        return "hines", hines_gwd, config.hines
    elif config.scheme == "prognostic_spectral":
        return "prognostic_spectral", prognostic_spectral_gwd, config.prognostic_spectral
    elif config.scheme == "e3sm_cam":
        return "e3sm_cam", e3sm_cam_gwd, config.e3sm_cam
    elif config.scheme == "ml_emulator":
        return "ml_emulator", ml_gwd, config.ml_emulator
    elif config.scheme == "ifs_wms":
        return "ifs_wms", ifs_wms_gwd, config.ifs_wms
    elif config.scheme == "icon_wms":
        return "icon_wms", ifs_wms_gwd, config.icon_wms
    elif config.scheme == "none":
        return "none", None, None
    elif "+" in config.scheme:
        # Composite: a ``+``-joined list of GWD sources whose tendencies are
        # summed (e.g. ``mcfarlane+prognostic_spectral`` = orographic +
        # non-orographic, issue #834).  ``_combined_gwd`` fans out to each
        # part's single-scheme backend and adds their du/dv/dT; the full
        # ``config`` is returned as the "scheme config" because the executor
        # needs every part's sub-config (and reads ``config.scheme`` to know
        # the parts).  Validate the composition HERE (factory chokepoint,
        # independent of ExperimentConfig.validate_strict) so an invalid
        # composite fails loudly instead of hitting a low-level TypeError or
        # silently corrupting the spectrum carry inside the executor.
        _validate_gwd_composite(config.scheme, config.e3sm_cam.source)
        return config.scheme, _combined_gwd, config
    else:
        raise ValueError(f"Unknown GWD scheme: {config.scheme!r}")


# ---------------------------------------------------------------------------
# Composite (multi-source) GWD — issue #834
# ---------------------------------------------------------------------------
#
# Orographic (lindzen/mcfarlane) and non-orographic (rayleigh/hines/
# prognostic_spectral) drag parameterize DISTINCT gravity-wave populations
# launched by different sources (flow over topography vs convection/fronts),
# so as body forces on the same column their momentum and thermal tendencies
# add linearly.  A ``+``-joined ``gravity_wave_drag`` string composes them.
#
# At most ONE stateful part (``prognostic_spectral``, which carries a
# wave-action spectrum through ``phys_state.gwd_spectrum``) may appear; its
# spectrum threads through ``spectrum_in``/``spectrum_out``.  The stateless
# parts hold no per-step state.  ``e3sm_cam`` / ``ml_emulator`` are NOT
# composable here (they need extra per-column source fields / a network
# module the composite signature does not carry).
_GWD_COMPOSABLE_STATELESS = ("rayleigh", "lindzen", "mcfarlane", "hines", "e3sm_cam")
_GWD_COMPOSABLE_STATEFUL = ("prognostic_spectral",) + WMS_SCHEMES
_GWD_COMPOSABLE = _GWD_COMPOSABLE_STATELESS + _GWD_COMPOSABLE_STATEFUL
# ``e3sm_cam`` sources; any ``+``-set of them is a valid ``E3SMCAMConfig.source``
# (CAM6 f09: "orographic+frontal+convective").  In a GWD composite the
# source kwargs (frontgf / netdt / mfcc / land_frac) are threaded to the
# e3sm_cam part, so every source composes EXCEPT "orographic" next to another
# orographic part (double-counted topographic drag).
_E3SM_SOURCES = ("orographic", "frontal", "background", "convective")
# Sources allowed alongside lindzen/mcfarlane (kept for the driver's mirror).
_GWD_E3SM_COMPOSABLE_SOURCES = ("frontal", "background", "convective")


def e3sm_sources(gwd_config) -> tuple:
    """The ``e3sm_cam`` sources a ``GravityWaveDragConfig`` selects, or ``()``
    when ``e3sm_cam`` is not among its parts."""
    if "e3sm_cam" not in gwd_config.scheme.split("+"):
        return ()
    return tuple(gwd_config.e3sm_cam.source.split("+"))


def gwd_reads_conv_heating(gwd_config) -> bool:
    """True when the E3SM/CAM Beres convective source is selected (it reads
    the lagged ``PhysicsState.conv_heating`` carry on the factory lanes)."""
    return "convective" in e3sm_sources(gwd_config)
# Orographic parts accept the optional per-column subgrid-topo stddev.
_GWD_OROGRAPHIC_PARTS = ("lindzen", "mcfarlane")


def gwd_carries_spectrum(scheme: str) -> bool:
    """True if a GWD scheme string threads a prognostic wave-action spectrum.

    Accepts a single scheme (``"prognostic_spectral"``) or a ``+``-composite
    (``"mcfarlane+prognostic_spectral"``).  Shared by the driver's
    prognostic-carry plumbing (``physics_pipeline``) and the spectrum seeding
    (``init_physics_state``) so the "does this scheme carry a spectrum?"
    predicate is defined in exactly one place.
    """
    return any(p in _GWD_COMPOSABLE_STATEFUL for p in scheme.split("+"))


def gwd_carry_shape(gwd_cfg, ncol: int, nlev: int) -> tuple:
    """Shape of the GWD carry (``PhysicsState.gwd_spectrum``) for a scheme
    string with a stateful part; ``(ncol, 1, 1)`` placeholder otherwise."""
    parts = gwd_cfg.scheme.split("+")
    if any(p in WMS_SCHEMES for p in parts):
        return wms_carry_shape(ncol, nlev)
    if "prognostic_spectral" in parts:
        sc = gwd_cfg.prognostic_spectral
        return (ncol, sc.n_azimuths, sc.n_wavenumbers)
    return (ncol, 1, 1)


def gwd_carry_seed(gwd_cfg, ncol: int, nlev: int, dtype=None):
    """Initial GWD carry: launch-flux spectrum (prognostic_spectral), the
    first-step-recompute seed (ifs_wms), zeros otherwise."""
    parts = gwd_cfg.scheme.split("+")
    if any(p in WMS_SCHEMES for p in parts):
        return wms_carry_seed(ncol, nlev, dtype=dtype)
    if "prognostic_spectral" in parts:
        return jnp.full(gwd_carry_shape(gwd_cfg, ncol, nlev),
                        gwd_cfg.prognostic_spectral.launch_flux, dtype=dtype)
    return jnp.zeros((ncol, 1, 1), dtype=dtype)


# Orographic members accept the per-column ``h_topo_col`` launch amplitude
# (subgrid orography stddev). ``e3sm_cam`` shares the orographic launch
# signature; matches the factories' ``scheme_name in (...)`` orographic test.
_GWD_OROGRAPHIC_LAUNCH = _GWD_OROGRAPHIC_PARTS + ("e3sm_cam",)


def gwd_scheme_is_orographic(scheme: str) -> bool:
    """True when ``scheme`` (single or ``+``-composite) has an orographic member.

    Shared predicate for the compiled ``physics_pipeline`` h_topo_col path so
    "does this scheme launch from subgrid orography?" is defined once.
    """
    return any(p in _GWD_OROGRAPHIC_LAUNCH for p in str(scheme).split("+"))


def orographic_scalar_fallback_warning(
    gwd_scheme: str,
    subgrid_orography_path: str,
    has_real_land_sea: bool,
) -> str | None:
    """Warning text when orographic GWD will run on the scalar ``h_topo`` fallback.

    Returns ``None`` when the configuration is safe: no orographic member
    (per :func:`gwd_scheme_is_orographic`), a real per-column SSO file is
    wired, or the run has no real land/ocean distribution (idealized planets
    keep the documented legacy scalar fallback deliberately).

    Why loud (issue #1514): with ``subgrid_orography_path`` empty the
    orographic schemes launch ``tau_0 ∝ h_topo²`` (default ``h_topo = 500 m``)
    from EVERY column — a fictional 500-m mountain over the open ocean.  On
    the AMIP production mesh this was measured at −0.29 Pa column-integrated
    zonal drag over the Southern Ocean once westerlies exist (2× the observed
    total surface stress, ~4-day barotropic spin-down): it removed the
    westerly belt within a week of the ERA5 initial condition, and removing it
    raised storm-track psl variance by ~60% and doubled 850-hPa v'v' in a
    90-day single-variable restart.  The caller decides how to surface the
    message (the driver logs a warning); this helper only owns the predicate
    and the text, so it is directly unit-testable.
    """
    if not has_real_land_sea or subgrid_orography_path:
        return None
    if not gwd_scheme_is_orographic(gwd_scheme):
        return None
    oro = [p for p in str(gwd_scheme).split("+") if p in _GWD_OROGRAPHIC_LAUNCH]
    return (
        f"gravity_wave_drag={gwd_scheme!r} has orographic member(s) "
        f"{'+'.join(oro)} but subgrid_orography_path is empty: the launch "
        "falls back to the scalar h_topo (default 500 m) on EVERY column — a "
        "fictional 500-m mountain over the open ocean that removes the "
        "eddy-driven westerlies (issue #1514: -0.29 Pa spurious Southern-"
        "Ocean drag; storm tracks suppressed in both hemispheres). Wire a "
        "real SSO file: scripts/data/prep_subgrid_orography.py, then "
        "--subgrid-orography-file <file> (config: subgrid_orography_path)."
    )


def _validate_gwd_composite(scheme: str, e3sm_source: str | None = None) -> None:
    """Raise ValueError unless ``scheme`` is a well-formed GWD composite.

    Factory-level dispatch hardening (independent of
    ``ExperimentConfig.validate_strict``): every part must be composable and at
    most one stateful source (``prognostic_spectral``) may appear (its
    wave-action spectrum is a single carry).  Without this guard the executor
    would fan out to a non-composable backend with the wrong signature
    (``ml_emulator`` needs a network module; ``e3sm_cam`` needs extra source
    fields) — a low-level ``TypeError`` — or run two spectral sources from the
    same ``spectrum_in`` and return only the last ``spectrum_out``, silently
    corrupting the carry.
    """
    parts = scheme.split("+")
    bad = [p for p in parts if p not in _GWD_COMPOSABLE]
    if bad:
        raise ValueError(
            f"Non-composable GWD part(s) {bad} in composite {scheme!r}; "
            f"composable sources are {_GWD_COMPOSABLE} "
            f"(ml_emulator is not composable)."
        )
    if "e3sm_cam" in parts:
        srcs = str(e3sm_source).split("+")
        bad_src = [x for x in srcs if x not in _E3SM_SOURCES]
        if bad_src:
            raise ValueError(
                f"Unknown e3sm_cam source(s) {bad_src} in {e3sm_source!r}; "
                f"choose from {_E3SM_SOURCES} (join with '+')."
            )
        if ("orographic" in srcs
                and any(p in _GWD_OROGRAPHIC_PARTS for p in parts)):
            raise ValueError(
                f"Non-composable e3sm_cam source {e3sm_source!r} in GWD "
                f"composite {scheme!r}: 'orographic' would double-count "
                "topographic drag against "
                f"{_GWD_OROGRAPHIC_PARTS}; composable e3sm_cam sources next to "
                f"an orographic part are {_GWD_E3SM_COMPOSABLE_SOURCES}."
            )
    n_stateful = sum(p in _GWD_COMPOSABLE_STATEFUL for p in parts)
    if n_stateful > 1:
        raise ValueError(
            f"A GWD composite may contain at most one stateful source "
            f"{_GWD_COMPOSABLE_STATEFUL} (its wave-action spectrum is a single "
            f"carry), got {n_stateful} in {scheme!r}."
        )


def _combined_gwd(
    u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
    config, spectrum_in, h_topo_col=None, mcfarlane_kwargs=None,
    wms_kwargs=None, **e3sm_kwargs,
):
    """Sum the tendencies of a ``+``-composite GWD scheme (issue #834).

    ``config`` is the full :class:`GravityWaveDragConfig`; its ``scheme``
    field (e.g. ``"mcfarlane+prognostic_spectral"``) names the parts and its
    sub-configs supply each backend's parameters.  Returns
    ``(GWDOutput, spectrum_out)`` mirroring ``prognostic_spectral_gwd`` so the
    composite is a drop-in for the prognostic call path.  ``spectrum_out`` is
    the advanced spectrum when a ``prognostic_spectral`` part is present, else
    ``spectrum_in`` unchanged (harmless passthrough for a stateless
    composite).  ``mcfarlane_kwargs`` (:func:`mcfarlane_inputs`) reach the
    ``mcfarlane`` part only; its tracer tendencies are returned in ``dq_dt``.
    """
    parts = config.scheme.split("+")
    du = dv = dT = eps = dq = sso = None
    spectrum_out = spectrum_in
    for part in parts:
        # Per-part single-scheme dispatch reuses get_gwd_fn (which raises on an
        # unknown part) → no duplicated scheme→backend table.
        _name, fn, sub_cfg = get_gwd_fn(config._replace(scheme=part))
        if part in _GWD_COMPOSABLE_STATEFUL:
            out, spectrum_out = fn(
                u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
                sub_cfg, spectrum_in,
                **((wms_kwargs or {}) if part in WMS_SCHEMES else {}),
            )
        elif part in _GWD_OROGRAPHIC_PARTS:
            out = fn(
                u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
                sub_cfg, h_topo_col=h_topo_col,
                **((mcfarlane_kwargs or {}) if part == "mcfarlane" else {}),
            )
        elif part == "e3sm_cam":
            # Source fields (frontgf / netdt / mfcc / land_frac) from the
            # factory; ``h_topo_col`` drives its orographic source.
            out = fn(
                u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
                sub_cfg, h_topo_col=h_topo_col, **e3sm_kwargs,
            )
        else:
            out = fn(
                u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
                sub_cfg,
            )
        source_sso = orographic_acceleration(part, out)
        if source_sso is not None:
            sso = source_sso if sso is None else (sso[0] + source_sso[0], sso[1] + source_sso[1])
        du = out.du_dt if du is None else du + out.du_dt
        dv = out.dv_dt if dv is None else dv + out.dv_dt
        dT = out.dT_dt if dT is None else dT + out.dT_dt
        eps = out.eps_gwd if eps is None else eps + out.eps_gwd
        if out.dq_dt is not None:
            dq = dict(out.dq_dt) if dq is None else {
                k: dq.get(k, 0.0) + out.dq_dt.get(k, 0.0)
                for k in set(dq) | set(out.dq_dt)}
    return (GWDOutput(du_dt=du, dv_dt=dv, dT_dt=dT, eps_gwd=eps, dq_dt=dq, sso=sso),
            spectrum_out)


def orographic_acceleration(scheme, output):
    """Return the orographic part of a single or composite GWD output."""
    if scheme in _GWD_OROGRAPHIC_PARTS + ("cam6_ridge",):
        return output.du_dt, output.dv_dt
    return getattr(output, "sso", None)


def _gwd_carry_with_icon_sso(phys_state, scheme, output, spectrum):
    packed = getattr(phys_state, "icon_turb_state", None)
    if packed is None or packed.shape[1] == 1:
        return spectrum
    sso = orographic_acceleration(scheme, output)
    if sso is None:
        sso = (jnp.zeros_like(output.du_dt), jnp.zeros_like(output.dv_dt))
    return {"icon_sso": sso} if spectrum is None else {"gwd_spectrum": spectrum, "icon_sso": sso}


def _combined_spec_in(config, phys_state, ncol):
    """Read or seed the wave-action spectrum for a spectrum-carrying composite.

    Mirrors the pure-``prognostic_spectral`` spec-in logic in each factory,
    reading the spectrum sub-config from ``config.prognostic_spectral`` (the
    composite's full config).  Reseeds to ``launch_flux`` when absent or the
    column count changed.
    """
    pcfg = config.prognostic_spectral
    shape = (ncol, pcfg.n_azimuths, pcfg.n_wavenumbers)
    if phys_state is not None:
        spec_in = phys_state.gwd_spectrum
        if spec_in.shape[0] != ncol:
            spec_in = jnp.full(shape, pcfg.launch_flux)
        return spec_in
    return jnp.full(shape, pcfg.launch_flux)


from legoesm.atmosphere.physics._shared import (
    compute_heights_from_sigma as _compute_heights_from_sigma,
    ke_dissipation_heating,
    layer_mass_density as _layer_mass_density,
    mpas_midpoint_work_heating,
    require_height_form as _require_height_form,
)
from legoesm.atmosphere.physics._shared import compute_rho as _compute_rho


def make_gwd_physics(
    gwd_config: GravityWaveDragConfig,
    model_type: str = "hydrostatic",
    dt: float = 300.0,  # coeff-ok: default physics timestep [s]
    height_form: str = "pressure_thickness",
) -> Callable:
    """Create a physics function for GWD matching a model's signature.

    Parameters
    ----------
    gwd_config : GravityWaveDragConfig
        GWD configuration (selects scheme).
    model_type : str
        One of "hydrostatic", "nonhydrostatic", "spectral_pe".
    dt : float
        Model time step [s].

    Returns
    -------
    Callable
        Physics function with the correct signature for the model.
    """
    if any(p in WMS_SCHEMES for p in gwd_config.scheme.split("+")) and model_type != "mpas":
        raise ValueError(
            f"gravity_wave_drag {gwd_config.scheme!r} (WMS) runs only on the MPAS column lane "
            "(it needs the per-cell area and threads its retained-tendency "
            f"carry there); got model_type={model_type!r}.")
    _require_height_form(height_form, model_type, gwd_config.scheme,
                         ("mcfarlane", "cam6_ridge", "none"))
    if model_type == "hydrostatic":
        return _make_hydrostatic_gwd(gwd_config, dt)
    elif model_type == "nonhydrostatic":
        return _make_nonhydrostatic_gwd(gwd_config, dt)
    elif model_type == "spectral_pe":
        return _make_spectral_pe_gwd(gwd_config, dt)
    elif model_type == "mpas":
        return _make_mpas_gwd(gwd_config, dt, height_form)
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            f"Choose from 'hydrostatic', 'nonhydrostatic', 'spectral_pe', 'mpas'."
        )


# ===========================================================================
# Hydrostatic PE
# ===========================================================================

def e3sm_mfcc_table(gwd_config: GravityWaveDragConfig):
    """The offline Beres table for an ``e3sm_cam`` convective source, loaded
    ONCE at factory build time from ``beres.mfcc_table_path`` (``None`` when
    no path is set or the source is not selected)."""
    if "convective" not in e3sm_sources(gwd_config):
        return None
    path = gwd_config.e3sm_cam.beres.mfcc_table_path
    if not path:
        return None
    ec = gwd_config.e3sm_cam
    tbl = load_mfcc_table(str(path), int(ec.pgwv))
    want = (int(ec.beres.maxh), 2 * int(ec.beres.maxuh) + 1, 2 * int(ec.pgwv) + 1)
    if tuple(tbl.shape) != want:
        raise ValueError(
            f"Beres table {path!r} has shape {tuple(tbl.shape)} (HD, MW, PS "
            f"subset) but E3SMBeresConfig/pgwv imply {want}; CAM's "
            "gw_init_beres sizes maxh/maxuh from the file, so set "
            "beres.maxh = HD and beres.maxuh = (MW-1)/2 to match."
        )
    return tbl


def _e3sm_source_kwargs(
    gwd_config, grid, ncol, nlev, phys_state, mfcc_table,
    u_grid, v_grid, T_grid, p_full_grid,
):
    """Per-step ``e3sm_cam_gwd`` source fields for the factory lanes.

    * ``land_frac_col`` — grid ``land_frac`` (E3SM oro landfrac scaling).
    * ``netdt_col`` — the LAGGED ``phys_state.conv_heating`` carry (previous
      step's convective heating, CAM's pbuf ``TTEND_DP`` analogue); zeros
      before the first convection step or when no carry is threaded.
    * ``mfcc_table`` — the build-time table (may be ``None`` -> stand-in).
    * ``frontgf_col`` — this step's frontogenesis function from the grid
      family's producer (loud ``TypeError`` on an unsupported family).
    """
    srcs = e3sm_sources(gwd_config)
    kw = {"land_frac_col": _extract_land_frac(grid, ncol)}
    if "convective" in srcs:
        heat = getattr(phys_state, "conv_heating", None)
        if heat is None:
            heat = jnp.zeros((ncol, nlev), dtype=T_grid.dtype)
        elif tuple(heat.shape) != (ncol, nlev):
            raise ValueError(
                f"PhysicsState.conv_heating has shape {tuple(heat.shape)}, "
                f"expected {(ncol, nlev)}: the Beres convective GW source "
                "would silently launch from a stale/mis-sized carry (GLM "
                "review) — reseed the physics state for this column set."
            )
        kw["netdt_col"] = heat
        kw["mfcc_table"] = mfcc_table
    if "frontal" in srcs:
        if u_grid.ndim == 2 and not hasattr(grid, "cellsOnEdge"):
            raise ValueError(
                "gravity_wave_drag frontal source needs horizontal gradients "
                "(mesh operators); a column model without mesh topology "
                "(the FV3 duo column view) cannot supply them -- drop "
                "'frontal' from the GWD sources on this lane.")
        frontgf, _ = compute_frontogenesis(
            u_grid, v_grid, T_grid, p_full_grid, grid,
        )
        kw["frontgf_col"] = frontgf.reshape(ncol, nlev)
    return kw


def _make_hydrostatic_gwd(
    gwd_config: GravityWaveDragConfig,
    dt: float,
) -> Callable:
    """Create GWD physics_fn for PrimitiveEquationModel.

    Signature: (state, grid, sigma_coord, phys_state=None)
               -> HydrostaticTendencies

    When *phys_state* is passed, the GWD wave action spectrum is read
    from ``phys_state.gwd_spectrum`` and the updated spectrum is
    returned as the second element of the result tuple.
    """
    scheme_name, gwd_fn, scheme_config = get_gwd_fn(gwd_config)
    is_prognostic = scheme_name == "prognostic_spectral"
    is_ml = scheme_name == "ml_emulator"
    # ``e3sm_cam`` shares the orographic launch signature (accepts the
    # optional per-column ``h_topo_col`` subgrid orographic stddev keyword);
    # its config selects the orographic vs frontal/convective source internally.
    #
    # NOTE: the ``e3sm_cam`` frontal source needs a per-column frontogenesis
    # function ``frontgf_col`` and the convective (Beres) source needs a
    # convective heating profile ``netdt_col`` (and, for bit-faithfulness, the
    # offline ``mfcc`` table).  This GWD factory's ``(state, grid, sigma)``
    # signature does not currently carry those fields, so from here only the
    # orographic source is driven; the frontal/convective sources are exercised
    # through the public ``e3sm_cam_gwd(..., frontgf_col=, netdt_col=,
    # mfcc_table=)`` entry point (wiring the convective-heating coupling through
    # the physics pipeline is a separate integration task and must not reach
    # into the convection package from here).
    is_orographic = scheme_name in ("lindzen", "mcfarlane", "e3sm_cam")
    # Composite (issue #834): a ``+``-joined scheme runs several sources and
    # sums their tendencies; ``combined_spectrum`` marks the sub-case that also
    # threads the prognostic wave-action spectrum.
    is_combined = "+" in scheme_name
    combined_spectrum = is_combined and gwd_carries_spectrum(scheme_name)
    _ml_model_cache = [None]
    _has_e3sm = bool(e3sm_sources(gwd_config))
    _mfcc = e3sm_mfcc_table(gwd_config)

    def physics_fn(
        state: HydrostaticState,
        grid: CubedSphereGrid,
        sigma_coord: SigmaCoordinate,
        phys_state=None,
    ):
        gwd_spectrum_out = None
        T = state.T.data
        u = state.u.data
        v = state.v.data
        p_s = state.p_s.data

        nlev = sigma_coord.n_levels
        shape_3d = T.shape
        shape_2d = p_s.shape

        # Hybrid-aware level pressures (``sigma_full * p_s`` is wrong by
        # ``A*(p_s - p_ref)`` on the hybrid/cam_l32 coordinate; the
        # convection factory already uses these accessors).
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        ncol = shape_2d[0] * shape_2d[1] * shape_2d[2]
        T_col = T.reshape(ncol, nlev)
        u_col = u.reshape(ncol, nlev)
        v_col = v.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)

        dims_3d = ("face", "x", "y", "level")
        dims_2d = ("face", "x", "y")
        # Pin defaulted allocations to the state precision so x64 zeros
        # do not silently flow into the column physics path.
        _state_dtype = T.dtype
        _ps_dtype = p_s.dtype

        if gwd_fn is None:
            tendencies = HydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_gwd", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_gwd", dims=dims_3d, units="m/s^2"),
                dT_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dT_dt_gwd", dims=dims_3d, units="K/s"),
                dp_s_dt=Field(data=jnp.zeros(shape_2d, dtype=_ps_dtype), name="dp_s_dt_gwd", dims=dims_2d, units="Pa/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_ps_dtype), name="dphis_dt_gwd", dims=dims_2d, units="m^2/s^3"),
            )
            return tendencies, gwd_spectrum_out

        # Read q_v from tracers (if present) so the moist forms of the
        # hydrostatic-height and ideal-gas-density helpers are used —
        # GWD stress depends on N (Brunt-Väisälä) and ρ which drift by
        # ~1 % when computed dry in moist tropical columns.  Audit
        # 2026-05-12 MEDIUM #8.
        q_v_col = None
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = _qv_data.reshape(ncol, nlev)
        z_full, z_half = _compute_heights_from_sigma(T_col, p_half_col, q_v=q_v_col)
        rho = _compute_rho(T_col, p_full_col, q_v=q_v_col)

        # Latitude: use grid.lat_face if available, else zeros
        lat = _get_lat_hydrostatic(grid, ncol)
        e3sm_kw = (
            _e3sm_source_kwargs(gwd_config, grid, ncol, nlev, phys_state,
                                _mfcc, u, v, T, p_full)
            if _has_e3sm else {}
        )
        e3sm_kw.update(e3sm_reference_inputs(scheme_name, sigma_coord,
                                             T_col.dtype))

        _tracers = state.tracers
        mcf_kw = mcfarlane_inputs(scheme_name, sigma_coord, grid, ncol, nlev,
                                  _tracers, T_col.dtype)
        if is_combined:
            # Composite GWD (#834): sum McFarlane (orographic) + the
            # non-orographic source(s); thread the spectrum when present.
            h_topo_col = _extract_subgrid_topo_stddev(grid, ncol)
            spec_in = (
                _combined_spec_in(scheme_config, phys_state, ncol)
                if combined_spectrum else None
            )
            gwd_out, spec_new = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config, spec_in,
                h_topo_col=h_topo_col, mcfarlane_kwargs=mcf_kw, **e3sm_kw,
            )
            if combined_spectrum:
                gwd_spectrum_out = spec_new
        elif is_prognostic:
            sc = scheme_config
            # NOTE: ``spec_in`` (and the prognostic spectrum more
            # broadly) is intentionally allocated at the JAX default
            # float dtype rather than ``_state_dtype``.  The internal
            # propagation in ``prognostic_spectral_gwd`` builds
            # ``tau_sat`` from sigma-coord-derived quantities at
            # compute precision; pinning ``spec_in`` to storage
            # precision would force a carry-input/output dtype
            # mismatch in the lax.scan body.  Keep the spectrum at
            # compute precision end-to-end.
            if phys_state is not None:
                spec_in = phys_state.gwd_spectrum
                if spec_in.shape[0] != ncol:
                    spec_in = jnp.full(
                        (ncol, sc.n_azimuths, sc.n_wavenumbers), sc.launch_flux,
                    )
            else:
                spec_in = jnp.full(
                    (ncol, sc.n_azimuths, sc.n_wavenumbers), sc.launch_flux,
                )
            gwd_out, spec_new = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, sc, spec_in,
            )
            gwd_spectrum_out = spec_new
        elif is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = GWDEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output,
                    key=key,
                )
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
                _ml_model_cache[0],
            )
        elif is_orographic:
            h_topo_col = _extract_subgrid_topo_stddev(grid, ncol)
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
                h_topo_col=h_topo_col,
                **e3sm_kw, **mcf_kw,
            )
        else:
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
            )

        du_dt = gwd_out.du_dt.reshape(shape_3d)
        dv_dt = gwd_out.dv_dt.reshape(shape_3d)
        dT_dt = gwd_out.dT_dt.reshape(shape_3d)

        tendencies = HydrostaticTendencies(
            du_dt=Field(data=du_dt, name="du_dt_gwd", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=dv_dt, name="dv_dt_gwd", dims=dims_3d, units="m/s^2"),
            dT_dt=Field(data=dT_dt, name="dT_dt_gwd", dims=dims_3d, units="K/s"),
            dp_s_dt=Field(data=jnp.zeros(shape_2d, dtype=_ps_dtype), name="dp_s_dt_gwd", dims=dims_2d, units="Pa/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_ps_dtype), name="dphis_dt_gwd", dims=dims_2d, units="m^2/s^3"),
            tracer_tendencies=_gwd_tracer_tendencies(gwd_out, _tracers),
        )
        return tendencies, _gwd_carry_with_icon_sso(
            phys_state, scheme_name, gwd_out, gwd_spectrum_out)

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    return physics_fn


def _extract_subgrid_topo_stddev(grid, ncol):
    """Return a per-column subgrid orographic stddev [m], or ``None``.

    The orographic GWD schemes (Lindzen, McFarlane) accept an optional
    per-column ``h_topo_col`` driving the launch stress
    ``tau_0 ∝ h_topo²``.  Previously the schemes used a single global
    ``config.h_topo = 500 m`` everywhere — mountainous and oceanic
    columns alike — which audit 2026-05-12 MEDIUM #9 flagged as a
    physical idealization.  This helper looks for a per-column
    standard deviation of the resolved or subgrid topography stored
    on the grid (canonical attribute name
    ``subgrid_topo_stddev``).  Users wanting realistic orographic
    forcing should set this attribute from a GMTED2010-style subgrid
    statistics dataset before constructing the model driver.  When the
    attribute is absent we return ``None`` so the schemes fall back to
    their scalar ``config.h_topo`` (legacy behaviour).
    """
    raw = getattr(grid, "subgrid_topo_stddev", None)
    if raw is None:
        return None
    return jnp.asarray(raw).reshape(-1)[:ncol]


def reference_interface_pressures(sigma_coord, dtype=None):
    """CAM/E3SM ``pref_edge``: the vertical coordinate's interface pressures
    at surface pressure ``constants.p_ref`` (CAM ``psr`` / E3SM ``ps0``),
    shape ``(nlev+1,)``."""
    p_ref = jnp.asarray([constants.p_ref], dtype=dtype)
    return jnp.asarray(sigma_coord.pressure_at_half(p_ref)).reshape(-1)


def e3sm_reference_inputs(scheme_name, sigma_coord, dtype=None):
    """``{"p_ref_half": pref_edge}`` for a scheme with an ``e3sm_cam`` part
    (E3SM takes its spectral level indices and Newtonian alpha profile from
    the reference interfaces, gw_drag.F90:313-346); ``{}`` otherwise."""
    if "e3sm_cam" not in str(scheme_name).split("+"):
        return {}
    return {"p_ref_half": reference_interface_pressures(sigma_coord, dtype)}


def mcfarlane_inputs(scheme_name, sigma_coord, grid, ncol, nlev,
                     tracers=None, dtype=None):
    """CAM6 ``gw_oro`` inputs for a ``mcfarlane`` (or composite-with-
    ``mcfarlane``) call: ``p_ref_half`` (CAM ``pref_edge`` = the vertical
    coordinate's interfaces at surface pressure ``constants.p_ref`` = CAM
    ``psr``), ``land_frac_col`` (grid ``land_frac`` or None) and the
    ``tracers`` to diffuse (state tracer dict reshaped to (ncol, nlev), or
    None).  Empty dict for any other scheme."""
    if "mcfarlane" not in str(scheme_name).split("+"):
        return {}
    # Evaluated at trace time when the coordinate is concrete, so the
    # kernel's model-top check also runs under jit.
    with jax.ensure_compile_time_eval():
        p_ref_half = reference_interface_pressures(sigma_coord, dtype)
    kw = {
        "p_ref_half": p_ref_half,
        "land_frac_col": _extract_land_frac(grid, ncol),
    }
    if tracers is not None:
        kw["tracers"] = {
            k: (q.data if hasattr(q, "data") else q).reshape(ncol, nlev)
            for k, q in tracers.items()}
    return kw


def ridge_inputs(scheme_name, grid, ncol, nlev, tracers=None):
    """CAM6 ridge inputs for a ``cam6_ridge`` call: the grid's per-cell ridge
    table ``oro_ridges`` (ncol, nrdg, 5) and the ``tracers`` to diffuse (as
    :func:`mcfarlane_inputs`).  Empty dict for any other scheme; a grid
    without ridge data raises."""
    if scheme_name != "cam6_ridge":
        return {}
    ridges = getattr(grid, "oro_ridges", None)
    if ridges is None:
        raise ValueError(
            f"gravity_wave_drag='cam6_ridge' but {type(grid).__name__} carries "
            "no ridge data (oro_ridges): set oro_ridge_path to the file built "
            "by scripts/data/build_cam6_ridges.py (MPAS/Voronoi mesh only).")
    ridges = jnp.asarray(ridges)
    if ridges.shape[0] != ncol:
        raise ValueError(
            f"cam6_ridge: ridge table has {ridges.shape[0]} rows for {ncol} columns")
    kw = {"ridges": ridges}
    if tracers is not None:
        kw["tracers"] = {
            k: (q.data if hasattr(q, "data") else q).reshape(ncol, nlev)
            for k, q in tracers.items()}
    return kw


def _gwd_tracer_tendencies(gwd_out, tracers, suffix="_gwd"):
    """``GWDOutput.dq_dt`` as a ``tracer_tendencies`` dict shaped like the
    state tracers (Field leaves keep the tracer's dims/units template)."""
    if gwd_out.dq_dt is None or tracers is None:
        return None
    out = {}
    for k, dq in gwd_out.dq_dt.items():
        q = tracers[k]
        if hasattr(q, "replace"):
            out[k] = q.replace(data=dq.reshape(q.data.shape),
                               name=f"d{k}_dt{suffix}")
        else:
            out[k] = dq.reshape(q.shape)
    return out


def _extract_land_frac(grid, ncol):
    """Return a per-column land fraction in [0, 1], or ``None``.

    The E3SM/CAM GWD driver scales the OROGRAPHIC momentum tendencies by
    the land fraction (``utgw *= cam_in%landfrac``, gw_drag.F90:904-906)
    BEFORE the heating closure, zeroing oro drag (and its heat) over
    ocean.  This helper looks for a per-column land fraction stored on
    the grid (canonical attribute name ``land_frac``, matching the
    coupler surface-type field).  When the attribute is absent we return
    ``None`` so ``e3sm_cam_gwd`` applies no scaling (legacy behaviour,
    bit-identical) — mirroring ``_extract_subgrid_topo_stddev``.
    """
    raw = getattr(grid, "land_frac", None)
    if raw is None:
        return None
    return jnp.asarray(raw).reshape(-1)[:ncol]


def _make_mpas_gwd(
    gwd_config: GravityWaveDragConfig,
    dt: float,
    height_form: str = "pressure_thickness",
) -> Callable:
    """Create GWD physics_fn for MPASPrimitiveEquationModel.

    Mirrors the turbulence MPAS bridge: reconstruct cell-centered winds
    from the prognostic edge-normal velocity (Perot 2000), run the
    column GWD backend on cell quantities, project the cell-centered
    wind tendencies back to edge-normal form via ``angleEdge``.
    Audit 2026-05-12 finding MEDIUM #10.

    Prognostic and ML GWD variants are unsupported on MPAS for now
    (they require additional pytree carries not yet wired through the
    MPAS PE driver); the dispatch falls back to a clear NotImplementedError
    at runtime if such a scheme is selected.
    """
    scheme_name, gwd_fn, scheme_config = get_gwd_fn(gwd_config)
    is_prognostic = scheme_name == "prognostic_spectral"
    is_ml = scheme_name == "ml_emulator"
    # ``e3sm_cam`` shares the orographic launch signature (accepts the
    # optional per-column ``h_topo_col`` subgrid orographic stddev keyword);
    # its config selects the orographic vs frontal source internally.
    is_orographic = scheme_name in ("lindzen", "mcfarlane", "e3sm_cam")
    # Composite (issue #834): a stateless ``+``-composite (e.g.
    # ``hines+mcfarlane``) runs on MPAS by summing its parts; a
    # spectrum-carrying composite does NOT (the wave-action spectrum is not
    # threaded through the MPAS PE driver pytree — same limitation as pure
    # ``prognostic_spectral`` below).
    is_combined = "+" in scheme_name
    combined_spectrum = is_combined and gwd_carries_spectrum(scheme_name)
    is_wms = any(p in WMS_SCHEMES for p in scheme_name.split("+"))
    _has_e3sm = bool(e3sm_sources(gwd_config))
    _mfcc = e3sm_mfcc_table(gwd_config)

    def physics_fn(state, mesh, sigma_coord, phys_state=None):

        gwd_spectrum_out = None
        if gwd_fn is None:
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
            return tendencies, gwd_spectrum_out

        if is_wms:
            # OpenIFS 49r1 WMS (votes G1-G5): the carry is the retained u/v
            # tendencies + the time since the last recompute; PGAW from the
            # cell area (A17); launch level from the coordinate (SUGWWMS).
            spec_in = None if phys_state is None else phys_state.gwd_spectrum
            if spec_in is None or tuple(spec_in.shape) != gwd_carry_shape(
                    gwd_config, state.T.data.shape[0],
                    sigma_coord.n_levels):
                raise ValueError(
                    f"{scheme_name} needs its carry (init_physics_state seeds it); got "
                    f"{None if spec_in is None else tuple(spec_in.shape)}")
            wcfg = _wms_with_launch_level(scheme_config, sigma_coord)
        if (is_prognostic or is_ml or combined_spectrum) and not is_wms:
            raise NotImplementedError(
                f"GWD scheme {scheme_name!r} on MPAS Voronoi mesh "
                "needs the prognostic spectrum / ML model state to "
                "be threaded through the MPAS driver pytree.  Use a "
                "diagnostic scheme (rayleigh, lindzen, mcfarlane, "
                "hines) — or a stateless '+'-composite of those — on "
                "MPAS until that wiring lands."
            )

        u_edge = state.u.data
        T = state.T.data
        p_s = state.p_s.data
        nlev = sigma_coord.n_levels
        nCells = T.shape[0]

        # cell winds handed over directly by a column model (state.v
        # present: the FV3 duo view); else Perot reconstruction from edges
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

        # Hybrid-aware level pressures (see _make_hydrostatic_gwd).
        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)
        T_col = T.reshape(nCells, nlev)
        u_col = u_cell.reshape(nCells, nlev)
        v_col = v_cell.reshape(nCells, nlev)
        p_full_col = p_full.reshape(nCells, nlev)
        p_half_col = p_half.reshape(nCells, nlev + 1)

        q_v_col = None
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_v_col = _qv_data.reshape(nCells, nlev)

        z_full, z_half = _compute_heights_from_sigma(
            T_col, p_half_col, q_v=q_v_col, form=height_form)
        if height_form == "cam_fv":
            # mcfarlane and cam6_ridge (the schemes audited here) take rho
            # for their column dissipation diagnostic only: weight it by the
            # layer mass.
            rho = _layer_mass_density(p_half_col, z_half)
        else:
            rho = _compute_rho(T_col, p_full_col, q_v=q_v_col)

        lat = jnp.asarray(mesh.latCell)
        e3sm_kw = (
            _e3sm_source_kwargs(gwd_config, mesh, nCells, nlev, phys_state,
                                _mfcc, u_col, v_col, T_col, p_full_col)
            if _has_e3sm else {}
        )
        e3sm_kw.update(e3sm_reference_inputs(scheme_name, sigma_coord,
                                             T_col.dtype))

        # mcfarlane (CAM6 gw_oro): reference interfaces, land fraction and
        # every state tracer (CAM diffuses all constituents) — see
        # mcfarlane_inputs.
        mcf_kw = mcfarlane_inputs(scheme_name, sigma_coord, mesh, nCells,
                                  nlev, state.tracers, T_col.dtype)
        if is_wms:
            area = jnp.asarray(mesh.areaCell).reshape(nCells)
            if is_combined:
                h_topo_col = _extract_subgrid_topo_stddev(mesh, nCells)
                gwd_out, gwd_spectrum_out = gwd_fn(
                    u_col, v_col, T_col, p_full_col, p_half_col,
                    z_full, z_half, rho, lat, dt, wcfg, spec_in,
                    h_topo_col=h_topo_col, mcfarlane_kwargs=mcf_kw,
                    wms_kwargs={"cell_area": area}, **e3sm_kw,
                )
            else:
                gwd_out, gwd_spectrum_out = gwd_fn(
                    u_col, v_col, T_col, p_full_col, p_half_col,
                    z_full, z_half, rho, lat, dt, wcfg, spec_in,
                    cell_area=area,
                )
        elif is_combined:
            # Stateless composite only (spectrum-carrying case raised above).
            # Orographic parts use the per-cell subgrid-topo stddev.
            h_topo_col = _extract_subgrid_topo_stddev(mesh, nCells)
            gwd_out, _ = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config, None,
                h_topo_col=h_topo_col, mcfarlane_kwargs=mcf_kw, **e3sm_kw,
            )
        elif is_orographic:
            h_topo_col = _extract_subgrid_topo_stddev(mesh, nCells)
            # e3sm_cam: E3SM driver-level oro landfrac scaling
            # (gw_drag.F90:904-906) + the frontal/convective source fields.
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
                h_topo_col=h_topo_col,
                **e3sm_kw, **mcf_kw,
            )
        elif scheme_name == "cam6_ridge":
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
                **ridge_inputs(scheme_name, mesh, nCells, nlev, state.tracers),
            )
        else:
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
            )

        du_cell = gwd_out.du_dt
        dv_cell = gwd_out.dv_dt
        dT_cell = gwd_out.dT_dt
        if _cell_winds:
            du_edge_normal, _dv_leaf = du_cell, dv_cell
        elif scheme_name == "cam6_ridge":
            # Heat (+ = warming) from the work on the edge winds the core carries,
            # as the turbulence bridge.  KNOWN DEFECT: the other schemes below
            # keep the cell-wind heat, so their edge budget does not close
            # (mcfarlane: -0.0007 to -0.0017 W/m2 on eight production states).
            du_edge_normal = cell_vector_to_edge_normal(
                du_cell, dv_cell, mesh,
                dp_cell=p_half_col[:, 1:] - p_half_col[:, :-1])
            dT_cell = dT_cell + (
                mpas_midpoint_work_heating(
                    u_edge, du_cell, dv_cell, du_edge_normal, mesh, dt)
                - ke_dissipation_heating(u_cell, v_cell, du_cell, dv_cell, dt))
            _dv_leaf = None
        else:
            # The shared projection (same plain two-cell mean and the same
            # operation order as the inline copy it replaces); under MPI it
            # takes the owners' cell values on the partition cut.
            du_edge_normal = cell_vector_to_edge_normal(du_cell, dv_cell, mesh)
            _dv_leaf = None

        zero_ps = jnp.zeros_like(p_s)
        tendencies = HydrostaticTendencies(
            du_dt=state.u.replace(data=du_edge_normal, name="du_dt_gwd"),
            dv_dt=(None if _dv_leaf is None
                   else state.v.replace(data=_dv_leaf, name="dv_dt_gwd")),
            dT_dt=state.T.replace(data=dT_cell, name="dT_dt_gwd"),
            dp_s_dt=state.p_s.replace(data=zero_ps, name="dp_s_dt_gwd"),
            dphis_dt=state.phis.replace(data=zero_ps, name="dphis_dt_gwd"),
            tracer_tendencies=_gwd_tracer_tendencies(gwd_out, state.tracers),
        )
        return tendencies, _gwd_carry_with_icon_sso(
            phys_state, scheme_name, gwd_out, gwd_spectrum_out)

    def reset_state():
        return None

    physics_fn.reset_state = reset_state
    physics_fn._projects_cell_winds = True
    return physics_fn


def _wms_with_launch_level(scheme_config, sigma_coord):
    """``scheme_config`` (IFSWMSConfig, or the composite's full config) with
    SUGWWMS's launch level set from ``sigma_coord`` at the standard surface
    pressure (SUSTA VP00; votes V5a, G3a), evaluated at trace time."""
    with jax.ensure_compile_time_eval():
        stpre = [float(x) for x in jnp.asarray(sigma_coord.pressure_at_full(
            jnp.asarray([constants.p_atm_std]))).reshape(-1)]
    lev = wms_launch_level(stpre)
    if hasattr(scheme_config, "ifs_wms"):
        return scheme_config._replace(
            ifs_wms=scheme_config.ifs_wms._replace(launch_level=lev),
            icon_wms=scheme_config.icon_wms._replace(launch_level=lev))
    return scheme_config._replace(launch_level=lev)


def _get_lat_hydrostatic(grid, ncol):
    """Extract latitude array for hydrostatic columns."""
    return jnp.asarray(grid.grid_lat).reshape(-1)[:ncol]


# ===========================================================================
# Non-hydrostatic Compressible Euler
# ===========================================================================

def _make_nonhydrostatic_gwd(
    gwd_config: GravityWaveDragConfig,
    dt: float,
) -> Callable:
    """Create GWD physics_fn for CompressibleEulerModel.

    Signature: (state, grid, height_coord, terrain_metric, phys_state=None)
               -> NonHydrostaticTendencies
    """
    scheme_name, gwd_fn, scheme_config = get_gwd_fn(gwd_config)
    is_prognostic = scheme_name == "prognostic_spectral"
    is_ml = scheme_name == "ml_emulator"
    # Composite (issue #834): sum multiple sources; thread the spectrum when a
    # prognostic_spectral part is present.
    is_combined = "+" in scheme_name
    combined_spectrum = is_combined and gwd_carries_spectrum(scheme_name)
    _ml_model_cache = [None]

    def physics_fn(
        state: NonHydrostaticState,
        grid: CubedSphereGrid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
        phys_state=None,
    ):
        gwd_spectrum_out = None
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
        exner = (p / constants.p_ref) ** constants.kappa
        T = theta_total * exner

        nlev = height_coord.n_levels
        shape_3d = theta_p.shape
        shape_w = state.w.data.shape
        shape_2d = state.phis.data.shape

        dims_3d = ("face", "x", "y", "level")
        dims_w = ("face", "x", "y", "level_half")
        dims_2d = ("face", "x", "y")
        dims_tr = ("face", "x", "y", "level", "tracer")

        ncol = shape_2d[0] * shape_2d[1] * shape_2d[2]
        # Pin defaulted allocations to the state precision so x64 zeros
        # do not silently widen the NH GWD tendency struct.
        _state_dtype = T.dtype
        _phis_dtype = state.phis.data.dtype

        if gwd_fn is None:
            tendencies = NonHydrostaticTendencies(
                du_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="du_dt_gwd", dims=dims_3d, units="m/s^2"),
                dv_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dv_dt_gwd", dims=dims_3d, units="m/s^2"),
                dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_gwd", dims=dims_w, units="m/s^2"),
                dtheta_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="dtheta_prime_dt_gwd", dims=dims_3d, units="K/s"),
                drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_gwd", dims=dims_3d, units="kg/m^3/s"),
                dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_gwd", dims=dims_2d, units="m^2/s^3"),
                dtracers_dt=Field(data=jnp.zeros_like(tracers), name="dtracers_dt_gwd", dims=dims_tr, units="1/s"),
            )
            return tendencies, gwd_spectrum_out

        # Terrain-aware heights and interface pressure.
        z_full = terrain_metric.z_full_3d.reshape(ncol, nlev)
        z_half = terrain_metric.z_half_3d.reshape(ncol, nlev + 1)
        p_half = reconstruct_half_level_pressure_hydrostatic(
            p_full=p,
            rho_full=rho_total,
            z_half=terrain_metric.z_half_3d,
        ).reshape(ncol, nlev + 1)

        T_col = T.reshape(ncol, nlev)
        u_col = u_data.reshape(ncol, nlev)
        v_col = v_data.reshape(ncol, nlev)
        p_full_col = p.reshape(ncol, nlev)
        rho_col = rho_total.reshape(ncol, nlev)

        lat = _get_lat_hydrostatic(grid, ncol)

        if is_combined:
            # Composite GWD (#834): sum orographic + non-orographic; thread the
            # spectrum when present.  NH drives orographic parts with the
            # scalar ``config.h_topo`` (h_topo_col=None), matching this
            # factory's single-scheme orographic path.
            spec_in = (
                _combined_spec_in(scheme_config, phys_state, ncol)
                if combined_spectrum else None
            )
            gwd_out, spec_new = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half,
                z_full, z_half, rho_col, lat, dt, scheme_config, spec_in,
            )
            if combined_spectrum:
                gwd_spectrum_out = spec_new
        elif is_prognostic:
            sc = scheme_config
            if phys_state is not None:
                spec_in = phys_state.gwd_spectrum
                if spec_in.shape[0] != ncol:
                    spec_in = jnp.full(
                        (ncol, sc.n_azimuths, sc.n_wavenumbers), sc.launch_flux
                    )
            else:
                spec_in = jnp.full(
                    (ncol, sc.n_azimuths, sc.n_wavenumbers), sc.launch_flux
                )
            gwd_out, spec_new = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half,
                z_full, z_half, rho_col, lat, dt, sc, spec_in,
            )
            gwd_spectrum_out = spec_new
        elif is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = GWDEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output,
                    key=key,
                )
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half,
                z_full, z_half, rho_col, lat, dt, scheme_config,
                _ml_model_cache[0],
            )
        else:
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half,
                z_full, z_half, rho_col, lat, dt, scheme_config,
            )

        du_dt = gwd_out.du_dt.reshape(shape_3d)
        dv_dt = gwd_out.dv_dt.reshape(shape_3d)
        dT_dt = gwd_out.dT_dt.reshape(shape_3d)
        dtheta_prime_dt = dT_dt / jnp.clip(exner, 1e-6, None)

        tendencies = NonHydrostaticTendencies(
            du_dt=Field(data=du_dt, name="du_dt_gwd", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=dv_dt, name="dv_dt_gwd", dims=dims_3d, units="m/s^2"),
            dw_dt=Field(data=jnp.zeros(shape_w, dtype=_state_dtype), name="dw_dt_gwd", dims=dims_w, units="m/s^2"),
            dtheta_prime_dt=Field(data=dtheta_prime_dt, name="dtheta_prime_dt_gwd", dims=dims_3d, units="K/s"),
            drho_prime_dt=Field(data=jnp.zeros(shape_3d, dtype=_state_dtype), name="drho_prime_dt_gwd", dims=dims_3d, units="kg/m^3/s"),
            dphis_dt=Field(data=jnp.zeros(shape_2d, dtype=_phis_dtype), name="dphis_dt_gwd", dims=dims_2d, units="m^2/s^3"),
            dtracers_dt=Field(data=jnp.zeros_like(tracers), name="dtracers_dt_gwd", dims=dims_tr, units="1/s"),
        )
        return tendencies, _gwd_carry_with_icon_sso(
            phys_state, scheme_name, gwd_out, gwd_spectrum_out)

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    return physics_fn


# ===========================================================================
# Spectral PE
# ===========================================================================

def _make_spectral_pe_gwd(
    gwd_config: GravityWaveDragConfig,
    dt: float,
) -> Callable:
    """Create GWD physics_fn for SpectralPEModel.

    Signature: (state, grid, sigma_coord, grid_fields=None, phys_state=None)
               -> SpectralHydrostaticState
    """
    scheme_name, gwd_fn, scheme_config = get_gwd_fn(gwd_config)
    is_prognostic = scheme_name == "prognostic_spectral"
    is_ml = scheme_name == "ml_emulator"
    is_orographic = gwd_scheme_is_orographic(scheme_name)
    # Composite (issue #834): sum multiple sources; thread the spectrum when a
    # prognostic_spectral part is present.
    is_combined = "+" in scheme_name
    combined_spectrum = is_combined and gwd_carries_spectrum(scheme_name)
    _ml_model_cache = [None]

    def physics_fn(state, grid, sigma_coord, grid_fields=None, phys_state=None):
        gwd_spectrum_out = None
        fields = grid_fields
        if fields is None:
            fields = spectral_pe_to_grid(state, grid, sigma_coord)
        u = fields['u']
        v = fields['v']
        T = fields['T']
        p_s = fields['p_s']

        nlev = sigma_coord.n_levels
        n_lat, n_lon = p_s.shape

        p_full = sigma_coord.pressure_at_full(p_s)
        p_half = sigma_coord.pressure_at_half(p_s)

        ncol = n_lat * n_lon
        T_col = T.reshape(ncol, nlev)
        u_col = u.reshape(ncol, nlev)
        v_col = v.reshape(ncol, nlev)
        p_full_col = p_full.reshape(ncol, nlev)
        p_half_col = p_half.reshape(ncol, nlev + 1)

        zero_3d = jnp.zeros_like(state.vor_hat.data)
        zero_2d = jnp.zeros_like(state.lnps_hat.data)

        if gwd_fn is None:
            tendencies = SpectralHydrostaticState(
                vor_hat=state.vor_hat.replace(data=zero_3d),
                div_hat=state.div_hat.replace(data=zero_3d),
                T_hat=state.T_hat.replace(data=jnp.zeros_like(state.T_hat.data)),
                lnps_hat=state.lnps_hat.replace(data=zero_2d),
                phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
            )
            return tendencies, gwd_spectrum_out

        # Read q_v from tracers when available so moist forms feed
        # N and ρ inside GWD (audit 2026-05-12 MEDIUM #8).
        q_v_col_gwd = None
        if hasattr(state, "tracers") and state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            # Tracer pytree carries gridded data; reshape to columns.
            q_v_col_gwd = _qv_data.reshape(ncol, nlev)
        z_full, z_half = _compute_heights_from_sigma(T_col, p_half_col, q_v=q_v_col_gwd)
        rho = _compute_rho(T_col, p_full_col, q_v=q_v_col_gwd)

        # Latitude from Gaussian grid
        lat = jnp.broadcast_to(grid.lat[:, None], (n_lat, n_lon)).reshape(ncol)
        # mcfarlane: reference interfaces, land fraction and every state
        # tracer (CAM diffuses all constituents) — see mcfarlane_inputs.
        _tracers = getattr(state, "tracers", None)
        mcf_kw = mcfarlane_inputs(scheme_name, sigma_coord, grid, ncol, nlev,
                                  _tracers, T_col.dtype)
        e3sm_ref_kw = e3sm_reference_inputs(scheme_name, sigma_coord,
                                            T_col.dtype)

        if is_combined:
            # Composite GWD (#834): sum orographic + non-orographic; thread the
            # spectrum when present.  Forward the per-column subgrid orography
            # to an orographic member (else it silently falls back to the scalar
            # config.h_topo though the driver loaded an SSO field for this grid).
            h_topo_col = _extract_subgrid_topo_stddev(grid, ncol)
            spec_in = (
                _combined_spec_in(scheme_config, phys_state, ncol)
                if combined_spectrum else None
            )
            gwd_out, spec_new = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config, spec_in,
                h_topo_col=h_topo_col, mcfarlane_kwargs=mcf_kw, **e3sm_ref_kw,
            )
            if combined_spectrum:
                gwd_spectrum_out = spec_new
        elif is_prognostic:
            sc = scheme_config
            if phys_state is not None:
                spec_in = phys_state.gwd_spectrum
                if spec_in.shape[0] != ncol:
                    spec_in = jnp.full(
                        (ncol, sc.n_azimuths, sc.n_wavenumbers), sc.launch_flux
                    )
            else:
                spec_in = jnp.full(
                    (ncol, sc.n_azimuths, sc.n_wavenumbers), sc.launch_flux
                )
            gwd_out, spec_new = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, sc, spec_in,
            )
            gwd_spectrum_out = spec_new
        elif is_ml:
            if _ml_model_cache[0] is None:
                key = jax.random.PRNGKey(scheme_config.seed)
                _ml_model_cache[0] = GWDEmulator(
                    scheme_config.n_input, scheme_config.n_hidden,
                    scheme_config.n_layers, scheme_config.n_output,
                    key=key,
                )
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
                _ml_model_cache[0],
            )
        elif is_orographic:
            h_topo_col = _extract_subgrid_topo_stddev(grid, ncol)
            extra = {}
            if scheme_name == "e3sm_cam":
                # E3SM driver-level oro landfrac scaling (gw_drag.F90:904-906);
                # only e3sm_cam_gwd accepts the kwarg.  Absent grid attribute
                # -> None -> no scaling (legacy behaviour).
                extra["land_frac_col"] = _extract_land_frac(grid, ncol)
            extra.update(mcf_kw)
            extra.update(e3sm_ref_kw)
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
                h_topo_col=h_topo_col,
                **extra,
            )
        else:
            gwd_out = gwd_fn(
                u_col, v_col, T_col, p_full_col, p_half_col,
                z_full, z_half, rho, lat, dt, scheme_config,
            )

        du_dt = gwd_out.du_dt.reshape(n_lat, n_lon, nlev)
        dv_dt = gwd_out.dv_dt.reshape(n_lat, n_lon, nlev)
        dT_dt = gwd_out.dT_dt.reshape(n_lat, n_lon, nlev)

        # Exact left-inverse of the dycore's wind synthesis: the plain
        # Bourke oc2/dmu analysis amplifies a pole-row tendency ~6x per
        # pass, which the macmic sub-cycle compounds into a blow-up (#976).
        dvor_hat, ddiv_hat = vordiv_from_uv_exact_3d(grid, du_dt, dv_dt)

        dT_hat = sh_analysis_3d(grid, dT_dt)

        tendencies = SpectralHydrostaticState(
            vor_hat=state.vor_hat.replace(data=dvor_hat),
            div_hat=state.div_hat.replace(data=ddiv_hat),
            T_hat=state.T_hat.replace(data=dT_hat),
            lnps_hat=state.lnps_hat.replace(data=zero_2d),
            phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
            tracers=_gwd_tracer_tendencies(gwd_out, _tracers),
        )
        return tendencies, _gwd_carry_with_icon_sso(
            phys_state, scheme_name, gwd_out, gwd_spectrum_out)

    def reset_state():
        _ml_model_cache[0] = None

    physics_fn.reset_state = reset_state
    return physics_fn
