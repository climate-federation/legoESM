"""Ocean state containers.

All states are registered as JAX pytrees via NamedTuple + Field,
consistent with ShallowWaterState, HydrostaticState, and
NonHydrostaticState in core/state.py.
"""

from __future__ import annotations

from typing import NamedTuple

from legoesm import constants
from legoesm.core.field import Field
from legoesm.core.ocean_constants import ConstantsConfig
from legoesm.ocean.eos import FreezingPointConfig

# Seawater freezing point in degC (model T is in degC), captured at MODULE scope
# where ``constants`` is the module.  Inside ``LatLonCGridOceanConfig`` the field
# ``constants: ConstantsConfig`` (defined mid-class) shadows the module name, so a
# field default cannot evaluate ``constants.T_freeze_ocean`` directly -- reference
# this module-level value instead.  = 271.35 - 273.15 = -1.8 C (no literal).
_T_FREEZE_OCEAN_C: float = constants.T_freeze_ocean - constants.T_freeze

# These integrators consume tracer_combine. Share the selection with validation
# and restart fingerprinting so an active choice is never normalised away.
TRACER_COMBINE_INTEGRATORS = ("leapfrog", "nemo_mlf")

# FLAT kwarg name -> ``ConstantsConfig`` field, for the #501-style routing that
# ``LatLonCGridOceanConfig.from_flat`` / ``replace_flat`` apply.  Within
# ``LatLonCGridOceanConfig`` (and the physics pipeline it propagates into) the
# ocean constants have exactly ONE storage -- ``LatLonCGridOceanConfig.constants``
# -- and these are the historical flat spellings that route into it (``omega``
# keeps its lower-case flat name while the storage field is ``Omega``).
#
# SCOPE, precisely (do not over-quote this as "the model has one c_sw"):
# ``FluxFeedbackConfig`` (physics/surface_forcing/config.py) DELIBERATELY carries
# its own ``c_sw``/``rho_0`` -- the Veros surface-forcing block owns ``cp_0``
# there, documented in its own docstring -- and nothing propagates ``constants``
# into it.  The single-surface guarantee here is about the dynamics/vertical-
# mixing read path (``compute_N2``, KPP/TKE, GM/Redi, PGF, barotropic), which is
# where the #1226 divergence lived.
CONSTANTS_FLAT_ALIASES: dict[str, str] = {
    "g": "g", "rho_0": "rho_0", "c_sw": "c_sw",
    "omega": "Omega", "R_earth": "R_earth",
}


def constants_equal(a, b) -> bool | None:
    """``a == b``, or ``None`` when a JAX tracer makes it undecidable.

    ``constants_config`` advertises ``g``/``rho_0``/``c_sw`` as differentiable
    pytree leaves, and the trainable-override doctrine (CLAUDE.md) applies
    overrides INSIDE the loss, so a pinned constant can legitimately be a
    tracer.  A plain Python ``if a != b`` on one raises
    ``TracerBoolConversionError`` (a ``TypeError`` subclass) and would make
    ``from_flat``/``replace_flat`` un-jittable -- they were tracer-safe before
    the single-surface refactor and must stay so.

    THE ONE RULE for the ``None`` (undecidable) case, applied at EVERY call
    site: **undecidable never discards a value the caller supplied.**  So:

      * "may I raise a conflict?"        -> ``is False``    (PROVEN to differ)
      * "may I skip work / keep a value?"-> ``is True``     (PROVEN equal)
      * "must I take the caller's value?"-> ``is not True`` (not proven equal)

    Never the bare truthiness.  Getting this backwards is a silent
    wrong-number: an earlier revision used ``is not False`` to decide "the
    physics block is on the defaults, adopt the model set", which under ``jit``
    threw away an explicitly pinned traced ``g`` and returned a different
    number with no error.
    """
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        # TypeError: TracerBoolConversionError et al. (a JAX tracer).
        # ValueError: "truth value of an array with more than one element is
        # ambiguous" -- a numpy/JAX ARRAY operand with >1 element makes
        # ``a == b`` an elementwise array, and ``bool()`` on that raises
        # ValueError, not TypeError. Before this widening that ValueError
        # escaped uncaught, breaking the "undecidable never discards a value
        # the caller supplied" contract documented above for any array-valued
        # constant.
        return None


def _reject_constant_conflicts(cc_explicit: ConstantsConfig,
                               flat_vals: dict, where: str) -> None:
    """Raise when an explicit ``constants=`` and flat kwargs PROVABLY disagree.

    ONE contract shared by ``from_flat`` and ``replace_flat`` (they used to have
    two: ``replace_flat`` rejected the mere PRESENCE of both spellings while
    ``from_flat`` rejected only a disagreement).  Two spellings that agree are
    redundant, not a bug; two that disagree are the silent-divergence bug, and
    are never resolved by a precedence rule.
    """
    bad = {n: (getattr(cc_explicit, n), v) for n, v in flat_vals.items()
           if constants_equal(getattr(cc_explicit, n), v) is False}
    if bad:
        raise ValueError(
            f"conflicting ocean constants passed to "
            f"LatLonCGridOceanConfig.{where}: flat kwarg vs constants= "
            "disagree on "
            + ", ".join(f"{n} (constants={a!r}, flat={b!r})"
                        for n, (a, b) in sorted(bad.items()))
            + ". Pass the value once."
        )


def physics_with_constants(physics, cc: ConstantsConfig):
    """Return ``physics`` carrying the model-level ``cc`` constants.

    ``OceanPhysicsConfig`` mirrors ``ConstantsConfig`` so the physics factories
    (KPP/TKE ``compute_N2``, the convection N^2 trigger) can read recipe-pinned
    constants.  The MODEL-level ``constants`` is authoritative -- a card that
    pins ``g`` on the model must not leave the physics pipeline on the default,
    which is exactly the divergence this routing exists to make impossible.

    A physics config that carries an explicitly-pinned, *different* set is a
    genuine contradiction (two constant systems in one model) and raises.  A
    physics config PROVABLY still on the ``ConstantsConfig()`` defaults is NOT a
    pin, so it is overwritten with ``cc``.

    UNDECIDABLE (traced) ``physics.constants`` is left ALONE -- see
    :func:`constants_equal`.  It reaches here only when the caller pinned it,
    and ``from_flat``/``replace_flat`` have already adopted that same object as
    the model-level ``cc``, so the identity short-circuit above normally fires;
    overwriting instead would silently substitute a different ``g`` under
    ``jit`` (and zero its gradient) with no error.
    """
    if physics is None or getattr(physics, "constants", None) is None:
        return physics
    if physics.constants is cc:
        return physics
    if constants_equal(physics.constants, ConstantsConfig()) is True:
        return physics._replace(constants=cc)      # provably on defaults
    if constants_equal(physics.constants, cc) is False:
        raise ValueError(
            "conflicting ocean constants: the model config carries "
            f"{cc} but its physics pipeline was pinned to "
            f"{physics.constants}. One model has ONE set of physical "
            "constants -- pass them once (model-level `constants=` or the "
            "flat g=/rho_0=/omega=/c_sw=/R_earth= kwargs) and let them "
            "propagate."
        )
    return physics                                  # already pinned to cc


#: Historical private spelling. The routing rule is now needed by a second
#: model as well, and this repository forbids importing a private symbol
#: across modules, so the function is public; this alias keeps the
#: white-box test that names the old spelling working.
_physics_with_constants = physics_with_constants


# ==============================================================================
# FV Ocean State (cubed-sphere)
# ==============================================================================

class OceanState(NamedTuple):
    """State for the ocean primitive equations on the cubed-sphere.

    3D fields: shape (6, n, n, nlev).
    2D fields: shape (6, n, n).

    Fields
    ------
    u : Field
        Zonal velocity [m/s]. Prognostic. Shape (6, n, n, nlev).
    v : Field
        Meridional velocity [m/s]. Prognostic. Shape (6, n, n, nlev).
    T : Field
        Potential temperature [degC]. Prognostic. Shape (6, n, n, nlev).
    S : Field
        Salinity [PSU]. Prognostic. Shape (6, n, n, nlev).
    eta : Field
        Sea surface height [m]. Prognostic. Shape (6, n, n).
    H_bathy : Field
        Bathymetry depth [m]. Static (positive downward). Shape (6, n, n).
    land_mask : Field
        Ocean mask. Static. 1=ocean, 0=land. Shape (6, n, n).
    heat_residual : Field or None
        Frictional heat not yet registered in ``T`` [K m], per column,
        shape (6, n, n).  The cube barotropic's round-trip KE sink adds
        to it; :meth:`OceanModel.step` moves into ``T`` whatever the
        storage dtype can represent and carries the rest (RULE 0: a sub-ulp
        heating is not lost at the fp32 storage cast).  Prognostic carry.
    """
    u: Field
    v: Field
    T: Field
    S: Field
    eta: Field
    H_bathy: Field
    land_mask: Field
    heat_residual: Field | None = None
    # What the storage precision of T and S dropped, cell by cell (fp32 only,
    # ``legoesm.ocean.tracer_remainder``): the tracers are T + T_lo, S + S_lo.
    T_lo: Field | None = None
    S_lo: Field | None = None


class OceanTendencies(NamedTuple):
    """Tendencies for the ocean primitive equations.

    Same structure as OceanState. Static fields (H_bathy, land_mask)
    have zero tendencies, matching the phis pattern in the atmosphere.

    K_v / A_v are optional interface-level diffusivity / viscosity
    profiles populated by the physics function when
    ``implicit_vertical_mixing`` is enabled.  Shape
    ``(..., nlev-1)`` at interior interfaces, or None.
    """
    du_dt: Field
    dv_dt: Field
    dT_dt: Field
    dS_dt: Field
    deta_dt: Field
    dH_bathy_dt: Field
    dland_mask_dt: Field
    K_v: object = None   # tracer diffusivity at interfaces [m²/s]
    A_v: object = None   # momentum viscosity at interfaces [m²/s]
    # the part of dT_dt / dS_dt that is not transport by the resolved flow
    # (mixing + physics), for a step that transports tracers in flux form
    dT_source: object = None
    dS_source: object = None
    # Friction part of du_dt / dv_dt (all of it but the surface stress): its
    # work comes back as heat.
    du_friction: object = None
    dv_friction: object = None
    # Baroclinic pressure force: the step compares its work with the potential
    # energy the tracer transport releases.
    du_pressure: object = None
    dv_pressure: object = None
    # share of dT_dt / dS_dt [K/s, psu/s] exchanged within the ocean (all mixing);
    # the water it lifts is paid with heat
    dT_mixing: object = None
    dS_mixing: object = None


class OceanSurfaceForcing(NamedTuple):
    """External atmospheric/surface forcing data for ocean physics.

    Carries coupler-provided fields into the ocean physics pipeline.
    All fields are optional (None means not available).  Shape of 2D
    fields matches the horizontal grid; 3D fields add a level axis.

    Fields
    ------
    sw_down : array or None
        Downwelling shortwave at sea surface [W/m²].  Needed for
        subsurface SW penetration heating.
    q_net : array or None
        Net surface heat flux (positive into ocean) [W/m²].
    tau_x, tau_y : array or None
        Geographic east/north atmospheric surface wind stress components [Pa].
    tau_i_native, tau_j_native : array or None
        Optional grid-native, on-ocean stress at T points [Pa].  This pair is
        for source-defined ocean forcing that already lives in the model
        referential (for example NEMO ``usrdef_sbc``); when present it avoids a
        lossy native→geographic→native round trip.  Both must be supplied.
    utau_u_native, vtau_v_native : array or None
        Optional grid-native, on-ocean stress at U/V faces [Pa] (NEMO
        ``sbcmod.F90:565-570`` ``utauU, vtauV``, interpolated once from T
        points with coastal unmasking).  Both must be supplied together; when
        present, ``surface_stress_faces`` consumes them directly without a
        second T->U/V interpolation or coastal unmasking.
    freshwater : array or None
        Net freshwater flux into ocean (P - E + R + M) [kg/m²/s].
    salt_flux : array or None
        REAL salt-mass flux into the ocean [kg(salt)/m²/s, positive = salt INTO
        ocean], e.g. sea-ice brine rejection on freeze.  Applied to the top
        layer salinity as dS/dt = salt_flux*1e3/(rho_0*dz_0); distinct from the
        ``freshwater`` (virtual-salt dilution) channel.
    chl : array or None
        Surface chlorophyll [mg/m³] for the RGB shortwave-penetration scheme
        (``ShortwavePenetrationConfig.scheme`` is ``"rgb_chl"`` or the
        source-named ``"nemo_qsr_rgb"``).  2D horizontal
        field; ``None`` when the two-band Jerlov scheme is in use.
    q_prescribed : array or None
        Prescribed part of the surface heat flux [W/m², positive into ocean]
        consumed ONLY by the ``"flux_feedback"`` surface-forcing scheme
        (Veros global_4deg ``qnet``).  Kept separate from ``q_net`` so the
        feedback scheme owns the TOTAL heat in one place (ice mask) and so
        the prescribed-channel ``c_sw`` seam is not double-counted — leave
        ``q_net=None`` when using ``flux_feedback``.
    q_feedback : array or None
        Linear SST-feedback (piston) coefficient [W/m²/K, ≥ 0 damps] for the
        ``"flux_feedback"`` scheme (Veros ``qnec``).  Heat contribution is
        ``q_feedback · (T_feedback_target − T_surf)``.
    T_feedback_target : array or None
        Target SST [°C] for the ``q_feedback`` term (Veros ``sst_clim``,
        monthly-interpolated by the driver/harness).
    S_restore_target : array or None
        Target SSS [PSU] for the ``flux_feedback`` scheme's surface-salinity
        restoring (Veros ``sss_clim``).
    q_solar : array or None
        Penetrative SOLAR component of the surface heat flux [W/m², positive
        into ocean] consumed ONLY by the ``"flux_feedback"`` scheme when
        ``FluxFeedbackConfig.penetrative_shortwave=True`` (Veros
        global_flexible / global_1deg ``qsol``).  Deposited through the water
        column with the shared two-band Jerlov profile
        (``shortwave_penetration_tendency``, water type from
        ``FluxFeedbackConfig.shortwave_water_type``; type "I" = exactly the
        Veros literals R=0.58, ζ1=0.35 m, ζ2=23.0 m).

        HEAT-OWNERSHIP CONTRACT (no double counting): when ``q_solar`` is
        provided, ``q_prescribed`` must carry the NON-SOLAR remainder only
        (harness: ``q_prescribed = qnet_total − qsol``).  legoESM deposits
        100% of ``q_solar`` in the column with the I(0)=1 surface convention;
        Veros instead keeps the solar-inclusive total in ``qnet`` and applies
        a zero-column-sum redistribution built with pen(0)=0 — the two are
        algebraically identical cell by cell (top cell receives
        ``qnet_total − qsol·I(z₁)`` either way, deeper cells receive the same
        interface-flux differences, and both catch the residual light in the
        deepest grid cell).  The simple ice mask is evaluated on the TOTAL
        flux ``q_prescribed + feedback + q_solar`` (= Veros's
        ``forc_temp_surface`` whose qnet includes solar) and zeroes the
        surface deposit AND the full solar column (Veros ``ice[..., None]``).
        Mixing ``q_solar`` with the ``sw_down``/``q_net`` channels raises at
        trace time.
    S_restore_piston : array or None
        Per-cell PISTON VELOCITY [m/s] for the ``flux_feedback`` scheme's
        surface-salinity restoring (EXT-N3; Veros north_atlantic ``sss_rest``
        = forcing-file field / 100, ``north_atlantic.py:245-249`` — per-cell,
        monthly; interpolation to the current time is driver/harness work,
        this channel is per-step traced).  When given (requires
        ``FluxFeedbackConfig.salt_restore_piston=True`` and
        ``S_restore_target``), the restoring rate becomes

            dS/dt = S_restore_piston · (S_restore_target − S_surf) / dz₀

        (Veros ``forc_salt_surface = sss_rest·(sss_clim − S)·maskT``
        [PSU·m/s], ``north_atlantic.py:336-340``, divided by the top-cell
        thickness in the implicit RHS, ``core/thermodynamics.py:282``),
        REPLACING the scalar ``1/tau_restore_s`` form.  Passing it without
        the config gate (or relying on the scalar while the gate is on)
        raises at trace time — never a silent fallback.  The ice mask zeroes
        this rate exactly like the scalar form (Veros zeroes
        forc_salt_surface, ``north_atlantic.py:342-344``).
    q_water_dilution : array or None
        The part of ``q_net`` [W/m², positive into ocean] that only pays for the
        temperature dilution by rain and evaporation: ``(P - E) c_sw SST``, for a
        ``q_net`` that holds the heat of that water.  Vertical mixing subtracts it
        (evaporation at SST changes no temperature, so it is no cooling); the heat
        budget does not.  ``None``: nothing is subtracted.
    """
    sw_down: object = None       # jnp.ndarray | None
    q_net: object = None         # jnp.ndarray | None
    tau_x: object = None         # jnp.ndarray | None
    tau_y: object = None         # jnp.ndarray | None
    freshwater: object = None    # jnp.ndarray | None
    salt_flux: object = None     # jnp.ndarray | None  (real salt mass, kg/m2/s)
    chl: object = None           # jnp.ndarray | None  (surface chlorophyll, mg/m3)
    # --- "flux_feedback" scheme channels (None ⇒ inert; see docstring) ---
    q_prescribed: object = None        # jnp.ndarray | None  [W/m²]
    q_feedback: object = None          # jnp.ndarray | None  [W/m²/K]
    T_feedback_target: object = None   # jnp.ndarray | None  [°C]
    S_restore_target: object = None    # jnp.ndarray | None  [PSU]
    q_solar: object = None             # jnp.ndarray | None  [W/m²] (penetrative)
    S_restore_piston: object = None    # jnp.ndarray | None  [m/s] (per-cell SSS piston)
    q_water_dilution: object = None    # jnp.ndarray | None  [W/m²] (see docstring)
    taum: object = None                # jnp.ndarray | None  [Pa] surface stress
                                       # MODULUS override for the TKE surface
                                       # input (NEMO taum channel — e.g. the
                                       # DINO usrdef x1.3 westerly boost that
                                       # feeds TKE but NOT the momentum
                                       # stress).  None -> |(tau_x, tau_y)|.
    ice_concentration: object = None   # jnp.ndarray | None  [0-1] sea-ice areal
                                       # fraction from the coupler, consumed by
                                       # the TKE closure's under-ice (1-fi)
                                       # attenuation of the lc/etau wave-TKE
                                       # sources (TKEConfig.eice=1; NEMO
                                       # nn_eice).  None ⇒ no attenuation.
    tau_u_face: object = None          # jnp.ndarray | None [Pa], on-ocean,
                                       # grid-native stress AT the u faces
                                       # (n_lat, n_lon+1), and tau_v_face at the
                                       # v faces (n_lat+1, n_lon): taken as the
                                       # momentum stress without interpolation
                                       # (ROMS and CROCO sustr/svstr).  tau_x and
                                       # tau_y stay the T-point fields of the
                                       # friction velocity.  Both or neither.
    tau_v_face: object = None
    tau_i_native: object = None        # jnp.ndarray | None [Pa], on-ocean i
    tau_j_native: object = None        # jnp.ndarray | None [Pa], on-ocean j
    runoff_tracer_content: object = None
    # (T_content, S_content) pair | None -- the TRACER CONTENT carried by
    # river runoff, NEMO ``rnf_tsc`` [K.m/s and PSU.m/s] (``sbcrnf.F90``
    # ``rnf_tsc(:,:,jp_tem) = MAX(sst_m, 0)*rnf*r1_rho0`` and its salinity
    # twin, which is ``zrnf_sal*rnf*r1_rho0`` with ``zrnf_sal = 0``).  The
    # deposit is ``content / h_rnf`` on levels 1..nk_rnf (``trasbc.F90``
    # river-runoff block), and with neither depth option selected NEMO's
    # surface arm sets ``nk_rnf = 1`` and ``h_rnf`` = the LIVE top-cell
    # thickness, so the whole content lands in the top cell.
    #
    # This is the runoff's HEAT/SALT channel and is DISTINCT from its MASS
    # channel (``FreshwaterForcing.runoff`` -> the horizontal-divergence
    # source, ``sbcrnf.F90:253-260``) and from the depth-spreading virtual
    # salt helper (``freshwater.runoff_spread_virtual_salt_tendency_3d``).
    # ``None`` -> no runoff tracer source, which is every card that does not
    # supply one.
    q_nonsolar: object = None
    # NEMO's non-solar surface heat flux ``qns`` [W/m2, positive into ocean].
    # This is the stage-3 source operand written by tra_sbc before runoff and
    # penetrative shortwave are accumulated; it remains separate from q_net
    # so the NEMO written order can be reproduced without reconstructing it.
    salt_flux_sfx: object = None
    # jnp.ndarray | None [g/m^2/s], NEMO ``sfx`` as recorded.  Read only by
    # ``rk3_stage3_salt_nemo_written`` (trasbc.f90:308 ``sfx*z1_rho0_e3t``);
    # ``1e3*(1e-3*sfx)`` through ``salt_flux`` is not bitwise ``sfx``.
    ice_ocean_top_drag_rCdu: object = None
    # jnp.ndarray | None [m/s], NEMO ``rCdU_ice`` at T points.  This is the
    # already-density-normalised, non-positive coefficient produced by SI3;
    # the G5 identity carries it from the post-SI3 record rather than
    # rebuilding it from ice state.  Read only when
    # ``implicit_ice_ocean_top_drag=True``; a selected path refuses None.
    ice_mean_thickness_hm_i: object = None
    # jnp.ndarray | None [m], SI3's mean ice thickness ``hm_i`` at T points.
    # Read only by ``TKEConfig.nemo_mxlice=2`` (zdftke.f90:620-623); that
    # selection refuses None.
    geothermal_heat_flux_mwm2: object = None
    # jnp.ndarray | None [mW/m^2], NEMO ``sn_qgh`` variable ``heatflow``.
    # Read only by ``rk3_stage3_geothermal_nemo_written``.  Native file units
    # are retained so the production path executes trabbc.f90's written
    # ``* 1.e-3`` conversion rather than pre-converting outside the model.
    utau_u_native: object = None       # jnp.ndarray | None [Pa], NEMO utauU at U faces
    vtau_v_native: object = None       # jnp.ndarray | None [Pa], NEMO vtauV at V faces


class OceanConfig(NamedTuple):
    """Configuration for the ocean model."""
    g: float = constants.g
    rho_0: float = constants.rho_ocean
    A_h: float = 1.0e4           # Horizontal viscosity [m^2/s]
    K_h: float = 0.0           # Horizontal tracer diffusivity [m^2/s]
    A_v: float = 1.0e-3          # Vertical viscosity [m^2/s]
    K_v: float = 1.0e-4          # Vertical tracer diffusivity [m^2/s]
    n_barotropic_substeps: int = 30
    hyperdiff_coeff: float = 0.0
    use_conservation_fixer: bool = False
    fix_volume: bool = True
    fix_heat: bool = True
    fix_salt: bool = True
    # Bottom drag (mirror of LatLonCGridOceanConfig). ``bottom_drag_r > 0``
    # enables linear drag ``du/dt|_drag = -r*u/h_bot`` on the bottom
    # cell; setting ``bottom_drag_bg_velocity > 0`` lifts it to the
    # MOM6 quadratic-with-floor form. ``bottom_drag_bbl_thickness > 0``
    # spreads the drag over a fixed Ekman thickness (Killworth &
    # Edwards 1999) instead of dumping it into a possibly very thin
    # partial cell.
    bottom_drag_r: float = 0.0
    bottom_drag_bg_velocity: float = 0.0
    bottom_drag_bbl_thickness: float = 0.0
    # NEMO zdfdrg drag laws (mirror of DynBottomDragConfig; see there):
    # "legacy" keeps the r/bg_velocity path bit-exact; "nemo_quadratic" /
    # "nemo_loglayer" compute r = Cd·√(u²+v²+ke0) from the bottom-cell
    # speed (loglayer: Cd = clip((κ/ln(½h_bot/z0))², cd0, cdmax)).
    bottom_drag_scheme: str = "legacy"
    bottom_drag_cd0: float = 1.0e-3     # NEMO rn_Cd0 [-]
    bottom_drag_cdmax: float = 0.1      # NEMO rn_Cdmax [-]
    bottom_drag_z0: float = 3.0e-3      # NEMO rn_z0 [m]
    bottom_drag_ke0: float = 2.5e-3     # NEMO rn_ke0 [m²/s²]
    # NEMO rn_Uc0 [m/s], the reference velocity of the LINEAR law
    # (zdfdrg np_lin: rCdU_bot = -rn_Cd0*rn_Uc0, constant in time).
    # Read by 'nemo_linear' only; namelist_ref &namdrg_bot:835.
    bottom_drag_uc0: float = 0.4
    # smc03 PGF: use the 3-point 2nd-order backward bottom-cell density slope
    # (curvature-accurate under a pressure-dependent EOS) instead of the
    # O(dz)-biased one-sided slope.  Default False keeps the proven smc03 path
    # bit-exact; opt-in for the cubed-sphere cold-start over steep partial cells.
    smc03_bottom_2nd_order: bool = False
    # 2-D Laplacian damping used in barotropic subcycling.
    # Per-substep coefficient is alpha * (dt_s / dt_ref) * area * laplacian(...),
    # so the damping is explicitly dt-scaled and tunable.
    # Cubed-sphere default is higher (0.05) than other grids (0.01)
    # to suppress the face-boundary feedback instability.  See #100.
    barotropic_diffusion_alpha: float = 0.05
    barotropic_diffusion_dt_ref: float = 60.0
    # Optional runtime state checks for debugging/regression hardening.
    enable_runtime_checks: bool = False
    min_water_column_m: float = 0.5
    max_abs_eta_m: float = 1.0e4
    temperature_min_c: float = -5.0
    temperature_max_c: float = 45.0
    salinity_min_psu: float = 0.0
    salinity_max_psu: float = 50.0
    differentiable_barotropic: bool = False  # Use lax.scan (grad-compatible) vs fori_loop (faster)
    div_damp_2: float = 0.0   # 2nd-order divergence damping [m²/s] (FV discretization)
    div_damp_4: float = 0.0   # 4th-order divergence damping [m⁴/s] (FV discretization)
    physics: object = None  # OceanPhysicsConfig or None (legacy mode)
    # Baroclinic time integrator for the explicit (slow) momentum+tracer update
    # in OceanModel.step.  Forward-Euler (default) cannot carry a realistic WOA
    # cold-start (violent geostrophic adjustment -> grid-scale blowup, the same
    # gap RK3 closed for the lat-lon C-grid tripole). "rk3" wraps the baroclinic
    # update in 3-stage SSP-RK3 (3x tendency cost); the barotropic substeps run
    # once afterward as before.
    baroclinic_rk3: bool = False
    # Per-step velocity ceiling [m/s] (0 = off). Pragmatic stabiliser for the
    # quasi-uniform cube: sub-grid marginal-sea fronts spin up uncarriable jets;
    # clipping |u|,|v| bounds them (open ocean untouched) for a caveated comparison.
    # The momentum it cuts goes to the slower layers of the column, the kinetic energy
    # warms it.  It cannot slow the depth mean: above the ceiling the column moves at it.
    velocity_ceiling: float = 0.0
    eos: str = "wright"    # "wright" or "linear"
    eos_linear: object = None  # LinearEOSConfig when eos="linear"
    # Partial-cell horizontal pressure-gradient scheme on the cd-grid AL
    # corners (only active with an OceanPartialCellCoordinate; pure z* runs
    # always use the along-level gradient + ``-g rho' grad(depth)``).  ``"adcroft"``: Adcroft & Campin 2004
    # LINEAR depth-shift correction added to the plain AL gradient of p'.
    # ``"smc03"``: full Shchepetkin & McWilliams 2003 density-Jacobian PGF
    # (harmonic-mean monotonized slope reconstruction).  The linear Adcroft
    # correction leaves a 2nd-order residual for a vertically-stratified
    # rest column over partial topography (the spurious bottom-trapped PGF
    # that seeds the cube cold-start blowup); smc03 reconstructs ρ(z) so
    # adjacent shifted-centroid columns evaluate pressure identically and
    # the rest-state PGF vanishes.  Mirrors the proven latlon/tripole path
    # (which default to "smc03").
    pgf_scheme: str = "adcroft"
    # Cube barotropic: the FV3 duo km=1 acoustic stepper (the ONLY cubed-
    # sphere SW core; legoesm.ocean.dynamics.barotropic_duo; needs the
    # gnomonic_ed grid).  "a_grid"/"c_grid" (non-duo cube solvers) and the
    # legacy "fv3sw"/"fv3edge" are refused by OceanModel.
    barotropic_staggering: str = "fv3_duo"
    # Its SW deck = the production duo SW deck of the atmosphere matrix
    # (SW_CFG_CASE8: hord 8, del-6 nord 2, vorticity damping off) with:
    barotropic_duo_d4_bg: float = 0.12   # del-6 divergence damping (FV3 d4_bg)
    barotropic_duo_nord: int = 2         # divergence-damping order (FV3 nord)
    barotropic_duo_beta: float = 0.4     # PG off-centering (FV3 beta; CUBE_PGRAD_BETA)
    barotropic_duo_d_ext: float = 0.0    # external-mode damping (FV3 d_ext)
    # cd-grid tracer transport: heat and salt move in flux form with the
    # volumes the free-surface solver moved (ocean.dynamics.
    # tracer_transport_cdgrid): content conserved to round-off, a uniform
    # tracer stays uniform.  False = old operator, neither (a 3 K wave gained
    # 3.5e-6 of the heat in 20 x 600 s, ~50 W/m2; uniform 35 psu drifted
    # ~3e-2 psu in 10 x 300 s on C8).
    tracer_advection_constant_preserving: bool = True
    # cd-grid horizontal tracer diffusion: C-grid compact, thickness-weighted
    # Laplacian with land/seafloor faces closed (no flux), so basins split by a
    # one-cell land strip do not exchange tracer (the A-grid centred Laplacian
    # reads two cells away: 2.0e-10 psu/s across the strip per psu on C8 at
    # K_h=1e3) and diffusion conserves h-weighted content to round-off.  Subcycled to a static, monotone
    # substep count from K_h, dt and the grid, so it is stable at any K_h*dt.
    # False = old operator.
    tracer_diffusion_no_flux_coast: bool = True


# ==============================================================================
# Spectral Ocean State (Gaussian grid)
# ==============================================================================

class SpectralOceanState(NamedTuple):
    """State for the spectral ocean primitive equations.

    3D spectral fields: shape (n_sh, nlev) complex.
    2D spectral fields: shape (n_sh,) complex.
    Grid-space mask: shape (n_lat, n_lon) float.

    Fields
    ------
    vor_hat : Field
        Vorticity spectral coefficients. Shape (n_sh, nlev).
    div_hat : Field
        Divergence spectral coefficients. Shape (n_sh, nlev).
    T_hat : Field
        Temperature spectral coefficients. Shape (n_sh, nlev).
    S_hat : Field
        Salinity spectral coefficients. Shape (n_sh, nlev).
    eta_hat : Field
        Sea surface height spectral coefficients. Shape (n_sh,).
    H_bathy_hat : Field
        Bathymetry spectral coefficients. Static. Shape (n_sh,).
    land_mask_grid : Field
        Ocean mask in grid space. Static. Shape (n_lat, n_lon). 1=ocean.
    """
    vor_hat: Field
    div_hat: Field
    T_hat: Field
    S_hat: Field
    eta_hat: Field
    H_bathy_hat: Field
    land_mask_grid: Field
    # What the storage precision of T and S dropped, cell by cell (fp32 only,
    # ``legoesm.ocean.tracer_remainder``): T_hat + T_hat_lo.
    T_hat_lo: Field | None = None
    S_hat_lo: Field | None = None


class SpectralOceanConfig(NamedTuple):
    """Configuration for the spectral ocean model."""
    g: float = constants.g
    rho_0: float = constants.rho_ocean
    A_h: float = 1.0e4
    K_h: float = 0.0
    A_v: float = 1.0e-3
    K_v: float = 1.0e-4
    # Reserved for future split-explicit spectral stepping; currently ignored.
    n_barotropic_substeps: int = 1
    hyperdiff_coeff: float = 1.0e15
    hyperdiff_order: int = 2
    # Biharmonic hyperdiffusion on eta (SSH) to stabilise the barotropic
    # gravity-wave mode under unsplit SSP-RK3 time stepping.  Without this,
    # high-wavenumber barotropic modes exceed the RK3 imaginary-axis stability
    # limit (|omega*dt| > ~1.73) and amplify, producing SSH amplitudes ~12x
    # larger than split-explicit solvers.  Uses the same ``hyperdiff_order``
    # as the 3D fields.  Set to 0 to disable.
    eta_hyperdiff_coeff: float = 2.5e18
    use_conservation_fixer: bool = False
    min_water_column_m: float = 0.5
    time_integrator: str = "ssp_rk3"
    eos: str = "wright"
    eos_linear: object = None
    # Kinetic energy removed by friction, and surface-height energy removed by
    # eta_hyperdiff, warm the water column they left (energy conservation).
    frictional_heating: bool = True


# ==============================================================================
# Lat-Lon C-Grid FV Ocean State
# ==============================================================================

class LatLonCGridOceanState(NamedTuple):
    """State for the lat-lon C-grid finite-volume ocean primitive equations.

    Velocities live on cell faces (Arakawa C-grid staggering):
    - u at east/west faces (lon interfaces): shape (n_lat, n_lon+1, nlev)
    - v at north/south faces (lat interfaces): shape (n_lat+1, n_lon, nlev)

    Scalars live at cell centers:
    - eta, T, S, H_bathy, land_mask: shape (n_lat, n_lon [, nlev])

    Face masks (u_mask, v_mask) are derived from the cell-center land_mask:
    a face is wet (mask=1) only if both adjacent cells are wet.

    Fields
    ------
    u : Field
        Zonal velocity at lon interfaces [m/s]. Shape (n_lat, n_lon+1, nlev).
    v : Field
        Meridional velocity at lat interfaces [m/s]. Shape (n_lat+1, n_lon, nlev).
    T : Field
        Potential temperature [degC]. Shape (n_lat, n_lon, nlev).
    S : Field
        Salinity [PSU]. Shape (n_lat, n_lon, nlev).
    eta : Field
        Sea surface height [m]. Shape (n_lat, n_lon).
    H_bathy : Field
        Bathymetry depth [m]. Static (positive downward). Shape (n_lat, n_lon).
    land_mask : Field
        Ocean mask at cell centers. Static. 1=ocean, 0=land. Shape (n_lat, n_lon).
    u_mask : Field
        Ocean mask at u-points (lon interfaces). Shape (n_lat, n_lon+1).
    v_mask : Field
        Ocean mask at v-points (lat interfaces). Shape (n_lat+1, n_lon).
    w : Field
        Vertical velocity [m/s]. Shape (n_lat, n_lon, nlev). Diagnostic field computed from flux divergence.
    uu_b, vv_b : Field or None
        NEMO's prognostic depth-mean velocity at U/V faces [m/s].  These are
        the current whole-step ``Kbb`` values and are populated only by cards
        selecting the NEMO WS-RK3 identity.  ``None`` on every other recipe
        means the pair contributes no array leaves to its pytree.
    T_som : Field or None
        SOM (Prather 1986) moments for temperature. Shape (n_lat, n_lon, nlev, 9).
        Order: [sx, sy, sz, sxx, syy, szz, sxy, sxz, syz].
        None when tracer_advection != "som".
    S_som : Field or None
        SOM (Prather 1986) moments for salinity. Same shape and order as T_som.
    """

    u: Field
    v: Field
    T: Field
    S: Field
    eta: Field
    H_bathy: Field
    land_mask: Field
    u_mask: Field
    v_mask: Field
    w: Field
    # NEMO key_RK3 carries the external mode as prognostic state, independently
    # of the 3-D velocity: oce.F90:39,99 declares uu_b/vv_b; dynspg_ts.F90:
    # 484-500 reads Kmm/Kbb to seed the window and :857-897 writes Kaa; the
    # final stprk3.F90:213 Naa/Nbb swap promotes that pair to the next step.
    # Both members are present or absent together.  None is deliberately the
    # default so non-NEMO recipes gain no array pytree leaf.
    uu_b: object = None
    vv_b: object = None
    T_som: object = None
    S_som: object = None
    T_flux_div_prev: object = None  # Previous advection flux divergence for T (AB2 only)
    S_flux_div_prev: object = None  # Previous advection flux divergence for S (AB2 only)
    # Prognostic eddy kinetic energy [m^2/s^2], 2-D Field (n_lat, n_lon), used only
    # when the prognostic-EKE GM closure is active (config.gm_redi.eke not None).
    # Default None -> inert (no EKE): zero behaviour change for existing configs.
    eke: object = None
    # Prognostic turbulent kinetic energy [m^2/s^2] at the interior interfaces
    # (W-grid), 3-D Field (n_lat, n_lon, nlev-1), used only when the prognostic
    # TKE vertical-mixing closure is active (vertical_mixing.tke.prognostic=True).
    # Carried across model steps: each step runs ONE backward-Euler TKE solve
    # (dt = dt_mom) seeded from this field and stores the updated TKE back.
    # Default None -> inert (Mode-B diagnostic chain): zero behaviour change.
    tke: object = None
    # NEMO TKE-closure coefficient memory (avm_k/avt_k). These are the
    # post-tke_avn closure values, before EVD/IWM composition, carried to the
    # next step when tke_preclosure_coeff_source="carried_previous_step".
    tke_avm: object = None
    tke_avt: object = None
    # NEMO's SAVE'd ``dissl`` = sqrt(en)/zmxld closure memory.  The literal
    # zdftke matrix/RHS consumes this carried value before post-solve tke_avn
    # overwrites it; None remains inert on every non-literal card.
    tke_dissl: object = None
    # Surface W-level avm_k used by NEMO's z=0 TKE matrix/wave denominator.
    tke_avm_surface: object = None
    # Prior-step ADVECTIVE TKE tendency [m^2/s^3] at the interior interfaces
    # (W-grid), 3-D Field (n_lat, n_lon, nlev-1) — the Adams-Bashforth history
    # dtke^{n-1} for the prognostic-TKE superbee advection (Veros vs.dtke,
    # tke.py:292-323), used only when vertical_mixing.tke.advection_scheme !=
    # "none" (requires prognostic=True). None on the first step => the AB2
    # increment uses a zero previous tendency, exactly like Veros's
    # zero-initialised dtke[taum1]. Default None -> inert: zero behaviour change.
    dtke: object = None
    # Carried EKE dissipation rate [m^2/s^3] at the interior interfaces (W-grid),
    # 3-D Field (n_lat, n_lon, nlev-1). Populated by the 3-D EKE step (Veros
    # eke_diss_iw, run in the GM/Redi stage) and consumed WITHIN THE SAME step by
    # the prognostic TKE source when vertical_mixing.tke.source_eke_diss=True
    # (the TKE source reads state_new.eke_diss — this step's EKE update — since
    # the implicit-vmix TKE solve runs after GM/Redi, matching Veros's same-step
    # eke->tke ordering). The CARRIED value on state is only the fallback when a
    # step produces none (e.g. the 2-D EKE path). Default None -> inert: zero
    # behaviour change.
    eke_diss: object = None
    # Prior EXPLICIT increment ΔX_expl^{n-1} for the AB2 outer integrator
    # (config.outer_integrator == "ab2"): the explicit-only forward-Euler increment
    # (advection, GM/Redi, lateral friction, Coriolis, barotropic solve, freshwater)
    # WITHOUT the implicit vertical mixing — implicit mixing is applied once, after
    # the AB2 extrapolation, and is NOT carried. Split free-surface AB2 tracers store
    # Δ(h·tracer)/h_arrival; unsplit AB2 stores concentration increments. With a
    # rigid lid the two forms coincide. u/v store the BAROCLINIC-deviation explicit
    # increment (the barotropic mode is kept from the barotropic solve, un-AB2'd).
    # Default None -> inert
    # (forward-Euler): zero behaviour change.
    T_incr_prev: object = None
    S_incr_prev: object = None
    u_incr_prev: object = None
    v_incr_prev: object = None
    # External part of the previous AB2 explicit increment: (heat [K m],
    # salt [PSU m]), stacked (lat, lon, 2). Transport drift in T/S_incr_prev
    # cannot be used to recover this budget. Zero at a cold start.
    fixer_forcing_prev: object = None
    # NEMO Modified-Leap-Frog "before" state Nbb (t-dt) for
    # outer_integrator="leapfrog": the previous-step (Robert-Asselin-filtered)
    # now-fields, carried so the leapfrog explicit combine X(Naa)=X(Nbb)+2dt·RHS
    # and the Asselin filter X(Nnn)+=gamma·(X(Nbb)-2X(Nnn)+X(Naa)) have their
    # third time level. None on the very first step -> a forward-Euler start
    # (NEMO l_1st_euler) which then POPULATES these with the pre-step now-state.
    # Default None -> inert (forward-Euler/AB2 paths never read them): zero
    # behaviour change for existing configs.
    u_before: object = None
    v_before: object = None
    T_before: object = None
    S_before: object = None
    eta_before: object = None
    # Previous-step barotropic slow forcing (depth-mean tendency) for the
    # AB2 time-centering of F_slow (matches Oceananigans' AB2-extrapolated Gᵁ).
    # Only used when barotropic_slow_forcing_ab2=True; None otherwise (default).
    F_slow_u_prev: object = None
    F_slow_v_prev: object = None
    # Rigid-lid barotropic streamfunction state (config.barotropic_solver ==
    # "rigid_lid").  ``psi`` is the vertex-point streamfunction [m^3/s], shape
    # (n_lat+1, n_lon+1).  ``dpsi``/``dpsi_prev`` are the interior streamfunction
    # tendencies ∂ψ/∂t at the current/previous solved step (the AB2 history +
    # the leapfrog CG-guess history).  ``dpsin``/``dpsin_prev`` are the
    # per-island streamfunction-constant tendencies, shape (nisle,).  All default
    # None -> inert (free-surface path unaffected; zero behaviour change).
    psi: object = None
    dpsi: object = None
    dpsi_prev: object = None
    dpsin: object = None
    dpsin_prev: object = None
    # Cross-window barotropic AB3/AM4 substep histories for
    # barotropic_time_filter == "nemo_ab3am4" (NEMO dynspg_ts nn_bt_flt=3):
    # 6-tuple of absolute 2-D arrays — (ub_e, ubb_e, vb_e, vbb_e, sshb_e,
    # sshbb_e), the last two substep values of the previous window.  These are
    # NEMO's persistent nn_bt_flt=3 histories, including its restart state;
    # storing them directly is required because reconstructing them as a
    # subtraction from the next window's now-value changes the last bits.
    # None (default) ⇒ cold start: the barotropic solver applies NEMO's
    # ll_init ramp and POPULATES this field; afterwards each window continues
    # the AB3 series across the window boundary (dynspg_ts.F90:200-226).
    # Same None-seeding pattern as the prognostic ``tke`` field. NB: cannot
    # be pre-seeded with zeros for lax.scan (zeros read as "continuation with
    # equal histories", silently skipping the cold-start ramp) — nemo_ab3am4
    # runs are step-1-eager, then scan.
    bt_hist: object = None
    # NEMO's RK3 after-SSH slot, the ``ssha`` its own restart file carries
    # (restart.F90:184 writes it, restart.F90:362-370 reads it back).  At the
    # END of every RK3 step, after the Nbb<==>Naa rotation, NEMO leaves the
    # NEXT step's after-SSH guess in the slot the step entered with:
    # ``ssh(:,:,Naa) = 2*ssh(:,:,Nbb) - ssh(:,:,Naa)`` (stprk3.F90:225), i.e.
    # twice the end-of-step height minus the height the step entered with.
    # ``stp_2D`` turns that into ``r3t(:,:,Kaa)`` (stp2d.F90:149) immediately
    # before the first ``CALL wzv`` (stp2d.F90:153), so it is live input to the
    # next step's vertical velocity -- carried state, not a diagnostic.
    # ``None`` (default) reproduces NEMO's own no-previous-step case: the slot
    # holds the step-entry height (restart.F90:370, "no ssh variation in ww
    # computation"), which is exactly what every RK3 card did before this slot
    # existed.  Read ONLY when the card states
    # ``nemo_first_wzv_after_ssh="rk3_extrapolated_carried"``.
    eta_rk3_after: object = None
    # NEMO ln_bt_fw=.FALSE. CENTRED barotropic slow forcing (#1226 item 3;
    # dynspg_ts.F90:392-421): under the centred (non-forward) split-explicit
    # integration NEMO forces zu_frc/ssh_frc with the TIME-AVERAGE
    # ½(before+now) of the wind stress (utau_b+utauU) and the net freshwater
    # flux (emp_b+emp), NOT the plain now-value. These carry the PREVIOUS
    # step's forcing at the SAME representation as the ``surface_forcing``/
    # ``freshwater`` step() args (T-point, pre-rotation) so
    # ``barotropic_forcing_centred=True`` can rebuild the NEMO average
    # without re-deriving the tau sign/interp/rotation chain twice.
    # ``tau_x_prev``/``tau_y_prev`` mirror ``OceanSurfaceForcing.tau_x/tau_y``
    # (T-point, atmosphere convention [Pa]); ``freshwater_eta_prev`` is the
    # previous step's REDUCED net eta-forcing rate
    # (``freshwater_eta_tendency`` output, T-point [m/s]) rather than a full
    # carried ``FreshwaterForcing`` — only the eta/barotropic (NEMO
    # ``ssh_frc``) channel is centred; the separate virtual-salt-flux tracer
    # deposit (NEMO ``tra_sbc``) is untouched and stays at NOW. Default
    # None -> inert (barotropic_forcing_centred=False path never reads
    # these): zero behaviour change for existing configs. NEMO's nit000
    # seeding (sbcmod.F90:568-573, "before" set equal to "now" on step 1,
    # no restart) is reproduced by seeding these to the FIRST step's now
    # values rather than zero (done in ``_step_impl``/``_leapfrog_step``,
    # not here — this field only carries the state).
    tau_x_prev: object = None
    tau_y_prev: object = None
    freshwater_eta_prev: object = None
    # THE TRACER-ADVECTING MASS FLUXES [m^2/s] at u/v faces: a STORAGE-PRECISION
    # SNAPSHOT of the volume flux this step's flux-form tracer update was
    # evaluated with (#1442).  Not bit-exact "as used" -- the step's closing
    # ``cast_pytree(..., "storage")`` rounds these along with everything else,
    # so a run computing in f64 and storing in f32 keeps the f32 value.  VOLUME
    # flux only: tracer transports built from it still apply their own face
    # scheme (the gateway accumulator's UPWIND salt transport is a post-step
    # diagnostic; the model's own advective salt flux is stored separately by
    # ``store_salt_flux`` via ``salt_flux_u_int``/``salt_flux_v_int`` below).  Populated ONLY when
    # ``LatLonCGridOceanConfig.store_mass_flux`` is True; default None => inert,
    # zero behaviour change (same None-seeding pattern as ``tke``/``bt_hist``).
    #
    # WHY THIS EXISTS: ``u``/``v`` are the velocity BEFORE the barotropic
    # transport correction.  The step forms
    # ``u_corrected = u + (Hu_avg - Hu_3d)/H_u_old`` and advects tracers with
    # ``h_u_old * u_corrected`` (plus the GM bolus flux under the exact
    # condition below: gm_bolus_advection="through_fct" AND
    # slope_scheme="nemo_iso_lap"), but
    # ``u_corrected`` is never written back to the state.  So no consumer of a
    # state or a snapshot could reconstruct the flux the model actually used:
    # the reconstruction ``h_new * u`` was measured to differ by 0.35-1.28 Sv
    # per zonal section on eORCA1 -- about 100% of the apparent net at 66N.
    # These fields close that gap for BOTH the barotropic and the GM-bolus
    # term.  Shapes match ``u``/``v``: (n_lat, n_lon+1, nlev) and
    # (n_lat+1, n_lon, nlev); UNITS are ``m^2/s`` (thickness x velocity), NOT
    # the ``m/s`` of the ``u``/``v`` Fields whose dims/staggering they inherit.
    #
    # A MATCHED ADVECTING TRIPLE with ``mass_flux_w`` below -- NOT with
    # ``state.w``.  ``_step_impl`` diagnoses ``w_baro`` from the BASE
    # horizontal pair and only afterwards forms the bolus-inclusive ``_tr``
    # pair, whose own re-diagnosed vertical partner is
    # ``add_bolus_to_advecting_flux``'s ``w_baro_tr``.  ``state.w`` stays the
    # BASE ``w_baro`` (it is the momentum/continuity/eta vertical velocity and
    # must not change), so under ``gm_bolus_advection="through_fct"`` pairing
    # the stored horizontal fields with ``state.w`` mixes two different
    # advecting fields.  Pair these three with each other.
    #
    # WHAT THE TRIPLE IS, EXACTLY: the ADVECTIVE transport this step's
    # flux-form tracer update was evaluated with -- the arrays behind the
    # ``div_h(mass_flux * T_face) + delta_z(mass_flux_w * T_iface)`` term.
    #
    # SCOPE, deliberately narrow (codex round-8 YELLOW 6): it is the CURRENT,
    # INSTANTANEOUS advective field, not the whole tracer update.  Under the
    # inner AB2 (``tracer_time_integrator="ab2"``) the applied flux divergence
    # is an extrapolation over ``T_flux_div_prev`` as well; RK3, the outer AB2
    # and leapfrog combine stages / historical increments; and the non-advective
    # terms (vertical mixing, GM/Redi diffusion, surface forcing, the
    # conservation fixer) are not represented here at all.  Reconstructing an
    # applied tendency needs that history too.
    #
    # NO BUDGET IDENTITY IS CLAIMED IN GENERAL, and that is the fourth version
    # of this note -- the first three each asserted one and each was refuted:
    #   v1 "divergence-free"       -- false under a moving z* column;
    #   v2 "== -dh/dt"             -- also false: thickness ALSO moves through
    #      the freshwater eta forcing, the eta floor and the volume-drift
    #      projection, none of them advective, none of them in these arrays;
    #   v3 "not divergence-free"   -- overstated, see the exception below.
    # A closed 3-D budget needs BOTH thickness time levels PLUS those
    # source/projection terms; a consumer can rebuild the thicknesses from
    # ``eta``/``H_bathy`` with ``legoesm.ocean.vertical.compute_layer_thickness``
    # (the routine the step itself uses).  Do not re-derive a shortcut here.
    #
    # CONFIGURATIONS WHERE THE TRIPLE IS NON-DIVERGENT TO ROUND-OFF (not
    # exactly -- these arrays are stored at the run's storage precision, so
    # even an analytically exact relation shows a few ULP, and NONE of this is
    # covered by a test): a FIXED column, i.e. ``linear_free_surface`` (NEMO
    # key_linssh, where ``compute_ocean_jacobian`` pins the column to its
    # eta = 0 reference) or the rigid lid.  There the layer thickness is
    # time-INVARIANT, ``dh/dt`` vanishes, and the diagnosed ``w`` is the pure
    # continuity integral of the horizontal divergence.  It is the MOVING-z*
    # (default) column that carries the sigma/thickness tendency.  Treat this
    # paragraph as a POINTER, not a citable fact: verify it for your config
    # before relying on it.
    #
    # The one invariant a test pins: the GM BOLUS INCREMENT carried by the
    # triple is discretely NON-DIVERGENT (the bolus is column-non-divergent by
    # construction and ``w_baro_tr`` is re-diagnosed through the SAME
    # continuity operator), so the through-FCT and centred arms have IDENTICAL
    # total divergence.  That is what makes the FCT limiter
    # constancy-preserving on the bolus-augmented field.
    #
    # EXACT IN THE OPERATORS, TO ROUND-OFF IN THESE ARRAYS.  The relation holds
    # exactly for the pre-cast fields inside the step; the three legs stored
    # here are independently rounded to the storage precision, so a consumer
    # measures it to a few ULP, not to zero.  The test asserts it with a
    # tolerance for exactly that reason -- do not read "exact" off this
    # paragraph and then report a residual as a defect.
    mass_flux_u: object = None
    mass_flux_v: object = None
    # The VERTICAL partner of the pair above [m/s], at layer INTERFACES:
    # ``add_bolus_to_advecting_flux``'s ``w_baro_tr``, re-diagnosed from the
    # bolus-augmented horizontal divergence by the SAME continuity operator
    # that built ``w_baro``.  Shape ``(n_lat, n_lon, nlev+1)`` -- one MORE
    # level than ``state.w`` (which is the interface pair averaged to cell
    # centres), and cell-centred horizontally, so it shards/scatters exactly
    # like a tracer.  Equals the base ``w_baro`` when GM through-FCT is off.
    mass_flux_w: object = None
    # Column-integrated ADVECTIVE SALT flux on u/v faces [psu m^2/s]: the
    # vertical sum over levels of ``mass_flux_* * S_face`` with S_face from
    # the run's OWN tracer scheme (superbee/TVD-limited on the production
    # path) -- the arrays behind the horizontal part of the salt update's
    # ``div_h(mass_flux * S_face)`` term, summed over k.  Populated ONLY when
    # ``LatLonCGridOceanConfig.store_salt_flux`` is True; default None =>
    # inert (same None-seeding pattern as ``mass_flux_*``).
    #
    # WHY: the gateway accumulator's salt transport applied donor-cell UPWIND
    # S to the stored mass flux -- a stated approximation that became the
    # leading candidate for the +4.79 psu m unexplained Arctic budget
    # remainder.  These slots store what the model ACTUALLY moved, so the
    # exact and upwind section transports can be accumulated side by side;
    # their difference is the face-scheme (upwind-vs-limiter) gap PLUS a
    # one-step salinity time-level offset (the upwind diagnostic samples the
    # post-step S) -- see GatewayAccumulator.salt_exact.
    #
    # 2-D BY DESIGN (vertical sum): section transports need only the column
    # integral; the 3-D pair would cost ~145 MB/state like the mass triple vs
    # ~1.9 MB for this pair.  A consumer needing the vertical structure must
    # extend the capture, not reconstruct it from these.
    #
    # Shapes: (n_lat, n_lon+1) u-faces, (n_lat+1, n_lon) v-faces.  Like the
    # mass triple these are rounded to storage precision by the step's
    # closing cast.  The SAME no-budget-identity caveats as the mass triple
    # apply; additionally these are the EULER-path instantaneous fluxes
    # (config-enforced: store_salt_flux rejects AB2/RK3/FCT/SOM).
    salt_flux_u_int: object = None
    salt_flux_v_int: object = None
    # store_tracer_budget: per step record of every change of the
    # temperature content h*T (a dict of arrays, see
    # LatLonCGridOceanConfig.store_tracer_budget); None otherwise.
    tbudget: object = None
    # Frictional heat not yet registered in ``T`` [K m], Field (n_lat, n_lon):
    # what the storage precision cannot resolve waits here (RULE 0; same slot
    # as the cube ocean).  None: the heat is rounded with ``T`` instead.
    heat_residual: object = None
    # What the storage precision of T and S dropped, cell by cell (fp32 only,
    # ``legoesm.ocean.tracer_remainder``): the tracers are T + T_lo, S + S_lo.
    T_lo: object = None
    S_lo: object = None
    # AB2 heating only: friction's baroclinic share of u/v_incr_prev
    # [m/s]. None bootstraps zero history, like the total increments.
    u_friction_incr_prev: object = None
    v_friction_incr_prev: object = None


class SurfaceTracerForcing(NamedTuple):
    """Surface TRACER forcing RATE (restoring + prescribed q_net + penetrating
    shortwave) WITHHELD from the explicit ``dT_dt``/``dS_dt`` so the model step
    can apply it IMPLICITLY (weight 1.0, no AB2 extrapolation) inside the
    backward-Euler vertical-mixing solve — matching Veros's
    ``forc_temp_surface``/``forc_salt_surface`` placement
    (``veros/core/thermodynamics.py``: the surface forcing enters the implicit
    vertical-diffusion tridiagonal RHS, not the explicit AB2 tendency).

    Populated ONLY when ``LatLonCGridOceanConfig.surface_forcing_implicit`` is
    True; ``None`` otherwise (default), keeping the tendency pytree + every
    existing path bit-identical.

    The same (dT_dt, dS_dt) rate-pair container is REUSED for the implicit
    COLUMN tracer source on the SEPARATE
    ``LatLonCGridOceanTendencies.tracer_source`` slot
    (``sponge_forcing_implicit``, the Veros ``tempsalt_sources`` placement).
    The slots must stay distinct: the post-mixing TKE surface buoyancy-flux
    reconstruction column-sums THIS slot to rebuild Veros's
    ``forc_temp_surface`` and must exclude column sources (Veros keeps
    tempsalt_sources out of forc_rho_surface).

    Fields
    ------
    dT_dt : Field
        Surface temperature forcing rate [degC/s], full-column shape
        ``(n_lat, n_lon, nlev)`` — nonzero in the surface layer (index 0) for
        the restoring + non-solar q_net, plus the shortwave-penetration column.
    dS_dt : Field
        Surface salinity forcing rate [PSU/s], full-column shape; surface-layer
        restoring only (Veros ACC does not restore salinity).
    """
    dT_dt: Field
    dS_dt: Field


class LatLonCGridOceanTendencies(NamedTuple):
    """Tendencies for the lat-lon C-grid ocean primitive equations.

    K_v / A_v are optional interface-level diffusivity / viscosity
    profiles populated when ``implicit_vertical_mixing`` is enabled.

    Ah_visc_u / Ah_visc_v are the harmonic LATERAL-viscosity momentum
    tendencies (``A_h∇²u`` / ``A_h∇²v`` [m/s²], face-masked), populated
    ONLY when the prognostic-EKE ``source_kdiss_h`` option is on (so the
    3-D EKE step can route the mean-KE they remove into the EKE source —
    Veros's ``K_diss_h``, the DYNAMICAL-form path). ``None`` otherwise
    (default), keeping the tendency pytree + every existing path bit-identical.

    Ah_kediss_cell is the FAITHFUL positive-definite K_diss_h dissipation
    density (``A_h·(div² + <ζ²>)`` [m²/s³] at cell centres), populated ONLY
    when ``source_kdiss_h`` AND ``kdiss_h_flux_form`` are both on (the ACC
    recipe). It is the Helmholtz KE-removal of the vector-Laplacian lateral
    viscosity — ≥ 0 everywhere by construction (no clamp). ``None`` otherwise.

    surface_tracer_forcing is a :class:`SurfaceTracerForcing` (dT/dS rate)
    populated ONLY when ``surface_forcing_implicit`` is on (the ACC recipe): the
    surface TRACER forcing (restoring + q_net + shortwave penetration) is then
    WITHHELD from ``dT_dt``/``dS_dt`` and applied at weight 1.0 inside the
    backward-Euler implicit vertical-mixing solve (Veros placement). ``None``
    otherwise (default), keeping every existing path bit-identical.
    """
    du_dt: Field
    dv_dt: Field
    dT_dt: Field
    dS_dt: Field
    deta_dt: Field
    dH_bathy_dt: Field
    dland_mask_dt: Field
    K_v: object = None
    A_v: object = None
    Ah_visc_u: object = None
    Ah_visc_v: object = None
    Ah_kediss_cell: object = None
    surface_tracer_forcing: object = None
    # Bottom-drag KE-extraction dissipation density [m²/s³] at the interior
    # interfaces (W-grid, (n_lat, n_lon, nlev-1)) — Veros K_diss_bot. Populated
    # ONLY when the prognostic-TKE ``source_bottom_drag_diss`` option is on (the
    # ACC recipe), so the prognostic TKE source can recycle the bottom-drag KE
    # extraction (Veros integrate_tke ``forc += K_diss_bot``). ``None`` otherwise
    # (default), keeping the tendency pytree + every existing path bit-identical.
    K_diss_bot: object = None
    # --- AB2 "advective"-scope dissipative split (Veros-faithful) ---
    # When ``ab2_scope="advective"`` the DISSIPATIVE momentum / tracer
    # tendencies are WITHHELD from ``du_dt``/``dv_dt`` / ``dT_dt``/``dS_dt``
    # (so the outer AB2 extrapolates only the ADVECTIVE part) and exposed here
    # so the model step can apply them at WEIGHT 1.0 (forward-Euler), matching
    # Veros's placement (momentum friction + bottom drag in
    # ``core/external/solve_stream.py``; tracer lateral diffusion in
    # ``core/thermodynamics.py``). ``du_diss``/``dv_diss`` carry the lateral
    # friction (whichever ``lateral_viscosity_operator``) + bottom-drag
    # momentum tendencies [m/s²]; ``dT_diss``/``dS_diss`` carry the lateral
    # tracer-diffusion tendency [degC/s, PSU/s] (the GM/Redi isoneutral+skew
    # part is added to these in the model step, where it is computed). ``None``
    # otherwise (default ``ab2_scope="total"``), keeping the tendency pytree +
    # every existing path bit-identical.
    du_diss: object = None
    dv_diss: object = None
    dT_diss: object = None
    dS_diss: object = None
    # --- Implicit COLUMN tracer source (Veros tempsalt_sources placement) ---
    # tracer_source is a :class:`SurfaceTracerForcing`-typed (dT_dt, dS_dt)
    # full-column RATE pair, populated ONLY when
    # ``LatLonCGridOceanConfig.sponge_forcing_implicit`` is on: the sponge T/S
    # relaxation rates are then WITHHELD from ``dT_dt``/``dS_dt`` (so the AB2
    # outer integrator never extrapolates them) and applied at weight 1.0
    # inside the backward-Euler implicit vertical-mixing solve — Veros's
    # ``tempsalt_sources`` placement (forward-Euler at taup1 BEFORE the
    # implicit vmix; ``veros/core/thermodynamics.py:419`` →
    # ``veros/core/diffusion.py:132-141``).  Carried on a SEPARATE slot from
    # ``surface_tracer_forcing`` because the post-mixing TKE surface
    # buoyancy-flux reconstruction column-sums ``surface_tracer_forcing`` to
    # rebuild Veros's ``forc_temp_surface`` — a column SOURCE must stay out of
    # that sum, exactly as Veros keeps ``tempsalt_sources`` out of
    # ``forc_rho_surface`` (thermodynamics.py:312-314).  ``None`` otherwise
    # (default), keeping the tendency pytree + every existing path
    # bit-identical.
    tracer_source: object = None
    # store_tracer_budget: the explicit temperature tendency split by stage,
    # a dict of (lat, lon, level) rates [degC/s] ("pre", "physics",
    # "surface", "sponge"), masked like dT_dt; None otherwise.
    dT_budget: object = None
    # Friction part of the full momentum tendency (lateral and explicit
    # vertical viscosity, bottom drag, the upwind part of the vertical momentum
    # transport): its work comes back as heat.  None when frictional heating is
    # off (LatLonCGridOceanConfig.frictional_heating).
    du_friction: object = None
    dv_friction: object = None
    # Baroclinic pressure force: the step compares its work with the potential
    # energy the tracer transport releases.  None with the friction parts.
    du_pressure: object = None
    dv_pressure: object = None
    # share of dT_dt / dS_dt [K/s, psu/s] exchanged within the ocean (all mixing);
    # the water it lifts is paid with heat
    dT_mixing: object = None
    dS_mixing: object = None



class MomentumTendencyDiagnostics(NamedTuple):
    """Per-term momentum-tendency diagnostics for closure analysis.

    Captured at the point each term is computed inside
    ``compute_tendencies`` so that, by construction,
    ``Σ components == du_dt`` to machine precision.  Mirrors the
    pattern in MOM6 (``MOM_diagnostics``), MITgcm
    (``DIAGNOSTICS_PKG``), and NEMO (``trd_*``).

    Exception — ``adaptive_implicit_vertadv=True``: vertical advection is
    applied as a separate operator-split stage at the step level (NEMO
    ``ln_zad_Aimp``), so ``vertadv_{u,v}`` is then a start-of-step estimate
    of which ``du_dt`` holds only the depth mean, for the barotropic solver
    (zero for a flux form); the closure becomes
    ``Σ components == du_dt + (vertadv - its depth mean)``.

    All fields share the same shape as ``du_dt`` / ``dv_dt`` (3D on the
    C-grid u-/v-faces).  Terms not active in a given config (e.g.,
    biharmonic when ``B_h == 0``) are zero arrays.

    Naming convention: ``<term>_u`` and ``<term>_v`` for the u- and
    v-momentum contributions respectively.  The same pattern can be
    re-used for future tracer or energy budgets — see Phase 1.5 of
    docs/ocean/experiments/global_overturning_plan.md.

    Fields
    ------
    KE_PGF_u, KE_PGF_v : Field
        −∂(KE)/∂x − (1/ρ_0)·∂p/∂x   (kinetic-energy gradient + pressure gradient)
    vortcor_u, vortcor_v : Field
        The vorticity-flux momentum tendency.  WHAT IT CONTAINS DEPENDS ON THE
        SELECTED SCHEME, so read it here rather than assuming:

        * ``vorticity_scheme`` in the ``*_total`` family (e.g. ``een_total``,
          NEMO's ``ln_dynvor_een``): the TOTAL (f+ζ) flux — the planetary part
          IS included, because those schemes put ``f`` inside the triad and the
          separate face-``f`` Coriolis add is gated off for exactly that reason
          (``ocean_pe_latlon_cgrid.py``, the ``_f_vtx_al`` branch).  This is the
          form that pairs with NEMO's ``dyn_vor`` when comparing term by term.
        * otherwise: RELATIVE vorticity only (ζ × v_at_u / −ζ × u_at_v), with
          the planetary Coriolis f×u applied in the step function instead.
    vertadv_u, vertadv_v : Field
        Vertical advection in the form ``vertical_momentum_scheme`` selects.  With
        ``adaptive_implicit_vertadv=True`` this holds the start-of-step
        explicit estimate only (the actual term is applied implicitly at
        the step level, except its depth mean); see the class docstring
        closure note.
    Ah_lap_u, Ah_lap_v : Field
        A_h · ∇²u_prime, A_h · ∇²v_prime  (lateral Laplacian viscosity
        on the *baroclinic perturbation*; depth integral is identically 0)
    Bh_bilap_u, Bh_bilap_v : Field
        −B_h · scale · ∇⁴u_prime  (biharmonic, 0 when B_h = 0)
    Cs_smag_u, Cs_smag_v : Field
        Smagorinsky biharmonic (0 when C_smag = 0)
    Cl_leith_u, Cl_leith_v : Field
        Leith biharmonic (0 when C_leith = 0)
    botdrag_u, botdrag_v : Field
        −r·u/dz_bot at the bottom level only; zero elsewhere
        (matches the model's path-1 explicit bottom-cell drag)
    Av_vert_u, Av_vert_v : Field
        A_v · ∂²u/∂z² (vertical viscosity on the perturbation)
    phys_u, phys_v : Field
        ``phys.du_dt`` / ``phys.dv_dt`` from the configured physics module.
    surface_stress_u, surface_stress_v : Field
        Explicit external wind-stress tendency deposited in the surface cell.
        Zero when no stress is supplied or ``surface_stress_implicit=True``.
    sponge_u, sponge_v : Field
        Sponge restoring (0 when no sponge)
    total_u, total_v : Field
        The du_dt / dv_dt returned by the PE tendency function (after
        mask multiplication).  **Excludes Coriolis** (f×u), which is
        applied in the forward-backward step function.  Sanity check:
        ``total ≡ Σ PE components`` to machine precision — enforced by
        ``test_momentum_diagnostics_closure``.
    """

    KE_PGF_u: Field
    KE_PGF_v: Field
    vortcor_u: Field
    vortcor_v: Field
    Dterm_u: Field        # WENO momentum-advection D-term (Silvestri 2024
    Dterm_v: Field        # Eqs. 31-32); zero unless `momentum_advection`
                          # in {"weno5","weno7"} and `weno_d_term=True`.
    vertadv_u: Field
    vertadv_v: Field
    Ah_lap_u: Field
    Ah_lap_v: Field
    Bh_bilap_u: Field
    Bh_bilap_v: Field
    Cs_smag_u: Field
    Cs_smag_v: Field
    Cl_leith_u: Field
    Cl_leith_v: Field
    botdrag_u: Field
    botdrag_v: Field
    Av_vert_u: Field
    Av_vert_v: Field
    phys_u: Field
    phys_v: Field
    surface_stress_u: Field
    surface_stress_v: Field
    sponge_u: Field
    sponge_v: Field
    total_u: Field
    total_v: Field


class OMp25Config(NamedTuple):
    """OM4p25 lateral-friction closure coefficients (GFDL OM4.0, Adcroft et al.
    2019; Silvestri et al. 2024 "SM2"). Laplacian + biharmonic, each the max of
    a Smagorinsky term and a static grid-scale term, with the Laplacian tapered
    by the deformation-radius factor F = 1/(1+0.25·(L_d/Δ)⁴). The Laplacian defaults
    (C2, Cu2) are OM4p5's: the OM4_025 parameter file has no Laplacian viscosity
    (KH = KH_VEL_SCALE = 0, SMAGORINSKY_KH False); the biharmonic values are both."""
    C2: float = 0.15      # Laplacian Smagorinsky coefficient
    Cu2: float = 0.01     # Laplacian static-viscosity coefficient
    C4: float = 0.06      # biharmonic Smagorinsky coefficient
    Cu4: float = 0.01     # biharmonic static-viscosity coefficient
    deformation_radius_m: float = 6.75e3  # L_d for the F taper [m]; ~uniform for
    #   the idealised baroclinic jet. Spatially-varying L_d (from N²) is a refinement.
    # The OM4p5 form (MOM6-examples OM4_05 parameter file, MOM_hor_visc.F90): each
    # default keeps the closure above unchanged.  OM4p5 values in brackets.
    Kh_sin_lat: float = 0.0          # [m2/s] Laplacian background Kh_sin_lat |sin(lat)|^p (2000)
    Kh_sin_power: float = 4.0        # p (4)
    bound_coriolis_vel: float = 0.0  # [m/s] BOUND_CORIOLIS_VEL of the biharmonic Smagorinsky (6); 0 off
    # "taper": F = 1/(1 + 0.25 (L_d/Δ)⁴) with the scalar L_d above (legacy).
    # "mom6_step_wkb": MOM6's resolution function with VISC_RES_FN_POWER >= 100, a
    #   step at L_d² = c1² / (f² + c1 beta*) = dx² + dy², c1 the first baroclinic wave
    #   speed by WKB from the model density each step, MOM6's Δ² = 2dx²dy²/(dx²+dy²).
    resolution_function: str = "taper"
    res_coef: float = 1.0            # VISC_RES_SCALE_COEF (1)
    gill_equatorial_ld: bool = True  # GILL_EQUATORIAL_LD (True): beta* = 2 |grad f|
    bound_coef: float = 0.0          # HORVISC_BOUND_COEF for the BOUND_KH, BOUND_AH caps (0.8); 0 off
    # RULE 5 smoothing width (dimensionless) of the OM4p5 form's switches: the
    # resolution-function step, the stable-interface mask and sqrt of the WKB N2,
    # the maxima of the viscosity terms and the BOUND caps.  0 = MOM6's hard form.
    smooth_width: float = 0.01


class DynBottomDragConfig(NamedTuple):
    """Dynamics-level bottom-drag parameters (#501 config grouping).

    Distinct from the deprecated physics-pathway ``BottomDragConfig``.  Field
    names retain the ``bottom_drag_`` prefix so the flat YAML / legacy-kwarg
    interface maps 1:1 through ``LatLonCGridOceanConfig.from_flat``.
    """

    bottom_drag_r: float = 0.0
    bottom_drag_bbl_thickness: float = 0.0
    bottom_drag_bg_velocity: float = 0.0  # MOM6 DRAG_BG_VEL [m/s]; when >0,
                                           # drag is quadratic-with-floor:
                                           # tau ∝ √(u²+v²+u_bg²) · u, with
                                           # the linear-in-u limit set to
                                           # bottom_drag_r at |u|→0.
    # --- NEMO zdfdrg drag laws (nemo_5.0.1 zdfdrg.F90) ---
    # "legacy" (default) = the historical r/bg_velocity/BBL path above,
    # bit-exact.  "nemo_quadratic" (zdfdrg np_non_lin — the ORCA1
    # namelist selection) and "nemo_loglayer" (np_loglayer) instead
    # compute r = Cd·√(ū²+v̄²+ke0) from the BOTTOM-cell velocity at the
    # tracer point (full speed, background KE in quadrature) with, for
    # the log-layer, Cd = clip((κ/ln(½h_bot/z0))², cd0, cdmax).  The
    # NEMO schemes ignore ``bottom_drag_r``/``bottom_drag_bg_velocity``
    # and are enabled by the scheme string alone;
    # ``bottom_drag_bbl_thickness`` still selects the K&E99 spread
    # (NEMO applies drag to the bottom cell only: set it to 0 for
    # strict NEMO behaviour).
    bottom_drag_scheme: str = "legacy"
    bottom_drag_cd0: float = 1.0e-3     # NEMO rn_Cd0 [-] (loglayer: Cd min)
    bottom_drag_cdmax: float = 0.1      # NEMO rn_Cdmax [-] (loglayer Cd cap)
    bottom_drag_z0: float = 3.0e-3      # NEMO rn_z0 [m] bottom roughness
    bottom_drag_ke0: float = 2.5e-3     # NEMO rn_ke0 [m²/s²] background KE
    # NEMO rn_Uc0 [m/s], the reference velocity of the LINEAR law
    # (zdfdrg np_lin: rCdU_bot = -rn_Cd0*rn_Uc0, constant in time).
    # Read by 'nemo_linear' only; namelist_ref &namdrg_bot:835.
    bottom_drag_uc0: float = 0.4


class BarotropicConfig(NamedTuple):
    """Barotropic free-surface solver parameters (#501 config grouping).

    The split-explicit substep loop, the implicit-CN PCG knobs, and the
    rigid-lid streamfunction-solver knobs.  Field names retain their original
    flat names so the YAML / legacy-kwarg interface maps 1:1 through
    ``LatLonCGridOceanConfig.from_flat`` / ``flat_fields``.
    """

    n_barotropic_substeps: int = 30
    # Off since 2026-12-26: diffusing the free surface moves water down its
    # slope also where that slope balances the density field or the Coriolis
    # force, i.e. against the total pressure -- it CREATES energy (7 % of the
    # energy a 3 K wave exchanges on a 900 km mesh; +50 % kinetic energy and
    # half the sea-surface signal in a half-year wind-driven basin at ico4),
    # with the grid noise unchanged.  barotropic_div_damp damps noise without
    # touching balanced flow.
    barotropic_diffusion_alpha: float = 0.0
    barotropic_diffusion_dt_ref: float = 60.0
    # True: the eta damping's volume flux is booked into the time-averaged
    # transport the tracers are advected with, so tracer continuity closes.
    # False: the pre-2026-11-25 behaviour (eta damped, tracers never see the
    # water it moves; uniform tracers drift).
    barotropic_diffusion_book_transport: bool = True
    barotropic_div_damp: float = 0.0  # Divergence damping on barotropic velocity (dimensionless)
    bebt: float = 0.2               # Semi-implicit barotropic PGF [0,1]. 0=forward-backward, 0.2=MOM6 default.
    maxvel_barotropic: float = 0.0  # Velocity clipping [m/s]. 0=disabled. MOM6 uses 6.0.
    barotropic_time_filter: str = "cosine"  # "box", "cosine", "power_law" (SM2005 extended window), "nemo_boxcar_centred"/"nemo_boxcar_ab3" (centred nn_bt_flt=2), "nemo_boxcar1_ab3" (forward nn_bt_flt=1), or "nemo_ab3am4" (nn_bt_flt=3)
    # Barotropic Coriolis discretization (node 16, DINO deep-eq jet), of the
    # explicit substep, implicit_cn and rigid_lid solvers.
    # "energy_conserving" (DEFAULT since 2026-12-27): the depth-summed pairs of
    #   coriolis_baroclinic_operator="energy_conserving"; no net work.
    # "avg" (the former default): plain 4-point V->u / U->v average with f at
    #   the face,
    #   which ANNIHILATES the 2dx zonal checkerboard (the C-grid barotropic
    #   Coriolis rotational null mode) -> spurious deep-equatorial jet.
    # "een": NEMO dyn_spg_ts::dyn_cor_2D enstrophy-conserving EEN (ln_dynvor_een)
    #   -- planetary f rides the depth-integrated Arakawa-Lamb 1981 12-point
    #   triad (pv_flux_al81_partial_cell with f_vtx), which EXERTS a restoring
    #   on the checkerboard so the null mode cannot grow.  Requires
    #   add_barotropic_coriolis=True (in-substep Coriolis on).
    # "een_metric": as "een" but METRIC-COMPLETE -- folds NEMO's e1v/r1_e1u (u)
    #   and e2u/r1_e2v (v) horizontal scale factors into ffu/ffv exactly
    #   (dynspg_ts.F90:1349-1379) -- the coefficients NEMO's dyn_cor_2D actually
    #   uses.  The per-unit-width "een" drops them, leaving an O(dcos phi) work
    #   residual; retaining them makes discrete enstrophy conservation exact on
    #   the sphere (strictly more NEMO-faithful).  NB it is a ~1% high-lat
    #   correction and, twin-verified, does NOT cure the DINO |lat|~68deg 2dx ETA
    #   runaway (a free-surface mode via the barotropic PGF/continuity coupling,
    #   not the Coriolis V->u averaging) -- it is a fidelity refinement, not that
    #   fix.
    barotropic_coriolis: str = "energy_conserving"
    # C-grid face depth used by the substep continuity flux AND the drag/update
    # depth (dynspg_ts.F90:568-592 zhup2_e/zhvp2_e; :658-666,771-778 zsshu_a/
    # hu_e — same spatial rule, different ssh time-level).  "min_rule" (DEFAULT,
    # bit-identical legacy): lego's C-grid min-rule face depth (MOM6/MITgcm
    # hFacW convention), applied to the total column depth.  "nemo_ssh_avg":
    # NEMO's own rule — a FIXED still-water reference depth (hu_0/hv_0; lego's
    # min-rule applied to H_bathy alone) PLUS an e1e2-area-weighted 2-point
    # average of the dynamic ssh at the two adjacent T-cells (r1_e1e2u ==
    # 1/(e1u*e2u), the u-/v-point's OWN metric area — verified against
    # domhgr.F90:146-160, NOT a sum of the two T-cell areas).  Conservation
    # (#1226 zero-deviation item 2, verified 2026-07-23): the tracer step's
    # Hallberg-Adcroft delta_U correction enforces the column-sum invariant
    # sum_k(h_u*u_corr) == Hu_avg identically for ANY face-depth mode (the
    # min-rule h_u weights only set the vertical distribution), and Hu_avg is
    # accumulated from the SAME gated flux that updates eta each substep — so
    # selecting "nemo_ssh_avg" is conservation-inert (machine-gated by
    # test_partial_cells_phase7.py::TestNemoSshAvgFaceDepthGate).
    barotropic_face_depth: str = "min_rule"
    # Arithmetic used to assemble the continuity flux/divergence. ``generic``
    # retains the shared FV operator. ``nemo_literal`` preserves NEMO's
    # e2u*U*H / e1v*V*H operand order and multiply-by-reciprocal divergence.
    barotropic_continuity_evaluation: str = "generic"
    # Time-mean advective-transport accumulation. ``generic`` retains the
    # pre-normalised SM2005 weight times cancelled H*U form. ``nemo_literal``
    # carries raw wgtbtp2, accumulates za2*zhU*r1_e2u (V analog), and divides
    # the completed sum once by r1_wgt2s (dynspg_ts.F90:734-737,999-1000).
    barotropic_transport_accumulation_evaluation: str = "generic"
    # Frozen EEN coefficient construction. ``generic`` retains the shared
    # AL81 association. ``nemo_literal`` materializes NEMO dyn_cor_2D_init's
    # eight coefficients with its triad, vertical recurrence, and post-factor
    # association from bridge-carried raw QCO operands.
    barotropic_een_coefficient_evaluation: str = "generic"
    # Arithmetic used only for the 3-D -> 2-D velocity reduction that seeds
    # the split-explicit window. ``generic`` retains the shared fused stacked
    # reduction byte-for-byte. ``nemo_literal`` preserves the active DINO MLF
    # restart construction: live Kbb QCO face thickness, surface-to-bottom
    # accumulation, then r1_hu_0/(1+r3u) (V analog), istate.F90:149-155.
    # Requires barotropic_seed_face_depth="nemo_ssh_avg" so the live face
    # thickness and its separately associated reciprocal describe one state.
    barotropic_seed_evaluation: str = "generic"
    # How the SLOW FORCING is depth-averaged onto the barotropic faces --
    # NEMO's ``Ue_rhs``/``Ve_rhs`` (``stp2d.F90:177-186``).
    # DECISION 90 (user, 2026-10-04): this field has NO DEFAULT.  Every card
    # states it explicitly and the unset value RAISES at the consumer, so a
    # scientific choice can never be made by a default nobody wrote down.
    # ``min_rule_live``: the per-level minimum of
    # the two neighbouring LIVE (ssh-stretched) T thicknesses, divided by
    # their own column sum.  On a full-step mesh the two columns share one
    # reference ladder, so that minimum is the reference face thickness times
    # a single per-face scalar which cancels against the divisor.
    # ``nemo_literal``: NEMO's own statement, which carries no stretching at
    # all -- the REFERENCE face thickness ``e3u_0`` (the min of the two
    # neighbouring REFERENCE thicknesses, ``domain.F90``/``zgr_zps``) times
    # the stored reciprocal ``r1_hu_0 = ssumask/(hu_0 + 1 - ssumask)``
    # (``domain.F90``), with ``hu_0 = SUM_k e3u_0*umask``.  The two disagree
    # only where the per-level minimum can follow a DIFFERENT column than the
    # reference minimum does, i.e. over PARTIAL CELLS.  Unknown value raises.
    barotropic_slow_forcing_depth_evaluation: str = ""
    # Does this card CARRY NEMO's prognostic external mode (``uu_b``/``vv_b``,
    # NEMO ``oce.F90:39,99``) as model state, so the barotropic window seeds
    # from it (``dynspg_ts.F90:484-500``) instead of re-reducing the 3-D
    # velocity?  ``False`` (DEFAULT, main's behaviour): the window always
    # seeds from the depth reduction and no prognostic pair is allocated.
    # ``True``: the card allocates the pair and the window reads it; the pair
    # then being absent is a hard error, never a silent reduction.  This is a
    # CONFIG predicate on purpose — reading it off the presence of
    # ``state.uu_b`` would let a state-allocation detail pick the scheme.
    nemo_prognostic_barotropic_state: bool = False
    # Split-explicit surface-PGF arithmetic. ``nemo_literal`` consumes the
    # carried U/V face metrics and preserves dynspg_ts.F90:776-780 ordering.
    barotropic_pgf_evaluation: str = "generic"
    # Which OUTER time level seeds the FROZEN in-window EEN barotropic-Coriolis
    # coefficients (#1226 zero-deviation item 4; only read when
    # barotropic_coriolis is "een"/"een_metric").  NEMO freezes the dyn_cor_2D
    # coefficients over the whole substep window (dyn_cor_2D_init docstring:
    # "these are however frozen although they should be updated in the
    # variable volume case") — the deviation is only WHICH level the freeze is
    # built from.  "window_start" (DEFAULT, bit-identical legacy): the
    # thickness of the barotropic integration's own seed state — the NOW eta
    # under FE/AB2, but the BEFORE (Nbb) eta under the MLF leapfrog's
    # before-level seed (_barotropic_before_state).  "nemo_kmm": NEMO's level —
    # dyn_cor_2D_init(Kmm) (dynspg_ts.F90:355, recomputed every step under
    # vvl) builds every thickness at Kmm=NOW (e3u/e3v/r1_hu/r1_hv all Kmm,
    # :1349-1379), so the coefficients are built from the NOW eta even though
    # the fast integration starts from Nbb.  Identical whenever the window
    # seed IS the NOW state (FE/AB2, or MLF's first Euler step) — the two
    # options only differ under the MLF before-level seed.  Unknown value
    # raises at the substep entry (dispatch hardening).
    barotropic_een_seed: str = "window_start"
    # Loop-ENTRY seed convention for the barotropic substep integration's
    # initial (eta, U_bar, V_bar) — i.e. which face-thickness weights the
    # 3-D-to-barotropic depth average AT THE MOMENT the substep loop is
    # seeded (#1226 round 2 item 1; distinct from ``barotropic_face_depth``,
    # which governs the IN-SUBSTEP flux/drag face thickness once the loop is
    # already running).  NEMO does not literally recompute this every step —
    # it carries a persistent barotropic state ``puu_b``/``pvv_b`` and seeds
    # ``un_e(:,:) = puu_b(:,:,Kbb)`` / ``vn_e(:,:) = pvv_b(:,:,Kbb)``
    # (dynspg_ts.F90:496-497, the ln_bt_fw=.FALSE. MLF branch).  That
    # persistent ``puu_b`` is itself finalized, at the END of the PRIOR
    # step, from the accumulated transport sum divided by NEMO's own
    # ssh-averaged face depth — the non-RK3 (MLF) nn_bt_flt=2 branch:
    #   puu_b(Kaa) = puu_b(Kaa) / (hu_0 + zsshu_a)                (:978)
    #   zsshu_a = 0.5*r1_e1e2u*(e1e2t(j)*pssh(j) + e1e2t(j+1)*pssh(j+1))
    #                                                              (:963-964)
    # i.e. the SAME NEMO ssh-average rule as ``barotropic_face_depth=
    # "nemo_ssh_avg"`` (``nemo_ssh_avg_face_depth`` in
    # barotropic_latlon_cgrid.py — reused verbatim, not re-derived), just
    # evaluated once at loop entry instead of every substep.  lego has no
    # persistent barotropic state; it re-derives the loop-entry (U_bar,
    # V_bar) fresh each step from the 3-D velocity via
    # ``_depth_average_to_faces``, whose face-thickness weight is this
    # option.  "min_rule" (DEFAULT, bit-identical legacy): lego's C-grid
    # min-rule 3-D face thickness (``min_cell_to_uface``/``min_cell_to_vface``
    # applied to the per-level layer thickness ``h_k``) — matches every
    # other 3-D-to-barotropic depth average in the model.  "nemo_ssh_avg":
    # rescale the min-rule 3-D face thickness by the ratio of the NEMO-rule
    # TOTAL column face depth to the min-rule TOTAL column face depth (both
    # evaluated at the seed eta), i.e. ``h_u_seed = h_u_minrule *
    # (H_u_nemo / H_u_minrule)``.  Exact for z-star (a single per-column
    # Jacobian scales every level identically, so the ratio equals the
    # z-star Jacobian ratio at every k); for partial cells this is the same
    # proportional total-depth correction the rest of the split-explicit
    # solver already applies via a scalar column factor (documented
    # approximation, not a new one).  Unknown value raises at the substep
    # entry (dispatch hardening, same pattern as ``barotropic_face_depth``).
    #
    # MEASURED INERT AWAY FROM THE WATER-COLUMN FLOOR (2026-07-27, DINO Y5
    # restart twin, probe_spg_barotropic vs NEMO RUN_GDB spg dumps): a
    # per-COLUMN scalar weight rescale cancels identically in the
    # thickness-weighted mean (sum(u*h*r)/sum(h*r) == sum(u*h)/sum(h)
    # whenever ``max(sum_k h_face, min_water_column_m)`` does NOT bind), so
    # the seeded U_bar/V_bar are bit-identical between the two modes on
    # DINO's deep-basin columns (outputs differ only by ~1e-16
    # re-association round-off).  NEMO's own qco stretch
    # e3u(Kbb) = e3u_0*(1+r3u(Kbb)) is ALSO a per-column scalar, so NEMO's
    # sum_k(u*e3u(Kbb))/sum_k(e3u(Kbb)) seed is equally invariant away from
    # its own (purely land/dry-cell) ``1-ssumask`` guard — the hypothesized
    # min-rule-vs-ssh-avg seed convention gap cancels in BOTH models on
    # DINO's twin (entry-seed un_e/vn_e corr 1.000000, |x|ratio 1.0000).
    #
    # NOT INERT ON A SHELF COLUMN AT THE PRODUCTION FLOOR: the production
    # default ``min_water_column_m=0.5`` (state.py) can bind the two
    # face-depth rules ASYMMETRICALLY on a thin/shelf column (the
    # ssh-average rescale changes which side of the floor a face lands
    # on) — an 11% loop-entry velocity difference between "min_rule" and
    # "nemo_ssh_avg" was reproduced at this default (see
    # ``TestBarotropicSeedFaceDepth::
    # test_shelf_column_floor_breaks_inertness_at_production_default`` in
    # test_barotropic_continuity_and_drag.py).  NEMO's own floor
    # (``hu_0 + zsshu_a + 1 - ssumask``) is a pure land-mask
    # divide-by-zero guard (``ssumask`` is static 0/1; the ``+1`` only
    # activates on masked/dry faces) and never binds on a wet cell no
    # matter how thin — legoESM's physical ``min_water_column_m`` floor
    # binds on wet-but-thin columns, which NEMO's guard structurally
    # cannot do.  So the earlier "inertness" claim held only in the
    # basins/tests that never exercised the floor; kept as the documented
    # convention knob, not a validated no-op everywhere.
    barotropic_seed_face_depth: str = "min_rule"
    differentiable_barotropic: bool = False
    # SOTA-local split-explicit barotropic (MOM6/MPAS-Ocean style): when True the
    # per-substep eta-floor clamp is LOCAL (jnp.maximum, NO allreduce) and the
    # global mass-conserving redistribute runs ONCE per outer barotropic step on
    # the time-averaged eta, instead of EVERY substep.  clamp_and_redistribute
    # does n_iter=3 batched allreduces/call, so this cuts the barotropic SUBCYCLE
    # from ~3*n_substeps allreduces/step (e.g. 90 at n_substeps=30; doubled if
    # barotropic diffusion is active) to 3 -> a halo-only subcycle = the
    # multi-node strong-scaling lever (the implicit_cn analogue is the
    # 120-allreduce PCG wall).  NOTE: the outer-step fix_eta_drift fixer is a
    # SEPARATE reduction, unaffected by this flag.  BIT-IDENTICAL to the
    # per-substep-redistribute path whenever no cell hits eta_floor (deep ocean,
    # no wetting/drying), since both the local jnp.maximum and the redistribute
    # are then no-ops; differs only in active wetting/drying, where per-step (not
    # per-substep) global mass correction is the SOTA-standard approximation
    # (loses per-substep far-field sea-level compensation).  Default False.
    barotropic_local_subcycle_clamp: bool = False
    # NEMO RK3 per-stage barotropic-mean IMPOSITION (stprk3_stg.F90:440 zub
    # correction): after the implicit vertical solve, replace the 3D
    # velocity's depth mean with the barotropic (split-explicit) solution —
    # u += (U_bar_solve − depth_mean(u))·mask, uniformly over the column.
    # NEMO does this after EVERY stage, so its barotropic mode is always the
    # heavily-filtered stp2d solution; without it, implicit vmix + bottom
    # drag shift the depth mean after the barotropic solve and that shifted
    # mean carries unfiltered divergence noise (depth-uniform w noise).
    # Default False: bit-identical legacy behaviour.
    nemo_stage_mean_imposition: bool = False
    # Which time-averaged barotropic mean the 3-D momentum update reconciles the
    # velocity depth-mean onto after the substep window (NEMO dyn_spg_ts N6,
    # dynspg_ts.F90:1170-1172:
    #   puu(Kmm) = (puu(Kmm) + un_adv*r1_hu(Kmm) - puu_b(Kmm))*umask
    # comment: "Correct velocities so that the barotropic velocity equals
    # (un_adv, vn_adv)").  This is a depth-UNIFORM increment that replaces the
    # 3-D velocity's NOW-thickness depth-mean (``puu_b``) with a chosen mean.
    # NEMO uses ``un_adv/hu(Kmm)`` — the SECONDARY/transport-weighted substep
    # accumulation (``wgtbtp2`` tail-sums) divided by the NOW column depth.
    # "velocity_avg" (DEFAULT, bit-identical legacy): legoESM adds
    # ``U_bar_avg`` = ``U_sum_f/w_total``, the PRIMARY/velocity boxcar mean
    # (``wgtbtp1``).  The two kernels both sum to 1 but sample the substep
    # velocity profile at different phases (DINO nn_e=23: primary centroid
    # substep 22.0, secondary 14.67), so any RHS change shifts them by
    # different amounts — only the velocity mean reaches the ACC velocity while
    # the transport mean (``Hu_avg`` = NEMO's ``un_adv``, computed in the same
    # call at barotropic_latlon_cgrid.py) is routed only to tracer advection
    # (ocean_model_latlon_cgrid.py delta_U correction).  "transport_avg":
    # reconcile the momentum depth-mean onto ``Hu_avg/H_u`` — NEMO's
    # ``un_adv/hu(Kmm)`` (dynspg_ts.F90:1170-1172, unconditional: "in all
    # cases"; the only other reconciliation, the ln_wd_dl branch at :1178,
    # is dead for DINO and ALSO targets un_adv).  ``H_u`` is the MIN-RULE
    # NOW u-face column depth (``<min_cell_to_uface(h_k_now)>``) — the SAME
    # thickness the subtracted mean ``U_bar_corr`` (= ``puu_b``) is built
    # from, so the reconciled depth-mean equals ``Hu_avg/H_u`` EXACTLY by
    # internal consistency.  KNOWN second-order DEVIATION from NEMO
    # (adversarial-review F1, measured): NEMO's r1_hu(Kmm) under key_qco is
    # the SSH-AVERAGE now depth hu_0*(1+r3u(Kmm)) (domqco.F90:227 builds r3u
    # from adjacent-cell ssh means), NOT a min-rule depth; on a DINO-like
    # partial-cell bathymetry at eta=0.4 m the resulting depth-mean differs
    # by ~1.3e-4 relative (~1e-5 m/s).  Min-rule is kept deliberately: in
    # NEMO both the subtracted puu_b and the un_adv divisor use the same
    # hu(Kmm), and mirroring that INTERNAL consistency (same thickness on
    # both sides of the reconciliation) outranks matching the divisor alone
    # — dividing by ssh-avg while subtracting a min-rule mean would leave a
    # spurious residual depth-mean.  Closing the remaining 1.3e-4 requires
    # moving BOTH sides to ssh-avg together (a separate change).
    # Selectable per-run.  NOTE (#1455 R6): NO shipped card selects the
    # non-default ``"transport_avg"`` any more -- the NEMO-DINO kamm_mlf card
    # used to, and now pins ``"velocity_avg"`` explicitly alongside
    # ``barotropic_after_reconcile="nemo_mlf_baro_corr"``, because NEMO installs
    # the transport average on the NOW level and UNDOES it before committing
    # (stpmlf.F90:787-790).  Unknown value
    # raises at the substep post-loop (dispatch hardening, same pattern as
    # ``barotropic_face_depth``/``barotropic_een_seed``).
    barotropic_reconcile_target: str = "velocity_avg"
    # barotropic_after_reconcile (NEMO mlf_baro_corr, cfgs/DINO/MY_SRC/
    # stpmlf.F90:578 -> :754-765): NEMO reconciles the 3-D depth mean TWICE per
    # step and legoESM once.
    #
    #   NEMO site 1, dynspg_ts.F90:1171-1173, inside dyn_spg (stpmlf.F90:332),
    #     on the NOW level:  puu(Kmm) += un_adv*r1_hu(Kmm) - puu_b(Kmm).
    #     This is a WITHIN-STEP advecting velocity for tra_adv (:528); it is
    #     removed again at stpmlf.F90:787-790 (the .NOT.ln_bt_fw branch, live
    #     on the DINO card) and NEVER reaches the committed state.
    #   NEMO site 2, stpmlf.F90:754-765, AFTER dyn_zdf (:396): subtract the
    #     column's own thickness-weighted mean, add uu_b(Kaa).  This one IS
    #     committed, and it is what discards the implicit vertical solve's
    #     column-mean deposit -- measured +17.9 m3/s2 per southern u-row on the
    #     90-day DINO twin, 12x the realized spin-up rate, thrown away
    #     every step.
    #
    # legoESM has no site-2 analogue.  Its single reconciliation happens inside
    # the barotropic solve (``_reconcile_targets``) and the leap-frog combine
    # then pins the after-level column mean; nothing runs after the implicit
    # vertical solve, so legoESM keeps a residue of that deposit.
    #
    #   "off" (default)      -> unchanged, BIT-IDENTICAL.
    #   "nemo_mlf_baro_corr" -> run NEMO's site 2, after the implicit vertical
    #                           solve and before the Asselin filter.
    #
    # NOT ORTHOGONAL TO ``barotropic_reconcile_target`` -- they COMPOSE, and
    # only one of the four combinations is NEMO.  NEMO commits uu_b(Kaa), its
    # PRIMARY velocity-weighted boxcar, which is "velocity_avg"; the
    # transport-weighted un_adv/hu ("transport_avg") is the average NEMO
    # installs only transiently and then DELETES (stpmlf.F90:788).  So the
    # faithful pair is velocity_avg + nemo_mlf_baro_corr; transport_avg +
    # nemo_mlf_baro_corr commits, in NEMO's slot, the average NEMO throws away.
    #
    # ROUND-49 RETRACTION: treating the key_qco factor as cancelled is
    # algebraically valid but not execution-equivalent at the last bit.  The
    # faithful path carries raw pre-projection Kaa SSH, executes live e3u/e3v
    # reduction, then applies the independently built r1_hu/r1_hv post-factor.
    #
    # DINO still has no partial steps (namelist_cfg:70-72), but the live QCO
    # execution is not inert: its mathematically cancelling scale changes the
    # final few ULPs through multiplication/reduction/division association.
    #
    # SCOPE, named rather than left to be discovered: the site is in the
    # leap-frog family of outer steps only. Selecting it on forward_euler or
    # ab2 is rejected at model construction, not ignored.
    #
    # IT NOW RUNS ON THE FIRST STEP TOO (#1729, 2026-09-10). Everything below
    # this line used to describe a one-step gap: the forward-Euler start
    # returned out of ``_step_impl`` before reaching the site, and the model
    # emitted a one-time RuntimeWarning about it. NEMO runs mlf_baro_corr on
    # its l_1st_euler step (stpmlf.f90:534 is guarded on ln_dynspg_ts alone),
    # so the gap was real -- and it is now CLOSED rather than announced. The
    # Euler start is a parameterisation of the same body, so it reaches this
    # site like every other step, and the warning is deleted. The from-rest
    # drivers that carried the gap
    # (scripts/validate/ocean_fidelity/dino_1226/box_budget_run.py and
    # acc_momentum_budget.py, plus any from-rest run of the
    # nemo_dino_kamm_mlf card) no longer do; their step-1 numbers moved, so
    # baselines recorded before that commit are not comparable.
    #
    # MEASURED, so that the name of this option is not read for more than it
    # does: on the first step from rest it moves temperature, salinity and
    # sea level by EXACTLY 0.0 -- it is called after tra_zdf (stpmlf.f90:507)
    # and writes only the velocity arrays -- and it moves the velocity about
    # 3% FURTHER from NEMO's own kt=1 record. Faithful and slightly worse is
    # registered, not reverted.
    #
    # RETAINED RETRACTION (#1455): a previous version of this note said the
    # campaign's 90-day twin took the Euler branch. It did not -- 18 of 18
    # recorded twin builds bridged the before level explicitly. An earlier
    # wording, "empty for a bridged/restart twin", also stays retracted: it
    # was asserted of every run when it was only true of a bridged one.
    # Selecting this on an outer_integrator that has no such site
    # (forward_euler, ab2) is rejected at model construction, not ignored.
    #
    # Unknown value raises at outer-step entry (barotropic_common.
    # validate_after_reconcile), on both the leapfrog and the nemo_mlf path.
    barotropic_after_reconcile: str = "off"
    # AB2 time-centering of the barotropic slow forcing F_slow (matches the
    # Oceananigans split-explicit Gᵁ = AB2-extrapolated depth-integral of the 3D
    # tendency, vs legoESM's default current-time depth-mean).  Investigated for
    # the §5 no-in-substep-Coriolis path's barotropic geostrophic balance
    # (docs/dev-notes/issues/barotropic_mode_noise.md). Default False = bit-identical.
    barotropic_slow_forcing_ab2: bool = False
    # Barotropic solver selection (see docs/dev-notes/issues/barotropic_mode_noise.md).
    # ``"explicit_substep"`` (default) → existing forward-backward substep
    # loop with cosine/box time filter.
    # ``"implicit_cn"`` → single-step Crank-Nicolson free surface, PCG
    # Helmholtz solve.  Eliminates the chequerboard mode by construction;
    # no substepping, no time filter, no divergence damping needed.
    barotropic_solver: str = "explicit_substep"
    # Implicit-solver knobs (only used when ``barotropic_solver = 'implicit_cn'``).
    # 0.5 = pure Crank-Nicolson (2nd-order, no implicit damping); 1.0 =
    # fully backward (1st-order, maximum damping).  0.55 is the standard
    # MITgcm/MPAS-O choice — slightly past CN for chequerboard suppression
    # while staying close to 2nd-order in time.
    barotropic_implicit_theta_eta: float = 0.55
    barotropic_implicit_theta_pgf: float = 0.55
    barotropic_implicit_pcg_tol: float = 1.0e-10
    barotropic_implicit_pcg_maxiter: int = 200
    # Distributed (MPI) implicit-CN knobs.  Under MPI the stock
    # ``jax.scipy`` CG deadlocks (rank-local dot products + a residual-
    # dependent ``while_loop`` desynchronise the collective schedule), so
    # the multi-rank path runs a HAND-ROLLED fixed-iteration PCG of
    # exactly ``barotropic_implicit_pcg_fixed_iters`` iterations (static
    # ``fori_loop`` => uniform collective schedule, no deadlock),
    # UNROLLED and differentiated straight through (the halo
    # ``_sendrecv_vjp`` + the ``allreduce(SUM)`` dots are AD-safe;
    # ``custom_linear_solve`` is NOT used because it cannot transpose the
    # MPI-halo ``custom_vjp`` — see barotropic_common's module note).  The
    # single-rank path is UNCHANGED (still stock CG).  Default 60 is a
    # conservative estimate for 1e-10 residual on a diagonally-dominant
    # Helmholtz at 1°-¼°; it MUST be validated against the returned global
    # residual (``barotropic_implicit_pcg_residual_tol``) for each deck —
    # tripole-fold / coastal conditioning can require more.  See
    # docs/ocean/experiments/distributed_barotropic_pcg.md.
    barotropic_implicit_pcg_fixed_iters: int = 60
    barotropic_implicit_pcg_residual_tol: float = 1.0e-10
    # Force the fixed-iteration PCG even when not distributed.  Two uses:
    # (1) solver-matched serial parity references — the np>=2 implicit_cn
    # path ALWAYS runs the fixed-M PCG, so a serial reference using stock
    # CG differs at the solver-residual level by construction (parity
    # bisect job 8459362: identical "MISMATCH" across all halo knobs);
    # (2) performance — the fixed-M PCG measured FASTER single-rank than
    # stock CG (20.8 vs 24.6 ms, job 8458701).  Under a single process
    # the PCG's global dots are plain local sums (``is_multi_process()``
    # gate), so this is safe pre-arming inside an MPI job.
    barotropic_implicit_force_pcg: bool = False
    # Diagnostic only (default off = hot path unchanged): after every
    # implicit-CN solve, compute the TRUE global relative residual
    # ||rhs - A eta|| / ||rhs|| of the returned eta (post mass projection,
    # unweighted, so every PCG variant is scored in the same norm) and hand
    # it to the host via barotropic_common.record_true_residual.  Costs one
    # extra A_op + one reduction + a host callback per step: never time a
    # run with it on.
    barotropic_implicit_record_true_residual: bool = False
    # Distributed-PCG body variant (only used on the fixed-M PCG path):
    #   "standard"      — 2 sequentially-dependent reductions/iter.
    #   "single_reduce" — Chronopoulos-Gear recurrences, ONE batched
    #                     reduction/iter (M+1 vs 2M+1 per solve) — the
    #                     multi-node weak-scaling lever (probe 8460255:
    #                     np32 weak growth was allreduce-latency-bound).
    # Equivalent in exact arithmetic; differs at round-off (solver-
    # tolerance lane, not bit-exact).  Validated at solver dispatch
    # (unknown ⇒ ValueError).  OPT-IN, NOT a default (regime-dependent,
    # measured): single_reduce wins ONLY when the barotropic reductions
    # dominate the step — small per-rank tiles / high rank counts /
    # multi-node (LL12 rows/rank: +3-7% np2/4, job 8470723).  At a
    # PRODUCTION tile (rows/rank=48, job 8475875) the barotropic solve
    # is ~6-7% of the step (vmix dominates), so the variant is
    # within-noise neutral — NOT worth flipping the default and risking
    # the bit-repro lane.  Set it per deck when reduction-latency-bound.
    barotropic_implicit_pcg_variant: str = "standard"
    # Preconditioner for the implicit-CN Helmholtz PCG (validated at the
    # solver entry; unknown ⇒ ValueError):
    #   "jacobi"     — inverse diagonal (legacy default).
    #   "zonal_line" — exact periodic-tridiagonal solves per latitude
    #                  row (cyclic Thomas).  COMMUNICATION-FREE under
    #                  band MPI (each rank owns full longitude rows) and
    #                  inverts exactly the pole-tightened zonal
    #                  couplings that dominate the lat-lon condition
    #                  number — the EVP-block-preconditioner principle
    #                  (CESM POP, GMD 9:4209: fewer latency-bound
    #                  iterations for cheap local FLOPs).  W-self-adjoint
    #                  by construction (single_reduce-compatible).
    # OPT-IN, regime-dependent (measured, same caveat as the variant
    # above): zonal_line + M=20 is +20-26% at small/reduction-bound
    # tiles (LL12 ≤8/node, job 8475325) but ~neutral at a production
    # tile (rows/rank=48, job 8475875) where the barotropic solve is
    # only ~6-7% of the step AND the cyclic-Thomas's sequential
    # per-iteration FLOPs offset the M=60→20 iteration cut when
    # compute-bound.  Use it on reduction-latency-bound decks; the
    # default stays "jacobi".
    barotropic_implicit_preconditioner: str = "jacobi"
    # Rigid-lid streamfunction solver knobs (only used when
    # ``barotropic_solver = 'rigid_lid'``).  The rigid lid removes the free
    # surface entirely: the depth-integrated flow is non-divergent and carried
    # by a barotropic streamfunction ψ on vertex (corner) points, solved each
    # step from the elliptic vorticity equation ∇·((1/H)∇)ψ = curl((1/H)∫F dz)
    # (Veros core/external/solve_stream.py).  The column depth H is FIXED at the
    # bathymetry (no eta dependence).  ψ is integrated with Adams-Bashforth-2
    # reusing ``ab2_epsilon`` as the Veros AB_eps.  The elliptic solve is the
    # AD-safe ``jax.scipy.sparse.linalg.cg`` (the operator is symmetric).  The
    # net transport through multiply-connected/periodic-channel domains is set
    # by the island line-integral constraints (see rigid_lid_islands.py).
    rigid_lid_cg_tol: float = 1.0e-11
    rigid_lid_cg_maxiter: int = 1000
    # Wide-halo split-explicit barotropic (scaling-audit item 3; only used
    # when ``barotropic_solver = 'explicit_substep'``).  When True and a
    # lat-band decomposition is active, the substep loop exchanges ONE wide
    # halo (width = substeps-per-exchange x per-substep stencil reach) and
    # runs the substeps communication-free on the extended band, instead of
    # ~4 halo pads per substep — the latency lever at >=16 ranks (audit:
    # net-NEGATIVE at 2-GPU scale, where bandwidth beats message count; keep
    # it opt-in, flip per deck only with an A/B receipt).  Serial results are
    # value-identical; per-substep eta clamping runs in the LOCAL mode on
    # this path (see barotropic_substeps_wide_halo_latlon_cgrid's contract).
    barotropic_wide_halo: bool = False
    # Substeps per wide exchange (0 = auto: as many as the local band height
    # allows, i.e. floor(n_lat_local / stencil_reach), capped at the loop
    # length).  With strongly UNEVEN bands (--wet-balance) set this so
    # ``chunk x reach <= min band height`` across ranks — the halo pulls
    # rows from ONE neighbour only.
    barotropic_wide_halo_chunk: int = 0
    # Positional-stability tail: append new fields here (never mid-class).
    # Degree of the Chebyshev polynomial preconditioner (only used when
    # ``barotropic_implicit_preconditioner = 'chebyshev'``); higher = stronger
    # smoothing per solve at more A-op applies. A count, not a trainable float.
    barotropic_chebyshev_degree: int = 4
    # NEMO's split-explicit face depth on the fold-image V row
    # (dynspg_ts.f90:419-421, consumed at :437; same form at :480): NEMO's
    # wet surface V mask on that row and the T fold halo as the north
    # neighbour. False keeps the model's dry top V row (depth = hv_0 there).
    # Needs ``barotropic_face_depth = "nemo_ssh_avg"`` and raw NEMO masks.
    barotropic_fold_top_v_face_ssh: bool = False
    # NEMO's flux-form external velocity update in the written order
    # (dynspg_ts.f90:557-568): the bracket times the inverse exit depth.
    # False keeps the compiled division form. Requires the flux-form branch.
    barotropic_flux_update_nemo_literal: bool = False
    # NEMO forms rDt_e as the true quotient rn_Dt / REAL(nn_e, wp)
    # (dynspg_ts.f90:886). False keeps the compiler-folded reciprocal product.
    barotropic_substep_dt_nemo_literal: bool = False
    # NEMO's loop-entry hu_e/hv_e is h0 * (1 + r3(Kmm))
    # (dynspg_ts.f90:329-330). Read only by the literal flux-form update.
    barotropic_entry_depth_nemo_literal: bool = False
    # NEMO's north-fold exchange (sign +1) of the U-, V- and F-point thickness
    # ratios the solver's EEN coefficients are stretched with
    # (stprk3_stg.f90:163; T-pivot rules lbcnfd.f90:639-749): the pivot row of
    # the V and F ratios is the mirrored row below, the second half of the U
    # ratio's pivot row its mirrored first half.  False keeps the bare
    # stencil values there.  T-pivot fold, pivot row stored.
    barotropic_een_ratio_fold_exchange: bool = False
    # The solver's EEN coefficients read the mesh's own pivot row of fe3mask
    # (dommsk.f90:232 exchanges fmask, :258 freezes it; the T-pivot F rule
    # makes that row the mirrored row below).  False overwrites the row with
    # the halo row's source, two rows below.  One fold unit with the option
    # above: the solver refuses one without the other.
    barotropic_een_fe3mask_pivot_row: bool = False
    # NEMO's written order for the U-, V- and F-point thickness ratios the
    # solver's EEN coefficients are stretched with (domqco.f90:266-269,
    # :281-285): times the stored reciprocal face area, not divided by the
    # area.  False keeps the division.  e1 * e2 face areas only.
    barotropic_een_ratio_written_order: bool = False
    # The solver's literal fold unit (raw hu_0/hv_0, the fold-image V row's
    # transport zhV, its materialised product, the end-of-substep exchange)
    # also under vector-form momentum: those statements sit outside NEMO's
    # vector/flux branch (dynspg_ts.f90:413-421, :436-438, :594).  False
    # keeps the unit to flux-form decks only.
    barotropic_literal_fold_unit_vector_form: bool = False
    # NEMO namdyn_spg ``rn_bt_alpha``.  No physical default: every NEMO card
    # states its resolved deck value, including cards whose selected filter
    # makes the value inert.  ``None`` is an unset sentinel and the NEMO-card
    # validator plus every consuming nn_bt_flt=1/2/3 path refuse it.
    nemo_barotropic_filter_alpha: float | None = None
    # Card-selected: the literal external-mode bundle (raw reference face
    # depths, unmasked/materialised V transport, boundary association) on a
    # FLUX-form card.  Selected by OVERFLOW and LOCK_EXCHANGE, whose kt=1-10
    # NEMO-record distances it leaves equal; not by the VORTEX cards, where it
    # moved VORTEX-SMT further from its record (user decision 2026-10-17).
    nemo_literal_external_mode_flux_form: bool = False


class RuntimeChecksConfig(NamedTuple):
    """Runtime validity-bound parameters (#501 config grouping).

    The sanity bounds checked by ``_assert_runtime_invariants`` (gated by
    ``enable_runtime_checks``): the maximum |eta| and the tracer (T, S) min/max
    bounds.  Field names are unchanged so the flat YAML / legacy-kwarg interface
    maps 1:1 through ``LatLonCGridOceanConfig.from_flat``.

    ``min_water_column_m`` is deliberately NOT grouped here: it is a physical
    wet-cell thickness floor read by grid-agnostic shared code
    (``ocean_conservation_fixer``, layer-thickness helpers) that also runs on the
    cube ``OceanConfig`` path, so it stays a flat field to keep that read uniform
    across config types.
    """

    enable_runtime_checks: bool = False
    max_abs_eta_m: float = 1.0e4
    temperature_min_c: float = -5.0
    temperature_max_c: float = 45.0
    salinity_min_psu: float = 0.0
    salinity_max_psu: float = 50.0


class LateralViscosityConfig(NamedTuple):
    """Lateral momentum viscosity parameters (#501 config grouping).

    Harmonic (Laplacian) ``A_h`` with latitude / equatorial shaping,
    biharmonic ``B_h``, and the Smagorinsky eddy-viscosity coefficients —
    the lateral momentum dissipation closure for the lat-lon C-grid ocean.
    Field names are unchanged so the flat YAML / legacy-kwarg interface
    maps 1:1 through ``LatLonCGridOceanConfig.from_flat``.  Includes the Leith
    closure (``C_leith``) and the tripole polar-cap A_h boost (``A_h_cap_*``).
    """

    # --- Lateral (harmonic Laplacian) viscosity ---
    # ``None`` = DERIVE from the mesh (see resolution_scaled_lateral_viscosity
    # and A_h_ref / A_h_ref_dx_m below); any float = an explicit pin.
    A_h: float | None = 1.0e4
    # Anchor for a DERIVED ``A_h`` (``A_h=None``).  ``A_h_ref`` is the value
    # the anchor mesh runs today and ``A_h_ref_dx_m`` is that mesh's narrowest
    # WET cell, carried to full float precision so the anchor reproduces
    # ``A_h_ref`` bit-identically rather than to within a rounding.
    # ``A_h_dx_m`` records the spacing a derived value came from (0 = pinned),
    # so a saved configuration says which mesh its viscosity belongs to.
    # Appended at the END of the block: positional construction of existing
    # callers stays valid.
    A_h_ref: float = 1.0e5                  # [m²/s] at the reference spacing
    # [m] eORCA1.2 narrowest wet cell, measured on a FLOAT64 grid.  The same
    # mesh built in float32 gives 21286.244140625, so a run whose metrics are
    # single precision derives a viscosity agreeing to ~1e-8 relative rather
    # than bit-identically -- 8 significant digits, not a behaviour change.
    A_h_ref_dx_m: float = 21286.244008030702
    A_h_dx_m: float = 0.0                   # [m] spacing used (0 = pinned)
    A_h_lat_scaling: bool = False  # When True, A_h is scaled by cos(lat)^N to
                                    # keep the grid Reynolds number latitude-
                                    # independent on lat-lon grids.  Default
                                    # False to preserve bit-exact regression on
                                    # legacy configs.
    A_h_cos_power: int = 1         # Exponent N on cos(lat) used when
                                    # ``A_h_lat_scaling`` is True.  Equivalent
                                    # to Veros's ``hor_friction_cosPower``.
                                    # N=1 (constant grid Reynolds, default) is
                                    # the production choice; N=2 (constant
                                    # viscous CFL, legacy) preserves the
                                    # pre-2024 convention.
    A_h_floor: float = 0.0         # Minimum effective A_h [m²/s] after latitude
                                    # scaling.  Prevents viscosity from vanishing
                                    # at extreme latitudes.  Recommended 1000.0
                                    # for grids extending past 85°.
    A_h_eq_boost: float = 1.0      # Equatorial Laplacian-viscosity shaping.
                                    # When != 1, multiplies A_h by 1 + (boost-1)
                                    # * exp(-(lat/sigma)²).  > 1: extra
                                    # dissipation near the equator where f→0
                                    # leaves no rotational stiffness.  < 1 (>0):
                                    # equatorial REDUCTION — NEMO ORCA1's
                                    # eddy_viscosity_3D file drops ahm 20000 →
                                    # 1000 m²/s at the equator so the EUC can
                                    # exist; 0.05 with sigma ~7° mimics it.
                                    # Targets unconstrained equatorial dynamic
                                    # response at coarse resolution that drives
                                    # runaway upwelling cold tongues.  Typical
                                    # production: 3-10.  Only multiplies A_h
                                    # (momentum); K_h (tracers) is untouched
                                    # so water masses stay intact.
    A_h_eq_sigma_deg: float = 5.0  # Gaussian half-width in degrees of the
                                    # equatorial boost.  Typical 3-7°
                                    # (~equatorial waveguide width).
    A_h_merid: float = 0.0        # Meridional-only Laplacian viscosity [m²/s].
                                    # Applies d²u/dy² directly at u-faces and
                                    # d²v/dy² at v-faces — a scalar operator
                                    # that damps meridional structure (2Δy mode)
                                    # without affecting zonal flow.  Independent
                                    # of A_h.  Use on lat-lon grids where
                                    # dx/dy anisotropy makes isotropic A_h
                                    # either too strong (zonal) or too weak
                                    # (meridional).

    # --- Biharmonic viscosity ---
    B_h: float = 0.0
    B_h_lat_scaling: bool = True   # Apply (cos(lat)/cos_max)⁴ scaling to B_h.
                                    # Default True (MOM6 convention) prevents
                                    # CFL violation at poles where dx shrinks.
                                    # Set False to keep full B_h everywhere
                                    # (requires smaller dt for CFL safety).
    # FESOM2 resolution-scaled biharmonic: B(x) = B_h_gamma0 * h(x)^3 per face
    # with h = sqrt(dx*dy) at that face (fesom_jax momentum.py: per-stage
    # coef^2 = max(gamma0, gamma1|du|, gamma2|du|^2) * len; gamma0 = 0.003 m/s
    # is the FLOOR of that flow-aware form -- the gamma1/gamma2 velocity terms
    # are NOT represented here, so eddying regions get less dissipation than
    # FORCA20; FESOM has no Laplacian).
    # 0 = off.  Applied in the conservative form -lap(B(x) lap u).  Explicit
    # stability, forward Euler on uniform rectangular cells:
    # gamma0*dt/h <= 1 / (8 (dx/dy + dy/dx)^2), i.e. 1/32 on squares (3e-4
    # at h = 1.5 km, dt = 150 s) and tighter on anisotropic cells; variable
    # metrics and the fold rows have no closed-form bound, the arm is the
    # check.  Mutually exclusive with B_h and B_h_lat_scaling: set B_h = 0
    # and B_h_lat_scaling = False; needs the 2-D face metrics (tripole).
    B_h_gamma0: float = 0.0
    B_h_barotropic: float = 0.0  # Biharmonic hyperviscosity coeff [m^4/s]
                                   # applied to the DEPTH-MEAN (U_bar,
                                   # V_bar) only, via the F_slow channel
                                   # of the implicit-CN barotropic
                                   # solver.  Damps the barotropic
                                   # standing mode at deep cells next
                                   # to steep slopes without touching
                                   # baroclinic geostrophy (which lives
                                   # in u' = u_3d - U_bar).  HIM/MOM6
                                   # BIHARMONIC_BAROTROPIC analog.
    # --- Smagorinsky eddy viscosity ---
    C_smag: float = 0.0            # Biharmonic Smagorinsky coefficient
    C_smag_lap: float = 0.0        # Laplacian Smagorinsky coefficient.
                                    # When > 0, adds flow-adaptive Laplacian
                                    # viscosity A_smag = (C·dx)²·|D| via the
                                    # energy-stable stress-tensor operator.
                                    # MOM6 OM4 uses 0.15. Additive with A_h.
    smag_cfl_safety: float = 0.125  # When > 0, cap the Laplacian-Smagorinsky
                                    # coefficient at the per-cell tuned ceiling
                                    # ``smag_cfl_safety * area * cos^2(lat) / dt``
                                    # (see laplacian_smag_cfl_cap; the larger
                                    # stricter-than-CFL ceiling the WBC cold-
                                    # start needs) so it can be
                                    # cranked high to damp western-boundary-
                                    # current jets WITHOUT self-CFL-violating at
                                    # the sharp jet (the WBC cold-start blowup).
                                    # ~0.125 (1/8) is a safe 2-D Laplacian cap.


    # Leith viscosity coefficient (Leith 1996).  When > 0 enables
    # flow-adaptive biharmonic viscosity ``-∇²(A_L ∇²u)`` with
    # ``A_L = (C_L · Δ)³ · |∇ζ|`` (or ``sqrt(|∇ζ|² + |∇δ|²)`` when
    # ``C_leith_modified = True``).  Typical values: 1.0–2.0.  Appended
    # at the END of the NamedTuple so existing positional call sites
    # keep working.
    C_leith: float = 0.0
    C_leith_modified: bool = False

    # --- Polar-cap viscosity boost (tripolar fold support) ---
    # Appended at the end of the NamedTuple to preserve positional
    # construction semantics for legacy callers.  When > 1, multiplies
    # A_h by 1 + (boost − 1) · S(|lat| − cap_lat_deg) where S is a
    # smooth tanh ramp of width ``A_h_cap_width_deg``.  Damps the
    # bipolar-cap cascade on tripolar grids where the cos(lat) scaling
    # drops to zero at the fold boundary but the deformed cap cells
    # need stronger dissipation than ``A_h_floor`` alone provides.
    # Typical ORCA1 production: 5–20.  Disabled by default (1.0) to
    # preserve bit-exact regression on legacy lat-lon configs.
    A_h_cap_boost: float = 1.0
    # Latitude (°N) at which the polar-cap boost ramp begins.  For
    # tripolar grids, set close to the ``fold_lat`` of the
    # FoldDescriptor.  Typical 70–80°.
    A_h_cap_lat_deg: float = 75.0
    # Half-width of the polar-cap boost tanh transition [°]; default 5°.
    A_h_cap_width_deg: float = 5.0
    # --- Prescribed latitudinal A_h profile (NEMO nn_ahm_ijk_t=-30 shape) ---
    # ORCA1 reads its momentum viscosity from eddy_viscosity_3D.nc: 20000
    # m2/s midlatitude REDUCED to ~1000 within ~2 deg of the equator.  This
    # field carries that shape as a per-cell-centre-latitude RATIO to ``A_h``
    # (a TUPLE of n_lat floats -- hashable, so the config stays a static jit
    # constant).  ``None`` (default) = off, bit-identical.  When set it
    # REPLACES the Gaussian ``A_h_eq_boost`` shaping (setting both raises at
    # the viscosity stage: two overlapping equatorial shapes silently
    # multiply); the polar-cap boost and ``A_h_floor`` still compose on top.
    # Built by the driver from the file's zonal median (see run_omip_core2
    # --A-h-profile-file); v-face values are midpoint-averaged from these.
    A_h_lat_profile: tuple | None = None
    # v-face (n_lat+1) profile OVERRIDE, set ONLY by the SPMD wrapper (#1666):
    # a band derives its v-faces from its LOCAL cell profile, which wall-copies
    # the band edges and so gets the interior band SEAMS wrong (first-order,
    # material for a sharp profile -- codex+GLM).  The wrapper computes the
    # exact global v-face profile once and band-slices it here so each band's
    # seam faces match serial.  ``None`` (serial / non-profile) = derive from
    # ``A_h_lat_profile``, bit-identical to before.  Hashable tuple (static).
    A_h_lat_profile_v: tuple | None = None

class PolarFilterConfig(NamedTuple):
    """Fourier polar-filter parameters (#501 config grouping).

    The lat-lon pole CFL stabiliser (zonal Fourier-mode truncation poleward
    of the cutoff).  Field names unchanged so the flat YAML / legacy-kwarg
    interface maps 1:1 through ``LatLonCGridOceanConfig.from_flat``.
    """

    # --- Fourier polar filter (lat-lon pole CFL stabiliser) ----------------
    # A global lat-lon ocean has converging meridians: dx = R*dlon*cos(lat) -> 0
    # at the poles, so explicit advection/metric terms violate CFL near the pole
    # and the cold-start blows up (~day 0.25) regardless of integrator.  When
    # enabled, ``LatLonCGridOceanModel`` truncates the zonal Fourier modes of the
    # CURRENTS that exceed the per-latitude CFL limit poleward of the cutoff (the
    # existing ``grids.polar_filter``, already used by the atmosphere C-grid).
    # Temperature, salinity and sea level are not filtered: a Fourier filter mixes
    # them through land and sills and does not keep heat, salt or water.
    # Rows too narrow for the explicit lateral tracer mixing get an implicit zonal
    # one instead, in flux form (``_mix_tracers_in_narrow_rows``).
    # Land faces are filled with the zonal mean of the row's wet faces before the
    # FFT and restored afterward, and that mean is kept.
    # The energy the filter takes from the currents is heat of the row
    # (``frictional_heating``).
    # Off by default (bit-exact for tripole/regression configs).  NOTE: even
    # mask-aware, a lat-lon grid cannot be fully faithful in the land-locked
    # Arctic (basins still couple weakly across the pole) — that is why the
    # faithful OMIP path uses the ORCA tripole; this is for the lat-lon grid's
    # own stability + a tropics/mid-lat/SH comparison.
    use_polar_filter: bool = False
    polar_filter_cutoff_lat_deg: float = 60.0
    # Max wave speed [m/s] setting the per-latitude CFL wavenumber cap (external
    # gravity wave ~200-300 m/s; larger -> more aggressive truncation).
    polar_filter_max_wave_speed: float = 300.0
    # Fraction of the theoretical CFL wavenumber kept (<1 for margin).
    polar_filter_safety_factor: float = 0.85


# Deferred to break the state <-> physics import cycle: importing
# ``legoesm.ocean.physics.tidal_forcing`` runs ``ocean/physics/__init__`` ->
# ``combined`` -> ``from legoesm.ocean.state import OceanState, OceanSurfaceForcing,
# OceanTendencies``. Those three (the ONLY state symbols the physics package
# imports) are all defined ABOVE, so by this point the cycle resolves cleanly —
# whereas a top-of-file import would fault (state mid-init). Needed at class-def
# time for the ``tidal_forcing`` default below.
from legoesm.ocean.physics.tidal_forcing import TidalForcingConfig  # noqa: E402



def resolution_scaled_lateral_viscosity(dx_min_m: float, config) -> float:
    """Laplacian viscosity for a mesh whose narrowest WET cell is ``dx_min_m``.

    Held fixed across resolutions, ``A_h`` is explicitly unstable on a finer
    mesh: the ∇² operator's limit is ``A_h·Δt·(1/Δx² + 1/Δy²) ≤ 1/2``, which on
    an isotropic cell is ``A_h·Δt/Δ² ≤ 1/4``, so a value tuned at ~21 km
    violates it at 1.5 km.  Measured on the two real meshes: 1e5 m²/s
    puts eORCA1.2 at 0.033 of the limit and ORCA12 at 26x OVER it, and an
    ORCA12 cold start diverges at step 10 with a 193 m/s current while the same
    run with a lowered viscosity completes 100 steps at 0.195 m/s.

    The scaling is ``A_h(Δ) = A_ref · (Δ/Δ_ref)²``, which holds the diffusive
    number ``A_h·Δt/Δ²`` — i.e. the distance to the stability limit — CONSTANT
    across meshes: every mesh inherits the margin the anchor mesh has today
    (0.033 at Δt = 150 s).  The ``Δ¹`` alternative, NEMO's ``ldf_dyn`` velocity-
    scale convention, was measured and REFUSED: it gives ORCA12 7078 m²/s, a
    diffusive number of 0.47, which is unstable.

    The SMALLEST wet cell is the statistic, not the mean: on a tripole /
    lat-lon family the meridians converge, so the spacing spans ~5x on eORCA1.2
    and ~6x on ORCA12 as a permanent property of the grid, and the explicit
    limit follows the narrowest cell.  ``min(Δx, Δy)`` is a PROXY for the
    anisotropic combination above -- measured, the true equivalent-isotropic
    spacing is 0.75x of it on eORCA1.2 and 0.85x on ORCA12 -- but the same
    proxy is used for the anchor and for the target, so the ratio carries
    across CONSERVATIVELY: measured against the true anisotropic limit the
    derived ORCA12 value sits at 0.045 of it versus the anchor's 0.059, i.e.
    0.76x the anchor's margin, not an equal one.  ONE scalar for the
    whole domain is a deliberate limitation: the median cell is 4.2x the
    narrowest on ORCA12, so the mid-latitudes run ~17x less viscous than a
    median-anchored rule would make them, with the flow-dependent Smagorinsky
    term (which the recipe keeps on) supplying the rest.  A per-cell field is
    the alternative and is the user's decision, not this function's.  Land cells are excluded because
    the grid builder clamps their metrics to a floor (exactly 1000 m on both
    meshes), which carries no resolution information at all.

    Returns ``config.A_h`` unchanged whenever it is not ``None`` — that is the
    explicit pin, including ``0.0`` for no lateral viscosity.

    Parameters
    ----------
    dx_min_m : narrowest WET cell spacing of the mesh the model runs on [m].
    config : LateralViscosityConfig

    Returns
    -------
    float
        The viscosity [m²/s] to run with.
    """
    if config.A_h is not None:
        return config.A_h
    if not (dx_min_m > 0.0):
        raise ValueError(
            "resolution_scaled_lateral_viscosity: the narrowest wet cell must "
            f"be positive, got {dx_min_m!r} m")
    if not (config.A_h_ref_dx_m > 0.0):
        raise ValueError(
            "resolution_scaled_lateral_viscosity: A_h_ref_dx_m must be "
            f"positive, got {config.A_h_ref_dx_m!r} m")
    # A_h_ref = 0 or NaN would disable the viscosity silently: NaN passes the
    # scheme's own ``A_h < 0`` validation and then makes every ``A_h > 0``
    # gate false (codex).
    if not (config.A_h_ref > 0.0) or config.A_h_ref != config.A_h_ref:
        raise ValueError(
            "resolution_scaled_lateral_viscosity: A_h_ref must be a positive "
            f"finite viscosity, got {config.A_h_ref!r} m^2/s")
    return config.A_h_ref * (dx_min_m / config.A_h_ref_dx_m) ** 2


def wet_min_spacing(grid, land_mask, *, clamp_floor_m: float = 0.0) -> float:
    """Narrowest WET cell of a curvilinear C-grid mesh [m].

    ``min(dx_T, dy_T)`` over cells the land mask calls ocean.  The mask is
    required: the grid builder floors EVERY per-cell metric at ``clamp_floor_m``
    (1000 m by default), and degenerate land / fold cells sit on that floor, so
    the minimum over ALL cells is the floor on every mesh and says nothing about
    resolution.

    ``clamp_floor_m`` guards the other end of the same clamp: on a mesh fine
    enough for WET cells to reach the floor, this statistic saturates and the
    derived viscosity would silently stop scaling.  That refuses rather than
    returning a plausible number.  Pass 0.0 to skip the check (a grid built
    without a floor).
    """
    import numpy as _np

    dx = _np.minimum(_np.asarray(grid.dx_T, dtype=_np.float64),
                     _np.asarray(grid.dy_T, dtype=_np.float64))
    wet = _np.asarray(land_mask) > 0.5
    if wet.shape != dx.shape:
        raise ValueError(
            f"wet_min_spacing: land mask {wet.shape} does not match the "
            f"grid metrics {dx.shape}")
    if not wet.any():
        raise ValueError("wet_min_spacing: the land mask has no ocean cells")
    d_min = float(dx[wet].min())
    if clamp_floor_m > 0.0 and d_min <= clamp_floor_m * (1.0 + 1.0e-9):
        raise ValueError(
            f"wet_min_spacing: the narrowest WET cell ({d_min:g} m) sits on "
            f"the grid builder's metric floor ({clamp_floor_m:g} m), so the "
            "mesh's true spacing is not recoverable and a derived coefficient "
            "would silently stop scaling with resolution. Rebuild the grid "
            "with a smaller floor, or pin the coefficient explicitly.")
    return d_min

class ENSVorticityConfig(NamedTuple):
    """Required NEMO ENS production choices; no physical defaults."""

    scheme: str
    ln_dynvor_msk: bool


class LatLonCGridOceanConfig(NamedTuple):
    """Configuration for the lat-lon C-grid FV ocean model.

    ~70 fields. This docstring is the *map* the flat field list lacks; the
    fields group as:

    - **Physical constants**: ``g``, ``rho_0``, ``constants`` (ConstantsConfig).
    - **Grid metric convention** (#1226): ``metric_convention`` ("exact"
      default | "nemo_isotropic" for the NEMO DINO oracle cards).
    - **Lateral (harmonic) viscosity**: ``A_h`` + ``A_h_lat_scaling``,
      ``A_h_cos_power``, ``A_h_floor``, ``A_h_eq_boost``/``A_h_eq_sigma_deg``,
      ``A_h_merid``, ``A_h_cap_*``.
    - **Biharmonic viscosity**: ``B_h`` + ``B_h_lat_scaling``, ``B_h_barotropic``.
    - **Eddy-viscosity closures**: ``C_smag``, ``C_smag_lap``, ``C_leith``,
      ``C_leith_modified``, ``slope_foot_*``.
    - **Tracer diffusivity / vertical mixing**: ``K_h``, ``K_bih``, ``A_v``,
      ``K_v``, ``implicit_vertical_mixing``.
    - **Bottom drag**: ``bottom_drag_r`` + ``bottom_drag_bbl_thickness``,
      ``bottom_drag_bg_velocity`` (physics-level BottomDragConfig is deprecated).
    - **Barotropic solver**: ``barotropic_solver``, ``n_barotropic_substeps``,
      ``bebt``, ``barotropic_div_damp``, ``barotropic_diffusion_*``,
      ``maxvel_barotropic``, ``barotropic_time_filter``, ``barotropic_implicit_*``,
      ``differentiable_barotropic``.
    - **Numerics choices**: ``tracer_advection``, ``momentum_advection``,
      ``ke_gradient_scheme``, ``weno_d_term``, ``pgf_scheme``,
      ``tracer_time_integrator``/``ab2_epsilon``, ``hyperdiff_coeff``.
    - **EOS / eddy param / physics**: ``eos`` (+ ``eos_linear``), ``gm_redi``,
      ``physics`` (full OceanPhysicsConfig pipeline).
    - **Conservation & freshwater**: ``use_conservation_fixer``,
      ``fix_volume``/``fix_heat``/``fix_salt``, ``fix_eta_drift``,
      ``freshwater_closure``, ``S_ref``.
    - **Runtime invariant checks**: ``enable_runtime_checks`` + bounds
      (``min_water_column_m``, ``max_abs_eta_m``, ``temperature_min/max_c``,
      ``salinity_min/max_psu``).

    Minimal run (everything else defaults to sane Earth values)::

        cfg = LatLonCGridOceanConfig.from_flat()       # constant A_v/K_v, no physics pipeline

    Production-style::

        cfg = LatLonCGridOceanConfig.from_flat(
            A_h=3e4, A_h_lat_scaling=True, B_h=1e10, C_smag=0.15,
            bottom_drag_r=2.5e-3, implicit_vertical_mixing=True,
            barotropic_solver="implicit", eos="wright",
            physics=OceanPhysicsConfig(...),  # KPP/TKE + GM/Redi
        )

    Section headers below mark the contiguous top run of fields. The trailing
    fields (from ``n_barotropic_substeps`` on) are kept in *chronological*
    append order to preserve positional construction for legacy callers, so
    they span several topics — use the group-map above to locate them, not the
    physical field order.
    """

    # --- Physical constants ---
    # There is exactly ONE storage for them: the ``constants: ConstantsConfig``
    # field declared further down.  ``g`` / ``rho_0`` / ``omega`` are READ-ONLY
    # PROPERTIES over it (see below), and ``from_flat`` ROUTES the flat kwargs
    # ``g=``/``rho_0=``/``omega=``/``c_sw=``/``R_earth=`` into it exactly like
    # every other #501 grouped sub-config.
    #
    # They used to be separate NamedTuple fields, which made two independent
    # constant surfaces that silently disagreed: the NEMO/DINO oracle cards set
    # the flat ``g`` = NEMO's standard gravity and it reached the momentum path,
    # while every consumer of ``config.constants.g`` (compute_N2, the GM/Redi
    # slope and ldf_eiv kappa builders, KPP/TKE) kept the ``legoesm.constants.g``
    # default -- a 5.0e-5 relative gap that WAS the entire production N^2
    # residual against NEMO's own dumped rn2b.  A card could set ``g`` and have
    # it silently not apply.  Single storage makes that divergence structurally
    # impossible: there is no second number to forget, and ``_replace(g=...)`` /
    # a positional ``LatLonCGridOceanConfig(g=...)`` now fail LOUDLY instead of
    # half-applying.  ``omega`` feeds the GM/Redi Treguier ldf_eiv f20 taper and
    # MUST equal the value that built ``grid.f`` (#1226).

    # T/u-face horizontal metric convention (#1226) fed to
    # ``legoesm.grids.latlon.ensure_geometry`` at model construction.
    # ``"exact"`` (default, BIT-IDENTICAL to every prior release) is the
    # true finite-difference ``dy_T = R*dphi`` + exact spherical-cap
    # ``area_T``. ``"nemo_isotropic"`` reproduces NEMO's DINO
    # usr_def_hgr.F90 closed form ``pe1t = pe2t`` (see
    # create_mercator_grid's docstring for the full citation) -- ONLY the
    # nemo_dino_kamm*/nemo_faithful_grid oracle cards set this; every other
    # recipe stays on "exact". The separate selector below chooses the
    # corrected versus legacy dx_v latitude only when this convention is
    # nemo_isotropic on a variable-dlat grid; the #516 shared-metric
    # invariants hold under either value. Dispatch raises in
    # LatLonCGridOceanModel._validate_config on an unknown value.
    metric_convention: str = "exact"

    # Latitude used by the V-face zonal metric on variable-dlat,
    # nemo_isotropic grids. ``nemo_vpoint`` is the corrected #1455 behavior;
    # ``legacy_tracer_midpoint`` exists only as a controlled attribution arm.
    # It is forwarded to ensure_geometry and affects dx_v only.
    vface_zonal_metric_evaluation: str = "nemo_vpoint"

    # Where the Coriolis parameter at the v-point / vertex is EVALUATED
    # (#1455).  Fed to ``legoesm.grids.latlon.ensure_geometry`` at model
    # construction, exactly like ``metric_convention`` above.
    #   "cell_average"  (default, BIT-IDENTICAL to every prior release)
    #                   f_v is the mean of the two adjacent tracer rows' f.
    #   "face_latitude" f_v = 2*Omega*sin(phi_face), evaluated AT the v-face;
    #                   an analytic F-point fallback only where V and F share
    #                   latitude.
    # Generic paths read f_v. File-backed NEMO EEN/ENE arms carry and read a
    # separate native grid.ff_f because V and F differ on a curvilinear grid.
    # NB a grid that ARRIVES as a pre-built LatLonCGridGeometry (the NEMO
    # bridge builds one) is passed through ensure_geometry unchanged, so the
    # convention must be selected where THAT geometry is built.  The model
    # raises rather than silently ignoring a non-default request in that case
    # (LatLonCGridOceanModel._validate_config).  Dispatch raises on an unknown
    # value there too.
    coriolis_placement: str = "cell_average"

    # --- Lateral viscosity (#501 grouped into LateralViscosityConfig) ---
    lateral_viscosity: LateralViscosityConfig = LateralViscosityConfig()

    # --- Bottom drag (dynamics-level; #501 grouped into DynBottomDragConfig;
    #     the physics-pathway BottomDragConfig is deprecated — set drag here) ---
    bottom_drag: DynBottomDragConfig = DynBottomDragConfig()

    # --- Tracer diffusivity & vertical mixing (A_v/K_v are constant fallbacks
    #     unless a physics vertical-mixing scheme / implicit_vertical_mixing
    #     overrides them) ---
    K_h: float = 0.0
    K_bih: float = 0.0
    A_v: float = 1.0e-3
    K_v: float = 1.0e-4

    # === Chronological (positional-stability) tail — grouped in the docstring
    #     map, NOT by field order: barotropic solver, conservation, numerics
    #     choices, runtime-check bounds, polar-cap boost, EOS/physics, constants.
    barotropic: BarotropicConfig = BarotropicConfig()
    hyperdiff_coeff: float = 0.0
    use_conservation_fixer: bool = False
    fix_volume: bool = True
    fix_heat: bool = True
    fix_salt: bool = True
    # Issue #271: standalone end-of-step volume-drift projection that
    # runs independently of ``use_conservation_fixer``.  The lat-lon
    # C-grid path leaks ~0.4 mm/yr of mean eta with ETOPO bathymetry
    # (0.06 mm/yr flat) because the partial-cell face masking creates a
    # small mismatch between the depth-integrated tracer transport and
    # the barotropic ``Hu_avg``.  This projection forces
    # ``sum(eta_new * area) == sum(eta_old * area) + dt * sum(F_eta * area)``
    # exactly each step, identical in spirit to MOM6/NEMO/MITgcm
    # practice.  Default-on for lat-lon C-grid; MPAS already conserves
    # to machine precision.
    fix_eta_drift: bool = True
    min_water_column_m: float = 0.5
    runtime_checks: RuntimeChecksConfig = RuntimeChecksConfig()
    # "virtual_salt_flux" acts as such only where the volume is fixed (rigid lid,
    # prescribed flow); with a free surface it is "real_freshwater".
    freshwater_closure: str = "virtual_salt_flux"
    S_ref: float = 35.0          # Reference salinity for virtual salt flux [PSU]
    # When True, remove the area-mean of the net freshwater flux from the
    # virtual-salt closure so the surface freshwater conserves GLOBAL SALT (the
    # OMIP global freshwater correction; matches the MPAS config field). Default
    # False keeps the legacy raw-flux behaviour bit-exact. Volume is already
    # conserved separately via ``fix_eta_drift``.
    normalize_freshwater: bool = False
    tracer_advection: str = "tvd"  # "upwind", "centered" (unlimited 2nd-order, Veros adv_flux_2nd), "tvd" (Van Leer), "superbee" (Sweby/Veros), "ppm_fct", "fct2" (NEMO traadv_fct 2nd/2nd), "ppm", "dst3", "dst3_multidim", "som", "weno5", "weno7"
    gm_redi: object = None         # GMRediConfig or None; enables GM/Redi lateral mixing
    physics: object = None
    eos: str = "wright"
    eos_linear: object = None
    # Coefficients for eos="nemo_seos" (NEMO's simplified/linear law, the
    # ``ln_seos`` branch of ``eosbn2.F90``).  ``None`` keeps
    # ``NemoSEOSConfig()``'s DINO defaults, which is what every card that
    # selected this EOS before relied on; a card whose ``&nameos`` block
    # differs from DINO's (VORTEX) MUST pass its own here, because a defaulted
    # physical coefficient is a hidden choice.
    eos_nemo_seos: object = None  # NemoSEOSConfig when eos="nemo_seos"
    # Slope-foot viscosity enhancement (MOM6 OM4 KH_BG_2D analog).
    # When > 0, multiplies horizontal viscosity (A_h Laplacian, Smagorinsky,
    # Leith) in the bottom N levels by 1 + alpha · tanh(|∇H|/H/δ),
    # locally enhancing dissipation over steep slopes (African shelf,
    # ITF, equatorial trenches). Targets the f≈0 + steep-bathymetry
    # instability mode that constant viscosity cannot reach.
    slope_foot_alpha: float = 0.0       # 0 = disabled; production: 3.0
    slope_foot_threshold: float = 0.1   # MOM6 default
    slope_foot_n_levels: int = 5        # bottom 5 levels
    momentum_advection: str = "vector_invariant"  # "vector_invariant", "weno5", "weno7", "weno9", "flux_form"
    # Kinetic-energy gradient scheme for the vector-invariant form.
    # ``"centered"`` (default; legacy bit-exact): legoESM's existing
    # ``KE = 0.5·((⟨u⟩ᵢ)² + (⟨v⟩ⱼ)²)`` form. The standard centered
    # C-grid scheme suffers the Hollingsworth-Kallberg instability over
    # stratified flow on sloping bathymetry (see #263).
    # ``"hollingsworth"``: NEMO 4.2.1 dynkeg.F90 ``nkeg_HW`` form
    # (Hollingsworth, Kållberg & Renner 1983; Arakawa & Hsu 1990).
    # Wider (3-row) stencil that smooths spurious vortex stretching.
    # Strongly recommended for stratified ocean over realistic
    # bathymetry (NEMO turns this on by default via ``nn_dynkeg=1``).
    ke_gradient_scheme: str = "centered"
    weno_d_term: bool = True  # Include WENO D-term (divergence flux, Silvestri Eqs. 31-32).
                              # Implemented with proper split: matching-direction divergence
                              # is WENO-upwinded, cross-direction stays centered (Appendix C).
                              # Set False to disable the divergent-mode dissipation.
    # WENO vector-invariant smoothness measure (Silvestri et al. 2024). Selects
    # the "V" vs "D" scheme family for momentum_advection in {weno5,weno7,weno9}:
    #   "split"    (default, = W*V, Oceananigans CrossAndSelfUpwinding): vorticity
    #              uses VELOCITY smoothness {ζ;u} (Eq 43) and divergence uses the
    #              FULL-divergence smoothness {δU; D} (Eq 45). Lower implicit
    #              dissipation / higher effective resolution (the paper's W9V).
    #   "standard" (= W*D, OnlySelfUpwinding): vorticity uses self-smoothness
    #              {ζ;ζ} (Eq 37) and divergence uses self-smoothness {δU; δU}
    #              (Eq 44). The paper notes the divergence choice "has a large
    #              impact on the solution" (W9D is markedly more dissipative).
    weno_smoothness: str = "split"
    # DECOUPLED divergence-flux (D-term) smoothness, independent of the vorticity
    # smoothness above. Oceananigans' WENOVectorInvariant uses TWO independent
    # choices: ``vorticity_stencil`` (VelocityStencil, Eq 43 = our "split" vorticity)
    # AND ``upwinding`` (OnlySelfUpwinding, Eq 44 = "standard"/self divergence) — a
    # mix the single ``weno_smoothness`` flag cannot express ("split" forces the
    # divergence to the more-aggressive Eq-45 full-divergence smoothness; "standard"
    # forces the vorticity to self-smoothness). At marginal (eddy-permitting)
    # resolution the Eq-45 divergence under-dissipates the 2dx grid mode and a
    # baroclinic-eddy field runs away, while Oceananigans (Eq-44 self-divergence)
    # saturates. ``None`` (default) = follow ``weno_smoothness`` for BOTH (bit-
    # identical to the historical behaviour); set ``"standard"`` to get the faithful
    # Oceananigans OnlySelfUpwinding divergence while keeping ``weno_smoothness=
    # "split"`` VelocityStencil vorticity.
    weno_divergence_smoothness: str | None = None
    # Sadourny ENSTROPHY-CONSERVING metric weighting of the vorticity-flux transport
    # velocity. Oceananigans' WENOVectorInvariant builds the transport at the u-point as
    # v̂ = 0.25·Σ(Δx_v·v)/Δx_u (vector_invariant_advection.jl: ℑxᶠᵃᵃ(ℑyᵃᶜᵃ,Δx_q·v)·Δx⁻¹),
    # a Δx (cos-lat) WEIGHTED average — the Sadourny form that conserves enstrophy at
    # FINITE amplitude on a non-uniform metric. legoESM's default forms v_at_u / Fv_at_u
    # as PLAIN 4-point averages (Δx-weighting dropped), which under-dissipates the
    # finite-amplitude 2Δx grid mode (the §5 residual). True selects the faithful
    # metric-weighted transport (and the matching Δy weighting on û for the v-equation);
    # False (default) keeps the plain average (bit-identical to historical behaviour; a
    # no-op on uniform-metric Cartesian grids where Δx_v ≡ Δx_u).
    vortcor_enstrophy_metric: bool = False
    # Reconstruct the RELATIVE VORTICITY ζ directly in the WENO vorticity flux (the
    # Oceananigans WENOVectorInvariant form: flux = v̂·ζᴿ with ζᴿ = WENO(ζ₃ᶠᶠᶜ)), instead
    # of legoESM's default POTENTIAL-vorticity form (reconstruct q=ζ/h, ×mass-flux h·v).
    # The two are identical when h is uniform (η≈0, linear), but at FINITE amplitude η
    # makes h vary and WENO(ζ/h)·(h·v) ≠ WENO(ζ)·v (the WENO is nonlinear over the
    # h-varying stencil) — a candidate for the §5 finite-amplitude under-dissipation.
    # Faithful ONLY on flat-bottom / no-partial-cell setups (the Oceananigans idealized
    # cases): the q-form is retained by default because it conserves potential enstrophy
    # on partial-cell topography (AL81 triad; real ETOPO). False (default) = q-form.
    vortcor_reconstruct_zeta: bool = False
    # Vector-invariant vorticity flux scheme (relative + optionally planetary).
    #   "al81" (default) — Arakawa-Lamb 1981 / EEN 12-point triad
    #     (``pv_flux_al81_partial_cell``): energy + potential-enstrophy
    #     conserving, robust on partial-cell ETOPO.  Planetary Coriolis handled
    #     separately (matsuno_split / explicit_ab2).
    #   "ene" — NEMO ``vor_ene`` Sadourny-1975 2-point ENERGY-conserving form
    #     (``pv_flux_ene``, NEMO ``ln_dynvor_ene``, the GYRE default). Selects
    #     ENE for the RELATIVE-vorticity flux stencil ONLY (wired with
    #     ``f_vtx=None``); the planetary Coriolis is NOT routed here — it stays in
    #     the separate path (``coriolis_cgrid`` / matsuno_split / explicit_ab2),
    #     which is byte-identical to ENE-planetary on a uniform-metric grid.
    #     ``pv_flux_ene`` CAN fold planetary f into the same ``q=(f+ζ)/h`` operator
    #     (pass ``f_vtx``), but that is not the wired default. NEMO oracle fidelity.
    #   "ens_total" — NEMO ``vor_ens`` Sadourny-1975 ENSTROPHY-conserving
    #     form with total vorticity and the optional compiled relative-
    #     vorticity mask.  The shipped SWG card selects this arm.
    #     Dispatched in ``_bc_pv_flux``; an unknown value raises ValueError there.
    # ENS cards pass ``ENSVorticityConfig(scheme="ens_total",
    # ln_dynvor_msk=...)`` so the NEMO mask switch is required and carries no
    # default.  Plain strings retain every pre-existing card byte-for-byte.
    vorticity_scheme: str | ENSVorticityConfig = "al81"
    # Boundary-q convention for the AL81/EEN PV flux at land-adjacent vertices:
    # "neumann_fill" (default; smooth fill — WENO-stencil safety) or "nemo_live"
    # (NEMO vor_een ln_dynvor_msk=F: coast shear-vorticity stays LIVE in the
    # triads; select on NEMO-faithful cards). Unknown raises in the operator.
    een_q_boundary: str = "neumann_fill"
    # NEMO vor_een on a T-pivot north fold: the u trend on the pivot T row
    # reads vv, e3v and vmask on the fold-image V row above it
    # (dynvor.f90:767, :779-780), where NEMO holds the lbc_lnk image of the
    # row below.  True hands the 3-D vorticity trend that image row; False
    # (default) is the bit-identical legacy path whose compact V mask leaves
    # the row dry.  Selected explicitly by a card; needs an active fold.
    # Declared once at the append-only NamedTuple tail below.
    # F-point (vertex) layer-thickness rule for the AL81/EEN PV flux:
    # "min" (default, bit-identical legacy) — MITgcm hFacZ convention, min
    #   over the 4 surrounding ACTIVE cells (Adcroft-Hill-Marshall 1997 /
    #   Pacanowski-Gnanadesikan 1998; see pv_flux_al81_partial_cell docstring).
    # "nemo_avg" — NEMO nn_e3f_typ=1 (dynvor.F90::vor_een, masked AVERAGE:
    #   sum of the 4 surrounding e3t·tmask / count of wet surrounding cells).
    #   The two coincide on a uniform-depth interior; at step vertices the
    #   min-rule undervalues e3f (biased low) while nemo_avg matches NEMO's
    #   own dumped vorticity tendency more closely (#1226 item 10). Unknown
    #   value raises in the operator.
    een_e3f_scheme: str = "min"
    # Horizontal metric weighting on the AL81/EEN transport:
    # "off" (default, bit-identical legacy) — the per-unit-width form, exact
    #   on a uniform-metric grid.
    # "nemo" — NEMO dyn_vor's own weighting (dynvor.F90:791-792 weights the
    #   meridional transport by e1v, :804 divides the u-tendency by e1u, and
    #   symmetrically e2u/e2v for v). Retaining the factors makes discrete
    #   enstrophy conservation exact on the sphere; dropping them leaves an
    #   O(dcos phi) residual that grows as dphi*tan(phi), i.e. largest at high
    #   latitude. This is the SAME weighting barotropic_coriolis="een_metric"
    #   already applies on the barotropic path. Unknown value raises in
    #   _bc_pv_flux.
    een_metric_weighting: str = "off"
    # WENO vertical momentum advection of the FULL velocity (matches Oceananigans, which
    # advects the full horizontal momentum vertically) instead of legoESM's default
    # baroclinic PERTURBATION u'=u−U_bar. The two differ by the flux-form redistribution
    # −∂(w·U_bar)/∂z = U_bar·∇·u_h (depth-integral zero; U_bar is depth-independent so
    # there is NO extra WENO dissipation, only this redistribution term legoESM omits).
    # Candidate for the INTERIOR finite-amplitude baroclinic-eddy runaway (the §5 residual
    # is at the front, NOT the walls). False (default) = perturbation (bit-identical).
    weno_vertadv_full_velocity: bool = False
    # GH #480: rate [1/s] of the N/S free-slip-wall 2dx-in-lon grid-mode filter,
    # localised to the first/last 8 wall rows (zero in the interior). Default 0.0
    # (OFF). Needed only for eddy-permitting channel runs with WENO vector-invariant
    # momentum + free-slip walls (e.g. the Silvestri §5 jet), where the rotational
    # 2dx wall mode is un-dissipatable by advection (no zonal velocity). NOT a
    # domain viscosity/closure — a boundary Shapiro filter on the wall rows only.
    wall_grid_filter_rate_s: float = 0.0
    # GH #480 (faithful root fix): zero-gradient (Neumann) fill the tracer over
    # land BEFORE the flux-form advection reconstruction, so the wide WENO
    # stencil at the first wet faces sees a flat extension instead of the masked
    # cold land cell (T=0).  The masked cold cell otherwise manufactures a
    # spurious near-wall tracer front that a 2dx-in-lon v perturbation amplifies
    # into an un-dissipatable grid mode at free-slip walls (the §5 eddy-permitting
    # blow-up).  This is the physical no-flux insulating wall = Oceananigans'
    # clean grid-edge wall; the wall-face flux stays zero (mass_flux_u/v), so
    # wet-domain tracer is conserved and interior values are unchanged.  It is a
    # strict no-op where there is no land (periodic/global aquaplanet).  Default
    # ON: the masked cold-cell contamination is a bug for any masked-land run.
    tracer_wall_neumann_fill: bool = True
    # Pressure-gradient force scheme on partial cells.  ``"adcroft"``
    # (default): existing centered-diff p_prime + Adcroft & Campin 2004
    # face-PGF correction.  ``"smc03"``: full Shchepetkin & McWilliams
    # 2003 density-Jacobian PGF with harmonic-mean monotonized slope
    # reconstruction — closes the BH partial-cell gap by avoiding the
    # single-level z-spike that the Adcroft correction produces and that
    # drives the 2Δz computational mode.  See
    # docs/ocean/experiments/density_jacobian_pgf_plan.md.  Pure z*:
    # ``"adcroft"`` = gradient along the levels + ``-g rho' grad(depth)``.
    pgf_scheme: str = "adcroft"
    # Vertical quadrature of the baroclinic pressure anomaly p'.
    # "trapezoid" (default): between the centres of the actual (squeezed or
    # cut) cells; with pgf_scheme="adcroft" the exact partner of centred tracer
    # fluxes in the energy exchange, and no force at rest for a density linear
    # in depth.  "nemo_trapezoid": the same recurrence (NEMO dynhpg) on the
    # coordinate's own T-depth ladder.  "cell_integral": half-cell cumsum of
    # the cell value, with the Adcroft & Campin (2004) one-sided shift on cut
    # cells; differs by (g/4)·Δdz·Δρ' per interface, and creates or destroys
    # energy (1.5-3 % of the exchange over an uneven floor).
    pgf_quadrature: str = "trapezoid"
    # Depth the EOS pressure term sees.  With pgf_quadrature="trapezoid" the
    # pressure force always takes rho_0 g depth, as the energy does; for the
    # other quadratures and for GM/Redi, "insitu" (default):
    # the in-situ hydrostatic pressure integral p=g·Σρ·dz — recovers depth
    # ~(ρ̄/ρ0)·gdept (a ~0.5% stretch).  "geometric": feed p=ρ0·g·gdept from
    # the coordinate's geometric T-depth ladder (z_coord.t_depth_ref, NEMO
    # gdept_1d) so the EOS reconstructs gdept exactly — matches NEMO
    # eos_insitu.  Only the NEMO-fidelity path selects "geometric"; requires
    # z_coord to carry t_depth_ref and eos rho0 == config.rho_0 (auto-wired).
    eos_depth: str = "insitu"
    # Tracer time integration for the flux-form advection step.
    # "euler" (default): forward Euler (1st-order).
    # "ab2": Adams-Bashforth 2 with stabilization (MITgcm convention).
    #   Formally 1st-order when ab2_epsilon > 0, but error constant is
    #   ~epsilon * dt, much smaller than Euler's ~dt.  Set ab2_epsilon=0
    #   for pure 2nd-order (less stable).  CFL limit is ~0.72 (tighter
    #   than Euler's ~1.0).
    # "rk3": RK3 in Butcher-tableau form (3rd-order, 3x advection cost).
    #   Uses effective tendency F_eff = F0/6 + F1/6 + 2*F2/3 for exact
    #   conservation.  Note: the Shu-Osher SSP (monotonicity) property
    #   is NOT preserved in this form — new extrema may appear with
    #   nonlinear limiters (TVD, WENO, FCT).
    tracer_time_integrator: str = "euler"  # also "ab2", "rk3" (SSP), "rk3_ws" (NEMO dt/3,dt/2,dt)
    # NEMO's key_RK3 is one coupled, unbranched scheme identity: Kmm stage
    # transports, the two-step FCT predictor, the per-stage barotropic
    # correction, and the distinct advecting-transport mean are mandatory
    # parts of tracer_time_integrator/momentum_time_integrator="rk3_ws".
    # NEMO has no switches for those internal choices, so neither does the
    # public legoESM configuration.  Causal A/B controls use private test hooks.
    # stprk3_stg.F90:257-274,433-446; traadv_fct.F90:470-641.
    # Advective bottom boundary layer.  0 disables it; 2 selects NEMO's
    # Campin--Goosse density-driven scheme (trabbl.F90:415-454).  Unlike the
    # removed RK3 micro-selectors, this is an actual NEMO namelist switch.
    bbl_adv_option: int = 0
    bbl_gamma_s: float = 0.0
    # NEMO trabbl diffusive arm.  0 disables it; 1 selects nn_bbl_ldf=1.
    # Kept beside the advective selector because NEMO permits the two arms
    # independently, even though the certified ORCA2 deck selects only ldf=1.
    bbl_diffusive_option: int = 0
    bbl_aht_m2_s: float = 0.0
    ab2_epsilon: float = 0.1  # AB2 stabilization (MITgcm ABepsBar) — also the
    #   Adams-Bashforth ε for the OUTER integrator (Veros AB_eps=0.1).
    # Outer (baroclinic) time integrator. "forward_euler" (default) = the existing
    # single-step split-explicit scheme. "ab2" = Adams-Bashforth-2 on the EXPLICIT
    # tendency with implicit vertical mixing applied ONCE afterward (Veros-faithful;
    # core/thermodynamics.py tracers + core/external/solve_stream.py momentum):
    #   X*      = X^n + (1.5+ε)·ΔX_expl^n − (0.5+ε)·ΔX_expl^{n-1}
    #   X^{n+1} = ImplicitVertMix(X*)
    # where ΔX_expl is the explicit-only forward-Euler increment (NOT including the
    # implicit vertical mixing), carried on ``{T,S,u,v}_incr_prev``. The barotropic
    # mode is kept from the barotropic solve (un-AB2'd); only the baroclinic momentum
    # deviation is AB2'd. Because implicit vertical mixing is applied once (a
    # backward-Euler solve), the scheme is UNCONDITIONALLY stable in the vertical and
    # compatible with convective adjustment. Do NOT combine with
    # ``tracer_time_integrator="ab2"`` (double-AB2 of the explicit tracer tendency).
    # CONSERVATION: AB2 extrapolates the tracer CONTENT h·T, so heat and salt are
    # conserved under a moving free surface and when water enters (#3489); at fixed
    # layer thickness (Veros's rigid lid) that is the extrapolation of T itself.
    # "leapfrog" = NEMO Modified-Leap-Frog (stpmlf.F90, key_qco): three time
    # levels Nbb(t-dt)/Nnn(t)/Naa(t+dt) with the explicit combine
    #   X(Naa) = X(Nbb) + 2dt·RHS(Nnn),   RHS incl. Coriolis (een_total EEN triad),
    # implicit vertical friction/diffusion (dyn_zdf) applied backward-Euler over
    # rDt=2dt on the after-state, and the Robert-Asselin time filter on the now
    # fields   X(Nnn) <- X(Nnn) + asselin_gamma·(X(Nbb) - 2·X(Nnn) + X(Naa)).
    # First step is a forward Euler start (dt, no filter) — NEMO l_1st_euler.
    # Requires coriolis_scheme="explicit_ab2" (Matsuno off; Coriolis in the RHS),
    # implicit_vertical_mixing=True, ab2_scope="total". The before-state Nbb is
    # carried on the state's {u,v,T,S,eta}_before fields. Default "forward_euler"
    # keeps every existing config bit-identical.
    outer_integrator: str = "forward_euler"
    # Robert-Asselin(-only) time-filter coefficient rn_atfp for
    # outer_integrator="leapfrog" (NEMO DINO uses the plain RA filter, NOT the
    # Robert-Asselin-Williams variant — dynatf_qco.F90:144 / traatf_qco.F90:209).
    # NEMO default rn_atfp=0.1. Ignored unless outer_integrator="leapfrog".
    asselin_gamma: float = 0.1
    # How the leap-frog/nemo_mlf combine advances tracers.
    #   "concentration"      — T(Naa) = T(Nbb) + (T_expl - T(Nnn)) + diss, i.e.
    #       a bare CONCENTRATION increment.  Under a moving (z-star/vvl)
    #       coordinate this does NOT conserve tracer content: measured drift
    #       +8.6e-6 in globally-integrated heat over 200 forcing-free steps,
    #       LINEAR in step count (#1226). Refused for moving layers; valid only
    #       for fixed-thickness coordinates or a rigid lid, where the forms agree.
    #   "thickness_weighted" — NEMO ``trazdf.F90:271-278``:
    #           e3t(Kaa)·T(Kaa) = e3t(Kbb)·T(Kbb) + 2·rdt·e3t(Kmm)·RHS
    #       combine CONTENT, then divide by the after-thickness.  Trends carry
    #       the Kmm ("now") thickness and the before-state carries e3t(Kbb),
    #       exactly as NEMO weights ``ts(:,:,:,:,Nrhs)``.  NEMO conserves
    #       content to roundoff (+3.4e-16 on the identical test).
    # Default "thickness_weighted": NEMO has no other form with a moving surface,
    # and "concentration" also changes the salt content when it rains (#3489).
    tracer_combine: str = "thickness_weighted"
    # Implicit (backward-Euler) vertical mixing.  When True (default):
    #   1. The PE tendency function skips the explicit ``A_v`` viscous
    #      block (lines tagged ``if config.A_v > 0 ...``).
    #   2. The vertical-mixing and ``enhanced_diffusion`` convection
    #      schemes are called with ``apply_diffusion=False`` — they
    #      return zero local-diffusion tendency but still produce the
    #      K_v / A_v profile and (for KPP) the non-local counter-
    #      gradient flux.
    #   3. After the barotropic step, tracer advection, and GM/Redi,
    #      the model step applies an unconditionally-stable backward-
    #      Euler tridiagonal solve to ``T, S, u, v`` using the summed
    #      K_v / A_v profiles.
    # Removes the explicit-diffusion CFL limit ``dt < dz² / (2 K)``,
    # which becomes binding when ``K_conv = 1 m²/s`` is active with
    # surface dz < 30 m or when vertical resolution is increased.
    # MOM6 / NEMO / POP / MITgcm all use this approach, and MPAS
    # (`MPASOceanConfig`) also defaults True. The lat-lon default was
    # flipped from False to True on 2026-05-14 after a DINO forced run
    # at j=0,i=26 hit the explicit-CFL bound under KPP-driven cold
    # restoring (see docs/ocean/experiments/dino_replication_plan.md
    # Finding 5). Set explicit ``implicit_vertical_mixing=False`` to
    # reproduce the historical explicit-diffusion behavior.
    implicit_vertical_mixing: bool = True

    # Ocean-scoped physical constants (Phase G, G-C1) -- the SINGLE storage for
    # g / rho_0 / omega / c_sw / R_earth (see the "Physical constants" block at
    # the top of the class). Defaults reference legoesm.constants (canonical
    # Earth). A recipe pins these to a reference model (e.g. Veros, NEMO) either
    # by passing ``constants=<ConstantsConfig>`` or by passing the flat
    # ``g=``/``rho_0=``/``omega=``/``c_sw=``/``R_earth=`` kwargs to
    # :meth:`from_flat`, which routes them here.
    # NOTE: no field whose default
    # READS the `constants` module may be declared after this one — the default
    # here assigns the class-body name `constants` to a ConstantsConfig
    # instance, shadowing the module. Fields with literal defaults (e.g.
    # momentum_flux_scheme below) are fine to append.
    constants: ConstantsConfig = ConstantsConfig()
    # Horizontal momentum-flux reconstruction, used ONLY when
    # momentum_advection="flux_form": "upwind" (1st-order, dissipative, stable)
    # or "centered" (2nd-order, non-dissipative). Ignored by the
    # vector_invariant / weno momentum paths. Literal default -> safe after
    # `constants`.
    momentum_flux_scheme: str = "upwind"
    # Stage-8 VERTICAL momentum-advection scheme (independent of the HORIZONTAL
    # momentum_advection dispatch). Selects how -d/dz(w·u) is discretized:
    #   "upwind_perturbation" (DEFAULT) — 1st-order interface upwind of the
    #     BAROCLINIC PERTURBATION u' = u - U_bar, in the form that belongs to
    #     the horizontal terms: -w·du'/dz next to momentum_advection=
    #     "vector_invariant", the flux -d/dz(w·u') next to "flux_form".
    #     Carries an implicit vertical viscosity ~|w|·dz/2 that damps
    #     baroclinic shear. The flux form also OMITS the depth-integral-zero
    #     redistribution term -d/dz(w·U_bar) (advecting only the perturbation
    #     drops the barotropic-momentum part).
    #     Until 2026-12 the flux was used next to the vector-invariant terms
    #     too: a source +u' * div_h(h v) / h (1-degree lat-lon ocean, weak
    #     friction: +14 m/s per day on a 5 m/s equatorial surface current,
    #     which ran away).
    #   "centered_full" (VEROS-FAITHFUL) — 2nd-order CENTERED, energy-conserving
    #     flux of the FULL velocity u (= u' + U_bar), matching the vertical part
    #     of Veros core/momentum.py momentum_advection
    #     (flux_top = 0.25·(u[k+1]+u[k])·(w+w_east)). Restores the w·U_bar
    #     redistribution and removes the upwind implicit viscosity. UNLIMITED ⇒
    #     dispersive (no monotonicity, no implicit viscosity): stability rests on
    #     dt_mom + A_v/TKE friction, like Veros. The ACC recipe opts in.
    #   "nemo_advective" (NEMO-FAITHFUL, #1226) — the ADVECTIVE form w·du/dz
    #     transcribed from dynzad.F90, with w e1e2t-area-weighted-interpolated
    #     to BOTH the u- and v-face (NEMO's own interpolation). Differs from
    #     "centered_full"'s FLUX form d(w·u)/dz by u·dw/dz at every level —
    #     measured as the WHOLE #1226 dyn_zad mismatch (residual corr -0.9992,
    #     ratio 0.998 against NEMO's own dumped dyn_zad trend).
    # The WENO momentum paths (momentum_advection in {weno5,weno7}) own their own
    # vertical reconstruction and ignore this field. Literal default -> safe
    # after `constants`. Validated at config construction; unknown -> ValueError.
    # "centered_full" is REJECTED in combination with
    # adaptive_implicit_vertadv=True (that path replaces the explicit
    # in-tendency vertical advection entirely, so it would be a silent no-op).
    vertical_momentum_scheme: str = "upwind_perturbation"
    # #1226 level-29-onset fix (zad_level29_onset_walk.py, commit b6d0d9877):
    # ONLY consumed by vertical_momentum_scheme="nemo_advective". Selects how
    # nemo_advective_vertical_momentum_advection masks its bottom/straddling
    # u-/v-faces -- see VALID_ZAD_BOTTOM_FACE_MASK in
    # legoesm.ocean.vertical for the full NEMO-transcription rationale.
    # "min_rule" (default, bit-identical): AND-of-neighbours interface mask.
    # "nemo_faithful": dynzad.F90:86-119 has NO interior mask at all; masking
    # is deferred to dynzdf.F90:121's post-hoc *umask(jk) on the tendency.
    zad_bottom_face_mask: str = "min_rule"
    # Coupled QCO operand evaluation for NEMO dynzad.  "generic" preserves
    # the historical z-star w + min-face thickness path byte-for-byte;
    # "nemo_literal" supplies Kaa-continuity ww and live Kmm e3u/e3v as one
    # inseparable operand pair.  Only meaningful with nemo_advective.
    zad_qco_evaluation: str = "generic"
    # Post-barotropic WZV call-2 composition. ``nemo_literal`` pairs the
    # second Kmm hdiv with actual barotropic Kaa r3t; depends on the coupled
    # call-1 QCO operands above. Generic default is byte-compatible.
    wzv_call2_evaluation: str = "generic"
    # Round 163 (Decision 55, note AT): NEMO's SECOND per-stage continuity
    # solve for the momentum vertical advection (stprk3_stg.f90:360), only
    # meaningful when ``wzv_call2_evaluation == "nemo_literal"``. This is an
    # EXPLICIT per-card choice, not inferred from any other field (EOS
    # included) -- every card whose resolved configuration reaches the
    # nemo_literal branch MUST set it, ``True`` or ``False``, or the model
    # raises rather than guessing. GYRE-zco sets ``True`` (measured, landed,
    # round-163 receipt); ORCA2-zps also sets ``True`` under Decision 58 after
    # its ten-step ladder measurement. ``None`` here is a construction default
    # only, refused by the model at STEP-TIME if the card also resolves
    # ``nemo_literal`` without overriding it.
    nemo_stage_momentum_wzv_split: bool | None = None
    # Which NEMO time-stepping program's after-SSH slot the FIRST wzv call
    # reads, and therefore what its scale-factor term is built from:
    #   "rk3_extrapolated"   -- NEMO's RK3 leaves the previous step's linear
    #       extrapolation there (stprk3.F90:225), which stp_2D turns into
    #       r3t(:,:,Kaa) (stp2d.F90:149) just before CALL wzv (stp2d.F90:153).
    #   "leapfrog_continuity" -- NEMO's modified leapfrog fills the same slot
    #       from the barotropic continuity in ssh_nxt before wzv_MLF reads it.
    # This is an EXPLICIT per-card choice and is NOT inferred from the time
    # integrator or from any other field: keying it on a sibling selector is
    # the hidden coupling decision 75 bans and round 163 rejected once
    # already.  Every card whose resolved configuration reaches the
    # nemo_literal ZAD branch MUST state one of the two, or the model raises
    # rather than guessing.  "" here is a construction default only.
    nemo_first_wzv_after_ssh: str = ""
    # Lateral (harmonic) momentum-viscosity OPERATOR form. Selects how the A_h
    # Laplacian viscosity acts on the vector velocity field:
    #   "vector_laplacian" (default) — legoESM's VECTOR Laplacian
    #     ∇²_vec(u,v) = grad(div) − k×grad(curl) (``vector_laplacian_cgrid``),
    #     which carries the spherical curvature coupling between u and v. The
    #     paired K_diss_h (when source_kdiss_h+kdiss_h_flux_form) is the Helmholtz
    #     form A_h·(div²+ζ²) (``vector_laplacian_dissipation_cgrid``). DEFAULT ⇒
    #     every existing run is BIT-IDENTICAL.
    #   "flux_divergence" — Veros's component-wise FLUX-DIVERGENCE harmonic
    #     friction ∇·(A_h∇u), ∇·(A_h∇v) per velocity component, with NO
    #     curvature coupling (``flux_divergence_viscosity_cgrid``; matches
    #     ``veros/core/friction.py`` ``harmonic_friction``). The same cos(lat)
    #     A_h scaling (``A_h_lat_scaling``/``A_h_cos_power``) is applied INSIDE the
    #     flux as Veros's ``enable_hor_friction_cos_scaling``/``hor_friction_cosPower``.
    #     The paired K_diss_h is the energy-consistent component-wise A_h·|∇u|²
    #     (Veros ``calc_diss_u``/``calc_diss_v``), built from the SAME face fluxes.
    #     B_h biharmonic / Smagorinsky / Leith are unaffected (they still use the
    #     vector operators). The ACC recipe opts in. Literal default -> safe after
    #     `constants`.
    lateral_viscosity_operator: str = "vector_laplacian"
    # #1455: e3 (layer-thickness) weighting of the "nemo_div_curl" div/curl,
    # ONLY meaningful when lateral_viscosity_operator="nemo_div_curl" (raises
    # otherwise). "off" (default, bit-identical) keeps the documented
    # simplification (divergence_cgrid/curl_vertex_cgrid weight only the
    # horizontal e1/e2 metrics, never e3); "nemo_e3" restores NEMO's e3u/e3v/e3f
    # weighting inside the div/curl (dynldf_lev_rot_scheme.h90:22-29,41,51),
    # closing the topographic-step residual on the dyn_ldf gate rows. See
    # nemo_ldf_lap_viscosity_e3_cgrid.
    lateral_viscosity_e3_weighting: str = "off"
    # WHERE the "nemo_div_curl" operator's ahmt/ahmf coefficient comes from,
    # mirroring NEMO's namdyn_ldf nn_ahm_ijk_t.  "nemo_ldf_c2d" (default,
    # bit-identical) is nn_ahm_ijk_t=20: ldf_c2d builds 1/2*rn_Uv*MAX(e1,e2)
    # from the grid metrics. "nemo_constant" is nn_ahm_ijk_t=0: A_h is the
    # resolved 1/2*rn_Uv*rn_Lv scalar assigned directly at every T/F point.
    # "nemo_ahm_3d_file" is nn_ahm_ijk_t=-30: the whole
    # 3-D field is READ (ldfdyn.f90:348-353) and supplied by the card on
    # z_coord.nemo_ldf_ahmt / nemo_ldf_ahmf; A_h's MAGNITUDE is then unused by
    # this operator and only its positivity still selects it, exactly as rn_Uv
    # is unused in NEMO's own -30 arm.  Raises on anything else, on the file
    # source without those operands, and on the file source combined with a
    # no-slip side drag or the flux-form K_diss_h diagnostic, both of which do
    # read the scalar A_h or a latitude profile.
    lateral_viscosity_coefficient_source: str = "nemo_ldf_c2d"
    # Lateral side boundary condition for the harmonic viscosity:
    #   "free_slip" (default) — viscous flux zeroed at walls (∂u_tang/∂n = 0).
    #   "no_slip"  — MITgcm no_slip_sides: adds the wall side-drag
    #                -(2/Δy)·A_h·u (mom_u_sidedrag / mom_v_sidedrag, sideDragFactor=2).
    #   "nemo_shlat" — NEMO rn_shlat: coastal vorticity points take the value
    #                lateral_shlat in the vector Laplacian (requires
    #                lateral_viscosity_mask_levels="per_level"; no side drag).
    lateral_side_bc: str = "free_slip"
    # Asynchronous ("distorted-physics") time stepping: dt_mom = dt / dt_mom_ratio.
    # The `dt` passed to step()/integrate_scan IS dt_tracer (the clock — Veros
    # advances vs.time by dt_tracer), and momentum + the barotropic solve + implicit
    # vertical FRICTION are integrated with the SHORTER dt_mom, while tracers +
    # continuity/eta + implicit vertical DIFFUSION + the clock use dt_tracer. This is
    # Veros's dt_mom≠dt_tracer (acc.py dt_mom=4800, dt_tracer=43200 ⇒ ratio 9): NOT a
    # subcycle (momentum() runs once), an under-relaxation that accelerates the
    # transient to the SAME steady state. Default 1.0 ⇒ dt_mom == dt_tracer == dt ⇒
    # BIT-IDENTICAL. Requires barotropic_solver="rigid_lid" when != 1.0: under the
    # rigid lid the column depth H is fixed, so the tracer flux-form update (h fixed)
    # is exactly dt-independent and tracer mass is conserved; a moving free surface
    # would mix a dt_mom-evolved thickness with a dt_tracer flux divergence and leak
    # O((dt_tracer−dt_mom)·∂h/∂t) tracer mass (rejected at config validation).
    dt_mom_ratio: float = 1.0
    # Apply the surface TRACER forcing (T*/S* restoring + prescribed q_net +
    # penetrating shortwave) IMPLICITLY inside the backward-Euler vertical-mixing
    # solve — matching Veros, which adds ``dt_tracer·forc/dz[surface]`` to the
    # implicit vertical-diffusion tridiagonal RHS at weight 1.0
    # (``veros/core/thermodynamics.py``), NOT as an AB2-extrapolated explicit
    # tendency. When True, that surface forcing is WITHHELD from the explicit
    # ``dT_dt``/``dS_dt`` (so under the faithful AB2 outer integrator it is not
    # over-applied by the 1.6× extrapolation) and routed into
    # ``LatLonCGridOceanTendencies.surface_tracer_forcing``, which the model step
    # adds (× dt_tracer) to the tracer solve INPUT before the tridiagonal solve.
    # WIND STRESS (→ du_dt/dv_dt) is unaffected — it is explicit/AB2'd in BOTH
    # legoESM and Veros and already matches. Requires
    # ``implicit_vertical_mixing=True`` (the implicit solve is where the source
    # is placed); rejected otherwise at config validation. Default False ⇒
    # current EXPLICIT surface-forcing placement ⇒ BIT-IDENTICAL.
    surface_forcing_implicit: bool = False
    # NEMO dynzdf-style IMPLICIT wind-stress deposition: withhold the explicit
    # top-cell kick (stage-10b') and instead (a) add tau/(rho0 dz0)*dt_mom to
    # the top cell of the implicit vertical momentum solve's RHS (the stress
    # deposits smoothly over the Ekman layer WITHIN the solve, no impulsive
    # ~0.1 m/s per-step surface kick at dt=14400 — a grid-scale w-noise
    # source, plan §G), and (b) add the depth-mean tau/(rho0 H) to the
    # barotropic F_slow (NEMO stp2d's explicit wind term). The depth mean the
    # solve deposits is then re-imposed to the barotropic solution by
    # barotropic.nemo_stage_mean_imposition (stprk3_stg:440) — REQUIRED with
    # this flag (validated at model init). Default False: bit-identical.
    surface_stress_implicit: bool = False

    # --- Adaptive-implicit vertical momentum advection ---
    # (Shchepetkin 2015 / NEMO ``ln_zad_Aimp``).  Appended at the end of
    # the NamedTuple to preserve positional construction for legacy
    # callers.  When True, the explicit first-order-upwind vertical
    # momentum advection (which has no vertical-CFL limit and amplifies a
    # spurious ``w`` super-exponentially in thin cells -- the documented
    # OMIP cold-start "vertadv" runaway) is replaced by a Courant-split
    # explicit/backward-Euler-implicit scheme that is unconditionally
    # stable, monotone, and conservative.  The split uses the
    # barotropic-consistent ``w`` at the step level, so when enabled the
    # vertical momentum advection is applied AFTER the barotropic solve
    # (the tendency keeps only its depth mean, zero for a flux form).
    # Disabled by default (False) to preserve bit-exact regression on
    # legacy lat-lon configs; real eORCA/OMIP production runs enable it.
    adaptive_implicit_vertadv: bool = False

    # --- Outer baroclinic momentum time integrator ---
    # "euler" (default): single-step forward-Euler of the momentum
    #   perturbation tendency (legacy; bit-exact).
    # "rk3": 3-stage SSP-RK3 (Shu-Osher) of the momentum perturbation
    #   tendency, mirroring NEMO's RK3 outer step (compile-time key_RK3 in
    #   ORCA1).  Forward-Euler has no stability region for the advective /
    #   relative-vorticity / pressure-gradient terms, so the violent
    #   cold-start geostrophic adjustment from rest amplifies; RK3's
    #   stability region (|z| up to ~sqrt(3) on the imaginary axis) carries
    #   it.  T,S,eta + surface forcing are frozen across the 3 stages
    #   (operator-split with the Matsuno Coriolis + barotropic + tracer
    #   stages); the barotropic slow forcing is taken from stage 1.  3x the
    #   tendency cost.  Appended at the END of the NamedTuple to preserve
    #   positional construction for legacy callers.
    momentum_time_integrator: str = "euler"

    # --- Surface freezing-point floor (sea-ice thermodynamic surrogate) ---
    # When True, ocean temperature is floored at ``freeze_floor_temp_c`` [degC]
    # at the END of each step.  legoESM has no prognostic sea ice, so an
    # exposed high-latitude cell super-cools several degrees below the freezing
    # point of seawater — physically impossible (ice would form, latent heat
    # holding SST at freezing) and 3-5 C colder than NEMO, whose LIM sea ice
    # caps SST at the freezing point.  This floor is that thermodynamic cap:
    # the same ``jnp.maximum(T, T_freeze)`` clamp the slab oceans already apply
    # (simple_ocean.py).  The implied freeze (latent) heat is NOT carried as an
    # ice tracer, so this is a bounded, justified non-conservation representing
    # ice formation (validated: it removes the ~0.5 C global / ~half the Arctic
    # SST RMSE vs NEMO on the eORCA025 CORE-II run).  Off by default to keep
    # bit-exact regression on legacy configs; enabled for faithful OMIP runs.
    freeze_floor: bool = False
    # Freezing point of seawater in degC (model T is in degC).  Defaults to
    # ``T_freeze_ocean - T_freeze`` = -1.8 C (constants, not a literal).
    freeze_floor_temp_c: float = _T_FREEZE_OCEAN_C
    # Seawater freezing-point (liquidus) scheme for the freeze_floor above.
    # "constant" (default) keeps freeze_floor_temp_c byte-identical; "linear_S"/
    # "unesco" make the surface floor track the LOCAL surface salinity (fresher
    # water freezes warmer, more saline colder).  Consumed by
    # ocean_model_latlon_cgrid._apply_freeze_floor.  MED-1.
    freezing: FreezingPointConfig = FreezingPointConfig()
    # --- Fourier polar filter (#501 grouped into PolarFilterConfig) ---
    polar_filter: PolarFilterConfig = PolarFilterConfig()

    # --- Additive momentum vertical-friction placement (Veros) ---
    # Veros computes the implicit vertical-friction increment du_mix from the
    # PRE-STEP velocity u^n (core/friction.py, backward-Euler on u^n) and adds
    # it ADDITIVELY to the AB2-extrapolated explicit tendency
    # (core/external/solve_stream.py: u^{n+1} = u^n + dt·(AB2(du) + du_mix)).
    # legoESM's default placement is SEQUENTIAL: backward-Euler friction on the
    # AB2-advanced state u*.  Both are implicit/unconditionally stable; at
    # equilibrium (AB2(du) ≈ −du_mix) the O(dt²·A_v) placement delta dominates
    # the realized momentum increment (measured: reconstructing the additive
    # form collapses the realized-increment L2 ratio 4.8→1.6 and lifts corr
    # 0.11→0.44 vs Veros — .physics-validator/momentum_fair/).  TRACERS keep
    # the sequential implicit-diffusion-on-the-AB2-state placement in BOTH
    # modes (that IS Veros's tracer placement, core/thermodynamics.py).
    # Requires ``outer_integrator="ab2"`` and ``implicit_vertical_mixing=True``
    # (rejected otherwise at config validation).  The friction solve has
    # zero-flux top/bottom BCs, so the added increment has (thickness-weighted)
    # zero depth-mean and the barotropic mode from the barotropic solver is
    # untouched.  Default False ⇒ sequential placement ⇒ BIT-IDENTICAL.
    momentum_friction_additive: bool = False

    # --- Coriolis time-stepping placement (Veros vs Matsuno split) ---
    # Selects HOW the planetary Coriolis force f×u enters the momentum update:
    #   "matsuno_split" (DEFAULT, BIT-IDENTICAL) — legoESM's existing scheme:
    #     Coriolis is a SEQUENTIAL forward-backward (Matsuno) rotation SUB-STEP
    #     (``_forward_backward_coriolis_3d``) applied to the forward-Euler-advanced
    #     state u* = u^n + dt_mom·du_dt_pert (du_dt EXCLUDES Coriolis), and the
    #     barotropic solver adds its OWN f×u_bt on the barotropic mode. The outer
    #     AB2 then extrapolates the total explicit INCREMENT (which contains the
    #     rotation). The Matsuno one-step map is exactly neutral on the inertial
    #     mode, but AB2-extrapolating its increment numerically DESTROYS
    #     near-inertial energy (|G| 0.65–0.86/step at the ACC channel f·dt_mom).
    #   "explicit_ab2" (VEROS-FAITHFUL) — Coriolis is an EXPLICIT tendency f×u of
    #     the FULL velocity (Veros core/momentum.py tend_coriolisf: the 0.25 C-grid
    #     4-point average of f·v→u-points, −f·u→v-points; legoESM reuses the shared
    #     ``coriolis_cgrid`` operator, which IS that stencil minus two omitted
    #     metric pieces — the tantr curvature term (measured 0.02–0.04% of
    #     Coriolis on the ACC grid) and the meridional dyt·cost/(dyu·cosu)
    #     averaging ratio (up to ~1.6% at the channel edge); BOTH are omitted
    #     identically by the shared C-grid Coriolis machinery on the
    #     matsuno_split path too, so they do not affect the scheme comparison
    #     (adversarial review 2026-06-10, probe_metric.py). It ENTERS ``du_dt``/``dv_dt`` so its depth-mean reaches
    #     the barotropic slow forcing F_slow (= Veros's solve_stream.py uloc/vloc =
    #     depth-integral of du INCLUDING Coriolis) and its perturbation reaches the
    #     3-D du_dt_pert; the outer AB2 extrapolates it with the 1.5/0.6 weights
    #     (Veros AB2-eps). The Matsuno sub-step is SKIPPED and the barotropic
    #     solver's OWN Coriolis addition is GATED OFF (no double count). Per-step
    #     inertial |G| ≈ 0.99–1.01 (weakly anti-damped, like Veros), preserving the
    #     near-inertial / inertia-gravity energy pathway and the discrete-Ekman
    #     angle (the matsuno_split path rotates the Ekman balance ~13–15°).
    # Requires ``outer_integrator="ab2"`` (forward-Euler Coriolis at weight 1.0 is
    # unconditionally UNSTABLE for pure rotation: sqrt(1+(f·dt)²) > 1 per step) AND
    # ``barotropic_solver="rigid_lid"`` (the only barotropic path whose Coriolis IS
    # the depth-mean of the slow forcing; the substep / implicit-CN free-surface
    # solvers sub-step the barotropic Coriolis on the barotropic gravity-wave clock
    # — different physics, out of scope). Rejected otherwise at config validation.
    # STABILITY: AB2-eps Coriolis is conditionally stable in f·dt_mom — empirical
    # divergence threshold ≈0.55 (review probe). The ACC recipe grid spans
    # |lat|max≈44° ⇒ |f|max≈9.95e-5, f·dt_mom≈0.48 at dt_mom=4800 s — safely
    # inside, bounded at all probed friction levels. Configurations poleward of
    # ~55° at this dt_mom would exceed the threshold; check_coriolis_stability
    # warns at 0.5 and 0.55. Default
    # "matsuno_split" ⇒ BIT-IDENTICAL for every existing config.
    coriolis_scheme: str = "matsuno_split"
    # Energy-conserving (Sadourny vertex-f) C-grid Coriolis.  DEFAULT False keeps
    # the existing face-f stencil (f_u·v→u, f_v·u→v) BYTE-IDENTICAL.  When True,
    # both the barotropic-solver Coriolis and the Matsuno baroclinic sub-step use
    # the single shared VERTEX f so Σu·cor_u+Σv·cor_v == 0 on a β-plane (the
    # face-f form leaks ~1e-6·f·KE because f_u != f_v when f varies with lat —
    # the MITgcm barotropic-gyre oracle residual; see
    # docs/ocean/fidelity/mitgcm_gyre_energy_conservation.md).  On an f-plane the
    # two forms agree.  Applies to matsuno_split + implicit_cn/rigid_lid.
    coriolis_energy_conserving: bool = False
    # Barotropic-mode Coriolis treatment under coriolis_scheme="explicit_ab2"
    # with the explicit_substep solver:
    #   "frozen" (default) — f×U_bar enters the subcycle only through the
    #       frozen F_slow depth-mean (pre-step value, lagged by dt). No
    #       in-substep f×U (avoids the C-grid 4-pt rotational null mode).
    #   "live" — NEMO dynspg_ts structure (:296-300 + :689): the PRE-step 2D
    #       barotropic Coriolis is SUBTRACTED from F_slow (leaving the
    #       baroclinic-only forcing) and a LIVE f×U is integrated every
    #       substep, so the barotropic mode holds geostrophic balance with
    #       the evolving eta INSIDE the window. Same face stencils on both
    #       sides => the cancellation is EXACT on a BETA-PLANE (linear f)
    #       with FLAT full-cell bathymetry (the lateral 4-pt average and the
    #       depth-mean commute only then); spherical f or partial cells leave
    #       an O(dx^2)/topographic residual. CAUTION: re-enables the
    #       in-substep C-grid 4-pt Coriolis rotational null mode — validated
    #       only for the laminar beta-plane gyre, NOT for eddying/turbulent
    #       regimes. Requires coriolis_scheme="explicit_ab2" +
    #       explicit_substep, and is incompatible with
    #       barotropic_slow_forcing_ab2 (the AB2-blended F_slow Coriolis
    #       would leave a transient residual).
    barotropic_coriolis_split: str = "frozen"

    # --- AB2 extrapolation scope (Veros-faithful dissipative placement) ---
    # Selects WHICH explicit tendencies the AB2 outer integrator extrapolates:
    #   "total" (DEFAULT, BIT-IDENTICAL) — legoESM's existing scheme: the AB2
    #     extrapolates the FULL explicit forward-Euler increment, INCLUDING the
    #     dissipative tendencies (momentum lateral friction + bottom drag;
    #     tracer lateral diffusion + GM/Redi isoneutral+skew diffusion).
    #   "advective" (VEROS-FAITHFUL) — only the ADVECTIVE part of the increment
    #     is AB2-extrapolated; the DISSIPATIVE tendencies are applied at WEIGHT
    #     1.0 (forward-Euler), matching Veros::
    #       X^{n+1} = X^n + (1.5+ε)·ΔX_adv^n − (0.5+ε)·ΔX_adv^{n-1} + 1.0·ΔX_diss^n
    #     Veros AB2-extrapolates ONLY {Coriolis, metric, advection, wind,
    #     p_hydro} for momentum (``core/external/solve_stream.py``) and ONLY
    #     advection for tracers (``vs.dtemp`` = ``advect_temperature``,
    #     ``core/thermodynamics.py``); the dissipative terms ride at weight 1.0:
    #     momentum lateral friction + bottom drag (added unextrapolated in
    #     ``solve_stream.py``) and tracer lateral+isoneutral+skew diffusion
    #     (added to ``tr[taup1]`` at weight 1.0 in ``thermodynamics.py`` /
    #     ``isoneutral/diffusion.py`` — all computed from the PRE-STEP tracer
    #     ``tr[tau]``).  In "advective" mode the AB2 carries
    #     ``{T,S,u,v}_incr_prev`` hold ONLY the advective increment (the carry
    #     semantics change is GATED — under "total" the carries are unchanged
    #     bit-identically).
    # WHY THIS MATTERS: the prior "total" scheme incurs a transient-only
    # O((0.5+ε)·Δstep(D)) error per dissipative tendency (it converges to the
    # SAME fixed point as "advective" — both reduce to a forward-Euler steady
    # balance) AND halves the AB2 stability margin on the NEGATIVE REAL AXIS
    # where stiff dissipation lives. STABILITY: at weight 1.0 the dissipative
    # update obeys the forward-EULER stability bound (|1 − λ·dt| ≤ 1, i.e.
    # λ·dt ≤ 2 for the real-negative eigenvalues of a diffusion operator); AB2
    # on the negative real axis is stable only to |λ·dt| ≲ 1 — so "advective"
    # is a STABILITY IMPROVEMENT for stiff dissipation, not a relaxation.
    # Composes cleanly with ``momentum_friction_additive`` (the implicit
    # VERTICAL friction is already weight-1.0 there): both on ⇒ the full Veros
    # dissipative scope (lateral + vertical friction + bottom drag all weight
    # 1.0).  Requires ``outer_integrator="ab2"`` (the scope is meaningless
    # without AB2; rejected otherwise at config validation).  Default "total"
    # ⇒ BIT-IDENTICAL for every existing config.
    ab2_scope: str = "total"
    # --- East-west cyclic overlap (ORCA tripole seam) ----------------------
    # An ORCA mesh stores two columns twice: column 0 is a copy of column nx-2
    # and column nx-1 a copy of column 1, so the true east-west period is nx-2.
    # When True, every step runs on the nx-2 real columns with that period (as
    # NEMO, whose neighbours are right in every operator) and the two copies are
    # filled again afterwards: state, forcing, output and restart files keep nx
    # columns (``dynamics/cyclic_overlap.py``).  The eORCA1 mesh marks the
    # copies LAND, so mask, bathymetry and initial state are filled at
    # construction as well.  A grid without such copies (regular lat-lon, a mesh
    # with the copies stripped) is refused: the option would drop real ocean.
    # Default False -> the grid is stepped as stored.
    ew_cyclic_overlap: bool = False
    # --- Meridional (j) periodicity (NEMO ln_Jperio) ------------------------
    # Every public model entry point traces inside
    # ``halo_latlon.meridional_periodicity(<this value>)``, True or False, so
    # the caller's scope never decides it.  True: every j-neighbour statement
    # takes the periodic copy NEMO's lbc_lnk writes (lbclnk.f90:1868).
    # Default False = the walled N/S boundary.
    meridionally_periodic: bool = False
    # --- River-runoff depth spreading (NEMO rn_dep_max) --------------------
    # When > 0, the RUNOFF component of the freshwater forcing dilutes the
    # top ``runoff_depth_spread_m`` metres of the column (NEMO sbcrnf spreads
    # rivers over the top 150 m) instead of a single surface cell -- large
    # rivers (Amazon) otherwise sit too fresh/too shallow/too local.  The
    # column-integral salt tendency is unchanged (conservation identical);
    # only the vertical distribution moves.  0 = legacy top-cell (bit-exact).
    runoff_depth_spread_m: float = 0.0
    # NEMO ln_rnf_depth_ini per-cell spread-depth MAP [m] (array or None):
    # depth proportional to the local climatological runoff maximum
    # (h = rn_dep_max·rnf_max/rn_rnf_max, floor 1 m) so small Arctic rivers
    # stay near-surface while the Amazon spreads to 150 m — a flat
    # runoff_depth_spread_m leaves shelf river plumes several PSU too
    # salty.  Build with forcing.runoff_depth.nemo_runoff_depth_map;
    # mutually exclusive with a nonzero runoff_depth_spread_m (validated).
    runoff_depth_spread_map: object = None
    # --- Implicit (weight-1.0 pre-vmix) sponge placement (EXT-N2) -----------
    # Apply the SPONGE tracer relaxation (``SpongeForcing`` gamma·(ref − q))
    # at weight 1.0 inside the backward-Euler vertical-mixing solve instead of
    # summing it into the explicit (AB2-extrapolated) ``dT_dt``/``dS_dt`` —
    # matching Veros, which applies ``tempsalt_sources`` forward-Euler at
    # taup1 AFTER the AB2'd advection/diffusion and BEFORE the implicit vmix
    # (``veros/core/thermodynamics.py:419`` → ``veros/core/diffusion.py:
    # 132-141``: ``temp[taup1] += dt_tracer·temp_source·maskT``, NOT AB2'd).
    # The Rung-6 oracle tendency-match showed this placement CLASS
    # (weight-1-in-the-implicit-seam vs AB2'd-explicit) is a leading-order
    # fidelity term — the analogous implicit surface-forcing option dropped
    # the realized-T L2 mismatch 3.85 → 1.69.  The withheld rates ride
    # ``LatLonCGridOceanTendencies.tracer_source`` (NOT
    # ``surface_tracer_forcing``: the TKE surface buoyancy-flux
    # reconstruction must exclude column sources, as Veros keeps
    # tempsalt_sources out of forc_rho_surface).  The MOMENTUM sponge
    # (u_ref/v_ref) stays explicit (Veros has no momentum sponge).  Requires
    # ``implicit_vertical_mixing=True`` (rejected otherwise at config
    # validation).  Default False ⇒ the explicit stage-10c placement ⇒
    # BIT-IDENTICAL.
    sponge_forcing_implicit: bool = False
    # Lateral-friction CLOSURE selector (independent of the A_h/B_h/C_smag/C_leith
    # knobs above). "none" (default) → those knobs apply as usual. "om4p25" → the
    # GFDL OM4p25 Laplacian+biharmonic max(Smag,static) closure (Silvestri "SM2");
    # set the A_h/B_h/C_smag/C_leith knobs to 0 in that recipe so OM4p25 is the
    # sole lateral friction. Coefficients live in ``omp25`` (OMp25Config).
    lateral_friction_scheme: str = "none"
    omp25: object = None   # OMp25Config or None (defaults to OMp25Config() when scheme="om4p25")
    qg_leith_coeff: float = 2.0   # QG-Leith coefficient C (paper QG2 uses C=2); used when
    #   lateral_friction_scheme="qg_leith". HARMONIC ν=(C·Δ/π)³·√(|∇Q|²+|∇δ|²).
    # FULL QG2 (B5b): when True the baroclinic stretching term ∂_z(f/N²∇b) is added to the PV
    # gradient (∇q₁) with the Bachman grid-Burger/grid-Rossby min-bound — the faithful paper QG2.
    # Default False = BAROTROPIC ∇(ζ+f) (label "QG-Leith (barotropic)" in a comparison matrix).
    qg_leith_stretching: bool = False
    qg_leith_deformation_radius_m: float = 6.75e3   # L_d for the grid-Burger bound [m].
    # --- Veros u_centered dzw slot for the implicit vertical-diffusion solves ---
    # Selects the GRADIENT divisor (the center-to-center spacing) used by the
    # backward-Euler tracer (T/S) and momentum-friction vertical-diffusion solves:
    #   False (DEFAULT, BIT-IDENTICAL) — the midpoint reconstruction
    #     ``build_dz_half(dz_cell) = 0.5(dz_k + dz_{k+1})``.
    #   True (VEROS-FAITHFUL) — the coordinate's center-to-center spacing
    #     ``z_coord.dz_half_ref · J`` (Jacobian-scaled like every other
    #     thickness), i.e. Veros's ``dzw`` (thermodynamics.py:267
    #     ``delta = dt·kappaH/dzw``; same divisor for friction).  On a u_centered
    #     z-coordinate (the Veros-faithful ACC recipe) dz_half_ref alternates
    #     around the midpoint value exactly as Veros's dzw does (face ratios up to
    #     2.0 at the top face, ±10% below), so at IDENTICAL diffusivity the
    #     discrete flux differs per level.  This is the missed twin of the B3 slot
    #     fixes (N²/TKE/GM were moved to dz_half_ref·J; the implicit solves were
    #     not).  On a midpoint z-star coordinate dz_half_ref == build_dz_half(dz_ref)
    #     so the flag is a NO-OP there.  The CONTROL volume (dz_cell / dz_u / dz_v)
    #     is unchanged — only the gradient slot moves.  Requires
    #     ``implicit_vertical_mixing=True`` (rejected otherwise at config
    #     validation).  Default False ⇒ BIT-IDENTICAL for every existing config.
    # NEMO's own divisor is NOT a flag: ``e3w(Kmm)`` (trazdf.F90:219-221,
    # dynzdf.F90:200-203) is unbranched inside the NEMO identity
    # ``zdf_implicit_solver_evaluation="nemo_literal"``, so this Veros slot
    # is mutually exclusive with that identity (rejected at construction).
    implicit_vmix_dzw_slot: bool = False
    # --- Meridionally-FLAT (Oceananigans `Flat`-y topology) ---
    # When True, every meridional DIFFERENCE operator returns 0 — the faithful
    # legoESM analog of an Oceananigans `topology=(…, Flat, …)` dimension
    # (`δyᵃᶜᵃ(grid::Flat)=zero`).  v stays prognostic (so the Coriolis f×u→v
    # rotation works) but no ∂/∂y ever exists, so (a) there is NO meridional
    # pressure gradient → no closed-basin geostrophic locking of the barotropic
    # mode, and (b) NO 2Δy mode can form.  This is the faithful 2-D x–z setting the
    # Oceananigans internal_tide oracle uses; required to reproduce it (#576).
    # ``LatLonCGridOceanModel`` pushes this to the process-global
    # ``halo_latlon.set_meridionally_flat`` (the grid-operators backend flag, same
    # pattern as the halo backend) at construction.  Default False ⇒ BIT-IDENTICAL.
    meridionally_flat: bool = False
    # --- Astronomical (equilibrium) tidal forcing (OPT-IN barotropic body force) ---
    # Nested opt-in config (like `physics`/`gm_redi`): default-disabled instance =>
    # BIT-IDENTICAL. Consumed by ocean.physics.tidal_forcing.apply_tidal_forcing in
    # the barotropic momentum step (see that module's wiring note). Appended at the
    # NamedTuple tail so positional construction for legacy callers is preserved.
    tidal_forcing: TidalForcingConfig = TidalForcingConfig()
    # --- Jansen–Held (2014) energy backscatter (OPT-IN negative viscosity) ---
    # Nested opt-in config (like `gm_redi`/`tidal_forcing`): default None ⇒
    # BIT-IDENTICAL (the momentum RHS skips the whole block when None or when
    # `backscatter.enabled` is False). When enabled it adds the diagnostic-E
    # (no-carry), CFL-bounded negative-Laplacian tendency
    # (ocean.physics.lateral_mixing.backscatter.diagnostic_backscatter_cgrid)
    # to du/dt, dv/dt in _bc_horizontal_viscosity's caller, sourced from the
    # resolved biharmonic/Leith dissipation. Appended at the NamedTuple tail so
    # positional construction for legacy callers is preserved.
    backscatter: object = None   # BackscatterConfig or None
    # --- Prescribed-flow science lever (vertical-physics isolation) ---------
    # Pin the CIRCULATION (u, v, eta) each step so T/S evolve WITHOUT
    # circulation feedback — isolating where vertical-structure differences
    # (vs e.g. NEMO) originate.  Values (validated at model construction;
    # unknown -> ValueError):
    #   None      (default) — normal prognostic flow; the lever is a STATIC
    #             Python gate, so the traced graph is byte-identical.
    #   "zero"    — advecting velocities for the tracer step are ZERO (the
    #             tracer mass fluxes and the continuity-diagnosed w vanish; no
    #             advection at all) and the returned u/v/eta are zeros: pure
    #             column physics (vertical mixing, convection, penetrating SW,
    #             surface fluxes, virtual salt, restoring) on the full grid.
    #   "frozen"  — tracers are advected by the step-ENTRY u/v (the held
    #             flow); the returned u/v/eta are the entry values exactly, so
    #             the flow never evolves (no external reference state needed).
    # In both modes the momentum/barotropic solves still RUN (their T/S/TKE
    # couplings — e.g. TKE shear production — see the prescribed flow, which
    # is the intended physics) but their momentum result is DISCARDED by the
    # pin, and the outer-AB2 momentum carries u_incr_prev/v_incr_prev (plus
    # F_slow_{u,v}_prev when barotropic_slow_forcing_ab2) are stored as ZEROS
    # so discarded-momentum history is never re-injected.  Under the inner
    # tracer AB2 (tracer_time_integrator="ab2") the ADVECTIVE flux-div
    # extrapolation is disabled (the current pinned flux-div is used
    # directly and stored as the carry — zeros for "zero"), so a pre-lever
    # T/S_flux_div_prev never leaks stale advection.  Implemented for
    # the forward_euler and ab2 outer integrators; REJECTED at construction
    # with barotropic_solver="implicit_unsplit" (that path advects tracers
    # inside the tendency, not via the shared mass-flux block) and with any
    # parameterized ADVECTIVE tracer transport that bypasses the pinned
    # mass-flux block: GM/Redi — model-level ``gm_redi`` (incl. the
    # prognostic-EKE closure riding on it) or the physics pipeline's
    # ``lateral_mixing.scheme="gm_redi"`` — and Fox-Kemper MLE
    # (``physics.mle``).  Under "frozen" the flow of the copies
    # of ``ew_cyclic_overlap`` is held as given, too.  T/S column budgets are
    # unchanged except through the (zeroed/held) advection.
    prescribed_flow: str | None = None
    # Salinity the virtual-salt closure multiplies the freshwater flux by:
    #   "s_ref" (default, bit-identical): the fixed scalar ``S_ref`` above.
    #   "local": the LOCAL top-cell salinity — NEMO's tra_sbc convention
    #     (sfx = emp * sss).  On fresh shelves (Siberian ~27 PSU) the fixed
    #     35-PSU closure over-salinifies ice growth by ~(35-4)/(27-4) ≈ 1.35x
    #     and over-dilutes rivers; "local" removes that bias (2026-07-18
    #     Arctic halocline-erosion audit).  Column-constant top-cell S is
    #     used for the runoff-depth-spread channel too.
    freshwater_salinity: str = "s_ref"   # "s_ref" | "local"

    # --- NEMO dynzdf composition (#1226): drag-in-matrix + baroclinic-only ---
    # Two SEPARATELY toggleable options transcribing NEMO's ``ln_drgimp``
    # implicit-friction composition (dynzdf.F90), each independently
    # attributable against the measured east-wall 2Δx checkerboard v-mode
    # (legoESM's implicit vertical-friction stage damps it at 1/20-1/300 of
    # NEMO's vtrd_zdf, pattern corr 0.091).
    #
    # zdf_drag_in_matrix (dynzdf.F90:293-305 + 148-171, zdfdrg.F90 rCdU_bot):
    # NEMO's semi-implicit bottom friction adds the drag rate directly INTO
    # the tridiagonal matrix diagonal at each column's deepest wet cell,
    # instead of an explicit RHS kick before the solve:
    #   zwd(iku) = zwd(iku) - zDt_2*(rCdU_bot(i+1,j)+rCdU_bot(i,j))/e3u(iku,Kaa)
    # (rCdU_bot <= 0 in NEMO's convention, so the SUBTRACTION of a negative
    # quantity ADDS positive definiteness to the diagonal -- a damping term;
    # legoESM's r_eff [m/s] is the positive ``-rCdU_bot``, so the diagonal
    # gains ``+ dt_mom * r_eff / e3u`` at the bottom cell only).  With
    # ``ln_dynspg_ts`` (split-explicit barotropic, DINO's default) NEMO ALSO
    # adds a barotropic-drag RHS correction at the bottom cell using the
    # AFTER barotropic velocity uu_b/vv_b (dynzdf.F90:148-171) -- see
    # zdf_baroclinic_only below, which folds that correction into the SAME
    # depth-mean split.  REQUIRES the model's OWN outside bottom-drag
    # application on momentum (``_bc_bottom_drag`` in the explicit tendency)
    # to be SKIPPED when this flag is True -- double-applying drag both
    # outside AND inside the matrix would double-count it (2x the intended
    # damping).  Requires ``bottom_drag_scheme`` in {"nemo_quadratic",
    # "nemo_loglayer"} (validated at model construction) since the diagonal
    # term needs NEMO's rCdU_bot rate, not the legacy linear/MOM6 rate.
    # Default False -> the pre-existing outside-the-matrix explicit drag
    # application is UNCHANGED -> BIT-IDENTICAL.
    # NOTE (tendency-probe fidelity): when enabled, the bottom-drag
    # contribution moves OUT of the explicit tendency (``_bc_bottom_drag``
    # is skipped, so ``diag_botdrag`` is zero) and INTO the implicit vmix
    # increment. ``fidelity/tendency_probe.py``'s du_mix/dv_mix comparison
    # then includes drag on the legoESM side too -- matching NEMO's
    # vtrd_zdf diagnostic, which likewise includes the ``ln_drgimp`` drag
    # contribution when NEMO's implicit-drag option is on.
    zdf_drag_in_matrix: bool = False
    # zdf_baroclinic_only (dynzdf.F90:119-171, stpmlf.F90:392): NEMO solves
    # the implicit vertical-friction tridiagonal system on the BAROCLINIC
    # residual only -- it subtracts the (Kaa) barotropic mean uu_b/vv_b from
    # the RHS BEFORE the solve and (under ln_dynspg_ts) re-injects the
    # barotropic drag correction at the bottom cell directly (the "barotropic
    # component only" comment at dynzdf.F90:144); the barotropic splice back
    # into the 3-D field happens AFTER dyn_zdf, at mlf_baro_corr.  legoESM's
    # barotropic mode is already spliced into u/v BEFORE this stage (stage
    # A->2 of _leapfrog_step / the AB2 state), so the faithful transcription
    # is: take the e3-weighted depth mean of the solve's INPUT velocity (the
    # SAME dz_u/dz_v the solve uses, at the solve's time level), subtract it,
    # solve the tridiagonal on the residual, then add the SAME depth mean
    # back UNCHANGED to the solve's OUTPUT -- exactly conservative when
    # A_v=0 (round-trips to the input).  Combines with zdf_drag_in_matrix's
    # barotropic-drag bottom-cell RHS correction (both flags target the
    # ln_dynspg_ts barotropic-component treatment; zdf_baroclinic_only can
    # be enabled alone, in which case the barotropic mean simply free-wheels
    # through the solve unchanged rather than getting the drag correction).
    # Default False -> the solve acts on the full (baroclinic + barotropic)
    # velocity as before -> BIT-IDENTICAL.
    zdf_baroclinic_only: bool = False
    # barotropic_drag_substep (dynspg_ts.F90:700-706 + dyn_drg_init
    # :1584-1642): NEMO's split-explicit barotropic drag — run whenever
    # ln_dynspg_ts=T, independent of ln_drgimp — in two pieces:
    # (1) per-substep EXPLICIT bottom stress on the evolving barotropic
    #     velocity, ``zu_trd += zCdU_u*un_e*hur_e`` (:703; the DINO-active
    #     ``.NOT.ll_wd`` branch — the implicit division at :764-768 is the
    #     wetting-drying-only variant, ll_wd=F for DINO).  In lego's
    #     positive-r convention (``r_eff = -zCdU_u >= 0``) this is
    #     ``dU/dt += -r_eff*U/H_u`` per substep — a damping term;
    # (2) a once-per-step slow-forcing correction
    #     ``pu_RHSi += r1_hu(Kmm) * pCdU_u * (u_bot - U_bar)`` (:1616+1627+
    #     :1642, bottom-only + forward branches) — the bottom-cell
    #     baroclinic residual's drag projection onto the barotropic RHS
    #     (NEMO zu_frc → lego F_slow_u/F_slow_v).
    # REQUIRES zdf_drag_in_matrix=True AND zdf_baroclinic_only=True (or
    # barotropic.nemo_stage_mean_imposition=True), validated at model
    # construction: (a) with the default explicit 3-D drag kick
    # (_bc_bottom_drag) active, F_slow already carries the depth-mean of
    # drag on the FULL bottom velocity into every substep — adding (1)+(2)
    # on top would double-count; (b) NEMO removes the barotropic mean from
    # the 3-D implicit solve unconditionally under ln_drgimp + ln_dynspg_ts
    # (dynzdf.F90:147-159), so the in-matrix drag acts on the baroclinic
    # residual only — without that removal the matrix diagonal would drag
    # the barotropic mode too and the substep drag would double-count it.
    # NEMO's DINO namelist composition (ln_drgimp=T + ln_dynspg_ts=T
    # simultaneously) therefore maps to zdf_drag_in_matrix=True +
    # zdf_baroclinic_only=True + barotropic_drag_substep=True.
    # explicit_substep solver only (the in-subcycle mechanism has no other
    # consumer; loud error otherwise).  Default False -> BIT-IDENTICAL.
    barotropic_drag_substep: bool = False
    # barotropic_forcing_centred (#1226 item 3; NEMO ln_bt_fw=.FALSE.,
    # dynspg_ts.F90:392-421 + the dyn_drg_init Kbb residual :1623-1636):
    # under NEMO's CENTRED (non-forward) split-explicit integration — the
    # branch DINO's namelist actually runs — the once-per-step barotropic
    # slow forcing zu_frc/ssh_frc uses the TIME-AVERAGE of the before and
    # now surface forcing, not the plain now-value:
    #   wind:  zu_frc += (utau_b+utauU)/(2*rho0*hu(Kmm))       (:400-401)
    #   emp:   ssh_frc = ((emp+emp_b) - (rnf+rnf_b))/(2*rho0)  (:417-421)
    #   drag:  zu_i = puu(ikbu,Kbb) - puu_b(Kbb)  [NOT centred -- pure
    #          BEFORE, ln_bt_fw=F branch]                     (:1634-1636)
    # lego's default (False) freezes F_slow at NOW throughout (documented
    # residual #1 in ``_leapfrog_step``): the wind/freshwater terms use the
    # NOW ``surface_forcing``/``freshwater`` step() args unaveraged, and the
    # ``barotropic_drag_substep`` residual uses NOW ``state.u/v`` (see its
    # own docstring). True flips wind+emp to the ½(before+now) average
    # (using ``state.tau_x_prev``/``tau_y_prev``/``freshwater_eta_prev``)
    # and the drag residual to the pure-BEFORE (``state.u_before``/
    # ``v_before``) level -- matching the SAME dynspg_ts.F90 branch this
    # flag is named for. Requires ``outer_integrator="leapfrog"`` (the
    # ``_before`` carry fields this reads only exist there; validated at
    # construction). Only the eta/barotropic (NEMO ``ssh_frc``) freshwater
    # channel is centred -- the separate virtual-salt-flux tracer deposit
    # (NEMO ``tra_sbc``) is untouched. First step (``*_prev`` is None):
    # seeded to the NOW value (NEMO nit000 sbcmod.F90:568-573, no restart
    # -> "before" set equal to "now"), so the average degenerates to NOW on
    # step 1 exactly like NEMO. Default False -> BIT-IDENTICAL.
    barotropic_forcing_centred: bool = False
    # Store the TRACER-ADVECTING mass fluxes on the returned state (#1442).
    # PURE DIAGNOSTIC: it changes nothing the step computes, it only stops
    # throwing the flux away.  Off by default because it costs THREE extra
    # arrays of state -- the u/v face pair plus the vertical partner
    # ``mass_flux_w`` at layer interfaces (~215 MB at eORCA1 L75 in fp64;
    # ~107 MB in fp32, the default storage precision).  Static Python bool read
    # in a closure, so both branches are NOT traced and enabling it cannot
    # cause a retrace mid-run.
    #
    # APPENDED AT THE END of the NamedTuple, like every field above it, to
    # preserve positional construction for legacy call sites (codex RED 1: the
    # first version inserted it mid-tuple, silently shifting every field from
    # ``zdf_drag_in_matrix`` onward for any caller that passes positionally).
    # ANY new field goes HERE, below this one -- never mid-tuple.
    store_mass_flux: bool = False
    # Store the column-integrated ADVECTIVE SALT flux the tracer update was
    # evaluated with (the salt analogue of ``store_mass_flux``; gateway exact-
    # salt instrument).  PURE DIAGNOSTIC, off by default; costs TWO 2-D face
    # arrays (~1.9 MB at eORCA1 in fp64 -- the vertical sum, NOT the 3-D pair,
    # is stored: section transports only need the column integral and the 3-D
    # pair would cost ~145 MB like the mass triple).  Static Python bool.
    # SUPPORTED SCOPE (constructor-enforced, refuse-not-ignore): tracer
    # schemes whose horizontal face flux is exposed (upwind/tvd/superbee/
    # centered/ppm/dst3/weno5/weno7) under ``tracer_time_integrator="euler"``.
    # FCT/multidim schemes form fluxes inside their own kernels, AB2/RK3 apply
    # multi-level/staged combinations -- a capture there would NOT be "the
    # flux the model applied", so those configs RAISE instead of storing a
    # lie.
    store_salt_flux: bool = False
    # Evaluation order of the final ZDF implicit applications.  The generic
    # historical path normalises each matrix row and calls the shared Thomas
    # solver.  ``nemo_literal`` preserves dynzdf/trazdf's unnormalised written
    # matrices and their three separate ordered recurrences.  Appended to keep
    # every positional constructor byte-compatible.
    zdf_implicit_solver_evaluation: str = "shared_thomas"
    # NEMO vor_een on a T-pivot north fold: the u trend on the pivot T row
    # reads vv, e3v and vmask on the fold-image V row above it
    # (dynvor.f90:767, :779-780), where NEMO holds the lbc_lnk image of the
    # row below. True hands the 3-D vorticity trend that image row; False
    # keeps the legacy compact-grid dry row. Needs an active north fold.
    een_fold_image_v_row: bool = False
    # NEMO's np_HYB stage-1 sea level (stprk3_stg.f90:148): two rounded
    # products and one rounded sum. False keeps the algebraically equal
    # increment-over-three expression.
    rk3_stage1_ssh_nemo_literal: bool = False
    # Flux-form RK3 stage 1 consumes the three-dimensional right-hand side
    # stp_2D left in uu(Krhs) (stp2d.f90:138, :144), whole, as NEMO does
    # (stprk3_stg.f90:373-378).  False keeps that right-hand side with the
    # slow barotropic forcing subtracted, which the stage's barotropic
    # correction makes real-equal and not bit-equal.
    rk3_stage1_rhs_nemo_literal: bool = False
    # The stage velocity update and barotropic correction
    # (stprk3_stg.f90:373-378, :413-418) with every product and sum rounded
    # once, in the written order.  False leaves the expressions to the
    # compiler, which may fuse a product into the following sum.
    rk3_stage_velocity_written_order: bool = False
    # The EEN vorticity trend in the operation order NEMO's vor_een writes
    # (dynvor.f90:720, :727, :767-768, :772-775, :779-783), every product and
    # sum rounded once.  False keeps the operator's own order (divide by the
    # F thickness, 1/12 inside each triad, the four products summed left to
    # right), which is real-equal and differs in the last place.
    een_vorticity_written_order: bool = False
    # The barotropic velocity dyn_zdf removes before its implicit solve
    # (dynzdf.f90:158-162) is NOT added back after it; the WS-RK3 stage
    # correction (stprk3_stg.f90:407-418) restores the depth mean from the
    # residual, as NEMO does.  False re-adds it after the solve, which is
    # real-equal and differs in the last place.
    zdf_barotropic_removal_nemo_literal: bool = False
    # NEMO's dyn_zdf matrix divisors on a multi-level card with partial cells
    # (dynzdf.f90:191-205 for U, :360-374 for V): the diagonal thickness is
    # ``e3u_3d*(1 + r3u(Kaa)*umask)`` -- the mesh's min-rule face thickness,
    # not the mean of the two T cells -- and the interface thickness is
    # ``e3w_1d(jk)*(1 + r3u(Kmm))``.  False keeps the two-cell mean and the
    # face-mapped T-point interface thickness (every card before rung G2).
    zdf_momentum_nemo_face_thickness: bool = False
    # The stored top V row of the 3-D velocity is NEMO's fold image of the
    # row below it, as the exchange that ends each stage leaves it
    # (stprk3_stg.f90:572-573).  False keeps the row at the compact mask's
    # zero.  T-pivot fold grids only.
    rk3_fold_exchange_top_v_row: bool = False
    # The F-point thickness ratio the vorticity term of stages 2 and 3
    # reads is NEMO's interpolation of the entry and after ratios
    # (stprk3_stg.f90:218, :239).  False takes the ratio of the stage's
    # interpolated sea level, which is real-equal and differs in the last
    # place on rare points.
    rk3_stage_r3f_nemo_literal: bool = False
    # The T-point thickness ratio at N+1/2 is NEMO's mean of the entry and
    # after ratios (stprk3_stg.f90:215), read by stage 2's tracer weight and
    # by stage 3's pressure gradient.  False takes the ratio of the mean sea
    # level, real-equal and different in the last place on rare cells.
    rk3_stage_r3t_nemo_literal: bool = False
    # The depth the density reads is the rounded product
    # ``gdept_0 * (1 + r3t)`` before it is scaled (eosbn2.f90:324, :559).
    # False leaves the product bare; compiled, its constant factor is folded
    # into the scale, real-equal and different in the last place.
    nemo_eos_gdept_rounded_product: bool = False
    # The U and V thickness ratios at N+1/3 and N+1/2 are NEMO's
    # interpolation of the entry and after ratios (stprk3_stg.f90:172-173,
    # :216-217), read by the stage velocity weights and the stage's face
    # thickness.  False takes the ratio of the interpolated sea level.
    rk3_stage_r3uv_nemo_literal: bool = False
    # NEMO's tracer ZDF diagonal rounds its live T thickness before
    # subtracting the two off-diagonal coefficients (trazdf.f90:233).
    # False leaves the compiler free to fuse the product and subtraction.
    zdf_tracer_nemo_rounded_thickness: bool = False
    # NEMO's barotropic forcing depth mean is a Fortran SUM over levels in
    # ascending k (stp2d.f90:178-179).  False leaves the reduction tree to
    # the backend.
    barotropic_rhs_ascending_level_sum: bool = False
    # dyn_zdf's interface thickness at stage 3 reads r3u/r3v(Kmm), which
    # stprk3_stg.f90:216-217 stored as r1_2*(r3u(Kbb) + r3ua): the mean of
    # the two ratios, not the ratio of the mean sea level.  False takes the
    # ratio of the interpolated sea level (last-place different on some faces).
    zdf_momentum_stage_r3u_nemo_literal: bool = False
    # een_total's relative vorticity in vor_een's np_CRV statement
    # (dynvor.f90:762-766): the circulation bracket of e2v*v and e1u*u times
    # r1_e1e2f, added to ff_f before the F thickness.  False takes the
    # generic vertex curl, which differs on a curvilinear mesh.
    een_nemo_relative_vorticity: bool = False
    # At the top F row, NEMO's np_CRV circulation reads e1u*u from the U-fold
    # halo north of the pivot row (vor_een, dynvor.f90:764-766), not a zero
    # wall.  Kept separate from the F-area selector so each cited statement
    # has a one-variable landing gate.
    een_nemo_top_f_u_halo: bool = False
    # The barotropic wind term (stp2d.f90:225-230) divides by NEMO's stored
    # r1_hu_0/(1+r3u(Kbb)), not the card's live column depth.
    barotropic_wind_nemo_stored_depth: bool = False
    # The native surface stress's pivot-row V face reads NEMO's vector halo,
    # -vtau(pivot-1) mirrored (sbcmod.f90:553-569).
    surface_stress_nemo_fold_vector_sign: bool = False
    # dyn_zdf's surface-stress deposit divides by NEMO's live face thickness
    # e3u_3d(1)*(1+r3u(Kaa)*umask) (dynzdf.f90:334-340).
    zdf_surface_stress_nemo_face_thickness: bool = False
    # NEMO's stage-1/2 tracer update (stprk3_stg.f90:672-680) rounds each
    # written product and sum before the final quotient.
    rk3_stage_tracer_written_order: bool = False
    # NEMO's stage-3 temperature RHS writes the non-solar surface source,
    # then runoff content, then the penetrative shortwave term on Kmm
    # (trasbc.f90, sbcrnf.f90, traqsr.f90). False retains the prior derived
    # Kbb-source path.
    rk3_stage3_heat_nemo_written: bool = False
    # Stage 3's Kmm thickness as NEMO stores it, e3t_0*(1+r3t(Kmm)) with
    # r3t(Kmm) stage 2's r1_2*(r3t(Kbb)+r3ta) (stprk3_stg.f90:215), in every
    # stage-3 tracer read: heat/runoff/solar divisors, solve RHS, e3w(Kmm).
    # False keeps the thickness mean 0.5*(h(Kbb)+h(Kaa)).  Needs
    # rk3_stage3_heat_nemo_written.
    rk3_stage3_tracer_nemo_stored_thickness: bool = False

    # The diffusive BBL trend is added to stage 3's concentration Krhs, after
    # the surface terms and before tra_zdf (stprk3_stg.f90:739,
    # trabbl.f90:249-256), with e3t(Kmm) as its divisor.  False folds it into
    # the stage flux divergence as content.  Needs the stage-3 written order.
    bbl_nemo_stage3_krhs: bool = False
    # The diffusive BBL's north neighbour of a stored T-pivot row is NEMO's
    # fold ghost, the mirror of the row below (lbcnfd.f90:588-590).  False
    # mirrors the pivot row itself.
    bbl_nemo_pivot_ghost: bool = False
    # Stage 2's Kmm thickness as NEMO stores it, e3t_0*(1+r3t(Kmm)) with
    # r3t(Kmm) stage 1's (2/3)r3t(Kbb)+(1/3)r3ta, in the stage-2 EMP dilution
    # and runoff divisors (trasbc.f90:284-286, sbcrnf.f90:281).  False keeps
    # the thickness interpolant h(Kbb)+(h(Kaa)-h(Kbb))/3.
    rk3_stage2_tracer_nemo_stored_thickness: bool = False
    # NEMO's stage-3 salinity Krhs (trasbc.f90:308, non-linear ssh, then
    # runoff): ``sfx*z1_rho0_e3t`` on the stored Kmm thickness, from
    # ``OceanSurfaceForcing.salt_flux_sfx``.  False rescales the Kbb salt-flux
    # tendency to Kmm.  Needs rk3_stage3_tracer_nemo_stored_thickness.
    rk3_stage3_salt_nemo_written: bool = False
    # NEMO's implicit ice-ocean TOP drag for the ORCA2 G5 identity.  The input
    # is ``OceanSurfaceForcing.ice_ocean_top_drag_rCdu`` (SI3's negative
    # ``rCdU_ice``).  The selected path applies all four consumers in source
    # order: dyn_drg_init's U/V coefficient, its top baroclinic residual,
    # dynspg_ts's frozen per-substep stress, and dyn_zdf's top RHS + implicit
    # diagonal.  This deck has no cavity and no bottom drag, so unsupported
    # top+bottom/cavity compositions are rejected at construction rather than
    # silently reassociated.  Appended at the end to preserve every positional
    # constructor.  Default False leaves all earlier cards bit-identical.
    implicit_ice_ocean_top_drag: bool = False
    # G7's two bottom-drag statements without the ice top drag, as NEMO runs
    # them when nn_ice=0 forces ln_drgice_imp=F (zdfdrg.f90:380): the
    # dyn_drg_init bottom residual (dynspg_ts.f90:1447-1448, :1462-1463) and
    # the dyn_zdf bottom RHS (dynzdf.f90:166-169).  implicit_ice_ocean_top_drag
    # already selects both.  Needs the linear bundle.  Default False.
    nemo_bottom_drag_written_statements: bool = False
    # NEMO hpg_sco's northern V-pivot statement reads the north-row operands
    # rhd, r3t and ssh from the T-point fold ghost; e3w_1d and gdept_1d are
    # one-dimensional in this compiled build
    # (dynhpg.f90:391-398, :417-424).  The shared literal kernel already
    # folds density; this card-selected extension supplies the r3t/ssh fold
    # geometry through the assembled live e3w/gdept fields.  False preserves
    # previously measured cards.
    nemo_hpg_sco_fold_geometry: bool = False
    # NEMO's vector RK3 program applies the raw 3-D ``vmask`` on its
    # northern V-pivot row to the completed Krhs and the velocity update
    # (stprk3_stg.f90:366-370).  The compact T-derived face mask calls that
    # row dry.  G6 selects the raw mask for the vector RHS and stage update;
    # False preserves the certified flux/linear cards.
    rk3_vector_raw_vmask: bool = False
    # NEMO stores r3t(Kaa) (stp2d.f90:152) and r3t(Kbb) (domqco.f90:257) as
    # arrays and wzv differences the stored values (sshwzv.f90:297-298).
    # XLA strips optimization_barrier and can factor the two ssh*r1_ht_0
    # products into one, which moves the last bit of ww.  True materialises
    # both ratios; False preserves previously measured cards.
    nemo_wzv_stored_r3_ratios: bool = False
    # NEMO dyn_zad's written association (dynzad.f90:112-126, :134-136):
    # e1e2t*ww materialised, the two interface terms summed, then
    # (0.25*r1_e1e2u)/e3u times that sum subtracted from Krhs.  XLA strips
    # optimization_barrier and contracts these products into the adds.
    # False preserves previously measured cards.
    nemo_zad_written_association: bool = False
    # NEMO's stage-2 momentum wzv (stprk3_stg.f90:327) runs on the stage
    # clock rDt = rn_Dt/2 (:188-189) with the stored half-sum
    # r3t(Kaa) = r1_2*(r3t(Kbb) + r3ta) (np_HYB, :221).  The full-step pair
    # (rn_Dt, r3ta) is equal only algebraically.  False preserves previously
    # measured cards.
    nemo_stage2_momentum_wzv_half_step: bool = False
    # NEMO's stage-2/3 momentum wzv reads the Kmm ratios r3t/r3u/r3v STORED
    # by the previous stage (stprk3_stg.f90:171-173, :215-217), not ratios of
    # the stage sea level.  Equal only algebraically.  False preserves
    # previously measured cards.
    nemo_stage_momentum_wzv_stored_kmm_ratios: bool = False
    # Vector form: Krhs accumulates dyn_hpg, dyn_vor, then dyn_keg in that
    # order (stp2d.f90:138/:144/:161; stprk3_stg.f90 stages 2-3).  False sums
    # the fused KE-plus-pressure term with the vorticity term.
    rk3_vector_rhs_nemo_order: bool = False
    # NEMO's dyn_ldf_lev curl term multiplies by the stored F reciprocal
    # r1_e1e2f = 1/(e1f*e2f) (domhgr.f90:156, read at dynldf_lev.f90:123).
    # The tripole grid's area_q is padded at its far end, so on the vertex
    # layout it holds the next F point's area.  True supplies NEMO's array
    # on the vertex layout; False preserves previously measured cards.
    nemo_ldf_stored_f_area: bool = False
    # NEMO's dyn_ldf_lev reads lbc-complete operands on a T-pivot fold: the
    # V fold row's flux (the image of the row below, dynldf_lev.f90:127-129)
    # and the F fold row's curl term (dynldf_lev.f90:123).  The compact V
    # mask zeroes the first, and the zero north pad the second.  False
    # preserves previously measured cards.
    nemo_ldf_fold_rows: bool = False
    # stp_2D accumulates the stage-1 Krhs as dyn_hpg -> dyn_ldf -> dyn_vor
    # -> dyn_keg/dyn_zad (stp2d.f90:141-147); the card's default sum adds
    # the vorticity term before the lateral diffusion.  True selects NEMO's
    # order for the step-entry RHS; False preserves previously measured cards.
    # With vector-form advection it needs rk3_vector_rhs_nemo_order, whose
    # dyn_keg subtraction (dynkeg.f90:129-130) the stage-1 block then keeps.
    rk3_stage1_ldf_source_order: bool = False
    # Stage 3's dyn_ldf_lev reads r3f = r1_2*(r3fb + r3fa), the mean of the
    # two stored F ratios (stprk3_stg.f90:245, read at dynldf_lev.f90:123),
    # not the ratio of the stage sea level.  Equal only algebraically.
    # True hands rk3_stage_r3f_nemo_literal's ratio to the stage-3 lateral
    # diffusion; False preserves previously measured cards.
    nemo_ldf_stage_r3f: bool = False
    # NEMO's stage transport zFv multiplies by vmask (stprk3_stg.f90:283),
    # the mask AFTER its V-point fold exchange (dommsk.f90:211, :232): the
    # T-pivot row's V faces are wet, where the compact T-derived face mask
    # calls them dry.  True hands every stage transport the resolved raw-mesh
    # V mask; False preserves previously measured cards.
    rk3_stage_transport_raw_vmask: bool = False
    # Two fold exchanges the stage transport zFv reads on the T-pivot row,
    # where the card's compact values differ: vn_adv after dyn_spg_ts's
    # lbc_lnk (dynspg_ts.f90:844) and r3v after stp_RK3_stg's (stprk3_stg.f90:169).
    # True hands every stage transport both images; False preserves previously measured cards.
    rk3_stage_transport_fold_exchanges: bool = False
    # NEMO's FCT reads the T-pivot fold on the faces north of the pivot row:
    # upstream fluxes on the halo, the antidiffusive flux after lbc_lnk
    # (traadv_fct.f90:311) and the limiter's halo bound and coefficient.
    # True selects them; False preserves previously measured cards.
    fct_fold_exchange: bool = False
    # NEMO's end-of-stage exchange (stprk3_stg.f90:795-796) also re-mirrors
    # the stored T-pivot row of uu, T and S (lbcnfd.f90:624-628, :669-673).
    # True applies that pivot half-row after every stage; False preserves
    # previously measured cards.  T-pivot fold grids only.
    rk3_end_of_stage_pivot_fold: bool = False
    # The stage-1/2 transport wzv reads NEMO's stage pair: rDt = rn_Dt/3
    # (rn_Dt/2) and r3t(Kaa) = the stored blend of r3t(Kbb) and r3ta
    # (stprk3_stg.f90:134-135, :177; :188-189, :221).  False keeps the
    # real-equal N+1 ratio over rn_Dt.
    rk3_stage_wzv_nemo_clock_pair: bool = False
    # Stage 3 builds NEMO's tracer Krhs -- the FCT's two divided writes, then
    # the surface, runoff and qsr terms in call order (stprk3_stg.f90:604,
    # :637, :645, :717) -- and trazdf's content e3t(Kbb)*T(Kbb) +
    # (p2dt*e3t(Kmm))*Krhs (trazdf.f90:284-289).  False keeps the content
    # e3t(Kbb)*T - dt*(flux divergence) + (dt*e3t(Kmm))*sources.
    rk3_stage3_tracer_krhs_nemo_order: bool = False
    # The tracer-owned stage-2/3 WZV reads r3t(Kmm) from the ratio slot the
    # preceding RK stage stored (stprk3_stg.f90:177-179, :221-223), not from
    # the real-equal interpolated sea level.  False preserves prior cards.
    rk3_stage_tracer_wzv_stored_kmm_ratios: bool = False
    # The stage-2/3 transport (zFu/zFv and its zub divisor) reads the stored
    # r3u/r3v(Kmm) blend (stprk3_stg.f90:177-179, :221-223 -> :270-283), not
    # the ratio of the interpolated sea level.  False preserves prior cards.
    rk3_stage_transport_stored_r3uv: bool = False
    # ORCA2 L4's bottom-temperature boundary condition.  At RK3 stage 3,
    # after the ordinary tracer sources, add trabbc.f90's variable geothermal
    # flux to the deepest wet T cell using the stored Kmm thickness.  The
    # selected path requires OceanSurfaceForcing.geothermal_heat_flux_mwm2;
    # False leaves every pre-L4 card's pytree and JAX program unchanged.
    rk3_stage3_geothermal_nemo_written: bool = False
    # ORCA2 L4b composes the geothermal statement with standard isoneutral
    # diffusion.  NEMO adds tra_ldf to stage-3 Krhs first, then tra_bbc
    # (stprk3_stg.f90:734-740).  This selector defers the geothermal add to
    # that boundary; validation permits it only with the certified L2 form.
    rk3_stage3_geothermal_after_ldf_nemo_order: bool = False
    # ORCA2 L6's full-column T/S damping.  NEMO adds ``tra_dmp`` after
    # ``tra_ldf``, ``tra_bbc`` and the off-on-this-rung ``tra_bbl`` call.
    # When selected, the ordinary stage-10c sponge path is withheld and the
    # same shared relaxation kernel writes the stage-3 Krhs at this boundary.
    rk3_stage3_damping_after_geothermal_nemo_order: bool = False
    # ORCA2 L8's complete stage-3 tracer Krhs walk.  This is deliberately a
    # separate, default-false composition selector: only the certified G9 +
    # L1 + L2 + L4b + L6 card may combine FCT with the diffusive BBL and the
    # ordered LDF/BBC/DMP writes.  Appended to preserve positional callers.
    rk3_stage3_l8_nemo_order: bool = False
    # ORCA2 L9 is the certified L8 composition plus L3's staged Treguier
    # eddy-induced velocity.  The extra selector keeps L8's exact-composition
    # refusal binding for every other EIV variant and leaves all prior cards
    # on their existing path.  Appended to preserve positional callers.
    rk3_stage3_l9_eiv_nemo_order: bool = False
    # Stage-3 two-band solar Kmm stretch association.  False preserves the
    # lane-certified live/reference top-thickness quotient; True selects the
    # source-associated mean of NEMO's two stored endpoint ratios.  None is a
    # fail-closed construction default: every rk3_ws+nemo_qsr_2bd card must
    # state its arm explicitly.  Appended to preserve positional callers.
    nemo_qsr_stage3_kmm_source_association: bool | None = None
    # Reference density passed into vertical-mixing EOS builders on the
    # geometric-depth path.  True is main's configured-rho0 route; False is
    # the lane-certified pre-catch-up EOS-default route.  NEMO testcase cards
    # state this explicitly.  Appended to preserve positional callers.
    vmix_eos_use_config_rho0: bool = True
    # NEMO ln_rnf_depth_ini WHOLE-LEVEL runoff spread (int map nk_rnf or
    # None): runoff enters the top nk wet levels (sbcrnf.F90:426-441) instead
    # of the fractional runoff_depth_spread_map depth.  Build with
    # forcing.runoff_depth.nemo_runoff_level_count; mutually exclusive with
    # runoff_depth_spread_map / runoff_depth_spread_m (validated).  Appended
    # to preserve positional callers.
    runoff_depth_spread_levels: object = None
    # Land masks of the "vector_laplacian" lateral viscosity/biharmonic at
    # each level.  "per_level" (default) builds each level's masks from the
    # partial-cell is_active, as NEMO's dynldf_lev reads its 3-D
    # umask/vmask/fmask (dommsk.F90:148-153).  "surface" applies the 2-D
    # surface u/v/vertex masks at every level, so a face or vertex closed at
    # depth by a topographic step stays open; every other viscosity operator
    # must select it, and certified cards pin it.  Appended to preserve
    # positional callers.
    lateral_viscosity_mask_levels: str = "per_level"
    # NEMO rn_shlat: the f-mask value at coastal vorticity points under
    # lateral_side_bc="nemo_shlat" (0 free slip, 0-2 partial, 2 no slip,
    # >2 strong slip; dommsk.F90:209-215).  2.0 = ORCA1's namelist_cfg.  Read
    # only by "nemo_shlat".  Appended to preserve positional callers.
    lateral_shlat: float = 2.0
    # Width of the smooth runoff-water temperature floor max(SST, 0 degC)
    # (NEMO sbcrnf.F90:148, ln_rnf_tem=.false.) in the real-freshwater
    # closure: LogSumExp sharpness [1/K], 100 = 0.01 K (user rule
    # 2026-10-27, RULE 5); math.inf = NEMO's hard MAX.  Appended to preserve
    # positional callers.
    runoff_temperature_floor_sharpness: float = 100.0
    # Coastal closure of the "nemo_ahm_3d_file" coefficient.  "four_cell"
    # (default, bit-identical): the caller's face masks and the min-rule e3f,
    # which is 0 at every coastal F point.  "nemo_fmask": the read ahmf
    # already carries NEMO's rn_shlat fmask (dommsk.F90:207-210), so the
    # operator takes per-level face masks from is_active and NEMO's static
    # e3f_0 (z_coord.nemo_e3f_0) at coastal F points, A_h may be 0 (rn_Uv is
    # inert in the -30 arm) and lateral_side_bc only sets rn_shlat in the
    # coefficient (no scalar side drag: it needs A_h > 0).  Raises on others.
    # Appended to preserve positional callers.
    lateral_viscosity_file_coastal: str = "four_cell"
    # Exact online temperature budget (static Python bool, default off).  The
    # step stores in ``state.tbudget`` the quantities from which every change
    # of the layer heat content h*T in one step is booked exactly once: the
    # entry and final T, the layer thickness before (h0) and after (h1) the
    # barotropic step, the explicit tendency by stage (h0 weighted), the
    # zonal, meridional and vertical advective flux divergences (from the
    # face fluxes the update used), and T just before and after the implicit
    # vertical solve (h1 weighted).  Supported for the forward Euler outer
    # integrator with the euler tracer integrator and an exposed-flux tracer
    # scheme (as store_salt_flux); prognostic state is unchanged.  The record
    # turns ``state.tbudget`` from None into a dict, so with the flag on the
    # step runs in a Python loop only (a lax.scan / jitted multi-step carry
    # fails loudly on the changed treedef; no zero seed as for store_salt_flux).
    # Appended to preserve positional callers.
    store_tracer_budget: bool = False

    # Face mask of the prognostic velocity on partial cells.
    # "2d" (default, bit-identical): the step masks u, v with the 2-D face
    #   masks.  A face whose neighbour column ends above level k has zero
    #   thickness there (min rule) and is closed for the tracers
    #   (compute_face_masks_3d), but it keeps a velocity: it receives every
    #   depth-uniform increment of the step (slow-forcing removal, barotropic
    #   correction, Coriolis) and nothing damps it.  No transport or kinetic
    #   energy sees it, yet the horizontal momentum stencils (viscosity, KE
    #   gradient, vorticity flux, Coriolis averages) read it as water.
    # "3d": u, v are zeroed at those faces on entry to and on exit from the
    #   step, as NEMO's per-level umask/vmask (tmask(i)*tmask(i+1) at level k)
    #   and MITgcm's maskW/maskS (hFacW = 0) do.  Acts only on a partial-cell
    #   coordinate (pure z* has no such faces).  Tested with the forward
    #   Euler outer integrator.
    momentum_face_mask: str = "2d"
    # Time scheme of the baroclinic Coriolis rotation of the matsuno_split
    # path (_forward_backward_coriolis_3d).
    # "forward_backward" (default until 2026-12-25): u' with the old v', then
    #   v' with the new u', in that order every step.  For collocated
    #   velocities one step changes the kinetic energy by (1/2)(f dt)^2
    #   (u'^2 - v'^2) to leading order, so zonal flow gains energy every step
    #   (Sielecki 1968); with the pressure gradient applied before the
    #   rotation a zonal geostrophic jet keeps growing (1.2 percent of the
    #   energy of a zonal flow per step at 20N to 32N with dt = 1800 s,
    #   tests/ocean/unit/test_coriolis_time_scheme.py).  The rotation starts
    #   from the velocity after the explicit tendency T, so under a steady
    #   north-south T it settles at v' = -dt T: a flow of f dt times the
    #   geostrophic current towards high pressure (none for an east-west T).
    # "trapezoidal": Crank-Nicolson rotation, x1 = x0 + dt L((x0 + x1)/2),
    #   with the same spatial operator L, solved by fixed-point iteration.
    #   Exactly energy neutral for any dt when L is (as here, to the
    #   residual of the metric terms) skew in the kinetic energy norm.
    # "trapezoidal_step" (default): the same rotation centred on the whole step,
    #   u1 = u0 + dt T + dt L((u0 + u1)/2), u0 the velocity before the explicit
    #   tendency T.  With an energy neutral L and a converged solve the energy
    #   change is exactly dt times the work of T on the centred velocity
    #   ("four_point" below leaves its small spatial residual), so a forward
    #   pressure gradient balanced by Coriolis adds no (1/2) dt^2 |T|^2 (about
    #   (f dt)^2 of the energy of geostrophic flow per step with "trapezoidal";
    #   docs/88 5.5 of the ENSO project).
    #   Steady balance L u = -T is exact in both directions.
    coriolis_time_scheme: str = "trapezoidal_step"
    # Spatial operator of that rotation.
    # "four_point" (the default until 2026-12-27): f at the face times the
    #   4-point average of the other component.  Not energy neutral on the
    #   sphere or at partial cells (f_u differs from f_v, face areas and
    #   thicknesses differ): the residual rate does not vanish as dt -> 0, and
    #   a density front across the equator runs away (2 m/s after 3 days, NaN
    #   after 12, having released 1 % of the kinetic energy it gained).
    # "energy_conserving" (default): the cell-centre pair form of CROCO's
    #   rhs3d.F (coriolis_pair_coefficients), equal and opposite coefficients for every
    #   u face / v face pair, energy neutral to round-off for any flow; with
    #   coriolis_time_scheme="trapezoidal" the whole rotation is.
    coriolis_baroclinic_operator: str = "energy_conserving"
    # RULE 5 smoothing width (dimensionless) of the open-boundary radiation
    # switches (inflow/outflow, upstream pick, cy clip, rx cap; see
    # open_boundary_latlon._orlanski).  0 = CROCO/MOM6's hard switches.
    # Read only when SpongeForcing.open_boundary is given.
    open_boundary_smooth_width: float = 0.01

    # Kinetic energy removed by friction warms the water column it left (energy
    # conservation).  None: on with the model's own time steppers (forward-Euler
    # outer step, "euler" or "rk3" momentum), off with the steppers that
    # reproduce another model, which does not heat (NEMO rk3_ws / leapfrog / MLF,
    # Veros AB2, SWE RK3; see frictional_heat.resolve_frictional_heating).  True
    # raises there, except with the outer AB2 (explicit_substep surface solver, total
    # scope): True returns what friction and that solver take, not what AB2 itself
    # gains or loses by extrapolating the other forces.  The work of the pressure
    # force that no water gave and the energy the polar filter takes go the same way
    # (not with AB2), so False leaves them out too.
    # NOT returned: the dissipation inside WENO / flux-form horizontal momentum
    # transport.
    frictional_heating: bool | None = None

    @classmethod
    def from_flat(cls, **flat) -> "LatLonCGridOceanConfig":
        """Construct from FLAT keyword args (the legacy / YAML field names),
        distributing #501-grouped fields into their nested sub-configs.

        The canonical nested constructor is the NamedTuple itself
        (``LatLonCGridOceanConfig.from_flat(bottom_drag=DynBottomDragConfig(...), ...)``);
        this is the back-compatible flat entry point that existing call sites and
        the YAML loader use, so a caller can keep passing the flat
        ``bottom_drag_r=...`` and it is routed into ``bottom_drag``.  An unknown
        field raises (NamedTuple validates the residual kwargs) — typos stay
        loud.  Passing a sub-config object directly (``bottom_drag=...``) is
        also accepted (it falls through unchanged).

        The physical constants are routed the same way: the flat
        ``g=``/``rho_0=``/``omega=``/``c_sw=``/``R_earth=`` kwargs land in the
        single ``constants: ConstantsConfig`` storage, and the resolved set is
        propagated into ``physics`` (see :func:`physics_with_constants`).
        Passing BOTH a flat scalar and a ``constants=`` that disagrees with it
        raises -- that combination is the silent-divergence bug this routing
        removes, so it is never resolved by a precedence rule.
        """
        nested = {}
        _cc_explicit = flat.pop("constants", None)
        _cc = {CONSTANTS_FLAT_ALIASES[k]: flat.pop(k)
               for k in list(CONSTANTS_FLAT_ALIASES) if k in flat}
        if _cc_explicit is not None and _cc:
            _reject_constant_conflicts(_cc_explicit, _cc, "from_flat")
        _cc_final = (_cc_explicit if _cc_explicit is not None
                     else ConstantsConfig())
        _cc_given = _cc_explicit is not None or bool(_cc)
        # ``_replace`` only when it actually changes something: with an
        # explicit ``constants=`` the flat kwargs are usually already known to
        # AGREE (the conflict check above raised otherwise), so rebuilding
        # would return an equal-but-not-identical object and break the recipes'
        # ``cfg.constants is VEROS_CONSTANTS_CONFIG`` self-pin assertions.
        # ``is not True`` (not ``!=``) so an UNDECIDABLE comparison -- a traced
        # flat value under jit -- rebuilds rather than silently dropping it.
        if _cc and any(constants_equal(getattr(_cc_final, n), v) is not True
                       for n, v in _cc.items()):
            _cc_final = _cc_final._replace(**_cc)
        # Neither a model-level ``constants=`` nor any flat spelling was given,
        # but the physics pipeline carries an explicit pin: ADOPT it as the
        # model-level set.  The caller DID pass the constants once (on physics),
        # so raising "pass them once" against a ``ConstantsConfig()`` default
        # nobody asked for was wrong -- and leaving the model on the default
        # would recreate the very two-surface divergence this routing removes.
        # ``is not True``: a traced pin is UNDECIDABLE, and NOT adopting it here
        # would leave the model-level constants on the default while the physics
        # block keeps the pin -- the exact two-surface divergence, recreated
        # under jit only.
        if not _cc_given:
            _pc = getattr(flat.get("physics"), "constants", None)
            if _pc is not None and constants_equal(_pc, ConstantsConfig()) is not True:
                _cc_final, _cc_given = _pc, True
        if _cc_given:
            nested["constants"] = _cc_final
        if "physics" in flat:
            flat["physics"] = physics_with_constants(flat["physics"], _cc_final)
        _bd = {k: flat.pop(k) for k in DynBottomDragConfig._fields if k in flat}
        if _bd:
            nested["bottom_drag"] = DynBottomDragConfig(**_bd)
        _bt = {k: flat.pop(k) for k in BarotropicConfig._fields if k in flat}
        if _bt:
            nested["barotropic"] = BarotropicConfig(**_bt)
        _rc = {k: flat.pop(k) for k in RuntimeChecksConfig._fields if k in flat}
        if _rc:
            nested["runtime_checks"] = RuntimeChecksConfig(**_rc)
        _lv = {k: flat.pop(k) for k in LateralViscosityConfig._fields if k in flat}
        if _lv:
            nested["lateral_viscosity"] = LateralViscosityConfig(**_lv)
        _pf = {k: flat.pop(k) for k in PolarFilterConfig._fields if k in flat}
        if _pf:
            nested["polar_filter"] = PolarFilterConfig(**_pf)
        return cls(**nested, **flat)

    @classmethod
    def flat_fields(cls) -> frozenset:
        """The accepted FLAT field names (#501): the top-level fields with each
        grouped sub-config replaced by its member field names.  Drives both
        :meth:`from_flat` distribution and the flat ``ocean.*`` YAML typo-check,
        so the flat construction / YAML interface stays 1:1 with the pre-grouping
        field set even though the storage is nested.  Extend per nested group.
        """
        names = set(cls._fields) - {"bottom_drag", "barotropic", "runtime_checks",
                                    "lateral_viscosity", "polar_filter"}
        names |= set(DynBottomDragConfig._fields)
        names |= set(BarotropicConfig._fields)
        names |= set(RuntimeChecksConfig._fields)
        names |= set(LateralViscosityConfig._fields)
        names |= set(PolarFilterConfig._fields)
        # ``constants`` stays accepted as a whole sub-config AND by its flat
        # member spellings (g / rho_0 / omega / c_sw / R_earth).
        names |= set(CONSTANTS_FLAT_ALIASES)
        return frozenset(names)

    def flat_get(self, name: str):
        """Read a field by its FLAT name (#501) — the read-side inverse of
        :meth:`from_flat` / :meth:`flat_fields`.  Resolves the grouped members
        through their nested sub-config, so reflective code that iterates flat
        field names (recipe-card audits, parity loops) keeps working:
        ``cfg.flat_get("barotropic_solver")`` == ``cfg.barotropic.barotropic_solver``.
        """
        if name in DynBottomDragConfig._fields:
            return getattr(self.bottom_drag, name)
        if name in BarotropicConfig._fields:
            return getattr(self.barotropic, name)
        if name in RuntimeChecksConfig._fields:
            return getattr(self.runtime_checks, name)
        if name in LateralViscosityConfig._fields:
            return getattr(self.lateral_viscosity, name)
        if name in PolarFilterConfig._fields:
            return getattr(self.polar_filter, name)
        if name in CONSTANTS_FLAT_ALIASES:
            return getattr(self.constants, CONSTANTS_FLAT_ALIASES[name])
        return getattr(self, name)

    def replace_flat(self, **overrides) -> "LatLonCGridOceanConfig":
        """``_replace`` by FLAT field names (#501) — the ``_replace`` analog of
        :meth:`from_flat`.  Distributes grouped overrides into their nested
        sub-configs, so dict-splat override sites (recipe scheme presets, CLI
        overrides) that pass flat names keep working:
        ``cfg.replace_flat(A_h=0.0, barotropic_solver="rigid_lid")``.
        """
        nested = {}
        for sub_name, sub_cls in (("bottom_drag", DynBottomDragConfig),
                                  ("barotropic", BarotropicConfig),
                                  ("runtime_checks", RuntimeChecksConfig),
                                  ("lateral_viscosity", LateralViscosityConfig),
                                  ("polar_filter", PolarFilterConfig)):
            members = {k: overrides.pop(k) for k in list(overrides)
                       if k in sub_cls._fields}
            if members:
                nested[sub_name] = getattr(self, sub_name)._replace(**members)
        # Physical constants: same single-storage routing as from_flat, so
        # ``cfg.replace_flat(g=...)`` can never leave the physics pipeline (or
        # any ``config.constants.g`` consumer) on the old value.
        _cc = {CONSTANTS_FLAT_ALIASES[k]: overrides.pop(k)
               for k in list(CONSTANTS_FLAT_ALIASES) if k in overrides}
        # ``in`` + ``pop``, never ``get``: an explicit ``constants=None`` is a
        # caller error, and reading it with ``get`` left the key in BOTH
        # ``nested`` and ``overrides`` -> "_replace() got multiple values".
        _cc_explicit = overrides.pop("constants") if "constants" in overrides else None
        _cc_given = _cc_explicit is not None or bool(_cc)
        if _cc:
            if _cc_explicit is None:
                _cc_explicit = self.constants
            else:
                # EXACTLY the from_flat contract (they used to differ: this
                # branch rejected the mere PRESENCE of both spellings): two
                # ways of saying it, one of which would silently win, is the
                # bug -- but two that AGREE are merely redundant.
                _reject_constant_conflicts(_cc_explicit, _cc, "replace_flat")
            if any(constants_equal(getattr(_cc_explicit, n), v) is not True
                   for n, v in _cc.items()):
                _cc_explicit = _cc_explicit._replace(**_cc)
        _cc_final = _cc_explicit if _cc_given else self.constants
        _phys = overrides["physics"] if "physics" in overrides else self.physics
        # Same physics-only-pin adoption as from_flat (they must not disagree on
        # this either): a NEW physics block carrying a pin, with no constants=
        # or flat spelling in this call and the model still on the defaults, IS
        # the caller passing the constants once.
        if not _cc_given and constants_equal(_cc_final, ConstantsConfig()) is True:
            _pc = getattr(_phys, "constants", None)
            if _pc is not None and constants_equal(_pc, ConstantsConfig()) is not True:
                _cc_final, _cc_given = _pc, True
        if _cc_given:
            nested["constants"] = _cc_final
        _phys_new = physics_with_constants(_phys, _cc_final)
        if _phys_new is not _phys:
            overrides["physics"] = _phys_new
        return self._replace(**nested, **overrides)

    # ------------------------------------------------------------------
    # Single-surface read-through for the physical constants.  ``constants``
    # is the ONLY storage (see the "Physical constants" block at the top of
    # the class); these read-only properties keep the ~100 existing
    # ``config.g`` / ``config.rho_0`` / ``config.omega`` call sites working
    # while making a divergent second value impossible to create.
    # ------------------------------------------------------------------
    @property
    def g(self) -> float:
        """Gravitational acceleration [m/s^2] -- ``self.constants.g``."""
        return self.constants.g

    @property
    def rho_0(self) -> float:
        """Boussinesq reference density [kg/m^3] -- ``self.constants.rho_0``."""
        return self.constants.rho_0

    @property
    def omega(self) -> float:
        """Earth rotation rate [rad/s] -- ``self.constants.Omega``."""
        return self.constants.Omega
