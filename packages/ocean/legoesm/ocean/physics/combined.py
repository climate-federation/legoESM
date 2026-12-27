"""Combined ocean physics orchestrator.

Provides OceanPhysicsConfig and make_ocean_physics(), which create a
single physics function combining vertical mixing, lateral mixing,
surface forcing, bottom drag, and convection.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.core.ocean_constants import ConstantsConfig
from legoesm.ocean.state import OceanState, OceanSurfaceForcing, OceanTendencies
from legoesm.ocean.frictional_heat import add_shares
from legoesm.ocean.vertical import OceanZStarCoordinate
from legoesm.ocean.physics.tendencies import zero_ocean_tendencies

from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
from legoesm.ocean.physics.lateral_mixing.mle import MLEConfig
from legoesm.ocean.physics.surface_forcing.config import SurfaceForcingConfig
from legoesm.ocean.physics.bottom_drag.config import BottomDragConfig
from legoesm.ocean.physics.convection.config import OceanConvectionConfig
from legoesm.ocean.physics.shortwave_penetration import (
    ShortwavePenetrationConfig,
    apply_shortwave_penetration,
    shortwave_penetration_tendency,
)

from legoesm.ocean.physics.vertical_mixing.integration import make_vertical_mixing_physics
from legoesm.ocean.physics.lateral_mixing.integration import make_lateral_mixing_physics
from legoesm.ocean.physics.surface_forcing.integration import make_surface_forcing_physics
from legoesm.ocean.physics.convection.integration import make_convection_physics


class OceanPhysicsConfig(NamedTuple):
    """Unified ocean physics configuration.

    Set the ``scheme`` field of any sub-config to ``"none"`` to disable
    that module entirely.
    """
    vertical_mixing: VerticalMixingConfig = VerticalMixingConfig()
    lateral_mixing: LateralMixingConfig = LateralMixingConfig()
    surface_forcing: SurfaceForcingConfig = SurfaceForcingConfig()
    bottom_drag: BottomDragConfig = BottomDragConfig()
    convection: OceanConvectionConfig = OceanConvectionConfig()
    shortwave_penetration: ShortwavePenetrationConfig | None = ShortwavePenetrationConfig()
    # Fox-Kemper mixed-layer-eddy (MLE) restratification (NEMO tramle nn_mle=1).
    # ``None`` = disabled (default).  When set, a bolus-tracer-tendency physics_fn
    # is appended; it is implemented for the lat-lon / tripole C-grid only and
    # raises ``NotImplementedError`` on a CubedSphereGrid (MPAS/cube MLE is a
    # separate follow-up).  See ``lateral_mixing.mle_latlon_cgrid``.
    mle: MLEConfig | None = None
    # Ocean-scoped physical constants (Phase G, G-C2). Defaults reference
    # legoesm.constants -> zero behaviour change. Gives the physics factories
    # access to recipe-pinned constants so the inline `constants.g` buoyancy
    # reads (KPP/TKE/k_profiles) can be de-mirrored to read config.constants.g.
    constants: ConstantsConfig = ConstantsConfig()


def _vertical_share(t: OceanTendencies, all_of_it: bool) -> tuple | None:
    """Vertical exchange within ``(dT_dt, dS_dt)``: all of a mixing scheme's,
    of any other what it states."""
    if all_of_it:
        return t.dT_dt.data, t.dS_dt.data
    return None if t.dT_mixing is None else (t.dT_mixing, t.dS_mixing)


def _make_mle(cfg: MLEConfig, eos_fn: Callable | None = None) -> Callable:
    """Create the Fox-Kemper MLE bolus-tracer physics function.

    ``eos_fn`` is the run's EOS (``make_ocean_physics``'s ``eos_fn``); the MLE
    potential density is that EOS at zero pressure, as NEMO's ``rhop`` comes
    from the run's ``eos_insitu_pot`` (tramle.F90 reads ``rhop``).  ``None`` =
    Wright 1997, the ``make_eos_fn()`` default.

    Lat-lon / tripole C-grid ONLY.  The returned ``physics_fn`` computes the
    in-situ density, N^2 and the C-grid face masks the MLE adapter needs, then
    calls :func:`mle_tracer_tendency_latlon_cgrid`.  A ``CubedSphereGrid`` (the
    cube / MPAS layout) raises ``NotImplementedError`` — MLE on those grids is a
    separate follow-up (the cube ocean is a 4-D ``(face, x, y, level)`` layout
    that the C-grid operators do not handle).
    """
    def physics_fn(state: OceanState, grid: CubedSphereGrid,
                   z_coord: OceanZStarCoordinate,
                   surface_forcing: OceanSurfaceForcing | None = None,
                   ) -> OceanTendencies:
        if isinstance(grid, CubedSphereGrid):
            raise NotImplementedError(
                "Fox-Kemper MLE (OceanPhysicsConfig.mle) is implemented for the "
                "lat-lon / tripole C-grid only; the CubedSphereGrid (cube / MPAS) "
                "path is a separate follow-up. Disable MLE (mle=None) for this grid."
            )
        # Deferred imports (avoid a module-load cycle through the C-grid
        # operators, and keep the cube/MPAS import path free of them).
        from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks
        from legoesm.ocean.physics.lateral_mixing.mle_latlon_cgrid import (
            mle_tracer_tendency_latlon_cgrid,
        )
        from legoesm.ocean.physics.tendencies import wrap_ocean_tendencies
        from legoesm.ocean.vertical import (
            compute_layer_thickness,
            compute_ocean_jacobian,
        )

        J = compute_ocean_jacobian(state.eta.data, state.H_bathy.data, z_coord)
        # NEMO rhop for the MLE MLD/buoyancy: SURFACE-REFERENCED POTENTIAL
        # density — the run EOS (eos_fn) evaluated at ZERO pressure (tramle.F90
        # uses rhop for both the Delta-rho criterion and zbm; in-situ rho
        # collapses the diagnosed ML by compressibility alone).
        from legoesm import constants
        from legoesm.ocean.eos import (
            compute_buoyancy_frequency_adiabatic,
            make_eos_fn,
            rho_0 as _rho_0,
        )
        _eos = eos_fn if eos_fn is not None else make_eos_fn()
        rho_pot = _eos(
            state.T.data, state.S.data, jnp.zeros_like(state.T.data)
        )
        # Convection-gate N^2: NEMO's gate sums rn2 — the PROPER
        # locally-referenced buoyancy frequency.  The in-situ-difference
        # form (compute_buoyancy_frequency) carries the compressibility
        # between reference pressures (~6x too stable) and reads deep
        # unstable columns as stable.  APPROXIMATION (documented
        # departure): the shared adiabatic-parcel helper is the Veros
        # press=|zt| form, not NEMO's interface-referenced rn2
        # discretisation — sign-equivalent for the gate.  True centre
        # depths/spacing are threaded so non-midpoint (partial-cell)
        # ladders keep the correct geometry (codex r1 P1).
        _t_ref = getattr(z_coord, "t_depth_ref", None)
        z_centers_ref = (
            jnp.abs(jnp.asarray(_t_ref)) if _t_ref is not None
            else jnp.cumsum(z_coord.dz_ref) - 0.5 * z_coord.dz_ref
        )
        p_cell = jnp.broadcast_to(
            (_rho_0 * constants.g) * z_centers_ref,
            state.T.data.shape,
        )
        N2 = compute_buoyancy_frequency_adiabatic(
            state.T.data, state.S.data, p_cell, z_coord.dz_ref, J,
            dz_half=z_coord.dz_half_ref * J[..., None],
        )
        # Actual partial-cell-aware live thickness (IDENTICAL to compute_ocean_rho)
        # so the MLE MLD/buoyancy/volume are consistent over real bathymetry.
        h_k = compute_layer_thickness(state.eta.data, state.H_bathy.data, z_coord)
        mask = state.land_mask.data
        u_mask, v_mask = compute_face_masks(mask, grid)
        moved = []
        dT_dt, dS_dt = mle_tracer_tendency_latlon_cgrid(
            state.T.data, state.S.data, rho_pot, N2,
            mask, u_mask, v_mask, z_coord, J, grid, cfg, h_k=h_k, vertical_out=moved,
        )
        gap = jnp.where(h_k > 0.0, h_k, 1.0)
        return wrap_ocean_tendencies(None, None, dT_dt, dS_dt, state)._replace(
            dT_mixing=moved[0] / gap, dS_mixing=moved[1] / gap)

    return physics_fn


def make_ocean_physics(
    config: OceanPhysicsConfig,
    apply_vertical_diffusion: bool = True,
    seos_cfg=None,
    eos_fn=None,
    epbl_shortwave=None,
    surface_only: bool = False,
) -> Callable:
    """Create a combined ocean physics function.

    ``surface_only=True`` keeps only the surface-forcing module and the
    shortwave-penetration block: the heat the ocean takes from outside,
    which a conservation fixer must keep.

    The returned function calls each enabled physics module and sums
    their tendencies.

    Parameters
    ----------
    config : OceanPhysicsConfig
    apply_vertical_diffusion : bool
        If False, vertical mixing and the ``enhanced_diffusion``
        convection scheme return zero local-diffusion tendency; the
        dynamics step is responsible for applying their K_v/A_v
        profiles via an implicit backward-Euler solve.  Non-local
        terms (KPP counter-gradient flux) are still applied
        explicitly.  This is the mode required for
        ``LatLonCGridOceanConfig.from_flat(implicit_vertical_mixing=True)``.
    eos_fn : callable or None
        The run's EOS for the vertical-mixing closures that take one
        (Richardson, ePBL; #2177) and for the MLE potential density
        (``eos_fn(T, S, 0)``). ``None`` = Wright 1997.
    epbl_shortwave : ShortwavePenetrationConfig or None
        Forwarded to ePBL (#2178); see ``make_vertical_mixing_physics``.
        Only the ocean single-column model passes it.

    Returns
    -------
    Callable : physics_fn(state, grid, z_coord, surface_forcing=None, dt=None)
        -> OceanTendencies.  ``dt`` [s] reaches lateral mixing only.
    """
    if surface_only:
        # Do not construct or validate interior closures for a surface budget.
        config = config._replace(
            vertical_mixing=VerticalMixingConfig(scheme="none"),
            lateral_mixing=LateralMixingConfig(scheme="none"),
            bottom_drag=BottomDragConfig(scheme="none"),
            convection=OceanConvectionConfig(scheme="none"), mle=None)
    # Tidal mixing rides on VerticalMixingConfig but is a SEPARATE caller-applied
    # additive step (ocean.coupler.tidal_mixing_apply.apply_tidal_mixing_step),
    # not part of this composition. Reject it here — before the scheme dispatch —
    # so it cannot silently no-op even when vertical_mixing.scheme == "none".
    if config.vertical_mixing.tidal.enabled:
        raise NotImplementedError(
            "VerticalMixingConfig.tidal.enabled=True is not consumed by "
            "make_ocean_physics. Tidal mixing is applied as a separate additive "
            "step via ocean.coupler.tidal_mixing_apply.apply_tidal_mixing_step "
            "(with a K_tidal field from "
            "vertical_mixing.tidal.compute_tidal_diffusivity); enable it there, "
            "not in the physics-composition config."
        )
    # zdfiwm rides the implicit K-profile path only (avm must enter the
    # backward-Euler momentum solve).  On the implicit route the host model
    # builds this composition with apply_vertical_diffusion=False and the
    # wave K is added in compute_vertical_K_profiles — legitimate.  On the
    # EXPLICIT route (apply_vertical_diffusion=True) nothing downstream
    # consumes iwm, so reject rather than silently no-op (tidal rule).
    if (apply_vertical_diffusion
            and getattr(config.vertical_mixing, "iwm", None) is not None
            and config.vertical_mixing.iwm.enabled):
        raise NotImplementedError(
            "VerticalMixingConfig.iwm.enabled=True is not consumed by the "
            "EXPLICIT physics composition.  Internal wave-driven mixing is "
            "applied inside compute_vertical_K_profiles and requires "
            "implicit_vertical_mixing=True on the host model config."
        )
    if (apply_vertical_diffusion
            and getattr(config.vertical_mixing, "ddm", None) is not None
            and config.vertical_mixing.ddm.enabled):
        raise NotImplementedError(
            "VerticalMixingConfig.ddm.enabled=True is not consumed by the "
            "EXPLICIT physics composition.  Double-diffusive mixing is applied "
            "inside compute_vertical_K_profiles (separate salt diffusivity) and "
            "requires implicit_vertical_mixing=True on the host model config."
        )

    fns = []
    mixers = []        # those that do nothing but exchange water vertically
    lateral_fn = None  # the one sub-physics that takes the run's dt

    if config.vertical_mixing.scheme != "none":
        fns.append(make_vertical_mixing_physics(
            config.vertical_mixing,
            apply_diffusion=apply_vertical_diffusion,
            constants_config=config.constants,
            eos_fn=eos_fn,
            epbl_shortwave=epbl_shortwave,
        ))
        mixers.append(fns[-1])
    if config.lateral_mixing.scheme != "none":
        lateral_fn = make_lateral_mixing_physics(
            config.lateral_mixing, constants_config=config.constants)
        fns.append(lateral_fn)
    surface_fn = None
    if config.surface_forcing.scheme != "none":
        surface_fn = make_surface_forcing_physics(config.surface_forcing)
        fns.append(surface_fn)
    # Physics-level bottom drag is deprecated — use the dynamics-level
    # ``bottom_drag_r`` field on the model config instead.  The dynamics
    # path applies drag in both the baroclinic PE and the barotropic
    # substeps, which is physically correct (MOM6 convention).
    if config.bottom_drag.scheme != "none":
        raise ValueError(
            f"Physics-level bottom drag (scheme={config.bottom_drag.scheme!r}) "
            "is deprecated. Use bottom_drag_r on your model config "
            "(LatLonCGridOceanConfig or MPASOceanConfig) instead, which "
            "applies drag in both the baroclinic PE and the barotropic "
            "substeps (matching MOM6). Set BottomDragConfig(scheme='none') "
            "in your OceanPhysicsConfig."
        )
    if config.convection.scheme != "none":
        # Fail closed: a user-configured convective momentum viscosity cannot
        # be honoured under KPP (KPP owns interior momentum convection for
        # N²<0; adding enhanced_diffusion's A_v too would double-count, so it
        # is suppressed below).  Rather than silently ignore nu_conv/nu_bg,
        # reject the combination — the user must set nu_*=0 (let KPP own it)
        # or pick a non-KPP vertical_mixing scheme.
        if (config.vertical_mixing.scheme == "kpp"
                and config.convection.scheme == "enhanced_diffusion"):
            _ed = config.convection.enhanced_diffusion
            if _ed.nu_conv != 0.0 or _ed.nu_bg != 0.0:
                raise ValueError(
                    "EnhancedDiffusionConfig convective momentum viscosity "
                    "(nu_conv/nu_bg) cannot be combined with KPP vertical "
                    "mixing: KPP already enhances interior momentum where "
                    "N²<0, so applying nu_* on top would double-count and is "
                    "suppressed. Set EnhancedDiffusionConfig(nu_conv=0.0, "
                    "nu_bg=0.0) to let KPP own convective momentum, or choose "
                    "a non-KPP vertical_mixing scheme."
                )
        # Suppress convective momentum viscosity when KPP is the vertical-
        # mixing scheme: KPP already enhances interior momentum for N²<0,
        # so adding enhanced_diffusion's A_v here would double-count (the
        # A_v fields are summed below).  Mirrors the ``vmix.scheme != "kpp"``
        # gate in compute_vertical_K_profiles (the implicit fallback path).
        _fallback_owns_evd = (
            config.vertical_mixing.scheme in ("tke", "catke")
            and config.convection.scheme == "enhanced_diffusion"
            and not apply_vertical_diffusion
        )
        if not _fallback_owns_evd:
            fns.append(make_convection_physics(
                config.convection,
                apply_diffusion=apply_vertical_diffusion,
                emit_momentum_viscosity=(
                    config.vertical_mixing.scheme != "kpp"),
                constants_config=config.constants,
                seos_cfg=seos_cfg,
            ))
            mixers.append(fns[-1])
        # else: TKE/CATKE K profiles are computed INSIDE the implicit
        # solve's compute_vertical_K_profiles fallback (their pipeline
        # factory is a deliberate no-op with K_v=None), and that fallback
        # ALREADY composes the enhanced-diffusion K/A on top
        # (k_profiles.py).  Emitting EVD's K from the pipeline here would
        # (a) double-count it on the fallback path and — far worse —
        # (b) make the pipeline K_v/A_v sum non-None, which flips
        # _apply_implicit_vertical_mixing onto its physics-provided-K FAST
        # path and SILENTLY SKIPS the TKE/CATKE computation entirely.
        # Symptom: under vmix="tke" + EVD the momentum solve saw only the
        # convective A_v (zero in stable stratification), so the DINO
        # r1_exact equatorial surface jet integrated raw wind stress
        # unmixed and blew up by day ~30 (probe job 8818083).

    # NEMO's MLE arm contributes volume transports to the stage-3 FCT call.
    # The coupled WS-RK3 model owns that route; do not also emit this module's
    # standalone centred tendency.  Every pre-existing config keeps the
    # default ``through_fct=False`` and therefore the exact former program.
    if config.mle is not None and not config.mle.through_fct:
        fns.append(_make_mle(config.mle, eos_fn=eos_fn))

    sw_config = config.shortwave_penetration

    def physics_fn(
        state: OceanState,
        grid: CubedSphereGrid,
        z_coord: OceanZStarCoordinate,
        surface_forcing: OceanSurfaceForcing | None = None,
        dt: float | None = None,
    ) -> OceanTendencies:
        def _call(fn):
            if fn is lateral_fn:
                return fn(state, grid, z_coord, surface_forcing, dt=dt)
            return fn(state, grid, z_coord, surface_forcing)

        if not fns and sw_config is None:
            return zero_ocean_tendencies(state)

        # Sum tendencies from all enabled sub-physics modules.
        # When implicit vertical mixing is active, the vertical-mixing
        # and convection modules populate K_v / A_v on the returned
        # OceanTendencies; collect and sum them here so the dynamics
        # step can use the profiles without re-running KPP.
        K_v_sum = None
        A_v_sum = None
        mixed = None
        if fns:
            first = _call(fns[0])
            du_dt = first.du_dt.data
            dv_dt = first.dv_dt.data
            # wind stress is outside work; everything else is friction
            du_fr, dv_fr = ((0.0 * du_dt, 0.0 * dv_dt) if fns[0] is surface_fn
                            else (du_dt, dv_dt))
            dT_dt = first.dT_dt.data
            dS_dt = first.dS_dt.data
            deta_dt = first.deta_dt.data
            mixed = _vertical_share(first, fns[0] in mixers)
            if first.K_v is not None:
                K_v_sum = first.K_v
            if first.A_v is not None:
                A_v_sum = first.A_v

            for fn in fns[1:]:
                t = _call(fn)
                du_dt = du_dt + t.du_dt.data
                dv_dt = dv_dt + t.dv_dt.data
                mixed = add_shares(mixed, _vertical_share(t, fn in mixers))
                if fn is not surface_fn:
                    du_fr, dv_fr = du_fr + t.du_dt.data, dv_fr + t.dv_dt.data
                dT_dt = dT_dt + t.dT_dt.data
                dS_dt = dS_dt + t.dS_dt.data
                deta_dt = deta_dt + t.deta_dt.data
                if t.K_v is not None:
                    K_v_sum = t.K_v if K_v_sum is None else K_v_sum + t.K_v
                if t.A_v is not None:
                    A_v_sum = t.A_v if A_v_sum is None else A_v_sum + t.A_v
        else:
            # Each slot takes ITS OWN field's shape.  On a C-grid the velocity
            # faces and the tracer cells are different shapes (u is one column
            # wider), so seeding every slot from ``u`` handed the TRACER
            # tendencies a velocity-shaped array -- harmless while some other
            # module supplied them, and a broadcasting error the moment
            # shortwave penetration is the only module enabled.
            du_dt = du_fr = jnp.zeros_like(state.u.data)
            dv_dt = dv_fr = jnp.zeros_like(state.v.data)
            dT_dt = jnp.zeros_like(state.T.data)
            dS_dt = jnp.zeros_like(state.S.data)
            deta_dt = jnp.zeros_like(state.eta.data)

        # Shortwave penetration: distribute SW heating through water column.
        if (
            sw_config is not None
            and surface_forcing is not None
            and surface_forcing.sw_down is not None
        ):
            from legoesm.ocean.vertical import (
                compute_layer_thickness,
                compute_ocean_jacobian,
            )
            J = compute_ocean_jacobian(
                state.eta.data, state.H_bathy.data, z_coord,
            )
            if sw_config.scheme == "nemo_qsr_rgb":
                # NEMO ``qsr_RGBc`` (traqsr.f90:213): three chlorophyll bands
                # plus infrared, on the LIVE key_qco ladder
                # ``e3t_0*(1+r3t)`` / ``gdepw_1d*(1+r3t)``
                # (traqsr.f90:388, :349).  Same shared kernel the external
                # surface-forcing stage already dispatches; nothing here is a
                # second RGB implementation.  ``J`` is NEMO's ``1 + r3t`` for
                # this coordinate (``compute_ocean_jacobian``), and
                # ``compute_layer_thickness`` is ``h_partial * J`` -- the same
                # single stretch, not a second one.
                #
                # ONLY the NEMO identity selector takes this branch.  The
                # generic ``rgb_chl`` scheme keeps refusing here exactly as it
                # did before: its deposit is owned by the external
                # surface-forcing stage (ocean_pe_latlon_cgrid.py), and
                # letting the pipeline deposit it too would double-count qsr
                # for every card that selects it.
                if surface_forcing.chl is None:
                    raise ValueError(
                        "physics.shortwave_penetration.scheme="
                        f"{sw_config.scheme!r} needs a chlorophyll field; "
                        "OceanSurfaceForcing.chl is None")
                h_live = compute_layer_thickness(
                    state.eta.data, state.H_bathy.data, z_coord)
                dtype = h_live.dtype
                sw_tend = apply_shortwave_penetration(
                    sw_config,
                    jnp.asarray(surface_forcing.sw_down, dtype=dtype),
                    chl=jnp.asarray(surface_forcing.chl, dtype=dtype),
                    dz_live=h_live,
                    wet_cell=jnp.asarray(h_live > 0.0, dtype=dtype),
                    gdepw_bottom_live=(
                        -jnp.asarray(z_coord.z_half_ref[1:], dtype=dtype)
                        * jnp.asarray(J, dtype=dtype)[..., jnp.newaxis]
                    ),
                    gdepw_ref=-jnp.asarray(z_coord.z_half_ref, dtype=dtype),
                    e3t_ref=jnp.asarray(z_coord.dz_ref, dtype=dtype),
                    rho_0=config.constants.rho_0,
                    c_sw=config.constants.c_sw,
                )
            else:
                sw_tend = shortwave_penetration_tendency(
                    surface_forcing.sw_down,
                    z_coord.dz_ref,
                    z_coord.z_half_ref,
                    J,
                    sw_config,
                    rho_0=config.constants.rho_0,
                    c_sw=config.constants.c_sw,
                    # ``nemo_qsr_2bd`` ignores the generic ``jacobian``
                    # argument: NEMO's qsr_2BD evaluates both gdepw and e3t
                    # with the live ``1+r3t(Kmm)`` factor, once, at stage 3.
                    # NEMO has no step-entry evaluation: this pipeline field
                    # exists only so the rk3_ws program can subtract it and
                    # add the Kmm call.  Its live entry factor makes that
                    # subtraction exact; other integrators refuse the scheme.
                    z_half_stretch=(
                        J if sw_config.scheme == "nemo_qsr_2bd" and sw_config.nemo_qsr_kbb_live_stretch else None
                    ),
                )
            dT_dt = dT_dt + sw_tend

        dims_3d = state.T.dims if hasattr(state.T, 'dims') else ("face", "x", "y", "level")
        dims_2d = state.eta.dims if hasattr(state.eta, 'dims') else ("face", "x", "y")
        return OceanTendencies(
            du_dt=Field(data=du_dt, name="du_dt", dims=dims_3d, units="m/s^2"),
            dv_dt=Field(data=dv_dt, name="dv_dt", dims=dims_3d, units="m/s^2"),
            dT_dt=Field(data=dT_dt, name="dT_dt", dims=dims_3d, units="degC/s"),
            dS_dt=Field(data=dS_dt, name="dS_dt", dims=dims_3d, units="PSU/s"),
            deta_dt=Field(data=deta_dt, name="deta_dt", dims=dims_2d, units="m/s"),
            dH_bathy_dt=Field(
                data=jnp.zeros_like(state.eta.data),
                name="dH_bathy_dt", dims=dims_2d, units="m/s",
            ),
            dland_mask_dt=Field(
                data=jnp.zeros_like(state.eta.data),
                name="dland_mask_dt", dims=dims_2d, units="1/s",
            ),
            K_v=K_v_sum,
            A_v=A_v_sum,
            du_friction=Field(data=du_fr, name="du_friction", dims=dims_3d, units="m/s^2"),
            dv_friction=Field(data=dv_fr, name="dv_friction", dims=dims_3d, units="m/s^2"),
            dT_mixing=None if mixed is None else mixed[0],
            dS_mixing=None if mixed is None else mixed[1],
        )

    return physics_fn
