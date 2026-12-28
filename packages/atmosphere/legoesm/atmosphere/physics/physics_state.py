"""Explicit prognostic state for all atmospheric physics modules.

Physics state is carried through the time loop alongside the dynamical
state.  It is checkpointable, vmappable, and visible to JAX tracing.

This replaces the previous pattern of mutable ``nonlocal`` variables
captured in factory closures, which prevented checkpoint/restart of
physics state, ensemble ``vmap``, and clean JIT tracing.

Every physics module that carries prognostic variables (TKE, convective
mass-flux profile, GWD wave action spectrum) reads from and writes to
fields in this state.  Modules that are disabled (``scheme="none"``) or
stateless simply ignore the corresponding fields.

Example
-------
>>> from legoesm.atmosphere.physics.physics_state import (
...     PhysicsState, init_physics_state,
... )
>>> ps = init_physics_state(ncol=1536, nlev=40, physics_config=config)
>>> # Thread through time loop:
>>> tendencies, ps = physics_fn(state, grid, coord, ps)
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

# "No surface-T override" sentinel for ``surface_T_sfc_override``.  Formerly
# ``jnp.nan``, which left the state non-finite EVERY step and poisoned two
# debug tools (JAX_DEBUG_NANS tripped on step 1; the realism inspector
# false-positived every checkpoint) — see #911.  ``-1e4`` is unambiguously
# below any physical surface temperature [K] (coldest Earth surface ~180 K),
# so the resolver selects the fallback with a simple threshold while the state
# stays finite.  Kept well within fp16 range (max ~6.5e4) so the sentinel is
# representable — and stays finite — in every supported storage dtype (a
# larger magnitude overflowed fp16 to -inf; codex).
NO_SFC_T_OVERRIDE: float = -1.0e4
# A real override is a physical surface temperature (> 0 K); anything at or
# below this threshold means "no override".  Well clear of both the sentinel
# and any physical value.
SFC_T_OVERRIDE_VALID_MIN: float = 1.0


# pbuf RELVAR initial value (micro_mg_cam.F90:1058, cam_cesm2_1_rel_60).
_RELVAR_INIT = 2.0


class PhysicsState(NamedTuple):
    """Prognostic physics state — passed through time loop, checkpointable.

    All fields are concrete ``jax.Array`` instances (never ``None``).
    Unused fields are zero-filled and ignored by their modules.

    Fields
    ------
    tke : jax.Array, shape (ncol, nlev)
        Turbulent kinetic energy for TKE / CLUBB-lite / EDMF schemes.
        Initialized to ``tke_min`` when active, zero otherwise.
    conv_prog_profile : jax.Array, shape (ncol, nlev)
        Convection prognostic *profile*.  Layout depends on the scheme:

        * Profile-carrying schemes (Tiedtke, Bechtold) store the full
          updraft mass-flux profile :math:`M_u(k)` at every level.
        * Scalar-carrying schemes (``mass_flux``, ``edmf``) pack their
          single scalar (``M_c`` or ``a_u``) at ``[:, -1]`` (the
          surface-adjacent slot, used as a cloud-base proxy) and leave
          the rest of the column zero.
        * Stateless / diagnostic schemes (``sbm``, ``dca``, ``kuo``,
          ``zhang_mcfarlane``, ``kain_fritsch``, ``emanuel``,
          ``"none"``) carry the field as zeros and may opportunistically
          pack a diagnostic into ``[:, -1]`` for visibility.

        The unified shape ``(ncol, nlev)`` lets every scheme — current
        or future — share a single carry slot without per-scheme schema
        churn.
    conv_stoch_state : jax.Array, shape (ncol,)
        Stochastic AR1 noise state for Bechtold/IFS (Bechtold et al.
        2014).  Carried across time steps so that the perturbation has
        the prescribed temporal decorrelation.  Other schemes leave
        this zero-filled and ignore it.
    gwd_spectrum : jax.Array, shape (ncol, n_azimuths, n_wavenumbers)
        Gravity wave drag wave action spectrum for the prognostic
        spectral scheme.  Shape is ``(ncol, 1, 1)`` when inactive
        (minimal allocation).
    prng_key : jax.Array, shape (2,) uint32
        Master JAX PRNG key advanced once per outer step.  Stochastic
        sub-physics modules (currently only Bechtold/IFS when
        ``enable_stochastic=True``) fold this key with a module-id and
        consume the derived sub-key for their AR1 innovation.  When all
        stochastic modules are disabled the key is carried unchanged.
    surface_T_sfc_override : jax.Array, shape (ncol,)
        Per-column override for the surface temperature seen by the
        turbulence scheme's bulk-flux call.  The finite
        ``NO_SFC_T_OVERRIDE`` value (the default) is the sentinel for
        "no override — fall back to ``T_col[:, -1]``", preserving the
        legacy ``T_sfc = lowest air temp`` convention for every 3-D run
        while keeping the state finite (#911; was ``NaN``).  The
        single-column model populates this
        from ``SCMForcing.T_s(t)`` when ``prescribe="T_s"`` so that the
        bulk-flux gradient ``T_sfc − T[..., -1]`` is non-zero (without
        this override, anchoring ``T[..., -1]`` to the prescribed value
        collapses the sensible-flux gradient — Phase B codex iter-1
        finding).
    qke : jax.Array, shape (ncol, nlev); (ncol, 3, nlev) under mynn25
        WRF MYNN-EDMF's turbulence state, packed ``(qke = 2·TKE [m²/s²],
        qsq [kg²/kg²], el [m])`` along axis 1, top-down.  Carried in a slot **distinct**
        from :attr:`tke` so a restart that switches schemes between
        MY-2.5 (``tke``) and MYNN-2.5 (``qke``) cannot silently feed
        the wrong moment as energy — the active scheme reads its own
        field.  Zero-filled when the active turbulence scheme is not
        MYNN-2.5 (Phase C codex iter-1 medium finding).
    clubb_moments : jax.Array, shape (ncol, 15, nlev+1)
        Prognostic CLUBB higher-order moment state (the 15-field
        :class:`~legoesm.atmosphere.physics.turbulence.clubb.CLUBBMomentState`
        packed by ``pack_clubb_moments``) for the fuller ``scheme="clubb"``
        prognostic path. zm-level fields use the full ``nlev+1`` axis; zt-level
        means/``wp3`` use the first ``nlev`` slots (trailing slot zero).
        Minimally allocated ``(ncol, 1, 1)`` when CLUBB is not the active scheme
        (like :attr:`gwd_spectrum`).  Distinct from :attr:`tke` so the diagnostic
        phase-1 CLUBB (``tke``) and the prognostic CLUBB (``clubb_moments``)
        cannot cross-feed on a restart scheme switch.
    rad_heating : jax.Array, shape (ncol, nlev)
        Cached radiative heating tendency ``dT/dt`` [K/s] from the most
        recent full radiation solve.  Used by the radiation sub-cycle: on
        steps that do NOT re-solve RRTMGP/gray (cadence ``rad_update_steps``),
        the combined physics adds this held tendency instead of recomputing
        radiation (CESM/E3SM-standard radiation cadence).  Written on each
        radiation step and carried unchanged on the intervening steps.
        Zero-filled before the first radiation solve (which is always step 0
        of the sub-cycle, so the cache is populated before any held step
        reads it).  Carried through the #413 checkpoint so a restart that
        lands mid-sub-cycle continues with the correct held tendency.
    aerosol_number : jnp.ndarray, shape (ncol, nlev)
        OPTIONAL prognostic accumulation-mode aerosol NUMBER concentration
        [1/m^3] for the opt-in prognostic-aerosol tracer
        (:mod:`~legoesm.atmosphere.physics.microphysics.prognostic_aerosol`).
        Zero-filled by default so every existing run is byte-identical and the
        pytree stays uniform.  When the option is enabled a driver advances it
        with ``step_prognostic_aerosol`` and hands it to ARG activation via the
        ``activated_nc_field(..., aerosol_number=...)`` /
        ``arg_cdnc_from_config`` HOOK — e.g. by placing this field in the
        microphysics ``forcing`` dict under key ``"aerosol_number"`` (the
        microphysics ``physics_fn`` reads it there).  The default (disabled)
        path keeps the prescribed-AOD proxy and never touches this field.
        Appended LAST (with a default) so existing direct constructors are
        unaffected.
    """
    tke: jnp.ndarray
    conv_prog_profile: jnp.ndarray
    conv_stoch_state: jnp.ndarray
    gwd_spectrum: jnp.ndarray
    prng_key: jnp.ndarray
    surface_T_sfc_override: jnp.ndarray
    qke: jnp.ndarray
    clubb_moments: jnp.ndarray
    rad_heating: jnp.ndarray
    # GLOBAL column ids, shape (ncol,) int32 — the decomposition-invariant
    # identity for per-column stochastic draws (Bechtold AR1 folds the
    # per-step sub-key with each column's GLOBAL id).  Sharding-aware by
    # construction: a lat-band SPMD shard receives its own contiguous
    # chunk, so a physical column draws the SAME innovation regardless of
    # the decomposition.  Constant data (never updated by sub-physics);
    # re-derivable as arange(ncol) — restart loaders may default it.
    col_index: jnp.ndarray
    aerosol_number: jnp.ndarray = None
    # Sub-grid LIQUID cloud fraction [-], shape (ncol, nlev), written by a
    # turbulence scheme that carries its own PDF cloud closure (CLUBB) so the
    # radiation module can consume it (cloud_scheme="clubb") instead of the
    # RH-diagnosed grid-scale one.  Always materialised as zeros (uniform
    # pytree, byte-identical for runs that never read it — radiation ignores it
    # unless cloud_scheme="clubb"); appended LAST with a default so existing
    # direct constructors are unaffected.
    cloud_fraction: jnp.ndarray = None
    # OPTIONAL per-step DYNAMICS (large-scale advective) tendencies of T [K/s]
    # and q_v [kg/kg/s], shape (ncol, nlev) — the IFS ``PTENTA``/``PTENQA``
    # analog consumed by Bechtold's RCAPQADV CAPE-advection correction
    # (``use_ifs_cape_qadv``; see convection/bechtold.py).  A process-split
    # driver writes ``(state_after_dyn - state_before_dyn)/dt`` here BEFORE the
    # convection call, AND passes convection the post-dynamics state — the leaf
    # forms its reference environment as ``state - dyn_tendency*dt``, so the
    # two must be staged consistently (the IFS ``ZTENH2 = ZTENH - PTENTA*dt``
    # convention).  These are a diagnostic INPUT to the closure (they shape
    # CAPE), NOT applied to the state by convection — the dynamics updates the
    # state separately, so there is no double count.  ``None``
    # (default) leaves the RCAPQADV path inert; the convection bridge raises at
    # trace time if ``use_ifs_cape_qadv`` is on while these are absent.
    # Appended LAST with a default so existing direct constructors are
    # unaffected.
    dyn_tendency_T: jnp.ndarray = None
    dyn_tendency_qv: jnp.ndarray = None
    # CONVECTIVE surface precipitation [kg/m^2/s], shape (ncol,), written by
    # the convection module each step (the combined-physics accumulator
    # captures the convection slot's ``precip`` tendency field).  Consumed
    # one step LAGGED by the radiation module's cloud-fraction call
    # (Slingo-1987 ``convective_cloud``) on the standalone (MPAS) path —
    # the same lagged-carry convention the FV pipeline uses for its
    # ``conv_precip`` threading.  Always materialised as zeros (uniform
    # pytree; byte-identical for runs that never read it).  Appended LAST
    # with a default so existing direct constructors are unaffected.
    conv_precip: jnp.ndarray = None
    # CONVECTIVE heating rate [K/s], shape (ncol, nlev), written by the
    # convection module each step and read one step LAGGED by the E3SM/CAM
    # Beres convective gravity-wave source on the standalone (MPAS /
    # hydrostatic factory) path — CAM's pbuf ``TTEND_DP`` analogue.  Same
    # lagged-carry convention as ``conv_precip``; zeros for runs that never
    # read it.  Appended LAST with a default.
    conv_heating: jnp.ndarray = None
    # OPTIONAL per-step PRESCRIBED surface KINEMATIC fluxes, shape (ncol,), in
    # the same units and sign convention as ``SCMForcing.w_th_s`` / ``w_qv_s``:
    # ``surface_wth_override`` [K m/s] and ``surface_wqv_override``
    # [(kg/kg) m/s], both POSITIVE UPWARD (out of the surface).  They are the
    # TIME-VARYING sibling of ``SurfaceLayerConfig.prescribed_shflx_w_m2``: that
    # config field is one scalar for the whole run, so a case whose surface flux
    # follows a diurnal cycle (Wangara Day 33) could only hand the closure one
    # instant of it.  The turbulence integration converts these to W/m^2 with
    # the SAME ``rho`` it passes to the closure — so a nonlocal scheme that
    # divides straight back out (``ysu.py``: ``wtheta_sfc = shflx / (rho[:, -1]
    # * c_pd)``) recovers exactly the value written here, with no second density
    # convention in the round trip.
    #
    # ``None`` (default) leaves the path inert and every existing run
    # byte-identical.  When set they take PRECEDENCE over the config scalar,
    # because they are the per-step value and it is the run-constant one.  A
    # caller that sets these MUST also stop injecting the same flux as a column
    # tendency (``SCMForcing.flux_to_closure``), or the flux is counted twice.
    # Appended LAST with a default so existing direct constructors are
    # unaffected.
    surface_wth_override: jnp.ndarray = None
    surface_wqv_override: jnp.ndarray = None
    # Prescribed (ERA5) surface fluxes as the lower boundary condition,
    # (ncol,), model sign convention: heat positive UPWARD, stress ON THE
    # ATMOSPHERE. Window-constant siblings of surface_T_sfc_override: the
    # training rollout anchors them once on the initial state and they are
    # CARRIED unchanged for the whole window (update_physics_state carries
    # them like the T_sfc anchor, NOT reset like the per-step wth/wqv
    # overrides above).
    surface_shflx_override_w_m2: jnp.ndarray = None   # [W/m^2] sensible, positive up
    surface_lhflx_override_w_m2: jnp.ndarray = None   # [W/m^2] latent, positive up
    surface_evap_override_kg_m2_s: jnp.ndarray = None  # [kg/m^2/s] water, positive up (tile mass flux)
    surface_tau_x_override_pa: jnp.ndarray = None     # [Pa] eastward stress on the atmosphere
    surface_tau_y_override_pa: jnp.ndarray = None     # [Pa] northward stress on the atmosphere
    # Physics-cadence cache (physics_update_steps > 1): the FULL tendency
    # pytree (HydrostaticTendencies incl. precip / surface / TOA diagnostics
    # and ledger rows) of the most recent physics step, re-applied unchanged
    # by the held-physics step variant on the steps in between -- the CAM
    # physics-every-1800-s pattern, generalising ``rad_heating``.  Seeded by
    # the driver from ``jax.eval_shape`` of the full variant so the carry
    # structure is fixed before the first step; never persisted (the first
    # step of every job is a physics step and repopulates it).
    held_physics: object = None
    # CAM6 ``cam6_clubb`` deep-convective cloud-fraction inputs, written by a
    # convection scheme that exposes ``ConvectionOutput.mass_flux_up`` /
    # ``icwmr`` and read one step LAGGED by radiation (same convention as
    # ``conv_precip``).  Interface updraft mass flux (ncol, nlev+1) [kg/m^2/s]
    # top->bottom, and deep in-cloud condensate (ncol, nlev) [kg/kg]; always
    # materialised as zeros (uniform pytree; zero => deepcu exactly 0).
    # Appended LAST so positional constructors keep their field order.
    conv_mass_flux_up: jnp.ndarray = None
    conv_icwmr: jnp.ndarray = None
    # PBL height [m above the surface], shape (ncol,): CAM's pbuf ``pblh``.
    # Written by the turbulence scheme each call (CAM6: clubb_intr.F90:2616
    # after the CLUBB sub-steps, the last sub-step's value persists) and read
    # one physics step LAGGED by Zhang-McFarlane deep convection, which runs
    # first in the step and bounds its launch-level search at the PBL top
    # (convect_deep.F90:266 -> zm_conv.F90:738-741).  Zeros before the first
    # turbulence call = CAM's cold start when the initial file has no PBLH
    # (physpkg.F90:419-424).  Appended LAST with a default.
    pblh: jnp.ndarray = None
    # CAM6 relative cloud-water variance [-] (ncol, nlev) for MG2, written by
    # prognostic CLUBB (liquid partition) each macmic sub-step and read by the
    # microphysics of the same sub-step (clubb_intr.F90:2416-2425 -> pbuf
    # RELVAR).  Seeded at CAM's pbuf initial value; overwritten before any read
    # on the CLUBB lanes.  Appended LAST.
    relvar: jnp.ndarray = None
    # CAM6 droplet activation (microp_aero_run) inputs, (ncol, nlev+1) top-first
    # interfaces: prognostic CLUBB's final-sub-step w'^2 (pbuf WP2_nadv) and
    # heat diffusivity Kh_zm (khzm), written by the turbulence sub-step and
    # read by the microphysics of the same macmic sub-step.  Zeros until then.
    clubb_wp2_iface: jnp.ndarray = None
    clubb_kh_iface: jnp.ndarray = None
    # CAM6 pbuf CLDO: the previous macmic sub-step's ast, set after the
    # microphysics (micro_mg_cam.F90:1829); 0 at cold start (:1047).
    cloud_fraction_old: jnp.ndarray = None
    # OpenIFS 49r1 ecRad between-call carry (radiation="ecrad_ifs" only,
    # votes L3a/S1a): the RadiationCarry RADHEATN reads, packed to
    # (ncol, 5*(nlev+1)+13) by ecrad_ifs.lane.pack_carry.  Written by every
    # full radiation call, read by every step.  ``None`` on every other run
    # (no leaves; the checkpoint skips it).  Appended LAST.
    ecrad_carry: jnp.ndarray = None
    # WRF Tiedtke inputs from the PREVIOUS step's turbulence (on every lane
    # turbulence runs after convection): the boundary-layer moisture tendency
    # (ncol, nlev) [kg/kg/s] (WRF ``qvpblten``) and the surface water flux
    # (ncol,) [kg/m^2/s, positive up] (WRF ``qfx``).  Zeros at cold start;
    # materialised only when convection is ``tiedtke`` (None otherwise, so no
    # other run carries them).  Appended LAST.
    turb_tendency_qv: jnp.ndarray = None
    evap_sfc: jnp.ndarray = None
    # OPTIONAL per-call prescribed large-scale vertical velocity [m/s,
    # positive up], same layout as T: the SCM's ``SCMForcing.subsidence_w``
    # (zeros without it), from which WRF Tiedtke's omega is formed on a grid
    # with no divergence operator.  Per-call INPUT, reset like dyn_tendency_*.
    dyn_w_ls: jnp.ndarray = None
    # Sundqvist (Zhao-Carr gscond) previous-step state: the post-condensation
    # T [K] and q_v [kg/kg], (ncol, nlev), and surface pressure [Pa], (ncol,),
    # of the last microphysics call (the oracle's tp, qp, psp,
    # zhaocarr_gscond.f:508-523), from which gscond forms the other-process
    # tendencies that drive its condensation.  Zeros = fresh start (a column
    # whose zc_p_s_prev is 0 starts with no other-process tendency).
    # Materialised only when microphysics is ``sundqvist`` (None otherwise).
    zc_T_prev: jnp.ndarray = None
    zc_q_v_prev: jnp.ndarray = None
    zc_p_s_prev: jnp.ndarray = None
    # turbulence=ysu: the WRF revised MM5 surface layer's carried state,
    # shape (ncol, 6) in ``turbulence.ysu.SFCLAY_FIELDS`` order (ust, mol,
    # znt, hfx, qfx, pblh), seeded at WRF's cold start; None for every other
    # scheme.  Appended LAST with a default.
    sfclay: jnp.ndarray = None
    # FIVE fine layers (legoesm.atmosphere.physics.five): the fine state, the
    # fine physics carry and the column selection, as one dict pytree.  None
    # unless FIVE is switched on (existing pytrees unchanged).
    five_carry: object = None
    # CAM7 CLUBB-MF plume cloud, (ncol, nlev) top-down: moist-plume area
    # fraction [-] and its in-cloud condensate [kg/kg] (atmos_phys clubb.F90
    # mf_cloudfrac_zt / mf_qc_zt, sub-cycle mean), written by prognostic CLUBB
    # with clubb_mf and read one step LAGGED by the cam6_clubb cloud lane as
    # CAM7's deep-cloud hookup (clubb3_run).  Zeros = no plume cloud (MF off,
    # cold start).  Appended LAST.
    mf_cloudfrac: jnp.ndarray = None
    mf_qc: jnp.ndarray = None
    # ICON TTE and theta-v variance, top first. None for other schemes.
    icon_vdiff_state: jnp.ndarray = None
    # ICON COSMO turbulence carry, packed by turbulence.icon_turb on half
    # levels. The KOE field stores (qc_sgs, cc_tot, qc_tot, qi_tot) as four
    # full-level rows. The field name also identifies its checkpoint key.
    # Inactive fields are (ncol, 1, 1) zero placeholders.
    icon_turb_state: jnp.ndarray = None
    qc_sgs: jnp.ndarray = None
    # Surface pressure [Pa], (ncol,), of the step that solved the radiation
    # held in ``rad_heating``: the held steps rescale that heating by layer
    # mass (RRTMGPConfig.held_heating_mass_rescale).  Zero = no radiation
    # step yet (the heating is then used as held).  None with the switch off.
    rad_heating_p_s: jnp.ndarray = None
    # Drag coefficient [-] of the surface stress, (ncol,).  INPUT, carried like
    # the flux anchors: the turbulence scheme then computes the stress from the
    # model's own lowest-level wind by the constant bulk law (tau = -rho Cd |U| U)
    # instead of applying a prescribed stress vector, which does not react to
    # the wind and so gives the model's own weather no friction.  Appended LAST.
    surface_cd_override: jnp.ndarray = None
    # CAM6 pbuf AIST: ice stratus cover (ncol, nlev) of the last macrophysics
    # sub-step.  The microphysics writes it; the radiation of the step and the deep
    # convection of the next step read it (CloudConfig.cam6_carried_cover, else
    # None).  Zero at cold start, as in CAM.  Appended LAST.
    ice_cloud_fraction: jnp.ndarray = None
<<<<<<< HEAD
    # Air of the lowest layer after the radiation of the step, (ncol, 5): eastward
    # and northward wind [m/s], T [K], q_v [kg/kg], surface pressure [Pa].  Read by
    # the surface laws and the land of the NEXT step (SurfaceLayerConfig.
    # coupler_air, else None), as CESM's coupler does; zeros = no step yet, the
    # laws then read the current air.  Appended LAST.
    surface_air: jnp.ndarray = None
=======
    # Layer (0-based from the top, (ncol,)) holding CAM's tropopause in the state that
    # enters a turbulence sub-step.  The turbulence writes it, the microphysics after
    # it reads it for that cover (CloudConfig.cam6_carried_cover, else None).
    # Appended LAST.
    tropopause_level: jnp.ndarray = None
>>>>>>> 6b92f8ff381e5b678f08008ae696fe0ecd239732


# State fields that are run-level INPUTS rather than physics memory.
# dyn_tendency_* and the wth/wqv overrides are per-step inputs (reset by
# update_physics_state); the surface_*_override_* flux anchors are prescribed
# boundary conditions set ONCE per training window by the rollout (the
# ERA5-surface-flux lane) and then carried unchanged -- so the
# restart/carry-completeness gate must neither require them nor treat their
# absence as a hole in the physics memory.
# The subset of the inputs that ``update_physics_state`` RESETS to None on
# every call (consumed per physics call).  A sub-cycle inside one physics call
# must carry them across its intermediate carry updates so every sub-module of
# the same call sees them; only the call's final update may clear them.
PHYSSTATE_PER_CALL_INPUTS = (
    "dyn_tendency_T", "dyn_tendency_qv", "dyn_w_ls",
    "surface_wth_override", "surface_wqv_override",
)
PHYSSTATE_INPUT_FIELDS = frozenset({
    "dyn_tendency_T", "dyn_tendency_qv", "dyn_w_ls",
    # per-job physics-cadence cache: carried across steps, never persisted
    "held_physics",
    "surface_wth_override", "surface_wqv_override",
    "surface_shflx_override_w_m2", "surface_lhflx_override_w_m2",
    "surface_evap_override_kg_m2_s",
    "surface_tau_x_override_pa", "surface_tau_y_override_pa",
    "surface_cd_override",
})



def init_physics_state(
    ncol: int,
    nlev: int,
    physics_config,
    *,
    dtype=None,
    prng_seed: int = 0,
    icon_turb_initial=None,
    icon_checkpoint=None,
) -> PhysicsState:
    """Create initial physics state with correct shapes and defaults.

    Parameters
    ----------
    ncol : int
        Number of atmospheric columns (e.g. 6*n*n for cubed-sphere).
    nlev : int
        Number of vertical levels.
    physics_config : PhysicsConfig
        Unified physics configuration that determines which modules
        need prognostic state and what their initial values are.
    dtype : jnp.dtype or None
        Storage dtype for the persistent prognostic arrays.  When
        ``None`` (default) JAX picks its default float dtype (float64
        under x64).  Pass an explicit dtype (typically the precision
        policy's storage dtype) when running in a precision policy
        that holds the model state at f32 — defaulting otherwise
        forces every physics step to read/write the persistent state
        at f64 even though the column physics path runs at f32, which
        doubles the GPU bandwidth on the prognostic carry.
    icon_turb_initial : IconTurbInitialization or None
        Host column and surface fields for the ICON cold-start calls.
    icon_checkpoint : dict or None
        On restart, the persisted ``physstate_*`` payload. ICON schemes
        require their corresponding full-size leaves in that payload.

    Returns
    -------
    PhysicsState
        Initialized state ready for the time loop.

    Notes
    -----
    For the scalar-carrying ``mass_flux`` / ``edmf`` branches, the
    initial value is packed at ``[:, -1]`` (cloud-base proxy) with
    zeros aloft — the rest of the column is empty storage that profile
    schemes may write into.  This keeps the layout uniform across all
    convection schemes (current and future).
    """
    # --- Turbulence TKE (MY-2.5 family) vs qke (MYNN-2.5) ---
    # Distinct fields so a restart that switches schemes cannot
    # silently feed the wrong moment as energy: MY-2.5 / CLUBB-lite /
    # EDMF carry TKE in ``tke``; MYNN-2.5 carries ``qke = 2·TKE`` in
    # ``qke``.  Inactive slots stay zero-filled with no per-step cost
    # because the dispatcher only reads the slot tied to the active
    # scheme.  Which scheme uses which slot comes from the shared
    # ``turbulence_scheme_traits`` (function-scope import: the
    # integration module pulls the dynamics import chain).
    from legoesm.atmosphere.physics.turbulence.integration import (
        turbulence_scheme_traits,
    )
    turb_cfg = physics_config.turbulence
    if turb_cfg.scheme == "icon_vdiff":
        from legoesm.atmosphere.physics.turbulence.icon_vdiff import init_icon_vdiff_state
        icon_vdiff_state = init_icon_vdiff_state(ncol, nlev, dtype)
    else:
        icon_vdiff_state = None
    _turb_traits = turbulence_scheme_traits(turb_cfg.scheme)
    if _turb_traits.energy_field == "tke":
        scheme_sub = getattr(turb_cfg, turb_cfg.scheme)
        tke_min = getattr(scheme_sub, "tke_min", 1e-6)
        tke = jnp.full((ncol, nlev), tke_min, dtype=dtype)
    else:
        tke = jnp.zeros((ncol, nlev), dtype=dtype)
    if _turb_traits.energy_field == "qke":
        # WRF MYNN-EDMF (qke, qsq, el), packed (ncol, 3, nlev); zeros, which
        # the cold-start (initflag) step overwrites (votes N1, N3).
        from legoesm.atmosphere.physics.turbulence.mynn_wrf_adapter import (
            cold_start_carry)
        qke = cold_start_carry(ncol, nlev, dtype)
    else:
        qke = jnp.zeros((ncol, nlev), dtype=dtype)

    # --- CLUBB prognostic higher-order moment state ---
    # Carried only for the fuller prognostic clubb path; packed (ncol, 15, nzm).
    # Minimal (ncol, 1, 1) otherwise (like gwd_spectrum) — no wasted memory.
    if turb_cfg.scheme == "clubb" and getattr(turb_cfg.clubb, "prognostic", False):
        from legoesm.atmosphere.physics.turbulence.clubb import (
            init_clubb_moments,
            pack_clubb_moments,
        )
        _dt = dtype if dtype is not None else jnp.float64
        clubb_moments = pack_clubb_moments(
            init_clubb_moments(ncol, nlev, turb_cfg.clubb, dtype=_dt))
    else:
        clubb_moments = jnp.zeros((ncol, 1, 1), dtype=dtype)

    # --- Convection prognostic profile ---
    conv_cfg = physics_config.convection
    conv_prog_profile = jnp.zeros((ncol, nlev), dtype=dtype)
    if conv_cfg.scheme == "mass_flux":
        conv_prog_profile = conv_prog_profile.at[:, -1].set(
            conv_cfg.mass_flux.M_c_init
        )
    elif conv_cfg.scheme == "edmf":
        conv_prog_profile = conv_prog_profile.at[:, -1].set(
            conv_cfg.edmf.a_u_init
        )

    _tiedtke = conv_cfg.scheme == "tiedtke"
    turb_tendency_qv = jnp.zeros((ncol, nlev), dtype=dtype) if _tiedtke else None
    evap_sfc = jnp.zeros((ncol,), dtype=dtype) if _tiedtke else None

    # --- Convection stochastic AR1 noise state (Bechtold/IFS) ---
    conv_stoch_state = jnp.zeros((ncol,), dtype=dtype)

    # --- GWD wave action spectrum ---
    # Seeded for prognostic_spectral AND any '+'-composite that contains it
    # (issue #834) — both thread the wave-action spectrum through the carry.
    # ifs_wms: retained u/v tendencies + time since the last recompute.
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import (
        gwd_carry_seed,
    )
    gwd_spectrum = gwd_carry_seed(physics_config.gravity_wave_drag, ncol, nlev,
                                  dtype=dtype)

    # --- Master JAX PRNG key (advanced once per outer step) ---
    # Imported lazily so the module load path does not pull in the
    # ``jax.random`` symbol when only ``init_physics_state`` is unused.
    import jax
    prng_key = jax.random.PRNGKey(int(prng_seed))

    # --- Surface-temperature override (SCM forcing hook) ---
    # Finite ``NO_SFC_T_OVERRIDE`` sentinel = "no override; turbulence falls
    # back to ``T[:, -1]``".  Preserves all existing 3-D behaviour (the
    # resolver still selects the fallback for every unset column) while
    # keeping the state finite (#911).  The single-column driver overwrites
    # this with a physical skin temperature when ``SCMForcing.prescribe ==
    # "T_s"``.
    surface_T_sfc_override = jnp.full((ncol,), NO_SFC_T_OVERRIDE, dtype=dtype)

    # --- Radiation sub-cycle cache (held heating tendency) ---
    # Zero before the first solve; populated on sub-cycle step 0 (which is
    # always a radiation step) before any held step reads it.
    rad_heating = jnp.zeros((ncol, nlev), dtype=dtype)

    # --- Prognostic aerosol number (opt-in tracer) ---
    # Always materialised as zeros so the pytree is uniform and existing runs
    # are byte-identical; only evolved when the prognostic-aerosol option is on.
    aerosol_number = jnp.zeros((ncol, nlev), dtype=dtype)

    # --- CLUBB sub-grid cloud fraction hand-off (turbulence -> radiation) ---
    # Zeros before the first turbulence step; a PDF turbulence scheme (CLUBB)
    # overwrites it each step and radiation reads it when cloud_scheme="clubb".
    cloud_fraction = jnp.zeros((ncol, nlev), dtype=dtype)

    icon_turb_state = jnp.zeros((ncol, 1, 1), dtype=dtype)
    qc_sgs = jnp.zeros_like(icon_turb_state)
    if turb_cfg.scheme == "icon_turb":
        from legoesm.atmosphere.physics.turbulence.icon_turb import (
            icon_turb_carry_shape,
            initialize_icon_turb,
            require_icon_turb_carry,
        )
        from legoesm.atmosphere.physics.turbulence.icon_turb_utilities import IconTurbConfig

        icon_turb_carry_shape(ncol, nlev)
        if icon_checkpoint is not None:
            saved = icon_checkpoint.get("physstate_icon_turb_state")
            icon_turb_state = require_icon_turb_carry(saved, ncol, nlev)
        else:
            if icon_turb_initial is None:
                # V4: require the initial host column and surface.
                raise ValueError("ICON turbulence cold start requires the initial atmospheric "
                                 "column and surface state (icon_turb_initial)")
            icon_cfg = turb_cfg.icon_turb.kernel if turb_cfg.icon_turb is not None else IconTurbConfig()
            icon_turb_state = initialize_icon_turb(icon_cfg, icon_turb_initial)
            icon_turb_state = require_icon_turb_carry(icon_turb_state, ncol, nlev)
        icon_turb_state = jnp.asarray(icon_turb_state, dtype=dtype)
    if physics_config.radiation.cloud_scheme == "icon_koe":
        if turb_cfg.scheme != "icon_turb":
            raise ValueError("cloud_scheme='icon_koe' requires turbulence='icon_turb'")
        if icon_checkpoint is None:
            qc_sgs = jnp.zeros((ncol, 4, nlev), dtype=dtype)
        else:
            qc_sgs = jnp.asarray(require_icon_qc_sgs(
                icon_checkpoint.get("physstate_qc_sgs"), ncol, nlev), dtype=dtype)

    return _strong_types(PhysicsState(
        tke=tke,
        conv_prog_profile=conv_prog_profile,
        conv_stoch_state=conv_stoch_state,
        gwd_spectrum=gwd_spectrum,
        prng_key=prng_key,
        surface_T_sfc_override=surface_T_sfc_override,
        qke=qke,
        clubb_moments=clubb_moments,
        rad_heating=rad_heating,
        col_index=jnp.arange(ncol, dtype=jnp.int32),
        aerosol_number=aerosol_number,
        cloud_fraction=cloud_fraction,
        # Dynamics-tendency inputs default None (RCAPQADV inert); a
        # process-split driver / SCM writes them per step (see the field
        # docstrings).
        dyn_tendency_T=None,
        dyn_tendency_qv=None,
        # Lagged convective surface precip for the standalone-path Slingo-1987-inspired surrogate
        # cumulus cloud fraction; zeros before the first convection step.
        conv_precip=jnp.zeros((ncol,), dtype=dtype),
        conv_heating=jnp.zeros((ncol, nlev), dtype=dtype),
        conv_mass_flux_up=jnp.zeros((ncol, nlev + 1), dtype=dtype),
        conv_icwmr=jnp.zeros((ncol, nlev), dtype=dtype),
        pblh=jnp.zeros((ncol,), dtype=dtype),
        relvar=jnp.full((ncol, nlev), _RELVAR_INIT, dtype=dtype),
        mf_cloudfrac=jnp.zeros((ncol, nlev), dtype=dtype),
        mf_qc=jnp.zeros((ncol, nlev), dtype=dtype),
        clubb_wp2_iface=jnp.zeros((ncol, nlev + 1), dtype=dtype),
        clubb_kh_iface=jnp.zeros((ncol, nlev + 1), dtype=dtype),
        cloud_fraction_old=jnp.zeros((ncol, nlev), dtype=dtype),
        ecrad_carry=_ecrad_carry_seed(physics_config, ncol, nlev, dtype),
        turb_tendency_qv=turb_tendency_qv,
        evap_sfc=evap_sfc,
        zc_T_prev=_zc_seed(physics_config, (ncol, nlev), dtype),
        zc_q_v_prev=_zc_seed(physics_config, (ncol, nlev), dtype),
        zc_p_s_prev=_zc_seed(physics_config, (ncol,), dtype),
        sfclay=_init_sfclay(ncol, physics_config, dtype),
        icon_turb_state=icon_turb_state,
        qc_sgs=qc_sgs,
        icon_vdiff_state=icon_vdiff_state,
        rad_heating_p_s=(jnp.zeros((ncol,), dtype=dtype)
                         if physics_config.radiation.rrtmgp.held_heating_mass_rescale
                         else None),
        ice_cloud_fraction=(
            jnp.zeros((ncol, nlev), dtype=dtype)
            if getattr(physics_config.radiation.cloud_config, "cam6_carried_cover", False)
            else None),
<<<<<<< HEAD
        surface_air=(jnp.zeros((ncol, 5), dtype=dtype)
                     if reads_coupler_air(turb_cfg) else None),
=======
        tropopause_level=(
            jnp.zeros((ncol,), dtype=dtype)
            if getattr(physics_config.radiation.cloud_config, "cam6_carried_cover", False)
            else None),
>>>>>>> 6b92f8ff381e5b678f08008ae696fe0ecd239732
    ))


def reads_coupler_air(turbulence_config) -> bool:
    """Does the active turbulence scheme's surface read ``PhysicsState.surface_air``?"""
    sub = getattr(turbulence_config, turbulence_config.scheme, None)
    return bool(getattr(getattr(sub, "surface", None), "coupler_air", False))


def _strong_types(phys_state):
    """Drop the weak type of every seeded leaf: a weak seed changes the jitted
    step's argument signature after step 1 (physics returns the field strongly
    typed) and forces a second full compile. Values are unchanged."""
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, dtype=x.dtype) if getattr(x, "weak_type", False) else x,
        phys_state)


def require_icon_qc_sgs(stored, ncol, nlev):
    """Require the L1 KOE carry, including all three radiation profiles."""
    shape = getattr(stored, "shape", None)
    if shape != (ncol, 4, nlev):
        raise ValueError(
            f"cloud_scheme='icon_koe' requires PhysicsState.qc_sgs with "
            f"four profiles (qc_sgs, cc_tot, qc_tot, qi_tot) of shape "
            f"{(ncol, 4, nlev)}, got {shape}. Old checkpoints with a "
            "missing carry or with only qc_sgs cannot resume ICON KOE."
        )
    return stored


def _zc_seed(physics_config, shape, dtype):
    """Zero (fresh-start) Sundqvist gscond carry when microphysics is
    ``sundqvist``, else None."""
    if getattr(physics_config.microphysics, "scheme", None) != "sundqvist":
        return None
    return jnp.zeros(shape, dtype=dtype)


def _ecrad_carry_seed(physics_config, ncol, nlev, dtype):
    """Zero carry for radiation="ecrad_ifs" (the first step of every run is
    a full radiation call, so the zeros are never read), else None."""
    if getattr(physics_config.radiation, "scheme", None) != "ecrad_ifs":
        return None
    from legoesm.atmosphere.physics.radiation.ecrad_ifs.lane import carry_width
    return jnp.zeros((ncol, carry_width(nlev)), dtype=dtype)


def _init_sfclay(ncol, physics_config, dtype):
    """WRF cold-start surface-layer carry for turbulence=ysu, else None."""
    turb = physics_config.turbulence
    if turb.scheme != "ysu":
        return None
    from legoesm.atmosphere.physics.turbulence.ysu import init_sfclay_carry
    return init_sfclay_carry(ncol, turb.ysu, jnp.float64 if dtype is None else dtype)


def update_physics_state(phys_state, updates, *, within_call=False):
    """Rebuild a ``PhysicsState`` from per-field updates returned by sub-physics.

    Co-located with ``PhysicsState`` and ``init_physics_state`` so that adding
    a new prognostic field only requires editing this one module.

    Parameters
    ----------
    phys_state : PhysicsState or None
        Input physics state.  When ``None``, returns ``None`` (the orchestrator
        is running without a prognostic carry).
    updates : dict
        Mapping from field name (``'tke'``, ``'conv_prog_profile'``,
        ``'gwd_spectrum'``) to the updated ``jax.Array`` returned by
        the sub-physics function.  Fields absent from the dict are
        carried over unchanged.
    within_call : bool
        Retain the incoming ICON SSO wake across intermediate macmic updates.

    Returns
    -------
    PhysicsState or None
    """
    if phys_state is None:
        return None
    icon_turb_state = updates.get("icon_turb_state", phys_state.icon_turb_state)
    qc_sgs = updates.get("qc_sgs", phys_state.qc_sgs)
    for name, updated in (("icon_turb_state", icon_turb_state), ("qc_sgs", qc_sgs)):
        if name in updates:
            old_shape = getattr(getattr(phys_state, name), "shape", None)
            new_shape = getattr(updated, "shape", None)
            if new_shape != old_shape:
                raise ValueError(f"PhysicsState.{name} update changed shape "
                                 f"from {old_shape} to {new_shape}")
    if "icon_sso" in updates:
        from legoesm.atmosphere.physics.turbulence.icon_turb import with_icon_sso

        icon_turb_state = with_icon_sso(icon_turb_state, *updates["icon_sso"])
    elif within_call and "icon_turb_state" in updates:
        from legoesm.atmosphere.physics.turbulence.icon_turb import (
            unpack_icon_turb_carry, with_icon_sso,
        )

        # Every macmic substep samples the previous full step's SSO wake.
        previous = unpack_icon_turb_carry(phys_state.icon_turb_state)
        icon_turb_state = with_icon_sso(icon_turb_state, previous.ut_sso, previous.vt_sso)
    return PhysicsState(
        tke=updates.get("tke", phys_state.tke),
        conv_prog_profile=updates.get(
            "conv_prog_profile", phys_state.conv_prog_profile
        ),
        conv_stoch_state=updates.get(
            "conv_stoch_state", phys_state.conv_stoch_state
        ),
        gwd_spectrum=updates.get("gwd_spectrum", phys_state.gwd_spectrum),
        prng_key=updates.get("prng_key", phys_state.prng_key),
        surface_T_sfc_override=updates.get(
            "surface_T_sfc_override", phys_state.surface_T_sfc_override,
        ),
        qke=updates.get("qke", phys_state.qke),
        clubb_moments=updates.get("clubb_moments", phys_state.clubb_moments),
        rad_heating=updates.get("rad_heating", phys_state.rad_heating),
        col_index=phys_state.col_index,   # constant identity, never updated
        aerosol_number=updates.get(
            "aerosol_number", phys_state.aerosol_number
        ),
        cloud_fraction=updates.get(
            "cloud_fraction", phys_state.cloud_fraction
        ),
        # Per-step INPUTS: CONSUMED each call, never carried forward.  Default
        # to None (NOT the prior value) so a driver that forgets to refresh
        # them on a later step fails CLOSED — the bridge guard raises on a
        # None carry rather than silently pairing a STALE dynamics tendency
        # with a new post-dynamics state (RCAPQADV staging contract, codex
        # r2).  A driver re-populates them before every convection call.
        dyn_tendency_T=updates.get("dyn_tendency_T", None),
        dyn_tendency_qv=updates.get("dyn_tendency_qv", None),
        # Same contract for the prescribed-surface-flux inputs: the SCM writes
        # them from ``SCMForcing.w_th_s(t)`` before EVERY tendency evaluation,
        # so carrying the previous step's value forward would silently freeze a
        # diurnal cycle at whatever instant the driver last refreshed.
        surface_wth_override=updates.get("surface_wth_override", None),
        surface_wqv_override=updates.get("surface_wqv_override", None),
        held_physics=updates.get("held_physics", phys_state.held_physics),
        # Prescribed-flux anchors are window-constant inputs: CARRY them
        # (like surface_T_sfc_override), do NOT reset like wth/wqv above.
        surface_shflx_override_w_m2=updates.get(
            "surface_shflx_override_w_m2",
            phys_state.surface_shflx_override_w_m2),
        surface_lhflx_override_w_m2=updates.get(
            "surface_lhflx_override_w_m2",
            phys_state.surface_lhflx_override_w_m2),
        surface_evap_override_kg_m2_s=updates.get(
            "surface_evap_override_kg_m2_s",
            phys_state.surface_evap_override_kg_m2_s),
        surface_tau_x_override_pa=updates.get(
            "surface_tau_x_override_pa",
            phys_state.surface_tau_x_override_pa),
        surface_tau_y_override_pa=updates.get(
            "surface_tau_y_override_pa",
            phys_state.surface_tau_y_override_pa),
        surface_cd_override=updates.get(
            "surface_cd_override", phys_state.surface_cd_override),
        # Evolving lag carry (convection writes, radiation reads next step):
        # carried forward unchanged when the step's convection published
        # nothing (schemes without a rain split).
        conv_precip=updates.get("conv_precip", phys_state.conv_precip),
        conv_heating=updates.get("conv_heating", phys_state.conv_heating),
        conv_mass_flux_up=updates.get(
            "conv_mass_flux_up", phys_state.conv_mass_flux_up),
        conv_icwmr=updates.get("conv_icwmr", phys_state.conv_icwmr),
        pblh=updates.get("pblh", phys_state.pblh),
        relvar=updates.get("relvar", phys_state.relvar),
        clubb_wp2_iface=updates.get("clubb_wp2_iface", phys_state.clubb_wp2_iface),
        clubb_kh_iface=updates.get("clubb_kh_iface", phys_state.clubb_kh_iface),
        cloud_fraction_old=updates.get(
            "cloud_fraction_old", phys_state.cloud_fraction_old),
        ecrad_carry=updates.get("ecrad_carry", phys_state.ecrad_carry),
        # Tiedtke-only slots: written only when materialised (see the field).
        turb_tendency_qv=(None if phys_state.turb_tendency_qv is None
                          else updates.get("turb_tendency_qv",
                                           phys_state.turb_tendency_qv)),
        evap_sfc=_tiedtke_evap_update(phys_state.evap_sfc, updates),
        dyn_w_ls=updates.get("dyn_w_ls", None),
        zc_T_prev=updates.get("zc_T_prev", phys_state.zc_T_prev),
        zc_q_v_prev=updates.get("zc_q_v_prev", phys_state.zc_q_v_prev),
        zc_p_s_prev=updates.get("zc_p_s_prev", phys_state.zc_p_s_prev),
        rad_heating_p_s=updates.get("rad_heating_p_s", phys_state.rad_heating_p_s),
        ice_cloud_fraction=updates.get("ice_cloud_fraction", phys_state.ice_cloud_fraction),
<<<<<<< HEAD
        surface_air=updates.get("surface_air", phys_state.surface_air),
=======
        tropopause_level=updates.get("tropopause_level", phys_state.tropopause_level),
>>>>>>> 6b92f8ff381e5b678f08008ae696fe0ecd239732
        sfclay=updates.get("sfclay", phys_state.sfclay),
        five_carry=updates.get("five_carry", phys_state.five_carry),
        mf_cloudfrac=updates.get("mf_cloudfrac", phys_state.mf_cloudfrac),
        mf_qc=updates.get("mf_qc", phys_state.mf_qc),
        icon_turb_state=icon_turb_state,
        qc_sgs=qc_sgs,
        icon_vdiff_state=updates.get("icon_vdiff_state", getattr(phys_state, "icon_vdiff_state", None)),
    )


def _tiedtke_evap_update(current, updates):
    if current is None:
        return None
    if "evap_sfc" in updates and updates["evap_sfc"] is None:
        raise ValueError(
            "convection='tiedtke' reads the previous step's surface water "
            "flux (WRF qfx) from the turbulence scheme, but this turbulence "
            "scheme returned evap_sfc=None")
    return updates.get("evap_sfc", current)
