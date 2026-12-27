"""MPAS ocean baroclinic tendencies using TRiSK operators.

Boussinesq hydrostatic primitive equations in vector-invariant form
on MPAS Voronoi (C-grid) meshes. Uses the TRiSK discretization from
Ringler et al. (2010).

Equations (per layer k):
    du/dt = q_e * F_q - grad(KE + p'/ρ₀ + g·η) - w·du'/dz + A_h·del2(u) + B_h·del4(u) - del2(A_smag·del2(u)) + A_v·d²u/dz²
    d(h·T)/dt = -div(h·u·T) + K_h·h·lap(T) - K_bih·h·bilap(T) + K_v·d²T/dz²
    d(h·S)/dt = -div(h·u·S) + K_h·h·lap(S) - K_bih·h·bilap(S) + K_v·d²S/dz²
    dη/dt = -Σ_k div(h_k · u_k)

TRiSK split status (see issue #160)
-----------------------------------
The PV-flux term below uses q = ζ_rel / h (relative vorticity of the
perturbation velocity only), NOT the full PV q = (f+ζ_total)/h_total
required by the Ringler-Thuburn-Skamarock-Klemp energy-conserving
identity. The planetary Coriolis force f × u is applied separately as
a forward-backward (Matsuno) step in the step function. This split
was introduced when closing #103 (MPAS ocean depth-mean Coriolis
double-counting), and it trades one inconsistency for another: the
TRiSK energy-conservation property is preserved only for the
perturbation subsystem, the Rossby-wave β coupling on the barotropic
mode is underrepresented, and the transport paired with q inside
pv_flux_*_conserving_3d is h·u' rather than the continuity-equation
flux h·u_total. Fixing this cleanly requires the MOM6-style
slow-forcing refactor tracked in issue #160.

References
----------
- Ringler, T. D., et al. (2010). J. Comput. Phys., 229(9), 3065-3090.
- Ringler, T. D., et al. (2013). Ocean Modelling, 69, 211-232.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.core.operators_voronoi import (
    apvm_correction_3d,
    biharmonic_vorticity_del4_3d,
    curl_vertex_3d,
    divergence_cell_3d,
    gradient_edge_3d,
    kinetic_energy_cell_3d,
    leith_biharmonic_3d,
    nemo_ldf_lap_e3_voronoi_3d,
    nemo_vertex_thickness_3d,
    potential_vorticity_vertex_3d,
    pv_flux_energy_conserving_3d,
    pv_flux_enstrophy_conserving_3d,
    smagorinsky_biharmonic_3d,
    smagorinsky_laplacian_3d,
    vector_laplacian_del2_3d,
    vector_laplacian_del4_3d,
)
from legoesm.core.state import MPASOceanState, MPASOceanTendencies
from legoesm.grids.operator_adapters import mpas_neighbour_operators
from legoesm.ocean.dynamics.mpas_fill import fill_land_cells_mpas
from legoesm.ocean.dynamics.mpas_partial_cell_helpers import (
    compute_max_level_edge_bot,
    density_jacobian_pgf_smc03_mpas,
    donor_cell_to_edge,
    min_cell_to_edge,
    vertex_thickness_hybrid,
)
from legoesm.ocean.frictional_heat import add_shares
from legoesm.ocean.dynamics.ocean_pe_generic import (
    OceanPECoeffs,
    OceanPEOperators,
    ocean_baroclinic_tendencies,
)
from legoesm.ocean.dynamics.ocean_tendency_common import (
    apply_freshwater_virtual_salt_top,
    apply_sponge_tracer_relaxation,
    bbl_distributed_drag_face_column,
    iterate_eos_and_pressure_anomaly,
    nemo_drag_r_from_speed_sq,
    validate_bottom_drag_scheme,
)
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.freshwater import (
    FreshwaterForcing,
    resolve_runoff_spread_arg,
    runoff_spread_virtual_salt_tendency_3d,
    salt_flux_salinity_tendency,
    virtual_closure_temperature_twin,
)
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.vertical import (
    OceanPartialCellCoordinate,
    OceanZStarCoordinate,
    compute_centroid_depth,
    compute_layer_thickness,
    compute_ocean_jacobian,
    rest_depth_anomaly,
    diagnose_w_from_flux_div,
    flux_form_vertical_momentum_advection,
    flux_form_vertical_momentum_advection_centered,
    nemo_advective_vertical_momentum_advection,
    step_sea_level,
)

from legoesm import constants


def mpas_ocean_baroclinic_tendencies(
    state: MPASOceanState,
    mesh,
    z_coord: OceanZStarCoordinate,
    config: MPASOceanConfig = MPASOceanConfig(),
    freshwater: FreshwaterForcing | None = None,
    physics_fn=None,
    surface_forcing=None,
    sponge=None,
    halo_refresh=None,
    term_diagnostics: bool = False,
) -> MPASOceanTendencies:
    """Baroclinic (slow) tendencies of the MPAS ocean.

    z* configurations run on the shared core
    (:func:`mpas_ocean_pe_tendencies`, thickness-weighted lateral tracer
    diffusion); partial cells, ``pgf_scheme="zero"``, non-linear / BBL /
    background-velocity bottom drag and ``term_diagnostics`` run the original
    code (:func:`_mpas_tendencies_outside_core`).  KNOWN DEFECT: that original
    code's lateral tracer diffusion is not thickness weighted and leaks heat
    and salt where the layer thickness varies (5.3e-6 of the gross on the
    shared-core test fixture).
    """
    # Dispatch hardening (#1484 codex): this is a PUBLIC entrypoint, so a typo
    # must not fall through the "not in (none, real_freshwater)" test and
    # silently run the virtual-salt closure. The constructor validates too;
    # this is the direct-call path.
    _VALID_FW = ("none", "virtual_salt_flux", "real_freshwater")
    if config.freshwater_closure not in _VALID_FW:
        raise ValueError(
            f"freshwater_closure must be one of {_VALID_FW}, got "
            f"{config.freshwater_closure!r} (mpas_ocean_baroclinic_tendencies)")
    if not term_diagnostics and _outside_shared_core(z_coord, config) is None:
        return mpas_ocean_pe_tendencies(
            state, mesh, z_coord, config, freshwater=freshwater, physics_fn=physics_fn,
            surface_forcing=surface_forcing, sponge=sponge, halo_refresh=halo_refresh)
    return _mpas_tendencies_outside_core(
        state, mesh, z_coord, config, freshwater, physics_fn, surface_forcing, sponge,
        halo_refresh, term_diagnostics)


def _mpas_tendencies_outside_core(
    state: MPASOceanState,
    mesh,
    z_coord: OceanZStarCoordinate,
    config: MPASOceanConfig = MPASOceanConfig(),
    freshwater: FreshwaterForcing | None = None,
    physics_fn=None,
    surface_forcing=None,
    sponge=None,
    halo_refresh=None,
    term_diagnostics: bool = False,
) -> MPASOceanTendencies:
    """Original MPAS baroclinic tendencies (lanes outside the shared core).

    Parameters
    ----------
    state : MPASOceanState
    mesh : VoronoiMesh
    z_coord : OceanZStarCoordinate
    config : MPASOceanConfig
    freshwater : FreshwaterForcing or None
        Freshwater forcing. If None, no freshwater terms are applied.
    sponge : SpongeForcing, optional
        Sponge layer relaxation fields.
    halo_refresh : MPASOceanHaloRefresh, optional
        Distributed in-step halo refresh (stage-correctness lever): the
        biharmonic two-pass operators (B_h del4 / Smagorinsky / Leith on
        momentum, K_bih on tracers) consume 4 stencil hops — twice the
        ``halo_depth=2`` partition budget — so their intermediate
        Laplacians are refreshed mid-operator.  ``None`` (serial) is
        byte-identical.

    Returns
    -------
    MPASOceanTendencies
    """
    g = config.g
    rho_0 = config.rho_0

    u_3d = state.u.data          # (nEdges, nlev)
    T_3d = state.T.data          # (nCells, nlev)
    S_3d = state.S.data          # (nCells, nlev)
    eta = state.eta.data         # (nCells,)
    H_bathy = state.H_bathy.data  # (nCells,)
    mask = state.land_mask.data  # (nCells,)

    c1 = mesh.cellsOnEdge[0]  # (nEdges,)
    c2 = mesh.cellsOnEdge[1]  # (nEdges,)

    jacobian, h_k, rho_prime, p_prime = mpas_ocean_geometry_and_density(
        state, mesh, z_coord, config)

    # ---- Edge mask for land boundaries ----
    edge_mask = mask[c1] * mask[c2]  # 1 only if both cells are ocean

    # ---- Per-level edge mask for partial-cell step edges ----
    # On a step edge (one cell deeper than the other), the cell-level
    # ``edge_mask`` is 1 (both cells wet) but the deeper cell's lower
    # levels have no real water on the shallow neighbor's side.
    # ``gradient_edge_3d`` doesn't know that and computes ∇p' there
    # using the FILLED tracer values from the dry side — a non-physical
    # pressure gradient that drives a phantom du_dt at the bottom
    # partial cell on the deeper side, growing 1000×/step (root cause
    # of the seamount rest-state explosion).  Build a per-level mask
    # ``edge_mask_3d[edge, k] = 1`` only when ``k <= maxLevelEdgeBot``
    # and apply it to ``du_dt_full`` so tendencies below the shallower
    # neighbor's seafloor are exactly zero.  On legacy z-star (every
    # column full) ``maxLevelEdgeBot = nlev-1`` everywhere → the mask
    # is identically ``edge_mask[:, None]`` → bit-exact regression.
    if isinstance(z_coord, OceanPartialCellCoordinate):
        bot_e = compute_max_level_edge_bot(z_coord.bottom_level, mesh)
        nlev_loc = u_3d.shape[1]
        k_idx = jnp.arange(nlev_loc, dtype=bot_e.dtype)
        edge_mask_3d = (
            (k_idx[None, :] <= bot_e[:, None]).astype(u_3d.dtype)
            * edge_mask[:, None]
        )
    else:
        edge_mask_3d = jnp.broadcast_to(
            edge_mask[:, None], u_3d.shape,
        ).astype(u_3d.dtype)

    # ---- Depth-averaged velocity and perturbation ----
    # The baroclinic step must operate on PERTURBATION velocity
    # u' = u - u_bar to avoid double-counting with the barotropic
    # solver.  The barotropic solver handles the depth-mean Coriolis,
    # pressure gradient, and KE; the baroclinic step handles only the
    # vertical shear (perturbation) component.
    # (Matches latlon C-grid: ocean_pe_latlon_cgrid.py:256-266)
    # ---- Edge thickness on partial cells (P2 of MPAS realistic-geometry plan) ----
    # On a partial-cell coordinate, two distinct edge thicknesses are
    # needed (Petersen 2015 §3.4):
    #   * h_e_3d         — min-rule (MITgcm hFacZ): the flux-closure /
    #     metric thickness used by the depth-averaging weight, PV-flux
    #     normalization, vertical momentum advection cross-section, and
    #     bottom-drag layer thickness.
    #   * h_e_continuity — donor-cell upstream: the *advected* h in
    #     ``div(h u)`` for the continuity equation.  A centered average
    #     leaks thickness from below the seafloor through a step.
    # On the legacy z-star coordinate every column is a full cell, so
    # both reduce to the centered mean ``0.5*(h[c1]+h[c2])`` bit-exactly.
    if isinstance(z_coord, OceanPartialCellCoordinate):
        h_e_3d = min_cell_to_edge(h_k, mesh)
        h_e_continuity = donor_cell_to_edge(h_k, u_3d, mesh)
    else:
        h_e_3d = 0.5 * (h_k[c1] + h_k[c2])  # (nEdges, nlev)
        h_e_continuity = h_e_3d
    # Both ``H_e`` and ``u_bar`` numerator share the ``h_e_3d`` weight
    # on the level axis — fuse into one stacked column reduction.
    # NOTE (#517 item 1/5): NOT routed through the shared
    # depth_average_to_faces / column_depth helpers.  Splitting this
    # fused ``jnp.stack``+single-``jnp.sum`` into two separate reductions
    # changes XLA's fusion in the full MPAS step and drifts the seamount
    # centered-scheme transport at ~1e-10 (caught by
    # test_seamount_centered_stable_over_steps), so the fused form is
    # kept verbatim to stay byte-identical.  H_e additionally is reused
    # by F_slow_u below; u_bar floors the divisor at a bare 1e-10 ON TOP
    # of H_e's min_water_column_m floor (a divergent second floor).
    _u_pair = jnp.sum(jnp.stack([h_e_3d, u_3d * h_e_3d], axis=-1), axis=1)
    H_e = jnp.maximum(_u_pair[..., 0], config.min_water_column_m)
    u_bar = _u_pair[..., 1] / jnp.maximum(H_e, 1e-10)
    u_bar = u_bar * edge_mask  # (nEdges,)
    u_prime_3d = u_3d - u_bar[:, jnp.newaxis]  # (nEdges, nlev)

    # ---- Thickness flux and vertical velocity ----
    # Compute flux divergence BEFORE momentum tendencies because we need
    # w for vertical advection of momentum (issue #152).
    # Use ``h_e_continuity`` (donor-cell upstream) for the conservative
    # mass flux on partial cells; identical to ``h_e_3d`` on z-star.
    thickness_flux = u_3d * h_e_continuity * edge_mask[:, jnp.newaxis]  # (nEdges, nlev)
    div_flux = divergence_cell_3d(thickness_flux, mesh)  # (nCells, nlev)

    # Diagnose w from full-velocity flux divergence (matching latlon pattern:
    # ocean_pe_latlon_cgrid.py:302-305)
    w = diagnose_w_from_flux_div(
        div_flux, z_coord, thickness_weighted=True,
    )  # (nCells, nlev+1)

    # ---- Momentum tendencies (batched 3D) ----
    # Split-explicit Coriolis approach: the PV flux below uses ONLY
    # relative vorticity q = ζ/h (zero_f at line 454), NOT the full
    # PV (f+ζ)/h.  Planetary Coriolis f×u is applied SEPARATELY:
    #   - f×u_bar: online in the barotropic solver (Heun scheme)
    #   - f×u_prime: forward-backward Matsuno in step()
    # This is the standard split-explicit convention (matches POP,
    # MPAS-Ocean production).  F_slow_u therefore contains NO
    # planetary Coriolis — see comment at line ~643.
    #
    # NOTE: issue #160 tracks a potential future refactor to the
    # MOM6-style approach where full PV = (f+ζ)/h enters through
    # the PV flux and no separate Coriolis substep is needed.
    # That is NOT what is currently implemented.

    # Kinetic energy from TOTAL velocity.  Multiply by edge_mask first
    # (defense-in-depth per the ocean-modeling audit) so dry-edge u
    # contributions are zeroed out before squaring; suppresses spurious
    # coastal Kelvin-wave ringing if upstream code lets nonzero u into
    # a dry edge.  edge_mask is 0 or 1 → the multiplication is a no-op
    # on flat-bottom z-star where dry edges already carry u=0.
    ke = kinetic_energy_cell_3d(
        u_3d * edge_mask[:, jnp.newaxis], mesh,
    )  # (nCells, nlev)

    # PGF scheme dispatch — looked up early so the SMC03 / AHH08 paths
    # can split ``p'/rho_0`` out of the batched Bernoulli gradient.
    # Allowed values (see ``MPASOceanConfig.pgf_scheme`` docstring):
    #   "centered" : bare ``gradient_edge(p'/rho_0)`` (default; correct
    #                on z-star, has O(1 cm/s) shelf-break residual on
    #                partial cells).
    #   "adcroft"  : centered + Adcroft & Campin (2004) face-correction
    #                additive term (eliminates the partial-cell
    #                cancellation error to leading order).
    #   "smc03"    : Shchepetkin & McWilliams (2003) density-Jacobian
    #                PGF (per-column harmonic-slope ρ(z) reconstruction
    #                evaluated at a face-reference depth).
    #   "ahh08"    : Adcroft, Hallberg & Hill (2008) analytic finite-
    #                volume PGF.  Closed-form ``∫p dz`` per cell using
    #                the Wright EOS rational form; differences
    #                face-averaged pressures over the common wet face.
    #                Machine-zero rest state on partial cells regardless
    #                of step structure (the property SMC03 only achieves
    #                on linear ρ).
    pgf_scheme = getattr(config, "pgf_scheme", "adcroft")
    use_smc03 = (
        pgf_scheme == "smc03"
        and isinstance(z_coord, OceanPartialCellCoordinate)
    )
    use_ahh08 = (
        pgf_scheme == "ahh08"
        and isinstance(z_coord, OceanPartialCellCoordinate)
    )
    # ``"zero"`` is a diagnostic-only scheme that drops both ``p'/rho_0``
    # and any partial-cell correction from the momentum tendency.  Used
    # to test whether PGF is the energy injector for a given mode (per
    # §8f's monkey-patch experiment; now exposed as a production-style
    # config so the §8j-era PGF=0 test on audit-fixed runs can be
    # reproducible).  Should NEVER be set in production: removes the
    # restoring force that drives the entire baroclinic dynamics.
    use_zero_pgf = pgf_scheme == "zero"
    # AHH08 evaluates the Wright EOS analytically and is therefore tied
    # to the Wright EOS path.  Linear EOS users should stay on adcroft
    # / smc03 (the analytic integral simplifies trivially to a quadratic
    # but adds nothing — already linear-exact under SMC03).
    if use_ahh08 and getattr(config, "eos", "wright") != "wright":
        raise ValueError(
            f"pgf_scheme='ahh08' requires eos='wright'; got eos="
            f"{config.eos!r}.  Switch to a different PGF scheme or "
            f"the Wright EOS.",
        )

    # Bernoulli scalar.  Default = KE + p'/rho_0 so the centered/adcroft
    # paths get both the kinetic-energy gradient and the bare pressure
    # gradient in a single batched ``gradient_edge_3d`` call.  Under
    # SMC03 the pressure gradient is computed by a separate column-aware
    # operator (no longer a gradient-of-a-scalar), so we drop p'/rho_0
    # here and add it back as ``pgf_smc03 / rho_0`` after the batched
    # call.  ``ke`` and ``p_prime`` share shape ``(nCells, nlev)`` so
    # the downstream slicing/reshape is unaffected.
    if use_smc03 or use_ahh08 or use_zero_pgf:
        # AHH08 and SMC03 both compute the pressure gradient directly
        # (not as a gradient-of-a-scalar), so drop p'/rho_0 from the
        # Bernoulli scalar and add the scheme's PGF acceleration after
        # the batched gradient call.  ``"zero"`` drops it for the
        # different reason of producing zero PGF acceleration entirely
        # (diagnostic only).
        bernoulli = ke                      # (nCells, nlev)
    else:
        bernoulli = ke + p_prime / rho_0    # (nCells, nlev)

    # Pressure gradient + Bernoulli — when scalar tracer diffusion is on
    # (``K_h > 0``) we *also* need ``∇T`` and ``∇S`` for the harmonic
    # diffusion downstream.  All three gradients use the same
    # ``cellsOnEdge`` gather + finite-difference (the trailing axis
    # passes through passively), so concatenate ``bernoulli`` with the
    # ``(T, S)`` tracer pack along the trailing axis and run
    # ``gradient_edge_3d`` once on the thicker tensor.  Saves one
    # gradient call (1 ``cellsOnEdge`` gather + 1 ``dcEdge`` divide) per
    # RHS evaluation when ``K_h > 0`` — same passive trailing-axis
    # exploit as Loop 139 in the MPAS atmosphere PE.
    nlev_B = bernoulli.shape[-1]
    # ``_tracer_grad_flat_pre`` is needed both for the K_h Laplacian
    # *and* for the inner gradient of the K_bih biharmonic, so the
    # batched gradient must include the (T, S) channels when *either*
    # coefficient is non-zero.
    _need_tracer_grad = config.K_h > 0 or config.K_bih > 0
    if _need_tracer_grad:
        _tracer_flat_pre = jnp.stack([T_3d, S_3d], axis=-1).reshape(
            T_3d.shape[0], nlev_B * 2,
        )
        _btr_input = jnp.concatenate(
            [bernoulli, _tracer_flat_pre], axis=-1,
        )  # (nCells, nlev*(1 + n_tracers))
        _btr_grad = gradient_edge_3d(_btr_input, mesh)
        grad_B = _btr_grad[:, :nlev_B]
        _tracer_grad_flat_pre = _btr_grad[:, nlev_B:]
    else:
        grad_B = gradient_edge_3d(bernoulli, mesh)  # (nEdges, nlev)
        _tracer_grad_flat_pre = None

    # ---- Partial-cell PGF correction dispatch (P3 / P3c) ----
    # ``pgf_scheme`` is resolved above the Bernoulli build so the SMC03
    # path can drop ``p'/rho_0`` from the batched gradient.  Three
    # branches (matching that resolution; ``use_smc03`` already encodes
    # the partial-cell precondition):
    #
    #   "adcroft"  : add ``-g rho'_edge grad(depth)`` of the cut cells: with the
    #                trapezoid p' the exact partner of centred tracer fluxes,
    #                and no force at rest for a density linear in depth.
    #   "smc03"    : ``grad_B`` currently holds only ``∇KE`` (Bernoulli
    #                was rebuilt without p'/rho_0); add the SMC03
    #                column-aware density-Jacobian PGF acceleration
    #                ``pgf_smc03 / rho_0``.  Required for stability
    #                over real bathymetry (the Adcroft correction is a
    #                thin spike at partial-cell interfaces that drives
    #                a 2Δz vertical mode on ETOPO; SMC03's per-column
    #                ρ(z) reconstruction is smooth in z).  See
    #                ``docs/ocean/experiments/density_jacobian_pgf_mpas.md``.
    #   "centered" : no correction; ``grad_B`` already contains the
    #                bare ``∇(KE + p'/rho_0)``.
    if not isinstance(z_coord, OceanPartialCellCoordinate) and not use_zero_pgf:
        # z*: levels slope where the depth varies.  grad_z p' = grad_s p'
        # - g rho'_edge grad_s(depth), the partner of p' in
        # the discrete energy exchange (0 on a flat floor), for every scheme.
        grad_B = grad_B + (slope_pressure_gradient(
            rho_prime, H_bathy, z_coord, mask, mesh, config) / rho_0).astype(grad_B.dtype)
    elif pgf_scheme == "adcroft":
        grad_B = grad_B + (slope_pressure_gradient(
            rho_prime, H_bathy, z_coord, mask, mesh, config) / rho_0).astype(grad_B.dtype)
    elif use_smc03:
        pgf_smc03 = density_jacobian_pgf_smc03_mpas(
            rho_prime, z_coord.h_partial, z_coord.is_active, mesh, g,
        )                                       # (nEdges, nlev) [Pa/m]
        grad_B = grad_B + pgf_smc03 / rho_0     # acceleration [m/s^2]
    elif use_ahh08:
        # AHH08 needs T, S directly (not rho_prime) — the Wright EOS
        # is evaluated internally by the analytic integrator.  Pass
        # h_partial unconditionally; on z-star (no partial cells)
        # ``use_ahh08`` is False so we never reach this branch.
        from legoesm.ocean.dynamics.mpas_partial_cell_helpers import (
            density_jacobian_pgf_ahh08_mpas,
        )
        pgf_ahh08 = density_jacobian_pgf_ahh08_mpas(
            T_3d, S_3d, z_coord.h_partial, mesh, g,
        )                                       # (nEdges, nlev) [Pa/m]
        grad_B = grad_B + pgf_ahh08 / rho_0     # acceleration [m/s^2]
    elif pgf_scheme not in ("centered", "adcroft", "smc03", "ahh08", "zero"):
        raise ValueError(
            f"pgf_scheme={pgf_scheme!r} unsupported on MPAS "
            f"(allowed: 'centered', 'adcroft', 'smc03', 'ahh08', 'zero')",
        )

    pv_flux = mpas_ocean_pv_flux(u_3d, h_k, h_e_3d, z_coord, mesh, config)

    # NEMO nn_ahm_ijk_t=-30 viscosity (coefficients attached to the coordinate
    # by the driver, fmask/shlat folded into ahmf): the file IS the Laplacian.
    _nemo_ahmt = getattr(z_coord, "nemo_ldf_ahmt", None)
    if _nemo_ahmt is not None and (config.A_h != 0.0 or config.B_h != 0.0):
        raise ValueError(
            "the coordinate carries NEMO eddy_viscosity_3D coefficients; "
            f"A_h and B_h must be 0 (got A_h={config.A_h!r}, B_h={config.B_h!r}).")
    visc = mpas_ocean_momentum_viscosity(u_3d, mesh, config, halo_refresh)
    if _nemo_ahmt is not None:
        _h_vtx = nemo_vertex_thickness_3d(h_k, z_coord.is_active, z_coord.dz_ref, mesh)
        visc = nemo_ldf_lap_e3_voronoi_3d(
            u_3d, mesh, _nemo_ahmt, z_coord.nemo_ldf_ahmf, h_k, h_e_3d, _h_vtx,
            edge_mask_3d) + visc

    # Vertical advection of perturbation momentum (#171 Level-1).
    _vms = getattr(config, "vertical_momentum_scheme", "upwind_perturbation")
    w_e = 0.5 * (w[c1] + w[c2])  # (nEdges, nlev+1); also a term diagnostic
    if _vms == "upwind_perturbation":
        vert_adv_u = flux_form_vertical_momentum_advection(
            u_prime_3d, w_e, h_e_3d,
        )
        # upwind minus centred = a diffusive momentum flux: friction
        friction = visc + vert_adv_u - flux_form_vertical_momentum_advection_centered(
            u_prime_3d, w_e, h_e_3d)
    elif _vms == "nemo_advective":
        # NEMO dynzad: 2-cell mean of areaCell*w at the edge, normalised by the
        # 2-cell mean area (the edge's e1e2u analogue), full velocity.
        _aw = mesh.areaCell[:, jnp.newaxis] * w
        vert_adv_u = nemo_advective_vertical_momentum_advection(
            u_3d, 0.5 * (_aw[c1] + _aw[c2]), h_e_3d,
            (0.5 * (mesh.areaCell[c1] + mesh.areaCell[c2]))[:, jnp.newaxis],
            face_active=edge_mask_3d,
        )
        friction = visc
    else:
        raise ValueError(
            f"MPASOceanConfig.vertical_momentum_scheme={_vms!r}: expected "
            "'upwind_perturbation' or 'nemo_advective'")

    # Full nonlinear momentum tendency.  Use the per-level edge mask
    # (zero below the shallower neighbor's seafloor on partial cells)
    # so spurious ∇p' from dry-cell-filled tracers can't drive a
    # phantom tendency at the bottom partial cell of the deeper column.
    du_dt_full = (-grad_B + pv_flux + visc + vert_adv_u) * edge_mask_3d
    du_dt_before_drag = du_dt_full

    # Bottom drag on full velocity (not perturbation) — the ocean floor
    # sees the total flow.  Applied before F_slow_u computation so the
    # depth-averaged drag enters the barotropic solver via slow forcing.
    # r is in [m/s]: du/dt = -r * u / dz_bottom  (resolution-independent stress).
    #
    # On partial-cell coordinates the ocean floor sits at the per-edge
    # bottom level ``maxLevelEdgeBot = min(bot[c1], bot[c2])``, which
    # generally differs from ``nlev-1``.  Applying drag at level
    # ``nlev-1`` unconditionally silently skips drag on every edge
    # whose true bottom is shallower (h_e at nlev-1 is 0 there → the
    # 1e-10 floor masks the divide and the drag tendency is ~0). P3.5
    # of the realistic-geometry plan: scatter the drag to each edge's
    # actual bottom level via a one-hot expansion.
    # Bottom drag is always applied explicitly here so that its
    # depth-mean enters F_slow_u (the barotropic forcing).  The
    # implicit vertical path in step() does NOT double-count —
    # it handles only vertical viscosity/diffusivity, not drag.
    _drag_scheme = validate_bottom_drag_scheme(
        str(getattr(config, "bottom_drag_scheme", "legacy")))
    if config.bottom_drag_r > 0 or _drag_scheme != "legacy":
        H_BBL = config.bottom_drag_bbl_thickness
        # Quadratic-with-floor drag (MOM6 DRAG_BG_VEL).  When
        # ``bottom_drag_bg_velocity > 0``, the effective drag coefficient
        # scales with velocity: ``r_eff = (r/u_bg) * sqrt(u² + u_bg²)``.
        # Recovers linear ``r`` at |u|→0, quadratic ``Cd·|u|`` at high
        # speed.  u_bg=0 → bit-exact legacy linear drag.
        _u_bg = float(config.bottom_drag_bg_velocity)
        if _drag_scheme != "legacy":
            # NEMO zdfdrg drag law (np_non_lin / np_loglayer) on the Voronoi
            # mesh, with NEMO's exact operator placement: rCdU is evaluated
            # PER CELL (t-point analogue) from that cell's own bottom speed
            # and bottom thickness — |U|² = 2·KE (Ringler discrete kinetic
            # energy, the Voronoi analogue of the t-point 2-component
            # average) and h = the cell's bottom thickness (e3t(mbkt)) —
            # and the resulting coefficient is THEN 2-point averaged to the
            # edge over cellsOnEdge (NEMO dynzdf's rCdU face average).
            # Averaging the inputs instead would not commute with the
            # nonlinear Cd(h)·√(s²+ke0) on slopes (codex r1 #3).
            if isinstance(z_coord, OceanPartialCellCoordinate):
                _bot_c = jnp.maximum(z_coord.bottom_level, 0)[:, jnp.newaxis]
                _ke_bot = jnp.take_along_axis(ke, _bot_c, axis=1)[:, 0]
                _h_bot_c = jnp.take_along_axis(h_k, _bot_c, axis=1)[:, 0]
            else:
                _ke_bot = ke[:, -1]
                _h_bot_c = h_k[:, -1]
            _r_cell = nemo_drag_r_from_speed_sq(
                2.0 * _ke_bot, _h_bot_c,
                scheme=_drag_scheme,
                cd0=float(config.bottom_drag_cd0),
                cd_max=float(config.bottom_drag_cdmax),
                z0=float(config.bottom_drag_z0),
                ke0=float(config.bottom_drag_ke0),
                uc0=float(config.bottom_drag_uc0),
                von_karman=constants.kappa_von_karman,
            )
            _c1 = mesh.cellsOnEdge[0]
            _c2 = mesh.cellsOnEdge[1]
            _r_eff = (0.5 * (_r_cell[_c1] + _r_cell[_c2])
                      )[:, jnp.newaxis]  # (nEdges, 1) — broadcasts over levels
        elif _u_bg > 0.0:
            _Cd_eq = config.bottom_drag_r / _u_bg
            # Compute per-edge, per-level effective r from the speed at
            # each level (the drag sees the FULL velocity, not just bottom).
            _speed_sq = u_3d ** 2  # edge-normal component squared
            _r_eff = _Cd_eq * jnp.sqrt(_speed_sq + _u_bg ** 2)  # (nEdges, nlev)
        else:
            _r_eff = config.bottom_drag_r  # scalar, legacy linear

        if H_BBL > 0:
            # Distributed BBL drag (Killworth & Edwards 1999, MOM6
            # ``BBL_thick_min``): spread drag over a fixed Ekman thickness
            # near the seafloor instead of applying ``r·u/h_partial_bot``
            # to a single (possibly very thin) partial cell.  Required
            # on partial-cell coordinates with realistic bathymetry —
            # the thinnest ETOPO+ico4 partial-cell bottom is 0.28 m, so
            # the legacy ``r·dt/h_bot`` ratio reaches 2 at ``r=1.1e-3``,
            # ``dt=500`` and the explicit drag sign-reverses ``u`` (per
            # the 2026-05-03 diagnostic).  Bounds per-cell drag by
            # ``r·u/H_BBL``.  Grid-agnostic helper shared with lat-lon
            # C-grid PE.  Multiply by ``edge_mask`` to zero dry edges.
            #
            # For quadratic drag (_r_eff is per-edge-level), we inline
            # the BBL computation instead of calling the scalar-r helper.
            if isinstance(_r_eff, jnp.ndarray) and _r_eff.ndim >= 2:
                # Per-level r_eff — inline the BBL overlap computation
                z_half = jnp.concatenate(
                    [jnp.zeros((h_e_3d.shape[0], 1), dtype=h_e_3d.dtype),
                     -jnp.cumsum(h_e_3d, axis=-1)], axis=-1)
                z_top = z_half[:, :-1]; z_bot = z_half[:, 1:]
                z_seafloor = z_half[:, -1:]; bbl_top = z_seafloor + H_BBL
                overlap = jnp.maximum(0.0,
                    jnp.minimum(z_top, bbl_top) - jnp.maximum(z_bot, z_seafloor))
                h_safe_bbl = jnp.maximum(h_e_3d, 1e-10)
                drag_3d = -_r_eff * u_3d * overlap / (h_safe_bbl * H_BBL)
            else:
                drag_3d = bbl_distributed_drag_face_column(
                    u_3d, h_e_3d, _r_eff, H_BBL,
                )
            du_dt_full = du_dt_full + drag_3d * edge_mask[:, jnp.newaxis]
        elif isinstance(z_coord, OceanPartialCellCoordinate):
            # Legacy single-cell drag at maxLevelEdgeBot.
            # WARNING: CFL-violates at thin partial cells (see
            # docs/ocean/experiments/density_jacobian_pgf_mpas.md §8a).
            # Prefer ``bottom_drag_bbl_thickness > 0`` on real bathymetry.
            bot_e = compute_max_level_edge_bot(z_coord.bottom_level, mesh)
            # Edges with at least one dry neighbor have bot_e < 0 (since
            # dry cells have bottom_level = -1); mask via valid_edge below.
            bot_e_safe = jnp.maximum(bot_e, 0)
            nlev_u = u_3d.shape[1]
            is_bot = (
                jnp.arange(nlev_u, dtype=bot_e.dtype)[None, :]
                == bot_e_safe[:, None]
            )  # (nEdges, nlev) bool, exactly one True per edge
            valid_edge = (bot_e >= 0) & (edge_mask > 0.5)
            valid_edge_dt = valid_edge.astype(u_3d.dtype)
            h_at_bot = jnp.sum(
                jnp.where(is_bot, h_e_3d, 0.0), axis=1,
            )
            u_at_bot = jnp.sum(
                jnp.where(is_bot, u_3d, 0.0), axis=1,
            )
            dz_bot_e = jnp.maximum(h_at_bot, 1.0e-10)
            # For quadratic drag, compute r_eff at the bottom level
            if isinstance(_r_eff, jnp.ndarray) and _r_eff.ndim >= 2:
                _r_at_bot = jnp.sum(jnp.where(is_bot, _r_eff, 0.0), axis=1)
            else:
                _r_at_bot = _r_eff
            drag_at_bot = (
                -_r_at_bot * u_at_bot / dz_bot_e * valid_edge_dt
            )
            du_dt_full = du_dt_full + (
                drag_at_bot[:, None] * is_bot.astype(du_dt_full.dtype)
            )
        else:
            # Legacy z-star: every column has a full bottom cell at nlev-1.
            dz_bot_e = jnp.maximum(h_e_3d[:, -1], 1e-10)
            if isinstance(_r_eff, jnp.ndarray) and _r_eff.ndim >= 2:
                _r_bot = _r_eff[:, -1]
            else:
                _r_bot = _r_eff
            du_dt_full = du_dt_full.at[:, -1].add(
                -_r_bot * u_3d[:, -1] / dz_bot_e * edge_mask)

    # Depth-mean → slow forcing for barotropic solver.
    # du_dt_full now carries only (PGF + relative-vorticity PV flux +
    # viscosity + vertical-advection + bottom-drag), NO planetary
    # Coriolis. So F_slow_u passed to the barotropic solver contains no
    # planetary Coriolis either, and the barotropic substep applies
    # evolving f·v_t(u_bar) online.
    friction = friction * edge_mask_3d + (du_dt_full - du_dt_before_drag)
    F_slow_u = jnp.sum(du_dt_full * h_e_3d, axis=1) / jnp.maximum(H_e, 1e-10)
    F_slow_u = F_slow_u * edge_mask  # (nEdges,)

    # Baroclinic perturbation = full minus depth-mean. Planetary Coriolis
    # on this perturbation is applied via forward-backward Matsuno in the
    # step() function (see _forward_backward_coriolis_mpas_3d).
    du_dt_3d = (du_dt_full - F_slow_u[:, jnp.newaxis]) * edge_mask_3d

    # ---- Tracer tendencies (diffusion + physics only) ----
    # Horizontal AND vertical tracer advection are handled in the step()
    # function using barotropic-averaged transport (Hallberg 1997, #102, #145).
    # This matches the latlon C-grid pattern (ocean_pe_latlon_cgrid.py).
    #
    # Stack T and S along a trailing axis and fold it into the level dim
    # so the halo-issuing operators (gradient_edge_3d, divergence_cell_3d,
    # bilaplacian_cell_3d) run ONCE on the thicker (nCells, nlev*2)
    # field instead of being called twice per timestep — eliminates the
    # per-tracer kernel duplication.  Vertical diffusion stays per-tracer
    # because ``_vertical_diffusion`` hard-codes the vertical axis at -1.
    tracer_stack = jnp.stack([T_3d, S_3d], axis=-1)  # (nCells, nlev, 2)
    nCells_t, nlev_t, n_tracers = tracer_stack.shape

    # Horizontal tracer diffusion: K_h * lap(T,S) per layer.  edge_mask is
    # (nEdges,) and broadcasts across the trailing axis via [:, None].
    # ``_tracer_grad_flat_pre`` was computed alongside ``grad_B`` via the
    # batched gradient block above (Loop 148) — reuse it here so we
    # don't issue a redundant ``gradient_edge_3d`` on the same input.
    #
    # When BOTH K_h and K_bih are active, the K_h Laplacian
    # ``div(grad*edge_mask)`` is identical to the *inner* (raw)
    # Laplacian of the biharmonic ``bilaplacian_cell_3d`` (which is
    # defined as ``laplacian_cell_3d(laplacian_cell_3d(f, mask=mask),
    # mask=mask)`` — its inner step computes ``div(grad(f)*edge_mask)
    # * cell_mask``).  Inline the bilaplacian and share the inner
    # ``div(grad*edge_mask)`` with K_h's Laplacian — saves one
    # ``divergence_cell_3d`` call (1 ``edgesOnCell`` gather + reduce)
    # per RHS evaluation when both coefficients are active.  Same
    # Loop 135 exploit as the latlon ocean K_h+K_bih sharing.
    _inner_lap_div: jnp.ndarray | None = None
    if config.K_h > 0 or config.K_bih > 0:
        # Use per-level edge mask on partial cells: zero the tracer
        # gradient at levels below the shallower neighbor's seafloor.
        # Without this, the gradient sees T_active vs T=0 (inactive
        # levels are zero-filled) and injects a massive spurious flux
        # into thin partial cells at step edges.
        # ``_tracer_grad_flat_pre`` is (nEdges, nlev*n_tracers) with
        # interleaved layout [gradT_0, gradS_0, gradT_1, gradS_1, ...].
        # Repeat mask per-level to match: [mask_0, mask_0, mask_1, mask_1, ...].
        _tracer_edge_mask = jnp.repeat(edge_mask_3d, n_tracers, axis=1)  # (nEdges, nlev*2)
        # Fluxes between layers of the step's thickness: what leaves one cell
        # enters the next, also where one is cut (0.05 W/m2 leaked before).
        h_tr = jnp.repeat(h_k, n_tracers, axis=1)
        _tracer_edge_mask = _tracer_edge_mask * jnp.repeat(h_e_3d, n_tracers, axis=1)
        grad_flat = _tracer_grad_flat_pre * _tracer_edge_mask
        _inner_lap_div = divergence_cell_3d(grad_flat, mesh) / jnp.where(h_tr > 0.0, h_tr, 1.0)
    if config.K_h > 0:
        div_stack = _inner_lap_div.reshape(nCells_t, nlev_t, n_tracers)
        diff_stack = config.K_h * div_stack
    else:
        diff_stack = jnp.zeros_like(tracer_stack)

    # Biharmonic tracer diffusion: -K_bih * bilap(T,S).  Same sign convention
    # as the latlon ``bilaplacian_cgrid`` wiring: ``bilaplacian_cell_3d``
    # returns ∇²(∇²f), so the physical dissipation sign is applied at the
    # call site.  The ``mask`` kwarg zeros gradients at coastlines and the
    # intermediate Laplacian on land on both passes.
    if config.K_bih > 0:
        # Inline the bilaplacian: inner = ``div(grad*edge_mask_3d) *
        # cell_mask`` (already partially computed above as
        # ``_inner_lap_div``); outer = ``laplacian_cell_3d(inner,
        # mask=mask)``.
        inner_lap_masked = _inner_lap_div * mask[:, jnp.newaxis]
        # [stage-halo T2] the bilaplacian's inner div(grad) already
        # consumed 2 hops; the outer grad->div pair needs a fresh ring
        # (the K_h branch's use of _inner_lap_div is a FINAL tendency —
        # no further hops — so only this copy is refreshed).
        if halo_refresh is not None:
            (inner_lap_masked,) = halo_refresh.cells(inner_lap_masked)
        outer_grad = gradient_edge_3d(inner_lap_masked, mesh) * _tracer_edge_mask
        outer_div = divergence_cell_3d(outer_grad, mesh) / jnp.where(h_tr > 0.0, h_tr, 1.0)
        diff_stack = diff_stack - config.K_bih * outer_div.reshape(nCells_t, nlev_t, n_tracers)

    # Mask land cells (mask broadcasts via [..., None, None] over level + tracer)
    diff_stack = diff_stack * mask[:, jnp.newaxis, jnp.newaxis]
    dT_dt_3d = diff_stack[..., 0]
    dS_dt_3d = diff_stack[..., 1]

    # ---- Vertical mixing ----
    # When ``implicit_vertical_mixing`` is enabled (default), vertical
    # viscosity/diffusivity is applied as a backward-Euler implicit solve
    # in ``step()`` (unconditionally stable).  The explicit tendency here
    # is skipped.  The legacy explicit path is kept for back-compat when
    # the flag is False.
    mixing = (dT_dt_3d, dS_dt_3d) if config.K_h > 0 or config.K_bih > 0 else None
    if not config.implicit_vertical_mixing:
        dz_half = z_coord.dz_half_ref  # (nlev-1,)
        dz = z_coord.dz_ref  # (nlev,)

        # Vertical viscosity on perturbation velocity: d/dz(A_v * du'/dz)
        # Mask by edge_mask_3d to zero sub-seafloor levels on partial cells.
        # Without this, the diffusion operator sees the full dz_ref*J metric
        # (nonzero at all levels) and injects momentum below the seafloor at
        # step edges, creating a positive feedback that drives SSH blow-up
        # when A_v is large (e.g., KPP-produced viscosity).
        vdiff_u = _vertical_diffusion(
            u_prime_3d, dz_half, dz, jacobian=jacobian, coeff=config.A_v,
            is_edge=True, mesh=mesh,
        ) * edge_mask_3d
        du_dt_3d = du_dt_3d + vdiff_u
        friction = friction + vdiff_u

        # Vertical tracer diffusion (per-tracer; axis -1 of the input is nlev,
        # so vmap over the trailing tracer axis to get one batched kernel).
        def _vdiff(q):
            return _vertical_diffusion(
                q, dz_half, dz, jacobian=jacobian, coeff=config.K_v,
                is_edge=False, mesh=mesh,
            )

        vdiff_stack = jax.vmap(_vdiff, in_axes=-1, out_axes=-1)(tracer_stack)
        vdiff_stack = vdiff_stack * mask[:, jnp.newaxis, jnp.newaxis]
        dT_dt_3d = dT_dt_3d + vdiff_stack[..., 0]
        dS_dt_3d = dS_dt_3d + vdiff_stack[..., 1]
        mixing = (dT_dt_3d, dS_dt_3d)

    # ---- Physics (surface forcing, bottom drag, etc.) ----
    if physics_fn is not None:
        phys = physics_fn(_state_for_physics(state, config), mesh, z_coord, surface_forcing)
        # Mask physics du_dt by edge_mask_3d: KPP (and any future physics
        # producing edge tendencies) uses dz_ref*J_edge as its vertical
        # metric, which is nonzero at ALL levels including below the
        # shallower neighbor's seafloor on partial cells.  Without this
        # mask, the diffusion leaks momentum into sub-seafloor levels at
        # step edges.  That leaked momentum is not removed by any
        # subsequent masking (Coriolis and reconciliation use 2D
        # edge_mask only), accumulates exponentially via the KPP
        # diffusion feedback (sub-seafloor u creates gradients that
        # feed the next step's diffusion), and ultimately drives the
        # SSH explosion observed when KPP is activated on ETOPO.
        du_dt_3d = du_dt_3d + phys.du_dt.data * edge_mask_3d
        if phys.du_dt_friction is not None:
            friction = friction + phys.du_dt_friction.data * edge_mask_3d
        dT_dt_3d = dT_dt_3d + phys.dT_dt.data
        dS_dt_3d = dS_dt_3d + phys.dS_dt.data
        mixing = add_shares(mixing, (phys.dT_mixing, phys.dS_mixing))

    # ---- Free surface tendency ----
    # deta/dt = -sum_k div(u_k * h_e_k)
    deta_dt = -jnp.sum(div_flux, axis=1) * mask  # (nCells,)

    # ---- Freshwater forcing ----
    # Note: freshwater_eta_tendency is NOT applied to deta_dt here because
    # deta_dt is not used for state update — the barotropic solver handles
    # the free-surface equation (including freshwater via F_slow_eta passed
    # from ocean_model_mpas.py:step()).  Only the virtual salt flux is
    # applied here as a tracer tendency.
    # `real_freshwater`: skip ONLY the virtual-salt block.  The eta/volume
    # channel (F_slow_eta in ocean_model_mpas.step) already carries the
    # freshwater, and the z-star tracer step conserves h*S while the column
    # stretches, so a VSF on top is a spurious salt source NEMO does not
    # have.  The genuine surface_forcing.salt_flux pathway is untouched.
    dT_dt_3d, dS_dt_3d = mpas_ocean_freshwater_salt_sources(
        dT_dt_3d, dS_dt_3d, T_3d, S_3d, h_k, mask, mesh, config, freshwater,
        surface_forcing, halo_refresh)

    # ---- Sponge layer relaxation ----
    # Cast sponge arrays to state dtype to prevent float64 promotion when
    # the precision policy stores state in float32 (crashes barotropic scan).
    if sponge is not None:
        if getattr(sponge, "visc2", None) is not None:
            raise ValueError("SpongeForcing.visc2 (sponge viscosity) is applied by the lat-lon om4p25 "
                             "lateral friction only; the MPAS ocean does not apply it")
        dT_dt_3d, dS_dt_3d = apply_sponge_tracer_relaxation(
            dT_dt_3d, dS_dt_3d, T_3d, S_3d, sponge, mask=mask,
            expand_gamma_axis=-1,
        )
        # Edge velocity sponge (if reference velocity provided).
        # EXT-N1 guard (mirrors ocean_pe_latlon_cgrid._bc_sponge_relaxation):
        # a full-rank (per-cell, z-varying) gamma supports TRACER relaxation
        # only.  The momentum sponge below averages gamma to edges and then
        # broadcasts over the vertical with ``gamma_edge[:, None]``; a
        # ``(nCells, nlev)`` gamma would silently broadcast to
        # ``(nEdges, nlev, nlev)`` (a wrong-shaped momentum increment) instead.
        # Static shapes ⇒ trace-time error, never a silently wrong broadcast.
        if sponge.u_ref is not None:
            if sponge.gamma.ndim == T_3d.ndim:
                raise ValueError(
                    "3-D (full-rank per-cell) SpongeForcing.gamma supports "
                    "tracer relaxation only; u_ref requires a 1-D "
                    "(nCells,) horizontal gamma (the MPAS momentum sponge "
                    "averages gamma to edges and broadcasts over the "
                    "vertical).")
            _dt = T_3d.dtype
            gamma_edge = 0.5 * (sponge.gamma.astype(_dt)[c1] + sponge.gamma.astype(_dt)[c2])
            gamma_edge_3d = gamma_edge[:, jnp.newaxis]
            du_dt_3d = du_dt_3d + gamma_edge_3d * (sponge.u_ref.astype(_dt) - u_3d) * edge_mask[:, jnp.newaxis]

    if term_diagnostics:
        # Debug-only: the momentum tendency split by operator (masked as in
        # du_dt_full). Static Python flag, so the production trace is untouched.
        return MPASOceanTendencies(
            du_dt=Field(data=du_dt_3d, name="du_dt",
                        dims=("nEdges", "nlev"), units="m/s²"),
            dT_dt=Field(data=dT_dt_3d, name="dT_dt",
                        dims=("nCells", "nlev"), units="degC/s"),
            dS_dt=Field(data=dS_dt_3d, name="dS_dt",
                        dims=("nCells", "nlev"), units="PSU/s"),
            deta_dt=Field(data=deta_dt, name="deta_dt",
                          dims=("nCells",), units="m/s"),
            F_slow_u=Field(data=F_slow_u, name="F_slow_u",
                           dims=("nEdges",), units="m/s²"),
        ), {"grad_B": -grad_B * edge_mask_3d, "pv_flux": pv_flux * edge_mask_3d,
            "visc": visc * edge_mask_3d, "vert_adv_u": vert_adv_u * edge_mask_3d,
            "du_dt_full": du_dt_full, "w_e": w_e, "h_e_3d": h_e_3d}
    return MPASOceanTendencies(
        du_dt=Field(data=du_dt_3d, name="du_dt",
                    dims=("nEdges", "nlev"), units="m/s²"),
        dT_dt=Field(data=dT_dt_3d, name="dT_dt",
                    dims=("nCells", "nlev"), units="degC/s"),
        dS_dt=Field(data=dS_dt_3d, name="dS_dt",
                    dims=("nCells", "nlev"), units="PSU/s"),
        deta_dt=Field(data=deta_dt, name="deta_dt",
                      dims=("nCells",), units="m/s"),
        F_slow_u=Field(data=F_slow_u, name="F_slow_u",
                       dims=("nEdges",), units="m/s²"),
        du_dt_friction=Field(data=friction, name="du_dt_friction",
                             dims=("nEdges", "nlev"), units="m/s²"),
        du_dt_pressure=Field(data=(gradient_edge_3d(ke, mesh) - grad_B) * edge_mask_3d, name="du_dt_pressure",
                             dims=("nEdges", "nlev"), units="m/s²"),
        dT_mixing=None if mixing is None else mixing[0],
        dS_mixing=None if mixing is None else mixing[1],
    )




def mpas_ocean_freshwater_salt_sources(dT_dt_3d, dS_dt_3d, T_3d, S_3d, h_k, mask, mesh,
                                       config, freshwater=None, surface_forcing=None,
                                       halo_refresh=None):
    """Virtual-salt freshwater closure (+ its temperature twin) and the real
    surface salt-mass flux of the MPAS ocean tendency (pure move from
    :func:`mpas_ocean_baroclinic_tendencies`).  Returns ``(dT_dt_3d, dS_dt_3d)``."""
    if (freshwater is not None
            and config.freshwater_closure not in ("none", "real_freshwater")):
        # When ``normalize_freshwater`` is on, remove the global area-mean of the
        # net freshwater flux so the virtual-salt closure conserves GLOBAL SALT
        # (the same correction the free-surface eta path applies for volume in
        # ocean_model_mpas.step) -- without it an unbalanced ∮(P-E+R) drifts the
        # mean salinity even though volume is conserved.
        #
        # FAIL-FAST under multi-rank MPAS (codex round-2 #1/#2, round-3 placement):
        # the salt freshwater normalization below AND the sibling eta
        # normalization (ocean_model_mpas.step) are rank-local area-means with NO
        # owned-cell mask, so an MPI Voronoi run would silently halo-double-count
        # and apply inconsistent volume vs salt corrections.  Guard the SINGLE
        # reduction SOURCE here (the public ``MPASOceanModel.tendencies`` entry,
        # which ``_step_impl`` also routes through first) so a DIRECT tendency
        # call is refused too — not just a full step.  ``is_multi_process()``
        # alone misses the layout-less Voronoi MPI path, so also check
        # ``mpi_world_size()`` (the established MPAS fail-fast predicate).  Inert
        # single-rank.  Remove when owned-mask plumbing lands on both paths
        # (the freshwater helper already exposes ``owned_mask`` +
        # ``global_sum_if_distributed``).
        # Owned-cell mask from the refresh context (MPI layout or SPMD lane):
        # with it the freshwater normalization means are owned-masked and
        # globally reduced inside the freshwater helpers, so the multi-rank
        # refusal below applies only to the legacy un-threaded path.
        _hr_owned = getattr(halo_refresh, "owned_mask_cells", None)
        if bool(getattr(config, "normalize_freshwater", False)) and _hr_owned is None:
            import jax as _jax

            from legoesm.parallel.reductions import (
                is_multi_process, mpi_world_size,
            )
            # jax.process_count() covers the jax.distributed multi-controller
            # mode explicitly: is_multi_process() is deliberately mpi4jax-only
            # (reduction routing), but this is a REFUSAL guard — any
            # multi-process shape must trip it until owned-mask plumbing
            # lands (codex round-4).
            if (is_multi_process() or mpi_world_size() > 1
                    or _jax.process_count() > 1):
                raise NotImplementedError(
                    "normalize_freshwater=True under multi-rank MPAS is not yet "
                    "supported: the top-layer-salt and eta freshwater means are "
                    "rank-local (no owned-cell mask), so an MPI Voronoi run would "
                    "silently apply halo-double-counted and inconsistent volume "
                    "vs salt corrections.  Run single-rank, or set "
                    "normalize_freshwater=False, until owned-mask plumbing lands "
                    "on both paths."
                )
        # NEMO-style runoff depth spreading (sbcrnf rn_dep_max): the runoff
        # channel dilutes the top `_spread_arg` metres — a FLAT scalar
        # (runoff_depth_spread_m) OR the PER-CELL ln_rnf_depth_ini map
        # (runoff_depth_spread_map: small Arctic/Siberian rivers stay
        # near-surface for more shelf freshening).  Other channels stay at
        # the top cell; column-integral conservation unchanged.  Grid-agnostic
        # helper: the MPAS state is the flattened (nCells,) / (nCells, nlev)
        # analogue of the C-grid's per-column arrays.  Static config gate ->
        # legacy top-cell path stays untraced/bit-exact when neither is set.
        _spread_arg = resolve_runoff_spread_arg(config)
        # Salinity entering the virtual-salt closure (mirrors the lat-lon
        # C-grid gate): "s_ref" = fixed scalar (legacy, bit-identical);
        # "local" = the LOCAL top-cell (Now) salinity, NEMO's tra_sbc
        # convention (sfx = emp * sss).  Static config value; unknown
        # selections raise (dispatch hardening).
        _fw_sal = getattr(config, "freshwater_salinity", "s_ref")
        if _fw_sal == "local":
            if bool(getattr(config, "normalize_freshwater", False)):
                # Same incompatibility as the lat-lon _validate_config raise:
                # the zero-mean correction times a varying S_local leaves a
                # nonzero ∫S_local·F' dA global salt tendency (codex HIGH).
                raise ValueError(
                    "freshwater_salinity='local' is incompatible with "
                    "normalize_freshwater=True (global-salt covariance "
                    "residual); use s_ref with normalization, or local "
                    "without it.")
            _S_fw = S_3d[:, 0].astype(dS_dt_3d.dtype)
        elif _fw_sal == "s_ref":
            _S_fw = config.S_ref
        else:
            raise ValueError(
                f"freshwater_salinity must be 's_ref' or 'local', "
                f"got {_fw_sal!r}")
        if _spread_arg is not None:
            dS_fw_3d = runoff_spread_virtual_salt_tendency_3d(
                freshwater, _S_fw, h_k, config.rho_0, mask,
                runoff_spread_m=_spread_arg, area=mesh.areaCell,
                normalize=bool(getattr(config, "normalize_freshwater", False)),
                owned_mask=_hr_owned,
            )
            dS_dt_3d = dS_dt_3d + (dS_fw_3d * mask[:, None]).astype(
                dS_dt_3d.dtype)
        else:
            dS_dt_3d = apply_freshwater_virtual_salt_top(
                dS_dt_3d, freshwater, _S_fw, h_k[:, 0], config.rho_0, mask,
                area=mesh.areaCell,
                normalize=bool(getattr(config, "normalize_freshwater", False)),
                owned_mask=_hr_owned,
            )
        # Temperature twin (2026-09-05; shared helper, see the lat-lon core):
        # the surface heat flux carries the rain/evap/restoring heat content,
        # so the same water must dilute temperature (NEMO trasbc emp*sst).
        _dT_twin = virtual_closure_temperature_twin(
            freshwater, T_3d[:, 0], h_k[:, 0], config.rho_0, mask)
        dT_dt_3d = dT_dt_3d.at[:, 0].add(_dT_twin.astype(dT_dt_3d.dtype))

    # ---- Real salt-mass flux (e.g. sea-ice brine rejection) ----
    # A top-layer salinity SOURCE distinct from the freshwater virtual-salt
    # dilution above: dS/dt = salt_flux*1e3/(rho_0*h_top).  Applied HERE (not in
    # physics_fn) so it shares the SAME canonical floored top-layer thickness
    # ``h_k[:, 0]`` the tracer update integrates mass against — so the injected
    # salt MASS equals salt_flux even on shallow/floored partial-top cells, and
    # it matches the freshwater virtual-salt scaling exactly.
    _sf_salt = getattr(surface_forcing, "salt_flux", None) if surface_forcing else None
    if _sf_salt is not None:
        # Gate by surface-forcing scheme (fail closed).  ``surface_forcing`` is a
        # multi-consumer struct (KPP also reads it for buoyancy); the real salt-
        # mass SOURCE is only the coupler-driven path, so apply it ONLY under
        # ``scheme="external"`` (two-way coupling) or ``"none"`` (the bare
        # surface_forcing pass-through, e.g. OMIP).  Under prescribed/restoring/
        # combined the ocean has its own surface forcing, so a passed salt_flux
        # is a misconfiguration — raise rather than silently corrupt salinity.
        _phys = getattr(config, "physics", None)
        _sf_scheme = (
            getattr(_phys.surface_forcing, "scheme", "none")
            if _phys is not None and getattr(_phys, "surface_forcing", None) is not None
            else "none"
        )
        if _sf_scheme not in ("none", "external"):
            raise ValueError(
                f"surface_forcing.salt_flux supplied under surface_forcing "
                f"scheme {_sf_scheme!r}: the real salt-mass source is only "
                f"consumed under the coupler-driven 'external' (or 'none') "
                f"scheme. Use scheme='external' for two-way salt coupling, or "
                f"omit salt_flux.",
            )
        dS_salt = salt_flux_salinity_tendency(
            jnp.asarray(_sf_salt, dS_dt_3d.dtype), h_k[:, 0], config.rho_0,
        )
        dS_dt_3d = dS_dt_3d.at[:, 0].add(dS_salt * mask)
    return dT_dt_3d, dS_dt_3d

def _state_for_physics(state, config):
    return state._replace(eta=state.eta.replace(data=step_sea_level(
        state.eta.data, state.H_bathy.data, state.land_mask.data, config.min_water_column_m)))


def slope_pressure_gradient(rho_prime, H_bathy, z_coord, mask, mesh, config):
    """``-g rho'_edge grad(depth)`` [Pa/m]: turns the gradient of ``p'`` along a
    level into the gradient at constant height, where z* levels follow the floor
    or cells are cut.  The two-cell mean density makes it the partner of centred
    tracer fluxes in the energy exchange.  Depths at eta = 0, as ``p'``."""
    c1, c2 = mesh.cellsOnEdge

    def fill(q):
        return fill_land_cells_mpas(q, mask, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell,
                                    band_capacity=config.land_fill_band_capacity)

    rho_f = fill(rho_prime)
    depth = fill(rest_depth_anomaly(H_bathy, z_coord))
    return -0.5 * config.g * (rho_f[c1] + rho_f[c2]) * gradient_edge_3d(depth, mesh)


def mpas_ocean_geometry_and_density(state, mesh, z_coord, config):
    """Layer thickness, Jacobian, density anomaly and the land-filled
    baroclinic pressure anomaly of the MPAS ocean tendency (pure move from
    :func:`mpas_ocean_baroclinic_tendencies`).  Returns ``(jacobian, h_k,
    rho_prime, p_prime)``."""
    g = config.g
    rho_0 = config.rho_0
    T_3d = state.T.data
    S_3d = state.S.data
    eta = state.eta.data
    H_bathy = state.H_bathy.data
    mask = state.land_mask.data
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]

    def _fill_land_cells_mpas(field_cell, mask_cell):
        return fill_land_cells_mpas(field_cell, mask_cell, c1, c2,
                                    mesh.edgesOnCell, mesh.nEdgesOnCell,
                                    band_capacity=config.land_fill_band_capacity)

    # ---- Layer thickness and Jacobian ----
    jacobian = compute_ocean_jacobian(
        eta, H_bathy, z_coord,
        min_water_column_m=config.min_water_column_m,
    )
    h_k = compute_layer_thickness(
        eta, H_bathy, z_coord,
        min_water_column_m=config.min_water_column_m,
    )  # (nCells, nlev)

    # ---- Density and hydrostatic pressure ----
    # Fill land-cell T/S with ocean-neighbor values before EOS so that
    # density on land ≈ ρ₀, preventing spurious ρ' at coastlines.
    # Uses the reference Jacobian (J=1, eta=0): the barotropic solver
    # handles g*grad(eta) and using actual J here would double-count it.
    eos_fn = make_eos_fn(config.eos, getattr(config, 'eos_linear', None))
    # Depth-dependent reference profile for ρ'.  Two flavors:
    #   * STATIC (preferred): if ``state.rho_ref_z`` was populated at
    #     init, ρ' = ρ − ρ_ref(z) using a frozen profile.  Cuts the
    #     partial-cell PGF residual ~24× without the dynamic version's
    #     positive-feedback drift (project_mpas_etopo_instability.md
    #     §8g).  Always wins when present.
    #   * DYNAMIC (legacy / discouraged): wet-cell mean recomputed every
    #     call (``use_baroclinic_rho_ref=True``).  NaN'd at day 60 on
    #     ETOPO+ico4 because ρ_ref chases T,S drift.  Kept only for
    #     back-compat / comparison.
    _rho_ref_z_static = (
        state.rho_ref_z.data if state.rho_ref_z is not None else None
    )
    _use_dd_rho_ref = getattr(config, "use_baroclinic_rho_ref", False)
    if _use_dd_rho_ref and isinstance(z_coord, OceanPartialCellCoordinate):
        _is_active_3d = z_coord.is_active.astype(T_3d.dtype)
    else:
        _is_active_3d = None
    # p' on the cells the energy is counted on: squeezed z* layers or cut cells.
    # "centered" has no slope term, so on cut cells it keeps p' at the common
    # reference depths (dz_ref) and is not the energy partner of the transport.
    is_partial = isinstance(z_coord, OceanPartialCellCoordinate)
    cut = is_partial and config.pgf_scheme == "adcroft"
    if cut and not config.use_h_actual_pgf:
        raise ValueError(
            "pgf_scheme='adcroft' on cut cells turns p' of the actual cells to "
            "constant height; use_h_actual_pgf=False integrates p' over the "
            "reference layers, where that term is a force without a density "
            "gradient. Use use_h_actual_pgf=True, or pgf_scheme='centered'.")
    if not is_partial:
        _h_for_pgf = compute_layer_thickness(jnp.zeros_like(eta), H_bathy, z_coord)
    else:
        _h_for_pgf = z_coord.h_partial if cut else None
    if cut:
        _is_active_3d = z_coord.is_active.astype(T_3d.dtype)
    rho, rho_prime, p_prime = iterate_eos_and_pressure_anomaly(
        T_3d, S_3d, mask,
        lambda field: _fill_land_cells_mpas(field, mask),
        eos_fn, z_coord.dz_ref, rho_0, g,
        n_iter=2,
        use_depth_dependent_ref=_use_dd_rho_ref,
        is_active_3d=_is_active_3d,
        h_actual=_h_for_pgf,
        quadrature="trapezoid" if cut or not is_partial else "cell_integral",
        rho_ref_z_static=_rho_ref_z_static,
        allow_baroclinic_f32=True,   # opt-in f32-EOS lever (LEGOESM_BAROCLINIC_F32)
    )

    # Fill land cells in p_prime before gradient_edge so the 2-cell
    # stencil sees smooth values at coastlines.
    p_prime = _fill_land_cells_mpas(p_prime, mask)
    return jacobian, h_k, rho_prime, p_prime


def mpas_ocean_pv_flux(u_3d, h_k, h_e_3d, z_coord, mesh, config):
    """Relative-vorticity PV flux of the MPAS ocean tendency (pure move from
    :func:`mpas_ocean_baroclinic_tendencies`)."""
    # PV flux: RELATIVE vorticity only, q = ζ(u)/h. Planetary Coriolis is
    # applied separately (a) as online f·v_t(u_bar) in the barotropic
    # substep and (b) as a forward-backward Matsuno correction on the
    # 3D perturbation in the step() function. This matches the lat-lon
    # C-grid pattern and sidesteps the frozen-Coriolis instability that
    # follows from carrying planetary Coriolis in the baroclinic-step
    # depth-mean forcing (τ ~ 1/f ≈ 0.2 days at mid-latitudes; see #160).
    #
    # P4 of MPAS realistic-geometry plan: on partial-cell coordinates,
    # use the hybrid vertex thickness (active-renormalized kite-area
    # mean in the interior, min-over-active fallback at coasts) for
    # the q = ζ/h_v normalization.  Pure kite-mean lets a thin partial
    # vertex transmit O(1) PV flux from a deep neighbor and drive
    # spurious coastal currents (per the dycore audit).  The
    # downstream ``du_dt_full * edge_mask`` already zeros the
    # perimeter contribution from edges with one dry cell, so we do
    # NOT additionally mask the Thuburn tangential reconstruction
    # (per audit recommendation; keeps the discrete summation-by-
    # parts identity intact on the wet sub-mesh).  Default
    # ``pv_scheme="enstrophy"`` (already in MPASOceanConfig) is the
    # right choice for realistic bathymetry per the audit.
    zero_f = jnp.zeros_like(mesh.fVertex)
    if isinstance(z_coord, OceanPartialCellCoordinate):
        zeta = curl_vertex_3d(u_3d, mesh)
        h_v_hybrid = vertex_thickness_hybrid(
            h_k, mesh, alpha=config.vertex_thickness_alpha,
        )
        h_v_safe = jnp.maximum(h_v_hybrid, 1.0e-10)
        q_relative = (zeta + zero_f[:, None]) / h_v_safe
    else:
        q_relative = potential_vorticity_vertex_3d(
            u_3d, h_k, zero_f, mesh,
        )  # (nVertices, nlev); equals ζ/h_v_kite

    # APVM (Anticipated Potential Vorticity Method, Sadourny & Basdevant
    # 1985; Ringler et al. 2010) upstream-biases q by dt_apvm/2 to damp
    # the ζ-checkerboard null mode of the energy-conserving PV flux.
    # Without it, a 2Δx vortex mode at vertices amplifies through
    # nonlinear interactions (observed: τ ~ 1 d at U=0.2 m/s on 20 km).
    if config.apvm_dt > 0.0:
        q_relative = apvm_correction_3d(q_relative, u_3d, mesh, config.apvm_dt)

    # ``h_e_3d`` is already computed above (line 158); pass it via
    # ``h_edge_3d=`` so ``pv_flux_*_conserving_3d`` skips its internal
    # ``edge_thickness_3d`` (i.e. one redundant ``cellsOnEdge`` gather).
    if config.pv_scheme == "energy":
        pv_flux = pv_flux_energy_conserving_3d(
            u_3d, h_k, q_relative, mesh, h_edge_3d=h_e_3d,
        )
    elif config.pv_scheme == "mixed":
        # Weighted blend: α·F_energy + (1−α)·F_enstrophy. α=1 reverts to
        # pure energy-conserving; α=0 to pure enstrophy-conserving. For the
        # Eady ζ-checkerboard null mode, α ≈ 0.6–0.9 preserves most of the
        # BCI growth rate while inheriting the enstrophy scheme's stability.
        alpha = config.pv_alpha
        pv_flux = (
            alpha * pv_flux_energy_conserving_3d(
                u_3d, h_k, q_relative, mesh, h_edge_3d=h_e_3d,
            )
            + (1.0 - alpha)
              * pv_flux_enstrophy_conserving_3d(
                  u_3d, h_k, q_relative, mesh, h_edge_3d=h_e_3d,
              ))
    elif config.pv_scheme == "enstrophy":
        pv_flux = pv_flux_enstrophy_conserving_3d(
            u_3d, h_k, q_relative, mesh, h_edge_3d=h_e_3d,
        )
    else:
        raise ValueError(
            f"Unknown pv_scheme {config.pv_scheme!r}; "
            "expected one of: 'energy', 'enstrophy', 'mixed'."
        )
    return pv_flux


def mpas_ocean_momentum_viscosity(u_3d, mesh, config, halo_refresh=None):
    """Horizontal momentum viscosity of the MPAS ocean tendency (pure move from
    :func:`mpas_ocean_baroclinic_tendencies`)."""
    # Horizontal viscosity on TOTAL velocity (not perturbation).
    # The depth-average of the viscous tendency enters F_slow and damps
    # the barotropic mode.  This matches MOM6, NEMO, POP, and the
    # lat-lon implementation (Hallberg 1997).  Previously acted on
    # u_prime_3d, which zeroed the barotropic viscous contribution.
    # On MPAS, K_zeta_bih already provided barotropic damping (it acts
    # on u_3d), so the effect is secondary — but switching to u_3d
    # for A_h/B_h/C_smag is the correct formulation.
    visc = jnp.zeros_like(u_3d)
    # Per-edge equatorial-boost factor for A_h (and B_h).  Boosts
    # damping at low latitudes where the implicit-CN solver's Coriolis
    # restoring fails (f→0).  Diagnosed in project_mpas_etopo_
    # instability.md §"equatorial mode": top-100 hot-spot edges
    # cluster at mean |lat|=22°, peaking in equatorial Pacific.
    _eq_boost = config.equatorial_visc_boost
    if _eq_boost > 0:
        # Tight Gaussian centered at equator (default sigma=5° matches lat-lon
        # production config).  Previous cos²(lat) was too wide — it
        # overdamped real mid-latitude dynamics while the instability is
        # confined to |lat| < 10°.
        if config.equatorial_visc_sigma_deg <= 0:
            raise ValueError(
                "equatorial_visc_sigma_deg must be > 0 when "
                "equatorial_visc_boost > 0 (Gaussian width divides latEdge; "
                f"got {config.equatorial_visc_sigma_deg})."
            )
        _sigma_rad = jnp.radians(config.equatorial_visc_sigma_deg)
        _lat_e = mesh.latEdge.astype(u_3d.dtype)
        _gauss = jnp.exp(-0.5 * (_lat_e / _sigma_rad) ** 2)
        _lat_factor = (1.0 + _eq_boost * _gauss)[:, jnp.newaxis]  # (nEdges, 1)
    else:
        _lat_factor = 1.0
    _mid_refresh = None if halo_refresh is None else halo_refresh.edges
    if config.A_h > 0 and config.B_h > 0:
        _del2_u_visc = vector_laplacian_del2_3d(u_3d, mesh)
        visc = visc + config.A_h * _lat_factor * _del2_u_visc
        # vector_laplacian_del4 = -del2(del2); fold the sign into the
        # subtraction so the arithmetic matches ``+ B_h * del4``.
        # [stage-halo T1] the shared intermediate feeds a SECOND del2
        # (4 hops total > halo_depth) — refresh its ring first; the A_h
        # term above already consumed only 2 hops and stays as-is.
        _del2_for_del4 = _del2_u_visc
        if _mid_refresh is not None:
            (_del2_for_del4,) = _mid_refresh(_del2_for_del4)
        visc = visc - config.B_h * _lat_factor * vector_laplacian_del2_3d(_del2_for_del4, mesh)
    elif config.A_h > 0:
        visc = visc + config.A_h * _lat_factor * vector_laplacian_del2_3d(u_3d, mesh)
    elif config.B_h > 0:
        visc = visc + config.B_h * _lat_factor * vector_laplacian_del4_3d(
            u_3d, mesh, mid_refresh=_mid_refresh)

    # Flow-dependent Smagorinsky biharmonic viscosity
    if config.C_smag > 0:
        visc = visc + smagorinsky_biharmonic_3d(
            u_3d, mesh, config.C_smag, mid_refresh=_mid_refresh)

    # Flow-dependent Smagorinsky Laplacian viscosity
    # Unlike the biharmonic variant, this damps ALL scales where strain
    # is large (not just grid-scale).  Effective at coarse resolution
    # (~120 km) where the biharmonic Smagorinsky produces zero.
    # Matches the lat-lon ``C_smag_lap`` scheme.
    if getattr(config, "C_smag_lap", 0.0) > 0:
        visc = visc + _lat_factor * smagorinsky_laplacian_3d(
            u_3d, mesh, config.C_smag_lap)

    # Flow-dependent Leith biharmonic viscosity
    if getattr(config, "C_leith", 0.0) > 0:
        visc = visc + leith_biharmonic_3d(
            u_3d, mesh, config.C_leith,
            modified=getattr(config, "C_leith_modified", False),
            mid_refresh=_mid_refresh)

    # Biharmonic dissipation on relative vorticity ζ (scale-selective damping
    # of grid-scale vorticity patterns — notably the ζ-checkerboard null
    # mode of the energy-conserving PV flux).  This is applied to the total
    # velocity u_3d (not u_prime_3d) because ζ is a derived quantity and the
    # full ζ (including the planetary-Coriolis-free baroclinic+barotropic ζ)
    # carries the null-mode amplitude.  Invisible to ``B_h·del4(u)`` because
    # the null mode lives in the kernel of the discrete curl-to-velocity map.
    if config.K_zeta_bih is None:
        raise ValueError(
            "MPAS ocean tendency: config.K_zeta_bih is None (the DERIVED "
            "sentinel). It is resolved from the mesh by MPASOceanModel; build "
            "the model, or pass a config with an explicit coefficient "
            "(0.0 = the term off).")
    if config.K_zeta_bih > 0:
        # [stage-halo T3] vertex-channel mid-refresh: the curl -> vertex-
        # Laplacian -> tangential-gradient chain is 3 hops (codex r1 #2 —
        # the NEMO-match recipe runs K_zeta_bih=1e14, so without this the
        # stage-correct claim was false for the production config).
        visc = visc + config.K_zeta_bih * biharmonic_vorticity_del4_3d(
            u_3d, mesh,
            mid_refresh=(None if halo_refresh is None
                         else halo_refresh.vertices))
    return visc

def _vertical_diffusion(field_3d, dz_half, dz, jacobian, coeff, is_edge, mesh):
    """Compute vertical diffusion d/dz(coeff * df/dz).

    Parameters
    ----------
    field_3d : jax.Array, shape (n, nlev)
    dz_half : jax.Array, shape (nlev-1,)
    dz : jax.Array, shape (nlev,)
    jacobian : jax.Array or None, shape (nCells,) or None
    coeff : float
    is_edge : bool
        If True, field lives on edges (use edge-averaged jacobian).
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (n, nlev)
    """
    nlev = field_3d.shape[1]
    if nlev < 2:
        return jnp.zeros_like(field_3d)

    # Scale dz by jacobian if available
    if jacobian is not None and not is_edge:
        J = jacobian[:, jnp.newaxis]  # (nCells, 1)
    elif jacobian is not None and is_edge:
        c1 = mesh.cellsOnEdge[0]
        c2 = mesh.cellsOnEdge[1]
        J = 0.5 * (jacobian[c1] + jacobian[c2])  # (nEdges,)
        J = J[:, jnp.newaxis]
    else:
        J = 1.0

    dz_half_actual = dz_half * J if jacobian is not None else jnp.broadcast_to(
        dz_half[jnp.newaxis, :], (field_3d.shape[0], nlev - 1),
    )
    dz_actual = dz * J if jacobian is not None else jnp.broadcast_to(
        dz[jnp.newaxis, :], field_3d.shape,
    )

    # Flux at interfaces: coeff * (f[k] - f[k+1]) / dz_half
    dz_half_safe = jnp.maximum(dz_half_actual, 1e-10)
    flux_interface = coeff * (field_3d[:, :-1] - field_3d[:, 1:]) / dz_half_safe

    # Tendency: (flux[k-1/2] - flux[k+1/2]) / dz[k].  Use ``jnp.pad``
    # to attach the zero-flux top/bottom boundaries — single Pad HLO
    # op vs alloc fresh ``(n, 1)`` zeros and concatenate.
    flux_above = jnp.pad(flux_interface, ((0, 0), (1, 0)))  # (n, nlev)
    flux_below = jnp.pad(flux_interface, ((0, 0), (0, 1)))  # (n, nlev)

    dz_safe = jnp.maximum(dz_actual, 1e-10)
    return (flux_above - flux_below) / dz_safe


# ============================================================================
# Shared-core plug-ins (see ocean_pe_generic)
# ============================================================================

def _outside_shared_core(z_coord, config) -> str | None:
    """Why this configuration does not run on the shared core (None if it does)."""
    if not isinstance(z_coord, OceanZStarCoordinate):
        return f"coordinate {type(z_coord).__name__} (z* only)"
    # On z* the adcroft / smc03 / ahh08 corrections are inactive in the model
    # (they act on partial cells only), so all three equal "centered" there.
    if config.pgf_scheme not in ("centered", "adcroft", "smc03", "ahh08"):
        return f"pgf_scheme={config.pgf_scheme!r}"
    if validate_bottom_drag_scheme(str(config.bottom_drag_scheme)) != "legacy" or (
            config.bottom_drag_r > 0 and (config.bottom_drag_bbl_thickness > 0
                                          or config.bottom_drag_bg_velocity > 0)):
        return "bottom drag other than linear bottom-level drag"
    # The core runs the upwind perturbation form only (NEMO viscosity needs
    # partial cells, already excluded above).
    vms = getattr(config, "vertical_momentum_scheme", "upwind_perturbation")
    if vms != "upwind_perturbation":
        return f"vertical_momentum_scheme={vms!r}"
    return None


def mpas_ocean_pe_operators(state, mesh, z_coord, config=MPASOceanConfig(), *,
                            freshwater=None, physics_fn=None, surface_forcing=None,
                            halo_refresh=None):
    """MPAS / TRiSK plug-ins of :func:`.ocean_pe_generic.ocean_baroclinic_tendencies`."""
    # Dispatch hardening (#1484 codex): this is a PUBLIC entrypoint, so a typo
    # must not fall through the "not in (none, real_freshwater)" test and
    # silently run the virtual-salt closure. The constructor validates too;
    # this is the direct-call path.
    _VALID_FW = ("none", "virtual_salt_flux", "real_freshwater")
    if config.freshwater_closure not in _VALID_FW:
        raise ValueError(
            f"freshwater_closure must be one of {_VALID_FW}, got "
            f"{config.freshwater_closure!r} (mpas_ocean_pe_operators)")
    reason = _outside_shared_core(z_coord, config)
    if reason is not None:
        raise ValueError(f"mpas_ocean_pe_operators: {reason} is not on the shared core")
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    mask = state.land_mask.data
    edge_mask = mask[c1] * mask[c2]
    edge_mask_3d = jnp.broadcast_to(edge_mask[:, None], state.u.data.shape).astype(
        state.u.data.dtype)

    def edge_mean(f):
        return (0.5 * (f[c1] + f[c2]),)

    def face_thickness(h_k, vel):
        h_e = edge_mean(h_k)
        return h_e, h_e

    def depth_mean_divisor(h_sum):
        return jnp.maximum(jnp.maximum(h_sum, config.min_water_column_m), 1e-10)

    def momentum_terms(dvel, ctx):
        u_3d = ctx.vel[0]
        h_e = ctx.h_face_metric[0]
        pv_flux = mpas_ocean_pv_flux(u_3d, ctx.h_k, h_e, z_coord, mesh, config)
        visc = mpas_ocean_momentum_viscosity(u_3d, mesh, config, halo_refresh)
        vert_adv = flux_form_vertical_momentum_advection(
            ctx.vel_prime[0], 0.5 * (ctx.w[c1] + ctx.w[c2]), h_e)
        upwind_part = vert_adv - flux_form_vertical_momentum_advection_centered(
            ctx.vel_prime[0], 0.5 * (ctx.w[c1] + ctx.w[c2]), h_e)
        return ((dvel[0] + pv_flux + visc + vert_adv) * edge_mask_3d,), (visc + upwind_part,)

    def finalize(dvel, ctx):
        h_e = ctx.h_face_metric[0]
        H_e = depth_mean_divisor(jnp.sum(h_e, axis=1))
        F_slow_u = jnp.sum(dvel[0] * h_e, axis=1) / H_e * edge_mask
        return ((dvel[0] - F_slow_u[:, None]) * edge_mask_3d,), F_slow_u

    def sources(dvel, dT, dS, ctx):
        du = dvel[0]
        phys_friction = phys_mixing = None
        if physics_fn is not None:
            phys = physics_fn(_state_for_physics(state, config), mesh, z_coord, surface_forcing)
            phys_mixing = (phys.dT_mixing, phys.dS_mixing)
            du = du + phys.du_dt.data * edge_mask_3d
            if phys.du_dt_friction is not None:
                phys_friction = phys.du_dt_friction.data * edge_mask_3d
            dT = dT + phys.dT_dt.data
            dS = dS + phys.dS_dt.data
        dT, dS = mpas_ocean_freshwater_salt_sources(
            dT, dS, state.T.data, state.S.data, ctx.h_k, mask, mesh, config,
            freshwater, surface_forcing, halo_refresh)
        return (du,), dT, dS, (phys_friction, phys_mixing)

    coeffs = OceanPECoeffs(config.rho_0, config.K_h, config.K_bih, config.K_v, config.A_v,
                           config.implicit_vertical_mixing, config.bottom_drag_r)
    return OceanPEOperators(
        grid_ops=mpas_neighbour_operators(mesh),
        coeffs=coeffs,
        dz_ref=z_coord.dz_ref,
        dz_half_ref=z_coord.dz_half_ref,
        z_coord=z_coord,
        cell_mask=mask,
        face_masks=(edge_mask_3d,),
        face_masks_2d=(edge_mask,),
        geometry_density=lambda: mpas_ocean_geometry_and_density(state, mesh, z_coord, config),
        face_thickness=face_thickness,
        depth_mean_divisor=depth_mean_divisor,
        cell_to_face=edge_mean,
        kinetic_energy=lambda vel: kinetic_energy_cell_3d(vel[0] * edge_mask[:, None], mesh),
        pgf_correction=lambda grad, ctx: (grad[0] + (slope_pressure_gradient(
            ctx.rho_prime, state.H_bathy.data, z_coord, mask, mesh, config)
            / config.rho_0).astype(grad[0].dtype),),
        momentum_terms=momentum_terms,
        finalize=finalize,
        sources=sources,
        refresh_cells=(None if halo_refresh is None
                       else (lambda f: halo_refresh.cells(f)[0])),
    )


def mpas_ocean_pe_tendencies(state, mesh, z_coord, config=MPASOceanConfig(), *,
                             freshwater=None, physics_fn=None, surface_forcing=None,
                             sponge=None, halo_refresh=None):
    """MPAS ocean baroclinic tendencies on the shared core."""
    ops = mpas_ocean_pe_operators(state, mesh, z_coord, config, freshwater=freshwater,
                                  physics_fn=physics_fn, surface_forcing=surface_forcing,
                                  halo_refresh=halo_refresh)
    vel_ref = None if sponge is None or sponge.u_ref is None else (sponge.u_ref,)
    t = ocean_baroclinic_tendencies((state.u.data,), state.T.data, state.S.data, ops,
                                    sponge=sponge, sponge_vel_ref=vel_ref)
    phys_friction, phys_mixing = t.sources_info
    friction = t.friction[0] if phys_friction is None else t.friction[0] + phys_friction
    mixing = add_shares(t.mixing, phys_mixing)
    return MPASOceanTendencies(
        du_dt=Field(data=t.dvel[0], name="du_dt", dims=("nEdges", "nlev"), units="m/s²"),
        dT_dt=Field(data=t.dT, name="dT_dt", dims=("nCells", "nlev"), units="degC/s"),
        dS_dt=Field(data=t.dS, name="dS_dt", dims=("nCells", "nlev"), units="PSU/s"),
        deta_dt=Field(data=t.deta, name="deta_dt", dims=("nCells",), units="m/s"),
        F_slow_u=Field(data=t.extra, name="F_slow_u", dims=("nEdges",), units="m/s²"),
        du_dt_friction=Field(data=friction, name="du_dt_friction", dims=("nEdges", "nlev"),
                             units="m/s²"),
        du_dt_pressure=Field(data=t.pressure[0], name="du_dt_pressure",
                             dims=("nEdges", "nlev"), units="m/s²"),
        dT_mixing=None if mixing is None else mixing[0],
        dS_mixing=None if mixing is None else mixing[1],
    )
