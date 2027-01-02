"""Spectral ocean primitive equations on the Gaussian grid.

Uses the pseudospectral (SH transform) method in the
vorticity-divergence formulation, following spectral_pe.py.

Prognostic variables (spectral space):
    vor_hat  : Vorticity SH coefficients, (n_sh, nlev)
    div_hat  : Divergence SH coefficients, (n_sh, nlev)
    T_hat    : Temperature SH coefficients, (n_sh, nlev)
    S_hat    : Salinity SH coefficients, (n_sh, nlev)
    eta_hat  : Sea surface height SH coefficients, (n_sh,)

Land masking: applied in grid space before every SH analysis.
Gibbs oscillations near coastlines controlled by spectral hyperdiffusion.

Equations (Boussinesq hydrostatic, vorticity-divergence form):
    d(vor)/dt  = -div((vor+f)*v) + curl(vert_adv + mixing)
    d(div)/dt  = curl((vor+f)*v) - lap(K + p'/rho_0) + div(vert_adv + mixing)
    d(h q)/dt  = -div(M*q - h*grad(chi)) - d(w*q)/dz + h*vert_diff(q),  q = T, S
    d(eta)/dt  = -sum_k(div(M))
with the volume transport M = h*v - (free-surface damping flux) and
lap(chi) = lateral diffusion of q; the pressure term includes the slope of the
levels, -(rho'/rho_0)*g*grad_s(z).  Volume, heat and salt are exact on an
aquaplanet; pressure work equals the potential energy released.
"""

from __future__ import annotations

from functools import partial
import warnings

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.field import Field
from legoesm.core.operators import is_distributed
from legoesm.core.precision import match_leaf_dtypes
from legoesm.parallel.reductions import global_sum_mpi
from legoesm.grids.gaussian import (
    GaussianGrid,
    sh_analysis,
    sh_analysis_3d,
    sh_analysis_multi_3d,
    sh_synthesis_3d,
    sh_synthesis_uv_and_scalars_3d,
    uv_from_vordiv_3d,
    spectral_flux_divergence_grid_3d,
    spectral_flux_divergence_grid_op,
    spectral_gradient_grid_3d,
    spectral_gradient_grid_op,
    spectral_hyperdiffusion,
    spectral_hyperdiffusion_3d,
)
from legoesm.timestepping.dispatch import dispatch_integrator
from legoesm.timestepping.integration import IntegrationMixin
from legoesm.parallel.metal import place_spectral_grid
from legoesm.ocean.dynamics.ocean_tendency_common import boussinesq_density
from legoesm.ocean.eos import make_eos_fn, scale_depth
from legoesm.ocean.vertical import (
    OceanZStarCoordinate,
    compute_layer_thickness,
    compute_ocean_jacobian,
    vertical_advection_ocean,
    layer_depth,
)
from legoesm.ocean import tracer_remainder
from legoesm.ocean.frictional_heat import column_heat_capacity, potential_energy_of_mixing
from legoesm.ocean.state import SpectralOceanState, SpectralOceanConfig
from legoesm.ocean.physics.mixing import vertical_diffusion


def _spectral_cell_area(grid: GaussianGrid) -> jnp.ndarray:
    """Per-cell area on the Gaussian grid (m^2), shape (n_lat, n_lon)."""
    dlon = 2.0 * jnp.pi / grid.n_lon
    return (grid.radius ** 2) * grid.weights[:, jnp.newaxis] * dlon


def _spectral_global_sum(local_value: jnp.ndarray) -> jnp.ndarray:
    """MPI-aware global sum for spectral ocean reductions."""
    if is_distributed():
        return global_sum_mpi(local_value)
    return local_value


def _spectral_conservation_fixer(
    state_new: SpectralOceanState,
    state_old: SpectralOceanState,
    grid: GaussianGrid,
    z_coord: OceanZStarCoordinate,
    config: SpectralOceanConfig,
) -> SpectralOceanState:
    """Apply volume/heat/salt conservation corrections in grid space."""
    mask = state_old.land_mask_grid.data
    mask_3d = mask[..., jnp.newaxis]
    area = _spectral_cell_area(grid)
    weighted_area = mask * area
    # Batch all 7 syntheses (eta_old, eta_new, H_bathy + 4*nlev tracers) into
    # ONE sh_synthesis_3d call: 7 SH syntheses → 1.
    n_sh_c, nlev_c = state_old.T_hat.data.shape
    _ehb_pair = jnp.stack(
        [
            state_old.eta_hat.data,
            state_new.eta_hat.data,
            state_old.H_bathy_hat.data,
        ],
        axis=-1,
    )  # (n_sh, 3)
    _ts_stack = jnp.stack(
        [state_old.T_hat.data, state_new.T_hat.data,
         state_old.S_hat.data, state_new.S_hat.data],
        axis=-1,
    )  # (n_sh, nlev, 4)
    _all_fix_grid = sh_synthesis_3d(
        grid,
        jnp.concatenate(
            [_ehb_pair, _ts_stack.reshape(n_sh_c, nlev_c * 4)],
            axis=-1,
        ),
    ).real  # (n_lat, n_lon, 3 + 4*nlev)
    eta_old = _all_fix_grid[..., 0] * mask
    eta_new = _all_fix_grid[..., 1] * mask
    H_bathy = _all_fix_grid[..., 2]
    H_bathy = jnp.maximum(H_bathy, 1.0) * mask + 1.0 * (1.0 - mask)
    eta_floor = jnp.asarray(config.min_water_column_m, dtype=eta_new.dtype) - H_bathy
    eta_new = jnp.maximum(eta_new, eta_floor) * mask

    local_vol_terms = jnp.stack(
        [
            jnp.sum(eta_old * weighted_area),
            jnp.sum(eta_new * weighted_area),
            jnp.sum(weighted_area),
        ],
    )
    vol_old, vol_new, ocean_area = _spectral_global_sum(local_vol_terms)
    eta_corr = (vol_old - vol_new) / jnp.maximum(ocean_area, 1.0)
    eta_fixed = jnp.maximum(eta_new + eta_corr * mask, eta_floor) * mask

    h_k_old = compute_layer_thickness(
        eta_old, H_bathy, z_coord, min_water_column_m=config.min_water_column_m,
    )
    h_k_new = compute_layer_thickness(
        eta_fixed, H_bathy, z_coord, min_water_column_m=config.min_water_column_m,
    )

    _ts_grid = _all_fix_grid[..., 3:].reshape(grid.n_lat, grid.n_lon, nlev_c, 4)
    T_old = _ts_grid[..., 0]
    T_new = _ts_grid[..., 1]
    S_old = _ts_grid[..., 2]
    S_new = _ts_grid[..., 3]

    # Five column reductions split into two groups by their h-weight:
    #   * ``h_k_old`` weight: ``T_old``, ``S_old``
    #   * ``h_k_new`` weight: ``T_new``, ``S_new``, ``ones (volume)``
    # Each group is one stacked column reduction; the area-weighted
    # outer sum then collapses with ``axis=tuple(range(weighted_area.ndim))``
    # so the 5 nested ``jnp.sum`` pairs become 2 column reductions
    # + 1 area reduction.  Concatenate in the order the
    # ``_spectral_global_sum`` contract expects:
    # ``heat_old, heat_new, salt_old, salt_new, ocean_volume``.
    _old_inner = jnp.sum(
        jnp.stack([T_old * h_k_old, S_old * h_k_old], axis=-1), axis=-2,
    )  # columns: [T_old, S_old]
    _new_inner = jnp.sum(
        jnp.stack(
            [T_new * h_k_new, S_new * h_k_new, h_k_new], axis=-1,
        ),
        axis=-2,
    )  # columns: [T_new, S_new, vol_new]
    _inner = jnp.stack(
        [
            _old_inner[..., 0],  # heat_old
            _new_inner[..., 0],  # heat_new
            _old_inner[..., 1],  # salt_old
            _new_inner[..., 1],  # salt_new
            _new_inner[..., 2],  # ocean_volume
        ],
        axis=-1,
    )
    local_tracer_terms = jnp.sum(
        _inner * weighted_area[..., None],
        axis=tuple(range(weighted_area.ndim)),
    )
    heat_old, heat_new, salt_old, salt_new, ocean_volume = _spectral_global_sum(
        local_tracer_terms,
    )
    heat_corr = (heat_old - heat_new) / jnp.maximum(ocean_volume, 1.0)
    T_fixed = T_new + heat_corr * mask_3d

    salt_corr = (salt_old - salt_new) / jnp.maximum(ocean_volume, 1.0)
    S_fixed = S_new + salt_corr * mask_3d

    # Batch the three SH analyses (T_fixed, S_fixed, eta_fixed) into a
    # single ``sh_analysis_3d`` call.  T_fixed/S_fixed contribute
    # ``nlev`` slots each along the trailing axis; eta_fixed (2D) is
    # promoted via ``[..., None]`` to a single trailing slot and
    # concatenated.  Total trailing axis = ``2*nlev + 1``.  3 SH-analyses
    # → 1.  Split the result back into (T, S) and (eta) using slot
    # indexing.
    _ts_fixed = jnp.stack([T_fixed, S_fixed], axis=-1)  # (..., nlev, 2)
    _ts_fixed_flat = _ts_fixed.reshape(grid.n_lat, grid.n_lon, nlev_c * 2)
    _ts_eta_input = jnp.concatenate(
        [_ts_fixed_flat, eta_fixed[..., jnp.newaxis]], axis=-1,
    )  # (n_lat, n_lon, 2*nlev + 1)
    _ts_eta_hat = sh_analysis_3d(grid, _ts_eta_input)  # (n_sh, 2*nlev + 1)
    _ts_fixed_hat = _ts_eta_hat[:, :nlev_c * 2].reshape(-1, nlev_c, 2)
    _eta_fixed_hat = _ts_eta_hat[:, nlev_c * 2].astype(state_new.eta_hat.data.dtype)
    return state_new._replace(
        eta_hat=state_new.eta_hat.replace(data=_eta_fixed_hat),
        T_hat=state_new.T_hat.replace(data=_ts_fixed_hat[..., 0]),
        S_hat=state_new.S_hat.replace(data=_ts_fixed_hat[..., 1]),
    )


def spectral_ocean_tendencies(
    state: SpectralOceanState,
    grid: GaussianGrid,
    z_coord: OceanZStarCoordinate,
    config: SpectralOceanConfig,
    *,
    _grad_op=None,
    _flux_div_op=None,
) -> SpectralOceanState:
    """Compute spectral tendencies for the ocean PE.

    Pseudospectral workflow:
    1. Transform prognostic fields, winds, and spectral diffusion gradients to grid space
    2. Apply land mask
    3. Compute nonlinear products (EOS, advection, pressure)
    4. Mask products in grid space
    5. SH analysis -> spectral tendencies
    6. Spectral hyperdiffusion

    Returns tendencies as same pytree structure (for SSP-RK3).
    """
    a = grid.radius
    g = config.g
    rho_0 = config.rho_0
    mask = state.land_mask_grid.data  # (n_lat, n_lon)
    mask_3d = mask[..., jnp.newaxis]  # (n_lat, n_lon, 1)

    lap = grid.lap[:, jnp.newaxis]  # negative semi-definite eigenvalues
    inv_lap_safe = jnp.where(lap == 0.0, jnp.inf, lap)
    cos_lat_3d = grid.cos_lat[:, jnp.newaxis, jnp.newaxis]
    # Guard against near-polar amplification when cos(lat) becomes tiny.
    cos_lat_safe = jnp.maximum(cos_lat_3d, 1.0e-6)
    grad_denom = a * cos_lat_safe

    # --- 1-2. Fused synthesis: winds + scalars + spectral diffusion gradients ---
    # Both free-surface hyperdiffusion potential ``phi_hat`` and lateral tracer
    # diffusion potential ``chi_hat`` depend only on the input spectral state, so
    # their geographic gradients ride the SAME single ``sh_synthesis_uv_and_scalars_3d``
    # call as ``(u_cos, v_cos, vor, div, T, S, eta, H_bathy)`` (1 shared Pnm GEMM,
    # 1 shared Hnm GEMM, 1 shared IRFFT).
    n_sh_t, nlev_t = state.vor_hat.data.shape
    _vdts_flat = jnp.stack(
        [
            state.vor_hat.data,
            state.div_hat.data,
            state.T_hat.data,
            state.S_hat.data,
        ],
        axis=-1,
    ).reshape(n_sh_t, nlev_t * 4)
    pnm_parts = [
        _vdts_flat,
        state.eta_hat.data[:, jnp.newaxis],
        state.H_bathy_hat.data[:, jnp.newaxis],
    ]
    hnm_parts = []

    has_eta_hd = config.eta_hyperdiff_coeff > 0
    if has_eta_hd:
        phi_hat = spectral_hyperdiffusion(
            grid, state.eta_hat.data, config.eta_hyperdiff_coeff,
            config.hyperdiff_order,
        )[:, jnp.newaxis] / inv_lap_safe
        _im_phi = (1j * grid.ms.astype(grid.Pnm.dtype)).astype(phi_hat.dtype)[:, jnp.newaxis]
        pnm_parts.append(_im_phi * phi_hat)
        hnm_parts.append(phi_hat)

    diffuses = config.K_h > 0 or config.hyperdiff_coeff > 0
    n_tr = 2
    if diffuses:
        # Lateral diffusion as thickness-weighted fluxes -h grad(chi),
        # lap(chi) = K_h lap(q) + hyperdiffusion(q).
        chi_hat = jnp.stack(
            [state.T_hat.data, state.S_hat.data], axis=-1,
        ).reshape(n_sh_t, nlev_t * n_tr)
        chi_hat = config.K_h * chi_hat + spectral_hyperdiffusion_3d(
            grid, chi_hat, config.hyperdiff_coeff, config.hyperdiff_order,
        ) / inv_lap_safe
        _im_chi = (1j * grid.ms.astype(grid.Pnm.dtype)).astype(chi_hat.dtype)[:, jnp.newaxis]
        pnm_parts.append(_im_chi * chi_hat)
        hnm_parts.append(chi_hat)

    u_cos, v_cos, _sp_grid, _sh_grid = sh_synthesis_uv_and_scalars_3d(
        grid,
        state.vor_hat.data,
        state.div_hat.data,
        scalars_pnm=jnp.concatenate(pnm_parts, axis=-1),
        scalars_hnm=jnp.concatenate(hnm_parts, axis=-1) if hnm_parts else None,
    )
    _vdts_grid = _sp_grid[..., : nlev_t * 4].reshape(
        grid.n_lat, grid.n_lon, nlev_t, 4,
    )
    vor = _vdts_grid[..., 0] * mask_3d
    div = _vdts_grid[..., 1] * mask_3d
    # Keep tracer extensions smooth across coastlines; apply mask on tendencies.
    T = _vdts_grid[..., 2]
    S = _vdts_grid[..., 3]
    eta = _sp_grid[..., nlev_t * 4] * mask     # (n_lat, n_lon)
    H_bathy = _sp_grid[..., nlev_t * 4 + 1].real
    H_bathy = jnp.maximum(H_bathy, 1.0) * mask + 1.0 * (1.0 - mask)
    min_water_col = jnp.asarray(config.min_water_column_m, dtype=eta.real.dtype)
    eta_floor = min_water_col - H_bathy
    eta_safe = jnp.maximum(eta.real, eta_floor) * mask

    _p_off = nlev_t * 4 + 2
    _h_off = 0
    if has_eta_hd:
        grad_phi_x = _sp_grid[..., _p_off:_p_off + 1] / grad_denom
        grad_phi_y = -_sh_grid[..., _h_off:_h_off + 1] / grad_denom
        _p_off += 1
        _h_off += 1
    else:
        grad_phi_x = None
        grad_phi_y = None
    if diffuses:
        chi_x = _sp_grid[..., _p_off:] / grad_denom
        chi_y = -_sh_grid[..., _h_off:] / grad_denom
    else:
        chi_x = None
        chi_y = None

    u = u_cos / cos_lat_safe * mask_3d
    v = v_cos / cos_lat_safe * mask_3d

    # --- 3. Layer thickness and Jacobian ---
    J = compute_ocean_jacobian(
        eta_safe, H_bathy.real, z_coord, min_water_column_m=config.min_water_column_m,
    )
    h_k = compute_layer_thickness(
        eta_safe, H_bathy.real, z_coord, min_water_column_m=config.min_water_column_m,
    )

    # --- 4. EOS and hydrostatic pressure ---
    T_real = T.real
    S_real = S.real
    eos_fn = make_eos_fn(config.eos, getattr(config, 'eos_linear', None))
    rho, compression = boussinesq_density(
        T_real, S_real, h_k.real, eos_fn, rho_0, g, eta=eta_safe.real[..., jnp.newaxis])
    rho_prime = rho - rho_0

    # Baroclinic pressure perturbation (top-down cumsum) at the cell centres.
    # Its work equals the potential energy released by vertical fluxes that
    # carry the thickness-weighted interface density (step 13).
    dp_layer = rho_prime * g * h_k.real
    # The upper half of a layer is lighter than its centre.
    p_prime = (jnp.cumsum(dp_layer, axis=-1) - 0.5 * dp_layer
               - 0.125 * g * compression * h_k.real**2)

    # --- 5. Kinetic energy (pole-safe via oc2 transform) ---
    # KE·cos²φ avoids the 1/cos² singularity at the poles; the factor
    # is absorbed by sh_analysis_oc2_3d in the energy variable below.
    KE_cos2 = 0.5 * (u_cos.real**2 + v_cos.real**2)  # KE·cos²φ

    # --- 6. Absolute vorticity ---
    abs_vor = vor + grid.f[..., jnp.newaxis]

    # --- 7-8. Grid-to-grid spectral gradients & flux-form continuity divergence ---
    im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype) / a
    one_over_a = 1.0 / a

    # Grid-to-grid spectral gradient of (eta_safe, H_bathy, mask) in ONE fused
    # parity-split GEMM (zero n_sh scatter/gather).
    grad_x, grad_y = spectral_gradient_grid_3d(
        grid, jnp.stack([eta_safe, H_bathy.real, mask], axis=-1), op=_grad_op,
    )
    dsigma = z_coord.dz_ref / z_coord.H_max
    if has_eta_hd:
        hu_cos_pre = (h_k.real * u_cos - grad_phi_x * dsigma * cos_lat_3d) * mask_3d
        hv_cos_pre = (h_k.real * v_cos - grad_phi_y * dsigma * cos_lat_3d) * mask_3d
    else:
        hu_cos_pre = (h_k.real * u_cos) * mask_3d
        hv_cos_pre = (h_k.real * v_cos) * mask_3d
    # Direct grid-to-grid flux divergence: replaces oc2 + dmu + synthesis (3 SH
    # transforms) with ONE shared rfft + ONE fused parity GEMM + ONE irfft.
    div_hv_pre = spectral_flux_divergence_grid_3d(
        grid, hu_cos_pre, hv_cos_pre, op=_flux_div_op,
    ).real * mask_3d

    div_h_rev = div_hv_pre[..., ::-1]
    cumsum_rev = jnp.cumsum(div_h_rev, axis=-1)
    w_inner = -cumsum_rev[..., ::-1]
    # Pad with zero on the bottom — single Pad HLO op vs alloc-zeros
    # + concatenate.
    _pad_axes_w = ((0, 0),) * (w_inner.ndim - 1)
    w_euler = jnp.pad(w_inner, (*_pad_axes_w, (0, 1)))
    # z-star correction: subtract grid velocity so ẇ[0]=0, ẇ[nlev]=0.
    sigma = (z_coord.z_half_ref + z_coord.H_max) / z_coord.H_max
    deta_dt_local = w_euler[..., 0:1]
    w = w_euler - sigma * deta_dt_local

    # --- 9-12 & 15. Vorticity fluxes + energy + vertical advection + vdiff (1 shared rfft) ---
    A_vor = abs_vor * u_cos * mask_3d
    B_vor = abs_vor * v_cos * mask_3d

    # Continuity-paired like the tracers: column h*u closes (#2662).
    vert_adv_u = vertical_advection_ocean(u.real, w, z_coord, J.real, face="mean")
    vert_adv_v = vertical_advection_ocean(v.real, w, z_coord, J.real, face="mean")

    # Pressure over rho_0: baroclinic p' plus the depth-uniform g*eta (Boussinesq).
    pressure_potential = p_prime / rho_0 + (g * eta_safe)[..., jnp.newaxis]

    # Levels slope with the floor and the surface: grad_z p' = grad_s p'
    # + g rho' grad_s z, z = eta - depth of the cell centre.
    frac = 1.0 + (z_coord.z_half_ref[:-1] + z_coord.z_half_ref[1:]) / (2.0 * z_coord.H_max)
    b_prime = g * rho_prime / rho_0
    slope_u = -b_prime * (frac * grad_x[..., :1] + (frac - 1.0) * grad_x[..., 1:2])
    slope_v = -b_prime * (frac * grad_y[..., :1] + (frac - 1.0) * grad_y[..., 1:2])
    # Coast: mask grad(P) = grad(mask P) - P grad(mask); the first term is
    # the spectral one of step 10, the second is added here.
    vert_u_cos = ((vert_adv_u + slope_u) * mask_3d
                  + pressure_potential * grad_x[..., 2:3]) * cos_lat_3d
    vert_v_cos = ((vert_adv_v + slope_v) * mask_3d
                  + pressure_potential * grad_y[..., 2:3]) * cos_lat_3d

    KE_cos2_masked = KE_cos2 * mask_3d
    n_lat_o, n_lon_o, nlev_o = A_vor.shape
    oc2_dmu_fields = [A_vor, B_vor, vert_u_cos, vert_v_cos]
    if config.A_v > 0:
        # Hoist velocity vertical diffusion so its oc2/dmu analyses share the
        # single longitudinal rfft and Legendre GEMMs below.
        vel_uv = jnp.stack([u.real, v.real], axis=0)
        vdiff_uv = jax.vmap(
            lambda q: vertical_diffusion(q, z_coord, J.real, config.A_v),
            in_axes=0, out_axes=0,
        )(vel_uv)
        vdiff_u_cos = vdiff_uv[0] * mask_3d * cos_lat_3d
        vdiff_v_cos = vdiff_uv[1] * mask_3d * cos_lat_3d
        oc2_dmu_fields.extend([vdiff_u_cos, vdiff_v_cos])
    n_both_f = len(oc2_dmu_fields)
    _oc2_dmu_flat = jnp.stack(oc2_dmu_fields, axis=-1).reshape(
        n_lat_o, n_lon_o, nlev_o * n_both_f,
    )
    pres_hat, KE_oc2, (_both_oc2_flat, _both_dmu_flat), _ = sh_analysis_multi_3d(
        grid,
        plain=pressure_potential * mask_3d,
        oc2=KE_cos2_masked,
        oc2_dmu=_oc2_dmu_flat,
    )
    _both_oc2 = _both_oc2_flat.reshape(-1, nlev_o, n_both_f)
    _both_dmu = _both_dmu_flat.reshape(-1, nlev_o, n_both_f)
    A_vor_oc2 = _both_oc2[..., 0]
    B_vor_oc2 = _both_oc2[..., 1]
    vert_u_oc2 = _both_oc2[..., 2]
    vert_v_oc2 = _both_oc2[..., 3]
    A_vor_dmu = _both_dmu[..., 0]
    B_vor_dmu = _both_dmu[..., 1]
    vert_u_dmu = _both_dmu[..., 2]
    vert_v_dmu = _both_dmu[..., 3]

    flux_vor_div = im_over_a[:, jnp.newaxis] * A_vor_oc2 - one_over_a * B_vor_dmu
    flux_vor_curl = im_over_a[:, jnp.newaxis] * B_vor_oc2 + one_over_a * A_vor_dmu

    # --- 10. Energy variable: E = K + p'/rho_0 + g*eta ---
    E_hat = KE_oc2 + pres_hat

    # --- 11. Horizontal tendencies (combine flux + vert-advection) ---
    vert_vor = im_over_a[:, jnp.newaxis] * vert_v_oc2 + one_over_a * vert_u_dmu
    vert_div = im_over_a[:, jnp.newaxis] * vert_u_oc2 - one_over_a * vert_v_dmu
    dvor_hat = -flux_vor_div + vert_vor
    ddiv_hat = flux_vor_curl - grid.lap[:, jnp.newaxis] * E_hat + vert_div

    # --- 13. Tracer equations (vectorized over T, S) ---
    n_lat_t, n_lon_t = T_real.shape[:2]
    tracers_t = jnp.stack([T_real, S_real], axis=-1)  # (n_lat, n_lon, nlev, 2)

    _u_cos_t = tracers_t * hu_cos_pre[..., jnp.newaxis]
    _v_cos_t = tracers_t * hv_cos_pre[..., jnp.newaxis]
    if diffuses:
        h_cos = (h_k.real * cos_lat_3d * mask_3d)[..., jnp.newaxis]
        lat_u = h_cos * chi_x.reshape(tracers_t.shape)
        lat_v = h_cos * chi_y.reshape(tracers_t.shape)
        _u_cos_t, _v_cos_t = _u_cos_t - lat_u, _v_cos_t - lat_v
    _u_cos_flat = _u_cos_t.reshape(n_lat_t, n_lon_t, nlev_t * n_tr)
    _v_cos_flat = _v_cos_t.reshape(n_lat_t, n_lon_t, nlev_t * n_tr)
    # Diffusion's own divergence, for the potential energy it changes (step 17b)
    charge_diffusion = diffuses and config.frictional_heating
    if charge_diffusion:
        _u_cos_flat = jnp.concatenate([_u_cos_flat, lat_u.reshape(_u_cos_flat.shape)], axis=-1)
        _v_cos_flat = jnp.concatenate([_v_cos_flat, lat_v.reshape(_v_cos_flat.shape)], axis=-1)
    # Direct grid-to-grid flux divergence: replaces oc2 + dmu + synthesis with
    # ONE shared rfft + ONE fused parity GEMM + ONE irfft.
    _flux_div = spectral_flux_divergence_grid_3d(
        grid, _u_cos_flat, _v_cos_flat, op=_flux_div_op,
    ).real
    tracer_flux_div_t = _flux_div[..., :nlev_t * n_tr].reshape(
        n_lat_t, n_lon_t, nlev_t, n_tr)
    tracer_div_t = (
        (tracers_t * div_hv_pre[..., jnp.newaxis] - tracer_flux_div_t)
        / jnp.maximum(h_k.real, 1.0e-10)[..., jnp.newaxis] * mask_3d[..., jnp.newaxis]
    )  # (n_lat, n_lon, nlev, n_tr)
    tracer_vert_adv = jax.vmap(
        lambda q: vertical_advection_ocean(
            q, w, z_coord, J.real, face="thickness_mean"),
        in_axes=-1,
        out_axes=-1,
    )(tracers_t) * mask_3d[..., jnp.newaxis]

    tracer_grid_sum_t = tracer_div_t + tracer_vert_adv
    mixed = []      # contents [tracer m/s] that mixing moves
    if charge_diffusion:
        mixed.append(_flux_div[..., nlev_t * n_tr:].reshape(tracers_t.shape)
                     * mask_3d[..., jnp.newaxis])
    if config.K_v > 0:
        tracer_vdiff = jax.vmap(
            lambda q: vertical_diffusion(q, z_coord, J.real, config.K_v),
            in_axes=-1,
            out_axes=-1,
        )(tracers_t)
        tracer_grid_sum_t = tracer_grid_sum_t + tracer_vdiff * mask_3d[..., jnp.newaxis]
        mixed.append(h_k.real[..., jnp.newaxis] * tracer_vdiff)

    _dtr_grid_flat = tracer_grid_sum_t.reshape(
        n_lat_t, n_lon_t, nlev_t * n_tr,
    )
    # --- 15. Explicit viscosity/diffusion ---
    # Friction is summed on its own: its work returns as heat (step 17b).
    fric_vor = jnp.zeros_like(dvor_hat)
    fric_div = jnp.zeros_like(ddiv_hat)
    if config.A_h > 0:
        fric_vor = fric_vor + config.A_h * lap * state.vor_hat.data
        fric_div = fric_div + config.A_h * lap * state.div_hat.data

    if config.A_v > 0:
        vdiff_u_oc2, vdiff_v_oc2 = _both_oc2[..., 4], _both_oc2[..., 5]
        vdiff_u_dmu, vdiff_v_dmu = _both_dmu[..., 4], _both_dmu[..., 5]
        fric_vor = fric_vor + (
            im_over_a[:, jnp.newaxis] * vdiff_v_oc2
            + one_over_a * vdiff_u_dmu
        )
        fric_div = fric_div + (
            im_over_a[:, jnp.newaxis] * vdiff_u_oc2
            - one_over_a * vdiff_v_dmu
        )

    # --- 17. Spectral hyperdiffusion ---
    if config.hyperdiff_coeff > 0:
        def _hd(c, **kw):
            return spectral_hyperdiffusion_3d(
                grid, c, config.hyperdiff_coeff, config.hyperdiff_order, **kw)
        fric_vor = fric_vor + _hd(state.vor_hat.data, wind=True)
        fric_div = fric_div + _hd(state.div_hat.data, wind=True)
    dvor_hat = dvor_hat + fric_vor
    ddiv_hat = ddiv_hat + fric_div

    # --- 17b. Energy friction removes, as heat of the same water column ---
    if config.frictional_heating:
        depth = layer_depth(h_k.real, eta_safe.real)
        if has_eta_hd:
            E_col_hat = jnp.matmul(E_hat, dsigma, precision="highest")[:, jnp.newaxis]
            _im_e = (1j * grid.ms.astype(grid.Pnm.dtype)).astype(E_col_hat.dtype)[:, jnp.newaxis]
            fu_cos, fv_cos, _ex_raw, _ey_raw = sh_synthesis_uv_and_scalars_3d(
                grid, fric_vor, fric_div,
                scalars_pnm=_im_e * E_col_hat,
                scalars_hnm=E_col_hat,
            )
            e_x = _ex_raw[..., 0] / grad_denom[..., 0]
            e_y = -_ey_raw[..., 0] / grad_denom[..., 0]
            eta_hd_loss = (
                grad_phi_x[..., 0] * (e_x - jnp.sum(slope_u * dsigma, axis=-1))
                + grad_phi_y[..., 0] * (e_y - jnp.sum(slope_v * dsigma, axis=-1))
            )
        else:
            fu_cos, fv_cos = uv_from_vordiv_3d(grid, fric_vor, fric_div)
            eta_hd_loss = 0.0
        column_loss = (
            -jnp.sum(h_k.real * (u.real * fu_cos.real + v.real * fv_cos.real), axis=-1)
            / cos_lat_safe[..., 0]
            + eta_hd_loss
        )
        if mixed:               # what mixing lifts is taken from the heat
            column_loss = column_loss - potential_energy_of_mixing(
                tracers_t[..., 0], tracers_t[..., 1],
                *(sum(mixed)[..., i] for i in (0, 1)), h_k.real,
                depth, eos_fn, config.rho_0, config.g)
        dT_heat = column_loss / (jnp.sum(h_k.real, axis=-1) * column_heat_capacity(
            tracers_t[..., 0], tracers_t[..., 1], h_k.real, depth, eos_fn,
            config.rho_0, config.g))
        heat = jnp.broadcast_to(dT_heat[..., jnp.newaxis] * mask_3d, h_k.shape)
        _dtr_grid_flat = _dtr_grid_flat + jnp.stack(
            [heat, jnp.zeros_like(heat)], axis=-1).reshape(_dtr_grid_flat.shape)

    # --- 16. Free-surface tendency ---
    # Use flux-form continuity explicitly: dη/dt = -sum_k div(h_k * v_k).
    # This avoids the div(v)*h approximation error on deforming z-star layers.
    # Reuse ``div_hv_pre`` synthesized in section 7 above (same hu/hv
    # spectral coefficients, no need to synthesize twice — iter-78
    # Codex follow-up on the iter-77 flux-form fix).
    deta_dt_grid = -jnp.sum(div_hv_pre, axis=-1) * mask

    # Merge the deferred ``_dtr_grid_flat`` plain analysis with the
    # ``deta_dt_grid`` 2D analysis via ``jnp.concatenate`` along the
    # trailing axis: ``nlev*n_tr + 1`` slots.  ``sh_analysis_3d``
    # treats the trailing axis as a passive batch — same Loop 184
    # exploit as the spectral PE (dT, Phi, dlnps_dt) merge.  2 SH
    # analyses → 1.
    _dtr_eta_input = jnp.concatenate(
        [_dtr_grid_flat, deta_dt_grid[..., jnp.newaxis]], axis=-1,
    )  # (n_lat, n_lon, nlev*n_tr + 1)
    _dtr_eta_hat = sh_analysis_3d(grid, _dtr_eta_input)
    _dtr_sh_flat = _dtr_eta_hat[:, : nlev_t * n_tr]
    deta_hat = _dtr_eta_hat[:, nlev_t * n_tr]
    _dtr_sh = _dtr_sh_flat.reshape(_dtr_sh_flat.shape[0], nlev_t, n_tr)
    dtr_hat = jnp.moveaxis(_dtr_sh, -1, 0)

    dT_hat = dtr_hat[0]
    dS_hat = dtr_hat[1]

    # Return as same pytree structure
    return SpectralOceanState(
        vor_hat=state.vor_hat.replace(data=dvor_hat),
        div_hat=state.div_hat.replace(data=ddiv_hat),
        T_hat=state.T_hat.replace(data=dT_hat),
        S_hat=state.S_hat.replace(data=dS_hat),
        eta_hat=state.eta_hat.replace(data=deta_hat),
        H_bathy_hat=state.H_bathy_hat.replace(
            data=jnp.zeros_like(state.H_bathy_hat.data),
        ),
        land_mask_grid=state.land_mask_grid.replace(
            data=jnp.zeros_like(state.land_mask_grid.data),
        ),
    )


# ==============================================================================
# Model class
# ==============================================================================

class SpectralOceanModel(IntegrationMixin):
    """Spectral ocean model on the Gaussian grid.

    Uses SSP-RK3 for time integration of the full spectral tendencies.
    Unlike the finite-volume ocean core, this path is currently not
    split-explicit and does not apply barotropic subcycling.

    On Metal (Apple Silicon), SH transforms require complex128 which
    is unsupported on Metal GPU. The model auto-routes computation to
    CPU and transfers results back to Metal, matching the atmospheric
    spectral model pattern.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid with SH transform matrices.
    z_coord : OceanZStarCoordinate
        Vertical coordinate.
    config : SpectralOceanConfig, optional
        Model configuration.
    allow_unsupported_backend : bool
        If True, skip backend checks (for testing).
    """

    def __init__(
        self,
        grid: GaussianGrid,
        z_coord: OceanZStarCoordinate,
        config: SpectralOceanConfig | None = None,
        *,
        allow_unsupported_backend: bool = False,
    ):
        warnings.warn(
            "SpectralOceanModel is unsupported: land boundary handling "
            "in spectral space causes Gibbs ringing and unreliable masking. "
            "Use OceanModel (cubed-sphere), LatLonCGridOceanModel, or "
            "MPASOceanModel instead. See issue #99.",
            FutureWarning,
            stacklevel=2,
        )
        self.z_coord = z_coord
        self.config = config or SpectralOceanConfig()
        self._validate_config(self.config)
        self._use_cpu_for_spectral = False
        self._cpu_device = None
        self._default_device = None
        if self.config.n_barotropic_substeps != 1:
            warnings.warn(
                "SpectralOceanConfig.n_barotropic_substeps is currently ignored "
                "in SpectralOceanModel (unsplit spectral stepping).",
                RuntimeWarning,
                stacklevel=2,
            )

        if not jax.config.jax_enable_x64:
            msg = (
                "SpectralOceanModel requires float64/complex128 arithmetic. "
                "Set JAX_ENABLE_X64=True before importing JAX modules."
            )
            if allow_unsupported_backend:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            else:
                raise ValueError(msg)

        placement = place_spectral_grid(
            grid, allow_unsupported=allow_unsupported_backend
        )
        self.grid = placement.grid
        self._use_cpu_for_spectral = placement.use_cpu_for_spectral
        self._cpu_device = placement.cpu_device
        self._default_device = placement.default_device
        # Precompute parity-split grid-to-grid SH operators once so every step
        # reuses the contracted Legendre matrices without re-building at trace time.
        self._grad_op = spectral_gradient_grid_op(self.grid)
        self._flux_div_op = spectral_flux_divergence_grid_op(self.grid)

    @staticmethod
    def _validate_config(config: SpectralOceanConfig) -> None:
        """Validate spectral-ocean configuration ranges early."""
        nonnegative = {
            "A_h": config.A_h,
            "K_h": config.K_h,
            "A_v": config.A_v,
            "K_v": config.K_v,
            "hyperdiff_coeff": config.hyperdiff_coeff,
            "eta_hyperdiff_coeff": config.eta_hyperdiff_coeff,
        }
        for name, value in nonnegative.items():
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")

        if config.hyperdiff_order < 1:
            raise ValueError(
                "hyperdiff_order must be >= 1, got "
                f"{config.hyperdiff_order!r}",
            )
        if config.n_barotropic_substeps < 1:
            raise ValueError(
                "n_barotropic_substeps must be >= 1, got "
                f"{config.n_barotropic_substeps!r}",
            )
        if config.min_water_column_m <= 0.0:
            raise ValueError(
                "min_water_column_m must be > 0, got "
                f"{config.min_water_column_m!r}",
            )

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self, state: SpectralOceanState, dt: float,
    ) -> SpectralOceanState:
        """Advance one time step using SSP-RK3."""
        if self._use_cpu_for_spectral:
            result_cpu = self._advance(jax.device_put(state, self._cpu_device), dt)
            return jax.device_put(result_cpu, self._default_device)
        return self._advance(state, dt)

    @partial(jax.jit, static_argnums=(0,))
    def _step_on_cpu(
        self, state: SpectralOceanState, dt: float,
    ) -> SpectralOceanState:
        """Step without device transfers (for batched CPU integration on Metal)."""
        return self._advance(state, dt)

    def _advance(self, state: SpectralOceanState, dt: float) -> SpectralOceanState:
        tracers = ("T_hat", "S_hat")

        def tendency_fn(s):
            # the tendencies in the stored precision ...
            s = s._replace(**{x: getattr(s, x).astype(getattr(state, x).data.dtype)
                              for x in tracers})
            return spectral_ocean_tendencies(
                s, self.grid, self.z_coord, self.config,
                _grad_op=self._grad_op,
                _flux_div_op=self._flux_div_op,
            )
        # ... the sums of an fp32 run's tracers in double, with their remainders
        wide = tracer_remainder.whole(state, tracers)
        start = wide._replace(T_hat_lo=None, S_hat_lo=None)
        result = dispatch_integrator(start, tendency_fn, dt, self.config.time_integrator)
        if self.config.use_conservation_fixer:
            result = _spectral_conservation_fixer(
                result, start, self.grid, self.z_coord, self.config,
            )
        # fp64 coordinates promote an fp32 state inside the step
        result = tracer_remainder.settle(
            result._replace(T_hat_lo=wide.T_hat_lo, S_hat_lo=wide.S_hat_lo),
            state.T_hat.data.dtype, tracers)
        return match_leaf_dtypes(result, state)

    def integrate(
        self,
        state: SpectralOceanState,
        duration: float,
        dt: float,
        save_every: int = 1,
    ) -> tuple[SpectralOceanState, list[SpectralOceanState]]:
        """Integrate forward for a given duration.

        On Metal, batches CPU transfers: transfer state to CPU once,
        run all steps on CPU, then transfer results back to Metal.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")
        if duration < 0.0:
            raise ValueError(f"duration must be >= 0, got {duration!r}")
        if save_every < 1:
            raise ValueError(f"save_every must be >= 1, got {save_every!r}")
        n_steps = int(duration / dt)
        if duration > 0.0 and n_steps < 1:
            raise ValueError(
                "integration has zero steps; increase duration or reduce dt "
                f"(duration={duration!r}, dt={dt!r})",
            )

        if self._use_cpu_for_spectral:
            return self._integrate_on_cpu(state, n_steps, dt, save_every)

        trajectory = [state]
        for i in range(n_steps):
            state = self.step(state, dt)
            if (i + 1) % save_every == 0:
                trajectory.append(state)
        return state, trajectory

    def _integrate_on_cpu(self, state, n_steps, dt, save_every):
        """Batch integration on CPU: transfer once, not per step."""
        state_cpu = jax.device_put(state, self._cpu_device)
        trajectory_cpu = [state_cpu]

        for i in range(n_steps):
            state_cpu = self._step_on_cpu(state_cpu, dt)
            if (i + 1) % save_every == 0:
                trajectory_cpu.append(state_cpu)

        state_out = jax.device_put(state_cpu, self._default_device)
        trajectory_out = [
            jax.device_put(s, self._default_device) for s in trajectory_cpu
        ]
        return state_out, trajectory_out


# ==============================================================================
# Initialization
# ==============================================================================

def rest_state_spectral_ocean(
    grid: GaussianGrid,
    z_coord: OceanZStarCoordinate,
    T_water_init_C: float = 20.0,
    T_deep: float = 2.0,
    S_uniform: float = 35.0,
    H_max: float | None = None,
    land_lat_threshold: float = 80.0,
) -> SpectralOceanState:
    """Create a rest-state spectral ocean initial condition.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid.
    z_coord : OceanZStarCoordinate
        Vertical coordinate.
    T_water_init_C, T_deep : float
        Surface and deep temperature [degC].
    S_uniform : float
        Uniform salinity [PSU].
    H_max : float or None
        Ocean depth [m]; ``None`` (default) = the coordinate's own
        ``z_coord.H_max``.  Any other value squeezes every layer by
        ``H_max / z_coord.H_max``.
    land_lat_threshold : float
        Latitude threshold for land mask [degrees].
    """
    if H_max is None:
        H_max = float(z_coord.H_max)
    if H_max <= 0.0:
        raise ValueError(f"H_max must be > 0, got {H_max!r}")
    if land_lat_threshold < 0.0 or land_lat_threshold > 90.0:
        raise ValueError(
            "land_lat_threshold must be in [0, 90] degrees, "
            f"got {land_lat_threshold!r}",
        )
    for name, value in {
        "T_water_init_C": T_water_init_C,
        "T_deep": T_deep,
        "S_uniform": S_uniform,
    }.items():
        if not bool(jnp.isfinite(jnp.asarray(value))):
            raise ValueError(f"{name} must be finite, got {value!r}")

    nlev = z_coord.n_levels
    n_sh = grid.n_sh

    dims_3d = ("spectral", "level")
    dims_2d = ("spectral",)

    # Land mask in grid space — use a smooth tanh transition to avoid
    # Gibbs ringing at the land-ocean boundary in spectral space.
    lat_deg = jnp.abs(grid.lat2d) * (180.0 / jnp.pi)
    if land_lat_threshold >= 90.0:
        # No land: global ocean with uniform depth.
        mask = jnp.ones((grid.n_lat, grid.n_lon))
        H_bathy_grid = jnp.full((grid.n_lat, grid.n_lon), H_max)
    else:
        taper_width = 5.0  # degrees
        mask = 0.5 * (1.0 - jnp.tanh((lat_deg - land_lat_threshold) / taper_width))
        H_bathy_grid = 1.0 + (H_max - 1.0) * mask

    # Temperature profile (exponential stratification).  ``scale_depth``
    # comes from ``legoesm.ocean.eos`` (the canonical 1000 m e-folding
    # depth for ocean stratification) rather than a local literal —
    # iter-66 audit fix.
    T_profile = T_deep + (T_water_init_C - T_deep) * jnp.exp(z_coord.z_full_ref / scale_depth)
    T_grid = jnp.broadcast_to(
        T_profile[jnp.newaxis, jnp.newaxis, :],
        (grid.n_lat, grid.n_lon, nlev),
    )

    # Salinity
    S_grid = jnp.full(
        (grid.n_lat, grid.n_lon, nlev), S_uniform,
    )

    # Transform to spectral
    vor_hat = jnp.zeros((n_sh, nlev), dtype=jnp.complex128)
    div_hat = jnp.zeros((n_sh, nlev), dtype=jnp.complex128)
    T_hat = sh_analysis_3d(grid, T_grid.astype(jnp.float64))
    S_hat = sh_analysis_3d(grid, S_grid.astype(jnp.float64))
    eta_hat = jnp.zeros(n_sh, dtype=jnp.complex128)
    H_bathy_hat = sh_analysis(grid, H_bathy_grid.astype(jnp.float64))

    return tracer_remainder.seeded(SpectralOceanState(
        vor_hat=Field(data=vor_hat, name="vor_hat", dims=dims_3d, units="1/s"),
        div_hat=Field(data=div_hat, name="div_hat", dims=dims_3d, units="1/s"),
        T_hat=Field(data=T_hat, name="T_hat", dims=dims_3d, units="degC"),
        S_hat=Field(data=S_hat, name="S_hat", dims=dims_3d, units="PSU"),
        eta_hat=Field(data=eta_hat, name="eta_hat", dims=dims_2d, units="m"),
        H_bathy_hat=Field(data=H_bathy_hat, name="H_bathy_hat", dims=dims_2d, units="m"),
        land_mask_grid=Field(data=mask, name="land_mask", dims=("lat", "lon"), units=""),
    ), ("T_hat", "S_hat"))
