"""Apply Holland-Jenkins ice-shelf basal melt to the ocean state.

Routes the per-cell basal-melt computation from
:func:`legoesm.ocean.physics.ice_shelf.compute_basal_melt` into the
ocean column at cavity cells.

Effects per step (at the cavity cell containing the ice base):

* Cavity ambient ``(T, S)`` is read from the layer that contains the
  ice-base depth (``ice_draft_m``).  Antarctic shelves with 200 –
  1500 m drafts therefore see realistic Circumpolar Deep Water
  ambient, not the surface mixed-layer temperature.
* Heat extracted from that draft layer cools its in-situ T.
* Virtual-salt dilution of that draft layer freshens its in-situ S.
* Free surface ``η`` rises by ``F_FW · dt / ρ_0`` (barotropic mass
  response — net freshwater addition raises sea level).

Lat-lon C-grid + MPAS counterparts.  Driver supplies a static
``ice_shelf_mask`` (1 = cavity cell, 0 = no shelf) + ``ice_draft_m``
field giving the local ice-base depth that converts to the
hydrostatic pressure inside the basal-melt parameterisation AND
picks the cavity-ambient layer index.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.ocean.physics.ice_shelf import (
    IceShelfConfig,
    compute_basal_melt,
    ice_base_pressure_dbar,
)


def _ice_base_layer_index(
    draft_m: np.ndarray | jnp.ndarray, dz_ref: np.ndarray | jnp.ndarray,
) -> jnp.ndarray:
    """Per-cell layer index ``k`` containing the ice base (pure JAX)."""
    dz_j = jnp.asarray(dz_ref)
    if dz_j.ndim != 1:
        raise ValueError(
            f"_ice_base_layer_index: dz_ref must be 1-D, got "
            f"shape {dz_j.shape}"
        )
    draft_j = jnp.asarray(draft_m, dtype=dz_j.dtype)
    z_iface = jnp.concatenate([jnp.zeros((1,), dtype=dz_j.dtype), jnp.cumsum(dz_j)])
    # ``searchsorted(side='right')`` gives the count of interfaces
    # strictly <= draft; subtract 1 for the cell-centred layer index.
    k = jnp.searchsorted(z_iface, draft_j, side="right") - 1
    return jnp.clip(k, 0, dz_j.shape[0] - 1).astype(jnp.int32)


def _basal_melt_core(
    T_arr, S_arr, eta_arr, land_mask, mask, draft, dz_ref,
    *, dt: float, rho_0: float, c_p: float, config: IceShelfConfig,
):
    """Pure-JAX device-resident Holland-Jenkins basal-melt update (lat-lon & MPAS)."""
    T_dtype = T_arr.dtype
    S_dtype = S_arr.dtype
    eta_dtype = eta_arr.dtype
    work_dtype = jnp.result_type(T_dtype, S_dtype, eta_dtype)

    T_w = T_arr.astype(work_dtype)
    S_w = S_arr.astype(work_dtype)
    eta_w = eta_arr.astype(work_dtype)
    active_bool = (mask > 0.0) & (land_mask > 0.0)
    active = jnp.where(active_bool, mask.astype(work_dtype) * land_mask.astype(work_dtype), 0.0)
    nlev = S_w.shape[-1]
    dz_geom = dz_ref[:nlev]
    # Keep geometry precision for interface searchsorted so fp32 tracers do not
    # shift a draft lying just below a layer interface into the next layer.
    draft_safe_geom = jnp.where(active_bool, draft, 0.0)
    k_draft = _ice_base_layer_index(draft_safe_geom, dz_geom)
    k_exp = k_draft[..., None]
    T_amb = jnp.take_along_axis(T_w, k_exp, axis=-1)[..., 0]
    S_amb = jnp.take_along_axis(S_w, k_exp, axis=-1)[..., 0]
    # Sanitize inactive cells before compute_basal_melt so NaN fills cannot
    # contaminate forward diagnostics or reverse-mode AD.
    T_amb_safe = jnp.where(active_bool, T_amb, 0.0)
    S_amb_safe = jnp.where(active_bool, S_amb, 35.0)
    draft_safe = jnp.where(active_bool, draft.astype(work_dtype), 0.0)
    p_ice = ice_base_pressure_dbar(draft_safe)

    melt = compute_basal_melt(T_amb_safe, S_amb_safe, p_ice, config=config)
    m_dot = jnp.where(active_bool, melt.m_dot_m_s.astype(work_dtype) * active, 0.0)
    fw = jnp.where(active_bool, melt.freshwater_to_ocean.astype(work_dtype) * active, 0.0)
    Q = jnp.where(active_bool, melt.heat_extracted_from_ocean.astype(work_dtype) * active, 0.0)

    eta_new = jnp.where(active_bool, eta_w + fw / rho_0 * dt, eta_w).astype(eta_dtype)

    lev_idx = jnp.arange(nlev, dtype=k_draft.dtype)
    update_mask = active_bool[..., None] & (lev_idx == k_exp)
    dz_w = dz_geom.astype(work_dtype)
    dz_draft = jnp.maximum(dz_w[k_draft], 1.0e-6)
    dS_at_k = -S_amb_safe * fw / (rho_0 * dz_draft) * dt
    dT_at_k = -Q * dt / (rho_0 * c_p * dz_draft)
    S_new = jnp.where(update_mask, S_w + dS_at_k[..., None], S_w).astype(S_dtype)
    T_new = jnp.where(update_mask, T_w + dT_at_k[..., None], T_w).astype(T_dtype)
    return T_new, S_new, eta_new, m_dot, fw, Q, k_draft


def apply_ice_shelf_basal_step(
    state,
    *,
    ice_shelf_mask: np.ndarray | jnp.ndarray,
    ice_draft_m: np.ndarray | jnp.ndarray,
    z_coord,
    dt: float,
    config: IceShelfConfig,
    rho_0: float | None = None,
    c_p: float | None = None,
) -> tuple[object, dict]:
    """Apply one timestep of ice-shelf basal melt to a lat-lon C-grid state.

    Reads ambient ``(T_top, S_top)`` from the surface layer at cavity
    cells.  Computes the basal-melt rate ``ṁ`` via the configured
    scheme.  Effects per step:

    * Freshwater into ocean: ``F_FW = ρ_ice · ṁ`` [kg/m²/s] adds to
      ``η`` (``dη = F_FW · dt / ρ_0``) and dilutes top-layer S via
      virtual-salt.
    * Heat extracted from ocean: ``Q = ρ_w · c_w · γ_T · (T_a − T_b)``
      cools the top-layer T by ``dT = −Q · dt / (ρ_0 · c_p · dz_0)``.

    Parameters
    ----------
    state : LatLonCGridOceanState
    ice_shelf_mask : array ``(n_lat, n_lon)`` of {0, 1}
        1 = ice-shelf cavity cell.  Land + open-water cells = 0.
    ice_draft_m : array ``(n_lat, n_lon)``
        Depth of the ice-shelf base [m, positive down].  Used for the
        in-situ freezing point ``T_f(S, p)``.
    z_coord : OceanZStarCoordinate / OceanPartialCellCoordinate
    dt : float
        Time step [s].
    config : :class:`IceShelfConfig`
        Must have ``enabled=True``; ``enabled=False`` short-circuits.
    rho_0, c_p : float, optional
        Reference seawater density [kg/m³] + heat capacity
        [J/(kg·K)].  Default ``constants.rho_ocean`` / ``constants.c_sw``.

    Returns
    -------
    new_state : same type as input
    diagnostics : dict
        ``"m_dot_m_s"``, ``"freshwater_kg_m2_s"``,
        ``"heat_extracted_W_m2"`` — per-cell fields for diagnostics.
    """
    if not config.enabled:
        zero = jnp.zeros_like(state.land_mask.data)
        return state, {
            "m_dot_m_s": zero,
            "freshwater_kg_m2_s": zero,
            "heat_extracted_W_m2": zero,
            "ice_base_layer_idx": jnp.zeros_like(
                state.land_mask.data, dtype=jnp.int32,
            ),
        }
    if rho_0 is None:
        rho_0 = float(constants.rho_ocean)
    if c_p is None:
        c_p = float(constants.c_sw)

    T_new, S_new, eta_new, m_dot, fw, Q, k_draft = _basal_melt_core(
        jnp.asarray(state.T.data),
        jnp.asarray(state.S.data),
        jnp.asarray(state.eta.data),
        jnp.asarray(state.land_mask.data),
        jnp.asarray(ice_shelf_mask),
        jnp.asarray(ice_draft_m),
        jnp.asarray(z_coord.dz_ref),
        dt=dt, rho_0=rho_0, c_p=c_p, config=config,
    )
    new_state = state._replace(
        S=state.S.replace(data=S_new),
        T=state.T.replace(data=T_new),
        eta=state.eta.replace(data=eta_new),
    )
    diagnostics = {
        "m_dot_m_s": m_dot,
        "freshwater_kg_m2_s": fw,
        "heat_extracted_W_m2": Q,
        "ice_base_layer_idx": k_draft,
    }
    return new_state, diagnostics


def apply_ice_shelf_basal_step_mpas(
    state,
    *,
    ice_shelf_mask: np.ndarray | jnp.ndarray,
    ice_draft_m: np.ndarray | jnp.ndarray,
    z_coord,
    dt: float,
    config: IceShelfConfig,
    rho_0: float | None = None,
    c_p: float | None = None,
) -> tuple[object, dict]:
    """MPAS counterpart of :func:`apply_ice_shelf_basal_step`.

    Expects ``state.S.data`` and ``state.T.data`` shape
    ``(nCells, nlev)``; ``state.eta.data`` and
    ``state.land_mask.data`` shape ``(nCells,)``.  ``ice_shelf_mask``
    + ``ice_draft_m`` are 1-D ``(nCells,)``.  Same three-equation /
    linear basal-melt convention as the lat-lon path.
    """
    if not config.enabled:
        zero = jnp.zeros_like(state.land_mask.data)
        return state, {
            "m_dot_m_s": zero,
            "freshwater_kg_m2_s": zero,
            "heat_extracted_W_m2": zero,
            "ice_base_layer_idx": jnp.zeros_like(
                state.land_mask.data, dtype=jnp.int32,
            ),
        }
    if rho_0 is None:
        rho_0 = float(constants.rho_ocean)
    if c_p is None:
        c_p = float(constants.c_sw)

    mask = jnp.asarray(ice_shelf_mask)
    draft = jnp.asarray(ice_draft_m)
    land_mask = jnp.asarray(state.land_mask.data)
    S_arr = jnp.asarray(state.S.data)
    T_arr = jnp.asarray(state.T.data)
    eta_arr = jnp.asarray(state.eta.data)
    # Validate every 1-D cell-axis input matches the MPAS contract:
    # ``S/T`` are ``(nCells, nlev)``; ``eta``, ``land_mask``,
    # ``ice_shelf_mask``, ``ice_draft_m`` are ``(nCells,)``.
    if mask.ndim != 1:
        raise ValueError(
            "apply_ice_shelf_basal_step_mpas: ice_shelf_mask must be 1-D, "
            f"got shape {mask.shape}"
        )
    nC = mask.shape[0]
    if (
        draft.shape != mask.shape
        or land_mask.shape != mask.shape
        or eta_arr.shape != mask.shape
    ):
        raise ValueError(
            "apply_ice_shelf_basal_step_mpas: cell-axis shapes mismatch — "
            f"mask {mask.shape}, draft {draft.shape}, "
            f"land_mask {land_mask.shape}, eta {eta_arr.shape}"
        )
    if S_arr.ndim != 2 or T_arr.shape != S_arr.shape or S_arr.shape[0] != nC:
        raise ValueError(
            "apply_ice_shelf_basal_step_mpas: state.S/T must be "
            f"(nCells={nC}, nlev), got S {S_arr.shape}, T {T_arr.shape}"
        )

    T_new, S_new, eta_new, m_dot, fw, Q, k_draft = _basal_melt_core(
        T_arr, S_arr, eta_arr, land_mask, mask, draft,
        jnp.asarray(z_coord.dz_ref),
        dt=dt, rho_0=rho_0, c_p=c_p, config=config,
    )
    new_state = state._replace(
        S=state.S.replace(data=S_new),
        T=state.T.replace(data=T_new),
        eta=state.eta.replace(data=eta_new),
    )
    diagnostics = {
        "m_dot_m_s": m_dot,
        "freshwater_kg_m2_s": fw,
        "heat_extracted_W_m2": Q,
        "ice_base_layer_idx": k_draft,
    }
    return new_state, diagnostics


def apply_isf_prescribed_melt_step(
    state,
    *,
    fwf_kg_m2_s,
    zmin_m,
    zmax_m,
    dz_live,
    wet_cell,
    dt: float,
    rho_0: float | None = None,
    c_sw: float | None = None,
    L_fus: float | None = None,
    config: IceShelfConfig | None = None,
):
    """One explicit step of the NEMO ISF 'spe' prescribed melt (isfparmlt).

    Thin grid-agnostic wrapper around
    :func:`legoesm.ocean.physics.ice_shelf.isf_prescribed_melt_tendencies`
    (the ORCA1 ``cn_isfpar_mlt='spe'`` parametrised-cavity deposit over
    the ``[zmin, zmax]`` band), mirroring ``apply_geothermal_step``:
    ``T/S <- T/S + dt * tendency``, ``eta <- eta + dt * eta_dot``.
    Works for any state whose ``T`` has shape ``(..., nlev)``.

    Budget note: melt genuinely freshens the ocean (total virtual salt
    decreases) and adds volume through ``eta``; a run with the global
    ``fix_salt``/``fix_volume`` conservation fixers on will cancel the
    global-mean of this real flux — leave them off (the OMIP CORE-II
    recipe does) or account for it in the freshwater-budget correction.

    DEVIATIONS from NEMO (documented, tracked as follow-up): (a) NEMO
    injects the melt VOLUME as a 3-D divergence source over the TBL
    (isf_hdiv_mlt) — here the salinity effect is the standard
    virtual-salt approximation of that volume route and the barotropic
    part is a 2-D ``eta`` source; (b) NEMO's nn_fwb=1 freshwater-budget
    correction includes −fwfisf_par — our surface-channel normalization
    does not see this post-step flux (residual global freshening
    ~4e-5 PSU/yr at the Depoorter total).

    ``fwf_kg_m2_s`` is the melt freshwater INTO the ocean (>= 0, NEMO
    ``sornfisf``); ``zmin_m``/``zmax_m`` the injection band [m, +down].
    """
    from legoesm.ocean.physics.ice_shelf import isf_prescribed_melt_tendencies

    rho0 = constants.rho_ocean if rho_0 is None else rho_0
    # NEMO isf constants (codex r3 #2): rcp (TEOS-10 heat capacity) and
    # the ISF-SPECIFIC latent heat rLfusisf = 0.334e6 from isf_oce.F90
    # (deliberately not phycst rLfus).
    cp = float(constants.c_p_seawater) if c_sw is None else c_sw
    lf = float(constants.L_fus_isf_nemo) if L_fus is None else L_fus
    cfg = IceShelfConfig() if config is None else config

    dT_dt, dS_dt, eta_dot = isf_prescribed_melt_tendencies(
        state.S.data, dz_live, wet_cell,
        fwf_kg_m2_s, zmin_m, zmax_m,
        rho_0=rho0, c_sw=cp, L_fus=lf, config=cfg,
    )
    T0 = jnp.asarray(state.T.data)
    S0 = jnp.asarray(state.S.data)
    eta0 = jnp.asarray(state.eta.data)
    return state._replace(
        T=state.T.replace(data=(T0 + dt * dT_dt).astype(T0.dtype)),
        S=state.S.replace(data=(S0 + dt * dS_dt).astype(S0.dtype)),
        eta=state.eta.replace(data=(eta0 + dt * eta_dot).astype(eta0.dtype)),
    )
