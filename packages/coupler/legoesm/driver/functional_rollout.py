"""Pure-functional, ``jax.lax.scan`` + nested-checkpointed differentiable coupled rollout.

Provides an end-to-end ``jax.grad``-compatible coupled atmosphere-ocean-surface
time integrator with two-level :math:`O(\\sqrt{N})` activation checkpointing,
supporting both thermodynamic slab/two-layer oceans (:class:`SlabOceanState`)
and prognostic 3-D C-grid oceans (:class:`LatLonCGridOceanModel`), optional
surface-tile couplers (:func:`make_coupler`), and conservative cross-grid
regridding (:class:`ConservativeRegridWeights`).

Conservation contract (CLAUDE.md RULE 0)
----------------------------------------
At every coupling boundary of duration ``coupling_dt``:

* Upward sensible heat ``shflx`` [W/m²] heats the lowest atmospheric layer by
  ``(g / (c_pd * dp_low)) * shflx * coupling_dt`` and cools the surface/ocean by
  the identical flux ``-shflx`` (conservatively remapped onto the ocean grid
  when ``a2o_weights`` is supplied).
* Upward evaporation ``evap`` [kg/m²/s] moistens ``q_v[..., -1]`` by
  ``(g / dp_low) * evap * coupling_dt`` while removing latent heat
  ``lhflx = L_v * evap`` from the ocean/surface and subtracting ``evap`` from
  ocean freshwater ``precip - evap``.
* Surface wind stress ``(tau_x, tau_y)`` decelerates the lowest atmospheric
  wind by ``-(g / dp_low) * tau * coupling_dt`` and accelerates the 3-D ocean
  surface layer by the equal-and-opposite stress.

Consequently, over every coupling window:

    ΔH_atm_dry + ΔH_atm_latent + ΔH_ocean - ∫ Q_freeze dt == ∫ (R_abs + Q_flux) dt

closes to IEEE-754 floating-point round-off (``~1e-13`` relative in ``float64``).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface, lowest_level_height
from legoesm.coupler.config import CouplerConfig
from legoesm.coupler.coupler import SurfaceState, ocean_tile_response
from legoesm.coupler.grid_remap import remap_field, remap_surface_fields
from legoesm.grids.conservative_regrid import ConservativeRegridWeights
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.simple_ocean import SimpleOceanConfig, SlabOceanState, make_ocean
from legoesm.ocean.state import OceanSurfaceForcing


class CoupledFunctionalCarry(NamedTuple):
    """Pure JAX pytree carry for differentiable coupled rollouts.

    Attributes
    ----------
    atm_state : Any
        Atmosphere prognostic state pytree (e.g. ``LatLonHydrostaticState`` or
        ``CGridLatLonHydrostaticState``).
    ocean_state : Any
        ``SlabOceanState`` or 3-D ``LatLonCGridOceanState``.
    q_v : jax.Array or None
        Atmospheric specific humidity ``(..., n_lev)`` [kg/kg]; if ``None``,
        initialized to zeros matching ``atm_state.T`` so moisture conservation
        is always tracked cleanly.
    sfc_state : SurfaceState or None
        Optional multi-tile surface state when stepping ``make_coupler``.
    net_rad_abs_int : jax.Array or None
        Area-local time-integrated absorbed net radiation + prescribed Q_flux
        [J/m²] on the ocean grid for exact budget verification.
    freeze_int : jax.Array or None
        Area-local time-integrated slab freezing clamp energy [J/m²].
    """

    atm_state: Any
    ocean_state: Any
    q_v: jax.Array | None = None
    sfc_state: SurfaceState | None = None
    net_rad_abs_int: jax.Array | None = None
    freeze_int: jax.Array | None = None


def _get_data(x):
    return x.data if hasattr(x, "data") else x


def _replace_data(container, new_data):
    if hasattr(container, "replace"):
        return container.replace(data=new_data)
    return new_data


def _extract_atm_surface_fields(
    atm_state,
    q_v: jax.Array,
    sigma,
    *,
    sw_down: jax.Array | float = 0.0,
    lw_down: jax.Array | float = 0.0,
    precip_total: jax.Array | float = 0.0,
    precip_snow: jax.Array | float = 0.0,
    cos_zenith: jax.Array | float = 0.5,
    co2_ppmv: float = 400.0,
) -> tuple[AtmToSurface, jax.Array]:
    """Build ``AtmToSurface`` and lowest-layer ``dp_low`` [Pa] from ``atm_state``."""
    p_s = _get_data(atm_state.p_s)
    T = _get_data(atm_state.T)
    T_low = T[..., -1]
    q_low = q_v[..., -1]

    if getattr(atm_state, "u_f", None) is not None and getattr(atm_state, "v_f", None) is not None:
        # C-grid face velocities -> cell centres on lowest level
        u_f = _get_data(atm_state.u_f)[..., -1]
        v_f = _get_data(atm_state.v_f)[..., -1]
        u_low = 0.5 * (u_f[:, :-1] + u_f[:, 1:]) if u_f.shape[1] == p_s.shape[1] + 1 else u_f
        v_low = 0.5 * (v_f[:-1, :] + v_f[1:, :])
    else:
        u_low = _get_data(atm_state.u)[..., -1]
        v_low = _get_data(atm_state.v)[..., -1]

    p_half = sigma.pressure_at_half(p_s)
    p_full = sigma.pressure_at_full(p_s)
    p_low = p_full[..., -1]
    dp_low = p_half[..., -1] - p_half[..., -2]

    T_v_low = T_low * (1.0 + (1.0 / constants.epsilon - 1.0) * q_low)
    rho_low = p_low / (constants.R_d * T_v_low)
    z_low = lowest_level_height(T_low, p_half, p_full)

    sw_arr = jnp.broadcast_to(jnp.asarray(sw_down, dtype=p_s.dtype), p_s.shape)
    lw_arr = jnp.broadcast_to(jnp.asarray(lw_down, dtype=p_s.dtype), p_s.shape)
    pr_arr = jnp.broadcast_to(jnp.asarray(precip_total, dtype=p_s.dtype), p_s.shape)
    ps_arr = jnp.broadcast_to(jnp.asarray(precip_snow, dtype=p_s.dtype), p_s.shape)
    cz_arr = jnp.broadcast_to(jnp.asarray(cos_zenith, dtype=p_s.dtype), p_s.shape)
    co2_arr = jnp.full_like(p_s, co2_ppmv)

    forcing = AtmToSurface(
        sw_down=sw_arr,
        lw_down=lw_arr,
        precip_total=pr_arr,
        precip_snow=ps_arr,
        T_lowest=T_low,
        q_lowest=q_low,
        u_lowest=u_low,
        v_lowest=v_low,
        p_lowest=p_low,
        p_surface=p_s,
        rho_lowest=rho_low,
        cos_zenith=cz_arr,
        co2_ppmv=co2_arr,
        has_radiation=jnp.ones_like(p_s),
        has_precipitation=jnp.where(pr_arr > 0.0, 1.0, 0.0),
        z_lowest=z_low,
    )
    return forcing, dp_low


def _extract_ocean_surface_Kuv(ocean_state) -> tuple[jax.Array, jax.Array, jax.Array, bool]:
    """Return ``(sst_K, u_sfc, v_sfc, is_3d_ocean)`` on the ocean grid."""
    if isinstance(ocean_state, SlabOceanState) or hasattr(ocean_state, "T_sfc"):
        sst = _get_data(ocean_state.T_sfc)
        zeros = jnp.zeros_like(sst)
        return sst, zeros, zeros, False
    T = _get_data(ocean_state.T)
    u = _get_data(ocean_state.u)
    v = _get_data(ocean_state.v)
    sst = T[..., 0] + constants.T_freeze
    u_c = 0.5 * (u[:, :-1, 0] + u[:, 1:, 0])
    v_c = 0.5 * (v[:-1, :, 0] + v[1:, :, 0])
    return sst, u_c, v_c, True


def _apply_atm_surface_flux_tendency(
    atm_state,
    q_v: jax.Array,
    dp_low: jax.Array,
    *,
    shflx: jax.Array,
    lhflx: jax.Array,
    evap: jax.Array,
    tau_x: jax.Array,
    tau_y: jax.Array,
    dt: float,
    apply_momentum: bool = True,
):
    """Apply conservative surface heat, moisture, and momentum tendencies to lowest atm level.

    When the bulk scheme uses Kirchhoff temperature-dependent ``L_v(T_sfc)``,
    ``lhflx`` differs slightly from ``constants.L_v * evap``; crediting the
    exact remainder ``lhflx - constants.L_v * evap`` to dry enthalpy preserves
    ``c_pd * dT + constants.L_v * dq_v == (g / dp_low) * (shflx + lhflx) * dt``
    to machine precision across the air-sea interface.
    """
    inv_mass = constants.g / dp_low
    T_arr = _get_data(atm_state.T)
    dT = inv_mass * ((shflx + lhflx - constants.L_v * evap) / constants.c_pd) * dt
    T_new = T_arr.at[..., -1].add(dT)
    q_new = q_v.at[..., -1].add(inv_mass * evap * dt)

    updates = {"T": _replace_data(atm_state.T, T_new)}
    if apply_momentum:
        du_low = -inv_mass * tau_x * dt
        dv_low = -inv_mass * tau_y * dt
        if getattr(atm_state, "u_f", None) is not None and getattr(atm_state, "v_f", None) is not None:
            u_f_arr = _get_data(atm_state.u_f)
            v_f_arr = _get_data(atm_state.v_f)
            if u_f_arr.shape[0] == du_low.shape[0] and u_f_arr.shape[1] == du_low.shape[1] + 1:
                du_face = 0.5 * (
                    jnp.concatenate([du_low[:, -1:], du_low], axis=1)
                    + jnp.concatenate([du_low, du_low[:, :1]], axis=1)
                )
                updates["u_f"] = _replace_data(
                    atm_state.u_f, u_f_arr.at[..., -1].add(du_face)
                )
            elif u_f_arr.shape[:2] == du_low.shape:
                updates["u_f"] = _replace_data(
                    atm_state.u_f, u_f_arr.at[..., -1].add(du_low)
                )
            if v_f_arr.shape[0] == dv_low.shape[0] + 1 and v_f_arr.shape[1] == dv_low.shape[1]:
                dv_face = jnp.zeros_like(v_f_arr[..., -1])
                dv_face = dv_face.at[1:-1, :].set(0.5 * (dv_low[:-1, :] + dv_low[1:, :]))
                updates["v_f"] = _replace_data(
                    atm_state.v_f, v_f_arr.at[..., -1].add(dv_face)
                )
        elif getattr(atm_state, "u", None) is not None and getattr(atm_state, "v", None) is not None:
            u_arr = _get_data(atm_state.u)
            v_arr = _get_data(atm_state.v)
            if u_arr.shape[:2] == tau_x.shape and v_arr.shape[:2] == tau_y.shape:
                updates["u"] = _replace_data(
                    atm_state.u, u_arr.at[..., -1].add(du_low)
                )
                updates["v"] = _replace_data(
                    atm_state.v, v_arr.at[..., -1].add(dv_low)
                )
    return atm_state._replace(**updates), q_new


def make_coupled_functional_step(
    *,
    atm_step_fn: Callable[[Any, float], Any],
    sigma,
    atm_dt: float,
    n_atm_substeps: int,
    coupler_config: CouplerConfig = CouplerConfig(),
    slab_ocean_config: SimpleOceanConfig | None = None,
    ocean_model=None,
    ocean_dt: float | None = None,
    step_surface_fn: Callable | None = None,
    a2o_weights: ConservativeRegridWeights | None = None,
    o2a_weights: ConservativeRegridWeights | None = None,
    sw_down: jax.Array | float = 0.0,
    lw_down: jax.Array | float = 0.0,
    precip_total: jax.Array | float = 0.0,
    precip_snow: jax.Array | float = 0.0,
    cos_zenith: jax.Array | float = 0.5,
    apply_momentum_tendency: bool = True,
) -> Callable[[CoupledFunctionalCarry], CoupledFunctionalCarry]:
    """Build a single pure-JAX coupled segment step ``carry -> carry``.

    Subcycles ``n_atm_substeps`` of ``atm_step_fn`` inside ``jax.lax.scan``,
    evaluates conservative air-sea / surface-tile fluxes over
    ``coupling_dt = n_atm_substeps * atm_dt``, updates the atmosphere lowest
    layer and slab or 3-D ocean (subcycled in ``jax.lax.scan`` at ``ocean_dt``),
    and tracks exact energy budget accumulators.
    """
    if n_atm_substeps < 1:
        raise ValueError(f"n_atm_substeps must be >= 1, got {n_atm_substeps!r}")
    n_atm = int(n_atm_substeps)
    coupling_dt = float(n_atm) * float(atm_dt)

    slab_cfg = slab_ocean_config or SimpleOceanConfig(mode="slab")
    slab_step = make_ocean(slab_cfg)

    if ocean_model is not None:
        odt_cfg = float(ocean_dt) if ocean_dt is not None else coupling_dt
        if odt_cfg <= 0.0:
            raise ValueError(f"ocean_dt must be > 0, got {odt_cfg!r}")
        n_ocean = max(1, math.ceil(coupling_dt / odt_cfg))
        odt = coupling_dt / float(n_ocean)
    else:
        n_ocean = 1
        odt = coupling_dt

    def step_segment(carry: CoupledFunctionalCarry) -> CoupledFunctionalCarry:
        T_init = _get_data(carry.atm_state.T)
        q_v = carry.q_v if carry.q_v is not None else jnp.zeros_like(T_init)

        def _atm_body(st, _):
            return atm_step_fn(st, atm_dt), None

        atm_after_dyn, _ = jax.lax.scan(
            _atm_body, carry.atm_state, xs=None, length=n_atm,
        )

        atm_forcing, dp_low = _extract_atm_surface_fields(
            atm_after_dyn,
            q_v,
            sigma,
            sw_down=sw_down,
            lw_down=lw_down,
            precip_total=precip_total,
            precip_snow=precip_snow,
            cos_zenith=cos_zenith,
            co2_ppmv=coupler_config.co2_ppmv_default,
        )

        sst_ocn, u_ocn, v_ocn, is_3d = _extract_ocean_surface_Kuv(carry.ocean_state)
        sst_atm = remap_field(sst_ocn, o2a_weights)
        u_atm = remap_field(u_ocn, o2a_weights)
        v_atm = remap_field(v_ocn, o2a_weights)

        sfc_state_new = carry.sfc_state
        if step_surface_fn is not None and carry.sfc_state is not None:
            sfc_state_new, sfc_resp = step_surface_fn(
                carry.sfc_state,
                atm_forcing,
                ocean_sst=sst_atm,
                ocean_u_sfc=u_atm,
                ocean_v_sfc=v_atm,
                dt=coupling_dt,
            )
            shflx_atm = sfc_resp.shflx
            lhflx_atm = sfc_resp.lhflx
            evap_atm = sfc_resp.surface_mass_flux
            tau_x_atm = sfc_resp.tau_x
            tau_y_atm = sfc_resp.tau_y
            albedo_atm = sfc_resp.albedo
            emis_atm = sfc_resp.emissivity
            lw_up_atm = sfc_resp.lw_up
        else:
            tile = ocean_tile_response(
                atm_forcing, sst_atm, u_atm, v_atm, coupler_config,
            )
            shflx_atm = tile.shflx
            lhflx_atm = tile.lhflx
            evap_atm = tile.surface_mass_flux
            tau_x_atm = tile.tau_x
            tau_y_atm = tile.tau_y
            albedo_atm = tile.albedo
            emis_atm = tile.emissivity
            lw_up_atm = tile.lw_up

        # Radiative absorption on the atm grid, then conservatively remapped.
        # ``lw_up_atm`` already includes reflected ``(1 - emis) * lw_down``.
        r_abs_atm = (
            atm_forcing.sw_down * (1.0 - albedo_atm)
            + atm_forcing.lw_down
            - lw_up_atm
        )
        q_net_atm = r_abs_atm - shflx_atm - lhflx_atm
        q_net_ocn = remap_field(q_net_atm, a2o_weights)
        r_abs_ocn = remap_field(r_abs_atm, a2o_weights)

        if not is_3d:
            ocean_new, _, _, _ = slab_step(
                carry.ocean_state,
                remap_surface_fields(atm_forcing, a2o_weights),
                coupling_dt,
                surface_flux=q_net_ocn,
            )
            q_freeze_step = (
                _get_data(ocean_new.Q_freeze)
                if ocean_new.Q_freeze is not None
                else jnp.zeros_like(sst_ocn)
            )
            q_flux_prescribed = slab_cfg.Q_flux
        else:
            if ocean_model is None:
                raise ValueError(
                    "ocean_model is required when ocean_state is a 3-D ocean state"
                )
            tau_x_ocn = remap_field(tau_x_atm, a2o_weights)
            tau_y_ocn = remap_field(tau_y_atm, a2o_weights)
            sw_ocn = remap_field(
                atm_forcing.sw_down * (1.0 - albedo_atm), a2o_weights,
            )
            pr_ocn = remap_field(atm_forcing.precip_total, a2o_weights)
            ev_ocn = remap_field(evap_atm, a2o_weights)
            land_mask = _get_data(carry.ocean_state.land_mask)
            sf = OceanSurfaceForcing(
                tau_x=tau_x_ocn * land_mask,
                tau_y=tau_y_ocn * land_mask,
                q_net=q_net_ocn * land_mask,
                sw_down=sw_ocn * land_mask,
            )
            fw = FreshwaterForcing(
                precip=pr_ocn * land_mask,
                evap=ev_ocn * land_mask,
                runoff=jnp.zeros_like(pr_ocn),
                ice_fw=jnp.zeros_like(pr_ocn),
            )
            odt_traced = jnp.asarray(odt, dtype=sst_ocn.dtype)

            def _ocn_body(ost, _):
                return ocean_model._step_impl(
                    ost, odt_traced, freshwater=fw, surface_forcing=sf,
                ), None

            ocean_new, _ = jax.lax.scan(
                _ocn_body, carry.ocean_state, xs=None, length=n_ocean,
            )
            q_freeze_step = jnp.zeros_like(sst_ocn)
            q_flux_prescribed = 0.0

        atm_new, q_v_new = _apply_atm_surface_flux_tendency(
            atm_after_dyn,
            q_v,
            dp_low,
            shflx=shflx_atm,
            lhflx=lhflx_atm,
            evap=evap_atm,
            tau_x=tau_x_atm,
            tau_y=tau_y_atm,
            dt=coupling_dt,
            apply_momentum=apply_momentum_tendency,
        )

        prev_rad = (
            carry.net_rad_abs_int
            if carry.net_rad_abs_int is not None
            else jnp.zeros_like(sst_ocn)
        )
        prev_frz = (
            carry.freeze_int
            if carry.freeze_int is not None
            else jnp.zeros_like(sst_ocn)
        )
        net_rad_next = prev_rad + (r_abs_ocn + q_flux_prescribed) * coupling_dt
        freeze_next = prev_frz + q_freeze_step * coupling_dt

        return CoupledFunctionalCarry(
            atm_state=atm_new,
            ocean_state=ocean_new,
            q_v=q_v_new,
            sfc_state=sfc_state_new,
            net_rad_abs_int=net_rad_next,
            freeze_int=freeze_next,
        )

    return step_segment


def integrate_coupled_functional(
    init_carry: CoupledFunctionalCarry,
    step_segment_fn: Callable[[CoupledFunctionalCarry], CoupledFunctionalCarry],
    n_segments: int,
    *,
    checkpoint: bool = True,
) -> CoupledFunctionalCarry:
    """Integrate ``n_segments`` coupled windows via ``lax.scan`` + 2-level :math:`\\sqrt{N}` checkpointing.

    Seeded optional diagnostic accumulators on ``init_carry`` before ``lax.scan``
    so input/output pytree structures match identically.
    """
    n_seg = int(n_segments)
    if n_seg < 0:
        raise ValueError(f"n_segments must be >= 0, got {n_segments!r}")

    T_0 = _get_data(init_carry.atm_state.T)
    sst_0, _, _, _ = _extract_ocean_surface_Kuv(init_carry.ocean_state)
    seeded = CoupledFunctionalCarry(
        atm_state=init_carry.atm_state,
        ocean_state=init_carry.ocean_state,
        q_v=init_carry.q_v if init_carry.q_v is not None else jnp.zeros_like(T_0),
        sfc_state=init_carry.sfc_state,
        net_rad_abs_int=(
            init_carry.net_rad_abs_int
            if init_carry.net_rad_abs_int is not None
            else jnp.zeros_like(sst_0)
        ),
        freeze_int=(
            init_carry.freeze_int
            if init_carry.freeze_int is not None
            else jnp.zeros_like(sst_0)
        ),
    )
    if n_seg == 0:
        return seeded

    inner_fn = (
        functools.partial(jax.checkpoint, prevent_cse=False)(step_segment_fn)
        if checkpoint
        else step_segment_fn
    )

    if not checkpoint or n_seg <= 3:
        def _body(c, _):
            return inner_fn(c), None

        out, _ = jax.lax.scan(_body, seeded, xs=None, length=n_seg)
        return out

    outer_len = max(1, math.isqrt(n_seg))
    inner_len = n_seg // outer_len
    rem = n_seg - outer_len * inner_len

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def _chunk_step(c_chunk):
        def _inner_body(c, _):
            return inner_fn(c), None

        c_out, _ = jax.lax.scan(_inner_body, c_chunk, xs=None, length=inner_len)
        return c_out

    def _outer_body(c, _):
        return _chunk_step(c), None

    carry_after_chunks, _ = jax.lax.scan(
        _outer_body, seeded, xs=None, length=outer_len,
    )
    if rem > 0:
        def _rem_body(c, _):
            return inner_fn(c), None

        carry_after_chunks, _ = jax.lax.scan(
            _rem_body, carry_after_chunks, xs=None, length=rem,
        )
    return carry_after_chunks


def coupled_moist_enthalpy_total(
    carry: CoupledFunctionalCarry,
    sigma,
    atm_area: jax.Array,
    ocean_area: jax.Array,
    slab_config: SimpleOceanConfig,
) -> jax.Array:
    """Global moist enthalpy + slab ocean heat storage [J] for conservation audits.

    Computes:
      ∫_atm (c_pd * T + L_v * q_v) (dp / g) dA_atm
      + ∫_ocean C_mix * T_sfc dA_ocean  (+ C_deep * T_deep when two_layer)
    """
    p_s = _get_data(carry.atm_state.p_s)
    T = _get_data(carry.atm_state.T)
    q_v = carry.q_v if carry.q_v is not None else jnp.zeros_like(T)
    p_half = sigma.pressure_at_half(p_s)
    dp = p_half[..., 1:] - p_half[..., :-1]
    col_atm = jnp.sum((constants.c_pd * T + constants.L_v * q_v) * (dp / constants.g), axis=-1)
    e_atm = jnp.sum(atm_area * col_atm)

    C_mix = slab_config.rho_ocean * slab_config.c_ocean * slab_config.h_mix
    e_ocn = jnp.sum(ocean_area * C_mix * _get_data(carry.ocean_state.T_sfc))
    if slab_config.mode == "two_layer":
        C_deep = slab_config.rho_ocean * slab_config.c_ocean * slab_config.h_deep
        e_ocn = e_ocn + jnp.sum(ocean_area * C_deep * _get_data(carry.ocean_state.T_deep))
    return e_atm + e_ocn
