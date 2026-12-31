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
* Prescribed precipitation ``precip_total`` leaves ``q_v[..., -1]`` over wet
  cells, condensing there (heating by ``L_v * precip``) so it leaves at zero
  moist enthalpy, and enters the ocean freshwater (or ``slab_water_int``).
* A 3-D ocean also takes the heat of that water (rain and snow at the lowest
  level's temperature, snow with its heat of fusion, evaporation at the SST;
  :func:`legoesm.coupler.ocean_forcing.surface_water_heat`), and the lowest
  layer loses the same.  A slab ocean stores no water: its water has no heat.
* Surface wind stress ``(tau_x, tau_y)`` changes the lowest atmospheric
  momentum by ``tau * coupling_dt`` per unit area and the ocean by the
  equal-and-opposite stress (or ``slab_momentum_int``).  Kinetic energy the
  layer loses beyond the work done on the surface current is returned as heat.

Consequently, over every coupling window (slab ocean, ocean at rest):

    ΔH_atm_dry + ΔH_atm_latent + ΔKE_atm + ΔH_ocean - ∫ Q_freeze dt == ∫ (R_abs + Q_flux) dt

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
from legoesm.coupler.ocean_forcing import ocean_heat_capacity, surface_water_heat
from legoesm.grids.conservative_regrid import ConservativeRegridWeights
from legoesm.ocean.dynamics.sharded_ocean_step import single_device_step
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
    slab_water_int : jax.Array or None
        Atmosphere-grid time-integrated water into the slab, ``∫(P - E) dt``
        [kg/m²]; zero for a 3-D ocean, which stores its own freshwater.
    slab_momentum_int : jax.Array or None
        Atmosphere-grid time-integrated momentum into the slab, ``∫ -tau dt``
        [N s/m²], shape ``(2, ...)`` for (x, y); zero for a 3-D ocean.
    """

    atm_state: Any
    ocean_state: Any
    q_v: jax.Array | None = None
    sfc_state: SurfaceState | None = None
    net_rad_abs_int: jax.Array | None = None
    freeze_int: jax.Array | None = None
    slab_water_int: jax.Array | None = None
    slab_momentum_int: jax.Array | None = None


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
        # C-grid face velocities (u_f / v_f) -> cell centres on lowest level
        u_f = _get_data(atm_state.u_f)[..., -1]
        v_f = _get_data(atm_state.v_f)[..., -1]
        u_low = 0.5 * (u_f[:, :-1] + u_f[:, 1:]) if u_f.shape[1] == p_s.shape[1] + 1 else u_f
        v_low = 0.5 * (v_f[:-1, :] + v_f[1:, :]) if v_f.shape[0] == p_s.shape[0] + 1 else v_f
    else:
        # Native CGridLatLonHydrostaticState stores staggered faces on u/v directly
        u_raw = _get_data(atm_state.u)[..., -1]
        v_raw = _get_data(atm_state.v)[..., -1]
        u_low = 0.5 * (u_raw[:, :-1] + u_raw[:, 1:]) if u_raw.shape[1] == p_s.shape[1] + 1 else u_raw
        v_low = 0.5 * (v_raw[:-1, :] + v_raw[1:, :]) if v_raw.shape[0] == p_s.shape[0] + 1 else v_raw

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


def _cgrid_face_impulse(impulse, mass, axis):
    """Cell impulses [N s] and column masses [kg] -> (face impulse, face mass) on
    the INTERIOR faces along ``axis``: each cell gives half its impulse to each
    adjacent face.  ``axis=1`` is periodic (n faces, face i between cells i-1
    and i); ``axis=0`` has pole walls, so a pole row gives ALL of its impulse to
    its single interior face (faces 1..n-1).  Face impulses sum exactly to the
    cell impulses, and face mass is half of each neighbour's mass."""
    if axis == 1:
        return (0.5 * (jnp.roll(impulse, 1, axis=1) + impulse),
                0.5 * (jnp.roll(mass, 1, axis=1) + mass))
    north = (0.5 * impulse).at[0].set(impulse[0])
    south = (0.5 * impulse).at[-1].set(impulse[-1])
    return north[:-1] + south[1:], 0.5 * (mass[:-1] + mass[1:])


def _cgrid_face_ke_to_cells(dke_face, axis):
    """Face kinetic-energy changes [J] -> cells, half to each adjacent cell
    (exact partition of the face total)."""
    if axis == 1:
        return 0.5 * (dke_face + jnp.roll(dke_face, -1, axis=1))
    pad = jnp.zeros_like(dke_face[:1])
    return 0.5 * (jnp.concatenate([pad, dke_face]) + jnp.concatenate([dke_face, pad]))


def _apply_atm_surface_flux_tendency(
    atm_state,
    q_v: jax.Array,
    dp_low: jax.Array,
    *,
    shflx: jax.Array,
    lhflx: jax.Array,
    evap: jax.Array,
    precip: jax.Array,
    tau_x: jax.Array,
    tau_y: jax.Array,
    work_sfc: jax.Array,
    water_heat: jax.Array | float = 0.0,
    dt: float,
    cell_area: jax.Array | None = None,
):
    """Apply the surface exchange to the lowest atmospheric layer, closing
    water, moist enthalpy plus kinetic energy, and momentum exactly.

    Signs: ``shflx``/``lhflx``/``evap`` positive upward (into the atmosphere);
    ``precip`` [kg/m²/s] positive downward (leaves the atmosphere); ``tau`` is
    the stress ON the atmosphere (``ocean_tile_response`` convention), so the
    atmospheric tendency is ``+tau * g / dp_low`` and the surface receives
    ``-tau``.  ``work_sfc`` [J/m²] is the work that stress does on the surface
    current over ``dt``, on this grid.  ``water_heat`` [W/m²] is the heat the
    falling and evaporated water carries INTO the surface; the layer loses it.

    * Water: ``dq_low = (g / dp_low) * (evap - precip) * dt``.
    * Precipitation condenses in the lowest layer before leaving: it heats the
      layer by ``L_v * precip`` so ``c_pd T + L_v q_v`` is unchanged by its
      removal and the rain leaves at zero enthalpy.
    * ``lhflx - L_v * evap`` (Kirchhoff ``L_v(T_sfc)`` remainder) is credited to
      dry enthalpy, so ``c_pd dT + L_v dq_v`` equals the turbulent heat input.
    * Momentum: the column impulse ``tau * dt`` per unit area.  On C-grid faces
      each cell's impulse ``A * tau * dt`` is split half to each adjacent face
      (pole rows: all to their one interior face) and divided by the face mass
      ``half of each neighbour's A * dp_low / g``, so face momentum sums to the
      cell impulses; ``cell_area`` [m²] is required there.
    * Friction heating: the kinetic energy the layer loses beyond the work done
      on the surface current (``work_sfc``) heats the same layer, so
      atmospheric total energy changes by exactly the turbulent heat input
      minus the work given to the surface.
    """
    inv_mass = constants.g / dp_low
    m_low = dp_low / constants.g

    def _face_fields():
        if getattr(atm_state, "u_f", None) is not None and getattr(atm_state, "v_f", None) is not None:
            return atm_state.u_f, atm_state.v_f, "u_f", "v_f"
        return atm_state.u, atm_state.v, "u", "v"

    u_field, v_field, u_key, v_key = _face_fields()
    u_arr = _get_data(u_field)
    v_arr = _get_data(v_field)
    u_low = u_arr[..., -1]
    v_low = v_arr[..., -1]
    updates = {}
    if u_low.shape == dp_low.shape and v_low.shape == dp_low.shape:
        du = (inv_mass * tau_x * dt).astype(u_arr.dtype)
        dv = (inv_mass * tau_y * dt).astype(v_arr.dtype)
        dke = m_low * (u_low * du + 0.5 * du * du + v_low * dv + 0.5 * dv * dv)
        u_new = u_arr.at[..., -1].add(du)
        v_new = v_arr.at[..., -1].add(dv)
    elif (u_low.shape == (dp_low.shape[0], dp_low.shape[1] + 1)
          and v_low.shape == (dp_low.shape[0] + 1, dp_low.shape[1])):
        if cell_area is None:
            raise ValueError(
                "C-grid atmosphere winds need atm_cell_area so the surface "
                "stress impulse is split onto the faces conservatively."
            )
        mass = cell_area * m_low
        iu, mu = _cgrid_face_impulse(cell_area * tau_x * dt, mass, axis=1)
        iv, mv = _cgrid_face_impulse(cell_area * tau_y * dt, mass, axis=0)
        du = (iu / mu).astype(u_arr.dtype)
        dv = (iv / mv).astype(v_arr.dtype)
        u_int = u_low[:, :-1]
        v_int = v_low[1:-1]
        dke_cell = (
            _cgrid_face_ke_to_cells(mu * (u_int * du + 0.5 * du * du), axis=1)
            + _cgrid_face_ke_to_cells(mv * (v_int * dv + 0.5 * dv * dv), axis=0)
        )
        dke = dke_cell / cell_area
        du_full = jnp.concatenate([du, du[:, :1]], axis=1)     # shared wrap face
        dv_full = jnp.concatenate(
            [jnp.zeros_like(dv[:1]), dv, jnp.zeros_like(dv[:1])], axis=0,
        )                                                       # pole walls stay 0
        u_new = u_arr.at[..., -1].add(du_full)
        v_new = v_arr.at[..., -1].add(dv_full)
    else:
        raise ValueError(
            f"Unsupported atmosphere wind layout u{u_low.shape} v{v_low.shape} "
            f"for cell grid {dp_low.shape}; the surface stress would be dropped."
        )
    updates[u_key] = _replace_data(u_field, u_new)
    updates[v_key] = _replace_data(v_field, v_new)

    friction_heat = -dke - work_sfc                             # [J/m²]
    T_arr = _get_data(atm_state.T)
    dT = (
        inv_mass * ((shflx + lhflx - constants.L_v * evap + constants.L_v * precip - water_heat)  # latent-ok: reference energy definition
                    / constants.c_pd) * dt
        + friction_heat / (constants.c_pd * m_low)
    )
    updates["T"] = _replace_data(atm_state.T, T_arr.at[..., -1].add(dT.astype(T_arr.dtype)))
    q_new = q_v.at[..., -1].add((inv_mass * (evap - precip) * dt).astype(q_v.dtype))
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
    atm_cell_area: jax.Array | None = None,
) -> Callable[[CoupledFunctionalCarry], CoupledFunctionalCarry]:
    """Build a single pure-JAX coupled segment step ``carry -> carry``.

    Subcycles ``n_atm_substeps`` of ``atm_step_fn`` inside ``jax.lax.scan``,
    evaluates conservative air-sea / surface-tile fluxes over
    ``coupling_dt = n_atm_substeps * atm_dt``, updates the atmosphere lowest
    layer and slab or 3-D ocean (subcycled in ``jax.lax.scan`` at ``ocean_dt``),
    and tracks exact energy budget accumulators.

    ``precip_total`` is removed from the atmosphere over wet cells (see
    :func:`_apply_atm_surface_flux_tendency`).  ``atm_cell_area`` [m²] is
    required for C-grid atmosphere winds.  A slab ocean stores no water or
    momentum, so the water ``P - E`` and momentum ``-tau`` it receives are
    integrated into ``slab_water_int`` / ``slab_momentum_int`` instead.

    ``o2a_weights`` also returns fluxes, so they must keep the area integral.
    The tripole grid's average over wet cells only, and its currents would need
    a rotation: refused.
    """
    if n_atm_substeps < 1:
        raise ValueError(f"n_atm_substeps must be >= 1, got {n_atm_substeps!r}")
    n_atm = int(n_atm_substeps)
    coupling_dt = float(n_atm) * float(atm_dt)

    slab_cfg = slab_ocean_config or SimpleOceanConfig(mode="slab")
    slab_step = make_ocean(slab_cfg)

    if ocean_model is not None:
        _fold = getattr(getattr(ocean_model, "grid", None), "fold", None)
        if _fold is not None and _fold.is_active:
            raise NotImplementedError(
                "make_coupled_functional_step: a tripole ocean is not supported; "
                "its ocean-to-atmosphere weights are wet-cell averages, which do "
                "not keep the integral of a flux, and its surface currents are "
                "not rotated to east and north.")
        _ocfg = getattr(ocean_model, "config", None)
        if bool(getattr(_ocfg, "tidal_forcing", None) and _ocfg.tidal_forcing.enabled):
            raise ValueError(
                "make_coupled_functional_step does not thread an explicit tidal "
                "clock t_seconds into the ocean step; disable "
                "tidal_forcing or pass a clocked step wrapper."
            )
        if (getattr(_ocfg, "outer_integrator", "forward_euler") != "forward_euler"
                or getattr(_ocfg, "freeze_floor", False)):
            raise ValueError(
                "make_coupled_functional_step steps the ocean with outer_integrator="
                "'forward_euler' and freeze_floor=False only: it carries no earlier "
                "tendencies, and its heat budget has no entry for the floor's heat.")
        odt_cfg = float(ocean_dt) if ocean_dt is not None else coupling_dt
        if odt_cfg <= 0.0:
            raise ValueError(f"ocean_dt must be > 0, got {odt_cfg!r}")
        n_ocean = max(1, math.ceil(coupling_dt / odt_cfg))
        odt = coupling_dt / float(n_ocean)
        ocean_whole_step = single_device_step(ocean_model)
    else:
        n_ocean = 1
        odt = coupling_dt

    if step_surface_fn is not None:
        raise NotImplementedError(
            "make_coupled_functional_step currently supports open-ocean "
            "coupling (step_surface_fn=None) so land/lake/ice tile heat is "
            "never double-charged to the ocean budget."
        )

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
        # Preserve ocean state dtype across cross-grid float64 remap weights
        # so lax.scan carry dtypes stay stable under fp32 ocean states.
        _ocn_dt = sst_ocn.dtype
        q_net_ocn = remap_field(q_net_atm, a2o_weights).astype(_ocn_dt)
        r_abs_ocn = remap_field(r_abs_atm, a2o_weights).astype(_ocn_dt)

        if not is_3d:
            ocean_new, _, _, _ = slab_step(
                carry.ocean_state,
                remap_surface_fields(atm_forcing, a2o_weights),
                coupling_dt,
                surface_flux=q_net_ocn,
            )
            q_freeze_step = (
                _get_data(ocean_new.Q_freeze).astype(_ocn_dt)
                if ocean_new.Q_freeze is not None
                else jnp.zeros_like(sst_ocn)
            )
            q_flux_prescribed = jnp.asarray(slab_cfg.Q_flux, dtype=_ocn_dt)
            wet_atm = jnp.ones_like(shflx_atm)
            work_atm = jnp.zeros_like(shflx_atm)       # slab has no current
            water_heat_atm = jnp.zeros_like(shflx_atm)  # and stores no water
            slab_water_step = atm_forcing.precip_total - evap_atm
            slab_mom_step = -jnp.stack([tau_x_atm, tau_y_atm])
        else:
            if ocean_model is None:
                raise ValueError(
                    "ocean_model is required when ocean_state is a 3-D ocean state"
                )
            tau_x_ocn = remap_field(tau_x_atm, a2o_weights).astype(_ocn_dt)
            tau_y_ocn = remap_field(tau_y_atm, a2o_weights).astype(_ocn_dt)
            sw_ocn = remap_field(
                atm_forcing.sw_down * (1.0 - albedo_atm), a2o_weights,
            ).astype(_ocn_dt)
            pr_ocn = remap_field(atm_forcing.precip_total, a2o_weights).astype(_ocn_dt)
            ev_ocn = remap_field(evap_atm, a2o_weights).astype(_ocn_dt)
            land_mask = _get_data(carry.ocean_state.land_mask).astype(_ocn_dt)
            r_abs_ocn = r_abs_ocn * land_mask
            wet_atm = remap_field(land_mask, o2a_weights).astype(shflx_atm.dtype)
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
            q_water, q_dilution, _ = surface_water_heat(
                fw, precip_total=pr_ocn,
                precip_snow=remap_field(
                    atm_forcing.precip_snow, a2o_weights).astype(_ocn_dt),
                T_air_K=remap_field(
                    atm_forcing.T_lowest, a2o_weights).astype(_ocn_dt),
                ocean_sst_K=sst_ocn,
                c_sw=ocean_heat_capacity(ocean_model.config),
            )
            sf = sf._replace(q_net=sf.q_net + q_water, q_water_dilution=q_dilution)
            water_heat_atm = remap_field(q_water, o2a_weights).astype(shflx_atm.dtype)
            odt_traced = jnp.asarray(odt, dtype=_ocn_dt)

            def _ocn_body(ost, _):
                return ocean_whole_step(
                    ost, odt_traced, freshwater=fw, surface_forcing=sf,
                ), None

            ocean_new, _ = jax.lax.scan(
                _ocn_body, carry.ocean_state, xs=None, length=n_ocean,
            )
            # Work done on the ocean current, formed on the ocean grid (where
            # the stress acts; the core applies -tau) with the time-centred
            # cell-centre surface current, then conservatively remapped so the
            # atmosphere loses the same total.  KNOWN RESIDUAL: the after-step
            # current also carries the ocean's other tendencies, and the
            # ocean's own viscosity/drag dissipate without heating; that
            # ocean-internal kinetic-energy budget is not closed here.
            _, u_ocn1, v_ocn1, _ = _extract_ocean_surface_Kuv(ocean_new)
            work_atm = remap_field(
                -(sf.tau_x * 0.5 * (u_ocn + u_ocn1) + sf.tau_y * 0.5 * (v_ocn + v_ocn1))
                * coupling_dt,
                o2a_weights,
            ).astype(shflx_atm.dtype)
            q_freeze_step = jnp.zeros_like(sst_ocn)
            q_flux_prescribed = jnp.asarray(0.0, dtype=_ocn_dt)
            slab_water_step = jnp.zeros_like(shflx_atm)
            slab_mom_step = jnp.zeros((2,) + shflx_atm.shape, dtype=shflx_atm.dtype)

        atm_new, q_v_new = _apply_atm_surface_flux_tendency(
            atm_after_dyn,
            q_v,
            dp_low,
            shflx=shflx_atm * wet_atm,
            lhflx=lhflx_atm * wet_atm,
            evap=evap_atm * wet_atm,
            precip=atm_forcing.precip_total * wet_atm,
            tau_x=tau_x_atm * wet_atm,
            tau_y=tau_y_atm * wet_atm,
            work_sfc=work_atm,
            water_heat=water_heat_atm,
            dt=coupling_dt,
            cell_area=atm_cell_area,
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
        _cdt = jnp.asarray(coupling_dt, dtype=_ocn_dt)
        net_rad_next = prev_rad + (r_abs_ocn + q_flux_prescribed) * _cdt
        freeze_next = prev_frz + q_freeze_step * _cdt
        _atm_dt = _get_data(carry.atm_state.p_s).dtype
        water_next = (slab_water_step * coupling_dt).astype(_atm_dt)
        if carry.slab_water_int is not None:
            water_next = carry.slab_water_int + water_next
        mom_next = (slab_mom_step * coupling_dt).astype(_atm_dt)
        if carry.slab_momentum_int is not None:
            mom_next = carry.slab_momentum_int + mom_next

        return CoupledFunctionalCarry(
            atm_state=atm_new,
            ocean_state=ocean_new,
            q_v=q_v_new,
            sfc_state=sfc_state_new,
            net_rad_abs_int=net_rad_next,
            freeze_int=freeze_next,
            slab_water_int=water_next,
            slab_momentum_int=mom_next,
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
        slab_water_int=(
            init_carry.slab_water_int
            if init_carry.slab_water_int is not None
            else jnp.zeros_like(_get_data(init_carry.atm_state.p_s))
        ),
        slab_momentum_int=(
            init_carry.slab_momentum_int
            if init_carry.slab_momentum_int is not None
            else jnp.zeros((2,) + _get_data(init_carry.atm_state.p_s).shape,
                           dtype=_get_data(init_carry.atm_state.p_s).dtype)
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


def coupled_total_energy(
    carry: CoupledFunctionalCarry,
    sigma,
    atm_area: jax.Array,
    ocean_area: jax.Array,
    slab_config: SimpleOceanConfig,
) -> jax.Array:
    """Global atmospheric moist enthalpy + kinetic energy + slab ocean heat [J].

    Computes:
      ∫_atm (c_pd * T + L_v * q_v + ½|V|²) (dp / g) dA_atm
      + ∫_ocean C_mix * T_sfc dA_ocean  (+ C_deep * T_deep when two_layer)

    C-grid winds use the face masses of :func:`_cgrid_face_impulse` (half of
    each neighbour's column mass; the duplicated wrap u-face and the pole-wall
    v-faces are excluded).
    """
    p_s = _get_data(carry.atm_state.p_s)
    T = _get_data(carry.atm_state.T)
    q_v = carry.q_v if carry.q_v is not None else jnp.zeros_like(T)
    p_half = sigma.pressure_at_half(p_s)
    dp = p_half[..., 1:] - p_half[..., :-1]
    mass = atm_area[..., None] * (dp / constants.g)
    e_atm = jnp.sum(mass * (constants.c_pd * T + constants.L_v * q_v))  # latent-ok: reference energy definition
    st = carry.atm_state
    if getattr(st, "u_f", None) is not None and getattr(st, "v_f", None) is not None:
        u, v = _get_data(st.u_f), _get_data(st.v_f)
    else:
        u, v = _get_data(st.u), _get_data(st.v)
    if u.shape == T.shape:
        e_atm = e_atm + jnp.sum(0.5 * mass * (u * u + v * v))
    else:
        m_u = 0.5 * (jnp.roll(mass, 1, axis=1) + mass)
        m_v = 0.5 * (mass[:-1] + mass[1:])
        e_atm = e_atm + jnp.sum(0.5 * m_u * u[:, :-1] ** 2) + jnp.sum(0.5 * m_v * v[1:-1] ** 2)

    C_mix = slab_config.rho_ocean * slab_config.c_ocean * slab_config.h_mix
    e_ocn = jnp.sum(ocean_area * C_mix * _get_data(carry.ocean_state.T_sfc))
    if slab_config.mode == "two_layer":
        C_deep = slab_config.rho_ocean * slab_config.c_ocean * slab_config.h_deep
        e_ocn = e_ocn + jnp.sum(ocean_area * C_deep * _get_data(carry.ocean_state.T_deep))
    return e_atm + e_ocn
