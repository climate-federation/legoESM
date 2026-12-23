"""ICON AES TMX turbulence on the native state of the ICON-grid nonhydrostatic model.

One call is ICON's ``mo_vdf.Compute`` (diagnostics, hydrometeors, temperature, horizontal
wind, vertical wind, dissipation heat) on ``(vn, w, rho, exner, theta_v, tracers)`` with the
surface fluxes as the lower boundary condition.  Kernels: ``physics/turbulence/icon_tmx.py``
(columns) and ``icon_tmx_horizontal.py`` (triangles).  Votes: ``aes_tmx/RULES.md``.

KNOWN DIFFERENCES of the default from ICON (``IconTmxConfig.icon_exact=True`` restores each;
exact ICON also needs ``ICON_TMX_HARD_LIMIT``):

* evaporation adds air mass to the lowest layer, with its energy and no momentum (dew takes
  none away either): the stress is the only momentum exchange with the surface;
* horizontal terms carry the layer thickness;
* the horizontal deformation comes from ``grids.horizontal_kinematics``;
* the edge wind itself is diffused; ICON diffuses the edge projection of its cell wind and
  returns the tendency through cells, which smooths twice;
* the heat is the loss of the model's own kinetic energy (edge winds and ``w``), so total
  energy closes; ICON uses the cell winds and leaves out ``w``.

Left out of both forms: ICON's optional CO2 tracer (vapour, cloud water and cloud ice are mixed, rain,
snow, graupel and passive tracers are not, as in ICON), and the lowest-layer cooling by snow melting
on the canopy (``q_snocpymlt``, ICON's land model JSBACH only; no land model here reports it).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx
from legoesm.atmosphere.physics.turbulence import icon_tmx_horizontal as tmxh
from legoesm.core import operators_icon as op
from legoesm.grids.horizontal_kinematics import horizontal_deformation_divergence

from .icon_nh import ICONNHState, cell_kinetic_energy_h, cell_kinetic_energy_w
from .icon_nh_column import cell_wind, eos_exner_theta, tv_factor

_DIFFUSED = ("q_v", "q_c", "q_i")          # ICON itrac 1..3; rain, snow and graupel are not
_ENERGY_ONLY = ("q_r", "q_s", "q_g")


class TmxSurfaceFluxes(NamedTuple):
    """Cell surface fluxes INTO the atmosphere: heat [W m-2], water [kg m-2 s-1] and the
    east / north stress on the air [Pa] (a drag opposes the wind)."""

    shflx: jax.Array
    evap: jax.Array
    tau_x: jax.Array
    tau_y: jax.Array


def _diagnostics(nat, T, Tv, grid, m, cfg, inv_dzh, fract_land, fract_ice):
    """Cell wind, edge and vertex winds and the eddy viscosities of the start state."""
    w = nat.w
    if cfg.icon_exact:
        u, v = op.rbf_cell(nat.vn, grid)
        d = tmxh.horizontal_diagnostics(
            u, v, w, inv_dz_e=1.0 / m.ddqz_z_full_e, wgtfac_e=m.wgtfac_e, wgtfacq_e=m.wgtfacq_e,
            wgtfacq1_e=m.wgtfacq1_e, grid=grid)
    else:
        u, v = cell_wind(nat.vn, grid)
        u_vert, v_vert = op.rbf_vertex(nat.vn, grid)
        w_c = 0.5 * (w[:, :-1] + w[:, 1:])
        dwdx, dwdy = op.grad_green_gauss(w_c, grid)

        def ddz(f):
            half = tmx.full_to_half(f, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c)
            return (half[:, :-1] - half[:, 1:]) / m.ddqz_z_full
        shear, div = tmx.shear_from_kinematics(
            *horizontal_deformation_divergence(u, v, grid), ddz(u) + dwdx, ddz(v) + dwdy,
            (w[:, :-1] - w[:, 1:]) / m.ddqz_z_full)
        d = dict(vn=nat.vn, u_vert=u_vert, v_vert=v_vert, w_vert=op.cell_to_vertex(w, grid),
                 w_ie=op.cell_to_edge(w, grid), shear=shear, div_c=div)
    mix = tmx.mixing_length_sq(m.ddqz_z_half, constants.g_icon * (m.z_ifc - m.z_ifc[:, -1:]), grid.cell_area,
                               cfg.smag_constant, cfg.max_turb_scale)
    pres = constants.p_ref * nat.exner ** (constants.c_pd / constants.R_d)
    d.update(tmx.compute_column_diagnostics(
        cfg, m.z_mc, m.z_ifc, T, Tv, pres, nat.rho, m.wgtfac_c, m.wgtfacq_c, m.wgtfacq1_c, inv_dzh,
        d["shear"], d["div_c"], mix, tmx.louis_scaling_factor(grid.cell_area), fract_land, fract_ice))
    return u, v, d


def tmx_step(nat: ICONNHState, dt, *, grid, metrics, tracer_names, cfg: tmx.IconTmxConfig,
             surface: TmxSurfaceFluxes, fract_land=None, fract_ice=None) -> ICONNHState:
    """The state after one TMX step of ``dt`` [s] (single device: no halo refresh inside).

    ``fract_land`` / ``fract_ice`` [cells] are read only where the Louis correction is
    switched off for that surface (``use_louis_land`` / ``use_louis_ice``).
    """
    m, names = metrics, tuple(tracer_names)
    if "q_v" not in names:
        raise ValueError(f"ICON TMX mixes and evaporates water: it needs a q_v tracer, got {names}")
    if not (cfg.use_louis_land and cfg.use_louis_ice) and (fract_land is None or fract_ice is None):
        raise ValueError("IconTmxConfig.use_louis_land / use_louis_ice = False need fract_land and fract_ice")
    zero = jnp.zeros_like(nat.rho[:, 0])
    fract_land, fract_ice = (zero if f is None else f for f in (fract_land, fract_ice))
    dz, inv_dzh, rho = m.ddqz_z_full, 1.0 / m.ddqz_z_half, nat.rho
    mair = rho * dz
    q = {k: nat.tracers[:, :, names.index(k)] if k in names else jnp.zeros_like(rho)
         for k in _DIFFUSED + _ENERGY_ONLY}
    Tv = nat.theta_v * nat.exner
    T = Tv / tv_factor(nat.tracers, names)
    u, v, d = _diagnostics(nat, T, Tv, grid, m, cfg, inv_dzh, fract_land, fract_ice)
    km_iv, km_ie = tmxh.viscosity_at_vertex_and_edge(cfg, d["km_ic"], grid)
    shfl, evapotrans = -surface.shflx, -surface.evap        # ICON: positive down

    # ---- water, then energy with the new water
    new = {}
    for k in _DIFFUSED:
        if k in names:
            tend, _ = tmx.vdiff_tracer(cfg.solver_type, dt, mair, inv_dzh, d["kh_ic"],
                                       evapotrans if k == "q_v" else zero, q[k])
            new[k] = q[k] + dt * (tend + tmxh.scalar_tendency(cfg, q[k], km_ie, rho, dz, grid))
        else:
            new[k] = q[k]
    falling = [q[k] for k in _ENERGY_ONLY]
    old_q, new_q = [q[k] for k in _DIFFUSED], [new[k] for k in _DIFFUSED]
    energy = tmx.temp_to_energy(cfg.energy_type, T, d["ghf"], *falling, *old_q)
    zfactor = cfg.scale_turb_energy_flux if cfg.use_scale_turb_energy_flux else 1.0
    tend_T, T1 = tmx.vdiff_temperature(
        cfg, dt, mair, inv_dzh, d["kh_ic"], d["ghf"], shfl, shfl,
        tmx.evaporation_energy_flux(evapotrans, T[:, -1]), *falling, *old_q, *new_q, T,
        horizontal_tend=tmxh.scalar_tendency(cfg, energy, km_ie, rho, dz, grid, zfactor))

    # ---- winds
    rho_e = op.cell_to_edge(rho, grid)
    stress_e = tmxh.normal_component_at_edge(-surface.tau_x, -surface.tau_y, grid)
    tend_vn = tmx.vdiff_hor_wind(
        cfg.solver_type, dt, rho_e, 1.0 / m.ddqz_z_full_e, op.cell_to_edge(inv_dzh, grid), km_ie,
        nat.w[grid.e2c[:, 1]] - nat.w[grid.e2c[:, 0]], grid.inv_dual_edge_length, stress_e,
        tmxh.normal_wind_tendency(cfg, d["vn"], d["u_vert"], d["v_vert"], d["km_c"], km_iv, d["div_c"],
                                  rho_e, dz, grid), d["vn"])
    inv_dzh_v = (op.cell_to_vertex(inv_dzh, grid) if cfg.icon_exact
                 else 1.0 / tmxh.thickness_at_vertex(m.ddqz_z_half, grid))
    tend_w, _ = tmx.vdiff_vert_wind(
        dt, d["rho_ic"], inv_dzh, 1.0 / dz, d["km_c"], d["div_c"], nat.w,
        tmxh.vertical_wind_tendency(cfg, u, v, op.tangential_wind(d["vn"], grid), d["u_vert"], d["v_vert"],
                                    d["w_vert"], d["w_ie"], d["km_ic"], km_iv, inv_dzh, inv_dzh_v, grid))
    w1 = nat.w + dt * tend_w

    water = new_q + falling
    tracers = nat.tracers
    for k in _DIFFUSED:
        if k in names:
            tracers = tracers.at[:, :, names.index(k)].set(new[k])
    if cfg.icon_exact:
        tend_u, tend_v = tmxh.cell_wind_tendency(tend_vn, grid)
        vn1 = nat.vn + dt * tmxh.normal_component_at_edge(tend_u, tend_v, grid)
        _, _, _, T1 = tmx.update_energy_tendencies(
            dt, cfg.dissipation_factor, mair, mair * tmx.cv_moist_icon(*old_q, *falling), zero,
            u, u + dt * tend_u, v, v + dt * tend_v, T, tend_T)
        rho1 = rho
    else:
        vn1 = nat.vn + dt * tend_vn
        mair1, *each = tmx.add_evaporation_mass(
            dt, mair, evapotrans, *(tracers[:, :, i] for i in range(len(names))))
        tracers = jnp.stack(each, axis=2)
        T1 = tmx.evaporated_temperature(dt, mair, evapotrans, T[:, -1], T1, *water)
        # water crosses the surface at rest, both ways: m' vn' = m vn (votes X3, Y3)
        vn1 = vn1.at[:, -1].multiply(op.cell_to_edge(mair[:, -1], grid) / op.cell_to_edge(mair1[:, -1], grid))
        lost = (mair * (cell_kinetic_energy_h(nat.vn, grid) + cell_kinetic_energy_w(nat.w))
                - mair1 * (cell_kinetic_energy_h(vn1, grid) + cell_kinetic_energy_w(w1)))
        water1 = [each[names.index(k)] if k in names else x for k, x in zip(_DIFFUSED + _ENERGY_ONLY, water)]
        T1 = T1 + cfg.dissipation_factor * lost / (mair1 * tmx.cv_moist_icon(*water1))
        rho1 = mair1 / dz
    exner, theta_v = eos_exner_theta(rho1, T1 * tv_factor(tracers, names))
    return nat._replace(vn=vn1, w=w1, rho=rho1, exner=exner, theta_v=theta_v, tracers=tracers,
                        exner_pr=nat.exner_pr + (exner - nat.exner))
