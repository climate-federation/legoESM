"""ICON AES TMX: horizontal terms on the triangular C-grid.

Port of ICON release-2026.10-public (7de853356c) ``src/atm_phy_aes/tmx``: the grid
stencils of ``mo_vdf_atmo.f90`` ``Compute_diagnostics`` (edge-normal wind, velocity
gradient tensor, shear averaged to cells, eddy viscosity at vertices and edges) and the
horizontal parts of ``mo_vdf.f90`` ``Compute_diffusion_hydrometeors`` / ``_temperature`` /
``_hor_wind`` / ``_vert_wind``. The column kernels are in :mod:`icon_tmx`.

Fields are ``[ncell|nedge|nvertex, nlev]`` (full levels) or ``[..., nlev+1]`` (half
levels), index 0 = model top; ``grid`` is an :class:`legoesm.grids.icon_grid.ICONGrid`.
Eddy viscosities are density-weighted [kg/(m s)], so a flux divergence divided by density
is a tendency. Expressions are written in the Fortran evaluation order. Stencil sums go
through ``operators_icon.nsum`` (``jnp.sum``, whose order JAX does not guarantee): their
bitwise match is established for eager x64 CPU with the flags of RULES.md. The sum
starts from ``+0.0`` (ICON does not: a sum of ``-0.0`` terms differs in the sign of zero).

The only traced-state switch is ``MAX(km_min, .)``: smooth at the default
``IconTmxConfig.limiter_rel_width``, ICON's hard form at 0 (CLAUDE.md RULE 5).

KNOWN DIFFERENCE (``IconTmxConfig.icon_exact``; user decision 2026-12-22, votes W4, W5):
ICON's horizontal terms have no layer thickness, so ``scalar_tendency`` conserves
``sum(area * rho * q)`` per level but not the mass ``sum(area * dz * rho * q)`` where the
thickness varies along a level (terrain). The default multiplies each flux or stress by the
thickness where it acts (edge for scalars, cell and vertex for the winds) and divides by the
thickness of the control volume. On layers of uniform thickness the weighting drops out (to
round-off), which leaves only the ``w`` distance below.
The scalar form conserves mass exactly; the wind form is consistent with it but is not an
exact momentum budget.

KNOWN DIFFERENCE (``IconTmxConfig.icon_exact``; vote Q1): the edge-tangential gradient of
``w`` in ``Compute_diffusion_vert_wind`` (mo_vdf.f90:1846,1863) is ``w`` at an edge's end
vertex minus ``w`` at its midpoint, which are ``edge_vert_length`` apart. ICON divides by
``edge_cell_length`` (midpoint to cell centre), sqrt(3) too small on an equilateral
triangle; its newer ``mo_sgs_turbmetric.f90:2165,2184`` uses ``edge_vert_length``. The
default uses ``edge_vert_length``; ``icon_exact=True`` is ICON's division. The default
therefore scales that one gradient by ``edge_cell_length / edge_vert_length`` (0.58 on an
equilateral triangle).

KNOWN DIFFERENCE (smooth ``MAX(km_min, .)`` at the default width 0.01): at most 0.25 % of
``km_min`` on the vertex and edge viscosity, never below ICON's value. Both gaps are
stored per case and row, relative to the case's maximum, in
``tests/atmosphere/physics/turbulence/icon_tmx_horizontal_gaps.json``.
"""
from __future__ import annotations

import jax.numpy as jnp

from legoesm.atmosphere.physics.turbulence.icon_tmx import (
    IconTmxConfig,
    compute_shear,
    eddy_viscosity_floor,
    full_to_half,
    rturb_prandtl,
)
from legoesm.core import operators_icon as op

__physics_contract__ = {
    "summary": "ICON AES TMX horizontal diffusion and deformation on the triangular C-grid (release-2026.10).",
    "inputs": {
        "u/v/w/vn": "m/s", "km_*": "kg/(m s) (density-weighted eddy viscosity)",
        "rho": "kg/m^3", "inv_dz*": "1/m", "psi": "tracer kg/kg or energy J/kg",
    },
    "outputs": {
        "shear": "1/s^2", "div": "1/s", "scalar tendency": "unit/s", "vn tendency": "m/s^2",
        "w tendency before division by density": "kg/(m^2 s^2)",
    },
    "sign_convention": (
        "Level 0 = model top; w positive up; edge normal points from cell e2c[:, 0] to e2c[:, 1]. "
        "Tendencies are flux(up-normal side) - flux(down-normal side), i.e. down-gradient."
    ),
    "conserves": ["tracer"],     # sum(area * dz * rho * q) per level; under icon_exact without dz
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_aes/tmx/mo_vdf.f90, mo_vdf_atmo.f90",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_tmx_horizontal.py -- bitwise vs the compiled "
        "oracle on a small icosahedral grid at the hard limit, stored smooth gaps, check_grads, conservation."
    ),
}

_Z_2BY3 = 2.0 / 3.0      # mo_vdf.f90:1225


def _at_vertices(u_vert, v_vert, grid, normal):
    """Edge-normal (or tangential) wind component at the four diamond vertices, ``[ne, 4, nlev]``."""
    x, y = ((grid.primal_normal_vert_x, grid.primal_normal_vert_y) if normal
            else (grid.dual_normal_vert_x, grid.dual_normal_vert_y))
    return u_vert[grid.e2c2v] * x[..., None] + v_vert[grid.e2c2v] * y[..., None]


def _at_cells(u, v, grid):
    """Edge-normal component of a cell vector in the two adjacent cells, ``[ne, 2, ...]``."""
    ex = (...,) + (None,) * (u.ndim - 1)
    return (u[grid.e2c] * grid.primal_normal_cell_x[ex] + v[grid.e2c] * grid.primal_normal_cell_y[ex])


def normal_component_at_edge(u, v, grid):
    """``compute_normal_velocity_edge`` (also the surface stress of mo_vdf.f90:1484-1488)."""
    z = _at_cells(u, v, grid)
    c = grid.c_lin_e.reshape(grid.c_lin_e.shape + (1,) * (u.ndim - 1))
    return c[:, 0] * z[:, 0] + c[:, 1] * z[:, 1]


def velocity_gradient_tensor(u_vert, v_vert, w_vert, w, vn_ie, vt_ie, w_ie, inv_dz_e, grid):
    """``compute_velocity_gradient_tensor``: ``[ne, nlev, 3, 3]`` for :func:`icon_tmx.compute_shear`."""
    vn_v = _at_vertices(u_vert, v_vert, grid, True)
    vt_v = _at_vertices(u_vert, v_vert, grid, False)
    w_c = 0.5 * (w[grid.e2c][..., :-1] + w[grid.e2c][..., 1:])
    w_v = 0.5 * (w_vert[grid.e2v][..., :-1] + w_vert[grid.e2v][..., 1:])
    inv_vv = grid.inv_vert_vert_length[:, None]
    inv_pr = grid.inv_primal_edge_length[:, None]
    inv_du = grid.inv_dual_edge_length[:, None]
    tan = grid.tangent_orientation[:, None]
    rows = (
        ((vn_v[:, 3] - vn_v[:, 2]) * inv_vv, (vn_v[:, 1] - vn_v[:, 0]) * tan * inv_pr,
         (vn_ie[:, :-1] - vn_ie[:, 1:]) * inv_dz_e),
        ((vt_v[:, 3] - vt_v[:, 2]) * inv_vv, (vt_v[:, 1] - vt_v[:, 0]) * tan * inv_pr,
         (vt_ie[:, :-1] - vt_ie[:, 1:]) * inv_dz_e),
        ((w_c[:, 1] - w_c[:, 0]) * inv_du, (w_v[:, 1] - w_v[:, 0]) * tan * inv_pr,
         (w_ie[:, :-1] - w_ie[:, 1:]) * inv_dz_e),
    )
    return jnp.stack([jnp.stack(r, axis=-1) for r in rows], axis=-2)


def horizontal_diagnostics(u, v, w, *, inv_dz_e, wgtfac_e, wgtfacq_e, wgtfacq1_e, grid):
    """Grid part of ``Compute_diagnostics`` before the closure (mo_vdf_atmo.f90, rl calls in order).

    Returns a dict: edge ``vn``, ``w_ie``, ``grad``, ``shear_e``, ``div_e``, vertex ``u_vert``/``v_vert``/``w_vert``, and
    ``shear``/``div_c`` averaged to full-level cells, the inputs of
    :func:`icon_tmx.compute_column_diagnostics`. This is ICON's own shear, for
    ``icon_exact=True``; the default lane takes it from the shared
    :mod:`legoesm.grids.horizontal_kinematics` (user decision 2026-12-17).
    """
    vn = normal_component_at_edge(u, v, grid)
    w_vert = op.cell_to_vertex(w, grid)
    w_ie = op.cell_to_edge(w, grid)
    u_vert, v_vert = op.rbf_vertex(vn, grid)
    vn_ie = full_to_half(vn, wgtfac_e, wgtfacq_e, wgtfacq1_e)
    vt_ie = op.tangential_wind(vn_ie, grid)
    grad = velocity_gradient_tensor(u_vert, v_vert, w_vert, w, vn_ie, vt_ie, w_ie, inv_dz_e, grid)
    shear, div = compute_shear(grad)
    return {"vn": vn, "w_ie": w_ie, "u_vert": u_vert, "v_vert": v_vert, "w_vert": w_vert,
            "grad": grad, "shear_e": shear, "div_e": div,
            "shear": op.edge_to_cell(shear, grid), "div_c": op.edge_to_cell(div, grid)}


def viscosity_at_vertex_and_edge(cfg: IconTmxConfig, km_ic, grid):
    """``interpolate_eddy_viscosity2half_vertex`` / ``_edge``: ``(km_iv, km_ie)``, floored at ``km_min``."""
    return (eddy_viscosity_floor(cfg, op.cell_to_vertex(km_ic, grid)),
            eddy_viscosity_floor(cfg, op.cell_to_edge(km_ic, grid)))


def thickness_at_vertex(dz, grid):
    """Layer thickness at vertices: a true mean (``c_intp`` need not sum to one)."""
    return op.cell_to_vertex(dz, grid) / op.cell_to_vertex(jnp.ones_like(dz), grid)


def scalar_tendency(cfg: IconTmxConfig, psi, km_ie, rho, dz, grid, factor=1.0):
    """Horizontal diffusion of a cell scalar (mo_vdf.f90:838-875 tracers, :1124-1157 energy).

    ``factor`` is ICON's ``zfactor`` (``scale_turb_energy_flux``), energy only. ``dz`` is the
    cell layer thickness [m]; ``icon_exact`` ignores it.
    """
    flux = (0.5 * factor * rturb_prandtl(cfg) * (km_ie[:, :-1] + km_ie[:, 1:])
            * grid.inv_dual_edge_length[:, None] * (psi[grid.e2c[:, 1]] - psi[grid.e2c[:, 0]]))
    if cfg.icon_exact:
        return op.divergence(flux, grid) / rho
    return op.divergence(flux * op.cell_to_edge(dz, grid), grid) / (rho * dz)


def normal_wind_tendency(cfg: IconTmxConfig, vn, u_vert, v_vert, km_c, km_iv, div_c, rho_e, dz, grid):
    """Horizontal part of ``Compute_diffusion_hor_wind``: the edge ``tot_tend`` that
    :func:`icon_tmx.vdiff_hor_wind` completes. ``dz`` as in :func:`scalar_tendency`."""
    vn_v = _at_vertices(u_vert, v_vert, grid, True)
    ut, vt = u_vert[grid.e2c2v], v_vert[grid.e2c2v]
    dx, dy = grid.dual_normal_vert_x[..., None], grid.dual_normal_vert_y[..., None]
    dvt = (ut[:, 3] * dx[:, 3] + vt[:, 3] * dy[:, 3] - ut[:, 2] * dx[:, 2] - vt[:, 2] * dy[:, 2])
    inv_vv = grid.inv_vert_vert_length[:, None]
    inv_pr = grid.inv_primal_edge_length[:, None]
    tan = grid.tangent_orientation[:, None]
    km, div = km_c[grid.e2c], div_c[grid.e2c]
    up_c = km[:, 1] * (4.0 * (vn_v[:, 3] - vn) * inv_vv - _Z_2BY3 * div[:, 1])
    dn_c = km[:, 0] * (4.0 * (vn - vn_v[:, 2]) * inv_vv - _Z_2BY3 * div[:, 0])
    kv = km_iv[grid.e2v][..., :-1] + km_iv[grid.e2v][..., 1:]
    up_v = kv[:, 1] * (tan * (vn_v[:, 1] - vn) * inv_pr + 0.5 * dvt * inv_vv)
    dn_v = kv[:, 0] * (tan * (vn - vn_v[:, 0]) * inv_pr + 0.5 * dvt * inv_vv)
    if not cfg.icon_exact:
        dz_c, dz_v = dz[grid.e2c], thickness_at_vertex(dz, grid)[grid.e2v]
        up_c, dn_c = up_c * dz_c[:, 1], dn_c * dz_c[:, 0]
        up_v, dn_v = up_v * dz_v[:, 1], dn_v * dz_v[:, 0]
        rho_e = rho_e * op.cell_to_edge(dz, grid)
    return ((up_c - dn_c) * grid.inv_dual_edge_length[:, None]
            + 2.0 * tan * (up_v - dn_v) * inv_pr) * (1.0 / rho_e)


def cell_wind_tendency(vn_tend, grid):
    """``rbf_vec_interpol_cell`` of the edge tendency (mo_vdf.f90:1566): the
    ``reconstruct_uv`` of :func:`icon_tmx.tmx_column_step`."""
    return op.rbf_cell(vn_tend, grid)


def vertical_wind_tendency(cfg: IconTmxConfig, u, v, vt_e, u_vert, v_vert, w_vert, w_ie, km_ic, km_iv,
                           inv_dz_ic, inv_dz_iv, grid):
    """Horizontal part of ``Compute_diffusion_vert_wind`` averaged to cells: the
    ``horizontal_tend`` of :func:`icon_tmx.vdiff_vert_wind` (before division by density).

    ``vt_e`` is the tangential edge wind on full levels; the two bounding half levels are 0.
    """
    tan = grid.tangent_orientation[:, None]
    inv_vv = grid.inv_vert_vert_length[:, None]
    uc, vc = u[grid.e2c], v[grid.e2c]
    nx, ny = grid.primal_normal_cell_x[..., None], grid.primal_normal_cell_y[..., None]
    dvn = uc[..., :-1] * nx + vc[..., :-1] * ny - uc[..., 1:] * nx - vc[..., 1:] * ny
    uv, vv = u_vert[grid.e2v], v_vert[grid.e2v]
    tx, ty = grid.dual_normal_vert_x[:, :2, None], grid.dual_normal_vert_y[:, :2, None]
    vt_half = 0.5 * (uv * tx + vv * ty + vt_e[:, None])
    dvt = vt_half[..., :-1] - vt_half[..., 1:]
    wv, we = w_vert[grid.e2c2v][..., 1:-1], w_ie[:, 1:-1]
    kc, kv = km_ic[grid.e2c][..., 1:-1], km_iv[grid.e2v][..., 1:-1]
    zc, zv = inv_dz_ic[grid.e2c][..., 1:-1], inv_dz_iv[grid.e2v][..., 1:-1]
    dist = (grid.edge_cell_length if cfg.icon_exact else grid.edge_vert_length)[..., None]
    up_c = kc[:, 1] * (dvn[:, 1] * zc[:, 1] + (wv[:, 3] - we) * 2.0 * inv_vv)
    dn_c = kc[:, 0] * (dvn[:, 0] * zc[:, 0] + (we - wv[:, 2]) * 2.0 * inv_vv)
    up_v = kv[:, 1] * (dvt[:, 1] * zv[:, 1] + tan * (wv[:, 1] - we) / dist[:, 1])
    dn_v = kv[:, 0] * (dvt[:, 0] * zv[:, 0] + tan * (we - wv[:, 0]) / dist[:, 0])
    if not cfg.icon_exact:      # thickness of the half-level control volumes
        dz_e = op.cell_to_edge(1.0 / inv_dz_ic[:, 1:-1], grid)
        up_c, dn_c = up_c / (zc[:, 1] * dz_e), dn_c / (zc[:, 0] * dz_e)
        up_v, dn_v = up_v / (zv[:, 1] * dz_e), dn_v / (zv[:, 0] * dz_e)
    tend = ((up_c - dn_c) * grid.inv_dual_edge_length[:, None]
            + (up_v - dn_v) * tan * 2.0 * grid.inv_primal_edge_length[:, None])
    return jnp.pad(op.edge_to_cell(tend, grid), ((0, 0), (1, 1)))
