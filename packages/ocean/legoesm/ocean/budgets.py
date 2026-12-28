"""Global energy + tracer budget diagnostics for the ocean dycores.

Two callables exposed:

* :func:`compute_energy_budget` -- domain-integrated kinetic energy +
  available potential energy on every supported grid (cube C-D, lat-lon
  C-grid, MPAS Voronoi). Used as the input to a closure check of the
  form ``|d(KE+APE)/dt - sources| < 1 %`` per day on steady state.

* :func:`compute_tracer_budget` -- total volume / heat content / salt
  content integrals on the same grids. The drift in these should be at
  floating-point precision for closed basins and balance applied
  surface / sponge fluxes when the model is forced.

Both helpers reuse the same area + layer-thickness extraction logic as
``rpe.compute_rpe`` so the three diagnostics report on identical cell
volumes. Returns plain Python floats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax.numpy as jnp
import numpy as np

from legoesm import constants


_LATLON = ("latlon", "latlon_regional", "latlon_channel", "tripole")     # C-grid faces


def _grid_area(grid_type: str, grid) -> np.ndarray:
    if grid_type in ("mpas", "mpas_regional", "mpas_channel"):
        return np.asarray(grid.areaCell, dtype=np.float64)
    if grid_type == "cubed_sphere":
        return np.asarray(
            getattr(grid, "grid_area", getattr(grid, "area", None)),
            dtype=np.float64,
        )
    return np.asarray(grid.area, dtype=np.float64)


def _layer_thickness(state, z_coord) -> np.ndarray:
    from legoesm.ocean.vertical import compute_layer_thickness
    eta = jnp.asarray(state.eta.data)
    H_bathy = jnp.asarray(state.H_bathy.data)
    return np.asarray(
        compute_layer_thickness(eta, H_bathy, z_coord),
        dtype=np.float64,
    )


def _cell_velocity(state, grid_type: str, grid) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-centred (u, v) on each supported grid."""
    if grid_type in _LATLON:
        u_east = np.asarray(state.u.data, dtype=np.float64)
        v_north = np.asarray(state.v.data, dtype=np.float64)
        u_mask = np.asarray(state.u_mask.data, dtype=np.float64)
        v_mask = np.asarray(state.v_mask.data, dtype=np.float64)
        u_safe = u_east * u_mask[..., None]
        v_safe = v_north * v_mask[..., None]
        u_cell = 0.5 * (u_safe[:, :-1, :] + u_safe[:, 1:, :])
        v_cell = 0.5 * (v_safe[:-1, :, :] + v_safe[1:, :, :])
        return u_cell, v_cell
    if grid_type in ("mpas", "mpas_regional", "mpas_channel"):
        # Edge-normal -> per-cell weighted-least-squares fit using the
        # same algorithm the cross-model comparison harness uses.
        u_edge = np.asarray(state.u.data, dtype=np.float64)
        mask = np.asarray(state.land_mask.data, dtype=np.float64)
        cellsOnEdge = np.asarray(grid.cellsOnEdge, dtype=np.int64)
        edgesOnCell = np.asarray(grid.edgesOnCell, dtype=np.int64)
        angleEdge = np.asarray(grid.angleEdge, dtype=np.float64)
        c1 = cellsOnEdge[0, :]
        c2 = cellsOnEdge[1, :]
        edge_wet = ((mask[c1] > 0.5) & (mask[c2] > 0.5)).astype(np.float64)
        u_edge_masked = u_edge * edge_wet[:, None]
        cos_e = np.cos(angleEdge)
        sin_e = np.sin(angleEdge)
        edge_idx = np.where(edgesOnCell >= 0, edgesOnCell, 0)
        valid = (edgesOnCell >= 0).astype(np.float64)
        contrib = valid * edge_wet[edge_idx]
        u_gather = u_edge_masked[edge_idx]
        cos_gather = cos_e[edge_idx]
        sin_gather = sin_e[edge_idx]
        A = (cos_gather ** 2 * contrib).sum(axis=0)
        B = (cos_gather * sin_gather * contrib).sum(axis=0)
        C = (sin_gather ** 2 * contrib).sum(axis=0)
        rhs_x = (u_gather * (cos_gather * contrib)[..., None]).sum(axis=0)
        rhs_y = (u_gather * (sin_gather * contrib)[..., None]).sum(axis=0)
        det = A * C - B ** 2
        safe = det > 1e-12
        inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)[..., None]
        u_x = (C[..., None] * rhs_x - B[..., None] * rhs_y) * inv_det
        u_y = (A[..., None] * rhs_y - B[..., None] * rhs_x) * inv_det
        return u_x, u_y
    # cubed_sphere / spectral default: state stores collocated u, v.
    u = np.asarray(state.u.data, dtype=np.float64)
    v = np.asarray(state.v.data, dtype=np.float64)
    return u, v


@dataclass(frozen=True)
class EnergyBudget:
    KE: float          # Volume-integrated kinetic energy [J]
    APE: float         # Volume-integrated available potential energy [J]
    total: float       # KE + APE [J]
    volume: float      # Total wet volume [m^3]
    area_total: float  # Wet surface area [m^2]


def compute_energy_budget(state, z_coord, *, grid_type: str, grid,
                          rho_0: Optional[float] = None,
                          g_val: Optional[float] = None) -> EnergyBudget:
    """Domain-integrated KE + APE.

    APE is computed *relative to the rest state* as
    ``APE = 0.5 * rho_0 * g * sum(eta^2 * area)`` (linear free-surface
    approximation, consistent with the legoESM rigid-lid / barotropic
    treatment); the full nonlinear APE would need RPE.
    """
    if rho_0 is None:
        rho_0 = float(constants.rho_ocean)
    if g_val is None:
        g_val = float(constants.g)

    mask = np.asarray(state.land_mask.data, dtype=np.float64)
    area = _grid_area(grid_type, grid)
    h_k = _layer_thickness(state, z_coord)
    u_cell, v_cell = _cell_velocity(state, grid_type, grid)
    speed_sq = u_cell ** 2 + v_cell ** 2
    vol = (area * mask)[..., None] * h_k
    KE = float(0.5 * rho_0 * (speed_sq * vol).sum())

    eta = np.asarray(state.eta.data, dtype=np.float64)
    APE = float(0.5 * rho_0 * g_val * ((eta ** 2) * area * mask).sum())

    total_vol = float(vol.sum())
    A_total = float((area * mask).sum())
    return EnergyBudget(
        KE=KE, APE=APE, total=KE + APE,
        volume=total_vol, area_total=A_total,
    )


@dataclass(frozen=True)
class BoussinesqTotalEnergy:
    KE: float          # rho_0 * sum(0.5 |u|^2 vol) [J]
    PE_surface: float  # 0.5 * rho_0 * g * sum(eta^2 area) [J]
    PE_interior: float  # rho_0 * sum(h_dagger vol), dynamic enthalpy [J]
    total: float       # KE + PE_surface + PE_interior [J]


def _native_layer_ke(state, grid_type: str, grid, h_k, cut_cells: bool) -> np.ndarray:
    """``h`` times kinetic energy per unit mass at cells [m^3/s^2], with the
    thickness that carries the core's face velocities (the lat-lon C-grid and
    cut MPAS cells move volume through the thinner side): the work of the
    pressure force on the transport changes this energy, not ``h_cell KE``."""
    if grid_type in _LATLON:
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            min_cell_to_uface, min_cell_to_vface)
        h_u, h_v = min_cell_to_uface(jnp.asarray(h_k)), min_cell_to_vface(jnp.asarray(h_k), grid)
        state = state._replace(
            u=state.u.replace(data=jnp.asarray(state.u.data, jnp.float64) * jnp.sqrt(h_u)),
            v=state.v.replace(data=jnp.asarray(state.v.data, jnp.float64) * jnp.sqrt(h_v)))
        return _native_cell_ke(state, grid_type, grid)
    if cut_cells and grid_type in ("mpas", "mpas_regional", "mpas_channel"):
        h_e = jnp.min(jnp.asarray(h_k)[jnp.asarray(grid.cellsOnEdge)], axis=0)
        return _native_cell_ke(state._replace(u=state.u.replace(
            data=jnp.asarray(state.u.data, jnp.float64) * jnp.sqrt(h_e))), grid_type, grid)
    return _native_cell_ke(state, grid_type, grid) * h_k


def _native_cell_ke(state, grid_type: str, grid) -> np.ndarray:
    """Kinetic energy per unit mass at cells in each core's NATIVE norm
    (positive definite on its staggering, so no grid-scale velocity mode
    is invisible): lat-lon C-grid the four squared face velocities
    with their face areas (``face_kinetic_energy_on_cells``), MPAS the
    TRiSK edge norm (``kinetic_energy_cell_3d``: sum dc dv u^2 / 4 / area),
    collocated cores (cube, spectral) ``0.5 |u|^2``."""
    if grid_type in _LATLON:
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            face_kinetic_energy_on_cells,
        )
        u = jnp.asarray(state.u.data, jnp.float64) \
            * jnp.asarray(state.u_mask.data, jnp.float64)[..., None]
        v = jnp.asarray(state.v.data, jnp.float64) \
            * jnp.asarray(state.v_mask.data, jnp.float64)[..., None]
        return np.asarray(face_kinetic_energy_on_cells(u, v, grid), dtype=np.float64)
    if grid_type in ("mpas", "mpas_regional", "mpas_channel"):
        from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
        mask = np.asarray(state.land_mask.data, dtype=np.float64)
        coe = np.asarray(grid.cellsOnEdge, dtype=np.int64)
        wet = ((mask[coe[0]] > 0.5) & (mask[coe[1]] > 0.5)).astype(np.float64)
        u = jnp.asarray(state.u.data, jnp.float64) * jnp.asarray(wet)[:, None]
        return np.asarray(kinetic_energy_cell_3d(u, grid), dtype=np.float64)
    u, v = _cell_velocity(state, grid_type, grid)
    return 0.5 * (u ** 2 + v ** 2)


def compute_boussinesq_total_energy(state, z_coord, *, grid_type: str, grid,
                                    eos_fn, rho_0: float, g_val: float,
                                    u_cell=None, v_cell=None,
                                    min_water_column_m: float | None = None,
                                    n_quad: int = 8,
                                    ) -> BoussinesqTotalEnergy:
    r"""Total energy of a Boussinesq free-surface ocean (Young 2010):

    .. math::
        E = \rho_0 \int (\tfrac12 |u|^2 + h^\ddagger) dV
            + \tfrac12 \rho_0 g \int \eta^2 dA,
        \qquad
        \rho_0 h^\ddagger(T, S, z) = -g \int_z^0
            [\rho(T, S, p = -\rho_0 g z') - \rho_0] dz'

    the energy the adiabatic, inviscid Boussinesq equations conserve with
    a nonlinear, pressure-dependent EOS (``h^\ddagger`` is the Boussinesq
    dynamic enthalpy of a parcel of fixed (T, S); for a pressure-independent
    EOS ``\rho_0 h^\ddagger = g (\rho - \rho_0) z``, the familiar
    potential energy).  The ``\rho_0 g z`` part of the potential energy
    integrates to the surface term ``\tfrac12 \rho_0 g \eta^2`` plus the
    state-independent ``-\tfrac12 \rho_0 g H^2``, which is dropped.

    ``eos_fn`` / ``rho_0`` / ``g_val`` must be the CALLER's model's own
    (``make_eos_fn(config.eos, ...)``, ``config.rho_0``, ``config.g``).
    Each layer is a finite volume of uniform (T, S) between its moving
    interfaces (``eta`` minus the thicknesses above): its potential energy
    ``\int_{z_b}^{z_t} \rho_0 h^\ddagger dz`` is integrated EXACTLY up to
    quadrature (``n_quad``-point Gauss-Legendre in ``z`` over the layer and
    in ``z'`` over ``[z, 0]``; no midpoint rule, so stretching layers
    carry no O(h^3) term).  KE is the core's native norm
    (:func:`_native_layer_ke`) unless the caller passes collocated
    ``u_cell, v_cell`` (a spectral core's grid-space winds).  The EOS is
    evaluated under the fp64 precision policy.  Diagnostic only; floats.
    """
    from legoesm.ocean.vertical import compute_layer_thickness
    mask = np.asarray(state.land_mask.data, dtype=np.float64)
    area = _grid_area(grid_type, grid)
    eta = np.asarray(state.eta.data, dtype=np.float64)
    h_k = np.asarray(compute_layer_thickness(
        jnp.asarray(state.eta.data), jnp.asarray(state.H_bathy.data),
        z_coord, min_water_column_m=min_water_column_m), dtype=np.float64)
    if u_cell is None:
        ke_layer = _native_layer_ke(state, grid_type, grid, h_k,
                                    hasattr(z_coord, "h_partial"))
    else:
        ke_layer = 0.5 * (np.asarray(u_cell, dtype=np.float64) ** 2
                          + np.asarray(v_cell, dtype=np.float64) ** 2) * h_k
    vol = (area * mask)[..., None] * h_k
    ke = float(rho_0 * (ke_layer * (area * mask)[..., None]).sum())
    pe_s = float(0.5 * rho_0 * g_val * ((eta ** 2) * area * mask).sum())

    # layer interfaces of the moving column (k = 0 at the surface)
    z_top = eta[..., None] - np.concatenate(
        [np.zeros_like(h_k[..., :1]), np.cumsum(h_k, axis=-1)[..., :-1]],
        axis=-1)
    T = jnp.asarray(state.T.data, dtype=jnp.float64)
    S = jnp.asarray(state.S.data, dtype=jnp.float64)
    xg, wg = np.polynomial.legendre.leggauss(int(n_quad))
    # layer mean of rho_0 h_dagger: outer nodes z_j in [z_top - h, z_top],
    # inner nodes in [z_j, 0] (z_j < 0 below the surface; a layer reaching
    # above z = 0 integrates the same signed form)
    layer_mean = np.zeros_like(z_top)
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    old_policy = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        for xo, wo in zip(xg, wg):
            zj = z_top - 0.5 * h_k * (1.0 - xo)
            inner = np.zeros_like(z_top)
            for x, w in zip(xg, wg):
                zq = 0.5 * zj * (1.0 - x)          # node in [z_j, 0]
                rho = np.asarray(
                    eos_fn(T, S, jnp.asarray(-rho_0 * g_val * zq)),
                    dtype=np.float64)
                inner += 0.5 * w * (rho - rho_0)
            # inner = (1/(-z_j)) int_{z_j}^0 (rho - rho_0) dz'
            layer_mean += 0.5 * wo * (-g_val * inner * (-zj))
    finally:
        set_policy(old_policy)
    pe_i = float((layer_mean * vol).sum())
    return BoussinesqTotalEnergy(KE=ke, PE_surface=pe_s, PE_interior=pe_i,
                                 total=ke + pe_s + pe_i)


@dataclass(frozen=True)
class TracerBudget:
    volume: float           # Total wet ocean volume [m^3]
    heat_content: float     # rho_0 * c_p * sum(T * vol) [J]
    salt_mass: float        # rho_0 * sum(S * vol) [g]  (PSU = g/kg → with rho_0 yields g)
    eta_integral: float     # sum(eta * area) [m^3]


def compute_tracer_budget(state, z_coord, *, grid_type: str, grid,
                          rho_0: Optional[float] = None,
                          c_p: Optional[float] = None) -> TracerBudget:
    """Total volume / heat content / salt content / SSH integral.

    Drift in these between two states quantifies tracer-conservation
    error. For closed basins (no surface forcing) drift should be at
    floating-point precision; for forced runs the drift must match the
    applied surface fluxes.
    """
    if rho_0 is None:
        rho_0 = float(constants.rho_ocean)
    if c_p is None:
        c_p = float(constants.c_sw)

    mask = np.asarray(state.land_mask.data, dtype=np.float64)
    area = _grid_area(grid_type, grid)
    h_k = _layer_thickness(state, z_coord)
    T, S = (np.asarray(getattr(state, x).data, dtype=np.float64) + (
        0.0 if (lo := getattr(state, f"{x}_lo", None)) is None    # fp32 only
        else np.asarray(lo.data, dtype=np.float64)) for x in ("T", "S"))
    eta = np.asarray(state.eta.data, dtype=np.float64)
    vol = (area * mask)[..., None] * h_k
    # frictional heat carried until T's storage dtype resolves it
    res = getattr(state, "heat_residual", None)
    q = (0.0 if res is None else
         float((np.asarray(res.data, dtype=np.float64) * area * mask).sum()))
    return TracerBudget(
        volume=float(vol.sum()),
        heat_content=float(rho_0 * c_p * ((T * vol).sum() + q)),
        salt_mass=float(rho_0 * (S * vol).sum()),
        eta_integral=float((eta * area * mask).sum()),
    )


_KG_PER_G = 1.0e-3  # salinity in g/kg (psu): rho_0 * int S dV is grams of salt


def ocean_inventory(state, z_coord, *, grid_type: str, grid, rho_0: float,
                    c_p: float, g_val: float, eos_fn) -> tuple[float, float, float]:
    """Global (energy [J], salt [kg], volume [m^3]) of one ocean state.

    Energy = heat (rho_0 c_p int T dV, :func:`compute_tracer_budget`) + kinetic +
    potential (:func:`compute_boussinesq_total_energy`): the step returns friction as
    heat and takes the potential energy that mixing adds out of it, so heat alone is not
    conserved.  Salt in kg: 1e-3 rho_0 int S dV for S in g/kg; volume over the
    free-surface layer thicknesses.  ``rho_0``, ``c_p``, ``g_val`` and ``eos_fn`` are
    required so the caller passes the run's own.  ``state`` must be the whole domain
    (gathered from all ranks): local halo cells would be counted twice.  Used as the
    ``inventory_fn`` of :func:`legoesm.da.cost_function.model_error_injections`.
    """
    b = compute_tracer_budget(state, z_coord, grid_type=grid_type, grid=grid,
                              rho_0=rho_0, c_p=c_p)
    mechanical = compute_boussinesq_total_energy(
        state, z_coord, grid_type=grid_type, grid=grid, eos_fn=eos_fn, rho_0=rho_0, g_val=g_val)
    return (b.heat_content + mechanical.total, _KG_PER_G * b.salt_mass, b.volume)


__all__ = [
    "BoussinesqTotalEnergy", "EnergyBudget", "TracerBudget",
    "compute_boussinesq_total_energy", "compute_energy_budget",
    "compute_tracer_budget", "ocean_inventory",
]
