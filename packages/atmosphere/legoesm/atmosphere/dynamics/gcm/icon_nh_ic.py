"""Initial conditions for the ICON-NH dycore (ports of icon4py
``initial_condition/analytical``: ``utils.py`` and ``jablonowski_williamson.py``,
plus legoESM's DCMIP 2012 3-1 gravity wave and the ICON rest states).

Every state is put into the solver's DISCRETE hydrostatic balance with ICON's
own adjustment (``apply_hydrostatic_adjustment_ndarray`` /
``hydrostatic_adjustment_constant_thetav_ndarray``): the lowest level keeps its
analytic exner, every level above is integrated upward with the same
``wgtfac_c`` / ``ddqz_z_half`` / reference-state split the ``w`` equation uses.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.icon_nh import ICONNHState, make_state
from legoesm.atmosphere.physics._shared import exner_function
from legoesm.core.operators_icon import cell_to_edge


def _np(x):
    return np.asarray(x, dtype=np.float64)


def rho_from_exner_theta(exner, theta_v):
    """``rho = exner^(cv/rd) p0 / (rd theta_v)`` (ICON equation of state)."""
    rd, cvd = constants.R_d, constants.c_vd
    return exner ** (cvd / rd) * constants.p_ref / (rd * theta_v)


def hydrostatic_adjustment(exner, theta_v, metrics):
    """icon4py ``apply_hydrostatic_adjustment_ndarray`` (virtual temperature kept;
    exner solved level by level from the quadratic discrete balance).
    Returns ``(rho, exner, theta_v)`` (numpy, float64)."""
    m = metrics
    exner = _np(exner).copy()
    theta_v = _np(theta_v).copy()
    temp_v = theta_v * exner
    wf = _np(m.wgtfac_c)
    th_mc, ex_mc = _np(m.theta_ref_mc), _np(m.exner_ref_mc)
    th_ic, dex_ic = _np(m.theta_ref_ic), _np(m.d_exner_dz_ref_ic)
    dzh = _np(m.ddqz_z_half)
    for k in range(m.nlev - 2, -1, -1):
        fac1 = (wf[:, k + 1] * (temp_v[:, k + 1] - th_mc[:, k + 1] * exner[:, k + 1])
                - (1.0 - wf[:, k + 1]) * th_mc[:, k] * exner[:, k + 1])
        fac2 = (1.0 - wf[:, k + 1]) * temp_v[:, k] * exner[:, k + 1]
        fac3 = ex_mc[:, k + 1] - ex_mc[:, k] - exner[:, k + 1]
        qa = (th_ic[:, k + 1] * exner[:, k + 1] + fac1) / dzh[:, k + 1]
        qb = -(qa * fac3 + fac2 / dzh[:, k + 1] + fac1 * dex_ic[:, k + 1])
        qc = -(fac2 * fac3 / dzh[:, k + 1] + fac2 * dex_ic[:, k + 1])
        exner[:, k] = (qb + np.sqrt(qb ** 2 + 4.0 * qa * qc)) / (2.0 * qa)
        theta_v[:, k] = temp_v[:, k] / exner[:, k]
    return rho_from_exner_theta(exner, theta_v), exner, theta_v


def hydrostatic_adjustment_constant_thetav(exner, theta_v, metrics):
    """icon4py ``hydrostatic_adjustment_constant_thetav_ndarray`` (theta_v kept)."""
    m = metrics
    exner = _np(exner).copy()
    theta_v = _np(theta_v)
    wf = _np(m.wgtfac_c)
    th_mc, ex_mc = _np(m.theta_ref_mc), _np(m.exner_ref_mc)
    th_ic, dex_ic = _np(m.theta_ref_ic), _np(m.d_exner_dz_ref_ic)
    dzh = _np(m.ddqz_z_half)
    for k in range(m.nlev - 2, -1, -1):
        tp = (wf[:, k + 1] * (theta_v[:, k + 1] - th_mc[:, k + 1])
              + (1.0 - wf[:, k + 1]) * (theta_v[:, k] - th_mc[:, k]))
        exner[:, k] = (exner[:, k + 1] + (ex_mc[:, k] - ex_mc[:, k + 1])
                       - dzh[:, k + 1] / (tp + th_ic[:, k + 1]) * tp * dex_ic[:, k + 1])
    return rho_from_exner_theta(exner, theta_v), exner


def init_w(vn, grid, metrics, vct_b):
    """icon4py ``init_w``: terrain-following surface w, decaying with ``vct_b``."""
    nlev = metrics.nlev
    z_ifc = _np(metrics.z_ifc)
    e2c, c2e = np.asarray(grid.e2c), np.asarray(grid.c2e)
    grad = (z_ifc[e2c[:, 1], nlev] - z_ifc[e2c[:, 0], nlev]) * _np(grid.inv_dual_edge_length)
    wsfc_e = _np(vn)[:, nlev - 1] * grad
    idx = (e2c[c2e][:, :, 0] != np.arange(grid.n_cells)[:, None]).astype(int)
    e_inn_c = (_np(grid.edge_cell_length)[c2e, idx] * _np(grid.primal_edge_length)[c2e]
               / _np(grid.cell_area)[:, None])
    wsfc_c = np.sum(wsfc_e[c2e] * e_inn_c, axis=1)
    w = np.zeros((grid.n_cells, nlev + 1))
    w[:, 1:] = wsfc_c[:, None] * _np(vct_b)[None, 1:]
    w[:, nlev] = wsfc_c
    return w


def vct_b_profile(metrics):
    """icon4py ``vct_b = exp(-vct_a / 5000)``."""
    return np.exp(-_np(metrics.vct_a) / 5000.0)


def zonal_to_normal(u, grid):
    """Edge-normal wind of a purely zonal wind ``u`` at edges (ICON
    ``zonalwind_2_normalwind``: ``vn = u * primal_normal_x``)."""
    return _np(u) * _np(grid.primal_normal_v1)[:, None]


def uv_to_normal(u, v, grid):
    """Edge-normal wind from zonal / meridional components at edges."""
    return (_np(u) * _np(grid.primal_normal_v1)[:, None]
            + _np(v) * _np(grid.primal_normal_v2)[:, None])


# --------------------------------------------------------------------------- #
# Jablonowski-Williamson (2006) on height levels -- icon4py port
# --------------------------------------------------------------------------- #

def jablonowski_williamson_topography(grid, *, u0: float = 35.0, eta_0: float = 0.252,
                                      omega: float = constants.Omega):
    """JW (2006) eq. (9) surface height [m] on cells (icon4py
    ``topography/analytical/jablonowski_williamson.py``): the mountain that
    makes ``p_s = p_sfc`` everywhere in the balanced JW state.  Build the
    metrics with it before calling :func:`jablonowski_williamson`."""
    lat = _np(grid.cell_lat)
    sl, cl = np.sin(lat), np.cos(lat)
    fac1 = u0 * math.cos((1.0 - eta_0) * (math.pi / 2)) ** 1.5
    fac2 = (-2.0 * sl ** 6 * (cl ** 2 + 1.0 / 3.0) + 1.0 / 6.3) * fac1
    fac3 = (1.6 * cl ** 3 * (sl ** 2 + 2.0 / 3.0) - 0.5 * (math.pi / 2)) * grid.radius * omega
    return fac1 * (fac2 + fac3) / constants.g


def jablonowski_williamson(grid, metrics, *, perturbed: bool = True, u0: float = 35.0,
                           temp0: float = 288.0, eta_0: float = 0.252, eta_t: float = 0.2,
                           gamma: float = 0.005, dtemp: float = 4.8e5, p_sfc: float = 1.0e5,
                           amplitude: float = 1.0, lon_c: float = math.pi / 9.0,
                           lat_c: float = 2.0 * math.pi / 9.0, newton_iterations: int = 100,
                           omega: float = constants.Omega) -> ICONNHState:
    """icon4py ``jablonowski_williamson`` (ICON jabw / jabw_s).  ``perturbed=False``
    sets the u perturbation amplitude to 0 (steady state, ICON ``jabw_s``)."""
    rd, g, cpd = constants.R_d, constants.g, constants.c_pd
    m = metrics
    nC, nlev = grid.n_cells, m.nlev
    lat = _np(grid.cell_lat)
    geopot = g * _np(m.z_mc)
    sl, cl = np.sin(lat), np.cos(lat)
    fac1 = (1.0 / 6.3 - 2.0 * sl ** 6 * (cl ** 2 + 1.0 / 3.0))[:, None]
    fac2 = ((8.0 / 5.0 * cl ** 3 * (sl ** 2 + 2.0 / 3.0) - 0.25 * math.pi)
            * grid.radius * omega)[:, None]
    lapse = rd * gamma / g
    eta = np.full((nC, nlev), 1e-7)
    for _ in range(newton_iterations):
        ev = (eta - eta_0) * math.pi * 0.5
        ce, se = np.cos(ev), np.sin(ev)
        t_avg = temp0 * eta ** lapse
        gp_avg = temp0 * g / gamma * (1.0 - eta ** lapse)
        strat = eta < eta_t
        t_avg = np.where(strat, t_avg + dtemp * (eta_t - eta) ** 5, t_avg)
        gp_avg = np.where(strat, gp_avg - rd * dtemp * (
            (np.log(eta / eta_t) + 137.0 / 60.0) * eta_t ** 5 - 5.0 * eta_t ** 4 * eta
            + 5.0 * eta_t ** 3 * eta ** 2 - 10.0 / 3.0 * eta_t ** 2 * eta ** 3
            + 1.25 * eta_t * eta ** 4 - 0.2 * eta ** 5), gp_avg)
        gp = gp_avg + u0 * ce ** 1.5 * (fac1 * u0 * ce ** 1.5 + fac2)
        temp = t_avg + 0.75 * eta * math.pi * u0 / rd * se * np.sqrt(ce) * (
            2.0 * u0 * fac1 * ce ** 1.5 + fac2)
        eta = eta - (gp - geopot) / (-rd / eta * temp)
    eta_v = (eta - eta_0) * math.pi * 0.5
    exner = (eta * p_sfc / constants.p_ref) ** (rd / cpd)
    theta_v = temp / exner
    c_lin_e = _np(grid.c_lin_e)
    e2c = np.asarray(grid.e2c)
    eta_v_e = c_lin_e[:, 0, None] * eta_v[e2c[:, 0]] + c_lin_e[:, 1, None] * eta_v[e2c[:, 1]]
    elat, elon = _np(grid.edge_lat)[:, None], _np(grid.edge_lon)[:, None]
    u = u0 * np.cos(eta_v_e) ** 1.5 * np.sin(2.0 * elat) ** 2
    amp = amplitude if perturbed else 0.0
    if amp > 1.0e-20:
        ang = np.arccos(np.clip(np.sin(lat_c) * np.sin(elat)
                                + np.cos(lat_c) * np.cos(elat) * np.cos(elon - lon_c), -1.0, 1.0))
        u = u + amp * np.exp(-(10.0 * ang) ** 2)
    vn = zonal_to_normal(u, grid)
    w = init_w(vn, grid, m, vct_b_profile(m))
    rho, exner, theta_v = hydrostatic_adjustment(exner, theta_v, m)
    return make_state(jnp.asarray(vn), jnp.asarray(w), jnp.asarray(rho), jnp.asarray(exner),
                      jnp.asarray(theta_v), m)


# --------------------------------------------------------------------------- #
# rest states
# --------------------------------------------------------------------------- #

def isothermal_zonal_flow(grid, metrics, *, T0: float, u0: float, p_zonal) -> ICONNHState:
    """Isothermal ``T0`` atmosphere in solid-body zonal flow ``u = u0 cos(lat)``,
    gradient-wind balanced in height coordinates:
    ``p(lat, z) = p_zonal(lat) * exp(-g z / (R_d T0))`` (any terrain; with
    ``p_zonal`` the DCMIP 2008 Eq. (83) zonal factor this is the mountain Rossby
    wave state, with ``u0 = 0`` and a constant the rest state).  Discretely
    balanced with ICON's constant-theta_v adjustment."""
    rd, cpd, g = constants.R_d, constants.c_pd, constants.g
    z = _np(metrics.z_mc)
    lat = _np(grid.cell_lat)
    p = _np(p_zonal(lat))[:, None] * np.exp(-g * z / (rd * T0))
    exner = (p / constants.p_ref) ** (rd / cpd)
    theta_v = T0 / exner
    rho, exner = hydrostatic_adjustment_constant_thetav(exner, theta_v, metrics)
    u = u0 * np.cos(_np(grid.edge_lat))[:, None] * np.ones((1, metrics.nlev))
    vn = zonal_to_normal(u, grid)
    w = init_w(vn, grid, metrics, vct_b_profile(metrics))
    return make_state(jnp.asarray(vn), jnp.asarray(w), jnp.asarray(rho), jnp.asarray(exner),
                      jnp.asarray(theta_v), metrics)


def rest_state(grid, metrics, *, p_of_z, T_of_z) -> ICONNHState:
    """Atmosphere at rest with analytic ``p(z)``, ``T(z)`` (any terrain; e.g.
    DCMIP 2012 2-0-0), discretely balanced by ICON's adjustment (T_v kept)."""
    rd, cpd = constants.R_d, constants.c_pd
    z = _np(metrics.z_mc)
    exner = (_np(p_of_z(z)) / constants.p_ref) ** (rd / cpd)
    theta_v = _np(T_of_z(z)) / exner
    rho, exner, theta_v = hydrostatic_adjustment(exner, theta_v, metrics)
    zeros_e = jnp.zeros((grid.n_edges, metrics.nlev))
    zeros_w = jnp.zeros((grid.n_cells, metrics.nlev + 1))
    return make_state(zeros_e, zeros_w, jnp.asarray(rho), jnp.asarray(exner),
                      jnp.asarray(theta_v), metrics)


def state_from_columns(grid, metrics, *, T_v, p, u, v, tracers=None) -> ICONNHState:
    """State from cell columns on ``metrics.z_mc`` (e.g. a reanalysis
    interpolated to the model's heights): virtual temperature ``T_v`` [K],
    pressure ``p`` [Pa], geographic wind ``u, v`` [m/s], all ``(nC, nlev)``.
    Winds to the edges with ICON's linear cell-to-edge interpolation
    (``operators_icon.cell_to_edge``), then the edge-normal projection; ``w``
    from :func:`init_w`; ICON's hydrostatic adjustment (``T_v`` kept, the
    lowest level's exner kept)."""
    exner = _np(exner_function(jnp.asarray(_np(p))))
    rho, exner, theta_v = hydrostatic_adjustment(exner, _np(T_v) / exner, metrics)
    vn = uv_to_normal(_np(cell_to_edge(jnp.asarray(_np(u)), grid)),
                      _np(cell_to_edge(jnp.asarray(_np(v)), grid)), grid)
    w = init_w(vn, grid, metrics, vct_b_profile(metrics))
    return make_state(jnp.asarray(vn), jnp.asarray(w), jnp.asarray(rho), jnp.asarray(exner),
                      jnp.asarray(theta_v), metrics, tracers=tracers)


def isothermal_rest(grid, metrics, T0: float = 300.0, p_sfc: float = 1.0e5) -> ICONNHState:
    """Isothermal atmosphere at rest over any terrain (``p = p_sfc exp(-g z / R T0)``)."""
    return isothermal_zonal_flow(grid, metrics, T0=T0, u0=0.0,
                                 p_zonal=lambda lat: np.full_like(lat, p_sfc))


# --------------------------------------------------------------------------- #
# DCMIP 2012 test 3-1 (nonhydrostatic gravity waves, small planet)
# --------------------------------------------------------------------------- #

def dcmip31_gravity_wave(grid, metrics, *, u0: float = 20.0, N: float = 0.01,
                         T_eq: float = 300.0, p_eq: float = 1.0e5, d: float = 5000.0,
                         dtheta: float = 1.0, Lz: float = 20000.0,
                         lon_c: float = 2.0 * math.pi / 3.0, lat_c: float = 0.0) -> ICONNHState:
    """DCMIP 2012 test 3-1 (Ullrich et al. 2012, eqs. for z-based models):
    constant-N background in solid-body rotation on a reduced planet (the grid
    radius carries the reduction, ``Omega = 0``), plus a ``dtheta`` potential
    temperature bubble ``d^2/(d^2+r^2) sin(2 pi z / Lz)``.  The background
    (analytic T_s(lat), p_s(lat), theta(z)) is put into discrete balance with
    ICON's hydrostatic adjustment; the perturbation is added on top (as in the
    DCMIP specification) and rho follows from the equation of state."""
    rd, cpd, g = constants.R_d, constants.c_pd, constants.g
    kappa = rd / cpd
    a = grid.radius
    # DCMIP 2012 eq. G = g^2 / (N^2 c_p) = g / (N^2 c_p / g)
    G = g / (N * N * cpd / g)
    lat = _np(grid.cell_lat)[:, None]
    lon = _np(grid.cell_lon)[:, None]
    z = _np(metrics.z_mc)
    Ts = G + (T_eq - G) * np.exp(-u0 * N * N / (4.0 * g * g) * (u0 + 0.0) * (np.cos(2 * lat) - 1.0))
    ps = p_eq * np.exp(u0 / (4.0 * G * rd) * (u0 + 0.0) * (np.cos(2 * lat) - 1.0)) * (
        Ts / T_eq) ** (1.0 / kappa)
    p = ps * ((G / Ts) * np.exp(-N * N * z / g) + 1.0 - G / Ts) ** (1.0 / kappa)
    # DCMIP 2012 test 3-1, eq. (91): T = G + (T_s - G) exp(N^2 z / g), hydrostatic
    # with p (eq. 94) above
    T = G + (Ts - G) * np.exp(N * N * z / g)
    exner = (p / constants.p_ref) ** kappa
    theta = T / exner
    rho, exner, theta = hydrostatic_adjustment(exner, theta, metrics)
    r = a * np.arccos(np.clip(np.sin(lat_c) * np.sin(lat)
                              + np.cos(lat_c) * np.cos(lat) * np.cos(lon - lon_c), -1.0, 1.0))
    s = d * d / (d * d + r * r)
    theta = theta + dtheta * s * np.sin(2.0 * math.pi * z / Lz)
    rho = rho_from_exner_theta(exner, theta)
    u = u0 * np.cos(_np(grid.edge_lat))[:, None] * np.ones((1, metrics.nlev))
    vn = zonal_to_normal(u, grid)
    w = jnp.zeros((grid.n_cells, metrics.nlev + 1))
    return make_state(jnp.asarray(vn), w, jnp.asarray(rho), jnp.asarray(exner),
                      jnp.asarray(theta), metrics)
