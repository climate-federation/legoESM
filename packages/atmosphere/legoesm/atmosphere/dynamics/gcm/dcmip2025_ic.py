"""DCMIP-2025 idealized initial-condition primitives (package home).

Single source of truth for the DCMIP-2025 reference-atmosphere profiles, the
per-case parameter dictionaries, and the squall-line sounding used by BOTH the
production spectral-NH initializers (``spectral_nh.dcmip25_tcN_init_spectral``)
and the cubed-sphere test-case builders under
``tests/atmosphere/nonhydrostatic/test_cases/dcmip2025/``.

Previously these primitives lived only in the test tree and the production
``spectral_nh`` initializers imported them via ``from tests...`` — an inverted
package->tests dependency (audit item 9).  They are pure functions of
the test modules now re-export from here.

Only ``DCMIP2025_GAP_FLOW_PARAMS`` holds the values of the published DCMIP-2025
case 2a. ``LEGOESM_TC2_PARAMS`` is a mountain flow of our own (both subcases):
its results cannot be compared with the paper (#3119). Cases 1 and 3 have no
published specification to check ``TC1_PARAMS`` and ``TC3_PARAMS`` against.

References
----------
- Andrews et al. (2026): A mountain-generated mesoscale test case from
  DCMIP-2025: gap flow and vortex shedding variants. Geosci. Model Dev., 19,
  12089-12119, doi:10.5194/gmd-19-12089-2026.
- DCMIP-2025: https://sites.google.com/umich.edu/dcmip-2025/
- Klemp et al. (2015): Idealized Global Nonhydrostatic Atmospheric Test Cases
  on a Reduced-Radius Sphere.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics._shared import exner_function
from legoesm.grids.vertical import create_height_coordinate_from_z_half
from legoesm.thermo import saturation_mixing_ratio

if TYPE_CHECKING:
    from legoesm.grids.voronoi import VoronoiMesh


# ==============================================================================
# Reference-atmosphere potential-temperature profiles theta_0(z)
# ==============================================================================

def isothermal_theta_ref(T0: float = 300.0):
    """Return ``theta_0(z)`` for an isothermal atmosphere (T = const).

    Hydrostatic pressure ``p(z) = p_ref * exp(-z/H_s)`` with scale height
    ``H_s = R_d*T0/g``; ``theta = T0 * (p_ref/p)^kappa`` increases upward.
    """
    R_d = constants.R_d
    g = constants.g
    p_0 = constants.p_ref

    def theta_fn(z):
        H_s = R_d * T0 / g
        p = p_0 * jnp.exp(-z / H_s)
        return T0 / exner_function(p)  # θ = T / Π,  Π=(p/p_ref)^κ

    return theta_fn


def piecewise_lapse_theta_ref(
    T_s: float = 300.0,
    lapse_tropo: float = -5.0e-3,
    lapse_strato: float = 5.0e-3,
    z_tropopause: float = 20000.0,
):
    """Return ``theta_0(z)`` for a piecewise-linear temperature profile.

    Parameters
    ----------
    T_s : float
        Surface temperature [K].
    lapse_tropo : float
        Tropospheric lapse rate [K/m] (negative for decreasing T).
    lapse_strato : float
        Stratospheric lapse rate [K/m] (positive for increasing T).
    z_tropopause : float
        Tropopause height [m].
    """
    R_d = constants.R_d
    g = constants.g
    p_0 = constants.p_ref

    def theta_fn(z):
        # Temperature profile.
        T_trop = T_s + lapse_tropo * jnp.minimum(z, z_tropopause)
        T_above = T_trop + lapse_strato * jnp.maximum(z - z_tropopause, 0.0)
        T = jnp.where(z <= z_tropopause, T_s + lapse_tropo * z, T_above)

        # Tropospheric pressure: p = p_0*(T/T_s)^(-g/(R_d*gamma)).
        T_ratio = jnp.clip(
            T_s + lapse_tropo * jnp.minimum(z, z_tropopause), 100.0, None
        ) / T_s
        exponent_tropo = -g / (R_d * lapse_tropo)
        p_tropo = p_0 * T_ratio ** exponent_tropo

        # At the tropopause.
        T_at_trop = T_s + lapse_tropo * z_tropopause
        T_ratio_trop = jnp.clip(T_at_trop, 100.0, None) / T_s
        p_at_trop = p_0 * T_ratio_trop ** exponent_tropo

        # Stratospheric pressure (above tropopause).
        dz_above = jnp.maximum(z - z_tropopause, 0.0)
        T_strato = T_at_trop + lapse_strato * dz_above
        safe_lapse = jnp.where(
            jnp.abs(lapse_strato) > 1e-10, lapse_strato, 1e-10,
        )
        exponent_strato = -g / (R_d * safe_lapse)
        T_ratio_strato = (
            jnp.clip(T_strato, 100.0, None)
            / jnp.clip(T_at_trop, 100.0, None)
        )
        p_strato = p_at_trop * T_ratio_strato ** exponent_strato

        p = jnp.where(z <= z_tropopause, p_tropo, p_strato)
        return T / exner_function(p)  # θ = T / Π,  Π=(p/p_ref)^κ

    return theta_fn


# ==============================================================================
# Squall-line (TC3) thermodynamic sounding
# ==============================================================================

def squall_line_sounding(z, params):
    """Squall-line sounding ``(T, theta, p)`` at height ``z``.

    Tropospheric lapse rate transitioning to an isothermal stratosphere; the
    pressure is the hydrostatic integral of that temperature profile.
    """
    T_s = params["T_s"]
    T_tr = params["T_tropopause"]
    z_tr = params["z_tropopause"]
    p_s = params["p_s"]
    g = constants.g
    R_d = constants.R_d

    gamma = (T_s - T_tr) / z_tr

    T_tropo = T_s - gamma * jnp.minimum(z, z_tr)
    T = jnp.where(z <= z_tr, T_tropo, T_tr)

    T_ratio = jnp.clip(T_tropo, 100.0, None) / T_s
    exponent = g / (R_d * gamma)
    p_tropo = p_s * T_ratio ** exponent

    T_at_tr = T_s - gamma * z_tr
    p_at_tr = p_s * (jnp.clip(T_at_tr, 100.0, None) / T_s) ** exponent

    dz_above = jnp.maximum(z - z_tr, 0.0)
    p_strato = p_at_tr * jnp.exp(-g * dz_above / (R_d * T_tr))

    p = jnp.where(z <= z_tr, p_tropo, p_strato)
    theta = T / exner_function(p)  # θ = T / Π,  Π=(p/p_ref)^κ
    return T, theta, p


def squall_line_theta_fn(params):
    """Return ``theta_0(z)`` for the squall-line sounding."""
    def theta_fn(z):
        _, theta, _ = squall_line_sounding(z, params)
        return theta
    return theta_fn


# ==============================================================================
# Per-case parameter dictionaries
# ==============================================================================

TC1_PARAMS = {
    "T_s": 300.0,                    # Surface temperature [K]
    "lapse_tropo": -5.0e-3,          # Tropospheric lapse rate [K/m]
    "lapse_strato": 5.0e-3,          # Stratospheric lapse rate [K/m]
    "z_tropopause": 20000.0,         # Tropopause height [m]
    "H": 40000.0,                    # Model top [m]
    "u0": 20.0,                      # Background zonal wind [m/s]
    "mountain_lat": 20.0 * jnp.pi / 180.0,  # Mountain center latitude [rad]
    "mountain_lon": 0.0,             # Mountain center longitude [rad]
    "mountain_height": 2000.0,       # Mountain peak [m]
    "mountain_halfwidth": 72.0e3,    # Mountain half-width [m]
    "sponge_width": 10000.0,         # Sponge layer width from top [m]
    "sponge_coeff": 0.05,            # Sponge damping rate [1/s]
}


# Our own mountain flow, NOT the published DCMIP-2025 case 2 (#3119).  Published
# (Andrews et al. 2026) against ours: T0 288 K / 250 K, u0 10 / 20 m/s, top 20 /
# 30 km, damping of u and v towards the initial wind with 100 s from 10 km /
# of u, w and theta' towards rest with 8640 s from 15 km.  Gap flow: see
# DCMIP2025_GAP_FLOW_PARAMS.  Vortex shedding: mountain at 20N / 10N, Gaussian
# width 12.5 / 50 km, height 2000 m in both, 24 h.
LEGOESM_TC2_PARAMS = {
    "small_earth_factor": 20.0,      # Radius reduction factor
    # ROTATING, as the published case: radius is
    # reduced by X=20 AND Coriolis is increased by X.  (An earlier edit
    # set this False by analogy with FV3's HIWPP Schaer mountain-wave
    # cases 33-35, which do zero f0/fC at tools/test_cases.F90:3079 —
    # but those are a DIFFERENT test, not TC2's gap-flow / vortex-
    # shedding case.  Non-rotation here is an explicit opt-in
    # (``params={"rotating": False}``) for attribution experiments, not
    # the case default.)
    "rotating": True,
    "T0": 250.0,                     # Isothermal temperature [K]
    "u0": 20.0,                      # Background zonal wind [m/s]
    "H": 30000.0,                    # Model top [m]
    "sponge_width": 15000.0,         # Sponge layer width [m]
    "sponge_coeff": 1.0 / (0.1 * 86400.0),  # 0.1-day timescale [1/s]
    # Gap flow (2a) specific.
    "chain_h0": 2000.0,              # Mountain chain height [m]
    "chain_halfwidth_lon": 50.0e3,   # E-W half-width [m] (on small Earth)
    "chain_halfwidth_lat": 500.0e3,  # N-S half-extent [m]
    "gap_halfwidth": 50.0e3,         # Gap half-width [m]
    "chain_lon": jnp.pi,             # Chain center longitude [rad]
    "gap_lat": 0.0,                  # Gap latitude [rad]
    # Vortex shedding (2b) specific.
    "mountain_h0": 2000.0,           # Mountain height [m]
    "mountain_d": 50.0e3,            # Mountain half-width [m]
    "mountain_lat": 10.0 * jnp.pi / 180.0,  # Off-equator for asymmetry [rad]
    "mountain_lon": jnp.pi,
}


# DCMIP-2025 case 2a as published: Andrews et al. (2026), Table 1 and Sects. 2.3,
# 2.4 and 4.1.  The paper runs it with and without rotation.
DCMIP2025_GAP_FLOW_PARAMS = {
    "small_earth_factor": 20.0,      # X: radius / X, rotation rate * X
    "rotating": True,
    "T0": 288.0,                     # Isothermal temperature [K]
    "u0": 10.0,                      # Zonal wind at the equator [m/s]
    "p_sp": 1.0e5,                   # Surface pressure at the poles [Pa]
    # Orography, Eqs. 18-20; extents are the full widths at 10 % height.
    "h0": 1500.0,                    # Mountain height [m]
    "extent_lon": 40.0e3,            # Chain, west to east [m]
    "extent_lat": 300.0e3,           # Chain, south to north [m]
    "extent_gap": 50.0e3,            # Gap [m]
    "shape_exponent": 10,            # e_1 = e_2 = e_3
    "lon_c": jnp.pi,                 # Centre of the gap [rad]
    "lat_c": 0.0,
    # Levels, Eqs. 9-10 (57 layers).
    "H": 20000.0,                    # Model top z_T [m]
    "dz_min": 100.0,                 # Layer thickness below z_L [m]
    "dz_max": 500.0,                 # Largest layer thickness [m]
    "z_L": 1000.0,                   # Stretching from here [m]
    "z_U": 6000.0,                   # ... to here [m]
    "stretch_power": 1.01679,        # dz_k = dz_(k-1) ** gamma, a POWER
    # Rayleigh damping of the horizontal wind only, Eqs. 11 and 13.
    "damping_base": 10000.0,         # z_c [m]
    "damping_time": 100.0,           # tau [s]
    "duration_h": 12.0,
    "z_diagnostic": 300.0,           # Height of the published maps [m]
}


TC3_PARAMS = {
    "small_earth_factor": 60.0,
    # NON-ROTATING: the official DCMIP-2025 TC3 (squall line) specifies
    # no Coriolis, matching FV3's HIWPP super-cell (f0 = fC = 0,
    # tools/test_cases.F90:3319-3320) and our own MPAS sibling, which
    # already passes omega=0.0 (test_case_3_mpas.py:125).  NOTE the
    # IC is still initialised with rho_prime = 0 rather than a
    # cyclostrophically balanced state (test_case_3.py) — a separate,
    # unclosed fidelity gap.
    "rotating": False,
    "H": 20000.0,                     # Model top [m]
    "n_levels": 40,
    # Sounding parameters.
    "T_s": 302.0,                     # Surface temperature [K]
    "T_tropopause": 213.0,            # Tropopause temperature [K]
    "z_tropopause": 12000.0,          # Tropopause height [m]
    "p_s": 1.0e5,                     # Surface pressure [Pa]
    "RH_low": 0.95,                   # Surface relative humidity
    "RH_high": 0.0,                   # Stratospheric relative humidity
    "RH_transition_z": 8000.0,        # RH transition height [m]
    # Wind shear.
    "U_s": 30.0,                      # Shear magnitude [m/s]
    "z_s": 5000.0,                    # Shear layer height [m]
    "U_c": 0.0,                       # Surface velocity [m/s]
    # Bubbles.
    "n_bubbles": 9,
    "bubble_dtheta": 3.0,             # Perturbation amplitude [K]
    "bubble_rh": 5.0e3,               # Horizontal half-width [m]
    "bubble_rz": 1500.0,              # Vertical half-width [m]
    "bubble_zc": 1500.0,              # Bubble center height [m]
    "bubble_spacing": 10.0e3,         # Spacing between bubbles [m]
    "bubble_lon": jnp.pi,             # Bubble line longitude [rad]
    # Sponge.
    "sponge_width": 5000.0,
    "sponge_coeff": 0.05,
}


# ==============================================================================
# DCMIP-2025 gap flow as published (Andrews et al. 2026)
# ==============================================================================

def dcmip2025_gap_flow_orography(lat, lon, radius, params):
    """Mountain chain with a gap ``z_s(lat, lon)`` [m], Eqs. 18-20."""
    e = params["shape_exponent"]

    def bump(angle, extent):
        d = extent / (2.0 * radius) * math.log(10.0) ** (-1.0 / e)
        return jnp.exp(-(angle / d) ** e)

    dlat = lat - params["lat_c"]
    dlon = jnp.mod(lon - params["lon_c"] + jnp.pi, 2.0 * jnp.pi) - jnp.pi
    return (params["h0"] * bump(dlon, params["extent_lon"])
            * bump(dlat, params["extent_lat"])
            * (1.0 - bump(dlat, params["extent_gap"])))


def dcmip2025_gap_flow_z_half(params):
    """Layer interfaces [m], top to surface, Eqs. 9-10.

    The rule gives 57 layers and ends at 20007.5 m, the first interface at or
    above the nominal 20 km."""
    z, dz = [0.0], params["dz_min"]
    while z[-1] < params["H"]:
        if z[-1] >= params["z_L"]:
            dz = (params["dz_max"] if z[-1] > params["z_U"]
                  else min(dz ** params["stretch_power"], params["dz_max"]))
        z.append(z[-1] + dz)
    return jnp.asarray(z[::-1])


def isothermal_solid_body_pressure(lat, z, radius, omega, params):
    """Pressure [Pa] that balances ``u = u0 cos(lat)`` at temperature ``T0``,
    Eqs. 1e and 2 (``N^2 / (g^2 kappa) = 1 / (R_d T0)``)."""
    RT = constants.R_d * params["T0"]
    u0 = params["u0"]
    return params["p_sp"] * jnp.exp(
        u0 * (u0 + 2.0 * omega * radius) / (2.0 * RT) * jnp.cos(lat) ** 2
        - constants.g * z / RT)


# ==============================================================================
# Cyclostrophic balance of the reduced-radius moist-convection cases
# ==============================================================================

def cyclostrophic_balance_theta_exner(lat, z, theta_eq, exner_eq, u_eq,
                                      n_quad: int = 4001, n_iter: int = 30,
                                      check_hydrostatic: bool = True):
    """Balanced ``(theta, exner)(lat, z)`` for the zonal wind
    ``u = u_eq(z) cos(lat)`` on a NON-rotating sphere (Klemp et al. 2015;
    DCMIP2016 supercell, Zarzycki et al. 2019, Eqs. 1-2, 14-15):

        d(exner)/dz       = -g / (c_p theta)                 (hydrostatic)
        u^2 tan(lat)      = -c_p theta d(exner)/d(lat)       (cyclostrophic)

    so that, eliminating exner,

        d(theta)/d(lat) = sin(2 lat)/(2 g) [u_eq^2 dtheta/dz - theta du_eq^2/dz]

    integrated from the equator (theta = theta_eq) by fixed-point iteration
    (Eq. 14), and exner(lat, z) = exner_eq(z) - int_0^lat u^2 tan / (c_p
    theta) (Eq. 15).  The sphere radius cancels from both relations, so the
    same profiles balance any reduced-radius (small-planet) sphere; what the
    reduction changes is how strong the metric (centrifugal) term u^2 tan/a
    is relative to the rest of the dynamics (X times larger).  ``theta`` is
    whatever potential temperature the caller passes: the moist builder passes
    the density potential temperature of the core, so the state is balanced
    for the equations the dycore integrates.

    ``lat``: (n_lat,) [rad]; ``z``: (nlev,) [m] in any monotone order;
    ``theta_eq``, ``exner_eq``, ``u_eq``: (nlev,).  Returns numpy
    ``theta, exner`` of shape (n_lat, nlev).  Uses a fine quadrature grid in
    |lat| (the balanced fields are even in lat) and centred differences in z.

    The theta solve is the reference fixed-point (Picard) iteration of
    DCMIP2016 Eq. 14 ("converges to machine epsilon after ~10 iterations"
    for the smooth soundings it targets).  It is not unconditionally
    convergent: for profiles with structure much finer than the
    cyclostrophic displacement (e.g. metre-scale theta noise) it can
    exhaust ``n_iter`` -- it then raises instead of returning an
    unconverged state; raise ``n_iter`` or smooth the profile.

    ``check_hydrostatic`` (default True) refuses equatorial profiles whose
    exner drop across a layer lies outside the endpoint bracket of
    int g/(c_p theta) dz (10 % margin).  The bracket assumes theta monotone
    WITHIN each layer; for a column sampled across an unresolved interior
    temperature extremum pass ``check_hydrostatic=False``.
    """
    import numpy as np

    if n_quad < 101:
        raise ValueError(f"n_quad={n_quad}: need >= 101 quadrature points in |lat|")
    g, c_p = constants.g, constants.c_pd
    z = np.asarray(z, dtype=np.float64)
    th_eq = np.asarray(theta_eq, dtype=np.float64)
    ex_eq = np.asarray(exner_eq, dtype=np.float64)
    u2 = np.asarray(u_eq, dtype=np.float64) ** 2
    # The equatorial profiles must themselves be hydrostatic (the balance
    # only adds the off-equator correction): d(exner)/dz = -g/(c_p theta).
    # Layer-wise, quadrature-aware: for theta monotone across a layer the
    # exact exner drop int g/(c_p theta) dz lies between the endpoint
    # bounds (g/c_p) |dz| min(1/theta) and (g/c_p) |dz| max(1/theta);
    # require the supplied drop inside that bracket widened by 10 %.
    dz_l = np.diff(z)
    drop = -np.diff(ex_eq) * np.sign(dz_l)            # > 0 going up
    inv = 1.0 / th_eq
    lo = g / c_p * np.abs(dz_l) * np.minimum(inv[1:], inv[:-1])
    hi = g / c_p * np.abs(dz_l) * np.maximum(inv[1:], inv[:-1])
    bad = (drop < 0.9 * lo) | (drop > 1.1 * hi)
    if check_hydrostatic and np.any(bad):
        raise ValueError(
            "cyclostrophic balance: equatorial (theta_eq, exner_eq) are not "
            f"hydrostatic ({int(bad.sum())} of {bad.size} layers outside the "
            "quadrature bracket of int g/(c_p theta) dz)")
    lat_np = np.asarray(lat, dtype=np.float64)
    if not (np.all(np.isfinite(lat_np))
            and np.all(np.abs(lat_np) <= 0.5 * np.pi + 1e-6)):  # fp32 poles
        raise ValueError("cyclostrophic balance: latitudes must be finite, |lat| <= pi/2")
    lat_np = np.clip(lat_np, -0.5 * np.pi, 0.5 * np.pi)
    phi = np.linspace(0.0, 0.5 * np.pi, n_quad)          # (nq,)
    du2 = np.gradient(u2, z)                              # (nlev,)

    def cumtrapz(f):                                      # along axis 0
        out = np.zeros_like(f)
        out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(phi)[:, None],
                            axis=0)
        return out

    s2 = np.sin(2.0 * phi)[:, None]
    theta = np.broadcast_to(th_eq, (n_quad, z.size)).copy()
    done = False
    for _ in range(n_iter):
        dth = np.gradient(theta, z, axis=1)
        theta_new = th_eq[None, :] + cumtrapz(
            s2 / (2.0 * g) * (u2[None, :] * dth - theta * du2[None, :]))
        done = np.max(np.abs(theta_new - theta)) < 1e-12 * np.max(theta)
        theta = theta_new
        if done:
            break
    if not done:
        raise RuntimeError(
            f"cyclostrophic balance: theta iteration not converged in "
            f"{n_iter} iterations")
    if not (np.all(np.isfinite(theta)) and np.all(theta > 0.0)):
        raise RuntimeError("cyclostrophic balance: non-finite or non-positive theta")
    # u^2 tan(lat) = u_eq^2 cos(lat) sin(lat)
    integrand = u2[None, :] * (np.sin(phi) * np.cos(phi))[:, None] / (
        c_p * theta)
    exner = ex_eq[None, :] - cumtrapz(integrand)
    if not (np.all(np.isfinite(exner)) and np.all(exner > 0.0)):
        raise RuntimeError("cyclostrophic balance: non-finite or non-positive exner")
    a = np.abs(lat_np)
    th_out = np.stack([np.interp(a, phi, theta[:, k]) for k in range(z.size)],
                      axis=-1)
    ex_out = np.stack([np.interp(a, phi, exner[:, k]) for k in range(z.size)],
                      axis=-1)
    return th_out, ex_out


def squall_line_qv(z, params):
    """Vapour mixing ratio ``q_v(z)`` of the squall-line sounding."""
    T, _, p = squall_line_sounding(z, params)
    rh = jnp.clip(params["RH_low"] * jnp.exp(-z / params["RH_transition_z"]),
                  params["RH_high"], params["RH_low"])
    return rh * saturation_mixing_ratio(T, p)


def tc3_balanced_perturbations(lat, height_coord, u_eq, *, params, density):
    """``(theta', rho')`` at latitudes ``lat`` (any 1-D point set: Gaussian
    latitudes, MPAS cell centres, flattened cube cells) for the balanced
    TC3 state with ``u = u_eq(z) cos(lat)`` -- the shared construction all
    TC3 arms discretize on their native grid.

    The balance is the moist one (DCMIP2016 supercell): hydrostatic and
    cyclostrophic in the density potential temperature the core's pressure
    gradient and buoyancy use, with the sounding's ``theta`` and ``q_v(z)``
    as the equatorial column.  ``density`` names the core's prognostic
    density as in ``moist_theta_factors``: ``"total"`` (``theta_rho = theta
    (1 + (R_v/R_d - 1) q)``) or ``"dry"`` (``theta_rho = theta (1 +
    (R_v/R_d) q) / (1 + q)``, and ``rho`` is the dry-air density).
    :func:`cyclostrophic_balance_theta_exner` solves for ``theta_rho`` and
    exner; rho' follows from the equation of state.  Perturbations are
    relative to the dry reference of ``height_coord``.  Returns jax arrays of
    shape ``(len(lat), nlev)``.
    """
    import numpy as np

    if density not in ("total", "dry"):
        raise ValueError(f"unknown density {density!r}: 'total' or 'dry'")

    def water_factor(z):
        q = squall_line_qv(z, params)
        eps = constants.R_v / constants.R_d
        if density == "total":
            return 1.0 + (eps - 1.0) * q
        return (1.0 + eps * q) / (1.0 + q)

    theta_fn = squall_line_theta_fn(params)
    moist = create_height_coordinate_from_z_half(
        height_coord.z_half,
        theta_ref_fn=lambda z: theta_fn(z) * water_factor(z))
    lat = np.asarray(lat, dtype=np.float64).ravel()
    th_rho, ex = cyclostrophic_balance_theta_exner(
        lat, height_coord.z_full, moist.theta_ref, moist.exner_ref, u_eq)
    th_rho = jnp.asarray(th_rho)
    ex = jnp.asarray(ex)
    factor = water_factor(height_coord.z_full)[None, :]
    rho = height_coord.rho_ref[None, :] * (
        (ex / height_coord.exner_ref[None, :])
        ** (constants.c_vd / constants.R_d)
        * height_coord.theta_ref[None, :] / th_rho)
    if density == "dry":
        rho = rho / (1.0 + squall_line_qv(height_coord.z_full, params))[None, :]
    theta_p = th_rho / factor - height_coord.theta_ref[None, :]
    return theta_p, rho - height_coord.rho_ref[None, :]


def schaer_mountain_profile(
    lat: jnp.ndarray,
    lon: jnp.ndarray,
    radius: float,
    h0: float = 2000.0,
    halfwidth: float = 72.0e3,
    lat0: float = 0.349,  # ~20 deg N
    lon0: float = 0.0,
) -> jnp.ndarray:
    """Compute Schaer-type mountain topography from lat/lon arrays.

    z_s = h0 * exp(-((d/halfwidth)^2))

    where d is the great-circle distance from (lat0, lon0).
    Grid-agnostic: works with any lat/lon arrays of any shape.

    Parameters
    ----------
    lat : jnp.ndarray
        Latitude in radians, any shape.
    lon : jnp.ndarray
        Longitude in radians, same shape as lat.
    radius : float
        Sphere radius [m].
    h0 : float
        Mountain peak height [m].
    halfwidth : float
        Mountain half-width [m] (e-folding distance).
    lat0 : float
        Mountain center latitude [rad].
    lon0 : float
        Mountain center longitude [rad].

    Returns
    -------
    jnp.ndarray
        Surface elevation z_s, same shape as lat.
    """
    dlat = lat - lat0
    dlon = lon - lon0
    a = (jnp.sin(dlat / 2) ** 2
         + jnp.cos(lat) * jnp.cos(lat0) * jnp.sin(dlon / 2) ** 2)
    angular_dist = 2.0 * jnp.arcsin(jnp.sqrt(jnp.clip(a, 0.0, 1.0)))
    dist = angular_dist * radius
    return h0 * jnp.exp(-(dist / halfwidth) ** 2)


# Default parameters (same as cubed-sphere TC1)
TC1_MPAS_PARAMS = {
    "T_s": 300.0,
    "lapse_tropo": -5.0e-3,
    "lapse_strato": 5.0e-3,
    "z_tropopause": 20000.0,
    "H": 40000.0,
    "u0": 20.0,
    "mountain_lat": 20.0 * math.pi / 180.0,
    "mountain_lon": 0.0,
    "mountain_height": 2000.0,
    "mountain_halfwidth": 72.0e3,
}


def dcmip25_tc1_init_mpas(
    mesh: "VoronoiMesh",
    n_levels: int = 88,
    params: dict | None = None,
) -> tuple:
    """Initialize DCMIP-2025 Test Case 1 on MPAS Voronoi mesh.

    Parameters
    ----------
    mesh : VoronoiMesh
        MPAS mesh.
    n_levels : int
        Number of vertical levels.
    params : dict, optional
        Override default parameters.

    Returns
    -------
    state : MPASNonHydrostaticState
    height_coord : HeightCoordinate
    terrain_metric : TerrainMetric
    base_state : BaseState3D
        Physical-height base state; theta'=rho'=0 is relative to it.
    """
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        cross_surface_velocity,
    )
    from legoesm.core.field import Field
    from legoesm.core.state import MPASNonHydrostaticState
    from legoesm.grids.vertical import (
        compute_base_state_3d,
        compute_terrain_metric,
        create_height_coordinate,
    )

    p = {**TC1_MPAS_PARAMS, **(params or {})}

    # Reference state
    theta_fn = piecewise_lapse_theta_ref(
        T_s=p["T_s"],
        lapse_tropo=p["lapse_tropo"],
        lapse_strato=p["lapse_strato"],
        z_tropopause=p["z_tropopause"],
    )

    # Vertical coordinate
    height_coord = create_height_coordinate(n_levels, p["H"], theta_fn)

    # Mountain topography (nCells,)
    z_s = schaer_mountain_profile(
        mesh.latCell, mesh.lonCell, mesh.radius,
        h0=p["mountain_height"],
        halfwidth=p["mountain_halfwidth"],
        lat0=p["mountain_lat"],
        lon0=p["mountain_lon"],
    )

    # Terrain metric
    terrain_metric = compute_terrain_metric(z_s, height_coord)

    # Initial conditions
    nCells = mesh.nCells
    nEdges = mesh.nEdges

    # Edge-normal velocity: u_n = u0 * cos(lat_edge) * cos(angleEdge)
    # (zonal wind projected onto edge normals)
    u0 = p["u0"]
    u_edge_2d = u0 * jnp.cos(mesh.latEdge) * jnp.cos(mesh.angleEdge)
    u_data = jnp.broadcast_to(u_edge_2d[:, None], (nEdges, n_levels))

    # Vertical velocity: w = 0 at half-levels
    w_data = jnp.zeros((nCells, n_levels + 1))

    # Perturbations: zero (atmosphere in balance)
    theta_prime_data = jnp.zeros((nCells, n_levels))
    rho_prime_data = jnp.zeros((nCells, n_levels))

    # Surface geopotential
    phis_data = constants.g * z_s

    # No tracers
    tracers_data = jnp.zeros((nCells, n_levels, 0))

    state = MPASNonHydrostaticState(
        u=Field(data=u_data, name="u", dims=("nEdges", "level"), units="m/s"),
        w=Field(data=w_data, name="w", dims=("nCells", "level_half"), units="m/s"),
        theta_prime=Field(
            data=theta_prime_data, name="theta_prime",
            dims=("nCells", "level"), units="K",
        ),
        rho_prime=Field(
            data=rho_prime_data, name="rho_prime",
            dims=("nCells", "level"), units="kg/m^3",
        ),
        phis=Field(data=phis_data, name="phis", dims=("nCells",), units="m^2/s^2"),
        tracers=Field(
            data=tracers_data, name="tracers",
            dims=("nCells", "level", "tracer"), units="kg/kg",
        ),
    )

    base_state = compute_base_state_3d(height_coord, terrain_metric, theta_fn)
    # Ground w is kinematic, u.grad(z_s) (MPAS-A init, "for including terrain").
    _, w_sfc, _ = cross_surface_velocity(
        u_data, state.w.data, base_state.rho, terrain_metric.z_half_3d,
        height_coord.dz, mesh)
    state = state._replace(w=state.w.replace(data=state.w.data.at[:, -1].set(w_sfc)))

    return state, height_coord, terrain_metric, base_state
