"""Deterministic standalone columns; banks include the inputs to every case."""
import math

import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_graupel_constants
from legoesm.atmosphere.physics.microphysics.icon_switches import tetens_vapor_pressure

# ICON forcing IDs from mo_impl_constants.f90:383–384.
IAES, INWP = 2, 3
# Fortran ABI layouts (after dropping the single-column axis).
FULL = (
    "z_full", "geopotential", "mass", "pressure", "u", "v", "temperature",
    "virtual_temperature", "qv", "condensate", "cloud_fraction", "ql", "qi", "qvar", "tte", "thvar",
)
HALF = ("z_half", "pressure_half")
FC = ("coriolis", "ustar")
SURFACE = ("factor", "km", "kv", "kte", "kth", "tte", "thvar", "ri", "tte_fixed")
TILE = ("kh_tile", "km_tile", "fraction", "wstar_tile", "roughness_tile", "surface_u")
BOUNDARY = ("heat_flux", "qv_flux", "u_flux", "v_flux", "ocean_u", "ocean_v", "delz", "pcair", "pcsat")
PARAMS = ("dt", "ufric", "angular_velocity", "top_height", "fixed_shflx", "fixed_lhflx", "lmix_max")
OPTIONS = ("iforcing", "isrfc_type", "land", "water", "has_u_flux", "has_v_flux")

CASES = {
    "stable10": (10, INWP, "stable"),
    "stable47": (47, IAES, "stable"),
    "unstable10": (10, INWP, "unstable"),
    "unstable47": (47, IAES, "unstable"),
    "neutral10": (10, IAES, "neutral"),
    "neutral47": (47, INWP, "neutral"),
    "cloudy10": (10, IAES, "cloudy"),
    "cloudy47": (47, INWP, "cloudy"),
    "fixed10": (10, INWP, "fixed"),
    "fixed47": (47, IAES, "fixed"),
    "floor10": (10, INWP, "floor"),
    "floor_max10": (10, INWP, "floor_max"),
    "bands47": (47, IAES, "bands"),
    "bands10": (10, INWP, "bands"),
    "height47": (47, INWP, "height"),
    "extended10": (10, IAES, "extended"),
    "minimum3": (3, INWP, "stable"),
    "saturated10": (10, INWP, "saturated"),
}


def fixture(name):
    n, forcing, kind = CASES[name]
    z_half = 6200.0 * np.linspace(1.0, 0.0, n + 1)**1.7
    z = 0.5 * (z_half[:-1] + z_half[1:])
    za = z - z[-1]
    topo = 123.0
    p_half = constants.p0ref_icon * np.exp(-z_half / 8500.0)
    p = constants.p0ref_icon * np.exp(-z / 8500.0)
    mass = np.diff(p_half) / constants.g_icon
    geof = constants.g_icon * z
    cp = constants.c_pd
    srfc = 289.0 * cp + geof[-1]
    q = 0.011 * np.exp(-z / 2100.0)
    ql = np.zeros(n)
    qi = np.zeros(n)
    cloud = np.zeros(n)
    tte = 0.10 + 0.67 * np.exp(-z / 1700.0)
    thvar = 0.04 + 0.3 * np.exp(-z / 2300.0)
    u = 5.0 + 0.0032 * z + 0.8 * np.sin(z / 410.0)
    v = -2.0 + 0.0017 * z - 0.3 * np.sin(z / 430.0)
    if kind in {"unstable", "cloudy", "fixed", "bands"}:
        heat = srfc + 0.0021 * za * (za - 1250.0)
    else:
        heat = srfc + 2.8 * za
    if kind == "height":
        # Put the lower-half CBL boundary just below a full level so the upper
        # and lower branches both contribute in its default height band.
        k = np.argmin(np.abs(z - 600.0))
        cbl = 2.0 * (z[k] - 0.35)
        heat = srfc + 0.0021 * za * (z - cbl)
        crossing = np.flatnonzero(z > cbl)[-1]
        heat[crossing:crossing + 2] = srfc + 2.4 * (z[crossing:crossing + 2] - cbl)
    t = (heat - geof) / cp
    if kind == "extended":
        t[0] = 413.0
        t[1] = 399.98
    if kind == "neutral":
        p_exp = constants.R_d_icon / constants.c_pd
        exner_inv = np.array([math.pow(constants.p0ref_icon * (1.0 / pk), p_exp) for pk in p])
        t = np.full(n, 256.0) / exner_inv
        # Keep an unambiguous dry-static-energy crossing above the neutral region.
        t[:2] += 5.0
        q[:] = 0.0
        geof[:2] += 2000.0
    if kind in {"cloudy", "bands"}:
        ql = 0.001 * np.exp(-((z - 850.0) / 800.0)**2)
        qi = 0.0004 * np.exp(-((z - 2800.0) / 1300.0)**2)
        cloud = 0.83 * np.exp(-((z - 1600.0) / 1200.0)**2)
    if kind == "saturated":
        # Uniform warm cloud and liquid condensate. Saturation humidity
        # follows the local pressure at the uniform temperature.
        t[:] = 289.0
        ql[:] = 0.001
        cloud[:] = 1.0
        c = icon_aes_graupel_constants()
        es = tetens_vapor_pressure(np.exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], t)
        rd_rv = constants.R_d_icon / constants.R_v
        q = rd_rv * es / (p - (1.0 - rd_rv) * es)
    if kind == "bands":
        # Activate thermal phase, CBL dry-static-energy comparison, the
        # Richardson transition and the ocean presence band on banked inputs.
        k = np.argmin(np.abs(za - 1250.0))
        t[k] = constants.T_freeze + 0.012
        geof[k] = srfc + 0.3 - t[k] * cp
        geof[k - 1] = srfc + 350.0 - t[k - 1] * cp
        thvar[-2] = 1e-10
        tte[-2] = 0.996e-10 if n == 10 else 1.004e-10
        # At an upper interface prescribe a small positive Ri.
        if n == 47:
            upper, lower = 4, 5
            q[upper:lower + 1] = 0.0
            ql[upper:lower + 1] = 0.0
            qi[upper:lower + 1] = 0.0
            invpk = 1.0 / p[lower]
            theta_lower = t[lower] * math.pow(constants.p0ref_icon * invpk, constants.R_d_icon / cp)
            dz = z[upper] - z[lower]
            shear = ((u[upper] - u[lower])**2 + (v[upper] - v[lower])**2) / dz**2
            target_ri = 0.003
            theta_upper = theta_lower + target_ri * max(shear, 1e-5) * theta_lower * dz / constants.g_icon
            t[upper] = theta_upper / math.pow(constants.p0ref_icon * (1.0 / p[upper]), constants.R_d_icon / cp)
    condensate = ql + qi
    tv = t * (1.0 + (constants.R_v / constants.R_d_icon - 1.0) * q - condensate)
    qvar = 0.01 + q * 0.7
    ntr = 0 if name in {"stable10", "neutral47"} else 2
    tracers = np.stack((2.0e-6 + z * 1.0e-9, 5.0e-5 - z * 2.0e-9), axis=-1)[:, :ntr]
    emissions = np.array([2.2e-8, -3.7e-9])[:ntr]
    dt = {"floor": 1.0e-16, "floor_max": 1.0e-13}.get(kind, 90.0)
    coriolis = 5.01e-5 if kind == "bands" else 7.0e-5
    ustar = 0.37 if kind in {"stable", "fixed", "floor"} else 0.22
    if name == "stable10":
        coriolis, ustar = 0.0, 1.4
    if kind == "floor":
        thvar[-2] = 1e-10
    water = 4 if name == "stable10" else 1
    fraction = np.array([0.43, 0.17, 0.40])
    if water > 3 or name == "neutral47":
        fraction = np.array([0.0, 0.31, 0.69])
    if kind == "bands":
        fraction = np.array([4e-10, 0.25, 0.75 - 4e-10])
    ocean_u = 0.3 if kind != "bands" else 5.0
    return {
        "options": np.array([forcing, kind == "fixed", 3 if kind in {"cloudy", "fixed"} else 0,
                             water, name != "stable47", name != "neutral47"], dtype=np.int32),
        "params": np.array([dt, 0.45, constants.Omega_icon, 120e3 if kind == "extended" else z_half[0], 0.1, -3e-5,
                            150.0 if kind != "bands" else 60.0]),
        "full": np.stack((z + topo, geof, mass, p, u, v, t, tv, q, condensate, cloud, ql, qi, qvar,
                          tte, thvar), axis=-1),
        "half": np.stack((z_half + topo, p_half), axis=-1),
        "fc": np.array([coriolis, ustar]),
        "tracers": tracers,
        "emissions": emissions,
        "sfc": np.array([1.19, 0.022, 0.008, 0.017, 0.013, 0.72,
                         1e-10 if kind == "floor" else 0.012, -0.035, 0.51]),
        "tile": np.stack(([0.018, 0.011, 0.027], [1e-7 if kind == "extended" else 0.02, 0.016, 0.03], fraction,
                          [0.45, 0.25, 0.55], [1e-3, 1e-3, 0.08], [0.3, -0.15, 0.0]), axis=-1),
        "boundary": np.array([-33.0, -4.5e-5, 0.11, -0.041, ocean_u, -1.8, z_half[-2], 0.65, 0.49]),
    }


def output_shapes(n, ntr, nt):
    return {
        "interior": (n - 1, 10), "scalar": (7,), "heat": (n,), "down": (n, 4),
        "a": (n, 3, 7), "a_bottom": (3, nt, 2), "b_setup": (n, 9 + ntr), "b_bottom": (nt, 2),
        "b": (n, 9 + ntr), "ab_richt": (3, nt, 2), "bb_richt": (nt, 2), "richt": (nt, 4),
        "momentum": (nt, 3), "flux": (nt,), "b_boundary": (n, 9 + ntr), "solution": (n, 9 + ntr),
        "tendency": (n, 9), "tr_tendency": (n, ntr), "diagnostics": (2,), "z0tile": (nt,),
        "tke": (n + 1,), "times": (n, 3),
    }
