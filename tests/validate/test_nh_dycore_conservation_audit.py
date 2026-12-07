"""Instrument checks for scripts/validate/nh_dycore_conservation_audit.py.

Each check has a known answer; each fails if the piece it guards is broken
(EOS exponent, mass weighting, interface-geopotential sign/order).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm import constants as c  # noqa: E402
from legoesm.grids.vertical import create_height_coordinate  # noqa: E402

_P = Path(__file__).resolve().parents[2] / "scripts/validate/nh_dycore_conservation_audit.py"
_spec = importlib.util.spec_from_file_location("nh_audit", _P)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

K = dict(c_v=c.c_vd, g=c.g, R_d=c.R_d, p_ref=c.p_ref)


def test_eos_reproduces_reference_exner():
    hc = create_height_coordinate(30, 40000.0)
    pi = audit.exner_from_rho_theta(hc.rho_ref, hc.theta_ref, R_d=c.R_d,
                                    c_v=c.c_vd, p_ref=c.p_ref)
    np.testing.assert_allclose(np.asarray(pi), np.asarray(hc.exner_ref),
                               rtol=1e-12)


def test_isothermal_column_ie_pe_matches_analytic():
    # analytic isothermal column (no reference-state builder in the loop)
    T0, H, nlev, rho0 = 250.0, 40000.0, 400, 1.2
    dz = H / nlev
    z = (jnp.arange(nlev) + 0.5) * dz
    Hs = c.R_d * T0 / c.g
    rho = rho0 * jnp.exp(-z / Hs)
    p = rho * c.R_d * T0
    theta = T0 * (c.p_ref / p) ** (c.R_d / c.c_pd)
    b = audit.zstar_budgets(mass=dz * rho, theta=theta, rho=rho,
                            ke=jnp.zeros_like(rho), z=z, cos_lat=None,
                            u_east=None, radius=None, omega=None, **K)
    e = np.exp(-H / Hs)
    ie = c.c_vd * T0 * rho0 * Hs * (1.0 - e)
    pe = c.g * rho0 * Hs ** 2 * (1.0 - e * (1.0 + H / Hs))
    # midpoint quadrature error ~ (dz/Hs)^2/24 ~ 5e-6
    np.testing.assert_allclose(float(b["IE"]), ie, rtol=2e-5)
    np.testing.assert_allclose(float(b["PE"]), pe, rtol=2e-5)


def test_aam_and_ke_weighting():
    m = jnp.array([1.0, 2.0, 3.0])
    lat = jnp.array([0.0, 0.5, 1.0])
    u = 10.0 * jnp.cos(lat)
    a, om = 6.4e6, 7.3e-5
    b = audit.zstar_budgets(
        mass=m, theta=jnp.full(3, 300.0), rho=jnp.ones(3),
        ke=0.5 * u * u, z=jnp.zeros(3), cos_lat=jnp.cos(lat), u_east=u,
        radius=a, omega=om, **K)
    want = float(jnp.sum(m * a * jnp.cos(lat) * (u + om * a * jnp.cos(lat))))
    np.testing.assert_allclose(float(b["AAM"]), want, rtol=1e-14)
    np.testing.assert_allclose(float(b["KE"]),
                               float(jnp.sum(m * 0.5 * u * u)), rtol=1e-14)


def test_fv3_nh_interface_geopotential():
    # one column, 3 layers, delz < 0 (FV3 convention), hs = 100 m2/s2
    delz = jnp.array([-3000.0, -2000.0, -1000.0]).reshape(1, 1, 1, 3)
    delp = jnp.array([10.0, 20.0, 30.0]).reshape(1, 1, 1, 3)
    hs = jnp.full((1, 1, 1), 100.0)
    pt = jnp.full_like(delp, 250.0)
    w = jnp.array([1.0, -2.0, 0.5]).reshape(1, 1, 1, 3)
    g, cv = 9.8, 700.0
    te = audit.fv3_nh_column_energy(
        pt, delp, delz, w, hs,
        lambda cpt: jnp.sum(delp * cpt, axis=-1), cv=cv, grav=g)
    # interface geopotentials top->bottom (k=0 top), surface hs = 100
    ifc = 100.0 + g * np.array([6000.0, 3000.0, 1000.0, 0.0])
    mid = 0.5 * (ifc[:-1] + ifc[1:])
    dp = np.array([10.0, 20.0, 30.0])
    want = np.sum(dp * (cv * 250.0 + mid + 0.5 * np.array([1.0, 4.0, 0.25])))
    np.testing.assert_allclose(float(te[0, 0, 0]), want, rtol=1e-14)


def test_plot_rel_series_scales():
    _pp = Path(__file__).resolve().parents[2] / "scripts/plot/plot_nh_conservation_audit.py"
    sp = importlib.util.spec_from_file_location("nh_audit_plot", _pp)
    plot = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(plot)
    d = {"t": np.array([0.0, 1.0]), "M": np.array([2.0, 2.0 + 2.0 ** -39]),
         "E": np.array([4.0, 4.0 - 2.0 ** -28]),
         "AAM": np.array([10.0, 10.5]), "aam_scale": 5.0,
         "Q": np.array([[1.0, 3.0], [1.0, 3.3]])}
    r = plot.rel_series(d)
    np.testing.assert_allclose(r["dry mass"][1], 2.0 ** -40, rtol=1e-12)
    np.testing.assert_allclose(r["total energy"][1], 2.0 ** -30, rtol=1e-12)
    np.testing.assert_allclose(r["AAM / (Omega a^2 M)"][1], 0.1, rtol=1e-12)
    np.testing.assert_allclose(r["tracer 2 mass"][1], 0.1, rtol=1e-12)
