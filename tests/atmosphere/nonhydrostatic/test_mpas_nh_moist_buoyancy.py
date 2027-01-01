"""Moisture enters the MPAS nonhydrostatic core's EOS, PGF and buoyancy.

User rule: moisture always enters buoyancy.  MPAS (Skamarock et al. 2012,
MWR 140, eqs. 2-5): ``p = p_0 (R_d rho_d theta_m / p_0)^(c_p/c_v)`` with
``theta_m = theta (1 + (R_v/R_d) q_v)`` and the pressure gradient
``-(rho_d/rho_m) grad p = -c_p theta_m/(1 + q_t) grad pi``.

1. Water all zero is BITWISE the dry (no-tracer) path, one full step.
2. A moist column at EQUAL p and T (dry density lowered so the EOS gives
   the same p) accelerates upward at the density-temperature buoyancy
   ``g (T_rho - T)/T``, ``T_rho/T = (1 + q_v R_v/R_d)/(1 + q_t)``: vapour
   lightens, condensate loads.  The dry core (water passive) instead feels
   only the lowered dry density (a pressure deficit), so this fails if the
   moist terms are reverted.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.operators_voronoi import mpas_advection_coefficients
from legoesm.core.field import Field
from legoesm.core.state import MPASNonHydrostaticState

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="needs JAX_ENABLE_X64=1")

NLEV = 12


def _setup():
    from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    hc = create_height_coordinate(NLEV, 12000.0)
    tm = compute_terrain_metric(jnp.zeros(mesh.nCells), hc)
    return mesh, hc, tm


def _state(mesh, tracers, *, seed=1, rho_p=None):
    r = np.random.RandomState(seed)
    nC, nE = mesh.nCells, mesh.nEdges
    f = lambda a, n, d: Field(data=jnp.asarray(a), name=n, dims=d, units="")
    return MPASNonHydrostaticState(
        u=f(2.0 * r.randn(nE, NLEV), "u", ("nEdges", "nlev")),
        w=f(np.pad(0.1 * r.randn(nC, NLEV - 1), ((0, 0), (1, 1))), "w",
            ("nCells", "nlev_half")),
        theta_prime=f(0.5 * r.randn(nC, NLEV), "theta_prime", ("nCells", "nlev")),
        rho_prime=f(1e-3 * r.randn(nC, NLEV) if rho_p is None else rho_p,
                    "rho_prime", ("nCells", "nlev")),
        phis=f(np.zeros(nC), "phis", ("nCells",)),
        tracers=f(tracers, "tracers", ("nCells", "nlev", "tracer")))


def test_zero_water_is_dry():
    """To round-off: the closures sum the energy of six more (empty) fields."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig, MPASCompressibleEulerModel)
    mesh, hc, tm = _setup()
    m = MPASCompressibleEulerModel(mesh, hc, tm, MPASCompressibleEulerConfig(
        n_acoustic_substeps=6, nu_del2=1.0e4))
    a = m.step(_state(mesh, np.zeros((mesh.nCells, NLEV, 0))), 5.0)
    b = m.step(_state(mesh, np.zeros((mesh.nCells, NLEV, 6))), 5.0)
    for x, y in ((a.u, b.u), (a.w, b.w), (a.theta_prime, b.theta_prime),
                 (a.rho_prime, b.rho_prime)):
        x, y = np.asarray(x.data), np.asarray(y.data)
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-14 * np.abs(y).max())


@pytest.mark.parametrize("q_c", [0.0, 0.004])
def test_moist_column_equal_p_T_density_buoyancy(q_c):
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig, mpas_acoustic_substeps)
    from legoesm.timestepping.split_explicit import SplitExplicitConfig
    mesh, hc, tm = _setup()
    nC = mesh.nCells
    q_v = 0.015 * np.exp(-np.asarray(hc.z_full) / 2000.0)        # (nlev,)
    tr = np.zeros((nC, NLEV, 3))
    tr[..., 0] = q_v
    tr[..., 1] = q_c
    eps_inv = constants.R_v / constants.R_d
    # equal p and T as the dry reference: rho_d theta_m = rho_0 theta_0
    rho0 = np.asarray(hc.rho_ref)
    rho_d = rho0 / (1.0 + eps_inv * q_v)
    s = _state(mesh, tr, rho_p=np.broadcast_to(rho_d - rho0, (nC, NLEV)))
    s = s._replace(u=s.u.replace(data=0.0 * s.u.data),
                   w=s.w.replace(data=0.0 * s.w.data),
                   theta_prime=s.theta_prime.replace(data=0.0 * s.theta_prime.data))
    dt = 1.0e-3
    out = mpas_acoustic_substeps(s, None, dt, 1, SplitExplicitConfig(), hc, tm,
                                 MPASCompressibleEulerConfig(sound_damping=0.0), mesh,
                                 mpas_advection_coefficients(mesh))
    dwdt = np.asarray(out.w.data[:, 1:-1]) / dt
    ratio = (1.0 + eps_inv * q_v) / (1.0 + q_v + q_c) - 1.0      # T_rho/T - 1
    expect = constants.g * 0.5 * (ratio[:-1] + ratio[1:])
    print(f"\nq_c={q_c}: dw/dt bottom {dwdt[0, -1]:.5f}, expect {expect[-1]:.5f}")
    np.testing.assert_allclose(dwdt, np.broadcast_to(expect, dwdt.shape),
                               rtol=1e-9, atol=1e-12)
