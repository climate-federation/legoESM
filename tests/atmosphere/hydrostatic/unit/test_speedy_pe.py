"""Unit tests of the SPEEDY dynamical core (speedy_pe.py), fp64.

Independent references: SPEEDY's own matrix construction (implicit.f90
xa/xb/xc/xd, re-derived here from Molteni 2003 / the speedy.f90 recipe), the
analytic trapezoid amplification of the semi-implicit scheme, closed-form
diffusion response, isothermal hydrostatics.
"""
from __future__ import annotations

import math
import os
from typing import NamedTuple

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.grids.gaussian import sh_analysis, sh_analysis_3d, sh_synthesis  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    return grid, sigma, cfg, sp.speedy_operators(grid, sigma, cfg)


def test_speedy_grid_is_96x48(setup):
    grid = setup[0]
    assert (grid.n_lon, grid.n_lat, grid.n_max) == (96, 48, 30)
    assert grid.radius == sp.SPEEDY_REARTH


def test_sigma_levels_are_speedy(setup):
    sigma = setup[1]
    # speedy.f90 geometry.f90 / v41 ini_indyns.f90 tables, typed independently
    fortran = {5: [0.0, 0.15, 0.35, 0.65, 0.9, 1.0],
               7: [0.02, 0.14, 0.26, 0.42, 0.6, 0.77, 0.9, 1.0],
               8: [0.0, 0.05, 0.14, 0.26, 0.42, 0.6, 0.77, 0.9, 1.0]}
    for kx, h in fortran.items():
        np.testing.assert_array_equal(np.asarray(sp.speedy_sigma_coordinate(kx).sigma_half), h)
    hsg = np.array(fortran[8])
    np.testing.assert_allclose(sigma.sigma_half, hsg, atol=0)
    np.testing.assert_allclose(sigma.sigma_full, 0.5 * (hsg[1:] + hsg[:-1]))
    assert np.all(np.isfinite(np.asarray(sigma.ln_ratio)))


def _speedy_xc(ops, cfg):
    """SPEEDY implicit.f90 construction of the linear T(D) matrix (xc / xi)."""
    tref, fsg, dhs = (np.asarray(x) for x in (ops.tref, ops.fsg, ops.dhs))
    kx = tref.size
    ak = cfg.akap
    ya = -ak * tref[:, None] * dhs[None, :]
    xa = np.zeros((kx, kx - 1))
    for k in range(1, kx):
        xa[k, k - 1] = 0.5 * (ak * tref[k] / fsg[k] - (tref[k] - tref[k - 1]) / dhs[k])
    for k in range(kx - 1):
        xa[k, k] = 0.5 * (ak * tref[k] / fsg[k] - (tref[k + 1] - tref[k]) / dhs[k])
    dsum = np.cumsum(dhs)
    xb = np.zeros((kx - 1, kx))
    for k in range(kx - 1):
        for k1 in range(kx):
            xb[k, k1] = dhs[k1] * dsum[k] - (dhs[k1] if k1 <= k else 0.0)
    return ya + xa @ xb


def test_linear_T_matrix_matches_speedy_construction(setup):
    _, _, cfg, ops = setup
    np.testing.assert_allclose(np.asarray(ops.C), _speedy_xc(ops, cfg),
                               rtol=1e-13, atol=1e-11)


def test_hydrostatic_matrix_matches_speedy_xd(setup):
    _, _, cfg, ops = setup
    hsg, fsg = np.asarray(ops.hsg), np.asarray(ops.fsg)
    kx = fsg.size
    xd = np.zeros((kx, kx))
    for k in range(kx):
        xd[k, k] = cfg.rgas * np.log(hsg[k + 1] / fsg[k])
        for k1 in range(k + 1, kx):
            xd[k, k1] = cfg.rgas * np.log(hsg[k1 + 1] / hsg[k1])
    np.testing.assert_allclose(np.asarray(ops.XD), xd, rtol=1e-13)


def test_geopotential_isothermal_exact_and_zonal_correction(setup):
    grid, sigma, cfg, ops = setup
    T0 = 250.0
    T = sh_analysis(grid, jnp.full((grid.n_lat, grid.n_lon), T0))
    T3 = jnp.stack([T] * 8, -1)
    phi = sp.speedy_geopotential(T3, jnp.zeros_like(T), ops, cfg, zonal=ops.zonal)
    phi_g = np.stack([np.asarray(sh_synthesis(grid, phi[:, k])) for k in range(8)], -1)
    expect = cfg.rgas * T0 * np.log(1.0 / np.asarray(ops.fsg))
    np.testing.assert_allclose(phi_g, np.broadcast_to(expect, phi_g.shape), rtol=1e-11)
    # the lapse-rate correction acts on m = 0 modes only, levels 2..kx-1
    rng = np.random.default_rng(0)
    Tr = jnp.asarray(rng.standard_normal((grid.n_sh, 8)) + 1j * rng.standard_normal((grid.n_sh, 8)))
    d = (sp.speedy_geopotential(Tr, jnp.zeros(grid.n_sh, complex), ops, cfg, zonal=ops.zonal)
         - sp.speedy_geopotential(Tr, jnp.zeros(grid.n_sh, complex), ops, cfg))
    d = np.asarray(d)
    zonal = np.asarray(grid.ms) == 0
    assert np.all(d[~zonal] == 0) and np.all(d[:, [0, 7]] == 0)
    k = 3
    np.testing.assert_allclose(d[zonal, k], np.asarray(ops.corf)[k] * (
        np.asarray(Tr)[zonal, k + 1] - np.asarray(Tr)[zonal, k - 1]), rtol=1e-13)


def _linear_operator(ops, cfg, l, a):
    """Continuous-time linear (gravity-wave) operator of one total wavenumber l
    on x = (D[kx], T[kx], lnps): dD = lam (XD T + R tref lnps), dT = C D,
    dlnps = -dhs.D."""
    kx = ops.fsg.shape[0]
    lam = l * (l + 1) / a ** 2
    L = np.zeros((2 * kx + 1, 2 * kx + 1))
    L[:kx, kx:2 * kx] = lam * np.asarray(ops.XD)
    L[:kx, -1] = lam * cfg.rgas * np.asarray(ops.tref)
    L[kx:2 * kx, :kx] = np.asarray(ops.C)
    L[-1, :kx] = -np.asarray(ops.dhs)
    return L


@pytest.mark.parametrize("l", [1, 5, 30])
def test_implicit_terms_solve_the_trapezoid(setup, l):
    grid, _, cfg, ops = setup
    dt = 2.0 * sp.SPEEDY_T30_DT
    kx = 8
    idx = int(np.flatnonzero((np.asarray(grid.ls) == l))[0])
    rng = np.random.default_rng(l)
    E = rng.standard_normal(2 * kx + 1)
    n_sh = grid.n_sh
    divdt = jnp.zeros((n_sh, kx), complex).at[idx].set(E[:kx])
    tdt = jnp.zeros((n_sh, kx), complex).at[idx].set(E[kx:2 * kx])
    psdt = jnp.zeros(n_sh, complex).at[idx].set(E[-1])
    d, t, p = sp.speedy_implicit_terms(divdt, tdt, psdt, ops, cfg, dt)
    delta = np.concatenate([np.asarray(d[idx]).real, np.asarray(t[idx]).real,
                            [np.asarray(p[idx]).real]])
    L = _linear_operator(ops, cfg, l, grid.radius)
    # delta = E + alph*dt*L delta  (trapezoid between n-1 and n+1)
    np.testing.assert_allclose(delta, E + cfg.alph * dt * L @ delta, rtol=1e-10,
                               atol=1e-12 * np.abs(E).max())


@pytest.mark.parametrize("l", [1, 10, 30])
def test_semi_implicit_amplification_is_analytic(setup, l):
    """Pure linear dynamics: X+ = X- + dt (L X- + alph dt L delta) has
    eigenvalues (1 + i w dt/2)/(1 - i w dt/2) per gravity mode w (alph=0.5):
    modulus 1, phase 2 atan(w dt/2), w^2 = eigenvalues of -L restricted."""
    grid, _, cfg, ops = setup
    dt = 2.0 * sp.SPEEDY_T30_DT
    L = _linear_operator(ops, cfg, l, grid.radius)
    n = L.shape[0]
    I = np.eye(n)
    amp = np.linalg.solve(I - 0.5 * dt * L, I + 0.5 * dt * L)
    ev = np.linalg.eigvals(amp)
    w = np.sqrt(np.clip(-np.linalg.eigvals(L @ L).real, 0, None))
    np.testing.assert_allclose(np.abs(ev), 1.0, atol=1e-10)
    np.testing.assert_allclose(np.sort(np.abs(np.angle(ev))),
                               np.sort(2 * np.arctan(0.5 * w * dt)), atol=1e-7)
    # (the one zero mode: w = sqrt(round-off eigenvalue of L^2) ~ 1e-8)
    # and our operator realises exactly that map
    idx = int(np.flatnonzero(np.asarray(grid.ls) == l)[0])
    kx = 8
    cols = []
    for j in range(n):
        x = I[j]
        E = L @ x
        z = lambda v, s: jnp.zeros((grid.n_sh, kx), complex).at[idx].set(v) if s else \
            jnp.zeros(grid.n_sh, complex).at[idx].set(v)
        d, t, p = sp.speedy_implicit_terms(z(E[:kx], 1), z(E[kx:2 * kx], 1),
                                           z(E[-1], 0), ops, cfg, dt)
        cols.append(x + dt * np.concatenate([np.asarray(d[idx]).real,
                                             np.asarray(t[idx]).real,
                                             [np.asarray(p[idx]).real]]))
    np.testing.assert_allclose(np.stack(cols, 1), amp, atol=1e-10)


def test_raw_filter_is_speedy_sequential_form():
    rob, wil = 0.05, 0.53
    fm, fn, fp = (np.array([1.0, 2.0]), np.array([1.5, -1.0]), np.array([0.7, 3.0]))
    from legoesm.timestepping.time_filters import raw_filter_sequential
    assert sp.raw_filter_sequential is raw_filter_sequential   # speedy uses the shared form
    fn_f, fp_f = raw_filter_sequential((fm,), (fn,), (fp,), rob, wil)
    # speedy.f90 step_field_2d, line by line on arrays
    out1 = fn + wil * rob * (fm - 2 * fn + fp)
    out2 = fp - (1 - wil) * rob * (out1 - 2 * fn + fp)
    np.testing.assert_allclose(fn_f[0], out1, rtol=0)
    np.testing.assert_allclose(fp_f[0], out2, rtol=0)
    # it is NOT the textbook RAW (Williams 2009) n+1 update
    textbook = fp - (1 - wil) * rob * (fm - 2 * fn + fp)
    assert np.max(np.abs(fp_f[0] - textbook)) > 1e-3


def test_diffusion_response_closed_form(setup):
    grid, sigma, cfg, ops = setup
    dt = 2.0 * sp.SPEEDY_T30_DT
    kx = 8
    rng = np.random.default_rng(3)
    F = jnp.asarray(rng.standard_normal((grid.n_sh, kx)) + 0j)
    st = sp.speedy_rest_state(grid, sigma)
    st = st._replace(vor_hat=st.vor_hat.replace(data=F))
    z = jnp.zeros_like(F)
    out = sp.speedy_diffuse(sp._Tend(z, z, z, jnp.zeros(grid.n_sh, complex)), st,
                            ops, cfg, dt)
    new = np.asarray(F + dt * out.vor)
    dmp, dmps = np.asarray(ops.dmp)[:, None], np.asarray(ops.dmps)[:, None]
    zon = (np.asarray(grid.ms) == 0)[:, None] * ops.sdrag
    # del^8 on all levels, then on the top level (SPEEDY v41) drag and del^2
    t1 = -dmp * np.asarray(F) / (1 + dmp * dt)
    t1[:, :1] = t1[:, :1] - zon * np.asarray(F)[:, :1]
    t2 = t1.copy()
    t2[:, :1] = (t1[:, :1] - dmps * np.asarray(F)[:, :1]) / (1 + dmps * dt)
    np.testing.assert_allclose(new, np.asarray(F) + dt * t2, rtol=1e-13, atol=1e-15)
    # speedy.f90 variant: del^2 on every level
    out_all = sp.speedy_diffuse(sp._Tend(z, z, z, jnp.zeros(grid.n_sh, complex)), st,
                                ops, cfg._replace(strat_diffusion_levels=None), dt)
    t3 = (t1 - dmps * np.asarray(F)) / (1 + dmps * dt)
    np.testing.assert_allclose(np.asarray(F + dt * out_all.vor), np.asarray(F) + dt * t3,
                               rtol=1e-13, atol=1e-15)
    # e-folding rate of del^8 at n = N is 1 / 2.4 h
    nmax = np.asarray(grid.ls) == 30
    np.testing.assert_allclose(np.asarray(ops.dmp)[nmax], 1 / (2.4 * 3600), rtol=1e-14)


def test_rest_state_stays_at_rest(setup):
    grid, sigma, cfg, _ = setup
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s0 = sp.speedy_rest_state(grid, sigma)
    s = s0
    for _ in range(6):
        s = m.step(s, sp.SPEEDY_T30_DT)
    assert float(jnp.abs(s.vor_hat.data).max()) < 1e-14
    assert float(jnp.abs(s.div_hat.data).max()) < 1e-14
    assert float(jnp.abs(s.T_hat.data - s0.T_hat.data).max()) < 1e-8
    assert float(jnp.abs(s.lnps_hat.data - s0.lnps_hat.data).max()) < 1e-12


def test_global_mean_lnps_tendency(setup):
    """n = 0 ln p_s tendency: legoESM default keeps it (= the n = 0 coefficient
    of -vbar.grad(ln p_s) - Dbar, nonzero here); ``speedy_mean_lnps_invariant``
    zeroes it exactly as SPEEDY."""
    grid, sigma, cfg, ops = setup
    s = sp.speedy_rest_state(grid, sigma)
    rng = np.random.default_rng(1)
    lowl = (np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 6)
    pert = jnp.asarray(1e-5 * rng.standard_normal((grid.n_sh, 8)) * lowl[:, None]) + 0j
    s = s._replace(div_hat=s.div_hat.replace(data=pert),
                   vor_hat=s.vor_hat.replace(data=2 * pert),
                   lnps_hat=s.lnps_hat.replace(
                       data=s.lnps_hat.data + 1e-2 * jnp.asarray(lowl, float)))
    from legoesm.grids.gaussian import uv_from_vordiv_3d, spectral_gradient_3d
    uc, vc = uv_from_vordiv_3d(grid, s.vor_hat.data, s.div_hat.data)
    c = grid.cos_lat[:, None, None]
    px, py = spectral_gradient_3d(grid, s.lnps_hat.data[:, None])
    dhs = ops.dhs
    adv = -(jnp.sum(uc / c * dhs, -1) * px[..., 0] + jnp.sum(vc / c * dhs, -1) * py[..., 0])
    adv0 = complex(sh_analysis(grid, adv)[0])
    assert abs(adv0) > 1e-9
    dt = 2 * sp.SPEEDY_T30_DT
    t0 = sp.speedy_step_tendency(s, s, grid, ops, cfg, dt)
    dbar0 = complex((s.div_hat.data @ ops.dhs)[0])
    np.testing.assert_allclose(complex(t0.lnps[0]), adv0 - dbar0, rtol=1e-12)
    cf = cfg._replace(speedy_mean_lnps_invariant=True)
    tf = sp.speedy_step_tendency(s, s, grid, ops, cf, dt)
    assert abs(complex(tf.lnps[0])) == 0.0
    np.testing.assert_array_equal(np.asarray(tf.lnps[1:]), np.asarray(t0.lnps[1:]))


def _hs_mass_series(grid, sigma, cfg, n):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    s = sp.speedy_rest_state(grid, sigma)
    nz = isothermal_rest_state_spectral(grid, sigma, T_init=0.0)
    s = s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + nz.T_hat.data))
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    M0 = float(sp.speedy_global_mass(s, grid))
    out = []
    for _ in range(n):
        s = m.step(s, sp.SPEEDY_T30_DT, physics_fn=held_suarez_forcing_spectral)
        out.append(float(sp.speedy_global_mass(s, grid)) / M0 - 1)
    return np.abs(np.asarray(out))


def test_held_suarez_mass_conserved_to_round_off(setup):
    """Regression (matrix HS row, 6.8e-8 after 2 days): Held-Suarez T30L8
    from SPEEDY's rest state, 1 day.  The default (n = 0 ln p_s from the
    conserved mass) keeps the global mass to round-off at EVERY step; the
    integrated n = 0 tendency drifts O(dt^2) (convex exp map of the linear
    leapfrog / semi-implicit / RAW updates of ln p_s)."""
    grid, sigma, cfg, _ = setup
    assert cfg.mass_diagnostic_n0
    d = _hs_mass_series(grid, sigma, cfg, 36)
    assert d.max() < 1e-13, d.max()
    old = _hs_mass_series(grid, sigma, cfg._replace(mass_diagnostic_lnps_mean=False), 36)
    assert old.max() > 1e-8


def test_mass_diagnostic_n0_changes_only_the_mean_lnps(setup):
    """The n = 0 mode has no gradient: from the same carry, one step with and
    without the mass-diagnosed n = 0 differs ONLY in lnps_hat[0] (vor, div,
    T and every n > 0 ln p_s mode bit-identical), on both stored levels; and
    each stored level then carries level n's mass.  The energy and momentum
    closure is off: it reads the mass."""
    grid, sigma, cfg, ops = setup
    cfg = cfg._replace(conserve_energy_and_momentum=False)
    rng = np.random.default_rng(3)
    lowl = ((np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 8))
    s0 = sp.speedy_rest_state(grid, sigma)
    s0 = s0._replace(
        T_hat=s0.T_hat.replace(data=s0.T_hat.data + jnp.asarray(
            rng.standard_normal((grid.n_sh, 8)) * lowl[:, None])),
        lnps_hat=s0.lnps_hat.replace(data=s0.lnps_hat.data + 1e-2 * jnp.asarray(
            rng.standard_normal(grid.n_sh) * lowl)))
    off = cfg._replace(mass_diagnostic_lnps_mean=False)
    c = sp.speedy_startup(s0, grid, sigma, ops, off, sp.SPEEDY_T30_DT)
    a = sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, sp.SPEEDY_T30_DT)
    b = sp.speedy_leapfrog_step(c, grid, sigma, ops, off, sp.SPEEDY_T30_DT)
    m_n = float(jnp.sum(grid.grid_area * jnp.exp(sh_synthesis(grid, c.curr.lnps_hat.data))))
    for xa, xb in ((a.prev, b.prev), (a.curr, b.curr)):
        for f in ("vor_hat", "div_hat", "T_hat"):
            np.testing.assert_array_equal(np.asarray(getattr(xa, f).data),
                                          np.asarray(getattr(xb, f).data))
        np.testing.assert_array_equal(np.asarray(xa.lnps_hat.data[1:]),
                                      np.asarray(xb.lnps_hat.data[1:]))
        assert xa.lnps_hat.data[0] != xb.lnps_hat.data[0]
        m = float(jnp.sum(grid.grid_area * jnp.exp(sh_synthesis(grid, xa.lnps_hat.data))))
        assert abs(m / m_n - 1) < 4e-15
    # the startup's x1 carries level 0's mass too
    c1 = sp.speedy_startup(s0, grid, sigma, ops, cfg, sp.SPEEDY_T30_DT)
    m0 = float(jnp.sum(grid.grid_area * jnp.exp(sh_synthesis(grid, s0.lnps_hat.data))))
    m1 = float(jnp.sum(grid.grid_area * jnp.exp(sh_synthesis(grid, c1.curr.lnps_hat.data))))
    assert abs(m1 / m0 - 1) < 4e-15


def _qmass(grid, st):
    return float(jnp.sum(grid.grid_area * jnp.exp(sh_synthesis(grid, st.lnps_hat.data))))


@pytest.mark.parametrize("kx", [7, 8])
def test_mass_diagnostic_n0_spatially_varying_air_source(setup, kx):
    """A spatially varying physics ln p_s source on a moving state: BOTH
    stored levels of the startup and of every leapfrog step carry exactly
    the previous level-n mass plus the source's quadrature-mass gain
    ``dt int S_col dA / sum(dsigma)`` (at L7, sum(dsigma) = 0.98)."""
    grid, sigma, cfg, ops = setup
    if kx != 8:
        sigma = sp.speedy_sigma_coordinate(kx)
        ops = sp.speedy_operators(grid, sigma, cfg)
    sumds = float(np.sum(np.asarray(sigma.dsigma)))
    rng = np.random.default_rng(11)
    lowl = ((np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 8))
    s = sp.speedy_rest_state(grid, sigma)
    s = s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + jnp.asarray(
        0.5 * rng.standard_normal((grid.n_sh, kx)) * lowl[:, None])))
    lat = np.asarray(grid.lat2d)
    lon = np.asarray(grid.lon2d)
    rate = 1e-6 * (1.0 + np.cos(lat) ** 2 * np.cos(2 * lon)) - 0.4e-6 * np.sin(lat)
    z = jnp.zeros_like(s.vor_hat.data)
    ph = s._replace(vor_hat=s.vor_hat.replace(data=z), div_hat=s.div_hat.replace(data=z),
                    T_hat=s.T_hat.replace(data=z),
                    lnps_hat=s.lnps_hat.replace(data=sh_analysis(grid, jnp.asarray(rate))),
                    tracers={})
    dt = 2400.0

    def gain(lag):
        _, S, _ = sp.speedy_physics_air_sources(ph, lag, grid, ops)
        return dt * float(jnp.sum(grid.grid_area * jnp.sum(S, -1))) / sumds

    c = sp.speedy_startup(s, grid, sigma, ops, cfg, dt, physics_tend=ph)
    want = _qmass(grid, s) + gain(s)
    assert abs(gain(s)) > 1e-6 * want
    for lev in (c.prev, c.curr):
        assert abs(_qmass(grid, lev) / want - 1) < 5e-15
    for _ in range(4):
        want = _qmass(grid, c.curr) + gain(c.curr)
        c = sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, dt, physics_tend=ph)
        for lev in (c.prev, c.curr):
            assert abs(_qmass(grid, lev) / want - 1) < 5e-15


def test_mass_diagnostic_n0_driver_path_restart(setup):
    """The driver's precomputed-physics path (forcing_data given): mass to
    round-off every step, and a restart from the saved carry continues bit
    for bit."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid, sigma, cfg, _ = setup

    def phys(st, g, sg, forcing):
        return held_suarez_forcing_spectral(st, g, sg)
    s0 = _wet_state(grid, sigma)
    f = jnp.zeros(())
    M0 = _qmass(grid, s0)
    a = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    sa = s0
    for i in range(10):
        sa = a.step(sa, 2400.0, physics_fn=phys, forcing_data=f)
        assert abs(_qmass(grid, sa) / M0 - 1) < 1e-13
        if i == 4:
            saved, mid = a.carry, sa
    b = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    b.set_carry(saved, 2400.0)
    sb = mid
    for _ in range(5):
        sb = b.step(sb, 2400.0, physics_fn=phys, forcing_data=f)
    for x, y in zip(jax.tree.leaves(a.carry), jax.tree.leaves(b.carry)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_mass_diagnostic_n0_jvp(setup):
    """Forward-mode AD through a jitted leapfrog step: a perturbation of an
    n > 0 ln p_s mode of level n moves the new level's mass exactly as it
    moves level n's (the conserved mass), and the tangent is finite."""
    grid, sigma, cfg, ops = setup
    rng = np.random.default_rng(5)
    lowl = ((np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 8))
    s0 = sp.speedy_rest_state(grid, sigma)
    s0 = s0._replace(T_hat=s0.T_hat.replace(data=s0.T_hat.data + jnp.asarray(
        rng.standard_normal((grid.n_sh, 8)) * lowl[:, None])))
    c = sp.speedy_startup(s0, grid, sigma, ops, cfg, sp.SPEEDY_T30_DT)
    mode = jnp.zeros(grid.n_sh, complex).at[3].set(1.0)

    def f(eps):
        cur = c.curr._replace(lnps_hat=c.curr.lnps_hat.replace(
            data=c.curr.lnps_hat.data + eps * mode))
        new = sp.speedy_leapfrog_step(c._replace(curr=cur), grid, sigma, ops,
                                      cfg, sp.SPEEDY_T30_DT).curr
        q = lambda st: jnp.sum(grid.grid_area * jnp.exp(  # noqa: E731
            sh_synthesis(grid, st.lnps_hat.data)))
        return q(new), q(cur)
    (mn, mc), (tn, tc) = jax.jit(lambda e: jax.jvp(f, (e,), (1.0,)))(0.0)
    assert np.isfinite(float(tn)) and abs(float(tc)) > 0
    np.testing.assert_allclose(float(tn), float(tc), rtol=1e-9)
    assert abs(float(mn) / float(mc) - 1) < 5e-15


def test_mass_diagnostic_n0_resolution(setup):
    """None (default) = on unless SPEEDY's faithful ln p_s invariant; an
    explicit True together with it is refused (two n = 0 invariants)."""
    _, _, cfg, _ = setup
    assert cfg.mass_diagnostic_lnps_mean is None and cfg.mass_diagnostic_n0
    assert not cfg._replace(speedy_mean_lnps_invariant=True).mass_diagnostic_n0
    assert not cfg._replace(mass_diagnostic_lnps_mean=False).mass_diagnostic_n0
    bad = cfg._replace(mass_diagnostic_lnps_mean=True, speedy_mean_lnps_invariant=True)
    with pytest.raises(ValueError, match="conflicts"):
        bad.mass_diagnostic_n0
    grid, sigma, _, _ = setup
    with pytest.raises(ValueError, match="conflicts"):
        sp.SpeedyPrimitiveEquationModel(grid, sigma, bad)


def test_explicit_alph0_runs_linear_terms_at_level_n(setup):
    """alph = 0 (SPEEDY's explicit branch): the gravity-wave terms read level
    n, no implicit solve; diffusion still reads n-1."""
    grid, sigma, cfg, ops = setup
    s0 = sp.speedy_rest_state(grid, sigma)
    rng = np.random.default_rng(7)
    lowl = ((np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 8))[:, None]
    s1 = s0._replace(T_hat=s0.T_hat.replace(
        data=s0.T_hat.data + jnp.asarray(rng.standard_normal((grid.n_sh, 8)) * lowl)))
    # the closure is off: it returns what the diffusion below takes
    c0 = cfg._replace(alph=0.0, conserve_energy_and_momentum=False)
    a = sp.speedy_step_tendency(s1, s0, grid, ops, c0, 600.0)
    at_n = sp.speedy_diffuse(sp.speedy_explicit_tendencies(s1, s1, grid, ops, c0),
                             s0, ops, c0, 600.0)
    at_nm1 = sp.speedy_diffuse(sp.speedy_explicit_tendencies(s1, s0, grid, ops, c0),
                               s0, ops, c0, 600.0)
    for f in ("vor", "div", "T", "lnps"):
        np.testing.assert_array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(at_n, f)))
    assert np.max(np.abs(np.asarray(a.div - at_nm1.div))) > 0.1 * np.max(np.abs(np.asarray(a.div)))
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, c0)
    out = m.step(s1, 300.0)
    assert np.all(np.isfinite(np.asarray(out.T_hat.data)))


def test_rest_state_isothermal_limit(setup):
    grid, sigma, cfg, _ = setup
    phis = 9.81 * 1000.0 * np.cos(np.asarray(grid.lat2d)) ** 2
    s = sp.speedy_rest_state(grid, sigma, phis, cfg._replace(gamma=0.0))
    lnps = np.asarray(sh_synthesis(grid, s.lnps_hat.data))
    assert np.all(np.isfinite(lnps))
    s6 = sp.speedy_rest_state(grid, sigma, phis, cfg._replace(gamma=1e-4))
    np.testing.assert_allclose(lnps, np.asarray(sh_synthesis(grid, s6.lnps_hat.data)),
                               atol=1e-7)


def test_step_matches_pure_carry_and_scan(setup):
    grid, sigma, cfg, _ = setup
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s0 = sp.speedy_rest_state(grid, sigma)
    rng = np.random.default_rng(2)
    s0 = s0._replace(vor_hat=s0.vor_hat.replace(
        data=jnp.asarray(1e-6 * rng.standard_normal((grid.n_sh, 8)) + 0j)
        * (np.asarray(grid.ls) > 0)[:, None]))
    s = s0
    for _ in range(4):
        s = m.step(s, sp.SPEEDY_T30_DT)
    c = m.integrate_carry(s0, 4, sp.SPEEDY_T30_DT)
    np.testing.assert_allclose(np.asarray(c.curr.vor_hat.data),
                               np.asarray(s.vor_hat.data), rtol=1e-12, atol=1e-20)


def test_refusals(setup):
    grid, sigma, cfg, ops = setup
    with pytest.raises(ValueError, match="midpoints"):
        sp.SpeedyPrimitiveEquationModel(
            grid, sigma._replace(sigma_full=sigma.sigma_full * 1.01), cfg)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s0 = sp.speedy_rest_state(grid, sigma)
    wet = s0._replace(tracers={"q_v": jnp.zeros((48, 96, 8))})
    with pytest.raises(ValueError, match="different tracers"):   # mixed carry
        sp.speedy_leapfrog_step(sp.SpeedyCarry(wet, s0), grid, sigma, ops, cfg, 2400.0)
    with pytest.raises(ValueError, match="alph"):
        sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg._replace(alph=0.25))
    with pytest.raises(ValueError, match="alph"):
        sp.speedy_startup(s0, grid, sigma, ops, cfg._replace(alph=0.25), 2400.0)
    s1 = m.step(s0, 2400.0)
    with pytest.raises(ValueError, match="last returned"):     # foreign trajectory
        m.step(s0, 2400.0)
    m.step(s1, 2400.0)
    with pytest.raises(ValueError, match="changed dt"):
        m.step(s0, 1200.0)
    with pytest.raises(ValueError):
        sp.speedy_sigma_coordinate(6)
    for n in (0, -1):
        with pytest.raises(ValueError):
            m.integrate_carry(s0, n, 2400.0)


def test_jit_and_grad_through_integration(setup):
    """Pure path differentiable end to end: grad of a scalar of the state
    after startup + 2 leapfrog steps w.r.t. the initial T, checked against a
    central finite difference."""
    grid, sigma, cfg, _ = setup
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s0 = sp.speedy_rest_state(grid, sigma)
    rng = np.random.default_rng(5)
    dT = jnp.asarray(rng.standard_normal((grid.n_sh, 8)) * (np.asarray(grid.ls) > 0)[:, None]) + 0j

    @jax.jit
    def loss(eps):
        st = s0._replace(T_hat=s0.T_hat.replace(data=s0.T_hat.data + eps * dT))
        c = m.integrate_carry(st, 3, sp.SPEEDY_T30_DT)
        return jnp.sum(jnp.abs(c.curr.div_hat.data) ** 2)

    e = 0.3
    g = jax.grad(loss)(e)
    h = 1e-3
    fd = (loss(e + h) - loss(e - h)) / (2 * h)
    assert float(g) != 0.0
    np.testing.assert_allclose(float(g), float(fd), rtol=1e-5)


def test_gaussian_n_lat_override_validated():
    from legoesm.grids.gaussian import create_gaussian_grid
    assert create_gaussian_grid(21).n_lat == 34          # default rule unchanged
    with pytest.raises(ValueError, match="n_lat"):
        create_gaussian_grid(30, n_lat=44)               # below the quadratic rule
    with pytest.raises(ValueError, match="n_lat"):
        create_gaussian_grid(30, n_lat=49)               # odd


def test_validation_script_smoke(tmp_path):
    import importlib.util
    import json
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(
        "speedy_val", root / "scripts/validate/speedy_dycore_validation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["jw_steady", "--days", "1", "--out", str(tmp_path)])
    out = json.loads((tmp_path / "jw_steady.json").read_text())
    assert out["final"][0] == 1.0 and np.isfinite(out["final"][1])
    assert out["config"]["rgas"] != sp.SPEEDY_RGAS      # JW runs the case's constants


def _moist_pair(grid, sigma, rng):
    """A non-trivial state with ln p_s gradients and flow, and a grid-space
    moist anomaly (q_v + q_c) in a mid-latitude patch, levels 4-7."""
    s = sp.speedy_rest_state(grid, sigma)
    lowl = ((np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 6))[:, None]
    pert = jnp.asarray(1e-6 * rng.standard_normal((grid.n_sh, 8)) * lowl) + 0j
    s = s._replace(vor_hat=s.vor_hat.replace(data=pert),
                   div_hat=s.div_hat.replace(data=0.3 * pert),
                   lnps_hat=s.lnps_hat.replace(
                       data=s.lnps_hat.data + 1e-2 * jnp.asarray(lowl[:, 0], float)))
    lat = np.asarray(grid.lat2d)[..., None]
    patch = np.exp(-((np.degrees(lat) - 40) / 10) ** 2) * (np.arange(8) >= 4)
    q_v = jnp.asarray(0.012 * patch)
    q_c = jnp.asarray(0.001 * patch)
    return s, {"q_v": q_v, "q_c": q_c}


def test_moist_buoyancy_geopotential_matches_density_temperature(setup):
    """Moist anomaly at equal T: the geopotential (gravity-wave/linear term at
    n-1) equals the dry geopotential of T_rho = T (1 + (1/eps-1) q_v - q_c)."""
    from legoesm import constants
    grid, sigma, cfg, ops = setup
    s, tr = _moist_pair(grid, sigma, np.random.default_rng(11))
    moist = s._replace(tracers=tr)
    T = sh_synthesis_3d_(grid, s.T_hat.data)
    T_rho = T * (1 + (1 / constants.epsilon - 1) * np.asarray(tr["q_v"])
                 - np.asarray(tr["q_c"]))
    from legoesm.grids.gaussian import sh_analysis_3d
    dry_rho = s._replace(T_hat=s.T_hat.replace(data=sh_analysis_3d(grid, jnp.asarray(T_rho))))
    # moisture only at n-1 (state_lin): compare the divergence tendency, whose
    # only T(n-1) dependence is -lap(Phi); the vor / T / lnps tendencies do not
    # read T(n-1)
    a = sp.speedy_explicit_tendencies(s, moist, grid, ops, cfg)
    b = sp.speedy_explicit_tendencies(s, dry_rho, grid, ops, cfg)
    d = sp.speedy_explicit_tendencies(s, s, grid, ops, cfg)
    scale = np.max(np.abs(np.asarray(a.div - d.div)))
    assert scale > 1e-7 * np.max(np.abs(np.asarray(d.div)))   # it does act
    # equal to the transform round-off of T -> grid -> T (relative to the field)
    np.testing.assert_allclose(np.asarray(a.div), np.asarray(b.div), rtol=0,
                               atol=1e-8 * np.max(np.abs(np.asarray(d.div))))
    # sign: a warm-virtual (lighter) column has a higher geopotential aloft
    phi_m = sp.speedy_geopotential(dry_rho.T_hat.data, s.phis_hat.data, ops, cfg)
    phi_d = sp.speedy_geopotential(s.T_hat.data, s.phis_hat.data, ops, cfg)
    dphi = sh_synthesis_3d_(grid, phi_m - phi_d)
    j = np.argmin(np.abs(np.degrees(np.asarray(grid.lat)) - 40))
    assert np.all(dphi[j, :, :4] > 0)


def test_moist_buoyancy_pressure_gradient(setup):
    """At level n the moist anomaly changes ONLY the pressure force and its
    work: the vor/div tendency difference is curl/div of -R (T_rho - T) grad
    ln p_s, the T one kappa (T_rho - T) omega/p.  SPEEDY's own dry T in the
    work term (closure off) leaves T alone, and is not energy-consistent."""
    from legoesm.grids.gaussian import (
        sh_analysis_3d, spectral_gradient_3d, uv_from_vordiv_3d, vordiv_from_uv_3d)
    grid, sigma, cfg, ops = setup
    s, tr = _moist_pair(grid, sigma, np.random.default_rng(12))
    moist = s._replace(tracers=tr)
    a = sp.speedy_explicit_tendencies(moist, s, grid, ops, cfg)
    d = sp.speedy_explicit_tendencies(s, s, grid, ops, cfg)
    T = jnp.asarray(sh_synthesis_3d_(grid, s.T_hat.data))
    dT = sp.speedy_density_temperature_increment(T, tr)
    px, py = spectral_gradient_3d(grid, s.lnps_hat.data[:, None])
    ev, ed = vordiv_from_uv_3d(grid, -cfg.rgas * dT * px, -cfg.rgas * dT * py)
    for got, exp in ((a.vor - d.vor, ev), (a.div - d.div, ed)):
        sc = np.max(np.abs(np.asarray(exp)))
        assert sc > 0
        np.testing.assert_allclose(np.asarray(got), np.asarray(exp), rtol=0, atol=1e-8 * sc)
    np.testing.assert_array_equal(np.asarray(a.lnps), np.asarray(d.lnps))
    dry_work = cfg._replace(conserve_energy_and_momentum=False)
    np.testing.assert_array_equal(
        *(np.asarray(sp.speedy_explicit_tendencies(x, s, grid, ops, dry_work).T)
          for x in (moist, s)))
    # omega / p = d ln p_s/dt + V . grad ln p_s + sigma_dot / sigma
    u, v = uv_from_vordiv_3d(grid, s.vor_hat.data, s.div_hat.data)
    u, v = (x / grid.cos_lat[:, None, None] for x in (u, v))
    div = sh_synthesis_3d_(grid, s.div_hat.data)
    adv = u * px + v * py
    mean = jnp.sum(adv * ops.dhs, -1, keepdims=True)
    dmean = jnp.sum(div * ops.dhs, -1)
    sdot, _ = sp.speedy_sigma_dot(ops.dhs, adv - mean, div, dmean)
    omega_p = (adv - mean - dmean[..., None]
               + 0.5 * (sdot[..., 1:] + sdot[..., :-1]) / ops.fsg)
    exp = sh_analysis_3d(grid, cfg.akap * dT * omega_p)
    np.testing.assert_allclose(np.asarray(a.T - d.T), np.asarray(exp), rtol=0,
                               atol=1e-8 * np.max(np.abs(np.asarray(exp))))


def test_moist_buoyancy_reuses_the_shared_density_temperature(setup, monkeypatch):
    """Reuse rule: T_rho comes from the shared moist_density_temperature (the
    spectral PE's and generic PE's), not a SPEEDY copy."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
    grid, sigma, _, _ = setup
    s, tr = _moist_pair(grid, sigma, np.random.default_rng(14))
    T = jnp.asarray(sh_synthesis_3d_(grid, s.T_hat.data))
    np.testing.assert_allclose(
        np.asarray(sp.speedy_density_temperature_increment(T, tr)),
        np.asarray(peg.moist_density_temperature(T, tr) - T), rtol=0, atol=0)
    monkeypatch.setattr(peg, "moist_density_temperature", lambda T, tr, condensate=None: T + 7.0)
    np.testing.assert_allclose(
        np.asarray(sp.speedy_density_temperature_increment(T, tr)), 7.0,
        rtol=0, atol=1e-10)


def test_moist_buoyancy_zero_water_is_bitwise_dry(setup):
    grid, sigma, cfg, ops = setup
    s, tr = _moist_pair(grid, sigma, np.random.default_rng(13))
    zero = s._replace(tracers={k: jnp.zeros_like(v) for k, v in tr.items()})
    a = sp.speedy_step_tendency(zero, zero, grid, ops, cfg, 4800.0)
    d = sp.speedy_step_tendency(s, s, grid, ops, cfg, 4800.0)
    for f in ("vor", "div", "T", "lnps"):
        x, y = np.asarray(getattr(a, f)), np.asarray(getattr(d, f))
        assert x.dtype == y.dtype
        # raw bits: also distinguishes +0.0 from -0.0
        np.testing.assert_array_equal(x.view(np.uint64), y.view(np.uint64))


@pytest.fixture
def p3_model(setup):
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    grid, sigma, _, _ = setup
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8,
                        vertical_coord="speedy"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="speedy",
                            fix_mass=False, energy_fixer=False),
        microphysics="p3")
    return create_atmosphere_dycore(cfg, grid, sigma)


def test_p3_rime_buoyancy_uses_scheme_species(setup, p3_model, monkeypatch):
    """Both PGF and hydrostatics ignore each P3 auxiliary; total ice acts.

    Compare the actual density temperatures as well as the tendencies, so
    a spectral projection cannot conceal an incorrectly loaded density.
    """
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
    grid, sigma, _, ops = setup
    cfg = p3_model.config
    s, tr = _moist_pair(grid, sigma, np.random.default_rng(14))
    tr = {**tr, **{k: tr["q_c"] for k in ("q_r", "q_i", "q_s", "q_g")}}
    real = peg.moist_density_temperature
    seen = []

    def density(T, tracers, condensate=None):
        result = real(T, tracers, condensate)
        seen.append(np.asarray(result))
        return result

    monkeypatch.setattr(peg, "moist_density_temperature", density)
    for level in ("nonlinear", "linear"):
        def tendencies(tracers):
            seen.clear()
            wet = s._replace(tracers=tracers)
            args = (wet, s) if level == "nonlinear" else (s, wet)
            result = sp.speedy_explicit_tendencies(*args, grid, ops, cfg)
            return result, seen[0].copy()

        base, rho = tendencies(tr)
        for key in ("q_s", "q_g"):
            got, rho_got = tendencies({**tr, key: 2 * tr[key]})
            assert rho_got.tobytes() == rho.tobytes(), (level, key)
            for a, b in zip(got, base):
                assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), (level, key)
        ice, rho_ice = tendencies({**tr, "q_i": 2 * tr["q_i"]})
        assert np.any(rho_ice != rho)
        assert np.any(np.asarray(ice.div) != np.asarray(base.div))


def test_p3_rime_sources_close_air_and_water_budgets(setup, p3_model, monkeypatch):
    """Each auxiliary source moves no air, in startup and leapfrog.

    in - out - delta(storage) = 0 for air and declared water. The returned
    per-tracer surface reservoirs account for transport through the bottom.
    Total-ice input is a positive control for the same source path.
    """
    grid, sigma, _, ops = setup
    cfg = p3_model.config
    s = _wet_state(grid, sigma, extra_one=False)
    s = s._replace(tracers={**s.tracers, **{
        k: jnp.full_like(s.tracers["q_v"], 1e-3)
        for k in ("q_c", "q_r", "q_i", "q_s", "q_g")}})
    z = jnp.zeros_like(s.vor_hat.data)
    ph = s._replace(vor_hat=s.vor_hat.replace(data=z),
                    div_hat=s.div_hat.replace(data=z), T_hat=s.T_hat.replace(data=z),
                    lnps_hat=s.lnps_hat.replace(data=jnp.zeros_like(s.lnps_hat.data)))
    real = sp.speedy_physics_air_sources
    sources = []

    def air_sources(*args, **kwargs):
        result = real(*args, **kwargs)
        sources.append(np.asarray(result[1]))
        return result

    monkeypatch.setattr(sp, "speedy_physics_air_sources", air_sources)
    water = ("q_v", "q_c", "q_r", "q_i")
    area = np.asarray(grid.grid_area)
    m0 = float(sp.speedy_global_mass(s, grid))
    w0 = sum(_tracer_mass(grid, sigma, s, k) for k in water)
    for key in ("q_s", "q_g", "q_i"):
        sources.clear()
        pt = ph._replace(tracers={key: jnp.full_like(s.tracers[key], 1e-8)})
        c = sp.speedy_startup(s, grid, sigma, ops, cfg, 2400.0, physics_tend=pt)
        c = sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, 2400.0, physics_tend=pt)
        assert len(sources) == 4  # air update and FV transport at each step
        if key == "q_i":
            assert all(np.all(S > 0) for S in sources)
            assert float(sp.speedy_global_mass(c.curr, grid)) > m0
        else:
            assert all(np.count_nonzero(S) == 0 for S in sources), key
            assert abs(float(sp.speedy_global_mass(c.curr, grid)) - m0) <= 1e-13 * m0
            w1 = sum(_tracer_mass(grid, sigma, c.curr, k) for k in water)
            out = sum(float((np.asarray(c.reservoir[k]) * area).sum()) for k in water)
            assert abs(w1 + out - w0) <= 1e-12 * w0
            assert np.any(np.asarray(c.curr.tracers[key]) != np.asarray(s.tracers[key]))


def sh_synthesis_3d_(grid, x):
    from legoesm.grids.gaussian import sh_synthesis_3d
    return np.asarray(sh_synthesis_3d(grid, x))


def _wet_state(grid, sigma, extra_one=True):
    s = sp.speedy_rest_state(grid, sigma)
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    nz = isothermal_rest_state_spectral(grid, sigma, T_init=0.0)
    s = s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + nz.T_hat.data))
    lat = np.asarray(grid.lat2d)[..., None]
    q = jnp.asarray(0.015 * np.cos(lat) ** 2 * np.asarray(sigma.sigma_full) ** 3
                    * np.ones((1, 1, 8)))
    tr = {"q_v": q}
    if extra_one:
        tr["one"] = jnp.ones_like(q)
    return s._replace(tracers=tr)


def _tracer_mass(grid, sigma, st, k):
    ps = np.exp(np.asarray(sh_synthesis(grid, st.lnps_hat.data)))[..., None]
    return float((ps * np.asarray(st.tracers[k]) * np.asarray(sigma.dsigma)
                  * np.asarray(grid.grid_area)[..., None]).sum())


def test_tracer_transport_free_stream_positive_conservative(setup):
    """FV tracer transport driven by the dycore's own air change (HS physics,
    1 day): a q = 1 tracer stays 1 to round-off; its mass follows the air
    mass exactly (C1: both drift together); q stays non-negative; the tracer
    is actually transported."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid, sigma, cfg, ops = setup
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s = _wet_state(grid, sigma)
    M0 = float(sp.speedy_global_mass(s, grid))
    W0 = _tracer_mass(grid, sigma, s, "one")
    q0 = np.asarray(s.tracers["q_v"])
    for _ in range(36):
        s = m.step(s, 2400.0, physics_fn=held_suarez_forcing_spectral)
    one = np.asarray(s.tracers["one"])
    assert np.max(np.abs(one - 1.0)) < 1e-12
    air = float(sp.speedy_global_mass(s, grid)) / M0 - 1
    # the air is conserved to round-off (n = 0 ln p_s diagnosed from the
    # mass), so both are at round-off: compare at its level
    assert abs(air) < 1e-13
    np.testing.assert_allclose(_tracer_mass(grid, sigma, s, "one") / W0 - 1, air,
                               rtol=1e-6, atol=1e-14)
    assert np.min(np.asarray(s.tracers["q_v"])) >= 0.0
    assert np.max(np.abs(np.asarray(s.tracers["q_v"]) - q0)) > 1e-6   # it moves


@pytest.mark.parametrize("closure", [False, True])
def test_zero_water_run_is_bitwise_dry(setup, closure):
    """A run carrying q_v = 0 evolves the dynamics as a dry run: bit for bit
    without the budget closure, whose sums compile differently, and to
    rounding with it."""
    grid, sigma, cfg, _ = setup
    cfg = cfg._replace(conserve_energy_and_momentum=closure)
    s_dry = _wet_state(grid, sigma)._replace(tracers=None)
    s_wet = s_dry._replace(tracers={"q_v": jnp.zeros((48, 96, 8))})
    md = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    mw = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    for _ in range(3):
        s_dry, s_wet = md.step(s_dry, 2400.0), mw.step(s_wet, 2400.0)
    for f in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
        x, y = np.asarray(getattr(s_dry, f).data), np.asarray(getattr(s_wet, f).data)
        if closure:
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-13 * np.abs(x).max())
        else:
            np.testing.assert_array_equal(x.view(np.uint64), y.view(np.uint64))
    assert np.all(np.asarray(s_wet.tracers["q_v"]) == 0)


def test_moisture_feeds_back_in_integration(setup):
    """The moist buoyancy path is reachable in a run: a moist state's dynamics
    differ from the same state run dry, and a gradient through a moist
    integration w.r.t. q_v is finite and nonzero."""
    grid, sigma, cfg, _ = setup
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    wet = _wet_state(grid, sigma, extra_one=False)
    c_w = m.integrate_carry(wet, 3, 2400.0)
    c_d = m.integrate_carry(wet._replace(tracers=None), 3, 2400.0)
    assert np.max(np.abs(np.asarray(c_w.curr.div_hat.data - c_d.curr.div_hat.data))) > 0

    def loss(a):
        st = wet._replace(tracers={"q_v": a * wet.tracers["q_v"]})
        return jnp.sum(jnp.abs(m.integrate_carry(st, 3, 2400.0).curr.div_hat.data) ** 2)

    g = jax.grad(loss)(1.0)
    assert np.isfinite(float(g)) and float(g) != 0.0


def test_physics_unknown_tracer_keys_refused(setup):
    grid, sigma, cfg, ops = setup
    s = _wet_state(grid, sigma, extra_one=False)
    zeros = jnp.zeros_like(s.vor_hat.data)
    dq = jnp.zeros((48, 96, 8))
    bad = s._replace(vor_hat=s.vor_hat.replace(data=zeros),
                     div_hat=s.div_hat.replace(data=zeros),
                     T_hat=s.T_hat.replace(data=zeros),
                     lnps_hat=s.lnps_hat.replace(data=jnp.zeros_like(s.lnps_hat.data)),
                     tracers={"q_v": dq, "q_c": dq})
    with pytest.raises(ValueError, match="does not carry"):
        sp.speedy_startup(s, grid, sigma, ops, cfg, 2400.0, physics_tend=bad)


def test_moist_restart_is_bitwise(setup):
    """Saving the carry and resuming in a fresh model continues bit for bit,
    tracer masses included."""
    grid, sigma, cfg, _ = setup
    s0 = _wet_state(grid, sigma)
    a = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s = s0
    for _ in range(4):
        s = a.step(s, 2400.0)
    saved = a.carry
    b = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    b.set_carry(saved, 2400.0)
    sa, sb = s, saved.curr
    for _ in range(3):
        sa, sb = a.step(sa, 2400.0), b.step(sb, 2400.0)
    for x, y in zip(jax.tree.leaves((a.carry, sa)), jax.tree.leaves((b.carry, sb))):
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_array_equal(x.view(np.uint64) if x.dtype == np.float64 else x,
                                      y.view(np.uint64) if y.dtype == np.float64 else y)
    with pytest.raises(ValueError, match="tracer masses"):
        b.set_carry(sp.SpeedyCarry(s0, s0), 2400.0)


def test_scan_from_state_carry_and_tracer_gradient(setup):
    """speedy_carry() gives a scan-stable carry; the gradient of a transported
    tracer mode w.r.t. the initial tracer amplitude is finite and matches FD."""
    grid, sigma, cfg, ops = setup
    s0 = _wet_state(grid, sigma, extra_one=False)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    c = m.integrate_carry(s0, 2, 2400.0)
    c2 = sp.speedy_carry(c.prev, c.curr, grid, ops.dhs)

    @jax.jit
    def run(cc):
        def body(k, _):
            return sp.speedy_leapfrog_step(k, grid, sigma, ops, cfg, 2400.0), None
        return jax.lax.scan(body, cc, None, length=2)[0]
    out = run(c2)
    assert sorted(out.w_curr) == ["q_v"]

    def loss(a):
        st = s0._replace(tracers={"q_v": s0.tracers["q_v"] * (1 + a * np.asarray(
            grid.lat2d)[..., None])})
        cc = m.integrate_carry(st, 3, 2400.0)
        return cc.w_curr["q_v"][5, 6, 3]
    g = float(jax.grad(loss)(0.1))
    fd = float((loss(0.1 + 1e-4) - loss(0.1 - 1e-4)) / 2e-4)
    assert g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_physics_water_moves_mass(setup):
    """Physics water: a q_v sink lowers the global air mass of the level it is
    applied to by EXACTLY dt x the water removed (the split ln p_s increment,
    l = 0 shift), also on a non-uniform p_s."""
    grid, sigma, cfg, ops = setup
    s = _wet_state(grid, sigma)
    zeros = jnp.zeros_like(s.vor_hat.data)
    sink = -1e-8 * jnp.asarray(s.tracers["q_v"]) / 0.015
    base = s._replace(vor_hat=s.vor_hat.replace(data=zeros),
                      div_hat=s.div_hat.replace(data=zeros),
                      T_hat=s.T_hat.replace(data=zeros),
                      lnps_hat=s.lnps_hat.replace(data=jnp.zeros_like(s.lnps_hat.data)))
    ph = base._replace(tracers={"q_v": sink})
    dt = 2400.0
    area = np.asarray(grid.grid_area)
    lowl = (np.asarray(grid.ls) > 0) & (np.asarray(grid.ls) < 6)
    for st in (s, s._replace(lnps_hat=s.lnps_hat.replace(
            data=s.lnps_hat.data + 0.05 * jnp.asarray(lowl, float)))):
        _, S, _ = sp.speedy_physics_air_sources(ph, st, grid, ops)
        water = (np.asarray(S).sum(-1) * area).sum()
        assert water < 0
        d, _ = sp.speedy_physics_lnps_increment(st, S, grid, ops, dt)
        ps0 = np.exp(np.asarray(sh_synthesis(grid, st.lnps_hat.data)))
        ps1 = np.exp(np.asarray(sh_synthesis(grid, st.lnps_hat.data + d)))
        # to round-off of the global mass sums (the exp-map residual of a
        # linear increment was 2.4e-5 of the source, ~1e-10 of the mass)
        np.testing.assert_allclose(((ps1 - ps0) * area).sum(), dt * water, rtol=0,
                                   atol=1e-14 * (ps0 * area).sum())


@pytest.mark.parametrize("kx", [8, 7])
def test_constant_uniform_lnps_source_is_time_consistent(setup, kx):
    """A constant, uniform physics ln p_s source on a state at rest (review
    2755): the air grows by exactly dt x the tracer step's air source every
    step through the startup AND the RAW-filtered leapfrog, and the tracers
    (air of local composition) keep their mixing ratios exactly, even with a
    vertically varying q (no residual pushed through the surface flux).
    As a leapfrog tendency SPEEDY's sequential RAW filter damps it to 0.9884
    of the source per step while the tracer step adds all of it.
    kx = 7 (sum dsigma = 0.98): the MODELLED air p_s sum(dsigma) gains the
    source, so nothing leaves through the surface (review 2755: p_s moved by
    S_col leaked 2 % of every source)."""
    grid, sigma, cfg, ops = setup
    if kx != 8:
        sigma = sp.speedy_sigma_coordinate(kx)
        ops = sp.speedy_operators(grid, sigma, cfg)
    sumds = float(np.sum(np.asarray(sigma.dsigma)))
    s = sp.speedy_rest_state(grid, sigma)        # flat: horizontally uniform
    s = s._replace(tracers={"q_v": jnp.asarray(       # varies only in the vertical
        (1e-3 + 0.015 * np.asarray(sigma.sigma_full) ** 3) * np.ones((48, 96, 1)))})
    z = jnp.zeros_like(s.vor_hat.data)
    rate = 1e-6                                       # d ln p_s / dt [1/s]
    ph = s._replace(vor_hat=s.vor_hat.replace(data=z), div_hat=s.div_hat.replace(data=z),
                    T_hat=s.T_hat.replace(data=z),
                    lnps_hat=s.lnps_hat.replace(
                        data=sh_analysis(grid, jnp.full((48, 96), rate))),
                    tracers={})
    dt = 2400.0
    area = np.asarray(grid.grid_area)

    def mass(st):            # the modelled air (p_s sum(dsigma))
        return sumds * (np.exp(np.asarray(sh_synthesis(grid, st.lnps_hat.data)))
                        * area).sum()
    # round-off of the exp map and the global sums (measured up to 1.0e-14,
    # random sign, at L7 and L8)
    tol = 3e-14 * mass(s)

    def source(lag):
        _, S, _ = sp.speedy_physics_air_sources(ph, lag, grid, ops)
        return dt * (np.asarray(S).sum(-1) * area).sum()

    q0 = np.asarray(s.tracers["q_v"])
    # the same run without the source: the rest state's own transport
    # round-off (measured up to 2.7e-11 of q, source or not) is common to
    # both, so the SOURCE's effect on q is the difference of the two runs
    ph0 = ph._replace(lnps_hat=ph.lnps_hat.replace(data=z[:, 0]))

    def q_err(c, c0):
        qa = np.asarray(c.curr.tracers["q_v"])
        qb = np.asarray(c0.curr.tracers["q_v"])
        np.testing.assert_allclose(qb, q0, rtol=1e-10)
        return float(np.max(np.abs(qa - qb) / q0))
    c = sp.speedy_startup(s, grid, sigma, ops, cfg, dt, physics_tend=ph)
    c0 = sp.speedy_startup(s, grid, sigma, ops, cfg, dt, physics_tend=ph0)
    np.testing.assert_allclose(mass(c.curr) - mass(s), source(s), rtol=0, atol=tol)
    errs = [q_err(c, c0)]
    for _ in range(6):
        gain = source(c.curr)
        before = mass(c.curr)
        c = sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, dt, physics_tend=ph)
        c0 = sp.speedy_leapfrog_step(c0, grid, sigma, ops, cfg, dt, physics_tend=ph0)
        np.testing.assert_allclose(mass(c.curr) - before, gain, rtol=0, atol=tol)
        errs.append(q_err(c, c0))
    # the source keeps q (the old in-leapfrog source drifted 1.2e-5 .. 3.1e-4)
    assert np.max(errs) <= 1e-12, errs
    # the model's modelled-air diagnostic is the mass budgeted here
    mdl = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    np.testing.assert_allclose(
        float(mdl.compute_modelled_air_mass(c.curr)),
        sumds * float(mdl.compute_mass(c.curr)), rtol=1e-15)
    np.testing.assert_allclose(float(mdl.compute_modelled_air_mass(c.curr)),
                               mass(c.curr) / cfg.grav, rtol=1e-12)
    # nothing left through the surface: the reservoir is round-off of the
    # tracer mass (0.02 of the source, ~1e-7 of the mass, before the fix)
    wtot = float((np.asarray(c.w_curr["q_v"]).sum(-1) * area).sum())
    assert abs(float((np.asarray(c.reservoir["q_v"]) * area).sum())) <= 1e-13 * wtot
    # tracer mass = q x the dycore's own air, to round-off
    ps = np.exp(np.asarray(sh_synthesis(grid, c.curr.lnps_hat.data)))[..., None]
    np.testing.assert_allclose(np.asarray(c.w_curr["q_v"]),
                               ps * np.asarray(sigma.dsigma)
                               * np.asarray(c0.curr.tracers["q_v"]), rtol=1e-12)


def test_running_maxima_survive_the_trajectory(setup, monkeypatch):
    """integrate_carry returns the MAXIMUM sub-step need and sink deficit of
    the whole trajectory: a violation in an intermediate step (here the
    startup) is still visible in the final carry (review 2755)."""
    grid, sigma, cfg, _ = setup
    real, calls = sp.speedy_tracer_step, {"n": 0}

    def step(*a, **k):
        W, end, need, R, dfc = real(*a, **k)
        calls["n"] += 1
        return (W, end, jnp.asarray(99.0), R, jnp.asarray(5.0)) if calls["n"] == 1 \
            else (W, end, need, R, dfc)
    monkeypatch.setattr(sp, "speedy_tracer_step", step)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    c = m.integrate_carry(_wet_state(grid, sigma), 3, 2400.0)
    assert calls["n"] == 2                    # startup + the traced leapfrog
    assert float(c.tracer_substeps_needed) == 99.0
    assert float(c.tracer_sink_deficit) == 5.0


def test_infeasible_sink_is_refused_by_step(setup):
    """A step whose physics asks for more water than a cell holds is refused by
    step() and not committed; no clipping."""
    grid, sigma, cfg, _ = setup

    def too_dry(st, g, sg):
        return _tend(st, grid)._replace(tracers={
            "q_v": -1.1 * st.tracers["q_v"] / 2400.0,
            "one": jnp.zeros_like(st.tracers["one"])})
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    with pytest.raises(RuntimeError, match="infeasible"):
        m.step(_wet_state(grid, sigma), 2400.0, physics_fn=too_dry)
    assert m.carry is None


def test_tracer_step_closes_its_budget_and_checks_its_sinks(setup):
    """Water sink, explicit air sink of local composition and surface outflow
    (a global air error of the dycore) account for every change of the masses;
    a sink may drain a cell exactly, not more; a NaN mass is reported."""
    grid, sigma, cfg, ops = setup
    dt, a = 2400.0, np.asarray(grid.grid_area)
    s = _moving_state(grid, sigma)._replace(tracers=_wet_state(grid, sigma).tracers)
    end = s._replace(lnps_hat=s.lnps_hat.replace(data=sh_analysis(
        grid, 1e-5 + sh_synthesis(grid, s.lnps_hat.data)
        + 1e-3 * jnp.cos(grid.lat2d) ** 2 * jnp.cos(2 * grid.lon2d))))
    W0, q = sp.speedy_tracer_mass(s, grid, ops.dhs), s.tracers["q_v"]

    def run(share, masses=W0, air_sink=1e-4):
        ph = _tend(s, grid, tracers={"q_v": -share * q / dt},
                   lnps=jnp.full((48, 96), -air_sink / dt))
        return sp.speedy_tracer_step(s, masses, end, grid, ops, cfg, dt, ph, s), ph
    (W1, _, _, R, deficit), ph = run(0.5)
    src, _, local = sp.speedy_physics_air_sources(ph, s, grid, ops)
    air = sp._surface_pressure(s, grid)[..., None] * ops.dhs
    for k, w in W0.items():
        gain = dt * (src.get(k, 0.0) + w / air * local)
        left = float((np.asarray(jnp.sum(W1[k] - w - gain, -1) + R[k]) * a).sum())
        total = float((np.asarray(jnp.sum(w, -1)) * a).sum())
        assert abs(left) < 1e-13 * total
        assert abs(float((np.asarray(R[k]) * a).sum())) > 1e-7 * total
    assert float(deficit) == 0.0
    (W1, _, _, _, deficit), ph = run(1.0, air_sink=0.0)      # drained exactly:
    taken = -dt * sp.speedy_physics_air_sources(ph, s, grid, ops)[0]["q_v"]
    assert bool(jnp.any(taken > W0["q_v"]))                  # round-off above
    assert float(deficit) == 0.0
    assert float(jnp.abs(W1["q_v"]).max()) < 1e-14 * float(W0["q_v"].max())
    assert float(run(1.0 + 1e-9, air_sink=0.0)[0][4]) > 0.0
    bad = {**W0, "one": W0["one"].at[1, 2, 3].set(jnp.nan)}
    assert np.isnan(float(run(0.5, bad)[0][4]))


def test_infeasible_air_sink_is_refused_without_tracers(setup):
    """A dry run whose physics air sink exceeds the column air (log1p out of
    its domain) is refused by step(), not committed, and the refused step's
    physics outputs are not published (review 2755)."""
    grid, sigma, cfg, _ = setup
    s = sp.speedy_rest_state(grid, sigma)
    assert not s.tracers
    z = jnp.zeros_like(s.vor_hat.data)
    dt = 2400.0
    tend = s._replace(vor_hat=s.vor_hat.replace(data=z),
                      div_hat=s.div_hat.replace(data=z),
                      T_hat=s.T_hat.replace(data=z),
                      lnps_hat=s.lnps_hat.replace(
                          data=sh_analysis(grid, jnp.full((48, 96), -2.0 / dt))))

    def phys(state, grid_, sigma_, phys_state=None, forcing=None):
        return tend, "advanced-by-the-refused-step"
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    with pytest.raises(RuntimeError, match="infeasible"):
        m.step(s, dt, physics_fn=phys, phys_state="input")
    assert m.carry is None
    assert m._phys_state is None and m._sfc_precip is None
    # the pure step reports it too (traced callers)
    ops = sp.speedy_operators(grid, sigma, cfg)
    for c_ in (cfg, cfg._replace(mass_diagnostic_lnps_mean=False)):
        c = sp.speedy_startup(s, grid, sigma, ops, c_, dt, physics_tend=tend)
        assert float(c.tracer_sink_deficit) > 0.0
        # and the leapfrog (from a feasible startup)
        c0 = sp.speedy_startup(s, grid, sigma, ops, c_, dt)
        c1 = sp.speedy_leapfrog_step(c0, grid, sigma, ops, c_, dt, physics_tend=tend)
        assert float(c1.tracer_sink_deficit) > 0.0


def test_nonpositive_diagnosed_mass_target_is_refused(setup, monkeypatch):
    """Cancellation edge (review): a post-source target mass <= 0 that every
    column check passed is still reported as infeasible (startup and
    leapfrog) and refused by step(), not diagnosed into log(<= 0)."""
    grid, sigma, cfg, ops = setup
    s = sp.speedy_rest_state(grid, sigma)
    z = jnp.zeros_like(s.vor_hat.data)
    tend = s._replace(vor_hat=s.vor_hat.replace(data=z), div_hat=s.div_hat.replace(data=z),
                      T_hat=s.T_hat.replace(data=z),
                      lnps_hat=s.lnps_hat.replace(data=jnp.zeros_like(s.lnps_hat.data)))
    dt = 2400.0
    c0 = sp.speedy_startup(s, grid, sigma, ops, cfg, dt)
    assert float(sp.speedy_startup(s, grid, sigma, ops, cfg, dt,
                                   physics_tend=tend).tracer_sink_deficit) == 0.0
    M = jnp.sum(grid.grid_area * jnp.exp(sh_synthesis(grid, s.lnps_hat.data)))
    # a gain that cancels the mass exactly (target 0), then just beyond it;
    # every column check passes (the actual source is zero)
    monkeypatch.setattr(sp, "_physics_mass_gain", lambda S, g, o, dt_: -M)
    c = sp.speedy_startup(s, grid, sigma, ops, cfg, dt, physics_tend=tend)
    assert float(c.tracer_sink_deficit) > 0.0
    monkeypatch.setattr(sp, "_physics_mass_gain", lambda S, g, o, dt_: -(1 + 1e-12) * M)
    c1 = sp.speedy_leapfrog_step(c0, grid, sigma, ops, cfg, dt, physics_tend=tend)
    assert float(c1.tracer_sink_deficit) > 0.0

    # +inf (an overflowing global sum) and NaN are refused too (NaN deficit)
    for bad in (jnp.inf, jnp.nan):
        monkeypatch.setattr(sp, "_physics_mass_gain", lambda S, g, o, dt_, b=bad: b)
        c2 = sp.speedy_leapfrog_step(c0, grid, sigma, ops, cfg, dt, physics_tend=tend)
        assert np.isnan(float(c2.tracer_sink_deficit))

    def phys(state, grid_, sigma_, phys_state=None, forcing=None):
        return tend, None
    # through step(): exactly 0 at the startup, and a rejected LEAPFROG step
    # keeps the existing carry
    monkeypatch.setattr(sp, "_physics_mass_gain", lambda S, g, o, dt_: -M)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    with pytest.raises(RuntimeError, match="infeasible"):
        m.step(s, dt, physics_fn=phys, phys_state="input")
    assert m.carry is None
    # (a fresh model: the jitted startup above is cached with the -M gain)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    monkeypatch.setattr(sp, "_physics_mass_gain", lambda S, g, o, dt_: 0.0 * M)
    s1 = m.step(s, dt, physics_fn=phys, phys_state="input")
    kept = m.carry
    monkeypatch.setattr(sp, "_physics_mass_gain", lambda S, g, o, dt_: -(1 + 1e-12) * M)
    with pytest.raises(RuntimeError, match="infeasible"):
        m.step(s1, dt, physics_fn=phys, phys_state="input")
    assert m.carry is kept


def test_failed_step_keeps_the_published_physics_outputs(setup):
    """An exception AFTER the physics produced new outputs (here the dycore
    rejecting an undeclared tracer tendency) leaves the last committed
    carry and the published physics state untouched (codex round 3)."""
    grid, sigma, cfg, _ = setup
    s = sp.speedy_rest_state(grid, sigma)
    z = jnp.zeros_like(s.vor_hat.data)
    tend = s._replace(vor_hat=s.vor_hat.replace(data=z),
                      div_hat=s.div_hat.replace(data=z),
                      T_hat=s.T_hat.replace(data=z),
                      lnps_hat=s.lnps_hat.replace(data=z[:, 0]))
    bad = tend._replace(tracers={"undeclared": jnp.zeros((48, 96, 8))})

    def good_phys(state, grid_, sigma_, phys_state=None, forcing=None):
        return tend, "committed"

    def bad_phys(state, grid_, sigma_, phys_state=None, forcing=None):
        return bad, "from-the-failed-step"
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s1 = m.step(s, 2400.0, physics_fn=good_phys, phys_state="in")
    carry = m.carry
    assert m._phys_state == "committed"
    with pytest.raises(ValueError, match="undeclared"):
        m.step(s1, 2400.0, physics_fn=bad_phys, phys_state="in")
    assert m._phys_state == "committed" and m.carry is carry


@pytest.mark.parametrize("kx", [5, 7, 8])
def test_sigma_dot_matches_the_fortran_recursion(kx):
    """speedy_sigma_dot is speedy.f90's loop: zero at the top AND at the
    surface, recursion over k = 1..kx-1 only.  At L7 (sum dhs = 0.98) the
    column sum is NOT zero, so a cumsum through the bottom layer left
    -0.02 (puv + div - dmean) at the surface (codex round 4)."""
    sigma = sp.speedy_sigma_coordinate(kx)
    dhs = np.asarray(sigma.dsigma)
    rng = np.random.default_rng(kx)
    puv = rng.standard_normal((3, 4, kx)) * 1e-6
    div = rng.standard_normal((3, 4, kx)) * 1e-5
    dmean = (div * dhs).sum(-1)
    ref_dt = np.zeros((3, 4, kx + 1))
    ref_m = np.zeros((3, 4, kx + 1))
    for k in range(kx - 1):                       # Fortran k = 1 .. kx-1
        ref_dt[..., k + 1] = ref_dt[..., k] - dhs[k] * (puv[..., k] + div[..., k] - dmean)
        ref_m[..., k + 1] = ref_m[..., k] - dhs[k] * puv[..., k]
    sdt, sm = sp.speedy_sigma_dot(jnp.asarray(dhs), jnp.asarray(puv),
                                  jnp.asarray(div), jnp.asarray(dmean))
    np.testing.assert_allclose(np.asarray(sdt), ref_dt, rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(np.asarray(sm), ref_m, rtol=1e-13, atol=1e-25)
    assert np.all(np.asarray(sdt)[..., -1] == 0.0)
    if kx == 7:       # the old column-sum value at the surface was not zero
        old = -(dhs * (puv + div - dmean[..., None])).sum(-1)
        assert np.abs(old).max() > 1e-9


@pytest.mark.parametrize("width", [-1.0, float("nan"), float("inf")])
def test_limiter_width_domain_is_enforced(setup, width):
    """A negative or non-finite tracer_limiter_width is refused (it would halve
    the sub-step bound and disable the donor scaling; codex round 6)."""
    grid, sigma, cfg, _ = setup
    bad = cfg._replace(tracer_limiter_width=width)
    ops = sp.speedy_operators(grid, sigma, bad)
    with pytest.raises(ValueError, match="tracer_limiter_width"):
        sp.speedy_startup(_wet_state(grid, sigma), grid, sigma, ops, bad, 2400.0)


def test_tracer_substep_bound_is_enforced(setup, monkeypatch):
    """A step whose air export needs more sub-steps than configured (the
    uniform tracer would meet the limiter) is refused by step()."""
    from legoesm.atmosphere.dynamics.gcm import gaussian_fv_transport as fv
    grid, sigma, cfg, _ = setup
    monkeypatch.setattr(fv, "required_substeps",
                        lambda *a, **k: jnp.asarray(99.0))
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    with pytest.raises(RuntimeError, match="sub-steps"):
        m.step(_wet_state(grid, sigma), 2400.0)
    assert m.carry is None          # the failed step is not committed


def test_integrate_carry_reports_the_worst_step(setup, monkeypatch):
    """integrate_carry returns the LARGEST sub-step need of the trajectory: an
    earlier step over the bound is not hidden by a later one under it."""
    grid, sigma, cfg, _ = setup
    orig = sp.speedy_startup
    monkeypatch.setattr(sp, "speedy_startup", lambda *a, **k: orig(*a, **k)._replace(
        tracer_substeps_needed=jnp.asarray(99.0)))
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    c = m.integrate_carry(_wet_state(grid, sigma), 3, 2400.0)
    assert float(c.tracer_substeps_needed) == 99.0


@pytest.mark.parametrize("integrated_n0", [True, False])
def test_tracer_budget_closes_with_the_surface_reservoir(setup, integrated_n0):
    """Held-Suarez (no tracer sources), 10 steps: the atmosphere's tracer
    mass change plus the diagnosed surface reservoir is zero to round-off
    (in - out - d(storage) - reservoir = 0, per tracer).  With the n = 0
    ln p_s tendency integrated the dycore's air drifts and the residual air
    flux carries tracer through the surface (the reservoir is needed); with
    the default (n = 0 from the conserved mass) the tracer mass itself is
    conserved to round-off."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid, sigma, cfg, ops = setup
    cfg = cfg._replace(mass_diagnostic_lnps_mean=not integrated_n0)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s0 = _wet_state(grid, sigma)
    s = s0
    for _ in range(10):
        s = m.step(s, 2400.0, physics_fn=held_suarez_forcing_spectral)
    area = np.asarray(grid.grid_area)
    for k in s0.tracers:
        w0 = _tracer_mass(grid, sigma, s0, k)
        dw = _tracer_mass(grid, sigma, s, k) - w0
        resv = float((np.asarray(m.carry.reservoir[k]) * area).sum())
        if integrated_n0:
            assert abs(dw) > 1e-11 * w0    # the reservoir is needed
        else:
            assert abs(dw) < 1e-13 * w0    # tracer mass conserved
        assert abs(dw + resv) < 1e-13 * w0


def test_explicit_physics_lnps_keeps_mixing_ratios(setup):
    """An explicit physics ln p_s source adds air of the local composition:
    with no flow, a uniform tracer stays 1 and a structured one keeps q."""
    grid, sigma, cfg, ops = setup
    s = _wet_state(grid, sigma)
    z = jnp.zeros_like(s.vor_hat.data)
    s = s._replace(vor_hat=s.vor_hat.replace(data=z), div_hat=s.div_hat.replace(data=z))
    dl = sh_analysis(grid, jnp.full((48, 96), 1e-7))
    ph = s._replace(vor_hat=s.vor_hat.replace(data=z), div_hat=s.div_hat.replace(data=z),
                    T_hat=s.T_hat.replace(data=z), lnps_hat=s.lnps_hat.replace(data=dl),
                    tracers={})
    # the dycore applies the source through the split increment (exact air)
    _, S, _ = sp.speedy_physics_air_sources(ph, s, grid, ops)
    end = sp._add_lnps(s, sp.speedy_physics_lnps_increment(s, S, grid, ops, 2400.0)[0])
    W0 = sp.speedy_tracer_mass(s, grid, ops.dhs)
    W1, new, _, _, deficit = sp.speedy_tracer_step(s, W0, end, grid, ops, cfg,
                                                   2400.0, ph, s)
    assert float(deficit) == 0.0
    np.testing.assert_allclose(np.asarray(new.tracers["one"]), 1.0, atol=1e-13)
    # q_v kept to round-off (the earlier exp-map residual, 1.3e-7, is gone)
    np.testing.assert_allclose(np.asarray(new.tracers["q_v"]),
                               np.asarray(s.tracers["q_v"]), rtol=1e-12, atol=1e-16)


def test_unit_tracer_stays_one_over_20_days(setup):
    """The acceptance test: Held-Suarez T30L8, 20 days, a q = 1 tracer stays 1
    to <= 1e-12 everywhere (free-stream consistency with the dycore's own air
    change)."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid, sigma, cfg, _ = setup
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s = _wet_state(grid, sigma)._replace(tracers={"one": jnp.ones((48, 96, 8))})
    worst = 0.0
    for i in range(36 * 20):
        s = m.step(s, 2400.0, physics_fn=held_suarez_forcing_spectral)
        if i % 36 == 35:
            worst = max(worst, float(np.abs(np.asarray(s.tracers["one"]) - 1).max()))
    assert worst <= 1e-12, worst


# --- physics coupling: level n, before the dynamics --------------------------
def _tend(s, grid, T=None, u=None, tracers=None, lnps=None):
    """Physics tendency of ``s``'s shape from grid heating [K/s], zonal wind
    acceleration [m/s2] and tracer rates."""
    from legoesm.grids.gaussian import vordiv_from_uv_3d
    zero = jax.tree.map(jnp.zeros_like, s)
    if T is not None:
        zero = zero._replace(T_hat=zero.T_hat.replace(data=sh_analysis_3d(grid, T)))
    if u is not None:
        vor, div = vordiv_from_uv_3d(grid, u, jnp.zeros_like(u))
        zero = zero._replace(vor_hat=zero.vor_hat.replace(data=vor),
                             div_hat=zero.div_hat.replace(data=div))
    if tracers is not None:
        zero = zero._replace(tracers=tracers)
    if lnps is not None:
        zero = zero._replace(lnps_hat=zero.lnps_hat.replace(data=sh_analysis(grid, lnps)))
    return zero


def _layer_sum(grid, sigma, s, field, ps=None):
    ps = jnp.exp(sh_synthesis(grid, s.lnps_hat.data)) if ps is None else ps
    return np.asarray(jnp.sum(grid.grid_area[..., None] * ps[..., None]
                              * jnp.asarray(sigma.dsigma) * field, axis=(0, 1)))


def _moving_state(grid, sigma):
    """Winds and a surface-pressure wave: p_s changes by ~hPa per step."""
    s = sp.speedy_rest_state(grid, sigma)
    lat, lon = grid.lat2d, grid.lon2d
    wave = 0.02 * jnp.cos(lat) ** 4 * jnp.cos(3 * lon)
    vor = 4e-5 * jnp.sin(lat) + 2e-5 * jnp.cos(lat) ** 4 * jnp.cos(4 * lon)
    return s._replace(
        lnps_hat=s.lnps_hat.replace(data=s.lnps_hat.data + sh_analysis(grid, wave)),
        vor_hat=s.vor_hat.replace(data=sh_analysis_3d(grid, vor[..., None] * jnp.ones(8))))


@pytest.mark.parametrize("air_source", [False, True])
def test_physics_heat_and_momentum_reach_the_state(setup, air_source):
    """Startup and leapfrog, without and with a physics air source: every layer
    of the level the dynamics start from gains ``dt int p_s(n) dT/dt`` of heat
    to round-off and the angular-momentum impulse to the spectral truncation
    (the increments at p_s(n) + source; the source's own air is not part of
    them)."""
    from legoesm.grids.gaussian import sh_synthesis_3d
    grid, sigma, _, _ = setup
    cfg = sp.SpeedyDycoreConfig(rob=0.2)
    ops = sp.speedy_operators(grid, sigma, cfg)
    s, dt = _moving_state(grid, sigma), 900.0
    lat, lon = grid.lat2d[..., None], grid.lon2d[..., None]
    k = jnp.arange(1.0, 9.0)
    heat = 5e-5 * jnp.cos(lat) ** 2 * (1 + jnp.cos(3 * lon - 0.2 * k)) * k / 8
    acc = 1e-4 * jnp.cos(lat) ** 3 * (1 + jnp.cos(3 * lon - 0.2 * k))
    src = 1e-6 * (1 + jnp.cos(grid.lat2d) ** 2 * jnp.cos(3 * grid.lon2d)) if air_source else None
    ph = _tend(s, grid, heat, acc, lnps=src)
    heat_b = sh_synthesis_3d(grid, ph.T_hat.data)
    acc_b = sp._grid_winds(ph, grid)[0]
    arm = jnp.cos(lat)

    def check(new, seen):
        moved = np.abs(np.asarray(new.lnps_hat.data - seen.lnps_hat.data)).max()
        assert moved > 1e-4 if air_source else moved < 1e-12
        ps0 = jnp.exp(sh_synthesis(grid, seen.lnps_hat.data))
        dT = sh_synthesis_3d(grid, new.T_hat.data - seen.T_hat.data)
        du = sp._grid_winds(new, grid)[0] - sp._grid_winds(seen, grid)[0]
        out = []
        for got, rate in ((dT, heat_b), (du * arm, acc_b * arm)):
            want = dt * _layer_sum(grid, sigma, None, rate, ps0)
            unscaled = dt * _layer_sum(grid, sigma, new, rate)
            out.append((np.max(np.abs(_layer_sum(grid, sigma, new, got) / want - 1)),
                        np.max(np.abs(unscaled / want - 1))))
        print("COUPLING_RESIDUAL (scaled, unscaled) heat, momentum", out)
        (h, h0), (m, m0) = out
        assert h < 1e-11
        if air_source:                          # a mismatch is there to close
            assert h0 > 1e-6
            assert m < 1e-2 * m0 and m0 > 1e-6
        else:
            assert m < 1e-9

    check(sp.speedy_startup(s, grid, sigma, ops, cfg, dt, physics_tend=ph).prev, s)
    c = sp.speedy_startup(s, grid, sigma, ops, cfg, dt)
    _, curr, _, _ = sp._physics_first(ph, c.prev, c.curr, sp._quadrature_mass(
        c.curr.lnps_hat.data, grid), grid, ops, cfg, dt)
    check(curr, c.curr)


@pytest.mark.parametrize("rob", [0.05, 0.2])
@pytest.mark.parametrize("flip", [0.0, 1.0])
def test_time_filter_does_not_remove_physics_heating(setup, rob, flip):
    """Uniform heating of a rest state, steady or alternating every step: all
    of it is in the state after 12 steps (the coupling inside the leapfrog
    lost 1-4 % steady, 11-27 % alternating)."""
    from legoesm.grids.gaussian import sh_synthesis_3d
    grid, sigma, _, _ = setup
    cfg = sp.SpeedyDycoreConfig(rob=rob)
    ops = sp.speedy_operators(grid, sigma, cfg)
    s, dt, one = sp.speedy_rest_state(grid, sigma), 900.0, jnp.ones((48, 96, 8))
    base = sp.speedy_startup(s, grid, sigma, ops, cfg, dt)
    c, want = None, 0.0
    for i in range(12):
        rate = 2e-5 * (1 + flip * (-1) ** i)
        want += dt * rate
        ph = _tend(s, grid, rate * one)
        c = (sp.speedy_startup(s, grid, sigma, ops, cfg, dt, physics_tend=ph) if c is None
             else sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, dt, physics_tend=ph))
        if i:
            base = sp.speedy_leapfrog_step(base, grid, sigma, ops, cfg, dt)
    got = _layer_sum(grid, sigma, c.curr, sh_synthesis_3d(grid, c.curr.T_hat.data))
    ref = _layer_sum(grid, sigma, base.curr, sh_synthesis_3d(grid, base.curr.T_hat.data))
    np.testing.assert_allclose((got - ref) / _layer_sum(grid, sigma, s, one), want, rtol=1e-8)


@pytest.mark.parametrize("kdt", [0.5, 1.5, 2.5])
def test_damping_is_forward_euler_and_stable_below_two(setup, kdt):
    """dT/dt = -k (T - T0) through the callback path: the anomaly is multiplied
    by 1 - k dt each step, so it decays only for k dt < 2."""
    from legoesm.grids.gaussian import sh_synthesis_3d
    grid, sigma, _, _ = setup
    cfg = sp.SpeedyDycoreConfig(rob=0.2, orographic_T_diffusion_correction=False)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    rest, dt, n = sp.speedy_rest_state(grid, sigma), 900.0, 6
    warm = rest._replace(T_hat=rest.T_hat.replace(
        data=rest.T_hat.data.at[0].add(1e-3 * math.sqrt(4 * math.pi))))

    def physics(st, g, sg):
        z = jax.tree.map(jnp.zeros_like, st)
        return z._replace(T_hat=z.T_hat.replace(
            data=-kdt / dt * (st.T_hat.data - rest.T_hat.data)))
    c = m.integrate_carry(warm, n, dt, physics)
    ref = m.integrate_carry(rest, n, dt)
    a = sh_synthesis_3d(grid, c.curr.T_hat.data - ref.curr.T_hat.data)
    got = _layer_sum(grid, sigma, rest, a) / _layer_sum(grid, sigma, rest, jnp.ones((48, 96, 8)))
    np.testing.assert_allclose(got, 1e-3 * (1 - kdt) ** n, rtol=1e-3)
    assert np.all((np.abs(got) < 1e-3) == (kdt < 2))


@pytest.mark.parametrize("stateful", [False, True])
def test_a_sink_bounded_by_the_state_it_saw_never_overdraws(setup, stateful):
    """Physics removes 90 % of the q_c it sees, every step, through step():
    evaluated at level n this can never exceed the water present (at n-1 it
    asked for 0.9 of the PREVIOUS, ten times larger, amount and was refused)."""
    grid, sigma, cfg, _ = setup
    s0 = sp.speedy_rest_state(grid, sigma)
    s0 = s0._replace(tracers={"q_v": 1e-3 * jnp.ones((48, 96, 8)),
                              "q_c": 1e-4 * jnp.ones((48, 96, 8))})
    dt, m = 900.0, sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)

    def rain(st):
        q = st.tracers["q_c"]
        return _tend(st, grid)._replace(tracers={"q_v": jnp.zeros_like(q), "q_c": -0.9 * q / dt})
    if stateful:
        class PS(NamedTuple):
            dyn_tendency_T: object = None
            dyn_tendency_qv: object = None

        def phys(st, g, sg, phys_state=None, forcing=None):
            return rain(st), phys_state
        kw = {"phys_state": PS()}
    else:
        def phys(st, g, sg):
            return rain(st)
        kw = {}
    s = s0
    for i in range(4):
        s = m.step(s, dt, physics_fn=phys, **kw)
        q = np.asarray(s.tracers["q_c"])
        assert q.min() >= 0.0
        np.testing.assert_allclose(q, 1e-4 * 0.1 ** (i + 1), rtol=2e-3)
    assert float(m.carry.tracer_sink_deficit) == 0.0


def test_physics_coupling_gradient_matches_finite_differences(setup):
    """d(new-level temperature, global-mean heat and wind) / d(heating,
    acceleration, air-source amplitude)."""
    from jax.test_util import check_grads
    grid, sigma, _, _ = setup
    cfg = sp.SpeedyDycoreConfig(rob=0.2)
    ops = sp.speedy_operators(grid, sigma, cfg)
    s = _moving_state(grid, sigma)
    lat = grid.lat2d[..., None] * jnp.ones(8)
    c = sp.speedy_startup(s, grid, sigma, ops, cfg, 900.0)

    def f(a):
        ph = _tend(s, grid, a[0] * 1e-4 * jnp.cos(lat), a[1] * 1e-3 * jnp.cos(lat) ** 2,
                   lnps=a[2] * 1e-5 * jnp.cos(grid.lat2d) ** 2)
        x = sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, 900.0, physics_tend=ph).curr
        return (jnp.sum(jnp.abs(x.T_hat.data[1:]) ** 2)
                + jnp.sum(jnp.abs(x.T_hat.data[0] - c.curr.T_hat.data[0]) ** 2) + 1e10 * jnp.sum(jnp.abs(x.vor_hat.data) ** 2))
    a = jnp.array([1.0, 1.0, 1.0])
    check_grads(f, (a,), order=1, modes=("fwd", "rev"), rtol=1e-5)
    assert bool(jnp.all(jnp.abs(jax.grad(f)(a)) > 0))
