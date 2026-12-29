"""Unit tests of gaussian_fv_transport (consistent, conservative, positive
tracer transport on the Gaussian cells), fp64."""
from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.gcm import gaussian_fv_transport as fv  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402


@pytest.fixture(scope="module")
def case():
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    m = fv.gaussian_fv_metrics(grid)
    rng = np.random.default_rng(0)
    lat = np.asarray(grid.lat2d)[..., None]
    lon = np.asarray(grid.lon2d)[..., None]
    u = jnp.asarray(30 * np.cos(lat) + 5 * np.sin(2 * lon) * np.ones((1, 1, 8)))
    v = jnp.asarray(4 * np.sin(lon) * np.cos(lat) * np.ones((1, 1, 8)))
    ps0 = jnp.asarray(1e5 + 500 * np.cos(lat[..., 0]) * np.sin(lon[..., 0]))
    ps1 = ps0 + jnp.asarray(rng.standard_normal(ps0.shape) * 0.5)   # any air change
    return grid, sigma, m, u, v, ps0, ps1


def _fluxes(m, u, v, ps0, ps1, ds, dt, S=None):
    uf, vf = fv.face_winds(u, v)
    psm = 0.5 * (ps0 + ps1)
    ps_u = 0.5 * (psm + jnp.roll(psm, 1, axis=1))
    ps_v = jnp.concatenate([psm[:1], 0.5 * (psm[1:] + psm[:-1]), psm[-1:]], axis=0)
    A = (ps1 - ps0)[..., None] * ds / dt
    return fv.consistent_air_fluxes(m, uf, vf, ps_u, ps_v, ds, A, S), A


def test_cell_areas_are_gaussian_quadrature(case):
    grid, _, m, *_ = case
    np.testing.assert_allclose(np.asarray(m.area)[:, None] * np.ones((1, grid.n_lon)),
                               np.asarray(grid.grid_area), rtol=1e-13)


def test_poisson_is_exact(case):
    grid, _, m, *_ = case
    rng = np.random.default_rng(1)
    r = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon)))
    w2 = m.area[:, None] * jnp.ones_like(r)
    r = r - jnp.sum(w2 * r) / jnp.sum(w2)
    chi = fv.poisson_solve(r, m)
    gu, gv = fv._grad_transport(chi, m)
    got = fv._div(gu, gv, m)
    np.testing.assert_allclose(np.asarray(got), np.asarray(r), atol=1e-12 * float(jnp.abs(r).max()))


def test_air_fluxes_reproduce_the_dycore_change(case):
    """Layer continuity: -div H - delta G == A to round-off; surface outflow =
    the area-mean column residual (the air the dycore lost)."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    air, A = _fluxes(m, u, v, ps0, ps1, ds, 2400.0)
    rate = -fv._div(air.hu, air.hv, m) - (air.g[..., 1:] - air.g[..., :-1])
    np.testing.assert_allclose(np.asarray(rate), np.asarray(A),
                               atol=1e-11 * float(jnp.abs(A).max()))
    np.testing.assert_allclose(np.asarray(air.g[..., -1]), float(air.rbar), atol=1e-13)
    np.testing.assert_array_equal(np.asarray(air.g[..., 0]), 0.0)


def test_surface_outflow_is_uniform_when_dsigma_sums_below_one(case):
    """SPEEDY L7 tops out at sigma = 0.02 (sum dsigma = 0.98): the column
    correction must still remove all of r - rbar, so the surface outflow is
    the uniform rbar, as at L8."""
    grid, _, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sp.speedy_sigma_coordinate(7).dsigma)
    assert abs(float(jnp.sum(ds)) - 0.98) < 1e-12
    air, A = _fluxes(m, u[..., :7], v[..., :7], ps0, ps1, ds, 2400.0)
    rate = -fv._div(air.hu, air.hv, m) - (air.g[..., 1:] - air.g[..., :-1])
    np.testing.assert_allclose(np.asarray(rate), np.asarray(A),
                               atol=1e-11 * float(jnp.abs(A).max()))
    # measured 4.4e-13 (7.7e-2 without the ds / sum(ds) weights)
    np.testing.assert_allclose(np.asarray(air.g[..., -1]), float(air.rbar), atol=1e-12)


@pytest.mark.parametrize("width", [0.05, 0.0])
def test_unit_tracer_exact_positivity_conservation(case, width):
    """q = 1 stays 1 bitwise-close; a sharp tracer stays in [0, 1]-positive and
    its mass changes only by the surface air outflow x its bottom value."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    air, _ = _fluxes(m, u, v, ps0, ps1, ds, dt)
    Pi0 = ps0[..., None] * ds
    Pi1 = ps1[..., None] * ds
    lat = np.asarray(grid.lat2d)[..., None]
    blob = jnp.asarray((np.abs(np.degrees(lat) - 40) < 10) * np.ones((1, 1, 8)), float)
    W = {"one": Pi0, "blob": Pi0 * blob}
    W1, _ = fv.transport_step(W, Pi0, air, m, sigma, dt, 4, width)
    np.testing.assert_allclose(np.asarray(W1["one"] / Pi1), 1.0, rtol=0, atol=1e-13)
    assert float(jnp.min(W1["blob"])) >= 0.0
    area = m.area[:, None, None]
    tot0 = float(jnp.sum(W["blob"] * area))
    tot1 = float(jnp.sum(W1["blob"] * area))
    assert abs(tot1 - tot0) <= 1e-12 * tot0 + abs(float(air.rbar)) * dt * float(
        jnp.sum(area[..., 0] * jnp.ones_like(ps0))) * 1.01
    assert float(jnp.max(jnp.abs(W1["blob"] - W["blob"]))) > 0


def test_limiter_keeps_positivity_at_large_courant(case):
    """With one sub-step the polar cells export more air than they hold: the
    positive-definite limiter keeps the tracer mass non-negative (hard and
    smooth), conservatively."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 4 * 2400.0
    air, _ = _fluxes(m, 3 * u, 3 * v, ps0, ps1, ds, dt)
    Pi0 = ps0[..., None] * ds
    assert float(fv.max_air_outflow_fraction(Pi0, air, m, dt, 1)) > 1.0
    rng = np.random.default_rng(4)
    q = jnp.asarray(rng.random(Pi0.shape) ** 8)
    for width in (0.05, 0.0):
        W1, _ = fv.transport_step({"q": Pi0 * q}, Pi0, air, m, sigma, dt, 1, width)
        # non-negative to round-off (a fully drained cell: W - s*out*dt with
        # s*out*dt == W in exact arithmetic)
        assert float(jnp.min(W1["q"])) >= -1e-14 * float(jnp.max(W1["q"]))
        # interior conservation: the only boundary flux is the surface one
        area = m.area[:, None, None]
        tot0 = float(jnp.sum(Pi0 * q * area))
        assert abs(float(jnp.sum(W1["q"] * area)) - tot0) < 1e-6 * tot0


@pytest.mark.parametrize("n_sub,scale", [(4, 1.0), (1, 3.0)])
def test_tracer_mass_exact_when_the_air_is_conserved(case, n_sub, scale):
    """With no global air error (rbar = 0) nothing crosses the surface, so a
    structured tracer's mass is conserved to round-off: also when the
    positive-definite limiter binds (one sub-step, 3x wind, 4x step), both widths."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0 * (4 if scale > 1 else 1)
    a2 = m.area[:, None] * jnp.ones_like(ps0)
    ps1 = ps1 - jnp.sum(a2 * (ps1 - ps0)) / jnp.sum(a2)   # global air conserved
    air, A = _fluxes(m, scale * u, scale * v, ps0, ps1, ds, dt)
    assert abs(float(air.rbar)) < 1e-10 * float(jnp.max(jnp.abs(A)))
    Pi0 = ps0[..., None] * ds
    q = jnp.asarray(np.random.default_rng(4).random(Pi0.shape) ** 8)
    area = m.area[:, None, None]
    tot0 = float(jnp.sum(Pi0 * q * area))
    if scale > 1:      # the limiter must actually bind in this case
        assert float(fv.max_air_outflow_fraction(Pi0, air, m, dt, n_sub)) > 1.0
    for width in (0.05, 0.0):
        W1, _ = fv.transport_step({"q": Pi0 * q}, Pi0, air, m, sigma, dt, n_sub, width)
        assert abs(float(jnp.sum(W1["q"] * area)) - tot0) < 1e-12 * tot0
        assert float(jnp.min(W1["q"])) >= -1e-14 * float(jnp.max(W1["q"]))


def test_transport_is_differentiable(case):
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    air, _ = _fluxes(m, u, v, ps0, ps1, ds, dt)
    Pi0 = ps0[..., None] * ds
    lat = np.asarray(grid.lat2d)[..., None]
    shape = jnp.asarray(np.exp(-((np.degrees(lat) - 40) / 10) ** 2) * np.ones((1, 1, 8)))

    def loss(a):
        W1, _ = fv.transport_step({"q": Pi0 * (0.1 + a * shape)}, Pi0, air, m, sigma,
                               dt, 2, 0.05)
        return jnp.sum(W1["q"][20:30, 10:20, 4] ** 2)
    g = float(jax.grad(loss)(0.5))
    fd = float((loss(0.5 + 1e-5) - loss(0.5 - 1e-5)) / 2e-5)
    assert np.isfinite(g) and g != 0
    np.testing.assert_allclose(g, fd, rtol=1e-5)


@pytest.mark.parametrize("scale", [1e-3, 1e-200, 1e-290])
def test_active_limiter_gradient_survives_vanishing_tracer(case, scale):
    """The limiter divides by the cell's export; its derivative holds
    1/out**2, which underflows for the ~1e-200 Pa cloud tracers of a real
    state and made every upstream gradient NaN."""
    _, sigma, m, u, v, ps0, _ = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 1800.0
    air, _ = _fluxes(m, 12 * u, 12 * v, ps0, ps0, ds, dt)
    Pi0 = ps0[..., None] * ds
    W = scale * Pi0
    w = jnp.asarray(np.random.default_rng(0).normal(size=W.shape))

    fu, fv_, fw = fv._tracer_face_fluxes(W / Pi0, air, sigma, m)
    assert bool(jnp.any(W < fv._outflow(fu, fv_, fw, m) * dt))  # limiter binds

    def loss(x):
        return jnp.sum(w * fv.transport_step({"q": x}, Pi0, air, m, sigma, dt, 1, 0.05)[0]["q"])
    g = jax.jit(jax.grad(loss))(W)
    assert bool(jnp.all(jnp.isfinite(g)))
    h = 1e-6
    fd = (loss(W * (1 + h)) - loss(W * (1 - h))) / (2 * h)
    np.testing.assert_allclose(float(jnp.sum(g * W)), float(fd), rtol=1e-5)


def test_required_substeps_matches_the_outflow_bound(case):
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    air, _ = _fluxes(m, u, v, ps0, ps1, ds, dt)
    Pi0, Pi1 = ps0[..., None] * ds, ps1[..., None] * ds
    n = int(fv.required_substeps(Pi0, Pi1, air, m, dt, 0.05))
    assert float(fv.max_air_outflow_fraction(jnp.minimum(Pi0, Pi1), air, m, dt, n)) \
        * (1 + 0.025) <= 1.0
    if n > 1:
        assert float(fv.max_air_outflow_fraction(jnp.minimum(Pi0, Pi1), air, m, dt,
                                                 n - 1)) * (1 + 0.025) > 1.0


def test_default_substeps_keep_a_uniform_tracer_at_the_t63_polar_need(case):
    """Zonal wind scaled to need 16 sub-steps, the largest count measured at
    T63 L32, 900 s with CAM6 physics (8 dates x 120 h): the default keeps
    q = 1, the former 8 did not."""
    grid, sigma, m, u, _, ps0, _ = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 900.0
    Pi0 = ps0[..., None] * ds

    def fluxes(scale):
        return _fluxes(m, scale * u, 0.0 * u, ps0, ps0, ds, dt)[0]
    per_unit = float(fv.max_air_outflow_fraction(Pi0, fluxes(1.0), m, dt, 1)) * 1.025
    air = fluxes(15.5 / per_unit)
    assert int(fv.required_substeps(Pi0, Pi0, air, m, dt, 0.05)) == 16

    def error(n):
        W, _ = fv.transport_step({"one": Pi0}, Pi0, air, m, sigma, dt, n, 0.05)
        return float(jnp.max(jnp.abs(W["one"] / Pi0 - 1.0)))
    assert error(sp.SpeedyDycoreConfig().tracer_substeps) < 1e-12
    assert error(8) > 1e-3


@pytest.fixture(scope="module")
def polar_jet(case):
    """100 m/s zonal wind up to the pole at T30, 1800 s: the single polar cells
    export 9 times their air per step, the merged ones less than their own."""
    grid, sigma, _, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    single, merged = (fv.gaussian_fv_metrics(grid, w) for w in (0.0, 0.5))
    wind = 100.0 * jnp.ones_like(u) + 5.0 * jnp.sin(2 * jnp.asarray(grid.lon2d))[..., None]
    air, _ = _fluxes(single, wind, v, ps0, ps1, ds, 1800.0)
    return grid, sigma, single, merged, air, ps0[..., None] * ds, ps1[..., None] * ds


def test_merged_cells_are_wide_enough_and_no_wider(polar_jet):
    grid, _, _, m, *_ = polar_jet
    r = np.asarray(m.merged.size)
    dx = np.cos(np.asarray(grid.lat)) * 2 * np.pi / grid.n_lon
    least = 0.5 * np.pi / grid.n_lat
    assert (r * dx >= least).all() and ((r == 1) | (r * dx / 2 < least)).all()
    assert r[0] == r[-1] == 16 and (r[np.abs(np.degrees(np.asarray(grid.lat))) < 55] == 1).all()
    x = np.random.default_rng(0).random((grid.n_lat, grid.n_lon, 2))
    got = np.asarray(fv._cell_mean(jnp.asarray(x), m))
    for j, n in enumerate(r):
        np.testing.assert_allclose(
            got[j], np.repeat(x[j].reshape(-1, n, 2).mean(1), n, axis=0), rtol=1e-14)
    assert fv.gaussian_fv_metrics(grid).merged is None
    for bad in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="narrowest"):
            fv.merged_cells(grid, bad)


def test_merged_cells_need_few_substeps_and_keep_the_invariants(polar_jet):
    """Uniform tracer uniform, tracer mass gained only by what crosses the
    surface, nothing negative, one mixing ratio per merged cell, in 2 sub-steps
    instead of 10; mass and sign also where the limiter binds."""
    grid, sigma, single, m, air, Pi0, Pi1 = polar_jet
    dt, width = 1800.0, 0.05
    assert int(fv.required_substeps(Pi0, Pi1, air, single, dt, width)) >= 9
    n = int(fv.required_substeps(Pi0, Pi1, air, m, dt, width))
    assert n <= 2
    q = jnp.asarray(np.random.default_rng(4).random(Pi0.shape) ** 8)
    area = m.area[:, None, None]
    for sub, scale in ((n, 1.0), (1, 4.0)):
        fast = air._replace(hu=scale * air.hu, hv=scale * air.hv,
                            g=scale * air.g)
        if scale > 1:       # some merged cell exports more than it holds
            assert float(fv.max_air_outflow_fraction(Pi0, fast, m, dt, sub)) > 1.0
        W1, R = fv.transport_step({"one": Pi0, "q": Pi0 * q}, Pi0, fast, m, sigma, dt, sub, width)
        total = float(jnp.sum(Pi0 * q * area))
        left = float(jnp.sum(R["q"] * area[..., 0]))
        assert abs(left) > 1e-9 * total          # the surface reservoir takes part
        assert abs(float(jnp.sum(W1["q"] * area)) + left - total) < 1e-13 * total
        assert float(jnp.min(W1["q"])) >= -1e-14 * float(jnp.max(W1["q"]))
        Pi1 = Pi0 + scale * (Pi1 - Pi0)
        if scale == 1:
            np.testing.assert_allclose(np.asarray(W1["one"] / Pi1), 1.0, rtol=0, atol=1e-12)
        q1 = W1["q"] / Pi1
        np.testing.assert_allclose(np.asarray(fv._cell_mean(q1, m)), np.asarray(q1), rtol=1e-12)
    # the single cells lose the uniform tracer with as few sub-steps
    W1, _ = fv.transport_step({"one": Pi0}, Pi0, air, single, sigma, dt, n, width)
    assert float(jnp.max(jnp.abs(W1["one"] / polar_jet[-1] - 1.0))) > 1e-2


def test_merged_transport_rate_is_the_step_in_the_limit(polar_jet):
    """``transport_rate`` is the change of a merged step for a short step."""
    grid, sigma, _, m, air, Pi0, _ = polar_jet
    lat, lon = (np.asarray(x)[..., None] for x in (grid.lat2d, grid.lon2d))
    q = fv._cell_mean(jnp.asarray((2 + np.cos(lat) * np.sin(lon)) * np.ones(8)), m)
    Pi0 = Pi0 * (1.0 + 0.3 * jnp.asarray(np.cos(12 * lon)))     # air uneven inside a cell
    h = 1e-2
    W1, _ = fv.transport_step({"q": Pi0 * q}, Pi0, air, m, sigma, h, 1, 0.05)
    want = np.asarray((W1["q"] - Pi0 * q) / h)
    rate = fv.transport_rate(q, Pi0, air, m, sigma)
    np.testing.assert_allclose(np.asarray(rate), want, rtol=0, atol=1e-5 * np.abs(want).max())
    # dq/dt as the physics gets it: one number per merged cell
    A = -fv._div(air.hu, air.hv, m) - (air.g[..., 1:] - air.g[..., :-1])
    dq = (rate - q * A) / Pi0
    np.testing.assert_allclose(np.asarray(fv._cell_mean(dq, m)), np.asarray(dq),
                               rtol=0, atol=1e-12 * float(jnp.abs(dq).max()))


def test_merged_transport_gradient(polar_jet):
    _, sigma, _, m, air, Pi0, _ = polar_jet
    r = np.random.default_rng(1)
    q, w, d = (jnp.asarray(x) for x in (0.5 + r.random(Pi0.shape), *r.normal(size=(2, *Pi0.shape))))

    def loss(a):
        W1, _ = fv.transport_step({"q": Pi0 * (q + a * d)}, Pi0, air, m, sigma, 1800.0, 2, 0.05)
        return jnp.sum(w * W1["q"])
    g = float(jax.jit(jax.grad(loss))(0.0))
    fd = float((loss(1e-6) - loss(-1e-6)) / 2e-6)
    assert np.isfinite(g) and g != 0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


@pytest.mark.parametrize("width", [-1.0, float("nan"), float("inf")])
def test_transport_step_refuses_bad_limiter_width(case, width):
    """The shared entry point refuses a width that would switch off the donor
    scaling (codex round 7)."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    air, _ = _fluxes(m, u, v, ps0, ps1, ds, 2400.0)
    Pi0 = ps0[..., None] * ds
    with pytest.raises(ValueError, match="width"):
        fv.transport_step({"q": Pi0}, Pi0, air, m, sigma, 2400.0, 1, width)
