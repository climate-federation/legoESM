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
    W1, _, _ = fv.transport_step(W, Pi0, air, m, sigma, dt, 4, width)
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
        W1, _, _ = fv.transport_step({"q": Pi0 * q}, Pi0, air, m, sigma, dt, 1, width)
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
        W1, _, _ = fv.transport_step({"q": Pi0 * q}, Pi0, air, m, sigma, dt, n_sub, width)
        assert abs(float(jnp.sum(W1["q"] * area)) - tot0) < 1e-12 * tot0
        assert float(jnp.min(W1["q"])) >= -1e-14 * float(jnp.max(W1["q"]))


def test_sources_add_exactly(case):
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    air, _ = _fluxes(m, 0 * u, 0 * v, ps0, ps0, ds, dt)
    Pi0 = ps0[..., None] * ds
    src = 1e-6 * Pi0 / dt
    W1, _, _ = fv.transport_step({"q": 0.5 * Pi0}, Pi0, air, m, sigma, dt, 2, 0.05,
                           source={"q": src})
    np.testing.assert_allclose(np.asarray(W1["q"]), np.asarray(0.5 * Pi0 + dt * src),
                               rtol=1e-14)


def test_transport_is_differentiable(case):
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    air, _ = _fluxes(m, u, v, ps0, ps1, ds, dt)
    Pi0 = ps0[..., None] * ds
    lat = np.asarray(grid.lat2d)[..., None]
    shape = jnp.asarray(np.exp(-((np.degrees(lat) - 40) / 10) ** 2) * np.ones((1, 1, 8)))

    def loss(a):
        W1, _, _ = fv.transport_step({"q": Pi0 * (0.1 + a * shape)}, Pi0, air, m, sigma,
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

    fu, fv_, fw = fv._tracer_face_fluxes(W / Pi0, air, sigma)
    assert bool(jnp.any(W < fv._outflow(fu, fv_, fw, m) * dt))  # limiter binds

    def loss(x):
        return jnp.sum(w * fv.transport_step({"q": x}, Pi0, air, m, sigma, dt, 1, 0.05)[0]["q"])
    g = jax.jit(jax.grad(loss))(W)
    assert bool(jnp.all(jnp.isfinite(g)))
    h = 1e-6
    fd = (loss(W * (1 + h)) - loss(W * (1 - h))) / (2 * h)
    np.testing.assert_allclose(float(jnp.sum(g * W)), float(fd), rtol=1e-5)


def test_physics_sink_is_reserved_from_the_donor_budget(case):
    """A cell exporting most of its tracer AND losing a physics sink that fits
    in it stays non-negative (the sink is reserved before the limiter)."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 4 * 2400.0
    air, _ = _fluxes(m, 3 * u, 3 * v, ps0, ps1, ds, dt)
    Pi0 = ps0[..., None] * ds
    W = {"q": 1e-3 * Pi0}
    sink = -0.9 * W["q"] / dt          # removes 90 % over the step
    W1, _, _ = fv.transport_step(W, Pi0, air, m, sigma, dt, 1, 0.05, source={"q": sink})
    assert float(jnp.min(W1["q"])) >= -1e-14 * float(jnp.max(W1["q"]))


def test_surface_reservoir_closes_with_sources_and_a_binding_limiter(case):
    """d(sum W) = sum(sources) dt - sum(R) to round-off with a nonzero global
    air error, a binding limiter (one sub-step, 3x wind), a physics sink that
    is infeasible in half the cells, and a local-composition air sink."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 4 * 2400.0
    Pi0 = ps0[..., None] * ds
    Sc = -1e-6 * Pi0 / dt
    air, _ = _fluxes(m, 3 * u, 3 * v, ps0, ps1, ds, dt, S=Sc)
    assert abs(float(air.rbar)) > 0.0
    assert float(fv.max_air_outflow_fraction(Pi0, air, m, dt, 1)) > 1.0
    q = jnp.asarray(np.random.default_rng(5).random(Pi0.shape) ** 4)
    W0 = Pi0 * q
    lon = np.asarray(grid.lon2d)[..., None] * np.ones((1, 1, 8))
    sink = jnp.asarray(np.where(lon < np.pi, -1.5, -0.2)) * W0 / dt
    W1, R, _ = fv.transport_step({"q": W0}, Pi0, air, m, sigma, dt, 1, 0.05,
                              source={"q": sink}, air_source=Sc,
                              composition_source=Sc)
    a = m.area[:, None]
    lhs = float(jnp.sum(jnp.sum(W1["q"] - W0, -1) * a))
    rhs = float(jnp.sum(jnp.sum((sink + q * Sc) * dt, -1) * a)
                - jnp.sum(R["q"] * a))
    assert abs(float(jnp.sum(R["q"] * a))) > 0.0
    assert abs(lhs - rhs) < 1e-13 * float(jnp.sum(jnp.sum(W0, -1) * a))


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
        W, _, _ = fv.transport_step({"one": Pi0}, Pi0, air, m, sigma, dt, n, 0.05)
        return float(jnp.max(jnp.abs(W["one"] / Pi0 - 1.0)))
    assert error(sp.SpeedyDycoreConfig().tracer_substeps) < 1e-12
    assert error(8) > 1e-3


def test_composition_sink_uses_the_current_mixing_ratio(case):
    """An explicit air sink of local composition removes tracer at the
    sub-step's own q: a cell holding no tracer loses none (no negative mass),
    and a uniform tracer stays uniform."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    Pi0 = ps0[..., None] * ds
    Sc = -1e-5 * Pi0 / dt                                   # air sink
    A = Sc                                                 # the air loses it
    ps_v = jnp.concatenate([ps0[:1], 0.5 * (ps0[1:] + ps0[:-1]), ps0[-1:]], axis=0)
    air = fv.consistent_air_fluxes(m, *fv.face_winds(0 * u, 0 * v), ps0, ps_v,
                                   ds, A, Sc)
    lat = np.asarray(grid.lat2d)[..., None]
    q = jnp.asarray((np.degrees(lat) > 0) * np.ones((1, 1, 8)), float)   # empty south
    W1, _, _ = fv.transport_step({"q": Pi0 * q, "one": Pi0}, Pi0, air, m, sigma, dt, 2,
                           0.05, air_source=Sc, composition_source=Sc)
    Pi1 = Pi0 + dt * Sc
    assert float(jnp.min(W1["q"])) >= 0.0
    np.testing.assert_allclose(np.asarray(W1["one"] / Pi1), 1.0, rtol=0, atol=1e-13)
    # the sink reads the SUB-STEP's q: a tracer source changes q in sub-step 1
    # and sub-step 2 removes at the updated ratio (hand reference, no winds)
    src = 1e-6 * Pi0 / dt
    W0 = 0.3 * Pi0
    W2, _, _ = fv.transport_step({"q": W0}, Pi0, air, m, sigma, dt, 2, 0.05,
                           source={"q": src}, air_source=Sc, composition_source=Sc)
    h = dt / 2
    Wa = W0 + h * (src + (W0 / Pi0) * Sc)
    Pa = Pi0 + h * Sc
    Wb = Wa + h * (src + (Wa / Pa) * Sc)
    np.testing.assert_allclose(np.asarray(W2["q"]), np.asarray(Wb), rtol=1e-13)
    frozen = Wa + h * (src + (W0 / Pi0) * Sc)
    assert float(jnp.max(jnp.abs(Wb - frozen))) > 1e-6 * float(jnp.max(jnp.abs(Wb - Wa)))


def test_infeasible_lagged_sink_is_reported(case):
    """A physics sink that fits the tracer mass at the START of the step but
    exceeds what is left after transport drained the cell (lagged physics) is
    an infeasible update: transport_step reports the deficit (> 0) instead of
    hiding it; a sink that fits throughout reports exactly 0."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 4 * 2400.0
    air, _ = _fluxes(m, 3 * u, 3 * v, ps0, ps1, ds, dt)
    Pi0 = ps0[..., None] * ds
    # one isolated cell (no inflow) exporting > 55 % of its air per sub-step
    frac = fv._outflow(air.hu, air.hv, air.g, m) * (dt / 2) / Pi0
    j, i, k = np.unravel_index(int(jnp.argmax(frac)), frac.shape)
    assert float(frac[j, i, k]) > 0.6
    W = {"q": jnp.zeros_like(Pi0).at[j, i, k].set(1e-3 * Pi0[j, i, k])}
    sink = -0.9 * W["q"] / dt          # fits W at the start (90 % over dt)
    W1, _, deficit = fv.transport_step(W, Pi0, air, m, sigma, dt, 2, 0.05,
                                    source={"q": sink})
    assert float(deficit) > 0.0
    assert float(jnp.min(W1["q"])) < 0.0      # what the deficit reports
    # the same sink with the flow off fits at every sub-step
    still, _ = _fluxes(m, 0 * u, 0 * v, ps0, ps0, ds, dt)
    W2, _, d2 = fv.transport_step(W, Pi0, still, m, sigma, dt, 2, 0.05,
                               source={"q": sink})
    assert float(d2) == 0.0 and float(jnp.min(W2["q"])) >= 0.0
    # a round-off-negative cell (left by the limiter) without a sink there is
    # not a sink deficit (seen in a 2-day SBM driver run: W = -3e-98 Pa)
    Wn = {"q": W["q"].at[0, 0, 0].set(-3e-98)}
    sink_n = sink.at[0, 0, 0].set(0.0)
    _, _, d3 = fv.transport_step(Wn, Pi0, still, m, sigma, dt, 2, 0.05,
                              source={"q": sink_n})
    assert float(d3) == 0.0


def test_exactly_draining_sink_is_not_a_deficit(case):
    """A sink that removes exactly the cell's mass (sink = W / dt) is feasible:
    the round-off of sink * dt (here +1.1e-16 Pa in binary64) is not reported
    as a deficit (review 2755)."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 2400.0
    still, _ = _fluxes(m, 0 * u, 0 * v, ps0, ps0, ds, dt)
    Pi0 = ps0[..., None] * ds
    # one sub-step: sink * dt exceeds W by 1.1e-16 Pa; eight sub-steps: the
    # inventory carries the round-off of seven updates (codex round 2)
    for w, n_sub in ((0.6460176991150443, 1), (42.823008849557525, 8),
                     (0.6460176991150443, 8)):
        W = jnp.zeros_like(Pi0).at[3, 4, 5].set(w)
        sink = -W / dt
        W1, _, d = fv.transport_step({"q": W}, Pi0, still, m, sigma, dt, n_sub,
                                     0.05, source={"q": sink})
        assert float(d) == 0.0, (w, n_sub, float(d))
        assert abs(float(W1["q"][3, 4, 5])) <= 1e-13 * w
    # a sink 1e-9 larger than the cell holds is still refused
    W = jnp.zeros_like(Pi0).at[3, 4, 5].set(42.823008849557525)
    _, _, d = fv.transport_step({"q": W}, Pi0, still, m, sigma, dt, 8, 0.05,
                                source={"q": -(1 + 1e-9) * W / dt})
    assert float(d) > 0.0


def test_fp32_sink_on_fp64_inventory_is_promoted(case):
    """An fp32 source on an fp64 inventory: the feasibility check and the
    reserved budget use the promoted source times dt, i.e. exactly what the
    update removes (codex round 4: sink * dts rounded in fp32 flagged an
    inventory equal to the applied removal)."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    dt = 300.0
    still, _ = _fluxes(m, 0 * u, 0 * v, ps0, ps0, ds, dt)
    Pi0 = ps0[..., None] * ds
    s32 = jnp.float32(0.01)
    w = float(jnp.float64(s32) * dt)              # what the update removes
    assert w != float(s32 * jnp.float32(dt))      # the fp32 product differs
    W = jnp.zeros_like(Pi0).at[3, 4, 5].set(w)
    sink = jnp.zeros(Pi0.shape, jnp.float32).at[3, 4, 5].set(-s32)
    W1, _, d = fv.transport_step({"q": W}, Pi0, still, m, sigma, dt, 1, 0.05,
                                 source={"q": sink})
    assert float(d) == 0.0
    assert abs(float(W1["q"][3, 4, 5])) <= 1e-15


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


def test_nan_passive_tracer_reports_nan_deficit(case):
    """A NaN in a passive tracer with no source makes the deficit NaN, so
    step() refuses it (codex round 8)."""
    grid, sigma, m, u, v, ps0, ps1 = case
    ds = jnp.asarray(sigma.dsigma)
    air, _ = _fluxes(m, u, v, ps0, ps1, ds, 2400.0)
    Pi0 = ps0[..., None] * ds
    _, _, d0 = fv.transport_step({"q": Pi0}, Pi0, air, m, sigma, 2400.0, 1, 0.05)
    assert float(d0) == 0.0
    _, _, d = fv.transport_step({"q": Pi0.at[1, 2, 3].set(jnp.nan)}, Pi0, air, m,
                                sigma, 2400.0, 1, 0.05)
    assert np.isnan(float(d))
