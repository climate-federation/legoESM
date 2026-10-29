"""Flux-form, positive-definite Zalesak FCT tracer transport on the MPAS mesh.

Direct tests of ``tracer_transport_mpas.fct_pd_tracer_tendency`` (and its
helpers / validation) and of its two callers: the standalone prescribed-wind
``TracerTransportMPASModel`` and the hybrid MPAS dycore
(``horizontal_tracer_advection="fct_pd"``).

RULE 5 triple for the smooth limiter switch:
  * hard limit (``sharpness = inf``) == an independent numpy Zalesak (loops
    over edges, divergence by scatter through ``cellsOnEdge``), rtol 1e-12;
  * smooth default (k = 8): the recorded per-case gap to the hard limit;
  * ``check_grads`` (order 1, fwd + rev, fp64) through the active limiter.
"""
from __future__ import annotations

import pathlib

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.dynamics.gcm import tracer_transport_mpas as T
from legoesm.core.operators_voronoi import cell_to_edge_avg_3d, divergence_cell_3d
from legoesm.grids.vertical import (
    compute_mass_flux_from_cumsum,
    create_hybrid_coordinate,
    dp_from_hybrid,
    vertical_advection_hybrid_van_leer_face_flux,
)

INF = float("inf")
K_DEFAULT = T.TracerTransportMPASConfig().fct_limiter_sharpness
TAU = 3600.0
NLEV = 6
_A_HALF = np.array([0.002, 0.03, 0.08, 0.1, 0.06, 0.02, 0.0])
_B_HALF = np.array([0.0, 0.0, 0.05, 0.25, 0.55, 0.8, 1.0])


@pytest.fixture(scope="module", autouse=True)
def fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    saved = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(saved)


@pytest.fixture(scope="module")
def mesh(fp64_policy):
    from legoesm.grids.voronoi import create_voronoi_mesh
    return create_voronoi_mesh(2, lloyd_iterations=5)


@pytest.fixture(scope="module")
def coord(fp64_policy):
    return create_hybrid_coordinate(NLEV, _A_HALF, _B_HALF, dtype=jnp.float64)


def _case(mesh, coord, seed):
    """Continuity-consistent hybrid state: random p_s and winds, the mass
    fluxes built the way the dycore builds them, and a strictly positive
    tracer with 100x contrasts (the limiter is active in ~20 % of cells)."""
    rng = np.random.default_rng(seed)
    ps = jnp.asarray(1.0e5 + 2.0e3 * rng.standard_normal(mesh.nCells))
    dp = dp_from_hybrid(coord, ps)
    u = jnp.asarray(30.0 * rng.standard_normal((mesh.nEdges, NLEV)))
    M = u * cell_to_edge_avg_3d(dp, mesh)
    cs = jnp.cumsum(divergence_cell_3d(M, mesh), axis=-1)
    mdot = compute_mass_flux_from_cumsum(cs, cs[..., -1:], coord)
    q = jnp.asarray(0.01 + rng.random((mesh.nCells, NLEV, 2)) ** 4)
    return q, dp, M, mdot, ps


def _g_high(q, mdot, ps, coord):
    return jax.vmap(lambda qk: vertical_advection_hybrid_van_leer_face_flux(
        qk, mdot, ps, coord), in_axes=-1, out_axes=-1)(q)


def _tend(mesh, coord, q, dp, M, mdot, ps, k, tau=TAU):
    return T.fct_pd_tracer_tendency(q, dp, M, mdot, _g_high(q, mdot, ps, coord),
                                    mesh, tau, k)


def _unlimited(mesh, q, dp, M, mdot, G):
    f_high, _ = T.tracer_edge_fluxes(q, M, mesh)
    div_f = divergence_cell_3d(f_high.reshape(M.shape[0], -1), mesh).reshape(q.shape)
    conv = divergence_cell_3d(M, mesh) + jnp.diff(mdot, axis=-1)
    return (-(div_f + jnp.diff(G, axis=1)) + q * conv[..., None]) / dp[..., None]


def _np_zalesak(q, dp, M, mdot, G, mesh, tau):
    """Independent numpy positive-definite Zalesak (hard min), written from the
    definition: loops over edges and interfaces, divergence by scatter through
    ``cellsOnEdge`` (flux > 0 leaves cellsOnEdge[0])."""
    q, dp, M, mdot, G = (np.asarray(a, np.float64) for a in (q, dp, M, mdot, G))
    c1, c2 = (np.asarray(a) for a in mesh.cellsOnEdge)
    dv, area = np.asarray(mesh.dvEdge, np.float64), np.asarray(mesh.areaCell, np.float64)
    nC, nL, nT = q.shape
    nE = M.shape[0]

    def div(F):
        D = np.zeros((nC,) + F.shape[1:])
        for e in range(nE):
            D[c1[e]] += F[e] * dv[e]
            D[c2[e]] -= F[e] * dv[e]
        return D / area.reshape((nC,) + (1,) * (F.ndim - 1))

    Fl = np.zeros((nE, nL, nT))
    Fh = np.zeros((nE, nL, nT))
    for e in range(nE):
        m = M[e][:, None]
        Fh[e] = m * 0.5 * (q[c1[e]] + q[c2[e]])
        Fl[e] = np.where(m > 0, m * q[c1[e]], m * q[c2[e]])
    Gl = np.zeros((nC, nL + 1, nT))
    for i in range(1, nL):
        m = mdot[:, i][:, None]
        Gl[:, i] = np.where(m > 0, m * q[:, i - 1], m * q[:, i])
    A = Fh - Fl
    Av = G - Gl
    conv = div(M) + (mdot[:, 1:] - mdot[:, :-1])
    Q = dp[..., None] * q + tau * (-(div(Fl) + (Gl[:, 1:] - Gl[:, :-1]))
                                   + q * conv[..., None])
    P = np.zeros((nC, nL, nT))
    for e in range(nE):
        P[c1[e]] += np.maximum(A[e], 0.0) * dv[e]
        P[c2[e]] += np.maximum(-A[e], 0.0) * dv[e]
    P /= area[:, None, None]
    for i in range(1, nL):
        P[:, i - 1] += np.maximum(Av[:, i], 0.0)
        P[:, i] += np.maximum(-Av[:, i], 0.0)
    P *= tau
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(P > 0, np.minimum(1.0, np.maximum(Q, 0.0) / P), 1.0)
    Alim = np.zeros_like(A)
    for e in range(nE):
        Alim[e] = np.where(A[e] > 0, A[e] * R[c1[e]], A[e] * R[c2[e]])
    Avlim = np.zeros_like(Av)
    for i in range(1, nL):
        Avlim[:, i] = np.where(Av[:, i] > 0, Av[:, i] * R[:, i - 1], Av[:, i] * R[:, i])
    g = Gl + Avlim
    return (-(div(Fl + Alim) + (g[:, 1:] - g[:, :-1])) + q * conv[..., None]) / dp[..., None]


# ---------------------------------------------------------------------------
# RULE 5: hard limit vs reference, recorded smooth gap, gradients
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hard_limit_matches_numpy_zalesak(mesh, coord, seed):
    q, dp, M, mdot, ps = _case(mesh, coord, seed)
    G = _g_high(q, mdot, ps, coord)
    got = np.asarray(T.fct_pd_tracer_tendency(q, dp, M, mdot, G, mesh, TAU, INF))
    ref = _np_zalesak(q, dp, M, mdot, G, mesh, TAU)
    # control: the limiter acts on this state (else the match is trivial)
    unlim = np.asarray(_unlimited(mesh, q, dp, M, mdot, G))
    assert np.mean(np.abs(ref - unlim) > 1e-10 * np.abs(unlim).max()) > 0.1
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())


# Measured 2026-10-29 at k = 8 (the default), fp64, tau = 3600 s:
# max|dq/dt(k=8) - dq/dt(hard)| / max|dq/dt(hard)| per fixture case.  The smooth
# minimum limits MORE than the hard one (never less), so this is extra damping,
# not a positivity loss.  A change to smooth_min_one or the default k
# re-measures these in the same PR.
_RECORDED_GAP_K8 = {0: 0.020572772551661952, 1: 0.023656628169180967,
                    2: 0.024800749892231497}


@pytest.mark.parametrize("seed", sorted(_RECORDED_GAP_K8))
def test_smooth_default_gap_to_hard_limit_is_the_recorded_one(mesh, coord, seed):
    assert K_DEFAULT == 8.0
    q, dp, M, mdot, ps = _case(mesh, coord, seed)
    hard = _tend(mesh, coord, q, dp, M, mdot, ps, INF)
    smooth = _tend(mesh, coord, q, dp, M, mdot, ps, K_DEFAULT)
    gap = float(jnp.max(jnp.abs(smooth - hard)) / jnp.max(jnp.abs(hard)))
    np.testing.assert_allclose(gap, _RECORDED_GAP_K8[seed], rtol=1e-6, atol=1e-12)


def test_check_grads_through_the_active_limiter_at_default_sharpness(mesh, coord):
    _, dp, M, mdot, ps = _case(mesh, coord, 0)
    # Log-uniform tracer (0.01..1): 100x contrasts activate the limiter, and
    # no two neighbours sit within the finite-difference step of each other
    # (the _case tracer piles values at its 0.01 floor, so the step crosses the
    # |A| = 0 sender-switch kinks there: JVP vs FD drifts with eps).
    q = jnp.asarray(10.0 ** np.random.default_rng(5).uniform(-2.0, 0.0, (mesh.nCells, NLEV, 2)))
    hard = _tend(mesh, coord, q, dp, M, mdot, ps, INF)
    unlim = _unlimited(mesh, q, dp, M, mdot, _g_high(q, mdot, ps, coord))
    assert float(jnp.max(jnp.abs(hard - unlim))) > 1e-3 * float(jnp.max(jnp.abs(unlim)))

    def f(qq):
        return _tend(mesh, coord, qq, dp, M, mdot, ps, K_DEFAULT)

    check_grads(f, (q,), order=1, modes=("fwd", "rev"))


def test_smooth_min_one_bounds_limit_and_finite_gradients():
    r = jnp.asarray([0.0, 1e-8, 0.3, 1.0, 2.5, 1e8, 1e300])
    hard = jnp.minimum(1.0, r)
    for k in (1.0, 8.0, 64.0):
        s = T.smooth_min_one(r, k)
        assert bool(jnp.all(s <= hard)) and bool(jnp.all(s >= 0.0))
        g = jax.vmap(jax.grad(lambda x, k=k: T.smooth_min_one(x, k)))(r)
        assert bool(jnp.all(jnp.isfinite(g)))
    np.testing.assert_allclose(T.smooth_min_one(r, 1e4), hard, rtol=1e-3)
    np.testing.assert_array_equal(T.smooth_min_one(r, INF), hard)
    np.testing.assert_allclose(T.smooth_min_one(jnp.asarray(1.0), 8.0), 2.0 ** -0.125)


# ---------------------------------------------------------------------------
# Kernel properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [K_DEFAULT, INF])
def test_constant_field_has_exactly_zero_tendency(mesh, coord, k):
    _, dp, M, mdot, ps = _case(mesh, coord, 1)
    q = jnp.full((mesh.nCells, NLEV, 2), 3.7)
    t = _tend(mesh, coord, q, dp, M, mdot, ps, k)
    scale = 3.7 * float(jnp.max(jnp.abs(divergence_cell_3d(M, mesh)))) / float(dp.min())
    assert float(jnp.max(jnp.abs(t))) <= 1e-13 * scale


@pytest.mark.parametrize("k", [K_DEFAULT, INF])
def test_global_tracer_mass_telescopes(mesh, coord, k):
    """d(dp q)/dt = dp dq/dt - q (div M + delta mdot) sums to zero over the
    closed mesh (the flux divergences telescope)."""
    q, dp, M, mdot, ps = _case(mesh, coord, 2)
    t = _tend(mesh, coord, q, dp, M, mdot, ps, k)
    conv = divergence_cell_3d(M, mesh) + jnp.diff(mdot, axis=-1)
    d_mass = (dp[..., None] * t - q * conv[..., None]) * mesh.areaCell[:, None, None]
    total = np.asarray(jnp.sum(d_mass, axis=(0, 1)))
    scale = np.asarray(jnp.sum(jnp.abs(d_mass), axis=(0, 1)))
    assert np.all(np.abs(total) <= 1e-13 * scale), total / scale


@pytest.mark.parametrize("k", [K_DEFAULT, INF])
def test_one_forward_euler_step_stays_positive(mesh, coord, k):
    """q + tau dq/dt >= 0 where the unlimited flux form goes 3 % negative.  The
    hard limit drains limited cells to exactly zero up to rounding, hence the
    10-ulp tolerance on it; the smooth minimum keeps a margin."""
    for seed in (0, 1, 2):
        q, dp, M, mdot, ps = _case(mesh, coord, seed)
        G = _g_high(q, mdot, ps, coord)
        assert float(jnp.min(q + TAU * _unlimited(mesh, q, dp, M, mdot, G))) < -0.01
        qn = q + TAU * _tend(mesh, coord, q, dp, M, mdot, ps, k)
        floor = 0.0 if k == K_DEFAULT else -10 * np.finfo(np.float64).eps * float(q.max())
        assert float(jnp.min(qn)) >= floor


def test_jit_matches_eager(mesh, coord):
    q, dp, M, mdot, ps = _case(mesh, coord, 0)
    G = _g_high(q, mdot, ps, coord)
    f = lambda q_, G_: T.fct_pd_tracer_tendency(q_, dp, M, mdot, G_, mesh, TAU, K_DEFAULT)  # noqa: E731
    eager = np.asarray(f(q, G))
    jitted = np.asarray(jax.jit(f)(q, G))
    np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=1e-12 * np.abs(eager).max())


# ---------------------------------------------------------------------------
# Integrator premise: every forward-Euler sub-step <= dt
# ---------------------------------------------------------------------------

def test_ssp_rk54_shu_osher_substeps_are_at_most_dt():
    """timestepping/ssp_rk54.py lines 54-82: stage 1 is u0 + b10 dt F(u0)
    (sub-step b10 dt); later stages are convex sums of u_k + (b/a) dt F(u_k)."""
    from legoesm.timestepping import ssp_rk54 as S
    assert S._b10 <= 1.0
    for a, b in ((S._a21, S._b21), (S._a32, S._b32), (S._a43, S._b43),
                 (S._a53, S._b53), (S._a54, S._b54)):
        assert a > 0 and b >= 0 and b / a <= 1.0
    for alpha, beta in ((S._a20, 0.0), (S._a30, 0.0), (S._a40, 0.0), (S._a52, 0.0)):
        assert alpha >= 0 and beta == 0.0
    np.testing.assert_allclose([sum(r) for r in S._SHU_OSHER_A[1:]], 1.0, rtol=1e-12)
    A, B = np.asarray(S._SHU_OSHER_A), np.asarray(S._SHU_OSHER_B)
    assert np.all(A >= 0) and np.all(B >= 0)
    assert np.all(B[A > 0] <= A[A > 0]) and np.all(B[A == 0] == 0)


@pytest.mark.parametrize("name", sorted(T.FCT_POSITIVE_INTEGRATORS))
def test_listed_integrators_never_take_a_substep_longer_than_dt(name):
    """F(u) = -u/dt maps a forward-Euler step of size s to u (1 - s/dt), which
    is negative iff s > dt; a negative stage switches F to a huge source, so
    the step result betrays any over-long sub-step (also inside scan folds).
    Covers the sub-step half of the premise only; the non-negative weights are
    read off the coefficient tables (rk54 above, rk3/rk34 module docstrings)."""
    from legoesm.timestepping.dispatch import dispatch_integrator
    dt = 10.0

    def F(u):
        return jnp.where(u >= -1e-12, -u / dt, 1e6 / dt)

    out = float(dispatch_integrator(jnp.ones(3), F, dt, name)[0])
    lin = float(dispatch_integrator(jnp.ones(3), lambda u: -u / dt, dt, name)[0])
    assert 0.0 <= out <= 1.0 and out == pytest.approx(lin, abs=1e-12)


def test_rk4_is_refused():
    with pytest.raises(ValueError, match="SSP integrator"):
        T.validate_horizontal_tracer_advection("fct_pd", 8.0, "rk4")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_validation_raises_on_bad_selections():
    T.validate_horizontal_tracer_advection("centred", -5.0, "rk4", hybrid=False)
    T.validate_horizontal_tracer_advection("fct_pd", INF, "ssp_rk54_scan")
    with pytest.raises(ValueError, match="unknown horizontal_tracer_advection"):
        T.validate_horizontal_tracer_advection("fct", 8.0, "ssp_rk54_scan")
    for k in (0.0, 0.5, float("nan"), -INF):
        with pytest.raises(ValueError, match="sharpness"):
            T.validate_horizontal_tracer_advection("fct_pd", k, "ssp_rk54_scan")
    with pytest.raises(ValueError, match="HYBRID"):
        T.validate_horizontal_tracer_advection("fct_pd", 8.0, "ssp_rk54_scan",
                                               hybrid=False)


# ---------------------------------------------------------------------------
# Standalone model: Williamson TC1 solid-body rotation
# ---------------------------------------------------------------------------

def _tc1(level, dt, scheme, k):
    from legoesm.core.field import Field
    from legoesm.core.state import TracerState
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from tests.test_cases.cosine_bell import _cosine_bell

    mesh = create_voronoi_mesh(level)
    nlev = 4                                     # van-Leer stencil minimum
    sig = create_sigma_coordinate(nlev)
    R = mesh.radius
    u0, alpha = 2.0 * np.pi * R / (12 * 86400.0), np.pi / 4
    # Non-divergent solid-body rotation from a vertex streamfunction
    # (Williamson et al. 1992, TC1): u_e dvEdge = psi(v1) - psi(v0).
    psi = -R * u0 * (jnp.sin(mesh.latVertex) * np.cos(alpha)
                     - jnp.cos(mesh.lonVertex) * jnp.cos(mesh.latVertex) * np.sin(alpha))
    u_e = (psi[mesh.verticesOnEdge[1]] - psi[mesh.verticesOnEdge[0]]) / mesh.dvEdge
    u3 = jnp.broadcast_to(u_e[:, None], (mesh.nEdges, nlev))
    sd = jnp.zeros((mesh.nCells, nlev + 1))

    def wind(t, m, s):
        return u3, sd

    bell = _cosine_bell(mesh.lonCell, mesh.latCell, R) / 1000.0     # peak 1
    # Slotted cylinder (Lauritzen et al. 2012 geometry, background 0).
    lonc, latc, r0 = 3.0 * np.pi / 2.0, 0.0, 0.5
    dist = jnp.arccos(jnp.clip(jnp.sin(latc) * jnp.sin(mesh.latCell) + jnp.cos(latc)
                               * jnp.cos(mesh.latCell) * jnp.cos(mesh.lonCell - lonc), -1, 1))
    dlon = jnp.abs(((mesh.lonCell - lonc + np.pi) % (2 * np.pi)) - np.pi)
    cyl = jnp.where((dist <= r0) & ((dlon >= r0 / 6) | (mesh.latCell - latc < -5 / 12 * r0)),
                    1.0, 0.0)
    q0 = jnp.stack([bell, cyl], -1)[:, None, :] * jnp.ones((1, nlev, 1))
    w = mesh.areaCell[:, None, None] * sig.dsigma[None, :, None]
    cfg = T.TracerTransportMPASConfig(horizontal_tracer_advection=scheme,
                                      fct_limiter_sharpness=k)
    model = T.TracerTransportMPASModel(mesh, sig, wind, cfg)
    st = TracerState(tracers=Field(q0, "tracers", ("cell", "level", "tracer")),
                     time=Field(jnp.asarray(0.0), "time", ()))
    mins = []
    for _ in range(int(round(12 * 86400.0 / dt))):           # one revolution
        st = model.step(st, dt)
        mins.append(jnp.min(st.tracers.data, axis=(0, 1)))
    q = st.tracers.data
    mass0 = np.asarray(jnp.sum(q0 * w, axis=(0, 1)))
    mass_err = (np.asarray(jnp.sum(q * w, axis=(0, 1))) - mass0) / mass0
    l2 = np.sqrt(np.asarray(jnp.sum((q - q0) ** 2 * w, axis=(0, 1)))
                 / np.asarray(jnp.sum(q0 ** 2 * w, axis=(0, 1))))
    return np.asarray(jax.device_get(mins)).min(axis=0), mass_err, l2


def _check_tc1(level, dt):
    _, _, l2_c = _tc1(level, dt, "centred", K_DEFAULT)
    tol = 10 * np.finfo(np.float64).eps          # the hard limit drains to 0 +- rounding
    for k, floor in ((K_DEFAULT, -tol), (INF, -tol)):
        qmin, mass_err, l2 = _tc1(level, dt, "fct_pd", k)
        assert np.all(qmin >= floor), (k, qmin)
        assert np.all(np.abs(mass_err) <= 1e-13), (k, mass_err)
        assert l2[0] <= 1.5 * l2_c[0], (k, l2, l2_c)


def test_tc1_solid_body_rotation_level4():
    _check_tc1(4, 1800.0)


@pytest.mark.slow
def test_tc1_solid_body_rotation_level5():
    _check_tc1(5, 900.0)


def test_standalone_fct_needs_dt():
    from legoesm.core.field import Field
    from legoesm.core.state import TracerState
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    sig = create_sigma_coordinate(4)
    st = TracerState(tracers=Field(jnp.ones((mesh.nCells, 4, 1)), "t", ("c", "l", "t")),
                     time=Field(jnp.asarray(0.0), "time", ()))
    wind = lambda t, m, s: (jnp.zeros((m.nEdges, 4)), jnp.zeros((m.nCells, 5)))  # noqa: E731
    cfg = T.TracerTransportMPASConfig(horizontal_tracer_advection="fct_pd")
    with pytest.raises(ValueError, match="dt="):
        T.tracer_tendencies_mpas(st, mesh, sig, wind, cfg)
    out = T.tracer_tendencies_mpas(st, mesh, sig, wind, cfg, dt=100.0)
    assert float(jnp.max(jnp.abs(out.tracers.data))) == 0.0


# ---------------------------------------------------------------------------
# Hybrid MPAS dycore
# ---------------------------------------------------------------------------

def _dycore_state(mesh, coord, seed=3):
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    rng = np.random.default_rng(seed)
    nC, nE = mesh.nCells, mesh.nEdges
    mk = lambda a, n, d: Field(jnp.asarray(a), n, d)  # noqa: E731
    q = 1e-3 * rng.random((nC, NLEV)) * (rng.random((nC, NLEV)) > 0.5)
    return HydrostaticState(
        u=mk(15.0 * rng.standard_normal((nE, NLEV)), "u", ("nEdges", "nlev")),
        T=mk(250.0 + 5.0 * rng.standard_normal((nC, NLEV)), "T", ("nCells", "nlev")),
        p_s=mk(1.0e5 + 1.0e3 * rng.standard_normal(nC), "p_s", ("nCells",)),
        phis=mk(np.zeros(nC), "phis", ("nCells",)),
        tracers={"q_c": mk(q, "q_c", ("nCells", "nlev")),
                 "q_v": mk(np.full((nC, NLEV), 2e-3), "q_v", ("nCells", "nlev"))})


def _pe_cfg(scheme, **kw):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig)
    return MPASPrimitiveEquationConfig(fix_mass=False, horizontal_tracer_advection=scheme,
                                       **kw)


def test_dycore_fct_constant_tracer_zero_and_mass_telescopes(mesh, coord):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        mpas_hydrostatic_tendencies)
    st = _dycore_state(mesh, coord)
    out = mpas_hydrostatic_tendencies(st, mesh, coord, _pe_cfg("fct_pd"), dt=600.0)
    # q_v is constant: zero tendency in the flux form
    assert float(jnp.max(jnp.abs(out.tracer_tendencies["q_v"].data))) <= 1e-22
    # d(dp q)/dt = dp dq/dt + q dB dp_s/dt telescopes over the mesh
    p_s = jnp.clip(st.p_s.data, 100.0, 2.0e6)
    dp = dp_from_hybrid(coord, p_s)
    q = st.tracers["q_c"].data
    dmass = (dp * out.tracer_tendencies["q_c"].data
             + q * coord.dB[None, :] * out.dp_s_dt.data[:, None]) * mesh.areaCell[:, None]
    assert abs(float(jnp.sum(dmass))) <= 1e-13 * float(jnp.sum(jnp.abs(dmass)))
    # control: centred and fct differ on the non-constant tracer
    cen = mpas_hydrostatic_tendencies(st, mesh, coord, _pe_cfg("centred"), dt=600.0)
    assert float(jnp.max(jnp.abs(cen.tracer_tendencies["q_c"].data
                                 - out.tracer_tendencies["q_c"].data))) > 0.0
    np.testing.assert_array_equal(np.asarray(cen.dT_dt.data), np.asarray(out.dT_dt.data))


def test_dycore_fct_rk_step_keeps_tracer_positive(mesh, coord):
    """One production-integrator (ssp_rk54_scan) dynamics step of the hybrid
    dycore's own tendency, BEFORE the floors (which would hide an undershoot):
    fct_pd stays >= 0 (to rounding) where centred goes negative."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        mpas_hydrostatic_tendencies)
    from legoesm.timestepping.dispatch import dispatch_integrator
    st = _dycore_state(mesh, coord)
    dt = 600.0
    mins = {}
    for scheme in ("centred", "fct_pd"):
        cfg = _pe_cfg(scheme)
        assert cfg.time_integrator == "ssp_rk54_scan"

        def tend_fn(s, cfg=cfg):
            t = mpas_hydrostatic_tendencies(s, mesh, coord, cfg, dt=dt)
            return s._replace(
                u=s.u.replace(data=t.du_dt.data), T=s.T.replace(data=t.dT_dt.data),
                p_s=s.p_s.replace(data=t.dp_s_dt.data),
                phis=s.phis.replace(data=jnp.zeros_like(s.phis.data)),
                tracers={k: s.tracers[k].replace(data=t.tracer_tendencies[k].data)
                         for k in s.tracers})

        out = dispatch_integrator(st, tend_fn, dt, cfg.time_integrator)
        mins[scheme] = float(jnp.min(out.tracers["q_c"].data))
    tol = 10 * np.finfo(np.float64).eps * float(jnp.max(st.tracers["q_c"].data))
    assert mins["centred"] < -1e3 * tol, mins
    assert mins["fct_pd"] >= -tol, mins       # drained cells: 0 +- rounding


def test_dycore_refuses_fct_on_sigma_and_without_dt(mesh, coord):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        mpas_hydrostatic_tendencies)
    from legoesm.grids.vertical import create_sigma_coordinate
    st = _dycore_state(mesh, coord)
    with pytest.raises(ValueError, match="HYBRID"):
        mpas_hydrostatic_tendencies(st, mesh, create_sigma_coordinate(NLEV),
                                    _pe_cfg("fct_pd"), dt=600.0)
    with pytest.raises(ValueError, match="time step"):
        mpas_hydrostatic_tendencies(st, mesh, coord, _pe_cfg("fct_pd"))
    with pytest.raises(ValueError, match="unknown horizontal_tracer_advection"):
        mpas_hydrostatic_tendencies(st, mesh, coord, _pe_cfg("upwind"), dt=600.0)


_CKPT = pathlib.Path("/work/bb1596/b309178/diffESM/amip_runs/jan1979_main1027_detrain/"
                     "checkpoint_day_0005.npz")
_MESH_CACHE = pathlib.Path("/work/bb1596/b309178/diffESM/legoesm_mesh_cache")


# sha256 of every tendency field on that checkpoint (eager, fp64 precision
# policy -- this module's autouse fixture -- CPU, jax 0.9.2), recorded at the
# PRE-FCT commit f14b9569da with the config below (the jitted tendency was
# also bitwise equal old vs new; scratch probe ckpt_digest.py).
_PRE_FCT_SHA256 = {
    "du": "7b4b7a0ccf16b45c1107b2787208821c8adabca1faa29ef530621ddc7a85fb49",
    "dT": "47caebb4a2bb0bbb6e9f15eb927a127bf16add3f54ba0e93c8bd09c71c2386a7",
    "dps": "d2ec6fabffc67bcc10e9db6abc6a65a06d4ae7bdc0b95da0988770e2cce6b399",
    "N_c": "329d7f99fba4f3c72398458e181a880ecd269938be316b7f9ddb28095092fe51",
    "N_i": "da171276ef1642274d02db6c11f258d15ffa16420d80339ea6fe555b8ee9127e",
    "N_r": "0866f5dabadf2d3f3572acc76ebde29731c85d06d1f4a88aaa18fd0f366321f3",
    "N_s": "0340e8b5f6da87fc9781ec29d6303efc4cfe00479b529d835bb524efab64b42c",
    "q_c": "15321a29a164de50c6c6c364bcd88437cbe45432dcb31c225f24271f6d8fb920",
    "q_g": "6da7c513781b72f1fce810e3578610ebbb298d788776d6d75961190603edf571",
    "q_i": "cc28e59794cf85b63e530d482990893ad9f0d3321cbd5dee7a41110c7d395c12",
    "q_r": "0e28e2dd516a92ee4d66a4a8bd87a84812cbb966fd39d8253c6c52562d8d6cc4",
    "q_s": "744a6204bfac84bd04d2756edf90d133e1dfbd458c144e8d548f4dc1cf5c0b8e",
    "q_v": "0400f3a61775f868eede36c120e4219c7e00d23b8cb5f558f71e88085e566a30",
}


@pytest.mark.skipif(not (_CKPT.exists() and _MESH_CACHE.exists())
                    or jax.__version__ != "0.9.2" or jax.default_backend() != "cpu",
                    reason="production AMIP checkpoint / mesh cache absent, or not "
                           "the jax 0.9.2 CPU stack the digests were recorded on")
def test_centred_bit_identical_on_production_checkpoint(monkeypatch):
    """Default 'centred': every tendency field (u, T, p_s, all 10 tracers) on
    all 40962 columns of the day-5 AMIP checkpoint is BITWISE the pre-FCT
    code's (sha256 recorded at f14b9569da)."""
    import hashlib
    monkeypatch.setenv("LEGOESM_MESH_CACHE_DIR", str(_MESH_CACHE))
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, mpas_hydrostatic_tendencies)
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels

    d = np.load(_CKPT, allow_pickle=True)
    mesh = create_grid("mpas", 6, lloyd_iterations=50)
    coord = make_cam6_l32_levels()
    names = [str(n) for n in d["tracer_names"]]
    st = HydrostaticState(
        u=Field(jnp.asarray(d["u"]), "u", ("nEdges", "nlev")),
        T=Field(jnp.asarray(d["T"]), "T", ("nCells", "nlev")),
        p_s=Field(jnp.asarray(d["p_s"]), "p_s", ("nCells",)),
        phis=Field(jnp.asarray(d["phis"]), "phis", ("nCells",)),
        tracers={n: Field(jnp.asarray(d[f"trc_{n}"]), n, ("nCells", "nlev"))
                 for n in names})
    cfg = MPASPrimitiveEquationConfig(vert_advection_scheme="sb", nu_vert4_T=2e-6,
                                      vert4_log_form_tracers=("q_v",))
    assert cfg.horizontal_tracer_advection == "centred"
    out = mpas_hydrostatic_tendencies(st, mesh, coord, cfg, dt=112.5)
    arrs = {"du": out.du_dt.data, "dT": out.dT_dt.data, "dps": out.dp_s_dt.data,
            **{n: out.tracer_tendencies[n].data for n in names}}
    assert set(arrs) == set(_PRE_FCT_SHA256)
    for k, v in arrs.items():
        assert hashlib.sha256(np.asarray(v).tobytes()).hexdigest() == _PRE_FCT_SHA256[k], k
