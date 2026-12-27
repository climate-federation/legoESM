"""MPAS terrain options and per-edge damping on the shared PE core (ENSO fork
port, Isma Di Carlo): flux-form Zalesak FCT tracer transport, K_h temperature
diffusion on pressure surfaces, and per-edge damping scaled by mesh density.
"""
from __future__ import annotations

import pathlib
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationConfig,
    damping_reference_stiffness,
    edge_damping_scales,
)
from legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas import (
    tracer_horizontal_flux_fct,
)
from legoesm.core.field import Field
from legoesm.core.flux_limiters import fct_in_out_sums
from legoesm.core.operators_voronoi import (
    divergence_cell_3d,
    edge_normal_velocity_from_streamfunction,
    mpas_advection_coefficients,
)
from legoesm.core.state import MPASHydrostaticState
from legoesm.grids.vertical import (
    as83_layer_exner,
    dp_from_hybrid,
    make_cam6_l32_levels,
    pressure_from_hybrid,
)
from legoesm.grids.voronoi import create_voronoi_mesh

MESH = create_voronoi_mesh(2, lloyd_iterations=5)
DT = 300.0
C1, C2 = MESH.cellsOnEdge[0], MESH.cellsOnEdge[1]
COEFS = mpas_advection_coefficients(MESH)      # "flux_fct3": MPAS-A's third-order edge value


def _third_order_edge_value(q, u_edge, coef):
    """MPAS-A's edge value by its own loop (atm_advance_scalars: sum over
    advCellsForEdge of (adv_coefs + sign(u) coef_3rd_order adv_coefs_3rd) q)."""
    cells, c4, c3 = (np.asarray(x) for x in COEFS)
    q, u, out = np.asarray(q), np.asarray(u_edge), np.zeros((MESH.nEdges,) + q.shape[1:])
    for e in range(MESH.nEdges):
        for j in range(cells.shape[0]):
            w = c4[j, e] + np.sign(u[e]) * coef * c3[j, e]
            out[e] += w[:, None] * q[cells[j, e]]
    return jnp.asarray(out)


def _her_fct(q, u_edge, dp, dp_edge, mesh, dt, q_high=None):
    """Reference: the fork's ``tracer_horizontal_flux_fct`` (e0226a4a8b),
    verbatim but for the helper inlined; ``q_high``: another high-order edge value."""
    def cell_net_outflow(flux_edge):
        eoc = mesh.edgesOnCell
        sign = jnp.where(eoc >= 0, mesh.edgeSignOnCell, 0).astype(flux_edge.dtype)
        g = flux_edge[jnp.maximum(eoc, 0)]
        sign = sign.reshape(sign.shape + (1,) * (g.ndim - 2))
        return jnp.sum(sign * g, axis=0)
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    m = mesh.areaCell[:, None, None] * jnp.maximum(dp, 1e-10)[..., None]
    Fm = (u_edge * dp_edge * mesh.dvEdge[:, None])[..., None]
    q1, q2 = q[c1], q[c2]
    F_low = Fm * jnp.where(Fm >= 0, q1, q2)
    F_high = Fm * (0.5 * (q1 + q2) if q_high is None else q_high)
    divFm = cell_net_outflow(Fm)
    q_td = q + dt * (q * divFm - cell_net_outflow(F_low)) / m
    coc = mesh.cellsOnCell
    ok = (coc >= 0)[..., None, None]
    coc_safe = jnp.maximum(coc, 0)
    lo, hi = jnp.minimum(q, q_td), jnp.maximum(q, q_td)
    q_min = jnp.minimum(jnp.min(jnp.where(ok, lo[coc_safe], jnp.inf), axis=0), lo)
    q_max = jnp.maximum(jnp.max(jnp.where(ok, hi[coc_safe], -jnp.inf), axis=0), hi)
    A = F_high - F_low
    eoc = mesh.edgesOnCell
    s = jnp.where(eoc >= 0, mesh.edgeSignOnCell, 0).astype(q.dtype)[..., None, None]
    out = s * A[jnp.maximum(eoc, 0)]
    p_in = jnp.sum(jnp.maximum(-out, 0.0), axis=0)
    p_out = jnp.sum(jnp.maximum(out, 0.0), axis=0)
    room_in = jnp.maximum(q_max - q_td, 0.0) * m / dt
    room_out = jnp.maximum(q_td - q_min, 0.0) * m / dt
    r_plus = jnp.where(p_in > 0, jnp.minimum(1.0, room_in / jnp.where(p_in > 0, p_in, 1.0)), 0.0)
    r_minus = jnp.where(p_out > 0, jnp.minimum(1.0, room_out / jnp.where(p_out > 0, p_out, 1.0)), 0.0)
    C = jnp.where(A >= 0, jnp.minimum(r_minus[c1], r_plus[c2]),
                  jnp.minimum(r_plus[c1], r_minus[c2]))
    return (q * divFm - cell_net_outflow(F_low + C * A)) / m


def _fct_case(seed, nlev=4, ntr=2, band=False, rest=False):
    """Random tracer (30 % empty cells), winds and layer thicknesses.
    ``band``: a third of the edges at |u| ~ the upwind width and a patch of
    near-equal tracer (relative spread 1e-5 < the default width), so the
    smooth switches act; ``rest``: u = 0."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.0, 1e-2, (MESH.nCells, nlev, ntr))
    q[rng.random(q.shape) < 0.3] = 0.0                      # empty cells next to full
    u = 30.0 * rng.standard_normal((MESH.nEdges, nlev))
    if band:
        slow = rng.random(MESH.nEdges) < 0.33
        u[slow] = 2e-3 * rng.standard_normal((int(slow.sum()), nlev))
        patch = np.asarray(MESH.latCell) > 0.6
        q[patch] = 5e-3 * (1.0 + 1e-5 * rng.standard_normal(q[patch].shape))
    if rest:
        u[:] = 0.0
    dp = 1000.0 + 200.0 * rng.random((MESH.nCells, nlev))
    dp, q, u = jnp.asarray(dp), jnp.asarray(q), jnp.asarray(u)
    return q, u, dp, 0.5 * (dp[C1] + dp[C2])


def _fct(case, width=1.0e-4, upwind=1.0e-3, coefs=None, coef3=1.0):
    q, u, dp, dpe = case
    return tracer_horizontal_flux_fct(q, u, dp, dpe, MESH, DT, width, upwind, coefs, coef3)


ORDERS = pytest.mark.parametrize("coefs", [None, COEFS], ids=["flux_fct", "flux_fct3"])


# Measured relative gap max|dq(default) - dq(hard)| / max|dq(hard)| per case
# (RULE 5; re-measure if a smooth form or a default width changes), and the
# measured bound excursion (min of q_new - q_min_hard_global, below 0 = undershoot,
# relative to max q) at the default.
_CASES = {"r0": dict(seed=0), "r1": dict(seed=1), "b2": dict(seed=2, band=True),
          "b3": dict(seed=3, band=True)}
# Re-measured 2026-11-24 when the bounds moved inside the hard interval
# (fct_bound_toward; was 3.46e-3 / 3.45e-3 / 6.90e-3 / 3.78e-3 with the
# outside max_rel/min_rel); undershoots unchanged.
_FCT_GAPS = {"r0": 0.0017496232018240348, "r1": 2.015681466366885e-05,
             "b2": 0.0023019717204286485, "b3": 0.0011857150259738985}
# all from the smooth upwind: the smooth limiter with the hard upwind gives 0.0
_FCT_UNDERSHOOT = {"r0": -8.097241276928989e-19, "r1": -5.697561895741597e-19,
                   "b2": -1.9647838550013313e-08, "b3": -2.0417052776945792e-08}
# the same with the third-order edge value, coefficient 1.0 (2026-12-26)
_FCT3_GAPS = {"r0": 0.0015702709572912995, "r1": 8.97992367457259e-06,
              "b2": 0.0020500164135332202, "b3": 0.0014144309088295096}
_FCT3_UNDERSHOOT = {"r0": -2.9876803744412385e-19, "r1": -4.094474042177704e-19,
                    "b2": -1.9647838550013386e-08, "b3": -1.1744365353181686e-08}


def _rel_gap(name, coefs=None):
    case = _fct_case(**_CASES[name])
    hard = _fct(case, 0.0, 0.0, coefs)
    return float(jnp.max(jnp.abs(_fct(case, coefs=coefs) - hard)) / jnp.max(jnp.abs(hard)))


def _undershoot(name, coefs=None):
    case = _fct_case(**_CASES[name])
    q = case[0]
    return float((q + DT * _fct(case, coefs=coefs)).min() / q.max())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fct_hard_limit_matches_the_fork(seed):
    q, u, dp, dpe = case = _fct_case(seed, band=seed == 2)
    ours = _fct(case, 0.0, 0.0)
    ref = _her_fct(q, u, dp, dpe, MESH, DT)
    # same arithmetic up to the order of the divisions: 6.3e-15 of the largest
    # tendency measured on case 0
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12 * float(jnp.max(jnp.abs(ref))))


@pytest.mark.parametrize("coef3", [1.0, 0.25])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fct3_hard_limit_is_the_fork_limiter_on_mpas_edge_values(seed, coef3):
    q, u, dp, dpe = case = _fct_case(seed, band=seed == 2)
    ours = _fct(case, 0.0, 0.0, COEFS, coef3)
    ref = _her_fct(q, u, dp, dpe, MESH, DT, _third_order_edge_value(q, u, coef3))
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12 * float(jnp.max(jnp.abs(ref))))
    # non-vacuous: neither the second-order form nor the other coefficient
    for other in (_fct(case, 0.0, 0.0), _fct(case, 0.0, 0.0, COEFS, 0.5)):
        assert float(jnp.max(jnp.abs(other - ref))) > 1e-3 * float(jnp.max(jnp.abs(ref)))


@pytest.mark.parametrize("name", list(_CASES))
def test_fct_default_gap_per_case(name):
    for coefs, gaps, under in ((None, _FCT_GAPS, _FCT_UNDERSHOOT),
                               (COEFS, _FCT3_GAPS, _FCT3_UNDERSHOOT)):
        assert _rel_gap(name, coefs) == pytest.approx(gaps[name], rel=1e-6, abs=1e-12)
        assert _undershoot(name, coefs) == pytest.approx(under[name], rel=1e-6, abs=1e-12)


def test_fct3_carries_a_short_wave_at_nearly_the_wind_speed():
    """A wave five cells long on the equator in a uniform rotation, two days: the
    third-order value moves it at more than 0.92 of the wind speed, the second-order
    one at less than 0.88."""
    mesh = create_voronoi_mesh(4, lloyd_iterations=5)
    lat, lon, U, l = np.asarray(mesh.latCell), np.asarray(mesh.lonCell), 15.0, 17  # noqa: E741
    a = float(mesh.radius)
    u = edge_normal_velocity_from_streamfunction(
        jnp.asarray(-a * U * np.sin(np.asarray(mesh.latVertex)))[:, None], mesh)
    dp, dpe = jnp.ones((mesh.nCells, 1)), jnp.ones((mesh.nEdges, 1))
    q0 = jnp.asarray(1.0 + 0.3 * np.cos(lat) ** l * np.cos(l * lon))[:, None, None]
    weight = np.asarray(mesh.areaCell) * np.cos(lat) ** l * np.exp(-1j * l * lon)
    dt, n = 1800.0, 96

    def speed(coefs):
        def f(q):
            return q + dt * tracer_horizontal_flux_fct(q, u, dp, dpe, mesh, dt, adv_coefs=coefs)

        def step(q, _):                                      # SSP-RK3
            q = q / 3 + 2 / 3 * f(0.75 * q + 0.25 * f(f(q)))
            return q, q[:, 0, 0]
        qs = np.asarray(jax.lax.scan(step, q0, None, length=n)[1])
        c = np.concatenate([[(weight * np.asarray(q0)[:, 0, 0]).sum()], qs @ weight])
        return -np.unwrap(np.angle(c))[-1] / (l * U * n * dt / a) + np.angle(c[0]) / (l * U * n * dt / a)

    second, third = speed(None), speed(mpas_advection_coefficients(mesh))
    assert second < 0.88 < 0.92 < third < 1.02, (second, third)


@ORDERS
@pytest.mark.parametrize("kw", [dict(seed=3, band=True), dict(seed=4, rest=True)])
def test_fct_gradient_at_the_default(kw, coefs):
    q, u, dp, dpe = _fct_case(nlev=2, ntr=1, **kw)
    # strictly positive: at an exactly zero operand the relative bands vanish
    # and the switch is the hard one (KNOWN DIFFERENCE in the docstring)
    q = jnp.maximum(q, 1e-4)
    r = jnp.asarray(np.random.default_rng(9).standard_normal(q.shape))

    def f(q, v, width=1.0e-4, upwind=1.0e-3):   # v = u / 1e4: a 1e-6 m/s step at eps 1e-10
        return jnp.sum(r * tracer_horizontal_flux_fct(q, 1e4 * v, dp, dpe, MESH, DT, width, upwind,
                                                      coefs))

    u = u / 1e4

    assert float(jnp.abs(jax.grad(f, argnums=1)(q, u)).max()) > 0.0
    # the step must stay inside the bands (relative 1e-4 of q ~ 5e-7, upwind
    # 1e-3 m/s) for the difference quotient to resolve the C1 forms.  eps
    # 1e-13 since the inside-the-interval bounds (2026-11-24): their C1 ramp
    # curves 4x more than max_rel's, and the band case's difference quotient
    # converges to AD as 3.7e-2, 3.3e-3, 1.0e-4, 6.6e-6 (relative) at eps
    # 1e-10 ... 1e-13 (measured), i.e. AD is right, 1e-11 was too coarse
    check_grads(f, (q, u), order=1, modes=("fwd", "rev"), eps=1e-13, atol=1e-6, rtol=1e-4)
    if kw.get("band"):
        # non-vacuous at the SAME eps: the hard limiter sits on a kink here
        # (measured along a random direction: AD 0.0616 vs difference
        # quotient 0.0463 at every eps 1e-10 ... 1e-13)
        with pytest.raises(AssertionError):
            check_grads(lambda q, u: f(q, u, 0.0, 0.0), (q, u), order=1, modes=("fwd",),
                        eps=1e-13, atol=1e-6, rtol=1e-4)


@ORDERS
def test_fct_plateau_does_not_creep_at_the_default(coefs):
    """A 0/1 field under a rotational wind, 200 forward-Euler steps at the
    default widths: stays <= 1 (the smooth bounds are taken inside the hard
    interval; with the outside max_rel/min_rel it reached 1.0081, measured)."""
    nl = 4
    psi = 2e7 * jax.random.normal(jax.random.PRNGKey(0), (MESH.nVertices,))
    u = edge_normal_velocity_from_streamfunction(psi[:, None] * jnp.ones(nl), MESH)
    q = jnp.where(jax.random.uniform(jax.random.PRNGKey(5), (MESH.nCells, nl, 1)) > 0.5, 1.0, 0.0)
    dp, dpe = 2.5e4 * jnp.ones((MESH.nCells, nl)), 2.5e4 * jnp.ones((MESH.nEdges, nl))
    step = jax.jit(lambda qq: qq + DT * tracer_horizontal_flux_fct(qq, u, dp, dpe, MESH, DT,
                                                                   adv_coefs=coefs))
    for _ in range(200):
        q = step(q)
    assert float(q.max()) <= 1.0 + 1e-12
    assert float(q.min()) >= -1e-12          # measured -2.5e-17 (round-off)


def _centred_layer_mass_residual(seed, one_sided=False):
    """Per-level sum over cells of A (dp dq/dt + q d(dp)/dt), d(dp)/dt =
    -div(u dp_edge), for the centred advective operator; and the scale it is
    measured against (sum of A (|dp dq/dt| + |q d(dp)/dt|))."""
    from legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas import tracer_horizontal_advection
    q, u, dp, dpe = _fct_case(seed)
    if one_sided:
        dpe = dp[C1]
    t = tracer_horizontal_advection(q, u, MESH)
    ddp = -divergence_cell_3d(u * dpe, MESH)
    a = MESH.areaCell[:, None, None]
    res = jnp.sum(a * (dp[..., None] * t + q * ddp[..., None]), axis=0)
    scale = jnp.sum(a * (jnp.abs(dp[..., None] * t) + jnp.abs(q * ddp[..., None])))
    return float(jnp.max(jnp.abs(res))), float(scale)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_centred_advection_conserves_layer_mass_with_mean_edge_dp(seed):
    """Semi-discrete identity, to round-off: the centred operator conserves
    each layer's tracer mass when paired with the continuity's mean-of-cells
    dp_edge.  Says nothing about the time integrator."""
    res, scale = _centred_layer_mass_residual(seed)
    assert res <= 1e-13 * scale
    # non-vacuous: a one-sided edge layer mass breaks the cancellation
    res1, scale1 = _centred_layer_mass_residual(seed, one_sided=True)
    assert res1 > 1e-6 * scale1


@pytest.mark.parametrize("seed", [0, 1])
def test_centred_advection_second_moment_changes_only_through_divergence(seed):
    """sum A q dq/dt = 1/2 sum A q^2 div(u) for the centred operator: the
    global second moment (not variance) has no intrinsic damping term."""
    from legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas import tracer_horizontal_advection
    q, u, _, _ = _fct_case(seed)
    a = MESH.areaCell[:, None, None]
    lhs = jnp.sum(a * q * tracer_horizontal_advection(q, u, MESH), axis=0)
    term = 0.5 * a * q ** 2 * divergence_cell_3d(u, MESH)[..., None]
    rhs, scale = jnp.sum(term, axis=0), float(jnp.sum(jnp.abs(term)))
    assert float(jnp.max(jnp.abs(rhs))) > 1e-6 * scale
    np.testing.assert_allclose(lhs, rhs, rtol=0.0, atol=1e-13 * scale)


def test_fct_in_out_sums_bound_the_hard_sums_from_above():
    rng = np.random.default_rng(11)
    out = jnp.asarray(rng.standard_normal((6, 50)) * np.where(rng.random((6, 50)) < 0.5, 1.0, 1e-5))
    p_in, p_out = fct_in_out_sums(out, 1.0e-4)
    h_in, h_out = fct_in_out_sums(out, 0.0)
    assert bool(jnp.all(p_in >= h_in)) and bool(jnp.all(p_out >= h_out))
    assert bool(jnp.any(p_in > h_in))                                    # the band acts
    np.testing.assert_array_equal(h_in, jnp.sum(jnp.maximum(-out, 0.0), axis=0))
    # codex's case: out = [1, 5e-5, -1e-5] has inflow 1e-5, never less
    p_in, _ = fct_in_out_sums(jnp.asarray([[1.0], [5e-5], [-1e-5]]), 1.0e-4)
    assert float(p_in[0]) >= 1e-5


def test_fct_in_out_sums_are_c1_where_a_flux_reverses():
    """One flux crosses zero while another sits inside its band: left and right
    derivatives agree (an L1 band scale sum |out| kinks here, codex review)."""
    base = jnp.asarray([[1.0], [3e-5], [0.0]])
    t = jnp.asarray([[0.0], [0.0], [1.0]])

    def f(h, sums=fct_in_out_sums):
        return float(sums(base + h * t, 1.0e-4)[0][0])

    def kink(sums):
        h = 1e-11
        right, left = (f(h, sums) - f(0.0, sums)) / h, (f(0.0, sums) - f(-h, sums)) / h
        return abs(right - left) / max(abs(right), abs(left))

    assert kink(fct_in_out_sums) < 1e-5

    def l1_sums(out, width):            # planted regression: L1 band scale
        band = width * jnp.sum(jnp.abs(out), axis=0)
        inside = jnp.abs(-out) < band
        wb = jnp.where(inside, band, 1.0)
        part = jnp.where(inside, (-out + wb) ** 2 / (4.0 * wb), jnp.maximum(-out, 0.0))
        return jnp.sum(part, axis=0), None

    assert kink(l1_sums) > 1e-5


def test_fct_smooth_limiter_only_limits_more():
    """Each smooth piece of the limiter errs toward limiting: with the hard
    upwind, the default widths keep the update inside the hard bounds."""
    for name in ("b2", "b3"):
        q, u, dp, dpe = case = _fct_case(**_CASES[name])
        assert float((q + DT * _fct(case, 1.0e-4, 0.0)).min()) >= -1e-15 * float(q.max())


@ORDERS
def test_fct_uniform_stays_uniform_and_mass_closes(coefs):
    q, u, dp, dpe = case = _fct_case(4, band=True)
    one = jnp.full_like(q, 3.0e-3)
    assert float(jnp.abs(_fct((one, u, dp, dpe), coefs=coefs)).max()) < 1e-18
    dq = _fct(case, coefs=coefs)
    div_fm = divergence_cell_3d(u * dpe, MESH)[..., None]
    # d(q dp)/dt = dp dq/dt + q d(dp)/dt, d(dp)/dt = -div(u dp_e): sums to 0
    total = jnp.sum(MESH.areaCell[:, None, None] * (dp[..., None] * dq - q * div_fm), axis=0)
    scale = jnp.sum(MESH.areaCell[:, None, None] * jnp.abs(dp[..., None] * dq), axis=0)
    assert float(jnp.max(jnp.abs(total) / scale)) < 1e-12
    assert float(jnp.abs(_fct((q, 0.0 * u, dp, dpe), coefs=coefs)).max()) == 0.0   # at rest


@ORDERS
def test_fct_hard_limit_keeps_the_low_order_bounds(coefs):
    q, u, dp, dpe = case = _fct_case(5)
    q_new = q + DT * _fct(case, 0.0, 0.0, coefs)
    assert float(q_new.min()) >= -1e-15 and float(q_new.max()) <= float(q.max()) + 1e-15
    # non-vacuous: the unlimited centred flux form undershoots on this case
    fm = u * dpe
    div_fm = divergence_cell_3d(fm, MESH)
    centred = jnp.stack([
        q[..., i] + DT * (q[..., i] * div_fm
                          - divergence_cell_3d(fm * 0.5 * (q[C1, :, i] + q[C2, :, i]), MESH)) / dp
        for i in range(q.shape[-1])], axis=-1)
    assert float(centred.min()) < -1e-12


@pytest.mark.parametrize("third", [False, True], ids=["flux_fct", "flux_fct3"])
@pytest.mark.parametrize("depth,match", [(3, True), (2, False)])
def test_fct_partition_parity_needs_two_complete_rings(depth, match, third):
    from legoesm.parallel.voronoi_mpi import make_voronoi_partition_layout
    # the outer ring's (wrong) low-order update reaches an owned cell through
    # a neighbour's bounds.  Since the bounds are taken from inside the hard
    # interval (2026-11-24) the sparse-spike fixture (seed 6, 8 % spikes)
    # happens to match at depth 2 too (measured; fixture-specific, not a
    # general property); the band case (slow winds) still needs depth 3
    # (measured at depth 2, 16 ranks: off by 1.5e-2 / 3.6e-2 / 1.7e-2 /
    # 7.0e-4 of the largest tendency, seeds 0-3)
    case = _fct_case(1, band=True)
    q, u, dp, dpe = case
    glob = _fct(case, coefs=COEFS if third else None)
    worst = 0.0
    for rank in range(16):
        lay = make_voronoi_partition_layout(MESH, rank, 16, halo_depth=depth)
        lc, le = np.asarray(lay.partition.local_cells), np.asarray(lay.partition.local_edges)
        # a rank builds its stencil on its own cells; the outermost edges lack some
        coefs = mpas_advection_coefficients(lay.local_mesh, partial=True) if third else None
        loc = tracer_horizontal_flux_fct(q[lc], u[le], dp[lc], dpe[le], lay.local_mesh, DT,
                                         adv_coefs=coefs)
        own = np.asarray(lay.owned_mask_cells)
        worst = max(worst, float(jnp.abs(loc[own] - glob[lc][own]).max()))
    scale = float(jnp.abs(glob).max())
    assert (worst <= 1e-12 * scale) == match, worst / scale


def test_advection_coefficients_of_an_open_mesh():
    from legoesm.parallel.voronoi_mpi import make_voronoi_partition_layout
    lay = make_voronoi_partition_layout(MESH, 0, 16, halo_depth=3)
    with pytest.raises(ValueError, match="stencil leaves the mesh"):
        mpas_advection_coefficients(lay.local_mesh)
    c4 = np.asarray(mpas_advection_coefficients(lay.local_mesh, partial=True).adv_coefs)
    np.testing.assert_allclose(c4.sum(axis=0), 1.0, atol=1e-12)   # constants stay constant


@pytest.mark.parametrize("scheme", ["flux_fct", "flux_fct3"])
def test_fct_jitted_model_step(scheme):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationModel
    cfg = MPASPrimitiveEquationConfig(vertical_form="as83", tracer_horizontal_scheme=scheme)
    model = MPASPrimitiveEquationModel(MESH, SIGMA, cfg)
    assert (model._adv_coefs is None) == (scheme == "flux_fct")
    st = model.step(_state(), dt=DT)
    assert bool(jnp.all(jnp.isfinite(st.tracers["q_v"].data)))
    # the model's own stencil and the one built inside the free function agree
    a, b = model.tendencies(_state(), dt=DT), _tend(cfg)
    assert jnp.array_equal(a.tracer_tendencies["q_v"].data, b.tracer_tendencies["q_v"].data)


def test_fct_refuses_nonpositive_dt():
    q, u, dp, dpe = _fct_case(0)
    with pytest.raises(ValueError, match="dt > 0"):
        tracer_horizontal_flux_fct(q, u, dp, dpe, MESH, 0.0)
    for w in (1.25, 8.0, -1e-4):
        with pytest.raises(ValueError, match="sqrt"):
            tracer_horizontal_flux_fct(q, u, dp, dpe, MESH, DT, w)
    q_new = q + DT * tracer_horizontal_flux_fct(q, u, dp, dpe, MESH, DT, 5.0 ** 0.5 - 1.0, 0.0)
    assert float(q_new.min()) >= -1e-15 * float(q.max())     # widest allowed: no reversal


# ---------------------------------------------------------------- shared core
SIGMA = make_cam6_l32_levels()
NLEV = SIGMA.B_full.shape[0]


def _state(terrain_m=2000.0, tracers=True):
    lat, lon = jnp.asarray(MESH.latCell), jnp.asarray(MESH.lonCell)
    z_s = terrain_m * jnp.exp(-((lat - 0.3) ** 2 + (lon - 1.0) ** 2) / 0.2)
    phis = constants.g * z_s
    p_s = 1.0e5 * jnp.exp(-phis / (constants.R_d * 280.0))
    p_full = pressure_from_hybrid(SIGMA, p_s)
    T = 288.0 * (p_full / 1.0e5) ** 0.19                    # a function of p alone
    rng = np.random.default_rng(7)
    u = jnp.asarray(5.0 * rng.standard_normal((MESH.nEdges, NLEV)))
    tr = None
    if tracers:
        qv = jnp.asarray(1e-2 * rng.random((MESH.nCells, NLEV)))
        tr = {"q_v": Field(data=qv, name="q_v", dims=("nCells", "nlev"), units="kg/kg")}
    return MPASHydrostaticState(
        u=Field(data=u, name="u", dims=("nEdges", "nlev"), units="m/s"),
        T=Field(data=T, name="T", dims=("nCells", "nlev"), units="K"),
        p_s=Field(data=p_s, name="p_s", dims=("nCells",), units="Pa"),
        phis=Field(data=phis, name="phis", dims=("nCells",), units="m2/s2"),
        tracers=tr)


def _tend(cfg, state=None, dt=DT):
    return mpas_pe_tendencies(state if state is not None else _state(), MESH, SIGMA,
                              cfg, dt=dt, vertical_form="as83")


def test_flux_fct_reaches_the_tracers_only():
    base = MPASPrimitiveEquationConfig(vertical_form="as83")
    seen = [_tend(base)]
    for kw in (dict(tracer_horizontal_scheme="flux_fct"),
               dict(tracer_horizontal_scheme="flux_fct3"),
               dict(tracer_horizontal_scheme="flux_fct3", tracer_coef_3rd_order=0.25)):
        b = _tend(base._replace(**kw))
        for f in ("du_dt", "dT_dt", "dp_s_dt"):
            assert jnp.array_equal(getattr(seen[0], f).data, getattr(b, f).data)
        for a in seen:
            assert not jnp.allclose(a.tracer_tendencies["q_v"].data, b.tracer_tendencies["q_v"].data)
        seen.append(b)
        with pytest.raises(ValueError, match="dt > 0"):
            _tend(base._replace(**kw), dt=0.0)
    with pytest.raises(ValueError, match="tracer_horizontal_scheme"):
        _tend(base._replace(tracer_horizontal_scheme="fct"))


def _theta3(width):
    return MPASPrimitiveEquationConfig(vertical_form="as83", theta_horizontal_scheme="mpas3",
                                       fct_upwind_width_ms=width)


def test_third_order_theta_replaces_only_the_sideways_heat_flux():
    """dT/dt changes by -pi div(u dp_e (theta_3 - theta_centred)) / dp with MPAS-A's edge
    value (own loop, hard wind sign), nothing else moves, and the mass of theta in every
    layer closes."""
    s, base = _state(), MPASPrimitiveEquationConfig(vertical_form="as83")
    a, b = _tend(base), _tend(_theta3(0.0))
    for f in ("du_dt", "dp_s_dt"):
        assert jnp.array_equal(getattr(a, f).data, getattr(b, f).data)
    assert jnp.array_equal(a.tracer_tendencies["q_v"].data, b.tracer_tendencies["q_v"].data)
    pi, dp, u = as83_layer_exner(SIGMA, s.p_s.data)[1], dp_from_hybrid(SIGMA, s.p_s.data), s.u.data
    th = s.T.data / pi
    d = _third_order_edge_value(th[..., None], u, 1.0)[..., 0] - 0.5 * (th[C1] + th[C2])
    want = -pi * divergence_cell_3d(u * 0.5 * (dp[C1] + dp[C2]) * d, MESH) / dp
    got = b.dT_dt.data - a.dT_dt.data
    assert float(jnp.abs(want).max()) > 1e-6
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9 * float(jnp.abs(want).max()))
    m = MESH.areaCell[:, None] * dp * got / pi
    assert float(jnp.abs(m.sum(0)).max() / jnp.abs(m).sum(0).max()) < 1e-11


def _slow_state():
    """:func:`_state` with every wind at the smooth sign's own speed, some at rest."""
    s, rng = _state(), np.random.default_rng(5)
    u = 2e-4 * np.array(s.u.data)
    u[rng.random(u.shape) < 0.05] = 0.0
    return s._replace(u=s.u.replace(data=jnp.asarray(u)))


def _theta3_gap():
    """max|dT(smooth wind sign) - dT(hard)| over max|dT(hard) - dT(centred)|."""
    hard, smooth, centred = (_tend(c, _slow_state()).dT_dt.data for c in (
        _theta3(0.0), _theta3(1.0e-3), MPASPrimitiveEquationConfig(vertical_form="as83")))
    return float(jnp.abs(smooth - hard).max() / jnp.abs(hard - centred).max())


# RULE 5: the gap at the default width where the winds are ~1e-3 m/s (at 1 m/s it is 0)
_THETA3_GAP = 0.11799330276438633


def test_third_order_theta_default_gap_and_gradient():
    assert _theta3_gap() == pytest.approx(_THETA3_GAP, rel=1e-5)
    s = _slow_state()
    r = jnp.asarray(np.random.default_rng(6).standard_normal(s.T.data.shape))

    centred = MPASPrimitiveEquationConfig(vertical_form="as83")

    def f(T, v):                               # the option's own part of dT/dt
        st = s._replace(T=s.T.replace(data=1e2 * T), u=s.u.replace(data=1e-3 * v))
        return 1e7 * jnp.sum(r * (_tend(_theta3(1.0e-3), st).dT_dt.data
                                  - _tend(centred, st).dT_dt.data))

    check_grads(f, (s.T.data / 1e2, s.u.data / 1e-3), order=1, modes=("fwd", "rev"),
                eps=1e-5, rtol=1e-5)


def test_third_order_theta_refusals():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationModel
    for match, kw, form in (("wired into the as83", {}, "sb81_theta"),
                            ("silently inert", {}, "legacy"),
                            ("unknown theta_horizontal_scheme", dict(theta_horizontal_scheme="x"), "as83")):
        cfg = _theta3(1.0e-3)._replace(vertical_form=form, **kw)
        with pytest.raises(ValueError, match=match):
            mpas_pe_tendencies(_state(), MESH, SIGMA, cfg, dt=DT)
    with pytest.raises(ValueError, match="requires energy_fixer=True"):
        MPASPrimitiveEquationModel(MESH, SIGMA, _theta3(1.0e-3))


def test_kh_on_pressure_surfaces_removes_the_terrain_diffusion():
    base = MPASPrimitiveEquationConfig(vertical_form="as83")
    k = base._replace(K_h=1.0e5)
    d0 = _tend(base).dT_dt.data
    model = _tend(k).dT_dt.data - d0
    press = _tend(k._replace(K_h_pressure_surfaces=True)).dT_dt.data - d0
    ratio = float(jnp.abs(press).max() / jnp.abs(model).max())
    assert float(jnp.abs(model).max()) > 0.0
    assert ratio == pytest.approx(_KH_RATIO, rel=1e-6)
    with pytest.raises(ValueError, match="K_h > 0"):
        _tend(base._replace(K_h_pressure_surfaces=True))


# Measured: on pressure surfaces the K_h tendency of a T(p) column over a
# 2000 m mountain is 4.6 % of the model-surface one (leading term only).
# One fingerprint per mesh precision: the session policy sets it (#2768).
_KH_RATIO = {"float64": 0.04611050996501522,
             "float32": 0.04611595575219175}[str(MESH.areaCell.dtype)]


def _damped(cfg):
    return cfg._replace(nu_del2=1.0e5, nu_del4=1.0e15, nu_div4=1.0e15,
                        nu_del4_ps=1.0e15, K_h=1.0e5)


def test_edge_damping_is_bitwise_off_on_a_uniform_mesh():
    base = _damped(MPASPrimitiveEquationConfig(vertical_form="as83"))
    on = base._replace(edge_scaled_damping=True,
                       damping_ref_stiffness=damping_reference_stiffness(MESH))
    f2, f4 = edge_damping_scales(MESH, on)
    assert bool(jnp.all(f2 == 1.0)) and bool(jnp.all(f4 == 1.0))
    a, b = _tend(base), _tend(on)
    for x, y in ((a.du_dt, b.du_dt), (a.dT_dt, b.dT_dt), (a.dp_s_dt, b.dp_s_dt)):
        assert jnp.array_equal(x.data, y.data)


def _variable_mesh():
    lat = np.asarray(MESH.latCell)
    rho = np.minimum(1.0, 0.05 + 1.9 * np.exp(-((lat - 0.5) / 0.4) ** 2))
    return MESH._replace(meshDensity=jnp.asarray(rho))


def test_edge_damping_scales_follow_density_under_the_cap():
    mesh = _variable_mesh()
    cfg = MPASPrimitiveEquationConfig(edge_scaled_damping=True,
                                      damping_ref_stiffness=damping_reference_stiffness(mesh))
    f2, f4 = edge_damping_scales(mesh, cfg)
    rho = np.asarray(mesh.meshDensity)
    rho_e = 0.5 * (rho[np.asarray(C1)] + rho[np.asarray(C2)])
    # the mesh is geometrically uniform, so the stiffness cap (not the nominal
    # density spacing) sets the coarse edges' factor
    assert float(np.max(np.asarray(f2))) > 1.2                      # coarse edges damp more
    assert np.all(np.asarray(f2) <= rho_e ** -0.5 * (1 + 1e-6))
    assert np.all(np.asarray(f4) <= rho_e ** -1.0 * (1 + 1e-6))
    np.testing.assert_allclose(np.asarray(f4), np.asarray(f2) ** 2, rtol=1e-6)
    with pytest.raises(ValueError, match="damping_ref_stiffness"):
        edge_damping_scales(mesh, cfg._replace(damping_ref_stiffness=0.0))
    # raw p_s: _state's p_s is near the balanced state, where the balanced form is ~0
    off = _damped(MPASPrimitiveEquationConfig(vertical_form="as83", ps_del4_t_ref_K=0.0))
    on = off._replace(edge_scaled_damping=True,
                      damping_ref_stiffness=cfg.damping_ref_stiffness)
    a, b = (mpas_pe_tendencies(_state(), mesh, SIGMA, c, dt=DT) for c in (off, on))
    assert not jnp.allclose(a.du_dt.data, b.du_dt.data)
    assert not jnp.allclose(a.dT_dt.data, b.dT_dt.data)
    assert not jnp.allclose(a.dp_s_dt.data, b.dp_s_dt.data)


def test_edge_damping_cap_binds_on_a_stiff_edge():
    cfg = MPASPrimitiveEquationConfig(edge_scaled_damping=True,
                                      damping_ref_stiffness=0.5 * damping_reference_stiffness(MESH))
    f2, _ = edge_damping_scales(_variable_mesh(), cfg)
    assert float(jnp.min(f2)) < 1.0                                  # cap below density factor


@pytest.mark.parametrize("field", ["tracer_horizontal_scheme", "K_h_pressure_surfaces",
                                   "edge_scaled_damping"])
def test_legacy_vertical_form_refuses_the_new_options(field):
    val = {"tracer_horizontal_scheme": "flux_fct"}.get(field, True)
    cfg = MPASPrimitiveEquationConfig(vertical_form="legacy", K_h=1.0e5,
                                      damping_ref_stiffness=1.0, **{field: val})
    with pytest.raises(ValueError, match="shared PE core only"):
        mpas_pe_tendencies(_state(), MESH, SIGMA, cfg, dt=DT)


# ---------------------------------------------------------------- MPI
def test_mpi_halo_depth_and_refusal():
    from legoesm.parallel.voronoi_mpi import make_voronoi_mpi_step, required_halo_depth
    assert required_halo_depth("flux_fct") == 3 and required_halo_depth("advective") == 2
    cfg = MPASPrimitiveEquationConfig(tracer_horizontal_scheme="flux_fct")
    with pytest.raises(ValueError, match="complete halo rings"):
        make_voronoi_mpi_step(SimpleNamespace(config=cfg),
                              SimpleNamespace(complete_cell_rings=1), SIGMA)


def test_spmd_step_refuses_flux_fct():
    from legoesm.parallel.sharded_dynamics import make_voronoi_sharded_step
    cfg = MPASPrimitiveEquationConfig(tracer_horizontal_scheme="flux_fct")
    with pytest.raises(ValueError, match="not certified"):
        make_voronoi_sharded_step(SimpleNamespace(config=cfg, step=None),
                                  SimpleNamespace(n_devices=2, mesh=object()))


# ---------------------------------------------------------------- decks
_AMIP = pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"
_DECKS = {
    "amip_production_flux_fct.yaml": ("amip_production.yaml",
                                      {"mpas_tracer_horizontal_scheme": "flux_fct"}),
    "amip_production_kh_pressure.yaml": ("amip_production.yaml",
                                         {"mpas_kh_pressure_surfaces": True}),
    "amip_production_edge_damping.yaml": ("amip_production_saved_mesh.yaml",
                                          {"mpas_edge_scaled_damping": True}),
}


def _cfg(deck):
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    p.set_defaults(**load_yaml_config(deck, p))
    return run_amip.build_config_from_args(p.parse_args([]))


def _errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as exc:
        return set(str(exc).splitlines())
    return set()


@pytest.mark.parametrize("name", _DECKS)
def test_deck_differs_from_its_base_only_in_its_row(name):
    from legoesm.driver.run_config_yaml import read_yaml_with_includes
    base_name, rows = _DECKS[name]
    base, deck = read_yaml_with_includes(_AMIP / base_name), read_yaml_with_includes(_AMIP / name)
    assert {k for k in base.keys() | deck.keys() if base.get(k) != deck.get(k)} == set(rows)
    assert all(deck[k] == v for k, v in rows.items())


@pytest.mark.parametrize("name", _DECKS)
def test_deck_reaches_the_dycore_and_validates(name):
    from legoesm.driver.component_factory import create_atmosphere_dycore
    base_name, rows = _DECKS[name]
    base, cfg = _cfg(_AMIP / base_name), _cfg(_AMIP / name)
    assert _errors(cfg) <= _errors(base)
    m = create_atmosphere_dycore(cfg, MESH, SIGMA).config
    assert m.vertical_form == "as83"
    if "mpas_tracer_horizontal_scheme" in rows:
        assert m.tracer_horizontal_scheme == "flux_fct"
        assert (m.fct_smoothing_width, m.fct_upwind_width_ms) == (1.0e-4, 1.0e-3)
    elif "mpas_kh_pressure_surfaces" in rows:
        assert m.K_h_pressure_surfaces and m.K_h > 0.0
    else:
        assert m.edge_scaled_damping and m.damping_ref_stiffness > 0.0
        with pytest.raises(ValueError, match="meshDensity"):
            create_atmosphere_dycore(
                cfg, MESH._replace(meshDensity=0.5 * jnp.ones(MESH.nCells)), SIGMA)


def test_validate_strict_refuses_bad_settings():
    prod = _cfg(_AMIP / "amip_production.yaml")
    d = prod.dycore
    for repl, word in (({"mpas_tracer_horizontal_scheme": "fct"}, "mpas_tracer_horizontal_scheme"),
                       ({"mpas_fct_smoothing_width": -1.0}, "mpas_fct_smoothing_width"),
                       ({"mpas_fct_smoothing_width": 8.0}, "sqrt(5)-1"),
                       ({"mpas_fct_upwind_width_ms": float("nan")}, "mpas_fct_upwind_width_ms"),
                       ({"mpas_damping_exp_del4": -1.0}, "mpas_damping_exp_del4"),
                       ({"mpas_ps_del4_t_ref_K": -1.0}, "mpas_ps_del4_t_ref_K"),
                       ({"mpas_ps_del4_t_ref_K": 30.0}, ">= 100 K"),
                       ({"mpas_ps_del4_t_ref_K": 0.0, "vertical_form": "legacy"},
                        "shared PE core only"),
                       ({"mpas_kh_pressure_surfaces": True, "vertical_form": "legacy"},
                        "shared PE core only")):
        errs = _errors(prod._replace(dycore=d._replace(**repl))) - _errors(prod)
        assert any(word in e for e in errs), (repl, errs)


def test_cli_flags_round_trip():
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    cfg = run_amip.build_config_from_args(p.parse_args([
        "--mpas-tracer-horizontal-scheme", "flux_fct", "--mpas-fct-smoothing-width", "0",
        "--mpas-fct-upwind-width-ms", "0.01",
        "--mpas-kh-pressure-surfaces", "--mpas-edge-scaled-damping",
        "--mpas-damping-exp-del2", "1.5", "--mpas-damping-exp-del4", "3.0",
        "--mpas-ps-del4-t-ref-k", "275"]))
    assert cfg.dycore.mpas_ps_del4_t_ref_K == 275.0
    d = cfg.dycore
    assert d.mpas_fct_upwind_width_ms == 0.01
    assert (d.mpas_tracer_horizontal_scheme, d.mpas_fct_smoothing_width,
            d.mpas_kh_pressure_surfaces, d.mpas_edge_scaled_damping,
            d.mpas_damping_exp_del2, d.mpas_damping_exp_del4) == (
        "flux_fct", 0.0, True, True, 1.5, 3.0)


# ------------------------------------------------- surface-pressure del4 at rest
def _rest(t0, terrain_m=2000.0):
    s = _state(terrain_m=terrain_m, tracers=False)
    return s._replace(u=s.u.replace(data=jnp.zeros_like(s.u.data)),
                      T=s.T.replace(data=jnp.full_like(s.T.data, t0)),
                      p_s=s.p_s.replace(data=1.0e5 * jnp.exp(
                          -s.phis.data / (constants.R_d * t0))))


def test_ps_del4_leaves_the_balanced_state_at_t_ref():
    cfg = MPASPrimitiveEquationConfig(vertical_form="as83", nu_del4_ps=1.0e16)
    raw = _tend(cfg._replace(ps_del4_t_ref_K=0.0), _rest(288.0)).dp_s_dt.data
    new = _tend(cfg._replace(ps_del4_t_ref_K=288.0), _rest(288.0)).dp_s_dt.data
    assert float(jnp.abs(raw).max()) > 0.0                # raw p_s diffusion moves it
    assert float(jnp.abs(new).max()) < _REST_RATIO * float(jnp.abs(raw).max())


def test_ps_del4_keeps_the_global_mass():
    s = _state(tracers=False)
    s = s._replace(u=s.u.replace(data=jnp.zeros_like(s.u.data)))
    cfg = MPASPrimitiveEquationConfig(vertical_form="as83", nu_del4_ps=1.0e16)
    d = _tend(cfg._replace(ps_del4_t_ref_K=288.0), s).dp_s_dt.data
    a = jnp.asarray(MESH.areaCell)
    assert float(jnp.abs(jnp.sum(a * d))) < _MASS_RATIO * float(jnp.sum(a * jnp.abs(d)))


def test_ps_del4_is_bitwise_raw_on_flat_terrain():
    s = _state(terrain_m=0.0)
    rng = np.random.default_rng(3)
    s = s._replace(p_s=s.p_s.replace(
        data=s.p_s.data + jnp.asarray(500.0 * rng.standard_normal(MESH.nCells))))
    cfg = MPASPrimitiveEquationConfig(vertical_form="as83", nu_del4_ps=1.0e16)
    a = _tend(cfg._replace(ps_del4_t_ref_K=0.0), s)
    b = _tend(cfg._replace(ps_del4_t_ref_K=288.0), s)
    off = _tend(cfg._replace(nu_del4_ps=0.0), s)
    assert not jnp.array_equal(a.dp_s_dt.data, off.dp_s_dt.data)     # the filter acts
    for x, y in ((a.du_dt, b.du_dt), (a.dT_dt, b.dT_dt), (a.dp_s_dt, b.dp_s_dt),
                 (a.tracer_tendencies["q_v"], b.tracer_tendencies["q_v"])):
        assert jnp.array_equal(x.data, y.data)


def test_ps_del4_refuses_bad_t_ref_at_the_core():
    cfg = MPASPrimitiveEquationConfig(vertical_form="as83", nu_del4_ps=1.0e16)
    for bad in (30.0, -300.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=">= 100 K"):
            _tend(cfg._replace(ps_del4_t_ref_K=bad), _rest(288.0))
    with pytest.warns(UserWarning, match="acts on the shared PE core only"):
        mpas_pe_tendencies(_rest(288.0), MESH, SIGMA, cfg, dt=DT, vertical_form="legacy")
    with pytest.raises(ValueError, match="legacy MPAS body"):
        mpas_pe_tendencies(_rest(288.0), MESH, SIGMA, cfg._replace(ps_del4_t_ref_K=275.0),
                           dt=DT, vertical_form="legacy")


# Measured 2026-12-17: rest ratio 4.4e-6 (288 K), 3.6e-6 (250 K); mass ratio 7.3e-9 new,
# 2.7e-8 raw.  Tolerances voted (me/GLM/codex): 1e-4 (a/b/a), 1e-7 (b/b/b).
_REST_RATIO = 1.0e-4
_MASS_RATIO = 1.0e-7
