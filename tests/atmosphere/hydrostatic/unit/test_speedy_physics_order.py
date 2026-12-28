"""The SPEEDY core adds the physics before the dynamics: the increment on level
n, moved back by one step of the wind on the older level, and the tracer sources
at the start of the transport (speedy_pe._physics_first, speedy_tracer_step)."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis, sh_synthesis
from legoesm.grids.vertical import create_sigma_coordinate

NLEV, DT, WAVE = 5, 2700.0, (20, 18)      # the wind turns the wave by 0.36 per step


@pytest.fixture(scope="module")
def setup():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    grid, sigma = create_gaussian_grid(21), create_sigma_coordinate(NLEV)
    cfg = sp.SpeedyDycoreConfig(
        rob=0.06, wil=1.0, tref_surface=300.0, tref_sigma_floor=1.0,
        pe_smoothing=(2 * DT, 1.9e17, 2, 0.0, 8))
    # balanced rotation of 50 m/s over isothermal air: an exact steady state
    u0, T, a = 50.0, 280.0, float(grid.radius)
    omega = float(jnp.max(jnp.abs(grid.f / (2.0 * jnp.sin(grid.lat2d)))))
    lnps = jnp.log(1e5) - (a * omega * u0 + 0.5 * u0 ** 2) * jnp.sin(
        grid.lat2d) ** 2 / (cfg.rgas * T)
    layers = jnp.ones((1, NLEV))
    rest = sp.speedy_rest_state(grid, sigma, cfg=cfg)
    state = rest._replace(
        tracers={}, lnps_hat=rest.lnps_hat.replace(data=sh_analysis(grid, lnps)),
        T_hat=rest.T_hat.replace(data=sh_analysis(
            grid, jnp.full(grid.lat2d.shape, T))[:, None] * layers),
        vor_hat=rest.vor_hat.replace(data=sh_analysis(
            grid, 2.0 * u0 / a * jnp.sin(grid.lat2d))[:, None] * layers))
    yield grid, sigma, cfg, sp.speedy_operators(grid, sigma, cfg), state
    set_policy(old)


def _tendency(state, tracers=None, **spectral):
    """A physics tendency: zero except the given spectral and tracer arrays [1/s]."""
    zero = {k: getattr(state, k).replace(data=jnp.zeros_like(getattr(state, k).data))
            for k in ("vor_hat", "div_hat", "T_hat", "lnps_hat")}
    return state._replace(tracers=tracers or {}, **{**zero, **{
        k: getattr(state, k).replace(data=v) for k, v in spectral.items()}})


def _mode(grid):
    return int(np.flatnonzero((np.asarray(grid.ls) == WAVE[0])
                              & (np.asarray(grid.ms) == WAVE[1]))[0])


def test_strongly_damped_waves_in_a_strong_wind_do_not_grow(setup):
    """Physics takes 90 % of every short wave per step.  With the increment
    added after the dynamics these waves grew by 1.1 to 1.2 per step."""
    grid, sigma, cfg, ops, state = setup
    short = jnp.asarray(np.asarray(grid.ls) >= 5)[:, None]

    def damping(st, *_):
        return _tendency(st, vor_hat=-0.9 / DT * short * st.vor_hat.data,
                         div_hat=-0.9 / DT * short * st.div_hat.data,
                         T_hat=-0.9 / DT * short * st.T_hat.data)

    start = state._replace(vor_hat=state.vor_hat.replace(
        data=state.vor_hat.data.at[_mode(grid)].add(
            1e-10 * (-1.0) ** np.arange(NLEV))))
    step = jax.jit(lambda c: sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, DT,
                                                     damping))
    carry = sp.speedy_startup(start, grid, sigma, ops, cfg, DT, damping)
    for _ in range(40):
        carry = step(carry)
    # its zonal wavenumber only: the background adjusts a little in its zonal mean
    left = np.abs(np.asarray(carry.curr.vor_hat.data)[
        np.asarray(grid.ms) == WAVE[1]]).max() / 1e-10
    print("SHORT_WAVES_LEFT", left)
    assert left < 0.1


def test_an_increment_travels_like_the_same_wave_in_the_start_state(setup):
    """A vorticity wave put in by the physics of one step moves on like the
    wave that was there from the start (measured 4 %: the semi-implicit terms
    take the first step over 2 dt).  With the same increment on both levels,
    before or after the dynamics, it was off by 37 %.  Almost no del^4 here: an
    increment gets two steps of it on entering, not one."""
    grid, sigma, cfg, _, state = setup
    cfg = cfg._replace(pe_smoothing=(2 * DT, 1.9e13, 2, 0.0, 8))
    ops = sp.speedy_operators(grid, sigma, cfg)
    i, size = _mode(grid), 1e-9
    wave = jnp.zeros_like(state.vor_hat.data).at[i].set(size)
    step = jax.jit(lambda c, ph: sp.speedy_leapfrog_step(
        c, grid, sigma, ops, cfg, DT, physics_tend=ph))
    none, kick = _tendency(state), _tendency(state, vor_hat=wave / DT)

    def track(carry, ph):
        out = []
        for _ in range(5):
            out.append(complex(carry.curr.vor_hat.data[i, 2]) / size)
            carry, ph = step(carry, ph), none
        return np.array(out)
    there = track(sp.speedy_startup(state._replace(vor_hat=state.vor_hat.replace(
        data=state.vor_hat.data + wave)), grid, sigma, ops, cfg, DT), none)
    put_in = track(step(sp.speedy_startup(state, grid, sigma, ops, cfg, DT), none), kick)
    # ``there`` starts one step after its start state, ``put_in`` at the kick
    error = np.abs(put_in[1:] / there[:-1] - 1.0)
    print("INCREMENT_ERROR", error)
    assert np.abs(there).min() > 0.5 and np.abs(np.angle(there[0])) > 0.3
    assert error.max() < 0.06


def test_a_tracer_source_travels_like_the_same_tracer_in_the_start_state(setup):
    grid, sigma, cfg, ops, state = setup
    one = jnp.ones((*grid.lat2d.shape, NLEV))
    extra = 0.3 * jnp.cos(grid.lat2d)[..., None] ** 4 * jnp.cos(
        5 * grid.lon2d)[..., None] * one
    there = sp.speedy_startup(state._replace(tracers={"dust": one + extra}), grid,
                              sigma, ops, cfg, DT)
    put_in = sp.speedy_startup(
        state._replace(tracers={"dust": one}), grid, sigma, ops, cfg, DT,
        physics_tend=_tendency(state, tracers={"dust": extra / DT}))
    np.testing.assert_allclose(put_in.curr.tracers["dust"],
                               there.curr.tracers["dust"], rtol=1e-12)


def test_the_buoyancy_sees_the_mixing_ratios_of_the_transported_masses(setup):
    """Uniform loss of cloud water and gain of air of the local composition: on
    both levels the ratios are the tracer masses after the sources over the air
    after the sources."""
    grid, sigma, cfg, ops, state = setup
    one = jnp.ones((*grid.lat2d.shape, NLEV))
    wet = state._replace(tracers={"q_v": 0.01 * one, "q_c": 0.002 * one})
    ph = _tendency(state, tracers={"q_c": -0.001 / DT * one}, lnps_hat=sh_analysis(
        grid, jnp.full(grid.lat2d.shape, 0.003 / DT)))
    prev, curr, _, _ = sp._physics_first(
        ph, wet, wet, sp._quadrature_mass(wet.lnps_hat.data, grid), grid, ops, cfg, DT)
    src, _, local = sp.speedy_physics_air_sources(ph, wet, grid, ops)
    air = jnp.exp(sh_synthesis(grid, curr.lnps_hat.data))[..., None] * ops.dhs
    for k, mass in sp.speedy_tracer_mass(wet, grid, ops.dhs).items():
        want = (mass + DT * (src.get(k, 0.0) + wet.tracers[k] * local)) / air
        for level in (prev, curr):
            np.testing.assert_allclose(level.tracers[k], want, rtol=1e-10)


def _growth(coupling, G, w, physics, beta=None):
    """Largest growth per step of one wave in the leapfrog (filter 0.06): (wind,
    temperature) on two levels, with ``beta`` also the moisture, a tracer that
    steps forward.  ``G`` gravity phase (semi-implicit) and ``w`` turn by the
    wind (explicit) per step; ``physics(level n, moisture)`` its increments."""
    x = np.eye(4 if beta is None else 5, dtype=complex)
    A, B, q = x[:2], x[2:4], x[4:]
    c, dq = physics(B, q)
    first = coupling != "after"
    back = 1 - 1j * w - w * w / 2 if coupling == "moved back" else 1.0
    A1, B1 = (A + back * c, B + c) if first else (A, B)
    S = -1j * G * np.array([[0, 1], [1, 0]])
    N = np.linalg.solve(np.eye(2) - S, A1 + S @ A1 + 2j * w * B1)
    F = B1 + 0.06 * (A1 - 2 * B1 + N)
    if not first:
        F, N = F + c, N + c
    rows = [F, N]
    if beta is not None:
        turn, lift = np.arcsin(w), 0.5j * beta * G
        # the vapour left evenly over the transport's sub-steps, now at its start
        sink = np.exp(1j * turn) if coupling == "moved back" else (
            np.sinc(turn / 2 / np.pi) * np.exp(0.5j * turn))
        rows.append(np.exp(1j * turn) * (q + lift * B[:1]) + sink * dq + lift * N[:1])
    return np.abs(np.linalg.eigvals(np.concatenate(rows))).max()


@pytest.mark.parametrize("coupling, damped, saturated", [
    ("after", (1.035, 1.373, 1.953), (0.991, 0.991, 1.061)),
    ("before", (1.000, 0.996, 0.979), (1.022, 1.039, 1.066)),
    ("moved back", (1.000, 0.996, 0.988), (1.001, 1.002, 1.003))])
def test_linear_model_of_the_couplings(coupling, damped, saturated):
    """The table of docs/speedy_dycore.md."""
    share, both = np.linspace(0, 1, 6), (-1, 1)

    def condense(ga):      # all supersaturation q - ga T becomes heat
        def physics(B, q):
            h = (q - ga * B[1:]) / (1 + ga)
            return np.concatenate([0 * h, h]), -h
        return physics
    got = [max(_growth(coupling, G, s * w, lambda B, q: (-np.diag(m) @ B, None))
               for G in (0.0, 0.05, 0.1) for s in both
               for m in itertools.product(share, share)) for w in (0.2, 0.45, 0.8)]
    np.testing.assert_allclose(got, damped, atol=6e-4)
    got = [max(_growth(coupling, 0.2, s * w, condense(ga), beta) for s in both
               for beta in (0.3, 0.6, 0.8, 0.9) for ga in (0.3, 1.0, 2.0, 3.0))
           for w in (0.1, 0.2, 0.4)]
    np.testing.assert_allclose(got, saturated, atol=6e-4)
