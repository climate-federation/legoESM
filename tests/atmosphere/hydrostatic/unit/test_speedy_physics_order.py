"""The SPEEDY core adds the physics before the dynamics: the increment on level
n, moved back by one step of the wind on the older level, and the tracer sources
at the start of the transport (speedy_pe._physics_first, speedy_tracer_step)."""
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
    """Uniform loss of cloud water: on both levels the ratios are the tracer
    masses after the source over the air after the source."""
    grid, sigma, cfg, ops, state = setup
    one = jnp.ones((*grid.lat2d.shape, NLEV))
    wet = state._replace(tracers={"q_v": 0.01 * one, "q_c": 0.002 * one})
    ph = _tendency(state, tracers={"q_c": -0.001 / DT * one})
    prev, curr, _, _ = sp._physics_first(
        ph, wet, wet, sp._quadrature_mass(wet, grid), grid, ops, cfg, DT)
    src = sp.speedy_physics_air_sources(ph, wet, grid, ops)[0]
    air = jnp.exp(sh_synthesis(grid, curr.lnps_hat.data))[..., None] * ops.dhs
    for k, mass in sp.speedy_tracer_mass(wet, grid, ops.dhs).items():
        want = (mass + DT * src.get(k, 0.0)) / air
        for level in (prev, curr):
            np.testing.assert_allclose(level.tracers[k], want, rtol=1e-10)
