"""The SPEEDY core adds the physics increment to both leapfrog levels BEFORE the
dynamics (speedy_pe._physics_first)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis
from legoesm.grids.vertical import create_sigma_coordinate

NLEV, DT = 5, 2700.0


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


def _tendency(state, **spectral):
    """A physics tendency: zero except the given spectral arrays [1/s]."""
    zero = {k: getattr(state, k).replace(data=jnp.zeros_like(getattr(state, k).data))
            for k in ("vor_hat", "div_hat", "T_hat", "lnps_hat")}
    return state._replace(tracers={}, **{**zero, **{
        k: getattr(state, k).replace(data=v) for k, v in spectral.items()}})


def test_strongly_damped_waves_in_a_strong_wind_do_not_grow(setup):
    """Physics takes 90 % of every short wave per step; the wind turns zonal
    wavenumber 18 by 0.38 per step.  With the increment added after the
    dynamics these waves grew by 1.1 to 1.2 per step."""
    grid, sigma, cfg, ops, state = setup
    ls, ms = np.asarray(grid.ls), np.asarray(grid.ms)
    short = jnp.asarray(ls >= 5)[:, None]

    def damping(st, *_):
        return _tendency(st, vor_hat=-0.9 / DT * short * st.vor_hat.data,
                         div_hat=-0.9 / DT * short * st.div_hat.data,
                         T_hat=-0.9 / DT * short * st.T_hat.data)

    i = np.flatnonzero((ls == 20) & (ms == 18))[0]
    sign = 1e-10 * (-1.0) ** np.arange(NLEV)
    start = state._replace(vor_hat=state.vor_hat.replace(
        data=state.vor_hat.data.at[i].add(sign)))
    step = jax.jit(lambda c: sp.speedy_leapfrog_step(c, grid, sigma, ops, cfg, DT,
                                                     damping))
    carry = sp.speedy_startup(start, grid, sigma, ops, cfg, DT, damping)
    for _ in range(40):
        carry = step(carry)
    # wavenumber 18 only: the background adjusts a little in its zonal mean
    left = float(np.abs(np.asarray(carry.curr.vor_hat.data)[ms == 18]).max()) / 1e-10
    print("SHORT_WAVES_LEFT", left)
    assert left < 0.1


def test_a_step_with_physics_is_a_step_from_the_updated_levels(setup):
    grid, sigma, cfg, ops, state = setup
    rng = np.random.default_rng(0)
    real = np.asarray(grid.ms) == 0

    def noise(size):
        x = rng.normal(size=(real.size, NLEV)) + 1j * rng.normal(size=(real.size, NLEV))
        x = np.where(real[:, None], x.real, x) / (1.0 + np.asarray(grid.ls)[:, None])
        return jnp.asarray(size * np.where(np.asarray(grid.ls)[:, None] == 0, 0.0, x))

    ph = _tendency(state, vor_hat=noise(1e-9), div_hat=noise(1e-10), T_hat=noise(1e-4))
    carry = sp.speedy_startup(state, grid, sigma, ops, cfg, DT)
    got = sp.speedy_leapfrog_step(carry, grid, sigma, ops, cfg, DT, physics_tend=ph)
    moved = [st._replace(**{k: getattr(st, k).replace(
        data=getattr(st, k).data + DT * getattr(ph, k).data)
        for k in ("vor_hat", "div_hat", "T_hat")}) for st in (carry.prev, carry.curr)]
    want = sp.speedy_leapfrog_step(sp.speedy_carry(*moved, grid, sigma.dsigma), grid,
                                   sigma, ops, cfg, DT)
    dry = sp.speedy_leapfrog_step(carry, grid, sigma, ops, cfg, DT)
    for level in ("prev", "curr"):
        for k in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
            x, y, z = (np.asarray(getattr(getattr(c, level), k).data)
                       for c in (got, want, dry))
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-11 * np.abs(y).max())
            if k in ("vor_hat", "T_hat"):
                assert np.abs(x - z).max() > 1e-6 * np.abs(y).max()
