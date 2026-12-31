"""Spectral NH core: vertical transport of theta in the sound loop (#3459).

The centred two-level difference cannot see a saw-tooth from level to level;
``theta_vertical_transport="upwind3"`` puts theta on the mass flux that moves
the density, with MPAS-A's upwind-biased interface values.
"""
import argparse

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import spectral_nh as nh
from legoesm.grids.gaussian import sh_synthesis_3d
from tests.atmosphere.nonhydrostatic.unit.test_spectral_nh_full_split_2823 import probe

NLEV = 16
UP = nh.SpectralNHConfig(theta_vertical_transport="upwind3")
CENTRED = nh.SpectralNHConfig(theta_vertical_transport="centred")


class _Heights:
    dz = jnp.full(NLEV, 500.0)
    dz_half = jnp.full(NLEV - 1, 500.0)


def _update(config, theta, omega, rho, J, dt=2.0):
    """One substep as the kernels do it: continuity, then theta."""
    half = 0.5 * (rho[..., :-1] + rho[..., 1:])
    flux = jnp.pad(half * omega[..., 1:-1], ((0, 0), (0, 0), (1, 1)))
    rho_new = rho - dt * (flux[..., :-1] - flux[..., 1:]) / _Heights.dz / J[..., None]
    theta_new = nh._theta_vertical_update(
        theta, theta, omega, flux, rho_new, dt, _Heights(), J, config)
    return theta_new, rho_new


def _energy(theta, rho, J):
    """Internal energy of each column [J/m2]."""
    exner = (constants.R_d * rho * theta / constants.p_ref) ** (
        constants.R_d / constants.c_vd)
    return (constants.c_vd * rho * theta * exner * _Heights.dz).sum(-1) * J


def _heating(config, theta, omega, rho, rho_new, J):
    """The returned heat [K/s] of one substep; zero for "centred"."""
    if config.theta_vertical_transport == "centred":
        return jnp.zeros_like(theta)
    half = 0.5 * (rho[..., :-1] + rho[..., 1:])
    flux = jnp.pad(half * omega[..., 1:-1], ((0, 0), (0, 0), (1, 1)))
    upwind = (nh._theta_interface_flux(
        theta, flux, config.theta_coef_3rd_order, _Heights(), config)
        - nh._theta_interface_flux(theta, flux, 0.0, _Heights(), config))
    exner = nh._exner(rho_new * theta)
    return nh._theta_upwind_heating(upwind, exner, rho_new, J, _Heights.dz)


def _random_column(seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    theta = 300.0 + 20.0 * jax.random.normal(k[0], (3, 4, NLEV))
    omega = jax.random.normal(k[1], (3, 4, NLEV + 1)).at[..., (0, -1)].set(0.0)
    rho = 1.0 + 0.1 * jax.random.uniform(k[2], (3, 4, NLEV))
    J = 0.9 + 0.1 * jax.random.uniform(k[3], (3, 4))
    return theta, omega, rho, J


@pytest.mark.parametrize("config,closes", [(UP, True), (CENTRED, False)])
def test_mass_weighted_theta_changes_only_through_lid_and_ground(config, closes):
    theta, omega, rho, J = _random_column()
    theta_new, rho_new = _update(config, theta, omega, rho, J)
    source = rho_new * _heating(config, theta, omega, rho, rho_new, J)
    budget = ((rho_new * theta_new - rho * theta - 2.0 * source) * _Heights.dz).sum(-1)
    moved = np.abs(rho_new * theta_new - rho * theta).max() * 500.0
    residual = float(np.abs(budget).max() / moved)
    assert (residual < 1e-12) if closes else (residual > 1e-2), residual


@pytest.mark.parametrize("w", [2.0, -2.0])             # rising and sinking
@pytest.mark.parametrize("config,damps", [(UP, True), (CENTRED, False)])
def test_a_saw_tooth_from_level_to_level_is_removed(config, damps, w):
    """Uniform density and moving air, theta alternating about a straight
    profile: what the centred difference leaves untouched."""
    saw = 5.0 * (-1.0) ** jnp.arange(NLEV)
    theta = jnp.broadcast_to(400.0 - 4.0 * jnp.arange(NLEV) + saw, (1, 1, NLEV))
    omega = jnp.full((1, 1, NLEV + 1), w).at[..., (0, -1)].set(0.0)
    rho, J = jnp.ones((1, 1, NLEV)), jnp.ones((1, 1))
    t = theta
    for _ in range(100):
        t, _ = _update(config, t, omega, rho, J)

    def alternating(x):
        d2 = x[..., 2:] - 2.0 * x[..., 1:-1] + x[..., :-2]
        return float(jnp.abs(d2[..., 3:-3]).mean()) / 4.0

    # the upwind part alone removes it, at 4 coef |w| / (3 dz) per second
    assert UP.theta_coef_3rd_order == 0.25              # MPAS-A's value
    rate = 4.0 * 0.25 * 2.0 / (3.0 * 500.0) if damps else 0.0
    np.testing.assert_allclose(alternating(t) / alternating(theta),
                               (1.0 - rate * 2.0) ** 100, rtol=0.02)


def test_straight_profile_is_advected_exactly_and_rest_is_exact():
    """Over a mountain (J = 0.8), and with theta' returned, not theta."""
    theta = jnp.broadcast_to(400.0 - 4.0 * jnp.arange(NLEV), (1, 1, NLEV)) * 1.0
    omega = jnp.full((1, 1, NLEV + 1), 2.0).at[..., (0, -1)].set(0.0)
    J = jnp.full((1, 1), 0.8)
    rho = jnp.ones((1, 1, NLEV))
    flux = omega * 1.0                                   # rho = 1
    rho_new = rho - 2.0 * (flux[..., :-1] - flux[..., 1:]) / _Heights.dz / 0.8
    perturbation = theta - 300.0
    out = nh._theta_vertical_update(
        theta, perturbation, omega, flux, rho_new, 2.0, _Heights(), J, UP)
    change = (out - perturbation) / 2.0                  # K/s
    # -(omega / J) dtheta/dz*: rising at 2 m/s where theta grows 4 K per 500 m
    exact = -2.0 / 0.8 * 4.0 / 500.0
    np.testing.assert_allclose((change * rho_new)[..., 1:-1], exact, rtol=1e-10)
    # the cells at the lid and the ground have one face: half the gradient
    np.testing.assert_allclose((change * rho_new)[..., (0, -1)], 0.5 * exact, rtol=1e-10)
    rng = _random_column()
    theta_rest, _ = _update(UP, rng[0], 0.0 * rng[1], rng[2], rng[3])
    np.testing.assert_array_equal(theta_rest, rng[0])


@pytest.mark.parametrize("w", [2.0, -2.0])
def test_a_curved_profile_is_transported_by_theta_itself_at_fourth_order(w):
    """theta cubic in height (exact for 4th-order interface values, not for
    2nd-order ones); theta' of another shape only receives the change."""
    k = jnp.arange(NLEV)
    theta = jnp.broadcast_to(400.0 - 0.05 * k ** 3, (1, 1, NLEV))
    perturbation = jax.random.normal(jax.random.PRNGKey(2), (1, 1, NLEV))
    omega = jnp.full((1, 1, NLEV + 1), w).at[..., (0, -1)].set(0.0)
    out = nh._theta_vertical_update(
        theta, perturbation, omega, omega, jnp.ones((1, 1, NLEV)), 2.0,
        _Heights(), jnp.ones((1, 1)), UP)
    dtheta_dz = 0.05 * 3.0 * k ** 2 / 500.0             # level 0 is the top
    ones = jnp.ones((1, 1, NLEV))
    returned = _heating(UP, theta, omega, ones, ones, jnp.ones((1, 1)))
    np.testing.assert_allclose(((out - perturbation) / 2.0 - returned)[..., 2:-2],
                               (-w * dtheta_dz)[None, None, 2:-2], rtol=1e-9)


@pytest.mark.parametrize("width", [1.0e-3, 0.0])
def test_gradient_of_the_upwind_transport(width):
    theta, omega, rho, J = _random_column(1)
    config = UP._replace(theta_upwind_width_flux=width)

    def loss(a):
        return jnp.sum(_update(config, theta, a * omega, rho, J)[0] ** 2) * 1e-3

    g = float(jax.grad(loss)(1.0))
    fd = float((loss(1.0 + 1e-6) - loss(1.0 - 1e-6)) / 2e-6)
    assert g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-5)


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_the_model_steps_theta_on_both_vertical_paths(semi_implicit):
    """One step of a disturbed flow: the choice changes theta' on both sound
    kernels, keeps dry mass, and the step's gradient is finite and not zero."""
    out = {}
    for scheme in ("centred", "upwind3"):
        core = probe.Spectral(argparse.Namespace(
            size=10, nlev=10, u0=20.0, ic="balanced", noise=0.0,
            set=[f"semi_implicit_acoustic={semi_implicit}",
                 f"theta_vertical_transport={scheme}"]))
        s = core.state0
        for _ in range(3):
            s = core.model.step(s, 5.0)
        out[scheme] = (core, s)
    theta = {k: sh_synthesis_3d(c.grid, s.theta_prime_hat.data) for k, (c, s) in out.items()}
    # the choice moves theta' by a visible part of what the steps move it
    start = sh_synthesis_3d(out["centred"][0].grid,
                            out["centred"][0].state0.theta_prime_hat.data)
    share = float(jnp.abs(theta["upwind3"] - theta["centred"]).max()
                  / jnp.abs(theta["centred"] - start).max())
    print("difference of the two schemes over the change in three steps:", share)
    assert 1e-3 < share < 1.0
    core, s = out["upwind3"]
    np.testing.assert_allclose(core.model.compute_dry_mass(s),
                               core.model.compute_dry_mass(core.state0), rtol=1e-12)

    def loss(a):
        s0 = core.state0._replace(w_hat=core.state0.w_hat.replace(
            data=a * s.w_hat.data))
        t = core.model.step(s0, 5.0).theta_prime_hat.data
        return jnp.sum(jnp.abs(t - core.state0.theta_prime_hat.data) ** 2)

    g = float(jax.grad(loss)(1.0))
    fd = float((loss(1.0 + 1e-4) - loss(1.0 - 1e-4)) / 2e-4)
    assert g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_stretched_levels_are_refused():
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="rest", noise=0.0, set=[]))
    hc = core.hc._replace(dz=core.hc.dz * jnp.linspace(1.2, 0.8, 10))
    config = core.model.config._replace(theta_vertical_transport="upwind3")
    with pytest.raises(ValueError, match="uniform"):
        nh.SpectralCompressibleEulerModel(core.grid, hc, core.tm, config)
    nh.SpectralCompressibleEulerModel(                   # the way out it names
        core.grid, hc, core.tm,
        core.model.config._replace(theta_vertical_transport="centred"))


@pytest.mark.parametrize("bad", [dict(theta_coef_3rd_order=-0.25),
                                 dict(theta_coef_3rd_order=1.5),
                                 dict(theta_coef_3rd_order=float("nan")),
                                 dict(theta_upwind_width_flux=-1.0)])
def test_upwind_parameters_out_of_range_are_refused(bad):
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="rest", noise=0.0, set=[]))
    config = core.model.config._replace(theta_vertical_transport="upwind3", **bad)
    with pytest.raises(ValueError, match=next(iter(bad))):
        nh.SpectralCompressibleEulerModel(core.grid, core.hc, core.tm, config)


def test_the_level_check_survives_an_outer_jit():
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="rest", noise=0.0, set=[]))
    config = core.model.config._replace(theta_vertical_transport="upwind3",
                                        dealiasing_fraction=0.0)

    @jax.jit
    def build(x):
        nh.SpectralCompressibleEulerModel(core.grid, core.hc, core.tm, config)
        return x

    with pytest.warns(UserWarning):             # of dealiasing_fraction=0, which
        build(1.0)                              # keeps the rest of init untraced

    stretched = core.hc._replace(dz=core.hc.dz * jnp.linspace(1.2, 0.8, 10))

    @jax.jit
    def build_stretched(x):
        nh.SpectralCompressibleEulerModel(core.grid, stretched, core.tm, config)
        return x

    with pytest.raises(ValueError, match="uniform"):
        build_stretched(1.0)


def test_unknown_transport_is_refused():
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="rest", noise=0.0, set=[]))
    with pytest.raises(ValueError, match="theta_vertical_transport"):
        nh.SpectralCompressibleEulerModel(
            core.grid, core.hc, core.tm,
            core.model.config._replace(theta_vertical_transport="upwind"))


def test_levels_that_cannot_be_checked_are_refused():
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="rest", noise=0.0, set=[]))
    config = core.model.config._replace(theta_vertical_transport="upwind3",
                                        dealiasing_fraction=0.0)

    @jax.jit
    def build(dz):
        nh.SpectralCompressibleEulerModel(
            core.grid, core.hc._replace(dz=dz), core.tm, config)
        return dz

    with pytest.raises(ValueError, match="uniform"):     # raised before the warning
        build(core.hc.dz)


def test_the_upwind_energy_rate_is_what_the_transport_moves():
    """Internal energy after one short step, upwind (heat taken off again)
    minus no upwinding."""
    theta, omega, rho, J = _random_column()
    dt = 1e-4     # second order: the column sum of the first-order part nearly cancels
    moved, rho_new = _update(UP, theta, omega, rho, J, dt=dt)
    moved = moved - dt * _heating(UP, theta, omega, rho, rho_new, J)
    plain, _ = _update(UP._replace(theta_coef_3rd_order=0.0), theta, omega,
                       rho, J, dt=dt)
    measured = (_energy(moved, rho_new, J) - _energy(plain, rho_new, J)) / dt
    rate = nh.theta_upwind_energy_rate(theta, rho, omega, _Heights(), UP)
    assert np.abs(rate).min() > 0.0
    np.testing.assert_allclose(rate, measured, rtol=1e-4)


def test_four_layers_keep_their_energy_to_second_order():
    """A saw-tooth in rising air between closed boundaries: the upwind part
    takes internal energy, and the heat returned gives it back."""
    class Four:
        dz = jnp.full(4, 500.0)

    theta = jnp.array([[[305.0, 295.0, 305.0, 295.0]]])
    rho, J = jnp.ones((1, 1, 4)), jnp.ones((1, 1))
    flux = jnp.array([[[0.0, 1.0, 1.0, 1.0, 0.0]]])

    def left_over(dt, returned):
        rho_new = rho - dt * (flux[..., :-1] - flux[..., 1:]) / Four.dz
        out = {}
        for coef in (0.25, 0.0):
            t = nh._theta_vertical_update(
                theta, theta, flux, flux, rho_new, dt, Four(), J,
                UP._replace(theta_coef_3rd_order=coef))
            exner = nh._exner(rho_new * t)
            out[coef] = float((constants.c_vd * rho_new * t * exner * 500.0).sum())
            if coef and not returned:
                upwind = (nh._theta_interface_flux(theta, flux, coef, Four(), UP)
                          - nh._theta_interface_flux(theta, flux, 0.0, Four(), UP))
                t = t - dt * nh._theta_upwind_heating(
                    upwind, nh._exner(rho_new * theta), rho_new, J, Four.dz)
                out[coef] = float((constants.c_vd * rho_new * t
                                   * nh._exner(rho_new * t) * 500.0).sum())
        return out[0.25] - out[0.0]

    assert abs(left_over(2.0, True)) < 0.05 * abs(left_over(2.0, False))
    np.testing.assert_allclose(
        left_over(2.0, True) / left_over(1.0, True), 4.0, rtol=0.05)
    np.testing.assert_allclose(                      # without the return: first order
        left_over(2.0, False) / left_over(1.0, False), 2.0, rtol=0.05)


def test_a_column_at_rest_is_returned_bit_for_bit():
    theta, _, rho, J = _random_column(3)
    rest = jnp.zeros((3, 4, NLEV + 1))
    out, _ = _update(UP, theta, rest, rho, J)
    np.testing.assert_array_equal(out, theta)


def test_gradient_through_a_change_of_sign_of_the_vertical_wind():
    """One interface at rest: the upwind switch and the heat it returns are
    smooth there (width of the default)."""
    theta, omega, rho, J = _random_column(4)
    omega = omega.at[..., 5].set(0.0)

    def loss(a):
        t, _ = _update(UP, theta, omega.at[..., 5].set(a), rho, J)
        return jnp.sum((t - 300.0) ** 2) * 1e-3

    g = float(jax.grad(loss)(0.0))
    fd = float((loss(1e-6) - loss(-1e-6)) / 2e-6)
    assert g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_the_default_is_upwind3():
    assert nh.SpectralNHConfig().theta_vertical_transport == "upwind3"


def test_uniform_levels_rounded_in_float32_are_accepted():
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=300, u0=20.0, ic="rest", noise=0.0, set=[]))
    z = jnp.linspace(10_000.0, 0.0, 301, dtype=jnp.float32)
    dz = z[:-1] - z[1:]
    assert float(jnp.ptp(dz)) > 1e-5 * float(dz.max())     # rounding alone
    nh.SpectralCompressibleEulerModel(
        core.grid, core.hc._replace(dz=dz), core.tm,
        core.model.config._replace(theta_vertical_transport="upwind3"))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
def test_the_level_tolerance_is_float32_rounding_at_most(dtype):
    stretched = np.linspace(15, 50, 300).astype(dtype)
    assert not nh._uniform(stretched)
    assert nh._uniform(np.full(300, 33, dtype=dtype))
    one_thick = np.full(300, 100, dtype=dtype)
    one_thick[10] = 101
    assert not nh._uniform(one_thick)
