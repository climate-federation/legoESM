"""Spectral NH core: the sound-wave filter (``sound_damping``).

The filter of the MPAS core (``dynamics.shared.sound_filter``) in the spectral
sound loop.  Checked here: it pushes the wind like a pressure and leaves the
density and theta' of its substep alone; it damps the shortest vertical sound
wave at the rate the scheme predicts; balanced flow does not feel it.
"""
import argparse

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import spectral_nh as nh
from legoesm.atmosphere.dynamics.shared.sound_filter import reference_sound_speed
from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
from tests.atmosphere.nonhydrostatic.unit.test_spectral_nh_full_split_2823 import (
    fp64_policy, probe)  # noqa: F401

ALPHA = 0.1


def _rest(semi_implicit=False, **cfg):
    """Resting, flat, dry atmosphere at T10 with 20 levels."""
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=20, u0=0.0, ic="rest", noise=0.0,
        set=[f"semi_implicit_acoustic={semi_implicit}"]))
    return core, core.model.config._replace(**cfg)


def _substep(core, config, fields, dt_s, slow=None):
    """One sound substep from grid fields ``(div_hat, w, theta', rho')``."""
    div, w, theta, rho = fields
    (vor, div, w, theta), flux = nh._acoustic_substeps_full_split(
        jnp.zeros_like(div), div, w, theta, rho, dt_s, 1, core.grid, core.hc,
        core.tm, config, slow=slow)
    return vor, div, w, theta, flux


def _noise(core, seed, amplitude, nlev):
    """Band-limited grid noise."""
    g = core.grid
    x = amplitude * jax.random.normal(jax.random.PRNGKey(seed), (g.n_lat, g.n_lon, nlev))
    cut = nh.dealiasing_mask(g, core.model.config.dealiasing_fraction)[:, None]
    return sh_synthesis_3d(g, cut * sh_analysis_3d(g, x))


def test_the_filter_pushes_the_wind_like_a_pressure():
    """One substep of a slightly disturbed rest state with heating: theta' is
    that without the filter; the divergence gains dt_s lap(p_d width) / rho with
    p_d = -a c_s d(rho theta)/dt / theta; a column's vertical momentum changes by
    p_d dz at its two ends only; the vorticity gains nothing."""
    core, off = _rest()
    on = off._replace(sound_damping=ALPHA)
    g, hc, nlev = core.grid, core.hc, 20
    theta = _noise(core, 1, 1e-6, nlev)
    rho = _noise(core, 2, 1e-9, nlev)
    w = jnp.pad(_noise(core, 3, 1e-6, nlev - 1), ((0, 0), (0, 0), (1, 1)))
    div = sh_analysis_3d(g, _noise(core, 4, 1e-9, nlev))
    zero_hat = jnp.zeros_like(div)
    heating = _noise(core, 5, 1e-3, nlev)                       # K/s
    slow = (zero_hat, zero_hat, jnp.zeros_like(w), heating, jnp.zeros_like(rho))
    dt_s, fields = 0.5, (div, w, theta, rho)
    a = _substep(core, off, fields, dt_s, slow)
    b = _substep(core, on, fields, dt_s, slow)
    np.testing.assert_array_equal(a[3], b[3])                    # theta'

    # rho' of the unfiltered substep: vertical part from the flux, horizontal
    # part from the returned fluxes
    fu, fv, fw = a[4]
    J = core.tm.jacobian[..., None]
    rho_new = rho + (fw[..., 1:] - fw[..., :-1]) / hc.dz - sh_synthesis_3d(
        g, nh.dealiasing_mask(g, off.dealiasing_fraction)[:, None]
        * nh._flux_divergence_hat(g, fu, fv)) / J
    th0, r0 = hc.theta_ref + theta, hc.rho_ref + rho
    d_rt = ((hc.rho_ref + rho_new) * (hc.theta_ref + a[3]) - r0 * th0) / dt_s
    p_d = -ALPHA * reference_sound_speed(hc) * d_rt / th0
    n_t = int(np.floor(off.dealiasing_fraction * g.n_max))
    width = np.pi * float(g.radius) / n_t
    cut = nh.dealiasing_mask(g, off.dealiasing_fraction)[:, None]
    gain = b[1] - a[1]
    expected = dt_s * width * cut * g.lap[:, None] * sh_analysis_3d(g, p_d / hc.rho_ref)
    scale = float(jnp.abs(expected).max())
    assert scale > 0.0
    np.testing.assert_allclose(gain, expected, rtol=0, atol=1e-5 * scale)
    assert float(jnp.abs(b[0] - a[0]).max()) < 1e-5 * scale

    dw, dz = b[2] - a[2], hc.dz
    mass = (hc.rho_ref + rho_new) * dz
    mass_half = 0.5 * (mass[..., 1:] + mass[..., :-1])
    np.testing.assert_allclose(
        (mass_half * dw[..., 1:-1]).sum(-1),
        dt_s * (p_d[..., 0] * dz[0] - p_d[..., -1] * dz[-1]),
        rtol=0, atol=1e-8 * float(jnp.abs(p_d * dz).max() * dt_s))
    assert float(jnp.abs(dw[..., 1:-1]).max()) > 0.0
    assert float(jnp.abs(dw[..., (0, -1)]).max()) == 0.0


def _vertical_wave_experiment(damping, *, transport=None, amplitude=1e-3):
    """The sound test's flow and its norm, shared by the stability probe."""
    core, cfg = _rest(sound_damping=damping)
    if transport is not None:
        cfg = cfg._replace(theta_vertical_transport=transport)
    hc = core.hc
    dz, c = float(hc.dz[0]), float(reference_sound_speed(hc).mean())
    nlev = hc.n_levels
    k = np.arange(1, nlev)
    rho_h = 0.5 * np.asarray(hc.rho_ref[1:] + hc.rho_ref[:-1])
    w0 = amplitude * (-1.0) ** k * np.sin(np.pi * k / nlev) / np.sqrt(rho_h)
    shape = (core.grid.n_lat, core.grid.n_lon)
    w = jnp.pad(jnp.broadcast_to(w0, (*shape, nlev - 1)), ((0, 0), (0, 0), (1, 1)))
    zero = jnp.zeros((*shape, nlev))
    fields = (jnp.zeros((core.grid.n_sh, nlev), complex), w, zero, zero)

    def log_size(f):
        _, wn, theta, rho = f
        p = constants.c_pd * hc.theta_ref * nh.compute_exner_perturbation(
            rho, theta, hc) / c
        return jnp.log(jnp.sqrt(
            (hc.rho_ref * p ** 2).sum(-1)
            + (rho_h * wn[..., 1:-1] ** 2).sum(-1)).mean())

    return core, cfg, dz / c, fields, log_size


def _shortest_vertical_wave(damping, courant, n=40, *, transport=None):
    """Log wave size after each of n sound substeps (sample 0 is after step 1)."""
    core, cfg, crossing, fields, log_size = _vertical_wave_experiment(
        damping, transport=transport)
    step = jax.jit(lambda f: _substep(core, cfg, f, courant * crossing))
    size = []
    for _ in range(n):
        _, div, w, theta, flux = step(fields)
        rho = fields[3] + (flux[2][..., 1:] - flux[2][..., :-1]) / core.hc.dz
        fields = (div, w, theta, rho)
        size.append(float(log_size(fields)))
    return np.array(size)


@pytest.mark.parametrize("damping", [0.0, ALPHA])
def test_vertical_sound_decays_at_the_predicted_rate(damping):
    """The substep's amplification matrix has determinant 1 - 4 a C."""
    rate = np.polyfit(np.arange(40), _shortest_vertical_wave(damping, 0.4), 1)[0]
    assert abs(rate - 0.5 * np.log(1.0 - 4.0 * damping * 0.4)) < 0.01, rate


def test_centred_theta_step_refuses_the_substep_that_amplifies_sound():
    """The former form stays finite at sample 20 of this deliberately unstable
    experiment; upwind3 with heat has already left the physical domain then.
    The default is checked before that nonlinear failure in the next test.
    """
    core, cfg = _rest(sound_damping=ALPHA, theta_vertical_transport="centred")
    limit = np.sqrt(1.0 + ALPHA ** 2) - ALPHA
    a = _shortest_vertical_wave(ALPHA, 0.95 * limit, transport="centred")
    assert a[-1] < a[0]
    a = _shortest_vertical_wave(ALPHA, 1.05 * limit, n=20, transport="centred")
    assert a[-1] - a[0] > 5.0
    model = nh.SpectralCompressibleEulerModel(core.grid, core.hc, core.tm, cfg)
    crossing = float((core.hc.dz / reference_sound_speed(core.hc)).min())
    # the horizontal wave shortens the vertical limit only slightly here
    assert 0.99 * limit * crossing < model._sound_substep_max < limit * crossing
    dt_max = cfg.n_acoustic_substeps * model._sound_substep_max
    model.step(core.state0, 0.99 * dt_max)
    with pytest.raises(ValueError, match="sound substep"):
        model.step(core.state0, 1.01 * dt_max)
    # the implicit column needs no vertical limit; the horizontal one remains
    si = nh.SpectralCompressibleEulerModel(
        core.grid, core.hc, core.tm, cfg._replace(semi_implicit_acoustic=True))
    assert si._sound_substep_max > 5.0 * model._sound_substep_max
    assert np.isfinite(si._sound_substep_max)
    # the check holds no traced work: step() runs inside an outer jit
    jax.jit(lambda x: model.step(x, 0.5 * dt_max))(core.state0)


def test_upwind3_step_refuses_sound_growth_before_nonlinear_failure():
    """The default amplifies the unsafe wave by >exp(5) while still finite.

    At step 18 the heat return evaluates an unphysical state in this private,
    unchecked loop. Public step() refuses its step size before advancing.
    Measured 2000-step boundary: 5.5615--5.5621 s; guard: 5.1839 s.
    """
    core, cfg, _, fields, _ = _vertical_wave_experiment(ALPHA)
    assert cfg.theta_vertical_transport == "upwind3"
    limit = np.sqrt(1.0 + ALPHA ** 2) - ALPHA
    safe = _shortest_vertical_wave(ALPHA, 0.95 * limit)
    assert np.isfinite(safe).all() and safe[-1] < safe[0]
    unsafe = _shortest_vertical_wave(ALPHA, 1.05 * limit, n=12)
    assert np.isfinite(unsafe).all()
    assert unsafe[-1] - unsafe[0] > 5.0
    model = nh.SpectralCompressibleEulerModel(core.grid, core.hc, core.tm, cfg)
    wave = core.state0._replace(w_hat=core.state0.w_hat.replace(
        data=sh_analysis_3d(core.grid, fields[1])))
    dt_max = cfg.n_acoustic_substeps * model._sound_substep_max
    out = model.step(wave, 0.99 * dt_max)
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(out))
    assert float(jnp.abs(out.w_hat.data).max()) > 0.0
    np.testing.assert_allclose(model.compute_dry_mass(out),
                               model.compute_dry_mass(wave), rtol=1e-14)
    with pytest.raises(ValueError, match="sound substep"):
        model.step(wave, 1.01 * dt_max)


def _stiff_column_radius(x2, d):
    """Of one semi-implicit substep in the limit of a stiff column: the column
    removes the old pressure, p1 = x v1, with v1 = v - x p and
    v2 = v1 - (d / x) (p1 - p)."""
    x = np.sqrt(x2)
    return np.abs(np.linalg.eigvals(np.array(
        [[-x2, x], [-x + d * x + d / x, 1.0 - d]]))).max()


@pytest.mark.parametrize("factor", [1.0, 3000.0])
def test_the_semi_implicit_limit_holds_in_a_stiff_column(factor):
    """The horizontal wave alone sets it, at any size of the planet: no
    vertical limit is left."""
    core, cfg = _rest(semi_implicit=True, sound_damping=ALPHA)
    model = nh.SpectralCompressibleEulerModel(
        core.grid, core.hc, core.tm, cfg._replace(small_earth_factor=factor))
    n_t = int(np.floor(cfg.dealiasing_fraction * core.grid.n_max))
    a_p = float(model.grid.radius)
    k2, width = n_t * (n_t + 1) / a_p ** 2, np.pi * a_p / n_t
    c = float(reference_sound_speed(core.hc).max())

    def radius(dt):
        return _stiff_column_radius((c * dt) ** 2 * k2, ALPHA * c * dt * k2 * width)

    dt = model._sound_substep_max
    assert radius(0.999 * dt) <= 1.0 + 1e-12
    assert radius(1.002 * dt) > 1.0


@pytest.mark.parametrize("bad", [dict(sound_damping=-0.1),
                                 dict(sound_damping=0.1, dealiasing_fraction=0.05),
                                 dict(sound_damping=0.1,
                                      substep_horizontal_acoustic=False)])
def test_the_filter_refuses_what_it_cannot_do(bad):
    core, cfg = _rest(**bad)
    with pytest.raises(ValueError, match="sound_damping"):
        nh.SpectralCompressibleEulerModel(core.grid, core.hc, core.tm, cfg)


def _spectral_radius(x2, d):
    """Of one sound substep for one wave: v1 = v - x p, p1 = p + x v1,
    v2 = v1 - (d / x) (p1 - p), as a matrix on (p, v)."""
    x = np.sqrt(x2)
    return np.abs(np.linalg.eigvals(np.array(
        [[1.0 - x2, x], [-x + d * x, 1.0 - d]]))).max()


@pytest.mark.parametrize("factor", [1.0, 3000.0])
def test_the_limit_counts_both_directions_of_one_wave(factor):
    """On a small planet the shortest horizontal wave is as fast as the
    vertical one: the limit is that of the wave with both."""
    core, cfg = _rest(sound_damping=ALPHA)
    model = nh.SpectralCompressibleEulerModel(
        core.grid, core.hc, core.tm, cfg._replace(small_earth_factor=factor))
    n_t = int(np.floor(cfg.dealiasing_fraction * core.grid.n_max))
    a_p = float(model.grid.radius)
    k2, width = n_t * (n_t + 1) / a_p ** 2, np.pi * a_p / n_t
    kz2 = (2.0 / np.asarray(core.hc.dz)) ** 2
    c = np.asarray(reference_sound_speed(core.hc))

    def radius(dt):
        return max(_spectral_radius((ci * dt) ** 2 * (k2 + z),
                                    ALPHA * ci * dt * (k2 * width + z * 2.0 / np.sqrt(z)))
                   for ci, z in zip(c, kz2))

    dt = model._sound_substep_max
    assert radius(0.999 * dt) <= 1.0 + 1e-12
    assert radius(1.002 * dt) > 1.0
    if factor > 1.0:                                     # the coupling matters
        r = (ALPHA ** 2 + 1.0) ** 0.5 - ALPHA
        assert dt < 0.9 * r * float((core.hc.dz / c).min())


def test_the_filter_barely_moves_a_balanced_flow():
    """Solid-body wind in balance, 100 s with ws_rk3.  It is not nothing: the
    divergent wind of the start-up adjustment changes (rotational wind barely)."""
    out = []
    for damping in (0.0, ALPHA):
        core = probe.Spectral(argparse.Namespace(
            size=10, nlev=10, u0=20.0, ic="balanced", noise=0.0,
            set=["outer_integrator=ws_rk3", "semi_implicit_acoustic=False",
                 "n_acoustic_substeps=12", f"sound_damping={damping}"]))
        s = core.state0
        for _ in range(20):
            s = core.model.step(s, 5.0)
        out.append(s)
    moved = float(jnp.linalg.norm(out[1].vor_hat.data - out[0].vor_hat.data)
                  / jnp.linalg.norm(out[0].vor_hat.data))
    divergent = float(jnp.abs(sh_synthesis_3d(
        core.grid, out[1].div_hat.data - out[0].div_hat.data)).max())
    print("filter: relative vorticity change", moved, "divergence change", divergent)
    assert divergent > 1e-10                             # the filter did act
    assert moved < 1e-4
    assert divergent < 1e-7                              # 1/s


def test_gradient_through_the_filtered_loop():
    core, cfg = _rest(sound_damping=ALPHA)
    nlev = 20
    theta, w = _noise(core, 1, 1.0, nlev), jnp.zeros((core.grid.n_lat, core.grid.n_lon, nlev + 1))
    div = jnp.zeros((core.grid.n_sh, nlev), complex)

    def loss(a):
        f = (div, w, a * theta, jnp.zeros_like(theta))
        _, div_n, w_n, _, _ = _substep(core, cfg, f, 0.5)
        return jnp.sum(jnp.abs(div_n) ** 2) + jnp.sum(w_n ** 2)

    g = float(jax.grad(loss)(1.0))
    fd = float((loss(1.0 + 1e-6) - loss(1.0 - 1e-6)) / 2e-6)
    assert g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)
