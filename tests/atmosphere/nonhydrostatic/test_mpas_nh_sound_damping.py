"""MPAS NH core: the sound-wave filter (``sound_damping``).

MPAS-A ends each acoustic substep with 3-D divergence damping (Klemp, Skamarock
& Ha 2018).  Checked here: it moves momentum like a pressure and leaves mass
and rho theta of its substep alone; it damps sound at the rate the scheme
predicts; balanced flow does not feel it.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a

ALPHA = 0.1


def _sound_speed(model):
    hc = model._hc_dyn
    return np.sqrt(constants.c_pd / constants.c_vd * constants.R_d
                   * np.asarray(hc.theta_ref) * np.asarray(hc.exner_ref))


def _substeps(model, state, n, dt_s, damping, hc=None, slow=None):
    return nh.mpas_acoustic_substeps(
        state, slow, dt_s, n, nh.SplitExplicitConfig(slow_in_acoustic=slow is not None),
        hc or model._hc_dyn,
        model.terrain_metric, model.config._replace(sound_damping=damping),
        model.mesh, model._theta_coefs)


def test_filter_is_mpas_as_and_on_by_default():
    assert nh.MPASCompressibleEulerConfig().sound_damping == ALPHA
    with pytest.raises(ValueError, match="sound_damping"):
        _tc2a(2, 6, cfg={"sound_damping": -0.1})


@pytest.mark.parametrize("vapour,heating", [(0.0, 0.0), (0.02, 0.0), (0.02, 0.1)])
def test_filter_exchanges_momentum_like_a_pressure(vapour, heating):
    """One substep of a random state over the mountain, stretched levels: rho and
    theta are those without the filter; the push on the wind is the gradient of a
    pressure, -sound_damping * c_s * width * d(rho theta)/dt / theta, on the
    substep's new air with its water, so a column's vertical momentum changes by
    the pressure at its two ends only.  The change of rho theta includes heating
    [K/s]."""
    model, state = _tc2a(3, 12)
    rng = np.random.default_rng(0)
    q = vapour * rng.random((*state.rho_prime.data.shape, 1))
    if vapour:
        state = state._replace(tracers=state.tracers.replace(data=jnp.asarray(q)))
    state = state._replace(
        u=state.u.replace(data=state.u.data + jnp.asarray(rng.standard_normal(state.u.data.shape))),
        theta_prime=state.theta_prime.replace(data=state.theta_prime.data + 1e-2 * jnp.asarray(
            rng.standard_normal(state.theta_prime.data.shape))))
    dt_s = 0.5
    hc = model._hc_dyn._replace(dz=model._hc_dyn.dz * jnp.linspace(1.6, 0.4, 12))
    slow = None
    if heating:
        slow = jax.tree.map(jnp.zeros_like, state)
        slow = slow._replace(theta_prime=slow.theta_prime.replace(
            data=heating * jnp.asarray(rng.standard_normal(slow.theta_prime.data.shape))))
    off, on = (_substeps(model, state, 1, dt_s, a, hc, slow) for a in (0.0, ALPHA))
    for f in ("rho_prime", "theta_prime"):
        np.testing.assert_allclose(getattr(on, f).data, getattr(off, f).data,
                                   rtol=1e-12, atol=1e-14)
    rho0, th0, dz = (np.asarray(x) for x in (hc.rho_ref, hc.theta_ref, hc.dz))
    rho, th = rho0 + np.asarray(state.rho_prime.data), th0 + np.asarray(state.theta_prime.data)
    rho_new = rho0 + np.asarray(off.rho_prime.data)
    p = -ALPHA * _sound_speed(model) * (                              # times dt_s
        rho_new * (th0 + np.asarray(off.theta_prime.data)) - rho * th) / th
    rho = rho_new * (1.0 + q[..., 0])
    c1, c2 = np.asarray(model.mesh.cellsOnEdge)
    du, dw = (np.asarray(getattr(on, f).data - getattr(off, f).data) for f in ("u", "w"))
    p_h = p * np.sqrt(np.asarray(model.mesh.areaCell))[:, None]
    np.testing.assert_allclose(
        0.5 * (rho[c1] + rho[c2]) * np.asarray(model.mesh.dcEdge)[:, None] * du,
        p_h[c2] - p_h[c1], atol=1e-8 * np.abs(p_h).max())
    mass = 0.5 * ((rho * dz)[:, 1:] + (rho * dz)[:, :-1])            # as in the transport of w
    np.testing.assert_allclose((mass * dw[:, 1:-1]).sum(1), (p * dz)[:, 0] - (p * dz)[:, -1],
                               atol=1e-8 * np.abs(p * dz).max())
    assert np.abs(du).max() > 1e-6 and np.abs(dw[:, 1:-1]).max() > 1e-6


def _shortest_vertical_wave(damping, courant):
    """Isothermal air at rest, w changing sign from level to level: log of the
    wave's amplitude after each of 40 substeps of ``courant * dz / c_s``; and the
    model with its layer's crossing time dz / c_s."""
    model, state = _tc2a(2, 40, u0=0.0, chain_h0=0.0, cfg={"sound_damping": damping})
    hc = model._hc_dyn
    rho, dz, c = np.asarray(hc.rho_ref), float(hc.dz[0]), float(_sound_speed(model).mean())
    np.testing.assert_allclose(np.asarray(hc.dz), dz, rtol=1e-6)
    rho_h = 0.5 * (rho[:, 1:] + rho[:, :-1])               # inner interfaces
    k = np.arange(1, 40)                                   # shortest mode between the lids
    w = 1e-3 * (-1.0) ** k * np.sin(np.pi * k / 40) / np.sqrt(rho_h)
    s = state._replace(w=state.w.replace(data=jnp.pad(w, ((0, 0), (1, 1)))))

    def amplitude(s):
        p = constants.c_pd * np.asarray(hc.theta_ref) * np.asarray(
            nh.compute_exner_perturbation(s.rho_prime.data, s.theta_prime.data, hc)) / c
        w = np.asarray(s.w.data)[:, 1:-1]
        return np.sqrt((rho * p ** 2).sum(1) + (rho_h * w ** 2).sum(1)).mean()

    step = jax.jit(lambda s: _substeps(model, s, 1, courant * dz / c, damping))
    a = []
    for _ in range(40):
        s = step(s)
        a.append(np.log(amplitude(s)))
    return np.array(a), model, state, dz / c


@pytest.mark.parametrize("damping", [0.0, ALPHA])
def test_vertical_sound_decays_at_the_predicted_rate(damping):
    """The substep's amplification matrix has determinant 1 - 4 a C,
    C = c_s dt_s / dz."""
    a = _shortest_vertical_wave(damping, 0.4)[0]
    rate = np.polyfit(np.arange(40), a, 1)[0]              # per substep
    assert abs(rate - 0.5 * np.log(1.0 - 4.0 * damping * 0.4)) < 0.002, rate


@pytest.mark.parametrize("damping", [0.0, ALPHA])
def test_step_refuses_the_substep_that_amplifies_sound(damping):
    limit = np.sqrt(1.0 + damping ** 2) - damping
    a = _shortest_vertical_wave(damping, 0.97 * limit)[0]
    assert a.max() - a[0] < 2.0
    a, model, state, crossing = _shortest_vertical_wave(damping, 1.03 * limit)
    assert a[-1] - a[0] > 10.0
    np.testing.assert_allclose(model._sound_substep_max, limit * crossing, rtol=1e-3)
    n = model.config.n_acoustic_substeps
    four = nh.MPASCompressibleEulerModel(                  # longest stage dt / 2
        model.mesh, model.height_coord, model.terrain_metric,
        model.config._replace(outer_integrator="ssp_rk34"))
    for m, dt in ((model, n * limit * crossing), (four, 2 * n * limit * crossing)):
        m.step(state, 0.99 * dt)
        with pytest.raises(ValueError, match="sound substep"):
            m.step(state, 1.01 * dt)


def test_balanced_wind_does_not_feel_the_filter():
    """Solid-body wind in balance, flat ground, two minutes."""
    out = []
    for damping in (0.0, ALPHA):
        model, state = _tc2a(3, 12, chain_h0=0.0, cfg={"sound_damping": damping})
        s = state
        for _ in range(20):
            s = model.step(s, 6.0)
        out.append(np.asarray(s.u.data))
    change = np.abs(out[0] - np.asarray(state.u.data)).max()
    assert np.abs(out[1] - out[0]).max() < 0.02 * change, (np.abs(out[1] - out[0]).max(), change)
