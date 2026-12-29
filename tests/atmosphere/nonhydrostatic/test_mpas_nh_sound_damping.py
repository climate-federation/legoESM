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


def _substeps(model, state, n, dt_s, damping):
    return nh.mpas_acoustic_substeps(
        state, None, dt_s, n, nh.SplitExplicitConfig(), model._hc_dyn,
        model.terrain_metric, model.config._replace(sound_damping=damping),
        model.mesh, model._theta_coefs)


def test_filter_is_mpas_as_and_on_by_default():
    assert nh.MPASCompressibleEulerConfig().sound_damping == ALPHA
    with pytest.raises(ValueError, match="sound_damping"):
        _tc2a(2, 6, cfg={"sound_damping": -0.1})


@pytest.mark.parametrize("vapour", [0.0, 0.02])
def test_filter_exchanges_momentum_like_a_pressure(vapour):
    """One substep of a random state over the mountain: rho and theta are those
    without the filter; the air's mass, water included, times du and dw are
    differences of one cell field, -sound_damping * c_s * d(rho theta)/theta."""
    model, state = _tc2a(3, 12)
    rng = np.random.default_rng(0)
    q = vapour * rng.random((*state.rho_prime.data.shape, 1))
    if vapour:
        state = state._replace(tracers=state.tracers.replace(data=jnp.asarray(q)))
    state = state._replace(
        u=state.u.replace(data=state.u.data + jnp.asarray(rng.standard_normal(state.u.data.shape))),
        theta_prime=state.theta_prime.replace(data=state.theta_prime.data + 1e-2 * jnp.asarray(
            rng.standard_normal(state.theta_prime.data.shape))))
    # flat inner loop (terrain only enters the ground value of w, set after the loop)
    off, on = (_substeps(model, state, 1, 0.5, a) for a in (0.0, ALPHA))
    for f in ("rho_prime", "theta_prime"):
        np.testing.assert_allclose(getattr(on, f).data, getattr(off, f).data,
                                   rtol=1e-12, atol=1e-14)
    hc = model._hc_dyn
    rho0, th0 = np.asarray(hc.rho_ref), np.asarray(hc.theta_ref)
    rho, th = rho0 + np.asarray(state.rho_prime.data), th0 + np.asarray(state.theta_prime.data)
    new = (rho0 + np.asarray(off.rho_prime.data)) * (th0 + np.asarray(off.theta_prime.data))
    p = -ALPHA * _sound_speed(model) * (new - rho * th) / th
    rho = rho * (1.0 + q[..., 0])
    c1, c2 = np.asarray(model.mesh.cellsOnEdge)
    du, dw = (np.asarray(getattr(on, f).data - getattr(off, f).data) for f in ("u", "w"))
    np.testing.assert_allclose(0.5 * (rho[c1] + rho[c2]) * du, p[c2] - p[c1],
                               atol=1e-8 * np.abs(p).max())
    np.testing.assert_allclose(0.5 * (rho[:, 1:] + rho[:, :-1]) * dw[:, 1:-1],
                               p[:, :-1] - p[:, 1:], atol=1e-8 * np.abs(p).max())
    assert np.abs(du).max() > 1e-6 and np.abs(dw[:, 1:-1]).max() > 1e-6


@pytest.mark.parametrize("damping", [0.0, ALPHA])
def test_vertical_sound_decays_at_the_predicted_rate(damping):
    """Isothermal air at rest, w changing sign from level to level: the substep's
    amplification matrix has determinant 1 - 4 a C, C = c_s dt_s / dz."""
    model, state = _tc2a(2, 40, u0=0.0, chain_h0=0.0)
    hc = model._hc_dyn
    rho, dz, c = np.asarray(hc.rho_ref), float(hc.dz[0]), float(_sound_speed(model).mean())
    np.testing.assert_allclose(np.asarray(hc.dz), dz, rtol=1e-6)
    rho_h = 0.5 * (rho[:, 1:] + rho[:, :-1])               # inner interfaces
    k = np.arange(1, 40)                                   # shortest mode between the lids
    w = 1e-3 * (-1.0) ** k * np.sin(np.pi * k / 40) / np.sqrt(rho_h)
    s = state._replace(w=state.w.replace(data=jnp.pad(w, ((0, 0), (1, 1)))))
    dt_s = 0.4 * dz / c

    def amplitude(s):
        p = constants.c_pd * np.asarray(hc.theta_ref) * np.asarray(
            nh.compute_exner_perturbation(s.rho_prime.data, s.theta_prime.data, hc)) / c
        w = np.asarray(s.w.data)[:, 1:-1]
        return np.sqrt((rho * p ** 2).sum(1) + (rho_h * w ** 2).sum(1)).mean()

    step = jax.jit(lambda s: _substeps(model, s, 1, dt_s, damping))
    a = []
    for _ in range(40):
        s = step(s)
        a.append(np.log(amplitude(s)))
    rate = np.polyfit(np.arange(40), a, 1)[0]              # per substep
    assert abs(rate - 0.5 * np.log(1.0 - 4.0 * damping * 0.4)) < 0.002, rate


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
