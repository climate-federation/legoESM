"""Opt-in SAM top sponge on the spectral LES and pseudo-incompressible LES
(``sponge_coeff``/``sponge_width``/``sponge_profile_shape``/``sponge_w_only``,
the CompressibleEulerConfig names; profile = legoesm.core.sponge).

Off by default (bit-identical); on, the tendency change is exactly
``-rate(z) (f - planar_mean(f))`` for u, v and ``-rate(z_f) w`` for w (SAM
6.11 damping.f90; theta undamped);
consumers call the shared ``sponge_profile``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip
from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl
from legoesm.core import sponge

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="needs JAX_ENABLE_X64=1")

ON = dict(sponge_coeff=0.02, sponge_width=200.0)


def _fields(ny, nx, nz, seed=0):
    r = np.random.default_rng(seed)
    u = jnp.asarray(2.0 + r.standard_normal((ny, nx, nz)))
    v = jnp.asarray(r.standard_normal((ny, nx, nz)))
    w = jnp.asarray(0.3 * r.standard_normal((ny, nx, nz + 1))).at[..., 0].set(0.).at[..., -1].set(0.)
    th = jnp.asarray(300.0 + 0.5 * r.standard_normal((ny, nx, nz)))
    return u, v, w, th


def _sl(**kw):
    return sl.make_grid(sl.SpectralLESConfig(nx=8, ny=8, nz=16, Lx=160.0, Ly=160.0, Lz=480.0,
                                             buoyancy=True, theta_ref0=300.0, **kw))


def _pi(**kw):
    return pip.make_grid(pip.PseudoIncompressibleConfig(nx=8, ny=8, nz=16, Lx=160.0, Ly=160.0,
                                                        Lz=480.0, theta_ref0=300.0, **kw))


def _expect(Roff, Ron, f, rate, planar):
    want = Roff - rate * (f - jnp.mean(f, axis=(0, 1), keepdims=True)) if planar else Roff - rate * f
    np.testing.assert_allclose(Ron, want, rtol=0, atol=1e-13)


@pytest.mark.parametrize("shape", ["sin2", "sam_rational"])
@pytest.mark.parametrize("w_only", [False, True])
def test_spectral_les_sponge_tendency(shape, w_only):
    u, v, w, th = _fields(8, 8, 16)
    g0, g1 = _sl(), _sl(sponge_profile_shape=shape, sponge_w_only=w_only, **ON)
    off = sl.rhs(u, v, w, g0, (2.0, 0.0), 1e-4, theta=th)
    on = sl.rhs(u, v, w, g1, (2.0, 0.0), 1e-4, theta=th)
    rc = sponge.sponge_profile(g1.z_c, g1.z_f[-1], 200.0, 0.02, shape=shape)
    rf = sponge.sponge_profile(g1.z_f, g1.z_f[-1], 200.0, 0.02, shape=shape)
    wf = off[2] - rf * w
    np.testing.assert_allclose(on[2], wf.at[..., 0].set(0.).at[..., -1].set(0.), rtol=0, atol=1e-13)
    assert float(rc[-1]) > 0.0 and float(rf[-2]) > 0.0     # independent: rates are live
    assert np.array_equal(on[4], off[4])                     # theta undamped (SAM)
    for i, f in ((0, u), (1, v)):
        if w_only:
            assert np.array_equal(on[i], off[i])
        else:
            _expect(off[i], on[i], f, rc, planar=True)
    assert float(jnp.max(jnp.abs(rc[:8]))) == 0.0        # below the sponge: untouched


@pytest.mark.parametrize("shape", ["sin2", "sam_rational"])
@pytest.mark.parametrize("w_only", [False, True])
def test_pseudo_incompressible_sponge_tendency(shape, w_only):
    u, v, w, th = _fields(8, 8, 16, seed=1)
    g0, g1 = _pi(), _pi(sponge_profile_shape=shape, sponge_w_only=w_only, **ON)
    off = pip.tendencies(u, v, w, th, None, g0)
    on = pip.tendencies(u, v, w, th, None, g1)
    rc = sponge.sponge_profile(g1.z_c, g1.z_f[-1], 200.0, 0.02, shape=shape)
    rf = sponge.sponge_profile(g1.z_f, g1.z_f[-1], 200.0, 0.02, shape=shape)
    assert float(rc[-1]) > 0.0 and float(rf[-2]) > 0.0
    assert np.array_equal(on[3], off[3])                     # theta undamped (SAM)
    if w_only:
        assert np.array_equal(on[0], off[0]) and np.array_equal(on[1], off[1])
    else:
        _expect(off[0], on[0], u, rc, True)
        _expect(off[1], on[1], v, rc, True)
    wf = (off[2] - rf * w).at[..., 0].set(0.).at[..., -1].set(0.)
    np.testing.assert_allclose(on[2], wf, rtol=0, atol=1e-13)


def test_off_by_default_and_shared_symbol(monkeypatch):
    assert sl.SpectralLESConfig(nx=1, ny=1, nz=1, Lx=1., Ly=1., Lz=1.).sponge_coeff == 0.0
    assert pip.PseudoIncompressibleConfig(nx=1, ny=1, nz=1, Lx=1., Ly=1., Lz=1.).sponge_coeff == 0.0
    assert sl.sponge_profile is sponge.sponge_profile
    assert pip.sponge_profile is sponge.sponge_profile
    calls = []
    real = sponge.sponge_profile
    spy = lambda *a, **k: calls.append(k["shape"]) or real(*a, **k)  # noqa: E731
    monkeypatch.setattr(sl, "sponge_profile", spy)
    monkeypatch.setattr(pip, "sponge_profile", spy)
    u, v, w, th = _fields(8, 8, 16)
    sl.rhs(u, v, w, _sl(), (2.0, 0.0), 1e-4, theta=th)
    pip.tendencies(u, v, w, th, None, _pi())
    assert calls == []                                   # off: never evaluated
    sl.rhs(u, v, w, _sl(**ON), (2.0, 0.0), 1e-4, theta=th)
    pip.tendencies(u, v, w, th, None, _pi(**ON))
    assert calls == ["sin2"] * 4


@pytest.mark.parametrize("bad", [dict(sponge_profile_shape="bogus"),
                                 dict(sponge_coeff=-1.0),
                                 dict(sponge_coeff=0.01, sponge_width=0.0),
                                 dict(sponge_coeff=0.01, sponge_width=1e6),
                                 dict(sponge_coeff=float("nan"), sponge_width=100.0),
                                 dict(sponge_coeff=float("inf"), sponge_width=100.0)])
def test_bad_config_raises(bad):
    with pytest.raises(ValueError):
        _sl(**bad)
    with pytest.raises(ValueError):
        _pi(**bad)


def test_mpi_path_refuses_sponge():
    u, v, w, th = _fields(8, 8, 16)
    with pytest.raises(NotImplementedError, match="GLOBAL planar means"):
        pip.tendencies(u, v, w, th, None, _pi(**ON), sfc_means=(1.0, 300.0))


def test_lid_w_tendency_stays_zero_and_moisture_undamped():
    u, v, w, th = _fields(8, 8, 16, seed=3)
    w = w.at[..., -1].set(0.7)                 # nonzero lid value: sponge must not leak
    r = np.random.default_rng(3)
    tr = jnp.asarray(1e-3 * r.random((8, 8, 16, 1)))
    gs0, gs1 = _sl(n_tracers=1), _sl(n_tracers=1, **ON)
    off = sl.rhs(u, v, w, gs0, (2.0, 0.0), 1e-4, theta=th, tracers=tr)
    on = sl.rhs(u, v, w, gs1, (2.0, 0.0), 1e-4, theta=th, tracers=tr)
    assert float(on[2][..., -1].max()) == 0.0 and float(on[2][..., -1].min()) == 0.0
    assert np.array_equal(on[5], off[5])                     # moisture undamped (SAM)
    gp0, gp1 = _pi(n_tracers=1), _pi(n_tracers=1, **ON)
    off = pip.tendencies(u, v, w, th, tr, gp0)
    on = pip.tendencies(u, v, w, th, tr, gp1)
    assert float(jnp.abs(on[2][..., -1]).max()) == 0.0
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(on[4:]),
                                                    jax.tree_util.tree_leaves(off[4:])))


def test_enabled_step_damps_top_and_keeps_constraints():
    """Stepped: the sponge reduces upper-layer w and eddy u, walls stay w=0."""
    u, v, w, th = _fields(8, 8, 16, seed=4)
    st = pip.PseudoIncompressibleState(u=u, v=v, w=w, theta=th, pi_prev=jnp.zeros_like(u))
    big = dict(sponge_coeff=0.5, sponge_width=200.0)
    out = {}
    for name, g in (("off", _pi()), ("on", _pi(**big))):
        s = st
        for _ in range(3):
            s = pip.step(s, g, 0.5)
            s = s[0] if isinstance(s, tuple) and not hasattr(s, "u") else s
        out[name] = s
    top = slice(-4, None)
    e = lambda s: float(jnp.sum(s.w[..., -5:-1] ** 2) + jnp.sum(  # noqa: E731
        (s.u[..., top] - jnp.mean(s.u[..., top], axis=(0, 1))) ** 2))
    assert e(out["on"]) < 0.7 * e(out["off"])
    for s in out.values():
        assert float(jnp.abs(s.w[..., 0]).max()) == 0.0 and float(jnp.abs(s.w[..., -1]).max()) == 0.0


def test_hand_computed_sin2_rate():
    """Independent of sponge_profile: sin2 gives coeff*sin^2(pi/2 (z-(H-W))/W)
    in the sponge, 0 below; checked on the lid-adjacent w face of both cores."""
    u, v, w, th = _fields(8, 8, 16, seed=5)
    w = w.at[..., -2].set(1.0)
    for g0, g1, f in ((_sl(), _sl(**ON), lambda g: sl.rhs(u, v, w, g, (2.0, 0.0), 1e-4, theta=th)[2]),
                      (_pi(), _pi(**ON), lambda g: pip.tendencies(u, v, w, th, None, g)[2])):
        z = float(g1.z_f[-2])                          # 450 m, sponge 280..480 m
        want = 0.02 * np.sin(0.5 * np.pi * (z - 280.0) / 200.0) ** 2
        d = np.asarray(f(g1) - f(g0))[..., -2]
        np.testing.assert_allclose(d, -want, rtol=1e-12)
