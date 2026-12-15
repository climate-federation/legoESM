"""Moisture enters the LES cores' buoyancy BY DEFAULT (user rule).

* Spectral LES (Boussinesq ``theta_v``): ``moist=None`` (default) is moist
  whenever the state carries water tracers, dry when it carries none;
  condensate loading covers every condensate slot (1-5) carried; a warm
  3-slot state is bitwise the former liquid-only form.
* Pseudo-incompressible (LEX): ``moist=None`` is moist whenever
  ``n_tracers >= 1``; ``theta_rho = theta (1 + q_v/eps)/(1 + q_t)`` with the
  condensate slots carried; vapour-only is bitwise LEX's former form.
Each check fails with the former defaults (``moist=False``) or loading.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs x64")


_DEFAULT = object()


def _spectral(moist=_DEFAULT, n=8, nz=8):
    import legoesm.atmosphere.dynamics.les.spectral_les_plane as sl
    kw = {} if moist is _DEFAULT else {"moist": moist}   # default: constructor's own
    cfg = sl.SpectralLESConfig(nx=n, ny=n, nz=nz, Lx=800.0, Ly=800.0, Lz=800.0,
                               buoyancy=True, **kw)
    return sl, sl.make_grid(cfg)


def _fields(n=8, nz=8, nt=3, seed=0):
    r = np.random.RandomState(seed)
    u = jnp.asarray(r.randn(n, n, nz))
    v = jnp.asarray(r.randn(n, n, nz))
    w = jnp.asarray(np.pad(0.1 * r.randn(n, n, nz - 1), ((0, 0), (0, 0), (1, 1))))
    th = jnp.asarray(300.0 + 0.1 * r.randn(n, n, nz))
    tr = np.zeros((n, n, nz, nt))
    tr[..., 0] = 0.012 + 0.002 * r.rand(n, n, nz)
    if nt > 1:
        tr[..., 1] = 1e-4 * r.rand(n, n, nz)
    return u, v, w, th, jnp.asarray(tr)


def _rw(sl, g, th, tr, u, v, w):
    out = sl.rhs(u, v, w, g, (0.0, 0.0), 0.0, theta=th, tracers=tr)
    return np.asarray(out[2])


def test_spectral_les_default_is_moist_with_water_dry_without():
    u, v, w, th, tr = _fields()
    sl, g_def = _spectral()
    _, g_wet = _spectral(True)
    _, g_dry = _spectral(False)
    wet = _rw(sl, g_def, th, tr, u, v, w)
    np.testing.assert_array_equal(wet, _rw(sl, g_wet, th, tr, u, v, w))
    # the moist term is resolved: dry state (no tracers) differs
    assert np.max(np.abs(wet - _rw(sl, g_def, th, None, u, v, w))) > 1e-6
    np.testing.assert_array_equal(_rw(sl, g_def, th, None, u, v, w),
                                  _rw(sl, g_dry, th, None, u, v, w))
    # explicit moist=False declares the carried tracers passive (vote V-c B)
    np.testing.assert_array_equal(_rw(sl, g_dry, th, tr, u, v, w),
                                  _rw(sl, g_dry, th, None, u, v, w))


def test_spectral_les_virtual_theta_loads_every_condensate():
    import legoesm.atmosphere.dynamics.les.spectral_les_plane as sl
    th = jnp.full((2,), 300.0)
    eps_v = 1.0 / constants.epsilon - 1.0
    warm = jnp.asarray([[0.01, 1e-3, 2e-4]] * 2)
    np.testing.assert_array_equal(
        np.asarray(sl.virtual_theta(th, warm)),
        np.asarray(th * (1.0 + eps_v * warm[..., 0] - warm[..., 1] - warm[..., 2])))
    mixed = jnp.asarray([[0.01, 1e-3, 2e-4, 3e-4, 4e-4, 5e-4, 1e8]] * 2)  # [6] = number
    expect = 300.0 * (1.0 + eps_v * 0.01 - (1e-3 + 2e-4 + 3e-4 + 4e-4 + 5e-4))
    np.testing.assert_allclose(np.asarray(sl.virtual_theta(th, mixed)), expect, rtol=1e-14)


def test_pseudo_incompressible_default_moist_and_condensate_loading():
    import legoesm.atmosphere.dynamics.les.pseudo_incompressible_plane as pi
    base = dict(nx=4, ny=4, nz=4, Lx=400.0, Ly=400.0, Lz=400.0)
    th = jnp.full((4, 4, 4), 300.0)
    reps = constants.R_v / constants.R_d
    tr1 = jnp.full((4, 4, 4, 1), 0.012)
    c1 = pi.PseudoIncompressibleConfig(n_tracers=1, **base)
    assert pi.is_moist(c1)
    np.testing.assert_array_equal(                     # LEX vapour-only form
        np.asarray(pi._theta_rho(th, tr1, c1)),
        np.asarray(th * (1.0 + reps * 0.012) / (1.0 + 0.012)))
    tr3 = jnp.concatenate([tr1, jnp.full((4, 4, 4, 2), 1e-3)], axis=-1)
    c3 = pi.PseudoIncompressibleConfig(n_tracers=3, **base)
    np.testing.assert_allclose(
        np.asarray(pi._theta_rho(th, tr3, c3)),
        300.0 * (1.0 + reps * 0.012) / (1.0 + 0.012 + 2e-3), rtol=1e-14)
    assert not pi.is_moist(pi.PseudoIncompressibleConfig(n_tracers=0, **base))
    c_passive = pi.PseudoIncompressibleConfig(n_tracers=1, moist=False, **base)
    pi.make_grid(c_passive)                          # explicit passive: allowed
    np.testing.assert_array_equal(np.asarray(pi._theta_rho(th, tr1, c_passive)),
                                  np.asarray(th))
    with pytest.raises(ValueError, match="tracer slots"):
        pi._theta_rho(th, tr3, c1)                   # state/config mismatch
    with pytest.raises(ValueError, match="tracer slots"):
        pi._theta_rho(th, None, c1)


def test_spectral_les_refuses_water_without_buoyancy():
    import legoesm.atmosphere.dynamics.les.spectral_les_plane as sl
    u, v, w, th, tr = _fields()
    g = sl.make_grid(sl.SpectralLESConfig(nx=8, ny=8, nz=8, Lx=800.0, Ly=800.0,
                                          Lz=800.0, buoyancy=False))
    with pytest.raises(ValueError, match="moisture must enter"):
        _rw(sl, g, th, tr, u, v, w)                  # moist=None: refused
    g_passive = sl.make_grid(sl.SpectralLESConfig(nx=8, ny=8, nz=8, Lx=800.0, Ly=800.0,
                                                  Lz=800.0, buoyancy=False, moist=False))
    _rw(sl, g_passive, th, tr, u, v, w)              # explicit passive: allowed
