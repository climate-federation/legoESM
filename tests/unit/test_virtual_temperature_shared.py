"""Virtual / density temperature is single-sourced (audit item 5): the
physics helper re-exports ``legoesm.thermo.virtual_temperature``, the LES /
CRM diagnostics call it, and the pseudo-incompressible theta_rho is the shared
``moist_theta_factors(density="dry")``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants, thermo
from legoesm.atmosphere.dynamics.crm import rce_diagnostics
from legoesm.atmosphere.dynamics.gcm import compressible_euler as ce
from legoesm.atmosphere.dynamics.les import column_les_diagnosis
from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip
from legoesm.atmosphere.dynamics.les import spectral_les_moist as slm
from legoesm.atmosphere.physics import _shared

_X64 = pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="needs JAX_ENABLE_X64=1")


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_bitwise_equal_to_the_former_inline_formulas(dt):
    """The removed inline bodies, verbatim, vs the shared calls: raw bits."""
    if dt == "float64" and not jax.config.read("jax_enable_x64"):
        pytest.skip("float64 needs x64")
    r = np.random.default_rng(1)
    T = jnp.asarray(250 + 50 * r.random((3, 4, 5)), dt)
    q = jnp.asarray(0.02 * r.random((3, 4, 5)), dt)
    coeff = 1.0 / constants.epsilon - 1.0

    def legacy(T, q):
        return T * (1.0 + coeff * q)
    for f, ref in ((_shared.virtual_temperature, legacy), (thermo.virtual_temperature, legacy),
                   (jax.jit(_shared.virtual_temperature), jax.jit(legacy))):   # same mode
        got, want = f(T, q), ref(T, q)
        assert got.dtype == want.dtype
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
    legacy = legacy(T, q)
    assert np.array_equal(np.asarray(_shared.virtual_temperature(T, q_v=q)), np.asarray(legacy))


def test_one_virtual_temperature():
    for mod in (rce_diagnostics, column_les_diagnosis, slm):
        assert mod.virtual_temperature is thermo.virtual_temperature, mod.__name__
    assert _shared._thermo_virtual_temperature is thermo.virtual_temperature
    assert pip.moist_theta_factors is ce.moist_theta_factors


@_X64
def test_anelastic_reference_calls_shared(monkeypatch):
    calls = []
    real = thermo.virtual_temperature
    monkeypatch.setattr(slm, "virtual_temperature", lambda *a: calls.append(1) or real(*a))
    zf = np.linspace(0, 3000, 9); zc = 0.5 * (zf[1:] + zf[:-1])
    slm.make_anelastic_reference(zc, zf, 1.0e5, 300 + 0.003 * zc, qv_prof=0.01 + 0 * zc)
    assert calls


def _legacy_theta_rho(th, tr):
    qv = tr[..., 0]                                      # former inline body, verbatim order
    qt = qv
    for k in (1, 2, 3, 4, 5):
        if tr.shape[-1] > k:
            qt = qt + tr[..., k]
    return th * (1.0 + (constants.R_v / constants.R_d) * qv) / (1.0 + qt)


@pytest.mark.parametrize("dt", ["float32", "float64"])
@pytest.mark.parametrize("ntr", [1, 3, 6, 9])
def test_pseudo_incompressible_theta_rho_is_shared_dry_form(monkeypatch, ntr, dt):
    if dt == "float64" and not jax.config.read("jax_enable_x64"):
        pytest.skip("float64 needs x64")
    cfg = pip.PseudoIncompressibleConfig(nx=4, ny=4, nz=6, Lx=1., Ly=1., Lz=1., n_tracers=ntr)
    r = np.random.default_rng(ntr)
    th = jnp.asarray(300 + r.standard_normal((4, 4, 6)), dt)
    tr = jnp.asarray(1e-3 * r.random((4, 4, 6, ntr)), dt)
    for got, want in ((pip._theta_rho(th, tr, cfg), _legacy_theta_rho(th, tr)),
                      (jax.jit(lambda a, b: pip._theta_rho(a, b, cfg))(th, tr),
                       jax.jit(_legacy_theta_rho)(th, tr))):
        assert got.dtype == want.dtype
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
    seen = []
    real = ce.moist_theta_factors
    monkeypatch.setattr(pip, "moist_theta_factors",
                        lambda *a, **k: seen.append(k["density"]) or real(*a, **k))
    pip._theta_rho(th, tr, cfg)
    assert seen == ["dry"]
    dry = cfg._replace(moist=False)
    assert pip._theta_rho(th, tr, dry) is th


def test_pseudo_incompressible_theta_rho_refuses_low_rank_tracers():
    """#2900: the shared moist_theta_factors needs >= 3-D tracers; a moist
    (nz,) theta with (nz, 1) tracers is refused with a clear ValueError
    (it used to fail with an opaque TypeError on ``None[1]``)."""
    cfg = pip.PseudoIncompressibleConfig(nx=4, ny=4, nz=6, Lx=1., Ly=1., Lz=1., n_tracers=1)
    with pytest.raises(ValueError, match=">= 3 dims"):
        pip._theta_rho(jnp.full((6,), 300.0), jnp.full((6, 1), 1e-3), cfg)
