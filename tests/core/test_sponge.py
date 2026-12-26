"""Shared top-sponge profiles (legoesm.core.sponge).

1. Each shared function reproduces, BITWISE, the expression its consumers used
   before consolidation (the literal pre-PR formulas are written out here).
2. Every consumer dycore uses the shared symbol (identity / spy tests), so a
   local re-derivation cannot creep back in.
3. Spectral NH and MPAS compressible Euler use the sin2 taper only (the
   unselected ``sponge_profile_shape`` opt-in from #2879 was withdrawn in
   #2888).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core import sponge

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"),
    reason="sponge bit-identity tests need JAX_ENABLE_X64=1",
)


def _bitwise_equal(a, b):
    """Same shape, dtype and raw bytes (catches -0.0 vs 0.0, dtype drift)."""
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a.view(np.uint8), b.view(np.uint8)))


# --- 1. bitwise vs the pre-consolidation expressions --------------------------

@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("jit", [False, True])
def test_height_profile_matches_legacy_expression(dtype, jit):
    z = jnp.linspace(0.0, 20000.0, 57).astype(dtype)
    H, W, c = 20000.0, 7000.0, 0.05

    def legacy(z, shape):
        frac = jnp.clip((z - (H - W)) / W, 0.0, 1.0)
        if shape == "sam_rational":
            zzz = 100.0 * frac ** 2
            return c * zzz / (1.0 + zzz)
        return c * jnp.sin(0.5 * jnp.pi * frac) ** 2

    for shape in sponge.SPONGE_SHAPES:
        f_new = lambda q, s=shape: sponge.sponge_profile(q, H, W, c, shape=s)
        f_old = lambda q, s=shape: legacy(q, s)
        if jit:
            f_new, f_old = jax.jit(f_new), jax.jit(f_old)
        assert _bitwise_equal(f_new(z), f_old(z))


def test_sigma_taper_matches_spectral_and_driver_expressions():
    sig = jnp.linspace(0.003, 0.997, 40)
    st, tau, dt, kmax = 0.12, 86400.0, 600.0, 3.0 / 86400.0
    arg = jnp.clip((st - sig) / st, 0.0, 1.0)
    # spectral_pe.compute_sponge_factor (pre-PR)
    old_spe = jnp.exp(-(jnp.sin(0.5 * jnp.pi * arg) ** 2 / tau) * dt)
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import compute_sponge_factor
    assert _bitwise_equal(compute_sponge_factor(sig, st, tau, dt), old_spe)
    # driver lat-lon / MPAS sponge rate (pre-PR)
    old_drv = kmax * jnp.sin(0.5 * jnp.pi * arg) ** 2
    assert _bitwise_equal(kmax * sponge.sigma_sponge_taper(sig, st), old_drv)


def test_del2_profiles_match_legacy_and_share_shape():
    m = np.asarray(sponge.del2_sponge_multiplier(30, 3, 8.0))
    k = jnp.arange(30)
    legacy = np.asarray(jnp.asarray(8.0) ** (jnp.maximum(3 - k, 0) / 3))  # pre-PR MPAS body
    assert _bitwise_equal(m, legacy)
    assert np.array_equal(np.asarray(sponge.del2_sponge_multiplier(30, 0, 8.0)), np.ones(30))
    a = sponge.del2_sponge_additive(30, 3, 8.0, 0.0016)
    assert a == tuple(0.0016 * 8.0 ** (-kk / 3) if kk < 3 else 0.0 for kk in range(30))
    # same geometric shape relative to the top layer (the two conventions)
    np.testing.assert_allclose(np.array(a[:3]) / a[0], m[:3] / m[0], rtol=1e-15)


def test_unknown_shape_raises():
    with pytest.raises(ValueError, match="sponge profile shape"):
        sponge.sponge_profile(jnp.zeros(3), 1000.0, 500.0, 0.05, shape="bogus")
    with pytest.raises(ValueError, match="sponge profile shape"):
        sponge.sigma_sponge_taper(jnp.zeros(3), 0.1, shape="bogus")


@pytest.mark.parametrize("rate_dt", [1.0e-3, 0.5, 20.0])
def test_w_sponge_step_keeps_the_energy_at_any_time_step(rate_dt):
    """``w^2/2`` of the half levels (half to each adjacent layer) plus
    ``c_v T`` with ``T ~ theta^(c_p/c_v)`` is unchanged in every column, and w
    only ever decays (an explicit RK3 stage gains energy like rate_dt^4 and
    amplifies past 2.5)."""
    from legoesm import constants
    w = jnp.array([0.0, 3.0, -8.0, 12.0, 0.0])
    theta = jnp.array([420.0, 380.0, 330.0, 300.0])
    T = jnp.array([215.0, 230.0, 255.0, 288.0])
    rate = jnp.array([1.0, 0.8, 0.3, 0.0, 0.0])
    load = jnp.array([1.0, 1.001, 1.01, 1.02])
    decay, dth = sponge.w_sponge_step(w, theta, T, rate, rate_dt, load)
    assert jnp.all((decay > 0.0) & (decay <= 1.0)) and jnp.all(dth >= 0.0)
    T_new = T * (1.0 + dth / theta) ** (constants.c_pd / constants.c_vd)

    def energy(w, T):
        ke = 0.5 * w ** 2
        return load * 0.5 * (ke[:-1] + ke[1:]) + constants.c_vd * T
    e0 = energy(w, T)
    gain = energy(w * decay, T_new) - e0
    lost = energy(w, T) - energy(w * decay, T)
    assert float(jnp.max(lost)) > 0.0
    np.testing.assert_allclose(gain, 0.0, atol=1.0e-14 * float(jnp.max(e0)))


def test_w_sponge_step_heats_only_what_the_rounded_wind_loses():
    """fp32: a decay that rounds to one leaves the wind as it was, so it may
    not heat; one that acts heats by the loss of the stored wind."""
    w = jnp.array([0.0, 128.0, 0.0], jnp.float32)
    theta, T = (jnp.array(x, jnp.float32) for x in ([400.0, 350.0], [220.0, 240.0]))
    for rate_dt, acts in ((1.0e-8, False), (1.0e-3, True)):
        decay, dth = sponge.w_sponge_step(w, theta, T, jnp.full(3, rate_dt), 1.0)
        assert decay.dtype == w.dtype
        assert bool(jnp.any(decay * w != w)) == acts
        assert bool(jnp.any(dth != 0.0)) == acts


def test_w_sponge_rate_leaves_the_ground_alone():
    """A sponge deeper than the model reaches the ground, where ``w`` follows
    the terrain and is set again after the step."""
    z = jnp.array([5000.0, 3000.0, 1000.0, 0.0])
    full = sponge.sponge_profile(z, 5000.0, 10000.0, 0.05)
    rate = sponge.w_sponge_rate(z, 5000.0, 10000.0, 0.05)
    assert full[-1] > 0.0 and rate[-1] == 0.0
    np.testing.assert_array_equal(rate[:-1], full[:-1])


# --- 2. consumers use the shared symbols ---------------------------------------

def test_consumers_bind_the_shared_symbols():
    from legoesm.atmosphere.dynamics.gcm import (
        compressible_euler_mpas, primitive_eq_mpas, spectral_nh, spectral_pe)
    from legoesm.atmosphere.dynamics.les import (
        compressible_euler_plane, compressible_euler_plane_halo, les_vertical_mapping)
    for mod in (spectral_nh, compressible_euler_mpas, compressible_euler_plane,
                les_vertical_mapping):
        assert mod.sponge_profile is sponge.sponge_profile, mod.__name__
    for mod in (spectral_nh, compressible_euler_mpas, compressible_euler_plane):
        assert mod.w_sponge_step is sponge.w_sponge_step, mod.__name__
    assert (compressible_euler_plane_halo.plane_all_field_sponge
            is compressible_euler_plane.plane_all_field_sponge)
    assert spectral_pe.sigma_sponge_taper is sponge.sigma_sponge_taper
    assert primitive_eq_mpas.del2_sponge_multiplier is sponge.del2_sponge_multiplier
    from legoesm.atmosphere import dynamics
    assert dynamics.sponge_profile is sponge.sponge_profile


def test_function_scope_consumers_import_the_shared_symbols():
    """The lat-lon PE sponge, the FV3 duo lanes and the driver import the
    shared symbol inside a function (no module attribute to compare), so check
    the source: the shared import is there and the inline tapers are gone."""
    import inspect
    from legoesm.atmosphere.dynamics.gcm import fv3_duo_dynamics
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pel
    from legoesm.core import fv3_dsw_tail_3d, fv3_native_dsw_tail_3d
    from legoesm.driver import model_driver
    for mod in (fv3_duo_dynamics, fv3_dsw_tail_3d, fv3_native_dsw_tail_3d):
        src = inspect.getsource(mod)
        assert "from legoesm.core.sponge import del2_sponge_additive" in src
        assert src.count("del2_sponge_additive(") == 1   # the call, not just the import
        assert "sponge_d2_profile" not in src and "math.pi" not in src.split(
            "del2_sponge_additive(")[1][:400]
    assert "from legoesm.core.sponge import sponge_profile" in inspect.getsource(pel)
    drv = inspect.getsource(model_driver)
    assert drv.count("sigma_sponge_taper(") == 2
    assert "jnp.sin(0.5 * jnp.pi * frac)" not in drv
    assert "jnp.sin(0.5 * jnp.pi * _frac)" not in drv


def test_latlon_pe_sponge_calls_the_shared_profile(monkeypatch):
    """Spy: the lat-lon PE dissipation must call the shared sponge_profile
    when its sponge is on."""
    from tests.atmosphere.dycore.regression.test_latlon_frictional_heating import (
        _cfg, _coord, _random_state)
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pel
    real, calls = sponge.sponge_profile, []

    def spy(*a, **k):
        calls.append(k.get("shape"))
        return real(*a, **k)
    monkeypatch.setattr(pel, "sponge_profile", spy)
    grid, u, v, T, p_s, _ = _random_state(0)
    z = jnp.zeros_like
    pel.latlon_dissipation(z(u), z(v), z(T), u, v, T, p_s, grid, _coord("sigma"),
                           _cfg(False, A_h=0.0, sponge_coeff=1.0e-4), 300.0, False)
    assert calls == ["sin2"]


# --- 3. spectral NH / MPAS CE carry no sponge-shape knob (#2888) -------------

def test_nh_mpas_have_no_sponge_shape_knob():
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig)
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import SpectralNHConfig
    assert "sponge_profile_shape" not in SpectralNHConfig._fields
    assert "sponge_profile_shape" not in MPASCompressibleEulerConfig._fields
