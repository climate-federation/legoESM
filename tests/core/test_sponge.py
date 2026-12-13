"""Shared top-sponge profiles (legoesm.core.sponge).

1. Each shared function reproduces, BITWISE, the expression its consumers used
   before consolidation (the literal pre-PR formulas are written out here).
2. Every consumer dycore uses the shared symbol (identity / spy tests), so a
   local re-derivation cannot creep back in.
3. The new opt-in ``sponge_profile_shape`` on spectral NH and MPAS
   compressible Euler: default "sin2" unchanged, "sam_rational" applies the
   SAM taper, typos raise.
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


# --- 2. consumers use the shared symbols ---------------------------------------

def test_consumers_bind_the_shared_symbols():
    from legoesm.atmosphere.dynamics.gcm import (
        compressible_euler_mpas, primitive_eq_mpas, spectral_nh, spectral_pe)
    from legoesm.atmosphere.dynamics.les import (
        compressible_euler_plane, compressible_euler_plane_halo, les_vertical_mapping)
    for mod in (spectral_nh, compressible_euler_mpas, compressible_euler_plane,
                compressible_euler_plane_halo, les_vertical_mapping):
        assert mod.sponge_profile is sponge.sponge_profile, mod.__name__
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
    """Spy: the lat-lon PE dissipation (function-scope import) must call
    legoesm.core.sponge.sponge_profile when its sponge is on."""
    from tests.atmosphere.dycore.regression.test_latlon_frictional_heating import (
        _cfg, _coord, _random_state)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import latlon_dissipation
    real, calls = sponge.sponge_profile, []

    def spy(*a, **k):
        calls.append(k.get("shape"))
        return real(*a, **k)
    monkeypatch.setattr(sponge, "sponge_profile", spy)
    grid, u, v, T, p_s, _ = _random_state(0)
    z = jnp.zeros_like
    latlon_dissipation(z(u), z(v), z(T), u, v, T, p_s, grid, _coord("sigma"),
                       _cfg(False, A_h=0.0, sponge_coeff=1.0e-4), 300.0, False)
    assert calls == ["sin2"]


# --- 3. opt-in sponge shape on spectral NH and MPAS compressible Euler ---------

def _spectral_nh_case():
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import nh_rest_state_spectral
    g = create_gaussian_grid(n_max=10)
    hc = create_height_coordinate(10, 30000.0)
    tm = compute_terrain_metric(jnp.zeros((g.n_lat, g.n_lon)), hc)
    st = nh_rest_state_spectral(g, hc, n_tracers=0)
    rng = np.random.default_rng(0)
    ls = np.asarray(g.ls)
    keep = ((ls > 0) & (ls <= int(0.6 * g.n_max)))[:, None]   # inside the 2/3 mask
    bump = lambda x, a: x.replace(
        data=x.data + a * keep * rng.standard_normal(x.data.shape))
    st = st._replace(vor_hat=bump(st.vor_hat, 1e-6), w_hat=bump(st.w_hat, 1e-3),
                     theta_prime_hat=bump(st.theta_prime_hat, 1e-2))
    return g, hc, tm, st


def test_spectral_nh_sponge_shape_option():
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        SpectralNHConfig, spectral_nh_slow_tendencies)
    g, hc, tm, st = _spectral_nh_case()
    assert SpectralNHConfig().sponge_profile_shape == "sin2"
    kw = dict(sponge_coeff=0.05, sponge_width=12000.0)
    t_sin = spectral_nh_slow_tendencies(st, g, hc, tm, SpectralNHConfig(**kw))
    t_sam = spectral_nh_slow_tendencies(
        st, g, hc, tm, SpectralNHConfig(sponge_profile_shape="sam_rational", **kw))
    H = hc.H
    for zc, name in ((hc.z_full, "vor_hat"), (hc.z_half, "w_hat")):
        d = (sponge.sponge_profile(zc, H, 12000.0, 0.05, "sin2")
             - sponge.sponge_profile(zc, H, 12000.0, 0.05, "sam_rational"))
        want = d * getattr(st, name).data              # -sam*f - (-sin*f)
        got = getattr(t_sam, name).data - getattr(t_sin, name).data
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0, atol=1e-15)
        assert float(jnp.max(jnp.abs(want))) > 0.0
    with pytest.raises(ValueError, match="sponge profile shape"):
        spectral_nh_slow_tendencies(st, g, hc, tm,
                                    SpectralNHConfig(sponge_profile_shape="x", **kw))
    with pytest.raises(ValueError, match="sponge profile shape"):   # sponge off too
        spectral_nh_slow_tendencies(st, g, hc, tm, SpectralNHConfig(
            sponge_profile_shape="x", sponge_coeff=0.0))


def test_mpas_ce_sponge_shape_option():
    from legoesm.core.field import Field
    from legoesm.core.state import MPASNonHydrostaticState
    from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig, mpas_compressible_euler_slow_tendencies)
    mesh = create_voronoi_mesh(1, lloyd_iterations=2)
    hc = create_height_coordinate(8, 12000.0)
    tm = compute_terrain_metric(jnp.zeros(mesh.nCells), hc)
    r = np.random.RandomState(1)
    nC, nE, L = mesh.nCells, mesh.nEdges, 8
    f = lambda a, n, d: Field(data=jnp.asarray(a), name=n, dims=d, units="")
    st = MPASNonHydrostaticState(
        u=f(2.0 * r.randn(nE, L), "u", ("nEdges", "nlev")),
        w=f(np.pad(0.1 * r.randn(nC, L - 1), ((0, 0), (1, 1))), "w", ("nCells", "nlev_half")),
        theta_prime=f(0.5 * r.randn(nC, L), "theta_prime", ("nCells", "nlev")),
        rho_prime=f(np.zeros((nC, L)), "rho_prime", ("nCells", "nlev")),
        phis=f(np.zeros(nC), "phis", ("nCells",)),
        tracers=f(np.zeros((nC, L, 0)), "tracers", ("nCells", "nlev", "tracer")))
    assert MPASCompressibleEulerConfig().sponge_profile_shape == "sin2"
    kw = dict(sponge_coeff=0.05, sponge_width=5000.0)
    a = mpas_compressible_euler_slow_tendencies(st, mesh, hc, tm, MPASCompressibleEulerConfig(**kw))
    b = mpas_compressible_euler_slow_tendencies(
        st, mesh, hc, tm, MPASCompressibleEulerConfig(sponge_profile_shape="sam_rational", **kw))
    d = (sponge.sponge_profile(hc.z_full, hc.H, 5000.0, 0.05, "sin2")
         - sponge.sponge_profile(hc.z_full, hc.H, 5000.0, 0.05, "sam_rational"))
    np.testing.assert_allclose(np.asarray(b.du_dt.data - a.du_dt.data),
                               np.asarray(d * st.u.data), rtol=0, atol=1e-14)
    assert float(jnp.max(jnp.abs(d))) > 0.0
    # half levels (w): the second sponge_profile call must also take the shape
    dh = (sponge.sponge_profile(hc.z_half, hc.H, 5000.0, 0.05, "sin2")
          - sponge.sponge_profile(hc.z_half, hc.H, 5000.0, 0.05, "sam_rational"))
    np.testing.assert_allclose(np.asarray(b.dw_dt.data - a.dw_dt.data),
                               np.asarray(dh * st.w.data), rtol=0, atol=1e-14)
    assert float(jnp.max(jnp.abs(dh * st.w.data))) > 0.0
