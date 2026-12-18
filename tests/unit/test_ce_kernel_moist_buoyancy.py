"""Moisture enters buoyancy in the shared compressible-Euler acoustic kernels
(``compressible_euler.acoustic_column_kernel`` / ``semi_implicit_acoustic_
column_kernel`` / ``acoustic_substeps_semi_implicit``) and in the lat-lon C-grid
CE built on them, via the shared ``moist_density_temperature``.

1. Dry path bit for bit: no ``theta_rho_fn``, or one that returns its argument.
2. Moist w-update == dry w-update at theta' + (theta_rho - theta): the EOS,
   the PGF coefficient and the buoyancy all take theta_rho (total-density form).
3. The lat-lon C-grid CE calls the shared ``moist_density_temperature``;
   condensate loading pulls a resting column down, ``moist_buoyancy=False``
   keeps it at rest.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler as ce
from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="needs JAX_ENABLE_X64=1")


def _bitwise_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a.view(np.uint8), b.view(np.uint8)))


@pytest.fixture(scope="module")
def column():
    hc = create_height_coordinate(n_levels=10, H=20000.0)
    rng = np.random.default_rng(0)
    n = 6
    w = jnp.asarray(rng.standard_normal((n, 11)) * 0.1).at[:, 0].set(0.0).at[:, -1].set(0.0)
    th = jnp.asarray(rng.standard_normal((n, 10)) * 0.5)
    rho = jnp.asarray(rng.standard_normal((n, 10)) * 1e-3)
    q = jnp.asarray(np.abs(rng.standard_normal((n, 10))) * 5e-3)
    return hc, jnp.ones((n,)), w, th, rho, q


KERNELS = [
    lambda w, t, r, hc, J, **k: ce.acoustic_column_kernel(w, t, r, hc, J, 2.0, 0.1, 9.81, **k),
    lambda w, t, r, hc, J, **k: ce.semi_implicit_acoustic_column_kernel(
        w, t, r, hc, J, 2.0, 0.1, 9.81, **k),
]


@pytest.mark.parametrize("kern", KERNELS, ids=["explicit", "semi_implicit"])
def test_dry_path_bitwise(column, kern):
    hc, J, w, th, rho, _ = column
    base = kern(w, th, rho, hc, J)
    for fn in (None, lambda theta: theta):
        out = kern(w, th, rho, hc, J, theta_rho_fn=fn)
        assert all(_bitwise_equal(a, b) for a, b in zip(out, base))


@pytest.mark.parametrize("kern", KERNELS, ids=["explicit", "semi_implicit"])
def test_moist_w_update_is_dry_update_at_theta_rho(column, kern):
    hc, J, w, th, rho, q = column
    fac = 1.0 + 0.608 * q - 2.0 * q          # vapour lightens, condensate loads
    moist = kern(w, th, rho, hc, J, theta_rho_fn=lambda theta: theta * fac)
    theta_total = hc.theta_ref + th
    delta = theta_total * fac - theta_total
    dry_shifted = kern(w, th + delta, rho, hc, J)
    np.testing.assert_allclose(moist[0], dry_shifted[0], rtol=0, atol=1e-11)
    assert float(jnp.max(jnp.abs(moist[0] - kern(w, th, rho, hc, J)[0]))) > 1e-6
    # rho' (continuity) and the dry theta' prognostic never see theta_rho directly
    dry = kern(w, th, rho, hc, J)
    assert not np.allclose(moist[0], dry[0])


# --- lat-lon C-grid CE on the shared kernel ---------------------------------

def _cgrid(q_c, moist=True, si=False, ib=False):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere._future.compressible_euler_latlon_cgrid import (
        CGridLatLonCompressibleEulerConfig, CGridLatLonNonHydrostaticState)
    grid = create_latlon_grid(n_lat=12, n_lon=24)
    hc = create_height_coordinate(n_levels=8, H=30000.0)
    tm = compute_terrain_metric(jnp.zeros((12, 24)), hc)
    z = jnp.zeros((12, 24, 8))
    st = CGridLatLonNonHydrostaticState(
        u=jnp.zeros((12, 25, 8)), v=jnp.zeros((13, 24, 8)), w=jnp.zeros((12, 24, 9)),
        theta_prime=z, rho_prime=z, phis=jnp.zeros((12, 24)),
        tracers={"q_v": z, "q_c": z.at[6, 12, 4].set(q_c)})
    cfg = CGridLatLonCompressibleEulerConfig(
        euler=ce.CompressibleEulerConfig(moist_buoyancy=moist, semi_implicit_acoustic=si,
                                         implicit_buoyancy=ib))
    return st, grid, hc, tm, cfg


SI = [(False, False), (True, False), (True, True)]


@pytest.mark.parametrize("si,ib", SI, ids=["explicit", "si", "si_implicit_buoy"])
def test_cgrid_condensate_loading_pulls_down(monkeypatch, si, ib):
    from legoesm.atmosphere._future import compressible_euler_latlon_cgrid as cg
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic
    assert cg.moist_density_temperature is primitive_eq_generic.moist_density_temperature
    calls = []
    real = cg.moist_density_temperature
    monkeypatch.setattr(cg, "moist_density_temperature",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    # constant-pressure construction for the moist EOS: rho theta_rho =
    # rho_0 theta_0 (theta' = 0, theta_rho = theta_0 (1 - q_c)) so pi' = 0 and
    # only the condensate-loading buoyancy acts: both interfaces of the loaded
    # cell accelerate downward.
    q_c = 1e-2
    st, grid, hc, tm, cfg = _cgrid(q_c, si=si, ib=ib)
    rho0 = float(hc.rho_ref[4])
    st = st._replace(rho_prime=st.rho_prime.at[6, 12, 4].set(rho0 / (1.0 - q_c) - rho0))
    out = cg.cgrid_latlon_nh_step(st, grid, hc, tm, dt=2.0, config=cfg)
    assert calls
    assert float(out.w[6, 12, 4]) < -1e-4 and float(out.w[6, 12, 5]) < -1e-4
    st, grid, hc, tm, cfg = _cgrid(1e-2, moist=False, si=si, ib=ib)
    out_off = cg.cgrid_latlon_nh_step(st, grid, hc, tm, dt=2.0, config=cfg)
    assert float(jnp.max(jnp.abs(out_off.w))) == 0.0  # passive water: rest stays rest


@pytest.mark.parametrize("si,ib", SI, ids=["explicit", "si", "si_implicit_buoy"])
def test_cgrid_zero_water_is_the_dry_run(si, ib):
    from legoesm.atmosphere._future import compressible_euler_latlon_cgrid as cg
    st, grid, hc, tm, cfg = _cgrid(0.0, si=si, ib=ib)
    th = st.theta_prime.at[3, 5, 2].set(1.0)
    wet = cg.cgrid_latlon_nh_step(st._replace(theta_prime=th), grid, hc, tm, dt=2.0, config=cfg)
    dry = cg.cgrid_latlon_nh_step(st._replace(theta_prime=th, tracers={}), grid, hc, tm,
                                  dt=2.0, config=cfg)
    for k in ("u", "v", "w", "theta_prime", "rho_prime"):
        assert _bitwise_equal(getattr(wet, k), getattr(dry, k)), k


def test_cgrid_slow_pgf_uses_theta_rho():
    """Slow horizontal PGF: with spatially varying vapour + condensate the
    moist du/dt, dv/dt equal the dry ones evaluated at theta' + (theta_rho -
    theta) (EOS and PGF coefficient both on theta_rho); vapour lightens
    (theta_rho > theta), condensate loads."""
    from legoesm.atmosphere._future import compressible_euler_latlon_cgrid as cg
    from legoesm.thermo import density_temperature
    st, grid, hc, tm, cfg = _cgrid(0.0)
    rng = np.random.default_rng(3)
    qv = jnp.asarray(np.abs(rng.standard_normal((12, 24, 8))) * 8e-3)
    qc = jnp.asarray(np.abs(rng.standard_normal((12, 24, 8))) * 1e-3)
    th = jnp.asarray(rng.standard_normal((12, 24, 8)) * 0.5)
    rho = jnp.asarray(rng.standard_normal((12, 24, 8)) * 1e-3)
    st = st._replace(theta_prime=th, rho_prime=rho, tracers={"q_v": qv, "q_c": qc})
    moist = cg.cgrid_latlon_nh_slow_tendencies(st, grid, hc, tm, cfg)
    theta_total = hc.theta_ref + th
    delta = density_temperature(theta_total, qv, qc) - theta_total
    assert float(jnp.mean(density_temperature(theta_total, qv, 0.0) - theta_total)) > 0
    dry = cg.cgrid_latlon_nh_slow_tendencies(
        st._replace(theta_prime=th + delta, tracers={}), grid, hc, tm, cfg)
    for k in ("du_dt", "dv_dt"):
        a, b = getattr(moist, k).data, getattr(dry, k).data
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
        off = cg.cgrid_latlon_nh_slow_tendencies(st._replace(tracers={}), grid, hc, tm, cfg)
        assert float(jnp.max(jnp.abs(a - getattr(off, k).data))) > 1e-6
