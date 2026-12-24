"""Tests for ``lax.scan`` acoustic substeps and ``exchange_lat_halos_packed``.

Verifies:
1. ``acoustic_substeps`` and ``acoustic_substeps_semi_implicit`` with
   ``unroll=1`` (rolled ``jax.lax.scan``) match ``unroll=True`` in both
   forward values and reverse-mode ``jax.grad`` to machine precision.
2. ``n_substeps=0`` is an identity no-op and ``n_substeps < 0`` raises.
3. ``exchange_lat_halos_packed`` on 1-D ``('lat',)`` and 2-D ``('lat', 'lon')``
   meshes is bit-identical to per-field ``make_latlon_band_pad_body`` /
   ``make_latlon_2d_pad_body`` in forward values and matches reverse-mode
   ``jax.grad`` across mixed scalar/vector 2-D and 3-D fields.
4. Non-vacuous controls: flipping ``negate`` changes polar ghost rows;
   length mismatches and unsupported mesh axes raise ``ValueError``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    CompressibleEulerConfig,
    acoustic_substeps,
    acoustic_substeps_semi_implicit,
)
from legoesm.core.field import Field
from legoesm.core.state import NonHydrostaticState, NonHydrostaticTendencies
from legoesm.grids.vertical import TerrainMetric, create_height_coordinate
from legoesm.parallel.latlon_spmd import (
    exchange_lat_halos_packed,
    make_latlon_2d_pad_body,
    make_latlon_band_pad_body,
)
from legoesm.parallel.shard_map_compat import shard_map
from legoesm.timestepping.split_explicit import SplitExplicitConfig


@pytest.fixture(autouse=True)
def _scoped_x64():
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _make_nh_fixture(n_lat: int = 4, n_lon: int = 6, n_lev: int = 5):
    rng = np.random.default_rng(42)
    hc = create_height_coordinate(n_lev, H=15000.0)
    phis = jnp.zeros((n_lat, n_lon), dtype=jnp.float64)
    metric = TerrainMetric(
        z_s=jnp.zeros((n_lat, n_lon), dtype=jnp.float64),
        jacobian=jnp.ones((n_lat, n_lon), dtype=jnp.float64),
        z_full_3d=jnp.broadcast_to(hc.z_full, (n_lat, n_lon, n_lev)),
        z_half_3d=jnp.broadcast_to(hc.z_half, (n_lat, n_lon, n_lev + 1)),
    )
    cfg = CompressibleEulerConfig(n_acoustic_substeps=4)
    se_cfg = SplitExplicitConfig()

    w = jnp.zeros((n_lat, n_lon, n_lev + 1), dtype=jnp.float64)
    w = w.at[..., 1:-1].set(0.05 * rng.standard_normal((n_lat, n_lon, n_lev - 1)))
    theta_p = jnp.asarray(0.5 * rng.standard_normal((n_lat, n_lon, n_lev)), dtype=jnp.float64)
    rho_p = jnp.asarray(1e-3 * rng.standard_normal((n_lat, n_lon, n_lev)), dtype=jnp.float64)
    u = jnp.zeros((n_lat, n_lon, n_lev), dtype=jnp.float64)
    v = jnp.zeros((n_lat, n_lon, n_lev), dtype=jnp.float64)
    tracers = jnp.zeros((n_lat, n_lon, n_lev, 0), dtype=jnp.float64)

    state = NonHydrostaticState(
        u=Field(u, name="u", dims=("lat", "lon", "lev"), units="m/s"),
        v=Field(v, name="v", dims=("lat", "lon", "lev"), units="m/s"),
        w=Field(w, name="w", dims=("lat", "lon", "half_lev"), units="m/s"),
        theta_prime=Field(theta_p, name="theta_prime", dims=("lat", "lon", "lev"), units="K"),
        rho_prime=Field(rho_p, name="rho_prime", dims=("lat", "lon", "lev"), units="kg/m^3"),
        phis=Field(phis, name="phis", dims=("lat", "lon"), units="m^2/s^2"),
        tracers=Field(tracers, name="tracers"),
    )
    slow = NonHydrostaticTendencies(
        du_dt=state.u.replace(data=jnp.zeros_like(u)),
        dv_dt=state.v.replace(data=jnp.zeros_like(v)),
        dw_dt=state.w.replace(data=jnp.zeros_like(w)),
        dtheta_prime_dt=state.theta_prime.replace(data=jnp.zeros_like(theta_p)),
        drho_prime_dt=state.rho_prime.replace(data=jnp.zeros_like(rho_p)),
        dphis_dt=state.phis.replace(data=jnp.zeros_like(phis)),
        dtracers_dt=state.tracers.replace(data=jnp.zeros_like(tracers)),
    )
    return state, slow, hc, metric, cfg, se_cfg


@pytest.mark.parametrize("fn", [acoustic_substeps, acoustic_substeps_semi_implicit])
def test_acoustic_scan_matches_unrolled_forward_and_grad(fn):
    state, slow, hc, metric, cfg, se_cfg = _make_nh_fixture()
    dt_s = 1.0
    n_sub = 4

    def _run(w_arr, tp_arr, rp_arr, *, unroll):
        st = state._replace(
            w=state.w.replace(data=w_arr),
            theta_prime=state.theta_prime.replace(data=tp_arr),
            rho_prime=state.rho_prime.replace(data=rp_arr),
        )
        out = fn(st, slow, dt_s, n_sub, se_cfg, hc, metric, cfg, unroll=unroll)
        return out.w.data, out.theta_prime.data, out.rho_prime.data

    out_scan = jax.jit(lambda w, t, r: _run(w, t, r, unroll=1))(
        state.w.data, state.theta_prime.data, state.rho_prime.data,
    )
    out_unroll = jax.jit(lambda w, t, r: _run(w, t, r, unroll=True))(
        state.w.data, state.theta_prime.data, state.rho_prime.data,
    )
    for a, b in zip(out_scan, out_unroll):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-13)

    def _loss(w_arr, tp_arr, rp_arr, *, unroll):
        wo, to, ro = _run(w_arr, tp_arr, rp_arr, unroll=unroll)
        return jnp.sum(wo ** 2) + 1e-2 * jnp.sum(to ** 2) + 1e4 * jnp.sum(ro ** 2)

    g_scan = jax.grad(lambda w, t, r: _loss(w, t, r, unroll=1), argnums=(0, 1, 2))(
        state.w.data, state.theta_prime.data, state.rho_prime.data,
    )
    g_unroll = jax.grad(lambda w, t, r: _loss(w, t, r, unroll=True), argnums=(0, 1, 2))(
        state.w.data, state.theta_prime.data, state.rho_prime.data,
    )
    for ga, gb in zip(g_scan, g_unroll):
        assert jnp.all(jnp.isfinite(ga))
        np.testing.assert_allclose(np.asarray(ga), np.asarray(gb), rtol=1e-12, atol=1e-12)

    # Non-vacuous check: unroll=1 actually lowers to a rolled lax.scan primitive
    # with length == n_sub and unroll == 1 (a Python for-loop would emit 0 scan eqns).
    jaxpr_scan = jax.make_jaxpr(lambda w, t, r: _run(w, t, r, unroll=1))(
        state.w.data, state.theta_prime.data, state.rho_prime.data,
    )
    scan_eqns = [e for e in jaxpr_scan.jaxpr.eqns if e.primitive.name == "scan"]
    assert len(scan_eqns) == 1
    assert scan_eqns[0].params["length"] == n_sub
    assert scan_eqns[0].params["unroll"] == 1

    # Zero substeps is identity; negative raises ValueError.
    out_zero = fn(state, slow, dt_s, 0, se_cfg, hc, metric, cfg)
    np.testing.assert_array_equal(np.asarray(out_zero.w.data), np.asarray(state.w.data))
    with pytest.raises(ValueError, match="n_substeps"):
        fn(state, slow, dt_s, -1, se_cfg, hc, metric, cfg)


def test_exchange_lat_halos_packed_1d_and_2d_parity_and_grad():
    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("Requires >= 4 JAX devices")

    rng = np.random.default_rng(7)
    f_scalar = jnp.asarray(rng.standard_normal((8, 12, 3)), dtype=jnp.float64)
    f_vec = jnp.asarray(rng.standard_normal((8, 12, 3)), dtype=jnp.float64)
    f_2d = jnp.asarray(rng.standard_normal((8, 12)), dtype=jnp.float64)

    # --- 1-D ('lat',) mesh ---
    mesh_1d = Mesh(np.array(devices[:2]), ("lat",))
    sh3_1d = NamedSharding(mesh_1d, P("lat", None, None))
    sh2_1d = NamedSharding(mesh_1d, P("lat", None))
    fs_1d = jax.device_put(f_scalar, sh3_1d)
    fv_1d = jax.device_put(f_vec, sh3_1d)
    f2_1d = jax.device_put(f_2d, sh2_1d)

    packed_1d = exchange_lat_halos_packed(
        (fs_1d, fv_1d, f2_1d), mesh_1d, halo=1, negate=(False, True, False),
    )
    ref_s = shard_map(
        make_latlon_band_pad_body(mesh_1d, halo=1, negate=False),
        mesh=mesh_1d, in_specs=P("lat", None, None), out_specs=P("lat", None, None),
        check_vma=False,
    )(fs_1d)
    ref_v = shard_map(
        make_latlon_band_pad_body(mesh_1d, halo=1, negate=True),
        mesh=mesh_1d, in_specs=P("lat", None, None), out_specs=P("lat", None, None),
        check_vma=False,
    )(fv_1d)
    ref_2 = shard_map(
        make_latlon_band_pad_body(mesh_1d, halo=1, negate=False),
        mesh=mesh_1d, in_specs=P("lat", None), out_specs=P("lat", None),
        check_vma=False,
    )(f2_1d)
    for got, ref in zip(packed_1d, (ref_s, ref_v, ref_2)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # Non-vacuous control: wrong negate flag changes polar ghost rows of f_vec.
    wrong_1d = exchange_lat_halos_packed((fv_1d,), mesh_1d, halo=1, negate=False)[0]
    assert float(jnp.max(jnp.abs(wrong_1d - ref_v))) > 1e-2

    # --- 2-D ('lat', 'lon') mesh + reverse-mode jax.grad ---
    mesh_2d = Mesh(np.array(devices[:4]).reshape(2, 2), ("lat", "lon"))
    sh3_2d = NamedSharding(mesh_2d, P("lat", "lon", None))
    fs_2d = jax.device_put(f_scalar, sh3_2d)
    fv_2d = jax.device_put(f_vec, sh3_2d)

    packed_2d = exchange_lat_halos_packed(
        (fs_2d, fv_2d), mesh_2d, halo=1, negate=(False, True),
    )
    ref_s2 = shard_map(
        make_latlon_2d_pad_body(mesh_2d, halo=1, negate=False),
        mesh=mesh_2d, in_specs=P("lat", "lon", None), out_specs=P("lat", "lon", None),
        check_vma=False,
    )(fs_2d)
    ref_v2 = shard_map(
        make_latlon_2d_pad_body(mesh_2d, halo=1, negate=True),
        mesh=mesh_2d, in_specs=P("lat", "lon", None), out_specs=P("lat", "lon", None),
        check_vma=False,
    )(fv_2d)
    np.testing.assert_array_equal(np.asarray(packed_2d[0]), np.asarray(ref_s2))
    np.testing.assert_array_equal(np.asarray(packed_2d[1]), np.asarray(ref_v2))

    # Gradient parity on 2-D mesh
    def _loss_packed(a, b):
        pa, pb = exchange_lat_halos_packed((a, b), mesh_2d, halo=1, negate=(False, True))
        return jnp.sum(pa ** 2) + 2.0 * jnp.sum(pb ** 2)

    def _loss_sep(a, b):
        pa = shard_map(
            make_latlon_2d_pad_body(mesh_2d, halo=1, negate=False),
            mesh=mesh_2d, in_specs=P("lat", "lon", None), out_specs=P("lat", "lon", None),
            check_vma=False,
        )(a)
        pb = shard_map(
            make_latlon_2d_pad_body(mesh_2d, halo=1, negate=True),
            mesh=mesh_2d, in_specs=P("lat", "lon", None), out_specs=P("lat", "lon", None),
            check_vma=False,
        )(b)
        return jnp.sum(pa ** 2) + 2.0 * jnp.sum(pb ** 2)

    g_pack = jax.grad(_loss_packed, argnums=(0, 1))(fs_2d, fv_2d)
    g_sep = jax.grad(_loss_sep, argnums=(0, 1))(fs_2d, fv_2d)
    for ga, gb in zip(g_pack, g_sep):
        np.testing.assert_allclose(np.asarray(ga), np.asarray(gb), rtol=1e-13, atol=1e-13)

    # Mixed dtype (fp32 + fp64) and mixed halo width (1, 2) on 2-D mesh
    f_f32_2d = jax.device_put(f_scalar.astype(jnp.float32), sh3_2d)
    mixed_2d = exchange_lat_halos_packed(
        (f_f32_2d, fv_2d), mesh_2d, halo=(1, 2), negate=(False, True),
    )
    assert mixed_2d[0].dtype == jnp.float32
    assert mixed_2d[1].dtype == jnp.float64
    assert mixed_2d[0].shape == (8 + 2 * 2, 12 + 2 * 2, 3)
    assert mixed_2d[1].shape == (8 + 2 * 4, 12 + 2 * 4, 3)

    # Validation guards
    with pytest.raises(ValueError, match="must match"):
        exchange_lat_halos_packed((fs_1d, fv_1d), mesh_1d, halo=(1,))
    bad_mesh = Mesh(np.array(devices[:2]), ("data",))
    with pytest.raises(ValueError, match="mesh axes"):
        exchange_lat_halos_packed((fs_1d,), bad_mesh)
