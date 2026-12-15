"""Tests for compiled multi-step sharded ocean segment (``make_sharded_ocean_segment``).

Verifies:
1. ``make_sharded_ocean_segment(om, mesh, n_steps=4)`` matches 4 sequential
   ``make_sharded_ocean_step`` calls to machine precision on 2 devices.
2. ``donate_state=True`` donates the input sharded state buffer in place
   (non-vacuous ``is_deleted()`` control vs ``donate_state=False``).
3. Non-vacuous blowup controls: ``NaN`` in ``T`` OR ``S`` causes ``all_finite``
   to return ``False``.
4. Mis-shaped forcing layout is rejected cleanly, ``mesh=None`` single-device
   fallback works, and ``store_mass_flux=True`` cold-start carry stabilizes
   before ``lax.scan``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.dynamics.sharded_ocean_step import (
    gather_state_latlon,
    make_sharded_ocean_segment,
    make_sharded_ocean_step,
    shard_state_latlon,
)
from legoesm.ocean.init_latlon_cgrid import (
    idealized_bathymetry_latlon_cgrid,
    rest_state_latlon_cgrid_ocean,
)
from legoesm.ocean.state import LatLonCGridOceanConfig, OceanSurfaceForcing
from legoesm.ocean.vertical import create_ocean_z_star


@pytest.fixture(autouse=True)
def _fp64_policy():
    prev_policy = get_policy()
    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev_policy)
        jax.config.update("jax_enable_x64", prev_x64)


def _make_ocean_setup(*, store_mass_flux: bool = False):
    grid = create_latlon_grid(n_lat=8, n_lon=16)
    z = create_ocean_z_star(n_levels=4, H_max=4000.0)
    H_bathy, land_mask = idealized_bathymetry_latlon_cgrid(
        grid, H_max=4000.0, land_lat_threshold=90.0,
    )
    ocfg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver="explicit_substep",
        n_barotropic_substeps=3,
        momentum_time_integrator="rk3",
        barotropic_slow_forcing_depth_evaluation="min_rule_live",
        pgf_scheme="smc03",
        implicit_vertical_mixing=True,
        A_h=1.0e4,
        store_mass_flux=store_mass_flux,
    )
    st0 = rest_state_latlon_cgrid_ocean(
        grid, z, T_water_init_C=18.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=land_mask, H_bathy_override=H_bathy,
    )
    lat2d = jnp.asarray(grid.grid_lat)
    lon2d = jnp.asarray(grid.grid_lon)
    dT = 1.5 * jnp.cos(lat2d)[..., None] * jnp.sin(lon2d)[..., None] * jnp.linspace(1.0, 0.2, 4)
    st0 = st0._replace(T=st0.T.replace(data=st0.T.data + dT))
    om = LatLonCGridOceanModel(grid, z, ocfg)
    om.prime_step_caches(st0)
    om._ensure_vertex_mask(st0)
    return om, st0


def test_sharded_ocean_segment_matches_per_step_donates_and_detects_nan():
    devs = jax.devices()
    if len(devs) < 2:
        pytest.skip("requires >= 2 JAX devices")
    mesh = Mesh(np.array(devs[:2]), ("lat",))
    om, st0 = _make_ocean_setup(store_mass_flux=True)

    step1 = make_sharded_ocean_step(om, mesh, donate_state=False)
    seg_keep = make_sharded_ocean_segment(om, mesh, n_steps=4, donate_state=False)
    seg_don = make_sharded_ocean_segment(om, mesh, n_steps=4, donate_state=True)

    s_ref = shard_state_latlon(st0, mesh)
    for i in range(4):
        s_ref = step1(s_ref, 150.0, t_seconds=float(i) * 150.0)

    s_keep_0 = shard_state_latlon(st0, mesh)
    s_keep_1, ok_keep = seg_keep(s_keep_0, 150.0, t_seconds=0.0)
    assert bool(ok_keep)
    assert not s_keep_0.T.data.is_deleted()

    s_don_0 = shard_state_latlon(st0, mesh)
    s_don_1, ok_don = seg_don(s_don_0, 150.0, t_seconds=0.0)
    assert bool(ok_don)
    assert s_don_0.T.data.is_deleted()

    g_ref = gather_state_latlon(s_ref, mesh)
    g_keep = gather_state_latlon(s_keep_1, mesh)
    g_don = gather_state_latlon(s_don_1, mesh)
    np.testing.assert_allclose(np.asarray(g_keep.T.data), np.asarray(g_ref.T.data), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(g_keep.eta.data), np.asarray(g_ref.eta.data), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(np.asarray(g_don.T.data), np.asarray(g_keep.T.data))

    # Non-vacuous NaN blowup controls (T and S)
    st_bad_T = st0._replace(T=st0.T.replace(data=st0.T.data.at[6, 3, 0].set(jnp.nan)))
    _, ok_bad_T = seg_keep(shard_state_latlon(st_bad_T, mesh), 150.0)
    assert not bool(ok_bad_T)

    st_bad_S = st0._replace(S=st0.S.replace(data=st0.S.data.at[2, 5, 0].set(jnp.nan)))
    _, ok_bad_S = seg_keep(shard_state_latlon(st_bad_S, mesh), 150.0)
    assert not bool(ok_bad_S)

    # Mis-shaped forcing rejected before sharding
    bad_sf = OceanSurfaceForcing(
        tau_x=jnp.zeros((2, 16)),
        tau_y=jnp.zeros((2, 16)),
        q_net=jnp.zeros((2, 16)),
        sw_down=jnp.zeros((2, 16)),
    )
    with pytest.raises(ValueError, match="leading dim"):
        seg_keep(shard_state_latlon(st0, mesh), 150.0, surface_forcing=bad_sf)

    # mesh=None single-device fallback
    seg_serial = make_sharded_ocean_segment(om, None, n_steps=2, donate_state=False)
    st_ser, ok_ser = seg_serial(st0, 150.0, t_seconds=0.0)
    assert bool(ok_ser)
    assert st_ser.T.data.shape == st0.T.data.shape


def _ab2_polar_model():
    # 48 longitudes at dt=900 s: the polar filter cuts zonal wavenumbers above
    # ~12 poleward of 60 deg, and the k=20 perturbation below sits in that band.
    grid = create_latlon_grid(n_lat=24, n_lon=48)
    z = create_ocean_z_star(n_levels=4, H_max=4000.0)
    H_bathy, land_mask = idealized_bathymetry_latlon_cgrid(
        grid, H_max=4000.0, land_lat_threshold=85.0,
    )
    ocfg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver="explicit_substep",
        n_barotropic_substeps=3,
        momentum_time_integrator="euler",
        pgf_scheme="smc03",
        implicit_vertical_mixing=True,
        A_h=1.0e4,
        outer_integrator="ab2",
        tracer_time_integrator="euler",
        use_polar_filter=True,
        polar_filter_cutoff_lat_deg=60.0,
    )
    st0 = rest_state_latlon_cgrid_ocean(
        grid, z, T_water_init_C=18.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=land_mask, H_bathy_override=H_bathy,
    )
    lat2d = jnp.asarray(grid.grid_lat)
    lon2d = jnp.asarray(grid.grid_lon)
    dT = (1.5 * jnp.cos(lat2d) * jnp.sin(lon2d) + 0.5 * jnp.sin(20.0 * lon2d))[..., None]
    st0 = st0._replace(T=st0.T.replace(data=st0.T.data + dT * jnp.linspace(1.0, 0.2, 4)))
    om = LatLonCGridOceanModel(grid, z, ocfg)
    om.prime_step_caches(st0)
    om._ensure_vertex_mask(st0)
    return om, st0


def test_serial_segment_runs_the_model_step_dispatch_and_post_steps():
    """mesh=None must step exactly like ``model.step`` (AB2 + polar filter),
    not the bare forward-Euler body."""
    om, st0 = _ab2_polar_model()
    s_ref = st0
    for i in range(3):
        s_ref = om.step(s_ref, 900.0, t_seconds=float(i) * 900.0)
    seg = make_sharded_ocean_segment(om, None, n_steps=3, donate_state=False)
    s_seg, ok = seg(st0, 900.0, t_seconds=0.0)
    assert bool(ok)
    for name in ("T", "S", "eta", "u", "v"):
        np.testing.assert_allclose(
            np.asarray(getattr(s_seg, name).data), np.asarray(getattr(s_ref, name).data),
            rtol=1e-12, atol=1e-12, err_msg=name,
        )


def test_segment_refuses_enabled_tides_without_a_clock():
    from legoesm.ocean.physics.tidal_forcing import TidalForcingConfig

    om, st0 = _make_ocean_setup()
    om.config = om.config._replace(tidal_forcing=TidalForcingConfig(enabled=True))
    seg = make_sharded_ocean_segment(om, None, n_steps=2)
    with pytest.raises(ValueError, match="t_seconds"):
        seg(st0, 150.0)
    devs = jax.devices()
    if len(devs) >= 2:
        mesh = Mesh(np.array(devs[:2]), ("lat",))
        seg_m = make_sharded_ocean_segment(om, mesh, n_steps=2)
        with pytest.raises(ValueError, match="t_seconds"):
            seg_m(shard_state_latlon(st0, mesh), 150.0)
