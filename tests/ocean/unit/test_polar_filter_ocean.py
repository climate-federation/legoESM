"""Mask-aware Fourier polar filter for the lat-lon C-grid ocean
(``config.use_polar_filter``).

A global lat-lon ocean has converging meridians (dx = R*dlon*cos(lat) -> 0 at the
poles), so explicit advection/metric terms violate CFL poleward and the cold-start
blows up regardless of integrator.  ``LatLonCGridOceanModel._apply_polar_filter``
truncates the zonal Fourier modes above the per-latitude CFL cap poleward of the
cutoff, reusing the shared ``grids.polar_filter`` (already used by the atmosphere
C-grid).  It is mask-aware (land filled with the ocean zonal mean before the FFT,
restored after) and exactly conserves the per-latitude ocean zonal mean.

Tests (direct on the leaf ``_apply_polar_filter`` + the ``step`` gate):
  * tracer (T,S) per-latitude ocean zonal mean is conserved to round-off;
  * land cells are bit-unchanged;
  * a high zonal-wavenumber mode poleward of the cutoff is damped;
  * a sub-cutoff (equatorward) latitude is left ~unchanged (full passband);
  * the periodic u-face wrap column is preserved (u[:, n_lon] == u[:, 0]);
  * all prognostic field shapes are preserved;
  * gating: default config has the filter OFF (bit-exact legacy); a poleward
    high-k mode survives a step with the filter off and is damped with it on.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


def _model(use_polar_filter=True, n_lat=24, n_lon=48, cutoff=60.0,
           land_lat_threshold=85.0, dt_for_mask=900.0, **cfg_kw):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.vertical import create_ocean_z_star
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    grid = create_latlon_grid(n_lat, n_lon)
    z_coord = create_ocean_z_star(n_levels=4, H_max=4000.0)
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord, H_max=4000.0, land_lat_threshold=land_lat_threshold)
    cfg = LatLonCGridOceanConfig.from_flat(
        A_h=2.0e4, bottom_drag_r=1.0e-3, n_barotropic_substeps=8,
        enable_runtime_checks=False, use_polar_filter=use_polar_filter,
        polar_filter_cutoff_lat_deg=cutoff, **cfg_kw)
    return grid, state, LatLonCGridOceanModel(grid, z_coord, cfg)


def test_default_filter_off():
    """Off by default -> bit-exact for legacy/tripole configs."""
    from legoesm.ocean.state import LatLonCGridOceanConfig
    cfg = LatLonCGridOceanConfig.from_flat()
    assert cfg.polar_filter.use_polar_filter is False
    assert cfg.polar_filter.polar_filter_cutoff_lat_deg == pytest.approx(60.0)


def _set_T(state, arr):
    return state._replace(T=state.T.replace(data=jnp.asarray(arr)))


def test_tracer_zonal_mean_conserved():
    """Per-latitude, per-level OCEAN zonal mean of T,S preserved to round-off."""
    grid, state, model = _model(polar_filter_tracers=True)
    land = np.asarray(state.land_mask.data)  # (n_lat, n_lon)
    rng = np.random.default_rng(0)
    T = np.array(state.T.data)
    T = T + rng.standard_normal(T.shape) * 2.0  # rich zonal structure
    state = _set_T(state, T)

    out = model._apply_polar_filter(state, 900.0)
    To = np.asarray(out.T.data)

    w = land[:, :, None]
    cnt = np.maximum(w.sum(axis=1, keepdims=True), 1.0)
    mean_in = (T * w).sum(axis=1, keepdims=True) / cnt
    mean_out = (To * w).sum(axis=1, keepdims=True) / cnt
    assert np.allclose(mean_in, mean_out, atol=1e-9, rtol=0), \
        np.abs(mean_in - mean_out).max()


def test_land_cells_unchanged():
    """Land cells are restored bit-exactly to their input value."""
    grid, state, model = _model(polar_filter_tracers=True)
    land = np.asarray(state.land_mask.data)
    assert land.min() < 0.5, "test needs some land cells (raise land threshold?)"
    T = np.array(state.T.data)
    T[land < 0.5, :] = -999.0  # sentinel on land
    state = _set_T(state, T)
    out = np.asarray(model._apply_polar_filter(state, 900.0).T.data)
    assert np.all(out[land < 0.5, :] == -999.0)


def test_highk_poleward_damped():
    """A high zonal-wavenumber mode poleward of the cutoff is damped; a low-k
    mode at the same latitude is kept."""
    grid, state, model = _model(land_lat_threshold=89.0, polar_filter_tracers=True)  # full-ocean band at 71
    lat_deg = np.rad2deg(np.asarray(grid.lat))
    j = int(np.argmin(np.abs(lat_deg - 71.0)))  # poleward of 60 cutoff
    assert abs(lat_deg[j]) > 60.0
    n_lon = grid.n_lon
    lon = np.arange(n_lon)
    k_hi, k_lo = 20, 3  # k_max(71 deg, dt=900) ~ 12 -> hi cut, lo kept
    T = np.array(state.T.data)
    T[j, :, 0] = 10.0 + np.cos(2 * np.pi * k_hi * lon / n_lon) \
        + np.cos(2 * np.pi * k_lo * lon / n_lon)
    state = _set_T(state, T)
    out = np.asarray(model._apply_polar_filter(state, 900.0).T.data)

    amp_in = np.abs(np.fft.rfft(T[j, :, 0]))
    amp_out = np.abs(np.fft.rfft(out[j, :, 0]))
    assert amp_out[k_hi] < 0.1 * amp_in[k_hi]          # high-k strongly damped
    assert amp_out[k_lo] > 0.9 * amp_in[k_lo]          # low-k preserved
    # zonal mean (k=0) kept; tol is float32 (model compute precision) FFT round-trip
    assert amp_out[0] == pytest.approx(amp_in[0], rel=1e-4)


def test_equatorward_unchanged():
    """A latitude equatorward of the cutoff is left ~unchanged (full passband)."""
    grid, state, model = _model(land_lat_threshold=89.0, polar_filter_tracers=True)
    lat_deg = np.rad2deg(np.asarray(grid.lat))
    j = int(np.argmin(np.abs(lat_deg - 0.0)))  # equator, well within cutoff
    assert abs(lat_deg[j]) < 60.0
    n_lon = grid.n_lon
    lon = np.arange(n_lon)
    T = np.array(state.T.data)
    T[j, :, 0] = 20.0 + np.cos(2 * np.pi * 18 * lon / n_lon)  # high-k at equator
    state = _set_T(state, T)
    out = np.asarray(model._apply_polar_filter(state, 900.0).T.data)
    # full passband equatorward -> identity up to float32 FFT round-trip
    assert np.allclose(out[j, :, 0], T[j, :, 0], atol=1e-3)


def test_u_wrap_and_shapes_preserved():
    """u-face periodic wrap column preserved; all field shapes unchanged."""
    grid, state, model = _model()
    rng = np.random.default_rng(1)
    u = np.array(state.u.data) + rng.standard_normal(state.u.data.shape) * 0.1
    state = state._replace(u=state.u.replace(data=jnp.asarray(u)))
    out = model._apply_polar_filter(state, 900.0)
    uo = np.asarray(out.u.data)
    n_lon = grid.n_lon
    assert uo.shape == u.shape
    assert np.allclose(uo[:, n_lon], uo[:, 0], atol=1e-12)  # wrap preserved
    for f_in, f_out in ((state.T, out.T), (state.S, out.S),
                        (state.v, out.v), (state.eta, out.eta)):
        assert f_out.data.shape == f_in.data.shape


def test_step_gating_off_vs_on():
    """A poleward high-k surface mode survives a step with the filter OFF and is
    damped with it ON."""
    n_lon = 48
    lon = np.arange(n_lon)
    k_hi = 20

    def _seed(grid, state):
        lat_deg = np.rad2deg(np.asarray(grid.lat))
        j = int(np.argmin(np.abs(lat_deg - 71.0)))
        T = np.array(state.T.data)
        T[j, :, 0] += np.cos(2 * np.pi * k_hi * lon / n_lon)
        return _set_T(state, T), j

    g0, s0, m0 = _model(use_polar_filter=False, land_lat_threshold=89.0, polar_filter_tracers=True,
                        n_lon=n_lon)
    s0, j = _seed(g0, s0)
    out0 = np.asarray(m0.step(s0, 900.0).T.data)
    amp_off = np.abs(np.fft.rfft(out0[j, :, 0]))[k_hi]

    g1, s1, m1 = _model(use_polar_filter=True, land_lat_threshold=89.0, polar_filter_tracers=True,
                        n_lon=n_lon)
    s1, j = _seed(g1, s1)
    out1 = np.asarray(m1.step(s1, 900.0).T.data)
    amp_on = np.abs(np.fft.rfft(out1[j, :, 0]))[k_hi]

    assert amp_on < 0.2 * amp_off  # filter ON strongly damps the poleward high-k


def test_tracers_filtered_by_default_and_switch_turns_it_off():
    """Default: T/S are filtered; polar_filter_tracers=False passes T/S through
    bit-unchanged while u is still filtered."""
    from legoesm.ocean.state import LatLonCGridOceanConfig
    assert LatLonCGridOceanConfig.from_flat().polar_filter.polar_filter_tracers is True
    rng = np.random.default_rng(3)
    outs = {}
    for tracers in (False, True):
        grid, state, model = _model(land_lat_threshold=89.0,
                                    polar_filter_tracers=tracers)
        T = np.array(state.T.data) + rng.standard_normal(state.T.data.shape)
        S = np.array(state.S.data) + 0.1 * rng.standard_normal(state.S.data.shape)
        u = np.array(state.u.data) + 0.1 * rng.standard_normal(state.u.data.shape)
        u[:, -1] = u[:, 0]
        state = state._replace(T=state.T.replace(data=jnp.asarray(T)),
                               S=state.S.replace(data=jnp.asarray(S)),
                               u=state.u.replace(data=jnp.asarray(u)))
        out = model._apply_polar_filter(state, 900.0)
        outs[tracers] = (T, S, u, np.asarray(out.T.data), np.asarray(out.S.data),
                         np.asarray(out.u.data))
    T0, S0, u0, To, So, uo = outs[False]
    assert np.array_equal(To, T0) and np.array_equal(So, S0)
    assert not np.array_equal(uo, u0)
    T1, S1, _, To1, So1, _ = outs[True]
    assert not np.array_equal(To1, T1) and not np.array_equal(So1, S1)


def test_old_saved_config_replays_tracer_filtering():
    """A config saved before polar_filter_tracers existed replays with T/S
    filtering on (the default); a new one round-trips its own value."""
    from legoesm.ocean.config import ocean_config_from_dict, ocean_config_to_dict
    from legoesm.ocean.state import LatLonCGridOceanConfig
    new = LatLonCGridOceanConfig.from_flat(use_polar_filter=True,
                                           polar_filter_tracers=False)
    d = ocean_config_to_dict(new)
    assert ocean_config_from_dict(d).polar_filter.polar_filter_tracers is False
    d["polar_filter"].pop("polar_filter_tracers")
    assert ocean_config_from_dict(d).polar_filter.polar_filter_tracers is True
    flat = {k: v for k, v in d.items() if k != "polar_filter"}
    flat.update({k: v for k, v in d["polar_filter"].items() if k != "__type__"})
    assert ocean_config_from_dict(flat).polar_filter.polar_filter_tracers is True


def test_eta_filtered_by_default_and_switch_turns_it_off():
    """Default: sea level is filtered, keeping each row's ocean volume
    sum(area*eta); polar_filter_eta=False passes eta through bit-unchanged."""
    from legoesm.grids.latlon import ensure_geometry
    from legoesm.ocean.state import LatLonCGridOceanConfig
    assert LatLonCGridOceanConfig.from_flat().polar_filter.polar_filter_eta is True
    rng = np.random.default_rng(5)
    outs = {}
    for flag in (False, True):
        grid, state, model = _model(land_lat_threshold=89.0, polar_filter_eta=flag)
        land = np.asarray(state.land_mask.data)
        eta = 0.5 * rng.standard_normal(state.eta.data.shape) * land
        state = state._replace(eta=state.eta.replace(data=jnp.asarray(eta)))
        outs[flag] = (eta, np.asarray(model._apply_polar_filter(state, 900.0).eta.data),
                      np.asarray(ensure_geometry(grid).area_T) * land)
    eta0, out0, _ = outs[False]
    assert np.array_equal(out0, eta0)
    eta1, out1, area = outs[True]
    hi = slice(eta1.shape[1] // 4, None)           # upper half of the rfft spectrum
    for j in (0, -1):                                # the two most poleward rows
        assert (np.abs(np.fft.rfft(out1[j]))[hi].sum()
                < 0.5 * np.abs(np.fft.rfft(eta1[j]))[hi].sum())
    row0, row1 = (eta1 * area).sum(axis=1), (out1 * area).sum(axis=1)
    assert np.allclose(row1, row0, rtol=0.0, atol=1e-12 * np.abs(eta1 * area).sum())
    # Same numbers as main's 2-D eta filter (fill land with the wet row mean,
    # 2-D Fourier filter, restore the wet row mean, write wet cells only).
    from legoesm.grids.polar_filter import compute_polar_filter_mask, fourier_filter
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import compute_v_face_coords
    from types import SimpleNamespace
    g = ensure_geometry(grid)
    lat_v, cos_lat_v = compute_v_face_coords(g.lat, float(g.dlat))
    mask = compute_polar_filter_mask(
        SimpleNamespace(radius=g.radius, n_lon=g.n_lon, lat=g.lat, cos_lat=g.cos_lat,
                        lat_v=lat_v, cos_lat_v=cos_lat_v), is_v_face=False, dt=900.0,
        max_wave_speed=300.0, cutoff_lat_deg=60.0, safety_factor=0.85)
    wet = (area > 0).astype(float)
    cnt = np.maximum(wet.sum(axis=1, keepdims=True), 1.0)
    zm = (eta1 * wet).sum(axis=1, keepdims=True) / cnt
    f = np.asarray(fourier_filter(jnp.asarray(np.where(wet > 0, eta1, zm)), g, mask))
    f = f + (zm - (f * wet).sum(axis=1, keepdims=True) / cnt)
    np.testing.assert_allclose(out1, np.where(wet > 0, f, eta1), rtol=0, atol=1e-13)


@pytest.mark.parametrize("eta_on", [False, True])
@pytest.mark.parametrize("tracers", [False, True])
def test_filter_conserves_volume_heat_and_salt(tracers, eta_on):
    """Budget: one filter application leaves sum(area*eta), sum(area*h*T) and
    sum(area*h*S) unchanged (in - out - d(storage) = 0, nothing in or out), on a
    grid with land, unequal partial bottom cells, non-uniform T/S and a rough sea
    surface at filtered latitudes.  Bound 1e-12 relative."""
    from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import (
        replace_land_mask, rest_state_latlon_cgrid_ocean,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import (
        compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate,
    )
    from legoesm.runtime.precision import apply_precision
    apply_precision("fp64")
    n_lat, n_lon, nlev = 24, 48, 6
    rng = np.random.default_rng(7)
    grid = ensure_geometry(create_latlon_grid(n_lat, n_lon))
    H = jnp.asarray(rng.uniform(900.0, 4000.0, (n_lat, n_lon)))
    z = create_partial_cell_coordinate(create_ocean_z_star(n_levels=nlev, H_max=4000.0), H)
    s = rest_state_latlon_cgrid_ocean(grid, z, H_max=4000.0, land_lat_threshold=89.0,
                                      H_bathy_override=H)
    land = np.array(s.land_mask.data)
    land[20:23, 5:11] = 0.0                              # a continent inside the filtered rows
    land[2, 30:33] = 0.0
    s = replace_land_mask(s, jnp.asarray(land))
    wet = land[..., None] > 0
    T = np.where(wet, 5.0 + 3.0 * rng.standard_normal((n_lat, n_lon, nlev)), 0.0)
    S = np.where(wet, 35.0 + 0.5 * rng.standard_normal((n_lat, n_lon, nlev)), 0.0)
    eta = 0.5 * rng.standard_normal((n_lat, n_lon)) * land
    u = 0.1 * rng.standard_normal(s.u.data.shape); u[:, -1] = u[:, 0]
    s = s._replace(T=s.T.replace(data=jnp.asarray(T)), S=s.S.replace(data=jnp.asarray(S)),
                   eta=s.eta.replace(data=jnp.asarray(eta)),
                   u=s.u.replace(data=jnp.asarray(u) * s.u_mask.data[..., None]))
    model = LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat(
        barotropic_solver="implicit_cn", implicit_vertical_mixing=True,
        enable_runtime_checks=False, use_polar_filter=True,
        polar_filter_cutoff_lat_deg=60.0, polar_filter_tracers=tracers,
        polar_filter_eta=eta_on))
    area = np.asarray(grid.area_T) * land

    def totals(st):
        h = np.asarray(compute_layer_thickness(st.eta.data, st.H_bathy.data, z))
        return np.array([(np.asarray(st.eta.data) * area).sum(),
                         (np.asarray(st.T.data) * h * area[..., None]).sum(),
                         (np.asarray(st.S.data) * h * area[..., None]).sum()])

    out = model._apply_polar_filter(s, 1800.0)
    assert not np.array_equal(np.asarray(out.u.data), np.asarray(s.u.data))   # it filtered
    wet3 = np.broadcast_to(wet, s.T.data.shape)          # ocean cells only: polarity check
    assert np.array_equal(np.asarray(out.T.data)[wet3], np.asarray(s.T.data)[wet3]) != (
        tracers or eta_on)
    assert np.array_equal(np.asarray(out.eta.data), np.asarray(s.eta.data)) != eta_on
    t0, t1 = totals(s), totals(out)
    scale = np.array([np.abs(np.asarray(s.eta.data) * area).sum(), abs(t0[1]), abs(t0[2])])
    assert np.all(np.abs(t1 - t0) <= 1e-12 * scale), (t1 - t0) / scale
