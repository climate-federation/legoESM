"""Mask-aware Fourier polar filter for the lat-lon C-grid ocean
(``config.use_polar_filter``).

A global lat-lon ocean has converging meridians (dx = R*dlon*cos(lat) -> 0 at the
poles), so explicit advection/metric terms violate CFL poleward and the cold-start
blows up regardless of integrator.  ``LatLonCGridOceanModel._apply_polar_filter``
truncates the zonal Fourier modes above the per-latitude CFL cap poleward of the
cutoff, reusing the shared ``grids.polar_filter`` (already used by the atmosphere
C-grid).  It filters the currents and leaves temperature, salinity and sea level alone.

Tests (direct on the leaf ``_apply_polar_filter`` + the ``step`` gate):
  * T, S and sea level come back bit for bit;
  * the zonal mean of u over the wet faces of a row is kept, land is unchanged;
  * a high zonal-wavenumber mode poleward of the cutoff is damped, a low one kept;
  * a latitude equatorward of the cutoff is left ~unchanged (full passband);
  * the periodic u-face wrap column is preserved (u[:, n_lon] == u[:, 0]);
  * gating: off by default; a poleward high-k mode of u survives a step with the
    filter off and is damped with it on.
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


def _with(state, name, arr):
    return state._replace(**{name: getattr(state, name).replace(data=jnp.asarray(arr))})


def _wave(state, name, j, k_hi, k_lo=3):
    x = np.array(getattr(state, name).data)
    n = state.T.data.shape[1]
    lon = np.arange(x.shape[1])
    x[j, :, 0] = 0.3 + 0.1 * np.cos(2 * np.pi * k_hi * lon / n) + 0.1 * np.cos(2 * np.pi * k_lo * lon / n)
    return _with(state, name, x)


def _row(grid, lat):
    return int(np.argmin(np.abs(np.rad2deg(np.asarray(grid.lat)) - lat)))


def test_heat_salt_and_sea_level_are_left_alone():
    """Budget: the filter moves no heat, salt or water, through land, sills or at all."""
    _, state, model = _model()
    rng = np.random.default_rng(0)
    for name in ("T", "S", "eta", "u", "v"):
        x = np.array(getattr(state, name).data)
        state = _with(state, name, x + 0.1 * rng.standard_normal(x.shape))
    out = model._apply_polar_filter(state, 900.0)
    for name in ("T", "S", "eta"):
        np.testing.assert_array_equal(getattr(out, name).data, getattr(state, name).data)
    for name in ("u", "v"):
        assert np.abs(np.asarray(getattr(out, name).data - getattr(state, name).data)).max() > 0.01


def test_row_mean_of_u_is_kept_and_land_is_unchanged():
    _, state, model = _model()
    wet = np.asarray(state.u_mask.data)[:, :-1] > 0.5
    assert not wet.all()
    u = np.random.default_rng(0).standard_normal(state.u.data.shape)
    u[:, -1] = u[:, 0]
    out = np.asarray(model._apply_polar_filter(_with(state, "u", u), 900.0).u.data)[:, :-1]
    u = u[:, :-1]
    np.testing.assert_array_equal(out[~wet], u[~wet])
    n = np.maximum(wet.sum(1), 1)[:, None]
    np.testing.assert_allclose((out * wet[..., None]).sum(1) / n, (u * wet[..., None]).sum(1) / n, atol=1e-6)


def test_highk_poleward_damped():
    grid, state, model = _model(land_lat_threshold=89.0)  # full-ocean band at 71
    j, k_hi, k_lo = _row(grid, 71.0), 20, 3  # k_max(71 deg, dt=900) ~ 12
    state = _wave(state, "u", j, k_hi, k_lo)
    out = model._apply_polar_filter(state, 900.0)
    a, b = (np.abs(np.fft.rfft(np.asarray(s.u.data)[j, :-1, 0])) for s in (state, out))
    assert b[k_hi] < 0.1 * a[k_hi] and b[k_lo] > 0.9 * a[k_lo]
    assert b[0] == pytest.approx(a[0], rel=1e-4)


def test_equatorward_unchanged():
    grid, state, model = _model(land_lat_threshold=89.0)
    j = _row(grid, 0.0)
    state = _wave(state, "u", j, 18)
    out = np.asarray(model._apply_polar_filter(state, 900.0).u.data)
    np.testing.assert_allclose(out[j], np.asarray(state.u.data)[j], atol=1e-6)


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
    """A poleward high-k mode of u survives a step with the filter OFF and is damped with it ON."""
    amp = []
    for on in (False, True):
        grid, state, model = _model(use_polar_filter=on, land_lat_threshold=89.0)
        j = _row(grid, 71.0)
        out = np.asarray(model.step(_wave(state, "u", j, 20), 900.0).u.data)
        amp.append(np.abs(np.fft.rfft(out[j, :-1, 0]))[20])
    assert amp[1] < 0.2 * amp[0]
