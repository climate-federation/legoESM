"""Mask-aware Fourier polar filter for the lat-lon C-grid ocean
(``config.use_polar_filter``).

A global lat-lon ocean has converging meridians (dx = R*dlon*cos(lat) -> 0 at the
poles), so explicit advection/metric terms violate CFL poleward and the cold-start
blows up regardless of integrator.  ``LatLonCGridOceanModel._apply_polar_filter``
truncates the zonal Fourier modes above the per-latitude CFL cap poleward of the
cutoff, reusing the shared ``grids.polar_filter`` (already used by the atmosphere
C-grid).  It filters the currents, leaves the sea level alone, and mixes temperature and
salinity along the row, implicitly and in flux form, only where the row is too narrow for
the explicit lateral mixing.

Tests (direct on the leaf ``_apply_polar_filter`` + the ``step`` gate):
  * T, S and sea level come back bit for bit without lateral mixing;
  * the implicit mixing keeps the heat and salt of each row and level, makes no new
    extremes, passes no land and no sill, and leaves the wide rows bit for bit;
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

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics.latlon_cgrid_operators import implicit_zonal_mixing
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
    LatLonCGridOceanModel, zonal_tracer_mixing_bound)
from legoesm.ocean.init_latlon_cgrid import replace_land_mask, rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig, VisbeckConfig
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate)

jax.config.update("jax_enable_x64", True)


def _model(use_polar_filter=True, n_lat=24, n_lon=48, cutoff=60.0,
           land_lat_threshold=85.0, dt_for_mask=900.0, **cfg_kw):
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


def _stepped(**cfg):
    """Random tracers over a stepped floor; islands and a sill cut the polar rows."""
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        grid = create_latlon_grid(48, 96)
        z = create_ocean_z_star(n_levels=6, H_max=4000.0)
        state = rest_state_latlon_cgrid_ocean(grid, z, H_max=4000.0, land_lat_threshold=90.0)
        rng = np.random.default_rng(0)
        land = np.ones((48, 96))
        land[-3:, [10, 40, 41]] = 0.0
        state = replace_land_mask(state, jnp.asarray(land))
        H = rng.uniform(1500.0, 4000.0, land.shape)
        H[-3:, 70:73] = 300.0                                  # a sill
        H = jnp.asarray(H * land)
        zc = create_partial_cell_coordinate(z, H)
        active = np.asarray(zc.is_active) & (land[..., None] > 0)
        state = _with(_with(state, "H_bathy", H), "eta", rng.uniform(-0.5, 0.5, land.shape) * land)
        state = _with(state, "T", np.where(active, rng.uniform(-1.0, 9.0, active.shape), -999.0))
        state = _with(state, "S", np.where(active, rng.uniform(33.0, 36.0, active.shape), 0.0))
        cfg = LatLonCGridOceanConfig.from_flat(**{**dict(use_polar_filter=True, K_h=2.0e5), **cfg})
        model = LatLonCGridOceanModel(grid, zc, cfg)
        h = np.asarray(compute_layer_thickness(
            state.eta.data, H, zc, min_water_column_m=cfg.min_water_column_m)) * active
    finally:
        set_policy(old)
    return model, state, active, h


# K_h dt/dx^2 at 2e5 m2/s and 3600 s: 3.9 in the last of 48 rows, 0.43 and 0.16 before it
_DT = 3600.0


def test_implicit_mixing_keeps_heat_and_salt_of_each_row_and_level():
    """Budget: sum(h q) of a row and level stays; no value outside the row's range; rock is
    neither read nor written; rows wide enough for the explicit mixing are untouched."""
    model, state, active, h = _stepped()
    out = model._apply_polar_filter(state, _DT)
    for name in ("T", "S"):
        a, b = (np.asarray(getattr(s, name).data) for s in (state, out))
        changed = np.any(a != b, axis=(1, 2))
        assert changed[-3:].all() and changed[:3].all() and not changed[3:-3].any()
        np.testing.assert_allclose((h * b).sum(1), (h * a).sum(1), rtol=0,
                                   atol=1e-13 * np.abs(h * a).sum(1).max())
        np.testing.assert_array_equal(a[~active], b[~active])
        lo, hi = (f(np.where(active, a, x), axis=1) for f, x in ((np.min, 1e9), (np.max, -1e9)))
        assert (np.where(active, b, 0.0) <= np.maximum(hi, 0.0)[:, None] + 1e-12).all()
        assert (np.where(active, b, 0.0) >= np.minimum(lo, 0.0)[:, None] - 1e-12).all()
        spread = [np.where(active, x, np.nan)[-1] for x in (a, b)]
        assert np.nanstd(spread[1], 0)[0] < 0.7 * np.nanstd(spread[0], 0)[0]
    np.testing.assert_array_equal(out.eta.data, state.eta.data)


def test_implicit_mixing_keeps_a_constant_and_passes_no_land_and_no_sill():
    model, state, active, h = _stepped()
    state = _with(state, "S", np.where(active, 35.0, -1.0))
    T = np.where(active, 0.0, 50.0)
    T[-1, 50] = np.where(active[-1, 50], 8.0, 50.0)            # between island 41 and sill 70
    out = model._apply_polar_filter(_with(state, "T", T), _DT)
    np.testing.assert_allclose(np.asarray(out.S.data)[active], 35.0, rtol=0, atol=1e-12)
    T1 = np.where(active, np.asarray(out.T.data), 0.0)[-1]
    k = 3                                                       # below the sill
    assert not active[-1, 70:73, k].any() and T1[51, k] > 0.1
    beyond = np.r_[73:96, 0:40]
    assert np.abs(T1[beyond, k]).max() == 0.0                   # sill and islands
    assert np.abs(T1[beyond, 0]).max() > 0.0                    # over the sill it passes
    assert np.abs(T1[11:40, 0]).max() == 0.0                    # between the two islands


def test_implicit_mixing_steadies_an_explicit_step_that_grows():
    """At ``a = 0.6`` the explicit row amplifies the shortest wave by 1.4 a step."""
    model, state, active, h = _stepped()
    n, a = 96, 0.6
    one = jnp.ones((1, n, 1))
    q0 = jnp.asarray((-1.0) ** np.arange(n))[None, :, None]
    amp = []
    for r in (0.0, 2 * a):
        q = q0
        for _ in range(20):
            q = q + a * (jnp.roll(q, 1, 1) - 2 * q + jnp.roll(q, -1, 1))
            q = implicit_zonal_mixing(q, one, jnp.ones((1, n + 1, 1)), jnp.asarray([r]))
        amp.append(float(jnp.abs(q).max()))
    assert amp[0] > 100.0 and amp[1] < 1e-6


def test_gradient_through_the_implicit_mixing():
    from jax.test_util import check_grads
    model, state, active, h = _stepped()

    def loss(T, eta):
        out = model._mix_tracers_in_narrow_rows(_with(_with(state, "T", T), "eta", eta), _DT)
        return jnp.sum(jnp.where(jnp.asarray(active[-2:]), out.T.data[-2:], 0.0) ** 2)

    T = jnp.where(jnp.asarray(active), state.T.data, 0.0)
    check_grads(loss, (T, state.eta.data), order=1, modes=("rev",), rtol=1e-5)


def test_rows_are_chosen_from_grid_step_and_configuration():
    """GM/Redi counts with its cap; no row at a short step; a trained value uses its range."""
    model, state, _, _ = _stepped()
    grid, base = model.grid, model.config
    gm = GMRediConfig(kappa_GM=800.0, kappa_Redi=700.0,
                      visbeck=VisbeckConfig(enabled=True, kappa_max=2000.0))
    both = base.replace_flat(K_h=1.0e3, gm_redi=gm)
    assert zonal_tracer_mixing_bound(both, grid) == (3000.0, 0.0)
    np.testing.assert_array_equal(np.flatnonzero(model.implicit_tracer_rows(_DT)),
                                  [0, 1, 2, 45, 46, 47])
    assert not model.implicit_tracer_rows(1.0).any()
    out = model._mix_tracers_in_narrow_rows(state, 1.0)
    np.testing.assert_array_equal(out.T.data, state.T.data)
    seen = []
    jax.grad(lambda k: (seen.append(zonal_tracer_mixing_bound(
        base.replace_flat(K_h=0.0, gm_redi=gm._replace(kappa_Redi=k)), grid)), k)[1])(700.0)
    assert seen == [(3000.0, 0.0)]                              # upper end of the range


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


def test_latitude_bands_give_the_rows_of_one_device():
    from legoesm.ocean.dynamics.sharded_ocean_step import build_band_grids
    model, state, _, _ = _stepped()
    one = model._mix_tracers_in_narrow_rows(state, _DT)
    parts = []
    for b, band in enumerate(build_band_grids(model.grid, 4)):
        cut = slice(12 * b, 12 * (b + 1))
        zc = model.z_coord._replace(
            **{n: getattr(model.z_coord, n)[cut] for n in ("is_active", "h_partial", "bottom_level")})
        s = state._replace(**{n: getattr(state, n).replace(data=getattr(state, n).data[cut])
                              for n in ("T", "S", "eta", "H_bathy", "land_mask", "u_mask")})
        parts.append(np.asarray(model._mix_tracers_in_narrow_rows(
            s, _DT, grid=band, z_coord=zc).T.data))
    np.testing.assert_allclose(np.concatenate(parts), one.T.data, rtol=0, atol=1e-12)


def test_step_gating_off_vs_on():
    """A poleward high-k mode of u survives a step with the filter OFF and is damped with it ON."""
    amp = []
    for on in (False, True):
        grid, state, model = _model(use_polar_filter=on, land_lat_threshold=89.0)
        j = _row(grid, 71.0)
        out = np.asarray(model.step(_wave(state, "u", j, 20), 900.0).u.data)
        amp.append(np.abs(np.fft.rfft(out[j, :-1, 0]))[20])
    assert amp[1] < 0.2 * amp[0]
