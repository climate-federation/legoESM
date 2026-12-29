"""Mask-aware Fourier polar filter for the lat-lon C-grid ocean
(``config.use_polar_filter``).

A global lat-lon ocean has converging meridians (dx = R*dlon*cos(lat) -> 0 at the
poles), so explicit advection/metric terms violate CFL poleward and the cold-start
blows up regardless of integrator.  ``LatLonCGridOceanModel._apply_polar_filter``
truncates the zonal Fourier modes above the per-latitude CFL cap poleward of the
cutoff, reusing the shared ``grids.polar_filter`` (already used by the atmosphere
C-grid).  It is mask-aware (land filled with the ocean zonal mean before the FFT,
restored after); each latitude row keeps its water, heat and salt, and the energy
the filter takes from the motion is heat of that row.

Tests (direct on the leaf ``_apply_polar_filter`` + the ``step`` gate):
  * water, heat and salt of each row are conserved, over an uneven floor;
  * uniform water stays uniform; the energy closes; gradients are finite;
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


def _uneven(dtype=jnp.float64, **cfg_kw):
    """Moving stratified ocean with waves the filter cuts, over an uneven floor,
    with land: layers of one row differ in thickness by up to a half."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.tracer_remainder import seeded
    from legoesm.ocean.vertical import create_ocean_z_star
    grid, z = create_latlon_grid(24, 48), create_ocean_z_star(n_levels=5, H_max=4000.0)
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    wet = np.where(np.abs(np.rad2deg(lat)) < 84.0, 1.0, 0.0)
    wet[:, 10:14] = 0.0
    floor = wet * (2500.0 + 1200.0 * np.sin(3 * lon) + 200.0 * np.cos(17 * lon))
    s = rest_state_latlon_cgrid_ocean(grid, z, land_mask_override=jnp.asarray(wet),
                                      H_bathy_override=jnp.asarray(floor))
    rng = np.random.default_rng(3)
    noise = lambda f, size: size * jnp.asarray(rng.standard_normal(f.data.shape))  # noqa: E731
    warm = jnp.linspace(18.0, 2.0, 5) * wet[..., None]
    s = s._replace(
        T=s.T.replace(data=warm + noise(s.T, 0.5) * wet[..., None]),
        S=s.S.replace(data=s.S.data + noise(s.S, 0.1) * wet[..., None]),
        eta=s.eta.replace(data=noise(s.eta, 0.3) * wet),
        u=s.u.replace(data=noise(s.u, 0.2) * s.u_mask.data[..., None]),
        v=s.v.replace(data=noise(s.v, 0.2) * s.v_mask.data[..., None]))
    s = s._replace(u=s.u.replace(data=s.u.data.at[:, -1].set(s.u.data[:, 0])))
    s = seeded(jax.tree.map(lambda x: x.astype(dtype) if x.dtype == jnp.float64 else x, s))
    model = LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat(
        use_polar_filter=True, enable_runtime_checks=False, **cfg_kw))
    return model, s, grid, z


def _row_contents(state, grid, z, c):
    """Per row: volume, heat (without the returned energy) and salt."""
    from legoesm.ocean.tracer_remainder import whole
    from legoesm.ocean.vertical import compute_layer_thickness
    s = whole(state)
    h = np.asarray(compute_layer_thickness(
        s.eta.data.astype(jnp.float64), s.H_bathy.data.astype(jnp.float64), z,
        min_water_column_m=c.min_water_column_m)) * np.asarray(s.land_mask.data)[..., None]
    return tuple(np.sum(h * np.asarray(q, np.float64), axis=(1, 2)) for q in (1.0 + 0 * h, s.T.data, s.S.data))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["fp64", "fp32"])
def test_each_row_keeps_its_water_heat_and_salt(dtype):
    """Layers of a row differ in thickness, so the plain mean of its cells says
    nothing about its heat: kept instead, it changed a row's heat by 6e-4 here."""
    model, s, grid, z = _uneven(dtype, frictional_heating=False)
    out = model._apply_polar_filter(s, 900.0)
    assert float(jnp.max(jnp.abs(out.T.data - s.T.data))) > 0.1, "nothing was filtered"
    tol = 1e-13 if dtype == jnp.float64 else 1e-7
    for name, a, b in zip(("water", "heat", "salt"), _row_contents(s, grid, z, model.config),
                          _row_contents(out, grid, z, model.config)):
        np.testing.assert_allclose(b, a, rtol=tol, err_msg=name)


def test_uniform_water_stays_uniform_under_a_filtered_surface():
    model, s, *_ = _uneven(frictional_heating=False)
    wet = s.land_mask.data[..., None]
    s = s._replace(T=s.T.replace(data=7.0 * wet + 0 * s.T.data), S=s.S.replace(data=35.0 * wet + 0 * s.S.data))
    out = model._apply_polar_filter(s, 900.0)
    assert float(jnp.max(jnp.abs(out.eta.data - s.eta.data))) > 0.1
    for a, b in ((out.T, s.T), (out.S, s.S)):
        np.testing.assert_allclose(np.asarray(a.data), np.asarray(b.data), rtol=1e-12)


def test_energy_the_filter_takes_is_heat_of_the_same_row():
    from legoesm import constants
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.eos import make_eos_fn
    model, s, grid, z = _uneven()
    c = model.config
    area, wet = np.asarray(grid.area)[:, 0], s.land_mask.data

    def mechanical(q):
        """Kinetic, surface and interior potential energy of each row [J]."""
        rows = [compute_boussinesq_total_energy(
            q._replace(land_mask=q.land_mask.replace(data=wet.at[:j].set(0).at[j + 1:].set(0))),
            z, grid_type="latlon", grid=grid, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=c.min_water_column_m,
            n_quad=3) for j in range(grid.n_lat)]
        return np.array([[e.KE, e.PE_surface, e.PE_interior] for e in rows])
    out = model._apply_polar_filter(s, 900.0)
    heat = [area * _row_contents(q, grid, z, c)[1] for q in (s, out)]
    gained = float(c.rho_0) * constants.c_sw * (heat[1] - heat[0])
    parts = mechanical(s) - mechanical(out)
    lost = parts.sum(1)
    moved = np.abs(parts).sum(1)          # the parts may cancel in a row
    assert np.sum(moved > 1e16) >= 4, "no energy moved"
    # measured 1.3e-3 in the worst row: the pressure of a layer is that of its middle
    np.testing.assert_array_less(np.abs(gained - lost), 2e-3 * moved + 1e-13 * np.max(
        float(c.rho_0) * constants.c_sw * np.abs(heat[0])))


def test_rows_the_filter_does_not_cut_keep_their_transport():
    """The v faces beside the first filtered row: their waves all stay, but the
    layers of the cells poleward of them change.  ``u`` and ``v`` of every row."""
    from legoesm.ocean.dynamics.latlon_cgrid_operators import min_cell_to_uface, min_cell_to_vface
    from legoesm.ocean.vertical import compute_layer_thickness
    model, s, grid, z = _uneven(frictional_heating=False)
    out = model._apply_polar_filter(s, 900.0)

    def transport(q):
        h = s.land_mask.data[..., None] * compute_layer_thickness(
            q.eta.data, q.H_bathy.data, z, min_water_column_m=model.config.min_water_column_m)
        hu = (min_cell_to_uface(h) * s.u_mask.data[..., None])[:, :-1]
        hv = min_cell_to_vface(h, model.grid) * s.v_mask.data[..., None]
        return [np.asarray(jnp.sum(a, axis=(1, 2))) for a in (hu * q.u.data[:, :-1], hv * q.v.data)]
    changed = np.asarray(jnp.any(out.v.data != s.v.data, axis=(1, 2)))
    assert changed.any() and not changed.all()
    for a, b in zip(transport(s), transport(out)):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["fp64", "fp32"])
def test_the_filter_pushes_no_column_below_the_depth_floor(dtype):
    """A shoal under the crest of a wave the filter cuts: at the row's mean sea
    level it would be dry land, and its layers would hold water nobody gave."""
    model, s, grid, z = _uneven(dtype, frictional_heating=False)
    j, floor = grid.n_lat - 2, model.config.min_water_column_m
    wet = np.asarray(s.land_mask.data)
    wave = np.where(np.arange(grid.n_lon) % 2 == 0, 1.5, -1.5)
    eta = np.zeros(wet.shape)
    eta[j] = (wave - 2.0) * wet[j]
    H = np.array(s.H_bathy.data)
    shoal = int(np.flatnonzero((wave > 0) & (wet[j] > 0))[3])
    H[j, shoal] = 0.5 + floor             # column of ``floor`` at the crest, -0.5 m
    s = s._replace(eta=s.eta.replace(data=jnp.asarray(eta, dtype)),
                   H_bathy=s.H_bathy.replace(data=jnp.asarray(H, dtype)))
    out = model._apply_polar_filter(s, 900.0)
    after, H = (np.asarray(q.data, np.float64) for q in (out.eta, out.H_bathy))
    assert np.ptp(np.delete(after[j], shoal)[np.delete(wet[j], shoal) > 0]) < 1.5, "not filtered"
    assert after[j, shoal] + H[j, shoal] >= floor * (1 - 1e-12)
    tol = 1e-13 if dtype == jnp.float64 else 1e-7
    np.testing.assert_allclose(after[j].sum(), eta[j].sum(), rtol=tol)
    for a, b in zip(_row_contents(s, grid, z, model.config), _row_contents(out, grid, z, model.config)):
        np.testing.assert_allclose(b, a, rtol=tol)


@pytest.mark.parametrize("floor,shallow", [(0.1, 1024.0), (1.0, 1 / 32 + 3 * 2.0 ** -26)])
def test_the_depth_floor_holds_once_the_sea_level_is_stored(floor, shallow):
    """0.1 m above a floor at 1024 m is no fp32 number: the nearest is 0.09998 m."""
    model, s, grid, _ = _uneven(jnp.float32, frictional_heating=False, min_water_column_m=floor)
    j, wet = grid.n_lat - 2, np.asarray(s.land_mask.data)
    wave = np.where(np.arange(grid.n_lon) % 2 == 0, 1.5, -1.5)
    shoal = int(np.flatnonzero((wave > 0) & (wet[j] > 0))[3])
    H = np.where(wet > 0, 3000.0, np.asarray(s.H_bathy.data))
    H[j, shoal] = shallow
    eta = np.zeros(wet.shape)
    eta[j] = (wave - 1.0 + floor - shallow) * wet[j]        # crest: 0.5 m above the floor
    s = s._replace(eta=s.eta.replace(data=jnp.asarray(eta, jnp.float32)),
                   H_bathy=s.H_bathy.replace(data=jnp.asarray(H, jnp.float32)))
    out = model._apply_polar_filter(s, 900.0)
    before, after = (np.asarray(q.eta.data, np.float64)[j] for q in (s, out))
    depth = after[shoal] + float(s.H_bathy.data[j, shoal])
    assert floor <= depth < 1.001 * floor, "the shoal is not on the floor"
    np.testing.assert_allclose(after.sum(), before.sum(), rtol=1e-7, atol=1e-5)


def test_gradients_through_the_filter():
    model, s, *_ = _uneven()

    def loss(a):
        x = s._replace(T=s.T.replace(data=s.T.data * a), eta=s.eta.replace(data=s.eta.data * a),
                       u=s.u.replace(data=s.u.data * a))
        o = model._apply_polar_filter(x, 900.0)
        return jnp.sum(o.T.data ** 2) + jnp.sum(o.u.data ** 2) + jnp.sum(o.eta.data ** 2)
    g = jax.grad(loss)(1.0)
    fd = (loss(1.0 + 1e-5) - loss(1.0 - 1e-5)) / 2e-5
    assert np.isfinite(g) and abs(g) > 1.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_land_cells_unchanged():
    """Land cells are restored bit-exactly to their input value."""
    grid, state, model = _model()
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
    grid, state, model = _model(land_lat_threshold=89.0)  # full-ocean band at 71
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
    grid, state, model = _model(land_lat_threshold=89.0)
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

    g0, s0, m0 = _model(use_polar_filter=False, land_lat_threshold=89.0,
                        n_lon=n_lon)
    s0, j = _seed(g0, s0)
    out0 = np.asarray(m0.step(s0, 900.0).T.data)
    amp_off = np.abs(np.fft.rfft(out0[j, :, 0]))[k_hi]

    g1, s1, m1 = _model(use_polar_filter=True, land_lat_threshold=89.0,
                        n_lon=n_lon)
    s1, j = _seed(g1, s1)
    out1 = np.asarray(m1.step(s1, 900.0).T.data)
    amp_on = np.abs(np.fft.rfft(out1[j, :, 0]))[k_hi]

    assert amp_on < 0.2 * amp_off  # filter ON strongly damps the poleward high-k
