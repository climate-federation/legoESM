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
  * the energy the filter and the implicit mixing take is heat of the same row or column
    (switched off in the tests above, which look at the tracers alone);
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
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.init_latlon_cgrid import replace_land_mask, rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.lateral_mixing.config import EKEConfig, GMRediConfig, VisbeckConfig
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
        polar_filter_cutoff_lat_deg=cutoff, **{"frictional_heating": False, **cfg_kw})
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


def _stepped(floor=True, **cfg):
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
        zc = create_partial_cell_coordinate(z, H) if floor else z
        active = np.broadcast_to(getattr(zc, "is_active", True), (48, 96, 6)) & (land[..., None] > 0)
        state = _with(_with(state, "H_bathy", H), "eta", rng.uniform(-0.5, 0.5, land.shape) * land)
        state = _with(state, "T", np.where(active, rng.uniform(-1.0, 9.0, active.shape), -999.0))
        state = _with(state, "S", np.where(active, rng.uniform(33.0, 36.0, active.shape), 0.0))
        cfg = LatLonCGridOceanConfig.from_flat(**{**dict(
            use_polar_filter=True, K_h=2.0e5, frictional_heating=False), **cfg})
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
    out = model._mix_tracers_in_narrow_rows(state, _DT)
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


@pytest.mark.parametrize("option", [dict(K_h=2.0e5), dict(K_h=0.0, K_bih=1.0e15)])
def test_the_shortest_wave_decays_as_the_configured_mixing_says(option):
    """Backward Euler of K_h k^2 or K_bih k^4 with the k^2 of the scheme, 4 / dx^2."""
    model, state, *_ = _stepped(floor=False, **option)
    flat = _with(_with(state, "eta", np.zeros((48, 96))), "H_bathy", np.full((48, 96), 4000.0))
    T = np.broadcast_to(5.0 + (-1.0) ** np.arange(96)[:, None], state.T.data.shape)
    out = np.asarray(model._mix_tracers_in_narrow_rows(_with(flat, "T", T), _DT).T.data)
    j = 2                                                              # narrow, no land
    k2 = 4.0 / float(model.grid.radius * model.grid.cos_lat[j] * model.grid.dlon) ** 2
    rate = option["K_h"] * k2 + option.get("K_bih", 0.0) * k2 ** 2
    np.testing.assert_allclose(out[j] - 5.0, (T[j] - 5.0) / (1.0 + rate * _DT), rtol=1e-10)


def test_implicit_mixing_keeps_a_constant_and_passes_no_land_and_no_sill():
    model, state, active, h = _stepped()
    state = _with(state, "S", np.where(active, 35.0, -1.0))
    T = np.where(active, 0.0, 50.0)
    T[-1, 50] = np.where(active[-1, 50], 8.0, 50.0)            # between island 41 and sill 70
    out = model._mix_tracers_in_narrow_rows(_with(state, "T", T), _DT)
    np.testing.assert_allclose(np.asarray(out.S.data)[active], 35.0, rtol=0, atol=1e-12)
    T1 = np.where(active, np.asarray(out.T.data), 0.0)[-1]
    k = 3                                                       # below the sill
    assert not active[-1, 70:73, k].any() and T1[51, k] > 0.1
    beyond = np.r_[73:96, 0:40]
    assert np.abs(T1[beyond, k]).max() == 0.0                   # sill and islands
    assert np.abs(T1[beyond, 0]).max() > 0.0                    # over the sill it passes
    assert np.abs(T1[11:40, 0]).max() == 0.0                    # between the two islands


GM = GMRediConfig(kappa_GM=1.0e5, kappa_Redi=1.0e5, S_max=0.005)


@pytest.mark.parametrize("cfg", [dict(K_h=2.0e5), dict(K_h=0.0, K_bih=1.0e15),
                                 dict(K_h=0.0, gm_redi=GM), dict(K_h=2.0e5, gm_redi=GM)],
                         ids=["K_h", "K_bih", "GM/Redi", "K_h and GM/Redi"])
def test_a_step_with_narrow_rows_keeps_heat_and_salt(cfg):
    """Whole step from rest, no forcing, no fixer: the row at the pole (mixing number near 4)
    stays within the first range, and the global content of heat and salt stays."""
    model, state, active, _ = _stepped(
        **cfg, implicit_vertical_mixing=True, A_h=0.0, fix_eta_drift=False,
        bottom_drag_r=0.0, barotropic_solver="implicit_cn")
    rng = np.random.default_rng(1)                              # small, so weak currents
    T, S = (np.where(active, m + 1.0e-3 * rng.uniform(-1.0, 9.0, active.shape), fill)
            for m, fill in ((5.0, 20.0), (35.0, 5.0)))
    state = _with(_with(_with(state, "T", T), "S", S), "eta", np.zeros(active.shape[:2]))
    area = np.asarray(model.grid.area)[..., None] if np.ndim(model.grid.area) == 2 \
        else np.asarray(model.grid.area)[:, None, None]

    def content(s):
        h = np.asarray(compute_layer_thickness(
            s.eta.data, s.H_bathy.data, model.z_coord,
            min_water_column_m=model.config.min_water_column_m)) * active
        return [(area * h * np.where(active, np.asarray(q.data), 0.0)).sum() for q in (s.T, s.S)]

    first, new = content(state), state
    for _ in range(3):
        new = model.step(new, _DT)
    np.testing.assert_allclose(content(new), first, rtol=1e-13)
    pole = np.where(active, np.asarray(new.T.data), np.nan)[-3:]
    assert 4.99 < np.nanmin(pole) and np.nanmax(pole) < 5.02
    assert np.nanstd(pole[-1], 0)[0] < np.nanstd(np.where(active, T, np.nan)[-1], 0)[0]


def test_narrow_rows_leave_the_explicit_mixing_and_no_other_row_changes():
    """K_h, GM/Redi and K_33 with and without the narrow rows: bit for bit the same away
    from them and their neighbours; no K_33 inside."""
    from legoesm.ocean.dynamics.narrow_row_mixing import explicit_row_weight, narrow_rows
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        compute_isoneutral_K33_latlon, gm_redi_tracer_tendency_latlon)
    model, state, active, _ = _stepped(gm_redi=GM, implicit_vertical_mixing=True)
    np.testing.assert_array_equal(
        np.flatnonzero(narrow_rows(model.config, model.grid, _DT)), [0, 1, 2, 3, 44, 45, 46, 47])
    w = explicit_row_weight(model.config, model.grid, _DT)
    args = (state.T.data, state.S.data, state.eta.data, state.H_bathy.data,
            model.grid, model.z_coord, GM)
    masks = dict(mask=state.land_mask.data, u_mask=state.u_mask.data, v_mask=state.v_mask.data)
    off = model.config._replace(
        polar_filter=model.config.polar_filter._replace(use_polar_filter=False))
    assert explicit_row_weight(off, model.grid, _DT) is None
    pairs = [(gm_redi_tracer_tendency_latlon(*args, **masks, row_weight=w)[0],
              gm_redi_tracer_tendency_latlon(*args, **masks)[0]),
             (compute_isoneutral_K33_latlon(*args, **masks, row_weight=w),
              compute_isoneutral_K33_latlon(*args, **masks)),
             tuple(LatLonCGridOceanModel(model.grid, model.z_coord, c._replace(gm_redi=None))
                   .tendencies(state, dt=_DT).dT_dt.data for c in (model.config, off))]
    for narrow, full in pairs:
        np.testing.assert_array_equal(np.asarray(narrow)[5:-5], np.asarray(full)[5:-5])
        assert np.abs(np.asarray(narrow - full))[-1].max() > 0.0
    assert np.abs(np.asarray(pairs[1][0])[-4:]).max() == 0.0


@pytest.mark.parametrize("option", [
    {}, dict(momentum_time_integrator="rk3",
             barotropic_slow_forcing_depth_evaluation="min_rule_live"),
    dict(outer_integrator="ab2", ab2_scope="advective")], ids=["euler", "rk3", "ab2"])
def test_an_internal_wave_at_the_pole_does_not_grow(option):
    """A temperature wave of the grid scale drives currents that move it within one step;
    unfiltered they multiply it by 1 - (2 c dt/dx)^2, about -3 here, every step (18 K
    after five).  The steps of the sea floor make waves of 0.02 K of their own."""
    model, state, active, _ = _stepped(
        K_h=0.0, A_h=0.0, bottom_drag_r=0.0, barotropic_solver="implicit_cn",
        implicit_vertical_mixing=True, K_v=0.0, **option)
    z = np.cumsum(np.asarray(model.z_coord.dz_ref)) / 4000.0
    wave = 0.01 * (-1.0) ** np.arange(96)[:, None] * np.sin(np.pi * z)
    T = np.broadcast_to(20.0 - 18.0 * z, active.shape).copy()
    T[-1] += wave
    state = _with(_with(_with(state, "T", np.where(active, T, 0.0)),
                        "S", np.full(T.shape, 35.0)), "eta", np.zeros(active.shape[:2]))

    def size(s):
        row = np.asarray(s.T.data)[-1, :, 2]
        return np.abs(np.convolve(row, [-0.25, 0.5, -0.25], "valid")[50:60]).max()

    first = size(state)
    for _ in range(5):
        state = model.step(state, _DT)
    assert first > 5.0e-3
    assert size(state) < 0.05


@pytest.mark.parametrize("solver", [dict(barotropic_solver="implicit_cn"),
                                    dict(barotropic_solver="implicit_unsplit",
                                         outer_integrator="ab2")], ids=["split", "unsplit"])
def test_the_step_hands_the_rows_to_gm_redi_and_its_vertical_part(solver, monkeypatch):
    """The budget holds with or without it, so the wiring needs a test of its own."""
    import legoesm.ocean.dynamics.ocean_model_latlon_cgrid as core
    seen = {}
    for name in ("gm_redi_tracer_tendency_latlon", "compute_isoneutral_K33_latlon"):
        def spy(*a, _f=getattr(core, name), _n=name, **kw):
            seen.setdefault(_n, []).append(kw.get("row_weight") is not None)
            return _f(*a, **kw)
        monkeypatch.setattr(core, name, spy)
    model, state, *_ = _stepped(
        K_h=0.0, gm_redi=GM._replace(implicit_K33=True), implicit_vertical_mixing=True, **solver)
    mixed = []
    monkeypatch.setattr(core, "implicit_zonal_mixing", lambda q, *a: mixed.append(1) or q)
    model.step(state, _DT)
    assert len(mixed) == 2                         # T and S, once
    model._step_impl(state, _DT)                   # what the coupled driver calls
    assert len(mixed) == 4
    assert len(seen) == 2 and all(all(v) for v in seen.values()), seen


def test_the_filter_takes_every_part_of_the_change_of_the_currents():
    """Also friction, which the "advective" scope of AB2 carries apart."""
    model, state, *_ = _stepped(outer_integrator="ab2", ab2_scope="advective", A_h=1.0e4)
    rng = np.random.default_rng(3)
    u = rng.standard_normal(state.u.data.shape)
    u[:, -1] = u[:, 0]                                      # one face, stored twice
    state = _with(state, "u", u)
    raw = model.tendencies(state, dt=_DT)
    out = model._filter_polar_tendency(raw, state, _DT)
    for name in ("du_dt", "dv_dt", "du_diss", "dv_diss"):
        a, b = (np.asarray(getattr(t, name).data) for t in (raw, out))
        np.testing.assert_allclose(b[20:28], a[20:28], rtol=1e-12, atol=1e-18)
        assert np.abs(np.diff(b[-2, 50:60], axis=0)).max() < 0.2 * np.abs(
            np.diff(a[-2, 50:60], axis=0)).max()


def test_gradient_through_the_implicit_mixing():
    from jax.test_util import check_grads
    model, state, active, h = _stepped()

    def loss(T, eta):
        out = model._mix_tracers_in_narrow_rows(_with(_with(state, "T", T), "eta", eta), _DT)
        return jnp.sum(jnp.where(jnp.asarray(active[-2:]), out.T.data[-2:], 0.0) ** 2)

    T = jnp.where(jnp.asarray(active), state.T.data, 0.0)
    check_grads(loss, (T, state.eta.data), order=1, modes=("rev",), rtol=1e-5)


@pytest.mark.parametrize("floor", [False, True], ids=["shared core", "outside it"])
def test_narrow_rows_close_the_zonal_mixing_and_only_that(floor):
    """A tracer equal along the rows mixes bit for bit as without narrow rows; one that
    varies only along the row does not mix explicitly inside them, steep floor included."""
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _outside_shared_core
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        gm_redi_tracer_tendency_latlon)
    rng = np.random.default_rng(5)
    zonal = np.broadcast_to(rng.uniform(4.0, 6.0, (1, 96, 1)), (48, 96, 6))
    merid = np.broadcast_to(rng.uniform(4.0, 6.0, (48, 1, 1)), (48, 96, 6))
    for option in (dict(K_h=2.0e5), dict(K_h=0.0, K_bih=1.0e15)):
        model, state, active, _ = _stepped(floor, **option, implicit_vertical_mixing=True)
        assert (_outside_shared_core(model.z_coord, model.config, {}) is None) != floor
        off = model.config._replace(
            polar_filter=model.config.polar_filter._replace(use_polar_filter=False))
        full = LatLonCGridOceanModel(model.grid, model.z_coord, off)
        for q, inside in ((merid, None), (zonal, 0.0)):
            if q is merid and "K_bih" in option:
                continue        # uneven layers give the inner Laplacian a zonal gradient
            s = _with(_with(state, "T", q), "S", np.full(q.shape, 35.0))
            a, b = (np.where(active, np.asarray(m.tendencies(s, dt=_DT).dT_dt.data), 0.0)
                    for m in (model, full))
            assert np.abs(b[-2:]).max() > 0.0
            np.testing.assert_array_equal(a[-2:], b[-2:] if inside is None else 0.0)
    w = jnp.ones(48).at[-3:].set(0.0)
    dT = gm_redi_tracer_tendency_latlon(
        jnp.asarray(zonal), jnp.full(zonal.shape, 35.0), state.eta.data, state.H_bathy.data,
        model.grid, model.z_coord, GM._replace(K_iso_steep=5.0e4), mask=state.land_mask.data,
        u_mask=state.u_mask.data, v_mask=state.v_mask.data, row_weight=w)[0]
    assert np.abs(np.asarray(dT))[-2:].max() == 0.0 and np.abs(np.asarray(dT))[-6:-4].max() > 0.0


def test_currents_still_carry_tracer_through_the_narrow_rows():
    """The closed faces are those of the mixing alone: a zonal current moves heat there."""
    model, state, active, _ = _stepped()
    still = model._step_impl(state, _DT, config=model.config).T.data
    moving = _with(state, "u", 0.05 * state.u_mask.data[..., None] * np.ones(6))
    carried = np.abs(np.where(active, model._step_impl(moving, _DT).T.data - still, 0.0))
    assert carried[-1].max() > 1e-2


def test_diagnostics_of_the_explicit_operators_refuse_the_narrow_rows():
    from legoesm.ocean.fidelity.box_heat_budget import compute_box_heat_dT_terms
    from legoesm.ocean.fidelity.tendency_probe import probe_latlon_cgrid
    model, state, *_ = _stepped()
    args = (state, model.grid, model.z_coord, model.config)
    with pytest.raises(NotImplementedError, match="narrow polar rows"):
        probe_latlon_cgrid(*args)
    with pytest.raises(NotImplementedError, match="narrow polar rows"):
        compute_box_heat_dT_terms(*args, None, None, _DT, 0.0)


@pytest.mark.parametrize("scheme", ["triads", "centered"])
def test_gm_redi_with_rows_switched_off_keeps_heat(scheme):
    """Each face has one flux whatever the rows weigh: weights per row, random here, cannot
    make or lose heat."""
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        gm_redi_tracer_tendency_latlon)
    model, state, active, h = _stepped()
    w = jnp.asarray(np.random.default_rng(3).integers(0, 2, 48).astype(float))
    args = (state.T.data, state.S.data, state.eta.data, state.H_bathy.data, model.grid,
            model.z_coord, GM._replace(slope_scheme=scheme))
    masks = dict(mask=state.land_mask.data, u_mask=state.u_mask.data, v_mask=state.v_mask.data)
    dT, dT_all = (np.asarray(gm_redi_tracer_tendency_latlon(*args, **masks, row_weight=x)[0])
                  for x in (w, None))
    part = np.asarray(model.grid.area).reshape(48, -1)[:, :1, None] * h * np.where(active, dT, 0.0)
    assert np.abs(part).max() > 0.0 and np.abs(dT - dT_all).max() > 0.0
    assert abs(part.sum()) < 1e-12 * np.abs(part).sum()


def test_redi_dissipates_at_the_edge_of_the_narrow_rows():
    """Two layers, a slope to the south, tracer equal along rows: with a coefficient that
    just falls to 0 between two rows the horizontal and vertical part of a triad no longer
    match and the variance grows; with whole triads off it cannot."""
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        gm_redi_tracer_tendency_triads_latlon_cgrid)
    grid = create_latlon_grid(48, 96)
    z = create_ocean_z_star(n_levels=2, H_max=20.0)
    one, J = jnp.ones((48, 96)), jnp.ones((48, 96))
    um, vm = jnp.ones((48, 97)), jnp.ones((49, 96)).at[jnp.array([0, 48])].set(0.0)
    lat = jnp.asarray(grid.lat) * grid.radius
    slope, dz = 1.0e-3, float(z.dz_half_ref[0])
    rho_z = -1.0e-2
    rho = (-slope * rho_z * lat[:, None, None] + rho_z * jnp.asarray(z.z_full_ref)
           ) * jnp.ones((48, 96, 1))
    kap = 1.0e3
    w = jnp.ones(48).at[-1].set(0.0)
    h = jnp.asarray(z.dz_ref)
    area = jnp.asarray(grid.area).reshape(48, -1)[:, :1, None]
    dy = float(lat[-1] - lat[-2])
    worst = {}
    for name in ("coefficient", "triads"):
        worst[name] = -np.inf
        for b in np.linspace(-1.0, 1.0, 41) * slope * dy / dz:
            q = jnp.zeros((48, 96, 2)).at[-1].set(jnp.array([1.0, -1.0]) + b)
            k = kap * jnp.broadcast_to(w[:, None], (48, 96)) if name == "coefficient" else kap
            dq = gm_redi_tracer_tendency_triads_latlon_cgrid(
                q, rho, one, um, vm, z, J, grid, 0.0, k, S_max=0.01,
                row_weight=None if name == "coefficient" else w)
            worst[name] = max(worst[name], float((area * h * q * dq).sum()
                                                 / (area * h * q * q).sum()))
    assert worst["coefficient"] > 0.0
    assert worst["triads"] < 1e-20


def test_gradient_to_the_diffusivity_also_at_zero():
    """A trained K_h that starts at 0 must feel the implicit rows."""
    from jax.test_util import check_grads
    model, state, active, _ = _stepped()
    base = model.config

    def loss(k):
        m = LatLonCGridOceanModel.__new__(LatLonCGridOceanModel)
        m.__dict__.update(model.__dict__, config=base.replace_flat(K_h=k))
        T = m._mix_tracers_in_narrow_rows(state, 20.0 * _DT).T.data[-1]
        return jnp.sum(jnp.where(jnp.asarray(active[-1]), T, 0.0) ** 2)

    assert float(jax.grad(loss)(0.0)) < 0.0
    # large enough that the plain value selects the row too
    check_grads(loss, (5.0e4,), order=1, modes=("rev",), eps=10.0, rtol=1e-3)


_STEPPERS = {"euler": dict(barotropic_solver="implicit_cn"),
             "ab2": dict(barotropic_solver="implicit_cn", outer_integrator="ab2"),
             "unsplit": dict(barotropic_solver="implicit_unsplit", outer_integrator="ab2")}


def _step_with(model, state, config, dt=_DT):
    """One step of ``model`` on coefficients handed in, as a training run does it."""
    c = model.config
    step = (model._unsplit_ab2_step if c.flat_get("barotropic_solver") == "implicit_unsplit"
            else model._ab2_step if c.outer_integrator == "ab2" else model._step_impl)
    return step(state, dt, config=config)


def _built_with(model, config):
    """``model`` as if made with ``config``, which may be traced."""
    own = LatLonCGridOceanModel.__new__(LatLonCGridOceanModel)
    own.__dict__.update(model.__dict__, config=config)
    return own


def _coefficients(config, K_h, kappa_Redi):
    return config.replace_flat(K_h=K_h, gm_redi=GM._replace(
        kappa_GM=0.0, kappa_Redi=kappa_Redi, implicit_K33=True))


@pytest.mark.parametrize("stepper", _STEPPERS)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_coefficients_handed_to_the_step_act_like_those_of_the_model(stepper, jit):
    """Stored: too little mixing for a narrow row.  Handed in: enough for four."""
    model, state, active, _ = _stepped(
        gm_redi=GM, implicit_vertical_mixing=True, **_STEPPERS[stepper])
    weak = LatLonCGridOceanModel(
        model.grid, model.z_coord, _coefficients(model.config, 10.0, 10.0))

    def handed(K_h, kappa):
        return _step_with(
            weak, state, _coefficients(weak.config, K_h, kappa), 2.0 * _DT).T.data

    def built(K_h, kappa):
        own = _built_with(weak, _coefficients(weak.config, K_h, kappa))
        return _step_with(own, state, None, 2.0 * _DT).T.data

    wrap = jax.jit if jit else (lambda f: f)
    a, b, without = (np.where(active, np.asarray(x), 0.0) for x in (
        wrap(handed)(5.0e3, 4.0e3), wrap(built)(5.0e3, 4.0e3), wrap(handed)(5.0e3, 0.0)))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    assert np.abs(a - without)[-1].max() > 1e-3            # Redi acts in the last row


@pytest.mark.parametrize("stepper", _STEPPERS)
def test_gradient_to_coefficients_handed_to_the_step(stepper):
    """Through ``config=``, against finite differences of models built with the
    coefficients: one that does not act has no gradient here but a difference there."""
    model, state, active, _ = _stepped(
        gm_redi=GM, implicit_vertical_mixing=True, **_STEPPERS[stepper])
    wet = jnp.asarray(active[-1])

    def heat(T):
        return jnp.sum(jnp.where(wet, T.data[-1], 0.0) ** 2)

    def loss(x):
        return heat(_step_with(
            model, state, _coefficients(model.config, x[0], x[1]), 2.0 * _DT).T)

    def built(x):
        return heat(_step_with(_built_with(
            model, _coefficients(model.config, x[0], x[1])), state, None, 2.0 * _DT).T)

    x = jnp.array([2.0e3, 1.5e3])
    grad, built = np.asarray(jax.jit(jax.grad(loss))(x)), jax.jit(built)
    for i in range(2):
        e = jnp.zeros(2).at[i].set(1.0)
        np.testing.assert_allclose(grad[i], (built(x + e) - built(x - e)) / 2.0, rtol=1e-4)
        assert abs(grad[i]) > 1e-6


@pytest.mark.parametrize("stepper", _STEPPERS)
@pytest.mark.parametrize("stored, handed", [(10.0, 2.0e5), (2.0e5, 10.0), (2.0e5, 3.0e4)])
def test_a_row_mixes_once_when_the_step_gets_other_coefficients(
        stepper, stored, handed, monkeypatch):
    """The rows closed for K_h, for GM/Redi and for its vertical part are the implicit ones."""
    import legoesm.ocean.dynamics.ocean_model_latlon_cgrid as core
    import legoesm.ocean.dynamics.ocean_pe_latlon_cgrid as pe
    model, state, *_ = _stepped(
        K_h=stored, gm_redi=GM, implicit_vertical_mixing=True, **_STEPPERS[stepper])
    closed, implicit = [], []

    def spy(module, name, note):
        f = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, **kw: (note(a, kw), f(*a, **kw))[1])

    for name in ("gm_redi_tracer_tendency_latlon", "compute_isoneutral_K33_latlon"):
        spy(core, name, lambda a, kw: closed.append(np.asarray(kw["row_weight"]) == 0.0))
    spy(pe, "_bc_tracer_tendencies", lambda a, kw: closed.append(np.asarray(a[-1]) == 0.0))
    spy(core, "implicit_zonal_mixing", lambda a, kw: implicit.append(np.asarray(a[-1])))
    config = _coefficients(model.config, handed, handed)
    _step_with(model, state, config)
    from legoesm.ocean.dynamics.narrow_row_mixing import may_be_narrow, narrow_rows
    expected = narrow_rows(config, model.grid, _DT)
    assert len(closed) == 3 and len(implicit) == 2                       # T and S, once
    for rows in closed:
        np.testing.assert_array_equal(rows, expected)
    for rows in implicit:
        np.testing.assert_array_equal(rows, expected[may_be_narrow(model.grid)])


def test_rows_are_chosen_from_grid_step_and_configuration():
    """Sum of what can act at once, closures with their caps; no row at a short step; a
    trained coefficient counts with the end of its range, so nothing depends on its value."""
    from legoesm.ocean.dynamics.narrow_row_mixing import largest_diffusivities, narrow_rows
    model, state, _, _ = _stepped()
    grid, base = model.grid, model.config
    gm = GMRediConfig(kappa_GM=800.0, kappa_Redi=700.0,
                      visbeck=VisbeckConfig(enabled=True, kappa_max=2000.0))
    both = base.replace_flat(K_h=1.0e3, gm_redi=gm)
    assert largest_diffusivities(both) == (3700.0, 0.0)
    steep = both._replace(gm_redi=gm._replace(double_redi_diagonal=True, K_iso_steep=100.0))
    assert largest_diffusivities(steep) == (4600.0, 0.0)
    centred = both._replace(gm_redi=gm._replace(slope_scheme="centered"))
    assert largest_diffusivities(centred) == (4400.0, 0.0)
    for name, bad in (("eke", dict(eke=EKEConfig())),
                      ("veros_triad_weights", dict(veros_triad_weights=True)),
                      ("nemo_iso_lap", dict(slope_scheme="nemo_iso_lap")),
                      ("varies in space", dict(redi_coefficient="nemo21")),
                      ("varies in space", dict(kappa_redi_lat_scaling=True)),
                      ("varies in space", dict(kappa_redi_diffusive_velocity=0.018))):
        with pytest.raises(ValueError, match=name):
            largest_diffusivities(both._replace(gm_redi=gm._replace(**bad)))
    for name, bad in [("outer_integrator", dict(outer_integrator=x))
                      for x in ("leapfrog", "nemo_mlf", "swe_rk3")] + [
                          ("prescribed_flow", dict(prescribed_flow="frozen"))]:
        with pytest.raises(ValueError, match=name):
            largest_diffusivities(both._replace(**bad))
    assert not narrow_rows(base, grid, 1.0).any()
    short = base._replace(polar_filter=base.polar_filter._replace(polar_filter_cutoff_lat_deg=85.0))
    np.testing.assert_array_equal(                      # the filter's cutoff has no say
        np.flatnonzero(narrow_rows(short, grid, _DT)), [0, 1, 2, 45, 46, 47])
    fine = create_latlon_grid(48, 960)             # ten times finer along the rows only
    assert narrow_rows(base, fine, _DT)[24 + 11]   # 43 degrees: 0.8 there, 0.03 to the north
    off = base._replace(polar_filter=base.polar_filter._replace(use_polar_filter=False))
    plain = LatLonCGridOceanModel(grid, model.z_coord, off)
    assert plain._mix_tracers_in_narrow_rows(state, _DT) is state
    out = model._mix_tracers_in_narrow_rows(state, 1.0)
    np.testing.assert_array_equal(out.T.data, state.T.data)
    seen = []
    jax.grad(lambda k: (seen.append(largest_diffusivities(
        both._replace(gm_redi=gm._replace(kappa_Redi=k)))), k)[1])(700.0)
    assert seen == [(6000.0, 0.0)]


def _uneven(dtype=jnp.float64, **cfg_kw):
    """Moving stratified ocean with waves the filter cuts, over an uneven floor, with
    land and a column at the depth floor."""
    from legoesm.ocean.tracer_remainder import seeded
    grid, z = create_latlon_grid(24, 48), create_ocean_z_star(n_levels=5, H_max=4000.0)
    lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    wet = np.where(np.abs(np.rad2deg(lat)) < 84.0, 1.0, 0.0)
    wet[:, 10:14] = 0.0
    floor = wet * (2500.0 + 1200.0 * np.sin(3 * lon) + 200.0 * np.cos(17 * lon))
    floor[-3, 4] = 1.0
    s = rest_state_latlon_cgrid_ocean(grid, z, land_mask_override=jnp.asarray(wet),
                                      H_bathy_override=jnp.asarray(floor))
    rng = np.random.default_rng(3)
    noise = lambda f, size: size * jnp.asarray(rng.standard_normal(f.data.shape))  # noqa: E731
    s = _with(s, "T", (jnp.linspace(18.0, 2.0, 5) + noise(s.T, 0.5)) * wet[..., None])
    s = _with(s, "S", (s.S.data + noise(s.S, 0.1)) * wet[..., None])
    s = _with(s, "eta", (noise(s.eta, 0.3) * wet).at[-3, 4].set(0.0))
    u = noise(s.u, 0.2) * s.u_mask.data[..., None]
    s = _with(_with(s, "u", u.at[:, -1].set(u[:, 0])), "v", noise(s.v, 0.2) * s.v_mask.data[..., None])
    s = s._replace(T_lo=None, S_lo=None, heat_residual=None)
    s = seeded(jax.tree.map(
        lambda x: x.astype(dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x, s))
    cfg = LatLonCGridOceanConfig.from_flat(
        use_polar_filter=True, enable_runtime_checks=False, **cfg_kw)
    h = s.land_mask.data[..., None] * compute_layer_thickness(
        s.eta.data.astype(float), s.H_bathy.data.astype(float), z,
        min_water_column_m=cfg.min_water_column_m)
    return LatLonCGridOceanModel(grid, z, cfg), s, h


def test_energy_the_filter_takes_from_the_currents_is_heat_of_the_same_row():
    """Heat against the model's own energy budget, row by row."""
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.eos import make_eos_fn
    model, s, h = _uneven()
    c, wet, area = model.config, s.land_mask.data, np.asarray(model.grid.area)[..., None]
    out = model._apply_polar_filter(s, 900.0)

    def kinetic(q):
        return np.array([compute_boussinesq_total_energy(
            _with(q, "land_mask", wet.at[:j].set(0).at[j + 1:].set(0)), model.z_coord,
            grid_type="latlon", grid=model.grid, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=c.min_water_column_m,
            n_quad=3).KE for j in range(wet.shape[0])])
    heat = [float(c.rho_0) * c.constants.c_sw * np.sum(area * np.asarray(h * x), axis=(1, 2))
            for x in (s.T.data, out.T.data - s.T.data)]
    lost = kinetic(s) - kinetic(out)
    assert np.sum(np.abs(lost) > 1e16) >= 4, "no energy moved"
    # warm water expands and lifts itself: up to 2e-3 of the heat
    np.testing.assert_array_less(
        np.abs(heat[1] - lost), 2e-3 * np.abs(lost) + 1e-13 * np.max(np.abs(heat[0])))
    for name in ("S", "eta"):
        np.testing.assert_array_equal(getattr(out, name).data, getattr(s, name).data)


def test_gradient_of_the_heat_the_filter_returns():
    model, s, h = _uneven()

    def heat(a):
        q = _with(_with(s, "u", a * s.u.data), "v", a * s.v.data)
        return jnp.sum(h * (model._apply_polar_filter(q, 900.0).T.data - s.T.data))
    g, fd = jax.grad(heat)(1.0), (heat(1.0 + 1e-5) - heat(1.0 - 1e-5)) / 2e-5
    assert np.isfinite(g) and abs(g) > 1.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_what_the_filter_changes_in_the_step_counts_as_friction():
    """So the step returns its work: over land and an uneven floor it is not zero."""
    from types import SimpleNamespace

    class Tend(SimpleNamespace):
        def _replace(self, **kw):
            return Tend(**{**vars(self), **kw})
    model, s, _ = _uneven()
    quarter = [q.replace(data=0.25 * q.data) for q in (s.u, s.v)]
    tend = Tend(du_dt=s.u, dv_dt=s.v, du_diss=None, dv_diss=None,
                du_friction=quarter[0], dv_friction=quarter[1])
    out = model._filter_polar_tendency(tend, s, 900.0)
    for x in ("u", "v"):
        change, friction = (getattr(out, n).data - getattr(tend, n).data
                            for n in (f"d{x}_dt", f"d{x}_friction"))
        assert float(jnp.max(jnp.abs(change))) > 0.01
        np.testing.assert_allclose(friction, change, rtol=0, atol=1e-15)


def test_implicit_mixing_pays_for_the_water_it_lifts():
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import _make_eos_fn, layer_depth
    from legoesm.ocean.frictional_heat import column_heat_capacity, potential_energy_of_mixing
    (free, s, h), (model, *_) = (_uneven(K_h=2.0e7, frictional_heating=x) for x in (False, True))
    c = model.config
    mixed, paid = (m._mix_tracers_in_narrow_rows(s, 900.0) for m in (free, model))
    at = (h, layer_depth(h, s.eta.data), _make_eos_fn(
        eos=c.eos, eos_linear=c.eos_linear, eos_nemo_seos=c.eos_nemo_seos, rho0=c.rho_0),
        c.rho_0, c.g)
    work = potential_energy_of_mixing(
        s.T.data, s.S.data, *(h * (getattr(mixed, n).data - getattr(s, n).data) for n in "TS"), *at)
    given = jnp.sum(h * (paid.T.data - mixed.T.data), axis=-1) * column_heat_capacity(
        mixed.T.data, mixed.S.data, *at, c.constants.c_sw)
    assert float(jnp.max(jnp.abs(work))) > 1e-3
    np.testing.assert_allclose(given, -work, rtol=0, atol=1e-6 * float(jnp.max(jnp.abs(work))))
    np.testing.assert_array_equal(paid.S.data, mixed.S.data)


def test_implicit_mixing_moves_the_fp32_remainders_and_keeps_the_rows():
    from legoesm.ocean.dynamics.latlon_cgrid_operators import (
        implicit_zonal_mixing, min_cell_to_uface)
    from legoesm.ocean.dynamics.narrow_row_mixing import explicit_row_weight, implicit_row_number
    from legoesm.ocean.tracer_remainder import whole
    model, s, h = _uneven(jnp.float32, K_h=2.0e7, frictional_heating=False)
    sign = jnp.where(jnp.arange(s.T.data.shape[1]) % 2, -1.0, 1.0)[None, :, None]
    for n in "TS":      # remainders as a step leaves them: a quarter of the last digit
        s = _with(s, f"{n}_lo", (0.25 * sign * jnp.spacing(jnp.abs(getattr(s, n).data))
                                 * s.land_mask.data[..., None]).astype(jnp.float32))
    weight = explicit_row_weight(model.config, model.grid, 900.0)
    narrow = np.asarray(weight) == 0.0
    assert narrow.any() and not narrow.all()
    out = model._mix_tracers_in_narrow_rows(s, 900.0, weight)
    before, after = whole(s), whole(out)
    for n in "TS":
        a, b = (getattr(q, n).data for q in (before, after))
        solved = implicit_zonal_mixing(
            a, h, min_cell_to_uface(h) * s.u_mask.data[..., None],
            implicit_row_number(model.config, model.grid, 900.0), weight == 0.0)
        assert float(jnp.max(jnp.abs(b - a))) > 0.01
        np.testing.assert_allclose(b, solved, rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            jnp.sum(h * b, axis=1), jnp.sum(h * a, axis=1), rtol=1e-13)
        for slot in (n, f"{n}_lo"):
            assert getattr(out, slot).data.dtype == jnp.float32
            np.testing.assert_array_equal(
                getattr(out, slot).data[~narrow], getattr(s, slot).data[~narrow])


def test_without_64_bit_numbers_the_solved_values_are_stored():
    """``T + (T_new - T)`` rounds in fp32: 16 + (0.1 - 16) is not 0.1."""
    from legoesm.ocean.dynamics.latlon_cgrid_operators import (
        implicit_zonal_mixing, min_cell_to_uface)
    from legoesm.ocean.dynamics.narrow_row_mixing import explicit_row_weight, implicit_row_number
    with jax.enable_x64(False):
        model, s, h = _uneven(jnp.float32, K_h=2.0e7, frictional_heating=False)
        wave = jnp.where(jnp.arange(s.T.data.shape[1]) % 3 == 0, 16.0, 0.1)[None, :, None]
        s = _with(s, "T", (wave * s.land_mask.data[..., None] + 0 * s.T.data).astype(jnp.float32))
        out = model._mix_tracers_in_narrow_rows(s, 900.0)
        solved = implicit_zonal_mixing(
            s.T.data, h, min_cell_to_uface(h) * s.u_mask.data[..., None],
            implicit_row_number(model.config, model.grid, 900.0),
            explicit_row_weight(model.config, model.grid, 900.0) == 0.0)
        assert out.T.data.dtype == jnp.float32
        assert float(jnp.max(jnp.abs(out.T.data - s.T.data))) > 1.0
        np.testing.assert_array_equal(out.T.data, solved)
        np.testing.assert_array_equal(out.T_lo.data, s.T_lo.data)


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
    model, state, _, _ = _stepped(frictional_heating=True)
    one = model._mix_tracers_in_narrow_rows(state, _DT)
    parts = []
    for b, band in enumerate(build_band_grids(model.grid, 4)):
        cut = slice(12 * b, 12 * (b + 1))
        zc = model.z_coord._replace(
            **{n: getattr(model.z_coord, n)[cut] for n in ("is_active", "h_partial", "bottom_level")})
        s = state._replace(**{n: getattr(state, n).replace(data=getattr(state, n).data[cut])
                              for n in ("T", "S", "eta", "H_bathy", "land_mask", "u_mask")
                              + (("heat_residual",) if state.heat_residual is not None else ())})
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
