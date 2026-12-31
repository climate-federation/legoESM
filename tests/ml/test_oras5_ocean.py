"""Direct tests of ``legoesm.training.oras5_ocean`` and ``scripts/run/train_ocean_wb_physics.py``
helpers (no data, no model): layouts, masks, face averaging, loss zero/scale, level guard."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.training import oras5_ocean as O

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.run import train_ocean_wb_physics as T  # noqa: E402


def _day():
    a = np.zeros((4 * O.NLEV + 4, O.NLAT, O.NLON), np.float32)
    a[:O.NLEV] = 10.0                                     # T
    a[O.NLEV:2 * O.NLEV] = 35.0                           # S
    a[2 * O.NLEV:3 * O.NLEV] = np.arange(O.NLON)[None, None, :]   # u = column index
    a[3 * O.NLEV:4 * O.NLEV] = np.arange(O.NLAT)[None, :, None]   # v = row index
    a[4 * O.NLEV] = 0.3
    a[:, 100, 50] = np.nan                                # an ORAS5 gap in a wet cell
    return a


def test_day_to_fields_layout_faces_and_gap():
    wet3 = np.ones((O.NLAT, O.NLON, O.NLEV))
    um, vm = np.ones((O.NLAT, O.NLON + 1)), np.ones((O.NLAT + 1, O.NLON))
    f, v = O.day_to_fields(_day(), wet3, um, vm)
    assert f["T"].shape == (180, 360, 75) and f["u"].shape == (180, 361, 75)
    assert f["v"].shape == (181, 360, 75) and f["eta"].shape == (180, 360)
    assert np.isclose(f["T"][100, 50, 3], 10.0) and not v["T"][100, 50, 3]   # filled, masked
    assert np.isclose(f["u"][10, 5, 0], 4.5) and np.isclose(f["u"][10, 0, 0], 179.5)
    assert np.isclose(f["u"][10, 360, 0], 179.5) and np.isclose(f["v"][10, 7, 0], 9.5)
    assert not v["v"][0].any() and not v["v"][-1].any()      # polar faces carry no target


def test_loss_zero_at_truth_and_std_scaled():
    wet3 = np.ones((O.NLAT, O.NLON, O.NLEV))
    um, vm = np.ones((O.NLAT, O.NLON + 1)), np.ones((O.NLAT + 1, O.NLON))
    f, v = O.day_to_fields(_day(), wet3, um, vm)
    w = O.weights(O.base_weights(np.arange(-89.5, 90.0), np.ones(O.NLEV)), v)
    std = {k: 2.0 for k in O.FIELDS}
    t = {k: jnp.asarray(f[k]) for k in O.FIELDS}
    assert float(O.l1_loss(t, t, w, std)) == 0.0
    p = dict(t, T=t["T"] + 1.0)                     # +1 K everywhere -> 1/std/5
    assert np.isclose(float(O.l1_loss(p, t, w, std)), 0.5 / 5)
    p = dict(t, eta=t["eta"] + 1.0)                 # uniform eta offset is removed
    assert np.isclose(float(O.l1_loss(p, t, w, std)), 0.0)
    m = O.field_mae(dict(t, T=t["T"] + 0.3, u=t["u"] - 0.02), t, w)   # physical units
    assert np.isclose(float(m["T"]), 0.3) and np.isclose(float(m["u"]), 0.02)
    assert float(m["S"]) == 0.0 and float(m["eta"]) == 0.0


def test_check_levels(tmp_path):
    d = np.linspace(0.5, 5900.0, O.NLEV)
    (tmp_path / "meta.json").write_text(json.dumps({"depths_m": d.tolist()}))
    O.check_levels(tmp_path, -(d + 0.6))
    with pytest.raises(ValueError, match="differ"):
        O.check_levels(tmp_path, d + 1.5)


def test_sample_dates_in_range_and_reproducible():
    a = T.sample_dates(1993, 2017, 2, 4, 0)
    assert a == T.sample_dates(1993, 2017, 2, 4, 0) and len(set(a)) == 4
    assert all(np.datetime64("1993-01-01") <= d <= np.datetime64("2017-12-29") for d in a)


def test_forcing_must_be_named():
    with pytest.raises(SystemExit):
        T.parse_args(["--store", "s", "--out", "o"])
    assert T.parse_args(["--store", "s", "--out", "o", "--forcing", "none"]).days == 2


def test_loss_weights_area_and_thickness_unequally():
    """A localised error is scaled by its cell's area x thickness share, not counted uniformly."""
    lat = np.arange(-89.5, 90.0)
    h = np.ones((O.NLAT, O.NLON, O.NLEV))
    h[..., 1] = 3.0                                          # level 1 three times thicker
    base = O.base_weights(lat, h)
    v = {k: np.ones(base[k].shape, bool) for k in O.FIELDS}
    w = O.weights(base, v)
    t = {k: jnp.zeros(base[k].shape) for k in O.FIELDS}
    std = {k: 1.0 for k in O.FIELDS}
    p = dict(t, T=t["T"].at[90, 0, 1].set(1.0))              # one equatorial cell, thick level
    wt = np.cos(np.deg2rad(lat))[:, None, None] * h
    expect = np.cos(np.deg2rad(0.5)) * 3.0 / wt.sum() / 5.0
    np.testing.assert_allclose(float(O.l1_loss(p, t, w, std)), expect, rtol=1e-12)


def test_face_thickness_is_the_thinner_cell():
    lat = np.arange(-89.5, 90.0)
    h = np.full((O.NLAT, O.NLON, 2), 10.0)
    h[50, 7, 1] = 4.0                                        # partial bottom cell
    h[60, 0, 1] = 0.0                                        # below the seabed at the seam column
    b = O.base_weights(lat, h)
    cu = np.cos(np.deg2rad(lat[50]))
    np.testing.assert_allclose(b["u"][50, 7, 1], cu * 4.0)   # west face of the partial cell
    np.testing.assert_allclose(b["u"][50, 8, 1], cu * 4.0)   # east face
    np.testing.assert_allclose(b["u"][50, 9, 1], cu * 10.0)
    assert b["u"][60, 0, 1] == 0.0 and b["u"][60, 1, 1] == 0.0   # seam face and its neighbour
    assert b["v"][50, 7, 1] < b["v"][49, 7, 1] * 0.5 and b["v"][51, 7, 1] < b["v"][52, 7, 1] * 0.5
    assert b["u"][:, -1].sum() == 0.0                        # seam face counted once


def test_field_std_pooled_and_eta_mean_removed():
    w = {k: np.ones(3) for k in O.FIELDS}
    f1 = {k: np.array([0.0, 0.0, 0.0]) for k in O.FIELDS}
    f2 = {k: np.array([2.0, 2.0, 2.0]) for k in O.FIELDS}
    s = O.field_std([f1, f2], [w, w])
    assert np.isclose(s["T"], 1.0)                           # pooled over both days
    assert s["eta"] == 0.0                                   # each day's eta mean removed first



def test_gate_refuses_one_nan_sample():
    assert T.gate_failure(1.0, {"A_h": 0.1, "K_v": -2.0}) is None
    assert "K_v" in T.gate_failure(1.0, {"A_h": 0.1, "K_v": float("nan")})
    assert "nan" in T.gate_failure(float("nan"), {"A_h": 0.1})


def test_d20_mae_ignores_dry_nan_columns():
    m = np.array([[[[10.0, np.nan]]]]); o = np.array([[[[12.0, np.nan]]]])
    keep = np.array([[[[True, False]]]]); cosw = np.ones((1, 2))
    np.testing.assert_allclose(T.d20_mae(m, o, keep, cosw), [2.0])


def test_level_without_oras5_data_copies_level_above_and_is_masked():
    a = _day()
    a[O.NLEV - 1] = np.nan                                   # deepest T level: no data anywhere
    a[O.NLEV - 2] = 4.0
    wet3 = np.ones((O.NLAT, O.NLON, O.NLEV))
    um, vm = np.ones((O.NLAT, O.NLON + 1)), np.ones((O.NLAT + 1, O.NLON))
    f, v = O.day_to_fields(a, wet3, um, vm)
    assert np.isfinite(f["T"]).all() and np.allclose(f["T"][..., -1], f["T"][..., -2])
    assert not v["T"][..., -1].any()


def test_place_ts_matches_driver_placement(tmp_path):
    """The trainer's IC T, S equal what the OMIP driver builds from the same day written as a
    climatology file, and an ORAS5 gap takes same-depth water, not the 4-neighbour mean."""
    xr = pytest.importorskip("xarray")
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.init_woa import init_ocean_from_woa
    from legoesm.ocean.vertical import create_ocean_z_star

    depths = np.linspace(0.5, 990.0, O.NLEV)
    a = _day()
    a[:O.NLEV] += (np.arange(O.NLEV) * 0.1)[:, None, None]          # T varies with depth
    a[O.NLEV:2 * O.NLEV, :, 200:] += 1.0                             # S front in longitude
    a[:O.NLEV, 100, 49] += 1.0                                       # the gap's four neighbours differ
    a[:O.NLEV, 100, 51] += 3.0
    a[:O.NLEV, 101, 50] += 7.0
    meta = {"lat_centres": np.arange(-89.5, 90.0, 1.0).tolist(),
            "lon_centres": np.arange(0.0, 360.0, 1.0).tolist(), "depths_m": depths.tolist()}
    grid = create_latlon_grid(O.NLAT, O.NLON)
    z = create_ocean_z_star(n_levels=8, H_max=1000.0)
    land = np.ones((O.NLAT, O.NLON))
    cd = np.broadcast_to(np.abs(np.asarray(z.z_full_ref)), (O.NLAT, O.NLON, 8)).copy()
    cd[:, ::3, -1] -= 40.0                                           # cut bottom cells
    T, S = O.place_ts(a, meta, grid, z, cd, land)

    ds = xr.Dataset({"thetao": (("time", "lev", "lat", "lon"), np.asarray(a[:O.NLEV], np.float64)[None]),
                     "so": (("time", "lev", "lat", "lon"), np.asarray(a[O.NLEV:2 * O.NLEV], np.float64)[None])},
                    coords={"time": [0.0], "lev": ("lev", depths, {"units": "meters", "positive": "down"}),
                            "lat": meta["lat_centres"], "lon": meta["lon_centres"]})
    path = tmp_path / "day.nc"
    ds.to_netcdf(path)
    Td, Sd = init_ocean_from_woa(grid, z, path, path, T_var="thetao", S_var="so", cell_center_depths=cd)
    np.testing.assert_array_equal(T, np.asarray(Td))
    np.testing.assert_array_equal(S, np.asarray(Sd))
    assert np.all(np.isfinite(T)) and np.all(np.isfinite(S))
    donors = [T[100, 49], T[100, 51], T[99, 50], T[101, 50]]
    assert any(np.allclose(T[100, 50], d, atol=1e-4) for d in donors)   # one same-depth donor (float32 grid lat) ...
    assert not np.allclose(T[100, 50], np.mean(donors, axis=0))      # ... not the 4-neighbour mean


def test_depth_cap_is_oras5_contiguous_bottom_and_refuses_changing_mask():
    nlev = O.NLEV
    day = np.zeros((4 * nlev + 4, 2, 3), np.float32)
    day[:nlev, 0, 0] = np.nan                    # land column
    day[3:nlev, 0, 1] = np.nan                   # three wet levels
    day[2, 1, 2] = np.nan                        # gap at level 2, valid below: ignored
    dz = np.arange(1.0, nlev + 1.0)
    cap, n_gap = O.depth_cap([day, day.copy()], dz)
    assert cap[0, 0] == 0.0 and cap[0, 1] == 1.0 + 2.0 + 3.0 and cap[1, 2] == 1.0 + 2.0
    assert cap[1, 0] == dz.sum() and n_gap == 1
    other = day.copy(); other[5, 1, 1] = np.nan
    with pytest.raises(ValueError, match="differs"):
        O.depth_cap([day, other], dz)


def test_apply_depth_cap_shallows_and_lands():
    from scripts.run.run_omip import apply_depth_cap
    H = np.array([[4000.0, 3000.0, 50.0]]); land = np.array([[1.0, 1.0, 0.0]])
    cap = np.array([[500.0, 5.0, 4000.0]])
    Hn, ocean, n_land, n_sh = apply_depth_cap(H, land, cap, 10.0)
    assert Hn[0, 0] == 500.0 and ocean.tolist() == [[True, False, False]]
    assert (n_land, n_sh) == (1, 1)
    with pytest.raises(ValueError, match="shape"):
        apply_depth_cap(H, land, cap[:, :2], 10.0)


def test_face_walls_from_native_mask():
    lat = np.arange(-80.0, 90.01, 0.25)
    lon = np.arange(0.0, 360.0, 0.25)
    wet = np.ones((4, lat.size, lon.size), bool)
    on_edge = np.isclose(lon, 120.5)                  # meridian between cells 120 and 121
    rows = (lat > 5.0) & (lat < 6.0)                  # model row j=95 (5.5N)
    wet[2:, np.ix_(rows, on_edge)[0], np.ix_(rows, on_edge)[1]] = False
    wet[:, lat < -78.0] = False                       # land rows
    wet[3, np.isclose(lat, 10.0), 50] = False         # one v-edge point closed at level 3
    fu, fv = O.face_walls(wet, lat, lon)
    assert fu.shape == (O.NLAT, O.NLON + 1) and fv.shape == (O.NLAT + 1, O.NLON)
    assert fu[95, 121] == 2 and fu[94, 121] == 4 and fu[95, 120] == 4
    assert np.array_equal(fu[:, 0], fu[:, -1]) and fu[5, 10] == 0
    assert fv[100, 50] == 4                            # other native points on that edge stay wet
    assert fv[0].max() == 0 and fv[-1].max() == 0


def test_close_false_openings():
    lat, lon = np.arange(-80.0, 90.01, 0.25), np.arange(0.0, 360.0, 0.25)
    wet = np.ones((4, lat.size, lon.size), bool)
    n = np.full((O.NLAT, O.NLON), 4)
    fu, fv = np.full((O.NLAT, O.NLON + 1), 4), np.full((O.NLAT + 1, O.NLON), 4)
    def land(y0, y1, x0, x1, levels=slice(None)):
        r = np.flatnonzero((lat > y0 - 1e-6) & (lat < y1 + 1e-6))
        c = np.flatnonzero((lon > x0 - 1e-6) & (lon < x1 + 1e-6))
        wet[np.ix_(np.arange(4)[levels], r, c)] = False
    land(5.5, 5.5, 119.5, 120.5)                      # a ridge right across cell (5.5N, 120E)
    land(5.5, 5.5, 199.5, 200.5, slice(0, 2))         # the same ridge, open below level 2
    land(5.5, 5.5, 299.75, 300.5)                     # a ridge with a gap at its western end
    land(5.5, 5.5, 249.5, 250.5)                      # a ridge whose west and east ends are open
    land(25.5, 25.5, 0.0, 0.5)                        # a ridge with model land north of the cell
    land(25.5, 25.5, 359.5, 359.75)
    n[116, 0] = 0
    land(55.0, 56.0, 0.0, 0.0)                        # a north-south ridge on the seam cell
    fu[95, [120, 121, 200, 201, 300, 301]] = 0        # only north and south open
    fu[115, [0, 1, O.NLON]] = 0
    fv[[145, 146], 0] = 0                             # only west and east open
    fv[96, 120], fu[145, 0], fu[145, O.NLON] = 3, 3, 3
    want_u, want_v = fu.copy(), fv.copy()
    want_v[96, 120] = 0                               # the shallower side of the ridge
    want_u[145, [0, O.NLON]] = 0                      # and its periodic copy
    U, V, closed = O.close_false_openings(wet, lat, lon, fu, fv, n)
    assert closed == [("v", 96, 120, 3), ("u", 145, 0, 3)]
    assert np.array_equal(U, want_u) and np.array_equal(V, want_v)
    assert fv[96, 120] == 3 and fu[145, 0] == 3       # inputs untouched
    again = O.close_false_openings(wet, lat, lon, U, V, n)
    assert again[2] == [] and np.array_equal(again[0], U) and np.array_equal(again[1], V)


def test_connected_ocean_leaves_out_sealed_pools():
    wet = np.zeros((O.NLAT, O.NLON))
    wet[50:60, :5] = wet[50:60, 355:] = 1             # one ocean across the longitude seam
    wet[70, 100:103] = 1                              # a pool behind land
    wet[60, 2] = 1                                    # a cell whose only face is walled off
    fu, fv = np.full((O.NLAT, O.NLON + 1), 4), np.full((O.NLAT + 1, O.NLON), 4)
    fv[60, 2] = 0
    want = np.zeros(wet.shape, bool)
    want[50:60, :5] = want[50:60, 355:] = True
    assert np.array_equal(O.connected_ocean(wet, fu, fv), want)


def test_runoff_routing_keeps_the_river_budget(tmp_path):
    """Every day's river water arrives in the ocean, except the printed inland share."""
    from legoesm.ocean.forcing.runoff_mapper import apply_runoff_map
    lat, lon = np.meshgrid(np.deg2rad(np.arange(-19.5, 20)), np.deg2rad(np.arange(0.0, 30)), indexing="ij")
    area = 1.2e10 * np.cos(lat)
    wet = np.zeros(lat.shape, bool)
    wet[:, :8] = True
    ro = np.random.default_rng(0).uniform(0, 1e-4, (3, *lat.shape))
    np.save(tmp_path / "runoff_jra55do_daily.npy", ro)
    rmap = T.runoff_routing(tmp_path, wet, area, lat, lon, "test")
    assert 0.0 < rmap.unrouted_fraction < 1.0         # the eastern end lies further than 500 km inland
    routed = np.stack([np.asarray(apply_runoff_map(jnp.asarray(r), rmap)) for r in ro])
    assert (routed[:, ~wet] == 0).all() and (routed[:, wet] >= ro[:, wet]).all()
    total = (ro.mean(0) * area).sum()
    np.testing.assert_allclose((routed.mean(0) * area).sum(), total * (1 - rmap.unrouted_fraction), rtol=1e-12)


def test_runoff_depth_follows_the_routed_rivers(tmp_path):
    """The entry depth comes from the river water that ARRIVES in a cell: a large river that ends on
    land deepens the coastal cell it is routed to, the seabed limits it, cells without rivers get 1 m."""
    lat, lon = np.meshgrid(np.deg2rad(np.arange(-19.5, 20)), np.deg2rad(np.arange(0.0, 30)), indexing="ij")
    area = 1.2e10 * np.cos(lat)
    wet = np.zeros(lat.shape, bool)
    wet[:, :8] = True
    ro = np.zeros((365, *lat.shape))
    ro[31 * 5:31 * 6, 20, 8] = 0.01                   # one month, one cell inland of the coast
    ro[31 * 5:31 * 6, 5, 2] = 0.05                    # an open-water river mouth over a shallow seabed
    np.save(tmp_path / "runoff_jra55do_daily.npy", ro)
    H = np.where(wet, 4000.0, 0.0)
    H[5, 2] = 12.0
    rmap = T.runoff_routing(tmp_path, wet, area, lat, lon, "test")
    depth = T.runoff_depth(tmp_path, rmap, H, "test")
    assert depth.shape == wet.shape and np.isfinite(depth).all() and (depth >= 1.0).all()
    assert depth[20, 7] > 1.0                         # receives the routed river
    assert depth[5, 2] == 12.0                        # 150 m by river size, stopped by the seabed
    assert depth[38, 0] == 1.0 and depth[20, 8] == 1.0    # no river; and the land cell it came from


def test_sample_face_masks_close_levels_below_walls_and_seabed_steps():
    """ORAS5 velocity at a face level the model keeps closed (below a wall, or below a
    shallower neighbour's seabed) is neither initial condition nor loss target."""
    from types import SimpleNamespace as NS
    fu = np.full((O.NLAT, O.NLON + 1), O.NLEV)
    fv = np.full((O.NLAT + 1, O.NLON), O.NLEV)
    fu[10, 5], fv[20, 7] = 3, 0
    st = NS(u_mask=NS(data=jnp.ones((O.NLAT, O.NLON + 1))),
            v_mask=NS(data=jnp.ones((O.NLAT + 1, O.NLON))))
    wet3 = np.ones((O.NLAT, O.NLON, O.NLEV))
    wet3[30, 40, 5:] = 0                                  # a column 5 levels deep
    um, vm = T.sample_face_masks(
        st, NS(face_nlev_u=jnp.asarray(fu), face_nlev_v=jnp.asarray(fv)), wet3)
    f, v = O.day_to_fields(_day(), wet3, um, vm)
    w = O.weights(O.base_weights(np.arange(-89.5, 90.0), np.ones(O.NLEV)), v)
    assert np.isclose(f["u"][10, 5, 2], 4.5) and v["u"][10, 5, 2] and float(w["u"][10, 5, 2]) > 0
    assert (f["u"][10, 5, 3:] == 0).all() and not v["u"][10, 5, 3:].any()
    assert (np.asarray(w["u"])[10, 5, 3:] == 0).all()
    assert (f["v"][20, 7] == 0).all() and not v["v"][20, 7].any()
    assert (np.asarray(w["v"])[20, 7] == 0).all() and float(w["v"][20, 8, 0]) > 0
    # seabed step: both u-faces and both v-faces of the shallow column close below level 5
    for name, idx in (("u", (30, 40)), ("u", (30, 41)), ("v", (30, 40)), ("v", (31, 40))):
        assert v[name][idx][:5].all() and float(np.asarray(w[name])[idx][4]) > 0, (name, idx)
        assert (f[name][idx][5:] == 0).all() and not v[name][idx][5:].any(), (name, idx)
        assert (np.asarray(w[name])[idx][5:] == 0).all(), (name, idx)
    # without walls or steps: exactly the 2-D masks' fields
    wet3 = np.ones((O.NLAT, O.NLON, O.NLEV))
    um0, vm0 = T.sample_face_masks(st, NS(), wet3)
    f0, v0 = O.day_to_fields(_day(), wet3, um0, vm0)
    vm2 = np.ones(fv.shape)
    vm2[[0, -1]] = 0.0               # the pole rows are walls in the model's v-face masks
    f2, v2 = O.day_to_fields(_day(), wet3, np.ones(fu.shape), vm2)
    assert all(np.array_equal(f0[k], f2[k]) and np.array_equal(v0[k], v2[k]) for k in O.FIELDS)


@pytest.mark.parametrize("dt", ("2000", "0", "-1800"))
def test_trainer_refuses_a_dt_that_does_not_divide_a_day(dt):
    with pytest.raises(SystemExit):
        T.parse_args(["--store", "s", "--out", "o", "--forcing", "none", "--dt", dt])
    for ok in ("3600", "86.4"):     # 86.4 s: 1000 steps, not an exact binary divisor
        assert T.parse_args(["--store", "s", "--out", "o", "--forcing", "none",
                             "--dt", ok]).dt == float(ok)


def test_fd_check_pass_rule():
    assert T.fd_agrees(1.01, 1.0) and T.fd_agrees(-0.99, -1.0) and T.fd_agrees(0.0, 0.0)
    assert not T.fd_agrees(1.03, 1.0) and not T.fd_agrees(-0.35, 1.0)
    assert not T.fd_agrees(1e-6, 0.0) and not T.fd_agrees(float("nan"), 1.0)
    # the 2009-03-01 K_h case: 2.2% apart but inside the finite difference's scatter
    assert T.fd_agrees(3.834152e-07, 3.920891e-07) and not T.fd_agrees(3.0e-07, 3.9e-07)
    assert not T.fd_agrees(3.834152e-07, 3.920891e-07, atol=0.0)


def test_trainer_kpp_flags_reach_the_kpp_config():
    """The smooth KPP widths the AD/FD check passed with reach the model's KPP config."""
    from scripts.run import run_omip
    kpp = run_omip.build_vertical_mixing_config_from_args(
        run_omip.parse_args(["--grid", "latlon", *T.KPP_TRAIN_ARGV])).kpp
    assert {k: getattr(kpp, k) for k in T.KPP_TRAIN_WIDTHS} == T.KPP_TRAIN_WIDTHS
    assert kpp.crossing_linear_interp


def _trainer_config():
    """A bare model config with the trainer's choices (no grid, no data)."""
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
    from legoesm.ocean.state import LatLonCGridOceanConfig
    ph = OceanPhysicsConfig()
    ph = ph._replace(
        convection=ph.convection._replace(
            enhanced_diffusion=ph.convection.enhanced_diffusion._replace(**T.CONV_TRAIN)),
        vertical_mixing=ph.vertical_mixing._replace(
            scheme="kpp", kpp=ph.vertical_mixing.kpp._replace(**T.KPP_TRAIN_WIDTHS, **T.KPP_SCHEME_TRAIN)))
    ph = ph._replace(convection=ph.convection._replace(scheme="enhanced_diffusion"))
    return LatLonCGridOceanConfig().replace_flat(physics=ph, gm_redi=GMRediConfig(**T.GM_REDI_TRAIN),
                            **T.EQ_VISC_TRAIN, **T.MOMENTUM_TRAIN, **T.FRESHWATER)


def test_trainer_choices_reach_the_model_and_nothing_else_is_trained():
    """The low A_h bound is only safe with -w du/dz as the vertical momentum term, and the
    vertical Redi part is only stable in the implicit solve."""
    import ast, inspect
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    from scripts.run import run_omip
    args = run_omip.parse_args(["--grid", "latlon", *T.EQ_VISC_TRAIN_ARGV])
    assert {"A_h_eq_boost": args.A_h_eq_boost, "A_h_eq_sigma_deg": args.A_h_eq_sigma,
            "A_h_scale_placement": args.A_h_scale_placement} == T.EQ_VISC_TRAIN
    tree = ast.parse(inspect.getsource(T.main))
    argv = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "argv_omip")
    assert "EQ_VISC_TRAIN_ARGV" in {e.value.id for e in argv.elts if isinstance(e, ast.Starred)}
    assert "--gm-implicit-k33" in {e.value for e in argv.elts if isinstance(e, ast.Constant)}
    assert run_omip.parse_args(["--grid", "latlon", "--gm-implicit-k33"]).gm_implicit_k33 is True
    assert "require_model_choices" in {getattr(n.func, "id", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    good = _trainer_config()
    T.require_model_choices(good)
    kpp = good.physics.vertical_mixing.kpp
    def with_kpp(**k):
        ph = good.physics
        return good.replace_flat(physics=ph._replace(vertical_mixing=ph.vertical_mixing._replace(kpp=kpp._replace(**k))))
    bad = [good.replace_flat(**b) for b in (
        dict(A_h_eq_boost=4.0), dict(A_h_eq_sigma_deg=4.0), dict(A_h_scale_placement="outside"),
        dict(B_h_barotropic=1e14), dict(vertical_momentum_scheme="centered_full"),
        dict(momentum_advection="flux_form"), dict(ke_gradient_scheme="centered"),
        dict(gm_redi=good.gm_redi._replace(implicit_K33=False)),
        dict(gm_redi=good.gm_redi._replace(visbeck=good.gm_redi.visbeck._replace(enabled=True))),
        dict(physics=good.physics._replace(convection=good.physics.convection._replace(scheme="none"))),
        dict(physics=good.physics._replace(vertical_mixing=good.physics.vertical_mixing._replace(scheme="constant"))),
        dict(freshwater_closure="virtual_salt_flux"))]
    for cfg in bad + [with_kpp(bl_edge_width=0.0), with_kpp(crossing_linear_interp=False), with_kpp(n2_mode="insitu_signed")]:
        with pytest.raises(ValueError, match="model setup differs"):
            T.require_model_choices(cfg)
    assert not {*T.EQ_VISC_TRAIN, *T.MOMENTUM_TRAIN} & {s.constraint.name for s in LATLON_DYNAMICS_TRAINABLE}
    start = json.loads((T.REPO / "scripts/cluster/ocean_wb/energy_start_ema.jsonl").read_text())
    for k in ("params", "ema_params"):
        TrainableOceanParams.from_values(start[k], LATLON_DYNAMICS_TRAINABLE)


def test_trainer_vertical_momentum_term_is_the_advective_form():
    """-w du/dz of a uniform velocity is zero whatever w does; the flux form is not.  The trainer's
    scheme name must select the first one in the baroclinic tendency."""
    import ast, inspect
    from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as pe
    from legoesm.ocean.vertical import upwind_advective_vertical_momentum_advection as adv
    u, h = jnp.full((1, 3), 0.7), jnp.asarray([[10.0, 20.0, 30.0]])
    w = jnp.asarray([[0.0, 1e-4, -2e-4, 0.0]])
    np.testing.assert_allclose(adv(u, w, h, face_active=jnp.ones((1, 3))), 0.0, atol=1e-18)
    pick = [n for n in ast.walk(ast.parse(inspect.getsource(pe))) if isinstance(n, ast.IfExp)
            and getattr(n.body, "id", "") == "_upwind_advective_vertical_momentum_advection"]
    assert [ast.unparse(n.test) for n in pick] == ["_mom_adv == 'vector_invariant'"]
    assert T.MOMENTUM_TRAIN["vertical_momentum_scheme"] == "upwind_perturbation"
    assert T.MOMENTUM_TRAIN["momentum_advection"] == "vector_invariant"


def test_trainer_step_filters_the_currents_once_with_the_config_it_was_given():
    """The inner step mixes tracer in the narrow rows itself; the filter of the currents is outside
    it, as in ``model.step``, and must see the traced config."""
    from types import SimpleNamespace as NS
    calls = []
    class Model:
        config = NS(polar_filter=NS(use_polar_filter=True), freeze_floor=False)
        def _step_impl(self, s, dt, *, freshwater, surface_forcing, config):
            calls.append(("step", config)); return s + 1
        def _apply_polar_filter(self, s, dt, *, grid=None, config=None):
            calls.append(("filter", config)); return s * 10
    assert T.make_step(Model(), 1800.0)(1, "trained") == 20
    assert calls == [("step", "trained"), ("filter", "trained")]


def test_saved_state_of_another_model_setup_is_refused(tmp_path):
    """The raw numbers in a checkpoint are positions between the parameter limits."""
    import inspect
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    cfg = _trainer_config()
    now, p = T.model_setup(cfg), TrainableOceanParams.from_defaults(LATLON_DYNAMICS_TRAINABLE)
    assert json.loads(json.dumps(now)) == now
    T.save_checkpoint(tmp_path / "now.pkl", 7, p, p, (), {"model_setup": now})
    assert T.load_checkpoint(tmp_path / "now.pkl", now)["epoch"] == 7
    for name, meta in (("before_the_record", {}),
                       ("other_term", {"model_setup": T.model_setup(cfg.replace_flat(vertical_momentum_scheme="centered_full"))}),
                       ("explicit_redi", {"model_setup": T.model_setup(cfg.replace_flat(gm_redi=cfg.gm_redi._replace(implicit_K33=False)))}),
                       ("old_limit", {"model_setup": {**now, "limits": {**now["limits"], "A_h": [1.0, 2.0]}}})):
        T.save_checkpoint(tmp_path / name, 7, p, p, (), meta)
        with pytest.raises(ValueError, match="model setup"):
            T.load_checkpoint(tmp_path / name, now)
    src = inspect.getsource(T.main)
    assert src.count('"model_setup": setup') == 2 and 'training.get("model_setup") != setup' in src


def test_trainer_convection_switch_spares_weakly_stable_water():
    """Next to no convective mixing where the water is stable by N2 = 1e-6 s-2, nearly full mixing
    where it is as weakly unstable: needs the adiabatic stability and the sharper switch."""
    from legoesm.ocean.eos import wright_eos
    from legoesm.ocean.physics.convection.config import EnhancedDiffusionConfig
    from legoesm.ocean.physics.convection.enhanced_diffusion import convective_K_A_flag
    temp = jnp.asarray([[15.005, 15.0], [14.995, 15.0]])     # columns: warm on top, cold on top
    salt, p_cell = jnp.full((2, 2), 35.0), jnp.asarray([[5.0e4, 1.5e5]] * 2)
    _, _, active = convective_K_A_flag(
        wright_eos(temp, salt, p_cell), jnp.asarray([10.0, 10.0]), jnp.ones(2),
        EnhancedDiffusionConfig()._replace(**T.CONV_TRAIN), T=temp, S=salt, p_cell=p_cell)
    stable, unstable = np.asarray(active)[:, 0]
    assert stable < 1e-3 and unstable > 1.0 - 1e-3, (stable, unstable)


def test_resume_history_round_trips_the_last_row(tmp_path):
    """--resume-history restarts from the last row's physical values exactly."""
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    row = {"A_h": 150759.05, "B_h": 2.4386e9, "C_smag_lap": 0.0983, "K_h": 1180.24, "A_v": 3.7077e-4,
           "K_v": 8.6403e-5, "bottom_drag_r": 3.4737e-3, "bottom_drag_bg_velocity": 0.051359}
    p = TrainableOceanParams.from_values(row, LATLON_DYNAMICS_TRAINABLE)
    for k, v in p.as_dict().items():
        assert abs(float(v) / row[k] - 1.0) < 1e-10, k
    a = T.parse_args(["--store", str(tmp_path), "--out", str(tmp_path), "--forcing", "bulk",
                      "--resume-history", str(tmp_path / "h.jsonl")])
    assert a.resume_history == tmp_path / "h.jsonl"


def test_checkpoint_resume_reproduces_an_uninterrupted_run(tmp_path):
    """Two epochs straight == one epoch, checkpoint, reload, one more epoch (same Adam
    schedule, sample order and EMA), to round-off."""
    import equinox as eqx
    import jax
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams

    p0 = TrainableOceanParams.from_defaults(LATLON_DYNAMICS_TRAINABLE)
    samples = [jnp.linspace(-1.0, 1.0, p0.raw.size) * (k + 1) for k in range(3)]
    vg = jax.jit(jax.value_and_grad(lambda p, x: jnp.sum((p.raw - x) ** 2 * jnp.arange(1, x.size + 1))))
    opt = create_optimizer(TrainingConfig(lr=1e-2, warmup_steps=2, total_steps=6, optimizer="adam",
                                          grad_clip_norm=1.0))
    meta = {"total_steps": 6}
    pa, ea, oa = T.run_epochs(vg, p0, p0, opt, opt.init(p0), samples, range(2), 0, 0.99)

    def save(ep, loss, p, e, o):
        T.save_checkpoint(tmp_path / "ck.pkl", ep, p, e, o, meta)
    T.run_epochs(vg, p0, p0, opt, opt.init(p0), samples, range(1), 0, 0.99, on_epoch=save)
    ck = T.load_checkpoint(tmp_path / "ck.pkl", None)
    p1 = eqx.tree_at(lambda q: q.raw, p0, jnp.asarray(ck["raw"]))
    e1 = eqx.tree_at(lambda q: q.raw, p0, jnp.asarray(ck["ema_raw"]))
    pb, eb, ob = T.run_epochs(vg, p1, e1, opt, jax.tree.map(jnp.asarray, ck["opt_state"]), samples,
                             range(ck["epoch"] + 1, 2), 0, 0.99)
    np.testing.assert_allclose(np.asarray(pb.raw), np.asarray(pa.raw), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(eb.raw), np.asarray(ea.raw), rtol=0, atol=1e-14)
    assert not np.allclose(np.asarray(pa.raw), np.asarray(p0.raw))   # it trained
    for left, right in zip(jax.tree.leaves((pa.raw, ea.raw, oa)),
                           jax.tree.leaves((pb.raw, eb.raw, ob))):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def test_restart_schedule_keeps_adam_moments_and_resets_the_lr_clock():
    import jax
    import optax
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    p = TrainableOceanParams.from_defaults(LATLON_DYNAMICS_TRAINABLE)
    opt = create_optimizer(TrainingConfig(lr=1e-2, warmup_steps=2, total_steps=4, optimizer="adam",
                                          grad_clip_norm=1.0))
    st = opt.init(p)
    for _ in range(4):
        g = jax.tree.map(jnp.ones_like, p)
        _, st = opt.update(g, st, p)
    sched = lambda s: [x for x in jax.tree.leaves(s, is_leaf=lambda x: isinstance(x, optax.ScaleByScheduleState))
                       if isinstance(x, optax.ScaleByScheduleState)]
    adam = lambda s: [x for x in jax.tree.leaves(s, is_leaf=lambda x: isinstance(x, optax.ScaleByAdamState))
                      if isinstance(x, optax.ScaleByAdamState)]
    assert sched(st) and int(sched(st)[0].count) == 4
    r = T.restart_schedule(st)
    assert int(sched(r)[0].count) == 0
    np.testing.assert_array_equal(np.asarray(adam(r)[0].mu.raw), np.asarray(adam(st)[0].mu.raw))
    assert int(adam(r)[0].count) == 4


def _fields(rng, shape=(4, 6)):
    return {k: jnp.asarray(rng.standard_normal(shape)) for k in O.FIELDS}


def test_energy_score_known_value_and_needs_two_members():
    """Two members at distance 1 and 3 from the truth, 2 apart: (1+3)/2 - (2+2)/(2*2*1) = 1."""
    from legoesm.ml.loss import energy_score
    got = energy_score(jnp.asarray([1.0, 3.0]), jnp.asarray([[0.0, 2.0], [2.0, 0.0]]))
    np.testing.assert_allclose(float(got), 1.0, rtol=1e-14)
    with pytest.raises(ValueError):
        energy_score(jnp.asarray([1.0]), jnp.asarray([[0.0]]))


def test_energy_loss_matches_numpy_per_column():
    """Per column: vector = the five std-normalised fields (levels weighted by w normalised over
    the column), distance = sqrt(mean over FIELDS); columns averaged with the sea-level weight."""
    rng = np.random.default_rng(0)
    shp = {"T": (4, 6, 3), "S": (4, 6, 3), "u": (4, 7, 3), "v": (5, 6, 3), "eta": (4, 6)}
    mk = lambda: {k: jnp.asarray(rng.standard_normal(shp[k])) for k in O.FIELDS}
    ens, t = [mk() for _ in range(3)], mk()
    w = {k: jnp.asarray(rng.uniform(0.1, 1.0, shp[k])) for k in O.FIELDS}
    w["T"] = w["T"].at[1, 2].set(0.0)   # a column with no scored T level
    std = {k: 0.5 + i for i, k in enumerate(O.FIELDS)}

    def vec(f):
        out = []
        for k in O.FIELDS:
            x, wk = np.asarray(f[k])[:4, :6] / std[k], np.asarray(w[k])[:4, :6]
            if k == "eta":
                out.append(x[..., None] * (wk[..., None] > 0))
            else:
                tot = wk.sum(-1, keepdims=True)
                out.append(x * np.sqrt(np.where(tot > 0, wk / np.where(tot > 0, tot, 1.0), 0.0)))
        return np.concatenate(out, -1) / np.sqrt(len(O.FIELDS))
    V, y = [vec(m) for m in ens], vec(t)
    d = lambda p, q: np.sqrt(((p - q) ** 2).sum(-1))
    es = np.mean([d(v, y) for v in V], 0) - sum(d(a, b) for a in V for b in V) / (2 * 3 * 2)
    we = np.asarray(w["eta"])
    np.testing.assert_allclose(float(O.energy_loss(ens, t, w, std, demean_eta=False)),
                               (we * es).sum() / we.sum(), rtol=1e-12)


def test_energy_loss_sees_cross_field_correlation_that_per_field_crps_cannot():
    """Truth has T = S in every column.  Two ensembles with IDENTICAL per-field marginals:
    one keeps T = S, the other has T = -S.  The per-field CRPS cannot tell them apart; the
    energy score ranks the correctly correlated one clearly better (expected 0.357 vs 0.436)."""
    from legoesm.ml.loss import almost_fair_crps
    rng = np.random.default_rng(6)
    n, m = (60, 60), 8
    zero = jnp.zeros(n)
    f = lambda a, b: {"T": jnp.asarray(a), "S": jnp.asarray(b), "u": zero, "v": zero, "eta": zero}
    z = rng.standard_normal(n)
    zs = [rng.standard_normal(n) for _ in range(m)]
    t, good, bad = f(z, z), [f(q, q) for q in zs], [f(q, -q) for q in zs]
    w = {k: jnp.ones(n) for k in O.FIELDS}
    std = {k: 1.0 for k in O.FIELDS}
    eg, eb = (float(O.energy_loss(e, t, w, std, demean_eta=False)) for e in (good, bad))
    assert abs(eg - 0.357) < 0.02 and abs(eb - 0.436) < 0.02, (eg, eb)
    crps = lambda e: float(sum(jnp.mean(almost_fair_crps(jnp.stack([q[k] for q in e]), t[k], alpha=1.0))
                               for k in ("T", "S")))
    assert abs(crps(good) / crps(bad) - 1.0) < 0.02, (crps(good), crps(bad))


def test_energy_loss_rewards_a_calibrated_spread():
    """Truth drawn from N(0,1): an ensemble with spread 1 beats one with spread 0 (proper score)."""
    rng = np.random.default_rng(2)
    t = {k: jnp.asarray(rng.standard_normal((60, 60))) for k in O.FIELDS}
    w = {k: jnp.ones((60, 60)) for k in O.FIELDS}
    std = {k: 1.0 for k in O.FIELDS}
    spread = lambda s: [{k: jnp.asarray(s * rng.standard_normal((60, 60))) for k in O.FIELDS}
                        for _ in range(8)]
    assert float(O.energy_loss(spread(1.0), t, w, std)) < float(O.energy_loss(spread(0.0), t, w, std))


def test_energy_loss_gradient_finite_with_identical_members_and_a_perfect_member():
    """sqrt has an unbounded slope at 0: identical members (pair distance 0) and a member equal
    to the truth (observation distance 0) must still give a finite gradient, non-zero overall."""
    import jax
    rng = np.random.default_rng(7)
    t, other = _fields(rng), _fields(rng)
    w = {k: jnp.ones((4, 6)) for k in O.FIELDS}
    std = {k: 1.0 for k in O.FIELDS}
    g = jax.grad(lambda a, b: O.energy_loss([a, a, b], t, w, std), argnums=(0, 1))(t, other)
    leaves = [np.asarray(v) for d in g for v in d.values()]
    assert all(np.isfinite(v).all() for v in leaves) and any(np.abs(v).max() > 0 for v in leaves)


def test_window_stats_match_numpy():
    rng = np.random.default_rng(3)
    days = [_fields(rng) for _ in range(5)]
    s1 = {k: sum(d[k] for d in days) for k in O.FIELDS}
    s2 = {k: sum(d[k] ** 2 for d in days) for k in O.FIELDS}
    m, v = O.window_stats(s1, s2, 5)
    x = np.stack([np.asarray(d["S"]) for d in days])
    np.testing.assert_allclose(np.asarray(m["S"]), x.mean(0), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(v["S"]), x.var(0), rtol=1e-10, atol=1e-14)


def test_curriculum_days_schedule():
    st = [(2, 3), (5, 2), (10, 1)]
    assert [O.curriculum_days(e, st) for e in range(6)] == [2, 2, 2, 5, 5, 10]
    with pytest.raises(ValueError):
        O.curriculum_days(6, st)


def test_curriculum_and_stat_flags_parse(tmp_path):
    a = T.parse_args(["--store", str(tmp_path), "--out", str(tmp_path), "--forcing", "bulk",
                      "--curriculum", "2:4,5:4", "--stat-epochs", "3", "--stat-window-days", "20",
                      "--stat-spinup-days", "40", "--stat-members", "4", "--stat-ic-noise-K", "1e-3"])
    assert a.curriculum == "2:4,5:4" and a.stat_epochs == 3 and a.stat_window_days == 20
    assert a.stat_spinup_days == 40 and a.stat_members == 4
    base = ["--store", str(tmp_path), "--out", str(tmp_path), "--forcing", "bulk"]
    for bad in (["--crps-alpha", "0.9"], ["--stat-epochs", "1", "--stat-members", "1"]):
        with pytest.raises(SystemExit):   # CRPS is gone; the energy score needs member pairs
            T.parse_args(base + bad)


def test_run_epochs_takes_per_epoch_samples_and_resumes_exactly(tmp_path):
    """A per-epoch sample provider (curriculum) still resumes exactly from a checkpoint."""
    import equinox as eqx
    import jax
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    p0 = TrainableOceanParams.from_defaults(LATLON_DYNAMICS_TRAINABLE)
    n = p0.raw.size
    sets = {d: [jnp.linspace(-1.0, 1.0, n) * (k + 1) * d for k in range(3)] for d in (1, 2)}
    prov = lambda ep: sets[O.curriculum_days(ep, [(1, 1), (2, 2)])]
    vg = jax.jit(jax.value_and_grad(lambda p, x: jnp.sum((p.raw - x) ** 2)))
    opt = create_optimizer(TrainingConfig(lr=1e-2, warmup_steps=2, total_steps=9, optimizer="adam",
                                          grad_clip_norm=1.0))
    pa, _, _ = T.run_epochs(vg, p0, p0, opt, opt.init(p0), prov, range(3), 0, 0.99)
    T.run_epochs(vg, p0, p0, opt, opt.init(p0), prov, range(2), 0, 0.99,
                 on_epoch=lambda ep, l, p, e, o: T.save_checkpoint(tmp_path / "c.pkl", ep, p, e, o, {}))
    ck = T.load_checkpoint(tmp_path / "c.pkl", None)
    p1 = eqx.tree_at(lambda q: q.raw, p0, jnp.asarray(ck["raw"]))
    e1 = eqx.tree_at(lambda q: q.raw, p0, jnp.asarray(ck["ema_raw"]))
    pb, _, _ = T.run_epochs(vg, p1, e1, opt, jax.tree.map(jnp.asarray, ck["opt_state"]), prov,
                            range(ck["epoch"] + 1, 3), 0, 0.99)
    np.testing.assert_allclose(np.asarray(pb.raw), np.asarray(pa.raw), rtol=0, atol=1e-14)


def test_zonal_log_spectra_find_the_wavenumber_and_ignore_dry_rows():
    lon = np.arange(O.NLON)
    f = jnp.asarray(np.cos(2 * np.pi * 7 * lon / O.NLON)[None].repeat(O.NLAT, 0))
    w = jnp.ones((O.NLAT, O.NLON)).at[0].set(0.0)
    sp, rw = O.zonal_power(f, w)
    assert int(np.argmax(np.asarray(sp[5]))) == 6 and float(rw[0]) == 0.0 and float(sp[0].max()) == 0.0


def test_spectra_energy_gradient_bounded_where_model_power_vanishes():
    """A model field with no small-scale power at all: the spectra term's gradient stays finite
    and modest (the data-based log floor), not ~1/p."""
    import jax
    rng = np.random.default_rng(5)
    t = {k: jnp.asarray(rng.standard_normal((O.NLAT, O.NLON))) for k in O.FIELDS}
    w = {k: jnp.ones((O.NLAT, O.NLON)) for k in O.FIELDS}
    flat = {k: jnp.zeros((O.NLAT, O.NLON)) + 1e-9 * jnp.cos(jnp.arange(O.NLON) * 0.1)[None] for k in O.FIELDS}
    g = jax.grad(lambda m: O.spectra_energy_loss([m, m], t, w))(flat)
    assert all(np.isfinite(np.asarray(v)).all() and float(jnp.abs(v).max()) < 1e3 for v in g.values())


def test_spectra_energy_loss_zero_for_identical_and_positive_for_shifted_scale():
    rng = np.random.default_rng(4)
    t = {k: jnp.asarray(rng.standard_normal((O.NLAT, O.NLON))) for k in O.FIELDS}
    w = {k: jnp.ones((O.NLAT, O.NLON)) for k in O.FIELDS}
    assert abs(float(O.spectra_energy_loss([t, t], t, w))) < 1e-12
    big = {k: 3.0 * v for k, v in t.items()}
    assert float(O.spectra_energy_loss([big, big], t, w)) > 0.9   # log10(9) ~ 0.95 per wavenumber


def test_scan_days_matches_scan_including_a_single_day():
    import jax
    import jax.numpy as jnp

    def f(c, x):
        return c * 2.0 + x["a"], {"y": c + x["a"]}
    for n in (1, 3):
        xs = {"a": jnp.arange(n, dtype=jnp.float64) + 1.0}
        got, want = T.scan_days(f, jnp.float64(0.5), xs), jax.lax.scan(f, jnp.float64(0.5), xs)
        assert jax.tree.all(jax.tree.map(lambda g, w: g.shape == w.shape and bool(jnp.allclose(g, w)), got, want))
    c, y = T.scan_days(lambda c, x: (c + x, None), jnp.float64(0.0), jnp.ones(1))
    assert y is None and float(c) == 1.0


def test_wall_timing_preserves_adam_ema_and_logs_only_when_enabled(monkeypatch, capsys):
    import jax
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    p = TrainableOceanParams.from_defaults(LATLON_DYNAMICS_TRAINABLE)
    samples = [jnp.arange(p.raw.size)+k for k in (1,2)]
    vg = jax.jit(jax.value_and_grad(lambda p,x: jnp.sum((p.raw-x)**2)))
    opt = create_optimizer(TrainingConfig(lr=.01,warmup_steps=1,total_steps=4,optimizer='adam'))
    monkeypatch.delenv('OWB_WALL_TIMING', raising=False)
    plain = T.run_epochs(vg,p,p,opt,opt.init(p),samples,range(1),0,.99)
    assert capsys.readouterr().out == ''
    monkeypatch.setenv('OWB_WALL_TIMING','1')
    logged = T.run_epochs(vg,p,p,opt,opt.init(p),samples,range(1),0,.99)
    events = [json.loads(line[5:]) for line in capsys.readouterr().out.splitlines()]
    assert [e['phase'] for e in events] == ['training_gradient','adam','apply_updates','ema']*2
    assert all(e['elapsed_s'] > 0 and e['end_unix_ns'] >= e['start_unix_ns'] for e in events)
    for a,b in zip(jax.tree.leaves(plain),jax.tree.leaves(logged)):
        np.testing.assert_array_equal(a,b)


def test_mae_mean_calls_once_per_sample_and_preserves_every_bit():
    fields = O.FIELDS
    samples = [0, 1, 2]
    calls = []
    def lead(p, x):
        calls.append(x)
        return {k: np.array([-0.0, [1e16, 1., -1e16][x], x + .125 + i], np.float64)
                for i, k in enumerate(fields)}
    wall = lambda phase, fn, **metadata: fn()
    old = {k: np.mean([np.asarray(lead(None, x)[k]) for x in samples], axis=0) for k in fields}
    assert len(calls) == len(fields) * len(samples)
    calls.clear()
    new = T.sample_mean_lead_mae(lead, None, samples, fields, wall, "test")
    assert calls == samples  # FAILS with the historical field-outer comprehension.
    for k in fields:
        assert old[k].dtype == new[k].dtype
        assert old[k].tobytes() == new[k].tobytes()


def test_gate_sample_coverage_default_and_opt_in():
    from types import SimpleNamespace
    calls = []
    def vg(p, x):
        calls.append(("grad", x))
        return 2.0, SimpleNamespace(raw=np.array([.5, -2.0]))
    def forward(p, x):
        calls.append(("forward", x))
        return 2.0, True
    wall = lambda phase, fn, **metadata: fn()
    samples = list(range(16))
    full = list(T.startup_gate_samples(vg, forward, None, samples, ["a", "b"], 0, wall, samples))
    assert calls == [("grad", x) for x in samples]
    assert all(r[3] is None and r[2] == {"a": .5, "b": -2.0} for r in full)
    calls.clear()
    fast = list(T.startup_gate_samples(vg, forward, None, samples, ["a", "b"], 1, wall, samples))
    assert calls == [("grad", 0)] + [("forward", x) for x in samples[1:]]
    assert fast[0][2] == full[0][2]
    assert all(r[2] is None and r[3] is None for r in fast[1:])
    for count in (-1, 17):
        with pytest.raises(ValueError):
            list(T.startup_gate_samples(vg, forward, None, samples, ["a", "b"], count, wall, samples))


def test_opt_in_gate_rejects_bad_remaining_date_and_bad_first_gradient():
    from types import SimpleNamespace
    from legoesm.training.inert_params import assert_no_inert_over
    wall = lambda phase, fn, **metadata: fn()
    vg = lambda p, x: (1., SimpleNamespace(raw=np.array([1.])))
    # Planted failure in the forward reduction must reject this remaining date.
    forward = lambda p, x: (1., False)
    rows = list(T.startup_gate_samples(vg, forward, None, [0, 1], ["a"], 1, wall, [0, 1]))
    assert rows[0][3] is None and "non-finite" in rows[1][3]
    rows = list(T.startup_gate_samples(vg, lambda p,x: (np.inf, True), None,
                                     [0, 1], ["a"], 1, wall, [0, 1]))
    assert rows[1][3] is not None
    badvg = lambda p, x: (1., SimpleNamespace(raw=np.array([np.nan])))
    assert list(T.startup_gate_samples(badvg, forward, None, [0], ["a"], 1, wall, [0]))[0][3]
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        assert_no_inert_over([{"a": 0.}])


def test_gate_cli_default_and_bounds(monkeypatch):
    monkeypatch.delenv("OWB_SAMPLE_DATES", raising=False)
    argv = ["--store", "s", "--out", "o", "--forcing", "bulk", "--n-samples", "16"]
    assert T.parse_args(argv).gate_grad_samples == 0
    assert T.parse_args(argv + ["--gate-grad-samples", "1"]).gate_grad_samples == 1
    for n in (-1, 17):
        with pytest.raises(SystemExit):
            T.parse_args(argv + ["--gate-grad-samples", str(n)])
    monkeypatch.setenv("OWB_SAMPLE_DATES", "2000-01-01,2001-01-01")
    with pytest.raises(SystemExit):
        T.parse_args(argv + ["--gate-grad-samples", "3"])


def test_forward_gate_detects_day5_failure_even_with_finite_day6_and_loss():
    from types import SimpleNamespace
    import jax
    toy = SimpleNamespace(set_state_fields=lambda state, ic: state,
                          state_fields=lambda state: {k: state for k in O.FIELDS},
                          l1_loss=lambda fields, target, weights, std: jnp.array(2.))
    x = {"ic": None, "std": {}, "tgt": jnp.arange(6), "w": jnp.ones(6)}
    forcing = jnp.array([1., 2., 3., 4., jnp.nan, 6.])
    # Each step deliberately replaces the state: final state is finite again.
    checked = lambda f: T.forward_finite_loss(lambda state,cfg,frc: frc, jnp.array(0.), None, x, f, toy)
    for fn in (checked, jax.jit(checked)):
        loss, finite = fn(forcing)
        assert float(loss) == 2. and not bool(finite)
        loss, finite = fn(forcing.at[4].set(5.))
        assert float(loss) == 2. and bool(finite)


def test_forward_gate_matches_actual_loss_closure_with_and_without_tbptt():
    """Execute main's actual closures on a small differentiable recurrence.

    This checks the production wiring rather than reimplementing its loss in
    a test; a different forcing, IC, or scored forward pass cannot hide here.
    """
    import ast
    import inspect
    from types import SimpleNamespace
    import jax
    main_ast = ast.parse(inspect.getsource(T.main)).body[0]
    nodes = [n for n in main_ast.body if isinstance(n, ast.FunctionDef)
             and n.name in ("truncate", "loss_fn", "forward_check")]
    assert {n.name for n in nodes} == {"truncate", "loss_fn", "forward_check"}
    for tbptt in (0, 2):
        env = dict(vars(T))
        toy = SimpleNamespace(set_state_fields=lambda state, ic: ic,
                              state_fields=lambda state: {"T": state},
                              l1_loss=lambda fields, target, weights, std:
                                  (fields["T"] - target["T"])**2 * weights["T"])
        env.update(a=SimpleNamespace(tbptt_days=tbptt), O=toy, state0=jnp.array(0.),
                   base_cfg=None, run_day=lambda state,cfg,frc: state*cfg + frc,
                   day_inputs=lambda x: x["frc"])
        import equinox as eqx
        class Params(eqx.Module):
            raw: jax.Array
            def to_latlon_config(self, base):
                return self.raw
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<actual main closures>", "exec"), env)
        x = dict(ic=jnp.array(2.), std={}, tgt={"T":jnp.arange(6.)/4},
                 w={"T":jnp.arange(6.)+1}, frc=jnp.arange(6.)/8)
        p = Params(jnp.array(.5))
        loss, grad = jax.jit(jax.value_and_grad(env["loss_fn"]))(p, x)
        checked = env["forward_check"](p, x)
        assert np.asarray(loss).tobytes() == np.asarray(checked[0]).tobytes()
        assert bool(checked[1]) and np.isfinite(float(grad.raw)) and float(grad.raw) != 0.
        changed = env["forward_check"](p, dict(x, frc=x["frc"] + .25))
        assert np.asarray(loss).tobytes() != np.asarray(changed[0]).tobytes()


def test_energy_losses_propagate_a_nan_member_instead_of_scoring_it_zero():
    """A blown-up (NaN) member must give a NaN score, never a perfect 0 (plain safe_sqrt maps NaN to 0)."""
    rng = np.random.default_rng(5)
    shp = {"T": (4, 6, 3), "S": (4, 6, 3), "u": (4, 7, 3), "v": (5, 6, 3), "eta": (4, 6)}
    mk = lambda: {k: jnp.asarray(rng.standard_normal(shp[k])) for k in O.FIELDS}
    nan = {k: jnp.full(shp[k], jnp.nan) for k in O.FIELDS}
    w = {k: jnp.ones(shp[k]) for k in O.FIELDS}
    std = {k: 1.0 for k in O.FIELDS}
    assert np.isnan(float(O.energy_loss([nan, nan], mk(), w, std)))
    assert np.isnan(float(O.energy_loss([mk(), nan], mk(), w, std)))
    t = {k: jnp.asarray(rng.standard_normal((O.NLAT, O.NLON))) for k in O.FIELDS}
    wn = {k: jnp.ones((O.NLAT, O.NLON)) for k in O.FIELDS}
    bad = {k: jnp.full((O.NLAT, O.NLON), jnp.nan) for k in O.FIELDS}
    assert np.isnan(float(O.spectra_energy_loss([bad, bad], t, wn)))


def test_from_values_refuses_a_value_outside_its_range_instead_of_clamping():
    """A history saved under older bounds must not load silently as the clamped edge value."""
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    row = {s.constraint.name: s.default for s in LATLON_DYNAMICS_TRAINABLE}
    TrainableOceanParams.from_values(row, LATLON_DYNAMICS_TRAINABLE)
    with pytest.raises(ValueError, match="A_h=4999"):
        TrainableOceanParams.from_values(dict(row, A_h=4999.0), LATLON_DYNAMICS_TRAINABLE)


def _checked_toy(bad_draws, extra):
    """Quadratic loss of 8 parameters; the returned gradient carries ``extra`` on the first ``bad_draws`` draws."""
    import jax
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
    T_params = lambda raw: TrainableOceanParams(raw=raw, specs=tuple(LATLON_DYNAMICS_TRAINABLE))
    p = T_params(jnp.zeros(8))
    g0 = jnp.asarray([5e-3, 5e-8, -2e-4, 3e-3, -1.5e-3, 5e-4, 4e-3, -2e-3])
    # each noise draw has its own loss level, so comparing two different draws cannot agree
    loss = lambda q, x: 1.0 + 1e-3 * (x["key"][1] % 97) + g0 @ q.raw + 0.05 * q.raw @ q.raw
    keys = []

    def vg(q, x):
        keys.append(tuple(np.asarray(x["key"])))
        g = g0 + 0.1 * q.raw + (jnp.asarray(extra) if len(keys) <= bad_draws else 0.0)
        return (loss(q, x), {"finite": {}}), T_params(g)
    return p, g0, loss, vg, keys, {"key": jax.random.PRNGKey(3)}


@pytest.mark.parametrize("extra", [
    [0, 0, 0, -2.1, -19.9, 7.9, 0, 0],               # an exploded adjoint
    [0, 0, 0, 0, 0, 5e-4, 0, 0],                     # only the weakest mixing parameter, twice too large
    [np.nan] * 8])
def test_checked_gradient_redraws_the_noise_until_a_finite_difference_agrees(extra):
    p, g0, loss, vg, keys, x = _checked_toy(1, extra)
    (l0, _), g = T.checked_gradient(vg, loss, p, x)
    np.testing.assert_array_equal(np.asarray(g.raw), np.asarray(g0))
    assert len(keys) == 2 and keys[0] != keys[1] and keys[0] == tuple(np.asarray(x["key"]))
    assert float(l0) == float(loss(p, {"key": jnp.asarray(keys[1], jnp.uint32)}))


def test_checked_gradient_accepts_a_correct_gradient_at_once():
    p, g0, loss, vg, keys, x = _checked_toy(0, [0] * 8)
    _, g = T.checked_gradient(vg, loss, p, x)
    np.testing.assert_array_equal(np.asarray(g.raw), np.asarray(g0))
    assert len(keys) == 1


def test_checked_gradient_step_is_short_enough_for_a_bending_loss():
    p, _, loss, vg, keys, x = _checked_toy(0, [0] * 8)
    # exact at the point, but the slope changes 1e-5 away: a step of 1e-4 would reject it
    bent = lambda q, x: loss(q, x) + 0.01 * jnp.maximum(jnp.max(jnp.abs(q.raw)) - 1e-5, 0.0)
    assert T.checked_gradient(vg, bent, p, x)[1] is not None
    assert len(keys) == 1


def test_checked_gradient_stops_on_a_day_that_is_not_finite():
    """Also when the draw would be refused: a finite loss does not show a broken unscored field."""
    p, _, loss, vg, keys, x = _checked_toy(99, [1.0] * 8)

    def broken(q, y):
        (l, _), g = vg(q, y)
        return (l, {"finite": {"['memory']": np.array([True, False])}}), g
    with pytest.raises(SystemExit, match="memory"):
        T.checked_gradient(broken, loss, p, x)
    assert len(keys) == 1


def test_no_update_from_a_sample_without_a_confirmed_gradient():
    import optax
    p, _, loss, vg, keys, x = _checked_toy(99, [1.0] * 8)
    assert T.checked_gradient(vg, loss, p, x)[1] is None
    assert len(keys) == T.GRADIENT_CHECK["draws"] == len(set(keys))
    opt = optax.adam(0.05)
    seen = []
    good, none = type(p)(raw=jnp.ones(8), specs=p.specs), None
    step = lambda grads: T.run_epochs(lambda a, b: (1.0, grads[b["i"]]), p, p, opt, opt.init(p),
                                      [{"i": 0}, {"i": 1}], range(1), 0, 0.99,
                                      on_epoch=lambda ep, mean, *r: seen.append(mean))[0]
    both, one = step([good, none]), T.run_epochs(lambda a, b: (1.0, good), p, p, opt, opt.init(p), [x],
                                                 range(1), 0, 0.99)[0]
    assert seen == [1.0]                              # the skipped sample's loss is still reported
    np.testing.assert_array_equal(np.asarray(both.raw), np.asarray(one.raw))    # one update, not two
    with pytest.raises(SystemExit, match="no sample gave a confirmed gradient"):
        step([none, none])
    # start-up: a sample without a confirmed gradient is left out, its first update skipped; all four refused: stop
    gate = lambda refused: T.energy_access_gate(
        lambda a, b: ((1.0, {"finite": {}}), none if b["i"] in refused else good), p,
        [{"i": i, "key": x["key"]} for i in range(4)], list("abcdefgh"), 35, 0)
    first_up = int(np.random.default_rng(36).permutation(4)[0])
    first, maxima = gate({first_up})
    assert maxima == dict.fromkeys("abcdefgh", 1.0) and first[1]["i"] == first_up and first[-1][1] is None
    with pytest.raises(SystemExit, match="no sample gave a gradient that a finite difference confirms"):
        gate({0, 1, 2, 3})


def test_energy_access_gate_all_samples_nonzero_and_first_update_cache():
    import jax
    from types import SimpleNamespace
    p = SimpleNamespace(raw=jnp.arange(8., dtype=jnp.float64))
    samples = [dict(key=jax.random.PRNGKey(j), index=j) for j in range(4)]
    calls = []
    def vg(params, x):
        calls.append(x['index'])
        return ((jnp.array(1.), {'terms': {k:jnp.array(1.) for k in T.STAT_TERMS},
                                 'finite': {'T.data': jnp.ones((4,10), dtype=bool)}}),
                SimpleNamespace(raw=jnp.arange(1.,9.)))
    first, maxima = T.energy_access_gate(vg, p, samples, list('abcdefgh'), 35, 0)
    order = np.random.default_rng(36).permutation(4).tolist()
    assert calls == order and maxima == dict(zip('abcdefgh', range(1,9)))
    cache = [first]
    result = T.energy_cached_gradient(cache, vg, p, samples[order[0]])
    assert result is first[-1] and not cache and calls == order
    T.energy_cached_gradient(cache, vg, p, samples[order[1]])
    assert calls == order + [order[1]]
    # Planted different key: reuse must fail even for the same sample object.
    samples[order[0]]['key'] = jax.random.PRNGKey(999)
    with pytest.raises(ValueError, match='does not match'):
        T.energy_cached_gradient([first], vg, p, samples[order[0]])


@pytest.mark.parametrize('bad', ['zero', 'nan_gradient', 'nan_loss', 'bad_day'])
def test_energy_access_gate_refuses_poison_or_inert_knob(bad):
    import jax
    from types import SimpleNamespace
    p = SimpleNamespace(raw=jnp.ones(8))
    samples = [dict(key=jax.random.PRNGKey(j), index=j) for j in range(4)]
    def vg(params, x):
        g = jnp.ones(8)
        if bad == 'zero':
            g = g.at[3].set(0.)  # a nonzero baseline knob, then planted inert on ALL samples
        if bad == 'nan_gradient' and x['index'] == 2:
            g = g.at[3].set(jnp.nan)
        finite = jnp.ones((4,10), dtype=bool)
        if bad == 'bad_day' and x['index'] == 2:
            finite = finite.at[1,4].set(False)  # day 5 fails, last day stays finite
        loss = jnp.nan if bad == 'nan_loss' and x['index'] == 2 else jnp.array(1.)
        return (loss, {'finite': {'T.data': finite}}), SimpleNamespace(raw=g)
    expected = 'identically-zero gradient:.*d' if bad == 'zero' else 'statistical GATE FAILED'
    with pytest.raises((ValueError, SystemExit), match=expected):
        T.energy_access_gate(vg, p, samples, list('abcdefgh'), 35, 0)


def test_energy_manifest_binds_both_date_lists_and_geometry(tmp_path):
    dates = [str(d) for d in np.arange(np.datetime64('2018-01-01'), np.datetime64('2018-02-02'))]
    sources = []
    for tag in ('eval5a','eval5b'):
        folder = tmp_path / tag; folder.mkdir()
        p = folder / 'eval.json'
        p.write_text(json.dumps({'per_date':[{'date':d} for d in dates]}))
        (folder / 'geometry').write_bytes(b'actual geometry')
        sources.append(dict(name=tag, path=str(p), sha256=T.energy_digest(p.read_bytes()),
                            geometry_sha256={'geometry':T.energy_digest(b'actual geometry')}))
    path = tmp_path/'manifest.json'
    manifest = dict(dates=dates,sources=sources)
    path.write_text(json.dumps(manifest))
    assert T.energy_manifest(path)['dates'] == dates
    p.write_text(json.dumps({'per_date':[{'date':d} for d in reversed(dates)]}))
    with pytest.raises(ValueError, match='digest changed'):
        T.energy_manifest(path)
    sources[-1]['sha256'] = T.energy_digest(p.read_bytes())
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='dates differ'):
        T.energy_manifest(path)
    p.write_text(json.dumps({'per_date':[{'date':d} for d in dates]}))
    sources[-1]['sha256'] = T.energy_digest(p.read_bytes())
    path.write_text(json.dumps(manifest))
    (folder/'geometry').write_bytes(b'changed actual geometry')
    with pytest.raises(ValueError, match='geometry artifact digest changed'):
        T.energy_manifest(path)


def test_scoring_version_may_differ_from_the_training_only_in_script_and_tests(tmp_path):
    import subprocess
    def git(*args):
        return subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
                              check=True, capture_output=True, text=True).stdout.strip()
    def commit(name, text):
        path = tmp_path / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
        git('add', name); git('commit', '-q', '-m', name)
        return {'commit': git('rev-parse', 'HEAD'), 'dirty': 0}
    git('init', '-q')
    script = 'scripts/run/train_ocean_wb_physics.py'
    first = commit(script, 'a')
    commit(script, 'b')
    allowed = commit('tests/ml/test_x.py', 'x')
    assert T.same_model_source(first, first, tmp_path) and T.same_model_source(first, allowed, tmp_path)
    assert not T.same_model_source(first, dict(allowed, dirty=1), tmp_path)
    changed_model = commit('packages/ocean/model.py', 'm')
    assert not T.same_model_source(first, changed_model, tmp_path)


def test_energy_eval_keeps_nan_dates_and_transient_unscored_failure(tmp_path):
    scales = dict(mean=2.,var=4.,spec=8.)
    protocol = dict(dates=['a','b'],scales=scales,geometry='mesh',start_values={'A_h':120000.})
    def deterministic(p,x):
        return jnp.ones(6), {'T.data': jnp.ones(6,dtype=bool)}
    def statistical(p,x):
        finite = jnp.ones((4,10),dtype=bool)
        if x == 1:
            finite = finite.at[2,4].set(False)
        return dict(mean=jnp.array(2.),var=jnp.array(4.),spec=jnp.array(8.)), {'memory.data':finite}
    before = T.energy_evaluate(None,[0,1],['a','b'],deterministic,statistical,
                               lambda j,d:j,scales,protocol,tmp_path)
    assert len(before['per_date']) == 2 and before['energy_mean'] == 1.
    assert before['no_blowup'] is False
    candidate = T.energy_evaluate(None,[0,1],['a','b'],deterministic,statistical,
                                  lambda j,d:j,scales,protocol,tmp_path,before)
    assert candidate['no_blowup_verdict'] == 'REFUTE' and candidate['joint_verdict'] == 'REFUTE'
    def nan_stat(p,x):
        terms, finite = statistical(p,x)
        if x == 1: terms['mean'] = jnp.nan
        return terms,finite
    result = T.energy_evaluate(None,[0,1],['a','b'],deterministic,nan_stat,
                               lambda j,d:j,scales,protocol,tmp_path,before)
    assert np.isnan(result['energy_mean']) and len(result['per_date']) == 2
    assert result['per_date'][1]['status'] == 'COMPLETE'
    assert np.isnan(json.loads((tmp_path/'energy_eval.json').read_text())['per_date'][1]['energy_terms']['mean'])
    for field in ('dates','scales','geometry','start_values'):
        with pytest.raises(ValueError, match='protocol differs'):
            T.energy_evaluate(None,[0,1],['a','b'],deterministic,statistical,
                              lambda j,d:j,scales,dict(protocol,**{field:'changed'}),tmp_path,before)


def test_energy_eval_partial_failure_remains_unmeasured(tmp_path):
    def deterministic(p,x):
        if x == 1: raise RuntimeError('planted missing date')
        return jnp.ones(6), {'T':jnp.ones(6,dtype=bool)}
    with pytest.raises(RuntimeError,match='planted'):
        T.energy_evaluate(None,[0,1],['a','b'],deterministic,
                          lambda p,x: ({k:1. for k in T.STAT_TERMS},{'T':jnp.ones((4,10),dtype=bool)}),
                          lambda j,d:j,{k:1. for k in T.STAT_TERMS},{},tmp_path)
    receipt=json.loads((tmp_path/'energy_eval.json').read_text())
    assert receipt['status']=='UNMEASURED'
    assert receipt['per_date'][0]['status']=='COMPLETE'
    assert receipt['per_date'][1]['status']=='UNMEASURED' and 'error' in receipt['per_date'][1]


def test_state_finiteness_catches_unscored_memory_at_full_path():
    from typing import NamedTuple
    class State(NamedTuple):
        T: object
        memory: object
    state = State(T=jnp.ones(2), memory={'old':jnp.array([1.,jnp.nan])})
    bits=T.state_finiteness(state)
    assert bool(bits['.T']) and not bool(bits[".memory['old']"])


def test_energy_eval_is_terminal_and_stat_gate_precedes_update():
    """Inspect the executed main branch, including its terminal return and gate cache."""
    import ast, inspect
    tree=ast.parse(inspect.getsource(T.main))
    branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                and ast.unparse(n.test)=='a.energy_eval_arm'
                and any(isinstance(c,ast.Call) and getattr(c.func,'id','')=='energy_evaluate'
                        for c in ast.walk(n)))
    assert isinstance(branch.body[-1],ast.Return)
    provider=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='samples_for')
    calls=[getattr(n.func,'id','') for n in ast.walk(provider) if isinstance(n,ast.Call)]
    assert 'energy_access_gate' in calls and 'energy_write_json' in calls
    body=inspect.getsource(T.main)
    assert body.index('per, gate = deterministic_gate()',body.index('if a.continue_checkpoint')) < body.index('hist_path =')
    assert 'training_vg if a.energy_stage2 else vg' in body
    assert 'energy_cached_gradient' in body
    assert 'energy_scales_sha256' in body and 'next_sample_order' in body


def test_energy_pilot_cli_requires_exact_registered_configuration(monkeypatch):
    base=['--store','s','--out','o','--forcing','bulk','--days','6','--epochs','0',
          '--stat-epochs','8','--lr','.05','--energy-stage2','--resume-history','h']
    assert T.parse_args(base).energy_stage2
    for extra in (['--stat-epochs','1'],['--stat-members','3'],['--n-samples','3'],['--stat-window-days','9'],
                  ['--gate-grad-samples','1'],['--lr','.01']):
        with pytest.raises(SystemExit): T.parse_args(base+extra)
    monkeypatch.setenv('OWB_GRAD_ONLY','1')
    with pytest.raises(SystemExit): T.parse_args(base)


@pytest.mark.parametrize('spinup', [0,2])
def test_actual_stat_closure_aux_keeps_loss_gradient_and_daily_member_checks(spinup):
    """Execute main's real scoring closure, with a tiny differentiable day operator."""
    import ast, inspect
    import jax
    import equinox as eqx
    from types import SimpleNamespace
    tree=ast.parse(inspect.getsource(T.main))
    nodes=[n for n in tree.body[0].body if isinstance(n,ast.FunctionDef)
           and n.name in ('stat_terms','stat_loss_fn','stat_loss_with_terms','day_inputs_n')]
    class Params(eqx.Module):
        raw: object
        def to_latlon_config(self,base): return self.raw[0]
    fields={k:jnp.arange(8.,dtype=jnp.float64).reshape(2,4,1)/10 for k in O.FIELDS}
    fields['eta']=fields['eta'][...,0]
    state=dict(fields,memory=jnp.array(1.))
    toy=SimpleNamespace(**{k:getattr(O,k) for k in ('FIELDS','stats_fields','window_stats',
                                                  'energy_loss','spectra_energy_loss')})
    toy.set_state_fields=lambda state,ic:dict(state,**ic)
    toy.state_fields=lambda state:{k:state[k] for k in O.FIELDS}
    a=SimpleNamespace(stat_spinup_days=spinup,stat_window_days=10,stat_members=4,
                      stat_ic_noise_K=0.001,forcing='none')
    def run_day(state,cfg,f):
        return {k:v+cfg if k!='memory' else v for k,v in state.items()}
    env=dict(vars(T),a=a,O=toy,base_cfg=None,state0=state,wet3=np.ones((2,4,1)),
             run_day=run_day,truncate=lambda c,k:c)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
                 '<actual stat closures>','exec'),env)
    x=dict(ic=fields,w={k:jnp.ones_like(v) for k,v in fields.items()},
           tmean={k:v+.2 for k,v in fields.items()},tvar={k:jnp.ones_like(v)*.02 for k,v in fields.items()},
           std={k:1. for k in O.FIELDS},scale={k:1. for k in T.STAT_TERMS},key=jax.random.PRNGKey(0))
    p=Params(jnp.array([.03]))
    loss,g=jax.jit(jax.value_and_grad(env['stat_loss_fn']))(p,x)
    (loss_aux,aux),g_aux=jax.jit(jax.value_and_grad(env['stat_loss_with_terms'],has_aux=True))(p,x)
    np.testing.assert_array_equal(np.asarray(loss),np.asarray(loss_aux))
    np.testing.assert_array_equal(np.asarray(g.raw),np.asarray(g_aux.raw))
    assert np.isfinite(np.asarray(g.raw)).all() and np.any(np.asarray(g.raw)!=0)
    assert aux['finite']["['memory']"].shape==(4,spinup+10)
    assert np.asarray(aux['finite']["['memory']"]).all()
    # The unscored memory goes bad only on day 5 then recovers; scores stay finite.
    def transient(state,cfg,f):
        result=run_day(state,cfg,f)
        result['memory']=jnp.where(jnp.abs(result['T'][0,0,0]-.15)<.01,jnp.nan,1.)
        return result
    env['run_day']=transient
    _,finite=env['stat_terms'](p,x,diagnostics=True)
    assert not np.asarray(finite["['memory']"]).all()
    assert np.asarray(finite["['memory']"])[:,-1].all()


def test_actual_epoch_callback_saves_full_energy_resume_metadata(tmp_path):
    import ast, inspect
    from types import SimpleNamespace
    tree=ast.parse(inspect.getsource(T.main))
    node=next(n for n in tree.body[0].body if isinstance(n,ast.FunctionDef) and n.name=='on_epoch')
    (tmp_path/'energy_scales.json').write_text('{"scales":{"mean":2,"var":4,"spec":8}}')
    p=SimpleNamespace(raw=jnp.arange(8.),as_dict=lambda:{'A_h':120000.})
    hist=tmp_path/'history.jsonl'
    env=dict(vars(T),a=SimpleNamespace(energy_stage2=True,out=tmp_path,seed=0),
             label='bulk',mae_table=lambda *a:{},epoch_terms=[dict(mean=2.,var=4.,spec=8.)]*4,
             hist_path=hist,latest={},ck_meta=dict(seed=0,normalizers={'T':2.},noise_recipe='fold_in'),
             stat_scale=dict(mean=2.,var=4.,spec=8.),energy_start={'A_h':120000.},
             first_epoch=35,end_epoch=36,samples=[None]*4)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<actual epoch callback>','exec'),env)
    env['on_epoch'](35,1.,p,p,dict(count=jnp.array(4),mu=jnp.arange(8.),nu=jnp.ones(8)))
    ck=T.load_checkpoint(tmp_path/'checkpoint.pkl', None)
    for key in ('raw','ema_raw','opt_state','epoch','stat_scale','sample_order',
                'next_sample_order','normalizers','noise_recipe','energy_start','energy_scales_sha256'):
        assert key in ck
    assert ck['sample_order']==np.random.default_rng(36).permutation(4).tolist()
    assert ck['next_sample_order']==np.random.default_rng(37).permutation(4).tolist()
    assert ck['opt_state']['count']==4 and ck['epoch']==35
    assert json.loads(hist.read_text())['stat_terms_mean']==dict(mean=2.,var=4.,spec=8.)
    assert ck['energy_scales_sha256']==T.energy_digest((tmp_path/'energy_scales.json').read_bytes())
    (tmp_path/'energy_scales.json').write_text('planted change')
    assert ck['energy_scales_sha256']!=T.energy_digest((tmp_path/'energy_scales.json').read_bytes())


@pytest.mark.parametrize("resumed", [False, True])
def test_actual_samples_closure_checks_the_start_once_and_never_on_resume(tmp_path, resumed):
    import ast, inspect
    from types import SimpleNamespace
    main = ast.parse(inspect.getsource(T.main)).body[0].body
    outer = ast.parse("def outer(stat_scale):\n    return samples_for").body[0]
    outer.body[:0] = [n for n in main if isinstance(n, ast.FunctionDef) and n.name == "samples_for"
                      or isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "statistical_gate_done"]
    assert len(outer.body) == 3
    calls, scales = [], dict(mean=2., var=4., spec=8.)

    def check(vg, params, samples, names, epoch, seed):
        calls.append((epoch, [int(x["key"][1]) for x in samples]))
        return "first update", {"A_h": 1.}
    env = dict(vars(T), energy_access_gate=check, build_stat_sample=lambda O, store, d, *a: {"date": d},
               scale_terms=lambda xs: scales, samples=[{"std": 1.}] * 4, dates=list("abcd"), cache={}, gate_cache=[],
               a=SimpleNamespace(curriculum=False, stat_epochs=8, energy_stage2=True, seed=0, out=tmp_path, store=None,
                                 stat_spinup_days=0, stat_window_days=10, forcing="none",
                                 resume_checkpoint="ck" if resumed else None),
               first_epoch=35, det_epochs=0, energy_start={"A_h": 3.}, energy_source={}, label="bulk",
               **dict.fromkeys(("O", "wet3", "um", "vm", "base", "place", "kn", "params", "stat_vg")))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[outer], type_ignores=[])), "<samples_for>", "exec"), env)
    samples_for = env["outer"](scales if resumed else None)
    keys = [[tuple(np.asarray(x["key"])) for x in samples_for(ep)] for ep in (36, 37)]
    assert keys[0] != keys[1] and samples_for(37)[0]["scale"]["var"] == 4.
    record = tmp_path / "energy_scales.json"
    if resumed:
        assert calls == [] and env["gate_cache"] == [] and not record.exists()
    else:
        assert len(calls) == 1 and env["gate_cache"] == ["first update"]
        assert json.loads(record.read_text())["scales"] == scales


def test_actual_energy_deterministic_eval_checks_unscored_memory_every_day():
    import ast, inspect
    import jax
    from types import SimpleNamespace
    tree=ast.parse(inspect.getsource(T.main))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='deterministic')
    state={'T':jnp.zeros((1,1,1)),'S':jnp.zeros((1,1,1)),'memory':jnp.array(0.)}
    toy=SimpleNamespace(set_state_fields=lambda s,ic:dict(s,**ic),
                        state_fields=lambda s:{k:s[k] for k in ('T','S')},
                        l1_loss=lambda f,t,w,std:jnp.sum(jnp.abs(f['T']-t['T'])))
    def run_day(s,cfg,f):
        return {'T':jnp.full((1,1,1),f),'S':jnp.full((1,1,1),2*f),
                'memory':jnp.where(f==5,jnp.nan,0.)}
    env=dict(vars(T),O=toy,state0=state,base_cfg=None,run_day=run_day,
             day_inputs=lambda x:jnp.arange(1.,7.), grid=SimpleNamespace(area=jnp.ones((1,1))),
             coastal=jnp.ones((1,1,1),dtype=bool))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<actual energy deterministic eval>','exec'),env)
    x={'ic':{k:state[k] for k in ('T','S')},
       'tgt':{'T':jnp.arange(1.,7.)[:,None,None,None],
              'S':2*jnp.arange(1.,7.)[:,None,None,None]},
       'w':{k:jnp.ones((6,1,1,1)) for k in ('T','S')},'std':{'T':1.}}
    # Config conversion is static for this instrument test.
    @jax.tree_util.register_static
    class Params:
        def to_latlon_config(self,cfg): return cfg
    losses,finite,tracers=env['deterministic'](Params(),x)
    np.testing.assert_array_equal(np.asarray(losses),np.zeros(6))
    np.testing.assert_array_equal(np.asarray(finite["['memory']"]),[True,True,True,True,False,True])
    for field in ('T','S'):
        for region in ('volume','surface','coastal_volume','coastal_surface'):
            np.testing.assert_array_equal(tracers[field][region]['mae'],np.zeros(6))
            np.testing.assert_array_equal(tracers[field][region]['weight'],np.ones(6))


def test_tracer_errors_use_thickness_area_and_fixed_coasts():
    p = {"T": jnp.array([[[1., 3.], [2., 4.]]])}
    p["S"] = -2 * p["T"]
    target = {k: jnp.zeros_like(v) for k, v in p.items()}
    weights = {k: jnp.array([[[1., 3.], [2., 6.]]]) for k in p}
    area = jnp.array([[1., 2.]])
    coast = jnp.array([[[False, False], [True, True]]])
    result = jax.jit(T.tracer_errors)(p, target, weights, area, coast)
    t = result['T']
    assert float(t['volume']['mae']) == pytest.approx(38 / 12)
    assert float(t['volume']['rmse']) == pytest.approx(np.sqrt(11))
    assert float(t['volume']['bias']) == pytest.approx(38 / 12)
    assert float(t['surface']['mae']) == pytest.approx(5 / 3)
    assert float(t['surface']['rmse']) == pytest.approx(np.sqrt(3))
    assert float(t['coastal_volume']['mae']) == pytest.approx(3.5)
    assert float(t['coastal_surface']['mae']) == 2.
    assert float(result['S']['volume']['bias']) == pytest.approx(-76 / 12)
    deeper = dict(p, T=p['T'].at[..., 1].set(100.))
    changed = T.tracer_errors(deeper, target, weights, area, coast)
    assert float(changed['T']['volume']['mae']) > float(t['volume']['mae'])
    assert float(changed['T']['surface']['mae']) == float(t['surface']['mae'])


def test_tracer_coasts_exclude_seafloor_steps_without_land():
    wet = jnp.ones((3, 5, 2), dtype=bool).at[1, 2, 1].set(False)
    land_mask = jnp.ones((3, 5))
    # The former closed-face mask selects these wet neighbours of a dry deep cell.
    old_closed_face = wet & ~jnp.roll(wet, 1, axis=1)
    assert bool(old_closed_face[1, 3, 1])
    assert not np.asarray(jax.jit(T.tracer_coastal_mask)(wet, land_mask)).any()


def test_tracer_coasts_follow_land_columns_with_periodic_longitude():
    land_mask = jnp.ones((4, 5)).at[1, 0].set(0.)
    wet = jnp.broadcast_to((land_mask > 0)[..., None], (4, 5, 2))
    wet = wet.at[1, 1, 1].set(False)
    expected = np.zeros((4, 5, 2), bool)
    expected[0, 0] = expected[2, 0] = expected[1, 4] = True
    expected[1, 1, 0] = True
    np.testing.assert_array_equal(T.tracer_coastal_mask(wet, land_mask), expected)
    # Land on the first row does not wrap across the pole to the final row.
    land_mask = jnp.ones((4, 5)).at[0, 2].set(0.)
    wet = jnp.broadcast_to((land_mask > 0)[..., None], (4, 5, 2))
    expected = np.zeros((4, 5, 2), bool)
    expected[0, 1] = expected[0, 3] = expected[1, 2] = True
    np.testing.assert_array_equal(T.tracer_coastal_mask(wet, land_mask), expected)


def test_tracer_errors_propagate_measured_nan_and_mark_empty_region():
    target = {k: jnp.zeros((1, 2, 2)) for k in ('T', 'S')}
    p = {k: jnp.ones((1, 2, 2)).at[0, 0, 0].set(jnp.nan) for k in target}
    weights = {k: jnp.ones((1, 2, 2)).at[0, 0, 0].set(0.) for k in target}
    area, coast = jnp.ones((1, 2)), jnp.zeros((1, 2, 2), dtype=bool)
    out = T.tracer_errors(p, target, weights, area, coast)
    assert float(out['T']['volume']['mae']) == 1.
    assert float(out['T']['surface']['mae']) == 1.
    assert np.isnan(float(out['T']['coastal_volume']['mae']))
    assert float(out['T']['coastal_volume']['weight']) == 0.
    weights['T'] = jnp.ones((1, 2, 2))
    assert np.isnan(float(T.tracer_errors(p, target, weights, area, coast)['T']['volume']['mae']))


def test_energy_eval_saves_tracers_without_changing_scores(tmp_path):
    diagnostics = {f: {region: {metric: jnp.full(6, value)
        for metric, value in dict(mae=2., rmse=3., bias=-1., weight=10.).items()}
        for region in ('volume', 'surface', 'coastal_volume', 'coastal_surface')}
        for f in ('T', 'S')}
    def deterministic(p, x):
        return jnp.ones(6), {'T': jnp.ones(6, dtype=bool)}, diagnostics
    result = T.energy_evaluate(None, [0], ['a'], deterministic,
        lambda p, x: ({k: 2. for k in T.STAT_TERMS}, {'T': jnp.ones(6, dtype=bool)}),
        lambda j, d: j, {k: 2. for k in T.STAT_TERMS}, {}, tmp_path)
    assert result['energy_mean'] == 1. and result['deterministic_mean'] == 1.
    saved = json.loads((tmp_path / 'energy_eval.json').read_text())
    assert saved['tracer_coastal_definition'] == T.TRACER_COASTAL_DEFINITION
    row = saved['per_date'][0]
    assert row['tracer_errors_daily']['T']['surface']['mae'] == [2.] * 6
