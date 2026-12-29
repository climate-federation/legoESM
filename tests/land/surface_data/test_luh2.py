"""Tests for the LUH2/LUH3 land-use source: yearly plant cover anchored at a base map, and the reader."""

from __future__ import annotations

import numpy as np
import pytest

from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5
from legoesm.land.surface_data.sources.luh2 import (
    LUH2Config,
    LUH2_STATE_NAMES,
    anchored_cover,
    luh2_land_kinds,
    read_luh2_states,
    split_base_map,
)

_IDX = {name: i for i, name in enumerate(CLM5_PFT_NAMES)}
RAIN, SHRUB, C3, C4, CROP, C4CROP, BARE = (_IDX[n] for n in (
    "broadleaf_evergreen_tropical", "broadleaf_deciduous_temperate_shrub", "c3_grass", "c4_grass", "crop_c3", "crop_c4", "bare_soil"))


def _base(nx=5, **cover):
    """One row of equal cells with the given plant cover (shares of the cell)."""
    base = np.zeros((N_PFT_CLM5, 1, nx))
    for name, share in cover.items():
        base[globals()[name]] = share
    return base


def _kinds(nx=5, **years):
    """Areas of the four kinds of land, one value a year, the same in all cells."""
    n = len(next(iter(years.values())))
    return {k: np.broadcast_to(np.asarray(years.get(k, [0.0] * n))[:, None, None], (n, 1, nx)).copy()
            for k in ("crops", "c4_crops", "managed_grass", "forest", "open")}


def test_the_base_map_comes_back_in_its_own_year():
    """Any base map with any land use: exact in the anchor year, constant land area, no negative cover."""
    rng = np.random.default_rng(3)
    base = rng.dirichlet(np.full(N_PFT_CLM5, 0.2), size=(12, 20)).transpose(2, 0, 1) * rng.uniform(0.1, 1.0, (12, 20))
    base[:, 0, 0], base[RAIN, 1, 1] = np.nan, np.nan                       # ocean, a gap in one type
    base[:, 3, 4], base[CROP, 3, 4] = 0.0, 0.7                             # nothing but crops
    shares = rng.dirichlet(np.full(4, 0.3), size=(3, 12, 20)) * 0.9
    shares[:, 5, 5] = np.nan                                               # land the land-use map does not have
    shares[1, 3, 4] = [0.0, 0.0, 0.0, 0.8]                                 # and says is open land
    kinds = dict(zip(("crops", "managed_grass", "forest", "open"), np.moveaxis(shares, -1, 0)))
    kinds["c4_crops"] = kinds["crops"] * rng.uniform(size=(3, 12, 20))
    cover, base = anchored_cover(kinds, base, anchor=1), np.nan_to_num(base)
    np.testing.assert_allclose(cover[1], base, atol=1e-13)
    np.testing.assert_allclose(cover.sum(axis=1), np.broadcast_to(base.sum(axis=0), (3, 12, 20)), atol=1e-13)
    assert cover.min() >= 0
    np.testing.assert_allclose(cover[:, :, 5, 5], np.broadcast_to(base[:, 5, 5], (3, N_PFT_CLM5)), atol=1e-13)
    assert np.abs(cover[0] - base).max() > 0.1


def test_land_use_moves_the_plants():
    base = _base(RAIN=0.45, SHRUB=0.05, C4=0.25, C3=0.05, CROP=0.2)
    kinds = _kinds(crops=[0.0, 0.2, 1.0, 0.1], managed_grass=[0.0, 0.3, 0.0, 0.3], forest=[1.0, 0.5, 0.0, 0.6], open=[0.0] * 4)
    before, now, all_crops, less_crops = anchored_cover(kinds, base, anchor=1)[:, :, 0, 2]
    np.testing.assert_allclose(before[[RAIN, SHRUB]], [0.9, 0.1], atol=1e-12)          # the plants of today's forest land
    np.testing.assert_allclose(now, base[:, 0, 2], atol=1e-14)
    np.testing.assert_allclose(all_crops[CROP], 1.0)
    np.testing.assert_allclose(less_crops[[RAIN, SHRUB, C4, C3, CROP]], [0.54, 0.06, 0.25, 0.05, 0.1], atol=1e-12)


def test_a_small_change_of_land_use_moves_little_land_where_the_maps_disagree():
    """The base map has 50 % shrubs where LUH2 has only crops, then a thousandth of forest, or of pasture."""
    base = np.concatenate([_base(4, SHRUB=0.5, CROP=0.5), _base(5, RAIN=1.0)], axis=-1)
    kinds = _kinds(9, crops=[1.0] * 4, forest=[0.0] * 4)
    for k in kinds:
        kinds[k][:, 0, 4:] = float(k == "forest")
    kinds["crops"][1:3, 0, 2], kinds["forest"][1, 0, 2], kinds["managed_grass"][2, 0, 2] = 0.999, 0.001, 0.001
    base[:, 0, 0], base[C4, 0, 0] = 0.0, 1.0                               # somewhere there is managed grass
    kinds["crops"][:, 0, 0], kinds["managed_grass"][:, 0, 0] = 0.0, 1.0
    cover = anchored_cover(kinds, base, anchor=0)[:, :, 0, 2]
    np.testing.assert_allclose(cover[3], cover[0], atol=1e-14)
    assert 0 < np.abs(cover[1] - cover[0]).sum() < 0.003 and 0 < np.abs(cover[2] - cover[0]).sum() < 0.003


def test_c4_crops_follow_the_land_use_and_the_base_map_in_its_year():
    base = _base(CROP=0.3, C4CROP=0.1, RAIN=0.6)
    kinds = _kinds(crops=[0.4, 0.4, 0.4], c4_crops=[0.0, 0.2, 0.3], forest=[0.6] * 3)
    cover = anchored_cover(kinds, base, anchor=1)[:, :, 0, 2]
    np.testing.assert_allclose(cover[:, C4CROP], [0.0, 0.1, 0.2], atol=1e-12)
    np.testing.assert_allclose(cover[:, CROP] + cover[:, C4CROP], 0.4, atol=1e-12)


def test_rangeland_clears_forest_and_leaves_the_savanna_its_trees():
    states = {s: np.zeros((2, 1, 2)) for s in LUH2_STATE_NAMES}
    states["secdf"][:, 0, 0], states["primn"][:, 0, 1] = [1.0, 0.4], [1.0, 0.4]
    states["range"][1] = 0.6
    kinds = luh2_land_kinds(states, forest_land=np.array([[1.0, 0.0]]))
    np.testing.assert_allclose(kinds["managed_grass"][1], [[0.6, 0.0]])
    np.testing.assert_allclose(kinds["open"][1], [[0.0, 1.0]])
    base = np.stack([_base(1, RAIN=1.0), _base(1, RAIN=0.3, C4=0.7)], axis=-1)[..., 0, :]
    base[RAIN, 0, 0], base[C4, 0, 0] = 0.4, 0.6                            # the present map, in the second year
    cover = anchored_cover(kinds, base, anchor=1)
    np.testing.assert_allclose(cover[:, RAIN, 0], [[1.0, 0.3], [0.4, 0.3]], atol=1e-12)


def test_land_without_natural_plants_today_takes_those_of_its_surroundings():
    base = _base(9, RAIN=0.8, SHRUB=0.2)
    base[:, 0, 4], base[CROP, 0, 4] = 0.0, 1.0
    kinds = _kinds(9, crops=[0.0, 0.0], forest=[1.0, 1.0])
    kinds["crops"][1, 0, 4], kinds["forest"][1, 0, 4] = 1.0, 0.0
    before = anchored_cover(kinds, base, anchor=1)[0]
    np.testing.assert_allclose(before[[RAIN, SHRUB, CROP], 0, 4], [0.8, 0.2, 0.0], atol=1e-12)
    # Across the date line as well, and from further away than the averaging reaches.
    far = np.zeros((N_PFT_CLM5, 1, 60))
    far[CROP] = 1.0
    far[:, 0, 59], far[RAIN, 0, 59] = 0.0, 1.0
    kinds = _kinds(60, crops=[0.0, 1.0], forest=[1.0, 0.0])
    kinds["crops"][1, 0, 59], kinds["forest"][1, 0, 59] = 0.0, 1.0
    np.testing.assert_allclose(anchored_cover(kinds, far, anchor=1)[0, RAIN], 1.0, atol=1e-12)


def test_the_parts_of_the_base_map_add_up_and_trees_go_to_forest_land_first():
    base = _base(1, RAIN=0.3, SHRUB=0.1, C4=0.4, CROP=0.1, BARE=0.1)
    kinds = {k: np.array([[v]]) for k, v in dict(crops=0.1, managed_grass=0.2, forest=0.42, open=0.28).items()}
    parts = {k: v[:, 0, 0] for k, v in split_base_map(base, kinds).items()}
    np.testing.assert_allclose(sum(parts.values()), base[:, 0, 0], atol=1e-15)
    np.testing.assert_allclose(parts["managed_grass"][C4], 0.2)
    np.testing.assert_allclose(parts["forest"][[RAIN, SHRUB, C4, BARE]], [0.3, 0.03, 0.06, 0.03], atol=1e-15)
    np.testing.assert_allclose(parts["open"][[RAIN, SHRUB, C4, BARE]], [0.0, 0.07, 0.14, 0.07], atol=1e-15)


# --------------------------------------------------------------------------
# Reader
# --------------------------------------------------------------------------
def _synthetic_luh2_dataset(nyear=3, ny=2, nx=2, year_base=850):
    xr = pytest.importorskip("xarray")
    time = np.arange(nyear, dtype=np.float64)          # years since year_base
    data = {
        s: (("time", "lat", "lon"), np.full((nyear, ny, nx), 1.0 / len(LUH2_STATE_NAMES)))
        for s in LUH2_STATE_NAMES
    }
    return xr.Dataset(
        data,
        coords={"time": time, "lat": np.linspace(-45, 45, ny), "lon": np.linspace(0, 270, nx)},
    )


def test_read_luh2_states_roundtrip():
    ds = _synthetic_luh2_dataset(nyear=3)
    out = read_luh2_states(dataset=ds, config=LUH2Config(year_base=850))
    assert out["years"].tolist() == [850, 851, 852]
    assert set(out["states"]) == set(LUH2_STATE_NAMES)
    assert out["states"]["primf"].shape == (3, 2, 2)


def test_read_luh2_year_window():
    ds = _synthetic_luh2_dataset(nyear=5)          # 850..854
    out = read_luh2_states(dataset=ds, years=(851, 853))
    assert out["years"].tolist() == [851, 852, 853]
    assert out["states"]["c3ann"].shape[0] == 3


def test_read_luh2_window_out_of_range_raises():
    ds = _synthetic_luh2_dataset(nyear=3)          # 850..852
    with pytest.raises(ValueError, match="no LUH2 years"):
        read_luh2_states(dataset=ds, years=(2000, 2010))


def test_read_luh2_missing_state_raises():
    ds = _synthetic_luh2_dataset(nyear=2).drop_vars("pastr")
    with pytest.raises(ValueError, match="missing required state"):
        read_luh2_states(dataset=ds)


def test_read_luh2_transposes_dims_by_name():
    """A file stored (time, lon, lat) is returned as (nyear, lat, lon), not mislabelled."""
    xr = pytest.importorskip("xarray")
    nlat, nlon = 2, 3
    # primf carries a distinctive per-cell pattern so a transpose bug is visible.
    primf = np.arange(nlat * nlon, dtype=np.float64).reshape(1, nlon, nlat)  # (time,lon,lat)
    data = {
        s: (("time", "lon", "lat"),
            primf if s == "primf" else np.zeros((1, nlon, nlat)))
        for s in LUH2_STATE_NAMES
    }
    ds = xr.Dataset(
        data,
        coords={"time": [0.0], "lat": np.linspace(-45, 45, nlat),
                "lon": np.linspace(0, 240, nlon)},
    )
    out = read_luh2_states(dataset=ds)
    assert out["states"]["primf"].shape == (1, nlat, nlon)          # lat, lon order
    # value at (lat=0, lon=1) must equal the source (lon=1, lat=0) entry.
    src = primf[0]                                                   # (lon, lat)
    np.testing.assert_allclose(out["states"]["primf"][0], src.T)


def test_read_luh2_nonmonotonic_time_window():
    """A non-monotonic time axis must not admit out-of-window years."""
    xr = pytest.importorskip("xarray")
    # calendar years 850, 853, 900, 852 (time offsets 0, 3, 50, 2).
    time = np.array([0.0, 3.0, 50.0, 2.0])
    data = {s: (("time", "lat", "lon"), np.full((4, 1, 1), 0.05)) for s in LUH2_STATE_NAMES}
    ds = xr.Dataset(data, coords={"time": time, "lat": [0.0], "lon": [0.0]})
    out = read_luh2_states(dataset=ds, years=(852, 853))
    assert sorted(out["years"].tolist()) == [852, 853]              # 900 excluded
    assert out["states"]["primf"].shape[0] == 2


def test_read_luh3_days_as_calendar_years():
    """LUH3 (CMIP7) counts days since 850 in years of 365 days."""
    ds = _synthetic_luh2_dataset(nyear=3).assign_coords(time=np.array([1150, 1151, 1174]) * 365.0)
    ds["time"].attrs.update(units="days since 0850-01-01 00:00:00", calendar="noleap")
    assert read_luh2_states(dataset=ds)["years"].tolist() == [2000, 2001, 2024]


def test_forest_is_cleared_and_regrows_in_the_same_cell():
    """Shares of six cells: only cleared, only regrown, both (young forest is enough), both (it is not), forest that changes hands, no forest."""
    from legoesm.land.surface_data.sources.luh2 import cleared_where_as_much_regrows
    changes = {"primf_to_c3ann": [.1, 0, .05, .10, 0, 0], "secdf_to_pastr": [.1, 0, .06, .02, 0, 0], "secdf_to_c4ann": [0, 0, .02, 0, 0, 0],
               "c3ann_to_secdf": [0, .2, .04, .05, 0, 0], "range_to_secdf": [0, 0, .02, .01, 0, 0],
               "primf_to_secdf": [0, 0, 0, 0, .3, 0], "secdn_to_c3ann": [0, 0, 0, 0, 0, .3], "c3ann_to_secdn": [0, 0, 0, 0, 0, .3]}
    got = cleared_where_as_much_regrows({k: np.array(v) for k, v in changes.items()}, young=3., old=20.)
    np.testing.assert_allclose(got, [0, 0, .06 * 3, .02 * 3 + .04 * 20, 0, 0], rtol=1e-12)
    # What the plant cover shows (the net loss) and this add up to all that is cleared.
    cleared = sum(np.array(v) for k, v in changes.items() if k in ("primf_to_c3ann", "secdf_to_pastr", "secdf_to_c4ann"))
    won = sum(np.array(v) for k, v in changes.items() if k in ("c3ann_to_secdf", "range_to_secdf"))
    area = cleared_where_as_much_regrows({k: np.array(v) for k, v in changes.items()}, young=1., old=1.)
    np.testing.assert_allclose(area + np.maximum(cleared - won, 0), cleared, rtol=1e-12)
