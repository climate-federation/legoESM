"""Direct tests for the GCB2026 baseline comparison maps: seasons, tapes, remap, totals."""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

from legoesm import constants

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "plot_gcb2026_baseline_maps", _ROOT / "scripts" / "plot" / "plot_gcb2026_baseline_maps.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

DST_LAT = np.arange(-89.0, 90.0, 2.0)
DST_LON = np.arange(1.0, 360.0, 2.0)


def _stamped(years):
    """(n_year, 12, 1, 1) monthly field whose value encodes year*100 + month."""
    return np.array([[[[y * 100.0 + m]] for m in range(1, 13)] for y in years])


def test_djf_takes_december_of_the_previous_year_inside_the_window():
    years = np.arange(2015, 2019)
    got = mod.season_mean(_stamped(years), years, "DJF", (2016, 2018))[0, 0]
    picks = [(2016, 12), (2017, 1), (2017, 2), (2017, 12), (2018, 1), (2018, 2)]
    w = np.array([mod.DAYS_IN_MONTH[m - 1] for _, m in picks])
    want = np.sum(w * np.array([y * 100.0 + m for y, m in picks])) / w.sum()
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_annual_mean_is_day_weighted_over_the_window():
    years = np.arange(2016, 2018)
    got = mod.season_mean(_stamped(years), years, "ANN", (2016, 2017))[0, 0]
    vals = np.array([[y * 100.0 + m for m in range(1, 13)] for y in years])
    np.testing.assert_allclose(got, np.sum(vals * mod.DAYS_IN_MONTH) / (2 * mod.DAYS_PER_YEAR), rtol=1e-14)
    with pytest.raises(ValueError, match="no complete DJF"):
        mod.season_mean(_stamped([2016]), np.array([2016]), "DJF", (2016, 2016))


def test_a_missing_window_year_raises_instead_of_shrinking_the_window():
    years = np.array([2016, 2018])
    with pytest.raises(ValueError, match=r"\[2017\]"):
        mod.season_mean(_stamped(years), years, "ANN", (2016, 2018))


def test_load_model_stacks_one_year_segments_and_skips_state_tapes(tmp_path):
    import xarray as xr

    lat, lon = np.array([-1.0, 1.0]), np.array([1.0, 3.0, 5.0])
    for y in (2017, 2016):
        d = tmp_path / f"seg{y}"
        d.mkdir()
        ds = xr.Dataset(
            {v: (("time", "lat", "lon"), np.full((12, 2, 3), y + k)) for k, v in
             enumerate(("GPP", "NBP", "reverted_carbon"))}
            | {"land_fraction": (("lat", "lon"), np.ones((2, 3)))},
            coords={"time": np.arange(12) * 30.0 + 15.0, "lat": lat, "lon": lon})
        ds.to_netcdf(d / f"lmip_biophys.monthly.{y}.nc")
        ds.to_netcdf(d / "lmip_biophys.monthly.nc")                 # combined copy: skipped
        ds.isel(time=slice(0, 1)).to_netcdf(d / f"lmip_biophys.monthly_state.{y}.nc")
    years, data, la, lo, lf = mod.load_model(tmp_path)
    assert list(years) == [2016, 2017]
    assert data["GPP"].shape == (2, 12, 2, 3)
    np.testing.assert_array_equal(data["NBP"][:, 0, 0, 0], [2017.0, 2018.0])


def test_remap_keeps_land_mean_on_coastal_cells_and_rolls_longitude():
    src_lat = np.arange(-89.5, 90.0, 1.0)
    src_lon = np.arange(-179.5, 180.0, 1.0)            # -180..180, model grid is 0..360
    f = np.where((src_lon >= 0) & (src_lon < 90), 3.0, 1.0)[None, :].repeat(src_lat.size, 0)
    f[:, 1::2] = np.nan                                 # every other column is "ocean"
    out = mod.remap_valid_mean(f, src_lat, src_lon, DST_LAT, DST_LON)
    inside = (DST_LON > 1) & (DST_LON < 89)
    np.testing.assert_allclose(out[:, inside], 3.0, rtol=1e-12)    # not diluted to 1.5
    np.testing.assert_allclose(out[:, (DST_LON > 91) & (DST_LON < 359)], 1.0, rtol=1e-12)


def test_regional_reference_is_nan_padded_not_zero_filled():
    src_lat = np.arange(-55.75, 84.0, 0.5)              # a TRENDY-style regional latitude band
    src_lon = np.arange(0.25, 360.0, 0.5)
    out = mod.remap_valid_mean(np.full((src_lat.size, src_lon.size), 2.0), src_lat, src_lon, DST_LAT, DST_LON)
    assert np.all(np.isnan(out[DST_LAT < -57]))
    np.testing.assert_allclose(out[(DST_LAT > -54) & (DST_LAT < 82)], 2.0, rtol=1e-12)


def test_total_excludes_antarctica_and_ignores_row_order():
    lat = np.arange(89.75, -90.0, -0.5)                 # descending, as in FLUXCOM
    lon = np.arange(-179.75, 180.0, 0.5)
    got = mod.total_pgc_yr(np.ones((lat.size, lon.size)), lat, lon)
    cap = 2 * np.pi * constants.R_earth**2 * (1 - np.sin(np.deg2rad(mod.LAT_MIN)))
    np.testing.assert_allclose(got, cap * mod.DAYS_PER_YEAR / 1e15, rtol=1e-10)
    half = mod.total_pgc_yr(np.ones((lat.size, lon.size)), lat, lon, np.full((lat.size, lon.size), 0.5))
    np.testing.assert_allclose(half, got / 2, rtol=1e-12)


def test_gaussian_and_pole_centred_grids_remap_a_constant_exactly():
    gauss = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(96)[0]))
    pole = np.linspace(-90.0, 90.0, 97)                 # CLM-style rows centred on the poles
    lon = np.arange(0.0, 360.0, 1.875)
    for lat in (gauss, pole):
        out = mod.remap_valid_mean(np.full((lat.size, lon.size), 4.0), lat, lon, DST_LAT, DST_LON)
        np.testing.assert_allclose(out, 4.0, rtol=1e-12)
    e = mod.lat_edges(pole)
    assert e[0] == -90.0 and e[-1] == 90.0 and np.all(np.diff(e) > 0)


def test_trendy_time_encodings_decode_to_calendar_months():
    y, m = mod.month_keys(np.arange(3912.0), "months since 1700-1-16 12:00:00", "365_day")
    assert (y[0], m[0], y[-1], m[-1]) == (1700, 1, 2025, 12)
    y, m = mod.month_keys(1700 + (np.arange(24) + 0.5) / 12, "years since AD 0-Jan-1st (double)", None)
    np.testing.assert_array_equal(m, np.tile(np.arange(1, 13), 2))
    np.testing.assert_array_equal(y, np.repeat([1700, 1701], 12))
    y, m = mod.month_keys(np.array([31.0, 59.0]), "days since 1700-12-31", "365_day")
    np.testing.assert_array_equal(m, [1, 2])


def test_geographic_axis_is_found_behind_integer_index_dims():
    import xarray as xr

    ds = xr.Dataset({"gpp": (("time", "lat", "lon"), np.zeros((1, 2, 3)))},
                    coords={"lat": [0, 1], "lon": [0, 1, 2],
                            "latitude": ("lat", [-45.0, 45.0]), "longitude": ("lon", [60.0, 180.0, 300.0])})
    np.testing.assert_array_equal(mod._axis(ds, "lat", "lat"), [-45.0, 45.0])
    assert mod._is_kg_m2_s("kg m$^{-2}$ s$^{-1}$") and not mod._is_kg_m2_s("g m-2 d-1")


def test_nonuniform_latitude_edges_are_midpoints_in_the_overlap():
    src_lat = np.array([-67.5, -22.5, 10.0, 30.0, 60.0, 85.0])    # midpoint edges -90,-45,-6.25,20,45,72.5,90
    vals = np.arange(1.0, 7.0)
    src_lon = np.arange(0.5, 360.0, 1.0)
    out = mod.remap_valid_mean(np.repeat(vals[:, None], src_lon.size, 1), src_lat, src_lon, DST_LAT, DST_LON)
    row = lambda c: out[int(np.flatnonzero(DST_LAT == c)[0])]
    np.testing.assert_allclose(row(19.0), 3.0, rtol=1e-12)            # [18, 20] inside (-6.25, 20]
    np.testing.assert_allclose(row(21.0), 4.0, rtol=1e-12)            # [20, 22] inside (20, 45]
    s = np.sin(np.deg2rad([-46.0, -45.0, -44.0]))
    want = (vals[0] * (s[1] - s[0]) + vals[1] * (s[2] - s[1])) / (s[2] - s[0])
    np.testing.assert_allclose(row(-45.0), want, rtol=1e-12)          # straddles the -45 edge


def test_partial_longitude_coverage_is_refused():
    with pytest.raises(ValueError, match="full circle"):
        mod.remap_valid_mean(np.ones((180, 10)), np.arange(-89.5, 90.0), np.arange(0.5, 10.0), DST_LAT, DST_LON)


def test_cardamom_month_index_decodes_from_its_long_name():
    import xarray as xr

    ds = xr.Dataset({"Time": ("time", [31.0, 59.0, 90.0],
                              {"units": "d", "long_name": "Monthly time step given in days since 01/01/2003"})},
                    coords={"time": ("time", np.array([1, 2, 3], np.int32))})
    y, m = mod.dataset_month_keys(ds)
    np.testing.assert_array_equal(m, [1, 2, 3])
    np.testing.assert_array_equal(y, [2003] * 3)


def _trendy_model(root, name, lat, lon, gpp_kg_m2_s, ancil=None):
    """One TRENDY-style model dir: <name>/S3/<name>_S3_gpp.nc (2016-2017, months since 2016-1) + ancil files."""
    import xarray as xr

    d = root / name / "S3"
    d.mkdir(parents=True)
    xr.Dataset({"gpp": (("time", "lat", "lon"), np.broadcast_to(gpp_kg_m2_s, (24, lat.size, lon.size)).copy(),
                        {"units": "kg m-2 s-1"})},
               coords={"time": ("time", np.arange(24.0), {"units": "months since 2016-1-16"}),
                       "lat": lat, "lon": lon}).to_netcdf(d / f"{name}_S3_gpp.nc")
    for fname, ds in (ancil or {}).items():
        (root / name / "ancil").mkdir(exist_ok=True)
        ds.to_netcdf(root / name / "ancil" / fname)


def test_trendy_gpp_is_per_land_area_and_weighted_by_each_models_land_fraction(tmp_path):
    import xarray as xr

    lat, lon = np.arange(-89.0, 90.0, 2.0), np.arange(1.0, 360.0, 2.0)
    g = 1e-8                                                       # kg m-2 s-1
    ocean = np.where(lon[None, :] < 180.0, 0.75, 0.0) * np.ones((lat.size, 1))
    land = np.where(lon[None, :] < 180.0, 2.0, 1.0) * np.ones((lat.size, 1))   # per-land-area value
    _trendy_model(tmp_path, "OCF", lat, lon, g * land,
                  {"a_oceanCoverFrac.nc": xr.Dataset({"oceanCoverFrac": (("lat", "lon"), ocean)},
                                                     coords={"lat": lat, "lon": lon})})
    _trendy_model(tmp_path, "NONE", lat, lon, g * land)
    used, skipped = mod.load_trendy_gpp(tmp_path, tmp_path / "cache", (2016, 2017), lat, lon)
    assert not skipped and set(used) == {"OCF", "NONE"}
    area = mod.cell_area_m2(mod.lat_edges(lat), lon)
    keep = lat[:, None] >= mod.LAT_MIN
    per_day = g * mod.KG_M2_S_TO_G_M2_D * mod.DAYS_PER_YEAR / 1e15
    want = np.sum(np.where(keep, land * (1 - ocean) * area, 0.0)) * per_day
    np.testing.assert_allclose(used["OCF"][1], want, rtol=1e-10)
    assert used["OCF"][2].startswith("oceanCoverFrac")
    np.testing.assert_allclose(used["NONE"][1], np.sum(np.where(keep, land * area, 0.0)) * per_day, rtol=1e-10)
    assert used["NONE"][2].startswith("fallback")


def test_remap_with_land_fraction_is_the_mean_per_m2_of_source_land():
    src_lat, src_lon = np.arange(-89.5, 90.0, 1.0), np.arange(0.5, 360.0, 1.0)
    f = np.where(np.arange(src_lon.size) % 2 == 0, 4.0, 1.0)[None, :].repeat(src_lat.size, 0)
    lf = np.where(np.arange(src_lon.size) % 2 == 0, 0.25, 1.0)[None, :].repeat(src_lat.size, 0)
    out = mod.remap_valid_mean(f, src_lat, src_lon, DST_LAT, DST_LON, lf)
    np.testing.assert_allclose(out, (4.0 * 0.25 + 1.0 * 1.0) / 1.25, rtol=1e-12)   # not the area mean 2.5


def test_land_fraction_sources_scaling_window_and_unusable_files(tmp_path):
    import xarray as xr

    lat, lon = np.array([-30.0, 30.0]), np.array([90.0, 270.0])
    sup = np.ones((2, 2), bool)
    c = {"lat": lat, "lon": lon}
    d = tmp_path / "S"
    (d / "ancil").mkdir(parents=True)
    xr.Dataset({"sftlf": (("lat", "lon"), np.full((2, 2), 40.0))}, coords=c).to_netcdf(d / "ancil" / "s.nc")
    lf, src = mod.trendy_land_fraction(d, lat, lon, sup, (2016, 2023))
    np.testing.assert_allclose(lf, 0.4)
    assert src.startswith("sftlf")
    d = tmp_path / "T"
    (d / "ancil").mkdir(parents=True)
    ocf = np.stack([np.full((2, 2), 0.9), np.full((2, 2), 0.3)])          # 2015, 2016 records
    xr.Dataset({"oceanCoverFrac": (("time", "lat", "lon"), ocf)},
               coords=c | {"time": ("time", [0.0, 12.0], {"units": "months since 2015-1-16"})}
               ).to_netcdf(d / "ancil" / "o.nc")
    np.testing.assert_allclose(mod.trendy_land_fraction(d, lat, lon, sup, (2016, 2023))[0], 0.7)
    lf, src = mod.trendy_land_fraction(d, lat, lon, sup, (2030, 2031))
    np.testing.assert_allclose(lf, 0.4)                                      # all records, labelled
    assert "none in" in src
    d = tmp_path / "TN"
    (d / "ancil").mkdir(parents=True)
    rec = np.stack([np.full((2, 2), np.nan), np.full((2, 2), 0.6)])         # NaN record = no land
    xr.Dataset({"oceanCoverFrac": (("time", "lat", "lon"), rec)},
               coords=c | {"time": ("time", [12.0, 24.0], {"units": "months since 2015-1-16"})}
               ).to_netcdf(d / "ancil" / "o.nc")
    np.testing.assert_allclose(mod.trendy_land_fraction(d, lat, lon, sup, (2016, 2023))[0], 0.2)
    d = tmp_path / "TB"
    (d / "ancil").mkdir(parents=True)
    rec = np.stack([np.full((2, 2), 1.2), np.full((2, 2), -0.2)])           # averages to 0.5, still invalid
    xr.Dataset({"oceanCoverFrac": (("time", "lat", "lon"), rec)},
               coords=c | {"time": ("time", [12.0, 24.0], {"units": "months since 2015-1-16"})}
               ).to_netcdf(d / "ancil" / "o.nc")
    with pytest.raises(ValueError, match="spans"):
        mod.trendy_land_fraction(d, lat, lon, sup, (2016, 2023))
    d = tmp_path / "IBIS"
    (d / "ancil").mkdir(parents=True)
    xr.Dataset({"oceanCoverFrac": (("lat", "lon"), np.array([[1.0, np.nan], [np.nan, 1.0]]))},
               coords=c).to_netcdf(d / "ancil" / "o.nc")
    lf, src = mod.trendy_land_fraction(d, lat, lon, sup, (2016, 2023))
    assert src.startswith("fallback") and np.all(lf == 1.0)
    d = tmp_path / "BAD"
    (d / "ancil").mkdir(parents=True)
    xr.Dataset({"land_fraction": (("lat", "lon"), np.full((2, 2), 1.5))}, coords=c).to_netcdf(d / "ancil" / "b.nc")
    with pytest.raises(ValueError, match="spans"):
        mod.trendy_land_fraction(d, lat, lon, sup, (2016, 2023))


def test_gpp_panels_stay_sequential_and_nbp_stays_zero_centred(tmp_path, monkeypatch):
    """Small negative winter GPP (FLUXCOM-X) must not flip a GPP panel to a diverging scale."""
    seen = {}
    real = mod._panel

    def spy(ax, lon, lat, f, title, cmap, vmin, vmax, held=None):
        seen[title] = (cmap, vmin, vmax)
        return real(ax, lon, lat, f, title, cmap, vmin, vmax, held)

    monkeypatch.setattr(mod, "_panel", spy)
    lat, lon = np.array([-1.0, 1.0]), np.array([1.0, 3.0])
    gpp = np.array([[-0.2, 3.0], [5.0, 8.0]])
    nbp = np.array([[-0.1, 0.05], [0.2, -0.3]])
    mod._grid_figure([[("GPP", gpp, "abs", None), ("NBP", nbp, "signed", None)]],
                     lat, lon, str(tmp_path / "f.png"), "t", "gC m-2 d-1")
    cmap = seen["GPP"][0]
    assert cmap.name == "viridis" and seen["GPP"][1] == 0.0
    assert not np.allclose(cmap.get_under(), cmap(0.0))  # negatives are not drawn as zero
    cmap, lo, hi = seen["NBP"]
    assert cmap == "PuOr" and lo == -hi and hi > 0
