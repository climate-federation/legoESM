"""Known-answer tests for the AMIP validation suite's metric functions."""
import importlib.util
import pathlib

import numpy as np
import pytest

_P = pathlib.Path(__file__).resolve().parents[2] / "scripts/validate/amip_bias/amip_validation_suite.py"
_spec = importlib.util.spec_from_file_location("amip_validation_suite", _P)
avs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(avs)

LAT = np.linspace(-88.75, 88.75, 72)
LON = np.arange(144) * 2.5


def _field(seed=0):
    rng = np.random.default_rng(seed)
    return np.cos(np.deg2rad(LAT))[:, None] * 10 + rng.normal(size=(72, 144))


def test_wmean_is_cos_lat_weighted():
    f = np.broadcast_to(np.where(LAT > 0, 1.0, 0.0)[:, None], (72, 144))
    assert avs.wmean(f, LAT) == pytest.approx(0.5, abs=1e-12)
    polar = np.broadcast_to((np.abs(LAT) > 80).astype(float)[:, None], (72, 144))
    assert avs.wmean(polar, LAT) < (np.abs(LAT) > 80).mean()


def test_taylor_stats_identity_and_scaling():
    o = _field()
    r, sd, crmse = avs.taylor_stats(o, o, LAT)
    assert (r, sd, crmse) == pytest.approx((1.0, 1.0, 0.0), abs=1e-12)
    r, sd, crmse = avs.taylor_stats(2.0 * o + 5.0, o, LAT)
    assert r == pytest.approx(1.0, abs=1e-12)
    assert sd == pytest.approx(2.0, rel=1e-12)
    assert crmse == pytest.approx(1.0, rel=1e-12)
    # law of cosines that the Taylor diagram is built on
    m = _field(1)
    r, sd, crmse = avs.taylor_stats(m, o, LAT)
    assert crmse ** 2 == pytest.approx(1 + sd ** 2 - 2 * sd * r, rel=1e-10)


def test_bandpass_keeps_synoptic_removes_slow():
    t = np.arange(365.0)
    fast = np.sin(2 * np.pi * t / 4.0)
    slow = np.sin(2 * np.pi * t / 36.5)
    out = avs.bandpass_fft(fast + slow, 1.0, 2.0, 6.0)
    assert np.corrcoef(out, fast)[0, 1] > 0.99
    assert np.std(avs.bandpass_fft(slow, 1.0, 2.0, 6.0)) < 1e-10


def test_remove_harmonics_removes_annual_cycle_only():
    t = np.arange(365.0)
    annual = 20 * np.cos(2 * np.pi * t / 365.0)
    mjo = np.sin(2 * np.pi * t / 45.0)
    out = avs.remove_harmonics((annual + mjo + 240.0)[:, None], 3)[:, 0]
    assert np.max(np.abs(out - mjo)) < 0.05


@pytest.mark.parametrize("direction, expect_east", [(+1, True), (-1, False)])
def test_east_west_ratio_sign(direction, expect_east):
    t = np.arange(365.0)[:, None]
    x = np.deg2rad(LON)[None, :]
    # zonal wavenumber 1, 50-day period; phase k x - w t moves east for w > 0
    wave = np.cos(x - direction * 2 * np.pi * t / 50.0)
    ratio = avs.wk_east_west(wave)
    assert (ratio > 10) if expect_east else (ratio < 0.1)


def test_streamfunction_sign_and_zero_at_top():
    p = np.array([1000.0, 5000.0, 20000.0, 50000.0, 85000.0, 100000.0])
    v = np.ones((p.size, LAT.size))           # uniform northward wind
    psi = avs.streamfunction(v, LAT, p)
    assert np.all(psi[0] == 0.0)
    assert np.all(np.diff(psi[:, 36]) > 0)    # accumulates downward, positive (clockwise)
    # unordered levels give the same answer
    order = np.array([3, 0, 5, 1, 4, 2])
    psi2 = avs.streamfunction(v[order], LAT, p[order])
    np.testing.assert_allclose(psi2, psi[order], rtol=1e-12)


def test_ke_spectrum_single_harmonic_and_parseval():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from legoesm.grids import gaussian as gs
    grid = gs.create_gaussian_grid(21)
    zeta = np.zeros(grid.n_sh, complex)
    zeta[gs._sh_idx(5, 2)] = 1e-5
    delta = np.zeros(grid.n_sh, complex)
    delta[gs._sh_idx(8, 0)] = 1e-6
    n, er, ed, ratio = avs.ke_spectrum(grid, zeta, delta)
    assert np.argmax(er) == 5 and er[np.arange(n.size) != 5].max() == 0.0
    assert np.argmax(ed) == 8 and ed[np.arange(n.size) != 8].max() == 0.0
    assert ratio == pytest.approx(1.0, rel=1e-6)


def test_cli_rejects_unknown_section(tmp_path):
    with pytest.raises(SystemExit):
        avs.main(["--run", str(tmp_path), "--out", str(tmp_path / "o"), "--sections", "bogus"])


def test_olr_from_ttr_picks_the_physical_accumulation():
    daily = np.full((3, 4), -240.0 * 86400.0)
    olr, sec = avs.olr_from_ttr(daily)
    assert sec == 86400.0 and np.allclose(olr, 240.0)
    hourly = np.full((3, 4), -240.0 * 3600.0)
    assert avs.olr_from_ttr(hourly)[1] == 3600.0
    with pytest.raises(ValueError):
        avs.olr_from_ttr(np.full((2, 2), -5.0))


def test_ref_period_reads_the_file_time_stamps(tmp_path):
    (tmp_path / "rsut").mkdir()
    (tmp_path / "rsut" / "obs4MIPs_CERES-EBAF-4-2-1_Amon_rsut_mon_20000315000000-20250915000000.nc").touch()
    assert avs.ref_period(str(tmp_path), "rsut") == "2000-03 to 2025-09"
    (tmp_path / "pr").mkdir()
    for a, b in (("198301", "199912"), ("200001", "202409")):
        (tmp_path / "pr" / f"pr_x_{a}-{b}.nc").touch()
    assert avs.ref_period(str(tmp_path), "pr") == "1983-01 to 2024-09"
    assert avs.ref_period(str(tmp_path), "missing") == "period unknown"


def test_rnd_significant_digits_and_missing():
    assert avs.rnd(123456.0) == 123500.0
    assert avs.rnd(1.234567e-5) == 1.235e-5
    assert avs.rnd([1.0, np.nan, np.inf]) == [1.0, None, None]
    assert avs.rnd(np.ones((2, 3)) / 3.0) == [[0.3333] * 3] * 2


@pytest.fixture
def clean_arrays():
    avs.ARRAYS.update({"lines": {}, "sections": {}})
    avs.REFS.clear()
    yield
    avs.ARRAYS.update({"lines": {}, "sections": {}})
    avs.REFS.clear()


def test_record_keeps_model_and_reference_and_checks_shapes(clean_arrays):
    p = np.array([100000.0, 50000.0])
    m = {"DJF": np.ones((2, LAT.size))}
    avs.record("sections", "fig", "ta", "K", LAT, m, {"DJF": 2 * np.ones((2, LAT.size))}, "ERA5 1979", p=p)
    ent = avs.ARRAYS["sections"]["fig/ta"]
    assert ent["p_hPa"] == [1000.0, 500.0] and ent["ref"]["key"] == "fig/ta"
    assert np.array(avs.REFS["fig/ta"]["ref"]["DJF"]).shape == (2, LAT.size)
    assert avs.REFS["fig/ta"]["ref"]["DJF"][0][0] == 2.0 and ent["model"]["DJF"][0][0] == 1.0
    with pytest.raises(AssertionError):            # model on the wrong grid
        avs.record("sections", "fig", "bad", "K", LAT, {"DJF": np.ones((3, LAT.size))}, p=p)
    with pytest.raises(AssertionError):            # line with a section-shaped array
        avs.record("lines", "fig", "bad", "K", LAT, {"ANN": np.ones((2, LAT.size))})


def test_merge_refs_never_overwrites_a_different_reference():
    shared = {"a": {"x": 1}, "b": {"x": 2}}
    merged, conf = avs.merge_refs(shared, {"a": {"x": 1}, "b": {"x": 3}, "c": {"x": 4}})
    assert conf == ["b"] and merged["b"] == {"x": 2} and merged["c"] == {"x": 4} and merged["a"] == {"x": 1}


def test_write_arrays_shares_identical_references_and_keeps_conflicts_local(tmp_path, clean_arrays):
    import json
    p = np.array([100000.0])
    for run, val in (("r1", 2.0), ("r2", 2.0), ("r3", 5.0)):
        avs.ARRAYS.update({"lines": {}, "sections": {}})
        avs.REFS.clear()
        avs.record("sections", "fig", "ta", "K", LAT, {"ANN": np.ones((1, LAT.size))}, {"ANN": val * np.ones((1, LAT.size))}, "ERA5", p=p)
        (tmp_path / run).mkdir()
        avs.write_arrays(tmp_path / run, run)
    shared = json.load(open(tmp_path / avs.REF_FILE))["entries"]
    assert shared["fig/ta"]["ref"]["ANN"][0][0] == 2.0
    r2 = json.load(open(tmp_path / "r2" / "compare_arrays.json"))
    assert r2["sections"]["fig/ta"]["ref"]["file"] == "shared" and r2["local_refs"] == {}
    r3 = json.load(open(tmp_path / "r3" / "compare_arrays.json"))
    assert r3["sections"]["fig/ta"]["ref"]["file"] == "run"
    assert r3["local_refs"]["fig/ta"]["ref"]["ANN"][0][0] == 5.0


def test_ocean_zonal_mean_ignores_land_and_marks_all_land_rows():
    f = np.array([[[10.0, 20.0, 99.0], [1.0, 2.0, 3.0]]])        # (1, lat 2, lon 3)
    ocean = np.array([[True, True, False], [False, False, False]])
    z = avs.ocean_zonal_mean(f, ocean)
    assert z[0, 0] == pytest.approx(15.0) and np.isnan(z[0, 1])


def _ps_maps():
    """lat 3 x lon 10: row 0 all sea level; row 1 has 4 of 10 longitudes at 600 hPa; row 2 has 7 of 10."""
    ps = np.full((3, 10), 101000.0)
    ps[1, :4] = 60000.0
    ps[2, :7] = 60000.0
    return ps


def test_zonal_ground_mask_removes_exactly_the_below_ground_points():
    plev = np.array([100000.0, 85000.0, 60000.0, 50000.0])
    ps = _ps_maps()
    frac = avs.above_ground_fraction(ps, plev)
    assert frac.shape == (4, 3)
    np.testing.assert_allclose(frac[:, 0], 1.0)
    np.testing.assert_allclose(frac[:, 1], [0.6, 0.6, 1.0, 1.0])       # 600 hPa level = ps is above ground
    np.testing.assert_allclose(frac[:, 2], [0.3, 0.3, 1.0, 1.0])
    G = avs.zonal_ground_mask(plev, [ps])
    want = np.zeros((4, 3), bool)
    want[:2, 2] = True                                               # only row 2 has < half above ground
    np.testing.assert_array_equal(G, want)
    # a second map (ERA5) adds its own below-ground points: the union masks both
    ps2 = ps.copy()
    ps2[0, :6] = 90000.0
    want2 = want.copy()
    want2[0, 0] = True
    np.testing.assert_array_equal(avs.zonal_ground_mask(plev, [ps, ps2]), want2)
    with pytest.raises(ValueError):                                  # missing ps is not a below-ground point
        bad = ps.copy()
        bad[0, 0] = np.nan
        avs.zonal_ground_mask(plev, [bad])


def test_mask_leaves_statistics_elsewhere_unchanged():
    plev = np.array([100000.0, 85000.0, 60000.0, 50000.0])
    G = avs.zonal_ground_mask(plev, [_ps_maps()])
    rng = np.random.default_rng(1)
    d = rng.normal(size=(4, 3))
    f = avs.masked(d, G)
    assert np.isnan(f[G]).all() and np.array_equal(f[~G], d[~G])
    junk = d.copy()
    junk[G] = 1e6                                                    # extrapolated values below ground
    assert avs.masked_rmse(junk, G) == avs.masked_rmse(d, G) == float(np.sqrt(np.mean(d[~G] ** 2)))
    assert avs.masked(np.stack([d, d]), G).shape == (2, 4, 3)        # (month, plev, lat) broadcasts
    miss = d.copy()
    miss[0, 0] = np.nan                                              # missing data above ground is not skipped
    assert np.isnan(avs.masked_rmse(miss, G))
    assert avs.masked(None, G) is None


def test_record_stores_reference_sd(clean_arrays):
    p = np.array([100000.0, 50000.0])
    avs.record("sections", "fig", "ta", "K", LAT, {"DJF": np.ones((2, LAT.size))}, {"DJF": 2 * np.ones((2, LAT.size))},
               "ERA5 multi", p=p, ref_sd={"DJF": 0.5 * np.ones((2, LAT.size))})
    assert avs.REFS["fig/ta"]["ref_sd"]["DJF"][1][3] == 0.5


def test_mmm_stats_blank_where_any_member_missing_and_sample_sd():
    st = np.stack([np.full((2, 3), v) for v in (1.0, 3.0, 5.0)])
    st[1, 0, 2] = np.nan
    m, s = avs.mmm_stats(st)
    assert np.isnan(m[0, 2]) and np.isnan(s[0, 2])
    np.testing.assert_allclose(m[np.isfinite(m)], 3.0)
    np.testing.assert_allclose(s[np.isfinite(s)], 2.0)        # ddof=1, as cmip6_ensemble_bias


def test_set_text_names_differences_from_the_fixed_set():
    assert avs.set_text({"n": 3, "extra": [], "missing": []}) == "N = 3 CMIP6 models (the fixed set)"
    assert avs.set_text({"n": 3, "extra": ["X"], "missing": ["A", "B"]}) == "N = 3 CMIP6 models; extra: X; missing: A, B"


def test_cli_accepts_the_optional_mmm_section_only_by_name(tmp_path):
    assert "mmm" not in avs.SECTIONS and "mmm" in avs.OPTIONAL_SECTIONS
    with pytest.raises(SystemExit, match="unknown mmm part"):
        avs.main(["--run", str(tmp_path), "--out", str(tmp_path), "--sections", "mmm", "--mmm-parts", "global,bogus"])


def test_era5_zonal_binning_uses_the_shared_latitude_bins(tmp_path):
    xr = pytest.importorskip("xarray")
    elat = np.arange(90.0, -90.1, -1.0)                       # descending, as ERA5
    d = xr.Dataset({"t": (("time", "level", "lat", "lon"),
                          np.broadcast_to(elat[None, None, :, None], (2, 2, elat.size, 4)).copy())},
                   coords={"level": [500.0, 850.0], "lat": elat, "lon": np.arange(4) * 90.0})
    d.to_netcdf(tmp_path / "ta.nc")

    class R:
        lat = np.arange(-88.75, 90.0, 2.5)
    got = avs.era5_zonal_on_plev(R, tmp_path, "ta.nc", "t", 1.0, np.array([85000.0, 70000.0]))
    assert np.isnan(got[:, 1]).all()                           # 700 hPa not in the file
    np.testing.assert_allclose(got[0, 0], avs.cme.lat_bin_zonal(elat[::-1], elat[::-1], R.lat))
    band = (elat >= -90.0) & (elat < -87.5)                    # first model band, by hand
    w = np.cos(np.deg2rad(elat[band]))
    assert got[0, 0, 0] == pytest.approx((elat[band] * w).sum() / w.sum(), rel=1e-12)


def test_relative_rmse_uses_one_cell_set_and_area_weights():
    lat = np.array([-45.0, 45.0])
    ref = np.zeros((2, 3))
    lego = np.full((2, 3), 2.0)
    models = np.stack([np.full((2, 3), 1.0), np.full((2, 3), 3.0)])
    models[1, 0, 0] = np.nan                                   # one model lacks one cell: dropped for everyone
    lego[1, 2] = 10.0
    lr, mr = avs.relative_rmse(lego, ref, models, lat)
    want = np.sqrt((4.0 * 2 + 4.0 * 2 + 100.0) / 5.0)          # equal cos weights at +-45; 5 valid cells
    assert lr == pytest.approx(want, rel=1e-12)
    assert mr == pytest.approx([1.0, 3.0], rel=1e-12)


def test_gleckler_relative_error_known_answer():
    lat = np.array([-30.0, 30.0])
    ref = np.zeros((12, 2, 3))
    models = np.stack([np.full((12, 2, 3), v) for v in (1.0, 2.0, 4.0)])     # E = 1, 2, 4; median 2
    lego = np.full((12, 2, 3), 3.0)
    models[0, 5, 0, 0] = np.nan                                               # one (month, cell) dropped for everyone
    e, rel, rel_mod, med, frac = avs.gleckler_relative(lego, ref, models, lat)
    assert med == pytest.approx(2.0) and rel["legoESM"] == pytest.approx(0.5)
    assert rel_mod.tolist() == pytest.approx([-0.5, 0.0, 1.0])
    assert e["mean"] == pytest.approx(7.0 / 3.0) and e["median"] == pytest.approx(2.0)
    assert frac == pytest.approx(71.0 / 72.0)


def test_year_span_single_and_multi_year_tags():
    assert avs.year_span(1980) == (1980, 1980)
    assert avs.year_span("1979-1983") == (1979, 1983)


def _ref_args(tmp_path, *extra):
    return avs.build_parser().parse_args(["--run", "r", "--out", "o", "--era5-1979", str(tmp_path / "e79"),
                                          "--era5-years", str(tmp_path / "ey"), *extra])


def _psl_file(path, value_pa):
    xr = pytest.importorskip("xarray")
    path.parent.mkdir(parents=True, exist_ok=True)
    elat, elon = np.arange(90.0, -90.1, -1.0), np.arange(0.0, 360.0, 1.0)
    xr.Dataset({"msl": (("time", "lat", "lon"), np.full((12, elat.size, elon.size), value_pa))},
               coords={"time": np.arange(12), "lat": elat, "lon": elon}).to_netcdf(path)


def test_ref_year_moves_the_staged_era5_reference_and_its_label(tmp_path):
    """--ref-year 1980 reads <era5-years>/1980/psl_mon_1980.nc and labels it ERA5 1980; the default reads the
    1979 file as before; a variable not staged for 1980 is missing (no silent fall-back to 1979)."""
    _psl_file(tmp_path / "e79" / "psl_mon_1979.nc", 100000.0)
    _psl_file(tmp_path / "ey" / "1980" / "psl_mon_1980.nc", 101000.0)
    (tmp_path / "e79" / "z_mon_1979.nc").touch()                # exists for 1979 only

    class R:
        lat, lon = np.arange(-88.75, 90.0, 2.5), np.arange(144) * 2.5
    o, lab = avs.taylor_obs(R, _ref_args(tmp_path), "psl", None, "psl_mon_1979.nc", "msl", 0.01)
    assert lab == "ERA5 1979" and np.nanmean(o) == pytest.approx(1000.0)
    a80 = _ref_args(tmp_path, "--ref-year", "1980")
    o, lab = avs.taylor_obs(R, a80, "psl", None, "psl_mon_1979.nc", "msl", 0.01)
    assert lab == "ERA5 1980" and np.nanmean(o) == pytest.approx(1010.0)
    o, _ = avs.taylor_obs(R, a80, "zg500", 50000.0, "z_mon_1979.nc", "z", 1.0)
    assert o is None
    assert avs.era5_staged(_ref_args(tmp_path, "--ref-year", "1979-1983"), "ttr", "day") == \
        (f"{tmp_path / 'ey'}/1979-1983", "ttr_day_1979-1983.nc")
    with pytest.raises(SystemExit, match="ref-year"):
        avs.ref_tag(_ref_args(tmp_path, "--ref-year", "80"))


def test_ref_year_sets_the_climateeval_years(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(avs, "ref_clim", lambda *a, **k: seen.append(k) or np.zeros((2, 2)))

    class R:
        lat = np.array([-45.0, 45.0])
    for tag, want in (("1979", {"last_year": 1979}), ("1981", {"first_year": 1981, "last_year": 1981}),
                      ("1979-1983", {"first_year": 1979, "last_year": 1983})):
        seen.clear()
        a = _ref_args(tmp_path, "--ref-year", tag)
        avs.ref_clim_monthly_global("tas", R, "src", 1979, **avs.era5_years_kw(a))
        assert seen == [want] * 12, (tag, seen[:1])


def test_strict_ref_redirects_every_era5_1979_file_and_label(tmp_path):
    a = _ref_args(tmp_path, "--ref-year", "1979-1983", "--strict-ref")
    try:
        avs.set_strict(a)
        assert avs.remap_era5("/x", "ps_mon_1979.nc") == (f"{tmp_path / 'ey'}/1979-1983", "ps_mon_1979-1983.nc")
        assert avs.remap_era5("/x", "h130_100hPa_winters_1979-1999.nc") == ("/x", "h130_100hPa_winters_1979-1999.nc")
        assert avs.relabel_era5("legoESM, ERA5 1979 and ERA5 1979-1999") == "legoESM, ERA5 1979-1983 and ERA5 1979-1999"
        avs.set_strict(_ref_args(tmp_path))                      # default: off, nothing redirected
        assert avs.remap_era5("/x", "ps_mon_1979.nc") == ("/x", "ps_mon_1979.nc")
        assert avs.relabel_era5("ERA5 1979") == "ERA5 1979"
        with pytest.raises(SystemExit, match="strict-ref"):
            avs.set_strict(_ref_args(tmp_path, "--strict-ref"))
    finally:
        avs.ERA5_REMAP = None


def test_era5_flux_units_and_signs(tmp_path):
    xr = pytest.importorskip("xarray")
    d = tmp_path / "ey" / "1980"
    d.mkdir(parents=True)
    elat, elon = np.arange(90.0, -90.1, -1.0), np.arange(0.0, 360.0, 1.0)
    day = 86400.0
    for base, val in (("ttr", -240.0 * day), ("tisr", 340.0 * day), ("tsr", 240.0 * day), ("tp", 0.003),
                      ("e", -0.003), ("slhf", -80.0 * day)):
        name = "SI" if base == "tisr" else base.upper()            # cdo -t ecmwf names tisr SI
        xr.Dataset({name: (("time", "lat", "lon"), np.full((12, elat.size, elon.size), val))},
                   coords={"time": np.arange(12), "lat": elat, "lon": elon}).to_netcdf(d / f"{base}_mon_1980.nc")

    class R:
        lat, lon = np.arange(-88.75, 90.0, 2.5), np.arange(144) * 2.5
    a = _ref_args(tmp_path, "--ref-year", "1980")
    assert np.nanmean(avs.era5_flux(R, a, "rlut")) == pytest.approx(240.0)          # OLR positive up
    assert np.nanmean(avs.era5_flux(R, a, "rsut")) == pytest.approx(100.0)          # reflected = incoming - net
    assert np.nanmean(avs.era5_flux(R, a, "pr")) * day == pytest.approx(3.0)       # 3 mm/day
    assert np.nanmean(avs.era5_flux(R, a, "evspsbl")) * day == pytest.approx(3.0)  # evaporation positive up
    assert np.nanmean(avs.era5_flux(R, a, "hfls")) == pytest.approx(80.0)          # latent heat positive up
    assert avs.era5_flux(R, a, "hfss") is None                                      # not staged


# ---- colour scales of the comparison figures (figure_scales table) ----
FS = avs.FS
RED_BLUE = {"RdBu_r", "RdBu", "RdYlBu_r", "RdYlBu", "bwr", "coolwarm", "seismic"}


def test_figure_scales_rules():
    """Every table entry: data map not red-blue, difference map of another family (RdBu_r or BrBG), water fields
    BrBG, zonal-wind entries with the data limits on the difference panels (R4); unknown keys raise."""
    water = ("pr", "evspsbl", "prw", "hus", "hur", "clt", "clwvi", "clivi", "eddy_cl", "eddy_qc", "eddy_qi", "H2O", "h2o")
    for key, s in FS.SCALES.items():
        assert s.cmap not in RED_BLUE, key
        if s.blim is None:
            continue
        assert s.bcmap in ("RdBu_r", "BrBG") and s.bcmap != s.cmap, key
        assert s.bcmap == ("BrBG" if key.endswith(water) else "RdBu_r"), key
        assert s.lo < s.hi and s.blim > 0, key
    for key in [k for k in FS.SCALES if k.endswith(("_ua", "_u", "ua200"))]:
        s = FS.get(key)
        assert (s.lo, s.hi, s.blim, s.cmap) == (-s.hi, s.hi, s.hi, "PuOr_r"), key
    with pytest.raises(KeyError):
        FS.get("no_such_figure")


def test_map_rows_one_fixed_scale(tmp_path, monkeypatch):
    """map_rows draws every data panel (all rows, legoESM and reference) with the table's map and limits, and the
    difference panels with the table's other map and symmetric limit, whatever the data range of each row."""
    from types import SimpleNamespace
    from matplotlib.collections import QuadMesh
    figs = []
    monkeypatch.setattr(avs, "save", lambda fig, out, name: figs.append(fig) or name)
    R = SimpleNamespace(lat=LAT, lon=LON, land=np.zeros((72, 144), bool))
    rows = [("ANN", _field(0), _field(1)), ("DJF", 5 * _field(2) + 3, _field(3) - 2)]
    avs.map_rows(R, rows, "t", "mm/day", "seasonal_pr", tmp_path, "x.png")
    s = FS.get("seasonal_pr")
    ax = np.array(figs[0].axes[:6]).reshape(2, 3)
    mesh = lambda a: [c for c in a.collections if isinstance(c, QuadMesh)][0]
    for a in ax[:, :2].ravel():
        assert mesh(a).get_clim() == (s.lo, s.hi) and mesh(a).get_cmap().name == s.cmap
    for a in ax[:, 2]:
        assert mesh(a).get_clim() == (-s.blim, s.blim) and mesh(a).get_cmap().name == "BrBG"
    assert len(figs[0].axes) == 8          # 6 panels + one data colour bar + one difference colour bar
