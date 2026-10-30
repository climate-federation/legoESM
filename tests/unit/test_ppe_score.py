"""Direct tests for scripts/validate/amip_bias/ppe_score.py.

Synthetic run trees with KNOWN answers: the window mean from two sidecars and
from a partial-month file plus a measured cadence, the checkpoint cloud
column reductions (paths, low-cloud band, in-cloud pooling, the zero-N_c
refusal), the area/mass pooling, the observation readers' loud failures, and
member-minus-control on an end-to-end monthly score.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import xarray as xr

from legoesm import constants

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate"
      / "amip_bias" / "ppe_score.py")


@pytest.fixture
def ps(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("ppe_score", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.rb, "ROOT", str(tmp_path))
    monkeypatch.setattr(mod.wd, "ROOT", tmp_path)
    mod._OBS_CACHE.clear()
    return mod


NLAT, NLON = 36, 72


def _pattern(a, b):
    """Field with a N/S asymmetry so a flipped latitude axis is visible."""
    f = np.full((NLAT, NLON), float(a))
    f[NLAT // 2:] = b
    return f + np.linspace(0.0, 1.0, NLON)[None, :]


def _sidecar(path, sums, counts, month=1, stamp="labelled_cell_centres"):
    data_2d, arrays = [], {}
    for i, (var, s) in enumerate(sums.items()):
        data_2d.append([0, month, var, counts[var], f"arr_{i}"])
        arrays[f"monthly.arr_{i}"] = s
    man = {"version": 1, "type": "SpatialMonthlyAccumulator", "nlat": NLAT,
           "nlon": NLON, "nlev": 1, "data_2d": data_2d, "data_3d": []}
    extra = {} if stamp is None else {"meta.lat_sampling": np.array(stamp)}
    np.savez(path, **{"monthly.__manifest__": np.array(json.dumps(man))},
             **arrays, **extra)


def _amon(run_dir, var, mean, tag="197901-197901"):
    lat, lon = (np.linspace(-87.5, 87.5, NLAT), np.linspace(2.5, 357.5, NLON))
    d = run_dir / "cmor" / "Amon"
    d.mkdir(parents=True, exist_ok=True)
    xr.Dataset({var: (("time", "lat", "lon"), mean[None])},
               coords={"time": ("time", [15.5], {"units": "days since 1979-01-01"}),
                       "lat": lat, "lon": lon}).to_netcdf(
        d / f"{var}_Amon_legoESM-1-0_amip_r1i1p1f1_gn_{tag}.nc")


def test_latlon_centres_match_the_cmor_5deg_grid(ps):
    lat, lon = ps.latlon_centres(NLAT, NLON)
    assert lat[0] == pytest.approx(-87.5) and lat[-1] == pytest.approx(87.5)
    assert lon[0] == pytest.approx(2.5) and lon[-1] == pytest.approx(357.5)


def test_window_from_two_sidecars_recovers_the_window_days(ps, tmp_path):
    run = tmp_path / "m"
    run.mkdir()
    a, b = _pattern(100.0, 200.0), _pattern(130.0, 260.0)
    _sidecar(run / "cmor_accum_day_0005.npz", {"rsut": 5 * a, "clt": 120 * a},
             {"rsut": 5, "clt": 120})
    _sidecar(run / "cmor_accum_day_0010.npz",
             {"rsut": 5 * a + 5 * b, "clt": 120 * a + 120 * b},
             {"rsut": 10, "clt": 240})
    f, months, lat, _lon, src = ps.window_fields("m", 5, 10)
    np.testing.assert_allclose(f["rsut"], b, rtol=1e-12)
    np.testing.assert_allclose(f["clt"], b, rtol=1e-12)
    assert months == [1] and "sidecars" in src
    assert lat[0] < 0          # rows S->N as stamped


def test_window_from_partial_month_file_uses_measured_cadence(ps, tmp_path):
    run = tmp_path / "m"
    run.mkdir()
    a, b = _pattern(100.0, 200.0), _pattern(130.0, 260.0)
    _sidecar(run / "cmor_accum_day_0005.npz", {"rsut": 5 * a, "clt": 120 * a},
             {"rsut": 5, "clt": 120})
    _amon(run, "rsut", (a + b) / 2)        # days 1..10 mean, terminal retired
    _amon(run, "clt", (a + b) / 2)
    with pytest.raises(SystemExit, match="cadence"):
        ps.window_fields("m", 5, 10)
    f, *_ = ps.window_fields("m", 5, 10, {"rsut": 1.0, "clt": 24.0})
    np.testing.assert_allclose(f["rsut"], b, rtol=1e-12)
    np.testing.assert_allclose(f["clt"], b, rtol=1e-12)
    # a wrong cadence gives a wrong answer -- the cadence is load-bearing
    g, *_ = ps.window_fields("m", 5, 10, {"rsut": 2.0, "clt": 24.0})
    assert not np.allclose(g["rsut"], b)


def test_measure_cadence_reads_counts(ps, tmp_path):
    run = tmp_path / "c"
    run.mkdir()
    z = np.zeros((NLAT, NLON))
    _sidecar(run / "cmor_accum_day_0005.npz", {"pr": z, "clt": z}, {"pr": 5, "clt": 120})
    _sidecar(run / "cmor_accum_day_0010.npz", {"pr": z, "clt": z}, {"pr": 10, "clt": 240})
    assert ps.measure_cadence("c", 5, 10) == {"pr": 1.0, "clt": 24.0}


def test_unstamped_or_flipped_sidecar_is_refused(ps, tmp_path):
    run = tmp_path / "m"
    run.mkdir()
    a = _pattern(100.0, 200.0)
    _sidecar(run / "cmor_accum_day_0005.npz", {"rsut": 5 * a}, {"rsut": 5},
             stamp=None)
    with pytest.raises(SystemExit, match="stamp"):
        ps.window_fields("m", 0, 5)
    _sidecar(run / "cmor_accum_day_0005.npz", {"rsut": 5 * a}, {"rsut": 5})
    _amon(run, "rsut", a[::-1])                # file with latitude flipped
    with pytest.raises(SystemExit, match="orientation"):
        ps.window_fields("m", 5, 10, {"rsut": 1.0})


def test_window_crossing_a_month_is_refused(ps, tmp_path):
    run = tmp_path / "m"
    run.mkdir()
    a = _pattern(1.0, 2.0)
    _sidecar(run / "cmor_accum_day_0030.npz", {"rsut": a}, {"rsut": 30})
    _sidecar(run / "cmor_accum_day_0035.npz", {"rsut": a}, {"rsut": 35})
    with pytest.raises(SystemExit):
        ps.window_fields("m", 30, 35)


# ------------------------------------------------------------- checkpoint
def _checkpoint(path, *, n_c_scale=1.0):
    """Two columns, 4 layers, hybrid grid with A = 0 (pure sigma).
    Column 0: p_s = 1e5 -> full levels 12.5, 37.5, 62.5, 87.5 kPa, so only the
    87.5 kPa layer lies in 70-95 kPa.  Column 1: p_s = 6e4 -> no band layer."""
    sig = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    vg = np.stack([np.zeros(5), sig])
    t_air = np.full((2, 4), 280.0)
    t_air[1] = 250.0
    q_v = np.full((2, 4), 1e-3)
    q_c = np.array([[0.0, 0.0, 5e-4, 2e-4], [0.0, 0.0, 0.0, 3e-4]])
    q_i = np.array([[1e-5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    n_c = n_c_scale * np.array([[0.0, 0.0, 1e8, 5e7], [0.0, 0.0, 0.0, 2e8]])
    cf = np.array([[0.0, 0.1, 0.6, 0.3], [0.0, 0.0, 0.0, 0.9]])
    np.savez(path, T=t_air, p_s=np.array([1e5, 6e4]), meta_vgrid=vg, trc_q_v=q_v,
             trc_q_c=q_c, trc_q_i=q_i, trc_N_c=n_c,
             physstate_cloud_fraction=cf,
             physstate_col_index=np.array([0, 1], dtype=np.int32))
    return t_air, q_v, q_c, q_i, n_c, cf


def test_checkpoint_columns_reduce_to_hand_values(ps, tmp_path):
    from legoesm.atmosphere.physics._shared import compute_rho
    t_air, q_v, q_c, q_i, n_c, cf = _checkpoint(tmp_path / "ck.npz")
    out, t_low = ps.checkpoint_columns(tmp_path / "ck.npz", 2)
    dp0 = 25000.0 / constants.g                 # layer mass, column 0
    dp1 = 15000.0 / constants.g
    np.testing.assert_allclose(out["ckpt_lwp"], [7e-4 * dp0, 3e-4 * dp1])
    np.testing.assert_allclose(out["ckpt_iwp"], [1e-5 * dp0, 0.0])
    assert out["ckpt_low_cf"][0] == pytest.approx(0.3)      # only 87.5 kPa
    assert np.isnan(out["ckpt_low_cf"][1])                    # no band layer
    assert out["ckpt_cf_950_700"][0] == pytest.approx(0.3)
    num, den = out["ckpt_qc_incloud_950_700"]
    assert num[0] / den[0] == pytest.approx(2e-4) and den[1] == 0.0
    num, den = out["ckpt_nd_incloud"]
    p_full0 = np.array([12500.0, 37500.0, 62500.0, 87500.0])
    rho0 = np.asarray(compute_rho(t_air[0], p_full0, q_v[0]))
    want0 = (1e8 * rho0[2] + 5e7 * rho0[3]) * 1e-6 / 2.0     # equal masses
    assert num[0] / den[0] == pytest.approx(want0)
    np.testing.assert_allclose(t_low, [280.0, 250.0])


def test_zero_droplet_number_is_undefined_not_zero(ps, tmp_path):
    _checkpoint(tmp_path / "ck.npz", n_c_scale=0.0)
    out, _ = ps.checkpoint_columns(tmp_path / "ck.npz", 2)
    assert np.all(np.isnan(out["ckpt_nd_incloud"][0]))
    area = np.array([1.0, 1.0])
    assert ps._mesh_mean(out["ckpt_nd_incloud"], area, np.array([True, True])) is None


def test_mesh_mean_weights_by_area_and_pools_mass(ps):
    area = np.array([1.0, 3.0])
    m = np.array([True, True])
    assert ps._mesh_mean(np.array([0.0, 4.0]), area, m) == pytest.approx(3.0)
    # NaN cells drop out of the weights
    assert ps._mesh_mean(np.array([np.nan, 4.0]), area, m) == pytest.approx(4.0)
    # pooled: sum(area*num)/sum(area*den), not the mean of ratios
    assert ps._mesh_mean((np.array([1.0, 3.0]), np.array([1.0, 1.0])), area, m) \
        == pytest.approx((1 + 9) / 4)
    assert ps._mesh_mean(np.array([1.0, 2.0]), area, np.array([False, False])) is None


# --------------------------------------------------------------- obs readers
def _obs_file(path, var, values, units):
    lat = np.linspace(-89.0, 89.0, 90)
    lon = np.linspace(1.0, 359.0, 180)
    t = np.array(["2007-01-16"], dtype="datetime64[ns]")
    xr.Dataset({var: (("time", "lat", "lon"), values[None], {"units": units})},
               coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(path)


def test_obs_reader_absent_files_are_recorded_present_wrong_files_fatal(ps, tmp_path, monkeypatch):
    lat, lon = ps.latlon_centres(NLAT, NLON)
    d = tmp_path / "obs"
    d.mkdir()
    monkeypatch.setitem(ps.OBS, "X", (str(d), "x_*.nc", "lwp", "kg m-2"))
    res = ps.obs_field("X", [1], lat, lon)
    assert isinstance(res, str) and res.startswith("absent")
    ps._OBS_CACHE.clear()
    _obs_file(d / "x_1.nc", "clwvi", np.ones((90, 180)), "kg m-2")
    with pytest.raises(SystemExit, match="no variable 'lwp'"):
        ps.obs_field("X", [1], lat, lon)
    (d / "x_1.nc").unlink()
    _obs_file(d / "x_1.nc", "lwp", np.ones((90, 180)), "g m-2")
    with pytest.raises(SystemExit, match="units"):
        ps.obs_field("X", [1], lat, lon)


def test_obs_reader_fraction_check_and_gaps(ps, tmp_path, monkeypatch):
    lat, lon = ps.latlon_centres(NLAT, NLON)
    d = tmp_path / "goccp"
    d.mkdir()
    monkeypatch.setitem(ps.OBS, "G", (str(d), "c_*.nc", "cll", "fraction"))
    v = np.full((90, 180), 0.4)
    v[:5] = np.nan              # gap near S pole
    _obs_file(d / "c_1.nc", "cll", v, "%")
    res = ps.obs_field("G", [1], lat, lon)
    assert np.isnan(res[0]).all() and np.nanmax(res) == pytest.approx(0.4)
    ps._OBS_CACHE.clear()
    (d / "c_1.nc").unlink()
    _obs_file(d / "c_1.nc", "cll", np.full((90, 180), 40.0), "%")
    with pytest.raises(SystemExit, match="not a fraction"):
        ps.obs_field("G", [1], lat, lon)


def test_month_index_reader_keeps_negatives_and_scales(ps, tmp_path, monkeypatch):
    """MAC-LWP layout: yearly files, time = month index 0-11, g/m^2."""
    lat, lon = ps.latlon_centres(NLAT, NLON)
    d = tmp_path / "mac"
    d.mkdir()
    rlat, rlon = np.arange(-89.5, 90.0, 1.0), np.arange(0.5, 360.0, 1.0)
    for year, jan in ((2000, -10.0), (2001, 50.0)):
        v = np.full((12, 180, 360), 999.0)
        v[0] = jan                          # January; other months are wrong
        v[0, :10] = np.nan                  # gap near the S pole
        xr.Dataset({"cloudlwp": (("time", "lat", "lon"), v, {"units": "g/m^2"})},
                   coords={"time": ("time", np.arange(12, dtype=np.int16),
                                    {"units": f"months since {year}-01-01"}),
                           "lat": rlat, "lon": rlon}).to_netcdf(
            d / f"maclwp_cloudlwpave_{year}_v1.nc4")
    monkeypatch.setitem(ps.OBS, "MAC-LWP_lwp",
                        (str(d), "maclwp_cloudlwpave_*_v1.nc4", "cloudlwp", "g/m^2"))
    res = ps.obs_field("MAC-LWP_lwp", [1], lat, lon)
    # mean of -10 and 50 g/m^2 (negative KEPT) = 20 g/m^2 = 0.02 kg/m^2
    assert np.nanmax(res) == pytest.approx(0.02) and np.nanmin(res) == pytest.approx(0.02)
    assert np.isnan(res[:2]).all() and np.isfinite(res[2:]).all()


# ---------------------------------------------------------------- end to end
def _manifest(run_dir, commit, finished=True, n_proc=4):
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"legoESM": {"commit": commit},
                    "reproducibility": {"n_processes": n_proc}}))
    if finished:
        (run_dir / "results.txt").write_text("done")


def test_control_is_paired_by_commit_and_unmatched_member_refused(ps, tmp_path):
    for name, c in (("m_old", "old"), ("m_new", "new"), ("c_old", "old"),
                    ("c_new", "new"), ("m_orphan", "other")):
        (tmp_path / name).mkdir()
        _manifest(tmp_path / name, c)
    assert ps.pick_control("m_old", ["c_new", "c_old"]) == "c_old"
    assert ps.pick_control("m_new", ["c_new", "c_old"]) == "c_new"
    with pytest.raises(SystemExit, match="0 matching finished controls"):
        ps.pick_control("m_orphan", ["c_new", "c_old"])
    # a staged control (stale copied manifest, not finished) is skipped, not
    # counted as a second match
    (tmp_path / "c_staged").mkdir()
    _manifest(tmp_path / "c_staged", "old", finished=False)
    assert ps.pick_control("m_old", ["c_staged", "c_old"]) == "c_old"
    _manifest(tmp_path / "c_staged", "old")             # now finished: ambiguous
    with pytest.raises(SystemExit, match="2 matching"):
        ps.pick_control("m_old", ["c_staged", "c_old"])
    (tmp_path / "nomani").mkdir()
    with pytest.raises(SystemExit, match="missing"):
        ps.run_commit("nomani")
    with pytest.raises(SystemExit, match="0 matching"):
        ps.score_member("m_orphan", ["c_new", "c_old"])


def test_equivalent_commits_pair_and_others_do_not(ps, tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "PHYSICS_EQUIVALENT", ((("aaa", "bbb"), "test"),))
    for name, c in (("m", "bbb"), ("c_a", "aaa"), ("c_x", "xxx")):
        (tmp_path / name).mkdir()
        _manifest(tmp_path / name, c)
    assert ps.physics_version("bbb") == "aaa" and ps.physics_version("xxx") == "xxx"
    assert ps.pick_control("m", ["c_x", "c_a"]) == "c_a"
    (tmp_path / "m2").mkdir()
    _manifest(tmp_path / "m2", "zzz")
    with pytest.raises(SystemExit, match="0 matching"):
        ps.pick_control("m2", ["c_x", "c_a"])


def test_declared_equivalence_is_the_two_verified_commits(ps):
    assert ps.physics_version("b5dd7db87976b235d0e50930e37cc2cdbaccb0cc") == \
        "688110518eb8ca29cffe821bf7f2396b795a6cf9"
    assert ps.physics_version("1e0e28bf1928a599aafaba236bbf9b5e96f92446") == \
        "1e0e28bf1928a599aafaba236bbf9b5e96f92446"
    assert ps.physics_version("fe0032b7d926e3e9f53647b2f64fbb553a9337f9") == \
        "1e0e28bf1928a599aafaba236bbf9b5e96f92446"
    assert ps.physics_version("1dc1af81185ab0b87cc6bef5adf41510270c3e19") == \
        "1dc1af81185ab0b87cc6bef5adf41510270c3e19"


def test_score_member_monthly_member_minus_control(ps, tmp_path, monkeypatch):
    lat, lon = ps.latlon_centres(NLAT, NLON)
    obs = tmp_path / "ceres" / "mon"
    (obs / "rsut").mkdir(parents=True)
    _obs_file(obs / "rsut" / "rsut_1.nc", "rsut", np.full((90, 180), 100.0), "W m-2")
    monkeypatch.setattr(ps.rb, "SCORED_VARS", ("rsut",))
    monkeypatch.setitem(ps.rb._SOURCE, "rsut", str(obs))
    for name, val in (("mem", 110.0), ("ctl", 104.0), ("ctl_new", 0.0)):
        run = tmp_path / name
        run.mkdir()
        _manifest(run, "new" if name == "ctl_new" else "old")
        _amon(run, "rsut", np.full((NLAT, NLON), val))
        fx = run / "cmor" / "fx"
        fx.mkdir(parents=True)
        sftlf = np.zeros((NLAT, NLON))
        sftlf[:, :] = 100.0
        xr.Dataset({"sftlf": (("lat", "lon"), sftlf)},
                   coords={"lat": lat, "lon": lon}).to_netcdf(
            fx / "sftlf_fx_legoESM-1-0_amip_r1i1p1f1_gn.nc")
    res = ps.score_member("mem", ["ctl_new", "ctl"])     # paired by commit
    assert res["ctl"] == "ctl" and res["commit"] == res["ctl_commit"] == "old"
    assert res["physics_version"] == res["ctl_physics_version"] == "old"
    g = res["metrics"]["rsut@GLOBAL"]
    assert g["model"] == pytest.approx(110.0) and g["ctl"] == pytest.approx(104.0)
    assert g["member_minus_ctl"] == pytest.approx(6.0)
    assert g["bias"]["ceres"] == pytest.approx(10.0)
    assert res["metrics"]["rsut@Sahara 18-30N"]["member_minus_ctl"] == pytest.approx(6.0)
    assert res["meta"]["months"] == [1]


# ------------------------------------------- member vs control orientation
def _noise(seed):
    return np.random.default_rng(seed).normal(0.0, 1.0, (NLAT, NLON))


def test_member_guard_compares_against_control_same_day(ps, tmp_path):
    """A member whose days 6-10 decorrelate from days 1-5 (the old sidecar
    guard's failure: corr ~ 1/sqrt(2)) passes when its file matches the
    CONTROL's same-day file; a latitude-flipped member file is refused."""
    a, b = _noise(1), _noise(2)
    for name, late in (("c", b), ("m", b + 0.05 * _noise(3)),
                       ("flip", (b + 0.05 * _noise(3)))):
        run = tmp_path / name
        run.mkdir()
        _sidecar(run / "cmor_accum_day_0005.npz", {"pr": 5 * a}, {"pr": 5})
        f = (a + late) / 2
        _amon(run, "pr", f[::-1] if name == "flip" else f)
    cad = {"pr": 1.0}
    with pytest.raises(SystemExit, match="sidecar/file"):     # old rule
        ps.window_fields("m", 5, 10, cad)
    f, *_ = ps.window_fields("m", 5, 10, cad, ref_run="c")
    np.testing.assert_allclose(f["pr"], b + 0.05 * _noise(3), rtol=1e-10)
    with pytest.raises(SystemExit, match="member/control"):
        ps.window_fields("flip", 5, 10, cad, ref_run="c")
    # the control itself keeps the sidecar check (and passes on its own file
    # only if its sidecar is oriented like it; here corr ~0.7 -> refused)
    with pytest.raises(SystemExit, match="sidecar/file"):
        ps.window_fields("c", 5, 10, cad, ref_run="c")


# ------------------------------------------------- pressure-level metrics
PLEV_DESC = np.array([100000, 92500, 85000, 70000, 60000, 50000, 40000, 30000,
                      25000, 20000, 15000, 10000, 7000, 5000, 3000, 2000,
                      1000, 500, 100], dtype=float)


def _sidecar_3d(path, sums2, counts2, sums3, counts3, month=1):
    data_2d, data_3d, arrays = [], [], {}
    i = 0
    for var, s in sums2.items():
        data_2d.append([0, month, var, counts2[var], f"arr_{i}"])
        arrays[f"monthly.arr_{i}"] = s
        i += 1
    for var, s in sums3.items():
        data_3d.append([0, month, var, counts3[var], f"arr_{i}"])
        arrays[f"monthly.arr_{i}"] = s
        i += 1
    man = {"version": 1, "type": "SpatialMonthlyAccumulator", "nlat": NLAT,
           "nlon": NLON, "nlev": 19, "data_2d": data_2d, "data_3d": data_3d}
    np.savez(path, **{"monthly.__manifest__": np.array(json.dumps(man))},
             **arrays, **{"meta.lat_sampling": np.array("labelled_cell_centres")})


def _amon3d(run_dir, var, mean3d_desc):
    lat, lon = (np.linspace(-87.5, 87.5, NLAT), np.linspace(2.5, 357.5, NLON))
    d = run_dir / "cmor" / "Amon"
    d.mkdir(parents=True, exist_ok=True)
    xr.Dataset({var: (("time", "plev", "lat", "lon"), mean3d_desc[None])},
               coords={"time": ("time", [15.5], {"units": "days since 1979-01-01"}),
                       "plev": PLEV_DESC, "lat": lat, "lon": lon}).to_netcdf(
        d / f"{var}_Amon_legoESM-1-0_amip_r1i1p1f1_gn_197901-197901.nc")


def test_level_metric_window_uses_ascending_sidecar_axis_and_masks(ps, tmp_path):
    """Sidecar 3-D axis ascending in p, Amon plev descending: the window mean
    at 850 hPa is recovered from the right level on both, and cells whose
    surface pressure is below 850 hPa come back NaN."""
    run = tmp_path / "m"
    run.mkdir()
    lev_vals = np.arange(19, dtype=float)          # value = position in DESC axis
    early = 200.0 + lev_vals[:, None, None] + _noise(5)[None]      # (19, y, x) DESC
    late = early + 10.0 + 0.1 * _noise(6)[None]
    asc = early[::-1].transpose(1, 2, 0)                           # (y, x, 19) ASC
    ps_field = np.full((NLAT, NLON), 1.0e5)
    ps_field[:4] = 7.5e4             # plateau: below ground at 850, not at 700 hPa
    _sidecar_3d(run / "cmor_accum_day_0005.npz", {"ps": 120 * ps_field},
                {"ps": 120}, {"ta": 120 * asc}, {"ta": 120})
    _amon3d(run, "ta", (early + late) / 2)
    _amon(run, "ps", ps_field)
    cad = {"ta850": 24.0, "ta700": 24.0, "ps": 24.0}
    f, *_ = ps.window_fields("m", 5, 10, cad)
    want = late[2]                                     # 85000 Pa = DESC index 2
    np.testing.assert_allclose(f["ta850"][4:], want[4:], rtol=1e-12)
    assert np.all(np.isnan(f["ta850"][:4]))            # below ground
    np.testing.assert_allclose(f["ta700"][:4], late[3][:4], rtol=1e-12)
    assert "ps" not in f


def test_level_metric_rows_drop_nan_cells_and_record_sampling(ps):
    lat, lon = ps.latlon_centres(NLAT, NLON)
    mv = np.full((NLAT, NLON), 280.0)
    mv[:6] = np.nan                         # every row south of 60S
    ob = np.full((NLAT, NLON), 281.0)
    ps._OBS_CACHE[("plev", "ta850", (1,), NLAT, NLON)] = ob
    land = np.zeros((NLAT, NLON), dtype=bool)
    land[20:24, 0:3] = True                 # a few land cells for the deserts
    rows = ps.cmor_metrics({"ta850": mv}, [1], lat, lon, land=land,
                           sampling="test window")
    r = rows["ta850@GLOBAL"]
    assert r["model"] == pytest.approx(280.0)
    assert r["bias"]["reanalysis_ERA5"] == pytest.approx(-1.0)
    assert "test window" in r["sampling"] and "85000" in r["sampling"]
    assert rows["ta850@Antarctic 60-90S"]["model"] is None   # all masked


def test_sidecar_level_index_is_ascending_plev19(ps):
    assert ps._sidecar_level_index(85000.0) == 16
    assert ps._sidecar_level_index(70000.0) == 15
    with pytest.raises(SystemExit):
        ps._sidecar_level_index(80000.0)


def test_regridded_grid_label_gr_is_read(ps, tmp_path):
    """Runs after the main merge label their CMOR files ``_gr_``."""
    run = tmp_path / "m"
    run.mkdir()
    _amon(run, "rsut", _pattern(1.0, 2.0))
    d = run / "cmor" / "Amon"
    f = next(d.glob("rsut_*"))
    f.rename(d / f.name.replace("_gn_", "_gr_"))
    assert ps.rb._load_model("m", "rsut") is not None
    assert ps.wd.publishes("m", "rsut")


def test_control_must_match_run_mode_unless_overridden(ps, tmp_path):
    for name, n in (("m1", 1), ("c4", 4), ("c1", 1)):
        (tmp_path / name).mkdir()
        _manifest(tmp_path / name, "v", n_proc=n)
    assert ps.pick_control("m1", ["c4", "c1"]) == "c1"
    with pytest.raises(SystemExit, match="run mode np1"):
        ps.pick_control("m1", ["c4"])
    assert ps.pick_control("m1", ["c4"], match_run_mode=False) == "c4"
    (tmp_path / "nomode").mkdir()
    (tmp_path / "nomode" / "run_manifest.json").write_text(
        json.dumps({"legoESM": {"commit": "v"}}))
    with pytest.raises(SystemExit, match="n_processes"):
        ps.run_mode("nomode")


def test_month_selection_picks_one_record(ps, tmp_path):
    run = tmp_path / "m"
    run.mkdir()
    lat, lon = ps.latlon_centres(NLAT, NLON)
    d = run / "cmor" / "Amon"
    d.mkdir(parents=True)
    f = np.stack([np.full((NLAT, NLON), 10.0), np.full((NLAT, NLON), 20.0)])
    xr.Dataset({"rsut": (("time", "lat", "lon"), f)},
               coords={"time": ("time", [15.5, 45.0], {"units": "days since 1979-01-01"}),
                       "lat": lat, "lon": lon}).to_netcdf(
        d / "rsut_Amon_legoESM-1-0_amip_r1i1p1f1_gr_197901-197902.nc")
    out, months, *_ = ps.monthly_fields("m", month=2)
    assert months == [2] and np.allclose(out["rsut"], 20.0)
    out, months, *_ = ps.monthly_fields("m")
    assert months == [1, 2] and np.allclose(out["rsut"], 15.0)
    with pytest.raises(SystemExit, match="0 records of month 3"):
        ps.monthly_fields("m", month=3)


def test_mean_rows_averages_and_refuses_mixed(ps):
    def row(v, ctl="c"):
        return {"member": "m", "ctl": ctl, "physics_version": "v",
                "ctl_physics_version": "v", "run_mode": "np1",
                "ctl_run_mode": "np1",
                "metrics": {"rsut@GLOBAL": {"model": v, "ctl": 1.0,
                                            "member_minus_ctl": v - 1.0,
                                            "obs": {"o": 2.0},
                                            "bias": {"o": v - 2.0}},
                            "x@GLOBAL": {"model": None, "ctl": 1.0,
                                         "member_minus_ctl": None}}}
    m = ps.mean_rows([row(1.0), row(2.0), row(6.0)])
    r = m["metrics"]["rsut@GLOBAL"]
    assert r["model"] == pytest.approx(3.0) and r["member_minus_ctl"] == pytest.approx(2.0)
    assert r["bias"]["o"] == pytest.approx(1.0)
    assert m["metrics"]["x@GLOBAL"]["member_minus_ctl"] is None
    with pytest.raises(SystemExit, match="ctl"):
        ps.mean_rows([row(1.0), row(2.0, ctl="other")])
