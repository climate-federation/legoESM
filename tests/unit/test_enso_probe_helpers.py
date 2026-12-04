import importlib.util
import pathlib

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2] / "scripts"


def _load(rel):
    p = _ROOT / rel
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fi = _load("validate/enso_model_flux_inputs.py")
rw = _load("validate/enso_rain_west.py")
wr = _load("validate/enso_wind_response.py")
zm = _load("validate/enso_zm_offline.py")
bd = _load("data/build_enso_dec97_inputs.py")
fe = _load("data/fetch_era5_stl.py")


def test_shapley_linear_and_interaction():
    w = {"a": 2.0, "b": -3.0, "c": 5.0}
    parts, total = fi.shapley(lambda S: sum(w[g] for g in S), list(w))
    assert parts == pytest.approx(w) and total == pytest.approx(4.0)
    parts, total = fi.shapley(lambda S: float({"a", "b"} <= S), ["a", "b"])
    assert parts == pytest.approx({"a": 0.5, "b": 0.5}) and total == 1.0


def test_se_neff_white_and_persistent():
    rng = np.random.default_rng(0)
    e = rng.standard_normal(400)
    m, se, _ = fi._se_neff(e)
    assert se == pytest.approx(e.std(ddof=1) / 20.0, rel=0.25)
    x = np.zeros(400)
    for i in range(1, 400):
        x[i] = 0.8 * x[i - 1] + e[i]
    m2, se2, r1 = fi._se_neff(x)
    naive = x.std(ddof=1) / 20.0
    assert r1 > 0.6
    assert se2 == pytest.approx(naive * np.sqrt((1 + r1) / (1 - r1)), rel=1e-9)
    assert fi._se_neff(np.ones(10))[1] == 0.0


def test_native_cols_strips_halo():
    n, g, km = 3, 1, 2
    a = np.zeros((6, n + 2 * g, n + 2 * g, km))
    a[:, g:g + n, g:g + n] = 1.0
    cols = rw._native_cols(a, 6 * n * n)
    assert cols.shape == (54, km) and np.all(cols == 1.0)


def test_overlap_matrix_and_to5_nan_rule():
    lat = np.repeat(np.arange(-9.0, 10.0, 2.0), 10)
    lon = np.tile(np.arange(181.0, 200.0, 2.0), 10)
    lat5, lon5 = np.array([-2.5, 2.5]), np.array([187.5, 192.5])
    M = rw._overlap_matrix(lat, lon, lat5, lon5, sub=0.5)
    assert M.shape == (4, lat.size) and np.allclose(M.sum(1), 1.0)
    f = np.ones((1, lat.size))
    assert np.allclose(rw._to5(f, M, (2, 2)), 1.0)
    f[0, np.argmax(M[0])] = np.nan
    out = rw._to5(f, M, (2, 2))
    assert np.isnan(out[0, 0, 0]) and np.isfinite(out[0, 1, 1])


def test_binned_requires_min_count_in_both():
    x = np.full((2, 20), 31.0)
    y = np.ones((2, 20))
    rows = rw._binned(x, y, np.array([30.0, 32.0]), x, 2 * y)
    assert len(rows) == 1 and rows[0][3] == 1.0 and rows[0][6] == 2.0
    assert rw._binned(x, y, np.array([30.0, 32.0]), x[:, :2], y[:, :2]) == []


def _sphere_grid():
    la, lo = np.meshgrid(np.arange(-20.0, 21.0, 2.0), np.arange(160.0, 221.0, 2.0), indexing="ij")
    return la.ravel(), lo.ravel()


def test_gradient_fit_selftest_and_continuity_omega():
    from legoesm import constants
    R = constants.R_earth
    lat, lon = _sphere_grid()
    tgt = np.flatnonzero((np.abs(lat) <= 4) & (lon >= 186) & (lon <= 194))
    ops = wr.selftest(lat, lon, tgt, R)
    plev = np.array([850.0, 925.0, 1000.0])
    u = np.full((1, 3, lat.size), -5.0)
    om = wr._omega(ops, tgt, u, np.zeros_like(u), lat[tgt], plev * 100.0, R)
    assert np.abs(om).max() < 1e-8
    # u = k * lambda -> div = k / (R cos(lat)); omega(p) = -div * (p - p_top)
    k = 10.0
    u = np.broadcast_to(k * np.deg2rad(lon), (1, 3, lat.size))
    om = wr._omega(ops, tgt, u, np.zeros_like(u), lat[tgt], plev * 100.0, R)
    div = k / (R * np.cos(np.deg2rad(lat[tgt])))
    want = -div[None, None, :] * (plev - plev[0])[None, :, None] * 100.0
    assert np.abs(om[:, 1:]).min() > 0
    assert np.allclose(om, want, rtol=1e-2, atol=0)


def test_layer_mean_pressure_weighted():
    plev = np.array([700.0, 850.0, 900.0, 1000.0])   # unequal spacing: weights matter
    a = np.broadcast_to(plev, (2, 4))
    assert np.allclose(wr._layer_mean(a, plev), 925.0)   # unweighted mean would be 916.7


def test_boxmean_refuses_nonfinite():
    lat, lon = np.array([-1.0, 1.0]), np.array([200.0, 210.0])
    assert wr._boxmean(np.ones((2, 2)), lat, lon) == pytest.approx(1.0)
    with pytest.raises(AssertionError):
        wr._boxmean(np.array([[1.0, np.nan], [1.0, 1.0]]), lat, lon)


def test_to_plev_exact_for_log_p_linear():
    p_full = np.array([[20000.0, 50000.0, 85000.0, 100000.0]])
    out = zm._to_plev(np.log(p_full), p_full, [300.0, 700.0])
    assert np.allclose(out, np.log([[30000.0, 70000.0]]))


def test_col_weights_follow_nearest_columns(monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT / "validate"))
    lat, lon = _sphere_grid()
    elat, elon = np.array([-1.5, 0.0, 1.5]), np.array([189.0, 190.5])
    W = zm._col_weights(lat, lon, elat, elon)
    s = W.sum(1)
    near = (np.abs(lat) <= 4) & (lon >= 186) & (lon <= 194)
    assert np.allclose(s[s > 0], 1.0)
    assert (s > 0).any() and not (s[~near] > 0).any()


def test_dec_mean_weights():
    import xarray as xr
    t = xr.date_range("1997-01-01", periods=24, freq="MS", calendar="noleap", use_cftime=True)
    da = xr.DataArray(np.arange(24.0) ** 2, dims="time", coords={"time": t})
    assert float(bd.dec_mean(da, 1997)) == pytest.approx((100 + 6 * 121 + 144) / 8.0)


def test_fetch_writes_each_variable(tmp_path):
    import xarray as xr
    t = np.array(["2000-01-01T00"], dtype="datetime64[ns]")
    ds = xr.Dataset({k: (("time", "latitude", "longitude"), np.ones((1, 2, 3)))
                     for k in fe.VARS},
                    coords={"time": t, "latitude": [0.0, 1.0], "longitude": [0.0, 1.0, 2.0]})
    fe.main(tmp_path, "2000-01-01T00", ds=ds)
    want = {"stl1.nc": "var139", "stl2.nc": "var170", "stl3.nc": "var183",
            "stl4.nc": "var236", "lsm.nc": "var172"}
    for fname, cdo in want.items():
        assert xr.open_dataset(tmp_path / fname)[cdo].shape == (1, 2, 3)
